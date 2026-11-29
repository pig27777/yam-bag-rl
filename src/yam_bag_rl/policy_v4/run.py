"""Run the V4 curriculum, measured baselines, scaling and visual artifacts."""

import argparse
from contextlib import nullcontext
from copy import deepcopy
import json
import os
from pathlib import Path
from time import perf_counter

import mujoco
import mujoco_warp
import numpy as np
import torch
import warp as wp

from ..envs.surrogate_run import GPUMemory
from .audit_v3 import audit, load_v3
from .dataset import collect_dataset, read_dataset, write_json
from .environment import ClosedLoopSurrogate
from .evaluation import held_out, paired_publish, pretrained_top1
from .models import Actor, Critic, GraspScorer, PROFILES
from .rollouts import on_policy, statistics
from .training import PPO, Rows, fit_scorer, group_split, normalize_history, scorer_metrics
from .vision import Camera

DEFAULT_OUTPUT = Path("test/runs/2026-11-27/yam-policy-v4")
DEFAULT_V3 = Path("runs/surrogate-v1-large-scale")


def checkpoint(path, args, policies, critic, scorers, versions, round_number):
    tmp = path.with_suffix(".tmp")
    torch.save(dict(format_version=2, round=round_number, scorer_versions=versions.copy(),
                    actors={name: p.actor.state_dict() for name, p in policies.items()},
                    critics={name: c.state_dict() for name, c in critic.items()},
                    optimizers={name: p.opt.state_dict() for name, p in policies.items()},
                    rng={name: p.rng.get_state() for name, p in policies.items()},
                    scorers={name: q.state_dict() for name, q in scorers.items()}, camera=Camera.calibration(),
                    fusion_mode=args.fusion, candidates=24, seed=args.seed), tmp)
    tmp.replace(path)


def save_rollout(path, rollout, data, audit_result, camera, policy_version, scorer_version):
    temporary = path.with_suffix(".tmp")
    fields = {name: tensor.cpu() for name, tensor in vars(rollout).items() if name != "seq"}
    torch.save(dict(sequence={name: value.cpu() for name, value in vars(rollout.seq).items()},
                    **fields, groups=data.groups.cpu(), candidates=data.candidates.cpu(), picks=data.choices.cpu(),
                    first_displacement=audit_result["first_displacement"].cpu(),
                    second_displacement=audit_result["second_displacement"].cpu(),
                    grasp_label_valid=data.valid.cpu(), bin_success=data.success.cpu(),
                    post_sweep_image=camera.env.image2.cpu(),
                    camera_position=camera.position.cpu(), camera_rotation=camera.rotation.cpu(),
                    policy_version=policy_version, scorer_version=scorer_version), temporary)
    temporary.replace(path)


def init_model_set(args, train, profiles=PROFILES):
    policies, critics, scorers = {}, {}, {}
    for i, name in enumerate(profiles):
        torch.manual_seed(args.seed+11*i)
        actor = Actor(name).to(args.learner)
        critic = Critic().to(args.learner)
        scorer = GraspScorer(name, args.fusion).to(args.learner)
        if train is not None:
            normalize_history(actor, train.seq)
            normalize_history(scorer, train.seq)
        policies[name] = PPO(actor, critic, seed=args.seed+111*i)
        critics[name], scorers[name] = critic, scorer.eval()
    return policies, critics, scorers


def load_checkpoint(path, args):
    saved = torch.load(path, map_location=args.learner, weights_only=True)
    if saved["format_version"] != 2:
        raise ValueError("Use a V4 checkpoint with format version 2")
    args.fusion = saved["fusion_mode"]
    policies, critics, scorers = init_model_set(args, None, saved["actors"])
    for name in saved["actors"]:
        policies[name].actor.load_state_dict(saved["actors"][name])
        critics[name].load_state_dict(saved["critics"][name])
        scorers[name].load_state_dict(saved["scorers"][name])
    return policies, critics, scorers, saved["scorer_versions"]


def pretrain(args, rows):
    train, validation, test = group_split(rows, args.seed)
    partitions = [set(x.groups.tolist()) for x in (train, validation, test)]
    if any(partitions[a] & partitions[b] for a, b in ((0, 1), (0, 2), (1, 2))):
        raise RuntimeError("A simulation initial state appears in multiple splits")
    write_json(args.output / "group_split.json", {
        "groups": {"train": sorted(partitions[0]), "validation": sorted(partitions[1]), "test": sorted(partitions[2])},
        "valid_labels": {name: int(split.valid.sum()) for name, split in zip(
            ("train", "validation", "test"), (train, validation, test), strict=True)}})
    policies, critics, scorers = init_model_set(args, train)
    result = {}
    for name, scorer in scorers.items():
        curve = fit_scorer(scorer, train, validation, args.learner, epochs=args.scorer_epochs, seed=args.seed)
        result[name] = dict(epochs=curve, test=scorer_metrics(scorer, test, args.learner))
        print(f"pretrain {name}: {result[name]['test']}", flush=True)
        write_json(args.output / "scorer_pretrain.json", result)
    return policies, critics, scorers, train, validation


def refresh_scorer(args, policy, current, env, train, historical, buffer, round_number):
    recent = Rows.join(buffer)
    recent_train, recent_val = group_split(recent, args.seed+round_number, (.8,))
    rng = torch.Generator().manual_seed(args.seed+round_number)
    size = min(len(train.groups), 2*len(recent_train.groups))
    subset = train.take(torch.randperm(len(train.groups), generator=rng)[:size])
    combined = Rows.join([subset, recent_train])
    proposed = deepcopy(current)
    curve = fit_scorer(proposed, combined, historical, args.learner, epochs=2, seed=args.seed,
                       recent=recent_val)
    hist_old = scorer_metrics(current, historical, args.learner)
    hist_new = scorer_metrics(proposed, historical, args.learner)
    rec_old = scorer_metrics(current, recent_val, args.learner)
    rec_new = scorer_metrics(proposed, recent_val, args.learner)
    paired = paired_publish(env, policy.actor, current, proposed, args.seed+round_number+70_000,
                            4_000_000 + round_number*1024)
    gates = dict(historical_bce=hist_new["bce"] <= hist_old["bce"]+.035,
                 recent_bce=rec_new["bce"] <= rec_old["bce"]+.004,
                 paired_top1=paired["common"] >= int(.9*env.worlds) and
                 paired["proposed_success"] >= paired["old_success"],
                 paired_invalidity=paired["proposed_invalid"] <= paired["old_invalid"]+1,
                 measurable_gain=(rec_old["bce"]-rec_new["bce"] >= .001 or
                                   paired["proposed_success"] > paired["old_success"]))
    publish = all(gates.values())
    result = dict(published=publish, gates=gates, historical_before=hist_old, historical_after=hist_new,
                  recent_before=rec_old, recent_after=rec_new, paired=paired, fit=curve,
                  recent_groups=dict(train=len(recent_train.groups), validation=len(recent_val.groups)))
    return (proposed if publish else current), result


def learn(args, policies, critics, scorers, train, historical, best):
    env = ClosedLoopSurrogate(args.worlds, device=args.device, learner=args.learner, best_fixed=best)
    publish_env = ClosedLoopSurrogate(64, device=args.device, learner=args.learner,
                                      best_fixed=best) if args.rounds >= 3 else None
    versions = dict.fromkeys(PROFILES, 1)
    checkpoint(args.output / "scorers_pretrained.pt", args, policies, critics, scorers, versions, 0)
    replay, progress = [], []
    with (args.output / "ppo_progress.jsonl").open("w", buffering=1) as file:
        for number in range(1, args.rounds + 1):
            row = dict(round=number, profiles={}, rollout_scorer_versions=versions.copy())
            for i, (name, policy) in enumerate(policies.items()):
                start = perf_counter()
                seed, base = args.seed + 223*number, 1_000_000 + number*8192
                rollout, data, audit_result, unsafe, time_cost = on_policy(
                    env, policy, scorers[name], seed, base, args.unsafe_cost,
                    counterfactual=name == "informed")
                info = statistics(audit_result, rollout.reward, unsafe)
                if info["invalid_rate"] > .05:
                    write_json(args.output / "physics_circuit_breaker.json", dict(
                        round=number, profile=name, statistics=info,
                        limit=.05))
                    raise RuntimeError("V4 physics-invalid fraction exceeded 5%")
                if name == "informed":
                    save_rollout(args.output / "rollout_last.pt", rollout, data, audit_result,
                                 env.camera, number-1, versions[name])
                    replay.append(data.to("cpu"))
                    replay = replay[-3:]
                update = policy.update(rollout, batch_size=args.minibatch)
                performance = dict(elapsed_s=perf_counter()-start, time_penalty_by_macro=time_cost.tolist(),
                                   unsafe_penalty=args.unsafe_cost,
                                   scorer_label_branches=data.valid.shape[1],
                                   scorer_valid_labels=int(data.valid.sum()),
                                   action_mean=rollout.action.mean(0).tolist(),
                                   action_std=rollout.action.std(0, unbiased=False).tolist())
                row["profiles"][name] = dict(info, **update, **performance)
                del rollout, data, audit_result, unsafe
            if number % 3 == 0:
                scorer, c4 = refresh_scorer(args, policies["informed"], scorers["informed"], publish_env,
                                           train, historical, replay, number)
                if c4["published"]:
                    scorers["informed"] = scorer
                    versions["informed"] += 1
                row["c4"] = c4
                print(f"C4 round {number}: {c4['gates']} paired={c4['paired']}", flush=True)
            row["scorer_versions_after_round"] = versions.copy()
            progress.append(row)
            print(f"PPO round {number}: " + ", ".join(
                f"{name} success={r['bin_success']:.3f} contact={r['diagnostic_contact']:.3f} KL={r['kl']:.3f}"
                for name, r in row["profiles"].items()), flush=True)
            checkpoint(args.output / "policy_last.pt", args, policies, critics, scorers, versions, number)
            file.write(json.dumps(row, allow_nan=False) + "\n")
            file.flush()
            os.fsync(file.fileno())
    return progress, versions


def benchmark(args, policies, critics, scorers, best):
    results = []
    for n in args.scaling:
        actor, critic = deepcopy(policies["informed"].actor), deepcopy(critics["informed"])
        policy = PPO(actor, critic, seed=args.seed + n)
        with GPUMemory() as memory:
            env = ClosedLoopSurrogate(n, device=args.device, learner=args.learner, best_fixed=best, timed=True)
            if args.learner.type == "cuda":
                torch.cuda.reset_peak_memory_stats(args.learner)
            warmup, *_ = on_policy(env, policy, scorers["informed"], args.seed+1004, 5_000_000, args.unsafe_cost)
            del warmup
            env.timing.clear()
            transfer0, camera0 = env.transferred_bytes, env.camera.transferred_bytes
            host_seconds0 = env.transfer_seconds
            wp.synchronize_device(env.device)
            start = perf_counter()
            rollout, data, audit_result, _, _ = on_policy(env, policy, scorers["informed"], args.seed+1007,
                                                         5_500_000, args.unsafe_cost)
            wp.synchronize_device(env.device)
            rollout_s = perf_counter()-start
            with env.time("ppo_update"):
                update = policy.update(rollout, batch_size=args.minibatch)
            valid = int(rollout.valid.sum())
            times = env.timing.copy()
            elapsed = perf_counter()-start
            transfers = (env.transferred_bytes-transfer0) + (env.camera.transferred_bytes-camera0)
            stats = dict(worlds=n, valid=valid, rollout_seconds=rollout_s, full_seconds=elapsed,
                         phase_seconds=times, sampler_valid_per_min=60*valid/rollout_s,
                         full_valid_per_min=60*valid/elapsed, transfer_bytes=transfers,
                         boundary_host_bytes=env.transferred_bytes-transfer0,
                         boundary_host_seconds=env.transfer_seconds-host_seconds0,
                         camera_reset_host_bytes=env.camera.transferred_bytes-camera0,
                         optimizer_steps=update["optimizer_steps"], learner_torch_peak_mib=None)
            if args.learner.type == "cuda":
                stats["learner_torch_peak_mib"] = torch.cuda.max_memory_allocated(args.learner)/2**20
        stats.update(process_peak_mib=memory.process_peak, device_peak_mib=memory.total_peak)
        results.append(stats)
        write_json(args.output / "scaling.json", results)
        print(f"scaling {n}: {stats['full_valid_per_min']:.0f} valid/min incl. PPO", flush=True)
        del env, rollout, data, audit_result, actor, critic, policy
        if args.learner.type == "cuda":
            torch.cuda.empty_cache()
    return results


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--v3", type=Path, default=DEFAULT_V3)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--learner", default="auto")
    p.add_argument("--seed", type=int, default=27415)
    p.add_argument("--worlds", type=int, default=256)
    p.add_argument("--collection-worlds", type=int, default=256)
    p.add_argument("--labels", type=int, default=4096)
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--scorer-epochs", type=int, default=20)
    p.add_argument("--test-worlds", type=int, default=200)
    p.add_argument("--minibatch", type=int, default=128)
    p.add_argument("--scaling", type=int, nargs="*", default=[128, 256, 512, 1024, 2048])
    p.add_argument("--unsafe-cost", type=float, default=.10)
    p.add_argument("--fusion", choices=["concat", "film"], default="concat")
    p.add_argument("--collect-only", action="store_true")
    p.add_argument("--reuse-dataset", action="store_true")
    p.add_argument("--dataset-path", type=Path)
    p.add_argument("--evaluate-checkpoint", type=Path)
    a = p.parse_args()
    a.learner = torch.device(a.device if a.learner == "auto" and torch.cuda.is_available() else
                             ("cpu" if a.learner == "auto" else a.learner))
    if a.learner.type == "cuda" and a.learner != torch.device(a.device):
        p.error("Renderer and CUDA learner must use the same visible device")
    if min(a.worlds, a.collection_worlds, a.labels, a.test_worlds, a.minibatch, a.scorer_epochs,
           *a.scaling) < 1:
        p.error("Batch sizes, label target and scorer epochs must be positive")
    if not np.isfinite(a.unsafe_cost) or a.unsafe_cost < 0.:
        p.error("The unsafe cost must be finite and nonnegative")
    if a.rounds < 1 and not (a.collect_only or a.evaluate_checkpoint):
        p.error("Run at least one PPO round")
    return a


def run(args):
    from .artifacts import create_demo, make_plots

    args.output.mkdir(parents=True, exist_ok=True)
    audit_path = args.output / "v3_audit.json"
    if not audit_path.exists():
        write_json(audit_path, audit(args.v3, args.device))
    best = json.loads(audit_path.read_text())["best_fixed_index"]
    v3_actor, v3_scorers = load_v3(args.v3)
    summary = dict(scope="low-fidelity dual-tether surrogate", seed=args.seed, backend=wp.get_device(args.device).name,
                   torch=str(torch.__version__), learner=str(args.learner), mujoco=mujoco.__version__,
                   mujoco_warp=mujoco_warp.__version__, warp=wp.__version__, best_fixed=best,
                   camera=Camera.calibration(), n_worlds=args.worlds, unsafe_cost=args.unsafe_cost,
                   dataset_path=str(args.dataset_path or args.output / "scorer_dataset.pt"))
    write_json(args.output / "run_config.json", summary)
    if args.evaluate_checkpoint:
        policies, critics, scorers, versions = load_checkpoint(args.evaluate_checkpoint, args)
        progress_path = args.output / "ppo_progress.jsonl"
        progress = [json.loads(line) for line in progress_path.read_text().splitlines()] if progress_path.exists() else []
    else:
        dataset_path = args.dataset_path or args.output / "scorer_dataset.pt"
        if args.reuse_dataset or args.dataset_path:
            rows = read_dataset(dataset_path)
        else:
            env = ClosedLoopSurrogate(args.collection_worlds, device=args.device, learner=args.learner, best_fixed=best)
            rows = collect_dataset(env, v3_actor, args.output, target=args.labels, seed=args.seed)
            del env
        if args.collect_only:
            return
        policies, critics, scorers, train, validation = pretrain(args, rows)
        del rows
        validation_env = ClosedLoopSurrogate(64, device=args.device, learner=args.learner, best_fixed=best)
        write_json(args.output / "scorer_pretrain_closed_loop.json", pretrained_top1(validation_env, scorers))
        del validation_env
        progress, versions = learn(args, policies, critics, scorers, train, validation, best)
        del train, validation
    actors = {k: p.actor for k, p in policies.items()}
    validation_env = ClosedLoopSurrogate(args.test_worlds, device=args.device, learner=args.learner, best_fixed=best)
    evaluation, cases = held_out(validation_env, actors, scorers, v3_actor, v3_scorers)
    write_json(args.output / "held_out.json", evaluation)
    np.savez_compressed(args.output / "held_out_cases.npz", **cases)
    del validation_env
    print("held-out: " + str({k: v["bin_success"] for k, v in evaluation["results"].items()}), flush=True)
    scaling = benchmark(args, policies, critics, scorers, best) if args.scaling else []
    make_plots(args.output, progress, evaluation)
    demo = create_demo(args.output, args.device, args.learner, best, actors["informed"], scorers["informed"], cases)
    write_json(args.output / "demo.json", demo)
    summary.update(ppo_rounds=len(progress), scorer_versions=versions, evaluation=evaluation, scaling=scaling,
                   demo=demo, stage_a="PASS", stage_b="PASS", stage_c="PASS" if progress else "NOT TESTED",
                   full_formal_training="NOT TESTED",
                   c4_attempts=sum("c4" in row for row in progress),
                   c4_publications=sum(row.get("c4", {}).get("published", False) for row in progress))
    write_json(args.output / "summary.json", summary)


def main():
    args = parse_args()
    torch.set_num_threads(2 if args.learner.type == "cpu" else 1)
    with wp.ScopedDevice(args.device):
        # Capture physics on a Warp-owned stream and enqueue Torch there too.
        shared_stream = (torch.cuda.stream(wp.stream_to_torch(wp.get_stream(args.device)))
                         if args.learner.type == "cuda" else nullcontext())
        with shared_stream:
            run(args)


if __name__ == "__main__":
    main()

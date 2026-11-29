"""Training and performance evaluation for the isolated V4 iteration."""

from copy import deepcopy
from time import perf_counter
import json

import torch
import warp as wp

from ..policy_v4.dataset import read_dataset, save_dataset, write_json
from ..policy_v4.evaluation import paired_publish
from ..policy_v4.models import Critic
from ..policy_v4.rollouts import collect_grasps, on_policy, policy_try, statistics
from ..policy_v4.run import save_rollout
from ..policy_v4.training import PPO, Rows, group_split
from .history import InteractionActor, RankedScorer
from .ranking import fit, metrics
from .skin import IterEnvironment
from .validation import adaptations


def make_models(args):
    torch.manual_seed(args.seed)
    actor = InteractionActor().to(args.learner)
    critic = Critic().to(args.learner)
    scorers = {name: RankedScorer(name == "informed").to(args.learner).eval()
               for name in ("informed", "vision")}
    return actor, critic, scorers


def initialize(args, old, baseline_critics, baseline_scorers):
    actor, critic, scorers = make_models(args)
    actor.load_state_dict(old["informed"].actor.state_dict(), strict=False)
    critic.load_state_dict(baseline_critics["informed"].state_dict())
    for s in scorers.values():
        s.load_state_dict(baseline_scorers["vision"].state_dict(), strict=False)
    scorers["informed"].history_path.load_state_dict(baseline_scorers["informed"].fusion.history.state_dict())
    return actor, critic, scorers


def collect_training(args, v3, best):
    dense_path = args.output / "dense_replay.pt"
    if dense_path.exists():
        return read_dataset(dense_path)
    env = IterEnvironment(128, device=args.device, learner=args.learner, best_fixed=best)
    rng = torch.Generator(device=args.learner).manual_seed(args.seed+77)
    blocks = []
    for i, kind in enumerate(("random", "fixed", "v3", "random")):
        rows, _ = collect_grasps(env, args.seed+877+61*i, 640_000+128*i, kind=kind, v3=v3,
                                 generator=rng, branches=8, training=True)
        blocks.append(rows.to("cpu"))
        print(f"dense labels {kind} {int(rows.valid.sum())}/{rows.valid.numel()}", flush=True)
    result = Rows.join(blocks)
    save_dataset(dense_path, result)
    return result


def save(path, policy, critic, scorers, versions, epoch):
    temp = path.with_suffix(".tmp")
    torch.save(dict(version=1, actor=policy.actor.state_dict(), critic=critic.state_dict(),
                    scorers={k:v.state_dict() for k,v in scorers.items()}, scorer_versions=versions.copy(),
                    optimizer=policy.opt.state_dict(), generator=policy.rng.get_state(), round=epoch), temp)
    temp.replace(path)


def load(path, args):
    weights = torch.load(path, map_location=args.learner, weights_only=True)
    if weights["version"] != 1:
        raise ValueError("Invalid checkpoint format")
    actor, critic, scorers = make_models(args)
    actor.load_state_dict(weights["actor"])
    critic.load_state_dict(weights["critic"])
    for name, net in scorers.items():
        net.load_state_dict(weights["scorers"][name])
    return actor.eval(), critic.eval(), scorers, weights["scorer_versions"]


def refresh(args, policy, current, env, train, val, cache, epoch, profile):
    recent_train, recent_val = group_split(Rows.join(cache), args.seed+epoch, (.8,))
    g = torch.Generator().manual_seed(args.seed+epoch)
    sample = train.take(torch.randperm(len(train.groups), generator=g)[:len(recent_train.groups)])
    proposed = deepcopy(current)
    curve = fit(proposed, Rows.join([sample, recent_train]), val, args.learner, epochs=3,
                seed=args.seed, rate=.00025, recent=recent_val)
    a, b = metrics(current, val, args.learner), metrics(proposed, val, args.learner)
    x, y = metrics(current, recent_val, args.learner), metrics(proposed, recent_val, args.learner)
    paired = paired_publish(env, policy.actor, current, proposed, args.seed+epoch+70_000, 702_000+epoch*128)
    gates = dict(val_bce=b["bce"] <= a["bce"] + .025,
                 recent_rank_loss=y["pair_loss"] <= x["pair_loss"]+.003,
                 valid=paired["common"] >= .9*env.worlds and
                 paired["proposed_invalid"] <= paired["old_invalid"]+1,
                 top1=paired["proposed_success"] >= paired["old_success"],
                 gain=(x["pair_loss"]-y["pair_loss"] > .003 or
                       paired["proposed_success"] > paired["old_success"]))
    published = all(gates.values())
    print(f"C4 round {epoch} {profile}: {paired}, {gates}", flush=True)
    return (proposed if published else current), dict(published=published, gates=gates, paired=paired,
                historical_before=a, historical_after=b, recent_before=x, recent_after=y, curve=curve)


def train(args, guard, old_policies, old_critics, old_scorers, v3_actor, best):
    guard.phase = "scorer_data"
    historical = read_dataset(args.archived / "scorer_dataset.pt")
    train_old, val_old, test_old = group_split(historical, 27415)
    del historical
    dense = collect_training(args, v3_actor, best)
    train_new, val_new = group_split(dense, args.seed, (.8,))
    train_data = Rows.join([train_old, train_new])
    val_data = Rows.join([val_old, val_new])
    del dense, train_old, train_new, val_old, val_new
    groups = [set(x.groups.tolist()) for x in (train_data, val_data, test_old)]
    if any(a & b for a, b in ((groups[0],groups[1]), (groups[0],groups[2]), (groups[1],groups[2]))):
        raise RuntimeError("Grasp supervision groups are not disjoint")
    write_json(args.output / "groups.json", dict(
        train_states=sorted(groups[0]), validation_states=sorted(groups[1]), historical_test_states=sorted(groups[2]),
        labels={k:int(rows.valid.sum()) for k, rows in
                (("train", train_data), ("validation", val_data), ("historical_test", test_old))}))
    actor, critic, scorers = initialize(args, old_policies, old_critics, old_scorers)
    policy = PPO(actor, critic, seed=args.seed)
    guard.phase = "scorer_pretrain"
    prepared = {}
    for profile, model in scorers.items():
        prepared[profile] = dict(before=metrics(old_scorers[profile], test_old, args.learner),
                                 curve=fit(model, train_data, val_data, args.learner, epochs=args.scorer_epochs,
                                           seed=args.seed, rate=.00055),
                                 after=metrics(model, test_old, args.learner))
        print(f"pretrain {profile}: {prepared[profile]['after']}", flush=True)
    write_json(args.output / "scorer_pretrain.json", prepared)
    del test_old
    versions = dict.fromkeys(scorers, 1)
    save(args.output / "pretrained.pt", policy, critic, scorers, versions, 0)

    guard.phase = "ppo"
    env = IterEnvironment(args.worlds, device=args.device, learner=args.learner, best_fixed=best)
    publish_env = IterEnvironment(64, device=args.device, learner=args.learner, best_fixed=best)
    cache = []
    with (args.output / "ppo_progress.jsonl").open("w", buffering=1) as log:
        for epoch in range(1, args.rounds+1):
            seed, base = args.seed+151*epoch, 2_000_000+4096*epoch
            r, rows, audit, unsafe, time_cost = on_policy(env, policy, scorers["informed"], seed, base, .10,
                                                          counterfactual=True)
            physical = statistics(audit, r.reward, unsafe)
            if physical["invalid_rate"] > .05:
                write_json(args.output / "physics_circuit_breaker.json", dict(round=epoch, **physical))
                raise RuntimeError("Physics-invalid rate exceeded 5 percent")
            cache.append(rows.to("cpu"))
            cache = cache[-3:]
            before = adaptations(actor, r.seq, r.action_mask[:,1].any(1), seed)
            row = dict(round=epoch, versions_before=versions.copy(), rollout=physical, h0=before,
                       ppo=policy.update(r, batch_size=128),
                       rollout_labels=int(rows.valid.sum()), time_cost=time_cost.tolist())
            if epoch == args.rounds:
                save_rollout(args.output / "rollout_last.pt", r, rows, audit, env.camera, epoch-1,
                             versions["informed"])
            del r, rows, audit
            if epoch % 3 == 0:
                row["scorer_refresh"] = {}
                for profile in scorers:
                    scorers[profile], refresh_result = refresh(args, policy, scorers[profile], publish_env,
                        train_data, val_data, cache, epoch, profile)
                    row["scorer_refresh"][profile] = refresh_result
                    if refresh_result["published"]:
                        versions[profile] += 1
            row["versions_after"] = versions.copy()
            log.write(json.dumps(row, allow_nan=False) + "\n")
            save(args.output / "policy_last.pt", policy, critic, scorers, versions, epoch)
            print(f"PPO {epoch}: bin {physical['bin_success']:.3f}, contact {physical['diagnostic_contact']:.3f}, "
                  f"H0 {before.get('active_only_mean_delta_mm', float('nan')):.3f}mm", flush=True)
    return actor.eval(), critic.eval(), scorers, versions


def benchmark(args, guard, actor, critic, scorer, best, *, diagnostic_rgb=False, fixed_work=False):
    results = []
    for n in ((2048,) if diagnostic_rgb else (512, 2048)):
        guard.phase = f"benchmark_dual_{n}" if diagnostic_rgb else f"benchmark_{n}"
        policy = PPO(deepcopy(actor), deepcopy(critic), seed=args.seed+n)
        if fixed_work:
            # Equalize backpropagation work with the archived 2048-world run:
            # freeze numerical weights in this benchmark only, preventing
            # early KL stops without skipping any PPO computation.
            for group in policy.opt.param_groups:
                group["lr"] = 0.
        env = IterEnvironment(n, device=args.device, learner=args.learner, best_fixed=best, timed=True,
                              diagnostic_rgb=diagnostic_rgb)
        warmup, *_ = on_policy(env, policy, scorer, args.seed+4, 5_200_000, .10)
        del warmup
        env.timing.clear()
        torch.cuda.reset_peak_memory_stats(args.learner)
        wp.synchronize_device(env.device)
        start = perf_counter()
        r, rows, audit, _, _ = on_policy(env, policy, scorer, args.seed+7, 5_250_000, .10)
        wp.synchronize_device(env.device)
        sample_duration = perf_counter()-start
        with env.time("ppo"):
            update = policy.update(r, batch_size=128)
        total = perf_counter()-start
        valid = int(r.valid.sum())
        if fixed_work and update["optimizer_steps"] != 4 * ((valid+127) // 128):
            raise RuntimeError("The fixed-work benchmark did not complete every PPO minibatch")
        # One offline render pass on the held scene, measured independently
        # of the learner timing. The hot path already updated its mesh.
        with env.time("physical_skin_capture"):
            a = env.skin.capture()
        stats = dict(envs=n, valid=valid, total_seconds=total, collect_seconds=sample_duration,
                     valid_per_minute=60*valid/total, phases=env.timing.copy(),
                     diagnostic_rgb_each_boundary=diagnostic_rgb,
                     ppo_optimizer_steps=update["optimizer_steps"], fixed_ppo_work=fixed_work,
                     skin_vertices_per_env=env.skin.vertices.shape[1],
                     peak_torch_mib=torch.cuda.max_memory_allocated(args.learner)/1024**2)
        results.append(stats)
        name = "scaling_dual.json" if diagnostic_rgb else "scaling_fixed_work.json" if fixed_work else "scaling.json"
        write_json(args.output / name, results)
        print(f"Benchmark {n}: {stats['valid_per_minute']:.0f} valid/min", flush=True)
        del a, env, policy, r, rows, audit
        torch.cuda.empty_cache()
    return results

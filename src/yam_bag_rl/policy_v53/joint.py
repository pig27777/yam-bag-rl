"""Alternating 42-round RLOO with an independently frozen Selector context."""

from collections import defaultdict
from time import perf_counter
import json
import math

import torch

from ..policy_v5.models import masked_categorical
from ..policy_v5.ppo import continuous_logp
from ..policy_v51.experiment import round_stats
from ..policy_v51.run import write
from ..policy_v51.training import RecurrentPPO, Rollout
from ..policy_v52.stage1 import ROLES, measure
from .environment import SweepEnvironment
from .model import AlternatingCritic, AlternatingPolicy
from .refresh import BATCH, completed_refresh, configure, development, development_envs

TRAIN_SEED = 535703
TRAIN_BASE = 63_000_000
ROUNDS = 42
BATCHES = 4
PHASES = (("A", 1, 14, 1., .40), ("B", 15, 30, 1., .25), ("C", 31, 42, .20, .05))


class AlternatingPPO(RecurrentPPO):
    def __init__(self, policy, critic):
        super().__init__(policy, critic, TRAIN_SEED, .15, "joint",
                         policy_ranking=True, safety_cost_only=True)
        selector = set(policy.selector_parameters())
        actor = {*policy.actor0.parameters(), *policy.actor1.parameters(), policy.logstd0, policy.logstd1}
        self.groups = ([p for p in policy.parameters() if p not in selector and p not in actor],
                       [p for p in policy.parameters() if p in actor],
                       list(policy.selector_parameters()), list(critic.parameters()))
        self.nominal_lr = (5.e-5, 1.e-4, 3.e-4, 3.e-4)
        self.reset_phase()

    def reset_phase(self):
        self.opt = torch.optim.Adam([dict(params=params, lr=rate)
                                     for params, rate in zip(self.groups, self.nominal_lr, strict=True)])
        self.guard_scale = [1.] * len(self.groups)

    def schedule(self, phase, round_number):
        _, first, last, begin, end = phase
        u = (round_number - first) / (last - first)
        multiplier = end + .5 * (begin - end) * (1. + math.cos(u * math.pi))
        rates = [n * multiplier * guard for n, guard in zip(self.nominal_lr, self.guard_scale, strict=True)]
        for group, rate in zip(self.opt.param_groups, rates, strict=True):
            group["lr"] = rate
        return multiplier, rates

    @torch.no_grad()
    def collect(self, env, branches, seed, base, *, probe="policy", alternate=0, selector_only=False):
        batch, out, stats = super().collect(env, branches, seed, base, probe=probe,
                                            alternate=alternate, selector_only=selector_only)
        validity = out["physics_validity"].bool()
        unsafe = (out["rigid_collision"] > 0) | ((out["probe_cutoff"] == 2) & ~out["abstained"]) | ~validity
        reward = (out["task_success"] - .15 * unsafe).mean() - .04 * (
            stats["step0_unload"] + stats["step1_unload"])
        log, mass, _ = masked_categorical(batch.old_logits, batch.inputs.candidate_mask)
        cat = -(log * mass).sum(1) / batch.inputs.candidate_mask.sum(1).clamp_min(2).log()
        # On-policy Monte Carlo entropy in the bounded action coordinates.
        active = batch.step_valid[:, :2]
        axes = self.policy.action_mask.sum(1)
        differential = -continuous_logp(batch.old_mean, batch.old_std, batch.raw, self.policy.action_mask) / axes
        summary = (differential * active).sum(0) / active.sum(0).clamp_min(1)
        stats.update(on_policy_return=reward, entropy=torch.cat((summary, cat.mean()[None])))
        return batch, out, stats


def load_role(args, role, checkpoint):
    state = torch.load(checkpoint, map_location=args.device, weights_only=True)
    if state["role"] != role:
        raise RuntimeError(f"Checkpoint role mismatch for {role}")
    policy = AlternatingPolicy(args.config, force_kin=role == "independent_kin").to(args.device)
    critic = AlternatingCritic().to(args.device)
    policy.load_state_dict(state["policy"])
    critic.load_state_dict(state["critic"])
    return policy, critic, state


def save(path, payload):
    bu = path.with_suffix(".tmp")
    torch.save(payload, bu)
    bu.replace(path)


def summarize_updates(update, rates, trainer):
    current = [group["lr"] for group in trainer.opt.param_groups]
    trainer.guard_scale = [old * rate / planned for old, rate, planned in
                           zip(trainer.guard_scale, current, rates, strict=True)]
    return sum(epoch["disposition"] == "rollback" for epoch in update["epochs"])


def selection_score(row):
    dev = row["development"]
    return dev["top1_success"], -dev["top1_regret"], dev["policy_pairwise_accuracy"], row["round"]


def slope(rows, key):
    values = [row[key] for row in rows[-5:]]
    if len(values) < 5:
        return None
    return sum((i-2)*value for i, value in enumerate(values)) / 10.


def recover_progress(args, role, root):
    log = args.output / "ppo_progress.jsonl"
    entries = [json.loads(line) for line in log.read_text().splitlines()] if log.is_file() else []
    rows = [row for row in entries if row["role"] == role]
    files = sorted(root.glob("round_[0-9][0-9][0-9].pt"))
    if len(files) == len(rows) + 1:
        saved = torch.load(files[-1], map_location="cpu", weights_only=True)["record"]
        if saved["role"] != role or saved["round"] != len(rows) + 1:
            raise RuntimeError(f"The interrupted checkpoint for {role} is inconsistent")
        with log.open("a") as stream:
            stream.write(json.dumps(saved, allow_nan=False) + "\n")
        rows.append(saved)
    if len(files) != len(rows) or [row["round"] for row in rows] != list(range(1, len(rows)+1)):
        raise RuntimeError(f"The round log and checkpoint sequence for {role} disagree")
    return rows, log


def train_role(args, memory, role, refresh, through):
    root = args.output / "joint" / role
    root.mkdir(parents=True, exist_ok=True)
    rows, log = recover_progress(args, role, root)
    if len(rows) == ROUNDS:
        return selection_summary(rows)
    if len(rows) >= through:
        return None
    policy, critic, _ = load_role(args, role, refresh["roles"][role]["checkpoint"])
    trainer = AlternatingPPO(policy, critic)
    fixed = role.startswith("fixed")
    probe = "fixed" if fixed else "policy"
    env = SweepEnvironment(BATCH, args.device, args.config)
    env.scaled = role != "fixed_absolute_matched_selector"
    env.set_domain("iid", .15)
    env.sensor_mode = "mixed"
    branches = SweepEnvironment(4 * BATCH, args.device, args.config, camera=False)
    dev, dev_branches = development_envs(args, role)
    average = None
    for phase in PHASES:
        name, start_round, stop_round, _, _ = phase
        if len(rows) >= stop_round or through < start_round:
            continue
        policy.set_phase(name, fixed=fixed)
        trainer.reset_phase()
        average = None
        if rows:
            replay = rows[-1]
            if len(rows) == start_round - 1:
                section = [row for row in rows if row["phase"] == replay["phase"]]
                handoff = max(section, key=selection_score)
                state = torch.load(handoff["checkpoint"], map_location=args.device, weights_only=True)
                policy.load_state_dict(state["deployment"])
                critic.load_state_dict(state["critic"])
                rng_state = torch.load(replay["checkpoint"], map_location="cpu", weights_only=True)
                trainer.rng.set_state(rng_state["ppo_rng"].cpu())
                trainer.coverage_rng.set_state(rng_state["coverage_rng"].cpu())
                write(root / f"handoff_{name}.json", dict(development_selected_round=handoff["round"],
                                                         from_phase=handoff["phase"], score=selection_score(handoff)))
            else:
                state = torch.load(replay["checkpoint"], map_location=args.device, weights_only=True)
                policy.load_state_dict(state["policy"])
                critic.load_state_dict(state["critic"])
                trainer.opt.load_state_dict(state["optimizer"])
                trainer.rng.set_state(state["ppo_rng"].cpu())
                trainer.coverage_rng.set_state(state["coverage_rng"].cpu())
                trainer.guard_scale = state["guard_scale"]
        if name != "A" or fixed:
            average = torch.optim.swa_utils.AveragedModel(policy,
                multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(.85))
            if rows and rows[-1]["phase"] == name:
                average.load_state_dict(state["ema"])
            else:
                average.update_parameters(policy)
        frozen = {key: val.detach().clone() for key, val in policy.named_parameters() if not val.requires_grad}

        for round_number in range(max(len(rows)+1, start_round), min(through, stop_round)+1):
            started = perf_counter()
            memory.phase = f"{role}_{name}_round_{round_number}"
            policy.train()
            multiplier, rates = trainer.schedule(phase, round_number)
            batches, distances, metrics = [], [], defaultdict(list)
            for j in range(BATCHES):
                i = (round_number - 1) * BATCHES + j
                data, _, stats = trainer.collect(env, branches, TRAIN_SEED + i, TRAIN_BASE + BATCH * i,
                                                  probe=probe, alternate=i, selector_only=fixed or name == "B")
                batches.append(data)
                distances.append(env.physical_preparation()[0])
                for key, value in stats.items():
                    metrics[key].append(value)
            grouped = round_stats(metrics)
            if grouped["valid"] < .98:
                raise RuntimeError(f"{role} physical validity was below 98% in round {round_number}")
            old = Rollout.join(batches)
            if name == "A" and not fixed:
                old.step_valid[:, 2] = False
            update = trainer.update(old, minibatch=BATCH, epochs=3)
            rolled_back = summarize_updates(update, rates, trainer)
            for key, value in policy.named_parameters():
                if key in frozen and not torch.equal(value, frozen[key]):
                    raise RuntimeError(f"Frozen parameter changed in stage {name}: {key}")
            if average is not None and update["accepted_updates"]:
                average.update_parameters(policy)
            deployment = (policy if average is None else average.module).eval()
            panel, physics = development(deployment, dev, dev_branches, probe=probe)
            measured = measure(deployment, panel)
            ckpt = root / f"round_{round_number:03}.pt"
            row = dict(role=role, phase=name, round=round_number, checkpoint=str(ckpt),
                       prefix_worlds=BATCH, on_policy_terminal_trajectories=BATCH*BATCHES*4,
                       independent_coverage_executions=grouped["coverage_executed"],
                       on_policy_mean_return=grouped["on_policy_return"],
                       policy_entropy=grouped["entropy"], bag_motion_mm=grouped["parcel_displacement_mm"],
                       bag_motion_median_mm=float(torch.cat(distances).quantile(.5)) * 1000.,
                       top1=measured["top1_success"], regret=measured["top1_regret"],
                       macro1_command_mm=grouped["command_mm"], macro1_terminal_net_mm=grouped["actual_net_mm"],
                       macro0_unload_rate=grouped["step0_unload"], macro1_unload_rate=grouped["step1_unload"],
                       macro1_effective_rate=grouped["step1_effective"],
                       development=measured, development_physics=physics, train=grouped, ppo=update,
                       frozen_parameter_count=len(frozen), optimizer_updates_rolled_back_epochs=rolled_back,
                       learning_rate_multiplier=multiplier, learning_rates=rates, device_peak_mib=memory.peak_mib,
                       wall_seconds=perf_counter()-started)
            row["slope_5_rounds"] = {key: slope([*rows, row], key) for key in
                                    ("on_policy_mean_return", "bag_motion_mm", "top1", "regret")}
            save(ckpt, dict(policy=policy.state_dict(), deployment=deployment.state_dict(),
                            critic=critic.state_dict(), optimizer=trainer.opt.state_dict(),
                            ema=None if average is None else average.state_dict(), role=role,
                            round=round_number, phase=name, config=args.config, record=row,
                            ppo_rng=trainer.rng.get_state(), coverage_rng=trainer.coverage_rng.get_state(),
                            guard_scale=trainer.guard_scale))
            with log.open("a") as stream:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
            rows.append(row)
            print(role, name, round_number, "top1", measured["top1_success"], "regret", measured["top1_regret"],
                  "bag mean/median mm", row["bag_motion_mm"], row["bag_motion_median_mm"],
                  "return", row["on_policy_mean_return"], "rollback", rolled_back,
                  flush=True)
    return selection_summary(rows) if len(rows) == ROUNDS else None


def selection_summary(rows):
    if len(rows) != ROUNDS or any(row["on_policy_terminal_trajectories"] != 8192 for row in rows):
        raise RuntimeError("The 42-round trajectory budget is incomplete")
    if any(not sum(r["ppo"]["accepted_updates"] for r in rows if r["phase"] == phase[0]) for phase in PHASES):
        raise RuntimeError("A training phase has no accepted updates")
    panels = {phase[0]: [row for row in rows if row["phase"] == phase[0]] for phase in PHASES}
    phase_stats = {key: dict(first=panel[0], last=panel[-1], best=max(panel, key=selection_score))
                   for key, panel in panels.items()}
    lowest_b_regret = min(row["regret"] for row in panels["B"])
    return dict(best=max(rows, key=selection_score), stages=phase_stats, total_rounds=len(rows),
                on_policy_terminal_trajectories=sum(row["on_policy_terminal_trajectories"] for row in rows),
                independent_coverage_executions=sum(row["independent_coverage_executions"] for row in rows),
                stage_b_regret_min=lowest_b_regret, stage_b_regret_target=lowest_b_regret <= .15,
                lock_window=[1, 42])


def run(args, memory):
    configure(args)
    refresh = completed_refresh(args.output)
    tests = (args.output / "unit_tests_final.log").read_text()
    if "70 passed" not in tests or " failed" in tests:
        raise RuntimeError("Joint training requires the 70-test full regression")
    target = args.output / "joint_selection.json"
    records = json.loads(target.read_text())["roles"] if target.is_file() else {}
    for role in ((args.role,) if args.role else ROLES):
        result = train_role(args, memory, role, refresh, args.through_round or ROUNDS)
        if result is not None:
            records[role] = result
        write(target, dict(status="PASS" if len(records) == len(ROLES) else "IN_PROGRESS", roles=records, rounds=ROUNDS))
        torch.cuda.empty_cache()

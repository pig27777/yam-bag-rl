"""Refresh candidate supervision on physically accepted V5.3 Sweep snapshots."""

from time import perf_counter
import json

import torch

from ..policy_v5.models import Inputs
from ..policy_v5.ppo import masked_bce
from ..policy_v5.rollout import collect_prefix
from ..policy_v51.evaluate import diagnostic_donors, offline_groups
from ..policy_v51.run import write
from ..policy_v52.stage1 import ROLES, all_labels, dataset_metrics, dropout, measure, strata, weighted_pairwise
from .environment import SweepEnvironment
from .inputs import warm_checkpoint
from .model import AlternatingCritic, AlternatingPolicy
from .run import DEV, WORLDS

BATCH = 512
PREFIXES = 8192
EPOCHS = 32
TRAIN_SEED = 533501
TRAIN_BASE = 62_000_000
COVERAGE_CYCLE = ("fixed", "none", "fixed", "small", "fixed", "medium", "fixed", "large")


def require_pass(path):
    result = json.loads(path.read_text())
    if result["status"] != "PASS":
        raise RuntimeError(f"{path.name} has not passed")
    return result


def completed_refresh(output):
    result = json.loads((output / "stage1_refresh_audit.json").read_text())
    if result["status"] != "COMPLETE" or set(result["roles"]) != set(ROLES):
        raise RuntimeError("The matched Selector refresh budget is incomplete")
    return result


def configure(args):
    phase1 = require_pass(args.output / "phase1_sweep_audit.json")
    if args.config["sweep_v53"] != phase1["settings"] or args.config["fixed_plan_v53"] != phase1["fixed_plan"]:
        raise RuntimeError("The training Sweep configuration differs from the safety audit")
    return phase1


def initialize(args, role):
    original = warm_checkpoint(role)
    state = torch.load(original, map_location=args.device, weights_only=True)
    policy = AlternatingPolicy(args.config, force_kin=role == "independent_kin").to(args.device)
    critic = AlternatingCritic().to(args.device)
    policy.load_v52(state["policy"])
    critic.load_state_dict(state["critic"])
    plan = args.config["fixed_plan_v53"]
    policy.initialize_sweep(plan["press"], plan["sweep"])
    return policy, critic, original


class CoverageEnvironment(SweepEnvironment):
    mode = "fixed"

    def fixed_action(self, step, template):
        action = super().fixed_action(step, template)
        if self.mode == "fixed":
            return action
        rng = self.coverage_rng
        if step == 0:
            shake = torch.rand((len(action), 2), device=action.device, generator=rng) - .5
            action[:, :2] += .30 * shake
            return action.clamp(-.96, .96)
        low, high = {"small": (.008, .015), "medium": (.016, .026), "large": (.026, .035)}[self.mode]
        angle = torch.rand(len(action), device=action.device, generator=rng) * torch.pi * 2.
        direction = torch.stack((angle.cos(), angle.sin()), dim=1)
        limits = (self.sweep_scale / direction.abs().clamp_min(.001)).amin(1)
        target = low + (limits.clamp(low, high) - low) * torch.rand(len(action), device=action.device, generator=rng)
        action[:, 9:11] = target[:, None] * direction / self.sweep_scale.clamp_min(.005)
        return action.clamp(-.98, .98)


@torch.no_grad()
def capture(args, memory, policy, role):
    train = CoverageEnvironment(BATCH, args.device, args.config)
    train.coverage_rng = torch.Generator(device=args.device).manual_seed(TRAIN_SEED + 1)
    train.scaled = role != "fixed_absolute_matched_selector"
    train.sensor_mode = "complete"
    train.set_domain("iid", .15)
    branches = SweepEnvironment(BATCH * 4, args.device, args.config, camera=False)
    inputs, successes, valid, groups, metadata, slips = [], [], [], [], [], []
    episodes = []
    for i in range(PREFIXES // BATCH):
        memory.phase = f"{role}_coverage_{i + 1}"
        train.mode = "fixed" if role.startswith("fixed") else COVERAGE_CYCLE[i % len(COVERAGE_CYCLE)]
        prefix = collect_prefix(train, policy, TRAIN_SEED + i, TRAIN_BASE + i * BATCH,
                                probe="none" if train.mode == "none" else "fixed", training=True)
        y, mask, slipped = all_labels(train, branches, prefix)
        group, parameters = offline_groups(train, train.own(train.scene.regime))
        inputs.append(prefix.inputs)
        successes.append(y)
        valid.append(mask)
        groups.append(group)
        metadata.append(parameters)
        slips.append(slipped)
        episodes.append(dict(batch=i + 1, mode=train.mode, physical_labels=int(mask.sum()), positives=int(y.sum())))
        print(role, "coverage", i + 1, "of", PREFIXES // BATCH, episodes[-1], flush=True)
    y, mask, group, parameters, slipped = map(torch.cat, (successes, valid, groups, metadata, slips))
    weights = torch.ones(len(y), device=y.device)
    groups_for_fit = strata(group, parameters)
    for key in ("flat_full", "thick_32_to_45", "heavy_400_to_500", "strong_eccentric"):
        subset = groups_for_fit[key]
        weights += .25 * subset / subset.float().mean().clamp_min(.06)
    report = dict(prefixes=len(y), valid_labels=int(mask.sum()), batches=episodes,
                  strata=dataset_metrics((y, mask), group, parameters, slipped),
                  physics_steps=train.macro_steps + branches.macro_steps)
    return Inputs.join(inputs), y, mask, weights.clamp_max(4.), report


@torch.no_grad()
def development(policy, env, branches, probe):
    prefix = collect_prefix(env, policy, *DEV, probe=probe)
    group, params = offline_groups(env, env.own(env.scene.regime))
    y, mask, slips = all_labels(env, branches, prefix)
    actual = prefix.raw.tanh()
    donor, matched, distance = diagnostic_donors(prefix.inputs, prefix.active, group, True, actual=actual)
    displacement, fold = env.physical_preparation()
    valid = prefix.active & (prefix.private[:, 2, 46] == 0.)
    groups = {"all": torch.ones_like(valid), "flat_full": group == 3, "heavy": params[:, 4] >= .4}
    physics = {name: dict(states=int(keep.sum()), bag_mm=float(displacement[keep].mean()) * 1000.,
                          bag_median_mm=float(displacement[keep].quantile(.5)) * 1000.,
                          fold_mm=float(fold[keep].mean()) * 1000.,
                          succeeded_sweep_fraction=float(valid[keep].float().mean()))
               for name, keep in groups.items() if keep.any()}
    return (prefix.inputs, y, mask, group, params, donor, matched, distance, slips), physics


def development_envs(args, role):
    env = SweepEnvironment(WORLDS, args.device, args.config)
    env.set_domain("iid", 0.)
    env.scaled = role != "fixed_absolute_matched_selector"
    env.sensor_mode = "complete"
    return env, SweepEnvironment(WORLDS * 4, args.device, args.config, camera=False)


def gates(metrics):
    contrast = metrics["cross"]
    return dict(top1=metrics["top1_success"] >= .64,
                pairwise=metrics["policy_pairwise_accuracy"] >= .86,
                cross=contrast["delta"] is not None and contrast["delta"] > 0.)


def top_choice_loss(logits, labels, observed, weights):
    positives = labels.bool() & observed
    mixed = positives.any(1) & (observed & ~positives).any(1)
    all_scores = logits.masked_fill(~observed, -1.e4).logsumexp(1)
    success_scores = logits.masked_fill(~positives, -1.e4).logsumexp(1)
    weighted = weights * mixed
    return ((all_scores - success_scores) * weighted).sum() / weighted.sum().clamp_min(1.)


def fit(args, memory, role):
    start = perf_counter()
    policy, critic, original = initialize(args, role)
    policy.set_phase("B")
    x, y, mask, weights, info = capture(args, memory, policy, role)
    dev, branches = development_envs(args, role)
    paired, physics = development(policy, dev, branches, probe="fixed")
    before = measure(policy, paired)
    projection = set(policy.selector_history.effort_proj.parameters())
    others = [p for p in policy.selector_parameters() if p not in projection]
    optimizer = torch.optim.AdamW((dict(params=others, weight_decay=.02),
                                   dict(params=list(projection), weight_decay=.15)), lr=2.e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS, eta_min=2.e-5)
    ema = torch.optim.swa_utils.AveragedModel(policy, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(.99))
    rng = torch.Generator(device=args.device).manual_seed(TRAIN_SEED + 2)
    role_dir = args.output / "refresh" / role
    role_dir.mkdir(parents=True, exist_ok=True)
    write(role_dir / "coverage.json", info)
    rows, best = [], None
    for epoch in range(1, EPOCHS + 1):
        memory.phase = f"{role}_refresh_{epoch}"
        policy.train()
        for i, indices in enumerate(torch.randperm(len(y), generator=rng, device=y.device).split(192)):
            inputs = dropout(x.take(indices), TRAIN_SEED + 1000 * epoch + i, args.config["effort"])
            heads = policy(inputs)
            labels, observed = y[indices], mask[indices]
            bce = masked_bce(heads.success, labels, observed)
            rank = weighted_pairwise(heads.logits, labels, observed, weights[indices])
            calibration = masked_bce(heads.logits, labels, observed)
            choice = top_choice_loss(heads.logits, labels, observed, weights[indices])
            loss = bce + rank + .25 * calibration + .60 * choice
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.selector_parameters(), .5, error_if_nonfinite=True)
            optimizer.step()
            ema.update_parameters(policy)
        schedule.step()
        metrics = measure(ema.module.eval(), paired)
        passed = gates(metrics)
        row = dict(epoch=epoch, metrics=metrics, gates=passed)
        rows.append(row)
        score = (all(passed.values()), metrics["top1_success"], metrics["policy_pairwise_accuracy"])
        if epoch >= 24 and (best is None or score > best[0]):
            best = (score, row, {key: value.detach().clone() for key, value in ema.module.state_dict().items()})
        write(role_dir / "progress.json", rows)
        print(role, "refresh", epoch, metrics["top1_success"], metrics["policy_pairwise_accuracy"], passed, flush=True)

    _, selected, weights_state = best
    report = dict(status="PASS" if all(selected["gates"].values()) else "FAIL", chosen=selected, initial=before,
                  coverage=info, source_checkpoint=str(original), development_physics=physics, elapsed_s=perf_counter()-start)
    checkpoint = (args.output if role == "full" else role_dir) / "stage1_refreshed.pt"
    temporary = checkpoint.with_suffix(".tmp")
    torch.save(dict(policy=weights_state, critic=critic.state_dict(), epoch=selected["epoch"],
                    role=role, config=args.config, development=selected["metrics"]), temporary)
    temporary.replace(checkpoint)
    report["checkpoint"] = str(checkpoint)
    return report


def run(args, memory):
    configure(args)
    target = args.output / "stage1_refresh_audit.json"
    records = json.loads(target.read_text())["roles"] if target.is_file() else {}
    for role in ((args.role,) if args.role else ROLES):
        if role in records:
            continue
        results = fit(args, memory, role)
        records[role] = results
        status = "COMPLETE" if len(records) == len(ROLES) else "IN_PROGRESS"
        write(target, dict(status=status, roles=records, epochs=EPOCHS, prefix_budget=PREFIXES,
                           frozen_upstream=True, use_visual_cnn=False))
        torch.cuda.empty_cache()

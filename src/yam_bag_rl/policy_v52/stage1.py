"""Train a fresh geometry-only Selector on wide-distribution physical labels."""

from copy import deepcopy
from dataclasses import replace
import json
import math
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from ..policy_v5.evaluation import choices, paired
from ..policy_v5.models import Critic, Inputs
from ..policy_v5.ppo import masked_bce
from ..policy_v5.rollout import collect_prefix, fork, label_executions
from ..policy_v51.effort import AdaptivePolicy, MaskedHistory, mask_observation, sample_masks, telemetry_mask
from ..policy_v51.environment import sweep_limits
from ..policy_v51.evaluate import diagnostic_donors, gate_quantities, history_variant, offline_groups
from ..policy_v51.run import write
from ..policy_v51.training import pairwise
from .environment import WideEnvironment

WORLD_BATCH = 512
PREFIX_BUDGET = 12_288
DEVELOPMENT_STATES = 256
EPOCHS = 56
RESIDUAL_CAP = .25
TRAIN_BASE = 54_000_000
TRAIN_SEED = 521167
DEV_BASE = 55_000_000
DEV_SEED = 522911
ROLES = ("full", "independent_kin", "fixed_absolute_matched_selector", "fixed_scaled_matched_selector")


class BoundedSelectorHistory(MaskedHistory):
    def views(self, obs, kin_only=False):
        kin, effort, gate, residual = super().views(obs, kin_only)
        upper = RESIDUAL_CAP * kin.norm(dim=-1, keepdim=True)
        scale = (upper / residual.norm(dim=-1, keepdim=True).clamp_min(1.e-8)).clamp_max(1.)
        return kin, effort, gate, residual * scale


class WidePolicy(AdaptivePolicy):
    def __init__(self, config, *, force_kin=False):
        super().__init__(force_kin=force_kin)
        self.selector_history = BoundedSelectorHistory()
        self.sweep_settings = config["macro_one"]
        with torch.no_grad():
            self.actor0[-1].weight.zero_()
            self.actor0[-1].bias[2] = .05
            self.actor0[-1].bias[8] = .18
            self.actor1[-1].weight.zero_()
            self.actor1[-1].bias[11] = -.18
            self.logstd1[9:11].fill_(math.log(.13))
            self.initialize_gate(-2., .005)
            self.selector_history.gate.bias.fill_(-2.)
            nn.init.normal_(self.selector_history.effort_proj.weight, std=.01)

    def step1(self, obs, h0, kin_only=False):
        mean, logstd, hidden = super().step1(obs, h0, kin_only)
        scale = sweep_limits(obs.geometry, self.sweep_settings)[:, 0]
        prior = (.023 / scale.clamp_min(.024)).atanh()
        mean = mean.clone()
        mean[:, 9] += prior
        return mean, logstd, hidden


class CoverageEnvironment(WideEnvironment):
    """Public prior and bounded randomized Try for supervised data collection."""

    mode = "fixed"

    def first(self, action):
        rng = self.plan_rng
        if self.mode in ("scaled", "light"):
            action = torch.zeros_like(action)
            action[:, :2].uniform_(-.20, .20, generator=rng)
            action[:, 2].uniform_(0., .20, generator=rng)
            action[:, 8].uniform_(0., .35, generator=rng)
        self.actual_first = action
        return super().first(action)

    def finish_try(self, action):
        if self.mode in ("scaled", "light"):
            rng = self.plan_rng
            action = torch.zeros_like(action)
            angle = torch.empty(len(action), device=action.device).uniform_(-math.pi, math.pi, generator=rng)
            direction = torch.stack((angle.cos(), angle.sin()), dim=1)
            distance_limit = (self.sweep_scale / direction.abs().clamp_min(.001)).amin(1)
            lower, upper = (.015, .040) if self.mode == "scaled" else (.004, .014)
            amount = lower + torch.rand(len(action), device=action.device, generator=rng) * (
                distance_limit.clamp(lower, upper) - lower)
            action[:, 9:11] = amount[:, None] * direction / self.sweep_scale
            action[:, 11].uniform_(-.28, .08, generator=rng)
            action[:, 3:6].uniform_(-.15, .15, generator=rng)
        self.actual_second = action
        return super().finish_try(action)


@torch.no_grad()
def all_labels(env, branches, prefix):
    mask = prefix.inputs.candidate_mask
    candidates = mask.to(torch.int8).argsort(dim=1, descending=True, stable=True)
    count = max(1, int(mask.sum(1).max()))
    fanout = branches.worlds // env.worlds
    snapshot = env.snapshot_try()
    choices_run, outcomes = [], []
    for ids in candidates[:, :count].split(fanout, dim=1):
        picks = ids.masked_fill(~mask.gather(1, ids), -1)
        if picks.shape[1] != fanout:
            picks = F.pad(picks, (0, fanout - picks.shape[1]), value=-1)
        choices_run.append(picks)
        outcomes.append(fork(prefix, branches, snapshot, picks))
    picks = torch.cat(choices_run, dim=1)
    observed = {name: torch.cat([result[name] for result in outcomes], dim=1)
                for name in ("task_success", "physics_validity", "ever_captured", "slipped_tethers")}
    success, valid = label_executions(picks, observed, mask.shape[1])
    slips = ((picks >= 0) & observed["physics_validity"].bool()
             & (observed["slipped_tethers"] > 0) & (observed["task_success"] == 0)).sum(1)
    return success, valid, slips


def strata(groups, params):
    cont = params[:, 0] > 0
    length, thick, mass = params[:, 1], params[:, 3], params[:, 4]
    eccentric = params[:, 8:10].norm(dim=1)
    return {
        "legacy": ~cont,
        "iid": cont,
        "flat_full": groups == 3,
        "short": cont & (length < .22),
        "long": cont & (length >= .29),
        "thin": cont & (thick < .018),
        "thick_32_to_45": cont & (thick >= .032),
        "heavy_400_to_500": cont & (mass >= .4),
        "strong_eccentric": cont & (eccentric >= .025),
    }


def dataset_metrics(labels, groups, params, slips):
    result = {}
    success, mask = labels
    discordant = (success.bool() & mask).any(1) & (~success.bool() & mask).any(1)
    for name, rows in strata(groups, params).items():
        result[name] = dict(prefixes=int(rows.sum()), physical_labels=int(mask[rows].sum()),
                            positives=int(success[rows].sum()),
                            discordant_prefixes=int((rows & discordant).sum()),
                            lift_transport_slips=int(slips[rows].sum()))
    return result


def get_envs(args, n, role):
    env = CoverageEnvironment(n, args.device, args.config)
    branches = WideEnvironment(n * 4, args.device, args.config, camera=False)
    env.plan_rng = torch.Generator(device=args.device).manual_seed(524093)
    env.sensor_mode = "complete"
    env.scaled = role != "fixed_absolute_matched_selector"
    return env, branches


@torch.no_grad()
def collect_training(args, memory, policy, role):
    env, branches = get_envs(args, WORLD_BATCH, role)
    env.set_domain("iid", .15)
    inputs, labels, masks, groups, params, slips = [], [], [], [], [], []
    record = []
    fixed = role.startswith("fixed")
    schedule = ("none", "scaled", "scaled", "light", "scaled", "scaled", "none", "scaled")
    for j in range(PREFIX_BUDGET // WORLD_BATCH):
        memory.phase = f"{role}_coverage_{j + 1}"
        env.mode = "fixed" if fixed else schedule[j % len(schedule)]
        seed, base = TRAIN_SEED + j, TRAIN_BASE + j * WORLD_BATCH
        prefix = collect_prefix(env, policy, seed, base, probe="none" if env.mode == "none" else "fixed",
                                training=True)
        y, mask, slip = all_labels(env, branches, prefix)
        group, param = offline_groups(env, env.own(env.scene.regime))
        inputs.append(prefix.inputs)
        labels.append(y)
        masks.append(mask)
        groups.append(group)
        params.append(param)
        slips.append(slip)
        command = env.commanded_xy.norm(dim=1) * 1000.
        row = dict(batch=j + 1, seed=seed, base=base, mode=env.mode, labels=int(mask.sum()),
                   successful_labels=int(y.sum()), slips=int(slip.sum()),
                   active=int(prefix.active.sum()), command_mm=command[prefix.active].tolist())
        record.append(row)
        print(role, "coverage", j + 1, "labels", row["labels"], "successes", row["successful_labels"], flush=True)
    y, mask, group, param, slip = map(torch.cat, (labels, masks, groups, params, slips))
    meta = dataset_metrics((y, mask), group, param, slip)
    limits = dict(prefixes=len(y), valid_labels=int(mask.sum()), strata=meta, batches=record,
                  physics_steps=env.macro_steps + branches.macro_steps)
    weights = torch.ones_like(y[:, 0])
    for key in ("flat_full", "thick_32_to_45", "heavy_400_to_500", "strong_eccentric"):
        subset = strata(group, param)[key]
        weights += .25 * subset / subset.float().mean().clamp_min(.06)
    return Inputs.join(inputs), y, mask, weights.clamp_max(4.), limits


@torch.no_grad()
def collect_development(args, policy, role):
    env, branches = get_envs(args, DEVELOPMENT_STATES, role)
    env.set_domain("iid", 0.)
    prefix = collect_prefix(env, policy, DEV_SEED, DEV_BASE, probe="fixed")
    group, param = offline_groups(env, env.own(env.scene.regime))
    y, valid, slips = all_labels(env, branches, prefix)
    commands = torch.stack((env.actual_first, env.actual_second), 1)
    donor, matched, distance = diagnostic_donors(prefix.inputs, prefix.active, group, True, actual=commands)
    return prefix.inputs, y, valid, group, param, donor, matched, distance, slips


def dropout(inputs, seed, config):
    obs = inputs.end
    bucket, _, missing, macro = sample_masks(len(obs.geometry), obs.geometry.device, seed, config, "mixed")

    def transform(boundary):
        hardware = boundary.effort_valid
        if hardware.ndim == 3:
            hardware = hardware.any(1)
        return mask_observation(boundary, telemetry_mask(boundary.phase, bucket, missing, macro, hardware))

    return replace(inputs, start=transform(inputs.start), h0=transform(inputs.h0), end=transform(inputs.end))


def weighted_pairwise(scores, labels, observed, weights):
    pair = (labels[:, :, None] > labels[:, None, :]) & observed[:, :, None] & observed[:, None, :]
    importance = pair * weights[:, None, None]
    gap = scores[:, :, None] - scores[:, None, :]
    return (F.softplus(-gap) * importance).sum() / importance.sum().clamp_min(1.)


@torch.no_grad()
def measure(policy, dev):
    inputs, y, valid, group, params, donor, matched, distance, slips = dev
    heads = policy(inputs)

    def collect(scores):
        picks = choices(scores, inputs.candidate_mask)
        usable = (picks >= 0) & valid.gather(1, picks.clamp_min(0)[:, None]).squeeze(1)
        won = y.gather(1, picks.clamp_min(0)[:, None]).squeeze(1) * usable
        return dict(task_success=won, physics_validity=usable)

    full = collect(heads.logits)
    kin = collect(policy(inputs, kin_only=True).logits)
    cross = collect(policy(history_variant(inputs, donor)).logits)
    available = full["physics_validity"]
    selected = full["task_success"].bool()
    oracle = ((y > 0) & valid).any(1)
    pair_acc = pairwise(heads.logits, y, valid)[1]
    thick, heavy = params[:, 3] >= .032, params[:, 4] >= .4

    def comparison(a, b, subset):
        keys = ("task_success", "physics_validity")
        if not (a["physics_validity"] & b["physics_validity"] & subset).any():
            return dict(n=0, delta=None, ci95=[None, None])
        return paired({k: a[k][subset] for k in keys}, {k: b[k][subset] for k in keys}, group[subset])

    return dict(n=len(y), top1_success=float(selected.float().mean()), top1_successes=int(selected.sum()),
                selected_physical_valid=int(available.sum()), same_candidate_oracle=float(oracle.float().mean()),
                top1_regret=float((oracle & ~selected).float().mean()), policy_pairwise_accuracy=float(pair_acc),
                success_head_pairwise_accuracy=float(pairwise(heads.success, y, valid)[1]),
                cross=comparison(full, cross, matched),
                cross_donor_distance=float(distance[matched].mean()) if matched.any() else None,
                effort_vs_kin=dict(iid=comparison(full, kin, torch.ones_like(matched)),
                                   thick=comparison(full, kin, thick), heavy=comparison(full, kin, heavy)),
                effort_norm=gate_quantities(policy, inputs)["selector_history"])


def stage1_gates(metrics):
    effort = metrics["effort_vs_kin"]
    return dict(top1_success=metrics["top1_success"] >= .52, top1_regret=metrics["top1_regret"] <= .25,
                pairwise_accuracy=metrics["policy_pairwise_accuracy"] >= .82,
                cross=metrics["cross"]["n"] > 0 and metrics["cross"]["ci95"][0] > 0.,
                effort=all(x["n"] > 0 and x["delta"] >= 0. for x in effort.values()))


def fit(args, memory, policy, critic, role):
    started = perf_counter()
    x, y, observed, weights, data = collect_training(args, memory, policy, role)
    role_dir = args.output / "stage1" / role
    role_dir.mkdir(parents=True, exist_ok=True)
    write(role_dir / "coverage.json", data)
    quotas = ("flat_full", "thick_32_to_45", "heavy_400_to_500", "strong_eccentric")
    if data["valid_labels"] < 150_000 or any(data["strata"][key]["discordant_prefixes"] < 128 for key in quotas):
        raise RuntimeError(f"{role} physical coverage did not meet the label or hard-case quotas")
    dev = collect_development(args, policy, role)
    fitting_subset = x.take(slice(0, 2048))
    policy.history.fit(fitting_subset.end)
    policy.selector_history.fit(fitting_subset.end)
    projection = list(policy.selector_history.effort_proj.parameters())
    other = [p for p in policy.parameters() if id(p) not in {id(q) for q in projection}]
    opt = torch.optim.AdamW((dict(params=other, weight_decay=.02),
                             dict(params=projection, weight_decay=.15)), lr=.0008)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=.00005)
    shadow = torch.optim.swa_utils.AveragedModel(
        policy, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(.99))
    rng = torch.Generator(device=args.device).manual_seed(522049)
    initial = measure(policy, dev)
    progress = []
    best = None
    for epoch in range(EPOCHS):
        memory.phase = f"{role}_stage1_epoch_{epoch + 1}"
        sums = torch.zeros(3, device=args.device)
        for k, idx in enumerate(torch.randperm(len(y), device=args.device, generator=rng).split(192)):
            batch = dropout(x.take(idx), 523501 + epoch * 1000 + k, args.config["effort"])
            heads = policy(batch)
            bce = masked_bce(heads.success, y[idx], observed[idx])
            rank = weighted_pairwise(heads.logits, y[idx], observed[idx], weights[idx])
            calibration = masked_bce(heads.logits, y[idx], observed[idx])
            loss = bce + rank + .25 * calibration
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.)
            opt.step()
            shadow.update_parameters(policy)
            sums += torch.stack((bce, rank, calibration)).detach() * len(idx)
        decay.step()
        measured = measure(shadow.module, dev)
        gates = stage1_gates(measured)
        eligible = all(gates.values())
        score = (eligible, measured["top1_success"], measured["policy_pairwise_accuracy"])
        row = dict(epoch=epoch + 1, losses=(sums / len(y)).tolist(), metrics=measured, gates=gates)
        progress.append(row)
        write(role_dir / "progress.json", progress)
        if epoch + 1 >= 48 and (best is None or score > best[0]):
            best = (score, row, deepcopy(shadow.module.state_dict()))
        print(role, "epoch", epoch + 1, "top1", measured["top1_success"],
              "rank", measured["policy_pairwise_accuracy"], flush=True)
    _, row, weights = best
    checkpoint = role_dir / "best.pt"
    torch.save(dict(policy=weights, critic=critic.state_dict(), role=role, epoch=row["epoch"]), checkpoint)
    dev_inputs, y, valid, group, params, _, _, _, slips = dev
    return dict(initial=initial, chosen=row, coverage=data,
                development=dict(states=len(dev_inputs.candidates), seed=DEV_SEED, base=DEV_BASE,
                                 strata=dataset_metrics((y, valid), group, params, slips)),
                checkpoint=str(checkpoint), wall_seconds=perf_counter() - started)


def run(args, memory):
    phase0 = json.loads((args.output / "phase0_audit.json").read_text())
    if phase0["status"] != "PASS":
        raise RuntimeError("Stage 1 requires Phase 0 PASS")
    args.config["candidate"]["approach"] = phase0["selected"]
    args.config["effort"].update(complete=.65, episode=.20, partial=.10, macro=.05)
    out = args.output / "stage1_selector_audit.json"
    if out.exists():
        raise FileExistsError(out)
    results = dict(status="RUNNING", from_scratch=True, use_visual_cnn=False,
                   seed=521879, optimizer="AdamW", epochs=EPOCHS, ema=.99,
                   selector_effort_max_norm_ratio=RESIDUAL_CAP, effort_dropout=args.config["effort"],
                   roles={})
    write(out, results)
    for role in ROLES:
        torch.manual_seed(521879)
        policy = WidePolicy(args.config, force_kin=role == "independent_kin").to(args.device)
        critic = Critic().to(args.device)
        report = fit(args, memory, policy, critic, role)
        results["roles"][role] = report
        if role == "full" and not all(report["chosen"]["gates"].values()):
            results["status"] = "FAIL"
            write(out, results)
            raise RuntimeError(f"Stage 1 admission failed: {report['chosen']['gates']}")
        write(out, results)
    results["status"] = "PASS"
    write(out, results)

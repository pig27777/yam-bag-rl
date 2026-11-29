"""Development-only physical candidate replay on shared snapshots."""

from collections import Counter
from math import radians
from time import perf_counter

import numpy as np
import torch

from scripts.diagnose_v5_root_cause import DiagnosticEnv, M, REGIMES, failure_details, mod_geometry, prefix
from ..envs.surrogate_control import GRASP_CLOSE, GRASP_PRE
from ..policy_v5.models import Policy
from ..policy_v5.rollout import fork
from .candidates import PortfolioProposals, candidate_banks, make_proposals
from .run import write


def locked_policy(output, device, kind=Policy):
    policy = kind(selector_context=True).to(device)
    state = torch.load(output / "baseline/policy_best.pt", map_location=device, weights_only=True)
    policy.load_state_dict(state["policy"])
    return policy.eval()


class GeometryEnv(DiagnosticEnv):
    def _phase(self, phase, frames=None, **kwargs):
        super()._phase(phase, frames, **kwargs)
        if GRASP_PRE <= phase <= GRASP_CLOSE:
            command = self.own(self.motion.target_position)
            actual = self.own(self.yam.data.site_xpos)[:, self.yam.robot.site]
            position_error = (command - actual).norm(dim=-1)
            if phase == GRASP_PRE:
                self.pose_errors = [position_error]
            else:
                self.pose_errors.append(position_error)

    def execute(self, picks):
        result = super().execute(picks)
        for name, errors in zip(("pre", "approach", "close"), self.pose_errors, strict=True):
            result[f"{name}_pose_error_m"] = errors
        return result


def audited_oracle(env, p, *, allowed=None, modified=None):
    legal = p.legal if allowed is None else allowed
    raw = {}
    for indices in torch.arange(32, device=legal.device).split(8):
        picks = indices.expand(len(legal), -1)
        picks = picks.masked_fill(~legal.gather(1, picks), -1)
        env.phase_data.zero_()
        if modified is None:
            outcome = fork(p, env, p.snapshot, picks)
        else:
            env.branch_from(p.snapshot, len(indices))
            env.assign(env.motion.candidates, modified.repeat(len(indices), 1, 1))
            outcome = {k: v.reshape(len(indices), len(legal)).T.contiguous()
                       for k, v in env.execute(picks.T.reshape(-1)).items()}
        for key, value in outcome.items():
            raw.setdefault(key, []).append(value.cpu().numpy())
        trace = env.phase_data.numpy().reshape(len(indices), len(legal), 12, len(M))
        raw.setdefault("terminal", []).append(trace.transpose(1, 0, 2, 3))
    return {**{key: np.concatenate(parts, 1) for key, parts in raw.items()},
            "legal": legal.cpu().numpy()}


def summarize(row, regimes):
    legal = row["legal"]
    good = legal & (row["task_success"] > 0) & (row["physics_validity"] > 0)
    summary = {}
    for idx, label in enumerate(REGIMES):
        states = np.flatnonzero(regimes == idx)
        causes = Counter()
        gaps = []
        for s, k in zip(*np.nonzero(legal & (regimes[:, None] == idx)), strict=True):
            outcome = {key: value[s, k] for key, value in row.items()
                       if key not in ("terminal", "legal")}
            fail = failure_details(row["terminal"][s, k], outcome, good[s, k])
            cause = fail["cause"]
            if not outcome["physics_validity"]:
                cause = "physics_invalid"
            causes[cause] += 1
            if cause == "pregrasp_blocked" and fail["min_core_side_gap_mm"] is not None:
                gaps.append(fail["min_core_side_gap_mm"])
        summary[label] = dict(states=len(states), oracle=int(good[states].any(1).sum()),
                              legal=int(legal[states].sum()), success_trials=int(good[states].sum()),
                              successful_counts=good[states].sum(1).tolist(),
                              failure_stages=dict(causes), executed_pose_error_mean_mm={
                                  phase: float(row[f"{phase}_pose_error_m"][states][legal[states]].mean()*1000)
                                  if legal[states].any() else None for phase in ("pre", "approach", "close")},
                              mean_blocked_core_side_gap_mm=(
                                  float(np.mean(gaps)) if gaps else None))
    return summary


def run(args, memory):
    cfg = args.config
    cohort = cfg["development"]
    worlds = args.worlds or cohort["worlds"]
    if worlds % 4:
        raise ValueError("Geometry cohort must balance all four legacy groups")
    seed, base = cohort["seed"], cohort["base"]
    policy = locked_policy(args.output, args.device)
    env = GeometryEnv(worlds, args.device, observed=True)
    forks = GeometryEnv(8*worlds, args.device)
    proposals = {name: make_proposals(env, name) for name in ("rim", "raised", "low")}
    step, results, blobs = {}, {}, {}
    started = perf_counter()

    def scan(name, p, candidate=None, mask=None):
        memory.phase = name
        begin = env.macro_steps + forks.macro_steps
        row = audited_oracle(forks, p, allowed=mask, modified=candidate)
        regimes = p.regime.cpu().numpy()
        results[name] = summarize(row, regimes)
        results[name]["physics_steps"] = env.macro_steps + forks.macro_steps - begin
        blobs.update({f"{name}_{k}": v for k, v in row.items()})
        blobs[f"{name}_candidates"] = (p.candidates if candidate is None else candidate).cpu().numpy()
        good = row["legal"] & (row["task_success"] > 0) & (row["physics_validity"] > 0)
        print(name, [(label, results[name][label]["oracle"], results[name][label]["states"])
                     for label in REGIMES], flush=True)
        write(args.output / "geometry.json", dict(seed=seed, base=base, worlds=worlds,
              groups=results, wall_s=perf_counter()-started))
        return good

    with torch.no_grad():
        no_try = prefix(env, policy, seed, base, "none")
        blobs["regime"] = no_try.regime.cpu().numpy()
        step["legacy_none"] = scan("legacy_none", no_try)
        for name, generate in proposals.items():
            cands, mask = generate(no_try.end.geometry)
            step[f"{name}_none"] = scan(f"{name}_none", no_try, cands, mask)
        failed = torch.as_tensor(~step["legacy_none"].any(1), device=args.device)
        failed &= no_try.regime == 3
        variant_success = []
        for z in (-4, 4):
            for a in (-12, 12):
                cands, mask = mod_geometry(env, no_try, z*.001, radians(a), failed)
                variant_success.append(scan(f"legacy_{z:+}mm_{a:+}deg", no_try, cands, mask))
        selected = cfg["candidate"]["edge_hypothesis"]
        for name in ("fixed", "full"):
            p = prefix(env, policy, seed, base, name)
            scan(f"legacy_{name}", p)
            cands, mask = proposals[selected](p.end.geometry)
            scan(f"{selected}_{name}", p, cands, mask)
        write(args.output / "geometry.json", dict(seed=seed, base=base, worlds=worlds, groups=results,
              selected_comparison=selected,
              replicated_geometry_probe=dict(flat_legacy_zero=int(failed.sum().item()),
                                             rescued_by_union=int(np.any(variant_success, axis=(0, 2)).sum())),
              physics_steps=env.macro_steps+forks.macro_steps, wall_s=perf_counter()-started))
        np.savez_compressed(args.output / "geometry_trials.npz", **blobs)


def fit_portfolio(path):
    """Choose global geometric coverage on the Stage A discovery cohort."""
    with np.load(path) as data:
        regime = data["regime"]
        names = ("legacy", "rim", "raised", "low", "legacy_+4mm_-12deg", "legacy_+4mm_+12deg")
        records = []
        for name in names:
            prefix = name if "mm" in name else f"{name}_none"
            mask = data[f"{prefix}_legal"]
            success = (data[f"{prefix}_task_success"] > 0) & (data[f"{prefix}_physics_validity"] > 0) & mask
            blocked = data[f"{prefix}_terminal"][:, :, 6:8, 4].max(2) > 0
            for idx in range(32):
                if idx == 0 or ("mm" in name and (idx < 8 or idx >= 28)):
                    continue
                category = (0 if idx < 8 else 1 if idx < 20 else 2 if idx < 28 else 3)
                if name in ("rim", "raised", "low"):
                    category = (0 if idx < 6 else 1 if idx < 22 else 2 if idx < 30 else 3)
                records.append((name, idx, category, success[:, idx], blocked[:, idx] & mask[:, idx]))
        covered = data["legacy_none_task_success"][:, 0].astype(float)
        selection = [("legacy", 0)]
        # Preserve support in the loose and medium grouping while putting
        # weight on the difficult rim case. No per-world template is stored.
        importance = np.where(regime == 3, 3., 1.)
        for count, family in ((7, 0), (13, 1), (8, 2), (3, 3)):
            for _ in range(count):
                choices = [item for item in records if item[2] == family and item[:2] not in selection]
                best = max(choices, key=lambda row: float((
                    importance*row[3]/(1. + covered)**1.65
                    - .025*row[4]).sum()))
                selection.append(best[:2])
                covered += best[3]
        return selection


def confirm(args, memory):
    cfg = args.config
    dev = cfg["development"]
    worlds = args.worlds or dev["worlds"]
    seed, base = dev["seed"]+1, dev["base"]+4096
    policy = locked_policy(args.output, args.device)
    env = GeometryEnv(worlds, args.device, observed=True)
    forks = GeometryEnv(8*worlds, args.device)
    config = fit_portfolio(args.output / "geometry_trials.npz")
    generator = PortfolioProposals(candidate_banks(env), config)
    results, trials = {}, {}
    started = perf_counter()
    with torch.no_grad():
        for try_mode in ("none", "fixed", "full"):
            p = prefix(env, policy, seed, base, try_mode)
            regimes = p.regime.cpu().numpy()
            trials["regime"] = regimes
            cands, mask = generator(p.end.geometry)
            for name, poses, legal in (("legacy", None, None), ("portfolio", cands, mask)):
                key = f"{name}_{try_mode}"
                memory.phase = key
                row = audited_oracle(forks, p, allowed=legal, modified=poses)
                trials.update({f"{key}_{k}": value for k, value in row.items()})
                results[key] = summarize(row, regimes)
                print(key, {r: x["oracle"] for r, x in results[key].items()}, flush=True)
    np.savez_compressed(args.output / "geometry_confirmation_trials.npz", **trials)
    write(args.output / "geometry_confirmation.json",
          dict(seed=seed, base=base, portfolio=config, groups=results,
               physics_steps=env.macro_steps+forks.macro_steps, wall_s=perf_counter()-started))

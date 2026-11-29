"""Paired development-only physical replay of visible candidate geometry."""

import json
import re
from dataclasses import replace
from time import perf_counter

import torch
import warp as wp
from ..policy_v51.effort import AdaptivePolicy
from ..policy_v5.rollout import collect_prefix, fork
from ..policy_v51.evaluate import offline_groups
from ..policy_v51.run import write
from .environment import APPROACHES, WideEnvironment
from .phase0_contacts import record_clearance, record_guard


class CandidateAudit(WideEnvironment):
    def _audit_contacts(self):
        if not hasattr(self, "clearance"):
            self.clearance = wp.zeros((self.worlds, 2, 16), dtype=float, device=self.device)
            self.guard = wp.zeros((self.worlds, 2, 3), dtype=float, device=self.device)
            self.contact_crossings = wp.zeros((self.worlds, 4), dtype=int, device=self.device)
            self.contact_previous = wp.zeros_like(self.contact_crossings)
            rim = self.model.geom("bin_wall_0")
            self.rim_z = float(rim.pos[2] + rim.size[2])
        d = self.yam.data
        self._launch(record_clearance, (self.worlds, 4), self.scene, self.workcell,
                     d.geom_xpos, d.geom_xmat, self.rim_z, self.contact_previous,
                     self.contact_crossings, self.clearance)

    def _audit_guard(self):
        self._launch(record_guard, self.worlds, self.scene, self.guard)

    def clear_audit(self):
        for value in (self.clearance, self.guard, self.contact_crossings, self.contact_previous):
            value.zero_()
        data = wp.to_torch(self.clearance)
        data[..., ::4].fill_(1.)
        data[..., 1::4].fill_(1.)


def terminal_trials(prefix, branches, snapshot):
    legal = prefix.inputs.candidate_mask
    total = []
    fanout = branches.worlds // len(legal)
    for ids in torch.arange(legal.shape[1], device=legal.device).split(fanout):
        indices = ids.expand(len(legal), -1)
        picks = indices.masked_fill(~legal.gather(1, indices), -1)
        branches.clear_audit()
        out = fork(prefix, branches, snapshot, picks)
        guard = branches.own(branches.guard)
        clear = branches.own(branches.clearance).reshape(branches.worlds, 2, 4, 4)
        minimum = clear.amin(2)
        blocked = ((guard[..., 0].amax(1) > 0)
                   | ((guard[..., 2].amax(1) > 8) & (minimum[..., 1].amin(1) <= 0))
                   | ((minimum[..., 0].amin(1) < -.001) & (guard[..., 1].amax(1) == 2)))
        blocked = blocked.reshape(fanout, -1)
        close = clear[:, 1, :, 2].amax(1)
        crossings = branches.own(branches.contact_crossings).sum(1)
        total.append(torch.stack((out["task_success"], out["physics_validity"],
                                  blocked.T & (out["ever_captured"] == 0),
                                  close.reshape(fanout, -1).T * 1000.,
                                  crossings.reshape(fanout, -1).T), dim=-1))
    return torch.cat(total, dim=1)


def cohort_metrics(rows, legal, groups):
    success, physical, blocked, close, crossings = rows.unbind(-1)
    success = success.bool() & physical.bool() & legal
    results = {}
    for name, selected in (("all", torch.ones_like(groups, dtype=torch.bool)),
                           ("flat_full", groups == 3)):
        mask = selected[:, None] & legal
        count = int(mask.sum())
        states = int(selected.sum())
        good = int((success.any(1) & selected).sum())
        failures = int((blocked.bool() & physical.bool() & mask).sum())
        results[name] = dict(states=states, legal=count, successes=good,
                             same_candidate_oracle=good / states if states else None,
                             pregrasp_blocked=failures, blocked_rate=failures / count if count else None,
                             valid_candidates=int((physical.bool() & mask).sum()),
                             close_pad_overlap_max_mm=float(close[mask].max()) if count else None,
                             bin_crossings=int((crossings * mask).sum()))
    return results


def scan(args, memory, policy, *, names, worlds, seed, base):
    env = WideEnvironment(worlds, args.device, args.config)
    fanout = 32 if worlds <= 64 else 16
    branches = CandidateAudit(worlds * fanout, args.device, args.config, camera=False)
    env.sensor_mode = "complete"
    results, trials = {}, {}
    for i, domain in enumerate(("legacy", "iid", "ood")):
        env.set_domain(domain, 1. if domain == "legacy" else 0.)
        for probe in ("none", "fixed"):
            env.proposals.configure("v51")
            prefix = collect_prefix(env, policy, seed + i, base + 8192 * i, probe=probe)
            group, _ = offline_groups(env, env.own(env.scene.regime))
            snapshot = env.snapshot_try()
            for name, profile in names.items():
                memory.phase = f"{base}_{domain}_{probe}_{name}"
                env.proposals.configure(profile)
                branches.proposals.configure(profile)
                poses, mask = env.proposals(prefix.inputs.end.geometry)
                variant = replace(prefix, inputs=replace(prefix.inputs, candidates=poses, candidate_mask=mask))
                # Preserve the exact same Try and native integration state.
                saved_candidates = snapshot[1][env.candidate_snapshot_slot]
                env.assign(saved_candidates, poses)
                rows = terminal_trials(variant, branches, snapshot)
                trials.setdefault(name, {})[(domain, probe)] = (rows.cpu(), mask.cpu(), group.cpu())
                metrics = cohort_metrics(rows, mask, group)
                results.setdefault(name, {}).setdefault(domain, {})[probe] = metrics
                print(domain, probe, name, metrics, flush=True)
    return results, trials


def fit_portfolio(trials):
    """Cover distinct outcomes with safe seam and corner variants."""
    template = trials["v51"]
    contexts = tuple(template)
    priority = torch.cat([
        torch.where(groups == 3, 1.9, 1.) * (1.6 if domain in ("iid", "ood") else 1.)
        for (domain, _), (_, _, groups) in template.items()])
    options = []
    for profile, samples in trials.items():
        values = torch.cat([samples[key][0] for key in contexts])
        masks = torch.cat([samples[key][1] for key in contexts])
        wins = values[..., 0].bool() & values[..., 1].bool() & masks
        blocked = values[..., 2].bool() & masks
        physically_unsafe = ((values[..., 3] > 1.8) | (values[..., 4] > 0)) & masks
        for idx in range(1, masks.shape[1]):
            if (masks[:, idx].any() and not physically_unsafe[:, idx].any()
                    and (profile == "v51" or 8 <= idx < 29)):
                options.append((idx, profile, wins[:, idx], blocked[:, idx], masks[:, idx]))

    covered = torch.zeros(len(priority))
    portfolio = [None]
    use_count = {}
    while options and len(portfolio) < 32:
        def score(row):
            idx, _, wins, blocked, legal = row
            gain = wins / (1 + covered).pow(2.8) - .018 * blocked + .005 * legal
            return float((priority * gain).sum()) - 1.5 * use_count.get(idx, 0)
        best = max(range(len(options)), key=lambda i: score(options[i]))
        idx, profile, wins, _, _ = options.pop(best)
        portfolio.append([idx, profile])
        covered += wins
        use_count[idx] = use_count.get(idx, 0) + 1
    return portfolio + [None] * (32 - len(portfolio))


def regression_status(output):
    path = output / "unit_tests_final.log"
    if not path.is_file():
        return dict(passed=False, runs=[])
    sections = re.split(r"Full regression [1-3]/3", path.read_text())[1:]
    runs = []
    for section in sections:
        totals = re.findall(r"(?m)^([^\n]*\d+ passed[^\n]* in [^\n]+)$", section)
        if totals:
            line = totals[-1]
            runs.append(dict(passed=int(re.search(r"(\d+) passed", line).group(1)),
                             failed=int(re.search(r"(\d+) failed", line).group(1)) if " failed" in line else 0,
                             skipped=int(re.search(r"(\d+) skipped", line).group(1)) if " skipped" in line else 0))
    return dict(passed=len(runs) == 3 and all(not (r["failed"] or r["skipped"]) for r in runs),
                runs=runs)


@torch.no_grad()
def run(args, memory):
    start = perf_counter()
    policy = AdaptivePolicy().to(args.device).eval()
    cache = args.output / "phase0_discovery_trials.pt"
    prior = args.output / "phase0_attempt2_audit.json"
    if cache.is_file() and prior.is_file():
        discovery = json.loads(prior.read_text())["discovery"]
        trials = torch.load(cache, map_location="cpu", weights_only=True)
    else:
        discovered, trials = scan(args, memory, policy, names={name: name for name in APPROACHES},
                                  worlds=40, seed=520103, base=51_000_000)
        torch.save(trials, cache)
        discovery = dict(seed=520103, base=51_000_000, worlds_per_domain=40, measurements=discovered)
    selected = fit_portfolio(trials)
    audit = dict(status="in_progress", approaches_m_m_deg_m=APPROACHES, selected=selected,
                 discovery=discovery, extra_pregrasp_standoff_clipped_to_workspace=True)
    path = args.output / "phase0_audit.json"
    write(path, audit)
    seed, base = 521371, 52_262_144
    validation, replay = scan(args, memory, policy, names={"v51": "v51", "v52": selected}, worlds=128,
                              seed=seed, base=base)
    torch.save(replay, args.output / "phase0_validation_trials.pt")
    baseline, adjusted = validation["v51"], validation["v52"]
    blocker_deltas = {
        probe: baseline["legacy"][probe]["flat_full"]["blocked_rate"]
        - adjusted["legacy"][probe]["flat_full"]["blocked_rate"] for probe in ("none", "fixed")}
    oracle_deltas = {
        domain: {probe: adjusted[domain][probe]["all"]["same_candidate_oracle"]
                 - baseline[domain][probe]["all"]["same_candidate_oracle"] for probe in ("none", "fixed")}
        for domain in ("iid", "ood")}
    close_mm = max(probe["all"]["close_pad_overlap_max_mm"]
                   for modes in adjusted.values() for probe in modes.values())
    crossings = sum(probe["all"]["bin_crossings"] for modes in adjusted.values() for probe in modes.values())

    env = CandidateAudit(256, args.device, args.config)
    env.sensor_mode = "complete"
    env.proposals.configure("v51")
    env.clear_audit()
    p = collect_prefix(env, policy, 522099, 53_000_000, probe="none")
    flat = env.own(env.scene.regime) == 3
    center = torch.zeros(env.worlds, dtype=torch.long, device=args.device)
    eligible = flat & p.inputs.candidate_mask[:, 0]
    outcome = env.execute(center.masked_fill(~eligible, -1))
    captures = int((eligible & (outcome["ever_captured"] > 0)).sum())
    successes = int((eligible & outcome["task_success"].bool()).sum())
    crossings += int(env.own(env.contact_crossings).sum())
    tests = regression_status(args.output)
    gates = dict(full_regression=tests["passed"], close_pad_overlap=close_mm <= 2.,
                 bin_crossings=crossings == 0, no_try_top_center=int(eligible.sum()) == 64 and captures == 0,
                 flat_blocking=all(delta >= .05 for delta in blocker_deltas.values()),
                 continuous_oracle=all(sum(row.values()) > 0 for row in oracle_deltas.values()),
                 device_memory=memory.peak_mib <= 26 * 1024)
    audit.update(status="PASS" if all(gates.values()) else "FAIL", gates=gates,
                 validation=dict(seed=seed, base=base, worlds_per_domain=128,
                                 measurements=validation, flat_blocking_reduction=blocker_deltas,
                                 continuous_oracle_change=oracle_deltas),
                 close_pad_overlap_max_mm=close_mm, bin_crossings=crossings,
                 no_try_top_center=dict(tested=int(eligible.sum()), captured=captures, success=successes),
                 full_regression=tests, peak_device_mib=memory.peak_mib, wall_seconds=perf_counter() - start)
    write(path, audit)
    print("Phase 0", audit["status"], gates, flush=True)
    if audit["status"] != "PASS":
        raise RuntimeError("Phase 0 admission failed")

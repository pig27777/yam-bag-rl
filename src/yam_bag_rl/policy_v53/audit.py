"""Verify the fixed Rim Sweep with the existing independent safety checks."""

import json

import torch

from ..envs.surrogate_v5 import PRESS_TUNING
from ..policy_v5.rollout import collect_prefix
from ..policy_v51.environment import sweep_stats
from ..policy_v51.evaluate import offline_groups
from ..policy_v51.run import write
from ..policy_v52.phase0 import CandidateAudit, terminal_trials
from ..policy_v52.stage1 import WidePolicy
from .environment import PlannedEnvironment
from .inputs import manifest, warm_checkpoint
from .run import DEV, RIM_AUDIT, WORLDS


class AuditEnvironment(PlannedEnvironment):
    _audit_contacts = CandidateAudit._audit_contacts
    _audit_guard = CandidateAudit._audit_guard
    clear_audit = CandidateAudit.clear_audit


@torch.no_grad()
def run(args, memory):
    tests = (args.output / "unit_tests_final.log").read_text()
    samples = (args.output / "unit_tests_memory_samples_mib.log").read_text().splitlines()
    test_peak = max(map(int, samples))
    regression = "70 passed" in tests and " failed" not in tests

    archive = manifest()["rim_reference"]
    if RIM_AUDIT.is_file():
        archive["paired_oracle"] = json.loads(RIM_AUDIT.read_text())["paired_oracle"]
    checkpoint = torch.load(warm_checkpoint("full"), map_location=args.device, weights_only=True)
    policy = WidePolicy(args.config).to(args.device).eval()
    policy.load_state_dict(checkpoint["policy"])

    memory.phase = "rim_sweep_safety"
    env = AuditEnvironment(WORLDS, args.device, args.config, diagnostics=True)
    env.set_domain("iid", 0.)
    env.sensor_mode = "complete"
    plan = args.config["fixed_plan_v53"]
    env.press, env.sweep = plan["press"], plan["sweep"]
    env.clear_audit()
    prefix = collect_prefix(env, policy, *DEV, probe="fixed")
    group, params = offline_groups(env, env.own(env.scene.regime))
    displacement, fold = env.physical_preparation()
    _, terminal = sweep_stats(prefix.inputs)
    active = prefix.active
    unload = (prefix.private[:, 2, 46] > 0.) & (prefix.private[:, 2, 47] == 0.)
    authority = env.own(env.sweep_effort)
    subsets = dict(iid=torch.ones_like(active), flat_full=group == 3, heavy=params[:, 4] >= .4)
    motion = {
        name: dict(states=int(keep.sum()), command_mm=float(env.commanded_xy[keep & active].norm(dim=1).mean()) * 1000.,
                   terminal_net_mm=float(terminal[keep].mean()) * 1000.,
                   bag_mm_mean=float(displacement[keep].mean()) * 1000.,
                   bag_mm_median=float(displacement[keep].quantile(.5)) * 1000.,
                   fold_mm_mean=float(fold[keep].mean()) * 1000.,
                   press_unload=float(prefix.step0_unload[keep].float().mean()),
                   try_unload=float(unload[keep].float().mean()))
        for name, keep in subsets.items() if (keep & active).any()
    }
    branches = CandidateAudit(WORLDS * 8, args.device, args.config, camera=False)
    trial = terminal_trials(prefix, branches, env.snapshot_try())
    success, valid, _, close, crossings = trial.unbind(-1)
    legal = prefix.inputs.candidate_mask
    wins = (success.bool() & valid.bool() & legal).any(1)
    oracle = {name: dict(states=int(keep.sum()), successes=int(wins[keep].sum()), rate=float(wins[keep].float().mean()))
              for name, keep in subsets.items() if keep.any()}
    max_close = float(close[legal].max()) if legal.any() else None
    crossings = int(crossings[legal].sum() + env.own(env.contact_crossings).sum())

    memory.phase = "legacy_no_try_center"
    blind = AuditEnvironment(WORLDS, args.device, args.config, diagnostics=True)
    blind.set_domain("legacy", 1.)
    blind.sensor_mode = "complete"
    blind.proposals.configure("v51")
    blind.clear_audit()
    no_try = collect_prefix(blind, policy, 534221, 61_200_000, probe="none")
    center = (blind.own(blind.scene.regime) == 3) & no_try.inputs.candidate_mask[:, 0]
    outcome = blind.execute(torch.where(center, 0, -1).long())
    catches = dict(tested=int(center.sum()), captured=int(((outcome["ever_captured"] > 0) & center).sum()),
                   success=int((outcome["task_success"].bool() & center).sum()))
    crossings += int(blind.own(blind.contact_crossings).sum())

    settings = args.config["sweep_v53"]
    peak = max(memory.peak_mib, test_peak)
    gates = dict(regression=regression, bin_crossings=crossings == 0,
                 close_overlap=max_close is not None and max_close <= 2.,
                 top_center=catches["tested"] == 64 and catches["captured"] == 0,
                 initial_unload=.05 <= motion.get("iid", {}).get("try_unload", -1.) <= .15,
                 vram=peak <= 26 * 1024)
    status = "PASS" if all(gates.values()) else "FAIL"
    write(args.output / "phase1_sweep_audit.json", dict(
        status=status, gates=gates, settings=settings, fixed_plan=plan, development=args.config["development"],
        measured=dict(v53=dict(movement=motion, oracle=oracle, bin_crossings=crossings,
                              close_pad_overlap_max_mm=max_close)),
        no_try_top_center=catches, full_regression=dict(passed=regression), device_peak_mib=peak,
        press_impedance_Nm=PRESS_TUNING[4], normal_impedance_Nm=PRESS_TUNING[4],
        projected_extra_torque_Nm=float(authority[:, 0].max()),
        projected_normal_component_Nm=float(authority[:, 1].max()),
        archive=archive,
    ))
    print("Rim Sweep", status, gates, motion["iid"], flush=True)
    if status != "PASS":
        raise RuntimeError("Rim Sweep safety admission failed")

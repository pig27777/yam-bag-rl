"""Gate A diagnostics on fixed development cohorts."""

import argparse
import json
from pathlib import Path

import torch
import warp as wp

from ..envs.surrogate_v5 import V5Environment
from ..envs.surrogate_control import PRESS, Telemetry
from ..envs.surrogate_scene import Scene
from .bag_physics_audit import AuditMemory, history_diagnosis, write_json
from .effort_zero import zero_effort
from .models import Policy
from .rollout import collect_prefix

OUTPUT = Path("runs/policy-v5-full-calibrated")
FACTORS = {
    "noise": ("noise",),
    "deadband": ("deadband",),
    "static_bias": ("bias",),
    "low_pass_and_sensor_delay": ("alpha", "sensor_delay"),
    "dropout": ("dropout",),
    "control_delay": ("control_delay",),
    "gain_error": ("gain",),
}
ALL = tuple(field for fields in FACTORS.values() for field in fields)


@wp.kernel
def first_guard_event(scene: Scene, telemetry: Telemetry, reached: wp.array[int], log: wp.array2d[float]):
    i = wp.tid()
    a = scene.audits[i]
    if scene.stage[i] != PRESS or a.cutoff != 1 or log[i,0] > 0.:
        return
    step = telemetry.counter[i]
    slot = (step-1) % telemetry.ring.shape[1]
    track = float(0.)
    for j in range(6):
        track = wp.max(track,wp.abs(telemetry.ring[i,slot,18+j]))
    log[i,0] = float(step)
    log[i,1] = a.peak_residual
    log[i,2] = wp.abs(telemetry.filters[i,6])
    log[i,3] = track
    log[i,4] = telemetry.ring[i,slot,42]
    log[i,5] = a.direct_now
    log[i,6] = float(reached[i])


class GuardAudit(V5Environment):
    def _audit_guard(self):
        if not hasattr(self, "guard_events"):
            self.guard_events = wp.zeros((self.worlds,7), dtype=float, device=self.device)
        self._launch(first_guard_event,self.worlds,self.scene,self.telemetry,self.reached,self.guard_events)


def intervention(fields, environment):
    class TelemetryIntervention(environment):
        def _reset_device(self, seed, base_id, training, fixed_regimes):
            super()._reset_device(seed, base_id, training, fixed_regimes)
            for field in ALL:
                if field not in fields:
                    getattr(self.telemetry, field).fill_(int(field in ("gain", "alpha")))
    return TelemetryIntervention


def tare(boundary):
    return zero_effort(boundary.history, boundary.valid, boundary.phase, boundary.effort_valid)


def effort_ablation(device, guard, record, save, environment=V5Environment):
    experiments = {"clean": (), **FACTORS, "degraded": ALL, "degraded_tared": ALL}
    rows = record.setdefault("effort_ablation", {})
    for name, fields in experiments.items():
        if name in rows:
            continue
        guard.phase = name
        result = history_diagnosis(device, intervention(fields, environment),
                                   tare if name == "degraded_tared" else None)
        clean = rows.get("clean", result)
        for key, stats in result["metrics"].items():
            stats["loss_from_clean_pp"] = 100 * (clean["metrics"][key]["accuracy"] - stats["accuracy"])
        rows[name] = result
        save()
        print(name, {key: val["accuracy"] for key, val in result["metrics"].items()},
              "Step 0 unload", result["step0_unloads"], flush=True)


@torch.no_grad()
def exploration(device, environment, policy=None):
    if policy is None:
        torch.manual_seed(56193)
        policy = Policy().to(device)
    env = environment(512, device)
    sampler = torch.Generator(device=device).manual_seed(734892)
    prefix = collect_prefix(env, policy, 68389, 7_240_000, generator=sampler, training=True)
    # Changes to the permitted Stage 1 modules cannot alter either probe head.
    m0,s0,h0 = policy.step0(prefix.inputs.start)
    m1,s1,h1 = policy.step1(prefix.inputs.h0,h0)
    warm = tuple(p for block in policy.warm_heads() for p in block.parameters())
    initial = [p.clone() for p in warm]
    for value in warm:
        value.mul_(-1.).add_(.1)
    a,b,h = policy.step0(prefix.inputs.start)
    c,d,k = policy.step1(prefix.inputs.h0,h)
    independent = all(torch.equal(x,y) for x,y in zip((m0,s0,h0,m1,s1,h1),(a,b,h,c,d,k)))
    for value, original in zip(warm,initial):
        value.copy_(original)
    valid = int((prefix.private[:, 2, 47] == 0).sum())
    unload, active = int(prefix.step0_unload.sum()), int(prefix.active.sum())
    result = dict(worlds=env.worlds, seed=68389, base=7_240_000, unloads=unload, step1_active=active,
                  normal_contact_stops=int(((env.own(env.reached) != 0) & prefix.active).sum()),
                  probe_commands_invariant_to_stage1_parameter_update=independent,
                  physics_valid=valid, unload_rate=unload/env.worlds, step1_rate=active/env.worlds,
                  valid_rate=valid/env.worlds)
    passed = (.05 <= result["unload_rate"] <= .15 and result["step1_rate"] >= .85 and
              result["valid_rate"] >= .98 and independent)
    if hasattr(env,"guard_events"):
        events = env.own(env.guard_events)
        rows = events[events[:,0] > 0.]
        result["guard_events"] = {
            "columns": ["substep","peak_residual_Nm","abs_gripper_effort_Nm","max_tracking_rad","site_z_m",
                        "rigid_contact_N","normal_stop_already_seen"],
            "arm_effort_over":int((rows[:,1] > 2.2).sum()), "grip_effort_over":int((rows[:,2] > .33).sum()),
            "tracking_over":int((rows[:,3] > .21).sum()),
            "median":rows.median(0).values.tolist() if len(rows) else [],
            "events":rows.tolist(),
        }
    return dict(status="PASS" if passed else "FAIL", **result)


def phase_status(record):
    physical = record.get("penetration_calibrated",{}).get("status","NOT TESTED")
    skin = record.get("offline_skin",{})
    visual = "NOT TESTED"
    if skin:
        good = True
        for name, case in skin.items():
            s = case["summary"]
            good = good and (s["min_captured"] == 2 and s["invalid_frames"] == 0 and
                             s["material_drift_mm"] <= 2. and s["model_pad_max_gap_mm"] <= 4. and
                             s["skin_max_offset_mm"] <= 20. and s["skin_max_edge_growth_percent"] <= 8. and
                             s["skin_flips"] == 0 and s["skin_floor_penetration_mm"] == 0. and
                             s["wrist_visible_near_vertices"] == 0)
            if name in ("Flat full","Loose eccentric"):
                good = good and all(frame.get("wrist_bag_pixels",0)>0 for frame in case["keyframes"].values())
        visual = "PASS" if good else "FAIL"
    effort = "NOT TESTED"
    if "effort_calibrated" in record and "effort_ablation" in record:
        previous = record["effort_ablation"]["degraded"]["metrics"]["effort_only"]["accuracy"]
        metrics = record["effort_calibrated"]["degraded_tared"]["metrics"]
        good = (metrics["effort_only"]["accuracy"] - previous >= .10
                and metrics["gated_full"]["accuracy"] >= metrics["kin_only"]["accuracy"]-.05)
        effort = "PASS" if good else "FAIL"
    macro = record.get("exploration_calibrated",{}).get("status","NOT TESTED")
    checks = dict(physical_contact=physical, offline_skin_and_wrist=visual, effort=effort, macro0=macro)
    status = "PASS" if set(checks.values()) == {"PASS"} else ("FAIL" if "FAIL" in checks.values() else "NOT TESTED")
    return dict(status=status, **checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("check", choices=("ablation", "effort-final", "penetration", "skin", "exploration", "status"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    path = args.output / "calibration_and_penetration.json"
    args.output.mkdir(parents=True, exist_ok=True)
    result = json.loads(path.read_text()) if path.exists() else {}

    def save():
        result["phase_a"] = phase_status(result)
        write_json(path, result)

    if args.check == "status":
        save()
        print(result["phase_a"])
        return
    wp.init()
    stream = torch.cuda.Stream(device=args.device)
    with AuditMemory(args.device, args.output, report=f"phase_a_{args.check}_memory.json") as guard, \
            torch.cuda.stream(stream), wp.ScopedStream(wp.stream_from_torch(stream)):
        if args.check == "ablation":
            effort_ablation(args.device, guard, result, save)
        elif args.check == "effort-final":
            from .bag_physics_audit import CleanEnvironment
            result["effort_calibrated"] = {
                "clean":history_diagnosis(args.device,CleanEnvironment),
                "degraded":history_diagnosis(args.device,V5Environment),
                "degraded_tared":history_diagnosis(args.device,V5Environment,tare,include_gated=True),
                "sensor_priors_changed":False,
                "hardware_reference":"https://doc.i2rt.com/products/yam",
            }
        elif args.check == "penetration":
            from .penetration_audit import penetration
            result["penetration_calibrated"] = penetration(args.device)
        elif args.check == "skin":
            from .bag_physics_audit import CASES, KEYS, panel, replay
            rows, labels, metrics = [], [], {}
            for case in CASES:
                data, frames, _ = replay(args.device,case,render=True)
                metrics[case[0]] = data
                for frame in KEYS:
                    rows.append(frames[frame])
                    labels.append(f"{case[0]} · {frame}")
            panel(rows,4,"Yam_B | Phase A contact and camera review",
                  ("Top","Wrist","Side · Blocks","Side · Skin"),labels).save(args.output/"phase_a_skin_review.png")
            result["offline_skin"] = metrics
        else:
            result["exploration_calibrated"] = exploration(args.device, GuardAudit)
        save()


if __name__ == "__main__":
    main()

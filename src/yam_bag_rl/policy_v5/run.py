"""V5 preregistered gates and isolated closed-loop training."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch
import warp as wp

from ..envs.surrogate_v5 import V5Environment
from ..policy_v4.dataset import write_json
from ..policy_v4_iter.memory import MemoryGuard
from .evaluation import FINAL_BASE, FINAL_SEED, held_out, history_probe, physical_check
from .models import Critic, Policy
from .train import calibrate_probe, joint_train, warm_start

OUTPUT = Path("runs/policy-v5-hybrid-rloo")
FROZEN_BASE = "86f0a55"
FROZEN_OUTPUTS = (Path("runs/policy-v4-iter-skin-and-history"),Path("runs/surrogate-v1-large-scale"),
                  Path("test/runs/2026-11-27/yam-policy-v4"))


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=OUTPUT)
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--stage",choices=("gates","all","cameras","demo"),default="all")
    p.add_argument("--rgb",action="store_true",help="Enable both calibrated ABC cameras in addition to geometry")
    p.add_argument("--rounds",type=int,choices=range(24,37),default=24,metavar="24-36")
    p.add_argument("--warm-epochs",type=int,default=24)
    p.add_argument("--seed",type=int,default=56193)
    a = p.parse_args()
    if not a.device.startswith("cuda:") or a.warm_epochs<4:
        p.error("Use one CUDA device and at least four warm epochs")
    target = a.output.resolve()
    if any(target == path.resolve() or path.resolve() in target.parents for path in FROZEN_OUTPUTS):
        p.error("Keep V5 outputs outside the frozen run directories")
    return a


def test_gates(output):
    command = [sys.executable, "-B", "-m", "pytest", "-q"]
    with (output/"unit_tests.log").open("w") as unit:
        subprocess.run([*command,"tests/policy_v5"],stdout=unit,stderr=subprocess.STDOUT,check=True)
    with (output/"regression-check.log").open("w") as report:
        report.write(f"Tracked baseline paths compared with {FROZEN_BASE}\n")
        report.flush()
        for paths in ([],["src/yam_bag_rl/bag","src/yam_bag_rl/robot","src/yam_bag_rl/policy_v3",
                          "src/yam_bag_rl/policy_v4","src/yam_bag_rl/policy_v4_iter","tests/fixtures",
                          "tests/test_zero_old_repo_dep.py","tests/test_monday_rope_equiv.py"]):
            subprocess.run(["git","diff","--exit-code","--diff-filter=MDTRU",FROZEN_BASE,"--",*paths],
                           stdout=report,stderr=subprocess.STDOUT,check=True)
        report.write("PASS path-level frozen comparison\n")
        report.flush()
        report.write("Historical suite with the frozen local launcher and source-only PYTHONPATH\n")
        report.flush()
        subprocess.run(["scripts/run_py.sh","--local","-m","pytest","-q","tests",
                        "--ignore=tests/policy_v5"],stdout=report,stderr=subprocess.STDOUT,check=True)
        report.write("CUDA V5 suite executed separately in unit_tests.log\n")


def run(a,guard):
    if a.stage == "cameras":
        from .artifacts import cameras_smoke
        guard.phase = "abc_vision_smoke"
        write_json(a.output/"abc_camera_check.json",cameras_smoke(a.device,a.output))
        return
    if a.stage == "demo":
        from .artifacts import make_plots, offline_demo
        guard.phase = "offline_video"
        model_path = next((a.output/name for name in ("policy_best.pt","warm_start.pt")
                           if (a.output/name).is_file()),None)
        weights = (torch.load(model_path,weights_only=True,map_location=a.device)
                   if model_path is not None else None)
        policy = Policy(bool(weights and weights["rgb"])).to(a.device)
        if weights is not None:
            policy.load_state_dict(weights["policy"])
        record = offline_demo(a.device,policy,a.output,trained=weights is not None)
        record["checkpoint"] = model_path.name if model_path is not None else None
        write_json(a.output/"video.json",record)
        summary = a.output/"summary.json"
        if summary.exists():
            status = json.loads(summary.read_text())
            status["demo"] = record["status"]
            write_json(summary,status)
        make_plots(a.output)
        return
    torch.manual_seed(a.seed)
    policy,critic = Policy(a.rgb).to(a.device),Critic().to(a.device)
    out = a.output
    status = dict(unit_tests="PASS",regression="PASS",physical_gate="NOT TESTED",history_probe="NOT TESTED",
                  warm_start="NOT TESTED",joint_rloo="NOT TESTED",held_out="NOT TESTED",demo="NOT TESTED",
                  rgb=a.rgb,memory_report="memory.json")
    write_json(out/"summary.json",status)
    started = perf_counter()
    write_json(out/"protocol.json",dict(
        rgb=a.rgb,cameras=["abc_top","abc_wrist_b"] if a.rgb else [],
        geometry_dimensions=12,modes=["public geometry only","public geometry with synchronized ABC RGB/Mask"],
        training_seed=a.seed,rounds=a.rounds,stage2_prefixes_per_launch=512,branches=4,
        effective_branches_per_round=8192,epochs=3,minibatch=512,
        final_seed=FINAL_SEED,final_base=FINAL_BASE,final_worlds=200,invalid_abort=.02,
        warm_epochs_max=a.warm_epochs,warm_validation_probe="policy",warm_acceptance="paired 95% CI lower bound > 0 with 98% valid pairs",
        gamma_macro=1.,gae_lambda=1.,
        experiment_source=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()))
    guard.phase = "physical_gate"
    check = V5Environment(64,a.device,rgb=a.rgb)
    branch = V5Environment(512,a.device)
    physical = physical_check(check,branch,policy)
    physical.update(wall_seconds=perf_counter()-started,physics_steps=check.macro_steps+branch.macro_steps)
    write_json(out/"physical_gate.json",physical)
    status["physical_gate"] = physical["status"]
    print("V5 physical",physical,flush=True)
    guard.phase = "history_probe"
    probe = history_probe(a.device,policy,rgb=a.rgb)
    write_json(out/"history_probe.json",probe)
    status["history_probe"] = probe["status"]
    print("V5 H_try",probe,flush=True)
    write_json(out/"summary.json",status)
    if physical["status"] != "PASS" or probe["status"] != "PASS" or a.stage == "gates":
        return
    passed = warm_start(a,guard,policy,critic,check)
    status["warm_start"] = "PASS" if passed else "FAIL"
    write_json(out/"summary.json",status)
    if passed:
        calibration = calibrate_probe(a,guard,policy)
        status["exploration_calibration"] = calibration["status"]
        write_json(out/"summary.json",status)
        trained = joint_train(a,guard,policy,critic,check,branch)
        status["joint_rloo"] = trained["status"]
        status["training"] = trained
        write_json(out/"summary.json",status)
        if trained["status"] == "PASS":
            guard.phase = "locked_evaluation"
            weights = torch.load(out/"policy_best.pt",weights_only=True,map_location=a.device)
            policy.load_state_dict(weights["policy"])
            t0 = perf_counter()
            write_json(out/"held_out_started.json",dict(seed=FINAL_SEED,base=FINAL_BASE,checkpoint_round=weights["round"]))
            ev,clones = V5Environment(200,a.device,rgb=a.rgb),V5Environment(1600,a.device)
            result,cases = held_out(ev,clones,policy)
            result.update(checkpoint_round=weights["round"],physics_steps=ev.macro_steps+clones.macro_steps,
                          gpu_wall_seconds=perf_counter()-t0)
            write_json(out/"held_out.json",result)
            np.savez_compressed(out/"held_out_cases.npz",**cases)
            status["held_out"] = "PASS"
            print("V5 held out",result["groups"],flush=True)
            del ev,clones
    status["wall_seconds"] = perf_counter()-started
    write_json(out/"summary.json",status)

    from .artifacts import make_plots, offline_demo
    make_plots(out)
    if passed:
        guard.phase = "offline_video"
        record = offline_demo(a.device,policy,out)
        record["checkpoint"] = "policy_best.pt" if status["held_out"]=="PASS" else "warm_start.pt"
        write_json(out/"video.json",record)
        status["demo"] = record["status"]
    write_json(out/"summary.json",status)


def main():
    a = parse()
    a.output.mkdir(parents=True,exist_ok=True)
    if a.stage == "all" and (a.output/"held_out_started.json").exists():
        raise SystemExit("A locked held-out execution already started in this directory")
    if a.stage in ("gates","all"):
        try:
            test_gates(a.output)
        except subprocess.CalledProcessError:
            write_json(a.output/"summary.json",dict(status="FAIL",blocker="unit or frozen regression gate",
                                                      physical_gate="NOT TESTED",warm_start="NOT TESTED",
                                                      joint_rloo="NOT TESTED",held_out="NOT TESTED"))
            raise
    torch.set_num_threads(1)
    with wp.ScopedDevice(a.device),torch.cuda.stream(wp.stream_to_torch(wp.get_stream(a.device))):
        report = "memory.json" if a.stage=="all" else f"memory_{a.stage}.json"
        with MemoryGuard(torch.device(a.device),a.output,report=report) as guard:
            run(a,guard)


if __name__ == "__main__":
    main()

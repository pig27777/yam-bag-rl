"""Run the calibrated V5 policy after the independently audited launch gates."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch
import warp as wp

from ..envs.surrogate_v5 import V5Environment
from .artifacts import make_plots
from .bag_physics_audit import AuditMemory, write_json
from .evaluation import FINAL_BASE, FINAL_SEED, held_out
from .models import Critic, Policy
from .phase_a import OUTPUT, exploration
from .train import joint_train, warm_start


class ObservedEnvironment(V5Environment):
    def __init__(self, worlds, device="cuda:0"):
        super().__init__(worlds,device,visual_dr=True,use_visual_cnn=False)


def launch_checks(output):
    files = ("calibration_and_penetration.json","visual_dr_audit.json")
    calibration, visual = (json.loads((output/name).read_text()) for name in files)
    stages = dict(phase_a=calibration["phase_a"]["status"],phase_b=visual["status"])
    if set(stages.values()) != {"PASS"}:
        raise SystemExit(f"Measured Phase A and Phase B gates have to pass before training. {stages}")
    for logfile in ("unit_tests.log","regression-check.log"):
        contents = (output/logfile).read_text()
        if " failed" in contents.lower() or " passed" not in contents.lower():
            raise SystemExit(f"Regression failed or missing in {logfile}")
    return stages


def locked_evaluation(args, memory, policy, status):
    memory.phase = "locked_200_holdout"
    checkpoint = args.output/"policy_best.pt"
    weights = torch.load(checkpoint,weights_only=True,map_location=args.device)
    proof = dict(seed=FINAL_SEED,base=FINAL_BASE,worlds=200,checkpoint_round=weights["round"],
                 sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
    # Exclusive creation is the lock for the single untouched evaluation.
    with (args.output/"held_out_started.json").open("x") as record:
        json.dump(proof,record,indent=2)
    policy.load_state_dict(weights["policy"])
    start = perf_counter()
    with torch.no_grad():
        env = ObservedEnvironment(200,args.device)
        branches = V5Environment(1600,args.device)
        report, cases = held_out(env,branches,policy)
        wp.synchronize_device(args.device)
    report.update(checkpoint_round=weights["round"],checkpoint_sha256=proof["sha256"],
                  physics_steps=env.macro_steps+branches.macro_steps,gpu_wall_seconds=perf_counter()-start,
                  status="PASS" if min(g["valid"] for g in report["groups"].values()) >= .98*env.worlds else "FAIL")
    write_json(args.output/"held_out.json",report)
    import numpy as np
    np.savez_compressed(args.output/"held_out_cases.npz",**cases)
    status["held_out"] = report["status"]
    status["held_out_physics_steps"] = report["physics_steps"]
    status["held_out_wall_seconds"] = report["gpu_wall_seconds"]
    print("V5 final holdout",report["status"],{k:v["rate"] for k,v in report["groups"].items()},flush=True)


def run_joint(args, memory, policy, critic, status):
    if status["stage1"] != "PASS":
        raise SystemExit("Stage 1 requires a positive lower paired confidence bound on all 128 validation states")
    weights = torch.load(args.output/"warm_start.pt",weights_only=True,map_location=args.device)
    policy.load_state_dict(weights["policy"])
    critic.load_state_dict(weights["critic"])
    memory.phase = "warm_checkpoint_exploration"
    measured = exploration(args.device,ObservedEnvironment,policy)
    write_json(args.output/"exploration_calibration.json",measured)
    status["postwarm_exploration"] = measured["status"]
    if measured["status"] != "PASS":
        write_json(args.output/"summary.json",status)
        print("Warm checkpoint safety gate",measured,flush=True)
        return
    status["stage2"] = "RUNNING"
    write_json(args.output/"summary.json",status)
    validator = ObservedEnvironment(128,args.device)
    branch = V5Environment(1024,args.device)
    trained = joint_train(args,memory,policy,critic,validator,branch)
    status["stage2"] = trained["status"]
    status["stage2_training"] = trained
    write_json(args.output/"summary.json",status)
    make_plots(args.output)
    if trained["status"] != "PASS":
        return
    del validator,branch
    locked_evaluation(args,memory,policy,status)
    write_json(args.output/"summary.json",status)
    make_plots(args.output)
    memory.phase = "offline_demo"
    from .calibrated_demo import render_demo
    record = render_demo(args.device,policy,args.output)
    write_json(args.output/"video.json",record)
    status["demo"] = record["status"]
    write_json(args.output/"summary.json",status)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=OUTPUT)
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--seed",type=int,default=56193)
    parser.add_argument("--warm-epochs",type=int,choices=range(36,49),default=48)
    parser.add_argument("--rounds",type=int,choices=range(24,37),default=24)
    parser.add_argument("--stage",choices=("warm","joint","demo","all"),default="all")
    args = parser.parse_args()
    args.rgb = False
    args.calibrated = True
    gates = launch_checks(args.output)
    summary = args.output/"summary.json"
    status = json.loads(summary.read_text()) if summary.exists() else {}
    status.update(gates)
    for key in ("stage1","stage2","held_out"):
        status.setdefault(key,"NOT TESTED")
    if args.stage != "demo" and (args.output/"held_out_started.json").exists():
        raise SystemExit("The one-time 200-state evaluation is already locked in this output directory")
    if args.stage in ("joint","all") and status["stage2"] in ("PASS","RUNNING"):
        raise SystemExit("Stage 2 has already started in this output directory")
    wp.init()
    stream = torch.cuda.Stream(device=args.device)
    torch.manual_seed(args.seed)
    start = perf_counter()
    guard_report = "stage1_memory.json" if args.stage == "warm" else f"{args.stage}_memory.json"
    with AuditMemory(args.device,args.output,report=guard_report) as memory, \
            torch.cuda.stream(stream), wp.ScopedStream(wp.stream_from_torch(stream)):
        policy,critic = Policy(selector_context=True).to(args.device),Critic().to(args.device)
        if args.stage == "demo":
            if status["stage2"] != "PASS" or not (args.output/"held_out.json").exists():
                raise SystemExit("The final demo requires a locked Stage 2 checkpoint")
            from .calibrated_demo import render_demo
            weights = torch.load(args.output/"policy_best.pt",weights_only=True,map_location=args.device)
            policy.load_state_dict(weights["policy"])
            record = render_demo(args.device,policy,args.output)
            write_json(args.output/"video.json",record)
            status["demo"] = record["status"]
            write_json(summary,status)
            return
        if args.stage in ("warm","all") and status["stage1"] != "PASS":
            memory.phase = "prewarm_camera_exploration"
            pressure = exploration(args.device,ObservedEnvironment,policy)
            write_json(args.output/"prewarm_visual_exploration.json",pressure)
            status["prewarm_visual_exploration"] = pressure["status"]
            write_json(summary,status)
            if pressure["status"] != "PASS":
                print("Training camera safety gate",pressure,flush=True)
                return
            validator = ObservedEnvironment(128,args.device)
            status["stage1"] = "RUNNING"
            write_json(summary,status)
            passed = warm_start(args,memory,policy,critic,validator)
            status["stage1"] = "PASS" if passed else "FAIL"
            status["stage1_wall_seconds"] = perf_counter()-start
            write_json(summary,status)
            make_plots(args.output)
            del validator
            if not passed:
                return
        if args.stage in ("joint","all"):
            run_joint(args,memory,policy,critic,status)


if __name__ == "__main__":
    main()

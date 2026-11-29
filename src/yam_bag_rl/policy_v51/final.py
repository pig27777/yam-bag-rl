"""Provenance-locked one-pass evaluation and a measured 2048-world benchmark."""

from datetime import datetime, timezone
import json
from pathlib import Path
from subprocess import check_output
from time import perf_counter

import torch

from ..policy_v5.evaluation import choices
from ..policy_v5.rollout import collect_prefix
from .environment import AdaptationEnv
from .evaluate import evaluate
from .experiment import SAVE_TAGS, STAGES, checkpoint, digest, fixed_dev_index, load_weights
from .run import write


def tracked_source():
    paths = list(Path("src/yam_bag_rl/policy_v51").glob("*.py"))
    for prefix in ("envs","policy_v5","robot"):
        paths.extend(Path("src/yam_bag_rl",prefix).glob("*.py"))
    paths.extend(Path("configs/workstation").glob("*.json"))
    paths.extend(Path("assets/yam").glob("*.xml"))
    return {str(path):digest(path) for path in sorted(set(paths))}


def manifest(args):
    args.output.mkdir(parents=True,exist_ok=True)
    target = args.output/"evaluations"
    target.mkdir(exist_ok=True)
    if (target/"sealed_started.json").exists() or (target/"sealed_plan.json").exists():
        raise RuntimeError("Sealed evaluation has already been locked")
    for stage in STAGES:
        progress = args.output/f"stage_{SAVE_TAGS[stage]}_{stage}/progress.jsonl"
        if not checkpoint(args.output,stage).exists() or not progress.is_file():
            raise RuntimeError(f"Missing trained checkpoint for {stage}")
        updates = sum(json.loads(line)["ppo"].get("accepted_updates",0)
                      for line in progress.read_text().splitlines() if line)
        if not updates:
            raise RuntimeError(f"{stage} has no accepted PPO update")
    audit = json.loads((args.output/"domain_reaudit_final.json").read_text())
    runtime = json.loads((args.output/"benchmark.json").read_text())
    if (max(audit["maximum_penetration_mm"].values())>5. or audit["bin_crossings"] or
            audit["flat_center_no_try"]["captured"]):
        raise RuntimeError("Physical safety audit is required before consuming the sealed cohorts")
    if runtime["device_peak_mib"]>=26*1024 or runtime["measurements"][0]["worlds"]!=2048:
        raise RuntimeError("The sealed plan requires the current 2048-world benchmark")
    chosen = {
        "full":args.output/"checkpoints/v5_1_best_dev.pt",
        "kin":checkpoint(args.output,"kin"),
        "fixed_absolute":checkpoint(args.output,"fixed-absolute"),
        "fixed_scaled":checkpoint(args.output,"fixed-scaled"),
    }
    plan = dict(locked_utc=datetime.now(timezone.utc).isoformat(),
                git_head=check_output(["git","rev-parse","HEAD"],text=True).strip(),
                config=args.config,sources=tracked_source(),config_sha256=digest(args.config_path),
                seeds=args.config["sealed"],fixed_candidate=fixed_dev_index(args.output),
                checkpoints={label:dict(path=str(p),sha256=digest(p)) for label,p in chosen.items()})
    write(target/"sealed_plan.json",plan)


@torch.no_grad()
def locked_evaluation(args,memory):
    target = args.output/"evaluations"
    if not args.frozen:
        dev = args.config["development"]
        chosen = args.output/"checkpoints/v5_1_best_dev.pt"
        model,_critic,_state = load_weights(chosen,args.device)
        kin_path = checkpoint(args.output,"kin")
        kin = load_weights(kin_path,args.device,kin=True)[0] if kin_path.exists() else None
        fixed = {key:load_weights(checkpoint(args.output,stage),args.device)[0]
                 for key,stage in (("fixed_absolute","fixed-absolute"),("fixed_scaled","fixed-scaled"))
                 if checkpoint(args.output,stage).exists()}
        env = AdaptationEnv(dev["worlds"],args.device,args.config,strengthened=True)
        branch = AdaptationEnv(8*dev["worlds"],args.device,args.config,camera=False,strengthened=True)
        env.scaled = env.ramped = True
        env.set_domain("iid",args.config["domain"]["development_legacy_probability"])
        row = evaluate(model,env,branch,dev["seed"],dev["base"],details=True,
                       include_oracle=True,effort_suite=True,kin_policy=kin,fixed_policies=fixed,
                       fixed_index=fixed_dev_index(args.output))
        write(args.output/"development_replay.json",row)
        return
    plan = json.loads((target/"sealed_plan.json").read_text())
    if digest(args.config_path)!=plan["config_sha256"] or tracked_source()!=plan["sources"]:
        raise RuntimeError("Source or configuration differs from the frozen evaluation plan")
    for row in plan["checkpoints"].values():
        if digest(Path(row["path"]))!=row["sha256"]:
            raise RuntimeError("A sealed checkpoint changed")
    if args.worlds is not None or args.seed is not None:
        raise ValueError("CLI overrides are unavailable for the sealed cohort")
    started = target/"sealed_started.json"
    with started.open("x") as f:
        json.dump(dict(utc=datetime.now(timezone.utc).isoformat(),
                       plan_sha256=digest(target/"sealed_plan.json")),f)
    paths = plan["checkpoints"]
    full = load_weights(Path(paths["full"]["path"]),args.device)[0]
    kin = load_weights(Path(paths["kin"]["path"]),args.device,kin=True)[0]
    fixed = {name:load_weights(Path(paths[name]["path"]),args.device)[0]
             for name in ("fixed_absolute","fixed_scaled")}
    studies = {}
    for name, cohort in plan["seeds"].items():
        memory.phase = name
        n = cohort["worlds"]
        env = AdaptationEnv(n,args.device,args.config,strengthened=True)
        branch = AdaptationEnv(8*n,args.device,args.config,camera=False,strengthened=True)
        env.ramped = env.scaled = True
        env.set_domain(name,1. if name=="legacy" else 0.)
        row = evaluate(full,env,branch,cohort["seed"],cohort["base"],details=True,effort_suite=True,
                       include_oracle=True,kin_policy=kin,fixed_policies=fixed,fixed_index=plan["fixed_candidate"])
        studies[name] = {key:value for key,value in row.items() if key != "outcomes"}
        write(target/f"sealed_{name}.json",row)
        print(name,{key:f"{v['success']}/{v['n']}" for key,v in row["groups"].items()},flush=True)
        del env,branch
        torch.cuda.empty_cache()
    write(target/"sealed_summary.json",dict(seeds=plan["seeds"],cohorts=studies,
          total_physics_steps=sum(x["physics_steps"] for x in studies.values()),
          gpu_wall_s=sum(x["wall_s"] for x in studies.values()),
          training_seeds=1, status="single-seed preliminary"))


@torch.no_grad()
def benchmark(args,memory):
    worlds = args.worlds or 2048
    cfg = args.config
    ckpt = args.output/"checkpoints/v5_1_best_dev.pt"
    if not ckpt.exists():
        ckpt = args.output/"baseline/round_018.pt"
    model,_critic,_state = load_weights(ckpt,args.device)
    env = AdaptationEnv(worlds,args.device,cfg,strengthened=True)
    env.set_domain("iid",cfg["domain"]["legacy_probability"])
    env.scaled = env.ramped = True
    env.sensor_mode = "mixed"
    seed = cfg["development"]["seed"]+121
    base = cfg["development"]["base"]+500000
    measurements = []
    for repeat in range(4):
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        cpu_start = perf_counter()
        steps = env.macro_steps
        start.record()
        p = collect_prefix(env,model,seed+repeat,base+repeat*worlds)
        result = env.execute(choices(p.heads.logits,p.inputs.candidate_mask))
        stop.record()
        stop.synchronize()
        seconds = start.elapsed_time(stop)*.001
        if repeat:
            measurements.append(dict(worlds=worlds, wall_s=perf_counter()-cpu_start,gpu_s=seconds,
                                     macro_episodes_per_min=60*worlds/seconds,
                                     physics_steps=env.macro_steps-steps,physics_steps_s=(env.macro_steps-steps)/seconds,
                                     physical_valids=int(result["physics_validity"].sum())))
    memory.record()
    write(args.output/"benchmark.json",dict(measurements=measurements, checkpoint=str(ckpt),
          device_peak_mib=memory.peak_mib, mean_episodes_per_min=(
              len(measurements)*worlds*60/sum(x["gpu_s"] for x in measurements)),
          device=torch.cuda.get_device_name(args.device),excluded_warmup_cycles=1))

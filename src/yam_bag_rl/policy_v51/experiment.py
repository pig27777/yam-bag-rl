"""Staged real training, matched baselines, and one-time locked evaluation."""

from collections import defaultdict
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from ..policy_v5.models import Critic
from ..policy_v5.rollout import collect_prefix
from .effort import AdaptivePolicy
from .environment import AdaptationEnv, sweep_limits
from .evaluate import evaluate
from .run import write
from .training import RecurrentPPO, Rollout


STAGES = ("selector","effort","macro","domain","joint","kin","fixed-absolute","fixed-scaled")
LOAD_FROM = dict(effort="selector",macro="effort",domain="macro",joint="domain",
                 **{"fixed-absolute":"selector","fixed-scaled":"selector"})
SAVE_TAGS = dict(selector="a",effort="b",macro="c",domain="d",joint="e",kin="kin_only",
                 **{"fixed-absolute":"fixed_absolute","fixed-scaled":"fixed_scaled"})


def checkpoint(output, stage):
    return output/f"checkpoints/v5_1_stage_{SAVE_TAGS[stage]}_best.pt"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def seed_for(args):
    return args.seed if args.seed is not None else args.config["experiment_seed"]


def load_weights(path, device, *, kin=False):
    state = torch.load(path,map_location=device,weights_only=True)
    policy = AdaptivePolicy(force_kin=kin).to(device)
    critic = Critic().to(device)
    policy.load_state_dict(state["policy"])
    critic.load_state_dict(state["critic"])
    return policy,critic,state


def save(path, policy, critic, trainer, config, stage, round_id, settings):
    tmp = path.with_suffix(".tmp")
    torch.save(dict(policy=policy.state_dict(),critic=critic.state_dict(),optimizer=trainer.opt.state_dict(),
                    rng=trainer.rng.get_state(),coverage_rng=trainer.coverage_rng.get_state(),
                    round=round_id,stage=stage,config=config,settings=settings,
                    force_kin=policy.force_kin,selector_context=True,format_version=2),tmp)
    tmp.replace(path)


def fixed_dev_index(output):
    with np.load(output/"geometry_confirmation_trials.npz") as data:
        return int((data["portfolio_none_task_success"]*data["portfolio_none_legal"]
                    *data["portfolio_none_physics_validity"]).sum(0).argmax())


def train_setup(env, stage, round_id):
    is_fixed = stage in ("fixed-absolute","fixed-scaled")
    expanded = stage in ("domain","joint","kin") or is_fixed
    env.scaled = stage in ("macro","domain","joint","kin","fixed-scaled")
    env.ramped = env.scaled or is_fixed
    env.sensor_mode = "complete" if stage in ("selector","kin") or is_fixed else "mixed"
    domain = env.config["domain"]
    legacy = domain["legacy_probability"]
    if stage == "domain":
        legacy = next((row["legacy_probability"] for row in domain["curriculum"]
                       if round_id<=row["through_round"]),legacy)
    if expanded:
        env.set_domain("iid",legacy)
    else:
        env.set_domain("legacy",1.)
    return dict(scaled=env.scaled,ramped=env.ramped,sensor=env.sensor_mode,domain=env.domain,
                legacy_fraction=env.legacy_fraction)


def configure_eval(env, stage, mixed=False):
    env.ramped = stage in ("macro","domain","joint","kin","fixed-absolute","fixed-scaled")
    env.scaled = env.ramped
    env.set_domain("iid" if mixed else "legacy",
                   env.config["domain"]["development_legacy_probability"] if mixed else 1.)
    env.sensor_mode = "complete"


def configure_frozen_modules(policy, stage):
    if stage in ("selector","fixed-absolute","fixed-scaled"):
        trained = set(p for layer in policy.warm_heads() for p in layer.parameters())
        if stage == "selector":
            trained.update(policy.selector_pose.parameters())
        for p in policy.parameters():
            p.requires_grad_(p in trained)


def deployment_probe(args, stage, policy, env, branches, *, thorough=False):
    dev = args.config["development"]
    mixed = stage in ("domain","joint","kin","fixed-absolute","fixed-scaled")
    configure_eval(env,stage,mixed=mixed)
    return evaluate(policy,env,branches,dev["seed"],dev["base"],
                    details=thorough,include_oracle=stage in ("selector","macro","domain","joint"),
                    effort_suite=stage in ("effort","joint"),fixed_index=fixed_dev_index(args.output))


def require_admission(output):
    diagnostics = ("geometry_confirmation.json","sweep_ramp.json","preflight.json")
    for name in diagnostics:
        if not (output/name).exists():
            raise RuntimeError(f"Training prerequisite missing: {name}")
    p = json.loads((output/"preflight.json").read_text())
    safe = p["p0_domain"]
    if (p["p2_status"]!="PASS" or safe["physics_valid"]<.98*safe["states"]
            or safe["bin_crossings"] or max(safe["maximum_penetration_mm"].values())>5.):
        raise RuntimeError("P0/P2 must pass before training")
    a = json.loads((output/"geometry_confirmation.json").read_text())["groups"]
    before = a["legacy_full"]["flat_full"]["oracle"]
    after = a["portfolio_full"]["flat_full"]["oracle"]
    if after < before:
        raise RuntimeError("P0 candidate portfolio reduced flat-full coverage")
    if not (output/"sweep-ramp_memory.json").is_file():
        raise RuntimeError("P1 ramp measurement incomplete")
    motion = json.loads((output/"sweep_ramp.json").read_text())["groups"]
    actual = motion["large"]["flat_full"]
    if actual["actual_net_mm"] < 20. or actual["protection_rate"] > .30:
        raise RuntimeError("P1 the swept controller cannot execute the tested flat-book move")


def seed_actor_one(args, policy, env):
    """Distill legacy physical commands into the observed scale-normalized space."""
    train = args.config["train"]
    device = args.device
    settings = args.config["macro_one"]
    samples, targets, limits = [],[],[]
    previous = deepcopy(policy).eval()
    old_scale, old_ramp, old_sensor = env.scaled, env.ramped, env.sensor_mode
    env.scaled = env.ramped = False
    env.sensor_mode = "complete"
    # Cover both nominal bags and novel sizes while retaining the old physical
    # controller during migration. Data comes only from the training split.
    for i in range(4):
        env.set_domain("iid" if i>=2 else "legacy",0. if i>=2 else 1.)
        p = collect_prefix(env,previous,train["seed"]+513+i,train["base"]+18000+i*env.worlds)
        mid = p.inputs.h0
        with torch.no_grad():
            initial = previous.step0(p.inputs.start)[2]
            features,_ = previous.actor_one_features(mid,initial)
            raw_mean = previous.actor1(features)
            cap = sweep_limits(mid.geometry,settings)
            target = ((raw_mean[:,9:11].tanh()*.060)/cap.clamp_min(.003)).clamp(-.95,.95)
            samples.append(features.detach())
            targets.append(target)
            limits.append(cap)
    data, target, limit = torch.cat(samples),torch.cat(targets),torch.cat(limits)
    layer = policy.actor1[-1]
    with torch.no_grad():
        hidden = policy.actor1[:-1](data).detach()
        previous_weights = layer.weight.detach().clone()
        previous_bias = layer.bias.detach().clone()
        error_before = ((layer(hidden)[:,9:11].tanh()-target)*limit).norm(dim=1).mean()
    opt = torch.optim.Adam(layer.parameters(),lr=8.e-4)
    for _ in range(55):
        guess = F.linear(hidden,layer.weight[9:11],layer.bias[9:11]).tanh()
        loss = ((guess-target).square()*limit.square()).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        error_after = ((layer(hidden)[:,9:11].tanh()-target)*limit).norm(dim=1).mean()
        policy.logstd1[9:11].fill_(np.log(settings["horizontal_sigma"]))
        policy.logstd1[11].fill_(np.log(settings["vertical_sigma"]))
        policy.logstd1[3:6].fill_(np.log(settings["orientation_sigma"]))
        preserved = torch.ones(len(layer.bias),device=device,dtype=torch.bool)
        preserved[9:11] = False
        unchanged = torch.equal(layer.weight[preserved],previous_weights[preserved]) and torch.equal(
            layer.bias[preserved],previous_bias[preserved])
    env.scaled,env.ramped,env.sensor_mode = old_scale,old_ramp,old_sensor
    report = "kin_macro_one_migration.json" if policy.force_kin else "macro_one_migration.json"
    write(args.output/report,dict(training_rows=len(data),vertical_and_other_rows_unchanged=unchanged,
          millimeter_error_before=float(error_before*1000.),millimeter_error_after=float(error_after*1000.),
          fixed_position_limits_mm=(limit.mean(0)*1000.).tolist()))


def gate_pilot(args, policy, env, branches):
    if not (args.output/"effort_gradient_audit.json").exists():
        raise RuntimeError("Effort gradients must be audited before opening the gate")
    settings = args.config["effort"]
    policy.initialize_gate(-3.5,settings["projection_std_floor"])
    original = deepcopy(policy.history.state_dict())
    pilot = {}
    for bias in (-3.5,settings["gate_bias"]):
        policy.history.load_state_dict(original)
        policy.initialize_gate(bias,0.)
        data = deployment_probe(args,"effort",policy,env,branches)
        pilot[str(bias)] = dict(full=data["groups"]["full"],all_missing=data["groups"]["episode"],
                                gate=data["trace"]["effort_effect"]["gate"],
                                action=data["trace"]["effort_effect"]["action"])
    # The pilot measures an initialization. The configured repair is trained
    # with structured dropout, keeping the resulting model under dev selection.
    write(args.output/"effort_gate_pilot.json",pilot)


def round_stats(values):
    out = {}
    for name,data in values.items():
        stack = torch.stack(data)
        if name in ("coverage_executed","coverage_positive","labeled_pairs","valid_terminations","mask_histogram","continuous_prefixes"):
            value = stack.sum(0)
        else:
            value = stack.float().mean(0)
        out[name] = value.tolist()
    return out


def round_score(result, stage):
    g = result["groups"]
    full = g["full"]["rate"]
    missing = g.get("episode", g["same_snapshot_effort_off"])["rate"]
    if stage == "fixed-absolute":
        return (g["fixed_absolute"]["rate"],full)
    if stage == "fixed-scaled":
        return (g["fixed_scaled"]["rate"],full)
    if stage == "effort":
        return (min(full,missing),full)
    return (full,min(full,missing))


def training(args, memory):
    refine = args.stage == "selector-refine"
    stage,cfg,output = ("selector" if refine else args.stage),args.config,args.output
    require_admission(output)
    if stage in ("domain","joint","kin","fixed-absolute","fixed-scaled"):
        safety = json.loads((output/"domain_reaudit.json").read_text())
        if (max(safety["maximum_penetration_mm"].values())>5. or safety["bin_crossings"] or
                safety["physical_valid"]<.98*safety["states"] or
                safety.get("buffer_m")!=cfg["domain"]["pad_contact_buffer_m"] or
                safety.get("closure_ramp_ticks")!=cfg["domain"]["close_ramp_ticks"] or
                safety.get("closure_followthrough_m")!=cfg["domain"]["maximum_close_followthrough_m"]):
            raise RuntimeError("Expanded-distribution GPU training is paused pending a clean contact audit")
    root = output/f"stage_{SAVE_TAGS[stage]}_{stage}"
    root.mkdir(exist_ok=True)
    rounds = cfg["ppo"]["rounds"][stage]
    iterations = range(rounds+1,rounds+3) if refine else range(1,rounds+1)
    if any((root/f"round_{iteration:03}.pt").exists() for iteration in iterations):
        raise RuntimeError(f"Training would overwrite recorded round weights under {root}")
    (output/"checkpoints").mkdir(exist_ok=True)
    copyfile(args.config_path,root/"config.json")
    seed = seed_for(args)
    index = STAGES.index(stage)
    start_ckpt = (output/"checkpoints/v5_1_stage_a_coverage_initialized.pt" if refine else
                  checkpoint(output,LOAD_FROM[stage]) if stage in LOAD_FROM else output/"baseline/round_018.pt")
    policy,critic,state = load_weights(start_ckpt,args.device,kin=stage=="kin")
    configure_frozen_modules(policy,stage)
    worlds = args.worlds or cfg["train"]["worlds"]
    dev_count = cfg["development"]["worlds"]
    buffer = stage in ("domain","joint","kin","fixed-absolute","fixed-scaled")
    train_env = AdaptationEnv(worlds,args.device,cfg,strengthened=buffer)
    train_branches = AdaptationEnv(4*worlds,args.device,cfg,camera=False,strengthened=buffer)
    dev_env = AdaptationEnv(dev_count,args.device,cfg,strengthened=buffer)
    dev_branches = AdaptationEnv(8*dev_count,args.device,cfg,camera=False,strengthened=buffer)
    if stage == "effort":
        gate_pilot(args,policy,dev_env,dev_branches)
    if stage in ("macro","kin"):
        seed_actor_one(args,policy,train_env)
    need_refresh = stage in ("kin","fixed-absolute","fixed-scaled")
    if stage == "joint":
        d = json.loads((output/"stage_d_domain/dev_best.json").read_text())
        need_refresh = d["evaluation"]["candidate"]["top1_regret"] > cfg["selector"]["expanded_refresh_regret"]
    if need_refresh:
        from .selector_coverage import calibrate
        memory.phase = f"{stage}_targeted_coverage"
        measured = calibrate(args,policy,role=stage,config_tag=index)
        write(root/"coverage_refresh.json",measured)
        torch.save(dict(policy=policy.state_dict(),critic=critic.state_dict(),config=cfg,
                        stage=stage,round=0),root/"coverage_initialization.pt")
        print(stage,f'real coverage refresh {measured["physical_labeled"]} labels',flush=True)
    trainer = RecurrentPPO(policy,critic,seed+index,cfg["selector"]["rank_weight"],stage)
    is_fixed = stage in ("fixed-absolute","fixed-scaled")
    selector_only = stage=="selector" or is_fixed
    provenance = "refine_inputs.json" if refine else "run_inputs.json"
    write(root/provenance,dict(stage=stage,refinement=refine,initial_checkpoint=str(start_ckpt),
          initial_sha256=digest(start_ckpt),config_sha256=digest(args.config_path),
          train_seed=seed,prefix_worlds=worlds,concurrent_terminal_worlds=4*worlds,
          rounds=rounds,batches_per_round=cfg["ppo"]["batches_per_round"],
          minibatch_size=worlds,ppo_epochs=cfg["ppo"]["epochs"],optimizer="Adam reset"))
    round_batches = cfg["ppo"]["batches_per_round"]
    prior = float("-inf"),float("-inf")
    best_robust = -1.
    baseline = deployment_probe(args,stage,policy,dev_env,dev_branches)
    write(root/("dev_refine_initial.json" if refine else "dev_initial.json"),baseline)
    if refine:
        old_best = json.loads((root/"dev_best.json").read_text())
        prior = tuple(old_best["selection_score"])
    print(stage,"start",round_score(baseline,stage),flush=True)
    if stage=="selector" and not refine:
        write(output/"round18_migration.json",dict(source=str(start_ckpt),source_sha256=digest(start_ckpt),
              source_round=state["round"],model_parameters=sum(p.numel() for p in policy.parameters()),
              normalizers=["history.mu","history.sigma","selector_history.mu","selector_history.sigma",
                           "geometry_center","geometry_scale","grasp_scale"],
              weight_load="All V5 actor components and privileged critic loaded strictly",
              optimizer="New Adam; archived V5 optimizer used only for the read-only gradient audit",
              preexisting_controller="Native V5 geometry/safety/transport",checkpoint_config_digest=digest(args.config_path)))
    for iteration in iterations:
        started = perf_counter()
        memory.phase = f"{stage}_round_{iteration:02}"
        begin = torch.cuda.Event(enable_timing=True)
        finish = torch.cuda.Event(enable_timing=True)
        begin.record()
        perf_start = train_env.macro_steps+train_branches.macro_steps
        parameters = {name: p.detach().clone() for name,p in policy.named_parameters()
                      if name.startswith(("history.effort","history.gate","selector_history.effort","selector_history.gate"))}
        settings = train_setup(train_env,stage,iteration)
        metrics = defaultdict(list)
        copies = []
        for batch_id in range(round_batches):
            j = (iteration-1)*round_batches+batch_id
            train = cfg["train"]
            mode = "fixed" if (is_fixed or (stage=="selector" and batch_id % 2)) else "policy"
            data, _outcome, stat = trainer.collect(train_env,train_branches,train["seed"]+index*977+j,
                train["base"]+index*500_000+worlds*j,probe=mode,alternate=j,selector_only=selector_only)
            copies.append(data)
            for name,value in stat.items():
                metrics[name].append(value)
        data = Rollout.join(copies)
        update = trainer.update(data,minibatch=min(worlds,len(data)),epochs=cfg["ppo"]["epochs"])
        finish.record()
        finish.synchronize()
        physics = train_env.macro_steps+train_branches.macro_steps-perf_start
        measured = round_stats(metrics)
        measured["effort_weight_updates"] = {}
        for prefix in ("history","selector_history"):
            diffs = [(p-parameters[name]).detach().square().sum() for name,p in policy.named_parameters()
                     if name.startswith(prefix+".") and name in parameters]
            measured["effort_weight_updates"][prefix] = float(torch.stack(diffs).sum().sqrt())
        elapsed = perf_counter()-started
        checkpoint_path = root/f"round_{iteration:03}.pt"
        save(checkpoint_path,policy,critic,trainer,cfg,stage,iteration,settings)
        if measured["valid"]<.98 or measured["step0_unload"]>.38 or measured["step1_valid"]<.62:
            write(root/f"round_{iteration:03}_safety_stop.json",measured)
            raise RuntimeError(f"Stopped {stage} after an adverse safety/validity window: {measured}")
        e = deployment_probe(args,stage,policy,dev_env,dev_branches,thorough=iteration==(rounds+2 if refine else rounds))
        score = round_score(e,stage)
        row = dict(stage=stage,round=iteration,selection_score=score,checkpoint=str(checkpoint_path),
                   seed=seed,train_config=settings,train=measured,evaluation=e,ppo=update,
                   learning_rates=[group["lr"] for group in trainer.opt.param_groups],
                   training_gpu_timeline_s=begin.elapsed_time(finish)/1000.,
                   training_wall_s=elapsed,total_round_wall_s=perf_counter()-started,
                   physics_steps=physics,physics_steps_s=physics/elapsed,
                   unique_prefixes=worlds*round_batches,on_policy_terminal_episodes=worlds*round_batches*4,
                   coverage_terminal_executions=measured["coverage_executed"],
                   on_policy_episodes_per_min=worlds*round_batches*4/elapsed*60.,
                   peak_device_mib=memory.peak_mib)
        with (root/"progress.jsonl").open("a") as f:
            f.write(json.dumps(row,allow_nan=False)+"\n")
        if score>prior:
            prior = score
            copyfile(checkpoint_path,checkpoint(output,stage))
            write(root/"dev_best.json",row)
            if stage=="joint":
                copyfile(checkpoint_path,output/"checkpoints/v5_1_best_dev.pt")
        if stage=="joint":
            copyfile(checkpoint_path,output/"checkpoints/v5_1_latest.pt")
            robust = score[1]
            if robust>best_robust:
                best_robust=robust
                copyfile(checkpoint_path,output/"checkpoints/v5_1_best_robust.pt")
                write(root/"dev_best_robust.json",row)
        print(stage,iteration,"dev",score,"steps",physics,"gpu_s",row["training_gpu_timeline_s"],
              "updates",update["updates"],flush=True)
    print(stage,"saved",checkpoint(output,stage),flush=True)


def run(args, memory):
    if args.stage in STAGES or args.stage == "selector-refine":
        training(args,memory)
    elif args.stage == "selector-coverage":
        from .selector_coverage import run as warm
        warm(args,memory)
    elif args.stage == "benchmark":
        from .final import benchmark
        benchmark(args,memory)
    else:
        from .final import locked_evaluation
        locked_evaluation(args,memory)

"""Coverage warm-start and serial batches of 512x4 on-policy branches."""

from dataclasses import fields
from time import perf_counter
import json

import torch
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from ..envs.surrogate_v5 import V5Environment
from ..policy_v4.dataset import write_json
from .evaluation import validation
from .models import Inputs, masked_categorical
from .ppo import MixedPPO, masked_bce
from .rollout import Batch, collect_prefix, fork, label_executions

TRAIN_PREFIXES = 512
PREFIX_GROUPS = 4
MAX_INVALID = .02


def save(path, policy, critic, *, round_number, optimizer=None):
    temp = path.with_suffix(".tmp")
    fields = dict(format_version=1,rgb=policy.rgb,round=round_number,selector_context=policy.selector_context,
                  policy=policy.state_dict(),critic=critic.state_dict())
    if optimizer is not None:
        fields.update(optimizer=optimizer.opt.state_dict(),rng=optimizer.rng.get_state(),
                      coverage_rng=optimizer.coverage_rng.get_state())
    torch.save(fields,temp)
    temp.replace(path)


def stratified_coverage(mask, generator):
    priority = torch.rand(mask.shape,device=mask.device,generator=generator)
    keep = mask.clone()
    ids = torch.arange(mask.shape[1],device=mask.device)
    picked = []
    for lo,hi in ((0,8),(8,20),(20,28),(28,32)):
        within = ((ids>=lo)&(ids<hi)) & keep
        allowed = torch.where(within.any(1,keepdim=True),within,keep)
        index = priority.masked_fill(~allowed,-1.).argmax(1,keepdim=True)
        legal = allowed.gather(1,index)
        picked.append(index.masked_fill(~legal,-1))
        keep.scatter_(1,index,False)
    return torch.cat(picked,1)


def warm_start(args, guard, policy, critic, validator):
    guard.phase = "coverage"
    calibrated = getattr(args,"calibrated",False)
    env = V5Environment(512,args.device,rgb=args.rgb,visual_dr=calibrated)
    branches = V5Environment(2048,args.device)
    rng = torch.Generator(device=args.device).manual_seed(68273)
    schedule = ("policy","fixed","random","none","policy","fixed","policy","random","none","fixed","policy","random")
    if policy.selector_context:
        schedule = ("policy_mean","fixed","policy_mean","none","policy","random",
                    "policy_mean","fixed","none","random","policy_mean","policy")
    xs, ys, ms = [],[],[]
    for i,mode in enumerate(schedule):
        p = collect_prefix(env,policy,15173+73*i,1_640_000+512*i,
                           generator=None if mode=="policy_mean" else rng,
                           probe="policy" if mode=="policy_mean" else mode,training=True)
        snapshot = env.snapshot_try()
        available = p.inputs.candidate_mask.clone()
        picks, results = [], []
        for _ in range(3):
            pick = stratified_coverage(available,rng)
            out = fork(p,branches,snapshot,pick)
            taken = torch.zeros_like(available,dtype=torch.int)
            taken.scatter_add_(1,pick.clamp_min(0),(pick>=0).int())
            available &= taken==0
            picks.append(pick)
            results.append(out)
        executed = torch.cat(picks,1)
        outcome = {name:torch.cat([batch[name] for batch in results],1)
                   for name in ("physics_validity","task_success")}
        labels,valid = label_executions(executed,outcome,p.inputs.candidates.shape[1])
        xs.append(p.inputs)
        ys.append(labels)
        ms.append(valid)
        print(f"V5 Coverage {i+1}/{len(schedule)} {mode}: {int(valid.sum())} labeled choices",flush=True)
    steps = env.macro_steps+branches.macro_steps
    del env,branches,p
    data = Inputs.join(xs)
    labels,masks = torch.cat(ys),torch.cat(ms)
    del xs,ys,ms
    if not calibrated:
        policy.history.fit(data.end)
    if policy.selector_context:
        policy.selector_history.fit(data.end)
    coverage = dict(prefixes=len(labels),labeled_executions=int(masks.sum()),successes=int(labels.sum()),
                    physics_steps=steps,observation=("top/wrist RGB+mask" if args.rgb else
                                                      ("degraded cam_top 12D" if calibrated else "visible geometry")),
                    coverage_fanout=4,coverage_rounds_per_snapshot=3,try_schedule=schedule,
                    selector_context=policy.selector_context,
                    groups={"start":1_640_000,"end_inclusive":1_640_000+len(labels)-1})
    write_json(args.output/"coverage.json",coverage)

    guard.phase = "warm_start"
    if calibrated:
        trainable = [p for module in policy.warm_heads() for p in module.parameters()]
    else:
        excluded = set(policy.actor0.parameters())|set(policy.actor1.parameters())|set(policy.policy_head.parameters())
        trainable = [p for p in policy.parameters() if p not in excluded]
    opt = torch.optim.AdamW(trainable,lr=.0008 if policy.selector_context else .001,weight_decay=.025)
    decay = .80 if policy.selector_context else .67
    shadow = AveragedModel(policy,multi_avg_fn=get_ema_multi_avg_fn(decay))
    trace = []
    accepted = False
    for epoch in range(1,args.warm_epochs+1):
        per_epoch = torch.zeros((),device=args.device)
        count = 0
        for ids in torch.randperm(len(labels),device=args.device,generator=rng).split(256):
            heads = policy(data.take(ids))
            bce = masked_bce(heads.success,labels[ids],masks[ids])
            loss = bce
            if calibrated:
                positive = labels[ids].float()*masks[ids]
                logp,_,_ = masked_categorical(heads.logits,masks[ids])
                count_positive = positive.sum(1)
                ranking = -(positive*logp).sum(1)/count_positive.clamp_min(1.)
                rank_loss = ranking.sum()/(count_positive>0.).sum().clamp_min(1)
                if policy.selector_context:
                    loss = bce+.60*masked_bce(heads.logits,labels[ids],masks[ids])+.20*rank_loss
                else:
                    loss = bce+.50*rank_loss
            policy.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable,.5)
            opt.step()
            per_epoch += bce.detach()
            count += 1
        # Seed the distinct policy head from the trained Success parameters.
        # Coverage targets themselves are used solely by the BCE above.
        if not calibrated:
            with torch.no_grad():
                policy.policy_head.weight.copy_(1.8*policy.success_head.weight)
                policy.policy_head.bias.copy_(1.8*policy.success_head.bias)
        shadow.update_parameters(policy)
        record = dict(epoch=epoch,masked_bce=float(per_epoch/count),validation_weights=f"ema_{decay:.2f}")
        if epoch >= 4 and (epoch%2==0 or epoch==args.warm_epochs):
            record["validation"] = validation(validator,None,shadow.module,warm=True)
            outcome = record["validation"]
            print(f"V5 warm {epoch}: {outcome['policy']['rate']:.3f} vs fixed "
                  f"{outcome['fixed']['rate']:.3f}, paired={outcome['paired']}",flush=True)
            accepted = outcome["pass"]
        trace.append(record)
        write_json(args.output/"warm_start.json",dict(status="PASS" if accepted else "RUNNING",
                   coverage=coverage,curve=trace,physics_steps=steps+validator.macro_steps))
        if accepted:
            policy.load_state_dict(shadow.module.state_dict())
            save(args.output/"warm_start.pt",policy,critic,round_number=0)
            break
    write_json(args.output/"warm_start.json",dict(status="PASS" if accepted else "FAIL",
               coverage=coverage,curve=trace,physics_steps=steps+validator.macro_steps))
    return accepted


@torch.no_grad()
def calibrate_probe(args,guard,policy):
    """Choose the initial Stage 2 exploration scale on a separate safe prefix cohort."""
    guard.phase = "exploration_calibration"
    env = V5Environment(512,args.device,rgb=args.rgb)
    report = []
    for sigma in (.10,.1125,.125,.1375,.15):
        policy.logstd0.fill_(sigma).log_()
        generator = torch.Generator(device=args.device).manual_seed(734892)
        sample = collect_prefix(env,policy,68389,7_240_000,generator=generator,training=True)
        report.append(dict(sigma=sigma,step0_unload=float(sample.step0_unload.float().mean()),
                           step1_valid=float(sample.active.float().mean()),
                           stage1_physics_valid=float((sample.private[:,1,47]==0).float().mean())))
    best = min(report,key=lambda r: (r["stage1_physics_valid"]<.98,
                                     abs(r["step0_unload"]-.10)))
    policy.logstd0.fill_(best["sigma"]).log_()
    success = .05 <= best["step0_unload"] <= .15 and best["step1_valid"] > .85
    result = dict(status="PASS" if success else "FAIL",prefixes=512,seed=68389,base=7_240_000,
                  selected=best,values=report,physics_steps=env.macro_steps)
    write_json(args.output/"exploration_calibration.json",result)
    print("V5 Stage 2 exploration calibration",result,flush=True)
    return result


def archive_buffer(path, data):
    obs = {name:{f.name:value.cpu() for f in fields(getattr(data.inputs,name))
                 if (value:=getattr(getattr(data.inputs,name),f.name)) is not None}
           for name in ("start","h0","end")}
    obs.update(candidates=data.inputs.candidates.cpu(),candidate_mask=data.inputs.candidate_mask.cpu())
    remaining = {f.name:getattr(data,f.name).cpu() for f in fields(data)[1:]}
    torch.save(dict(inputs=obs,**remaining),path)


def joint_train(args, guard, policy, critic, validator, validation_branches):
    guard.phase = "joint_ppo"
    calibrated = getattr(args,"calibrated",False)
    env = V5Environment(TRAIN_PREFIXES,args.device,rgb=args.rgb,visual_dr=calibrated)
    branches = V5Environment(TRAIN_PREFIXES*4,args.device)
    engine = MixedPPO(policy,critic,args.seed+4173)
    best = -1.
    best_round = 0
    records = []
    status = "PASS"
    history = args.output/"ppo_progress.jsonl"
    with history.open("w",buffering=1) as log:
        for epoch in range(1,args.rounds+1):
            start = perf_counter()
            rows = []
            totals = torch.zeros(9,device=args.device)
            indices = 4*(epoch-1)
            for j in range(PREFIX_GROUPS):
                identity = indices+j
                batch,out,prefix = engine.collect(env,branches,args.seed+901+137*identity,4_000_000+512*identity)
                rows.append(batch)
                t = torch.stack((out["physics_validity"].sum(),out["task_success"].sum(),
                    prefix.step0_unload.float().sum(),prefix.active.float().sum(),
                    out["probe_unloaded"].sum(),out["task_success"].amax(1).sum(),
                    out["drag_m"].mean(1).sum(),out["bunch_m"].mean(1).sum(),
                    batch.inputs.candidate_mask.sum()))
                totals += t
            v,s,unload,active,total_unload,upper,drag,bunch,candidate_count = totals.tolist()
            n = TRAIN_PREFIXES*PREFIX_GROUPS
            invalid = 1.-v/(4*n)
            record = dict(round=epoch,prefixes=n,on_policy_branches=n*4,physics_invalid_fraction=invalid,
                coverage_branches=n*4,coverage_bce_labels=sum(int(row.label_mask.sum()) for row in rows),
                success_rate=s/max(v,1.),step0_unload=unload/n,step1_valid=active/n,
                end_to_end_unload=total_unload/(n*4),sampled_max_success=upper/n,
                mean_drag_m=drag/n,mean_terminal_bunch_m=bunch/n,mean_valid_candidates=candidate_count/n,
                physics_steps=env.macro_steps+branches.macro_steps,wall_seconds=perf_counter()-start,
                warning_unload=not .05<=unload/n<=.15,warning_step1=active/n<=.85)
            if invalid > MAX_INVALID:
                status = "FAIL"
                record["circuit_breaker"] = "physics invalidity exceeded 2 percent before PPO update"
                log.write(json.dumps(record,allow_nan=False)+"\n")
                records.append(record)
                print(f"V5 physics circuit breaker: {invalid:.3%}",flush=True)
                break
            data = Batch.join(rows)
            del rows,batch,prefix,out
            record["ppo"] = engine.update(data,minibatch=512,epochs=3)
            save(args.output/f"round_{epoch:03}.pt",policy,critic,round_number=epoch,optimizer=engine)
            if epoch%6 == 0 or epoch==args.rounds:
                guard.phase = "joint_validation"
                score = validation(validator,validation_branches,policy)
                record["validation"] = score
                key = score["policy"]["rate"]
                if key is not None and key > best and score["policy"]["valid"] >= .98*validator.worlds:
                    best,best_round = key,epoch
                    save(args.output/"policy_best.pt",policy,critic,round_number=epoch)
                guard.phase = "joint_ppo"
            if epoch==args.rounds and not calibrated:
                archive_buffer(args.output/"rollout_last.pt",data)
            del data
            record["wall_seconds"] = perf_counter()-start
            log.write(json.dumps(record,allow_nan=False)+"\n")
            records.append(record)
            print(f"V5 PPO {epoch:02}/{args.rounds}: success={record['success_rate']:.3f}, "
                  f"unload0={record['step0_unload']:.3f}, step1={record['step1_valid']:.3f}, "
                  f"invalid={invalid:.4f}, KL={record['ppo']['epochs'][-1]['kl']}",flush=True)
    return dict(status=status if best_round else "FAIL",rounds=len(records),best_round=best_round,
                best_validation=best if best_round else None,
                core_training_steps=env.macro_steps+branches.macro_steps,
                validation_steps=validator.macro_steps+validation_branches.macro_steps,
                wall_seconds=sum(r["wall_seconds"] for r in records))

"""Real candidate coverage warm start after the geometry distribution changes."""

from time import perf_counter

import torch

from ..policy_v5.models import Inputs
from ..policy_v5.ppo import masked_bce
from ..policy_v5.rollout import collect_prefix, fork, label_executions
from .environment import AdaptationEnv
from .experiment import checkpoint, configure_frozen_modules, load_weights, require_admission, seed_for
from .run import write
from .training import pairwise, plan_coverage


def calibrate(args, policy, *, role="selector", config_tag=0, worlds=256):
    cfg,device = args.config,args.device
    seed = seed_for(args)+819*config_tag
    expanded = role != "selector"
    frozen = {name:p.requires_grad for name,p in policy.named_parameters()}
    configure_frozen_modules(policy,"selector")
    env = AdaptationEnv(worlds,device,cfg,strengthened=expanded)
    branches = AdaptationEnv(4*worlds,device,cfg,camera=False,strengthened=expanded)
    if expanded:
        env.set_domain("iid",cfg["domain"]["coverage_legacy_probability"])
        env.ramped = True
        env.scaled = role != "fixed-absolute"
    env.sensor_mode = "complete"
    rng = torch.Generator(device=device).manual_seed(seed+6172)
    states, labels, masks = [],[],[]
    source = cfg["train"]
    family = torch.tensor([("top","edge","corner","cross").index(name)
                           for name in env.proposals.family],device=device)
    recorded = []
    started = perf_counter()
    with torch.no_grad():
        for batch_id in range(cfg["selector"]["coverage_batches"]):
            probe = ("policy","fixed","policy","fixed","none","policy")[batch_id % 6]
            if role in ("fixed-absolute","fixed-scaled"):
                probe = "fixed"
            p = collect_prefix(env,policy,source["seed"]+2033+batch_id+137*config_tag,
                               source["base"]+50000+12000*config_tag+worlds*batch_id,probe=probe)
            snapshot = env.snapshot_try()
            free = p.inputs.candidate_mask.clone()
            choices, trials = [],[]
            for i in range(3):
                k = plan_coverage(free,family,p.heads.logits,rng,i)
                out = fork(p,branches,snapshot,k)
                attempted = torch.zeros_like(free,dtype=torch.long)
                attempted.scatter_add_(1,k.clamp_min(0),(k>=0).long())
                free &= attempted==0
                choices.append(k)
                trials.append(out)
            selected = torch.cat(choices,dim=1)
            results = {name:torch.cat([row[name] for row in trials],1)
                       for name in ("task_success","physics_validity","ever_captured","slipped_tethers")}
            y, mask = label_executions(selected,results,p.inputs.candidates.shape[1])
            states.append(p.inputs)
            labels.append(y)
            masks.append(mask)
            recorded.append(dict(probe=probe,valid_labels=int(mask.sum()),positive=int(y.sum()),
                                 captured_slips=int((results["slipped_tethers"]>0).sum())))
    x,y,mask = Inputs.join(states),torch.cat(labels),torch.cat(masks)
    parameters = [p for name,p in policy.named_parameters() if p.requires_grad and not name.startswith("policy_head.")]
    opt = torch.optim.AdamW(parameters,lr=4.e-4,weight_decay=.02)
    trace = []
    for epoch in range(cfg["selector"]["epochs"]):
        stats = torch.zeros(3,device=device)
        for ids in torch.randperm(len(y),generator=rng,device=device).split(256):
            score = policy(x.take(ids)).success
            bce = masked_bce(score,y[ids],mask[ids])
            rank,acc = pairwise(score,y[ids],mask[ids])
            opt.zero_grad(set_to_none=True)
            (bce+.15*rank).backward()
            torch.nn.utils.clip_grad_norm_(parameters,.5)
            opt.step()
            stats += torch.stack((bce,rank,acc)).detach()*len(ids)
        trace.append(dict(epoch=epoch+1,bce_rank_accuracy=(stats/len(y)).tolist()))
    # The task policy owns independent weights. Calibrate its initialization
    # once from the measured success head, then update it separately via PPO.
    with torch.no_grad():
        policy.policy_head.weight.copy_(1.25*policy.success_head.weight)
        policy.policy_head.bias.copy_(1.25*policy.success_head.bias)
    for name,p in policy.named_parameters():
        p.requires_grad_(frozen[name])
    return dict(prefixes=len(y),physical_labeled=int(mask.sum()),role=role,
                physics_steps=env.macro_steps+branches.macro_steps,wall_s=perf_counter()-started,
                batches=recorded,training_curve=trace)


def run(args, memory):
    require_admission(args.output)
    policy,critic,state = load_weights(checkpoint(args.output,"selector"),args.device)
    measurements = calibrate(args,policy,worlds=args.worlds or 256)
    path = args.output/"checkpoints/v5_1_stage_a_coverage_initialized.pt"
    torch.save(dict(policy=policy.state_dict(),critic=critic.state_dict(),stage="selector-coverage",
                    round=state.get("round",0),config=args.config),path)
    write(args.output/"selector_coverage.json",{**measurements,"checkpoint":str(path)})

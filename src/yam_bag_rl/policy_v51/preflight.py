"""Hard P2 replay and physical continuous-distribution admission checks."""

from dataclasses import replace
from time import perf_counter

import torch

from ..policy_v5.evaluation import choices
from ..policy_v5.models import Critic
from ..policy_v5.penetration_audit import AuditedEnvironment, MEASURES, STAGES
from ..policy_v5.ppo import returns_no_discount
from ..policy_v5.rollout import collect_prefix, fork
from .domain import FIELDS
from .effort import AdaptivePolicy, mask_observation
from .environment import AdaptationEnv
from .geometry import locked_policy
from .run import write
from .training import RecurrentPPO


class ContactAdaptation(AdaptationEnv):
    _audit_contacts = AuditedEnvironment._audit_contacts


def assert_close(name, actual, expected, tolerance):
    if not torch.allclose(actual,expected,atol=tolerance,rtol=0):
        raise RuntimeError(f"{name}: max delta {float((actual-expected).abs().max())}")


def run(args, memory):
    cfg = args.config
    device = args.device
    worlds = args.worlds or 64
    seed = cfg["development"]["seed"]+17
    base = cfg["development"]["base"]+12288
    output = args.output
    started = perf_counter()
    policy = locked_policy(output, device, AdaptivePolicy)
    critic = Critic().to(device)
    trainer = RecurrentPPO(policy,critic,seed,cfg["selector"]["rank_weight"],"preflight")
    env = ContactAdaptation(worlds,device,cfg)
    branches = AdaptationEnv(4*worlds,device,cfg,camera=False)
    # The P2 ratio check uses per-frame masks, mixed telemetry and actual
    # on-policy and independent coverage branches of the same snapshot.
    env.sensor_mode = "mixed"
    data, outcome, stats = trainer.collect(env,branches,seed,base)
    kl, gap = trainer.check(data,worlds)
    if gap > .0003 or max(kl) > .00001:
        raise RuntimeError(f"P2 frozen ratio failed: {kl}, {gap}")
    lo = policy(data.inputs)
    cand = data.inputs.candidates
    order = torch.randperm(cand.shape[1],device=device)
    pm = data.inputs.candidate_mask[:,order]
    reordered = replace(data.inputs, candidates=cand[:,order],candidate_mask=pm)
    hi = policy(reordered)
    assert_close("candidate permutation",hi.logits,lo.logits[:,order],4.e-5)
    dirty = cand.clone()
    dirty[~data.inputs.candidate_mask] = 100.
    masked = policy(replace(data.inputs, candidates=dirty))
    assert_close("candidate mask",masked.logits[data.inputs.candidate_mask],
                 lo.logits[data.inputs.candidate_mask],4.e-5)
    end = data.inputs.end
    masked_end = mask_observation(end, torch.zeros_like(end.effort_valid))
    corrupted = masked_end.history.clone()
    corrupted[...,24:36] = 10.
    corrupted[...,38] = -10.
    zero = replace(data.inputs,end=masked_end)
    other = replace(data.inputs,end=replace(masked_end,history=corrupted))
    assert_close("missing effort is invisible",policy(zero).logits,policy(other).logits,0.)
    assert_close("all effort projected residual",policy.selector_history.views(masked_end)[-1],
                 torch.zeros_like(policy.selector_history.views(masked_end)[-1]),0.)
    grad = torch.autograd.grad(lo.logits.mean(),policy.gru.weight_hh)[0]
    if not torch.isfinite(grad).all() or grad.norm() == 0.:
        raise RuntimeError("P2 recurrent BPTT failed")
    v = critic(lo.hidden,lo.context,data.private)
    vg, = torch.autograd.grad(v.sum(),lo.hidden,allow_unused=True)
    if vg is not None:
        raise RuntimeError("P2 privileged critic leaked its gradient")
    assert_close("skip step returns",returns_no_discount(torch.tensor([[1.,42.,3.]],device=device),
                 torch.tensor([[True,False,True]],device=device)),
                 torch.tensor([[4.,0.,3.]],device=device),0.)
    if not data.raw.is_cuda or not data.inputs.end.history.is_cuda:
        raise RuntimeError("P2 introduced a host rollout buffer")
    p = collect_prefix(env,policy,seed,base+256)
    pick = choices(p.heads.logits,p.inputs.candidate_mask)[:,None].expand(-1,4)
    clones = fork(p,branches,env.snapshot_try(),pick)
    for key in ("task_success","ever_captured","rigid_collision","invalid_reason"):
        assert_close(f"clone {key}",clones[key],clones[key][:,:1].expand_as(clones[key]),0.)

    # The safety audit uses new IID development states only.
    env.set_domain("iid",0.)
    env.sensor_mode = "complete"
    env.ramped = env.scaled = True
    for field in ("contact_peaks","contact_crossings","contact_previous"):
        getattr(env,field).zero_()
    p = collect_prefix(env,policy,seed+1,base)
    obs = p.inputs.start.geometry
    initial = env.own(env.domain_rows)
    if not initial.isfinite().all() or not ((initial[:,0]==1)
            & (initial[:,4]>=.18-1.e-5) & (initial[:,4]<=.50+1.e-5)
            & (initial[:,11]>=.0089) & (initial[:,12]>=.0109) & (initial[:,15]>=0.)).all():
        raise RuntimeError("P0 expanded geometry or mass invalid")
    outcomes = env.execute(choices(p.heads.logits,p.inputs.candidate_mask))
    peak = env.own(env.contact_peaks).amax((0,1,2))
    crossings = int(env.own(env.contact_crossings).sum())
    physical = {k: float(x*1000.) for k,x in zip(MEASURES,peak,strict=True)}
    sizes_mm = ((obs[:,9:11]*2.-initial[:,1:3]).abs()*1000.).mean(0)
    result = dict(p2_status="PASS", frozen_logp_error=gap, frozen_kl=kl,
                  recurrent_gradient_norm=float(grad.norm()), physical_push_valid=float(stats["valid"]),
                  tests=["frozen logp", "step KL", "skip-step GAE (gamma=lambda=1)",
                         "candidate permutation", "candidate mask", "effort residual and zero masking",
                         "BPTT", "critic detach", "snapshot clone", "GPU rollout buffers"],
                  p0_domain=dict(states=worlds,physics_valid=int(outcomes["physics_validity"].sum()),
                                 maximum_penetration_mm=physical,bin_crossings=crossings,
                                 observed_size_mae_mm=sizes_mm.tolist(), finite=bool(lo.logits.isfinite().all()),
                                 sample_bounds={key:[float(initial[:,i].min()),float(initial[:,i].max())]
                                                for i,key in enumerate(FIELDS)}),
                  wall_s=perf_counter()-started, physics_steps=env.macro_steps+branches.macro_steps)
    write(output/"preflight.json",result)
    if crossings or any(d > 5. for d in physical.values()) or float(outcomes["physics_validity"].mean()) < .98:
        raise RuntimeError(f"P0 physical safety failed: {physical}, crossings={crossings}")
    if not lo.logits.isfinite().all():
        raise RuntimeError("P2 non-finite policy output")


@torch.no_grad()
def reaudit(args, memory):
    cfg = args.config
    worlds = args.worlds or 128
    dev = cfg["development"]
    seed,base = dev["seed"]+31,dev["base"]+16000
    env = ContactAdaptation(worlds,args.device,cfg,strengthened=args.stage!="domain-reaudit-baseline")
    env.set_domain("iid",0.)
    env.sensor_mode = "complete"
    env.ramped = env.scaled = True
    ckpt = args.output/"checkpoints/v5_1_best_dev.pt"
    if not ckpt.is_file():
        ckpt = args.output/"baseline/round_018.pt"
    model = AdaptivePolicy().to(args.device)
    model.load_state_dict(torch.load(ckpt,map_location=args.device,weights_only=True)["policy"])
    started = perf_counter()
    env.contact_peaks.zero_()
    env.contact_crossings.zero_()
    env.contact_previous.zero_()
    p = collect_prefix(env,model,seed,base)
    params = env.own(env.domain_rows)
    observed = p.inputs.start.geometry
    error = (2.*observed[:,9:11]-params[:,1:3]).abs()*1000.
    usable = env.own(env.top_geometry.usable).clone()
    selection = choices(p.heads.logits,p.inputs.candidate_mask)
    result = env.execute(selection)
    actual = env.own(env.contact_peaks)
    peak = actual.amax((0,1,2))*1000.
    peaks_by_stage = (actual.amax((0,2,3))*1000.).tolist()
    bad = (actual.amax((2,3))>.005).nonzero().cpu().tolist()
    examples = [dict(id=base+i,stage=STAGES[ph],chosen=int(selection[i]),
                     thickness_mm=float(params[i,3]*1000.),
                     max_pad_mm=float(actual[i,ph,:,0].max()*1000.),
                     task_success=int(result["task_success"][i])) for i,ph in bad]
    crossings = int(env.own(env.contact_crossings).sum())
    record = dict(seed=seed,base=base,states=worlds,worlds_with_usable_silhouette=int(usable.sum()),
                  length_mae_mm=float(error[:,0].mean()),width_mae_mm=float(error[:,1].mean()),
                  length_p90_mm=float(error[:,0].quantile(.90)),width_p90_mm=float(error[:,1].quantile(.90)),
                  maximum_penetration_mm={k:float(x) for k,x in zip(MEASURES,peak,strict=True)},
                  legal_candidates_mean=float(p.inputs.candidate_mask.sum(1).float().mean()),
                  initial_bin_clearance_min_mm=float(params[:,12].min()*1000),
                  minimum_packing_margin_mm=float(params[:,11].min()*1000),
                  bin_crossings=crossings,physical_valid=int(result["physics_validity"].sum()),
                  elapsed_s=perf_counter()-started,physics_steps=env.macro_steps,
                  peaks_by_stage_mm=dict(zip(STAGES,peaks_by_stage)),offending_examples=examples,
                  buffer_m=cfg["domain"]["pad_contact_buffer_m"] if env.strengthened else 0.,
                  closure_ramp_ticks=cfg["domain"]["close_ramp_ticks"] if env.strengthened else 0,
                  closure_followthrough_m=cfg["domain"]["maximum_close_followthrough_m"] if env.strengthened else None,
                  checkpoint=str(ckpt))
    if ckpt.name=="v5_1_best_dev.pt":
        # Use an additional legacy development cohort at the same physical
        # closure settings as the frozen runs.
        env.set_domain("legacy",1.)
        blind = collect_prefix(env,model,seed+1,base+4096,probe="none")
        center = torch.zeros(worlds,dtype=torch.long,device=env.torch_device)
        center = center.masked_fill(~blind.inputs.candidate_mask[:,0],-1)
        result = env.execute(center)
        group = (result["regime"]==3) & (center==0)
        record["flat_center_no_try"] = dict(tested=int(group.sum()),
                      captured=int((group&(result["ever_captured"]>0)).sum()),
                      success=int((group&result["task_success"].bool()).sum()))
        record["physics_steps"] = env.macro_steps
        record["elapsed_s"] = perf_counter()-started
    if args.stage=="domain-reaudit-baseline":
        path = "domain_reaudit_unbuffered.json"
    else:
        path = "domain_reaudit_final.json" if ckpt.name=="v5_1_best_dev.pt" else "domain_reaudit.json"
    write(args.output/path,record)
    fake = record.get("flat_center_no_try",{}).get("captured",0)
    if peak.max()>5. or crossings or record["physical_valid"]<.98*worlds or fake:
        raise RuntimeError(f"Continuous physical safety re-audit failed: {record}")

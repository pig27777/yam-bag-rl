"""Paired evaluation and terminal-history interventions at fixed snapshots."""

from dataclasses import replace
from time import perf_counter

import numpy as np
import torch

from ..envs.surrogate_run import _paired_bootstrap
from ..envs.surrogate_v5 import FIRST_FRAMES
from ..policy_v5.evaluation import choices, oracle_outcome, paired, statistics
from ..policy_v5.models import masked_categorical
from ..policy_v5.rollout import collect_prefix, fork, permute_history
from .environment import sweep_limits, sweep_stats
from .training import pairwise


def offline_groups(env, regime):
    if env.domain == "legacy":
        return regime, None
    rows = env.own(env.domain_rows)
    offset, reserve = rows[:,8:10], rows[:,17]
    loose = (offset.norm(dim=1) > .025) & (reserve > .010)
    left = torch.where(offset[:,0]<0.,0,1)
    continuous_group = torch.where(reserve<.006,3,torch.where(loose,left,2))
    return torch.where(rows[:,0]>0.,continuous_group,regime), rows


def select(policy, p, kin=False):
    heads = policy(p.inputs,kin_only=kin)
    return choices(heads.logits,p.inputs.candidate_mask), heads


def pick_result(out, i):
    return {k:v[:,i] for k,v in out.items()}


def summarize(out, regime, metadata=None):
    summary = statistics({**out,"regime":regime})
    if "ever_captured" in out:
        failed = ~out["task_success"].bool()
        capture = out["ever_captured"]>0
        collision = out["rigid_collision"]>0
        slip = (out["slipped_tethers"]>0) & capture
        summaries = {}
        for i in range(4):
            group = failed & (regime==i)
            other = group & capture & ~slip & ~collision
            summaries[str(i)] = dict(total=int(group.sum()), no_capture=int((group&~capture&~collision).sum()),
                                     collision=int((group&collision).sum()),
                                     lift_or_transport_slip=int((group&slip&~collision).sum()),
                                     other_after_capture=int(other.sum()))
        summary["failure_stages"] = summaries
    if metadata is None:
        return summary
    good = out["task_success"].bool() & out["physics_validity"].bool()
    valid = out["physics_validity"].bool()
    length, thick, mass = metadata[:,1],metadata[:,3],metadata[:,4]
    offset = metadata[:,8:10]
    heading = torch.remainder(torch.atan2(offset[:,1],offset[:,0])+torch.pi/8,2.*torch.pi)
    sector = (heading/(torch.pi/4)).long()
    continuous = metadata[:,0] > 0.
    subsets = {"continuous":continuous, "legacy":~continuous,
               "L_160_to_220":continuous&(length<.22),
               "L_220_to_290":continuous&(length>=.22)&(length<.29),
               "L_290_to_360":continuous&(length>=.29),
               "thin_8_to_18":continuous&(thick<.018),
               "medium_18_to_32":continuous&(thick>=.018)&(thick<.032),
               "thick_32_to_45":continuous&(thick>=.032),
               "heavy_400_to_500":continuous&(mass>=.4),
               "near_center":continuous&(offset.norm(dim=1)<.015)}
    for i,name in enumerate(("right","right_front","front","left_front","left",
                             "left_back","back","right_back")):
        subsets[f"offset_{name}"] = continuous&(sector==i)&(offset.norm(dim=1)>=.015)
    summary["physical_strata"] = {
        name:dict(n=int(mask.sum()),valid=int((valid&mask).sum()),success=int((good&mask).sum()))
        for name,mask in subsets.items()}
    return summary


def trace_stats(policy, env, p):
    _, probs, _ = masked_categorical(p.heads.logits,p.inputs.candidate_mask)
    path, net = sweep_stats(p.inputs)
    command = getattr(env,"commanded_xy",torch.zeros_like(p.inputs.h0.geometry[:,:2]))
    scales = 2.*p.inputs.h0.geometry[:,9:11]
    displacement,fold = env.physical_preparation()
    masks = p.inputs.end.effort_valid
    return dict(sweep_command_mm=float(command.norm(dim=1).mean()*1000.),
                sweep_path_mm=float(path.mean()*1000.),sweep_net_mm=float(net.mean()*1000.),
                normalized_sweep=float((net/scales[:,0]).mean()),
                parcel_motion_mm=float(displacement.mean()*1000.),
                retained_fold_change_mm=float(fold.mean()*1000.),
                unload=float(p.step0_unload.float().mean()),
                step1_valid=float(p.active.float().mean()),
                candidate_entropy=float((-(probs.clamp_min(1.e-9).log()*probs).sum(1)).mean()),
                no_effort=int((~(masks & p.inputs.end.valid[...,None]).any((1,2))).sum()))


def diagnostic_donors(x, active, regime, cross=False, actual=None):
    """Nearest non-self donor with similar public geometry and executed commands."""
    g = x.start.geometry
    view = torch.cat((g[:,:2]/.07,g[:,3:5]/.33,g[:,9:11]/.045),1)
    if actual is not None:
        view = torch.cat((view,actual[:,0,:3]*.85,actual[:,1,9:12]*1.6),1)
    distance = torch.cdist(view,view,p=2.)
    same = regime[:,None] == regime[None,:]
    admissible = (~same if cross else same) & (active[:,None] == active[None,:])
    admissible.fill_diagonal_(False)
    distance = distance.masked_fill(~admissible,torch.inf)
    value, nearest = distance.min(1)
    available = value.isfinite()
    indices = torch.arange(len(g),device=g.device)
    return torch.where(available,nearest,indices),available,value.masked_fill(~available,0.)


def history_variant(inputs, donor):
    def move(obs):
        return replace(permute_history(obs,donor),current=obs.current[donor])
    return replace(inputs,h0=move(inputs.h0),end=move(inputs.end))


def select_h1_masked(inputs):
    keep = torch.arange(inputs.end.valid.shape[1],device=inputs.end.valid.device)<FIRST_FRAMES
    return replace(inputs,end=replace(inputs.end,valid=inputs.end.valid&keep))


def gate_quantities(policy, x):
    result = {}
    for name in ("history","selector_history"):
        k,_,gate,residual = getattr(policy,name).views(x.end)
        norm = residual.norm(dim=1)/k.norm(dim=1).clamp_min(1.e-8)
        result[name] = dict(gate_mean=float(gate.mean()),
                            gate_p50=float(gate.quantile(.5)),gate_p90=float(gate.quantile(.9)),
                            norm_mean=float(norm.mean()),norm_p50=float(norm.quantile(.5)),
                            norm_p90=float(norm.quantile(.9)),
                            bias_mean=float(getattr(policy,name).gate.bias.mean()))
    return result


def terminal_matrix(p, env, branches):
    snap = env.snapshot_try()
    mask = p.inputs.candidate_mask
    raw = {}
    fanout = branches.worlds // env.worlds
    for ids in torch.arange(32,device=mask.device).split(fanout):
        ids = ids.expand(env.worlds,-1)
        selected = ids.masked_fill(~mask.gather(1,ids),-1)
        for name,value in fork(p,branches,snap,selected).items():
            raw.setdefault(name,[]).append(value)
    return {key:torch.cat(parts,1) for key,parts in raw.items()}


def log_candidate_trials(rows, name, p, term):
    rows[f"{name}_candidate_legal"] = p.inputs.candidate_mask
    rows[f"{name}_candidate_poses"] = p.inputs.candidates
    for field in ("task_success","physics_validity","ever_captured","slipped_tethers",
                  "rigid_collision","low_slack_closure","probe_cutoff","invalid_reason","peak_tension_N"):
        rows[f"{name}_candidate_{field}"] = term[field]


def oracle_metrics(p, term, regime):
    valid = term["physics_validity"].bool() & p.inputs.candidate_mask
    good = term["task_success"].bool()&valid
    chosen = choices(p.heads.logits,p.inputs.candidate_mask)
    win = good.gather(1,chosen.clamp_min(0)[:,None]).squeeze(1)&(chosen>=0)
    _, pair_acc = pairwise(p.heads.success,good.float(),valid)
    gaps = good.any(1)&~win
    blocked = (term["rigid_collision"] > 0) & (term["ever_captured"] == 0)
    low = (term["ever_captured"] == 0) & (term["low_slack_closure"]>0)&~blocked
    slip = (term["ever_captured"]>0)&(term["slipped_tethers"]>0)&~good
    counts = good.sum(1)
    coverage = dict(outcome=oracle_outcome(good,valid,regime),n_candidates=int(valid.sum()),
                    success_per_state_mean=float(counts.float().mean()),top1_regret=float(gaps.float().mean()),
                    pairwise_accuracy=float(pair_acc),gap_by_regime={
                        int(i): float(gaps[regime==i].float().mean()) if (regime==i).any() else None
                        for i in range(4)},failure_candidates={
                            "pregrasp_hard_collision":int((blocked&valid).sum()),
                            "low_slack":int((low&valid).sum()),"slipped":int((slip&valid).sum()),
                            "other":int((~(good|blocked|low|slip)&valid).sum())})
    return coverage


def decision_sensitivity(policy, env, p, x, alternate):
    scale = sweep_limits(x.h0.geometry,env.config["macro_one"]) if env.scaled else (
        x.h0.geometry.new_full((len(x.h0.geometry),2),.060))
    a,b = p.heads.mean[:,1].tanh(),alternate.mean[:,1].tanh()
    diff = (a-b)*policy.action_mask[1]
    return dict(command_mm=float(((diff[:,9:11]*scale).norm(dim=1)*p.active).sum()
                                 /p.active.sum().clamp_min(1)*1000.),
                angle_deg=float((diff[:,3:6].norm(dim=1)*p.active).sum()
                                 /p.active.sum().clamp_min(1)*.12*180/np.pi))


def effort_comparison(policy, env, p, kin, pick, kin_pick):
    logp,probs,_ = masked_categorical(p.heads.logits,p.inputs.candidate_mask)
    klog,_,_ = masked_categorical(kin.logits,p.inputs.candidate_mask)
    kl = (probs*(logp-klog)).sum(1)
    return dict(action=decision_sensitivity(policy,env,p,p.inputs,kin),
                selector_kl=float(kl.mean()),top1_changes=int((pick!=kin_pick).sum()),
                gate=gate_quantities(policy,p.inputs))


@torch.no_grad()
def evaluate(policy, env, branches, seed, base, *, details=False, include_oracle=False,
             effort_suite=False, kin_policy=None, fixed_policies=None, fixed_index=0):
    before = env.macro_steps+branches.macro_steps
    started = perf_counter()
    records, summaries, rows = {}, {}, {}
    original_scale, original_sensor = env.scaled, env.sensor_mode

    def insert(name, result, group, meta):
        records[name] = result
        summaries[name] = summarize(result,group,meta)

    env.sensor_mode = "complete"
    full = collect_prefix(env,policy,seed,base)
    group,meta = offline_groups(env,env.own(env.scene.regime))
    full_snapshot = env.snapshot_try()
    pick = choices(full.heads.logits,full.inputs.candidate_mask)
    kin_pick,kin = select(policy,full,True)
    within,matched,error = diagnostic_donors(full.inputs,full.active,group,actual=full.raw.tanh())
    cross,crossed,cross_error = diagnostic_donors(full.inputs,full.active,group,True,full.raw.tanh())
    within_heads = policy(history_variant(full.inputs,within))
    cross_heads = policy(history_variant(full.inputs,cross))
    h1_heads = policy(select_h1_masked(full.inputs))
    names = ("full", "same_snapshot_effort_off", "within", "cross", "h1_mask")
    pairs = (pick,kin_pick,choices(within_heads.logits,full.inputs.candidate_mask),
             choices(cross_heads.logits,full.inputs.candidate_mask),
             choices(h1_heads.logits,full.inputs.candidate_mask))
    trace = trace_stats(policy,env,full)
    trace["within_h0_actor1"] = decision_sensitivity(policy,env,full,full.inputs,within_heads)
    trace["cross_h0_actor1"] = decision_sensitivity(policy,env,full,full.inputs,cross_heads)
    trace["donor_distances"] = dict(within=float(error.mean()),cross=float(cross_error.mean()),
                                    within_match_count=int(matched.sum()),cross_match_count=int(crossed.sum()))
    trace["effort_effect"] = effort_comparison(policy,env,full,kin,pick,kin_pick)
    matrix = terminal_matrix(full,env,branches) if include_oracle else None
    if matrix is not None:
        for name,k in zip(names,pairs,strict=True):
            result = {key:value.gather(1,k.clamp_min(0)[:,None]).squeeze(1) for key,value in matrix.items()}
            for key in ("task_success","ever_captured","rigid_collision","slipped_tethers"):
                result[key] = result[key]*(k>=0)
            insert(name,result,group,meta)
        if details:
            log_candidate_trials(rows,"learned",full,matrix)
        oracle = oracle_metrics(full,matrix,group)
        insert("oracle_learned",oracle.pop("outcome"),group,meta)
    else:
        oracle = None
        for i,(name,k) in enumerate(zip(names,pairs,strict=True)):
            if i == 0:
                result = env.execute(k)
            else:
                env.restore_try(full_snapshot)
                result = env.execute(k)
            insert(name,result,group,meta)
    rows["full_pick"] = pick
    rows["same_snapshot_effort_off_pick"] = kin_pick
    rows["full_size_mm"] = full.inputs.start.geometry[:,9:11]*2000.
    rows["learned_raw_actions"] = full.raw.tanh()
    if meta is not None:
        rows["domain_parameters"] = meta

    for mode in (("fixed_absolute","fixed_scaled") if original_scale else ("fixed_absolute",)):
        env.scaled = mode == "fixed_scaled"
        p = collect_prefix(env,policy,seed,base,probe="fixed")
        template = choices(p.heads.logits,p.inputs.candidate_mask)
        if hasattr(env, "fixed_action"):
            commands = p.raw.tanh()
        else:
            commands = torch.zeros_like(p.raw)
            commands[:,1,9],commands[:,1,11] = .68,-.42
        commands[:,1] *= p.active[:,None]
        donor,_,_ = diagnostic_donors(p.inputs,p.active,group,actual=commands)
        swapped = policy(history_variant(p.inputs,donor))
        snapshot = env.snapshot_try()
        if include_oracle and details:
            matrix = terminal_matrix(p,env,branches)
            log_candidate_trials(rows,mode,p,matrix)
            fx = oracle_metrics(p,matrix,group)
            insert(mode+"_oracle",fx.pop("outcome"),group,meta)
        for name,k in ((mode,template),(mode+"_shuffled",choices(swapped.logits,p.inputs.candidate_mask))):
            env.restore_try(snapshot)
            insert(name,env.execute(k),group,meta)
        if fixed_policies and mode in fixed_policies:
            env.restore_try(snapshot)
            h = fixed_policies[mode](p.inputs)
            insert(mode+"_matched_selector",env.execute(choices(h.logits,p.inputs.candidate_mask)),group,meta)
    env.scaled = original_scale
    if include_oracle:
        p = collect_prefix(env,policy,seed,base,probe="none")
        raw = terminal_matrix(p,env,branches)
        o = oracle_metrics(p,raw,group)
        insert("oracle_no_try",o["outcome"],group,meta)
        no_try = choices(p.heads.logits,p.inputs.candidate_mask)
        for name,k in (("learned_selector_no_try",no_try),("best_fixed",torch.full_like(no_try,fixed_index))):
            if name=="best_fixed":
                k = k.masked_fill(~p.inputs.candidate_mask[:,fixed_index],-1)
            result = {key:value.gather(1,k.clamp_min(0)[:,None]).squeeze(1) for key,value in raw.items()}
            result["task_success"] *= k>=0
            insert(name,result,group,meta)
        if details:
            log_candidate_trials(rows,"pre",p,raw)
    upstream = None
    if details:
        # Upstream intervention: re-execute Macro 1 with an exchanged H0.
        begin = env.reset_policy(seed,base)
        m0,_,mem = policy.step0(begin)
        middle = env.first(m0.tanh()*policy.action_mask[0])
        donor_h0 = replace(permute_history(middle,within),current=middle.current[within])
        m1,_,mem1 = policy.step1(donor_h0,mem)
        end,candidates,mask = env.finish_try(m1.tanh()*policy.action_mask[1])
        prefix = FIRST_FRAMES
        end = replace(end,history=torch.cat((donor_h0.history,end.history[:,prefix:]),1),
                      valid=torch.cat((donor_h0.valid,end.valid[:,prefix:]),1),
                      phase=torch.cat((donor_h0.phase,end.phase[:,prefix:]),1),
                      timestamps=torch.cat((donor_h0.timestamps,end.timestamps[:,prefix:]),1),
                      effort_valid=torch.cat((donor_h0.effort_valid,end.effort_valid[:,prefix:]),1))
        logits,_,_,_ = policy.step2(end,mem1,candidates,mask)
        parcel,fold = env.physical_preparation()
        command = env.commanded_xy
        original = full.inputs.end.geometry
        upstream = dict(actual_bag_motion_mm=float(parcel.mean()*1000.),
                        retained_fold_mm=float(fold.mean()*1000.),
                        commanded_sweep_mm=float(command.norm(dim=1).mean()*1000.),
                        final_visible_pose_shift_mm=float((end.geometry[:,:2]-original[:,:2]).norm(dim=1).mean()*1000.))
        insert("upstream_h0_reexecuted",env.execute(choices(logits,mask)),group,meta)
    if effort_suite:
        for mode in ("partial","episode","zero","actor_off","physical_failure"):
            if not details and mode == "physical_failure":
                continue
            env.sensor_mode = mode
            p = collect_prefix(env,policy,seed,base)
            k = choices(p.heads.logits,p.inputs.candidate_mask)
            insert(mode,env.execute(k),group,meta)
    env.sensor_mode = "complete"
    if kin_policy is not None:
        p = collect_prefix(env,kin_policy,seed,base,kin_only=True)
        insert("independent_kin",env.execute(choices(p.heads.logits,p.inputs.candidate_mask)),group,meta)
    env.sensor_mode = original_sensor
    contrasts = {name:paired(records["full"],v,group) for name,v in records.items() if name!="full"}
    if "oracle_learned" in records and "oracle_no_try" in records:
        contrasts["learned_physical_preparation"] = paired(records["oracle_learned"],records["oracle_no_try"],group)
    for mode in ("fixed_absolute","fixed_scaled"):
        if mode+"_shuffled" in records:
            contrasts[mode+"_history"] = paired(records[mode],records[mode+"_shuffled"],group)
            full,shuffled,baseline,control = (records[k] for k in ("full","within",mode,mode+"_shuffled"))
            valid = (full["physics_validity"].bool() & shuffled["physics_validity"].bool()
                     & baseline["physics_validity"].bool() & control["physics_validity"].bool())
            contrasts[mode+"_information_interaction"] = _paired_bootstrap(
                (full["task_success"]-shuffled["task_success"]).cpu().numpy(),
                (baseline["task_success"]-control["task_success"]).cpu().numpy(),group.cpu().numpy(),valid.cpu().numpy())
        if mode+"_oracle" in records:
            contrasts[mode+"_physical_preparation"] = paired(records[mode+"_oracle"],records["oracle_no_try"],group)
    outcome_log = {}
    if details:
        for name,value in records.items():
            outcome_log[name] = {k:v.cpu().tolist() for k,v in value.items()}
        outcome_log["strata"] = group.cpu().tolist()
        outcome_log.update({name:value.cpu().tolist() for name,value in rows.items()})
    return dict(seed=seed,base=base,worlds=env.worlds,domain=env.domain,groups=summaries,
                contrasts=contrasts,trace=trace,candidate=oracle,outcomes=outcome_log,upstream=upstream,
                wall_s=perf_counter()-started,physics_steps=env.macro_steps+branches.macro_steps-before)

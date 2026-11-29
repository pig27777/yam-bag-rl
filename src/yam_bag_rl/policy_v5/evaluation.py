"""Same-snapshot physical gates, validation and locked V5 comparisons."""

import numpy as np
import torch

from ..envs.surrogate_run import REGIMES, _paired_bootstrap
from ..envs.surrogate_v5 import V5Environment
from .models import EFF, KIN, masked_categorical
from .rollout import collect_prefix, fork
from ..envs.surrogate_v5_physics import film_audit

VALID_SEED, VALID_BASE = 91735, 3_480_000
FINAL_SEED, FINAL_BASE = 536173, 8_404_000
CHECK_SEED, CHECK_BASE = 731899, 3_002_000
FULL = "V5 Full (Kin + Gated Effort)"
BEST = "Best Fixed"
ORACLE = "Same-Candidate Privileged Oracle"
HISTORY = "V5 Matched Shuffled History"
KIN_ONLY = "V5 Kin-Only"


def choices(logits, mask):
    return logits.masked_fill(~mask,-torch.inf).argmax(1).masked_fill(~mask.any(1),-1)


def paired(a,b,regimes):
    return _paired_bootstrap(a["task_success"].cpu().numpy(),b["task_success"].cpu().numpy(),
                             regimes.cpu().numpy(),
                             (a["physics_validity"].bool()&b["physics_validity"].bool()).cpu().numpy())


def rate(a, mask=None):
    ok = a["physics_validity"].bool()
    if mask is not None:
        ok = ok & mask
    return None if not bool(ok.any()) else float(a["task_success"][ok].float().mean())


def statistics(a):
    ok = a["physics_validity"].bool()
    n = int(ok.sum())
    breakdown = {}
    for i,name in enumerate(REGIMES):
        group = a["regime"]==i
        count = int(group.sum())
        good = int((group & ok).sum())
        success = int(a["task_success"][group].sum())
        breakdown[name] = dict(n=count,valid=good,success=success,
                               rate=success/good if good else None)
    return dict(n=len(ok),valid=n,success=int(a["task_success"].sum()),
                rate=rate(a),by_regime={name:row["rate"] for name,row in breakdown.items()},
                strata=breakdown)


def candidate_oracle(p, env, branches, fanout=8):
    mask = p.inputs.candidate_mask
    n,k = mask.shape
    snap = env.snapshot_try()
    recorded = []
    for begin in range(0,k,fanout):
        ids = torch.arange(begin,begin+fanout,device=mask.device).expand(n,-1)
        allowed = mask.gather(1,ids)
        out = fork(p,branches,snap,ids.masked_fill(~allowed,-1))
        recorded.append((out["task_success"].bool()&allowed,out["physics_validity"].bool()&allowed))
    success = torch.cat([x[0] for x in recorded],1)
    valid = torch.cat([x[1] for x in recorded],1)
    return success,valid


def oracle_outcome(success,valid,regime):
    return dict(task_success=success.any(1).float(),physics_validity=valid.any(1).float(),regime=regime)


def oracle_creation(pre, pre_valid, post, post_valid, regime):
    common = pre_valid & post_valid
    after = oracle_outcome(post & common,common,regime)
    before = oracle_outcome(pre & common,common,regime)
    return paired(after,before,regime)


def changed_probe(full, alternate):
    action = full.heads.mean[:,1].tanh()-alternate.heads.mean[:,1].tanh()
    active = full.active & alternate.active
    denom = active.sum().clamp_min(1)

    def average(value):
        return float((value*active).sum()/denom)

    return dict(active_pairs=int(active.sum()),
                position_m=average((action[:,9:12]*action.new_tensor([.060,.060,.013])).norm(dim=1)),
                angle_rad=average((action[:,3:6]*.12).norm(dim=1)),
                width_m=average(action[:,12].abs()*.015),
                vertical_probe_target_m=average(action[:,11].abs()*.013))


def film_state(env):
    env._launch(film_audit,env.worlds,env.film,env.film_metrics)
    return env.own(env.film_metrics)


@torch.no_grad()
def physical_check(env, branches, policy):
    no_try = collect_prefix(env,policy,CHECK_SEED,CHECK_BASE,probe="none")
    regime = env.own(env.scene.regime)
    before_success,before_valid = candidate_oracle(no_try,env,branches)
    best = env.execute(torch.zeros(env.worlds,device=env.torch_device,dtype=torch.long))
    fixed = collect_prefix(env,policy,CHECK_SEED,CHECK_BASE,probe="fixed")
    physical = film_state(env)
    after_success,after_valid = candidate_oracle(fixed,env,branches)
    flat = regime == 3
    edge = slice(8,28)
    a = oracle_outcome(before_success,before_valid,regime)
    b = oracle_outcome(after_success,after_valid,regime)
    shift = (fixed.inputs.end.geometry[:,:2]-no_try.inputs.end.geometry[:,:2]).norm(dim=-1)
    angle = torch.atan2(fixed.inputs.end.geometry[:,4],fixed.inputs.end.geometry[:,3])
    angle -= torch.atan2(no_try.inputs.end.geometry[:,4],no_try.inputs.end.geometry[:,3])
    gates = dict(flat_top_no_capture=bool((best["ever_captured"][flat]==0).all()),
                 flat_top_success_drop=rate(best,flat)==0.,
                 flat_seam_path=bool(before_success[flat,edge].any()),
                 flat_drag_path=bool(after_success[flat,edge].any()),
                 physically_moved=bool(shift[flat].mean()>.001 and angle[flat].abs().mean()>1.e-4
                                       and physical[flat,2].mean()>0.),
                 fixed_validity=bool(best["physics_validity"].mean()>=.98))
    return dict(status="PASS" if all(gates.values()) else "FAIL",gates=gates,
                seed=CHECK_SEED,base=CHECK_BASE,best_fixed=statistics(best),oracle_pre=statistics(a),
                oracle_post=statistics(b),flat_side_successful_candidates_pre=int(before_success[flat,edge].sum()),
                flat_side_successful_candidates_post=int(after_success[flat,edge].sum()),
                new_oracle_reachable=int((~a["task_success"].bool()&b["task_success"].bool()).sum()),
                drag_flat_mean_xy_m=float(shift[flat].mean()),drag_flat_mean_yaw_rad=float(angle[flat].abs().mean()),
                drag_flat_mean_bunch_m=float(physical[flat,2].mean()),stage1_available=float(fixed.active.float().mean()),
                candidate_valid_fraction_pre=float(before_valid.sum()/no_try.inputs.candidate_mask.sum()),
                candidate_valid_fraction_post=float(after_valid.sum()/fixed.inputs.candidate_mask.sum()))


def history_probe(device, policy, rgb=False):
    env = V5Environment(256,device,rgb=rgb)
    gen = torch.Generator(device=device).manual_seed(173038)
    feature_vectors, labels, valid = [],[],[]
    for i,mode in enumerate(("fixed","random")):
        p = collect_prefix(env,policy,56103+i,3_120_000+i*256,generator=gen,probe=mode,training=True)
        hist = p.inputs.end
        mask = hist.valid & ((hist.phase==2)|(hist.phase==3))
        x = hist.history
        accum = (x*mask[...,None]).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
        peak = (x.abs()*mask[...,None]).amax(1)
        sq = ((x-accum[:,None]).square()*mask[...,None]).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
        feature_vectors.append(torch.stack((accum,peak,sq.sqrt()),1))
        labels.append(env.own(env.scene.regime).long())
        valid.append(p.private[:,2,47]==0)
    x,y,ok = torch.cat(feature_vectors),torch.cat(labels),torch.cat(valid)
    n = len(y)
    indices = ok.nonzero().squeeze(1)
    indices = indices[torch.randperm(len(indices),device=device,generator=gen)]
    n_train = int(.75*len(indices))
    train,test = indices[:n_train],indices[n_train:]
    metrics = {}
    for key,cols in (("kin_only",KIN),("effort_only",EFF),("full",KIN+EFF)):
        z = x[:,:,list(cols)].flatten(1)
        mu,std = z[train].mean(0),z[train].std(0,unbiased=False).clamp_min(.004)
        z = ((z-mu)/std).clamp(-8.,8.)
        net = torch.nn.Sequential(torch.nn.Linear(z.shape[1],64),torch.nn.SiLU(),torch.nn.Linear(64,4)).to(device)
        opt = torch.optim.Adam(net.parameters(),lr=.002,weight_decay=.005)
        for _ in range(30):
            for ids in train[torch.randperm(len(train),device=device,generator=gen)].split(64):
                loss = torch.nn.functional.cross_entropy(net(z[ids]),y[ids])
                opt.zero_grad()
                loss.backward()
                opt.step()
        with torch.no_grad():
            prediction = net(z[test]).argmax(1)
            metrics[key] = dict(accuracy=float((y[test]==prediction).float().mean()),
                                by_regime={name:float((prediction[y[test]==i]==i).float().mean())
                                           for i,name in enumerate(REGIMES)})
    return dict(status="PASS" if len(indices)>=.98*n and all(np.isfinite(v["accuracy"]) for v in metrics.values()) else "FAIL",
                attempts=n,valid=len(indices),training_states=len(train),test_states=len(test),metrics=metrics,
                physics_steps=env.macro_steps)


@torch.no_grad()
def validation(env, branches, policy, *, warm=False):
    base = collect_prefix(env,policy,VALID_SEED,VALID_BASE,probe="none")
    fixed = env.execute(torch.zeros(env.worlds,device=env.torch_device,dtype=torch.long))
    p = collect_prefix(env,policy,VALID_SEED,VALID_BASE)
    snap = env.snapshot_try()
    regime = env.own(env.scene.regime)
    picked = choices(p.heads.logits,p.inputs.candidate_mask)
    y = env.execute(picked)
    result = dict(n=env.worlds,fixed=statistics(fixed),policy=statistics(y),paired=paired(y,fixed,regime),
                  unload=float(p.step0_unload.float().mean()),step1_valid=float(p.active.float().mean()))
    if warm:
        result["pass"] = (result["paired"]["n"] >= .98*env.worlds and
                          result["paired"]["ci95"][0] > 0.)
        return result

    env.restore_try(snap)
    post,post_valid = candidate_oracle(p,env,branches)
    geo = p.inputs.candidate_mask
    mass = masked_categorical(p.heads.logits,geo)[1]
    cross = collect_prefix(env,policy,VALID_SEED,VALID_BASE,matched_history=True)
    shuffled = env.execute(choices(cross.heads.logits,cross.inputs.candidate_mask))
    geom = p.inputs.end.geometry
    result.update(history=paired(y,shuffled,regime),h0_shift=changed_probe(p,cross),
        oracle_post=float(post.any(1).float().mean()),
        oracle_select_gap=paired(oracle_outcome(post,post_valid,regime),y,regime),
        oracle_policy_expectation_gap=float((post.any(1).float()-(mass*post).sum(1)).mean()),
        film_shift_m=float((geom[:,:2]-p.inputs.start.geometry[:,:2]).norm(dim=1).mean()),
        oracle_post_valid=int(post_valid.any(1).sum()))
    base = collect_prefix(env,policy,VALID_SEED,VALID_BASE,probe="none")
    pre,pre_valid = candidate_oracle(base,env,branches)
    result["oracle_pre"] = float(pre.any(1).float().mean())
    result["oracle_create_gap"] = oracle_creation(pre,pre_valid,post,post_valid,regime)
    result["oracle_pre_valid"] = int(pre_valid.any(1).sum())
    return result


@torch.no_grad()
def held_out(env, branches, policy):
    outcomes = {}
    base = collect_prefix(env,policy,FINAL_SEED,FINAL_BASE,probe="none")
    snap = env.snapshot_try()
    outcomes[BEST] = env.execute(torch.zeros(env.worlds,device=env.torch_device,dtype=torch.long))
    env.restore_try(snap)
    outcomes["V5 No-Try"] = env.execute(choices(base.heads.logits,base.inputs.candidate_mask))
    env.restore_try(snap)
    pre,valid_pre = candidate_oracle(base,env,branches)

    fixed = collect_prefix(env,policy,FINAL_SEED,FINAL_BASE,probe="fixed")
    outcomes["V5 Fixed Try"] = env.execute(choices(fixed.heads.logits,fixed.inputs.candidate_mask))
    p = collect_prefix(env,policy,FINAL_SEED,FINAL_BASE)
    snap = env.snapshot_try()
    regime = env.own(env.scene.regime)
    the_film = film_state(env)
    selected = choices(p.heads.logits,p.inputs.candidate_mask)
    outcomes[FULL] = env.execute(selected)
    env.restore_try(snap)
    post,valid_post = candidate_oracle(p,env,branches)
    outcomes[ORACLE] = oracle_outcome(post,valid_post,regime)
    cross = collect_prefix(env,policy,FINAL_SEED,FINAL_BASE,matched_history=True)
    outcomes[HISTORY] = env.execute(choices(cross.heads.logits,cross.inputs.candidate_mask))
    kin = collect_prefix(env,policy,FINAL_SEED,FINAL_BASE,kin_only=True)
    outcomes[KIN_ONLY] = env.execute(choices(kin.heads.logits,kin.inputs.candidate_mask))
    flat_success = (regime==3)&(outcomes[FULL]["task_success"]>0)
    displacement = (p.inputs.end.geometry[:,:2]-p.inputs.start.geometry[:,:2]).norm(dim=1)
    # Trajectory classification only. Neither this threshold nor these
    # categories enter candidate generation, task rewards or physics.
    dragged = p.active & (displacement>=.010) & (the_film[:,0]>=.010)
    chosen_edge = (selected>=8)&(selected<28)
    prob = masked_categorical(p.heads.logits,p.inputs.candidate_mask)[1]
    groups = {mode: statistics(outcomes[mode]) for mode in
              (BEST,"V5 No-Try","V5 Fixed Try",FULL,HISTORY,KIN_ONLY,ORACLE)}
    comparisons = {key:paired(outcomes[FULL],outcome,regime) for key,outcome in outcomes.items() if key!=FULL}
    valid_stack = torch.stack([outcomes[key]["physics_validity"].bool() for key in groups])
    success_stack = torch.stack([outcomes[key]["task_success"].bool() for key in groups])

    behavior = {}
    for key, group in (("direct_seam_or_corner",flat_success & ~dragged & chosen_edge),
                       ("drag_then_grasp",flat_success & dragged),
                       ("other",flat_success & ~dragged & ~chosen_edge)):
        action = p.heads.mean[:,1].tanh()
        behavior[key] = dict(n=int(group.sum()),candidate_ids=selected[group].tolist(),
                             episode_ids=(FINAL_BASE+group.nonzero().flatten()).tolist(),
                             mean_net_xy_mm=float(displacement[group].mean()*1000.) if group.any() else None,
                             mean_sweep_path_mm=float(the_film[group,0].mean()*1000.) if group.any() else None,
                             mean_retained_slack_mm=float(the_film[group,2].mean()*1000.) if group.any() else None,
                             mean_commanded_step1_xy_mm=float(
                                 (60.*action[group,9:11]).norm(dim=1).mean()) if group.any() else None)

    return dict(seed=FINAL_SEED,base=FINAL_BASE,n=env.worlds,groups=groups,paired_full_minus=comparisons,
                step0_unload=float(p.step0_unload.float().mean()),step1_valid=float(p.active.float().mean()),
                delta_create=oracle_creation(pre,valid_pre,post,valid_post,regime),
                delta_select=paired(outcomes[ORACLE],outcomes[FULL],regime),
                delta_history=comparisons[HISTORY],delta_effort=comparisons[KIN_ONLY],
                probability_weighted_oracle_gap=float((post.any(1).float()-(prob*post).sum(1)).mean()),
                history_intervention=changed_probe(p,cross),
                history_definition="H0 donor in the same regime and Step 1 eligibility, followed by physical Step 1",
                oracle_definition="single physical execution per valid candidate and identical prefix snapshot",
                oracle_candidates=post.shape[1],oracle_pre_valid=int(valid_pre.any(1).sum()),
                flat_full_successes=int(flat_success.sum()),
                flat_direct_edge=int((flat_success & ~dragged & chosen_edge).sum()),
                flat_drag_then_grasp=int((flat_success & dragged).sum()),
                flat_other=int((flat_success & ~dragged & ~chosen_edge).sum()),
                flat_trajectory_breakdown=behavior,
                flat_physical_pose_change_m=float(displacement[regime==3].mean()),
                flat_post_try_bunch_m=float(the_film[regime==3,2].mean())), dict(
        groups=np.array(list(groups)),regime=regime.cpu().numpy(),
        success=success_stack.cpu().numpy(),valid=valid_stack.cpu().numpy(),
        candidate_labels=post.cpu().numpy(),candidate_valid=valid_post.cpu().numpy(),
        selected=selected.cpu().numpy(),drag_xy_m=displacement.cpu().numpy())

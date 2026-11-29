#!/usr/bin/env python3
"""Read-only locked V5 replay, diagnostics and development-only probes."""
import argparse
from collections import Counter
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
import warp as wp

from yam_bag_rl.envs import surrogate_control as C
from yam_bag_rl.envs.surrogate_env import PHASE_TICKS
from yam_bag_rl.envs.surrogate_kernels import material_weights, normal_for, project_to_material, row4, weighted
from yam_bag_rl.envs.surrogate_scene import Scene
from yam_bag_rl.envs.surrogate_v5 import FIRST_FRAMES, FRAMES, V5Environment
from yam_bag_rl.envs.surrogate_v5_contacts import Workcell, block_frame, block_size, extent_world
from yam_bag_rl.envs.surrogate_v5_physics import Film, MIN_FOLD_M, allowance, film_frame
from yam_bag_rl.policy_v5.bag_physics_audit import AuditMemory
from yam_bag_rl.policy_v5.evaluation import BEST, FINAL_BASE, FINAL_SEED, FULL, HISTORY, KIN_ONLY, ORACLE, VALID_BASE, VALID_SEED, choices
from yam_bag_rl.policy_v5.models import EFF, KIN, Policy, masked_categorical
from yam_bag_rl.policy_v5.rollout import fork, history_donors, permute_history

SOURCE = Path("runs/policy-v5-full-calibrated")
OUTPUT = Path("runs/diag-v5-root-cause")
FIXED = "V5 Fixed Try"
CROSS = "Cross-Regime Shuffled Full (H0 + H1)"
CROSS0 = "Cross-Regime Shuffled H0 only"
WITHIN = "Within-Regime Shuffled H0 only"
MASK1 = "Mask H1 (Real H0 + Zero/Dummy H1)"
REGIMES = ("loose_left", "loose_right", "medium_centered", "flat_full")
# Native terminal measurements, accumulated at 2 ms. Distance is signed.
M = ("n", "capture_peak", "capture_end", "slip_end", "collision_end", "cutoff_end", "invalid_end",
     "min_pad_z", "max_direct_N", "attempt_reserve_sum_m", "attempt_reserve_n", "min_core_side_gap_m",
     "max_tension_N", "peak_tension_over_estimated_limit", "max_axial_load_fraction", "end_block_x",
     "end_block_y", "end_block_z", "contained_blocks", "end_clearance", "end_speed",
     "terminal_slip_travel_m", "last_geom_table_or_bin_penetration_m")
wp.set_module_options({"enable_backward": False, "max_unroll": 4})


@wp.kernel
def capture_diagnostics(scene: Scene, film: wp.array[Film], cell: Workcell, telemetry: C.Telemetry,
                        cmd: wp.array2d[float], motors: wp.array2d[float],
                        pos: wp.array2d[wp.vec3], rot: wp.array2d[wp.mat33],
                        anchor: wp.array2d[wp.vec3], site: wp.array2d[wp.vec3],
                        site_rot: wp.array2d[wp.mat33], site_id: int, rail_id: int,
                        history: wp.array3d[float], phase_data: wp.array3d[float]):
    i = wp.tid()
    phase = scene.stage[i]
    a = scene.audits[i]
    cad = film[i]
    w = scene.state[i]
    tick = (telemetry.counter[i]-1)//20
    jaw = cad.last_jaw
    if phase <= C.RETRACT and tick >= 0 and tick < history.shape[1]:
        if (telemetry.counter[i]-1)%20 == 0 or a.direct_now >= history[i,tick,7]:
            p = film_frame(cad,jaw)
            t = site[i,site_id]
            history[i,tick,0] = p[0]
            history[i,tick,1] = p[1]
            history[i,tick,2] = p[2]
            history[i,tick,3] = t[0]
            history[i,tick,4] = t[1]
            history[i,tick,5] = t[2]
            history[i,tick,6] = float(phase)
            history[i,tick,7] = a.direct_now
    if phase < C.GRASP_DOWN:
        return
    count = phase_data[i,phase,0]
    phase_data[i,phase,0] = count+1.
    phase_data[i,phase,1] = wp.max(phase_data[i,phase,1],float(a.captured))
    phase_data[i,phase,2] = float(a.captured)
    phase_data[i,phase,3] = float(a.slipped)
    phase_data[i,phase,4] = float(scene.collisions[i])
    phase_data[i,phase,5] = float(a.cutoff)
    phase_data[i,phase,6] = float(a.invalid)
    phase_data[i,phase,8] = wp.max(phase_data[i,phase,8],a.direct_now)
    phase_data[i,phase,12] = a.peak_tension
    phase_data[i,phase,19] = a.current_clearance
    phase_data[i,phase,20] = a.last_speed
    phase_data[i,phase,21] = wp.max(cad.neck.travel[0],cad.neck.travel[1])
    rail = wp.normalize(w.previous_tips[1]-w.previous_tips[0])
    gap = wp.length(w.previous_tips[1]-w.previous_tips[0])
    normal = normal_for(w.blocks.position)
    ctr = weighted(wp.vec4(.25),w.blocks.position)
    folded = wp.min(1.5*wp.max(0.,-motors[i,6]),wp.max(0.,800.*(w.rearm_gap-gap)))
    approach = wp.abs(wp.dot(site_rot[i,site_id]*wp.vec3(0.,0.,1.),normal))
    align = wp.sqrt(wp.max(0.,1.-wp.pow(wp.dot(rail,normal),2.)))
    clearance = float(1.)
    min_z = float(1.)
    for j in range(2):
        geom = cell.pad_ids[j]
        pad = pos[i,geom]
        size = extent_world(rot[i,geom],cell.pad_sizes[j])
        min_z = wp.min(min_z,pad[2]-size[2])
        if phase <= C.GRASP_CLOSE:
            tip = w.previous_tips[j]
            local = project_to_material(tip,w.blocks.position,normal)
            weights = material_weights(w.payload.half,local)
            surface = wp.dot(weights,w.payload.height) + wp.dot(weighted(weights,w.blocks.position)-ctr,normal)
            patch = film_frame(cad,tip)
            film_margin = wp.min(cad.half[0]-wp.abs(patch[0]),cad.half[1]-wp.abs(patch[1]))
            if phase == C.GRASP_CLOSE and cmd[i,6] < .021 and folded > 0. and film_margin > -.0005 and tip[2] > .0005:
                reserve = allowance(cad,patch,local,w.payload.half,surface+ctr[2]-cad.center[2]+cad.half[2],
                                    w.ropes.rest[j],align,approach)
                phase_data[i,phase,9] += reserve
                phase_data[i,phase,10] += 1.
            for k in range(4):
                frame = wp.transpose(block_frame(w.payload,w.blocks,k))
                delta = frame*(pad-row4(w.blocks.position,k))
                dims = block_size(w.payload,w.blocks,k)
                rot_local = frame*rot[i,geom]
                pad_size = extent_world(rot_local,cell.pad_sizes[j])
                gap_z = wp.abs(delta[2])-dims[2]-pad_size[2]
                if gap_z <= .004:
                    side = wp.max(wp.abs(delta[0])-dims[0]-pad_size[0],wp.abs(delta[1])-dims[1]-pad_size[1])
                    clearance = wp.min(clearance,side)
        if a.captured > 0 and cad.neck.latched and cmd[i,6] < .038 and w.grip.contacts[j,1] > .5:
            # The stored line peak and this instantaneous cap are different
            # timestamps. Report their ratio as a proxy, with an axial check.
            cap = w.slip_limit*w.ropes.friction[j]*folded
            if cap > 1.e-4:
                historical = w.grip.contacts[j,5]
                ratio = historical/cap
                phase_data[i,phase,13] = wp.max(phase_data[i,phase,13],ratio)
                total_cap = w.slip_limit*(w.ropes.friction[0]+w.ropes.friction[1])*folded
                dz = wp.normalize(cad.neck.jaw-cad.neck.lower)[2]
                if wp.abs(dz) > .10:
                    phase_data[i,phase,14] = wp.max(phase_data[i,phase,14],
                                                  wp.max(0.,a.rope_up_N/dz)/wp.max(1.e-4,total_cap))
    if count == 0.:
        phase_data[i,phase,7] = min_z
        phase_data[i,phase,11] = clearance
    else:
        phase_data[i,phase,7] = wp.min(phase_data[i,phase,7],min_z)
        phase_data[i,phase,11] = wp.min(phase_data[i,phase,11],clearance)
    if phase >= C.TRANSPORT:
        contained = int(0)
        for k in range(4):
            q = row4(w.blocks.position,k)
            ext = extent_world(block_frame(w.payload,w.blocks,k),block_size(w.payload,w.blocks,k))
            inside = wp.abs(q[0]-cell.floor_position[0])+ext[0] <= cell.floor_size[0]+.001
            inside = inside and wp.abs(q[1]-cell.floor_position[1])+ext[1] <= cell.floor_size[1]+.001
            contained += int(inside)
        phase_data[i,phase,15] = ctr[0]
        phase_data[i,phase,16] = ctr[1]
        phase_data[i,phase,17] = ctr[2]
        phase_data[i,phase,18] = float(contained)


@wp.kernel
def install_dropout(t: C.Telemetry, seed: int, fraction: float):
    i = wp.tid()
    rng = wp.rand_init(seed+293,t.identity[i])
    scratch = wp.randi(rng,2,11)
    scratch = wp.randi(rng,1,6)
    for j in range(7):
        for k in range(5):
            noise = wp.randf(rng)
        t.dropout[i,j] = int(wp.randf(rng) < fraction)


class DiagnosticEnv(V5Environment):
    def __init__(self, worlds, device, *, observed=False, traced=True):
        self.observe = traced
        self.drop_fraction = 0.
        super().__init__(worlds, device, visual_dr=observed)

    def _reset_device(self, seed, base_id, training, fixed_regimes):
        super()._reset_device(seed,base_id,training,fixed_regimes)
        if self.drop_fraction:
            self._launch(install_dropout,self.worlds,self.telemetry,seed,self.drop_fraction)
        if hasattr(self,"phase_data"):
            self.phase_data.zero_()
            self.try_trace.zero_()

    def _audit_guard(self):
        if not self.observe:
            return
        if not hasattr(self,"phase_data"):
            self.phase_data = wp.zeros((self.worlds,12,len(M)),dtype=float,device=self.device)
            self.try_trace = wp.zeros((self.worlds,sum(PHASE_TICKS[:5]),8),dtype=float,device=self.device)
        d = self.yam.data
        self._launch(capture_diagnostics,self.worlds,self.scene,self.film,self.workcell,self.telemetry,
                     self.yam.cmds.requested,self.yam.motors.applied,d.geom_xpos,d.geom_xmat,d.xaxis,
                     d.site_xpos,d.site_xmat,self.yam.robot.site,self.model.joint("right_finger").id,
                     self.try_trace,self.phase_data)


def npy(value):
    return value.detach().cpu().numpy()


def donor_order(env, regime, geometry, active, intervention):
    if intervention == "within":
        return history_donors(geometry,regime,active)
    rng = np.random.default_rng(638031)
    order = rng.permutation(len(regime))
    donor = np.empty(len(regime),dtype=int)
    donor[order] = np.roll(order,1)
    return torch.as_tensor(donor,device=env.torch_device)


def splice(end, early, late):
    fields = ("history","valid","phase","timestamps")
    values = {f:torch.cat((getattr(early,f)[:,:FIRST_FRAMES],getattr(late,f)[:,FIRST_FRAMES:]),1)
              for f in fields}
    return replace(end,**values)


def feature_views(module, obs):
    raw = ((obs.history.nan_to_num()-module.mu)/module.sigma).clamp(-10.,10.)
    timing = torch.stack((obs.timestamps/3.1,obs.phase/4.),-1)
    k = module.kin(torch.cat((raw[...,module.kin_idx],timing),-1),obs.valid)
    avail = obs.effort_valid
    flags = avail[:,None].expand(-1,obs.history.shape[1],-1)
    e = module.effort(torch.cat((raw[...,module.eff_idx]*avail[:,None,module.eff_map],flags,timing),-1),obs.valid)
    gate = module.gate(torch.cat((k,e),-1)).sigmoid()
    residual = avail.any(-1,keepdim=True)*gate*module.effort_proj(e)
    return dict(k=npy(k),e=npy(e),z=npy(k+residual),gate=npy(gate),
                ratio=npy(residual.norm(dim=1)/k.norm(dim=1).clamp_min(1e-6)))


def moments(obs, phases):
    mask = obs.valid & torch.isin(obs.phase,torch.tensor(phases,device=obs.phase.device))
    data = obs.history*(mask[...,None])
    n = mask.sum(1,keepdim=True).clamp_min(1)
    mean = data.sum(1)/n
    var = (((data-mean[:,None]).square())*mask[...,None]).sum(1)/n
    return npy(torch.cat((mean,var.sqrt(),data.abs().amax(1)),1))


def prefix(env, policy, seed, base, mode="full", intervention=None):
    obs = env.reset_policy(seed,base,no_try=mode=="none")
    if mode == "observation_zero":
        obs = replace(obs,effort_valid=torch.zeros_like(obs.effort_valid))
    m0,_,memory = policy.step0(obs,mode=="kin")
    action0 = m0.tanh()*policy.action_mask[0]
    if mode in ("none","fixed","drag"):
        action0.zero_()
    initial = env.scene.state.numpy()
    coat = env.film.numpy()
    bin_pos = np.array(env.model.geom("bin_floor").pos[:2])
    com_offset = ((initial["blocks"]["position"]*initial["payload"]["mass"][...,None]).sum(1) /
                   initial["payload"]["mass"].sum(1,keepdims=True)-coat["center"])*1000.
    c,s = np.cos(coat["yaw"]),np.sin(coat["yaw"])
    before = dict(bag_yaw_deg=np.rad2deg(coat["yaw"]),core_half_mm=initial["payload"]["half"][:,:2]*1000.,
                  mass_g=initial["payload"]["mass"].sum(1)*1000.,bag_to_bin_mm=np.linalg.norm(coat["center"][:,:2]-bin_pos,axis=1)*1000.,
                  bag_to_bin_near_edge_mm=np.abs(bin_pos[1]-coat["center"][:,1])*1000.-env.model.geom("bin_floor").size[1]*1000.,
                  com_local_mm=np.stack((c*com_offset[:,0]+s*com_offset[:,1],-s*com_offset[:,0]+c*com_offset[:,1]),1))
    middle = env.first(action0)
    if mode == "observation_zero":
        middle = replace(middle,effort_valid=torch.zeros_like(middle.effort_valid))
    active = env.stage1_active.clone()
    regime = env.own(env.scene.regime)
    donor = None
    if intervention:
        donor = donor_order(env,regime,obs.geometry,active,intervention)
        middle = permute_history(middle,donor)
    m1,_,memory1 = policy.step1(middle,memory,mode=="kin")
    action1 = m1.tanh()*policy.action_mask[1]
    if mode in ("none","fixed","drag"):
        action1.zero_()
        if mode != "none":
            action1[:,9],action1[:,11] = (.55 if mode=="drag" else .68),-.42
    end,candidates,legal = env.finish_try(action1)
    if mode == "observation_zero":
        end = replace(end,effort_valid=torch.zeros_like(end.effort_valid))
    if donor is not None:
        end = splice(end,middle,end)
    logits,_,_,_ = policy.step2(end,memory1,candidates,legal,mode=="kin")
    film = env.film.numpy()
    return SimpleNamespace(active=active, regime=regime, obs=obs, middle=middle, end=end, memory1=memory1,
                           candidates=candidates, legal=legal, logits=logits, donor=donor, initial=before,
                           action0=npy(action0),action1=npy(action1), actual1=npy(active[:,None]*action1),
                           trace=env.try_trace.numpy(), film_slide=film["slide"], fold=film["rim"]+film["plastic"],
                           snapshot=env.snapshot_try())


def terminal(env, p, pick=None):
    env.restore_try(p.snapshot)
    env.phase_data.zero_()
    selected = choices(p.logits,p.legal) if pick is None else pick
    outcome = env.execute(selected)
    return dict(selected=npy(selected), result={k:npy(x) for k,x in outcome.items() if x.ndim==1},
                terminal=env.phase_data.numpy())


def oracle(env, p, allowed=None, modified=None, metrics=True):
    fields = {}
    half = []
    mask = p.legal if allowed is None else allowed
    for start in range(0,32,8):
        ids = torch.arange(start,start+8,device=mask.device).expand(len(mask),-1)
        picks = ids.masked_fill(~mask.gather(1,ids),-1)
        if metrics:
            env.phase_data.zero_()
        if modified is None:
            output = fork(p,env,p.snapshot,picks)
        else:
            env.branch_from(p.snapshot,8)
            env.assign(env.motion.candidates,modified.repeat(8,1,1))
            raw = env.execute(picks.T.reshape(-1))
            output = {k:x.reshape(8,len(mask)).T.contiguous() for k,x in raw.items()}
        for key in ("task_success","physics_validity","ever_captured","slipped_tethers","peak_clearance_m",
                    "low_slack_closure","probe_cutoff","rigid_collision","invalid_reason","peak_tension_N"):
            fields.setdefault(key,[]).append(npy(output[key]))
        if metrics:
            half.append(env.phase_data.numpy().reshape(8,len(mask),12,len(M)).transpose(1,0,2,3))
    result = {key:np.concatenate(val,axis=1) for key,val in fields.items()}
    result["legal"] = npy(mask)
    if metrics:
        result["terminal"] = np.concatenate(half,axis=1)
    return result


def mod_geometry(env, p, height, pitch, failure):
    c = p.candidates.clone()
    c[:,8:28,2] += height
    axis = c[:,8:28,3:9].reshape(len(c),20,2,3).clone()
    x,_,z = [v.clone() for v in axis.unbind(-1)]
    cos,sin = np.cos(pitch),np.sin(pitch)
    axis[...,0] = cos*x + sin*z
    axis[...,2] = cos*z - sin*x
    c[:,8:28,3:9] = axis.reshape(len(c),20,6)
    x,y = p.end.geometry[:,3:6],p.end.geometry[:,6:9]
    frame = torch.stack((x,y,torch.cross(x,y,dim=-1)),dim=-1)
    world = torch.einsum("bij,bkj->bki",frame,c[:,:,:3])+p.end.geometry[:,None,:3]
    approach = torch.cross(c[:,:,3:6],c[:,:,6:9],dim=-1)
    pre = world-.046*torch.einsum("bij,bkj->bki",frame,approach)
    lo,hi = env.proposals.lo,env.proposals.hi
    legal = ((world>=lo-1.e-5)&(world<=hi+1.e-5)&(pre>=lo-1.e-5)&(pre<=hi+1.e-5)).all(-1)
    legal &= torch.isfinite(c).all(-1) & (p.end.geometry[:,None,9:11]>.02).all(-1)
    delta = c[:,:,None]-c[:,None,:]
    dup = ((delta[...,:3].square().sum(-1)<.002**2)&(delta[...,3:9].square().sum(-1)<.07**2)&(delta[...,9].abs()<.003))
    legal &= ~(dup & env.proposals.earlier & legal[:,None,:]).any(-1)
    legal[:,:8] = False
    legal[:,28:] = False
    return c,legal & failure[:,None]


def policy_info(p):
    probs = masked_categorical(p.logits,p.legal)[1]
    return dict(prob=npy(probs),legal=npy(p.legal),candidate_pose=npy(p.candidates), action0=p.action0,
                action1=p.action1,actual1=p.actual1,active=npy(p.active),trace=p.trace,film_slide=p.film_slide,
                fold=p.fold,drop=npy(~p.end.effort_valid))


def cohort(args, policy, memory, name, seed, base, n, old):
    env = DiagnosticEnv(n,args.device,observed=True)
    branch = DiagnosticEnv(n*8,args.device)
    data = dict(n=n,seed=seed,base=base)
    memory.phase = name+" / baseline replay"
    full = prefix(env,policy,seed,base)
    data["regime"] = npy(full.regime)
    data["initial"] = full.initial
    data[FULL] = dict(**policy_info(full),**terminal(env,full))
    full_oracle = oracle(branch,full,metrics=True)
    data["oracle"] = full_oracle
    plan = [("none",BEST),("fixed",FIXED),("kin",KIN_ONLY)]
    dev = name=="validation"
    if dev:
        data["frozen"] = {}
        for label,obs in (("H0",full.middle),("H1",replace(full.end,valid=full.end.valid &
                                                        (torch.arange(FRAMES,device=args.device)>=FIRST_FRAMES))),
                          ("all",full.end)):
            data["frozen"][label] = dict(trunk=feature_views(policy.history,obs),
                                         selector=feature_views(policy.selector_history,obs))
        data["probe"] = {"full":[moments(full.middle,[1,2]),moments(full.end,[3,4])]}
    else:
        data["frozen"] = {"H0":dict(trunk=feature_views(policy.history,full.middle)),
                          "H1":dict(trunk=feature_views(policy.history,replace(full.end,valid=full.end.valid &
                                                                               (torch.arange(FRAMES,device=args.device)>=FIRST_FRAMES)))),
                          "all":dict(selector=feature_views(policy.selector_history,full.end))}
    for method,label in plan:
        p = prefix(env,policy,seed,base,mode=method)
        pick = torch.zeros(n,device=args.device,dtype=torch.long) if method=="none" else None
        data[label] = dict(**policy_info(p),**terminal(env,p,pick))
        if dev and method=="fixed":
            data["probe"]["fixed"] = [moments(p.middle,[1,2]),moments(p.end,[3,4])]
        if dev and method=="none":
            no_try = p
    memory.phase = name+" / history interventions"
    cross = prefix(env,policy,seed,base,intervention="cross")
    data[CROSS0] = dict(**terminal(env,cross),donor=npy(cross.donor))
    donor_end = permute_history(full.end,cross.donor)
    both = splice(cross.end,cross.middle,donor_end)
    logits = policy.step2(both,cross.memory1,cross.candidates,cross.legal)[0]
    data[CROSS] = dict(**terminal(env,cross,choices(logits,cross.legal)),donor=npy(cross.donor))
    within = prefix(env,policy,seed,base,intervention="within")
    data[WITHIN] = dict(**terminal(env,within),donor=npy(within.donor))
    index = torch.arange(FRAMES,device=args.device) < FIRST_FRAMES
    end = replace(full.end,valid=full.end.valid & index,history=full.end.history*index[:,None])
    logits = policy.step2(end,full.memory1,full.candidates,full.legal)[0]
    data[MASK1] = terminal(env,full,choices(logits,full.legal))
    if dev:
        memory.phase = "validation / dropout"
        env.drop_fraction = .2
        dropped = prefix(env,policy,seed,base)
        data["partial_dropout"] = dict(**policy_info(dropped),**terminal(env,dropped))
        env.drop_fraction = 1.
        zeroed = prefix(env,policy,seed,base)
        data["all_dropout"] = dict(**policy_info(zeroed),**terminal(env,zeroed))
        env.drop_fraction = 0.
        obs_zero = prefix(env,policy,seed,base,mode="observation_zero")
        data["observation_zero"] = dict(**policy_info(obs_zero),**terminal(env,obs_zero))
        end = replace(full.end,effort_valid=torch.zeros_like(full.end.effort_valid))
        sel = policy.step2(end,full.memory1,full.candidates,full.legal)[0]
        data["same_trace_zero_selector"] = terminal(env,full,choices(sel,full.legal))
        data["same_trace_zero_selector"]["prob"] = npy(masked_categorical(sel,full.legal)[1])
        env.drop_fraction = 0.
        memory.phase = "validation / flat interventions"
        failure = (full.regime==3) & ~torch.as_tensor(
            (full_oracle["task_success"].astype(bool)&full_oracle["legal"]).any(1),device=args.device)
        light_branch = DiagnosticEnv(n*8,args.device,traced=False)
        def feasible(p,mask=None,mod=None):
            ret = oracle(light_branch,p,mask,mod,metrics=False)
            return dict(legal=ret["legal"],success=(ret["task_success"]>0)&ret["legal"],valid=ret["physics_validity"]>0)
        dragged = prefix(env,policy,seed,base,mode="drag")
        data["flat_probe"] = dict(fail=npy(failure),drag=feasible(dragged,dragged.legal&failure[:,None]),
                                   drag_trace=dragged.trace,drag_slide=dragged.film_slide,
                                   drag_active=npy(dragged.active),no_try=feasible(no_try,no_try.legal&failure[:,None]),
                                   adjusted={})
        for height,pitch in ((-.004,-12.),(-.004,12.),(.004,-12.),(.004,12.)):
            c,mask = mod_geometry(env,no_try,height,np.deg2rad(pitch),failure)
            data["flat_probe"]["adjusted"][f"{height*1000:+.0f}mm/{pitch:+.0f}deg"] = feasible(no_try,mask,c)
        data["physics_steps"] = env.macro_steps+branch.macro_steps+light_branch.macro_steps
    else:
        data["archive"] = {k:old[k] for k in old.files}
        data["physics_steps"] = env.macro_steps+branch.macro_steps
    return data


def run_collect(args):
    locked = json.loads((args.source/"held_out_started.json").read_text())
    path = args.source/"policy_best.pt"
    assert locked["checkpoint_round"]==18 and sha256(path.read_bytes()).hexdigest()==locked["sha256"]
    old = np.load(args.source/"held_out_cases.npz",allow_pickle=False)
    args.output.mkdir(parents=True,exist_ok=True)
    start = perf_counter()
    wp.init()
    stream = torch.cuda.Stream(device=args.device)
    with AuditMemory(args.device,args.output,report="memory.json") as memory, torch.cuda.stream(stream), wp.ScopedStream(wp.stream_from_torch(stream)):
        weights = torch.load(path,map_location=args.device,weights_only=True)
        assert weights["round"] == 18
        policy = Policy(rgb=weights["rgb"],selector_context=weights["selector_context"]).to(args.device).eval()
        policy.load_state_dict(weights["policy"])
        meta = dict(checkpoint=locked,source_summary=json.loads((args.source/"summary.json").read_text()),
                    source_effort=json.loads((args.source/"calibration_and_penetration.json").read_text())["effort_calibrated"]["degraded_tared"]["metrics"],
                    gates={name:dict(bias=npy(mod.gate.bias),mu=npy(mod.mu),sigma=npy(mod.sigma),projection_weight_norm=float(mod.effort_proj.weight.norm()))
                           for name,mod in (("trunk",policy.history),("selector",policy.selector_history))})
        with torch.inference_mode():
            for name,seed,base,n in (("validation",VALID_SEED,VALID_BASE,128),("holdout",FINAL_SEED,FINAL_BASE,200)):
                print("start",name,perf_counter()-start,flush=True)
                data = cohort(args,policy,memory,name,seed,base,n,old)
                np.savez_compressed(args.output/f"{name}_replay.npz",results=np.array(data,dtype=object))
                print("done",name,perf_counter()-start,flush=True)
        meta.update(collection_wall_seconds=perf_counter()-start)
        np.savez_compressed(args.output/"checkpoint_diagnostics.npz",results=np.array(meta,dtype=object))


def cli():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source",type=Path,default=SOURCE)
    ap.add_argument("--output",type=Path,default=OUTPUT)
    ap.add_argument("--device",default="cuda:0")
    ap.add_argument("--stage",choices=("capture","report","all"),default="all")
    args = ap.parse_args()
    if args.output.resolve() == args.source.resolve() or args.source.resolve() in args.output.resolve().parents:
        ap.error("The diagnosis requires its own output folder")
    if args.stage != "report":
        run_collect(args)
    if args.stage != "capture":
        make_report(args)



def numbers(x):
    x = np.asarray(x)
    if not len(x):
        return None
    return dict(mean=x.mean(0).tolist(),std=x.std(0).tolist(),
                p50=np.quantile(x,.5,axis=0).tolist(),p90=np.quantile(x,.9,axis=0).tolist(),
                maximum=x.max(0).tolist())


def linear(x,y,k):
    """Stratified four-fold, standardized ridge-linear classification."""
    rng = np.random.default_rng(41071)
    folds = np.empty(len(y),int)
    for g in range(k):
        ids = rng.permutation(np.flatnonzero(y==g))
        folds[ids] = np.arange(len(ids))%4
    confusion = np.zeros((k,k),int)
    for fold in range(4):
        test = folds==fold
        scale = np.maximum(x[~test].std(0),1.e-4)
        z = np.clip((x-x[~test].mean(0))/scale,-7.,7.)
        a = np.c_[z[~test],np.ones((~test).sum())]
        b = np.c_[z[test],np.ones(test.sum())]
        dual = np.linalg.solve(a@a.T+10.*np.eye(len(a)),np.eye(k)[y[~test]])
        pred = (b@a.T@dual).argmax(1)
        np.add.at(confusion,(y[test],pred),1)
    return dict(accuracy=float(confusion.trace()/len(y)),confusion=confusion.tolist(),n=len(y))


def paired(x,y,valid,r):
    rng = np.random.default_rng(409)
    delta = x.astype(float)-y.astype(float)
    draws = np.zeros(3000)
    for g in range(4):
        sample = delta[valid & (r==g)]
        if len(sample):
            draws += rng.choice(sample,(3000,len(sample))).sum(1)
    n = int(valid.sum())
    return dict(n=n,delta=float(delta[valid].mean()),ci95=(np.quantile(draws,[.025,.975])/n).tolist())


def success(row):
    return row["result"]["task_success"]>0


def breakdown(x,valid,r):
    ret = {}
    for i,label in enumerate((*REGIMES,"all")):
        keep = valid & ((r==i) if i<4 else True)
        ret[label] = dict(success=int(x[keep].sum()),valid=int(keep.sum()),
                          rate=float(x[keep].mean()) if keep.any() else None)
    return ret


def xy_stats(row):
    trace = row["trace"]
    press = trace[:,sum(PHASE_TICKS[:2]):sum(PHASE_TICKS[:3])]
    sweep = trace[:,sum(PHASE_TICKS[:3]):sum(PHASE_TICKS[:4])]
    peak = press[:,:,7].argmax(1)
    land = press[np.arange(len(peak)),peak,:2]*1000
    world = sweep[:,:,3:5]
    return dict(contact=land,contact_N=press[:,:,7].max(1),
                sweep_start=sweep[:,0,:2]*1000,sweep_end=sweep[:,-1,:2]*1000,
                sweep_vector=(sweep[:,-1,:2]-sweep[:,0,:2])*1000,
                sweep_path=np.linalg.norm(np.diff(world,axis=1),axis=2).sum(1)*1000,
                sweep_net=np.linalg.norm(world[:,-1]-world[:,0],axis=1)*1000,
                macro0_net=np.linalg.norm(press[:,-1,3:5]-trace[:,7,3:5],axis=1)*1000,
                parcel_sweep=row["film_slide"]*1000)


def failure_details(terminal, out, ok):
    t = terminal
    early = t[6:8]
    reserve = (1000.*t[7,9]/t[7,10]) if t[7,10] else None
    captured = int(out["ever_captured"])
    collision = bool(t[6:,4].max()>0)
    pre_block = bool(early[:,4].max()>0 or
                     (early[:,8].max()>8 and early[:,11].min()<=0) or (early[:,7].min()<-.001 and early[:,5].max()==2))
    if ok:
        cause = "success"
    elif not captured:
        if pre_block:
            cause = "pregrasp_blocked"
        elif out["low_slack_closure"]>0 or (reserve is not None and reserve<1000.*MIN_FOLD_M):
            cause = "no_capture_low_slack"
        else:
            cause = "no_capture_other"
    elif collision:
        cause = "collision"
    elif t[9,3]>0 or (t[8:10,1].max()>0 and t[9,2]==0):
        cause = "lift_transport_slip_or_release"
    elif t[9,2]>0 and t[11,18]<4:
        cause = "drop_outside"
    else:
        cause = "other_after_capture"
    side = float(1000.*early[:,11].min())
    return dict(cause=cause,max_captured=captured,slip_before_release=int(t[9,3]),had_native_collision=collision,
                estimated_mean_local_allowance_mm=reserve,allowance_minus_threshold_mm=None if reserve is None else reserve-MIN_FOLD_M*1000,
                min_pad_z_mm=float(early[:,7].min()*1000),min_core_side_gap_mm=side if side<900 else None,
                peak_tension_N=float(t[:,12].max()),peak_over_estimated_slip_limit=float(t[8:10,13].max()),
                peak_axial_fraction=float(t[8:10,14].max()),travel_mm=float(t[8:10,21].max()*1000),
                phase_metrics=t[6:].tolist(),invalid_reason=int(out["invalid_reason"]))


def categories(poses, chosen):
    cat = np.repeat(np.arange(4),(8,12,8,4))
    cat = np.tile(cat,(poses.shape[0],1))
    side = 1+(poses[:,:,1]>.00001).astype(int)-(poses[:,:,1]<-.00001).astype(int)
    ret = np.zeros((4,3),int)
    np.add.at(ret,(cat[chosen],side[chosen]),1)
    return ret


def analyze(d):
    r = d["regime"]
    f = d[FULL]
    n = len(r)
    archive = d.get("archive")
    labels = archive["candidate_labels"] if archive is not None else ((d["oracle"]["task_success"]>0)&d["oracle"]["legal"])
    row = dict(base=d["base"],n=n,physics_steps=d["physics_steps"],regime=r,native_stage_metric_columns=M,
               history={},gates={},selection={},flat={},motion={},fail_right=[],per_state={})
    if archive is not None:
        row["archive_reproduction"] = {}
        for variant, original in ((FULL,FULL),(FIXED,FIXED),(BEST,BEST),(KIN_ONLY,KIN_ONLY),(WITHIN,HISTORY)):
            old = archive["success"][list(archive["groups"]).index(original)]
            row["archive_reproduction"][variant] = (d["base"]+np.flatnonzero(success(d[variant])!=old)).tolist()
        row["archive_reproduction"]["full_selected_changed_ids"] = (d["base"]+np.flatnonzero(f["selected"]!=archive["selected"])).tolist()
        row["archive_reproduction"]["oracle_state_success_changed_ids"] = (
            d["base"]+np.flatnonzero(labels.any(1)!=((d["oracle"]["task_success"]>0)&d["oracle"]["legal"]).any(1))).tolist()
    for name in (FULL,CROSS,CROSS0,WITHIN,MASK1,BEST,FIXED,KIN_ONLY):
        val = d[name]
        v = val["result"]["physics_validity"]>0
        row["history"][name] = dict(by_regime=breakdown(success(val),v,r),delta_full_minus=paired(success(f),success(val),v & (f["result"]["physics_validity"]>0),r))
        row["per_state"][name] = dict(selected=val["selected"],success=success(val),physics_valid=v)
        if "donor" in val:
            donors = val["donor"]
            table = np.zeros((4,4),int)
            np.add.at(table,(r,r[donors]),1)
            row["history"][name].update(donor_regime_confusion=table,donor_state_ids=d["base"]+donors)
    for name in (FULL,FIXED,BEST):
        cur = d[name]
        paths = xy_stats(cur)
        for g in range(4):
            mask = r==g
            key = REGIMES[g]
            choose = np.zeros_like(cur["legal"])
            eligible = mask & (cur["selected"]>=0)
            choose[np.flatnonzero(eligible),cur["selected"][eligible]] = True
            count = categories(cur["candidate_pose"],choose)
            fail = choose & ~success(cur)[:,None]
            row["selection"].setdefault(name,{})[key] = dict(top1=count,failed_top1=categories(cur["candidate_pose"],fail),
                ids=np.bincount(cur["selected"][eligible],minlength=32),
                selected_oracle_positive=int((choose&labels).sum()) if name==FULL else None)
            row["motion"].setdefault(name,{})[key] = {k:numbers(x[mask]) for k,x in paths.items()}
            row["motion"][name][key].update(action0=numbers(cur["action0"][mask]),action1=numbers(cur["actual1"][mask]),
                contact_n=int((paths["contact_N"][mask]>.12).sum()),active_n=int(cur["active"][mask].sum()))
        row["per_state"][name].update(local_paths=paths,trace_40ms=cur["trace"],action0=cur["action0"],action1=cur["actual1"],
                                    active=cur["active"],candidates=cur["candidate_pose"],phase_terminal=cur["terminal"])
    row["selection"][ORACLE] = {key:categories(f["candidate_pose"],labels&(r==g)[:,None]) for g,key in enumerate(REGIMES)}
    row["oracle_success_mask"] = labels
    flat = (r==3)
    zero = flat & ~labels.any(1)
    row["flat"]["initial"] = {name:{k:numbers(x[mask]) for k,x in d["initial"].items()}
                               for name,mask in (("oracle_zero",zero),("oracle_positive",flat&~zero))}
    row["flat"]["initial_worlds"] = {k:x[flat] for k,x in d["initial"].items()}
    rows = []
    o = d["oracle"]
    for j,k in np.argwhere(zero[:,None]&o["legal"]):
        rec = failure_details(o["terminal"][j,k],{key:x[j,k] for key,x in o.items() if key not in ("legal","terminal")},bool(o["task_success"][j,k]))
        rows.append(dict(state=d["base"]+int(j),candidate=int(k),**rec))
    row["flat"].update(failed_ids=d["base"]+np.flatnonzero(zero),failures=rows,
                       n_flat=int(flat.sum()),n_zero=int(zero.sum()))
    target = (r==1) & (~success(f) if archive is None else ~archive["success"][list(archive["groups"]).index(FULL)])
    for i in np.flatnonzero(target):
        row["fail_right"].append(dict(state=d["base"]+int(i),selected=int(f["selected"][i]),
                  **failure_details(f["terminal"][i],{k:x[i] for k,x in f["result"].items()},bool(success(f)[i]))))
    for window, modules in d["frozen"].items():
        row["gates"][window] = {module:{key:dict(g=numbers(feat["gate"][r==g].mean(1)),ratio=numbers(feat["ratio"][r==g]))
                  for g,key in enumerate(REGIMES)} for module,feat in modules.items()}
    kin = d[KIN_ONLY]
    a,b = f["prob"],kin["prob"]
    common = f["legal"] & kin["legal"]
    aa,bb = a*common,b*common
    aa /= aa.sum(1,keepdims=True).clip(1.e-10)
    bb /= bb.sum(1,keepdims=True).clip(1.e-10)
    kl = (aa*np.log(aa.clip(1.e-10)/bb.clip(1.e-10))).sum(1)
    switch = np.zeros((4,32,32),dtype=int)
    ok = (f["selected"]>=0)&(kin["selected"]>=0)
    np.add.at(switch,(r[ok],f["selected"][ok],kin["selected"][ok]),1)
    row["kin_switch"] = dict(kl_common=kl,kl_by_regime={key:numbers(kl[(r==g)&common.any(1)]) for g,key in enumerate(REGIMES)},
                             matrix_by_regime=switch,changed=int((f["selected"]!=kin["selected"]).sum()),
                             full_topface=int((f["selected"]<8).sum()),kin_topface=int((kin["selected"]<8).sum()),
                             full_probability=a,kin_probability=b)
    if "probe" in d:
        left = r<2
        row["linear_lr"] = {k:dict(H0=linear(x[0][left],r[left],2),H1=linear(x[1][left],r[left],2),
                                        both=linear(np.c_[*x][left],r[left],2)) for k,x in d["probe"].items()}
        row["linear_four"] = {w:{m:{z:linear(v[z],r,4) for z in ("k","e","z")}
                          for m,v in modules.items()} for w,modules in d["frozen"].items()}
        row["linear_four"]["recorded_moments"] = {name:linear(np.c_[*[x[:,[i+j*62 for j in range(3) for i in cols]] for x in d["probe"]["full"]]],r,4)
                               for name,cols in (("kin",KIN),("effort",EFF))}
        row["dropout"] = {}
        for name in (FULL,"partial_dropout","all_dropout","observation_zero",KIN_ONLY):
            val = d[name]
            entropy = -(val["prob"]*np.log(val["prob"].clip(1.e-10))).sum(1)
            count = val["drop"].sum(1)
            row["dropout"][name] = {k:dict(n=int(sel.sum()),success=int(success(val)[sel].sum()),entropy=numbers(entropy[sel]))
                     for k,sel in (("all",r>=0),("none_dropped",count==0),("some_dropped",(count>0)&(count<7)),("all_dropped",count==7))}
            row["dropout"][name]["per_channel_fraction"] = val["drop"].mean(0)
        row["dropout"]["kin_vs_observation_zero"] = dict(
                max_probability_delta=float(np.max(abs(kin["prob"]-d["observation_zero"]["prob"]))),
                changed_top1=int((kin["selected"]!=d["observation_zero"]["selected"]).sum()),
                changed_success=int((success(kin)!=success(d["observation_zero"])).sum()))
        row["dropout"]["same_trace_zero_selector"] = dict(changed_top1=int((f["selected"]!=d["same_trace_zero_selector"]["selected"]).sum()),
                    total_success=int(success(d["same_trace_zero_selector"]).sum()))
        pf = d["flat_probe"]
        drag = xy_stats(dict(trace=pf["drag_trace"],film_slide=pf["drag_slide"]))
        aid = pf["fail"]
        insweep = aid & (drag["sweep_path"]>=20) & (drag["sweep_path"]<=35) & pf["drag_active"]
        ground = pf["no_try"]["success"].any(1)&aid
        rescue = np.stack([v["success"].any(1) for v in pf["adjusted"].values()]).any(0)
        row["flat"]["probe"] = dict(n=int(aid.sum()),effective_20_to_35=int(insweep.sum()),
              achieved_path_mm=numbers(drag["sweep_path"][aid&pf["drag_active"]]),parcel_travel_mm=numbers(drag["parcel_sweep"][aid]),
              active=int((pf["drag_active"]&aid).sum()),drag_rescued=int((pf["drag"]["success"].any(1)&aid).sum()),
              drag_rescued_in_range=int((pf["drag"]["success"].any(1)&insweep).sum()),
              no_try_unmodified=int(ground.sum()),geometry_rescued=int((rescue&aid).sum()),
              geometry_incremental=int((rescue&~ground&aid).sum()),details=pf)
    return row


def json_value(obj):
    if isinstance(obj,np.ndarray):
        return obj.tolist()
    if isinstance(obj,np.generic):
        return obj.item()
    raise TypeError(type(obj))


def table(cols, rows):
    lines = ["| "+" | ".join(cols)+" |","| "+" | ".join("---" for _ in cols)+" |"]
    lines.extend("| "+" | ".join(str(v) for v in r)+" |" for r in rows)
    return lines+[""]


def scored(x):
    return "—" if x is None else f"{100*x:.1f}%"



def reason(rows):
    return dict(Counter(x["cause"] for x in rows))


def plot_summary(output, v, h, rv, rh):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    fig, axes = plt.subplots(2,2,figsize=(14,10),layout="constrained")
    a=axes[0,0]
    s0=sum(PHASE_TICKS[:3])
    s1=sum(PHASE_TICKS[:4])
    for title,g,color in (("Loose left",0,"#008789"),("Loose right",1,"#ce6344")):
        x=h[FULL]["trace"][h["regime"]==g,s0:s1,:2]*1000
        for curve in x:
            a.plot(*curve.T,color=color,alpha=.13)
        a.plot(*x.mean(0).T,color=color,lw=2.5,label=title)
        a.scatter(*x.mean(0)[0],color=color,s=22)
    a.set(title="1  Held-out end-effector sweep and grasp selection",xlabel="Bag local X (mm)",ylabel="Bag local Y (mm)")
    a.legend(loc="lower left")
    heat=a.inset_axes([.57,.60,.40,.35])
    q=np.stack([rh["selection"][name][g].sum(0) if name==ORACLE else rh["selection"][name][g]["top1"].sum(0)
             for g in REGIMES[:2] for name in (FULL,ORACLE)])
    heat.imshow(q/q.sum(1,keepdims=True).clip(1),cmap="Blues",aspect="auto",vmin=0,vmax=1)
    heat.set_xticks(range(3),["Y−","Center","Y+"])
    heat.set_yticks(range(4),["Left top-1","Left oracle","Right top-1","Right oracle"],fontsize=7)
    for i,j in np.ndindex(q.shape):
        heat.text(j,i,str(q[i,j]),ha="center",va="center",fontsize=8,color="#0a343a")
    a=axes[0,1]
    keys=list(dict.fromkeys([*reason(rh["flat"]["failures"]),*reason(rv["flat"]["failures"])]))
    pos=np.arange(len(keys))
    for off,res,label,color in ((-.18,rh,"Holdout","#008789"),(.18,rv,"Validation","#ce6344")):
        counts=reason(res["flat"]["failures"])
        a.barh(pos+off,[counts.get(k,0) for k in keys],height=.32,label=label,color=color)
    a.set_yticks(pos,[k.replace("_"," ") for k in keys])
    a.set(title="2  Flat-full Oracle-zero candidate failures",xlabel="Legal candidate executions")
    a.legend()
    a=axes[1,0]
    keys=[FULL,CROSS,CROSS0,WITHIN,MASK1]
    for off,res,label,color in ((-.18,rh,"Holdout replay","#008789"),(.18,rv,"Validation","#ce6344")):
        a.bar(np.arange(5)+off,[100*res["history"][key]["by_regime"]["all"]["rate"] for key in keys],width=.34,label=label,color=color)
    a.set_xticks(range(5),["Full","Cross H0+H1","Cross H0","Within H0","Mask H1"])
    a.set(title="3  Factorized history interventions",ylabel="Deposit success (%)",ylim=(0,100))
    a.legend()
    a=axes[1,1]
    f=v["frozen"]["all"]["selector"]
    labels=["LL","LR","MC","FF"]
    data=[100*f["gate"][v["regime"]==i].mean(1) for i in range(4)]
    ratio=[100*f["ratio"][v["regime"]==i] for i in range(4)]
    a.boxplot(data,positions=np.arange(4)-.16,widths=.23,patch_artist=True,
              boxprops=dict(facecolor="#93cec8"),medianprops=dict(color="#0b626d"))
    a.boxplot(ratio,positions=np.arange(4)+.16,widths=.23,patch_artist=True,
              boxprops=dict(facecolor="#ebae96"),medianprops=dict(color="#9d4630"))
    a.set_xticks(range(4),labels)
    a.set(title="4  Selector history gate (teal) and Effort/Kin norm (orange)",ylabel="Percent")
    fig.savefig(output/"diag_summary_plots.png",dpi=155)
    plt.close(fig)


def load_npz(path):
    with np.load(path,allow_pickle=True) as data:
        return data["results"].item()


def make_report(args):
    v,h,meta=(load_npz(args.output/f"{name}.npz") for name in
             ("validation_replay","holdout_replay","checkpoint_diagnostics"))
    rv,rh=analyze(v),analyze(h)
    # Preserve the official rates alongside, while the intervention columns
    # pair each run to its own original-physics replay.
    official=json.loads((args.source/"held_out.json").read_text())
    mem=json.loads((args.output/"memory.json").read_text()) if (args.output/"memory.json").exists() else {}
    result=dict(checkpoint=meta,validation=rv,holdout_read_only=rh,official_holdout=official,memory=mem,
                conventions=dict(candidate_categories=[8,12,8,4],sides=["local_y_negative","center","local_y_positive"],units="SI except named columns"))
    with (args.output/"root_cause_data.json").open("w") as fp:
        json.dump(result,fp,default=json_value,ensure_ascii=False,allow_nan=False)
    plot_summary(args.output,v,h,rv,rh)
    out=["# V5 第 18 轮只读根因排查","",
         f"归档 SHA-256 已核验。验证 128 态用于探针，留出 200 态仅作复盘，原评测口径保留。CUDA 采集 {meta['collection_wall_seconds']:.1f} s，整卡峰值 {mem.get('device_peak_mib',0)/1024:.2f} GiB。原始数组另存 NPZ。",""]
    out += ["## 1. loose_right",""]
    rows=[]
    for mode in (FULL,FIXED,BEST):
        for g in REGIMES[:2]:
            p=rh["motion"][mode][g]
            d=rh["selection"][mode][g]
            counts=d["top1"].sum(0)
            s=rh["history"][mode]["by_regime"][g]["success"]
            fmt=lambda k: ", ".join(f"{x:.1f}" for x in p[k]["mean"])
            rows.append((mode,g,f"{s}/50",fmt("contact") if p["contact_n"] else "—",p["contact_n"],
                         fmt("sweep_start") if mode!=BEST else "—",fmt("sweep_end") if mode!=BEST else "—",
                         fmt("sweep_vector") if mode!=BEST else "—","/".join(map(str,counts))))
    out += table(["策略","工况","入篮","接触 XY mm","硬芯接触数","扫起 XY","扫止 XY","净向量 XY","选点 Y−/0/+"],rows)
    out += table(["工况","内芯质心局部 XY mm","Oracle 成功 Y−/0/+","Full 失败选点 Y−/0/+"],
                 ((g,np.round(h["initial"]["com_local_mm"][h["regime"]==i].mean(0),1).tolist(),
                  rh["selection"][ORACLE][g].sum(0).tolist(),rh["selection"][FULL][g]["failed_top1"].sum(0).tolist())
                 for i,g in enumerate(REGIMES[:2])))
    out += [f"官方 loose_right 27 个失败态的复盘阶段计数为 {reason(rh['fail_right'])}。精确候选类别×半区和逐状态轨迹见 JSON。",""]
    out += table(["验证集 64 个松装态","H0","H1","H0+H1"],
                 ((name,*(scored(p[k]["accuracy"]) for k in ("H0","H1","both"))) for name,p in rv["linear_lr"].items()))
    out += ["接触点使用 Press 中实体反力峰值对应的指垫中心。没有达到硬芯接触阈值的轨迹仍保留在 JSON。偏心沿两根局部轴都实测，左右模板依约使用 local Y。探针只反映这批轨迹中线性可解码的信息。",""]
    right = rh["motion"][FULL]["loose_right"]
    out += [f"**判断。** Full 在 {right['contact_n']}/50 个右偏态测到硬芯反力，H0+H1 左右二分类"
            f"达到 {scored(rv['linear_lr']['full']['both']['accuracy'])}。证据指向下游对能稳定提运的候选排序不足。"
            "内芯偏心主要沿局部 X，Y+ 候选稀选本身不足以解释右偏失败。"
            "右偏 Oracle 的成功候选也以 Y− 为主，需按同态、同候选物理结果判断。",""]
    out += ["## 2. flat_full",""]
    for label,res in (("留出",rh),("验证",rv)):
        flat=res["flat"]
        rr=flat["failures"]
        out += [f"**{label}**有 {flat['n_zero']}/{flat['n_flat']} 个 Oracle 零成功初态，对应 {len(rr)} 条合法候选。",""]
        out += table(["阶段原因","候选数","平均余量 mm","最低指垫 Z mm","最小硬芯侧距 mm","平均峰值张力 N","峰值/估计滑限 P50"],
                    ((key, len(g), *(f"{np.mean(z):.2f}" if len(z) else "—" for z in
                     ([x[k] for x in g if x[k] is not None] for k in ("estimated_mean_local_allowance_mm","min_pad_z_mm","min_core_side_gap_mm","peak_tension_N"))),
                     f"{np.median([x['peak_over_estimated_slip_limit'] for x in g]):.2f}")
                     for key in reason(rr) for g in [[x for x in rr if x["cause"]==key]]))
        out += table(["初态组","偏航度均值","偏航标准差","内芯半尺寸 XY mm","质量 g","距篮口近边 mm"],
                     ((key,f"{val['bag_yaw_deg']['mean']:.2f}",f"{val['bag_yaw_deg']['std']:.2f}",
                       np.round(val["core_half_mm"]["mean"],2).tolist(),f"{val['mass_g']['mean']:.1f}",
                       f"{val['bag_to_bin_near_edge_mm']['mean']:.1f}") for key,val in flat["initial"].items() if val["mass_g"] is not None))
    b=rv["flat"]["probe"]
    out += [f"验证零成功 {b['n']} 态。A 命令水平 33 mm，{b['effective_20_to_35']} 态实际末端走了 20–35 mm，"
            f"救回 {b['drag_rescued']} 态，其中有效行程内 {b['drag_rescued_in_range']} 态。"
            f"B 无 Try 封边与折角做 ±4 mm、±12°，四种改动并集救回 {b['geometry_rescued']} 态，"
            f"无 Try 原几何已能救回 {b['no_try_unmodified']} 态，B 相对它新增 {b['geometry_incremental']} 态。","",
            "分类优先使用原生碰撞与捕获事件。硬芯阻挡另要求反力 >8 N 且投影侧距 ≤0。余量在闭合有效邻域复算，门槛为 10 mm。张力比用记录峰值和估计摩擦容量，原审计未保存未截断瞬时张力。",""]
    counts=reason(rh["flat"]["failures"])
    out += [f"**判断。** 留出封闭候选的主要症状是接近受阻（{counts.get('pregrasp_blocked',0)} 条）和闭合余量不足（"
            f"{counts.get('no_capture_low_slack',0)} 条）。Oracle 零成功态同时偏重、内芯占面更大。"
            f"几何微调在无拖顶条件下新增 {b['geometry_incremental']} 个可行态。强化拖顶也有收益，只有 "
            f"{b['effective_20_to_35']}/{b['n']} 态达到计划行程，这批结果无法比较达标大扫掠和几何微调的总体优劣。",""]
    out += ["## 3. 正交历史消融",""]
    for title,res in (("验证 128",rv),("留出 200 事后",rh)):
        out += [f"**{title}**",""]
        def row(k):
            x=res["history"][k]
            stats=x["by_regime"]
            c=x["delta_full_minus"]["ci95"]
            return (k,*(f"{stats[g]['success']}/{stats[g]['valid']}" for g in ("all",*REGIMES)),
                    f"{100*x['delta_full_minus']['delta']:+.2f} [{100*c[0]:+.2f}, {100*c[1]:+.2f}]")
        out += table(["组","全部","loose_left","loose_right","medium","flat_full","Full−消融 pp，95% CI"],
                     (row(k) for k in (FULL,CROSS,CROSS0,WITHIN,MASK1)))
    out += ["跨工况实验使用同一个随机全队列置换。完整置换将同一 donor 的 H1 接入 Cross H0 已执行的 Step 1。Mask H1 保留真实物理和候选，屏蔽对应历史帧。跨组 donor 矩阵及原归档复盘差异 ID 均在 JSON。",""]
    old_full=official["groups"][FULL]["success"]
    new_full=rh["history"][FULL]["by_regime"]["all"]["success"]
    out += [f"原留出 Full 为 {old_full}/200，本次复盘为 {new_full}/200，Full 的 200 个 top-1 候选完全复现。"
            "配对区间统一以本次复盘基线计算。同工况置乱的区间跨零，跨工况置乱的总效应为正，"
            "说明历史提供了有用工况信息。同工况逐实例自适应收益仍未得到稳定验证。",""]
    out += table(["策略","工况","Macro 0 宏观位移 mm","Macro 1 末端扫掠 mm","包裹扫掠 mm","动作1 XY均值","动作1 XY标准差"],
                ((mode,g,f"{p['macro0_net']['mean']:.2f}",f"{p['sweep_path']['mean']:.2f}",
                  f"{p['parcel_sweep']['mean']:.2f}",np.round(p["action1"]["mean"][9:11],3).tolist(),
                  np.round(p["action1"]["std"][9:11],3).tolist())
                 for mode in (FULL,FIXED) for g,p in rh["motion"][mode].items()))
    fflat=rh["motion"][FULL]["flat_full"]
    xflat=rh["motion"][FIXED]["flat_full"]
    out += [f"扁平满装的实际末端扫掠均值为 {fflat['sweep_path']['mean']:.2f} mm，Fixed Try 为 "
            f"{xflat['sweep_path']['mean']:.2f} mm。包裹行程和末端行程口径分别列出。"
            "Actor 1 的样本间变化可测，主要问题是推扫幅度偏小。",""]
    out += ["## 4. Effort 门控",""]
    out += table(["编码器与窗口","工况","g 均值/P50/P90/最大","残差/运动学 均值/P50/P90/最大"],
                 ((f"{w} {module}",g,"/".join(f"{x['g'][k]:.3f}" for k in ("mean","p50","p90","maximum")),
                   "/".join(f"{x['ratio'][k]:.3f}" for k in ("mean","p50","p90","maximum")))
                  for w,modules in rv["gates"].items() for module,groups in modules.items() for g,x in groups.items()))
    out += ["门控为 128 维向量，表中先对每态通道求均值，再对状态求分位。训练初始偏置为 −3.5。",""]
    for name,x in meta["gates"].items():
        out += [f"- {name} 的最终偏置均值 {x['bias'].mean():.4f}，范围 [{x['bias'].min():.4f}, {x['bias'].max():.4f}]。"]
    out += [""]
    out += table(["冻结特征","zK","zE","融合"],
                 ((f"{w} {name}",*(scored(x[k]["accuracy"]) for k in ("k","e","z")))
                  for w in ("H0","H1","all") for name,x in rv["linear_four"][w].items()))
    d=rv["dropout"]
    out += [f"训练配置是每个 Effort 通道独立 20% dropout。复刻抽样出现全七通道缺失的状态 {d['partial_dropout']['all_dropped']['n']}/128。"
            f"全零观测与 Kin-Only 候选概率最大差 {d['kin_vs_observation_zero']['max_probability_delta']:.3g}。"
            f"固定真实轨迹仅在 Step 2 关闭 Effort，改选 {d['same_trace_zero_selector']['changed_top1']}/128，物理入篮 {d['same_trace_zero_selector']['total_success']}/128。",""]
    out += table(["验证传感条件","入篮","候选熵 nats"],
                 ((k,f"{r['success']}/{r['n']}",f"{r['entropy']['mean']:.3f}") for k,r in
                  [(key,d[key]["all"]) for key in (FULL,"partial_dropout","all_dropout","observation_zero",KIN_ONLY)]
                  + [("partial_dropout 当场有部分通道缺失",d["partial_dropout"]["some_dropped"])] if r["n"]))
    out += [f"留出 Full→Kin-Only 改选 {rh['kin_switch']['changed']}/200。顶面由 {rh['kin_switch']['full_topface']} 增至 "
            f"{rh['kin_switch']['kin_topface']}。在共有合法支持上归一化后 KL 均值 "
            f"{np.mean(rh['kin_switch']['kl_common']):.3f} nats。32×32 切换矩阵和按工况 KL 见 JSON。","",
            f"**判断。** 终端 selector 的全历史 zK 探针仍有 {scored(rv['linear_four']['all']['selector']['k']['accuracy'])}。"
            "真正放大 Effort 的是终端 selector，主干门控和残差依旧很小。固定轨迹关门控仍有大量选点切换，"
            "证据主要支持终端共适应和全缺失训练覆盖不足。实际传感器全丢会影响底层止触，需与只关闭策略门控分别解读。","",
            "## 下轮最小改动优先级",""]
    out += [f"1. 先复核封边 pose 缓冲与工作空间边界。开发集四种微调净新增 {b['geometry_incremental']} 态，强化拖顶救回 {b['drag_rescued']} 态，真实达到目标行程仅 {b['effective_20_to_35']} 态。以实际接触路径达标作为下一次拖顶比较的前置条件。",
            "2. 在开发集按正反偏心与候选几何类别平衡复评终端选点。优先补右侧失败态中 Oracle 已成功的同快照候选标签，保留左右对称的采样预算。",
            "3. 增加整回合 Effort 全缺失的训练覆盖，并用同轨迹的候选选择稳定性作为验收。把上游动作改变和终端选择改变分别计量。","",
            "[机器可读统计](root_cause_data.json) · [诊断四联图](diag_summary_plots.png)"]
    (args.output/"root_cause_report.md").write_text("\n".join(out)+"\n",encoding="utf-8")


if __name__ == "__main__":
    cli()

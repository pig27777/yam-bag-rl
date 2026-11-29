"""P1 development probe of actual safe Macro 1 translation and preparation."""

from time import perf_counter

import numpy as np
import torch

from scripts.diagnose_v5_root_cause import DiagnosticEnv, REGIMES, oracle
from ..envs.surrogate_control import SWEEP
from ..policy_v5.rollout import collect_prefix
from .candidates import configured_proposals
from .environment import sweep_limits
from .geometry import locked_policy
from .run import write


class RampedDiagnostic(DiagnosticEnv):
    def first(self, action):
        obs = super().first(action)
        self.scale = (sweep_limits(obs.geometry,self.config["macro_one"]) if self.scaled else
                      obs.geometry.new_full((len(obs.geometry),2),.060))
        return obs

    def _phase(self, phase, frames=None, *, action=None):
        if phase == SWEEP and action is not None:
            from .sweep_control import phase as ramp
            action = action.clone()
            action[:,9:11] *= self.scale/.060
            ramp(self, frames, action)
        else:
            super()._phase(phase, frames, action=action)


def run(args, memory):
    cfg = args.config
    dev = cfg["development"]
    worlds = args.worlds or 64
    seed, base = dev["seed"]+9, dev["base"]+8192
    ramped = args.stage in ("sweep-ramp","sweep-scaled")
    kind = RampedDiagnostic if ramped else DiagnosticEnv
    env = kind(worlds, args.device, observed=True)
    env.config = cfg
    env.scaled = args.stage == "sweep-scaled"
    forks = DiagnosticEnv(8*worlds, args.device, traced=False)
    policy = locked_policy(args.output, args.device)
    env.proposals = configured_proposals(env, cfg)
    results, plots = {}, {}
    started = perf_counter()

    def physical(p0, end, candidates, mask):
        from types import SimpleNamespace
        p = SimpleNamespace(active=env.stage1_active, legal=mask, candidates=candidates, snapshot=env.snapshot_try())
        return oracle(forks, p, metrics=False)

    with torch.no_grad():
        pre = collect_prefix(env, policy, seed, base, probe="none")
        row = physical(pre.inputs.start, pre.inputs.end, pre.inputs.candidates, pre.inputs.candidate_mask)
        before = (row["task_success"] > 0).any(1)
        regimes = env.own(env.scene.regime).cpu().numpy()
        plans = (("near_zero", 0., 0.), ("small", .20, 0.), ("medium", .40, 0.),
                 ("large", .68, 0.), ("large_reverse", -.68, 0.), ("large_cross", 0., .68))
        if env.scaled:
            plans += (("small_cross",0.,.28),("small_cross_reverse",0.,-.28))
        for name, x, y in plans:
            obs = env.reset_policy(seed, base)
            action = torch.zeros((worlds, 13), device=args.device)
            begin = env.first(action)
            active = env.stage1_active.cpu().numpy()
            a = env.film.numpy()
            action[:,9], action[:,10], action[:,11] = x, y, -.42
            end, candidates, mask = env.finish_try(action)
            row = physical(obs, end, candidates, mask)
            after = (row["task_success"] > 0).any(1)
            b = env.film.numpy()
            traces = env.try_trace.numpy()
            sweep = traces[:, traces[0,:,6] == SWEEP]
            net = np.linalg.norm(sweep[:,-1,3:5]-sweep[:,0,3:5],axis=-1)
            path = np.linalg.norm(np.diff(sweep[:,:,3:5],axis=1),axis=-1).sum(1)
            parcel = np.linalg.norm(b["center"][:,:2]-a["center"][:,:2],axis=-1)
            reserve = (b["rim"]+b["plastic"]-a["rim"]-a["plastic"]).max(1)
            dt = .04
            duration = (sweep[...,7] > .20).sum(1)*dt
            audit = env.scene.audits.numpy()
            selected = (env.scale*action[:,9:11]).norm(dim=1).cpu().numpy() if env.scaled else (
                np.full(worlds,np.sqrt(x*x+y*y)*.060))
            plots[name] = dict(xy_mm=(sweep[:,:,3:5]*1000.).tolist(), net_mm=(net*1000).tolist(),
                               parcel_mm=(parcel*1000).tolist(), contact_duration_s=duration.tolist(),
                               oracle_before=before.tolist(), oracle_after=after.tolist())
            results[name] = {
                label: dict(states=int(group.sum()), commanded_mm=float(selected[group].mean()*1000.),
                            actual_net_mm=float(net[group].mean()*1000.), actual_path_mm=float(path[group].mean()*1000.),
                            completed_20_to_35=int(((net >= .020)&(net <= .035)&group).sum()),
                            parcel_mm=float(parcel[group].mean()*1000.), contact_s=float(duration[group].mean()),
                            new_local_fold_mm=float(reserve[group].mean()*1000.),
                            protection_rate=float((audit["cutoff"][group]!=0).mean()),
                            step1_valid=float(active[group].mean()), oracle_pre=int((before&group).sum()),
                            oracle_post=int((after&group).sum()))
                for label, group in zip(REGIMES, (regimes==i for i in range(4)), strict=True)}
            print(name, [(label, round(x["actual_net_mm"], 1), x["oracle_post"])
                         for label,x in results[name].items()], flush=True)
    name = "sweep_scaled.json" if env.scaled else "sweep_ramp.json" if ramped else "sweep.json"
    write(args.output / name, dict(base=base, seed=seed, groups=results, curves=plots, regime=regimes.tolist(),
          physics_steps=env.macro_steps+forks.macro_steps, wall_s=perf_counter()-started))

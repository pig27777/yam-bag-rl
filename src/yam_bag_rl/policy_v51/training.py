"""Live V5 RLOO updates with separately executed candidate supervision."""

from dataclasses import dataclass, fields

import torch
from torch.nn import functional as F

from ..policy_v5.models import masked_categorical
from ..policy_v5.ppo import (CLIP, MixedPPO, continuous_logp, current_logp, epoch_decision,
                            masked_bce, returns_no_discount, rloo)
from ..policy_v5.rollout import Batch, BRANCHES, categorical_sample, collect_prefix, fork, label_executions
from .environment import sweep_stats


def pairwise(scores, labels, observed):
    preference = labels[:, :, None] > labels[:, None, :]
    valid = preference & observed[:, :, None] & observed[:, None, :]
    margin = scores[:, :, None]-scores[:, None, :]
    return (F.softplus(-margin)*valid).sum()/valid.sum().clamp_min(1), (
        (margin.gt(0)*valid).sum().float()/valid.sum().clamp_min(1))


def plan_coverage(mask, family, logits, rng, alternate):
    priority = torch.rand(mask.shape, device=mask.device, generator=rng)
    possible = mask.clone()
    picks = []
    for k in range(BRANCHES):
        is_family = family == (k+alternate) % BRANCHES
        local = possible & is_family
        allowed = torch.where(local.any(1,keepdim=True), local, possible)
        # Sample fresh diverse candidates. In one stratum include a current
        # plausible (high-score) distractor to refresh the difficult negatives.
        value = priority if k != 3 else priority + logits.sigmoid()
        index = value.masked_fill(~allowed, -torch.inf).argmax(1, keepdim=True)
        picks.append(index.masked_fill(~allowed.gather(1,index), -1))
        possible.scatter_(1,index,False)
    return torch.cat(picks,1)


@dataclass
class Rollout(Batch):
    dropout_mode: torch.Tensor
    dropout_probability: torch.Tensor

    def take(self, indices):
        return Rollout(self.inputs.take(indices), *(getattr(self, f.name)[indices] for f in fields(self)[1:]))


class RecurrentPPO(MixedPPO):
    def __init__(self, policy, critic, seed, rank_weight, stage, *,
                 policy_ranking=False, safety_cost_only=False):
        super().__init__(policy, critic, seed)
        self.rank_weight = rank_weight
        self.policy_ranking = policy_ranking
        self.safety_cost_only = safety_cost_only
        if stage in ("selector","fixed-absolute","fixed-scaled"):
            self.opt.param_groups[2]["lr"] = 1.e-4
        if stage == "effort":
            self.opt.param_groups[1]["lr"] = 5.e-5
            self.opt.param_groups[2]["lr"] = 1.5e-4
        elif stage == "macro":
            self.opt.param_groups[2]["lr"] = 1.e-4

    @torch.no_grad()
    def collect(self, env, branches, seed, base, *, probe="policy", alternate=0, selector_only=False):
        p = collect_prefix(env, self.policy, seed, base, generator=self.rng, probe=probe, training=True)
        x = p.inputs
        mask = x.candidate_mask
        picks = categorical_sample(p.heads.logits, mask, BRANCHES, self.rng)
        snap = env.snapshot_try()
        result = fork(p, branches, snap, picks)
        eligible = result["physics_validity"].bool().all(-1)
        unsafe = (result["rigid_collision"] > 0) | ((result["probe_cutoff"] == 2) & ~result["abstained"])
        terminal_cost = 0. if self.safety_cost_only else .006
        if self.safety_cost_only:
            unsafe |= ~result["physics_validity"].bool()
        terminal = result["task_success"]-.15*unsafe-terminal_cost
        expected = terminal.mean(1)
        has_action = mask.any(-1)
        valid = torch.stack((eligible, eligible&p.active, eligible&has_action),1)
        probe_cost = 0. if self.safety_cost_only else .014
        step1_unload = p.active & (p.private[:, 2, 46] > 0) & (p.private[:, 2, 47] == 0)
        sweep_cost = -.04 * step1_unload if self.safety_cost_only else torch.zeros_like(expected)
        reward = torch.stack((-probe_cost-.04*p.step0_unload, sweep_cost, expected),1)
        value = self.critic(p.heads.hidden,p.heads.context,p.private)
        returns = returns_no_discount(reward,valid)
        returns[:,:2] += (expected*(eligible&~has_action))[:,None]*valid[:,:2]
        if selector_only or probe != "policy":
            valid[:,:2] = False
        advantage = (returns-value)*valid
        old_cont = continuous_logp(p.heads.mean,p.heads.logstd,p.raw,self.policy.action_mask)
        old_cat = masked_categorical(p.heads.logits,mask)[0].gather(1,picks.clamp_min(0))
        ordered = ("top", "edge", "corner", "cross")
        family = torch.tensor([ordered.index(name) for name in env.proposals.family], device=mask.device)
        coverage_picks = plan_coverage(mask,family,p.heads.logits,self.coverage_rng,alternate)
        coverage = fork(p, branches, snap, coverage_picks)
        labels, observed = label_executions(coverage_picks,coverage,mask.shape[1])
        mode = torch.full_like(eligible, -1, dtype=torch.long)
        probability = eligible.new_ones(len(eligible),dtype=torch.float32)
        if env._sensor_mask is not None:
            mode, probability = env._sensor_mask[:2]
        data = Rollout(x,p.private,p.raw,picks,valid,p.heads.mean,p.heads.logstd,p.heads.logits,old_cont,old_cat,
                       returns,advantage,rloo(terminal)*valid[:,2,None],labels,observed,mode,probability)
        path, net = sweep_stats(p.inputs)
        parcel,fold = env.physical_preparation()
        action = p.raw.tanh()*self.policy.action_mask
        if probe == "fixed" and not hasattr(env, "fixed_action"):
            action.zero_()
            action[:,1,9] = .68
            action[:,1,11] = -.42
        command = getattr(env,"commanded_xy",x.start.geometry.new_zeros((len(eligible),2)))
        continuous = (env.own(env.domain_rows)[:,0].sum() if env.domain != "legacy" else
                      torch.zeros((),device=mask.device))
        stats = dict(
            continuous_prefixes=continuous, valid=eligible.float().mean(), step0_unload=p.step0_unload.float().mean(),
            step1_valid=p.active.float().mean(), step1_effective=(p.active & (parcel > .00077)).float().mean(),
            step1_unload=step1_unload.float().mean(),
            success=result["task_success"].mean(),
            command_mm=1000.*command.norm(dim=1).mean(), actual_path_mm=1000.*path.mean(),
            actual_net_mm=1000.*net.mean(), parcel_displacement_mm=1000.*parcel.mean(),
            retained_fold_change_mm=1000.*fold.mean(),
            normalized_sweep=(net/(2.*x.h0.geometry[:,9]).clamp_min(.04)).mean(),
            action_mean=action.mean(0),action_std=action.std(0,unbiased=False),
            saturation=((action.abs()>.95)&self.policy.action_mask).float().mean((0,2)),
            candidates=mask.sum(1).float().mean(), coverage_executed=(coverage_picks>=0).sum(),
            coverage_positive=labels.sum(), labeled_pairs=(observed & (labels==1)).any(1).logical_and(
                (observed & (labels==0)).any(1)).sum(),
            valid_terminations=result["physics_validity"].sum(),
            mask_histogram=torch.stack([(mode==i).sum() for i in range(4)]))
        return data,result,stats

    def loss(self, d):
        heads = self.policy(d.inputs)
        mask = self.policy.action_mask
        lp0, lp2, catlog, probs = current_logp(heads,d,mask)
        ratio0 = (lp0-d.old_p0p1).exp()
        ratio2 = (lp2-d.old_p2).exp()
        v0,v2 = d.step_valid[:,:2],d.step_valid[:,2]
        u0,u2 = d.advantages[:,:2],d.terminal_advantage
        s0 = torch.minimum(ratio0*u0,ratio0.clamp(1-CLIP[0],1+CLIP[0])*u0)*v0
        s2 = torch.minimum(ratio2*u2,ratio2.clamp(1-CLIP[2],1+CLIP[2])*u2)*v2[:,None]
        actor_loss = -(s0.sum()+s2.mean(1).sum())/len(d)
        u = heads.mean+heads.logstd.exp()*torch.randn(heads.mean.shape,device=ratio0.device,generator=self.rng)
        continuous_entropy = -continuous_logp(heads.mean,heads.logstd,u,mask)/mask.sum(-1)
        n = d.inputs.candidate_mask.sum(-1)
        categorical_entropy = -(catlog*probs).sum(-1)/n.float().clamp_min(2.).log()
        entropy_loss = -(.002*(continuous_entropy*v0).sum()+.01*(categorical_entropy*v2).sum())/len(d)
        value = self.critic(heads.hidden,heads.context,d.private)
        value_loss = ((value-d.returns).square()*d.step_valid).sum()/len(d)
        bce = masked_bce(heads.success,d.labels,d.label_mask)
        rank_logits = heads.logits if self.policy_ranking else heads.success
        rank, pair_accuracy = pairwise(rank_logits,d.labels,d.label_mask)
        clip = torch.cat((((ratio0-1.).abs()>CLIP[0]).float()*v0,
                          (((ratio2-1.).abs()>CLIP[2]).float()*v2[:,None]).mean(1,keepdim=True)),1).sum(0)
        total = actor_loss+.5*value_loss+entropy_loss+.075*bce+self.rank_weight*rank
        telemetry = torch.stack((actor_loss,value_loss,entropy_loss,bce,rank,pair_accuracy)).detach()
        return total, telemetry, clip.detach()

    def update(self,data,minibatch=512,epochs=3):
        old_kl,identity = self.check(data,minibatch)
        if identity > 3.e-4 or max(old_kl) > 1.e-5:
            raise RuntimeError(f"Frozen PPO ratio mismatch: {identity}, KL {old_kl}")
        logs = []
        device = data.raw.device
        effort_parameters = {
            name: [p for path,p in self.policy.named_parameters()
                   if path.startswith(f"{name}.") and ".kin." not in path and p.requires_grad]
            for name in ("history","selector_history")}
        total_updates = 0
        accepted_updates = 0
        for epoch in range(epochs):
            prior = self.snapshot_epoch()
            sums = torch.zeros(6,device=device)
            clips = torch.zeros(3,device=device)
            grad = torch.zeros(3,device=device)
            steps = 0
            for indices in torch.randperm(len(data),device=device,generator=self.rng).split(minibatch):
                d = data.take(indices)
                loss, stats, clip = self.loss(d)
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                for i, values in enumerate(effort_parameters.values(),1):
                    terms = [p.grad.detach().square().sum() for p in values if p.grad is not None]
                    if terms:
                        grad[i] += torch.stack(terms).sum().sqrt()
                grad[0] += torch.nn.utils.clip_grad_norm_((*self.policy.parameters(),*self.critic.parameters()), .5)
                self.opt.step()
                sums += stats*len(d)
                clips += clip
                steps += 1
            total_updates += steps
            kl,_ = self.check(data,minibatch)
            decision = epoch_decision(kl)
            values = (sums/len(data)).tolist()
            if not all(torch.isfinite(sums).tolist()) or not all(torch.isfinite(grad).tolist()):
                self.restore_epoch(prior)
                raise RuntimeError("Non-finite loss or gradients")
            logs.append(dict(epoch=epoch+1,kl=kl,disposition=decision,updates=steps,
                             losses=dict(zip(("actor","value","entropy","bce","rank","pair_accuracy"),values)),
                             gradient_norm_mean=(grad/steps).tolist(),
                             clip_fraction=(clips/data.step_valid.sum(0).clamp_min(1)).tolist()))
            if decision == "rollback":
                self.restore_epoch(prior)
                # No weight update survives the failed epoch. A smaller step
                # can use the identical frozen rollout and ratio denominator.
                multiplier = .55
                for group in self.opt.param_groups[:3]:
                    group["lr"] *= multiplier
                logs[-1]["retry_learning_rates"] = [group["lr"] for group in self.opt.param_groups]
                continue
            accepted_updates += steps
            if decision == "stop":
                break
        return dict(frozen_logp_error=identity, frozen_kl=old_kl, epochs=logs, updates=total_updates,accepted_updates=accepted_updates,
                    valid_steps=data.step_valid.sum(0).tolist(),
                    advantage_mean=data.advantages.mean(0).tolist(),
                    advantage_std=data.advantages.std(0,unbiased=False).tolist())

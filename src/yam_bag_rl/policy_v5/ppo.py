"""Per-step mixed PPO, exact KL checks and independent terminal supervision."""

from copy import deepcopy
import math

import torch
from torch.nn import functional as F

from .models import masked_categorical
from .rollout import Batch, BRANCHES, categorical_sample, collect_prefix, fork, label_executions, uniform_valid

CLIP = (.15,.15,.20)
TARGET = (.010,.010,.015)
HARD_STOP = (.025,.025,.035)


def continuous_logp(mean, logstd, raw, mask):
    norm = -.5*((raw-mean)*(-logstd).exp()).square() - logstd - .5*math.log(2.*math.pi)
    log_det = 2.*(math.log(2.) - raw - F.softplus(-2.*raw))
    return (norm-log_det).masked_fill(~mask,0.).sum(-1)


def continuous_kl(old_mean, old_std, mean, std, mask):
    k = std-old_std+.5*(((2*(old_std-std)).exp()-1.)+((mean-old_mean)*(-std).exp()).square())
    return k.masked_fill(~mask,0.).sum(-1)


def returns_no_discount(reward, valid):
    base = reward.masked_fill(~valid,0.)
    return base.flip((1,)).cumsum(1).flip((1,)).masked_fill(~valid,0.)


def rloo(reward):
    n = reward.shape[-1]
    if n < 2:
        raise ValueError("RLOO needs at least two independently sampled branches")
    return reward - (reward.sum(1,keepdim=True)-reward)/(n-1)


def masked_bce(logits, labels, mask):
    return (F.binary_cross_entropy_with_logits(logits,labels,reduction="none")*mask).sum()/mask.sum().clamp_min(1)


def conditional_kl(heads, data, mask):
    cont = continuous_kl(data.old_mean,data.old_std,heads.mean,heads.logstd,mask)
    lold,pold,_ = masked_categorical(data.old_logits,data.inputs.candidate_mask)
    lnew,_,_ = masked_categorical(heads.logits,data.inputs.candidate_mask)
    cat = (pold*(lold-lnew)).sum(1)
    value = torch.cat((cont,cat[:,None]),1)
    return (value*data.step_valid).sum(0).clamp_min(0.)/data.step_valid.sum(0).clamp_min(1)


def current_logp(heads, data, mask):
    cont = continuous_logp(heads.mean,heads.logstd,data.raw,mask)
    logp,probs,_ = masked_categorical(heads.logits,data.inputs.candidate_mask)
    return cont,logp.gather(1,data.actions.clamp_min(0)),logp,probs


def epoch_decision(values):
    if any(not math.isfinite(k) or k > cap for k,cap in zip(values,HARD_STOP,strict=True)):
        return "rollback"
    if any(k > cap for k,cap in zip(values,TARGET,strict=True)):
        return "stop"
    return "continue"


class MixedPPO:
    def __init__(self, policy, critic, seed):
        self.policy,self.critic = policy,critic
        heads0 = [*policy.actor0.parameters(),*policy.actor1.parameters(),policy.logstd0,policy.logstd1]
        head2 = [*policy.candidates.parameters(),*policy.shared_candidate.parameters(),
                 *policy.policy_head.parameters(),*policy.success_head.parameters()]
        if policy.selector_context:
            head2.extend(policy.selector_pose.parameters())
        heads = set(heads0+head2)
        self.opt = torch.optim.Adam((
            dict(params=[p for p in policy.parameters() if p not in heads],lr=5.e-5),
            dict(params=heads0,lr=1.e-4),
            dict(params=head2,lr=3.e-4),
            dict(params=critic.parameters(),lr=3.e-4)))
        self.rng = torch.Generator(device=next(policy.parameters()).device).manual_seed(seed)
        self.coverage_rng = torch.Generator(device=next(policy.parameters()).device).manual_seed(seed+91337)

    @torch.no_grad()
    def collect(self, env, branches, seed, base):
        p = collect_prefix(env,self.policy,seed,base,generator=self.rng,training=True)
        x = p.inputs
        picks = categorical_sample(p.heads.logits,x.candidate_mask,BRANCHES,self.rng)
        snapshot = env.snapshot_try()
        result = fork(p,branches,snapshot,picks)
        terminal_valid = result["physics_validity"].bool()
        prefix_valid = terminal_valid.all(-1)
        unsafe = (result["rigid_collision"]>0) | ((result["probe_cutoff"]==2) & ~result["abstained"])
        terminal = result["task_success"]-.15*unsafe-.006
        mean_return = terminal.mean(1)
        stage2_has_action = x.candidate_mask.any(-1)
        valid = torch.stack((prefix_valid,prefix_valid&p.active,prefix_valid&stage2_has_action),1)
        # Include the fixed grasp interval cost for an empty-candidate world
        # too, without giving it a categorical term or removing Step 0.
        reward = torch.stack((-.014-.04*p.step0_unload, torch.zeros_like(mean_return), mean_return),1)
        value = self.critic(p.heads.hidden,p.heads.context,p.private)
        returns = returns_no_discount(reward,valid)
        returns[:,:2] += (mean_return*(prefix_valid&~stage2_has_action))[:,None]*valid[:,:2]
        advantage = (returns-value)*valid
        old_cont = continuous_logp(p.heads.mean,p.heads.logstd,p.raw,self.policy.action_mask)
        old_cat = masked_categorical(p.heads.logits,x.candidate_mask)[0].gather(1,picks.clamp_min(0))
        coverage_picks = uniform_valid(x.candidate_mask,self.coverage_rng)
        coverage = fork(p,branches,snapshot,coverage_picks)
        labels,label_mask = label_executions(coverage_picks,coverage,x.candidates.shape[1])
        batch = Batch(x,p.private,p.raw,picks,valid,p.heads.mean,p.heads.logstd,p.heads.logits,old_cont,old_cat,
                      returns,advantage,rloo(terminal)*valid[:,2,None],labels,label_mask)
        return batch,result,p

    def snapshot_epoch(self):
        return deepcopy((self.policy.state_dict(),self.critic.state_dict(),self.opt.state_dict()))

    def restore_epoch(self, snapshot):
        p,c,o = snapshot
        self.policy.load_state_dict(p)
        self.critic.load_state_dict(c)
        self.opt.load_state_dict(o)

    def loss(self, data):
        heads = self.policy(data.inputs)
        action_mask = self.policy.action_mask
        pg0,pg2,catlog,probs = current_logp(heads,data,action_mask)
        ratio0 = (pg0-data.old_p0p1).exp()
        ratio2 = (pg2-data.old_p2).exp()
        v0,v2 = data.step_valid[:,:2],data.step_valid[:,2]
        u0,u2 = data.advantages[:,:2],data.terminal_advantage
        surrogate0 = torch.minimum(ratio0*u0,ratio0.clamp(1-CLIP[0],1+CLIP[0])*u0)*v0
        surrogate2 = torch.minimum(ratio2*u2,ratio2.clamp(1-CLIP[2],1+CLIP[2])*u2)*v2[:,None]
        policy_loss = -(surrogate0.sum()+surrogate2.mean(1).sum())/len(data)
        u = heads.mean + heads.logstd.exp()*torch.randn(heads.mean.shape,device=ratio0.device,generator=self.rng)
        e0 = -continuous_logp(heads.mean,heads.logstd,u,action_mask)/action_mask.sum(-1)
        n = data.inputs.candidate_mask.sum(-1)
        e2 = -(catlog*probs).sum(-1)/n.float().clamp_min(2.).log()
        entropy_loss = -(.002*(e0*v0).sum()+.01*(e2*v2).sum())/len(data)
        value = self.critic(heads.hidden,heads.context,data.private)
        value_loss = ((value-data.returns).square()*data.step_valid).sum()/len(data)
        success_loss = masked_bce(heads.success,data.labels,data.label_mask)
        clip = torch.cat((((ratio0-1.).abs()>CLIP[0]).float()*v0,
                          (((ratio2-1.).abs()>CLIP[2]).float()*v2[:,None]).mean(1,keepdim=True)),1).sum(0)
        return policy_loss+.5*value_loss+entropy_loss+.075*success_loss, (
            policy_loss.detach(),value_loss.detach(),entropy_loss.detach(),success_loss.detach(),clip.detach())

    @torch.no_grad()
    def check(self,data,minibatch):
        kl = torch.zeros(3,device=data.raw.device)
        ratio_error = torch.zeros((),device=data.raw.device)
        for ids in torch.arange(len(data),device=data.raw.device).split(minibatch):
            d = data.take(ids)
            old = self.policy(d.inputs)
            kl += conditional_kl(old,d,self.policy.action_mask)*d.step_valid.sum(0)
            pc,pd,_,_ = current_logp(old,d,self.policy.action_mask)
            ratio_error = torch.maximum(ratio_error,torch.maximum(
                ((pc-d.old_p0p1)*d.step_valid[:,:2]).abs().amax(),
                ((pd-d.old_p2)*d.step_valid[:,2,None]).abs().amax()))
        return (kl/data.step_valid.sum(0).clamp_min(1)).tolist(),float(ratio_error)

    def update(self,data,minibatch=512,epochs=3):
        old_kl,identity = self.check(data,minibatch)
        if identity > 3.e-4 or max(old_kl) > 1.e-5:
            raise RuntimeError(f"Frozen PPO ratio mismatch: {identity}, KL {old_kl}")
        logs = []
        for epoch in range(epochs):
            prior = self.snapshot_epoch()
            totals = torch.zeros(4,device=data.raw.device)
            clips = torch.zeros(3,device=data.raw.device)
            steps = 0
            for ids in torch.randperm(len(data),device=data.raw.device,generator=self.rng).split(minibatch):
                d = data.take(ids)
                loss,stats = self.loss(d)
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_((*self.policy.parameters(),*self.critic.parameters()),.5)
                self.opt.step()
                totals += torch.stack(stats[:4])*len(d)
                clips += stats[4]
                steps += 1
            kl,_ = self.check(data,minibatch)
            decision = epoch_decision(kl)
            logs.append(dict(epoch=epoch+1,kl=kl,disposition=decision,steps=steps,
                             losses=(totals/len(data)).tolist(),
                             clip_fraction=(clips/data.step_valid.sum(0).clamp_min(1)).tolist()))
            if decision == "rollback":
                self.restore_epoch(prior)
            if decision != "continue":
                break
        return dict(frozen_error=identity,epochs=logs)

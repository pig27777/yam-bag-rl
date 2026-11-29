"""Owned GPU prefix observations and terminal snapshots for coverage and PPO."""

from dataclasses import dataclass, fields, replace

import torch

from .models import Heads, Inputs, masked_categorical

BRANCHES = 4


def uniform_valid(mask, generator):
    priority = torch.rand(mask.shape,device=mask.device,generator=generator).masked_fill(~mask,-1.)
    choices = priority.topk(BRANCHES,dim=-1).indices
    return choices.masked_fill(~mask.gather(1,choices),-1)


@dataclass
class Prefix:
    inputs: Inputs
    private: torch.Tensor
    heads: Heads
    raw: torch.Tensor
    active: torch.Tensor
    step0_unload: torch.Tensor


@torch.no_grad()
def collect_prefix(env, policy, seed, base, *, generator=None, probe="policy", kin_only=False,
                   training=False, matched_history=False):
    start = env.reset_policy(seed,base,training=training,no_try=probe=="none")
    private0 = env.privilege()
    m0,s0,h0 = policy.step0(start,kin_only)
    stochastic = generator is not None
    fixed_action = getattr(env, "fixed_action", None) if probe == "fixed" else None
    u0 = m0 + s0.exp()*torch.randn(m0.shape,device=m0.device,generator=generator) if stochastic else m0
    action0 = u0.tanh()*policy.action_mask[0]
    if probe in ("none","fixed"):
        action0.zero_()
    if fixed_action is not None:
        action0 = fixed_action(0, action0)
        u0 = action0.clamp(-.999, .999).atanh()
    if probe == "random":
        action0 = .26*(2.*torch.rand(m0.shape,device=m0.device,generator=generator)-1.)*policy.action_mask[0]
    midway = env.first(action0)
    private1 = env.privilege()
    if matched_history:
        permutation = history_donors(start.geometry,env.own(env.scene.regime),env.stage1_active)
        midway = permute_history(midway,permutation)
    m1,s1,h1 = policy.step1(midway,h0,kin_only)
    u1 = m1 + s1.exp()*torch.randn(m1.shape,device=m1.device,generator=generator) if stochastic else m1
    action1 = u1.tanh()*policy.action_mask[1]
    if probe in ("none","fixed"):
        action1.zero_()
        if probe == "fixed":
            action1[:,9],action1[:,11] = .68,-.42
    if fixed_action is not None:
        action1 = fixed_action(1, action1)
        u1 = action1.clamp(-.999, .999).atanh()
    if probe == "random":
        action1 = .88*(2.*torch.rand(m1.shape,device=m1.device,generator=generator)-1.)*policy.action_mask[1]
    active = env.stage1_active.clone()
    last,candidates,mask = env.finish_try(action1)
    if matched_history:
        length = midway.history.shape[1]
        last = replace(last,history=torch.cat((midway.history,last.history[:,length:]),1),
                       valid=torch.cat((midway.valid,last.valid[:,length:]),1),
                       phase=torch.cat((midway.phase,last.phase[:,length:]),1),
                       timestamps=torch.cat((midway.timestamps,last.timestamps[:,length:]),1))
    private2 = env.privilege()
    logits,success,h2,pool = policy.step2(last,h1,candidates,mask,kin_only)
    return Prefix(Inputs(start,midway,last,candidates,mask),
                  torch.stack((private0,private1,private2),1),
                  Heads(torch.stack((m0,m1),1),torch.stack((s0,s1),1),torch.stack((h0,h1,h2),1),
                        pool,logits,success),
                  torch.stack((u0,u1),1),active,(private1[:,46] > 0) & (private1[:,47] == 0))


@torch.no_grad()
def fork(prefix, branch_env, snapshot, picks):
    """Terminal clones use shape [branch, prefix] in Warp and [prefix, branch] in the buffer."""
    b,n = picks.shape
    if b != len(prefix.active):
        raise ValueError("Prefix and choices do not align")
    branch_env.branch_from(snapshot,n)
    batch = branch_env.execute(picks.T.reshape(-1))
    return {k: v.reshape(n,b).T.contiguous() for k,v in batch.items()}


@torch.no_grad()
def categorical_sample(logits, mask, count, generator):
    _,mass,present = masked_categorical(logits,mask)
    weights = mass + (~present[:,None] & (torch.arange(mask.shape[1],device=mask.device)==0))
    return torch.multinomial(weights,count,replacement=True,generator=generator).masked_fill(~present[:,None],-1)


def label_executions(choices, outcome, count):
    on = (choices>=0) & outcome["physics_validity"].bool()
    index = choices.clamp_min(0)
    n = torch.zeros((len(index),count),device=index.device)
    n.scatter_add_(1,index,on.float())
    y = torch.zeros_like(n)
    y.scatter_add_(1,index,outcome["task_success"]*on)
    return y/n.clamp_min(1), n>0


def history_donors(geometry, regime, active):
    """Pair histories within regime and Step 1 availability for evaluation."""
    group = regime * 2 + active.long()
    # Sort by public bag X before rotating within each stratum. This keeps
    # donor positions close while preventing any self-pair in larger groups.
    order = geometry[:,0].argsort(stable=True)
    order = order[group[order].argsort(stable=True)]
    strata = group[order]
    position = torch.arange(len(order),device=order.device)
    boundary = torch.cat((torch.ones_like(strata[:1],dtype=torch.bool),strata[1:]!=strata[:-1]))
    start = torch.where(boundary,position,0).cummax(0).values
    following = (position+1).clamp_max(len(order)-1)
    donor = torch.where((following>position)&(strata[following]==strata),following,start)
    return torch.empty_like(order).scatter_(0,order,order[donor])


def permute_history(b, permutation):
    return replace(b,history=b.history[permutation],valid=b.valid[permutation],phase=b.phase[permutation],
                   timestamps=b.timestamps[permutation],effort_valid=b.effort_valid[permutation])


def shuffle_h0(inputs, regime, active):
    permutation = history_donors(inputs.start.geometry,regime,active)
    return Inputs(inputs.start,permute_history(inputs.h0,permutation),permute_history(inputs.end,permutation),
                  inputs.candidates,inputs.candidate_mask)


@dataclass
class Batch:
    inputs: Inputs
    private: torch.Tensor
    raw: torch.Tensor
    actions: torch.Tensor
    step_valid: torch.Tensor
    old_mean: torch.Tensor
    old_std: torch.Tensor
    old_logits: torch.Tensor
    old_p0p1: torch.Tensor
    old_p2: torch.Tensor
    returns: torch.Tensor
    advantages: torch.Tensor
    terminal_advantage: torch.Tensor
    labels: torch.Tensor
    label_mask: torch.Tensor

    def __len__(self):
        return len(self.raw)

    def take(self, i):
        return Batch(self.inputs.take(i), *(getattr(self,f.name)[i] for f in fields(self)[1:]))

    @classmethod
    def join(cls, rows):
        return cls(Inputs.join([x.inputs for x in rows]),
                   *(torch.cat([getattr(x,f.name) for x in rows]) for f in fields(cls)[1:]))

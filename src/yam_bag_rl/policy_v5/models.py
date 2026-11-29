"""Causal public policy and a strictly separate asymmetric critic."""

from dataclasses import dataclass, fields, replace
import math

import torch
from torch import nn
from torch.nn import functional as F

from ..envs.surrogate_v5 import FIRST_FRAMES, PHASE_MASK, PRIVATE_WIDTH, Boundary
from ..policy_v4.models import VisualEncoder
from ..policy_v4_iter.history import interaction

KIN = tuple(range(24)) + (36,37,39) + tuple(range(40,62))
EFF = tuple(range(24,36)) + (38,)
EFF_MASK = (0,1,2,3,4,5,0,1,2,3,4,5,6)
NORMAL_ACTIONS = (2, 8)


@dataclass
class Inputs:
    start: Boundary
    h0: Boundary
    end: Boundary
    candidates: torch.Tensor
    candidate_mask: torch.Tensor

    def take(self, indices):
        def take_boundary(x):
            return Boundary(*(None if (v := getattr(x,f.name)) is None else v[indices]
                              for f in fields(Boundary)))
        return Inputs(take_boundary(self.start),take_boundary(self.h0),take_boundary(self.end),
                      self.candidates[indices],self.candidate_mask[indices])

    @classmethod
    def join(cls, data):
        obs = []
        for which in ("start","h0","end"):
            items = [getattr(a,which) for a in data]
            obs.append(Boundary(*(None if getattr(items[0],f.name) is None else
                                  torch.cat([getattr(a,f.name) for a in items]) for f in fields(Boundary))))
        return cls(*obs,torch.cat([x.candidates for x in data]),torch.cat([x.candidate_mask for x in data]))


class CausalTCN(nn.Module):
    def __init__(self, inputs, width):
        super().__init__()
        self.start = nn.Conv1d(inputs, width, 1)
        self.layers = nn.ModuleList(nn.Conv1d(width,width,3,dilation=d) for d in (1,2,4,8))
        self.project = nn.Sequential(nn.Linear(2*width,width),nn.LayerNorm(width))

    def forward(self, history, valid):
        mask = valid[:,None]
        x = self.start(history.transpose(1,2)).masked_fill(~mask,0.)
        for layer in self.layers:
            z = layer(F.pad(x,(2*layer.dilation[0],0)))
            x = (x + F.silu(z)).masked_fill(~mask,0.)
        mean = x.sum(-1) / mask.sum(-1).clamp_min(1)
        peak = x.masked_fill(~mask,-torch.inf).amax(-1)
        has = mask.any(-1)
        return self.project(torch.cat((mean,torch.where(has,peak,0.)), -1)) * has


class History(nn.Module):
    def __init__(self):
        super().__init__()
        self.kin = CausalTCN(len(KIN)+2,128)
        self.effort = CausalTCN(len(EFF)+7+2,64)
        self.effort_proj = nn.Linear(64,128,bias=False)
        nn.init.normal_(self.effort_proj.weight,std=1.e-4)
        self.gate = nn.Linear(192,128)
        nn.init.constant_(self.gate.bias,-3.5)
        self.register_buffer("mu",torch.zeros(62))
        self.register_buffer("sigma",torch.ones(62))
        self.register_buffer("kin_idx",torch.tensor(KIN))
        self.register_buffer("eff_idx",torch.tensor(EFF))
        self.register_buffer("eff_map",torch.tensor(EFF_MASK))
        # Joint positions/commands and FK position/axes retain fixed engineering units.
        unit_fields = list(range(6))+list(range(12,18))+[36]+list(range(40,49))+list(range(55,62))
        self.register_buffer("physical",torch.tensor(unit_fields))
        self.register_buffer("units",torch.tensor([math.pi]*12 + [.09]+[.36]*3+[1.]*6+[math.pi]*6+[.09]))

    @torch.no_grad()
    def fit(self, states):
        x = states.history[states.valid]
        self.mu.copy_(x.mean(0))
        self.sigma.copy_(x.std(0,unbiased=False).clamp_min(.003))
        for i,col in enumerate(EFF):
            ok = states.valid & states.effort_valid[:,EFF_MASK[i],None]
            v = states.history[...,col][ok]
            if len(v):
                self.mu[col] = v.mean()
                self.sigma[col] = v.std(unbiased=False).clamp_min(.003)
        self.mu[self.physical] = 0.
        self.sigma[self.physical] = self.units

    def forward(self, obs, kin_only=False):
        raw = ((obs.history.nan_to_num()-self.mu)/self.sigma).clamp(-10.,10.)
        timing = torch.stack((obs.timestamps/3.1, obs.phase/4.),-1)
        k = self.kin(torch.cat((raw[...,self.kin_idx],timing),-1),obs.valid)
        if kin_only:
            return k
        live = obs.effort_valid[:, self.eff_map]
        e = raw[...,self.eff_idx] * live[:,None]
        flags = obs.effort_valid[:,None].expand(-1,e.shape[1],-1)
        e = self.effort(torch.cat((e,flags,timing),-1),obs.valid)
        gate = self.gate(torch.cat((k,e),-1)).sigmoid()
        return k + obs.effort_valid.any(-1,keepdim=True)*gate*self.effort_proj(e)


def contact_summary(observation, kin_only=False):
    """32D causal summary of public pressure/search responses through H0."""
    mask = observation.effort_valid
    if kin_only:
        mask = torch.zeros_like(mask)
    sanitized = observation.history.clone()
    sanitized[...,24:30] *= mask[:,None,:6]
    sanitized[...,30:36] *= mask[:,None,:6]
    sanitized[...,38] *= mask[:,6:7]
    history = sanitized[:,:FIRST_FRAMES]
    press = observation.valid[:,:FIRST_FRAMES] & (observation.phase[:,:FIRST_FRAMES] == 2)
    clock = observation.timestamps[:,:FIRST_FRAMES]
    residual = history[...,30:36].abs().amax(-1)*press
    tracking = history[...,18:24].abs().amax(-1)*press
    z = history[...,42]
    active = press.any(-1)
    ii = torch.arange(history.shape[1],device=history.device)
    start = torch.where(press,ii,history.shape[1]-1).amin(-1,keepdim=True)
    end = torch.where(press,ii,0).amax(-1,keepdim=True)
    impact = (residual > .40) & (tracking > .025) & press
    detected = impact.any(-1,keepdim=True)
    first = torch.where(impact,ii,history.shape[1]-1).amin(-1,keepdim=True)
    peak, peak_idx = residual.max(-1,keepdim=True)
    # Time until residual falls below half peak following the maximum.
    recovered = press & (ii[None] > peak_idx) & (residual <= .5*peak)
    ready = torch.where(recovered,ii,end).amin(-1,keepdim=True)
    contact = Boundary(observation.geometry,sanitized,observation.valid,observation.phase,
                       observation.timestamps,observation.current,mask,observation.pixels)
    sign = interaction(contact)
    extra = torch.cat((detected.float(), z.gather(1,first)*detected/.10,
          (z.gather(1,start)-z.gather(1,end))/.035, tracking.amax(1,keepdim=True)/.18,
          peak/2., (residual*.04).sum(1,keepdim=True),
          (clock.gather(1,ready)-clock.gather(1,peak_idx)).clamp_min(0.)/.52,
          (clock.gather(1,end)-clock.gather(1,start))/.52,
          (history[...,36]*press).sum(1,keepdim=True)/press.sum(1,keepdim=True).clamp_min(1)/.08,
          (history[...,38].abs()*press).amax(1,keepdim=True)), -1)
    return torch.cat((sign,extra),-1).nan_to_num().clamp(-7.,7.)*active[:,None]


def masked_categorical(logits, valid):
    """Expose zero mass for empty rows, with a finite internal fallback for sampling."""
    present = valid.any(-1)
    safe = valid | (~present[:,None] & (torch.arange(valid.shape[1],device=valid.device)==0))
    logp = F.log_softmax(logits.masked_fill(~safe,-torch.inf),dim=-1)
    return logp.masked_fill(~safe,0.), logp.exp().masked_fill(~valid,0.), present


@dataclass
class Heads:
    mean: torch.Tensor
    logstd: torch.Tensor
    hidden: torch.Tensor
    context: torch.Tensor
    logits: torch.Tensor
    success: torch.Tensor


class Policy(nn.Module):
    def __init__(self, rgb=False, *, selector_context=False):
        super().__init__()
        self.history = History()
        self.rgb = rgb
        self.camera = VisualEncoder() if rgb else None
        self.camera_fusion = nn.Sequential(nn.Linear(128,48),nn.LayerNorm(48),nn.SiLU()) if rgb else None
        self.geom = nn.Sequential(nn.Linear(12,48),nn.LayerNorm(48),nn.SiLU())
        self.initial = nn.Linear(48+128+(48 if rgb else 0),128)
        self.gru = nn.GRUCell(48+128+(48 if rgb else 0),128)
        self.actor0 = nn.Sequential(nn.Linear(128,128),nn.SiLU(),nn.Linear(128,13))
        self.actor1 = nn.Sequential(nn.Linear(128+128+32,128),nn.LayerNorm(128),nn.SiLU(),nn.Linear(128,13))
        sigma = torch.full((13,), .15)
        sigma[list(NORMAL_ACTIONS)] = .07
        self.logstd0 = nn.Parameter(sigma.log())
        self.logstd1 = nn.Parameter(torch.full((13,),math.log(.19)))
        self.candidates = nn.Sequential(nn.Linear(11,96),nn.SiLU(),nn.Linear(96,64))
        self.shared_candidate = nn.Sequential(nn.Linear(256,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU())
        self.policy_head = nn.Linear(128,1)
        self.success_head = nn.Linear(128,1)
        for module in (self.actor0[-1],self.actor1[-1]):
            nn.init.normal_(module.weight,std=.012)
            nn.init.zeros_(module.bias)
        self.register_buffer("action_mask", torch.tensor(PHASE_MASK,dtype=torch.bool))
        self.register_buffer("geometry_center",torch.tensor([-.03,-.225,.012]+[0.]*6+[.111,.083,.012]))
        self.register_buffer("geometry_scale",torch.tensor([.10,.10,.05]+[1.]*6+[.025,.025,.02]))
        self.register_buffer("grasp_scale",torch.tensor([10.,10.,30.]+[1.]*6+[12.,1.5]))
        self.selector_context = selector_context
        if selector_context:
            self.selector_history = History()
            self.selector_fusion = nn.Sequential(nn.Linear(140,128),nn.LayerNorm(128),nn.SiLU(),
                                                  nn.Linear(128,128))
            self.selector_pose = nn.Sequential(nn.Linear(11,64),nn.SiLU(),nn.Linear(64,64))

    def warm_heads(self):
        """Stage 1 selector parameters. Probe commands keep calibrated weights."""
        base = self.candidates,self.shared_candidate,self.success_head,self.policy_head
        if self.selector_context:
            return (*base,self.selector_history,self.selector_fusion,self.selector_pose)
        return base

    def encode(self, obs, kin_only):
        g = self.geom((obs.geometry-self.geometry_center)/self.geometry_scale)
        h = self.history(obs,kin_only)
        feature = [g,h]
        if self.rgb:
            if obs.pixels is None or obs.pixels.shape[1:3] != (2,4):
                raise ValueError("RGB mode expects [B, 2, 4, H, W] in Top, Wrist order")
            multi = self.camera(obs.pixels.flatten(0,1)).reshape(len(g),128)
            feature.append(self.camera_fusion(multi))
        return torch.cat(feature,-1), h

    def step0(self, obs, kin_only=False):
        z,_ = self.encode(obs,kin_only)
        h = self.initial(z).tanh()
        return self.actor0(h),self.logstd0.clamp(-3.,-.9).expand(len(h),-1),h

    def step1(self, obs, h0, kin_only=False):
        z,hist = self.encode(obs,kin_only)
        h = self.gru(z,h0)
        summary = contact_summary(obs,kin_only)
        mean = self.actor1(torch.cat((h,hist,summary),-1))
        return mean,self.logstd1.clamp(-3.,-.9).expand_as(mean),h

    def step2(self, obs, h1, candidates, valid, kin_only=False):
        after_h0 = torch.arange(obs.valid.shape[1],device=obs.valid.device) >= FIRST_FRAMES
        segment = obs.valid & after_h0
        z,_ = self.encode(replace(obs,valid=segment),kin_only)
        # The post-H0 segment includes the protective recovery, when present.
        # With no more valid frames, preserve the GRU state already set by H0.
        h = torch.where(segment.any(-1,keepdim=True),self.gru(z,h1),h1)
        return self.score_candidates(obs, h, candidates, valid, kin_only)

    def score_candidates(self, obs, h, candidates, valid, kin_only=False):
        embed = self.candidates(candidates*self.grasp_scale)
        if self.selector_context:
            geom = (obs.geometry-self.geometry_center)/self.geometry_scale
            hist = self.selector_history(obs,kin_only)
            h = h+.55*self.selector_fusion(torch.cat((geom,hist),-1))
            first,second = obs.geometry[:,3:6],obs.geometry[:,6:9]
            frame = torch.stack((first,second,torch.linalg.cross(first,second)),dim=-1)
            local = candidates[...,:9].reshape(len(h),-1,3,3)
            world = torch.einsum("bij,bnkj->bnki",frame,local)
            world_pos = (world[:,:,0]+obs.geometry[:,None,:3]-self.geometry_center[:3])/self.geometry_scale[:3]
            pose = torch.cat((world_pos,world[:,:,1:].flatten(-2),candidates[...,9:]*self.grasp_scale[9:]),-1)
            embed = embed+.55*self.selector_pose(pose)
        pool = (embed*valid[...,None]).sum(1)/valid.sum(1,keepdim=True).clamp_min(1)
        n = embed.shape[1]
        x = self.shared_candidate(torch.cat((h[:,None].expand(-1,n,-1),embed,pool[:,None].expand(-1,n,-1)), -1))
        return self.policy_head(x).squeeze(-1),self.success_head(x).squeeze(-1),h,pool

    def forward(self, inputs, kin_only=False):
        m0,s0,h0 = self.step0(inputs.start,kin_only)
        m1,s1,h1 = self.step1(inputs.h0,h0,kin_only)
        logits,success,h2,pool = self.step2(inputs.end,h1,inputs.candidates,inputs.candidate_mask,kin_only)
        return Heads(torch.stack((m0,m1),1),torch.stack((s0,s1),1),torch.stack((h0,h1,h2),1),
                     pool,logits,success)


class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        self.private = nn.Sequential(nn.Linear(PRIVATE_WIDTH,64),nn.LayerNorm(64),nn.SiLU())
        self.stage = nn.Embedding(3,16)
        self.trunk = nn.Sequential(nn.Linear(64+128+64+16,160),nn.SiLU(),nn.Linear(160,128),nn.SiLU())
        self.value = nn.ModuleList(nn.Linear(128,1) for _ in range(3))

    def forward(self, hidden, geom_context, private):
        stage = self.stage.weight[None].expand(len(hidden),-1,-1)
        terminal = geom_context.detach()
        pool = torch.stack((torch.zeros_like(terminal),torch.zeros_like(terminal),terminal),1)
        x = self.trunk(torch.cat((self.private(private),hidden.detach(),pool,stage),-1))
        return torch.cat([head(x[:,i]) for i,head in enumerate(self.value)],-1)

"""Causal per-frame sensor availability for the V5 gated residual."""

from dataclasses import replace

import torch
from torch import nn

from ..envs.surrogate_control import PRESS, SWEEP
from ..policy_v5.models import EFF, EFF_MASK, History, Policy, contact_summary

MODES = ("complete", "partial", "episode", "macro")


def sample_masks(worlds, device, seed, settings, mode):
    rng = torch.Generator(device=device).manual_seed(seed)
    prior = torch.tensor([settings[name] for name in MODES], device=device)
    if mode == "mixed":
        bucket = torch.multinomial(prior, worlds, replacement=True, generator=rng)
        probability = prior[bucket]
    else:
        bucket = torch.full((worlds,), MODES.index(mode), device=device, dtype=torch.long)
        probability = torch.ones(worlds, device=device)
    random = torch.rand((worlds, 7), generator=rng, device=device)
    missing = random < settings["channel_probability"]
    empty = ~missing.any(1, keepdim=True)
    full = missing.all(1, keepdim=True)
    channel = torch.arange(7, device=device)
    missing |= empty & (channel == random.argmin(1, keepdim=True))
    missing &= ~(full & (channel == random.argmax(1, keepdim=True)))
    count = missing.sum(1)
    p = settings["channel_probability"]
    partial_probability = p**count*(1.-p)**(7-count)
    partial_probability += (count==1)*(1.-p)**7/7 + (count==6)*p**7/7
    probability *= torch.where(bucket==1,partial_probability,torch.where(bucket==3,.5,1.))
    macro = torch.randint(0, 2, (worlds,), generator=rng, device=device)
    macro = torch.where(macro == 0, PRESS, SWEEP)
    return bucket, probability, missing, macro


def telemetry_mask(phase, bucket, missing, macro, hardware_valid):
    # Macro 0 includes both approach and press. Macro 1 includes sweep and retract.
    phase_macro = torch.where(phase <= PRESS, PRESS, SWEEP)
    unavailable = ((bucket == 2)[:, None, None]
                   | ((bucket == 1)[:, None, None] & missing[:, None, :])
                   | ((bucket == 3)[:, None, None] & (phase > 0)[..., None]
                      & (phase_macro == macro[:, None])[..., None]))
    return hardware_valid[:, None, :] & ~unavailable


def mask_observation(obs, valid):
    raw = obs.history.clone()
    current = obs.current.clone()
    raw[..., 24:30] *= valid[..., :6]
    raw[..., 30:36] *= valid[..., :6]
    raw[..., 38] *= valid[..., 6]
    available_now = valid[:, -1]
    current[..., 24:30] *= available_now[..., :6]
    current[..., 30:36] *= available_now[..., :6]
    current[..., 38] *= available_now[..., 6]
    return replace(obs, history=raw, current=current, effort_valid=valid)


class MaskedHistory(History):
    def views(self, obs, kin_only=False):
        raw = ((obs.history.nan_to_num()-self.mu)/self.sigma).clamp(-10.,10.)
        timing = torch.stack((obs.timestamps/3.1, obs.phase/4.),-1)
        k = self.kin(torch.cat((raw[...,self.kin_idx],timing),-1),obs.valid)
        mask = obs.effort_valid
        if mask.ndim == 2:
            mask = mask[:, None, :].expand(-1, raw.shape[1], -1)
        mask = mask & obs.valid[..., None]
        if kin_only:
            mask = torch.zeros_like(mask)
        e = raw[...,self.eff_idx].masked_fill(~mask[...,self.eff_map], 0.)
        e = self.effort(torch.cat((e,mask,timing),-1), obs.valid)
        gate = self.gate(torch.cat((k,e),-1)).sigmoid()
        residual = self.effort_proj(e)*gate*mask.any((1,2))[:, None]
        return k, e, gate, residual

    def forward(self, obs, kin_only=False):
        if kin_only:
            return super().forward(obs, True)
        k, _, _, residual = self.views(obs, kin_only)
        return k + residual

    @torch.no_grad()
    def fit(self, states):
        available = states.effort_valid
        if available.ndim == 2:
            return super().fit(states)
        x = states.history[states.valid]
        self.mu.copy_(x.mean(0))
        self.sigma.copy_(x.std(0, unbiased=False).clamp_min(.003))
        for column, channel in zip(EFF, EFF_MASK, strict=True):
            valid = available[..., channel] & states.valid
            sample = states.history[..., column]
            count = valid.sum().clamp_min(1)
            mean = (sample*valid).sum()/count
            variance = ((sample-mean).square()*valid).sum()/count
            self.mu[column] = torch.where(valid.any(), mean, self.mu[column])
            self.sigma[column] = torch.where(valid.any(), variance.sqrt().clamp_min(.003), self.sigma[column])
        self.mu[self.physical] = 0.
        self.sigma[self.physical] = self.units


class AdaptivePolicy(Policy):
    def __init__(self, *, selector_context=True, force_kin=False):
        super().__init__(rgb=False, selector_context=selector_context)
        self.history = MaskedHistory()
        if selector_context:
            self.selector_history = MaskedHistory()
        self.force_kin = force_kin

    def encode(self, obs, kin_only):
        return super().encode(obs, kin_only or self.force_kin)

    def actor_one_features(self, obs, prev, kin_only=False):
        kin_only = kin_only or self.force_kin
        z, hist = self.encode(obs, kin_only)
        state = self.gru(z, prev)
        mask = obs.effort_valid
        if mask.ndim == 3:
            obs = mask_observation(obs, mask)
            obs = replace(obs, effort_valid=mask.any(1))
        summary = contact_summary(obs, kin_only)
        return torch.cat((state,hist,summary),-1), state

    def step1(self, obs, h0, kin_only=False):
        features, h = self.actor_one_features(obs, h0, kin_only)
        mean = self.actor1(features)
        return mean,self.logstd1.clamp(-3.,-.9).expand_as(mean),h

    def step2(self, obs, h1, candidates, valid, kin_only=False):
        return super().step2(obs, h1, candidates, valid, kin_only or self.force_kin)

    @torch.no_grad()
    def initialize_gate(self, bias, projection_std_floor):
        self.history.gate.bias.fill_(bias)
        if self.history.effort_proj.weight.std() < projection_std_floor:
            nn.init.normal_(self.history.effort_proj.weight, std=projection_std_floor)

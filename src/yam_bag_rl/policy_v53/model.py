"""Separate the upstream action trunk from the Selector's causal encoder."""

from copy import deepcopy
from dataclasses import replace

import torch
from torch import nn

from ..envs.surrogate_v5 import FIRST_FRAMES
from ..policy_v5.models import Critic
from ..policy_v51.environment import sweep_limits
from ..policy_v52.stage1 import WidePolicy
from .environment import PRESS_CHANNELS


class SelectorEncoder(nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.geom = deepcopy(policy.geom)
        self.initial = deepcopy(policy.initial)
        self.gru = deepcopy(policy.gru)
        self.history = deepcopy(policy.history)

    @torch.no_grad()
    def transfer(self, policy):
        for name in ("geom", "initial", "gru", "history"):
            getattr(self, name).load_state_dict(getattr(policy, name).state_dict())

    def forward(self, obs, center, scale, kin_only):
        geometry = self.geom((obs.geometry - center) / scale)
        return torch.cat((geometry, self.history(obs, kin_only)), dim=-1)


class AlternatingPolicy(WidePolicy):
    hidden_width = 128

    def __init__(self, config, *, force_kin=False):
        super().__init__(config, force_kin=force_kin)
        self.selector_encoder = SelectorEncoder(self)
        self.register_buffer("sweep_prior_xy", torch.tensor((.023, 0.)))

    def load_v52(self, weights):
        missing, unexpected = self.load_state_dict(weights, strict=False)
        allowed = {"sweep_prior_xy", *(f"selector_encoder.{key}" for key in self.selector_encoder.state_dict())}
        if set(missing) != allowed or unexpected:
            raise RuntimeError(f"Incompatible V5.2 policy: missing={missing}, unexpected={unexpected}")
        self.selector_encoder.transfer(self)

    def _selector_features(self, obs, kin_only):
        return self.selector_encoder(obs, self.geometry_center, self.geometry_scale, kin_only or self.force_kin)

    def step0(self, obs, kin_only=False):
        mean, std, actor = super().step0(obs, kin_only)
        selector = self.selector_encoder.initial(self._selector_features(obs, kin_only)).tanh()
        return mean, std, torch.cat((actor, selector), -1)

    def step1(self, obs, memory, kin_only=False):
        actor_memory, selector_memory = memory.split(self.hidden_width, dim=-1)
        mean, std, actor = super().step1(obs, actor_memory, kin_only)
        scales = sweep_limits(obs.geometry, self.sweep_settings).clamp_min(.005)
        previous = (.023 / scales[:, 0].clamp_min(.024)).atanh()
        desired = (self.sweep_prior_xy / scales).clamp(-.96, .96).atanh()
        mean[:, 9] += desired[:, 0] - previous
        mean[:, 10] += desired[:, 1]
        selector = self.selector_encoder.gru(self._selector_features(obs, kin_only), selector_memory)
        return mean, std, torch.cat((actor, selector), -1)

    def step2(self, obs, memory, candidates, valid, kin_only=False):
        actor_memory, selector_memory = memory.split(self.hidden_width, dim=-1)
        after_h0 = torch.arange(obs.valid.shape[1], device=obs.valid.device) >= FIRST_FRAMES
        segment = obs.valid & after_h0
        features = self._selector_features(replace(obs, valid=segment), kin_only)
        selector = torch.where(segment.any(-1, keepdim=True),
                               self.selector_encoder.gru(features, selector_memory), selector_memory)
        logits, success, selector, pool = self.score_candidates(obs, selector, candidates, valid,
                                                                 kin_only or self.force_kin)
        return logits, success, torch.cat((selector, actor_memory), -1), pool

    def selector_parameters(self):
        return tuple(p for module in (*self.warm_heads(), self.selector_encoder) for p in module.parameters())

    def set_phase(self, phase, *, fixed=False):
        selector = set(self.selector_parameters())
        for p in self.parameters():
            active = (phase in ("B", "C")) if p in selector else (phase in ("A", "C") and not fixed)
            p.requires_grad_(active or (fixed and p in selector))

    @torch.no_grad()
    def initialize_sweep(self, press, sweep):
        a0, a1 = self.actor0[-1], self.actor1[-1]
        a0.weight.zero_()
        a0.bias.zero_()
        a0.bias[list(PRESS_CHANNELS[:len(press)])] = a0.bias.new_tensor(press).clamp(-.95, .95).atanh()
        a1.weight.zero_()
        a1.bias.zero_()
        a1.bias[11] = a1.bias.new_tensor(sweep[2]).clamp(-.95, .95).atanh()
        a1.bias[12] = a1.bias.new_tensor(press[4]).clamp(-.95, .95).atanh()
        if len(sweep) > 3:
            a1.bias[3:6] = a1.bias.new_tensor(sweep[3:]).clamp(-.95, .95).atanh()
        self.sweep_prior_xy.copy_(self.sweep_prior_xy.new_tensor(sweep[:2]))


class AlternatingCritic(Critic):
    def forward(self, hidden, geom_context, private):
        return super().forward(hidden[..., :AlternatingPolicy.hidden_width], geom_context, private)

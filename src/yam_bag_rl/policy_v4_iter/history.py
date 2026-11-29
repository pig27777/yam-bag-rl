"""First-press transients and a phase-specific residual action head."""

import torch
from torch import nn

from ..envs.surrogate_control import PRESS
from ..policy_v4.environment import FIRST_FRAMES
from ..policy_v4.models import Actor, GraspScorer, HistoryEncoder

INTERACTION_WIDTH = 22
MOVE_SCALE = (.030, .030, .011)


def signed_peak(values, mask):
    masked = values.masked_fill(~mask[..., None], 0.)
    index = masked.abs().argmax(dim=1, keepdim=True)
    return masked.gather(1, index).squeeze(1)


def interaction(obs):
    """Causal summary of H0 using engineering-prior scales and visible sensor fields."""
    h = obs.history[:, :FIRST_FRAMES].nan_to_num(posinf=0., neginf=0.)
    phase = obs.phase[:, :FIRST_FRAMES]
    valid = obs.valid[:, :FIRST_FRAMES]
    stamps = obs.timestamps[:, :FIRST_FRAMES]
    press = valid & (phase == PRESS)
    approach = valid & (phase == 1)
    no_time = torch.full_like(stamps, -1.)
    last_approach = torch.where(approach, stamps, no_time).amax(dim=1, keepdim=True)
    late = approach & (stamps >= last_approach - .18)
    channels = torch.cat((h[..., 30:36], h[..., 49:52], h[..., 18:24].abs().amax(-1, keepdim=True)), -1)
    reference = (channels * late[..., None]).sum(1) / late.sum(1, keepdim=True).clamp_min(1)
    rise = channels - reference[:, None]
    step = channels[:, 1:] - channels[:, :-1]
    scale = channels.new_tensor([.45]*6 + [.012]*3 + [.048])
    jump_scale = channels.new_tensor([.28]*6 + [.007]*3 + [.025])
    peak = signed_peak(rise, press) / scale
    jump = signed_peak(step, press[:, 1:] & valid[:, :-1]) / jump_scale

    evidence = (rise[..., :6].abs().amax(-1) >= .30) & (channels[..., 9] >= .025) & press
    end = stamps.amax(1, keepdim=True)
    t = torch.where(evidence, stamps, end).amin(1, keepdim=True)
    start = torch.where(press, stamps, end).amin(1, keepdim=True)
    onset = ((t - start)/.52).clamp(0., 1.) * evidence.any(1, keepdim=True)
    features = torch.cat((peak, jump, onset, evidence.any(1, keepdim=True).float()), -1).clamp(-5., 5.)
    return features * (press.any(1, keepdim=True) & late.any(1, keepdim=True))


class InteractionActor(Actor):
    def __init__(self):
        super().__init__("informed")
        self.second_residual = nn.Sequential(
            nn.Linear(128+32+INTERACTION_WIDTH, 80), nn.LayerNorm(80), nn.SiLU(), nn.Linear(80, 7))
        nn.init.normal_(self.second_residual[-1].weight, std=.075)
        nn.init.zeros_(self.second_residual[-1].bias)
        self.register_buffer("second_dim", torch.tensor([3, 4, 5, 9, 10, 11, 12]))
        self.register_buffer("second_scale", torch.tensor([.62, .62, .62, .80, .80, .70, .42]))

    def forward(self, obs, previous, step, memory=None, initial=None):
        memory, initial, _, temporal = self.fusion(obs, previous, step, memory, initial)
        mean = self.head(memory)
        log_std = self.log_std.clamp(-3., .3).expand_as(mean)
        if step == 1:
            transient = interaction(obs)
            correction = self.second_residual(torch.cat((memory, temporal, transient), dim=-1))
            mean = mean.index_add(1, self.second_dim, self.second_scale * correction.tanh())
            boost = mean.new_zeros((13,)).index_fill(0, self.second_dim, .24)
            log_std = (log_std + boost).clamp(max=.3)
        return mean, log_std, memory, initial


class RankedScorer(GraspScorer):
    """The common RGB scorer with an independently normalized ranking residual."""

    def __init__(self, informed):
        super().__init__("vision")
        self.history_path = HistoryEncoder("informed") if informed else None
        if informed:
            self.history_context = nn.Sequential(
                nn.Linear(96+INTERACTION_WIDTH, 64), nn.LayerNorm(64), nn.SiLU(), nn.Linear(64, 48))
            self.history_gate = nn.Linear(48, 1)
            self.history_candidate = nn.Sequential(nn.Linear(11, 48), nn.SiLU(), nn.Linear(48, 48))
            nn.init.normal_(self.history_context[-1].weight, std=.035)
            nn.init.zeros_(self.history_context[-1].bias)

    def forward(self, seq, candidates, valid_candidates=None):
        base = super().forward(seq, candidates)
        if self.history_path is not None:
            press = seq.at(1)
            h0, now = self.history_path(press)
            full, _ = self.history_path(seq.at(2))
            context = self.history_context(torch.cat((h0, full, now, interaction(press)), -1))
            gate = self.history_gate(context).sigmoid()
            encoded = self.history_candidate(candidates * self.scale)
            residual = (encoded * context[:, None]).sum(dim=-1)
            active = (press.valid & (press.phase == PRESS)).any(dim=1, keepdim=True)
            base = base + 1.25 * gate * (residual / 2.5).tanh() * active
        return base if valid_candidates is None else base.masked_fill(~valid_candidates, -torch.inf)

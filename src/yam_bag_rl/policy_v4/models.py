"""Lightweight camera, causal history and recurrent actor/scorer networks."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from ..envs.surrogate_learning import CausalResidual, EFFORT
from ..policy_v3.models import mlp
from .environment import CRITIC_WIDTH, FIRST_FRAMES, PHASE_MASK, PRE_FRAMES, Observation

PROFILES = ("vision", "informed", "without_effort", "geometry_history")


@dataclass
class Sequence:
    images: torch.Tensor
    history: torch.Tensor
    valid: torch.Tensor
    phase: torch.Tensor
    timestamps: torch.Tensor
    current: torch.Tensor
    actions: torch.Tensor

    @classmethod
    def from_try(cls, first, second, grasp, actions):
        return cls(torch.stack((first.image, second.image, grasp.image), dim=1),
                   grasp.history, grasp.valid, grasp.phase, grasp.timestamps,
                   torch.stack((first.current, second.current, grasp.current), dim=1),
                   torch.stack(actions, dim=1))

    def at(self, step):
        frames = (PRE_FRAMES, FIRST_FRAMES, self.history.shape[1])[step]
        return Observation(self.images[:, step], self.history[:, :frames], self.valid[:, :frames],
                           self.phase[:, :frames], self.timestamps[:, :frames], self.current[:, step])

    def take(self, indices, device=None):
        values = (v[indices] for v in vars(self).values())
        return Sequence(*(v.to(device) for v in values)) if device is not None else Sequence(*values)

    def to(self, device):
        return Sequence(*(v.to(device) for v in vars(self).values()))


class VisualEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(4, 16, 5, stride=4, padding=2), nn.SiLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.SiLU(),
            nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten(), nn.Linear(256, 64), nn.LayerNorm(64))

    def forward(self, image):
        return self.net(image.float().mul(1 / 255.).contiguous(memory_format=torch.channels_last))


class HistoryEncoder(nn.Module):
    def __init__(self, profile):
        super().__init__()
        fields = [i for i in range(62) if profile != "without_effort" or i not in EFFORT]
        self.register_buffer("fields", torch.tensor(fields, dtype=torch.long))
        self.register_buffer("mean", torch.zeros(62))
        self.register_buffer("std", torch.ones(62))
        self.tcn = nn.ModuleList()
        for dilation in (1, 2, 4):
            layer = CausalResidual(len(fields)+2 if dilation == 1 else 32, 32)
            layer.dilation = dilation
            layer.conv.dilation = (dilation,)
            self.tcn.append(layer)
        self.output = nn.Sequential(nn.Linear(64, 32), nn.LayerNorm(32))
        self.current = mlp(len(fields), 48, 32)

    def normalize(self, values):
        return ((values.nan_to_num(posinf=0., neginf=0.) - self.mean) / self.std).clamp(-12, 12)[..., self.fields]

    def forward(self, observation):
        mask = observation.valid[:, None]
        history = self.normalize(observation.history)
        extra = torch.stack((observation.phase.float() / 4, observation.timestamps / 3.08), -1)
        x = torch.cat((history, extra), dim=-1).transpose(1, 2).masked_fill(~mask, 0.)
        for block in self.tcn:
            x = block(x).masked_fill(~mask, 0.)
        has = mask.any(-1)
        mean = x.sum(-1) / mask.sum(-1).clamp_min(1)
        high = x.masked_fill(~mask, -torch.inf).amax(-1)
        pooled = self.output(torch.cat((mean, torch.where(has, high, 0.)), dim=-1))
        return pooled * has, self.current(self.normalize(observation.current))


class Fusion(nn.Module):
    def __init__(self, profile):
        super().__init__()
        if profile not in PROFILES:
            raise ValueError(f"Unknown observation profile {profile}")
        self.visual = None if profile == "geometry_history" else VisualEncoder()
        self.history = None if profile == "vision" else HistoryEncoder(profile)
        self.project = mlp(64 + 64 + 32 + 32 + 13 + 3, 160, 128)
        self.gru = nn.GRUCell(128, 128)

    def visual_features(self, image):
        if self.visual is None:
            return torch.zeros(len(image), 64, device=image.device)
        return self.visual(image)

    def forward(self, obs, previous_action, step, memory=None, initial=None, latest=None):
        latest = self.visual_features(obs.image) if latest is None else latest
        initial = latest if initial is None else initial
        if memory is None:
            memory = latest.new_zeros((len(latest), 128))
        empty = latest.new_zeros((len(latest), 32))
        history, current = (empty, empty) if self.history is None else self.history(obs)
        phase = latest.new_zeros((len(latest), 3))
        phase[:, step] = 1.
        recurrent = self.gru(self.project(torch.cat((initial, latest, history, current, previous_action, phase), -1)),
                             memory)
        return recurrent, initial, latest, history


class Actor(nn.Module):
    def __init__(self, profile="informed"):
        super().__init__()
        self.fusion = Fusion(profile)
        self.head = mlp(128, 128, 13)
        self.log_std = nn.Parameter(torch.full((13,), -1.2))
        self.register_buffer("phase_mask", torch.tensor(PHASE_MASK, dtype=torch.bool))
        nn.init.uniform_(self.head[-1].weight, -.018, .018)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, obs, previous, step, memory=None, initial=None):
        memory, initial, _, _ = self.fusion(obs, previous, step, memory, initial)
        mean = self.head(memory)
        return mean, self.log_std.clamp(-3., .3).expand_as(mean), memory, initial

    def sequence(self, sequence):
        mean0, scale0, h0, initial = self(sequence.at(0), torch.zeros_like(sequence.actions[:, 0]), 0)
        mean1, scale1, h1, _ = self(sequence.at(1), sequence.actions[:, 0], 1, h0, initial)
        return torch.stack((mean0, mean1), 1), torch.stack((scale0, scale1), 1), torch.stack((h0, h1), 1)


def log_prob(mean, log_std, raw, mask):
    normal = torch.distributions.Normal(mean, log_std.exp())
    correction = 2. * (.6931471805599453 - raw - F.softplus(-2. * raw))
    return ((normal.log_prob(raw) - correction) * mask).sum(-1)


def gaussian_kl(old_mean, old_log_std, mean, log_std, mask):
    variance_ratio = (2. * (old_log_std - log_std)).exp()
    mean_difference = ((old_mean - mean) * (-log_std).exp()).square()
    return ((log_std - old_log_std + .5 * (variance_ratio + mean_difference - 1.)) * mask).sum(-1)


class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        self.value = mlp(CRITIC_WIDTH + 128 + 2, 160, 1)

    def forward(self, private, memory):
        phase = torch.eye(2, device=private.device).expand(len(private), -1, -1)
        return self.value(torch.cat((private, memory.detach(), phase), dim=-1)).squeeze(-1)


class GraspScorer(nn.Module):
    def __init__(self, profile, fusion_mode="concat"):
        super().__init__()
        self.profile, self.mode = profile, fusion_mode
        self.fusion = Fusion(profile)
        context = 64 * 2 + 128 + 32
        self.register_buffer("scale", torch.tensor([12.] * 3 + [1.] * 6 + [12., 1.]))
        self.candidate = None
        if fusion_mode == "concat":
            # A candidate-only path learns the base grasp reliability directly.
            # The context residual can then move that logit with observations.
            self.candidate_prior = nn.Sequential(nn.Linear(11, 64), nn.SiLU(), nn.Linear(64, 64),
                                                 nn.SiLU(), nn.Linear(64, 1))
            self.context = nn.Sequential(nn.Linear(context, 64), nn.LayerNorm(64), nn.SiLU())
            self.readout = nn.Sequential(nn.Linear(64 + 11, 96), nn.SiLU(),
                                         nn.Linear(96, 64), nn.SiLU(), nn.Linear(64, 1))
            nn.init.zeros_(self.readout[-1].weight)
            nn.init.zeros_(self.readout[-1].bias)
        elif fusion_mode == "film":
            self.candidate = mlp(11, 64, 64)
            self.modulation = mlp(context, 128, 128)
            self.readout = mlp(64, 64, 1)
        else:
            raise ValueError(f"Unknown scorer fusion {fusion_mode}")

    def forward(self, seq, candidates, valid_candidates=None):
        visual = self.fusion.visual_features(seq.images.flatten(0, 1)).reshape(len(seq.images), 3, 64)
        initial, middle, latest = visual.unbind(1)
        h, _, _, _ = self.fusion(seq.at(0), torch.zeros_like(seq.actions[:, 0]), 0,
                                 initial=initial, latest=initial)
        h, _, _, _ = self.fusion(seq.at(1), seq.actions[:, 0], 1, h, initial, middle)
        h, _, _, proprio = self.fusion(seq.at(2), seq.actions[:, 1], 2, h, initial, latest)
        context = torch.cat((initial, latest, h, proprio), -1)
        grasp = candidates * self.scale
        if self.candidate is None:
            context = self.context(context)[:, None].expand(-1, grasp.shape[1], -1)
            logits = (self.candidate_prior(grasp) + .25 * self.readout(
                torch.cat((context, grasp), -1))).squeeze(-1)
        else:
            gamma, beta = self.modulation(context).chunk(2, -1)
            logits = self.readout((1 + gamma[:, None]) * self.candidate(grasp) + beta[:, None]).squeeze(-1)
        return logits if valid_candidates is None else logits.masked_fill(~valid_candidates, -torch.inf)

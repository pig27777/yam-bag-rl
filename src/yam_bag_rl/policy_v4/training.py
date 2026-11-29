"""Grouped scorer supervision and full two-macro PPO updates."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..envs.surrogate_env import PHASE_TICKS
from ..envs.surrogate_learning import _auc
from .models import Sequence, gaussian_kl, log_prob


@dataclass
class Rows:
    seq: Sequence
    candidates: torch.Tensor
    choices: torch.Tensor
    success: torch.Tensor
    valid: torch.Tensor
    groups: torch.Tensor

    def to(self, device):
        return Rows(*(v.to(device) for v in vars(self).values()))

    def take(self, indices):
        return Rows(self.seq.take(indices), *(v[indices] for v in list(vars(self).values())[1:]))

    @classmethod
    def join(cls, batches):
        seq = Sequence(*(torch.cat([getattr(b.seq, name) for b in batches])
                         for name in Sequence.__dataclass_fields__))
        width = max(b.choices.shape[1] for b in batches)
        return cls(seq, torch.cat([b.candidates for b in batches]),
                   torch.cat([F.pad(b.choices, (0, width-b.choices.shape[1]), value=-1) for b in batches]),
                   torch.cat([F.pad(b.success, (0, width-b.success.shape[1])) for b in batches]),
                   torch.cat([F.pad(b.valid, (0, width-b.valid.shape[1])) for b in batches]),
                   torch.cat([b.groups for b in batches]))


def group_split(rows, seed, fractions=(.70, .85)):
    groups = rows.groups.unique().numpy()
    groups = np.random.default_rng(seed).permutation(groups)
    divides = [round(len(groups) * f) for f in fractions]
    return [rows.take(torch.isin(rows.groups, torch.from_numpy(g)).nonzero().flatten())
            for g in np.split(groups, divides)]


def normalize_history(model, seq):
    encoder = model.fusion.history
    if encoder is not None:
        frames = seq.history[seq.valid].nan_to_num(posinf=0., neginf=0.).float()
        encoder.mean.copy_(frames.mean(0))
        encoder.std.copy_(frames.std(0, unbiased=False).clamp_min(.002))


def chosen(seq, candidates, choices, success, valid, device):
    n = len(seq.images)
    branch = choices.shape[1]
    idx = torch.arange(n, device=candidates.device)[:, None]
    scored = candidates[idx, choices.clamp_min(0)]
    return seq.to(device), scored.to(device), success.to(device), valid.to(device)


@torch.inference_mode()
def scorer_metrics(model, rows, device, batch_size=96):
    logits, labels = [], []
    for indices in torch.arange(len(rows.groups)).split(batch_size):
        r = rows.take(indices)
        s, candidates, y, valid = chosen(r.seq, r.candidates, r.choices, r.success, r.valid, device)
        logits.append(model(s, candidates)[valid].cpu())
        labels.append(y[valid].cpu())
    p, y = torch.cat(logits), torch.cat(labels)
    if not len(y):
        raise ValueError("Held-out scoring has no valid executions")
    prob = p.sigmoid()
    return dict(n=len(y), positive=float(y.float().mean()), bce=float(F.binary_cross_entropy_with_logits(p, y.float())),
                auroc=_auc(y.numpy(), prob.numpy()), brier=float((prob-y.float()).square().mean()))


def fit_scorer(model, train, historical, device, *, epochs, seed, recent=None, batch_size=96):
    rate = .001 if recent is None else .00025
    prior = getattr(model, "candidate_prior", None)
    params = model.parameters()
    if prior is not None:
        base = set(prior.parameters())
        params = (dict(params=[p for p in model.parameters() if p not in base], lr=rate),
                  dict(params=prior.parameters(), lr=3*rate))
    opt = torch.optim.AdamW(params, lr=rate, weight_decay=.008)
    rng = torch.Generator().manual_seed(seed)
    best, best_state, curve = float("inf"), None, []
    for epoch in range(epochs):
        model.train()
        losses = []
        for indices in torch.randperm(len(train.groups), generator=rng).split(batch_size):
            r = train.take(indices)
            s, candidates, y, valid = chosen(r.seq, r.candidates, r.choices, r.success, r.valid, device)
            if not valid.any():
                continue
            logits = model(s, candidates)
            loss = F.binary_cross_entropy_with_logits(logits[valid], y[valid].float())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            losses.append(loss.detach())
        model.eval()
        hist = scorer_metrics(model, historical, device, batch_size)
        recent_values = hist if recent is None else scorer_metrics(model, recent, device, batch_size)
        score = .5 * (hist["bce"] + recent_values["bce"])
        if score < best:
            best = score
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        curve.append(dict(epoch=epoch+1, train_bce=float(torch.stack(losses).mean()), historical=hist,
                          recent=None if recent is None else recent_values))
    model.load_state_dict(best_state)
    return curve


def reward_terms(audit, unsafe_cost):
    valid = audit["physics_validity"].bool()
    task = audit["task_success"].float()
    unsafe = (audit["probe_cutoff"] == 2) | (audit["rigid_collision"] != 0)
    # Scheduled fixed macro time across all valid exposure, including a
    # normal protective unload. There is no time bonus for avoiding contact.
    clock = task.new_tensor([sum(PHASE_TICKS[1:3]), sum(PHASE_TICKS[3:5])]) * .04
    time_cost = .02 * clock / clock.sum()
    reward = -time_cost.expand(len(task), -1).clone()
    reward[:, 1] += task - unsafe_cost * unsafe
    return reward, valid, unsafe, time_cost


@dataclass
class Rollout:
    seq: Sequence
    private: torch.Tensor
    memory: torch.Tensor
    action_mask: torch.Tensor
    action: torch.Tensor
    raw: torch.Tensor
    old_mean: torch.Tensor
    old_log_std: torch.Tensor
    old_prob: torch.Tensor
    values: torch.Tensor
    reward: torch.Tensor
    done: torch.Tensor
    valid: torch.Tensor


class PPO:
    def __init__(self, actor, critic, *, seed, epochs=4):
        self.actor, self.critic, self.epochs = actor, critic, epochs
        self.opt = torch.optim.Adam((dict(params=actor.parameters(), lr=3e-4),
                                     dict(params=critic.parameters(), lr=1e-3)))
        self.rng = torch.Generator(device=next(actor.parameters()).device).manual_seed(seed)

    def update(self, rollout, batch_size=128):
        seq = rollout.seq
        idx = rollout.valid.nonzero().flatten()
        if len(idx) < 8:
            raise ValueError("PPO requires at least eight physics-valid trajectories")
        policy_step = rollout.action_mask.any(-1)
        active = policy_step & rollout.valid[:, None]
        with torch.no_grad():
            mean, log_std, _ = self.actor.sequence(seq.take(idx[:batch_size]))
            replay_prob = log_prob(mean, log_std, rollout.raw[idx[:batch_size]], rollout.action_mask[idx[:batch_size]])
            old_prob_error = float((replay_prob - rollout.old_prob[idx[:batch_size]]).abs().amax())
            if old_prob_error > 5e-4:
                raise ValueError(f"Frozen rollout likelihood mismatch: {old_prob_error}")
            continuation = ~rollout.done
            next_values = torch.cat((rollout.values[:, 1:], torch.zeros_like(rollout.values[:, :1])), 1)
            delta = rollout.reward + .99 * continuation * next_values - rollout.values
            adv = delta.clone()
            adv[:, 0] += .99 * .95 * continuation[:, 0] * adv[:, 1]
            target = adv + rollout.values
            adv = (adv - adv[active].mean()) / adv[active].std(unbiased=False).clamp_min(1e-6)
        stats = []
        early = False
        for _ in range(self.epochs):
            for mb in idx[torch.randperm(len(idx), generator=self.rng, device=idx.device)].split(batch_size):
                mean, log_std, memory = self.actor.sequence(seq.take(mb))
                mask = rollout.action_mask[mb]
                step = policy_step[mb]
                a = adv[mb][step]
                lp = log_prob(mean, log_std, rollout.raw[mb], mask)
                log_ratio = (lp - rollout.old_prob[mb])[step]
                ratio = log_ratio.exp()
                policy = -torch.minimum(ratio * a, ratio.clamp(.8, 1.2) * a).mean()
                sampled = mean + log_std.exp() * torch.randn(mean.shape, device=mean.device, generator=self.rng)
                entropy = -log_prob(mean, log_std, sampled, mask)[step].mean()
                value = F.mse_loss(self.critic(rollout.private[mb], memory), target[mb])
                loss = policy + .5 * value - .01 * entropy
                self.opt.zero_grad(set_to_none=True)
                loss.backward()

                def gradient(module):
                    if module is None:
                        return mean.new_zeros(())
                    grads = [p.grad.detach().norm().square() for p in module.parameters() if p.grad is not None]
                    return torch.stack(grads).sum().sqrt() if grads else mean.new_zeros(())

                gradients = [gradient(module) for module in
                             (self.actor.fusion.visual, self.actor.fusion.history, self.actor.fusion.gru)]
                nn.utils.clip_grad_norm_((*self.actor.parameters(), *self.critic.parameters()), .5)
                self.opt.step()
                with torch.no_grad():
                    new_mean, new_scale, _ = self.actor.sequence(seq.take(mb))
                    kl = gaussian_kl(rollout.old_mean[mb], rollout.old_log_std[mb], new_mean, new_scale, mask)[step].mean()
                    approximate = (ratio - 1. - log_ratio).mean()
                    stats.append(torch.stack((policy, value, entropy, kl, approximate, *gradients)).detach())
                    if kl > .02:
                        early = True
                        break
            if early:
                break
        names = ("actor_loss", "critic_loss", "entropy", "kl", "approx_kl", "visual_grad", "history_grad", "gru_grad")
        return dict(zip(names, torch.stack(stats).mean(0).tolist(), strict=True),
                    old_log_prob_max_error=old_prob_error, kl_stop=early, optimizer_steps=len(stats))

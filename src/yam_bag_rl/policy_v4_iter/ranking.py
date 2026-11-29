"""Candidate supervision within actual post-Try snapshots."""

from copy import deepcopy

import torch
from torch.nn import functional as F

from ..envs.surrogate_learning import _auc
from ..policy_v4.training import chosen

MARGIN = .30
RANK_WEIGHT = .70


def ordered_pairs(logits, success, valid):
    ordered = (success & valid).unsqueeze(2) & (~success & valid).unsqueeze(1)
    gaps = logits.unsqueeze(2) - logits.unsqueeze(1)
    return gaps[ordered]


def losses(logits, success, valid):
    bce = F.binary_cross_entropy_with_logits(logits[valid], success[valid].float())
    pairs = ordered_pairs(logits, success, valid)
    ranking = F.softplus(MARGIN - pairs).sum() / max(1, len(pairs))
    return bce, ranking


@torch.no_grad()
def metrics(model, rows, device):
    logits, labels, gaps = [], [], []
    for idx in torch.arange(len(rows.groups)).split(64):
        batch = rows.take(idx)
        x, z, y, valid = chosen(batch.seq, batch.candidates, batch.choices, batch.success, batch.valid, device)
        s = model(x, z)
        logits.append(s[valid].cpu())
        labels.append(y[valid].cpu())
        gaps.append(ordered_pairs(s, y, valid).cpu())
    logits, labels, gaps = torch.cat(logits), torch.cat(labels), torch.cat(gaps)
    probability = logits.sigmoid()
    return dict(labels=len(logits), pairs=len(gaps), auroc=_auc(labels.numpy(), probability.numpy()),
                bce=float(F.binary_cross_entropy_with_logits(logits, labels.float())),
                pair_accuracy=float((gaps > 0).float().mean()) if len(gaps) else None,
                pair_loss=float(F.softplus(MARGIN-gaps).mean()) if len(gaps) else None)


def fit(model, train, validation, device, *, epochs, seed, rate, recent=None):
    opt = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=.008)
    generator = torch.Generator().manual_seed(seed)
    best, parameters, curve = float("inf"), None, []
    for epoch in range(epochs):
        model.train()
        totals = []
        for idx in torch.randperm(len(train.groups), generator=generator).split(64):
            batch = train.take(idx)
            seq, candidates, y, valid = chosen(batch.seq, batch.candidates, batch.choices,
                                                batch.success, batch.valid, device)
            if not valid.any():
                continue
            bce, rank = losses(model(seq, candidates), y, valid)
            opt.zero_grad(set_to_none=True)
            (bce + RANK_WEIGHT*rank).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            totals.append(torch.stack((bce.detach(), rank.detach())))
        model.eval()
        historical = metrics(model, validation, device)
        observed = historical if recent is None else metrics(model, recent, device)
        score = sum(x["bce"] + .5*(x["pair_loss"] or 0.) for x in (historical, observed)) * .5
        if score < best:
            best, parameters = score, deepcopy(model.state_dict())
        curve.append(dict(epoch=epoch+1, training_losses=torch.stack(totals).mean(0).tolist(),
                          historical=historical, recent=None if recent is None else observed))
    model.load_state_dict(parameters)
    return curve

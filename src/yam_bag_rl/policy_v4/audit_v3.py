"""Matched V3 candidate ranking and replay audit for the Stage A checkpoint."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..envs.surrogate_env import VectorSurrogate
from ..envs.surrogate_learning import MaskedPPO, metrics, score_batches
from ..envs.surrogate_run import _fixed_actions, instantiate_scorers, load_npz


def load_v3(source):
    checkpoint = torch.load(source / "policy_round_030.pt", map_location="cpu", weights_only=True)
    actor = MaskedPPO(1)
    actor.actor.load_state_dict(checkpoint["actor"])
    return actor, instantiate_scorers(checkpoint["scorers"])


def audit(source, device):
    ppo, models = load_v3(source)
    train = load_npz(source / "c1_train.npz")
    test = load_npz(source / "c1_test.npz")
    env = VectorSurrogate(48, device=device)
    best = max(range(env.count), key=lambda k: (1 + train.success[train.choices == k].sum()) /
               (2 + (train.choices == k).sum()))
    results = {"n": 48, "best_fixed_index": best, "logged_candidate_metrics": {
        name: metrics(model, test) for name, model in models.items()}, "profiles": {}}
    for probe in ("none", "fixed", "learned"):
        public = env.reset(99519, 8_500_000)
        if probe == "learned":
            action = ppo.sample(public, deterministic=True)[1]
        elif probe == "fixed":
            action = _fixed_actions(env.worlds)
        else:
            action = np.zeros((env.worlds, 13), np.float32)
        skip = np.ones(env.worlds, np.int32) if probe == "none" else None
        tried = env.try_batch(action, skip=skip)
        snap = env.snapshot_try()
        success, valid = [], []
        for k in range(env.count):
            env.restore_try(snap)
            obtained = env.grasp_batch(np.full(env.worlds, k, np.int32))
            success.append(obtained.success)
            valid.append(obtained.valid)
        success, valid = np.stack(success, axis=1), np.stack(valid, axis=1)
        env.restore_try(snap)
        repeated = env.grasp_batch(np.full(env.worlds, best, np.int32))
        row = dict(oracle_success=int(success.any(1).sum()), best_fixed_success=int(success[:, best].sum()),
                   replay_exact=bool(np.array_equal(repeated.success, success[:, best]) and
                                     np.array_equal(repeated.valid, valid[:, best])),
                   candidate_success_by_index=success.sum(0).tolist(), candidate_valid_by_index=valid.sum(0).tolist(),
                   models={})
        for name, model in models.items():
            logits = score_batches(model, public, action, tried)
            permutation = np.random.default_rng(314).permutation(env.count)
            permuted = type(tried)(tried.history, tried.valid, tried.windows, tried.timestamps,
                                  tried.candidates[:, permutation].copy())
            perm_logits = score_batches(model, public, action, permuted)[:, np.argsort(permutation)]
            picks = logits.argmax(1)
            oracle_rank = []
            for rank, labels in zip(np.argsort(-logits, axis=1), success, strict=True):
                if labels.any():
                    oracle_rank.append(np.flatnonzero(labels[rank])[0] + 1)
            row["models"][name] = dict(top1_success=int(success[np.arange(env.worlds), picks].sum()),
                                       top1_valid=int(valid[np.arange(env.worlds), picks].sum()),
                                       picks=np.bincount(picks, minlength=env.count).tolist(),
                                       permutation_error=float(np.abs(logits - perm_logits).max()),
                                       median_first_successful_rank=float(np.median(oracle_rank)) if oracle_rank else None,
                                       finite_logits=bool(np.isfinite(logits).all()))
        results["profiles"][probe] = row
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    args.output.write_text(json.dumps(audit(args.source, args.device), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

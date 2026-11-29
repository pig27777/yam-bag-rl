"""Paired readout comparisons against the archived V4 experiment."""

from dataclasses import replace

import numpy as np
import torch

from ..envs.surrogate_run import REGIMES, _paired_bootstrap
from ..policy_v4.evaluation import TEST_BASE, TEST_SEED, v3_baselines
from ..policy_v4.rollouts import policy_try, statistics
from .validation import adaptations, shuffle_history

NEW = "New V4 Informed"
OLD = "Original V4 Informed"
BLIND = "Matched Blind"
FIXED = "Best Fixed"
ORACLE = "Oracle"
H0_ACTION = "New V4 with permuted H0 action"
H0_SCORE = "New V4 with permuted H0 scorer"


@torch.no_grad()
def score_interventions(scorer, seq, candidates):
    original = scorer(seq, candidates)
    after = {
        "pixels_only": scorer(replace(seq, images=seq.images.roll(1, 0)), candidates),
        "h0_only": scorer(shuffle_history(seq), candidates),
        "all_proprio": scorer(replace(seq, history=seq.history.roll(1, 0), valid=seq.valid.roll(1, 0),
                                     phase=seq.phase.roll(1, 0), timestamps=seq.timestamps.roll(1, 0),
                                     current=seq.current.roll(1, 0)), candidates),
    }
    result = {}
    for label, value in after.items():
        change = value - original
        centered = change - change.mean(1, keepdim=True)
        result[label] = dict(relative_logit_rms=float(centered.square().mean().sqrt()),
                             changed_top1=float((value.argmax(1) != original.argmax(1)).float().mean()))
    return result


class PermutedAction:
    def __init__(self, actor):
        self.actor = actor

    def __call__(self, obs, previous, step, *args):
        if step == 1:
            obs = replace(obs, history=obs.history.roll(1, 0), valid=obs.valid.roll(1, 0),
                          phase=obs.phase.roll(1, 0), timestamps=obs.timestamps.roll(1, 0))
        return self.actor(obs, previous, step, *args)


@torch.no_grad()
def evaluate(env, actor, scorers, old_actor, old_scorer, v3_actor, v3_scorers):
    fixed, v3 = v3_baselines(env.worlds, env.device, v3_actor, v3_scorers, env.best_fixed)
    results, cases, picks = {}, {}, {}
    n, dev = env.worlds, env.torch_device

    def add(name, audit):
        results[name] = statistics(audit)
        cases[name] = tuple(audit[k].cpu().numpy() for k in ("task_success", "physics_validity", "regime"))
        if results[name]["valid"] == 0:
            raise RuntimeError(f"{name} produced no valid episodes")

    for name, row in ((FIXED, fixed), ("V3 Open-loop Try + Informed", v3)):
        results[name] = dict(n=n, valid=int(row.valid.sum()), successes=int(row.success.sum()),
                             bin_success=float(row.success[row.valid].mean()),
                             invalid_rate=float((~row.valid).mean()))
        cases[name] = row.success, row.valid, row.regime

    seq, candidates, _ = policy_try(env, TEST_SEED, TEST_BASE, old_actor, training=False, deterministic=True)
    old_snap = env.snapshot_try()
    change_old = adaptations(old_actor, seq, env.stage2_enabled, TEST_SEED+1)
    inputs_old = score_interventions(old_scorer, seq, candidates)
    picks[OLD] = old_scorer(seq, candidates).argmax(1)
    add(OLD, env.execute(picks[OLD]))
    env.restore_try(old_snap)
    old_new = "Original V4 actor + New scorer"
    picks[old_new] = scorers["informed"](seq, candidates).argmax(1)
    add(old_new, env.execute(picks[old_new]))
    del seq, candidates, old_snap

    seq, candidates, _ = policy_try(env, TEST_SEED, TEST_BASE, actor, training=False, deterministic=True)
    new_snap = env.snapshot_try()
    change_new = adaptations(actor, seq, env.stage2_enabled, TEST_SEED+1)
    inputs_new = score_interventions(scorers["informed"], seq, candidates)
    configurations = {NEW: (scorers["informed"], seq), BLIND: (scorers["vision"], seq),
                      "New V4 actor + Original scorer": (old_scorer, seq),
                      H0_SCORE: (scorers["informed"], shuffle_history(seq))}
    for name, (model, observation) in configurations.items():
        picks[name] = model(observation, candidates).argmax(1)
        env.restore_try(new_snap)
        add(name, env.execute(picks[name]))
    fixed_match = "New V4 Matched Fixed Candidate"
    picks[fixed_match] = torch.full((n,), env.best_fixed, device=dev)
    env.restore_try(new_snap)
    add(fixed_match, env.execute(picks[fixed_match]))

    oracle_y, oracle_valid = [], []
    for number in range(env.count):
        env.restore_try(new_snap)
        a = env.execute(torch.full((n,), number, device=dev))
        oracle_valid.append(a["physics_validity"].bool())
        oracle_y.append(a["task_success"].bool())
    full_y, full_valid = torch.stack(oracle_y, 1), torch.stack(oracle_valid, 1)
    y, v = full_y.any(1), full_valid.any(1)
    cases[ORACLE] = (y.cpu().numpy(), v.cpu().numpy(), a["regime"].cpu().numpy())
    results[ORACLE] = dict(n=n, valid=int(v.sum()), successes=int(y.sum()),
                           bin_success=float(y[v].float().mean()), invalid_rate=float((~v).float().mean()))
    first_actions = seq.actions[:, 0].clone()
    del new_snap, configurations

    rolled, rolled_cands, _ = policy_try(env, TEST_SEED, TEST_BASE, PermutedAction(actor),
                                         training=False, deterministic=True)
    unchanged_early = torch.equal(first_actions, rolled.actions[:, 0])
    if not unchanged_early:
        raise RuntimeError("H0 action intervention changed macro 0")
    picks[H0_ACTION] = scorers["informed"](rolled, rolled_cands).argmax(1)
    add(H0_ACTION, env.execute(picks[H0_ACTION]))

    result_array, valid_array, regime = cases[NEW]
    regimes, differences = {}, {}
    for name, (result, valid, group) in cases.items():
        if not np.array_equal(regime, group):
            raise RuntimeError(f"Regime and initial-state alignment failed for {name}")
        regimes[name] = {}
        for i, key in enumerate(REGIMES):
            mask = (group == i) & valid.astype(bool)
            regimes[name][key] = dict(n=int(mask.sum()), rate=float(result[mask].mean()) if mask.any() else None)
        if name != NEW:
            differences[name] = _paired_bootstrap(result_array, result, regime,
                                                   valid_array.astype(bool) & valid.astype(bool))
    pick_change = {key: float((picks[key] != picks[NEW]).float().mean()) for key in (BLIND, H0_SCORE)}
    arrays = dict(groups=np.array(list(cases)), regime=regime,
                  success=np.stack([x[0] for x in cases.values()]),
                  valid=np.stack([x[1] for x in cases.values()]),
                  oracle_labels=full_y.cpu().numpy(), oracle_valid=full_valid.cpu().numpy(),
                  pick_groups=np.array(list(picks)), picks=torch.stack(list(picks.values())).cpu().numpy())
    return dict(seed=TEST_SEED, base=TEST_BASE, n=n, results=results, by_regime=regimes,
                paired_new_minus_reference=differences, original_h0=change_old, new_h0=change_new,
                original_scorer_interventions=inputs_old, new_scorer_interventions=inputs_new,
                changed_top1_against_new=pick_change, candidates_in_oracle=env.count,
                matched_blind_same_snapshot=True, permuted_action_stage0_exact=unchanged_early), arrays

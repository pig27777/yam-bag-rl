"""Paired simulator evaluations with common candidate pools and replay snapshots."""

import numpy as np
import torch

from ..envs.surrogate_env import VectorSurrogate
from ..envs.surrogate_learning import score_batches
from ..envs.surrogate_run import REGIMES, _paired_bootstrap
from .rollouts import intervention, policy_try, statistics

TEST_SEED = 126317
TEST_BASE = 9_120_000


@torch.no_grad()
def pretrained_top1(env, scorers):
    """Measure independent scorers under one fixed safe Try before optimizing PPO."""
    seed, base_id = 37411, 740_000
    seq, candidates, _ = policy_try(env, seed, base_id, None, training=False,
                                     deterministic=True, kind="fixed")
    snap = env.snapshot_try()
    results, outcomes = {}, {}
    for profile, scorer in scorers.items():
        picks = scorer(seq, candidates).argmax(1)
        env.restore_try(snap)
        audit = env._execute(picks)
        results[profile] = statistics(audit)
        outcomes[profile] = tuple(t.cpu().numpy() for t in
                                  (audit["task_success"], audit["physics_validity"], audit["regime"]))
    y, valid, regime = outcomes["informed"]
    other, other_valid, _ = outcomes["vision"]
    paired = _paired_bootstrap(y, other, regime, valid.astype(bool) & other_valid.astype(bool))
    return dict(n=env.worlds, seed=seed, base_id=base_id, fixed_try=True,
                results=results, paired_informed_vs_blind=paired)


@torch.no_grad()
def paired_publish(env, actor, incumbent, proposed, seed, base_id):
    seq, candidates, _ = policy_try(env, seed, base_id, actor, training=False, deterministic=True)
    snap = env.snapshot_try()
    old = incumbent(seq, candidates).argmax(1)
    new = proposed(seq, candidates).argmax(1)
    a = env._execute(old)
    env.restore_try(snap)
    b = env._execute(new)
    common = a["physics_validity"].bool() & b["physics_validity"].bool()
    return dict(common=int(common.sum()), old_success=int(a["task_success"][common].sum()),
                proposed_success=int(b["task_success"][common].sum()), index_changes=int((old != new).sum()),
                old_invalid=int((~a["physics_validity"].bool()).sum()),
                proposed_invalid=int((~b["physics_validity"].bool()).sum()))


def v3_baselines(n, device, v3_actor, v3_scorers, best):
    env = VectorSurrogate(n, device=device)
    public = env.reset(TEST_SEED, TEST_BASE)
    env.try_batch(np.zeros((n, 13), np.float32), skip=np.ones(n, np.int32))
    fixed = env.grasp_batch(np.full(n, best, np.int32))
    public = env.reset(TEST_SEED, TEST_BASE)
    commands = v3_actor.sample(public, deterministic=True)[1]
    tried = env.try_batch(commands)
    chosen = score_batches(v3_scorers["informed"], public, commands, tried).argmax(1)
    learned = env.grasp_batch(chosen)
    return fixed, learned


@torch.no_grad()
def held_out(env, policies, scorers, v3_actor, v3_scorers):
    n = env.worlds
    fixed, v3 = v3_baselines(n, env.device, v3_actor, v3_scorers, env.best_fixed)
    outcomes, choices, results = {}, {}, {}
    best, v3_name = "Best Fixed Grasp", "V3 Open-loop Try + Informed"
    main = "V4 Closed-loop Try + History"
    blind = "Matched Blind"
    vision = "V4 Closed-loop Try + Vision Only"
    without = "V4 Closed-loop Try without Effort"
    no_pixels = "V4 Camera Geometry + History"
    same_try_fixed = "V4 Matched Fixed Candidate"
    no_try = "Vision-Only No Try"
    fixed_try = "V4 Fixed Try + History"
    oracle = "Privileged Oracle"
    for name, result in ((best, fixed), (v3_name, v3)):
        outcomes[name] = (result.success, result.valid, result.regime)
        results[name] = dict(n=n, valid=int(result.valid.sum()), successes=int(result.success.sum()),
                             bin_success=float(result.success[result.valid].mean()),
                             diagnostic_contact=float(result.audit["probe_contact"][result.valid].mean()),
                             safe_stop=float((result.audit["probe_unloaded"][result.valid] != 0).mean()),
                             invalid_rate=float((~result.valid).mean()))

    seq, candidates, _ = policy_try(env, TEST_SEED, TEST_BASE, policies["informed"],
                                     training=False, deterministic=True)
    changes = intervention(policies["informed"], seq)
    snap = env.snapshot_try()

    def add_result(name, procedure):
        results[name] = statistics(procedure)
        outcomes[name] = (procedure["task_success"].bool().cpu().numpy(),
                          procedure["physics_validity"].bool().cpu().numpy(),
                          procedure["regime"].cpu().numpy())

    for name, profile in ((main, "informed"), (blind, "vision"), ("Matched Without Effort", "without_effort")):
        picks = scorers[profile](seq, candidates).argmax(1)
        choices[name] = picks.cpu().numpy()
        env.restore_try(snap)
        add_result(name, env._execute(picks))
    env.restore_try(snap)
    add_result(same_try_fixed, env._execute(torch.full((n,), env.best_fixed, device=env.torch_device)))
    difference = candidates[torch.arange(n, device=candidates.device), torch.tensor(choices[main], device=candidates.device), :3]
    other = candidates[torch.arange(n, device=candidates.device), torch.tensor(choices[blind], device=candidates.device), :3]
    changes["informed_vs_blind_index_change_rate"] = float((choices[main] != choices[blind]).mean())
    changes["informed_vs_blind_mean_position_delta_m"] = float((difference-other).norm(dim=1).mean())
    # Oracle physically executes the same inventory, from the same Try snapshot.
    success = torch.zeros(n, dtype=torch.bool, device=env.torch_device)
    valid = torch.zeros_like(success)
    for i in range(env.count):
        env.restore_try(snap)
        row = env._execute(torch.full((n,), i, device=env.torch_device))
        success |= row["task_success"].bool()
        valid |= row["physics_validity"].bool()
    outcomes[oracle] = (success.cpu().numpy(), valid.cpu().numpy(), row["regime"].cpu().numpy())
    results[oracle] = dict(n=n, successes=int(success.sum()), valid=int(valid.sum()),
                           bin_success=float(success.sum()/valid.sum()), invalid_rate=float((~valid).float().mean()))

    comparisons = [(vision, "vision", None), (without, "without_effort", None),
                   (no_try, "vision", "no_try"), (fixed_try, "informed", "fixed")]
    if "geometry_history" in policies:
        comparisons.append((no_pixels, "geometry_history", None))
    for name, profile, kind in comparisons:
        seq, candidates, _ = policy_try(env, TEST_SEED, TEST_BASE, policies[profile] if kind is None else None,
                                         training=False, deterministic=True, kind=kind)
        pick = scorers[profile](seq, candidates).argmax(1)
        choices[name] = pick.cpu().numpy()
        add_result(name, env._execute(pick))

    paired = {}
    for name in (best, v3_name, blind, "Matched Without Effort", same_try_fixed,
                 *(item[0] for item in comparisons)):
        a, va, regime = outcomes[main]
        b, vb, other_regime = outcomes[name]
        if not np.array_equal(regime, other_regime):
            raise RuntimeError("Held-out regime ordering differs")
        paired[name] = _paired_bootstrap(a, b, regime, va & vb)
    regimes = {}
    for name, (y, ok, regimes_i) in outcomes.items():
        regimes[name] = {}
        for i, tag in enumerate(REGIMES):
            mask = (regimes_i == i) & ok
            regimes[name][tag] = dict(valid=int(mask.sum()), successes=int(y[mask].sum()),
                                      rate=float(y[mask].mean()) if mask.any() else None)
    results["Best Fixed Grasp"]["legacy_candidate_index"] = env.best_fixed
    cases = {"regime": outcomes[main][2], "groups": np.array(list(outcomes)),
             "success": np.stack([row[0] for row in outcomes.values()]),
             "valid": np.stack([row[1] for row in outcomes.values()])}
    cases.update({f"choice_{i}": picks for i, picks in enumerate(choices.values())})
    report = dict(n=n, seed=TEST_SEED, initial_id_base=TEST_BASE, results=results, regime=regimes,
                  paired_against_v4_informed=paired, adaptation=changes, oracle_candidates=env.count,
                  matched_blind_same_state_images_commands_candidates=True, separate_probe_ablation_actors=True,
                  choice_array_groups=list(choices))
    return report, cases

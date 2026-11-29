import dataclasses

import pytest
import torch

from yam_bag_rl.policy_v4.models import Actor, GraspScorer, Sequence, gaussian_kl, log_prob
from yam_bag_rl.policy_v4.rollouts import intervention
from yam_bag_rl.policy_v4.training import Rows, group_split, reward_terms
from yam_bag_rl.policy_v4.vision import Camera


@pytest.fixture
def sequence():
    rng = torch.Generator().manual_seed(583)
    n = 4
    return Sequence(
        torch.randint(0, 256, (n, 3, 4, 128, 128), generator=rng, dtype=torch.uint8),
        torch.randn((n, 77, 62), generator=rng),
        torch.ones(n, 77, dtype=torch.bool),
        torch.arange(77).div(18, rounding_mode="floor").expand(n, -1),
        (.04 * torch.arange(77)).expand(n, -1),
        torch.randn((n, 3, 62), generator=rng),
        torch.randn((n, 2, 13), generator=rng).tanh())


def test_stage_two_uses_past_but_never_future(sequence):
    actor = Actor().eval()
    with torch.no_grad():
        evidence = intervention(actor, sequence)
    assert evidence["future_input_effect_max"] == 0.
    assert evidence["replace_v1_with_v0_mean_stage2_target_delta_m"] > 0.
    assert evidence["permute_h0_mean_stage2_target_delta_m"] > 0.


@pytest.mark.parametrize("mode", ["concat", "film"])
def test_candidate_scores_do_not_depend_on_other_candidates(sequence, mode):
    scorer = GraspScorer("informed", mode).eval()
    candidates = torch.rand(len(sequence.images), 8, 11)
    permutation = torch.tensor([6, 2, 5, 7, 0, 1, 3, 4])
    mask = torch.ones(candidates.shape[:2], dtype=torch.bool)
    mask[:, 0] = False
    with torch.no_grad():
        full = scorer(sequence, candidates, mask)
        permuted = scorer(sequence, candidates[:, permutation], mask[:, permutation])
        alone = scorer(sequence, candidates[:, 2:3])
    assert torch.isneginf(full[:, 0]).all()
    torch.testing.assert_close(permuted[:, permutation.argsort()], full)
    torch.testing.assert_close(alone[:, 0], full[:, 2])


@pytest.mark.parametrize("profile", ["vision", "without_effort"])
def test_ablation_never_reads_excluded_history(sequence, profile):
    altered = dataclasses.replace(sequence, history=sequence.history.clone(), current=sequence.current.clone())
    fields = slice(None) if profile == "vision" else [*range(24, 36), 38]
    altered.history[..., fields] += 3.
    altered.current[..., fields] -= 7.
    actor, scorer = Actor(profile).eval(), GraspScorer(profile).eval()
    candidates = torch.rand(len(sequence.images), 4, 11)
    with torch.no_grad():
        torch.testing.assert_close(actor.sequence(sequence)[0], actor.sequence(altered)[0], rtol=0., atol=0.)
        torch.testing.assert_close(scorer(sequence, candidates), scorer(altered, candidates), rtol=0., atol=0.)


def test_masked_tanh_likelihood_and_kl_ignore_disabled_dimensions():
    mean = torch.zeros(2, 3, requires_grad=True)
    raw = torch.tensor([[1., 20., .2], [-1., -20., -.3]])
    mask = torch.tensor([[True, False, True], [True, False, False]])
    old_scales = torch.zeros_like(mean)
    alternate = torch.where(mask, mean.detach(), 13.)
    torch.testing.assert_close(log_prob(mean, old_scales, raw, mask),
                               log_prob(alternate, old_scales, raw+15.*~mask, mask))
    assert gaussian_kl(alternate, old_scales, mean, old_scales, mask).eq(0).all()
    log_prob(mean, old_scales, raw, mask).sum().backward()
    assert mean.grad[~mask].eq(0).all()


def test_group_split_and_branch_padding_do_not_create_labels(sequence):
    candidates = torch.rand(4, 3, 11)
    batch = Rows(sequence, candidates, torch.zeros(4, 1, dtype=torch.long),
                 torch.ones(4, 1, dtype=torch.bool), torch.ones(4, 1, dtype=torch.bool), torch.arange(4))
    reshaped = dataclasses.replace(batch, groups=2+torch.arange(4), choices=torch.tensor([[0, 1]]*4),
                                   valid=torch.ones(4, 2, dtype=torch.bool), success=torch.zeros(4, 2, dtype=torch.bool))
    combined = Rows.join([batch, reshaped])
    assert (~combined.valid[:4, 1]).all()
    parts = group_split(combined, 24, (.5, .8))
    groups = [set(x.groups.tolist()) for x in parts]
    assert all(not groups[a] & groups[b] for a, b in ((0, 1), (0, 2), (1, 2)))
    assert sum(int(x.valid.sum()) for x in parts) == 12


def test_reward_invariant_to_safe_contact_and_protective_unload():
    audit = {"physics_validity": torch.tensor([1, 1, 1, 0]), "task_success": torch.tensor([1, 1, 0, 0]),
             "probe_cutoff": torch.tensor([0, 1, 2, 0]), "rigid_collision": torch.zeros(4),
             "probe_contact": torch.tensor([0, 1, 1, 0])}
    values, valid, unsafe, costs = reward_terms(audit, .10)
    torch.testing.assert_close(values.sum(1), torch.tensor([.98, .98, -.12, -.02]))
    torch.testing.assert_close(costs.sum(), torch.tensor(.02))
    assert valid.tolist() == [True, True, True, False]
    assert unsafe.tolist() == [False, False, True, False]


def test_camera_calibration_loads_with_weights_only(tmp_path):
    calibration = Camera.calibration()
    path = tmp_path / "calibration.pt"
    torch.save(calibration, path)
    assert torch.load(path, weights_only=True) == calibration

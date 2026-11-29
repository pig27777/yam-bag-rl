"""Regression tests for causal H0 and within-snapshot ranking."""

from dataclasses import replace

import torch

from yam_bag_rl.policy_v4.environment import FIRST_FRAMES
from yam_bag_rl.policy_v4.models import Sequence
from yam_bag_rl.policy_v4_iter.history import InteractionActor, RankedScorer, interaction
from yam_bag_rl.policy_v4_iter.ranking import losses, ordered_pairs
from yam_bag_rl.policy_v4_iter.validation import shuffle_history


def sensor_sequence():
    phases = torch.tensor([0]*8 + [1]*18 + [2]*13 + [3]*13 + [4]*25).repeat(3, 1)
    history = torch.zeros(3, 77, 62)
    history[0, 31, 30] = .6
    history[0, 31, 18] = .05
    history[1, 32, 30] = -.9
    history[1, 32, 18] = .05
    history[1, 32, 50] = -.018
    return Sequence(torch.zeros(3, 3, 4, 128, 128, dtype=torch.uint8), history,
                    torch.ones(3, 77, dtype=torch.bool), phases,
                    (torch.arange(77)*.04)[None].expand(3, -1),
                    torch.zeros(3, 3, 62), torch.zeros(3, 2, 13))


def test_interaction_keeps_signed_transients_and_ignores_future():
    seq = sensor_sequence()
    obs = seq.at(1)
    features = interaction(obs)
    assert features.shape == (3, 22)
    assert features[0, 0] > 0 and features[1, 0] < 0
    assert features[0, -1] == 1 and features[2, -1] == 0
    future_only = seq.history.clone()
    future_only[:, FIRST_FRAMES:, 30] = 100.
    altered = replace(seq, history=future_only)
    torch.testing.assert_close(interaction(altered.at(2)), features, rtol=0., atol=0.)


def test_actor_h0_perturbation_does_not_change_first_action():
    torch.manual_seed(414)
    seq = sensor_sequence()
    actor = InteractionActor().eval()
    base = actor.sequence(seq)[0]
    permuted = actor.sequence(shuffle_history(seq))[0]
    torch.testing.assert_close(base[:, 0], permuted[:, 0], rtol=0., atol=0.)
    assert (base[:, 1, 9:12]-permuted[:, 1, 9:12]).abs().max() > .002


def test_rank_order_stays_within_snapshot_and_ignores_missing_outcomes():
    logits = torch.tensor([[.7, .1, 5.], [.1, .4, -5.], [.1, .2, .3]], requires_grad=True)
    labels = torch.tensor([[1, 0, 0], [0, 1, 1], [1, 1, 1]], dtype=torch.bool)
    valid = torch.tensor([[1, 1, 0], [1, 1, 0], [1, 1, 1]], dtype=torch.bool)
    torch.testing.assert_close(ordered_pairs(logits, labels, valid), torch.tensor([.6, .3]))
    _, rank = losses(logits, labels, valid)
    rank.backward()
    assert logits.grad[0, 0] < 0 and logits.grad[0, 1] > 0
    assert logits.grad[0, 2] == 0 and logits.grad[1, 2] == 0
    assert logits.grad[2].abs().sum() == 0


def test_blind_and_inactive_history_are_isolated():
    seq = sensor_sequence()
    choices = torch.rand(3, 5, 11)
    blind, informed = RankedScorer(False).eval(), RankedScorer(True).eval()
    net = informed.load_state_dict(blind.state_dict(), strict=False)
    assert not net.unexpected_keys
    with torch.no_grad():
        torch.testing.assert_close(blind(seq, choices), blind(shuffle_history(seq), choices), rtol=0., atol=0.)
        no_press = replace(seq, phase=torch.zeros_like(seq.phase))
        torch.testing.assert_close(informed(no_press, choices), blind(no_press, choices), rtol=0., atol=0.)
        perm = torch.tensor([3, 4, 0, 2, 1])
        torch.testing.assert_close(informed(seq, choices)[:, perm], informed(seq, choices[:, perm]))

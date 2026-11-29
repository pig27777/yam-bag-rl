"""Integration checks against live CUDA physics and ray-traced observations."""

import numpy as np
import pytest
import torch
import warp as wp

from yam_bag_rl.policy_v4.environment import ClosedLoopSurrogate, FIRST_FRAMES


@pytest.mark.skipif(not wp.is_cuda_available(), reason="Requires a CUDA Warp device")
def test_camera_is_render_only_and_matched_grasp_replays():
    with wp.ScopedDevice("cuda:0"):
        env = ClosedLoopSurrogate(8, learner="cpu", best_fixed=5)
        first = env.reset_policy(27415, 901_120)
        robot = env.yam.data.qpos.numpy()
        parcel = env.scene.state.numpy().copy()
        private = env.privileged()
        stable = env.camera.capture()
        env.scene.hidden.fill_(17.)
        torch.testing.assert_close(env.camera.capture(), stable, rtol=0., atol=0.)
        assert not torch.equal(env.privileged(), private)
        np.testing.assert_array_equal(env.yam.data.qpos.numpy(), robot)
        np.testing.assert_array_equal(env.scene.state.numpy(), parcel)
        assert env.model.nflex == 0 and env.camera.model.nflex == 1
        assert env.camera.model.flex_rgba[0, 3] == 1.
        assert first.image.shape == (8, 4, 128, 128)
        assert ((first.image[:, 3] > 0).sum((1, 2)) > 500).all()
        a = torch.zeros(8, 13)
        with pytest.raises(RuntimeError):
            env.finish_try(a)
        second = env.first(a)
        assert second.history.shape[1] == FIRST_FRAMES
        assert (second.timestamps[:, -1] > first.timestamps[:, -1]).all()
        assert not torch.equal(first.image, second.image)
        latest, candidates = env.finish_try(a)
        assert latest.history.shape == (8, 77, 62)
        assert torch.equal(second.history, latest.history[:, :FIRST_FRAMES])
        assert candidates.shape == (8, 24, 11)
        state = env.snapshot_try()
        picks = torch.full((8,), 5, dtype=torch.int32)
        a1 = env.execute(picks)
        env.restore_try(state)
        a2 = env.execute(picks)
        for name in a1:
            torch.testing.assert_close(a1[name], a2[name], atol=0., rtol=0.)

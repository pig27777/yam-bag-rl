"""Appearance independence, visible geometry and CUDA camera gradients."""

import numpy as np
import torch
import warp as wp

from yam_bag_rl.envs.surrogate_v5 import V5Environment
from yam_bag_rl.policy_v4.vision import model_skin
from yam_bag_rl.policy_v5.phase_b import independence, top_error, vision_gradient
from yam_bag_rl.policy_v5.vision import AbcCameras


def test_appearance_is_independent_of_hidden_regime():
    with wp.ScopedDevice("cuda:0"):
        report = independence("cuda:0")
    assert report["status"] == "PASS", report["checks"]
    assert report["per_regime"] == 16384 and 32 <= report["pool_size"] <= 64
    assert not report["physical_labels_argument"]


def test_degraded_camera_geometry_and_dual_view_gradients():
    with wp.ScopedDevice("cuda:0"), torch.cuda.stream(wp.stream_to_torch(wp.get_stream("cuda:0"))):
        fit = top_error("cuda:0",128)
        grad = vision_gradient("cuda:0")
    assert fit["status"] == "PASS", fit
    assert grad["status"] == "PASS", grad
    assert min(grad["per_camera_input_grad_l1"]) > 0.
    assert min(grad["top_bag_pixels"],grad["wrist_bag_pixels"]) > 0


def test_offline_skin_has_no_access_to_top_observations():
    device = "cuda:0"
    with wp.ScopedDevice(device), torch.cuda.stream(wp.stream_to_torch(wp.get_stream(device))):
        env = V5Environment(4,device,visual_dr=True,use_visual_cnn=True)
        start = env.reset_policy(44803,2_637_000)
        offline = AbcCameras(env,appearance=env.appearance,close_range=True)
        vertices = model_skin()[0]
        wp.copy(offline.d.flexvert_xpos,wp.array(np.tile(vertices[None,:,:],(4,1,1))+4.,
                                                dtype=wp.vec3,device=device))
        offline.render()
        again = env.boundary(start.history.shape[1])
        assert env.top_geometry.camera.d.flexvert_xpos.ptr != offline.d.flexvert_xpos.ptr
        torch.testing.assert_close(start.geometry,again.geometry,atol=0,rtol=0)
        torch.testing.assert_close(start.pixels,again.pixels,atol=0,rtol=0)

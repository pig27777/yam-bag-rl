"""Gates for physically finite contacts and deployable effort taring."""

import numpy as np
import torch
import warp as wp

from yam_bag_rl.policy_v5.bag_skin import PadBoxes, table_clearance
from yam_bag_rl.policy_v5.effort_zero import zero_effort
from yam_bag_rl.policy_v5.penetration_audit import penetration


def test_pad_table_and_basket_contact_depth():
    with wp.ScopedDevice("cuda:0"), torch.cuda.stream(wp.stream_to_torch(wp.get_stream("cuda:0"))):
        report = penetration("cuda:0")
    assert report["worlds"] == report["physics_valid"] == 64
    assert report["lift_over_125_mm"] > 0 and report["basket_deposits"] > 0
    assert report["status"] == "PASS", report["measurements"]
    assert report["under_rim_wall_crossings"] == 0


def test_pad_box_and_floor_projection():
    boxes = PadBoxes(np.array([[0.,0.,.004]]), np.eye(3)[None], np.array([[.0072,.0017,.0082]]))
    vertices = np.array([[0.,0.,.005],[.010,0.,.005],[0.,.010,-.002]])
    assert boxes.penetration(vertices) > .001
    pushed = table_clearance(vertices+boxes.displacement(vertices,.00015))
    assert boxes.penetration(pushed) == 0.
    assert np.all(pushed[:,2] >= 0.)
    triangle = np.array([[-.020,0.,.005],[.020,0.,.005],[0.,.02,.005]])
    ids, delta = next(boxes.separate_faces(triangle,np.array([[0,1,2]]),.0001))
    assert boxes.penetration(triangle) == 0.
    assert not tuple(boxes.separate_faces(triangle+delta[0],ids,0.))


def test_tare_uses_only_valid_stationary_precontact_effort():
    history = torch.zeros((1,5,62))
    history[0,:,29] = torch.tensor([.10,.12,.70,5.,.92])
    history[0,2,8] = .40
    history[0,:,38] = .60
    phase = torch.tensor([[0,0,0,0,2]])
    valid = torch.tensor([[True,True,True,False,True]])
    present = torch.tensor([[True,True,True,True,True,True,False]])
    result = zero_effort(history,valid,phase,present)
    torch.testing.assert_close(result[0,4,29],torch.tensor(.81))
    assert not result[...,38].any()
    assert torch.equal(result[...,6:12],history[...,6:12])

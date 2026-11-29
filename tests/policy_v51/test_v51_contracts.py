"""V5.1 deployable contracts and counterfactual supervision."""

from dataclasses import replace

import pytest
import torch

from yam_bag_rl.envs.surrogate_v5 import Boundary
from yam_bag_rl.policy_v51.effort import MaskedHistory, mask_observation, sample_masks, telemetry_mask
from yam_bag_rl.policy_v51.environment import sweep_limits
from yam_bag_rl.policy_v51.training import pairwise, plan_coverage


def test_structured_dropout_is_reproducible_and_fails_closed():
    config = dict(complete=.6,partial=.2,episode=.15,macro=.05,channel_probability=.2)
    n = 20_000
    a = sample_masks(n,"cpu",481,config,"mixed")
    b = sample_masks(n,"cpu",481,config,"mixed")
    assert all(torch.equal(x,y) for x,y in zip(a,b,strict=True))
    mode,prob,missing,macro = a
    assert torch.allclose(mode.bincount().float()/n,torch.tensor([.6,.2,.15,.05]),atol=.014)
    assert torch.all((missing.sum(1)>0)&(missing.sum(1)<7))
    phase = torch.arange(5).expand(n,-1)
    enabled = telemetry_mask(phase,mode,missing,macro,torch.ones((n,7),dtype=torch.bool))
    assert enabled[mode==0].all()
    assert not enabled[mode==2].any()
    assert (~enabled[mode==3]).all(-1).sum(1).eq(2).all()
    assert torch.all((prob>0.)&(prob<=1.))
    assert prob[mode==3].unique().item() == pytest.approx(.025)


def test_gate_and_tau_res_have_no_masked_effort_leak():
    torch.manual_seed(172)
    encoder = MaskedHistory()
    f = 16
    raw = torch.randn(4,f,62)
    frames = torch.ones((4,f),dtype=torch.bool)
    flags = torch.ones((4,f,7),dtype=torch.bool)
    flags[0] = False
    flags[1,:,:3] = False
    obs = Boundary(torch.zeros(4,12),raw,frames,torch.zeros(4,f),torch.zeros(4,f),raw[:,-1],flags,None)
    obs = mask_observation(obs,flags)
    assert not obs.history[0,:,24:36].any()
    assert not obs.current[0,38]
    corrupt = obs.history.clone()
    corrupt[0,:,24:36] = 1234
    corrupt[0,:,38] = 712
    corrupt[1,:,24:27] = 345
    corrupt[1,:,30:33] = 678
    changed = replace(obs,history=corrupt)
    assert torch.equal(encoder(changed),encoder(obs))
    kinetic, _, _, residual = encoder.views(obs)
    assert torch.count_nonzero(residual[0]) == 0
    assert torch.equal(encoder(obs)[0],kinetic[0])


def test_coverage_ranking_only_uses_executed_discordant_pairs():
    scores = torch.tensor([[3.,1.,-1000.,10.],[5.,4.,3.,2.]],requires_grad=True)
    labels = torch.tensor([[1.,0.,1.,0.],[1.,1.,0.,0.]])
    mask = torch.tensor([[True,True,False,False],[True,True,False,False]])
    rank,accuracy = pairwise(scores,labels,mask)
    assert rank.item() == pytest.approx(torch.nn.functional.softplus(torch.tensor(-2.)).item())
    assert accuracy.item() == 1.
    rank.backward()
    assert scores.grad[0,0] < 0 and scores.grad[0,1] > 0
    assert torch.count_nonzero(scores.grad[~mask]) == 0
    assert torch.count_nonzero(scores.grad[1]) == 0


def test_coverage_keeps_unique_legal_and_explicit_abstentions():
    legal = torch.tensor([[False,False,True,True,False],[False]*5])
    picked = plan_coverage(legal,torch.tensor([3,2,1,2,0]),torch.zeros(2,5),
                           torch.Generator().manual_seed(45),0)
    assert set(picked[0].tolist()) == {-1,2,3}
    assert (picked[1]==-1).all()


def test_sweep_scales_from_observed_bag_but_caps_fixed_tool_motion():
    g = torch.zeros(3,12)
    g[:,9:11] = torch.tensor([[.080,.060],[.110,.083],[.180,.130]])
    cap = sweep_limits(g,dict(length_fraction=.27,width_fraction=.16,max_axis_m=.060,max_cross_m=.025))
    expected = torch.tensor([[.0432,.0192],[.0594,.025],[.060,.025]])
    assert torch.allclose(cap,expected,rtol=0,atol=1.e-6)


def test_closure_remains_at_measured_height_on_blocked_descent():
    import numpy as np
    import warp as wp

    from yam_bag_rl.envs.surrogate_control import Motion
    from yam_bag_rl.policy_v51.sweep_control import ease_closure
    from yam_bag_rl.robot.yam_warp_kernels import Geometry

    robot = Geometry()
    robot.pos = wp.array(np.arange(8,dtype=np.int32),dtype=int,device="cpu")
    robot.max_gap = .086
    robot.site = 0
    qpos = wp.array(np.array([[0.,0.,0.,0.,0.,0.,.037,.037]],np.float32),dtype=float,device="cpu")
    site = wp.array(np.array([[[.02,-.21,.032]]],np.float32),dtype=wp.vec3,device="cpu")
    cmd = Motion()
    unload = np.zeros((1,7),np.float32)
    unload[0,6] = .004
    cmd.unload = wp.array(unload,dtype=float,device="cpu")
    cmd.target_position = wp.array(np.array([[.02,-.21,.018]],np.float32),dtype=wp.vec3,device="cpu")
    gap = wp.zeros(1,dtype=wp.vec2,device="cpu")
    wp.launch(ease_closure,1,[cmd,robot,qpos,site,gap,0,11,.002],device="cpu")
    assert cmd.target_position.numpy()[0,2] == pytest.approx(.030)
    assert .070 < cmd.unload.numpy()[0,6] < .074
    wp.launch(ease_closure,1,[cmd,robot,qpos,site,gap,10,11,.002],device="cpu")
    assert cmd.unload.numpy()[0,6] == pytest.approx(.004)

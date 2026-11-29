"""Finite grip, gravity-dominated suspension, and render-only material binding."""
from dataclasses import fields

import numpy as np
import pytest
import torch
import warp as wp

from yam_bag_rl.envs.surrogate_kernels import DT, Mat43, RopeInput, RopeResult
from yam_bag_rl.envs.surrogate_scene import World
from yam_bag_rl.envs.surrogate_v5 import V5Environment
from yam_bag_rl.envs.surrogate_v5_hang import MAX_SLIDE_M_S, Neck, tension
from yam_bag_rl.policy_v5.bag_physics_audit import AuditMemory, CASES, POINTS, benchmark, drag_diagnosis, replay
from yam_bag_rl.policy_v5.vision import AbcCameras

wp.set_module_options({"enable_backward": False})


@pytest.fixture(scope="module")
def device():
    assert torch.cuda.is_available(), "Use the project CUDA Torch environment"
    with wp.ScopedDevice("cuda:0"), torch.cuda.stream(wp.stream_to_torch(wp.get_stream("cuda:0"))):
        yield "cuda:0"


@pytest.fixture(scope="module")
def cases(device):
    return {case[0]: replay(device,case)[0] for case in CASES}


@wp.kernel
def check_tension(values: wp.array2d[float]):
    steps = wp.tid()
    world = World()
    world.blocks.position = Mat43(-.04,-.03,0.,.04,-.03,0.,-.04,.03,0.,.04,.03,0.)
    world.payload.inv_mass = wp.vec4(10.)
    world.ropes.stiffness = 4100.
    world.ropes.damping = 5.5
    world.ropes.release_normal = .1
    world.ropes.friction = wp.vec2(.50)
    world.ropes.slip_coefficient = .015
    world.slip_limit = 1.
    neck = Neck()
    neck.weights = wp.vec4(.5,0.,0.,.5)
    neck.rest = wp.vec2(.001)
    world.grip.contacts[0,0] = .00070
    world.grip.contacts[0,1] = 1.
    result = RopeResult()
    x = RopeInput()
    x.normal = wp.vec2(1.)
    jaw = wp.vec3(.014,0.,.014)
    speed = wp.vec3()
    if steps == 0:
        jaw = wp.vec3(0.,0.,.0005)
        speed = wp.vec3(0.,0.,1.)
    for _ in range(wp.max(1,steps)):
        result.state = world.grip
        neck, result, loads = tension(world,neck,x,result,jaw,speed)
        world.grip = result.state
    values[steps,0] = result.tension[0]
    values[steps,1] = neck.travel[0]
    values[steps,2] = result.state.contacts[0,1]
    values[steps,3] = float(result.state.slipped[0])
    values[steps,4] = neck.lower[0]


def test_gravity_hang_alignment(cases):
    for result in cases.values():
        summary = result["summary"]
        frame = result["keyframes"]["Hold 1.0 s"]
        jaw_z = frame["model_pad_mid_world_m"][2]
        assert summary["invalid_frames"] == 0
        assert summary["min_captured"] == 2 and frame["clearance_m"] > .060
        assert frame["center_of_mass_world_m"][2] < jaw_z
        assert frame["far_bottom_z_m"] < jaw_z
        assert frame["gravity_angle_deg"] <= 12.
        assert summary["swing_ratio"] < .80 and summary["swing_late_deg"] < 18.


def test_wrist_zero_gap_and_material_anchor_lock(cases,device):
    for result in cases.values():
        summary = result["summary"]
        assert summary["drawn_film_mm"] == 0.
        assert summary["material_drift_mm"] <= 2.
        assert summary["model_pad_max_gap_mm"] <= 4.
        assert summary["anchor_vertex_count"] == 1
    out = wp.empty((10,5),dtype=float,device=device)
    wp.launch(check_tension,10,[out],device=device)
    force,slide,held,slipped,offset = out.numpy().T
    assert force[0] == 0. and held[0] == 1.
    assert 0. < force[1] <= .50 and held[1] == 1.
    assert np.all((0. <= force)&(force <= .50))
    assert np.all((np.diff(slide) >= 0.) & (np.diff(slide) <= DT*MAX_SLIDE_M_S+1.e-8))
    assert np.all((np.diff(offset) >= 0.) & (np.diff(offset) <= DT*MAX_SLIDE_M_S+1.e-8))
    assert force[-1] == held[-1] == 0. and slipped[-1] == 1.


def test_lbs_skin_stretch_and_fold_integrity(cases,device):
    for result in cases.values():
        summary = result["summary"]
        assert summary["skin_max_offset_mm"] <= 20.
        assert summary["skin_max_edge_growth_percent"] <= 8.
        assert summary["skin_flips"] == 0
        assert result["keyframes"]["Lift"]["lbs_span_mm"] > 1.
        assert max(result["keyframes"]["Lift"]["fold_angles_deg"]) > 2.
    assert max(cases["Loose eccentric"]["keyframes"]["Hold 1.0 s"]["fold_angles_deg"]) >= 12.

    env = V5Environment(1,device,rgb=True)
    diagnostic = AbcCameras(env)
    zero = torch.zeros((1,13),device=device)
    for step in (lambda: env.reset_policy(126317,9120000,no_try=True),
                 lambda: env.first(zero),lambda: env.finish_try(zero)[0]):
        observation = step()
        saved = {f.name: getattr(observation,f.name).clone() for f in fields(observation)}
        original = env.rgb.d.flexvert_xpos.numpy()
        assert env.rgb.d.flexvert_xpos.ptr != diagnostic.d.flexvert_xpos.ptr
        wp.copy(diagnostic.d.flexvert_xpos,
                wp.array((POINTS+[-.034,-.22,.08])[None],dtype=wp.vec3,device=device))
        diagnostic.render()
        np.testing.assert_array_equal(original,env.rgb.d.flexvert_xpos.numpy())
        repeat = env.boundary(observation.history.shape[1])
        assert all(torch.equal(value,getattr(repeat,name)) for name,value in saved.items())


def test_no_fake_pinch_and_drag_slack_retention(device):
    outcome = drag_diagnosis(device)
    assert outcome["flat_worlds"] == 16 and outcome["fake_pinches"] == 0
    assert 3. <= outcome["leading_side_mean_mm"] <= 8.
    assert outcome["flat_mean_max_retained_mm"] >= 3.
    assert np.ptp(outcome["flat_retained_each_mm"]) > 1.


def test_2048_world_throughput(device,tmp_path):
    with AuditMemory(device,tmp_path) as memory:
        memory.phase = "2048 worlds"
        data = benchmark(device)
        assert data["worlds"] == 2048 and min(data["valid"]) >= 2007
        assert data["world_substeps_per_second"] > 410_000.
    assert memory.peak_mib <= 26*1024

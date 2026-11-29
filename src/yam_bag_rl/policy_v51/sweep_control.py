"""Slew the existing Cartesian sweep command within its existing time budget."""

import warp as wp

from ..envs import surrogate_control as control
from ..envs.surrogate_env import PHASE_TICKS
from ..envs.surrogate_v5 import drag_target
from ..robot.yam_warp_kernels import Geometry, coordinates


@wp.kernel
def approach_target(motion: control.Motion, start: wp.array[wp.vec3], goal: wp.array[wp.vec3],
                    site: wp.array2d[wp.vec3], site_id: int, tick: int, ramp_ticks: int,
                    max_down: float):
    i = wp.tid()
    if tick == 0:
        start[i] = site[i, site_id]
        desired = motion.target_position[i]
        desired[2] = wp.max(desired[2], start[i][2]-max_down)
        goal[i] = desired
    u = wp.min(1., float(tick+1)/float(ramp_ticks))
    move = u*u*(3.-2.*u)
    motion.target_position[i] = start[i] + move*(goal[i]-start[i])


def phase(env, frames, action):
    if not hasattr(env, "_sweep_ramp"):
        env._sweep_ramp = tuple(wp.zeros(env.worlds,dtype=wp.vec3,device=env.device) for _ in range(2))
    env._prepare(control.SWEEP)
    env.assign(env.raw_actions, action)
    env._launch(drag_target,env.worlds,env.scene,env.motion,env.telemetry,env.raw_actions)
    settings = env.config["macro_one"]
    site = env.yam.data.site_xpos
    for tick in range(PHASE_TICKS[control.SWEEP]):
        env._launch(approach_target,env.worlds,env.motion,*env._sweep_ramp,site,env.yam.robot.site,
                    tick,settings["ramp_ticks"],settings["max_down_m"])
        wp.capture_launch(env.graph)
        env._launch(control.record_history,env.worlds,env.scene,env.motion,env.telemetry,frames+tick,env.dt)
        env.phase_position += 1
        env.macro_steps += env.worlds*20


@wp.kernel
def ease_closure(motion: control.Motion, robot: Geometry, qpos: wp.array2d[float],
                 site: wp.array2d[wp.vec3], jaw: wp.array[wp.vec2], tick: int,
                 ramp_ticks: int, max_down: float):
    i = wp.tid()
    if tick == 0:
        start_gap = wp.clamp(coordinates(qpos,robot.pos,i,6),0.,robot.max_gap)
        jaw[i] = wp.vec2(start_gap,motion.unload[i,6])
        # The descent has its own full interval. Keep its reached height if
        # tracking is blocked, avoiding further downward compression while
        # the two pads move toward each other.
        target = motion.target_position[i]
        target[2] = wp.max(target[2],site[i,robot.site][2]-max_down)
        motion.target_position[i] = target
    u = wp.min(1.,float(tick+1)/float(ramp_ticks))
    smooth = u*u*(3.-2.*u)
    motion.unload[i,6] = (1.-smooth)*jaw[i][0]+smooth*jaw[i][1]


def close_phase(env):
    if not hasattr(env,"_close_gaps"):
        env._close_gaps = wp.zeros(env.worlds,dtype=wp.vec2,device=env.device)
    robot = env.yam.robot
    motion = env.yam.data
    settings = env.config["domain"]
    env._prepare(control.GRASP_CLOSE)
    for tick in range(PHASE_TICKS[control.GRASP_CLOSE]):
        env._launch(ease_closure,env.worlds,env.motion,robot,motion.qpos,motion.site_xpos,
                    env._close_gaps,tick,settings["close_ramp_ticks"],settings["maximum_close_followthrough_m"])
        wp.capture_launch(env.graph)
        env.phase_position += 1
        env.macro_steps += env.worlds*20
        if env.video is not None and tick%4 == 0:
            env.video(control.GRASP_CLOSE)

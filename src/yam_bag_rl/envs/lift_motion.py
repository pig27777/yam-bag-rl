"""Cartesian S-curve for a measured start pose and a commanded waypoint."""

import warp as wp

from ..robot.yam_warp_kernels import Geometry
from .surrogate_control import LIFT, TRANSPORT, Motion
from .surrogate_scene import Scene

wp.set_module_options({"enable_backward": False})


@wp.struct
class Move:
    start: wp.vec3
    waypoint: wp.vec3
    start_rotation: wp.quat
    waypoint_rotation: wp.quat
    time: float
    duration: float


@wp.func
def progress(time: float, duration: float, ramp: float):
    """Integrate a smoothstep velocity ramp with a constant-speed middle."""
    when = wp.clamp(time, 0., duration)
    distance = duration - ramp
    if when < ramp:
        u = when / ramp
        return ramp * u*u*u * (1. - .5*u) / distance
    if when > duration - ramp:
        u = (duration - when) / ramp
        return 1. - ramp * u*u*u * (1. - .5*u) / distance
    return (when - .5*ramp) / distance


@wp.kernel
def start_move(motion: Motion, robot: Geometry, position: wp.array2d[wp.vec3],
               rotation: wp.array2d[wp.mat33], time: wp.array[float], duration: float,
               moves: wp.array[Move]):
    i = wp.tid()
    move = Move()
    move.start = position[i, robot.site]
    move.waypoint = motion.target_position[i]
    move.start_rotation = wp.quat_from_matrix(rotation[i, robot.site])
    move.waypoint_rotation = motion.target_rotation[i]
    move.time = time[i]
    move.duration = duration
    moves[i] = move


@wp.kernel
def follow_move(scene: Scene, motion: Motion, time: wp.array[float], moves: wp.array[Move]):
    i = wp.tid()
    phase = scene.stage[i]
    if phase == LIFT or phase == TRANSPORT:
        move = moves[i]
        u = progress(time[i] - move.time, move.duration, .30)
        motion.target_position[i] = wp.lerp(move.start, move.waypoint, u)
        motion.target_rotation[i] = wp.quat_slerp(move.start_rotation, move.waypoint_rotation, u)

"""Give Sweep extra actuator authority in the tangent plane of the table."""

import warp as wp

from ..envs.surrogate_control import SWEEP, Motion
from ..envs.surrogate_scene import Scene
from ..robot.yam_warp_kernels import Actuators, Commands, Geometry, Vec6


@wp.func
def unit(v: Vec6):
    return v / wp.max(wp.sqrt(wp.dot(v, v)), 1.e-8)


@wp.kernel(enable_backward=False)
def limit_sweep(scene: Scene, motion: Motion, robot: Geometry, actuators: Actuators,
                cmds: Commands, qpos: wp.array2d[float], qvel: wp.array2d[float],
                sites: wp.array2d[wp.vec3], anchors: wp.array2d[wp.vec3], axes: wp.array2d[wp.vec3],
                normal_limit: float, tangent_limit: float,
                diagnostics: wp.array2d[float]):
    world = wp.tid()
    if (scene.stage[world] != SWEEP or motion.skip_try[world] != 0
            or scene.audits[world].cutoff != 0 or scene.audits[world].invalid != 0):
        return

    point = sites[world, robot.site]
    x, y, z = Vec6(), Vec6(), Vec6()
    base, residual = Vec6(), Vec6()
    upper, lower = Vec6(), Vec6()
    for j in range(6):
        joint = robot.joints[j]
        jac = wp.cross(axes[world, joint], point - anchors[world, joint])
        x[j] = jac[0]
        y[j] = jac[1]
        z[j] = jac[2]
        motor = actuators.tuning[world, j]
        q = qpos[world, robot.pos[j]]
        damping = motor.kd * qvel[world, robot.dof[j]]
        request = motor.kp * (cmds.target[world, j] - q) - damping
        lo = motor.kp * (robot.lower[j] - q) - damping
        hi = motor.kp * (robot.upper[j] - q) - damping
        base[j] = wp.clamp(wp.clamp(request, -normal_limit, normal_limit), lo, hi)
        lower[j] = wp.min(base[j], wp.max(-tangent_limit, lo))
        upper[j] = wp.max(base[j], wp.min(tangent_limit, hi))
        residual[j] = request - base[j]

    # Only the clipped excess projected into the horizontal task-space span
    # can exceed the legacy cap. Orthogonalize it to the table-normal row.
    normal = unit(z)
    tangent_x = unit(x - normal * wp.dot(x, normal))
    tangent_y = unit(y - normal * wp.dot(y, normal) - tangent_x * wp.dot(y, tangent_x))
    extra = tangent_x * wp.dot(residual, tangent_x) + tangent_y * wp.dot(residual, tangent_y)
    if wp.dot(z, z) < 1.e-8:
        extra = Vec6()
    # Joint travel and motor effort constrain the same scalar multiplier so
    # clipping cannot put a normal component back into the extra command.
    scale = float(1.)
    for j in range(6):
        if extra[j] > 1.e-8:
            scale = wp.min(scale, (upper[j] - base[j]) / extra[j])
        elif extra[j] < -1.e-8:
            scale = wp.min(scale, (lower[j] - base[j]) / extra[j])
    delta = scale * extra
    for j in range(6):
        motor = actuators.tuning[world, j]
        q = qpos[world, robot.pos[j]]
        damping = motor.kd * qvel[world, robot.dof[j]]
        cmds.target[world, j] = q + (base[j] + delta[j] + damping) / motor.kp
    if diagnostics.shape[0] > 0:
        diagnostics[world, 0] = wp.max(diagnostics[world, 0], wp.sqrt(wp.dot(delta, delta)))
        diagnostics[world, 1] = wp.max(diagnostics[world, 1], wp.abs(wp.dot(normal, delta)))
        diagnostics[world, 2] += float(wp.dot(delta, delta) > 1.e-8)


@wp.func
def smoothstep(tick: int, duration: int):
    u = wp.clamp(float(tick) / float(duration), 0., 1.)
    return u*u*(3. - 2.*u)


@wp.kernel(enable_backward=False)
def sweep_target(motion: Motion, start: wp.array[wp.vec3], goal: wp.array[wp.vec3],
                 site: wp.array2d[wp.vec3], site_id: int, tick: int, preload: int,
                 ramp_ticks: int, max_down: float):
    world = wp.tid()
    if tick == 0:
        start[world] = site[world, site_id]
        desired = motion.target_position[world]
        desired[2] = wp.max(desired[2], start[world][2] - max_down)
        goal[world] = desired
    delta = goal[world] - start[world]
    tangent = smoothstep(tick + 1 - preload, ramp_ticks)
    normal = smoothstep(tick + 1, ramp_ticks)
    motion.target_position[world] = start[world] + wp.vec3(delta[0] * tangent, delta[1] * tangent, delta[2] * normal)

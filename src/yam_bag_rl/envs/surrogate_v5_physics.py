"""Continuous local pinch allowance and compliant traction for the V5 bag."""

import warp as wp

from ..robot.yam_warp_kernels import Actuators, Commands, Geometry
from .surrogate_control import GRASP_CLOSE, LIFT, PRESS, SWEEP
from .surrogate_kernels import (
    DT, EPS, ContactResult, Mat23, Mat24, Mat43, PayloadParameters, PayloadState, RopeInput,
    RopeResult, SurfaceResult, advance_payload, material_weights,
    normal_for, project_to_material, row2, row4, step_rope, surface_contact, surface_proximity, weighted,
)
from .surrogate_scene import Scene, World
from .surrogate_v5_contacts import Workcell, pad_contacts, resolve_support
from .surrogate_v5_hang import Neck, articulated_step, catch_neck, tension

wp.set_module_options({"enable_backward": False, "fuse_fp": False, "max_unroll": 4})
MIN_FOLD_M = .010


@wp.struct
class Film:
    center: wp.vec3
    half: wp.vec3
    yaw: float
    rim: wp.vec4
    plastic: wp.vec4
    last_jaw: wp.vec3
    neck: Neck
    axial_stiffness: float
    axial_damping: float
    slack: float
    angular_drag: float
    bending: float
    slide: float
    turn: float
    budget: float
    max_capture: int
    low_slack_close: int


@wp.func
def smooth(value: float):
    x = wp.clamp(value, 0., 1.)
    return x*x*(3.-2.*x)


@wp.func
def heading(positions: Mat43):
    a = .5*(row4(positions, 1) + row4(positions, 3) - row4(positions, 0) - row4(positions, 2))
    return wp.normalize(wp.vec2(a[0], a[1]))


@wp.kernel
def initialize_film(scene: Scene, film: wp.array[Film], seed: int, base: int, training: bool):
    i = wp.tid()
    body = scene.state[i]
    state = Film()
    state.center = wp.vec3(scene.v0[i, 0], scene.v0[i, 1], scene.v0[i, 2])
    state.half = wp.vec3(scene.v0[i, 9], scene.v0[i, 10], scene.v0[i, 11])
    state.yaw = wp.atan2(scene.v0[i, 4], scene.v0[i, 3])
    state.axial_stiffness = 4700.
    state.axial_damping = 5.5
    state.slack = .00024
    state.angular_drag = 5.6
    state.bending = 18.
    if training:
        rng = wp.rand_init(seed+41387,base+i)
        state.axial_stiffness = wp.randf(rng,4300.,4900.)
        state.axial_damping = wp.randf(rng,4.5,6.5)
        state.slack = wp.randf(rng,.00018,.00033)
        state.angular_drag = wp.randf(rng,4.4,6.0)
        state.bending = wp.randf(rng,12.,27.)
    # Make the rigid footprint fit inside the physical bag with room for
    # opposing sealed edges. Rescale the sampled core coordinates and rest
    # lengths together. The same packing constraint applies to all samples.
    prior = body.payload.half
    packed = wp.vec3(wp.min(prior[0], state.half[0]-.012),
                     wp.min(prior[1], state.half[1]-.012), prior[2])
    cx = heading(body.blocks.position)
    cy = wp.vec2(-cx[1], cx[0])
    for k in range(4):
        point = row4(body.blocks.position, k)
        xy = wp.vec2(point[0]-body.initial_core_center[0], point[1]-body.initial_core_center[1])
        delta = cx * wp.dot(cx, xy) * (packed[0]/prior[0]-1.) + cy * wp.dot(cy, xy) * (packed[1]/prior[1]-1.)
        body.blocks.position[k] = point + wp.vec3(delta[0], delta[1], 0.)
        rest = row4(body.payload.rest, k)
        body.payload.rest[k] = wp.vec3(rest[0]*packed[0]/prior[0], rest[1]*packed[1]/prior[1], rest[2])
    body.payload.half = packed
    body.mounts[0] = material_weights(packed, wp.vec3(-.024, 0., 0.))
    body.mounts[1] = material_weights(packed, wp.vec3(.024, 0., 0.))
    scene.state[i] = body
    film[i] = state


@wp.func
def film_frame(state: Film, point: wp.vec3):
    c, s = wp.cos(state.yaw), wp.sin(state.yaw)
    d = point - state.center
    return wp.vec3(c*d[0]+s*d[1], -s*d[0]+c*d[1], d[2])


@wp.func
def rim_blend(state: Film, local: wp.vec3):
    x = wp.clamp(local[0] / state.half[0], -1., 1.)
    y = wp.clamp(local[1] / state.half[1], -1., 1.)
    return wp.vec4(.25*(1.-x)*(1.-y), .25*(1.+x)*(1.-y),
                   .25*(1.-x)*(1.+y), .25*(1.+x)*(1.+y))


@wp.func
def allowance(outer: Film, local: wp.vec3, core: wp.vec3, half: wp.vec3,
              core_top: float, loose: float, pad_alignment: float, approach: float):
    border = wp.min(outer.half[0]-wp.abs(local[0]), outer.half[1]-wp.abs(local[1]))
    outside_core = wp.max(wp.abs(core[0])-half[0], wp.abs(core[1])-half[1])
    edge_pocket = wp.min(.019, wp.max(0., outside_core)) * smooth((border+.003)/.010)
    top_void = wp.clamp(2.*outer.half[2]-core_top, 0., .012)
    bunch = wp.dot(rim_blend(outer, local), outer.rim + outer.plastic)
    return (loose + .24*top_void + 1.05*edge_pocket + bunch) * (.65 + .22*pad_alignment + .13*approach)


@wp.kernel
def public_geometry(film: wp.array[Film], geom: wp.array2d[float]):
    i = wp.tid()
    state = film[i]
    c, s = wp.cos(state.yaw), wp.sin(state.yaw)
    for j in range(3):
        geom[i, j] = state.center[j]
        geom[i, 9+j] = state.half[j]
    geom[i, 3] = c
    geom[i, 4] = s
    geom[i, 5] = 0.
    geom[i, 6] = -s
    geom[i, 7] = c
    geom[i, 8] = 0.


@wp.kernel
def film_audit(film: wp.array[Film], result: wp.array2d[float]):
    i = wp.tid()
    state = film[i]
    result[i, 0] = state.slide
    result[i, 1] = state.turn
    raised = state.rim + state.plastic
    result[i, 2] = wp.max(wp.max(raised[0], raised[1]), wp.max(raised[2], raised[3]))
    result[i, 3] = state.budget
    result[i, 4] = float(state.max_capture)
    result[i, 5] = float(state.low_slack_close)


@wp.func
def membrane_top(outer: Film, local: wp.vec3):
    # Same sewn-rim height and loft profile as the public two-ply skin.
    a = wp.clamp((outer.half[0]-wp.abs(local[0]))/(.023*outer.half[0]/.111), 0., 1.)
    b = wp.clamp((outer.half[1]-wp.abs(local[1]))/(.022*outer.half[1]/.083), 0., 1.)
    envelope = smooth(a*b)
    px, py = local[0]*.111/outer.half[0], local[1]*.083/outer.half[1]
    crease = .0012 * wp.sin(190.*px+74.*py) * wp.sin(35.*py+1.)
    rest = (-.0011 + envelope*(.012+crease))*outer.half[2]/.012
    return rest + .50*wp.dot(rim_blend(outer, local), outer.rim + outer.plastic)


@wp.func
def press_surface(p: PayloadParameters, old: PayloadState, x: RopeInput, coat: Film,
                  normal: wp.vec3, surface: SurfaceResult, weights: Mat24):
    """Local elastic film over finite, independently supported core patches."""
    result = SurfaceResult()
    result.depth = surface.depth
    for j in range(2):
        tip = row2(x.tip,j)
        local = project_to_material(tip, old.position, normal)
        outer = film_frame(coat,tip)
        outer_margin = wp.min(coat.half[0]-wp.abs(outer[0]),coat.half[1]-wp.abs(outer[1]))
        penetration = wp.max(0., membrane_top(coat,outer)-outer[2])
        fill = smooth((outer_margin+.005)/.010)
        film_load = fill*wp.min(1.1,65.*penetration)
        load = film_load
        for k in range(4):
            rest = row4(p.rest,k)
            block = row4(old.position,k)
            delta = local - rest
            margin = wp.min(.50*p.half[0]-wp.abs(delta[0]),.50*p.half[1]-wp.abs(delta[1]))
            footprint = smooth((margin+.007)/.014)*fill
            gap = wp.dot(tip-block,normal)
            footprint *= smooth((gap+p.height[k]+.008)/.004)
            depth = wp.max(0.,p.height[k]-gap)
            travel = wp.max(.0011,.65*p.max_depth[k])
            cushion = footprint*wp.min(1.5,p.soft_k*wp.min(depth,travel))
            load += cushion
            result.blocks[k] += cushion + weights[j,k]*film_load
        result.pads[j] = load
    return result


@wp.func
def accumulate_fold(coat: Film, local: wp.vec3, shear: wp.vec3, work: float):
    yaw = coat.yaw
    c, s = wp.cos(yaw), wp.sin(yaw)
    pull = wp.vec2(c*shear[0]+s*shear[1], -s*shear[0]+c*shear[1])
    direction = pull/wp.max(wp.length(pull), EPS)
    target = wp.vec3(local[0]+.068*direction[0], local[1]+.068*direction[1], 0.)
    region = rim_blend(coat,target)
    for k in range(4):
        capacity = wp.max(0.,.009-coat.rim[k]-coat.plastic[k])
        addition = capacity*(1.-wp.exp(-.64*work*region[k]/.009))
        coat.rim[k] += .28*addition
        coat.plastic[k] += .72*addition
        radial = wp.normalize(wp.vec2(float(2*(k%2)-1),float(2*(k//2)-1)))
        flattening = wp.max(0.,-wp.dot(direction,radial))
        coat.plastic[k] *= wp.exp(-9.*work*flattening)
    return coat


@wp.func
def audit_sweep_contact(stats: wp.array2d[float], world: int, force: wp.vec3, slip: wp.vec3, load: float, work: float):
    if stats.shape[0] > 0:
        magnitude = wp.length(force)
        stats[world, 0] += magnitude * DT
        stats[world, 1] = wp.max(stats[world, 1], magnitude)
        stats[world, 2] = wp.max(stats[world, 2], load)
        stats[world, 3] += work
        stats[world, 4] += wp.length(slip) * DT * float(load > .03)
        stats[world, 5] += DT * float(load > .03)


@wp.func
def payload_film_contact(body: World, coat: Film, x: RopeInput, shear: Mat23, fold_gain: wp.vec2,
                         jaw: wp.vec3, jaw_speed: wp.vec3, stage: int,
                         cell: Workcell, pads: Mat23, pad_speed: Mat23,
                         geom_rotation: wp.array2d[wp.mat33], env: int, reaction_shear: bool,
                         sweep_damping: float, sweep_stats: wp.array2d[float]):
    p, old = body.payload, body.blocks
    normal = normal_for(old.position)
    weights = Mat24()
    demands = wp.vec2()
    active = wp.vec2i()
    for j in range(2):
        tip = row2(x.tip, j)
        local = project_to_material(tip, old.position, normal)
        w = material_weights(p.half, local)
        weights[j] = w
        separation = wp.dot(tip-weighted(w,old.position),normal)
        demands[j] = wp.dot(w,p.height)-separation
        previous_gap = separation-DT*wp.dot(row2(x.tip_velocity,j),normal)
        active[j] = int(wp.abs(local[0]) <= p.half[0] and wp.abs(local[1]) <= p.half[1] and
                        surface_proximity(p,old.position,tip,normal) and
                        separation >= -wp.dot(w,p.height)-.008 and
                        (previous_gap >= 0. or wp.dot(w,old.depth)>EPS or tip[2]<=0.))
    airborne_contact = coat.neck.latched and stage >= LIFT
    surface = SurfaceResult()
    surface.depth = old.depth*p.rebound
    if not airborne_contact:
        surface = surface_contact(p,old,x.tip,x.tip_velocity,weights,demands,active)
        for j in range(2):
            surface.pads[j] -= surface.direct[j]
        for k in range(4):
            surface.blocks[k] = weights[0,k]*surface.pads[0] + weights[1,k]*surface.pads[1]
    if stage == PRESS or stage == SWEEP:
        surface = press_surface(p,old,x,coat,normal,surface,weights)
    if reaction_shear:
        for j in range(2):
            weights_pad = wp.vec4(weights[j, 0], weights[j, 1], weights[j, 2], weights[j, 3])
            relative = row2(x.tip_velocity, j) - weighted(weights_pad, old.velocity)
            slip = wp.vec3(relative[0], relative[1], 0.)
            load = wp.max(surface.pads[j], 0.)
            traction = slip * wp.min(sweep_damping, .72 * load / wp.max(wp.length(slip), EPS))
            shear[j] = traction
            work = wp.dot(traction, slip) * DT
            coat = accumulate_fold(coat, film_frame(coat, row2(x.tip, j)), traction, work)
            audit_sweep_contact(sweep_stats, env, traction, slip, load, work)
    indentation = wp.vec2()
    for j in range(2):
        w = wp.vec4(weights[j,0],weights[j,1],weights[j,2],weights[j,3])
        depth = wp.dot(w,surface.depth)
        indentation[j] = depth
        x.feed[j] = wp.min(x.feed[j],.10)+fold_gain[j]*wp.min(depth,.02)
        x.alignment[j] = wp.clamp(x.alignment[j]+depth/(depth+.005),0.,1.)
    x.budget += .5*(indentation[0]+indentation[1])
    held = int(body.grip.contacts[0,1])+int(body.grip.contacts[1,1])
    pickup = RopeResult()
    pickup.state = body.grip
    if not coat.neck.latched or (x.closing and held == 1):
        pickup = step_rope(body.ropes,body.grip,x,True)
        if not coat.neck.latched and x.closing and pickup.state.contacts[0,1]+pickup.state.contacts[1,1]>0.:
            local = film_frame(coat,jaw)
            coat.neck = catch_neck(coat.neck,old.position,jaw,wp.vec2(local[0],local[1]),coat.yaw,coat.slack)
            p.stretch_alpha = 1./(4700.*DT*DT)
            p.slide = 0.
            body.payload = p
            body.ropes.stiffness = coat.axial_stiffness
            body.ropes.damping = coat.axial_damping
            for j in range(2):
                body.ropes.friction[j] = wp.clamp(body.ropes.friction[j],.49,.88)
    result = ContactResult()
    result.ropes = pickup
    loads = Mat43()
    if coat.neck.latched:
        neck, tethers, rope_loads = tension(body,coat.neck,x,pickup,jaw,jaw_speed)
        coat.neck = neck
        result.ropes = tethers
        loads = rope_loads
    for k in range(4):
        traction = weights[0,k]*row2(shear,0)+weights[1,k]*row2(shear,1)
        loads[k] = row4(loads,k)-surface.blocks[k]*normal+traction
    for j in range(2):
        result.reaction[j] = surface.pads[j]*normal-row2(shear,j)
    contact_loads, contact_pads, direct = pad_contacts(p,old,cell,pads,pad_speed,geom_rotation,env)
    result.direct = direct
    for k in range(4):
        loads[k] = row4(loads,k)+row4(contact_loads,k)
    for j in range(2):
        result.reaction[j] = row2(result.reaction,j)+row2(contact_pads,j)
    if coat.neck.latched:
        load = result.ropes.tension[0]+result.ropes.tension[1]
        swing_drag = 1.65*smooth(load/.12)
        result.blocks = articulated_step(p,old,loads,surface.depth,coat.bending,
                                         coat.angular_drag,coat.neck.lower,swing_drag)
    else:
        result.blocks = advance_payload(p,old,loads,surface.depth)
    return body, coat, result, shear


@wp.kernel
def couple_parcel(scene: Scene, film: wp.array[Film], robot: Geometry, cmd: Commands, motor: Actuators,
                  qpos: wp.array2d[float], x: wp.array2d[wp.vec3], rotation: wp.array2d[wp.mat33],
                  anchor: wp.array2d[wp.vec3], axes: wp.array2d[wp.vec3], approach_frame: wp.array2d[wp.mat33],
                  cell: Workcell, geom_pos: wp.array2d[wp.vec3], geom_rotation: wp.array2d[wp.mat33],
                  applied: wp.array2d[float], sweep_stats: wp.array2d[float], sweep_damping: float,
                  sweep_contact_reaction: bool):
    env = wp.tid()
    world = scene.state[env]
    audit = scene.audits[env]
    for j in range(applied.shape[1]):
        applied[env, j] = 0.
    if audit.invalid != 0:
        return
    stage = scene.stage[env]
    y = RopeInput()
    tip_speed = Mat23()
    pads = Mat23()
    half_height = wp.vec2()
    for j in range(2):
        body = scene.pad_bodies[j]
        orient = rotation[env,body]
        y.tip[j] = x[env, body] + orient * scene.pad_offsets[j]
        pads[j] = geom_pos[env,cell.pad_ids[j]]
        half_height[j] = .0072*wp.abs(orient[2,0])+.0017*wp.abs(orient[2,1])+.0082*wp.abs(orient[2,2])
        if world.has_tip:
            tip_speed[j] = (row2(y.tip, j) - row2(world.previous_tips, j)) / DT
    y.tip_velocity = tip_speed
    had_tip = world.has_tip
    world.previous_tips = y.tip
    world.has_tip = True
    separation = row2(y.tip, 1) - row2(y.tip, 0)
    rail = robot.joints[7]
    direction = axes[env, rail]
    gap = wp.max(0., wp.dot(separation, direction))
    delta_speed = row2(tip_speed, 1) - row2(tip_speed, 0)
    max_normal = wp.max(0., -motor.applied[env, 6])
    y.opening = cmd.requested[env, 6] > .038
    y.closing = stage == GRASP_CLOSE and cmd.requested[env, 6] < .021
    y.slip_limit = world.slip_limit
    y.budget = world.ropes.budget
    closing_speed = -.5 * wp.dot(delta_speed, direction)
    folded = wp.max(0., 800. * (world.rearm_gap - gap) + 7. * closing_speed)
    folded = wp.min(1.5 * max_normal, folded)
    if gap >= world.rearm_gap:
        folded = 0.
    film_normal = normal_for(world.blocks.position)
    film_center = weighted(wp.vec4(.25), world.blocks.position)
    coat = film[env]
    shear = Mat23()
    fold_gain = wp.vec2()
    coat.rim *= wp.exp(-DT / 4.0)
    coat.plastic *= wp.exp(-DT / 57.)
    jaw = .5*(row2(pads,0)+row2(pads,1))
    jaw_speed = wp.vec3()
    if had_tip:
        jaw_speed = (jaw-coat.last_jaw)/DT
    coat.last_jaw = jaw
    lateral_force = wp.vec3()
    reaction_shear = sweep_contact_reaction and stage == SWEEP
    y.inward = wp.vec2(closing_speed)
    for j in range(2):
        p = row2(y.tip, j)
        local = project_to_material(p, world.blocks.position, film_normal)
        w = material_weights(world.payload.half, local)
        surface = wp.dot(w, world.payload.height) + wp.dot(weighted(w, world.blocks.position) - film_center, film_normal)
        pad = film_frame(coat, p)
        margin = wp.min(coat.half[0]-wp.abs(pad[0]), coat.half[1]-wp.abs(pad[1]))
        approach = wp.abs(wp.dot(approach_frame[env, robot.site]*wp.vec3(0., 0., 1.), film_normal))
        align = wp.sqrt(wp.max(0., 1. - wp.pow(wp.dot(direction, film_normal), 2.)))
        loose = world.ropes.rest[j]
        reserve = allowance(coat, pad, local, world.payload.half, surface + film_center[2]-coat.center[2]+coat.half[2],
                            loose, align, approach)
        available = smooth((reserve-MIN_FOLD_M)/.006)
        previous = world.grip.contacts[j, 1] > .5
        fold_gain[j] = available
        if previous:
            fold_gain[j] = 1.
        height = membrane_top(coat,pad)
        penetration = wp.clamp(height - pad[2], 0., .018)
        pad_center = film_frame(coat,row2(pads,j))
        overlap = half_height[j] - wp.abs(pad_center[2]-height)
        touch_weight = smooth((margin+.004)/.007) * smooth((p[2]+.001)/.003)
        bite = touch_weight * smooth((overlap+.0015)/.004)
        if not y.opening:
            y.normal[j] = folded * wp.max(float(previous), bite*available)
        y.feed[j] = bite*available*wp.min(penetration+reserve, .034)
        y.alignment[j] = align
        if y.closing and not previous and folded > 0. and touch_weight > .5 and reserve < MIN_FOLD_M:
            coat.low_slack_close += 1
        coat.budget = wp.max(coat.budget, reserve)

        # Coulomb-limited horizontal traction of a contacting pad on the
        # outer film. Local compression accumulates with actual slip work
        # and decays with the film relaxation time.
        rel = row2(tip_speed, j) - weighted(w, world.blocks.velocity)
        slip = wp.vec3(rel[0], rel[1], 0.)
        # At a loose perimeter friction is supported by the pad penetrating
        # the film, while a nearby core backing increases the friction limit.
        backing = smooth((.009+surface+film_center[2]-p[2])/.019)
        normal_load = (175.+245.*backing) * penetration * touch_weight * float(not previous)
        friction_limit = normal_load * .72
        damping = sweep_damping if stage == SWEEP else 17.
        traction = slip * wp.min(damping, friction_limit/wp.max(wp.length(slip), EPS))
        if not reaction_shear:
            shear[j] = traction
            work = wp.dot(traction, slip) * DT
            if stage == SWEEP:
                audit_sweep_contact(sweep_stats, env, traction, slip, normal_load, work)
            if stage == PRESS or stage == SWEEP:
                coat = accumulate_fold(coat,pad,traction,work)
            lateral_force += traction
        audit.peak_fold_N = wp.max(audit.peak_fold_N, y.normal[j])
        audit.peak_feed_m = wp.max(audit.peak_feed_m, y.feed[j])
    world, coat, result, shear = payload_film_contact(world,coat,y,shear,fold_gain,jaw,jaw_speed,stage,
                                                      cell,pads,tip_speed,geom_rotation,env,reaction_shear,
                                                      sweep_damping,sweep_stats)
    if reaction_shear:
        lateral_force = row2(shear, 0) + row2(shear, 1)
    if (stage == 2 or stage == 3) and (
            wp.length(row2(result.reaction, 0)) + wp.length(row2(result.reaction, 1)) > .12):
        audit.probe_contact = 1
    for j in range(2):
        if world.grip.contacts[j, 1] > .5 and result.ropes.state.contacts[j, 1] < .5:
            audit.released += 1
            if result.ropes.state.slipped[j] != 0:
                audit.slipped += 1
    world.grip = result.ropes.state
    audit.peak_gather_m = wp.max(audit.peak_gather_m, wp.max(world.grip.contacts[0, 0], world.grip.contacts[1, 0]))
    old_positions = world.blocks.position
    block_result, inside_bin = resolve_support(cell,world.payload,old_positions,result.blocks,
                                               pads,tip_speed,geom_rotation,env)
    result.blocks = block_result
    world.blocks = result.blocks.state
    audit.captured = int(world.grip.contacts[0, 1]) + int(world.grip.contacts[1, 1])
    coat.max_capture = wp.max(coat.max_capture, audit.captured)
    audit.direct_now = result.direct[0] + result.direct[1]
    audit.direct_peak = wp.max(audit.direct_peak, audit.direct_now)
    audit.direct_integral += DT * audit.direct_now
    audit.current_clearance = 100.
    audit.last_speed = 0.
    audit.support_N = wp.dot(result.blocks.support, wp.vec4(1.))
    audit.rope_up_N = result.ropes.force[0, 2] + result.ropes.force[1, 2]
    audit.peak_tension = wp.max(audit.peak_tension, wp.max(result.ropes.tension[0], result.ropes.tension[1]))

    for j in range(4):
        pos = row4(world.blocks.position, j)
        v = row4(world.blocks.velocity, j)
        audit.current_clearance = wp.min(audit.current_clearance, result.blocks.clearance[j])
        audit.last_speed = wp.max(audit.last_speed, wp.length(v))
        if not wp.isfinite(wp.length(pos)) or not wp.isfinite(wp.length(v)) or wp.length(v) > 8. or wp.length(pos) > 2.:
            audit.invalid = 2
    audit.peak_clearance = wp.max(audit.peak_clearance, audit.current_clearance)
    if stage == 8 or stage == 9:
        audit.transport_speed = wp.max(audit.transport_speed, audit.last_speed)
    if stage >= 10:
        audit.success = int(inside_bin and audit.captured == 0 and audit.current_clearance < .012 and
                            audit.peak_clearance > .125 and audit.last_speed < .020)
    if audit.peak_tension > 100. or not wp.isfinite(audit.peak_tension):
        audit.invalid = 3
    # At the frozen core spring scale this represents severe penetration or an
    # unstable encounter, beyond the range of a valid compliant press.
    if audit.direct_now > 120. or not wp.isfinite(audit.direct_now):
        audit.invalid = 4
    if audit.invalid == 0:
        pull = -row2(result.ropes.force,0)-row2(result.ropes.force,1)
        for j in range(2):
            fold = y.normal[j]
            if j == 0:
                fold = -fold
            force = row2(result.reaction, j) + fold * direction
            tip = row2(y.tip, j)
            for k in range(6):
                id = robot.joints[k]
                jac = wp.cross(axes[env, id], tip - anchor[env, id])
                applied[env,robot.dof[k]] += wp.dot(jac,force) + .5*wp.dot(wp.cross(axes[env,id],jaw-anchor[env,id]),pull)
            finger = robot.joints[6 + j]
            applied[env,robot.dof[6+j]] += wp.dot(axes[env,finger],force+.5*pull)
    displacement = weighted(wp.vec4(.25), world.blocks.position) - film_center
    axis_before = heading(old_positions)
    axis_after = heading(world.blocks.position)
    turn = wp.atan2(axis_before[0]*axis_after[1]-axis_before[1]*axis_after[0],
                    wp.dot(axis_before, axis_after))
    coat.center += displacement
    coat.yaw += turn
    if stage == 3:
        planar = wp.vec3(displacement[0],displacement[1],0.)
        slip_work = wp.max(0.,wp.dot(lateral_force,planar))
        coat = accumulate_fold(coat,wp.vec3(),lateral_force,.48*slip_work)
        coat.slide += wp.length(planar)
        coat.turn += wp.abs(turn)
    film[env] = coat
    scene.state[env] = world
    scene.audits[env] = audit

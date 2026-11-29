"""V5-only point suspension and hinged four-block film proxy."""
import warp as wp

from .surrogate_kernels import (
    DT, EPS, Mat23, Mat43, PayloadParameters, PayloadResult, PayloadState, RopeInput,
    RopeResult, Vec6, edge_a, edge_b, row2, row4, weighted,
)
from .surrogate_scene import World

wp.set_module_options({"enable_backward": False, "fuse_fp": False})
NECK_BITE_DEPTH_M = .00065
MAX_SLIDE_M_S = .055


@wp.struct
class Neck:
    latched: bool
    triangle: int
    weights: wp.vec4
    height: float
    rest: wp.vec2
    payout: wp.vec2
    travel: wp.vec2
    camera_xy: wp.vec2
    capture_blocks: Mat43
    capture_jaw: wp.vec3
    capture_yaw: float
    jaw: wp.vec3
    lower: wp.vec3


@wp.func
def triangle_edges(points: Mat43, side: int):
    j, k = int(1), int(3)
    if side == 1:
        j, k = 3, 2
    return row4(points, j)-row4(points, 0), row4(points, k)-row4(points, 0)


@wp.func
def planar_coordinates(a: wp.vec3, b: wp.vec3, d: wp.vec3):
    aa, ab, bb = wp.dot(a, a), wp.dot(a, b), wp.dot(b, b)
    determinant = wp.max(aa*bb-ab*ab, 1.e-12)
    da, db = wp.dot(d, a), wp.dot(d, b)
    return wp.vec2((bb*da-ab*db)/determinant, (aa*db-ab*da)/determinant)


@wp.func
def embed_on_triangle(uv: wp.vec2, side: int):
    if side == 0:
        return wp.vec4(-uv[0]-uv[1], uv[0], 0., uv[1])
    return wp.vec4(-uv[0]-uv[1], 0., uv[1], uv[0])


@wp.func
def catch_neck(neck: Neck, points: Mat43, jaw: wp.vec3, film_xy: wp.vec2, yaw: float, slack: float):
    # Both tethers emerge from the same material bite and enter a common
    # freely articulating point at the jaws. The virtual grip has no couple.
    a, b = triangle_edges(points, 0)
    d = jaw-row4(points, 0)
    guess = planar_coordinates(a,b,d)
    side = int(guess[0] < 0.)
    a, b = triangle_edges(points, side)
    n = wp.normalize(wp.cross(a, b))
    neck.latched = True
    neck.triangle = side
    uv = planar_coordinates(a,b,d)
    neck.weights = wp.vec4(1.,0.,0.,0.) + embed_on_triangle(uv, side)
    neck.height = wp.dot(n,d) - NECK_BITE_DEPTH_M
    neck.rest = wp.vec2(NECK_BITE_DEPTH_M + slack)
    neck.camera_xy = film_xy
    neck.capture_blocks = points
    neck.capture_jaw = jaw
    neck.capture_yaw = yaw
    return neck


@wp.func
def tension(world: World, neck: Neck, x: RopeInput, pickup: RopeResult,
            jaw: wp.vec3, jaw_speed: wp.vec3):
    body, p = world.blocks, world.ropes
    a, b = triangle_edges(body.position, neck.triangle)
    va, vb = triangle_edges(body.velocity, neck.triangle)
    cross = wp.cross(a,b)
    area = wp.max(wp.length(cross), EPS)
    normal = cross / area
    d_cross = wp.cross(va,b) + wp.cross(a,vb)
    normal_rate = (d_cross - normal * wp.dot(normal,d_cross)) / area
    anchor = weighted(neck.weights, body.position) + neck.height * normal
    anchor_speed = weighted(neck.weights, body.velocity) + neck.height * normal_rate
    neck.jaw = jaw
    neck.lower = anchor

    line = jaw-anchor
    distance = wp.length(line)
    direction = line/wp.max(distance,EPS)
    speed = wp.dot(jaw_speed-anchor_speed,direction)
    adjoint = neck.height * (direction - normal*wp.dot(normal,direction)) / area
    ga, gb = wp.cross(b,adjoint), wp.cross(adjoint,a)
    jacobian = Mat43()
    jacobian[0] = -ga-gb
    if neck.triangle == 0:
        jacobian[1] = ga
        jacobian[3] = gb
    else:
        jacobian[3] = ga
        jacobian[2] = gb
    mobility = float(0.)
    for k in range(4):
        d = row4(jacobian,k) + neck.weights[k]*direction
        jacobian[k] = d
        mobility += world.payload.inv_mass[k]*wp.dot(d,d)
    viscosity = p.damping + DT*p.stiffness
    divisor = 1.+2.*DT*viscosity*mobility
    result = pickup
    feed_drawn = float(0.)
    for j in range(2):
        result.state.reference[j] = neck.rest[j]
        if world.grip.contacts[j,1] < .5:
            continue
        result.state.contacts[j] = world.grip.contacts[j]
        result.state.contacts[j,4] = x.feed[j]
        result.state.slipped[j] = world.grip.slipped[j]
        result.force[j] = wp.vec3()
        result.tension[j] = 0.
        result.slip_rate[j] = 0.
        if x.opening or x.normal[j] < p.release_normal:
            result.state.contacts[j,0] = 0.
            result.state.contacts[j,1] = 0.
            continue
        extension = distance - neck.rest[j] - neck.payout[j]
        if extension <= 0.:
            continue
        force = wp.max(0.,(p.stiffness*extension + viscosity*speed)/divisor)
        limit = world.slip_limit * p.friction[j] * x.normal[j]
        available = world.grip.contacts[j,0]
        drawn = wp.min(available, DT * wp.clamp(p.slip_coefficient*(force-limit),0.,MAX_SLIDE_M_S))
        if drawn > 0.:
            feed_drawn += .5*drawn
            neck.travel[j] += drawn
            result.state.contacts[j,0] = available-drawn
            result.state.contacts[j,2] = neck.travel[j]
            result.slip_rate[j] = drawn/DT
            if available-drawn <= EPS:
                result.state.contacts[j,1] = 0.
                result.state.slipped[j] = 1
                continue
            if extension-drawn <= 0.:
                continue
            force = wp.max(0., force-(p.stiffness+viscosity/DT)*drawn/divisor)
        force = wp.min(force,limit)
        result.tension[j] = force
        result.force[j] = force*direction
        result.state.contacts[j,5] = wp.max(world.grip.contacts[j,5],force)
    if feed_drawn > 0.:
        tangent = direction-normal*wp.dot(normal,direction)
        neck.weights += embed_on_triangle(planar_coordinates(a,b,feed_drawn*tangent),neck.triangle)
        neck.payout += wp.vec2(feed_drawn*(1.-wp.dot(tangent,tangent)))
    loads = Mat43()
    force = result.tension[0] + result.tension[1]
    for k in range(4):
        loads[k] = force*row4(jacobian,k)
    return neck, result, loads


@wp.func
def block_contacts(boxes: PayloadParameters, blocks: PayloadState, x: RopeInput):
    """Finite oriented block surfaces after the contents leave the table."""
    loads = Mat43()
    pads = Mat23()
    for i in range(4):
        q = row4(blocks.position,i)
        axis_x = wp.normalize(row4(blocks.position,i | 1)-row4(blocks.position,i & 2))
        across_y = row4(blocks.position,i | 2)-row4(blocks.position,i & 1)
        axis_z = wp.normalize(wp.cross(axis_x,across_y))
        axis_y = wp.cross(axis_z,axis_x)
        frame = wp.matrix_from_cols(axis_x,axis_y,axis_z)
        half = wp.vec3(.43*boxes.half[0],.43*boxes.half[1],boxes.height[i])
        for j in range(2):
            length = row2(x.tip,j)-q
            local = wp.transpose(frame)*length
            extent = wp.vec3(wp.abs(local[0]),wp.abs(local[1]),wp.abs(local[2]))-half
            outside = wp.vec3(wp.max(0.,extent[0]),wp.max(0.,extent[1]),wp.max(0.,extent[2]))
            sign = wp.vec3(wp.sign(local[0]),wp.sign(local[1]),wp.sign(local[2]))
            distance = wp.length(outside)
            contact_axis = wp.cw_mul(outside,sign)/wp.max(distance,EPS)
            if distance <= EPS:
                k = int(0)
                if extent[1] > extent[k]:
                    k = 1
                if extent[2] > extent[k]:
                    k = 2
                distance = extent[k]
                contact_axis[k] = wp.where(local[k] >= 0.,1.,-1.)
            overlap = wp.max(0.,.0010-distance)
            normal = frame*contact_axis
            closing = wp.max(0.,-wp.dot(row2(x.tip_velocity,j)-row4(blocks.velocity,i),normal))
            force = wp.min(5.,330.*overlap+1.1*closing*wp.clamp(overlap/.002,0.,1.))
            pull = force*normal
            pads[j] = row2(pads,j)+pull
            loads[i] = row4(loads,i)-pull
    return loads,pads


@wp.func
def articulated_step(p: PayloadParameters, old: PayloadState, force: Mat43, depth: wp.vec4,
                     bend_stiffness: float, angular_drag: float, neck: wp.vec3, swing_drag: float):
    """Five stiff membrane edges and one compliant hinge mode on the other diagonal."""
    x = Mat43()
    support = wp.vec4()
    floor = p.height - .5*depth
    cm_velocity = weighted(p.mass, old.velocity) / wp.dot(p.mass,wp.vec4(1.))
    center = weighted(p.mass, old.position) / wp.dot(p.mass,wp.vec4(1.))
    radial = wp.normalize(center-neck)
    swing_velocity = cm_velocity-wp.dot(cm_velocity,radial)*radial
    for i in range(4):
        previous_velocity = row4(old.velocity,i)
        # Distributed film/air losses in the world frame. There is no gripper
        # angular velocity, target rotation or torque passed into the hinge.
        velocity = previous_velocity - DT*(.35*previous_velocity +
                    angular_drag*(previous_velocity-cm_velocity) + swing_drag*swing_velocity)
        x[i] = row4(old.position,i) + DT*velocity + DT*DT*(
            p.inv_mass[i]*row4(force,i) - wp.vec3(0.,0.,9.81))
    lambdas = Vec6()
    bend_alpha = 1./(DT*DT*bend_stiffness)
    for _ in range(4):
        for e in range(6):
            i,j = edge_a(e),edge_b(e)
            line = row4(x,i)-row4(x,j)
            length = wp.length(line)
            rest = wp.length(row4(p.rest,i)-row4(p.rest,j))
            alpha = p.stretch_alpha
            constraint = length-rest
            if e == 5:
                alpha = bend_alpha
                # Prevent the contents either side of the hinge overlapping
                # completely, without requiring the sheet to remain flat.
                if length < .46*rest:
                    alpha = p.stretch_alpha
                    constraint = length-.46*rest
            inv = p.inv_mass[i]+p.inv_mass[j]
            dl = (-constraint-alpha*lambdas[e])/(inv+alpha)
            delta = line * (dl/wp.max(length, EPS))
            x[i] = row4(x,i)+p.inv_mass[i]*delta
            x[j] = row4(x,j)-p.inv_mass[j]*delta
            lambdas[e] += dl
        for k in range(4):
            point = row4(x,k)
            support[k] += wp.max(0.,floor[k]-point[2])
            point[2] = wp.max(floor[k],point[2])
            x[k] = point
    v = Mat43()
    for i in range(4):
        v[i] = (row4(x,i)-row4(old.position,i))/DT
    for e in range(6):
        i,j = edge_a(e),edge_b(e)
        line = row4(x,i)-row4(x,j)
        direction = line/wp.max(wp.length(line),EPS)
        fraction = p.damping
        if e == 5:
            fraction = .035
        impulse = direction*(fraction*wp.dot(row4(v,i)-row4(v,j),direction)/(p.inv_mass[i]+p.inv_mass[j]))
        v[i] = row4(v,i)-p.inv_mass[i]*impulse
        v[j] = row4(v,j)+p.inv_mass[j]*impulse
    result = PayloadResult()
    result.state.position = x
    result.state.depth = depth
    for i in range(4):
        vel = row4(v,i)
        z = x[i,2]
        dv = float(0.)
        if z <= floor[i]:
            dv = wp.max(0.,-vel[2])
        load_dv = dv+support[i]/DT
        keep = 1.-wp.min(1.,p.friction*load_dv/wp.max(EPS,wp.length(wp.vec2(vel[0],vel[1]))))
        result.state.velocity[i] = wp.vec3(keep*vel[0],keep*vel[1],vel[2]+dv)
        result.support[i] = p.mass[i]*load_dv/DT
        result.clearance[i] = z-floor[i]
    return result

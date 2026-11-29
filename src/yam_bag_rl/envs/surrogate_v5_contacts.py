"""Collision geometry shared by the V5 four-block proxy and its audits."""

import warp as wp

from .surrogate_kernels import DT, EPS, Mat23, Mat43, PayloadParameters, PayloadResult, PayloadState, row2, row4

wp.set_module_options({"enable_backward": False, "max_unroll": 4})
CONTACT_MARGIN_M = .0006


@wp.struct
class Workcell:
    pad_ids: wp.array[int]
    pad_sizes: wp.array[wp.vec3]
    wall_position: wp.array[wp.vec3]
    wall_size: wp.array[wp.vec3]
    floor_position: wp.vec3
    floor_size: wp.vec3
    extra_pad_margin: float


@wp.func
def basis(positions: Mat43, i: int):
    x = wp.normalize(row4(positions, i | 1) - row4(positions, i & 2))
    across_y = row4(positions, i | 2) - row4(positions, i & 1)
    z = wp.normalize(wp.cross(x, across_y))
    return wp.matrix_from_cols(x, wp.cross(z, x), z)


@wp.func
def block_size(p: PayloadParameters, blocks: PayloadState, i: int):
    return wp.vec3(.43 * p.half[0], .43 * p.half[1], wp.max(.001, p.height[i] - .5 * blocks.depth[i]))


@wp.func
def block_frame(p: PayloadParameters, blocks: PayloadState, i: int):
    # Different thicknesses raise the block centers by different amounts on a
    # flat table. Remove this rest offset from the articulated material frame.
    rest = p.rest
    for k in range(4):
        rest[k, 2] = p.height[k] - .5*blocks.depth[k]
    return basis(blocks.position, i) * wp.transpose(basis(rest, i))


@wp.func
def support_radius(axes: wp.mat33, half: wp.vec3, direction: wp.vec3):
    t = axes * direction
    return half[0]*wp.abs(t[0]) + half[1]*wp.abs(t[1]) + half[2]*wp.abs(t[2])


@wp.func
def box_overlap(a: wp.vec3, a_frame: wp.mat33, a_half: wp.vec3,
                b: wp.vec3, b_frame: wp.mat33, b_half: wp.vec3, padding: float):
    """Separating-axis minimum translation, with outward normal on box B."""
    delta = b - a
    separation = wp.length(a_half) + wp.length(b_half) + padding
    normal = wp.vec3()
    if wp.dot(delta, delta) > separation * separation:
        return float(0.), normal
    at, bt = wp.transpose(a_frame), wp.transpose(b_frame)
    overlap = float(1.)
    for j in range(15):
        normal_axis = wp.vec3()
        if j < 3:
            normal_axis = at[j]
        elif j < 6:
            normal_axis = bt[j-3]
        else:
            k = j-6
            cross = wp.cross(at[k//3], bt[k%3])
            norm = wp.length(cross)
            if norm < 1.e-5:
                continue
            normal_axis = cross / norm
        stride = wp.dot(delta, normal_axis)
        extent = support_radius(at, a_half, normal_axis) + support_radius(bt, b_half, normal_axis)
        depth = extent - wp.abs(stride) + padding
        if depth <= 0.:
            return float(0.), wp.vec3()
        if depth < overlap:
            overlap = depth
            normal = wp.where(stride >= 0., normal_axis, -normal_axis)
    return overlap, normal


@wp.func
def pad_contacts(p: PayloadParameters, blocks: PayloadState, cell: Workcell,
                 pads: Mat23, pad_speed: Mat23, orient: wp.array2d[wp.mat33], env: int):
    block_force = Mat43()
    pad_force = Mat23()
    magnitude = wp.vec2()
    for k in range(4):
        center = row4(blocks.position, k)
        half = block_size(p, blocks, k)
        if (wp.length(row2(pads, 0)-center) > wp.length(half)+.014 and
                wp.length(row2(pads, 1)-center) > wp.length(half)+.014):
            continue
        frame = block_frame(p, blocks, k)
        z_radius = support_radius(wp.transpose(frame), half, wp.vec3(0.,0.,1.))
        backed = wp.clamp((z_radius+.0015-center[2])/.0015, 0., 1.)
        for j in range(2):
            gap, normal = box_overlap(center, frame, half, row2(pads,j),
                                      orient[env,cell.pad_ids[j]], cell.pad_sizes[j], CONTACT_MARGIN_M+cell.extra_pad_margin)
            if gap <= 0.:
                continue
            speed = -wp.dot(row2(pad_speed,j)-row4(blocks.velocity,k), normal)
            stiffness = float(24500.)
            damping = 14. + DT*stiffness
            mobility = p.inv_mass[k]*(1.-backed*wp.max(0.,normal[2])*wp.max(0.,normal[2]))
            force = wp.clamp((stiffness*gap+damping*speed)/(1.+DT*damping*mobility), 0., 65.)
            block_force[k] = row4(block_force,k)-force*normal
            pad_force[j] = row2(pad_force,j)+force*normal
            magnitude[j] += force
    return block_force, pad_force, magnitude


@wp.func
def extent_world(frame: wp.mat33, half: wp.vec3):
    return wp.vec3(
        wp.dot(wp.vec3(wp.abs(frame[0,0]),wp.abs(frame[0,1]),wp.abs(frame[0,2])),half),
        wp.dot(wp.vec3(wp.abs(frame[1,0]),wp.abs(frame[1,1]),wp.abs(frame[1,2])),half),
        wp.dot(wp.vec3(wp.abs(frame[2,0]),wp.abs(frame[2,1]),wp.abs(frame[2,2])),half))


@wp.func
def floor_support(cell: Workcell, center: wp.vec3, radius: wp.vec3):
    within = (wp.abs(center[0]-cell.floor_position[0]) < cell.floor_size[0]+radius[0] and
              wp.abs(center[1]-cell.floor_position[1]) < cell.floor_size[1]+radius[1])
    return wp.where(within, cell.floor_position[2]+cell.floor_size[2], 0.)


@wp.func
def pad_support(cell: Workcell, q: wp.vec3, velocity: wp.vec3, frame: wp.mat33, half: wp.vec3,
                radius: wp.vec3, pads: Mat23, pad_speed: Mat23,
                orient: wp.array2d[wp.mat33], env: int):
    # This unilateral position constraint is the hard limit of the pad
    # contact compliance. A backing plane limits downward correction.
    for j in range(2):
        other = row2(pads,j)
        bound = radius + wp.vec3(.012)
        delta = q-other
        if wp.abs(delta[0]) >= bound[0] or wp.abs(delta[1]) >= bound[1] or wp.abs(delta[2]) >= bound[2]:
            continue
        depth, normal = box_overlap(other,orient[env,cell.pad_ids[j]],cell.pad_sizes[j],q,frame,half,cell.extra_pad_margin)
        correction = wp.max(0.,depth-.0012)
        if correction > 0.:
            step = correction*normal
            available = wp.max(0.,q[2]-floor_support(cell,q,radius)-radius[2])
            if step[2] < -available:
                step[2] = -available
                # Resolve the two simultaneously active unilateral constraints
                # in the table tangent whenever the pad normal permits it.
                tangent = wp.vec3(normal[0],normal[1],0.)
                tangent_sq = wp.dot(tangent,tangent)
                loss = wp.max(0.,correction-wp.dot(step,normal))
                step += tangent*wp.min(.004,loss/wp.max(.09,tangent_sq))
            q += step
            incoming = wp.dot(velocity-row2(pad_speed,j),normal)
            velocity -= wp.min(0.,incoming)*normal
    return q, velocity


@wp.func
def wall_support(cell: Workcell, prior: wp.vec3, q: wp.vec3, velocity: wp.vec3,
                 frame: wp.mat33, half: wp.vec3, radius: wp.vec3):
    identity = wp.identity(n=3, dtype=float)
    for j in range(4):
        wall = cell.wall_position[j]
        size = cell.wall_size[j]
        axis = j//2
        other = 1-axis
        a, b = prior[axis]-wall[axis], q[axis]-wall[axis]
        # Keep the swept center on its entry side when the signed wall plane
        # is crossed too low. The finite span also includes the oriented box.
        cross_fraction = a/wp.where(wp.abs(a-b)>EPS, a-b, 1.)
        middle = prior+wp.clamp(cross_fraction,0.,1.)*(q-prior)
        swept = (a*b < 0. and wp.abs(middle[other]-wall[other]) < size[other]+radius[other]
                 and middle[2]-radius[2] < wall[2]+size[2])
        if swept:
            direction = wp.where(a > 0., 1., -1.)
            q[axis] = wall[axis]+direction*(size[axis]+radius[axis]+CONTACT_MARGIN_M)
            velocity[axis] = direction*wp.max(0.,direction*velocity[axis])
        elif (wp.abs(b) < size[axis]+radius[axis]+CONTACT_MARGIN_M and
                wp.abs(q[other]-wall[other]) < size[other]+radius[other]+CONTACT_MARGIN_M and
                q[2]-radius[2] < wall[2]+size[2]+CONTACT_MARGIN_M):
            depth, normal = box_overlap(wall, identity, size, q, frame, half, CONTACT_MARGIN_M)
            q += depth*normal
            velocity += wp.max(0.,-wp.dot(velocity,normal))*normal
    return q, velocity


@wp.func
def resolve_support(cell: Workcell, p: PayloadParameters, prior: Mat43, result: PayloadResult,
                    pads: Mat23, pad_speed: Mat23, orient: wp.array2d[wp.mat33], env: int):
    # Recompute extents after support impulses because the four boxes are
    # hinged. Corrections dissipate normal velocity at the real support.
    for iteration in range(4):
        dirty = False
        for k in range(4):
            frame = block_frame(p, result.state, k)
            half = block_size(p, result.state, k)
            radius = extent_world(frame, half)
            center = row4(result.state.position,k)
            velocity = row4(result.state.velocity,k)
            q, v = wall_support(cell,row4(prior,k),center,velocity,frame,half,radius)
            q, v = pad_support(cell,q,v,frame,half,radius,pads,pad_speed,orient,env)
            plane = floor_support(cell,q,radius)
            dz = plane+radius[2]-q[2]
            if dz > 0.:
                q[2] += dz
                dv = wp.max(0.,-v[2])
                keep = 1.-wp.min(1.,p.friction*(dv+dz/DT)/wp.max(EPS,wp.length(wp.vec2(v[0],v[1]))))
                v = wp.vec3(keep*v[0],keep*v[1],v[2]+dv)
                result.support[k] += p.mass[k]*(dv+dz/DT)/DT
            result.state.position[k] = q
            result.state.velocity[k] = v
            dirty = dirty or wp.length(q-center) > .00005
        if not dirty:
            break
    inside = True
    for k in range(4):
        frame = block_frame(p,result.state,k)
        radius = extent_world(frame,block_size(p,result.state,k))
        q = row4(result.state.position,k)
        plane = floor_support(cell,q,radius)
        result.clearance[k] = q[2]-radius[2]-plane
        inside = inside and wp.abs(q[0]-cell.floor_position[0])+radius[0] <= cell.floor_size[0]+.001
        inside = inside and wp.abs(q[1]-cell.floor_position[1])+radius[1] <= cell.floor_size[1]+.001
    return result, inside

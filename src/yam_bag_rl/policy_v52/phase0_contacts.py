"""Substep measurements of core obstruction, pad overlap, and bin wall passage."""

import warp as wp

from ..envs.surrogate_control import GRASP_CLOSE, GRASP_DOWN
from ..envs.surrogate_kernels import row4
from ..envs.surrogate_scene import Scene
from ..envs.surrogate_v5_contacts import Workcell, block_frame, block_size, box_overlap, extent_world, support_radius

DOWN = wp.constant(GRASP_DOWN)
CLOSE = wp.constant(GRASP_CLOSE)


@wp.kernel(enable_backward=False)
def record_clearance(scene: Scene, cell: Workcell, pos: wp.array2d[wp.vec3], mat: wp.array2d[wp.mat33],
                     rim_z: float, earlier: wp.array2d[int], crossings: wp.array2d[int],
                     measures: wp.array3d[float]):
    world, block = wp.tid()
    phase = scene.stage[world]
    parcel = scene.state[world]
    point = row4(parcel.blocks.position, block)
    dx = wp.abs(point[0] - cell.floor_position[0])
    dy = wp.abs(point[1] - cell.floor_position[1])
    inside = int(dx < cell.floor_size[0] and dy < cell.floor_size[1])
    enters = inside > earlier[world, block]
    earlier[world, block] = inside
    if not enters and (phase < DOWN or phase > CLOSE):
        return

    frame = block_frame(parcel.payload, parcel.blocks, block)
    half = block_size(parcel.payload, parcel.blocks, block)
    if enters:
        radius = support_radius(wp.transpose(frame), half, wp.vec3(0., 0., 1.))
        if point[2] + radius < rim_z - .005:
            crossings[world, block] += 1
    if phase < DOWN or phase > CLOSE:
        return
    stage = phase - DOWN
    for finger in range(2):
        geom = cell.pad_ids[finger]
        pad = pos[world, geom]
        size = cell.pad_sizes[finger]
        rotation = mat[world, geom]
        floor_gap = pad[2] - extent_world(rotation, size)[2]
        measures[world, stage, 4 * block] = wp.min(measures[world, stage, 4 * block], floor_gap)
        inverse = wp.transpose(frame)
        center = inverse * (pad - point)
        projected = extent_world(inverse * rotation, size)
        if wp.abs(center[2]) - half[2] - projected[2] <= .004:
            side = wp.max(wp.abs(center[0]) - half[0] - projected[0],
                          wp.abs(center[1]) - half[1] - projected[1])
            i = 4 * block + 1
            measures[world, stage, i] = wp.min(measures[world, stage, i], side)
        if phase == CLOSE:
            depth, _ = box_overlap(pad, rotation, size, point, frame, half, 0.)
            i = 4 * block + 2
            measures[world, stage, i] = wp.max(measures[world, stage, i], depth)


@wp.kernel(enable_backward=False)
def record_guard(scene: Scene, guard: wp.array3d[float]):
    world = wp.tid()
    phase = scene.stage[world]
    if phase < DOWN or phase > CLOSE:
        return
    stage = phase - DOWN
    a = scene.audits[world]
    guard[world, stage, 0] = float(scene.collisions[world])
    guard[world, stage, 1] = float(a.cutoff)
    guard[world, stage, 2] = wp.max(guard[world, stage, 2], a.direct_now)

"""Substep four-block contact audit using the actual pads and blue-bin geometry."""
from time import perf_counter

import numpy as np
import torch
import warp as wp

from ..envs.surrogate_env import PHASE_TICKS
from ..envs.surrogate_kernels import row4
from ..envs.surrogate_scene import Scene
from ..envs.surrogate_v5 import V5Environment
from ..envs.surrogate_v5_contacts import block_frame, block_size, box_overlap, support_radius
from .evaluation import CHECK_BASE, CHECK_SEED
from .models import Policy
from .rollout import collect_prefix, uniform_valid

OBJECTS = ("left_pad", "right_pad", "bin_floor", *(f"bin_wall_{i}" for i in range(4)))
OBJECT_COUNT = wp.constant(len(OBJECTS))
STAGES = ("Ready", "Try precontact", "Try press", "Try sweep", "Retract", "Grasp pre",
          "Grasp down", "Close", "Lift", "Transport", "Place", "Settle")
MEASURES = ("finger_pad", "table", "bin_wall", "bin_floor")
LIMIT_M = .005
wp.set_module_options({"enable_backward": False})


@wp.kernel
def audit_contacts(scene: Scene, pos: wp.array2d[wp.vec3], rotations: wp.array2d[wp.mat33],
                   ids: wp.array[int], sizes: wp.array[wp.vec3], peaks: wp.array4d[float],
                   crossings: wp.array2d[int], prev: wp.array2d[int]):
    env, k = wp.tid()
    phase = scene.stage[env]
    parcel = scene.state[env]
    q = row4(parcel.blocks.position, k)
    frame = block_frame(parcel.payload, parcel.blocks, k)
    half = block_size(parcel.payload, parcel.blocks, k)
    radius_z = support_radius(wp.transpose(frame), half, wp.vec3(0.,0.,1.))
    peaks[env, phase, k, 1] = wp.max(peaks[env, phase, k, 1], radius_z - q[2])
    for index in range(OBJECT_COUNT):
        geom = ids[index]
        depth, _ = box_overlap(pos[env, geom], rotations[env, geom], sizes[index], q, frame, half, 0.)
        group = int(0)
        if index == 2:
            group = 3
        elif index > 2:
            group = 2
        peaks[env, phase, k, group] = wp.max(peaks[env, phase, k, group], depth)
    floor = pos[env, ids[2]]
    inner = sizes[2]
    inside = int(wp.abs(q[0]-floor[0]) < inner[0] and wp.abs(q[1]-floor[1]) < inner[1])
    rim = pos[env, ids[3]][2] + sizes[3][2]
    if inside > prev[env, k] and q[2] + radius_z < rim - LIMIT_M:
        crossings[env, k] += 1
    prev[env, k] = inside


class AuditedEnvironment(V5Environment):
    def _audit_contacts(self):
        if not hasattr(self, "contact_peaks"):
            self.contact_peaks = wp.zeros((self.worlds, len(STAGES), 4, len(MEASURES)),
                                          dtype=float, device=self.device)
            self.contact_crossings = wp.zeros((self.worlds, 4), dtype=int, device=self.device)
            self.contact_previous = wp.zeros_like(self.contact_crossings)
            self.contact_ids = wp.array([self.model.geom(name).id for name in OBJECTS],
                                        dtype=int, device=self.device)
            self.contact_sizes = wp.array(np.stack([self.model.geom(name).size[:3] for name in OBJECTS]),
                                          dtype=wp.vec3, device=self.device)
        data = self.yam.data
        self._launch(audit_contacts, (self.worlds,4), self.scene, data.geom_xpos, data.geom_xmat,
                     self.contact_ids, self.contact_sizes, self.contact_peaks, self.contact_crossings,
                     self.contact_previous)


@torch.no_grad()
def penetration(device):
    start = perf_counter()
    env = AuditedEnvironment(64, device)
    env.contact_peaks.zero_()
    env.contact_crossings.zero_()
    env.contact_previous.zero_()
    policy = Policy().to(device)
    prefix = collect_prefix(env, policy, CHECK_SEED, CHECK_BASE, probe="fixed", training=True)
    # Sample accessible grasps once from the policy-visible candidate bank.
    sampler = torch.Generator(device=device).manual_seed(629459)
    picks = uniform_valid(prefix.inputs.candidate_mask, sampler)[:, 0]
    outcome = env.execute(picks)
    peaks = env.contact_peaks.numpy()
    crosses = env.contact_crossings.numpy()
    values = {}
    for i, measure in enumerate(MEASURES):
        peak = peaks[..., i]
        world, stage, block = np.unravel_index(peak.argmax(), peak.shape)
        values[measure] = dict(max_mm=float(peak.max()*1000), state=int(CHECK_BASE+world),
                               phase=STAGES[stage], block=int(block),
                               worlds_over_5_mm=int((peak.max((1,2)) > LIMIT_M).sum()),
                               phases_mm={key:float(p*1000) for key,p in zip(STAGES,peak.max((0,2)))})
    passed = all(m["worlds_over_5_mm"] == 0 for m in values.values()) and not np.any(crosses)
    return dict(status="PASS" if passed else "FAIL", worlds=env.worlds, substep_ms=2.,
                seed=CHECK_SEED, first_world=CHECK_BASE, physics_steps=env.macro_steps,
                candidate_ids=picks.tolist(), captured=int((outcome["ever_captured"] > 0).sum()),
                lift_over_125_mm=int((outcome["peak_clearance_m"] > .125).sum()),
                basket_deposits=int(outcome["task_success"].sum()),
                physics_valid=int(outcome["physics_validity"].sum()),
                under_rim_wall_crossings=int(crosses.sum()),
                measurements=values, wall_seconds=perf_counter()-start)

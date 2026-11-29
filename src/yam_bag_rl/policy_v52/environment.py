"""V5.2 visible-only seam and corner approach geometry."""


import torch
import warp as wp

from ..envs.surrogate_control import GRASP_PRE, Motion, in_frame, public_axis
from ..envs.surrogate_scene import Scene
from ..policy_v51.environment import AdaptationEnv

# Additional pregrasp standoff, support height, approach tilt, and rim outset.
# Distances are in meters. All settings use the same native contact solver.
APPROACHES = {
    "v51": (0., 0., 0., 0.),
    "outer": (.007, .002, 5., 0.),
    "outer_high": (.013, .004, 8., 0.),
    "outer_shallow": (.011, .001, -5., 0.),
    "outer_steep": (.005, .003, 13., 0.),
    "outer_low": (.010, -.001, 3., 0.),
    "rim_out": (.006, .001, 6., .006),
    "rim_out_low": (.004, 0., -2., .006),
    "rim_out_high": (.006, .003, 7., .010),
}


class ApproachProposals:
    def __init__(self, parent, device, approach):
        self.parent = parent
        self.family = parent.family
        self.masker = getattr(parent, "masker", parent)
        self.device = device
        self.configure(approach)

    def configure(self, approach):
        original = self.parent.family
        if isinstance(approach, str):
            entries = [(idx, approach if family in ("edge", "corner") else "v51")
                       for idx, family in enumerate(original)]
        else:
            entries = [(idx, None) if row is None else tuple(row) for idx, row in enumerate(approach)]
        if len(entries) != len(original):
            raise ValueError("An approach must be set for every candidate slot")
        sources, self.profiles = zip(*entries, strict=True)
        self.family = tuple(original[i] for i in sources)
        self.indices = torch.tensor(sources, dtype=torch.long, device=self.device)
        self.baseline = sources == tuple(range(len(original))) and all(name == "v51" for name in self.profiles)
        self.available = torch.tensor([name is not None for name in self.profiles], device=self.device)
        values = [APPROACHES[name or "v51"] for name in self.profiles]
        side, height, tilt, outset = torch.tensor(values, dtype=torch.float32, device=self.device).unbind(1)
        self.side = side.contiguous()
        self.side_warp = wp.from_torch(self.side)
        self.height = height
        self.sine, self.cosine = tilt.deg2rad().sin()[None, :, None, None], tilt.deg2rad().cos()[None, :, None, None]
        self.outset = outset[None, :, None]

    def __call__(self, visible):
        poses, legal = self.parent(visible)
        if self.baseline:
            return poses, legal

        poses = poses[:, self.indices]
        scaled = poses[..., :2] / visible[:, None, 9:11].clamp_min(.02)
        radial = torch.nn.functional.normalize(scaled, dim=-1)
        zero = torch.zeros_like(radial[..., 0])
        axis = torch.stack((-radial[..., 1], radial[..., 0], zero), dim=-1)
        axes = poses[..., 3:9].reshape(*poses.shape[:2], 2, 3)
        axis = axis.unsqueeze(-2).expand_as(axes)
        tilted = (axes * self.cosine + torch.linalg.cross(axis, axes) * self.sine
                  + axis * (axis * axes).sum(-1, keepdim=True) * (1. - self.cosine))
        poses[..., 3:9] = tilted.flatten(-2)
        poses[..., :2] += self.outset * radial
        poses[..., 2] += self.height

        # The extra outbound waypoint is clipped by the same declared hardware
        # bounds as the native controller. The grasp and nominal approach must
        # still pass the reach and approach-axis checks.
        return poses, self.available & self.masker.mask(visible, poses)


@wp.kernel(enable_backward=False)
def extend_pregrasp(scene: Scene, motion: Motion, distance: wp.array[float]):
    world = wp.tid()
    selected = motion.selected[world]
    if distance[selected] == 0. or scene.audits[world].cutoff == 2:
        return
    v = scene.v0
    extent = public_axis(v, world, 9)
    x = motion.candidates[world, selected, 0] / wp.max(extent[0], .02)
    y = motion.candidates[world, selected, 1] / wp.max(extent[1], .02)
    outward = wp.normalize(wp.vec3(x, y, 0.))
    shift = in_frame(outward, public_axis(v, world, 3), public_axis(v, world, 6))
    position = motion.target_position[world] + distance[selected] * shift
    motion.target_position[world] = wp.vec3(
        wp.clamp(position[0], motion.lo[0], motion.hi[0]),
        wp.clamp(position[1], motion.lo[1], motion.hi[1]),
        wp.clamp(position[2], motion.lo[2], motion.hi[2]))


class WideEnvironment(AdaptationEnv):
    def __init__(self, worlds, device, config, *, camera=True):
        sweep_limit = config["macro_one"].get("sweep_impedance_limit_Nm", 0.)
        super().__init__(worlds, device, config, camera=camera, strengthened=True,
                         sweep_impedance_limit=sweep_limit)
        self.proposals = ApproachProposals(self.proposals, self.torch_device,
                                           config["candidate"].get("approach", "v51"))
        self.candidate_snapshot_slot = next(
            i for i, value in enumerate(self._integration_state()) if value is self.motion.candidates)
        self.ramped = True
        self.scaled = True

    def _prepare(self, phase, corridor=False):
        super()._prepare(phase, corridor)
        if phase == GRASP_PRE and not self.proposals.baseline:
            self._launch(extend_pregrasp, self.worlds, self.scene, self.motion, self.proposals.side_warp)

    def reset_policy(self, *args, **kwargs):
        self.commanded_xy = torch.zeros((self.worlds, 2), device=self.torch_device)
        return super().reset_policy(*args, **kwargs)

"""Grasp proposals parameterized only by the camera envelope and tool geometry."""

import math

import torch

from ..policy_v5.candidates import COUNT, Proposals, _rotations
from ..robot.yam_model import initial_state


def legacy_poses(parent, visible):
    template = parent.template
    offsets = template[None, :, :3].expand(len(visible),-1,-1).clone()
    offsets[:, :, :2] *= visible[:, None, 9:11]
    offsets[:, :, 2] -= visible[:, None, 11]
    axes = parent.rotation[:, :, :2].transpose(-1,-2).reshape(COUNT,6)
    return torch.cat((offsets,axes.expand(len(visible),-1,-1),
                      template[:, -2:].expand(len(visible),-1,-1)),dim=-1)


class ScaleProposals:
    """32 continuous proposals. Families are used only for offline accounting."""

    def __init__(self, nominal_rotation, rail_heading, device, *, pad_half_thickness,
                 pad_half_approach, hypothesis="rim"):
        self.parent = Proposals(nominal_rotation, rail_heading, device)
        self.lo, self.hi = self.parent.lo, self.parent.hi
        self.earlier = self.parent.earlier
        self.pad_half_approach = pad_half_approach
        # Snap the support offset to the pad convention in SI units. The
        # projected spread of the open pads is handled separately below.
        heights = {"rim": (0.014, 0.017), "raised": (0.017, 0.020),
                   "low": (0.012, 0.014)}
        rim_z, corner_z = heights[hypothesis]
        self.nominal_rotation = nominal_rotation
        rows = []
        for x, y, yaw in ((0., 0., 0.), (.50, 0., .10), (-.50, 0., -.10),
                          (0., .56, .23), (0., -.56, -.23), (-.43, .45, .30)):
            rows.append((x, y, .019, yaw, 0., 0., .077, 0., 0., .66))
        for side in range(4):
            angle = side * math.pi / 2
            nx, ny = round(math.cos(angle)), round(math.sin(angle))
            parallel = (angle + math.pi / 2 - rail_heading + math.pi / 2) % math.pi - math.pi / 2
            for tangent, height, tilt, yaw, aperture, inset in (
                (-.56, rim_z, .08, parallel, .058, 2.0),
                (0., rim_z, .05, parallel, .068, 1.0),
                (.56, rim_z, .08, parallel, .058, 2.0),
                (0., rim_z+.005, .14, parallel+.47, .079, .5),
            ):
                pad_inset = inset * pad_half_thickness
                rows.append((nx-tangent*ny, ny+tangent*nx, height, yaw, tilt*ny,
                             -tilt*nx, aperture, -pad_inset*nx, -pad_inset*ny, .69))
        for x, y in ((-1., -1.), (-1., 1.), (1., -1.), (1., 1.)):
            for along_x in (False, True):
                heading = 0. if along_x else math.pi/2
                yaw = (heading-rail_heading+math.pi/2) % math.pi-math.pi/2
                rows.append((x*(.84 if along_x else 1.), y*(1. if along_x else .84),
                             corner_z, yaw+.13*x*y, .07*y, -.07*x, .060,
                             -pad_half_thickness*x, -pad_half_thickness*y, .70))
        for x, y in ((-.58, -.39), (.58, .39)):
            rows.append((x, y, .023, .59*x*y, .21*y, -.23*x, .091, 0., 0., .69))
        assert len(rows) == COUNT
        self.family = ("top",)*6 + ("edge",)*16 + ("corner",)*8 + ("cross",)*2
        self.template = torch.tensor(rows, dtype=torch.float32, device=device)
        self.rotation = _rotations(self.template[:, 5], self.template[:, 4],
                                   self.template[:, 3]) @ nominal_rotation
        self.closing_axis = torch.tensor([math.cos(rail_heading), math.sin(rail_heading), 0.],
                                         device=device) @ nominal_rotation

    def mask(self, visible, candidates):
        x, y = visible[:, 3:6], visible[:, 6:9]
        frame = torch.stack((x, y, torch.linalg.cross(x, y)), -1)
        world = torch.einsum("bij,bkj->bki", frame, candidates[..., :3]) + visible[:, None, :3]
        axis = torch.linalg.cross(candidates[..., 3:6], candidates[..., 6:9])
        approach = torch.einsum("bij,bkj->bki", frame, axis)
        pre = world - .046 * approach
        physical = ((world >= self.lo-1.e-5) & (world <= self.hi+1.e-5)).all(-1)
        physical &= ((pre >= self.lo-1.e-5) & (pre <= self.hi+1.e-5)).all(-1)
        physical &= (approach[..., 2] < -.65)
        physical &= torch.isfinite(candidates).all(-1) & (visible[:, None, 9:11] > .02).all(-1)
        delta = candidates[:, :, None] - candidates[:, None, :]
        duplicates = ((delta[..., :3].square().sum(-1) < .002**2)
                      & (delta[..., 3:9].square().sum(-1) < .07**2)
                      & (delta[..., 9].abs() < .003))
        return physical & ~(duplicates & self.earlier & physical[:, None, :]).any(-1)

    def poses(self, visible):
        template = self.template
        axes = self.rotation[:, :, :2].transpose(-1, -2).reshape(COUNT, 6)
        x, y = visible[:, 3:6], visible[:, 6:9]
        normal = torch.linalg.cross(x, y)
        closing = self.rotation @ self.closing_axis
        rail_z = (closing[:, 0]*x[:, 2:3] + closing[:, 1]*y[:, 2:3]
                  + closing[:, 2]*normal[:, 2:3]).abs()
        half_open = .5*template[:, 6]
        support_height = self.pad_half_approach + half_open*rail_z + .001
        local_xy = template[None, :, :2]*visible[:, None, 9:11] + template[None, :, 7:9]
        # Maintain clearance for the lower pad of a tilted open jaw. The
        # controller still owns the exact FK, support contact and safety stop.
        z = torch.maximum(template[None, :, 2], support_height) - visible[:, None, 11]
        commands = torch.cat((local_xy, z[..., None], axes.expand(len(visible), -1, -1),
                              template[None, :, [6, 9]].expand(len(visible), -1, -1)), -1)
        commands[:, 0] = legacy_poses(self.parent,visible)[:, 0]
        return commands

    def __call__(self, visible):
        commands = self.poses(visible)
        return commands.nan_to_num(), self.mask(visible, commands)


class PortfolioProposals:
    """A fixed global blend of complementary, visible-only geometric templates."""

    def __init__(self, banks, entries):
        if len(entries) != COUNT or len({tuple(row) for row in entries}) != COUNT:
            raise ValueError("The portfolio must contain 32 distinct templates")
        self.masker = banks["rim"]
        self.entries = entries
        self.banks = {}
        for bank, _ in entries:
            self.banks[bank] = banks[bank]
        self.family = tuple(
            (self.banks[bank].family[index] if hasattr(self.banks[bank], "family") else
             ("top" if index < 8 else "edge" if index < 20 else "corner" if index < 28 else "cross"))
            for bank, index in entries)

    def __call__(self, visible):
        results = {bank: (legacy_poses(generator,visible) if isinstance(generator,Proposals) else
                          generator.poses(visible)) for bank,generator in self.banks.items()}
        candidates = torch.stack([results[bank][:, i] for bank, i in self.entries], dim=1)
        return candidates.nan_to_num(), self.masker.mask(visible, candidates)


class EdgeAdjustment:
    def __init__(self, parent, z, pitch):
        self.parent, self.z = parent, z
        c, s = math.cos(pitch), math.sin(pitch)
        self.tilt = parent.template.new_tensor(((c, 0., s), (0., 1., 0.), (-s, 0., c)))

    def poses(self, visible):
        result = legacy_poses(self.parent,visible)
        result[:, 8:28, 2] += self.z
        slab = result[:, 8:28, 3:9].reshape(len(visible), 20, 2, 3)
        result[:, 8:28, 3:9] = (slab @ self.tilt.T).reshape(len(visible), 20, 6)
        return result


def make_proposals(env, hypothesis):
    ready = initial_state(env.model, env.yam.config)
    site = env.yam.robot.site
    rail = ready.xaxis[env.model.joint("right_finger").id]
    rotation = torch.tensor(ready.site_xmat[site].reshape(3, 3), dtype=torch.float32, device=env.torch_device)
    pad = env.model.geom("left_pad")
    return ScaleProposals(rotation, math.atan2(rail[1], rail[0]), env.torch_device,
                          pad_half_thickness=float(pad.size[1]), pad_half_approach=float(pad.size[2]),
                          hypothesis=hypothesis)


def candidate_banks(env):
    banks = {name: make_proposals(env, name) for name in ("rim", "raised", "low")}
    legacy = banks["rim"].parent
    banks["legacy"] = legacy
    for z in (-4, 4):
        for angle in (-12, 12):
            banks[f"legacy_{z:+}mm_{angle:+}deg"] = EdgeAdjustment(legacy, z*.001, math.radians(angle))
    return banks


def configured_proposals(env, config):
    entries = config["candidate"].get("portfolio")
    if entries is None:
        return make_proposals(env, config["candidate"]["edge_hypothesis"])
    return PortfolioProposals(candidate_banks(env), entries)

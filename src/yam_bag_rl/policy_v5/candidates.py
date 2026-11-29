"""Deterministic reach-masked grasp proposals in the visible bag frame."""

import math

import torch


COUNT = 32


def _templates(rail_heading):
    values = [(x, y, .019, yaw, 0., 0., .077, .66)
              for x, y, yaw in ((0,0,0), (.43,0,.08), (-.43,0,-.08), (0,.43,.26),
                                (0,-.43,-.26), (.40,.38,.18), (-.40,.38,-.22),
                                (.40,-.38,-.20))]
    for side in range(4):
        angle = side*math.pi/2
        nx, ny = round(math.cos(angle)), round(math.sin(angle))
        yaw = (angle + math.pi/2 - rail_heading + math.pi/2) % math.pi - math.pi/2
        for i, tangent in enumerate((-.47, 0., .47)):
            values.append((.94*nx - tangent*ny, .93*ny + tangent*nx, .013+.001*i,
                           yaw+(i-1)*.10, .15*ny, -.18*nx, .062+.004*i, .69))
    for x in (-1., 1.):
        for y in (-1., 1.):
            for along_x in (False, True):
                heading = 0. if along_x else math.pi/2
                yaw = (heading - rail_heading + math.pi/2) % math.pi - math.pi/2
                values.append((x*(.77 if along_x else .92), y*(.92 if along_x else .77),
                               .014, yaw+.09*x*y, .12*y, -.13*x, .060, .70))
    for x, y in ((-.70,-.49),(-.70,.49),(.70,-.49),(.70,.49)):
        values.append((x, y, .017, .55*x*y, .27*y, -.31*x, .077, .66))
    return values


def _rotations(pitch, roll, yaw):
    zero, one = torch.zeros_like(yaw), torch.ones_like(yaw)
    c, s = yaw.cos(), yaw.sin()
    rz = torch.stack((c,-s,zero,s,c,zero,zero,zero,one), -1).reshape(-1,3,3)
    c, s = pitch.cos(), pitch.sin()
    ry = torch.stack((c,zero,s,zero,one,zero,-s,zero,c), -1).reshape(-1,3,3)
    c, s = roll.cos(), roll.sin()
    rx = torch.stack((one,zero,zero,zero,c,-s,zero,s,c), -1).reshape(-1,3,3)
    return rz @ ry @ rx


class Proposals:
    def __init__(self, nominal_rotation, rail_heading, device):
        self.template = torch.tensor(_templates(rail_heading), dtype=torch.float32, device=device)
        self.rotation = _rotations(self.template[:, 5], self.template[:, 4], self.template[:, 3]) @ nominal_rotation
        self.earlier = torch.ones((COUNT, COUNT), dtype=torch.bool, device=device).tril(-1)
        self.lo = self.template.new_tensor([-.18, -.34, .012])
        self.hi = self.template.new_tensor([.09, .035, .32])

    def __call__(self, visible):
        x, y = visible[:, 3:6], visible[:, 6:9]
        frame = torch.stack((x, y, torch.linalg.cross(x,y)), -1)
        offsets = self.template[None, :, :3].expand(len(visible), -1, -1).clone()
        offsets[:, :, :2] *= visible[:, None, 9:11]
        # Heights are measured from the support plane of the public envelope.
        offsets[:, :, 2] -= visible[:, None, 11]
        axes = self.rotation[:, :, :2].transpose(-1,-2).reshape(COUNT,6).expand(len(visible),-1,-1)
        candidates = torch.cat((offsets, axes, self.template[:, -2:].expand(len(visible),-1,-1)), -1)
        world = torch.einsum("bij,bkj->bki", frame, offsets) + visible[:,None,:3]
        approach = torch.einsum("bij,kj->bki", frame, self.rotation[:,:,2])
        pre = world - .046*approach
        physical = ((world >= self.lo-1.e-5) & (world <= self.hi+1.e-5)).all(-1)
        physical &= ((pre >= self.lo-1.e-5) & (pre <= self.hi+1.e-5)).all(-1)
        physical &= torch.isfinite(candidates).all(-1) & (visible[:,None,9:11] > .02).all(-1)
        delta = candidates[:,:,None] - candidates[:,None,:]
        duplicate = ((delta[...,:3].square().sum(-1) < .002**2) &
                     (delta[...,3:9].square().sum(-1) < .07**2) &
                     (delta[...,9].abs() < .003))
        physical &= ~(duplicate & self.earlier & physical[:,None,:]).any(-1)
        return candidates.nan_to_num(), physical

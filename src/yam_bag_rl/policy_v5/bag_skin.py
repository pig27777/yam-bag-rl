"""The separate offline bag mesh driven by four articulated material bones."""
from dataclasses import dataclass

import numpy as np

from ..envs.surrogate_v5_hang import NECK_BITE_DEPTH_M

MAX_STRETCH = 1.075
MAX_OFFSET_M = .019
CONTACT_SAMPLES = np.array(((1/3,1/3,1/3),(.5,.5,0.),(.5,0.,.5),(0.,.5,.5)))


def basis(blocks, index=None):
    if index is None:
        a, b = blocks[3]-blocks[0], blocks[2]-blocks[1]
        across, along = a-b, a+b
    else:
        across = blocks[index | 1] - blocks[index & 2]
        along = blocks[index | 2] - blocks[index & 1]
    x = across / np.linalg.norm(across)
    z = np.cross(x, along)
    z /= np.linalg.norm(z)
    return np.column_stack((x, np.cross(z, x), z))


def yaw_matrix(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c,-s,0.], [s,c,0.], [0.,0.,1.]])


def mesh_edges(faces):
    return np.unique(np.sort(faces[:, [0,1,1,2,2,0]].reshape(-1,2), axis=1), axis=0)


def sheet_point(rest, faces, target):
    tri = rest[faces, :2]
    origin = tri[:, 0]
    a, b = tri[:, 1]-origin, tri[:, 2]-origin
    u, v = np.linalg.solve(np.stack((a,b),axis=-1),(target-origin)[...,None])[...,0].T
    barycentric = np.column_stack((1.-u-v,u,v))
    inside = np.flatnonzero(np.min(barycentric,axis=1) >= -1.e-9)
    if len(inside):
        j = inside[0]
        return faces[j], barycentric[j]

    # The rounded sealed rim has fewer reachable points than the box chart.
    edges = np.roll(tri,-1,axis=1) - tri
    t = np.clip(np.sum((target-tri)*edges,axis=-1)/np.sum(edges**2,axis=-1),0.,1.)
    closest = tri + t[...,None]*edges
    j, k = np.unravel_index(np.argmin(np.sum((closest-target)**2,axis=-1)),t.shape)
    weights = np.zeros(3)
    weights[k], weights[(k+1)%3] = 1.-t[j,k], t[j,k]
    return faces[j], weights


def dot(a,b):
    return np.einsum("ij,ij->i",a,b)


def triangle_edges(vertices, faces):
    p = vertices[faces]
    return p[:,1]-p[:,0], p[:,2]-p[:,0]


@dataclass(frozen=True)
class PadBoxes:
    centers: np.ndarray
    axes: np.ndarray
    half: np.ndarray

    def displacement(self, vertices, clearance=0.):
        result = np.zeros_like(vertices)
        for center, axes, half in zip(self.centers,self.axes,self.half):
            local = (vertices+result-center)@axes
            room = half+clearance-np.abs(local)
            hit = np.min(room,axis=1)>0.
            axis = np.argmin(room[hit],axis=1)
            row = np.arange(len(axis))
            direction = np.where(local[hit][row,axis] >= 0.,1.,-1.)
            result[hit] += (direction*room[hit][row,axis])[:,None]*axes[:,axis].T
        return result

    def penetration(self, vertices):
        return float(np.linalg.norm(self.displacement(vertices),axis=1).max())

    def separate_faces(self, vertices, faces, clearance):
        """Separate a triangle from a pad along the closest box face."""
        axis = np.eye(3)
        for center, axes, size in zip(self.centers,self.axes,self.half):
            half = size + clearance
            triangles = (vertices[faces]-center)@axes
            low, high = triangles.min(axis=1), triangles.max(axis=1)
            broad = ((low < half)&(high > -half)).all(1)
            ids = np.flatnonzero(broad)
            if not len(ids):
                continue
            triangles = triangles[ids]
            edge = np.roll(triangles,-1,axis=1)-triangles
            normal = np.cross(edge[:,0],edge[:,1])
            cross = np.cross(edge[:,:,None,:],axis[None,None,:,:]).reshape(-1,9,3)
            directions = np.concatenate((normal[:,None,:],cross),axis=1)
            extent = np.abs(directions)@half
            points = np.einsum("fkd,fvd->fkv",directions,triangles)
            separated = (points.min(2) >= extent) | (points.max(2) <= -extent)
            exact = ~(separated & (np.linalg.norm(directions,axis=-1)>1.e-10)).any(1)
            ids, triangles = ids[exact], triangles[exact]
            if not len(ids):
                continue
            distance = np.concatenate((half-low[ids],half+high[ids]),axis=1)
            selected = distance.argmin(1)
            k, sign = selected % 3, np.where(selected < 3,1.,-1.)
            coordinates = triangles[np.arange(len(k))[:,None],np.arange(3),k[:,None]]
            shift = (half[k,None]-sign[:,None]*coordinates).clip(min=0.)
            yield faces[ids], (shift*sign[:,None])[...,None]*axes[:,k].T[:,None,:]


def table_clearance(vertices):
    """Smoothly floor the film while keeping the two plies separable."""
    points = vertices.copy()
    points[:,2] = .00008+.00022*np.logaddexp(0.,points[:,2]/.00022)
    return points


def table_supported_rotation(rest, rotation, pivot):
    """Keep the neck pivot fixed while the table supports the loose film."""
    oriented = rest@rotation.T
    if (pivot[2]+oriented[:,2]).min() >= -.002:
        return rotation
    normal = rotation[:,2]
    vertical = np.array([0.,0.,1.])
    direction = np.cross(normal,vertical)
    sine = np.linalg.norm(direction)
    angle = np.arctan2(sine,normal[2])
    axis = direction/sine if sine > 1.e-8 else rotation[:,0]
    x,y,z = axis
    skew = np.array(((0.,-z,y),(z,0.,-x),(-y,x,0.)))
    identity = np.eye(3)
    skew2 = skew@skew
    lo, hi = 0., angle
    for _ in range(10):
        alpha = .5*(lo+hi)
        adjust = identity+np.sin(alpha)*skew+(1.-np.cos(alpha))*skew2
        if (pivot[2]+oriented@adjust[2]).min() < -.002:
            lo = alpha
        else:
            hi = alpha
    return (identity+np.sin(hi)*skew+(1.-np.cos(hi))*skew2)@rotation


@dataclass(frozen=True)
class Binding:
    face: np.ndarray
    barycentric: np.ndarray
    influence: np.ndarray
    bone_weights: np.ndarray
    bind_vertices: np.ndarray
    bind_blocks: np.ndarray
    bind_frames: np.ndarray
    root_frame: np.ndarray
    pivot: np.ndarray


@dataclass
class Surface:
    vertices: np.ndarray
    rigid_reference: np.ndarray
    anchor: np.ndarray
    primary: int
    far_bottom_z: float
    lbs_span_m: float


class BagSkin:
    def __init__(self, points, faces, half):
        self.rest = (points-[0.,0.,.012])*(half/np.array([.111,.083,.012]))
        self.faces = faces
        self.half = half
        self.edges = mesh_edges(faces)
        self.upper = np.arange(len(self.rest)) < len(self.rest)//2
        edge = np.minimum(half[0]-abs(self.rest[:,0]), half[1]-abs(self.rest[:,1]))
        self.interior = np.clip(edge/.024, 0., 1.)
        self.binding = None
        i,j = self.edges.T
        self.rest_edge = self.rest[j]-self.rest[i]

    def lock(self, neck):
        upper = self.faces[self.upper[self.faces].all(1)]
        face, bary = sheet_point(self.rest,upper,neck["camera_xy"])
        anchor = bary@self.rest[face]
        blocks = neck["capture_blocks"].astype(float)
        jaw = neck["capture_jaw"].astype(float)
        rotation = yaw_matrix(neck["capture_yaw"])
        rest_world = jaw+(self.rest-anchor)@rotation.T
        radial = self.rest[:,:2]-anchor[:2]
        influence = np.exp(-np.sum(radial**2,axis=-1)/.035**2)
        xy = (rest_world[:,None]-blocks[None])@rotation
        weights = np.exp(-np.sum((xy[...,:2]/[.058,.049])**2,axis=-1))
        weights /= weights.sum(1,keepdims=True)
        self.binding = Binding(face,bary,influence,weights,rest_world,blocks,
                               np.stack([basis(blocks,i) for i in range(4)]),basis(blocks),jaw)

    def project_edges(self, reference, proposed, fixed_face):
        """Local correction keeps a seam edge from scaling down the whole fold."""
        i,j = self.edges.T
        rest_length = np.linalg.norm(self.rest_edge,axis=1)
        mobility = np.ones(len(reference))
        mobility[fixed_face] = 0.
        shares = mobility[i]+mobility[j]
        degree = np.bincount(np.r_[i,j],minlength=len(reference))
        desired = proposed.copy()
        desired[fixed_face] = reference[fixed_face]
        for _ in range(12):
            delta = desired[j]-desired[i]
            length = np.linalg.norm(delta,axis=1)
            excess = np.maximum(0.,length-1.062*rest_length)
            weight = excess/(np.maximum(length,1.e-9)*np.maximum(shares,1.))
            correction = delta*weight[:,None]
            shift = np.zeros_like(desired)
            np.add.at(shift,i,mobility[i,None]*correction)
            np.add.at(shift,j,-mobility[j,None]*correction)
            offset = desired+shift*1.1/degree[:,None]-reference
            limit = np.minimum(1.,MAX_OFFSET_M/np.maximum(1.e-12,np.linalg.norm(offset,axis=1)))
            desired = reference + offset*limit[:,None]
        return desired

    def constrain(self, reference, proposed):
        offset = proposed-reference
        if not np.isfinite(offset).all():
            raise ValueError("Offline skin requires finite bone poses")
        i,j = self.edges.T
        e = reference[j]-reference[i]
        de = offset[j]-offset[i]
        a, b = dot(de,de),dot(e,de)
        room = (MAX_STRETCH**2-1.)*dot(self.rest_edge,self.rest_edge)
        discriminant = np.sqrt(b*b + a*room)
        limit = np.full_like(a,np.inf)
        np.divide(room,discriminant+b,out=limit,where=b>0)
        np.divide(discriminant-b,a,out=limit,where=(b<=0.)&(a>0.))
        step = min(1.,float(limit.min()),MAX_OFFSET_M/max(1.e-12,np.linalg.norm(offset,axis=1).max()))
        u,v = triangle_edges(reference,self.faces)
        du,dv = triangle_edges(offset,self.faces)
        normal = np.cross(u,v)
        area = dot(normal,normal)
        linear = dot(normal,np.cross(du,v)+np.cross(u,dv))
        quad = dot(normal,np.cross(du,dv))
        stationary = np.divide(-linear,2.*quad,out=np.zeros_like(linear),where=quad>0.)
        while step > 1.e-6:
            interior = np.clip(stationary,0.,step)
            lowest = np.minimum(area+step*(linear+step*quad),area+interior*(linear+interior*quad))
            if np.all(lowest >= .20*area):
                return reference+step*offset
            step *= .5
        return reference.copy()

    def exclude_contacts(self, rigid, vertices, pads, binding):
        """Project the offline mesh off the pad boxes and support plane."""
        a,b = triangle_edges(rigid,self.faces)
        normals = np.cross(a,b)
        target = vertices.copy()
        best, best_depth = None, np.inf
        face = binding.face if binding is not None else np.empty(0,dtype=int)
        for _ in range(8):
            if pads is not None:
                target = self.push_pad_contact(target,pads)
            if binding is not None:
                weights = binding.barycentric
                motion = weights@(target[face]-rigid[face])
                target[face] -= weights[:,None]*motion/np.dot(weights,weights)
            feasible = table_clearance(self.constrain(rigid,target))
            u,v = triangle_edges(feasible,self.faces)
            if (dot(np.cross(u,v),normals)>0.).all():
                depth = self.pad_contact_depth(feasible,pads) if pads is not None else 0.
                if depth < best_depth:
                    best,best_depth = feasible,depth
                if depth < .00012:
                    return best
            target = self.project_edges(rigid,table_clearance(target),face)
        if best is not None:
            return best
        return vertices+np.array([0.,0.,max(0.,.00008-vertices[:,2].min())])

    def pad_contact_depth(self, vertices, pads):
        points = np.einsum("sj,fjd->fsd",CONTACT_SAMPLES,vertices[self.faces]).reshape(-1,3)
        return max(pads.penetration(vertices),pads.penetration(points))

    def push_pad_contact(self, vertices, pads):
        points = np.einsum("sj,fjd->fsd",CONTACT_SAMPLES,vertices[self.faces]).reshape(-1,3)
        raw = pads.displacement(points,clearance=.00022).reshape(len(self.faces),len(CONTACT_SAMPLES),3)
        hit = np.any(raw != 0.,axis=-1)
        face, sample = np.nonzero(hit)
        shift = pads.displacement(vertices,clearance=.00022)
        for ids, moves in pads.separate_faces(vertices,self.faces,.00012):
            count = np.bincount(ids.ravel(),minlength=len(vertices)).clip(min=1)
            spread = np.zeros_like(shift)
            np.add.at(spread,ids.ravel(),moves.reshape(-1,3))
            shift += .72*spread/count[:,None]
        if len(face):
            weights = CONTACT_SAMPLES[sample]
            moves = (weights / dot(weights,weights)[:,None])[...,None]*raw[face,sample,None,:]
            ids = self.faces[face].ravel()
            total = np.zeros_like(shift)
            np.add.at(total,ids,moves.reshape(-1,3))
            active = weights.ravel() > 0.
            count = np.bincount(ids[active],minlength=len(vertices)).clip(min=1)
            shift += .85*total/count[:,None]
        return vertices+shift

    def sample(self, body, coat, audit, pads=None):
        neck = coat["neck"]
        if not neck["latched"] or not audit["captured"] or audit["invalid"]:
            if not neck["latched"]:
                self.binding = None
            rigid = coat["center"] + self.rest@yaw_matrix(coat["yaw"]).T
            jaw = coat["last_jaw"]
            index = int(np.flatnonzero(self.upper)[np.argmin(np.linalg.norm(rigid[self.upper]-jaw,axis=1))])
            vertices = self.exclude_contacts(rigid,rigid,pads,None)
            return Surface(vertices,rigid,vertices[index],index,float(vertices[:,2].min()),0.)
        if self.binding is None:
            self.lock(neck)
        bound = self.binding
        blocks = body["blocks"]["position"].astype(float)
        frame = basis(blocks)
        on_neck = neck["lower"].astype(float)
        jaw = neck["jaw"].astype(float)
        triplet = (0,1,3) if neck["triangle"] == 0 else (0,3,2)
        t0,t1,t2 = blocks[list(triplet)]
        normal = np.cross(t1-t0,t2-t0)
        normal /= np.linalg.norm(normal)
        material = on_neck+NECK_BITE_DEPTH_M*normal
        delta = jaw-material
        pivot = material + delta*min(1.,.0025/max(1.e-9,np.linalg.norm(delta)))

        rigid_offset = bound.bind_vertices-bound.pivot
        rigid_rotation = table_supported_rotation(rigid_offset,frame@bound.root_frame.T,pivot)
        rigid = pivot + rigid_offset@rigid_rotation.T
        frames = np.stack([basis(blocks,i) for i in range(4)])
        transforms = frames@bound.bind_frames.transpose(0,2,1)
        offsets = bound.bind_vertices[:,None,:]-bound.bind_blocks[None]
        poses = np.einsum("kij,vkj->vki",transforms,offsets)+blocks[None]
        target = (poses*bound.bone_weights[...,None]).sum(1)
        # Distribute closure only over the latched patch. All other vertices
        # are still driven by their four material influence weights.
        focus = bound.influence/(bound.barycentric@bound.influence[bound.face])
        target += focus[:,None]*(pivot-bound.barycentric@target[bound.face])
        lbs = target.copy()

        mass = body["payload"]["mass"].astype(float)
        coverage = (bound.bone_weights@(mass/mass.max()))*self.interior*(1.-.8*bound.influence)
        load = np.clip(float(audit["rope_up_N"])/(9.81*mass.sum()),0.,1.)
        local = (bound.bind_vertices-bound.pivot)@bound.root_frame
        gather = -.16*bound.influence[:,None]*local[:,:2]
        crease = .0025*np.sin(local[:,1]/.009)*bound.influence
        bulge = -.009*coverage*(~self.upper)+.0018*coverage*self.upper
        cloth = np.column_stack((gather,crease+bulge))@frame.T
        cloth[:,2] -= load*.008*coverage
        cloth -= focus[:,None]*(bound.barycentric@cloth[bound.face])
        proposed = self.project_edges(rigid,target+cloth,bound.face)
        vertices = self.constrain(rigid,proposed)
        vertices = self.exclude_contacts(rigid,vertices,pads,bound)
        anchor = bound.barycentric@vertices[bound.face]
        far = ~self.upper & (bound.influence < .25)
        return Surface(vertices,rigid,anchor,int(bound.face[bound.barycentric.argmax()]),
                       float(vertices[far,2].min()),float(np.linalg.norm(lbs-rigid,axis=1).max()))

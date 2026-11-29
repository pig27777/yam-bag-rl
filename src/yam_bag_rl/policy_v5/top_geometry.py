"""Recover the 12D bag envelope from the degraded Top silhouette on CUDA."""

import numpy as np
import torch
import warp as wp

from ..policy_v4.vision import GEOM_ID
from .parcel_appearance import is_bag
from .vision import AbcCameras

TOP_RES = (112,80)
RIM_Z_M = .0091
HALF_Z_M = .012
wp.set_module_options({"enable_backward": False})


@wp.func
def background_edge(seg: wp.array2d[wp.vec2i], i: int, row: int, col: int,
                    sign: int, width: int, table: int):
    p = col
    for _ in range(3):
        if p < 0 or p >= width:
            return False
        hit = seg[i,row*width+p]
        if not is_bag(hit):
            return hit[1] != GEOM_ID or hit[0] == table
        p += sign
    return False


@wp.kernel
def project_rows(mask: wp.array2d[wp.uint8], seg: wp.array2d[wp.vec2i],
                 rays: wp.array[wp.vec3], camera: int, table: int,
                 positions: wp.array2d[wp.vec3], rotations: wp.array2d[wp.mat33],
                 width: int, endpoints: wp.array2d[wp.vec4], count: wp.array2d[int],
                 edge: wp.array2d[wp.vec2i]):
    i,row = wp.tid()
    start = row*width
    lo,hi,n = int(width),int(-1),int(0)
    for j in range(width):
        if mask[i,start+j] != wp.uint8(0):
            lo = wp.min(lo,j)
            hi = j
            n += 1
    if n > 0:
        a,b = rotations[i,camera]*rays[start+lo],rotations[i,camera]*rays[start+hi]
        pos = positions[i,camera]
        if a[2] < -1.e-4 and b[2] < -1.e-4:
            wl = pos+a*((RIM_Z_M-pos[2])/a[2])
            wr = pos+b*((RIM_Z_M-pos[2])/b[2])
            endpoints[i,row] = wp.vec4(wl[0],wl[1],wr[0],wr[1])
            edge[i,row] = wp.vec2i(int(background_edge(seg,i,row,lo,-1,width,table)),
                                   int(background_edge(seg,i,row,hi,1,width,table)))
        else:
            n = 0
    count[i,row] = n


@wp.kernel
def fit_bounds(endpoints: wp.array2d[wp.vec4], counts: wp.array2d[int],
               headings: wp.array[wp.vec2], out: wp.array2d[wp.vec4]):
    i,j = wp.tid()
    x = headings[j]
    y = wp.vec2(-x[1],x[0])
    low_x,low_y,high_x,high_y = float(1.),float(1.),float(-1.),float(-1.)
    for row in range(counts.shape[1]):
        if counts[i,row] > 0:
            e = endpoints[i,row]
            a,b = wp.vec2(e[0],e[1]),wp.vec2(e[2],e[3])
            ax,bx,ay,by = wp.dot(a,x),wp.dot(b,x),wp.dot(a,y),wp.dot(b,y)
            low_x = wp.min(low_x,wp.min(ax,bx))
            high_x = wp.max(high_x,wp.max(ax,bx))
            low_y = wp.min(low_y,wp.min(ay,by))
            high_y = wp.max(high_y,wp.max(ay,by))
    center = .5*((low_x+high_x)*x+(low_y+high_y)*y)
    out[i,j] = wp.vec4(center[0],center[1],.5*(high_x-low_x),.5*(high_y-low_y))


@wp.kernel
def estimate(bounds: wp.array2d[wp.vec4], headings: wp.array[wp.vec2], counts: wp.array2d[int],
             endpoints: wp.array2d[wp.vec4], edge: wp.array2d[wp.vec2i],
             previous: wp.array2d[float], updated: wp.array2d[float], good: wp.array[bool]):
    i = wp.tid()
    area = float(1.)
    selected = int(-1)
    pixels = int(0)
    for row in range(counts.shape[1]):
        pixels += counts[i,row]
    if pixels >= 200:
        for j in range(headings.shape[0]):
            candidate = bounds[i,j]
            if .087 < candidate[2] and candidate[2] < .138 and .062 < candidate[3] and candidate[3] < .105:
                score = candidate[2]*candidate[3]
                if score < area:
                    area = score
                    selected = j
    good[i] = selected >= 0
    if selected < 0:
        for k in range(12):
            updated[i,k] = previous[i,k]
        return
    shape,axis = bounds[i,selected],headings[selected]
    perpendicular = wp.vec2(-axis[1],axis[0])
    mid = wp.vec2(shape[0],shape[1])
    support_x = wp.vec2()
    support_y = wp.vec2()
    for row in range(counts.shape[1]):
        if counts[i,row] > 0:
            ends, visible = endpoints[i,row],edge[i,row]
            for j in range(2):
                if visible[j] != 0:
                    point = wp.vec2(ends[2*j],ends[2*j+1])-mid
                    a,b = wp.dot(point,axis),wp.dot(point,perpendicular)
                    near_x = wp.clamp(1.-wp.abs(wp.abs(a)-shape[2])/.006,0.,1.)
                    near_y = wp.clamp(1.-wp.abs(wp.abs(b)-shape[3])/.006,0.,1.)
                    support_x[int(a >= 0.)] += near_x
                    support_y[int(b >= 0.)] += near_y
    # Width and length are known packaging dimensions. Use the farther visible
    # seam to complete a partially occluded silhouette in the camera plane.
    missing_x = wp.clamp(.1105-shape[2],0.,.026)
    missing_y = wp.clamp(.0825-shape[3],0.,.020)
    correct_x = missing_x*(support_x[0]-support_x[1])/(support_x[0]+support_x[1]+1.)
    correct_y = missing_y*(support_y[0]-support_y[1])/(support_y[0]+support_y[1]+1.)
    fit = mid+axis*correct_x+perpendicular*correct_y
    updated[i,0] = fit[0]
    updated[i,1] = fit[1]
    updated[i,2] = HALF_Z_M
    updated[i,3] = axis[0]
    updated[i,4] = axis[1]
    updated[i,5] = 0.
    updated[i,6] = -axis[1]
    updated[i,7] = axis[0]
    updated[i,8] = 0.
    updated[i,9] = shape[2]
    updated[i,10] = shape[3]
    updated[i,11] = HALF_Z_M


class TopSilhouette:
    def __init__(self, env):
        self.env = env
        self.camera = AbcCameras(env,TOP_RES,appearance=env.appearance,geometry_only=True,crop_top=True)
        self.nominal = torch.tensor([-.03,-.225,.012,1.,0.,0.,0.,1.,0.,.111,.083,.012],
                                    dtype=torch.float32,device=env.torch_device)
        headings = np.linspace(-.65,.65,101)
        self.heads = wp.array(np.column_stack((np.cos(headings),np.sin(headings))),
                              dtype=wp.vec2,device=env.device)
        self.top = self.camera.model.camera("abc_top").id
        self.endpoints = wp.empty((env.worlds,TOP_RES[1]),dtype=wp.vec4,device=env.device)
        self.count = wp.empty((env.worlds,TOP_RES[1]),dtype=int,device=env.device)
        self.edges = wp.empty(self.count.shape,dtype=wp.vec2i,device=env.device)
        self.bounds = wp.empty((env.worlds,len(headings)),dtype=wp.vec4,device=env.device)
        self.fitted = wp.empty((env.worlds,12),dtype=float,device=env.device)
        self.usable = wp.empty(env.worlds,dtype=bool,device=env.device)

    def fit(self, envelope, previous, boundary):
        e,c = self.env,self.camera
        c.surface(envelope)
        c.draw()
        c.degrade_mask(boundary)
        prior = self.nominal.expand(e.worlds,-1).contiguous() if previous is None else previous
        e._launch(project_rows,self.count.shape,c.mask,c.context.seg_data,c.context.ray,self.top,c.table,
                  c.d.cam_xpos,c.d.cam_xmat,c.width,self.endpoints,self.count,self.edges)
        e._launch(fit_bounds,self.bounds.shape,self.endpoints,self.count,self.heads,self.bounds)
        e._launch(estimate,e.worlds,self.bounds,self.heads,self.count,self.endpoints,self.edges,wp.from_torch(prior),
                  self.fitted,self.usable)
        return e.own(self.fitted)

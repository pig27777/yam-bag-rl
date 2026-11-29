"""GPU outer-envelope and four-block sampling for continuous parcel sizes."""


import numpy as np
import warp as wp

from ..envs.surrogate_kernels import DT, PayloadState, material_weights, weighted
from ..envs.surrogate_scene import Scene
from ..envs.surrogate_v5_physics import Film
from ..policy_v5.top_geometry import HALF_Z_M, TopSilhouette, fit_bounds, project_rows
from ..policy_v5.vision import AbcCameras


FIELDS = ("continuous", "length_m", "width_m", "thickness_m", "mass_kg", "density_kg_m3",
          "core_length_m", "core_width_m", "com_x_m", "com_y_m", "core_yaw_rad",
          "min_packing_margin_m", "initial_bin_clearance_m", "fill_fraction",
          "bag_yaw_rad", "minimum_corner_table_clearance_m", "table_friction", "gather_reserve_m")
wp.set_module_options({"enable_backward": False})


@wp.struct
class Bounds:
    length: wp.vec2
    width: wp.vec2
    thickness: wp.vec2
    mass: wp.vec2
    density: wp.vec2
    front_of_bin: float
    legacy_fraction: float
    exclude_length: wp.vec2


@wp.kernel
def reset_continuous(scene: Scene, film: wp.array[Film], audit: wp.array2d[float],
                     seed: int, base: int, ranges: Bounds):
    i = wp.tid()
    visible = wp.rand_init(seed+989191,base+i)
    hidden = wp.rand_init(seed+394783,base+i)
    body = scene.state[i]
    coat = film[i]
    for j in range(audit.shape[1]):
        audit[i,j] = 0.
    if wp.randf(visible) < ranges.legacy_fraction:
        audit[i,1] = 2.*coat.half[0]
        audit[i,2] = 2.*coat.half[1]
        audit[i,3] = .5*wp.dot(body.payload.height,wp.vec4(1.))
        audit[i,4] = wp.dot(body.payload.mass,wp.vec4(1.))
        audit[i,6] = 2.*body.payload.half[0]
        audit[i,7] = 2.*body.payload.half[1]
        com = weighted(body.payload.mass,body.blocks.position)/audit[i,4] - coat.center
        c,s = wp.cos(coat.yaw),wp.sin(coat.yaw)
        audit[i,8] = c*com[0]+s*com[1]
        audit[i,9] = -s*com[0]+c*com[1]
        audit[i,14] = coat.yaw
        return

    # The sole shape seen by the camera is this outer perimeter. No payload
    # pose or outline enters the public surface model.
    sample_length = wp.randf(visible)
    length = ranges.length[0]+sample_length*(ranges.length[1]-ranges.length[0])
    if ranges.exclude_length[1] > 0.:
        gap = ranges.exclude_length[1]-ranges.exclude_length[0]
        length -= sample_length*gap
        if length >= ranges.exclude_length[0]:
            length += gap
    width = wp.randf(visible,ranges.width[0],wp.min(ranges.width[1], length-.018))
    half_x,half_y = .5*length,.5*width
    yaw = wp.randf(visible,-.19,.19)
    ca,sa = wp.cos(yaw),wp.sin(yaw)
    outer_y = wp.abs(sa)*half_x+wp.abs(ca)*half_y
    cy = wp.min(-.225+wp.randf(visible,-.025,.020),ranges.front_of_bin-.011-outer_y)
    cx = -.038 + wp.randf(visible,-.017,.021)
    coat.yaw = yaw

    # Jointly accept only book-like mass/volume combinations. Occupancy and
    # relative angle are continuous even for tightly packed books.
    found = bool(False)
    hx,hy = .67*(half_x-.010), .67*(half_y-.010)
    thickness = wp.clamp(.022,ranges.thickness[0],ranges.thickness[1])
    relative_yaw = float(0.)
    low_density = wp.max(ranges.density[0], ranges.mass[0]/(4.*hx*hy*thickness))
    high_density = wp.min(ranges.density[1], ranges.mass[1]/(4.*hx*hy*thickness))
    for trial in range(28):
        if not found:
            raw = wp.randf(hidden)
            fill = .40+.58*wp.sqrt(raw)
            angled = wp.randf(hidden,-.32,.32)*(1.-.86*fill)
            x = (half_x-.010)*fill*wp.randf(hidden,.85,1.)
            y = (half_y-.010)*fill*wp.randf(hidden,.78,1.)
            c,s = wp.abs(wp.cos(angled)),wp.abs(wp.sin(angled))
            scale = wp.min(1.,wp.min((half_x-.010)/(c*x+s*y),(half_y-.010)/(s*x+c*y)))
            x *= scale
            y *= scale
            t = wp.randf(hidden,ranges.thickness[0],ranges.thickness[1])
            volume = 4.*x*y*t
            dlo = wp.max(ranges.density[0],ranges.mass[0]/volume)
            dhi = wp.min(ranges.density[1],ranges.mass[1]/volume)
            if dhi >= dlo:
                hx,hy,thickness,relative_yaw = x,y,t,angled
                low_density,high_density = dlo,dhi
                found = True
    if not found:
        # The fallback chooses a feasible cross-section from the same volume
        # constraints at the requested thickness (including the OOD range).
        target_volume = .30 / 760.
        scale = wp.sqrt(target_volume/(4.*hx*hy*thickness))
        scale = wp.min(scale,wp.min((half_x-.010)/hx,(half_y-.010)/hy))
        hx *= scale
        hy *= scale
        volume = 4.*hx*hy*thickness
        low_density = wp.max(ranges.density[0],ranges.mass[0]/volume)
        high_density = wp.min(ranges.density[1],ranges.mass[1]/volume)
    density = wp.randf(hidden,low_density,high_density)
    mass = 4.*hx*hy*thickness*density

    c,s = wp.abs(wp.cos(relative_yaw)),wp.abs(wp.sin(relative_yaw))
    free_x = wp.max(0.,half_x-.009-(c*hx+s*hy))
    free_y = wp.max(0.,half_y-.009-(s*hx+c*hy))
    phi = wp.randf(hidden,-3.14159265,3.14159265)
    radial = wp.sqrt(wp.randf(hidden))
    offset = wp.vec2(free_x*radial*wp.cos(phi),free_y*radial*wp.sin(phi))
    core_angle = yaw + relative_yaw
    cu,su = wp.cos(core_angle),wp.sin(core_angle)
    bcenter = wp.vec3(cx,cy,0.)
    core = bcenter + wp.vec3(ca*offset[0]-sa*offset[1],sa*offset[0]+ca*offset[1],0.)
    # Off-centre density within the book is independent of its package offset.
    bx,by = wp.randf(hidden,-.16,.16),wp.randf(hidden,-.16,.16)
    occupied = (hx*hy)/(half_x*half_y)
    stiff = wp.clamp((occupied-.22)/.56,0.,1.)
    p = body.payload
    p.half = wp.vec3(hx,hy,.5*thickness)
    p.friction = wp.randf(hidden,.22,.66)
    p.damping = wp.randf(hidden,.25,.65)
    p.slide = wp.randf(hidden,.0001,.0018)*(1.-stiff)
    p.stretch_alpha = (.0016*(1.-stiff)+.000035)/(DT*DT)
    p.bend_alpha = (.022*(1.-stiff)+.00030)/(DT*DT)
    p.bend_limit = .5*wp.length(wp.vec2(hx,hy))*(1.-.92*stiff)
    state = PayloadState()
    for k in range(4):
        sx,sy = float(2*(k%2)-1),float(2*(k//2)-1)
        local = wp.vec3(.5*hx*sx,.5*hy*sy,0.)
        p.rest[k] = local
        p.height[k] = .5*thickness
        p.mass[k] = .25*mass*(1.+sx*bx)*(1.+sy*by)
        p.inv_mass[k] = 1./p.mass[k]
        p.max_depth[k] = thickness*(.13+.12*(1.-stiff))
        state.position[k] = core+wp.vec3(cu*local[0]-su*local[1],su*local[0]+cu*local[1],p.height[k])
    body.blocks = state
    body.payload = p
    body.center = bcenter
    body.initial_core_center = weighted(wp.vec4(.25),state.position)
    body.mounts[0] = material_weights(p.half,wp.vec3(-.024,0.,0.))
    body.mounts[1] = material_weights(p.half,wp.vec3(.024,0.,0.))
    reserve = .002 + wp.randf(hidden,.013,.035) * (1.-stiff)*(1.-stiff)
    body.ropes.rest = wp.vec2(reserve,reserve*wp.randf(hidden,.89,1.11))
    body.grip.reference = body.ropes.rest
    coat.half = wp.vec3(half_x,half_y,.5*thickness+.003)
    coat.center = bcenter+wp.vec3(0.,0.,coat.half[2])
    scene.state[i] = body
    film[i] = coat
    # These tensors are used for the privileged critic and offline studies.
    com = weighted(p.mass,state.position)/mass-coat.center
    local_x,local_y = ca*com[0]+sa*com[1],-sa*com[0]+ca*com[1]
    scene.hidden[i,0] = mass/.4
    scene.hidden[i,1] = local_x/.06
    scene.hidden[i,2] = occupied
    scene.hidden[i,3] = local_y/.06
    scene.hidden[i,4] = core_angle
    scene.hidden[i,5] = p.friction
    scene.hidden[i,8] = body.ropes.rest[0]*15.
    scene.hidden[i,9] = body.ropes.rest[1]*15.
    scene.hidden[i,12] = hx*10.
    scene.hidden[i,13] = hy*10.
    audit[i,0] = 1.
    audit[i,1] = length
    audit[i,2] = width
    audit[i,3] = thickness
    audit[i,4] = mass
    audit[i,5] = density
    audit[i,6] = 2.*hx
    audit[i,7] = 2.*hy
    audit[i,8] = local_x
    audit[i,9] = local_y
    audit[i,10] = relative_yaw
    audit[i,11] = wp.min(free_x+.009-wp.abs(offset[0]),free_y+.009-wp.abs(offset[1]))
    audit[i,12] = ranges.front_of_bin-(cy+outer_y)
    audit[i,13] = occupied
    audit[i,14] = yaw
    audit[i,15] = .0
    audit[i,16] = p.friction
    audit[i,17] = reserve


def sample_domain(env, seed, base):
    if not hasattr(env,"domain_rows"):
        env.domain_rows = wp.empty((env.worlds,len(FIELDS)),dtype=float,device=env.device)
    settings = env.config["domain"]
    bounds = Bounds()
    bounds.length = wp.vec2(*settings["ood_length_m" if env.domain == "ood" else "length_m"])
    bounds.width = wp.vec2(*settings["width_m"])
    bounds.thickness = wp.vec2(*settings["ood_thickness_m" if env.domain == "ood" else "thickness_m"])
    bounds.mass = wp.vec2(*settings["book_mass_kg"])
    bounds.density = wp.vec2(*settings["density_kg_m3"])
    bounds.legacy_fraction = env.legacy_fraction
    if env.domain != "ood":
        bounds.exclude_length = wp.vec2(*settings["ood_length_m"])
    wall = env.model.geom("bin_wall_3")
    bounds.front_of_bin = float(wall.pos[1]-wall.size[1])
    env._launch(reset_continuous,env.worlds,env.scene,env.film,env.domain_rows,seed,base,bounds)


@wp.kernel
def fit_variable(bounds: wp.array2d[wp.vec4], headings: wp.array[wp.vec2], counts: wp.array2d[int],
                 endpoints: wp.array2d[wp.vec4], edge: wp.array2d[wp.vec2i],
                 previous: wp.array2d[float], first: bool, updated: wp.array2d[float],
                 good: wp.array[bool]):
    i = wp.tid()
    area = float(1.)
    selected = int(-1)
    pixels = int(0)
    for row in range(counts.shape[1]):
        pixels += counts[i,row]
    if pixels >= 140:
        for j in range(headings.shape[0]):
            shape = bounds[i,j]
            score = shape[2]*shape[3]
            if .064 < shape[2] and shape[2] < .197 and .042 < shape[3] and shape[3] < .150:
                if score < area:
                    area = score
                    selected = j
    good[i] = selected >= 0
    if selected < 0:
        for k in range(12):
            updated[i,k] = previous[i,k]
        return
    shape = wp.vec4(bounds[i,selected])
    axis = wp.vec2(headings[selected])
    side = wp.vec2(-axis[1],axis[0])
    mid = wp.vec2(shape[0],shape[1])
    half_x,half_y = shape[2],shape[3]
    if not first:
        support_x,support_y = wp.vec2(),wp.vec2()
        for row in range(counts.shape[1]):
            if counts[i,row] > 0:
                ends,visible = endpoints[i,row],edge[i,row]
                for j in range(2):
                    if visible[j] != 0:
                        delta = wp.vec2(ends[2*j],ends[2*j+1])-mid
                        u,v = wp.dot(delta,axis),wp.dot(delta,side)
                        support_x[int(u>=0.)] += wp.clamp(1.-wp.abs(wp.abs(u)-half_x)/.007,0.,1.)
                        support_y[int(v>=0.)] += wp.clamp(1.-wp.abs(wp.abs(v)-half_y)/.007,0.,1.)
        dx = wp.clamp(previous[i,9]-half_x,0.,.040)
        dy = wp.clamp(previous[i,10]-half_y,0.,.037)
        mid += axis*dx*(support_x[0]-support_x[1])/(support_x[0]+support_x[1]+1.)
        mid += side*dy*(support_y[0]-support_y[1])/(support_y[0]+support_y[1]+1.)
        half_x,half_y = wp.max(half_x,previous[i,9]-.004),wp.max(half_y,previous[i,10]-.004)
    updated[i,0] = mid[0]
    updated[i,1] = mid[1]
    updated[i,2] = HALF_Z_M
    updated[i,3] = axis[0]
    updated[i,4] = axis[1]
    updated[i,5] = 0.
    updated[i,6] = side[0]
    updated[i,7] = side[1]
    updated[i,8] = 0.
    updated[i,9] = half_x
    updated[i,10] = half_y
    updated[i,11] = HALF_Z_M


class WideTopSilhouette(TopSilhouette):
    def __init__(self, env):
        self.env = env
        resolution = (184,128)
        self.camera = AbcCameras(env,resolution,appearance=env.appearance,geometry_only=True,
                                 crop_top=True,top_fov_deg=21.5)
        self.nominal = env.legacy_camera.nominal
        headings = np.linspace(-.67,.67,105)
        self.heads = wp.array(np.column_stack((np.cos(headings),np.sin(headings))),
                              dtype=wp.vec2,device=env.device)
        self.top = self.camera.model.camera("abc_top").id
        self.endpoints = wp.empty((env.worlds,resolution[1]),dtype=wp.vec4,device=env.device)
        self.count = wp.empty((env.worlds,resolution[1]),dtype=int,device=env.device)
        self.edges = wp.empty(self.count.shape,dtype=wp.vec2i,device=env.device)
        self.bounds = wp.empty((env.worlds,len(headings)),dtype=wp.vec4,device=env.device)
        self.fitted = wp.empty((env.worlds,12),dtype=float,device=env.device)
        self.usable = wp.empty(env.worlds,dtype=bool,device=env.device)

    def fit(self, envelope, previous, boundary):
        e,c = self.env,self.camera
        # The simulated top silhouette has no thickness or local core bump.
        projected = envelope.clone()
        projected[:,2] = HALF_Z_M
        projected[:,11] = HALF_Z_M
        c.surface(projected)
        c.draw()
        c.degrade_mask(boundary)
        prior = self.nominal.expand(e.worlds,-1).contiguous() if previous is None else previous
        e._launch(project_rows,self.count.shape,c.mask,c.context.seg_data,c.context.ray,self.top,c.table,
                  c.d.cam_xpos,c.d.cam_xmat,c.width,self.endpoints,self.count,self.edges)
        e._launch(fit_bounds,self.bounds.shape,self.endpoints,self.count,self.heads,self.bounds)
        e._launch(fit_variable,e.worlds,self.bounds,self.heads,self.count,self.endpoints,self.edges,
                  wp.from_torch(prior),previous is None,self.fitted,self.usable)
        return e.own(self.fitted)

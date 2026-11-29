"""Top and Wrist rendering from the ABC camera poses, behind the optional CNN flag."""

from xml.etree import ElementTree as ET
import mujoco_warp as mjw
import numpy as np
import warp as wp

from ..policy_v4.vision import FLEX_ID, camera_rotation, model_skin, visual_scene
from ..robot.yam_model import build_yam_model, initial_state
from .parcel_appearance import mask_noise, material_normals, render_topology, shade, texture_pool

CAMERAS = ("abc_top","abc_wrist_b")
SIDE_CAMERA = "v5_demo_side"
WRIST_NEAR_M = .006
WRIST_OFFSET = wp.vec3(0.,.001,-.004)
WRIST_PITCH = -.035
wp.set_module_options({"enable_backward": False})


@wp.kernel
def view_pose(source_p: wp.array2d[wp.vec3], source_r: wp.array2d[wp.mat33],
              src: wp.array[int], dst: wp.array[int],
              target_p: wp.array2d[wp.vec3], target_r: wp.array2d[wp.mat33], close_range: bool,
              cropped: bool, crop_rotation: wp.mat33):
    world,view = wp.tid()
    if src[view] < 0:
        return
    p = wp.vec3(source_p[world,src[view]])
    r = wp.mat33(source_r[world,src[view]])
    if close_range and view == 1:
        p += r*WRIST_OFFSET
        pitch = wp.quat_from_axis_angle(wp.vec3(1.,0.,0.),WRIST_PITCH)
        r = r*wp.quat_to_matrix(pitch)
    if cropped and view == 0:
        r = crop_rotation
    target_p[world,dst[view]] = p
    target_r[world,dst[view]] = r


@wp.kernel
def visible_surface(geometry: wp.array2d[float], model: wp.array[wp.vec3], verts: wp.array2d[wp.vec3]):
    i,v = wp.tid()
    x = wp.vec3(geometry[i,3],geometry[i,4],geometry[i,5])
    y = wp.vec3(geometry[i,6],geometry[i,7],geometry[i,8])
    z = wp.cross(x,y)
    center = wp.vec3(geometry[i,0],geometry[i,1],geometry[i,2])
    p = model[v]
    verts[i,v] = (center+x*p[0]*geometry[i,9]/.111+y*p[1]*geometry[i,10]/.083+
                  z*(p[2]-.012)*geometry[i,11]/.012)


@wp.kernel
def rgba_mask(rgb: wp.array2d[wp.uint32], seg: wp.array2d[wp.vec2i], width: int, height: int,
              pixels: wp.array4d[wp.uint8]):
    world, view, p = wp.tid()
    xy = view*width*height+p
    rgba = rgb[world,xy]
    for channel in range(3):
        pixels[world,view,channel,p] = wp.uint8((rgba >> wp.uint32(8*(2-channel))) & wp.uint32(255))
    item = seg[world,xy]
    pixels[world,view,3,p] = wp.uint8(255*int(item[0]==0 and item[1]==FLEX_ID))


class AbcCameras:
    def __init__(self, env, resolution=(96,54), *, close_range=False,
                 appearance=None, geometry_only=False, crop_top=False, side_view=False, top_fov_deg=17.):
        self.env = env
        self.close_range = close_range
        self.appearance = appearance
        self.geometry_only = geometry_only
        self.crop_top = crop_top
        self.crop_rotation = wp.mat33()
        self.cameras = CAMERAS[:1] if geometry_only else CAMERAS + ((SIDE_CAMERA,) if side_view else ())
        self.width,self.height = resolution

        def scene(root):
            visual_scene(root)
            if side_view:
                ET.SubElement(root.find("worldbody"),"camera",name=SIDE_CAMERA,pos=".61 -.145 .175",
                              xyaxes="0 1 0 0 0 1",fovy="44")

        _,model = build_yam_model(env.yam.config,add_scene=scene)
        if model.ngeom != env.model.ngeom or any(
                model.geom(i).name != env.model.geom(i).name for i in range(model.ngeom)):
            raise RuntimeError("ABC renderer and physics geometry must align")
        self.model = model
        if close_range:
            model.vis.map.znear = WRIST_NEAR_M / model.stat.extent
        if crop_top:
            top = model.camera(CAMERAS[0]).id
            model.cam_fovy[top] = top_fov_deg
            rotation = camera_rotation(model.cam_pos[top],np.array([-.035,-.220,.012]))
            self.crop_rotation = wp.mat33(*rotation.ravel())
        self.m = mjw.put_model(model)
        self.d = mjw.put_data(model,initial_state(model,env.yam.config),
                              nworld=env.worlds,nconmax=12,njmax=20)
        self.d.geom_xpos = env.yam.data.geom_xpos
        self.d.geom_xmat = env.yam.data.geom_xmat
        self.src = wp.array([env.model.camera(s).id if s != SIDE_CAMERA else -1 for s in self.cameras],
                            dtype=int,device=env.device)
        self.dst = wp.array([model.camera(s).id for s in self.cameras],dtype=int,device=env.device)
        self.mesh = wp.array(model_skin()[0],dtype=wp.vec3,device=env.device)
        self.context = mjw.create_render_context(model,env.worlds,cam_res=resolution,cam_active=list(self.cameras),
                       render_rgb=not geometry_only,render_seg=True,render_depth=False,use_textures=False,
                       enabled_geom_groups=[0,1,2],enable_specular=False, background_color=(.10,.13,.16,1.))
        self.table = model.geom("table").id
        if not geometry_only:
            self.output = wp.empty((env.worlds,len(self.cameras),4,self.width*self.height),
                                   dtype=wp.uint8,device=env.device)
        if appearance is not None:
            self.mask = wp.empty((env.worlds,self.width*self.height),dtype=wp.uint8,device=env.device)
            if not geometry_only:
                self.texture_bank = texture_pool(env.device.alias)
                self.texture_faces,self.normal_neighbors = render_topology(model,env.device)
                self.normals = wp.empty_like(self.d.flexvert_xpos)

    def surface(self, geometry):
        self.env._launch(visible_surface,self.d.flexvert_xpos.shape,
                         wp.from_torch(geometry.contiguous()),self.mesh,self.d.flexvert_xpos)

    def draw(self):
        e,d = self.env,self.d
        sim = e.yam.data
        e._launch(view_pose,(e.worlds,len(self.cameras)),sim.cam_xpos,sim.cam_xmat,
                  self.src,self.dst,d.cam_xpos,d.cam_xmat,self.close_range,self.crop_top,self.crop_rotation)
        mjw.refit_bvh(self.m,d,self.context)
        mjw.render(self.m,d,self.context)

    def render(self, boundary=0):
        self.draw()
        e = self.env
        c = self.context
        if self.appearance is None:
            e._launch(rgba_mask,(e.worlds,len(self.cameras),self.width*self.height),c.rgb_data,c.seg_data,
                      self.width,self.height,self.output)
        else:
            self.degrade_mask(boundary)
            e._launch(material_normals,self.normals.shape,self.d.flexvert_xpos,
                      self.normal_neighbors,self.normals)
            e._launch(shade,(e.worlds,len(self.cameras),self.width*self.height),c.rgb_data,c.seg_data,c.ray,
                      self.d.cam_xpos,self.d.cam_xmat,self.dst,c.flex_bvh_id,c.flex_group_root,
                      self.table,self.appearance,*self.texture_bank,self.texture_faces,self.normals,
                      self.mask,self.output)
        return e.own(self.output).reshape(e.worlds,len(self.cameras),4,self.height,self.width)

    def degrade_mask(self, boundary):
        e = self.env
        e._launch(mask_noise,self.mask.shape,self.context.seg_data,self.appearance,
                  self.width,self.height,boundary,self.mask)

    def capture(self, geometry, boundary=0):
        self.surface(geometry)
        return self.render(boundary)

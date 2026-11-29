"""GPU camera rendering of the robot, table, basket and an opaque proxy outer skin."""

from xml.etree import ElementTree as ET

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp

from ..envs.surrogate_scene import Scene
from ..envs.surrogate_kernels import weighted
from ..robot.abc_workcell import add_workcell
from ..robot.yam_model import build_yam_model, initial_state

SIZE = 128
FOV = 43.
FOCAL = float(SIZE / (2 * np.tan(np.deg2rad(FOV / 2))))
CAMERA = "v4_workspace"
CAMERA_POS = (.37, -.318, .575)
CAMERA_TARGET = (-.030, -.148, .018)
SURFACE_Z = .013
FLEX_ID = int(mujoco.mjtObj.mjOBJ_FLEX)
GEOM_ID = int(mujoco.mjtObj.mjOBJ_GEOM)
wp.set_module_options({"enable_backward": False})


def model_skin():
    """Rounded, sewn two-ply mesh based on the topology of the V3 replay skin."""
    nx, ny = 13, 11
    x, y = np.meshgrid(np.linspace(-.111, .111, nx), np.linspace(-.083, .083, ny))
    xy = np.stack((x.ravel(), y.ravel()), axis=1)
    edge = np.maximum(np.abs(xy) - [.099, .071], 0.)
    xy -= np.sign(xy) * edge * (1 - .012 / np.maximum(np.linalg.norm(edge, axis=1, keepdims=True), .012))
    n = len(xy)
    rim = [*range(nx), *range(2 * nx - 1, n, nx), *range(n - 2, n - nx - 1, -1),
           *range(n - 2 * nx, 0, -nx)]
    faces = []
    for row in range(ny - 1):
        for col in range(nx - 1):
            a = row * nx + col
            b, c, d = a + 1, a + nx, a + nx + 1
            faces.extend(((a, b, d), (a, d, c), (a+n, d+n, b+n), (a+n, c+n, d+n)))
    for a, b in zip(rim, rim[1:] + rim[:1], strict=True):
        faces.extend(((a, a+n, b), (b, a+n, b+n)))
    envelope = np.clip((.111 - np.abs(xy[:, 0])) / .023, 0., 1.)
    envelope *= np.clip((.083 - np.abs(xy[:, 1])) / .022, 0., 1.)
    envelope = envelope**2 * (3 - 2 * envelope)
    crease = .0012 * np.sin(190 * xy[:, 0] + 74 * xy[:, 1]) * np.sin(35 * xy[:, 1] + 1.)
    middle = .010 + envelope * (.004 + crease)
    half_gap = .0009 + .008 * envelope
    points = np.vstack((np.c_[xy, middle + half_gap], np.c_[xy, middle - half_gap]))
    return points, np.asarray(faces, dtype=np.int32)


def camera_rotation(position, target):
    backward = position - target
    backward /= np.linalg.norm(backward, axis=-1, keepdims=True)
    right = np.cross([0., 1., 0.], backward)
    right /= np.linalg.norm(right, axis=-1, keepdims=True)
    return np.stack((right, np.cross(backward, right), backward), axis=-1)


def visual_scene(root):
    add_workcell(root)
    points, faces = model_skin()
    def values(array):
        return " ".join(map(str, np.asarray(array).ravel()))

    rotation = camera_rotation(np.asarray(CAMERA_POS), np.asarray(CAMERA_TARGET))
    world = root.find("worldbody")
    ET.SubElement(world, "camera", name=CAMERA, pos=values(CAMERA_POS),
                  xyaxes=values(rotation[:, :2].T), fovy=str(FOV))
    ET.SubElement(world, "light", name="v4_fill", pos="-.24 -.39 .46",
                  diffuse=".72 .72 .72", ambient=".32 .32 .32", castshadow="false")
    # MJWarp requires a nonrigid flex for ray tracing. Its visual scene
    # has no integrator. Every vertex is overwritten immediately before rendering.
    driver = ET.SubElement(world, "body", name="v4_visual_only_driver")
    ET.SubElement(driver, "joint", type="slide", axis="0 0 1")
    ET.SubElement(driver, "inertial", pos="0 0 0", mass=".001", diaginertia=".001 .001 .001")
    flex = ET.SubElement(ET.SubElement(root, "deformable"), "flex", name="opaque_bag_skin",
                         dim="2", body=" ".join(["world"] * (len(points)-1) + ["v4_visual_only_driver"]),
                         vertex=values(points), element=values(faces),
                         rgba=".33 .68 .68 1", radius=".0005")
    ET.SubElement(flex, "contact", contype="0", conaffinity="0", selfcollide="none")


@wp.kernel
def skin_pose(scene: Scene, layout: wp.array2d[float], rest: wp.array[wp.vec3],
              tips: wp.array2d[wp.vec3], rotations: wp.array2d[wp.mat33], site: int,
              verts: wp.array2d[wp.vec3]):
    env, v = wp.tid()
    world = scene.state[env]
    # This is the same bulk translation used by the surrogate's exterior
    # footprint. Local block positions, mass, slack and tension do not shape it.
    drift = weighted(wp.vec4(.25), world.blocks.position) - world.initial_core_center
    x = wp.vec3(layout[env, 3], layout[env, 4], 0.)
    y = wp.vec3(layout[env, 6], layout[env, 7], 0.)
    point = rest[v]
    xy = world.center + drift + x * point[0] + y * point[1]
    xy[2] += point[2]

    # Cosmetic bounded pressing by the externally visible fingertip geometry.
    # This surface carries no forces and does not encode solver contact or grip state.
    tip = tips[env, site]
    direction = rotations[env, site] * wp.vec3(0., 0., 1.)
    foot = tip + .008 * direction
    delta = foot - xy
    depth = wp.clamp(-delta[2], 0., .009)
    if scene.stage[env] >= 1 and scene.stage[env] <= 3:
        xy[2] -= depth * wp.exp(-(delta[0]*delta[0] + delta[1]*delta[1]) / .00115)
    floor = .0005
    if wp.abs(xy[0] + .03) < .20 and wp.abs(xy[1] - .03) < .145:
        floor = .0045
    xy[2] = wp.max(floor, xy[2])
    verts[env, v] = xy


@wp.kernel
def pack_pixels(color: wp.array2d[wp.uint32], segmentation: wp.array2d[wp.vec2i],
                style: wp.array2d[float], table: int, seed: int, frame: int,
                output: wp.array3d[wp.uint8]):
    env, pixel = wp.tid()
    tag = segmentation[env, pixel]
    bag = tag[1] == FLEX_ID and tag[0] == 0
    bench = tag[1] == GEOM_ID and tag[0] == table
    noise = float(0.)
    if style[env, 6] > 0.:
        rng = wp.rand_init(seed + 6689 * frame, env * 23003 + pixel)
        noise = wp.randn(rng) * style[env, 6]
    packed = color[env, pixel]
    for channel in range(3):
        value = float((packed >> wp.uint32(8 * (2-channel))) & wp.uint32(255))
        if bag:
            value *= style[env, channel]
        if bench:
            value *= style[env, 3 + channel]
        output[env, channel, pixel] = wp.uint8(wp.clamp(value + noise, 0., 255.))
    output[env, 3, pixel] = wp.uint8(255 * int(bag))


class Camera:
    def __init__(self, env):
        self.env = env
        self.transferred_bytes = 0
        _, model = build_yam_model(env.yam.config, add_scene=visual_scene)
        if model.ngeom != env.model.ngeom or any(
                model.geom(i).name != env.model.geom(i).name for i in range(model.ngeom)):
            raise RuntimeError("Render/physics geom order differs")
        self.model = model
        self.id = model.camera(CAMERA).id
        self.light = model.light("v4_fill").id
        self.table = model.geom("table").id
        self.m = mjw.put_model(model, {"light_diffuse": env.worlds})
        self.d = mjw.put_data(model, initial_state(model, env.yam.config), nworld=env.worlds,
                              nconmax=12, njmax=20)
        self.d.geom_xpos = env.yam.data.geom_xpos
        self.d.geom_xmat = env.yam.data.geom_xmat
        self.rest = wp.array(model_skin()[0], dtype=wp.vec3, device=env.device)
        self.context = mjw.create_render_context(
            model, env.worlds, cam_res=(SIZE, SIZE), cam_active=[self.id], render_rgb=True,
            render_depth=False, render_seg=True, use_textures=False, enabled_geom_groups=[0, 1, 2],
            enable_specular=False, background_color=(.10, .13, .16, 1.))
        self.pixels = wp.empty((env.worlds, 4, SIZE * SIZE), dtype=wp.uint8, device=env.device)

    def reset(self, seed, base_id, randomized):
        n = self.env.worlds
        rng = np.random.default_rng(np.random.SeedSequence([seed, base_id, 85426]))
        cam_pos = np.broadcast_to(self.model.cam_pos, (n, *self.model.cam_pos.shape)).copy()
        cam_mat = np.broadcast_to(np.eye(3), (n, self.model.ncam, 3, 3)).copy()
        light_pos = np.broadcast_to(self.model.light_pos, (n, *self.model.light_pos.shape)).copy()
        light_diffuse = np.broadcast_to(self.model.light_diffuse, (n, *self.model.light_diffuse.shape)).copy()
        style = np.ones((n, 7), dtype=np.float32)
        style[:, 6] = 0.
        mask = np.zeros(n, dtype=np.int8)
        target = np.broadcast_to(CAMERA_TARGET, (n, 3)).copy()
        if randomized:
            cam_pos[:, self.id] += rng.uniform(-.006, .006, (n, 3))
            target[:, :2] += rng.uniform(-.009, .009, (n, 2))
            light_pos[:, self.light] += rng.uniform(-.135, .135, (n, 3))
            light_diffuse[:, self.light] *= rng.uniform(.75, 1.20, (n, 1))
            style[:, :3] = rng.uniform(.77, 1.25, (n, 3))
            style[:, 3:6] = rng.uniform(.86, 1.16, (n, 3))
            style[:, 6] = rng.uniform(.6, 2.1, n)
            mask = rng.choice([-1, 0, 1], n, p=[.12, .76, .12]).astype(np.int8)
        cam_mat[:, self.id] = camera_rotation(cam_pos[:, self.id], target)
        dev = self.env.device
        self.seed = (seed + base_id) % (2**31 - 1)
        self.frame = 0
        self.style = wp.array(style, dtype=float, device=dev)
        self.morph = torch.as_tensor(mask, device=self.env.torch_device)
        self.position = torch.as_tensor(cam_pos[:, self.id], dtype=torch.float32, device=self.env.torch_device)
        self.rotation = torch.as_tensor(cam_mat[:, self.id], dtype=torch.float32, device=self.env.torch_device)
        self.transferred_bytes += (cam_pos.nbytes + cam_mat.nbytes + light_pos.nbytes +
                                   light_diffuse.nbytes + style.nbytes)
        for dest, src in ((self.d.cam_xpos, cam_pos), (self.d.cam_xmat, cam_mat),
                          (self.d.light_xpos, light_pos), (self.m.light_diffuse, light_diffuse)):
            wp.copy(dest, wp.array(src, dtype=dest.dtype, device=dev))

    def capture(self):
        env = self.env
        sim = env.yam.data
        env._launch(skin_pose, self.d.flexvert_xpos.shape, env.scene, env.layout, self.rest,
                    sim.site_xpos, sim.site_xmat, env.yam.robot.site, self.d.flexvert_xpos)
        mjw.refit_bvh(self.m, self.d, self.context)
        mjw.render(self.m, self.d, self.context)
        env._launch(pack_pixels, (env.worlds, SIZE*SIZE), self.context.rgb_data, self.context.seg_data,
                    self.style, self.table, self.seed, self.frame, self.pixels)
        self.frame += 1
        image = env.tensor(self.pixels).clone().reshape(env.worlds, 4, SIZE, SIZE)
        return image

    def geometry(self, image, fallback=None):
        """Unproject visible bag mask onto the calibrated nominal top plane."""
        mask = (image[:, 3] > 0).flatten(1).float()
        axis = (torch.arange(SIZE, device=image.device) + .5 - SIZE/2) / FOCAL
        row, col = torch.meshgrid(-axis, axis, indexing="ij")
        ray = torch.stack((col, row, -torch.ones_like(row)), -1).reshape(-1, 3)
        directions = ray @ self.rotation.transpose(1, 2)
        points = self.position[:, None, :2] + directions[..., :2] * (
            (SURFACE_Z - self.position[:, None, 2]) / directions[..., 2])[..., None]
        count = mask.sum(1)
        inside = mask.bool()
        # Fit the envelope of the visible silhouette. A centrally occluding
        # wrist shifts the area centroid even when all envelope edges remain visible.
        bounds = []
        angles = (-.09, -.06, -.03, 0., .03, .06, .09)
        for angle in angles:
            c, s = np.cos(angle), np.sin(angle)
            x = points[..., 0]*c + points[..., 1]*s
            y = -points[..., 0]*s + points[..., 1]*c
            lo_x, hi_x = x.masked_fill(~inside, 1.).amin(1), x.masked_fill(~inside, -1.).amax(1)
            lo_y, hi_y = y.masked_fill(~inside, 1.).amin(1), y.masked_fill(~inside, -1.).amax(1)
            center_x, center_y = .5*(lo_x+hi_x), .5*(lo_y+hi_y)
            bounds.append(torch.stack((center_x*c-center_y*s, center_x*s+center_y*c,
                                       .5*(hi_x-lo_x), .5*(hi_y-lo_y)), 1))
        bounds = torch.stack(bounds, 1)
        best = (bounds[..., 2] * bounds[..., 3]).argmin(1)
        geometry = bounds[torch.arange(len(best), device=image.device), best]
        center, half_x, half_y = geometry[:, :2], geometry[:, 2], geometry[:, 3]
        angle = image.new_tensor(angles, dtype=torch.float32)[best]
        c, s = angle.cos(), angle.sin()
        z = torch.zeros_like(c)
        geometry = torch.stack((center[:, 0], center[:, 1], z + .012, c, s, z,
                                -s, c, z, half_x.clamp(.088, .128), half_y.clamp(.067, .099),
                                z + .012), 1)
        if fallback is None:
            fallback = geometry.new_tensor([-.030, -.225, .012, 1., 0., 0., 0., 1., 0., .111, .083, .012])
        usable = (count > 500) & (half_x > .065) & (half_y > .055)
        return torch.where(usable[:, None], geometry, fallback), usable

    def augment_mask(self, image):
        import torch.nn.functional as F
        mask = image[:, 3:4].float()
        dilated = F.max_pool2d(mask, 3, 1, 1)
        eroded = -F.max_pool2d(-mask, 3, 1, 1)
        mode = self.morph[:, None, None, None]
        image[:, 3:4] = torch.where(mode < 0, eroded, torch.where(mode > 0, dilated, mask)).byte()
        return image

    @staticmethod
    def calibration():
        return dict(resolution=[SIZE, SIZE], fx=FOCAL, fy=FOCAL, cx=SIZE/2, cy=SIZE/2,
                    position_m=list(CAMERA_POS),
                    rotation_world_from_mujoco_camera=camera_rotation(
                        np.asarray(CAMERA_POS), np.asarray(CAMERA_TARGET)).tolist(),
                    axes="right, up, backward", depth_observation=False, mask_surface="opaque_bag_skin",
                    geometry_reference_top_plane_m=SURFACE_Z)

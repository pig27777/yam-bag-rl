"""Interventions and render comparisons isolated from training observations."""

from dataclasses import replace

import imageio_ffmpeg
import mujoco_warp as mjw
import numpy as np
from PIL import Image, ImageDraw
import torch
import warp as wp

from ..envs import surrogate_control as control
from ..policy_v4.artifacts import PHASES, font
from ..policy_v4.rollouts import intervention, policy_try
from ..policy_v4.vision import camera_rotation, pack_pixels
from .history import MOVE_SCALE

wp.set_module_options({"enable_backward": False})


@torch.no_grad()
def shuffle_history(seq):
    cut = seq.at(1).history.shape[1]
    return replace(seq, history=torch.cat((seq.history[:, :cut].roll(1, 0), seq.history[:, cut:]), 1),
                   valid=torch.cat((seq.valid[:, :cut].roll(1, 0), seq.valid[:, cut:]), 1),
                   phase=torch.cat((seq.phase[:, :cut].roll(1, 0), seq.phase[:, cut:]), 1),
                   timestamps=torch.cat((seq.timestamps[:, :cut].roll(1, 0), seq.timestamps[:, cut:]), 1))


@torch.no_grad()
def adaptations(actor, seq, active, seed):
    first, boundary = seq.at(0), seq.at(1)
    previous = seq.actions[:, 0]
    _, _, h0, initial = actor(first, torch.zeros_like(previous), 0)
    current = actor(boundary, previous, 1, h0, initial)[0].tanh()
    alternate = actor(shuffle_history(seq).at(1), previous, 1, h0, initial)[0].tanh()
    move = ((current[:, 9:12]-alternate[:, 9:12])*current.new_tensor(MOVE_SCALE)).norm(dim=1)*1000.
    turn = ((current[:, 3:6]-alternate[:, 3:6])*.12).norm(dim=1)
    out = intervention(actor, seq)
    values = move[active].cpu().numpy()
    rng = np.random.default_rng(seed)
    if len(values):
        # Bootstrap the per-state change. The original unmasked intervention
        # remains available for direct comparison with the archived report.
        estimates = values[rng.integers(len(values), size=(2000, len(values)))].mean(1)
        out.update(active_only_mean_delta_mm=float(values.mean()),
                   active_only_ci95_mm=np.quantile(estimates, [.025, .975]).tolist(),
                   active_rotation_delta_rad=float(turn[active].mean()))
    return out | dict(n_stage2_enabled=int(active.sum()), n=len(active))


@wp.kernel
def redistribute_mass(scene: control.Scene):
    i = wp.tid()
    body = scene.state[i]
    body.payload.mass = wp.vec4(body.payload.mass[3], body.payload.mass[2],
                               body.payload.mass[0], body.payload.mass[1])
    scene.state[i] = body


class ComparisonCamera:
    """One fixed oblique view used for both surfaces at the same simulation tick."""

    def __init__(self, env):
        self.env = env
        camera = env.camera
        self.size = 320
        self.context = mjw.create_render_context(
            camera.model, env.worlds, cam_res=(self.size, self.size), cam_active=[camera.id],
            render_rgb=True, render_depth=False, render_seg=True, use_textures=False,
            enabled_geom_groups=[0, 1, 2], enable_specular=False, background_color=(.10, .13, .16, 1.))
        position, target = np.array([.54, -.53, .39]), np.array([-.105, -.15, .133])
        positions = np.broadcast_to(camera.model.cam_pos, (env.worlds, camera.model.ncam, 3)).copy()
        rotations = np.broadcast_to(np.eye(3), (env.worlds, camera.model.ncam, 3, 3)).copy()
        positions[:, camera.id] = position
        rotations[:, camera.id] = camera_rotation(position, target)
        self.pos = wp.array(positions, dtype=wp.vec3, device=env.device)
        self.rot = wp.array(rotations, dtype=wp.mat33, device=env.device)
        self.pixels = wp.empty((env.worlds, 4, self.size**2), dtype=wp.uint8, device=env.device)

    def read(self):
        env, camera = self.env, self.env.camera
        data = camera.d
        pos, rot, mesh = data.cam_xpos, data.cam_xmat, data.flexvert_xpos
        env.skin.update()
        out = []
        try:
            data.cam_xpos, data.cam_xmat = self.pos, self.rot
            for surface in (mesh, env.skin.vertices):
                data.flexvert_xpos = surface
                mjw.refit_bvh(camera.m, data, self.context)
                mjw.render(camera.m, data, self.context)
                env._launch(pack_pixels, (env.worlds, self.size**2), self.context.rgb_data, self.context.seg_data,
                            camera.style, camera.table, camera.seed, camera.frame, self.pixels)
                out.append(env.tensor(self.pixels).reshape(env.worlds, 4, self.size, self.size)[:, :3].cpu().numpy())
        finally:
            data.cam_xpos, data.cam_xmat, data.flexvert_xpos = pos, rot, mesh
        return out


@torch.no_grad()
def render_demo(env, actor, output, *, scorer=None, oblique=False):
    """Use one simulator trajectory and both renderers at the exact same ticks."""
    records = []
    view = ComparisonCamera(env) if oblique else None

    def record(phase, public, current):
        # _video has just populated the original surface and image. Neither
        # this diagnostic result nor its surface is returned to policy_try.
        legacy = env.tensor(env.camera.d.flexvert_xpos).clone()
        if view is None:
            deformed = env.skin.capture()
            images = (public[:, :3].cpu().numpy(), deformed[:, :3].cpu().numpy())
        else:
            images = view.read()
        new = env.tensor(env.skin.vertices).clone()
        mid = new.shape[1] // 2
        anchored = (new - legacy).norm(dim=-1).amax(1)
        low = ((legacy[:, mid:, 2]-new[:, mid:, 2]).amax(1)).clamp_min(0.)
        records.append((phase, *images, anchored.cpu().numpy(), low.cpu().numpy()))

    env.demo_hook = record
    seq, candidates, _ = policy_try(env, 82171, 608_004, actor, training=False, deterministic=True)
    picks = (torch.full((env.worlds,), env.best_fixed, device=env.torch_device)
             if scorer is None else scorer(seq, candidates).argmax(1))
    outcome = env.execute(picks)
    env.demo_hook = None
    successful = np.flatnonzero(outcome["task_success"].cpu().numpy())
    if not len(successful):
        raise RuntimeError("The fixed demonstration batch contains no successful lifts")
    world = int(max(successful, key=lambda k: max(frame[3][k] for frame in records)))
    text = font(19)
    small = font(14)
    image_size = 352
    tile_size = (752, 416)

    def tile(frame):
        phase, legacy, new, deformation, lower = frame
        panel = Image.new("RGB", tile_size, "#192129")
        draw = ImageDraw.Draw(panel)
        draw.text((14, 7), PHASES[phase], font=text, fill="#e8f5ff")
        draw.text((14, 382), f"Vertex shift max {1000*deformation[world]:.1f} mm     "
                  f"Lower surface drop max {1000*lower[world]:.1f} mm", font=small, fill="#b2d7df")
        for j, (title, data) in enumerate((("Archived render", legacy), ("Proxy-driven deformation", new))):
            x = 14 + j*370
            img = Image.fromarray(data[world].transpose(1, 2, 0))
            panel.paste(img.resize((image_size, 320), Image.Resampling.NEAREST), (x, 56))
            draw.text((x, 33), title, font=small, fill="#d9f1ff")
        return panel

    rows = []
    for phase in (control.PRESS, control.LIFT, control.TRANSPORT):
        group = [k for k in records if k[0] == phase]
        rows.append(max(group, key=lambda frame: frame[3][world]))
    panel = Image.new("RGB", (tile_size[0], tile_size[1]*len(rows)), "#192129")
    for i, frame in enumerate(rows):
        panel.paste(tile(frame), (0, i*tile_size[1]))
    name = "skin_oblique_comparison" if oblique else "skin_comparison"
    panel.save(output / (name + ".png"))
    writer = imageio_ffmpeg.write_frames(str(output / (name + ".mp4")), tile_size,
                                         fps=8, codec="libx264", macro_block_size=16)
    writer.send(None)
    try:
        for frame in records:
            writer.send(np.asarray(tile(frame)))
    finally:
        writer.close()

    # Render with only hidden masses redistributed, holding public scene,
    # sensor history, robot and every block coordinate constant. Use a render
    # before and after the edit rather than advancing the simulator.
    public_before = env.camera.capture()
    env.skin.update()
    skin_before = env.tensor(env.skin.vertices).clone()
    snapshot = wp.clone(env.scene.state)
    try:
        env._launch(redistribute_mass, env.worlds, env.scene)
        env.skin.update()
        mass_only = (env.tensor(env.skin.vertices) - skin_before).norm(dim=-1).max()
        env.skin.capture()
        public_after = env.camera.capture()
    finally:
        wp.copy(env.scene.state, snapshot)
    public_same = torch.equal(public_before, public_after)
    if not public_same or not bool(mass_only > 0.):
        raise RuntimeError("Mass-only intervention did not isolate diagnostic mesh from policy pixels")

    return dict(initial_state=608_004 + world, rendered_ticks=len(records),
                candidate=int(picks[world]), selection="fixed" if scorer is None else "trained",
                oblique=oblique,
                success=True, diagnostic_only=True, policy_pixels_mass_invariant=public_same,
                mass_only_max_vertex_change_mm=float(mass_only)*1000,
                max_vertex_displacement_mm=1000*float(max(frame[3][world] for frame in records)),
                max_lower_surface_drop_mm=1000*float(max(frame[4][world] for frame in records)),
                stage_max_displacement_mm={PHASES[k[0]]:float(1000*k[3][world]) for k in rows},
                finite=all(np.isfinite(k[3]).all() for k in records))

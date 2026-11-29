"""Matched, offline material and sensor diagnostics. No policy training."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from xml.etree import ElementTree as ET

import imageio_ffmpeg
import mujoco_warp as mjw
import numpy as np
from PIL import Image, ImageDraw
import torch
import warp as wp

from ..envs import surrogate_control as phases
from ..envs.surrogate_env import PHASE_TICKS
from ..envs.surrogate_run import REGIMES
from ..envs.surrogate_v5 import V5Environment
from ..envs.surrogate_v5_physics import public_geometry
from ..policy_v4.artifacts import font
from ..policy_v4.vision import model_skin, visual_scene
from ..policy_v4_iter.memory import MemoryGuard
from ..policy_v4_iter.skin import deform_skin
from ..robot.yam_model import build_yam_model, initial_state
from .bag_skin import BagSkin, PadBoxes, basis, mesh_edges, yaw_matrix
from .evaluation import CHECK_BASE, CHECK_SEED, film_state
from .models import EFF, KIN, Critic, Policy
from .rollout import collect_prefix
from .vision import AbcCameras, WRIST_NEAR_M, WRIST_OFFSET, WRIST_PITCH

# Match the same development initial states using physically supported bites
# after pad and hard-content contact was aligned.
CASES = (("State 9120000", 126317, 9120000, 12, "none"),
         ("Flat full", CHECK_SEED, CHECK_BASE + 3, 19, "fixed"),
         ("Loose eccentric", CHECK_SEED, CHECK_BASE, 0, "fixed"))
KEYS = ("Close", "Lift", "Hold 1.0 s")
CORNERS = (0, 12, 130, 142)
DT_FRAME = .04
HOLD_FRAMES = 25
OUTPUT = Path("runs/fix-v5-bag-physics")
POINTS, FACES = model_skin()
EDGE = mesh_edges(FACES)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


class AuditMemory(MemoryGuard):
    """Device ceiling for diagnostics sharing a process with other tests."""

    def __enter__(self):
        self.initial_mib, _ = self.read()
        self.record()
        self.thread.start()
        return self

    def result(self, status):
        result = super().result(status)
        del result["admission_max_mib"], result["torch_allocator_cap_mib"]
        return result


class CleanEnvironment(V5Environment):
    def _reset_device(self, seed, base_id, training, fixed_regimes):
        super()._reset_device(seed, base_id, training, fixed_regimes)
        t = self.telemetry
        for field in (t.bias, t.deadband, t.noise, t.sensor_delay, t.control_delay, t.dropout):
            field.zero_()
        t.gain.fill_(1.)
        t.alpha.fill_(1.)


def history_diagnosis(device, environment, transform=None, *, include_gated=False):
    # Same initialization, actions, split, feature reduction and small offline
    # classifier as the archived H_try. Reset the RNG for each intervention.
    torch.manual_seed(56193)
    policy = Policy().to(device)
    critic = Critic().to(device)
    env = environment(256, device, effort_tare=False)
    gen = torch.Generator(device=device).manual_seed(173038)
    features, labels, valid, contact, cutoff, unload, step1, availability = [], [], [], [], [], [], [], []
    for i, mode in enumerate(("fixed", "random")):
        probe = collect_prefix(env, policy, 56103+i, 3_120_000+i*256, generator=gen, probe=mode, training=True)
        hist = probe.inputs.end
        mask = hist.valid & ((hist.phase == phases.PRESS) | (hist.phase == phases.SWEEP))
        x = hist.history if transform is None else transform(hist)
        count = mask.sum(1, keepdim=True).clamp_min(1)
        mean = (x * mask[..., None]).sum(1) / count
        peak = (x.abs() * mask[..., None]).amax(1)
        std = (((x-mean[:, None]).square() * mask[..., None]).sum(1) / count).sqrt()
        features.append(torch.stack((mean, peak, std), 1))
        labels.append(env.own(env.scene.regime).long())
        valid.append(probe.private[:, 2, 47] == 0)
        audit = env.scene.audits.numpy()
        contact.extend(audit["probe_contact"].tolist())
        cutoff.extend(audit["cutoff"].tolist())
        unload.append(int(probe.step0_unload.sum()))
        step1.append(int(probe.active.sum()))
        availability.append(hist.effort_valid)
    x, y, ok = torch.cat(features), torch.cat(labels), torch.cat(valid)
    # The archived cohort is fully valid. Keep the same cohort membership
    # across sensor variants and expose any physics-invalid observations.
    indices = torch.randperm(len(y), device=device, generator=gen)
    train, test = indices[:384], indices[384:]
    metrics, standardized = {}, {}

    def score(result):
        matrix = torch.bincount(4 * y[test] + result, minlength=16).reshape(4, 4).cpu().numpy()
        return dict(accuracy=float(np.trace(matrix) / matrix.sum()), confusion=matrix.tolist())

    for key, cols in (("kin_only", KIN), ("effort_only", EFF), ("full", KIN + EFF)):
        z = x[:, :, list(cols)].flatten(1)
        z = ((z - z[train].mean(0)) / z[train].std(0, unbiased=False).clamp_min(.004)).clamp(-8., 8.)
        standardized[key] = z
        net = torch.nn.Sequential(torch.nn.Linear(z.shape[1], 64), torch.nn.SiLU(), torch.nn.Linear(64, 4)).to(device)
        opt = torch.optim.Adam(net.parameters(), lr=.002, weight_decay=.005)
        for _ in range(30):
            for ids in train[torch.randperm(len(train), device=device, generator=gen)].split(64):
                loss = torch.nn.functional.cross_entropy(net(z[ids]), y[ids])
                opt.zero_grad()
                loss.backward()
                opt.step()
        with torch.no_grad():
            metrics[key] = score(net(z[test]).argmax(1))
            if key == "kin_only":
                kin_logits = net(z)
    if include_gated:
        available = torch.cat(availability).float()
        effort = torch.cat((standardized["effort_only"], available), dim=1)
        restore = torch.nn.Sequential(torch.nn.Linear(effort.shape[1],32), torch.nn.SiLU(),
                                      torch.nn.Linear(32,4)).to(device)
        gate = torch.nn.Linear(effort.shape[1],1).to(device)
        torch.nn.init.zeros_(gate.weight)
        torch.nn.init.constant_(gate.bias,-3.5)
        optimizer = torch.optim.AdamW([*restore.parameters(),*gate.parameters()],lr=.002,weight_decay=.01)
        for _ in range(30):
            for ids in train[torch.randperm(len(train),device=device,generator=gen)].split(64):
                added = restore(effort[ids])
                weight = gate(effort[ids]).sigmoid()*available[ids].mean(1,keepdim=True)
                cost = torch.nn.functional.cross_entropy(kin_logits[ids]+weight*added,y[ids])
                objective = cost+.01*added.square().mean()
                optimizer.zero_grad()
                objective.backward()
                optimizer.step()
        with torch.no_grad():
            weight = gate(effort[test]).sigmoid()*available[test].mean(1,keepdim=True)
            got = kin_logits[test]+weight*restore(effort[test])
            metrics["gated_full"] = dict(**score(got.argmax(1)), mean_effort_gate=float(weight.mean()))
    return dict(labels=list(REGIMES), attempts=len(y), train=len(train), test=len(test), valid=int(ok.sum()),
                test_world_ids=(3_120_000 + test).tolist(), contact_count=sum(contact),
                cutoff_count=int(np.count_nonzero(cutoff)), step0_unloads=sum(unload),
                step1_active=sum(step1), metrics=metrics)


class SideCamera:
    """Horizontal +X view of the same robot and four drawn block proxies."""

    def __init__(self, env, payload):
        self.env = env

        def scene(root):
            visual_scene(root)
            world = root.find("worldbody")
            ET.SubElement(world, "camera", name="bag_horizontal_side", pos=".54 -.166 .158",
                          xyaxes="0 1 0 0 0 1", fovy="43")
            colors = (".95 .60 .24 1", ".96 .78 .43 1", ".74 .36 .13 1", ".85 .48 .18 1")
            for j, color in enumerate(colors):
                driver = ET.SubElement(world, "body", name=f"diagnostic_block_{j}")
                size = (*(.43 * payload["half"][:2]), float(payload["height"][j]))
                ET.SubElement(driver, "geom", name=f"proxy_{j}", type="box", rgba=color,
                              size=" ".join(map(str, size)), contype="0", conaffinity="0")

        _, self.model = build_yam_model(env.yam.config, add_scene=scene)
        self.model_gpu = mjw.put_model(self.model)
        self.data = mjw.put_data(self.model, initial_state(self.model, env.yam.config), nworld=1,
                                 nconmax=12, njmax=20)
        self.resolution = (400, 256)
        self.context = mjw.create_render_context(
            self.model, 1, cam_res=self.resolution, cam_active=[self.model.camera("bag_horizontal_side").id],
            render_rgb=True, render_depth=False, render_seg=False, use_textures=False,
            enabled_geom_groups=[0, 1, 2], enable_specular=False, background_color=(.10,.13,.16,1.))
        self.sim_ids = np.array([self.model.geom(env.model.geom(i).name).id if env.model.geom(i).name
                                 else i for i in range(env.model.ngeom)])
        # Body registration leaves the simulator's geometry prefix in place.
        np.testing.assert_array_equal(self.sim_ids, np.arange(env.model.ngeom))
        self.proxy_ids = [self.model.geom(f"proxy_{j}").id for j in range(4)]

    def render(self, vertices, blocks):
        sim = self.env.yam.data
        pos, rot = self.data.geom_xpos.numpy(), self.data.geom_xmat.numpy()
        pos[0, self.sim_ids] = sim.geom_xpos.numpy()[0]
        rot[0, self.sim_ids] = sim.geom_xmat.numpy()[0]
        rot[0, self.proxy_ids] = [basis(blocks, j) for j in range(4)]
        wp.copy(self.data.geom_xmat, wp.array(rot, dtype=wp.mat33, device=self.env.device))
        output = []
        # Alternate two rendering layers in the same fixed camera. The boxes
        # are a diagnostic overlay and should not occlude the solo skin view.
        for skin, contents in ((POINTS+5.,blocks),(vertices,blocks+5.)):
            pos[0, self.proxy_ids] = contents
            wp.copy(self.data.geom_xpos, wp.array(pos, dtype=wp.vec3, device=self.env.device))
            wp.copy(self.data.flexvert_xpos, wp.array(skin[None], dtype=wp.vec3, device=self.env.device))
            mjw.refit_bvh(self.model_gpu, self.data, self.context)
            mjw.render(self.model_gpu, self.data, self.context)
            rgba = self.context.rgb_data.numpy().reshape(self.resolution[::-1])
            output.append(np.stack([rgba >> s for s in (16,8,0)], axis=-1).astype(np.uint8))
        return output


def legacy_surface(env, layout, rest, vertices, body):
    env._launch(deform_skin, vertices.shape, env.scene, layout, rest, vertices)
    public = layout.numpy()[0]
    center = body["center"] + body["blocks"]["position"].mean(0) - body["initial_core_center"]
    rigid = center + POINTS @ yaw_matrix(np.arctan2(public[4], public[3])).T
    pos = vertices.numpy()[0]
    tips = body["previous_tips"]
    gap = tips[:, None] - rigid[None]
    weight = np.exp(-np.sum(gap[..., :2]**2, axis=-1)/.0038 - gap[..., 2]**2/.027)
    kept = body["grip"]["contacts"][:, 1]
    primary = int(np.argmax(kept @ weight)) if kept.any() else int(np.argmin(np.linalg.norm(gap.mean(0), axis=1)))
    return pos, rigid, pos[primary], primary


def angle(a, b):
    return float(np.degrees(np.arccos(np.clip(a @ b / (np.linalg.norm(a)*np.linalg.norm(b)), -1., 1.))))


def swing_span(trace):
    direction = np.asarray([p["jaw_to_com_world_m"] for p in trace])
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    return float(np.rad2deg(np.arccos(np.clip((direction @ direction.T).min(), -1., 1.))))


def snapshot_metrics(body, film, audit, vertices, rigid, skin_anchor, primary):
    blocks = body["blocks"]["position"].astype(float)
    mass = body["payload"]["mass"].astype(float)
    center = mass @ blocks / mass.sum()
    frame = basis(blocks)
    tips = body["previous_tips"].astype(float)
    jaw = tips.mean(0)
    mounts = body["mounts"]
    height = mounts @ (body["payload"]["height"] - .5*body["blocks"]["depth"])
    lower = mounts @ blocks + height[:, None] * frame[:, 2]
    local = frame.T @ (jaw-blocks.mean(0))
    slide = 0.
    if "neck" in film.dtype.names and film["neck"]["latched"]:
        neck = film["neck"]
        jaw = neck["jaw"].astype(float)
        tips = np.tile(jaw,(2,1))
        lower = np.tile(neck["lower"],(2,1))
        local = material_coordinate(neck,blocks,jaw)
        slide = float(neck["travel"].max()*1000.)
    i, j = EDGE.T
    strain = np.linalg.norm(vertices[i] - vertices[j], axis=1) / np.linalg.norm(rigid[i] - rigid[j], axis=1)
    a, b = vertices[FACES[:,1]] - vertices[FACES[:,0]], vertices[FACES[:,2]] - vertices[FACES[:,0]]
    c, d = rigid[FACES[:,1]] - rigid[FACES[:,0]], rigid[FACES[:,2]] - rigid[FACES[:,0]]
    fold_angles = [angle(basis(blocks,j)[:,2], basis(blocks,k)[:,2]) for j,k in ((0,1),(0,2),(1,3),(2,3))]
    return dict(jaw_world_m=jaw.tolist(), tips_upper_world_m=tips.tolist(),
                tethers_lower_world_m=lower.tolist(), tether_spans_mm=(1000*np.linalg.norm(tips-lower, axis=1)).tolist(),
                block_centers_world_m=blocks.tolist(), center_of_mass_world_m=center.tolist(),
                block_z_span_mm=1000*float(np.ptp(blocks[:,2])), jaw_to_com_world_m=(center-jaw).tolist(),
                gravity_angle_deg=angle(center-jaw, np.array([0.,0.,-1.])), fold_angles_deg=fold_angles,
                projected_jaw_local_m=local.tolist(), material_slide_mm=slide,
                skin_anchor_world_m=skin_anchor.tolist(), skin_primary_vertex=primary,
                skin_corner_z_m=vertices[list(CORNERS),2].tolist(),
                skin_bottom_z_m=float(vertices[:,2].min()), skin_anchor_to_jaw_mm=1000*float(np.linalg.norm(jaw-skin_anchor)),
                skin_max_offset_mm=1000*float(np.linalg.norm(vertices-rigid,axis=1).max()),
                skin_max_edge_growth_percent=100*float(strain.max()-1.),
                skin_flips=int((np.sum(np.cross(a,b)*np.cross(c,d),axis=1)<=0.).sum()),
                captured=int(audit["captured"]), released=int(audit["released"]), slipped=int(audit["slipped"]),
                cutoff=int(audit["cutoff"]), direct_contact_N=float(audit["direct_now"]),
                clearance_m=float(audit["current_clearance"]), physics_invalid=int(audit["invalid"]))


def material_coordinate(neck, blocks, jaw):
    # Inverse affine chart of the captured material triangle. Comparing
    # against a moving four-block centroid would count valid hinge motion.
    ids = (0,1,3) if neck["triangle"] == 0 else (0,3,2)
    current = blocks[list(ids)]
    saved = neck["capture_blocks"].astype(float)
    rest = saved[list(ids)]
    a, b = current[1:] - current[0]
    n = np.cross(a,b)
    n /= np.linalg.norm(n)
    u,v,z = np.linalg.solve(np.column_stack((a,b,n)),jaw-current[0])
    ra, rb = rest[1:]-rest[0]
    normal = np.cross(ra,rb)
    normal /= np.linalg.norm(normal)
    reconstructed = rest[0]+u*ra+v*rb+z*normal
    return basis(saved).T@(reconstructed-saved.mean(0))


@torch.no_grad()
def replay(device, case, *, render=False, full_video=False):
    _, seed, identity, candidate, protocol = case
    env = V5Environment(1, device)
    collect_prefix(env, Policy().to(device), seed, identity, probe=protocol)
    env.assign(env.motion.selected, torch.tensor([candidate], dtype=torch.int32, device=device))
    rest = wp.array(POINTS, dtype=wp.vec3, device=device)
    vertices = wp.empty((1,len(POINTS)), dtype=wp.vec3, device=device)
    layout = wp.empty_like(env.scene.v0)
    cam = AbcCameras(env, resolution=(400,256), close_range=True) if render else None
    side = SideCamera(env, env.scene.state.numpy()[0]["payload"]) if render else None
    key_metrics, key_images, clip, records = {}, {}, [], []
    capture_state = None
    skin = BagSkin(POINTS,FACES,env.film.numpy()[0]["half"])
    close = []
    pads = [env.model.geom(f"{side}_pad").id for side in ("left", "right")]
    pad_half = np.stack([env.model.geom(i).size for i in pads])
    wrist = env.model.camera("abc_wrist_b").id
    aperture = np.tan(np.deg2rad(env.model.cam_fovy[wrist])*.5)*np.array([400./256.,1.])
    p = WRIST_PITCH
    tilt = np.array(((1.,0.,0.),(0.,np.cos(p),-np.sin(p)),(0.,np.sin(p),np.cos(p))))

    def sample(label, key=None, draw=False):
        body = env.scene.state.numpy()[0]
        film = env.film.numpy()[0]
        audit = env.scene.audits.numpy()[0]
        pad_centers = env.yam.data.geom_xpos.numpy()[0, pads].astype(float)
        pad_axes = env.yam.data.geom_xmat.numpy()[0, pads].astype(float)
        boxes = PadBoxes(pad_centers,pad_axes,pad_half)
        env._launch(public_geometry, 1, env.film, layout)
        if "neck" in film.dtype.names:
            surface = skin.sample(body,film,audit,boxes)
            geometry, rigid, anchor, primary = (surface.vertices,surface.rigid_reference,
                                                  surface.anchor,surface.primary)
        else:
            surface = None
            geometry, rigid, anchor, primary = legacy_surface(env,layout,rest,vertices,body)
        metrics = snapshot_metrics(body,film,audit,geometry,rigid,anchor,primary)
        if surface is not None:
            metrics.update(far_bottom_z_m=surface.far_bottom_z,lbs_span_mm=1000*surface.lbs_span_m)
            if label == "Capture":
                neck = film["neck"]
                metrics["projected_jaw_local_m"] = material_coordinate(
                    neck,neck["capture_blocks"].astype(float),neck["capture_jaw"]).tolist()
        pad_mid = pad_centers.mean(0)
        metrics["model_pad_centers_world_m"] = pad_centers.tolist()
        metrics["model_pad_mid_world_m"] = pad_mid.tolist()
        metrics["model_pad_mid_to_skin_mm"] = 1000*float(np.linalg.norm(pad_mid-anchor))
        metrics["skin_pad_vertex_penetration_mm"] = 1000*boxes.penetration(geometry)
        metrics["skin_pad_centroid_penetration_mm"] = 1000*boxes.penetration(geometry[FACES].mean(1))
        metrics["skin_sampled_pad_penetration_mm"] = 1000*skin.pad_contact_depth(geometry,boxes)
        metrics["skin_floor_penetration_mm"] = 1000*max(0.,-float(geometry[:,2].min()))
        camera_rotation = env.yam.data.cam_xmat.numpy()[0,wrist].astype(float)
        camera_position = env.yam.data.cam_xpos.numpy()[0,wrist].astype(float)
        origin = camera_position+camera_rotation@np.array(WRIST_OFFSET)
        view_points = (geometry-origin)@(camera_rotation@tilt)
        depth = -view_points[:,2]
        viewport = (depth > 0.) & (np.abs(view_points[:,:2]) <= depth[:,None]*aperture).all(1)
        metrics["wrist_visible_near_vertices"] = int(np.count_nonzero(viewport & (depth < WRIST_NEAR_M)))
        metrics["wrist_nearest_visible_mm"] = 1000*float(depth[viewport].min()) if viewport.any() else None
        if key:
            key_metrics[key] = metrics
        if render and (key or draw):
            wp.copy(cam.d.flexvert_xpos, wp.array(geometry[None], dtype=wp.vec3, device=device))
            pixels = cam.render()[0]
            metrics["wrist_bag_pixels"] = int(pixels[1,3].count_nonzero())
            views = pixels[:,:3].permute(0,2,3,1).cpu().numpy()
            images = np.stack((*views, *side.render(geometry, body["blocks"]["position"])))
            if key:
                key_images[key] = images
            if draw:
                clip.append((label, images))
        return metrics

    env._phase(phases.GRASP_PRE)
    env._phase(phases.GRASP_DOWN)
    env._prepare(phases.GRASP_CLOSE)
    with wp.ScopedCapture(device=env.device) as micro:
        env._advance_microstep()
    for tick in range(PHASE_TICKS[phases.GRASP_CLOSE]):
        if capture_state is None:
            for _ in range(20):
                wp.capture_launch(micro.graph)
                if capture_state is None and env.scene.audits.numpy()[0]["captured"]:
                    capture_state = sample("Capture")
        else:
            wp.capture_launch(env.graph)
        key = "Close" if tick == PHASE_TICKS[phases.GRASP_CLOSE]-1 else None
        if capture_state is not None or key or full_video:
            result = sample("Close",key,draw=full_video and tick % 2 == 0)
            if result["captured"]:
                close.append(result)
    env._prepare(phases.LIFT)
    for tick in range(PHASE_TICKS[phases.LIFT]):
        if tick == 32:
            env._prepare(phases.LIFT, corridor=True)
        wp.capture_launch(env.graph)
        key = "Lift" if tick == PHASE_TICKS[phases.LIFT]-1 else None
        records.append(sample("Lift", key, draw=full_video and tick % 2 == 0))
    hold = [records[-1]]
    for tick in range(HOLD_FRAMES):
        wp.capture_launch(env.graph)
        key = "Hold 1.0 s" if tick == HOLD_FRAMES-1 else None
        hold.append(sample("Lift hold", key, draw=full_video and tick % 2 == 0))
    records.extend(hold[1:])
    env._prepare(phases.TRANSPORT)
    for tick in range(PHASE_TICKS[phases.TRANSPORT]):
        wp.capture_launch(env.graph)
        records.append(sample("Transport", draw=full_video and tick % 2 == 0))
    ids = ("skin_max_offset_mm", "skin_max_edge_growth_percent", "skin_flips", "skin_anchor_to_jaw_mm",
           "skin_pad_vertex_penetration_mm", "skin_pad_centroid_penetration_mm", "skin_floor_penetration_mm",
           "skin_sampled_pad_penetration_mm", "wrist_visible_near_vertices")
    summary = {name: max(f[name] for f in close+records) for name in ids}
    latched = [f for f in close+records if f["captured"] and not f["physics_invalid"]]
    if latched:
        summary["model_pad_max_gap_mm"] = max(f["model_pad_mid_to_skin_mm"] for f in latched)
        summary["anchor_vertex_count"] = len({f["skin_primary_vertex"] for f in latched})
    early, late = swing_span(hold[:7]), swing_span(hold[-7:])
    summary.update(swing_early_deg=early, swing_late_deg=late, swing_ratio=late/max(early,1.e-8),
                   max_slips=max(f["slipped"] for f in records), min_captured=min(f["captured"] for f in records),
                   drawn_film_mm=max(f["material_slide_mm"] for f in close+records),
                   invalid_frames=sum(f["physics_invalid"] != 0 for f in records))
    if capture_state:
        summary["material_drift_mm"] = 1000*float(np.linalg.norm(
            np.array(hold[-1]["projected_jaw_local_m"]) - capture_state["projected_jaw_local_m"]))
    return dict(seed=seed, state=identity, candidate=candidate, probe=protocol, keyframes=key_metrics,
                first_capture=capture_state, summary=summary), key_images, clip


@torch.no_grad()
def drag_diagnosis(device):
    env, policy = V5Environment(64, device), Policy().to(device)
    p0 = collect_prefix(env, policy, CHECK_SEED, CHECK_BASE, probe="none")
    flat = env.own(env.scene.regime) == 3
    before = env.execute(torch.zeros(env.worlds, device=device, dtype=torch.long))
    p1 = collect_prefix(env, policy, CHECK_SEED, CHECK_BASE, probe="fixed")
    delta = (p1.inputs.end.geometry[:,:2]-p0.inputs.end.geometry[:,:2]).norm(dim=-1)
    coat = env.film.numpy()
    rim = coat["rim"] + (coat["plastic"] if "plastic" in coat.dtype.names else 0.)
    pushing_side = rim[:, [1,3]].max(1)
    flat_ids = flat.cpu().numpy()
    return dict(flat_worlds=int(flat.sum()), fake_pinches=int((before["ever_captured"][flat] > 0).sum()),
                flat_mean_shift_mm=float(delta[flat].mean()*1000.),
                flat_mean_max_retained_mm=float(film_state(env)[flat,2].mean()*1000.),
                flat_retained_each_mm=(1000*rim[flat_ids].max(1)).tolist(),
                leading_side_mean_mm=1000*float(pushing_side[flat_ids].mean()))


def benchmark(device):
    env, policy = V5Environment(2048, device), Policy().to(device)
    picks = torch.zeros(env.worlds, device=device, dtype=torch.long)
    seconds, validity, success = [], [], []
    for i in range(4):
        t0 = perf_counter()
        collect_prefix(env, policy, CHECK_SEED, CHECK_BASE, probe="fixed", training=True)
        result = env.execute(picks)
        wp.synchronize_device(device)
        if i:
            seconds.append(perf_counter()-t0)
            validity.append(int(result["physics_validity"].sum()))
            success.append(int(result["task_success"].sum()))
    return dict(worlds=env.worlds, seconds=seconds, valid=validity, deposits=success,
                world_substeps_per_second=env.worlds*20*sum(PHASE_TICKS)/median(seconds),
                episodes_per_min=env.worlds*60./median(seconds))


def panel(grid, cols, title, column_labels, row_labels, width=360, height=230):
    pad, banner = 14, 61
    image = Image.new("RGB", (cols*width+(cols+1)*pad, len(grid)*(height+34)+banner), "#121c26")
    draw = ImageDraw.Draw(image)
    draw.text((pad, 8), title, fill="#edf4f6", font=font(22))
    for j, column in enumerate(column_labels):
        draw.text((pad+j*(width+pad), 36), column, fill="#9bd1db", font=font(16))
    for k,row in enumerate(grid):
        y = banner+k*(height+34)
        draw.text((pad, y), row_labels[k], fill="#edf4f6", font=font(16))
        for j, item in enumerate(row):
            image.paste(Image.fromarray(item).resize((width,height), Image.Resampling.LANCZOS),
                        (pad+j*(width+pad), y+22))
    return image


def render_comparison(output, images, clips):
    views = ("Top", "Wrist", "Side · Blocks", "Side · Skin")
    names = [case[0] for case in CASES[1:]]
    with np.load(output / "pre_fix_views.npz") as before:
        grid, labels = [], []
        for name in names:
            for i, key in enumerate(KEYS):
                old = before[name][i]
                new = images[name][key]
                grid.append([image for pair in zip(old,new) for image in pair])
                labels.append(f"{name}   /   {key}")
    columns = [f"{view} · {version}" for view in views for version in ("Before","After")]
    panel(grid,8,"Yam_B | Matched grasp and gravity hang",columns,labels,width=306,height=196).save(
        output / "side_top_wrist_verification.png")

    def tile(name, stage, frames):
        image = Image.new("RGB",(864,624),"#121c26")
        draw = ImageDraw.Draw(image)
        draw.text((18,9),f"{name}   /   {stage}",font=font(23),fill="#eff6f8")
        for j, frame in enumerate(frames):
            x, y = 18+(j%2)*422, 45+(j//2)*288
            draw.text((x,y),views[j],font=font(16),fill="#9bd1db")
            image.paste(Image.fromarray(frame),(x,y+24))
        return np.asarray(image)

    writer = imageio_ffmpeg.write_frames(str(output / "v5_bag_physics_demo.mp4"),
                                         (864,624),fps=12.5,codec="libx264",macro_block_size=16,
                                         output_params=["-movflags","+faststart"])
    writer.send(None)
    try:
        for name in names:
            for stage, frames in clips[name]:
                writer.send(tile(name,stage,frames))
            still = tile(name,"Lift hold · 1.0 s",images[name][KEYS[-1]])
            for _ in range(8):
                writer.send(still)
    finally:
        writer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("diagnose", "benchmark", "verify"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with wp.ScopedDevice(args.device), torch.cuda.stream(wp.stream_to_torch(wp.get_stream(args.device))):
        with AuditMemory(args.device, args.output, report=f"{args.mode}_memory.json") as guard:
            guard.phase = args.mode
            if args.mode == "benchmark":
                data = benchmark(args.device)
                write_json(args.output / "benchmark.json", data)
                return
            if args.mode == "diagnose" and (args.output / "pre_fix_diagnosis.json").exists():
                raise FileExistsError("The pre-fix record is already archived")
            base, images, clips = {}, {}, {}
            for case in CASES:
                video = args.mode == "verify" and case != CASES[0]
                data, views, clip = replay(args.device,case,render=True,full_video=video)
                clips[case[0]] = clip
                base[case[0]], images[case[0]] = data, views
                print(case[0], json.dumps(data["summary"]), flush=True)
            diagnostic = dict(cases=base, drag=drag_diagnosis(args.device),
                              degraded=history_diagnosis(args.device,V5Environment),
                              clean=history_diagnosis(args.device,CleanEnvironment))
            if args.mode == "verify":
                write_json(args.output / "post_fix_verification.json",diagnostic)
                render_comparison(args.output,images,clips)
                return
            write_json(args.output / "pre_fix_diagnosis.json", diagnostic)
            np.savez_compressed(args.output / "pre_fix_views.npz",
                                **{name: np.stack([frames[k] for k in KEYS]) for name,frames in images.items()})
            rows = [[images[case[0]][key][2]] for case in CASES for key in KEYS]
            captions = [f"{case[0]} · {key}" for case in CASES for key in KEYS]
            panel(rows, 1, "Before fix | Four-block proxy", ["Horizontal side · No outer film"],
                  captions, width=420, height=246).save(args.output / "pre_fix_physical_side.png")
            print("Clean", diagnostic["clean"]["metrics"], flush=True)
            print("Degraded", diagnostic["degraded"]["metrics"], flush=True)


if __name__ == "__main__":
    main()

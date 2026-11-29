"""Replay learned successful parcels with synchronized three-view offline skin."""

from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw
import torch
import warp as wp

from ..envs import surrogate_control as phases
from ..envs.surrogate_v5 import V5Environment
from ..envs.surrogate_v5_physics import public_geometry
from ..policy_v4.artifacts import PHASES, font
from ..policy_v4.vision import model_skin
from .bag_skin import BagSkin, PadBoxes
from .evaluation import choices, film_state
from .parcel_appearance import texture_data
from .rollout import collect_prefix
from .vision import AbcCameras

VIEWS = ("Top","Wrist","Side")
RES = (512,304)


@torch.no_grad()
def select_demonstrations(device, policy, waves=12):
    """The selected checkpoint controls all three steps on disjoint demo episodes."""
    env = V5Environment(48,device,visual_dr=True,use_visual_cnn=policy.rgb)
    one = V5Environment(1,device,visual_dr=True,use_visual_cnn=policy.rgb)
    _,textures = texture_data()
    selected = {}
    material_families = set()
    for wave in range(waves):
        seed,base = 678137 + 31*wave,1_115_000 + env.worlds*wave
        prefix = collect_prefix(env,policy,seed,base)
        picks = choices(prefix.heads.logits,prefix.inputs.candidate_mask)
        surface = film_state(env)
        shift = (prefix.inputs.end.geometry[:,:2]-prefix.inputs.start.geometry[:,:2]).norm(dim=1)
        dragged = prefix.active & (surface[:,0] >= .010) & (shift >= .010)
        result = env.execute(picks)
        success = result["task_success"].bool() & result["physics_validity"].bool()
        loose = result["regime"] < 2
        flat = result["regime"] == 3
        edge = (picks >= 8) & (picks < 28)
        appearance = env.appearance.numpy()["texture"]
        for label, keep in (("Flat full · seam or corner",flat & edge & ~dragged),
                            ("Loose eccentric",loose),("Flat full · drag then grasp",flat & dragged),
                            ("Flat full",flat)):
            if label in selected:
                continue
            available = (success & keep).nonzero().flatten().tolist()
            available.sort(key=lambda i:textures[appearance[i]]["family"] in material_families)
            for i in available:
                check = collect_prefix(one,policy,seed,base+i)
                pick = choices(check.heads.logits,check.inputs.candidate_mask)
                if int(pick[0]) != int(picks[i]) or not bool(one.execute(pick)["task_success"][0]):
                    continue
                selected[label] = dict(seed=seed,state=base+i,candidate=int(picks[i]),
                                       drag_path_mm=float(surface[i,0]*1000.),
                                       net_shift_mm=float(shift[i]*1000.),
                                       retained_slack_mm=float(surface[i,2]*1000.))
                material_families.add(textures[appearance[i]]["family"])
                break
        if "Loose eccentric" in selected and "Flat full · seam or corner" in selected and (
                "Flat full · drag then grasp" in selected or wave >= 3):
            break
    if "Flat full · seam or corner" in selected or "Flat full · drag then grasp" in selected:
        selected.pop("Flat full",None)
    return selected


def demo_tile(label, stage, pixels, info):
    width,height = RES
    panel = Image.new("RGB",(3*width+64,height+96),"#151f29")
    draw = ImageDraw.Draw(panel)
    phase = "Place" if stage == phases.RELEASE else PHASES[stage].replace("_"," ").capitalize()
    draw.text((16,12),f"{label}   ·   {phase}",font=font(22),fill="#e9f1f4")
    for view,frame in enumerate(pixels):
        x = 16+view*(width+16)
        draw.text((x,47),VIEWS[view],font=font(15),fill="#acd9e2")
        panel.paste(Image.fromarray(frame),(x,66))
    text = f"{info['material']}   ·   state {info['state']}   ·   candidate {info['candidate']}"
    draw.text((16,height+74),text,font=font(12),fill="#bcced5")
    return np.asarray(panel)


@torch.no_grad()
def render_demo(device, policy, output: Path):
    selected = select_demonstrations(device,policy)
    if "Loose eccentric" not in selected or not any(tag.startswith("Flat full") for tag in selected):
        return dict(status="FAIL",cases=selected,reason="Both required policy successes were not found in replay cohorts")
    target = output/"yam_v5_final_demo.mp4"
    temporary = target.with_name("yam_v5_final_demo.partial.mp4")
    writer = imageio_ffmpeg.write_frames(str(temporary),(3*RES[0]+64,RES[1]+96),
                                         fps=6.25,codec="libx264",macro_block_size=16)
    writer.send(None)
    frames = {}
    try:
        for label,case in selected.items():
            env = V5Environment(1,device,visual_dr=True,use_visual_cnn=policy.rgb)
            camera = AbcCameras(env,RES,appearance=env.appearance,close_range=True,side_view=True)
            envelope = wp.empty_like(env.scene.v0)
            points,faces = model_skin()
            pad_ids = [env.model.geom(f"{side}_pad").id for side in ("left","right")]
            pad_size = np.stack([env.model.geom(w).size for w in pad_ids])
            _,textures = texture_data()
            skin = None
            frames[label] = []

            def record(stage):
                nonlocal skin
                env._launch(public_geometry,1,env.film,envelope)
                coat = env.film.numpy()[0]
                if skin is None:
                    skin = BagSkin(points,faces,coat["half"])
                if stage in (phases.GRASP_CLOSE,phases.LIFT,phases.TRANSPORT):
                    d = env.yam.data
                    pads = PadBoxes(d.geom_xpos.numpy()[0,pad_ids],d.geom_xmat.numpy()[0,pad_ids],pad_size)
                    surface = skin.sample(env.scene.state.numpy()[0],coat,env.scene.audits.numpy()[0],pads)
                    wp.copy(camera.d.flexvert_xpos,wp.array(surface.vertices[None],dtype=wp.vec3,device=device))
                    pixels = camera.render()
                else:
                    pixels = camera.capture(wp.to_torch(envelope))
                payload = pixels[0,:,:3].permute(0,2,3,1).cpu().numpy()
                frames[label].append((stage,payload))

            env.video = record
            chosen = collect_prefix(env,policy,case["seed"],case["state"])
            action = choices(chosen.heads.logits,chosen.inputs.candidate_mask)
            result = env.execute(action)
            case.update(reproduced_candidate=int(action[0]),success=bool(result["task_success"][0]),
                        physics_valid=bool(result["physics_validity"][0]),frames=len(frames[label]),
                        material=textures[env.appearance.numpy()[0]["texture"]]["material"])
            if case["success"] and case["physics_valid"] and case["candidate"] == case["reproduced_candidate"]:
                for stage,pixels in frames.pop(label):
                    writer.send(demo_tile(label,stage,pixels,case))
            else:
                return dict(status="FAIL",cases=selected,reason="Selected development episode failed single-world replay")
    finally:
        writer.close()
    temporary.replace(target)
    return dict(status="PASS",cases=selected,views=list(VIEWS),fps=6.25,
                mode="deterministic policy replay on disjoint development episodes")

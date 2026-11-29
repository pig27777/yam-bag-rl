"""Measured learning plots and offline Top/Wrist demonstrations."""

from dataclasses import replace
import json

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw
import torch
import warp as wp

from ..envs import surrogate_control as phases
from ..envs import surrogate_v5_physics as film
from ..envs.surrogate_v5 import V5Environment
from ..policy_v4.artifacts import PHASES, font
from ..policy_v4.vision import model_skin
from .bag_skin import BagSkin, PadBoxes
from .evaluation import candidate_oracle, choices
from .models import Policy
from .rollout import collect_prefix
from .vision import AbcCameras, CAMERAS


def make_plots(output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    log = output/"ppo_progress.jsonl"
    warm = output/"warm_start.json"
    if log.exists():
        rows = [json.loads(line) for line in log.read_text().splitlines()]
        fig,ax = plt.subplots(3,2,figsize=(11,9),layout="constrained")
        x = [r["round"] for r in rows]
        for chart,label,key in ((ax[0,0],"On-policy branch deposit","success_rate"),
                               (ax[0,1],"Step 0 unload","step0_unload"),
                               (ax[1,0],"Step 1 active","step1_valid")):
            chart.plot(x,[r[key] for r in rows],marker="o",color="#187d82")
            chart.set(ylabel=label,xlabel="PPO round")
            chart.yaxis.set_major_formatter(PercentFormatter(1.))
            chart.grid(alpha=.2)
        ax[0,1].axhspan(.05,.15,color="#9ccbc4",alpha=.22)
        ax[1,0].axhline(.85,color="#566d7b",linestyle="--",linewidth=.8)
        if rows:
            for i in range(3):
                y = [r["ppo"]["epochs"][-1]["kl"][i] if "ppo" in r else np.nan for r in rows]
                ax[1,1].plot(x,y,label=f"Step {i}")
            ax[1,1].set(xlabel="PPO round",ylabel="Analytic KL")
            ax[1,1].legend(fontsize=8)
            ax[1,1].grid(alpha=.2)
        if warm.exists():
            data = json.loads(warm.read_text())["curve"]
            warm_scores = [v for v in data if "validation" in v]
            for label,key in (("V5","policy"),("Best Fixed","fixed")):
                ax[2,0].plot([v["epoch"] for v in warm_scores],
                             [v["validation"][key]["rate"] for v in warm_scores],marker="o",label=label)
            ax[2,0].set(xlabel="Stage 1 epoch",ylabel="128-state validation deposits")
            ax[2,0].legend(fontsize=8)
            ax[2,0].grid(alpha=.2)
            ax[2,0].yaxis.set_major_formatter(PercentFormatter(1.))
        checked = [r for r in rows if "validation" in r]
        for label,key in (("V5","policy"),("Best Fixed","fixed")):
            ax[2,1].plot([r["round"] for r in checked],
                         [r["validation"][key]["rate"] for r in checked],marker="o",label=label)
        ax[2,1].set(xlabel="Stage 2 round",ylabel="128-state validation deposits")
        ax[2,1].legend(fontsize=8)
        ax[2,1].grid(alpha=.2)
        ax[2,1].yaxis.set_major_formatter(PercentFormatter(1.))
        fig.savefig(output/"learning_curves.png",dpi=170)
        plt.close(fig)

    if not log.exists() and warm.exists():
        trace = json.loads(warm.read_text())["curve"]
        fig,ax = plt.subplots(1,2,figsize=(10,4),layout="constrained")
        ax[0].plot([item["epoch"] for item in trace],[item["masked_bce"] for item in trace],color="#187d82")
        ax[0].set(xlabel="Warm-start epoch",ylabel="Executed-candidate BCE")
        verified = [item for item in trace if "validation" in item]
        x = [item["epoch"] for item in verified]
        for name,key in (("Candidate top-1","policy"),("Best Fixed","fixed")):
            ax[1].plot(x,[item["validation"][key]["rate"] for item in verified],marker="o",label=name)
        ax[1].set(xlabel="Warm-start epoch",ylabel="Validation deposit success")
        ax[1].yaxis.set_major_formatter(PercentFormatter(1.))
        ax[1].legend(fontsize=8)
        for chart in ax:
            chart.grid(alpha=.2)
        fig.savefig(output/"learning_curves.png",dpi=170)
        plt.close(fig)

    held = output/"held_out.json"
    if held.exists():
        result = json.loads(held.read_text())["groups"]
        names = list(result)[::-1]
        fields = ["All",*result[names[0]].get("strata",{})]
        fig,axes = plt.subplots(1,len(fields),figsize=(14,5),layout="constrained",
                                sharey=True,squeeze=False)
        for axis,field in zip(axes[0],fields,strict=True):
            counts = [result[k] if field=="All" else result[k]["strata"][field] for k in names]
            rates = [item["rate"] or 0. for item in counts]
            axis.barh(names,rates,color=["#168480" if "Gated" in k else "#607b92" for k in names])
            for i,(item,x) in enumerate(zip(counts,rates,strict=True)):
                axis.text(x+.012,i,f"{item['success']}/{item['valid']}",va="center",fontsize=8)
            axis.set(xlim=(0,1.27),xlabel=field.replace("_"," ").capitalize())
            axis.xaxis.set_major_formatter(PercentFormatter(1.))
            axis.grid(axis="x",alpha=.2)
        fig.savefig(output/"closed_loop_comparison.png",dpi=170)
        plt.close(fig)


@torch.no_grad()
def cameras_smoke(device, output):
    """Check each configured camera against the actual encoder independently."""
    env = V5Environment(4,device,rgb=True)
    policy = Policy(rgb=True).to(device).eval()
    start = env.reset_policy(116844,731_200,training=False)
    effects = []
    reference = policy.step0(start)[0]
    for view,name in enumerate(("top","wrist")):
        changed = start.pixels.clone()
        changed[:,view] = 0
        score = policy.step0(replace(start,pixels=changed))[0]
        effects.append(float((reference-score).abs().max()))
        pic = start.pixels[0,view,:3].permute(1,2,0).cpu().numpy()
        Image.fromarray(pic).resize((768,432),Image.Resampling.NEAREST).save(output/f"abc_{name}_encoder_input.png")
    a = torch.zeros((4,13),device=device)
    contact = env.first(a)
    pose = env.own(env.yam.data.cam_xpos)
    data = dict(status="PASS",cameras=CAMERAS,input_shape=list(start.pixels.shape),
                max_step0_action_mean_shift_when_each_view_is_zeroed=effects,
                bag_mask_pixel_counts=start.pixels[:,:,3].bool().sum((-1,-2)).tolist(),
                bag_mask_pixel_counts_after_contact=contact.pixels[:,:,3].bool().sum((-1,-2)).tolist(),
                camera_world_positions_after_contact=pose[:,[env.model.camera(k).id for k in CAMERAS]].tolist(),
                check_weights="untrained V5 CNN, wiring and causal dependence",
                used_by_default_training=False)
    if not min(effects)>0.:
        raise RuntimeError("Both camera channels must affect the encoder output")
    return data


def find_demonstrations(device,policy,trained):
    env = V5Environment(24,device,rgb=policy.rgb)
    saved = {}
    for step in range(4 if trained else 0):
        seed,base = 678137+31*step,1_115_000+24*step
        p = collect_prefix(env,policy,seed,base)
        pick = choices(p.heads.logits,p.inputs.candidate_mask)
        result = env.execute(pick)
        y,r = result["task_success"].bool(),result["regime"]
        for tag,condition in (("Flat full",r==3),("Loose eccentric",r<2)):
            ids = (y&condition).nonzero().flatten()
            if tag not in saved and len(ids):
                j = int(ids[0])
                saved[tag] = dict(seed=seed,initial_state_id=base+j,candidate=int(pick[j]),probe="policy",
                                  selection="trained_policy")
        if len(saved)==2:
            return saved
    clones = V5Environment(192,device)
    seed,base = 731899,3_002_000
    p = collect_prefix(env,policy,seed,base,probe="fixed")
    success,_ = candidate_oracle(p,env,clones)
    regime = env.own(env.scene.regime)
    for tag,condition in (("Flat full",regime==3),("Loose eccentric",regime<2)):
        if tag not in saved:
            ids = (success&condition[:,None]).nonzero()
            if len(ids):
                j,k = map(int,ids[0])
                saved[tag] = dict(seed=seed,initial_state_id=base+j,candidate=k,probe="fixed",
                                  selection="physical_oracle_demo")
    return saved


@torch.no_grad()
def offline_demo(device,policy,output,*,trained=True):
    found = find_demonstrations(device,policy,trained)
    present = [tag for tag in ("Flat full","Loose eccentric") if tag in found]
    if len(present)<2:
        return dict(status="FAIL",reason="Missing a physically successful demonstration class",cases=found)
    observations = {}
    for tag in present:
        config = found[tag]
        env = V5Environment(1,device,rgb=policy.rgb)
        cam = AbcCameras(env,resolution=(640,360),close_range=True)
        view_geom = wp.empty_like(env.scene.v0)
        frames = []
        skin = None
        points, faces = model_skin()
        pads = [env.model.geom(f"{side}_pad").id for side in ("left","right")]
        pad_half = np.stack([env.model.geom(i).size for i in pads])

        def record(phase):
            nonlocal skin
            env._launch(film.public_geometry,env.worlds,env.film,view_geom)
            if phase in (phases.GRASP_CLOSE,phases.LIFT,phases.TRANSPORT):
                coat = env.film.numpy()[0]
                if skin is None:
                    skin = BagSkin(points,faces,coat["half"])
                d = env.yam.data
                boxes = PadBoxes(d.geom_xpos.numpy()[0,pads],d.geom_xmat.numpy()[0,pads],pad_half)
                mesh = skin.sample(env.scene.state.numpy()[0],coat,env.scene.audits.numpy()[0],boxes)
                wp.copy(cam.d.flexvert_xpos,wp.array(mesh.vertices[None],dtype=wp.vec3,device=env.device))
                image = cam.render()
            else:
                image = cam.capture(env.own(view_geom))
            pixels = image[0,:,:3].permute(0,2,3,1).cpu().numpy()
            frames.append((phase,pixels))

        env.video = record
        prefix = collect_prefix(env,policy,config["seed"],config["initial_state_id"],probe=config["probe"])
        candidate = torch.tensor([config["candidate"]],device=device)
        actual = choices(prefix.heads.logits,prefix.inputs.candidate_mask)
        success = env.execute(candidate)
        config["policy_top1_reproduced"] = bool((actual==candidate).all()) if config["selection"]=="trained_policy" else None
        config["success"] = bool(success["task_success"][0])
        config["physics_valid"] = bool(success["physics_validity"][0])
        config["frames"] = len(frames)
        observations[tag] = frames
    if not all(c["success"] and c["physics_valid"] for c in found.values()):
        return dict(status="FAIL",reason="Single-world demonstration did not reproduce both successes",cases=found)

    def tile(phase, pixels, tag, view):
        panel = Image.new("RGB",(672,432),"#18212a")
        d = ImageDraw.Draw(panel)
        d.text((16,10),f"{'Top' if view==0 else 'Wrist'}   {tag}   {PHASES[phase]}",font=font(17),fill="#ffffff")
        panel.paste(Image.fromarray(pixels),(16,42))
        mode = found[tag]["selection"].replace("_"," ")
        suffix = "   Deposit successful" if phase==phases.SETTLE else ""
        d.text((16,406),f"Yam_B · {mode} · candidate {found[tag]['candidate']}{suffix}",
               font=font(13),fill="#bdd9e1")
        return panel

    for view,filename in enumerate(("yam_v5_demo.mp4","yam_v5_wrist_demo.mp4")):
        writer = imageio_ffmpeg.write_frames(str(output/filename),(672,432),fps=8,codec="libx264",
                                             macro_block_size=16)
        writer.send(None)
        try:
            for tag,frames in observations.items():
                for phase,images in frames:
                    writer.send(np.asarray(tile(phase,images[view],tag,view)))
        finally:
            writer.close()
        panel = Image.new("RGB",(672,864),"#18212a")
        for j,(tag,frames) in enumerate(observations.items()):
            lift = [frame for frame in frames if frame[0]==phases.LIFT]
            phase,images = lift[len(lift)//2]
            panel.paste(tile(phase,images[view],tag,view),(0,432*j))
        panel.save(output/("yam_v5_top.png" if view==0 else "yam_v5_wrist.png"))
    return dict(status="PASS",cases=found,primary_camera=CAMERAS[0],secondary_camera=CAMERAS[1],
                deformed_skin_phases=["close","lift","transport"],fidelity="render-only diagnostic warp proxy")

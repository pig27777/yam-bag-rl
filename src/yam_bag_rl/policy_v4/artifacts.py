"""Measured curves and a video from the same online simulator camera."""

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from .evaluation import TEST_BASE, TEST_SEED
from .rollouts import policy_try
from .vision import FOCAL, SIZE

PHASES = ("Hover / v0", "Approach", "Contact search / v1", "History-conditioned sweep / v2",
          "Safe retraction / vg", "Grasp approach", "Grasp descent", "Close", "Lift",
          "Transport", "Release", "Settle")


def make_plots(output, progress, evaluation):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    if progress:
        x = [row["round"] for row in progress]
        main = [row["profiles"]["informed"] for row in progress]
        fig, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
        for field, label in (("diagnostic_contact", "Proxy reaction > 0.12 N"),
                             ("contact_acquisition", "Deployable feedback acquisition"),
                             ("informative_interaction", "Agreement and second action enabled"),
                             ("safe_stop", "Normal safety unload")):
            ax.plot(x, [row[field] for row in main], marker="o", label=label)
        ax.axhline(.123, color="#7d6b60", linestyle=":", label="V3 final training round, proxy reaction")
        ax.set(xlabel="PPO round", ylim=(0, 1.025), xticks=x)
        ax.yaxis.set_major_formatter(PercentFormatter(1.))
        ax.grid(alpha=.2)
        ax.legend(loc="center right", fontsize=8)
        fig.savefig(output / "contact_rate_curve.png", dpi=165)
        plt.close(fig)

        fig, axes = plt.subplots(2, 2, figsize=(9, 6), layout="constrained")
        for ax, key, ylabel in zip(axes.flat, ("bin_success", "mean_reward", "critic_loss", "kl"),
                                   ("Valid deposit success", "Mean reward", "Critic MSE", "Active Gaussian KL"),
                                   strict=True):
            for profile, label in (("informed", "RGB + history"), ("vision", "RGB + mask"),
                                   ("without_effort", "RGB + kinematic history")):
                ax.plot(x, [row["profiles"][profile][key] for row in progress], marker="o", label=label)
            for row in progress:
                if "c4" in row:
                    color = "#22815a" if row["c4"]["published"] else "#9a543a"
                    ax.axvline(row["round"], color=color, linestyle=":", alpha=.55)
            ax.set(xlabel="PPO round", ylabel=ylabel, xticks=x)
            ax.grid(alpha=.15)
        axes[0, 0].yaxis.set_major_formatter(PercentFormatter(1.))
        axes[0, 0].legend(fontsize=8)
        fig.savefig(output / "learning_curves.png", dpi=165)
        plt.close(fig)

    rates = evaluation["results"]
    names = list(rates)
    scores = [rates[n]["bin_success"] for n in names]
    fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
    ax.barh(names[::-1], scores[::-1], color=["#027a77" if "Try + History" in n else "#667c91" for n in names[::-1]])
    for i, (name, value) in enumerate(zip(names[::-1], scores[::-1], strict=True)):
        ax.text(value+.013, i, f"{rates[name]['successes']}/{rates[name]['valid']} ({value:.1%})",
                va="center", fontsize=8)
    ax.set(xlim=(0, 1.16), xlabel="Success among physically valid hold-out episodes")
    ax.set_xticks(np.arange(0, 1.01, .2))
    ax.xaxis.set_major_formatter(PercentFormatter(1.))
    ax.grid(axis="x", alpha=.2)
    fig.savefig(output / "closed_loop_comparison.png", dpi=165)
    plt.close(fig)


def font(size):
    return ImageFont.truetype("DejaVuSans.ttf", size)


def samples(output, images):
    panel = Image.new("RGB", (808, 438), "#182127")
    text = ImageDraw.Draw(panel)
    text.text((12, 8), "Online simulator camera and visible external bag mask", fill="#f1faf9", font=font(18))
    for i, (tag, frame) in enumerate(zip(("v0  Before Try", "v1  After search", "v2  After sweep",
                                          "vg  After retraction"), images, strict=True)):
        at = 12+199*i
        text.text((at, 40), tag, fill="#abded8", font=font(14))
        img = frame[0].cpu().numpy()
        panel.paste(Image.fromarray(img[:3].transpose(1, 2, 0)).resize((186, 186), Image.Resampling.NEAREST),
                    (at, 65))
        panel.paste(Image.fromarray(img[3]).resize((186, 174), Image.Resampling.NEAREST), (at, 251))
    panel.save(output / "visual_observation_samples.png")


def vector_text(values, precision=2):
    return "  ".join(f"{v:+.{precision}f}" for v in values)


@torch.no_grad()
def create_demo(output, device, learner, best, actor, scorer, cases):
    from .environment import ClosedLoopSurrogate

    group = list(cases["groups"]).index("V4 Closed-loop Try + History")
    successful = np.flatnonzero(cases["success"][group])
    chosen = int(successful[0]) if len(successful) else 0
    env = ClosedLoopSurrogate(1, device=device, learner=learner, best_fixed=best)
    frames = []

    def record(phase, image, current):
        frames.append((phase, image[0, :3].cpu().numpy().transpose(1, 2, 0),
                       current[0].cpu().numpy().copy()))

    env.demo_hook = record
    seq, candidates, _ = policy_try(env, TEST_SEED, TEST_BASE+chosen, actor, training=False, deterministic=True)
    samples(output, (seq.images[:, 0], seq.images[:, 1], env.image2, seq.images[:, 2]))
    logits = scorer(seq, candidates)
    pick = int(logits.argmax())
    odds = logits.sigmoid()[0].cpu().numpy()
    commands = seq.actions[0].cpu().numpy()
    candidate = candidates[0, pick].cpu().numpy()
    from_visible = env.tensor(env.scene.v0)[0].cpu().numpy()
    fx, fy = from_visible[3:6], from_visible[6:9]
    reference = np.column_stack((fx, fy, np.cross(fx, fy)))
    xyz = from_visible[:3] + reference @ candidate[:3]
    orientation = (candidate[3:9].reshape(2, 3) @ reference.T).ravel()
    r_camera = env.camera.rotation[0].cpu().numpy()
    p_camera = env.camera.position[0].cpu().numpy()
    camera_point = (xyz-p_camera) @ r_camera
    x = (SIZE/2 + FOCAL * camera_point[0] / -camera_point[2]) * 4 + 16
    y = (SIZE/2 - FOCAL * camera_point[1] / -camera_point[2]) * 4 + 58
    audit = env._execute(torch.tensor([pick], device=learner))
    success = bool(audit["task_success"][0])
    valid = bool(audit["physics_validity"][0])
    out = output / "yam_v4_exploration_demo.mp4"
    writer = imageio_ffmpeg.write_frames(str(out), (1008, 624), fps=10, codec="libx264",
                                         pix_fmt_out="yuv420p", macro_block_size=16)
    writer.send(None)
    normal, small, heading = font(16), font(13), font(22)
    try:
        for j, (phase, rgb, telemetry) in enumerate(frames):
            canvas = Image.new("RGB", (1008, 624), "#142129")
            canvas.paste(Image.fromarray(rgb).resize((512, 512), Image.Resampling.NEAREST), (16, 58))
            draw = ImageDraw.Draw(canvas)
            draw.text((16, 15), "Yam_B Policy V4 | Online workspace camera", fill="#f1faf9", font=heading)
            draw.text((548, 61), PHASES[phase], fill="#a7e8dd", font=heading)
            draw.text((548, 108), "Joint tracking error (rad)", fill="#a7e8dd", font=normal)
            draw.text((548, 134), vector_text(telemetry[18:24], 3), fill="white", font=small)
            draw.text((548, 158), "Joint effort (Nm)", fill="#a7e8dd", font=normal)
            draw.text((548, 184), vector_text(telemetry[24:30]), fill="white", font=small)
            if phase >= 1:
                draw.text((548, 210), "Action 1 | location, XYZ displacement, jaw",
                          fill="#a7e8dd", font=normal)
                draw.text((548, 233), vector_text(commands[0, [0, 1, 2, 6, 7, 8, 12]]), fill="white", font=small)
                draw.text((548, 253), "Rotation (rad) " + vector_text(.32 * commands[0, 3:6]),
                          fill="white", font=small)
            if phase >= 3:
                draw.text((548, 270), "Action 2 | observed feedback, XYZ target (mm) / jaw",
                          fill="#a7e8dd", font=normal)
                draw.text((548, 293), vector_text(commands[1, 9:12]*[30., 30., 11.], 1) +
                          f"    {commands[1, 12]:+.2f}", fill="white", font=small)
                draw.text((548, 312), "Rotation adjustment (rad) " + vector_text(.12 * commands[1, 3:6]),
                          fill="white", font=small)
            if phase >= 5:
                if phase <= 7:
                    draw.ellipse((x-8, y-8, x+8, y+8), outline="#ffce73", width=3)
                draw.text((548, 334), f"Selected grasp {pick}  |  world XYZ (mm) {vector_text(1000*xyz, 0)}",
                          fill="#ffce73", font=normal)
                draw.text((548, 356), "World rotation 6D  " + vector_text(orientation), fill="#ffce73", font=small)
                draw.text((548, 375), "Candidate success probabilities", fill="#e5eeef", font=small)
                for k, value in enumerate(odds):
                    a, b = 550 + (k % 12)*35, 398 + (k // 12)*63
                    draw.rectangle((a, b+35-35*value, a+24, b+35), fill="#ffce73" if k == pick else "#5daaa9")
                    draw.text((a+2, b+37), str(k), fill="white", font=small)
                draw.text((548, 526), f"Final jaw limit {candidate[10]:.2f} N   |   selected score {odds[pick]:.1%}",
                          fill="#dde8e9", font=small)
            if j == len(frames)-1:
                result = "SUCCESS" if success else ("FAILED" if valid else "PHYSICS INVALID")
                draw.text((548, 560), "Deposit result  " + result, fill="#68edaf" if success else "#ffb07b",
                          font=heading)
            draw.text((16, 593), f"Held-out initial state {TEST_BASE + chosen}    |    "
                      "Opaque outer surface in low-fidelity surrogate", fill="#a7b9bd", font=small)
            writer.send(np.asarray(canvas))
        for _ in range(18):
            writer.send(np.asarray(canvas))
    finally:
        writer.close()
    return dict(seed=TEST_SEED, initial_state_id=TEST_BASE+chosen, frames=len(frames)+18,
                selected_candidate=pick, selected_probability=float(odds[pick]),
                bin_success=success, physics_valid=valid, chosen_from_successful_holdout=bool(len(successful)),
                actual_macro_displacements_m=[audit[k][0].tolist()
                                              for k in ("first_displacement", "second_displacement")])

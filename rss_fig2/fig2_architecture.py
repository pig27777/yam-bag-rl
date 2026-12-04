"""Render RSS Fig. 2 with sealed replay insets.

Usage: python fig2_architecture.py [--inputs fig2_inputs.npz] [--output-dir .]
Requires numpy and matplotlib. The bundled inputs are read-only and the
rendering script runs on CPU.
"""

from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from matplotlib.path import Path as PlotPath
import numpy as np

SIZE = (11.0, 3.8)
SPLIT = SIZE[1] * .65
INK = "#2C3E50"
SECONDARY = "#496176"
BLUE = "#DCE8F7"
AMBER = "#F7E8C3"
GOLD = "#B8860B"
GRAY = "#EAEAEA"
RULE = "#BEC6CC"
WHITE = "#FFFFFF"
GREEN = "#16835E"
RED = "#BC4C41"
WAVE_COLORS = ("#306AA3", "#3877B4", "#326DA8", "#4C7EAD", "#255D97", "#447EB6", "#668EB7")

STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "font.size": 9,
    "mathtext.fontset": "dejavusans",
    "text.color": INK,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
    "savefig.facecolor": WHITE,
    "axes.unicode_minus": True,
}


def label(ax, x, y, text, size=9, *, bold=False, color=INK, ha="center", **kwargs):
    return ax.text(
        x, y, text, ha=ha, va="center", fontsize=size,
        fontweight="bold" if bold else "normal", color=color, zorder=7, **kwargs
    )


def node(ax, bounds, *, fill=BLUE, edge=INK, encoder=False):
    x, y, w, h = bounds
    if encoder:
        taper = h * .145
        patch = Polygon(
            [(x, y), (x + w, y + taper), (x + w, y + h - taper), (x, y + h)],
            closed=True, facecolor=fill, edgecolor=edge, linewidth=1.2, joinstyle="round",
        )
    else:
        patch = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0,rounding_size=.075",
            facecolor=fill, edgecolor=edge, linewidth=1.2,
        )
    patch.set_zorder(3)
    ax.add_patch(patch)
    return patch


def line(ax, points, *, color=INK, width=1.1, zorder=4):
    ax.plot(
        *np.asarray(points).T, color=color, linewidth=width,
        solid_capstyle="round", solid_joinstyle="round", zorder=zorder,
    )


def arrow(ax, points, *, color=INK, width=1.1, dashed=False, head=9.0):
    path = PlotPath(points, [PlotPath.MOVETO] + [PlotPath.LINETO] * (len(points) - 1))
    patch = FancyArrowPatch(
        path=path, arrowstyle="-|>", mutation_scale=head, linewidth=width,
        linestyle=(0, (3.1, 2.25)) if dashed else "solid", facecolor=color, edgecolor=color,
        capstyle="round", joinstyle="round", zorder=5,
    )
    ax.add_patch(patch)


def ruled_lanes(ax):
    line(ax, [(.48, .24), (.48, SPLIT - .075)], color=RULE, width=.85, zorder=1)
    line(ax, [(.48, SPLIT + .075), (.48, 3.61)], color=RULE, width=.85, zorder=1)
    line(ax, [(.55, SPLIT), (10.90, SPLIT)], color="#D6DBDF", width=.75, zorder=1)
    label(ax, .236, 1.315, "Deployed", 10.9, bold=True, rotation=90)
    label(ax, .236, 3.07, "Training", 10.9, bold=True, rotation=90)


def insert_image(ax, pixels, bounds, *, border=False):
    x, y, w, h = bounds
    if border:
        ax.add_patch(Rectangle((x, y), w, h, fc=WHITE, ec=INK, lw=.65, zorder=2))
    ax.imshow(
        pixels, extent=(x, x + w, y, y + h), interpolation="none",
        aspect="auto", zorder=3,
    )
    if border:
        ax.add_patch(Rectangle((x, y), w, h, fc="none", ec=INK, lw=.64, zorder=4))


def box_pixels(box, camera):
    signs = np.array([[-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1], [-1, -1, 1]])
    rotation = np.column_stack((box[3:6], box[6:9], np.cross(box[3:6], box[6:9])))
    return project((signs * box[9:12]) @ rotation.T + box[:3], camera)


def project(points, camera):
    view = (points - camera[:3]) @ camera[3:12].reshape(3, 3)
    focal = 56.0 / np.tan(np.deg2rad(camera[-1]) / 2.0)
    return np.array([96., 56.]) + focal * view[:, :2] / (-view[:, 2, None]) * [1., -1.]


def mask_pixels(mask):
    rows, cols = mask.shape
    px = (np.arange(cols) + .5) * (192 / cols)
    py = (np.arange(rows) + .5) * (112 / rows)
    y, x = np.nonzero(mask >= .5)
    return px, py, np.column_stack((px[x], py[y]))


def pixel_to_panel(points, crop, bounds):
    x, y, w, h = bounds
    lo, hi = crop
    fraction = (points - lo) / (hi - lo)
    return np.column_stack((x + fraction[:, 0] * w, y + (1 - fraction[:, 1]) * h))


def mask_shape(ax, mask, crop, bounds, *, fill, edge):
    px, py, _ = mask_pixels(mask)
    u = pixel_to_panel(np.column_stack((px, np.zeros_like(px))), crop, bounds)[:, 0]
    v = pixel_to_panel(np.column_stack((np.zeros_like(py), py)), crop, bounds)[:, 1]
    ax.contourf(u, v, mask, levels=(.5, 1.01), colors=[fill], antialiased=True, zorder=3.2)
    ax.contour(u, v, mask, levels=(.5,), colors=[edge], linewidths=.56, zorder=3.3)


def silhouettes(ax, data):
    ground, predicted = data["mask_gt"], data["mask_prediction"]
    boxes = tuple(box_pixels(data[key], data["camera"]) for key in ("top_true_box", "top_pred_box"))
    _, _, gt_coords = mask_pixels(ground)
    _, _, pred_coords = mask_pixels(predicted)
    points = np.vstack((gt_coords, pred_coords, *boxes))
    crop = np.array([points.min(axis=0) - 6., points.max(axis=0) + 6.])

    for x, mask, box, name in zip(
        (.72, 1.74), (ground, predicted), boxes, (r"$m_{\mathrm{gt}}$", r"$\hat{m}$"), strict=True
    ):
        frame = (x, 2.93, .66, .42)
        ax.add_patch(Rectangle(frame[:2], frame[2], frame[3], fc="#FFFCF5", ec="#DDCAA4", lw=.60, zorder=2))
        mask_shape(ax, mask, crop, frame, fill="#EBC976", edge="#85661E")
        p = pixel_to_panel(box, crop, frame)
        ax.plot(*p.T, lw=.55, ls=(0, (2.6, 1.6)), color="#604917", zorder=3.5)
        label(ax, x + .33, 2.783, name, 10.3)
    arrow(ax, [(1.40, 3.15), (1.72, 3.15)], color=GOLD, dashed=True, width=.95, head=7.5)
    label(ax, 1.56, 3.515, r"$\mathcal{L}_{\mathrm{sil}} + \mathcal{L}_{\mathrm{box}}$", 9.4, color=GOLD)

    node(ax, (2.66, 2.891, 1.63, .535), fill=AMBER, edge=GOLD, encoder=True)
    label(ax, 3.447, 3.154, "Silhouette Decoder", 9.2, bold=True)
    arrow(ax, [(2.646, 3.15), (2.419, 3.15)], color=GOLD, dashed=True, width=.95, head=7.5)
    arrow(ax, [(2.89, 2.214), (2.89, 2.887)], color=GOLD, dashed=True)


def offset_overlapping_dots(points, bounds):
    """Keep proposal variants distinct while anchoring leaders at their poses."""
    x, y, w, h = bounds
    low, high = (x + .032, y + .032), (x + w - .032, y + h - .032)
    relaxed = points.copy()
    first, second = np.triu_indices(len(points), k=1)
    gap = .054
    for _ in range(105):
        steps = relaxed[first] - relaxed[second]
        distance = np.linalg.norm(steps, axis=1)
        near = distance < gap
        unit = steps[near] / np.maximum(distance[near, None], 1e-8)
        heading = (first[near] + second[near]) * 2.399963
        exact = distance[near] < 1e-8
        unit[exact] = np.column_stack((np.cos(heading[exact]), np.sin(heading[exact])))
        push = .35 * (gap - distance[near, None]) * unit
        update = .085 * (points - relaxed)
        np.add.at(update, first[near], push)
        np.add.at(update, second[near], -push)
        relaxed = np.clip(relaxed + update, low, high)
    return relaxed


def dense_teacher(ax, data):
    candidate = project(data["candidate_world"], data["camera"])
    footprint = box_pixels(data["teacher_box"], data["camera"])
    points = np.vstack((footprint, candidate))
    crop = np.array([points.min(axis=0) - [8., 7.], points.max(axis=0) + [8., 7.]])
    inset = (4.75, 2.828, 1.80, .735)
    ax.add_patch(FancyBboxPatch(
        inset[:2], inset[2], inset[3], boxstyle="round,pad=0,rounding_size=.045",
        facecolor="#FFFCF6", edgecolor="#D8C49D", linewidth=.75, zorder=2
    ))
    ax.add_patch(Polygon(
        pixel_to_panel(footprint, crop, inset), closed=True, facecolor="#F1E1BC",
        edgecolor="#BD9E5D", linewidth=.73, joinstyle="round", zorder=3.2,
    ))
    anchors = pixel_to_panel(candidate, crop, inset)
    dots = offset_overlapping_dots(anchors, inset)
    for original, marker in zip(anchors, dots, strict=True):
        if np.linalg.norm(marker - original) > .018:
            line(ax, [original, marker], color="#9E8662", width=.31, zorder=3.6)
    valid, success = data["legal"], data["candidate_success"]
    for indices, color in ((valid & success, GREEN), (valid & ~success, RED)):
        ax.scatter(*dots[indices].T, s=10.0, c=color, edgecolors=WHITE, linewidths=.34, zorder=4.1)
    ax.scatter(*dots[~valid].T, s=12.0, c=RED, marker="x", linewidths=.86, zorder=4.15)
    label(ax, 5.65, 2.685, f"{int(data['train_legal_labels']) / 1e6:.2f}M labels", 9.0, bold=True)

    arrow(ax, [(6.570, 3.181), (6.892, 3.181)], color=GOLD, dashed=True, width=.95, head=8.2)
    node(ax, (6.914, 2.910, 1.65, .55), fill=AMBER, edge=GOLD)
    label(ax, 7.739, 3.273, "Dense Geometric", 10.0, bold=True)
    label(ax, 7.739, 3.087, "Teacher", 10.0, bold=True)
    arrow(ax, [(7.744, 2.909), (7.744, 2.166)], color=GOLD, dashed=True, width=1.11)
    label(ax, 7.91, 2.655, r"$\mathcal{L}_{\mathrm{DAgger}}$", 10.0, color=GOLD, ha="left")

    for y, color, marker, title in (
        (3.375, GREEN, "o", "Success"), (3.191, RED, "o", "Failed"), (3.007, RED, "x", "Masked"),
    ):
        ax.scatter([9.122], [y], marker=marker, s=13.0, c=color, linewidths=.85, zorder=5)
        label(ax, 9.255, y, title, 8.15, ha="left")
    label(ax, 9.0, 2.752, "32 proposal slots", 7.85, color=SECONDARY, ha="left")


def telemetry(ax, data):
    x0, x1 = 1.052, 2.109
    lower, upper = .642, 1.347
    records = data["time_s"]
    xx = x0 + (x1 - x0) * records / records[-1]
    boundary = np.flatnonzero(data["phases"] == 3)[0]
    split = (xx[boundary - 1] + xx[boundary]) / 2.
    ax.add_patch(Rectangle((.70, lower), 1.429, upper - lower, fc="#FBFDFF", ec="#ABBCCB", lw=.65, zorder=2))
    ax.add_patch(Rectangle((x0, lower + .005), split - x0, upper - lower - .01, fc="#EEF4FB", ec="none", zorder=2.1))
    ax.add_patch(Rectangle((split, lower + .005), x1 - split, upper - lower - .01, fc="#F5F8FC", ec="none", zorder=2.1))
    line(ax, [(split, lower + .018), (split, upper - .018)], color="#92ABBF", width=.54, zorder=3)
    label(ax, .708, 1.413, "25 Hz", 7.0, ha="left", color=SECONDARY)
    label(ax, (x0 + split) / 2., 1.413, r"$H_0$", 8.2)
    label(ax, (split + x1) / 2., 1.413, r"$H_1$", 8.2)

    channels = (
        data["q"][:, 1], data["dq"][:, 1], data["tracking"][:, 4], data["fk"][:, 2],
        data["current"][:, 1], data["current"][:, 2], data["current"][:, 6],
    )
    centers = (1.273, 1.174, 1.073, .976, .875, .793, .712)
    for channel, y, color in zip(channels, centers, WAVE_COLORS, strict=True):
        midpoint = (channel.min() + channel.max()) / 2.
        span = max(float(np.ptp(channel)), 1.e-6)
        yy = y + .069 * (channel - midpoint) / span
        line(ax, [(x0, y), (x1, y)], color="#CCDCEB", width=.35, zorder=2.5)
        ax.plot(xx, yy, color=color, lw=.74, solid_capstyle="round", zorder=3.1)
    for y, text in zip(
        (*centers[:4], centers[5]), (r"$q$", r"$\dot{q}$", r"$e_q$", r"$\mathrm{FK}$", r"$I_{\mathrm{raw}}$"),
        strict=True,
    ):
        label(ax, .732, y, text, 7.2, ha="left")

    for i, color in enumerate(WAVE_COLORS):
        y = lower + .016 + (6 - i) * .095
        ax.add_patch(Rectangle((2.174, y), .073, .079, fc=color, ec="none", zorder=3, alpha=.65))
    ax.add_patch(Rectangle((2.162, lower + .003), .095, upper - lower - .006, ec=INK, fc="none", lw=.58, zorder=3.2))


def encoders(ax, data):
    insert_image(ax, data["rgb"], (.70, 1.514, 1.429, 1.429 * 112 / 192), border=True)
    label(ax, 1.414, 2.396, "Top RGB", 9.1, bold=True)
    telemetry(ax, data)

    node(ax, (2.341, 1.684, 1.328, .534), encoder=True)
    label(ax, 2.998, 1.953, "GroupNorm CNN", 9.15, bold=True)
    arrow(ax, [(2.143, 1.954), (2.332, 1.954)], head=8.3)
    arrow(ax, [(3.678, 1.954), (3.867, 1.954)], head=8.3)

    node(ax, (3.877, 1.684, .755, .534))
    label(ax, 4.2545, 2.024, "12D Box", 8.8, bold=True)
    label(ax, 4.2545, 1.826, r"$\hat{b}$", 11)
    arrow(ax, [(4.642, 1.954), (4.862, 1.954)], head=8.3)
    node(ax, (4.872, 1.684, 1.230, .534))
    label(ax, 5.487, 2.026, "Candidate Gen.", 8.75, bold=True)
    label(ax, 5.487, 1.822, r"$|\mathcal{G}_{\mathrm{valid}}|\;\leq\;32$", 9.2)

    node(ax, (2.435, .656, 1.648, .668), encoder=True)
    label(ax, 3.232, 1.071, "Dual-Branch TCN", 9.35, bold=True)
    label(ax, 3.230, .876, r"49D Kin + Gated 7D $I$", 7.65)
    arrow(ax, [(2.268, .984), (2.427, .984)], head=7.8)
    arrow(ax, [(4.092, .984), (4.312, .984)], head=8.3)

    node(ax, (4.321, .656, 1.275, .668))
    label(ax, 4.9585, 1.077, r"$Z_{\mathrm{hist}}$", 11)
    label(ax, 4.9585, .874, r"$12\ H_0 + 12\ H_1$", 8.9)


def decision_and_execution(ax, data):
    node(ax, (6.490, .710, 1.691, 1.445))
    label(ax, 7.3355, 1.807, "Set-Aware Selector", 9.90, bold=True)
    label(ax, 7.3355, 1.532, r"2$\times$ Cross-Attn /", 8.5)
    label(ax, 7.3355, 1.348, r"2$\times$ Self-Attn", 8.5)
    line(ax, [(6.501, .990), (8.169, .990)], color="#839DB3", width=.72)
    label(ax, 7.3355, .845, "Press / Sweep heads", 7.5)

    arrow(ax, [(6.112, 1.954), (6.483, 1.954)])
    arrow(ax, [(5.610, .984), (6.232, .984), (6.232, 1.171), (6.483, 1.171)])
    arrow(ax, [(3.380, 2.198), (3.380, 2.354), (6.928, 2.354), (6.928, 2.164)], width=.88, head=7.5)
    label(ax, 5.151, 2.354, "RGB tokens", 7.55, color=SECONDARY,
          bbox=dict(fc=WHITE, ec="none", pad=.80))
    # The Press/Sweep heads share the public observations and operate beside
    # the terminal selector. Meet the selector's wire at the controller input.
    arrow(ax, [(2.208, .638), (2.208, .516), (6.145, .516), (6.145, .845), (6.483, .845)],
          width=.82, head=7.9)
    # A short gap at the crossing separates the box-to-probe connection
    # from the TCN-to-token connection.
    line(ax, [(4.255, 1.682), (4.255, 1.027)], width=.82)
    line(ax, [(4.255, .942), (4.255, .516)], width=.82)
    ax.scatter([4.255], [.516], s=5.0, c=INK, zorder=6)
    line(ax, [(8.182, .845), (8.583, .845), (8.583, 1.485)], width=.95)
    arrow(ax, [(8.185, 1.485), (9.053, 1.485)], width=1.18)
    ax.scatter([8.583], [1.485], s=6, c=INK, zorder=6)
    label(ax, 8.623, 1.815, "Macro /\nTop-1 Grasp", 8.15, linespacing=1.15)

    node(ax, (9.065, .730, 1.745, .849), fill=GRAY)
    label(ax, 9.938, 1.381, "Joint Impedance", 9.4, bold=True)
    label(ax, 9.938, 1.204, "Controller", 9.4, bold=True)
    label(ax, 9.938, 1.009, "Diff-IK + MIT PD", 8.05)
    label(ax, 9.938, .846, "(2.245 / 2.32 Nm)", 7.65)

    robot = data["robot_rgba"]
    height = .813
    insert_image(ax, robot, (9.757, 1.609, height * robot.shape[1] / robot.shape[0], height))
    label(ax, 9.403, 2.199, "Yam_B", 9.2, bold=True)
    arrow(ax, [(9.974, 1.583), (9.974, 1.713)], width=.93, head=7.5)
    arrow(ax, [(10.393, 1.683), (10.911, 1.683), (10.911, .294), (1.510, .294), (1.510, .630)],
          color="#1D242B", width=1.14, head=9.0)
    label(ax, 5.771, .294,
          r"1-Retry Gate ($w\leq3.5$ mm, $\Delta I\leq0.65$ A $\rightarrow$ Top-2)",
          8.45, color="#1D242B", bbox=dict(fc=WHITE, ec="none", pad=2.05))


def load(path):
    with np.load(path, allow_pickle=False) as archive:
        data = {name: archive[name] for name in archive.files}
    meta = json.loads(data["meta"].item())
    if data["rgb"].shape != (112, 192, 3) or data["rgb"].dtype != np.uint8:
        raise ValueError("Expected native 192 × 112 Top RGB.")
    if len(data["legal"]) != 32 or np.any(data["candidate_success"] & ~data["legal"]):
        raise ValueError("Expected 32 candidate slots with labels masked by legality.")
    if not np.allclose(np.diff(data["time_s"]), 1. / 25, atol=1.e-4, rtol=0.):
        raise ValueError("Expected a contiguous 25 Hz replay.")
    if int(data["train_legal_labels"]) != meta["train_legal_labels"]:
        raise ValueError("Dense-label total differs from the extraction provenance.")
    return data


def render(data, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    with matplotlib.rc_context(STYLE):
        fig = plt.figure(figsize=SIZE, facecolor=WHITE)
        ax = fig.add_axes((0., 0., 1., 1.))
        ax.set(xlim=(0., SIZE[0]), ylim=(0., SIZE[1]))
        ax.set_axis_off()
        ruled_lanes(ax)
        encoders(ax, data)
        decision_and_execution(ax, data)
        silhouettes(ax, data)
        dense_teacher(ax, data)
        pdf = output_dir / "fig2_architecture.pdf"
        png = output_dir / "fig2_architecture.png"
        fig.savefig(pdf, dpi=300, metadata={"Title": "Fig. 2. Training and deployed architecture"})
        fig.savefig(png, dpi=300, metadata={"Title": "Fig. 2. Training and deployed architecture"})
        plt.close(fig)
    return pdf, png


def main():
    here = Path(__file__).resolve().parent
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=here / "fig2_inputs.npz")
    parser.add_argument("--output-dir", type=Path, default=here)
    args = parser.parse_args()
    for path in render(load(args.inputs), args.output_dir):
        print(path)


if __name__ == "__main__":
    main()

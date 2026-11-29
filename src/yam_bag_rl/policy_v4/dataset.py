"""Collection, dataset inspection and portable tensor storage for V4."""
import json
from pathlib import Path

import torch

from .models import Sequence
from .rollouts import collect_grasps, statistics
from .training import Rows


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def save_dataset(path, rows):
    temporary = path.with_suffix(".tmp")
    torch.save(dict(sequence=vars(rows.seq), **{k: v for k, v in vars(rows).items() if k != "seq"}), temporary)
    temporary.replace(path)


def read_dataset(path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    return Rows(Sequence(**payload.pop("sequence")), **payload)


def inspect_pilot(rows, outcomes, env):
    seq = rows.seq
    mask_area = (seq.images[:, :, 3] > 0).sum(dim=(-1, -2))
    good_clock = (seq.timestamps[:, 1:] >= seq.timestamps[:, :-1]).all()
    candidate_index = ((rows.choices >= 0) & (rows.choices < env.count)).all()
    no_duplicate = (rows.choices.sort(1).values.diff(dim=1) != 0).all()
    branch_consistent = bool(torch.equal(rows.success, torch.stack([a["task_success"].bool()
                                                                  for a in outcomes], 1)))
    valid_frames = seq.history[seq.valid]
    checks = dict(uint8_camera=seq.images.dtype == torch.uint8 and seq.images.shape[2:] == (4, 128, 128),
                  nonempty_masks=bool((mask_area > 200).all()), monotonic_sensor_timestamps=bool(good_clock),
                  finite_valid_history=bool(valid_frames.isfinite().all()), legal_candidate_indices=bool(candidate_index),
                  distinct_candidates_per_state=bool(no_duplicate), executed_label_matches=branch_consistent,
                  both_label_classes=bool(rows.success.any() and (rows.valid & ~rows.success).any()))
    return dict(status="PASS" if all(checks.values()) else "FAIL", checks=checks, contexts=len(rows.groups),
                executions=rows.valid.numel(), valid_executions=int(rows.valid.sum()),
                positive_rate=float(rows.success.sum() / rows.valid.sum().clamp_min(1)),
                mean_visible_mask_pixels=mask_area.float().mean(0).tolist(),
                absolute_xy_camera_vs_debug_mean_m=float(
                    (env.geometry0[:, :2] - env.tensor(env.layout)[:, :2]).abs().mean()))


def collect_dataset(env, v3, output, *, target, seed):
    generator = torch.Generator(device=env.torch_device).manual_seed(seed + 67)
    patterns = ("random", "v3", "fixed", "random", "no_try", "v3", "random", "fixed")
    batches, compositions = [], []
    valid = 0
    for i in range(64):
        count = 2 if i == 0 and env.worlds >= 256 else 3
        kind = patterns[i % len(patterns)]
        rows, outcomes = collect_grasps(env, seed + 101*i, 100_000 + env.worlds*i, kind=kind, v3=v3,
                                         generator=generator, branches=count)
        if i == 0:
            pilot = inspect_pilot(rows, outcomes, env)
            write_json(output / "dataset_pilot.json", pilot)
            if pilot["status"] != "PASS":
                raise RuntimeError("The initial camera/history/candidate-label inspection failed")
        batch = rows.to("cpu")
        batches.append(batch)
        valid += int(batch.valid.sum())
        compositions.append(dict(kind=kind, n=int(batch.valid.sum()), attempts=batch.valid.numel(),
                                 statistics=statistics(outcomes[0])))
        print(f"dataset batch {i+1}: {kind}, {valid} valid labels", flush=True)
        if valid >= target and i >= 4:
            break
    if valid < target:
        raise RuntimeError(f"Collected only {valid} of {target} requested valid labels")
    rows = Rows.join(batches)
    save_dataset(output / "scorer_dataset.pt", rows)
    write_json(output / "dataset_summary.json", dict(contexts=len(rows.groups), valid_labels=valid,
               total_labels=rows.valid.numel(), positive_rate=float(rows.success.sum() / valid),
               physical_invalid_labels=int((~rows.valid).sum()), branches_per_context=[2, 3],
               camera_contexts=["v0", "v1", "vg"], composition=compositions))
    return rows

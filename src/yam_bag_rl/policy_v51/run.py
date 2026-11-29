"""Staged V5.1 experiments. Each stage writes to its own artifact directory."""

import argparse
import json
from pathlib import Path

import torch
import warp as wp

from ..policy_v5.bag_physics_audit import AuditMemory


def write(path, item):
    path.write_text(json.dumps(item, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("geometry", "geometry-confirm", "gradient", "gate-control", "preflight", "domain-reaudit", "domain-reaudit-baseline", "selector", "selector-coverage", "selector-refine", "effort", "sweep", "sweep-ramp", "sweep-scaled",
                                          "macro", "domain", "joint", "kin", "fixed-absolute", "fixed-scaled", "evaluation", "benchmark", "lock", "plots"))
    parser.add_argument("--config", type=Path, default=Path("configs/policy_v51/development.json"))
    parser.add_argument("--output", type=Path, default=Path("runs/policy-v5.1"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--worlds", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--frozen", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    args.config_path = args.config
    args.config = json.loads(args.config.read_text())
    seed = args.seed if args.seed is not None else args.config["experiment_seed"]
    torch.manual_seed(seed)
    if args.stage == "lock":
        from .final import manifest
        manifest(args)
        return
    if args.stage == "plots":
        from .report import plot
        plot(args.output)
        return
    wp.init()
    stream = torch.cuda.Stream(device=args.device)
    with torch.cuda.stream(stream), wp.ScopedStream(wp.stream_from_torch(stream)):
        with AuditMemory(args.device, args.output, report=f"{args.stage}_memory.json") as memory:
            memory.phase = args.stage
            if args.stage == "geometry":
                from .geometry import run
            elif args.stage == "geometry-confirm":
                from .geometry import confirm as run
            elif args.stage in ("sweep","sweep-ramp","sweep-scaled"):
                from .sweep import run
            elif args.stage == "preflight":
                from .preflight import run
            elif args.stage in ("domain-reaudit","domain-reaudit-baseline"):
                from .preflight import reaudit as run
            elif args.stage == "gate-control":
                from .gradient import controlled_gate as run
            elif args.stage == "gradient":
                from .gradient import run
            else:
                from .experiment import run
            run(args, memory)
            stream.synchronize()
            write(args.output / f"{args.stage}_memory.json", memory.result("PASS"))


if __name__ == "__main__":
    main()

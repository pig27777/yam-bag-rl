"""Run isolated V5.3 development, training, and locked evaluation stages."""

import argparse
import json

import torch
import warp as wp

from ..policy_v4_iter.memory import MemoryGuard
from .inputs import CONFIG_DIR, OUTPUT

RIM_AUDIT = OUTPUT / "inputs" / "phase1_rim_audit.json"
DEV = (533087, 61_500_000)
WORLDS = 256


def configuration():
    return json.loads((CONFIG_DIR / "rim_sweep.json").read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("phase1", "refresh", "preflight", "joint", "held-out"))
    from ..policy_v52.stage1 import ROLES
    parser.add_argument("--role", choices=ROLES, help="Run one independent training arm")
    parser.add_argument("--through-round", type=int, choices=range(1, 43), metavar="1..42",
                        help="Checkpoint and yield the GPU at this joint round")
    args = parser.parse_args()
    if args.role and args.stage not in ("refresh", "joint"):
        parser.error("--role applies to refresh and joint")
    if args.through_round and args.stage != "joint":
        parser.error("--through-round applies to joint")
    args.output, args.device, args.config = OUTPUT, "cuda:0", configuration()
    args.output.mkdir(parents=True, exist_ok=True)
    tag = args.stage
    if args.role:
        tag += "_" + args.role
    if args.through_round:
        tag += f"_r{args.through_round:02}"
    torch.manual_seed(530811)
    wp.init()
    stream = torch.cuda.Stream(device=args.device)
    with torch.cuda.stream(stream), wp.ScopedStream(wp.stream_from_torch(stream)):
        with MemoryGuard(args.device, args.output, report=f"{tag}_memory.json") as memory:
            if args.stage == "phase1":
                from .audit import run
                run(args, memory)
            elif args.stage == "refresh":
                from .refresh import run
                run(args, memory)
            elif args.stage == "joint":
                from .joint import run
                run(args, memory)
            elif args.stage == "preflight":
                from .final import preflight
                preflight(args, memory)
            else:
                from .final import run
                run(args, memory)
            stream.synchronize()


if __name__ == "__main__":
    main()

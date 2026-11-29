"""Run V5.2 development stages with a device-wide memory guard."""

import argparse
import json
from pathlib import Path

import torch
import warp as wp

from ..policy_v4_iter.memory import MemoryGuard


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("phase0", "stage1", "joint", "held-out"))
    args = parser.parse_args()
    args.output = Path("runs/policy-v52-wide-scratch")
    args.output.mkdir(parents=True, exist_ok=True)
    args.config = json.loads(Path("configs/policy_v51/development.json").read_text())
    args.device = "cuda:0"
    torch.manual_seed(521879)
    wp.init()
    stream = torch.cuda.Stream(device=args.device)
    with torch.cuda.stream(stream), wp.ScopedStream(wp.stream_from_torch(stream)):
        with MemoryGuard(args.device, args.output, report=f"{args.stage}_memory.json") as memory:
            if args.stage == "phase0":
                from .phase0 import run
            elif args.stage == "stage1":
                from .stage1 import run
            elif args.stage == "joint":
                from .joint import run
            else:
                from .final import run
            run(args, memory)
            stream.synchronize()


if __name__ == "__main__":
    main()

"""Verify and install the V5.2 Stage 1 inputs for the locked experiment."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
from shutil import copy2


OUTPUT = Path("runs/policy-v53-alt-train")
V52 = OUTPUT / "inputs" / "v52"
CONFIG_DIR = Path("configs/policy_v53")


def manifest():
    return json.loads((CONFIG_DIR / "inputs.json").read_text())


def warm_checkpoint(role, root=V52):
    item = manifest()["v52_stage1"][role]
    path = root / item["path"]
    if not path.is_file():
        raise FileNotFoundError(f"{path} is required. See {CONFIG_DIR / 'README.md'} for warm-start setup.")
    with path.open("rb") as handle:
        fingerprint = file_digest(handle, "sha256").hexdigest()
    if fingerprint != item["sha256"]:
        raise ValueError(f"SHA-256 does not match the V5.2 Stage 1 input for {role}: {path}")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v52-run", type=Path, help="Directory containing the V5.2 stage1 folder")
    args = parser.parse_args()
    for role in manifest()["v52_stage1"]:
        if args.v52_run is not None:
            source = warm_checkpoint(role, args.v52_run)
            dest = V52 / source.relative_to(args.v52_run)
            dest.parent.mkdir(parents=True, exist_ok=True)
            if source.resolve() != dest.resolve():
                pending = dest.with_suffix(".tmp")
                copy2(source, pending)
                pending.replace(dest)
        print(role, warm_checkpoint(role))


if __name__ == "__main__":
    main()

"""Materialize a *trusted* coding checkout beside the BCIR engine for lab work."""

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def assemble(coding, *, stage=False):
    if coding.is_symlink() or not (coding / "TRAINING_LANGREF.md").is_file():
        raise ValueError("expected the Modular AI coding directory")
    target = HERE.parent / "training"
    if target.exists() or target.is_symlink():
        raise ValueError("training directory already exists")
    with tempfile.TemporaryDirectory(dir=HERE.parent) as tmp:
        root = Path(tmp) / "training"
        for src in (coding, HERE / "tools", HERE / "pins", HERE / "schema"):
            for file in src.rglob("*"):
                if file.is_symlink():
                    raise ValueError(f"unexpected link: {file}")
                if file.is_dir() or "__pycache__" in file.parts:
                    continue
                out = root / file.relative_to(src if src == coding else HERE)
                if out.exists():
                    raise ValueError(f"corpus overlaps toolkit: {out.name}")
                out.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(file, out)
        root.rename(target)
    if stage:
        # The original conformance gates enumerate tracked source and CSV fixtures.
        # Restrict this option to a disposable CI checkout.
        subprocess.run(["git", "add", "-f", "--", "training"], cwd=HERE.parent, check=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("coding", type=Path)
    p.add_argument("--stage", action="store_true", help="disposable CI checkout only")
    args = p.parse_args()
    assemble(args.coding, stage=args.stage)

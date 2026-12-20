"""Lossless slices of a FP32 B1 checkpoint in the engine's contiguous order."""

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

COUNT = 4820672
EMBED = 8192 * 192
TWO_BLOCKS = (COUNT - EMBED - 192) // 4
SLICES = (
    ("embed0", EMBED // 2),
    ("embed1", EMBED // 2),
    ("layers01", TWO_BLOCKS),
    ("layers23", TWO_BLOCKS),
    ("layers45", TWO_BLOCKS),
    ("layers67_norm", TWO_BLOCKS + 192),
)


def load_weights(run, when):
    info = json.loads((run / "training.json").read_bytes())[when]
    path = run / (when + ".f32")
    if path.exists():
        raw = path.read_bytes()
    else:
        chunks = []
        for label, n in SLICES:
            with gzip.open(run / when / (label + ".f32.gz"), "rb") as stream:
                block = stream.read(4 * n + 1)
            if len(block) != 4 * n:
                raise ValueError("invalid checkpoint slice")
            chunks.append(block)
        raw = b"".join(chunks)
    if len(raw) != COUNT * 4 or hashlib.sha256(raw).hexdigest() != info["sha256"]:
        raise ValueError("checkpoint integrity failure")
    return np.frombuffer(raw, dtype="<f4")


def archive(run, dest):
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "training.json").write_bytes((run / "training.json").read_bytes())
    for when in ("wall", "final"):
        (dest / when).mkdir(exist_ok=True)
        weights = load_weights(run, when)
        offset = 0
        for label, n in SLICES:
            payload = weights[offset : offset + n].tobytes()
            (dest / when / (label + ".f32.gz")).write_bytes(
                gzip.compress(payload, compresslevel=3, mtime=0)
            )
            offset += n
        if load_weights(dest, when).tobytes() != weights.tobytes():
            raise ValueError("lossy export")


if __name__ == "__main__":
    import sys

    archive(Path(sys.argv[1]), Path(sys.argv[2]))

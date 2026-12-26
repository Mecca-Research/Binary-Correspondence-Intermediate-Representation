"""Audit the loss weights induced by sparse supervision, including per-update normalization."""

from __future__ import annotations

import argparse
import csv
import json
import struct
from collections import Counter
from pathlib import Path

from paired import check, save, sha

TASKS = ("mqar", "kv", "value_swap", "query_change", "order", "passkey")


def exposure(folder, seed):
    path = folder / f"seed{seed}.rcl"
    expected = json.loads((folder / "inputs.json").read_bytes())["files"][path.name]
    check(sha(path) == expected, seed)
    raw = path.read_bytes()
    v, vocab, n, t, task = struct.unpack_from("<5I", raw, 8)
    check((v, vocab, n, t, task) == (1, 512, 10400, 256, 100), "unexpected data")
    kinds = raw[64 + 4 * n * t : 64 + 5 * n * t]
    groups = struct.unpack(f"<{n}I", raw[64 + 5 * n * t :])
    sequences, targets, weights = Counter(), Counter(), Counter()
    with (folder / f"{seed}-0/steps.csv").open(encoding="ascii") as f:
        steps = list(csv.DictReader(f))
    check(len(steps) == 650, "step count")
    for i, row in enumerate(steps):
        batch = Counter()
        for j in range(16 * i, 16 * i + 16):
            code = groups[j]
            check(1 <= code <= len(TASKS), "unknown task")
            label = TASKS[code - 1]
            sequences[label] += 1
            count = t - kinds.count(0, j * t, (j + 1) * t)
            batch[label] += count
        total = sum(batch.values())
        check(total == int(row["scored"]) and total > 0, (seed, i))
        targets.update(batch)
        for label, c in batch.items():
            weights[label] += c / total / len(steps)
    check(abs(sum(weights.values()) - 1) < 1e-9, seed)
    return {
        label: dict(
            sequences=sequences[label], targets=targets[label], mean_loss_weight=weights[label]
        )
        for label in TASKS
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    folder = parser.parse_args().work
    save(folder / "exposure.json", {s: exposure(folder, s) for s in (101, 202, 303)})

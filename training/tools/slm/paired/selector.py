"""Calibrate two KBLOCK implementations. Lower only bit-checked, exact shapes."""

from __future__ import annotations

import json
import math
import random
import statistics
import subprocess
from pathlib import Path


def shapes():
    # Same dimensions in every transpose class, no held-out geometry in the fit.
    train = [
        (m, n, k)
        for m in (4, 16, 31, 64, 192, 384, 768)
        for n, k in (
            (16, 16),
            (32, 64),
            (64, 128),
            (93, 129),
            (128, 256),
            (256, 128),
            (320, 128),
            (128, 320),
        )
    ]
    held = [
        (1, 128, 128),
        (8, 32, 128),
        (17, 31, 63),
        (33, 96, 128),
        (127, 129, 65),
        (128, 128, 128),
        (255, 256, 64),
        (512, 128, 352),
        (512, 64, 128),
    ]
    for m in (256, 1024):
        held.extend(
            (m, n, k)
            for n, k in (
                (128, 128),
                (64, 128),
                (32, 128),
                (336, 128),
                (352, 128),
                (128, 336),
                (128, 352),
                (512, 128),
            )
        )
    held.extend([(256, 256, 32), (256, 256, 16), (256, 32, 256), (256, 16, 256)])
    return [
        [(a, b, *shape) for a, b in ((0, 0), (0, 1), (1, 0)) for shape in group]
        for group in (train, held)
    ]


def features(shape):
    ta, tb, m, n, k = shape
    flop = 2 * m * n * k
    traffic = 4 * (m * n + n * k + m * k)
    tiles = math.ceil(m / 6) * math.ceil(n / 16)
    packing = 4 * (m * k + k * n)
    # A power-law time model with orientation, compulsory traffic and edge occupancy.
    occupancy = m * n / (96 * tiles)
    return [
        math.log(flop),
        math.log(traffic),
        math.log(packing),
        math.log(m),
        math.log(n),
        math.log(k),
        math.log(occupancy),
        float(k % 8 != 0),
        float(m < 12),
        float(k < 32),
        ta,
        tb,
        ta * math.log(m),
        tb * math.log(n),
        math.log1p(flop / traffic),
        math.log1p(traffic / 32768),
    ]


def calibrate(binary: Path, output: Path):
    import numpy as np

    caps = subprocess.check_output([str(binary.resolve()), "--caps"], text=True)
    asm_mask, tensor_mask = map(int, caps.split())
    train, held = shapes()
    order = train + held
    if len(order) != len(set(order)):
        raise ValueError("training/evaluation overlap")
    random.Random(101).shuffle(order)
    raw = subprocess.check_output(
        [str(binary.resolve())],
        input="".join(" ".join(map(str, s)) + "\n" for s in order),
        text=True,
    )
    rows = {}
    for s, line in zip(order, raw.splitlines(), strict=True):
        fields = line.split()
        if list(map(int, fields[:5])) != list(s) or len(fields) != 24:
            raise ValueError("measurement census")
        times = [list(map(float, fields[i::2])) for i in (6, 7)]
        rows[s] = dict(
            shape=s, stock=int(fields[5]), ns=times, median=list(map(statistics.median, times))
        )
    x = np.array([features(s) for s in train])
    y = np.log([rows[s]["median"] for s in train])
    center = x.mean(axis=0)
    scale = x.std(axis=0)
    z = (x - center) / scale
    coef = np.linalg.solve(z.T @ z + 0.1 * np.eye(z.shape[1]), z.T @ (y - y.mean(axis=0)))
    # No measured test duration enters the vote. Keep BCIR's policy for a close call.
    header = []
    for s in held:
        row = rows[s]
        cost = np.exp(y.mean(axis=0) + (np.array(features(s)) - center) / scale @ coef).tolist()
        pick = row["stock"] if max(cost) < 1.05 * min(cost) else int(cost[1] < cost[0])
        row.update(predicted_ns=cost, pick=pick)
        header.append("    {" + ", ".join(map(str, (*s, pick))) + "},")
    measures = [rows[s] for s in held]

    def total(field):
        return sum(r["median"][r[field]] for r in measures)

    best = sum(min(r["median"]) for r in measures)
    score = {
        field: dict(
            wins=sum(r["median"][r[field]] == min(r["median"]) for r in measures),
            ns=total(field),
            regret=total(field) / best - 1,
        )
        for field in ("stock", "pick")
    }
    score.update(
        shapes=len(held),
        switched=sum(r["stock"] != r["pick"] for r in measures),
        median_absolute_percentage_error=[
            statistics.median(abs(r["predicted_ns"][i] / r["median"][i] - 1) for r in measures)
            * 100
            for i in (0, 1)
        ],
    )
    doc = dict(
        numpy=np.__version__,
        asm_mask=asm_mask,
        tensor_mask=tensor_mask,
        model="log ridge 0.1",
        margin=0.05,
        center=center.tolist(),
        scale=scale.tolist(),
        intercept=y.mean(axis=0).tolist(),
        coefficients=coef.tolist(),
        calibration=[rows[s] for s in train],
        held_out=measures,
        score=score,
    )
    (output / "costs.json").write_text(
        json.dumps(doc, allow_nan=False, sort_keys=True) + "\n", encoding="ascii", newline="\n"
    )
    (output / "choices.h").write_text("\n".join(header) + "\n", encoding="ascii", newline="\n")
    print(score)

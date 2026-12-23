#!/usr/bin/env python3
"""R0b B1 diagnostic: read what B1's two additions did to attention after training.

For each trained run (r0_run.py writes ARM_sSEED.weights and ARM_sSEED.layout.json beside its JSON),
this reports per attention layer:

- QK-norm gains: with QK-norm, q and k have unit RMS times their learned gains, so an attention
  logit is at most sqrt(head_dim) * max|g_q| * max|g_k|. At the initial gains of 1 and head_dim 32
  that is 5.66, so the softmax over 256 keys cannot put more than about e^11.3 / (e^11.3 + 255) on one key.
  The reported "logit cap" is that bound with the trained gains.
- G1 head-wise gate: the bias per head (sigmoid(0) = 0.5 at init) and the row norm of its weight.
- kv1 at T256, rescored from the saved weights (a check that the weights are the run's).

    python3 r0b_b1_diag.py --lib bcir_mixer_ext.so --data BAKEOFF_DATA RUN_DIR/B0_s101.json ...
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, os.environ.get("BCIR_ROOT") or str(HERE.parents[2]))

import r0_run as R  # noqa: E402
from bcir.hosted.models.mixer_ext import NativeMixerExt, PrecisionPolicy, read_recall_set  # noqa: E402


def tensor(raw: bytes, ent: dict) -> list[float]:
    n = max(1, ent["rows"]) * max(1, ent["cols"])
    return list(struct.unpack_from(f"<{n}f", raw, ent["offset"] * 4))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("runs", nargs="+")
    args = ap.parse_args()
    data = Path(args.data)
    kv1 = read_recall_set(data / "recall/eval/kv1_T256.rcl")
    dh = R.D // R.H
    out = []
    for js in args.runs:
        jp = Path(js)
        rec = json.loads(jp.read_text())
        raw = jp.with_suffix(".weights").read_bytes()
        layout = json.loads(jp.with_name(jp.stem + ".layout.json").read_text())
        by = {e["name"]: e for e in layout}
        arm = rec["arm"]
        mixers = R.ARMS[arm]["mixers"]
        layers = []
        for li, mx in enumerate(mixers):
            if mx not in ("gqa", "swa"):
                continue
            row: dict = {"layer": li, "mixer": mx}
            if f"L{li}.q_norm" in by:
                gq = tensor(raw, by[f"L{li}.q_norm"])
                gk = tensor(raw, by[f"L{li}.k_norm"])
                row["gq_rms"] = round(math.sqrt(sum(x * x for x in gq) / len(gq)), 4)
                row["gk_rms"] = round(math.sqrt(sum(x * x for x in gk) / len(gk)), 4)
                row["logit_cap"] = round(
                    math.sqrt(dh) * max(abs(x) for x in gq) * max(abs(x) for x in gk), 3
                )
            if f"L{li}.bg" in by:
                bg = tensor(raw, by[f"L{li}.bg"])
                wg = tensor(raw, by[f"L{li}.wg1"])
                e = by[f"L{li}.wg1"]
                rows, cols = e["rows"], e["cols"]
                row["gate_bias"] = [round(x, 3) for x in bg]
                row["gate_sigmoid_bias"] = [round(1 / (1 + math.exp(-x)), 3) for x in bg]
                row["gate_w_rownorm"] = [
                    round(math.sqrt(sum(wg[r * cols + c] ** 2 for c in range(cols))), 3)
                    for r in range(rows)
                ]
            layers.append(row)
        spec = R.make_spec(arm, rec["ff"], batch=8, time_=256, seed=rec["seed"], threads=4)
        pol = PrecisionPolicy(**{**PrecisionPolicy.amx().__dict__, "fp64_guard_mode": "off"})
        with NativeMixerExt(args.lib, spec, pol) as m:
            m.load_weights_bytes(raw)
            r = m.evaluate(kv1["tokens"], kv1["targets"], n_batches=kv1["n"] // 8, active_time=256)
        res = {
            "run": jp.name,
            "arm": arm,
            "lr": rec["lr"],
            "kv1_T256": round(100 * r["accuracy"], 1),
            "attn_layers": layers,
        }
        out.append(res)
        print(json.dumps(res))
    sys.stdout.flush()


if __name__ == "__main__":
    main()

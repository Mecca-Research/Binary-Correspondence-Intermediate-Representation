"""Per-step training time of BCIR MIXER-EXT on the r1_run shape (B 8 x T 512), the engine's own step clock.

python speed_ext.py --arm MWMG --steps 40 --policy amx --lib bcir_mixer_ext.so --out x.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

BCIR = os.environ.get("BCIR_ROOT", str(Path(__file__).resolve().parents[3]))
WORK = os.environ.get("BCIR_VS_PT_WORK", "/tmp/bcir_vs_pytorch")  # data/, lib/, runs/, results/
sys.path.insert(0, BCIR)
sys.path.insert(0, BCIR + "/tools/models/bakeoff_r1")
import r1_run as R  # noqa: E402
from bcir.hosted.models.mixer_ext import (
    BakeoffStream,
    NativeMixerExt,
    OptimizerConfig,
    PrecisionPolicy,
)  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--warm", type=int, default=5)
    ap.add_argument("--policy", default="amx", choices=("amx", "fp32"))
    ap.add_argument("--lib", default=WORK + "/lib/base/bcir_mixer_ext.so")
    ap.add_argument("--data", default=WORK + "/data/r1")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ff = R.matched_ff(a.lib, a.arm)[0]
    spec = R.make_spec(a.arm, ff, batch=R.BATCH, time_=R.T, seed=101, threads=a.threads)
    pol = (
        PrecisionPolicy(**{**PrecisionPolicy.amx().__dict__, "fp64_guard_mode": "off"})
        if a.policy == "amx"
        else PrecisionPolicy()
    )
    st = BakeoffStream(Path(a.data) / "train_nowiki.bin", Path(a.data) / "order_s101.u32", time=R.T)
    opt = OptimizerConfig(lr=2e-3, weight_decay=0.1, grad_clip=1.0)
    n = a.warm + a.steps
    tk, tg = st.buffers(0, n, R.BATCH)
    with NativeMixerExt(a.lib, spec, pol) as m:
        t = time.perf_counter()
        ev = m.train_steps(tk, tg, steps=n, opt=opt, lrs=[2e-3] * n)
        wall = time.perf_counter() - t
        ms = m.mem_stats()
    st_ms = [e["step_ms"] for e in ev][a.warm :]
    s = sorted(st_ms)
    rec = {
        "stack": "bcir-mixer-ext",
        "arm": a.arm,
        "policy": a.policy,
        "lib": a.lib,
        "threads": a.threads,
        "steps": a.steps,
        "step_ms": st_ms,
        "median_ms": s[len(s) // 2],
        "p10_ms": s[len(s) // 10],
        "p90_ms": s[(9 * len(s)) // 10],
        "tok_s_median": R.BATCH * R.T * 1000 / s[len(s) // 2],
        "wall_s": wall,
        "loss_last": ev[-1]["loss"],
        "mem": ms,
    }
    Path(a.out).write_text(json.dumps(rec, indent=1), encoding="utf-8", newline="\n")
    print(
        a.arm, a.policy, round(rec["median_ms"], 1), "ms/step", round(rec["tok_s_median"]), "tok/s"
    )


if __name__ == "__main__":
    main()

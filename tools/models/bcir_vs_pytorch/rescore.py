"""Score every trained model of the comparison with one scorer: BCIR's MIXER-EXT evaluator.

L1 (language): dev and locked test BPB per source and pooled, FP32 policy (FP32 storage and math, FP64 guard
reductions), batch 8, T 512 -- the same reading for native BCIR, MIXER-EXT and PyTorch weights; --l1-amx adds
the AMX policy (BF16 GEMMs) to show what BF16 inference alone costs.
R0 (recall): every eval set up to T 1024, under both the bake-off's AMX policy (BF16 GEMMs, what R0 reports) and
the FP32 policy, so the BF16 effect on recall is visible separately from training.

  python3 rescore.py --acc $BCIR_VS_PT_WORK/runs/acc --out $BCIR_VS_PT_WORK/results/rescore.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics as st
import sys
from array import array
from pathlib import Path

BCIR = os.environ.get("BCIR_ROOT", str(Path(__file__).resolve().parents[3]))
WORK = os.environ.get("BCIR_VS_PT_WORK", "/tmp/bcir_vs_pytorch")  # data/, lib/, runs/, results/
sys.path.insert(0, BCIR)
sys.path.insert(0, BCIR + "/tools/models/bakeoff_r1")
sys.path.insert(0, BCIR + "/tools/models/bakeoff_r0")
import r0_run as R0  # noqa: E402
import r1_run as R  # noqa: E402
from bcir.hosted.models.mixer_ext import (
    BakeoffStream,
    NativeMixerExt,
    PrecisionPolicy,
    read_recall_set,
)  # noqa: E402

LIB = os.environ.get("BCIR_EXT_LIB", WORK + "/lib/base/bcir_mixer_ext.so")
LN2 = math.log(2.0)
FP32 = PrecisionPolicy()
AMX = PrecisionPolicy(**{**PrecisionPolicy.amx().__dict__, "fp64_guard_mode": "off"})

# (stack label, regex over the file name) -> arm, seed
L1_PATTERNS = [
    # 2026-12-27 (NATIVE-HYBRID): native B0 under MIXER-EXT's optimizer (OPT-GROUPS), and the
    # hybrid arms trained fully native (MIXER-EXT's optimizer by default; _nativeopt without it)
    ("BCIR native, MIXER-EXT optimizer", re.compile(r"NATIVE_(B0)_s(\d+)_lr[^_]*_mixeropt")),
    ("BCIR native, native optimizer", re.compile(r"NATIVE_(MWMG)_s(\d+)_lr[^_]*_nativeopt")),
    ("BCIR native, MIXER-EXT optimizer", re.compile(r"NATIVE_(MWMG)_s(\d+)_lr[^_]*\.weights$")),
    ("BCIR native GEM/StreamPack", re.compile(r"NATIVE_(B0)_s(\d+)_lr")),
    ("BCIR MIXER-EXT", re.compile(r"^(B0|MWMG)_s(\d+)_lr")),
    ("PyTorch bf16", re.compile(r"PTbf16_(B0|MWMG)_s(\d+)_lr")),
    ("PyTorch fp32", re.compile(r"PTfp32_(B0|MWMG)_s(\d+)_lr")),
]
R0_PATTERNS = [
    ("BCIR MIXER-EXT", re.compile(r"^(MWMG|B0)_s(\d+)\.weights$")),
    ("PyTorch bf16", re.compile(r"PTbf16_R0_(MWMG|B0)_s(\d+)\.weights$")),
]


class Shard:
    def __init__(self, path: Path, tb: array) -> None:
        s = BakeoffStream(path, None, time=R.T)
        n = s.windows - s.windows % 8
        self.batches = n // 8
        self.tokens, self.targets = s.buffers(0, n, 1)
        self.n_bytes = sum(tb[t] for t in self.targets)


def ff_of(lib: str, arm: str, rung) -> int:
    return R.FF_B0 if (arm == "B0" and rung is R) else rung.matched_ff(lib, arm)[0]


def score_l1(path: Path, arm: str, seed: int, shards: dict, policy=FP32) -> dict:
    spec = R.make_spec(arm, ff_of(LIB, arm, R), batch=8, time_=R.T, seed=seed, threads=4)
    out = {}
    with NativeMixerExt(LIB, spec, policy) as m:
        m.load_weights_bytes(path.read_bytes())
        for split in ("dev", "test"):
            parts = {}
            for src, sh in shards[split].items():
                r = m.evaluate(sh.tokens, sh.targets, n_batches=sh.batches)
                parts[src] = {
                    "bpb": r["ce"] * r["tokens"] / LN2 / sh.n_bytes,
                    "nll": r["ce"] * r["tokens"],
                    "bytes": sh.n_bytes,
                }
            tot = (
                sum(p["nll"] for p in parts.values())
                / LN2
                / sum(p["bytes"] for p in parts.values())
            )
            out[split] = {
                "pooled": round(tot, 5),
                **{k: round(v["bpb"], 5) for k, v in parts.items()},
            }
    return out


def score_r0(path: Path, arm: str, seed: int, sets: list, max_t: int) -> dict:
    ff = R0.matched_ff(LIB, arm)[0]
    spec = R0.make_spec(arm, ff, batch=8, time_=max_t, seed=seed, threads=4)
    res = {}
    for pname, pol in (("amx", AMX), ("fp32", FP32)):
        with NativeMixerExt(LIB, spec, pol) as m:
            m.load_weights_bytes(path.read_bytes())
            for name, rs in sets:
                r = m.evaluate(
                    rs["tokens"], rs["targets"], n_batches=rs["n"] // 8, active_time=rs["seq_len"]
                )
                res.setdefault(name, {})[pname] = round(r["accuracy"], 5)
    return res


def summary(rows: list, key) -> dict:
    groups: dict = {}
    for r in rows:
        groups.setdefault((r["stack"], r["arm"]), []).append(r)
    out = {}
    for (stack, arm), rs in sorted(groups.items()):
        vals = [key(r) for r in rs]
        out[f"{stack} | {arm}"] = {
            "n": len(vals),
            "seeds": [r["seed"] for r in rs],
            "values": vals,
            "mean": round(st.mean(vals), 5),
            "sd": round(st.stdev(vals), 5) if len(vals) > 1 else None,
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--acc", default=WORK + "/runs/acc")
    ap.add_argument("--data", default=WORK + "/data/r1")
    ap.add_argument("--recall", default="/mnt/project-files/modular-ai/bakeoff-data/recall/eval")
    ap.add_argument("--max-t", type=int, default=1024)
    ap.add_argument("--out", default=WORK + "/results/rescore.json")
    ap.add_argument("--skip-r0", action="store_true")
    ap.add_argument(
        "--l1-amx", action="store_true", help="also score L1 under the AMX policy (BF16 GEMMs)"
    )
    a = ap.parse_args()
    acc, data = Path(a.acc), Path(a.data)
    tb = array("H")
    tb.frombytes((data / "token_bytes.u16").read_bytes())
    srcs = sorted(p.stem[4:] for p in (data / "shards").glob("dev_*.bin"))
    shards = {
        sp: {s: Shard(data / f"shards/{sp}_{s}.bin", tb) for s in srcs} for sp in ("dev", "test")
    }
    cache_path = Path(a.out).with_suffix(".cache.json")
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}

    def cached(p: Path, kind: str, fn):
        key = f"{kind}|{p}|{p.stat().st_mtime_ns}"
        if key not in cache:
            cache[key] = fn()
            cache_path.write_text(json.dumps(cache) + "\n", encoding="utf-8", newline="\n")
        return cache[key]

    l1 = []
    for p in sorted(list(acc.glob("*.weights")) + list((acc / "ext").glob("*.weights"))):
        for stack, rx in L1_PATTERNS:
            mt = rx.search(p.name)
            if mt and (stack != "BCIR MIXER-EXT" or p.parent.name == "ext"):
                arm, seed = mt.group(1), int(mt.group(2))
                r = {
                    "stack": stack,
                    "arm": arm,
                    "seed": seed,
                    "file": str(p),
                    **cached(
                        p, "l1", lambda p=p, arm=arm, seed=seed: score_l1(p, arm, seed, shards)
                    ),
                }
                if a.l1_amx:
                    r["amx_policy"] = cached(
                        p,
                        "l1amx",
                        lambda p=p, arm=arm, seed=seed: score_l1(p, arm, seed, shards, AMX),
                    )
                print(
                    f"L1 {stack:28s} {arm:5s} s{seed} dev {r['dev']['pooled']:.5f} test {r['test']['pooled']:.5f}",
                    flush=True,
                )
                l1.append(r)
                break
    rec = {
        "scorer": "MIXER-EXT FP32 policy, batch 8, T 512",
        "l1": l1,
        "l1_test_summary": summary(l1, lambda r: r["test"]["pooled"]),
        "l1_dev_summary": summary(l1, lambda r: r["dev"]["pooled"]),
    }
    if not a.skip_r0:
        sets = []
        for p in sorted(Path(a.recall).glob("*.rcl")):
            rs = read_recall_set(p)
            if rs["seq_len"] <= a.max_t:
                sets.append((p.stem, rs))
        r0 = []
        for d in (acc / "r0ext", acc / "r0pt"):
            for p in sorted(d.glob("*.weights")):
                for stack, rx in R0_PATTERNS:
                    mt = rx.search(p.name)
                    if mt:
                        arm, seed = mt.group(1), int(mt.group(2))
                        r = {
                            "stack": stack,
                            "arm": arm,
                            "seed": seed,
                            "file": str(p),
                            "eval": cached(
                                p,
                                "r0",
                                lambda p=p, arm=arm, seed=seed: score_r0(
                                    p, arm, seed, sets, a.max_t
                                ),
                            ),
                        }
                        e = r["eval"]
                        print(
                            f"R0 {stack:16s} {arm} s{seed} kv1_T256 {e['kv1_T256']} mqar16_T256 {e['mqar16_T256']}",
                            flush=True,
                        )
                        r0.append(r)
                        break
        rec["r0"] = r0
        rec["r0_summary"] = {
            name: {
                pol: summary(r0, lambda r, n=name, q=pol: r["eval"][n][q])
                for pol in ("amx", "fp32")
            }
            for name, _ in sets
        }
    Path(a.out).write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("wrote", a.out)


if __name__ == "__main__":
    main()

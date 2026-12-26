#!/usr/bin/env python3
"""R1-lite language-model run for the BCIR architecture bake-off on the MIXER-EXT AMX engine.

One run = one arm x one seed x one peak learning rate: about 4.4M non-embedding parameters (d 256,
6 layers, 4 heads / 2 KV heads, ff 704 for B0, vocabulary 8,192 untied), batch 8 x 512, 20M tokens
of the no-Wikipedia stream (`train_nowiki.bin`, read in `order_s<seed>.u32`, no window seen twice).
Scored on raw-byte bits per byte (BPB): total next-token NLL / ln 2 / the byte length of the scored
target tokens (end-of-text counts in the NLL with 0 bytes), on the frozen dev set (BCIR docs and
GPT Data, scored per source and pooled) and, at the end, on the locked test set.

    python3 r1_run.py --arm B0 --seed 101 --lr 1e-3 --data R1_DATA --lib bcir_mixer_ext.so --out runs/

Arms:
  B0    GQA x 6
  A2    GQA x 2, ff widened so non-embedding parameters match B0's within 2% (R0b's A2 at R1 size)
  B1    GQA x 6 with the G1 head-wise output gate and QK-norm, gate biases started at 3 (sigmoid 0.95;
        R0b showed B1's recall gap came from the gate starting at 0.5)
  B1uc  B1 + fixed UC-8b input rows (BCIR #853's feature table, ported to this tokenizer)
  B1sh  B1 + the same rows shuffled among tokens of similar frequency (#853's control)
  B1rnd B1 + random-sign rows on the same tokens at the same scale (fixed-row check)
  B1nwe B1 with no weight decay on the input embedding (fixed-row check)
  MH11  MPK, GQA alternating; WG11  wedge, GQA alternating; MGWG  MPK, GQA, wedge, GQA (size ladder)

Size ladder: --rung L2 / L3 runs the 13.3M / 23.6M shapes, a run longer than one pass reads later passes
in fresh seeded orders, and --ckpt-dir makes it resumable (a resumed run repeats the uninterrupted one
bit for bit).

Writes ARM_sSEED_lrLR.json: the train-loss curve, a dev-slice BPB curve against training time (for
equal-time comparisons), final dev and test BPB per source, tok/s, 4K decode state, B=1 forward speed.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import resource
import struct
import sys
import time
import os
import random
from array import array
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, os.environ.get("BCIR_ROOT") or str(HERE.parents[2]))

from bcir.hosted.models.mixer_ext import (  # noqa: E402
    BakeoffStream,
    MixerExtSpec,
    NativeMixerExt,
    OptimizerConfig,
    PrecisionPolicy,
)

D, L, H, KV, VOCAB, T, BATCH = 256, 6, 4, 2, 8192, 512, 8
FF_B0 = 704
# Size ladder (2026-12-25): language rungs. L1 is R1-lite's own shape; arms tile their pattern over the
# rung's layers, so every arm keeps its R1-lite layout at L1. Runs longer than one pass over the
# curated stream read later passes in fresh seeded window orders (see EpochOrder).
RUNGS: dict[str, dict] = {
    "L1": dict(d=256, layers=6, heads=4, kv=2, ff=704),
    "L2": dict(d=384, layers=8, heads=6, kv=3, ff=1056),
    "L3": dict(d=512, layers=8, heads=8, kv=4, ff=1408),
}
LN2 = math.log(2.0)

B1 = dict(pattern=("gqa",), gate_mode="g1_headwise", qk_norm=True, gate_bias=3.0)
ARMS: dict[str, dict] = {
    "B0": dict(pattern=("gqa",)),
    "A2": dict(pattern=("gqa",), layers=lambda n: max(2, n // 3)),
    "B1": B1,
    "B1uc": {**B1, "rows": "uc8b_rows.f32"},
    "B1sh": {**B1, "rows": "uc8b_shuffled_rows.f32"},
    # Fixed-row checks (2026-12-24): random signs on the same tokens at the same scale, and plain B1
    # with no weight decay on the input embedding (the fixed rows are the one input part that never decays).
    "B1rnd": {**B1, "rows": "uc8b_random_rows.f32"},
    "B1nwe": {**B1, "embed_wd": False},
    # Size ladder (2026-12-24): MPK slots and the October wedge head beside GQA, each first in its
    # pair, ff matched to B0's non-embedding count.
    "MH11": dict(pattern=("mpk", "gqa")),
    "WG11": dict(pattern=("wedge", "gqa")),
    # Three-way mix (2026-12-25, after stage 1): half the layers GQA as in MH11 and WG11, the other
    # half split between MPK slots (binding) and the wedge head (language), MPK first.
    "MGWG": dict(pattern=("mpk", "gqa", "wedge", "gqa")),
    # A6 (2026-12-25): our reading of a Gemini arm, A6_MPK32_WideGQA: MPK with 32 slots alternating
    # with one-key-value-group GQA. K1mh11h8: K1's pick at R1, MPK beside GQA with 8 heads, 2 groups.
    "A6": dict(pattern=("mpk", "gqa"), kv=1, mpk_states=32),
    # A6WT (2026-12-26): the other platform's A6W_Triad as its report lays it out, [MPK32, wedge, wide GQA]
    # twice at 6 layers and [MPK32, wedge, MPK32, wide GQA] at 4; the GQA layers with heads of 64 and one
    # key-value group (what its 2.06 MiB cache implies). Our wedge is our own global head, not its offsets.
    "A6WT": dict(
        pattern=("mpk", "wedge", "gqa"),
        pattern_4l=("mpk", "wedge", "mpk", "gqa"),
        kv=1,
        mpk_states=32,
    ),
    # Poisson-kernel attention (2026-12-26), the other platform's A6W_Poisson_Kernel built from its report's
    # formula (its code is unpublished): A6WP is the Triad with its attention swapped for zero-exp Poisson
    # attention, A6P is A6 with the same swap (a clean test of the kernel), and B0P is B0 with every layer
    # swapped.
    "A6WP": dict(
        pattern=("mpk", "wedge", "poisson"),
        pattern_4l=("mpk", "wedge", "mpk", "poisson"),
        kv=1,
        mpk_states=32,
    ),
    "A6P": dict(pattern=("mpk", "poisson"), kv=1, mpk_states=32),
    # second-lookup follow-ups (2026-12-26): one attention layer in six, from the 0.8M study
    "MWMG": dict(pattern=("mpk", "wedge", "mpk", "gqa")),
    "B0P": dict(pattern=("poisson",)),
    "K1mh11h8": dict(pattern=("mpk", "gqa"), heads=8, kv=2),
}


def arm_mixers(arm: str) -> tuple[str, ...]:
    a = ARMS[arm]
    n = a["layers"](L) if "layers" in a else L
    return tuple(a["pattern"][i % len(a["pattern"])] for i in range(n))


def make_spec(
    arm: str, ff: int, *, batch: int, time_: int, seed: int, threads: int
) -> MixerExtSpec:
    a = ARMS[arm]
    mixers = arm_mixers(arm)
    heads = a.get("heads", H)
    kv = a.get("kv", KV)
    return MixerExtSpec(
        vocab=VOCAB,
        width=D,
        heads=heads,
        kvheads=heads if kv == -1 else kv,
        layers=len(mixers),
        ff=ff,
        batch=batch,
        time=time_,
        layer_mixers=mixers,
        layer_use_rope=(True,) * len(mixers),
        gate_mode=a.get("gate_mode", "none"),
        qk_norm=a.get("qk_norm", False),
        mpk_states=a.get("mpk_states", 0),
        wedge_rank=a.get("wedge_rank", 0),
        seed=seed,
        threads=threads,
    )


def non_embed(lib: str, arm: str, ff: int) -> int:
    with NativeMixerExt(lib, make_spec(arm, ff, batch=1, time_=16, seed=1, threads=1)) as m:
        return m.n_params - 2 * VOCAB * D


def matched_ff(lib: str, arm: str) -> tuple[int, int, int]:
    target = non_embed(lib, "B0", FF_B0)
    if arm_mixers(arm) == arm_mixers("B0"):
        return FF_B0, non_embed(lib, arm, FF_B0), target
    lo, hi = 64, 8 * FF_B0
    while hi - lo > 16:  # non-embedding count grows with ff
        mid = (lo + hi) // 32 * 16
        if non_embed(lib, arm, mid) < target:
            lo = mid
        else:
            hi = mid
    best = min((abs(non_embed(lib, arm, ff) - target), ff) for ff in range(lo - 32, hi + 33, 16))[1]
    return best, non_embed(lib, arm, best), target


def lr_at(step: int, steps: int, peak: float) -> float:
    warm = max(1, round(0.02 * steps))
    if step < warm:
        return peak * (step + 1) / warm
    p = (step - warm) / max(1, steps - warm)
    return peak * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * p)))


class Shard:
    """A held-out shard in non-overlapping windows of T, with the byte length of every target."""

    def __init__(self, path: Path, token_bytes: array, max_windows: int | None = None) -> None:
        s = BakeoffStream(path, None, time=T)
        n = s.windows if max_windows is None else min(max_windows, s.windows)
        n -= n % BATCH
        self.batches = n // BATCH
        self.tokens, self.targets = s.buffers(0, n, 1)
        self.n_tokens = len(self.targets)
        self.n_bytes = sum(token_bytes[t] for t in self.targets)

    def score(self, m: NativeMixerExt) -> dict:
        r = m.evaluate(self.tokens, self.targets, n_batches=self.batches)
        nll = r["ce"] * r["tokens"]
        return {
            "nll": nll,
            "tokens": r["tokens"],
            "bytes": self.n_bytes,
            "bpb": nll / LN2 / self.n_bytes,
            "nonfinite": r["nonfinite"],
        }


class EpochOrder:
    """A run's window order over several passes of one training stream.

    Pass 0 is the seed's frozen order file, so an L1-length run reads exactly what R1-lite read.
    Pass e >= 1 is the same windows shuffled by ``random.Random(seed * 1000 + e)``. Each pass is cut to
    whole batches, so a pass never splits a step and no window repeats inside a pass.
    """

    def __init__(self, stream: BakeoffStream, seed: int, batch: int, passes: int) -> None:
        self.stream, self.batch = stream, batch
        per = stream.max_steps(batch) * batch
        base = list(stream.order[:per])
        order = array("I", base)
        for e in range(1, passes):
            nxt = list(stream.order)
            random.Random(seed * 1000 + e).shuffle(nxt)
            order.extend(nxt[:per])
        self.order = order
        self.steps_per_pass = per // batch

    def max_steps(self, batch: int) -> int:
        return len(self.order) // batch

    def buffers(self, first_step: int, steps: int, batch: int) -> tuple[array, array]:
        if (first_step + steps) * batch > len(self.order):
            raise ValueError("the run reads past the end of the window order")
        t, tok = self.stream.time, self.stream.tokens
        toks, tgts = array("I"), array("I")
        for w in self.order[first_step * batch : (first_step + steps) * batch]:
            off = w * t
            toks.extend(array("I", tok[off : off + t]))
            tgts.extend(array("I", tok[off + 1 : off + t + 1]))
        return toks, tgts


def pooled(parts: dict[str, dict]) -> dict:
    nll = sum(p["nll"] for p in parts.values())
    by = sum(p["bytes"] for p in parts.values())
    out = {k: round(v["bpb"], 5) for k, v in parts.items()}
    out["pooled"] = round(nll / LN2 / by, 5)
    out["mean_of_sources"] = round(sum(v["bpb"] for v in parts.values()) / len(parts), 5)
    return out


def remove_checkpoint(ck: Path) -> None:
    """Delete a finished run's checkpoint (its metadata and every payload generation)."""
    for f in ck.parent.glob(f"{ck.name}.*"):
        f.unlink(missing_ok=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=sorted(ARMS))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--data", required=True, help="R1 no-Wikipedia data folder")
    ap.add_argument(
        "--rows", default=None, help="folder with uc8b_rows.f32 / uc8b_shuffled_rows.f32"
    )
    ap.add_argument("--lib", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokens", type=int, default=20_000_000)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--evals", type=int, default=20, help="dev-slice evaluations over the run")
    ap.add_argument("--slice-windows", type=int, default=32, help="per source, for the curve")
    ap.add_argument("--max-steps", type=int, default=0, help="cut the run short (smoke test)")
    ap.add_argument("--rung", default="L1", choices=sorted(RUNGS))
    ap.add_argument(
        "--ckpt-dir",
        default=None,
        help="save a resumable checkpoint here every --ckpt-every-s seconds; resume from it if present",
    )
    ap.add_argument("--ckpt-every-s", type=float, default=1200.0)
    args = ap.parse_args()
    global D, L, H, KV, FF_B0
    rg = RUNGS[args.rung]
    D, L, H, KV, FF_B0 = rg["d"], rg["layers"], rg["heads"], rg["kv"], rg["ff"]

    data = Path(args.data)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    tb = array("H")
    tb.frombytes((data / "token_bytes.u16").read_bytes())
    a = ARMS[args.arm]
    ff, ne, target = matched_ff(args.lib, args.arm)
    policy = PrecisionPolicy(**{**PrecisionPolicy.amx().__dict__, "fp64_guard_mode": "off"})

    stream = BakeoffStream(data / "train_nowiki.bin", data / f"order_s{args.seed}.u32", time=T)
    steps = args.tokens // (BATCH * T)
    passes = 1
    if steps > stream.max_steps(BATCH):
        passes = -(-steps // stream.max_steps(BATCH))
        stream = EpochOrder(stream, args.seed, BATCH, passes)
    assert steps <= stream.max_steps(BATCH), "the run would read a window twice in one pass"
    if args.max_steps:
        steps = min(steps, args.max_steps)
    srcs = ("bcir_docs", "gpt_data")
    dev_slice = {s: Shard(data / f"shards/dev_{s}.bin", tb, args.slice_windows) for s in srcs}
    opt = OptimizerConfig(lr=args.lr, weight_decay=args.wd, grad_clip=1.0)
    spec = make_spec(args.arm, ff, batch=BATCH, time_=T, seed=args.seed, threads=args.threads)
    rows = None
    if "rows" in a:
        rows = (Path(args.rows) / a["rows"]).read_bytes()

    rec: dict = {
        "arm": args.arm,
        "seed": args.seed,
        "lr": args.lr,
        "wd": args.wd,
        "ff": ff,
        "rung": args.rung,
        "layers": list(arm_mixers(args.arm)),
        "non_embed_params": ne,
        "non_embed_delta_vs_b0_pct": round(100.0 * (ne - target) / target, 2),
        "batch": BATCH,
        "time": T,
        "steps": steps,
        "tokens": steps * BATCH * T,
        "passes": passes,
        "fp64_guard": "off",
        "policy": "amx",
        "host": platform.node(),
        "gate_bias_init": a.get("gate_bias"),
        "input_rows": a.get("rows"),
        "embed_weight_decay": a.get("embed_wd", True),
    }
    eval_at = sorted({max(1, round(steps * (i + 1) / args.evals)) for i in range(args.evals)})
    curve, dev_curve = [], []
    nonfinite = 0
    train_ms = 0.0
    t0 = time.perf_counter()
    with NativeMixerExt(args.lib, spec, policy) as m:
        rec["params"] = m.n_params
        ms = m.mem_stats()
        rec["kv_bytes_per_token"] = ms["infer_kv_bytes_per_tok"]
        rec["state_4k_mib"] = round(
            (ms["infer_kv_bytes_per_tok"] * 4096 + ms["infer_rec_state_bytes"]) / 2**20, 3
        )
        if a.get("gate_bias") is not None:
            raw = bytearray(m.weights_bytes())
            hit = 0
            for t in m.tensor_layout():
                if t["name"].endswith(".bg"):
                    n = max(1, t["rows"]) * max(1, t["cols"])
                    struct.pack_into(f"<{n}f", raw, t["offset"] * 4, *([a["gate_bias"]] * n))
                    hit += 1
            assert hit, "arm has no G1 gate"
            m.load_weights_bytes(bytes(raw))
        if rows is not None:
            m.set_input_features(rows)
        if a.get("embed_wd") is False:
            idx = [i for i, t in enumerate(m.tensor_layout()) if t["name"] == "embed"]
            assert len(idx) == 1, "expected one embed tensor"
            m.set_tensor_weight_decay(idx[0], False)
        dev_curve.append(
            {
                "step": 0,
                "train_s": 0.0,
                "tokens": 0,
                **pooled({s: dev_slice[s].score(m) for s in srcs}),
            }
        )
        s0 = 0
        chunk = 49
        tag = f"{args.arm}_s{args.seed}_lr{args.lr:g}"
        ck = Path(args.ckpt_dir) / tag if args.ckpt_dir else None
        if ck is not None and Path(args.ckpt_dir).resolve() == out_dir.resolve():
            raise SystemExit(
                "--ckpt-dir must differ from --out (a finished run deletes its checkpoint files)"
            )
        run_key = {
            "arm": args.arm,
            "seed": args.seed,
            "lr": args.lr,
            "rung": args.rung,
            "steps": steps,
            "wd": args.wd,
        }
        wall0 = 0.0
        if ck is not None and (ck.parent / f"{ck.name}.json").exists():
            meta = m.load_checkpoint(ck)
            ex = meta["extra"]
            if ex.get("run") != run_key:
                raise SystemExit(f"{ck}: checkpoint is for another run: {ex.get('run')}")
            s0, curve, dev_curve = ex["s0"], ex["curve"], ex["dev_curve"]
            nonfinite, train_ms, eval_at, wall0 = (
                ex["nonfinite"],
                ex["train_ms"],
                ex["eval_at"],
                ex["wall_s"],
            )
            rec["resumed_at_steps"] = ex.get("resumed_at_steps", []) + [s0]
            print(f"{tag}: resumed at step {s0}/{steps}", flush=True)
        last_ck = time.perf_counter()
        while s0 < steps:
            nxt = min(eval_at[0] if eval_at else steps, s0 + chunk, steps)
            n = nxt - s0
            tk, tg = stream.buffers(s0, n, BATCH)
            ev = m.train_steps(
                tk, tg, steps=n, opt=opt, lrs=[lr_at(s0 + i, steps, args.lr) for i in range(n)]
            )
            for e in ev:
                nonfinite += e["nonfinite_events"]
                train_ms += e["step_ms"]
            curve.append({"step": nxt, "loss": round(sum(e["loss"] for e in ev) / n, 5)})
            s0 = nxt
            if not math.isfinite(curve[-1]["loss"]):
                break
            if eval_at and s0 >= eval_at[0]:
                eval_at.pop(0)
                dev_curve.append(
                    {
                        "step": s0,
                        "train_s": round(train_ms / 1000, 2),
                        "tokens": s0 * BATCH * T,
                        **pooled({s: dev_slice[s].score(m) for s in srcs}),
                    }
                )
                print(
                    f"{args.arm} s{args.seed} lr{args.lr:g} step {s0}/{steps} loss {curve[-1]['loss']} "
                    f"dev-slice {dev_curve[-1]['pooled']} t {train_ms / 1000:.0f}s",
                    flush=True,
                )
            if ck is not None and s0 < steps and time.perf_counter() - last_ck >= args.ckpt_every_s:
                m.save_checkpoint(
                    ck,
                    step=s0,
                    extra={
                        "run": run_key,
                        "s0": s0,
                        "curve": curve,
                        "dev_curve": dev_curve,
                        "nonfinite": nonfinite,
                        "train_ms": train_ms,
                        "eval_at": eval_at,
                        "wall_s": wall0 + time.perf_counter() - t0,
                        "resumed_at_steps": rec.get("resumed_at_steps", []),
                    },
                )
                last_ck = time.perf_counter()
        rec["train_wall_s"] = round(wall0 + time.perf_counter() - t0, 1)
        rec["train_s"] = round(train_ms / 1000, 2)
        rec["train_tok_s"] = round(s0 * BATCH * T / (train_ms / 1000.0), 1)
        rec["nonfinite_events"] = nonfinite
        rec["final_loss_last200"] = round(sum(c["loss"] for c in curve[-4:]) / len(curve[-4:]), 5)
        rec["curve"] = curve
        rec["dev_curve"] = dev_curve
        weights = m.weights_bytes()
        te = time.perf_counter()
        rec["dev"] = pooled({s: Shard(data / f"shards/dev_{s}.bin", tb).score(m) for s in srcs})
        rec["test"] = pooled({s: Shard(data / f"shards/test_{s}.bin", tb).score(m) for s in srcs})
        rec["eval_wall_s"] = round(time.perf_counter() - te, 1)

    # B=1 forward at T 512 on the first dev window (prefill speed; this engine has no cached decode).
    with NativeMixerExt(
        args.lib,
        make_spec(args.arm, ff, batch=1, time_=T, seed=args.seed, threads=args.threads),
        policy,
    ) as m1:
        m1.load_weights_bytes(weights)
        if rows is not None:
            m1.set_input_features(rows)
        sh = dev_slice["gpt_data"]
        tk, tg = sh.tokens[:T], sh.targets[:T]
        m1.evaluate(tk, tg, n_batches=1)
        reps, tt = 5, time.perf_counter()
        for _ in range(reps):
            m1.evaluate(tk, tg, n_batches=1)
        dt = (time.perf_counter() - tt) / reps
        rec["b1_forward_T512_ms"] = round(dt * 1000, 2)
        rec["b1_forward_tok_s"] = round(T / dt, 1)
    rec["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    (out_dir / f"{tag}.weights").write_bytes(weights)
    (out_dir / f"{tag}.json").write_text(
        json.dumps(rec, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    if ck is not None:
        remove_checkpoint(ck)
    print(
        f"{tag} ff{ff} ne{ne} loss {rec['final_loss_last200']} dev {rec['dev']['pooled']} "
        f"tok/s {rec['train_tok_s']} 4K {rec['state_4k_mib']} MiB wall {rec['train_wall_s']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()

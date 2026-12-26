#!/usr/bin/env python3
"""R0 synthetic-recall run for the BCIR architecture bake-off on the MIXER-EXT AMX engine (PR #844).

One run = one arm x one seed: about 0.74M non-embedding parameters (d 128, 4 layers, 4 heads / 2 KV
heads), trained on the frozen 5M-token stream recall/r0_train/r0_train_T256_s<seed>.rcl (context 256,
loss on scored positions only), then scored with the weights fixed on every recall/eval set up to
T = 1024. Writes one JSON object per run.

    python3 r0_run.py --arm B0 --seed 101 --data BAKEOFF_DATA --lib bcir_mixer_ext.so --out runs/
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import resource
import struct
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, os.environ.get("BCIR_ROOT") or str(HERE.parents[2]))

from bcir.hosted.models.mixer_ext import (  # noqa: E402
    MixerExtSpec,
    NativeMixerExt,
    OptimizerConfig,
    PrecisionPolicy,
    read_recall_set,
)

D, L, H, KV, VOCAB, T, BATCH = 128, 4, 4, 2, 512, 256, 16
FF_B0 = 352
# Size ladder (2026-12-24): recall rungs. R0 is the bake-off's own shape; larger rungs train on a
# longer stream made by recall_gen (`recall_gen train 256 TOKENS SEED OUT`). Arms with a "pattern"
# tile it over the rung's layers, so B0, A2, MH11 and WG11 keep R0's layouts at R0.
RUNGS: dict[str, dict] = {
    "R0": dict(d=128, layers=4, heads=4, kv=2, ff=352, train="r0_train"),
    "R1": dict(d=256, layers=6, heads=4, kv=2, ff=704, train="r1_train"),
    "R2": dict(d=384, layers=8, heads=6, kv=3, ff=1056, train="r2_train"),
    "R3": dict(d=512, layers=8, heads=8, kv=4, ff=1408, train="r3_train"),
}
RUNG = "R0"

# Layer layouts follow the Haswell study engine (bcir_xeon_bakeoff_engine.c): in the hybrids the
# fourth layer of every four is the attention layer.
ARMS: dict[str, dict] = {
    "B0": dict(pattern=("gqa",)),
    "B1": dict(mixers=("gqa",) * 4, gate_mode="g1_headwise", qk_norm=True),
    "R1": dict(mixers=("gdn2",) * 4),
    "R2": dict(mixers=("kda",) * 4),
    "H1": dict(
        mixers=("gdn2", "gdn2", "gdn2", "mla"),
        rope=(False,) * 4,  # NoPE MLA
        canon_mode="canon_a",
        mhc_streams=2,
    ),
    "H2": dict(mixers=("gdn2", "gdn2", "gdn2", "gqa"), gate_mode="g1_headwise"),
    "H3": dict(mixers=("gdn2", "gdn2", "gdn2", "swa")),
    # Diagnostic, not a bake-off arm: R1 with Canon-A (a causal k=4 conv on each mixer's input), the
    # token shift that delta-rule layers usually get from a short convolution.
    "R1c": dict(mixers=("gdn2",) * 4, canon_mode="canon_a"),
    # R0b (2026-12-23): attention-density sweep. H2 above is the 3:1 point. Attention layers are
    # spread evenly, each after its delta-rule layers, as in the 3:1 layout.
    # 2:1 at 6 layers; at 6 layers a step of 16 in ff moves 37k parameters, so ff steps by 8 here.
    "H2r21": dict(mixers=("gdn2", "gdn2", "gqa") * 2, gate_mode="g1_headwise", ff_step=8),
    "H2r11": dict(mixers=("gdn2", "gqa") * 2, gate_mode="g1_headwise"),  # 1:1, 4 layers
    "H1r11": dict(
        mixers=("gdn2", "mla") * 2,
        rope=(False,) * 4,  # NoPE MLA
        canon_mode="canon_a",
        mhc_streams=2,
    ),
    # The same three ratios with the G1 gate off (the R0b B1 check points at the gate).
    "H2n": dict(mixers=("gdn2", "gdn2", "gdn2", "gqa")),  # 3:1
    "H2nr21": dict(mixers=("gdn2", "gdn2", "gqa") * 2, ff_step=8),  # 2:1, 6 layers
    "H2nr11": dict(mixers=("gdn2", "gqa") * 2),  # 1:1
    # Control for the 1:1 hybrid: its two GQA layers alone, with ff widened to match B0's parameters.
    "A2": dict(pattern=("gqa",), layers=lambda n: max(2, n // 3)),
    # R0b B1 diagnostic: B1 with one of its two additions removed.
    "B1q": dict(mixers=("gqa",) * 4, qk_norm=True),  # B1 with the output gate off
    "B1g": dict(mixers=("gqa",) * 4, gate_mode="g1_headwise"),  # B1 with QK-norm off
    # MPK pilot (2026-12-24): the Markov / path-integral / Kalman slot mixer (BCIR_MIXER_MPK), alone
    # and beside the plain GQA layers that recall in R0b (A2). 16 latent states per head unless named.
    "M4": dict(mixers=("mpk",) * 4),
    "MH11": dict(pattern=("mpk", "gqa")),  # 1:1, the H2nr11 layout with MPK in GDN-2's place
    "MH11a": dict(mixers=("gqa", "mpk") * 2),  # 1:1, attention first
    "M4s32": dict(mixers=("mpk",) * 4, mpk_states=32),
    # Size ladder (2026-12-24): the October global Grassmann/Pluecker wedge head (BCIR_MIXER_WEDGE),
    # rank 22 (231 coordinates) unless named, beside GQA, wedge first as MPK needed; plus the order
    # check and the all-wedge model the October studies trained.
    "WG11": dict(pattern=("wedge", "gqa")),
    "WG11a": dict(pattern=("gqa", "wedge")),
    "W4": dict(pattern=("wedge",)),
    # Key-value track K1 (2026-12-24): cache shapes, every arm at B0's non-embedding count.
    # Groups and head size (GQA everywhere):
    "K1mqa": dict(pattern=("gqa",), kv=1),
    "K1mha": dict(pattern=("gqa",), kv=-1),  # kv=-1: as many groups as heads
    "K1h8g2": dict(pattern=("gqa",), heads=8, kv=2),
    "K1h8g1": dict(pattern=("gqa",), heads=8, kv=1),
    "K1h2g1": dict(pattern=("gqa",), heads=2, kv=1),
    # MLA alone against GQA at equal cache bytes; latent sizes are fractions of the width.
    "K1mla50": dict(pattern=("mla",), mla_dc=0.5),
    "K1mla25": dict(pattern=("mla",), mla_dc=0.25),
    # How much of the key carries position: none, or decoupled RoPE dims as a fraction of head size.
    "K1mlaNoPE": dict(pattern=("mla",), mla_dc=0.5, rope=False),
    "K1mlaR8": dict(pattern=("mla",), mla_dc=0.5, mla_dr=0.125),
    "K1mlaR25": dict(pattern=("mla",), mla_dc=0.5, mla_dr=0.25),
    # MPK placement and the attention beside it.
    "K1m31": dict(pattern=("mpk", "mpk", "mpk", "gqa")),
    "K1mggm": dict(pattern=("mpk", "gqa", "gqa", "mpk")),
    "K1mh11g4": dict(pattern=("mpk", "gqa"), kv=-1),
    "K1mh11h8": dict(pattern=("mpk", "gqa"), heads=8, kv=2),
    # Three-way mix (2026-12-25, after stage 1): half the layers GQA as in MH11 and WG11, the other
    # half split between MPK slots (binding) and the wedge head (multi-key structure), MPK first.
    "MGWG": dict(pattern=("mpk", "gqa", "wedge", "gqa")),
    # A6 (2026-12-25): our reading of a Gemini arm, A6_MPK32_WideGQA. MPK with 32 slots alternating
    # with GQA that keeps one key-value group, the MLP widened to B0's count. Its quoted 4K cache, 25.8%
    # of attention's, fits half the layers holding a one-group cache; the exact Gemini shape is unknown.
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
    "B0P": dict(pattern=("poisson",)),
    # Second-lookup track (2026-12-25): copying a value back needs one step that tags the previous token
    # and one that looks it up. Which cheap layer can take the first step from a second attention layer?
    # One GQA layer, last, after cheap layers:
    "M31": dict(pattern=("mpk", "mpk", "mpk", "gqa")),  # = K1m31, MPK slots only
    "MWMG": dict(pattern=("mpk", "wedge", "mpk", "gqa")),  # MPK and wedge (the "Triad" idea)
    "W31": dict(pattern=("wedge", "wedge", "wedge", "gqa")),  # wedge only
    # The same with Canon-A, a causal 4-tap convolution on every mixer's input (a learned token shift
    # that can hand the attention layer the previous token directly):
    "M31c": dict(pattern=("mpk", "mpk", "mpk", "gqa"), canon_mode="canon_a"),
    "MWMGc": dict(pattern=("mpk", "wedge", "mpk", "gqa"), canon_mode="canon_a"),
    "W31c": dict(pattern=("wedge", "wedge", "wedge", "gqa"), canon_mode="canon_a"),
    # Two attention layers, the first one windowed (32 tokens), so only one holds a full cache:
    "MSMG": dict(pattern=("mpk", "swa", "mpk", "gqa")),
}


def arm_mixers(arm: str) -> tuple[str, ...]:
    a = ARMS[arm]
    if "pattern" not in a:
        if RUNG != "R0":
            raise SystemExit(
                f"arm {arm} has a fixed R0 layout; rung {RUNG} takes pattern arms only"
            )
        return a["mixers"]
    if "pattern_4l" in a and L == 4:
        return a["pattern_4l"]
    n = a["layers"](L) if "layers" in a else L
    pat = a["pattern"]
    return tuple(pat[i % len(pat)] for i in range(n))


def make_spec(
    arm: str, ff: int, *, batch: int, time_: int, seed: int, threads: int
) -> MixerExtSpec:
    a = ARMS[arm]
    mixers = arm_mixers(arm)
    heads = a.get("heads", H)
    kv = a.get("kv", KV)
    kv = heads if kv == -1 else kv
    dh = D // heads
    mla_dc = int(a["mla_dc"] * D) if "mla_dc" in a else 0
    mla_dr = max(2, int(a["mla_dr"] * dh)) if "mla_dr" in a else 0
    rope = a.get("rope", True)
    rope = (rope,) * len(mixers) if isinstance(rope, bool) else rope
    return MixerExtSpec(
        vocab=VOCAB,
        width=D,
        heads=heads,
        kvheads=kv,
        mla_dc=mla_dc,
        mla_dr=mla_dr,
        layers=len(mixers),
        ff=ff,
        batch=batch,
        time=time_,
        layer_mixers=mixers,
        layer_use_rope=rope,
        gate_mode=a.get("gate_mode", "none"),
        qk_norm=a.get("qk_norm", False),
        canon_mode=a.get("canon_mode", "off"),
        mhc_streams=a.get("mhc_streams", 1),
        swa_window=32,
        mpk_states=a.get("mpk_states", 0),
        wedge_rank=a.get("wedge_rank", 0),
        seed=seed,
        threads=threads,
    )


def non_embed(lib: str, arm: str, ff: int) -> int:
    with NativeMixerExt(lib, make_spec(arm, ff, batch=1, time_=16, seed=1, threads=1)) as m:
        return m.n_params - 2 * VOCAB * D


def matched_ff(lib: str, arm: str) -> tuple[int, int, int]:
    """ff (multiple of 16, or the arm's ff_step) whose non-embedding count is closest to B0's at ff 352."""
    target = non_embed(lib, "B0", FF_B0)
    step = ARMS[arm].get("ff_step", 16)
    hi = 1025 if RUNG == "R0" else 6 * FF_B0 + 1
    if RUNG != "R0" and arm_mixers(arm) == arm_mixers("B0"):
        return FF_B0, non_embed(lib, arm, FF_B0), target
    best = min((abs(non_embed(lib, arm, ff) - target), ff) for ff in range(64, hi, step))[1]
    return best, non_embed(lib, arm, best), target


def lr_at(step: int, steps: int, peak: float) -> float:
    warm = max(1, round(0.02 * steps))
    if step < warm:
        return peak * (step + 1) / warm
    p = (step - warm) / max(1, steps - warm)
    return peak * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * p)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=sorted(ARMS))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--data", required=True, help="bake-off data folder (holds recall/)")
    ap.add_argument("--lib", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--rung", default="R0", choices=sorted(RUNGS))
    ap.add_argument("--lr", type=float, default=5e-3)
    ap.add_argument("--wd", type=float, default=0.02)
    ap.add_argument("--guard", default="off", choices=["off", "conditional"])
    ap.add_argument(
        "--policy", default="amx", choices=["amx", "ref"], help="ref = ABI 6 default policy"
    )
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-steps", type=int, default=0, help="cut the run short (smoke test)")
    ap.add_argument(
        "--ckpt-dir",
        default=None,
        help="save a resumable checkpoint here every --ckpt-every-s seconds; resume from it if present",
    )
    ap.add_argument("--ckpt-every-s", type=float, default=1200.0)
    ap.add_argument("--eval-max-t", type=int, default=1024)
    ap.add_argument(
        "--gate-bias-init",
        type=float,
        default=None,
        help="diagnostic: start every G1 gate bias here instead of 0 (sigmoid 0.5)",
    )
    ap.add_argument(
        "--mpk-chain",
        default="learned",
        choices=["learned", "uniform"],
        help="ablation: 'uniform' fixes every MPK transition kernel at 1/S (logits 0, lr x 1e-9), "
        "so the prior over states ignores the previous token",
    )
    args = ap.parse_args()
    global RUNG, D, L, H, KV, FF_B0
    rg = RUNGS[args.rung]
    RUNG, D, L, H, KV, FF_B0 = args.rung, rg["d"], rg["layers"], rg["heads"], rg["kv"], rg["ff"]

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = Path(args.data)
    ff, ne, target = matched_ff(args.lib, args.arm)
    base = PrecisionPolicy.amx() if args.policy == "amx" else PrecisionPolicy()
    policy = PrecisionPolicy(**{**base.__dict__, "fp64_guard_mode": args.guard})

    train = read_recall_set(data / f"recall/{rg['train']}/{rg['train']}_T256_s{args.seed}.rcl")
    assert train["seq_len"] == T and train["vocab"] == VOCAB
    BATCH = args.batch
    stride = BATCH * T
    steps = train["n"] // BATCH
    if args.max_steps:
        steps = min(steps, args.max_steps)
    opt = OptimizerConfig(lr=args.lr, weight_decay=args.wd, grad_clip=1.0)

    spec = make_spec(args.arm, ff, batch=BATCH, time_=T, seed=args.seed, threads=args.threads)
    rec: dict = {
        "arm": args.arm,
        "rung": args.rung,
        "layers": list(arm_mixers(args.arm)),
        "seed": args.seed,
        "ff": ff,
        "non_embed_params": ne,
        "non_embed_delta_vs_b0_pct": round(100.0 * (ne - target) / target, 2),
        "lr": args.lr,
        "wd": args.wd,
        "batch": BATCH,
        "time": T,
        "steps": steps,
        "fp64_guard": args.guard,
        "policy": args.policy,
        "host": platform.node(),
    }
    curve = []
    t0 = time.perf_counter()
    cpu0 = time.process_time()
    nonfinite = promotions = 0
    step_ms = 0.0
    with NativeMixerExt(args.lib, spec, policy) as m:
        rec["params"] = m.n_params
        if args.gate_bias_init is not None:
            raw = bytearray(m.weights_bytes())
            hit = 0
            for t in m.tensor_layout():
                if t["name"].endswith(".bg"):
                    n = max(1, t["rows"]) * max(1, t["cols"])
                    struct.pack_into(f"<{n}f", raw, t["offset"] * 4, *([args.gate_bias_init] * n))
                    hit += 1
            assert hit, "arm has no G1 gate"
            m.load_weights_bytes(bytes(raw))
            rec["gate_bias_init"] = args.gate_bias_init
        if args.mpk_chain == "uniform":
            raw = bytearray(m.weights_bytes())
            hit = 0
            for idx, t in enumerate(m.tensor_layout()):
                if t["name"].endswith(".mpk_trans"):
                    n = max(1, t["rows"]) * max(1, t["cols"])
                    struct.pack_into(f"<{n}f", raw, t["offset"] * 4, *([0.0] * n))
                    m.set_tensor_lr_mult(idx, 1e-9)  # the engine takes lr_mult > 0 only
                    hit += 1
            assert hit, "arm has no MPK layer"
            m.load_weights_bytes(bytes(raw))
            rec["mpk_chain"] = "uniform"
        chunk = 50
        ck = Path(args.ckpt_dir) / f"{args.arm}_s{args.seed}" if args.ckpt_dir else None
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
            "batch": BATCH,
        }
        start, wall0, cpu_prev = 0, 0.0, 0.0
        if ck is not None and (ck.parent / f"{ck.name}.json").exists():
            ex = m.load_checkpoint(ck)["extra"]
            if ex.get("run") != run_key:
                raise SystemExit(f"{ck}: checkpoint is for another run: {ex.get('run')}")
            start, curve = ex["s0"], ex["curve"]
            nonfinite, promotions, step_ms = ex["nonfinite"], ex["promotions"], ex["step_ms"]
            wall0, cpu_prev = ex["wall_s"], ex["cpu_s"]
            rec["resumed_at_steps"] = ex.get("resumed_at_steps", []) + [start]
            print(f"{args.arm} s{args.seed}: resumed at step {start}/{steps}", flush=True)
        last_ck = time.perf_counter()
        for s0 in range(start, steps, chunk):
            if ck is not None and s0 > start and time.perf_counter() - last_ck >= args.ckpt_every_s:
                m.save_checkpoint(
                    ck,
                    step=s0,
                    extra={
                        "run": run_key,
                        "s0": s0,
                        "curve": curve,
                        "nonfinite": nonfinite,
                        "promotions": promotions,
                        "step_ms": step_ms,
                        "wall_s": wall0 + time.perf_counter() - t0,
                        "cpu_s": cpu_prev + time.process_time() - cpu0,
                        "resumed_at_steps": rec.get("resumed_at_steps", []),
                    },
                )
                last_ck = time.perf_counter()
            n = min(chunk, steps - s0)
            tk = train["tokens"][s0 * stride : (s0 + n) * stride]
            tg = train["targets"][s0 * stride : (s0 + n) * stride]
            ev = m.train_steps(
                tk, tg, steps=n, opt=opt, lrs=[lr_at(s0 + i, steps, args.lr) for i in range(n)]
            )
            for e in ev:
                nonfinite += e["nonfinite_events"]
                promotions += e["fp64_promotions"]
                step_ms += e["step_ms"]
            curve.append({"step": s0 + n, "loss": sum(e["loss"] for e in ev) / n})
            if not math.isfinite(curve[-1]["loss"]):
                break
        rec["train_wall_s"] = round(wall0 + time.perf_counter() - t0, 1)
        rec["train_cpu_s"] = round(cpu_prev + time.process_time() - cpu0, 1)
        rec["train_tok_s"] = round(steps * stride / (step_ms / 1000.0), 1)
        rec["nonfinite_events"] = nonfinite
        rec["fp64_promotions"] = promotions
        rec["final_loss_last200"] = round(sum(c["loss"] for c in curve[-4:]) / len(curve[-4:]), 5)
        rec["curve"] = curve
        weights = m.weights_bytes()
        layout = m.tensor_layout()

    # Score with the weights fixed. One eval engine at batch 8 and time eval-max-t takes every set
    # whose length fits; each set runs at its own length.
    results = {}
    eb = 8
    espec = make_spec(
        args.arm, ff, batch=eb, time_=args.eval_max_t, seed=args.seed, threads=args.threads
    )
    with NativeMixerExt(args.lib, espec, policy) as me:
        me.load_weights_bytes(weights)
        for p in sorted((data / "recall/eval").glob("*.rcl")):
            rs = read_recall_set(p)
            if rs["seq_len"] > args.eval_max_t:
                continue
            nb = rs["n"] // eb
            r = me.evaluate(rs["tokens"], rs["targets"], n_batches=nb, active_time=rs["seq_len"])
            results[p.stem] = {
                "acc": round(r["accuracy"], 5),
                "ce": round(r["ce"], 5),
                "tokens": r["tokens"],
                "nonfinite": r["nonfinite"],
            }
    rec["eval"] = results
    rec["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    # Trained weights and their tensor layout, for diagnostics (the R0b B1 check reads gate and norm gains).
    (out_dir / f"{args.arm}_s{args.seed}.weights").write_bytes(weights)
    (out_dir / f"{args.arm}_s{args.seed}.layout.json").write_text(
        json.dumps(list(layout), indent=0) + "\n", encoding="utf-8", newline="\n"
    )
    path = out_dir / f"{args.arm}_s{args.seed}.json"
    path.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8", newline="\n")
    if ck is not None:
        for f in ck.parent.glob(f"{ck.name}.*"):
            f.unlink(missing_ok=True)
    kv1 = results.get("kv1_T256", {}).get("acc")
    m16 = results.get("mqar16_T256", {}).get("acc")
    print(
        f"{args.arm} s{args.seed} ff{ff} ne{ne} loss {rec['final_loss_last200']} "
        f"tok/s {rec['train_tok_s']} kv1 {kv1} mqar16 {m16} wall {rec['train_wall_s']}s"
    )


if __name__ == "__main__":
    main()

"""A MIXER-EXT research arm (MPK slots, the wedge head, GQA) trained the fully native BCIR way
(NATIVE-HYBRID): the step is a BCIR program -- the hybrid layers' MPK, WEDGE and GATE records beside
the dense layers' -- planned by K_BCIR, hydrated by GEM into a StreamPack, placed by lifetime (PX-4),
verified and lowered by the C (PX-2b) and run by bcir_decoder_run_program, with MIXER-EXT's initial
weights, data order, LR schedule and scoring (r1_run.py), and MIXER-EXT's optimizer settings
(OPT-GROUPS) unless --opt native.

    python bcir_native_hybrid.py train  --arm MWMG --seed 101 --lr 2e-3 --out runs/
    python bcir_native_hybrid.py parity --arm MWMG --B 2 --T 64      # loss and gradients vs MIXER-EXT
    python bcir_native_hybrid.py follow --arm MWMG --steps 30        # step-by-step losses vs MIXER-EXT

Dispatch is the defaults (AMX, every pool thread): on B0 the measured dispatch chose them for every
operation on this host class (BCIR_VS_PYTORCH_CEILING_2026-12-26), and the measurement harness
times the fixed step, which a hybrid state does not run.
"""

from __future__ import annotations

import argparse
import ctypes as ct
import json
import math
import os
import platform
import resource
import sys
import time
from array import array
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
BCIR = os.environ.get("BCIR_ROOT", str(Path(__file__).resolve().parents[3]))
WORK = os.environ.get("BCIR_VS_PT_WORK", "/tmp/bcir_vs_pytorch")  # data/, lib/, runs/, results/
sys.path.insert(0, BCIR)
sys.path.insert(0, BCIR + "/tools/models/bakeoff_r1")
import r1_run as R  # noqa: E402
from bcir.frontends.models.decode import DecoderSpec  # noqa: E402
from bcir.hosted.models.mixer_ext import (  # noqa: E402
    BakeoffStream,
    NativeMixerExt,
    OptimizerConfig,
    PrecisionPolicy,
)
from bcir.hosted.models.native import Hybrid, NativeAdamW, NativeDecoder, mixer_ext_names  # noqa: E402
from bcir.hosted.models.native_pack import pack_artifacts, place_by_lifetime, training_pack  # noqa: E402
from bcir.kbcir.cost import TargetProfile  # noqa: E402

LIBDIR = Path(os.environ.get("BCIR_NATIVE_LIBDIR", WORK + "/lib/native"))
EXT_LIB = os.environ.get("BCIR_EXT_LIB", WORK + "/lib/base/bcir_mixer_ext.so")
LN2 = math.log(2.0)


def arm_shapes(arm: str):
    """(DecoderSpec, Hybrid, ff) of a MIXER-EXT arm at R1-lite's L1 shape, ff matched to B0's
    non-embedding parameter count as r1_run matches it."""
    ff = R.matched_ff(EXT_LIB, arm)[0]
    probe = R.make_spec(arm, ff, batch=1, time_=16, seed=1, threads=1)
    mixers = tuple(probe.layer_mixers)
    if set(mixers) - {"gqa", "mpk", "wedge"}:
        raise SystemExit(f"{arm}: native BCIR builds gqa, mpk and wedge layers, not {mixers}")
    spec = DecoderSpec(
        vocab_size=R.VOCAB, d_model=R.D, n_heads=probe.heads, n_layers=len(mixers), d_ff=ff,
        rope_base=10000.0, activation="silu_gate", n_kv_heads=probe.kvheads,
        tied_embeddings=False, rms_norm_eps=1e-5,
    )  # fmt: skip
    hybrid = Hybrid(
        mixers,
        states=probe.mpk_states or 16,
        rank=probe.wedge_rank or 22,
        chunk=probe.delta_chunk,
    )
    return spec, hybrid, ff


def ext_layout(arm, ff, seed):
    spec = R.make_spec(arm, ff, batch=1, time_=16, seed=seed, threads=4)
    with NativeMixerExt(EXT_LIB, spec) as m:
        return m.weights_bytes(), {t["name"]: t for t in m.tensor_layout()}


def name_map(spec, hybrid):
    """native HF-style name -> its MIXER-EXT tensor names in order, every tensor of the layout"""
    return mixer_ext_names(spec, hybrid)


def gather(flat, lay, names):
    out = array("f")
    for e in names:
        t = lay[e]
        out.extend(flat[t["offset"] : t["offset"] + t["rows"] * t["cols"]])
    return out


def ext_init(arm, ff, spec, hybrid, seed):
    """MIXER-EXT's init (mup_v1, seed) in the native layout's names, and MIXER-EXT's flat bytes."""
    raw, lay = ext_layout(arm, ff, seed)
    f = array("f")
    f.frombytes(raw)
    return {native: gather(f, lay, ext) for native, ext in name_map(spec, hybrid).items()}, raw


def to_ext_flat(state, template, arm, ff, spec, hybrid):
    _raw, lay = ext_layout(arm, ff, 1)
    f = array("f")
    f.frombytes(template)
    for native, ext in name_map(spec, hybrid).items():
        src, at = state[native], 0
        for e in ext:
            t = lay[e]
            n = t["rows"] * t["cols"]
            f[t["offset"] : t["offset"] + n] = array("f", src[at : at + n])
            at += n
    return f.tobytes()


def lib_path():
    LIBDIR.mkdir(parents=True, exist_ok=True)
    pack = LIBDIR / "bcir_decoder_pack.so"
    if not pack.exists():
        NativeDecoder.build(LIBDIR, pack=True)
    return pack


def make_trainer(lib, spec, hybrid, batch, time_, threads, contract, transient, workspace=None):
    return NativeDecoder(
        lib, spec, batch_size=batch, context_length=time_, seed=1, max_memory_bytes=8 << 30,
        threads=threads, contract=contract, huge_pages=True, recompute=0,
        workspace_bytes=workspace, transient=transient, hybrid=hybrid,
    )  # fmt: skip


def build(lib, spec, hybrid, batch, time_, threads, contract, log):
    """The program for this host: decisions off a probe trainer, the training pack, placement by
    lifetime, K_BCIR's plan on the AVX-512 profile, GEM's StreamPack, the C's lowering."""
    probe = make_trainer(lib, spec, hybrid, batch, time_, threads, contract, (16, 16))
    decisions = probe.program_decisions(steps=1)
    ws = probe.workspace_bytes
    probe.close()
    t0 = time.perf_counter()
    tp = training_pack(spec, batch, time_, **decisions, hybrid=hybrid)
    placed = place_by_lifetime(tp)
    pack, plan, _pk, _pl = pack_artifacts(tp, placements=placed.placements,
                                          target=TargetProfile.x86_avx512())  # fmt: skip
    log.update(
        pack_bytes=len(pack), plan_bytes=len(plan),
        pack_claims=sum(len(p.claims) for p in tp.module.phases),
        pack_phases=len(tp.module.phases), pack_resources=len(tp.module.resources),
        placed_transient_floats=placed.floats, workspace_bytes=ws,
        plan_s=round(time.perf_counter() - t0, 1),
    )  # fmt: skip
    tr = make_trainer(lib, spec, hybrid, batch, time_, threads, contract, (placed.floats, 0), ws)
    words = tr.lower_pack(pack, plan)
    return tr, words, tp, pack, plan


class Shard:
    def __init__(self, path, token_bytes, max_windows=None):
        s = BakeoffStream(path, None, time=R.T)
        n = s.windows if max_windows is None else min(max_windows, s.windows)
        n -= n % R.BATCH
        self.batches = n // R.BATCH
        self.tokens, self.targets = s.buffers(0, n, 1)
        self.n_bytes = sum(token_bytes[t] for t in self.targets)


def score(ext, shards, weights_flat):
    out = {}
    ext.load_weights_bytes(weights_flat)
    for name, sh in shards.items():
        r = ext.evaluate(sh.tokens, sh.targets, n_batches=sh.batches)
        nll = r["ce"] * r["tokens"]
        out[name] = {"nll": nll, "tokens": r["tokens"], "bytes": sh.n_bytes,
                     "bpb": nll / LN2 / sh.n_bytes}  # fmt: skip
    return out


def window(data, seed, batch, time_, step=0):
    st = BakeoffStream(Path(data) / "train_nowiki.bin", Path(data) / f"order_s{seed}.u32", time=R.T)
    tk, tg = st.buffers(step, 1, batch)
    toks = array("I", [x for b in range(batch) for x in tk[b * R.T : b * R.T + time_]])
    tgts = array("I", [x for b in range(batch) for x in tg[b * R.T : b * R.T + time_]])
    return toks, tgts


def ext_grads(arm, ff, batch, time_, seed, policy, toks, tgts):
    """MIXER-EXT's loss and gradient (its fp32 gradient buffer) at its init on one batch."""
    spec = R.make_spec(arm, ff, batch=batch, time_=time_, seed=seed, threads=4)
    with NativeMixerExt(EXT_LIB, spec, policy) as m:
        lay = {t["name"]: t for t in m.tensor_layout()}
        lib = m.lib
        lib.bcir_ext_loss_backward.argtypes = [
            ct.c_void_p, ct.POINTER(ct.c_uint32), ct.POINTER(ct.c_uint32), ct.c_uint32, ct.c_int,
            ct.POINTER(ct.c_double), ct.POINTER(ct.c_uint64),
        ]  # fmt: skip
        lib.bcir_ext_grads_fp32_ptr.restype = ct.POINTER(ct.c_float)
        lib.bcir_ext_grads_fp32_ptr.argtypes = [ct.c_void_p]
        n = batch * time_
        tok_c, tgt_c = (ct.c_uint32 * n)(*toks), (ct.c_uint32 * n)(*tgts)
        loss, sup = ct.c_double(), ct.c_uint64()
        rc = lib.bcir_ext_loss_backward(m._handle, tok_c, tgt_c, time_, 0, ct.byref(loss),
                                        ct.byref(sup))  # fmt: skip
        assert rc == 0, rc
        g = array("f")
        g.frombytes(ct.string_at(lib.bcir_ext_grads_fp32_ptr(m._handle), m.n_params * 4))
        return loss.value, g, lay


def cmd_parity(a):
    spec, hybrid, ff = arm_shapes(a.arm)
    lib = lib_path()
    toks, tgts = window(a.data, 101, a.B, a.T)
    out = {"arm": a.arm, "mixers": hybrid.mixers, "B": a.B, "T": a.T, "cases": {}}
    cases = (
        ("fp32", "v1", PrecisionPolicy()),
        (
            "amx",
            "bf16+reduce+attnbf16",
            PrecisionPolicy(**{**PrecisionPolicy.amx().__dict__, "fp64_guard_mode": "off"}),
        ),
    )
    for tag, contract, policy in cases:
        log = {}
        tr, words, *_ = build(lib, spec, hybrid, a.B, a.T, 4, contract, log)
        init, _raw = ext_init(a.arm, ff, spec, hybrid, 101)
        tr.load_state_dict(init)
        ev = tr.run_program(
            words,
            toks,
            tgts,
            steps=1,
            optimizer=NativeAdamW(lr=0.0, weight_decay=0.0, grad_clip=0.0),
        )
        ng = tr.state_dict(gradients=True)
        tr.close()
        eloss, eg, lay = ext_grads(a.arm, ff, a.B, a.T, 101, policy, toks, tgts)
        per, num, den = {}, 0.0, 0.0
        for native, ext in name_map(spec, hybrid).items():
            v, at = ng[native], 0
            for name in ext:
                t = lay[name]
                k = t["rows"] * t["cols"]
                e = eg[t["offset"] : t["offset"] + k]
                d2 = sum((x - y) ** 2 for x, y in zip(v[at : at + k], e))
                e2 = sum(y * y for y in e)
                at += k
                num += d2
                den += e2
                per[name] = math.sqrt(d2 / e2) if e2 else (0.0 if d2 == 0 else math.inf)
        worst = sorted(per.items(), key=lambda kv: -kv[1])[:6]
        out["cases"][tag] = {
            "native_contract": contract, "loss_native": ev[0]["loss"], "loss_mixer_ext": eloss,
            "loss_diff": ev[0]["loss"] - eloss, "grad_rel_l2_global": math.sqrt(num / den),
            "grad_rel_l2_worst": worst, "pack": log,
        }  # fmt: skip
        print(tag, json.dumps(out["cases"][tag]), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")


def cmd_follow(a):
    """Train native and MIXER-EXT side by side from the same init and data for --steps steps."""
    spec, hybrid, ff = arm_shapes(a.arm)
    lib = lib_path()
    log = {}
    tr, words, *_ = build(lib, spec, hybrid, R.BATCH, R.T, a.threads, a.contract, log)
    init, _raw = ext_init(a.arm, ff, spec, hybrid, a.seed)
    tr.load_state_dict(init)
    if a.opt == "mixer-ext":
        tr.set_groups(tr.mixer_ext_groups())
    stream = BakeoffStream(Path(a.data) / "train_nowiki.bin", Path(a.data) / f"order_s{a.seed}.u32",
                           time=R.T)  # fmt: skip
    total = a.tokens // (R.BATCH * R.T)
    opt = NativeAdamW(lr=a.lr, weight_decay=0.1, grad_clip=1.0)
    nat = []
    t0 = time.perf_counter()
    for s in range(a.steps):
        tk, tg = stream.buffers(s, 1, R.BATCH)
        nat.append(tr.run_program(words, tk, tg, steps=1, optimizer=opt,
                                  learning_rates=[R.lr_at(s, total, a.lr)])[0]["loss"])  # fmt: skip
    nat_ms = (time.perf_counter() - t0) * 1000 / a.steps
    tr.close()
    espec = R.make_spec(a.arm, ff, batch=R.BATCH, time_=R.T, seed=a.seed, threads=a.threads)
    pol = PrecisionPolicy(**{**PrecisionPolicy.amx().__dict__, "fp64_guard_mode": "off"})
    with NativeMixerExt(EXT_LIB, espec, pol) as m:
        tk, tg = stream.buffers(0, a.steps, R.BATCH)
        t0 = time.perf_counter()
        ev = m.train_steps(tk, tg, steps=a.steps,
                           opt=OptimizerConfig(lr=a.lr, weight_decay=0.1, grad_clip=1.0),
                           lrs=[R.lr_at(i, total, a.lr) for i in range(a.steps)])  # fmt: skip
        ext_ms = (time.perf_counter() - t0) * 1000 / a.steps
        ext = [e["loss"] for e in ev]
    rows = [{"step": i, "native": x, "mixer_ext": y, "diff": x - y} for i, (x, y) in
            enumerate(zip(nat, ext))]  # fmt: skip
    for r in rows[:: max(1, a.steps // 15)] + rows[-1:]:
        print(f"step {r['step']:4d} native {r['native']:.6f} mixer-ext {r['mixer_ext']:.6f} "
              f"diff {r['diff']:+.2e}")  # fmt: skip
    print(f"ms/step native {nat_ms:.0f} mixer-ext {ext_ms:.0f} (incl. first-step costs)")
    if a.out:
        Path(a.out).write_text(
            json.dumps(
                {
                    "arm": a.arm,
                    "seed": a.seed,
                    "opt": a.opt,
                    "contract": a.contract,
                    "rows": rows,
                    "native_ms": nat_ms,
                    "ext_ms": ext_ms,
                    "pack": log,
                },
                indent=1,
            )
            + "\n",
            encoding="utf-8",
            newline="\n",
        )


def cmd_train(a):
    spec, hybrid, ff = arm_shapes(a.arm)
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tb = array("H")
    tb.frombytes((data / "token_bytes.u16").read_bytes())
    lib = lib_path()
    log = {"stack": "bcir-native-gem-streampack-hybrid", "contract": a.contract, "arm": a.arm,
           "mixers": list(hybrid.mixers), "ff": ff, "mpk_states": hybrid.states,
           "wedge_rank": hybrid.rank, "mpk_chunk": hybrid.chunk, "seed": a.seed, "lr": a.lr,
           "wd": a.wd, "opt": a.opt, "threads": a.threads, "host": platform.node(),
           "cpu": platform.processor()}  # fmt: skip
    tr, words, tp, pack, plan = build(lib, spec, hybrid, R.BATCH, R.T, a.threads, a.contract, log)
    init, flat0 = ext_init(a.arm, ff, spec, hybrid, a.seed)
    tr.load_state_dict(init)
    if a.opt == "mixer-ext":
        groups = tr.mixer_ext_groups()
        tr.set_groups(groups)
        log["groups"] = groups
    log["params"] = sum(n for *_, n in tr.layout)
    tag = f"NATIVE_{a.arm}_s{a.seed}_lr{a.lr:g}" + ("" if a.opt == "mixer-ext" else "_nativeopt")
    (out / f"{tag}.pack").write_bytes(pack)
    (out / f"{tag}.plan").write_bytes(plan)
    stream = BakeoffStream(data / "train_nowiki.bin", data / f"order_s{a.seed}.u32", time=R.T)
    steps = a.tokens // (R.BATCH * R.T)
    if a.max_steps:
        steps = min(steps, a.max_steps)
    srcs = ("bcir_docs", "gpt_data")
    dev_slice = {s: Shard(data / f"shards/dev_{s}.bin", tb, a.slice_windows) for s in srcs}
    espec = R.make_spec(a.arm, ff, batch=R.BATCH, time_=R.T, seed=a.seed, threads=a.threads)
    eval_at = sorted({max(1, round(steps * (i + 1) / a.evals)) for i in range(a.evals)})
    curve, dev_curve, step_ms = [], [], []
    train_s = 0.0
    flat = lambda: to_ext_flat(tr.state_dict(), flat0, a.arm, ff, spec, hybrid)  # noqa: E731
    with NativeMixerExt(EXT_LIB, espec) as ext:
        dev_curve.append({"step": 0, "train_s": 0.0, "tokens": 0,
                          **R.pooled(score(ext, dev_slice, flat()))})  # fmt: skip
        s0, chunk = 0, 49
        t_wall = time.perf_counter()
        opt = NativeAdamW(lr=a.lr, weight_decay=a.wd, grad_clip=1.0)
        while s0 < steps:
            nxt = min(eval_at[0] if eval_at else steps, s0 + chunk, steps)
            losses = []
            for s in range(s0, nxt):
                tk, tg = stream.buffers(s, 1, R.BATCH)
                t = time.perf_counter()
                ev = tr.run_program(words, tk, tg, steps=1, optimizer=opt,
                                    learning_rates=[R.lr_at(s, steps, a.lr)])  # fmt: skip
                dt = time.perf_counter() - t
                step_ms.append(dt * 1000)
                train_s += dt
                losses.append(ev[0]["loss"])
            curve.append({"step": nxt, "loss": round(sum(losses) / len(losses), 5)})
            s0 = nxt
            if not math.isfinite(curve[-1]["loss"]):
                break
            if eval_at and s0 >= eval_at[0]:
                eval_at.pop(0)
                dev_curve.append({"step": s0, "train_s": round(train_s, 2),
                                  "tokens": s0 * R.BATCH * R.T,
                                  **R.pooled(score(ext, dev_slice, flat()))})  # fmt: skip
                print(f"{tag} step {s0}/{steps} loss {curve[-1]['loss']} dev-slice "
                      f"{dev_curve[-1]['pooled']} t {train_s:.0f}s "
                      f"({1000 * train_s / s0:.0f} ms/step)", flush=True)  # fmt: skip
        log["train_wall_s"] = round(time.perf_counter() - t_wall, 1)
        log["train_s"] = round(train_s, 2)
        log["train_tok_s"] = round(s0 * R.BATCH * R.T / train_s, 1)
        sm = sorted(step_ms[5:]) or step_ms
        log["step_ms_median"] = round(sm[len(sm) // 2], 2)
        log["step_ms_p10_p90"] = [round(sm[len(sm) // 10], 2), round(sm[(9 * len(sm)) // 10], 2)]
        log["steps"] = steps
        log["tokens"] = steps * R.BATCH * R.T
        log["final_loss_last200"] = round(sum(c["loss"] for c in curve[-4:]) / len(curve[-4:]), 5)
        log["curve"] = curve
        log["dev_curve"] = dev_curve
        final = flat()
        full = {f"dev_{s}": Shard(data / f"shards/dev_{s}.bin", tb) for s in srcs}
        full |= {f"test_{s}": Shard(data / f"shards/test_{s}.bin", tb) for s in srcs}
        sc = score(ext, full, final)
        log["dev"] = R.pooled({s: sc[f"dev_{s}"] for s in srcs})
        log["test"] = R.pooled({s: sc[f"test_{s}"] for s in srcs})
    log["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    (out / f"{tag}.weights").write_bytes(final)
    (out / f"{tag}.json").write_text(json.dumps(log, indent=1, default=str) + "\n",
                                     encoding="utf-8", newline="\n")  # fmt: skip
    tr.close()
    print(f"{tag} loss {log['final_loss_last200']} dev {log['dev']['pooled']} "
          f"test {log['test']['pooled']} tok/s {log['train_tok_s']}", flush=True)  # fmt: skip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("train", "parity", "follow"))
    ap.add_argument("--arm", default="MWMG")
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--data", default=WORK + "/data/r1")
    ap.add_argument("--out", default=None)
    ap.add_argument("--tokens", type=int, default=5_000_000)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--evals", type=int, default=10)
    ap.add_argument("--slice-windows", type=int, default=32)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--steps", type=int, default=30, help="follow: steps side by side")
    ap.add_argument("--contract", default="bf16+reduce+attnbf16")
    ap.add_argument("--opt", default="mixer-ext", choices=("native", "mixer-ext"))
    ap.add_argument("--B", type=int, default=2)
    ap.add_argument("--T", type=int, default=64)
    a = ap.parse_args()
    {"train": cmd_train, "parity": cmd_parity, "follow": cmd_follow}[a.cmd](a)


if __name__ == "__main__":
    main()

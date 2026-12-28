"""B0 trained the fully native BCIR way: the step is a BCIR program, measured on this host (PX-3/PX-3b),
priced into K_BCIR (PX-3b-2), planned, hydrated by GEM into a StreamPack, placed by lifetime (PX-4),
verified and lowered by the C (PX-2b), and run by bcir_decoder_run_program on AMX (bf16 GEMM and
bf16 attention contracts). The same initial weights, data order, LR schedule and scoring as r1_run.py.

    python bcir_native_b0.py --seed 101 --lr 2e-3 --out runs/          # train
    python bcir_native_b0.py --seed 101 --lr 2e-3 --out runs/ --profile 8   # job-clock profile only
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
from bcir.hosted.models import native_choose as nc  # noqa: E402
from bcir.hosted.models.mixer_ext import BakeoffStream, NativeMixerExt  # noqa: E402
from bcir.hosted.models.native import NativeAdamW, NativeDecoder  # noqa: E402
from bcir.hosted.models.native_pack import pack_artifacts, place_by_lifetime, training_pack  # noqa: E402
from bcir.kbcir.cost import TargetProfile  # noqa: E402

LIBDIR = Path(os.environ.get("BCIR_NATIVE_LIBDIR", WORK + "/lib/native"))
EXT_LIB = os.environ.get("BCIR_EXT_LIB", WORK + "/lib/base/bcir_mixer_ext.so")
CONTRACT = "bf16+reduce+attnbf16"
LN2 = math.log(2.0)
SPEC = DecoderSpec(
    vocab_size=R.VOCAB,
    d_model=R.D,
    n_heads=R.H,
    n_layers=R.L,
    d_ff=R.FF_B0,
    rope_base=10000.0,
    activation="silu_gate",
    n_kv_heads=R.KV,
    tied_embeddings=False,
    rms_norm_eps=1e-5,
)
MAP = {
    "input_layernorm.weight": "norm1",
    "self_attn.q_proj.weight": "wq",
    "self_attn.k_proj.weight": "wk",
    "self_attn.v_proj.weight": "wv",
    "self_attn.o_proj.weight": "wo",
    "post_attention_layernorm.weight": "norm2",
    "mlp.gate_proj.weight": "wgate",
    "mlp.up_proj.weight": "wup",
    "mlp.down_proj.weight": "wdown",
}


def libs():
    LIBDIR.mkdir(parents=True, exist_ok=True)
    pack = LIBDIR / "bcir_decoder_pack.so"
    timed = LIBDIR / "bcir_decoder_pack_time.so"
    if not pack.exists():
        NativeDecoder.build(LIBDIR, pack=True)
    if not timed.exists():
        NativeDecoder.build(LIBDIR, pack=True, probe="time")
    return pack, timed


def ext_init_b0(seed: int) -> tuple[dict, bytes]:
    """MIXER-EXT's B0 init (mup_v1, seed) in HF names (and BCIR's flat layout, for the PyTorch twin)."""
    spec = R.make_spec("B0", R.FF_B0, batch=1, time_=16, seed=seed, threads=4)
    with NativeMixerExt(EXT_LIB, spec) as m:
        raw = m.weights_bytes()
        lay = {t["name"]: t for t in m.tensor_layout()}
    f = array("f")
    f.frombytes(raw)

    def get(name):
        t = lay[name]
        return f[t["offset"] : t["offset"] + t["rows"] * t["cols"]]

    out = {
        "model.embed_tokens.weight": get("embed"),
        "model.norm.weight": get("final_norm"),
        "lm_head.weight": get("lm_head"),
    }
    for l in range(R.L):
        for hf, ext in MAP.items():
            out[f"model.layers.{l}.{hf}"] = get(f"L{l}.{ext}")
    return out, raw


def to_ext_flat(state: dict, template: bytes) -> bytes:
    """A native state dict back into MIXER-EXT's flat B0 layout (to score or hand to PyTorch)."""
    spec = R.make_spec("B0", R.FF_B0, batch=1, time_=16, seed=1, threads=4)
    with NativeMixerExt(EXT_LIB, spec) as m:
        lay = {t["name"]: t for t in m.tensor_layout()}
    f = array("f")
    f.frombytes(template)
    put = {
        "embed": "model.embed_tokens.weight",
        "final_norm": "model.norm.weight",
        "lm_head": "lm_head.weight",
    }
    for l in range(R.L):
        for hf, ext in MAP.items():
            put[f"L{l}.{ext}"] = f"model.layers.{l}.{hf}"
    for ext, hf in put.items():
        t = lay[ext]
        f[t["offset"] : t["offset"] + t["rows"] * t["cols"]] = array("f", state[hf])
    return f.tobytes()


def make_trainer(lib, seed, threads, transient=None, workspace=None):
    return NativeDecoder(
        lib,
        SPEC,
        batch_size=R.BATCH,
        context_length=R.T,
        seed=seed,
        max_memory_bytes=6 << 30,
        threads=threads,
        contract=CONTRACT,
        huge_pages=True,
        recompute=0,
        workspace_bytes=workspace,
        transient=transient,
    )


def plan_program(timed_lib, seed, threads, rounds, log):
    """PX-3/3b measurement on this host -> K_BCIR target with measured prices -> the chosen program's pack."""
    probe = make_trainer(timed_lib, seed, threads)
    ws = probe.plan_memory.workspace_need
    probe.close()
    tr = make_trainer(timed_lib, seed, threads, workspace=ws)
    import pickle

    cache = Path(os.environ.get("BCIR_CHOICE_CACHE", WORK + "/runs/choice_table.pkl"))
    if cache.exists():
        table = pickle.loads(cache.read_bytes())
        log["measure_s"] = 0.0
        log["choice_table_from"] = str(cache)
    else:
        t0 = time.perf_counter()
        table = nc.measure(
            tr,
            steps=1,
            rounds=rounds,
            kinds=tuple(nc.CHOICE_KINDS) + tuple(nc.DISPATCH_CHOICE_KINDS),
        )
        log["measure_s"] = round(time.perf_counter() - t0, 1)
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(pickle.dumps(table))
    shape = table.shape
    decisions = tr.program_decisions(steps=1)
    sites = nc.choose(table, SPEC, shape)
    picks = nc.choose_dispatch(table, SPEC, shape)
    prices, left = nc.measured_prices(table, SPEC, shape, **decisions)
    log["choice_table"] = (
        json.loads(table.to_json()) if hasattr(table, "to_json") else repr(table)[:4000]
    )
    log["sites"] = sites
    log["dispatch_picks"] = picks
    log["dispatch_left_out"] = list(left)
    log["workspace_bytes"] = ws
    tr.close()
    target = (
        TargetProfile.x86_avx512().with_measured(prices) if prices else TargetProfile.x86_avx512()
    )
    return decisions, sites, target, ws


def build_pack(decisions, sites, target, lib, seed, threads, ws, log):
    t0 = time.perf_counter()
    tp = training_pack(SPEC, R.BATCH, R.T, **decisions, sites=sites or None)
    placed = place_by_lifetime(tp)
    pack, plan, pk, pl = pack_artifacts(tp, placements=placed.placements, target=target)
    log["pack_bytes"] = len(pack)
    log["plan_bytes"] = len(plan)
    log["pack_claims"] = sum(len(p.claims) for p in tp.module.phases)
    log["pack_phases"] = len(tp.module.phases)
    log["pack_resources"] = len(tp.module.resources)
    log["placed_transient_floats"] = placed.floats
    log["plan_s"] = round(time.perf_counter() - t0, 1)
    tr = make_trainer(lib, seed, threads, transient=(placed.floats, 0), workspace=ws)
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


def score(ext, shard_bytes_list, weights_flat):
    """Score native weights with BCIR's MIXER-EXT evaluator under its FP32 policy (one scorer for every
    stack's weights, so every BPB below is read the same way)."""
    out = {}
    ext.load_weights_bytes(weights_flat)
    for name, sh in shard_bytes_list.items():
        r = ext.evaluate(sh.tokens, sh.targets, n_batches=sh.batches)
        nll = r["ce"] * r["tokens"]
        out[name] = {
            "nll": nll,
            "tokens": r["tokens"],
            "bytes": sh.n_bytes,
            "bpb": nll / LN2 / sh.n_bytes,
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--data", default=WORK + "/data/r1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokens", type=int, default=20_000_000)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--evals", type=int, default=20)
    ap.add_argument("--slice-windows", type=int, default=32)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument(
        "--opt",
        default="native",
        choices=("native", "mixer-ext"),
        help="native: one rate, every tensor decayed (as before); mixer-ext: MIXER-EXT's mup_v1 "
        "per-tensor rates and no-decay roles (OPT-GROUPS)",
    )
    ap.add_argument(
        "--profile",
        type=int,
        default=0,
        help="run this many steps on the job clock and write per-job ns",
    )
    a = ap.parse_args()
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tb = array("H")
    tb.frombytes((data / "token_bytes.u16").read_bytes())
    lib, timed = libs()
    log = {
        "stack": "bcir-native-gem-streampack",
        "contract": CONTRACT,
        "arm": "B0",
        "seed": a.seed,
        "lr": a.lr,
        "wd": a.wd,
        "opt": a.opt,
        "threads": a.threads,
        "host": platform.node(),
        "spec": SPEC.__dict__ if hasattr(SPEC, "__dict__") else str(SPEC),
    }
    decisions, sites, target, ws = plan_program(timed, a.seed, a.threads, a.rounds, log)
    init, flat0 = ext_init_b0(a.seed)
    tag = f"NATIVE_B0_s{a.seed}_lr{a.lr:g}" + ("_mixeropt" if a.opt == "mixer-ext" else "")
    if a.profile:
        tr, words, tp, pack, plan = build_pack(
            decisions, sites, target, timed, a.seed, a.threads, ws, log
        )
        tr.load_state_dict(init)
        stream = BakeoffStream(data / "train_nowiki.bin", data / f"order_s{a.seed}.u32", time=R.T)
        from bcir.hosted.models.native_launch import RECORD_WORDS

        recs = []
        for s in range(a.profile):
            tk, tg = stream.buffers(s, 1, R.BATCH)
            t = time.perf_counter()
            ev, ns = nc.timed_run(
                tr,
                words,
                tk,
                tg,
                steps=1,
                optimizer=NativeAdamW(lr=a.lr, weight_decay=a.wd),
                learning_rates=[a.lr],
            )
            recs.append({"wall_ms": (time.perf_counter() - t) * 1000, "ns": ns})
        from bcir.hosted.models import native_launch as nl

        labels, dlabels = [], []
        prog = nl.step_program(
            SPEC,
            R.BATCH,
            R.T,
            **decisions,
            sites=sites or None,
            labels=labels,
            dispatch_labels=dlabels,
        )
        starts, i = [], 0
        for launch in prog:
            starts.append(i)
            i += len(launch.records)
        jobs = [
            {"first_record": s0, "records": len(l.records), "label": lab, "dispatch_kind": dk}
            for s0, l, lab, dk in zip(starts, prog, labels, dlabels)
        ]
        claims = [(c.op, c.id) for p in tp.module.phases for c in p.claims]
        (out / f"{tag}.jobclock.json").write_text(
            json.dumps(
                {
                    "log": log,
                    "words_per_record": RECORD_WORDS,
                    "records": len(words) // RECORD_WORDS,
                    "claims": claims,
                    "jobs": jobs,
                    "runs": recs,
                },
                default=str,
            ),
            encoding="utf-8",
            newline="\n",
        )
        (out / f"{tag}.pack").write_bytes(pack)
        (out / f"{tag}.plan").write_bytes(plan)
        print("profile written", flush=True)
        return
    tr, words, tp, pack, plan = build_pack(
        decisions, sites, target, lib, a.seed, a.threads, ws, log
    )
    tr.load_state_dict(init)
    if a.opt == "mixer-ext":
        groups = tr.mixer_ext_groups()
        tr.set_groups(groups)
        log["groups"] = groups
    (out / f"{tag}.pack").write_bytes(pack)
    (out / f"{tag}.plan").write_bytes(plan)
    stream = BakeoffStream(data / "train_nowiki.bin", data / f"order_s{a.seed}.u32", time=R.T)
    steps = a.tokens // (R.BATCH * R.T)
    if a.max_steps:
        steps = min(steps, a.max_steps)
    srcs = ("bcir_docs", "gpt_data")
    dev_slice = {s: Shard(data / f"shards/dev_{s}.bin", tb, a.slice_windows) for s in srcs}
    espec = R.make_spec("B0", R.FF_B0, batch=R.BATCH, time_=R.T, seed=a.seed, threads=a.threads)
    eval_at = sorted({max(1, round(steps * (i + 1) / a.evals)) for i in range(a.evals)})
    curve, dev_curve, step_ms = [], [], []
    train_s = 0.0
    with NativeMixerExt(EXT_LIB, espec) as ext:
        dev_curve.append(
            {
                "step": 0,
                "train_s": 0.0,
                "tokens": 0,
                **R.pooled(score(ext, dev_slice, to_ext_flat(tr.state_dict(), flat0))),
            }
        )
        s0, chunk = 0, 49
        t_wall = time.perf_counter()
        opt = NativeAdamW(lr=a.lr, weight_decay=a.wd, grad_clip=1.0)
        while s0 < steps:
            nxt = min(eval_at[0] if eval_at else steps, s0 + chunk, steps)
            losses = []
            for s in range(s0, nxt):
                tk, tg = stream.buffers(s, 1, R.BATCH)
                t = time.perf_counter()
                ev = tr.run_program(
                    words, tk, tg, steps=1, optimizer=opt, learning_rates=[R.lr_at(s, steps, a.lr)]
                )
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
                dev_curve.append(
                    {
                        "step": s0,
                        "train_s": round(train_s, 2),
                        "tokens": s0 * R.BATCH * R.T,
                        **R.pooled(score(ext, dev_slice, to_ext_flat(tr.state_dict(), flat0))),
                    }
                )
                print(
                    f"{tag} step {s0}/{steps} loss {curve[-1]['loss']} dev-slice {dev_curve[-1]['pooled']} "
                    f"t {train_s:.0f}s ({1000 * train_s / s0:.0f} ms/step)",
                    flush=True,
                )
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
        final = to_ext_flat(tr.state_dict(), flat0)
        full = {f"dev_{s}": Shard(data / f"shards/dev_{s}.bin", tb) for s in srcs}
        full |= {f"test_{s}": Shard(data / f"shards/test_{s}.bin", tb) for s in srcs}
        sc = score(ext, full, final)
        log["dev"] = R.pooled({s: sc[f"dev_{s}"] for s in srcs})
        log["test"] = R.pooled({s: sc[f"test_{s}"] for s in srcs})
    log["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    (out / f"{tag}.weights").write_bytes(final)
    (out / f"{tag}.json").write_text(
        json.dumps(log, indent=1, default=str) + "\n", encoding="utf-8", newline="\n"
    )
    tr.close()
    print(
        f"{tag} loss {log['final_loss_last200']} dev {log['dev']['pooled']} test {log['test']['pooled']} "
        f"tok/s {log['train_tok_s']}",
        flush=True,
    )


if __name__ == "__main__":
    main()

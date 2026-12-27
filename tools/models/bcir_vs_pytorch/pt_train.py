"""PyTorch side of the BCIR vs PyTorch comparison: the same model, initial weights, data order, learning
rate schedule, optimizer and scoring as tools/models/bakeoff_r1/r1_run.py (BCIR MIXER-EXT) and
bcir_native_b0.py (BCIR's GEM/StreamPack trainer).

    python pt_train.py --arm MWMG --seed 101 --lr 2e-3 --prec bf16 --out runs/
    python pt_train.py --arm B0 --seed 101 --lr 2e-3 --prec fp32 --wd-all --out runs/   # native-B0 twin

--prec fp32: every op in float32 (the recurrences in --rec, float64 by default, as BCIR keeps them).
--prec bf16: torch.autocast(cpu, bfloat16): linears, matmuls and attention on oneDNN's AMX path.
--compile: torch.compile the model (inductor C++ kernels).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import resource
import sys
import time
from array import array
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
BCIR = os.environ.get("BCIR_ROOT", str(Path(__file__).resolve().parents[3]))
WORK = os.environ.get("BCIR_VS_PT_WORK", "/tmp/bcir_vs_pytorch")  # data/, lib/, runs/, results/
sys.path.insert(0, BCIR)
sys.path.insert(0, BCIR + "/tools/models/bakeoff_r1")
import r1_run as R  # noqa: E402
from bcir.hosted.models.mixer_ext import BakeoffStream, NativeMixerExt  # noqa: E402
from torch_mixer import MixerModel  # noqa: E402

LIB = os.environ.get("BCIR_EXT_LIB", WORK + "/lib/base/bcir_mixer_ext.so")
LN2 = math.log(2.0)


def bcir_init(arm: str, seed: int, init: str | None):
    """BCIR's own initial weights for (arm, seed) and the tensor layout (MIXER-EXT's mup_v1 init)."""
    ff = R.matched_ff(LIB, arm)[0]
    spec = R.make_spec(arm, ff, batch=1, time_=16, seed=seed, threads=4)
    with NativeMixerExt(LIB, spec) as m:
        lay = m.tensor_layout()
        w = torch.frombuffer(bytearray(m.weights_bytes()), dtype=torch.float32).clone()
        n = m.n_params
    if init:
        w = torch.frombuffer(bytearray(Path(init).read_bytes()), dtype=torch.float32).clone()
    return ff, lay, w, n


class TorchShard:
    def __init__(self, path, token_bytes, max_windows=None):
        s = BakeoffStream(path, None, time=R.T)
        n = s.windows if max_windows is None else min(max_windows, s.windows)
        n -= n % R.BATCH
        self.batches = n // R.BATCH
        tk, tg = s.buffers(0, n, 1)
        self.tokens = torch.tensor(tk, dtype=torch.long).view(n, R.T)
        self.targets = torch.tensor(tg, dtype=torch.long).view(n, R.T)
        self.n_bytes = sum(token_bytes[t] for t in tg)

    @torch.no_grad()
    def score(self, model, ctx):
        nll, ntok = 0.0, 0
        for b in range(self.batches):
            x = self.tokens[b * R.BATCH : (b + 1) * R.BATCH]
            y = self.targets[b * R.BATCH : (b + 1) * R.BATCH]
            with ctx():
                lg = model(x)
            nll += float(
                F.cross_entropy(lg.float().reshape(-1, R.VOCAB), y.reshape(-1), reduction="sum")
            )
            ntok += y.numel()
        return {"nll": nll, "tokens": ntok, "bytes": self.n_bytes, "bpb": nll / LN2 / self.n_bytes}


def mixer_ext_groups(model, no_decay: set, wd: float, mup: bool, width: int = R.D) -> list:
    """AdamW parameter groups that match MIXER-EXT's optimizer: weight decay off for its no-decay roles, and its
    mup_v1 learning-rate multiplier (mup_d_base / width = 128 / 256 = 0.5) on every layer matrix (regions 1 and 2,
    the LINEAR_IN / LINEAR_OUT roles); embeddings, LM head, norms and scalars keep 1.0. NativeDecoder has neither."""
    mult = 128.0 / width if mup else 1.0
    region = {t["name"]: t.get("region", 0) for t in model.layout}
    groups: dict = {}
    for n, p in model.params.items():
        name = n.replace("__", ".")
        key = (name not in no_decay, mult if region.get(name, 0) in (1, 2) else 1.0)
        groups.setdefault(key, []).append(p)
    return [
        {"params": ps, "weight_decay": wd if dec else 0.0, "lr_mult": m}
        for (dec, m), ps in sorted(groups.items())
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--prec", choices=("fp32", "bf16"), default="fp32")
    ap.add_argument("--rec", choices=("float64", "float32"), default="float64")
    ap.add_argument("--data", default=WORK + "/data/r1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokens", type=int, default=20_000_000)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument(
        "--wd-all", action="store_true", help="decay every tensor (BCIR native decoder's AdamW)"
    )
    ap.add_argument("--evals", type=int, default=20)
    ap.add_argument("--slice-windows", type=int, default=32)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument(
        "--force",
        action="store_true",
        help="run even if another lane left a .started marker for it",
    )
    ap.add_argument(
        "--no-mup-lr",
        action="store_true",
        help="drop MIXER-EXT's 0.5 learning-rate multiplier on layer matrices (on by default unless --wd-all)",
    )
    ap.add_argument("--compile", action="store_true")
    ap.add_argument(
        "--init", default=None, help="initial weights in BCIR's flat layout (default: BCIR init)"
    )
    ap.add_argument("--tag", default="")
    ap.add_argument(
        "--profile-steps",
        type=int,
        default=0,
        help="torch.profiler over this many steps, then stop",
    )
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    data = Path(a.data)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tb = array("H")
    tb.frombytes((data / "token_bytes.u16").read_bytes())
    ff, lay, w0, n_params = bcir_init(a.arm, a.seed, a.init)
    model = MixerModel(
        lay,
        R.arm_mixers(a.arm),
        vocab=R.VOCAB,
        d=R.D,
        heads=R.H,
        kvheads=R.KV,
        ff=ff,
        T=R.T,
        rec_dtype=torch.float64 if a.rec == "float64" else torch.float32,
    )
    model.from_bcir(w0)
    nd = set() if a.wd_all else model.no_decay()
    mup = not a.wd_all and not a.no_mup_lr
    opt = torch.optim.AdamW(
        mixer_ext_groups(model, nd, a.wd, mup), lr=a.lr, betas=(0.9, 0.95), eps=1e-8, fused=True
    )
    fwd = torch.compile(model) if a.compile else model
    if a.prec == "bf16":

        def ctx():
            return torch.autocast("cpu", dtype=torch.bfloat16)
    else:
        import contextlib

        def ctx():
            return contextlib.nullcontext()

    stream = BakeoffStream(data / "train_nowiki.bin", data / f"order_s{a.seed}.u32", time=R.T)
    steps = a.tokens // (R.BATCH * R.T)
    assert steps <= stream.max_steps(R.BATCH)
    if a.max_steps:
        steps = min(steps, a.max_steps)
    srcs = ("bcir_docs", "gpt_data")
    dev_slice = {s: TorchShard(data / f"shards/dev_{s}.bin", tb, a.slice_windows) for s in srcs}
    tag = f"PT{a.prec}{'c' if a.compile else ''}{'_r32' if a.rec == 'float32' else ''}_{a.arm}_s{a.seed}_lr{a.lr:g}{a.tag}"
    mark = out / f"{tag}.started"
    if mark.exists() and not a.force:  # another lane has this run
        print(f"{tag} already started elsewhere, skipping")
        return
    mark.write_text(str(os.getpid()), encoding="utf-8", newline="\n")
    rec = {
        "stack": "pytorch",
        "torch": torch.__version__,
        "prec": a.prec,
        "rec_dtype": a.rec,
        "compile": a.compile,
        "arm": a.arm,
        "seed": a.seed,
        "lr": a.lr,
        "wd": a.wd,
        "wd_all": a.wd_all,
        "mup_lr": mup,
        "ff": ff,
        "layers": list(R.arm_mixers(a.arm)),
        "params": n_params,
        "batch": R.BATCH,
        "time": R.T,
        "steps": steps,
        "tokens": steps * R.BATCH * R.T,
        "threads": a.threads,
        "host": platform.node(),
        "onednn": torch.backends.mkldnn.is_available(),
        "cpu_capability": torch.backends.cpu.get_cpu_capability(),
    }
    eval_at = sorted({max(1, round(steps * (i + 1) / a.evals)) for i in range(a.evals)})
    model.eval()
    dev_curve = [
        {
            "step": 0,
            "train_s": 0.0,
            "tokens": 0,
            **R.pooled({s: dev_slice[s].score(fwd, ctx) for s in srcs}),
        }
    ]
    curve, step_ms = [], []
    train_s = 0.0
    chunk = 49
    s0 = 0
    prof = None
    if a.profile_steps:
        from torch.profiler import ProfilerActivity, profile

        prof = profile(activities=[ProfilerActivity.CPU], record_shapes=(a.arm == "B0"))
    t_wall = time.perf_counter()
    while s0 < steps:
        nxt = min(eval_at[0] if eval_at else steps, s0 + chunk, steps)
        tk, tg = stream.buffers(s0, nxt - s0, R.BATCH)
        X = torch.tensor(tk, dtype=torch.long).view(nxt - s0, R.BATCH, R.T)
        Y = torch.tensor(tg, dtype=torch.long).view(nxt - s0, R.BATCH, R.T)
        losses = []
        model.train()
        for i in range(nxt - s0):
            if prof is not None and s0 + i == 2:
                prof.__enter__()
            t = time.perf_counter()
            lr = R.lr_at(s0 + i, steps, a.lr)
            for g in opt.param_groups:
                g["lr"] = lr * g["lr_mult"]
            opt.zero_grad(set_to_none=False)
            with ctx():
                lg = fwd(X[i])
            loss = F.cross_entropy(lg.float().reshape(-1, R.VOCAB), Y[i].reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            lv = float(loss)
            dt = time.perf_counter() - t
            step_ms.append(dt * 1000)
            train_s += dt
            losses.append(lv)
            if prof is not None and s0 + i == 2 + a.profile_steps - 1:
                prof.__exit__(None, None, None)
                prof.export_chrome_trace(str(out / f"{tag}.trace.json"))
                tbl = prof.key_averages(group_by_input_shape=(a.arm == "B0")).table(
                    sort_by="self_cpu_time_total", row_limit=80
                )
                (out / f"{tag}.profile.txt").write_text(tbl, encoding="utf-8", newline="\n")
                ka = [
                    {
                        "name": e.key,
                        "shapes": str(e.input_shapes),
                        "count": e.count,
                        "self_cpu_us": e.self_cpu_time_total,
                        "cpu_us": e.cpu_time_total,
                    }
                    for e in prof.key_averages(group_by_input_shape=(a.arm == "B0"))
                ]
                (out / f"{tag}.profile.json").write_text(
                    json.dumps(ka), encoding="utf-8", newline="\n"
                )
                rec["profiled_step_ms"] = step_ms[2 : 2 + a.profile_steps]
                (out / f"{tag}.json").write_text(
                    json.dumps(rec, indent=1), encoding="utf-8", newline="\n"
                )
                print("profile written", flush=True)
                return
        curve.append({"step": nxt, "loss": round(sum(losses) / len(losses), 5)})
        s0 = nxt
        if not math.isfinite(curve[-1]["loss"]):
            break
        if eval_at and s0 >= eval_at[0]:
            eval_at.pop(0)
            model.eval()
            dev_curve.append(
                {
                    "step": s0,
                    "train_s": round(train_s, 2),
                    "tokens": s0 * R.BATCH * R.T,
                    **R.pooled({s: dev_slice[s].score(fwd, ctx) for s in srcs}),
                }
            )
            print(
                f"{tag} step {s0}/{steps} loss {curve[-1]['loss']} dev-slice {dev_curve[-1]['pooled']} "
                f"t {train_s:.0f}s ({1000 * train_s / s0:.0f} ms/step)",
                flush=True,
            )
    rec["train_wall_s"] = round(time.perf_counter() - t_wall, 1)
    rec["train_s"] = round(train_s, 2)
    rec["train_tok_s"] = round(s0 * R.BATCH * R.T / train_s, 1)
    sm = sorted(step_ms[5:]) or step_ms
    rec["step_ms_median"] = round(sm[len(sm) // 2], 2)
    rec["step_ms_p10_p90"] = [round(sm[len(sm) // 10], 2), round(sm[(9 * len(sm)) // 10], 2)]
    rec["final_loss_last200"] = round(sum(c["loss"] for c in curve[-4:]) / len(curve[-4:]), 5)
    rec["curve"] = curve
    rec["dev_curve"] = dev_curve
    model.eval()
    rec["dev"] = R.pooled(
        {s: TorchShard(data / f"shards/dev_{s}.bin", tb).score(fwd, ctx) for s in srcs}
    )
    rec["test"] = R.pooled(
        {s: TorchShard(data / f"shards/test_{s}.bin", tb).score(fwd, ctx) for s in srcs}
    )
    rec["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    (out / f"{tag}.weights").write_bytes(model.to_bcir(n_params).numpy().tobytes())
    (out / f"{tag}.json").write_text(
        json.dumps(rec, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    print(
        f"{tag} loss {rec['final_loss_last200']} dev {rec['dev']['pooled']} test {rec['test']['pooled']} "
        f"tok/s {rec['train_tok_s']}",
        flush=True,
    )


if __name__ == "__main__":
    main()

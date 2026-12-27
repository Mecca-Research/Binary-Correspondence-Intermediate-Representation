"""PyTorch twin of tools/models/bakeoff_r0/r0_run.py (R0 synthetic recall): same arm, BCIR's initial
weights, same frozen recall training stream, LR schedule, optimizer and scoring (per-token accuracy on
the scored positions of every recall/eval set up to T 1024).

    python pt_r0.py --arm MWMG --seed 101 --prec bf16 --out runs/
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
BCIR = os.environ.get("BCIR_ROOT", str(Path(__file__).resolve().parents[3]))
WORK = os.environ.get("BCIR_VS_PT_WORK", "/tmp/bcir_vs_pytorch")  # data/, lib/, runs/, results/
sys.path.insert(0, BCIR)
sys.path.insert(0, BCIR + "/tools/models/bakeoff_r0")
import r0_run as R0  # noqa: E402
from bcir.hosted.models.mixer_ext import EXT_IGNORE, NativeMixerExt, read_recall_set  # noqa: E402
from pt_train import mixer_ext_groups  # noqa: E402
from torch_mixer import MixerModel  # noqa: E402

LIB = os.environ.get("BCIR_EXT_LIB", WORK + "/lib/base/bcir_mixer_ext.so")


def tensors(rs):
    n, t = rs["n"], rs["seq_len"]
    x = torch.tensor(rs["tokens"], dtype=torch.long).view(n, t)
    y = torch.tensor(rs["targets"], dtype=torch.long).view(n, t)
    y[y == EXT_IGNORE] = -100
    return x, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--lr", type=float, default=5e-3)
    ap.add_argument("--wd", type=float, default=0.02)
    ap.add_argument("--prec", choices=("fp32", "bf16"), default="bf16")
    ap.add_argument("--data", default="/mnt/project-files/modular-ai/bakeoff-data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--eval-max-t", type=int, default=1024)
    ap.add_argument(
        "--eval",
        action="store_true",
        help="score in PyTorch too (slow: the MPK loop at T 1024); "
        "by default the weights are scored by rescore.py with BCIR's FP32 evaluator",
    )
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    mark = out / f"PT{a.prec}_R0_{a.arm}_s{a.seed}.started"
    if mark.exists():  # another lane has this run
        print("already started elsewhere, skipping")
        return
    mark.write_text(str(os.getpid()), encoding="utf-8", newline="\n")
    ff, ne, _ = R0.matched_ff(LIB, a.arm)
    spec = R0.make_spec(a.arm, ff, batch=1, time_=16, seed=a.seed, threads=4)
    with NativeMixerExt(LIB, spec) as m:
        lay = m.tensor_layout()
        w0 = torch.frombuffer(bytearray(m.weights_bytes()), dtype=torch.float32).clone()
        n_params = m.n_params
    mix = R0.arm_mixers(a.arm)
    model = MixerModel(
        lay,
        mix,
        vocab=R0.VOCAB,
        d=R0.D,
        heads=R0.H,
        kvheads=R0.KV,
        ff=ff,
        T=a.eval_max_t,
        mpk_states=spec.mpk_states or 16,
        wedge_rank=spec.wedge_rank or 22,
    )
    model.from_bcir(w0)
    opt = torch.optim.AdamW(
        mixer_ext_groups(model, model.no_decay(), a.wd, True, R0.D),
        lr=a.lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=True,
    )

    def ctx():
        return (
            torch.autocast("cpu", dtype=torch.bfloat16)
            if a.prec == "bf16"
            else contextlib.nullcontext()
        )

    tr = read_recall_set(data / f"recall/r0_train/r0_train_T256_s{a.seed}.rcl")
    X, Y = tensors(tr)
    steps = tr["n"] // a.batch
    if a.max_steps:
        steps = min(steps, a.max_steps)
    curve, train_s = [], 0.0
    losses = []
    model.train()
    for s in range(steps):
        t = time.perf_counter()
        lr = R0.lr_at(s, steps, a.lr)
        for g in opt.param_groups:
            g["lr"] = lr * g["lr_mult"]
        opt.zero_grad(set_to_none=False)
        xb, yb = X[s * a.batch : (s + 1) * a.batch], Y[s * a.batch : (s + 1) * a.batch]
        with ctx():
            lg = model(xb)
        loss = F.cross_entropy(lg.float().reshape(-1, R0.VOCAB), yb.reshape(-1), ignore_index=-100)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        train_s += time.perf_counter() - t
        losses.append(float(loss))
        if (s + 1) % 50 == 0 or s + 1 == steps:
            curve.append({"step": s + 1, "loss": round(sum(losses) / len(losses), 5)})
            losses = []
            print(
                f"PT{a.prec} {a.arm} s{a.seed} step {s + 1}/{steps} loss {curve[-1]['loss']} t {train_s:.0f}s",
                flush=True,
            )
    model.eval()
    results = {}
    with torch.no_grad():
        for p in sorted((data / "recall/eval").glob("*.rcl")) if a.eval else []:
            rs = read_recall_set(p)
            if rs["seq_len"] > a.eval_max_t:
                continue
            x, y = tensors(rs)
            correct = tot = 0
            nll = 0.0
            for b in range(0, rs["n"] - rs["n"] % 8, 8):
                with ctx():
                    lg = model(x[b : b + 8]).float()
                yy = y[b : b + 8]
                mask = yy != -100
                pred = lg.argmax(-1)
                correct += int((pred[mask] == yy[mask]).sum())
                tot += int(mask.sum())
                nll += float(
                    F.cross_entropy(
                        lg.reshape(-1, R0.VOCAB), yy.reshape(-1), ignore_index=-100, reduction="sum"
                    )
                )
            results[p.stem] = {
                "acc": round(correct / max(1, tot), 5),
                "ce": round(nll / max(1, tot), 5),
                "tokens": tot,
            }
    rec = {
        "stack": "pytorch",
        "prec": a.prec,
        "arm": a.arm,
        "rung": "R0",
        "seed": a.seed,
        "lr": a.lr,
        "wd": a.wd,
        "ff": ff,
        "non_embed_params": ne,
        "layers": list(mix),
        "steps": steps,
        "train_s": round(train_s, 1),
        "train_tok_s": round(steps * a.batch * 256 / train_s, 1),
        "curve": curve,
        "final_loss_last200": round(sum(c["loss"] for c in curve[-4:]) / len(curve[-4:]), 5),
        "eval": results,
    }
    tag = f"PT{a.prec}_R0_{a.arm}_s{a.seed}"
    (out / f"{tag}.json").write_text(
        json.dumps(rec, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    (out / f"{tag}.weights").write_bytes(model.to_bcir(n_params).numpy().tobytes())
    print(
        tag,
        "kv1",
        results.get("kv1_T256", {}).get("acc"),
        "mqar16",
        results.get("mqar16_T256", {}).get("acc"),
        "ordered",
        results.get("ordered_T256", {}).get("acc"),
        flush=True,
    )


if __name__ == "__main__":
    main()

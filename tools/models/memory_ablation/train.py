"""Train one arm of the 4.8M memory ablation with one seed. Usage:
python train.py --arm plain|memory|struct|both|text --seed 101 --steps 700 --out runs/"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import resource
import time

import numpy as np
import torch
import torch.nn.functional as F

from data import Batcher, Env

R0_DIR = (
    os.environ.get("BAKEOFF_DATA", "/mnt/project-files/modular-ai/bakeoff-data")
    + "/recall/r0_train"
)
from kb import ARMS, VOCAB
from model import Cfg, Model, n_params


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=list(ARMS))
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--steps", type=int, default=700)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--time", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument(
        "--p-recall",
        type=float,
        default=0.35,
        help="share of rows drawn from the recall streams (1.0 = continuity track)",
    )
    ap.add_argument(
        "--shuffle-records",
        action="store_true",
        help="struct arms: put the returned records in random order in training (no position shortcut)",
    )
    ap.add_argument(
        "--hop-readout",
        action="store_true",
        help="struct arms: per-hop relation readout over question words, with a stop decision",
    )
    ap.add_argument(
        "--answer-readout",
        action="store_true",
        help="struct arms: relation-matched answer readout (pointer over the returned records)",
    )
    ap.add_argument(
        "--answer-readout-detach",
        action="store_true",
        help="train the answer readout on a detached backbone (its loss does not reach the backbone)",
    )
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    tag = f"{a.arm}_s{a.seed}"
    spec = ARMS[a.arm]
    cfg = Cfg(
        vocab=VOCAB,
        ff=480,
        memory=spec["memory"],
        readouts=spec["retrieval"] == "struct",
        hop_readout=a.hop_readout and spec["retrieval"] == "struct",
        ans_readout=a.answer_readout and spec["retrieval"] == "struct",
    )
    model = Model(cfg)
    fwd = model if a.no_compile else torch.compile(model)
    env = Env()
    batcher = Batcher(
        env,
        a.arm,
        a.seed,
        a.time,
        a.batch,
        [f"data/r0mix_T{a.time}_s{a.seed}.rcl", f"{R0_DIR}/r0_train_T256_s{a.seed}.rcl"],
        p_recall=a.p_recall,
        shuffle_recs=a.shuffle_records,
    )
    if cfg.ans_readout:
        batcher.ans_rows = []
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2 and "emb" not in n]
    other = [p for n, p in model.named_parameters() if not (p.dim() >= 2 and "emb" not in n)]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1}, {"params": other, "weight_decay": 0.0}],
        lr=a.lr,
        betas=(0.9, 0.95),
    )
    warm = max(1, a.steps // 20)
    log = []
    t_wall0, t_cpu0 = time.time(), time.process_time()
    data_s = 0.0
    compile_s = None
    for step in range(a.steps):
        lr = (
            a.lr * (step + 1) / warm
            if step < warm
            else a.lr
            * (0.1 + 0.45 * (1 + math.cos(math.pi * (step - warm) / max(1, a.steps - warm))))
        )
        for g in opt.param_groups:
            g["lr"] = lr
        td = time.time()
        X, Y, Wt, rows = batcher.next()
        data_s += time.time() - td
        X, Y, Wt = torch.from_numpy(X), torch.from_numpy(Y), torch.from_numpy(Wt)
        ts = time.time()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            h, logits = fwd(X)
        ce = F.cross_entropy(logits.float().reshape(-1, VOCAB), Y.reshape(-1), reduction="none")
        # Three loss classes, each averaged on its own so sparse targets are not drowned out:
        # 1 = fact documents (language modelling), 4 = QA answers, 3 = recall targets.
        wf = Wt.reshape(-1)
        parts = {}
        for name, code in (("lm", 1.0), ("qa", 4.0), ("recall", 3.0)):
            mk = wf == code
            if mk.any():
                parts[name] = ce[mk].mean()
        loss = sum(parts.values())
        rl = torch.zeros(())
        racc = float("nan")
        if cfg.readouts and rows:
            r = torch.tensor(rows)
            T = X.shape[1]
            pos = torch.arange(T)
            qmask = (pos[None, :] >= r[:, 2:3]) & (pos[None, :] < (r[:, 2:3] + r[:, 3:4]))
            ptr, l1, l2 = model.readout(h.float(), r[:, 0], r[:, 1], qmask, X)
            rl = (
                F.cross_entropy(ptr, r[:, 4])
                + F.cross_entropy(l1, r[:, 5])
                + F.cross_entropy(l2, r[:, 6])
            )
            racc = (
                (
                    (ptr.argmax(-1) == r[:, 4])
                    & (l1.argmax(-1) == r[:, 5])
                    & (l2.argmax(-1) == r[:, 6])
                )
                .float()
                .mean()
                .item()
            )
        al = torch.zeros(())
        aacc = float("nan")
        if cfg.ans_readout and batcher.last_ans:
            ar = batcher.last_ans
            K = max(len(r[2]) for r in ar)
            cand = torch.full((len(ar), K), -1, dtype=torch.long)
            for i, r in enumerate(ar):
                cand[i, : len(r[2])] = torch.tensor(r[2])
            sc = model.answer_readout(
                h.float(),
                X,
                torch.tensor([r[0] for r in ar]),
                torch.tensor([r[1] for r in ar]),
                cand,
                torch.tensor([r[4] for r in ar]),
                detach=a.answer_readout_detach,
            )
            tg = torch.tensor([r[3] for r in ar])
            al = F.cross_entropy(sc, tg)
            aacc = (sc.argmax(-1) == tg).float().mean().item()
        total = loss + rl + al
        opt.zero_grad(set_to_none=True)
        total.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
        opt.step()
        if step == 0:
            compile_s = time.time() - ts
        if step % 25 == 0 or step == a.steps - 1:
            rec = dict(
                step=step,
                loss=round(loss.item(), 4),
                **{k: round(v.item(), 4) for k, v in parts.items()},
                readout_loss=round(rl.item(), 4),
                readout_acc=racc,
                ans_readout_loss=round(al.item(), 4),
                ans_readout_acc=aacc,
                grad_norm=round(gn, 3),
                lr=lr,
                wall_s=round(time.time() - t_wall0, 1),
            )
            log.append(rec)
            print(json.dumps(rec), flush=True)
    wall = time.time() - t_wall0
    cpu = time.process_time() - t_cpu0
    tokens = a.steps * a.batch * a.time
    torch.save(model.state_dict(), f"{a.out}/{tag}.pt")
    meta = dict(
        arm=a.arm,
        seed=a.seed,
        steps=a.steps,
        batch=a.batch,
        time=a.time,
        tokens=tokens,
        lr=a.lr,
        p_recall=a.p_recall,
        shuffle_records=a.shuffle_records,
        hop_readout=cfg.hop_readout,
        answer_readout=cfg.ans_readout,
        answer_readout_detach=a.answer_readout_detach and cfg.ans_readout,
        params=n_params(model),
        cfg=cfg.__dict__,
        train_wall_s=wall,
        train_cpu_s=cpu,
        first_step_s_incl_compile=compile_s,
        data_gen_s=data_s,
        tok_per_s_excl_first=tokens * (a.steps - 1) / a.steps / max(1e-9, wall - (compile_s or 0)),
        peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        threads=a.threads,
        torch=torch.__version__,
        host=platform.processor() or platform.machine(),
        log=log,
    )
    json.dump(
        meta, open(f"{a.out}/{tag}.train.json", "w", encoding="utf-8", newline="\n"), indent=1
    )


if __name__ == "__main__":
    main()

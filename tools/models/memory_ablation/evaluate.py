"""Score one trained arm/seed on the frozen tests (weights fixed). Usage:
python evaluate.py --arm both --seed 101 --runs runs"""

from __future__ import annotations

import argparse
import json
import os
import random
import resource
import time
from collections import defaultdict

import numpy as np
import torch

from data import IGN, RCL_EVAL, Env, build_eval, load_rcl
from kb import ABSTAIN, ARMS, REL_NAMES, FIRST0, LAST0, PAD, QEND, REC, VOCAB, qa_tokens, Q
from model import Cfg, Model

RCL_DIR = (
    os.environ.get("BAKEOFF_DATA", "/mnt/project-files/modular-ai/bakeoff-data") + "/recall/eval"
)


def batches(idx_len, max_tokens):
    order = sorted(idx_len, key=lambda x: x[1])
    cur, cur_max = [], 0
    for i, L in order:
        if cur and max(cur_max, L) * (len(cur) + 1) > max_tokens:
            yield cur
            cur, cur_max = [], 0
        cur.append(i)
        cur_max = max(cur_max, L)
    if cur:
        yield cur


def run(model, seqs, reduce, max_tokens=16384):
    """Forward padded batches. reduce(i, h_row, logits_row) turns each row (trimmed to its sequence's
    length) into the small result kept, so evaluation memory stays at one batch."""
    out = [None] * len(seqs)
    for b in batches([(i, len(s)) for i, s in enumerate(seqs)], max_tokens):
        L = max(len(seqs[i]) for i in b)
        X = torch.full((len(b), L), PAD, dtype=torch.long)
        for j, i in enumerate(b):
            X[j, : len(seqs[i])] = torch.tensor(seqs[i])
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            h, lg = model(X)
        for j, i in enumerate(b):
            out[i] = reduce(i, h[j, : len(seqs[i])], lg[j, : len(seqs[i])])
        del h, lg
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--cont-only", action="store_true", help="continuity track: recall sets only")
    ap.add_argument(
        "--shuffle-evidence",
        action="store_true",
        help="struct arms: shuffle the order of the returned records at test time (probe for position use)",
    )
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    tag = f"{a.arm}_s{a.seed}"
    out_tag = tag + (".shuf" if a.shuffle_evidence else "")
    spec = ARMS[a.arm]
    train_rec = f"{a.runs}/{tag}.train.json"
    hop_readout = False
    if os.path.exists(train_rec):
        hop_readout = bool(
            json.load(open(train_rec, encoding="utf-8"))["cfg"].get("hop_readout", False)
        )
    model = Model(
        Cfg(
            vocab=VOCAB,
            ff=480,
            memory=spec["memory"],
            readouts=spec["retrieval"] == "struct",
            hop_readout=hop_readout,
        )
    )
    model.load_state_dict(torch.load(f"{a.runs}/{tag}.pt"))
    model.eval()
    env = Env()
    items = [] if a.cont_only else build_eval(env)
    if a.quick:
        items = items[::5]
    res = {}
    cpu = defaultdict(float)
    retr_cpu = defaultdict(float)

    # pass 1: readouts (struct arms only)
    preds = [None] * len(items)
    if spec["retrieval"] == "struct":
        seqs = [it["prefix"] + [Q] + it["qa"].q_tokens + [QEND] for it in items]
        t0 = time.process_time()

        def ro(i, h, _lg):
            L = len(seqs[i])
            qstart = L - 1 - len(items[i]["qa"].q_tokens)
            qmask = torch.zeros(1, L, dtype=torch.bool)
            qmask[0, qstart : L - 1] = True
            with torch.no_grad():
                ptr, l1, l2 = model.readout(
                    h.float()[None],
                    torch.tensor([0]),
                    torch.tensor([L - 1]),
                    qmask,
                    torch.tensor(seqs[i])[None],
                )
            return int(ptr.argmax(-1)) - qstart, int(l1.argmax(-1)), int(l2.argmax(-1))

        outs = run(model, seqs, ro)
        for i, (it, (p, r1, r2)) in enumerate(zip(items, outs)):
            qa = it["qa"]
            toks = qa.q_tokens
            t = toks[p]
            mention = (
                (t, toks[p + 1])
                if FIRST0 <= t < FIRST0 + 100
                and p + 1 < len(toks)
                and LAST0 <= toks[p + 1] < LAST0 + 100
                else (t,)
            )
            preds[i] = (mention, (r1, None if r2 == 0 else r2 - 1))
        t_pass1 = time.process_time() - t0
        # attribute pass-1 time by token share
        tot = sum(len(s) for s in seqs)
        for it, s in zip(items, seqs):
            cpu[it["tag"]] += t_pass1 * len(s) / tot

    # evidence + pass 2
    seqs2, ansi = [], []
    for i, it in enumerate(items):
        qa = it["qa"]
        rng = random.Random(1000003 * i + 7)
        t0 = time.process_time()
        if spec["retrieval"] == "struct":
            ev = env.evidence(a.arm, qa, it["overlay"], rng, mention=preds[i][0], path=preds[i][1])
            if a.shuffle_evidence:
                cut = [j for j, t in enumerate(ev) if t == REC] + [len(ev)]
                recs = [ev[cut[j] : cut[j + 1]] for j in range(len(cut) - 1)]
                rng.shuffle(recs)
                ev = [t for r in recs for t in r]
        else:
            ev = env.evidence(a.arm, qa, it["overlay"], rng)
        retr_cpu[it["tag"]] += time.process_time() - t0
        qt, _, _, ai = qa_tokens(qa, ev)
        seqs2.append(it["prefix"] + qt[: ai + 1])
        ansi.append(len(it["prefix"]) + ai)
    t0 = time.process_time()
    outs = run(model, seqs2, lambda i, h, lg: int(lg[-1].argmax()))
    t_pass2 = time.process_time() - t0
    tot = sum(len(s) for s in seqs2)
    for it, s in zip(items, seqs2):
        cpu[it["tag"]] += t_pass2 * len(s) / tot

    per = defaultdict(lambda: defaultdict(float))
    by_path = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for i, (it, pred) in enumerate(zip(items, outs)):
        qa = it["qa"]
        d = per[it["tag"]]
        d["n"] += 1
        d["correct"] += pred == qa.answer
        d["abstain"] += pred == ABSTAIN
        if qa.stale is not None:
            d["stale"] += pred == qa.stale
        if preds[i] is not None:
            d["link_ok"] += preds[i][0] == qa.mention
            d["path_ok"] += preds[i][1] == qa.path
        pk = REL_NAMES[qa.path[0]] + ("" if qa.path[1] is None else "+" + REL_NAMES[qa.path[1]])
        bp = by_path[it["tag"]][pk]
        bp[0] += 1
        bp[1] += pred == qa.answer
    kb = {}
    for t, d in per.items():
        n = d["n"]
        kb[t] = dict(
            n=int(n),
            acc=d["correct"] / n,
            abstain_rate=d["abstain"] / n,
            cpu_ms_per_q=1000 * cpu[t] / n,
            retrieval_cpu_ms_per_q=1000 * retr_cpu[t] / n,
        )
        if "stale" in d:
            kb[t]["stale_rate"] = d["stale"] / n
        if "link_ok" in d:
            kb[t]["link_acc"] = d["link_ok"] / n
            kb[t]["path_acc"] = d["path_ok"] / n
        kb[t]["by_path"] = {
            pk: dict(n=v[0], acc=v[1] / v[0]) for pk, v in sorted(by_path[t].items())
        }
    res["kb"] = kb

    # continuity (recall sets from the bake-off data), no evidence for any arm
    cont = {}
    for name, n in RCL_EVAL:
        inp, tgt = load_rcl(f"{RCL_DIR}/{name}.rcl")
        if a.quick:
            n = n // 5
        inp, tgt = inp[:n], tgt[:n]
        t0 = time.process_time()
        outs = run(
            model, [list(r) for r in inp], lambda i, h, lg: lg.argmax(-1).numpy(), max_tokens=8192
        )
        el = time.process_time() - t0
        tok_ok = tok_n = ex_ok = 0
        for r, p in enumerate(outs):
            m = tgt[r] != IGN
            ok = p[m] == tgt[r][m]
            tok_ok += ok.sum()
            tok_n += m.sum()
            ex_ok += ok.all()
        cont[name] = dict(
            n=int(n),
            token_acc=float(tok_ok / tok_n),
            exact=float(ex_ok / n),
            cpu_ms_per_seq=1000 * el / n,
        )
    res["continuity"] = cont
    res["eval_peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    res["struct_db"] = dict(build_cpu_ms=1000 * env.db.build_cpu_s, bytes=env.db.bytes)
    res["text_store"] = dict(build_cpu_ms=1000 * env.ts.build_cpu_s, bytes=env.ts.bytes)
    json.dump(
        res, open(f"{a.runs}/{out_tag}.eval.json", "w", encoding="utf-8", newline="\n"), indent=1
    )
    print(json.dumps({k: {t: round(v["acc"], 3) for t, v in res["kb"].items()} for k in ["kb"]}))
    print(json.dumps({t: round(v["exact"], 3) for t, v in cont.items()}))


if __name__ == "__main__":
    main()

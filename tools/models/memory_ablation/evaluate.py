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

from data import (
    IGN,
    RCL_EVAL,
    Env,
    answer_target,
    build_eval,
    final_rel,
    load_rcl,
    record_keys,
)
from kb import (
    ABSTAIN,
    ARMS,
    CITY0,
    CO0,
    CTRY0,
    EVIDENCE_K,
    FIRST0,
    LAST0,
    N_CITY,
    N_CO,
    N_CTRY,
    N_PEOPLE,
    NOREC,
    PAD,
    QEND,
    R_TOK,
    REC,
    VOCAB,
    Q,
    qa_tokens,
)
from kb import REL_NAMES

LOOKUPS = ("real", "none", "wrong", "registry")


def wrong_key(key: tuple) -> tuple:
    """Lookup control "wrong": a fixed derangement within each entity type, so the join returns records of
    the right relations but about another entity of the same type."""
    t, v = key
    if t == "P":
        return ("P", (v + 1 + v * 7 % 37) % N_PEOPLE)
    base, n = {"city": (CITY0, N_CITY), "co": (CO0, N_CO), "ctry": (CTRY0, N_CTRY)}[t]
    return (t, base + (v - base + 1 + (v - base) % 5) % n)


def wrong_evidence(env: Env, mention, path, overlay, rng):
    """Same predicted path, joined from a different entity of the same type (no change to the store)."""
    key = env.db.link(mention)
    if key is None:
        return [REC, NOREC], None
    wk = wrong_key(key)
    if wk == key:
        wk = wrong_key(wk)
    from kb import resolve_path

    facts = env.db.facts
    if overlay:
        facts = dict(facts)
        facts.update(overlay)
    wans, _ = resolve_path(facts, wk, path[0], path[1])
    db = env.db
    saved = db.names.get(("__wrong__",))
    db.names[("__wrong__",)] = wk
    try:
        ev = env.evidence("struct", None, overlay, rng, mention=("__wrong__",), path=path)
    finally:
        if saved is None:
            del db.names[("__wrong__",)]
    return ev, (ABSTAIN if wans is None else wans)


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
    ap.add_argument(
        "--lookup",
        choices=LOOKUPS,
        default="real",
        help="lookup control (SLM_ROADMAP 7.2(3)), weights fixed: real = exact join; none = no records; "
        "wrong = the same path joined from another entity of the same type",
    )
    ap.add_argument(
        "--registry-fixture",
        choices=("open", "revoked", "stale"),
        default="open",
        help="with --lookup registry: open (all sources admitted), revoked (employment source revoked), "
        "stale (queried after the gazetteer's refresh interval)",
    )
    ap.add_argument("--no-cont", action="store_true", help="skip the continuity recall sets")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    tag = f"{a.arm}_s{a.seed}"
    out_tag = (
        tag
        + ("" if a.lookup == "real" else ".lk_" + a.lookup)
        + ("_" + a.registry_fixture if a.lookup == "registry" else "")
        + (".shuf" if a.shuffle_evidence else "")
    )
    spec = ARMS[a.arm]
    train_rec = f"{a.runs}/{tag}.train.json"
    hop_readout = ans_readout = False
    if os.path.exists(train_rec):
        tcfg = json.load(open(train_rec, encoding="utf-8"))["cfg"]
        hop_readout = bool(tcfg.get("hop_readout", False))
        ans_readout = bool(tcfg.get("ans_readout", False))
    model = Model(
        Cfg(
            vocab=VOCAB,
            ff=480,
            memory=spec["memory"],
            readouts=spec["retrieval"] == "struct",
            hop_readout=hop_readout,
            ans_readout=ans_readout,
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
    store = None
    parity = [0, 0]
    refused_items = set()
    if a.lookup == "registry":
        from registry_bind import RegistryStore

        changes = []
        for i, it in enumerate(items):
            for (rel, key), o in (it["overlay"] or {}).items():
                changes.append((i, rel, key, o))
        t0 = time.process_time()
        store = RegistryStore(env.w, env.w.facts, changes)
        store.set_fixture(a.registry_fixture)
        reg_build_s = time.process_time() - t0
    seqs2, ansi, cands, wrong_ans = [], [], [], []
    for i, it in enumerate(items):
        qa = it["qa"]
        rng = random.Random(1000003 * i + 7)
        t0 = time.process_time()
        wa = None
        if spec["retrieval"] == "struct" and a.lookup == "none":
            ev = []
        elif spec["retrieval"] == "struct" and a.lookup == "registry":
            mention, path = preds[i]
            ev, info = store.evidence(
                env.db.link(mention),
                path[0],
                path[1],
                EVIDENCE_K,
                rng,
                item=i,
                overlay=it["overlay"],
            )
            if info["refused_path"]:
                refused_items.add(i)
            ref = env.evidence(
                a.arm, qa, it["overlay"], random.Random(1000003 * i + 7), mention=mention, path=path
            )
            parity[0] += ev == ref
            parity[1] += 1
            if a.shuffle_evidence:
                cut = [j for j, t in enumerate(ev) if t == REC] + [len(ev)]
                recs = [ev[cut[j] : cut[j + 1]] for j in range(len(cut) - 1)]
                rng.shuffle(recs)
                ev = [t for r in recs for t in r]
        elif spec["retrieval"] == "struct" and a.lookup == "wrong":
            ev, wa = wrong_evidence(env, preds[i][0], preds[i][1], it["overlay"], rng)
            if a.shuffle_evidence:
                cut = [j for j, t in enumerate(ev) if t == REC] + [len(ev)]
                recs = [ev[cut[j] : cut[j + 1]] for j in range(len(cut) - 1)]
                rng.shuffle(recs)
                ev = [t for r in recs for t in r]
        elif spec["retrieval"] == "struct":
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
        wrong_ans.append(wa)
        if spec["retrieval"] == "struct":
            evoff = len(it["prefix"]) + 1 + len(qa.q_tokens) + 2
            keys = record_keys(ev)
            # retrieval recall, scored apart from the answer: does the evidence hold the record that
            # carries the gold answer (for an ABSTAIN item: a NOREC record and no answer)?
            cands.append(
                dict(
                    keys=keys,
                    pos=[evoff + k[0] for k in keys],
                    gold=answer_target(keys, final_rel(qa.path), qa.answer),
                    rel=final_rel(preds[i][1]),
                )
            )
        else:
            cands.append(None)
    t0 = time.process_time()

    def red2(i, h, lg):
        lm = int(lg[-1].argmax())
        if not ans_readout:
            return lm, None, None
        c = cands[i]
        if not c["pos"]:
            return lm, ABSTAIN, None  # no records: the readout has nothing to point at
        with torch.no_grad():
            sc = model.answer_readout(
                h.float()[None],
                torch.tensor(seqs2[i])[None],
                torch.tensor([0]),
                torch.tensor([len(seqs2[i]) - 1]),
                torch.tensor([c["pos"]]),
                torch.tensor([c["rel"]]),
            )
        j = int(sc.argmax(-1))
        return lm, c["keys"][j][2], j

    outs3 = run(model, seqs2, red2)
    outs = [o[1] if ans_readout else o[0] for o in outs3]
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
        d["lm_correct"] += outs3[i][0] == qa.answer
        c = cands[i]
        if c is not None:
            hit = c["gold"] is not None
            d["recall_hit"] += hit
            d["hit_correct"] += hit and pred == qa.answer
            d["miss_correct"] += (not hit) and pred == qa.answer
            if outs3[i][2] is not None and hit:
                d["ptr_ok"] += outs3[i][2] == c["gold"]
        if store is not None and i in refused_items:
            d["refused_n"] += 1
            d["refused_abstain"] += pred == ABSTAIN
        if wrong_ans[i] is not None:
            d["wrong_n"] += 1
            d["followed_wrong"] += pred == wrong_ans[i] and wrong_ans[i] != qa.answer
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
        kb[t]["lm_head_acc"] = d["lm_correct"] / n
        if "recall_hit" in d:
            h = d["recall_hit"]
            kb[t]["retrieval_recall"] = h / n
            kb[t]["acc_given_hit"] = d["hit_correct"] / h if h else None
            kb[t]["acc_given_miss"] = d["miss_correct"] / (n - h) if n - h else None
            if ans_readout:
                kb[t]["ans_ptr_acc_given_hit"] = d["ptr_ok"] / h if h else None
        if d["refused_n"]:
            kb[t]["refused_items"] = int(d["refused_n"])
            kb[t]["abstain_when_refused"] = d["refused_abstain"] / d["refused_n"]
        if d["wrong_n"]:
            kb[t]["followed_wrong_rate"] = d["followed_wrong"] / d["wrong_n"]
        if "link_ok" in d:
            kb[t]["link_acc"] = d["link_ok"] / n
            kb[t]["path_acc"] = d["path_ok"] / n
        kb[t]["by_path"] = {
            pk: dict(n=v[0], acc=v[1] / v[0]) for pk, v in sorted(by_path[t].items())
        }
    res["kb"] = kb
    res["lookup"] = a.lookup
    if store is not None:
        res["registry"] = dict(
            fixture=a.registry_fixture,
            build_cpu_s=reg_build_s,
            catalog_rows=store.cat.rows_total,
            evidence_parity_with_struct_db=parity[0] / max(1, parity[1]),
            refused_path_items=len(refused_items),
            max_bytes_read_by_a_refused_request=max(store.refused_bytes, default=0),
            **store.stats,
        )
    res["answer_readout"] = ans_readout
    res["hop_readout"] = hop_readout

    # continuity (recall sets from the bake-off data), no evidence for any arm
    cont = {}
    for name, n in [] if a.no_cont else RCL_EVAL:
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

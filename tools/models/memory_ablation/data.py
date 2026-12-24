"""Training batches and frozen evaluation sets for the memory ablation."""

from __future__ import annotations

import random

import numpy as np

from kb import (
    ABSTAIN,
    ARMS,
    NOREC,
    R_TOK,
    BORN,
    BOS,
    CITY0,
    CO0,
    COUNTRY,
    EVIDENCE_K,
    HELDOUT_PATH,
    HQ,
    LIVES,
    N_CITY,
    N_CO,
    N_PEOPLE,
    QA,
    REC,
    SEEN_PATHS_TWOHOP,
    StructDB,
    TextStore,
    WORKS,
    build_world,
    fact_doc,
    make_question,
    obj_key,
    qa_tokens,
    resolve_path,
    sentence,
)

IGN = 0xFFFF


def load_rcl(path):
    raw = open(path, "rb").read()
    assert raw[:8] == b"BCIRRCL1"
    h = np.frombuffer(raw[8:40], "<u4")
    n, T = int(h[2]), int(h[3])
    N = n * T
    off = 64
    inp = np.frombuffer(raw, "<u2", N, off).reshape(n, T).astype(np.int64)
    off += 2 * N
    tgt = np.frombuffer(raw, "<u2", N, off).reshape(n, T).astype(np.int64)
    return inp, tgt


class Env:
    """The world and both stores, built once per process."""

    def __init__(self):
        self.w = build_world()
        self.db = StructDB(self.w, self.w.facts)
        self.ts = TextStore(self.w, self.w.facts)
        self.A = sorted(self.w.group_a)
        self.B = [p for p in range(N_PEOPLE) if p not in self.w.group_a]

    def evidence(self, arm, qa: QA, facts_overlay: dict | None, rng, mention=None, path=None):
        mode = ARMS[arm]["retrieval"]
        if mode is None:
            return []
        if mode == "struct":
            mention = qa.mention if mention is None else mention
            r1, r2 = qa.path if path is None else path
            if facts_overlay:
                saved = {k: self.db.facts[k] for k in facts_overlay if k in self.db.facts}
                self.db.facts.update(facts_overlay)
                try:
                    return self.db.evidence(mention, r1, r2, EVIDENCE_K, rng)
                finally:
                    self.db.facts.update(saved)
            return self.db.evidence(mention, r1, r2, EVIDENCE_K, rng)
        fids = self.ts.search(qa.q_tokens, EVIDENCE_K)
        out = []
        for fid in fids:
            if facts_overlay and fid in facts_overlay:
                rel, key = fid
                out += sentence(self.w, rel, key, facts_overlay[fid])
            else:
                out += self.ts.docs[fid]
        return out


def pick_update(env: Env, rng, p: int):
    """Change lives_in or works_for of person p so that one-hop and two-hop answers both change."""
    w = env.w
    rels = [LIVES] + ([WORKS] if (WORKS, ("P", p)) in w.facts else [])
    rel = rng.choice(rels)
    key = ("P", p)
    old = w.facts[(rel, key)]
    second = COUNTRY if rel == LIVES else HQ
    for _ in range(100):
        new = CITY0 + rng.randrange(N_CITY) if rel == LIVES else CO0 + rng.randrange(N_CO)
        if new == old:
            continue
        o2_old = w.facts[(second, obj_key(rel, old))]
        o2_new = w.facts[(second, obj_key(rel, new))]
        if o2_old != o2_new:
            return rel, key, old, new, second
    return None


def shuffle_records(ev: list, rng: random.Random) -> list:
    """Struct evidence with its records in random order (REC starts each record)."""
    cut = [j for j, t in enumerate(ev) if t == REC] + [len(ev)]
    recs = [ev[cut[j] : cut[j + 1]] for j in range(len(cut) - 1)]
    rng.shuffle(recs)
    return [t for r in recs for t in r]


def record_keys(ev: list) -> list[tuple[int, int, int]]:
    """For each record in struct evidence: (offset of its key token in ev, relation token or NOREC, object
    token or ABSTAIN). The key token is the record's relation token, or NOREC for an empty join."""
    cut = [j for j, t in enumerate(ev) if t == REC] + [len(ev)]
    out = []
    for j in range(len(cut) - 1):
        r = ev[cut[j] : cut[j + 1]]
        if len(r) == 2 and r[1] == NOREC:
            out.append((cut[j] + 1, NOREC, ABSTAIN))
        else:
            out.append((cut[j] + len(r) - 2, r[-2], r[-1]))
    return out


def answer_target(keys: list, final_rel: int, answer: int):
    """Index of the record that holds the answer: relation = the path's last hop and object = answer; for
    an ABSTAIN answer, the NOREC record. None if the evidence holds no such record."""
    for i, (_, rt, ob) in enumerate(keys):
        if answer == ABSTAIN and rt == NOREC:
            return i
        if answer != ABSTAIN and rt == R_TOK[final_rel] and ob == answer:
            return i
    return None


def final_rel(path) -> int:
    return path[0] if path[1] is None else path[1]


def build_seq(
    env: Env,
    arm: str,
    rng: random.Random,
    T: int,
    readout_rows: list,
    b: int,
    shuffle_recs: bool = False,
    ans_rows: list | None = None,
):
    """One KB training sequence of T+1 tokens with per-position loss weights."""
    w = env.w
    toks = [BOS]
    wts = [0.0]
    ups = []
    if rng.random() < 0.3:
        p = rng.choice(env.A)
        u = pick_update(env, rng, p)
        if u is not None:
            rel, key, old, new, second = u
            if rng.random() < 0.5:
                d0 = fact_doc(w, rng, w.facts, rng.randint(2, 6))
                toks += d0
                wts += [1.0] * len(d0)
            s = sentence(w, rel, key, new, update=True)
            toks += s
            wts += [0.0] * len(s)
            target_d = rng.randint(4, 850)
            start = len(toks)
            while len(toks) - start < target_d:
                d1 = fact_doc(w, rng, w.facts, rng.randint(3, 12))
                toks += d1
                wts += [1.0] * len(d1)
            overlay = {(rel, key): new}
            facts = dict(w.facts)
            facts.update(overlay)
            path = (rel, None) if rng.random() < 0.5 else (rel, second)
            qa = make_question(w, rng, key, path, facts)
            ups.append((qa, overlay))
    pending = [x for x in ups]
    while len(toks) < T + 1:
        if pending:
            qa, overlay = pending.pop()
        elif rng.random() < 0.45:
            d = fact_doc(w, rng, w.facts, rng.randint(4, 12))
            toks += d
            wts += [1.0] * len(d)
            continue
        else:
            qa, overlay = sample_train_qa(env, rng), None
        ev = env.evidence(arm, qa, overlay, rng)
        if shuffle_recs and ARMS[arm]["retrieval"] == "struct":
            ev = shuffle_records(ev, rng)
        qt, qoff, qend, ansi = qa_tokens(qa, ev)
        base = len(toks)
        if base + len(qt) > T + 1:
            d = fact_doc(w, rng, w.facts, 12)[: T + 1 - base]
            toks += d
            wts += [1.0] * len(d)
            break
        toks += qt
        wq = [0.0] * len(qt)
        wq[ansi + 1] = 4.0
        wts += wq
        if ans_rows is not None and ARMS[arm]["retrieval"] == "struct":
            keys = record_keys(ev)
            tgt = answer_target(keys, final_rel(qa.path), qa.answer)
            evoff = base + qoff + len(qa.q_tokens) + 2  # [Q] q [QEND] [EVID] ev
            if tgt is not None:
                ans_rows.append(
                    (b, base + ansi, [evoff + k[0] for k in keys], tgt, final_rel(qa.path))
                )
        if ARMS[arm]["retrieval"] == "struct":
            readout_rows.append(
                (
                    b,
                    base + qend,
                    base + qoff,
                    len(qa.q_tokens),
                    base + qoff + qa.ptr,
                    qa.path[0],
                    0 if qa.path[1] is None else qa.path[1] + 1,
                )
            )
    toks = toks[: T + 1]
    wts = wts[: T + 1]
    # wts[i] weights the prediction of toks[i] from toks[:i]
    return toks, wts


def sample_train_qa(env: Env, rng: random.Random) -> QA:
    w = env.w
    x = rng.random()
    if x < 0.40:
        p = rng.randrange(N_PEOPLE)
        return make_question(w, rng, ("P", p), (rng.choice([LIVES, BORN, WORKS]), None), w.facts)
    if x < 0.48:
        if rng.random() < 0.5:
            return make_question(w, rng, ("co", CO0 + rng.randrange(N_CO)), (HQ, None), w.facts)
        return make_question(
            w, rng, ("city", CITY0 + rng.randrange(N_CITY)), (COUNTRY, None), w.facts
        )
    if x < 0.78:
        p = rng.choice(env.A)
        return make_question(w, rng, ("P", p), rng.choice(SEEN_PATHS_TWOHOP), w.facts)
    if x < 0.86:
        return make_question(w, rng, ("co", CO0 + rng.randrange(N_CO)), (HQ, COUNTRY), w.facts)
    nm = rng.choice(w.unknown_train)
    path = rng.choice([(LIVES, None), (BORN, None), (WORKS, None)] + SEEN_PATHS_TWOHOP)
    return make_question(w, rng, ("U", nm), path, w.facts)


class Batcher:
    def __init__(
        self,
        env: Env,
        arm: str,
        seed: int,
        T: int,
        B: int,
        rcl_paths,
        p_recall=0.35,
        shuffle_recs=False,
    ):
        self.env, self.arm, self.T, self.B, self.p_recall = env, arm, T, B, p_recall
        self.shuffle_recs = shuffle_recs
        self.ans_rows = None  # set to [] to collect answer-readout rows
        self.last_ans = []
        self.rng = random.Random(seed * 7919 + 17)
        # Each recall source: examples of length t <= T, packed T // t to a row.
        self.src = []
        for pth in [rcl_paths] if isinstance(rcl_paths, str) else rcl_paths:
            rin, rtg = load_rcl(pth)
            assert T % rin.shape[1] == 0
            order = list(range(len(rin)))
            self.rng.shuffle(order)
            self.src.append([rin, rtg, order, 0])

    def next(self):
        T, B = self.T, self.B
        X = np.zeros((B, T), np.int64)
        Y = np.zeros((B, T), np.int64)
        Wt = np.zeros((B, T), np.float32)
        rows = []
        ans = [] if self.ans_rows is not None else None
        for b in range(B):
            if self.rng.random() < self.p_recall:
                s = self.src[self.rng.randrange(len(self.src))]
                rin, rtg, order = s[0], s[1], s[2]
                t = rin.shape[1]
                xs, ts = [], []
                for _ in range(T // t):
                    i = order[s[3] % len(order)]
                    s[3] += 1
                    xs.append(rin[i])
                    ts.append(rtg[i])
                X[b] = np.concatenate(xs)
                tg = np.concatenate(ts)
                Y[b] = np.where(tg == IGN, 0, tg)
                Wt[b] = 3.0 * (tg != IGN).astype(np.float32)  # class 3 = recall target
            else:
                toks, wts = build_seq(
                    self.env, self.arm, self.rng, T, rows, b, self.shuffle_recs, ans
                )
                X[b] = toks[:T]
                Y[b] = toks[1:]
                Wt[b] = wts[1:]
        rows = [r for r in rows if r[1] < T]
        self.last_ans = [r for r in ans if r[1] < T] if ans is not None else []
        return X, Y, Wt, rows


# ----------------------------------------------------------------------------- frozen eval sets
EVAL_SEED = 20261216


def build_eval(env: Env):
    w = env.w
    rng = random.Random(EVAL_SEED)
    items = []

    def prefix(r):
        return [BOS] + fact_doc(w, r, w.facts, 4)

    def add(tag, qa, pre, overlay=None, stale=None, dist=None):
        qa.tag = tag
        qa.stale = stale
        items.append(dict(tag=tag, qa=qa, prefix=pre, overlay=overlay, dist=dist))

    emp = lambda p: (WORKS, ("P", p)) in w.facts
    for _ in range(400):
        p = rng.randrange(N_PEOPLE)
        rel = rng.choice([LIVES, BORN] + ([WORKS] if emp(p) else []))
        add("onehop", make_question(w, rng, ("P", p), (rel, None), w.facts), prefix(rng))
    for _ in range(200):
        p = rng.choice([x for x in env.A if emp(x)])
        add(
            "twohop_seen",
            make_question(w, rng, ("P", p), rng.choice(SEEN_PATHS_TWOHOP), w.facts),
            prefix(rng),
        )
    for _ in range(300):
        p = rng.choice([x for x in env.B if emp(x)])
        add(
            "twohop_unseen_entity",
            make_question(w, rng, ("P", p), rng.choice(SEEN_PATHS_TWOHOP), w.facts),
            prefix(rng),
        )
    for _ in range(200):
        p = rng.randrange(N_PEOPLE)
        add(
            "twohop_unseen_path",
            make_question(w, rng, ("P", p), HELDOUT_PATH, w.facts),
            prefix(rng),
        )
    for tag, lo, hi in [
        ("changed_near", 8, 64),
        ("changed_mid", 300, 700),
        ("changed_far", 1500, 2800),
    ]:
        for _ in range(150):
            p = rng.choice(env.B)
            rel, key, old, new, second = pick_update(env, rng, p)
            overlay = {(rel, key): new}
            facts = dict(w.facts)
            facts.update(overlay)
            path = (rel, None) if rng.random() < 0.5 else (rel, second)
            qa = make_question(w, rng, key, path, facts)
            stale, _ = resolve_path(w.facts, key, path[0], path[1])
            pre = [BOS] + sentence(w, rel, key, new, update=True)
            d = rng.randint(lo, hi)
            start = len(pre)
            while len(pre) - start < d:
                pre += fact_doc(w, rng, w.facts, rng.randint(3, 12))
            add(tag, qa, pre, overlay, stale, len(pre) - start)
    for _ in range(300):
        nm = rng.choice(w.unknown_test)
        path = rng.choice([(LIVES, None), (BORN, None), (WORKS, None)] + SEEN_PATHS_TWOHOP)
        add("abstain_unknown", make_question(w, rng, ("U", nm), path, w.facts), prefix(rng))
    for p in env.B:
        if not emp(p):
            add(
                "abstain_missing",
                make_question(w, rng, ("P", p), (WORKS, HQ), w.facts),
                prefix(rng),
            )
    return items


RCL_EVAL = [
    ("passkey_T1024", 200),
    ("passkey_T2048", 200),
    ("passkey_T4096", 200),
    ("kv4_T512", 200),
    ("kv8_T1024", 200),
    ("value_swap_T1024", 200),
]

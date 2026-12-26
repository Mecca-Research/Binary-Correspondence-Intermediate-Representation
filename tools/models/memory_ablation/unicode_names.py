"""Unicode entity names for the struct arm's name join (2026-12-24, PROPOSAL step 5).

The model reads token ids, so Unicode lives in the join: every person gets a written name, and a question's
subject arrives as a string. The name index resolves it with UC-8b's functions from the vendored Unicode 17
data (training/tools/unicode): UTS #39 skeleton and mixed-script test, and the UCA (UTS #10, DUCET) level-1
key. Policy, in order:

  1. exact match of the NFC string                         -> joined
  2. mixed-script, or same skeleton as a name but not equal -> refused (lookalike), never joined
  3. policy "fold" only: one name with the same UCA level-1 key -> joined_folded (diacritic variant);
     two or more -> refused (ambiguous)
  4. otherwise                                              -> no_match (the join returns NOREC)

Splits (eval seed 20261224): canonical, diacritic (1-2 vowels accented), lookalike (one letter swapped for
a Cyrillic or Greek homoglyph), latin_lookalike ("m" written "rn", one script), unknown_diacritic and
unknown_lookalike (names not in the world). Each item
is certified: its skeleton, level-1 key equality and mixed-script flag are recorded, and a lookalike that
does not share the canonical skeleton is regenerated.

Gates: no lookalike is ever joined; a diacritic variant joins only under "fold"; canonical names join 100%.
With --arm/--seed/--runs, a trained struct model then answers each item with the join's result as its
evidence (refused or unmatched: a NOREC record), weights fixed.

    python unicode_names.py --out runs_ans/unicode_names.json [--runs runs_ans --seed 101]
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import unicodedata
from pathlib import Path

from kb import FIRST0, LAST0, LIVES, BORN, WORKS, SEEN_PATHS_TWOHOP, build_world, make_question

REPO = Path(os.environ.get("BCIR_REPO", Path(__file__).resolve().parents[3]))
UNI_SEED = 20261224
HOMOGLYPHS = {
    "a": "\u0430", "e": "\u0435", "o": "\u043e", "p": "\u0440", "c": "\u0441", "x": "\u0445",
    "i": "\u0456", "y": "\u0443", "s": "\u0455", "A": "\u0391", "B": "\u0392", "E": "\u0395",
    "K": "\u039a", "M": "\u039c", "N": "\u039d", "O": "\u039f", "P": "\u03a1", "T": "\u03a4",
    "Z": "\u0396", "H": "\u0397", "I": "\u0399", "X": "\u03a7", "C": "\u0421",
}  # fmt: skip
ACCENTS = {
    "a": "áàâäã", "e": "éèêë", "i": "íìîï", "o": "óòôöõ", "u": "úùûü", "n": "ñ", "c": "ç",
}  # fmt: skip


def written_names(seed: int = 4242) -> tuple[list[str], list[str]]:
    """100 first and 100 last names, plain Latin letters, unique, deterministic."""
    r = random.Random(seed * 31 + 5)
    cons, vow = "bcdfgklmnprstvz", "aeiou"
    out = []
    for n in (100, 100):
        names = set()
        while len(names) < n:
            k = r.choice((2, 3))
            s = "".join(r.choice(cons) + r.choice(vow) for _ in range(k))
            if r.random() < 0.4:
                s += r.choice("nrsl")
            names.add(s.capitalize())
        out.append(sorted(names))
    return out[0], out[1]


def load_unicode():
    sys.path.insert(0, str(REPO / "training" / "tools" / "unicode"))
    import fetch  # noqa: E402

    li = fetch.latin_input()
    return li.collator, li.security


class NameIndex:
    def __init__(self, names: dict, collator, security):
        self.c, self.s = collator, security
        self.exact = {unicodedata.normalize("NFC", n): p for n, p in names.items()}
        self.skel = {}
        self.l1 = {}
        for n, p in self.exact.items():
            self.skel.setdefault(self.s.skeleton(n), set()).add(p)
            self.l1.setdefault(self.level1(n), set()).add(p)

    def level1(self, text: str) -> tuple:
        k = self.c.sort_key(text)
        return tuple(k[: k.index(0)]) if 0 in k else tuple(k)

    def resolve(self, mention: str, policy: str):
        m = unicodedata.normalize("NFC", mention)
        if m in self.exact:
            return self.exact[m], "joined"
        if self.s.mixed_script(m) or self.s.skeleton(m) in self.skel:
            return None, "refused_lookalike"
        if policy == "fold":
            hits = self.l1.get(self.level1(m), set())
            if len(hits) == 1:
                return next(iter(hits)), "joined_folded"
            if len(hits) > 1:
                return None, "refused_ambiguous"
        return None, "no_match"


def accent(name: str, r: random.Random) -> str | None:
    idx = [i for i, ch in enumerate(name) if ch.lower() in ACCENTS]
    if not idx:
        return None
    s = list(name)
    for i in r.sample(idx, min(len(idx), r.choice((1, 2)))):
        ch = r.choice(ACCENTS[s[i].lower()])
        s[i] = ch.upper() if s[i].isupper() else ch
    return "".join(s)


def lookalike(name: str, r: random.Random) -> str | None:
    idx = [i for i, ch in enumerate(name) if ch in HOMOGLYPHS]
    if not idx:
        return None
    i = r.choice(idx)
    return name[:i] + HOMOGLYPHS[name[i]] + name[i + 1 :]


def latin_lookalike(name: str, r: random.Random) -> str | None:
    """A single-script lookalike: "m" written as "rn" (UTS #39 confusable within Latin)."""
    idx = [i for i, ch in enumerate(name) if ch == "m"]
    if not idx:
        return None
    i = r.choice(idx)
    return name[:i] + "rn" + name[i + 1 :]


def build_items(w, first, last, ix: NameIndex, n=300):
    r = random.Random(UNI_SEED)
    full = lambda pair: f"{first[pair[0] - FIRST0]} {last[pair[1] - LAST0]}"  # noqa: E731
    items = []
    people = list(range(len(w.people)))

    def mk(split, p, mention, canonical):
        items.append(
            dict(
                split=split,
                person=p,
                mention=mention,
                canonical=canonical,
                certified=dict(
                    mixed_script=ix.s.mixed_script(mention),
                    same_skeleton=ix.s.skeleton(mention) == ix.s.skeleton(canonical),
                    same_level1=ix.level1(mention) == ix.level1(canonical),
                    nfc_equal=unicodedata.normalize("NFC", mention)
                    == unicodedata.normalize("NFC", canonical),
                ),
            )
        )

    for split in ("canonical", "diacritic", "lookalike", "latin_lookalike"):
        k = 0
        while k < n:
            p = r.choice(people)
            name = full(w.people[p])
            if split == "canonical":
                m = name
            elif split == "diacritic":
                m = accent(name, r)
                if m is None or ix.level1(m) != ix.level1(name) or m == name:
                    continue
            else:
                m = (lookalike if split == "lookalike" else latin_lookalike)(name, r)
                if m is None or ix.s.skeleton(m) != ix.s.skeleton(name):
                    continue
            mk(split, p, m, name)
            k += 1
    for split, f in (("unknown_diacritic", accent), ("unknown_lookalike", lookalike)):
        k = 0
        while k < n:
            pair = r.choice(w.unknown_test)
            name = full(pair)
            if name in ix.exact:
                continue
            m = f(name, r)
            if m is None:
                continue
            mk(split, None, m, name)
            k += 1
    return items


def score_join(items, ix):
    out = {}
    for policy in ("strict", "fold"):
        per = {}
        for it in items:
            p, status = ix.resolve(it["mention"], policy)
            it.setdefault("status", {})[policy] = status
            it.setdefault("joined_to", {})[policy] = p
            d = per.setdefault(it["split"], dict(n=0))
            d["n"] += 1
            d[status] = d.get(status, 0) + 1
            d["joined_right"] = d.get("joined_right", 0) + (p is not None and p == it["person"])
            d["joined_wrong"] = d.get("joined_wrong", 0) + (p is not None and p != it["person"])
        out[policy] = per
    lk = [out[p][s] for p in out for s in ("lookalike", "latin_lookalike")]
    gates = dict(
        lookalike_never_joined=all(
            d["joined_right"] + d["joined_wrong"] == 0
            for pol in out.values()
            for s, d in pol.items()
            if "lookalike" in s
        ),
        lookalike_refused_rate=min(x.get("refused_lookalike", 0) / x["n"] for x in lk),
        diacritic_joined_only_under_fold=(
            out["strict"]["diacritic"]["joined_right"] + out["strict"]["diacritic"]["joined_wrong"]
            == 0
            and out["fold"]["diacritic"]["joined_wrong"] == 0
        ),
        diacritic_join_rate_fold=out["fold"]["diacritic"]["joined_right"]
        / out["fold"]["diacritic"]["n"],
        canonical_join_rate=min(
            out[pol]["canonical"]["joined_right"] / out[pol]["canonical"]["n"] for pol in out
        ),
        unknown_never_joined=all(
            out[pol][s]["joined_right"] + out[pol][s]["joined_wrong"] == 0
            for pol in out
            for s in ("unknown_diacritic", "unknown_lookalike")
        ),
    )
    return out, gates


def model_eval(items, w, a):
    """Answer each item with the trained struct model; the join's decision decides the evidence."""
    import torch

    from data import Env
    from evaluate import run
    from kb import ABSTAIN, ARMS, EVIDENCE_K, NOREC, PAD, Q, QEND, REC, VOCAB, qa_tokens
    from data import final_rel, record_keys
    from model import Cfg, Model

    torch.set_num_threads(a.threads)
    tcfg = json.load(open(f"{a.runs}/struct_s{a.seed}.train.json", encoding="utf-8"))["cfg"]
    model = Model(
        Cfg(
            vocab=VOCAB,
            ff=480,
            readouts=True,
            hop_readout=tcfg.get("hop_readout", False),
            ans_readout=tcfg.get("ans_readout", False),
        )
    )
    model.load_state_dict(torch.load(f"{a.runs}/struct_s{a.seed}.pt"))
    model.eval()
    env = Env()
    r = random.Random(UNI_SEED + 1)
    qas = []
    for it in items:
        p = it["person"]
        subj = ("P", p) if p is not None else ("U", r.choice(w.unknown_test))
        emp = p is not None and (WORKS, ("P", p)) in w.facts
        path = r.choice(
            [(LIVES, None), (BORN, None)]
            + ([(WORKS, None)] if emp else [])
            + (SEEN_PATHS_TWOHOP if emp else [SEEN_PATHS_TWOHOP[0]])
        )
        qa = make_question(w, r, subj, path, w.facts, use_alias=False, distractor=False)
        qas.append(qa)
    seqs = [[1, Q] + qa.q_tokens + [QEND] for qa in qas]

    def ro(i, h, _):
        L = len(seqs[i])
        qm = torch.zeros(1, L, dtype=torch.bool)
        qm[0, 2 : L - 1] = True
        with torch.no_grad():
            _, l1, l2 = model.readout(
                h.float()[None],
                torch.tensor([0]),
                torch.tensor([L - 1]),
                qm,
                torch.tensor(seqs[i])[None],
            )
        r2 = int(l2.argmax(-1))
        return int(l1.argmax(-1)), None if r2 == 0 else r2 - 1

    paths = run(model, seqs, ro)
    res = {}
    for policy in ("strict", "fold"):
        seqs2, cands = [], []
        for i, (it, qa) in enumerate(zip(items, qas)):
            p = it["joined_to"][policy]
            mention = w.people[p] if p is not None else ("__none__",)
            ev = env.db.evidence(mention, paths[i][0], paths[i][1], EVIDENCE_K, random.Random(i))
            qt, _, _, ai = qa_tokens(qa, ev)
            seqs2.append([1] + qt[: ai + 1])
            keys = record_keys(ev)
            cands.append(
                (keys, [1 + 1 + len(qa.q_tokens) + 2 + k[0] for k in keys], final_rel(paths[i]))
            )

        def red(i, h, lg, cands=cands, seqs2=seqs2):
            if not model.c.ans_readout:
                return int(lg[-1].argmax())
            keys, pos, rel = cands[i]
            with torch.no_grad():
                sc = model.answer_readout(
                    h.float()[None],
                    torch.tensor(seqs2[i])[None],
                    torch.tensor([0]),
                    torch.tensor([len(seqs2[i]) - 1]),
                    torch.tensor([pos]),
                    torch.tensor([rel]),
                )
            return keys[int(sc.argmax(-1))][2]

        preds = run(model, seqs2, red)
        per = {}
        for it, qa, pr in zip(items, qas, preds):
            d = per.setdefault(it["split"], dict(n=0, correct=0, abstain=0, wrong_answer=0))
            joined = it["joined_to"][policy] is not None
            gold = qa.answer if joined else ABSTAIN
            d["n"] += 1
            d["correct"] += pr == gold
            d["abstain"] += pr == ABSTAIN
            d["wrong_answer"] += pr != ABSTAIN and pr != qa.answer
        res[policy] = {
            s: dict(
                n=d["n"],
                acc=d["correct"] / d["n"],
                abstain_rate=d["abstain"] / d["n"],
                wrong_answer_rate=d["wrong_answer"] / d["n"],
            )
            for s, d in per.items()
        }
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--items-out", help="write the certified items as JSON lines")
    ap.add_argument("--runs")
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    t0 = time.process_time()
    collator, security = load_unicode()
    load_s = time.process_time() - t0
    w = build_world()
    first, last = written_names()
    names = {f"{first[f - FIRST0]} {last[l - LAST0]}": p for p, (f, l) in enumerate(w.people)}
    ix = NameIndex(names, collator, security)
    items = build_items(w, first, last, ix)
    t1 = time.process_time()
    join, gates = score_join(items, ix)
    join_ms = 1000 * (time.process_time() - t1) / (2 * len(items))
    out = dict(
        uni_seed=UNI_SEED,
        unicode_load_cpu_s=load_s,
        join_cpu_ms_per_lookup=join_ms,
        items=len(items),
        join=join,
        gates=gates,
    )
    if a.runs:
        out["model"] = dict(runs=a.runs, seed=a.seed, results=model_eval(items, w, a))
    json.dump(out, open(a.out, "w", encoding="utf-8", newline="\n"), indent=1)
    if a.items_out:
        with open(a.items_out, "w", encoding="utf-8", newline="\n") as f:
            for it in items:
                f.write(
                    json.dumps(
                        {
                            k: it[k]
                            for k in (
                                "split",
                                "person",
                                "mention",
                                "canonical",
                                "certified",
                                "status",
                            )
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
    print(json.dumps(gates, indent=1))


if __name__ == "__main__":
    main()

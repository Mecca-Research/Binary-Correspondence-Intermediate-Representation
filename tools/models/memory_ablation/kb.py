"""Synthetic fact world, retrieval stores and episode builders for the 4.8M memory ablation.

Everything is deterministic from integer seeds. The world (people, cities, countries, companies and
their facts) is fixed by WORLD_SEED and shared by every arm and training seed; a training seed only
changes the model's initialisation and the order and mix of training episodes.

Token layout (vocab 1024):
  0-511     the bake-off recall vocabulary (BCIRRCL1 sets: 0 PAD, 1 BOS, 2 EOS, ... values 288-511)
  512-539   specials and relation tokens for records
  540-599   words for questions and fact sentences
  600-699   first names, 700-799 last names (a person is a first + last pair)
  800-859   cities, 860-871 countries, 880-959 companies
"""

from __future__ import annotations

import math
import pickle
import random
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field

VOCAB = 1024
PAD, BOS, EOS = 0, 1, 2
Q, QEND, EVID, EVEND, ANS, ABSTAIN, REC, NOREC, UPD, DOT, COMMA, DOCSEP = range(512, 524)
R_TOK = [524, 525, 526, 527, 528]  # lives, born, works, hq, country (record relation tokens)
R_ALIAS = 529
LIVES, BORN, WORKS, HQ, COUNTRY = range(5)
REL_NAMES = ["lives_in", "born_in", "works_for", "hq_in", "in_country"]
# subject type and object type of each relation
REL_SIG = {
    LIVES: ("P", "city"),
    BORN: ("P", "city"),
    WORKS: ("P", "co"),
    HQ: ("co", "city"),
    COUNTRY: ("city", "ctry"),
}

WORDS = (
    "where does live what is 's home city which based in was born the birth of who employs company work "
    "for employer country located has headquarters now moved to joined asked by asks : ? a also called "
    "works lives place firm resides from hometown"
).split()
W = {w: 540 + i for i, w in enumerate(WORDS)}
assert 540 + len(WORDS) <= 600

FIRST0, LAST0, CITY0, CTRY0, CO0 = 600, 700, 800, 860, 880
N_FIRST, N_LAST, N_CITY, N_CTRY, N_CO = 100, 100, 60, 12, 80
WORLD_SEED = 4242
N_PEOPLE, N_GROUP_A = 1200, 800  # group A: two-hop questions seen in training; group B: held out
P_EMPLOYED, P_ALIAS = 0.85, 0.15
N_UNKNOWN_TRAIN, N_UNKNOWN_TEST = 300, 300


def words(s: str) -> list[int]:
    return [W[w] for w in s.split()]


# Question templates per path (r1, r2 or None). {X} is the subject mention.
TEMPLATES = {
    (LIVES, None): [
        "where does {X} live ?",
        "what is {X} 's home city ?",
        "which city is {X} based in ?",
    ],
    (BORN, None): [
        "where was {X} born ?",
        "what is the birth city of {X} ?",
        "what is {X} 's hometown ?",
    ],
    (WORKS, None): [
        "who employs {X} ?",
        "which company does {X} work for ?",
        "what is {X} 's employer ?",
    ],
    (HQ, None): ["where is {X} based ?", "which city has the headquarters of {X} ?"],
    (COUNTRY, None): ["which country is {X} in ?", "where is the city {X} located ?"],
    (LIVES, COUNTRY): [
        "which country does {X} live in ?",
        "what is the country of {X} 's home city ?",
    ],
    (WORKS, HQ): [
        "which city is {X} 's employer based in ?",
        "where is the company of {X} based ?",
    ],
    (BORN, COUNTRY): ["which country was {X} born in ?", "what is the birth country of {X} ?"],
    (HQ, COUNTRY): [
        "which country is the firm {X} based in ?",
        "what is the country of {X} 's headquarters ?",
    ],
}
SEEN_PATHS_TWOHOP = [(LIVES, COUNTRY), (WORKS, HQ)]  # person two-hop paths trained on group A only
HELDOUT_PATH = (BORN, COUNTRY)  # never asked in training


@dataclass
class World:
    people: list = field(default_factory=list)  # (first, last) canonical name tokens
    alias: dict = field(default_factory=dict)  # person -> (first, last) alias tokens
    facts: dict = field(default_factory=dict)  # (rel, subject_key) -> object token
    group_a: set = field(default_factory=set)
    unknown_train: list = field(default_factory=list)
    unknown_test: list = field(default_factory=list)


def person_key(p: int) -> tuple:
    return ("P", p)


def build_world(seed: int = WORLD_SEED) -> World:
    r = random.Random(seed)
    w = World()
    pairs = [(FIRST0 + f, LAST0 + l) for f in range(N_FIRST) for l in range(N_LAST)]
    r.shuffle(pairs)
    w.people = pairs[:N_PEOPLE]
    taken = N_PEOPLE
    for p in range(N_PEOPLE):
        if r.random() < P_ALIAS:
            w.alias[p] = pairs[taken]
            taken += 1
    w.unknown_train = pairs[taken : taken + N_UNKNOWN_TRAIN]
    taken += N_UNKNOWN_TRAIN
    w.unknown_test = pairs[taken : taken + N_UNKNOWN_TEST]
    w.group_a = set(range(N_GROUP_A))
    for c in range(N_CITY):
        w.facts[(COUNTRY, ("city", CITY0 + c))] = CTRY0 + (
            c % N_CTRY if c < 2 * N_CTRY else r.randrange(N_CTRY)
        )
    for co in range(N_CO):
        w.facts[(HQ, ("co", CO0 + co))] = CITY0 + r.randrange(N_CITY)
    for p in range(N_PEOPLE):
        w.facts[(LIVES, person_key(p))] = CITY0 + r.randrange(N_CITY)
        w.facts[(BORN, person_key(p))] = CITY0 + r.randrange(N_CITY)
        if r.random() < P_EMPLOYED:
            w.facts[(WORKS, person_key(p))] = CO0 + r.randrange(N_CO)
    return w


def obj_key(rel: int, tok: int) -> tuple:
    t = REL_SIG[rel][1]
    return (t, tok)


def subj_tokens(w: World, key: tuple) -> list[int]:
    if key[0] == "P":
        return list(w.people[key[1]])
    return [key[1]]


def resolve_path(facts: dict, key: tuple, r1: int, r2) -> tuple:
    """Exact join outside the model. Returns (answer token or None, list of (rel, subj_key, obj) hops found)."""
    hops = []
    o = facts.get((r1, key))
    if o is None:
        return None, hops
    hops.append((r1, key, o))
    if r2 is None:
        return o, hops
    k2 = obj_key(r1, o)
    if REL_SIG[r2][0] != k2[0]:
        return None, hops
    o2 = facts.get((r2, k2))
    if o2 is None:
        return None, hops
    hops.append((r2, k2, o2))
    return o2, hops


def sentence(w: World, rel: int, key: tuple, obj: int, update: bool = False) -> list[int]:
    s = subj_tokens(w, key)
    if rel == LIVES:
        body = s + (words("now lives in") if update else words("lives in")) + [obj]
    elif rel == BORN:
        body = s + words("was born in") + [obj]
    elif rel == WORKS:
        body = s + (words("now works for") if update else words("works for")) + [obj]
    elif rel == HQ:
        body = s + words("is based in") + [obj]
    else:
        body = s + words("is a city in") + [obj]
    return ([UPD] if update else []) + body + [DOT]


def alias_sentence(w: World, p: int) -> list[int]:
    return list(w.people[p]) + words("is also called") + list(w.alias[p]) + [DOT]


def all_sentences(w: World, facts: dict) -> list[tuple]:
    """(token list, fact id) for every fact and alias. Fact id = (rel, subject_key) or ('alias', p)."""
    out = [
        (sentence(w, rel, key, obj), (rel, key))
        for (rel, key), obj in sorted(facts.items(), key=lambda kv: (kv[0][0], kv[0][1]))
    ]
    out += [(alias_sentence(w, p), ("alias", p)) for p in sorted(w.alias)]
    return out


# ----------------------------------------------------------------------------- retrieval stores
class StructDB:
    """Pinned fact database: name index (canonical and alias names), relation tables, graph joins."""

    def __init__(self, w: World, facts: dict):
        t0 = time.process_time()
        self.w = w
        self.facts = dict(facts)
        self.names = {}
        for p, nm in enumerate(w.people):
            self.names[nm] = ("P", p)
        for p, nm in w.alias.items():
            self.names[nm] = ("P", p)
        for c in range(N_CITY):
            self.names[(CITY0 + c,)] = ("city", CITY0 + c)
        for c in range(N_CO):
            self.names[(CO0 + c,)] = ("co", CO0 + c)
        for c in range(N_CTRY):
            self.names[(CTRY0 + c,)] = ("ctry", CTRY0 + c)
        self.by_subject = defaultdict(list)
        for (rel, key), o in self.facts.items():
            self.by_subject[key].append(rel)
        self.build_cpu_s = time.process_time() - t0
        self.bytes = len(pickle.dumps((self.facts, self.names, dict(self.by_subject))))

    def update(self, rel: int, key: tuple, obj: int) -> None:
        if (rel, key) not in self.facts:
            self.by_subject[key].append(rel)
        self.facts[(rel, key)] = obj

    def link(self, mention: tuple):
        return self.names.get(mention)

    def record(self, rel, key, obj) -> list[int]:
        return [REC] + subj_tokens(self.w, key) + [R_TOK[rel], obj]

    def evidence(self, mention: tuple, r1: int, r2, k: int, rng: random.Random) -> list[int]:
        key = self.link(mention)
        if key is None:
            return [REC, NOREC]
        ans, hops = resolve_path(self.facts, key, r1, r2)
        recs = [self.record(*h) for h in hops]
        if ans is None:
            recs.append([REC, NOREC])
        extra = [rel for rel in sorted(self.by_subject.get(key, [])) if rel != r1]
        rng.shuffle(extra)
        for rel in extra:
            if len(recs) >= k:
                break
            recs.append(self.record(rel, key, self.facts[(rel, key)]))
        # Join records come first, in hop order (this is what the exact join returns); the remaining
        # budget is filled with the subject's other records in random order.
        nj = min(len(hops) + (ans is None), k)
        tail = recs[nj:k]
        rng.shuffle(tail)
        recs = recs[:nj] + tail
        return [t for rr in recs for t in rr]


class TextStore:
    """Ordinary lexical retrieval (BM25, k1=1.2, b=0.75) over the same facts written as sentences."""

    def __init__(self, w: World, facts: dict):
        t0 = time.process_time()
        self.w = w
        self.docs = {}
        for toks, fid in all_sentences(w, facts):
            self.docs[fid] = toks
        self._index()
        self.build_cpu_s = time.process_time() - t0
        self.bytes = len(pickle.dumps((self.docs, dict(self.post))))

    def _index(self):
        self.post = defaultdict(list)
        self.dl = {}
        for fid, toks in self.docs.items():
            tf = Counter(
                t for t in toks if t >= FIRST0
            )  # content tokens only (names, places, firms)
            tf.update(t for t in toks if 540 <= t < 600)  # and words
            self.dl[fid] = sum(tf.values())
            for t, c in tf.items():
                self.post[t].append((fid, c))
        self.N = len(self.docs)
        self.avgdl = sum(self.dl.values()) / self.N

    def update(self, rel: int, key: tuple, obj: int) -> None:
        self.docs[(rel, key)] = sentence(self.w, rel, key, obj)
        self._index()

    def search(self, query: list[int], k: int) -> list:
        sc = defaultdict(float)
        for t in set(query):
            pl = self.post.get(t)
            if not pl:
                continue
            idf = math.log(1 + (self.N - len(pl) + 0.5) / (len(pl) + 0.5))
            for fid, c in pl:
                sc[fid] += idf * c * 2.2 / (c + 1.2 * (0.25 + 0.75 * self.dl[fid] / self.avgdl))
        top = sorted(sc.items(), key=lambda kv: (-kv[1], str(kv[0])))[:k]
        return [fid for fid, _ in top]

    def evidence(self, question: list[int], k: int) -> list[int]:
        return [t for fid in self.search(question, k) for t in self.docs[fid]]


# ----------------------------------------------------------------------------- episodes
@dataclass
class QA:
    subj: tuple  # subject key, or ("U", (first,last)) for an unknown person
    mention: tuple  # tokens used in the question to name the subject
    path: tuple  # (r1, r2 or None)
    answer: int  # answer token or ABSTAIN
    q_tokens: list  # question tokens (between Q and QEND)
    ptr: int  # index in q_tokens of the subject mention's first token
    stale: int | None = None  # the pre-update answer for changed-fact items
    tag: str = ""


def make_question(
    w: World,
    rng: random.Random,
    subj: tuple,
    path: tuple,
    facts: dict,
    use_alias=None,
    distractor=None,
) -> QA:
    if subj[0] == "U":
        mention = subj[1]
    elif subj[0] == "P":
        p = subj[1]
        if use_alias is None:
            use_alias = p in w.alias and rng.random() < 0.3
        mention = w.alias[p] if (use_alias and p in w.alias) else w.people[p]
    else:
        mention = (subj[1],)
    tpl = rng.choice(TEMPLATES[path])
    pre, post = tpl.split("{X}")
    q = words(pre.strip()) if pre.strip() else []
    ptr = len(q)
    q += list(mention) + (words(post.strip()) if post.strip() else [])
    if distractor is None:
        distractor = rng.random() < 0.3
    if distractor:
        other = w.people[rng.randrange(N_PEOPLE)]
        if rng.random() < 0.5:
            pre_d = list(other) + words("asks :")
            q = pre_d + q
            ptr += len(pre_d)
        else:
            q = q + words("asked by") + list(other)
    if subj[0] == "U":
        ans = ABSTAIN
    else:
        a, _ = resolve_path(facts, subj, path[0], path[1])
        ans = ABSTAIN if a is None else a
    return QA(subj, tuple(mention), path, ans, q, ptr)


def fact_doc(w: World, rng: random.Random, facts: dict, n: int) -> list[int]:
    """A short document of n true facts (and aliases), the parametric arms' only source of knowledge."""
    keys = list(facts.keys())
    out = [DOCSEP]
    for _ in range(n):
        if w.alias and rng.random() < 0.06:
            p = rng.choice(list(w.alias))
            out += alias_sentence(w, p)
        else:
            rel, key = keys[rng.randrange(len(keys))]
            out += sentence(w, rel, key, facts[(rel, key)])
    return out


ARMS = {
    "plain": dict(memory=False, retrieval=None),
    "memory": dict(memory=True, retrieval=None),
    "struct": dict(memory=False, retrieval="struct"),
    "both": dict(memory=True, retrieval="struct"),
    "text": dict(memory=False, retrieval="text"),
}
EVIDENCE_K = 4


def qa_tokens(qa: QA, evidence: list[int]) -> tuple[list[int], int, int, int]:
    """[Q] q [QEND] [EVID] evidence [EVEND] [ANS] answer [DOT]. Returns tokens, offset of q, QEND index,
    index of the ANS token (whose next-token target is the answer)."""
    toks = [Q] + qa.q_tokens + [QEND, EVID] + evidence + [EVEND, ANS, qa.answer, DOT]
    qend = 1 + len(qa.q_tokens)
    return toks, 1, qend, len(toks) - 3

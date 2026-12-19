"""BCIR-LEX automata (GEN-3): alphabet partition, Thompson NFA, subset construction, minimization.

The pipeline the blueprint draws, steps 2-5, each a function here:

    regex (normal form) --thompson--> NFA --subset--> DFA --minimize--> minimal DFA
                         \\--partition: the octets every pattern treats alike, one class each

* `partition` computes the coarsest partition of the 256 octet values that every symbol set of
  every rule respects; transitions are then indexed by class, not by octet (step 5).
* `thompson` builds an explicit NFA per mode, every rule's accepting state labelled with its token
  kind; it is bounded by ``limits.nfa_states`` (the generator itself is a resource consumer --
  a grammar can ask for an exponential automaton, and the refusal is GL16's).
* `determinize` is the subset construction over classes. A DFA state accepts the LOWEST token kind
  among its NFA states: the earlier declaration wins a tie of equal length (GL3).
  ``limits.dfa_states`` bounds it.
* `minimize` is Moore's partition refinement from the initial partition *by accepted kind*, so it
  preserves which token is recognised, not only whether a string is accepted (a minimization that
  merged an IF state with an ID state would accept the same strings and tokenize them wrongly).
* `equivalent` decides whether two DFAs recognise the same labelled language, exactly, by a product
  walk: the independent check GL15 asks of any transformation of an automaton.
* `backup` bounds how far a longest-match scanner can read past its last accept before it must
  back up: a bound k makes the scanner linear (each byte is read at most k+1 times); no bound
  means a grammar on which some input costs O(n * token_bytes) (GL10).

State 0 of every DFA here is the dead state: non-accepting, every transition to itself.
"""

from __future__ import annotations

from dataclasses import dataclass

from . import gir, regex

DEAD = 0


class LimitError(gir.GrammarError):
    """The generator's own resource budget refused the grammar (GL16)."""

    def __init__(self, message: str) -> None:
        super().__init__("GL16", message)


# --- step 5: the alphabet partition ----------------------------------------------------------


@dataclass(frozen=True)
class Partition:
    classes: tuple  # class id of each octet value, 256 entries
    members: tuple  # mask of octets in each class, by class id

    @property
    def count(self) -> int:
        return len(self.members)

    def representative(self, cls: int) -> int:
        m = self.members[cls]
        return (m & -m).bit_length() - 1


def partition(masks: list[int]) -> Partition:
    """The coarsest partition of 0..255 refined by every mask; class ids follow each class's
    lowest octet, so the numbering is canonical."""
    blocks = [(1 << 256) - 1]
    for m in sorted(set(masks)):
        nxt = []
        for b in blocks:
            inside, outside = b & m, b & ~m
            if inside and outside:
                nxt.extend((inside, outside))
            else:
                nxt.append(b)
        blocks = nxt
    blocks.sort(key=lambda b: (b & -b).bit_length())
    classes = [0] * 256
    for cid, b in enumerate(blocks):
        while b:
            low = b & -b
            classes[low.bit_length() - 1] = cid
            b ^= low
    return Partition(tuple(classes), tuple(blocks))


# --- step 2: Thompson's construction ---------------------------------------------------------


@dataclass
class Nfa:
    eps: list  # state -> list of states
    edges: list  # state -> list of (mask, state)
    accept: dict  # state -> token kind
    start: int

    @property
    def size(self) -> int:
        return len(self.eps)


class _Builder:
    def __init__(self, limit: int):
        self.eps: list[list[int]] = []
        self.edges: list[list[tuple[int, int]]] = []
        self.limit = limit

    def state(self) -> int:
        if len(self.eps) >= self.limit:
            raise LimitError("the NFAs need more states than limits.nfa_states")
        self.eps.append([])
        self.edges.append([])
        return len(self.eps) - 1

    def build(self, node: regex.Node) -> tuple[int, int]:
        """(entry, exit) of a fragment for ``node``; depth is bounded by regex.MAX_TREE_DEPTH."""
        if isinstance(node, regex.Sym):
            s, t = self.state(), self.state()
            self.edges[s].append((node.mask, t))
            return s, t
        if isinstance(node, regex.Eps):
            s = self.state()
            return s, s
        if isinstance(node, regex.Cat):
            entry, exit_ = self.build(node.items[0])
            for item in node.items[1:]:
                s, t = self.build(item)
                self.eps[exit_].append(s)
                exit_ = t
            return entry, exit_
        if isinstance(node, regex.Alt):
            s, t = self.state(), self.state()
            for item in node.items:
                a, b = self.build(item)
                self.eps[s].append(a)
                self.eps[b].append(t)
            return s, t
        # Rep: `lo` mandatory copies, then either a star or (hi - lo) optional copies
        entry = exit_ = self.state()
        for _ in range(node.lo):
            a, b = self.build(node.item)
            self.eps[exit_].append(a)
            exit_ = b
        if node.hi is None:
            a, b = self.build(node.item)
            t = self.state()
            self.eps[exit_].extend((a, t))
            self.eps[b].extend((a, t))
            return entry, t
        t = self.state()
        for _ in range(node.hi - node.lo):
            a, b = self.build(node.item)
            self.eps[exit_].extend((a, t))
            exit_ = b
        self.eps[exit_].append(t)
        return entry, t


def thompson(rules: list[gir.TokenRule], limit: int) -> Nfa:
    """One NFA for one mode's rules: a fresh start with an ε-edge to every rule."""
    b = _Builder(limit)
    start = b.state()
    accept: dict[int, int] = {}
    for rule in rules:
        s, t = b.build(rule.pattern)
        b.eps[start].append(s)
        accept[t] = rule.kind
    return Nfa(b.eps, b.edges, accept, start)


# --- steps 3-4: determinization and minimization ---------------------------------------------


@dataclass(frozen=True)
class ModeDfa:
    """One mode's DFA over class ids: ``trans[state][class]``; state 0 dead, state 1 the start."""

    trans: tuple  # tuple of tuples
    accept: tuple  # token kind per state, 0 = none

    @property
    def size(self) -> int:
        return len(self.trans)


def _closure(nfa: Nfa, states) -> frozenset:
    seen = set(states)
    stack = list(states)
    while stack:
        s = stack.pop()
        for t in nfa.eps[s]:
            if t not in seen:
                seen.add(t)
                stack.append(t)
    return frozenset(seen)


def determinize(nfa: Nfa, part: Partition, limit: int) -> tuple[ModeDfa, dict[int, set]]:
    """The subset construction. Returns the DFA (states numbered in discovery order, dead first)
    and, for each DFA state, the set of token kinds its NFA states accept -- the evidence a
    shadowed rule is reported with."""
    # each NFA edge's mask as the class ids it covers (the partition refines every mask)
    edge_classes = [
        [
            (tuple(c for c in range(part.count) if mask >> part.representative(c) & 1), dst)
            for mask, dst in edges
        ]
        for edges in nfa.edges
    ]
    dead: frozenset = frozenset()
    start = _closure(nfa, [nfa.start])
    index: dict[frozenset, int] = {dead: DEAD, start: 1}
    order = [dead, start]
    trans: list[list[int]] = [[DEAD] * part.count]
    kinds: dict[int, set] = {DEAD: set()}
    i = 1
    while i < len(order):
        current = order[i]
        moves: dict[int, set] = {}
        for s in current:
            for classes, dst in edge_classes[s]:
                for c in classes:
                    moves.setdefault(c, set()).add(dst)
        row = [DEAD] * part.count
        for c in range(part.count):
            if c not in moves:
                continue
            target = _closure(nfa, moves[c])
            if target not in index:
                if len(order) >= limit:
                    raise LimitError(f"the DFA needs more than limits.dfa_states = {limit} states")
                index[target] = len(order)
                order.append(target)
            row[c] = index[target]
        trans.append(row)
        kinds[i] = {nfa.accept[s] for s in current if s in nfa.accept}
        i += 1
    accept = tuple(min(kinds[k]) if kinds[k] else 0 for k in range(len(order)))
    return ModeDfa(tuple(tuple(r) for r in trans), accept), kinds


def _canonical(trans: list, accept: list, start: int, classes: int) -> ModeDfa:
    """Renumber: 0 dead, 1 start, the rest breadth-first over classes in order."""
    dead_old = next(
        s for s in range(len(trans)) if accept[s] == 0 and all(t == s for t in trans[s])
    )
    order = [dead_old, start]
    seen = {dead_old: 0, start: 1}
    i = 1
    while i < len(order):
        for c in range(classes):
            t = trans[order[i]][c]
            if t not in seen:
                seen[t] = len(order)
                order.append(t)
        i += 1
    return ModeDfa(
        tuple(tuple(seen[trans[s][c]] for c in range(classes)) for s in order),
        tuple(accept[s] for s in order),
    )


def minimize(dfa: ModeDfa) -> ModeDfa:
    """Moore's refinement from the partition by accepted kind; canonical numbering after. States
    from which no accept is reachable are equivalent to the dead state and merge into it."""
    n, k = dfa.size, len(dfa.trans[0])
    block = list(dfa.accept)
    while True:
        sigs: dict[tuple, int] = {}
        nxt = []
        for s in range(n):
            sig = (block[s],) + tuple(block[t] for t in dfa.trans[s])
            nxt.append(sigs.setdefault(sig, len(sigs)))
        if len(sigs) == len(set(block)):
            block = nxt
            break
        block = nxt
    reps: dict[int, int] = {}
    for s in range(n):
        reps.setdefault(block[s], s)
    trans = {b: [block[t] for t in dfa.trans[s]] for b, s in reps.items()}
    accept = {b: dfa.accept[s] for b, s in reps.items()}
    ids = sorted(trans)
    remap = {b: i for i, b in enumerate(ids)}
    return _canonical(
        [[remap[t] for t in trans[b]] for b in ids],
        [accept[b] for b in ids],
        remap[block[1]],
        k,
    )


def equivalent(a: ModeDfa, pa: Partition, b: ModeDfa, pb: Partition) -> bool:
    """Do two DFAs accept the same strings with the same token kinds? Exact (a product walk
    over the octet pairs that distinguish their classes)."""
    pairs = sorted({(pa.classes[o], pb.classes[o]) for o in range(256)})
    seen = {(1, 1)}
    stack = [(1, 1)]
    while stack:
        x, y = stack.pop()
        if a.accept[x] != b.accept[y]:
            return False
        for ca, cb in pairs:
            nxt = (a.trans[x][ca], b.trans[y][cb])
            if nxt not in seen:
                seen.add(nxt)
                stack.append(nxt)
    return True


def backup(dfa: ModeDfa) -> int | None:
    """The most bytes a longest-match scan can read past its last accept before it must back up,
    or None when that is unbounded (a cycle of non-accepting live states reachable from an
    accepting one). Zero means the scanner never backs up."""
    n = dfa.size
    live = [False] * n  # can reach an accepting state
    rev: list[list[int]] = [[] for _ in range(n)]
    for s in range(n):
        for t in set(dfa.trans[s]):
            rev[t].append(s)
    stack = [s for s in range(n) if dfa.accept[s]]
    for s in stack:
        live[s] = True
    while stack:
        t = stack.pop()
        for s in rev[t]:
            if not live[s]:
                live[s] = True
                stack.append(s)
    pending = [s for s in range(n) if live[s] and not dfa.accept[s]]  # the backup region
    region = set(pending)
    entries = {t for s in range(n) if dfa.accept[s] for t in dfa.trans[s] if t in region}
    # longest path (in states) from each entry within the region; a cycle reachable -> None
    memo: dict[int, int] = {}
    on_path: set[int] = set()
    for root in sorted(entries):
        if root in memo:
            continue
        stack2: list[tuple[int, int]] = [(root, 0)]
        while stack2:
            s, i = stack2.pop()
            succ = sorted({t for t in dfa.trans[s] if t in region})
            if i == 0:
                if s in on_path:
                    return None
                on_path.add(s)
            if i < len(succ):
                stack2.append((s, i + 1))
                t = succ[i]
                if t in on_path:
                    return None
                if t not in memo:
                    stack2.append((t, 0))
                continue
            memo[s] = 1 + max((memo[t] for t in succ), default=0)
            on_path.discard(s)
    return max((memo[e] for e in entries), default=0)


# --- the whole lexer -------------------------------------------------------------------------


@dataclass(frozen=True)
class Automaton:
    """Every mode's minimal DFA over one shared partition, joined into one state space: state 0
    is the shared dead state and ``starts[m]`` is mode m's start."""

    partition: Partition
    modes: tuple
    starts: tuple
    trans: tuple  # [state][class]
    accept: tuple  # [state] -> token kind or 0
    backup: tuple  # per mode: int or None
    nfa_states: int
    subset_states: int

    @property
    def states(self) -> int:
        return len(self.trans)

    @property
    def max_backup(self) -> int | None:
        return None if any(b is None for b in self.backup) else max(self.backup, default=0)

    def mode_dfa(self, mode: int) -> ModeDfa:
        """Mode ``mode``'s states renumbered back to the 0-dead/1-start form."""
        start = self.starts[mode]
        return _canonical(
            [list(r) for r in self.trans], list(self.accept), start, self.partition.count
        )


def compile_lexer(g: gir.Grammar) -> Automaton:
    """GEN-3 for a whole grammar. Refuses a rule no input can ever produce (GL3: every string it
    matches is claimed by an earlier rule of the same mode) and, under ``target { backup =
    bounded; }``, an unbounded backup (GL10)."""
    all_masks = [m for t in g.tokens for m in regex.masks(t.pattern)]
    part = partition(all_masks + [g.alphabet])
    limits = g.limits
    trans: list[tuple] = [tuple([DEAD] * part.count)]
    accept: list[int] = [0]
    starts: list[int] = []
    backups: list[int | None] = []
    nfa_total = subset_total = 0
    for mode in g.modes:
        rules = [t for t in g.tokens if t.mode == mode]
        nfa = thompson(rules, limits["nfa_states"] - nfa_total)
        nfa_total += nfa.size
        raw, kinds = determinize(nfa, part, limits["dfa_states"])
        subset_total += raw.size
        labelled = set(raw.accept)
        for rule in rules:
            if rule.kind not in labelled:
                winners = sorted({min(ks) for ks in kinds.values() if rule.kind in ks})
                names = ", ".join(g.tokens[w - 1].name for w in winners)
                raise gir.GrammarError(
                    "GL3",
                    f"token `{rule.name}` is never produced: every string it matches is claimed by {names}",
                    rule.line,
                )
        dfa = minimize(raw)
        if not equivalent(raw, part, dfa, part):  # pragma: no cover - the minimizer's own witness
            raise gir.GrammarError("GL15", f"mode {mode}: minimization changed the language")
        bound = backup(dfa)
        if bound is None and g.target.get("backup") == "bounded":
            raise gir.GrammarError(
                "GL10",
                f"mode {mode}: a longest-match scan can back up without bound (target backup = bounded)",
            )
        backups.append(bound)
        offset = len(trans) - 1  # the dead state is shared
        starts.append(1 + offset)
        for s in range(1, dfa.size):
            trans.append(tuple(DEAD if t == DEAD else t + offset for t in dfa.trans[s]))
            accept.append(dfa.accept[s])
        if len(trans) > limits["dfa_states"]:
            raise LimitError(
                f"the lexer needs more than limits.dfa_states = {limits['dfa_states']} states"
            )
    return Automaton(
        part,
        g.modes,
        tuple(starts),
        tuple(trans),
        tuple(accept),
        tuple(backups),
        nfa_total,
        subset_total,
    )

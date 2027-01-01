"""UAX #9 through L2 for one unwrapped paragraph, in logical scalar coordinates."""

from __future__ import annotations

from typing import NamedTuple

ISOLATE = {"RLI", "LRI", "FSI"}
REMOVE = {"RLE", "LRE", "RLO", "LRO", "PDF", "BN"}
SPACE = ISOLATE | {"PDI", "WS"}
NEUTRAL = SPACE | {"B", "S", "ON"}
LIMIT = 4096


class Order(NamedTuple):
    base: int
    levels: tuple[int | None, ...]
    indices: tuple[int, ...]


def _parity(level):
    return "R" if level & 1 else "L"


def _isolation(types):
    # BD9 and P2. Find the first strong in each scope in one pass, excluding nested text.
    stack = [-1]
    matches = {}
    strong = {}
    for i, kind in enumerate(types):
        if kind in ISOLATE:
            stack.append(i)
        elif kind == "PDI" and len(stack) > 1:
            matches[stack.pop()] = i
        elif kind in ("L", "R", "AL"):
            strong.setdefault(stack[-1], int(kind != "L"))
    return matches, strong


def _explicit(original, types, base, strong):
    # X1-X9. Retain a slot for removed controls so indexes always refer to input.
    levels = [None] * len(types)
    stack = [(base, None, False)]
    excess_isolates = excess_embeddings = isolates = 0
    for i, kind in enumerate(original):
        level, override, _ = stack[-1]
        if kind in ISOLATE or kind in ("LRE", "RLE", "LRO", "RLO"):
            isolate = kind in ISOLATE
            if isolate:
                levels[i] = level
                types[i] = override or kind
            rtl = strong.get(i, 0) if kind == "FSI" else kind.startswith("R")
            new = level + (1 if level % 2 != rtl else 2)
            if new <= 125 and not (excess_isolates or excess_embeddings):
                stack.append((new, kind[0] if kind in ("RLO", "LRO") else None, isolate))
                isolates += isolate
            elif isolate:
                excess_isolates += 1
            elif not excess_isolates:
                excess_embeddings += 1
        elif kind == "PDI":
            if excess_isolates:
                excess_isolates -= 1
            elif isolates:
                excess_embeddings = 0
                while not stack.pop()[2]:
                    pass
                isolates -= 1
            levels[i], override, _ = stack[-1]
            types[i] = override or kind
        elif kind == "PDF":
            if not excess_isolates:
                if excess_embeddings:
                    excess_embeddings -= 1
                elif len(stack) > 1 and not stack[-1][2]:
                    stack.pop()
        elif kind == "B":
            levels[i] = base
        elif kind != "BN":
            levels[i] = level
            types[i] = override or kind
    return levels


def _sequences(kept, original, explicit, base, matches):
    # BD13, X10. A matched isolate resumes the enclosing run at its PDI.
    # Derive sos/eos from explicit levels even after resolving adjacent sequences.
    positions = {i: pos for pos, i in enumerate(kept)}
    resume = set(matches.values())
    for start, first in enumerate(kept):
        level = explicit[first]
        if first in resume or (start and explicit[kept[start - 1]] == level):
            continue
        seq = []
        p = start
        while p < len(kept) and explicit[kept[p]] == level:
            i = kept[p]
            seq.append(i)
            p = positions[matches[i]] if i in matches else p + 1
        prev = explicit[kept[start - 1]] if start else base
        after = base if p == len(kept) or original[seq[-1]] in ISOLATE else explicit[kept[p]]
        yield seq, _parity(max(level, prev)), _parity(max(level, after))


def _weak(t, sos, eos):
    # W1-W3
    prev = strong = sos
    for i, kind in enumerate(t):
        if kind == "NSM":
            kind = "ON" if prev in ISOLATE or prev == "PDI" else prev
        prev = kind
        if kind in ("L", "R", "AL"):
            strong = kind
        if kind == "EN" and strong == "AL":
            kind = "AN"
        t[i] = "R" if kind == "AL" else kind
    # W4-W6
    for i in range(1, len(t) - 1):
        a, b, c = t[i - 1 : i + 2]
        if a == c and ((b == "ES" and a == "EN") or (b == "CS" and a in ("AN", "EN"))):
            t[i] = a
    i = 0
    while i < len(t):
        if t[i] == "ET":
            start = i
            while i < len(t) and t[i] == "ET":
                i += 1
            sides = (t[start - 1] if start else sos, t[i] if i < len(t) else eos)
            t[start:i] = ["EN" if "EN" in sides else "ON"] * (i - start)
        else:
            if t[i] in ("ES", "CS"):
                t[i] = "ON"
            i += 1
    # W7
    strong = sos
    for i, kind in enumerate(t):
        if kind in ("L", "R"):
            strong = kind
        elif kind == "EN" and strong == "L":
            t[i] = "L"


def _pairs(t, seq, points, brackets):
    # BD16. The two canonically equivalent closing angle brackets match either opener.
    stack = []
    pairs = []
    for i, pos in enumerate(seq):
        cp = points[pos]
        if t[i] != "ON" or cp not in brackets:
            continue
        partner, opening = brackets[cp]
        if opening:
            if len(stack) == 63:
                break
            stack.append((i, 0x3009 if partner == 0x232A else partner))
        else:
            for j in range(len(stack) - 1, -1, -1):
                if stack[j][1] == (0x3009 if cp == 0x232A else cp):
                    pairs.append((stack[j][0], i))
                    del stack[j:]
                    break
    return sorted(pairs)


def _strong(kind):
    return "R" if kind in ("EN", "AN") else kind


def _brackets(t, seq, original, points, brackets, sos, direction):
    # N0. Process in opening order, including directions set by already resolved pairs.
    for a, b in _pairs(t, seq, points, brackets):
        inside = {_strong(x) for x in t[a + 1 : b]}
        if direction in inside:
            chosen = direction
        elif inside.intersection(("L", "R")):
            chosen = sos
            for i in range(a - 1, -1, -1):
                if t[i] not in NEUTRAL:
                    chosen = _strong(t[i])
                    break
        else:
            continue
        for i in (a, b):
            t[i] = chosen
            i += 1
            while i < len(t) and original[seq[i]] == "NSM":
                t[i] = chosen
                i += 1


def _implicit(t, seq, sos, eos, levels):
    # N1-N2 and I1-I2
    level = levels[seq[0]]
    start = 0
    before = sos
    for i, kind in enumerate([*t, eos]):
        if kind in NEUTRAL:
            continue
        after = _strong(kind)
        if start < i:
            t[start:i] = [before if before == after else _parity(level)] * (i - start)
        start, before = i + 1, after
    for i, kind in zip(seq, t, strict=True):
        if level & 1:
            levels[i] = level + int(kind != "R")
        elif kind != "L":
            levels[i] = level + (1 if kind == "R" else 2)


def _line(original, levels, indices, base):
    # L1 resets separators and trailing whitespace. L2 reverses maximal spans.
    reset = True
    for i in reversed(indices):
        if original[i] in ("B", "S"):
            reset = True
        elif original[i] not in SPACE:
            reset = False
        if reset:
            levels[i] = base
    high = max((levels[i] for i in indices), default=0)
    low = min((levels[i] for i in indices if levels[i] & 1), default=high + 1)
    for level in range(high, low - 1, -1):
        start = 0
        for i, pos in enumerate(indices):
            if levels[pos] < level:
                if i > start:
                    indices[start:i] = indices[start:i][::-1]
                start = i + 1
        indices[start:] = indices[start:][::-1]


def resolve(original, base=None, *, points=(), brackets=None):
    """Resolve one line. None selects P2/P3, 0 or 1 forces the paragraph level."""
    if len(original) > LIMIT or "B" in original[:-1]:
        raise ValueError("expected one bounded paragraph")
    if base is not None and (type(base) is not int or base not in (0, 1)):
        raise ValueError("expected first-strong, LTR or RTL")
    matches, strong = _isolation(original)
    if base is None:
        base = strong.get(-1, 0)
    types = list(original)
    levels = _explicit(original, types, base, strong)
    kept = [i for i, level in enumerate(levels) if level is not None]
    for seq, sos, eos in _sequences(kept, original, tuple(levels), base, matches):
        t = [types[i] for i in seq]
        _weak(t, sos, eos)
        if brackets:
            _brackets(t, seq, original, points, brackets, sos, _parity(levels[seq[0]]))
        _implicit(t, seq, sos, eos, levels)
    _line(original, levels, kept, base)
    return Order(base, tuple(levels), tuple(kept))

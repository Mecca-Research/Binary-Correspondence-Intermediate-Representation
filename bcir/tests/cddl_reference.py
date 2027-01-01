"""What `test_cddl` holds CDDL's reader and its validator to.

`FirstMatch` reads a text by an ABNF grammar as a parsing expression grammar reads it: a choice takes the first
alternative that matches, a repetition all there is, and neither is asked again. The grammar is the RFC's own text.

The rest is RFC 8610's matching of groups written down as it reads.

`bcir.formats.cddl` follows one way through a group at a time, with a list of what else can be tried,
pointers into the members and a log of what to put back. Here a group maps a state to all states that
it can lead to, by plain recursion and without a thought for time. A state of an array is the number of
elements that are taken; one of a map is the members that are left, and which entry's cut holds each of
them (§3.5.4). The two share the parser and what they were read from, and no line of the matching. Of
types it knows those that the texts drawn here use: integers, text, their literals and ranges, arrays,
maps, choices and names.

`schema(r, of_map)` draws texts whose entries overlap in the ways that make a difference (a wildcard
before or behind a key, occurrences within occurrences, choices whose alternatives begin alike, groups
that lead back to themselves), `Drawn(reference, r).item()` an item that such a text allows, or nearly,
and `items(r, of_map)` one that knows nothing of the text.
"""

from __future__ import annotations

from bcir.formats import cbor as B
from bcir.formats import cddl as D
from bcir.frontends.abnf import reader as A

_NONE: dict = {}
_PRELUDE = {r.name: r for r in D.parse(D.PRELUDE)}


class FirstMatch:
    """Of the rules in `longest` a choice takes the alternative that goes furthest."""

    def __init__(self, grammar, longest=()):
        self.grammar = grammar
        self.longest = {id(grammar.lookup(name)[1]) for name in longest}

    def takes(self, root: str, text: str) -> bool:
        self.text, self.known = text, {}
        return self.end(self.grammar, A.Ref(root, root), 0) == len(text)

    def end(self, owner, node, i: int):
        """Where a node of the grammar ends that begins at i, or None."""
        kind = type(node)
        if kind is A.Ref:
            owner, body = owner.lookup(node.name)
            key = (id(body), i)
            if key not in self.known:
                self.known[key] = self.end(owner, body, i)
            return self.known[key]
        if kind is A.Group:
            return self.end(owner, node.item, i)
        if kind is A.Alt:
            ends = (self.end(owner, one, i) for one in node.items)
            ends = (e for e in ends if e is not None)
            return max(ends, default=None) if id(node) in self.longest else next(ends, None)
        if kind is A.Cat:
            for one in node.items:
                i = self.end(owner, one, i)
                if i is None:
                    return None
            return i
        if kind is A.Rep:
            count = 0
            while node.max is None or count < node.max:
                e = self.end(owner, node.item, i)
                if e is None or e == i:
                    return i if e == i or count >= node.min else None
                i, count = e, count + 1
            return i
        if kind is A.Str:
            there = self.text[i : i + len(node.text)]
            same = there == node.text if node.sensitive else there.lower() == node.text.lower()
            return i + len(node.text) if same else None
        if kind is A.Num:
            there = tuple(map(ord, self.text[i : i + len(node.values)]))
            return i + len(there) if there == tuple(node.values) else None
        assert kind is A.Range, node
        there = self.text[i : i + 1]
        return i + 1 if there and node.lo <= ord(there) <= node.hi else None


class Reference:
    def __init__(self, text: str):
        own = D.parse(text)
        self.rules = _PRELUDE | {r.name: r for r in own}
        self.root = own[0].name
        self.active: list = []  # the groups around, and how much was taken when each began

    def validate(self, item) -> bool:
        return self.holds(D.TRef(self.root), item)

    # -- types ------------------------------------------------------------------------------------

    def holds(self, t, item) -> bool:
        if isinstance(t, D.TChoice):
            return any(self.holds(x, item) for x in t.items)
        if isinstance(t, D.TRef):
            return self.holds(self.rules[t.name].body, item)
        if isinstance(t, D.TValue):
            return type(item) is type(t.value) and item == t.value
        if isinstance(t, D.TRange):
            return type(item) is int and t.lo.value <= item <= t.hi.value
        if isinstance(t, D.TMajor):
            return (
                t.major is None
                or type(item) is {3: str}.get(t.major, int)
                and (t.major == 3 or (item >= 0) == (t.major == 0))
            )
        if isinstance(t, D.TArray):
            return isinstance(item, list) and len(item) in self.group(t.group, item, 0)[0]
        if isinstance(t, D.TMap):
            if not isinstance(item, B.CborMap):
                return False
            pairs = item.pairs
            return any(not left for left, _ in self.group(t.group, pairs, (_all(pairs), ()))[0])
        raise AssertionError(t)

    # -- groups: (the states that it can lead to, the cuts that were made on ways that led nowhere) -----

    def group(self, g, items, state):
        """Of the alternatives the first that can match; what comes after it is held to the cuts of those
        that could not."""
        mark = (id(g), id(items), state if isinstance(items, list) else len(state[0]))
        if mark in self.active:
            return [], _NONE  # it leads back to itself with nothing taken
        self.active.append(mark)
        lost: dict = {}
        ends: list = []
        for seq in g.seqs:
            ends, cuts = self.sequence(seq, items, state)
            ends = [_held(e, lost) for e in ends]
            lost = {**cuts, **lost}
            if ends:
                break
        self.active.pop()
        return ends, lost

    def sequence(self, seq, items, state):
        states, lost = [state], {}
        for e in seq:
            onward: list = []
            for s in states:
                ends, cuts = self.times(e, items, s)
                lost = {**cuts, **lost}
                if not ends:
                    lost = {**_cuts(s), **lost}
                onward += [x for x in ends if x not in onward]
            states = onward
        return states, lost

    def times(self, e, items, state):
        """An entry as often as it can be had."""
        inside = self.stands_for(e)
        if inside is None:
            one = self.elements if isinstance(items, list) else self.members
            return one(e, items, state)
        ends, lost, now = [], {}, [(state, 0)]
        while now:
            s, count = now.pop(0)
            if e.hi is not None and count == e.hi:
                ends.append(s)
                continue
            after, cuts = self.group(inside, items, s)
            if after:
                lost = {**cuts, **lost}
                # what took nothing would take nothing again, however often it is asked for
                ends += [x for x in after if _left(x) == _left(s) and x not in ends]
                more = [(x, count + 1) for x in after if _left(x) != _left(s)]
                now += [x for x in more if x not in now]
            elif count >= e.lo:
                ends.append(_held(s, cuts))
            else:
                lost = {**_cuts(s), **cuts, **lost}
        return ends, lost

    def stands_for(self, e):
        if isinstance(e, D.GParen):
            return e.group
        t = e.type
        while e.key is None and isinstance(t, D.TRef):
            body = self.rules[t.name].body
            if isinstance(body, tuple):
                return (
                    D.GChoice(((body[1],),)) if not isinstance(body[1], D.GParen) else body[1].group
                )
            t = body
        return None

    def elements(self, e, items, at):
        count = 0
        while (e.hi is None or count < e.hi) and at < len(items) and self.holds(e.type, items[at]):
            at, count = at + 1, count + 1
        return ([at] if count >= e.lo else []), _NONE

    def members(self, e, pairs, state):
        """As many as match, whichever they are; a cut holds all with its keys, and one of them with another
        value makes the entry fail."""
        if e.key is None:
            return ([state] if e.lo == 0 else []), _NONE
        kind, of = e.key[0], e.key[1]
        cut = kind != "type" or e.key[2]
        key = of if kind == "type" else D.TValue(of)
        left, held = state
        free = [i for i in left if dict(held).get(i, id(e)) == id(e)]
        near = [i for i in free if self.holds(key, pairs[i][0])]
        fit = [i for i in near if self.holds(e.type, pairs[i][1])]
        most = len(fit) if e.hi is None else min(e.hi, len(fit))
        ends, lost = [], {}
        for taken in _some(fit, most):
            rest = [i for i in near if i not in taken] if cut else []
            cuts = {i: id(e) for i in near} if cut else {}
            if most >= e.lo and set(rest) <= set(fit):
                ends.append(_held((left - set(taken), held), cuts))
            else:
                lost = {**cuts, **lost}
        return ends, lost


def _all(pairs) -> frozenset:
    return frozenset(range(len(pairs)))


def _left(state):
    return state[0] if isinstance(state, tuple) else state


def _cuts(state) -> dict:
    return dict(state[1]) if isinstance(state, tuple) else _NONE


def _held(state, cuts: dict):
    if not cuts:
        return state
    left, held = state
    return left, tuple(sorted({**cuts, **dict(held)}.items()))


def _some(of: list, count: int) -> list:
    """All ways to take `count` of a list."""
    if count == 0:
        return [()]
    return [(x, *more) for k, x in enumerate(of) for more in _some(of[k + 1 :], count - 1)]


# --- texts and items ------------------------------------------------------------------------------

_TYPES = ("int", "tstr", "1", "2", '"x"', "any", "int / tstr", "1..2", "[g]", "{h}")
_KEYS = ('"a"', '"b"', "1", "tstr", "int", "any", '("a" / 1)', "1..2")
_TIMES = ("", "", "", "? ", "* ", "+ ", "2*3 ", "1*2 ", "0*1 ", "2* ")


def _group(r, depth: int, of_map: bool) -> str:
    alternatives = r.choice((1, 1, 1, 2, 3))
    return " // ".join(
        ", ".join(_entry(r, depth, of_map) for _ in range(r.choice((0, 1, 2, 2, 3))))
        for _ in range(alternatives)
    )


def _entry(r, depth: int, of_map: bool) -> str:
    times = r.choice(_TIMES)
    kind = r.random()
    if kind < 0.2 and depth < 3:
        return f"{times}({_group(r, depth + 1, of_map)})"
    if kind < 0.35:
        return times + ("h" if of_map else "g")
    if not of_map:
        return times + r.choice(_TYPES)
    if kind < 0.6:
        return times + r.choice(("a: ", "b: ", '"a": ', "1: ")) + r.choice(_TYPES)
    return times + r.choice(_KEYS) + r.choice((" => ", " => ", " ^ => ")) + r.choice(_TYPES)


def schema(r, of_map: bool) -> str:
    one, two = "g", "h"
    while one == "g" or two == "h":  # a name for itself stands for nothing
        one, two = _group(r, 1, False), _group(r, 1, True)
    outer = _group(r, 0, of_map)
    return (
        f"t = {'{' if of_map else '['}{outer}{'}' if of_map else ']'}\ng = ({one})\nh = ({two})\n"
    )


class Drawn:
    """Items that a text allows, or nearly: what its groups list, as often as they say, with a change now
    and then."""

    def __init__(self, reference: Reference, r):
        self.of, self.r, self.left = reference, r, 40

    def item(self):
        self.left = 40
        return self.of_type(D.TRef(self.of.root))

    def of_type(self, t):
        self.left -= 1
        if isinstance(t, D.TChoice):
            return self.of_type(self.r.choice(t.items))
        if isinstance(t, D.TRef):
            if t.name in ("int", "tstr", "any") or self.left < 0:
                return self.r.choice(
                    {"int": (1, 2, 3), "tstr": ("a", "b", "x")}.get(t.name, (1, "x"))
                )
            return self.of_type(self.of.rules[t.name].body)
        if isinstance(t, D.TValue):
            return t.value
        if isinstance(t, D.TRange):
            return self.r.choice((1, 2))
        found = [x for x in self.of_group(t.group) if self.r.random() < 0.95]
        if isinstance(t, D.TArray):
            return [x for _, x in found][:6]
        self.r.shuffle(found)
        return B.CborMap(
            tuple({k: x for k, x in found if not isinstance(k, (list, B.CborMap))}.items())[:5]
        )

    def of_group(self, g) -> list:
        out = []
        for e in self.r.choice(g.seqs):
            most = min(e.lo + 2, 9 if e.hi is None else e.hi)
            for _ in range(self.r.randint(e.lo, most)):
                self.left -= 1
                if self.left < 0:
                    return out
                inside = self.of.stands_for(e)
                if inside is not None:
                    out += self.of_group(inside)
                    continue
                key = 0
                if e.key is not None:
                    key = self.of_type(e.key[1] if e.key[0] == "type" else D.TValue(e.key[1]))
                out.append((key, self.of_type(e.type)))
        return out


def items(r, of_map: bool, depth: int = 0):
    def some():
        if depth < 1 and r.random() < 0.15:
            return items(r, r.random() < 0.5, depth + 1)
        return r.choice((1, 1, 2, 3, "x", "x", "y"))

    count = r.choice((0, 1, 1, 2, 2, 3, 4, 5))
    if not of_map:
        return [some() for _ in range(count)]
    keys = r.sample(("a", "b", "c", 1, 2, 3), count)
    return B.CborMap(tuple((k, some()) for k in keys))

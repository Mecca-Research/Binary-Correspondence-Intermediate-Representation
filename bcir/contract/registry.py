"""The contract registry (IF-11, UDSI-0): contracts by name, revision and digest; directional
compatibility; the mapping ledger.

**Compatibility is value-set inclusion.** `compatible(writer, reader)` holds exactly when every
value the writer's contract admits, the reader's admits too (docs/BCIR_UNIVERSAL_INTERFACE_ROADMAP.md
§3.2: directional, and matching type names are not evolution). When it does not hold, the verdict
carries a **witness**: a value the writer admits and the reader refuses, so an incompatibility is
shown, never asserted (unless each has more than `MAX_WITNESS` octets, characters or items in one
place: then there is none). Parts of a witness may be one object, where a type stands in it more
than once. Records match by field ID and name; a field the reader requires is one
the writer always sends; an enumeration's items by name and number; a choice's alternatives by ID
and name; bounds by containment. Recursive types are compared coinductively (a pair under
comparison is taken to hold).

**The registry** refuses a second contract under a taken name and revision unless it is the same
contract (by digest), and `evolve` admits a new revision only under its declared policy:
`backward` (the new revision reads every value the old one wrote), `forward` (the old reads the
new's) or `full` (both).

**The ledger** (`ledger`) is each provider's mapping verdict per type path: exact, validated, or
unsupported with its reason.
"""

from __future__ import annotations

from dataclasses import dataclass

from .model import (
    Bool,
    Bytes,
    Choice,
    Contract,
    ContractError,
    Enum,
    Int,
    List,
    Record,
    Ref,
    Text,
    _finite_types,
    contract_digest,
)


MAX_WITNESS = (
    1 << 20
)  # the size of a string or a list in a value that is made here, a bound of ours


@dataclass(frozen=True)
class Verdict:
    ok: bool
    path: str = ""
    reason: str = ""
    witness: object = None


def _size(n: int) -> int:
    if n > MAX_WITNESS:
        raise ContractError(f"no value of {n} octets, characters or items is made")
    return n


def minimal(c: Contract, t, finite: set | None = None, depth: int = 0, known: dict | None = None):
    """A smallest value of `t`: the integer nearest zero, empty strings, no optional field, the
    first alternative with a finite value. Finite for every contract `validate` admitted, and made
    once for each named type (`known`), however many have it within them."""
    finite = _finite_types(c) if finite is None else finite
    known = {} if known is None else known
    if depth > 256:
        raise ContractError("no minimal value within 256 levels")
    if isinstance(t, Ref) and t.name in known:
        return known[t.name]
    r = c.resolve(t)
    if isinstance(r, Int):
        v = 0 if r.lo <= 0 <= r.hi else (r.lo if r.lo > 0 else r.hi)
    elif isinstance(r, Bool):
        v = False
    elif isinstance(r, Bytes):
        v = b"\0" * _size(r.min)
    elif isinstance(r, Text):
        v = "a" * _size(r.min)
    elif isinstance(r, Enum):
        v = r.items[0][0]
    elif isinstance(r, List):
        v = [minimal(c, r.item, finite, depth + 1, known)] * _size(r.min) if r.min else []
    elif isinstance(r, Record):
        v = {
            f.name: minimal(c, f.type, finite, depth + 1, known) for f in r.fields if not f.optional
        }
    else:
        alt = next((f for f in r.alternatives if _finite_member(c, f.type, finite)), None)
        if alt is None:
            raise ContractError("no minimal value for a choice without a finite alternative")
        v = (alt.name, minimal(c, alt.type, finite, depth + 1, known))
    if isinstance(t, Ref):
        known[t.name] = v
    return v


def _finite_member(c, t, finite) -> bool:
    from .model import _finite

    return _finite(t, finite)


def compatible(writer: Contract, reader: Contract, wtype=None, rtype=None) -> Verdict:
    """Whether every value of `writer`'s type (its root by default) is a value of `reader`'s."""
    wt = writer.root_type() if wtype is None else wtype
    rt = reader.root_type() if rtype is None else rtype
    finite = _finite_types(writer)
    known: dict = {}
    assumed: set = set()

    def least(t):
        return minimal(writer, t, finite, 0, known)

    def fail(path, reason, witness):
        """`witness` makes the value: it is asked for one where there is something to show alone."""
        try:
            return Verdict(False, path, reason, witness())
        except ContractError:
            return Verdict(False, path, reason)

    def within(sub, holder):
        """The verdict on a part, its witness in its place in what holds it."""
        if sub.witness is None:
            return sub
        return fail(sub.path, sub.reason, lambda: holder(sub.witness))

    def cmp(w, r, path, depth):
        if depth > 256:
            return Verdict(True)
        key = (w.name if isinstance(w, Ref) else id(w), r.name if isinstance(r, Ref) else id(r))
        if isinstance(w, Ref) or isinstance(r, Ref):
            if key in assumed:
                return Verdict(True)
            assumed.add(key)
        w, r = writer.resolve(w), reader.resolve(r)
        if type(w) is not type(r):
            return fail(
                path,
                f"a {type(w).__name__} read as a {type(r).__name__}",
                lambda: least(w),
            )
        if isinstance(w, Int):
            if w.lo < r.lo:
                return fail(path, f"{w.lo} is below the reader's {r.lo}", lambda: w.lo)
            if w.hi > r.hi:
                return fail(path, f"{w.hi} is above the reader's {r.hi}", lambda: w.hi)
            return Verdict(True)
        if isinstance(w, Bool):
            return Verdict(True)
        if isinstance(w, (Bytes, Text)):
            fill = b"\0" if isinstance(w, Bytes) else "a"
            if w.min < r.min:
                return fail(
                    path,
                    f"{w.min} is below the reader's minimum size {r.min}",
                    lambda: fill * _size(w.min),
                )
            if w.max > r.max:
                return fail(
                    path,
                    f"{w.max} is above the reader's maximum size {r.max}",
                    lambda: fill * _size(max(w.min, r.max + 1)),
                )
            return Verdict(True)
        if isinstance(w, Enum):
            for item in w.items:
                if item not in r.items:
                    return fail(
                        path,
                        f"item {item[0]}({item[1]}) the reader does not declare",
                        lambda item=item: item[0],
                    )
            return Verdict(True)
        if isinstance(w, List):
            if w.min < r.min:
                return fail(path, f"{w.min} items, below the reader's {r.min}", lambda: least(w))
            if w.max > r.max:
                return fail(
                    path,
                    f"{w.max} items, above the reader's {r.max}",
                    lambda: [least(w.item)] * _size(max(w.min, r.max + 1)),
                )
            if w.max == 0:
                return Verdict(True)
            sub = cmp(w.item, r.item, path + "[]", depth + 1)
            if not sub.ok:
                return within(sub, lambda x: [x] + (least(w)[1:] if w.min else []))
            return Verdict(True)
        if isinstance(w, Record):
            rfields = {f.id: f for f in r.fields}
            wids = {f.id for f in w.fields}

            def holding(name, value):
                return {**least(w), name: value}

            for f in w.fields:
                g = rfields.get(f.id)
                fp = f"{path}.{f.name}"
                if g is None or g.name != f.name:
                    return fail(
                        fp,
                        f"field {f.id} {f.name} the reader does not declare",
                        lambda f=f: holding(f.name, least(f.type)),
                    )
                if f.optional and not g.optional:
                    return fail(fp, "an optional field the reader requires", lambda: least(w))
                sub = cmp(f.type, g.type, fp, depth + 1)
                if not sub.ok:
                    return within(sub, lambda x, f=f: holding(f.name, x))
            for g in r.fields:
                if g.id not in wids and not g.optional:
                    return fail(
                        f"{path}.{g.name}",
                        "a field the reader requires and the writer never sends",
                        lambda: least(w),
                    )
            return Verdict(True)
        if isinstance(w, Choice):
            ralts = {f.id: f for f in r.alternatives}
            for f in w.alternatives:
                if not _finite_member(writer, f.type, finite):
                    continue
                g = ralts.get(f.id)
                fp = f"{path}.{f.name}"
                if g is None or g.name != f.name:
                    return fail(
                        fp,
                        f"alternative {f.id} {f.name} the reader does not declare",
                        lambda f=f: (f.name, least(f.type)),
                    )
                sub = cmp(f.type, g.type, fp, depth + 1)
                if not sub.ok:
                    return within(sub, lambda x, f=f: (f.name, x))
            return Verdict(True)
        return Verdict(False, path, f"no comparison for {type(w).__name__}")

    return cmp(wt, rt, "$", 0)


POLICIES = ("backward", "forward", "full")


class Registry:
    def __init__(self):
        self._by_key: dict = {}
        self._by_digest: dict = {}

    def add(self, c: Contract) -> str:
        d = contract_digest(c)
        key = (c.name, c.revision)
        if key in self._by_key and contract_digest(self._by_key[key]) != d:
            raise ContractError(f"{c.name} revision {c.revision} is taken by another contract")
        self._by_key[key] = c
        self._by_digest[d] = c
        return d

    def get(self, name: str, revision: int) -> Contract:
        if (name, revision) not in self._by_key:
            raise ContractError(f"no contract {name} revision {revision}")
        return self._by_key[(name, revision)]

    def by_digest(self, digest: str) -> Contract:
        if digest not in self._by_digest:
            raise ContractError(f"no contract with digest {digest}")
        return self._by_digest[digest]

    def evolve(self, new: Contract, policy: str = "backward") -> str:
        """Admit `new` as a later revision of a registered contract, under `policy`."""
        if policy not in POLICIES:
            raise ContractError(f"policy {policy!r} is none of {', '.join(POLICIES)}")
        older = [c for (n, r), c in self._by_key.items() if n == new.name and r < new.revision]
        if not older:
            raise ContractError(f"{new.name}: no earlier revision to evolve from")
        old = max(older, key=lambda c: c.revision)
        checks = {
            "backward": [(old, new)],
            "forward": [(new, old)],
            "full": [(old, new), (new, old)],
        }[policy]
        for w, r in checks:
            v = compatible(w, r)
            if not v.ok:
                raise ContractError(
                    f"{new.name} revision {new.revision} breaks {policy} compatibility at {v.path}: {v.reason}"
                )
        return self.add(new)


def ledger(c: Contract, providers) -> dict:
    """Each provider's mapping verdicts for the contract, per type path."""
    from .providers import Unsupported

    out = {}
    for p in providers:
        try:
            out[p.name] = p.ledger(c)
        except Unsupported as exc:
            out[p.name] = {"$": f"unsupported: {exc}"}
    return out

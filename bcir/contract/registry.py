"""The contract registry (IF-11, UDSI-0): contracts by name, revision and digest; directional
compatibility; the mapping ledger.

**Compatibility is value-set inclusion.** `compatible(writer, reader)` holds exactly when every
value the writer's contract admits, the reader's admits too (docs/BCIR_UNIVERSAL_INTERFACE_ROADMAP.md
§3.2: directional, and matching type names are not evolution). When it does not hold, the verdict
carries a **witness**: a value the writer admits and the reader refuses, so an incompatibility is
shown, never asserted. Records match by field ID and name; a field the reader requires is one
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
    check,
    contract_digest,
)


@dataclass(frozen=True)
class Verdict:
    ok: bool
    path: str = ""
    reason: str = ""
    witness: object = None


def minimal(c: Contract, t, finite: set | None = None, depth: int = 0):
    """A smallest value of `t`: the integer nearest zero, empty strings, no optional field, the
    first alternative with a finite value. Finite for every contract `validate` admitted."""
    finite = _finite_types(c) if finite is None else finite
    if depth > 256:
        raise ContractError("no minimal value within 256 levels")
    r = c.resolve(t)
    if isinstance(r, Int):
        return 0 if r.lo <= 0 <= r.hi else (r.lo if r.lo > 0 else r.hi)
    if isinstance(r, Bool):
        return False
    if isinstance(r, Bytes):
        return b"\0" * r.min
    if isinstance(r, Text):
        return "a" * r.min
    if isinstance(r, Enum):
        return r.items[0][0]
    if isinstance(r, List):
        return [minimal(c, r.item, finite, depth + 1) for _ in range(r.min)]
    if isinstance(r, Record):
        return {f.name: minimal(c, f.type, finite, depth + 1) for f in r.fields if not f.optional}
    if isinstance(r, Choice):
        for f in r.alternatives:
            if _finite_member(c, f.type, finite):
                return (f.name, minimal(c, f.type, finite, depth + 1))
    raise ContractError(f"no minimal value for {type(r).__name__}")


def _finite_member(c, t, finite) -> bool:
    from .model import _finite

    return _finite(t, finite)


def compatible(writer: Contract, reader: Contract, wtype=None, rtype=None) -> Verdict:
    """Whether every value of `writer`'s type (its root by default) is a value of `reader`'s."""
    wt = writer.root_type() if wtype is None else wtype
    rt = reader.root_type() if rtype is None else rtype
    finite = _finite_types(writer)
    assumed: set = set()

    def fail(path, reason, witness):
        return Verdict(False, path, reason, witness)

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
                minimal(writer, w, finite),
            )
        if isinstance(w, Int):
            if w.lo < r.lo:
                return fail(path, f"{w.lo} is below the reader's {r.lo}", w.lo)
            if w.hi > r.hi:
                return fail(path, f"{w.hi} is above the reader's {r.hi}", w.hi)
            return Verdict(True)
        if isinstance(w, Bool):
            return Verdict(True)
        if isinstance(w, (Bytes, Text)):
            fill = (lambda n: b"\0" * n) if isinstance(w, Bytes) else (lambda n: "a" * n)
            if w.min < r.min:
                return fail(
                    path, f"{w.min} is below the reader's minimum size {r.min}", fill(w.min)
                )
            if w.max > r.max:
                return fail(
                    path, f"{w.max} is above the reader's maximum size {r.max}", fill(w.max)
                )
            return Verdict(True)
        if isinstance(w, Enum):
            for item in w.items:
                if item not in r.items:
                    return fail(
                        path, f"item {item[0]}({item[1]}) the reader does not declare", item[0]
                    )
            return Verdict(True)
        if isinstance(w, List):
            if w.min < r.min:
                return fail(
                    path,
                    f"{w.min} items, below the reader's {r.min}",
                    minimal(writer, w, finite)[: w.min],
                )
            if w.max > r.max:
                item = minimal(writer, w.item, finite)
                return fail(path, f"{w.max} items, above the reader's {r.max}", [item] * w.max)
            if w.max == 0:
                return Verdict(True)
            sub = cmp(w.item, r.item, path + "[]", depth + 1)
            if not sub.ok:
                base = [minimal(writer, w.item, finite) for _ in range(max(w.min, 1))]
                base[0] = sub.witness
                return fail(sub.path, sub.reason, base)
            return Verdict(True)
        if isinstance(w, Record):
            rfields = {f.id: f for f in r.fields}
            wids = {f.id for f in w.fields}
            base = minimal(writer, w, finite)
            for f in w.fields:
                g = rfields.get(f.id)
                fp = f"{path}.{f.name}"
                if g is None or g.name != f.name:
                    v = dict(base)
                    v[f.name] = minimal(writer, f.type, finite)
                    return fail(fp, f"field {f.id} {f.name} the reader does not declare", v)
                if f.optional and not g.optional:
                    v = {k: x for k, x in base.items() if k != f.name}
                    return fail(fp, "an optional field the reader requires", v)
                sub = cmp(f.type, g.type, fp, depth + 1)
                if not sub.ok:
                    v = dict(base)
                    v[f.name] = sub.witness
                    return fail(sub.path, sub.reason, v)
            for g in r.fields:
                if g.id not in wids and not g.optional:
                    return fail(
                        f"{path}.{g.name}",
                        "a field the reader requires and the writer never sends",
                        base,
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
                        (f.name, minimal(writer, f.type, finite)),
                    )
                sub = cmp(f.type, g.type, fp, depth + 1)
                if not sub.ok:
                    return fail(sub.path, sub.reason, (f.name, sub.witness))
            return Verdict(True)
        return fail(path, f"no comparison for {type(w).__name__}", None)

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
                check(w, w.root_type(), v.witness)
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

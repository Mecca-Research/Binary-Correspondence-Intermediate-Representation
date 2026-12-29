"""The format-neutral typed model of a contract (IF-11, UDSI-0/1).

**Types.** `Int(lo, hi)` -- an integer, exact bounds of any size; `Bool`; `Bytes(min, max)` and
`Text(min, max)` -- octets, and Unicode scalar values counted as characters; `Enum(items)` --
named numbers; `List(item, min, max)`; `Record(fields)` -- `Field(id, name, type, optional)`, IDs
and names unique; `Choice(alternatives)` -- exactly one `Field`, by ID and name; `Ref(name)` -- a
type of the same contract. Every bound is finite: a contract describes bounded values.

**Values** are Python's: `int`, `bool`, `bytes`, `str`, an enumeration's item name, `list`, a
record as a `dict` of its present fields by name, a choice as `(name, value)`. The same model the
ASN.1 oracle uses for the bridged types, so the bridge maps types, never values.

**Identities** (docs/BCIR_UNIVERSAL_INTERFACE_ROADMAP.md §3.2), kept apart: `contract_digest`
over the contract's canonical text, `value_digest` over a value's canonical BCIR JSON text under
its contract, and a provider's wire octets digested as octets (`wire_digest`). Matching type names
are never taken for compatibility (`registry.compatible` decides that).
"""

from __future__ import annotations

import functools
import hashlib
import re
from dataclasses import dataclass, field

from bcir.refusals import Refusal, value_shown

MAX_DEPTH = 64
MAX_SIZE = (1 << 31) - 1
#: Names as the ASN.1 bridge writes them: a type is a typereference, a field or item an identifier.
TYPE_NAME = re.compile(r"[A-Z](?:[A-Za-z0-9]|-(?=[A-Za-z0-9]))*")
MEMBER_NAME = re.compile(r"[a-z](?:[A-Za-z0-9]|-(?=[A-Za-z0-9]))*")


class ContractError(Refusal, ValueError):
    """A contract or a value refused, with the path to what was refused."""


@dataclass(frozen=True)
class Int:
    lo: int
    hi: int


@dataclass(frozen=True)
class Bool:
    pass


@dataclass(frozen=True)
class Bytes:
    min: int = 0
    max: int = 0


@dataclass(frozen=True)
class Text:
    min: int = 0
    max: int = 0


@dataclass(frozen=True)
class Enum:
    items: tuple  # (name, number), in declaration order

    @functools.cached_property
    def numbers(self) -> dict:
        return dict(self.items)

    @functools.cached_property
    def names(self) -> dict:
        return {number: name for name, number in self.items}


@dataclass(frozen=True)
class List:
    item: object
    min: int = 0
    max: int = 0


@dataclass(frozen=True)
class Field:
    id: int
    name: str
    type: object
    optional: bool = False


@dataclass(frozen=True)
class Record:
    fields: tuple


@dataclass(frozen=True)
class Choice:
    alternatives: tuple  # Fields; `optional` is False for every one

    @functools.cached_property
    def _by_name(self) -> dict:
        return {f.name: f for f in self.alternatives}

    def named(self, name) -> Field | None:
        """The alternative of this name, None where there is none."""
        return self._by_name.get(name) if isinstance(name, str) else None


@dataclass(frozen=True)
class Ref:
    name: str


@dataclass(frozen=True)
class Method:
    id: int
    name: str
    request: object
    response: object


@dataclass
class Contract:
    name: str
    revision: int
    root: str
    types: dict = field(default_factory=dict)
    methods: tuple = ()

    def resolve(self, t):
        seen = set()
        while isinstance(t, Ref):
            if t.name in seen or t.name not in self.types:
                raise ContractError(f"{t.name}: not a type of contract {self.name}")
            seen.add(t.name)
            t = self.types[t.name]
        return t

    def root_type(self):
        return self.types[self.root]

    def method(self, name: str) -> Method:
        for m in self.methods:
            if m.name == name:
                return m
        raise ContractError(f"{self.name} has no method {name!r}")


def validate(c: Contract) -> Contract:
    """Refuse a contract that is not one: names, IDs, bounds, references and finiteness."""
    if not TYPE_NAME.fullmatch(c.root) or c.root not in c.types:
        raise ContractError(f"root {c.root!r} is not a type of the contract")
    for name, t in c.types.items():
        if not TYPE_NAME.fullmatch(name):
            raise ContractError(f"type name {name!r} is no TypeName ([A-Z][A-Za-z0-9-]*)")
        _validate_type(c, t, name)
    finite = _finite_types(c)
    for name in c.types:
        if name not in finite:
            raise ContractError(
                f"type {name} has no finite value (it contains itself on every path)"
            )
    seen_ids, seen_names = set(), set()
    for m in c.methods:
        if not MEMBER_NAME.fullmatch(m.name) or m.name in seen_names or m.id in seen_ids:
            raise ContractError(f"method {m.name!r} ({m.id}): a name or ID used twice, or no name")
        if not 1 <= m.id <= MAX_SIZE:
            raise ContractError(f"method {m.name}: ID {m.id} outside 1..{MAX_SIZE}")
        seen_ids.add(m.id)
        seen_names.add(m.name)
        for t in (m.request, m.response):
            _validate_type(c, t, f"method {m.name}")
    return c


def _validate_type(c: Contract, t, path: str) -> None:
    stack = [(t, path, 0)]
    while stack:
        t, path, depth = stack.pop()
        if depth > MAX_DEPTH:
            raise ContractError(f"{path}: types nested past {MAX_DEPTH}")
        if isinstance(t, Ref):
            if t.name not in c.types:
                raise ContractError(f"{path}: {t.name} is not a type of the contract")
        elif isinstance(t, Int):
            if not (isinstance(t.lo, int) and isinstance(t.hi, int)) or t.lo > t.hi:
                raise ContractError(f"{path}: an integer's bounds are ordered integers")
        elif isinstance(t, (Bytes, Text)):
            if not 0 <= t.min <= t.max <= MAX_SIZE:
                raise ContractError(f"{path}: sizes are 0 <= min <= max <= {MAX_SIZE}")
        elif isinstance(t, Enum):
            names = [n for n, _ in t.items]
            numbers = [v for _, v in t.items]
            if not t.items or len(set(names)) != len(names) or len(set(numbers)) != len(numbers):
                raise ContractError(f"{path}: an enumeration has items, unique by name and number")
            for n, v in t.items:
                if not MEMBER_NAME.fullmatch(n) or not -(1 << 31) <= v < 1 << 31:
                    raise ContractError(f"{path}: item {n!r} = {v}: a member name and an int32")
        elif isinstance(t, List):
            if not 0 <= t.min <= t.max <= MAX_SIZE:
                raise ContractError(f"{path}: a list's sizes are 0 <= min <= max <= {MAX_SIZE}")
            stack.append((t.item, path + "[]", depth + 1))
        elif isinstance(t, (Record, Choice)):
            members = t.fields if isinstance(t, Record) else t.alternatives
            if isinstance(t, Choice) and not members:
                raise ContractError(f"{path}: a choice has at least one alternative")
            ids, names = set(), set()
            for f in members:
                if not MEMBER_NAME.fullmatch(f.name):
                    raise ContractError(
                        f"{path}: {f.name!r} is no member name ([a-z][A-Za-z0-9-]*)"
                    )
                if f.id in ids or f.name in names:
                    raise ContractError(
                        f"{path}: member {f.name} ({f.id}): an ID or name used twice"
                    )
                if not 1 <= f.id <= MAX_SIZE:
                    raise ContractError(f"{path}.{f.name}: ID {f.id} outside 1..{MAX_SIZE}")
                if isinstance(t, Choice) and f.optional:
                    raise ContractError(
                        f"{path}.{f.name}: a choice's alternative is never optional"
                    )
                ids.add(f.id)
                names.add(f.name)
                stack.append((f.type, f"{path}.{f.name}", depth + 1))
        elif not isinstance(t, Bool):
            raise ContractError(f"{path}: {type(t).__name__} is no type of the model")


def _finite_types(c: Contract) -> set:
    """The types with a finite value, as a least fixed point: a type contained in itself through
    required members alone has none; containment through an optional field, a choice with another
    way out or a list that may be empty is finite. No recursion over reference chains, and each part
    of a type is looked at once, in whichever order the types stand."""
    finite: set = set()
    waiting: dict = {}  # by the name of a type, what waits for it to be finite
    found: list = []  # what has one part less to wait for
    for name, t in c.types.items():
        stack = [(t, [1, None, name])]  # how many parts it waits for, what holds it, its name
        while stack:
            t, holder = stack.pop()
            if isinstance(t, Ref):
                waiting.setdefault(t.name, []).append(holder)
                continue
            parts, need = [], 0
            if isinstance(t, Record):
                parts = [f.type for f in t.fields if not f.optional]
                need = len(parts)
            elif isinstance(t, Choice):
                parts, need = [f.type for f in t.alternatives], 1
            elif isinstance(t, List) and t.min:
                parts, need = [t.item], 1
            if need:
                holder = [need, holder, None]
                stack.extend((part, holder) for part in parts)
            else:
                found.append(holder)
    while found:
        part = found.pop()
        part[0] -= 1
        if part[0] == 0 and part[1] is not None:
            found.append(part[1])
        elif part[0] == 0:
            finite.add(part[2])
            found.extend(waiting.pop(part[2], ()))
    return finite


def _finite(t, finite: set) -> bool:
    if isinstance(t, Ref):
        return t.name in finite
    if isinstance(t, List):
        return t.min == 0 or _finite(t.item, finite)
    if isinstance(t, Record):
        return all(f.optional or _finite(f.type, finite) for f in t.fields)
    if isinstance(t, Choice):
        return any(_finite(f.type, finite) for f in t.alternatives)
    return True


def check(c: Contract, t, value, path: str = "$") -> None:
    """Refuse a value its type does not admit, naming the path (an explicit stack)."""
    stack = [(t, value, path, 0)]
    while stack:
        t, v, path, depth = stack.pop()
        if depth > MAX_DEPTH:
            raise ContractError(f"{path}: a value nested past {MAX_DEPTH}")
        t = c.resolve(t)
        if isinstance(t, Int):
            if not isinstance(v, int) or isinstance(v, bool) or not t.lo <= v <= t.hi:
                raise ContractError(
                    f"{path}: {value_shown(v)} is not an integer in {value_shown(t.lo)}..{value_shown(t.hi)}"
                )
        elif isinstance(t, Bool):
            if not isinstance(v, bool):
                raise ContractError(f"{path}: {value_shown(v)} is not a boolean")
        elif isinstance(t, Bytes):
            if not isinstance(v, bytes) or not t.min <= len(v) <= t.max:
                raise ContractError(f"{path}: not bytes of {t.min}..{t.max} octets")
        elif isinstance(t, Text):
            if not isinstance(v, str) or not t.min <= len(v) <= t.max:
                raise ContractError(f"{path}: not text of {t.min}..{t.max} characters")
            if any(0xD800 <= ord(ch) <= 0xDFFF for ch in v):
                raise ContractError(f"{path}: text holding a surrogate is no Unicode scalar value")
        elif isinstance(t, Enum):
            if not isinstance(v, str) or v not in t.numbers:
                raise ContractError(f"{path}: {value_shown(v)} is no item of the enumeration")
        elif isinstance(t, List):
            if not isinstance(v, list) or not t.min <= len(v) <= t.max:
                raise ContractError(f"{path}: not a list of {t.min}..{t.max} items")
            stack.extend((t.item, x, f"{path}[{k}]", depth + 1) for k, x in enumerate(v))
        elif isinstance(t, Record):
            if not isinstance(v, dict):
                raise ContractError(f"{path}: a record is a dict of its present fields")
            names = {f.name for f in t.fields}
            extra = [k for k in v if k not in names]
            if extra:
                raise ContractError(f"{path}: {value_shown(extra[0])} is no field of the record")
            for f in t.fields:
                if f.name in v:
                    stack.append((f.type, v[f.name], f"{path}.{f.name}", depth + 1))
                elif not f.optional:
                    raise ContractError(f"{path}: the required field {f.name} is absent")
        elif isinstance(t, Choice):
            if not (isinstance(v, tuple) and len(v) == 2):
                raise ContractError(f"{path}: a choice is (alternative, value)")
            alt = t.named(v[0])
            if alt is None:
                raise ContractError(f"{path}: {value_shown(v[0])} is no alternative of the choice")
            stack.append((alt.type, v[1], f"{path}.{alt.name}", depth + 1))


def contract_digest(c: Contract) -> str:
    from . import document

    return hashlib.sha256(document.contract_text(c).encode("utf-8")).hexdigest()


def value_digest(c: Contract, t, value) -> str:
    from . import document

    return hashlib.sha256(document.value_text(c, t, value).encode("utf-8")).hexdigest()


def wire_digest(octets: bytes) -> str:
    return hashlib.sha256(octets).hexdigest()

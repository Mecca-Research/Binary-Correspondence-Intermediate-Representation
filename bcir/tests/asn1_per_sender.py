"""A sender of PER that writes one value in every way there is, for what reads PER to be held to.

X.691 has one encoding of a value under CANONICAL-PER, and a few choices under BASIC-PER. `Sender` makes each
choice at random and says which it made (`Sender.message`). It puts a message together itself, by X.691 11.1,
11.2, 19 to 23 and 30, and asks the oracle only for fields that no choice is in: an INTEGER, the octets of an
open type, the length of a list. Such a field it takes, at the bit it stands at, from the encoding of a SEQUENCE
that has it between a BIT STRING of a fixed size and a BOOLEAN (`Sender._field`), and so knows nothing of the
oracle's own code. With no choice allowed it writes CANONICAL-PER, which holds it to the oracle in turn.

The choices, by the clause that has each:

- `LEFT`, what X.691 leaves to a sender of BASIC-PER: "19.5 composite", a component whose type is a composite
  one (3.7.5) sent though it is at its DEFAULT; and "22.2", the elements of a SET OF in any order.
- `BEYOND`, what X.691 has one spelling for under both rule sets and a reader of BASIC-PER reads all the same
  (`bcir.asn1.per`): "16.2", 0 bits at the end of a named bit string; "19.5 simple", a component of a simple
  type sent at its DEFAULT; "19.1", the extension bit set and no addition in the bitmap; "19.9", a version
  bracket with nothing in it; and "10.6.5", a time that X.680 admits and DER does not.
"""

from __future__ import annotations

import random
from collections import Counter

from bcir.asn1 import schema, tool
from bcir.asn1.admit import violations
from bcir.asn1.codec import NULL
from bcir.asn1.constraints import Size, ValueRange
from bcir.asn1.schema import (
    Carrier,
    Choice,
    Component,
    Primitive,
    Sequence,
    SequenceOf,
    Set,
    SetOf,
    as_octets,
    resolve,
    split_root,
)
from bcir.asn1.tags import Universal
from bcir.asn1.values import BitString

LEFT = frozenset({"19.5 composite", "22.2"})
BEYOND = frozenset({"16.2", "19.5 simple", "19.1", "19.9", "10.6.5"})

_BOOL = Primitive(Universal.BOOLEAN, "BOOLEAN")
_NULL = Primitive(Universal.NULL, "NULL")
_OCTETS = Primitive(Universal.OCTET_STRING, "OCTET STRING")
_VISIBLE = Primitive(Universal.VISIBLE_STRING, "VisibleString")
_NATURAL = Primitive(Universal.INTEGER, "INTEGER", ValueRange(0, None))
_TIMES = (Universal.UTC_TIME, Universal.GENERALIZED_TIME)


class Sender:
    """Writes values under `rule` (`uper` or `aper`), taking of the choices `may` each one that comes up when
    `rng` says so, `often` of the time."""

    def __init__(self, rule: str, rng: random.Random, may=frozenset(), often: float = 0.5) -> None:
        self.rule, self.rng, self.may, self.often = rule, rng, may, often
        self.aligned = rule == "aper"
        self.taken: Counter = Counter()
        self._around: dict = {}
        self._depth = 0  # of open types that a table governs, around what is written now
        # What a string contains (X.682 11) is octets to whoever reads the string, and written canonically.
        self._carrier = Carrier(
            f"{rule} as a sender chooses", self._open, self._never, contents=tool.carrier(rule)
        )

    def message(self, kind, value) -> tuple[bytes, Counter]:
        """`value` as one message, and how often each choice was taken: by its name, and the word "open" after
        it for one taken inside of an open type."""
        self.taken, self._depth = Counter(), 0
        return self._complete(kind, value), self.taken

    # -- what is written -------------------------------------------------------------------------------------------

    def _complete(self, kind, value) -> bytes:
        """11.1: the fields one after another, 0 bits to an octet, and one octet where there is no bit."""
        bits = self._write(kind, as_octets(kind, value, self._carrier), 0)
        return _packed(bits or "0")

    def _open(self, kind, value) -> bytes:
        self._depth += 1
        try:
            return self._complete(kind, value)
        finally:
            self._depth -= 1

    @staticmethod
    def _never(kind, octets):
        raise AssertionError("a sender reads nothing")

    def _write(self, kind, value, at: int) -> str:
        """The bits of `value`, which begin at bit `at` of the message."""
        kind = resolve(kind)
        if isinstance(kind, (Sequence, Set)):
            return self._sequence(kind, value, at)
        if isinstance(kind, (SequenceOf, SetOf)):
            return self._list(kind, value, at)
        if isinstance(kind, Choice):
            return self._choice(kind, value, at)
        if isinstance(kind, Primitive) and kind.named_bits:
            return self._field(_unnamed(kind), self._zeros(kind, value), at)
        if isinstance(kind, Primitive) and kind.universal in _TIMES:
            return self._field(_VISIBLE, self._time(kind, value), at)
        return self._field(kind, value, at)

    def _field(self, kind, value, at: int) -> str:
        """The bits of a field that no choice is in, as the oracle writes them `at` bits into a message."""
        at %= 8
        key = id(kind), at
        if key not in self._around:
            before = Primitive(Universal.BIT_STRING, "BIT STRING", Size(ValueRange(at, at)))
            parts = Component("before", before), Component("field", kind), Component("after", _BOOL)
            self._around[key] = Sequence(parts, "AROUND")
        whole = {
            "before": BitString(b"\0" * ((at + 7) // 8), -at % 8),
            "field": value,
            "after": True,
        }
        octets = tool.encode(self._around[key], whole, self.rule)
        return _bits(octets).rstrip("0")[at:-1]

    def _takes(self, choice: str) -> bool:
        """Whether the sender takes the choice that comes up here."""
        if choice not in self.may or self.rng.random() >= self.often:
            return False
        self.taken[choice + (" open" if self._depth else "")] += 1
        return True

    # -- clause 19: a SEQUENCE, a SET (21), and a version bracket (19.9) ----------------------------------------------

    def _sequence(self, kind, value: dict, at: int) -> str:
        root, additions = split_root(kind)
        there = {c.name: self._there(c, value) for c in root if c.optional or c.has_default}
        flags = [self._addition(c, value) for c in additions]
        bits = ""
        extended = any(flag is not None for flag in flags)
        nothing = kind.extensible and not extended and self._takes("19.1")
        if kind.extensible:
            bits = "1" if extended or nothing else "0"
        bits += "".join(str(int(flag)) for flag in there.values())  # 19.2: fewer than 64K of them
        for comp in root:
            if there.get(comp.name, True):
                bits += self._write(comp.type, value.get(comp.name, comp.default), at + len(bits))
        if nothing:
            count = self.rng.choice((len(additions) or 1, 1, 64, 65, 200))
            return bits + self._small_length(count, at + len(bits)) + "0" * count
        if not extended:
            return bits
        bits += self._small_length(len(flags), at + len(bits))
        bits += "".join("0" if flag is None else "1" for flag in flags)
        for octets in flags:
            if octets is not None:
                bits += self._field(_OCTETS, octets, at + len(bits))  # 11.2.2, as 17.8 has it
        return bits

    def _there(self, comp, value: dict) -> bool:
        """Whether the component is sent: one at its DEFAULT only as a choice."""
        if not comp.has_default:
            return comp.name in value
        held = value.get(comp.name, comp.default)
        if not schema.holds_default(comp, held, tool.carrier(self.rule)):
            return True
        composite = isinstance(resolve(comp.type), (Sequence, Set, SequenceOf, SetOf, Choice))
        return self._takes("19.5 composite" if composite else "19.5 simple")

    def _addition(self, comp, value: dict) -> bytes | None:
        """The octets of the open type that an addition is sent as, or None where it is not sent."""
        if comp.group is None:
            if comp.has_default or comp.name in value:
                if self._there(comp, value) or not comp.has_default:
                    return self._addition_octets(comp.type, value.get(comp.name, comp.default))
            return None
        members = {m.name: value[m.name] for m in comp.group if m.name in value}
        needed = any(
            m.name in members
            and not (
                m.has_default and schema.holds_default(m, members[m.name], tool.carrier(self.rule))
            )
            for m in comp.group
        )
        if needed:
            return self._addition_octets(comp.type, members)
        if any(not m.optional and not m.has_default for m in comp.group):
            return (
                None  # a bracket is there with its mandatory members, or not at all (X.680 25.13)
            )
        before = self.taken.copy()
        octets = self._addition_octets(comp.type, members)
        if self.taken != before:  # a member at its DEFAULT was sent, and so the bracket is there
            return octets
        return octets if self._takes("19.9") else None

    def _addition_octets(self, kind, value) -> bytes:
        """What an addition's open type holds (19.9): read with the message, where a table's may stay octets."""
        return _packed(self._write(kind, value, 0) or "0")

    def _small_length(self, count: int, at: int) -> str:
        """11.9.3.4: a normally small length."""
        if count <= 64:
            return "0" + format(count - 1, "06b")
        return "1" + self._field(SequenceOf(_NULL, "LENGTH"), [NULL] * count, at + 1)

    # -- clauses 20 and 22: a SEQUENCE OF, a SET OF ---------------------------------------------------------------------

    def _list(self, kind, value, at: int) -> str:
        items = list(value)
        assert len(items) < 16384, "a sender of fragments is tests/test_asn1_per_fragments.py's"
        if isinstance(kind, SetOf):
            items = self._in_order(kind, items)
        length = SequenceOf(_NULL, kind.name, kind.constraint)
        bits = self._field(length, [NULL] * len(items), at)
        for item in items:
            bits += self._write(kind.element, item, at + len(bits))
        return bits

    def _in_order(self, kind, items: list) -> list:
        """22.1's order: by each element's own encoding, 0 bits after the shorter. Or any other."""
        plain = Sender(self.rule, self.rng)
        keys = [plain._complete(kind.element, item) for item in items]
        width = max(map(len, keys), default=0)
        ordered = sorted(range(len(items)), key=lambda i: keys[i].ljust(width, b"\0"))
        if len(set(keys)) > 1 and self._takes("22.2"):
            mixed = ordered[:]
            while [keys[i] for i in mixed] == [keys[i] for i in ordered]:
                self.rng.shuffle(mixed)
            ordered = mixed
        return [items[i] for i in ordered]

    # -- clause 23: a CHOICE --------------------------------------------------------------------------------------------

    def _choice(self, kind, value, at: int) -> str:
        name, inner = value
        root, additions = split_root(kind)
        for index, comp in enumerate(root):
            if comp.name == name:
                bits = "0" if kind.extensible else ""
                if len(root) > 1:
                    which = Primitive(Universal.INTEGER, "INDEX", ValueRange(0, len(root) - 1))
                    bits += self._field(which, index, at + len(bits))
                return bits + self._write(comp.type, inner, at + len(bits))
        index = next(i for i, comp in enumerate(additions) if comp.name == name)
        bits = "1"
        if index <= 63:  # 11.6: a normally small number
            bits += "0" + format(index, "06b")
        else:
            bits += "1" + self._field(_NATURAL, index, at + 2)
        octets = self._addition_octets(additions[index].type, inner)
        return bits + self._field(_OCTETS, octets, at + len(bits))

    # -- clause 16 with a NamedBitList, and 10.6.5's times ----------------------------------------------------------------

    def _zeros(self, kind, value):
        """The bits with 0 bits at the end as few as the SIZE allows (16.2, 16.3), or with some more."""
        settled = schema.settled_bits(kind, value)
        longer = []
        for more in (*range(1, 18), 40, 64, 300):
            count = settled.bit_length + more
            octets = settled.octets.ljust((count + 7) // 8, b"\0")
            longer.append(BitString(octets, -count % 8))
        longer = [bits for bits in longer if not violations(_unnamed(kind), bits)]
        return self.rng.choice(longer) if longer and self._takes("16.2") else settled

    def _time(self, kind, value: str) -> str:
        """The time as DER spells it, or in another of X.680's ways (47.3, 46.3)."""
        utc = kind.universal == Universal.UTC_TIME
        body = value[:-1]  # DER's ends with Z
        ways = [body + "+0000", body + "-0000"]
        if utc:
            ways += [body[:10] + "Z"] if body.endswith("00") else []
        elif "." in body:
            ways += [body + "0Z", body.replace(".", ",") + "Z"]
        else:
            ways += [body + ".0Z", body + "+00"]
            if body.endswith("00"):
                ways += [body[:12] + "Z", body[:12] + ".0Z"]
        return self.rng.choice(ways) if self._takes("10.6.5") else value


def _unnamed(kind: Primitive, _made: dict = {}) -> Primitive:  # noqa: B006 - one type for each, on purpose
    """The BIT STRING `kind` without its NamedBitList, whose value is all of its bits."""
    if id(kind) not in _made:
        _made[id(kind)] = kind, Primitive(Universal.BIT_STRING, kind.name, kind.constraint)
    return _made[id(kind)][1]


def _bits(octets: bytes) -> str:
    return "".join(format(octet, "08b") for octet in octets)


def _packed(bits: str) -> bytes:
    bits += "0" * (-len(bits) % 8)
    return int(bits, 2).to_bytes(len(bits) // 8, "big")

"""IF-3 — whether an abstract value is a value of its type: the constraint checker.

Every encoder in `bcir.asn1` refuses SOME values its type does not admit, each at the point its
rule cannot proceed: PER refuses an integer outside the root it sizes a field from, DER a
string outside its repertoire. None of them is a checker. An encoder holds the RELAY posture
(docs/BCIR_LANGREF.md §17.3) -- an extensible constraint admits anything a later version adds,
so `Extensible.permits` is always true -- and several constraints are invisible to every rule
(a SIZE on a SET OF under DER, a table constraint's column under PER). So "the rails accept it"
was never evidence that a value is a value of its type, and IF-3's generator needs evidence: a
generator that ignores a constraint must be caught by something that is not an encoder.

This module is that something. `violations(kind, value)` walks the type and the value together
and returns every way the value is not a value of the type, each with its path and the clause
that governs it; `[]` is admission. It checks THIS version's value set, the question a verifier
asks (`Extensible.known`): an extensible constraint admits its root and its additions, and a
value beyond both is a value of a later version, which a relay may carry and a checker of this
version does not admit.

What it holds a value to:

* the value model every rail shares: `bool` for BOOLEAN, `int` (never `bool`) for INTEGER and
  ENUMERATED, `float` or `Decimal` for REAL, `BitString`, `bytes`, `codec.NULL`, `Oid`/`RelativeOid`, `str`
  for every character string and time type, `dict` for SEQUENCE and SET, `list` for SEQUENCE
  OF and SET OF, `(alternative, value)` for CHOICE, an open type's complete encoding as
  `bytes`, and a string that contains one as the string it is, or what either has in it as
  `Contained`. The octets are DER's, or those of the rule `violations` is told;
* X.680 §51's constraints -- single values, ranges, SIZE (characters, octets, BITS for a bit
  string, elements for a collection), FROM, unions, intersections, exclusions and extension
  markers -- and a table-constrained field's column (`table_values`, X.682 §10.6 b)), where the
  object set has no extension marker: with one, a sender may use an object this version does not
  know (X.681 §12.9), so a value outside the column is no violation. Where a component relation
  selects rows (`table_relation`, §10.19), the value is in the column of those (§10.20), and with an
  extension marker too if a related component is of an identifier field: no two objects of the set
  have one identifier, whoever adds them, so that the row is all there is (`ObjectSetTable.complete`).
  An element the model does not evaluate (a PATTERN, a WITH COMPONENT) is a violation naming it
  wherever a value turns on it; `WITH COMPONENTS` on a SEQUENCE, SET or CHOICE is not in the
  lowered model at all, so the type checked is the one without it;
* each character string type's repertoire (X.680 §41, Table 10) and each time type's syntax
  and calendar (§46-§47, §38's DATE, TIME-OF-DAY and DATE-TIME);
* an enumeration's root and additions; an object identifier's first two arcs (§32.11, X.690
  §8.19.4); a bit string's padding bits;
* every mandatory component, every version bracket's mandatory members (`additions_violation`),
  no unknown component, and an open type's octets decoding as a type its table selects
  (X.682 §10.19-§10.20), with every component it is related to there (§10.18), and a string's as
  the type a CONTAINING constraint names (§11.4), by the rules ENCODED BY names (§11.6). This
  module finds the related components itself, by the levels of X.682 §10.10: the decoders'
  own lookup cannot vouch for itself.

It never raises: a value that cannot be inspected is a violation saying so, and a construct
this checker has no model for is a violation naming it (laws.md L1). `canonical(kind, value)`
is the companion comparison form: two values are one abstract value exactly when their
canonical forms are equal (DEFAULTs filled, a SET OF's order forgotten, a decoder's
`<name>.resolved` enrichment dropped, REAL's signed zero and NaN made comparable, what an open
type or a string contains compared as that and not as one rule's octets).
"""

from __future__ import annotations

import math
from decimal import Decimal
from typing import NamedTuple

from . import constraints as _c
from .codec import NULL, Oid, RelativeOid
from .pdv import reference_violation
from .schema import (
    DER,
    MAX_RECURSION,
    Asn1Type,
    Carrier,
    Choice,
    Component,
    Contained,
    Enclosing,
    OpenType,
    Placed,
    Primitive,
    Reference,
    Sequence,
    SequenceOf,
    Set,
    SetOf,
    additions_violation,
    default_told,
    flat_components,
    has_open_default,
    may_be_absent,
    placed,
    read_contents,
    related_defaults,
    settled_bits,
    string_octets,
    told_type,
)
from .tags import Asn1Error, Universal
from .tlv import decode_one
from .values import (
    BitString,
    base10_parts,
    duration_parts,
    duration_text,
    iri_violation,
    oid_violation,
    padding_set,
    real_violation,
    time_violation,
    trimmed_bits,
)

#: X.680 §41.4 Table 10, restated rather than imported: the checker is an independent reading
#: of the standard, so an encoder's repertoire table cannot vouch for itself through it.
PRINTABLE = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789 '()+,-./:=?")
#: X.680 §41.2: NumericString is the digits and SPACE.
NUMERIC = frozenset("0123456789 ")

#: The suffix a decoder adds beside an open type's octets once its table resolves it
#: (`schema.opened`): an enrichment of the decoded value, not a component.
RESOLVED_SUFFIX = ".resolved"


def _repertoire_violation(universal: int, text: str) -> str | None:
    """The first character outside the type's repertoire (X.680 §41), or None."""
    for ch in text:
        code = ord(ch)
        if 0xD800 <= code <= 0xDFFF:
            return f"U+{code:04X} is a surrogate, which no ASN.1 character string carries"
        if universal == Universal.PRINTABLE_STRING and ch not in PRINTABLE:
            return f"{ch!r} is outside the PrintableString repertoire (X.680 41.4)"
        if universal == Universal.NUMERIC_STRING and ch not in NUMERIC:
            return f"{ch!r} is outside the NumericString repertoire (X.680 41.2)"
        if universal == Universal.IA5_STRING and code > 0x7F:
            return f"{ch!r} is outside the IA5String repertoire (X.680 41, IA5 is 7-bit)"
        if universal == Universal.VISIBLE_STRING and not 0x20 <= code <= 0x7E:
            return f"{ch!r} is outside the VisibleString repertoire (X.680 41, ISO 646 graphics)"
        if universal == Universal.BMP_STRING and code > 0xFFFD:
            return f"{ch!r} is outside the BMPString repertoire (X.680 41.15, 64K-2 cells)"
        if universal in (Universal.TELETEX_STRING, Universal.VIDEOTEX_STRING) and code > 0xFF:
            # The oracle approximates T.61 and T.100 by Latin-1 (values._STRING_CODECS); the
            # checker states the same approximation rather than admit what no rail can carry.
            return f"{ch!r} is outside the Latin-1 approximation of {Universal(universal).name}"
    return None


_STRING_TYPES = frozenset(
    {
        Universal.UTF8_STRING,
        Universal.NUMERIC_STRING,
        Universal.PRINTABLE_STRING,
        Universal.TELETEX_STRING,
        Universal.VIDEOTEX_STRING,
        Universal.IA5_STRING,
        Universal.GRAPHIC_STRING,
        Universal.VISIBLE_STRING,
        Universal.GENERAL_STRING,
        Universal.UNIVERSAL_STRING,
        Universal.BMP_STRING,
        Universal.OBJECT_DESCRIPTOR,
    }
)

# --- constraints -------------------------------------------------------------------------------


def _size_of(value) -> int | None:
    """X.680 §51.5.3-§51.5.4: a bit string's size is its number of BITS, a string's its number
    of characters, an octet string's its octets, a collection's its elements."""
    if isinstance(value, BitString):
        return value.bit_length
    if isinstance(value, (str, bytes, bytearray, list, tuple)):
        return len(value)
    return None


def _any(answers) -> bool | None:
    """Whether one of `answers` is yes: None when only an answer nobody has could say so."""
    found: bool | None = False
    for answer in answers:
        if answer:
            return True
        if answer is None:
            found = None
    return found


def _all(answers) -> bool | None:
    """Whether every one of `answers` is yes, None as in `_any`."""
    held: bool | None = True
    for answer in answers:
        if answer is None:
            held = None
        elif not answer:
            return False
    return held


def _not(answer: bool | None) -> bool | None:
    return None if answer is None else not answer


def _admits(constraint, value) -> bool | None:
    """Whether `value` is in THIS version's value set of `constraint`: `Extensible` admits its
    root and its additions (`known`), never everything (`permits` is the relay's question).

    None when that turns on an element the model does not evaluate (`constraints.Unmodelled`): a
    value inside `SIZE (1..4)` is a value of `SIZE (1..4) | PATTERN "a*"` whatever the pattern
    says, one outside it may be, and of `SIZE (1..4) ^ PATTERN "a*"` it is the other way round."""
    if constraint is None:
        return True
    if isinstance(constraint, _c.Extensible):
        return _any(
            _admits(part, value)
            for part in (constraint.root, constraint.additions)
            if part is not None
        )
    if isinstance(constraint, _c.Union):
        return _any(_admits(part, value) for part in constraint.parts)
    if isinstance(constraint, _c.Intersection):
        return _all(_admits(part, value) for part in constraint.parts)
    if isinstance(constraint, _c.Except):
        base = constraint.base is None or _admits(constraint.base, value)
        return _all((base, _not(_admits(constraint.excluded, value))))
    if isinstance(constraint, _c.FromObjects):
        return constraint.extensible or _in_column(constraint.column, value)
    if isinstance(constraint, _c.Unmodelled):
        return None
    if isinstance(constraint, _c.Size):
        size = _size_of(value)
        return False if size is None else _admits(constraint.inner, size)
    if isinstance(constraint, _c.PermittedAlphabet):
        if not isinstance(value, str):
            return False
        return _all(_char_admits(constraint.inner, ch) for ch in value)
    if isinstance(constraint, _c.SingleValue):
        return _same_single(constraint.value, value)
    if isinstance(constraint, _c.RealComponents):
        return isinstance(value, (float, Decimal)) and constraint.known(value)
    if isinstance(constraint, _c.ValueRange):
        return constraint.permits(value)
    raise Asn1Error(f"no admission rule for the constraint {type(constraint).__name__}")


def _in_column(cells, value, kind: Asn1Type | None = None, rule: Carrier = DER) -> bool | None:
    """X.682 10.6 b, c: whether `value` is in one of `cells`, a column of an associated table: a value,
    or a value set as the constraint its values meet. None as in `_admits`, and where `value` has parts,
    is no cell as it stands, and no `kind` says whether two such values are one. The octets that such a
    value has in it are those of `rule`."""

    def meets(cell) -> bool | None:
        if isinstance(cell, _c.Constraint):
            return _admits(cell, value)
        if _same_single(cell, value):
            return True
        if kind is not None:
            return _one_value(kind, (cell, _written(rule)), (value, rule))
        return None if isinstance(value, (dict, list)) else False

    return _any(map(meets, cells))


def _outside(constraint, value) -> str | None:
    """What keeps `value` from being a known value of `constraint`, None when it is one: that it is
    outside, or that the answer is an element's this checker does not evaluate, named."""
    answer = _admits(constraint, value)
    if answer:
        return None
    if answer is None:
        return (
            f"within {constraint} only if {_unevaluated(constraint)} admits it, which this "
            f"checker does not evaluate"
        )
    return f"outside the constraint {constraint}"


def _unevaluated(constraint) -> str:
    """The first element of `constraint` that has no answer here, as the module writes it."""
    stack = [constraint]
    while stack:
        node = stack.pop()
        if isinstance(node, _c.FromObjects):
            stack.extend(cell for cell in node.column if isinstance(cell, _c.Constraint))
        elif isinstance(node, _c.Unmodelled):
            return node.text
        elif isinstance(node, (_c.Union, _c.Intersection)):
            stack.extend(reversed(node.parts))
        elif isinstance(node, _c.Extensible):
            stack.extend(part for part in (node.additions, node.root) if part is not None)
        elif isinstance(node, _c.Except):
            stack.extend(part for part in (node.excluded, node.base) if part is not None)
        elif isinstance(node, (_c.Size, _c.PermittedAlphabet)):
            stack.append(node.inner)
    return str(constraint)


def _same_single(want, value) -> bool:
    if isinstance(want, bool) or isinstance(value, bool):
        return type(want) is type(value) and want == value
    if isinstance(want, (tuple, list)) and isinstance(value, (tuple, list)):
        return tuple(want) == tuple(value)
    if isinstance(want, (float, Decimal)) and isinstance(value, (float, Decimal)):
        return _Real(want) == _Real(value)
    return want == value


def _char_admits(inner, ch: str) -> bool | None:
    """X.680 §51.7: FROM's element set is written in the parent string's notation, so a single
    value names a SET OF characters (`FROM ("ABC")`) and a range runs between two one-character
    strings (`FROM ("A".."Z")`). None as in `_admits`."""
    if isinstance(inner, _c.Extensible):
        return _any(
            _char_admits(part, ch) for part in (inner.root, inner.additions) if part is not None
        )
    if isinstance(inner, _c.Union):
        return _any(_char_admits(part, ch) for part in inner.parts)
    if isinstance(inner, _c.Intersection):
        return _all(_char_admits(part, ch) for part in inner.parts)
    if isinstance(inner, _c.Except):
        # The alphabet is the characters of the strings that are left, so excluding "Q" from
        # "A".."Z" takes the Q away, and from "QR" takes nothing: "QR" still has it. Where a
        # longer string is written on either side, only the strings could say.
        base = inner.base is None or _char_admits(inner.base, ch)
        excluded = _char_admits(inner.excluded, ch)
        if excluded and not (_one_character(inner.base) and _one_character(inner.excluded)):
            excluded = None
        return _all((base, _not(excluded)))
    if isinstance(inner, _c.Unmodelled):
        return None
    if isinstance(inner, _c.SingleValue):
        return isinstance(inner.value, str) and ch in inner.value
    if isinstance(inner, _c.ValueRange):
        low, high = inner.lower, inner.upper
        if low is None and high is None:
            return True  # every value of the parent type: a contained subtype with no constraint
        if not (isinstance(low, str) and isinstance(high, str) and len(low) == len(high) == 1):
            return False
        start = ord(low) + (1 if inner.lower_open else 0)
        stop = ord(high) - (1 if inner.upper_open else 0)
        return start <= ord(ch) <= stop
    if isinstance(inner, _c.Size):
        return True  # a SIZE inside FROM constrains the string, which the outer walk checks
    raise Asn1Error(f"no alphabet rule for the constraint {type(inner).__name__}")


def _one_character(inner) -> bool:
    """Whether every string `inner` writes has one character, so its strings are its characters."""
    if isinstance(inner, _c.SingleValue):
        return isinstance(inner.value, str) and len(inner.value) == 1
    if isinstance(inner, (_c.Union, _c.Intersection)):
        return all(_one_character(part) for part in inner.parts)
    return isinstance(inner, _c.ValueRange) and isinstance(inner.lower, str)


# --- the walk ----------------------------------------------------------------------------------


class _Around(NamedTuple):
    """A SEQUENCE or SET value around a place, its type, and the one around that."""

    kind: "Sequence | Set"
    values: dict
    outer: "_Around | None"


def _leads_to(kind, value, names: tuple[str, ...]) -> tuple[Asn1Type, object] | None:
    """The type and the value of the component that `names` lead to, down from a SEQUENCE or SET
    `value` (X.682 10.8), None where it is absent. A DEFAULT is there when it is left out."""
    for name in names:
        while isinstance(kind, Reference):
            kind = kind.resolved()
        if isinstance(kind, Choice):
            chosen, inner = value if isinstance(value, tuple) and len(value) == 2 else (None, None)
            comp = next((c for c in flat_components(kind.alternatives) if c.name == chosen), None)
            if comp is None or chosen != name:
                return None
        else:
            comp = next(c for c in flat_components(kind.components) if c.name == name)
            inner = value.get(name, comp.default if comp.has_default else None)
            if inner is None:
                return None
        kind, value = comp.type, inner
    return kind, value


class _Walk:
    def __init__(self, rule: Carrier) -> None:
        self.out: list[str] = []
        self.depth = 0
        #: Whose the octets are, of open types and of contents, where the walk now is.
        self.rule = rule
        #: Why octets are a value of none of several types, and where that was asked first (`typed`).
        self.judged: dict[tuple, tuple[str, str | None]] = {}

    def fail(self, path: str, message: str) -> None:
        self.out.append(f"{path or '<root>'}: {message}")

    def found(self, check) -> list[str]:
        """What `check()` finds, apart."""
        kept, self.out = self.out, []
        try:
            check()
            return self.out
        finally:
            self.out = kept

    def under(self, rule: Carrier, kind: Asn1Type, value, path: str, around) -> None:
        """`check`, of a value whose octets are `rule`'s."""
        kept, self.rule = self.rule, rule
        try:
            self.check(kind, value, path, around)
        finally:
            self.rule = kept

    def check(self, kind: Asn1Type, value, path: str, around: _Around | None) -> None:
        if isinstance(kind, Reference):
            if self.depth >= MAX_RECURSION:
                self.fail(
                    path, f"recurses deeper than {MAX_RECURSION} levels (schema.MAX_RECURSION)"
                )
                return
            try:
                target = kind.resolved()
            except Asn1Error as exc:
                self.fail(path, f"the reference {kind.target_name} does not resolve: {exc}")
                return
            self.depth += 1
            try:
                self.check(target, value, path, around)
            finally:
                self.depth -= 1
            return
        found = len(self.out)
        if isinstance(kind, Primitive):
            self.primitive(kind, value, path, around)
        elif isinstance(kind, (Sequence, Set)):
            self.record(kind, value, path, around)
        elif isinstance(kind, (SequenceOf, SetOf)):
            self.collection(kind, value, path, around)
        elif isinstance(kind, Choice):
            self.choice(kind, value, path, around)
        elif isinstance(kind, OpenType):
            self.open_type(kind, value, path, around)
        else:
            self.fail(path, f"{type(kind).__name__}: no value model in this checker")
        if getattr(kind, "table_values", None) is not None and len(self.out) == found:
            self.table(kind, value, path, around)

    def table(self, kind: Asn1Type, value, path: str, around: _Around | None) -> None:
        """X.682 10.6 b, c: a value of a value field, of the type `kind`, is one its table has there, in
        a row that the components it is related to select, if it is related to any (10.20)."""
        # An extensible object set may have more objects than the module shows, at any time, so that a
        # value is none of theirs is no error (X.681 12.9).
        relation, cells, known = kind.table_relation, kind.table_values, not kind.table_extensible
        if relation is not None:
            rows = self.rows(relation, kind.name, path, around)
            if rows is None:
                return
            if rows and relation.table.complete(relation.governing_fields):
                cells = tuple(row[relation.field] for row in rows if relation.field in row)
                known = True
        if known:
            self.column(kind, cells, value, path)

    def rows(self, relation, name: str, path: str, around: _Around | None) -> list[dict] | None:
        """The rows that the components an open type or a `Relation` is related to select (X.682
        10.19), which may be none in an extensible set. None where there is no more to say: a component
        is absent (10.18), an inextensible set has no such row, or the value is a part, checked on its
        own, of the one that has those components."""
        wanted = []
        levels = relation.governing_levels or (0,) * len(relation.governing)
        for names, column, level in zip(relation.governing, relation.governing_fields, levels):
            place = around
            while level and place is not None:
                place, level = place.outer, level - 1
            if place is None:
                return None
            there = _leads_to(place.kind, place.values, names)
            if there is None:
                self.fail(
                    path,
                    f"{name}: {'.'.join(names)}, which its table constraint names, is absent (X.682 "
                    f"10.18)",
                )
                return None
            wanted.append((column, *there))
        rows = [
            row
            for row in relation.table.rows
            if all(
                f in row and _in_column((row[f],), v, of, self.rule) is not False
                for f, of, v in wanted
            )
        ]
        if not rows and not relation.table.extensible:
            values = ", ".join(f"{column} {value!r:.40}" for column, _, value in wanted)
            self.fail(path, f"{name}: no row of its inextensible table has {values} (X.682 10.19)")
            return None
        return rows

    def column(self, kind: Asn1Type, cells, value, path: str) -> None:
        """X.682 10.6 b, c: `value`, of the type `kind`, is in one of the `cells` of a column."""
        answer = _in_column(cells, value, kind, self.rule)
        if answer is None:
            self.fail(
                path,
                f"{kind.name}: {value!r:.80} is in a value set of its table only if an element that "
                f"this checker does not evaluate admits it",
            )
        elif not answer:
            self.fail(path, f"{kind.name}: {value!r:.80} is in no row of its table (X.682 10.6 b)")

    # -- primitives --

    def primitive(self, kind: Primitive, value, path: str, around: _Around | None) -> None:
        u = kind.universal
        name = kind.name
        if isinstance(value, Contained) and kind.contains is not None:
            if kind.constraint is not None:  # no notation has both (X.682 11.3)
                try:
                    octets = string_octets(kind, value, self.rule)
                except Asn1Error as exc:
                    self.fail(path, f"{name}: {exc}")
                    return
                if _outside(kind.constraint, octets) is not None:
                    self.fail(
                        path, f"{name}: {octets!r:.80} is {_outside(kind.constraint, octets)}"
                    )
                    return
            self.contained(kind, value, path, around)
            return
        if u == Universal.BOOLEAN:
            if not isinstance(value, bool):
                self.fail(path, f"{name}: a BOOLEAN value is a bool, not {type(value).__name__}")
                return
        elif u in (Universal.INTEGER, Universal.ENUMERATED):
            if isinstance(value, bool) or not isinstance(value, int):
                self.fail(path, f"{name}: the value is an int, not {type(value).__name__}")
                return
            if u == Universal.ENUMERATED and kind.enumeration:
                root = {number for _, number in kind.enumeration}
                additions = {number for _, number in (kind.enum_extension or ())}
                if value not in root and value not in additions:
                    where = "root or additions" if kind.enum_extensible else "enumeration"
                    self.fail(path, f"{name}: {value} is in neither its {where} (X.680 20)")
                    return
        elif u == Universal.REAL:
            problem = real_violation(value)
            if problem:
                self.fail(path, f"{name}: {problem}")
                return
        elif u == Universal.NULL:
            if value is not NULL:
                self.fail(path, f"{name}: the value of a NULL is codec.NULL, not {value!r}")
            return
        elif u == Universal.BIT_STRING:
            if not isinstance(value, BitString):
                self.fail(
                    path, f"{name}: a BIT STRING value is a BitString, not {type(value).__name__}"
                )
                return
            if padding_set(value):
                self.fail(
                    path, f"{name}: a padding bit is set; the value has {value.bit_length} bits"
                )
                return
            value = settled_bits(kind, value)  # X.680 22.7: trailing 0 bits added or removed
        elif u == Universal.OCTET_STRING:
            if not isinstance(value, (bytes, bytearray)):
                self.fail(
                    path, f"{name}: an OCTET STRING value is bytes, not {type(value).__name__}"
                )
                return
        elif u == Universal.OBJECT_IDENTIFIER:
            if not isinstance(value, Oid):
                self.fail(
                    path,
                    f"{name}: an OBJECT IDENTIFIER value is an Oid, not {type(value).__name__}",
                )
                return
            problem = oid_violation(value)
            if problem:
                self.fail(path, f"{name}: {problem}")
                return
        elif u == Universal.RELATIVE_OID:
            if not isinstance(value, RelativeOid):
                self.fail(
                    path,
                    f"{name}: a RELATIVE-OID value is a RelativeOid, not {type(value).__name__}",
                )
                return
            problem = oid_violation(value, relative=True)
            if problem:
                self.fail(path, f"{name}: {problem}")
                return
        elif u in _STRING_TYPES:
            if not isinstance(value, str):
                self.fail(
                    path, f"{name}: a character string value is a str, not {type(value).__name__}"
                )
                return
            problem = _repertoire_violation(u, value)
            if problem:
                self.fail(path, f"{name}: {problem}")
                return
        elif u in (
            Universal.UTC_TIME,
            Universal.GENERALIZED_TIME,
            Universal.DATE,
            Universal.TIME_OF_DAY,
            Universal.DATE_TIME,
            Universal.DURATION,
            Universal.OID_IRI,
            Universal.RELATIVE_OID_IRI,
        ):
            iri = u in (Universal.OID_IRI, Universal.RELATIVE_OID_IRI)
            if not isinstance(value, str):
                what = "an IRI" if iri else "a time"
                self.fail(path, f"{name}: {what} value is a str, not {type(value).__name__}")
                return
            problem = iri_violation(u, value) if iri else time_violation(u, value)
            if problem:
                self.fail(path, f"{name}: {problem}")
                return
        else:
            self.fail(path, f"{name}: UNIVERSAL {u} has no value model in this checker")
            return
        try:
            outside = _outside(kind.constraint, value)
            if outside is not None:
                self.fail(path, f"{name}: {value!r:.80} is {outside}")
                return
        except Asn1Error as exc:
            self.fail(path, f"{name}: {exc}")
            return
        if kind.contains is not None:
            self.contained(kind, value, path, around)

    def contained(self, kind: Primitive, value, path: str, around: _Around | None) -> None:
        """X.682 §11.4: the octets ARE an encoding of `contains`, by the rules the string is written
        with, or by those that ENCODED BY names (§11.6)."""
        rule = self.rule.contents or self.rule
        if kind.encoded_by is not None:
            from .contents import named

            rule = named(kind.encoded_by)
        if isinstance(value, Contained):
            inner = value.value
        elif rule is None:
            oid = " ".join(map(str, kind.encoded_by))
            self.fail(path, f"{kind.name}: ENCODED BY {{{oid}}} is no encoding rule of BCIR's")
            return
        elif isinstance(value, BitString) and value.unused:
            self.fail(path, f"{kind.name}: a CONTAINING bit string holds whole octets (X.682 11.4)")
            return
        else:
            octets = value.octets if isinstance(value, BitString) else bytes(value)
            try:
                inner = read_contents(kind, octets, around, rule)[0]
            except Asn1Error as exc:
                self.fail(
                    path,
                    f"{kind.name}: the octets are not an encoding of the CONTAINING type: {exc}",
                )
                return
        # The enclosing values go with it: a CONTAINING type may be an open type its sibling
        # governs (`extnValue ... CONTAINING EXTENSION.&ExtnType({...}{@extnID})`).
        self.under(rule or self.rule, kind.contains, inner, path + "<contained>", around)

    # -- constructed --

    def record(self, kind, value, path: str, around: _Around | None) -> None:
        if not isinstance(value, dict):
            self.fail(
                path, f"{kind.name}: a SEQUENCE or SET value is a dict, not {type(value).__name__}"
            )
            return
        components = flat_components(kind.components)
        names = {c.name for c in components}
        unknown = sorted(
            k for k in value if k not in names and not str(k).endswith(RESOLVED_SUFFIX)
        )
        if unknown:
            self.fail(path, f"{kind.name}: unknown component(s) {unknown}")
        for violation in (
            additions_violation(kind, value, rule=self.rule, around=around),
            reference_violation(kind, value),
        ):
            if violation:
                self.fail(path, violation)
        here = _Around(kind, value, around)
        for comp in components:
            if comp.name not in value:
                if not may_be_absent(comp):
                    self.fail(path, f"{kind.name}: mandatory component {comp.name!r} is absent")
                continue
            self.check(comp.type, value[comp.name], f"{path}.{comp.name}", here)
        # One left out has its DEFAULT as if that were given (X.680 25.12), and where a relation is in
        # its type, the components around it say whether that is a value of it here (X.682 10.19).
        for comp in related_defaults(kind):
            if comp.name not in value:
                self.default(comp, path, here)

    def default(self, comp: Component, path: str, around: _Around) -> None:
        self.under(_written(self.rule), comp.type, comp.default, f"{path}.{comp.name}", around)

    def collection(self, kind, value, path: str, around: _Around | None) -> None:
        if not isinstance(value, list):
            self.fail(
                path,
                f"{kind.name}: a SEQUENCE OF or SET OF value is a list, not {type(value).__name__}",
            )
            return
        try:
            outside = _outside(kind.constraint, value)
            if outside is not None:
                self.fail(path, f"{kind.name}: {len(value)} element(s) is {outside}")
        except Asn1Error as exc:
            self.fail(path, f"{kind.name}: {exc}")
        for index, item in enumerate(value):
            self.check(kind.element, item, f"{path}[{index}]", around)

    def choice(self, kind: Choice, value, path: str, around: _Around | None) -> None:
        if not (isinstance(value, tuple) and len(value) == 2 and isinstance(value[0], str)):
            self.fail(
                path, f"{kind.name}: a CHOICE value is (alternative, value), not {value!r:.60}"
            )
            return
        name, inner = value
        for alt in flat_components(kind.alternatives):
            if alt.name == name:
                self.check(alt.type, inner, f"{path}:{name}", around)
                return
        self.fail(path, f"{kind.name}: no alternative is named {name!r}")

    def open_type(self, kind: OpenType, value, path: str, around: _Around | None) -> None:
        """X.681 §14: the value is the contained value's complete encoding, or that value itself, in
        `Contained`, which its table must give a type (IF-4g)."""
        if not isinstance(value, Contained):
            if not isinstance(value, (bytes, bytearray)):
                self.fail(
                    path,
                    f"{kind.name}: an open type value is its contained encoding, bytes, not "
                    f"{type(value).__name__}",
                )
                return
            if self.rule.tlv:
                try:
                    decode_one(bytes(value))
                except Asn1Error as exc:
                    self.fail(path, f"{kind.name}: the octets are not one complete encoding: {exc}")
                    return
        elif kind.table is None or not kind.governing:
            self.fail(path, f"{kind.name}: a Contained value needs a table to name its type")
            return
        if kind.table is None:
            return
        # A simple table constraint has the type be that of any object (X.682 10.6 a), a component
        # relation that of one of those selected (10.20).
        rows = self.rows(kind, kind.name, path, around) if kind.governing else kind.table.rows
        if rows is None:
            return
        if isinstance(value, Contained):
            if not rows:
                self.fail(
                    path, f"{kind.name}: a Contained value has its type from a row; none is here"
                )
                return
        elif not rows or not kind.table.complete(kind.governing_fields):
            return  # another object of the set may be meant, one that this version does not know
        self.typed(kind, rows, value, path)

    def typed(self, kind: OpenType, rows, value, path: str) -> None:
        """An open type's value is of a type that one of `rows` has."""
        types: list = []
        for row in rows:
            of = row.get(kind.field)
            if of is not None and not any(of is one or of == one for one in types):
                types.append(of)
        if not types:
            self.fail(
                path,
                f"{kind.name}: the object its table selects has no {kind.field}, so that no value of "
                f"it can be there (X.682 10.6)",
            )
            return
        if len(types) > 1 and isinstance(value, Contained):
            self.fail(path, f"{kind.name}: a Contained value names no type: its rows have several")
            return
        if len(types) == 1:
            self.of_type(kind, types[0], rows, value, path)
            return
        # Octets in octets, each of several types, are asked of each pair once: every type tried anew
        # for what every type outside it holds would be k^n times for n of them.
        key = (id(kind), self.rule, bytes(value), *map(id, rows if kind.governing else ()))
        if key not in self.judged:
            last = None
            for of in types:
                found = self.found(lambda of=of: self.of_type(kind, of, rows, value, path))
                last = found[0] if found else None
                if last is None:
                    break
            self.judged[key] = path, last
        where, last = self.judged[key]
        if last is not None:
            self.fail(
                path,
                f"{kind.name}: a value of none of the types its rows select; the last: "
                f"{path}{last.removeprefix(where)}",
            )

    def of_type(self, kind: OpenType, of: Asn1Type, rows, value, path: str) -> None:
        if isinstance(value, Contained):
            inner = value.value
        else:
            try:
                inner = self.rule.decode(of, bytes(value))
            except Asn1Error as exc:
                self.fail(
                    path,
                    f"{kind.name}: the octets are not a value of the type its row selects: {exc}",
                )
                return
        found = len(self.out)
        self.check(of, inner, path + "<open>", None)
        field = kind.value_field
        if field is not None and len(self.out) == found:
            # The type is what a value field's is said by, and the value that of its object.
            cells = tuple(row[field] for row in rows if field in row and row.get(kind.field) == of)
            self.column(of, cells, inner, path)


def violations(kind: Asn1Type, value, rule: Carrier = DER) -> list[str]:
    """Every way `value` is not a value of `kind` in this version, `[]` for none. Total: a value
    or type this checker cannot inspect is a violation naming why, never an exception. `rule` is
    the one that has the octets in the value, of open types and of contents: a value that was read
    from PER has PER's there."""
    walk = _Walk(rule)
    try:
        walk.check(kind, value, "", None)
    except RecursionError:
        walk.fail("", "the value nests deeper than the checker's stack")
    except Exception as exc:  # noqa: BLE001 -- every exit is a verdict (laws.md L1)
        walk.fail("", f"the checker could not inspect the value: {type(exc).__name__}: {exc}")
    return walk.out


def admits(kind: Asn1Type, value, rule: Carrier = DER) -> bool:
    return not violations(kind, value, rule)


# --- the comparison form -----------------------------------------------------------------------


class _Real:
    """A REAL in comparison form: a base-2 value's bits, so -0.0 differs from 0.0 and NaN equals
    NaN, and a base-10 one's digits, so `Decimal("1.5")` differs from 1.5 (X.680 21.5)."""

    __slots__ = ("key",)

    def __init__(self, value: float | Decimal) -> None:
        if isinstance(value, Decimal):
            negative, digits, exponent = base10_parts(value)
            self.key = f"{'-' if negative else ''}{digits}E{exponent}"
        else:
            self.key = "nan" if math.isnan(value) else float.hex(value)

    def __eq__(self, other) -> bool:
        return isinstance(other, _Real) and self.key == other.key

    def __hash__(self) -> int:
        return hash(self.key)

    def __repr__(self) -> str:
        return f"REAL({self.key})"


def default_violations(comp: Component, around: Enclosing, rule: Carrier = DER) -> list[str]:
    """Why `comp`, which `around`, the SEQUENCE or SET value it is a component of, leaves out, cannot be
    at its DEFAULT there, as `violations` has it: a component relation may refuse that beside one value
    and not beside another (X.680 25.12, X.682 10.19)."""
    walk = _Walk(rule)
    walk.default(comp, "", around)
    return walk.out


def canonical(kind: Asn1Type, value, rule: Carrier = DER):
    """`value` in the form two decodings of one abstract value share: every absent DEFAULT
    filled in (X.680 §25.12 -- a decoder fills it, an encoder may omit it), a SET OF in a fixed
    order (X.680 §28: unordered), the `.resolved` enrichment dropped, REAL by its bits, an
    object identifier as a plain tuple, a bit string with its padding masked and, where its type
    has a NamedBitList, without its trailing 0 bits (X.680 22.7), a DURATION in X.690 11.9.1's
    notation; and what an open type or a string holds that its table or its constraint gives a type,
    in this form too, whether as `Contained` or in the octets of `rule` (X.691 11.2, X.682 11.4)."""
    return _canon(kind, value, 0, None, rule)


def _canon(kind, value, depth: int, around: Enclosing | None, rule: Carrier):
    if isinstance(kind, Reference):
        if depth > MAX_RECURSION:
            return value
        return _canon(kind.resolved(), value, depth + 1, around, rule)
    if isinstance(kind, OpenType):
        value = value.given if isinstance(value, Placed) else value
        told = told_type(kind, around)
        if told is not None:
            inside = _inside(told, value, rule)
            if inside is not None:
                return "CONTAINED", _canon(told, inside.value, depth + 1, None, rule)
    if isinstance(kind, Primitive) and kind.contains is not None:
        # With ENCODED BY the value IS those octets, which no other rule changes (X.682 11.6).
        if kind.encoded_by is not None:
            try:
                value = string_octets(kind, value, rule)
            except Asn1Error:
                return value
        else:
            own = rule.contents or rule
            inside = value
            if not isinstance(value, Contained):
                octets = (
                    value.octets if isinstance(value, BitString) and not value.unused else value
                )
                try:
                    inside = Contained(read_contents(kind, bytes(octets), around, own)[0])
                except (Asn1Error, TypeError):  # no encoding of that: what is there is the octets
                    inside = None
            if inside is not None:
                return "CONTAINED", _canon(kind.contains, inside.value, depth + 1, around, own)
    if isinstance(kind, Primitive):
        if isinstance(value, (float, Decimal)):
            return _Real(value)
        if isinstance(value, BitString):
            octets = bytearray(value.octets)
            if value.unused and octets:
                octets[-1] &= 0xFF ^ ((1 << value.unused) - 1)
            if kind.named_bits:
                value = trimmed_bits(BitString(bytes(octets), value.unused))
                octets = value.octets
            return ("BIT", bytes(octets), value.unused)
        if isinstance(value, (Oid, RelativeOid)):
            return (type(value).__name__, tuple(value))
        if isinstance(value, bytearray):
            return bytes(value)
        if kind.universal == Universal.DURATION and isinstance(value, str):
            parts = duration_parts(value)  # `P1Y0M3D` is `P1Y3D` (X.690 11.9.1 d)
            return value if parts is None else duration_text(parts)
        return value
    if isinstance(kind, (Sequence, Set)) and isinstance(value, dict):
        out = {}
        here = Enclosing(kind, value, around)
        try:  # the octets of a string with ENCODED BY need the types that are told from here
            value = placed(kind, value, rule)
        except Asn1Error:
            pass  # one of them is not told, and the string stays what was given
        for comp in flat_components(kind.components):
            if comp.name not in value:
                if comp.has_default:
                    out[comp.name] = _canon(comp.type, comp.default, depth, here, _written(rule))
                continue
            made = _canon(comp.type, value[comp.name], depth, here, rule)
            if not rule.tlv and has_open_default(kind, comp) and not default_told(comp, here):
                # Octets of `rule`: the DEFAULT's may be the same, but they are DER's, and another value.
                if made == _canon(comp.type, comp.default, depth, here, _written(rule)):
                    made = rule.name, made
            out[comp.name] = made
        return tuple(sorted(out.items()))
    if isinstance(kind, SequenceOf) and isinstance(value, list):
        return tuple(_canon(kind.element, item, depth, around, rule) for item in value)
    if isinstance(kind, SetOf) and isinstance(value, list):
        return ("SET OF",) + tuple(
            sorted((_canon(kind.element, i, depth, around, rule) for i in value), key=repr)
        )
    if isinstance(kind, Choice) and isinstance(value, tuple) and len(value) == 2:
        for alt in flat_components(kind.alternatives):
            if alt.name == value[0]:
                return (value[0], _canon(alt.type, value[1], depth, around, rule))
        return value
    if isinstance(value, bytearray):
        return bytes(value)
    return value


def _written(rule: Carrier) -> Carrier:
    """Whose octets a value has that a module gives, a DEFAULT or a cell of a table, where it is read or
    written by `rule`: DER's in an open type, whose value `rule` writes by itself (X.691 11.2, X.696
    30), and in a string those that are written there, which are what it has under any rule."""
    return DER._replace(contents=rule.contents or rule)


def _inside(of: Asn1Type, value, rule: Carrier) -> Contained | None:
    """What `value`, a `Contained` or the octets of `rule`, holds of the type `of`: None where it is no
    encoding of that, which is compared as the octets it is."""
    if isinstance(value, Contained):
        return value
    try:
        return Contained(rule.decode(of, bytes(value)))
    except (Asn1Error, TypeError):
        return None


def same_value(kind: Asn1Type, a, b, rule: Carrier = DER) -> bool:
    """Whether `a` and `b` are one abstract value of `kind` (`canonical`). The octets in `b` are those
    of `rule`, for one that was read by it; the ones in `a` are DER's."""
    return _one_value(kind, (a, DER), (b, rule))


def _one_value(kind: Asn1Type, *given: tuple[object, Carrier]) -> bool:
    """Whether two values of `kind`, each with the rule whose octets it has in it, are one."""
    try:
        one, other = (canonical(kind, value, rule) for value, rule in given)
    except Exception:  # noqa: BLE001 -- an uncomparable pair is not one value
        return False
    return one == other


__all__ = [
    "NUMERIC",
    "PRINTABLE",
    "RESOLVED_SUFFIX",
    "admits",
    "canonical",
    "default_violations",
    "same_value",
    "violations",
]

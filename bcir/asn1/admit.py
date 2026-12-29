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
  An inner type constraint is asked of the parts of a value, by what it says of each (§51.8), and
  a type constraint on an open type of what its octets are (§51.6). An element that the model does
  not evaluate (a PATTERN, a SETTINGS, a range of times) is a violation naming it wherever a value
  turns on it. A user-defined constraint is a form of comment (X.682 §9 NOTE 1), and says nothing here;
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
canonical forms are equal (what is at its DEFAULT left out, a SET OF's order forgotten, a decoder's
`<name>.resolved` enrichment dropped, REAL's signed zero and NaN made comparable, what an open
type or a string contains compared as that and not as one rule's octets).
"""

from __future__ import annotations

import math
from dataclasses import replace
from decimal import Decimal

from . import constraints as _c
from .codec import NULL, Oid, RelativeOid
from .constraints import all_of as _all
from .constraints import any_of as _any
from .constraints import not_so as _not
from .pdv import external_violation
from .schema import (
    BER,
    DER,
    MAX_RECURSION,
    Asn1Type,
    Carrier,
    Choice,
    Component,
    Contained,
    Enclosing,
    Later,
    OpenType,
    Placed,
    Primitive,
    Reference,
    Sequence,
    SequenceOf,
    Set,
    SetOf,
    additions_violation,
    as_contained,
    contents_rule,
    default_told,
    flat_components,
    has_open_default,
    may_be_absent,
    placed,
    read_contents,
    related_defaults,
    resolve,
    settled_bits,
    string_octets,
    told_type,
)
from .tags import Asn1Error, Universal
from .tlv import decode_one
from .values import (
    TIME_TYPES,
    BitString,
    base10_parts,
    canonical_time,
    iri_violation,
    oid_violation,
    padding_set,
    real_violation,
    time_violation,
    trimmed_bits,
    value_shown,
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


#: What `_by_operands` answers of an element, which is no set operation.
_ELEMENT = object()


def _by_operands(constraint, ask):
    """Whether a value is in the set that `constraint`, a set operation, makes, by what `ask` says of each
    of its operands (X.680 50.1): `_ELEMENT` where it is none. `Extensible` admits its root and its
    additions, THIS version's values, never everything (`permits` is the relay's question)."""
    if constraint is None:
        return True
    if isinstance(constraint, _c.Extensible):
        parts = (constraint.root, constraint.additions)
        return _any(ask(part) for part in parts if part is not None)
    if isinstance(constraint, _c.Union):
        return _any(ask(part) for part in constraint.parts)
    if isinstance(constraint, _c.Intersection):
        return _all(ask(part) for part in constraint.parts)
    if isinstance(constraint, _c.Except):
        # what the two extension roots leave, and what they leave with the additions of each (50.5)
        root = _c.without_extension(constraint)
        return _any(
            _all((each.base is None or ask(each.base), _not(ask(each.excluded))))
            for each in ((root,) if root is constraint else (root, constraint))
        )
    return _ELEMENT


def size_admits(constraint, size: int) -> bool | None:
    """Whether a list of `size` elements is in the value set of `constraint`, None where that turns on
    what the elements are."""
    answer = _by_operands(constraint, lambda part: size_admits(part, size))
    if answer is not _ELEMENT:
        return answer
    return _Walk(DER).admits(constraint.inner, size) if isinstance(constraint, _c.Size) else None


def said_of(listed: "_c.WithComponents", kind: Asn1Type) -> dict[str, tuple]:
    """What an inner type constraint says of each component of `kind`, a SEQUENCE, a SET or a CHOICE, by
    its name: the constraint on its value, or None, and whether it is to be there, or None.

    PRESENT and ABSENT say that themselves. A list that does not begin with `...` says ABSENT too of
    each component it leaves out that can be constrained to be, which is one marked OPTIONAL, and
    every alternative of a CHOICE; and PRESENT of an OPTIONAL one it has without a word (X.680
    51.8.7, 51.8.10)."""
    chosen = isinstance(kind, Choice)
    given = {name: (inner, word) for name, inner, word in listed.components}
    said = {}
    for comp in flat_components(kind.alternatives if chosen else kind.components):
        inner, word = given.get(comp.name, (None, None))
        there = {"PRESENT": True, "ABSENT": False}.get(word)
        if word is None and not listed.partial:
            optional = not chosen and (comp.origin or comp).optional
            if comp.name not in given and (chosen or optional):
                there = False
            elif optional:
                there = True
        said[comp.name] = inner, there
    return said


def _unevaluated(constraint) -> str:
    """The first element of `constraint` that has no answer here, as the module writes it."""
    stack = [constraint]
    while stack:
        node = stack.pop()
        if isinstance(node, _c.FromObjects):
            stack.extend(cell for cell in node.column if isinstance(cell, _c.Constraint))
        elif isinstance(node, _c.Unmodelled):
            return node.text
        elif isinstance(node, _c.WithComponents):
            stack.extend(inner for _, inner, _ in reversed(node.components) if inner is not None)
        elif isinstance(node, _c.WithComponent) and node.inner is not None:
            stack.append(node.inner)
        elif isinstance(node, _c.OfType):  # an element of what constrains that type
            within = getattr(resolve(node.type), "constraint", None)
            if within is not None:
                stack.append(within)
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


# --- the walk ----------------------------------------------------------------------------------


#: What is said of a `Later`, which a relay may carry.
_NONE_OF_THIS = "a later version added, and so no value of this one (X.680 6)"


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
        #: What is wrong with the value, each with whether that is sure, or turns on an element that
        #: this checker does not evaluate.
        self.out: list[tuple[str, bool]] = []
        self.depth = 0
        #: Whose the octets are, of open types and of contents, where the walk now is.
        self.rule = rule
        #: Why a value is one of none of several types, and where that was asked first (`typed`), with the value.
        self.judged: dict[tuple, tuple[str, tuple[str, bool] | None, object]] = {}
        #: Whether a value meets an inner type constraint, with the value, which is kept from being
        #: another's place while its place stands for it here (`parts_meet`).
        self.met: dict[tuple, tuple[object, bool | None]] = {}
        #: The form in which a value is told from others (`canonical`), kept with the value and its type for
        #: the same reason, or None where it has none (`same`).
        self.forms: dict[tuple, tuple[object, Asn1Type, tuple | None]] = {}
        #: The component left out whose DEFAULT the walk is in, with the path to it, and what was found of
        #: each component left out in there, and at what path: None while it is being asked (`default`).
        self.within_default: tuple[Component, str] | None = None
        self.defaults: dict[tuple, tuple[str, list[tuple[str, bool]]] | None] = {}

    def fail(self, path: str, message: str, sure: bool = True) -> None:
        self.out.append((f"{path or '<root>'}: {message}", sure))

    def found(self, check) -> list[tuple[str, bool]]:
        """What `check()` finds, apart."""
        kept, self.out = self.out, []
        try:
            check()
            return self.out
        finally:
            self.out = kept

    # -- constraints --

    def admits(self, constraint, value, kind: Asn1Type | None = None) -> bool | None:
        """Whether `value` is in the value set of `constraint` that THIS version has. `kind` is the type
        of the value, which says when two values with parts are one.

        None when that turns on an element the model does not evaluate (`constraints.Unmodelled`): a
        value inside `SIZE (1..4)` is a value of `SIZE (1..4) | PATTERN "a*"` whatever the pattern
        says, one outside it may be, and of `SIZE (1..4) ^ PATTERN "a*"` it is the other way round."""
        answer = _by_operands(constraint, lambda part: self.admits(part, value, kind))
        if answer is not _ELEMENT:
            return answer
        if isinstance(constraint, _c.FromObjects):
            return constraint.extensible or self.in_column(constraint.column, value, kind)
        if isinstance(constraint, _c.Unmodelled):
            return None
        if isinstance(constraint, _c.Unevaluated):
            return self.parts_meet(constraint, value, kind)
        if isinstance(constraint, _c.Size):
            size = _c.size_of(value)
            return False if size is None else self.admits(constraint.inner, size)
        if isinstance(constraint, _c.PermittedAlphabet):
            if not isinstance(value, str):
                return False
            return _all(_c.character_admitted(constraint.inner, ch) for ch in set(value))
        if isinstance(constraint, _c.SingleValue):
            return self.same(constraint.value, value, kind)
        if isinstance(constraint, _c.RealComponents):
            return isinstance(value, (float, Decimal)) and constraint.known(value)
        if isinstance(constraint, _c.ValueRange):
            return constraint.permits(value)
        raise Asn1Error(f"no admission rule for the constraint {type(constraint).__name__}")

    def in_column(self, cells, value, kind: Asn1Type | None = None) -> bool | None:
        """X.682 10.6 b, c: whether `value`, of the type `kind`, is in one of `cells`, a column of an
        associated table: a value, or a value set as the constraint its values meet. None as in
        `admits` and in `same`."""
        return _any(
            self.admits(cell, value, kind)
            if isinstance(cell, _c.Constraint)
            else self.same(cell, value, kind)
            for cell in cells
        )

    def may_be_in(self, cell, kind: Asn1Type, value, rule: Carrier) -> bool:
        """Whether `value`, with the octets of `rule` in it, is in the `cell` of a column, or may be (`in_column`)."""
        kept, self.rule = self.rule, rule
        try:
            return self.in_column((cell,), value, kind) is not False
        finally:
            self.rule = kept

    def same(self, want, value, kind: Asn1Type | None) -> bool | None:
        """Whether `value`, of the type `kind`, is `want`, a value that the module gives. None where it has
        parts, is not `want` as it stands, and no `kind` says whether two such values are one.

        The form of `value` is made once, however many values it is held against: a value set may name
        many, and a time or a list may be as long as a message."""
        if (kind is None or isinstance(kind, Primitive)) and _same_single(want, value):
            return True
        if kind is None:
            return None if isinstance(value, (dict, list)) else False
        key = (id(kind), id(value), self.rule)
        if key not in self.forms:
            self.forms[key] = value, kind, _form(kind, value, self.rule)
        own, rule = self.forms[key][2], written(self.rule)
        if isinstance(value, Placed):
            want = Placed(want, value.told, rule)
        return own is not None and own == _form(kind, want, rule)

    def parts_meet(self, constraint, value, kind: Asn1Type) -> bool | None:
        """Whether the parts of `value`, a value of `kind`, or the value that its octets are an encoding of,
        are what an inner type constraint or a type constraint says of them (X.680 51.6, 51.8), None as
        in `admits`.

        It is asked once of each value. A string in a string, each under two constraints that say what it
        contains, would be read 2^n times for n of them."""
        whole = value if isinstance(value, (bytes, BitString)) else id(value)
        key = (id(constraint), self.rule, whole)
        if key not in self.met:
            if isinstance(constraint, _c.WithComponents):
                answer = _all(self.listed(constraint, value, kind))
            elif isinstance(constraint, _c.WithComponent):
                answer = _all(self.part(constraint.inner, one, kind.element) for one in value)
            elif isinstance(constraint, _c.Containing):
                of, by = constraint.type, constraint.encoded_by
                string = replace(kind, constraint=None, contains=of, encoded_by=by)
                answer = self.is_one(string, value)
            else:
                answer = self.is_of(constraint.type, value)
            self.met[key] = value, answer
        return self.met[key][1]

    def listed(self, constraint, value, kind: Asn1Type):
        """What `constraint`, a `WithComponents`, says of each component of `value` in turn: whether it is as
        that says. One left out has its DEFAULT as if given (X.680 25.12); of one that is absent the
        constraint on its value says nothing."""
        said = said_of(constraint, kind)
        if isinstance(kind, Choice):
            chosen, held = value
            for alt in flat_components(kind.alternatives):
                inner, there = said[alt.name]
                yield there is None or there == (alt.name == chosen)
                if alt.name == chosen:
                    yield self.part(inner, held, alt.type)
            return
        here = Enclosing(kind, value, None, self.rule)
        for comp in flat_components(kind.components):
            inner, there = said[comp.name]
            yield there is None or there == (comp.name in value)
            if comp.name in value:
                yield self.part(inner, value[comp.name], comp.type, here)
            elif comp.has_default and inner is not None:
                kept, self.rule = self.rule, written(self.rule)
                try:
                    yield self.part(inner, comp.default, comp.type, here)
                finally:
                    self.rule = kept

    def part(self, inner, value, kind: Asn1Type, around: Enclosing | None = None) -> bool | None:
        """Whether `value`, a component or an element of the type `kind`, meets the constraint `inner` that
        an inner type constraint has for it. It applies to the type's extension root alone (50.11);
        that the value is one of the type at all is said elsewhere."""
        if inner is None:
            return True
        kind = resolve(kind)
        value = self.told(kind, value, around)
        own = getattr(kind, "constraint", None)
        if own is not None and self.admits(_c.without_extension(own), value, kind) is False:
            return False
        return self.admits(inner, value, kind)

    def is_one(self, kind: Asn1Type, value) -> bool | None:
        """Whether `value` is one of `kind`, None as in `admits`."""
        found = self.found(lambda: self.check(kind, value, "", None))
        return not found or (False if any(sure for _said, sure in found) else None)

    def told(self, kind: Asn1Type, value, around: Enclosing | None):
        """An open type's `value` with the type that is told of it here: by PER and OER its octets are of that one, and
        what a constraint on it names may be another."""
        of = told_type(kind, around) if isinstance(kind, OpenType) else None
        return value if of is None else Placed(value, of, self.rule)

    def is_of(self, of: Asn1Type, value) -> bool | None:
        """Whether `value`, an open type's, is one of the type `of`. Of one that is told another type its encoding in
        DER is asked, whose tags say which types it is of; its octets by another rule may be of any."""
        if isinstance(value, Placed):
            held = _inside(value.told, value.given, self.rule)
            if held is None or value.told is of:
                value = held or value.given
            else:
                try:
                    octets = BER.encode(value.told, as_contained(value.told, held.value, self.rule))
                except Asn1Error:  # a time that has no such text
                    return self.is_one(of, held.value)
                kept, self.rule = self.rule, BER
                try:
                    return self.is_of(of, octets)
                finally:
                    self.rule = kept
        if isinstance(value, Contained):
            return self.is_one(of, value.value)
        try:
            inner = self.rule.decode(of, bytes(value))
        except Asn1Error:
            return False
        return self.is_one(of, inner)

    def within(self, kind: Asn1Type, value, path: str, said: str) -> None:
        """X.680 49.7: `value`, `said` in a message, is one that the constraint on its type `kind` has, or
        what keeps it from being a known one: that it is outside, or that the answer is an element's
        that this checker does not evaluate, named."""
        try:
            answer = self.admits(kind.constraint, value, kind)
        except Asn1Error as exc:
            self.fail(path, f"{kind.name}: {exc}")
            return
        if answer is None:
            self.fail(
                path,
                f"{kind.name}: whether {said} is within {kind.constraint} turns on "
                f"{_unevaluated(kind.constraint)}, which this checker does not evaluate",
                sure=False,
            )
        elif not answer:
            self.fail(path, f"{kind.name}: {said} is outside the constraint {kind.constraint}")

    # -- types --

    def under(self, rule: Carrier, kind: Asn1Type, value, path: str, around) -> None:
        """`check`, of a value whose octets are `rule`'s."""
        kept, self.rule = self.rule, rule
        try:
            self.check(kind, value, path, around)
        finally:
            self.rule = kept

    def check(self, kind: Asn1Type, value, path: str, around: Enclosing | None) -> None:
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
        elif isinstance(kind, (SequenceOf, SetOf)):
            self.collection(kind, value, path, around)
        elif isinstance(kind, (Sequence, Set, Choice, OpenType)):
            if isinstance(kind, Choice):
                self.choice(kind, value, path, around)
            elif isinstance(kind, OpenType):
                self.open_type(kind, value, path, around)
            else:
                self.record(kind, value, path, around)
            if kind.constraint is not None and len(self.out) == found:
                self.within(kind, self.told(kind, value, around), path, "the value")
        else:
            self.fail(path, f"{type(kind).__name__}: no value model in this checker")
        if getattr(kind, "table_values", None) is not None and len(self.out) == found:
            self.table(kind, value, path, around)

    def table(self, kind: Asn1Type, value, path: str, around: Enclosing | None) -> None:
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

    def rows(self, relation, name: str, path: str, around: Enclosing | None) -> list[dict] | None:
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
            wanted.append((column, *there, place.rule or DER))
        rows = [
            row
            for row in relation.table.rows
            if all(f in row and self.may_be_in(row[f], *there) for f, *there in wanted)
        ]
        if not rows and not relation.table.extensible:
            values = ", ".join(f"{column} {value!r:.40}" for column, _, value, _ in wanted)
            self.fail(path, f"{name}: no row of its inextensible table has {values} (X.682 10.19)")
            return None
        return rows

    def column(self, kind: Asn1Type, cells, value, path: str) -> None:
        """X.682 10.6 b, c: `value`, of the type `kind`, is in one of the `cells` of a column."""
        answer = self.in_column(cells, value, kind)
        if answer is None:
            self.fail(
                path,
                f"{kind.name}: whether {value!r:.80} is in a value set of its table turns on an element that "
                f"this checker does not evaluate",
                sure=False,
            )
        elif not answer:
            self.fail(path, f"{kind.name}: {value!r:.80} is in no row of its table (X.682 10.6 b)")

    # -- primitives --

    def primitive(self, kind: Primitive, value, path: str, around: Enclosing | None) -> None:
        u = kind.universal
        name = kind.name
        if isinstance(value, Contained) and kind.contains is not None:
            if kind.constraint is not None:  # no notation has both (X.682 11.3)
                try:
                    octets = string_octets(kind, value, self.rule)
                except Asn1Error as exc:
                    self.fail(path, f"{name}: {exc}")
                    return
                found = len(self.out)
                self.within(kind, octets, path, f"{octets!r:.80}")
                if len(self.out) != found:
                    return
            self.contained(kind, value, path, around)
            return
        if u == Universal.BOOLEAN:
            if not isinstance(value, bool):
                self.fail(path, f"{name}: a BOOLEAN value is a bool, not {type(value).__name__}")
                return
        elif u in (Universal.INTEGER, Universal.ENUMERATED):
            if isinstance(value, Later):
                self.fail(path, f"{name}: {value} is an item that {_NONE_OF_THIS}")
                return
            if isinstance(value, bool) or not isinstance(value, int):
                self.fail(path, f"{name}: the value is an int, not {type(value).__name__}")
                return
            if u == Universal.ENUMERATED and kind.enumeration:
                root = {number for _, number in kind.enumeration}
                additions = {number for _, number in (kind.enum_extension or ())}
                if value not in root and value not in additions:
                    where = "root or additions" if kind.enum_extensible else "enumeration"
                    self.fail(
                        path, f"{name}: {value_shown(value)} is in neither its {where} (X.680 20)"
                    )
                    return
        elif u == Universal.REAL:
            problem = real_violation(value)
            if problem:
                self.fail(path, f"{name}: {problem}")
                return
        elif u == Universal.NULL:
            if value is not NULL:
                self.fail(
                    path, f"{name}: the value of a NULL is codec.NULL, not {value_shown(value)}"
                )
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
        found = len(self.out)
        self.within(kind, value, path, value_shown(value))
        if kind.contains is not None and len(self.out) == found:
            self.contained(kind, value, path, around)

    def contained(self, kind: Primitive, value, path: str, around: Enclosing | None) -> None:
        """X.682 §11.4: the string IS an encoding of `contains`, by the rules it is written with, or by
        those that ENCODED BY names (§11.6)."""
        rule = contents_rule(kind, self.rule)
        if isinstance(value, Contained):
            inner = value.value
        elif rule is None:
            oid = " ".join(map(str, kind.encoded_by))
            self.fail(path, f"{kind.name}: ENCODED BY {{{oid}}} is no encoding rule of BCIR's")
            return
        else:
            try:
                inner = read_contents(kind, value, around, rule)[0]
            except Asn1Error as exc:
                what = "bits" if isinstance(value, BitString) else "octets"
                self.fail(
                    path,
                    f"{kind.name}: the {what} are not an encoding of the CONTAINING type: {exc}",
                )
                return
        # The enclosing values go with it: a CONTAINING type may be an open type its sibling
        # governs (`extnValue ... CONTAINING EXTENSION.&ExtnType({...}{@extnID})`).
        self.under(rule or self.rule, kind.contains, inner, path + "<contained>", around)

    # -- constructed --

    def record(self, kind, value, path: str, around: Enclosing | None) -> None:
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
            self.fail(path, f"{kind.name}: unknown component(s) {value_shown(unknown)}")
        for violation in (
            additions_violation(kind, value, rule=self.rule, around=around),
            external_violation(kind, value, self.rule),
        ):
            if violation:
                self.fail(path, violation)
        here = Enclosing(kind, value, around, self.rule)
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

    def default(self, comp: Component, path: str, around: Enclosing) -> None:
        """What is wrong with the DEFAULT that `comp` has where it is left out. A DEFAULT is the same wherever
        it stands, and so is what is left out at one place in it. That is asked once, and told again by the
        first thing found: n of them, each in every other, would be asked n! times. One that is met again
        while it is being asked has no end."""
        own, key = f"{path}.{comp.name}", None
        if self.within_default is not None:
            owner, start = self.within_default
            key = id(owner), path.removeprefix(start), id(comp), self.rule
            if key in self.defaults:
                asked = self.defaults[key]
                if asked is None:
                    self.fail(
                        own, "its DEFAULT has it left out in turn, and so no end (X.680 3.8.61)"
                    )
                    return
                where, found = asked
                self.out += [(own + said.removeprefix(where), sure) for said, sure in found[:1]]
                return
            self.defaults[key] = None
        kept, self.within_default = self.within_default, (comp, own)
        rule = written(self.rule)
        try:
            found = self.found(lambda: self.under(rule, comp.type, comp.default, own, around))
        finally:
            self.within_default = kept
        if key is not None:
            self.defaults[key] = own, found
        self.out += found

    def collection(self, kind, value, path: str, around: Enclosing | None) -> None:
        if not isinstance(value, list):
            self.fail(
                path,
                f"{kind.name}: a SEQUENCE OF or SET OF value is a list, not {type(value).__name__}",
            )
            return
        try:
            sized = size_admits(kind.constraint, len(value))
        except Asn1Error as exc:
            self.fail(path, f"{kind.name}: {exc}")
            sized = True
        if sized is False:
            count = f"{len(value)} element(s)"
            self.fail(path, f"{kind.name}: {count} is outside the constraint {kind.constraint}")
        found = len(self.out)
        for index, item in enumerate(value):
            self.check(kind.element, item, f"{path}[{index}]", around)
        if sized is None and len(self.out) == found:  # it turns on the elements, each of its type
            self.within(kind, value, path, "the list")

    def choice(self, kind: Choice, value, path: str, around: Enclosing | None) -> None:
        if isinstance(value, tuple) and len(value) == 2 and isinstance(value[0], Later):
            self.fail(path, f"{kind.name}: {value[0]} is an alternative that {_NONE_OF_THIS}")
            return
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
        self.fail(path, f"{kind.name}: no alternative is named {value_shown(name)}")

    def open_type(self, kind: OpenType, value, path: str, around: Enclosing | None) -> None:
        """X.681 §14: the value is the contained value's complete encoding, or that value itself, in
        `Contained`, which its table or its constraint must give a type (IF-4g). That it is of the type which a
        constraint names is asked with the rest of that (`within`)."""
        named = told_type(kind, None)  # by its constraint, whatever is around it (X.680 51.6)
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
        elif (kind.table is None or not kind.governing) and named is None:
            self.fail(
                path,
                f"{kind.name}: a Contained value needs a table or a constraint to name its type",
            )
            return
        if kind.table is None:
            return
        # A simple table constraint has the type be that of any object (X.682 10.6 a), a component
        # relation that of one of those selected (10.20).
        rows = self.rows(kind, kind.name, path, around) if kind.governing else kind.table.rows
        if rows is None:
            return
        if isinstance(value, Contained) and named is None:
            if not rows:
                self.fail(
                    path, f"{kind.name}: a Contained value has its type from a row; none is here"
                )
                return
        elif not isinstance(value, Contained) or told_type(kind, around) is named:
            if not rows or not kind.table.complete(kind.governing_fields):
                return  # another object of the set may be meant, one that this version does not know
        self.typed(kind, rows, value, path)

    def typed(self, kind: OpenType, rows, value, path: str) -> None:
        """An open type's value is of a type that one of `rows` has."""
        types = [way.type for way in kind.table.types(rows, kind.field)]
        if not types:
            self.fail(
                path,
                f"{kind.name}: the object its table selects has no {kind.field}, so that no value of "
                f"it can be there (X.682 10.6)",
            )
            return
        held = isinstance(value, Contained)
        if len(types) > 1 and held and told_type(kind, None) is None:
            self.fail(path, f"{kind.name}: a Contained value names no type: its rows have several")
            return
        if len(types) == 1:
            self.of_type(kind, types[0], rows, value, path)
            return
        # Octets in octets, each of several types, are asked of each pair once: every type tried anew
        # for what every type outside it holds would be k^n times for n of them.
        whole = id(value) if held else bytes(value)
        key = (id(kind), self.rule, whole, *map(id, rows if kind.governing else ()))
        if key not in self.judged:
            last, sure = None, True
            for of in types:
                found = self.found(lambda of=of: self.of_type(kind, of, rows, value, path))
                if not found:
                    last = None
                    break
                last, sure = found[0][0], sure and any(one for _said, one in found)
            self.judged[key] = path, None if last is None else (last, sure), value
        where, last, _whose_id = self.judged[key]
        if last is not None:
            self.fail(
                path,
                f"{kind.name}: a value of none of the types its rows select; the last: "
                f"{path}{last[0].removeprefix(where)}",
                sure=last[1],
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


def violations(
    kind: Asn1Type, value, rule: Carrier = DER, around: Enclosing | None = None
) -> list[str]:
    """Every way `value` is not a value of `kind` in this version, `[]` for none. Total: a value
    or type this checker cannot inspect is a violation naming why, never an exception. `rule` is
    the one that has the octets in the value, of open types and of contents: a value that was read
    from PER has PER's there. What a component relation has the value be beside others is asked
    where the SEQUENCE or SET value `around` it is given."""
    walk = _Walk(rule)
    try:
        walk.check(kind, value, "", around)
    except RecursionError:
        walk.fail("", "the value nests deeper than the checker's stack")
    except Exception as exc:  # noqa: BLE001 -- every exit is a verdict (laws.md L1)
        walk.fail("", f"the checker could not inspect the value: {type(exc).__name__}: {exc}")
    return [said for said, _sure in walk.out]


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
    return [said for said, _sure in walk.out]


def canonical(kind: Asn1Type, value, rule: Carrier = DER):
    """`value` in the form two decodings of one abstract value share: every component at its DEFAULT
    left out (X.680 §25.12 -- a decoder fills it in, an encoder may omit it), a SET OF in a fixed
    order (X.680 §28: unordered), the `.resolved` enrichment dropped, REAL by its bits, an
    object identifier as a plain tuple, a bit string with its padding masked and, where its type
    has a NamedBitList, without its trailing 0 bits (X.680 22.7), a time in X.690 11.7's to 11.9's
    notation; and what an open type or a string holds that its table or its constraint gives a type,
    in this form too, whether as `Contained` or in the octets of `rule` (X.691 11.2, X.682 11.4)."""
    return _canon(kind, value, 0, None, rule)


def _canon(kind, value, depth: int, around: Enclosing | None, rule: Carrier):
    if isinstance(kind, Reference):
        if depth > MAX_RECURSION:
            return value
        return _canon(kind.resolved(), value, depth + 1, around, rule)
    if isinstance(kind, OpenType):
        told = None
        if isinstance(value, Placed):
            value, told = value[:2]
        if told is None:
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
                try:
                    inside = Contained(read_contents(kind, value, around, own)[0])
                except Asn1Error:  # no encoding of that: what is there is the string
                    inside = None
            if inside is not None:
                return "CONTAINED", _canon(kind.contains, inside.value, depth + 1, around, own)
    if isinstance(kind, Primitive):
        if isinstance(value, Later):
            return value.canonical()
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
        if kind.universal in TIME_TYPES and isinstance(value, str):
            try:  # `P1Y0M3D` is `P1Y3D` (X.690 11.9.1 d), and `9207221321Z` is `920722132100Z` (11.8)
                return canonical_time(kind.universal, value)
            except Asn1Error:
                return value  # no time, or a local one, which is but its text
        return value
    if isinstance(kind, (Sequence, Set)) and isinstance(value, dict):
        out = {}
        here = Enclosing(kind, value, around, rule)
        try:  # the octets of a string with ENCODED BY need the types that are told from here
            value = placed(kind, value, rule)
        except Asn1Error:
            pass  # one of them is not told, and the string stays what was given
        for comp in flat_components(kind.components):
            if comp.name not in value:
                continue
            made = _canon(comp.type, value[comp.name], depth, here, rule)
            if comp.has_default and made == _canonical_default(kind, comp, depth, here, rule):
                # Octets of `rule` can be the DEFAULT's own, which are DER's, and another value.
                if rule.tlv or not has_open_default(kind, comp) or default_told(comp, here):
                    continue
            out[comp.name] = made
        return tuple(sorted(out.items()))
    if isinstance(kind, SequenceOf) and isinstance(value, list):
        return tuple(_canon(kind.element, item, depth, around, rule) for item in value)
    if isinstance(kind, SetOf) and isinstance(value, list):
        return ("SET OF",) + tuple(
            sorted((_canon(kind.element, i, depth, around, rule) for i in value), key=repr)
        )
    if isinstance(kind, Choice) and isinstance(value, tuple) and len(value) == 2:
        if isinstance(value[0], Later):
            octets = value[1]
            return value[0].canonical(), bytes(octets) if isinstance(octets, bytearray) else octets
        for alt in flat_components(kind.alternatives):
            if alt.name == value[0]:
                return (value[0], _canon(alt.type, value[1], depth, around, rule))
        return value
    if isinstance(value, bytearray):
        return bytes(value)
    return value


def _canonical_default(kind, comp, depth: int, here: Enclosing, rule: Carrier):
    """The canonical form of `comp`'s DEFAULT in the value at `here` of the SEQUENCE or SET `kind`. A component
    that nothing beside it tells a type to keeps it for each rule: for n DEFAULTs, one in another, it would be made
    2^n times."""
    rule = written(rule)
    if any(one is comp for one in related_defaults(kind)):
        return _canon(comp.type, comp.default, depth, here, rule)
    kept = comp.__dict__.get("_canonical_defaults")
    if kept is None:
        kept = {}
        object.__setattr__(comp, "_canonical_defaults", kept)
    if rule not in kept:
        kept[rule] = _canon(comp.type, comp.default, 0, None, rule)
    return kept[rule]


def written(rule: Carrier) -> Carrier:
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
    one = _form(kind, a, DER)
    return one is not None and one == _form(kind, b, rule)


def _form(kind: Asn1Type, value, rule: Carrier) -> tuple | None:
    """`canonical` of `value`, None where it has no such form, which is then no value of `kind`. How much stack is left
    says nothing of the value: that it is not enough for it goes on to who asked (`schema.one_message`)."""
    try:
        return (canonical(kind, value, rule),)
    except RecursionError:
        raise
    except Exception:  # noqa: BLE001 -- what cannot be compared is not one value with another
        return None


def found_in(kind: Asn1Type, value, rule: Carrier):
    """A test of whether `value`, of the type `kind` and with the octets of `rule` in it, is in a cell of a
    table's column, or may be (`in_column`)."""
    walk = _Walk(rule)
    return lambda cell: walk.may_be_in(cell, kind, value, rule)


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

"""cgen — an ASN.1 module compiled to straight-line C codecs.

BCIR's C rail decodes ASN.1 through *plans*: `bcir_oer.c` and `bcir_per_plan.c` walk a field
table a caller fills in from the write plan, and `bcir_emit.c` interprets the plan to encode.
That is the right design for a decoder that must serve every schema from one freestanding
binary, and it is the design every table-driven ASN.1 toolkit shares -- including FFASN1, the
codec behind the one published measurement this module exists to re-run (Bittl et al. 2015,
docs/research/BCIR_ITS_ASN1_BINARY_STUDY.md). An interpreter pays for its generality on every
field: a dispatch on the field kind, a load of the bounds, a loop over a table. A hand-written
binary codec pays none of it, and "binary encoding is faster than ASN.1" is, in large part, a
measurement of that difference.

**This compiles the dispatch away.** The schema is known when the codec is built, so every
decision a plan interpreter makes per field -- which width, which bounds, which alternative
numbering, whether a preamble exists -- is made once, here, and the C that comes out is the
sequence of loads and stores the encoding needs and nothing else: one function per constructed
type, fixed widths as constants, presence bits as literal masks. What remains is the work the
ENCODING asks for, which is what a comparison between encodings should measure.

**One value model, every rule.** `CModel` assigns every type reachable from the roots one C
type, and every rule's codec reads and writes that same struct. So a COER encoder, a UPER
encoder and a V1.1.1-binary encoder of the transcription module start from identical bytes in
memory, and a difference in their cost is a difference of encoding rule -- never of data model.

* INTEGER: the narrowest `uintN_t`/`intN_t` holding the type's value set (`uint64_t` for a
  semi-constrained one, `int64_t` for an unconstrained or extensible one). With `wide`, an
  unconstrained INTEGER, which no bound limits, is `P_octets` instead: its minimal two's
  complement octets, big-endian (X.690 8.3.2), any length -- an X.509 serial number's twenty.
* ENUMERATED: the enumerator's NUMBER (BCIR's value convention on every rail), in a `uint32_t`, or
  in an `int64_t` where a number of the type asks for one.
* OCTET STRING: `prefix_octN` (an `N`-octet array in a struct) when the SIZE is fixed, else
  `prefix_octets`, a `(pointer, length)` view. A byte-aligned decoder points the view INTO the
  input -- zero copy -- and UPER, whose strings start at any bit, copies into the arena.
* REAL: `float` or `double` where its constraint fits IEEE 754 binary32 or binary64 (X.696 12.2,
  12.3); any other REAL is `P_octets`, its contents octets of X.690 8.5 in 11.3's one spelling.
* OBJECT IDENTIFIER, RELATIVE-OID, OID-IRI, RELATIVE-OID-IRI: `prefix_octets`, the contents octets of
  X.690 8.19 to 8.22, which of an IRI are its text in UTF-8.
* DATE, TIME-OF-DAY, DATE-TIME: a struct of the numbers that the value notation has, and of a DATE-TIME
  the other two. DURATION: a struct of its elements, `has_<name>` for each that is there, and of how many
  digits a fraction has and which (`number_of_digits`, 0 where there is none, and `fractional_value`). A
  zero element that is not the last is written by no rule, and what is read has none (X.690 11.9.1).
* SEQUENCE: a struct, `has_<name>` before each OPTIONAL component. One with a DEFAULT holds its
  value always; but where the components beside it tell the type of an open type in the DEFAULT,
  which is then another value by each key and by some none, it has a `has_<name>` too. NULL is
  nothing but the `has_<name>` of an OPTIONAL one, and a root that is one a struct without a value.
* SEQUENCE OF: `{ size_t n; T *v; }`, the elements contiguous; of NULL `{ size_t n; }`.
* CHOICE: `{ uint32_t tag; union { ... } u; }`, `tag` the alternative's index in definition
  order, named by `PREFIX_<Type>_<alternative>` constants.
* A recursive reference (`schema.Reference`, the front end's back-edge) is a POINTER, so every
  struct has a finite size.
* A name is the module's with `_` for `-`, and with a `_` behind it where C has a meaning of its own for
  that, or the file: a component `int`, or `has-a` beside an OPTIONAL `a`. A type's is numbered then.

**No heap.** A decoder takes a caller's arena (`prefix_arena`, a bump allocator over caller
memory, which may start at any address) for the three things that need storage beyond the
struct -- SEQUENCE OF elements, recursion targets, and UPER's unaligned strings -- and never
calls an allocator. Running out is a status, not a crash. Recursion is bounded by
`PREFIX_MAX_DEPTH`, and what a message may say without a bit for it -- the elements of a
`SEQUENCE OF NULL`, under UPER the characters of an alphabet of one -- by `PREFIX_MAX_EMPTY` in all.

**Total and canonical.** Every decoder is a trust-boundary decoder: every read is bounds-
checked, every count is checked against what the input can hold before anything is allocated,
and only the CANONICAL spelling of a value is accepted (X.696 §31, X.691's canonical PER, the
binary rule's minimal IntX) -- a decoder that accepted two spellings of one value would let a
peer choose the octets a digest is taken over (laws.md, Class A). The parity tests hold every
codec to the oracle: the same octets out, the same values back, and a refusal wherever the
oracle refuses.

**Canonical out; what a peer may write in, by an entry point of its own.** A protocol that names
BER or BASIC-PER lets its peers choose among spellings, so beside the decoder of the canonical form
there is one of that rule: `prefix_der_decode_T` reads BER, as `prefix_der_decode_der_T` does not,
and with `generate(..., basic=True)` a `prefix_<rule>_decode_basic_T` for each PER rule reads
BASIC-PER. `per.py` lists what that decoder reads, with the clauses of X.691. Both are one function
over one bit reader, whose `basic` says which it is: a second copy would be as long as the codec and
could disagree with the first. The flag is asked only where a test for the canonical spelling has
failed, so octets in the canonical spelling cost what they did; and an open type, an extension
addition and an encoding inside a string are read by the rule of the encoding around them. The caller
chooses by the entry point, not by an argument that could be passed wrong, and a file generated
without `basic` has neither. The encoders write the canonical form alone, so a relay that must send
a message on as it came keeps the octets.

**What a later version added** is no error to a decoder, and a relay may send it on in the transfer
syntax that it came in (X.680 6, `schema.Later`). An item of an ENUMERATED is its number under COER,
BER and DER, whoever has a name for it. For the rest there is a value with `generate(..., later=True)`,
and without it the decoder's answer is `P_E_LIMIT`. An alternative of a CHOICE is `u.later_` in the
struct, a `prefix_later`: what tells it from the others in the syntax it came in, its octets, and that
syntax. An item that PER sent is one of the last 65536 numbers of the C type, of which 16384 each stand
for the indices of one of PER's four syntaxes. So an encoder knows what it may send on (`P_sends_on`),
and answers `P_E_VALUE` to any other. What a basic decoder read may be no canonical encoding, and only
the encoder of BASIC-PER, `prefix_<rule>_encode_basic_T`, which there is with `basic` then, sends it on.
An untagged CHOICE to which a later version adds has every tag that is none of what could be in its
place (X.680 52.7), and an encoder refuses an alternative that a decoder would take for one of those.

**Refusal is at generation time.** A construct this compiler does not translate -- a TIME, a
DEFAULT of a recursive type, a SEQUENCE whose presence bits PER sends in fragments -- raises
`Asn1Error` naming it, when the C is generated. A codec that silently skipped a construct would
disagree with the oracle on exactly the values that use it, and the parity test would report an
unexplained byte rather than the missing feature it is.

**What a BIT STRING contains is bits.** The struct has the string, and no codec opens it. The octets of
`prefix_<rule>_encode_T` are what a contents constraint (X.682 11) asks for, but under UPER, where the
encoding in a BIT STRING has no padding (X.691 11.1.3.2). So a root that a BIT STRING of the module
contains has `prefix_uper_encode_bits_T` and `prefix_uper_decode_bits_T` too, with a number of bits in
the place of the number of octets.

The rules:

* `COER`: X.696 CANONICAL-OER -- the rule IEEE 1609.2 and the published ASN.1 editions of
  TS 103 097 adopted for the security envelope.
* `UPER`: X.691 CANONICAL-PER, UNALIGNED.
* `ByteRule(...)`: a TLS-style presentation-language rule of the kind TS 103 097 V1.1.1
  defines -- a one-octet type code before every CHOICE, an IntX length before every
  variable-length vector, everything else fixed-width big-endian. `its_security.V111_RULE`
  is V1.1.1's.

An encoding X.692 defines rather than names is compiled by this module's two ECN backends:
`cgen_ecn_codec.py` writes the plan of a specification as tables for `runtime/c/bcir_ecn_codec.c`,
which encodes and decodes; the one before it, `cgen_ecn.py` over `runtime/c/bcir_ecn.c`, compiles
an encoding object set of the rail that writes only.
"""

from __future__ import annotations

import functools
import math
import re
from dataclasses import dataclass, field

from .schema import Primitive
from .tags import MAX_TAG_NUMBER, Asn1Error, Universal
from .values import (
    CONTENTS_CODECS,
    DURATION_ELEMENTS,
    MAX_DECIMAL_DIGITS,
    canonical_time,
    duration_parts,
)

#: How many recursive references one value may pass through in a generated decoder. The
#: Python rails allow `schema.MAX_RECURSION`; a C decoder recursing on attacker-chosen depth
#: needs a bound on its own stack, and a certificate signed by a certificate signed by a
#: certificate is already further than any security envelope goes.
MAX_DEPTH = 8


#: How many values are told apart by an expression that names each of them. C11 5.2.4.1 promises 63 levels
#: of parentheses, and a compiler may stop at not many more.
_FEW = 63


def _enum_word(k: "CType", lv: str) -> str:
    """An enumerator `lv` as an unsigned number: one below 0 is then past every enumeration that starts at 0."""
    return f"(uint64_t){lv}" if k.ctype == "int64_t" else lv


def _enum_literal(k: "CType", n: int) -> str:
    """An enumerator's number as a C literal of its type: unsigned in `uint32_t`, signed (and
    INT64_MIN spelled as an expression) in the long form's `int64_t`."""
    return _c_int(n) if k.ctype == "int64_t" else f"{n}u"


#: The transfer syntaxes that the generated C tells apart where a later version added something, by the name that
#: `Later.syntax` has for each, as the C names them, `PREFIX_SYNTAX_...`, and numbers them, from 1 on: a canonical one
#: has an odd number, and the basic one of its variant the next.
_SYNTAXES = {
    "CANONICAL-PER, UNALIGNED": "UPER",
    "BASIC-PER, UNALIGNED": "BASIC_UPER",
    "CANONICAL-PER, ALIGNED": "APER",
    "BASIC-PER, ALIGNED": "BASIC_APER",
    "DER": "DER",
    "BER": "BER",
    "CANONICAL-OER": "COER",
}
#: Of the first four, PER's, the C type of an ENUMERATED has as many numbers each for the indices of X.691 14.3.
_LATER_ITEMS = 1 << 14
_ITEM_NUMBERS = 4 * _LATER_ITEMS


def _tag_key(tag) -> int:
    """A tag as `prefix_later.key` has it: its class in the highest two of 64 bits, and its number."""
    return int(tag.cls) << 62 | tag.number


def _none_of(var: str, tags) -> str:
    """C that answers P_E_VALUE where `var`, a tag (`_tag_key`), is one of `tags`."""
    keys = sorted({_tag_key(tag) for tag in tags})
    if not keys:
        return ""
    cases = "".join(f"  case UINT64_C(0x{key:x}):\n" for key in keys)
    return f"  switch ({var}) {{\n{cases}    return P_E_VALUE;\n  default:\n    break;\n  }}\n"


def _later_items(k: "CType") -> tuple[str, int]:
    """With `CModel.later`, the first of the last numbers of the C type of the extensible ENUMERATED `k`, which stand
    for the items that a later version added and PER sent, by index and not by number: C's name for it, and it."""
    first = _ctype_range(k.ctype)[1] + 1 - _ITEM_NUMBERS
    return ("P_LATER_ITEM_I64" if k.ctype == "int64_t" else "P_LATER_ITEM_U32"), first


_ALIGNED_CALL = re.compile(
    r"\bP_(put|get)_(ulen|uvar|svar|frag|piece)\(|\bP_(skip_frag|list_more)\("
)


def _aligned_calls(body: str) -> str:
    """An APER body: every unconstrained length, semi-constrained or unconstrained number and
    fragment header called through its octet-aligned twin (`P_put_ulen_a` ...), which pads to an
    octet with zero bits first, and on reading refuses a set pad bit, as the oracle's
    `BitReader.align` does (X.691 11.1.4, 11.7, 11.8, 11.9.3.5-11.9.3.8)."""
    return _ALIGNED_CALL.sub(
        lambda m: f"P_{m.group(1)}_{m.group(2)}_a(" if m.group(1) else f"P_{m.group(3)}_a(", body
    )


def _sizes_of(k: "CType") -> tuple:
    from .constraints import size_ranges

    return size_ranges(k.asn1.constraint)


def _oer_sizes(k: "CType") -> tuple:
    """The same for what COER sends of named bits (X.696 31.6, `oer._sent_bits`): one range, and none of a SIZE with a
    marker."""
    from .constraints import effective_size_constraint

    low, high = effective_size_constraint(k.asn1.constraint)
    return ((low or 0, high),)


def _least_size(runs: tuple, n: str) -> str:
    """C that raises `n`, a count of bits, to the least size of `runs` that holds as many: what
    `constraints.size_carrying` answers."""
    out = ""
    if len(runs) == 1:
        low = runs[0][0]
        return f"  if ({n} < {low}u) {n} = {low}u;\n" if low else ""
    for low, high in runs:
        raised = f"{{ if ({n} < {low}u) {n} = {low}u; }}" if low else "{ }"
        test = "" if high is None else f"if ({n} <= {high}u) "
        out += f"{'  else ' if out else '  '}{test}{raised}\n"
        if high is None:
            break
    return out


def _bits_check(lv: str) -> str:
    """A BIT STRING value an encoder writes: octets behind any bit, and no padding bit set --
    values.padding_set, which every oracle encoder refuses."""
    return (
        f"  if ({lv}.n != 0u && {lv}.p == NULL) return P_E_VALUE;\n"
        f"  if (!P_pad_clear({lv}.p, {lv}.n)) return P_E_VALUE;\n"
    )


@dataclass(frozen=True)
class ByteRule:
    """A schema-directed byte rule in the style of TS 103 097 V1.1.1's presentation language.

    `type_codes` maps a CHOICE type's name to its alternatives' one-octet type codes; every
    CHOICE reachable from a root must be listed, and an alternative without a code cannot be
    encoded. Vectors (SEQUENCE OF, and an OCTET STRING whose SIZE is not fixed) carry their
    length in OCTETS as an IntX; `(0..MAX)` integers are IntX values; every other INTEGER is
    a fixed-width big-endian word the width of its range (`intx_max` bounds the IntX code).
    """

    name: str
    type_codes: dict
    intx_max: int = (1 << 56) - 1


COER = "coer"
UPER = "uper"
#: CANONICAL-PER ALIGNED (X.691): UPER's fields, octet-aligned where 11.1.4 says -- before an
#: unconstrained or semi-constrained number, a length, an octet string past two octets, a BIT
#: STRING past 16 bits, a string past 16 bits -- with 11.5.7's constrained whole numbers and
#: 30.5.2's character widths rounded to a power of two (IF-5a).
APER = "aper"


def _carrier(rule):
    """How `rule` has one value inside another's encoding (`schema.Carrier`)."""
    from . import oer, per, schema

    if rule == COER:
        return oer.carrier(oer.OerRules.CANONICAL)
    if rule in (UPER, APER):
        aligned = per.PerVariant.ALIGNED if rule == APER else per.PerVariant.UNALIGNED
        return per.carrier(aligned, per.PerRules.CANONICAL)
    return schema.DER


def _default_sym(m: "CMember", rule) -> str:
    """The constant that `rule` has the DEFAULT of `m` in."""
    return m.default_sym if m.default_in is None else f"{m.default_sym}_{_rule_name(rule)}"


def _default_value(m: "CMember", rule):
    """The DEFAULT of `m` as `rule` has it: an open type in it holds the octets of the rule that the
    whole is written by (X.691 11.2, X.696 30), and the schema's are DER."""
    if m.default_in is None:
        return m.default_value
    if rule is None:
        raise Asn1Error(
            f"cgen: the DEFAULT of {m.name} has an open type in it, whose octets are each rule's own: "
            f"name the rule"
        )
    from .schema import default_by

    try:
        return default_by(m.default_in, m.comp, _carrier(rule))
    except Asn1Error as untold:
        raise Asn1Error(
            f"cgen: the DEFAULT of {m.name} has an open type in it, and nothing tells which of its "
            f"values that is, for {_rule_name(rule)} to have octets of its own for"
        ) from untold


def _is_key(g: "CMember | None") -> bool:
    """Whether a generated decoder reads a table's key from the member `g`: a mandatory or OPTIONAL INTEGER
    of the extension root."""
    return (
        g is not None
        and g.addition is None
        and not g.default
        and not g.pointer
        and g.kind.kind == "int"
    )


def _keys_of(kind, ranges) -> dict[tuple, list]:
    """The rows of the open type `kind`'s table by the values that they have for the components that tell its
    type, C integers within `ranges`: a row with another is one that no decoded INTEGER equals."""
    matches: dict[tuple, list] = {}
    for row in kind.table.rows:
        key = tuple(row.get(column) for column in kind.governing_fields)
        if all(type(v) is int and low <= v <= high for v, (low, high) in zip(key, ranges)):
            matches.setdefault(key, []).append(row)
    return matches


def _open_types(kind, depth: int = 0):
    """Each open type in `kind` whose type components tell, with how many SEQUENCE and SET types of `kind` are
    around it. A type of its own name is a scope that none outside of tells (`schema._levels`)."""
    from .schema import (
        Choice,
        OpenType,
        Primitive,
        Sequence,
        SequenceOf,
        Set,
        SetOf,
        flat_components,
    )

    if isinstance(kind, OpenType):
        if kind.table is not None and kind.field is not None and kind.governing:
            yield kind, depth
    elif isinstance(kind, Primitive):
        yield from () if kind.contains is None else _open_types(kind.contains, depth)
    elif isinstance(kind, (SequenceOf, SetOf)):
        yield from _open_types(kind.element, depth)
    elif isinstance(kind, Choice):
        for alt in flat_components(kind.alternatives):
            yield from _open_types(alt.type, depth)
    elif isinstance(kind, (Sequence, Set)):
        for comp in flat_components(kind.components):
            yield from _open_types(comp.type, depth + 1)


def _told_default(m: "CMember", rule, siblings: dict) -> dict:
    """The DEFAULT of `m` that the components beside it tell the type of, as `rule` has it beside `siblings`: by
    its name, with what is read of it by that of `.resolved`, and nothing where the type has no such value."""
    from .schema import _default_here

    if rule is None:
        raise Asn1Error(f"cgen: the DEFAULT of {m.name} is each rule's own: name the rule")
    try:
        return _default_here(m.default_in, m.comp, siblings, _carrier(rule))
    except Asn1Error:
        return {}


def _leaves_open(k: "CType", value) -> bool:
    """Whether a value of `k` leaves out a component whose DEFAULT has an open type in it."""
    if k.kind == "seq":
        return any(
            _leaves_open(m.kind, value[m.name]) if m.name in value else m.default_in is not None
            for m in k.members
        )
    if k.kind == "choice":
        return any(m.name == value[0] and _leaves_open(m.kind, value[1]) for m in k.members)
    return k.kind == "seqof" and any(_leaves_open(k.element.kind, item) for item in value)


def _rule_name(rule) -> str:
    if rule in (COER, UPER, APER, "der"):  # "der": cgen_der.DER, X.690's DER out and BER in
        return rule
    if isinstance(rule, ByteRule):
        return rule.name
    raise Asn1Error(f"cgen: unknown rule {rule!r}")


# --- the value model ------------------------------------------------------------------------


@dataclass
class CMember:
    """One component (SEQUENCE) or alternative (CHOICE) as C sees it."""

    name: str
    kind: "CType"
    optional: bool = False
    pointer: bool = False  # a recursive reference: a pointer to an arena node
    #: A SEQUENCE OF element whose type is a recursive reference. The element array already
    #: breaks the by-value cycle, so it is no pointer -- but decoding one is a level of
    #: recursion, and the depth bound must count it.
    recursive: bool = False
    comp: object = None  # the schema Component, for the CHOICE tag
    #: A DEFAULT component: always held (no `has_` flag), absent from the encoding exactly when
    #: it equals `default_value`, whose C constant is `default_sym` (X.696 31.9, X.691 19.5).
    default: bool = False
    default_value: object = None
    default_sym: str = ""
    #: The SEQUENCE or SET it is in, where its DEFAULT has an open type in it: then each rule has a
    #: constant of its own (`_default_value`).
    default_in: object = None
    #: A SEQUENCE's extension addition: its slot in the presence bitmap (X.696 16.4, X.691 19.7).
    #: A version bracket's members share one slot and sit flat in the struct, as in the oracle's
    #: value; each is held as OPTIONAL is (`has_`), its DEFAULT as a root DEFAULT is.
    addition: int | None = None
    in_group: bool = False
    #: An addition neither OPTIONAL nor DEFAULT as written: in a bracket, there whenever the bracket
    #: is; and in a SEQUENCE, whenever a later addition is (`_FnGen._additions_held`).
    mandatory: bool = False
    #: A CHOICE's extension alternative: an open type after its tag or extension index (X.696
    #: 20.2, X.691 23.8).
    ext_alt: bool = False
    #: An open type whose table selects its type from sibling INTEGER components (X.682 10.19):
    #: the distinct types its rows hold, `sel` 1, 2, ... in row order (None for a NULL row), the
    #: (key, sel) of every key exactly one row matches, and the siblings the key is read from.
    #: The struct holds `<field>_sel` and `<field>_val` beside the octets (`CModel._contained`).
    contained: list = field(default_factory=list)
    keys: list = field(default_factory=list)
    governing: tuple = ()
    #: The INTEGER components beside it that tell the type of an open type in its DEFAULT, and the
    #: keys of the table's rows. The DEFAULT is another value by each key, and by one whose type has no
    #: such value it is none: so C holds the member as an OPTIONAL one, without `has_` where it was left
    #: out and is told no value (`CModel._told`).
    told_by: tuple = ()
    told_keys: tuple = ()
    #: Its name in C, where that is not `_c_ident` of its own (`CModel._apart`).
    renamed: str = ""

    @property
    def field(self) -> str:
        return self.renamed or _c_ident(self.name)


@dataclass
class CType:
    """One C representation. `kind` is one of: seq, choice, seqof, octfix, octvar, int, bigint, enum,
    bool, null, real, bigreal, oid, str, time, bits. `asn1` is the (resolved) schema type it represents."""

    kind: str
    asn1: object
    cname: str = ""
    members: list = field(default_factory=list)
    element: "CMember | None" = None  # seqof
    size: int = 0  # octfix
    ctype: str = ""  # int: the C scalar type
    signed: bool = False
    extensible: bool = False
    setof: bool = False  # seqof: a SET OF, whose canonical encodings order the elements
    is_set: bool = False  # seq: a SET, its members in X.680 8.6's canonical tag order
    #: seq: a primitive root's codec type, the one member `value` (CModel.root_type).
    wrapper: bool = False
    additions: int = 0  # seq: the extension additions' slots, a version bracket one slot
    #: real: the C arguments naming what its effective constraint holds, `held, mlo, mhi, elo, ehi`.
    bounds: str = ""
    #: real: whether NOT-A-NUMBER is a value of the type.
    has_nan: bool = False
    #: bigreal: what its constraint lets through (`constraints.RealSeen`), None where that is every REAL.
    seen: object = None
    #: octfix: `extensible` where a SIZE with a marker is applied to the type of one size; and whether that one is
    #: outside of its root, which is empty then.
    outside: bool = False

    @property
    def is_struct(self) -> bool:
        return self.kind in ("seq", "choice", "seqof", "octfix")

    @property
    def counted(self) -> bool:
        """Whether it is a list of NULLs, which is their number and nothing else."""
        return self.kind == "seqof" and self.element.kind.kind == "null"

    @property
    def sorted(self) -> bool:
        """Whether it is a SET OF whose elements a canonical encoding has in an order: NULLs have one."""
        return self.kind == "seqof" and self.setof and not self.counted


#: The kinds whose C value is `P_octets`: a pointer and a number of octets.
_AS_OCTETS = ("octvar", "oid", "str", "time", "bigint", "bigreal")

#: The numbers of a DATE and of a TIME-OF-DAY, each with its digits, in the order of their notations.
_DATE_NUMBERS = (("year", 4), ("month", 2), ("day", 2))
_CLOCK_NUMBERS = (("hours", 2), ("minutes", 2), ("seconds", 2))


@dataclass(frozen=True)
class _Time:
    """One of the useful time types that X.680 38.4 gives a notation of one width: its C type, a struct of these
    numbers, for no encoding has them as they stand there."""

    #: The struct's name, which is the kind of the C type.
    name: str
    members: str
    numbers: tuple[tuple[str, int], ...]
    #: The notation, by `str.format` over the numbers.
    notation: str


_TIMES = {
    Universal.DATE: _Time(
        "date", "uint16_t year; uint8_t month, day;", _DATE_NUMBERS, "{:04}-{:02}-{:02}"
    ),
    Universal.TIME_OF_DAY: _Time(
        "time_of_day", "uint8_t hours, minutes, seconds;", _CLOCK_NUMBERS, "{:02}:{:02}:{:02}"
    ),
    Universal.DATE_TIME: _Time(
        "date_time",
        "{P}date date; {P}time_of_day time;",
        (
            *((f"date.{n}", d) for n, d in _DATE_NUMBERS),
            *((f"time.{n}", d) for n, d in _CLOCK_NUMBERS),
        ),
        "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}",
    ),
}
_TIME_OF = {time.name: time for time in _TIMES.values()}
_TIME_KINDS = (*_TIME_OF, "duration")
#: The kinds that a byte rule has no encoding for.
_BEYOND_A_BYTE_RULE = ("oid", "str", "time", "bits", "real", "bigint", "bigreal", *_TIME_KINDS)

#: C11's keywords, which an ASN.1 identifier may spell (`Payload ::= CHOICE { signed ... }`).
_C_KEYWORDS = frozenset(
    "auto break case char const continue default do double else enum extern float for goto if "
    "inline int long register restrict return short signed sizeof static struct switch typedef "
    "union unsigned void volatile while _Alignas _Alignof _Atomic _Bool _Complex _Generic "
    "_Imaginary _Noreturn _Static_assert _Thread_local".split()
)


def _c_ident(name: str) -> str:
    """An ASN.1 identifier as a C one: `-` (legal in X.680 names) becomes `_`, and a C keyword
    gains a trailing `_`."""
    out = "".join(ch if ch.isalnum() else "_" for ch in name)
    out = out if out and not out[0].isdigit() else "_" + out
    return out + "_" if out in _C_KEYWORDS else out


class CModel:
    """The C types of everything reachable from `roots`, in a definable order."""

    def __init__(self, types: dict, roots, prefix: str, wide: bool = False, later: bool = False):
        self.prefix = prefix
        self.wide = wide
        #: Whether C has a value for what a later version added to a CHOICE or an ENUMERATED (`generate`).
        self.later = later
        self.types = types
        self.roots = list(roots)
        self._by_id: dict[int, CType] = {}
        self._names: set[str] = set()
        self.order: list[CType] = []  # struct types, each after everything it holds by value
        self._fixed: dict[tuple, CType] = {}
        self._defaults: list[CMember] = []  # every DEFAULT member, its constant numbered by place
        self._wrappers: dict[int, CType] = {}  # a primitive root's codec type, by its C type
        self.nonfinite = False  # a REAL has an infinity or NOT-A-NUMBER: C's INFINITY and NAN
        for name in self.roots:
            if name not in types:
                raise Asn1Error(f"cgen: no type {name!r} in the module")
            self.root_type(name)
        self._order_structs()

    def root_type(self, name: str) -> CType:
        """The C type root `name`'s codec takes: its own when it is constructed. A primitive root
        (`CMSVersion ::= INTEGER`, `Digest ::= OCTET STRING`) takes a struct of one member,
        `value`: a SEQUENCE of one mandatory component and no extension marker has no preamble
        (X.696 16.2, X.691 19.2), so its encoding under COER and PER is the primitive's own,
        and the root reuses every struct path the constructed roots take. A NULL's struct has what
        that of a SEQUENCE without components has, a member that says nothing: C has no empty one."""
        return self._held(self.ctype_of(self.types[name], name), name)

    def _held(self, c: CType, name: str) -> CType:
        """`c` as a codec takes it: its own struct when constructed, a struct of one `value`
        member (named for `name`, once per C type) when primitive."""
        if c.kind in ("seq", "choice", "seqof"):
            return c
        wrapper = self._wrappers.get(id(c))
        if wrapper is None:
            wrapper = CType("seq", None, cname=self._fresh(name), wrapper=True)
            wrapper.members.append(CMember("value", c))
            self._wrappers[id(c)] = wrapper
        return wrapper

    def later_in(self, c: CType) -> "int | None":
        """The tag that the CHOICE `c` has where a later version added the alternative, which is the number of its own,
        or None where C has no value for one: `u.later_` is a `prefix_later`."""
        return len(c.members) if self.later and c.extensible else None

    def held(self):
        """Every C type of the model: each struct's own, and those of what it holds."""
        for c in self.order:
            yield c
            yield from (m.kind for m in c.members)
            if c.element is not None:
                yield c.element.kind

    def codec_roots(self) -> list[tuple[str, "CType"]]:
        """(root name, C type) once per distinct C type: two roots that name one type
        (`DistinguishedName ::= RDNSequence`) share one codec, where each used to define its
        entry points again -- C that does not compile, once a SET OF made X.509's names
        reachable (IF-4c's cgen differential found it)."""
        out, seen = [], set()
        for name in self.roots:
            c = self.root_type(name)
            if id(c) not in seen:
                seen.add(id(c))
                out.append((name, c))
        return out

    # -- naming ------------------------------------------------------------------------------

    def _named(self, kind) -> str | None:
        name = getattr(kind, "name", None)
        given = self.types.get(name) if name else None
        return name if given is not None and (given.unconstrained or given) is kind else None

    def _fresh(self, hint: str) -> str:
        base = _c_ident(hint)
        name, n = base, 2
        while name in self._names:
            name, n = f"{base}_{n}", n + 1
        self._names.add(name)
        return name

    @staticmethod
    def _apart(c: CType) -> None:
        """A component of `c` that is named as the `has_` of another, `has-a` beside an OPTIONAL `a`, has a `_`
        behind its name in C. The shorter name is given first, for no `has_` is of a name longer than its own."""
        taken: set[str] = set()
        for m in sorted(c.members, key=lambda m: len(m.name)):
            while m.field in taken:
                m.renamed = m.field + "_"
            taken |= {m.field, f"has_{m.field}"} if m.optional else {m.field}

    # -- the mapping ---------------------------------------------------------------------------

    def ctype_of(self, kind, hint: str) -> CType:
        from .schema import (
            Choice,
            OpenType,
            Primitive,
            Reference,
            Sequence,
            SequenceOf,
            Set,
            SetOf,
            resolve,
            split_root,
        )

        kind = resolve(kind) if isinstance(kind, Reference) else kind
        # No encoding shows a constraint that `schema.subtype` puts on a type, so a type with one has
        # the C type, and the codec, of the type without.
        kind = kind.unconstrained or kind
        if id(kind) in self._by_id:
            return self._by_id[id(kind)]
        hint = self._named(kind) or hint
        if isinstance(kind, (Sequence, Set)):
            # X.691 21 and X.696 18.2: a SET encodes as the SEQUENCE of its root components in X.680
            # 8.6's canonical tag order, then its additions as written (`schema.split_root`, the
            # oracle's), so its members are kept in that order -- the struct's, the preamble's and
            # the encoding's. A SEQUENCE's stay as written: root and additions never change places.
            c = CType(
                "seq",
                kind,
                cname=self._fresh(hint),
                extensible=bool(kind.extensible),
                is_set=isinstance(kind, Set),
            )
            self._by_id[id(kind)] = c
            members = kind.components if isinstance(kind, Sequence) else sum(split_root(kind), ())
            for comp in members:
                if comp.extension:
                    # X.696 16.4-16.5 and X.691 19.7-19.9: after the root, a presence bitmap
                    # of one bit per slot, then each present slot as an open type. A version
                    # bracket is one slot, encoded as the SEQUENCE of its members.
                    group = comp.group
                    for g, seen in zip(group, comp.flat) if group is not None else ((comp, comp),):
                        m = self._member(g, f"{c.cname}_{g.name}")
                        m.comp = seen  # a bracket's member as `schema` knows it (`Component.flat`)
                        m.addition = c.additions
                        m.in_group = group is not None
                        m.mandatory = not (g.optional or g.has_default)
                        if g.has_default:
                            self._default(m, seen, f"{hint}.{g.name}", kind)
                        else:
                            m.optional = True  # an older version's encoding leaves it out
                        c.members.append(m)
                    c.additions += 1
                    continue
                m = self._member(comp, f"{c.cname}_{comp.name}")
                if comp.has_default:
                    self._default(m, comp, f"{hint}.{comp.name}", kind)
                c.members.append(m)
            self._apart(c)
            self._contained(c)
            for m in c.members:
                if m.default_in is kind and not m.default:
                    self._told(c, m, f"{hint}.{m.name}")
            return c
        if isinstance(kind, Choice):
            c = CType("choice", kind, cname=self._fresh(hint), extensible=bool(kind.extensible))
            self._by_id[id(kind)] = c
            for alt in kind.alternatives:
                m = self._member(alt, f"{c.cname}_{alt.name}")
                m.ext_alt = bool(alt.extension)  # X.696 20.2, X.691 23.8: an open type
                c.members.append(m)
            return c
        if isinstance(kind, (SequenceOf, SetOf)):
            c = CType("seqof", kind, cname=self._fresh(hint), setof=isinstance(kind, SetOf))
            self._by_id[id(kind)] = c
            element = self._member_of_type(kind.element, f"{c.cname}_item", "item")
            element.recursive, element.pointer = element.pointer, False
            c.element = element
            return c
        if isinstance(kind, Primitive):
            c = self._primitive(kind, hint)
            self._by_id[id(kind)] = c
            return c
        if isinstance(kind, OpenType):
            # X.691 §11.2 and X.696 §30: the contained value's encoding, carried as an octet
            # string under an unconstrained length. The oracle passes those octets through and
            # resolves nothing while it encodes or decodes (the contained type is what a table
            # constraint selects, after), so this carries them as a variable OCTET STRING with
            # no SIZE: the C value is the octets, zero copy under COER.
            c = CType("octvar", kind)
            self._by_id[id(kind)] = c
            return c
        raise Asn1Error(
            f"cgen: {hint} is a {type(kind).__name__}, which this compiler does not translate"
        )

    def _default(self, m: CMember, comp, where: str, holder) -> None:
        """A DEFAULT member of `holder`: held always, its default a C constant the encoder compares
        with (absent when equal, X.696 31.9 and X.691 19.5's canonical rule) and the decoder fills
        in (and refuses as a second spelling when present and equal)."""
        from .schema import has_open_default, waits

        if m.pointer:
            raise Asn1Error(
                f"cgen: {where} has a DEFAULT of a recursive type, which this compiler does not build"
            )
        m.default_sym = f"{self.prefix}dflt_{len(self._defaults)}"
        self._defaults.append(m)
        if waits(comp.type):
            m.optional, m.default_in = True, holder
            return
        m.default = True
        m.default_value = comp.default
        if has_open_default(holder, comp) or _leaves_open(m.kind, comp.default):
            m.default_in = holder

    def _told(self, c: CType, m: CMember, where: str) -> None:
        """The components of `c` that tell the type of each open type in the DEFAULT of its member `m`
        (X.682 10.19), and the keys that its table has for them. A generated decoder reads a key where an
        open type of its own is resolved by one (`_contained`), and of no other component: a DEFAULT that
        waits for one is refused."""
        by_name = {x.name: x for x in c.members}
        ways: dict[tuple, dict] = {}
        for one, depth in _open_types(m.comp.type):
            levels = one.governing_levels or (0,) * len(one.governing)
            if all(level < depth for level in levels):
                continue  # a component in the DEFAULT itself tells it
            way = [path[0] for path in one.governing] if set(levels) == {depth} else [None]
            by = [by_name.get(name) for name in way]
            if any(len(path) != 1 for path in one.governing) or not all(map(_is_key, by)):
                raise Asn1Error(
                    f"cgen: {where} has a DEFAULT with an open type whose type is told by a component that "
                    f"this compiler reads no key from: it reads one from a mandatory or OPTIONAL INTEGER that "
                    f"C has as a number, in the extension root beside the DEFAULT"
                )
            keys = ways.setdefault(tuple(way), {})
            keys.update(dict.fromkeys(_keys_of(one, [_ctype_range(g.kind.ctype) for g in by])))
        if len(ways) != 1:
            raise Asn1Error(
                f"cgen: {where} has a DEFAULT with open types whose types are told by different components "
                f"beside it, which is a value for every pair of keys: this compiler builds one for each key"
            )
        if self.passes_over(CMember(m.name, m.kind)):
            raise Asn1Error(
                f"cgen: {where} has a DEFAULT that components beside it tell the type of, and a type that a "
                f"later version may add to: this compiler does not tell such an addition from the DEFAULT"
            )
        ((way, keys),) = ways.items()
        m.told_by, m.told_keys = tuple(by_name[name] for name in way), tuple(keys)

    @property
    def open_defaults(self) -> bool:
        """Whether a DEFAULT has an open type in it, so that what a member at its DEFAULT holds is
        another value by each rule."""
        return any(m.default_in is not None for m in self._defaults)

    @functools.cached_property
    def in_bit_strings(self) -> set[int]:
        """The C types, by `id`, of the roots that a BIT STRING of the types given contains (X.682 11) in
        UNALIGNED PER: by the string's own rule, or by that which it names. The string may be in what a table or a
        type constraint has for an open type, and contain the root by an inner type constraint."""
        from .constraints import types_in
        from .per import BASIC_PER_UNALIGNED_OID, CANONICAL_PER_UNALIGNED_OID
        from .schema import (
            Choice,
            OpenType,
            Primitive,
            Sequence,
            SequenceOf,
            Set,
            SetOf,
            flat_components,
            resolve,
        )

        def bare(kind) -> int:
            kind = resolve(kind)
            return id(kind.unconstrained or kind)

        rules = (None, BASIC_PER_UNALIGNED_OID, CANONICAL_PER_UNALIGNED_OID)
        found, seen, todo = set(), set(), list(self.types.values())
        while todo:
            kind = resolve(todo.pop())
            if id(kind) in seen:
                continue
            seen.add(id(kind))
            for string, inside, encoded_by in _contents(kind):
                todo.append(inside)
                if string.universal == Universal.BIT_STRING and encoded_by in rules:
                    found.add(bare(inside))
            if isinstance(kind, OpenType):
                todo += types_in(kind.constraint)
                if kind.table is not None and kind.field is not None:
                    todo += kind.table.column(kind.field)
            elif isinstance(kind, (SequenceOf, SetOf)):
                todo.append(kind.element)
            elif isinstance(kind, Choice):
                todo += [alt.type for alt in flat_components(kind.alternatives)]
            elif isinstance(kind, (Sequence, Set)):
                todo += [comp.type for comp in flat_components(kind.components)]
        return {id(self.root_type(name)) for name in self.roots if bare(self.types[name]) in found}

    @functools.cached_property
    def counts_later(self) -> bool:
        """Whether a decoder has to know, of a component that has its DEFAULT, that it passed over an
        addition of a later version in it (`_Emitter._dec_default`)."""
        return any(map(self.passes_over, self._defaults))

    @staticmethod
    def passes_over(m: CMember) -> bool:
        """Whether a decoder may pass over an addition of a later version in a value of `m`: an
        extensible SEQUENCE or SET is in it, or in what an open type in it contains."""
        seen: set[int] = set()
        todo = [m]
        while todo:
            m = todo.pop()
            todo += [CMember(m.name, t) for t in m.contained if t is not None]
            c = m.kind
            if id(c) in seen:
                continue
            seen.add(id(c))
            if c.kind == "seq" and c.extensible:
                return True
            todo += c.members
            if c.element is not None:
                todo.append(c.element)
        return False

    def _contained(self, c: CType) -> None:
        """X.682 10.19 in C, as the oracle resolves it (`schema.opened`): a root open type
        component whose table selects its type from the values of sibling components. Each at-notation
        must name a root INTEGER sibling, mandatory or OPTIONAL (one that leads down into a component
        or up out of the SEQUENCE, a DEFAULT one, an addition, an ENUMERATED or a non-integer column
        is left as the octets it carries); a key resolves where the rows it matches have one type
        (X.682 10.21), as `schema.told_type` decides. A row's type is decoded from the octets
        after the whole SEQUENCE is read, and an encoder given `<field>_sel` encodes the selected
        value as the open type (X.691 11.2, X.696 30): as this version writes it, so without what a
        later version added inside. The octets as they came are in the field, for a relay, which
        sets `<field>_sel` to 0 and sends them on."""
        from .schema import OpenType, Reference, resolve

        by_name = {m.name: m for m in c.members}
        fields = {f for m in c.members for f in (m.field, f"has_{m.field}")}
        for m in c.members:
            if m.addition is not None or m.comp is None or m.pointer or m.kind.kind != "octvar":
                continue
            kind = m.comp.type
            kind = resolve(kind) if isinstance(kind, Reference) else kind
            if not (isinstance(kind, OpenType) and kind.table is not None and kind.field):
                continue
            if not kind.governing or len(kind.governing) != len(kind.governing_fields):
                continue
            if {f"{m.field}_sel", f"{m.field}_val"} & fields:
                continue  # a sibling already spells the companion's name
            governing = []
            for at, path in enumerate(kind.governing):
                here = len(path) == 1 and not (kind.governing_levels and kind.governing_levels[at])
                g = by_name.get(path[0]) if here else None
                if not _is_key(g):
                    governing = []
                    break
                governing.append(g)
            if not governing:
                continue
            matches = _keys_of(kind, [_ctype_range(g.kind.ctype) for g in governing])
            sels: dict[int, int] = {}
            for key, rows in matches.items():
                ways = kind.table.one_type(rows, kind.field)
                if not ways:
                    continue  # rows of several types, or without one: unresolved
                t = self._contained_type(ways[0].type, f"{c.cname}_{m.field}_row")
                ident = id(t) if t is not None else 0
                if ident not in sels:
                    m.contained.append(t)
                    sels[ident] = len(m.contained)
                m.keys.append((key, sels[ident]))
            if m.keys:
                m.governing = tuple(governing)

    def _contained_type(self, kind, hint: str) -> "CType | None":
        """The C type a contained value decodes into: its own when constructed, a struct of one
        `value` member when primitive (as a primitive root's, `root_type`), None for NULL, of which
        `_sel` says all there is."""
        c = self.ctype_of(kind, hint)
        return None if c.kind == "null" else self._held(c, self._named(kind) or hint)

    def _member(self, comp, hint: str) -> CMember:
        m = self._member_of_type(comp.type, hint, comp.name)
        m.optional = bool(comp.optional)
        m.comp = comp
        return m

    def _member_of_type(self, kind, hint: str, name: str) -> CMember:
        from .schema import Reference

        pointer = isinstance(kind, Reference)
        return CMember(name=name, kind=self.ctype_of(kind, hint), pointer=pointer)

    def _primitive(self, kind, hint: str) -> CType:
        from .constraints import Extensible
        from .oer import _fixed_size
        from .per import _size_bounds

        u = kind.universal
        if u == Universal.NULL:
            return CType("null", kind)
        if u == Universal.BOOLEAN:
            return CType("bool", kind, ctype="uint8_t")
        if u == Universal.ENUMERATED:
            # A root's number outside 0..127 takes X.696 11.4's long form, a SIGNED number after a
            # count, and the C type is int64_t then, as it is where an addition's has no room in
            # uint32_t. One past int64_t has none in C.
            for name, n in kind.enum_items():
                if not -(1 << 63) <= n < 1 << 63:
                    raise Asn1Error(
                        f"cgen: {hint} has an item {name!r} with the number {n}, past 64 bits"
                    )
            wide = any(not 0 <= n <= 127 for _name, n in kind.enumeration)
            wide |= any(not 0 <= n < 1 << 32 for _name, n in kind.enum_items())
            c = CType(
                "enum",
                kind,
                ctype="int64_t" if wide else "uint32_t",
                extensible=bool(kind.enum_extensible),
            )
            taken = [name for name, n in kind.enum_items() if n >= _later_items(c)[1]]
            if self.later and c.extensible and taken:
                raise Asn1Error(
                    f"cgen: {hint} has an item {taken[0]!r} among the last {_ITEM_NUMBERS} numbers of its C type, "
                    f"which stand for those that a later version adds"
                )
            return c
        if u == Universal.INTEGER:
            constraint = getattr(kind, "constraint", None)
            if constraint is None and self.wide:  # no bound: its octets, however many
                return CType("bigint", kind)
            if isinstance(constraint, Extensible) or constraint is None:
                return CType("int", kind, ctype="int64_t", signed=True)
            low, high = constraint.value_bounds()
            return CType("int", kind, ctype=_int_ctype(low, high, hint), signed=_signed(low))
        if u == Universal.OCTET_STRING:
            size = _fixed_size(kind)
            if size is not None:
                low, high, grows = _size_bounds(kind)
                shape = {"size": size, "extensible": grows, "outside": _no_value(low, high)}
                key = tuple(shape.values())
                if key not in self._fixed:
                    self._fixed[key] = CType("octfix", None, cname=f"oct{size}", **shape)
                return self._fixed[key]
            return CType("octvar", kind)
        if u in _CGEN_STRINGS:
            # A restricted character string, carried as its X.690 contents octets (`P_octets`,
            # values.encode_string's spelling: 1, 2 or 4 octets a character, or UTF-8): what
            # OER sends after its length (X.696 27), and what UPER's characters map to and from.
            return CType("str", kind)
        if u == Universal.BIT_STRING:
            # The bits as `P_bits` -- the octets holding them and their number, `n` in BITS --
            # with the bits past the last zero: a value with one set is no value
            # (values.padding_set), and every encoder refuses it.
            from .values import MAX_NAMED_BITS

            c = CType("bits", kind)
            least = max((low for low, _high in _sizes_of(c)), default=0) if kind.named_bits else 0
            if least > MAX_NAMED_BITS:
                raise Asn1Error(
                    f"cgen: {hint} has a NamedBitList and a SIZE of {least} bits and more, to which a value "
                    f"of fewer is widened (X.691 16.3): that is done to {MAX_NAMED_BITS} bits here"
                )
            return c
        if u in (Universal.UTC_TIME, Universal.GENERALIZED_TIME):
            # X.680 46.1 and 47.1: VisibleString underneath, held to DER's spelling (X.690
            # 11.7, 11.8) on the canonical rules every codec here writes: an encoder refuses another
            # text of the instant, which is its caller's to spell (`values.canonical_time`).
            return CType("time", kind)
        if u in _TIMES or u == Universal.DURATION:
            return self._time(kind)
        if u == Universal.REAL:
            return self._real(kind, hint)
        if u in CONTENTS_CODECS:
            # An OBJECT IDENTIFIER, a RELATIVE-OID, an OID-IRI or a RELATIVE-OID-IRI is carried as its
            # X.690 contents octets (`P_octets`), those that every rule here sends after a length (X.696
            # 21 to 24, X.691 24 to 27): a decoder hands back a slice it has checked, an encoder checks
            # the slice it is given, and no arc is ever narrowed to a C integer -- the plan twin's OID
            # wrapped at 32 bits (IF-3). Those of an IRI are its text, in UTF-8 (X.690 8.21, 8.22).
            return CType("oid", kind)
        raise Asn1Error(
            f"cgen: {hint} is a {getattr(kind, 'name', '') or Universal(u).name}; "
            f"this compiler translates INTEGER, ENUMERATED, BOOLEAN, NULL, BIT STRING, OCTET "
            f"STRING, OBJECT IDENTIFIER, RELATIVE-OID, their IRIs, REAL, the restricted character "
            f"string and the useful time types"
        )

    def _time(self, kind) -> CType:
        time = _TIMES.get(kind.universal)
        name = time.name if time else "duration"
        return CType(name, kind, cname=name, ctype=f"{self.prefix}{name}")

    def _real(self, kind, hint: str) -> CType:
        """A REAL whose effective constraint fits IEEE 754 binary32 or binary64 (X.696 12.2, 12.3)
        as a C float or double, and any other, which has values that no C scalar holds, as its contents
        octets; either held to that constraint as the other rails hold it (`constraints.real_seen`)."""
        from .constraints import RealSeen, ieee_width, real_seen

        width = ieee_width(kind.constraint)
        seen = real_seen(kind.constraint)
        if width is None:
            return CType(
                "bigreal", kind, seen=None if seen == RealSeen(listed=seen.listed) else seen
            )
        held = sum(bit for key, bit in _REAL_HELD.items() if key in seen.specials)
        self.nonfinite = self.nonfinite or bool(seen.specials & {"inf", "-inf", "nan"})
        (mlo, mhi), (elo, ehi) = (
            (seen.mantissa, seen.exponent) if seen.numbers else ((1, 0), (0, 0))
        )
        return CType(
            "real",
            kind,
            ctype="float" if width == 4 else "double",
            size=width,
            bounds=f"{held}u, {_c_int(mlo)}, {_c_int(mhi)}, {elo}, {ehi}",
            has_nan="nan" in seen.specials,
        )

    # -- ordering -------------------------------------------------------------------------------

    def structs(self) -> list[CType]:
        return self.order

    def uncontained(self) -> set[int]:
        """The ids of the structs a root reaches through its members alone: the ones a rule that
        resolves no open type (DER) codes. A contained value's type is reached by `_sel` alone."""
        seen: set[int] = set()
        stack = [self.root_type(name) for name in self.roots]
        while stack:
            c = stack.pop()
            if id(c) in seen:
                continue
            seen.add(id(c))
            stack += [m.kind for m in c.members]
            if c.element is not None:
                stack.append(c.element.kind)
        return seen

    def _order_structs(self) -> None:
        """Every struct after everything it holds BY VALUE. Pointers and SEQUENCE OF arrays do
        not constrain the order (a forward typedef is enough), which is what makes a recursive
        module definable at all."""
        seen: set[int] = set()
        ordered: list[CType] = []
        seen.update(map(id, self._fixed.values()))
        ordered += {c.cname: c for c in self._fixed.values()}.values()

        later: list[CType] = []

        def visit(c: CType, stack: tuple) -> None:
            if not c.is_struct or id(c) in seen:
                return
            if id(c) in stack:  # pragma: no cover - a by-value cycle is a front-end bug
                raise Asn1Error(f"cgen: {c.cname} contains itself by value")
            for m in c.members:
                if m.pointer:
                    later.append(m.kind)  # a pointer constrains nothing: a typedef suffices
                else:
                    visit(m.kind, stack + (id(c),))
                later.extend(t for t in m.contained if t is not None)  # held by pointer
            if c.element is not None:
                later.append(c.element.kind)  # nor does an element array
            if id(c) not in seen:  # a by-value member may have reached it through `later`
                seen.add(id(c))
                ordered.append(c)

        for name in self.roots:
            later.append(self.root_type(name))
        while later:
            visit(later.pop(0), ())
        self.order = ordered


def _enum_additions(k: "CType") -> list[int]:
    """X.691 14.1: an extensible ENUMERATED's additions by index, as `per._enum_additions`."""
    from .per import _enum_additions as additions

    return additions(k.asn1) if k.extensible else []


def _signed(low) -> bool:
    return low is None or low < 0


def _int_ctype(low, high, hint: str) -> str:
    if low is not None and low >= 0:
        if high is None:
            return "uint64_t"
        for bits in (8, 16, 32, 64):
            if high < (1 << bits):
                return f"uint{bits}_t"
        raise Asn1Error(f"cgen: {hint} needs more than 64 bits")
    if low is None or high is None:
        return "int64_t"
    for bits in (8, 16, 32, 64):
        if -(1 << (bits - 1)) <= low and high < (1 << (bits - 1)):
            return f"int{bits}_t"
    raise Asn1Error(f"cgen: {hint} needs more than 64 bits")


# --- C emission: shared prelude --------------------------------------------------------------

#: What a generated file begins with: a line directive, with the number that the next line has. gcc takes a file with one
#: for generated, and does not look at its layout. For one warning, -Wmisleading-indentation, it looks up the line of every
#: statement elsewhere, and keeps the places of a hundred: that costs the square of a long file's length, half an hour and
#: more of 18 MB of C. A pragma takes the message alone, and gcc looks all the same.
_LAYOUT = "#line 3 /* so gcc does not look at the layout, which costs it the square of a file's lines */\n"

_PRELUDE = r"""
#include <stddef.h>
#include <stdint.h>
#include <string.h>

/* The I/O primitives run once per field and are a few instructions each, so they are forced
 * inline where the compiler takes the hint. A large generated file otherwise exhausts GCC's
 * unit-growth budget, the primitive stays out of line, and the cursor every codec function
 * keeps in a local goes through memory on every field. */
#if defined(__GNUC__)
#define P_HOT __attribute__((always_inline))
#define P_APART __attribute__((noinline))
#define P_COLD __attribute__((noinline, cold))
#define P_RARE(x) __builtin_expect(!!(x), 0)
#else
#define P_HOT
#define P_APART
#define P_COLD
#define P_RARE(x) (x)
#endif

#ifndef P_MAX_DEPTH
#define P_MAX_DEPTH @MAXDEPTH@
#endif
/* How many list elements and characters that take no bits one message may have: nothing in it bounds
 * how many it claims. */
#ifndef P_MAX_EMPTY
#define P_MAX_EMPTY @MAXEMPTY@u
#endif

static void *P_alloc(P_arena *a, size_t count, size_t size, size_t align) {
  size_t at, bytes;
  if (count != 0 && size > (SIZE_MAX / count)) return NULL;
  bytes = count * size;
  /* Aligned as an ADDRESS: the arena is caller memory, which may start at any octet. */
  at = a->used + (size_t)(((uintptr_t)0 - ((uintptr_t)a->base + a->used)) & (align - 1u));
  if (at < a->used || at > a->cap || bytes > a->cap - at) return NULL;
  a->used = at + bytes;
  return a->base + at;
}

/* A known-multiplier string's code point at character `i` of its contents (`width` octets each). */
static uint32_t P_cp_at(const uint8_t *p, size_t i, unsigned width) {
  const uint8_t *q = p + i * width;
  if (width == 1u) return q[0];
  if (width == 2u) return ((uint32_t)q[0] << 8) | q[1];
  return ((uint32_t)q[0] << 24) | ((uint32_t)q[1] << 16) | ((uint32_t)q[2] << 8) | q[3];
}

static void P_cp_put(uint8_t *p, size_t i, unsigned width, uint32_t cp) {
  uint8_t *q = p + i * width;
  if (width == 4u) { *q++ = (uint8_t)(cp >> 24); *q++ = (uint8_t)(cp >> 16); }
  if (width >= 2u) *q++ = (uint8_t)(cp >> 8);
  *q = (uint8_t)cp;
}

/* X.680 41's repertoires as values.char_admitted reads them: NumericString's digits and SPACE,
 * PrintableString's 74, IA5String 0..127, VisibleString 32..126, BMPString to U+FFFD and
 * UniversalString to U+10FFFF, never a surrogate. */
static int P_char_admitted(unsigned universal, uint32_t cp) {
  switch (universal) {
    case 18u: return cp == 32u || (cp >= 48u && cp <= 57u);
    case 19u:
      return (cp >= 65u && cp <= 90u) || (cp >= 97u && cp <= 122u) || (cp >= 48u && cp <= 57u) ||
             cp == 32u || cp == 39u || cp == 40u || cp == 41u || cp == 43u || cp == 44u ||
             cp == 45u || cp == 46u || cp == 47u || cp == 58u || cp == 61u || cp == 63u;
    case 22u: return cp <= 127u;
    case 26u: return cp >= 32u && cp <= 126u;
    case 30u: return cp <= 0xFFFDu && !(cp >= 0xD800u && cp <= 0xDFFFu);
    case 28u: return cp <= 0x10FFFFu && !(cp >= 0xD800u && cp <= 0xDFFFu);
    default: return 0;
  }
}

/* A known-multiplier string's contents: whole characters, each in the type's repertoire. */
static int P_str_ok(const uint8_t *p, size_t n, unsigned width, unsigned universal) {
  size_t i;
  if (n % width != 0u) return 0;
  for (i = 0; i < n / width; i++)
    if (!P_char_admitted(universal, P_cp_at(p, i, width))) return 0;
  return 1;
}

/* An effective alphabet's index of `cp` (its table sorted ascending), or -1 (X.691 30.5.4). */
static long P_alpha_index(const uint32_t *t, size_t n, uint32_t cp) {
  size_t lo = 0, hi = n;
  while (lo < hi) {
    size_t mid = lo + (hi - lo) / 2u;
    if (t[mid] == cp) return (long)mid;
    if (t[mid] < cp) lo = mid + 1u; else hi = mid;
  }
  return -1;
}

/* A character string, whose octets are its type's, held to an alphabet: `width` octets a character, or UTF-8's
 * for 0. */
static int P_str_among(const uint8_t *p, size_t n, unsigned width, const uint32_t *t, size_t letters) {
  size_t i = 0;
  while (i < n) {
    uint32_t cp;
    if (width) {
      cp = P_cp_at(p + i, 0u, width);
      i += width;
    } else {
      cp = p[i] < 0x80u ? p[i] : p[i] < 0xE0u ? p[i] & 0x1Fu : p[i] < 0xF0u ? p[i] & 0x0Fu : p[i] & 7u;
      for (i++; i < n && (p[i] & 0xC0u) == 0x80u; i++) cp = (cp << 6) | (p[i] & 0x3Fu);
    }
    if (P_alpha_index(t, letters, cp) < 0) return 0;
  }
  return 1;
}

/* `low` to `high` characters in UTF-8's octets, one to four each: they are counted where `n` does not tell. */
static int P_utf8_held(const uint8_t *p, size_t n, size_t low, size_t high) {
  size_t i, count = 0;
  if (n / 4u >= low && n <= high) return 1;
  for (i = 0; i < n; i++) count += (p[i] & 0xC0u) != 0x80u;
  return count >= low && count <= high;
}

/* The place of `v` among an enumeration's numbers (its table sorted ascending), or -1. */
static long P_enum_index(const int64_t *t, size_t n, int64_t v) {
  size_t lo = 0, hi = n;
  while (lo < hi) {
    size_t mid = lo + (hi - lo) / 2u;
    if (t[mid] == v) return (long)mid;
    if (t[mid] < v) lo = mid + 1u; else hi = mid;
  }
  return -1;
}

/* X.690 11.8 / 11.7: DER's UTCTime is YYMMDDHHMMSSZ, its GeneralizedTime YYYYMMDDHHMMSS[.f]Z
 * with no trailing fractional zero -- values.py's _UTCTIME_DER and _GENTIME_DER, ASCII digits --
 * and its digits name an instant (values.py's time_violation): month 1..12, the day within its
 * month (29 February in a Gregorian leap year; a UTCTime's YY is 1950..2049), hour 0..23,
 * minute and second 0..59. */
static int P_digits(const uint8_t *p, size_t n) {
  size_t i;
  for (i = 0; i < n; i++) if (p[i] < 48u || p[i] > 57u) return 0;
  return 1;
}
static unsigned P_two(const uint8_t *p) {
  return (unsigned)(p[0] - 48u) * 10u + (unsigned)(p[1] - 48u);
}
static unsigned P_days_in(unsigned year, unsigned mo) {
  static const unsigned char days[12] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
  return days[mo - 1u] +
         (mo == 2u && year % 4u == 0u && (year % 100u != 0u || year % 400u == 0u) ? 1u : 0u);
}
static int P_day_ok(unsigned year, unsigned mo, unsigned d) {
  return mo >= 1u && mo <= 12u && d >= 1u && d <= P_days_in(year, mo);
}
/* `fields` two-digit fields from the month: month, day, hour (3), minute (4), second (5) --
 * BER's spellings may stop after the hour or the minute (X.680 46.3, 47.3) -- and a second up to `last`:
 * a UTCTime's 59 (47.3 b) 2), or the leap second that a GeneralizedTime has too. */
static int P_calendar_ok(unsigned year, const uint8_t *p, unsigned fields, unsigned last) {
  if (!P_day_ok(year, P_two(p), P_two(p + 2))) return 0;
  return P_two(p + 4) <= 23u && (fields < 4u || P_two(p + 6) <= 59u) &&
         (fields < 5u || P_two(p + 8) <= last);
}
static int P_utc_ok(const uint8_t *p, size_t n) {
  if (n != 13u || !P_digits(p, 12u) || p[12] != 90u) return 0;
  return P_calendar_ok(P_two(p) < 50u ? 2000u + P_two(p) : 1900u + P_two(p), p + 2, 5u, 59u);
}
static int P_gen_ok(const uint8_t *p, size_t n) {
  if (n < 15u || !P_digits(p, 14u) || p[n - 1u] != 90u) return 0;
  if (!P_calendar_ok(P_two(p) * 100u + P_two(p + 2), p + 4, 5u, 60u)) return 0;
  if (n == 15u) return 1;
  if (p[14] != 46u || n < 17u) return 0;
  return P_digits(p + 15, n - 16u) && p[n - 2u] != 48u;
}
/* X.680 47.3 and 46.3, the spellings BER admits (values.py's _UTCTIME_BER, _GENTIME_BER), and
 * the instant their digits name (values.time_violation): a zone of Z, +-hh or +-hhmm within
 * 23:59 -- a UTCTime's always Z or +-hhmm. */
static int P_zone_ok(const uint8_t *p, size_t n) {
  if (n == 0u) return 1;
  if (n == 1u) return p[0] == 90u;
  if ((p[0] != 43u && p[0] != 45u) || (n != 3u && n != 5u) || !P_digits(p + 1, n - 1u)) return 0;
  return P_two(p + 1) <= 23u && (n == 3u || P_two(p + 3) <= 59u);
}
static int P_utc_ber_ok(const uint8_t *p, size_t n) {
  size_t k = (n == 13u || n == 17u) ? 12u : 10u;
  unsigned yy;
  if ((n != 11u && n != 13u && n != 15u && n != 17u) || !P_digits(p, k)) return 0;
  if (n - k == 1u ? p[k] != 90u : !P_zone_ok(p + k, n - k)) return 0;
  yy = P_two(p);
  return P_calendar_ok(yy < 50u ? 2000u + yy : 1900u + yy, p + 2, k == 12u ? 5u : 4u, 59u);
}
static int P_gen_ber_ok(const uint8_t *p, size_t n) {
  size_t i = 10u, d = 0u;
  if (n < 10u || !P_digits(p, 10u)) return 0;
  while (i + d < n && p[i + d] >= 48u && p[i + d] <= 57u) d++;
  if (d != 0u && d != 2u && d != 4u) return 0; /* [mm[ss]] */
  i += d;
  if (i < n && (p[i] == 46u || p[i] == 44u)) { /* [.,] and a fraction's digits */
    size_t f = ++i;
    while (i < n && p[i] >= 48u && p[i] <= 57u) i++;
    if (i == f) return 0;
  }
  if (!P_zone_ok(p + i, n - i)) return 0;
  return P_calendar_ok(P_two(p) * 100u + P_two(p + 2), p + 4, 3u + (unsigned)(d / 2u), 60u);
}
/* The time that one of the two took, with a year of `y` digits, as DER spells the instant it names
 * (X.690 11.7, 11.8; values.py's _in_utc): in the arena, where that is another text. A local time that
 * does not say how far it is from UTC stays what it is, and so does one that is in UTC of a year DER
 * has no digits for: the encoder refuses them. */
static int P_time_settle(P_arena *a, const uint8_t **v, size_t *n, size_t y) {
  const uint8_t *p = *v;
  const size_t end = *n;
  size_t i = y + 6u, k, sign, nf;
  unsigned unit = 3600u, carry = 0u, year = P_two(p), mo = P_two(p + y), d = P_two(p + y + 2u);
  long m = (long)P_two(p + y + 4u) * 60L; /* minutes: a clock is whole ones ahead */
  unsigned s = 0u;                        /* and a leap second the 60th of its own by every clock */
  uint8_t *out;
  if (y == 2u ? P_utc_ok(p, end) : P_gen_ok(p, end)) return P_OK;
  year = y == 2u ? year + (year < 50u ? 2000u : 1900u) : year * 100u + P_two(p + 2);
  for (; i < end && p[i] >= 48u && p[i] <= 57u; i += 2u) { /* the minute, the second */
    unit /= 60u;
    if (unit == 60u)
      m += (long)P_two(p + i);
    else
      s = P_two(p + i);
  }
  sign = i; /* of a fraction, whose digits are of the last of these there is */
  if (i < end && (p[i] == 46u || p[i] == 44u))
    for (i++; i < end && p[i] >= 48u && p[i] <= 57u; i++) {}
  nf = i - sign;
  if (i == end) return P_OK;
  if (p[i] != 90u) { /* UTC is the local time less what follows it */
    long ahead = (long)P_two(p + i + 1u) * 60L;
    if (end - i == 5u) ahead += (long)P_two(p + i + 3u);
    m += p[i] == 45u ? ahead : -ahead;
  }
  out = (uint8_t *)P_alloc(a, y + 11u + nf, 1u, 1u);
  if (out == NULL) return P_E_LIMIT;
  for (k = nf; k > 1u; k--, carry /= 10u) { /* of as many digits as it has */
    carry += (unsigned)(p[sign + k - 1u] - 48u) * unit;
    out[y + 9u + k] = (uint8_t)(48u + carry % 10u);
  }
  while (nf > 1u && out[y + 9u + nf] == 48u) nf--;
  if (nf == 1u) nf = 0u; /* a fraction of zero */
  if (nf != 0u) out[y + 10u] = 46u;
  m += (long)(carry / 60u);
  s += carry % 60u;
  if (m < 0L) { /* the day before */
    m += 1440L;
    if (--d == 0u) {
      if (--mo == 0u) {
        if (year == 0u) return P_OK;
        mo = 12u;
        year--;
      }
      d = P_days_in(year, mo);
    }
  } else if (m >= 1440L) { /* the day after */
    m -= 1440L;
    if (++d > P_days_in(year, mo)) {
      d = 1u;
      if (++mo > 12u) {
        mo = 1u;
        if (++year > 9999u) return P_OK;
      }
    }
  }
  {
    const unsigned f[7] = {year / 100u, year % 100u, mo, d, (unsigned)(m / 60L), (unsigned)(m % 60L), s};
    for (k = y == 2u ? 1u : 0u, i = 0u; k < 7u; k++) {
      out[i++] = (uint8_t)(48u + f[k] / 10u);
      out[i++] = (uint8_t)(48u + f[k] % 10u);
    }
  }
  out[y + 10u + nf] = 90u;
  *v = out;
  *n = y + 11u + nf;
  return P_OK;
}

/* The numbers of a DATE and of a TIME-OF-DAY, held to the calendar and to the clock as values.time_violation
 * holds them: the years 1582 to 9999, 24 hours in 24:00:00 alone, the midnight that a day ends with, and a 60th
 * second, a leap second's (X.680 38.4.1, 38.4.2 and Table 6, X.691 32.3.7). */
static int P_date_ok(const P_date *v) {
  return v->year >= 1582u && v->year <= 9999u && P_day_ok(v->year, v->month, v->day);
}
static int P_time_of_day_ok(const P_time_of_day *v) {
  if (v->hours == 24u) return v->minutes == 0u && v->seconds == 0u;
  return v->hours <= 23u && v->minutes <= 59u && v->seconds <= 60u;
}
static int P_date_time_ok(const P_date_time *v) { return P_date_ok(&v->date) && P_time_of_day_ok(&v->time); }

/* X.690 11.6's order, which X.696 31.8 and CANONICAL-PER take for a SET OF: two encodings compared as
 * octet strings, the shorter padded at its trailing end with zeros. <0, 0 or >0. */
static int P_cmp_padded(const uint8_t *a, size_t la, const uint8_t *b, size_t lb) {
  size_t i, n = la > lb ? la : lb;
  for (i = 0; i < n; i++) {
    unsigned x = i < la ? a[i] : 0u, y = i < lb ? b[i] : 0u;
    if (x != y) return x < y ? -1 : 1;
  }
  return 0;
}

/* The same order over two elements where they stand in one buffer, from bit `at` to bit `end`. An
 * element's own complete encoding begins on an octet boundary (X.691 11.1), so its first padding to an
 * octet, which begins at bit `first` here (SIZE_MAX: there is none), can be of another length there.
 * What follows it is on octet boundaries in both, and so is every later padding. An encoding ends
 * with zero bits to an octet, one zero octet when it has no bits: zeros past the end stand for them. */
typedef struct { size_t at, first, end; } P_elem;
static unsigned P_bits_at(const uint8_t *base, size_t at, size_t end) { /* eight, zero from `end` on */
  const uint8_t *p = base + (at >> 3);
  const unsigned s = (unsigned)(at & 7u);
  unsigned v = (unsigned)p[0] << s;
  if (s != 0u && end - at > 8u - s) v |= (unsigned)p[1] >> (8u - s);
  if (end - at < 8u) v &= 0xFF00u >> (end - at);
  return v & 0xFFu;
}
static size_t P_own_size(const P_elem *e, size_t *head) { /* its octets, and those before that padding's end */
  const size_t split = e->first == SIZE_MAX ? e->end : e->first, rest = (split + 7u) & ~(size_t)7u;
  *head = (split - e->at + 7u) >> 3;
  return *head + (rest < e->end ? (e->end - rest + 7u) >> 3 : 0u);
}
static unsigned P_own_octet(const uint8_t *base, const P_elem *e, size_t head, size_t k) {
  const size_t split = e->first == SIZE_MAX ? e->end : e->first;
  if (k < head) return P_bits_at(base, e->at + 8u * k, split);
  return P_bits_at(base, ((split + 7u) & ~(size_t)7u) + 8u * (k - head), e->end);
}
static int P_cmp_own(const uint8_t *base, const P_elem *a, const P_elem *b) {
  size_t k, ha, hb;
  const size_t na = P_own_size(a, &ha), nb = P_own_size(b, &hb), n = na > nb ? na : nb;
  if (((a->at | a->end | b->at | b->end) & 7u) == 0u && (a->first & b->first) == SIZE_MAX)
    return P_cmp_padded(base + (a->at >> 3), na, base + (b->at >> 3), nb); /* whole octets, as OER's */
  for (k = 0; k < n; k++) {
    const unsigned x = k < na ? P_own_octet(base, a, ha, k) : 0u;
    const unsigned y = k < nb ? P_own_octet(base, b, hb, k) : 0u;
    if (x != y) return x < y ? -1 : 1;
  }
  return 0;
}

/* A SET OF being written: each element where it stands in the order given, and compared there with the one
 * before it. That is all while every set is given in the canonical order, as a decoder gives one. The first
 * that is not ends the encoding, P_UNSORTED, and the message is written once more (`_Emitter._whole`), each
 * set now with a table of its elements, by which it is put in the order when it ends. So no element is
 * encoded more than twice, however many sets it is within. An encoder allocates nothing: the table, sixteen
 * octets for each element, is at the end of the room there is, and a copy of a set that is put in order
 * before it. Short of either the answer is P_E_SPACE. Places are in bits from `base`, the octet the set
 * begins in. */
#define P_UNSORTED (-2)
typedef struct {
  uint8_t *base, *table, *end; /* no table: NULL; `end`: the room's, which one is taken from */
  size_t n, i, at;             /* its elements, those written, and where the next begins */
  P_elem last;
  int ordered;
  int aligned, more, more0; /* PER's: whether lengths are aligned; whether one follows after */
  size_t stop, stop0;       /* `stop` elements (11.9.3.8), now and where the set begins; */
  uint64_t acc;             /* the bits of the first octet that are before the set, */
  unsigned lead;            /* and how many; */
  size_t mark, mark0; /* @mark */
} P_set;
static uint32_t P_set_get(const uint8_t *table, uint32_t i, P_elem *e) { /* and the one after it in its run */
  uint32_t k[4];
  memcpy(k, table + 16u * (size_t)i, sizeof k);
  e->at = k[0];
  e->first = k[1] == UINT32_MAX ? SIZE_MAX : k[1];
  e->end = k[2];
  return k[3];
}
static void P_set_link(uint8_t *table, uint32_t i, uint32_t next) {
  memcpy(table + 16u * (size_t)i + 12u, &next, sizeof next);
}
static int P_set_open(P_set *s, uint8_t *p, uint8_t **end, size_t n, int sort) {
  s->base = p;
  s->table = NULL;
  s->end = *end;
  s->n = n;
  s->i = 0u;
  s->ordered = 1;
  if (!sort) return P_OK;
  if (n >= UINT32_MAX) return P_E_LIMIT;
  if ((size_t)(*end - p) / 16u < n) return P_E_SPACE;
  s->table = *end -= 16u * n;
  return P_OK;
}
/* The next element is written, up to `s->at`. */
static int P_set_add(P_set *s, size_t at, size_t first) {
  P_elem e;
  e.at = at;
  e.first = first;
  e.end = s->at;
  if (s->i != 0u && s->ordered) s->ordered = P_cmp_own(s->base, &s->last, &e) <= 0;
  s->last = e;
  if (s->table != NULL) {
    uint32_t k[4];
    if (e.end >= UINT32_MAX) return P_E_LIMIT;
    k[0] = (uint32_t)at;
    k[1] = first == SIZE_MAX ? UINT32_MAX : (uint32_t)first;
    k[2] = (uint32_t)e.end;
    k[3] = UINT32_MAX;
    memcpy(s->table + 16u * s->i, k, sizeof k);
  } else if (!s->ordered) {
    return P_UNSORTED;
  }
  s->i++;
  return P_OK;
}
/* Two runs of the table, each in the order, made one: from `a`, whose elements were given first, and `b`.
 * A comparison ends within the shorter element and puts one of the two out, so that a merge reads no
 * more than the runs hold, whatever a peer chose them to be. */
static uint32_t P_set_merge(const uint8_t *base, uint8_t *table, uint32_t a, uint32_t b) {
  P_elem x, y;
  uint32_t after_a = P_set_get(table, a, &x), after_b = P_set_get(table, b, &y);
  uint32_t head = UINT32_MAX, last = UINT32_MAX;
  while (a != UINT32_MAX && b != UINT32_MAX) {
    const uint32_t next = P_cmp_own(base, &x, &y) <= 0 ? a : b;
    if (last == UINT32_MAX) head = next;
    else P_set_link(table, last, next);
    last = next;
    if (next == a) {
      a = after_a;
      if (a != UINT32_MAX) after_a = P_set_get(table, a, &x);
    } else {
      b = after_b;
      if (b != UINT32_MAX) after_b = P_set_get(table, b, &y);
    }
  }
  P_set_link(table, last, a != UINT32_MAX ? a : b);
  return head;
}
/* The table's elements linked in the order, and the first of them: `run[k]` is one of 2^k elements. */
static uint32_t P_set_sort(const P_set *s) {
  uint32_t run[32], made = UINT32_MAX;
  size_t i, k;
  for (k = 0; k < 32u; k++) run[k] = UINT32_MAX;
  for (i = 0; i < s->n; i++) {
    made = (uint32_t)i;
    for (k = 0; run[k] != UINT32_MAX; k++) {
      made = P_set_merge(s->base, s->table, run[k], made);
      run[k] = UINT32_MAX;
    }
    run[k] = made;
  }
  made = UINT32_MAX;
  for (k = 0; k < 32u; k++)
    if (run[k] != UINT32_MAX)
      made = made == UINT32_MAX ? run[k] : P_set_merge(s->base, s->table, run[k], made);
  return made;
}

/* X.690 8.19.2 and 8.20.2: an OBJECT IDENTIFIER's (relative: a RELATIVE-OID's) contents octets
 * as bcir.asn1.values reads them -- every subidentifier in the fewest octets (no leading 0x80)
 * and closed (the last octet's bit 8 clear), none past 2^128 (the oracle's decode bound: 19
 * groups, the first at most 4, and 4 only for 2^128 itself), and an OBJECT IDENTIFIER's not
 * empty. Nonzero when they are; an encoder then answers P_E_VALUE, a decoder P_E_MALFORMED. */
static int P_oid_ok(const uint8_t *p, size_t n) {
  size_t i = 0;
  if (n == 0u || p == NULL) return 0;
  while (i < n) {
    size_t start = i, j;
    if (p[i] == 0x80u) return 0;
    while (i < n && (p[i] & 0x80u) != 0u) i++;
    if (i == n) return 0;
    i++;
    if (i - start > 19u) return 0;
    if (i - start == 19u && (p[start] & 0x7Fu) >= 4u) {
      if ((p[start] & 0x7Fu) > 4u) return 0;
      for (j = start + 1u; j < i; j++)
        if ((p[j] & 0x7Fu) != 0u) return 0;
    }
  }
  return 1;
}

/* RFC 3987 2.2: the characters of a Unicode label (X.660 7.5.2), as bcir.asn1.values._label_character. */
static int P_label_char(uint32_t c) {
  if (c < 0x80u)
    return (c >= 48u && c <= 57u) || (c >= 65u && c <= 90u) || (c >= 97u && c <= 122u) ||
           c == 45u || c == 46u || c == 95u || c == 126u;
  if (c < 0x10000u)
    return (c >= 0xA0u && c <= 0xD7FFu) || (c >= 0xF900u && c <= 0xFDCFu) || (c >= 0xFDF0u && c <= 0xFFEFu);
  return (c & 0xFFFFu) <= 0xFFFDu && (c < 0xE0000u || (c >= 0xE1000u && c < 0xF0000u));
}

/* The text of an OID-IRI, which begins at the root with a solidus (`root`), or of a RELATIVE-OID-IRI, as
 * bcir.asn1.values.iri_violation reads them, over valid UTF-8: arcs apart by solidi, none empty (X.680 34.3,
 * 35.3), each a number with no leading zero (12.26) or a Unicode label, which no hyphen begins or ends and which
 * has no two as its third and fourth characters (12.27, X.660 7.5). From the root the first is 0, 1, 2 or a
 * label, and beneath 0, 1, ITU-T and ISO a number is 39 at the most (X.660 7.6). Nonzero when it is one. */
static int P_iri_ok(const uint8_t *p, size_t n, int root) {
  size_t at = root ? 1u : 0u, arc;
  int forty = 0;
  if (n == 0u || (p[0] == 47u) != (root != 0)) return 0;
  for (arc = 0u;; arc++) {
    size_t i = at, c = 0u; /* `c` characters of the arc are behind `i` */
    int number = 1, hyphen = 0;
    while (i < n && p[i] != 47u) {
      uint32_t cp = p[i++];
      if (cp >= 0x80u) {
        unsigned more = cp >= 0xF0u ? 3u : cp >= 0xE0u ? 2u : 1u;
        cp &= 0x3Fu >> more;
        while (more-- != 0u) cp = cp << 6 | (p[i++] & 0x3Fu);
      }
      if (!P_label_char(cp)) return 0;
      if (cp < 48u || cp > 57u) number = 0;
      if (cp == 45u && c == 3u && hyphen) return 0;
      hyphen = cp == 45u;
      c++;
    }
    if (c == 0u || p[at] == 45u || hyphen) return 0;
    if (number && c > 1u && p[at] == 48u) return 0;
    if (root && arc == 0u) {
      if (number && (c > 1u || p[at] > 50u)) return 0;
      forty = number ? p[at] < 50u
                     : (c == 3u && memcmp(p + at, "ISO", 3u) == 0) || (c == 5u && memcmp(p + at, "ITU-T", 5u) == 0);
    } else if (forty && arc == 1u && number && (c > 2u || (c == 2u && p[at] > 51u))) {
      return 0;
    }
    if (i == n) return 1;
    at = i + 1u;
  }
}
"""


def _elements(text: str, join: str = "", of=DURATION_ELEMENTS) -> str:
    """C's `text` once for each element of a DURATION, whose name is in the place of `@`."""
    return join.join(text.replace("@", element) for element in of)


_OF_A_CLOCK = DURATION_ELEMENTS[4:]
_BUT_WEEKS = tuple(e for e in DURATION_ELEMENTS if e != "weeks")

#: A DURATION (X.680 38.4.4) and its notation, which X.690 has without the `P` (8.26.5.2).
_DURATION_IO = (
    r"""
/* How many decimal digits `v` has. */
static unsigned P_decimals(uint64_t v) {
  unsigned n = 1u;
  while (v > 9u) { v /= 10u; n++; }
  return n;
}
/* The octets that X.690 8.26.5.2 has of a DURATION. */
static size_t P_duration_size(const P_duration *d) {
  size_t n = d->number_of_digits != 0u ? 1u + (size_t)d->number_of_digits : 0u;
"""
    + _elements("  if (d->has_@) n += P_decimals(d->@) + 1u;\n")
    + f"  return n + ({_elements('d->has_@', ' || ', _OF_A_CLOCK)});\n}}\n"
    + r"""/* `*d`, the DURATION `v` as each encoding has it, without its zero elements but the last (X.690 11.9.1 d), X.691
 * 32.6.3, X.696 29.4.4). P_E_VALUE where it is none: with no element, with weeks beside another (X.691 32.6.2), or
 * with a fraction of more digits than it says (32.6.5). P_E_LIMIT where it is past what this codec carries: a number
 * past 2^63 - 1, or a notation of more than @MOST@ characters, as on the other rails. */
static int P_duration_held(const P_duration *v, P_duration *d) {
  uint64_t most = v->fractional_value;
  int less = 0; /* whether an element of less significance is there */
"""
    + f"  if (!v->has_weeks == !({_elements('v->has_@', ' || ', _BUT_WEEKS)})) return P_E_VALUE;\n"
    + r"""  if (v->number_of_digits == 0u ? most != 0u : P_decimals(most) > v->number_of_digits) return P_E_VALUE;
  *d = *v;
"""
    + _elements(
        "  if (!d->has_@) {\n    d->@ = 0u;\n  } else {\n    if (d->@ > most) most = d->@;\n"
        "    d->has_@ = !less || d->@ != 0u;\n    less = 1;\n  }\n",
        of=DURATION_ELEMENTS[::-1],
    )
    + r"""  if (most > (uint64_t)INT64_MAX || v->number_of_digits >= @MOST@u) return P_E_LIMIT;
  return P_duration_size(d) >= @MOST@u ? P_E_LIMIT : P_OK;
}
static int P_duration_is(const P_duration *x, const P_duration *y) {
"""
    + "  return x->number_of_digits == y->number_of_digits && x->fractional_value == y->fractional_value &&\n         "
    + _elements("x->has_@ == y->has_@ && x->@ == y->@", " &&\n         ")
    + r""";
}
/* Whether two DURATIONs are one, which is whether they have one encoding. */
static int P_duration_same(const P_duration *x, const P_duration *y) {
  P_duration a, b;
  return P_duration_held(x, &a) == P_OK && P_duration_held(y, &b) == P_OK && P_duration_is(&a, &b);
}
/* `v` in `n` digits, with zeros in front; the place behind them. */
static uint8_t *P_decimal_put(uint8_t *p, uint64_t v, size_t n) {
  size_t i;
  for (i = n; i-- != 0u; v /= 10u) p[i] = (uint8_t)(48u + v % 10u);
  return p + n;
}
/* The P_duration_size octets of `d`, which P_duration_held gave. */
static void P_duration_put(const P_duration *d, uint8_t *p) {
"""
    + "".join(
        (
            f"  if ({_elements('d->has_@', ' || ', _OF_A_CLOCK)}) *p++ = 'T';\n"
            if e == "hours"
            else ""
        )
        + f"  if (d->has_{e}) {{\n    p = P_decimal_put(p, d->{e}, P_decimals(d->{e}));\n    *p++ = '{c}';\n  }}\n"
        for e, c in zip(DURATION_ELEMENTS, "YMWDHMS")
    )
    + r"""  if (d->number_of_digits != 0u) { /* between the last number and its designator */
    const uint8_t last = p[-1];
    p[-1] = '.';
    p = P_decimal_put(p, d->fractional_value, (size_t)d->number_of_digits);
    *p = last;
  }
}
/* The number whose digits begin at `*i`, which is behind them then. Of one past 2^63 - 1 `*past` is set. */
static uint64_t P_decimal_get(const uint8_t *p, size_t n, size_t *i, int *past) {
  uint64_t v = 0u;
  for (; *i < n && P_digits(p + *i, 1u); ++*i) {
    const uint64_t digit = p[*i] - 48u;
    if (v > ((uint64_t)INT64_MAX - digit) / 10u) *past = 1; else v = v * 10u + digit;
  }
  return v;
}
/* The DURATION of the contents octets `p` (X.690 8.26.5), in each notation that X.680 38.3.6 has of it, which is
 * what BER sends: with a comma for the stop, and with zero elements, which it has no more. */
static int P_duration_get(const uint8_t *p, size_t n, P_duration *d) {
  static const char designator[] = "YMWDHMS";
  uint64_t of[7] = {0u};
  unsigned there = 0u, at = 0u, end = 4u; /* the elements that may still come, up to a `T` those of a day */
  size_t i = 0u;
  int past = 0, st;
  P_duration read;
  memset(&read, 0, sizeof read);
  if (n >= @MOST@u) return P_E_LIMIT;
  while (i < n) {
    size_t from;
    if (p[i] == 'T' && end == 4u) {
      at = 4u;
      end = 7u;
      i++;
    }
    from = i;
    const uint64_t v = P_decimal_get(p, n, &i, &past);
    if (i == from || (p[from] == '0' && i - from > 1u)) return P_E_MALFORMED;
    if (i < n && (p[i] == '.' || p[i] == ',')) { /* the last one's alone */
      from = ++i;
      read.fractional_value = P_decimal_get(p, n, &i, &past);
      read.number_of_digits = i - from;
      if (i == from || i + 1u != n) return P_E_MALFORMED;
    }
    while (at < end && (i == n || designator[at] != p[i])) at++;
    if (at == end) return P_E_MALFORMED;
    of[at] = v;
    there |= 1u << at++;
    i++;
  }
"""
    + "".join(
        f"  read.has_{e} = (uint8_t)(there >> {at} & 1u);\n  read.{e} = of[{at}];\n"
        for at, e in enumerate(DURATION_ELEMENTS)
    )
    + r"""  st = P_duration_held(&read, d);
  if (st == P_OK && past) st = P_E_LIMIT;
  return st == P_E_VALUE ? P_E_MALFORMED : st;
}
"""
).replace("@MOST@", str(MAX_DECIMAL_DIGITS))

_BYTE_IO = r"""
/* --- octet-aligned I/O (COER and the byte rule) --------------------------------------------- */
typedef struct { uint8_t *p, *end; } P_bw;
typedef struct { const uint8_t *p, *end; } P_br;
#define P_NEED(w, k) do { if ((size_t)((w)->end - (w)->p) < (size_t)(k)) return P_E_SPACE; } while (0)
#define P_HAVE(r, k) do { if ((size_t)((r)->end - (r)->p) < (size_t)(k)) return P_E_TRUNC; } while (0)

/* Big-endian words of 1, 2, 4 and 8 octets as single loads and stores (a byte swap on a
 * little-endian host) -- the widths every fixed-size INTEGER takes -- and a loop otherwise.
 * `n` is a constant at almost every call site, so the tests fold away. */
#if defined(__GNUC__) && defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
#define P_BSWAP16(x) __builtin_bswap16(x)
#define P_BSWAP32(x) __builtin_bswap32(x)
#define P_BSWAP64(x) __builtin_bswap64(x)
#define P_NATIVE_WORDS 1
#elif defined(__GNUC__) && defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
#define P_BSWAP16(x) (x)
#define P_BSWAP32(x) (x)
#define P_BSWAP64(x) (x)
#define P_NATIVE_WORDS 1
#else
#define P_NATIVE_WORDS 0
#endif
static inline P_HOT void P_store_be(uint8_t *p, uint64_t v, unsigned n) {
#if P_NATIVE_WORDS
  if (n == 8u) { uint64_t x = P_BSWAP64(v); memcpy(p, &x, 8); return; }
  if (n == 4u) { uint32_t x = P_BSWAP32((uint32_t)v); memcpy(p, &x, 4); return; }
  if (n == 2u) { uint16_t x = P_BSWAP16((uint16_t)v); memcpy(p, &x, 2); return; }
#endif
  while (n-- > 0u) { p[n] = (uint8_t)v; v >>= 8; }
}
static inline P_HOT uint64_t P_load_be(const uint8_t *p, unsigned n) {
  uint64_t v = 0;
  unsigned i;
#if P_NATIVE_WORDS
  if (n == 8u) { uint64_t x; memcpy(&x, p, 8); return P_BSWAP64(x); }
  if (n == 4u) { uint32_t x; memcpy(&x, p, 4); return P_BSWAP32(x); }
  if (n == 2u) { uint16_t x; memcpy(&x, p, 2); return P_BSWAP16(x); }
#endif
  for (i = 0; i < n; i++) v = (v << 8) | p[i];
  return v;
}
static inline P_HOT unsigned P_uoctets(uint64_t v) { /* minimal octets of an unsigned value, >= 1 */
  unsigned n = 1;
  while (n < 8u && (v >> (8u * n)) != 0u) n++;
  return n;
}
static inline P_HOT int P_int_minimal(const uint8_t *p, size_t n) { /* X.690 8.3.2 */
  if (n == 0u || p == NULL) return 0;          /* one octet at least */
  if (n == 1u) return 1;
  /* the first nine bits are not all one bit: fewer octets would spell the same number */
  return !((p[0] == 0x00u && (p[1] & 0x80u) == 0u) || (p[0] == 0xFFu && (p[1] & 0x80u) != 0u));
}
static inline P_HOT unsigned P_soctets(int64_t v) { /* minimal two's complement octets, >= 1 */
  unsigned n = 1;
  while (n < 8u) {
    int64_t lo = -((int64_t)1 << (8u * n - 1u)), hi = ((int64_t)1 << (8u * n - 1u)) - 1;
    if (v >= lo && v <= hi) break;
    n++;
  }
  return n;
}
"""

#: IEEE 754's quiet NaN with no payload, in 4 octets and 8: the one encoding a canonical rule has of
#: NOT-A-NUMBER (`oer._IEEE_NAN`).
_NAN_BITS = {4: "0x7FC00000u", 8: "0x7FF8000000000000ull"}
#: The bit of a generated codec's `held` that says a type holds a REAL which is no number other than
#: zero, by `values.real_key`.
_REAL_HELD = {"0": 1, "-0": 2, "inf": 4, "-inf": 8, "nan": 16}

_REAL_IO = r"""
/* --- REAL (X.680 21, X.690 8.5 and 11.3.1, X.696 12, X.691 15) ------------------------------- */
/* A REAL this compiler translates has a constraint that fits IEEE 754 binary32 or binary64 (X.696
 * 12.2, 12.3): its C value is a float or a double. A number of the type is M x 2^E with M within
 * [mlo, mhi] and E within [elo, ehi], and `held` says which other values it has: 1 plus zero, 2
 * minus zero, 4 PLUS-INFINITY, 8 MINUS-INFINITY, 16 NOT-A-NUMBER. A list of components holds none
 * of them (X.680 21.5 NOTE 2); a union adds them. Nothing here calls libm. */

/* A finite, non-zero binary64 value's bits as S x M x 2^E with M odd: X.690 11.3.1's spelling. */
static void P_real_split(uint64_t b, uint64_t *m, int *e, int *neg) {
  int x = (int)((b >> 52) & 0x7FFu);
  *neg = (int)(b >> 63);
  *m = b & 0xFFFFFFFFFFFFFull;
  if (x) *m |= 1ull << 52;
  *e = x ? x - 1075 : -1074;
  while (!(*m & 1u)) { *m >>= 1; ++*e; }
}

/* Whether S x M x 2^E (M odd) is M' x 2^E' for some M' within [mlo, mhi] and E' within [elo, ehi]:
 * every other spelling is M x 2^k, E - k for k >= 0, and |M'| grows with k, so the least k that
 * brings E within ehi and |M'| up to the least of its sign is the only one to try. Every bound is
 * past 2^53 by nothing (X.696 12.3). */
static int P_real_admit(uint64_t m, int e, int neg, int64_t mlo, int64_t mhi, int elo, int ehi) {
  const int64_t least = neg ? -mhi : mlo, most = neg ? -mlo : mhi; /* of M', its sign left out */
  int k = e > ehi ? e - ehi : 0, bits = 0;
  uint64_t t = m;
  while (t) { bits++; t >>= 1; }
  if (bits + k > 62) return 0;
  while ((int64_t)(m << k) < least) k++;
  return e - k >= elo && (int64_t)(m << k) <= most;
}

/* Whether `v` is a value of the type. */
static int P_real_ok(double v, unsigned held, int64_t mlo, int64_t mhi, int elo, int ehi) {
  uint64_t b, m;
  int e, neg;
  memcpy(&b, &v, 8u);
  if ((b << 1) == 0u) return (held & (b >> 63 ? 2u : 1u)) != 0u;
  if (((b >> 52) & 0x7FFu) == 0x7FFu) return (held & (b << 12 ? 16u : b >> 63 ? 8u : 4u)) != 0u;
  P_real_split(b, &m, &e, &neg);
  return P_real_admit(m, e, neg, mlo, mhi, elo, ehi);
}

/* S x M x 2^E as a binary64 (M odd, and the value one P_real_admit held to binary64's bounds). */
static double P_real_make(uint64_t m, int e, int neg) {
  int bits = 0, top;
  uint64_t t = m, b;
  double v;
  while (t) { bits++; t >>= 1; }
  top = e + bits - 1;
  if (top >= -1022) b = ((uint64_t)(top + 1023) << 52) | ((m << (53 - bits)) & 0xFFFFFFFFFFFFFull);
  else b = m << (e + 1074);
  if (neg) b |= 1ull << 63;
  memcpy(&v, &b, 8u);
  return v;
}

/* Whether two REALs are one value: `==` takes minus zero for zero, and no NaN for another, though
 * NOT-A-NUMBER is one value (X.680 21.3). */
static int P_real_same(double a, double b) {
  return a != a ? b != b : memcmp(&a, &b, sizeof a) == 0;
}

/* X.690 8.5.9: the octet of a value that is no number other than zero, if the type holds it. */
static int P_real_special(const uint8_t *p, size_t n, double *v, unsigned held) {
  static const uint64_t bits[4] = {0x7FF0000000000000ull, 0xFFF0000000000000ull,
                                   0x7FF8000000000000ull, 0x8000000000000000ull};
  static const uint8_t bit[4] = {4u, 8u, 16u, 2u};
  unsigned which = p[0] & 0x3Fu;
  if (n != 1u || which > 3u || !(held & bit[which])) return P_E_MALFORMED;
  memcpy(v, &bits[which], 8u);
  return P_OK;
}

/* X.690 8.5 under 11.3.1: an admitted value's contents octets, none for plus zero; at most 10. */
static size_t P_real_put(double v, uint8_t *out) {
  uint64_t b, m;
  int e, neg;
  size_t n = 0u, k = 0u;
  uint8_t mant[8];
  memcpy(&b, &v, 8u);
  if (b == 0u) return 0u;
  if ((b << 1) == 0u || ((b >> 52) & 0x7FFu) == 0x7FFu) { /* 8.5.9 */
    out[0] = (b << 1) == 0u ? 0x43u : b << 12 ? 0x42u : b >> 63 ? 0x41u : 0x40u;
    return 1u;
  }
  P_real_split(b, &m, &e, &neg);
  out[n++] = (uint8_t)(0x80u | (neg ? 0x40u : 0u) | (e >= -128 && e <= 127 ? 0u : 1u));
  if (e >= -128 && e <= 127) {
    out[n++] = (uint8_t)(e & 0xFF);
  } else {
    out[n++] = (uint8_t)(((unsigned)e >> 8) & 0xFFu);
    out[n++] = (uint8_t)(e & 0xFF);
  }
  while (m) { mant[k++] = (uint8_t)(m & 0xFFu); m >>= 8; }
  while (k) out[n++] = mant[--k];
  return n;
}

/* X.690 8.5 under 11.3.1, as PER (X.691 15) sends it: plus zero as no octets, 8.5.9's one octet, or
 * the binary form -- base 2, F = 0, the exponent and an odd mantissa in the fewest octets. A number
 * of the type is base 2, so 11.3.1 gives it no other spelling: a decimal encoding is
 * P_E_MALFORMED, as is a canonical one of no value of the type. */
static int P_real_get(const uint8_t *p, size_t n, double *v, unsigned held, int64_t mlo, int64_t mhi, int elo,
                      int ehi) {
  size_t pos, count, i;
  uint64_t m = 0u;
  int e;
  if (n == 0u) {
    if (!(held & 1u)) return P_E_MALFORMED;
    *v = 0.0;
    return P_OK;
  }
  if ((p[0] & 0xC0u) == 0x40u) return P_real_special(p, n, v, held);
  if (!(p[0] & 0x80u) || (p[0] & 0x3Cu)) return P_E_MALFORMED;
  /* 8.5.7.4 d)'s counted exponent reads here as four exponent octets, which the checks below
   * refuse: it is a second spelling of three octets or fewer, and past them |E| >= 2^23 */
  count = (size_t)(p[0] & 3u) + 1u;
  pos = 1u;
  if (count > n - pos) return P_E_MALFORMED;
  if (count > 1u && ((p[pos] == 0x00u && !(p[pos + 1u] & 0x80u)) ||
                     (p[pos] == 0xFFu && (p[pos + 1u] & 0x80u))))
    return P_E_MALFORMED;
  if (count > 2u) return P_E_MALFORMED; /* canonical, but |E| >= 2^15: no value of the type */
  e = count == 1u ? (int)(int8_t)p[pos] : (int)(int16_t)(uint16_t)((p[pos] << 8) | p[pos + 1u]);
  pos += count;
  if (pos == n || p[pos] == 0x00u || !(p[n - 1u] & 1u)) return P_E_MALFORMED;
  if (n - pos > 7u) return P_E_MALFORMED; /* an odd mantissa past 2^56: no binary64 value */
  for (i = pos; i < n; i++) m = (m << 8) | p[i];
  if (!P_real_admit(m, e, (p[0] & 0x40u) != 0u, mlo, mhi, elo, ehi)) return P_E_MALFORMED;
  *v = P_real_make(m, e, (p[0] & 0x40u) != 0u);
  return P_OK;
}

/* X.690 8.5 as BER reads it (DER out, BER in): base 2, 8 or 16, any F, any exponent and mantissa
 * octets, the same value held to the same constraint. A decimal encoding (8.5.8) names a base-10
 * value, which is none of a base-2 type; one of zero, which has no base, is a spelling this compiler
 * does not read (P_E_LIMIT for either). */
static int P_real_get_ber(const uint8_t *p, size_t n, double *v, unsigned held, int64_t mlo, int64_t mhi, int elo,
                          int ehi) {
  size_t pos, count, end, i;
  uint64_t m = 0u;
  int64_t e, x;
  unsigned base;
  int neg, k;
  if (n == 0u) {
    if (!(held & 1u)) return P_E_MALFORMED;
    *v = 0.0;
    return P_OK;
  }
  if (!(p[0] & 0x80u)) return (p[0] & 0x40u) ? P_real_special(p, n, v, held) : P_E_LIMIT;
  base = (p[0] >> 4) & 3u;
  if (base == 3u) return P_E_MALFORMED;
  k = base == 0u ? 1 : base == 1u ? 3 : 4;
  neg = (p[0] & 0x40u) != 0u;
  if ((p[0] & 3u) == 3u) {
    if (n < 2u || p[1] == 0u) return P_E_MALFORMED;
    count = p[1];
    pos = 2u;
    if (count >= 2u && n >= 4u && ((p[2] == 0x00u && !(p[3] & 0x80u)) || (p[2] == 0xFFu && (p[3] & 0x80u))))
      return P_E_MALFORMED; /* 8.5.7.4 d): the first nine bits all zeros or all ones */
  } else {
    count = (size_t)(p[0] & 3u) + 1u;
    pos = 1u;
  }
  if (count > n - pos) return P_E_MALFORMED;
  i = pos + count; /* the mantissa: past its leading zero octets and its trailing ones */
  end = n;
  while (i < end && p[i] == 0u) i++;
  if (i == end) {
    if (!(held & (neg ? 2u : 1u))) return P_E_MALFORMED;
    *v = neg ? -0.0 : 0.0;
    return P_OK;
  }
  x = 0;
  while (p[end - 1u] == 0u) { end--; x += 8; }
  if (end - i > 8u) return P_E_MALFORMED; /* an odd mantissa past 2^57: no binary64 value */
  for (; i < end; i++) m = (m << 8) | p[i];
  while (!(m & 1u)) { m >>= 1; x++; }
  while (count > 1u && ((p[pos] == 0x00u && !(p[pos + 1u] & 0x80u)) ||
                        (p[pos] == 0xFFu && (p[pos + 1u] & 0x80u)))) {
    pos++;
    count--;
  }
  if (count > 4u) return P_E_MALFORMED; /* |E| >= 2^31: no value of the type */
  e = (p[pos] & 0x80u) ? -1 : 0;
  for (i = 0u; i < count; i++) e = (int64_t)((uint64_t)e << 8 | p[pos + i]);
  e = e * k + ((p[0] >> 2) & 3u) + x;
  if (e < -100000 || e > 100000) return P_E_MALFORMED;
  if (!P_real_admit(m, (int)e, neg, mlo, mhi, elo, ehi)) return P_E_MALFORMED;
  *v = P_real_make(m, (int)e, neg);
  return P_OK;
}

/* A REAL whose constraint fits neither format is its X.690 contents octets in C, spelled as 11.3 has it:
 * none for plus zero, 8.5.9's octet for minus zero, an infinity or NOT-A-NUMBER, 11.3.1's binary form for a
 * number of base 2 and 11.3.2's characters for one of base 10. Of base 2 it is a number that a binary64
 * holds; of base 10 the digits may be any number, and the exponent is within 10^17 of zero. */
typedef struct {
  unsigned base, which; /* 2 or 10; or 0, and `which` is what P_real_ok's `held` has for the value */
  int minus, bits;
  int64_t e;            /* a number is S x M x base^e with M no multiple of the base, and M is */
  uint64_t m;           /* `m`, `bits` long, in base 2, */
  const uint8_t *digit; /* and `digits` characters from `digit` on in base 10 */
  size_t digits;
} P_number;

/* The value that `n` octets are the one spelling of. */
static int P_number_get(const uint8_t *p, size_t n, P_number *x) {
  static const uint8_t which[4] = {4u, 8u, 16u, 2u};
  size_t i = 1u;
  uint64_t t;
  int below;
  memset(x, 0, sizeof *x);
  if (n == 0u) {
    x->which = 1u;
    return P_OK;
  }
  if (p == NULL) return P_E_MALFORMED;
  if ((p[0] & 0xC0u) == 0x40u) {
    if (n != 1u || p[0] > 0x43u) return P_E_MALFORMED;
    x->which = which[p[0] & 3u];
    return P_OK;
  }
  if (p[0] & 0x80u) {
    if (p[0] & 0x3Cu) return P_E_MALFORMED; /* another base than 2, or an F */
    if (p[0] & 2u) return P_E_LIMIT;        /* an exponent of three octets or more */
    if (p[0] & 1u) {
      if (n < 4u) return P_E_MALFORMED;
      x->e = (int16_t)(uint16_t)((p[1] << 8) | p[2]);
      if (x->e >= -128 && x->e <= 127) return P_E_MALFORMED;
      i = 3u;
    } else {
      if (n < 3u) return P_E_MALFORMED;
      x->e = (int8_t)p[1];
      i = 2u;
    }
    if (p[i] == 0u || !(p[n - 1u] & 1u)) return P_E_MALFORMED;
    if (n - i > 7u) return P_E_LIMIT;
    for (; i < n; i++) x->m = (x->m << 8) | p[i];
    for (t = x->m; t != 0u; t >>= 1) x->bits++;
    if (x->bits > 53 || x->e < -1074 || x->e + x->bits > 1024) return P_E_LIMIT;
    x->base = 2u;
    x->minus = (p[0] & 0x40u) != 0u;
    return P_OK;
  }
  if (p[0] != 3u) return P_E_MALFORMED;
  if (n > 1u && p[1] == '-') {
    x->minus = 1;
    i++;
  }
  x->digit = p + i;
  while (i < n && P_digits(p + i, 1u)) i++;
  x->digits = (size_t)(p + i - x->digit);
  if (x->digits == 0u || x->digit[0] == '0' || p[i - 1u] == '0') return P_E_MALFORMED;
  if (n - i < 3u || p[i] != '.' || p[i + 1u] != 'E') return P_E_MALFORMED;
  i += 2u;
  x->base = 10u;
  if (n - i == 2u && p[i] == '+' && p[i + 1u] == '0') return P_OK;
  below = p[i] == '-';
  if (below) i++;
  if (i == n || p[i] == '0' || !P_digits(p + i, n - i)) return P_E_MALFORMED;
  if (n - i > 18u) return P_E_LIMIT;
  for (; i < n; i++) x->e = 10 * x->e + (p[i] - '0');
  if (x->e > 100000000000000000) return P_E_LIMIT;
  if (below) x->e = -x->e;
  return P_OK;
}
static int P_number_ok(const uint8_t *p, size_t n) {
  P_number x;
  return P_number_get(p, n, &x);
}

/* What a constraint says of such a REAL (X.696 8.2): `held` as P_real_ok has it, and M'x base^E' for some
 * M' and E' within its bounds. `bases`, 1 for 2 and 2 for 10, are those of the numbers with a plus and of
 * those with a minus; `low` and `high` hold their M', the sign left out, and are NULL where nothing does. */
typedef struct { size_t bits; uint64_t top; int more; const char *digits; size_t length; } P_extent;
typedef struct {
  unsigned held, bases[2];
  const P_extent *low[2], *high[2]; /* its bits, the first 64, if a 1 is after them; its digits */
  int64_t elo, ehi;
} P_number_of;

/* How often M is multiplied by its base to be `b` at least (`up`), or can be to be `b` at most: -1 where M
 * is more. The digits of M x base^k are M's and zeros, so the two are compared at one length. */
static int64_t P_number_times(const P_number *x, const P_extent *b, int up) {
  int64_t k = x->base == 2u ? (int64_t)b->bits - x->bits : (int64_t)b->length - (int64_t)x->digits;
  int c;
  if (k < 0) return up ? 0 : -1;
  if (x->base == 2u) {
    const uint64_t top = x->m << (64 - x->bits);
    c = top != b->top ? (top < b->top ? -1 : 1) : b->more ? -1 : 0;
  } else {
    c = memcmp(x->digit, b->digits, x->digits);
    if (c == 0 && strspn(b->digits + x->digits, "0") != (size_t)k) c = -1;
  }
  return up ? k + (c < 0) : k - (c > 0);
}
/* As `P_number_ok`, and whether the value is one that `k` lets through. Every spelling of a number is M x base^i,
 * e - i for an i >= 0: `first` to `last` are those that have both within their bounds. */
static int P_number_in(const uint8_t *p, size_t n, const P_number_of *k) {
  P_number x;
  int64_t first = 0, last = INT64_MAX;
  int st = P_number_get(p, n, &x);
  if (st != P_OK) return st;
  if (x.base == 0u) return k->held & x.which ? P_OK : P_E_MALFORMED;
  if (!(k->bases[x.minus] & (x.base == 2u ? 1u : 2u))) return P_E_MALFORMED;
  if (k->low[x.minus] != NULL) first = P_number_times(&x, k->low[x.minus], 1);
  if (k->high[x.minus] != NULL) last = P_number_times(&x, k->high[x.minus], 0);
  if (x.e - k->ehi > first) first = x.e - k->ehi;
  if (x.e - k->elo < last) last = x.e - k->elo;
  return first <= last ? P_OK : P_E_MALFORMED;
}

/* X.690 8.5.8 as BER reads it, a number of ISO 6093 in the form that the first octet names, spelled as 11.3.2
 * has it: its digits without the zeros before and after them, FULL STOP, E and the exponent. */
static int P_number_text(const uint8_t *p, size_t n, P_arena *a, const uint8_t **out, size_t *len) {
  static const uint8_t minus_zero = 0x43u;
  uint8_t tail[20], *to;
  size_t i = 1u, from, whole, all, tens = 0u, first = 0u, last = 0u, k, t = sizeof tail;
  int minus, below = 0;
  int64_t e = 0;
  uint64_t u;
  if (p[0] == 0u || p[0] > 3u) return P_E_MALFORMED;
  while (i < n && p[i] == ' ') i++;
  minus = i < n && p[i] == '-';
  if (minus || (i < n && p[i] == '+')) i++;
  from = i;
  while (i < n && P_digits(p + i, 1u)) i++;
  whole = all = i - from;
  if (p[0] != 1u) {
    if (i == n || (p[i] != '.' && p[i] != ',')) return P_E_MALFORMED;
    for (i++; i < n && P_digits(p + i, 1u); i++) all++;
  }
  if (all == 0u) return P_E_MALFORMED;
  if (p[0] == 3u) {
    if (i == n || (p[i] != 'E' && p[i] != 'e')) return P_E_MALFORMED;
    i++;
    below = i < n && p[i] == '-';
    if (below || (i < n && p[i] == '+')) i++;
    if (i == n || !P_digits(p + i, n - i)) return P_E_MALFORMED;
    while (i < n && p[i] == '0') i++;
    tens = n - i;
    for (; i < n; i++)
      if (tens <= 18u) e = 10 * e + (p[i] - '0');
  }
  if (i != n) return P_E_MALFORMED;
  for (k = 0u; k < all; k++) /* a digit after the FULL STOP or COMMA is one place further on */
    if (p[from + k + (k >= whole)] != '0') {
      if (last == 0u) first = k;
      last = k + 1u;
    }
  if (last == 0u) { /* a zero has no base: 8.5.2, 8.5.3 */
    *out = &minus_zero;
    *len = minus ? 1u : 0u;
    return P_OK;
  }
  e = (below ? -e : e) + (int64_t)whole - (int64_t)last;
  if (tens > 18u || e > 100000000000000000 || e < -100000000000000000) return P_E_LIMIT;
  u = e < 0 ? (uint64_t)-e : (uint64_t)e;
  do { tail[--t] = (uint8_t)('0' + u % 10u); u /= 10u; } while (u != 0u);
  if (e <= 0) tail[--t] = e == 0 ? '+' : '-';
  *len = 3u + (minus ? 1u : 0u) + (last - first) + (sizeof tail - t);
  to = (uint8_t *)P_alloc(a, *len, 1u, 1u);
  if (to == NULL) return P_E_LIMIT;
  *out = to;
  *to++ = 3u;
  if (minus) *to++ = '-';
  for (k = first; k < last; k++) *to++ = p[from + k + (k >= whole)];
  *to++ = '.';
  *to++ = 'E';
  memcpy(to, tail + t, sizeof tail - t);
  return P_OK;
}
/* X.690 8.5 as BER reads it, in 11.3's spelling: the octets as they came where they have it, and else in
 * the arena. */
static int P_number_ber(const uint8_t *p, size_t n, P_arena *a, const uint8_t **out, size_t *len) {
  uint8_t *to;
  double v;
  int st;
  *out = p;
  *len = n;
  if (P_number_ok(p, n) == P_OK) return P_OK;
  if (!(p[0] & 0xC0u)) return P_number_text(p, n, a, out, len);
  if (!(p[0] & 0x80u)) return P_E_MALFORMED;
  st = P_real_get_ber(p, n, &v, 3u, -9007199254740991, 9007199254740991, -1074, 971); /* a binary64 */
  if (st != P_OK) return st;
  to = (uint8_t *)P_alloc(a, 10u, 1u, 1u);
  if (to == NULL) return P_E_LIMIT;
  *out = to;
  *len = P_real_put(v, to);
  return P_OK;
}
"""

_COER_IO = r"""
/* --- X.696 CANONICAL-OER primitives ---------------------------------------------------------- */
static inline P_HOT int P_oer_put_len(P_bw *w, size_t n) { /* 8.6: short form below 128, else minimal long */
  if (n < 128u) { P_NEED(w, 1); *w->p++ = (uint8_t)n; return P_OK; }
  {
    unsigned k = P_uoctets((uint64_t)n);
    P_NEED(w, 1u + k);
    *w->p++ = (uint8_t)(0x80u | k);
    P_store_be(w->p, (uint64_t)n, k);
    w->p += k;
  }
  return P_OK;
}
/* 30: the octets from `start` to the cursor become an open type -- its length determinant moved
 * in front of them (X.696 16.5, 20.2). */
static int P_oer_wrap(P_bw *w, uint8_t *start) {
  size_t n = (size_t)(w->p - start);
  size_t k = n < 128u ? 1u : 1u + P_uoctets((uint64_t)n);
  P_bw h;
  if ((size_t)(w->end - w->p) < k) return P_E_SPACE;
  memmove(start + k, start, n);
  h.p = start;
  h.end = start + k;
  w->p += k;
  return P_oer_put_len(&h, n);
}
/* A SET OF of two elements or more (`P_set`; X.696 31.8): begun, its next element written, and ended. */
static P_APART int P_oer_set_begin(P_bw *w, P_set *s, size_t n) {
  s->at = 0u;
  return P_set_open(s, w->p, &w->end, n, w->sort);
}
static P_APART int P_oer_set_put(P_bw *w, P_set *s) {
  const size_t at = s->at, n = (size_t)(w->p - s->base);
  if (n >= SIZE_MAX / 8u) return P_E_LIMIT;
  s->at = 8u * n;
  return P_set_add(s, at, SIZE_MAX);
}
static P_APART int P_oer_set_end(P_bw *w, P_set *s) {
  if (!s->ordered) {
    const size_t n = (size_t)(w->p - s->base);
    uint8_t *copy;
    P_elem e;
    uint32_t i;
    if ((size_t)(w->end - w->p) < n) return P_E_SPACE;
    i = P_set_sort(s);
    copy = w->end - n;
    memcpy(copy, s->base, n);
    w->p = s->base;
    while (i != UINT32_MAX) {
      i = P_set_get(s->table, i, &e);
      memcpy(w->p, copy + (e.at >> 3), (e.end - e.at) >> 3);
      w->p += (e.end - e.at) >> 3;
    }
  }
  w->end = s->end;
  return P_OK;
}
/* 20.1 NOTE 3: an untagged CHOICE's outermost tag is the one its own encoding begins with, so the tag at
 * `*start` is there twice: once in front of the encoding, which moves up by it, and `*start` with it. */
static int P_oer_tag_again(P_bw *w, uint8_t **start) {
  uint8_t *from = *start;
  size_t k = 1u;
  if ((from[0] & 0x3Fu) == 0x3Fu) while ((from[k++] & 0x80u) != 0u) { } /* 8.7.2.3 */
  P_NEED(w, k);
  memmove(from + k, from, (size_t)(w->p - from));
  w->p += k;
  *start = from + k;
  return P_OK;
}
/* 8.7.2: a tag as one number: its one octet, or its first octet above the 32 bits of a number past 62. */
static int P_oer_get_tag(P_br *r, uint64_t *tag) {
  uint64_t n = 0u;
  unsigned o;
  P_HAVE(r, 1);
  o = *r->p++;
  *tag = o;
  if ((o & 0x3Fu) != 0x3Fu) return P_OK;
  do {
    P_HAVE(r, 1);
    o = *r->p++;
    if (o == 0x80u && n == 0u) return P_E_MALFORMED; /* 8.7.2.3 c) */
    n = (n << 7) | (o & 0x7Fu);
    if (n > 0xFFFFFFFFu) return P_E_LIMIT;
  } while ((o & 0x80u) != 0u);
  if (n < 63u) return P_E_MALFORMED; /* 8.7.2.2: in the first octet */
  *tag = (*tag << 32) | n;
  return P_OK;
}
/* 20.2: the status of a tag that is no alternative's where a later version may have added one, its first
 * octet read: what is wrong with the tag, or P_E_LIMIT. */
static int P_oer_unknown(P_br *r) {
  uint64_t tag;
  int st;
  r->p--;
  st = P_oer_get_tag(r, &tag);
  return st != P_OK ? st : P_E_LIMIT;
}
static inline P_HOT int P_oer_get_len(P_br *r, size_t *n) { /* 31.2: only the canonical spelling */
  unsigned k;
  uint64_t v;
  P_HAVE(r, 1);
  if ((r->p[0] & 0x80u) == 0u) { *n = r->p[0]; r->p++; return P_OK; }
  k = r->p[0] & 0x7Fu;
  if (k == 0u || k > 8u) return P_E_MALFORMED;
  P_HAVE(r, 1u + k);
  if (r->p[1] == 0u) return P_E_MALFORMED;          /* a redundant leading zero octet */
  v = P_load_be(r->p + 1, k);
  if (v < 128u) return P_E_MALFORMED;               /* the short form was available */
  if (v > (uint64_t)SIZE_MAX) return P_E_LIMIT;
  r->p += 1u + k;
  *n = (size_t)v;
  return P_OK;
}
static inline P_HOT int P_oer_put_uvar(P_bw *w, uint64_t v) { /* 10.3 e) / 17.2's quantity */
  unsigned k = P_uoctets(v);
  P_NEED(w, 1u + k);
  *w->p++ = (uint8_t)k;
  P_store_be(w->p, v, k);
  w->p += k;
  return P_OK;
}
static inline P_HOT int P_oer_get_uvar(P_br *r, uint64_t *v) {
  size_t k;
  int st = P_oer_get_len(r, &k);
  if (st != P_OK) return st;
  if (k == 0u) return P_E_MALFORMED;
  if (k > 8u) return P_E_LIMIT;
  P_HAVE(r, k);
  if (k > 1u && r->p[0] == 0u) return P_E_MALFORMED; /* 31.4: the fewest octets */
  *v = P_load_be(r->p, (unsigned)k);
  r->p += k;
  return P_OK;
}
static inline P_HOT int P_oer_put_svar(P_bw *w, int64_t v) { /* 10.4 e) */
  unsigned k = P_soctets(v);
  P_NEED(w, 1u + k);
  *w->p++ = (uint8_t)k;
  P_store_be(w->p, (uint64_t)v, k);
  w->p += k;
  return P_OK;
}
static inline P_HOT int P_oer_get_svar(P_br *r, int64_t *v) {
  size_t k;
  uint64_t u;
  int st = P_oer_get_len(r, &k);
  if (st != P_OK) return st;
  if (k == 0u) return P_E_MALFORMED;
  if (k > 8u) return P_E_LIMIT;
  P_HAVE(r, k);
  if (k > 1u && ((r->p[0] == 0x00u && (r->p[1] & 0x80u) == 0u) ||
                 (r->p[0] == 0xFFu && (r->p[1] & 0x80u) != 0u)))
    return P_E_MALFORMED;                           /* 31.4: the fewest octets */
  u = P_load_be(r->p, (unsigned)k);
  if (k < 8u && (r->p[0] & 0x80u)) u |= ~(uint64_t)0 << (8u * k);  /* sign-extend */
  *v = (int64_t)u;
  r->p += k;
  return P_OK;
}
"""

_UPER_IO = r"""
/* --- X.691 UNALIGNED PER bit I/O -------------------------------------------------------------
 * Word-at-a-time. The writer keeps its pending bits MSB-aligned in a 64-bit accumulator and
 * flushes whole octets with one big-endian 8-octet store, so a field costs a shift and an OR
 * and a flush happens once per 64 bits; a run of octets at a bit offset `s` moves eight octets
 * per iteration as `hi | (x >> s)`. The reader loads a big-endian 64-bit window at the bit
 * cursor, so a field of up to 57 bits is one load and two shifts, and an unaligned octet run
 * is reassembled eight octets at a time.
 *
 * The 8-octet store can write SCRATCH past the octets it accounts for (the accumulator's
 * not-yet-final bits), always inside the caller's buffer; the encoding is `out[0..len)`.
 * A codec function keeps the writer in a local and hands back only what a field can change
 * (`p`, `acc`, `n`); `start` and `end` are fixed for the whole encode. */
typedef struct { uint8_t *p, *end, *start; uint64_t acc; unsigned n; } P_pw;
typedef struct { const uint8_t *base; size_t pos, len, nbytes; } P_pr; /* pos/len in bits */

static inline P_HOT uint64_t P_be64(const uint8_t *p) {
#if defined(__GNUC__) && defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
  uint64_t v;
  memcpy(&v, p, 8);
  return __builtin_bswap64(v);
#elif defined(__GNUC__) && defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
  uint64_t v;
  memcpy(&v, p, 8);
  return v;
#else
  uint64_t v = 0;
  unsigned i;
  for (i = 0; i < 8u; i++) v = (v << 8) | p[i];
  return v;
#endif
}
static inline P_HOT void P_put_be64(uint8_t *p, uint64_t v) {
#if defined(__GNUC__) && defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
  v = __builtin_bswap64(v);
  memcpy(p, &v, 8);
#elif defined(__GNUC__) && defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
  memcpy(p, &v, 8);
#else
  unsigned i;
  for (i = 0; i < 8u; i++) p[i] = (uint8_t)(v >> (56u - 8u * i));
#endif
}
/* Write the accumulator's whole octets; afterwards fewer than eight bits are pending. */
static inline P_HOT int P_flush(P_pw *w) {
  unsigned k = w->n >> 3, i;
  if (k == 0u) return P_OK;
  if ((size_t)(w->end - w->p) >= 8u) {
    P_put_be64(w->p, w->acc);
  } else {
    if ((size_t)(w->end - w->p) < k) return P_E_SPACE;
    for (i = 0; i < k; i++) w->p[i] = (uint8_t)(w->acc >> (56u - 8u * i));
  }
  w->p += k;
  w->acc = k == 8u ? 0u : w->acc << (8u * k);
  w->n -= 8u * k;
  return P_OK;
}
static inline P_HOT int P_put(P_pw *w, uint64_t v, unsigned bits) { /* bits <= 57, v < 2^bits */
  if (bits == 0u) return P_OK;
  if (w->n + bits > 64u) {
    int st = P_flush(w);
    if (st != P_OK) return st;
  }
  w->acc |= v << (64u - w->n - bits);
  w->n += bits;
  return P_OK;
}
static inline P_HOT int P_put64(P_pw *w, uint64_t v, unsigned bits) { /* bits <= 64 */
  int st;
  if (bits > 32u) {
    st = P_put(w, v >> 32, bits - 32u);
    if (st != P_OK) return st;
    return P_put(w, v & 0xFFFFFFFFu, 32u);
  }
  return P_put(w, v, bits);
}
static inline P_HOT int P_put_octets(P_pw *w, const uint8_t *src, size_t n) {
  size_t i = 0;
  unsigned s;
  uint64_t hi;
  int st = P_flush(w);
  if (st != P_OK) return st;
  if ((size_t)(w->end - w->p) < n) return P_E_SPACE;
  s = w->n;
  if (s == 0u) {
    /* memmove: an open type's encoding is written ahead in this same buffer (`P_open_gap`) and
     * copied back behind its length, source and destination overlapping past the gap. */
    if (n) memmove(w->p, src, n);
    w->p += n;
    return P_OK;
  }
  hi = w->acc; /* s pending bits, MSB-aligned */
  /* Each store below writes the next eight octets of the run, all inside the n checked above:
   * the output advances with `i`, so the loop needs no space test of its own. */
  for (; n - i >= 8u; i += 8u) {
    uint64_t x = P_be64(src + i);
    P_put_be64(w->p, hi | (x >> s));
    hi = x << (64u - s);
    w->p += 8;
  }
  for (; i < n; i++) {
    uint64_t x = src[i];
    *w->p++ = (uint8_t)((hi >> 56) | (x >> s));
    hi = x << (64u - s);
  }
  w->acc = hi;
  return P_OK;
}
static inline int P_pw_finish(P_pw *w) { /* 11.1: pad to an octet; an empty encoding is one octet */
  int st = P_flush(w);
  if (st != P_OK) return st;
  if (w->n > 0u) {
    if (w->p == w->end) return P_E_SPACE;
    *w->p++ = (uint8_t)(w->acc >> 56);
    w->acc = 0u;
    w->n = 0u;
  } else if (w->p == w->start) {
    if (w->p == w->end) return P_E_SPACE;
    *w->p++ = 0u;
  }
  return P_OK;
}

/* The last few octets of the input, as a window zero-padded past its end: the slow path. It
 * takes values, not the reader, so the reader's address never escapes into a call and the
 * cursor a decoder keeps in a local can stay in registers. */
static uint64_t P_window(const uint8_t *base, size_t nbytes, size_t byte) {
  uint64_t v = 0;
  unsigned i;
  for (i = 0; i < 8u; i++) v = (v << 8) | (byte + i < nbytes ? base[byte + i] : 0u);
  return v;
}
/* Eight readable octets at the cursor hold at least 57 bits past it, so the one test that
 * picks the single-load path also answers truncation for every field it serves. */
static inline P_HOT int P_get(P_pr *r, unsigned bits, uint64_t *out) { /* bits <= 57 */
  size_t byte = r->pos >> 3;
  uint64_t w;
  if (bits == 0u) { *out = 0; return P_OK; }
  if (byte + 8u <= r->nbytes) {
    w = P_be64(r->base + byte);
  } else {
    if (r->len - r->pos < bits) return P_E_TRUNC;
    w = P_window(r->base, r->nbytes, byte);
  }
  *out = (w << (r->pos & 7u)) >> (64u - bits);
  r->pos += bits;
  return P_OK;
}
static inline P_HOT int P_get64(P_pr *r, unsigned bits, uint64_t *out) { /* bits <= 64 */
  uint64_t hi, lo;
  int st;
  if (bits <= 32u) return P_get(r, bits, out);
  st = P_get(r, bits - 32u, &hi);
  if (st != P_OK) return st;
  st = P_get(r, 32u, &lo);
  if (st != P_OK) return st;
  *out = (hi << 32) | lo;
  return P_OK;
}
static inline P_HOT int P_get_octets(P_pr *r, uint8_t *dst, size_t n) {
  size_t i = 0;
  unsigned s = (unsigned)(r->pos & 7u);
  const uint8_t *src;
  if ((r->len - r->pos) / 8u < n) return P_E_TRUNC;
  src = r->base + (r->pos >> 3);
  r->pos += 8u * n;
  if (s == 0u) {
    if (n) memcpy(dst, src, n);
    return P_OK;
  }
  /* n octets at bit offset s touch n + 1 input octets, so src[i + 8] exists below. */
  for (; n - i >= 8u; i += 8u) P_put_be64(dst + i, (P_be64(src + i) << s) | (src[i + 8u] >> (8u - s)));
  for (; i < n; i++) dst[i] = (uint8_t)((src[i] << s) | (src[i + 1u] >> (8u - s)));
  return P_OK;
}
/* X.690 11.2.1, X.696 13, X.691 16: the bits after a BIT STRING's last are no part of its value;
 * one set is no value at all (values.py's padding_set), which every encoder refuses. */
static int P_pad_clear(const uint8_t *p, size_t n) {
  return (n & 7u) == 0u || (p[n >> 3] & (0xFFu >> (n & 7u))) == 0u;
}
/* X.680 22.7: the trailing 0 bits of a BIT STRING with a NamedBitList say nothing. How many of the
 * n are left without them; the padding after the n is clear, so octets answer for bits. */
static size_t P_bits_trim(const uint8_t *p, size_t n) {
  size_t i = (n >> 3) + ((n & 7u) != 0u), k = 8u;
  unsigned last;
  while (i != 0u && p[i - 1u] == 0u) i--;
  if (i == 0u) return 0u;
  for (last = p[i - 1u]; !(last & 1u); last >>= 1) k--;
  return 8u * (i - 1u) + k;
}
/* Whether two such values are one: the bits before those trailing 0 bits are the same. */
static int P_bits_same(const uint8_t *a, size_t an, const uint8_t *b, size_t bn) {
  an = P_bits_trim(a, an);
  bn = P_bits_trim(b, bn);
  return an == bn && (an == 0u || memcmp(a, b, (an >> 3) + ((an & 7u) != 0u)) == 0);
}
/* The octets of `want` bits whose first `have` are at p, with 0 bits after them (X.691 16.3). */
static void P_bits_fill(uint8_t *to, const uint8_t *p, size_t have, size_t want) {
  size_t h = (have >> 3) + ((have & 7u) != 0u), n = (want >> 3) + ((want & 7u) != 0u);
  if (h > n) h = n;
  if (h) memcpy(to, p, h);
  if (n > h) memset(to + h, 0, n - h);
}
/* A BIT STRING at `n` bits: its own trailing 0 bits gone, or 0 bits after them in a copy. */
static int P_bits_resize(P_arena *a, P_bits *v, size_t n) {
  if (n > v->n) {
    size_t nb = (n >> 3) + ((n & 7u) != 0u);
    uint8_t *buf = (uint8_t *)P_alloc(a, nb, 1u, 1u);
    if (buf == NULL) return P_E_LIMIT;
    P_bits_fill(buf, v->p, v->n, n);
    v->p = buf;
  }
  v->n = n;
  return P_OK;
}
/* A BIT STRING's n bits, MSB first, and never its padding (X.691 16). */
static inline P_HOT int P_put_bitrun(P_pw *w, const uint8_t *p, size_t n) {
  int st = P_put_octets(w, p, n >> 3);
  if (st != P_OK || (n & 7u) == 0u) return st;
  return P_put(w, (uint64_t)(p[n >> 3] >> (8u - (n & 7u))), (unsigned)(n & 7u));
}
static inline P_HOT int P_get_bitrun(P_pr *r, uint8_t *dst, size_t n) {
  uint64_t v;
  int st = P_get_octets(r, dst, n >> 3);
  if (st != P_OK || (n & 7u) == 0u) return st;
  st = P_get(r, (unsigned)(n & 7u), &v);
  if (st != P_OK) return st;
  dst[n >> 3] = (uint8_t)(v << (8u - (n & 7u)));
  return P_OK;
}
static inline P_HOT unsigned P_bits_for(uint64_t range_minus_one) { /* ceil(log2(range)) */
  unsigned b = 0;
  while (b < 64u && (range_minus_one >> b) != 0u) b++;
  return b;
}
/* 11.1: `r` has consumed exactly one complete encoding -- its bits padded with zero bits to
 * an octet, one zero octet when it has none, and nothing after (per.py's _check_complete). */
static int P_complete(const P_pr *r) {
  size_t used = r->pos == 0u ? 8u : (r->pos + 7u) & ~(size_t)7u;
  if (used != r->len) return P_E_MALFORMED;
  if (r->pos & 7u) {
    if ((uint8_t)(r->base[r->nbytes - 1u] << (r->pos & 7u)) != 0u) return P_E_MALFORMED;
  } else if (r->pos == 0u && r->base[0] != 0u) {
    return P_E_MALFORMED;
  }
  return P_OK;
}
static int P_bit_at(const P_pr *r, size_t pos) { /* the bit at `pos`, which is inside the input */
  return (r->base[pos >> 3] >> (7u - (pos & 7u))) & 1u;
}
/* 11.9.3.6/11.9.3.7: an unconstrained length below 16K. From 16K units 11.9.3.8 fragments, which
 * is written and read out of line (P_put_frag, P_get_frag): P_E_LIMIT says so, with nothing written
 * and nothing read, and ends the codec of a field whose length never reaches it (a whole number's). */
static inline P_HOT int P_put_ulen(P_pw *w, size_t n) {
  if (n < 128u) return P_put(w, n, 8u);
  if (n < 16384u) return P_put(w, 0x8000u | n, 16u);
  return P_E_LIMIT;
}
static inline P_HOT int P_get_ulen(P_pr *r, size_t *n) {
  uint64_t first, second;
  int st = P_get(r, 8u, &first);
  if (st != P_OK) return st;
  if ((first & 0x80u) == 0u) { *n = (size_t)first; return P_OK; }
  if ((first & 0x40u) != 0u) { r->pos -= 8u; return P_E_LIMIT; } /* a fragment's header */
  st = P_get(r, 8u, &second);
  if (st != P_OK) return st;
  *n = (size_t)(((first & 0x3Fu) << 8) | second);
  if (*n < 128u) return P_E_MALFORMED;              /* the one-octet form was available */
  return P_OK;
}
/* An open type is encoded on its own writer in the output's free tail and copied in after its
 * length determinants. Each fragment header (11.9.3.8) moves the copy's writes an octet nearer
 * its reads, so the tail starts past the most headers the space left could need, and eight
 * octets more for the copy's eight-octet stores. */
static size_t P_open_gap(const P_pw *w) { return 24u + (size_t)(w->end - w->p) / 16384u; }
/* 11.9.3.8: a count of 16K units or more is fragmented -- blocks of 64K, 48K, 32K or 16K units,
 * each after the octet 0xC0|m, as many as the units left allow (11.9.3.8.1), then the rest after
 * an ordinary length, zero when none is left. The next header written, and `*chunk` units to
 * follow it; the last has fewer than 16K. */
static int P_put_frag(P_pw *w, size_t left, size_t *chunk) {
  if (left >= 16384u) {
    unsigned m = left >= 65536u ? 4u : (unsigned)(left / 16384u);
    *chunk = (size_t)m * 16384u;
    return P_put(w, 0xC0u | m, 8u);
  }
  *chunk = left;
  return P_put_ulen(w, left);
}
/* The headers back. A fragment of fewer than four blocks leaves fewer than 16K units, so only
 * the final length may follow it: another fragment is a second spelling of the count. */
static int P_get_frag(P_pr *r, size_t *chunk, int *last, int *small) {
  uint64_t first;
  int st = P_get_ulen(r, chunk);
  *last = 1;
  if (st != P_E_LIMIT) return st;
  st = P_get(r, 8u, &first);
  if (st != P_OK) return st;
  first &= 0x3Fu;
  if (first < 1u || first > 4u || *small) return P_E_MALFORMED;
  *chunk = (size_t)first * 16384u;
  *small = first < 4u;
  *last = 0;
  return P_OK;
}
/* `n` octets, or bits, from 16K of them: every fragment, each after its header. */
static P_APART int P_put_long(P_pw *w, const uint8_t *p, size_t n) {
  size_t c;
  do {
    int st = P_put_frag(w, n, &c);
    if (st == P_OK) st = P_put_octets(w, p, c);
    if (st != P_OK) return st;
    p += c;
    n -= c;
  } while (c >= 16384u);
  return P_OK;
}
/* As P_put_bitrun, `want` bits whose first `have` are at p, with 0 bits after them (16.3). */
static P_APART int P_put_bitpad(P_pw *w, const uint8_t *p, size_t have, size_t want) {
  int st = P_put_bitrun(w, p, have < want ? have : want);
  while (st == P_OK && have < want) {
    unsigned c = want - have < 32u ? (unsigned)(want - have) : 32u;
    st = P_put(w, 0u, c);
    have += c;
  }
  return st;
}
static P_APART int P_put_long_bits(P_pw *w, const uint8_t *p, size_t have, size_t n) {
  size_t c;
  do {
    size_t h;
    int st = P_put_frag(w, n, &c);
    if (st == P_OK && c != 0u) st = P_put_bitpad(w, p, have, c);
    if (st != P_OK) return st;
    h = have < c ? have : c; /* a whole number of octets, but for the last */
    if (h != 0u) p += h >> 3;
    have -= h;
    n -= c;
  } while (c >= 16384u);
  return P_OK;
}
/* The fragments back into one run of the arena: its pieces, of an octet's alignment and with
 * nothing allocated between them, lie end to end. `*n` counts octets, or bits. */
static P_APART int P_get_long(P_pr *r, P_arena *a, const uint8_t **p, size_t *n) {
  int last = 0, small = 0;
  size_t c;
  *p = NULL;
  *n = 0u;
  while (!last) {
    uint8_t *piece;
    int st = P_get_frag(r, &c, &last, &small);
    if (st != P_OK) return st;
    if (c > (r->len - r->pos) / 8u) return P_E_TRUNC;
    piece = (uint8_t *)P_alloc(a, c, 1u, 1u);
    if (piece == NULL) return P_E_LIMIT;
    if (*p == NULL) *p = piece;
    st = P_get_octets(r, piece, c);
    if (st != P_OK) return st;
    *n += c;
  }
  return P_OK;
}
/* A fixed SIZE of 64K octets or more (X.691 17.8): its fragments, straight into its `n` octets. */
static P_APART int P_get_long_into(P_pr *r, uint8_t *to, size_t n) {
  int last = 0, small = 0;
  size_t c;
  while (!last) {
    int st = P_get_frag(r, &c, &last, &small);
    if (st != P_OK) return st;
    if (c > n) return P_E_MALFORMED;
    st = P_get_octets(r, to, c);
    if (st != P_OK) return st;
    to += c;
    n -= c;
  }
  return n == 0u ? P_OK : P_E_MALFORMED;
}
static P_APART int P_get_long_bits(P_pr *r, P_arena *a, const uint8_t **p, size_t *n) {
  int last = 0, small = 0;
  size_t c;
  *p = NULL;
  *n = 0u;
  while (!last) {
    uint8_t *piece;
    int st = P_get_frag(r, &c, &last, &small);
    if (st != P_OK) return st;
    if (c > r->len - r->pos) return P_E_TRUNC;
    piece = (uint8_t *)P_alloc(a, (c >> 3) + ((c & 7u) != 0u), 1u, 1u);
    if (piece == NULL) return P_E_LIMIT;
    if (*p == NULL) *p = piece;
    st = P_get_bitrun(r, piece, c);
    if (st != P_OK) return st;
    *n += c;
  }
  return P_OK;
}
/* A list in fragments, written: a view of each fragment's elements in turn, which the loop over the
 * elements reads as it would the list, and what is left after it. A view of fewer than 16K is the
 * last (11.9.3.8.3), so the loop asks nothing more of a list that never fragments. */
static P_COLD int P_put_piece(P_pw *w, size_t *left, size_t *n) {
  int st = P_put_frag(w, *left, n);
  *left -= *n;
  return st;
}
/* A SEQUENCE OF's or SET OF's fragments back into one array, whose length only the last header
 * tells: each fragment's elements after the last's where the arena still ends with them, else in a
 * piece of their own, every piece joined before the last length's elements are read. So a list past
 * 16K elements that use the arena themselves is held in it twice, and the array the loop over the
 * elements fills always has 16K or more -- the one thing it asks. The state is in the arena, its
 * address in the word before the array. */
typedef struct { size_t size, align, bits, low, high; int ext; } P_list_of; /* a list type's constants */
typedef struct P_piece { struct P_piece *prev; const uint8_t *v; size_t n; } P_piece;
typedef struct { P_piece *held; size_t count; int last, small, outside; } P_list;
static uint8_t *P_list_array(P_arena *a, P_list *l, size_t n, const P_list_of *k) {
  size_t align = k->align > _Alignof(P_list *) ? k->align : _Alignof(P_list *);
  size_t head = align > sizeof l ? align : sizeof l; /* the word, and the array's alignment kept */
  uint8_t *at;
  if (n > (SIZE_MAX - head) / k->size) return NULL;
  at = (uint8_t *)P_alloc(a, head + n * k->size, 1u, align);
  if (at == NULL) return NULL;
  at += head;
  memcpy(at - sizeof l, &l, sizeof l);
  return at;
}
/* The next length, and room for its elements: `*items` and `*n` the array and its count now, `*i`
 * the element to go on from. P_DONE where the last length's have been read. */
#define P_DONE (-1)
static P_COLD int P_list_more(P_pr *r, P_arena *a, const P_list_of *k, uint8_t **items, size_t *n,
                               size_t *i) {
  uint8_t *v = *items, *to;
  size_t c, had = *n;
  P_list *l;
  P_piece *h;
  int st;
  memcpy(&l, v - sizeof l, sizeof l);
  if (l->last) return P_DONE;
  st = P_get_frag(r, &c, &l->last, &l->small);
  if (st != P_OK) return st;
  if (!k->ext && c > k->high - l->count) return P_E_MALFORMED;
  if (l->last) { /* the count is known: a value of the SIZE, by the form 20.4 gives it */
    const size_t all = l->count + c;
    const int inside = all >= k->low && all <= k->high;
    if (k->ext ? inside == l->outside : !inside) return P_E_MALFORMED;
  }
  /* a count the input cannot hold reserves nothing: an element takes `bits` at least */
  if (k->bits != 0u && c > (r->len - r->pos) / k->bits) return P_E_TRUNC;
  if (k->bits == 0u) { /* @empty */
    if (c > *r->empty) return P_E_LIMIT; /* @empty */
    *r->empty -= c; /* @empty */
  } /* @empty */
  l->count += c;
  if ((!l->last || l->held == NULL) && v + had * k->size == a->base + a->used &&
      c <= (a->cap - a->used) / k->size) {
    a->used += c * k->size; /* nothing was allocated since: in place */
    *n = had + c; *i = had;
    return P_OK;
  }
  h = (P_piece *)P_alloc(a, 1u, sizeof *h, _Alignof(P_piece));
  if (h == NULL) return P_E_LIMIT;
  h->prev = l->held; h->v = v; h->n = had;
  l->held = h;
  if (!l->last) {
    v = P_list_array(a, l, c, k);
    if (v == NULL) return P_E_LIMIT;
    *items = v; *n = c; *i = 0u;
    return P_OK;
  }
  v = P_list_array(a, l, l->count, k);
  if (v == NULL) return P_E_LIMIT;
  to = v + (l->count - c) * k->size;
  for (h = l->held; h != NULL; h = h->prev) {
    to -= h->n * k->size;
    memcpy(to, h->v, h->n * k->size);
  }
  *items = v; *n = l->count; *i = l->count - c;
  return P_OK;
}
/* The first of a list's fragments, `outside` an extensible SIZE's bit before it. */
static P_COLD int P_list_first(P_pr *r, P_arena *a, const P_list_of *k, int outside, uint8_t **items,
                                size_t *n) {
  size_t i = 0u;
  P_list *l = (P_list *)P_alloc(a, 1u, sizeof *l, _Alignof(P_list));
  if (l == NULL) return P_E_LIMIT;
  l->held = NULL; l->count = 0u; l->last = 0; l->small = 0; l->outside = outside;
  *n = 0u;
  *items = P_list_array(a, l, 0u, k);
  return *items == NULL ? P_E_LIMIT : P_list_more(r, a, k, items, n, &i);
}
/* A list of NULLs from 16K of them: its fragments are lengths alone, and it is the sum. */
static P_COLD int P_list_nulls(P_pr *r, const P_list_of *k, int outside, size_t *n) {
  size_t c, all = 0u;
  int last = 0, small = 0, inside;
  while (!last) {
    int st = P_get_frag(r, &c, &last, &small);
    if (st != P_OK) return st;
    if (c > *r->empty) return P_E_LIMIT;
    *r->empty -= c;
    all += c;
  }
  inside = all >= k->low && all <= k->high; /* by the form 20.4 gives it */
  if (k->ext ? inside == outside : !inside) return P_E_MALFORMED;
  *n = all;
  return P_OK;
}
/* An open type a newer version added: its fragments skipped, octet by octet count. */
static int P_skip_frag(P_pr *r) {
  size_t chunk;
  int last = 0, small = 0, st;
  while (!last) {
    st = P_get_frag(r, &chunk, &last, &small);
    if (st != P_OK) return st;
    if (chunk > (r->len - r->pos) / 8u) return P_E_TRUNC;
    r->pos += 8u * chunk;
  }
  return P_OK;
}
/* 11.7/11.8: semi-constrained and unconstrained whole numbers, as a length then octets. */
static inline P_HOT int P_put_uvar(P_pw *w, uint64_t v) {
  unsigned k = P_uoctets(v);
  int st = P_put_ulen(w, k);
  if (st != P_OK) return st;
  return P_put64(w, v, 8u * k);
}
static inline P_HOT int P_get_uvar(P_pr *r, uint64_t *v) {
  size_t k;
  int st = P_get_ulen(r, &k);
  if (st != P_OK) return st;
  if (k == 0u) return P_E_MALFORMED;
  if (k > 8u) return P_E_LIMIT;
  st = P_get64(r, (unsigned)(8u * k), v);
  if (st != P_OK) return st;
  if (k > 1u && (*v >> (8u * (k - 1u))) == 0u) return P_E_MALFORMED;  /* fewest octets */
  return P_OK;
}
static inline P_HOT int P_put_svar(P_pw *w, int64_t v) {
  unsigned k = P_soctets(v);
  uint64_t u = (uint64_t)v;
  int st = P_put_ulen(w, k);
  if (st != P_OK) return st;
  if (k < 8u) u &= ((uint64_t)1 << (8u * k)) - 1u;
  return P_put64(w, u, 8u * k);
}
static inline P_HOT int P_get_svar(P_pr *r, int64_t *v) {
  size_t k;
  uint64_t u;
  int st = P_get_ulen(r, &k);
  if (st != P_OK) return st;
  if (k == 0u) return P_E_MALFORMED;
  if (k > 8u) return P_E_LIMIT;
  st = P_get64(r, (unsigned)(8u * k), &u);
  if (st != P_OK) return st;
  if (k < 8u && ((u >> (8u * k - 1u)) & 1u)) u |= ~(uint64_t)0 << (8u * k);
  if (P_soctets((int64_t)u) != k) return P_E_MALFORMED;               /* fewest octets */
  *v = (int64_t)u;
  return P_OK;
}
/* APER (X.691 11.1.4): an octet-aligned field starts on an octet boundary, the bits before it
 * zero -- written so, and on reading a set pad bit refused, as the oracle's BitReader does. */
static inline P_HOT int P_align(P_pw *w) {
  if (w->mark == SIZE_MAX) w->mark = 8u * (size_t)(w->p - w->start) + w->n; /* @mark */
  return P_put(w, 0u, (8u - (w->n & 7u)) & 7u);
}
static inline P_HOT int P_ralign(P_pr *r) {
  unsigned pad = (unsigned)((8u - (r->pos & 7u)) & 7u);
  uint64_t v;
  int st;
  if (r->mark == SIZE_MAX) r->mark = r->pos; /* @mark */
  if (pad == 0u) return P_OK;
  st = P_get(r, pad, &v);
  if (st != P_OK) return st;
  return v != 0u ? P_E_MALFORMED : P_OK;
}
/* The octet-aligned twins APER's bodies call (`_aligned_calls`). A length's is forced in line as its
 * unaligned one is: out of line it took the cursor's address, and every field after it went through
 * memory. */
static inline P_HOT int P_put_ulen_a(P_pw *w, size_t n) { int st = P_align(w); return st != P_OK ? st : P_put_ulen(w, n); }
static inline P_HOT int P_get_ulen_a(P_pr *r, size_t *n) { int st = P_ralign(r); return st != P_OK ? st : P_get_ulen(r, n); }
static int P_put_uvar_a(P_pw *w, uint64_t v) { int st = P_align(w); return st != P_OK ? st : P_put_uvar(w, v); }
static int P_get_uvar_a(P_pr *r, uint64_t *v) { int st = P_ralign(r); return st != P_OK ? st : P_get_uvar(r, v); }
static int P_put_svar_a(P_pw *w, int64_t v) { int st = P_align(w); return st != P_OK ? st : P_put_svar(w, v); }
static int P_get_svar_a(P_pr *r, int64_t *v) { int st = P_ralign(r); return st != P_OK ? st : P_get_svar(r, v); }
static int P_put_frag_a(P_pw *w, size_t left, size_t *chunk) {
  int st = P_align(w);
  return st != P_OK ? st : P_put_frag(w, left, chunk);
}
static int P_get_frag_a(P_pr *r, size_t *chunk, int *last, int *small) {
  int st = P_ralign(r);
  return st != P_OK ? st : P_get_frag(r, chunk, last, small);
}
static P_COLD int P_put_piece_a(P_pw *w, size_t *left, size_t *n) {
  int st = P_align(w);
  return st != P_OK ? st : P_put_piece(w, left, n);
}
static P_COLD int P_list_more_a(P_pr *r, P_arena *a, const P_list_of *k, uint8_t **items, size_t *n,
                                 size_t *i) {
  P_list *l;
  int st;
  memcpy(&l, *items - sizeof l, sizeof l);
  if (l->last) return P_DONE; /* what follows the list stands behind its last bit */
  st = P_ralign(r);
  return st != P_OK ? st : P_list_more(r, a, k, items, n, i);
}
static int P_skip_frag_a(P_pr *r) {
  size_t chunk;
  int last = 0, small = 0, st;
  while (!last) {
    st = P_get_frag_a(r, &chunk, &last, &small);
    if (st != P_OK) return st;
    if (chunk > (r->len - r->pos) / 8u) return P_E_TRUNC;
    r->pos += 8u * chunk;
  }
  return P_OK;
}
/* A SET OF of two elements or more (`P_set`; X.691 22.1) begun. `more`: its length was put as the first
 * of several (11.9.3.8), for `stop` elements. */
static P_APART int P_per_set_begin(P_pw *w, P_set *s, size_t n, size_t stop, int more, int aligned) {
  int st = P_flush(w);
  if (st != P_OK) return st;
  s->acc = w->acc;
  s->lead = w->n;
  s->at = w->n;
  s->stop = s->stop0 = stop;
  s->more = s->more0 = more;
  s->aligned = aligned;
  s->mark = s->mark0 = w->mark; /* @mark */
  w->mark = SIZE_MAX; /* @mark */
  return P_set_open(s, w->p, &w->end, n, w->sort);
}
/* Its next element is written. The octet the last bits are in is stored, for a comparison to read. */
static P_APART int P_per_set_put(P_pw *w, P_set *s) {
  size_t at = s->at, first = SIZE_MAX;
  int st = P_flush(w);
  if (st != P_OK) return st;
  if ((size_t)(w->p - w->start) >= SIZE_MAX / 8u) return P_E_LIMIT;
  if (w->n != 0u) {
    if (w->p == w->end) return P_E_SPACE;
    *w->p = (uint8_t)(w->acc >> 56);
  }
  s->at = 8u * (size_t)(w->p - s->base) + w->n;
  if (w->mark != SIZE_MAX) first = w->mark - 8u * (size_t)(s->base - w->start); /* @mark */
  if (s->mark == SIZE_MAX) s->mark = w->mark; /* @mark */
  w->mark = SIZE_MAX; /* @mark */
  return P_set_add(s, at, first);
}
/* The length after `i` elements, of those that follow. */
static P_COLD int P_per_set_frag(P_pw *w, P_set *s, size_t i) {
  size_t n = 0u;
  int st = s->aligned ? P_align(w) : P_OK;
  if (st == P_OK) st = P_put_frag(w, s->n - i, &n);
  s->stop = i + n;
  s->more = n >= 16384u;
  return st;
}
static P_COLD int P_per_set_next(P_pw *w, P_set *s) { /* the same between two elements, or after them all */
  int st;
  w->mark = 0u; /* its padding is no element's, and the set's first length had one before: @mark */
  st = P_per_set_frag(w, s, s->i);
  w->mark = SIZE_MAX; /* @mark */
  s->at = 8u * (size_t)(w->p - s->base) + w->n;
  return st;
}
static int P_put_from(P_pw *w, const uint8_t *src, size_t at, size_t end) { /* those bits of `src` */
  const unsigned s = (unsigned)(at & 7u);
  if (s != 0u && at < end) { /* up to its next octet */
    unsigned k = 8u - s;
    int st;
    if (end - at < k) k = (unsigned)(end - at);
    st = P_put(w, ((uint64_t)src[at >> 3] >> (8u - s - k)) & ((1u << k) - 1u), k);
    if (st != P_OK) return st;
    at += k;
  }
  return P_put_bitrun(w, src + (at >> 3), end - at);
}
/* It ends: its elements put in their order, each padded where it now stands, and the lengths between them. */
static P_APART int P_per_set_end(P_pw *w, P_set *s) {
  if (!s->ordered) {
    const size_t n = (s->last.end + 7u) >> 3; /* up to the last of them: all in the output */
    const uint8_t *copy;
    P_elem e;
    uint32_t next;
    size_t i;
    int st = P_OK;
    if ((size_t)(w->end - s->base) - n < n) return P_E_SPACE;
    next = P_set_sort(s);
    memcpy(w->end -= n, s->base, n);
    copy = w->end; /* which the writer now ends before */
    w->p = s->base;
    w->acc = s->acc;
    w->n = s->lead;
    s->stop = s->stop0;
    s->more = s->more0;
    w->mark = s->mark0; /* @mark */
    for (i = 0; i < s->n; i++) {
      if (s->more && i == s->stop) st = P_per_set_frag(w, s, i);
      next = P_set_get(s->table, next, &e);
      if (st == P_OK) st = P_put_from(w, copy, e.at, e.first == SIZE_MAX ? e.end : e.first);
      if (st == P_OK && e.first != SIZE_MAX) {
        st = P_align(w);
        if (st == P_OK) st = P_put_from(w, copy, (e.first + 7u) & ~(size_t)7u, e.end);
      }
      if (st != P_OK) return st;
    }
    if (s->more) st = P_per_set_frag(w, s, s->n);
    if (st != P_OK) return st;
    s->mark = w->mark; /* @mark */
  }
  w->mark = s->mark; /* @mark */
  w->end = s->end;
  return P_OK;
}
"""

_INTX_IO = r"""
/* --- the byte rule's IntX: n leading one bits, a zero, then 7 + 7n value bits --------------- */
static inline P_HOT int P_put_intx(P_bw *w, uint64_t v) {
  unsigned n = 0;
  if (v > P_INTX_MAX) return P_E_VALUE;
  while (n < 7u && v >= ((uint64_t)1 << (7u + 7u * n))) n++;
  P_NEED(w, n + 1u);
  P_store_be(w->p, v, n + 1u);
  if (n) w->p[0] |= (uint8_t)(0xFFu << (8u - n));
  w->p += n + 1u;
  return P_OK;
}
static inline P_HOT int P_get_intx(P_br *r, uint64_t *v) {
  unsigned n = 0;
  uint8_t first;
  P_HAVE(r, 1);
  first = r->p[0];
  while (n < 8u && (first & (0x80u >> n))) n++;
  if (n > 7u) return P_E_MALFORMED;
  P_HAVE(r, 1u + n);
  *v = P_load_be(r->p, 1u + n) & ((((uint64_t)1) << (7u + 7u * n)) - 1u);
  if (n && *v < ((uint64_t)1 << (7u + 7u * (n - 1u)))) return P_E_MALFORMED; /* shortest only */
  r->p += 1u + n;
  return P_OK;
}
static inline P_HOT unsigned P_intx_len(uint64_t v) {
  unsigned n = 0;
  while (n < 7u && v >= ((uint64_t)1 << (7u + 7u * n))) n++;
  return n + 1u;
}
"""


#: The end of a public PER decoder of `len` octets at `in`, once the reader `r` has the value. No
#: octets are the start of every encoding, which has one at least: the input is cut short.
_PER_END = r"""  /* 11.1: the encoding is the value's bits padded with ZERO bits to an
   * octet -- one octet when the value has no bits -- and nothing more. */
  used = r.pos == 0u ? 8u : (r.pos + 7u) & ~(size_t)7u;
  if (used != r.len) return used > r.len ? P_E_TRUNC : P_E_MALFORMED;
  if (r.pos & 7u) {
    uint8_t last = in[len - 1u];
    if ((uint8_t)(last << (r.pos & 7u)) != 0u) return P_E_MALFORMED;
  } else if (r.pos == 0u && in[0] != 0u) return P_E_MALFORMED;
"""

#: What a file with `CModel.later` has beside the rest of the library.
_LATER_IO = r"""
/* X.680 6: what a later version added is sent on in the transfer syntax that it was `read` in; and what a canonical
 * rule sent, in the basic one of its variant too, of which it is an encoding. The octets that BER sent show what DER
 * asks of them, and are held to it where DER sends them on. */
static int P_sends_on(uint64_t read, uint32_t syntax) {
  const int basic = syntax == P_SYNTAX_BASIC_UPER || syntax == P_SYNTAX_BASIC_APER;
  return read == syntax || (basic && read == syntax - 1u) || (syntax == P_SYNTAX_DER && read == P_SYNTAX_BER);
}
/* Whether two alternatives of a later version are one value: also where a canonical rule read the one and the basic
 * one of its variant the other. */
static int P_later_same(const P_later *x, const P_later *y) {
  return x->key == y->key && (x->syntax - 1u) / 2u == (y->syntax - 1u) / 2u && x->o.n == y->o.n &&
         (x->o.n == 0u || memcmp(x->o.p, y->o.p, x->o.n) == 0);
}
/* X.696 8.7.2: a tag that `P_oer_get_tag` gave, as `P_later.key` has it, ... */
static uint64_t P_oer_key(uint64_t tag) {
  return tag > 0xFFu ? (tag >> 38) << 62 | (tag & 0xFFFFFFFFu) : (tag >> 6) << 62 | (tag & 0x3Fu);
}
/* ... the one of them that is in front of the octets at `p`, which this file wrote, ... */
static uint64_t P_oer_key_at(const uint8_t *p) {
  uint64_t n = p[0] & 0x3Fu;
  if (n == 0x3Fu) {
    const uint8_t *at = p;
    n = 0u;
    do {
      n = (n << 7) | (*++at & 0x7Fu);
    } while ((*at & 0x80u) != 0u);
  }
  return (uint64_t)(p[0] >> 6) << 62 | n;
}
/* ... and one written, whose number has 32 bits, as those that the decoders here read. */
static int P_oer_put_tag(P_bw *w, uint64_t key) {
  const uint64_t n = key << 2 >> 2;
  const unsigned cls = (unsigned)(key >> 62) << 6;
  unsigned k = 1u;
  if (n > 0xFFFFFFFFu) return P_E_VALUE;
  if (n < 63u) {
    P_NEED(w, 1);
    *w->p++ = (uint8_t)(cls | (unsigned)n);
    return P_OK;
  }
  while (n >> (7u * k) != 0u) k++; /* 8.7.2.3: seven bits in each, the fewest octets */
  P_NEED(w, 1u + k);
  *w->p++ = (uint8_t)(cls | 0x3Fu);
  while (k-- > 0u) *w->p++ = (uint8_t)((k != 0u ? 0x80u : 0u) | ((unsigned)(n >> (7u * k)) & 0x7Fu));
  return P_OK;
}
/* 14.3: which of the 65536 numbers that stand in C for the items of a later version, counted from the first of them,
 * is that of the `index` that `syntax` sent ... */
static int P_item_number(uint64_t index, uint32_t syntax, uint64_t *far) {
  if (index >= 16384u) return P_E_LIMIT;
  *far = (uint64_t)(syntax - 1u) << 14 | index;
  return P_OK;
}
/* ... and back: the index, or UINT64_MAX for any other number, for the index of one of the `ours` that this version
 * has, and for one that `syntax` does not send on. */
static uint64_t P_item_index(uint64_t far, uint32_t syntax, unsigned ours) {
  const uint64_t index = far & 16383u;
  return index >= ours && P_sends_on((far >> 14) + 1u, syntax) ? index : UINT64_MAX;
}
/* Whether two items, counted from there, are one: also where a canonical rule read the one and the basic one of its
 * variant the other. */
static int P_item_same(uint64_t a, uint64_t b) {
  return a == b || (a < 65536u && (a ^ b) == 16384u);
}
"""


# --- per-rule code emission ------------------------------------------------------------------


class _Emitter:
    """Writes one rule's encoder and decoder for every struct in a model."""

    def __init__(self, model: CModel, rule):
        self.m = model
        self.rule = rule
        self.rname = _rule_name(rule)
        self.P = model.prefix
        self.byte = rule == COER or isinstance(rule, ByteRule)
        self.per = rule in (UPER, APER)  # PER's fields, either variant
        self.aligned = rule == APER
        # The cursor types in their library spelling, so the helper selection sees the code
        # name them (a codec of fixed octets alone calls no helper that would) and `generate`
        # gives them the file's prefix with the rest.
        self.W = "P_bw" if self.byte else "P_pw"
        self.R = "P_br" if self.byte else "P_pr"
        self._tmp = 0
        #: (prototype, body) of each addition slot's and extension alternative's function.
        self._xhelpers: list[tuple[str, str]] = []
        #: An extensible SIZE's two forms under PER (X.691 16.6, 17.3, 30.4), by C type while
        #: one is written: "root" holds the count to the root's bounds, "ext" to none.
        self._size_mode: dict[int, str] = {}
        #: Whether this file's bit cursors keep where a first padding begins (`marks`; `generate`).
        self.keeps_marks = False
        #: Whether this rule's decoder reads BASIC-PER too, as its reader's `basic` says (`generate`); and with
        #: `CModel.later` its encoder writes it, as its writer's says.
        self.basic = False
        #: Whether this file's readers count what takes no bits (`empties`; `generate`).
        self.counts_empty = False
        #: The views `_settle` made, each with the count of the caller's own bits when its size may
        #: pass them (None when it never does).
        self._settled: dict[str, str | None] = {}
        #: The functions of the time types that this file has: what each does, and of which kind.
        self._timed: set[tuple[str, str]] = set()

    def fn(self, verb: str, c: CType, part: str = "") -> str:
        """The name of the function that has `c` in this rule, or of a `part` of what that does: behind two `_`,
        which no name of a type or a component has in it (X.680 12.2, 12.3)."""
        return f"{self.P}{self.rname}_{verb}_{c.cname}" + (part and f"__{part}")

    def t(self) -> str:
        self._tmp += 1
        return f"t{self._tmp}"

    def _second(self, test: str) -> str:
        """`test`, the C condition that a value is spelled in a second way, as the condition to refuse it. A
        reader of BASIC-PER refuses none of these, which `per.py` lists; it is asked for last, so that what
        reads the canonical spelling never asks, and of the caller's cursor, so that the local one does not
        carry it."""
        return f"({test}) && !rin->basic" if self.basic else test

    def _syntax(self, cursor: str) -> str:
        """C for the transfer syntax that the caller's `cursor`, `rin` or `win`, reads or writes (`_SYNTAXES`)."""
        own = {UPER: "UPER", APER: "APER", COER: "COER"}[self.rule]
        return (
            f"({cursor}->basic ? P_SYNTAX_BASIC_{own} : P_SYNTAX_{own})"
            if self.basic
            else f"P_SYNTAX_{own}"
        )

    def _later_item(self, k: CType, lv: str, status: str) -> str:
        """COER and DER send an item's number, whatever version has it, and those that stand in C for what PER sent
        (`_later_items`) are not to be taken for one."""
        if not (self.m.later and k.extensible):
            return ""
        return f"  if ({lv} >= {_later_items(k)[0]}) return {status};\n"

    # -- prototypes and bodies -----------------------------------------------------------------

    def _alpha_sym(self, table) -> str:
        """The static table of an effective alphabet's code points, written once per file and rule."""
        tables = self.__dict__.setdefault("_alphas", {})
        if table not in tables:
            tables[table] = f"{self.P}{self.rname}_alpha{len(tables)}"
        return tables[table]

    def _alpha_tables(self) -> list[str]:
        """The constants the bodies named, for a file to define before them."""
        kinds = list(self.__dict__.get("_list_kinds", {}).values())
        kinds += [
            f"static const int64_t {sym}[{len(numbers)}] = {{{', '.join(map(_c_int, numbers))}}};"
            for numbers, sym in self.__dict__.get("_enums", {}).items()
        ]
        kinds += [_number_of(sym, seen) for seen, sym in self.__dict__.get("_numbers", {}).items()]
        return kinds + [
            f"static const uint32_t {sym}[{len(t)}] = {{{', '.join(f'{c}u' for c in t)}}};"
            for t, sym in self.__dict__.get("_alphas", {}).items()
        ]

    @property
    def sorts(self) -> bool:
        """Whether this rule's encoders put a SET OF in its order through the library's table (`P_set`)."""
        return self.rule in (COER, UPER, APER) and any(c.sorted for c in self.m.structs())

    @property
    def empties(self) -> bool:
        """Whether the elements of some list, or under UPER the characters of some string, take no bits in this
        rule (or no octets: COER). Nothing in a message bounds how many of those it claims, so a decoder
        counts them over the whole of it, with its open types, and refuses more than
        `schema.MAX_EMPTY_ELEMENTS` as the oracle does."""
        return self.rule in (COER, UPER, APER) and any(
            self._min_bits(c.element) == 0
            if c.kind == "seqof"
            else self.per and c.kind == "str" and _str_shape(c, self.aligned)[2] == 0
            for c in self.m.held()
        )

    @staticmethod
    def _claim(n: str, reader: str = "rin") -> str:
        """`n` elements or characters that take no bits, counted against what the message may still have."""
        return f"  if ({n} > *{reader}->empty) return P_E_LIMIT;\n  *{reader}->empty -= {n};\n"

    @property
    def _allowed(self) -> str:
        """The local of a public decoder that counts them down (`_begins`)."""
        return "  size_t empty = P_MAX_EMPTY;\n" if self.counts_empty else ""

    @property
    def marks(self) -> bool:
        """Whether this rule's cursors keep where the first padding to an octet begins: aligned PER's,
        in a file with a SET OF, which is ordered by its elements' own encodings (`P_elem`)."""
        return self.aligned and self.sorts

    def prototypes(self) -> list[str]:
        out = []
        for c in self.m.structs():
            if c.kind == "octfix":
                continue
            out.append(
                f"static int {self.fn('enc', c)}({self.W} *w, const {self.P}{c.cname} *v, "
                f"unsigned depth);"
            )
            out.append(
                f"static int {self.fn('dec', c)}({self.R} *r, {self.P}{c.cname} *v, "
                f"{self.P}arena *a, unsigned depth);"
            )
        out += [sig for sig, _ in self._xhelpers]  # bodies() runs first and fills them in
        return out

    def bodies(self) -> list[str]:
        out = []
        for c in self.m.structs():
            if c.kind == "octfix":
                continue
            out.append(self._enc_fn(c))
            out.append(self._dec_fn(c))
        out += [body for _, body in self._xhelpers]
        return [_aligned_calls(b) for b in out] if self.aligned else out

    def entry_points(self) -> list[str]:
        out = []
        for _name, c in self.m.codec_roots():
            enc, dec = self.fn("enc", c), self.fn("dec", c)
            pub_e = f"{self.P}{self.rname}_encode_{c.cname}"
            pub_d = f"{self.P}{self.rname}_decode_{c.cname}"
            T = f"{self.P}{c.cname}"
            if self.byte:
                out.append(
                    f"int {pub_e}(const {T} *v, uint8_t *out, size_t cap, size_t *len) {{\n"
                    f"  {self.W} w;\n  int st;\n"
                    + self._whole(c, f"  w.p = out; w.end = out + cap;\n  st = {enc}(&w, v, 0u);\n")
                    + "  if (st != P_OK) return st;\n"
                    "  *len = (size_t)(w.p - out);\n  return P_OK;\n}\n"
                )
                out.append(
                    f"int {pub_d}(const uint8_t *in, size_t len, {T} *v, {self.P}arena *a) {{\n"
                    f"  {self.R} r;\n  int st;\n{self._allowed}"
                    f"  r.p = in; r.end = in + len;{self._begins('r', whole='0')}\n"
                    f"  st = {dec}(&r, v, a, 0u);\n  if (st != P_OK) return st;\n"
                    f"  return r.p == r.end ? P_OK : P_E_MALFORMED; /* nothing may follow */\n}}\n"
                )
            else:
                writes = f"const {T} *v, uint8_t *out, size_t cap, size_t *len"
                own, given = f"int {pub_e}({writes})", ""
                if self.sends_basic:  # one writer, told which of the two rule sets it writes
                    root = f"{self.P}{self.rname}_write_{c.cname}"
                    own = f"static int {root}({writes}, int basic)"
                    given = "".join(
                        f"int {name}({writes}) {{\n  return {root}(v, out, cap, len, {i});\n}}\n"
                        for i, name in enumerate((pub_e, self.basic_entry(c, "encode")))
                    )
                out.append(
                    f"{own} {{\n"
                    f"  {self.W} w;\n  int st;\n"
                    + self._whole(c, self._written(c))
                    + "  if (st == P_OK) st = P_pw_finish(&w);\n  if (st != P_OK) return st;\n"
                    "  *len = (size_t)(w.p - out);\n  return P_OK;\n}\n" + given
                )
                takes, given = f"const uint8_t *in, size_t len, {T} *v, {self.P}arena *a", ""
                own, basic = f"int {pub_d}({takes})", "0"
                if self.basic:  # one reader, told which of the two rule sets it reads
                    root = f"{self.P}{self.rname}_root_{c.cname}"
                    own, basic = f"static int {root}({takes}, int basic)", "basic"
                    given = "".join(
                        f"int {name}({takes}) {{\n  return {root}(in, len, v, a, {i});\n}}\n"
                        for i, name in enumerate((pub_d, self.basic_entry(c)))
                    )
                out.append(
                    f"{own} {{\n"
                    f"  {self.R} r;\n  int st;\n  size_t used;\n{self._allowed}"
                    f"  if (len > SIZE_MAX / 8u) return P_E_LIMIT;\n"
                    f"  r.base = in; r.pos = 0; r.len = 8u * len; r.nbytes = len;"
                    f"{self._begins('r', whole=basic)}\n"
                    f"  st = {dec}(&r, v, a, 0u);\n  if (st != P_OK) return st;\n"
                    f"{_PER_END}  return P_OK;\n}}\n" + given
                )
                out += self._bit_codecs(c)
        return out

    @property
    def sends_basic(self) -> bool:
        """Whether there is an encoder of BASIC-PER too. It writes what the other one does, and sends on what a decoder
        of BASIC-PER read of a later version, which the other refuses (`P_sends_on`)."""
        return self.basic and self.m.later

    def basic_entry(self, c: CType, verb: str = "decode") -> str:
        """The name of the entry point that reads, or with `encode` writes, BASIC-PER."""
        return f"{self.P}{self.rname}_{verb}_basic_{c.cname}"

    def bit_entries(self, c: CType) -> dict[str, str]:
        """The entry points for what a BIT STRING contains, where one contains the root `c`, and their
        prototypes: the encoders, then the decoders, of each the one of BASIC-PER after the other."""
        if self.rule != UPER or id(c) not in self.m.in_bit_strings:
            return {}
        T, stem = f"{self.P}{c.cname}", f"{self.P}{self.rname}"
        out = {}
        for how in ("encode", "encode_basic") if self.sends_basic else ("encode",):
            name = f"{stem}_{how}_bits_{c.cname}"
            out[name] = f"int {name}(const {T} *v, uint8_t *out, size_t cap, size_t *bits)"
        for how in ("decode", "decode_basic") if self.basic else ("decode",):
            name = f"{stem}_{how}_bits_{c.cname}"
            out[name] = f"int {name}(const uint8_t *in, size_t bits, {T} *v, {self.P}arena *a)"
        return out

    def _bit_codecs(self, c: CType) -> list[str]:
        """The functions of `bit_entries`. A decoder reads whole octets, and what it has read has to end with
        the last of `bits`: the bits after that one are none of the encoding, whatever they are."""
        named = self.bit_entries(c)
        if not named:
            return []
        encoders = list(named.values())[: 1 + self.sends_basic]
        decoders = list(named.values())[len(encoders) :]
        own = decoders[0].replace("_decode_bits_", "_root_bits_").replace("int ", "static int ", 1)
        own, whole = (own[:-1] + ", int basic)", "basic") if self.basic else (decoders[0], "0")
        writes = encoders[0]
        if self.sends_basic:
            writes = writes.replace("_encode_bits_", "_write_bits_")
            writes = "static " + writes[:-1] + ", int basic)"
        out = [
            f"{writes} {{\n  {self.W} w;\n  int st;\n  size_t n = 0u;\n"
            "  if (cap > SIZE_MAX / 8u) cap = SIZE_MAX / 8u; /* `bits` holds the number of them */\n"
            + self._whole(c, self._written(c))
            + "  if (st == P_OK) {\n    n = 8u * (size_t)(w.p - out) + w.n;\n"
            "    st = P_pw_finish(&w);\n  }\n  if (st != P_OK) return st;\n"
            "  *bits = n != 0u ? n : 1u; /* 11.1.3.2: no padding, and one 0 bit for a value of none */\n"
            "  return P_OK;\n}\n",
            f"{own} {{\n  {self.R} r;\n  int st;\n  size_t used;\n{self._allowed}"
            f"  if (bits > SIZE_MAX - 7u) return P_E_LIMIT;\n"
            f"  r.base = in; r.pos = 0; r.nbytes = (bits + 7u) / 8u; r.len = 8u * r.nbytes;"
            f"{self._begins('r', whole=whole)}\n"
            f"  st = {self.fn('dec', c)}(&r, v, a, 0u);\n  if (st != P_OK) return st;\n"
            "  used = r.pos == 0u ? 1u : r.pos; /* 11.1.3.2, as above */\n"
            "  if (used != bits) return used > bits ? P_E_TRUNC : P_E_MALFORMED;\n"
            "  return r.pos == 0u && in[0] >= 0x80u ? P_E_MALFORMED : P_OK;\n}\n",
        ]
        if self.sends_basic:
            root = writes[len("static int ") : writes.index("(")]
            out += (
                f"{gives} {{\n  return {root}(v, out, cap, bits, {i});\n}}\n"
                for i, gives in enumerate(encoders)
            )
        if self.basic:
            root = own[len("static int ") : own.index("(")]
            out += (
                f"{takes} {{\n  return {root}(in, bits, v, a, {i});\n}}\n"
                for i, takes in enumerate(decoders)
            )
        return out

    def _written(self, c: CType) -> str:
        """A PER writer over all of `out`, and `c` written with it."""
        return (
            "  w.p = out; w.end = out + cap; w.start = out; w.acc = 0; w.n = 0;"
            f"{self._begins('w', False, whole='basic')}\n  st = {self.fn('enc', c)}(&w, v, 0u);\n"
        )

    def _whole(self, c: CType, written: str) -> str:
        """`written`, which writes a message of `c` from its first octet on; and where the message can hold
        a SET OF, writes it once more if one is not given in its order (`P_set`): this time each is put
        in it, so that the second answer is not P_UNSORTED."""
        if not self.sorts:
            return written
        held: dict = {}
        _struct_closure(c, held)
        if not any(k.sorted for k in held.values()):
            return "  w.sort = 0;\n" + written
        return (
            f"  for (w.sort = 0; w.sort < 2; w.sort++) {{\n{_indent(written)}"
            "    if (st != P_UNSORTED) break;\n  }\n"
        )

    def sink_entry(self, name: str, sink: str) -> tuple[str, str, str]:
        """IF-5c's typed sink for root `name`, a SEQUENCE OF INTEGER: its elements decoded
        straight into the caller's array of C type `sink`, with no arena and no intermediate
        array of the element's own C type. Returns (entry name, prototype, definitions).

        The contract, explicit: `dst` holds `cap` elements and does not overlap `in`; past `cap`
        the decode answers P_E_LIMIT; on any status but P_OK, `dst[0..cap)` may have been
        written and `*count` is not; on P_OK `*count` elements of `dst` hold the value. `sink`
        must hold every value the element's type admits -- the proof is the constraint's bounds
        (or the element's C type, unconstrained) -- or generation refuses it."""
        c = self.m.root_type(name)
        _check_sink(c, name, sink)
        R, P = self.R, self.P
        inner = self.fn("dec_into", c)
        public = f"{P}{self.rname}_decode_{c.cname}_into"
        if any(other.cname == f"{c.cname}_into" for _name, other in self.m.codec_roots()):
            public += "_"  # the decoder of a root `T-into`
        proto = (
            f"int {public}(const uint8_t *in, size_t len, {sink} *dst, size_t cap, "
            f"size_t *count);\n"
        )

        def elements(array: str, count: str) -> str:
            grouped = self._grouped_ints(c, array, count)
            return grouped or (
                f"  for (i = 0; i < {count}; i++) {{\n"
                + _indent(self._dec_member(c.element, f"{array}[i]"))
                + "  }\n"
            )

        def function(name: str, extra: str, body: str) -> str:
            text = (
                f"static {'P_APART ' if extra is not None else ''}int {name}({R} *rin, {sink} *dst, "
                f"size_t cap, size_t *count{extra or ''}) {{\n"
                f"  int st = P_OK;\n  {R} rs = *rin;\n  {R} *r = &rs;\n  size_t i;\n"
                + _unused("r", body)
                + body
                + "".join(f"  rin->{f} = rs.{f};\n" for f in self._mutable("dec"))
                + "  *count = n;\n  (void)i;\n  return st;\n}\n"
            )
            return _aligned_calls(text) if self.aligned else text

        long, rest, body = None, self.fn("dec_into", c, "long"), ""
        if self._free_count(c):  # PER's fragments, one after another into the caller's array
            ext = self._count_bounds(c)[2]
            back = "".join(f"rin->{f} = rs.{f}; " for f in self._mutable("dec"))
            long = {
                x: f"{back}\nreturn {rest}(rin, dst, cap, count{f', {x}' if x else ''});\n"
                for x in ("", "0", "1")
            }
            body = function(
                rest,
                ", int outside" if ext else "",
                f"  {sink} *items;\n"
                + self._pieces(
                    c,
                    "n",
                    "chunk",
                    "  if (chunk > cap - n) return P_E_LIMIT; /* the caller's array is too small */\n"
                    "  if (dst == NULL) return P_E_LIMIT;\n  items = dst + n;\n"
                    + elements("items", "chunk"),
                ),
            )
        body += function(
            inner,
            None,
            "  size_t n = 0;\n"
            + self._seqof_count(c, "n", long)
            + "  if (n > cap) return P_E_LIMIT; /* the caller's array is too small */\n"
            + "  if (n != 0u && dst == NULL) return P_E_LIMIT;\n"
            + elements("dst", "n"),
        )
        wrapper = self._decode_wrapper(
            f"int {public}(const uint8_t *in, size_t len, {sink} *dst, size_t cap, size_t *count)",
            f"{inner}(&r, dst, cap, &n)",
            "  size_t n = 0;\n",
            "  *count = n;\n",
        )
        return public, proto, body + wrapper

    def _decode_wrapper(self, signature: str, call: str, locals_: str, done: str) -> str:
        """A public decoder: the rule's reader over `in`, `call` on it, then what may follow
        the value -- under COER nothing (X.696 8.1), under PER only its zero padding to an octet
        (X.691 11.1) -- and `done` once all of it holds."""
        if self.byte:
            return (
                f"{signature} {{\n  {self.R} r;\n  int st;\n{self._allowed}{locals_}"
                f"  r.p = in; r.end = in + len;{self._begins('r', whole='0')}\n"
                f"  st = {call};\n  if (st != P_OK) return st;\n"
                f"  if (r.p != r.end) return P_E_MALFORMED; /* nothing may follow */\n"
                f"{done}  return P_OK;\n}}\n"
            )
        return (
            f"{signature} {{\n  {self.R} r;\n  int st;\n  size_t used;\n{self._allowed}{locals_}"
            f"  if (len > SIZE_MAX / 8u) return P_E_LIMIT;\n"
            f"  r.base = in; r.pos = 0; r.len = 8u * len; r.nbytes = len;"
            f"{self._begins('r', whole='0')}\n"
            f"  st = {call};\n  if (st != P_OK) return st;\n{_PER_END}"
            f"{done}  return P_OK;\n}}\n"
        )

    # -- functions per constructed type ----------------------------------------------------------

    # The cursor lives in a LOCAL copy (`ws`/`rs`) for the whole function, and `w`/`r` point at
    # it. Only inlined helpers ever see that address, so scalar replacement keeps the cursor in
    # registers; a call to another generated function writes it back first and reloads it
    # after (`_sync_call`). Without this every field's cursor update was a store the decoder's
    # own `uint8_t` field stores might alias, so it was reloaded around each of them -- about
    # a third of a UPER decode's instructions, by callgrind.

    def _enc_fn(self, c: CType) -> str:
        body = getattr(self, f"_enc_{c.kind}")(c)
        return (
            f"static int {self.fn('enc', c)}({self.W} *win, const {self.P}{c.cname} *v, "
            f"unsigned depth) " + self._enc_body(body)
        )

    def _enc_body(self, body: str) -> str:
        """An encoder function's braces around `body`, its cursor a local written back at the end."""
        return (
            f"{{\n  int st = P_OK;\n  {self.W} ws = *win;\n  {self.W} *w = &ws;\n  (void)depth;\n"
            + _unused("w", body)
            + _unused("v", body)
            + body
            + "".join(f"  win->{f} = ws.{f};\n" for f in self._mutable("enc"))
            + "  return st;\n}\n"
        )

    def _dec_fn(self, c: CType) -> str:
        body = getattr(self, f"_dec_{c.kind}")(c)
        return (
            f"static int {self.fn('dec', c)}({self.R} *rin, {self.P}{c.cname} *v, "
            f"{self.P}arena *a, unsigned depth) " + self._dec_body(body)
        )

    def _dec_body(self, body: str) -> str:
        """A decoder function's braces around `body`, its cursor a local written back at the end."""
        return (
            f"{{\n  int st = P_OK;\n  {self.R} rs = *rin;\n  {self.R} *r = &rs;\n"
            f"  (void)a; (void)depth;\n"
            + _unused("r", body)
            + _unused("v", body)
            + body
            + "".join(f"  rin->{f} = rs.{f};\n" for f in self._mutable("dec"))
            + "  return st;\n}\n"
        )

    def _mutable(self, direction: str) -> tuple[str, ...]:
        """The cursor fields a call can change: a reader only moves, a bit writer also carries
        its pending bits. Everything else in the cursor is invariant for the whole decode."""
        mark = ("mark",) if self.keeps_marks else ()
        if direction == "dec":
            return ("p",) if self.byte else ("pos", *mark)
        return ("p",) if self.byte else ("p", "acc", "n", *mark)

    def _sync_call(self, call: str, direction: str) -> str:
        """`call` on the CALLER's cursor: its mutable fields written back before and reloaded
        after. Inside a byte rule's vector the reader is `sub`, a local already in memory, and
        is passed as is."""
        if direction == "dec" and getattr(self, "_in_sub", False):
            return f"  st = {call.format(cur='r')};\n  if (st != P_OK) return st;\n"
        outer, local = ("win", "ws") if direction == "enc" else ("rin", "rs")
        fields = self._mutable(direction)
        out = "".join(f"  {outer}->{f} = {local}.{f};\n" for f in fields)
        out += f"  st = {call.format(cur=outer)};\n"
        out += "".join(f"  {local}.{f} = {outer}->{f};\n" for f in fields)
        return out + "  if (st != P_OK) return st;\n"

    # SEQUENCE ---------------------------------------------------------------------------------

    def _present(self, m: CMember, base: str = "v->") -> str:
        """The C test that member `m` is in the encoding: OPTIONAL by its flag, DEFAULT when
        it differs from its default (X.696 31.9, X.691 19.5), any other always."""
        if m.default:
            return f"!({_default_eq(self, m, f'{base}{m.field}')})"
        if m.told_by:
            return f"{base}has_{m.field} && !{_default_sym(m, self.rule)}_at(v)"
        if m.optional:
            return f"{base}has_{m.field}"
        return "1"

    def _slots(self, c: CType) -> list[list[CMember]]:
        """The extension additions' slots, in bitmap order: a version bracket's members share
        one."""
        slots: list[list[CMember]] = [[] for _ in range(c.additions)]
        for m in c.members:
            if m.addition is not None:
                slots[m.addition].append(m)
        return slots

    def _passes_later(self, c: CType) -> bool:
        """Whether a decoder of `c` has to say that it passed over a later version's addition: `c` is
        a SEQUENCE and names a mandatory one, which that version has too (X.680 25.15)."""
        return c.extensible and not c.is_set and any(m.mandatory for m in c.members)

    def _additions_held(
        self, c: CType, status: str, flags=None, later: str | None = None, brackets: bool = True
    ) -> str:
        """`schema.additions_violation` over the struct `v`: a version bracket is there with its
        mandatory members (X.680 25.13) -- asked unless not `brackets`, where none can be without
        them -- and a SEQUENCE's addition with every mandatory one before it (25.15). `flags` are
        the slots' presence, where the caller has it, and `later` the C flag a decoder sets when it
        passes over a later version's addition."""
        slots = self._slots(c)
        out: list[str] = []
        there = [later] if later else []  # what is there after the slot, but for what `x_on` holds
        for at in range(len(slots) - 1, -1, -1):
            slot = slots[at]
            here = flags[at] if flags else " || ".join(f"({self._present(m)})" for m in slot)
            missing = " || ".join(f"!v->has_{m.field}" for m in slot if m.mandatory)
            own = bool(missing) and slot[0].in_group and brackets
            if c.is_set:
                if own:
                    out.append(f"  if (({here}) && ({missing})) return {status};\n")
                continue
            if own:
                there.append(here)
            if missing and (there or out):
                held = (["x_on"] if out else []) + there
                out.append(
                    f"  {'' if out else 'int '}x_on = {' || '.join(held)};\n" if there else ""
                )
                out.append(f"  if (x_on && ({missing})) return {status};\n")
                there = []
            if not own:
                there.append(here)
        if not out or c.is_set:
            return "".join(out)
        return "  {\n" + _indent("".join(out)) + "  }\n"

    def _external_held(self, c: CType, status: str) -> str:
        """`pdv.external_violation` over the struct `v`, where `c` is an EXTERNAL: a reference is there
        (X.690 8.18.4), and by PER and OER whole octets are not in `arbitrary` (X.691 29.7, X.696 26.2)."""
        from .pdv import pdv_name

        if pdv_name(c.asn1) != "EXTERNAL":
            return ""
        direct, indirect, _descriptor, encoding = c.members
        bits = next(i for i, m in enumerate(encoding.kind.members) if m.name == "arbitrary")
        out = f"  if (!v->has_{direct.field} && !v->has_{indirect.field}) return {status};\n"
        if self.per or self.rule == COER:
            data = f"v->{encoding.field}"
            out += f"  if ({data}.tag == {bits}u && {data}.u.arbitrary.n % 8u == 0u) return {status};\n"
        return out

    def _put_bits(self, bits: list[str]) -> str:
        """`bits` (C expressions, each 0 or 1) written as a COER preamble -- MSB first, padded
        with zero bits to octets (X.696 16.2) -- or as UPER bits (X.691 19.2)."""
        out = []
        if self.rule == COER:
            n = (len(bits) + 7) // 8
            out.append(f"  P_NEED(w, {n});\n")
            for k in range(n):
                parts = [f"({b} << {7 - i})" for i, b in enumerate(bits[8 * k : 8 * k + 8])]
                out.append(f"  w->p[{k}] = (uint8_t)({' | '.join(parts)});\n")
            out.append(f"  w->p += {n};\n")
        else:
            # In pieces P_put can carry: a type with more OPTIONAL components than that has a
            # preamble wider than one call's 57 bits.
            for chunk in _bit_chunks(bits):
                expr = " | ".join(
                    f"((uint64_t){b} << {len(chunk) - 1 - i})" for i, b in enumerate(chunk)
                )
                out.append(
                    f"  st = P_put(w, {expr}, {len(chunk)}u);\n  if (st != P_OK) return st;\n"
                )
        return "".join(out)

    def _get_bits(self, targets: list[str]) -> str:
        """The preamble `_put_bits` writes, read into `targets` (C lvalues, each set to 0 or
        1); COER's padding bits held to zero (X.696 16.2.4, 31)."""
        out = []
        if self.rule == COER:
            n = (len(targets) + 7) // 8
            out.append(f"  P_HAVE(r, {n});\n")
            for i, target in enumerate(targets):
                out.append(f"  {target} = (uint8_t)((r->p[{i // 8}] >> {7 - (i % 8)}) & 1u);\n")
            pad = n * 8 - len(targets)
            if pad:
                out.append(f"  if (r->p[{n - 1}] & {(1 << pad) - 1}u) return P_E_MALFORMED;\n")
            out.append(f"  r->p += {n};\n")
        else:
            for chunk in _bit_chunks(targets):  # as the encoder writes it: 57 at a time
                t = self.t()
                out.append(
                    f"  {{\n    uint64_t {t};\n    st = P_get(r, {len(chunk)}u, &{t});\n"
                    f"    if (st != P_OK) return st;\n"
                )
                for i, target in enumerate(chunk):
                    out.append(f"    {target} = (uint8_t)(({t} >> {len(chunk) - 1 - i}) & 1u);\n")
                out.append("  }\n")
        return "".join(out)

    def _helper(self, direction: str, c: CType, tag: str, body: str) -> str:
        """A static function of its own holding `body` -- one addition slot's or extension
        alternative's encoding, which goes inside an open type -- over the parent's struct `v`,
        so it can run on a cursor of its own (the open type's), and its name."""
        return self._function(direction, c, self.fn(direction, c, tag), body)

    def _function(self, direction: str, c: CType, name: str, body: str) -> str:
        """The static function `name` that holds `body` over a `c`, and the name."""
        T = f"{self.P}{c.cname}"
        if direction == "enc":
            sig = f"static int {name}({self.W} *win, const {T} *v, unsigned depth)"
            fn = f"{sig} {self._enc_body(body)}"
        else:
            sig = f"static int {name}({self.R} *rin, {T} *v, {self.P}arena *a, unsigned depth)"
            fn = f"{sig} {self._dec_body(body)}"
        self._xhelpers.append((sig + ";", fn))
        return name

    def _enc_slot(self, c: CType, slot: list[CMember]) -> str:
        """One addition slot's encoding: the member's own, or a version bracket's as the
        SEQUENCE of its members (X.696 16.5, X.691 19.9) -- a preamble bit per member that is
        OPTIONAL or DEFAULT inside the bracket, then the members, a mandatory one required."""
        if not slot[0].in_group:
            return self._enc_member(slot[0], f"v->{slot[0].field}")
        out = []
        bits = [f"({self._present(m)} ? 1u : 0u)" for m in slot if not m.mandatory]
        if bits:
            out.append(self._put_bits(bits))
        for m in slot:
            code = self._enc_member(m, f"v->{m.field}")
            if m.mandatory:  # there: `_additions_held` asked
                out.append(code)
            else:
                out.append(f"  if ({self._present(m)}) {{\n{_indent(code)}  }}\n")
        return "".join(out)

    def _dec_slot(self, c: CType, slot: list[CMember]) -> str:
        """`_enc_slot` read back, held to the canonical rules as the oracle holds it: a DEFAULT
        present and equal, and a bracket with every member absent or at its default, are the
        second spellings of the value without them (X.696 16.5, 31.9, X.691 19.5, 19.9)."""
        out = []
        if not slot[0].in_group:
            m = slot[0]
            if m.default:
                return self._dec_default(m)
            return self._dec_member(m, f"v->{m.field}") + f"  v->has_{m.field} = 1u;\n"
        out += [f"  uint8_t d_{m.field} = 0u;\n" for m in slot if m.default]
        targets = [
            f"d_{m.field}" if m.default else f"v->has_{m.field}" for m in slot if not m.mandatory
        ]
        if targets:
            out.append(self._get_bits(targets))
        for m in slot:
            if m.default:
                out.append(self._dec_defaulted(m))
                continue
            code = self._dec_member(m, f"v->{m.field}")
            if m.mandatory:
                out.append(code + f"  v->has_{m.field} = 1u;\n")
            else:
                out.append(f"  if (v->has_{m.field}) {{\n{_indent(code)}  }}\n")
        if len(targets) == len(slot):  # none is mandatory: one is there, and is not at its DEFAULT
            nothing = self._second(f"!({' || '.join(targets)})")
            out.append(f"  if ({nothing}) return P_E_MALFORMED;\n")
        return "".join(out)

    def _dec_default(self, m: CMember) -> str:
        """The component `m` that is there, decoded, and refused with its DEFAULT, which a canonical
        encoding leaves out: X.696 31.9, X.691 19.5. One in which an addition of a later version was
        passed over has more than what is left of it, whether that is the DEFAULT or not, as the oracle
        sees by its octets (`schema.opened`)."""
        code, eq = self._dec_member(m, f"v->{m.field}"), _default_eq(self, m, f"v->{m.field}")
        if not self.m.passes_over(m):
            return code + f"  if ({self._second(eq)}) return P_E_MALFORMED;\n"
        before = self.t()
        return (
            f"  {{\n    const size_t {before} = rin->later;\n{_indent(code)}"
            f"    if ({self._second(f'rin->later == {before} && ({eq})')}) return P_E_MALFORMED;\n  }}\n"
        )

    def _dec_defaulted(self, m: CMember) -> str:
        """The DEFAULT component `m`, there or not as the flag `d_` that was read says."""
        return (
            f"  if (d_{m.field}) {{\n{_indent(self._dec_default(m))}"
            f"  }} else {{\n{_indent(_to_default(m, self.rule))}  }}\n"
        )

    def _enc_seq(self, c: CType) -> str:
        out = []
        if c.is_set and isinstance(self.rule, ByteRule):
            raise Asn1Error(f"cgen: {c.cname} is a SET, which {self.rname} has no order for")
        root = [m for m in c.members if m.addition is None]
        slots = self._slots(c)
        flags = []
        for i, slot in enumerate(slots):  # each slot's presence, once: the bitmap's bits
            f = f"x_s{i}"
            flags.append(f)
            out.append(
                f"  const unsigned {f} = ({' || '.join(f'({self._present(m)})' for m in slot)})"
                f" ? 1u : 0u;\n"
            )
        if self.per:
            asked = sum(m.optional or m.default for m in root)
            for count, most, what, clause in (
                (asked, 1 << 16, "OPTIONAL and DEFAULT components", "19.3"),
                (len(slots), 1 << 14, "extension additions", "19.8"),
            ):
                if count >= most:
                    raise Asn1Error(
                        f"cgen: {c.cname} has {count} {what}, whose presence bits PER sends in fragments "
                        f"(X.691 {clause}): this compiler builds fewer than {most}"
                    )
        out.append(self._external_held(c, "P_E_VALUE"))
        if slots:
            out.append(f"  const unsigned x_any = {' | '.join(flags)};\n")
            out.append(self._additions_held(c, "P_E_VALUE", flags))
        bits = (["x_any" if slots else "0"] if c.extensible else []) + [
            f"({self._present(m)} ? 1u : 0u)" for m in root if m.optional or m.default
        ]
        if bits and isinstance(self.rule, ByteRule):
            raise Asn1Error(
                f"cgen: {c.cname} has OPTIONAL components or an extension marker, "
                f"which {self.rname} has no way to spell"
            )
        if bits:
            out.append(self._put_bits(bits))

        def code_of(m: CMember) -> str:
            code = self._enc_member(m, f"v->{m.field}")
            if m.keys:
                code = self._contained_enc(m, code)
            if m.optional or m.default:
                return f"  if ({self._present(m)}) {{\n{_indent(code)}  }}\n"
            return code

        out += self._with_runs(root, code_of, "enc")
        if slots:
            out.append("  if (x_any) {\n" + _indent(self._enc_additions(c, slots, flags)) + "  }\n")
        return "".join(out)

    def _enc_additions(self, c: CType, slots, flags) -> str:
        """X.696 16.4-16.5 / X.691 19.7-19.9: the presence bitmap, one bit per slot of the
        type, then each present slot as an open type."""
        out = []
        n = len(slots)
        if self.rule == COER:  # 16.4: a variable-size BIT STRING -- length, unused bits, bits
            nb = (n + 7) // 8
            out.append(
                f"st = P_oer_put_len(w, {1 + nb}u);\nif (st != P_OK) return st;\n"
                f"P_NEED(w, {1 + nb});\n*w->p++ = {-n % 8}u;\n"
            )
            for k in range(nb):
                parts = [f"({f} << {7 - i})" for i, f in enumerate(flags[8 * k : 8 * k + 8])]
                out.append(f"*w->p++ = (uint8_t)({' | '.join(parts)});\n")
        else:  # 19.8: a normally small length, then the bits
            if n <= 64:
                out.append(f"st = P_put(w, {n - 1}u, 7u);\nif (st != P_OK) return st;\n")
            else:
                out.append(
                    "st = P_put(w, 1u, 1u);\nif (st != P_OK) return st;\n"
                    f"st = P_put_ulen(w, {n}u);\nif (st != P_OK) return st;\n"
                )
            for chunk in _bit_chunks(flags):
                expr = " | ".join(
                    f"((uint64_t){f} << {len(chunk) - 1 - i})" for i, f in enumerate(chunk)
                )
                out.append(f"st = P_put(w, {expr}, {len(chunk)}u);\nif (st != P_OK) return st;\n")
        for i, slot in enumerate(slots):
            helper = self._helper("enc", c, f"x{i}", self._enc_slot(c, slot))
            out.append(f"if ({flags[i]}) {{\n" + _indent(self._open_enc(helper)) + "}\n")
        return "".join(out)

    def _put_free(self, count: str, hot: str, long: str) -> str:
        """X.691 11.9.3.5-11.9.3.8: an unconstrained length of `count` units and then the units --
        below 16K by `hot`, in line and on the function's own cursor, and from 16K, fragmented, by
        the call `long` on `{cur}`, out of line: the length that never fragments costs what it did
        before fragments were built (`P_put_ulen` answered P_E_LIMIT, and a branch was there)."""
        return (
            f"  st = P_put_ulen(w, {count});\n  if (P_RARE(st != P_OK)) {{\n"
            "    if (st != P_E_LIMIT) return st;\n"
            + _indent(self._sync_call(long, "enc"))
            + "  } else {\n"
            + _indent(hot)
            + "  }\n"
        )

    def _get_free(self, count: str, hot: str, long: str) -> str:
        """`_put_free` read back: the length into `count` and its units by `hot`, or every fragment
        by the call `long`, which sets `count` and the units itself."""
        return (
            f"  st = P_get_ulen(r, &{count});\n  if (P_RARE(st != P_OK)) {{\n"
            "    if (st != P_E_LIMIT) return st;\n"
            + _indent(self._sync_call(long, "dec"))
            + "  } else {\n"
            + _indent(hot)
            + "  }\n"
        )

    def _octets_put(self, lv: str) -> str:
        """`lv`'s octets after an unconstrained length."""
        return self._put_free(
            f"{lv}.n",
            f"  st = P_put_octets(w, {lv}.p, {lv}.n);\n  if (st != P_OK) return st;\n",
            f"P_put_long({{cur}}, {lv}.p, {lv}.n)",
        )

    def _octets_get(self, p: str, n: str) -> str:
        """`_octets_put` read back into `p` and `n`: copied, since an unaligned field has no octet
        slice to point at."""
        t = self.t()
        return self._get_free(
            n,
            f"  if ({n} > (r->len - r->pos) / 8u) return P_E_TRUNC;\n"
            f"  {{\n    uint8_t *{t} = NULL;\n    if ({n}) {{\n"
            f"      {t} = (uint8_t *)P_alloc(a, {n}, 1u, 1u);\n"
            f"      if ({t} == NULL) return P_E_LIMIT;\n    }}\n"
            f"    st = P_get_octets(r, {t}, {n});\n    if (st != P_OK) return st;\n"
            f"    {p} = {t};\n  }}\n",
            f"P_get_long({{cur}}, a, &{p}, &{n})",
        )

    def _chars_long(self, verb: str, body: str) -> str:
        """The out-of-line function that writes, or reads, a string of 16K characters or more:
        `body`'s code for each fragment's `units` of them, the string's from `s` on into `w` or the
        next into the arena at `t`. One for each spelling of a character this rule has."""
        held = self.__dict__.setdefault("_long_chars", {})
        if (verb, body) not in held:
            name = held[verb, body] = f"{self.P}{self.rname}_{verb}_long{len(held)}"
            if verb == "put":
                sig = f"static int {name}(P_pw *w, const uint8_t *p, size_t n)"
                code = (
                    "  size_t s = 0u, units;\n  int st;\n  do {\n"
                    "    st = P_put_frag(w, n - s, &units);\n    if (st != P_OK) return st;\n"
                    + _indent(body)
                    + "    s += units;\n  } while (units >= 16384u);\n"
                )
            else:
                sig = f"static int {name}(P_pr *r, {self.P}arena *a, const uint8_t **p, size_t *n)"
                code = (
                    "  int last = 0, small = 0, st;\n  size_t units;\n  *p = NULL;\n  *n = 0u;\n"
                    "  while (!last) {\n    uint8_t *t;\n"
                    "    st = P_get_frag(r, &units, &last, &small);\n    if (st != P_OK) return st;\n"
                    + _indent(body)
                    + "  }\n"
                )
            self._xhelpers.append((sig + ";", f"{sig} {{\n{code}  return P_OK;\n}}\n"))
        return held[verb, body]

    def _open_enc(self, helper: str, value: str = "v", depth: str = "depth") -> str:
        """`helper`'s encoding of `value` as an open type (X.696 30, X.691 11.2): under COER
        written in place and its length moved in front of it; under UPER a complete encoding of
        its own, written in the output's free tail and copied in after its length."""
        if self.rule == COER:
            t = self.t()
            return (
                f"uint8_t *{t} = w->p;\n"
                + self._sync_call(f"{helper}({{cur}}, {value}, {depth})", "enc")
                + f"st = P_oer_wrap(w, {t});\nif (st != P_OK) return st;\n"
            )
        t, g = self.t(), self.t()
        return (
            f"{self.W} {t};\nsize_t {g} = P_open_gap(w);\n"
            f"if ((size_t)(w->end - w->p) < {g}) return P_E_SPACE;\n"
            f"{t}.start = {t}.p = w->p + {g}; {t}.end = w->end; {t}.acc = 0u; {t}.n = 0u;"
            f"{' ' + t + '.sort = w->sort;' if self.sorts else ''}{self._begins(t, False)}\n"
            f"st = {helper}(&{t}, {value}, {depth});\nif (st != P_OK) return st;\n"
            f"st = P_pw_finish(&{t});\nif (st != P_OK) return st;\n"
            + self._put_free(
                f"(size_t)({t}.p - {t}.start)",
                f"  st = P_put_octets(w, {t}.start, (size_t)({t}.p - {t}.start));\n"
                "  if (st != P_OK) return st;\n",
                f"P_put_long({{cur}}, {t}.start, (size_t)({t}.p - {t}.start))",
            )
        )

    def _open_dec(self, helper: str, length: str = "") -> str:
        """The open type `_open_enc` writes, `length` octets of it, decoded by `helper` on a
        cursor of its own and held to be exactly one complete encoding: no octet after it
        under COER, X.691 11.1's padding and nothing more under UPER (the oracle's
        `_check_complete`)."""
        t = self.t()
        if self.rule == COER:
            return (
                f"{self.R} {t};\n{t}.p = r->p; {t}.end = r->p + {length};{self._begins(t)}\n"
                f"st = {helper}(&{t}, v, a, depth);\nif (st != P_OK) return st;\n"
                f"if ({t}.p != {t}.end) return P_E_MALFORMED;\n" + self._later_too(t)
            )
        b, n = self.t(), self.t()
        return (
            f"const uint8_t *{b} = NULL;\nsize_t {n} = 0u;\n{self.R} {t};\n"
            + self._octets_get(b, n)
            + f"{t}.base = {b}; {t}.pos = 0u; {t}.len = 8u * {n}; {t}.nbytes = {n};"
            f"{self._begins(t)}\n"
            f"st = {helper}(&{t}, v, a, depth);\nif (st != P_OK) return st;\n"
            f"st = P_complete(&{t});\nif (st != P_OK) return st;\n" + self._later_too(t)
        )

    def _begins(self, cursor: str, reader: bool = True, whole: "str | None" = None) -> str:
        """What `cursor`, which begins an encoding of its own, is given beside its place. A reader has
        passed over no addition of a later version: the count is there only in a file whose codecs ask
        for it (`CModel.counts_later`), and is the caller's reader's: a decoder writes it through `rin`,
        so that the local copy of the cursor stays the cursor alone. No padding of this encoding is
        to be marked, until an element of a SET OF begins (`marks`). The encoding around it says by which
        rules it is read or written (`basic`) and counts what takes no bits in it (`empties`); a `whole`
        message has none around it, and `whole` says by which rules that is read or written."""
        out = f" {cursor}.later = 0u;" if reader and self.m.counts_later else ""
        around = "rin" if reader else "win"
        if self.basic if reader else self.sends_basic:
            out += f" {cursor}.basic = {f'{around}->basic' if whole is None else whole};"
        if reader and self.counts_empty:
            out += f" {cursor}.empty = {'rin->empty' if whole is None else '&empty'};"
        return out + (f" {cursor}.mark = 0u;" if self.keeps_marks else "")

    def _later_too(self, reader: str) -> str:
        """What the open type's `reader` passed over, the one around it has passed over."""
        return f"rin->later += {reader}.later;\n" if self.m.counts_later else ""

    def _dec_seq(self, c: CType) -> str:
        out = []
        root = [m for m in c.members if m.addition is None]
        slots = self._slots(c)
        # A DEFAULT member's presence is a local, not a field: the struct holds its value always.
        out += [f"  uint8_t d_{m.field} = 0u;\n" for m in root if m.default]
        if c.extensible:
            out.append("  uint8_t x_ext = 0u;\n")
        targets = (["x_ext"] if c.extensible else []) + [
            f"d_{m.field}" if m.default else f"v->has_{m.field}"
            for m in root
            if m.optional or m.default
        ]
        if targets and isinstance(self.rule, ByteRule):
            raise Asn1Error(
                f"cgen: {c.cname} has OPTIONAL components or an extension marker, "
                f"which {self.rname} has no way to spell"
            )
        # An addition an older version's encoding leaves out is absent, or its DEFAULT.
        for slot in slots:
            for m in slot:
                out.append(
                    _to_default(m, self.rule) if m.default else f"  v->has_{m.field} = 0u;\n"
                )
        if targets:
            out.append(self._get_bits(targets))

        def code_of(m: CMember) -> str:
            if m.default:
                return self._dec_defaulted(m)
            code = self._dec_member(m, f"v->{m.field}")
            return f"  if (v->has_{m.field}) {{\n{_indent(code)}  }}\n" if m.optional else code

        out += self._with_runs(root, code_of, "dec")
        if c.extensible:
            out.append("  if (x_ext) {\n" + _indent(self._dec_additions(c, slots)) + "  }\n")
        out.append(self._external_held(c, "P_E_MALFORMED"))
        out += [self._resolve(m) for m in root if m.keys]  # X.682 10.19, once every sibling is read
        for m in c.members:  # and their DEFAULTs: the one left out given, the one there refused
            if m.told_by:
                same = _eq_member(self.m, m, f"v->{m.field}", f"d->{m.field}")
                out.append(
                    f"  {{\n    const {self.P}{c.cname} *d = {_default_sym(m, self.rule)}(v);\n"
                    f"    if (d != NULL && !v->has_{m.field}) {{\n{_to_told(m)}    }}"
                    f" else if ({self._second(f'd != NULL && {same}')}) return P_E_MALFORMED;\n  }}\n"
                )
        return "".join(out)

    def _key_test(self, m: CMember, key: tuple) -> str:
        return " && ".join(f"v->{g.field} == {_c_int(k)}" for g, k in zip(m.governing, key))

    def _governed(self, m: CMember) -> list[str]:
        """What must hold before a key is read: the open type and every governing sibling
        present (X.682 10.18: an absent referenced component selects nothing)."""
        return [f"v->has_{x.field}" for x in (m, *m.governing) if x.optional]

    def _resolve(self, m: CMember) -> str:
        """The contained value: decoded from the open type's octets as the type its key selects,
        on a cursor of its own and held to be one complete encoding (X.691 11.2, X.696 30), into
        the arena. Octets the selected type does not decode -- malformed, truncated, or past a
        limit of this codec (the depth, the arena, a length or an extension it does not carry) --
        leave it unresolved (`_sel` 0) and the arena as it was, as the oracle leaves octets its
        decoder raises on (`schema.opened`); the octets are the value either way."""
        f = m.field
        cases = []
        for key, sel in m.keys:
            cases.append((key, self._contained_dec(m, sel)))
        if len(m.governing) == 1:
            arms = "".join(
                f"  case {_c_int(key[0])}: {{\n{_indent(_indent(code))}    break;\n  }}\n"
                for key, code in cases
            )
            chain = f"switch (v->{m.governing[0].field}) {{\n{arms}  default:\n    break;\n}}\n"
        else:
            chain = (
                " else ".join(
                    f"if ({self._key_test(m, key)}) {{\n{_indent(code)}}}" for key, code in cases
                )
                + "\n"
            )
        guard = self._governed(m)
        if guard:
            chain = f"if ({' && '.join(guard)}) {{\n{_indent(chain)}}}\n"
        return f"  v->{f}_sel = 0u;\n" + _indent(chain)

    def _contained_dec(self, m: CMember, sel: int) -> str:
        f, t = m.field, m.contained[sel - 1]
        octets = f"v->{f}"
        if t is None:  # NULL: zero octets under COER, X.691 11.1's single zero octet under PER
            empty = (
                f"{octets}.n == 0u"
                if self.rule == COER
                else f"{octets}.n == 1u && {octets}.p[0] == 0u"
            )
            return f"if ({empty}) v->{f}_sel = {sel}u;\n"
        T = f"{self.P}{t.cname}"
        x, r, cs, mark = self.t(), self.t(), self.t(), self.t()
        if self.rule == COER:
            cursor = (
                f"{self.R} {r};\n{r}.p = {octets}.p; {r}.end = {octets}.p + {octets}.n;"
                f"{self._begins(r)}\n"
            )
            whole = f"if ({cs} == P_OK && {r}.p != {r}.end) {cs} = P_E_MALFORMED;\n"
        else:
            cursor = (
                f"{self.R} {r};\n{r}.base = {octets}.p; {r}.pos = 0u; {r}.len = 8u * {octets}.n; "
                f"{r}.nbytes = {octets}.n;{self._begins(r)}\n"
            )
            whole = f"if ({cs} == P_OK) {cs} = P_complete(&{r});\n"
        return (
            f"const size_t {mark} = a->used;\n"
            f"{T} *{x} = depth < P_MAX_DEPTH ? ({T} *)P_alloc(a, 1u, sizeof({T}), _Alignof({T})) : NULL;\n"
            f"if ({x} != NULL) {{\n"
            + _indent(
                cursor
                + f"int {cs} = {self.fn('dec', t)}(&{r}, {x}, a, depth + 1u);\n"
                + whole
                + f"if ({cs} == P_OK) {{\n  v->{f}_sel = {sel}u;\n  v->{f}_val.{t.cname} = {x};\n"
                + _indent(self._later_too(r))
                + "}"
                f" else {{\n  a->used = {mark}; /* nothing the attempt allocated is held */\n}}\n"
            )
            + "}\n"
        )

    def _contained_enc(self, m: CMember, raw: str) -> str:
        """The open type from its contained value when `_sel` names one: the value encoded as
        the selected type and carried as the open type (`_open_enc`), after the key is checked
        to select that type (a value whose siblings select another row is no value of the
        type); `_sel` 0 carries the octets as they are."""
        f = m.field
        arms = []
        for sel, t in enumerate(m.contained, 1):
            keys = [key for key, s in m.keys if s == sel]
            match = " || ".join(f"({self._key_test(m, key)})" for key in keys)
            guard = self._governed(m)
            test = f"{' && '.join(guard)} && ({match})" if guard else match
            code = f"if (!({test})) return P_E_VALUE;\n"
            if t is None:
                z = self.t()
                lit = '(const uint8_t *)"", 0u' if self.rule == COER else '(const uint8_t *)"", 1u'
                code += f"const {self.P}octets {z} = {{{lit}}};\n" + self._enc_member(m, z)
            else:
                held = f"v->{f}_val.{t.cname}"
                code += (
                    f"if ({held} == NULL) return P_E_VALUE;\n"
                    "if (depth >= P_MAX_DEPTH) return P_E_LIMIT;\n"
                    + self._open_enc(self.fn("enc", t), held, "depth + 1u")
                )
            arms.append(f"if (v->{f}_sel == {sel}u) {{\n{_indent(code)}}}")
        arms.append(f"if (v->{f}_sel != 0u) {{\n  return P_E_VALUE;\n}} else {{\n{_indent(raw)}}}")
        return _indent(" else ".join(arms) + "\n")

    def _dec_additions(self, c: CType, slots) -> str:
        """`_enc_additions` read back, as the oracle reads it: a bit past this version's slots
        names an addition a newer version added, whose open type is skipped; a known one is
        decoded and must be exactly its open type; the bitmap's unused bits are zero, and a
        set extension bit over a bitmap naming nothing is the second spelling of no additions
        (X.696 16.2.2, 16.4; X.691 19.7-19.9)."""
        out = ["size_t x_count, x_i;\nunsigned x_any = 0u;\n"]
        told = self._passes_later(c)
        if told:
            out.append("unsigned x_later = 0u;\n")
        passed = "x_later = 1u; " if told else ""
        if self.m.counts_later:
            passed += "rin->later++; "
        cases = []
        for i, slot in enumerate(slots):
            helper = self._helper("dec", c, f"x{i}", self._dec_slot(c, slot))
            cases.append((i, helper))
        if self.rule == COER:
            out.append(
                "size_t x_bl;\nconst uint8_t *x_map;\n"
                "st = P_oer_get_len(r, &x_bl);\nif (st != P_OK) return st;\n"
                "P_HAVE(r, x_bl);\n"
                "if (x_bl == 0u || r->p[0] > 7u || (x_bl == 1u && r->p[0] != 0u)) "
                "return P_E_MALFORMED;\n"
                "if (r->p[x_bl - 1u] & ((1u << r->p[0]) - 1u)) return P_E_MALFORMED;\n"
                "if (x_bl - 1u > (SIZE_MAX - 7u) / 8u) return P_E_LIMIT;\n"
                "x_count = (x_bl - 1u) * 8u - r->p[0];\n"
                "x_map = r->p + 1;\nr->p += x_bl;\n"
                "for (x_i = 0u; x_i < x_count; x_i++) {\n"
                "  size_t x_ol;\n"
                "  if (!((x_map[x_i >> 3] >> (7u - (x_i & 7u))) & 1u)) continue;\n"
                "  x_any = 1u;\n"
                "  st = P_oer_get_len(r, &x_ol);\n  if (st != P_OK) return st;\n"
                "  P_HAVE(r, x_ol);\n"
                "  switch (x_i) {\n"
            )
            for i, helper in cases:
                out.append(
                    f"  case {i}u: {{\n"
                    + _indent(_indent(self._open_dec(helper, "x_ol")))
                    + "  } break;\n"
                )
            out.append(
                f"  default: {passed}break; /* an addition a newer version added: skipped */\n  }}\n"
                "  r->p += x_ol;\n}\n"
            )
        else:
            out.append(
                "uint64_t x_b;\nsize_t x_map;\n"
                "st = P_get(r, 1u, &x_b);\nif (st != P_OK) return st;\n"
                "if (x_b == 0u) {\n  st = P_get(r, 6u, &x_b);\n  if (st != P_OK) return st;\n"
                "  x_count = (size_t)x_b + 1u;\n} else {\n"
                "  st = P_get_ulen(r, &x_count);\n  if (st != P_OK) return st;\n"
                "  if (x_count <= 64u) return P_E_MALFORMED; /* 11.9.3.4's 6-bit form */\n}\n"
                "if (x_count > r->len - r->pos) return P_E_TRUNC;\n"
                "x_map = r->pos;\nr->pos += x_count;\n"
                "for (x_i = 0u; x_i < x_count; x_i++) {\n"
                "  if (!P_bit_at(r, x_map + x_i)) continue;\n"
                "  x_any = 1u;\n"
                "  switch (x_i) {\n"
            )
            for i, helper in cases:
                out.append(
                    f"  case {i}u: {{\n" + _indent(_indent(self._open_dec(helper))) + "  } break;\n"
                )
            out.append(
                "  default: /* a newer version's addition: skipped */\n"
                f"    st = P_skip_frag(r);\n    if (st != P_OK) return st;\n    {passed}break;\n"
                "  }\n}\n"
            )
        out.append(f"if ({self._second('!x_any')}) return P_E_MALFORMED;\n")
        held = self._additions_held(
            c, "P_E_MALFORMED", later="x_later" if told else None, brackets=False
        )
        return "".join(out) + re.sub(r"(?m)^  ", "", held)

    # CHOICE -----------------------------------------------------------------------------------

    def _codes(self, c: CType) -> dict:
        codes = self.rule.type_codes.get(c.cname)
        if codes is None:
            raise Asn1Error(f"cgen: {self.rname} has no type codes for the CHOICE {c.cname}")
        return codes

    def _oer_tags(self, c: CType, m: CMember) -> list[bytes]:
        """X.696 8.7 and 20.1: the octets of each outermost tag the alternative `m` may have: one,
        or, for an untagged CHOICE, one of its own alternatives' (NOTE 3)."""
        from .oer import encode_tag

        tags = m.comp.expected_tags()
        if not tags:
            raise Asn1Error(
                f"cgen: {c.cname}.{m.name} is an untagged open type, which shows no tag for a "
                f"CHOICE to begin with (X.680 29.3)"
            )
        return [encode_tag(tag) for tag in tags]

    def _per_index(self, c: CType) -> tuple[dict, dict]:
        """X.691 23.2 and 23.8: a root alternative's index is its place among the ROOT ones in
        the canonical tag order, an extension alternative's its place among the extension
        ones as written -- `schema.split_root`, which the oracle encodes by."""
        from .schema import split_root

        root, ext = split_root(c.asn1)
        return {comp.name: i for i, comp in enumerate(root)}, {
            comp.name: i for i, comp in enumerate(ext)
        }

    def _index_put(self, index: str, count: int, extensible: bool) -> str:
        """The root's extension bit, where there is one, and `index`, a whole number of 0..`count` - 1 that
        X.691 14.2 and 23.6 encode by 11.5: one field with the bit, or from 256 values on in aligned PER
        octets of its own (11.5.7.2, 11.5.7.3)."""
        if self.aligned and count > 255:
            bit = "  st = P_put(w, 0u, 1u);\n  if (st != P_OK) return st;\n" if extensible else ""
            return bit + self._cnum_put(index, count - 1)
        bits = (count - 1).bit_length() + extensible
        return f"  st = P_put(w, {index}, {bits}u);\n  if (st != P_OK) return st;\n" if bits else ""

    def _index_get(self, t: str, count: int) -> str:
        """`_index_put`'s number read back into `t`, whose extension bit was read; `t` past the last is
        the caller's to refuse."""
        if self.aligned and count > 255:
            return self._cnum_get(t, count - 1)
        bits = (count - 1).bit_length()
        return f"  st = P_get(r, {bits}u, &{t});\n  if (st != P_OK) return st;\n" if bits else ""

    def _enc_choice(self, c: CType) -> str:
        out = ["  switch (v->tag) {\n"]
        root_index, ext_index = self._per_index(c) if self.per else ({}, {})
        n_root = sum(1 for m in c.members if not m.ext_alt)
        for i, m in enumerate(c.members):
            out.append(f"  case {i}u:\n")
            code = self._enc_member(m, f"v->u.{m.field}") if m.kind.kind != "null" else ""
            if self.rule == COER:  # 20.1: the alternative's tag
                tags = self._oer_tags(c, m)
                again = m.comp.outer_tag() is None  # an untagged CHOICE: the tag it begins with
                if not again:
                    out.append(
                        f"    P_NEED(w, {len(tags[0])});\n"
                        + "".join(f"    *w->p++ = 0x{octet:02x}u;\n" for octet in tags[0])
                    )
                if m.ext_alt or again:
                    t = self.t()
                    out.append(f"    {{\n      uint8_t *{t} = w->p;\n" + _indent(_indent(code)))
                    if again:
                        out.append(_indent(_indent(self._hold_place(c, m, f"P_oer_key_at({t})"))))
                        out.append(
                            f"      st = P_oer_tag_again(w, &{t});\n"
                            f"      if (st != P_OK) return st;\n"
                        )
                    if m.ext_alt:  # 20.2: an extension alternative's value is an open type
                        out.append(
                            f"      st = P_oer_wrap(w, {t});\n      if (st != P_OK) return st;\n"
                        )
                    out.append("    }\n    break;\n")
                    continue
            elif self.per:
                if m.ext_alt:  # 23.8: the bit, a normally small index, an open type
                    k = ext_index[m.name]
                    index = (
                        f"    st = P_put(w, {k}u, 7u);\n    if (st != P_OK) return st;\n"
                        if k <= 63
                        else "    st = P_put(w, 1u, 1u);\n    if (st != P_OK) return st;\n"
                        f"    st = P_put_uvar(w, {k}u);\n    if (st != P_OK) return st;\n"
                    )
                    helper = self._helper("enc", c, f"a{i}", code)
                    out.append(
                        "    st = P_put(w, 1u, 1u);\n    if (st != P_OK) return st;\n"
                        + index
                        + "    {\n"
                        + _indent(_indent(self._open_enc(helper)))
                        + "    }\n    break;\n"
                    )
                    continue
                # 23.5-23.7
                out.append(_indent(self._index_put(f"{root_index[m.name]}u", n_root, c.extensible)))
            else:
                codes = self._codes(c)
                if m.name not in codes or m.ext_alt:
                    out.append("    return P_E_VALUE; /* no type code */\n")
                    continue
                out.append(f"    P_NEED(w, 1);\n    *w->p++ = {codes[m.name]}u;\n")
            out.append(_indent(code))
            out.append("    break;\n")
        if (self.per or self.rule == COER) and self.m.later_in(c) is not None:
            out.append(self._enc_later(c))
        out.append("  default:\n    return P_E_VALUE;\n  }\n")
        return "".join(out)

    def _enc_later(self, c: CType) -> str:
        """An alternative that a later version added, sent on as it came (`schema.hold_later`): in its own transfer
        syntax, and told by what no alternative of this version is."""
        from .schema import tags_named

        x, done = self.t(), "    if (st != P_OK) return st;\n"
        head = f"  case {self.m.later_in(c)}u: {{ /* what a later version added */\n    const P_later {x} = v->u.later_;\n"
        held = f"    if (!P_sends_on({x}.syntax, {self._syntax('win')})) return P_E_VALUE;\n"
        if self.rule == COER:
            # 20.2: its tag, and what the open type holds, which may be of no octets.
            return (
                head
                + held
                + _indent(_none_of(f"{x}.key", tags_named(c.asn1)))
                + f"    if ({x}.o.n != 0u && {x}.o.p == NULL) return P_E_VALUE;\n"
                f"    st = P_oer_put_tag(w, {x}.key);\n{done}    st = P_oer_put_len(w, {x}.o.n);\n{done}"
                f"    P_NEED(w, {x}.o.n);\n    if ({x}.o.n != 0u) memcpy(w->p, {x}.o.p, {x}.o.n);\n"
                f"    w->p += {x}.o.n;\n  }} break;\n"
            )
        # 23.8: its index among the additions, and what the open type holds, an octet at least (11.1.4).
        ours = len(self._per_index(c)[1])
        if ours:
            held += f"    if ({x}.key < {ours}u) return P_E_VALUE;\n"
        return (
            head + held + f"    if ({x}.o.n == 0u || {x}.o.p == NULL) return P_E_VALUE;\n"
            f"    st = P_put(w, 1u, 1u);\n{done}{self._nsmall_put(f'{x}.key')}{_indent(self._octets_put(f'{x}.o'))}"
            "  } break;\n"
        )

    def _hold_place(self, c: CType, m: CMember, tag: str) -> str:
        """C that refuses what was written for the member `m` of `c` where a decoder takes it for another's: an
        alternative that a later version added elsewhere, with a tag that is that one's here (X.680 52.7,
        `schema.hold_place`). `tag` is the one it begins with, which no other value has of one of theirs."""
        from .schema import _added_to, others_there

        if not self.m.later or m.comp is None or not _added_to(m.comp):
            return ""
        return _none_of(
            tag, [t for other in others_there(c.asn1, m.comp) for t in other.expected_tags()]
        )

    def _dec_later(self, c: CType) -> str:
        """`_enc_later` read back into `u.later_`, whose `key` is there: the open type's octets, as they came."""
        o = "v->u.later_.o"
        if self.rule == COER:
            code = (
                f"  st = P_oer_get_len(r, &{o}.n);\n  if (st != P_OK) return st;\n  P_HAVE(r, {o}.n);\n"
                f"  {o}.p = r->p;\n  r->p += {o}.n;\n"
            )
        else:
            code = self._octets_get(f"{o}.p", f"{o}.n")
            code += (
                f"  if ({o}.n == 0u) return P_E_MALFORMED; /* 11.1.4: no encoding is of none */\n"
            )
        code += f"  v->u.later_.syntax = {self._syntax('rin')};\n  break;\n"
        return f"  case {self.m.later_in(c)}u: /* what a later version added */\n" + _indent(code)

    def _dec_choice(self, c: CType) -> str:
        from .schema import later_in, open_ended

        out = []
        later = self.m.later_in(c)
        t = self.t()
        n_root = sum(1 for m in c.members if not m.ext_alt)
        again = (
            ""  # what COER reads before an untagged CHOICE: the tag it begins with (20.1 NOTE 3)
        )
        if self.rule == COER:
            tags = [self._oer_tags(c, m) for m in c.members]
            wide = any(len(octets) > 1 for each in tags for octets in each)
            # The untagged CHOICE that has what begins with a tag of none of them (X.680 52.7).
            others = later_in(c.asn1) if self.m.later else None
            wide = wide or others is not None
            read = (
                "st = P_oer_get_tag({cursor}, &{to});\nif (st != P_OK) return st;\n"
                if wide
                else "if ({cursor}->p == {cursor}->end) return P_E_TRUNC;\n{to} = *{cursor}->p++;\n"
            )
            out.append(f"  {'uint64_t' if wide else 'unsigned'} {t};\n")
            out.append(_indent(read.format(cursor="r", to=t)) + f"  switch ({t}) {{\n")
            for i, each in enumerate(tags):
                for octets in each:
                    number = 0
                    for octet in octets[1:]:
                        number = (number << 7) | (octet & 0x7F)
                    code = (
                        f"0x{octets[0]:02x}u"
                        if not number
                        else (f"UINT64_C(0x{(octets[0] << 32) | number:x})")
                    )
                    out.append(f"  case {code}: v->tag = {i}u; break;\n")
            # An unknown tag is malformed for a CHOICE no later version adds to; for one that it
            # may, that is an alternative a newer version added, which this codec does not carry.
            unknown = "P_E_MALFORMED"
            if open_ended(c.asn1):
                unknown = "P_E_LIMIT" if wide else "P_oer_unknown(r)"
            unknown = f"  default: return {unknown};\n"
            if others is not None:
                at = next(i for i, m in enumerate(c.members) if m.name == others.name)
                unknown = (
                    f"  default: v->tag = {at}u; break; /* what a later version added there */\n"
                )
            elif later is not None:
                its = f"v->tag = {later}u; v->u.later_.key = P_oer_key(%s); break;"
                unknown = f"  default: {its % t}\n"
                if not wide:  # of a tag in more octets than one the first was read
                    k = self.t()
                    unknown = (
                        f"  default: {{\n    uint64_t {k};\n    r->p--;\n    st = P_oer_get_tag(r, &{k});\n"
                        f"    if (st != P_OK) return st;\n    {its % k}\n  }}\n"
                    )
            out.append(unknown + "  }\n")
            if any(m.comp.outer_tag() is None for m in c.members):  # 20.1 NOTE 3
                o, p = self.t(), self.t()
                again = (
                    f"{{\n  {'uint64_t' if wide else 'unsigned'} {o};\n"
                    f"  {self.R} {p} = {{0}};\n  {p}.p = r->p;\n  {p}.end = r->end;\n"
                    + _indent(read.format(cursor=f"(&{p})", to=o))
                    + f"  if ({o} != {t}) return P_E_MALFORMED;\n}}\n"
                )
        elif self.per:
            root_index, ext_index = self._per_index(c)
            out.append(f"  {{\n    uint64_t {t} = 0u;\n")
            if c.extensible:
                out.append(f"    st = P_get(r, 1u, &{t});\n    if (st != P_OK) return st;\n")
                out.append(f"    if ({t}) {{\n")
                out.append(self._nsmall_get(t) + f"      switch ({t}) {{\n")
                for i, m in enumerate(c.members):
                    if m.ext_alt:
                        out.append(f"      case {ext_index[m.name]}u: v->tag = {i}u; break;\n")
                unknown = "return P_E_LIMIT; /* an alternative a newer version added */"
                if later is not None:
                    unknown = f"v->tag = {later}u; v->u.later_.key = {t}; break;"
                out.append(f"      default: {unknown}\n      }}\n    }} else {{\n")
            out.append(_indent(self._index_get(t, n_root)))
            out.append(f"    switch ({t}) {{\n")
            for i, m in enumerate(c.members):
                if not m.ext_alt:
                    out.append(f"    case {root_index[m.name]}u: v->tag = {i}u; break;\n")
            out.append("    default: return P_E_MALFORMED;\n    }\n")
            if c.extensible:
                out.append("    }\n")
            out.append("  }\n")
        else:
            codes = self._codes(c)
            out.append(
                f"  {{\n    unsigned {t};\n    P_HAVE(r, 1);\n    {t} = *r->p++;\n"
                f"    switch ({t}) {{\n"
            )
            for i, m in enumerate(c.members):
                if m.name in codes and not m.ext_alt:
                    out.append(f"    case {codes[m.name]}u: v->tag = {i}u; break;\n")
            out.append("    default: return P_E_MALFORMED;\n    }\n  }\n")
        out.append("  switch (v->tag) {\n")
        for i, m in enumerate(c.members):
            out.append(f"  case {i}u:\n")
            code = self._dec_member(m, f"v->u.{m.field}") if m.kind.kind != "null" else ""
            if m.ext_alt and self.rule in (COER, UPER, APER):
                helper = self._helper("dec", c, f"a{i}", code)
                o = self.t()
                if self.rule == COER:
                    head = (
                        f"size_t {o};\nst = P_oer_get_len(r, &{o});\nif (st != P_OK) return st;\n"
                        f"P_HAVE(r, {o});\n" + (again if m.comp.outer_tag() is None else "")
                    )
                    tail = f"r->p += {o};\n"
                else:
                    head, tail, o = "", "", ""
                out.append(
                    "    {\n"
                    + _indent(_indent(head + self._open_dec(helper, o) + tail))
                    + "    }\n    break;\n"
                )
                continue
            if again and m.comp.outer_tag() is None:
                out.append(_indent(_indent(again)))
            out.append(_indent(code))
            out.append("    break;\n")
        if (self.per or self.rule == COER) and later is not None:
            out.append(self._dec_later(c))
        out.append("  default:\n    return P_E_MALFORMED;\n  }\n")
        return "".join(out)

    # SEQUENCE OF ------------------------------------------------------------------------------

    def _count_bounds(self, c: CType):
        return self._sizes(c)

    def _sizes(self, k: CType):
        """X.691 11.9's (lb, ub) of `k`'s SIZE and whether it is extensible -- the root's, or
        (0, None) for the form outside it, while `_size_mode` writes one of the two."""
        from .per import _size_bounds

        low, high, ext = _size_bounds(k.asn1)
        mode = self._size_mode.get(id(k))
        if mode == "root":
            return low, high, False
        if mode == "ext":
            return 0, None, False
        return low, high, ext

    def _ends(self, k: CType) -> tuple:
        """The fewest and the most elements, characters, octets or bits that a value of `k` has: the ends of its
        SIZE, whose greatest §11.9's `ub` from `_sizes` forgets at 64K. Past the root of a SIZE with a marker they are
        those of the type that it is applied to, which no version of it has a value outside of (X.680 50.7); so they are
        where a rule does not tell the root from what is past it."""
        from .constraints import effective_size_constraint
        from .per import _size_bounds, _size_root

        if self._size_mode.get(id(k)) == "root" or not _size_bounds(k.asn1)[2]:
            return _size_root(k.asn1)
        low, high = effective_size_constraint(k.asn1.constraint)
        return low or 0, high

    def _held_to(self, ends: tuple, count: str, status: str) -> str:
        """C that answers `status` for a `count` outside of `ends`."""
        low, high = ends
        tests = [f"{count} < {low}u"] if low else []
        tests += [f"{count} > {high}u"] if high is not None else []
        return f"  if ({' || '.join(tests)}) return {status};\n" if tests else ""

    def _inside_root(self, k: CType, count: str) -> str:
        """C true when `count` lies in `k`'s SIZE root (`per._size_inside`)."""
        from .per import _size_root

        return self._within(_size_root(k.asn1), count)

    def _within(self, ends: tuple, count: str) -> str:
        """C true when `count` lies within `ends`."""
        low, high = ends
        if _no_value(low, high):
            return "0"
        tests = ([f"{count} >= {low}u"] if low else []) + (
            [f"{count} <= {high}u"] if high is not None else []
        )
        return " && ".join(tests) or "1"  # no bound: every count is inside

    def _ext_size(self, k: CType, lv: str, direction: str, gen, count: str) -> "str | None":
        """X.691 16.6, 17.3, 30.4 for a string whose SIZE is extensible: one bit, zero with the
        root's form when the count is inside the root and one with the unconstrained form
        outside it; a decoder refuses a count inside the root read after the bit, a second
        spelling (`per._size_verdict`). None when `k`'s SIZE is not extensible or one form is
        being written. `count` reads the count from `lv`."""
        from .per import _size_bounds

        if not self.per or id(k) in self._size_mode or not _size_bounds(k.asn1)[2]:
            return None
        rootless, forms = _no_value(*_size_bounds(k.asn1)[:2]), {}
        for mode in ("ext",) if rootless else ("root", "ext"):
            self._size_mode[id(k)] = mode
            try:
                forms[mode] = gen(k, lv)
            finally:
                del self._size_mode[id(k)]
        if rootless:
            return self._outside_bit(direction) + forms["ext"]
        inside = self._inside_root(k, count)
        if direction == "enc":
            return (
                f"  if ({inside}) {{\n    st = P_put(w, 0u, 1u);\n    if (st != P_OK) return st;\n"
                + _indent(forms["root"])
                + "  } else {\n    st = P_put(w, 1u, 1u);\n    if (st != P_OK) return st;\n"
                + _indent(forms["ext"])
                + "  }\n"
            )
        x = self.t()
        return (
            f"  {{\n    uint64_t {x};\n    st = P_get(r, 1u, &{x});\n    if (st != P_OK) return st;\n"
            f"    if ({x}) {{\n"
            + _indent(_indent(forms["ext"]))
            + f"      if ({inside}) return P_E_MALFORMED;\n    }} else {{\n"
            + _indent(_indent(forms["root"]))
            + "    }\n  }\n"
        )

    def _outside_bit(self, direction: str) -> str:
        """The extension bit of a type whose root holds no value: a one, before every value."""
        if direction == "enc":
            return "  st = P_put(w, 1u, 1u);\n  if (st != P_OK) return st;\n"
        x = self.t()
        return (
            f"  {{\n    uint64_t {x};\n    st = P_get(r, 1u, &{x});\n    if (st != P_OK) return st;\n"
            f"    if ({x} == 0u) return P_E_MALFORMED; /* the root holds no value */\n  }}\n"
        )

    def _enc_seqof(self, c: CType) -> str:
        low, high, ext = self._count_bounds(c)
        if ext and not (self.per or self.rule == COER):
            raise Asn1Error(
                f"cgen: {c.cname} has an extensible SIZE, which {self.rname} has no way to spell"
            )
        out = ["" if c.counted else "  size_t i;\n"]
        if c.counted:
            pass
        elif c.setof:
            out.append("  P_set set;\n  const int many = v->n > 1u; /* fewer have one order */\n")
            if self._free_count(c):  # a length's elements, and if another length follows them
                out.append("  size_t stop = 0u;\n  int more = 0;\n")
        elif self._free_count(c):  # a fragment's elements, read as the list, and what follows them
            out.append(f"  struct {{ {self.P}{c.cname} list; size_t left; }} part;\n")
        if not c.counted:
            out.append("  if (v->n != 0u && v->v == NULL) return P_E_VALUE;\n")
        out.append(self._held_to(self._ends(c), "v->n", "P_E_VALUE"))
        if self.rule == COER:  # 17.2: the quantity, whatever the SIZE
            out.append("  st = P_oer_put_uvar(w, (uint64_t)v->n);\n  if (st != P_OK) return st;\n")
        elif self.per and ext and _no_value(low, high):
            out.append(self._outside_bit("enc") + self._list_put_length(c, 0, None))
        elif self.per and ext:  # 20.4: the extension bit, then the root's length or a free one
            out.append(
                f"  if ({self._inside_root(c, 'v->n')}) {{\n    st = P_put(w, 0u, 1u);\n"
                "    if (st != P_OK) return st;\n"
                + _indent(self._list_put_length(c, low, high))
                + "  } else {\n    st = P_put(w, 1u, 1u);\n    if (st != P_OK) return st;\n"
                + _indent(self._list_put_length(c, 0, None))
                + "  }\n"
            )
        elif self.per:  # 20.6 via 11.9
            out.append(self._list_put_length(c, low, high))
        else:  # the byte rule: the body's length in octets, as an IntX, BEFORE the body
            if c.setof:
                raise Asn1Error(
                    f"cgen: {c.cname} is a SET OF, which {self.rname} has no canonical order for"
                )
            out.append(
                "  {\n    uint8_t *len_at, *body;\n    size_t body_len;\n    unsigned k;\n"
                "    P_NEED(w, 1);\n    len_at = w->p++;\n    body = w->p;\n"
                "    for (i = 0; i < v->n; i++) {\n"
                + _indent(_indent(self._enc_member(c.element, "v->v[i]")))
                + "    }\n"
                "    body_len = (size_t)(w->p - body);\n"
                "    k = P_intx_len((uint64_t)body_len);\n"
                "    if ((uint64_t)body_len > P_INTX_MAX) return P_E_VALUE;\n"
                "    if (k > 1u) { /* the length outgrew its reserved octet: move the body */\n"
                "      P_NEED(w, k - 1u);\n"
                "      memmove(body + (k - 1u), body, body_len);\n"
                "      w->p += k - 1u;\n"
                "    }\n"
                "    {\n      P_bw lw;\n      lw.p = len_at; lw.end = len_at + k;\n"
                "      st = P_put_intx(&lw, (uint64_t)body_len);\n"
                "      if (st != P_OK) return st;\n    }\n  }\n"
            )
            return "".join(out)
        if c.counted:  # a NULL has nothing to write
            return "".join(out)
        if c.setof:
            out.append(self._enc_sorted(c))
            return "".join(out)
        loop = (
            "  for (i = 0; i < v->n; i++) {\n"
            + _indent(self._enc_member(c.element, "v->v[i]"))
            + "  }\n"
        )
        if self._free_count(c):  # 11.9.3.8.3: a full fragment is followed by another length
            loop = (
                "  for (;;) {\n"
                + _indent(loop)
                + "    if (P_RARE(v == &part.list) && v->n >= 16384u) {\n"
                "      part.list.v += part.list.n;\n"
                + _indent(_indent(self._next_part()))
                + "      continue;\n    }\n    break;\n  }\n"
            )
        return "".join(out) + loop

    def _free_count(self, c: CType) -> bool:
        """Whether some count of `c` takes X.691 11.9's unconstrained length, the one 11.9.3.8
        fragments from 16K elements: a SIZE with no upper bound below 64K, or a count outside an
        extensible SIZE's root (20.4)."""
        _low, high, ext = self._count_bounds(c)
        return self.per and (ext or high is None)

    def _list_put_length(self, c: CType, low: int, high) -> str:
        """A list's length before its elements (20.5, 20.6): constrained below 64K, else free, and
        from 16K elements that of the first fragment (11.9.3.8)."""
        if high is not None:
            return self._per_put_length("v->n", low, high)
        if c.counted:  # every fragment at once
            piece = self._sync_call("P_put_piece({cur}, &left, &piece)", "enc")
            begin = f"  size_t left = v->n, piece;\n  do {{\n{_indent(piece)}  }} while (piece >= 16384u);\n"
        elif c.setof:
            begin = (
                "  st = P_put_frag(w, v->n, &stop);\n  if (st != P_OK) return st;\n  more = 1;\n"
            )
        else:
            begin = (
                "  part.list = *v;\n  part.left = v->n;\n  v = &part.list;\n" + self._next_part()
            )
        return (
            "  st = P_put_ulen(w, v->n);\n  if (P_RARE(st != P_OK)) {\n"
            "    if (st != P_E_LIMIT) return st;\n" + _indent(begin) + "  }\n"
        )

    def _next_part(self) -> str:
        """The next fragment's length, and `part` the view of its elements (`P_put_piece`)."""
        return self._sync_call("P_put_piece({cur}, &part.left, &part.list.n)", "enc")

    def _enc_sorted(self, c: CType) -> str:
        """A SET OF's elements in the canonical order (X.690 11.6, X.696 31.8, CANONICAL-PER):
        ascending by each one's own complete encoding, the shorter zero-padded. Each is encoded in the
        place the order given has for it, and the library compares it there with the one before
        (`P_set`): a set given in its order -- a decoder's own value -- is written then, and of any other
        the encodings are sorted and written again, once the whole message was begun again. A fragment's
        length (11.9.3.8) goes before its first element, the order running over the whole set (X.691
        22.1), and a final zero after a full fragment."""
        # The library's calls take the local cursor itself, which every one of them moves: a set is
        # not on the hot path that `_sync_call` keeps the cursor's address off. Its room is less
        # while the set is written, for the elements' own functions too, which take the caller's.
        free = self._free_count(c)
        kind = "oer" if self.rule == COER else "per"
        given = "v->n"
        if self.per:
            given += f", {'stop, more' if free else '0u, 0'}, {int(self.aligned)}"

        def call(name: str, *args: str) -> str:
            return f"st = P_{kind}_set_{name}({', '.join(('w', '&set', *args))});"

        held = " if (st != P_OK) return st;"
        following = f"{{ {call('next')}{held} }}\n"
        return (
            f"  if (many) {{\n    {call('begin', given)}\n   {held}\n    win->end = ws.end;\n  }}\n"
            "  for (i = 0; i < v->n; i++) {\n"
            + (f"    if (P_RARE(more && set.more && i == set.stop)) {following}" if free else "")
            + _indent(self._enc_member(c.element, "v->v[i]"))
            + f"    if (many) {{ {call('put')}{held} }}\n  }}\n"
            + (f"  if (P_RARE(more && set.more)) {following}" if free else "")
            + f"  if (many) {{\n    {call('end')}\n   {held}\n    win->end = ws.end;\n  }}\n"
        )

    def _dec_seqof(self, c: CType) -> str:
        ends = self._ends(c)
        if c.counted and not isinstance(self.rule, ByteRule):
            return self._seqof_count(
                c, "v->n", {x: self._nulls(c, x or "0") for x in ("", "0", "1")}
            )
        elem = self._ctype_decl(c.element)
        out = ["  size_t i;\n"]
        if isinstance(self.rule, ByteRule):
            # The count is not on the wire: a vector gives its length in OCTETS. When every
            # element has one size the count is a division and the array is allocated once,
            # exactly. Otherwise the array starts at four slots and doubles as the elements
            # decode -- IN PLACE while it is still the arena's last allocation (its elements
            # allocated nothing), moved to a fresh one only when they did. It used to move at
            # every doubling, abandoning each outgrown copy, so a long vector took about four
            # times its own size and ran out of arena well before the arena was full.
            #
            # This is the time-optimal spelling, and the arena it reserves is more than the
            # structs need: the capacity a short vector leaves unused stays reserved, since
            # giving it back costs a compare and a store per vector -- 4-10% of the whole
            # decode's instructions on these envelopes, by callgrind -- and counting the
            # elements first (one pass over each vector before decoding it) sizes every array
            # exactly but measured 1.5-1.8x the decode's time. V1.1.1 has no count to size
            # an array by; the study reports both the arena this decoder reserves and what the
            # same structs need (`docs/research/BCIR_ITS_ASN1_BINARY_STUDY.md` §5). The
            # elements read through `sub`, a reader over exactly the vector's octets, so no
            # element can run past the vector.
            if self._min_bits(c.element) == 0:
                raise Asn1Error(
                    f"cgen: {c.cname}'s element can encode in zero octets, so {self.rname} "
                    f"cannot count its vector; this compiler refuses it"
                )
            size = self._byte_size(c.element)
            out.append(
                "  {\n    uint64_t body_len;\n    P_br sub;\n"
                "    st = P_get_intx(r, &body_len);\n    if (st != P_OK) return st;\n"
                "    if (body_len > (uint64_t)(r->end - r->p)) return P_E_TRUNC;\n"
                "    sub.p = r->p; sub.end = r->p + (size_t)body_len;\n"
            )
            if size is not None:
                out.append(
                    f"    size_t n;\n    if (body_len % {size}u != 0u) return P_E_MALFORMED;\n"
                    f"    n = (size_t)(body_len / {size}u);\n"
                )
                # the SIZE bounds, on the count, before anything is allocated for it
                out.append(_indent(self._held_to(ends, "n", "P_E_MALFORMED")))
                out.append(
                    "    v->n = n;\n    v->v = NULL;\n    if (n) {\n"
                    f"      v->v = ({elem} *)P_alloc(a, n, sizeof({elem}), _Alignof({elem}));\n"
                    "      if (v->v == NULL) return P_E_LIMIT;\n    }\n"
                    "    for (i = 0; i < n; i++) {\n"
                    "      P_br *r = &sub; /* the element reads the vector, not past it */\n"
                    + _indent(_indent(self._in_sub_member(c.element, "v->v[i]")))
                    + "    }\n    r->p = sub.end;\n  }\n"
                )
                return "".join(out)
            # The array is the arena's last allocation exactly when its end is the arena's fill;
            # the test reads only what the loop already holds, so the loop is unchanged by it.
            out.append(
                "    {\n      size_t cap = 4u;\n"
                f"      {elem} *items = ({elem} *)P_alloc(a, cap, sizeof({elem}), "
                f"_Alignof({elem}));\n"
                "      if (items == NULL) return P_E_LIMIT;\n"
                "      v->n = 0u;\n"
                "      while (sub.p != sub.end) {\n"
                "        if (v->n == cap) {\n"
                "          if ((uint8_t *)(items + cap) == a->base + a->used &&\n"
                f"              (a->cap - a->used) / sizeof({elem}) >= cap) {{\n"
                f"            a->used += cap * sizeof({elem}); /* in place */\n"
                "          } else {\n"
                f"            {elem} *grown = ({elem} *)P_alloc(a, 2u * cap, sizeof({elem}), "
                f"_Alignof({elem}));\n"
                "            if (grown == NULL) return P_E_LIMIT;\n"
                f"            memcpy(grown, items, cap * sizeof({elem}));\n"
                "            items = grown;\n          }\n"
                "          cap *= 2u;\n        }\n"
                "        {\n          P_br *r = &sub; /* the element reads the vector, not past it */\n"
                + _indent(_indent(_indent(_indent(self._in_sub_member(c.element, "items[v->n]")))))
                + "        }\n        v->n++;\n      }\n"
                "      v->v = items;\n    }\n"
                "    r->p = sub.end;\n  }\n"
            )
            out.append(self._held_to(ends, "v->n", "P_E_MALFORMED") + "  (void)i;\n")
            return "".join(out)
        free = self._free_count(c)
        room = (
            f"  v->v = NULL;\n  if (v->n) {{\n"
            f"    v->v = ({elem} *)P_alloc(a, v->n, sizeof({elem}), _Alignof({elem}));\n"
            f"    if (v->v == NULL) return P_E_LIMIT;\n  }}\n"
        )
        # A root of 16K elements or more below 64K has a constrained length, so there a count says
        # nothing of fragments, and a flag does.
        _low, high, ext = self._count_bounds(c)
        flag = free and ext and high is not None and high >= 16384
        begin = {x: self._first_piece(c, elem, x or "0", flag) for x in ("", "0", "1") if free}
        if flag:
            out.append("  int parts = 0;\n")
        out.append(self._seqof_count(c, "v->n", begin, room))

        def every_piece(elements: str, begin: str = "  i = 0;\n", on: str = "i = {i};") -> str:
            """`elements` over the one array, or as each fragment comes: `begin` sets where they
            start, and `on` where they go on from, the element {i}."""
            if not free:
                return "".join(out) + elements
            return (
                "".join(out)
                + begin
                + "  for (;;) {\n"
                + _indent(elements)
                + f"    if (P_RARE({'parts' if flag else 'v->n >= 16384u'})) {{\n"
                + _indent(_indent(_indent(self._next_piece(c, elem, on))))
                + "    }\n    break;\n  }\n"
            )

        first = "" if free else "i = 0"
        if self._group_shape(c) is not None:
            if not free:
                return every_piece(self._grouped_ints(c, "v->v", "v->n"))
            out.insert(0, f"  {elem} *items;\n  size_t many;\n")
            return every_piece(
                self._grouped_ints(c, "items", "many"),
                "  items = v->v;\n  many = v->n;\n",
                "items = v->v + {i};\n  many = v->n - {i};",
            )
        if not c.setof:
            return every_piece(
                f"  for ({first}; i < v->n; i++) {{\n"
                + _indent(self._dec_member(c.element, "v->v[i]"))
                + "  }\n"
            )
        # A canonical SET OF is in one order (X.696 31.8, CANONICAL-PER): an element sorting below
        # the one before it is a second spelling of the set, refused as the oracle does. A fragment's
        # first follows the last before it (X.691 22.1); the first of all sorts at or above no octets,
        # so it needs no test of its own.
        decoded = _indent(_indent(_indent(self._dec_member(c.element, "v->v[i]"))))
        test = "" if free else "i > 0u && "
        if self.rule == COER:
            out.insert(0, "  const uint8_t *prev = NULL;\n  size_t prev_len = 0u;\n")
            return every_piece(
                f"  for ({first}; i < v->n; i++) {{\n"
                "    {\n      const uint8_t *at = r->p;\n      size_t here;\n"
                + decoded
                + "      here = (size_t)(r->p - at);\n"
                f"      if ({test}P_cmp_padded(at, here, prev, prev_len) < 0) return P_E_MALFORMED;\n"
                "      prev = at;\n      prev_len = here;\n    }\n  }\n"
            )
        # Aligned PER orders the elements by encodings of their own, each from an octet boundary
        # (11.1): the reader marks where an element's first padding begins, and hands it on to an
        # element around this one that has had none.
        marks = self.marks
        out.insert(0, "  P_elem prev = {0u, SIZE_MAX, 0u};\n")
        return every_piece(
            f"  for ({first}; i < v->n; i++) {{\n"
            "    {\n      P_elem e;\n"
            + ("      const size_t outer = r->mark;\n      r->mark = SIZE_MAX;\n" if marks else "")
            + "      e.at = r->pos;\n"
            + decoded
            + f"      e.first = {'r->mark' if marks else 'SIZE_MAX'};\n      e.end = r->pos;\n"
            f"      if ({self._second(f'{test}P_cmp_own(r->base, &e, &prev) < 0')}) return P_E_MALFORMED;\n"
            "      prev = e;\n"
            + ("      if (outer != SIZE_MAX) r->mark = outer;\n" if marks else "")
            + "    }\n  }\n"
        )

    def _list_of(self, c: CType, elem: str) -> str:
        """The constants of `c` a fragmented list is read with (`P_list_of`): its element's size,
        alignment and fewest bits, and its SIZE's root."""
        from .per import _size_root

        (low, high), ext = _size_root(c.asn1), self._count_bounds(c)[2]
        held = self.__dict__.setdefault("_list_kinds", {})
        name = self.fn("dec", c, "of")
        held[name] = (
            f"static const P_list_of {name} = {{sizeof({elem}), _Alignof({elem}), "
            f"{self._min_bits(c.element)}u, {low}u, "
            f"{'SIZE_MAX' if high is None else f'{high}u'}, {int(ext)}}};"
        )
        return name

    def _nulls(self, c: CType, outside: str) -> str:
        """The fragments of a list of NULLs, all of them (`P_list_nulls`)."""
        if not self._free_count(c):
            return ""
        of = self._list_of(c, "uint8_t")
        return self._sync_call(
            f"P_list_nulls({{cur}}, &{of}, {outside}, &v->n)", "dec"
        ) + self._past_type(c, "v->n")

    def _past_type(self, c: CType, n: str) -> str:
        """The whole count of a list that came in fragments, held to `_ends` where its SIZE has a marker: the library
        holds it to the root alone (`P_list_more`)."""
        return self._held_to(self._ends(c), n, "P_E_MALFORMED") if self._count_bounds(c)[2] else ""

    def _first_piece(self, c: CType, elem: str, outside: str, flag: bool) -> str:
        """The first of a list's fragments (11.9.3.8), its elements to be read (`P_list_first`)."""
        items, n = self.t(), self.t()
        call = f"P_list_first({{cur}}, a, &{self._list_of(c, elem)}, {outside}, &{items}, &{n})"
        return (
            f"{{\n  uint8_t *{items} = NULL;\n  size_t {n} = 0u;\n"
            + self._sync_call(call, "dec")
            + f"  v->v = ({elem} *)(void *){items};\n  v->n = {n};\n"
            + ("  parts = 1;\n" if flag else "")
            + "}\n"
        )

    def _next_piece(self, c: CType, elem: str, on: str) -> str:
        """A step of a list in fragments, its elements up to `v->n` read: the next length's, from
        the element `on` names, or P_DONE where the last's were. Through locals, so the loop's stay
        out of memory."""
        items, n, i = (self.t() for _ in range(3))
        back = [f"  rin->{f} = rs.{f};\n" for f in self._mutable("dec")]
        load = [f"  rs.{f} = rin->{f};\n" for f in self._mutable("dec")]
        return (
            f"uint8_t *{items} = (uint8_t *)v->v;\nsize_t {n} = v->n, {i} = 0u;\n"
            + "".join(line[2:] for line in back)
            + f"st = P_list_more(rin, a, &{self._list_of(c, elem)}, &{items}, &{n}, &{i});\n"
            + "".join(line[2:] for line in load)
            + "if (st == P_OK) {\n"
            f"  v->v = ({elem} *)(void *){items};\n  v->n = {n};\n  {on.format(i=i)}\n  continue;\n}}\n"
            "if (st != P_DONE) return st;\nst = P_OK;\n"
            + self._past_type(c, "v->n").replace("  if", "if", 1)
        )

    def _pieces(self, c: CType, n: str, chunk: str, piece: str) -> str:
        """Every fragment of a list (11.9.3.8), `piece`'s code run for each: `chunk` elements after
        the `n` before them, each count held to the SIZE and to the input left before `piece` sees
        it. The whole count is left in `n`, held to the SIZE when the last length has come."""
        low, high = self._ends(c)
        n1, l1, s1 = (self.t() for _ in range(3))
        checks = ""
        # 20.4: a count in the root after the bit is a second spelling of it, and one outside it
        # without the bit no value.
        if self._count_bounds(c)[2]:
            inside = self._inside_root(c, f"({n} + {chunk})")
            checks = f"  if (last && (outside != 0) == ({inside})) return P_E_MALFORMED;\n"
        if high is not None:
            checks += f"  if ({chunk} > {high}u - {n}) return P_E_MALFORMED;\n"
        if low > 16384:
            checks += f"  if (last && {n} + {chunk} < {low}u) return P_E_MALFORMED;\n"
        if self._min_bits(c.element):
            checks += f"  if ({chunk} > r->len - r->pos) return P_E_TRUNC;\n"
        else:
            checks += self._claim(chunk)
        return (
            f"  size_t {n} = 0u, {chunk};\n  int last = 0, small = 0;\n  while (!last) {{\n"
            # the length through locals of its own: the loop's stay out of memory
            f"    {{\n      size_t {n1} = 0u;\n      int {l1} = 0, {s1} = small;\n"
            + _indent(_indent(self._sync_call(f"P_get_frag({{cur}}, &{n1}, &{l1}, &{s1})", "dec")))
            + f"      {chunk} = {n1};\n      last = {l1};\n      small = {s1};\n    }}\n"
            + _indent(checks + piece)
            + f"    {n} += {chunk};\n  }}\n"
        )

    def _group_shape(self, c: CType):
        """IF-5c's proof that SEQUENCE OF `c`'s elements are one fixed-width field each, read as
        a run: `("oer", octets, signed)` for a COER integer word (X.696 10.3, 10.4), `("per",
        bits, low, span)` for a PER constrained whole number in a bit-field (X.691 13.2.6,
        11.5.7.1 -- APER's below 256 values only, its wider forms being octet-aligned). None
        where the schema proves no such width -- an extensible constraint, a bound missing, a
        SET OF (whose order a run would not check), a byte rule -- and the per-element path
        runs, as it always did."""
        from .oer import _integer_form
        from .per import _value_bounds

        m = c.element
        k = m.kind
        if c.setof or m.pointer or m.recursive or k.kind != "int":
            return None
        if self.rule == COER:
            width, signed = _integer_form(k.asn1)
            return None if width is None else ("oer", width, signed)
        if not self.per:
            return None
        (low, high), ext = _value_bounds(k.asn1)
        if ext or low is None or high is None or high == low:
            return None
        span = high - low
        if span.bit_length() > 57 or (self.aligned and span + 1 > 255):
            return None
        return ("per", span.bit_length(), low, span)

    def _grouped_ints(self, c: CType, array: str, count: str) -> str | None:
        """The run `_group_shape` proves, decoded into `array[0..count)`: its length checked
        against the input ONCE, where the per-element path checked each field -- the hoisted
        bound -- then each field read without a test of its own. Under PER a big-endian window
        of 64 bits at the cursor holds (64 - 7) // w whole w-bit fields, which come out by
        shifts, so a load serves several elements (the grouped decode). Every value is held to
        its range exactly as one at a time; a truncation is answered before any field is
        read."""
        shape = self._group_shape(c)
        if shape is None:
            return None
        k = c.element.kind
        if shape[0] == "oer":
            _kind, width, signed = shape
            load = f"P_load_be(q, {width})"
            if signed:
                bits = 8 * width
                load = (
                    f"(int64_t)(({load} ^ ((uint64_t)1 << {bits - 1})) - ((uint64_t)1 << {bits - 1}))"
                    if bits < 64
                    else f"(int64_t){load}"
                )
            return (
                f"  /* IF-5c: {width}-octet words, the run's length checked once */\n"
                f"  if ({count} > (size_t)(r->end - r->p) / {width}u) return P_E_TRUNC;\n"
                f"  {{\n    const uint8_t *q = r->p;\n"
                f"    for (i = 0; i < {count}; i++, q += {width}) {{\n"
                f"      {k.ctype} t = ({k.ctype}){load};\n"
                + _indent(_indent(self._int_check(k, "t", "P_E_MALFORMED")))
                + f"      {array}[i] = t;\n    }}\n    r->p = q;\n  }}\n"
            )
        _kind, w, low, span = shape
        per_window = (64 - 7) // w
        check = "" if span == (1 << w) - 1 else f"        if (t > {span}u) return P_E_MALFORMED;\n"
        return (
            f"  /* IF-5c: {w}-bit fields, {per_window} to a window, the run's length checked once */\n"
            f"  if ({count} > (r->len - r->pos) / {w}u) return P_E_TRUNC;\n"
            f"  {{\n    size_t pos = r->pos;\n"
            f"    for (i = 0; i < {count};) {{\n"
            f"      size_t byte = pos >> 3;\n"
            f"      size_t run = {count} - i < {per_window}u ? {count} - i : {per_window}u;\n"
            f"      uint64_t win = byte + 8u <= r->nbytes ? P_be64(r->base + byte)\n"
            f"                                            : P_window(r->base, r->nbytes, byte);\n"
            f"      win <<= pos & 7u;\n      pos += run * {w}u;\n"
            f"      for (; run > 0u; run--, i++) {{\n"
            f"        uint64_t t = win >> {64 - w}u;\n        win <<= {w}u;\n"
            + check
            + f"        {array}[i] = ({k.ctype})(t + (uint64_t)({_c_int(low)}));\n"
            f"      }}\n    }}\n    r->pos = pos;\n  }}\n"
        )

    def _seqof_count(self, c: CType, n: str, long: "dict | None" = None, then: str = "") -> str:
        """A SEQUENCE OF's count read into `n` (X.696 17.2's quantity, X.691 20.6's length), held
        to the SIZE, and `then` run. A hostile count reserves no arena memory that the input cannot
        fill: elements of at least one bit (PER) or one octet (COER) are held to the input left, and
        those of none, ten of which are a valid encoding of a count of ten, to what one message may
        have of them (`empties`). `long` is what the first header of a list in fragments (11.9.3.8) does
        instead, by the extension bit before it: "0" or "1", or "" where a SIZE has none."""
        from .per import _size_root

        low, high, ext = self._count_bounds(c)
        ever = self._held_to(self._ends(c), n, "P_E_MALFORMED")
        long = long or {}
        if self._min_bits(c.element):
            left = "(size_t)(r->end - r->p)" if self.rule == COER else "r->len - r->pos"
            then = f"  if ({n} > {left}) return P_E_TRUNC;\n" + then
        else:
            then = self._claim(n) + then
        if self.rule == COER:
            t = self.t()
            return (
                f"  {{\n    uint64_t {t};\n    st = P_oer_get_uvar(r, &{t});\n"
                f"    if (st != P_OK) return st;\n"
                f"    if ({t} > (uint64_t)SIZE_MAX) return P_E_LIMIT;\n"
                f"    {n} = (size_t){t};\n  }}\n" + ever + then
            )
        if ext and _no_value(low, high):
            outside = self._list_get_length(n, 0, None, long["1"], ever + then)
            return self._outside_bit("dec") + outside
        if ext:  # 20.4: the bit; a free count outside the root, the root's length inside it
            x = self.t()
            inside = f"  if ({self._inside_root(c, n)}) return P_E_MALFORMED;\n"
            root = self._held_to(_size_root(c.asn1), n, "P_E_MALFORMED")
            return (
                f"  {{\n    uint64_t {x};\n    st = P_get(r, 1u, &{x});\n"
                f"    if (st != P_OK) return st;\n    if ({x}) {{\n"
                + _indent(
                    _indent(self._list_get_length(n, 0, None, long["1"], inside + ever + then))
                )
                + "    } else {\n"
                + _indent(_indent(self._list_get_length(n, low, high, long["0"], root + then)))
                + "    }\n  }\n"
            )
        return self._list_get_length(n, low, high, long.get("", ""), ever + then)

    def _list_get_length(self, n: str, low: int, high, long: str, then: str) -> str:
        """`_list_put_length` read back into `n` and `then` run, or `long` where a fragment's header
        comes first."""
        if high is not None:
            return self._per_get_length(n, low, high) + then
        return (
            f"  st = P_get_ulen(r, &{n});\n  if (P_RARE(st != P_OK)) {{\n"
            "    if (st != P_E_LIMIT) return st;\n"
            + _indent(_indent(long))
            + "  } else {\n"
            + _indent(then)
            + "  }\n"
        )

    # IF-5c: a run of fixed-size fields checked once -------------------------------------------

    def _need(self, n) -> str:
        """An encoder's space test for `n` octets, or nothing inside a run tested as one, or for none."""
        return "" if n == 0 or getattr(self, "_hoisted", False) else f"  P_NEED(w, {n});\n"

    def _have(self, n) -> str:
        """A decoder's truncation test for `n` octets, or nothing inside a run tested as one, or for none."""
        return "" if n == 0 or getattr(self, "_hoisted", False) else f"  P_HAVE(r, {n});\n"

    def _fixed_octets(self, m: CMember):
        """The octets every encoding of member `m` takes under this byte rule -- a BOOLEAN's
        one (COER), a fixed OCTET STRING's size, a fixed-width integer word (X.696 10.3, 10.4;
        the byte rule's width) -- when it is always present; None otherwise."""
        from .oer import _integer_form

        k = m.kind
        if not self.byte or m.optional or m.default or m.pointer or m.addition is not None:
            return None
        if k.kind == "octfix":
            return k.size
        if k.kind == "bool" and self.rule == COER:
            return 1
        if k.kind == "int":
            return _integer_form(k.asn1)[0] if self.rule == COER else _byte_rule_width(k)
        return None

    def _with_runs(self, members, code_of, direction: str) -> list[str]:
        """Each member's code, a run of two or more consecutive fixed-size members preceded by
        ONE test for the run's octets and its members' own tests left out: the bound the schema
        derives proves each access inside the run safe, and nothing is hoisted past a member it
        does not prove (an OPTIONAL one, a variable-size one). A run's truncation, or lack of
        space, is answered before its first field is read or written."""
        out = []
        i = 0
        while i < len(members):
            j, total = i, 0
            while j < len(members) and self._fixed_octets(members[j]) is not None:
                total += self._fixed_octets(members[j])
                j += 1
            if j - i >= 2 and total > 0:
                test = "P_NEED(w" if direction == "enc" else "P_HAVE(r"
                out.append(f"  {test}, {total}u); /* IF-5c: {j - i} fixed fields, one test */\n")
                self._hoisted = True
                try:
                    out += [code_of(m) for m in members[i:j]]
                finally:
                    self._hoisted = False
                i = j
            else:
                out.append(code_of(members[i]))
                i += 1
        return out

    def _in_sub_member(self, m: CMember, lv: str) -> str:
        self._in_sub = True
        try:
            return self._dec_member(m, lv)
        finally:
            self._in_sub = False

    def _byte_size(self, m: CMember):
        """The octets every encoding of `m` takes under the byte rule, or None when it varies --
        a vector of such elements is counted by division, with no pass at all."""
        k = m.kind
        if m.pointer:
            return None  # a recursive reference: no fixed size
        if k.kind == "octfix":
            return k.size
        if k.kind == "enum":
            return 1
        if k.kind == "null":
            return 0
        if k.kind == "int":
            return _byte_rule_width(k)
        if k.kind == "seq":
            sizes = [self._byte_size(x) for x in k.members]
            return None if any(s is None for s in sizes) else sum(sizes)
        return None  # a CHOICE's alternatives and a vector's length vary

    def _min_bits(self, m: CMember) -> int:
        """A lower bound on the bits of any encoding of `m` under this rule, and zero EXACTLY
        when a value of it encodes in no bits at all -- the one fact a count's bound turns
        on, and every value does then, for an encoding of none is how any other begins. UPER has
        several such types: a single-value INTEGER, a one-enumerator ENUMERATED, a one-alternative
        CHOICE of one, a SIZE-fixed count of them (13.2.1, 14.2, 23.4, 20.5)."""
        from .per import _size_bounds, _value_bounds

        k = m.kind
        if m.pointer:
            return self._min_bits(CMember(m.name, k))
        if k.kind == "null":
            return 0
        if k.kind == "octfix":
            return 8 * k.size + (self.per and k.extensible)
        if k.kind in _TIME_KINDS:  # with a year, or with one element, that needs the fewest
            days, clock = (15, 17) if self.per else (40, 24)
            some = 13 if self.per else 24
            return {
                "date": days,
                "time_of_day": clock,
                "date_time": days + clock,
                "duration": some,
            }[k.kind]
        if k.kind == "seq":
            if k.extensible or any(x.optional or x.default for x in k.members):
                return 1 if self.per else 8  # the preamble
            return sum(self._min_bits(x) for x in k.members if not x.optional)
        if k.kind == "bits":
            from .oer import _fixed_size

            fixed = _fixed_size(k.asn1)
            if fixed is not None:
                return fixed if self.per else 8 * ((fixed + 7) // 8)
            return 1 if self.per else 8  # a length determinant
        if k.kind == "str":
            width, fixed, bits, _table, _renumbered = _str_shape(k, self.aligned)
            if fixed is not None and ((not self.per) or fixed < 65536):
                return 8 * fixed * width if (not self.per) else fixed * bits
            return 1 if self.per else 8  # a length determinant
        if not self.per:
            return 8  # octet-aligned: a tag, a type code, a length or the value's own octet
        if k.kind == "int":
            (low, high), ext = _value_bounds(k.asn1)
            return 0 if not ext and low is not None and low == high else 1
        if k.kind == "enum":
            return 0 if len(k.asn1.enumeration) == 1 and not k.extensible else 1
        if k.kind == "choice":
            if len(k.members) == 1 and not k.extensible:
                return self._min_bits(k.members[0])
            return 1
        if k.kind in ("octvar", "seqof"):
            low, high, ext = _size_bounds(k.asn1)
            if not ext and low == high:  # no length on the wire (11.9's bounds: `high` below 64K)
                if k.kind == "octvar":
                    return 8 * low
                return low and low * self._min_bits(k.element)
            return 1
        return 1  # BOOLEAN

    # PER length helpers -----------------------------------------------------------------------

    def _align_if(self, cond: bool, nonzero: str | None = None) -> str:
        """APER's octet alignment before a field (X.691 11.1.4) -- only before a non-empty one
        when `nonzero` names its length, as the oracle aligns only to emit octets."""
        if not (self.aligned and cond):
            return ""
        code = "  st = P_align(w);\n  if (st != P_OK) return st;\n"
        return f"  if ({nonzero}) {{\n{_indent(code)}  }}\n" if nonzero else code

    def _ralign_if(self, cond: bool, nonzero: str | None = None) -> str:
        """`_align_if` read back: the pad bits skipped, a set one refused."""
        if not (self.aligned and cond):
            return ""
        code = "  st = P_ralign(r);\n  if (st != P_OK) return st;\n"
        return f"  if ({nonzero}) {{\n{_indent(code)}  }}\n" if nonzero else code

    def _cnum_put(self, off: str, span: int) -> str:
        """X.691 11.5: the constrained whole number `off` in 0..`span`. UPER's (11.5.6) and APER's
        below 256 values (11.5.7.1) are the bit-field; APER's at 256 one aligned octet, up to
        64K two (11.5.7.2-3), past that a length counting the offset's octets, then they, aligned
        (11.5.7.4) -- `per._encode_constrained`, case for case."""
        if span == 0:
            return ""
        values = span + 1
        bits = span.bit_length()
        put = "P_put64" if bits > 56 else "P_put"
        if not self.aligned or values <= 255:
            return f"  st = {put}(w, (uint64_t)({off}), {bits}u);\n  if (st != P_OK) return st;\n"
        align = "  st = P_align(w);\n  if (st != P_OK) return st;\n"
        if values <= 65536:
            width = 8 if values == 256 else 16
            return (
                align
                + f"  st = P_put(w, (uint64_t)({off}), {width}u);\n  if (st != P_OK) return st;\n"
            )
        most = max(1, (span.bit_length() + 7) // 8)
        o, k = self.t(), self.t()
        return (
            f"  {{\n    uint64_t {o} = (uint64_t)({off});\n    unsigned {k} = P_uoctets({o});\n"
            + _indent(self._cnum_put(f"{k} - 1u", most - 1))
            + _indent(align)
            + f"    st = P_put64(w, {o}, 8u * {k});\n    if (st != P_OK) return st;\n  }}\n"
        )

    def _cnum_get(self, var: str, span: int) -> str:
        """`_cnum_put` read back into `var` (a uint64_t), an offset past `span` refused: a bit
        pattern no conforming encoder writes (11.5.3), and APER's long form in the fewest
        octets (`per._minimal_unsigned`). Only a field with no room for a larger offset needs no
        test: a bit field of 512 values is one, the two octets that APER gives them are not."""
        if span == 0:
            return f"  {var} = 0u;\n"
        values = span + 1
        bits = span.bit_length()
        get = "P_get64" if bits > 57 else "P_get"

        def check(width: int) -> str:
            full = span == (1 << width) - 1
            return "" if full else f"  if ({var} > {span}u) return P_E_MALFORMED;\n"

        if not self.aligned or values <= 255:
            read = f"  st = {get}(r, {bits}u, &{var});\n  if (st != P_OK) return st;\n"
            return read + check(bits)
        align = "  st = P_ralign(r);\n  if (st != P_OK) return st;\n"
        if values <= 65536:
            width = 8 if values == 256 else 16
            return (
                align
                + f"  st = P_get(r, {width}u, &{var});\n  if (st != P_OK) return st;\n"
                + check(width)
            )
        most = (bits + 7) // 8
        k = self.t()
        return (
            f"  {{\n    uint64_t {k};\n"
            + _indent(self._cnum_get(k, most - 1))
            + _indent(align)
            + f"    st = P_get64(r, (unsigned)(8u * ({k} + 1u)), &{var});\n"
            f"    if (st != P_OK) return st;\n"
            f"    if ({k} > 0u && ({var} >> (8u * {k})) == 0u) return P_E_MALFORMED;\n  }}\n"
            + check(8 * most)
        )

    def _per_put_length(self, expr: str, low: int, high: int) -> str:
        """11.9.3.3, 11.9.4.1: a length constrained below 64K, a whole number of its range and
        nothing when the range is one. A free length goes out with its units (`_put_free`)."""
        return "" if high == low else self._cnum_put(f"{expr} - {low}u", high - low)

    def _per_get_length(self, lvalue: str, low: int, high: int) -> str:
        t = self.t()
        if high == low:
            return f"  {lvalue} = {low}u;\n"
        if self.aligned:
            return (
                f"  {{\n    uint64_t {t};\n"
                + _indent(self._cnum_get(t, high - low))
                + f"    {lvalue} = (size_t)({t} + {low}u);\n  }}\n"
            )
        bits = (high - low).bit_length()
        return (
            f"  {{\n    uint64_t {t};\n    st = P_get(r, {bits}u, &{t});\n"
            f"    if (st != P_OK) return st;\n"
            f"    if ({t} > {high - low}u) return P_E_MALFORMED;\n"
            f"    {lvalue} = (size_t)({t} + {low}u);\n  }}\n"
        )

    # members ----------------------------------------------------------------------------------

    def _ctype_decl(self, m: CMember) -> str:
        k = m.kind
        if k.kind in ("seq", "choice", "seqof", "octfix"):
            return f"{self.P}{k.cname}"
        if k.kind in _AS_OCTETS:
            return f"{self.P}octets"
        if k.kind == "bits":
            return f"{self.P}bits"
        if k.kind == "null":
            return "uint8_t"
        return k.ctype

    # the useful time types: the SEQUENCEs of small numbers that X.691 32.1.2 and X.696 29.1 put in their places,
    # as `per_time` and `oer_time` have them -------------------------------------------------------------------

    def _time_call(self, direction: str, k: CType, lv: str) -> str:
        """The time `lv`, by the function of its type, made where the first asks for it."""
        name = self.fn(direction, k)
        if (direction, k.kind) not in self._timed:
            self._timed.add((direction, k.kind))
            self._function(direction, k, name, self._time_body(direction, k))
        arena = ", a" if direction == "dec" else ""
        return self._sync_call(f"{name}({{cur}}, &{lv}{arena}, depth)", direction)

    def _time_body(self, direction: str, k: CType) -> str:
        """The numbers of a DATE or of a TIME-OF-DAY, or a DATE-TIME as the one and then the other, held to the
        calendar and the clock before the first is written and once the last is read."""
        if k.kind == "date_time":
            parts = (("date", Universal.DATE), ("time", Universal.TIME_OF_DAY))
            return "".join(
                self._time_call(direction, self.m._time(Primitive(universal, name)), f"v->{name}")
                for name, universal in parts
            )
        if k.kind == "duration":
            return getattr(self, f"_{direction}_duration")()
        status = "P_E_VALUE" if direction == "enc" else "P_E_MALFORMED"
        held = f"  if (!P_{k.kind}_ok(v)) return {status};\n"
        out = []
        number = getattr(self, f"_{direction}_prim_{self._family()}")
        for part in self._time_types()[k.asn1.universal].components:
            if part.name == "year":
                out.append(getattr(self, f"_{direction}_year")(part.type))
            else:
                out.append(number(CType("int", part.type, ctype="uint8_t"), f"v->{part.name}"))
        return held + "".join(out) if direction == "enc" else "".join(out) + held

    def _enc_duration(self) -> str:
        """A DURATION as the SEQUENCE of X.691 32.6.1 or of X.696 29.4.1: which elements it has and whether the last
        has a fraction, then their numbers, and of a fraction how many digits there are and which."""
        *elements, (_name, _there, fraction) = parts = self._duration_parts()
        out = [
            "  P_duration held;\n  st = P_duration_held(v, &held);\n  if (st != P_OK) return st;\n  v = &held;\n",
            self._put_bits([f"({there} ? 1u : 0u)" for _name, there, _numbers in parts]),
        ]
        number = getattr(self, f"_enc_prim_{self._family()}")
        for _name, there, numbers in parts:
            code = "".join(number(kind, f"v->{field}") for field, kind in numbers)
            out.append(f"  if ({there}) {{\n{_indent(code)}  }}\n")
        return "".join(out)

    def _dec_duration(self) -> str:
        """`_enc_duration` read back: what is a DURATION, with no zero element but the last."""
        parts = self._duration_parts()
        targets = [f"v->has_{name}" for name, _there, _numbers in parts[:-1]] + ["part"]
        out = [
            "  P_duration held;\n  uint8_t part = 0u;\n  memset(v, 0, sizeof *v);\n",
            self._get_bits(targets),
        ]
        number = getattr(self, f"_dec_prim_{self._family()}")
        for target, (_name, _there, numbers) in zip(targets, parts):
            code = "".join(number(kind, f"v->{field}") for field, kind in numbers)
            if target == "part":
                code += "  if (v->number_of_digits == 0u) return P_E_MALFORMED;\n"
            out.append(f"  if ({target}) {{\n{_indent(code)}  }}\n")
        if self.per:
            numbers = " | ".join(
                f"v->{field}" for _n, _t, fields in parts for field, _kind in fields
            )
            out.append(
                f"  if (({numbers}) > (uint64_t)INT64_MAX) return P_E_MALFORMED; /* one is negative */\n"
            )
        return "".join(out) + (
            "  st = P_duration_held(v, &held);\n  if (st != P_OK) return st == P_E_VALUE ? P_E_MALFORMED : st;\n"
            "  if (!P_duration_is(&held, v)) return P_E_MALFORMED;\n"
        )

    def _duration_parts(self) -> list[tuple[str, str, list]]:
        """The components of that SEQUENCE: the name of each, whether it is there, and its numbers, each as its field
        in the struct and its type."""
        out = []
        for part in self._time_types()[Universal.DURATION].components:
            numbers = [part] if isinstance(part.type, Primitive) else part.type.components
            there = f"v->has_{part.name}" if numbers[0] is part else "v->number_of_digits != 0u"
            fields = [(_c_ident(n.name), CType("int", n.type, ctype="uint64_t")) for n in numbers]
            out.append((part.name, there, fields))
        return out

    def _time_types(self) -> dict:
        """What this rule has in the place of each time type."""
        from .oer_time import OER_TIMES
        from .per_time import PER_TIMES

        return (PER_TIMES if self.per else OER_TIMES).types

    def _enc_year(self, kind) -> str:
        """A DATE's year: a whole number (X.696 29.2.3), and in PER one of the alternatives of X.691 32.2.3, the
        first that has it."""
        if not self.per:
            return "  st = P_oer_put_svar(w, (int64_t)v->year);\n  if (st != P_OK) return st;\n"
        each = []
        for at, (low, high) in enumerate(_year_ranges(kind)):
            code = self._index_put(f"{at}u", len(kind.alternatives), False)
            code += self._per_int_root("v->year", low, high)
            test = "" if low is None else f"if (v->year >= {low}u && v->year <= {high}u) "
            each.append(f"{test}{{\n{_indent(code)}  }}")
        return "  " + " else ".join(each) + "\n"

    def _dec_year(self, kind) -> str:
        """`_enc_year` read back: a year of four digits, and in PER in the alternative that has it."""
        t = self.t()
        whole = "P_get_svar" if self.per else "P_oer_get_svar"
        ranges = _year_ranges(kind) if self.per else []
        near = [ends for ends in ranges if ends[0] is not None]
        others = f"{t} < 0 || {t} > 9999"
        if near:  # they are next to each other
            others += f" || ({t} >= {min(low for low, _ in near)} && {t} <= {max(high for _, high in near)})"
        # A number that no C integer holds is no year either.
        rest = (
            f"  {{\n    int64_t {t};\n    st = {whole}(r, &{t});\n"
            f"    if (st != P_OK) return st == P_E_LIMIT ? P_E_MALFORMED : st;\n"
            f"    if ({others}) return P_E_MALFORMED;\n    v->year = (uint16_t){t};\n  }}\n"
        )
        if not self.per:
            return rest
        i = self.t()
        out = f"  {{\n    uint64_t {i} = 0u;\n" + _indent(self._index_get(i, len(ranges))) + "    "
        for at, (low, high) in enumerate(ranges):
            if low is None:
                out += f"{{\n{_indent(_indent(rest))}    }}\n  }}\n"
            else:
                year = CType("int", None, ctype="uint16_t")
                code = self._per_int_root_dec(year, "v->year", low, high)
                out += f"if ({i} == {at}u) {{\n{_indent(_indent(code))}    }} else "
        return out

    def _enc_member(self, m: CMember, lv: str) -> str:
        k = m.kind
        if m.pointer:
            # A caller's value can be cyclic (a certificate whose signer points back at it), so
            # the encoder bounds the recursion exactly as the decoder does.
            return (
                f"  if ({lv} == NULL) return P_E_VALUE;\n"
                f"  if (depth >= P_MAX_DEPTH) return P_E_LIMIT;\n"
                + self._sync_call(f"{self.fn('enc', k)}({{cur}}, {lv}, depth + 1u)", "enc")
            )
        if k.kind in ("seq", "choice", "seqof"):
            if m.recursive:
                return "  if (depth >= P_MAX_DEPTH) return P_E_LIMIT;\n" + self._sync_call(
                    f"{self.fn('enc', k)}({{cur}}, &{lv}, depth + 1u)", "enc"
                )
            return self._sync_call(f"{self.fn('enc', k)}({{cur}}, &{lv}, depth)", "enc")
        return getattr(self, f"_enc_prim_{self._family()}")(k, lv)

    def _dec_member(self, m: CMember, lv: str) -> str:
        k = m.kind
        if m.pointer:
            T = f"{self.P}{k.cname}"
            return (
                f"  if (depth >= P_MAX_DEPTH) return P_E_LIMIT;\n"
                f"  {lv} = ({T} *)P_alloc(a, 1u, sizeof({T}), _Alignof({T}));\n"
                f"  if ({lv} == NULL) return P_E_LIMIT;\n"
                + self._sync_call(f"{self.fn('dec', k)}({{cur}}, {lv}, a, depth + 1u)", "dec")
            )
        if k.kind in ("seq", "choice", "seqof"):
            if m.recursive:
                return "  if (depth >= P_MAX_DEPTH) return P_E_LIMIT;\n" + self._sync_call(
                    f"{self.fn('dec', k)}({{cur}}, &{lv}, a, depth + 1u)", "dec"
                )
            return self._sync_call(f"{self.fn('dec', k)}({{cur}}, &{lv}, a, depth)", "dec")
        return getattr(self, f"_dec_prim_{self._family()}")(k, lv)

    def _family(self) -> str:
        if self.rule == COER:
            return "coer"
        if self.per:
            return "uper"  # APER: UPER's emitters, `self.aligned` where the two differ
        return "byte"

    # primitives: COER -------------------------------------------------------------------------

    def _enc_prim_coer(self, k: CType, lv: str) -> str:
        from .oer import _fixed_size, _integer_form

        if k.kind == "null":
            return ""
        if k.kind == "bits":  # X.696 13
            if k.asn1.named_bits and lv not in self._settled:
                return self._settle(k, lv, self._enc_prim_coer, _oer_sizes(k))
            out = self._size_check(k, lv, "P_E_VALUE") + self._bits_check(lv)
            fixed = _fixed_size(k.asn1)
            if fixed is not None:  # 13.1: the bits padded to an octet, nothing else
                nb = (fixed + 7) // 8
                if nb == 0:  # SIZE (0): no octets at all
                    return out + f"  if ({lv}.n != 0u) return P_E_VALUE;\n"
                return out + (
                    f"  if ({lv}.n != {fixed}u) return P_E_VALUE;\n  P_NEED(w, {nb}u);\n"
                    f"  {self._bits_copy(lv, f'{nb}u')};\n  w->p += {nb}u;\n"
                )
            t = self.t()
            return out + (  # 13.2: a length, the unused-bit count, the bits
                f"  {{\n    size_t {t} = ({lv}.n >> 3) + (({lv}.n & 7u) != 0u);\n"
                f"    st = P_oer_put_len(w, {t} + 1u);\n    if (st != P_OK) return st;\n"
                f"    P_NEED(w, {t} + 1u);\n    *w->p++ = (uint8_t)((8u - ({lv}.n & 7u)) & 7u);\n"
                f"    {self._bits_copy(lv, t)};\n    w->p += {t};\n  }}\n"
            )
        if k.kind in ("str", "time"):  # X.696 27 (and 25 via VisibleString for the times)
            width, fixed, *_ = _str_shape(k) if k.kind == "str" else (1, None)
            check = (
                self._str_held(k, lv, "P_E_VALUE", fixed is not None)
                if k.kind == "str"
                else _time_check(k, lv, "P_E_VALUE")
            )
            out = f"  if ({lv}.n != 0u && {lv}.p == NULL) return P_E_VALUE;\n" + check
            if fixed is not None:  # 27.2: a fixed known-multiplier string has no length
                n = fixed * width
                out += f"  if ({lv}.n != {n}u) return P_E_VALUE;\n"
                return out + (
                    f"  P_NEED(w, {n}u);\n  if ({lv}.n) memcpy(w->p, {lv}.p, {lv}.n);\n"
                    f"  w->p += {lv}.n;\n"
                    if n
                    else ""
                )
            return out + (
                f"  st = P_oer_put_len(w, {lv}.n);\n  if (st != P_OK) return st;\n"
                f"  P_NEED(w, {lv}.n);\n  if ({lv}.n) memcpy(w->p, {lv}.p, {lv}.n);\n"
                f"  w->p += {lv}.n;\n"
            )
        if k.kind == "oid":  # X.696 21 to 24: a length, then X.690's contents octets
            return (
                _oid_check(k, lv, "P_E_VALUE")
                + f"  st = P_oer_put_len(w, {lv}.n);\n  if (st != P_OK) return st;\n"
                + f"  P_NEED(w, {lv}.n);\n  if ({lv}.n) memcpy(w->p, {lv}.p, {lv}.n);\n"
                + f"  w->p += {lv}.n;\n"
            )
        if k.kind in _TIME_KINDS:  # X.696 29
            return self._time_call("enc", k, lv)
        if k.kind == "real":  # X.696 12.2, 12.3: IEEE 754 binary32 or binary64, network order
            t = self.t()
            bits = "uint32_t" if k.size == 4 else "uint64_t"
            one = f"    if ({lv} != {lv}) {t} = {_NAN_BITS[k.size]};\n" if k.has_nan else ""
            return (
                f"  if (!P_real_ok((double){lv}, {k.bounds})) return P_E_VALUE;\n"
                + self._need(k.size)
                + f"  {{\n    {bits} {t};\n    memcpy(&{t}, &{lv}, {k.size}u);\n"
                + one
                + f"    P_store_be(w->p, {t}, {k.size}u);\n    w->p += {k.size};\n  }}\n"
            )
        if k.kind == "bool":
            return self._need(1) + f"  *w->p++ = {lv} ? 0xFFu : 0x00u;\n"
        if k.kind == "enum":
            # 11.3/11.4: an enumerator's NUMBER, one octet for 0..127, else a count octet (top
            # bit set) and the number SIGNED in the fewest octets. An extensible type also carries
            # a number its root does not name -- one a newer version added -- since the number
            # itself is on the wire (unlike PER, whose extension index needs the list).
            check = (
                self._later_item(k, lv, "P_E_VALUE") if k.extensible else self._enum_check(k, lv)
            )
            signed = k.ctype == "int64_t"
            low = f"{lv} >= 0 && {lv} < 128" if signed else f"{lv} < 128u"
            value = f"(int64_t){lv}"
            return check + (
                f"  if ({low}) {{\n    P_NEED(w, 1);\n    *w->p++ = (uint8_t){lv};\n  }} else {{\n"
                f"    unsigned k = P_soctets({value});\n    P_NEED(w, 1u + k);\n"
                f"    *w->p++ = (uint8_t)(0x80u | k);\n"
                f"    P_store_be(w->p, (uint64_t){value}, k);\n    w->p += k;\n  }}\n"
            )
        if k.kind == "octfix":
            return self._need(k.size) + f"  memcpy(w->p, {lv}.b, {k.size});\n  w->p += {k.size};\n"
        if k.kind == "octvar":
            return (
                self._size_check(k, lv, "P_E_VALUE")
                + f"  if ({lv}.n != 0u && {lv}.p == NULL) return P_E_VALUE;\n"
                + f"  st = P_oer_put_len(w, {lv}.n);\n  if (st != P_OK) return st;\n"
                + f"  P_NEED(w, {lv}.n);\n  if ({lv}.n) memcpy(w->p, {lv}.p, {lv}.n);\n"
                + f"  w->p += {lv}.n;\n"
            )
        if k.kind == "bigint":  # X.696 10.4 e): a length, then the two's complement octets
            return (
                f"  if (!P_int_minimal({lv}.p, {lv}.n)) return P_E_VALUE;\n"
                f"  st = P_oer_put_len(w, {lv}.n);\n  if (st != P_OK) return st;\n"
                f"  P_NEED(w, {lv}.n);\n  memcpy(w->p, {lv}.p, {lv}.n);\n  w->p += {lv}.n;\n"
            )
        if k.kind == "bigreal":  # X.696 12.4: a length, then the contents octets
            return (
                f"  if ({self._number(k, lv)} != P_OK) return P_E_VALUE;\n"
                f"  st = P_oer_put_len(w, {lv}.n);\n  if (st != P_OK) return st;\n"
                f"  P_NEED(w, {lv}.n);\n  if ({lv}.n) memcpy(w->p, {lv}.p, {lv}.n);\n"
                f"  w->p += {lv}.n;\n"
            )
        if k.kind == "int":
            width, signed = _integer_form(k.asn1)
            check = self._int_check(k, lv)
            if width is not None:
                return (
                    check
                    + self._need(width)
                    + f"  P_store_be(w->p, (uint64_t){lv}, {width});\n  w->p += {width};\n"
                )
            if signed:
                return (
                    check
                    + f"  st = P_oer_put_svar(w, (int64_t){lv});\n  if (st != P_OK) return st;\n"
                )
            return (
                check + f"  st = P_oer_put_uvar(w, (uint64_t){lv});\n  if (st != P_OK) return st;\n"
            )
        raise Asn1Error(f"cgen: no COER encoding for {k.kind}")  # pragma: no cover

    def _dec_prim_coer(self, k: CType, lv: str) -> str:
        from .oer import _fixed_size, _integer_form

        t = self.t()
        if k.kind == "null":
            return ""
        if k.kind == "bits":  # zero copy; CANONICAL-OER reads no set padding bit (X.696 13)
            fixed = _fixed_size(k.asn1)
            if fixed is not None:
                nb, unused = (fixed + 7) // 8, -fixed % 8
                if nb == 0:  # SIZE (0): no octets at all
                    return f"  {lv}.p = r->p;\n  {lv}.n = 0u;\n"
                pad = (
                    f"  if (r->p[{nb - 1}] & {(1 << unused) - 1}u) return P_E_MALFORMED;\n"
                    if unused
                    else ""
                )
                return (
                    f"  P_HAVE(r, {nb}u);\n"
                    + pad
                    + f"  {lv}.p = r->p;\n  {lv}.n = {fixed}u;\n  r->p += {nb}u;\n"
                )
            return (
                f"  {{\n    size_t {t};\n    st = P_oer_get_len(r, &{t});\n"
                f"    if (st != P_OK) return st;\n    P_HAVE(r, {t});\n"
                f"    if ({t} == 0u || r->p[0] > 7u || ({t} == 1u && r->p[0] != 0u))\n"
                f"      return P_E_MALFORMED;\n"
                f"    if (r->p[{t} - 1u] & ((1u << r->p[0]) - 1u)) return P_E_MALFORMED;\n"
                f"    if ({t} - 1u > (SIZE_MAX - 7u) / 8u) return P_E_LIMIT;\n"
                f"    {lv}.n = ({t} - 1u) * 8u - r->p[0];\n    {lv}.p = r->p + 1;\n"
                f"    r->p += {t};\n  }}\n"
                + self._size_check(k, lv, "P_E_MALFORMED")
                + self._settled_check(k, lv, _oer_sizes(k))
            )
        if k.kind in ("str", "time"):  # zero copy, checked as the oracle's decode_string reads it
            width, fixed, *_ = _str_shape(k) if k.kind == "str" else (1, None)
            check = (
                self._str_held(k, lv, "P_E_MALFORMED", fixed is not None)
                if k.kind == "str"
                else _time_check(k, lv, "P_E_MALFORMED")
            )
            if fixed is not None:
                n = fixed * width
                have = f"  P_HAVE(r, {n}u);\n" if n else ""
                return have + f"  {lv}.p = r->p;\n  {lv}.n = {n}u;\n  r->p += {n}u;\n" + check
            return (
                f"  st = P_oer_get_len(r, &{lv}.n);\n  if (st != P_OK) return st;\n"
                f"  P_HAVE(r, {lv}.n);\n  {lv}.p = r->p;\n  r->p += {lv}.n;\n" + check
            )
        if k.kind == "oid":  # zero copy: the slice points into the input, once it is checked
            return (
                f"  st = P_oer_get_len(r, &{lv}.n);\n  if (st != P_OK) return st;\n"
                f"  P_HAVE(r, {lv}.n);\n  {lv}.p = r->p;\n  r->p += {lv}.n;\n"
                + _oid_check(k, lv, "P_E_MALFORMED")
            )
        if k.kind in _TIME_KINDS:  # X.696 29
            return self._time_call("dec", k, lv)
        if k.kind == "real":  # X.696 12.2, 12.3; 31.1: canonical, so NOT-A-NUMBER has one spelling
            u = self.t()
            bits = "uint32_t" if k.size == 4 else "uint64_t"
            one = (
                f"    if ({lv} != {lv} && {u} != {_NAN_BITS[k.size]}) return P_E_MALFORMED;\n"
                if k.has_nan
                else ""
            )
            return (
                self._have(k.size)
                + f"  {{\n    {bits} {u} = ({bits})P_load_be(r->p, {k.size}u);\n"
                + f"    memcpy(&{lv}, &{u}, {k.size}u);\n    r->p += {k.size};\n{one}  }}\n"
                + f"  if (!P_real_ok((double){lv}, {k.bounds})) return P_E_MALFORMED;\n"
            )
        if k.kind == "bool":
            return (
                self._have(1) + f"  if (r->p[0] != 0x00u && r->p[0] != 0xFFu) "
                f"return P_E_MALFORMED;\n  {lv} = r->p[0] ? 1u : 0u;\n  r->p++;\n"
            )
        if k.kind == "enum":
            # 11.3 and 11.4, as the oracle reads them: a short form, or a long one carrying a
            # number the short form cannot (31: a long 0..127 is its second spelling) in the
            # fewest octets; a number past this C type is past what this codec carries.
            check = self._later_item(k, lv, "P_E_LIMIT")
            if not k.extensible:
                check = self._enum_check(k, lv, "P_E_MALFORMED")
            signed = k.ctype == "int64_t"
            fits = (
                ""
                if signed
                else f"    if ({t} < 0 || {t} > (int64_t)UINT32_MAX) return P_E_LIMIT;\n"
            )
            return (
                f"  P_HAVE(r, 1);\n  if ((r->p[0] & 0x80u) == 0u) {{\n    {lv} = r->p[0];\n"
                f"    r->p++;\n  }} else {{\n    unsigned k = r->p[0] & 0x7Fu;\n    int64_t {t};\n"
                f"    if (k == 0u) return P_E_MALFORMED;\n    if (k > 8u) return P_E_LIMIT;\n"
                f"    P_HAVE(r, 1u + k);\n"
                f"    {t} = (int64_t)(P_load_be(r->p + 1, k) << (64u - 8u * k)) >> (64u - 8u * k);\n"
                f"    if ({t} >= 0 && {t} < 128) return P_E_MALFORMED;\n"
                f"    if (P_soctets({t}) != k) return P_E_MALFORMED;\n"
                + fits
                + f"    {lv} = ({k.ctype}){t};\n    r->p += 1u + k;\n  }}\n"
                + check
            )
        if k.kind == "octfix":
            return self._have(k.size) + f"  memcpy({lv}.b, r->p, {k.size});\n  r->p += {k.size};\n"
        if k.kind == "octvar":  # zero copy: the view points into the input
            return (
                f"  st = P_oer_get_len(r, &{lv}.n);\n  if (st != P_OK) return st;\n"
                f"  P_HAVE(r, {lv}.n);\n  {lv}.p = r->p;\n  r->p += {lv}.n;\n"
                + self._size_check(k, lv, "P_E_MALFORMED")
            )
        if k.kind in ("bigint", "bigreal"):  # zero copy, and the one canonical spelling
            return (
                f"  st = P_oer_get_len(r, &{lv}.n);\n  if (st != P_OK) return st;\n"
                f"  P_HAVE(r, {lv}.n);\n  {lv}.p = r->p;\n  r->p += {lv}.n;\n"
                + (
                    f"  if (!P_int_minimal({lv}.p, {lv}.n)) return P_E_MALFORMED;\n"
                    if k.kind == "bigint"
                    else f"  st = {self._number(k, lv)};\n  if (st != P_OK) return st;\n"
                )
            )
        if k.kind == "int":
            width, signed = _integer_form(k.asn1)
            if width is not None:
                load = f"P_load_be(r->p, {width})"
                if signed:
                    bits = 8 * width
                    load = (
                        (
                            f"(int64_t)(({load} ^ ((uint64_t)1 << {bits - 1})) - "
                            f"((uint64_t)1 << {bits - 1}))"
                        )
                        if bits < 64
                        else f"(int64_t){load}"
                    )
                return (
                    "  {\n"
                    + _indent(self._have(width))
                    + f"    {k.ctype} {t} = ({k.ctype}){load};\n"
                    f"    r->p += {width};\n"
                    + _indent(self._int_check(k, t, "P_E_MALFORMED"))
                    + f"    {lv} = {t};\n  }}\n"
                )
            # The value constraint is checked on the way in exactly as on the way out: a decoder
            # that accepted what its own encoder refuses would hand the caller a value no
            # canonical encoding of the type carries (`_int_check`'s one spelling, both ways).
            if signed:
                return (
                    f"  {{\n    int64_t {t};\n    st = P_oer_get_svar(r, &{t});\n"
                    f"    if (st != P_OK) return st;\n"
                    + _indent(self._int_range_from(k, t, signed=True))
                    + f"    {lv} = ({k.ctype}){t};\n  }}\n"
                    + self._int_check(k, lv, "P_E_MALFORMED")
                )
            return (
                f"  {{\n    uint64_t {t};\n    st = P_oer_get_uvar(r, &{t});\n"
                f"    if (st != P_OK) return st;\n"
                + _indent(self._int_range_from(k, t, signed=False))
                + f"    {lv} = ({k.ctype}){t};\n  }}\n"
                + self._int_check(k, lv, "P_E_MALFORMED")
            )
        raise Asn1Error(f"cgen: no COER decoding for {k.kind}")  # pragma: no cover

    # primitives: UPER -------------------------------------------------------------------------

    def _enc_prim_uper(self, k: CType, lv: str) -> str:
        from .per import _size_bounds, _value_bounds

        if k.kind == "null":
            return ""
        if k.kind == "bits":  # X.691 16: the bits and never the padding
            if k.asn1.named_bits and lv not in self._settled:
                return self._settle(k, lv, self._enc_prim_uper, _sizes_of(k))
            both = self._ext_size(k, lv, "enc", self._enc_prim_uper, f"{lv}.n")
            if both is not None:
                return both
            low, high, _ext = self._sizes(k)
            out = self._bits_check(lv)
            run = f"  st = {self._bits_run(lv)};\n  if (st != P_OK) return st;\n"
            if high is not None and low == high:  # 16.8-16.10: no length; UNALIGNED never aligns
                out += f"  if ({lv}.n != {high}u) return P_E_VALUE;\n" + self._align_if(high > 16)
            elif high is None:  # 16.11 with 11.9.3.8: fragmented from 16K bits
                return (
                    out
                    + self._size_check(k, lv, "P_E_VALUE")
                    + self._put_free(
                        f"{lv}.n",
                        run,
                        f"P_put_long_bits({{cur}}, {lv}.p, {self._bits_have(lv)}, {lv}.n)",
                    )
                )
            else:  # 16.11: a length counting bits
                out += (
                    self._size_check(k, lv, "P_E_VALUE")
                    + self._per_put_length(f"{lv}.n", low, high)
                    + self._align_if(True, f"{lv}.n")
                )
            return out + run
        if k.kind == "str":
            return self._enc_str_uper(k, lv)
        if k.kind == "time":  # a VisibleString: an unconstrained length, then 7-bit characters
            return (
                f"  if ({lv}.n != 0u && {lv}.p == NULL) return P_E_VALUE;\n"
                + _time_check(k, lv, "P_E_VALUE")
                + self._chars_put(
                    lv,
                    f"{lv}.n",
                    lambda p: (
                        f"    st = P_put(w, {p}[c], {self._time_bits()}u);\n"
                        "    if (st != P_OK) return st;\n"
                    ),
                )
            )
        if k.kind == "oid":  # X.691 24 to 27: an unconstrained length, then the contents octets
            return _oid_check(k, lv, "P_E_VALUE") + self._octets_put(lv)
        if k.kind in _TIME_KINDS:  # X.691 32
            return self._time_call("enc", k, lv)
        if (
            k.kind == "real"
        ):  # X.691 15: X.690 11.3.1's contents octets after an unconstrained length
            c, n = self.t(), self.t()
            return (
                f"  if (!P_real_ok((double){lv}, {k.bounds})) return P_E_VALUE;\n"
                f"  {{\n    uint8_t {c}[12];\n    size_t {n} = P_real_put((double){lv}, {c});\n"
                f"    st = P_put_ulen(w, {n});\n    if (st != P_OK) return st;\n"
                f"    st = P_put_octets(w, {c}, {n});\n    if (st != P_OK) return st;\n  }}\n"
            )
        if k.kind == "bool":
            return f"  st = P_put(w, {lv} ? 1u : 0u, 1u);\n  if (st != P_OK) return st;\n"
        if k.kind == "enum":  # 14: the index among the root, sorted by number
            numbers = sorted(n for _name, n in k.asn1.enumeration)
            index = f"(uint64_t)({self._enum_index_expr(k, numbers, lv)})"
            root = self._index_put(index, len(numbers), k.extensible)
            additions = _enum_additions(k)
            later = self.m.later and k.extensible
            if not additions and not later:
                return self._enum_check(k, lv) + root
            # 14.3: an addition is the extension bit, then its index among the additions as a
            # normally small number (11.6), as the oracle writes it (`per._enum_additions`)
            x = self.t()
            pick = self._enum_index_expr(k, additions, lv, "UINT64_MAX")
            if len(additions) > _FEW:
                pick = f"(uint64_t)(int64_t){pick}"
            item = f"    const uint64_t {x} = {pick};\n"
            if later:  # one that a later version added has its index in its number
                far = f"(uint64_t){lv} - (uint64_t){_later_items(k)[0]}"
                item = (
                    f"    uint64_t {x} = {pick};\n    if ({x} == UINT64_MAX)\n"
                    f"      {x} = P_item_index({far}, {self._syntax('win')}, {len(additions)}u);\n"
                )
            return (
                f"  if ({self._enum_in(k, numbers, lv)}) {{\n"
                + _indent(root)
                + f"  }} else {{\n{item}"
                f"    if ({x} == UINT64_MAX) return P_E_VALUE;\n"
                f"    st = P_put(w, 1u, 1u);\n    if (st != P_OK) return st;\n{self._nsmall_put(x)}  }}\n"
            )
        if k.kind == "octfix":  # 17.6/17.7: no length below 64K; UNALIGNED never aligns
            bit = self._outside_bit("enc") if k.outside else ""
            if k.extensible and not k.outside:  # 17.3
                bit = "  st = P_put(w, 0u, 1u);\n  if (st != P_OK) return st;\n"
            # 17.8 with 11.9.3.8: fragments, whose counts add up to the SIZE; and what is outside of the root
            if k.size >= 65536 or k.outside:
                long = self._sync_call(f"P_put_long({{cur}}, {lv}.b, {k.size}u)", "enc")
                return bit + self._align_if(True) + long
            put = f"  st = P_put_octets(w, {lv}.b, {k.size});\n  if (st != P_OK) return st;\n"
            return bit + self._align_if(k.size > 2) + put
        if k.kind == "octvar":
            both = self._ext_size(k, lv, "enc", self._enc_prim_uper, f"{lv}.n")
            if both is not None:
                return both
            low, high, _ext = self._sizes(k)
            out = self._size_check(k, lv, "P_E_VALUE") + (
                f"  if ({lv}.n != 0u && {lv}.p == NULL) return P_E_VALUE;\n"
            )
            if high is not None and low == high:  # an extensible SIZE's fixed root: 17.5-17.7
                return (
                    out
                    + self._align_if(high > 2)
                    + (f"  st = P_put_octets(w, {lv}.p, {high}u);\n  if (st != P_OK) return st;\n")
                )
            if high is None:  # 17.8 with 11.9.3.8: fragmented from 16K
                return out + self._octets_put(lv)
            return (
                out
                + self._per_put_length(f"{lv}.n", low, high)
                + self._align_if(True, f"{lv}.n")
                + f"  st = P_put_octets(w, {lv}.p, {lv}.n);\n  if (st != P_OK) return st;\n"
            )
        if k.kind == "bigreal":  # 15.1: an unconstrained length, then the contents octets
            held = f"  if ({self._number(k, lv)} != P_OK) return P_E_VALUE;\n"
            return held + self._octets_put(lv)
        if k.kind == "bigint":  # 12.2.6, 11.8: an unconstrained length (APER's aligned by
            # `_aligned_calls`, as every such length is), then the octets
            return f"  if (!P_int_minimal({lv}.p, {lv}.n)) return P_E_VALUE;\n" + self._octets_put(
                lv
            )
        if k.kind == "int":
            (low, high), ext = _value_bounds(k.asn1)
            out = []
            if ext:  # 13.1: one bit, then the root form inside the root, unconstrained outside
                beyond = (
                    self._int_beyond(k, f"(int64_t){lv}", "P_E_VALUE", _ctype_range(k.ctype))
                    + self._outside_bit("enc")
                    + f"  st = P_put_svar(w, (int64_t){lv});\n  if (st != P_OK) return st;\n"
                )
                if k.ctype == "uint64_t":  # and no more than what is carried there
                    out.append(f"  if ({lv} > (uint64_t)INT64_MAX) return P_E_LIMIT;\n")
                if _no_value(low, high):
                    return "".join(out) + beyond
                out.append(
                    f"  if ({_root_test(f'(int64_t){lv}', low, high, k)}) {{\n"
                    f"    st = P_put(w, 0u, 1u);\n    if (st != P_OK) return st;\n"
                    + _indent(self._per_int_root(lv, low, high))
                    + "  } else {\n"
                    + _indent(beyond)
                    + "  }\n"
                )
                return "".join(out)
            return self._int_check(k, lv) + self._per_int_root(lv, low, high)
        raise Asn1Error(f"cgen: no UPER encoding for {k.kind}")  # pragma: no cover

    def _time_bits(self) -> int:
        """A time's VisibleString character: 7 bits, 8 under APER (X.691 30.5.2's power of two)."""
        return 8 if self.aligned else 7

    def _enc_str_uper(self, k: CType, lv: str) -> str:
        """X.691 30: a known-multiplier string's characters in `b` bits each -- renumbered into
        the effective alphabet, or their natural codes held to it (per.char_code) -- after a
        length counting characters; any other string its octets after an unconstrained length
        (30.6)."""
        from .per import characters_aligned

        width, _fixed, bits, table, renumbered = _str_shape(k, self.aligned)
        u = int(k.asn1.universal)
        out = f"  if ({lv}.n != 0u && {lv}.p == NULL) return P_E_VALUE;\n"
        if width == 0:
            return out + self._str_held(k, lv, "P_E_VALUE") + self._octets_put(lv)
        out += _str_check(k, lv, "P_E_VALUE")
        both = self._ext_size(k, lv, "enc", self._enc_str_uper, f"({lv}.n / {width}u)")
        if both is not None:
            return both
        low, high, _ext = self._sizes(k)  # of its CHARACTERS (30.5.6, 30.5.7)
        count = f"({lv}.n / {width}u)"
        out += self._held_to(self._ends(k), count, "P_E_VALUE")
        if table is not None:
            sym = self._alpha_sym(table)
        else:
            sym = None

        def code(p: str) -> str:
            text = f"    uint32_t cp = P_cp_at({p}, c, {width}u);\n"
            if renumbered:
                text += (
                    f"    long ix = P_alpha_index({sym}, {len(table)}u, cp);\n"
                    f"    if (ix < 0) return P_E_VALUE;\n"
                    + (f"    st = P_put(w, (uint64_t)ix, {bits}u);\n" if bits else "")
                )
            else:
                member = f" || P_alpha_index({sym}, {len(table)}u, cp) < 0" if sym else ""
                text += (
                    f"    if (!P_char_admitted({u}u, cp){member}) return P_E_VALUE;\n"
                    f"    st = P_put(w, cp, {bits}u);\n"
                )
            # the one of an alphabet of one has no bits in UPER, and is only held to it
            return text + ("    if (st != P_OK) return st;\n" if bits else "")

        if high is None:  # 30.5.7 with 11.9.3.8: aligned in APER by each length's octets
            return out + self._chars_put(lv, count, code)
        if low != high:
            out += self._per_put_length(count, low, high)
        aligned = characters_aligned(low, high, bits)  # 30.5.6, 30.5.7
        return out + self._align_if(aligned, count) + _each_char(count, code(f"{lv}.p"))

    def _chars_put(self, lv: str, count: str, code) -> str:
        """`count` characters of `lv` after an unconstrained length, `code(p)` writing the one at
        `c` of the string at `p`."""
        name = self._chars_long("put", _each_char("s + units", code("p"), "s"))
        return self._put_free(
            count, _each_char(count, code(f"{lv}.p")), f"{name}({{cur}}, {lv}.p, {count})"
        )

    def _chars_get(self, lv: str, bits: int, width: int, decode) -> str:
        """`_chars_put` read back: `decode(p)` holds the character whose `bits` bits are in `raw` to
        its alphabet and puts it at `c` of `p`, in `width` octets."""

        def chars(into: str, count: str) -> str:
            return (
                "  {\n    size_t c;\n"
                f"    for (c = 0; c < {count}; c++) {{\n      uint64_t raw = 0;\n"
                f"      st = P_get(r, {bits}u, &raw);\n      if (st != P_OK) return st;\n"
                + decode(into)
                + "    }\n  }\n"
            )

        t, n = self.t(), self.t()

        name = self._chars_long(
            "get",
            self._chars_held("units", bits, "r")
            + f"  t = (uint8_t *)P_alloc(a, units, {width}u, 1u);\n  if (t == NULL) return P_E_LIMIT;\n"
            "  if (*p == NULL) *p = t;\n" + chars("t", "units") + f"  *n += units * {width}u;\n",
        )
        return (
            f"  {{\n    size_t {n} = 0u;\n"
            + _indent(
                self._get_free(
                    n,
                    self._chars_held(n, bits) + f"  {{\n    uint8_t *{t} = NULL;\n"
                    f"    if ({n}) {{\n      {t} = (uint8_t *)P_alloc(a, {n}, {width}u, 1u);\n"
                    f"      if ({t} == NULL) return P_E_LIMIT;\n    }}\n"
                    + _indent(chars(t, n))
                    + f"    {lv}.p = {t};\n    {lv}.n = {n} * {width}u;\n  }}\n",
                    f"{name}({{cur}}, a, &{lv}.p, &{lv}.n)",
                )
            )
            + "  }\n"
        )

    def _chars_held(self, count: str, bits: int, reader: str = "rin") -> str:
        """`count` characters of `bits` bits each, held to the input left before any room is made for them;
        those of an alphabet of one, which take none in UPER, to what one message may have."""
        if bits:
            return f"  if ({count} > (r->len - r->pos) / {bits}u) return P_E_TRUNC;\n"
        return self._claim(count, reader)

    def _dec_str_uper(self, k: CType, lv: str) -> str:
        from .per import characters_aligned

        width, _fixed, bits, table, renumbered = _str_shape(k, self.aligned)
        u = int(k.asn1.universal)
        t = self.t()
        if width == 0:  # 30.6: copied, an unaligned field has no octet slice to point at
            return self._octets_get(f"{lv}.p", f"{lv}.n") + self._str_held(k, lv, "P_E_MALFORMED")
        both = self._ext_size(k, lv, "dec", self._dec_str_uper, f"({lv}.n / {width}u)")
        if both is not None:
            return both
        low, high, _ext = self._sizes(k)
        sym = self._alpha_sym(table) if table is not None else None
        if renumbered:
            decode = (
                f"      if (raw >= {len(table)}u) return P_E_MALFORMED;\n      cp = {sym}[raw];\n"
            )
        else:
            member = f" || P_alpha_index({sym}, {len(table)}u, (uint32_t)raw) < 0" if sym else ""
            decode = (
                f"      if (raw > 0xFFFFFFFFu || !P_char_admitted({u}u, (uint32_t)raw){member}) "
                f"return P_E_MALFORMED;\n"
                f"      cp = (uint32_t)raw;\n"
            )

        def put_cp(into: str) -> str:
            return "      uint32_t cp;\n" + decode + f"      P_cp_put({into}, c, {width}u, cp);\n"

        if high is None:  # 30.5.7 with 11.9.3.8: aligned in APER by each length's octets
            check = self._held_to(self._ends(k), f"({lv}.n / {width}u)", "P_E_MALFORMED")
            return self._chars_get(lv, bits, width, put_cp) + check
        cnt = f"{t}n"
        out = f"  {{\n    size_t {cnt} = 0, c;\n    uint8_t *{t} = NULL;\n"
        if low == high:
            out += f"    {cnt} = {high}u;\n"
        else:
            out += _indent(_indent(self._per_get_length(cnt, low, high)))
        out += _indent(self._held_to(self._ends(k), cnt, "P_E_MALFORMED"))
        out += _indent(self._ralign_if(characters_aligned(low, high, bits), cnt))
        out += _indent(self._chars_held(cnt, bits))
        return out + (
            f"    if ({cnt}) {{\n"
            f"      {t} = (uint8_t *)P_alloc(a, {cnt}, {width}u, 1u);\n"
            f"      if ({t} == NULL) return P_E_LIMIT;\n    }}\n"
            f"    for (c = 0; c < {cnt}; c++) {{\n      uint64_t raw = 0;\n"
            f"      st = P_get(r, {bits}u, &raw);\n      if (st != P_OK) return st;\n"
            + put_cp(t)
            + f"    }}\n    {lv}.p = {t};\n    {lv}.n = {cnt} * {width}u;\n  }}\n"
        )

    def _per_int_root(self, lv: str, low, high) -> str:
        if low is not None and high is not None:  # 13.2.6: a constrained whole number
            span = high - low
            if span == 0:
                return ""
            return self._cnum_put(f"((uint64_t){lv} - (uint64_t)({_c_int(low)}))", span)
        if low is not None:  # 13.2.5 / 11.7: semi-constrained
            return (
                f"  st = P_put_uvar(w, (uint64_t){lv} - (uint64_t)({_c_int(low)}));\n"
                f"  if (st != P_OK) return st;\n"
            )
        return f"  st = P_put_svar(w, (int64_t){lv});\n  if (st != P_OK) return st;\n"

    def _dec_prim_uper(self, k: CType, lv: str) -> str:
        from .per import _size_bounds, _value_bounds

        t = self.t()
        if k.kind == "null":
            return ""
        if k.kind == "bits":  # copied: an unaligned run has no octet slice to point at
            both = self._ext_size(k, lv, "dec", self._dec_prim_uper, f"{lv}.n")
            if both is not None:
                return both + self._settled_check(k, lv, _sizes_of(k))
            low, high, _ext = self._sizes(k)
            if high is not None and low == high:
                out = f"  {lv}.n = {high}u;\n" + self._ralign_if(high > 16)
                check = ""
            elif high is None:  # 16.11 with 11.9.3.8: fragmented from 16K bits
                out, check = None, self._size_check(k, lv, "P_E_MALFORMED")
            else:
                out = self._per_get_length(f"{lv}.n", low, high) + self._ralign_if(True, f"{lv}.n")
                check = self._size_check(k, lv, "P_E_MALFORMED")
            run = (
                f"  if ({lv}.n > r->len - r->pos) return P_E_TRUNC;\n"
                f"  {{\n    uint8_t *{t} = NULL;\n    size_t nb = ({lv}.n >> 3) + (({lv}.n & 7u) != 0u);\n"
                "    if (nb) {\n"
                f"      {t} = (uint8_t *)P_alloc(a, nb, 1u, 1u);\n"
                f"      if ({t} == NULL) return P_E_LIMIT;\n    }}\n"
                f"    st = P_get_bitrun(r, {t}, {lv}.n);\n    if (st != P_OK) return st;\n"
                f"    {lv}.p = {t};\n  }}\n"
            )
            if id(k) not in self._size_mode:
                check += self._settled_check(k, lv, _sizes_of(k))
            if out is None:
                long = f"P_get_long_bits({{cur}}, a, &{lv}.p, &{lv}.n)"
                return self._get_free(f"{lv}.n", run, long) + check
            return out + run + check
        if k.kind == "str":
            return self._dec_str_uper(k, lv)
        if k.kind == "time":
            return self._chars_get(
                lv,
                self._time_bits(),
                1,
                lambda into: (
                    "      if (!P_char_admitted(26u, (uint32_t)raw)) return P_E_MALFORMED;\n"
                    f"      {into}[c] = (uint8_t)raw;\n"
                ),
            ) + _time_check(k, lv, "P_E_MALFORMED", self.basic)
        if k.kind == "oid":  # copied: an unaligned field has no octet slice to point at
            return self._octets_get(f"{lv}.p", f"{lv}.n") + _oid_check(k, lv, "P_E_MALFORMED")
        if k.kind in _TIME_KINDS:  # X.691 32
            return self._time_call("dec", k, lv)
        if k.kind == "real":  # X.691 15: copied, since an unaligned field has no octet slice
            c, n, d = self.t(), self.t(), self.t()
            return (
                f"  {{\n    size_t {n};\n    uint8_t {c}[12];\n    double {d};\n"
                f"    st = P_get_ulen(r, &{n});\n    if (st != P_OK) return st;\n"
                f"    if ({n} > 12u) return P_E_MALFORMED;\n"
                f"    st = P_get_octets(r, {c}, {n});\n    if (st != P_OK) return st;\n"
                f"    st = P_real_get({c}, {n}, &{d}, {k.bounds});\n    if (st != P_OK) return st;\n"
                f"    {lv} = ({k.ctype}){d};\n  }}\n"
            )
        if k.kind == "bool":
            return (
                f"  {{\n    uint64_t {t};\n    st = P_get(r, 1u, &{t});\n"
                f"    if (st != P_OK) return st;\n    {lv} = (uint8_t){t};\n  }}\n"
            )
        if k.kind == "enum":
            numbers = sorted(n for _name, n in k.asn1.enumeration)
            out = [f"  {{\n    uint64_t {t} = 0;\n"]
            if k.extensible:  # 14.3: the bit first; an addition by its normally small index
                additions = _enum_additions(k)
                unknown = " return P_E_LIMIT; /* an enumerator a newer version added */\n"
                if self.m.later:
                    unknown = (
                        " /* an enumerator a newer version added */\n"
                        f"        st = P_item_number({t}, {self._syntax('rin')}, &{t});\n"
                        "        if (st != P_OK) return st;\n"
                        f"        {lv} = {_later_items(k)[0]} + ({k.ctype}){t};\n        break;\n"
                    )
                out.append(
                    f"    st = P_get(r, 1u, &{t});\n    if (st != P_OK) return st;\n"
                    f"    if ({t}) {{\n"
                    + self._nsmall_get(t)
                    + f"      switch ({t}) {{\n"
                    + "".join(
                        f"      case {i}u: {lv} = {_enum_literal(k, n)}; break;\n"
                        for i, n in enumerate(additions)
                    )
                    + f"      default:{unknown}"
                    "      }\n    } else {\n"
                )
            out.append(_indent(self._index_get(t, len(numbers))))
            out.append(f"    switch ({t}) {{\n")
            for i, n in enumerate(numbers):
                out.append(f"    case {i}u: {lv} = {_enum_literal(k, n)}; break;\n")
            out.append("    default: return P_E_MALFORMED;\n    }\n")
            if k.extensible:
                out.append("    }\n")
            out.append("  }\n")
            return "".join(out)
        if k.kind == "octfix":
            bit = self._outside_bit("dec") if k.outside else ""
            # A bit that is set announces another size, and no version has one.
            if k.extensible and not k.outside:
                x = self.t()
                bit = (
                    f"  {{\n    uint64_t {x};\n    st = P_get(r, 1u, &{x});\n    if (st != P_OK) return st;\n"
                    f"    if ({x} != 0u) return P_E_MALFORMED;\n  }}\n"
                )
            if k.size >= 65536 or k.outside:  # 17.8, 11.9.3.8: straight into the value's own octets
                long = self._sync_call(f"P_get_long_into({{cur}}, {lv}.b, {k.size}u)", "dec")
                return bit + self._ralign_if(True) + long
            get = f"  st = P_get_octets(r, {lv}.b, {k.size});\n  if (st != P_OK) return st;\n"
            return bit + self._ralign_if(k.size > 2) + get
        if k.kind == "octvar":  # copied: an unaligned string has no octet slice to point at
            both = self._ext_size(k, lv, "dec", self._dec_prim_uper, f"{lv}.n")
            if both is not None:
                return both
            low, high, _ext = self._sizes(k)
            if high is not None and low == high:  # an extensible SIZE's fixed root: 17.5-17.7
                return (
                    f"  {lv}.n = {high}u;\n"
                    + self._ralign_if(high > 2)
                    + f"  if ({lv}.n > (r->len - r->pos) / 8u) return P_E_TRUNC;\n"
                    + f"  {{\n    uint8_t *{t} = NULL;\n"
                    + f"    if ({lv}.n) {{\n"
                    + f"      {t} = (uint8_t *)P_alloc(a, {lv}.n, 1u, 1u);\n"
                    + f"      if ({t} == NULL) return P_E_LIMIT;\n    }}\n"
                    + f"    st = P_get_octets(r, {t}, {lv}.n);\n    if (st != P_OK) return st;\n"
                    + f"    {lv}.p = {t};\n  }}\n"
                )
            if high is None:  # 17.8 with 11.9.3.8: fragmented from 16K
                return self._octets_get(f"{lv}.p", f"{lv}.n") + self._size_check(
                    k, lv, "P_E_MALFORMED"
                )
            return (
                self._per_get_length(f"{lv}.n", low, high)
                + self._ralign_if(True, f"{lv}.n")
                + f"  if ({lv}.n > (r->len - r->pos) / 8u) return P_E_TRUNC;\n"
                + f"  {{\n    uint8_t *{t} = NULL;\n"
                + f"    if ({lv}.n) {{\n"
                + f"      {t} = (uint8_t *)P_alloc(a, {lv}.n, 1u, 1u);\n"
                + f"      if ({t} == NULL) return P_E_LIMIT;\n    }}\n"
                + f"    st = P_get_octets(r, {t}, {lv}.n);\n    if (st != P_OK) return st;\n"
                + f"    {lv}.p = {t};\n  }}\n"
                + self._size_check(k, lv, "P_E_MALFORMED")
            )
        if k.kind == "bigreal":  # copied, as an unaligned octet string is
            return (
                self._octets_get(f"{lv}.p", f"{lv}.n")
                + f"  st = {self._number(k, lv)};\n  if (st != P_OK) return st;\n"
            )
        if k.kind == "bigint":  # copied, as an unaligned octet string is
            return (
                self._octets_get(f"{lv}.p", f"{lv}.n")
                + f"  if (!P_int_minimal({lv}.p, {lv}.n)) return P_E_MALFORMED;\n"
            )
        if k.kind == "int":
            (low, high), ext = _value_bounds(k.asn1)
            if ext:
                beyond = (
                    f"  st = P_get_svar(r, &{t});\n  if (st != P_OK) return st;\n"
                    + self._int_beyond(k, t, "P_E_MALFORMED")
                )
                if _no_value(low, high):
                    return (
                        self._outside_bit("dec")
                        + f"  {{\n    int64_t {t};\n"
                        + _indent(beyond)
                        + f"    {lv} = ({k.ctype}){t};\n  }}\n"
                    )
                u, past = self.t(), ""
                # A greatest without a least gives the root's form no width (13.2.4).
                if low is None and high is not None:
                    past = f"  if ({lv} > {_c_int(high)}) return P_E_MALFORMED;\n"
                return (
                    f"  {{\n    uint64_t {u};\n    st = P_get(r, 1u, &{u});\n"
                    f"    if (st != P_OK) return st;\n    if ({u} == 0u) {{\n"
                    + _indent(_indent(self._per_int_root_dec(k, lv, low, high)))
                    + _indent(_indent(past))
                    + f"    }} else {{\n      int64_t {t};\n"
                    + _indent(_indent(beyond))
                    + f"      /* inside the root a value MUST take the root form */\n"
                    f"      if ({_root_test(t, low, high, k)}) return P_E_MALFORMED;\n"
                    f"      {lv} = ({k.ctype}){t};\n    }}\n  }}\n"
                )
            return self._per_int_root_dec(k, lv, low, high)
        raise Asn1Error(f"cgen: no UPER decoding for {k.kind}")  # pragma: no cover

    def _per_int_root_dec(self, k: CType, lv: str, low, high) -> str:
        t = self.t()
        if low is not None and high is not None:
            span = high - low
            if span == 0:
                return f"  {lv} = ({k.ctype})({_c_int(low)});\n"
            if self.aligned:
                return (
                    f"  {{\n    uint64_t {t};\n"
                    + _indent(self._cnum_get(t, span))
                    + f"    {lv} = ({k.ctype})({t} + (uint64_t)({_c_int(low)}));\n  }}\n"
                )
            bits = span.bit_length()
            get = "P_get64" if bits > 57 else "P_get"
            check = (
                ""
                if span == (1 << bits) - 1
                else (f"    if ({t} > {span}u) return P_E_MALFORMED;\n")
            )
            return (
                f"  {{\n    uint64_t {t};\n    st = {get}(r, {bits}u, &{t});\n"
                f"    if (st != P_OK) return st;\n{check}"
                f"    {lv} = ({k.ctype})({t} + (uint64_t)({_c_int(low)}));\n  }}\n"
            )
        # A semi-constrained or unconstrained root form carries no upper bound on the wire (13.2.5,
        # 13.2.4: `(MIN..10)` is unconstrained in PER), so the type's own bounds are checked
        # after the read, as the encoder checks them before the write.
        if low is not None:
            return (
                f"  {{\n    uint64_t {t};\n    st = P_get_uvar(r, &{t});\n"
                f"    if (st != P_OK) return st;\n"
                + _indent(self._int_range_from(k, t, signed=False, offset=low))
                + f"    {lv} = ({k.ctype})({t} + (uint64_t)({_c_int(low)}));\n  }}\n"
                + self._int_check(k, lv, "P_E_MALFORMED")
            )
        return (
            f"  {{\n    int64_t {t};\n    st = P_get_svar(r, &{t});\n"
            f"    if (st != P_OK) return st;\n    {lv} = ({k.ctype}){t};\n  }}\n"
            + self._int_check(k, lv, "P_E_MALFORMED")
        )

    # primitives: the byte rule ----------------------------------------------------------------

    def _enc_prim_byte(self, k: CType, lv: str) -> str:
        if k.kind == "null":
            return ""
        if k.kind in _BEYOND_A_BYTE_RULE:
            raise Asn1Error(
                f"cgen: {self.rname} is a byte rule, which has no {k.asn1.name or k.kind} "
                f"encoding; this compiler builds one for COER and UPER"
            )
        if k.kind == "enum":
            if k.ctype == "int64_t":
                raise Asn1Error(
                    f"cgen: {self.rname} is a byte rule, whose ENUMERATED is one octet; "
                    f"{k.asn1.name or 'this type'} has an enumerator outside 0..127"
                )
            return self._enum_check(k, lv) + f"  P_NEED(w, 1);\n  *w->p++ = (uint8_t){lv};\n"
        if k.kind == "octfix":
            return self._need(k.size) + f"  memcpy(w->p, {lv}.b, {k.size});\n  w->p += {k.size};\n"
        if k.kind == "octvar":
            return (
                self._size_check(k, lv, "P_E_VALUE")
                + f"  if ({lv}.n != 0u && {lv}.p == NULL) return P_E_VALUE;\n"
                f"  st = P_put_intx(w, (uint64_t){lv}.n);\n  if (st != P_OK) return st;\n"
                f"  P_NEED(w, {lv}.n);\n  if ({lv}.n) memcpy(w->p, {lv}.p, {lv}.n);\n"
                f"  w->p += {lv}.n;\n"
            )
        if k.kind == "int":
            width = _byte_rule_width(k)
            if width is None:
                return (
                    self._int_check(k, lv)
                    + f"  st = P_put_intx(w, (uint64_t){lv});\n  if (st != P_OK) return st;\n"
                )
            return (
                self._int_check(k, lv)
                + self._need(width)
                + f"  P_store_be(w->p, (uint64_t){lv}, {width});\n  w->p += {width};\n"
            )
        raise Asn1Error(f"cgen: {self.rname} has no encoding for {k.kind}")

    def _dec_prim_byte(self, k: CType, lv: str) -> str:
        t = self.t()
        if k.kind == "null":
            return ""
        if k.kind in _BEYOND_A_BYTE_RULE:
            raise Asn1Error(
                f"cgen: {self.rname} is a byte rule, which has no {k.asn1.name or k.kind} "
                f"encoding; this compiler builds one for COER and UPER"
            )
        if k.kind == "enum":
            return f"  P_HAVE(r, 1);\n  {lv} = r->p[0];\n  r->p++;\n" + self._enum_check(
                k, lv, "P_E_MALFORMED"
            )
        if k.kind == "octfix":
            return self._have(k.size) + f"  memcpy({lv}.b, r->p, {k.size});\n  r->p += {k.size};\n"
        if k.kind == "octvar":  # zero copy
            return (
                f"  {{\n    uint64_t {t};\n    st = P_get_intx(r, &{t});\n"
                f"    if (st != P_OK) return st;\n"
                f"    if ({t} > (uint64_t)(r->end - r->p)) return P_E_TRUNC;\n"
                f"    {lv}.p = r->p;\n    {lv}.n = (size_t){t};\n    r->p += {lv}.n;\n  }}\n"
                + self._size_check(k, lv, "P_E_MALFORMED")
            )
        if k.kind == "int":
            width = _byte_rule_width(k)
            if width is None:
                return (
                    f"  {{\n    uint64_t {t};\n    st = P_get_intx(r, &{t});\n"
                    f"    if (st != P_OK) return st;\n    {lv} = ({k.ctype}){t};\n  }}\n"
                    + self._int_check(k, lv, "P_E_MALFORMED")
                )
            load = f"P_load_be(r->p, {width})"
            if k.signed:
                bits = 8 * width
                load = (
                    f"(int64_t)(({load} ^ ((uint64_t)1 << {bits - 1})) - "
                    f"((uint64_t)1 << {bits - 1}))"
                )
            return (
                self._have(width)
                + f"  {lv} = ({k.ctype}){load};\n  r->p += {width};\n"
                + self._int_check(k, lv, "P_E_MALFORMED")
            )
        raise Asn1Error(f"cgen: {self.rname} has no decoding for {k.kind}")

    # checks -----------------------------------------------------------------------------------

    def _str_held(self, k: CType, lv: str, status: str, sized: bool = False) -> str:
        """A string's contents octets held to its type (`_str_check`), and to the SIZE and the alphabet of its
        constraint, as PER holds a known-multiplier string to them: `sized` where the caller holds it to the one
        size it has."""
        from .constraints import type_alphabet

        u = int(k.asn1.universal)
        width = _CGEN_STRINGS[u] or int(u not in _UTF8_STRINGS)  # no other type is UTF-8
        low, high = ends = (0, None) if sized else self._ends(k)
        out = _str_check(k, lv, status)
        if width:
            out += self._held_to(ends, f"{lv}.n" if width == 1 else f"({lv}.n / {width}u)", status)
        elif low or high is not None:
            most = "SIZE_MAX" if high is None else f"{high}u"
            out += f"  if (!P_utf8_held({lv}.p, {lv}.n, {low}u, {most})) return {status};\n"
        letters = type_alphabet(u, k.asn1.constraint)
        if letters is not None:
            table = f"{self._alpha_sym(tuple(sorted(map(ord, letters))))}, {len(letters)}u"
            out += f"  if (!P_str_among({lv}.p, {lv}.n, {width}u, {table})) return {status};\n"
        return out

    def _number(self, k: CType, lv: str) -> str:
        """The C call that holds the octets `lv` to X.690 11.3's spelling and to `k`'s constraint."""
        if k.seen is None:
            return f"P_number_ok({lv}.p, {lv}.n)"
        numbers = self.__dict__.setdefault("_numbers", {})
        sym = numbers.setdefault(k.seen, f"{self.P}{self.rname}_real{len(numbers)}")
        return f"P_number_in({lv}.p, {lv}.n, &{sym})"

    def _enum_check(self, k: CType, lv: str, status: str = "P_E_VALUE") -> str:
        numbers = sorted(n for _name, n in k.asn1.enumeration)
        if numbers == list(range(len(numbers))):
            return f"  if ({_enum_word(k, lv)} >= {len(numbers)}u) return {status};\n"
        if len(numbers) > _FEW:
            return f"  if ({self._enum_found(numbers, lv)} < 0) return {status};\n"
        cases = " && ".join(f"{lv} != {_enum_literal(k, n)}" for n in numbers)
        return f"  if ({cases}) return {status};\n"

    def _enum_found(self, numbers: list[int], lv: str) -> str:
        """C for the place of `lv` among `numbers`, or -1: an enumeration of more than a few is a table,
        written once per file and rule."""
        tables = self.__dict__.setdefault("_enums", {})
        sym = tables.setdefault(tuple(numbers), f"{self.P}{self.rname}_enum{len(tables)}")
        return f"P_enum_index({sym}, {len(numbers)}u, (int64_t){lv})"

    @staticmethod
    def _nsmall_put(x: str) -> str:
        """X.691 11.6: the normally small number `x`, in 11.6.1's seven bits or, past 63, behind a bit."""
        return (
            f"    if ({x} <= 63u) {{\n      st = P_put(w, {x}, 7u);\n"
            "      if (st != P_OK) return st;\n    } else {\n"
            "      st = P_put(w, 1u, 1u);\n      if (st != P_OK) return st;\n"
            f"      st = P_put_uvar(w, {x});\n      if (st != P_OK) return st;\n    }}\n"
        )

    @staticmethod
    def _nsmall_get(t: str) -> str:
        """X.691 11.6: a normally small number read into `t`, six spaces in -- a CHOICE's
        extension index (23.8) and an ENUMERATED's addition (14.3) both -- its 11.6.2 form
        refused for a number 11.6.1's six bits spell, as the oracle refuses it."""
        return (
            f"      st = P_get(r, 1u, &{t});\n      if (st != P_OK) return st;\n"
            f"      if ({t} == 0u) {{\n        st = P_get(r, 6u, &{t});\n"
            f"        if (st != P_OK) return st;\n      }} else {{\n"
            f"        st = P_get_uvar(r, &{t});\n        if (st != P_OK) return st;\n"
            f"        if ({t} <= 63u) return P_E_MALFORMED; /* 11.6.1's 6-bit form */\n"
            f"      }}\n"
        )

    def _enum_in(self, k: CType, numbers: list[int], lv: str) -> str:
        """C true when `lv` is one of the root's `numbers` (`_enum_check`'s test, the other way)."""
        if numbers == list(range(len(numbers))):
            return f"{_enum_word(k, lv)} < {len(numbers)}u"
        if len(numbers) > _FEW:
            return f"{self._enum_found(numbers, lv)} >= 0"
        return " || ".join(f"{lv} == {_enum_literal(k, n)}" for n in numbers)

    def _enum_index_expr(self, k: CType, numbers: list[int], lv: str, none: str = "0u") -> str:
        """C for the place of `lv` among `numbers`, `none` for one that is not there."""
        if numbers == list(range(len(numbers))) and none == "0u":
            return lv
        if len(numbers) > _FEW:
            return self._enum_found(numbers, lv)
        expr = none
        for i, n in reversed(list(enumerate(numbers))):
            expr = f"({lv} == {_enum_literal(k, n)} ? {i}u : {expr})"
        return expr

    def _int_check(self, k: CType, lv: str, status: str = "P_E_VALUE") -> str:
        """The value set of a non-extensible constrained INTEGER, where the C type is wider."""
        from .constraints import Extensible

        constraint = getattr(k.asn1, "constraint", None)
        if constraint is None or isinstance(constraint, Extensible):
            return ""
        low, high = constraint.value_bounds()
        tests = []
        ctype_low, ctype_high = _ctype_range(k.ctype)
        if low is not None and low > ctype_low:
            tests.append(
                f"(int64_t){lv} < {_c_int(low)}" if k.signed else f"(uint64_t){lv} < {low}u"
            )
        if high is not None and high < ctype_high:
            tests.append(
                f"(int64_t){lv} > {_c_int(high)}" if k.signed else f"(uint64_t){lv} > {high}u"
            )
        if not tests:
            return ""
        return f"  if ({' || '.join(tests)}) return {status};\n"

    def _int_beyond(self, k: CType, t: str, status: str, has=(-(1 << 63), (1 << 63) - 1)) -> str:
        """An `int64_t` that is not in the root of an extensible INTEGER, held to the type that the constraint with
        the marker is applied to: `INTEGER (0..255) (3, ...)` has no number past 255 in any version (X.680 50.7),
        and is a `uint8_t`. `has` are the least and the greatest number that `t` can have: one of a `uint8_t` is not
        compared with 0 or with 255, which gcc's -Wtype-limits calls always false."""
        low, high = k.asn1.constraint.value_bounds()
        tests = [f"{t} < {_c_int(low)}"] if low is not None and low > has[0] else []
        tests += [f"{t} > {_c_int(high)}"] if high is not None and high < has[1] else []
        return f"  if ({' || '.join(tests)}) return {status};\n" if tests else ""

    def _int_range_from(self, k: CType, t: str, *, signed: bool, offset: int = 0) -> str:
        """After a variable-size read: the value must fit the C type (else LIMIT)."""
        lo, hi = _ctype_range(k.ctype)
        if signed:
            tests = []
            if lo > -(1 << 63):
                tests.append(f"{t} < {_c_int(lo)}")
            if hi < (1 << 63) - 1:
                tests.append(f"{t} > {hi}")
            return f"  if ({' || '.join(tests)}) return P_E_LIMIT;\n" if tests else ""
        limit = hi - offset
        if limit < (1 << 64) - 1:
            return f"  if ({t} > {limit}u) return P_E_LIMIT;\n"
        return ""

    # a BIT STRING with a NamedBitList: the one value its trailing 0 bits leave it, at the least
    # size that carries it (X.680 22.7, X.691 16.2, 16.3, X.696 31.6; schema.settled_bits) -------

    def _settle(self, k: CType, lv: str, gen, runs: tuple) -> str:
        """`gen(k, s)` for `s`, a view of the caller's `lv` at the least size of `runs`. Only `s.n` can pass
        the bits `lv` holds, and then what writes `s` writes 0 bits after them (`_bits_have`)."""
        s = self.t()
        self._settled[s] = f"{lv}.n" if any(low for low, _ in runs) else None
        return (
            _bits_check(lv)
            + f"  {{\n    {self.P}bits {s};\n    {s}.p = {lv}.p;\n"
            + f"    {s}.n = P_bits_trim({lv}.p, {lv}.n);\n"
            + _indent(_least_size(runs, f"{s}.n"))
            + _indent(gen(k, s))
            + "  }\n"
        )

    def _settled_check(self, k: CType, lv: str, runs: tuple) -> str:
        """A canonical decoder reads that one size of `runs` and no other. One of BASIC-PER reads the others too,
        as the one value. What the caller has is of the type's own sizes, whatever was sent, but for what another
        version of the type sends in PER (`_versions_check`)."""
        from .per import _size_bounds

        if not k.asn1.named_bits:
            return ""
        if self.per and _size_bounds(k.asn1)[2]:
            return self._versions_check(k, lv)
        if len(runs) == 1 and runs[0][0] == runs[0][1]:  # one size, and it was read
            return ""
        t = self.t()
        other = "return P_E_MALFORMED;"
        if self.basic:
            other = (
                "{\n      if (!rin->basic) return P_E_MALFORMED;\n"
                f"      st = P_bits_resize(a, &{lv}, {t});\n      if (st != P_OK) return st;\n    }}"
            )
        sent, own = _least_size(runs, t), _least_size(_sizes_of(k), t)
        if own != sent:
            own += f"  st = P_bits_resize(a, &{lv}, {t});\n  if (st != P_OK) return st;\n"
        return (
            f"  {{\n    size_t {t} = P_bits_trim({lv}.p, {lv}.n);\n"
            + _indent(sent)
            + f"    if ({t} != {lv}.n) {other}\n"
            + ("" if own == sent else _indent(own))
            + "  }\n"
        )

    def _versions_check(self, k: CType, lv: str) -> str:
        """The same of a SIZE with a marker in PER, by `per._of_a_version`: the least size of the sender's version, whose
        additions may be others than ours. The caller has the bits that came where a version sends them."""
        from .constraints import size_ranges

        root = size_ranges(k.asn1.constraint, additions=False)
        more = size_ranges(k.asn1.constraint)[len(root) :]
        if not (root or more):
            return ""
        need, s, fewer = self.t(), self.t(), self.t()

        def fewer_of(runs: tuple) -> str:
            tops = [high for _, high in runs]
            held = "" if None in tops else f"{need} <= {max(tops)}u && "
            return (
                f"  {s} = {need};\n{_least_size(runs, s)}  if ({held}{s} < {lv}.n) {fewer} = 1;\n"
            )

        out = fewer_of(root) if root else ""
        if more:  # a size that is none of ours is of a later version, and that has all of ours
            ours = " || ".join(f"({self._within(run, f'{lv}.n')})" for run in (*root, *more))
            out += f"  if (!({ours})) {{\n{_indent(fewer_of(more))}  }}\n"
        other = "return P_E_MALFORMED;"
        if self.basic:
            other = (
                f"{{\n    if (!rin->basic) return P_E_MALFORMED;\n    {s} = {need};\n"
                + _indent(_least_size((*root, *more), s))
                + f"    st = P_bits_resize(a, &{lv}, {s});\n    if (st != P_OK) return st;\n  }}"
            )
        return (
            f"  {{\n    const size_t {need} = P_bits_trim({lv}.p, {lv}.n);\n    size_t {s};\n"
            f"    int {fewer} = 0;\n"
            + _indent(out)
            + _indent(f"  if ({fewer}) {other}\n")
            + "  }\n"
        )

    def _bits_check(self, lv: str) -> str:
        return "" if lv in self._settled else _bits_check(lv)

    def _bits_have(self, lv: str) -> str:
        return self._settled.get(lv) or f"{lv}.n"

    def _bits_run(self, lv: str) -> str:
        if self._settled.get(lv):
            return f"P_put_bitpad(w, {lv}.p, {self._settled[lv]}, {lv}.n)"
        return f"P_put_bitrun(w, {lv}.p, {lv}.n)"

    def _bits_copy(self, lv: str, octets: str) -> str:
        if self._settled.get(lv):
            return f"P_bits_fill(w->p, {lv}.p, {self._settled[lv]}, {lv}.n)"
        return f"if ({octets}) memcpy(w->p, {lv}.p, {octets})"

    def _size_check(self, k: CType, lv: str, status: str) -> str:
        return self._held_to(self._ends(k), f"{lv}.n", status)


#: The C types a typed sink may be (IF-5c).
_SINK_TYPES = (
    "int8_t",
    "int16_t",
    "int32_t",
    "int64_t",
    "uint8_t",
    "uint16_t",
    "uint32_t",
    "uint64_t",
)


def _check_sink(c: CType, name: str, sink: str) -> None:
    """Refuse a typed sink the schema does not prove: a root that is no SEQUENCE OF INTEGER, or a
    sink type some value of the element's type would not fit."""
    from .constraints import Extensible

    if sink not in _SINK_TYPES:
        raise Asn1Error(f"cgen: a typed sink is one of {', '.join(_SINK_TYPES)}, not {sink!r}")
    m = c.element
    if c.kind != "seqof" or c.setof or m is None or m.kind.kind != "int" or m.pointer:
        raise Asn1Error(f"cgen: root {name} is no SEQUENCE OF INTEGER, so it has no typed sink")
    k = m.kind
    lo, hi = _ctype_range(k.ctype)
    constraint = getattr(k.asn1, "constraint", None)
    if constraint is not None and not isinstance(constraint, Extensible):
        low, high = constraint.value_bounds()
        lo = low if low is not None else lo
        hi = high if high is not None else hi
    slo, shi = _ctype_range(sink)
    if lo < slo or hi > shi:
        raise Asn1Error(
            f"cgen: a {sink} sink for {name} would not hold every element ({lo}..{hi}); "
            f"choose a sink of at least that range"
        )


def _default_eq(emitter: "_Emitter", m: CMember, lv: str) -> str:
    """The C condition that member `lv` equals its DEFAULT: by value, a BOOLEAN by its truth."""
    default = _default_sym(m, emitter.rule)
    if m.kind.kind == "bool":
        return f"(({lv}) != 0u) == (({default}) != 0u)"
    return _eq_member(emitter.m, m, lv, default) or "1"  # a NULL, which has one value


def _to_default(m: CMember, rule) -> str:
    """C that gives a decoder's `v` the DEFAULT of `m`: nothing for a NULL, of which the struct holds
    nothing."""
    return "" if m.kind.kind == "null" else f"  v->{m.field} = {_default_sym(m, rule)};\n"


def _to_told(m: CMember) -> str:
    """C that gives a decoder's `v` the DEFAULT of `m` that the components beside it tell, `d`'s."""
    fields = [f"has_{m.field}", m.field] + ([f"{m.field}_sel"] if m.keys else [])
    fields += [f"{m.field}_val"] if any(t is not None for t in m.contained) else []
    return "".join(f"      v->{f} = d->{f};\n" for f in fields)


def _oid_check(k: CType, lv: str, status: str) -> str:
    """The contents octets held to X.690 8.19 to 8.22 as the oracle reads them (`P_oid_ok`, `P_iri_ok`)."""
    if k.asn1.universal in (Universal.OBJECT_IDENTIFIER, Universal.RELATIVE_OID):
        return f"  if (!P_oid_ok({lv}.p, {lv}.n)) return {status};\n"
    root = int(k.asn1.universal == Universal.OID_IRI)
    return (
        f"  if ({lv}.p == NULL || !bcir_utf8_valid({lv}.p, {lv}.n) || !P_iri_ok({lv}.p, {lv}.n, {root}))"
        f" return {status};\n"
    )


def _value_octets(k: CType, value) -> bytes:
    """A Python value of a variable-octets kind as the octets its C value holds."""
    from .values import canonical_time, encode_real, encode_string

    if k.kind == "octvar":
        return bytes(value)
    if k.kind == "bigint":
        return int(value).to_bytes(
            max(1, (int(value) + (int(value) < 0)).bit_length() // 8 + 1), "big", signed=True
        )
    if k.kind == "bigreal":
        return encode_real(value)
    if k.kind == "oid":
        return _oid_octets(k, value)
    if k.kind == "str":
        return encode_string(k.asn1.universal, value)
    try:  # time: the VisibleString's octets, in the one spelling that every rule here has
        return canonical_time(k.asn1.universal, value).encode("ascii")
    except Asn1Error:  # one of no such spelling, which the encoder refuses
        return value.encode("ascii")


#: The restricted character string types cgen carries (X.680 41), and their octets per character
#: in the X.690 contents (0: variable, UTF-8 or latin-1).
_CGEN_STRINGS = {
    Universal.NUMERIC_STRING: 1,
    Universal.PRINTABLE_STRING: 1,
    Universal.IA5_STRING: 1,
    Universal.VISIBLE_STRING: 1,
    Universal.BMP_STRING: 2,
    Universal.UNIVERSAL_STRING: 4,
    Universal.UTF8_STRING: 0,
    Universal.GRAPHIC_STRING: 0,
    Universal.GENERAL_STRING: 0,
    Universal.OBJECT_DESCRIPTOR: 0,
    Universal.TELETEX_STRING: 0,
    Universal.VIDEOTEX_STRING: 0,
}
_UTF8_STRINGS = frozenset(
    {
        Universal.UTF8_STRING,
        Universal.GRAPHIC_STRING,
        Universal.GENERAL_STRING,
        Universal.OBJECT_DESCRIPTOR,
    }
)


def _str_shape(k: CType, aligned: bool = False):
    """(octets a character in the C value -- 0 for UTF-8 and latin-1 types, the fixed character
    count or None, UPER bits a character, the effective alphabet's code points or None, whether
    UPER renumbers them): X.696 27.2's fixed form and X.691 30.5's arithmetic, read through the
    oracle's own predicates (`oer._fixed_size`, `per._alphabet_of`, `per.char_bits_for`)."""
    from .oer import _fixed_size
    from .per import PerVariant, _alphabet_of, char_bits_for

    u = int(k.asn1.universal)
    width = _CGEN_STRINGS[u]
    if width == 0:
        return 0, None, 8, None, False
    fixed = _fixed_size(k.asn1)
    alphabet = _alphabet_of(k.asn1)
    variant = PerVariant.ALIGNED if aligned else PerVariant.UNALIGNED
    bits, forward, _back = char_bits_for(u, alphabet, variant)
    table = tuple(ord(c) for c in alphabet) if alphabet is not None else None
    return width, fixed, bits, table, bool(forward)


def _str_check(k: CType, lv: str, status: str) -> str:
    """A string's contents octets held to its type, as values.decode_string_octets reads them:
    UTF-8 by the one UTF-8 rail (runtime/c's `bcir_utf8_valid`), a known-multiplier type
    character by character to values.char_admitted's repertoire, latin-1 types not at all."""
    u = int(k.asn1.universal)
    if u in _UTF8_STRINGS:
        return f"  if ({lv}.n != 0u && !bcir_utf8_valid({lv}.p, {lv}.n)) return {status};\n"
    width = _CGEN_STRINGS[u]
    if width == 0:
        return ""
    return f"  if (!P_str_ok({lv}.p, {lv}.n, {width}u, {u}u)) return {status};\n"


def _time_check(k: CType, lv: str, status: str, basic: bool = False) -> str:
    """DER's spelling of a UTCTime or GeneralizedTime (X.690 11.8, 11.7): the one every
    canonical rule writes, and so the only one a canonical decoder reads. With `basic`, the reader
    may be one of BASIC-PER, which reads each that X.680 admits (`_time_loose`)."""
    fn = "P_utc" if k.asn1.universal == Universal.UTC_TIME else "P_gen"
    held = f"if (!{fn}_ok({lv}.p, {lv}.n))"
    if not basic:
        return f"  {held} return {status};\n"
    loose = _indent(_time_loose(k, lv, status))
    return f"  {held} {{\n    if (!rin->basic) return {status};\n{loose}  }}\n"


def _time_loose(k: CType, lv: str, status: str) -> str:
    """A time that a decoder of BER or BASIC-PER has read in any spelling of X.680 46.3 or 47.3, held as DER has the
    instant (`values.canonical_time`)."""
    fn, year = ("P_utc", 2) if k.asn1.universal == Universal.UTC_TIME else ("P_gen", 4)
    return (
        f"  if (!{fn}_ber_ok({lv}.p, {lv}.n)) return {status};\n"
        f"  st = P_time_settle(a, &{lv}.p, &{lv}.n, {year}u);\n  if (st != P_OK) return st;\n"
    )


def _year_ranges(kind) -> list[tuple]:
    """The least and the greatest year of each alternative of PER's CHOICE (X.691 32.2.3); None and None for the
    last, which has the rest."""
    from .per import _value_bounds

    return [_value_bounds(one.type)[0] for one in kind.alternatives]


def _oid_octets(k: CType, value) -> bytes:
    """A Python OBJECT IDENTIFIER, RELATIVE-OID or IRI as the contents octets cgen's C carries. The text of
    an IRI is taken as it is, for an encoder to refuse."""
    if isinstance(value, str):
        return value.encode("utf-8")
    return CONTENTS_CODECS[k.asn1.universal][0](value)


def _byte_rule_width(k: CType):
    """The byte rule's fixed width for an INTEGER, or None for an IntX `(0..MAX)`."""
    constraint = getattr(k.asn1, "constraint", None)
    if constraint is None:
        raise Asn1Error("cgen: the byte rule has no encoding for an unconstrained INTEGER")
    low, high = constraint.value_bounds()
    if low == 0 and high is None:
        return None
    for width, (lo, hi) in (
        (1, (0, 255)),
        (2, (0, 65535)),
        (4, (0, 4294967295)),
        (8, (0, 18446744073709551615)),
        (4, (-2147483648, 2147483647)),
    ):
        if (low, high) == (lo, hi):
            return width
    raise Asn1Error(f"cgen: the byte rule has no width for INTEGER ({low}..{high})")


def _ctype_range(ctype: str) -> tuple[int, int]:
    bits = int("".join(ch for ch in ctype if ch.isdigit()))
    if ctype.startswith("u"):
        return 0, (1 << bits) - 1
    return -(1 << (bits - 1)), (1 << (bits - 1)) - 1


def _number_of(sym: str, seen) -> str:
    """The C constant `sym` (`P_number_of`) of what a REAL's constraint lets through, `seen`."""
    from .values import integer_text

    parts, ends = [], {}

    def extent(value: int) -> str:
        if value not in ends:
            bits = value.bit_length()
            top = value >> (bits - 64) if bits > 64 else value << (64 - bits)
            more = int(bits > 64 and value & ((1 << (bits - 64)) - 1) != 0)
            text = integer_text(value) if bases & 2 else ""
            ends[value] = f"&{sym}_{len(ends)}"
            parts.append(
                f"static const P_extent {ends[value][1:]} = "
                f'{{{bits}u, {top}ULL, {more}, "{text}", {len(text)}u}};\n'
            )
        return ends[value]

    low, high = seen.mantissa
    bases = sum(bit for base, bit in ((2, 1), (10, 2)) if seen.base[0] <= base <= seen.base[1])
    signs = []  # each sign's bases, and the least and the most of its mantissas without it
    for least, most in (
        (low, high),
        (None if high is None else -high, None if low is None else -low),
    ):
        some = seen.numbers and (most is None or most > 0)
        signs.append(
            (
                f"{bases if some else 0}u",
                "NULL" if not some or least is None or least <= 1 else extent(least),
                "NULL" if not some or most is None else extent(most),
            )
        )
    held = sum(bit for key, bit in _REAL_HELD.items() if key in seen.specials)
    # An exponent of a value here is within 10^17 of zero, so a bound past 2^62 is as good as one there.
    far = 1 << 62
    elo, ehi = (
        default if end is None else max(-far, min(far, end))
        for end, default in zip(seen.exponent, (-far, far))
    )
    fields = ", ".join(f"{{{', '.join(each)}}}" for each in zip(*signs))
    return "".join(parts) + (
        f"static const P_number_of {sym} = {{{held}u, {fields}, {_c_int(elo)}, {_c_int(ehi)}}};"
    )


def _c_int(value: int) -> str:
    """A C integer literal of `value` that is never an out-of-range constant."""
    if value == -(1 << 63):
        return "(-9223372036854775807 - 1)"
    if value < 0:
        return f"({value}LL)"
    return f"{value}ULL" if value > (1 << 63) - 1 else f"{value}LL"


def _each_char(end: str, code: str, first: str = "0") -> str:
    """`code` run for each unit `c` in [`first`, `end`): a string's characters, or a fragment's."""
    return (
        f"  {{\n    size_t c;\n    for (c = {first}; c < {end}; c++) {{\n"
        + _indent(code)
        + "    }\n  }\n"
    )


def _unused(name: str, body: str) -> str:
    """`(void)name;` when `body` never names `name` -- the cursor pointer of a SEQUENCE whose every
    member is constructed, reached only through the calls' write-back, or the value of a SEQUENCE
    with no components -- since an unused one is an error under the -Wall -Wextra -Werror these
    files are held to. A member that has the name, `v->r` or `v->u.r`, is another."""
    return "" if re.search(rf"(?<!->)(?<!\.)\b{name}\b", body) else f"  (void){name};\n"


#: The most bits one P_put or P_get carries: a 64-bit word less the 7 a cursor can already sit
#: into its octet.
_BITS_PER_CALL = 57


def _bit_chunks(bits: list) -> list[list]:
    """`bits`, in order, cut into the runs one P_put or P_get carries."""
    return [bits[i : i + _BITS_PER_CALL] for i in range(0, len(bits), _BITS_PER_CALL)]


def _no_value(low, high) -> bool:
    """Whether `low` to `high`, the bounds of a root, hold nothing, as those of `(3 ^ 4, ..., 3)` do."""
    return low is not None and high is not None and low > high


def _root_test(var: str, low, high, k: "CType") -> str:
    """The C test that `var`, an `int64_t`, lies in an extensible INTEGER's root (X.691 13.1).

    Either bound may be absent -- `(0..MAX, ...)` has no upper one -- and is then no test at
    all; a root with neither is every value. The C type of an extensible INTEGER is `int64_t`
    (its extension can reach past any root), so a root bound outside it has no C spelling the
    comparison could use, and the type is refused rather than compared through a conversion."""
    for bound in (low, high):
        if bound is not None and not -(1 << 63) <= bound <= (1 << 63) - 1:
            raise Asn1Error(
                f"cgen: {k.cname or 'an extensible INTEGER'}'s root bound {bound} is outside "
                f"int64_t, the C type an extensible INTEGER is carried in"
            )
    tests = []
    if low is not None:
        tests.append(f"{var} >= {low if low > -(1 << 63) else _c_int(low)}")
    if high is not None:
        tests.append(f"{var} <= {high}")
    return " && ".join(tests) if tests else "1"


def _indent(code: str) -> str:
    return "".join(("  " + line) if line.strip() else line for line in code.splitlines(True))


# --- the header: types ----------------------------------------------------------------------


def _type_decls(model: CModel) -> str:
    P = model.prefix
    out = [
        f"typedef struct {{ const uint8_t *p; size_t n; }} {P}octets;\n",
        f"typedef struct {{ const uint8_t *p; size_t n; }} {P}bits; /* n: bits */\n",
        f"typedef struct {{ uint8_t *base; size_t cap; size_t used; }} {P}arena;\n",
    ]
    if model.later:
        out.append(
            "/* An alternative that a later version added to a CHOICE, whose `tag` is then the constant `..._later_`.\n"
            " * `key` tells it from the others in the `syntax` that it came in: in PER its index among the additions, up\n"
            " * to 64 bits, and in COER, DER and BER its tag, the class in the highest two bits and the number, up to 32\n"
            " * bits. `o` is its encoding: what the open type around it holds in PER, an octet at least, and in COER; and\n"
            " * in DER and BER all of it, with the tag and the length. */\n"
            f"typedef struct {{ uint64_t key; {P}octets o; uint32_t syntax; }} {P}later;\n"
        )
    held = {c.kind for c in model.held()}
    for time in _TIMES.values():  # a DATE-TIME has the other two in it
        if time.name in held or "date_time" in held:
            out.append(f"typedef struct {{ {time.members.replace('{P}', P)} }} {P}{time.name};\n")
    if "duration" in held:
        out.append(
            "/* A DURATION: the elements that it has, and as many digits behind the stop of the last of them as\n"
            f" * `number_of_digits` says, 0 where there is no stop. */\ntypedef struct {{\n"
            f"  uint8_t {_elements('has_@', ', ')};\n  uint64_t {', '.join(DURATION_ELEMENTS)};\n"
            f"  uint64_t number_of_digits, fractional_value;\n}} {P}duration;\n"
        )
    for c in model.structs():
        out.append(f"typedef struct {P}{c.cname} {P}{c.cname};\n")
    constants: set[str] = set()
    for c in model.structs():
        out.append(_struct_def(model, c, constants))
    return "".join(out)


def _member_decl(model: CModel, m: CMember) -> str:
    P = model.prefix
    k = m.kind
    if k.kind == "null":
        return ""
    if k.kind in ("seq", "choice", "seqof", "octfix"):
        star = "*" if m.pointer else ""
        return f"{P}{k.cname} {star}{m.field};"
    if k.kind in _AS_OCTETS:
        return f"{P}octets {m.field};"
    if k.kind == "bits":
        return f"{P}bits {m.field};"
    return f"{k.ctype} {m.field};"


def _struct_def(model: CModel, c: CType, constants: set[str]) -> str:
    """The struct of `c`, behind its constants. `constants` are the names of those that the file has, for
    `a-b` of the CHOICE `S-c` and `b` of the CHOICE `S-c-a` would have one."""
    P = model.prefix

    def constant(name: str, value: int) -> str:
        name = f"{P.upper()}{c.cname}_{name}"
        while name in constants:
            name += "_"
        constants.add(name)
        return f"#define {name} {value}u\n"

    if c.kind == "octfix":
        unused = "" if c.size else " /* C has no array of none */"
        return f"struct {P}{c.cname} {{ uint8_t b[{c.size or 1}];{unused} }};\n"
    if c.counted:
        return f"struct {P}{c.cname} {{ size_t n; }};\n"
    if c.kind == "seqof":
        return f"struct {P}{c.cname} {{ size_t n; {_member_ctype(model, c.element)} *v; }};\n"
    if c.kind == "seq":
        lines = []
        consts = []
        for m in c.members:
            if m.optional:
                lines.append(f"  uint8_t has_{m.field};")
            decl = _member_decl(model, m)
            if decl:
                lines.append(f"  {decl}")
            if m.keys:  # X.682 10.19: which row's type the octets decoded as, and its value
                lines.append(f"  uint32_t {m.field}_sel;")
                held = [t for t in m.contained if t is not None]
                if held:
                    alts = " ".join(f"{P}{t.cname} *{t.cname};" for t in held)
                    lines.append(f"  union {{ {alts} }} {m.field}_val;")
                for sel, t in enumerate(m.contained, 1):
                    name = t.cname if t is not None else "NULL_"
                    consts.append(constant(f"{m.field}_{name}", sel))
        if not lines:
            lines.append("  uint8_t empty_;")
        return "".join(consts) + f"struct {P}{c.cname} {{\n" + "\n".join(lines) + "\n};\n"
    if c.kind == "choice":
        consts = "".join(constant(m.field, i) for i, m in enumerate(c.members))
        lines = [f"    {d}" for d in (_member_decl(model, m) for m in c.members) if d]
        later = model.later_in(c)
        if later is not None:  # no ASN.1 name has a `_`, or ends in what would be one
            consts += constant("later_", later)
            lines.append(f"    {P}later later_;")
        if not lines:
            lines.append("    uint8_t empty_;")
        return (
            consts
            + f"struct {P}{c.cname} {{\n  uint32_t tag;\n  union {{\n"
            + "\n".join(lines)
            + "\n  } u;\n};\n"
        )
    raise Asn1Error(f"cgen: {c.kind} is not a struct")  # pragma: no cover


# --- equality (for differential tests) --------------------------------------------------------


def _eq_functions(model: CModel, only=None, static: bool = False) -> str:
    """`P_eq_<type>` for every struct (`only` names a subset): public for a differential test,
    or static where a constructed DEFAULT needs its type's equality and the file exports none."""
    P = model.prefix
    out = []
    structs = [c for c in model.structs() if c.kind != "octfix" and (only is None or id(c) in only)]
    lead = "static int" if static else "int"
    for c in structs:
        out.append(f"{lead} {P}eq_{c.cname}(const {P}{c.cname} *x, const {P}{c.cname} *y);\n")
    for c in structs:
        body = []
        if c.kind == "seq":
            for m in c.members:
                cond = _eq_member(model, m, f"x->{m.field}", f"y->{m.field}")
                if m.keys:
                    cond = _eq_contained(model, m, cond)
                if m.optional:
                    body.append(f"  if (x->has_{m.field} != y->has_{m.field}) return 0;\n")
                    if cond:
                        body.append(f"  if (x->has_{m.field} && !({cond})) return 0;\n")
                elif cond:
                    body.append(f"  if (!({cond})) return 0;\n")
        elif c.kind == "choice":
            body.append("  if (x->tag != y->tag) return 0;\n  switch (x->tag) {\n")
            for i, m in enumerate(c.members):
                cond = _eq_member(model, m, f"x->u.{m.field}", f"y->u.{m.field}")
                body.append(f"  case {i}u: return {cond or '1'};\n")
            if model.later_in(c) is not None:
                same = "P_later_same(&x->u.later_, &y->u.later_)"
                body.append(f"  case {model.later_in(c)}u: return {same};\n")
            body.append("  default: return 0;\n  }\n")
        elif c.counted:
            body.append("  if (x->n != y->n) return 0;\n")
        else:
            cond = _eq_member(model, c.element, "x->v[i]", "y->v[i]")
            body.append(
                "  size_t i;\n  if (x->n != y->n) return 0;\n"
                f"  for (i = 0; i < x->n; i++) if (!({cond or '1'})) "
                + ("break;\n" if c.setof else "return 0;\n")
            )
            if c.setof:  # no order: each element as often in the one as in the other
                own = _eq_member(model, c.element, "x->v[j]", "x->v[i]") or "1"
                other = _eq_member(model, c.element, "y->v[j]", "x->v[i]") or "1"
                body.append(
                    "  if (i == x->n) return 1;\n  for (i = 0; i < x->n; i++) {\n"
                    "    size_t j, a = 0u, b = 0u;\n    for (j = 0; j < x->n; j++) {\n"
                    f"      if ({own}) a++;\n      if ({other}) b++;\n    }}\n"
                    "    if (a != b) return 0;\n  }\n"
                )
        if not body:  # every value of it is one
            body.append("  (void)x;\n  (void)y;\n")
        out.append(
            f"{lead} {P}eq_{c.cname}(const {P}{c.cname} *x, const {P}{c.cname} *y) "
            f"{{\n" + "".join(body) + "  return 1;\n}\n"
        )
    return "".join(out)


def _eq_contained(model: CModel, m: CMember, octets: str) -> str:
    """Whether two open types are equal: by the values they contain where both name them (`_sel`),
    which an encoder writes in place of the octets, and else by the octets."""
    x, y = f"x->{m.field}", f"y->{m.field}"
    each = []
    for sel, t in enumerate(m.contained, 1):
        if t is None:
            each.append(f"{x}_sel == {sel}u")
            continue
        a, b = (f"{side}_val.{t.cname}" for side in (x, y))
        each.append(
            f"({x}_sel == {sel}u && {a} != NULL && {b} != NULL && "
            f"{model.prefix}eq_{t.cname}({a}, {b}))"
        )
    return (
        f"({x}_sel != 0u && {y}_sel != 0u) ? {x}_sel == {y}_sel && ({' || '.join(each)}) : "
        f"({octets})"
    )


def _contents(kind):
    """Each contents constraint that the type `kind` has: the string it is on, the type that this contains and the
    rules it names. That is `kind` itself, or by an inner type constraint a string in it (X.680 51.8)."""
    from .constraints import Containing, WithComponent, WithComponents, parts_of
    from .schema import (
        Choice,
        Primitive,
        Sequence,
        SequenceOf,
        Set,
        SetOf,
        flat_components,
        resolve,
    )

    if isinstance(kind, Primitive) and kind.contains is not None:
        yield kind, kind.contains, kind.encoded_by
    todo = [(kind, kind.constraint)] if getattr(kind, "constraint", None) is not None else []
    while todo:
        on, held = todo.pop()
        on = resolve(on)
        if isinstance(held, Containing):
            if isinstance(on, Primitive) and held.type is not None:
                yield on, held.type, held.encoded_by
        elif isinstance(held, WithComponents) and isinstance(on, (Sequence, Set, Choice)):
            parts = on.alternatives if isinstance(on, Choice) else on.components
            types = {part.name: part.type for part in flat_components(parts)}
            todo += [
                (types[name], inner)
                for name, inner, _word in held.components
                if inner is not None and name in types
            ]
        elif isinstance(held, WithComponent) and isinstance(on, (SequenceOf, SetOf)):
            todo.append((on.element, held.inner))
        elif held is not None:
            todo += [(on, part) for part in parts_of(held)]


def _member_ctype(model: CModel, m: CMember) -> str:
    """Member `m`'s C type as a declaration spells it (the emitter's `_ctype_decl`)."""
    k = m.kind
    if k.kind in ("seq", "choice", "seqof", "octfix"):
        return f"{model.prefix}{k.cname}"
    if k.kind in _AS_OCTETS:
        return f"{model.prefix}octets"
    if k.kind == "bits":
        return f"{model.prefix}bits"
    if k.kind == "null":
        return "uint8_t"
    return k.ctype


def _struct_closure(k: CType, out: dict) -> None:
    """Every struct `k` is or holds by value or by pointer: the equality functions one needs."""
    if id(k) in out or k.kind not in ("seq", "choice", "seqof"):
        return
    out[id(k)] = k
    for m in k.members:
        _struct_closure(m.kind, out)
        for t in m.contained:
            if t is not None:
                _struct_closure(t, out)
    if k.element is not None:
        _struct_closure(k.element.kind, out)


def _default_constants(model: CModel, equality: bool, rules) -> str:
    """Each DEFAULT's value as a static constant, one for each rule where they differ, and -- when
    the file exports no equality -- the static equality functions a constructed default is
    compared with."""
    if not model._defaults:
        return ""

    writer = _DefaultWriter(model, None, f"{model.prefix}dfl")
    consts = []
    for m in (m for m in model._defaults if m.default and m.kind.kind != "null"):
        for rule in rules[:1] if m.default_in is None else rules:
            writer.rule = rule
            writer.resolves = rule != "der"  # as the decoders do: DER's leaves the octets
            symbol, init = _default_sym(m, rule), writer._init(m, _default_value(m, rule))
            consts.append(f"static const {_member_ctype(model, m)} {symbol} = {init};\n")
    # The nested data keeps the writer's spelling: an element array behind a struct's non-const
    # pointer cannot itself be const without a cast.
    text = "".join(writer.decls) + "".join(consts)
    needs: dict = {}
    for m in model._defaults:
        _struct_closure(m.kind, needs)
        for t in m.contained if m.told_by else ():
            if t is not None:
                _struct_closure(t, needs)
    if needs and not equality:
        text += _eq_functions(model, only=needs, static=True)
    for c in model.structs():
        for m in (m for m in c.members if m.told_by):
            text += "".join(_told_constants(model, c, m, rule) for rule in rules)
    return text


def _told_constants(model: CModel, c: CType, m: CMember, rule) -> str:
    """The DEFAULT of `m`, a member of `c`, that the components beside it tell the type of, as `rule` has
    it: a constant for each key that it is a value by, the function `<sym>` that finds the one for `v`, NULL
    where there is none, and `<sym>_at`, whether `v` is at it."""
    sym, T = _default_sym(m, rule), f"{model.prefix}{c.cname}"

    writer = _DefaultWriter(model, rule, f"{sym}_v")
    held = CMember("v", CType("seq", c.asn1, members=[m]))
    out, tests = [], []
    # Of DER's codec, which resolves nothing, the DEFAULT is the schema's octets by every key.
    for key in m.told_keys if rule != "der" else ((),):
        beside = {g.name: value for g, value in zip(m.told_by, key)}
        value = _told_default(m, rule, beside)
        if m.name not in value:
            continue
        held.kind.members = [*m.told_by[: len(key)], m]
        name = f"{sym}_{len(tests)}"
        out.append(f"static const {T} {name} = {writer._init(held, {**beside, **value})};\n")
        test = [f"v->has_{g.field}" for g in m.told_by[: len(key)] if g.optional]
        test += [f"v->{g.field} == {_c_int(value)}" for g, value in zip(m.told_by, key)]
        tests.append((" && ".join(test), name))
    found = "".join(f"  {f'if ({test}) ' if test else ''}return &{name};\n" for test, name in tests)
    if not any(test for test, _ in tests):
        found = "  (void)v;\n" + found
    if all(test for test, _ in tests):  # none of them is the DEFAULT by every key
        found += "  return NULL;\n"
    same = _eq_member(model, m, f"x->{m.field}", f"y->{m.field}")
    same = _eq_contained(model, m, same) if m.keys else same
    return (
        "".join(writer.decls + out)
        + f"static const {T} *{sym}(const {T} *v) {{\n{found}}}\n"
        + f"static int {sym}_at(const {T} *x) {{\n  const {T} *y = {sym}(x);\n"
        + f"  return y != NULL && ({same});\n}}\n"
    )


def _eq_member(model: CModel, m: CMember, a: str, b: str) -> str:
    P = model.prefix
    k = m.kind
    if k.kind == "null":
        return ""
    if k.kind == "octfix":
        return f"memcmp({a}.b, {b}.b, {k.size}) == 0"
    if k.kind in _AS_OCTETS:
        return f"{a}.n == {b}.n && ({a}.n == 0u || memcmp({a}.p, {b}.p, {a}.n) == 0)"
    if k.kind in _TIME_OF:
        return " && ".join(f"{a}.{n} == {b}.{n}" for n, _digits in _TIME_OF[k.kind].numbers)
    if k.kind == "duration":
        return f"P_duration_same(&{a}, &{b})"
    if k.kind == "real":
        return f"P_real_same({a}, {b})"
    if k.kind == "bits" and k.asn1.named_bits:
        return f"P_bits_same({a}.p, {a}.n, {b}.p, {b}.n)"
    if k.kind == "bits":
        return (
            f"{a}.n == {b}.n && ({a}.n == 0u || "
            f"memcmp({a}.p, {b}.p, ({a}.n >> 3) + (({a}.n & 7u) != 0u)) == 0)"
        )
    if k.kind in ("seq", "choice", "seqof"):
        if m.pointer:
            return f"{a} != NULL && {b} != NULL && {P}eq_{k.cname}({a}, {b})"
        return f"{P}eq_{k.cname}(&{a}, &{b})"
    if k.kind == "enum" and model.later and k.extensible:
        first = f"(uint64_t){_later_items(k)[0]}"
        return f"P_item_same((uint64_t){a} - {first}, (uint64_t){b} - {first})"
    return f"{a} == {b}"


# --- static values (Python value -> C initializer) --------------------------------------------


class ValueWriter:
    """Writes Python values of the model's types as static C data: `define(name, root, value)`
    returns the declarations that make `name` a `const` value of that root type. Octets in open types
    are taken as they are; `rule` is the one a value will be written by, whose octets are then in the
    open types of a DEFAULT that the value leaves out. A value outside its constraint is written, for an
    encoder to refuse; one that the C type would hold as another value is refused here."""

    #: Whether `<name>.resolved` in a value, which a decoder puts there, names the contained value too.
    resolves = False
    #: What points to no octets.
    nothing = "NULL"

    def __init__(self, model: CModel, rule=None):
        self.m = model
        self.rule = rule
        self.decls: list[str] = []
        self._n = 0

    def _sym(self) -> str:
        self._n += 1
        return f"{self.m.prefix}d{self._n}"

    def define(self, name: str, root: str, value) -> str:
        c = self.m.root_type(root)
        if c.wrapper:  # a primitive root: its value is the one member's
            value = {"value": value}
        init = self._init(CMember("root", c), value)
        self.decls.append(f"static const {self.m.prefix}{c.cname} {name} = {init};\n")
        return "".join(self.decls)

    def _contained(self, m: CMember, siblings: dict, inner) -> list[str]:
        """An open type given as `Contained`: `_sel` the row its governing siblings select and
        `_val` the contained value, as an encoder writes it (`CModel._contained`)."""
        key = tuple(siblings.get(g.name) for g in m.governing)
        sel = next((s for k, s in m.keys if k == key), None)
        if sel is None:
            raise Asn1Error(f"cgen: {m.name}'s governing values {key} select no row C resolves")
        t = m.contained[sel - 1]
        parts = [f".{m.field}_sel = {sel}u"]
        if t is not None:
            sym = self._sym()
            held = {"value": inner} if t.wrapper else inner
            self.decls.append(
                f"static {self.m.prefix}{t.cname} {sym} = {self._init(CMember('v', t), held)};\n"
            )
            parts.append(f".{m.field}_val.{t.cname} = &{sym}")
        return parts

    def _init(self, m: CMember, value) -> str:
        from .schema import RESOLVED_SUFFIX, Contained, Later

        P = self.m.prefix
        k = m.kind
        if isinstance(value, Contained):  # no table's key here: C has the octets alone
            raise Asn1Error(f"cgen: C carries what {m.name} contains as octets, not as a value")
        if m.pointer:
            sym = self._sym()
            inner = self._init(CMember(m.name, k), value)
            self.decls.append(f"static {P}{k.cname} {sym} = {inner};\n")
            return f"&{sym}"
        if k.kind == "seq":
            parts = []
            for mm in k.members:  # what is left out has its DEFAULT, as a decoder gives it
                if mm.told_by and mm.name not in value:
                    value = {**value, **_told_default(mm, self.rule, value)}
            for mm in k.members:
                if mm.optional:
                    parts.append(f".has_{mm.field} = {1 if mm.name in value else 0}")
                held = value.get(mm.name)
                if mm.default and mm.name not in value:
                    held = _default_value(mm, self.rule)
                if isinstance(held, Contained) and mm.keys:
                    parts += self._contained(mm, value, held.value)
                elif (mm.name in value or mm.default) and mm.kind.kind != "null":
                    parts.append(f".{mm.field} = {self._init(mm, held)}")
                    if mm.keys and self.resolves and f"{mm.name}{RESOLVED_SUFFIX}" in value:
                        parts += self._contained(mm, value, value[f"{mm.name}{RESOLVED_SUFFIX}"])
            return "{" + ", ".join(parts) + "}" if parts else "{0}"
        if k.kind == "choice":
            name, inner = value
            if isinstance(name, Later):
                return self._alternative(k, name, inner)
            index = next(i for i, mm in enumerate(k.members) if mm.name == name)
            mm = k.members[index]
            if mm.kind.kind == "null":
                return f"{{.tag = {index}u}}"
            return f"{{.tag = {index}u, .u.{mm.field} = {self._init(mm, inner)}}}"
        if k.counted:
            return f"{{{len(value)}u}}"
        if k.kind == "seqof":
            items = list(value)
            if not items:
                return "{0, NULL}"
            sym = self._sym()
            et = _member_ctype(self.m, k.element)
            body = ", ".join(self._init(k.element, item) for item in items)
            self.decls.append(f"static {et} {sym}[] = {{{body}}};\n")
            return f"{{{len(items)}u, {sym}}}"
        if k.kind == "octfix":
            data = bytes(value)
            if len(data) != k.size:  # C fills what an array is not given with zeros
                raise Asn1Error(f"cgen: {m.name} has {k.size} octets, not {len(data)}")
            return "{{" + (", ".join(f"0x{b:02x}" for b in data) or "0") + "}}"
        if k.kind == "bits":
            data = bytes(value.octets)
            if not data:
                return f"{{{self.nothing}, 0u}}"
            sym = self._sym()
            self.decls.append(
                f"static const uint8_t {sym}[] = {{{', '.join(f'0x{b:02x}' for b in data)}}};\n"
            )
            return f"{{{sym}, {value.bit_length}u}}"
        if k.kind in _AS_OCTETS:
            data = _value_octets(k, value)
            if not data:
                return f"{{{self.nothing}, 0u}}"
            sym = self._sym()
            self.decls.append(
                f"static const uint8_t {sym}[] = {{{', '.join(f'0x{b:02x}' for b in data)}}};\n"
            )
            return f"{{{sym}, {len(data)}u}}"
        if k.kind in _TIME_OF:
            time, numbers = _TIME_OF[k.kind], [int(n) for n in re.findall("[0-9]+", value)]
            if len(numbers) != len(time.numbers) or time.notation.format(*numbers) != value:
                raise Asn1Error(f"cgen: {m.name} is {value!a}, which is no notation of its type")
            of = dict(zip((n for n, _digits in time.numbers), numbers))
            return "{" + ", ".join(f".{n} = {v}u" for n, v in of.items()) + "}"
        if k.kind == "duration":
            # As a decoder gives it, which a DEFAULT is for one that is not there: no zero element but the last.
            parts = duration_parts(canonical_time(Universal.DURATION, value))
            of = {element: int(digits) for element, digits, _fraction in parts}
            fraction = parts[-1][2]
            if fraction:
                of |= {"number_of_digits": len(fraction), "fractional_value": int(fraction)}
            if max(of.values()) >> 64:
                raise Asn1Error(f"cgen: {m.name} is {value!a:.80}, which its C type does not hold")
            there = [f".has_{element} = 1" for element, _digits, _fraction in parts]
            return "{" + ", ".join(there + [f".{n} = {v}u" for n, v in of.items()]) + "}"
        if k.kind == "real" and not math.isfinite(value):  # <math.h>'s macros, no libm
            return "NAN" if value != value else "INFINITY" if value > 0 else "-INFINITY"
        if k.kind == "real":  # C99's hexadecimal floating constant: the value exactly
            return f"{float(value).hex()}{'f' if k.ctype == 'float' else ''}"
        if k.kind == "bool":
            return "1" if value else "0"
        if k.kind == "enum":
            value = self._item(m, value)
        if k.kind in ("int", "enum"):
            low, high = _ctype_range(k.ctype)
            if not low <= int(value) <= high:  # C keeps the low bits of what its type does not hold
                raise Asn1Error(f"cgen: {m.name} is {k.ctype}, which does not hold {int(value)}")
            return (
                _c_int(int(value)) if k.kind == "int" or k.ctype == "int64_t" else f"{int(value)}u"
            )
        raise Asn1Error(f"cgen: no initializer for {k.kind}")  # pragma: no cover

    def _item(self, m: CMember, value) -> int:
        """The number that C has for the item `value` of the ENUMERATED `m` (`_later_items`)."""
        from .schema import Later

        stand = self.m.later and m.kind.extensible
        first = _later_items(m.kind)[1]
        if isinstance(value, Later):
            syntaxes = list(_SYNTAXES)[: _ITEM_NUMBERS // _LATER_ITEMS if stand else 0]
            if value.syntax not in syntaxes or not 0 <= value.key < _LATER_ITEMS:
                raise Asn1Error(f"cgen: {m.name} is {value}, for which no number of C's stands")
            return first + syntaxes.index(value.syntax) * _LATER_ITEMS + value.key
        if stand and value >= first:
            raise Asn1Error(f"cgen: {m.name} is {value}, which stands for an item that PER sent")
        return value

    def _alternative(self, c: CType, later, octets) -> str:
        """The initializer of the CHOICE `c` with the alternative `later`, which a later version added, and what the
        encoding had for it."""
        at, by_index = self.m.later_in(c), isinstance(later.key, int)
        if at is None or later.syntax not in _SYNTAXES or by_index != ("PER" in later.syntax):
            raise Asn1Error(f"cgen: {c.cname} is {later}, for which C has no value")
        key = later.key if by_index else _tag_key(later.key)
        if not (0 <= key < 1 << 64 and (by_index or later.key.number <= MAX_TAG_NUMBER)):
            raise Asn1Error(f"cgen: {c.cname} is {later}, past what C has the bits for")
        syntax = list(_SYNTAXES).index(later.syntax) + 1
        held = self._init(CMember("later_", CType("octvar", None)), octets)
        return f"{{.tag = {at}u, .u.later_ = {{UINT64_C(0x{key:x}), {held}, {syntax}u}}}}"


class _DefaultWriter(ValueWriter):
    """`ValueWriter` for the constants of DEFAULTs. One of no octets points to some all the same: compilers warn
    of a NULL in the comparison with it, whose length says that it is not looked at."""

    nothing = '(const uint8_t *)""'

    def __init__(self, model: CModel, rule, symbol: str):
        super().__init__(model, rule)
        self.resolves = rule != "der"  # as the decoders do: DER's leaves the octets
        self._symbol = symbol

    def _sym(self) -> str:
        self._n += 1
        return f"{self._symbol}{self._n}"


# --- the whole file ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CSource:
    """A generated translation unit: `header` declares the types and entry points, `source`
    defines them (it includes nothing of its own beyond the C library headers)."""

    header: str
    source: str
    entry_points: tuple[str, ...]
    header_name: str = ""
    #: The runtime/c sources a build links beside this one: `bcir_runtime.c` when a UTF-8 string
    #: type is validated by the one UTF-8 rail (`bcir_utf8_valid`), `bcir_asn1.c` (X.690's TLV
    #: walker, whose header the source includes: build with `-I runtime/c`) for the `der` rule,
    #: and nothing otherwise.
    links: tuple[str, ...] = ()


def generate(
    types: dict,
    roots,
    *,
    prefix: str,
    rules,
    equality: bool = False,
    sinks=None,
    wide: bool = False,
    basic: bool = False,
    later: bool = False,
) -> CSource:
    """Compile `roots` (type names in `types`) to C for every rule in `rules`. `sinks` maps a
    root that is a SEQUENCE OF INTEGER to a C integer type: each PER and COER rule then also
    decodes it straight into a caller's array of that type (`<rule>_decode_<T>_into`, IF-5c).
    `wide` carries every unconstrained INTEGER as its octets (`P_octets`), with no 64-bit bound.
    `basic` gives every PER rule a second decoder, `<rule>_decode_basic_<T>`, that reads BASIC-PER.
    `later` gives what a later version added to a CHOICE or an ENUMERATED a value, which is sent on as it came (X.680
    6), where without it the decoder answers P_E_LIMIT; and with `basic`, every PER rule a second encoder,
    `<rule>_encode_basic_<T>`, that sends on what the second decoder read too."""
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", prefix):
        raise Asn1Error(f"cgen: prefix {prefix!r} is not a C identifier prefix")
    from .cgen_der import DER, DER_IO, DerEmitter
    from .schema import MAX_EMPTY_ELEMENTS

    model = CModel(types, roots, prefix, wide=wide, later=later)
    emitters = [DerEmitter(model) if rule == DER else _Emitter(model, rule) for rule in rules]
    der = any(isinstance(e, DerEmitter) for e in emitters)
    marks = any(e.marks for e in emitters)
    empties = {e.R for e in emitters if e.empties}
    for e in emitters:
        e.keeps_marks = marks and e.per
        e.basic = basic and e.per
        e.counts_empty = e.R in empties
    if basic and not any(e.basic for e in emitters):
        raise Asn1Error("cgen: a reader of BASIC-PER is of a PER rule, and none of `rules` is one")
    names = [e.rname for e in emitters]
    if len(set(names)) != len(names):
        raise Asn1Error(f"cgen: two rules share a name: {names}")

    # A codec's entry points are named for, and take, the root's C type: a primitive root
    # (`CMSVersion ::= INTEGER`) generated `int prefix_coer_encode_(const prefix_ *v, ...)`,
    # C that does not compile (IF-3's cgen differential found 82 such roots). Each takes its
    # one-member struct now (`CModel.root_type`, IF-4f).
    entry = []
    proto = []
    for e in emitters:
        for _name, c in model.codec_roots():
            T = f"{prefix}{c.cname}"
            entry += [f"{prefix}{e.rname}_encode_{c.cname}", f"{prefix}{e.rname}_decode_{c.cname}"]
            proto.append(
                f"int {prefix}{e.rname}_encode_{c.cname}(const {T} *v, uint8_t *out, "
                f"size_t cap, size_t *len);\n"
            )
            proto.append(
                f"int {prefix}{e.rname}_decode_{c.cname}(const uint8_t *in, size_t len, "
                f"{T} *v, {prefix}arena *a);\n"
            )
            if isinstance(e, DerEmitter):  # DER in, beside BER in
                entry.append(f"{prefix}der_decode_der_{c.cname}")
                proto += e.extra_prototypes(c)
            if e.basic:  # BASIC-PER in, beside CANONICAL-PER in
                entry.append(e.basic_entry(c))
                proto.append(
                    proto[-1].replace(f"_decode_{c.cname}(", f"_decode_basic_{c.cname}(", 1)
                )
            if e.sends_basic:
                entry.append(e.basic_entry(c, "encode"))
                proto.append(
                    proto[-3].replace(f"_encode_{c.cname}(", f"_encode_basic_{c.cname}(", 1)
                )
            in_bits = e.bit_entries(c)
            entry += in_bits
            proto += [f"{signature};\n" for signature in in_bits.values()]
    sink_bodies = []  # IF-5c: the typed sinks' entry points, declared with the rest
    for name, sink in (sinks or {}).items():
        if name not in model.roots:
            raise Asn1Error(f"cgen: a typed sink names {name!r}, which is no root")
        for e in emitters:
            if e.rule in (COER, UPER, APER):
                public, sig, code = e.sink_entry(name, sink)
                entry.append(public)
                proto.append(sig)
                sink_bodies.append(code)
    guard = f"{prefix.upper()}H"
    up = prefix.upper()
    statuses = (
        "/* Statuses. Every generated entry point returns one; nothing else leaves a decoder. */\n"
        f"#define {up}OK 0\n"
        f"#define {up}E_SPACE 1     /* the output buffer is too small */\n"
        f"#define {up}E_TRUNC 2     /* the input ends inside a value */\n"
        f"#define {up}E_MALFORMED 3 /* octets no canonical encoding of this type contains */\n"
        f"#define {up}E_VALUE 4     /* a value outside its type, handed to an encoder */\n"
        f"#define {up}E_LIMIT 5     /* the arena, the depth, or a length this codec carries */\n"
    )
    if any(e.sorts for e in emitters):
        statuses += (
            "/* An encoder allocates nothing. A value whose SET OFs are in the canonical order, as a decoder gives\n"
            " * them, needs the room of its encoding. Where one is not, encoders other than DER's take room in\n"
            " * the output buffer behind what they write: sixteen octets for each element of a SET OF while it\n"
            " * is written, and its encoding once more while it is put in order. */\n"
        )
    if any(e.basic for e in emitters):
        statuses += (
            "/* `decode_basic` is for octets of BASIC-PER (X.691): it reads what `decode` reads, and other\n"
            " * spellings of a value that `decode` refuses as malformed. A sender may choose to send a component\n"
            " * that is at its DEFAULT, and the elements of a SET OF in any order. And it is lenient in what a\n"
            " * sender may not: 0 bits at the end of named bits, an extension bit with no addition after it, and\n"
            " * a time in another of X.680's ways, which it holds as `decode` would have it, if it says how far it\n"
            " * is from UTC. The encoder writes one spelling, so what was read is not always written as it came. */\n"
        )
    if later:
        statuses += _later_words(up, any(e.sends_basic for e in emitters))
    if any(e.rule == UPER for e in emitters) and model.in_bit_strings:
        statuses += (
            "/* `encode_bits` and `decode_bits` are for a type that a BIT STRING contains. Its encoding there is not\n"
            " * padded to octets, and is one 0 bit for a value that takes none (X.691 11.1.3.2). `bits` is how many\n"
            " * there are, from the highest one of the first octet on. */\n"
        )
    if equality:
        proto += [
            f"int {prefix}eq_{c.cname}(const {prefix}{c.cname} *x, const {prefix}{c.cname} *y);\n"
            for c in model.structs()
            if c.kind != "octfix"
        ]
    header = (
        f"/* Generated by bcir.asn1.cgen -- do not edit. */\n#ifndef {guard}\n#define {guard}\n"
        + ("#include <math.h>\n" if model.nonfinite else "")  # INFINITY and NAN; no libm
        + "#include <stddef.h>\n#include <stdint.h>\n"
        + statuses
        + _type_decls(model)
        + "".join(proto)
        + f"#endif /* {guard} */\n"
    )
    library = _PRELUDE.replace("P_arena", f"{prefix}arena").replace("@MAXDEPTH@", str(MAX_DEPTH))
    library = library.replace("@MAXEMPTY@", str(MAX_EMPTY_ELEMENTS))
    library += _DURATION_IO + _BYTE_IO + _REAL_IO + _COER_IO + _UPER_IO
    if model.counts_later:
        library = _with_fields(library, "size_t later", "P_br", "P_pr")
    if any(e.basic for e in emitters):
        library = _with_fields(library, "int basic", "P_pr")
    if any(e.sends_basic for e in emitters):
        library = _with_fields(library, "int basic", "P_pw")
    library = _with_fields(library, "size_t *empty", *sorted(empties))
    library = _tagged(library, "empty", "P_pr" in empties)
    library = _tagged(library, "mark", marks)
    if marks:
        library = _with_fields(library, "size_t mark", "P_pw", "P_pr")
    if any(e.sorts for e in emitters):
        library = _with_fields(library, "int sort", "P_bw", "P_pw")
    if later:
        library += _LATER_IO
    if der:
        library += _tagged(DER_IO, "syntax", later)
    byte_rules = [r for r in rules if isinstance(r, ByteRule)]
    if byte_rules:
        if len({r.intx_max for r in byte_rules}) != 1:
            raise Asn1Error("cgen: byte rules in one file must share their IntX bound")
        library += f"#define P_INTX_MAX {byte_rules[0].intx_max}ULL\n" + _INTX_IO
    bodies = []
    for e in emitters:
        bodies += e.bodies()
        bodies += e.entry_points()
    bodies += sink_bodies
    body = []
    for e in emitters:
        body += e.prototypes()
    for e in emitters:
        body += e._alpha_tables()  # the alphabets the bodies named, before the bodies
    body += bodies
    code = _default_constants(model, equality, rules) + "\n".join(body)
    if equality:
        code += _eq_functions(model)
    links: tuple[str, ...] = ()
    if "bcir_utf8_valid(" in code:
        # The one UTF-8 rail (runtime/c/bcir_runtime.c), declared rather than copied: AGENTS.md's
        # rule against another copy of an algorithm that already has its C twin.
        code = "int bcir_utf8_valid(const uint8_t *s, size_t n);\n" + code
        links = ("bcir_runtime.c",)
    if der:  # X.690's structure is the C twin's (runtime/c/bcir_asn1.c), not a fourth copy
        links += ("bcir_asn1.c",)
    text = _used_helpers(library, code) + code
    # The runtime helpers are spelled with a `P_` stem; give them this file's prefix so two
    # generated files link together.
    text = _rename_helpers(text, prefix, up)
    if prefix == up:  # the constants', which the names of the types have too then
        constants = set(re.findall(r"^#define (\w+)", header + text, re.M))
        for c in model.structs():
            if prefix + c.cname in constants:
                raise Asn1Error(
                    f"cgen: with the prefix {prefix!r} a type and a constant are both called "
                    f"{prefix}{c.cname}: one with a small letter in it keeps them apart"
                )
    header_name = f"{prefix}codec.h"
    source = (
        f'/* Generated by bcir.asn1.cgen -- do not edit. */\n{_LAYOUT}#include "{header_name}"\n'
        + ('#include "bcir_asn1.h"\n' if der else "")
        + text
    )
    return CSource(
        header=header,
        source=source,
        entry_points=tuple(entry),
        header_name=header_name,
        links=links,
    )


def _later_words(up: str, basic: bool) -> str:
    """What the header of a file says of what a later version added, with the names that the C has for it."""
    text = (
        "/* What a later version of a type added to it has a value here, and is sent on in the transfer syntax that it\n"
        " * came in, in no other (X.680 6): to an encoder of another it is P_E_VALUE. That of DER takes what BER sent\n"
        " * where its octets are DER. An alternative of a CHOICE is the `later_` of its union. An item of an ENUMERATED\n"
        " * is its number, which COER, BER and DER send. PER sends its index among the additions, for which one of the\n"
        " * last 65536 numbers of the C type stands: the one that is 16384 * (P_SYNTAX_... - 1) + the index behind the\n"
        " * first of them. An index past 16383 is P_E_LIMIT, and so is an item that another rule sends with one of those\n"
        " * numbers. */\n"
    )
    text += "".join(f"#define P_SYNTAX_{c} {i}u\n" for i, c in enumerate(_SYNTAXES.values(), 1))
    text += "#define P_LATER_ITEM_U32 0xFFFF0000u\n#define P_LATER_ITEM_I64 (INT64_MAX - 0xFFFF)\n"
    if basic:
        text += (
            "/* What `decode` read is an encoding of the basic form too, so `encode_basic` sends it on as `encode` does.\n"
            " * It sends on what `decode_basic` read as well, which `encode` does not, since nothing here can hold that\n"
            " * to the canonical form. All else they write alike. */\n"
        )
    return text.replace("P_", up)


def _tagged(library: str, tag: str, kept: bool) -> str:
    """`library` with its lines tagged `@tag`, or without them: `mark` is on what its bit cursors do to
    keep where a first padding to an octet begins (`_Emitter.marks`), and `empty` on what the reader of a
    fragmented list does to count elements that take none (`_Emitter.empties`)."""
    if not kept:
        return "".join(line for line in library.splitlines(True) if f"@{tag} */" not in line)
    return library.replace(f" /* @{tag} */", "").replace(f": @{tag} */", " */")


def _with_fields(library: str, field: str, *cursors: str) -> str:
    """`library`, each of `cursors` with one `field` more: one that only some files' codecs ask for."""
    for name in cursors:
        if library.count(f" }} {name};") != 1:
            raise AssertionError(f"cgen: the cursor {name} is not as `_with_fields` knows it")
        library = library.replace(f" }} {name};", f" {field}; }} {name};")
    return library


def _used_helpers(library: str, code: str) -> str:
    """The parts of the runtime library `code` reaches, in library order.

    The library is split at top-level boundaries into chunks -- a function, a typedef, a
    macro, a whole preprocessor conditional -- and a chunk is kept when something kept names
    what it defines (a conditional defines every macro inside it). Macros and typedefs are kept
    whenever any kept chunk names them, so a file that never decodes UPER carries no bit
    reader at all, and `-Wunused-function` has nothing to say about what remains. A chunk that
    defines nothing (an include, a banner comment) is always kept."""

    chunks: list[str] = []
    current: list[str] = []
    depth = 0  # nesting of the top-level conditional being collected: `#if` to its `#endif`
    leading = False  # `current` is a comment so far, which belongs to the definition below it
    for line in library.splitlines(True):
        top = not current_is_open(current)
        starts = (
            depth == 0
            and top
            and line.startswith(("static ", "typedef ", "#define ", "#include", "#if", "/*"))
        )
        if starts and current and not (leading and not line.startswith("/*")):
            chunks.append("".join(current))
            current = []
        if starts:
            # A banner stands alone and is always kept; any other comment leads what follows.
            leading = line.startswith("/*") and not line.startswith("/* ---")
        current.append(line)
        if top and line.startswith("#if"):
            depth += 1
        elif top and line.startswith("#endif") and depth:
            depth -= 1
    if current:
        chunks.append("".join(current))

    def defines(text: str) -> set[str]:
        body = re.sub(r"\A(?:\s*/\*.*?\*/)*\s*", "", text, flags=re.S)  # past a leading comment
        if body.startswith("#if"):
            return set(re.findall(r"^#define (P_[A-Za-z0-9_]+)", body, re.M))
        m = (
            re.match(r"static[^(]*?\b(P_[A-Za-z0-9_]+)\s*\(", body)
            or re.match(r"#define (P_[A-Za-z0-9_]+)", body)
            or re.search(
                r"^.*\}\s*(P_[A-Za-z0-9_]+)\s*;", body if body.startswith("typedef") else "", re.M
            )
        )
        return {m.group(1)} if m else set()

    def uses(text: str) -> set[str]:
        # What a comment names keeps nothing: an entry point's comment that mentioned a helper
        # kept it in a file that never called it, and -Wunused-function failed the build (IF-5b).
        return set(_LIBRARY_NAME.findall(re.sub(r"/\*.*?\*/", " ", text, flags=re.S)))

    names = [defines(text) for text in chunks]
    defined = set().union(*names)
    wanted = uses(code) & defined
    changed = True
    while changed:
        changed = False
        for text, own in zip(chunks, names):
            if own & wanted:
                new = (uses(text) & defined) - wanted
                if new:
                    wanted |= new
                    changed = True
    return "".join(text for text, own in zip(chunks, names) if not own or own & wanted)


def current_is_open(lines: list[str]) -> bool:
    """Whether the chunk being collected is inside a brace (a function body in progress)."""
    depth = 0
    for line in lines:
        depth += line.count("{") - line.count("}")
    return depth > 0


#: A name of the library's, in the text of a file: with the stem at its start, and no member of a struct, which
#: is behind a `.` or `->` and is the module's own (the value that a type `P-row` selects is `v->x_val.P_row`).
_LIBRARY_NAME = re.compile(r"(?<!\.)(?<!->)\bP_[A-Za-z0-9_]+\b")


def _rename_helpers(text: str, prefix: str, up: str) -> str:
    """`text` with the file's prefix on every name of the library's: the upper-case one on every macro that it
    spells `P_UPPER` (statuses, bounds, P_HOT, the byte-swap words), the lower-case one on every function and
    type. Nothing that the generated file defines leaks an unprefixed name into the program that includes it."""

    def renamed(m) -> str:
        name = m.group()[2:]
        return (up if name == name.upper() else prefix) + name

    return _LIBRARY_NAME.sub(renamed, text)


__all__ = [
    "APER",
    "COER",
    "UPER",
    "ByteRule",
    "CModel",
    "CSource",
    "MAX_DEPTH",
    "ValueWriter",
    "generate",
]

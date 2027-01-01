"""The defined syntax of encoding objects: Rec. ITU-T X.692 (02/2021) clauses 20 to 25.

Each category of classes, and each class of encoding procedures, has a syntax of capital words and settings. Here they
are strings (`SYNTAX`): a capital word stands for itself, `name:type` for a setting, `name!` for a word whose presence
is the setting, and brackets for what may be left out. One reader takes them all, and `defined` makes a `Defined` of
what it found: every property with its default, the words of the standard for whatever is one of a few, bits as a str of
0 and 1. What the text by itself does not allow is refused here (22.x.2 and 23.x.2). What depends on the class, on its
bounds or on the encodings around it is for the plan (`ecn_plan`).

Readings, where the text leaves something open or says two things:

* A text with REPLACE STRUCTURE ends there. The syntax asks for ENCODING-SPACE, PRESENCE, ALTERNATIVE or
  REPETITION-SPACE behind it, 22.1 and 23 say that no other group is set then, and D.3 has none.
* 22.7.2.2 lets a repetition have USING only with `variable-with-determinant`, while 21.2.5 and 22.7.3.4 ask for a
  determinant with `encoder-option-with-determinant` too: that one takes a field, or the container.
* DETERMINED BY asks for a reference (21.3 to 21.7), and other sizes than those two have none (22.4.2.2): so it stands
  with no other size, but for `not-needed`.
* `test-range` compares the upper bound less the lower one, as E.12 has the word.
* The bits that `any-of-length` and `encoder-option` leave to the encoder are zeros here, and those of `different:any`
  the other pattern with each bit turned over. A decoder takes any."""

from __future__ import annotations

from dataclasses import dataclass, replace

from .ecn_bcir import ChecksumAlgorithm, ChecksumSpec, Coverage
from .ecn_notation import (
    Atom,
    Cursor,
    EcnError,
    Group,
    NonEcn,
    Ref,
    class_ref,
    encoding_object,
    object_list,
    object_ref,
    object_set,
)
from .ecn_spec import OUTER, Encodings, Frame, Obj, Reference, Written
from .ecn_structure import BUILT, Cls, Node, Opaque
from .ecn_transforms import (
    Kind,
    Source,
    Transform,
    chain,
    overlap,
    self_delimiting,
)

#: 21.2: the sizes of a space that are no number of units.
OPTION, VARIABLE, SELF_DELIMITING, FIXED_TO_MAX = -3, -2, -1, 0
#: BCIR's own bounds: the bits of a handle, and the greatest position that one has.
MAX_HANDLE = 64
MAX_POSITION = 65_535
#: BCIR's own bound on a pattern, on a size in units and on the bits that JUSTIFIED sets aside.
MAX_BITS = 1 << 24

_UNITS = {"repetitions": 0, "bit": 1, "nibble": 4, "octet": 8, "word16": 16, "dword32": 32}
_SIZES = {
    "encoder-option-with-determinant": OPTION,
    "variable-with-determinant": VARIABLE,
    "self-delimiting-values": SELF_DELIMITING,
    "fixed-to-max": FIXED_TO_MAX,
}
_RESULTS = {"variable": -1, "fixed-to-max": 0}

SET, USED = "field-to-be-set", "field-to-be-used"
FLAG_SET, FLAG_USED = "flag-to-be-set", "flag-to-be-used"
CONTAINER, HANDLE, POINTER = "container", "handle", "pointer"
PATTERN, NOT_NEEDED = "pattern", "not-needed"


# --- what a definition says ------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Pattern:
    """21.10: `bits`, or where that is None any `length` bits, or `other` bits than the pattern beside it has."""

    bits: str | None = "0"
    length: int = 0
    other: bool = False

    @property
    def size(self) -> int:
        return self.length if self.bits is None else len(self.bits)


@dataclass(frozen=True)
class Align:
    """22.2: the unit that the element begins on a multiple of, the encoder choosing which one where it is `any`, and
    the bits, repeated, that lead there."""

    unit: int
    any: bool = False
    fill: str = "0"


@dataclass(frozen=True)
class Inner:
    """A field that the text of the structure has which replaces each repeated element (22.7.2.7), by the numbers of the
    parts to go through."""

    path: tuple[int, ...]


@dataclass(frozen=True)
class Determinant:
    """What tells a decoder an end, a presence, an alternative or a number of unused bits (21.3 to 21.7). `transforms`
    are the encoder's for a field to be set, the decoder's for one that is used."""

    by: str
    using: Reference | Inner | None = None
    transforms: tuple[Transform, ...] = ()
    handle: str = ""


@dataclass(frozen=True)
class Start:
    """22.3: the field that says how many units the element begins behind it."""

    using: Reference
    unit: int
    transforms: tuple[Transform, ...]


@dataclass(frozen=True)
class Space:
    """22.4 and 22.7: `size` units of `unit` bits, which is 0 for repetitions, or one of the four sizes of 21.2."""

    size: int
    unit: int
    determinant: Determinant | None

    @property
    def varies(self) -> bool:
        return self.size in (OPTION, VARIABLE)


@dataclass(frozen=True)
class Pads:
    """22.8: the bits set aside at the side that the value leans on, those before and behind the value, repeated, and
    what tells how many of the space are unused."""

    left: bool
    aside: int
    before: str
    behind: str
    unused: Determinant


@dataclass(frozen=True)
class Handle:
    """22.9: the positions of the bits, in their order, and the numbers that they can make; None for `tag:any`."""

    name: str
    positions: tuple[int, ...]
    ranges: tuple[tuple[int, int], ...] | None


@dataclass(frozen=True)
class Order:
    """22.10."""

    order: str = "textual"
    aligned: bool = True
    handle: str = "default-handle"


@dataclass(frozen=True)
class Contents:
    """22.11."""

    encodings: Encodings
    override: bool


@dataclass(frozen=True)
class Swap:
    """22.1: the parameterized structure that replaces `what`, the parameterized object that encodes it, and the
    structure at the head that this object refers to. Structure and object are a module and its assignment."""

    what: str
    structure: tuple
    encoding: tuple | None
    head: Cls | None

    def instance(self, cls: Cls) -> Cls:
        """The structure for `cls` in the place of its dummy parameter."""
        home, one = self.structure
        return home.made(one, {one.parameters[0].name: cls})

    @property
    def asks(self) -> bool:
        """Whether the object has the set that is applied for a parameter (22.1.2.5)."""
        return any(p.governor == "ENCODINGS" for p in self.encoding[1].parameters)

    def encoded(self, cls: Cls, encodings: Encodings | None, head: Reference | None) -> Obj:
        """The object for that structure (22.1.3.7)."""
        home, one = self.encoding
        given = {None: cls, "ENCODINGS": encodings, "REFERENCE": head}
        return home.made(one, {p.name: given[p.governor] for p in one.parameters})


@dataclass(frozen=True)
class Outer:
    """Clause 25. Without an object of the class the defaults hold (25.1.8)."""

    reset: bool = True
    unit: int = 8
    fill: str = "0"
    reversal: str = ""
    added: str = "hard-error"


@dataclass(frozen=True)
class Defined:
    """An encoding object as its defined syntax says it. Which of these a category has is in `SYNTAX`; the others have
    their defaults."""

    category: str
    #: The tests of IF and IF-ALL, each with its comparison and its number; none without a condition.
    condition: tuple[tuple[str, str, int], ...] = ()
    replace: tuple[Swap, ...] = ()
    align: Align | None = None
    start: Start | None = None
    space: Space | None = None
    #: What tells the presence or the alternative, and whether the alternatives are counted by their tags.
    by: Determinant | None = None
    by_tag: bool = False
    pads: Pads | None = None
    handle: Handle | None = None
    #: "", or one of the three reversals of 21.14 by its name.
    reversal: str = ""
    #: The patterns of TRUE and FALSE, or the one of a null or a pad.
    patterns: tuple[Pattern, ...] = ()
    order: Order = Order()
    #: The transforms of a value or of each element, and whether the elements stand in the opposite order.
    transforms: tuple[Transform, ...] = ()
    turned: bool = False
    #: The conditional encodings of an integer, a string or a repetition, by definition each.
    choices: tuple[Defined, ...] = ()
    contents: Contents | None = None
    #: The form of an integer (23.7), without the reversal of its bits, and whether they are reversed.
    signed: bool = True
    backwards: bool = False
    #: What ends a repetition (22.7), and whether its elements are aligned as it is (23.14).
    stop: str = ""
    aligned: bool = False
    #: The sets for an open type and for one that is not known, and the structure that stands for that one (23.10).
    known: Encodings | None = None
    unknown: Cls | None = None
    unknown_with: Encodings | None = None
    transform: Transform | None = None
    outer: Outer | None = None
    checksum: ChecksumSpec | None = None

    @property
    def swapped(self) -> bool:
        """Whether the whole structure is replaced (22.1.1.7 a)."""
        return bool(self.replace) and self.replace[0].what == "structure"


# --- the syntaxes ------------------------------------------------------------------------------------------------------

_ALIGN = """[ALIGNED TO [NEXT next!] [ANY any!] align:unit [PADDING fill:padding [PATTERN fill-pattern:pattern]]]
    [START-POINTER start:ref [MULTIPLE OF start-unit:unit] [ENCODER-TRANSFORMS start-transforms:transforms]]"""
_USING = """[USING using:ref {} [ENCODER-TRANSFORMS encoder:transforms] [DECODER-TRANSFORMS decoder:transforms]]"""
_SPACE = f"""[SIZE size:size [MULTIPLE OF unit:unit]]
    [DETERMINED BY by:field-to-be-set|field-to-be-used|container] {_USING.format("")}"""
_PADS = """[VALUE-PADDING pads! [JUSTIFIED justified:side] [PRE-PADDING before:padding [PATTERN before-pattern:pattern]]
    [POST-PADDING behind:padding [PATTERN behind-pattern:pattern]]
    [UNUSED BITS [DETERMINED BY unused:field-to-be-set|field-to-be-used|not-needed]
        [USING unused-using:ref [ENCODER-TRANSFORMS unused-encoder:transforms]
            [DECODER-TRANSFORMS unused-decoder:transforms]]]]"""
_HANDLE = "[EXHIBITS HANDLE handle:text AT positions:positions [AS values:values]]"
_TURN = "[BIT-REVERSAL reversal:no-reversal|reverse-bits-in-units|reverse-half-units|reverse-bits-in-half-units]"
_SWAP = "[REPLACE replace! [STRUCTURE structure!] {} WITH swap:cls [ENCODED BY swap-by:obj {}]{}]"
_ONLY = _SWAP.format("", "", "")
_COMPONENTS = "[COMPONENT components! component!] [ALL COMPONENTS components! all!]"
_HEAD = "[INSERT AT HEAD head:cls]"
_FULL = _SWAP.format(
    f"{_COMPONENTS} [OPTIONALS optionals!] [NON-OPTIONALS others!]",
    _HEAD,
    "[AND OPTIONALS WITH swap2:cls [ENCODED BY swap-by2:obj [INSERT AT HEAD head2:cls]]]",
)
_IF = """[IF test:test [compare:compare compared:number]] [IF-ALL tests:tests [compares:compares numbers:numbers]]
    [ELSE else!]"""
_LIST = "[{0}S {1}s:objects] [{0} {1}:object]"
_STRING = f"""{_ALIGN} [VALUE-REVERSAL turned:bool] [TRANSFORMS transforms:transforms]
    {_LIST.format("REPETITION-ENCODING", "choice")} {_HANDLE}"""
_TRANSFORMS = {
    "INT-TO-INT": "how:arithmetic",
    "BOOL-TO-BOOL": "[AS how:logical]",
    "BOOL-TO-INT": "[AS how:true-zero|true-one]",
    "INT-TO-BOOL": "[AS how:zero-true|zero-false] [TRUE-IS true:set] [FALSE-IS false:set]",
    "INT-TO-CHARS": "[SIZE size:result] [PLUS-SIGN plus:bool] [PADDING pad:spaces|zeros]",
    "INT-TO-BITS": "[AS how:positive-int|twos-complement] [SIZE size:result] [MULTIPLE OF unit:unit]",
    "BITS-TO-INT": "[AS how:positive-int|twos-complement]",
    "CHAR-TO-BITS": """[AS how:iso10646|compact|mapped] [CHAR-LIST chars:chars] [BITS-LIST bits:bitstrings]
        [SIZE size:result] [MULTIPLE OF unit:unit]""",
    "BITS-TO-CHAR": "[AS how:iso10646|mapped] [BITS-LIST bits:bitstrings] [CHAR-LIST chars:chars]",
    "BIT-TO-BITS": "[ZERO-PATTERN zero:pattern] [ONE-PATTERN one:pattern]",
    "BITS-TO-BITS": "SOURCE-LIST bits:bitstrings RESULT-LIST results:bitstrings",
    "CHARS-TO-COMPOSITE-CHAR": "",
    "BITS-TO-COMPOSITE-BITS": "[UNIT unit:unit]",
    "OCTETS-TO-COMPOSITE-BITS": "",
    "COMPOSITE-CHAR-TO-CHARS": "",
    "COMPOSITE-BITS-TO-BITS": "",
    "COMPOSITE-BITS-TO-OCTETS": "",
}
_SPACED = f"{_ONLY} {_ALIGN} ENCODING-SPACE space! {_SPACE}"

#: The syntax of each category (23), and of each class of encoding procedures (23.7, 23.14, 24, 25).
SYNTAX = {
    "alternatives": f"""{_ONLY} {_ALIGN} ALTERNATIVE [DETERMINED BY by:field-to-be-set|field-to-be-used|handle
        [HANDLE by-handle:text]] {_USING.format("[ORDER order:textual|tag]")} {_HANDLE}""",
    "bitstring": f"""{_STRING} [CONTENTS-ENCODING contents:encodings [COMPLETED BY completed:encodings]
        [OVERRIDE override:bool]]""",
    "characterstring": _STRING,
    "boolean": f"{_SPACED} [TRUE-PATTERN true:whole] [FALSE-PATTERN false:whole] {_PADS} {_HANDLE} {_TURN}",
    "concatenation": f"""{_FULL} {_ALIGN} ENCODING-SPACE space! {_SPACE}
        [CONCATENATION [ORDER order:textual|tag|random] [ALIGNMENT alignment:none|aligned] [HANDLE order-handle:text]]
        {_PADS} {_HANDLE} {_TURN}""",
    "integer": _LIST.format("ENCODING", "choice"),
    "#CONDITIONAL-INT": f"""{_IF} {_SPACED} [TRANSFORMS transforms:transforms]
        [ENCODING form:positive-int|twos-complement|reverse-positive-int|reverse-twos-complement]
        {_PADS} {_HANDLE} {_TURN}""",
    "null": f"{_SPACED} [NULL-PATTERN pattern:whole] {_PADS} {_HANDLE} {_TURN}",
    "opentype": f"""{_SPACED} [ENCODED WITH known:encodings] [UNKNOWN IS unknown:cls [ENCODED WITH known2:encodings]]
        {_PADS} {_HANDLE} {_TURN}""",
    "optionality": f"""{_ONLY} {_ALIGN} PRESENCE
        [DETERMINED BY by:field-to-be-set|field-to-be-used|container|handle|pointer [HANDLE by-handle:text]]
        {_USING.format("")}""",
    "pad": f"{_SPACED} [PAD-PATTERN pattern:whole] {_HANDLE} {_TURN}",
    "repetition": _LIST.format("REPETITION-ENCODING", "choice"),
    "#CONDITIONAL-REPETITION": f"""{_IF} {_SWAP.format(_COMPONENTS, _HEAD, "")} {_ALIGN} REPETITION-SPACE space!
        [SIZE size:size [MULTIPLE OF unit:units]]
        [DETERMINED BY by:{"|".join((SET, USED, FLAG_SET, FLAG_USED, CONTAINER, PATTERN, HANDLE, NOT_NEEDED))}
            [HANDLE by-handle:text]]
        {_USING.format("")} [PATTERN stop:pattern] [ALIGNMENT alignment:none|aligned] {_PADS} {_HANDLE} {_TURN}""",
    "tag": f"{_SPACED} {_PADS} {_HANDLE} {_TURN}",
    "#OUTER": f"""[ALIGNMENT point:unchanged|reset]
        [PADDING [MULTIPLE OF unit:unit] [POST-PADDING fill:padding [PATTERN fill-pattern:pattern]]] {_TURN}
        [ADDED BITS DECODING added:hard-error|signal-application|silently-ignore|next-value]""",
    "checksum": f"""ALGORITHM algorithm:{"|".join(a.value for a in ChecksumAlgorithm)}
        [COVERS covers:{"|".join(c.value for c in Coverage)}]""",
}
SYNTAX["octetstring"] = SYNTAX["bitstring"]


@dataclass(frozen=True)
class _Setting:
    """A place of a syntax that sets `name`: a value that `read` reads, one of some `words`, or by standing there."""

    name: str
    read: str = ""
    words: tuple[str, ...] = ()


def enumerated(syntax: str, name: str) -> tuple[str, ...]:
    """The words of which the setting `name` of a syntax takes one, in the order of their clause."""

    def within(items) -> tuple[str, ...]:
        for item in items:
            if isinstance(item, _Setting) and item.name == name and item.words:
                return item.words
            found = within(item) if isinstance(item, tuple) else ()
            if found:
                return found
        return ()

    return within(_READ[syntax])


def _compiled(text: str) -> tuple:
    """A syntax as words, settings, and a tuple for what stands in brackets."""
    stack: list[list] = [[]]
    for token in text.replace("[", " [ ").replace("]", " ] ").split():
        name, _, kind = token.partition(":")
        if token == "[":
            stack.append([])
        elif token == "]":
            group = tuple(stack.pop())
            stack[-1].append(group)
        elif token.endswith("!"):
            stack[-1].append(_Setting(token[:-1]))
        elif "|" in kind:
            stack[-1].append(_Setting(name, words=tuple(kind.split("|"))))
        else:
            stack[-1].append(_Setting(name, kind) if kind else token)
    return tuple(stack[0])


_READ = {name: _compiled(text) for name, text in SYNTAX.items()}
_READ_TRANSFORM = {name: _compiled(text) for name, text in _TRANSFORMS.items()}

#: The settings that begin with an item of their own, by what that item is.
_BEGINS = {"compare": "name", "compares": "{"}

#: What a padding is (21.9.1), and the kinds of the values of a handle (21.16.1), in the order of their clauses.
PADDINGS = ("zero", "one", "pattern", "encoder-option")
HANDLE_VALUES = ("bits", "octets", "number", "tag", "range", "ranges")
#: What a replacement is of (22.1.1.7): COMPONENT says what ALL COMPONENTS says (22.1.1.8).
REPLACED = ("structure", "components", "optionals", "others")

_COMPARE = {
    "equal-to": lambda a, b: a == b,
    "not-equal-to": lambda a, b: a != b,
    "greater-than": lambda a, b: a > b,
    "less-than": lambda a, b: a < b,
    "greater-than-or-equal-to": lambda a, b: a >= b,
    "less-than-or-equal-to": lambda a, b: a <= b,
}
#: The tests that need a comparison (21.11.5, 21.13.5), and the others: whether there is a lower and an upper bound.
_COMPARED = {
    "test-lower-bound": (True, False),
    "test-upper-bound": (False, True),
    "test-range": (True, True),
}
_RANGES = {
    "unbounded-or-no-lower-bound": (False, False),
    "semi-bounded-with-negatives": (True, False),
    "bounded-with-negatives": (True, True),
    "semi-bounded-without-negatives": (True, False),
    "bounded-without-negatives": (True, True),
}
#: The comparisons (21.12.1), and the conditions on the bounds of an integer (21.11.1), in the order of their clauses.
COMPARISONS = tuple(_COMPARE)
RANGE_CONDITIONS = (*_RANGES, *_COMPARED)
_COUNTS = {
    "no-ub-with-zero-lb": (True, False),
    "ub-with-zero-lb": (True, True),
    "no-ub-with-non-zero-lb": (True, False),
    "ub-with-non-zero-lb": (True, True),
    "fixed-size": (True, True),
}


def _holds(test: str, comparison: str, number: int, low: int | None, high: int | None) -> bool:
    """One test of 21.11 or 21.13 on the bounds of a class."""
    if test in _COMPARED:
        found = low if test == "test-lower-bound" else high
        if test == "test-range":
            found = None if low is None or high is None else high - low
        return found is not None and _COMPARE[comparison](found, number)
    return {
        "unbounded-or-no-lower-bound": low is None,
        "semi-bounded-with-negatives": low is not None and low < 0 and high is None,
        "bounded-with-negatives": low is not None and low < 0 and high is not None,
        "semi-bounded-without-negatives": low is not None and low >= 0 and high is None,
        "bounded-without-negatives": low is not None and low >= 0 and high is not None,
        "no-ub-with-zero-lb": not low and high is None,
        "ub-with-zero-lb": not low and high is not None,
        "no-ub-with-non-zero-lb": bool(low) and high is None,
        "ub-with-non-zero-lb": bool(low) and high is not None,
        "fixed-size": low == high,
    }[test]


def meets(d: Defined, low: int | None, high: int | None) -> bool:
    """Whether the bounds of a class are such that this conditional encoding is for it (23.7.2.2, 23.14.2.1)."""
    return all(_holds(*test, low, high) for test in d.condition)


# --- the reader --------------------------------------------------------------------------------------------------------


def _named_value(c: Cursor, what: str) -> tuple[str, Cursor]:
    """`name:` before a value of a CHOICE."""
    name = c.need("name", what=what).text
    c.need("punct", ":")
    return name, c


def _bitstring(c: Cursor) -> str:
    if c.sees("hstring"):
        return "".join(f"{int(d, 16):04b}" for d in c.next().text)
    return c.need("bstring", what="a bstring or an hstring").text


def _octets(c: Cursor) -> str:
    """The bits of an OCTET STRING's value, filled up to whole octets (X.680 23.12, 23.14)."""
    bits = _bitstring(c)
    return bits + "0" * (-len(bits) % 8)


class _Reader:
    """One defined syntax, being read. `got` has the settings by their names."""

    def __init__(self, obj: Obj):
        self.obj, self.scope, self.module = obj, obj.scope, obj.scope.module
        self.got: dict = {}

    def fill(self, syntax: tuple, c: Cursor) -> None:
        for part in syntax:
            if isinstance(part, tuple):
                if self.begins(part, c):
                    self.fill(part, c)
            elif isinstance(part, str):
                c.words(part)
            elif part.words:
                name = c.need("name", what=" or ".join(part.words))
                if name.text not in part.words:
                    c.i -= 1
                    raise c.fail(
                        f"{name.text!r} stands where one of {', '.join(part.words)} is needed"
                    )
                self.got[part.name] = name.text
            else:
                self.got[part.name] = getattr(self, "_" + part.read)(c) if part.read else True

    @staticmethod
    def begins(part: tuple, c: Cursor) -> bool:
        first = part[0]
        if isinstance(first, str):
            return c.sees("word", first)
        return c.sees(_BEGINS[first.read])

    # The types of clause 21.

    @staticmethod
    def _integer(c: Cursor, names: dict[str, int], low: int, what: str) -> int:
        name = c.take("name")
        if name is not None:
            if name.text not in names:
                raise c.fail(f"{name.text!r} is no {what} (X.692 21)")
            value = names[name.text]
        else:
            value = _signed(c)
        if value < low:
            raise c.fail(f"{value} is no {what}, which is {low} or more (X.692 21)")
        if value > MAX_BITS:
            raise c.fail(f"a {what} of more than {MAX_BITS} is not taken: a bound of BCIR's own")
        return value

    def _unit(self, c: Cursor) -> int:
        unit = self._integer(c, _UNITS, 1, "unit")
        if unit > 256:
            raise c.fail("a unit has 256 bits at most (X.692 21.1.1)")
        return unit

    def _units(self, c: Cursor) -> int:
        repetitions = c.sees("name", "repetitions") or c.sees("number", "0")
        return self._integer(c, _UNITS, 0, "unit") if repetitions else self._unit(c)

    def _size(self, c: Cursor) -> int:
        return self._integer(c, _SIZES, OPTION, "size of a space")

    def _result(self, c: Cursor) -> int:
        return self._integer(c, _RESULTS, -1, "size of a result")

    @staticmethod
    def _bool(c: Cursor) -> bool:
        if c.word("TRUE"):
            return True
        c.words("FALSE")
        return False

    @staticmethod
    def _number(c: Cursor) -> int:
        return _signed(c)

    def _numbers(self, c: Cursor) -> tuple[int, ...]:
        return self._list(c, _signed)

    @staticmethod
    def _text(c: Cursor) -> str:
        text = c.need("cstring", what="the name of a handle").text
        if not text or any(ch not in _PRINTABLE for ch in text):
            raise c.fail("the name of a handle is a PrintableString (X.692 22.9.1.1)")
        return text

    @staticmethod
    def _list(c: Cursor, read, separators=(",",)) -> tuple:
        """What stands in braces, each part read by `read`."""
        group = c.need("{", what="a list in braces")
        out = []
        for part in Cursor.within(group).split(separators):
            out.append(read(part))
            part.finish("an item of a list")
        return tuple(out)

    def _set(self, c: Cursor) -> tuple[tuple[int, int], ...]:
        """A set of integers: `{ 0 | 2..4 }`."""

        def one(part: Cursor) -> tuple[int, int]:
            low = _signed(part)
            high = _signed(part) if part.punct("..") else low
            if high < low:
                raise part.fail(f"no value lies between {low} and {high}")
            return low, high

        return self._list(c, one, ("|", "UNION"))

    def _positions(self, c: Cursor) -> tuple[int, ...]:
        ranges = self._set(c)
        if any(low < 0 or high > MAX_POSITION for low, high in ranges):
            raise c.fail(f"a position lies between 0 and {MAX_POSITION}")
        if sum(high - low + 1 for low, high in ranges) > MAX_HANDLE:
            raise c.fail(
                f"a handle of more than {MAX_HANDLE} bits is not taken: a bound of BCIR's own"
            )
        return tuple(sorted({n for low, high in ranges for n in range(low, high + 1)}))

    def _values(self, c: Cursor) -> tuple[str, object]:
        """21.16, with what 22.9.1 says of it: the kind of the value, and its bits or its ranges."""
        kind, c = _named_value(c, "a set of a handle's values")
        if kind not in HANDLE_VALUES:
            raise c.fail(f"{kind!r} is no kind of a handle's values (X.692 21.16.1)")
        if kind == "bits":
            return kind, _bitstring(c)
        if kind == "octets":
            return kind, _octets(c)
        if kind == "tag":
            _word(c, "any")
            return kind, None
        if kind == "number":
            ranges = ((_natural(c),) * 2,)
        elif kind == "range":
            ranges = (self._range(c),)
        else:
            ranges = self._list(c, self._range)
        if overlap(ranges):
            raise c.fail("two ranges of a handle's values overlap (X.692 21.16.7)")
        return kind, ranges

    @staticmethod
    def _range(c: Cursor) -> tuple[int, int]:
        inner = Cursor.within(c.need("{", what="a range"))
        _word(inner, "low")
        low = _natural(inner)
        inner.need("punct", ",")
        _word(inner, "high")
        high = _natural(inner)
        inner.finish("a range")
        if high < low:
            raise c.fail(f"high is {high}, and low is {low} (X.692 21.16.6)")
        return low, high

    @staticmethod
    def _side(c: Cursor) -> tuple[bool, int]:
        side, c = _named_value(c, "left or right")
        if side not in ("left", "right"):
            raise c.fail(f"{side!r} is neither left nor right (X.692 21.8.1)")
        aside = _natural(c)
        if aside > MAX_BITS:
            raise c.fail(f"more than {MAX_BITS} bits are not set aside: a bound of BCIR's own")
        return side == "left", aside

    @staticmethod
    def _padding(c: Cursor) -> str:
        name = c.need("name", what="a padding").text
        if name not in PADDINGS:
            raise c.fail(f"{name!r} is no padding (X.692 21.9.1)")
        return name

    @staticmethod
    def _whole(c: Cursor) -> Pattern:
        """21.10.1."""
        kind, c = _named_value(c, "a pattern")
        if kind == "bits":
            return Pattern(_bitstring(c))
        if kind == "octets":
            return Pattern(_octets(c))
        if kind in ("char8", "char16", "char32"):
            size = int(kind[4:])
            text = c.need("cstring", what="a character string").text
            most = {8: 0x7F, 16: 0xFFFF, 32: 0x10FFFF}[size]
            if any(ord(ch) > most for ch in text):
                raise c.fail(
                    f"a character is beyond those of the type that {kind} has (X.692 21.10.1)"
                )
            return Pattern("".join(f"{ord(ch):0{size}b}" for ch in text))
        if kind == "any-of-length":
            length = _natural(c)
            if not 0 < length <= MAX_BITS:
                raise c.fail(
                    "any-of-length has a length of one bit or more, and of so many as BCIR takes"
                )
            return Pattern(None, length)
        if kind == "different":
            _word(c, "any")
            return Pattern(None, 0, True)
        raise c.fail(f"{kind!r} is no kind of a pattern (X.692 21.10.1)")

    def _pattern(self, c: Cursor) -> Pattern:
        """21.10.2: a pattern with a bit in it."""
        out = self._whole(c)
        if out.bits == "":
            raise c.fail(
                "a pattern without a bit stands where one with some is needed (X.692 21.10.2)"
            )
        return out

    def _bitstrings(self, c: Cursor) -> tuple[str, ...]:
        return self._list(c, _bitstring)

    def _chars(self, c: Cursor) -> tuple[str, ...]:
        """An ordered list of strings of one character (24.10.1), each as a cstring or by its place (A.3)."""

        def one(part: Cursor) -> str:
            group = part.take("{")
            if group is None:
                text = part.need("cstring", what="a character").text
                if len(text) != 1:
                    raise part.fail("a character stands alone in its string (X.692 24.10.1)")
                return text
            numbers = [_natural(p) for p in Cursor.within(group).split()]
            shape = {2: (7, 15), 4: (127, 255, 255, 255)}.get(len(numbers))
            if shape is None or any(n > most for n, most in zip(numbers, shape)):
                raise part.fail("a character's place is a tuple or a quadruple (X.680 41.8)")
            code = 0
            for n, most in zip(numbers, shape):
                code = code * (16 if len(shape) == 2 else 256) + n
            if code > 0x10FFFF or 0xD800 <= code <= 0xDFFF:
                raise part.fail("there is no character at this place")
            return chr(code)

        return self._list(c, one)

    # Conditions (21.11 to 21.13).

    def _kinds(self) -> dict[str, tuple[bool, bool]]:
        counted = self.obj.governor.cls is BUILT["#CONDITIONAL-REPETITION"]
        return _COUNTS if counted else _RANGES

    def _test(self, c: Cursor) -> str:
        name = c.need("name", what="a condition").text
        if name not in _COMPARED and name not in self._kinds():
            raise c.fail(f"{name!r} is no condition here (X.692 21.11.1, 21.13.1)")
        return name

    def _tests(self, c: Cursor) -> tuple[str, ...]:
        return self._list(c, self._test)

    @staticmethod
    def _compare(c: Cursor) -> str:
        name = c.need("name", what="a comparison").text
        if name not in _COMPARE:
            raise c.fail(f"{name!r} is no comparison (X.692 21.12.1)")
        return name

    def _compares(self, c: Cursor) -> tuple[str, ...]:
        return self._list(c, self._compare)

    # References, classes, objects and sets.

    def _ref(self, c: Cursor) -> Reference | Inner:
        got = self.got
        if got.get("by") in (FLAG_SET, FLAG_USED) and got.get("components") and c.sees("name"):
            name = c.peek().text
            if name not in self.scope.env:
                path = self._beside(c)
                if path is not None:
                    return Inner(path)
        return self.module.reference(c, self.scope)

    def _beside(self, c: Cursor) -> tuple[int, ...] | None:
        """22.7.2.7: the field of that name in the text of the structure that replaces each element."""
        dummy = Cls("the element", self.module.name, dummy=True)
        node = self.swap().instance(dummy).node()
        found = Frame(node).find((c.peek().text,))
        if found is not None:
            c.next()
        return found

    def _cls(self, c: Cursor) -> Ref:
        return class_ref(c)

    def _obj(self, c: Cursor) -> Ref:
        return object_ref(c)

    def _object(self, c: Cursor) -> tuple[Obj, ...]:
        return (self.module.obj(encoding_object(c), self.scope, self._place()),)

    def _objects(self, c: Cursor) -> tuple[Obj, ...]:
        return self._several(c, self._place())

    def _place(self) -> Node:
        integer = self.obj.governor.cls.category() == "integer"
        name = "#CONDITIONAL-INT" if integer else "#CONDITIONAL-REPETITION"
        return self.module.spec.place(BUILT[name])

    def _several(self, c: Cursor, place: Node) -> tuple[Obj, ...]:
        """An ordered list of objects, in braces or as a dummy parameter that stands for one (B.16)."""
        if c.sees("name"):
            held = self.scope.env.get(c.peek().text)
            if isinstance(held, tuple):
                c.next()
                return held
            if isinstance(held, Obj) and held.tree is None:
                raise Opaque(f"{held} is a dummy parameter")
        return tuple(self.module.obj(one, self.scope, place) for one in object_list(c))

    def _transforms(self, c: Cursor) -> tuple[Transform, ...]:
        place = self.module.spec.place(BUILT["#TRANSFORM"])
        return tuple(read(one).transform for one in self._several(c, place))

    def _encodings(self, c: Cursor) -> Encodings:
        return self.module.encodings(object_set(c), self.scope)

    # What a transform says.

    def _arithmetic(self, c: Cursor) -> tuple:
        """24.3.1: the operation, with its number or its pairs."""
        how, c = _named_value(c, "an operation")
        if how in ("increment", "decrement", "multiply", "divide", "modulo"):
            number, least = _natural(c), 1 if how in ("increment", "decrement") else 2
            if number < least:
                raise c.fail(f"{how} has a number of {least} or more (X.692 24.3.1)")
            return how, number, ()
        if how == "negate":
            _word(c, "value")
        elif how == "subtract":
            _word(c, "lower-bound")
        elif how == "mapping":
            pairs = self._list(c, self._pair)
            if overlap([r for source, _ in pairs for r in source]):
                raise c.fail("a number is in two sources of the mapping (X.692 24.3.10)")
            return how, 0, pairs
        else:
            raise c.fail(f"{how!r} is no operation of INT-TO-INT (X.692 24.3.1)")
        return how, 0, ()

    def _pair(self, c: Cursor) -> tuple:
        inner = Cursor.within(c.need("{", what="a source and a result"))
        _word(inner, "source")
        source = self._list(inner, _signed)
        inner.need("punct", ",")
        _word(inner, "result")
        result = _signed(inner)
        inner.finish("a pair of the mapping")
        return tuple(sorted((n, n) for n in source)), result

    @staticmethod
    def _logical(c: Cursor) -> str:
        _word(c, "logical")
        c.need("punct", ":")
        _word(c, "not")
        return "not"

    # What is made of the settings.

    def fail(self, message: str) -> EcnError:
        return EcnError(f"{self.obj}: {message}")

    def fill_of(self, name: str, beside: str = "") -> str:
        """The bits that a padding repeats (21.9), the pattern of `beside` being the other one of its group."""
        how, pattern = self.got.get(name, "zero"), self.got.get(name + "-pattern", Pattern())
        if pattern.other:
            other = self.got.get(beside + "-pattern", Pattern()) if beside else None
            if other is None or other.other:
                raise self.fail(
                    "different:any stands where no other pattern is, or for both (X.692 21.10.9)"
                )
            pattern = Pattern(_turned(other.bits or "0" * other.length))
        if how == "pattern":
            return pattern.bits or "0" * pattern.length
        return "1" if how == "one" else "0"

    def aligned(self) -> tuple[Align | None, Start | None]:
        got = self.got
        align = start = None
        if "next" in got and "any" in got:
            raise self.fail("ALIGNED TO has NEXT or ANY, not both (X.692 22.2.2.1)")
        if "align" in got:
            align = Align(got["align"], "any" in got, self.fill_of("fill"))
        if "start" in got:
            transforms = got.get("start-transforms", ())
            _chained(transforms, "integer", "", True)
            start = Start(got["start"], got.get("start-unit", 1), transforms)
        elif align is not None and align.any:
            raise self.fail("ALIGNED TO ANY needs a START-POINTER (X.692 22.2.2.2)")
        return align, start

    def determinant(self, default: str, source: str, prefix: str = "") -> Determinant:
        """The settings of DETERMINED BY and USING, `source` being what an encoder's transforms begin with."""
        got = self.got
        names = ("by", "using", "encoder", "decoder")
        if prefix:
            names = (prefix, *(f"{prefix}-{n}" for n in names[1:]))
        by, using = got.get(names[0], default), got.get(names[1])
        encoder, decoder = got.get(names[2]), got.get(names[3])
        if (using is None) == (by in (SET, USED, FLAG_SET, FLAG_USED, CONTAINER)):
            raise self.fail(
                f"{by} {'has no' if using is None else 'takes no'} USING "
                f"(X.692 21.3 to 21.7, 22.4.2.2, 22.5.2.3, 22.6.2.3, 22.7.2.2, 22.8.2.2)"
            )
        if encoder is not None and by not in (SET, FLAG_SET):
            raise self.fail(
                f"{by} takes no ENCODER-TRANSFORMS "
                f"(X.692 22.4.2.3, 22.5.2.6, 22.6.2.5, 22.7.2.3, 22.8.2.3)"
            )
        if decoder is not None and by not in (USED, FLAG_USED):
            raise self.fail(
                f"{by} takes no DECODER-TRANSFORMS "
                f"(X.692 22.4.2.5, 22.5.2.8, 22.6.2.7, 22.7.2.5, 22.8.2.5)"
            )
        if "by-handle" in got and by != HANDLE and not prefix:
            raise self.fail(f"{by} takes no HANDLE (X.692 22.5.2.2, 22.6.2.2, 22.7.2.9)")
        if using is OUTER and by != CONTAINER:
            raise self.fail(f"OUTER is a container and no field, as {by} needs one (X.692 21.3.6)")
        if encoder is not None:
            _chained(encoder, "boolean" if by == FLAG_SET else source, "", True)
        return Determinant(
            by, using, encoder or decoder or (), got.get("by-handle", "default-handle")
        )

    def space(self) -> Space | None:
        got = self.got
        if "space" not in got:
            return None
        size, unit = got.get("size", SELF_DELIMITING), got.get("unit", 1)
        repeated = self.obj.governor.cls is BUILT["#CONDITIONAL-REPETITION"]
        what = "REPETITION-SPACE" if repeated else "ENCODING-SPACE"
        determinant = None
        if size in (OPTION, VARIABLE):
            determinant = self.determinant(SET, "integer")
            if size == OPTION and determinant.by not in (SET, USED, CONTAINER):
                raise self.fail(
                    f"encoder-option-with-determinant is not told by {determinant.by}, which carries no size "
                    f"(X.692 22.7.2.2, 22.7.3.4)"
                )
        elif "using" in got:
            raise self.fail(f"{what} has USING only where it varies (X.692 22.4.2.2, 22.7.2.2)")
        elif got.get("by", NOT_NEEDED) != NOT_NEEDED:
            raise self.fail(
                f"{what} is DETERMINED BY {got['by']} only where it varies (X.692 21.3.3 to 21.3.6, 21.7)"
            )
        elif "by-handle" in got:
            raise self.fail(f"{what} has a HANDLE only where it varies (X.692 22.7.2.9)")
        if "stop" in got and (determinant is None or determinant.by != PATTERN):
            raise self.fail("only a repetition that a pattern ends has a PATTERN (X.692 22.7.2.11)")
        if got.get("stop", Pattern()).bits is None:  # nor could a decoder know it
            raise self.fail(
                "the pattern that ends a repetition is no different:any, and none that its encoder chooses "
                "(X.692 22.7.1.1, 21.10.8, 22.7.4.9)"
            )
        return Space(size, unit, determinant)

    def pads(self) -> Pads | None:
        got = self.got
        if "pads" not in got:
            return None
        left, aside = got.get("justified", (False, 0))
        before = self.fill_of("before", "behind")
        behind = self.fill_of("behind", "before")
        return Pads(left, aside, before, behind, self.determinant(SET, "integer", "unused"))

    def handle(self) -> Handle | None:
        got = self.got
        if "handle" not in got:
            return None
        positions, (kind, values) = got["positions"], got.get("values", ("tag", None))
        if kind == "tag" and self.obj.governor.cls.category() != "tag":
            raise self.fail("only an object for a tag has a handle of tag:any (X.692 22.9.1.9)")
        if kind in ("bits", "octets"):
            if len(values) != len(positions):
                raise self.fail(
                    f"the handle has {len(positions)} bits, and its value {len(values)} (X.692 22.9.1.8)"
                )
            values = ((int(values, 2),) * 2,)
        if kind == "number" and values[0][0].bit_length() > len(positions):
            raise self.fail(
                f"{values[0][0]} does not fit into the {len(positions)} bits of the handle (X.692 22.9.1.7)"
            )
        return Handle(got["handle"], positions, values)

    def reversal(self, unit: int) -> str:
        """22.12.2: a reversal with the unit that it needs."""
        how = self.got.get("reversal")
        if how is None:
            return ""
        if unit == 1:
            raise self.fail("BIT-REVERSAL needs a unit of more than one bit (X.692 22.12.2.3)")
        if how not in ("no-reversal", "reverse-bits-in-units") and (unit == 0 or unit % 2):
            raise self.fail(f"{how} needs a unit of an even number of bits (X.692 22.12.2.2)")
        return "" if how == "no-reversal" else how

    def condition(self) -> tuple[tuple[str, str, int], ...]:
        """23.7.2.2, 23.14.2.1: the tests, each with its comparison."""
        got = self.got
        if sum(name in got for name in ("test", "tests", "else")) > 1:
            raise self.fail("IF, IF-ALL and ELSE exclude one another (X.692 23.7.2.4, 23.14.2.2)")
        if "test" in got:
            tests = (got["test"],)
            compared = ((got["compare"], got["compared"]),) if "compare" in got else ()
        else:
            tests = got.get("tests", ())
            compares, numbers = got.get("compares", ()), got.get("numbers", ())
            if len(compares) != len(numbers):
                raise self.fail(
                    "IF-ALL has as many comparisons as numbers (X.692 23.7.2.2, 23.14.2.1)"
                )
            compared = tuple(zip(compares, numbers))
        wanted = [test in _COMPARED for test in tests]
        if wanted != [True] * len(compared) + [False] * (len(tests) - len(compared)):
            raise self.fail(
                "the conditions that compare come first, and each of them, and no other, has a comparison "
                "(X.692 21.11.5, 21.13.5, 23.7.2.2, 23.14.2.1)"
            )
        filled = (*compared, *[("", 0)] * len(tests))
        return tuple((test, *with_) for test, with_ in zip(tests, filled))

    def swap(self, second: bool = False) -> Swap:
        """22.1.2: what a replacement names."""
        got, last = self.got, "2" if second else ""
        words = [w for w in REPLACED if w in got]
        if len(words) != 1 or ("component" in got and "all" in got):
            raise self.fail("REPLACE says one thing that it replaces before WITH (X.692 22.1.2.1)")
        what = "optionals" if second else words[0]
        structure = self.definition(got["swap" + last])
        home, one = structure
        if one.parameters is None or [p.governor for p in one.parameters] != [None]:
            raise self.fail(
                f"{one.name} is no structure with one parameter, a class (X.692 22.1.2.2)"
            )
        encoding = got.get("swap-by" + last)
        head = got.get("head" + last)
        if encoding is not None:
            encoding = self.definition(encoding)
            self.encodes(encoding, structure, head is not None)
        elif what == "structure":
            raise self.fail("REPLACE STRUCTURE needs ENCODED BY (X.692 22.1.2.8)")
        if head is not None:
            head = self.module.cls(head, self.scope)
            if what == "structure":
                raise self.fail("REPLACE STRUCTURE has no INSERT AT HEAD (X.692 22.1.2.8)")
        return Swap(what, structure, encoding, head)

    def definition(self, ref: Ref) -> tuple:
        """The module and the assignment that a name alone means, its parameters being given later."""
        if ref.actuals is not None:
            raise self.fail(
                f"{ref.name} is named here without parameters (X.692 22.1.2.2, 22.1.2.4)"
            )
        found = None
        if ref.module is not None or ref.name not in self.scope.env:
            found = self.module.found(ref)
        if not isinstance(found, tuple):
            raise self.fail(f"{ref.name} is no parameterized definition (X.692 22.1.2.2, 22.1.2.4)")
        return found

    def encodes(self, encoding: tuple, structure: tuple, head: bool) -> None:
        """22.1.2.4 and .5: that an object is made for the structure, with the parameters that a replacement has."""
        home, one = encoding
        parameters = one.parameters or ()
        kinds = [p.governor for p in parameters]
        if (
            kinds.count(None) != 1
            or kinds.count("ENCODINGS") > 1
            or kinds.count("REFERENCE") != head
            or any(k not in (None, "ENCODINGS", "REFERENCE") for k in kinds)
        ):
            raise self.fail(
                f"{one.name} has for its parameters a class, a set of objects at most, and a REFERENCE if, and only "
                f"if, something is inserted at the head (X.692 22.1.2.4, 22.1.2.5)"
            )
        name, governor = parameters[kinds.index(None)].name, one.governor
        given = governor.actuals or ()
        if home.found(governor) != structure or [_shown(a) for a in given] != [name]:
            raise self.fail(
                f"{one.name} does not encode {structure[1].name} {{< {name} >}} (X.692 22.1.2.4)"
            )


def _shown(items: tuple) -> str:
    return items[0].text if len(items) == 1 and isinstance(items[0], Atom) else ""


_PRINTABLE = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789 '()+,-./:=?")


def _turned(bits: str) -> str:
    return bits.translate({48: "1", 49: "0"})


def _signed(c: Cursor) -> int:
    minus = c.punct("-")
    text = c.need("number", what="a number").text
    if len(text) > 4000:
        raise c.fail("a number has 4000 digits at most: a bound of BCIR's own")
    return -int(text) if minus else int(text)


def _natural(c: Cursor) -> int:
    value = _signed(c)
    if value < 0:
        raise c.fail(f"{value} stands where a number of 0 or more is needed")
    return value


def _word(c: Cursor, name: str) -> None:
    c.need("name", name)


def _chained(transforms, source: str, result: str, reversible: bool, **known) -> None:
    """That a list of transforms begins with a source of this kind and ends with a result of that one, if it says so."""
    out = chain(transforms, Source(Kind(source), **known), reversible).result
    if result and out.name != result:
        raise EcnError(
            f"the transforms give {out}, where {Kind(result)} is needed (X.692 24.2.4.2)"
        )


# --- the categories ----------------------------------------------------------------------------------------------------


def _bounds_of(condition) -> tuple[bool, bool]:
    """Whether the condition leaves only classes with a lower bound, and with an upper one."""
    found = [_COMPARED.get(t) or _RANGES[t] for t, _, _ in condition]
    return any(low for low, _ in found), any(high for _, high in found)


def _listed(r: _Reader, clause: str) -> tuple[Defined, ...]:
    """The conditional encodings of a list, those with a condition before the one without (23.2.3.8 and the like)."""
    one, several = r.got.get("choice"), r.got.get("choices")
    if (one is None) == (several is None):
        raise r.fail(f"one encoding is given, or a list of them (X.692 {clause})")
    out = tuple(read(o) for o in one or several)
    if any(not d.condition for d in out[:-1]):
        raise r.fail(
            "an encoding without a condition is the last one of its list "
            "(X.692 23.2.3.8, 23.4.3.8, 23.6.2.3, 23.9.3.8, 23.13.2.3)"
        )
    return out


def _string(r: _Reader, category: str) -> Defined:
    """#BITS, #OCTETS and #CHARS (23.2, 23.4, 23.9)."""
    got = r.got
    align, start = r.aligned()
    choices = _listed(r, "23.2.3.7, 23.4.3.7, 23.9.3.7")
    if any(d.replace and not d.swapped for d in choices):
        raise r.fail("a string is replaced as a whole (X.692 23.2.3.2, 23.4.3.2, 23.9.3.2)")
    swapped = {d.swapped for d in choices}
    if len(swapped) > 1:
        raise r.fail(
            "all encodings of the list have REPLACE STRUCTURE, or none (X.692 23.2.3.3, 23.4.3.3, 23.9.3.3)"
        )
    if True in swapped and set(got) - {"choice", "choices"}:
        raise r.fail(
            "nothing else is set where the string is replaced (X.692 23.2.3.4, 23.4.3.4, 23.9.3.4)"
        )
    transforms, handle = got.get("transforms", ()), r.handle()
    if category == "characterstring" and True not in swapped and "transforms" not in got:
        raise r.fail("characters need TRANSFORMS to become bits (X.692 23.4.3.4)")
    if transforms:
        source = {"bitstring": Kind("bit"), "octetstring": Kind("bitstring", size=8)}
        kind = source.get(category, Kind("character"))
        out = chain(transforms, Source(kind, alphabet="01")).result
        if not out.delimited:
            raise r.fail(
                f"the transforms give {out}, and no bitstring whose end can be told "
                f"(X.692 23.2.3.5, 23.4.3.5, 23.9.3.5)"
            )
    if handle is not None and any(d.align is not None for d in choices):
        raise r.fail(
            "a repetition is not aligned where the string exhibits a handle (X.692 23.2.3.11, 23.4.3.10, 23.9.3.10)"
        )
    contents = None
    if "contents" in got:
        first = got["contents"]
        if "completed" in got:
            first = r.module.spec.completed(first, got["completed"])
        contents = Contents(first, got.get("override", False))
    return Defined(
        category,
        align=align,
        start=start,
        handle=handle,
        transforms=transforms,
        turned=got.get("turned", False),
        choices=choices,
        contents=contents,
    )


def _spaced(r: _Reader, category: str) -> Defined:
    """What all classes with a space have: replacement, alignment, the space itself, padding, handle and reversal."""
    got = r.got
    if "replace" in got:
        swaps = [r.swap()]
        if "swap2" in got:
            if swaps[0].what != "others":
                raise r.fail("AND OPTIONALS stands behind NON-OPTIONALS (X.692 22.1.1.7 e)")
            swaps.append(r.swap(True))
    else:
        swaps = []
    align, start = r.aligned()
    space = r.space()
    return Defined(
        category,
        replace=tuple(swaps),
        align=align,
        start=start,
        space=space,
        pads=r.pads(),
        handle=r.handle(),
        reversal=r.reversal(space.unit if space else 8),
    )


def _boolean(r: _Reader, d: Defined) -> Defined:
    true, false = r.got.get("true", Pattern("1")), r.got.get("false", Pattern("0"))
    if true.other and false.other:
        raise r.fail("one of the two patterns at most is different:any (X.692 23.3.2.3)")
    if true.other or false.other:
        beside = false if true.other else true
        if not beside.size:
            raise r.fail("no pattern of no bits is another one than that (X.692 21.10.9)")
        if true.other:
            true = Pattern(beside.bits and _turned(beside.bits), beside.length, True)
        else:
            false = Pattern(beside.bits and _turned(beside.bits), beside.length, True)
    if (true.bits is None or false.bits is None) and true.size == false.size:
        raise r.fail(
            "a pattern of any bits has another length than the one beside it (X.692 23.3.2.4)"
        )
    d = replace(d, patterns=(true, false))
    if true.bits == false.bits and true.size == false.size:
        raise r.fail("TRUE and FALSE have the same pattern (X.692 21.2.7)")
    if d.space.size == SELF_DELIMITING and not _apart(true, false, False):
        raise r.fail("one of the two patterns begins the other one (X.692 23.3.2.5)")
    if d.pads is not None and d.pads.unused.by == NOT_NEEDED:
        unit = d.space.unit
        exact = d.space.size == VARIABLE and not (true.size % unit or false.size % unit)
        if not (exact or _apart(true, false, not d.pads.left)):
            raise r.fail(
                "the unused bits have to be told: the patterns do not tell how many there are (X.692 23.3.2.6)"
            )
    return d


def _apart(one: Pattern, other: Pattern, backwards: bool) -> bool:
    """Whether neither of two patterns begins the other one, or with `backwards` ends it (3.2.42)."""
    if one.size == other.size:
        return True
    if one.bits is None or other.bits is None:
        return False
    codes = (one.bits, other.bits)
    return self_delimiting(tuple(c[::-1] for c in codes) if backwards else codes)


def _single(r: _Reader, d: Defined) -> Defined:
    """#NUL and #PAD, which have one pattern (23.8, 23.12)."""
    pattern = r.got.get("pattern", Pattern(""))
    if pattern.other:
        raise r.fail("the only pattern here is no different:any (X.692 21.10.9, 23.8.1, 23.12.1)")
    if d.category == "pad" and d.space.size > 0 and not pattern.size:
        raise r.fail("a pad of a given size has a pattern with a bit in it (X.692 23.12.2.2)")
    return replace(d, patterns=(Pattern(pattern.bits or "0" * pattern.length),))


def _concatenation(r: _Reader, d: Defined) -> Defined:
    if d.space.size not in (VARIABLE, SELF_DELIMITING):
        raise r.fail(
            "the space of a concatenation is self-delimiting-values or variable-with-determinant (X.692 23.5.2.3)"
        )
    got = r.got
    order = Order(
        got.get("order", "textual"),
        got.get("alignment", "aligned") == "aligned",
        got.get("order-handle", "default-handle"),
    )
    return replace(d, order=order)


def _integer(r: _Reader, d: Defined) -> Defined:
    """#CONDITIONAL-INT (23.7.2)."""
    condition, form = r.condition(), r.got.get("form", "twos-complement")
    low, high = _bounds_of(condition)
    if d.space.size == SELF_DELIMITING:
        raise r.fail("an integer needs a SIZE, and no self-delimiting-values (X.692 23.7.2.9)")
    if d.space.size == FIXED_TO_MAX and not (low and high):
        raise r.fail(
            "fixed-to-max needs an IF or IF-ALL that leaves classes with both bounds only (X.692 23.7.2.8)"
        )
    transforms = r.got.get("transforms", ())
    for i, t in enumerate(transforms):
        if t.how == "subtract" and (i or not low):
            raise r.fail(
                "subtract:lower-bound is the first transform, under a condition that leaves classes with a lower "
                "bound only (X.692 23.7.2.7)"
            )
    _chained(transforms, "integer", "integer", True, bounds=(0, 0))
    return replace(
        d,
        condition=condition,
        transforms=transforms,
        signed=form.endswith("twos-complement"),
        backwards=form.startswith("reverse"),
    )


def _repetition(r: _Reader, d: Defined) -> Defined:
    """#CONDITIONAL-REPETITION (23.14.2)."""
    if d.space.size == FIXED_TO_MAX:
        raise r.fail("the space of a repetition is not fixed-to-max (X.692 23.14.2.5)")
    return replace(
        d,
        condition=r.condition(),
        stop=r.got.get("stop", Pattern()).bits,
        aligned=r.got.get("alignment") == "aligned",
    )


def _tag(r: _Reader, d: Defined) -> Defined:
    if d.space.size in (FIXED_TO_MAX, SELF_DELIMITING):
        raise r.fail(
            "a tag needs a SIZE, and neither fixed-to-max nor self-delimiting-values (X.692 23.15.2.3)"
        )
    return d


def _open_type(r: _Reader, d: Defined) -> Defined:
    got, unknown = r.got, r.got.get("unknown")
    if d.space.size == SELF_DELIMITING and unknown is None:
        raise r.fail(
            "an open type whose end only its value tells needs UNKNOWN IS (X.692 23.10.3.3)"
        )
    return replace(
        d,
        known=got.get("known"),
        unknown=unknown and r.module.cls(unknown, r.scope),
        unknown_with=got.get("known2"),
    )


_WITH_SPACE = {
    "boolean": _boolean,
    "null": _single,
    "pad": _single,
    "concatenation": _concatenation,
    "#CONDITIONAL-INT": _integer,
    "#CONDITIONAL-REPETITION": _repetition,
    "tag": _tag,
    "opentype": _open_type,
}


def _told(r: _Reader, category: str) -> Defined:
    """#ALTERNATIVES and #OPTIONAL, which a determinant tells (23.1, 23.11)."""
    align, start = r.aligned()
    source = "integer" if category == "alternatives" else "boolean"
    by = r.determinant(SET, source)
    if by.by == POINTER and start is None:
        raise r.fail("a presence told by a pointer needs a START-POINTER (X.692 22.5.2.4)")
    return Defined(
        category,
        align=align,
        start=start,
        by=by,
        by_tag=r.got.get("order") == "tag",
        handle=r.handle(),
    )


def _transform(r: _Reader, c: Cursor) -> Defined:
    """Clause 24: one transform, which its first word names."""
    word = c.need("word", what="the name of a transform").text
    if word not in _READ_TRANSFORM:
        raise c.fail(f"{word} is no transform (X.692 24.1.2)")
    r.fill(_READ_TRANSFORM[word], c)
    c.finish("a transform, which has one operation (X.692 24.1.1)")
    got = r.got
    how, number, table = got.get("how", ""), 0, ()
    if word == "INT-TO-INT":
        how, number, table = how
    chars, codes = got.get("chars"), got.get("bits")
    if how == "mapped":
        if chars is None or codes is None or len(chars) != len(codes):
            raise r.fail(
                "a mapped transform has as many characters as bitstrings (X.692 24.10.10.2, 24.11.6.2)"
            )
        if len(set(chars)) < len(chars) or (
            word == "BITS-TO-CHAR" and len(set(codes)) < len(codes)
        ):
            raise r.fail("an item stands twice in a list (X.692 24.10.10.2, 24.11.6.2)")
        table = tuple(zip(chars, codes) if word == "CHAR-TO-BITS" else zip(codes, chars))
    elif word == "BITS-TO-BITS":
        results = got["results"]
        if len(results) != len(codes) or len(set(codes)) < len(codes):
            raise r.fail(
                "each bitstring of SOURCE-LIST is another one, with one of RESULT-LIST (X.692 24.13.7)"
            )
        table = tuple(zip(codes, results))
    elif word == "BIT-TO-BITS":
        table = _bit_patterns(r)
    true, false = got.get("true"), got.get("false")
    if word == "INT-TO-BOOL":
        if how and (true or false):
            raise r.fail("AS excludes TRUE-IS and FALSE-IS (X.692 24.6.4)")
        if true and false and overlap((*true, *false)):
            raise r.fail("a number is in TRUE-IS and in FALSE-IS (X.692 24.6.8)")
        if not (true or false):
            true, false = (((0, 0),), None) if how == "zero-true" else (None, ((0, 0),))
    defaults = {
        "BOOL-TO-INT": "true-one",
        "INT-TO-BITS": "twos-complement",
        "BITS-TO-INT": "twos-complement",
        "CHAR-TO-BITS": "compact",
        "BITS-TO-CHAR": "iso10646",
    }
    made = Transform(
        word,
        how or defaults.get(word, ""),
        number,
        got.get("size", -1),
        got.get("unit", 1),
        got.get("plus", False),
        " " if got.get("pad") == "spaces" else "0",
        true and tuple(sorted(true)),
        false and tuple(sorted(false)),
        table,
    )
    return Defined("#TRANSFORM", transform=made)


def _bit_patterns(r: _Reader) -> tuple[tuple[str, str], ...]:
    """24.12: the bits for a zero and for a one."""
    zero, one = r.got.get("zero", Pattern("0")), r.got.get("one", Pattern("1"))
    if zero.other and one.other:
        raise r.fail("one of the two patterns at most is different:any (X.692 24.12.6)")
    if zero.other:
        zero = Pattern(one.bits and _turned(one.bits))
    elif one.other:
        one = Pattern(zero.bits and _turned(zero.bits))
    if zero.bits is None or one.bits is None:
        raise r.fail("a bit does not become any-of-length (X.692 24.12.7)")
    if not self_delimiting((zero.bits, one.bits)):
        raise r.fail("one of the two patterns begins the other one, or is it (X.692 24.12.9)")
    return ("0", zero.bits), ("1", one.bits)


def _outer(r: _Reader) -> Defined:
    got = r.got
    unit = got.get("unit", 8)
    pattern = got.get("fill-pattern")
    if pattern is not None and pattern.other:
        raise r.fail("the only pattern here is no different:any (X.692 21.10.9, 25.1.1)")
    made = Outer(
        got.get("point", "reset") == "reset",
        unit,
        r.fill_of("fill"),
        r.reversal(unit),
        got.get("added", "hard-error"),
    )
    return Defined("#OUTER", outer=made)


def read(obj: Obj) -> Defined:
    """What the defined syntax of an object says, or of the one that it is by name."""
    obj = obj.base()
    if obj.defined is None:
        obj.defined = _read(obj)
    return obj.defined


def _read(obj: Obj) -> Defined:
    body = obj.body()
    if isinstance(body, NonEcn):
        raise EcnError(
            f"{obj} is defined outside ECN, by a notation that BCIR does not read (X.692 17.8)"
        )
    if not isinstance(body, Written):
        raise EcnError(f"{obj}: BCIR reads an object of its class by defined syntax (X.692 17.2)")
    r, c, category = _Reader(obj), Cursor(body.items), body.category
    if category == "#TRANSFORM":
        return _transform(r, c)
    syntax = _READ[category]
    if category not in ("bitstring", "characterstring", "octetstring", "integer", "repetition"):
        whole = _whole_replacement(r, syntax, c, category)
        if whole is not None:
            return whole
    r.fill(syntax, c)
    c.finish("the definition")
    if category in _WITH_SPACE:
        return _WITH_SPACE[category](r, _spaced(r, category))
    if category in ("alternatives", "optionality"):
        return _told(r, category)
    if category in ("integer", "repetition"):
        return Defined(category, choices=_listed(r, "23.6.2.2, 23.13.2.2"))
    if category == "#OUTER":
        return _outer(r)
    if category == "checksum":
        algorithm = ChecksumAlgorithm(r.got["algorithm"])
        spec = ChecksumSpec(algorithm, Coverage(r.got.get("covers", "whole")))
        return Defined(category, checksum=spec)
    return _string(r, category)


def _whole_replacement(r: _Reader, syntax: tuple, c: Cursor, category: str) -> Defined | None:
    """The definition of an object that replaces the whole structure, which says nothing else (22.1.1.7 a)."""
    at = next((i for i, p in enumerate(syntax) if isinstance(p, tuple) and p[0] == "REPLACE"), None)
    if at is None:
        return None
    r.fill(syntax[: at + 1], c)
    if "structure" in r.got:
        condition = r.condition() if category.startswith("#CONDITIONAL") else ()
        swap = r.swap()
        if not c.done():
            raise r.fail(
                "nothing else is set where the structure is replaced (X.692 23.1.2.2, 23.3.2.2, 23.5.2.2, "
                "23.7.2.5, 23.8.2.2, 23.10.3.2, 23.11.2.2, 23.12.2.3, 23.14.2.3, 23.15.2.2)"
            )
        return Defined(category, condition=condition, replace=(swap,))
    c.i = 0
    return None


__all__ = [
    "CONTAINER",
    "FIXED_TO_MAX",
    "FLAG_SET",
    "FLAG_USED",
    "HANDLE",
    "NOT_NEEDED",
    "OPTION",
    "PATTERN",
    "POINTER",
    "SELF_DELIMITING",
    "SET",
    "USED",
    "VARIABLE",
    "Align",
    "Contents",
    "Defined",
    "Determinant",
    "Handle",
    "Inner",
    "Order",
    "Outer",
    "Pads",
    "Pattern",
    "Space",
    "Start",
    "Swap",
    "meets",
    "read",
]

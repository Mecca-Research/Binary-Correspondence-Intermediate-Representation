"""The notation of the Encoding Control Notation: Rec. ITU-T X.692 (02/2021) clauses 7, 8, 10, 12 and 14 to 19,
with what its Annexes A, B and C change in the notations of X.680, X.681 and X.683.

`parse` reads a module: an encoding definition module (`Edm`, clause 14) or the encoding link module (`Elm`,
clause 12). `write` gives the one canonical text of a module, which reads back as the same tree, and `digest`
is the SHA-256 of that text.

Some of the notation can only be read by someone who knows what its names stand for: which words may stand in
an object's defined syntax depends on the class that governs it (17.1.3), and what an actual parameter is
depends on the dummy that it is for (C.4). Such places keep the items as they stand (`Syntax`, the actuals of
a `Ref`, the values of a mapping) and the link reads them (`ecn_defined`, `ecn_spec`). Where each of them ends is
seen without that knowledge (17.1.3 NOTE 2).

Readings, where the text leaves something open or says two things:

* Table 1 has no square brackets, but the productions of 16.2.1 and 17.5.1 use them: they are read.
* A set of encoding objects in braces has one member at least: 18.1.6 says so, the production would take none.
* No extension marker stands in a value set: ECN names no use of one.
* The names of a constructor's components differ from one another. X.692 does not say it; its mappings, its
  references and an abstract value could not tell two of one name apart."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

from bcir.frontends.asn1.lexer import MAX_NAME, Asn1SyntaxError, Lexer

from .arcs import arc_number, number_needed
from .ecn_classes import BITFIELD, BOUNDED, BUILTIN, ENCODINGS, RESERVED_CLASSES, SIZED, category
from .tags import Asn1Error


class EcnError(Asn1Error):
    """A specification, a value or an encoding that X.692 does not allow."""


class EcnSyntaxError(EcnError):
    """A text that is not the notation of X.692."""


#: 8.4: the reserved words.
RESERVED = frozenset(
    """ALL AS BEGIN BER BITS BY CER COMPLETED DECODE DER DISTRIBUTION ENCODE ENCODING-CLASS ENCODE-DECODE
    ENCODING-DEFINITIONS END EXCEPT EXPORTS FALSE FIELDS FROM GENERATES IF IMPORTS IN LINK-DEFINITIONS MAPPING
    MAX MIN MINUS-INFINITY NON-ECN-BEGIN NON-ECN-END NULL OPTIONAL-ENCODING OPTIONS ORDERED OUTER
    PER-BASIC-ALIGNED PER-BASIC-UNALIGNED PER-CANONICAL-ALIGNED PER-CANONICAL-UNALIGNED PLUS-INFINITY REFERENCE
    REMAINDER RENAMES SIZE STRUCTURE STRUCTURED TO TRANSFORMS TRUE UNION USE USE-SET VALUES WITH""".split()
)

#: 18.2.1: the encoding object sets that are built in.
BUILTIN_SETS = (
    "PER-BASIC-ALIGNED",
    "PER-BASIC-UNALIGNED",
    "PER-CANONICAL-ALIGNED",
    "PER-CANONICAL-UNALIGNED",
    "BER",
    "CER",
    "DER",
)

#: How deep brackets may stand in one another. The bound is BCIR's: it keeps every later walk of the tree finite.
MAX_DEPTH = 100

#: The names of BCIR's own classes begin so (`ecn_bcir`): X.692 has none of them.
EXTENSION = "#BCIR-"

_NAME = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)*")
_PUNCT = ("::=", "...", "..", "{<", ">}", *"{}()[],.|-:;<>")
_CLOSING = {"{": "}", "(": ")", "[": "]", "{<": ">}"}


# --- the items ------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Atom:
    """One lexical item. `kind` is `word` (a capital letter first), `name` (a small one), `class`, `field`, `number`,
    `realnumber`, `bstring`, `hstring`, `cstring`, `foreign` (the text between NON-ECN-BEGIN and NON-ECN-END), `punct`
    or `end`."""

    kind: str
    text: str
    at: tuple[int, int] = field(default=(0, 0), compare=False, repr=False)


@dataclass(frozen=True)
class Group:
    """The items between two brackets; `open` is the opening one."""

    open: str
    items: tuple
    at: tuple[int, int] = field(default=(0, 0), compare=False, repr=False)


Items = tuple  # of Atom and Group


class _Lexer(Lexer):
    """X.680's lexer with the items of clause 8 (its 12.1's rules for white-space and comments apply)."""

    def _named(self) -> str:
        found = _NAME.match(self.text, self.pos)
        if found is None:
            return ""
        if len(found.group()) > MAX_NAME:
            raise self._error(f"a name is longer than the {MAX_NAME} characters that BCIR reads")
        return self._advance(len(found.group()))

    def _foreign(self) -> str:
        end = self.text.find("NON-ECN-END", self.pos)
        if end < 0:
            raise self._error("NON-ECN-BEGIN without its NON-ECN-END (X.692 17.8.1)")
        return self._advance(end - self.pos)

    def _item(self) -> tuple[str, str]:
        ch = self.text[self.pos]
        if ch.isascii() and ch.isalpha():
            text = self._named()
            return ("word" if ch.isupper() else "name"), text
        if ch in "#&":
            self._advance()
            text = self._named()
            if not text or (ch == "#" and not text[0].isupper()):
                what = (
                    "a class's name begins with a capital letter" if ch == "#" else "a field's name"
                )
                raise self._error(f"{what}, after {ch!r} (X.692 8.3, B.2)")
            return ("class" if ch == "#" else "field"), ch + text
        if "0" <= ch <= "9":
            token = self._number()
            return token.kind, token.text
        if ch in "\"'":
            token = self._quoted()
            return token.kind, token.text
        for punct in _PUNCT:
            if self.text.startswith(punct, self.pos):
                self._advance(len(punct))
                return "punct", punct
        raise self._error(f"{ch!a} is no character of ECN (X.692 7.2)")

    def atoms(self) -> list[Atom]:
        out: list[Atom] = []
        while True:
            self._skip_trivia()
            at = (self.line, self.col)
            if self.pos >= len(self.text):
                out.append(Atom("end", "", at))
                return out
            out.append(Atom(*self._item(), at))
            if out[-1].text == "NON-ECN-BEGIN" and out[-1].kind == "word":
                out.append(Atom("foreign", self._foreign(), (self.line, self.col)))


def _where(at: tuple[int, int]) -> str:
    return f"{at[0]}:{at[1]}: "


def items(text: str) -> tuple[Items, tuple[int, int]]:
    """The items of a text, those between brackets as groups, and where the text ends."""
    try:
        atoms = _Lexer(text, "").atoms()
    except Asn1SyntaxError as exc:
        raise EcnSyntaxError(f"{exc.line}:{exc.column}: {exc.message}") from None
    end = atoms.pop()
    stack: list[tuple[Atom | None, list]] = [(None, [])]
    for atom in atoms:
        if atom.kind == "punct" and atom.text in _CLOSING:
            if len(stack) > MAX_DEPTH:
                raise EcnSyntaxError(f"{_where(atom.at)}brackets stand deeper than {MAX_DEPTH}")
            stack.append((atom, []))
        elif atom.kind == "punct" and atom.text in _CLOSING.values():
            opened, inner = stack.pop()
            if opened is None or _CLOSING[opened.text] != atom.text:
                raise EcnSyntaxError(f"{_where(atom.at)}{atom.text!r} closes nothing")
            stack[-1][1].append(Group(opened.text, tuple(inner), opened.at))
        else:
            stack[-1][1].append(atom)
    if len(stack) > 1:
        raise EcnSyntaxError(f"{_where(stack[-1][0].at)}{stack[-1][0].text!r} is not closed")
    return tuple(stack[0][1]), end.at


class Cursor:
    """Items, read from the left."""

    def __init__(self, of: Items, at: tuple[int, int] = (0, 0), end: tuple[int, int] | None = None):
        self.items, self.i, self.at = tuple(of), 0, at
        self._end = Atom("end", "", end or (self.items[-1].at if self.items else at))

    @classmethod
    def within(cls, group: Group) -> Cursor:
        return cls(group.items, group.at)

    def peek(self, ahead: int = 0) -> Atom | Group:
        return self.items[self.i + ahead] if self.i + ahead < len(self.items) else self._end

    def next(self) -> Atom | Group:
        item = self.peek()
        self.i += 1
        return item

    def fail(self, message: str) -> EcnSyntaxError:
        return EcnSyntaxError(_where(self.peek().at) + message)

    def sees(self, kind: str, text: str | None = None, ahead: int = 0) -> bool:
        item = self.peek(ahead)
        if isinstance(item, Group):
            return kind == item.open
        return item.kind == kind and (text is None or item.text == text)

    def take(self, kind: str, text: str | None = None) -> Atom | Group | None:
        return self.next() if self.sees(kind, text) else None

    def need(self, kind: str, text: str | None = None, what: str = "") -> Atom | Group:
        item = self.take(kind, text)
        if item is None:
            raise self.fail(f"{shown(self.peek())} stands where {what or text or kind} is needed")
        return item

    def word(self, *words: str) -> bool:
        """Whether these words stand here, one after the other; then they are read."""
        if all(self.sees("word", w, i) for i, w in enumerate(words)):
            self.i += len(words)
            return True
        return False

    def words(self, *words: str) -> None:
        for w in words:
            self.need("word", w)

    def punct(self, text: str) -> bool:
        return self.take("punct", text) is not None

    def done(self) -> bool:
        return self.i >= len(self.items)

    def finish(self, what: str) -> None:
        if not self.done():
            raise self.fail(f"{shown(self.peek())} stands after {what}")

    def split(self, separators=(",",), least: int = 1, what: str = "the list") -> list[Cursor]:
        """The parts of the rest that `separators` (punctuation, or a word) keep apart, each with an item or more."""
        parts: list[list] = [[]]
        rest = self.items[self.i :]
        self.i = len(self.items)
        for item in rest:
            if (
                isinstance(item, Atom)
                and item.kind in ("punct", "word")
                and item.text in separators
            ):
                parts.append([])
            else:
                parts[-1].append(item)
        if parts == [[]] and least == 0:
            return []
        if any(not p for p in parts):
            raise EcnSyntaxError(f"{_where(self.at)}{what} has a part without anything in it")
        return [Cursor(p, p[0].at, self._end.at) for p in parts]


def shown(item: Atom | Group) -> str:
    if isinstance(item, Group):
        return f"{item.open!r}"
    return "the end" if item.kind == "end" else repr(item.text)


# --- the tree -------------------------------------------------------------------------------------------------


def _at():
    return field(default=(0, 0), compare=False, repr=False)


@dataclass(frozen=True)
class Ref:
    """A name of a class (with its `#`), an object or an object set: alone, with the module that it is taken from
    (10.6), or with actual parameters (C.3), each the items that stand for it."""

    name: str
    module: str | None = None
    actuals: tuple[Items, ...] | None = None
    at: tuple[int, int] = _at()

    def __str__(self) -> str:
        return write_ref(self)


@dataclass(frozen=True)
class Range:
    """16.2.10's EffectiveRange; None is MIN or MAX."""

    low: int | None
    high: int | None


@dataclass(frozen=True)
class Field:
    """A class where it is a field: a built-in one, with bounds or with a size (16.2.6), or a defined one."""

    ref: Ref
    bounds: Range | None = None
    size: Range | None = None


@dataclass(frozen=True)
class Tagged:
    """16.2.1's TaggedStructure: a class of the tag category, perhaps its number, and what it stands before."""

    ref: Ref
    number: int | None
    element: Field | Build


@dataclass(frozen=True)
class Part:
    """A component of a constructor: its name (a repetition's may have none), its structure, and the class of the
    optionality category that says whether it is there (16.5.1)."""

    name: str | None
    element: Field | Tagged | Build
    optional: Ref | None = None


@dataclass(frozen=True)
class Build:
    """A constructor with its components (16.3 to 16.5); `size` is a repetition's."""

    ref: Ref
    parts: tuple[Part, ...]
    size: Range | None = None


Structure = Field | Tagged | Build


@dataclass(frozen=True)
class SetOf:
    """18.1.5's EncodingObjectSetSpec: objects and object sets."""

    members: tuple[Ref, ...]
    at: tuple[int, int] = _at()


@dataclass(frozen=True)
class Combined:
    """13.1.3's CombinedEncodings, or a set assignment's right side: a set, and the one that completes it."""

    primary: Ref | SetOf
    secondary: Ref | SetOf | None = None


@dataclass(frozen=True)
class Syntax:
    """An object by defined syntax (17.2): the items between the braces."""

    items: Items
    at: tuple[int, int] = _at()


@dataclass(frozen=True)
class EncodeWith:
    encodings: Combined
    at: tuple[int, int] = _at()


@dataclass(frozen=True)
class ByMapping:
    """17.4's EncodeByValueMapping. `kind` is `values`, `fields`, `transforms`, `ordered`, `distribution` or `bits`;
    `data` is what the mapping says: pairs of items, objects, `(range or None for REMAINDER, name)`, or `((low, high),
    (bits, bits))`."""

    target: Ref
    kind: str
    data: tuple
    encoding: Object | Ref
    by_set: bool = False
    at: tuple[int, int] = _at()


USE_SET = "USE-SET"


@dataclass(frozen=True)
class ComponentEncoding:
    """17.5.7's ComponentEncoding; an encoding is an object or `USE_SET`."""

    name: str | None
    tag: Object | str | None
    encoding: Object | str
    optional: Object | str | None = None
    at: tuple[int, int] = _at()


@dataclass(frozen=True)
class EncodeStructure:
    """17.5: the encodings of the components, that of the constructor with the tag before it, and the set for the
    rest."""

    parts: tuple[ComponentEncoding, ...]
    structured: tuple[Object | str | None, Object | str] | None
    encodings: Combined | None
    at: tuple[int, int] = _at()


@dataclass(frozen=True)
class EncodeDecode:
    encode: Object
    decode: Object
    at: tuple[int, int] = _at()


@dataclass(frozen=True)
class Options:
    objects: tuple[Object, ...]
    alternatives: Object
    at: tuple[int, int] = _at()


@dataclass(frozen=True)
class NonEcn:
    """17.8: an object in a notation of someone else's, which `oid` names."""

    oid: tuple[int, ...] | None
    text: str
    at: tuple[int, int] = _at()


Object = Ref | Syntax | EncodeWith | ByMapping | EncodeStructure | EncodeDecode | Options | NonEcn


@dataclass(frozen=True)
class Parameter:
    """A dummy parameter (C.1). `governor` is None for a class, `REFERENCE`, `ENCODINGS`, a `Ref` for an object or a
    list of objects of that class, `(Ref, "&field")` for a value, a value set or a list of values, or the word of a
    type."""

    name: str
    governor: str | Ref | tuple[Ref, str] | None = None


@dataclass(frozen=True)
class Assignment:
    """An assignment (14.5) of a class, an object or an object set; `parameters` is None without a parameter list."""

    kind: str
    name: str
    body: Structure | Object | Combined
    governor: Ref | None = None
    parameters: tuple[Parameter, ...] | None = None
    at: tuple[int, int] = _at()


@dataclass(frozen=True)
class ModuleRef:
    name: str
    oid: tuple[int, ...] | None = None


@dataclass(frozen=True)
class Symbol:
    """A name in an imports or an exports list; `parameterized` where `{< >}` stands behind it (C.3)."""

    name: str
    module: str | None = None
    parameterized: bool = False


@dataclass(frozen=True)
class Import:
    symbols: tuple[Symbol, ...]
    source: ModuleRef
    selection: str | None = None


@dataclass(frozen=True)
class Region:
    """15.3.1's Region: a generated structure, or a component of it."""

    ref: Ref
    path: tuple[str, ...] = ()


@dataclass(frozen=True)
class NameChange:
    """15.2.1: `included` is None for ALL."""

    original: Ref
    new: str
    included: tuple[Region, ...] | None
    excluded: tuple[Region, ...] = ()


@dataclass(frozen=True)
class Generation:
    """15.1.1's ExplicitGeneration; `changes` is empty for GENERATES."""

    changes: tuple[NameChange, ...]
    source: ModuleRef


@dataclass(frozen=True)
class Edm:
    """An encoding definition module. `exports` is None without an exports clause, `ALL`, or the symbols."""

    name: str
    oid: tuple[int, ...] | None = None
    exports: str | tuple[Symbol, ...] | None = None
    renames: tuple[Generation, ...] = ()
    imports: tuple[Import, ...] = ()
    assignments: tuple[Assignment, ...] = ()
    extensions: tuple[str, ...] = ()


@dataclass(frozen=True)
class Application:
    classes: tuple[Ref, ...]
    encodings: Combined


@dataclass(frozen=True)
class Elm:
    """The encoding link module."""

    name: str
    oid: tuple[int, ...] | None = None
    imports: tuple[Import, ...] = ()
    applications: tuple[Application, ...] = ()
    extensions: tuple[str, ...] = ()


# --- names ----------------------------------------------------------------------------------------------------


def _parted(c: Cursor, items_: Items, at, what: str) -> tuple[Items, ...]:
    return tuple(p.items for p in Cursor(items_, at).split(what=what))


def _actuals(c: Cursor) -> tuple[Items, ...] | None:
    group = c.take("{<")
    if group is None:
        return None
    return _parted(c, group.items, group.at, "a list of actual parameters")


def _from_module(c: Cursor, kinds) -> str | None:
    """The module of an external reference (10.6), if one stands here."""
    if (
        c.sees("word")
        and c.sees("punct", ".", 1)
        and c.peek(2).__class__ is Atom
        and c.peek(2).kind in kinds
    ):
        module = _module_name(c)
        c.next()
        return module
    return None


def _module_name(c: Cursor) -> str:
    atom = c.need("word", what="a module's name")
    if atom.text in RESERVED:
        raise EcnSyntaxError(f"{_where(atom.at)}{atom.text!r} is a reserved word (X.692 8.4)")
    return atom.text


def class_ref(c: Cursor) -> Ref:
    """DefinedOrBuiltinEncodingClass (10.9.1)."""
    at = c.peek().at
    module = _from_module(c, ("class",))
    name = c.need("class", what="a class").text
    if name == ENCODINGS:
        raise EcnSyntaxError(
            f"{_where(at)}#ENCODINGS governs a set of objects and is no class (X.692 18.1.2)"
        )
    actuals = _actuals(c)
    if actuals is not None and module is None and name in BUILTIN:
        raise EcnSyntaxError(f"{_where(at)}{name} is built in and takes no parameters")
    return Ref(name, module, actuals, at)


def object_ref(c: Cursor) -> Ref:
    """DefinedEncodingObject (10.9.2)."""
    at = c.peek().at
    module = _from_module(c, ("name",))
    return Ref(c.need("name", what="an encoding object").text, module, _actuals(c), at)


def set_ref(c: Cursor, builtin: bool = True) -> Ref:
    """DefinedOrBuiltinEncodingObjectSet (10.9.3), or with `builtin` false DefinedEncodingObjectSet."""
    at = c.peek().at
    module = _from_module(c, ("word",))
    name = c.need("word", what="an encoding object set").text
    if name in BUILTIN_SETS and module is None:
        if not builtin:
            raise EcnSyntaxError(
                f"{_where(at)}the built-in set {name} is no member of a set in braces (X.692 18.1.5)"
            )
        return Ref(name, at=at)
    if name in RESERVED:
        raise EcnSyntaxError(
            f"{_where(at)}{name!r} is a reserved word and names no encoding object set (X.692 8.2)"
        )
    return Ref(name, module, _actuals(c), at)


# --- structures (clause 16) -----------------------------------------------------------------------------------


def _signed(c: Cursor) -> int:
    minus = c.punct("-")
    value = int(c.need("number", what="a number").text)
    if minus and value == 0:
        raise c.fail("zero has no sign (X.680 19.1)")
    return -value if minus else value


def _effective(c: Cursor, size: bool) -> Range:
    """16.2.10's EffectiveRange, with what 16.2.11 says of one that is a size."""
    if c.word("MIN"):
        if size:
            raise c.fail("a size has no MIN (X.692 16.2.11)")
        low = None
    else:
        low = _signed(c)
    if c.punct(".."):
        high = None if c.word("MAX") else _signed(c)
    elif low is None:
        raise c.fail("MIN stands alone, where only a range has it (X.692 16.2.10)")
    else:
        high = low
    c.finish("a range")
    if size and ((low or 0) < 0 or (high or 0) < 0):
        raise c.fail("a size is not negative (X.692 16.2.11)")
    if low is not None and high is not None and low > high:
        raise c.fail(f"no value lies between {low} and {high}")
    return Range(low, high)


def _size(group: Group) -> Range:
    c = Cursor.within(group)
    c.words("SIZE")
    inner = c.need("(")
    c.finish("a size")
    return _effective(Cursor.within(inner), True)


def _untagged(c: Cursor, top: bool) -> Field | Build:
    ref = class_ref(c)
    builtin = ref.module is None and ref.name in BUILTIN
    body = c.take("{")
    if body is not None:
        parts = _parts(Cursor.within(body))
        limits = c.take("(")
        size = _size(limits) if limits is not None else None
        kind = category(ref.name) if builtin else None
        if kind is not None:
            built_as(kind, ref, parts, size)
        return Build(ref, parts, size)
    limits = c.take("(")
    if builtin and not top and category(ref.name) not in BITFIELD:
        raise EcnSyntaxError(
            f"{_where(ref.at)}{ref.name} is no field of a structure (X.692 16.2.6)"
        )
    if limits is None:
        return Field(ref)
    if builtin and ref.name in BOUNDED:
        return Field(ref, bounds=_effective(Cursor.within(limits), False))
    if builtin and ref.name in SIZED:
        return Field(ref, size=_size(limits))
    raise EcnSyntaxError(
        f"{_where(limits.at)}{ref.name} takes neither bounds nor a size (X.692 16.2.6)"
    )


def built_as(kind: str, ref: Ref, parts: tuple[Part, ...], size: Range | None) -> None:
    """What 16.3.1, 16.4.1 and 16.5.1 ask of a constructor of this category."""
    where = _where(ref.at)
    if kind not in ("alternatives", "concatenation", "repetition"):
        raise EcnSyntaxError(
            f"{where}{ref} is no constructor: nothing stands in braces after it (X.692 16.2.12)"
        )
    if kind == "repetition":
        if len(parts) != 1 or parts[0].optional is not None:
            raise EcnSyntaxError(
                f"{where}{ref} repeats one structure, which is not optional (X.692 16.4.1)"
            )
        return
    if size is not None:
        raise EcnSyntaxError(
            f"{where}only a repetition has a size, and {ref} is none (X.692 16.4.1)"
        )
    if any(p.name is None for p in parts):
        raise EcnSyntaxError(f"{where}a component of {ref} has no name (X.692 16.3.1, 16.5.1)")
    if kind == "alternatives" and (not parts or any(p.optional is not None for p in parts)):
        raise EcnSyntaxError(
            f"{where}{ref} has one alternative or more, none of them optional (X.692 16.3.1)"
        )


def _parts(c: Cursor) -> tuple[Part, ...]:
    if c.done():
        return ()
    if not c.sees("name"):
        element = structure(c)
        c.finish("the structure that a repetition repeats")
        return (Part(None, element),)
    out: list[Part] = []
    for part in c.split(what="a list of components"):
        name = part.need("name", what="a component's name").text
        element = structure(part)
        optional = None
        if part.word("OPTIONAL-ENCODING"):
            optional = class_ref(part)
            if (
                optional.module is None
                and optional.name in BUILTIN
                and optional.name != "#OPTIONAL"
            ):
                raise part.fail(f"{optional} is not of the optionality category (X.692 16.5.2)")
        part.finish("a component")
        if any(name == p.name for p in out):
            raise part.fail(f"two components are called {name!r}")
        out.append(Part(name, element, optional))
    return tuple(out)


def structure(c: Cursor, top: bool = False) -> Structure:
    """16.2.1's EncodingStructure; with `top` a class assignment's right side, which may be any built-in class."""
    group = c.take("[")
    if group is None:
        return _untagged(c, top)
    tag = Cursor.within(group)
    ref = class_ref(tag)
    if ref.module is None and ref.name in BUILTIN and ref.name != "#TAG":
        raise tag.fail(f"{ref} is not of the tag category (X.692 16.2.4)")
    value = tag.take("(")
    number = None
    if value is not None:
        inner = Cursor.within(value)
        number = int(inner.need("number", what="a tag's number").text)
        inner.finish("a tag's number")
    tag.finish("a tag")
    if c.sees("["):
        raise c.fail("a tag stands right behind another one (X.692 16.2.2)")
    return Tagged(ref, number, _untagged(c, False))


# --- encoding object sets and objects (clauses 17, 18 and 19) ----------------------------------------------------


def object_set(c: Cursor) -> Ref | SetOf:
    """18.1.1's EncodingObjectSet."""
    group = c.take("{")
    if group is None:
        return set_ref(c)
    members = []
    inner = Cursor.within(group)
    for part in inner.split(("|", "UNION"), what="a set of encoding objects (X.692 18.1.6)"):
        named = part.sees("name") or (part.sees("punct", ".", 1) and part.sees("name", None, 2))
        members.append(object_ref(part) if named else set_ref(part, builtin=False))
        part.finish("a member of a set")
    return SetOf(tuple(members), group.at)


def _completed(c: Cursor, primary: Ref | SetOf) -> Combined:
    return Combined(primary, object_set(c) if c.word("COMPLETED", "BY") else None)


def combined(c: Cursor) -> Combined:
    """13.1.3's CombinedEncodings."""
    c.words("WITH")
    return _completed(c, object_set(c))


def _or_use_set(c: Cursor) -> Object | str:
    return USE_SET if c.word(USE_SET) else encoding_object(c)


def _tag_encoding(c: Cursor) -> Object | str | None:
    group = c.take("[")
    if group is None:
        return None
    inner = Cursor.within(group)
    encoding = _or_use_set(inner)
    inner.finish("the encoding of a tag")
    return encoding


def _named_here(c: Cursor) -> bool:
    """Whether a component's identifier stands here, and not an object's name (17.5.10)."""
    after = c.peek(1)
    if not c.sees("name"):
        return False
    if isinstance(after, Group):
        return after.open in ("{", "[")
    return after.kind in ("name", "foreign") or (
        after.kind == "word" and after.text not in ("STRUCTURED", "OPTIONAL-ENCODING")
    )


def _component_encoding(c: Cursor) -> ComponentEncoding:
    at = c.peek().at
    name = c.next().text if _named_here(c) else None
    tag = _tag_encoding(c)
    encoding = _or_use_set(c)
    optional = None
    if c.word("OPTIONAL-ENCODING"):
        if name is None:
            raise c.fail(
                "the encoding of an optional component begins with its identifier (X.692 17.5.10)"
            )
        optional = _or_use_set(c)
    return ComponentEncoding(name, tag, encoding, optional, at)


def _encode_structure(c: Cursor, at) -> EncodeStructure:
    c.words("ENCODE", "STRUCTURE")
    inner = Cursor.within(c.need("{"))
    parts: list[ComponentEncoding] = []
    while not inner.done() and not inner.sees("word", "STRUCTURED"):
        parts.append(_component_encoding(inner))
        if not inner.punct(","):
            break
        if inner.done() or inner.sees("word", "STRUCTURED"):
            raise inner.fail("a comma stands behind the last component's encoding (X.692 17.5.7)")
    structured = None
    if inner.word("STRUCTURED", "WITH"):
        structured = (_tag_encoding(inner), _or_use_set(inner))
    inner.finish("the encodings of a structure")
    encodings = None if c.done() else combined(c)
    return EncodeStructure(tuple(parts), structured, encodings, at)


def _bits(c: Cursor) -> str:
    """19.7.10's BitValue."""
    if c.sees("hstring"):
        return "".join(f"{int(d, 16):04b}" for d in c.next().text)
    return c.need("bstring", what="a bstring or an hstring").text


def _int_range(c: Cursor) -> tuple[int, int]:
    low = _signed(c)
    if not c.punct(".."):
        return low, low
    high = _signed(c)
    if high <= low:
        raise c.fail(f"a range rises, and {low}..{high} does not (X.692 19.6.8, 19.7.15)")
    return low, high


def _distribution(part: Cursor, last: bool) -> tuple:
    if part.word("REMAINDER"):
        if not last:
            raise part.fail("REMAINDER stands last (X.692 19.6.10)")
        chosen = None
    else:
        chosen = _int_range(part)
    part.words("TO")
    return chosen, part.need("name", what="a field's name").text


def _to_bits(part: Cursor) -> tuple:
    low, high = _int_range(part)
    part.words("TO")
    first = last = _bits(part)
    if low != high:
        part.need("punct", "..")
        last = _bits(part)
        if len(first) != len(last):
            raise part.fail(
                "the bits at the two ends of a range are not equally many (X.692 19.7.14)"
            )
        if not first or int(last, 2) - int(first, 2) != high - low:
            raise part.fail(
                "a range of bits is not as wide as that of its integers (X.692 19.7.16)"
            )
    return (low, high), (first, last)


def _disjoint(ranges, c: Cursor, clause: str) -> None:
    seen: list[tuple[int, int]] = []
    for low, high in ranges:
        if any(low <= b and a <= high for a, b in seen):
            raise c.fail(f"a value is mapped twice (X.692 {clause})")
        seen.append((low, high))


def _by_mapping(c: Cursor, at) -> ByMapping:
    c.words("USE")
    target = class_ref(c)
    c.words("MAPPING")
    if c.word("FIELDS"):
        kind, data = "fields", ()
    elif c.word("ORDERED", "VALUES"):
        kind, data = "ordered", ()
    elif c.word("VALUES"):
        kind, pairs = "values", []
        for part in Cursor.within(c.need("{")).split(what="a list of mapped values"):
            two = part.split(("TO",), what="a mapped value")
            if len(two) != 2:
                raise EcnSyntaxError(
                    f"{_where(part.at)}a mapped value is `value TO value` (X.692 19.2.5)"
                )
            pairs.append((two[0].items, two[1].items))
        data = tuple(pairs)
    elif c.word("TRANSFORMS"):
        kind, data = "transforms", object_list(c)
    elif c.word("DISTRIBUTION"):
        kind = "distribution"
        parts = Cursor.within(c.need("{")).split(what="a distribution")
        data = tuple(_distribution(p, i == len(parts) - 1) for i, p in enumerate(parts))
        for p in parts:
            p.finish("a distribution")
        _disjoint([d[0] for d in data if d[0]], c, "19.6.11")
    elif c.word("TO", "BITS"):
        kind = "bits"
        parts = Cursor.within(c.need("{")).split(what="a mapping to bits")
        data = tuple(_to_bits(p) for p in parts)
        for p in parts:
            p.finish("a mapping to bits")
        _disjoint([d[0] for d in data], c, "19.1.6")
    else:
        raise c.fail(f"{shown(c.peek())} begins no mapping of values (X.692 19.1.7)")
    c.words("WITH")
    if (
        c.sees("word")
        and c.peek().text != "NON-ECN-BEGIN"
        and not (c.sees("punct", ".", 1) and c.sees("name", None, 2))
    ):
        return ByMapping(target, kind, data, set_ref(c), True, at)
    return ByMapping(target, kind, data, encoding_object(c), False, at)


def object_list(c: Cursor) -> tuple[Object, ...]:
    """An OrderedEncodingObjectList (B.12): encoding objects in braces, with commas between them."""
    out = []
    for part in Cursor.within(c.need("{", what="a list of encoding objects")).split(
        what="a list of objects"
    ):
        out.append(encoding_object(part))
        part.finish("an encoding object")
    return tuple(out)


def _definitive(group: Group) -> tuple[int, ...]:
    """A DefinitiveIdentifier's arcs: numbers, `name(number)`, where the name says nothing of the value (X.680 32.10),
    and names that X.660 gives a number itself."""
    c = Cursor.within(group)
    arcs: list[int] = []
    root = None
    while not c.done():
        if c.sees("number"):
            arcs.append(int(c.next().text))
            continue
        name = c.need("name", what="an arc of an object identifier").text
        value = c.take("(")
        if value is not None:
            inner = Cursor.within(value)
            root = name if not arcs else root
            arcs.append(int(inner.need("number", what="an arc's number").text))
            inner.finish("an arc's number")
            continue
        number = arc_number(name, tuple(arcs))
        if number is None:
            raise c.fail(f"no arc is called {name!r} here (X.680 32.7)")
        wanted = number_needed(name, tuple(arcs), root)
        if wanted:
            raise c.fail(f"{name!r} is written with its number, {name}({number}){wanted}")
        arcs.append(number)
    if len(arcs) < 2 or arcs[0] > 2 or (arcs[0] < 2 and arcs[1] > 39):
        raise EcnSyntaxError(f"{_where(group.at)}{arcs} is no object identifier (X.660 7.6)")
    return tuple(arcs)


def definitive_identifier(c: Cursor) -> tuple[int, ...] | None:
    """A.1's DefinitiveIdentifier, or None where it is empty."""
    group = c.take("{")
    return None if group is None else _definitive(group)


_OPENING_BRACES = re.compile(r"\s*(\{[^{}]*\})")


def _non_ecn(c: Cursor) -> NonEcn:
    at = c.next().at
    text = c.next().text
    oid = None
    braces = _OPENING_BRACES.match(text)
    if braces is not None:
        try:
            (group,), _ = items(braces.group(1))
            oid, text = _definitive(group), text[braces.end() :]
        except EcnError:
            oid = None  # what stands in braces is no identifier: it belongs to the text
    if not text:
        raise EcnSyntaxError(
            f"{_where(at)}nothing stands between NON-ECN-BEGIN and NON-ECN-END (X.692 8.6)"
        )
    c.words("NON-ECN-END")
    return NonEcn(oid, text, at)


def encoding_object(c: Cursor) -> Object:
    """17.1.5's EncodingObject."""
    if c.sees("word", "NON-ECN-BEGIN"):
        return _non_ecn(c)
    if not c.sees("{"):
        return object_ref(c)
    group = c.next()
    inner, at = Cursor.within(group), group.at
    if inner.sees("word", "ENCODE") and inner.sees("word", "STRUCTURE", 1):
        out: Object = _encode_structure(inner, at)
    elif inner.word("ENCODE"):
        out = EncodeWith(combined(inner), at)
    elif inner.sees("word", "USE"):
        out = _by_mapping(inner, at)
    elif inner.word("ENCODE-DECODE"):
        encode = encoding_object(inner)
        inner.words("DECODE", "AS", "IF")
        out = EncodeDecode(encode, encoding_object(inner), at)
    elif inner.word("OPTIONS"):
        objects = object_list(inner)
        inner.words("WITH")
        out = Options(objects, encoding_object(inner), at)
    else:
        return Syntax(group.items, at)
    inner.finish("an encoding object")
    return out


# --- modules --------------------------------------------------------------------------------------------------


def _symbol(c: Cursor, exported: bool) -> Symbol:
    module = _from_module(c, ("class",))
    atom = c.next()
    if not isinstance(atom, Atom) or atom.kind not in ("class", "name", "word"):
        raise EcnSyntaxError(
            f"{_where(atom.at)}{shown(atom)} is no name of a class, an object or a set (X.692 A.1)"
        )
    if atom.kind == "word" and atom.text in RESERVED:
        raise EcnSyntaxError(f"{_where(atom.at)}{atom.text!r} is a reserved word (X.692 8.4)")
    if atom.text == ENCODINGS or (exported and module is None and atom.text in RESERVED_CLASSES):
        raise EcnSyntaxError(
            f"{_where(atom.at)}{atom.text} is built in: no list has it (X.692 14.7, A.1)"
        )
    braces = c.take("{<")
    if braces is not None and braces.items:
        raise EcnSyntaxError(
            f"{_where(braces.at)}a list of names says {{< >}} and no parameter (X.692 C.3)"
        )
    return Symbol(atom.text, module, braces is not None)


def _symbols(c: Cursor, exported: bool) -> tuple[Symbol, ...]:
    out = [_symbol(c, exported)]
    while c.punct(","):
        out.append(_symbol(c, exported))
    return tuple(out)


def _module_ref(c: Cursor) -> ModuleRef:
    return ModuleRef(_module_name(c), definitive_identifier(c))


def _exports(c: Cursor) -> str | tuple[Symbol, ...] | None:
    if not c.word("EXPORTS"):
        return None
    if c.word("ALL"):
        out: str | tuple = "ALL"
    else:
        out = () if c.sees("punct", ";") else _symbols(c, True)
    c.need("punct", ";")
    return out


def _region(c: Cursor) -> Region:
    ref = class_ref(c)
    if ref.actuals is not None:
        raise c.fail("a region is named without parameters (X.692 15.3.1)")
    path = []
    while c.punct("."):
        path.append(c.need("name", what="a component's name").text)
    return Region(ref, tuple(path))


def _regions(c: Cursor) -> tuple[Region, ...]:
    out = [_region(c)]
    while c.punct(","):
        out.append(_region(c))
    return tuple(out)


def _generation(c: Cursor) -> Generation:
    changes: list[NameChange] = []
    if not c.word("GENERATES"):
        while not c.sees("word", "FROM"):
            original = class_ref(c)
            if original.actuals is not None:
                raise c.fail(
                    "a class whose name changes is named without parameters (X.692 15.2.1)"
                )
            c.words("AS")
            new = _new_class(c)
            c.words("IN")
            included = None if c.word("ALL") else _regions(c)
            excluded = _regions(c) if c.word("EXCEPT") else ()
            changes.append(NameChange(original, new, included, excluded))
        if not changes:
            raise c.fail("a renames clause changes a name, or says GENERATES (X.692 15.1.1)")
    c.words("FROM")
    return Generation(tuple(changes), _module_ref(c))


def _new_class(c: Cursor) -> str:
    atom = c.need("class", what="a new class's name")
    if atom.text in RESERVED_CLASSES or atom.text.startswith(EXTENSION):
        raise EcnSyntaxError(f"{_where(atom.at)}{atom.text} is built in (X.692 8.3)")
    return atom.text


def _renames(c: Cursor) -> tuple[Generation, ...]:
    if not c.word("RENAMES"):
        return ()
    out = [_generation(c)]
    while not c.punct(";"):
        out.append(_generation(c))
    return tuple(out)


def _imports(c: Cursor) -> tuple[Import, ...]:
    if not c.word("IMPORTS"):
        return ()
    out: list[Import] = []
    while not c.punct(";"):
        symbols = _symbols(c, False)
        c.words("FROM")
        source = _module_ref(c)
        selection = None
        for word in ("SUCCESSORS", "DESCENDANTS"):
            if c.word("WITH", word):
                selection = word
        out.append(Import(symbols, source, selection))
    return tuple(out)


def _governor(c: Cursor):
    if c.word("REFERENCE"):
        return "REFERENCE"
    if c.take("class", ENCODINGS):
        return "ENCODINGS"
    if c.sees("class") or c.sees("class", None, 2):
        ref = class_ref(c)
        if c.punct("."):
            return ref, c.need("field", what="a field of the class").text
        return ref
    return c.need("word", what="a governor").text


def _parameters(c: Cursor) -> tuple[Parameter, ...] | None:
    group = c.take("{<")
    if group is None:
        return None
    out: list[Parameter] = []
    for part in Cursor.within(group).split(what="a parameter list"):
        governor = None
        if any(isinstance(i, Atom) and i.text == ":" for i in part.items):
            governor = _governor(part)
            part.need("punct", ":")
        atom = part.next()
        kinds = {None: ("class",), "REFERENCE": ("name",), "ENCODINGS": ("word",)}
        wanted = kinds.get(
            governor if isinstance(governor, str) else (None if governor is None else ""),
            ("name", "word"),
        )
        if not isinstance(atom, Atom) or atom.kind not in wanted:
            raise EcnSyntaxError(
                f"{_where(atom.at)}{shown(atom)} is no dummy parameter of its governor (X.692 C.1)"
            )
        if atom.text in RESERVED or atom.text in RESERVED_CLASSES:
            raise EcnSyntaxError(
                f"{_where(atom.at)}{atom.text!r} is a reserved name (X.692 8.4, 8.5)"
            )
        part.finish("a parameter")
        if any(atom.text == p.name for p in out):
            raise EcnSyntaxError(
                f"{_where(atom.at)}two parameters are called {atom.text!r} (X.683 8.4)"
            )
        out.append(Parameter(atom.text, governor))
    return tuple(out)


def _assignment(c: Cursor) -> Assignment:
    at = c.peek().at
    if c.sees("class"):
        name = _new_class(c)
        parameters = _parameters(c)
        c.need("punct", "::=")
        return Assignment("class", name, structure(c, top=True), None, parameters, at)
    if c.sees("name"):
        name = c.next().text
        parameters = _parameters(c)
        governor = class_ref(c)
        c.need("punct", "::=")
        return Assignment("object", name, encoding_object(c), governor, parameters, at)
    name = c.need("word", what="an assignment").text
    if name in RESERVED:
        raise EcnSyntaxError(
            f"{_where(at)}{name!r} is a reserved word and names no encoding object set (X.692 8.2)"
        )
    parameters = _parameters(c)
    c.need("class", ENCODINGS)
    c.need("punct", "::=")
    return Assignment("set", name, _completed(c, object_set(c)), None, parameters, at)


def _application(c: Cursor) -> Application:
    c.words("ENCODE")
    classes = [class_ref(c)]
    while c.punct(","):
        classes.append(class_ref(c))
    for ref in classes:
        if ref.actuals is not None:
            raise EcnSyntaxError(
                f"{_where(ref.at)}{ref.name} has parameters, as no generated structure has (12.2.1)"
            )
    return Application(tuple(classes), combined(c))


def _extensions(tree: Items, allowed) -> tuple[str, ...]:
    """The extensions of BCIR's that the items use, each of which the reader of the text must allow."""
    from .ecn_bcir import CLASSES

    used: set[str] = set()
    stack = list(tree)
    while stack:
        item = stack.pop()
        if isinstance(item, Group):
            stack.extend(item.items)
        elif item.kind == "class" and item.text.startswith(EXTENSION):
            name = CLASSES[item.text][0] if item.text in CLASSES else None
            if name is None:
                raise EcnSyntaxError(
                    f"{_where(item.at)}{item.text} is not X.692, and no extension of BCIR's defines it"
                )
            if name not in allowed:
                raise EcnSyntaxError(
                    f"{_where(item.at)}{item.text} is not X.692: it is BCIR's extension {name!r}, which this reading "
                    f"does not allow (extensions={{{name!r}}})"
                )
            used.add(name)
    return tuple(sorted(used))


def _module(c: Cursor, extensions: tuple[str, ...]) -> Edm | Elm:
    name = _module_name(c)
    oid = definitive_identifier(c)
    linking = c.word("LINK-DEFINITIONS")
    if not linking:
        c.words("ENCODING-DEFINITIONS")
    c.need("punct", "::=")
    c.words("BEGIN")
    if linking:
        imports = _imports(c)
        applications = [_application(c)]
        while not c.word("END"):
            applications.append(_application(c))
        return Elm(name, oid, imports, tuple(applications), extensions)
    exports, renames, imports = _exports(c), _renames(c), _imports(c)
    assignments: list[Assignment] = []
    while not c.word("END"):
        assignments.append(_assignment(c))
    return Edm(name, oid, exports, renames, imports, tuple(assignments), extensions)


def parse_modules(text: str, extensions=frozenset()) -> tuple[Edm | Elm, ...]:
    """The modules of a text, one after the other. `extensions` names what of BCIR's own (`ecn_bcir`) may stand in
    it; without it a text is X.692 or refused."""
    from .ecn_bcir import EXTENSIONS

    unknown = set(extensions) - set(EXTENSIONS)
    if unknown:
        raise EcnError(
            f"no BCIR extension is called {sorted(unknown)}; there is {sorted(EXTENSIONS)}"
        )
    tree, end = items(text)
    used = _extensions(tree, extensions)
    c = Cursor(tree, end=end)
    out = [_module(c, used)]
    while not c.done():
        out.append(_module(c, used))
    return tuple(out)


def parse(text: str, extensions=frozenset()) -> Edm | Elm:
    """The one module of a text."""
    modules = parse_modules(text, extensions)
    if len(modules) != 1:
        raise EcnSyntaxError(f"the text holds {len(modules)} modules, where one is asked for")
    return modules[0]


# --- the canonical text ------------------------------------------------------------------------------------------


def _tight(left: Atom | Group, right: Atom | Group) -> bool:
    """Whether no space stands between two items."""
    if isinstance(right, Group):
        return right.open == "(" and isinstance(left, Atom) and left.kind == "name"
    if right.kind == "foreign" or (
        right.kind == "punct" and right.text in (",", ".", ":", ";", "..")
    ):
        return True
    return isinstance(left, Atom) and (left.kind == "foreign" or left.text in (".", ":", "-", ".."))


def _atom(atom: Atom) -> str:
    if atom.kind == "cstring":
        return '"' + atom.text.replace('"', '""') + '"'
    if atom.kind == "foreign":
        return atom.text
    if atom.kind in ("bstring", "hstring"):
        return f"'{atom.text}'{atom.kind[0].upper()}"
    return atom.text


def write_items(of: Items) -> str:
    out = ""
    for i, item in enumerate(of):
        if i and not _tight(of[i - 1], item):
            out += " "
        if isinstance(item, Group):
            inner = write_items(item.items)
            tight = item.open in ("(", "[")
            out += (
                item.open
                + (inner if tight else f" {inner} " if inner else " ")
                + _CLOSING[item.open]
            )
        else:
            out += _atom(item)
    return out


def write_ref(ref: Ref) -> str:
    out = f"{ref.module}.{ref.name}" if ref.module else ref.name
    if ref.actuals is not None:
        out += " {< " + ", ".join(write_items(a) for a in ref.actuals) + " >}"
    return out


def _write_range(r: Range) -> str:
    if r.low is not None and r.low == r.high:
        return str(r.low)
    return f"{'MIN' if r.low is None else r.low}..{'MAX' if r.high is None else r.high}"


def write_structure(s: Structure) -> str:
    if isinstance(s, Tagged):
        number = "" if s.number is None else f"({s.number})"
        return f"[{write_ref(s.ref)}{number}] {write_structure(s.element)}"
    if isinstance(s, Field):
        out = write_ref(s.ref)
        if s.bounds is not None:
            out += f" ({_write_range(s.bounds)})"
        if s.size is not None:
            out += f" (SIZE ({_write_range(s.size)}))"
        return out
    parts = []
    for p in s.parts:
        text = write_structure(p.element)
        text = text if p.name is None else f"{p.name} {text}"
        parts.append(
            text if p.optional is None else f"{text} OPTIONAL-ENCODING {write_ref(p.optional)}"
        )
    body = "{ " + ", ".join(parts) + " }" if parts else "{ }"
    size = "" if s.size is None else f" (SIZE ({_write_range(s.size)}))"
    return f"{write_ref(s.ref)} {body}{size}"


def write_set(s: Ref | SetOf) -> str:
    if isinstance(s, Ref):
        return write_ref(s)
    return "{ " + " | ".join(write_ref(m) for m in s.members) + " }"


def write_combined(c: Combined) -> str:
    out = write_set(c.primary)
    return out if c.secondary is None else f"{out} COMPLETED BY {write_set(c.secondary)}"


def _write_oid(oid: tuple[int, ...] | None) -> str:
    return "" if oid is None else " { " + " ".join(map(str, oid)) + " }"


def _write_mapping(o: ByMapping) -> str:
    if o.kind == "fields":
        text = "FIELDS"
    elif o.kind == "ordered":
        text = "ORDERED VALUES"
    elif o.kind == "values":
        text = (
            "VALUES { "
            + ", ".join(f"{write_items(a)} TO {write_items(b)}" for a, b in o.data)
            + " }"
        )
    elif o.kind == "transforms":
        text = "TRANSFORMS { " + ", ".join(write_object(t) for t in o.data) + " }"
    elif o.kind == "distribution":
        parts = (
            f"{'REMAINDER' if r is None else _write_range(Range(*r))} TO {n}" for r, n in o.data
        )
        text = "DISTRIBUTION { " + ", ".join(parts) + " }"
    else:
        parts = (
            f"{_write_range(Range(*n))} TO '{b[0]}'B" + ("" if n[0] == n[1] else f"..'{b[1]}'B")
            for n, b in o.data
        )
        text = "TO BITS { " + ", ".join(parts) + " }"
    return f"{{ USE {write_ref(o.target)} MAPPING {text} WITH {write_object(o.encoding)} }}"


def _write_encoding(e: Object | str) -> str:
    return e if isinstance(e, str) else write_object(e)


def _write_component(p: ComponentEncoding) -> str:
    out = [] if p.name is None else [p.name]
    if p.tag is not None:
        out.append(f"[{_write_encoding(p.tag)}]")
    out.append(_write_encoding(p.encoding))
    if p.optional is not None:
        out.append(f"OPTIONAL-ENCODING {_write_encoding(p.optional)}")
    return " ".join(out)


def write_object(o: Object) -> str:
    if isinstance(o, Ref):
        return write_ref(o)
    if isinstance(o, Syntax):
        return "{ " + write_items(o.items) + " }" if o.items else "{ }"
    if isinstance(o, EncodeWith):
        return f"{{ ENCODE WITH {write_combined(o.encodings)} }}"
    if isinstance(o, ByMapping):
        return _write_mapping(o)
    if isinstance(o, EncodeStructure):
        out = ", ".join(_write_component(p) for p in o.parts)
        if o.structured is not None:
            tag, encoding = o.structured
            tagged = "" if tag is None else f"[{_write_encoding(tag)}] "
            out = f"{out} STRUCTURED WITH {tagged}{_write_encoding(encoding)}".lstrip()
        rest = "" if o.encodings is None else f" WITH {write_combined(o.encodings)}"
        return f"{{ ENCODE STRUCTURE {{ {out} }}{rest} }}"
    if isinstance(o, EncodeDecode):
        return f"{{ ENCODE-DECODE {write_object(o.encode)} DECODE AS IF {write_object(o.decode)} }}"
    if isinstance(o, Options):
        objects = ", ".join(write_object(x) for x in o.objects)
        return f"{{ OPTIONS {{ {objects} }} WITH {write_object(o.alternatives)} }}"
    return f"NON-ECN-BEGIN{_write_oid(o.oid)}{o.text}NON-ECN-END"


def _write_parameter(p: Parameter) -> str:
    g = p.governor
    if g is None:
        return p.name
    if isinstance(g, tuple):
        return f"{write_ref(g[0])}.{g[1]}:{p.name}"
    return f"{ENCODINGS if g == 'ENCODINGS' else g}:{p.name}"


def write_assignment(a: Assignment) -> str:
    name = a.name
    if a.parameters is not None:
        name += " {< " + ", ".join(_write_parameter(p) for p in a.parameters) + " >}"
    if a.kind == "class":
        return f"{name} ::= {write_structure(a.body)}"
    if a.kind == "object":
        return f"{name} {write_ref(a.governor)} ::= {write_object(a.body)}"
    return f"{name} {ENCODINGS} ::= {write_combined(a.body)}"


def _write_symbol(s: Symbol) -> str:
    return (f"{s.module}." if s.module else "") + s.name + (" {< >}" if s.parameterized else "")


def _write_source(m: ModuleRef) -> str:
    return m.name + _write_oid(m.oid)


def _write_region(r: Region) -> str:
    return ".".join((write_ref(r.ref), *r.path))


def _write_change(n: NameChange) -> str:
    where = "ALL" if n.included is None else ", ".join(map(_write_region, n.included))
    but = " EXCEPT " + ", ".join(map(_write_region, n.excluded)) if n.excluded else ""
    return f"{write_ref(n.original)} AS {n.new} IN {where}{but}"


def write(module: Edm | Elm) -> str:
    """The canonical text of a module: one text for each tree, which `parse` reads as that tree."""
    head = "ENCODING-DEFINITIONS" if isinstance(module, Edm) else "LINK-DEFINITIONS"
    out = (
        [f"-- BCIR's extensions, not X.692: {', '.join(module.extensions)}"]
        if module.extensions
        else []
    )
    out += [f"{module.name}{_write_oid(module.oid)} {head} ::=", "BEGIN"]
    if isinstance(module, Edm):
        if module.exports is not None:
            exported = (
                module.exports
                if module.exports == "ALL"
                else ", ".join(map(_write_symbol, module.exports))
            )
            out.append(f"EXPORTS {exported};")
        if module.renames:
            out.append("RENAMES")
            for g in module.renames:
                out += [f"  {_write_change(n)}" for n in g.changes] or ["  GENERATES"]
                out.append(f"    FROM {_write_source(g.source)}")
            out.append(";")
    if module.imports:
        out.append("IMPORTS")
        for i in module.imports:
            chosen = f" WITH {i.selection}" if i.selection else ""
            out.append(
                f"  {', '.join(map(_write_symbol, i.symbols))} FROM {_write_source(i.source)}{chosen}"
            )
        out.append(";")
    if isinstance(module, Edm):
        out += [write_assignment(a) for a in module.assignments]
    else:
        for a in module.applications:
            out.append(
                f"ENCODE {', '.join(map(write_ref, a.classes))} WITH {write_combined(a.encodings)}"
            )
    out.append("END")
    return "\n".join(out) + "\n"


def digest(module: Edm | Elm) -> str:
    """The SHA-256 of a module's canonical text."""
    return hashlib.sha256(write(module).encode("utf-8")).hexdigest()

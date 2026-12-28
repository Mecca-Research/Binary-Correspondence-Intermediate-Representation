"""Encoding classes and encoding structures: what the names of Rec. ITU-T X.692 (02/2021) stand for.

A `Cls` is an encoding class: a built-in one, one that an encoding definition module assigns, or a structure that
an ASN.1 type generates. There is one object for each definition and list of actual parameters, so two names are of
the same class (17.1.7) where they lead to the same object, however long the chain of names behind it is.

A `Node` is a place in a structure: the class that stands there and what the place itself says, its bounds, its
size, its components, a tag's number, the ASN.1 type whose values it has. `Node.beneath` replaces the class by what it
stands for and keeps what the place says, which is the de-referencing of 13.2.10.7. Each node makes the
one beneath it once, and a class its structure once, whose components are the same nodes wherever the class
stands, so that the structure of a recursive type is a finite graph."""

from __future__ import annotations

from .ecn_classes import ASSOCIATED, BUILTIN, DERIVED, OWN, category
from .ecn_notation import EcnError, Range
from .schema import Way


class Opaque(EcnError):
    """What is asked depends on a dummy parameter whose actual one is not known."""


class Cls:
    """An encoding class. `home` says whose it is: "" of a built-in one, the module that assigns it, and for one that
    a type generates its ASN.1 module, with the encoding definition module before it where a renames clause made it.
    `source` is the ASN.1 module and the name of the type that generates it. A dummy parameter, whose actual class is
    not known, is `dummy`."""

    __slots__ = ("name", "home", "actuals", "source", "dummy", "depth", "_give", "_node")

    def __init__(
        self,
        name: str,
        home: str = "",
        give=None,
        actuals: tuple[str, ...] = (),
        source: tuple[str, str] | None = None,
        dummy: bool = False,
        depth: int = 0,
    ):
        self.name, self.home, self.actuals = name, home, actuals
        self.source, self.dummy, self.depth = source, dummy, depth
        self._give, self._node = give, None

    def __str__(self) -> str:
        out = f"{self.home}.{self.name}" if self.home else self.name
        return f"{out} {{< {', '.join(self.actuals)} >}}" if self.actuals else out

    __repr__ = __str__

    @property
    def builtin(self) -> bool:
        return not self.home

    def node(self) -> Node | None:
        """The structure that the class stands for, or None for a primitive one."""
        if self.dummy:
            raise Opaque(f"the class {self.name} is a dummy parameter")
        if self._node is None and self._give is not None:
            self._node = self._give()
        return self._node

    def category(self) -> str:
        """The category of the class (16.1.14, 16.2.2): that of what a tag stands before for a class with tags, and
        `structure` for a constructor with its components."""
        cls, way = self, Way()
        while way.on(cls):
            if cls.builtin and not cls.dummy:
                return category(cls.name)
            node = cls.node()
            while node.element is not None:
                node = node.element
            if node.parts is not None:
                return "structure"
            cls = node.cls
        raise EcnError(f"the class {self} is defined by names alone, without an end (X.692 16.1)")


class Part:
    """A component of a constructor. `optional` is the place of the class that says whether it is there, `component`
    the ASN.1 component that it is, with its DEFAULT."""

    __slots__ = ("name", "node", "optional", "component")

    def __init__(self, name: str | None, node: Node, optional: Node | None = None, component=None):
        self.name, self.node, self.optional, self.component = name, node, optional, component


class Node:
    """A place in a structure. `parts`, `element`, `contents` and `types` may be given as functions, asked once."""

    __slots__ = (
        "cls",
        "bounds",
        "size",
        "alphabet",
        "number",
        "kind",
        "encoded_by",
        "among",
        "source",
        "written",
        "_lazy",
        "_next",
        "_having",
    )

    def __init__(
        self,
        cls: Cls,
        *,
        bounds: Range | None = None,
        size: Range | None = None,
        alphabet: str | None = None,
        number: int | None = None,
        kind=None,
        encoded_by: tuple[int, ...] | None = None,
        element=None,
        parts=None,
        contents=None,
        types=None,
    ):
        #: The class; the bounds of an integer; the size of a string or a repetition; the characters of a string
        #: type that a constraint leaves; the number of a tag.
        self.cls, self.bounds, self.size, self.alphabet = cls, bounds, size, alphabet
        self.number = number
        #: The ASN.1 type whose values the place has, and the rules that ENCODED BY names for its contents.
        self.kind, self.encoded_by = kind, encoded_by
        #: What maps other values to those of the place, where it says all that these are (19.2, 19.7).
        self.among = None
        #: Where fields are mapped (19.3): the type of the field whose values the place has, with its tags, and the place
        #: of the text, of which this is a copy.
        self.source = None
        self.written: Node = self
        self._lazy = [element, parts, contents, types]
        self._next: Node | None = None
        self._having: dict[int, Node] = {}

    def _asked(self, at: int):
        held = self._lazy[at]
        if callable(held):
            held = self._lazy[at] = held()
        return held

    def _shared(self, at: int):
        """The same for another node, which gets what this one has and makes none of its own."""
        held = self._lazy[at]
        return (lambda: self._asked(at)) if callable(held) else held

    @property
    def element(self) -> Node | None:
        """What a tag stands before."""
        return self._asked(0)

    @property
    def parts(self) -> tuple[Part, ...] | None:
        """The components of a constructor; None for a constructor's class alone, and for any other class."""
        return self._asked(1)

    @property
    def contents(self) -> Node | None:
        """The structure of the type that a string contains (11.3.4.3 d)."""
        return self._asked(2)

    @property
    def types(self) -> tuple[tuple[object, tuple, Node], ...]:
        """The types that a table tells for an open type, each with how its object writes it and with its place."""
        return self._asked(3) or ()

    @property
    def built(self) -> bool:
        """Whether more than a class stands here: a tag before a class, or a constructor's components."""
        return self.element is not None or self.parts is not None

    def at(self, cls: Cls) -> Node:
        """This place with another class in it."""
        out = Node(
            cls,
            bounds=self.bounds,
            size=self.size,
            alphabet=self.alphabet,
            number=self.number,
            kind=self.kind,
            encoded_by=self.encoded_by,
            element=self._shared(0),
            parts=self._shared(1),
            contents=self._shared(2),
            types=self._shared(3),
        )
        out.among, out.source, out.written = self.among, self.source, self.written
        return out

    def typed(self, kind) -> Node:
        """This place with the values of another type, `kind`."""
        out = self.at(self.cls)
        out.kind = kind
        return out

    def having(self, source) -> Node:
        """This place with the values of a field of the type `source`: one copy for each, however often it is asked."""
        held = self._having.get(id(source))
        if held is None:
            held = self._having[id(source)] = self.at(self.cls)
            held.source = source
        return held

    def leads(self, cls: Cls) -> Node | None:
        """This place where de-referencing (13.2.10.7) has brought it to the class `cls`, None where it never does."""
        node, way = self, Way()
        while node is not None and way.on(node.cls):
            if node.cls is cls:
                return node
            node = node.beneath()
        return None

    def beneath(self) -> Node | None:
        """The place with what its class stands for (13.2.10.7), None where the class is primitive."""
        if self._next is None:
            stands = self.cls.node()
            if stands is not None:
                self._next = _placed(stands, self)
        return self._next


def _placed(body: Node, use: Node) -> Node:
    """`body`, the structure of a class, where `use` has that class."""
    if body.element is not None:
        out = Node(body.cls, number=body.number, element=_placed(body.element, use), kind=use.kind)
        out.source = use.source
        return out
    if not body.built:
        out = Node(
            body.cls,
            bounds=use.bounds or body.bounds,
            size=use.size or body.size,
            alphabet=use.alphabet or body.alphabet,
            number=use.number if body.number is None else body.number,
            kind=use.kind or body.kind,
            encoded_by=use.encoded_by or body.encoded_by,
            element=use._shared(0),
            parts=use._shared(1),
            contents=use._shared(2) or body._shared(2),
            types=use._shared(3) or body._shared(3),
        )
        out.among, out.source = use.among, use.source
        return out
    if use.kind is None and use.source is None:
        return body  # a name in a text has no size of its own (16.2.6)
    out = Node(
        body.cls, size=use.size or body.size, kind=use.kind or body.kind, parts=body._shared(1)
    )
    out.source = use.source
    return out


def _built_in() -> dict[str, Cls]:
    made: dict[str, Cls] = {}

    def give(name: str):
        if name in DERIVED:
            return lambda: Node(made[DERIVED[name]])
        if name in ASSOCIATED:
            return lambda: _associated(name)
        return None

    for name in sorted((*BUILTIN, *OWN)):
        made[name] = Cls(name, give=give(name))
    return made


def _associated(name: str) -> Node:
    from .ecn_generated import associated

    return associated(name)


#: The built-in classes, by name (8.5), and BCIR's own.
BUILT: dict[str, Cls] = _built_in()


# --- the text of a structure ----------------------------------------------------------------------------------------


def _limits(node: Node) -> str:
    out = ""
    if node.bounds is not None:
        out += f" ({_ends(node.bounds)})"
    if node.size is not None:
        out += f" (SIZE ({_ends(node.size)}))"
    return out


def _ends(r: Range) -> str:
    if r.low is not None and r.low == r.high:
        return str(r.low)
    return f"{'MIN' if r.low is None else r.low}..{'MAX' if r.high is None else r.high}"


def shown(node: Node, depth: int = 30) -> str:
    """The text of a structure as a person reads it, each class with its module before it. It is for messages and
    tests: names are not resolved by it, and no reader takes it back."""
    if depth == 0:
        return "..."
    if node.element is not None:
        number = "" if node.number is None else f"({node.number})"
        return f"[{node.cls}{number}] {shown(node.element, depth - 1)}"
    out = str(node.cls)
    if node.parts is not None:
        parts = []
        for part in node.parts:
            text = shown(part.node, depth - 1)
            text = text if part.name is None else f"{part.name} {text}"
            if part.optional is not None:
                text += f" OPTIONAL-ENCODING {part.optional.cls}"
            parts.append(text)
        out += " { " + ", ".join(parts) + " }" if parts else " { }"
    out += _limits(node)
    if node.contents is not None:
        out += f" CONTAINING {shown(node.contents, depth - 1)}"
    return out


__all__ = ["BUILT", "Cls", "Node", "Opaque", "Part", "shown"]

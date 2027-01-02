"""What the names of ECN modules stand for: Rec. ITU-T X.692 (02/2021) clauses 10, 12 to 18 and Annex C.

`link` takes encoding definition modules, the encoding link module where there is one, and the ASN.1 modules whose
structures they use, and gives a `Specification`: which set of encoding objects each ASN.1 type is encoded with (12.2),
and any structure or set of a module by its name. Every assignment is checked, used or not, and one that names what is
not there, or something of another kind, is an error of the specification; what depends on a dummy parameter is checked
where the actual one is known.

An `Obj` is an encoding object: the text that defines it, where that text stands, and the place in a structure that it
is for, its governor. `Obj.body` has the names in it resolved. An `Encodings` is a set of objects, one for each class at
most (18.1.7); the seven that are built in hold a `Standard` for each class.

Readings, where the text leaves a choice:

* A name in a text is a dummy parameter first (C.2, 8.4), also where a component of that name could be meant (17.5.15).
* A REFERENCE in a text of defined syntax that stands within an ENCODE STRUCTURE may name a component of that structure
  (17.5.15, against 17.2.5's wording; D.2.8.3 does), the innermost structure that has one first.
* A list of objects as an actual parameter begins with a name, with `{` or with NON-ECN-BEGIN; anything else in braces
  is one object (C.4).
* An object is of the class that its assignment names, and of no other: 17.1.6 lets the governor de-reference to it."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from .ecn_classes import ASSOCIATED, BITFIELD, BUILTIN
from .ecn_generated import TABLE_2, Implicit, Renamed
from .ecn_notation import (
    BUILTIN_SETS,
    EXTENSION,
    USE_SET,
    Assignment,
    Atom,
    Build,
    ByMapping,
    Combined,
    Cursor,
    EcnError,
    Edm,
    Elm,
    EncodeDecode,
    EncodeStructure,
    EncodeWith,
    Field,
    Group,
    NonEcn,
    Options,
    Ref,
    SetOf,
    Syntax,
    Tagged,
    built_as,
    class_ref,
    encoding_object,
    object_list,
    object_set,
    parse_modules,
)
from .ecn_structure import BUILT, Cls, Node, Opaque, Part
from .schema import Way

#: How deep actual parameters may stand within one another, and how many items a value among them may have. A definition
#: that instantiates itself with ever more of them has no end (17.1.4, 18.1.3).
MAX_DEPTH = 64
MAX_ITEMS = 10_000
#: How many classes, objects and sets the names of a specification may stand for, with their actual parameters.
MAX_MADE = 1 << 16

#: The classes that every built-in set has the same object for (18.2.4).
SIMPLE = ("#INT", "#BOOL", "#NUL", "#CHARS", "#OCTETS", "#BITS", "#CONCATENATION")
#: The categories and classes that have a defined syntax (17.2.2); 23.10 has one of the open type, which Table 3 lacks.
DEFINED = frozenset(
    """null boolean integer bitstring octetstring characterstring pad alternatives repetition concatenation
    optionality tag opentype checksum""".split()
)


class LinkError(EcnError):
    """An error of a specification, with the assignment that has it."""


# --- what a dummy parameter can stand for ------------------------------------------------------------------------


class Frame:
    """An ENCODE STRUCTURE around a text, whose components a REFERENCE may name (17.5.15), with the constructor that it
    encodes. A structure that contains itself needs a second one, to tell its fields from those of the outer one: each
    `turn` is another."""

    __slots__ = ("node", "turn")

    def __init__(self, node: Node, turn: int = 0):
        self.node, self.turn = node, turn

    def find(self, names: tuple[str, ...]) -> tuple[int, ...] | None:
        """The component that the identifiers name, as the numbers of the parts to go through from the constructor; None
        where the first of them is no component that the text of the structure has, at any depth (17.5.16, 17.5.19).
        The one nearest to the outside is meant, and of these the first (17.5.17)."""
        level = list(_named((), self.node))
        while level:
            for path, part in level:
                if part.name == names[0]:
                    return self._on(path, part.node, names)
            level = [one for path, part in level for one in _named(path, _untagged(part.node))]
        return None

    @staticmethod
    def _on(path: tuple[int, ...], node: Node, names: tuple[str, ...]) -> tuple[int, ...]:
        """17.5.18: each further identifier names a component of what the ones before it name."""
        for i, name in enumerate(names[1:], 1):
            found = [one for one in _beneath(path, node) if one[1].name == name]
            if not found:
                raise EcnError(f"{'.'.join(names[: i + 1])} is no component (X.692 17.5.18)")
            path, node = found[0][0], found[0][1].node
        return path


def _untagged(node: Node) -> Node:
    while node.element is not None:
        node = node.element
    return node


def _named(path: tuple[int, ...], node: Node):
    """The components with a name that the text of `node` has right beneath it, each with the way to it."""
    for i, part in enumerate(node.parts or ()):
        if part.name is None:
            yield from _named((*path, i), _untagged(part.node))
        else:
            yield (*path, i), part


def _beneath(path: tuple[int, ...], node: Node, deep: int = 0):
    """The components with a name of the structure that `node` leads to, whether its own text has them or not."""
    for i, part in enumerate(constructed(node)[1].parts):
        if part.name is not None:
            yield (*path, i), part
        elif deep < MAX_DEPTH:
            try:
                yield from _beneath((*path, i), part.node, deep + 1)
            except EcnError:
                return  # what is repeated has no components


def constructed(node: Node) -> tuple[Node | None, Node]:
    """The tag, if there is one, and the constructor with its components that `node` leads to (17.5.2)."""
    tag, at, way = None, node, Way()
    while at is not None and way.on(at.cls):
        if at.element is not None:
            if tag is not None:
                break
            tag, at = at, at.element
        elif at.parts is not None:
            return tag, at
        else:
            at = at.beneath()
    raise EcnError(
        f"{node.cls} is no structure of alternatives, of components or of repeated elements (X.692 17.5.2)"
    )


@dataclass(frozen=True)
class Reference:
    """What a REFERENCE stands for: a component of the structure of a `frame`, by the numbers of the parts to go
    through; that structure itself where `path` is empty; the whole encoding, OUTER, where there is no frame. `dummy` is
    the name of a parameter whose actual one is not known."""

    frame: Frame | None = None
    path: tuple[int, ...] = ()
    dummy: str = ""
    depth = 0

    @property
    def uses(self) -> frozenset[Frame]:
        return frozenset() if self.frame is None else frozenset((self.frame,))


OUTER = Reference()


@dataclass(frozen=True)
class Value:
    """The items that stand for a value, a value set or a list of values, `size` of them with those in brackets; None
    where only the dummy is known."""

    items: tuple | None
    size: int = 0
    depth: int = 0
    uses = frozenset()


def _all_of(actuals) -> list:
    out = []
    for one in actuals:
        out.extend(one if isinstance(one, tuple) else (one,))
    return out


def _uses(actuals) -> frozenset[Frame]:
    return frozenset().union(*(getattr(a, "uses", ()) for a in _all_of(actuals)))


def _depth(actuals) -> int:
    """How deep the definition stands that these actual parameters instantiate."""
    depth = 1 + max((a.depth for a in _all_of(actuals)), default=-1)
    if depth > MAX_DEPTH:
        raise EcnError(
            f"actual parameters stand within one another {MAX_DEPTH} deep: a definition without an end "
            f"(X.692 17.1.4, 18.1.3)"
        )
    return depth


def _key(actual) -> object:
    """What makes one actual parameter the same as another."""
    if isinstance(actual, tuple):
        return tuple(map(_key, actual))
    return actual if isinstance(actual, (Reference, Value)) else id(actual)


class Scope:
    """Where a text stands: its module, what the dummy parameters around it stand for, and the ENCODE STRUCTUREs
    around it, the innermost first."""

    __slots__ = ("module", "env", "frames", "key", "uses", "where")

    def __init__(self, module: Module, env: Mapping, frames: tuple[Frame, ...], where: str):
        self.module, self.env, self.frames, self.where = module, env, frames, where
        names = tuple((name, _key(env[name])) for name in sorted(env))
        self.key = id(module), names, tuple(map(id, frames))
        self.uses = _uses(env.values()) | frozenset(frames)

    def within(self, frame: Frame) -> Scope:
        return Scope(self.module, self.env, (frame, *self.frames), self.where)


# --- objects and sets ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Applied:
    """17.3: the governor is encoded with a set."""

    encodings: Encodings


@dataclass(frozen=True)
class Mapped:
    """17.4: the governor's values are mapped to those of `target`, which an object or a set encodes."""

    target: Node
    kind: str
    data: tuple
    encoding: Obj | Encodings


@dataclass(frozen=True)
class Structured:
    """17.5: the components of `frame` in their order, each with the object for its tag, for itself and for its
    optionality; `tag` and `constructor` for the constructor and the tag before it; `encodings` for the rest. An object
    is None where the text has none, and `USE_SET` where it says USE-SET."""

    frame: Frame
    parts: tuple[tuple[Obj | str | None, Obj | str | None, Obj | str | None], ...]
    tag: Obj | str | None
    constructor: Obj | str | None
    encodings: Encodings | None


@dataclass(frozen=True)
class Differential:
    """17.6: what encoders do, and what decoders take them to have done."""

    encode: Obj
    decode: Obj


@dataclass(frozen=True)
class Chosen:
    """17.7: the encoder's options, which the object `alternatives` tells apart."""

    objects: tuple[Obj, ...]
    alternatives: Obj


@dataclass(frozen=True)
class Written:
    """17.2: the items of a defined syntax, with those of dummy values put in, and the category that reads them."""

    category: str
    items: tuple


class Standard:
    """The object that a built-in set has for a class (18.2). `rule` is the set's name, "" for the seven classes that all
    of them have the same object for (18.2.5)."""

    __slots__ = ("rule", "cls")
    depth, uses = 0, frozenset()

    def __init__(self, rule: str, cls: Cls):
        self.rule, self.cls = rule, cls

    def __str__(self) -> str:
        return f"{self.rule or 'built-in'} {self.cls}"

    __repr__ = __str__


class Obj:
    """An encoding object: the text `tree` where `scope` is, for the place `governor`. A dummy parameter whose actual
    object is not known has no text."""

    __slots__ = ("governor", "tree", "scope", "name", "depth", "uses", "defined", "_body")

    def __init__(self, governor: Node, tree, scope: Scope, name: str = "", depth: int = 0):
        self.governor, self.tree, self.scope = governor, tree, scope
        self.name, self.depth = name, depth
        self.uses = scope.uses
        self._body = None
        #: What the defined syntax of the text says, once `ecn_defined` has read it.
        self.defined = None

    @property
    def cls(self) -> Cls:
        return self.governor.cls

    def __str__(self) -> str:
        return self.name or f"an object of {self.cls} in {self.scope.where}"

    __repr__ = __str__

    def body(self):
        """What the text says, with its names resolved."""
        if self._body is None:
            if self.tree is None:
                raise Opaque(f"{self} is a dummy parameter")
            self._body = self.scope.module.body(self)
        return self._body

    def base(self) -> Obj:
        """The object that this one is by name, or itself."""
        out, way = self, Way()
        while way.on(out):
            body = out.body()
            if not isinstance(body, Obj):
                return out
            out = body
        raise EcnError(f"{self} is defined by names alone, without an end (X.692 17.1.4)")


class Encodings:
    """A set of encoding objects, by their classes. A dummy parameter whose actual set is not known has none to show."""

    __slots__ = ("_objects", "depth", "uses", "name")

    def __init__(self, objects: dict[Cls, Obj | Standard] | None, name: str = ""):
        self._objects, self.name = objects, name
        inside = [] if objects is None else objects.values()
        self.depth, self.uses = max((o.depth for o in inside), default=0), _uses(inside)

    @property
    def objects(self) -> dict[Cls, Obj | Standard]:
        if self._objects is None:
            raise Opaque(f"the set {self.name} is a dummy parameter")
        return self._objects

    def find(self, node: Node) -> tuple[Node, Obj | Standard]:
        """13.2.10.1 and .7: the place where de-referencing `node` first meets a class that the set has an object
        for, and that object."""
        at, way = node, Way()
        while at is not None and way.on(at.cls):
            found = self.objects.get(at.cls)
            if found is not None:
                return at, found
            at = at.beneath()
        raise EcnError(f"the set has no encoding object for {node.cls} (X.692 13.2.10.8)")


def _asked(home: Module, one: Assignment, env: dict[str, object]):
    """The steps to a single set."""
    return (yield home, one, env)


def _put_together(steps) -> Encodings:
    """The set that `steps` end with. Each step asks for another one by its module, its assignment and what its dummy
    parameters stand for, and gets it once it is there: sets may name one another in a chain of any length."""
    going, made = [(steps, None)], None
    try:
        while True:
            steps, whose = going[-1]
            try:
                home, one, env = steps.send(made)
            except StopIteration as done:
                if whose is None:
                    return done.value
                going.pop()
                home, one, scope = whose
                del home._made[one.name, scope.key]
                made = home._keep(one, scope, done.value)
                continue
            scope = home._scope(one, env)
            made = home._made.get((one.name, scope.key))
            if made is one:
                raise EcnError(f"the set {scope.where} contains itself (X.692 18.1.3)")
            if made is None:
                home._made[one.name, scope.key] = one
                going.append((home._set(one.body, scope), (home, one, scope)))
    finally:
        for _, whose in going:
            if whose is not None:
                home, one, scope = whose
                del home._made[one.name, scope.key]


# --- a module ------------------------------------------------------------------------------------------------------


def _is_list(c: Cursor) -> bool:
    """Whether the braces here hold a list of objects, or one object (C.4)."""
    group = c.peek()
    if not isinstance(group, Group) or group.open != "{" or not group.items:
        return False
    inner = Cursor.within(group)
    return (
        inner.sees("name")
        or inner.sees("{")
        or inner.sees("word", "NON-ECN-BEGIN")
        or (inner.sees("word") and inner.sees("punct", ".", 1) and inner.sees("name", None, 2))
    )


class Module:
    """An encoding definition module, or the link module, with the names that it has."""

    def __init__(self, spec: Specification, tree: Edm | Elm):
        self.spec, self.tree, self.name = spec, tree, tree.name
        self.assigned: dict[str, Assignment] = {}
        for one in tree.assignments if isinstance(tree, Edm) else ():
            if one.name in self.assigned:
                raise LinkError(f"{self.name}: {one.name} is defined twice (X.692 14.12)")
            self.assigned[one.name] = one
        #: What the module of each imports list is, and the lists that each name is in.
        self.modules: dict[str, object] = {}
        self.sources: dict[str, list[str]] = {}
        self.renamed: Renamed | None = None
        self.top = Scope(self, {}, (), self.name)
        #: What was made for each assignment and list of actual parameters, and for each text in a scope. The scopes
        #: are kept: their keys tell actual parameters apart by where they are in memory.
        self._made: dict[tuple, object] = {}
        self._scopes: list[Scope] = []

    # The lists of names.

    def take(self) -> None:
        """The imports clause (14.10, A.1): which module each list names, and what it takes from it."""
        seen = [self.tree.oid]
        for item in self.tree.imports:
            called = item.source.name
            if called == self.name or called in self.modules:
                raise EcnError(f"two modules here are called {called} (X.692 A.1, 13.16 b)")
            if item.source.oid is not None and item.source.oid in seen:
                raise EcnError(
                    f"two modules here have the identifier of {called} (X.692 A.1, 13.16 b)"
                )
            seen.append(item.source.oid)
            self.modules[called] = self.spec.denoted(item.source, item.selection, self.name)
            for symbol in item.symbols:
                if symbol.module is not None:
                    raise EcnError(
                        f"{symbol.module}.{symbol.name} is imported by its name alone (X.692 15.1.10)"
                    )
                held = self.sources.setdefault(symbol.name, [])
                if called in held:
                    raise EcnError(f"{symbol.name} is imported from {called} twice")
                held.append(called)

    def rename(self) -> None:
        """The renames clause (15), whose new classes the module assigns."""
        clause = getattr(self.tree, "renames", ())
        if clause:
            self.renamed = Renamed(self.name, clause, self.spec.implicit, self._new_class)

    def _new_class(self, name: str) -> Cls:
        one = self.assigned.get(name)
        if one is None or not isinstance(one.body, Field) or one.parameters is not None:
            raise EcnError(
                f"no assignment here says `{name} ::=` the class it is a new name of (X.692 15.2.5)"
            )
        return self.made(one, {})

    def check_lists(self) -> None:
        """That what the imports and the exports clause name is there to be taken and given (10.4, 14.7, 14.12)."""
        for name, lists in self.sources.items():
            if name in self.assigned:
                raise EcnError(f"{name} is imported and defined (X.692 14.12)")
            for called in lists:
                self._parameterized(self.imported(name, called), name, called)
        exports = getattr(self.tree, "exports", None)
        for symbol in exports if isinstance(exports, tuple) else ():
            made = self._generated(symbol.name)
            lists = self.sources.get(symbol.name, ())
            if made:
                raise EcnError(
                    f"{symbol.name} is exported by the renames clause, not by this one (X.692 10.4.4)"
                )
            if symbol.name not in self.assigned and len(lists) != 1:
                raise EcnError(
                    f"{symbol.name} is exported and neither defined here nor imported once (X.692 A.1, 13.13)"
                )
            if symbol.module is not None and symbol.module not in lists:
                raise EcnError(f"{symbol.module}.{symbol.name} is no name here (X.692 A.1, 13.13)")
            if lists and not isinstance(self.modules[lists[0]], Module):
                raise EcnError(
                    f"{symbol.name} is the structure of an ASN.1 type, which no other module exports (X.692 14.7)"
                )
        for name in self.assigned:
            if self._generated(name):
                raise EcnError(
                    f"{name} is generated by the renames clause and defined (X.692 14.12)"
                )

    def _parameterized(self, found, name: str, called: str) -> None:
        braces = any(
            s.name == name and s.parameterized
            for item in self.tree.imports
            if item.source.name == called
            for s in item.symbols
        )
        if braces and (isinstance(found, Cls) or found[1].parameters is None):
            raise EcnError(
                f"{name} {{< >}} is imported from {called}, where it has no parameters (X.692 C.3)"
            )

    # Names.

    def _generated(self, name: str) -> list[tuple[str, Cls]]:
        if self.renamed is None or not name.startswith("#"):
            return []
        return self.renamed.called(name)

    def imported(self, name: str, called: str) -> Cls | tuple[Module, Assignment]:
        source = self.modules[called]
        if isinstance(source, Module):
            return source.offered(name, (self.name,))
        found = self.spec.structure_of(source, name)
        if found is None:
            raise EcnError(f"{called} has no type that generates {name} (X.692 14.11)")
        if self.renamed is not None and self.renamed.replaces(source):
            raise EcnError(
                f"{name} of {called} is not there to import: the renames clause has made another (X.692 15.1.7)"
            )
        return found

    def offered(self, name: str, asking: tuple[str, ...]) -> Cls | tuple[Module, Assignment]:
        """What a module gets that imports `name` from this one (10.4)."""
        if isinstance(self.tree, Elm):
            raise EcnError(
                f"{self.name} is a link module, which nothing is imported from (X.692 14.10)"
            )
        if self.name in asking:
            raise EcnError(f"{name} is imported in a circle: {' from '.join((*asking, self.name))}")
        made = self._generated(name)
        if len(made) > 1:
            raise EcnError(
                f"{self.name} generates {name} from {' and from '.join(m for m, _ in made)}, so it offers neither "
                f"(X.692 15.1.5)"
            )
        if made:
            return made[0][1]
        exports = self.tree.exports
        if isinstance(exports, tuple) and all(s.name != name for s in exports):
            raise EcnError(f"{self.name} does not export {name} (X.692 10.4.2, 10.4.6, 10.4.8)")
        if name in self.assigned:
            return self, self.assigned[name]
        lists = self.sources.get(name, ())
        if len(lists) != 1:
            raise EcnError(
                f"{self.name} neither defines {name} nor imports it once (X.692 A.1, 13.16 a)"
            )
        source = self.modules[lists[0]]
        if not isinstance(source, Module):
            raise EcnError(
                f"{name} is imported from {self.name}, but only {lists[0]} offers it (X.692 10.4.2)"
            )
        return source.offered(name, (*asking, self.name))

    def found(self, ref: Ref) -> Cls | tuple[Module, Assignment]:
        """What a name in the body of the module means (10.4 to 10.6)."""
        name, called = ref.name, ref.module
        lists, made = self.sources.get(name, ()), self._generated(name)
        several = len(lists) + len(made) > 1 or name in BUILTIN
        if called is None:
            if name in BUILTIN or name.startswith(EXTENSION):
                return BUILT[name]
            if name in self.assigned:
                return self, self.assigned[name]
            if several:
                raise EcnError(
                    f"more than one {name} is here: its module is to be named (X.692 10.6.3)"
                )
            if lists:
                return self.imported(name, lists[0])
            if made:
                return made[0][1]
            raise EcnError(f"{name} is neither defined nor imported here (X.692 14.12)")
        if called in lists and several:
            return self.imported(name, called)
        out = [cls for source, cls in made if called in (source, self.name)]
        if len(out) > 1:
            raise EcnError(
                f"{ref} is more than one structure: its ASN.1 module is to be named (X.692 15.1.9)"
            )
        if out and several:
            return out[0]
        if out or called in lists:
            raise EcnError(
                f"{ref} is written without its module, being the only {name} here (X.692 10.6.3)"
            )
        raise EcnError(f"{ref} is not imported from {called} (X.692 10.6.1, 10.6.3)")

    # What an assignment stands for, with its actual parameters.

    def made(self, one: Assignment, env: dict[str, object]) -> Cls | Obj | Encodings:
        """The class, the object or the set that an assignment of this module defines, one for each list of actual
        parameters."""
        if one.kind == "set":
            return _put_together(_asked(self, one, env))
        scope = self._scope(one, env)
        held = self._made.get((one.name, scope.key))
        if held is not None:
            return held
        depth = _depth(env.values())
        if one.kind == "class":
            shown = tuple(str(env[p.name]) for p in one.parameters or ())
            made = Cls(one.name, self.name, lambda: self.node(one.body, scope), shown, depth=depth)
        else:
            governor = self.spec.place(self.cls(one.governor, scope))
            made = Obj(governor, one.body, scope, scope.where, depth)
        return self._keep(one, scope, made)

    def _scope(self, one: Assignment, env: dict[str, object]) -> Scope:
        return Scope(self, env, (), f"{self.name}.{one.name}")

    def _keep(self, one: Assignment, scope: Scope, made):
        if self.spec.made == MAX_MADE:
            raise EcnError(
                f"the names stand for more than {MAX_MADE} classes, objects and sets with their actual parameters: a "
                f"bound of BCIR's own"
            )
        self.spec.made += 1
        self._made[one.name, scope.key] = made
        self._scopes.append(scope)
        self.spec.fresh.append((self, one, made, scope))
        return made

    def _of(self, ref: Ref, scope: Scope):
        """What `ref` names where `scope` is. Its first characters say whether that is a class, an object or a set."""
        held, asked = self._meant(ref, scope)
        return held if asked is None else asked[0].made(*asked[1:])

    def _meant(self, ref: Ref, scope: Scope) -> tuple:
        """What `ref` names where that is there already, or the assignment that it is to be made of, with its module and
        what its dummy parameters stand for."""
        if ref.module is None and ref.name in scope.env:
            if ref.actuals is not None:
                raise EcnError(f"{ref.name} is a dummy parameter and takes none itself (X.692 C.3)")
            return scope.env[ref.name], None
        found = self.found(ref)
        if isinstance(found, Cls):
            if ref.actuals is not None:
                raise EcnError(f"{ref.name} takes no parameters (X.692 C.3)")
            return found, None
        home, one = found
        return None, (home, one, self._actuals(ref, scope, home, one))

    def cls(self, ref: Ref, scope: Scope) -> Cls:
        return self._of(ref, scope)

    def _actuals(self, ref: Ref, scope: Scope, home: Module, one: Assignment) -> dict[str, object]:
        """C.4: what the actual parameters of `ref`, read where `scope` is, stand for."""
        parameters, given = one.parameters, ref.actuals
        if parameters is None and given is None:
            return {}
        if parameters is None or given is None or len(parameters) != len(given):
            wanted = 0 if parameters is None else len(parameters)
            raise EcnError(
                f"{ref.name} takes {wanted or 'no'} parameters, and {len(given or ())} are given (X.692 C.3)"
            )
        env: dict[str, object] = {}
        for parameter, items in zip(parameters, given):
            if parameter.governor is None:
                c = Cursor(items, ref.at)
                env[parameter.name] = self.cls(class_ref(c), scope)
                c.finish("a class")
        inside = Scope(home, env, (), scope.where)
        for parameter, items in zip(parameters, given):
            governor = parameter.governor
            c = Cursor(items, ref.at)
            if governor is None:
                continue
            if governor == "REFERENCE":
                env[parameter.name] = self.reference(c, scope)
            elif governor == "ENCODINGS":
                env[parameter.name] = self.encodings(object_set(c), scope)
            elif isinstance(governor, Ref):
                place = self.spec.place(home.cls(governor, inside))
                env[parameter.name] = self._object_actual(c, scope, place)
            else:
                env[parameter.name] = self.value(items, scope)
                continue
            c.finish("an actual parameter")
        return env

    def _object_actual(self, c: Cursor, scope: Scope, place: Node) -> Obj | tuple[Obj, ...]:
        if _is_list(c):
            return tuple(self.obj(one, scope, place) for one in object_list(c))
        if c.sees("name") and isinstance(held := scope.env.get(c.peek().text), tuple):
            c.next()
            return held
        return self.obj(encoding_object(c), scope, place)

    def value(self, items: tuple, scope: Scope) -> Value:
        """The items of a value, with those of the dummy values among them put in."""
        out, size, depth = [], 0, 0
        for item in items:
            if isinstance(item, Group):
                inner = self.value(item.items, scope)
                if inner.items is None:
                    return inner
                out.append(Group(item.open, inner.items, item.at))
                size, depth = size + 1 + inner.size, max(depth, inner.depth)
                continue
            held = scope.env.get(item.text) if isinstance(item, Atom) else None
            if not isinstance(held, Value):
                out.append(item)
                size += 1
            elif held.items is None or len(items) == 1:
                return held
            else:
                out.extend(held.items)
                size, depth = size + held.size, max(depth, held.depth + 1)
        if size > MAX_ITEMS:
            raise EcnError(f"a value of more than {MAX_ITEMS} items is made of dummy parameters")
        return Value(tuple(out), size, depth)

    def reference(self, c: Cursor, scope: Scope) -> Reference:
        """What a REFERENCE is given as: a component's name, STRUCTURE, OUTER or a dummy (17.5.15 to 17.5.20)."""
        if c.word("OUTER"):
            return OUTER
        if c.word("STRUCTURE"):
            if not scope.frames:
                raise EcnError("STRUCTURE stands where no structure is being encoded (X.692 C.4)")
            frame = scope.frames[0]
            if frame.node.cls.category() == "alternatives":
                raise EcnError("STRUCTURE names no structure of alternatives (X.692 17.5.20)")
            return Reference(frame)
        names = [c.need("name", what="a component, STRUCTURE or OUTER").text]
        while c.punct("."):
            names.append(c.need("name", what="a component").text)
        held = scope.env.get(names[0])
        if held is not None:
            if len(names) > 1 or not isinstance(held, Reference):
                raise EcnError(f"{'.'.join(names)} is no reference to a component (X.692 C.4)")
            return held
        for frame in scope.frames:
            path = frame.find(tuple(names))
            if path is not None:
                return Reference(frame, path)
        raise EcnError(
            f"no component around this text is called {names[0]} (X.692 17.2.5, 17.5.16)"
        )

    # Structures (16).

    def node(self, tree, scope: Scope) -> Node:
        if isinstance(tree, Tagged):
            cls = self.cls(tree.ref, scope)
            return Node(cls, number=tree.number, element=self.node(tree.element, scope))
        cls = self.cls(tree.ref, scope)
        if isinstance(tree, Field):
            return Node(cls, bounds=tree.bounds, size=tree.size)
        parts = tuple(
            Part(
                p.name,
                self.node(p.element, scope),
                p.optional and Node(self.cls(p.optional, scope)),
            )
            for p in tree.parts
        )
        return Node(cls, size=tree.size, parts=parts)

    def check_structure(self, tree, scope: Scope, top: bool) -> None:
        """That each class of a structure is of a category that may stand where it does (16.2 to 16.5)."""
        cls = self.cls(tree.ref, scope)
        try:
            category = cls.category()
        except Opaque:
            category = None
        if isinstance(tree, Tagged):
            if category not in (None, "tag"):
                raise EcnError(f"{cls} is not of the tag category (X.692 16.2.4)")
            self.check_structure(tree.element, scope, False)
            return
        if isinstance(tree, Field):
            builtin = top and cls.builtin
            if (
                not builtin
                and category is not None
                and category not in BITFIELD
                and cls.source is None
            ):
                raise EcnError(f"{cls} is no field of a structure (X.692 16.2.3)")
            return
        if category is not None:
            built_as(category, tree.ref, tree.parts, tree.size)
        for part in tree.parts:
            self.check_structure(part.element, scope, False)
            if part.optional is not None:
                optional = self.cls(part.optional, scope)
                if not optional.dummy and optional.category() != "optionality":
                    raise EcnError(f"{optional} is not of the optionality category (X.692 16.5.2)")

    # Objects (17) and sets (18).

    def obj(self, tree, scope: Scope, governor: Node) -> Obj:
        """The object that `tree` says for the place `governor` (17.1.5)."""
        if isinstance(tree, Ref):
            out = self._of(tree, scope)
            if not isinstance(out, Obj):
                raise EcnError(
                    f"{tree} is a list of objects or a class, where one object stands (X.692 C.4)"
                )
            self._governed(out, governor)
            return out
        key = id(tree), scope.key, id(governor)
        held = self._made.get(key)
        if held is None:
            held = self._made[key] = Obj(governor, tree, scope, depth=_depth(scope.env.values()))
        return held

    @staticmethod
    def _governed(out: Obj, governor: Node) -> None:
        """17.1.6: an object is of the class of its governor, or of one that this de-references to."""
        try:
            if out.cls.dummy or governor.leads(out.cls) is not None:
                return
        except Opaque:
            return
        raise EcnError(
            f"{out} is of the class {out.cls}, which {governor.cls} does not lead to (X.692 17.1.6)"
        )

    def encodings(self, tree: Ref | SetOf | Combined, scope: Scope) -> Encodings:
        """The set that a set's text says (18.1), completed by another where there is one (13.2.3)."""
        return _put_together(self._set(tree, scope))

    def _set(self, tree: Ref | SetOf | Combined, scope: Scope):
        """`encodings`, a step for each set that is to be made first."""
        if isinstance(tree, Combined):
            first = yield from self._set(tree.primary, scope)
            if tree.secondary is None:
                return first
            return self.spec.completed(first, (yield from self._set(tree.secondary, scope)))
        if isinstance(tree, Ref):
            if tree.module is None and tree.name in BUILTIN_SETS:
                return self.spec.standard(tree.name)
            out, asked = self._meant(tree, scope)
            if asked is not None and asked[1].kind == "set":
                out = yield asked
            if not isinstance(out, Encodings):
                raise EcnError(f"{tree} is no set of encoding objects (X.692 C.4)")
            return out
        objects: dict[Cls, Obj | Standard] = {}
        for ref in tree.members:
            if ref.name[0].isupper():
                members = (yield from self._set(ref, scope)).objects
            else:
                one = self._of(ref, scope)
                if not isinstance(one, Obj):
                    raise EcnError(f"{ref} is no encoding object (X.692 18.1.5)")
                members = {one.cls: one}
            for cls, one in members.items():
                if cls in objects:
                    raise EcnError(f"two objects of the class {cls} are in a set (X.692 18.1.7)")
                if not cls.dummy and cls.category() == "procedure" and cls is not BUILT["#OUTER"]:
                    raise EcnError(f"{one} is of the class {cls}, which no set has (X.692 18.1.7)")
                objects[cls] = one
        return self.spec.interned(objects)

    def body(self, obj: Obj):
        """What the text of an object says, with its names resolved, and what 17 asks of it."""
        tree, scope, governor = obj.tree, obj.scope, obj.governor
        if isinstance(tree, Ref):
            return self.obj(tree, scope, governor)
        if isinstance(tree, EncodeWith):
            return Applied(self.encodings(tree.encodings, scope))
        if isinstance(tree, ByMapping):
            return self._mapped(tree, scope, governor)
        if isinstance(tree, EncodeStructure):
            return self._structured(tree, scope, governor)
        if isinstance(tree, EncodeDecode):
            return Differential(
                self.obj(tree.encode, scope, governor), self.obj(tree.decode, scope, governor)
            )
        if isinstance(tree, Options):
            chosen = tuple(self.obj(one, scope, governor) for one in tree.objects)
            place = self.spec.place(BUILT["#ALTERNATIVES"])
            if isinstance(tree.alternatives, Ref):
                how = self._of(tree.alternatives, scope)
                if not isinstance(how, Obj):
                    raise EcnError(f"{tree.alternatives} is no encoding object (X.692 17.7.3)")
                if not how.cls.dummy and how.cls.category() != "alternatives":
                    raise EcnError(f"{how} is not of the alternatives category (X.692 17.7.3)")
            else:
                how = self.obj(tree.alternatives, scope, place)
            return Chosen(chosen, how)
        if isinstance(tree, NonEcn):
            return tree
        assert isinstance(tree, Syntax)
        category = governor.cls.category()
        if category == "procedure":
            category = governor.cls.name
        elif category not in DEFINED:
            raise EcnError(f"{governor.cls} has no defined syntax (X.692 17.2.2)")
        items = self.value(tree.items, scope).items
        if items is None:
            raise Opaque("a value here is a dummy parameter")
        return Written(category, items)

    def _mapped(self, tree: ByMapping, scope: Scope, governor: Node) -> Mapped:
        target = self.cls(tree.target, scope)
        for cls, clause in ((target, "17.4.2"), (governor.cls, "17.4.3")):
            if not cls.dummy and cls.category() not in BITFIELD:
                raise EcnError(f"{cls} has no values to map (X.692 {clause})")
        place = self.spec.place(target)
        if tree.by_set:
            encoding = self.encodings(tree.encoding, scope)
        else:
            encoding = self.obj(tree.encoding, scope, place)
        data = tree.data
        if tree.kind == "transforms":
            transform = self.spec.place(BUILT["#TRANSFORM"])
            data = tuple(self.obj(one, scope, transform) for one in data)
        return Mapped(place, tree.kind, data, encoding)

    def _structured(self, tree: EncodeStructure, scope: Scope, governor: Node) -> Structured:
        tag, constructor = constructed(governor)
        frame = self.spec.frame(tree, constructor, scope)
        inside = scope.within(frame)
        encodings = tree.encodings and self.encodings(tree.encodings, inside)

        def one(text, place: Node | None, what: str) -> Obj | str | None:
            if text is None:
                return None
            if place is None:
                raise EcnError(
                    f"{what} has no tag, and an encoding for one is given (X.692 17.5.12)"
                )
            if text == USE_SET:
                if encodings is None:
                    raise EcnError(
                        f"{what} has USE-SET, and there is no set (X.692 17.5.6, 17.5.13)"
                    )
                return USE_SET
            return self.obj(text, inside, place)

        parts, at = [], 0
        given = list(tree.parts)
        for part in constructor.parts:
            tagged = part.node if part.node.element is not None else None
            element = _untagged(part.node)
            if not given or given[0].name != part.name:
                if encodings is None:
                    raise EcnError(
                        f"{part.name or 'the element'} has no encoding, and there is no set (X.692 17.5.10)"
                    )
                parts.append((None, None, None))
                continue
            text = given.pop(0)
            what = part.name or "the element"
            if (text.optional is None) != (part.optional is None):
                raise EcnError(
                    f"{what} has OPTIONAL-ENCODING if, and only if, it is optional (X.692 17.5.9)"
                )
            if tagged is not None and text.tag is None and text.encoding != USE_SET:
                raise EcnError(f"{what} has a tag, which nothing encodes (X.692 17.5.12)")
            parts.append(
                (
                    one(text.tag, tagged, what),
                    one(text.encoding, element, what),
                    one(text.optional, part.optional, what),
                )
            )
        if given:
            raise EcnError(
                f"{given[0].name or 'an encoding without a name'} is no component here, or not in its place "
                f"(X.692 17.5.8, 17.5.11)"
            )
        tag_text, text = tree.structured or (None, None)
        if text is None and encodings is None:
            raise EcnError(f"nothing encodes {constructor.cls} itself (X.692 17.5.3)")
        if tag is not None and tag_text is None and encodings is None:
            raise EcnError(f"nothing encodes the tag of {governor.cls} (X.692 17.5.3)")
        return Structured(
            frame,
            tuple(parts),
            one(tag_text, tag, str(governor.cls)),
            one(text, constructor, str(governor.cls)),
            encodings,
        )


# --- a specification ------------------------------------------------------------------------------------------------


def _objects_of(body) -> list[Obj]:
    """The objects that the text of an object itself holds."""
    out: list = []
    if isinstance(body, Mapped):
        out = [body.encoding, *(body.data if body.kind == "transforms" else ())]
    elif isinstance(body, Structured):
        out = [body.tag, body.constructor, *(one for part in body.parts for one in part)]
    elif isinstance(body, Differential):
        out = [body.encode, body.decode]
    elif isinstance(body, Chosen):
        out = [*body.objects, body.alternatives]
    return [one for one in out if isinstance(one, Obj)]


class Specification:
    """ECN modules, and the ASN.1 modules (`LoweredModule`) whose types they encode, with every name resolved.
    `applied` gives for the module and the name of an ASN.1 type its structure and the set that encodes it (12.2)."""

    def __init__(self, trees=(), asn1=()):
        self.implicit = Implicit(asn1)
        self.modules: dict[str, Module] = {}
        self._places: dict[int, tuple[Cls, Node]] = {}
        self._sets: dict[object, Encodings] = {}
        self._frames: dict[tuple, Frame] = {}
        #: How many things were made for names, and those since the last `settle`, to be checked.
        self.made = 0
        self.fresh: list[tuple] = []
        self.applied: dict[tuple[str, str], tuple[Cls, Encodings]] = {}
        self._known: dict[str, tuple[int, ...] | None] = {
            name: tuple(module.module.oid or ()) or None
            for name, module in self.implicit.modules.items()
        }
        for tree in trees:
            if tree.name in self._known:
                raise LinkError(f"two modules are called {tree.name} (X.692 14.4)")
            if tree.oid is not None and tree.oid in self._known.values():
                raise LinkError(f"{tree.name} has the identifier of another module (X.692 14.4)")
            self._known[tree.name] = tree.oid
            self.modules[tree.name] = Module(self, tree)
        links = [m for m in self.modules.values() if isinstance(m.tree, Elm)]
        if len(links) > 1:
            raise LinkError("two link modules are given, where there is one (X.692 12.1.2)")
        steps = (Module.take, Module.rename, Module.check_lists, self._assignments)
        for step in steps:
            for module in self.modules.values():
                self._in(module.name, step, module)
        for module in links:
            self._in(module.name, self._applications, module)
        self.settle()

    @staticmethod
    def _in(where: str, step, *arguments):
        """The result of `step`, whose error says where it was found."""
        try:
            return step(*arguments)
        except LinkError:
            raise
        except EcnError as error:
            raise LinkError(f"{where}: {error}") from None

    # Checking.

    def _assignments(self, module: Module) -> None:
        """Each assignment as its text says it, dummy parameters standing for what is not known (14.12, C.1)."""
        if module.renamed is not None:
            module.renamed.check()
        for name, one in module.assigned.items():
            self._in(f"{module.name}.{name}", self._assignment, module, one)
        self.settle()

    def _assignment(self, module: Module, one: Assignment) -> None:
        env: dict[str, object] = {}
        for parameter in one.parameters or ():
            if parameter.governor is None:
                env[parameter.name] = Cls(parameter.name, module.name, dummy=True)
        scope = Scope(module, env, (), f"{module.name}.{one.name}")
        for parameter in one.parameters or ():
            name, governor = parameter.name, parameter.governor
            if governor == "REFERENCE":
                env[name] = Reference(dummy=name)
            elif governor == "ENCODINGS":
                env[name] = Encodings(None, name)
            elif isinstance(governor, Ref):
                env[name] = Obj(self.place(module.cls(governor, scope)), None, scope, name)
            elif governor is not None:
                self._value_governor(governor, module, scope)
                env[name] = Value(None)
        try:
            module.made(one, env)
        except Opaque:
            return

    @staticmethod
    def _value_governor(governor, module: Module, scope: Scope) -> None:
        if not isinstance(governor, tuple):
            raise EcnError(
                f"the type {governor} governs no dummy parameter: a value has the type of a class's field for its "
                "governor (X.692 C.1 a, 17.2.4)"
            )
        module.cls(governor[0], scope)

    def settle(self) -> None:
        """That whatever was made for a name since the last time is right, as far as its actual parameters are known."""
        while self.fresh:
            module, one, made, scope = self.fresh.pop()
            self._in(scope.where, self._check, module, one, made, scope)

    @staticmethod
    def _check(module: Module, one: Assignment, made, scope: Scope) -> None:
        from .ecn_defined import read

        if one.kind == "class":
            module.check_structure(one.body, scope, True)
        todo = []
        if one.kind == "object":
            todo.append(made)
            try:
                made.base()
            except Opaque:
                pass
        while todo:
            obj = todo.pop()
            try:
                body = obj.body()
                if isinstance(body, Written):
                    read(obj)
            except Opaque:
                continue
            todo.extend(o for o in _objects_of(body) if not o.name)

    def _applications(self, module: Module) -> None:
        """12.2: the set that encodes each type of the link module."""
        for application in module.tree.applications:
            encodings = module.encodings(application.encodings, module.top)
            for ref in application.classes:
                cls = module.cls(ref, module.top)
                if cls.source is None:
                    raise EcnError(
                        f"{cls} is no structure that an ASN.1 type generates (X.692 12.2.2)"
                    )
                if cls.source in self.applied:
                    raise EcnError(
                        f"the type {'.'.join(cls.source)} is encoded twice (X.692 12.2.5)"
                    )
                self.applied[cls.source] = cls, encodings

    # What there is one of.

    def denoted(self, source, selection: str | None, itself: str):
        """The module that an imports list means (X.680 13.11, 13.16 f): the one of its object identifier, where
        a module has it; WITH SUCCESSORS, the latest of that one and those that differ from it by a greater last arc;
        WITH DESCENDANTS, the greatest of it and of those beneath it; and the one of its name where none has it."""
        wanted, name = source.oid, None
        if wanted is not None:

            def meets(arcs: tuple[int, ...]) -> bool:
                if selection == "SUCCESSORS":
                    return arcs[:-1] == wanted[:-1] and arcs[-1] >= wanted[-1]
                return (arcs[: len(wanted)] if selection == "DESCENDANTS" else arcs) == wanted

            found = [
                (arcs, key)
                for key, arcs in self._known.items()
                if arcs is not None and key != itself and meets(arcs)
            ]
            name = max(found)[1] if found else None
            if name is None and selection and self._known.get(source.name) is not None:
                raise EcnError(f"no module has the identifier that {source.name} is imported by")
        name = name or source.name
        if name not in self._known:
            raise EcnError(f"the module {source.name} is not at hand (X.692 A.1, 13.16)")
        return self.modules.get(name) or self.implicit.modules[name]

    def structure_of(self, module, name: str) -> Cls | None:
        """The implicit structure called `name` of an ASN.1 module (11.4.1, 11.4.3)."""
        if not name.startswith("#"):
            raise EcnError(
                f"{name} is no class, and an ASN.1 module offers nothing else (X.692 14.11)"
            )
        own = self.implicit.of(module, name[1:])
        return BUILT[name] if own is None and name in ASSOCIATED else own

    def place(self, cls: Cls) -> Node:
        """A place with the class alone in it."""
        held = self._places.get(id(cls))
        if held is None:
            held = self._places[id(cls)] = cls, Node(cls)
        return held[1]

    def frame(self, tree: EncodeStructure, node: Node, scope: Scope) -> Frame:
        """The frame of an ENCODE STRUCTURE in a text for the constructor `node`: one that no actual parameter of the
        text refers to already, so that each of two structures within one another has its own."""
        turn = 0
        while (held := self._frames.get((id(tree), id(node), turn))) in scope.uses and held:
            turn += 1
        if held is None:
            held = self._frames[id(tree), id(node), turn] = Frame(node, turn)
        return held

    def interned(self, objects: dict[Cls, Obj | Standard], name: str = "") -> Encodings:
        key = frozenset((id(cls), id(one)) for cls, one in objects.items())
        held = self._sets.get(key)
        if held is None:
            held = self._sets[key] = Encodings(objects, name)
        return held

    def completed(self, first: Encodings, second: Encodings) -> Encodings:
        """13.2.3: the objects of `first`, and those of `second` for the classes that `first` has none for."""
        try:
            return self.interned({**second.objects, **first.objects})
        except Opaque:
            return Encodings(None, "a set that is completed")

    def standard(self, rule: str) -> Encodings:
        """The built-in set called `rule` (18.2)."""
        held = self._sets.get(rule)
        if held is None:
            simple = self._sets.get("")
            if simple is None:
                simple = Encodings({BUILT[n]: Standard("", BUILT[n]) for n in SIMPLE})
                self._sets[""] = simple
            own = {BUILT[name]: Standard(rule, BUILT[name]) for name in sorted(TABLE_2)}
            held = self._sets[rule] = self.interned({**own, **simple.objects}, rule)
        return held

    # What a module of its own has, by name.

    def structure(self, module: str, name: str) -> Cls:
        """The class called `name` in the body of an encoding definition module."""
        if not name.startswith("#"):
            raise EcnError(f"{name!a} is no name of an encoding class")
        return self._in(module, self._named_here, module, name, Module.cls)

    def set(self, module: str, name: str) -> Encodings:
        """The object set called `name` in the body of an encoding definition module."""
        if name in BUILTIN_SETS:
            return self.standard(name)
        return self._in(module, self._named_here, module, name, Module.encodings)

    def _named_here(self, module: str, name: str, read):
        home = self.modules.get(module)
        if home is None:
            raise EcnError(
                f"there is no such module among {', '.join(sorted(self.modules)) or 'none'}"
            )
        return read(home, Ref(name), home.top)


def link(texts, asn1=(), extensions=frozenset()) -> Specification:
    """The specification of the modules in `texts`, one text or some, with the ASN.1 modules `asn1`, which are
    lowered (`bcir.frontends.asn1`). `extensions` names what BCIR adds to X.692 and a module may use (`ecn_bcir`)."""
    trees = []
    for text in [texts] if isinstance(texts, str) else texts:
        trees.extend(parse_modules(text, extensions) if isinstance(text, str) else (text,))
    return Specification(trees, asn1)


__all__ = [
    "OUTER",
    "Applied",
    "Chosen",
    "Differential",
    "Encodings",
    "Frame",
    "LinkError",
    "Mapped",
    "Module",
    "Obj",
    "Reference",
    "Scope",
    "Specification",
    "Standard",
    "Structured",
    "Value",
    "Written",
    "constructed",
    "link",
]

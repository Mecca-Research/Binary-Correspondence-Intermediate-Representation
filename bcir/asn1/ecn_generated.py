"""The encoding structures that ASN.1 types generate: Rec. ITU-T X.692 (02/2021) clauses 11 and 15.

`Implicit` has the structure of each type of the ASN.1 modules it is given (11.4), read from the lowered module, where the
expansions of 11.3 are made: what a type is written as (`Component.notation`) says which class stands at a place, and
the type itself its bounds, its size, its alphabet and its contents, as PER sees them (11.3.4.3 c).

`Renamed` has the structures that a renames clause generates from those (15): each is a view of the implicit one, with
the names of its domains changed and with its references led to what the same clause generates (15.1.14).

Readings:

* The bounds of an ENUMERATED are the least and the greatest number of all its items, additions as well: 11.3.4.4 a) sets
  bounds and says no more, and a value outside them could not be encoded.
* A region that is a component (15.3.3) has the class of its optionality in it, being its entire definition.
* EXTERNAL has no structure beneath its class: 11.4.3 names the associated type of X.680 37.5, which is not the SEQUENCE
  that its values have here and that every other rule encodes (X.690 8.18.1). Only an object of the class itself encodes it."""

from __future__ import annotations

from .ecn_classes import STRING_CLASS
from .ecn_notation import EcnError, Generation, NameChange, Range, Region
from .ecn_structure import BUILT, Cls, Node, Part
from .pdv import associated_type, pdv_name
from .per import _KNOWN_MULTIPLIER, _alphabet_of, _size_root, _value_bounds
from .schema import (
    Choice,
    OpenType,
    Primitive,
    Sequence,
    SequenceOf,
    Set,
    SetOf,
    derived,
    resolve,
)
from .tags import Universal

#: Column 2 of Table 2 for the types that are no strings of characters (11.2.2).
_CLASS_OF = {
    Universal.BOOLEAN: "#BOOLEAN",
    Universal.INTEGER: "#INTEGER",
    Universal.BIT_STRING: "#BIT-STRING",
    Universal.OCTET_STRING: "#OCTET-STRING",
    Universal.NULL: "#NULL",
    Universal.OBJECT_IDENTIFIER: "#OBJECT-IDENTIFIER",
    Universal.REAL: "#REAL",
    Universal.ENUMERATED: "#ENUMERATED",
    Universal.RELATIVE_OID: "#RELATIVE-OID",
    Universal.TIME: "#TIME",
    Universal.DATE: "#DATE",
    Universal.TIME_OF_DAY: "#TIME-OF-DAY",
    Universal.DATE_TIME: "#DATE-TIME",
    Universal.DURATION: "#DURATION",
    **STRING_CLASS,
}
_PDV_CLASS = {
    "EXTERNAL": "#EXTERNAL",
    "EMBEDDED PDV": "#EMBEDDED-PDV",
    "CHARACTER STRING": "#CHARACTER-STRING",
}
_PDV_UNIVERSAL = {
    "#EMBEDDED-PDV": Universal.EMBEDDED_PDV,
    "#CHARACTER-STRING": Universal.CHARACTER_STRING,
}
#: Every name of column 2: those that a structure of a type can have.
TABLE_2 = frozenset(
    (
        *_CLASS_OF.values(),
        *_PDV_CLASS.values(),
        *(
            "#CHOICE",
            "#SEQUENCE",
            "#SEQUENCE-OF",
            "#SET",
            "#SET-OF",
            "#OPEN-TYPE",
            "#OPTIONAL",
            "#TAG",
        ),
    )
)
#: What a type is written as where no text says it: in full, without a tag.
_IN_FULL = (None, None, None, "")


def _limits_of(kind) -> dict:
    """What 11.3.4.3 c) and 11.3.4.4 a) keep of a type's constraints."""
    if isinstance(kind, (SequenceOf, SetOf)):
        return {"size": _size(kind)}
    if not isinstance(kind, Primitive):
        return {}
    if kind.universal == Universal.ENUMERATED:
        numbers = [number for _name, number in kind.enum_items()]
        return {"bounds": Range(min(numbers), max(numbers))} if numbers else {}
    if kind.universal == Universal.INTEGER:
        (low, high), _extensible = _value_bounds(kind)
        return {"bounds": None if low is None and high is None else Range(low, high)}
    if kind.universal in (Universal.BIT_STRING, Universal.OCTET_STRING):
        return {"size": _size(kind)}
    if kind.universal in _KNOWN_MULTIPLIER:
        return {"size": _size(kind), "alphabet": _alphabet_of(kind)}
    return {}


def _size(kind) -> Range | None:
    low, high = _size_root(kind)
    return None if low == 0 and high is None else Range(low, high)


class Implicit:
    """The implicitly generated structures of some ASN.1 modules (`LoweredModule`), each made when it is asked for."""

    def __init__(self, modules=()):
        self.modules = {}
        for module in modules:
            if self.modules.setdefault(module.node.name, module) is not module:
                raise EcnError(f"two ASN.1 modules are called {module.node.name} (X.692 14.4)")
        self._made: dict[tuple[int, str], Cls] = {}
        #: The places of the types that are written in full, by the identity of the type, which is kept with it.
        self._full: dict[int, tuple[object, Node]] = {}

    def of(self, module, name: str) -> Cls | None:
        """The structure of the type that `module` itself calls `name` (11.4.1), None where it has none."""
        if name not in module.notations:
            return None
        cls = self._made.get((id(module), name))
        if cls is None:

            def give() -> Node:
                return self.node(module, module.module.types[name], module.notations[name])

            home = module.node.name
            cls = self._made[id(module), name] = Cls(f"#{name}", home, give, source=(home, name))
        return cls

    def named(self, module, name: str, qualifier: str | None = None) -> Cls | None:
        """The structure of the type that the text of `module` writes as `name`, or as `qualifier.name` (11.4.2 c)."""
        if qualifier is None and name in module.notations:
            return self.of(module, name)
        asked = [qualifier] if qualifier is not None else module.index.sources(name)
        # A name that no list has is of one of the modules of the lists.
        for source in asked or module.index.modules:
            maker = _maker(module.imports.get(source), name)
            if maker is not None:
                return self.of(maker, name)
        return None

    def node(self, module, kind, notation) -> Node:
        """The place of the type `kind`, which the text of `module` or of one that it names writes so."""
        number, index, qualifier, name = notation or _IN_FULL
        if name:
            home = _known(module, index)
            cls = None if home is None else self.named(home, name, qualifier)
            if cls is None:
                raise EcnError(
                    f"the module that assigns the type {name} is not at hand (X.692 11.4.2)"
                )
            own = self._place(module, cls, resolve(kind))
        else:
            own = self._in_full(module, resolve(kind))
        if number is not None:
            return Node(BUILT["#TAG"], number=number, element=own)
        return own

    def _place(self, module, cls: Cls, kind, **more) -> Node:
        contained = getattr(kind, "contains", None)
        contents = None
        if contained is not None:

            def contents() -> Node:
                return self.node(module, contained, kind.notation)

        encoded_by = getattr(kind, "encoded_by", None) if contained is not None else None
        types = (lambda: self._told(module, kind)) if isinstance(kind, OpenType) else None
        return Node(
            cls,
            kind=kind,
            contents=contents,
            encoded_by=encoded_by,
            types=types,
            **_limits_of(kind),
            **more,
        )

    def _told(self, module, kind: OpenType) -> tuple[tuple[object, str, Node], ...]:
        """The types that the components around an open type can tell for it (X.682 10.7), which are those in its column
        of the table."""
        if kind.table is None or not kind.governing:
            return ()
        out = {}
        for row in kind.table.rows:
            if kind.field in row:
                one, name = row[kind.field], row.names.get(kind.field) or ""
                if (id(one), name) not in out:
                    out[id(one), name] = one, name, self._cell(module, one, name)
        return tuple(out.values())

    def _cell(self, module, kind, name: str) -> Node:
        """The place of a type that an object has, which calls it `name`, "" for one that is written in full. Only its
        tags say whether any is written there."""
        kind = resolve(kind)
        home, own = (module, None) if not name else self._assigned(module, kind, name)
        tags = kind.tags if own is None else kind.tags[: len(kind.tags) - len(own.tags)]
        if own is None:
            place = self._in_full(home, kind)
        else:
            place = self._place(home, self.of(home, name), kind)
        for _class, number, _explicit in reversed(tags):
            place = Node(BUILT["#TAG"], number=number, element=place)
        return place

    def _assigned(self, module, kind, name: str) -> tuple:
        """The module that assigns the type which an object calls `name`, and that type, without the tags that the
        object may have written before it."""
        for home in _reached([module, *self.modules.values()]):
            if name in home.notations:
                own = resolve(home.module.types[name])
                if own is kind or (own.tags != kind.tags and derived(kind, tags=own.tags) == own):
                    return home, own
        raise EcnError(
            f"the module that assigns the type {name} of an open type is not at hand (X.692 11.4.2)"
        )

    def _in_full(self, module, kind) -> Node:
        held = self._full.get(id(kind))
        if held is None:
            held = self._full[id(kind)] = kind, self._written_out(module, kind)
        return held[1]

    def _written_out(self, module, kind) -> Node:
        if isinstance(kind, OpenType):
            return self._place(module, BUILT["#OPEN-TYPE"], kind)
        if isinstance(kind, Primitive):
            name = _CLASS_OF.get(kind.universal)
            if name is None:
                raise EcnError(f"{kind.name} has no encoding class (X.692 1, 11.2.2)")
            return self._place(module, BUILT[name], kind)
        pdv = pdv_name(kind)
        if pdv is not None:
            return Node(BUILT[_PDV_CLASS[pdv]], kind=kind)
        if isinstance(kind, (SequenceOf, SetOf)):
            name = "#SEQUENCE-OF" if isinstance(kind, SequenceOf) else "#SET-OF"

            def parts() -> tuple[Part, ...]:
                return (Part(kind.identifier, self.node(module, kind.element, kind.notation)),)

        else:
            name = {Sequence: "#SEQUENCE", Set: "#SET", Choice: "#CHOICE"}[type(kind)]

            def parts() -> tuple[Part, ...]:
                return self.parts(module, kind)

        return self._place(module, BUILT[name], kind, parts=parts)

    def parts(self, module, kind) -> tuple[Part, ...]:
        """The components of a constructed type, those of a version bracket in its place (11.3.4.4 c)."""
        listed = kind.alternatives if isinstance(kind, Choice) else kind.components
        out = []
        for one in listed:
            for comp in one.group if one.group is not None else (one,):
                optional = None
                if not isinstance(kind, Choice) and (comp.optional or comp.has_default):
                    optional = Node(BUILT["#OPTIONAL"])
                node = self.node(module, comp.type, comp.notation)
                out.append(Part(comp.name, node, optional, comp))
        return tuple(out)


def associated(name: str) -> Node:
    """What 11.4.3 has beneath the classes of the types that X.680 associates another with."""
    if name not in _PDV_UNIVERSAL:
        raise EcnError(
            f"no object of the class {name} is there, and BCIR reads no structure beneath it: its values here are "
            f"those of X.690 8.18.1, not those of the associated type (X.692 11.4.3)"
        )
    kind = associated_type(_PDV_UNIVERSAL[name])
    return Node(BUILT["#SEQUENCE"], kind=kind, parts=lambda: Implicit().parts(None, kind))


def _reached(modules):
    """These modules, and those that they import from, however far, each once."""
    seen, waiting = set(), [one for one in reversed(modules) if one is not None]
    while waiting:
        here = waiting.pop()
        if id(here) not in seen:
            seen.add(id(here))
            yield here
            waiting += [one for one in here.imports.values() if hasattr(one, "notations")]


def _known(module, index):
    """The module whose names `index` has: `module`, or one that it imports from, however far."""
    return next((here for here in _reached([module]) if here.index is index), None)


def _maker(module, name: str):
    """The module that assigns the type which `module` offers as `name`: itself, or one that it imports it from."""
    seen = set()
    while module is not None and id(module) not in seen and hasattr(module, "notations"):
        seen.add(id(module))
        if not module.index.exports(name):
            return None
        if name in module.notations:
            return module
        sources = module.index.sources(name)
        module = module.imports.get(sources[0]) if len(sources) == 1 else None
    return None


# --- the renames clause (15) ------------------------------------------------------------------------------------------


class Renamed:
    """The structures that the renames clause of an encoding definition module generates. `new_class` gives the class
    that the module assigns under a name."""

    def __init__(self, edm: str, clause: tuple[Generation, ...], implicit: Implicit, new_class):
        self.edm, self.implicit = edm, implicit
        self._sources = []
        for generation in clause:
            module = implicit.modules.get(generation.source.name)
            if module is None:
                raise EcnError(
                    f"the renames clause names {generation.source.name}, which is no ASN.1 module at hand "
                    f"(X.692 15.1.2)"
                )
            if module in self._sources:
                raise EcnError(f"the renames clause generates from {module.node.name} twice")
            self._sources.append(module)
        self._made: dict[tuple[int, str], Cls] = {}
        self._views: dict[tuple, tuple[Node, Node]] = {}
        #: For each ASN.1 module the classes whose names change, each with the new class and its regions.
        self._changes = {
            id(module): [
                (*self._change(module, change), new_class(change.new))
                for change in generation.changes
            ]
            for module, generation in zip(self._sources, clause)
        }

    def check(self) -> None:
        """15.2.5: each new class is assigned as another name of the original one, as this clause generates it. And no two
        name changes ask for two names at one place."""
        for module in self._sources:
            changes = self._changes[id(module)]
            if len({id(original) for original, _, _ in changes}) < len(changes):
                for name in module.notations:
                    self._walk(self._of(module, f"#{name}").node())
            for original, _regions, new in changes:
                node, wanted = new.node(), self._led(original, module)
                if node.built or node.cls is not wanted or node.bounds or node.size:
                    raise EcnError(
                        f"{new} is assigned as something else than {wanted}, whose name it changes (X.692 15.2.5)"
                    )

    @staticmethod
    def _walk(node: Node) -> None:
        """Every place that the text of a structure has, asked for once."""
        waiting = [node]
        while waiting:
            node = waiting.pop()
            waiting += [node.element] if node.element is not None else []
            waiting += [part.node for part in node.parts or ()]

    # What there is by name.

    def replaces(self, module) -> bool:
        """Whether the clause generates from this ASN.1 module, whose own structures are not there then (15.1.7)."""
        return module in self._sources

    def called(self, name: str) -> list[tuple[str, Cls]]:
        """The structures of this simple name, each with the ASN.1 module that it comes from."""
        out = []
        for module in self._sources:
            cls = self._of(module, name)
            if cls is not None:
                out.append((module.node.name, cls))
        return out

    def _of(self, module, name: str) -> Cls | None:
        """The explicit structure called `name` of `module`, one of those that the clause names."""
        there = name in _PDV_CLASS.values() or name[1:] in module.notations
        if not there:
            return None
        cls = self._made.get((id(module), name))
        if cls is None:

            def give() -> Node:
                own = self.implicit.of(module, name[1:]) or BUILT[name]
                return self._view(module, own.node(), self._start(module, name))

            source = module.node.name
            type_ = None if name in _PDV_CLASS.values() else name[1:]
            cls = self._made[id(module), name] = Cls(
                name, f"{self.edm}({source})", give, source=type_ and (source, type_)
            )
        return cls

    def _led(self, cls: Cls, module=None) -> Cls:
        """15.1.14: the structure that this clause generates for `cls`, or `cls` where it generates none. One that every
        module has (11.4.3) is that of `module`."""
        if cls.builtin:
            made = None if module is None else self._of(module, cls.name)
            return made if made is not None and cls.name in _PDV_CLASS.values() else cls
        for source in self._sources:
            if self.implicit.of(source, cls.name[1:]) is cls:
                return self._of(source, cls.name)
        return cls

    # The domains (15.3).

    def _change(self, module, change: NameChange) -> tuple[Cls, tuple]:
        """The class whose name changes, and the regions: those included, None for all, and those excluded."""
        ref = change.original
        if ref.module is None and ref.name in BUILT:
            original = BUILT[ref.name]
            if ref.name not in TABLE_2:
                raise EcnError(
                    f"{ref} is no class of a generated structure, so no name change has it (X.692 15.2.2)"
                )
        else:
            original = self._written(module, ref)
        included = None
        if change.included is not None:
            included = tuple(self._region(module, r) for r in change.included)
        excluded = tuple(self._region(module, r) for r in change.excluded)
        for regions in (included or (), excluded):
            for i, one in enumerate(regions):
                if any(_within(one, other) or _within(other, one) for other in regions[:i]):
                    raise EcnError(
                        f"two regions of a list have {_path(one)} in common (X.692 15.3.5)"
                    )
        if included is not None and any(
            not any(_within(out, one) for one in included) for out in excluded
        ):
            raise EcnError(
                f"a region is excluded that {change.original} AS {change.new} does not include (X.692 15.3.7)"
            )
        every = included or [(f"#{n}",) for n in module.notations] + [
            (name,) for name in _PDV_CLASS.values()
        ]
        if all(any(_within(one, out) for out in excluded) for one in every):
            raise EcnError(
                f"{change.original} AS {change.new} excludes all that it includes (X.692 15.3.7)"
            )
        return original, (included, excluded)

    def _written(self, module, ref) -> Cls:
        """15.2.3: a class as the text of the ASN.1 module writes its type."""
        qualifier = None if ref.module == module.node.name else ref.module
        cls = self.implicit.named(module, ref.name[1:], qualifier)
        if cls is None:
            raise EcnError(
                f"{module.node.name} refers to no type that generates {ref} (X.692 15.2.3)"
            )
        if ref.module is not None and qualifier is None and ref.name not in BUILT:
            raise EcnError(f"{ref} is written without its module here (X.692 15.2.3)")
        return cls

    def _region(self, module, region: Region) -> tuple[str, ...]:
        ref = region.ref
        there = ref.module in (None, module.node.name) and (
            ref.name[1:] in module.notations or ref.name in _PDV_CLASS.values()
        )
        if not there or (ref.module is None and ref.name in BUILT):
            raise EcnError(
                f"{ref} names no structure that {module.node.name} generates (X.692 15.3.2)"
            )
        if ref.module is not None and ref.name not in BUILT:
            raise EcnError(f"{ref} is written without its module here (X.692 15.3.2)")
        node = (self.implicit.of(module, ref.name[1:]) or BUILT[ref.name]).node()
        for i, name in enumerate(region.path):
            while node.element is not None:
                node = node.element
            found = [p for p in node.parts or () if p.name == name]
            if not found:
                raise EcnError(
                    f"{'.'.join((str(ref), *region.path[: i + 1]))} is no component that the structure itself has "
                    f"(X.692 15.3.4)"
                )
            node = found[0].node
        return (ref.name, *region.path)

    def _start(self, module, name: str) -> tuple:
        """Where the structure `name` stands in the domain of each change: whether it is inside, and the regions that
        begin deeper, each with whether it is an included one."""
        out = []
        for _original, (included, excluded), _new in self._changes[id(module)]:
            inside = included is None or (name,) in included
            if (name,) in excluded:
                inside = False
            deeper = [(r[1:], True) for r in included or () if r[0] == name and len(r) > 1]
            deeper += [(r[1:], False) for r in excluded if r[0] == name and len(r) > 1]
            out.append((inside, frozenset(deeper)))
        return tuple(out)

    @staticmethod
    def _step(state: tuple, name: str | None) -> tuple:
        out = []
        for inside, deeper in state:
            here = [(path[1:], kind) for path, kind in deeper if path[0] == name]
            for path, kind in here:
                if not path:
                    inside = kind
            out.append((inside, frozenset((path, kind) for path, kind in here if path)))
        return tuple(out)

    # The views.

    def _class(self, module, cls: Cls, state: tuple) -> Cls:
        changed = [
            new
            for (original, _regions, new), (inside, _deeper) in zip(
                self._changes[id(module)], state
            )
            if inside and original is cls
        ]
        if len(changed) > 1:
            names = " and as ".join(new.name for new in changed)
            raise EcnError(f"{cls} is renamed at one place as {names} (X.692 15.2.2)")
        return changed[0] if changed else self._led(cls, module)

    def _view(self, module, node: Node, state: tuple) -> Node:
        """`node` of an implicit structure as the explicit one has it."""
        held = self._views.get((id(node), id(module), state))
        if held is not None:
            return held[1]

        def element():
            return None if node.element is None else self._view(module, node.element, state)

        def contents():
            return None if node.contents is None else self._view(module, node.contents, state)

        def types():
            return tuple(
                (kind, name, self._view(module, one, state)) for kind, name, one in node.types
            )

        def parts():
            if node.parts is None:
                return None
            out = []
            for part in node.parts:
                there = self._step(state, part.name)
                optional = part.optional and self._view(module, part.optional, there)
                out.append(
                    Part(part.name, self._view(module, part.node, there), optional, part.component)
                )
            return tuple(out)

        made = Node(
            self._class(module, node.cls, state),
            bounds=node.bounds,
            size=node.size,
            alphabet=node.alphabet,
            number=node.number,
            kind=node.kind,
            encoded_by=node.encoded_by,
            element=element,
            parts=parts,
            contents=contents,
            types=types,
        )
        self._views[id(node), id(module), state] = node, made
        return made


def _within(inner: tuple[str, ...], outer: tuple[str, ...]) -> bool:
    return inner[: len(outer)] == outer


def _path(region: tuple[str, ...]) -> str:
    return ".".join(region)

"""From the objects of a specification to the operations of a codec: Rec. ITU-T X.692 (02/2021) 13.2 and 17, with what
clauses 21 to 25 ask of the structure and of the objects around a place.

`Planner` follows the application point (13.2.10) from a structure and the set that encodes it. For each place it finds
the object, and makes of it an operation of `ecn_codec`, or of `ecn_builtin` where a built-in set encodes the place. A
place and an object that come again give the same operation, so that a structure within itself is a finite graph. What a
definition has beneath a component is planned after the definition itself, from a list and not on the interpreter's
stack.

What an object replaces (22.1) keeps its value: the structure in its place is planned around a hidden class that stands for
it, and the operation puts the value where that class is and takes it from there. It has one such place, which is reached
through concatenations and tags alone.

Whatever the specification alone decides is decided here and refused here: a class that no object encodes (13.2.10.8), a
reference to what is no field or no container, transforms that give another thing than the field has, conditions that no
encoding of a list meets, handles that are not exhibited or not told apart (13.2.12)."""

from __future__ import annotations

import functools

from .codec import NULL
from .ecn_builtin import (
    PER,
    Addition,
    BerLeaf,
    CerLeaf,
    Corresponding,
    Leaf,
    PerChoice,
    PerLeaf,
    PerList,
    PerOpen,
    PerParts,
    holds_octets,
    own_tags,
    primitive_type,
    unknown_tag,
)
from .ecn_classes import CONSTRUCTOR
from .ecn_codec import (
    Alternatives,
    Around,
    Blank,
    Both,
    Box,
    Checksum,
    Codec,
    Concatenation,
    Containing,
    Held,
    Member,
    Number,
    Op,
    Open,
    Options,
    Padding,
    Pointer,
    Presence,
    Repetition,
    Replaced,
    Shown,
    Sized,
    String,
    Symbol,
    Tag,
    Tagged,
    Told,
    Truth,
    Want,
    Whole,
)
from .ecn_defined import (
    CONTAINER,
    FIXED_TO_MAX,
    FLAG_SET,
    FLAG_USED,
    HANDLE,
    NOT_NEEDED,
    OPTION,
    PATTERN,
    POINTER,
    SELF_DELIMITING,
    SET,
    USED,
    Align,
    Defined,
    Determinant,
    Inner,
    Outer,
    Swap,
    meets,
    read,
)
from .ecn_mappings import Characters, Mapping, ended, mapped, numbers_of, others_of
from .ecn_notation import USE_SET, EcnError, NonEcn
from .ecn_spec import (
    Applied,
    Chosen,
    Differential,
    Encodings,
    Frame,
    Mapped,
    Obj,
    Reference,
    Specification,
    Standard,
    Structured,
    Written,
    _objects_of,
    _untagged,
    constructed,
    link,
)
from .ecn_structure import BUILT, Cls, Node, Part
from .ecn_transforms import Chain, Kind, Source, chain, overlap, self_delimiting, to_bits
from .per import PerRules
from .schema import (
    TEXT,
    Primitive,
    Sequence,
    Set,
    SetOf,
    Way,
    contents_rule,
    _plan,
    derived,
    flat_components,
    resolve,
    split_root,
    waits,
)
from .tags import Universal
from .values import text_violation

#: How deep definitions may stand within one another without a component between them, one in the text of the other or
#: one structure in the place of another: a bound of BCIR's own.
MAX_STEPS = 64
#: How many structures one plan puts in the place of others, and how many parts one of them is gone through for what it
#: replaces: bounds of BCIR's own.
MAX_SWAPS = 1 << 15
MAX_WALK = 10_000
#: How many values a bitstring may have whose end nothing tells but the value itself: a bound of BCIR's own.
MAX_LISTED = 1 << 16

_OPEN = object()
_NONE = (None, None, None)

#: The categories of the fields that a determinant sets or uses (22.4.2.3, 22.5.2.6).
_SIZED = ("bitstring", "characterstring", "integer")
_TRUE = (*_SIZED, "boolean")


def _tag_of(node: Node) -> int:
    """22.6.2.10, 22.10.2.4: the number of the tag that an element starts with."""
    at, way = node, Way()
    while at is not None and way.on(at.cls):
        if at.element is not None:
            if at.number is None:
                break
            return at.number
        at = at.beneath() if at.parts is None else None
    raise EcnError(
        f"{node.cls} does not start with a tag that has a number, which the order asks for "
        f"(X.692 22.6.2.10, 22.10.2.4)"
    )


class Planner:
    """The operations of one codec, made from the objects of `spec`."""

    def __init__(self, spec: Specification):
        self.spec = spec
        #: The operation for an object at a place, and what the keys are the identities of.
        self._ops: dict[tuple, object] = {}
        self._kept: list = []
        #: What is left to plan, to look for in the plan once it is whole, and to check once all of that is found.
        self._todo: list = []
        self._last: list = []
        self._checks: list = []
        self._wants: dict[Frame, Want] = {}
        #: The places that the structure of a frame has been found at.
        self._places: dict[Frame, list[Node]] = {}
        #: The constructors that have a frame, from where references lead.
        self._framed: list[tuple[Op, Want]] = []
        #: For each set the places that it alone encodes with all that is beneath them.
        self._alike: dict[int, dict[int, bool]] = {}
        self._types: dict[int, Corresponding] = {}
        self._handles: dict[str, tuple[tuple[int, ...], int]] = {}
        #: What is known of the bits of an operation, None while it is asked for, and the ones that are made of it.
        self._sizing: dict[Op, Sized | None] = {}
        self._users: dict[Op, list[Op]] = {}
        self._steps = 0
        #: The classes that stand for what is replaced (22.1.3.4), how many times a structure stood for one, and within
        #: how many such structures the planner is.
        self._covers: dict[tuple[int, int], Cls] = {}
        self._swaps = self._deep = 0

    def codec(self, cls: Cls, encodings: Encodings) -> Codec:
        """The codec for the values of the structure `cls` by the objects of a set."""
        self._kept.append(encodings)
        try:
            op = self._by_set(self.spec.place(cls), encodings, cls.name)
            whole = self._whole(op, encodings)
            self._settle()
        except EcnError:
            self.__init__(self.spec)  # nothing that was begun is to be taken for an operation
            raise
        return Codec(whole, cls.name)

    def _later(self, fn, *args) -> None:
        """What is planned once the plan is out of the operation at hand."""
        deep = self._deep

        def run() -> None:
            self._deep = deep
            fn(*args)

        self._todo.append(run)

    def _settle(self) -> None:
        while True:
            while self._todo:
                self._todo.pop()()
            self._open_beneath()
            if not self._todo:
                break
        for each in (*self._last, *self._checks):
            each()
        self._last, self._checks = [], []
        self.spec.settle()

    def _whole(self, op: Op, encodings: Encodings, contained: bool = False) -> Whole:
        """A complete encoding, with what the set says of #OUTER (25): of an applied type, or of one that a string
        contains."""
        whole = self._outermost(op, encodings)
        if contained and not whole.outer.reset:
            raise EcnError(
                f"{op.name}: BCIR counts the bits of what a string contains from its own start, and not from where they "
                f"stand in the message (X.692 25.2.1)"
            )
        return whole

    @staticmethod
    def _outermost(op: Op, encodings: Encodings) -> Whole:
        found = encodings.objects.get(BUILT["#OUTER"])
        if found is None:
            return Whole(op, Outer(), bool(op.complete))
        way = Way()
        while way.on(found := found.base()):
            body = found.body()
            if not isinstance(body, Applied):
                return Whole(op, read(found).outer)
            one, found = found, body.encodings.objects.get(BUILT["#OUTER"])
            if found is None:
                raise EcnError(
                    f"{one}: the set that it applies has no object for #OUTER (X.692 17.3.4)"
                )
        raise EcnError(
            "the object for #OUTER is defined by sets alone, without an end (X.692 17.1.4)"
        )

    # The application point (13.2.10).

    def _by_set(
        self,
        node: Node,
        encodings: Encodings | None,
        name: str,
        component=None,
        inside: Structured | None = None,
        alone: bool = False,
    ) -> Op:
        """The operation for a place by the object that a set has for it, and for what stands behind it where it is a
        tag, unless that is to be encoded `alone`. `component` is the ASN.1 component that the place is of, and `inside`
        the text that has the encodings of its components."""
        if encodings is None:
            raise EcnError(f"{name}: nothing encodes it (X.692 17.3.4, 17.5.10, 22.1.3.7)")
        before: list[tuple[Node, Op | None]] = []
        try:
            while True:
                at, found = encodings.find(node)
                if isinstance(found, Standard):
                    tag = None
                    if at.element is None or alone:
                        op = self._standard(found, at, encodings, name, component, inside, alone)
                        break
                else:
                    tag = self._by_object(found, at, encodings, name, component, inside)
                    if at.element is None or alone:
                        op = tag
                        break
                before.append((at, tag))
                node, inside = at.element, None
            for at, tag in reversed(before):
                if tag is None:
                    op = self._beside_standard(at, encodings, op, name)
                else:
                    op = self._tagged(tag, op, name)
            return op
        except EcnError as error:
            raise self._where(error, name) from None

    @staticmethod
    def _where(error: EcnError, name: str) -> EcnError:
        """An error that says where it is."""
        text = str(error)
        if text.startswith("#"):
            return error
        return EcnError(f"{name if len(name) < 200 else f'{name[:100]}...{name[-60:]}'}: {text}")

    def _by_object(
        self,
        one: Obj,
        node: Node,
        encodings: Encodings | None,
        name: str,
        component=None,
        inside: Structured | None = None,
    ) -> Op:
        """The operation for a place by an object. `encodings` are the set that is being applied, if any."""
        one, gone = one.base(), set()
        while isinstance(one.body(), Applied):  # 17.3: the object that another set has, and so on
            if (id(one), id(node)) in gone:
                break
            gone.add((id(one), id(node)))
            around, alone = one.body().encodings, node.element is not None
            at, found = around.find(node)
            if isinstance(found, Standard) or (at.element is not None and not alone):
                return self._by_set(node, around, name, component, inside, alone)
            one, node, encodings = found.base(), at, around
        if isinstance(one.body(), Mapped):  # it alone says what its target has, wherever it stands
            encodings = inside = component = None
        key = id(one), id(node), id(encodings), id(inside), id(component)
        held = self._ops.get(key)
        if held is _OPEN or isinstance(one.body(), Applied):
            raise EcnError(f"{name}: {one} encodes it by itself, without an end (X.692 17.1.4)")
        if held is None:
            if self._steps == MAX_STEPS:
                raise EcnError(
                    f"{name}: definitions stand more than {MAX_STEPS} deep within one another, and no component "
                    f"between them: a bound of BCIR's own"
                )
            self._kept.append((one, node, encodings, inside, component))
            self._ops[key], self._steps = _OPEN, self._steps + 1
            held = self._ops[key] = self._made(one, node, encodings, name, component, inside)
            self._steps -= 1
        return held

    def _made(self, one: Obj, node: Node, encodings, name: str, component, inside) -> Op:
        body = one.body()
        if isinstance(body, Structured):
            assert inside is None  # no constructor has a structure of its own (17.1.6, 17.5.2)
            return self._structured(body, node, name, component)
        if isinstance(body, Differential):
            self._no_differential(body)
            encode = self._by_object(body.encode, node, encodings, name, component, inside)
            return Both(
                name, encode, self._by_object(body.decode, node, encodings, name, component, inside)
            )
        if isinstance(body, Chosen):
            return self._options(body, node, encodings, name, component, inside)
        if isinstance(body, Mapped):
            return self._mapped(body, node, name)
        assert isinstance(body, (Written, NonEcn))
        return self._written(read(one), node, encodings, name, inside)

    def _mapped(self, body: Mapped, node: Node, name: str) -> Mapping:
        """17.4: the target of a mapping, by the object or by the set that the mapping has for it."""
        try:
            place, values, empty = mapped(body, node)
        except EcnError as error:
            raise EcnError(f"{name}: {error}") from None
        if isinstance(body.encoding, Encodings):
            op = self._by_set(place, body.encoding, name)
        else:
            op = self._by_object(body.encoding, place, None, name)
        return Mapping(name, op, values, empty)

    @staticmethod
    def _no_differential(body: Differential) -> None:
        """17.6.4: that neither side is made with ENCODE-DECODE, nor what it is made of."""
        seen, waiting = set(), [body.encode, body.decode]
        while waiting:
            one = waiting.pop()
            if not isinstance(one, Obj) or id(one) in seen:
                continue
            seen.add(id(one))
            inner = one.body()
            if isinstance(inner, Differential):
                raise EcnError(f"{one} is defined by ENCODE-DECODE within another (X.692 17.6.4)")
            if isinstance(inner, Obj):
                waiting.append(inner)
                continue
            waiting += _objects_of(inner)
            sets = getattr(inner, "encodings", None), getattr(inner, "encoding", None)
            for each in sets:
                if isinstance(each, Encodings):
                    waiting += each.objects.values()

    def _piece(
        self, one, node: Node, encodings, name: str, component=None, inside=None, alone=False
    ) -> Op:
        """What an ENCODE STRUCTURE has for a place: an object, or None or USE-SET for its set."""
        if one is None or one == USE_SET:
            return self._by_set(node, encodings, name, component, inside, alone)
        return self._by_object(one, node, encodings, name, component, inside)

    def _tagged(self, tag: Op, element: Op, name: str) -> Op:
        if isinstance(element, BerLeaf):
            raise EcnError(
                f"{name}: an object encodes its tag, which BER, CER and DER have in the encoding of what is behind it"
            )
        return Tagged(name, tag, element)

    def _structured(self, body: Structured, node: Node, name: str, component) -> Op:
        """17.5: a constructor, and the tag before it."""
        tag, constructor = constructed(node)
        op = self._piece(body.constructor, constructor, body.encodings, name, component, body)
        if tag is None:
            return op
        if body.tag in (None, USE_SET) and isinstance(self._found(tag, body.encodings), Standard):
            return self._beside_standard(tag, body.encodings, op, name)
        return self._tagged(self._piece(body.tag, tag, body.encodings, name, alone=True), op, name)

    def _component(self, node: Node, pieces: tuple, encodings, name: str, component=None) -> Op:
        """The operation for a component or a repeated element, with the tag and the element that a text gives."""
        tag, element, _ = pieces
        if node.element is None or (tag is None and element in (None, USE_SET)):
            return self._piece(element, node, encodings, name, component)
        op = self._piece(element, node.element, encodings, name, component)
        if tag in (None, USE_SET) and isinstance(self._found(node, encodings), Standard):
            return self._beside_standard(node, encodings, op, name)
        return self._tagged(self._piece(tag, node, encodings, name, alone=True), op, name)

    @staticmethod
    def _found(node: Node, encodings) -> Obj | Standard | None:
        return None if encodings is None else encodings.find(node)[1]

    def _beside_standard(self, tag: Node, encodings, op: Op, name: str) -> Op:
        """What stands behind a tag that a built-in set encodes. PER has no tags in its encodings, and the others have
        those of an ASN.1 type."""
        if self._found(tag, encodings).rule in PER:
            return op
        if not isinstance(op, BerLeaf):
            raise EcnError(
                f"{name}: BER, CER or DER encodes its tag, and another object what is behind it (X.692 18.2.4)"
            )
        if (op.component is None or op.component.tag is None) and not own_tags(tag.element):
            raise unknown_tag(tag)
        return op

    # Built-in sets (18.2).

    def _standard(
        self, found: Standard, at: Node, encodings, name: str, component, inside, alone: bool
    ) -> Op:
        if not found.rule:
            return self._simple(at, encodings, name, inside)
        if at.element is not None:
            raise EcnError(f"{name}: a built-in set encodes a tag alone (X.692 18.2.4)")
        if inside is not None or self._late(found, at) or not self._uniform(at, encodings):
            return self._opened(found, at, encodings, name, component, inside)
        key = id(found), id(at), id(encodings), id(component)
        held = self._ops.get(key)
        if held is None:
            self._kept.append((found, at, encodings, component))
            held = self._ops[key] = self._leaf(found, at, encodings, name, component)
        return held

    @staticmethod
    def _late(found: Standard, at: Node) -> bool:
        """Whether components around a place tell a type in it. BER and DER have the octets there that a value has."""
        kind = at.source if at.kind is None else at.kind
        return found.rule not in ("BER", "DER") and kind is not None and waits(kind)

    def _leaf(self, found: Standard, at: Node, encodings, name: str, component) -> Leaf:
        kind = self._kind(found, at, encodings)
        holds, place = holds_octets(kind), (found, at, encodings, component)
        bounded = None if at.kind is not None else self._types_of(found, encodings).given
        if found.rule in PER:
            return PerLeaf(name, kind, place, None, holds, bounded, *PER[found.rule])
        leaf = CerLeaf if found.rule == "CER" else BerLeaf
        return leaf(name, kind, place, None, holds, bounded, component, found.rule != "BER")

    def _kind(self, found: Standard, at: Node, encodings):
        """The ASN.1 type of a place that a built-in set encodes, or the one that it corresponds to (18.2.3)."""
        known = at.kind is not None and at.source is None
        return at.kind if known else self._types_of(found, encodings).of(at)[0]

    def _types_of(self, found: Standard, encodings) -> Corresponding:
        types = self._types.get(id(encodings))
        if types is None:
            per = found.rule in PER
            types = self._types[id(encodings)] = Corresponding(
                lambda node: encodings.find(node)[0], per, per
            )
        return types

    def _simple(self, at: Node, encodings, name: str, inside) -> Op:
        """18.2.5: the classes that all built-in sets encode alike, as PER-BASIC-UNALIGNED does."""
        cls = at.cls.name
        if cls == "#CONCATENATION":
            key = "simple", id(at), id(encodings), id(inside)
            held = self._ops.get(key)
            if held is not None:
                return held
            self._kept.append((at, encodings, inside))
            op = self._ops[key] = Concatenation(name, **self._relates(at))
            self._frame(op, at, inside)
            self._later(self._members, op, at, encodings, inside, None)
            return op
        if cls == "#INT":
            bounds = at.bounds
            if bounds is None or bounds.low is None or bounds.high is None:
                raise EcnError(f"{name}: #INT has not both bounds (X.692 18.2.5.1)")
            kind = primitive_type("#INTEGER", bounds)
        elif cls in ("#BOOL", "#NUL"):
            kind = primitive_type({"#BOOL": "#BOOLEAN", "#NUL": "#NULL"}[cls])
        else:
            size = at.size
            if size is None or size.low != size.high:
                raise EcnError(f"{name}: {cls} has not a single size (X.692 18.2.5.3)")
            named = {"#CHARS": "#UTF8String", "#OCTETS": "#OCTET-STRING", "#BITS": "#BIT-STRING"}
            kind = primitive_type(named[cls], size=size)
        return PerLeaf(name, kind, bounded={})

    def _opened(self, found: Standard, at: Node, encodings, name: str, component, inside) -> Op:
        """What a built-in set says of a constructor whose parts another object encodes, or a reference names."""
        key = id(found), id(at), id(encodings), id(inside), id(component)
        held = self._ops.get(key)
        if held is not None:
            return held
        make = {
            "alternatives": self._per_constructor,
            "bitstring": self._per_string,
            "concatenation": self._per_constructor,
            "octetstring": self._per_string,
            "opentype": self._per_open,
            "repetition": self._per_constructor,
        }.get(at.cls.category())
        if found.rule not in PER or make is None:
            told = " and tells its types" if self._late(found, at) else ""
            raise EcnError(
                f"{name}: BCIR has {found.rule} encode {at.cls} only with all that is in it{told} (X.692 18.2.4)"
            )
        self._kept.append((found, at, encodings, inside, component))
        op = self._ops[key] = make(found, at, encodings, name, inside)
        return op

    def _per_constructor(self, found: Standard, at: Node, encodings, name: str, inside) -> Op:
        category, (variant, rules) = at.cls.category(), PER[found.rule]
        make = {"concatenation": PerParts, "alternatives": PerChoice, "repetition": PerList}
        kind = self._types_of(found, encodings).opened(at)
        op = make[category](name, kind=kind, variant=variant, rules=rules)
        if category == "concatenation":
            op.relates = "relates" in self._relates(at)
        self._frame(op, at, inside)
        fill = self._per_element if category == "repetition" else self._per_parts
        self._later(fill, op, at, encodings, inside)
        return op

    def _per_string(self, found: Standard, at: Node, encodings, name: str, inside) -> Op:
        """A string whose contents another object encodes, or the one for #OUTER ends."""
        kind = at.kind
        place = found, at, encodings, None
        bare = derived(kind, contains=None, encoded_by=None)
        op = Containing(name, PerLeaf(name, bare, place, None, False, None, *PER[found.rule]), kind)
        self._later(self._contents, op, at, None, encodings)
        return op

    def _per_open(self, found: Standard, at: Node, encodings, name: str, inside) -> Op:
        op = PerOpen(name, kind=at.kind, variant=PER[found.rule][0])
        self._later(self._types_told, op, at, encodings, lambda inner: Whole(inner, Outer(), True))
        return op

    def _types_told(self, op: Open | PerOpen, at: Node, encodings, encoding) -> None:
        """The encoding of each type that components around an open type can tell for it."""
        for told, notation, place in at.types:
            label = f"{op.name}({notation[-1] or told.name})"
            op.types[id(told), notation] = encoding(self._by_set(place, encodings, label))

    @staticmethod
    def _relates(at: Node) -> dict:
        """The arguments of a `Concatenation` for a SEQUENCE or SET whose components tell the types of others."""
        kind = at.source if at.kind is None else at.kind
        if isinstance(kind, (Sequence, Set)) and _plan(kind).held:
            return dict(kind=kind, relates=True)
        return {}

    def _contents(self, op: Containing, end: Node, d: Defined | None, encodings) -> None:
        """13.2.10.6: what encodes the type that a string contains: the set that its object `d` has for that, or the one
        that is being applied, unless ENCODED BY says it."""
        given = None if d is None else d.contents
        if end.encoded_by is not None:
            if given is None or not given.override:
                return
            if waits(op.kind) or contents_rule(op.kind, TEXT) is None:
                raise EcnError(
                    f"{op.name}: BCIR has other encodings in the place of those by ENCODED BY only where it knows these, "
                    f"and nothing around the string tells a type in it (X.692 22.11.2.2)"
                )
        around = encodings if given is None else given.encodings
        inner = self._by_set(end.contents, around, f"{op.name}(contents)")
        op.whole = whole = self._whole(inner, around, True)
        if whole.strict and op.kind.universal == Universal.BIT_STRING:
            op.whole = Whole(inner, Outer(unit=inner.complete), True)

    def _per_element(self, op: PerList, at: Node, encodings, inside) -> None:
        if isinstance(op.kind, SetOf) and op.rules is PerRules.CANONICAL:
            raise EcnError(
                f"{op.name}: CANONICAL-PER orders the elements of a #SET-OF by their encodings, which BCIR does not do "
                f"where another object has them (X.691 22)"
            )
        op.op = self._element(op, at, encodings, inside)

    def _per_parts(self, op: PerParts | PerChoice, at: Node, encodings, inside) -> None:
        """The parts of a #SEQUENCE, a #SET or a #CHOICE: those of the extension root, and the additions."""
        pieces, around = self._pieces(at, encodings, inside)
        root, later = split_root(op.kind)
        added = {one.name for one in flat_components(later)}
        members = []
        for part, piece in zip(at.parts, pieces):
            label = f"{op.name}.{part.name}"
            if part.optional is not None:
                found = self._optionality(part, piece[2], around)
                if isinstance(found, Standard) and found.rule in PER:
                    inner = self._component(part.node, piece, around, label, part.component)
                    members.append(Member(part.name, inner, None, part.component, mapped=True))
                    continue
                if part.name in added:
                    raise EcnError(
                        f"{label}: PER tells the presence of an extension addition itself (X.691 19.7)"
                    )
            members.append(self._member(part, piece, around, label))
        numbers = {part.name: i for i, part in enumerate(at.parts)}
        op.members = tuple(members)
        op.root = tuple(numbers[one.name] for one in root)
        op.additions = tuple(self._addition(op, one, members, numbers) for one in later)
        if isinstance(op, PerParts):
            self._checks.append(lambda: self._told_apart(op, None))

    def _addition(self, op: Op, one, members: list[Member], numbers: dict[str, int]) -> Addition:
        """An extension addition, which stands in an open type (X.691 19.9, 23.8)."""
        if one.group is None:
            i = numbers[one.name]
            return Addition((i,), Whole(members[i].op, Outer(), True))
        parts = tuple(numbers[member.name] for member in one.group)
        inner = PerParts(
            f"{op.name}.[[{', '.join(member.name for member in one.group)}]]",
            members=tuple(members[i] for i in parts),
            kind=one.type,
            variant=op.variant,
            rules=op.rules,
            root=tuple(range(len(parts))),
            bracket=True,
        )
        self._checks.append(lambda: self._told_apart(inner, None))
        return Addition(parts, Whole(inner, Outer(), True), True)

    def _uniform(self, node: Node, encodings: Encodings) -> bool:
        """Whether a built-in set encodes the place and all that is beneath it."""
        known = self._alike.setdefault(id(encodings), {})
        if id(node) in known:
            return known[id(node)]
        self._kept.append(encodings)
        order, above, mixed = [node], {}, []
        for one in order:
            beneath = self._beneath(one, encodings)
            if beneath is None:
                mixed.append(id(one))
                continue
            for child in beneath:
                if id(child) in known:
                    if not known[id(child)]:
                        mixed.append(id(one))
                    continue
                if id(child) not in above:
                    above[id(child)] = []
                    if child is not node:
                        order.append(child)
                above[id(child)].append(id(one))
        tainted = set(mixed)
        while mixed:
            for one in above.get(mixed.pop(), ()):
                if one not in tainted:
                    tainted.add(one)
                    mixed.append(one)
        self._kept.append(order)
        for one in order:
            known[id(one)] = id(one) not in tainted
        return known[id(node)]

    @staticmethod
    def _beneath(node: Node, encodings: Encodings) -> list[Node] | None:
        """The places right beneath one that a built-in set encodes; None where another object does, or none."""
        try:
            at, found = encodings.find(node)
        except EcnError:
            return None
        if not isinstance(found, Standard) or not found.rule:
            return None
        if at.element is not None:
            return [at.element]
        out = []
        if at.cls is BUILT["#OPEN-TYPE"] and not all(
            isinstance(one, Standard) for one in encodings.objects.values()
        ):
            out += [place for _told, _notation, place in at.types]
        for part in at.parts or ():
            out.append(part.node)
            if part.optional is not None:
                out.append(part.optional)
        if at.contents is not None and at.encoded_by is None:
            if BUILT["#OUTER"] in encodings.objects:
                return None
            out.append(at.contents)
        return out

    def _open_beneath(self) -> None:
        """References that lead beneath what a built-in set encodes as one: that is encoded part by part."""
        waiting, seen = list(self._framed), set()
        while waiting:
            op, want = waiting.pop()
            if not want.next or (id(op), id(want)) in seen:
                continue
            seen.add((id(op), id(want)))
            for leaf in self._stand(op, Leaf, (Tagged, Held)):
                if leaf.opened is None:
                    leaf.opened = self._opened(*leaf.place[:3], leaf.name, leaf.place[3], None)
            if self._todo:
                return
            for i, inner in want.next.items():
                waiting += [(one, inner) for one in op.beneath(i)]

    @staticmethod
    def _stand(op: Op, what: type[Op], around: tuple) -> list:
        """The operations of the kind `what` that a place may have: behind those `around` it, on both sides of an
        ENCODE-DECODE and among its options."""
        out, waiting = [], [op]
        while waiting:
            one = waiting.pop()
            if isinstance(one, what):
                out.append(one)
            elif isinstance(one, around):
                waiting.append(one.op)
            elif isinstance(one, Both):
                waiting += [one.op, one.other]
            elif isinstance(one, Options):
                waiting += [member.op for member in one.members]
        return out

    # References and determinants (17.5.15, 21.3 to 21.7).

    def _frame(self, op: Op, at: Node, inside: Structured | None) -> None:
        """The structure `at` whose components references name, while the operation of its constructor is at work."""
        op.body = at.parts
        if inside is not None:
            self._places.setdefault(inside.frame, []).append(at)
            want = self._wants.setdefault(inside.frame, Want())
            op.frames = ((inside.frame, want),)
            self._framed.append((op, want))

    @staticmethod
    def _reached(ref: Reference) -> tuple[Node, Part | None, list[Node]]:
        """The place that a reference means, its component, and the repetitions on the way."""
        node, part, repeated = ref.frame.node, None, []
        for step in ref.path:
            at = constructed(node)[1]
            if at.cls.category() == "repetition":
                repeated.append(at)
            part = at.parts[step]
            node = part.node
        return node, part, repeated

    def _told(
        self,
        how: Determinant,
        source: str,
        name: str,
        own: bool = False,
        around: Node | None = None,
        element: Frame | None = None,
    ) -> Told:
        """A determinant that tells a number or a truth, as `source` says. `own` asks for an auxiliary field where the
        field is set (22.4.2.3, 22.5.2.6). A flag is in each element of the repetition `around`, and in `element` where
        that is the structure that replaces them."""
        if how.by in (HANDLE, POINTER, PATTERN):
            return Told(how.by)
        using = how.using
        if isinstance(using, Inner):
            using = Reference(element, using.path)
        if using.dummy:
            raise EcnError(f"{name}: the REFERENCE {using.dummy} stands for nothing yet")
        if using.frame is None:
            return Told(CONTAINER)
        node, part, repeated = self._reached(using)
        want = self._wants.setdefault(using.frame, Want()).to(using.path)
        want.used = True
        if how.by == CONTAINER:
            self._holds_it(node, name)
            return Told(CONTAINER, using.frame, want)
        if how.by in (FLAG_SET, FLAG_USED):
            last = repeated[-1].written if repeated else None
            if last is not (None if using.frame is element else around.written):
                raise EcnError(
                    f"{name}: its flag is no field of the repeated element (X.692 22.7.2.7)"
                )
        elif repeated:
            raise EcnError(
                f"{name}: what tells it is a component of a repeated element (X.692 17.2.5)"
            )
        if own and how.by == SET:
            self._last.append(lambda: self._auxiliary(using, name))
        allowed = _SIZED if source == "integer" and own else _TRUE
        return self._field(how, using.frame, want, ended(node), source, allowed, name)

    def _auxiliary(self, using: Reference, name: str) -> None:
        """22.4.2.3, 22.5.2.6: that a field which is set has no value, wherever its structure stands."""
        for node in self._places.get(using.frame, ()):
            for step in using.path:
                part = constructed(node)[1].parts[step]
                if part.component is not None:
                    raise EcnError(
                        f"{name}: {part.name} has a value of the ASN.1 type, and a field that is set has none "
                        f"(X.692 22.4.2.3, 22.5.2.6)"
                    )
                node = part.node

    @staticmethod
    def _field(how: Determinant, frame, want: Want, field: Node, source: str, allowed, name: str):
        """`Told` with the transforms between what is told and the values of a field."""
        category = field.cls.category()
        if category not in allowed:
            raise EcnError(
                f"{name}: a field of the category {category} does not tell it (X.692 22.4.2.3, 22.5.2.6, 22.6.2.5)"
            )
        made: Chain | None = None
        if how.by in (SET, FLAG_SET):
            out = Kind(source)
            if how.transforms:
                made = chain(how.transforms, Source(out))
                out = made.result
            wanted = category
        else:
            bounds, out = field.bounds, Kind(category)
            if how.transforms:
                known = (None, None) if bounds is None else (bounds.low, bounds.high)
                made = chain(how.transforms, Source(out, known), reversible=False)
                out = made.result
            wanted = source
        if out.name != wanted or out.many:
            raise EcnError(
                f"{name}: {out} is what the transforms give, where {Kind(wanted)} is needed "
                f"(X.692 22.4.2.4, 22.4.2.5, 22.5.2.7, 22.5.2.8)"
            )
        return Told(how.by, frame, want, made, category)

    @staticmethod
    def _holds_it(node: Node, name: str) -> None:
        """22.4.2.7: that a container is one."""
        category = _untagged(node).cls.category() if node.parts is None else ""
        if category in ("structure", "", *CONSTRUCTOR):
            category = constructed(node)[1].cls.category()
        if category not in ("concatenation", "repetition"):
            if category in ("bitstring", "octetstring") and ended(node).contents is not None:
                raise EcnError(
                    f"{name}: within what a string contains, BCIR has the end of that told by OUTER, and not by a "
                    f"reference to the string (X.692 22.4.2.7)"
                )
            raise EcnError(
                f"{name}: {category} is no concatenation, repetition or string with contents that could end it "
                f"(X.692 22.4.2.7)"
            )

    def _pointer(self, d: Defined, name: str) -> Pointer | None:
        if d.start is None:
            return None
        how = Determinant(SET, d.start.using, d.start.transforms)
        return Pointer(self._told(how, "integer", name), d.start.unit)

    # Defined syntax (20 to 23).

    def _written(self, d: Defined, node: Node, encodings, name: str, inside) -> Op:
        if d.swapped:
            return self._swapped(d, node, encodings, name, inside)
        make = {
            "alternatives": self._alternatives,
            "bitstring": self._string,
            "boolean": self._boolean,
            "characterstring": self._string,
            "checksum": self._checksum,
            "concatenation": self._concatenation,
            "integer": self._integer,
            "null": self._null,
            "octetstring": self._string,
            "opentype": self._open,
            "pad": self._pad,
            "repetition": self._repetition,
            "tag": self._tag,
        }.get(d.category)
        if make is None:
            raise EcnError(f"{name}: BCIR does not encode the category {d.category} so")
        return make(d, node, encodings, name, inside)

    def _placed(self, d: Defined, name: str) -> dict:
        """What every object may say of where its element stands (22.2, 22.3, 22.9)."""
        if d.handle is not None:
            self._exhibited(d.handle, d.align, name)
        return dict(align=d.align, start=self._pointer(d, name), handle=d.handle)

    def _exhibited(self, handle, align: Align | None, name: str) -> None:
        """22.9.2.1, 22.9.2.3: all handles of one name have the same bits, behind the same alignment."""
        unit = 1 if align is None else align.unit
        held = self._handles.setdefault(handle.name, (handle.positions, unit))
        if held != (handle.positions, unit):
            raise EcnError(
                f"{name}: the handle {handle.name!a} has other bits, or another alignment, than elsewhere "
                f"(X.692 22.9.2.1, 22.9.2.3)"
            )

    def _box(self, d: Defined, name: str, most=None, told: bool = True, own: bool = True) -> dict:
        """The arguments of a `Box`. `most()` is the number of bits that the longest value has. What stands in the space
        tells its end where it is not `told`; and an auxiliary field is needed to tell it where it is its `own`."""
        space = d.space
        out = dict(unit=space.unit, reversal=d.reversal, **self._placed(d, name))
        if space.size > 0 and space.unit:
            out["fixed"] = space.size * space.unit
        elif space.size == FIXED_TO_MAX:
            out["fixed"] = -(-most() // space.unit) * space.unit
        elif space.varies and told:
            out["told"] = self._told(space.determinant, "integer", name, own)
            out["option"] = space.size == OPTION
        pads = d.pads
        if pads is not None:
            unused = None
            if pads.unused.by != NOT_NEEDED:
                unused = self._told(pads.unused, "integer", name)
            out["pads"] = Padding(pads.left, pads.aside, pads.before, pads.behind, unused)
        return out

    def _open(self, d: Defined, node: Node, encodings, name: str, inside) -> Op:
        """23.10: an open type, whose type the components around it tell or nothing does."""
        end = ended(node)
        kind = primitive_type("#OPEN-TYPE") if end.kind is None else end.kind
        if d.space.size == FIXED_TO_MAX:
            raise EcnError(f"{name}: no value of an open type is the longest one (X.692 21.2.8)")
        op = Open(name, **self._box(d, name), kind=kind)
        self._measured(op)
        self._later(self._types_told, op, end, d.known or encodings, lambda inner: inner)
        if d.unknown is not None:
            place, around = self.spec.place(d.unknown), d.unknown_with or encodings
            self._later(
                lambda: setattr(op, "unknown", self._by_set(place, around, f"{name}(unknown)"))
            )
        return op

    def _boolean(self, d: Defined, node, encodings, name: str, inside) -> Op:
        true, false = d.patterns
        box = self._box(d, name, lambda: max(true.size, false.size))
        made = Truth(name, **box, true=true, false=false)
        for pattern in d.patterns:
            self._padded(made, pattern.size, "23.3.2.7")
        return made

    @staticmethod
    def _padded(op: Box, size: int, clause: str) -> None:
        """Beside a pattern of so many bits, VALUE-PADDING says what the others of its space are."""
        unused = (op._least(size) if op.fixed is None else op.fixed) - size
        if op.pads is None and unused > 0:
            raise EcnError(
                f"{op.name}: {unused} bits of its space are unused, and no VALUE-PADDING says how (X.692 {clause})"
            )

    def _checksum(self, d: Defined, node, encodings, name: str, inside) -> Op:
        """An extension of BCIR's own (`ecn_bcir`)."""
        return Checksum(name, d.checksum)

    def _null(self, d: Defined, node, encodings, name: str, inside) -> Op:
        """23.8.2.3: a space of a given size holds the pattern and the bits that are set aside."""
        pattern = d.patterns[0].bits
        made = Blank(name, **self._box(d, name, lambda: len(pattern)), pattern=pattern, value=NULL)
        made._fitting(len(pattern) + made.aside)
        self._padded(made, len(pattern), "23.8.2.4")
        return made

    def _pad(self, d: Defined, node, encodings, name: str, inside) -> Op:
        pattern = d.patterns[0].bits
        return Blank(name, **self._box(d, name, lambda: len(pattern)), pattern=pattern, filled=True)

    def _tag(self, d: Defined, node: Node, encodings, name: str, inside) -> Op:
        if node.number is None:
            raise EcnError(f"{name}: its tag {node.cls} has no number to encode (X.692 23.15.3)")
        return Tag(name, **self._box(d, name), number=node.number)

    def _integer(self, d: Defined, node: Node, encodings, name: str, inside) -> Op:
        """23.6, 23.7: the first encoding of the list whose condition the bounds of the class meet."""
        end = ended(node)
        low, high = (None, None) if end.bounds is None else (end.bounds.low, end.bounds.high)
        d = self._chosen(d, low, high, name)
        if d.swapped:
            return self._swapped(d, node, encodings, name, inside)
        made = None
        if d.transforms:
            made = chain(d.transforms, Source(Kind("integer"), (low, high)))

        def most() -> int:
            ends = (low, high) if made is None else made.reach(low, high)
            aside = 0 if d.pads is None else d.pads.aside
            return aside + max(len(to_bits(n, d.signed)) for n in ends)

        return Number(
            name,
            **self._box(d, name, most),
            low=low,
            high=high,
            numbers=numbers_of(end),
            signed=d.signed,
            backwards=d.backwards,
            chain=made,
        )

    @staticmethod
    def _chosen(d: Defined, low: int | None, high: int | None, name: str) -> Defined:
        for one in d.choices:
            if meets(one, low, high):
                return one
        raise EcnError(
            f"{name}: its bounds {low}..{high} meet the condition of no encoding of the list "
            f"(X.692 23.2.4, 23.6.3, 23.13.3)"
        )

    # Strings and repetitions.

    def _repeated(
        self, d: Defined, name: str, low: int, high: int | None, at: Node, element=None
    ) -> dict:
        """What tells the end of a repetition by a conditional encoding (22.7): the arguments of a `Repetition`. It is
        that of the place `at`, and `element` the structure that replaces each of its elements."""
        space, count = d.space, low if low == high else None
        how = None if space.determinant is None else space.determinant.by
        flag = None
        if how in (FLAG_SET, FLAG_USED):
            flag = self._told(space.determinant, "boolean", name, around=at, element=element)
        inside = how in (FLAG_SET, FLAG_USED, PATTERN, HANDLE, NOT_NEEDED)
        out = self._box(d, name, told=not inside, own=False)
        if flag is not None:
            ends = "flag"
        elif how in (PATTERN, HANDLE):
            ends = how
        elif space.size > 0 and not space.unit:
            ends, count = "count", space.size
        elif count is not None or (how in (SET, USED) and not space.unit):
            ends = "count"
        elif how != NOT_NEEDED and space.size != SELF_DELIMITING:
            ends = "space"
        elif at.among is not None and at.cls.category() == "bitstring":
            ends = "values"
        else:
            raise EcnError(
                f"{name}: nothing tells how many elements there are, and its size does not fix it "
                f"(X.692 21.7.11, 23.14.2.6)"
            )
        return dict(
            out,
            low=low,
            high=high,
            ends=ends,
            count=count,
            flag=flag,
            pattern=d.stop if ends == PATTERN else "",
            each=self._before_each(d.align, d.aligned),
        )

    @staticmethod
    def _before_each(align: Align | None, aligned: bool) -> Align | None:
        """22.10.3.5: the alignment before each component, NEXT where the constructor's own has ANY."""
        return Align(align.unit, False, align.fill) if aligned and align is not None else None

    def _measured(self, op: Around) -> None:
        """21.4.6, 22.12.4.1: that a decoder knows where a space ends whose bits are turned over, and how many of its bits
        are unused where its value does not end before them: what nothing tells, the specification has to fix."""
        pads, wrong = op.pads, ""
        if op.reversal and not (op.known and op.unit) and not (op.told and op.told.by == CONTAINER):
            wrong = "its bits are turned over, and its end is told by what stands in them (X.692 22.12.4)"
        elif pads is not None and pads.unused is None:
            exact = not op.known and op.unit <= 1
            if getattr(op, "ends", "") == "space" or not (pads.left or exact):
                wrong = (
                    "its unused bits have to be told, as its value does not tell how many there are "
                    "(X.692 21.4, 22.8.4.1)"
                )
        self._last.append(lambda: self._ascertained(op, wrong))

    def _ascertained(self, op: Around, wrong: str) -> None:
        op.sure = op.measure([self._sized(one) for one in op.made_of()])
        if wrong and op.sure is None:
            raise EcnError(f"{op.name}: {wrong}")

    def _sized(self, op: Op) -> Sized:
        """What the whole plan says of the bits of an operation, by what it says of those that it is made of. What is made
        of itself is asked again when more is known of these."""
        known, users, waiting = self._sizing, self._users, [op]
        while waiting:
            one = waiting.pop()
            parts = one.made_of()
            if one not in known:
                known[one] = None
                waiting.append(one)
                for part in parts:
                    users.setdefault(part, []).append(one)
                    if part not in known:
                        waiting.append(part)
                continue
            now = one.sized([known[part] or Sized() for part in parts])
            if now != known[one]:
                known[one] = now
                waiting += [user for user in users.get(one, ()) if known[user] is not None]
        return known[op]

    @staticmethod
    def _sizes(end: Node) -> tuple[int, int | None]:
        return (0, None) if end.size is None else (end.size.low or 0, end.size.high)

    def _repetition(self, d: Defined, node: Node, encodings, name: str, inside) -> Op:
        """23.13, 23.14."""
        at = constructed(node)[1]
        low, high = self._sizes(at)
        d = self._chosen(d, low, high, name)
        if d.swapped:
            return self._swapped(d, node, encodings, name, inside)
        frame = None
        if d.replace:
            self._unlisted(inside, name)
            if d.replace[0].head is not None:
                raise EcnError(
                    f"{name}: BCIR inserts at the head of a concatenation alone, as no clause says where one for each "
                    f"element would stand (X.692 22.1.3.6)"
                )
            cover = self._cover(at.parts[0].node)
            frame = Frame(d.replace[0].instance(cover).node())
        op = Repetition(name, **self._repeated(d, name, low, high, at, frame))
        self._measured(op)
        self._frame(op, at, inside)

        def fill() -> None:
            if frame is None:
                op.op = self._element(op, at, encodings, inside)
            else:
                label = f"{name}.{at.parts[0].name or '*'}"
                op.op = self._instead(d.replace[0], at.parts[0].node, None, encodings, label)
                self._flagged(op, frame)
            if op.ends == HANDLE:
                handle = d.space.determinant.handle
                self._last.append(lambda: setattr(op, "shown", self._shown(op.op, handle, name)))

        self._later(fill)
        return op

    def _flagged(self, op: Repetition, frame: Frame) -> None:
        """22.7.2.7: that the flag of a repetition is found in the structure that replaces its elements."""
        want = self._wants.get(frame)
        if want is not None:
            op.op.flag = frame, want
            op.frames += ((frame, None),)
            self._framed.append((op.op.op, want))

    def _string(self, d: Defined, node: Node, encodings, name: str, inside) -> Op:
        """23.2, 23.4, 23.9."""
        end = ended(node)
        low, high = self._sizes(end)
        one = self._chosen(d, low, high, name)
        if one.swapped:
            return self._swapped(one, node, encodings, name, inside)
        made, width = None, {"bitstring": 1, "octetstring": 8}.get(d.category, 0)
        if d.transforms:
            first = {"bitstring": Kind("bit"), "octetstring": Kind("bitstring", size=8)}
            source = Source(first.get(d.category, Kind("character")), alphabet=end.alphabet)
            made = chain(d.transforms, source)
            width = made.result.size
        told = self._repeated(one, name, low, high, end)
        if told["ends"] == HANDLE:
            raise EcnError(
                f"{name}: its bits, octets or characters have no handle that tells its end"
            )
        symbol = Symbol(name, made, width, 8 if d.category == "octetstring" else 1)
        op = String(
            name,
            **told,
            op=symbol,
            category=d.category,
            turned=d.turned,
            characters=Characters.of(end),
        )
        self._measured(op)
        if op.ends == "values":
            self._listed(op, end.among)
        if d.align is not None or d.start is not None or d.handle is not None:
            op = Held(name, **self._placed(d, name), op=op)
        if end.contents is None:
            return op
        op = Containing(name, op, end.kind)
        self._later(self._contents, op, end, d, encodings)
        return op

    @staticmethod
    def _listed(op: String, among) -> None:
        """23.2.3.9: that nothing has to tell the end of a bitstring that can only be one of a few, where none of them
        begins another one."""
        if among.count > MAX_LISTED:
            raise EcnError(
                f"{op.name}: its end is told by nothing but which of its {among.count} values it is, and BCIR reads "
                f"{MAX_LISTED} of them at most: a bound of BCIR's own"
            )
        if op.each is not None:
            raise EcnError(
                f"{op.name}: BCIR tells its end by its value only where its bits stand one behind another "
                f"(X.692 23.2.3.9)"
            )
        op.codes = {op.code(value): value for value in among.results()}
        if not self_delimiting(op.codes):
            raise EcnError(
                f"{op.name}: one of its values begins another one, and nothing tells its end (X.692 23.2.3.9)"
            )
        op.sizes = tuple(sorted({len(code) for code in op.codes}))

    # Constructors.

    @staticmethod
    def _pieces(at: Node, encodings, inside: Structured | None) -> tuple:
        """What an ENCODE STRUCTURE says of the parts of a constructor, and the set for what it does not say."""
        if inside is None:
            return (_NONE,) * len(at.parts), encodings
        return inside.parts, inside.encodings

    def _element(self, op: Op, at: Node, encodings, inside) -> Op:
        """What is repeated."""
        pieces, around = self._pieces(at, encodings, inside)
        part = at.parts[0]
        return self._component(part.node, pieces[0], around, f"{op.name}.{part.name or '*'}")

    def _concatenation(self, d: Defined, node: Node, encodings, name: str, inside) -> Op:
        """23.5."""
        at = constructed(node)[1]
        if d.replace:
            self._unlisted(inside, name)
        box = self._box(d, name)
        each = self._before_each(d.align, d.order.aligned)
        op = Concatenation(name, **box, order=d.order.order, each=each, **self._relates(at))
        self._measured(op)
        self._frame(op, at, inside)
        self._later(self._members, op, at, encodings, inside, d)
        return op

    def _members(self, op, at: Node, encodings, inside, d: Defined | None) -> None:
        """The components of a concatenation, each with the object for its optionality. Without `d` a built-in set
        encodes the concatenation itself (18.2.5.4)."""
        pieces, around = self._pieces(at, encodings, inside)
        members = []
        for part, piece in zip(at.parts, pieces):
            label = f"{op.name}.{part.name}"
            if part.optional is not None and d is None:
                raise EcnError(
                    f"{label}: a built-in set has no encoding for an optional component of a #CONCATENATION "
                    f"(X.692 18.2.5.4)"
                )
            swap = self._swap_of(d, part)
            head = self._head(op, swap, around, label) if swap and swap.head else None
            members.append(self._member(part, piece, around, label, swap, head, op.order == "tag"))
        self._distinct(op, members)
        op.members = tuple(members)
        self._checks.append(lambda: self._told_apart(op, d))
        if d is not None and d.align is not None:
            self._checks.append(lambda: self._has_bits(op))

    def _has_bits(self, op: Concatenation) -> None:
        """22.10.2.7, of one that is aligned: it has a bit whichever components are absent, in it and in those that are
        not."""
        if self._sized(op).bare:
            raise EcnError(
                f"{op.name} is aligned, and it can have no bits, as nothing that has some is always there "
                f"(X.692 22.10.2.7)"
            )

    @staticmethod
    def _swap_of(d: Defined | None, part: Part) -> Swap | None:
        """22.1.1.7: what an object for a concatenation puts in the place of a component."""
        mine = "components", "others" if part.optional is None else "optionals"
        found = () if d is None else (one for one in d.replace if one.what in mine)
        return next(iter(found), None)

    def _member(
        self,
        part: Part,
        piece: tuple,
        around,
        name: str,
        swap: Swap | None = None,
        head: Reference | None = None,
        tagged: bool = False,
    ) -> Member:
        """A component by what a text has for it, `piece`, or by the set `around`: itself, or the structure that its
        constructor or its optionality puts in its place."""
        told, there = None, part.optional is None
        if swap is None and not there:
            told = self._tells(part, self._optionality(part, piece[2], around), name)
            if told.replace:
                swap = told.replace[0]
                if any(isinstance(one, Obj) for one in piece[:2]):
                    raise EcnError(
                        f"{name}: an object is given for it, and the one for its optionality puts another structure "
                        f"in its place (X.692 23.11.3.2)"
                    )
        if swap is None:
            inner = self._component(part.node, piece, around, name, part.component)
            how = None if there else self._presence(told, name, inner)
            number = _tag_of(part.node) if tagged else None
            return Member(part.name, inner, how, part.component, number)
        inner = self._instead(swap, part.node, part.component, around, name, not there, head)
        number = _tag_of(inner.place) if tagged else None
        return Member(part.name, inner, None, part.component, number, whole=not there)

    @staticmethod
    def _distinct(op: Op, members: list[Member]) -> None:
        numbers = [member.tag for member in members if member.tag is not None]
        if len(set(numbers)) < len(numbers):
            raise EcnError(f"{op.name}: two tags have one number (X.692 22.6.2.11, 22.10.2.5)")

    @staticmethod
    def _optionality(part: Part, one, encodings) -> Obj | Standard:
        """The object that says how the presence of a component is told: the one given, or that of the set."""
        if one is not None and one != USE_SET:
            return one
        if encodings is None:
            raise EcnError("nothing encodes its optionality (X.692 17.5.10)")
        return encodings.find(part.optional)[1]

    @staticmethod
    def _tells(part: Part, found: Obj | Standard, name: str) -> Defined:
        """23.11: what an object says of the optionality of a component."""
        way = Way()
        while way.on(found):
            if isinstance(found, Standard):
                raise EcnError(
                    f"{name}: the object of {found.rule} for #OPTIONAL tells a presence only where that set encodes "
                    f"what the component is of (X.692 18.2.4)"
                )
            body = found.base().body()
            if isinstance(body, (Written, NonEcn)):
                return read(found.base())
            if not isinstance(body, Applied):
                raise EcnError(
                    f"{name}: {found} is no defined syntax, as BCIR asks for an optionality"
                )
            found = body.encodings.find(part.optional)[1]
        raise EcnError(f"{name}: {found} is defined by sets alone, without an end (X.692 17.1.4)")

    def _presence(self, d: Defined, name: str, op: Op) -> Presence:
        """22.5: what tells the presence of a component, which `op` encodes."""
        by = self._told(d.by, "boolean", name, own=True)
        how = Presence(name, by, d.align, self._pointer(d, name))
        if d.by.by == HANDLE:
            handle = d.by.handle
            self._last.append(lambda: setattr(how, "shown", self._shown(op, handle, name)))
        return how

    def _alternatives(self, d: Defined, node: Node, encodings, name: str, inside) -> Op:
        """23.1."""
        at = constructed(node)[1]
        by = self._told(d.by, "integer", name)
        op = Alternatives(name, **self._placed(d, name), by=by)
        self._frame(op, at, inside)

        def fill() -> None:
            pieces, around = self._pieces(at, encodings, inside)
            members = []
            for part, piece in zip(at.parts, pieces):
                label = f"{name}.{part.name}"
                members.append(self._member(part, piece, around, label, tagged=d.by_tag))
            self._distinct(op, members)
            op.members = tuple(members)
            if d.by.by == HANDLE:
                self._last.append(lambda: self._shown_by_all(op, d.by.handle))

        self._later(fill)
        return op

    def _options(self, body: Chosen, node: Node, encodings, name: str, component, inside) -> Op:
        """17.7: each option is told by its handle, as the alternatives of an instance of #ALTERNATIVES are."""
        how = body.alternatives.base()
        if not isinstance(how.body(), (Written, NonEcn)):
            raise EcnError(
                f"{name}: BCIR reads the options of an encoder where the object behind WITH is one by defined syntax, "
                f"which {how} is not (X.692 17.7.3)"
            )
        d = read(how)
        if d.replace:
            raise EcnError(f"{name}: {how} has a REPLACE, and options have none (X.692 17.7.3)")
        if d.by.by != HANDLE:
            raise EcnError(f"{name}: {how} tells the options by no handle (X.692 17.7.3)")
        op = Options(name, **self._placed(d, name))
        op.members = tuple(
            Member(str(one), self._by_object(one, node, encodings, name, component, inside))
            for one in body.objects
        )
        self._last.append(lambda: self._shown_by_all(op, d.by.handle))
        return op

    # Replacement (22.1).

    @staticmethod
    def _unlisted(inside: Structured | None, name: str) -> None:
        """17.5.4: that no text has encodings for the parts of a constructor whose own object replaces something."""
        if inside is not None and any(piece != _NONE for piece in inside.parts):
            raise EcnError(
                f"{name}: its components have encodings here, and its object puts something in their place (X.692 17.5.4)"
            )

    def _cover(self, node: Node, component=None) -> Cls:
        """The hidden class of 22.1.3.4, which leads to a place and which nobody has an object for. It does for the name
        of 22.1.3.1 as well: a set has for it what it has for that."""
        key = id(node), id(component)
        held = self._covers.get(key)
        if held is None:
            self._kept.append((node, component))
            name, home = node.cls.name, "replaced"
            held = self._covers[key] = Cls(
                name, home, lambda: _by_itself(node, component), depth=self._deep
            )
        return held

    def _swapped(self, d: Defined, node: Node, encodings, name: str, inside) -> Op:
        """22.1.3.1, 22.1.3.2: another structure in the place of all that an object is for."""
        if d.category == "tag":
            raise EcnError(f"{name}: BCIR puts no structure in the place of a tag (X.692 22.1.3.1)")
        self._unlisted(inside, name)
        return self._instead(d.replace[0], node, None, encodings, name)

    def _instead(
        self,
        swap: Swap,
        node: Node,
        component,
        encodings,
        name: str,
        whole: bool = False,
        head: Reference | None = None,
    ) -> Replaced:
        """The structure of `swap` in the place of `node`, by the object that is given for it or by the set (22.1.3.8).
        It stands for the absence of the element as well where it is `whole`."""
        self._swaps += 1
        if self._swaps > MAX_SWAPS:
            raise EcnError(
                f"{name}: more than {MAX_SWAPS} structures are put in the place of others: a bound of BCIR's own"
            )
        cover, deep = self._cover(node, component), self._deep
        cls = swap.instance(cover)
        place, self._deep = self.spec.place(cls), cls.depth
        try:
            way, absent = self._stands(place, cover, name)
            if swap.encoding is None:
                op = self._by_set(place, encodings, name)
            else:
                if encodings is None and swap.asks:
                    raise EcnError(f"{name}: no set is applied here (X.692 22.1.3.7 c)")
                op = self._by_object(swap.encoded(cover, encodings, head), place, None, name)
        finally:
            self._deep = deep
        category = node.cls.category()
        if category == "structure":
            category = constructed(node)[1].cls.category()
        needs = category not in ("concatenation", "null", "pad")
        names = tuple(part.name for part, _ in way)
        others = tuple(others_of(parts, (part.name,)) for part, parts in way)
        made = Replaced(name, op, names, others, place, needs, whole, absent)
        self._last.append(lambda: self._founded(made))
        return made

    @staticmethod
    def _stands(place: Node, cover: Cls, name: str) -> tuple[tuple, int | None]:
        """Where the class `cover` stands in the structure of `place`: the components that lead to it, each with all of
        its structure, and how many of them lead to what may be without it. Its value has to be told by one component
        (22.1.3.5)."""
        found: list = []
        waiting: list = [(place, (), None, True)]
        gone = 0
        while waiting and len(found) < 2:
            gone += 1
            if gone > MAX_WALK:
                raise EcnError(
                    f"{name}: {place.cls} has more than {MAX_WALK} parts: a bound of BCIR's own"
                )
            at, way, absent, plain = waiting.pop()
            if at.cls is cover:
                found.append((way, absent) if plain else None)
            elif at.element is not None:
                waiting.append((at.element, way, absent, plain))
            elif at.parts is not None:
                plain = plain and at.cls.category() == "concatenation"
                for part in at.parts:
                    lacks = absent
                    if absent is None and part.optional is not None:
                        lacks = len(way)
                    waiting.append((part.node, (*way, (part, at.parts)), lacks, plain))
            elif at.cls.depth > cover.depth:  # none other has it for a parameter
                below = at.beneath()
                if below is not None:
                    waiting.append((below, way, absent, plain))
        if len(found) != 1 or found[0] is None:
            raise EcnError(
                f"{name}: what {place.cls} replaces has to be one of its components, or of theirs, for BCIR to give it "
                f"its value (X.692 22.1.2.3, 22.1.3.5)"
            )
        return found[0]

    @staticmethod
    def _founded(op: Replaced) -> None:
        """17.1.4: that the value does not come to `op` again within the structure that `op` has for it."""
        waiting, seen = [(op.op, op.names)], set()
        while waiting:
            at, names = waiting.pop()
            if at is op and not names:
                raise EcnError(f"{op.name}: its encoding is defined by itself (X.692 17.1.4)")
            if (id(at), names) in seen:
                continue
            seen.add((id(at), names))
            if isinstance(at, (Tagged, Held)):
                waiting.append((at.op, names))
            elif isinstance(at, Both):
                waiting += [(at.op, names), (at.other, names)]
            elif isinstance(at, Replaced):
                waiting.append((at.op, at.names + names))
            elif isinstance(at, Leaf):
                if at.opened is not None:
                    waiting.append((at.opened, names))
            elif isinstance(at, Concatenation) and names:
                waiting += [(one.op, names[1:]) for one in at.members if one.name == names[0]]

    def _head(self, op: Concatenation, swap: Swap, encodings, name: str) -> Reference:
        """22.1.3.6: the structure that is inserted before all components, for the one called `name`."""
        if op.order != "textual":
            raise EcnError(
                f"{name}: BCIR inserts at the head only where the components stand in the order of the text "
                f"(X.692 22.1.3.6)"
            )
        place = self.spec.place(swap.head)
        frame = Frame(Node(BUILT["#CONCATENATION"], parts=(Part("head", place),)))
        want = self._wants.setdefault(frame, Want()).to((0,))
        inner = self._by_set(place, encodings, f"{name} (head)")
        op.heads += ((frame, want, Member("head", inner)),)
        op.frames += ((frame, None),)
        return Reference(frame, (0,))

    # Handles (13.2.12, 22.9).

    @staticmethod
    def _shown(op: Op, handle: str, name: str, option: str | None = None) -> Shown:
        shown = op.shows()
        if shown is None or shown.name != handle:
            raise EcnError(
                f"{name}: {option or op.name} does not exhibit the handle {handle!a}, which tells it "
                f"(X.692 13.2.12, 21.5.7, 21.6.6, 21.7.10)"
            )
        return shown

    @staticmethod
    def _apart(ranges: list, name: str) -> None:
        if overlap(sorted(ranges)):
            raise EcnError(
                f"{name}: one number of the handle means two elements "
                f"(X.692 13.2.12, 21.5.7, 21.6.6, 21.7.10, 22.10.2.1)"
            )

    def _shown_by_all(self, op: Op, handle: str) -> None:
        """21.6.6, 22.10.2.1: a handle that tells each of the parts from the others."""
        ranges: list = []
        for member in op.members:
            option = member.name if isinstance(op, Options) else None
            member.shown = self._shown(member.op, handle, op.name, option)
            ranges += member.shown.ranges
        self._apart(ranges, op.name)

    def _told_apart(self, op: Concatenation, d: Defined | None) -> None:
        """21.5.7, 21.7.10: where a handle tells the presence or the end of a component, whatever may stand behind that
        shows the handle as well, with other numbers. A component behind the concatenation is not seen here."""
        if op.order == "random":
            for member in op.members:
                if member.optional is not None and member.optional.by.by != HANDLE:
                    raise EcnError(
                        f"{op.name}: BCIR reads an optional component in an order that is random only where a handle "
                        f"tells its presence (X.692 22.10.4.3)"
                    )
            self._shown_by_all(op, d.order.handle)
            return
        row = [member for _, member in op._sequence()]
        for i, member in enumerate(row):
            told = self._ended_by_handle(member.op)
            if member.optional is not None and member.optional.shown is not None:
                told.append(member.optional.shown)
            for one in told:
                ranges = list(one.ranges)
                for later in row[i + 1 :]:
                    ranges += self._shown(later.op, one.name, member.op.name).ranges
                    self._apart(ranges, member.op.name)
                    if later.optional is None and not later.mapped:
                        break
                else:
                    if isinstance(op, PerParts) and op.additions:
                        raise EcnError(
                            f"{member.op.name}: what PER writes of extension additions may stand behind it, and shows no "
                            f"handle (X.692 21.5.7, 21.7.10)"
                        )

    def _ended_by_handle(self, op: Op) -> list[Shown]:
        """What tells the end of the lists that a place may be, by a handle."""
        lists = self._stand(op, Repetition, (Tagged, Held, Mapping))
        return [one.shown for one in lists if one.ends == HANDLE]


def _by_itself(node: Node, component) -> Node:
    """The place of a component as that of a type of its own, which has the tag of the component."""
    if component is None or component.tag is None:
        return node
    if node.element is not None:
        return Node(node.cls, number=node.number, element=_by_itself(node.element, component))
    tag = component.tag_class, component.tag, component.explicit
    return node.typed(derived(node.kind, tags=(tag, *node.kind.tags)))


#: The fixed-format frame header in X.692's notation: its text, its module, its structure and the set that is applied.
FRAME_HEADER = ("BCIR-FrameHeader.ecn", "FrameEncodings", "#Frame-header", "FrameHeader-encoding")


@functools.cache
def frame_header_codec() -> Codec:
    """The codec of `BCIR-FrameHeader.ecn`, a header that no built-in set reproduces: its objects write it and read it."""
    from . import module_source

    text, module, structure, encodings = FRAME_HEADER
    spec = link(module_source(text))
    return Planner(spec).codec(spec.structure(module, structure), spec.set(module, encodings))


__all__ = ["FRAME_HEADER", "MAX_STEPS", "Planner", "frame_header_codec"]

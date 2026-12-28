"""From the objects of a specification to the operations of a codec: Rec. ITU-T X.692 (02/2021) 13.2 and 17, with what
clauses 21 to 25 ask of the structure and of the objects around a place.

`Planner` follows the application point (13.2.10) from a structure and the set that encodes it. For each place it finds
the object, and makes of it an operation of `ecn_codec`, or of `ecn_builtin` where a built-in set encodes the place. A
place and an object that come again give the same operation, so that a structure within itself is a finite graph. What a
definition has beneath a component is planned after the definition itself, from a list and not on the interpreter's
stack.

Whatever the specification alone decides is decided here and refused here: a class that no object encodes (13.2.10.8), a
reference to what is no field or no container, transforms that give another thing than the field has, conditions that no
encoding of a list meets, handles that are not exhibited or not told apart (13.2.12)."""

from __future__ import annotations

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
    PerParts,
    holds_octets,
    primitive_type,
)
from .ecn_classes import CONSTRUCTOR
from .ecn_codec import (
    Alternatives,
    Blank,
    Both,
    Codec,
    Concatenation,
    Held,
    Member,
    Number,
    Op,
    Padding,
    Pointer,
    Presence,
    Repetition,
    Shown,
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
    Outer,
    meets,
    read,
)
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
)
from .ecn_structure import BUILT, MAX_CHAIN, Cls, Node, Part
from .ecn_transforms import Chain, Kind, Source, chain, overlap, to_bits
from .per import PerRules
from .schema import Primitive, SetOf, flat_components, resolve, split_root
from .tags import Universal
from .values import text_violation

#: How many definitions may lead to one another without a component between them: a bound of BCIR's own.
MAX_STEPS = 64

_OPEN = object()
_NONE = (None, None, None)

#: The categories of the fields that a determinant sets or uses (22.4.2.3, 22.5.2.6).
_SIZED = ("bitstring", "characterstring", "integer")
_TRUE = (*_SIZED, "boolean")


def _end(node: Node) -> Node:
    """The place with the last class that its names lead to: its bounds, its size and its characters are there."""
    for _ in range(MAX_CHAIN):
        node = _untagged(node)
        below = node.beneath()
        if below is None:
            return node
        node = below
    raise EcnError(f"{node.cls} is defined by names alone, without an end (X.692 16.1)")


def _tag_of(node: Node) -> int:
    """22.6.2.10, 22.10.2.4: the number of the tag that an element starts with."""
    at: Node | None = node
    for _ in range(MAX_CHAIN):
        if at is None:
            break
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
        #: What is left to plan, and to check once all of it is.
        self._todo: list = []
        self._last: list = []
        self._wants: dict[Frame, Want] = {}
        #: The constructors that have a frame, from where references lead.
        self._framed: list[tuple[Op, Want]] = []
        #: For each set the places that it alone encodes with all that is beneath them.
        self._alike: dict[int, dict[int, bool]] = {}
        self._types: dict[int, Corresponding] = {}
        self._handles: dict[str, tuple[tuple[int, ...], int]] = {}
        self._steps = 0

    def codec(self, cls: Cls, encodings: Encodings) -> Codec:
        """The codec for the values of the structure `cls` by the objects of a set."""
        self._kept.append(encodings)
        op = self._by_set(self.spec.place(cls), encodings, cls.name)
        whole = self._whole(op, encodings)
        self._settle()
        return Codec(whole, cls.name)

    def _settle(self) -> None:
        while True:
            while self._todo:
                self._todo.pop()()
            self._open_beneath()
            if not self._todo:
                break
        for check in self._last:
            check()
        self._last = []
        self.spec.settle()

    def _whole(self, op: Op, encodings: Encodings) -> Whole:
        """A complete encoding, with what the set says of #OUTER (25)."""
        for _ in range(MAX_STEPS):
            found = encodings.objects.get(BUILT["#OUTER"])
            if found is None:
                return Whole(op, Outer(), op.complete)
            found = found.base()
            body = found.body()
            if not isinstance(body, Applied):
                return Whole(op, read(found).outer)
            encodings = body.encodings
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
        self._steps += 1
        if self._steps > MAX_STEPS:
            raise EcnError(
                f"{name}: more than {MAX_STEPS} definitions lead to one another: a bound of BCIR's own"
            )
        try:
            at, found = encodings.find(node)
            if isinstance(found, Standard):
                return self._standard(found, at, encodings, name, component, inside, alone)
            op = self._by_object(found, at, encodings, name, component, inside)
            if at.element is None or alone:
                return op
            return self._tagged(op, self._by_set(at.element, encodings, name, component), name)
        except EcnError as error:
            raise self._where(error, name) from None
        finally:
            self._steps -= 1

    @staticmethod
    def _where(error: EcnError, name: str) -> EcnError:
        """An error that says where it is."""
        text = str(error)
        return error if text.startswith("#") else EcnError(f"{name}: {text}")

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
        one = one.base()
        key = id(one), id(node), id(encodings), id(inside), id(component)
        held = self._ops.get(key)
        if held is _OPEN:
            raise EcnError(f"{name}: {one} encodes it by itself, without an end (X.692 17.1.4)")
        if held is None:
            self._ops[key] = _OPEN
            self._kept.append((one, node, encodings, inside, component))
            held = self._ops[key] = self._made(one, node, encodings, name, component, inside)
        return held

    def _made(self, one: Obj, node: Node, encodings, name: str, component, inside) -> Op:
        body = one.body()
        if isinstance(body, Applied):
            alone = node.element is not None
            return self._by_set(node, body.encodings, name, component, inside, alone)
        if isinstance(body, Structured):
            if inside is not None:
                raise EcnError(
                    f"{name}: {one} encodes the components as well, which have their own encodings here (X.692 17.5.3)"
                )
            return self._structured(body, node, name, component)
        if isinstance(body, Differential):
            self._no_differential(body)
            encode = self._by_object(body.encode, node, encodings, name, component, inside)
            return Both(
                name, encode, self._by_object(body.decode, node, encodings, name, component, inside)
            )
        if isinstance(body, Chosen):
            raise EcnError(f"{name}: BCIR does not read the options of an encoder (X.692 17.7)")
        if isinstance(body, Mapped):
            raise EcnError(f"{name}: BCIR does not map values (X.692 19)")
        assert isinstance(body, (Written, NonEcn))
        return self._written(read(one), node, encodings, name, inside)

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
        behind = _untagged(node)
        if node.element is not behind:
            raise EcnError(f"{name} has two tags, and an encoding for one (X.692 16.2.2, 17.5.12)")
        op = self._piece(element, behind, encodings, name, component)
        if tag in (None, USE_SET) and isinstance(self._found(node, encodings), Standard):
            return self._beside_standard(node, encodings, op, name)
        return self._tagged(self._piece(tag, node, encodings, name, alone=True), op, name)

    @staticmethod
    def _found(node: Node, encodings) -> Obj | Standard | None:
        return None if encodings is None else encodings.find(node)[1]

    def _beside_standard(self, tag: Node, encodings, op: Op, name: str) -> Op:
        """What stands behind a tag that a built-in set encodes. PER has no tags in its encodings."""
        if self._found(tag, encodings).rule not in PER and not isinstance(op, BerLeaf):
            raise EcnError(
                f"{name}: BER, CER or DER encodes its tag, and another object what is behind it (X.692 18.2.4)"
            )
        return op

    # Built-in sets (18.2).

    def _standard(
        self, found: Standard, at: Node, encodings, name: str, component, inside, alone: bool
    ) -> Op:
        if not found.rule:
            return self._simple(at, encodings, name, inside)
        if at.element is not None:
            if alone:
                raise EcnError(f"{name}: a built-in set encodes a tag alone (X.692 18.2.4)")
            op = self._by_set(at.element, encodings, name, component)
            return self._beside_standard(at, encodings, op, name)
        if inside is not None or not self._uniform(at, encodings):
            return self._opened(found, at, encodings, name, component, inside)
        key = id(found), id(at), id(encodings), id(component)
        held = self._ops.get(key)
        if held is None:
            self._kept.append((found, at, encodings, component))
            held = self._ops[key] = self._leaf(found, at, encodings, name, component)
        return held

    def _leaf(self, found: Standard, at: Node, encodings, name: str, component) -> Leaf:
        kind = self._kind(found, at, encodings)
        holds = holds_octets(kind)
        place = found, at, encodings, component
        if found.rule in PER:
            return PerLeaf(name, kind, place, None, holds, *PER[found.rule])
        leaf = CerLeaf if found.rule == "CER" else BerLeaf
        return leaf(name, kind, place, None, holds, component, found.rule != "BER")

    def _kind(self, found: Standard, at: Node, encodings):
        """The ASN.1 type of a place that a built-in set encodes, or the one that it corresponds to (18.2.3)."""
        if at.kind is not None:
            return at.kind
        types = self._types.get(id(encodings))
        if types is None:
            per = found.rule in PER
            types = self._types[id(encodings)] = Corresponding(
                lambda node: encodings.find(node)[0], per, per
            )
        return types.of(at)[0]

    def _simple(self, at: Node, encodings, name: str, inside) -> Op:
        """18.2.5: the classes that all built-in sets encode alike, as PER-BASIC-UNALIGNED does."""
        cls = at.cls.name
        if cls == "#CONCATENATION":
            key = "simple", id(at), id(encodings), id(inside)
            held = self._ops.get(key)
            if held is not None:
                return held
            self._kept.append((at, encodings, inside))
            op = self._ops[key] = Concatenation(name)
            self._frame(op, inside)
            self._todo.append(lambda: self._members(op, at, encodings, inside, None))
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
        return PerLeaf(name, kind)

    def _opened(self, found: Standard, at: Node, encodings, name: str, component, inside) -> Op:
        """What a built-in set says of a constructor whose parts another object encodes, or a reference names."""
        key = id(found), id(at), id(encodings), id(inside), id(component)
        held = self._ops.get(key)
        if held is not None:
            return held
        category = at.cls.category()
        if found.rule not in PER or category not in ("concatenation", "alternatives", "repetition"):
            raise EcnError(
                f"{name}: BCIR has {found.rule} encode {at.cls} only with all that is in it (X.692 18.2.4)"
            )
        self._kept.append((found, at, encodings, inside, component))
        kind = resolve(self._kind(found, at, encodings))
        make = {"concatenation": PerParts, "alternatives": PerChoice, "repetition": PerList}
        variant, rules = PER[found.rule]
        op = make[category](name, kind=kind, variant=variant, rules=rules)
        self._ops[key] = op
        self._frame(op, inside)
        fill = self._per_element if category == "repetition" else self._per_parts
        self._todo.append(lambda: fill(op, at, encodings, inside))
        return op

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
            inner = self._component(part.node, piece, around, label, part.component)
            how, mapped = None, False
            if part.optional is not None:
                found = self._optionality(part, piece[2], around)
                mapped = isinstance(found, Standard) and found.rule in PER
                if not mapped and part.name in added:
                    raise EcnError(
                        f"{label}: PER tells the presence of an extension addition itself (X.691 19.7)"
                    )
                if not mapped:
                    how = self._presence(part, found, label, inner)
            members.append(Member(part.name, inner, how, part.component, mapped=mapped))
        numbers = {part.name: i for i, part in enumerate(at.parts)}
        op.members = tuple(members)
        op.root = tuple(numbers[one.name] for one in root)
        op.additions = tuple(self._addition(op, one, members, numbers) for one in later)

    @staticmethod
    def _addition(op: Op, one, members: list[Member], numbers: dict[str, int]) -> Addition:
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
        )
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
        if at.cls is BUILT["#OPEN-TYPE"] and not all(
            isinstance(one, Standard) for one in encodings.objects.values()
        ):
            return None  # the type that is told may have what another object encodes
        out = []
        for part in at.parts or ():
            out.append(part.node)
            if part.optional is not None:
                out.append(part.optional)
        if at.contents is not None and at.encoded_by is None:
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
            for leaf in self._leaves(op):
                if leaf.opened is None:
                    if not leaf.place:
                        raise EcnError(f"{leaf.name}: a reference leads into it (X.692 17.5.18)")
                    leaf.opened = self._opened(*leaf.place[:3], leaf.name, leaf.place[3], None)
            if self._todo:
                return
            for i, inner in want.next.items():
                waiting += [(one, inner) for one in op.beneath(i)]

    @staticmethod
    def _leaves(op: Op) -> list[Leaf]:
        """The leaves that an operation is, or has around it a tag or an alignment."""
        out, waiting = [], [op]
        while waiting:
            one = waiting.pop()
            if isinstance(one, Leaf):
                out.append(one)
            elif isinstance(one, (Tagged, Held)):
                waiting.append(one.op)
            elif isinstance(one, Both):
                waiting += [one.op, one.other]
        return out

    # References and determinants (17.5.15, 21.3 to 21.7).

    def _frame(self, op: Op, inside: Structured | None) -> None:
        """The structure whose components references name, while the operation of its constructor is at work."""
        if inside is not None:
            want = self._wants.setdefault(inside.frame, Want())
            op.frames = ((inside.frame, want),)
            self._framed.append((op, want))

    @staticmethod
    def _reached(ref: Reference) -> tuple[Node, Part | None, list[str]]:
        """The place that a reference means, its component, and the categories of the constructors on the way."""
        node, part, way = ref.frame.node, None, []
        for step in ref.path:
            at = constructed(node)[1]
            way.append(at.cls.category())
            part = at.parts[step]
            node = part.node
        return node, part, way

    def _told(self, how: Determinant, source: str, name: str, own: bool = False) -> Told:
        """A determinant that tells a number or a truth, as `source` says. `own` asks for an auxiliary field where the
        field is set (22.4.2.3, 22.5.2.6)."""
        if how.by in (HANDLE, POINTER, PATTERN):
            return Told(how.by)
        using = how.using
        if using.dummy:
            raise EcnError(f"{name}: the REFERENCE {using.dummy} stands for nothing yet")
        if using.frame is None:
            return Told(CONTAINER)
        node, part, way = self._reached(using)
        want = self._wants.setdefault(using.frame, Want()).to(using.path)
        want.used = True
        if how.by == CONTAINER:
            self._holds_it(node, name)
            return Told(CONTAINER, using.frame, want)
        if "repetition" in way and how.by not in (FLAG_SET, FLAG_USED):
            raise EcnError(
                f"{name}: what tells it is a component of a repeated element (X.692 17.2.5)"
            )
        if "repetition" not in way and how.by in (FLAG_SET, FLAG_USED):
            raise EcnError(f"{name}: its flag is no field of the repeated element (X.692 22.7.2.7)")
        if own and how.by == SET and part.component is not None:
            raise EcnError(
                f"{name}: {part.name} has a value of the ASN.1 type, and a field that is set has none "
                f"(X.692 22.4.2.3, 22.5.2.6)"
            )
        allowed = _SIZED if source == "integer" and own else _TRUE
        return self._field(how, using.frame, want, _end(node), source, allowed, name)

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
            size = (
                field.size.low
                if field.size is not None and field.size.low == field.size.high
                else 0
            )
            bounds = field.bounds
            out = Kind(category, size=size if category == "bitstring" else 0)
            if how.transforms:
                known = (None, None) if bounds is None else (bounds.low, bounds.high)
                made = chain(how.transforms, Source(out, known), reversible=False)
                out = made.result
            wanted = source
        if out.name != wanted or out.many:
            raise EcnError(
                f"{name}: {out} is what the transforms give, where {wanted} is needed "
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
            if category in ("bitstring", "octetstring") and _end(node).contents is not None:
                return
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
            raise EcnError(f"{name}: BCIR does not replace a structure (X.692 22.1)")
        make = {
            "alternatives": self._alternatives,
            "bitstring": self._string,
            "boolean": self._boolean,
            "characterstring": self._string,
            "concatenation": self._concatenation,
            "integer": self._integer,
            "null": self._null,
            "octetstring": self._string,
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

    def _boolean(self, d: Defined, node, encodings, name: str, inside) -> Op:
        true, false = d.patterns
        box = self._box(d, name, lambda: max(true.size, false.size))
        return Truth(name, **box, true=true, false=false)

    def _null(self, d: Defined, node, encodings, name: str, inside) -> Op:
        pattern = d.patterns[0].bits
        return Blank(name, **self._box(d, name, lambda: len(pattern)), pattern=pattern, value=NULL)

    def _pad(self, d: Defined, node, encodings, name: str, inside) -> Op:
        pattern = d.patterns[0].bits
        return Blank(name, **self._box(d, name, lambda: len(pattern)), pattern=pattern, filled=True)

    def _tag(self, d: Defined, node: Node, encodings, name: str, inside) -> Op:
        if node.number is None:
            raise EcnError(f"{name}: its tag {node.cls} has no number to encode (X.692 23.15.3)")
        return Tag(name, **self._box(d, name), number=node.number)

    def _integer(self, d: Defined, node: Node, encodings, name: str, inside) -> Op:
        """23.6, 23.7: the first encoding of the list whose condition the bounds of the class meet."""
        end = _end(node)
        low, high = (None, None) if end.bounds is None else (end.bounds.low, end.bounds.high)
        d = self._chosen(d, low, high, name)
        if d.swapped:
            return self._written(d, node, encodings, name, inside)
        made = None
        if d.transforms:
            made = chain(d.transforms, Source(Kind("integer"), (low, high)))
        numbers = None
        if isinstance(end.kind, Primitive) and end.kind.universal == Universal.ENUMERATED:
            numbers = frozenset(number for _, number in end.kind.enum_items())

        def most() -> int:
            ends = (low, high) if made is None else made.reach(low, high)
            aside = 0 if d.pads is None else d.pads.aside
            return aside + max(len(to_bits(n, d.signed)) for n in ends)

        return Number(
            name,
            **self._box(d, name, most),
            low=low,
            high=high,
            numbers=numbers,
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

    def _repeated(self, d: Defined, name: str, low: int, high: int | None) -> dict:
        """What tells the end of a repetition by a conditional encoding (22.7): the arguments of a `Repetition`."""
        space, count = d.space, low if low == high else None
        how = None if space.determinant is None else space.determinant.by
        flag = None
        if how in (FLAG_SET, FLAG_USED):
            flag = self._told(space.determinant, "boolean", name)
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
        elif how == NOT_NEEDED or space.size == SELF_DELIMITING:
            raise EcnError(
                f"{name}: nothing tells how many elements there are, and its size does not fix it "
                f"(X.692 21.7.11, 23.14.2.6)"
            )
        else:
            ends = "space"
        known = "fixed" in out or "told" in out
        if d.reversal and not (known and space.unit) and how != CONTAINER:
            raise EcnError(
                f"{name}: its bits are turned over, and its end is told by what stands in them (X.692 22.12.4)"
            )
        self._leans(d, name, known, ends == "space")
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

    @staticmethod
    def _leans(d: Defined, name: str, known: bool, needed: bool) -> None:
        """21.4: that something tells the unused bits, where their number cannot be told from the value alone. `known`
        says that the space has an end of its own, and `needed` that the value ends where the unused bits begin."""
        pads = d.pads
        if pads is None or pads.unused.by != NOT_NEEDED:
            return
        exact = not known and d.space.unit <= 1
        if needed or not (pads.left or exact):
            raise EcnError(
                f"{name}: its unused bits have to be told, as its value does not tell how many there are "
                f"(X.692 21.4, 22.8.4.1)"
            )

    @staticmethod
    def _sizes(end: Node) -> tuple[int, int | None]:
        return (0, None) if end.size is None else (end.size.low or 0, end.size.high)

    def _repetition(self, d: Defined, node: Node, encodings, name: str, inside) -> Op:
        """23.13, 23.14."""
        at = constructed(node)[1]
        low, high = self._sizes(at)
        d = self._chosen(d, low, high, name)
        if d.swapped:
            return self._written(d, node, encodings, name, inside)
        op = Repetition(name, **self._repeated(d, name, low, high))
        self._frame(op, inside)

        def fill() -> None:
            op.op = self._element(op, at, encodings, inside)
            if op.ends == HANDLE:
                handle = d.space.determinant.handle
                self._last.append(lambda: setattr(op, "shown", self._shown(op.op, handle, name)))

        self._todo.append(fill)
        return op

    def _string(self, d: Defined, node: Node, encodings, name: str, inside) -> Op:
        """23.2, 23.4, 23.9."""
        end = _end(node)
        low, high = self._sizes(end)
        one = self._chosen(d, low, high, name)
        if one.swapped:
            return self._written(one, node, encodings, name, inside)
        if end.contents is not None:
            raise EcnError(f"{name}: BCIR does not encode what a string contains so (X.692 22.11)")
        made, width = None, {"bitstring": 1, "octetstring": 8}.get(d.category, 0)
        if d.transforms:
            first = {"bitstring": Kind("bit"), "octetstring": Kind("bitstring", size=8)}
            source = Source(first.get(d.category, Kind("character")), alphabet=end.alphabet)
            made = chain(d.transforms, source)
            if made.result.name != "bitstring" or not made.result.delimited:
                raise EcnError(
                    f"{name}: the transforms give {made.result}, and no bitstring whose end can be told "
                    f"(X.692 23.2.3.5, 23.4.3.5, 23.9.3.5)"
                )
            width = made.result.size
        told = self._repeated(one, name, low, high)
        if told["ends"] in ("flag", HANDLE):
            raise EcnError(
                f"{name}: its bits, octets or characters have no field that tells its end"
            )
        symbol = Symbol(name, made, width)
        op = String(
            name, **told, op=symbol, category=d.category, turned=d.turned, check=_checker(end)
        )
        if d.align is None and d.start is None and d.handle is None:
            return op
        return Held(name, **self._placed(d, name), op=op)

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
        if d.align is not None and all(part.optional is not None for part in at.parts):
            raise EcnError(
                f"{name} is aligned, and it can have no bits, as none of its components is always there "
                f"(X.692 22.10.2.7)"
            )
        box = self._box(d, name)
        each = self._before_each(d.align, d.order.aligned)
        op = Concatenation(name, **box, order=d.order.order, each=each)
        if d.reversal and "told" not in box:
            raise EcnError(
                f"{name}: its bits are turned over, and its end is told by what stands in them (X.692 22.12.4)"
            )
        self._leans(d, name, "told" in box, False)
        self._frame(op, inside)
        self._todo.append(lambda: self._members(op, at, encodings, inside, d))
        return op

    def _members(self, op, at: Node, encodings, inside, d: Defined | None) -> None:
        """The components of a concatenation, each with the object for its optionality. Without `d` a built-in set
        encodes the concatenation itself (18.2.5.4)."""
        pieces, around = self._pieces(at, encodings, inside)
        members = []
        for part, piece in zip(at.parts, pieces):
            label = f"{op.name}.{part.name}"
            inner = self._component(part.node, piece, around, label, part.component)
            how = None
            if part.optional is not None:
                if d is None:
                    raise EcnError(
                        f"{label}: a built-in set has no encoding for an optional component of a #CONCATENATION "
                        f"(X.692 18.2.5.4)"
                    )
                how = self._presence(part, self._optionality(part, piece[2], around), label, inner)
            number = _tag_of(part.node) if op.order == "tag" else None
            members.append(Member(part.name, inner, how, part.component, number))
        self._distinct(op, members)
        op.members = tuple(members)
        self._last.append(lambda: self._told_apart(op, d))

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

    def _presence(self, part: Part, found: Obj | Standard, name: str, op: Op) -> Presence:
        """23.11: what an object says of the presence of a component, which `op` encodes."""
        for _ in range(MAX_STEPS):
            if isinstance(found, Standard):
                raise EcnError(
                    f"{name}: the object of {found.rule} for #OPTIONAL tells a presence only where that set encodes "
                    f"what the component is of (X.692 18.2.4)"
                )
            found = found.base()
            body = found.body()
            if not isinstance(body, Applied):
                break
            found = body.encodings.find(part.optional)[1]
        if not isinstance(body, (Written, NonEcn)):
            raise EcnError(f"{name}: {found} is no defined syntax, as BCIR asks for an optionality")
        d = read(found)
        if d.replace:
            raise EcnError(f"{name}: BCIR does not replace a structure (X.692 22.1)")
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
        self._frame(op, inside)

        def fill() -> None:
            pieces, around = self._pieces(at, encodings, inside)
            members = []
            for part, piece in zip(at.parts, pieces):
                label = f"{name}.{part.name}"
                inner = self._component(part.node, piece, around, label, part.component)
                number = _tag_of(part.node) if d.by_tag else None
                members.append(Member(part.name, inner, None, part.component, number))
            self._distinct(op, members)
            op.members = tuple(members)
            if d.by.by == HANDLE:
                self._last.append(lambda: self._shown_by_all(op, members, d.by.handle))

        self._todo.append(fill)
        return op

    # Handles (13.2.12, 22.9).

    @staticmethod
    def _shown(op: Op, handle: str, name: str) -> Shown:
        shown = op.shows()
        if shown is None or shown.name != handle:
            raise EcnError(
                f"{name}: {op.name} does not exhibit the handle {handle!a}, which tells it "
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

    def _shown_by_all(self, op: Op, members, handle: str) -> None:
        """21.6.6, 22.10.2.1: a handle that tells each of the parts from the others."""
        ranges: list = []
        for member in members:
            member.shown = self._shown(member.op, handle, op.name)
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
            self._shown_by_all(op, op.members, d.order.handle)
            return
        row = [member for _, member in op._sequence()]
        for i, member in enumerate(row):
            shown = member.optional.shown if member.optional is not None else None
            ended = self._ended_by_handle(member.op)
            for one in (shown, ended):
                if one is None:
                    continue
                ranges = list(one.ranges)
                for later in row[i + 1 :]:
                    ranges += self._shown(later.op, one.name, member.op.name).ranges
                    self._apart(ranges, member.op.name)
                    if later.optional is None:
                        break

    @staticmethod
    def _ended_by_handle(op: Op) -> Shown | None:
        while isinstance(op, (Tagged, Held)):
            op = op.op
        return op.shown if isinstance(op, Repetition) and op.ends == HANDLE else None


def _checker(end: Node):
    """What is wrong with a text for the characters that a class has."""
    kind = end.kind
    letters = None if end.alphabet is None else frozenset(end.alphabet)

    def check(text: str) -> str | None:
        problem = text_violation(kind.universal, text) if isinstance(kind, Primitive) else None
        if problem is None and letters is not None and not letters.issuperset(text):
            problem = f"{next(c for c in text if c not in letters)!a} is no character of its class"
        return problem

    return check


__all__ = ["MAX_STEPS", "Planner"]

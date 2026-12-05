"""Generated X.692 encoding object sets and values for them: N3's parity corpus beside the ECN suite's own.

`bcir/tests/test_cgen_ecn.py` holds `cgen_ecn`'s generated encoders to `ecn_user.encode_with_user`. The encodings the
oracle's ECN tests pin are one corpus; they exercise few of clause 24's transforms and few combinations of the
property groups. This builds the rest from the objects' own decisions: every leaf object (`#INT` with transforms,
forms, pre-alignment, value padding with justification and patterns, bit reversal, determinants and start pointers;
`#BOOL`, `#PAD`, `#NUL`, bit fields, tags, conditional-int selection), every structure (concatenations with stated
orders, alignment, padding fields and containers; optionals by each determination; alternatives as dicts and pairs;
repetitions by count, flags, termination patterns and containers; strings through the composite transforms; contained
types under their own object sets) and identification handles, with auxiliary fields placed where their determinants
read them. A value is drawn for each, mostly one that fits and sometimes one that does not, so both rails' refusals
are exercised as well as their octets.
"""

from __future__ import annotations

import random

from bcir.asn1.ecn_props import (
    UNIT_REPETITIONS,
    AlternativeDetermination,
    ComponentOrder,
    ConcatenationAlignment,
    HandleValueSet,
    IntegerBounds,
    IntForm,
    Justification,
    OptionalityDetermination,
    Padding,
    Pattern,
    RangeCondition,
    RepetitionSpaceDetermination,
    ReversalSpecification,
    SizeBounds,
)
from bcir.asn1.ecn_transform import (
    RESULT_SIZE_FIXED_TO_MAX,
    RESULT_SIZE_VARIABLE,
    BitsToBits,
    BitsToChar,
    BitsToCompositeBits,
    BitsToInt,
    BitToBits,
    BoolToBool,
    BoolToInt,
    CharsToCompositeChar,
    CharToBits,
    CompositeBitsToBits,
    CompositeBitsToOctets,
    CompositeCharToChars,
    IntOp,
    IntToBits,
    IntToBool,
    IntToChars,
    IntToInt,
    OctetsToCompositeBits,
    TransformChain,
)
from bcir.asn1.ecn_user import (
    AlternativeSelection,
    AlternativesSpec,
    AuxIntSpec,
    BitFieldSpec,
    BoolSpec,
    Concatenation,
    ConcatenationSpec,
    ConditionalIntSpec,
    ConditionalRepetitionSpec,
    ContainerSpec,
    EncodingSpaceDetermination,
    IdentificationHandle,
    IntSelector,
    IntSpec,
    NullSpec,
    Optionality,
    OptionalSpec,
    OuterSpec,
    PadSpec,
    PreAlignment,
    RepetitionSpace,
    RepetitionSpec,
    SpaceDeterminant,
    StartPointer,
    StringSpec,
    TagSpec,
    UnusedBits,
    UnusedBitsDetermination,
    UserEncodingObject,
    ValuePadding,
)
from bcir.asn1.tags import Asn1Error


class EcnGen:
    """One encoding object set: `self.objects`, the root class `self.root`, and `value()` drawing values for it."""

    def __init__(self, rng: random.Random) -> None:
        self.rng = rng
        self.count = 0
        self.objects: dict = {}
        self.root = None

    def fresh(self, base: str) -> str:
        self.count += 1
        return f"{base}{self.count}"

    def chance(self, p: float) -> bool:
        return self.rng.random() < p

    # --- properties ----------------------------------------------------------------------------------------------

    def pattern(self):
        r = self.rng.random()
        if r < 0.45:
            return Pattern.from_bits(
                "".join(self.rng.choice("01") for _ in range(self.rng.randint(1, 5)))
            )
        if r < 0.8:
            return Pattern.from_octets(bytes([self.rng.randrange(256)]))
        if r < 0.85:
            return Pattern.any_of_length(self.rng.randint(1, 3))
        if r < 0.88:
            return Pattern.from_bits("")
        return None

    def padding(self):
        padding = self.rng.choice(
            [Padding.ZERO, Padding.ZERO, Padding.ONE, Padding.PATTERN, Padding.ENCODER_OPTION]
        )
        return padding, (self.pattern() if padding is Padding.PATTERN or self.chance(0.2) else None)

    def prealign(self):
        if not self.chance(0.3):
            return None
        padding, pattern = self.padding()
        try:
            return PreAlignment(
                unit=self.rng.choice([1, 2, 4, 8, 8, 16]), padding=padding, pattern=pattern
            )
        except Asn1Error:
            return None

    def reversal(self, width: int = 8):
        if not self.chance(0.15):
            return ReversalSpecification.NO_REVERSAL, 1
        kind = self.rng.choice(list(ReversalSpecification)[1:])
        fits = [u for u in (2, 4, 8) if width and width % u == 0]
        return kind, self.rng.choice(fits) if fits and self.chance(0.85) else self.rng.choice(
            [2, 4, 8, 3]
        )

    def int_transform(self):
        op = self.rng.choice(list(IntOp))
        operand = {
            IntOp.INCREMENT: 1,
            IntOp.DECREMENT: 1,
            IntOp.MULTIPLY: 2,
            IntOp.DIVIDE: 2,
            IntOp.MODULO: 2,
        }.get(op, 0)
        return IntToInt(op=op, operand=operand + self.rng.randint(0, 6))

    def int_chain(self):
        r = self.rng.random()
        if r < 0.7:
            return None
        steps = [self.int_transform() for _ in range(self.rng.randint(1, 3))]
        steps = [s for k, s in enumerate(steps) if k == 0 or s.op is not IntOp.SUBTRACT_LOWER_BOUND]
        if self.chance(0.15):
            steps = [BoolToInt(true_zero=self.chance(0.5))] + steps
        if self.chance(0.1):
            steps = [IntToBool(zero_true=self.chance(0.5)), BoolToInt()]
        try:
            return TransformChain(tuple(steps)) if self.chance(0.8) else steps[0]
        except Asn1Error:
            return None

    def handle(self, width: int):
        if not self.chance(0.08) or width < 1:
            return None
        positions = tuple(
            sorted(
                self.rng.sample(
                    range(width + (1 if self.chance(0.1) else 0)),
                    min(width, self.rng.randint(1, 3)),
                )
            )
        )
        r = self.rng.random()
        n = len(positions)
        if r < 0.3:
            value_set = HandleValueSet.of_number(self.rng.randrange(1 << n))
        elif r < 0.6:
            low = self.rng.randrange(1 << n)
            value_set = HandleValueSet.of_range(low, self.rng.randrange(low, 1 << n))
        elif r < 0.8:
            value_set = HandleValueSet.from_bits("".join(self.rng.choice("01") for _ in range(n)))
        else:
            value_set = HandleValueSet.tag_any()
        try:
            return IdentificationHandle(
                name=self.rng.choice(["h", "default-handle"]),
                positions=positions,
                value_set=value_set,
            )
        except Asn1Error:
            return None

    def value_padding(self, aux):
        if not self.chance(0.3):
            return None
        side = Justification.right if self.chance(0.5) else Justification.left
        pre, pre_pattern = self.padding()
        post, post_pattern = self.padding()
        unused = None
        if aux is not None and self.chance(0.4):
            unused = UnusedBits(UnusedBitsDetermination.FIELD_TO_BE_SET, aux)
        return ValuePadding(
            justification=side(self.rng.choice([0, 0, 0, 1])),
            pre_padding=pre,
            pre_pattern=pre_pattern,
            post_padding=post,
            post_pattern=post_pattern,
            unused_bits=unused,
        )

    # --- leaves: each returns (spec, draw) ------------------------------------------------------------------------

    def int_value(self, width: int, form) -> int:
        r = self.rng.random()
        if form is IntForm.TWOS_COMPLEMENT and width:
            span = 1 << (width - 1)
            return (
                self.rng.randint(-span, span - 1)
                if r < 0.85
                else self.rng.choice([span, -span - 1, 1 << 40])
            )
        top = (1 << width) - 1 if width else 0
        return (
            self.rng.randint(0, top)
            if r < 0.85
            else self.rng.choice([top + 1, -1, 1 << 40, 1 << 70])
        )

    def int_leaf(self, aux=None, start=None, used=None):
        width = self.rng.choice([1, 3, 4, 5, 8, 8, 12, 16, 0, 1, 3, 4, 5, 8, 8, 12, 16, 63, 70])
        form = IntForm.TWOS_COMPLEMENT if self.chance(0.3) else IntForm.POSITIVE_INT
        kind, unit = self.reversal(width)
        space = None
        if aux is not None and self.chance(0.6):
            space = SpaceDeterminant(
                EncodingSpaceDetermination.FIELD_TO_BE_SET, aux, unit=self.rng.choice([1, 1, 2, 4])
            )
        elif used is not None and self.chance(0.5):
            space = SpaceDeterminant(EncodingSpaceDetermination.FIELD_TO_BE_USED, used, unit=1)
        try:
            spec = IntSpec(
                width=width,
                form=form,
                transform=self.int_chain(),
                pre_alignment=self.prealign(),
                value_padding=self.value_padding(aux if space is None else None),
                start_pointer=StartPointer(start) if start is not None else None,
                space_determinant=space,
                bit_reversal=kind,
                reversal_unit=unit,
                exhibits=self.handle(width),
            )
        except Asn1Error:
            spec = IntSpec(width=width, form=form)
        return spec, lambda: self.int_value(width, form)

    def bool_leaf(self, aux=None, start=None):
        width = self.rng.choice([1, 1, 2, 4, 8])
        kind, unit = self.reversal(width)
        try:
            top = (
                1 << width if self.chance(0.08) else self.rng.randrange(1 << width)
            )  # now and then past its space
            spec = BoolSpec(
                width=width,
                true_value=top,
                false_value=self.rng.randrange(1 << width),
                pre_alignment=self.prealign(),
                start_pointer=StartPointer(start) if start is not None else None,
                space_determinant=SpaceDeterminant(EncodingSpaceDetermination.FIELD_TO_BE_SET, aux)
                if aux
                else None,
                bit_reversal=kind,
                reversal_unit=unit,
                exhibits=self.handle(width),
            )
        except Asn1Error:
            spec = BoolSpec(width=width)
        return spec, lambda: self.rng.choice([True, False, True, 0, 1, None, "x", 7])

    def pad_leaf(self):
        padding, pattern = self.padding()
        width = self.rng.randint(0, 9)
        return PadSpec(
            width=width, padding=padding, pattern=pattern, exhibits=self.handle(width)
        ), lambda: None

    def null_leaf(self):
        padding, pattern = self.padding()
        return NullSpec(
            width=self.rng.randint(0, 5),
            padding=padding,
            pattern=pattern,
            pre_alignment=self.prealign(),
        ), lambda: None

    def bitfield_leaf(self):
        width = self.rng.choice([0, 1, 3, 8])
        return BitFieldSpec(width=width), lambda: tuple(
            self.rng.randint(0, 1) for _ in range(width or self.rng.randint(0, 6))
        )

    def selector_leaf(self):
        spec, draw = self.int_leaf()
        conditions = ()
        if self.chance(0.4):
            conditions = (
                (
                    self.rng.choice(
                        [
                            RangeCondition.BOUNDED_WITHOUT_NEGATIVES,
                            RangeCondition.UNBOUNDED_OR_NO_LOWER_BOUND,
                        ]
                    ),
                    None,
                    None,
                ),
            )
        try:
            candidates = [ConditionalIntSpec(spec=spec, conditions=conditions)]
        except Asn1Error:  # 23.7.2.7: subtract:lower-bound with no condition that gives one
            candidates = []
        if self.chance(0.5) or not candidates:
            candidates.append(ConditionalIntSpec(spec=IntSpec(width=8)))
        bounds = IntegerBounds(0, 255) if self.chance(0.6) else IntegerBounds()
        return IntSelector(encodings=tuple(candidates), bounds=bounds), lambda: self.int_value(
            8, IntForm.POSITIVE_INT
        )

    def tag_leaf(self, depth):
        inner, draw = self.leaf(depth + 1)
        width = self.rng.choice([3, 5, 8])
        try:
            handle = None
            if self.chance(0.3):
                handle = IdentificationHandle(
                    positions=tuple(range(width)), value_set=HandleValueSet.tag_any()
                )
            spec = TagSpec(
                width=width,
                number=self.rng.randrange(1 << width),
                tagged=inner,
                pre_alignment=self.prealign(),
                exhibits=handle,
            )
        except Asn1Error:
            spec = TagSpec(width=width, number=1, tagged=inner)
        return spec, draw

    def transform_leaf(self):
        """An `#INT` whose value passes through a transform that is not INT-TO-INT before it is placed."""
        r = self.rng.random()
        width = self.rng.choice([8, 12, 16])
        if r < 0.25:
            chain = TransformChain(
                (
                    IntToBits(
                        encoded_as=IntForm.TWOS_COMPLEMENT,
                        size=self.rng.choice([RESULT_SIZE_VARIABLE, 6]),
                    ),
                    BitsToInt(),
                )
            )
            return IntSpec(
                width=width, form=IntForm.TWOS_COMPLEMENT, transform=chain
            ), lambda: self.rng.randint(-40, 40)
        if r < 0.5:
            chain = TransformChain(
                (
                    IntToChars(
                        size=self.rng.choice([RESULT_SIZE_VARIABLE, 3]), plus_sign=self.chance(0.3)
                    ),
                    CharsToCompositeChar(),
                    CharToBits(encoded_as="iso10646", size=RESULT_SIZE_VARIABLE),
                    CompositeBitsToBits(),
                    BitsToInt(decoded_assuming=IntForm.POSITIVE_INT),
                )
            )
            return IntSpec(width=width + 48, transform=chain), lambda: self.rng.randint(-99, 999)
        if r < 0.75:
            chain = TransformChain(
                (IntToBool(true_is=(1, 3), false_is=(0, 2)), BoolToBool(), BoolToInt())
            )
            return IntSpec(width=1, transform=chain), lambda: self.rng.randint(0, 4)
        chain = TransformChain(
            (
                IntToBits(encoded_as=IntForm.POSITIVE_INT, size=4),
                BitsToBits(
                    source_values=((0, 0, 0, 0), (0, 0, 0, 1), (0, 0, 1, 0), (0, 0, 1, 1)),
                    result_values=((1, 1), (1, 0), (0, 1), (0, 0)),
                ),
                BitsToInt(decoded_assuming=IntForm.POSITIVE_INT),
            )
        )
        return IntSpec(width=2, transform=chain), lambda: self.rng.randint(0, 3)

    def leaf(self, depth=0, aux=None, start=None, used=None):
        r = self.rng.random()
        if r < 0.4:
            return self.int_leaf(aux, start, used)
        if r < 0.55:
            return self.bool_leaf(aux, start)
        if r < 0.6:
            return self.null_leaf()
        if r < 0.67:
            return self.bitfield_leaf()
        if r < 0.75:
            return self.selector_leaf()
        if r < 0.83 and depth < 3:
            return self.tag_leaf(depth)
        return self.transform_leaf()

    # --- strings ------------------------------------------------------------------------------------------------

    def repetition(self, element, scope_aux=None, container=None):
        """A `RepetitionSpec` over `element`, its space determined one of the ways clause 21.7 gives."""
        r = self.rng.random()
        if scope_aux is not None and r < 0.35:
            space = RepetitionSpace(
                RepetitionSpaceDetermination.FIELD_TO_BE_SET,
                scope_aux,
                unit=self.rng.choice([UNIT_REPETITIONS, UNIT_REPETITIONS, 1]),
            )
        elif r < 0.55:
            pattern = Pattern.from_bits(
                "".join(self.rng.choice("01") for _ in range(self.rng.randint(1, 4)))
            )
            space = RepetitionSpace(
                RepetitionSpaceDetermination.PATTERN, termination_pattern=pattern
            )
        elif container is not None and r < 0.65:
            space = RepetitionSpace(RepetitionSpaceDetermination.CONTAINER, container)
        else:
            space = RepetitionSpace(RepetitionSpaceDetermination.NOT_NEEDED)
        conditions = ()
        candidates = [
            ConditionalRepetitionSpec(
                element=element, space=space, pre_alignment=self.prealign(), conditions=conditions
            )
        ]
        return RepetitionSpec(encodings=tuple(candidates), bounds=SizeBounds(0, None))

    def string_leaf(self, aux=None):
        r = self.rng.random()
        if r < 0.3:
            alphabet = "abcdefgh"[: self.rng.randint(2, 8)]
            chain = TransformChain(
                (
                    CharsToCompositeChar(),
                    CharToBits(
                        encoded_as="compact",
                        alphabet=alphabet,
                        size=self.rng.choice([RESULT_SIZE_VARIABLE, RESULT_SIZE_FIXED_TO_MAX]),
                    ),
                )
            )
            element = BitFieldSpec(width=0)
            draw = lambda: "".join(
                self.rng.choice(alphabet + ("z" if self.chance(0.1) else ""))
                for _ in range(self.rng.randint(0, 5))
            )  # noqa: E731
        elif r < 0.45:
            chain = TransformChain(
                (
                    CharsToCompositeChar(),
                    CharToBits(
                        encoded_as="mapped",
                        chars=("a", "b", "c"),
                        bit_values=((0, 1), (1, 0), (1, 1)),
                    ),
                )
            )
            element = BitFieldSpec(width=2)
            draw = lambda: "".join(self.rng.choice("abcd") for _ in range(self.rng.randint(0, 4)))  # noqa: E731
        elif r < 0.6:
            chain = TransformChain((OctetsToCompositeBits(),))
            element = BitFieldSpec(width=8)
            draw = lambda: bytes(self.rng.randrange(256) for _ in range(self.rng.randint(0, 4)))  # noqa: E731
        elif r < 0.7:
            chain = TransformChain(
                (
                    OctetsToCompositeBits(),
                    CompositeBitsToOctets(),
                    OctetsToCompositeBits(),
                    CompositeBitsToBits(),
                    BitsToCompositeBits(unit=4),
                )
            )
            element = BitFieldSpec(width=4)
            draw = lambda: bytes(self.rng.randrange(256) for _ in range(self.rng.randint(0, 3)))  # noqa: E731
        elif r < 0.8:
            chain = TransformChain(
                (
                    CharsToCompositeChar(),
                    CompositeCharToChars(),
                    CharsToCompositeChar(),
                    CharToBits(encoded_as="iso10646", size=1, unit=8),
                )
            )
            element = BitFieldSpec(width=8)
            draw = lambda: "".join(
                chr(self.rng.choice([65, 66, 0xE9, 0x263A])) for _ in range(self.rng.randint(0, 3))
            )  # noqa: E731
        elif r < 0.9:
            chain = TransformChain((BitsToCompositeBits(unit=1),))
            element = IntSpec(width=1)
            draw = lambda: tuple(self.rng.randint(0, 1) for _ in range(self.rng.randint(0, 6)))  # noqa: E731
        else:
            chain = None
            if self.chance(0.5):
                element = BitFieldSpec(width=0)
                draw = lambda: tuple(
                    (self.rng.randint(0, 1),) * 2 for _ in range(self.rng.randint(0, 3))
                )  # noqa: E731
            else:
                element = IntSpec(width=4)
                draw = lambda: [self.rng.randint(0, 17) for _ in range(self.rng.randint(0, 4))]  # noqa: E731
        transform = chain
        if transform is not None and self.chance(0.1):
            transform = TransformChain(transform.transforms + (BitToBits(),))
        spec = StringSpec(
            element=element,
            repetition=self.repetition(element, aux),
            transform=transform,
            value_reversal=self.chance(0.2),
            pre_alignment=self.prealign(),
        )
        return spec, draw

    # --- structures ----------------------------------------------------------------------------------------------

    def node(self, depth, aux=None, start=None, used=None, container=None):
        if depth >= 3:
            return self.leaf(depth, aux, start, used)
        r = self.rng.random()
        if r < 0.3:
            return self.leaf(depth, aux, start, used)
        if r < 0.5:
            return self.concatenation(depth + 1)
        if r < 0.62:
            return self.alternatives(depth + 1, aux)
        if r < 0.75:
            return self.list_repetition(depth + 1, aux, container)
        if r < 0.85:
            return self.string_leaf(aux)
        return self.container(depth + 1, aux)

    def list_repetition(self, depth, aux, container):
        if self.chance(0.3):  # flags: the element carries its continuation flag
            flag = self.fresh("more")
            inner, draw = self.leaf(depth)
            element = ConcatenationSpec(
                fields={flag: AuxIntSpec(width=1), "x": inner}, order=(flag, "x")
            )
            space = RepetitionSpace(RepetitionSpaceDetermination.FLAG_TO_BE_SET, flag)
            spec = RepetitionSpec(
                encodings=(ConditionalRepetitionSpec(element=element, space=space),),
                bounds=SizeBounds(),
            )
            return spec, lambda: [{"x": draw()} for _ in range(self.rng.randint(0, 3))]
        element, draw = self.node(depth)
        return self.repetition(element, aux, container), lambda: [
            draw() for _ in range(self.rng.randint(0, 3))
        ]

    def alternatives(self, depth, aux):
        names = [self.fresh("alt") for _ in range(self.rng.randint(1, 3))]
        built = {name: self.node(depth) for name in names}
        by_tag = self.chance(0.25)
        if by_tag:  # ORDER tag (22.6.2.10): each alternative starts with a tag, numbered out of textual order
            numbers = self.rng.sample(range(16), len(names))
            built = {
                n: (TagSpec(width=4, number=numbers[k], tagged=s), d)
                for k, (n, (s, d)) in enumerate(built.items())
            }
        ordering = ComponentOrder.TAG if by_tag else ComponentOrder.TEXTUAL
        if aux is not None and self.chance(0.7):
            selection = AlternativeSelection(
                AlternativeDetermination.FIELD_TO_BE_SET,
                aux,
                ordering=ordering,
                encoder_transforms=self.int_chain() if self.chance(0.2) else None,
            )
        elif aux is not None or self.chance(0.1):
            selection = AlternativeSelection(
                AlternativeDetermination.FIELD_TO_BE_SET,
                aux or self.fresh("nowhere"),
                ordering=ordering,
            )
        else:  # its own selector, in a concatenation of its own
            inner = self.fresh("sel")
            selection = AlternativeSelection(
                AlternativeDetermination.FIELD_TO_BE_SET, inner, ordering=ordering
            )
            try:
                spec = AlternativesSpec(
                    alternatives={n: s for n, (s, _d) in built.items()}, selection=selection
                )
            except Asn1Error:
                return self.leaf(depth)
            wrapped = ConcatenationSpec(
                fields={inner: AuxIntSpec(width=4), "alt": spec}, order=(inner, "alt")
            )

            def draw_wrapped():
                name = self.rng.choice(names)
                return {
                    "alt": {name: built[name][1]()}
                    if self.chance(0.6)
                    else (name, built[name][1]())
                }

            return wrapped, draw_wrapped
        try:
            spec = AlternativesSpec(
                alternatives={n: s for n, (s, _d) in built.items()},
                selection=selection,
                order=tuple(self.rng.sample(names, len(names))) if self.chance(0.3) else (),
                pre_alignment=self.prealign(),
            )
        except Asn1Error:
            return self.leaf(depth)

        def draw():
            name = self.rng.choice(names + (["nope"] if self.chance(0.05) else []))
            chosen = built[name][1]() if name in built else 0
            if self.chance(0.05):  # two alternatives at once
                return {name: chosen, "other": 0}
            return {name: chosen} if self.chance(0.6) else (name, chosen)

        return spec, draw

    def container(self, depth, aux):
        cls = self.fresh("#Inner")
        inner, draw = self.node(depth)
        self.objects[cls] = UserEncodingObject(cls, inner, cls)
        space = (
            SpaceDeterminant(EncodingSpaceDetermination.FIELD_TO_BE_SET, aux)
            if aux is not None and self.chance(0.6)
            else None
        )
        trailer = None
        if self.chance(
            0.3
        ):  # written after the contents, inside the container, with the same value
            trailer = self.rng.choice(
                [
                    PadSpec(width=self.rng.randint(1, 5), padding=Padding.ONE),
                    BoolSpec(width=2, true_value=3),
                ]
            )
        spec = ContainerSpec(
            contained_class=cls if self.chance(0.95) else "#Missing",
            width=0,
            space_determinant=space,
            pre_alignment=self.prealign(),
            name=self.fresh("box"),
            trailer=trailer,
        )
        return spec, draw

    def concatenation(self, depth):
        fields: dict = {}
        draws: dict = {}
        padding = []
        container = self.fresh("cat") if self.chance(0.2) else ""
        last_int = None
        for _ in range(self.rng.randint(1, 5)):
            aux = start = None
            if self.chance(0.55):  # an auxiliary field a later determinant patches
                aux = self.fresh("aux")
                fields[aux] = AuxIntSpec(
                    width=self.rng.choice([3, 4, 6, 8]),
                    form=IntForm.POSITIVE_INT,
                    pre_alignment=self.prealign(),
                )
            if self.chance(0.1):
                start = self.fresh("ptr")
                fields[start] = AuxIntSpec(width=8)
            name = self.fresh("f")
            r = self.rng.random()
            if r < 0.12:
                fields[name], _ = self.pad_leaf()
                padding.append(name)
                continue
            if (
                r < 0.15
            ):  # a padding field that is no #PAD: written with None, which a #BOOL reads as false
                fields[name] = BoolSpec(width=2, true_value=3, false_value=1)
                padding.append(name)
                continue
            if r < 0.3:  # an optional component
                component, draw = self.node(depth, None, None)
                if aux is not None:
                    presence = Optionality(OptionalityDetermination.FIELD_TO_BE_SET, aux)
                elif last_int is not None and self.chance(0.4):
                    presence = Optionality(OptionalityDetermination.FIELD_TO_BE_USED, last_int)
                elif self.chance(0.8):
                    aux = self.fresh("aux")
                    fields[aux] = AuxIntSpec(width=1)
                    presence = Optionality(OptionalityDetermination.FIELD_TO_BE_SET, aux)
                else:
                    presence = (
                        Optionality(OptionalityDetermination.HANDLE)
                        if self.chance(0.5)
                        else Optionality(
                            OptionalityDetermination.FIELD_TO_BE_SET, self.fresh("never")
                        )
                    )
                try:
                    fields[name] = OptionalSpec(
                        component=component,
                        presence=presence,
                        start_pointer=StartPointer(start) if start else None,
                    )
                except Asn1Error:
                    fields[name] = component
                draws[name] = lambda d=draw: None if self.chance(0.4) else d()
                continue
            spec, draw = self.node(depth, aux, start, last_int, container or None)
            for unused in (
                aux,
                start,
            ):  # an auxiliary field nothing sets is the oracle's refusal: keep it rare
                if unused is not None and unused not in repr(spec) and self.chance(0.9):
                    del fields[unused]
            fields[name] = spec
            draws[name] = draw
            if isinstance(spec, IntSpec) and spec.transform is None:
                last_int = name
        order = tuple(fields)
        if self.chance(
            0.1
        ):  # a stated order: an auxiliary field after the field that sets it is refused
            order = tuple(self.rng.sample(list(fields), len(fields)))
        alignment = Concatenation(
            order=ComponentOrder.TEXTUAL,
            alignment=self.rng.choice(
                [ConcatenationAlignment.ALIGNED, ConcatenationAlignment.NONE]
            ),
        )
        try:
            spec = ConcatenationSpec(
                fields=fields,
                order=order,
                padding=tuple(padding),
                concatenation=alignment,
                pre_alignment=self.prealign(),
                container_name=container,
            )
        except Asn1Error:
            spec = ConcatenationSpec(fields=fields, padding=tuple(padding))

        def draw():
            value = {}
            for key, d in draws.items():
                if self.chance(0.01):
                    continue  # a component the value lacks
                value[key] = d()
            return value

        return spec, draw

    def build(self):
        """The object set, the PDU's class, its #OUTER (or None) and a value drawer."""
        root, draw = self.concatenation(0) if self.chance(0.8) else self.node(1)
        self.root = self.fresh("#Pdu")
        self.objects[self.root] = UserEncodingObject(self.root, root, self.root)
        outer = None
        if self.chance(0.92):
            padding, pattern = self.padding()
            kind, unit = self.reversal()
            outer = OuterSpec(
                boundary_bits=self.rng.choice([8, 8, 8, 16, 32, 1]),
                padding=padding,
                pattern=pattern,
                bit_reversal=kind,
                reversal_unit=unit if kind is not ReversalSpecification.NO_REVERSAL else 1,
            )
        return self.objects, self.root, outer, draw


def encodings(count: int, seed: int, values: int = 8) -> list[tuple]:
    """`count` encoding object sets, each `(objects, cls, outer, [value, ...])`."""
    rng = random.Random(seed)
    out = []
    for _ in range(count):
        gen = EcnGen(rng)
        objects, cls, outer, draw = gen.build()
        out.append((objects, cls, outer, [draw() for _ in range(values)]))
    return out

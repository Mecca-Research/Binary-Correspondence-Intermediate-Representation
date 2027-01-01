"""cgen's ECN backend: an X.692 encoding object set compiled to C (N3 of the native port audit, IF-5).

`ecn_user.encode_with_user(objects, cls, value, outer=...)` executes user-defined encodings by walking the encoding
objects at run time: each object's `write` asks, field by field, which width, which form, which transform, whether to
pre-align, which determinant to set. Every one of those answers is fixed when the object set is. **This module asks
them once, here, and writes C that only does what the answers say**: one function per encoding object the PDU's class
reaches, its structure as control flow -- the concatenation's transmission order (replacement structures and head-end
fields already laid out, `ORDER tag` already sorted), the alternatives by name, the presence of an optional, the
repetition's loop with its reference scope per element, the container's object set already chosen -- and every
property as a constant the runtime's leaf encoders read (`runtime/c/bcir_ecn.h`).

What stays at run time is what the VALUE decides: an integer's bits, an optional's presence, which alternative, how
many repetitions, the transforms' results, and the auxiliary fields set from them. The writer that keeps those -- the
reserved fields and their patches, the start positions and abstract values a REFERENCE reads, the open containers and
the claims on their ends -- is `bcir_ecn.c`, the oracle's `BitWriter` in C.

**A refusal is where the oracle's is.** Some of the oracle's errors do not depend on the value at all: an
`IntSelector` none of whose conditions hold, a concatenation whose stated order names a field it does not have, a
handle value set of `tag:any` on an object that is not a tag. The oracle raises them only when `write` reaches them,
which a value may never make it do (an optional never present), so they are generated as a refusal at the point the
oracle would raise, never as a failure to generate. A codec that failed to generate where the oracle would encode
some values would disagree with it on exactly those.

**Three boundaries, declared in `bcir_ecn.h`**: integers are 64-bit (a two's-complement field wider than 63 bits,
or a handle wider than 62, is generated as BCIR_ECN_RANGE); objects nest at most BCIR_ECN_MAX_DEPTH deep, below
Python's stack; and a value of a Python type the clause does not name for it is refused where Python's operators may
give it a meaning.

`bcir/tests/test_cgen_ecn.py` holds the generated encoders to `encode_with_user`, octet for octet and refusal for
refusal, over every encoding the oracle's own ECN suite pins, `BCIR-FrameHeader-before.ecn` among them, and values varied
from each.
"""

from __future__ import annotations

from .tags import Asn1Error
from .ecn_props import (
    AlternativeDetermination,
    ConcatenationAlignment,
    IntForm,
    JustificationSide,
    OptionalityDetermination,
    Padding,
    PatternKind,
    RepetitionSpaceDetermination,
    ReversalSpecification,
)
from .ecn_transform import (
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
from .ecn_user import (
    OUTER_CONTAINER,
    AlternativesSpec,
    AuxIntSpec,
    BitFieldSpec,
    BoolSpec,
    ConcatenationSpec,
    ConditionalRepetitionSpec,
    ContainerSpec,
    EncodingSpaceDetermination,
    IntSelector,
    IntSpec,
    NullSpec,
    OptionalSpec,
    PadSpec,
    RepetitionSpec,
    StringSpec,
    TagSpec,
    UnusedBitsDetermination,
    _exhibited,
)

_INT64 = (-(1 << 63), (1 << 63) - 1)
_OPS = {
    IntOp.INCREMENT: "BCIR_ECN_OP_INCREMENT",
    IntOp.DECREMENT: "BCIR_ECN_OP_DECREMENT",
    IntOp.MULTIPLY: "BCIR_ECN_OP_MULTIPLY",
    IntOp.DIVIDE: "BCIR_ECN_OP_DIVIDE",
    IntOp.NEGATE: "BCIR_ECN_OP_NEGATE",
    IntOp.MODULO: "BCIR_ECN_OP_MODULO",
    IntOp.SUBTRACT_LOWER_BOUND: "BCIR_ECN_OP_SUBTRACT",
}
_REVERSALS = {
    ReversalSpecification.NO_REVERSAL: "BCIR_ECN_REV_NONE",
    ReversalSpecification.REVERSE_BITS_IN_UNITS: "BCIR_ECN_REV_BITS_IN_UNITS",
    ReversalSpecification.REVERSE_HALF_UNITS: "BCIR_ECN_REV_HALF_UNITS",
    ReversalSpecification.REVERSE_BITS_IN_HALF_UNITS: "BCIR_ECN_REV_BITS_IN_HALF_UNITS",
}
_PADDINGS = {
    Padding.ZERO: "BCIR_ECN_PAD_ZERO",
    Padding.ONE: "BCIR_ECN_PAD_ONE",
    Padding.PATTERN: "BCIR_ECN_PAD_PATTERN",
    Padding.ENCODER_OPTION: "BCIR_ECN_PAD_OPTION",
}


def _form(form) -> str:
    return "BCIR_ECN_FORM_TWOS" if form is IntForm.TWOS_COMPLEMENT else "BCIR_ECN_FORM_POSITIVE"


def _c_string(text: str) -> str:
    out = []
    for octet in text.encode("utf-8", "surrogatepass"):
        out.append(
            chr(octet) if 0x20 <= octet < 0x7F and chr(octet) not in '"\\?' else f"\\{octet:03o}"
        )
    return '"' + "".join(out) + '"'


def _int64(value) -> bool:
    return isinstance(value, int) and _INT64[0] <= value <= _INT64[1]


class _Generator:
    def __init__(self, prefix: str) -> None:
        self.prefix = prefix
        self.names: dict[str, int] = {OUTER_CONTAINER: 0}
        self.consts: list[str] = []
        self._const_keys: dict[str, str] = {}
        self.functions: list[str] = []
        self.declared: list[str] = []
        self._funcs: dict[tuple, str] = {}
        self._pending: list[tuple] = []
        self._alive: list = []  # every object set a key was taken from, so no id is reused
        self.root_spec = None
        self._root_line = ""

    # --- names and constants -------------------------------------------------------------------------------------

    def name(self, text: str) -> int:
        if text not in self.names:
            self.names[text] = len(self.names)
        return self.names[text]

    def const(self, ctype: str, body: str, *, array: bool = False) -> str:
        """A `static const` of `ctype`, once per distinct initializer; its name."""
        key = f"{ctype}|{array}|{body}"
        found = self._const_keys.get(key)
        if found:
            return found
        label = f"{self.prefix}_k{len(self._const_keys)}"
        self._const_keys[key] = label
        self.consts.append(f"static const {ctype} {label}{'[]' if array else ''} = {body};")
        return label

    def used_consts(self) -> list[str]:
        """The constants a function reads, directly or through another constant: a write the oracle refuses before
        it reaches a property leaves that property's constant unread, and C warns of it."""
        import re

        label = re.compile(rf"\b{self.prefix}_k\d+\b")
        defined = {label.search(text.split("=", 1)[0]).group(0): text for text in self.consts}
        live: set[str] = set()
        pending = [m for body in self.functions + [self._root_line] for m in label.findall(body)]
        while pending:
            name = pending.pop()
            if name in live or name not in defined:
                continue
            live.add(name)
            pending += label.findall(defined[name].split("=", 1)[1])
        return [text for name, text in defined.items() if name in live]

    def bits(self, bits) -> str:
        """A `bcir_ecn_bits` initializer for a bitstring constant."""
        bits = [1 if b else 0 for b in bits]
        if not bits:
            return "{NULL, 0}"
        array = self.const("uint8_t", "{" + ", ".join(map(str, bits)) + "}", array=True)
        return f"{{{array}, {len(bits)}}}"

    def pad(self, padding, pattern) -> str:
        fillable = (
            pattern is not None
            and pattern.kind not in (PatternKind.ANY_OF_LENGTH, PatternKind.DIFFERENT_ANY)
            and not pattern.is_null()
            and bool(pattern.bits)
        )
        bits = self.bits(pattern.bits) if fillable else "{NULL, 0}"
        return f"{{{_PADDINGS[padding]}, {1 if fillable else 0}, {bits}}}"

    def prealign(self, pre) -> str:
        if pre is None:
            return "NULL"
        return "&" + self.const(
            "bcir_ecn_prealign", f"{{{pre.unit}u, {self.pad(pre.padding, pre.pattern)}}}"
        )

    def reversal(self, kind, unit) -> str:
        try:
            kind.check_unit(unit)
            ok = 1
        except Exception:  # noqa: BLE001 -- the oracle raises it where `apply` runs: a refusal there
            ok = 0
        return f"{{{_REVERSALS[kind]}, {max(0, int(unit))}u, {ok}}}"

    def transform(self, t) -> str:
        """One `bcir_ecn_transform` initializer."""
        f = dict(
            kind="BCIR_ECN_T_UNKNOWN",
            op="0",
            form="0",
            flag="0",
            flag2="0",
            unit="0",
            operand="0",
            width="-1",
            reversible="1",
            true_is="NULL",
            n_true="0",
            false_is="NULL",
            n_false="0",
            chars="NULL",
            n_chars="0",
            from_="NULL",
            to="NULL",
            n_bits="0",
            zero="{NULL, 0}",
            one="{NULL, 0}",
            zero_ok="0",
            one_ok="0",
        )

        def width(w):
            return "-1" if w is None else str(int(w))

        def ints(values):
            kept = [v for v in values if _int64(v) and not isinstance(v, bool)] + [
                int(v) for v in values if isinstance(v, bool)
            ]
            if not kept:
                return "NULL", "0"
            return self.const(
                "int64_t", "{" + ", ".join(f"INT64_C({v})" for v in kept) + "}", array=True
            ), str(len(kept))

        def chars(values):
            points = [ord(c) if isinstance(c, str) and len(c) == 1 else 0xFFFFFFFF for c in values]
            if not points:
                return "NULL", "0"
            return self.const(
                "uint32_t", "{" + ", ".join(f"{p}u" for p in points) + "}", array=True
            ), str(len(points))

        def bitlist(values):
            if not values:
                return "NULL"
            return self.const(
                "bcir_ecn_bits", "{" + ", ".join(self.bits(v) for v in values) + "}", array=True
            )

        if isinstance(t, IntToInt):
            f.update(kind="BCIR_ECN_T_INT_TO_INT", op=_OPS[t.op], operand=f"INT64_C({t.operand})")
            if not _int64(t.operand):
                f.update(kind="BCIR_ECN_T_UNKNOWN")
        elif isinstance(t, IntToBits):
            f.update(
                kind="BCIR_ECN_T_INT_TO_BITS", form=_form(t.encoded_as), width=width(t.width())
            )
        elif isinstance(t, BoolToBool):
            f.update(kind="BCIR_ECN_T_BOOL_TO_BOOL")
        elif isinstance(t, BoolToInt):
            f.update(kind="BCIR_ECN_T_BOOL_TO_INT", flag="1" if t.true_zero else "0")
        elif isinstance(t, IntToBool):
            true_is, n_true = ints(t.true_is or ())
            false_is, n_false = ints(t.false_is or ())
            given = (1 if t.true_is is not None else 0) | (2 if t.false_is is not None else 0)
            f.update(
                kind="BCIR_ECN_T_INT_TO_BOOL",
                flag="1" if t.zero_true else "0",
                flag2=str(given),
                true_is=true_is,
                n_true=n_true,
                false_is=false_is,
                n_false=n_false,
                reversible="1" if t.reversible_one(None) else "0",
            )
        elif isinstance(t, IntToChars):
            f.update(
                kind="BCIR_ECN_T_INT_TO_CHARS",
                flag="1" if t.plus_sign else "0",
                flag2="1" if t.pad_with_spaces else "0",
                width=width(t.width()),
            )
        elif isinstance(t, BitsToInt):
            f.update(kind="BCIR_ECN_T_BITS_TO_INT", form=_form(t.decoded_assuming), reversible="0")
        elif isinstance(t, CharToBits):
            f.update(
                kind="BCIR_ECN_T_CHAR_TO_BITS", reversible="1" if t.reversible_one(None) else "0"
            )
            if t.encoded_as == "mapped":
                c, n = chars(t.chars)
                f.update(
                    op="BCIR_ECN_CHARS_MAPPED",
                    chars=c,
                    n_chars=n,
                    from_=bitlist(t.bit_values),
                    n_bits=str(len(t.bit_values)),
                )
            elif t.encoded_as == "compact":
                order = sorted(set(t.alphabet))
                c, n = chars(order)
                f.update(
                    op="BCIR_ECN_CHARS_COMPACT",
                    chars=c,
                    n_chars=n,
                    width=width(t._nested(len(order) - 1).width()),
                )
            else:
                high = max(ord(ch) for ch in t.alphabet) if t.alphabet else 32767
                f.update(op="BCIR_ECN_CHARS_ISO10646", width=width(t._nested(high).width()))
        elif isinstance(t, BitsToChar):
            f.update(kind="BCIR_ECN_T_BITS_TO_CHAR")
            if t.decoded_assuming == "mapped":
                c, n = chars(t.chars)
                f.update(
                    op="BCIR_ECN_CHARS_MAPPED",
                    chars=c,
                    n_chars=n,
                    from_=bitlist(t.bit_values),
                    n_bits=str(len(t.bit_values)),
                )
            else:
                f.update(op="BCIR_ECN_CHARS_ISO10646")
        elif isinstance(t, BitToBits):

            def sequence(pattern):
                try:
                    return self.bits(pattern.bit_sequence()), "1"
                except Exception:  # noqa: BLE001 -- `bit_sequence` raises where `apply_one` reads it
                    return "{NULL, 0}", "0"

            zero, zero_ok = sequence(t.zero_pattern)
            one, one_ok = sequence(t.one_pattern)
            f.update(
                kind="BCIR_ECN_T_BIT_TO_BITS", zero=zero, zero_ok=zero_ok, one=one, one_ok=one_ok
            )
        elif isinstance(t, BitsToBits):
            f.update(
                kind="BCIR_ECN_T_BITS_TO_BITS",
                from_=bitlist(t.source_values),
                to=bitlist(t.result_values),
                n_bits=str(len(t.source_values)),
                reversible="1" if t.reversible_one(None) else "0",
            )
        elif isinstance(t, CharsToCompositeChar):
            f.update(kind="BCIR_ECN_T_CHARS_TO_COMPOSITE")
        elif isinstance(t, BitsToCompositeBits):
            f.update(kind="BCIR_ECN_T_BITS_TO_COMPOSITE", unit=str(int(t.unit)))
        elif isinstance(t, OctetsToCompositeBits):
            f.update(kind="BCIR_ECN_T_OCTETS_TO_COMPOSITE")
        elif isinstance(t, CompositeCharToChars):
            f.update(kind="BCIR_ECN_T_COMPOSITE_TO_CHARS")
        elif isinstance(t, CompositeBitsToBits):
            f.update(kind="BCIR_ECN_T_COMPOSITE_TO_BITS")
        elif isinstance(t, CompositeBitsToOctets):
            f.update(kind="BCIR_ECN_T_COMPOSITE_TO_OCTETS")
        order = (
            "kind",
            "op",
            "form",
            "flag",
            "flag2",
            "unit",
            "operand",
            "width",
            "reversible",
            "true_is",
            "n_true",
            "false_is",
            "n_false",
            "chars",
            "n_chars",
            "from_",
            "to",
            "n_bits",
            "zero",
            "one",
            "zero_ok",
            "one_ok",
        )
        return "{" + ", ".join(f[k] for k in order) + "}"

    def chain(self, chain) -> str:
        if chain is None:
            return "NULL"
        steps = chain.transforms if isinstance(chain, TransformChain) else (chain,)
        if not steps:
            return "&" + self.const("bcir_ecn_chain", "{NULL, 0}")
        array = self.const(
            "bcir_ecn_transform",
            "{" + ", ".join(self.transform(t) for t in steps) + "}",
            array=True,
        )
        return "&" + self.const("bcir_ecn_chain", f"{{{array}, {len(steps)}}}")

    def start_pointer(self, sp) -> str:
        if sp is None:
            return "NULL"
        body = f"{{{self.name(sp.reference)}u, {sp.unit}u, {self.chain(sp.encoder_transforms)}}}"
        return "&" + self.const("bcir_ecn_start_pointer", body)

    def space(self, sd) -> str:
        if sd is None:
            return "NULL"
        det = {
            EncodingSpaceDetermination.FIELD_TO_BE_SET: "BCIR_ECN_DET_SET",
            EncodingSpaceDetermination.FIELD_TO_BE_USED: "BCIR_ECN_DET_USED",
            EncodingSpaceDetermination.CONTAINER: "BCIR_ECN_DET_CONTAINER",
        }[sd.determination]
        body = (
            f"{{{det}, {self.name(sd.reference)}u, {sd.unit}u, {self.chain(sd.encoder_transforms)}, "
            f"{self.chain(sd.decoder_transforms)}}}"
        )
        return "&" + self.const("bcir_ecn_space_det", body)

    def value_padding(self, vp) -> str:
        if vp is None:
            return "NULL"
        unused = "NULL"
        if vp.unused_bits is not None:
            u = vp.unused_bits
            det = {
                UnusedBitsDetermination.FIELD_TO_BE_SET: "BCIR_ECN_DET_SET",
                UnusedBitsDetermination.FIELD_TO_BE_USED: "BCIR_ECN_DET_USED",
                UnusedBitsDetermination.NOT_NEEDED: "BCIR_ECN_DET_NONE",
            }[u.determination]
            ref = self.name(u.reference) if u.reference else 0
            unused = "&" + self.const(
                "bcir_ecn_unused",
                f"{{{det}, {ref}u, {self.chain(u.encoder_transforms)}, {self.chain(u.decoder_transforms)}}}",
            )
        right = 1 if vp.justification.side is JustificationSide.RIGHT else 0
        body = (
            f"{{{right}u, {vp.justification.offset}u, {self.pad(vp.pre_padding, vp.pre_pattern)}, "
            f"{self.pad(vp.post_padding, vp.post_pattern)}, {unused}}}"
        )
        return "&" + self.const("bcir_ecn_value_pad", body)

    def handle(self, spec) -> str:
        """`_exhibit(spec, ...)`'s handle, resolved as `_exhibited` resolves it and checked as `check` checks it."""
        if getattr(spec, "exhibits", None) is None:
            return "{BCIR_ECN_HANDLE_NONE, NULL, 0, NULL, 0}"
        try:
            handle = _exhibited(spec)
            width = handle.width
            ranges = handle.value_set.ranges_over(width)
        except Exception:  # noqa: BLE001 -- the oracle raises when `write` reaches the handle
            return "{BCIR_ECN_HANDLE_REFUSE, NULL, 0, NULL, 0}"
        if width > 62:
            return "{BCIR_ECN_HANDLE_RANGE, NULL, 0, NULL, 0}"
        positions = self.const(
            "uint32_t", "{" + ", ".join(f"{p}u" for p in handle.ordered()) + "}", array=True
        )
        if ranges:
            pairs = self.const(
                "int64_t",
                "{" + ", ".join(f"INT64_C({x})" for pair in ranges for x in pair) + "}",
                array=True,
            )
        else:
            pairs = "NULL"
        return f"{{BCIR_ECN_HANDLE_CHECK, {positions}, {len(handle.ordered())}, {pairs}, {len(ranges)}}}"

    def int_desc(self, spec, *, number_only: bool = False) -> str | None:
        """An `IntSpec` as a `bcir_ecn_int`; None where the field is past the 64-bit model."""
        if spec.form is IntForm.TWOS_COMPLEMENT and spec.width > 63:
            return None
        handle = "{BCIR_ECN_HANDLE_NONE, NULL, 0, NULL, 0}" if number_only else self.handle(spec)
        body = (
            f"{{{spec.width}u, {_form(spec.form)}, {self.chain(spec.transform)}, {self.prealign(spec.pre_alignment)}, "
            f"{self.value_padding(spec.value_padding)}, {self.start_pointer(spec.start_pointer)}, "
            f"{self.space(spec.space_determinant)}, {self.reversal(spec.bit_reversal, spec.reversal_unit)}, {handle}}}"
        )
        return "&" + self.const("bcir_ecn_int", body)

    # --- the functions -------------------------------------------------------------------------------------------

    def function(self, spec, objects) -> str:
        """The C function writing `spec` under the object set `objects` (the containing type's)."""
        # an object set by what it holds, not by the dict: `ContainedType.combined()` builds a new one each time
        self._alive.append(objects)
        key = (id(spec), tuple(sorted((id(c), id(o)) for c, o in objects.items())))
        name = self._funcs.get(key)
        if name is None:
            name = f"{self.prefix}_w{len(self._funcs)}"
            self._funcs[key] = name
            self.declared.append(
                f"static bcir_ecn_status {name}(bcir_ecn_writer *w, const bcir_ecn_value *v);"
            )
            self._pending.append((spec, objects, name))
        return name

    def drain(self) -> None:
        while self._pending:
            spec, objects, name = self._pending.pop(0)
            body = self.body(spec, objects)
            self.functions.append(
                f"static bcir_ecn_status {name}(bcir_ecn_writer *w, const bcir_ecn_value *v) {{\n"
                f"  BCIR_ECN_TRY(bcir_ecn_enter(w));\n"
                f"  size_t mark_ = w->scratch_used;\n"
                f"  (void)v;\n"
                + "".join(f"  {line}\n" for line in body)
                + "  w->scratch_used = mark_;\n  bcir_ecn_leave(w);\n  return BCIR_ECN_OK;\n}"
            )

    def call(self, spec, objects, value: str) -> list[str]:
        """Lines writing `spec` with the C value `value`: a call, or the refusal where `spec` cannot `write`."""
        if not hasattr(spec, "write"):
            return [
                "return bcir_ecn_refuse(w, BCIR_ECN_WHY_STATIC); /* an object with no `write` */"
            ]
        return [f"BCIR_ECN_TRY({self.function(spec, objects)}(w, {value}));"]

    def body(self, spec, objects) -> list[str]:
        refuse = ["return bcir_ecn_refuse(w, BCIR_ECN_WHY_STATIC);"]
        if isinstance(spec, IntSpec):
            desc = self.int_desc(spec)
            return (
                [f"BCIR_ECN_TRY(bcir_ecn_write_int(w, {desc}, v));"]
                if desc
                else ["return BCIR_ECN_RANGE;"]
            )
        if isinstance(spec, BoolSpec):
            body = (
                f"{{{spec.width}u, INT64_C({spec.true_value}), INT64_C({spec.false_value}), "
                f"{self.prealign(spec.pre_alignment)}, {self.start_pointer(spec.start_pointer)}, "
                f"{self.space(spec.space_determinant)}, {self.reversal(spec.bit_reversal, spec.reversal_unit)}, "
                f"{self.handle(spec)}}}"
            )
            if not (_int64(spec.true_value) and _int64(spec.false_value)):
                return ["return BCIR_ECN_RANGE;"]
            return [
                f"BCIR_ECN_TRY(bcir_ecn_write_bool(w, &{self.const('bcir_ecn_bool', body)}, v));"
            ]
        if isinstance(spec, IntSelector):
            try:
                chosen = spec.select()
            except Exception:  # noqa: BLE001 -- 23.6.3.1: no condition holds; raised when written
                return refuse
            return self.call(chosen, objects, "v")
        if isinstance(spec, PadSpec):
            pad = self.const("bcir_ecn_pad", self.pad(spec.padding, spec.pattern))
            handle = self.const("bcir_ecn_handle", self.handle(spec))
            return [
                "size_t hs_ = w->len; (void)hs_;",
                f"BCIR_ECN_TRY(bcir_ecn_pad_bits(w, &{pad}, INT64_C({spec.width})));",
                f"BCIR_ECN_TRY(bcir_ecn_exhibit(w, &{handle}, hs_));",
            ]
        if isinstance(spec, NullSpec):
            pad = self.const("bcir_ecn_pad", self.pad(spec.padding, spec.pattern))
            handle = self.const("bcir_ecn_handle", self.handle(spec))
            return [
                f"BCIR_ECN_TRY(bcir_ecn_prealign_apply(w, {self.prealign(spec.pre_alignment)}));",
                "size_t hs_ = w->len; (void)hs_;",
                f"BCIR_ECN_TRY(bcir_ecn_start_record(w, {self.start_pointer(spec.start_pointer)}));",
                f"BCIR_ECN_TRY(bcir_ecn_pad_bits(w, &{pad}, INT64_C({spec.width})));",
                f"BCIR_ECN_TRY(bcir_ecn_exhibit(w, &{handle}, hs_));",
            ]
        if isinstance(spec, BitFieldSpec):
            return [f"BCIR_ECN_TRY(bcir_ecn_write_bitfield(w, {spec.width}u, v));"]
        if isinstance(spec, TagSpec):
            inner = IntSpec(width=spec.width, form=spec.form, value_padding=spec.value_padding)
            desc = self.int_desc(inner, number_only=True)
            handle = self.const("bcir_ecn_handle", self.handle(spec))
            if desc is None or not _int64(spec.number):
                return ["return BCIR_ECN_RANGE;"]
            lines = [
                f"BCIR_ECN_TRY(bcir_ecn_prealign_apply(w, {self.prealign(spec.pre_alignment)}));",
                "size_t hs_ = w->len; (void)hs_;",
                f"BCIR_ECN_TRY(bcir_ecn_write_int_number(w, {desc}, INT64_C({spec.number})));",
            ]
            if spec.tagged is not None:
                lines += self.call(spec.tagged, objects, "v")
            return lines + [f"BCIR_ECN_TRY(bcir_ecn_exhibit(w, &{handle}, hs_));"]
        if isinstance(spec, ConcatenationSpec):
            return self.concatenation(spec, objects)
        if isinstance(spec, OptionalSpec):
            return self.optional(spec, objects)
        if isinstance(spec, AlternativesSpec):
            return self.alternatives(spec, objects)
        if isinstance(spec, RepetitionSpec):
            try:
                chosen = spec.select()
            except Exception:  # noqa: BLE001 -- 23.13.3.1: raised when written
                return refuse
            return self.call(chosen, objects, "v")
        if isinstance(spec, ConditionalRepetitionSpec):
            return self.repetition(spec, objects)
        if isinstance(spec, StringSpec):
            return self.string(spec, objects)
        if isinstance(spec, ContainerSpec):
            return self.container(spec, objects)
        return refuse  # an object whose `write` this backend does not know: never silently skipped

    def concatenation(self, spec, objects) -> list[str]:
        try:
            ordered = spec._ordered()
        except Exception:  # noqa: BLE001 -- the transmission order is decided in `write`
            return ["return bcir_ecn_refuse(w, BCIR_ECN_WHY_STATIC);"]
        group = spec.concatenation
        aligned = group is None or group.alignment is ConcatenationAlignment.ALIGNED
        pre = self.prealign(spec.pre_alignment)
        handle = self.const("bcir_ecn_handle", self.handle(spec))
        lines = [
            f"BCIR_ECN_TRY(bcir_ecn_prealign_apply(w, {pre}));",
            "size_t hs_ = w->len; (void)hs_;",
        ]
        is_pdu = 1 if spec is self.root_spec else 0
        if spec.container_name:
            lines.append(
                f"BCIR_ECN_TRY(bcir_ecn_open_container(w, {self.name(spec.container_name)}u, 0, {is_pdu}));"
            )
        for field_name, field in ordered:
            lines.append(f"{{ /* {field_name.replace('*/', '* /')} */")
            inner: list[str] = []
            if aligned and spec.pre_alignment is not None:
                inner.append(f"BCIR_ECN_TRY(bcir_ecn_prealign_apply(w, {pre}));")
            nid = self.name(field_name)
            if isinstance(field, AuxIntSpec):
                if field.form is IntForm.TWOS_COMPLEMENT and field.width > 63:
                    inner.append("return BCIR_ECN_RANGE;")
                else:
                    inner += [
                        f"BCIR_ECN_TRY(bcir_ecn_prealign_apply(w, {self.prealign(field.pre_alignment)}));",
                        f"BCIR_ECN_TRY(bcir_ecn_mark_start(w, {nid}u));",
                        f"BCIR_ECN_TRY(bcir_ecn_reserve(w, {nid}u, {field.width}u, {_form(field.form)}));",
                    ]
            elif field_name in spec.padding:
                inner.append(f"BCIR_ECN_TRY(bcir_ecn_mark_start(w, {nid}u));")
                inner += self.call(field, objects, f"&{self.prefix}_none")
            elif isinstance(field, OptionalSpec):
                inner += [
                    "int is_dict_;",
                    f"const bcir_ecn_value *f_ = bcir_ecn_get(v, {_c_string(field_name)}, &is_dict_);",
                    "if (!is_dict_) return bcir_ecn_refuse(w, BCIR_ECN_WHY_TYPE); /* `value.get`: AttributeError */",
                    f"BCIR_ECN_TRY(bcir_ecn_mark_start(w, {nid}u));",
                ]
                inner += self.call(field, objects, f"f_ ? f_ : &{self.prefix}_none")
            else:
                inner += [
                    "int is_dict_;",
                    f"const bcir_ecn_value *f_ = bcir_ecn_get(v, {_c_string(field_name)}, &is_dict_);",
                    "if (!f_) return bcir_ecn_refuse(w, BCIR_ECN_WHY_ABSENT);",
                    f"BCIR_ECN_TRY(bcir_ecn_mark_start(w, {nid}u));",
                    f"BCIR_ECN_TRY(bcir_ecn_record_value(w, {nid}u, f_));",
                ]
                inner += self.call(field, objects, "f_")
            lines += ["  " + line for line in inner] + ["}"]
        if spec.container_name:
            lines.append(
                f"BCIR_ECN_TRY(bcir_ecn_close_container(w, {self.name(spec.container_name)}u, NULL));"
            )
        return lines + [f"BCIR_ECN_TRY(bcir_ecn_exhibit(w, &{handle}, hs_));"]

    def optional(self, spec, objects) -> list[str]:
        p = spec.presence
        det = {
            OptionalityDetermination.FIELD_TO_BE_SET: "BCIR_ECN_DET_SET",
            OptionalityDetermination.FIELD_TO_BE_USED: "BCIR_ECN_DET_USED",
            OptionalityDetermination.CONTAINER: "BCIR_ECN_DET_CONTAINER",
        }.get(p.determination, "BCIR_ECN_DET_NONE")
        ref = self.name(p.reference) if p.reference else 0
        presence = (
            f"{det}, {ref}u, {self.chain(p.encoder_transforms)}, {self.chain(p.decoder_transforms)}"
        )
        handle = self.const("bcir_ecn_handle", self.handle(spec))
        absent = []
        if p.determination is OptionalityDetermination.POINTER:
            absent.append(
                f"  BCIR_ECN_TRY(bcir_ecn_patch_int(w, {self.name(spec.start_pointer.reference)}u, 0));"
            )
        lines = (
            ["if (v->kind == BCIR_ECN_V_NONE) {"]
            + absent
            + [
                f"  BCIR_ECN_TRY(bcir_ecn_presence(w, {presence}, 0));",
                "  w->scratch_used = mark_;",
                "  bcir_ecn_leave(w);",
                "  return BCIR_ECN_OK;",
                "}",
                f"BCIR_ECN_TRY(bcir_ecn_prealign_apply(w, {self.prealign(spec.pre_alignment)}));",
                "size_t hs_ = w->len; (void)hs_;",
                f"BCIR_ECN_TRY(bcir_ecn_start_record(w, {self.start_pointer(spec.start_pointer)}));",
            ]
        )
        lines += self.call(spec.component, objects, "v")
        return lines + [
            f"BCIR_ECN_TRY(bcir_ecn_presence(w, {presence}, 1));",
            f"BCIR_ECN_TRY(bcir_ecn_exhibit(w, &{handle}, hs_));",
        ]

    def alternatives(self, spec, objects) -> list[str]:
        s = spec.selection
        try:
            order = spec.ordering()
        except Exception:  # noqa: BLE001 -- `index_of` decides it in `write`
            return [
                "const bcir_ecn_value *name_, *chosen_;",
                "BCIR_ECN_TRY(bcir_ecn_alternative(w, v, &name_, &chosen_));",
                "return bcir_ecn_refuse(w, BCIR_ECN_WHY_STATIC);",
            ]
        det = {
            AlternativeDetermination.FIELD_TO_BE_SET: "BCIR_ECN_DET_SET",
            AlternativeDetermination.FIELD_TO_BE_USED: "BCIR_ECN_DET_USED",
        }.get(s.determination, "BCIR_ECN_DET_NONE")
        ref = self.name(s.reference) if s.reference else 0
        selection = (
            f"{det}, {ref}u, {self.chain(s.encoder_transforms)}, {self.chain(s.decoder_transforms)}"
        )
        handle = self.const("bcir_ecn_handle", self.handle(spec))
        lines = [
            "const bcir_ecn_value *name_, *chosen_;",
            "BCIR_ECN_TRY(bcir_ecn_alternative(w, v, &name_, &chosen_));",
            "int64_t index_ = -1;",
        ]
        for index, alt in enumerate(order):
            lines.append(
                f"{'if' if index == 0 else 'else if'} (bcir_ecn_str_is(name_, {_c_string(alt)})) index_ = {index};"
            )
        lines += [
            "if (index_ < 0) return bcir_ecn_refuse(w, BCIR_ECN_WHY_ALTERNATIVE);",
            f"BCIR_ECN_TRY(bcir_ecn_prealign_apply(w, {self.prealign(spec.pre_alignment)}));",
            "size_t hs_ = w->len; (void)hs_;",
            f"BCIR_ECN_TRY(bcir_ecn_start_record(w, {self.start_pointer(spec.start_pointer)}));",
            "switch (index_) {",
        ]
        for index, alt in enumerate(order):
            lines.append(f"  case {index}: {{")
            lines += [
                "    " + line for line in self.call(spec.alternatives[alt], objects, "chosen_")
            ]
            lines += ["    break;", "  }"]
        lines += [
            "  default: break;",
            "}",
            f"BCIR_ECN_TRY(bcir_ecn_selection(w, {selection}, index_));",
            f"BCIR_ECN_TRY(bcir_ecn_exhibit(w, &{handle}, hs_));",
        ]
        return lines

    def repetition(self, spec, objects) -> list[str]:
        space = spec.space
        det = space.determination
        flagged = det in (
            RepetitionSpaceDetermination.FLAG_TO_BE_SET,
            RepetitionSpaceDetermination.FLAG_TO_BE_USED,
        )
        record_det = {
            RepetitionSpaceDetermination.FIELD_TO_BE_SET: "BCIR_ECN_DET_SET",
            RepetitionSpaceDetermination.FIELD_TO_BE_USED: "BCIR_ECN_DET_USED",
            RepetitionSpaceDetermination.CONTAINER: "BCIR_ECN_DET_CONTAINER",
        }.get(det, "BCIR_ECN_DET_NONE")
        ref = self.name(space.reference) if space.reference else 0
        enc, dec = self.chain(space.encoder_transforms), self.chain(space.decoder_transforms)
        lines = [
            f"BCIR_ECN_TRY(bcir_ecn_prealign_apply(w, {self.prealign(spec.pre_alignment)}));",
            "size_t start_ = w->len;",
        ]
        if spec.container_name:
            locatable = 0 if det is RepetitionSpaceDetermination.CONTAINER else 1
            lines.append(
                f"BCIR_ECN_TRY(bcir_ecn_open_container(w, {self.name(spec.container_name)}u, {locatable}, 0));"
            )
        lines += [
            "bcir_ecn_value *items_;",
            "size_t n_;",
            "BCIR_ECN_TRY(bcir_ecn_iterate(w, v, &items_, &n_)); /* `enumerate(values)` */",
            "for (size_t k_ = 0; k_ < n_; ++k_) {",
        ]
        element = self.call(spec.element, objects, "&items_[k_]")
        if not flagged:
            lines += ["  " + line for line in element]
        else:
            flag_det = (
                "BCIR_ECN_DET_SET"
                if det is RepetitionSpaceDetermination.FLAG_TO_BE_SET
                else "BCIR_ECN_DET_USED"
            )
            lines += [
                "  bcir_ecn_name *saved_;",
                "  BCIR_ECN_TRY(bcir_ecn_push_scope(w, &saved_));",
            ]
            lines += ["  " + line for line in element]
            lines += [
                f"  BCIR_ECN_TRY(bcir_ecn_repetition_flag(w, {flag_det}, {ref}u, {enc}, {dec}, k_ + 1 < n_));",
                "  BCIR_ECN_TRY(bcir_ecn_pop_scope(w, saved_));",
            ]
        lines.append("}")
        if det is RepetitionSpaceDetermination.PATTERN:  # `terminate`
            try:
                bits = space.termination_pattern.bit_sequence()
                lines += [f"BCIR_ECN_TRY(bcir_ecn_put_bit(w, {b}));" for b in bits]
            except Exception:  # noqa: BLE001 -- raised when written
                lines.append("return bcir_ecn_refuse(w, BCIR_ECN_WHY_PATTERN);")
        if spec.container_name:
            lines.append(
                f"BCIR_ECN_TRY(bcir_ecn_close_container(w, {self.name(spec.container_name)}u, NULL));"
            )
        lines.append(
            f"BCIR_ECN_TRY(bcir_ecn_repetition_record(w, {record_det}, {ref}u, {int(space.unit)}u, {enc}, {dec}, n_, "
            f"w->len - start_));"
        )
        return lines

    def string(self, spec, objects) -> list[str]:
        handle = self.const("bcir_ecn_handle", self.handle(spec))
        lines = [
            f"BCIR_ECN_TRY(bcir_ecn_prealign_apply(w, {self.prealign(spec.pre_alignment)}));",
            "size_t hs_ = w->len; (void)hs_;",
            f"BCIR_ECN_TRY(bcir_ecn_start_record(w, {self.start_pointer(spec.start_pointer)}));",
            "const bcir_ecn_value *t_;",
            f"BCIR_ECN_TRY(bcir_ecn_transform_apply(w, {self.chain(spec.transform)}, v, &t_));",
            "bcir_ecn_value *items_;",
            "size_t n_;",
            "BCIR_ECN_TRY(bcir_ecn_elements(w, t_, &items_, &n_));",
        ]
        if spec.value_reversal:
            lines.append(
                "for (size_t k_ = 0; k_ < n_ / 2; ++k_) { bcir_ecn_value x_ = items_[k_]; "
                "items_[k_] = items_[n_ - 1 - k_]; items_[n_ - 1 - k_] = x_; }"
            )
        lines += [
            "bcir_ecn_value list_ = {0};",
            "list_.kind = BCIR_ECN_V_LIST;",
            "list_.items = items_;",
            "list_.n = n_;",
        ]
        lines += self.call(spec.repetition, objects, "&list_")
        return lines + [f"BCIR_ECN_TRY(bcir_ecn_exhibit(w, &{handle}, hs_));"]

    def container(self, spec, objects) -> list[str]:
        handle = self.const("bcir_ecn_handle", self.handle(spec))
        inner_objects = spec.objects_for(objects)
        obj = inner_objects.get(spec.contained_class)
        lines = [
            f"BCIR_ECN_TRY(bcir_ecn_prealign_apply(w, {self.prealign(spec.pre_alignment)}));",
            "size_t hs_ = w->len; (void)hs_;",
            f"BCIR_ECN_TRY(bcir_ecn_start_record(w, {self.start_pointer(spec.start_pointer)}));",
        ]
        if obj is None:  # 9.5.1: the set 22.11.2 selected has no object for the contained class
            return lines + ["return bcir_ecn_refuse(w, BCIR_ECN_WHY_STATIC);"]
        nid = self.name(spec.name)
        locatable = 1 if (spec.space_determinant is not None or spec.width) else 0
        is_pdu = 1 if spec is self.root_spec else 0
        lines += [
            f"BCIR_ECN_TRY(bcir_ecn_open_container(w, {nid}u, {locatable}, {is_pdu}));",
            "bcir_ecn_name *saved_;",
            "BCIR_ECN_TRY(bcir_ecn_push_scope(w, &saved_));",
        ]
        lines += self.call(obj.spec, inner_objects, "v")
        lines.append("BCIR_ECN_TRY(bcir_ecn_pop_scope(w, saved_));")
        if spec.trailer is not None:
            lines += self.call(spec.trailer, objects, "v")
        lines += [
            "size_t size_ = 0;",
            f"BCIR_ECN_TRY(bcir_ecn_close_container(w, {nid}u, &size_));",
        ]
        if spec.width:
            lines.append(
                f"if (size_ != {spec.width}u) return bcir_ecn_refuse(w, BCIR_ECN_WHY_WIDTH);"
            )
        return lines + [
            f"BCIR_ECN_TRY(bcir_ecn_space_record(w, {self.space(spec.space_determinant)}, size_));",
            f"BCIR_ECN_TRY(bcir_ecn_exhibit(w, &{handle}, hs_));",
        ]


def generate(objects, cls, *, outer=None, prefix: str = "ecn") -> str:
    """C for `encode_with_user(objects, cls, value, outer=outer)`:

        bcir_ecn_status <prefix>_encode(const bcir_ecn_value *value, uint8_t *out, size_t cap, size_t *out_len,
                                        void *scratch, size_t scratch_cap, uint32_t *reason);

    over `runtime/c/bcir_ecn.h`. `objects` maps an encoding class to a `UserEncodingObject`, as `encode_with_user`
    takes it; nothing is refused here that the oracle would not refuse when it writes."""
    if not prefix.isidentifier():
        raise ValueError(f"cgen_ecn: the prefix {prefix!r} is not a C identifier")
    extension = next((o for o in objects.values() if getattr(o.spec, "post_encoding", False)), None)
    if extension is not None:
        # BCIR's ECN extensions (`ecn_bcir`) are the oracle's alone: refused here by name, at
        # generation, rather than generated as a run-time refusal the oracle never makes (IF-7).
        raise Asn1Error(
            f"cgen_ecn: {getattr(extension, 'name', '') or 'an object'} is a BCIR extension "
            f"({extension.spec.describe()}), which the C rail does not build"
        )
    g = _Generator(prefix)
    obj = objects.get(cls)
    root = "NULL"
    if obj is not None:
        g.root_spec = obj.spec
        if hasattr(obj.spec, "write"):
            root = g.function(obj.spec, objects)
        g.drain()
    outer_body = "0, 0u, {BCIR_ECN_PAD_ZERO, 0, {NULL, 0}}, {BCIR_ECN_REV_NONE, 0u, 1}"
    if outer is not None:
        outer_body = (
            f"1, {max(0, int(outer.boundary_bits))}u, {g.pad(outer.padding, outer.pattern)}, "
            f"{g.reversal(outer.bit_reversal, outer.reversal_unit)}"
        )
    g._root_line = outer_body
    names = "\n".join(f" *   {index:3d}  {name}" for name, index in g.names.items())
    uses_none = any(f"{prefix}_none" in body for body in g.functions)
    g.consts = g.used_consts()
    none = f"static const bcir_ecn_value {prefix}_none = {{0}};\n" if uses_none else ""
    up = prefix.upper()
    if obj is None:
        call = "  if (s == BCIR_ECN_OK) s = bcir_ecn_refuse(&w, BCIR_ECN_WHY_STATIC); /* 9.5.1: no object */"
    elif root == "NULL":
        call = "  if (s == BCIR_ECN_OK) s = bcir_ecn_refuse(&w, BCIR_ECN_WHY_STATIC); /* an object with no `write` */"
    else:
        call = f"  if (s == BCIR_ECN_OK) s = {root}(&w, value);"
    return f"""/* Generated by bcir/asn1/cgen_ecn.py: do not edit. `encode_with_user` for one encoding object set, over
 * runtime/c/bcir_ecn.h. The names a REFERENCE, a field or a container uses:
{names}
 */
#include "bcir_ecn.h"

#define {up}_NAMES {len(g.names)}u

{none}{chr(10).join(g.consts)}

{chr(10).join(g.declared)}

{chr(10).join(g.functions)}

typedef struct {prefix}_outer_t {{
  int present;
  uint32_t boundary;
  bcir_ecn_pad pad;
  bcir_ecn_reversal reversal;
}} {prefix}_outer_t;
static const {prefix}_outer_t {prefix}_outer = {{{outer_body}}};

bcir_ecn_status {prefix}_encode(const bcir_ecn_value *value, uint8_t *out, size_t cap, size_t *out_len, void *scratch,
                               size_t scratch_cap, uint32_t *reason) {{
  bcir_ecn_writer w;
  if (!value || !out_len) return BCIR_ECN_ARG;
  bcir_ecn_status s = bcir_ecn_begin(&w, out, cap, scratch, scratch_cap, {up}_NAMES, 0u);
{call}
  if (s == BCIR_ECN_OK)
    s = bcir_ecn_finish(&w, {prefix}_outer.present, {prefix}_outer.boundary, &{prefix}_outer.pad,
                        &{prefix}_outer.reversal, out_len);
  if (reason) *reason = s == BCIR_ECN_REFUSED ? w.reason : 0u;
  return s;
}}
"""

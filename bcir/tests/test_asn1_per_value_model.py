"""PER's abstract values must be the projection's abstract values.

Review findings from PR #662, still live on main. These are not encoding bugs: the octets
were right for the value PER thought it had. They are places where PER's idea of a Python
value diverged from the rest of the projection, so a value could not cross between the rails,
or a value the ASN.1 type does not contain was accepted and encoded as one that it does.

  * §23 -- a CHOICE is an `(alternative, value)` pair everywhere in this model (`schema`,
    DER, OER, JER). PER demanded a single-entry mapping and refused the pair, so a CHOICE
    decoded on one rail could not be re-encoded on this one.
  * §18 -- ASN.1 NULL is `codec.NULL`; Python `None` means ABSENT. PER decoded NULL to
    `None`, collapsing the two.
  * §14 -- `int(value)` accepted `"1"`, `1.9` and `True` as enumeration values and encoded
    each as an enumerator, silently changing the abstract value on the wire.
  * §14.3 -- an ENUMERATED item after the `...` is an extension addition with its own
    encoding. The front-end put both halves of the marker in one root list, so such an item
    was encoded with a zero extension bit and a ROOT index: octets meaning a different
    enumerator. §14.3's form is built now: the bit, then the addition's index.
  * §30.5.4 a) -- the natural-code character path checked only that a code fit the bit-field,
    never that it was in the type's repertoire, so an unconstrained VisibleString carried
    control characters and DEL.
  * The dispatch -- PER selects on the schema CLASS, so a front-end forward reference (how a
    recursive type is represented until its module finishes building) fell off the end of the
    chain and a recursive value could not be encoded at all.
"""

from __future__ import annotations

from decimal import Decimal
from functools import partial

from bcir.asn1 import tool
from bcir.asn1.admit import violations
from bcir.asn1.codec import NULL, Oid, RelativeOid, Strictness
from bcir.asn1.constraints import ValueRange
from bcir.asn1.gser import encode_gser
from bcir.asn1.per import (
    BitWriter,
    PerVariant,
    _encode_length_and_payload,
    decode_per,
    encode_per,
)
from bcir.asn1.schema import Choice, Component, Contained, Later, Primitive, Sequence
from bcir.asn1.tags import Universal
from bcir.asn1.tlv import encode_tlv
from bcir.asn1.values import Asn1Error, BitString
from bcir.frontends.asn1 import compile_module
from bcir.tests.asn1_c_codecs import in_octets

_VARIANTS = (PerVariant.UNALIGNED, PerVariant.ALIGNED)
_BYTE = Primitive(Universal.INTEGER, "INTEGER", constraint=ValueRange(0, 255))
_TEXT = Primitive(Universal.UTF8_STRING, "UTF8String")


def _refused(fn, what: str) -> str:
    try:
        result = fn()
    except Asn1Error as exc:
        return str(exc)
    raise AssertionError(f"{what}: accepted, returning {result!r}")


def test_a_choice_crosses_between_the_rails_in_both_directions() -> None:
    """§23: the `(alternative, value)` pair is the model's CHOICE value, PER included.

    The point is not that PER accepts a second spelling -- it is that a value produced by one
    rail can be consumed by another, which is what a schema-level abstract value is for.
    """
    kind = Choice((Component("a", _BYTE), Component("b", _TEXT)), name="C")
    for variant in _VARIANTS:
        pair = ("b", "hi")
        raw = encode_per(kind, pair, variant=variant)
        assert decode_per(raw, kind, variant=variant) == pair

        # The mapping spelling still works and must encode identically -- otherwise
        # "accepted" would be a quieter version of the same disagreement.
        assert encode_per(kind, {"b": "hi"}, variant=variant) == raw

        # Out of the tag-first rail and into PER...
        from_der = kind.decode(kind.encode(pair), strictness=Strictness.DER)
        assert from_der == pair
        assert encode_per(kind, from_der, variant=variant) == raw
        # ... and back the other way, with no adapter in between.
        assert encode_tlv(kind.encode(decode_per(raw, kind, variant=variant)))

    assert "alternative" in _refused(
        lambda: encode_per(kind, {"a": 1, "b": "x"}, variant=PerVariant.UNALIGNED),
        "a two-entry mapping as a CHOICE value",
    )


def test_null_decodes_to_the_singleton_not_to_absence() -> None:
    """§18: `codec.NULL` is ASN.1 NULL; Python `None` is reserved for ABSENT.

    Returning `None` made a present NULL component indistinguishable from a missing one, and
    made a PER-decoded NULL unusable as input to the DER and OER encoders, which both want
    the singleton.
    """
    kind = Primitive(Universal.NULL, "NULL")
    for variant in _VARIANTS:
        decoded = decode_per(encode_per(kind, NULL, variant=variant), kind, variant=variant)
        assert decoded is NULL, f"{variant.value}: NULL decoded to {decoded!r}"
        # The value the other rails want, straight out of PER.
        assert encode_tlv(kind.encode(decoded))

    # Inside a SEQUENCE, a present NULL is now distinguishable from an absent OPTIONAL one.
    seq = Sequence((Component("v", kind, optional=True), Component("n", _BYTE)), name="S")
    for variant in _VARIANTS:
        present = decode_per(
            encode_per(seq, {"v": NULL, "n": 1}, variant=variant), seq, variant=variant
        )
        absent = decode_per(encode_per(seq, {"n": 1}, variant=variant), seq, variant=variant)
        assert present["v"] is NULL
        assert "v" not in absent


def test_an_enumerated_value_must_actually_be_an_integer() -> None:
    """§14: `int(value)` coerced its way onto an enumerator and encoded it as one.

    The guard is the one X.696's ENUMERATED encoder and this module's own INTEGER path
    already use, so all three now refuse the same inputs.
    """
    kind = Primitive(Universal.ENUMERATED, "ENUMERATED", enumeration=(("a", 0), ("b", 1)))
    for variant in _VARIANTS:
        for bad in ("1", 1.9, True, None):
            assert "expected int" in _refused(
                lambda b=bad, v=variant: encode_per(kind, b, variant=v),
                f"{bad!r} as an ENUMERATED value",
            )
        for value in (0, 1):
            assert (
                decode_per(encode_per(kind, value, variant=variant), kind, variant=variant) == value
            )


def test_an_enumeration_extension_item_is_not_a_root_value() -> None:
    """§14.3: an item after the `...` has its own encoding, not a §14.2 root index.

    The front-end flattened both halves of the marker into one list, so `b` in
    `ENUMERATED { a(0), ..., b(1) }` was encoded with a zero extension bit and root index 1 --
    octets whose abstract meaning is a different enumerator. The two lists are separate, and
    an addition is the extension bit ONE and its index among the additions as a normally small
    number (§11.6): `b` is `1 0 000000`, `c(5)` the index 1; a root value keeps the bit ZERO and
    its root index. An index past this version's additions is one a newer version added, and is
    read as that, and not as some enumerator; a value in neither list is refused.
    """
    module = compile_module(
        "M DEFINITIONS ::= BEGIN E ::= ENUMERATED { a(0), z(9), ..., b(10), c(15) } END"
    )
    kind = module.types["E"]
    assert kind.enumeration == (("a", 0), ("z", 9)), "the root holds only what precedes the marker"
    assert kind.enum_extension == (("b", 10), ("c", 15))
    assert kind.enum_extensible is True

    for variant in _VARIANTS:
        assert encode_per(kind, 10, variant=variant) == b"\x80"  # 1, then 0 in 7 bits
        assert encode_per(kind, 15, variant=variant) == b"\x81"  # 1, then 1
        assert encode_per(kind, 9, variant=variant) == b"\x40"  # 0, then root index 1
        for value in (0, 9, 10, 15):
            assert (
                decode_per(encode_per(kind, value, variant=variant), kind, variant=variant) == value
            )
        unknown = Later(f"CANONICAL-PER, {variant.name}", 2)
        assert decode_per(b"\x82", kind, variant=variant) == unknown
        assert "not an enumeration value" in _refused(
            lambda v=variant: encode_per(kind, 3, variant=v), "a value in neither list encoded"
        )

    # A non-extensible enumeration keeps every item in the root, and still round-trips.
    plain = compile_module(
        "M DEFINITIONS ::= BEGIN F ::= ENUMERATED { a(0), b(1), c(2) } END"
    ).types["F"]
    assert plain.enumeration == (("a", 0), ("b", 1), ("c", 2))
    assert plain.enum_extension is None
    for variant in _VARIANTS:
        for value in (0, 1, 2):
            assert (
                decode_per(encode_per(plain, value, variant=variant), plain, variant=variant)
                == value
            )

    # §20.1 numbers an un-numbered item from the next unused value, counting ACROSS the
    # marker -- the split must not restart it.
    implicit = compile_module(
        "M DEFINITIONS ::= BEGIN G ::= ENUMERATED { a, b, ..., c } END"
    ).types["G"]
    assert implicit.enumeration == (("a", 0), ("b", 1))
    assert implicit.enum_extension == (("c", 2),)


def test_a_natural_code_character_is_checked_against_its_repertoire() -> None:
    """§30.5.4 a): fitting the bit-field is not the same as being in the type.

    VisibleString's repertoire is 32..126, but the natural-code path only asked whether the
    code fit `bits`, so DEL (127) and the control characters below space both encoded and
    decoded. The permitted-alphabet path never had the gap, because renumbering can only
    spell the characters it listed.
    """
    kind = Primitive(Universal.VISIBLE_STRING, "VisibleString")
    for variant in _VARIANTS:
        for bad in ("\x7f", "\x00", "a\x1fb"):
            assert "repertoire" in _refused(
                lambda b=bad, v=variant: encode_per(kind, b, variant=v),
                f"{bad!r} in a VisibleString",
            )
        for good in ("", " ", "Hello, world!", "~"):
            assert (
                decode_per(encode_per(kind, good, variant=variant), kind, variant=variant) == good
            )

    # The decoding half of the same gap. Built with the module's own length helper and the
    # alignment its emit uses, so the octets are what a peer sending code 127 would send --
    # `~` (126) is the neighbour that must still decode, which is what makes the pair a test
    # of the boundary rather than of the writer.
    for code, wanted in ((126, "~"), (127, None)):
        writer = BitWriter(PerVariant.UNALIGNED)
        _encode_length_and_payload(
            writer, 1, 0, None, lambda start, stop, c=code, w=writer: (w.align(), w.put_bits(c, 7))
        )
        raw = writer.to_bytes()
        if wanted is None:
            assert "repertoire" in _refused(
                lambda r=raw: decode_per(r, kind, variant=PerVariant.UNALIGNED),
                f"character code {code} decoded into a VisibleString",
            )
        else:
            assert decode_per(raw, kind, variant=PerVariant.UNALIGNED) == wanted


def test_a_recursive_type_encodes_at_depth() -> None:
    """The dispatch selects on the schema CLASS, so a forward reference fell off its end.

    `compile_module` represents a recursive definition with a lazy placeholder until the
    module finishes building. The tag-first rails go through its `encode`/`decode` and never
    notice; PER raised "no encoding for schema type _LazyType" the moment a nested value was
    supplied, so `Node` encoded only while `next` was absent.
    """
    module = compile_module(
        "M DEFINITIONS ::= BEGIN Node ::= SEQUENCE { value INTEGER, next Node OPTIONAL } END"
    )
    kind = module.types["Node"]
    values = [
        {"value": 1},
        {"value": 1, "next": {"value": 2}},
        {"value": 1, "next": {"value": 2, "next": {"value": 3}}},
        {"value": 1, "next": {"value": 2, "next": {"value": 3, "next": {"value": 4}}}},
    ]
    for variant in _VARIANTS:
        for value in values:
            raw = encode_per(kind, value, variant=variant)
            assert decode_per(raw, kind, variant=variant) == value, (variant.value, value)


def test_a_value_that_is_none_of_its_type_is_refused_by_name_on_every_rule() -> None:
    """What stands for a value of a type is one kind of Python value, on every rail: an encoder given another refuses it in
    its own words, never by an error of Python's, and never as something else. GSER wrote `TRUE` for 5, `NULL` for
    anything and a set padding bit away; OER and BER took the names of a mapping for the items of a list."""
    text = (str,)
    given = {
        "BOOLEAN": bool, "INTEGER": int, "BIT STRING": BitString, "OCTET STRING": (bytes, bytearray), "NULL": type(NULL),
        "OBJECT IDENTIFIER": (tuple, list), "RELATIVE-OID": (tuple, list), "REAL": (float, Decimal),
        "ENUMERATED { a(5), b(6) }": int, "SEQUENCE OF INTEGER": (list, tuple), "SET OF INTEGER": (list, tuple),
        "SEQUENCE { a INTEGER }": dict, "SET { a INTEGER }": dict, "CHOICE { a INTEGER }": (tuple, dict),
        "UTF8String": text, "NumericString": text, "PrintableString": text, "IA5String": text, "VisibleString": text,
        "BMPString": text, "UniversalString": text, "TeletexString": text, "GeneralString": text, "GraphicString": text,
        "VideotexString": text, "ObjectDescriptor": text, "UTCTime": text, "GeneralizedTime": text, "DATE": text,
        "TIME-OF-DAY": text, "DATE-TIME": text, "DURATION": text, "OID-IRI": text, "RELATIVE-OID-IRI": text,
    }  # fmt: skip
    values = (
        None, True, 5, -5, 10**30, 1.5, Decimal("1.5"), "x", "5", "261226120000Z", "20261226120000Z", "2026-12-26",
        "12:00:00", "2026-12-26T12:00:00", "P1D", "/ISO", "a", b"\x05", bytearray(b"\x05"), BitString(b"\x08", 3),
        BitString(b"\x05", 3), NULL, [], [5], [None], ["a", "b"], (), (1, 2), Oid((1, 2)), RelativeOid((1, 2)), (1, None),
        ("a", 5), ("a", "b"), {}, {"a": 5}, {"a": 5, "b": 6}, {"a": None}, object(), {5}, Contained(5),
    )  # fmt: skip
    rules = {rule: partial(tool.encode, rule=rule) for rule in tool.RULE_NAMES if rule != "ber"}
    rules["gser"] = encode_gser
    module = "M DEFINITIONS AUTOMATIC TAGS ::= BEGIN\nT ::= {}\nEND"
    for notation, python in given.items():
        kind = compile_module(module.format(notation), "<value model>").module.types["T"]
        # The text rails also take what they write for these: `1.2`, and an item's name.
        spelled = notation.startswith(("OBJECT ", "REL", "ENUM"))
        # RFC 3641 is older than the types that X.680 (2008) brought, and has no form for them.
        newer = notation.startswith(("DATE", "TIME-", "DURATION", "OID-", "RELATIVE-OID-"))
        for rule, encode in rules.items():
            own = (python, str) if spelled and rule in ("cxer", "xer", "cjer", "jer") else python
            taken = []
            for value in values:
                try:
                    encode(kind, value)
                except Asn1Error:
                    continue
                taken.append(value)
            assert bool(taken) is not (newer and rule == "gser"), (rule, notation, taken)
            for value in taken:
                assert isinstance(value, own), (rule, notation, value)
                assert python is bool or not isinstance(value, bool), (rule, notation, value)
                assert value != BitString(b"\x05", 3), (rule, notation, "a padding bit is set")


def test_a_number_of_thousands_of_digits_is_refused_as_any_other() -> None:
    """A refusal names the value that it refuses, and Python writes no number of more than 4,300 digits: the text of the
    refusal failed there, with a ValueError. A peer can send such a number. So each reader, each encoder that it is
    handed on to, and the checker answer as they do for a number that is shorter."""
    module = "M DEFINITIONS AUTOMATIC TAGS ::= BEGIN\nT ::= {}\nEND"
    free = {"INTEGER": "INTEGER", "ENUMERATED": "ENUMERATED { a(1), ... }"}
    kinds = (
        "ENUMERATED { a(1) }", "ENUMERATED { a(1), ... }", "ENUMERATED { a(1), ..., b(2) }", "INTEGER", "INTEGER (3)",
        "INTEGER (0..7)", "INTEGER (0..7, ...)", "INTEGER (0..MAX)", "INTEGER (5..MAX)", "INTEGER (MIN..5)",
        "INTEGER (MIN..5, ...)", "INTEGER (0..18446744073709551615) (3, ...)",
    )  # fmt: skip
    types = {
        text: compile_module(module.format(text), "<numbers>").module.types["T"]
        for text in (*kinds, *free.values())
    }

    def told(ask, *of) -> str:
        try:
            ask(*of)
        except Asn1Error as error:
            assert len(str(error)) < 400, str(error)[:400]
            return "refused"
        return "taken"

    def answers(text: str, number: int) -> list:
        kind, out = types[text], []
        for rule in ("der", "coer", "boer", "uper", "aper", "buper", "baper"):
            out.append((rule, "written", told(tool.encode, kind, number, rule)))
            for writer in (kind, types[free[text.split()[0]]]):
                try:
                    octets = tool.encode(writer, number, rule)
                except Asn1Error:
                    continue
                for sent in (octets, bytes([octets[0] ^ 0x80]) + octets[1:]):  # X.691 13.1's bit
                    out.append((rule, "read", told(tool.decode, kind, sent, rule)))
        found = [str(violation) for violation in violations(kind, number)]
        assert not any("could not inspect" in said for said in found), (text, found)
        return [*out, bool(found)]

    refused = 0
    for text in kinds:
        for sign in (1, -1):
            long, short = answers(text, sign << 16_000), answers(text, sign << 1_200)
            assert long == short, (text, sign, long, short)
            refused += sum(answer[-1] == "refused" for answer in long[:-1])
    assert refused > 150, refused

    # and a number with an octet too many (X.690 8.3.2, X.691 11.7.4, 11.8.2), beside the same one without it
    for bits in (16_000, 2_400):
        body = (1 << bits).to_bytes(bits // 8 + 2, "big")
        for sent, want in ((body, "refused"), (body[1:], "taken")):
            size = len(sent)
            field = (0x8000 | size).to_bytes(2, "big") + sent
            for rule, octets in (
                ("der", b"\x02\x82" + size.to_bytes(2, "big") + sent),
                *((rule, field) for rule in ("uper", "aper", "buper", "baper")),
            ):
                for text in ("INTEGER", "INTEGER (0..MAX)"):
                    assert told(tool.decode, types[text], octets, rule) == want, (bits, rule, text)


def test_the_index_of_an_addition_is_read_and_shown_whatever_its_length() -> None:
    """X.691 14.3 and 23.8: an enumerator or an alternative that another version added comes as its index, a normally
    small number (11.6), which has as many octets as its sender writes. It is sent on as it came, and a refusal and what
    Python shows of it have it in no more digits than Python writes."""
    module = "M DEFINITIONS AUTOMATIC TAGS ::= BEGIN\nT ::= {}\nEND"
    for text, own, contents in (
        ("ENUMERATED { a, ..., b }", 1, ""),
        ("CHOICE { a NULL, ..., b NULL }", ("b", NULL), " | 00000001 00000000"),
    ):
        kind = compile_module(module.format(text), "<index>").module.types["T"]
        for rule in ("uper", "buper", "aper", "baper"):
            aligned = rule.endswith("aper")
            assert tool.decode(kind, in_octets(f"1 0 000000{contents}", aligned), rule) == own
            for octets in (1, 8, 9, 127, 128, 1_785, 1_786, 16_000):
                size = f"{octets:08b}" if octets < 128 else f"{0x8000 | octets:016b}"
                sent = in_octets(f"1 1 | {size} {'1' * 8 * octets}{contents}", aligned)
                got = tool.decode(kind, sent, rule)
                unknown = Later(tool.carrier(rule).name, (1 << 8 * octets) - 1)
                assert got == ((unknown, b"\0") if contents else unknown), (text, octets, rule)
                assert tool.encode(kind, got, rule) == sent, (text, octets, rule)
                assert len(repr(got)) < 2 * octets + 100, (text, octets, rule)
                said = _refused(partial(tool.encode, kind, got, "der"), f"{text}, {octets}, {rule}")
                assert "the transfer syntax it came in" in said and len(said) < 300, said[:400]

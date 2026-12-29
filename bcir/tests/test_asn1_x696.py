"""X.696 (02/2021), the clauses the rest of the suite does not reach: tags (8.7), the unused bits (13,
16), a CHOICE in a CHOICE (20), the identifiers and IRIs (21 to 24), the three PDV types (25, 26, 28)
and the time types (29).

Every row's octets are worked by hand from the clause it names, so the encoder is held to the text
and not to its own decoder. Both rails hold them: the oracle, and the C the backend generates and the
C twin of the compiled write plan wherever they carry the type.
"""

from __future__ import annotations

import tempfile

from bcir.asn1 import cgen, oer, schema
from bcir.asn1.admit import violations
from bcir.asn1.cgen_der import DER
from bcir.asn1.codec import NULL, Oid, RelativeOid, Strictness, decode_one, encode_tlv
from bcir.asn1.emit import EmitRules, emit, flatten
from bcir.asn1.encode_plan import compile_encode_plan
from bcir.asn1.layout import encoded_bits_fit, layout
from bcir.asn1.oer import OerRules, decode_oer, encode_oer
from bcir.asn1.per import PerVariant, decode_per, encode_per
from bcir.asn1.schema import Choice, Component, Later, OpenType, Primitive
from bcir.asn1.tags import Asn1Error, Tag, TagClass, Universal
from bcir.asn1.values import BitString
from bcir.frontends.asn1 import compile_module
from bcir.tests.asn1_c_codecs import has_later, held

CANONICAL, BASIC = OerRules.CANONICAL, OerRules.BASIC
#: The compiled plan's rules that write a tag.
_TAGGED = (EmitRules.DER, EmitRules.COER)
_A = Oid((1, 2, 3))

_MODULES = (
    (
        "EXPLICIT TAGS",
        """
        N ::= CHOICE { a INTEGER, b CHOICE { c BOOLEAN, d CHOICE { e NULL, f [7] OCTET STRING } },
                       g [APPLICATION 3] UTF8String }
        X ::= CHOICE { a INTEGER, ..., b CHOICE { c BOOLEAN, d NULL }, h SEQUENCE {} }
        M ::= CHOICE { a INTEGER, b CHOICE { c BOOLEAN, ... } }
        """,
    ),
    (
        "IMPLICIT TAGS",
        """
        L ::= CHOICE { a [62] BOOLEAN, b [63] BOOLEAN, c [128] BOOLEAN, d [4294967295] BOOLEAN,
                       e CHOICE { f [16384] NULL, g [3] NULL }, ...,
                       h CHOICE { i [900] OCTET STRING, j [901] NULL } }
        T ::= CHOICE { a [1000] NULL, b [1001] BOOLEAN }
        """,
    ),
    (
        "AUTOMATIC TAGS",
        """
        S  ::= SEQUENCE { a BOOLEAN OPTIONAL, ..., b BOOLEAN }
        F  ::= BIT STRING (SIZE (3))
        V  ::= BIT STRING
        O  ::= OBJECT IDENTIFIER
        R  ::= RELATIVE-OID
        I  ::= OID-IRI
        J  ::= RELATIVE-OID-IRI
        E  ::= EXTERNAL
        P  ::= EMBEDDED PDV
        K  ::= CHARACTER STRING
        Da ::= DATE
        To ::= TIME-OF-DAY
        Dt ::= DATE-TIME
        Du ::= DURATION
        Q  ::= SEQUENCE OF NULL
        QQ ::= SEQUENCE OF SEQUENCE OF NULL
        """,
    ),
)

#: (clause, type, value, CANONICAL-OER)
_WORKED = (
    # 20.1: an alternative begins with its outermost tag, and an untagged CHOICE has none of its own:
    # the tag of ITS alternative is there twice, once for each CHOICE (NOTE 3).
    ("20.1", "N", ("a", 5), "02 01 05"),
    ("20.1", "N", ("b", ("c", True)), "01 01 ff"),
    ("20.1", "N", ("b", ("d", ("e", NULL))), "05 05 05"),
    ("20.1", "N", ("b", ("d", ("f", b"xy"))), "87 87 87 02 7879"),
    ("20.1", "N", ("g", "\xe9"), "43 02 c3a9"),
    # 20.2: an extension alternative's value is in an open type, between the two.
    ("20.2", "X", ("b", ("c", True)), "01 02 01ff"),
    ("20.2", "X", ("b", ("d", NULL)), "05 01 05"),
    ("20.2", "X", ("h", {}), "10 00"),  # no tag bit says constructed (8.7.2.1)
    ("20.1", "M", ("b", ("c", False)), "01 01 00"),
    # 8.7.2: a number below 63 in the first octet, any other in base 128 after six ones.
    ("8.7.2.2", "L", ("a", True), "be ff"),
    ("8.7.2.3", "L", ("b", True), "bf3f ff"),
    ("8.7.2.3", "L", ("c", True), "bf8100 ff"),
    ("8.7.2.3", "L", ("d", True), "bf8fffffff7f ff"),
    ("8.7.2.3", "L", ("e", ("f", NULL)), "bf818000 bf818000"),
    ("20.1", "L", ("e", ("g", NULL)), "83 83"),
    ("8.7.2.3", "T", ("a", NULL), "bf8768"),
    ("8.7.2.3", "T", ("b", True), "bf8769 ff"),
    ("20.2", "L", ("h", ("i", b"z")), "bf8704 05 bf8704 01 7a"),
    # 16.2.4, 16.4.3, 13.2.2 and 13.3.3: the unused bits are zero.
    ("16.2.4", "S", {"a": True}, "40 ff"),
    ("16.4.3", "S", {"a": True, "b": True}, "c0 ff 02 07 80 01 ff"),
    ("13.2.2", "F", BitString(b"\xa0", 5), "a0"),
    ("13.3.3", "V", BitString(b"\xa0", 5), "02 05 a0"),
    ("13.3.4", "V", BitString(b"", 0), "01 00"),
    # 21 to 24: a length, then BER's contents octets.
    ("21", "O", Oid((1, 2, 840)), "03 2a8648"),
    ("22", "R", RelativeOid((5, 840)), "03 058648"),
    ("22", "R", RelativeOid((0,)), "01 00"),
    ("23", "I", "/ISO/Test", "09 2f49534f2f54657374"),
    ("24", "J", "Ab/7", "04 41622f37"),
    # 25.3, 26 and 28.3: the SEQUENCEs of X.680 36.5, 37.5 and 44.5, identification first.
    (
        "25.3",
        "P",
        {
            "identification": ("syntaxes", {"abstract": _A, "transfer": _A}),
            "data-value": b"\x01\x02",
        },
        "80 02 2a03 02 2a03 02 0102",
    ),
    ("25.3", "P", {"identification": ("fixed", NULL), "data-value": b""}, "85 00"),
    (
        "28.3",
        "K",
        {"identification": ("presentation-context-id", -1), "string-value": b"z"},
        "82 01 ff 01 7a",
    ),
    (
        "28.3",
        "K",
        {
            "identification": (
                "context-negotiation",
                {"presentation-context-id": 300, "transfer-syntax": _A},
            ),
            "string-value": b"z",
        },
        "83 02 012c 02 2a03 01 7a",
    ),
    (
        "26",
        "E",
        {"direct-reference": _A, "encoding": ("octet-aligned", b"q")},
        "80 02 2a03 81 01 71",
    ),
    (
        "26",
        "E",
        {
            "indirect-reference": 1,
            "data-value-descriptor": "d",
            "encoding": ("single-ASN1-type", b"\x05\x00"),
        },
        "60 01 01 01 64 80 02 0500",
    ),
    # 29: a DATE's year is an INTEGER with no bounds, its month and day an octet each; a DURATION is
    # eight OPTIONAL components, in the order years, months, weeks, days, ..., the fraction.
    ("29.2.3", "Da", "2010-01-31", "02 07da 01 1f"),
    ("29.2.3", "Da", "1582-01-01", "02 062e 01 01"),
    ("29.2.3", "Da", "9999-12-31", "02 270f 0c 1f"),
    ("29.3.5", "To", "00:00:00", "00 00 00"),
    ("29.3.5", "To", "24:00:00", "18 00 00"),
    ("29.3.5", "To", "23:59:60", "17 3b 3c"),
    ("29.1.5", "Dt", "2020-12-31T24:00:00", "02 07e4 0c 1f 18 00 00"),
    ("29.4.1", "Du", "P3W", "20 01 03"),
    ("29.4.1", "Du", "P1Y", "80 01 01"),
    ("29.4.1", "Du", "PT0S", "02 01 00"),
    ("29.4.1", "Du", "P1Y0M", "c0 01 01 01 00"),
    ("29.4.1", "Du", "P1Y2M3DT4H5M6S", "de 0101 0102 0103 0104 0105 0106"),
    ("29.4.1", "Du", "PT1.500S", "03 0101 0103 02 01f4"),
    ("29.4.1", "Du", "P0.5W", "21 0100 0101 0105"),
    ("29.4.1", "Du", "P200Y", "80 01 c8"),  # a lower bound of 0: no sign (10.3 e)
    ("29.4.1", "Du", "P300Y", "80 02 012c"),
    # 17.2: the quantity, and nothing for elements that have no octets.
    ("17.2", "Q", [NULL] * 3, "01 03"),
)

#: An alternative that a later version added is its tag and the octets of its open type, under both rules. A CHOICE no later
#: version adds to may hold one that it does: the tag is that one's (X.680 52.7).
_LATER = (("20.2", "X", "0c 01 05"), ("20.1", "M", "0c 0c 01 05"))
#: (clause, type, octets, words of the refusal): no value's encoding under either rule.
_REFUSED = (
    ("20.1", "N", "01 02 0105", "untagged CHOICE, whose tag is"),
    ("20.1", "N", "05 05 01 ff", "untagged CHOICE, whose tag is"),
    ("20.1", "N", "87 87 88 02 7879", "untagged CHOICE, whose tag is"),
    ("20.1", "N", "01 81 ff", "untagged CHOICE, whose tag is"),  # the number alone is no tag
    ("20.1", "N", "0c 01 05", "matches no alternative"),
    ("20.2", "X", "01 02 05 ff", "untagged CHOICE, whose tag is"),
    ("20.2", "X", "01 03 01ff 00", "inside its open type"),
    ("20.2", "X", "01 00", "truncated tag"),
    ("20.2", "X", "0c 02 05", "truncated"),
    ("20.1", "M", "0c 05 01 05", "untagged CHOICE, whose tag is"),
    ("8.7.2.2", "L", "bf3e ff", "one below 63 is in the first octet"),
    ("8.7.2.3", "L", "bf803f ff", "begins with a group of zeros"),
    ("8.7.2.3", "L", "bf9080808000 ff", "32-bit"),
    ("8.7.2.3", "L", "bf" + "ff" * 50, "32-bit"),
    ("8.7.2.3", "L", "bf81", "truncated high-tag-number form"),
    ("16.2.4", "S", "41 ff", "an unused preamble bit is set"),
    ("16.4.3", "S", "c0 ff 02 07 81 01 ff", "an unused bit of the addition bitmap is set"),
    ("13.2.2", "F", "a1", "an unused bit of a BIT STRING is set"),
    ("13.3.3", "V", "02 05 a1", "an unused bit of a BIT STRING is set"),
    ("22", "R", "00", "a relative object identifier has an arc"),
    ("23", "I", "01 41", "solidus"),
    ("29.2.3", "Da", "02 2710 01 01", "four digits"),
    ("29.2.3", "Da", "01 ff 01 01", "four digits"),
    ("29.2.3", "Da", "02 07e7 02 1d", "DATE"),
    ("29.2.3", "Da", "02 062d 0c 1f", "from 1582 on"),  # a year of Year=Proleptic (X.680 Table 6)
    ("29.2.3", "Da", "01 00 01 01", "from 1582 on"),
    ("29.1.5", "Dt", "02 062d 0c 1f 18 00 00", "from 1582 on"),
    ("29.2.3", "Da", "02 07da 0d 01", "1..12"),
    ("29.3.5", "To", "18 00 01", "TIME-OF-DAY"),
    ("29.3.5", "To", "17 3c 00", "0..59"),
    ("29.4.3", "Du", "00", "weeks if, and only if"),
    ("29.4.3", "Du", "a0 0101 0101", "weeks if, and only if"),
    ("29.4.3", "Du", "01 0101 0105", "weeks if, and only if"),
    ("29.4.4", "Du", "c0 0100 0101", "zero element is absent"),
    ("29.4.6", "Du", "03 0101 0101 0163", "not one of 1 digits"),
)


def _types() -> dict:
    types = {}
    for tags, body in _MODULES:
        types.update(compile_module(_module(tags, body), "x696").module.types)
    return types


def _module(tags: str, body: str) -> str:
    return f"M DEFINITIONS {tags} ::= BEGIN {body} END"


def _octets(spaced: str) -> bytes:
    return bytes.fromhex(spaced.replace(" ", ""))


def _refused(call, *args, **named) -> str:
    try:
        got = call(*args, **named)
    except Asn1Error as refusal:
        return str(refusal)
    raise AssertionError((args, named, got))


def test_each_value_has_the_octets_its_clause_gives():
    """The encoder writes them, both decoders read them back as the value, and the bit-layout report's
    extent holds them (a long tag's octets, and an untagged CHOICE's tag twice)."""
    types = _types()
    for clause, name, value, spaced in _WORKED:
        kind, octets = types[name], _octets(spaced)
        assert violations(kind, value) == [], (clause, name, value)
        for rules in (CANONICAL, BASIC):
            assert encode_oer(kind, value, rules=rules) == octets, (clause, name, value, rules)
            assert decode_oer(kind, octets, rules=rules) == value, (clause, name, spaced, rules)
        assert encoded_bits_fit(layout(kind, "coer"), octets), (clause, name, value)


def test_octets_no_value_has_are_refused_under_both_rules():
    """Clause 31 lists what BASIC-OER leaves to the sender. A tag's spelling and the unused bits are not
    in it: 8.7.2, 13.2.2, 13.3.3, 16.2.4 and 16.4.3 are rules of both, so BASIC refuses them too."""
    types = _types()
    for clause, name, spaced, words in _REFUSED:
        for rules in (CANONICAL, BASIC):
            said = _refused(decode_oer, types[name], _octets(spaced), rules=rules)
            assert words in said, (clause, name, spaced, rules, said)


def test_an_alternative_that_a_later_version_added_is_its_tag_and_its_octets():
    types = _types()
    for clause, name, spaced in _LATER:
        for rules in (CANONICAL, BASIC):
            unknown = Later(f"{rules.name}-OER", Tag(TagClass.UNIVERSAL, 12)), b"\x05"
            value = decode_oer(types[name], _octets(spaced), rules=rules)
            assert value == (unknown if name == "X" else ("b", unknown)), (clause, name, value)
            assert encode_oer(types[name], value, rules=rules) == _octets(spaced), (clause, name)


def test_every_shorter_encoding_is_refused():
    """Each worked encoding cut short at every octet: none is another value of its type."""
    types = _types()
    for _clause, name, spaced in (*((c, n, s) for c, n, _value, s in _WORKED), *_LATER):
        octets = _octets(spaced)
        for length in range(len(octets)):
            for rules in (CANONICAL, BASIC):
                _refused(decode_oer, types[name], octets[:length], rules=rules)


def test_an_alternative_that_shows_no_tag_is_refused():
    """X.680 29.3 gives an untagged open type no tag a CHOICE could begin with, so there is none to
    write and none to choose by (20.1). The front end refuses the CHOICE; a schema built by hand meets
    the same refusal at each rail that would have to write the tag."""
    kind = Choice((Component("open", OpenType("ANY")),), name="C")
    said = "shows no tag for a CHOICE to begin with"
    assert said in _refused(encode_oer, kind, ("open", b"\x01"))
    assert said in _refused(layout, kind, "coer")
    asked = _refused(cgen.generate, {"C": kind}, ["C"], rules=[cgen.COER], prefix="t_")
    assert "shows no tag for a CHOICE to begin with" in asked, asked


def test_a_choice_in_any_number_of_choices_shows_its_tag_in_each():
    """An untagged CHOICE has the tags of its alternatives (X.680 29.3), so each that is round another writes the tag
    chosen there once more (20.1), however many there are: the oracle looked for it 64 deep."""
    for many in (2, 64, 100):
        kind, value = Primitive(Universal.BOOLEAN, "BOOLEAN"), True
        for k in range(many):
            kind, value = Choice((Component("a", kind),), name=f"C{k}"), ("a", value)
        octets = b"\x01" * many + b"\xff"
        for rules in (CANONICAL, BASIC):
            assert encode_oer(kind, value, rules=rules) == octets, many
            assert decode_oer(kind, octets, rules=rules) == value, many
        assert encoded_bits_fit(layout(kind, "coer"), octets), many
        held({"T": kind}, ("coer",), {"T": [value]})


def test_a_tag_number_no_decoder_reads_is_not_written():
    """X.680 sets no bound on a tag number and every octet decoder here has one, 32 bits, so a larger
    one was written by BER and by OER and read back by neither. Each rail that writes a tag refuses it
    by the one predicate; PER writes none, and carries the type."""
    kind = compile_module(
        _module("EXPLICIT TAGS", "T ::= CHOICE { a [4294967295] NULL, b [4294967296] NULL }"),
        "x696",
    ).module.types["T"]
    largest, past = ("a", NULL), ("b", NULL)
    assert decode_oer(kind, encode_oer(kind, largest)) == largest
    tlv = decode_one(encode_tlv(kind.encode(largest)))
    assert kind.decode(tlv, strictness=Strictness.DER) == largest
    assert decode_per(encode_per(kind, past), kind) == past
    plan = compile_encode_plan(kind, module="M", type_name="T")
    for call in (
        lambda: encode_oer(kind, past),
        lambda: encode_tlv(kind.encode(past)),
        lambda: layout(kind, "coer"),
        *(lambda r=rules: emit(plan, flatten(plan, past), rules=r) for rules in _TAGGED),
        *(
            lambda r=rule: cgen.generate({"T": kind}, ["T"], rules=[r], prefix="t_")
            for rule in (cgen.COER, DER)
        ),
    ):
        assert "a tag number past 32 bits" in _refused(call)


def test_a_message_has_a_bound_on_list_elements_that_take_no_octets():
    """17.2's quantity is as large as its sender writes it, and elements with an empty encoding (NULL,
    an empty SEQUENCE) leave nothing in the message to run out of: seven octets asked for 2^32 of them.
    One bound holds for the whole message, over every list in it, on OER and on PER."""
    types = _types()
    saved, schema.MAX_EMPTY_ELEMENTS = schema.MAX_EMPTY_ELEMENTS, 100
    try:
        assert decode_oer(types["Q"], _octets("01 64")) == [NULL] * 100
        for name, spaced in (("Q", "01 65"), ("Q", "04 ffffffff"), ("QQ", "01 02 01 33 01 32")):
            said = _refused(decode_oer, types[name], _octets(spaced))
            assert "more than 100 list elements that take no bits" in said, (name, said)
        assert len(decode_oer(types["QQ"], _octets("01 02 01 32 01 32"))) == 2
        for variant in PerVariant:
            assert decode_per(_octets("64"), types["Q"], variant=variant) == [NULL] * 100
            said = _refused(decode_per, _octets("65"), types["Q"], variant=variant)
            assert "more than 100 list elements that take no bits" in said, said
            said = _refused(decode_per, _octets("02 33 32"), types["QQ"], variant=variant)
            assert "more than 100 list elements that take no bits" in said, said
    finally:
        schema.MAX_EMPTY_ELEMENTS = saved


def test_a_list_is_counted_no_further_than_its_elements_may_go():
    """17.2's quantity has as many octets as its sender writes, and a step of a loop that counts to such a number takes
    as long as the number is: 2^20 steps to one of 16 KiB were six seconds. The loop ends one step behind the octets
    that are left and the elements that take none, where the list is refused; one that has them all is read."""
    types, counted = _types(), []
    many = compile_module(_module("AUTOMATIC TAGS", "B ::= SEQUENCE OF BOOLEAN"), "x696").module
    saved, schema.MAX_EMPTY_ELEMENTS = schema.MAX_EMPTY_ELEMENTS, 100
    oer.range = lambda *of: counted.append(of[-1]) or range(*of)
    try:
        for octets in (1, 8, 127, 70_000):
            size = bytes([octets]) if octets < 128 else b"\x83" + octets.to_bytes(3, "big")
            for rules in (CANONICAL, BASIC):
                said = _refused(decode_oer, types["Q"], size + b"\xff" * octets, rules=rules)
                assert "more than 100 list elements that take no bits" in said, (octets, said)
        assert counted == [101] * 8, [end.bit_length() for end in counted]
        for rules in (CANONICAL, BASIC):
            assert (
                decode_oer(many.types["B"], b"\1\xfa" + b"\xff" * 250, rules=rules) == [True] * 250
            )
        said = _refused(decode_oer, many.types["B"], b"\x08" + b"\xff" * 250)
        assert counted[-1] == 242 + 101 and "truncated" in said, (counted, said)
    finally:
        del oer.range
        schema.MAX_EMPTY_ELEMENTS = saved


#: The types the compiled write plan and the generated C carry, each from its own module.
_PLANNED = ("N", "M", "L", "T", "O")
_GENERATED = tuple(
    (name, module) for module, names in enumerate(("NXM", "LT", "SEPK")) for name in names
)


def test_the_compiled_plan_writes_the_same_octets():
    """The Python emitter over the plan, and its C twin where there is a compiler: a long tag, and an
    untagged CHOICE's tag, which the twin reads ahead in the value stream since the output buffer may
    be too short to copy it from."""
    from bcir.tests import test_c_emit as twin

    types = _types()
    lines, want = [], []
    for name in _PLANNED:
        kind = types[name]
        if kind.name == "L":  # the plan refuses extension additions
            kind = Choice(tuple(a for a in kind.alternatives if not a.extension), name="L")
        plan = compile_encode_plan(kind, module="M", type_name=name)
        lines.append("plan " + plan.serialize().hex())
        want.append("ok")
        for _clause, row, value, spaced in _WORKED:
            if row != name or (name == "L" and value[0] == "h"):
                continue
            stream = flatten(plan, value)
            assert emit(plan, stream, rules=EmitRules.COER) == _octets(spaced), (name, value)
            lines.append(f"emit coer {stream.hex()}")
            want.append("ok " + _octets(spaced).hex())
    if not twin._available():
        return
    with tempfile.TemporaryDirectory() as tmp:
        assert twin._drive(twin._build(tmp), lines) == want


def _changed(octets: bytes):
    """`octets` with one octet replaced by each value there is, cut short, and one octet longer."""
    for at in range(min(len(octets), 9)):
        for value in range(256):
            yield octets[:at] + bytes((value,)) + octets[at + 1 :]
        yield octets[:at]
        yield octets[: at + 1] + octets[at:]
    yield octets + b"\x00"


def test_the_generated_codec_reads_and_writes_the_same_octets():
    """COER from cgen beside the oracle: the worked octets both ways, the refused ones, and every change
    of one octet of each. The generated decoder has no value for an alternative that a later version
    added, and says so: that is P_E_LIMIT (5), and a tag that is badly spelled is not."""
    from bcir.tests.test_asn1_cgen import _schema_codec

    for name, module in _GENERATED:
        tags, body = _MODULES[module]
        kind = compile_module(_module(tags, body), "x696").module.types[name]
        rows = [(value, _octets(spaced)) for _c, row, value, spaced in _WORKED if row == name]
        run = _schema_codec(_module(tags, body), name, [cgen.COER], [value for value, _ in rows])
        if run is None:
            return
        wrote = run([f"enc coer {i}" for i in range(len(rows))])
        assert wrote == [f"OK {octets.hex()}" for _, octets in rows], (name, wrote)
        probes = {probe for _, octets in rows for probe in _changed(octets)}
        probes |= {_octets(spaced) for _c, row, spaced, *_w in _REFUSED + _LATER if row == name}
        probes = sorted(probes)
        read = run([f"dec coer 65536 {probe.hex()}" for probe in probes])
        for probe, reply in zip(probes, read):
            try:
                value = decode_oer(kind, probe, rules=CANONICAL)
                want = encode_oer(kind, value).hex()
            except Asn1Error as refusal:
                assert reply.startswith("ERR "), (name, probe.hex(), str(refusal), reply)
                misspelt = "(X.696 8.7.2" in str(refusal)
                assert not misspelt or reply != "ERR 5", (name, probe.hex(), str(refusal), reply)
                continue
            if has_later(value):
                assert reply == "ERR 5", (name, probe.hex(), value, reply)
                continue
            assert reply.split()[0] == "OK" and reply.split()[-1] == want, (
                name,
                probe.hex(),
                reply,
            )

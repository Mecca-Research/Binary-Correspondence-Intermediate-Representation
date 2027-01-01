"""Fixed views (`bcir/asn1/views.py`): a field of an encoding read where it lies.

The places are held to the oracle from both sides. Its encoder says what stands where: each field of each value is
read back from the octets. Its decoder says what an encoding is: `check` accepts exactly what the decoder accepts,
over every bit turned and every cut. Where a compiler is at hand the header that is written answers as the rules in
Python do, under ASan and UBSan.
"""

from __future__ import annotations

import random

from bcir.asn1 import placement, tool, views
from bcir.asn1.layout import layout
from bcir.asn1.tags import Asn1Error
from bcir.frontends.asn1 import compile_module

_SRC = """V DEFINITIONS AUTOMATIC TAGS ::= BEGIN
Rec ::= SEQUENCE {
  kind   ENUMERATED { a(1), b(5), c(9) },
  on     BOOLEAN,
  small  INTEGER (0..200),
  word   INTEGER (0..70000),
  near   INTEGER (-5..5),
  far    INTEGER (-9223372036854775808..9223372036854775807),
  id     OCTET STRING (SIZE (3)),
  in     Inner
}
Inner ::= SEQUENCE { x INTEGER (-100..100), y INTEGER (0..18446744073709551615) }
Ten ::= SEQUENCE (SIZE (5)) OF INTEGER (0..999)
Neg ::= SEQUENCE (SIZE (7)) OF INTEGER (-3..40000)
One ::= SEQUENCE (SIZE (300)) OF INTEGER (1..2)
Wide ::= SEQUENCE (SIZE (3)) OF INTEGER (-2147483648..2147483647)

Optional ::= SEQUENCE { a INTEGER (0..7), b BOOLEAN OPTIONAL }
Defaulted ::= SEQUENCE { a INTEGER (0..7) DEFAULT 1 }
Later ::= SEQUENCE { a INTEGER (0..7), ... }
Open ::= SEQUENCE { a INTEGER }
Half ::= SEQUENCE { a INTEGER (0..MAX) }
Grown ::= SEQUENCE { a INTEGER (0..7, ...) }
Big ::= SEQUENCE { a ENUMERATED { low(0), high(128) } }
More ::= SEQUENCE { a ENUMERATED { low, ... } }
Loose ::= SEQUENCE { a OCTET STRING (SIZE (1..4)) }
Said ::= SEQUENCE { a UTF8String (SIZE (4)) }
Huge ::= SEQUENCE { a INTEGER (0..18446744073709551616) }
Named ::= SEQUENCE { check INTEGER (0..7) }
Twice ::= SEQUENCE { a-b INTEGER (0..7), in SEQUENCE { x BOOLEAN }, in-x BOOLEAN }
Sized ::= SEQUENCE (SIZE (1..4)) OF INTEGER (0..7)
Stretch ::= SEQUENCE (SIZE (4, ...)) OF INTEGER (0..7)
Same ::= SEQUENCE (SIZE (4)) OF INTEGER (5..5)
Truths ::= SEQUENCE (SIZE (4)) OF BOOLEAN
Long ::= SEQUENCE (SIZE (70000)) OF INTEGER (0..7)
Fat ::= SEQUENCE (SIZE (4)) OF INTEGER (0..8589934591)
END
"""

_REC = [
    {"kind": 5, "on": True, "small": 200, "word": 70000, "near": -5, "far": -(1 << 63), "id": b"\x00\xff\x7f",
     "in": {"x": -100, "y": (1 << 64) - 1}},
    {"kind": 1, "on": False, "small": 0, "word": 0, "near": 5, "far": (1 << 63) - 1, "id": b"abc",
     "in": {"x": 100, "y": 0}},
    {"kind": 9, "on": True, "small": 7, "word": 65536, "near": 0, "far": -1, "id": b"\x01\x02\x03",
     "in": {"x": -1, "y": 1 << 63}},
]  # fmt: skip

_ARRAYS = {
    "Ten": [[0, 999, 512, 1, 998], [0, 0, 0, 0, 0], [999, 999, 999, 999, 999]],
    "Neg": [[-3, 40000, 0, -1, 1, 39999, 12345], [-3] * 7, [40000] * 7],
    "One": [[1 + (i * 7 % 2) for i in range(300)], [2] * 300],
    "Wide": [[-(1 << 31), (1 << 31) - 1, -1], [0, 1, 2]],
}
_RULES = {"uper": "uper", "coer": "coer"}


def _types() -> dict:
    return compile_module(_SRC).types


def _accepts(kind, data: bytes, rule: str) -> bool:
    try:
        tool.decode(kind, data, rule)
    except Asn1Error:
        return False
    return True


def _near(octets: bytes):
    """What is near an encoding: each bit turned, each cut, and an octet more."""
    for bit in range(8 * len(octets)):
        turned = bytearray(octets)
        turned[bit // 8] ^= 0x80 >> (bit % 8)
        yield bytes(turned)
    for cut in range(len(octets)):
        yield octets[:cut]
    yield octets + b"\x00"


def _with_element(view, octets: bytes, i: int, bits: int) -> bytes:
    """An array's encoding with other bits for the element `i`."""
    whole = int.from_bytes(octets, "big")
    shift = 8 * len(octets) - view.first - (i + 1) * view.bits
    kept = whole & ~(((1 << view.bits) - 1) << shift)
    return (kept | bits << shift).to_bytes(len(octets), "big")


def _field(value: dict, path: str):
    for name in path.split(".")[1:]:
        value = value[name]
    return value


def test_each_field_of_a_record_is_read_at_its_place():
    types = _types()
    view = views.record_view(types, "Rec", prefix="v_")
    assert view.rule == "coer" and view.octets == 1 + 1 + 1 + 4 + 1 + 8 + 3 + 1 + 8
    assert [(f.path, f.at, f.octets, f.kind) for f in view.fields] == [
        ("Rec.kind", 0, 1, "item"),
        ("Rec.on", 1, 1, "truth"),
        ("Rec.small", 2, 1, "unsigned"),
        ("Rec.word", 3, 4, "unsigned"),
        ("Rec.near", 7, 1, "signed"),
        ("Rec.far", 8, 8, "signed"),
        ("Rec.id", 16, 3, "octets"),
        ("Rec.in.x", 19, 1, "signed"),
        ("Rec.in.y", 20, 8, "unsigned"),
    ]
    assert [f.name for f in view.fields][-2:] == ["in_x", "in_y"]
    for value in _REC:
        octets = tool.encode(types["Rec"], value, "coer")
        assert view.check(octets)
        for f in view.fields:
            assert view.get(octets, f.path) == _field(value, f.path), f.path
    # the types that `placement` places under COER, over their tapes
    placed = placement.types()
    for root, count in (("RingRecord", 64), ("Sample", 64)):
        view = views.view(placed, root, prefix="v_")
        for value, octets in zip(
            placement._values(root, count), placement.encodings(root, count, "COER")
        ):
            assert view.check(octets)
            assert all(view.get(octets, f.path) == _field(value, f.path) for f in view.fields)


def test_a_record_is_checked_as_its_decoder_checks_it():
    types = _types()
    view = views.record_view(types, "Rec", prefix="v_")
    refused = 0
    for value in _REC:
        for octets in _near(tool.encode(types["Rec"], value, "coer")):
            said = view.check(octets)
            assert said == _accepts(types["Rec"], octets, "coer"), octets.hex()
            refused += not said
    # an item that the enumeration has not, a truth that X.696 9.2 has not, a number beyond its bounds, a length
    assert refused > 100
    good = tool.encode(types["Rec"], _REC[0], "coer")
    for at, octet in ((0, 2), (1, 0x01), (2, 201), (7, 6), (19, 0x9B)):
        bad = good[:at] + bytes([octet]) + good[at + 1 :]
        assert not view.check(bad) and not _accepts(types["Rec"], bad, "coer"), at


def test_an_array_is_read_where_its_elements_lie():
    types = _types()
    shapes = {
        ("Ten", "uper"): (7, 10, 0), ("Ten", "coer"): (2 + 5 * 2, 16, 16),
        ("Neg", "uper"): (14, 16, 0), ("Neg", "coer"): (2 + 7 * 4, 32, 16),
        ("One", "uper"): (38, 1, 0), ("One", "coer"): (3 + 300, 8, 24),
        ("Wide", "coer"): (2 + 3 * 4, 32, 16),
    }  # fmt: skip
    for (root, rule), (octets, bits, first) in shapes.items():
        view = views.array_view(types, root, prefix="v_", rule=rule)
        assert (view.octets, view.bits, view.first, view.count) == (
            octets,
            bits,
            first,
            len(_ARRAYS[root][0]),
        )
        for value in _ARRAYS[root]:
            written = tool.encode(types[root], value, _RULES[rule])
            assert len(written) == view.octets and view.check(written)
            assert view.read(written) == value
            assert [view.at(written, i) for i in (0, view.count - 1)] == [value[0], value[-1]]
            for near in _near(written):
                assert view.check(near) == _accepts(types[root], near, _RULES[rule]), (
                    root,
                    rule,
                    near.hex(),
                )
    # six bits stand behind the last element of Ten under UPER, and are zeros; a number above its bound is none
    view = views.array_view(types, "Ten", prefix="v_")
    ten = tool.encode(types["Ten"], _ARRAYS["Ten"][0], "uper")
    assert not view.check(ten[:-1] + bytes([ten[-1] | 0x01]))
    assert not view.check(bytes([0xFF, 0xFF]) + ten[2:])
    # the first number above the bound, in the first element and in the last, is none; the bound itself is one
    for root in ("Ten", "Neg"):
        view = views.array_view(types, root, prefix="v_")
        written = tool.encode(types[root], _ARRAYS[root][0], "uper")
        for i in (0, view.count - 1):
            above = _with_element(view, written, i, view.high - view.low + 1)
            assert not view.check(above) and not _accepts(types[root], above, "uper"), (root, i)
            at = _with_element(view, written, i, view.high - view.low)
            assert view.check(at) and view.at(at, i) == view.high
    # the shards that `placement` places under UPER
    placed = placement.types()
    for root in ("Shard12", "Shard17"):
        view = views.view(placed, root, prefix="v_")
        assert view.rule == "uper"
        for value, octets in zip(
            placement._values(root, 4), placement.encodings(root, 4, "CANONICAL-PER-UNALIGNED")
        ):
            assert view.check(octets) and view.read(octets) == value


def test_what_has_no_fixed_place_is_refused_by_name():
    types = _types()
    for root, rule, words in (
        ("Optional", None, "Optional.b is OPTIONAL or has a DEFAULT"),
        ("Defaulted", None, "Defaulted.a is OPTIONAL or has a DEFAULT"),
        ("Later", None, "Later has an extension marker"),
        ("Open", None, "Open.a is a number without two bounds"),
        ("Half", None, "Half.a is a number without two bounds"),
        ("Grown", None, "Grown.a is a number without two bounds"),
        ("Big", None, "Big.a is an enumeration that one octet does not hold"),
        ("More", None, "More.a is an enumeration that one octet does not hold"),
        ("Loose", None, "Loose.a is octets of no fixed size"),
        ("Said", None, "Said.a is a UTF8String, which has no fixed place"),
        ("Huge", None, "Huge.a has bounds beyond 64 bits"),
        ("Named", None, "two fields of Named would have one name in C"),
        ("Twice", None, "two fields of Twice would have one name in C"),
        ("Sized", "uper", "Sized has no fixed SIZE"),
        ("Stretch", "uper", "Stretch has no fixed SIZE"),
        ("Same", "uper", "the elements of Same have one value and no bits"),
        ("Truths", "uper", "the elements of Truths are no numbers"),
        ("Long", "uper", "Long has 64K elements or more"),
        ("Fat", "uper", "the elements of Fat have 33 bits, more than 32"),
        ("Fat", "coer", "the elements of Fat have 64 bits, more than 32"),
        ("Ten", "aper", "an array has a view under uper or coer, not under 'aper'"),
        ("Rec", "uper", "a record has a view under coer, not under 'uper'"),
        ("Missing", None, "no type is called 'Missing'"),
    ):
        try:
            views.view(types, root, prefix="v_", rule=rule)
        except Asn1Error as exc:
            assert words in str(exc), (root, str(exc))
        else:
            raise AssertionError(f"{root} has a view")
    try:
        views.record_view(types, "Rec", prefix="9v")
    except Asn1Error as exc:
        assert "is not a C identifier prefix" in str(exc)
    else:
        raise AssertionError("a prefix that is no identifier was taken")
    # an array of 64K elements has a quantity and words under COER, which nothing writes in fragments
    assert views.array_view(types, "Long", prefix="v_", rule="coer").octets == 4 + 70000


def test_the_extents_are_the_layout_reports():
    types = _types()
    for root, rule in (
        ("Rec", "coer"),
        ("Ten", "uper"),
        ("Ten", "coer"),
        ("One", "coer"),
        ("Neg", "uper"),
    ):
        view = views.view(types, root, prefix="v_", rule=rule)
        report = layout(types[root], rule, root)
        assert report.min_bits == report.max_bits
        assert (report.min_bits + 7) // 8 == view.octets
        rows = {row.path: row for row in report.rows}
        for f in view.fields:
            assert rows[f.path].min_bits == rows[f.path].max_bits == 8 * f.octets
    # a view is refused where the report has other extents than this module reads from the clauses
    view = views.record_view(types, "Rec", prefix="v_")
    for fields, bits in (
        (view.fields, 8 * view.octets + 8),
        ((views.Field("Rec.kind", "kind", 0, 2, "item"),), 224),
    ):
        try:
            views._held_to_the_report(types["Rec"], "Rec", "coer", fields, bits)
        except Asn1Error as exc:
            assert "in the layout report" in str(exc)
        else:
            raise AssertionError("a view apart from the layout report was written")
    # a list of a fixed size has a quantity of a fixed size (X.696 17.2); with an extension marker it has not
    sizes = compile_module(
        "S DEFINITIONS AUTOMATIC TAGS ::= BEGIN\n"
        "A ::= SEQUENCE (SIZE (300)) OF BOOLEAN\nB ::= SEQUENCE (SIZE (300..400, ...)) OF BOOLEAN\n"
        "C ::= SEQUENCE (SIZE (0..4)) OF BOOLEAN\nEND\n"
    ).types
    assert [
        (layout(sizes[n], "coer", n).min_bits, layout(sizes[n], "coer", n).max_bits) for n in "ABC"
    ] == [
        (24 + 2400, 24 + 2400),
        (16 + 2400, None),
        (16, 16 + 32),
    ]
    assert len(tool.encode(sizes["A"], [True] * 300, "coer")) == 303


def test_the_header_is_one_unit_without_anything_beside_it():
    types = _types()
    for root, rule in (("Rec", None), ("Ten", "uper"), ("Neg", "coer")):
        view = views.view(types, root, prefix="v_", rule=rule)
        text = view.header
        assert [line for line in text.splitlines() if line.startswith("#include")] == [
            "#include <stddef.h>",
            "#include <stdint.h>",
        ]
        assert (
            "malloc" not in text
            and "memcpy" not in text
            and " static " not in text.replace("static inline", "")
        )
        assert all(len(line) <= 120 for line in text.splitlines()), max(map(len, text.splitlines()))
        assert text.endswith("#endif\n") and view.header_name.endswith("_view.h")
    assert "#define V_REC_OCTETS 28u" in views.record_view(types, "Rec", prefix="v_").header
    ten = views.array_view(types, "Ten", prefix="v_").header
    assert "#define V_TEN_COUNT 5u" in ten and "#define V_TEN_UPER_OCTETS 7u" in ten


def _sanitized(view, lines: list[bytes]):
    """The header's answers under ASan and UBSan, by the first compiler that has them; None where none has."""
    import shutil

    from bcir.toolchain import host_c_compiler

    flags = ("-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all")
    for cc in dict.fromkeys(c for c in (host_c_compiler(), shutil.which("gcc")) if c):
        try:
            return views.run(view, lines, cc=cc, flags=flags)
        except Asn1Error as exc:
            if "does not compile" not in str(exc):
                raise
            runtime = ("asan", "ubsan", "sanitize", "libclang_rt")
            assert any(word in str(exc) for word in runtime), str(exc)
    return None


def test_the_header_answers_as_the_rules_do():
    types, rng = _types(), random.Random(11)
    cases = [("Rec", None, [tool.encode(types["Rec"], value, "coer") for value in _REC])]
    for root, values in _ARRAYS.items():
        for rule in ("coer",) if root == "Wide" else ("uper", "coer"):
            cases.append(
                (root, rule, [tool.encode(types[root], value, _RULES[rule]) for value in values])
            )
    placed = placement.types()
    cases.append(
        ("Shard17", "uper", list(placement.encodings("Shard17", 4, "CANONICAL-PER-UNALIGNED"))[:2])
    )
    ran = 0
    for root, rule, written in cases:
        source = placed if root.startswith("Shard") else types
        view = views.view(source, root, prefix="v_", rule=rule)
        lines = list(written)
        if view.count and view.rule == "uper" and view.high - view.low + 1 < 1 << view.bits:
            # the first number above the bound, in an element that is read with its group and in the last one
            lines += [
                _with_element(view, written[0], i, view.high - view.low + 1)
                for i in (0, view.count - 1)
            ]
        for octets in written:
            near = list(_near(octets))
            # every bit and every cut of a short encoding; of a shard, some of them
            lines += near if len(near) <= 400 else rng.sample(near, 400 if len(octets) < 64 else 24)
        lines.append(b"")
        got = _sanitized(view, lines)
        if got is None:
            return  # no compiler here, or none with a sanitizer runtime
        want = [views.answer(view, one) for one in lines]
        assert len(got) == len(want)
        for said, expected, octets in zip(got, want, lines):
            assert said == expected, (root, rule, octets.hex()[:80], said[:80], expected[:80])
        assert "refused" in want and any(one != "refused" for one in want)
        ran += 1
    assert ran == len(cases)

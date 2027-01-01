"""IF-16: Protocol Buffers, `bcir/formats/protobuf.py` (docs/BCIR_INTERFACE_PHASE_ROADMAP.md, IF-16).

* **Golden bytes** -- protobuf.dev's "Encoding" examples (150 as `08 96 01`, "testing", an
  embedded message, packed and expanded repeated fields, zigzag, groups), and each scalar type.
* **The language** -- what the specifications refuse, each refused by name: field numbers out of
  range or reserved for the implementation, a name or number twice, a reserved number, an
  unknown type, a map key that cannot be one, an extension outside its ranges, labels and
  options in the wrong syntax, an open enum not starting at zero, an edition outside the
  declared subset; and the scoping rule that resolves a name from the innermost scope out.
* **SI-03, evolution** -- presence (implicit, explicit, legacy required; -0.0 is not the
  default), unknown fields kept in order and re-written, a known field met with the wrong wire
  type kept as unknown, packed and expanded read alike, open and closed enums (a closed enum's
  unknown value kept unknown, a map entry holding one kept whole), `oneof` last-wins and
  clearing, singular messages merged, map entries' absent key or value and later duplicates,
  MessageSet items, and required fields.
* **The reference implementation's varint rules** -- ten octets at most, 32-bit fields read from
  a varint's low 32 bits, a bool from any non-zero varint.
* **Totality** -- mutated encodings end in a value or a `ProtoError`, never another exception.
* **The official conformance suite** -- when a built runner is named (`BCIR_PROTOBUF_CONFORMANCE`
  = a directory `tools/formats/protobuf_conformance.py --build` made), the suite passes over the
  declared binary subset. CI's protobuf job builds the runner and requires it.

`tools/testing/faults/protobuf.json` breaks each of these.
"""

from __future__ import annotations

import math
import os
import random
import subprocess
import sys

from bcir.formats import protobuf as P

_THOROUGH = os.environ.get("BCIR_THOROUGH") == "1"
_CONFORMANCE = os.environ.get("BCIR_PROTOBUF_CONFORMANCE", "")
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _refused(fn, *fragments):
    try:
        fn()
    except P.ProtoError as exc:
        for f in fragments:
            assert f in str(exc), (f, str(exc))
        return exc
    raise AssertionError(f"not refused: {fragments}")


def _pool(text: str, name: str = "t.proto", **more) -> P.Pool:
    files = {name: text, **more}
    pool = P.Pool(lambda n: files[n])
    return pool.add(name)


def _value(pool: P.Pool, type_name: str, **fields) -> P.Value:
    m = pool.message(type_name)
    v = P.Value(m)
    for k, x in fields.items():
        v.set(m.by_name[k], x)
    return v


def _hex(pool, v) -> str:
    return P.encode(pool, v).hex()


ENCODING = """
syntax = "proto2";
package t;
message Test1 { optional int32 a = 1; }
message Test2 { optional string b = 2; }
message Test3 { optional Test1 c = 3; }
message Test4 { optional string d = 4; repeated int32 e = 5 [packed = true]; }
message Test5 { repeated int32 f = 6; optional sint32 h = 7; optional group G = 8 { optional int32 x = 1; } }
"""


def test_the_encoding_guides_examples():
    pool = _pool(ENCODING)
    assert _hex(pool, _value(pool, "t.Test1", a=150)) == "089601"
    assert _hex(pool, _value(pool, "t.Test2", b="testing")) == "120774657374696e67"
    inner = _value(pool, "t.Test1", a=150)
    assert _hex(pool, _value(pool, "t.Test3", c=inner)) == "1a03089601"
    assert _hex(pool, _value(pool, "t.Test4", d="hello", e=[1, 2, 3])) == "220568656c6c6f2a03010203"
    g = _value(pool, "t.Test5.G", x=1)
    assert _hex(pool, _value(pool, "t.Test5", f=[3, 270], h=-2, g=g)) == "3003308e02380343080144"
    _refused(
        lambda: P.decode(pool, "t.Test5", bytes.fromhex("4308010c")), "group 8 ends as group 1"
    )
    _refused(lambda: P.decode(pool, "t.Test5", bytes.fromhex("430801")), "group 8 has no end")
    for type_name, hexed in (
        ("t.Test1", "089601"),
        ("t.Test3", "1a03089601"),
        ("t.Test4", "220568656c6c6f2a03010203"),
    ):
        assert _hex(pool, P.decode(pool, type_name, bytes.fromhex(hexed))) == hexed


SCALARS = """
syntax = "proto3";
package s;
message S {
  int32 i32 = 1; int64 i64 = 2; uint32 u32 = 3; uint64 u64 = 4; sint32 s32 = 5; sint64 s64 = 6;
  fixed32 f32 = 7; fixed64 f64 = 8; sfixed32 sf32 = 9; sfixed64 sf64 = 10; bool b = 11;
  float fl = 12; double d = 13; string s = 14; bytes by = 15;
}
"""


def test_each_scalar_type_is_written_as_the_encoding_guide_says():
    pool = _pool(SCALARS)
    for name, value, hexed in (
        ("i32", -1, "08ffffffffffffffffff01"),  # a negative int32 is ten octets
        ("i64", -2, "10feffffffffffffffff01"),
        ("u32", 1 << 31, "1880808080 08".replace(" ", "")),
        ("u64", (1 << 64) - 1, "20ffffffffffffffffff01"),
        ("s32", -1, "2801"),
        ("s64", -(1 << 63), "30ffffffffffffffffff01"),
        ("f32", 1, "3d01000000"),
        ("f64", 2, "410200000000000000"),
        ("sf32", -2, "4dfeffffff"),
        ("sf64", -3, "51fdffffffffffffff"),
        ("b", True, "5801"),
        ("fl", 1.5, "650000c03f"),
        ("d", -0.5, "69000000000000e0bf"),
        ("s", "é", "7202c3a9"),
        ("by", b"\x00\xff", "7a0200ff"),
    ):
        v = _value(pool, "s.S", **{name: value})
        assert _hex(pool, v) == hexed, name
        assert P.decode(pool, "s.S", bytes.fromhex(hexed)).fields == v.fields, name
    # a float's and a double's bits survive a read and a write untouched, signalling NaNs included
    for hexed in ("650100c07f", "650100807f", "65ffffffff", "690100000000 00f07f".replace(" ", "")):
        raw = bytes.fromhex(hexed)
        assert P.encode(pool, P.decode(pool, "s.S", raw)) == raw, hexed


def test_the_reference_varint_rules():
    pool = _pool(SCALARS)
    # 32-bit fields read a varint's low 32 bits; a bool any non-zero varint; ten octets at most
    assert P.decode(pool, "s.S", bytes.fromhex("08ffffffff0f")).fields == {1: -1}
    assert P.decode(pool, "s.S", bytes.fromhex("18ffffffffffffffffff01")).fields == {
        3: (1 << 32) - 1
    }
    assert P.decode(pool, "s.S", bytes.fromhex("5802")).fields == {11: True}
    assert P.decode(pool, "s.S", bytes.fromhex("089681808000")).fields == {1: 150}  # padded
    _refused(
        lambda: P.decode(pool, "s.S", bytes.fromhex("08ffffffffffffffffffff01")),
        "longer than ten octets",
    )
    _refused(lambda: P.decode(pool, "s.S", bytes.fromhex("7202c328")), "not UTF-8")
    for hexed, fragment in (
        ("00", "field number 0"),
        ("0f", "wire type 7"),
        (
            "888080808080808000d209",
            "a tag longer than five octets",
        ),  # the suite's BadTag_OverlongVarint
        ("0e", "wire type 6"),
        ("0c", "closes nothing"),
        ("0b", "group 1 has no end"),
        ("0b14", "group 1 ends as group 2"),
        ("08", "runs past the end"),
        ("7205", "passes the 0 octets left"),
        ("3d0100", "fixed32 runs past"),
        ("80808080 10 00".replace(" ", ""), "a tag past 32 bits"),  # field 2**29: past 2**29-1
    ):
        _refused(lambda h=hexed: P.decode(pool, "s.S", bytes.fromhex(h)), fragment)


def test_the_language_refuses_what_the_specifications_refuse():
    for text, fragment in (
        ('syntax = "proto3"; message M { int32 a = 0; }', "outside 1..536870911"),
        ('syntax = "proto3"; message M { int32 a = 536870912; }', "outside 1..536870911"),
        ('syntax = "proto3"; message M { int32 a = 19000; }', "19000..19999"),
        ('syntax = "proto3"; message M { int32 a = 1; int32 b = 1; }', "used twice"),
        ('syntax = "proto3"; message M { int32 a = 1; string a = 2; }', "defined twice"),
        ('syntax = "proto3"; message M { reserved 2 to 5; int32 a = 3; }', "is reserved"),
        ('syntax = "proto3"; message M { reserved "a"; int32 a = 3; }', "name a is reserved"),
        ('syntax = "proto3"; message M { Nope a = 1; }', "Nope is not a defined type"),
        ('syntax = "proto3"; message M { map<float, int32> m = 1; }', "a map key is"),
        ('syntax = "proto3"; message M { map<bytes, int32> m = 1; }', "a map key is"),
        ('syntax = "proto3"; enum E { A = 1; }', "first value is zero"),
        ('syntax = "proto3"; message M { required int32 a = 1; }', "required is proto2's"),
        (
            'syntax = "proto3"; message M { repeated int32 a = 1 [default = 2]; }',
            "no explicit default",
        ),
        ('edition = "2023"; message M { optional int32 a = 1; }', "no optional label"),
        (
            'edition = "2023"; message M { repeated int32 a = 1 [packed = true]; }',
            "features.repeated_field_encoding",
        ),
        (
            'syntax = "proto2"; message M { optional int32 a = 1 [features.field_presence = IMPLICIT]; }',
            "editions option",
        ),
        (
            'edition = "2023"; message M { int32 a = 1 [features.field_presence = SOMETIMES]; }',
            "no feature value",
        ),
        ('edition = "2026"; message M { int32 a = 1; }', "outside this profile's editions"),
        ('syntax = "proto4";', "neither proto2 nor proto3"),
        ('syntax = "proto2"; message M { int32 a = 1; }', "proto2 fields have one"),
        (
            'syntax = "proto2"; message M { extensions 10 to 20; } extend M { optional int32 x = 5; }',
            "outside",
        ),
        (
            'syntax = "proto2"; message M { extensions 10 to 20; } extend M { optional int32 x = 10; optional int32 y = 10; }',
            "used twice",
        ),
        (
            'syntax = "proto2"; message M { extensions 10 to 20; optional int32 a = 15; }',
            "inside an extension range",
        ),
        ('syntax = "proto2"; enum E { A = 1; B = 1; }', "without allow_alias"),
        (
            'syntax = "proto2"; message M { optional E e = 1 [default = C]; } enum E { A = 1; }',
            "no value of",
        ),
        (
            'syntax = "proto2"; message M { optional int32 a = 1 [default = 3000000000]; }',
            "outside int32",
        ),
        ('syntax = "proto2"; message M { required int32 a = 1; } message M { }', "defined twice"),
        (
            'syntax = "proto2"; enum E { A = 1; } message M { map<int32, E> m = 1; }',
            "starts at zero",
        ),
        ('syntax = "proto3"; message M { int32 a = 1 }', "expected ';'"),
        ('syntax = "proto3"; message M { int32 a = 08; }', "is no token"),
        ('syntax = "proto3"; message M { string s = 1 [default = "\\q"]; }', "unknown escape"),
        ('syntax = "proto3"; $', "begins no token"),
        ('syntax = "proto3"; ' + "message M { " * 70 + "}" * 70, "nested at most 64 deep"),
        ('syntax = "proto3"; message M { oneof o { } }', "has no field"),
        (
            'syntax = "proto2"; message M { option message_set_wire_format = true; optional int32 a = 1; }',
            "MessageSet",
        ),
        (
            'syntax = "proto3"; enum E { option allow_alias = true; A = 0; B = 0; } message M { E e = 1; }',
            "",
        ),
    ):
        if fragment:
            _refused(lambda t=text: _pool(t), fragment)
        else:
            _pool(text)
    _refused(
        lambda: _pool(
            'syntax = "proto3"; import "b.proto";',
            **{"b.proto": 'syntax = "proto3"; import "t.proto";'},
        ),
        "import cycle",
    )
    _refused(lambda: P.Pool().add("t.proto", 'import "x.proto";'), "no loader")


def test_names_resolve_from_the_innermost_scope_outward():
    pool = _pool("""
syntax = "proto3";
package a.b;
message Foo { message Bar { int32 x = 1; } Bar inner = 1; }
message Bar { string y = 1; }
message Use {
  Bar outer = 1;          // a.b.Bar: Use defines no Bar
  .a.b.Bar full = 3;      // fully qualified
  message Foo { int32 z = 1; }
  Foo shadow = 4;         // a.b.Use.Foo: the innermost scope wins, wherever it is declared
}
message Other { Foo.Bar nested = 1; b.Foo also = 2; }  // a.b.Foo.Bar; b binds the package a.b
""")
    use, other = pool.message("a.b.Use"), pool.message("a.b.Other")
    assert [use.fields[i].type_name for i in (1, 3, 4)] == ["a.b.Bar", "a.b.Bar", "a.b.Use.Foo"]
    assert [other.fields[i].type_name for i in (1, 2)] == ["a.b.Foo.Bar", "a.b.Foo"]
    # Foo.Bar binds Foo to the innermost a.b.Use.Foo, which has no Bar: refused, not searched further
    _refused(
        lambda: _pool("""
syntax = "proto3";
package a.b;
message Foo { message Bar { int32 x = 1; } }
message Use { message Foo { int32 z = 1; } Foo.Bar nested = 2; }
"""),
        "Foo.Bar is not a defined type",
    )


PRESENCE = """
edition = "2023";
package p;
message M {
  int32 implicit = 1 [features.field_presence = IMPLICIT];
  int32 explicit = 2;
  float f = 3 [features.field_presence = IMPLICIT];
  M child = 4;
  repeated int32 packed = 5;
  repeated int32 expanded = 6 [features.repeated_field_encoding = EXPANDED];
  Open open = 7;
  Closed closed = 8;
  repeated Closed closed_list = 9 [features.repeated_field_encoding = EXPANDED];
  repeated Closed closed_packed = 10;
  map<int32, Closed> closed_map = 11;
  map<string, int32> m = 12;
  oneof choice { int32 c1 = 13; M c2 = 14; string c3 = 15; }
  int32 req = 16 [features.field_presence = LEGACY_REQUIRED];
  M delimited = 17 [features.message_encoding = DELIMITED];
}
enum Open { OPEN_ZERO = 0; OPEN_ONE = 1; }
enum Closed { option features.enum_type = CLOSED; CLOSED_ZERO = 0; CLOSED_ONE = 1; CLOSED_TWO = 2; }
"""


def test_a_default_past_every_double_is_infinite():
    """As `strtod` has it, by which `protoc` reads a number that is no integer of 64 bits."""
    digits = "9" * 400
    for text, value in ((digits, math.inf), ("1e400", math.inf), ("9" * 30, 1e30)):
        for sign, expected in (("", value), ("-", -value)):
            for kind in ("float", "double"):
                pool = P.Pool().add(
                    "a.proto",
                    f'syntax = "proto2"; message M {{ optional {kind} d = 1 [default = {sign}{text}]; }}',
                )
                assert pool.message("M").by_name["d"].default == expected, (sign, text[:9], kind)


def test_si03_presence_and_defaults():
    pool = _pool(PRESENCE)
    req = {"req": 0}
    v = _value(pool, "p.M", **req)
    v.fields[1] = 0  # placed directly: an implicit field holding its default is still not written
    assert _hex(pool, v) == "800100"
    # an implicit field read or set at its default is absent from the value, as in C++
    assert P.decode(pool, "p.M", bytes.fromhex("0800800100")).fields == {16: 0}
    assert _value(pool, "p.M", implicit=0, **req) == P.decode(pool, "p.M", bytes.fromhex("800100"))
    assert _hex(pool, _value(pool, "p.M", implicit=0, explicit=0, **req)) == "1000" + "8001" + "00"
    assert _hex(pool, _value(pool, "p.M", implicit=5, **req)) == "0805" + "800100"
    assert _hex(pool, _value(pool, "p.M", f=0.0, **req)) == "800100"
    assert (
        _hex(pool, _value(pool, "p.M", f=-0.0, **req)) == "1d00000080" + "800100"
    )  # -0.0 is not the default
    _refused(lambda: P.encode(pool, _value(pool, "p.M")), "required field req is missing")
    _refused(lambda: P.decode(pool, "p.M", b""), "required field req is missing")
    assert P.decode(pool, "p.M", b"", check=False).fields == {}
    child = _value(pool, "p.M", **req)
    assert _hex(pool, _value(pool, "p.M", child=child, **req)) == "2203800100" + "800100"
    assert (
        _hex(pool, _value(pool, "p.M", delimited=child, **req)) == "800100" + "8b01800100" + "8c01"
    )


def test_si03_unknown_fields_wire_types_and_packing():
    pool = _pool(PRESENCE)
    base = bytes.fromhex("800100")
    # unknown fields are kept in order and written after the known ones
    raw = bytes.fromhex("f80701") + bytes.fromhex("0805") + bytes.fromhex("fa0702aabb") + base
    v = P.decode(pool, "p.M", raw)
    assert bytes(v.unknown) == bytes.fromhex("f80701fa0702aabb")
    assert P.encode(pool, v) == bytes.fromhex("0805800100f80701fa0702aabb")
    # known fields are written in field-number order, whatever order they came in
    assert P.encode(pool, P.decode(pool, "p.M", bytes.fromhex("8001000805"))) == bytes.fromhex(
        "0805800100"
    )
    # a known field met with the wrong wire type is kept as unknown
    v = P.decode(pool, "p.M", bytes.fromhex("0d01000000") + base)
    assert 1 not in v.fields and bytes(v.unknown) == bytes.fromhex("0d01000000")
    # packed and expanded both read, for either encoding the field declares; each writes its own
    v = P.decode(pool, "p.M", bytes.fromhex("28012a020203300432020506") + base)
    assert v.fields[5] == [1, 2, 3] and v.fields[6] == [4, 5, 6]
    assert P.encode(pool, v) == bytes.fromhex("2a03010203300430053006800100")


def test_si03_enums_open_and_closed():
    pool = _pool(PRESENCE)
    base = bytes.fromhex("800100")
    v = P.decode(pool, "p.M", bytes.fromhex("3863") + base)  # an open enum keeps an unknown value
    assert v.fields[7] == 99 and not v.unknown
    v = P.decode(
        pool, "p.M", bytes.fromhex("4063") + base
    )  # a closed one moves it to unknown fields
    assert 8 not in v.fields and bytes(v.unknown) == bytes.fromhex("4063")
    # re-encoded from its int32, as C++ does: 2**32 + 99 is the unknown value 99
    notes: list = []
    v = P.decode(pool, "p.M", bytes.fromhex("40e380808010") + base, notes=notes)
    assert bytes(v.unknown) == bytes.fromhex("4063") and notes == ["enum-wide"]
    v = P.decode(pool, "p.M", bytes.fromhex("480148634802") + base)
    assert v.fields[9] == [1, 2] and bytes(v.unknown) == bytes.fromhex("4863")
    v = P.decode(
        pool, "p.M", bytes.fromhex("5203016302") + base
    )  # packed: the unknown one unpacked
    assert v.fields[10] == [1, 2] and bytes(v.unknown) == bytes.fromhex("5063")
    v = P.decode(pool, "p.M", bytes.fromhex("5a04080110635a0408021002") + base)
    assert v.fields[11] == {2: 2} and bytes(v.unknown) == bytes.fromhex(
        "5a0408011063"
    )  # the whole entry


def test_si03_oneof_merging_and_maps():
    pool = _pool(PRESENCE)
    base = bytes.fromhex("800100")
    v = P.decode(pool, "p.M", bytes.fromhex("68017a0161") + base)  # the last member wins
    assert v.fields.get(15) == "a" and 13 not in v.fields and v.which(0) == 15
    # a singular message met twice is merged; in a oneof, merged while it stays the member
    v = P.decode(pool, "p.M", bytes.fromhex("2202080522021007") + base, check=False)
    assert v.fields[4].fields == {1: 5, 2: 7}
    v = P.decode(pool, "p.M", bytes.fromhex("72020805680172021007") + base, check=False)
    assert v.fields[14].fields == {2: 7} and 13 not in v.fields
    # a map entry's absent key or value is its default; a later duplicate wins
    v = P.decode(pool, "p.M", bytes.fromhex("62050a016110016202100962050a01611003") + base)
    assert v.fields[12] == {"a": 3, "": 9}
    # an entry is written with its key and its value, defaults included
    assert P.encode(pool, v).hex() == "62040a00100962050a01611003800100"
    # an entry is read as C++ reads one: a field besides key and value is dropped and noted (upb
    # would keep the whole entry unknown: a declared divergence of the reference implementations)
    notes: list = []
    v = P.decode(pool, "p.M", bytes.fromhex("62070a016218021005") + base, notes=notes)
    assert v.fields[12] == {"b": 5} and not v.unknown and notes == ["map-entry-extra"]
    _refused(lambda: P.decode(pool, "p.M", bytes.fromhex("62020c00") + base), "inside a map entry")
    # deterministic encoding writes entries in key order, whatever order the map was built in
    m = _value(pool, "p.M", req=0, m={"b": 1, "a": 2})
    assert P.encode(pool, m).hex().startswith("62050a0162")
    assert P.encode(pool, m, deterministic=True).hex().startswith("62050a0161")
    # a map's value message is length-prefixed even where the file's messages are delimited
    d = _pool(
        'edition = "2023"; option features.message_encoding = DELIMITED;'
        " message V { int32 x = 1; } message N { map<int32, V> m = 1; }"
    )
    assert _hex(d, _value(d, "N", m={1: _value(d, "V", x=2)})) == "0a06080112020802"
    assert P.decode(d, "N", bytes.fromhex("0a06080112020802")).fields[1][1].fields == {1: 2}
    p3 = _pool('syntax = "proto3"; message N { map<int32, int32> m = 1; }')
    assert _hex(p3, _value(p3, "N", m={0: 0})) == "0a0408001000"  # implicit key and value, written


MESSAGE_SET = """
syntax = "proto2";
package ms;
message Set { option message_set_wire_format = true; extensions 4 to max; }
message Item { optional string s = 25; extend Set { optional Item ext = 1547769; } }
"""


def test_messageset_items_and_extensions():
    pool = _pool(MESSAGE_SET)
    item = _value(pool, "ms.Item", s="x")
    v = P.Value(pool.message("ms.Set"))
    v.set(pool.extensions["ms.Set"][1547769], item)
    raw = P.encode(pool, v)
    assert raw.hex() == "0b10f9bb5e1a04ca0101780c"
    assert P.decode(pool, "ms.Set", raw) == v
    # type_id after the message reads alike; an unknown type_id is kept as an unknown item
    swapped = bytes.fromhex("0b1a04ca01017810f9bb5e0c")
    assert P.decode(pool, "ms.Set", swapped) == v
    unknown = bytes.fromhex("0b10011a000c")
    assert bytes(P.decode(pool, "ms.Set", unknown).unknown) == unknown


def _random_m(pool, rng, depth=0):
    m = pool.message("p.M")
    v = P.Value(m)
    v.set(m.by_name["req"], rng.randint(-5, 5))
    if rng.random() < 0.5:
        v.set(m.by_name["implicit"], rng.randint(-(1 << 31), (1 << 31) - 1))
    if rng.random() < 0.5:
        v.set(m.by_name["packed"], [rng.randint(-9, 300) for _ in range(rng.randint(0, 5))])
    if rng.random() < 0.5:
        v.set(m.by_name["closed_list"], [rng.choice([1, 2]) for _ in range(rng.randint(0, 3))])
    if rng.random() < 0.4:
        v.set(m.by_name["m"], {f"k{rng.randint(0, 9)}": rng.randint(0, 99) for _ in range(3)})
    if rng.random() < 0.4:
        v.set(m.by_name["c3"], "x" * rng.randint(0, 5))
    if depth < 3 and rng.random() < 0.4:
        v.set(m.by_name["child"], _random_m(pool, rng, depth + 1))
    if depth < 3 and rng.random() < 0.3:
        v.set(m.by_name["delimited"], _random_m(pool, rng, depth + 1))
    return v


def test_round_trips_and_the_decoder_is_total_on_mutations():
    pool = _pool(PRESENCE)
    rng = random.Random(2008)
    for _ in range(400 if _THOROUGH else 150):
        v = _random_m(pool, rng)
        raw = P.encode(pool, v)
        assert P.decode(pool, "p.M", raw) == v
        bad = bytearray(raw)
        for _ in range(rng.randint(1, 3)):
            k = rng.randrange(len(bad))
            bad[k] = rng.choice([0, 0x80, 0xFF, 0x0B, 0x0C, rng.randrange(256)])
        try:
            P.decode(pool, "p.M", bytes(bad), check=rng.random() < 0.5)
        except P.ProtoError:
            pass
    _refused(lambda: P.decode(pool, "p.M", b"\x0b" * 101 + b"\x0c" * 101), "nesting past 100")
    # the reference implementation's limit: 100 nested messages read, 101 refused
    raw = b""
    for _ in range(100):
        raw = b"\x22" + _uvarint(len(raw)) + raw
    assert P.decode(pool, "p.M", raw, check=False).fields
    _refused(
        lambda: P.decode(pool, "p.M", b"\x22" + _uvarint(len(raw)) + raw, check=False),
        "nesting past 100",
    )


def _uvarint(n: int) -> bytes:
    out = bytearray()
    while n >= 0x80:
        out.append(n & 0x7F | 0x80)
        n >>= 7
    return bytes(out + bytes([n]))


def test_the_conformance_suite_passes_over_the_declared_subset():
    if not _CONFORMANCE:
        return
    done = subprocess.run(
        [
            sys.executable,
            os.path.join(_ROOT, "tools", "formats", "protobuf_conformance.py"),
            "--run",
            _CONFORMANCE,
        ],
        capture_output=True,
        timeout=3600,
    )
    out = done.stdout.decode("utf-8", "replace")
    assert done.returncode == 0 and out.rstrip().endswith("PASS"), out[-4000:]


def test_ci_builds_the_pinned_runner_and_requires_both_gates():
    """One pin (L14): the commit and the upb release the script names are the ones CI's protobuf
    job caches, builds, runs the suite against and installs -- read from both files, never copied.
    The job is the one place the runner is installed, so it is the one place its gates run."""
    import re

    script = os.path.join(_ROOT, "tools", "formats", "protobuf_conformance.py")
    workflow = os.path.join(_ROOT, ".github", "workflows", "ci.yml")
    if not (os.path.isfile(script) and os.path.isfile(workflow)):
        return  # an installed wheel carries neither the script nor the workflow
    with open(script, encoding="utf-8") as fh:
        text = fh.read()
    pin = re.search(r'^PIN = "([0-9a-f]{40})"', text, re.M).group(1)
    upb = re.search(r'^UPB = "([0-9.]+)"', text, re.M).group(1)
    with open(workflow, encoding="utf-8") as fh:
        jobs = re.split(r"\n  (?=[a-z][a-z0-9-]*:\n)", fh.read())
    owners = [j for j in jobs if "protobuf_conformance.py" in j]
    assert len(owners) == 1 and owners[0].startswith("protobuf-conformance:"), (
        "one job owns the rail"
    )
    job = owners[0]
    assert pin in job, "the cache key names the pinned commit"
    for step in (
        "--build build/protobuf-conformance",
        "--run build/protobuf-conformance",
        "--differential build/protobuf-conformance",
    ):
        assert step in job, step
    assert f"protobuf=={upb}" in job, "the differential's upb is the pinned release"

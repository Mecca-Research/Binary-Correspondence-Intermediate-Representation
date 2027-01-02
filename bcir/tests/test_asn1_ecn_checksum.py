"""`#BCIR-CHECKSUM`, which BCIR adds to X.692 (`ecn_bcir`): what each algorithm gives, where an encoder sets it and what
a decoder refuses."""

from __future__ import annotations

import re
import struct
import zlib
from typing import NamedTuple

from bcir.asn1 import ecn_bcir, ecn_codec, module_source
from bcir.asn1.ecn_bcir import ChecksumAlgorithm, Coverage, checksum, checksum_holds
from bcir.asn1.ecn_codec import Codec
from bcir.asn1.ecn_notation import parse_modules
from bcir.asn1.ecn_plan import FRAME_HEADER, Planner
from bcir.asn1.ecn_spec import link
from bcir.asn1.schema import Contained
from bcir.asn1.tlv import Asn1Error
from bcir.asn1.values import value_shown
from bcir.frontends.asn1 import compile_module
from bcir.tests.asn1_x692_bits import _LINE, _VARIES, dock

_ZERO, _INTERNET = ChecksumAlgorithm.ZERO_SUM, ChecksumAlgorithm.INTERNET
_CRC = ChecksumAlgorithm.CRC32

_OCTET = "#INT (0..255)"
_SUM = "sum #BCIR-CHECKSUM ::= { ALGORITHM octets-sum-to-zero }"
#: A second class, for a structure that has a checksum of each kind.
_FRONT = (
    "#Front ::= #BCIR-CHECKSUM front #Front ::= { ALGORITHM octets-sum-to-zero COVERS preceding }"
)
_EXTRA = f"#Extra ::= #CONCATENATION {{ s #BCIR-CHECKSUM, b {_OCTET} }}"


def _codec(text: str, types: str = "", extensions=("checksum",)) -> Codec:
    """The codec for #Load by the set Dock of a module with this body, which imports what it names of the types."""
    imports, modules = "", ()
    if types:
        module = compile_module(f"Harbour DEFINITIONS AUTOMATIC TAGS ::= BEGIN {types} END")
        named = {"Load", *re.findall(r"#([A-Z][A-Za-z]*)", text)} & set(module.module.types)
        imports = f"IMPORTS {', '.join(f'#{name}' for name in sorted(named))} FROM Harbour;"
        modules = (module,)
    text = f"Yard ENCODING-DEFINITIONS ::= BEGIN {imports} {text} END"
    spec = link(text, modules, set(extensions))
    return Planner(spec).codec(spec.structure("Yard", "#Load"), spec.set("Yard", "Dock"))


def _refusal(fn, *args) -> str:
    try:
        got = fn(*args)
    except Asn1Error as refusal:
        return str(refusal)
    return f"taken: {value_shown(got, 400)}"


def line(parts: str, by: str, more: str = "", names: str = "sum | line") -> str:
    """A concatenation with one checksum by an object of that syntax."""
    return dock(
        f"#Load ::= #CONCATENATION {{ {parts} }} sum #BCIR-CHECKSUM ::= {{ ALGORITHM {by} }} {_LINE} {more}",
        names,
    )


class Row(NamedTuple):
    """A specification, the octets of its values, and values and bits that are refused with these words."""

    what: str
    text: str
    octets: tuple = ()
    unwritten: tuple = ()
    unread: tuple = ()
    types: str = ""


#: An open type, whose type `id` tells, with an integer that a structure with a checksum stands for.
_CARGO = (
    "CARGO ::= CLASS { &id INTEGER (0..255), &Type } WITH SYNTAX { NUMBER &id HOLDS &Type } Cargo CARGO ::= { { NUMBER 1 "
    "HOLDS Count } } Count ::= INTEGER (0..255) Load ::= "
)
_SEALED = (
    "#Sealed {< #E >} ::= #CONCATENATION { e #E, s #BCIR-CHECKSUM } sealed {< #E >} #Sealed {< #E >} ::= { ENCODE STRUCTURE "
    f"{{ STRUCTURED WITH line }} WITH {{ sum }} COMPLETED BY PER-BASIC-UNALIGNED }} {_SUM} {_LINE}"
)
_OPEN = dock(
    f"{_SEALED} count #Count ::= {{ ENCODING {{ REPLACE STRUCTURE WITH #Sealed ENCODED BY sealed }} }} "
    "open #OPEN-TYPE ::= { ENCODING-SPACE SIZE 2 MULTIPLE OF octet }",
    "count | open",
)
_REVERSED = "BIT-REVERSAL reverse-bits-in-units"

ROWS = (
    Row("the whole encoding", line(f"a {_OCTET}, s #BCIR-CHECKSUM, b {_OCTET}", "octets-sum-to-zero"),
        (({"a": 1, "b": 2}, "01 fd 02"), ({"a": 0, "b": 0}, "00 00 00"), ({"a": 255, "b": 255}, "ff 02 ff")),
        (({"a": 1, "b": 2, "s": 253}, "a value is given, and only the encoding gives a checksum"),),
        (("01 fc 02", "#Load.s: it is not the checksum of the octets that it covers"), ("01 fd 03", "it is not the checksum"),
         ("01", "its space of 24 bits is longer than the encoding"))),
    Row("RFC 1071, 3", line("w #OCTETS (SIZE (8)), s #BCIR-CHECKSUM", "internet-checksum COVERS whole"),
        (({"w": bytes.fromhex("0001f203f4f5f6f7")}, "00 01 f2 03 f4 f5 f6 f7 22 0d"),)),
    Row("the check value of CRC-32", line("w #OCTETS (SIZE (9)), s #BCIR-CHECKSUM", "crc-32 COVERS preceding"),
        (({"w": b"123456789"}, "31 32 33 34 35 36 37 38 39 cb f4 39 26"),)),
    Row("what stands behind is not covered",
        line(f"a {_OCTET}, s #BCIR-CHECKSUM, b #BOOL", "octets-sum-to-zero COVERS preceding"),
        (({"a": 1, "b": True}, "01 ff 80"), ({"a": 1, "b": False}, "01 ff 00")), unread=(("02 ff 80", "it is not the checksum"),)),
    Row("one that covers the whole is behind one that covers what precedes it",
        line(f"a {_OCTET}, f #Front, s #BCIR-CHECKSUM, b {_OCTET}", "crc-32", _FRONT, "sum | front | line"),
        (({"a": 1, "b": 2}, f"01 ff {zlib.crc32(bytes.fromhex('01ff0000000002')):08x} 02"),),
        unread=(("01 00 82 27 41 9e 02", "#Load.f: it is not the checksum"),)),
    Row("and is refused before one",
        line(f"a {_OCTET}, s #BCIR-CHECKSUM, f #Front", "octets-sum-to-zero", _FRONT, "sum | front | line"),
        unwritten=(({"a": 1}, "a checksum covers the whole encoding, and another one behind it covers that checksum"),),
        unread=(("00 00 00", "another one behind it covers that checksum"),)),
    Row("one for each element", dock(
        f"#Load ::= #REPETITION {{ #Item }} #Item ::= #CONCATENATION {{ a {_OCTET}, f #Front }} {_FRONT} {_LINE} load #REPETITION ::= "
        f"{{ REPETITION-ENCODING {{ REPETITION-SPACE {_VARIES} DETERMINED BY container USING OUTER }} }}", "front | line | load"),
        (([{"a": 1}, {"a": 2}, {"a": 4}], "01 ff 02 fe 04 fc"), ([], "")), unread=(("01 ff 02 fd", "it is not the checksum"),)),
    Row("where an octet begins", line(f"a #BOOL, s #BCIR-CHECKSUM, b {_OCTET}", "octets-sum-to-zero"),
        unwritten=(({"a": True, "b": 2}, "a checksum stands at bit 1, where no octet begins"),),
        unread=(("00 00 00", "a checksum stands at bit 1, where no octet begins"),)),
    Row("over whole octets", line(f"a {_OCTET}, s #BCIR-CHECKSUM, b #BOOL", "octets-sum-to-zero"),
        unwritten=(({"a": 1, "b": True}, "a checksum covers whole octets, and 17 bits are none"),),
        unread=(("01 7f 80", "a checksum covers whole octets, and 17 bits are none"),)),
    Row("over whole octets, where #OUTER adds bits behind elements that the end of the whole ends", line(
        "s #BCIR-CHECKSUM, l #REPETITION { #INT (0..7) }", "octets-sum-to-zero",
        f"list #REPETITION ::= {{ REPETITION-ENCODING {{ REPETITION-SPACE {_VARIES} DETERMINED BY container USING OUTER }} }}",
        "sum | line | list"), unwritten=(({"l": [1, 2]}, "a checksum covers whole octets, and 14 bits are none"),),
        unread=(("d8 28", "a checksum covers whole octets, and 14 bits are none"),)),
    Row("none where the bits end within it", line("a #INTEGER (0..MAX), s #BCIR-CHECKSUM", "octets-sum-to-zero"), (({"a": 5}, "01 05 fa"),),
        unread=(("01 05", "#Load.s: the encoding ends within it"),)),
    # An element that only the padding could be: what was found in it counts for nothing.
    Row("padding is no checksum", dock(
        f"#Load ::= #CONCATENATION {{ a {_OCTET}, s #BCIR-CHECKSUM, o #Extra OPTIONAL-ENCODING #OPTIONAL }} #Extra ::= #CONCATENATION "
        f"{{ f #Front, b #INTEGER (0..MAX) }} {_SUM} {_FRONT} {_LINE} there #OPTIONAL ::= {{ PRESENCE DETERMINED BY container USING OUTER "
        "} outer #OUTER ::= { PADDING MULTIPLE OF dword32 }", "sum | front | line | there | outer"),
        (({"a": 1}, "01 ff 00 00"),), (({"a": 1, "o": {"b": 2}}, "another one behind it covers that checksum"),)),
    Row("a value that leans to the right, whose size follows from that of the checksum", dock(
        f"#Load ::= #CONCATENATION {{ a {_OCTET}, s #BCIR-CHECKSUM }} {_SUM} line #CONCATENATION ::= {{ ENCODING-SPACE SIZE "
        "self-delimiting-values MULTIPLE OF dword32 VALUE-PADDING JUSTIFIED right:0 PRE-PADDING one UNUSED BITS DETERMINED BY "
        "not-needed }", "sum | line"), (({"a": 5}, "ff ff 05 fd"),)),
    Row("what #OUTER adds is not covered", line(
        f"a {_OCTET}, s #BCIR-CHECKSUM", "octets-sum-to-zero",
        "outer #OUTER ::= { PADDING MULTIPLE OF dword32 POST-PADDING one }", "sum | line | outer"),
        (({"a": 1}, "01 ff ff ff"),), unread=(("01 00 00 00", "it is not the checksum"),)),
    # The checksum of the second element is the pattern that ends the list: an encoder knows it only when it reads that back.
    Row("a checksum that says what it is not", dock(
        f"#Load ::= #REPETITION {{ #Item }} #Item ::= #CONCATENATION {{ f #Front, a {_OCTET} }} {_FRONT} {_LINE} load #REPETITION ::= "
        f"{{ REPETITION-ENCODING {{ REPETITION-SPACE {_VARIES} DETERMINED BY pattern PATTERN bits:'11111111'B }} }}",
        "front | line | load"),
        (([{"a": 3}, {"a": 4}], "00 03 fd 04 ff"),), (([{"a": 1}, {"a": 4}], "does not tell the value"),),
        (("00 03 fc 04 ff", "it is not the checksum"),)),
    Row("a complete encoding within another one covers itself (25.1.3)", dock(
        f"{_SEALED} hold #SEQUENCE ::= {{ REPLACE STRUCTURE WITH #Sealed ENCODED BY sealed }}", "hold"),
        (({"a": 1, "s": Contained({"b": 2, "c": 7})}, "01 03 02 07 f7", {"a": 1, "s": bytes.fromhex("3006800102810107")}),),
        unread=(("01 03 02 07 f6", "it is not the checksum"), ("02 03 02 07 f6", "it is not the checksum")),
        types="Load ::= SET { a INTEGER (0..255), s OCTET STRING (CONTAINING Hold) } Hold ::= SEQUENCE { b INTEGER (0..255), "
              "c INTEGER (0..255) }"),
    Row("and so do both, where both have one", dock(
        f"{_SEALED} hold #SEQUENCE ::= {{ REPLACE STRUCTURE WITH #Sealed ENCODED BY sealed }} both {{< #E >}} #Sealed {{< #E >}} ::= {{ "
        "ENCODE STRUCTURE { STRUCTURED WITH line } WITH { sum | hold } COMPLETED BY PER-BASIC-UNALIGNED } all #SET ::= { REPLACE "
        "STRUCTURE WITH #Sealed ENCODED BY both }", "all"),
        (({"a": 1, "s": Contained({"b": 2, "c": 7})}, "01 03 02 07 f7 fc", {"a": 1, "s": bytes.fromhex("3006800102810107")}),),
        unread=(("01 03 02 07 f6 fd", "#Load.e.s(contents).s: it is not the checksum"),
                ("01 03 02 07 f7 fd", "#Load.s: it is not the checksum")),
        types="Load ::= SET { a INTEGER (0..255), s OCTET STRING (CONTAINING Hold) } Hold ::= SEQUENCE { b INTEGER (0..255), "
              "c INTEGER (0..255) }"),
    Row("an open type whose type is told before it", _OPEN,
        (({"id": 1, "v": Contained(5)}, "01 05 fa", {"id": 1, "v": b"\x02\x01\x05"}),), unread=(("01 05 fb", "it is not the checksum"),),
        types=_CARGO + "SEQUENCE { id CARGO.&id ({Cargo}), v CARGO.&Type ({Cargo}{@id}) }"),
    Row("and one whose type is told behind it", _OPEN,
        unwritten=(({"id": 1, "v": Contained(5)}, "BCIR has no checksum in an open type whose type is told behind it"),),
        unread=(("05 fa 01", "BCIR has no checksum in an open type whose type is told behind it"),),
        types=_CARGO + "SEQUENCE { v CARGO.&Type ({Cargo}{@id}), id CARGO.&id ({Cargo}) }"),
    Row("bits whose order a space reverses", dock(
        f"#Load ::= #CONCATENATION {{ n {_OCTET}, o #Extra }} {_EXTRA} {_SUM} {_LINE} extra {{< REFERENCE:r >}} #Extra ::= {{ ENCODE "
        f"STRUCTURE {{ STRUCTURED WITH turn {{< r >}} }} WITH {{ sum }} COMPLETED BY PER-BASIC-UNALIGNED }} turn {{< REFERENCE:r >}} "
        f"#CONCATENATION ::= {{ ENCODING-SPACE {_VARIES} MULTIPLE OF octet USING r {_REVERSED} }} load #Load ::= {{ ENCODE STRUCTURE "
        "{ o extra {< n >} STRUCTURED WITH line } WITH PER-BASIC-UNALIGNED }", "load"),
        unwritten=(({"o": {"b": 2}}, "#Load.o.s: BCIR has no checksum within bits whose order is reversed"),),
        unread=(("02 00 00", "BCIR has no checksum within bits whose order is reversed"),)),
    Row("bits whose order #OUTER reverses",
        line(f"s #BCIR-CHECKSUM, b {_OCTET}", "octets-sum-to-zero", f"outer #OUTER ::= {{ PADDING MULTIPLE OF octet {_REVERSED} }}",
             "sum | line | outer"),
        unwritten=(({"b": 2}, "BCIR has no checksum within bits whose order is reversed"),),
        unread=(("00 00", "BCIR has no checksum within bits whose order is reversed"),)),
)  # fmt: skip


def test_each_algorithm_gives_the_checksum_of_the_octets():
    """The definitions once more, in another way: octet by octet, or a word at a time."""
    twice = b"\xff\xff\xff\xff\x00\x01"  # its carry has a carry
    for data in (b"", b"\x00", b"\xff", b"\x01\x02\x03", bytes(range(256)), b"\xff" * 1001, twice):
        words = [
            int.from_bytes(data[i : i + 2].ljust(2, b"\0"), "big") for i in range(0, len(data), 2)
        ]
        total = sum(words)
        assert checksum(_INTERNET, data) == 0xFFFF - (total and (total - 1) % 0xFFFF + 1), data
        assert (sum(data) + checksum(_ZERO, data)) % 256 == 0 and checksum(_ZERO, data) < 256, data
        assert checksum(_CRC, data) == zlib.crc32(data), data
        for algorithm in ChecksumAlgorithm:  # in any steps, each octet is taken once
            steps = ecn_bcir.Beginnings(algorithm)
            for end in (0, 1, 2, 5, 256):
                assert steps.of(data, min(end, len(data))) == checksum(algorithm, data[:end]), (
                    data,
                    end,
                )
    assert [algorithm.width for algorithm in ChecksumAlgorithm] == [16, 32, 8]
    # Two values that are published. RFC 1071's sum of the widely printed IPv4 header from 192.168.0.1 to
    # 192.168.0.199 is b861, which the header carries; and CRC-32 of "123456789" is its check value, cbf43926.
    header = bytes.fromhex("450000730000400040110000c0a80001c0a800c7")
    assert checksum(_INTERNET, header) == 0xB861
    assert checksum_holds(_INTERNET, header[:10] + b"\xb8\x61" + header[12:], 80)
    assert checksum(_CRC, b"123456789") == 0xCBF43926


def test_the_validator_finds_the_field_and_what_it_covers():
    good = bytes((1, 253, 2))
    assert checksum_holds(_ZERO, good, 8) and not checksum_holds(_ZERO, bytes((1, 253, 3)), 8)
    assert not any(checksum_holds(_ZERO, good, at) for at in (1, 12, 24))  # no octet of it
    assert checksum_holds(_ZERO, bytes((1, 255, 2)), 8, Coverage.PRECEDING)
    assert not checksum_holds(_ZERO, good, 8, Coverage.PRECEDING)
    word = bytes((1, 2, 0xFE, 0xFD, 0))
    assert [at for at in range(0, 40, 8) if checksum_holds(_INTERNET, word, at)] == [0, 16]


def test_an_encoder_sets_a_checksum_and_a_decoder_checks_it():
    for row in ROWS:
        codec = _codec(row.text, row.types)
        for value, octets, *read in row.octets:
            octets = bytes.fromhex(octets)
            assert codec.encode(value) == octets, (row.what, codec.encode(value).hex(" "))
            assert codec.decode(octets) == (read[0] if read else value), (row.what, value)
        for value, refused in row.unwritten:
            said = _refusal(codec.encode, value)
            assert refused in said, (row.what, value, said)
        for octets, refused in row.unread:
            said = _refusal(codec.decode, bytes.fromhex(octets))
            assert refused in said, (row.what, octets, said)


def test_the_extension_is_taken_only_where_it_is_enabled():
    said = _refusal(_codec, ROWS[0].text, "", ())
    assert "#BCIR-CHECKSUM is not X.692: it is BCIR's extension 'checksum'" in said, said
    assert "no extension of BCIR's defines it" in _refusal(_codec, "#Load ::= #BCIR-OTHER")
    said = _refusal(_codec, line(f"a {_OCTET}, s #BCIR-CHECKSUM", "octets-sum-to-one"))
    assert (
        "'octets-sum-to-one' stands where one of internet-checksum, crc-32, octets-sum-to-zero is needed"
        in said
    ), said
    # A name that is no extension of BCIR's is refused. A module says which extensions it uses, and the frame
    # header's, which is X.692 alone, says none.
    text = f"Yard ENCODING-DEFINITIONS ::= BEGIN {ROWS[0].text} END"
    assert "no BCIR extension is called ['crc']" in _refusal(parse_modules, text, {"crc"})
    assert [module.extensions for module in parse_modules(text, {"checksum"})] == [("checksum",)]
    assert [module.extensions for module in parse_modules(module_source(FRAME_HEADER[0]))] == [()]


# A table of a machine's firmware: 36 octets that say what it is, how long all of it is and who made it, one of which makes
# all of them sum to zero, and what the table has. Numbers have their lowest octet first.
_TABLE = (
    "Text ::= OCTET STRING Load ::= SEQUENCE { kind OCTET STRING (SIZE (4)), revision INTEGER (0..255), owner OCTET STRING "
    "(SIZE (6)), model OCTET STRING (SIZE (8)), release INTEGER (0..4294967295), tool OCTET STRING (SIZE (4)), version "
    "INTEGER (0..4294967295), body OCTET STRING }"
)
_FIRMWARE = dock(
    f"#Low ::= #INT (0..4294967295) #Body ::= #OCTET-STRING #Table ::= #CONCATENATION {{ kind #OCTET-STRING (SIZE (4)), length #Low, "
    f"revision #INTEGER (0..255), sum #BCIR-CHECKSUM, owner #OCTET-STRING (SIZE (6)), model #OCTET-STRING (SIZE (8)), release #Low, "
    f"tool #OCTET-STRING (SIZE (4)), version #Low, body #Body }} {_SUM} {_LINE} "
    f"low #Low ::= {{ ENCODING {{ ENCODING-SPACE SIZE 4 MULTIPLE OF octet ENCODING reverse-positive-int {_REVERSED} }} }} "
    "body {< REFERENCE:n >} #Body ::= { REPETITION-ENCODING { REPETITION-SPACE SIZE variable-with-determinant MULTIPLE OF repetitions "
    "USING n ENCODER-TRANSFORMS { { INT-TO-INT increment:36 } } } } "
    "table #Table ::= { ENCODE STRUCTURE { body body {< length >} STRUCTURED WITH line } WITH { sum | low } COMPLETED BY "
    "PER-BASIC-UNALIGNED } load #Load ::= { USE #Table MAPPING FIELDS WITH table }",
    "load",
)
_VALUE = {
    "kind": b"DEMO", "revision": 2, "owner": b"HARBOR", "model": b"CRANE  1", "release": 0x20261228, "tool": b"BCIR", "version": 1,
    "body": bytes(range(1, 30)),
}  # fmt: skip


def _table(value: dict) -> bytes:
    """The same table, laid out by hand."""
    body = value["body"]
    first = struct.pack("<4sIB", value["kind"], 36 + len(body), value["revision"])
    last = (
        struct.pack(
            "<6s8sI4sI", *(value[n] for n in ("owner", "model", "release", "tool", "version"))
        )
        + body
    )
    return first + bytes([-sum(first + last) % 256]) + last


def test_all_octets_of_a_table_sum_to_zero():
    codec = _codec(_FIRMWARE, _TABLE)
    for value in (_VALUE, {**_VALUE, "body": b""}, {**_VALUE, "body": b"\xff" * 300, "release": 0}):
        octets = codec.encode(value)
        assert octets == _table(value), octets.hex(" ")
        assert sum(octets) % 256 == 0 and checksum_holds(_ZERO, octets, 72)
        assert codec.decode(octets) == value
    octets = _table(_VALUE)
    for at in range(len(octets)):
        damaged = bytearray(octets)
        damaged[at] ^= 1 << at % 8
        said = _refusal(codec.decode, bytes(damaged))
        assert not said.startswith("taken"), (at, said)
    assert "it is not the checksum" in _refusal(codec.decode, octets[:36] + b"\x02" + octets[37:])
    assert "#Load.body: its space of 232 bits is longer than the encoding" in _refusal(
        codec.decode, octets[:-1]
    )
    assert "8 bits stand behind the encoding" in _refusal(codec.decode, octets + b"\0")


def test_each_octet_is_counted_once_for_the_checksums_behind_it():
    """What a message with a checksum in each of its elements costs is as its length, not as the square of it."""
    codec, counted = _codec(next(r.text for r in ROWS if r.what == "one for each element")), []

    class Counted(ecn_bcir.Beginnings):
        def of(self, data, end):
            counted.append(end - self.at)
            return super().of(data, end)

    held, ecn_codec.Beginnings = ecn_codec.Beginnings, Counted
    try:
        octets = codec.encode([{"a": i % 256} for i in range(500)])
        del counted[:]
        assert len(codec.decode(octets)) == 500
    finally:
        ecn_codec.Beginnings = held
    assert len(counted) == 500 and sum(counted) == len(octets) - 1, sum(counted)

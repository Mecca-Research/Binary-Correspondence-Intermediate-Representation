"""The frame header by compiled tables: `BCIR-FrameHeader.ecn` in C.

`cgen_ecn_codec` writes the plan of the frame header's module as tables, and `runtime/c/bcir_ecn_codec.c` encodes and
decodes by them. The program is asked beside the oracle (`ecn_plan.frame_header_codec`, which `test_asn1_ecn_frame`
holds to the layout worked out by hand): for every value of the header the same octets, the same value read back and
the same value written again; the same refusal of what a field has no room for; and the same answer to octets that are
short, long, or have other bits than zeros where the header carries nothing.

This is where the frame header's generated C stands since R25 and the header moved onto X.692's codec. The generated
C of the rail before it, an encoder alone that wrote the header from that rail's own text, is retired with that rail.

Needs a C compiler and the runtime's source, which a checkout has: without them nothing here is asked.
"""

from __future__ import annotations

import os

from bcir.asn1 import cgen_ecn_codec as cgen
from bcir.asn1 import module_source
from bcir.asn1.ecn_plan import FRAME_HEADER, frame_header_codec
from bcir.asn1.ecn_spec import link
from bcir.tests.ecn_codec_rail import RUNTIME, TOLD, Question, Rail, differences, told
from bcir.toolchain import host_c_compiler

_CC = host_c_compiler() if os.path.exists(os.path.join(RUNTIME, "bcir_ecn_codec.c")) else None
_WORKED = {"payloadOctets": 40, "version": 5, "urgent": True}


def _tables():
    """The codec of the frame header whose tables are written."""
    text, module, structure, encodings = FRAME_HEADER
    spec = link(module_source(text))
    return cgen.plan(spec, spec.structure(module, structure), spec.set(module, encodings))


def _values():
    for units in range(16):
        for version in range(8):
            for urgent in (False, True):
                yield {"payloadOctets": 4 * units, "version": version, "urgent": urgent}


def test_the_program_writes_aa_00_and_reads_it_back():
    if _CC is None:
        return
    rail = Rail([_tables()], _CC)
    written, read = rail.ask([Question(0, "e", _WORKED), Question(0, "d", "1010101000000000")])
    assert (written.status, written.bits, written.body) == ("OK", 16, "aa00"), written
    assert read.status == "OK" and read.bits == 16, read
    again = rail.ask([Question(0, "a", "1010101000000000")])[0]
    assert (again.status, again.body) == ("OK", "aa00"), again


def test_every_value_by_compiled_tables_is_the_oracles():
    if _CC is None:
        return
    oracle = frame_header_codec()
    questions = []
    for value in _values():
        verdict, bits = told(oracle, "e", value)
        assert verdict == "OK", value
        questions.append(Question(0, "e", value))
        questions += [Question(0, way, bits) for way in "dag"]
    counts, differ = differences(Rail([_tables()], _CC), [oracle], questions)
    assert not differ, (len(differ), differ[0])
    assert all(counts[way, "OK"] == 16 * 8 * 2 for way in "edag"), counts


def test_what_the_header_refuses_the_program_refuses():
    if _CC is None:
        return
    oracle = frame_header_codec()
    changes = (
        {"payloadOctets": 41},
        {"payloadOctets": 64},
        {"payloadOctets": -4},
        {"version": 8},
        {"version": -1},
    )
    questions = [Question(0, "e", {**_WORKED, **change}) for change in changes]
    short = ("", "1010", "10101010")
    for bits in short:
        questions += [Question(0, way, bits) for way in "dag"]
    assert all(told(oracle, one.way, one.given)[0] == "REFUSED" for one in questions)
    counts, differ = differences(Rail([_tables()], _CC), [oracle], questions)
    assert not differ, (len(differ), differ[0])
    assert counts["e", "REFUSED"] == len(changes) and counts["d", "REFUSED"] == len(short), counts


def test_what_stands_behind_the_header_is_not_read_as_part_of_it():
    """A reader says how many bits the header has, and the octets behind it are the caller's (25.3.5 d). The oracle's
    `decode`, which is given a whole message, refuses them; `test_asn1_ecn_frame` has that."""
    if _CC is None:
        return
    oracle = frame_header_codec()
    longer = ("101010100000000000000000", "10101010000000001", "1010101000000000" + "1" * 40)
    assert all(told(oracle, "d", bits) == ("OK", (_WORKED, 16)) for bits in longer)
    rail = Rail([_tables()], _CC)
    questions = [Question(0, way, bits) for bits in longer for way in "dag"]
    counts, differ = differences(rail, [oracle], questions)
    assert not differ, (len(differ), differ[0])
    assert all(one.bits == 16 for one in rail.ask([Question(0, "d", bits) for bits in longer]))


def test_the_program_passes_over_the_bits_that_carry_nothing():
    """23.12.4.2 and 25.3.4, as the oracle has them: each second octet that keeps the urgent bit is the one value."""
    if _CC is None:
        return
    oracle = frame_header_codec()
    questions = [
        Question(0, way, "10101010" + format(low, "08b")) for low in range(256) for way in "dag"
    ]
    assert all(
        told(oracle, "d", "10101010" + format(low, "08b"))[1][0] == _WORKED for low in range(256)
    )
    rail = Rail([_tables()], _CC)
    counts, differ = differences(rail, [oracle], questions)
    assert not differ, (len(differ), differ[0])
    assert counts["d", "OK"] == 256 and counts["a", "OK"] == 256, counts
    assert {
        one.body for one in rail.ask(questions) if one.status == "OK" and len(one.body) == 4
    } == {"aa00"}


def test_the_scratch_memory_that_is_told_is_enough_for_every_value():
    """`bcir_ecn_decode_scratch` and `bcir_ecn_encode_scratch` tell from the tables alone how much scratch memory a call
    takes. With that much neither way says that the memory is too small, for any value of the header; the amount is
    one for each way, since nothing of a value or a message is looked at; and with far less both ways say so."""
    if _CC is None:
        return
    oracle = frame_header_codec()
    asked = []
    for value in _values():
        asked.append(Question(0, "e", value, None, 2, TOLD))
        asked.append(Question(0, "d", told(oracle, "e", value)[1], None, 2, TOLD))
    rail = Rail([_tables()], _CC)
    answers = rail.ask(asked)
    assert all(one.status == "OK" for one in answers), [
        one for one in answers if one.status != "OK"
    ][:2]
    amounts = {(question.way, answer.told) for question, answer in zip(asked, answers)}
    assert len(amounts) == 2 and all(0 < amount < 1 << 16 for _, amount in amounts), amounts
    few = [
        Question(0, "e", _WORKED, None, 2, 1024),
        Question(0, "d", "1010101000000000", None, 2, 1024),
    ]
    assert [one.status for one in rail.ask(few)] == ["SCRATCH", "SCRATCH"]

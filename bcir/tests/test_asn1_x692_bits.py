"""X.692 value by value: the encodings that objects say, written and read, and what a damaged one is.

The rows are in `asn1_x692_bits`; `test_asn1_x692` has the notation, the names and the transforms."""

from __future__ import annotations

import functools
import re

from bcir.asn1.ecn_codec import Codec
from bcir.asn1.ecn_plan import Planner
from bcir.asn1.ecn_spec import link
from bcir.asn1.tlv import Asn1Error
from bcir.frontends.asn1 import compile_module
from bcir.tests import asn1_x692_bits as rows

_TABLES = (
    rows.SCALARS,
    rows.PLACES,
    rows.PARTS,
    rows.HANDLES,
    rows.LISTS,
    rows.STRINGS,
    rows.WHOLES,
    rows.TYPES,
    rows.OPENED,
    rows.TOLD,
    rows.CONTENTS,
    rows.OPTIONS,
    rows.SWAPS,
)


@functools.cache
def _codec(text: str, types: str = "") -> Codec:
    """The codec for #Load by the set Dock of a module with this body, which imports what it names of the types."""
    imports, modules = "", ()
    if types:
        module = compile_module(f"Harbour DEFINITIONS AUTOMATIC TAGS ::= BEGIN {types} END")
        named = {"Load", *re.findall(r"#([A-Z][A-Za-z]*)", text)} & set(module.module.types)
        imports = f"IMPORTS {', '.join(f'#{name}' for name in sorted(named))} FROM Harbour;"
        modules = (module,)
    spec = link(f"Yard ENCODING-DEFINITIONS ::= BEGIN {imports} {text} END", modules)
    return Planner(spec).codec(spec.structure("Yard", "#Load"), spec.set("Yard", "Dock"))


def _bits(row: rows.Coded, text: str) -> str:
    """The bits of a row, filled up to an octet as #OUTER does without an object of its own (25.1.8)."""
    bits = text.replace(" ", "")
    return bits if row.clause.startswith("25.2") else bits + "0" * (-len(bits) % 8)


def _refusal(fn, *args) -> str:
    try:
        got = fn(*args)
    except Asn1Error as refusal:
        return str(refusal)
    return f"taken: {got!r}"


def test_each_object_gives_the_bits_of_its_clause_and_takes_them_back():
    for table in _TABLES:
        for row in table:
            codec = _codec(row.text, row.types)
            for value, text, *read in row.bits:
                bits = _bits(row, text)
                assert codec.bits(value) == bits, (row.clause, row.text, value)
                got = codec.read(bits)
                assert got == (read[0] if read else value, len(bits)), (row.clause, row.text, got)
            for text, value in row.read:
                got = codec.read(_bits(row, text))[0]
                assert got == value, (row.clause, row.text, text, got)


def test_a_value_without_an_encoding_is_refused():
    for table in _TABLES:
        for row in table:
            for value, part in row.unwritten:
                said = _refusal(_codec(row.text, row.types).bits, value)
                assert part in said, (row.clause, row.text, value, said)


def test_bits_that_are_no_encoding_are_refused():
    for table in _TABLES:
        for row in table:
            for text, part in row.unread:
                said = _refusal(_codec(row.text, row.types).read, text.replace(" ", ""))
                assert part in said, (row.clause, row.text, text, said)


def test_a_specification_that_no_value_could_be_encoded_by_is_refused():
    for row in rows.UNPLANNED:
        said = _refusal(_codec, row.text, row.types)
        assert row.refused in said, (row.clause, row.text, said)


def test_a_damaged_encoding_is_that_of_another_value_or_refused():
    """Each bit turned over, each end cut off and a bit more: an error of the codec's own, or a value that comes back
    from an encoding of it. Two things a decoder takes that no encoder writes: a pointer that leads further than it has
    to (22.3.4.5), and a handle that is none of the object's values where nothing is told by it (22.9.4.1). And the
    decoder of an ENCODE-DECODE may take what the encoder has nothing for (17.6)."""

    def again(codec: Codec, value):
        return codec.read(codec.bits(value))[0]

    for table in _TABLES:
        for row in table:
            codec = _codec(row.text, row.types)
            for _, text, *_ in row.bits:
                bits = _bits(row, text)
                damaged = [bits[:i] + "10"[int(bits[i])] + bits[i + 1 :] for i in range(len(bits))]
                damaged += [bits[:i] for i in range(len(bits))] + [bits + "0", bits + "1" * 8]
                for one in damaged:
                    try:
                        value = codec.read(one)[0]
                    except Asn1Error:
                        continue
                    said = _refusal(again, codec, value)
                    free = "and what it tells is" in said or "none of its values" in said
                    free |= "DECODE AS IF" in row.text and "no option of" in said
                    assert free or said == f"taken: {value!r}", (row.clause, row.text, one, said)

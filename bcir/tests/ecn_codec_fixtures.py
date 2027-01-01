"""Specifications of our own whose compiled tables are in the repository, for the harness, the fuzzer and the gates of C.

`python3 -m bcir.tests.ecn_codec_fixtures` says whether `runtime/c` has what this module and the generator make now, and
with `--write` puts it there:

- `ecn_fixture_codec.h` and `ecn_fixture_codec.c`, the tables as `cgen_ecn_codec` writes them. Together the fixtures have
  each operation, mapping and transform that a table can have, and each member of its structures;
- `ecn_fixture_cases.inc`, what the oracle says of some values and some octets of each, for a program in C to say too.

`test_cgen_ecn_codec` holds both sentences, and the harness to the oracle over damaged encodings."""

from __future__ import annotations

import functools
import os
import sys
import textwrap
from typing import NamedTuple

from bcir.asn1 import cgen_ecn_codec as cgen
from bcir.asn1.cgen_ecn_codec import Shapes
from bcir.asn1.codec import NULL
from bcir.asn1.ecn_codec import Codec
from bcir.asn1.ecn_plan import Planner
from bcir.asn1.schema import Contained
from bcir.asn1.values import BitString
from bcir.tests.ecn_codec_rail import RUNTIME, marked, octets_of, specification, told, written

PREFIX = "ecn_fixture_"
CASES = PREFIX + "cases.inc"


class Fixture(NamedTuple):
    """The body of a module Yard, whose set Dock encodes the structure #Load; the types of ASN.1 that it is for, if any;
    values and octets that are encodings, and such as are refused."""

    name: str
    text: str
    types: str = ""
    values: tuple = ()
    unwritten: tuple = ()
    unread: tuple = ()
    extensions: tuple = ()


FIXTURES = (
    # What a station measures: fields that the encoder sets, a number with its octets turned round, and a checksum.
    Fixture("reading", """
      load #Load ::= { USE #Record MAPPING FIELDS WITH { ENCODE STRUCTURE { wind USE-SET OPTIONAL-ENCODING
        there {< windy >}, samples { ENCODE STRUCTURE { STRUCTURED WITH list {< count >} } WITH PER-BASIC-UNALIGNED },
        note note {< size >} STRUCTURED WITH line } WITH Record } }
      #Record ::= #CONCATENATION { count #INT (0..15), windy #BOOL, size #INT (0..7), station #INTEGER,
        celsius #Celsius, sum #BCIR-CHECKSUM, wind #INTEGER OPTIONAL-ENCODING #OPTIONAL,
        samples #SEQUENCE-OF { #INTEGER (0..65535) }, note #Note }
      #Celsius ::= #INTEGER
      #Note ::= #IA5String
      station #INTEGER ::= { ENCODING { ENCODING-SPACE SIZE 2 MULTIPLE OF octet ENCODING reverse-positive-int
        BIT-REVERSAL reverse-bits-in-units } }
      celsius #Celsius ::= { ENCODING { ENCODING-SPACE SIZE 8 TRANSFORMS { { INT-TO-INT increment:40 },
        { INT-TO-INT multiply:2 } } ENCODING positive-int } }
      list {< REFERENCE:r >} #SEQUENCE-OF ::= { REPETITION-ENCODING { REPETITION-SPACE SIZE variable-with-determinant
        MULTIPLE OF repetitions USING r } }
      note {< REFERENCE:r >} #Note ::= { TRANSFORMS { { CHAR-TO-BITS AS iso10646 SIZE 8 } } REPETITION-ENCODING {
        REPETITION-SPACE SIZE variable-with-determinant MULTIPLE OF repetitions USING r } }
      there {< REFERENCE:r >} #OPTIONAL ::= { PRESENCE USING r }
      line #CONCATENATION ::= { ENCODING-SPACE }
      sum #BCIR-CHECKSUM ::= { ALGORITHM internet-checksum }
      Record #ENCODINGS ::= { station | celsius | line | sum } COMPLETED BY PER-BASIC-UNALIGNED
      Dock #ENCODINGS ::= { load } COMPLETED BY PER-BASIC-UNALIGNED""",
      """Load ::= SEQUENCE { station INTEGER (0..1023), celsius INTEGER (-40..85), wind INTEGER (0..255) OPTIONAL,
      samples SEQUENCE (SIZE (0..15)) OF INTEGER (0..65535), note IA5String (SIZE (0..7)) }""",
      ({"station": 300, "celsius": -4, "wind": 21, "samples": [1, 40950], "note": "fog"},
       {"station": 0, "celsius": 85, "samples": [], "note": ""}),
      ({"station": 1024, "celsius": 0, "samples": [], "note": ""}, {"station": 1, "celsius": 0, "samples": []}),
      ("292c01485124150000019ff6666f67", "2b2c01495124150000019ff6666f67", "000000feff05", "000000faff"), ("checksum",)),
    # A list whose elements say whether another one follows, each a number or a truth by an index.
    Fixture("chain", """
      #Load ::= #REPETITION { #CONCATENATION { more #BOOL, kind #INT (0..3), what #What } }
      #What ::= #ALTERNATIVES { small #INT (0..15), large #INT (0..4095), truth #BOOL }
      load #Load ::= { ENCODE STRUCTURE { { ENCODE STRUCTURE { what what {< kind >} STRUCTURED WITH line } WITH
        PER-BASIC-UNALIGNED } STRUCTURED WITH while {< more >} } WITH PER-BASIC-UNALIGNED }
      what {< REFERENCE:r >} #What ::= { ENCODE STRUCTURE { STRUCTURED WITH by {< r >} } WITH PER-BASIC-UNALIGNED }
      by {< REFERENCE:r >} #ALTERNATIVES ::= { ALTERNATIVE USING r ENCODER-TRANSFORMS { { INT-TO-INT mapping:{
        { source { 0 }, result 3 }, { source { 1 }, result 2 }, { source { 2 }, result 0 } } } } }
      while {< REFERENCE:r >} #REPETITION ::= { REPETITION-ENCODING { REPETITION-SPACE SIZE variable-with-determinant
        DETERMINED BY flag-to-be-set USING r } }
      line #CONCATENATION ::= { ENCODING-SPACE }
      Dock #ENCODINGS ::= { load } COMPLETED BY PER-BASIC-UNALIGNED""", "",
      ([{"what": ("small", 9)}], [{"what": ("truth", True)}, {"what": ("large", 2748)}, {"what": ("small", 0)}]),
      ([], [{"what": ("large", 4096)}]), ("30", "f2")),
    # Words up to a pattern, and a truth that is written the other way round.
    Fixture("words", """
      #Load ::= #CONCATENATION { quiet #Quiet, first #Word, second #Word }
      #Quiet ::= #BOOL
      #Word ::= #CHARS
      quiet #Quiet ::= { USE #BOOL MAPPING TRANSFORMS { { BOOL-TO-BOOL AS logical:not } } WITH PER-BASIC-UNALIGNED }
      word #Word ::= { TRANSFORMS { { CHAR-TO-BITS AS iso10646 SIZE 8 } } REPETITION-ENCODING {
        REPETITION-SPACE SIZE variable-with-determinant DETERMINED BY pattern PATTERN bits:'00000000'B } }
      Dock #ENCODINGS ::= { quiet | word } COMPLETED BY PER-BASIC-UNALIGNED""", "",
      ({"quiet": True, "first": "tide", "second": ""}, {"quiet": False, "first": "", "second": "ebb"}),
      ({"quiet": True, "first": "\u20ac", "second": ""}, {"quiet": True, "first": "\0", "second": ""}), ("3a34", "")),
    # Each element says by its first bits what it is, and what is no element ends the list.
    Fixture("marks", """
      #Load ::= #CONCATENATION { list #REPETITION { #Mark }, end #End }
      #Mark ::= #ALTERNATIVES { far #Far, near #Near }
      #Far ::= #INT (0..1023)
      #Near ::= #INT (0..63)
      #End ::= #NUL
      far #Far ::= { ENCODING { ENCODING-SPACE SIZE 12 ENCODING positive-int EXHIBITS HANDLE "mark" AT { 0..1 }
        AS number:0 } }
      near #Near ::= { ENCODING { ENCODING-SPACE SIZE 8 TRANSFORMS { { INT-TO-INT increment:128 } }
        ENCODING positive-int EXHIBITS HANDLE "mark" AT { 0..1 } AS bits:'10'B } }
      end #End ::= { ENCODING-SPACE SIZE 4 NULL-PATTERN bits:'1111'B EXHIBITS HANDLE "mark" AT { 0..1 }
        AS range:{ low 3, high 3 } }
      either #ALTERNATIVES ::= { ALTERNATIVE DETERMINED BY handle HANDLE "mark" EXHIBITS HANDLE "mark" AT { 0..1 }
        AS range:{ low 0, high 2 } }
      on #REPETITION ::= { REPETITION-ENCODING { REPETITION-SPACE SIZE variable-with-determinant
        MULTIPLE OF repetitions DETERMINED BY handle HANDLE "mark" } }
      line #CONCATENATION ::= { ENCODING-SPACE }
      Dock #ENCODINGS ::= { far | near | end | either | on | line } COMPLETED BY PER-BASIC-UNALIGNED""", "",
      ({"list": [("far", 1000), ("near", 5)], "end": NULL}, {"list": [], "end": NULL}),
      ({"list": [("near", 64)], "end": NULL},), ("be885f", "3e88")),
    # An integer as its digits, four bits for each, and four more behind the last one.
    Fixture("digits", """
      load #Load ::= { USE #CHARS MAPPING TRANSFORMS { { INT-TO-CHARS SIZE variable PLUS-SIGN FALSE } } WITH digits }
      digits #CHARS ::= { TRANSFORMS { { CHAR-TO-BITS AS mapped CHAR-LIST { "0", "1", "2", "3", "4", "5", "6", "7", "8",
        "9", "-" } BITS-LIST { '0'H, '1'H, '2'H, '3'H, '4'H, '5'H, '6'H, '7'H, '8'H, '9'H, 'A'H } } }
        REPETITION-ENCODING { REPETITION-SPACE SIZE variable-with-determinant DETERMINED BY pattern
        PATTERN bits:'1111'B } }
      Dock #ENCODINGS ::= { load } COMPLETED BY PER-BASIC-UNALIGNED""",
      "Load ::= INTEGER (-99999..99999)", (0, 1971, -205), (100000,), ("b0", "0971f0", "a005f0")),
    # Codes of one to four bits, and the values of an integer spread over two others.
    Fixture("codes", """
      load #Load ::= { USE #Both MAPPING FIELDS WITH Both }
      #Both ::= #CONCATENATION { often #Often, spread #Spread }
      #Often ::= #INTEGER
      #Spread ::= #INTEGER
      often #Often ::= { USE #BITS MAPPING TO BITS { 0 TO '0'B, 1 TO '10'B, 2 .. 5 TO '1100'B .. '1111'B } WITH alone }
      alone #BITS ::= { REPETITION-ENCODING { REPETITION-SPACE } }
      spread #Spread ::= { USE #Parts MAPPING DISTRIBUTION { 0 .. 15 TO little, REMAINDER TO much } WITH Parts }
      #Parts ::= #ALTERNATIVES { little #Little, much #Much }
      #Little ::= #INT (0..15)
      #Much ::= #INT (16..271)
      little #Little ::= { ENCODING { ENCODING-SPACE SIZE 5 ENCODING positive-int EXHIBITS HANDLE "part" AT { 0 }
        AS bits:'0'B } }
      much #Much ::= { ENCODING { ENCODING-SPACE SIZE 9 TRANSFORMS { { INT-TO-INT decrement:16 },
        { INT-TO-INT increment:256 } } ENCODING positive-int EXHIBITS HANDLE "part" AT { 0 } AS bits:'1'B } }
      which #ALTERNATIVES ::= { ALTERNATIVE DETERMINED BY handle HANDLE "part" }
      Parts #ENCODINGS ::= { little | much | which } COMPLETED BY PER-BASIC-UNALIGNED
      Both #ENCODINGS ::= { often | spread } COMPLETED BY PER-BASIC-UNALIGNED
      Dock #ENCODINGS ::= { load } COMPLETED BY PER-BASIC-UNALIGNED""",
      "Load ::= SEQUENCE { often INTEGER (0..5), spread INTEGER (0..271) }",
      ({"often": 0, "spread": 9}, {"often": 1, "spread": 16}, {"often": 4, "spread": 271}),
      ({"often": 6, "spread": 9}, {"often": 0, "spread": 272}), ("c0", "")),
    # A table that says how many octets it has from its beginning on, all of which add up to zero.
    Fixture("table", """
      load #Load ::= { ENCODE STRUCTURE { rest rest {< length >} STRUCTURED WITH line } WITH Table }
      #Load ::= #CONCATENATION { mark #CHARS (SIZE (4)), length #Length, rest #Rest }
      #Rest ::= #CONCATENATION { revision #INT (0..255), sum #BCIR-CHECKSUM, body #Body }
      rest {< REFERENCE:r >} #Rest ::= { ENCODE STRUCTURE { body body {< STRUCTURE >} STRUCTURED WITH space {< r >} }
        WITH Table }
      #Length ::= #INT
      #Body ::= #OCTETS
      mark #CHARS ::= { TRANSFORMS { { CHAR-TO-BITS AS iso10646 SIZE 8 } } REPETITION-ENCODING { REPETITION-SPACE
        SIZE self-delimiting-values MULTIPLE OF repetitions } }
      length #Length ::= { ENCODING { ENCODING-SPACE SIZE 4 MULTIPLE OF octet ENCODING reverse-positive-int
        BIT-REVERSAL reverse-bits-in-units } }
      space {< REFERENCE:r >} #CONCATENATION ::= { ENCODING-SPACE SIZE variable-with-determinant MULTIPLE OF octet
        USING r ENCODER-TRANSFORMS { { INT-TO-INT increment:8 } } }
      line #CONCATENATION ::= { ENCODING-SPACE }
      body {< REFERENCE:r >} #Body ::= { REPETITION-ENCODING { REPETITION-SPACE SIZE variable-with-determinant
        MULTIPLE OF octet DETERMINED BY container USING r } }
      sum #BCIR-CHECKSUM ::= { ALGORITHM octets-sum-to-zero }
      Table #ENCODINGS ::= { mark | length | sum | line } COMPLETED BY PER-BASIC-UNALIGNED
      Dock #ENCODINGS ::= { load } COMPLETED BY PER-BASIC-UNALIGNED""", "",
      ({"mark": "TIDE", "rest": {"revision": 2, "body": b"high and low"}},
       {"mark": "NONE", "rest": {"revision": 0, "body": b""}}),
      ({"mark": "SEA", "rest": {"revision": 0, "body": b""}},),
      ("4e4f4e450a00000000c7", "4e4f4e450900000000c7", "4e4f4e450b00000000c5", "4e4f4e450600000000ca"), ("checksum",)),
    # Words in a space of so many octets, and what their CRC is.
    Fixture("frame", """
      load #Load ::= { ENCODE STRUCTURE { words words {< size >} STRUCTURED WITH line } WITH Frame }
      #Load ::= #CONCATENATION { size #INT (0..255), words #Words, sum #BCIR-CHECKSUM }
      #Words ::= #REPETITION { #INT (0..65535) }
      words {< REFERENCE:r >} #Words ::= { ENCODE STRUCTURE { STRUCTURED WITH space {< r >} } WITH PER-BASIC-UNALIGNED }
      space {< REFERENCE:r >} #REPETITION ::= { REPETITION-ENCODING { REPETITION-SPACE SIZE variable-with-determinant
        MULTIPLE OF octet DETERMINED BY field-to-be-set USING r } }
      line #CONCATENATION ::= { ENCODING-SPACE }
      sum #BCIR-CHECKSUM ::= { ALGORITHM crc-32 COVERS preceding }
      Frame #ENCODINGS ::= { line | sum } COMPLETED BY PER-BASIC-UNALIGNED
      Dock #ENCODINGS ::= { load } COMPLETED BY PER-BASIC-UNALIGNED""", "",
      ({"words": [1, 2, 65535]}, {"words": []}), ({"words": [65536]},),
      ("0200010000", "01", "00d202ef8c", "0100d202ef8d"), ("checksum",)),
    # What stands where a pointer says, and is not there where one is zero.
    Fixture("places", """
      load #Load ::= { ENCODE STRUCTURE { name name {< to >}, mast mast OPTIONAL-ENCODING there {< on >}
        STRUCTURED WITH line } WITH PER-BASIC-UNALIGNED }
      #Load ::= #CONCATENATION { to #INT (0..15), on #INT (0..15), name #Name, mast #Mast OPTIONAL-ENCODING #OPTIONAL }
      #Name ::= #CHARS (SIZE (2))
      #Mast ::= #INT (0..4095)
      name {< REFERENCE:r >} #Name ::= { ALIGNED TO NEXT octet START-POINTER r MULTIPLE OF octet TRANSFORMS {
        { CHAR-TO-BITS AS iso10646 SIZE 8 } } REPETITION-ENCODING { REPETITION-SPACE SIZE self-delimiting-values
        MULTIPLE OF repetitions } }
      mast #Mast ::= { ENCODING { ENCODING-SPACE SIZE 12 ENCODING positive-int } }
      there {< REFERENCE:r >} #OPTIONAL ::= { ALIGNED TO ANY octet PADDING one START-POINTER r MULTIPLE OF nibble
        PRESENCE DETERMINED BY pointer }
      line #CONCATENATION ::= { ENCODING-SPACE }
      Dock #ENCODINGS ::= { load } COMPLETED BY PER-BASIC-UNALIGNED""", "",
      ({"name": "NE", "mast": 3000}, {"name": "SW"}), ({"name": "NNE"},), ("0f4e45bb80", "154e45bb", "144e45bb80")),
    # What an encoder writes in one form, and a decoder takes in others too.
    Fixture("sides", """
      #Load ::= #CONCATENATION { to #INT (0..15), at #INT (0..15), held #BOOL, gate #Gate, level #Level,
        item #Item OPTIONAL-ENCODING #OPTIONAL, box #Box }
      #Gate ::= #BOOL
      #Level ::= #INT (0..3)
      #Item ::= #INT (0..15)
      #Box ::= #ALTERNATIVES { small #Small, large #Large }
      #Small ::= #INT (0..15)
      #Large ::= #INT (0..255)
      gate #Gate ::= { ENCODE-DECODE strict DECODE AS IF lax }
      strict #Gate ::= { ENCODING-SPACE SIZE 2 TRUE-PATTERN bits:'10'B FALSE-PATTERN bits:'01'B }
      lax #Gate ::= { ENCODING-SPACE SIZE 2 TRUE-PATTERN bits:'10'B FALSE-PATTERN different:any }
      level #Level ::= { ENCODING { ENCODING-SPACE SIZE 3 TRANSFORMS { { INT-TO-INT negate:value } }
        ENCODING twos-complement } }
      load #Load ::= { ENCODE STRUCTURE { item item {< to >} OPTIONAL-ENCODING there {< held >}, box box {< at >}
        STRUCTURED WITH line } WITH Sides }
      item {< REFERENCE:r >} #Item ::= { ENCODE-DECODE near {< r >} DECODE AS IF any {< r >} }
      near {< REFERENCE:r >} #Item ::= { ENCODING { ALIGNED TO NEXT octet PADDING one START-POINTER r MULTIPLE OF nibble
        ENCODING-SPACE SIZE 4 ENCODING positive-int } }
      any {< REFERENCE:r >} #Item ::= { ENCODING { ALIGNED TO ANY nibble START-POINTER r MULTIPLE OF nibble
        ENCODING-SPACE SIZE 4 ENCODING positive-int } }
      box {< REFERENCE:r >} #Box ::= { ENCODE STRUCTURE { small small {< r >}, large large {< r >}
        STRUCTURED WITH either } WITH Sides }
      small {< REFERENCE:r >} #Small ::= { ENCODE-DECODE led {< r >} DECODE AS IF found {< r >} }
      led {< REFERENCE:r >} #Small ::= { ENCODING { ALIGNED TO ANY bit PADDING zero START-POINTER r MULTIPLE OF nibble
        ENCODING-SPACE SIZE 5 ENCODING positive-int EXHIBITS HANDLE "box" AT { 0 } AS bits:'0'B } }
      found {< REFERENCE:r >} #Small ::= { ENCODING { ALIGNED TO ANY bit START-POINTER r MULTIPLE OF nibble
        ENCODING-SPACE SIZE 5 ENCODING positive-int EXHIBITS HANDLE "box" AT { 0 } AS bits:'0'B } }
      large {< REFERENCE:r >} #Large ::= { ENCODING { ALIGNED TO ANY bit PADDING zero START-POINTER r MULTIPLE OF bit
        ENCODING-SPACE SIZE 9 TRANSFORMS { { INT-TO-INT increment:256 } } ENCODING positive-int
        EXHIBITS HANDLE "box" AT { 0 } AS bits:'1'B } }
      either #ALTERNATIVES ::= { ALTERNATIVE DETERMINED BY handle HANDLE "box" }
      there {< REFERENCE:r >} #OPTIONAL ::= { PRESENCE USING r }
      line #CONCATENATION ::= { ENCODING-SPACE }
      Sides #ENCODINGS ::= { gate | level | line } COMPLETED BY PER-BASIC-UNALIGNED
      Dock #ENCODINGS ::= { load } COMPLETED BY PER-BASIC-UNALIGNED""", "",
      ({"gate": True, "level": 3, "item": 6, "box": ("small", 9)}, {"gate": False, "level": 0, "box": ("large", 77)},
       {"gate": True, "level": 1, "box": ("small", 1)}),
      ({"gate": True, "level": 4, "box": ("small", 1)},), ("64d76480", "44576480", "0a22")),
    # A type by PER: what stands within itself, what is left out, an order of characters and one of items.
    Fixture("tree", "Dock #ENCODINGS ::= PER-BASIC-UNALIGNED",
      """Load ::= SEQUENCE { name VisibleString (SIZE (1..8)) (FROM ("a".."h")), kind ENUMERATED { leaf(5), branch(2) }
      DEFAULT leaf, weight INTEGER OPTIONAL, marks BIT STRING, below SEQUENCE (SIZE (0..3)) OF Load }""",
      ({"name": "head", "kind": 2, "weight": -300, "marks": BitString(b"\xa0", 5), "below": [
          {"name": "a", "marks": BitString(b"", 0), "below": []},
          {"name": "bead", "weight": 7, "marks": BitString(b"", 0), "below": []}]},
       {"name": "cafe", "marks": BitString(b"\x01\x80", 7), "below": []}),
      ({"name": "", "marks": BitString(b"", 0), "below": []}, {"name": "ox", "marks": BitString(b"", 0), "below": []}),
      ("df8180bf", "df8180bfb500ec01002cc0c041c000")),
    # An octet string that contains an encoding, and passes over what a later version has behind it.
    Fixture("parcel", """
      load #Load ::= { ENCODE STRUCTURE { body body {< size >} } WITH PER-BASIC-UNALIGNED }
      body {< REFERENCE:r >} #OCTET-STRING ::= { REPETITION-ENCODING { REPETITION-SPACE SIZE variable-with-determinant
        MULTIPLE OF octet DETERMINED BY field-to-be-used USING r } CONTENTS-ENCODING { later } COMPLETED BY
        PER-BASIC-UNALIGNED }
      later #OUTER ::= { ADDED BITS DECODING silently-ignore }
      Dock #ENCODINGS ::= { load } COMPLETED BY PER-BASIC-UNALIGNED""",
      """Load ::= SEQUENCE { size INTEGER (0..15), body OCTET STRING (CONTAINING Within) }
      Within ::= SEQUENCE { a INTEGER (0..511), b BOOLEAN }""",
      ({"size": 2, "body": Contained({"a": 300, "b": True})},), ({"size": 3, "body": Contained({"a": 0, "b": True})},),
      ("2966", "096400")),
    # The values of one class in the order of those of another: a choice's, an enumeration's, a truth's, a null's.
    Fixture("orders", """
      shade #Shade ::= { USE #Eight MAPPING ORDERED VALUES WITH PER-BASIC-UNALIGNED }
      only #Only ::= { USE #Two MAPPING ORDERED VALUES WITH PER-BASIC-UNALIGNED }
      plain #Plain ::= { USE #Held MAPPING ORDERED VALUES WITH PER-BASIC-UNALIGNED }
      #Eight ::= #INT (0..7)
      #Two ::= #INT (6..7)
      #Held ::= #CONCATENATION { held #OCTET-STRING (SIZE (1)) }
      Dock #ENCODINGS ::= { shade | only | plain } COMPLETED BY PER-BASIC-UNALIGNED""",
      """Load ::= SEQUENCE { shade Shade, only Only, plain Plain } Shade ::= CHOICE { grey INTEGER (0..3),
      colour ENUMERATED { red(7), blue(2) }, none NULL } Only ::= SEQUENCE { lit BOOLEAN }
      Plain ::= OCTET STRING (SIZE (1))""",
      ({"shade": ("grey", 2), "only": {"lit": True}, "plain": b"!"},
       {"shade": ("colour", 7), "only": {"lit": False}, "plain": b"?"},
       {"shade": ("none", NULL), "only": {"lit": True}, "plain": b"."}),
      ({"shade": ("grey", 4), "only": {"lit": True}, "plain": b"!"},), ("f3f0", "80")),
    # Each value by a list, behind a tag.
    Fixture("listed", """
      load #Load ::= { USE #Other MAPPING VALUES { "red" TO 2, "blue" TO 5, "" TO 0 } WITH Shed }
      #Other ::= [#TAG(5)] #INT (0..7)
      tag #TAG ::= { ENCODING-SPACE SIZE 5 }
      Shed #ENCODINGS ::= { tag } COMPLETED BY PER-BASIC-UNALIGNED
      Dock #ENCODINGS ::= { load } COMPLETED BY PER-BASIC-UNALIGNED""",
      "Load ::= IA5String", ("red", "blue", ""), ("green",), ("29", "0a")),
    # A number behind how many octets it has, what a pointer before all leaves out, and a flag before each element.
    Fixture("sized", """
      #Load ::= #CONCATENATION { name #Name, count #Count OPTIONAL-ENCODING #OPTIONAL, list #List }
      #Name ::= #INT (0..MAX)
      #Count ::= #INT (0..255)
      #List ::= #REPETITION { #INT (0..127) }
      name #Name ::= { ENCODING { REPLACE STRUCTURE WITH #Sized ENCODED BY sized } }
      #Sized {< #E >} ::= #CONCATENATION { octets #INT (0..15), held #E }
      sized {< #E >} #Sized {< #E >} ::= { ENCODE STRUCTURE { held long {< octets >} STRUCTURED WITH line }
        WITH PER-BASIC-UNALIGNED }
      long {< REFERENCE:r >} #INT ::= { ENCODING { ENCODING-SPACE SIZE variable-with-determinant MULTIPLE OF octet
        USING r ENCODING positive-int } }
      whole #CONCATENATION ::= { REPLACE OPTIONALS WITH #Led ENCODED BY led INSERT AT HEAD #Ptr ENCODING-SPACE }
      #Ptr ::= #INT (0..15)
      #Led {< #E >} ::= #CONCATENATION { held #E OPTIONAL-ENCODING #There }
      #There ::= #OPTIONAL
      led {< #E, REFERENCE:r, #ENCODINGS:Set >} #Led {< #E >} ::= { ENCODE STRUCTURE { held USE-SET
        OPTIONAL-ENCODING there {< r >} STRUCTURED WITH line } WITH Set }
      there {< REFERENCE:r >} #There ::= { ALIGNED TO ANY octet START-POINTER r MULTIPLE OF nibble
        PRESENCE DETERMINED BY pointer }
      list #REPETITION ::= { REPETITION-ENCODING { REPLACE COMPONENT WITH #Linked REPETITION-SPACE
        SIZE variable-with-determinant DETERMINED BY flag-to-be-set USING more } }
      #Linked {< #E >} ::= #CONCATENATION { more #BOOL, held #E }
      line #CONCATENATION ::= { ENCODING-SPACE }
      Dock #ENCODINGS ::= { name | whole | list } COMPLETED BY PER-BASIC-UNALIGNED""", "",
      ({"name": 70000, "count": 9, "list": [5, 127]}, {"name": 0, "list": [1]}),
      ({"name": 1, "list": []}, {"name": -1, "list": [1]}), ("000001", "210001", "8300117009857f")),
    # What transforms make of a value: octets as characters, nibbles by a list, characters and a number as bits.
    Fixture("turned", """
      letters #Letters ::= { USE #Two MAPPING TRANSFORMS { { OCTETS-TO-COMPOSITE-BITS }, { BITS-TO-CHAR },
        { COMPOSITE-CHAR-TO-CHARS } } WITH PER-BASIC-UNALIGNED }
      #Two ::= #CHARS (SIZE (2))
      nibbles #Nibbles ::= { USE #Octets MAPPING TRANSFORMS { { BITS-TO-COMPOSITE-BITS UNIT nibble }, { BITS-TO-BITS
        SOURCE-LIST { '0001'B, '0010'B } RESULT-LIST { '1000'B, '0100'B } }, { COMPOSITE-BITS-TO-BITS } }
        WITH PER-BASIC-UNALIGNED }
      #Octets ::= #OCTETS (SIZE (1))
      code #Code ::= { USE #Sixteen MAPPING TRANSFORMS { { CHARS-TO-COMPOSITE-CHAR }, { CHAR-TO-BITS AS iso10646
        SIZE 8 }, { COMPOSITE-BITS-TO-BITS } } WITH PER-BASIC-UNALIGNED }
      #Sixteen ::= #BITS (SIZE (16))
      five #Five ::= { USE #Fives MAPPING TRANSFORMS { { INT-TO-BITS AS positive-int SIZE fixed-to-max } } WITH back }
      #Fives ::= #BITS (SIZE (5))
      back #BITS ::= { VALUE-REVERSAL TRUE REPETITION-ENCODING { REPETITION-SPACE SIZE self-delimiting-values
        MULTIPLE OF repetitions } }
      Dock #ENCODINGS ::= { letters | nibbles | code | five } COMPLETED BY PER-BASIC-UNALIGNED""",
      """Load ::= SEQUENCE { letters Letters, nibbles Nibbles, code Code, five Five } Letters ::= OCTET STRING (SIZE (2))
      Nibbles ::= BIT STRING (SIZE (8)) Code ::= IA5String (SIZE (2)) (FROM ("0".."9" | "a".."f"))
      Five ::= INTEGER (0..20)""",
      ({"letters": b"pq", "nibbles": BitString(b"\x12", 0), "code": "4a", "five": 11},
       {"letters": b"\0\x7f", "nibbles": BitString(b"\x21", 0), "code": "ff", "five": 20}),
      ({"letters": b"pq", "nibbles": BitString(b"\x13", 0), "code": "4a", "five": 11},),
      ("027071043461d0", "02707184b461d0", "027071843461d8")),
    # What fields that the application gives tell: a size, an alternative, that something is there, where a list ends.
    Fixture("told", """
      load #Load ::= { ENCODE STRUCTURE { number number {< size >}, what what {< which >}, more USE-SET
        OPTIONAL-ENCODING there {< kind >}, list { ENCODE STRUCTURE { STRUCTURED WITH until {< last >} } WITH
        PER-BASIC-UNALIGNED }, tail USE-SET OPTIONAL-ENCODING there {< kind >} STRUCTURED WITH line }
        WITH PER-BASIC-UNALIGNED }
      #Load ::= #CONCATENATION { size #BITS (SIZE (4)), which #INT (0..7), number #Number, what #What,
        kind #INT (0..15), more #INT (0..15) OPTIONAL-ENCODING #OPTIONAL, list #REPETITION { #CONCATENATION {
        v #INT (0..7), last #INT (0..3) } }, tail #BOOL OPTIONAL-ENCODING #OPTIONAL }
      #Number ::= #INT (0..MAX)
      #What ::= #ALTERNATIVES { a #BOOL, b #INT (0..15) }
      number {< REFERENCE:r >} #Number ::= { ENCODING { ENCODING-SPACE SIZE variable-with-determinant DETERMINED BY
        field-to-be-used USING r DECODER-TRANSFORMS { { BITS-TO-INT AS positive-int } } ENCODING positive-int } }
      what {< REFERENCE:r >} #What ::= { ENCODE STRUCTURE { STRUCTURED WITH by {< r >} } WITH PER-BASIC-UNALIGNED }
      by {< REFERENCE:r >} #ALTERNATIVES ::= { ALTERNATIVE DETERMINED BY field-to-be-used USING r DECODER-TRANSFORMS {
        { INT-TO-INT modulo:2 } } }
      there {< REFERENCE:r >} #OPTIONAL ::= { PRESENCE DETERMINED BY field-to-be-set USING r ENCODER-TRANSFORMS {
        { BOOL-TO-INT AS true-one }, { INT-TO-INT multiply:5 } } }
      until {< REFERENCE:r >} #REPETITION ::= { REPETITION-ENCODING { REPETITION-SPACE SIZE variable-with-determinant
        DETERMINED BY flag-to-be-used USING r DECODER-TRANSFORMS { { INT-TO-BOOL FALSE-IS { 3 } } } } }
      line #CONCATENATION ::= { ENCODING-SPACE }
      Dock #ENCODINGS ::= { load } COMPLETED BY PER-BASIC-UNALIGNED""", "",
      ({"size": BitString(b"\x60", 4), "number": 45, "which": 5, "what": ("b", 9), "more": 3,
        "list": [{"v": 1, "last": 0}, {"v": 2, "last": 3}], "tail": True},
       {"size": BitString(b"\x10", 4), "number": 1, "which": 4, "what": ("a", True), "list": [{"v": 7, "last": 3}]}),
      ({"size": BitString(b"\x10", 4), "number": 2, "which": 4, "what": ("a", True), "list": [{"v": 7, "last": 3}]},
       {"size": BitString(b"\x10", 4), "number": 1, "which": 5, "what": ("a", True), "list": [{"v": 7, "last": 3}]},
       {"size": BitString(b"\x10", 4), "number": 1, "which": 4, "what": ("a", True), "list": [{"v": 7, "last": 2}]},
       {"size": BitString(b"\x10", 4), "number": 1, "which": 4, "what": ("a", True), "list": [{"v": 7, "last": 3}],
        "more": 1}), ("1997c0", "0987c0", "6a6ca99170")),
    # Bits in another order within their units, bits set aside in a space, and a space that the end of all tells.
    Fixture("halves", """
      #Load ::= #CONCATENATION { one #One, two #Two, tenth #Tenth, sign #Sign, rest #Rest }
      #One ::= #INT (0..65535)
      #Two ::= #INT (0..65535)
      #Tenth ::= #INT (20..300)
      #Sign ::= #BOOL
      #Rest ::= #BOOL
      one #One ::= { ENCODING { ENCODING-SPACE SIZE 2 MULTIPLE OF octet ENCODING positive-int BIT-REVERSAL
        reverse-half-units } }
      two #Two ::= { ENCODING { ENCODING-SPACE SIZE 2 MULTIPLE OF octet ENCODING positive-int BIT-REVERSAL
        reverse-bits-in-half-units } }
      tenth #Tenth ::= { ENCODING { IF bounded-without-negatives ENCODING-SPACE SIZE fixed-to-max TRANSFORMS {
        { INT-TO-INT subtract:lower-bound }, { INT-TO-INT divide:4 } } ENCODING positive-int } }
      sign #Sign ::= { ENCODING-SPACE SIZE 5 VALUE-PADDING JUSTIFIED left:1 PRE-PADDING one UNUSED BITS
        DETERMINED BY not-needed }
      rest #Rest ::= { ENCODING-SPACE SIZE encoder-option-with-determinant DETERMINED BY container USING OUTER
        VALUE-PADDING JUSTIFIED right:0 PRE-PADDING one UNUSED BITS DETERMINED BY not-needed }
      Dock #ENCODINGS ::= { one | two | tenth | sign | rest } COMPLETED BY PER-BASIC-UNALIGNED""", "",
      ({"one": 0x1234, "two": 0x1234, "tenth": 100, "sign": True, "rest": True},
       {"one": 0, "two": 65535, "tenth": 20, "sign": False, "rest": False}),
      ({"one": 0, "two": 0, "tenth": 21, "sign": False, "rest": False},), ("214384c2a98f", "214384c229")),
    # Components that begin at a nibble, bits between them, and in a field how many bits of a space are unused.
    Fixture("grid", """
      #Load ::= #CONCATENATION { first #INT (0..7), gap #PAD, size #INT (0..7), spare #INT (0..15), list #List }
      #List ::= #REPETITION { #INT (0..15) }
      load #Load ::= { ENCODE STRUCTURE { list list {< size, spare >} STRUCTURED WITH aligned } WITH Grid }
      gap #PAD ::= { ENCODING-SPACE SIZE 6 PAD-PATTERN bits:'10'B }
      list {< REFERENCE:r, REFERENCE:u >} #List ::= { ENCODE STRUCTURE { STRUCTURED WITH space {< r, u >} }
        WITH PER-BASIC-UNALIGNED }
      space {< REFERENCE:r, REFERENCE:u >} #REPETITION ::= { REPETITION-ENCODING { REPETITION-SPACE
        SIZE variable-with-determinant MULTIPLE OF octet USING r VALUE-PADDING JUSTIFIED left:3 PRE-PADDING one
        UNUSED BITS USING u } }
      aligned #CONCATENATION ::= { ALIGNED TO NEXT nibble PADDING one ENCODING-SPACE CONCATENATION ALIGNMENT aligned }
      Grid #ENCODINGS ::= { gap } COMPLETED BY PER-BASIC-UNALIGNED
      Dock #ENCODINGS ::= { load } COMPLETED BY PER-BASIC-UNALIGNED""", "",
      ({"first": 5, "list": [1, 2, 3]}, {"first": 0, "list": [15]}), ({"first": 0, "list": []}, {"first": 0, "list": [1] * 15}),
      ("bab54e24", "bab50e2460")),
    # A type within another structure, which has what nothing goes to, and all integers in the order of a choice.
    Fixture("fields", """
      load #Load ::= { USE #Other MAPPING FIELDS WITH Other }
      #Other ::= #SEQUENCE { nil #NULL, kind #ENUMERATED, extra #BOOLEAN OPTIONAL-ENCODING #OPTIONAL, places #SEQUENCE {
        x #INTEGER (0..15), y #INTEGER (0..15) } OPTIONAL-ENCODING #OPTIONAL, far #Far }
      #Far ::= #INTEGER (0..MAX)
      far #Far ::= { USE #Either MAPPING ORDERED VALUES WITH PER-BASIC-UNALIGNED }
      #Either ::= #CHOICE { near #INT (0..3), beyond #INTEGER (0..MAX) }
      Other #ENCODINGS ::= { far } COMPLETED BY PER-BASIC-UNALIGNED
      Dock #ENCODINGS ::= { load } COMPLETED BY PER-BASIC-UNALIGNED""",
      """Load ::= SEQUENCE { kind ENUMERATED { a(1), b(9), c(4) }, places SEQUENCE { x INTEGER (0..15), y INTEGER (0..15) }
      DEFAULT { x 1, y 2 }, far INTEGER (0..MAX) }""",
      ({"kind": 9, "places": {"x": 3, "y": 4}, "far": 2}, {"kind": 1, "far": 70}),
      ({"kind": 2, "far": 0},), ("880a10", "38")),
    # A text behind the two digits of its size, and what is as usual left out, a part of it as usual itself.
    Fixture("sign", """
      load #Load ::= { USE #Sign MAPPING FIELDS WITH { ENCODE STRUCTURE { lamp USE-SET OPTIONAL-ENCODING there {< lit >},
        text text {< size >} STRUCTURED WITH line } WITH Sign } }
      #Sign ::= #CONCATENATION { lit #BOOL, size #Digits, lamp #Lamp OPTIONAL-ENCODING #OPTIONAL, text #Text }
      #Digits ::= #CHARS (SIZE (2))
      #Text ::= #IA5String
      digits #Digits ::= { TRANSFORMS { { CHAR-TO-BITS AS iso10646 SIZE 8 } } REPETITION-ENCODING { REPETITION-SPACE
        SIZE self-delimiting-values MULTIPLE OF repetitions } }
      text {< REFERENCE:r >} #Text ::= { TRANSFORMS { { CHAR-TO-BITS AS iso10646 SIZE 8 } } REPETITION-ENCODING {
        REPETITION-SPACE SIZE variable-with-determinant MULTIPLE OF repetitions USING r ENCODER-TRANSFORMS {
        { INT-TO-CHARS SIZE 2 PADDING zeros } } } }
      there {< REFERENCE:r >} #OPTIONAL ::= { PRESENCE USING r }
      line #CONCATENATION ::= { ENCODING-SPACE }
      Sign #ENCODINGS ::= { digits | line } COMPLETED BY PER-BASIC-UNALIGNED
      Dock #ENCODINGS ::= { load } COMPLETED BY PER-BASIC-UNALIGNED""",
      """Load ::= SEQUENCE { lamp Lamp DEFAULT { power 40 }, text IA5String }
      Lamp ::= SEQUENCE { colour INTEGER (0..7) DEFAULT 3, power INTEGER (0..255) }""",
      ({"text": "Quay 3"}, {"lamp": {"colour": 1, "power": 9}, "text": ""}, {"lamp": {"power": 41}, "text": "in"}),
      ({"lamp": {"colour": 8, "power": 9}, "text": ""}, {"text": "x" * 100}), ("189d00", "181b28ba", "1818c13f80")),
    # A type by the ALIGNED variant of PER: what begins an octet, behind zeros, and what does not.
    Fixture("berth", "Dock #ENCODINGS ::= PER-BASIC-ALIGNED",
      """Load ::= SEQUENCE { ready BOOLEAN, length INTEGER (0..70000), name IA5String (SIZE (1..12)),
      code NumericString (SIZE (4)), crew SEQUENCE OF INTEGER (0..255), kind CHOICE { cargo OCTET STRING (SIZE (3)),
      idle NULL }, lights BIT STRING (SIZE (17)) OPTIONAL }""",
      ({"ready": True, "length": 300, "name": "Quay 3", "code": "0417", "crew": [12, 200], "kind": ("cargo", b"tea"),
        "lights": BitString(b"\xa5\x5a\x80", 7)},
       {"ready": False, "length": 70000, "name": "x", "code": "    ", "crew": [], "kind": ("idle", NULL)}),
      ({"ready": True, "length": 70001, "name": "x", "code": "0000", "crew": [], "kind": ("idle", NULL)},
       {"ready": True, "length": 0, "name": "x", "code": "12a4", "crew": [], "kind": ("idle", NULL)}),
      ("d8012c505175617920331528020cc800746561a55a80", "f0012c505175617920331528020cc800746561a55a80", "d0012c50")),
    # CANONICAL-PER as one: a set in the order of its elements' encodings, and no DEFAULT that is written.
    Fixture("manifest", "Dock #ENCODINGS ::= PER-CANONICAL-ALIGNED",
      """Load ::= SEQUENCE { ports SET OF Port, draught INTEGER (0..31) DEFAULT 9, pilot Pilot DEFAULT { name "none" } }
      Port ::= CHOICE { near BOOLEAN, far OCTET STRING (SIZE (3)) }
      Pilot ::= SEQUENCE { name IA5String (SIZE (0..8)), grade INTEGER (0..3) DEFAULT 1 }""",
      ({"ports": [("far", b"Rio"), ("near", True), ("far", b"Ayr"), ("near", False)], "draught": 12},
       {"ports": [], "pilot": {"name": "Ann", "grade": 3}}),
      ({"ports": [("near", True)], "draught": 32},),
      ("8004484179728052696f60", "800048", "4000206e6f6e65")),
    # The same rules around what an object encodes: a DEFAULT that is written is refused at once.
    Fixture("ledger", """
      entry #Entry ::= { ENCODING { ENCODING-SPACE SIZE 12 ENCODING positive-int } }
      Dock #ENCODINGS ::= { entry } COMPLETED BY PER-CANONICAL-UNALIGNED""",
      """Load ::= SEQUENCE { first Entry, paid BOOLEAN DEFAULT FALSE, notes SEQUENCE OF Entry DEFAULT { 7 },
      tags SET OF INTEGER (0..15) } Entry ::= INTEGER (0..4095)""",
      ({"first": 4095, "paid": True, "notes": [1, 2], "tags": [9, 3, 12]}, {"first": 0, "tags": []}),
      ({"first": 4096, "tags": []},), ("800000", "40000401c000", "00000a4c")),
    # What the scratch memory is counted by: a structure within itself, and elements and characters without bits.
    Fixture("nest", "Dock #ENCODINGS ::= PER-BASIC-UNALIGNED",
      """Load ::= SEQUENCE { within Load OPTIONAL, nulls SEQUENCE OF NULL,
      ones IA5String (FROM ("a")) (SIZE (0..7)) }""",
      ({"within": {"nulls": [], "ones": ""}, "nulls": [NULL, NULL], "ones": "aaa"}, {"nulls": [], "ones": "a"}),
      ({"nulls": [], "ones": "b"},), ("ff", "8000", "c0000000", "000800")),
    # A NULL that the end of the whole encoding ends, behind a component that may be absent: its space has the units
    # of its pattern and no other, and what #OUTER adds is less than an octet (25.3.4).
    Fixture("last", """
      #There ::= #OPTIONAL
      there {< REFERENCE:r >} #There ::= { START-POINTER r PRESENCE DETERMINED BY pointer }
      #At ::= #INT (0..65535)
      at #At ::= { ENCODING { ENCODING-SPACE SIZE 16 ENCODING positive-int } }
      #Mark ::= #NUL
      mark #Mark ::= { ENCODING-SPACE NULL-PATTERN bits:'10111'B }
      #Last ::= #NUL
      last #Last ::= { ENCODING-SPACE SIZE variable-with-determinant MULTIPLE OF 3 DETERMINED BY container USING OUTER
        NULL-PATTERN bits:'111'B }
      #Load ::= #CONCATENATION { n #At, m #Mark OPTIONAL-ENCODING #There, z #Last }
      load #Load ::= { ENCODE STRUCTURE { n at, m mark OPTIONAL-ENCODING there {< n >}, z last STRUCTURED WITH
        { ENCODING-SPACE CONCATENATION ALIGNMENT none } } }
      outer #OUTER ::= { PADDING MULTIPLE OF octet POST-PADDING one }
      Dock #ENCODINGS ::= { load | outer }""",
      "", ({"m": NULL, "z": NULL}, {"z": NULL}), (), ("0010bffe", "0010bfff", "0010bf00", "0000ffff", "0010")),
)  # fmt: skip


@functools.cache
def codecs() -> dict[str, tuple[Codec, Codec]]:
    """For each fixture the codec of the oracle, and that whose tables are written."""
    made = {}
    for one in FIXTURES:
        spec = specification(one.text, one.types, one.extensions)
        asked = spec.structure("Yard", "#Load"), spec.set("Yard", "Dock")
        made[one.name] = Planner(spec).codec(*asked), cgen.plan(spec, *asked)
    return made


def _literal(text: str) -> str:
    """A literal of C, on as many lines as it needs."""
    lines = textwrap.wrap(text, 110, drop_whitespace=False, break_on_hyphens=False) or [""]
    return "\n    ".join('"' + line.replace('"', '\\"') + '"' for line in lines)


def _place(said: str) -> str:
    """The component that a refusal names, or nothing."""
    return _literal(said.split(": ")[0] if said.startswith("#Load") else "")


def _cases() -> str:
    out = [
        "/* Generated by bcir/tests/ecn_codec_fixtures.py -- do not edit.",
        " *",
        " * ECN_CODEC(codec), and of each codec",
        " *   ECN_WRITES(codec, bits, octets, value, what is read back)",
        " *   ECN_NO_ENCODING(codec, value, where, if that is known)",
        " *   ECN_REFUSES(codec, octets, where, if that is known)",
        " */",
    ]
    for one in FIXTURES:
        oracle, tables = codecs()[one.name]
        shape = Shapes().of(tables.whole.op)
        out.append(f"ECN_CODEC({one.name})")
        for value in one.values:
            _, said = told(oracle, "e", value)
            _, (read, bits) = told(oracle, "d", said)
            assert bits == len(said), (one.name, value)
            given = shape.tree(value)
            texts = [f'{bits}, "{octets_of(said).hex()}"', _literal(written(given))]
            texts.append(_literal(marked(given, shape.tree(read), shape)))
            out.append(f"ECN_WRITES({one.name}, " + ",\n    ".join(texts) + ")")
        for value in one.unwritten:
            verdict, said = told(oracle, "e", value)
            assert verdict == "REFUSED", (one.name, value, said)
            text = _literal(written(shape.tree(value)))
            out.append(f"ECN_NO_ENCODING({one.name}, {text}, {_place(said)})")
        for octets in one.unread:
            verdict, said = told(oracle, "d", "".join(f"{o:08b}" for o in bytes.fromhex(octets)))
            assert verdict == "REFUSED", (one.name, octets, said)
            out.append(f'ECN_REFUSES({one.name}, "{octets}", {_place(said)})')
    return "\n".join(out) + "\n"


def files() -> dict[str, str]:
    """The files that are in `runtime/c`, by their names."""
    made = cgen.generate({name: tables for name, (_, tables) in codecs().items()}, prefix=PREFIX)
    return {
        made.header_name: made.header,
        made.header_name.removesuffix(".h") + ".c": made.source,
        CASES: _cases(),
    }


def stale() -> list[str]:
    """The files that are not as they would be written now."""
    out = []
    for name, text in files().items():
        try:
            with open(os.path.join(RUNTIME, name), encoding="utf-8", newline="") as file:
                same = file.read() == text
        except OSError:
            same = False
        if not same:
            out.append(name)
    return out


def fuzz_seeds() -> list[tuple[str, bytes]]:
    """What `runtime/c/fuzz_ecn_codec.c` begins with: each encoding, and each message that is refused, behind the number
    of its codec and how much scratch memory there is at first."""
    out = []
    for i, one in enumerate(FIXTURES):
        oracle = codecs()[one.name][0]
        messages = [octets_of(told(oracle, "e", value)[1]) for value in one.values]
        messages += [bytes.fromhex(octets) for octets in one.unread]
        for number, message in enumerate(messages):
            out.append((f"{one.name}-{number}", bytes((i, 4 * number, 0)) + message))
    return out


def main(arguments: list[str]) -> int:
    if arguments not in ([], ["--write"]):
        print("usage: python3 -m bcir.tests.ecn_codec_fixtures [--write]", file=sys.stderr)
        return 2
    old = stale()
    if arguments:
        for name in old:
            with open(os.path.join(RUNTIME, name), "w", encoding="utf-8", newline="\n") as file:
                file.write(files()[name])
        print(f"written: {', '.join(old) or 'nothing, all are as they should be'}")
        return 0
    print(f"stale: {', '.join(old)}" if old else "the fixtures' files are as they should be")
    return bool(old)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

"""One record in every encoding, each field of it worked out by hand from the standard's clauses.

The standards end with such an example. This one is BCIR's own: a voyage, with tags of two classes and of both kinds, a SET
whose components are not written in the order of their tags, an OPTIONAL one, a DEFAULT, named bits, sizes, an alphabet, a
CHOICE and an addition behind an extension marker. The octets of DER and of both variants of CANONICAL-PER are also those of
Erlang/OTP's compiler (`asn1ct` 5.0.21), which shares no code with BCIR, and so are the members that it has for a writer of JSON.
"""

from __future__ import annotations

import json
import re

from bcir.asn1 import tool
from bcir.asn1.admit import same_value, violations
from bcir.asn1.codec import NULL
from bcir.frontends.asn1 import compile_module
from bcir.tests.asn1_c_codecs import by_hand, in_octets, no_warning
from bcir.tests.test_asn1_x682_codecs import bits_of

_MODULE = """Harbour DEFINITIONS ::= BEGIN
Voyage ::= [APPLICATION 7] IMPLICIT SET {
  master [0] VisibleString (SIZE (1..20)),
  ship   Ship,
  calls  [3] IMPLICIT SEQUENCE OF Call DEFAULT {},
  cargo  [2] IMPLICIT Cargo,
  berth  [1] IMPLICIT INTEGER (1..60) OPTIONAL,
  ...,
  pilot  [4] IMPLICIT BOOLEAN DEFAULT FALSE }
Ship ::= [APPLICATION 1] IMPLICIT SEQUENCE { name VisibleString, draught INTEGER (0..300) }
Cargo ::= BIT STRING { bulk(0), tanks(1), reefers(4) }
Call ::= SEQUENCE {
  port IA5String (SIZE (5)) (FROM ("A".."Z")),
  day  INTEGER (1..366),
  kind CHOICE { load [0] IMPLICIT NULL, unload [1] IMPLICIT INTEGER (0..65535), ... } }
END
"""
_VOYAGE = {
    "master": "A. Oduya",
    "ship": {"name": "Petrel", "draught": 87},
    "calls": [
        {"port": "NLRTM", "day": 36, "kind": ("load", NULL)},
        {"port": "SEGOT", "day": 40, "kind": ("unload", 1200)},
    ],
    "cargo": bits_of("10001"),  # {bulk, reefers}
    "berth": 14,
    "pilot": True,
}

#: X.690: a tag, a length and the contents; of a SET in the order of the tags, APPLICATION before the context's (10.3).
_DER = """
67 43                                   -- [APPLICATION 7], constructed, of 67 octets
  61 0B                                 -- ship, [APPLICATION 1] in the place of the SEQUENCE's tag
    1A 06 50 65 74 72 65 6C             -- "Petrel"
    02 01 57                            -- 87
  A0 0A 1A 08 41 2E 20 4F 64 75 79 61   -- master: [0] is EXPLICIT, so the tag of VisibleString is there too
  81 01 0E                              -- berth
  82 02 03 88                           -- cargo: 10001 and three bits that are not used
  A3 1E                                 -- calls
    30 0C 16 05 4E 4C 52 54 4D 02 01 24 80 00
    30 0E 16 05 53 45 47 4F 54 02 01 28 81 02 04 B0
  84 01 FF                              -- pilot, TRUE in the one way that DER has (11.1)
"""
#: X.691: the additions are there, and berth and calls are (19.1, 19.2); the components in the order of their tags (21).
_UPER = """
1 11
00000110 1010000 1100101 1110100 1110010 1100101 1101100  -- a length of 8 bits, characters of 7 (30.5.2)
001010111                                                 -- 87 of 301 values, in 9 bits (11.5.6)
00111 1000001 0101110 0100000 1001111 1100100 1110101 1111001 1100001  -- 8 of 1..20
001101                                                    -- 14 of 1..60
00000101 10001
00000010                                                  -- two calls
01101 01011 10001 10011 01100 000100011 0 0               -- letters by their places in A..Z (30.5.4), the day less 1
10010 00100 00110 01110 10011 000100111 0 1 0000010010110000
0 000000 1                                                -- one addition may be there, and is (19.7, 19.8)
00000001 1 0000000                                        -- as an open type of one octet (11.2)
"""
_APER = """
1 11
| 00000110 | 01010000 01100101 01110100 01110010 01100101 01101100  -- characters of 8 bits
| 00000000 01010111                                       -- more than 256 values: two octets (11.5.7.3)
00111 | 01000001 00101110 00100000 01001111 01100100 01110101 01111001 01100001
001101
| 00000101 | 10001
| 00000010
| 01001110 01001100 01010010 01010100 01001101 | 00000000 00100011 0 0  -- with 8 bits a character is its own number
| 01010011 01000101 01000111 01001111 01010100 | 00000000 00100111 0 1 | 00000100 10110000
0 000000 1 | 00000001 | 1 0000000
"""
#: X.696: a preamble (16.2); a size of one number and a range of numbers say how long a field is, so no length is sent.
_COER = """
E0                              -- additions, berth and calls are there
06 50 65 74 72 65 6C 0057       -- 0..300 has two octets (10.3)
08 41 2E 20 4F 64 75 79 61
0E
02 03 88                        -- a length, the bits that are not used, the bits (13.3)
01 02                           -- the quantity 2, as a length and a number (17.2)
4E 4C 52 54 4D 0024 80          -- the tag of `load` (20.1), and NULL has no octets
53 45 47 4F 54 0028 81 04B0
02 07 80                        -- a bit for each addition (16.4)
01 FF                           -- the addition in a string of octets (16.5)
"""
_CXER = """
<Voyage>
  <ship><name>Petrel</name><draught>87</draught></ship>
  <master>A. Oduya</master>
  <berth>14</berth>
  <cargo>10001</cargo>
  <calls>
    <Call><port>NLRTM</port><day>36</day><kind><load/></kind></Call>
    <Call><port>SEGOT</port><day>40</day><kind><unload>1200</unload></kind></Call>
  </calls>
  <pilot><true/></pilot>
</Voyage>
"""
_JER = """{
  "master": "A. Oduya", "ship": {"name": "Petrel", "draught": 87},
  "calls": [{"port": "NLRTM", "day": 36, "kind": {"load": null}},
            {"port": "SEGOT", "day": 40, "kind": {"unload": 1200}}],
  "cargo": {"value": "88", "length": 5}, "berth": 14, "pilot": true }"""


def _fields(text: str) -> str:
    return " ".join(re.sub("--.*", "", text).split())


def _encodings() -> dict[str, bytes]:
    return {
        "der": bytes.fromhex(_fields(_DER)),
        "uper": in_octets(_fields(_UPER), False),
        "aper": in_octets(_fields(_APER), True),
        "coer": bytes.fromhex(_fields(_COER)),
        "cxer": re.sub(r">\s+<", "><", _CXER.strip()).encode(),  # no white space between elements
    }


def test_one_record_has_the_octets_that_the_clauses_give_it_under_each_rule():
    kind = compile_module(_MODULE, "harbour").module.types["Voyage"]
    assert not violations(kind, _VOYAGE)
    for rule, octets in _encodings().items():
        name = "Voyage" if rule == "cxer" else None  # a document of XML is called by its type
        wrote = tool.encode(kind, _VOYAGE, rule, name)
        assert wrote == octets, (rule, wrote.hex(), octets.hex())
        assert same_value(kind, tool.decode(kind, octets, rule, name), _VOYAGE), rule
    assert json.loads(tool.encode(kind, _VOYAGE, "cjer")) == json.loads(_JER)
    assert same_value(kind, tool.decode(kind, _JER.encode(), "jer"), _VOYAGE)


def test_the_generated_c_has_the_same_octets_of_the_record():
    types = compile_module(_MODULE, "harbour").module.types
    each = {rule: octets for rule, octets in _encodings().items() if rule != "cxer"}
    with no_warning():
        by_hand(types, [("Voyage", _VOYAGE, each)])

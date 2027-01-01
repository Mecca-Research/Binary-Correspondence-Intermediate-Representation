"""IF-5: the backend's rules (docs/BCIR_INTERFACE_PHASE_ROADMAP.md, IF-5).

IF-5a, aligned PER. cgen built COER and UNALIGNED PER; CANONICAL-PER ALIGNED is UPER's fields
octet-aligned where X.691 11.1.4 says -- before an unconstrained or semi-constrained number, a
length, an octet string past two octets, a BIT STRING past 16 bits, a string past 16 bits --
with 11.5.7's constrained whole numbers (a bit-field below 256 values, one aligned octet at 256,
two up to 64K, a length and aligned octets past that) and 30.5.2's character widths rounded to a
power of two. cgen's APER is UPER's emitters with those differences (`self.aligned`), held to
the oracle's ALIGNED variant over IF-3's generated values for every corpus type
(`test_asn1_random_values`), over the vectors below, and on damaged input: a set pad bit before
an aligned field and 11.5.7.4's offset in more octets than it needs are refused, as the oracle
refuses them.

IF-5b, DER out and BER in (`bcir.asn1.cgen_der`). cgen's `der` rule writes X.690's DER: every
tag form -- EXPLICIT over IMPLICIT, application and private classes, high tag numbers, a tagged
type through a reference -- a DEFAULT left out, a version bracket's members as components, a SET
by tag (an untagged CHOICE by the alternative it holds) and a SET OF by its octets; its decoder
reads every BER spelling the oracle reads and nothing it refuses (a mutation differential against
the oracle's BER and DER decoders, held to the constraints the C carries through `admit`), and
its DER-in entry point refuses every second spelling. Three oracle defects the slice found are
witnessed here: a DER SET was sorted as a SET OF's octets (X.690 10.3 orders by tag), a SET OF
under an IMPLICIT tag escaped 11.6 under strict DER, and a constructed NULL was read (8.8.1).

`tools/testing/faults/if5.json` breaks each rule.
"""

from __future__ import annotations

from bcir.asn1 import oer, per
from bcir.asn1.codec import NULL, Asn1Error, Oid, Strictness
from bcir.asn1.values import BitString
from bcir.frontends.asn1 import compile_module

A = per.PerVariant.ALIGNED
COER = oer.OerRules.CANONICAL

_APER_SRC = """T DEFINITIONS AUTOMATIC TAGS ::= BEGIN
S ::= SEQUENCE {
  a INTEGER (0..7), b INTEGER (0..255), c INTEGER (0..256), d INTEGER (0..65535),
  e INTEGER (0..100000), f INTEGER (5..MAX), g INTEGER, h BOOLEAN,
  i OCTET STRING (SIZE (2)), j OCTET STRING (SIZE (3)), k OCTET STRING (SIZE (0..10)),
  l OCTET STRING, m BIT STRING (SIZE (12)), n BIT STRING (SIZE (20)), o BIT STRING,
  p IA5String, q IA5String (SIZE (2)), r NumericString (SIZE (5)), s UTF8String,
  t SEQUENCE (SIZE (0..300)) OF BOOLEAN, u UTCTime, v ENUMERATED { x, y, z },
  w CHOICE { p1 BOOLEAN, p2 INTEGER (0..3) }, x OBJECT IDENTIFIER, ..., y INTEGER (0..1000) }
G ::= SEQUENCE { a INTEGER (0..7), b INTEGER (0..255) }
H ::= INTEGER (0..100000)
Q ::= SEQUENCE { a BOOLEAN, b IA5String (SIZE (3)), c BOOLEAN, d NumericString (SIZE (1..10)),
  e BOOLEAN, f IA5String (SIZE (2)) }
END
"""
_BASE = {
    "a": 5, "b": 200, "c": 256, "d": 40000, "e": 99999, "f": 70000, "g": -129, "h": True,
    "i": b"ab", "j": b"xyz", "k": b"12345", "l": b"hello", "m": BitString(b"\xab\xc0", 4),
    "n": BitString(b"\xab\xcd\xe0", 4), "o": BitString(b"\x80", 7), "p": "hi", "q": "ok",
    "r": "12 34", "s": "été", "t": [True, False, True], "u": "991231235959Z", "v": 2,
    "w": ("p2", 3), "x": Oid((1, 2, 840)),
}  # fmt: skip
_VALUES = [
    _BASE,
    {**_BASE, "y": 777, "l": b"", "k": b"", "o": BitString(b"", 0), "t": [], "e": 0, "c": 0,
     "f": 5},
]  # fmt: skip

#: (root, APER octets): G's `b` after three bits and five pad bits, H's 11.5.7.4 long form --
#: each a valid encoding, a set pad bit, or more offset octets than the value needs.
_DAMAGE = (
    ("G", "a0c8"), ("G", "a1c8"), ("G", "a4c8"),
    ("H", "40012c"), ("H", "8000012c"), ("H", "41012c"),
)  # fmt: skip


def test_cgen_writes_aligned_per_as_the_oracle_does():
    """Every alignment X.691 11.1.4 places, every 11.5.7 case (`c`'s 257 values take two aligned
    octets, `d`'s 64K two, `e`'s 100001 a length and the offset's octets), 30.5.2's widths
    (IA5String's 7 bits are 8), times as 8-bit VisibleString, and an addition's open type:
    cgen's APER writes the oracle's octets and reads them back; its decoders give the oracle's
    verdicts on a set pad bit and on a long offset."""
    from bcir.asn1.cgen import APER, COER as CGEN_COER, UPER  # noqa: N811
    from bcir.tests.test_asn1_cgen import _ARENA, _schema_codec

    types = compile_module(_APER_SRC, "t.asn1").module.types
    run = _schema_codec(_APER_SRC, "S", [CGEN_COER, UPER, APER], _VALUES)
    if run is None:
        return  # no C compiler on this host
    for index, value in enumerate(_VALUES):
        want = per.encode_per(types["S"], value, variant=A).hex()
        assert run([f"enc aper {index}"]) == [f"OK {want}"], index
        (got,) = run([f"dec aper {_ARENA} {want}"])
        assert got.split()[2] == want, got
        assert want != per.encode_per(types["S"], value).hex()  # not UPER's octets
    # Strings after odd bit fields, where an alignment shows: 3 x 8 and 10 x 4 bits pass 16
    # (30.5.7), 2 x 8 does not and stays where the BOOLEAN left it.
    q_values = [{"a": True, "b": "abc", "c": False, "d": "0 9", "e": True, "f": "hi"}]
    q_run = _schema_codec(_APER_SRC, "Q", [APER], q_values)
    want = per.encode_per(types["Q"], q_values[0], variant=A).hex()
    assert q_run(["enc aper 0"]) == [f"OK {want}"], want
    assert q_run([f"dec aper {_ARENA} {want}"])[0].split()[2] == want
    reached = set()
    for root, octets in _DAMAGE:
        (got,) = _schema_codec(_APER_SRC, root, [APER])([f"dec aper {_ARENA} {octets}"])
        try:
            per.decode_per(bytes.fromhex(octets), types[root], variant=A)
            oracle = "OK"
        except Asn1Error:
            oracle = "ERR"
        assert ("OK" if got.startswith("OK") else "ERR") == oracle, (root, octets, got)
        reached.add(oracle)
    assert reached == {"OK", "ERR"}


def test_cgens_aper_codecs_survive_a_sanitized_campaign():
    from bcir.tests.test_asn1_if4 import _campaign

    _campaign(_APER_SRC, "S", list(_VALUES), runs=200000, tolerant=True, aper=True)


# --- IF-5b: DER out, BER in ---------------------------------------------------------------------

_DER_SRC = """T DEFINITIONS IMPLICIT TAGS ::= BEGIN
D ::= SEQUENCE {
  a [0] INTEGER (0..255),
  b [1] EXPLICIT BOOLEAN DEFAULT TRUE,
  c [APPLICATION 30] OCTET STRING OPTIONAL,
  d [2] SET OF INTEGER,
  e CHOICE { x [3] INTEGER, y [APPLICATION 4] IA5String, z [PRIVATE 200] NULL },
  f BIT STRING,
  g OBJECT IDENTIFIER,
  h [31] UTF8String,
  i GeneralizedTime,
  j ENUMERATED { r(0), s(5), t(-3) },
  k INTEGER,
  l [5] EXPLICIT [6] INTEGER (0..MAX),
  m SEQUENCE { p BMPString, q UTCTime } OPTIONAL,
  n [7] EXPLICIT TYPE-IDENTIFIER.&Type OPTIONAL,
  ...,
  [[ o [9] INTEGER, p [10] BOOLEAN OPTIONAL ]],
  q [11] INTEGER OPTIONAL
}
U ::= SET { p [5] INTEGER, q C2, r [0] SEQUENCE { s INTEGER }, ..., t [9] BOOLEAN OPTIONAL }
C2 ::= CHOICE { m [APPLICATION 9] INTEGER, n [PRIVATE 1] BOOLEAN }
N ::= [APPLICATION 3] EXPLICIT SEQUENCE { u UTCTime, v PrintableString (SIZE (1..10)) }
R ::= SEQUENCE { v INTEGER, next [0] EXPLICIT R OPTIONAL }
P ::= [APPLICATION 7] INTEGER
END
"""
_DER_VALUES = {
    "D": [
        {"a": 200, "b": False, "c": b"\x01\x02", "d": [3, 1, 256, -1], "e": ("y", "hi"),
         "f": BitString(b"\xa0", 5), "g": Oid((1, 2, 840, 113549)), "h": "h\u00e9llo",
         "i": "20240229123456.5Z", "j": -3, "k": -129, "l": 2**64 - 1,
         "m": {"p": "\u00e9t\u00e9", "q": "991231235959Z"}, "n": bytes.fromhex("3003020101"),
         "o": 5, "p": True, "q": 7},
        {"a": 0, "d": [], "e": ("z", NULL), "f": BitString(b"", 0), "g": Oid((2, 999, 3)), "h": "",
         "i": "20240101000000Z", "j": 5, "k": 2**63 - 1, "l": 0},
        {"a": 1, "b": True, "d": [7], "e": ("x", -1), "f": BitString(b"\xff\xfe", 1),
         "g": Oid((1, 3)), "h": "x", "i": "19991231235959Z", "j": 0, "k": -(2**63), "l": 128,
         "o": 1, "n": bytes.fromhex("0500")},
    ],
    "U": [{"p": 1, "q": ("m", 3), "r": {"s": 7}},
          {"p": 1, "q": ("n", True), "r": {"s": 300}, "t": False}],
    "N": [{"u": "991231235959Z", "v": "ABC"}],
    "R": [{"v": 1, "next": {"v": 2, "next": {"v": 3}}}],
    "P": [-5, 0, 2**40],
}  # fmt: skip


def _der_module():
    from bcir.asn1.schema import Module

    return Module("T", (), compile_module(_DER_SRC, "t.asn1").module.types)


#: Values of D no DER spells, each refused by the oracle's encoder and by cgen's: an open type's
#: octets that are not DER (TRUE as 01, an indefinite length, a constructed string, not one
#: encoding), a GeneralizedTime that does not say how far it is from UTC (11.7.1), a set padding bit,
#: a version bracket carried without its mandatory member (X.680 25.1).
_DER_UNWRITABLE = [
    {**_DER_VALUES["D"][1], "n": bytes.fromhex("010101")},
    {**_DER_VALUES["D"][1], "n": bytes.fromhex("308002010100 00".replace(" ", ""))},
    {**_DER_VALUES["D"][1], "n": bytes.fromhex("2406040161040162")},
    {**_DER_VALUES["D"][1], "n": bytes.fromhex("05000500")},
    {**_DER_VALUES["D"][1], "i": "20240101000000.5"},
    {**_DER_VALUES["D"][1], "f": BitString(b"\x81", 1)},
    {**_DER_VALUES["D"][1], "p": True},
]


def test_cgen_writes_der_as_the_oracle_does():
    """Every tag form, a DEFAULT left out, a version bracket's members as components, a SET by
    tag with an untagged CHOICE placed by the alternative it holds (`U`'s [APPLICATION 9] before
    [0], its [PRIVATE 1] after [5]), a SET OF sorted, an open type, a recursive type and a tagged
    primitive root: cgen's DER is the oracle's, and both its decoders read it back to itself.
    What DER has no spelling for, both encoders refuse."""
    from bcir.asn1.cgen_der import DER
    from bcir.tests.test_asn1_cgen import _ARENA, _schema_codec

    module = _der_module()
    for root, values in _DER_VALUES.items():
        extra = _DER_UNWRITABLE if root == "D" else []
        run = _schema_codec(_DER_SRC, root, [DER], values + extra)
        if run is None:
            return  # no C compiler on this host
        for index, value in enumerate(values):
            want = module.encode(root, value).hex()
            assert run([f"enc der {index}"]) == [f"OK {want}"], (root, index)
            for rule in ("der", "der!"):
                (got,) = run([f"dec {rule} {_ARENA} {want}"])
                assert got.split()[0] == "OK" and got.split()[2] == want, (root, rule, got)
        for index, value in enumerate(extra, len(values)):
            try:
                module.encode(root, value)
            except Asn1Error:
                pass
            else:
                raise AssertionError(f"the oracle wrote DER for {value!r}")
            assert run([f"enc der {index}"]) == ["ERR 4"], (root, value)


#: (root, BER octets the schema-free respeller cannot write): strings and SET OFs under IMPLICIT
#: tags sent constructed, nested segments, a BOOLEAN's TRUE as 7f, a DEFAULT sent at its value,
#: a SET's components out of order, BER's times without seconds or with an offset.
_BER_VECTORS = (
    ("N", "63803080170b393931323331323335395a130341424300000000"),  # no seconds; indefinite
    ("N", "63183016170f393931323331323335392b313030301303414243"),  # a +hhmm offset
    ("N", "631a30183711040639393132333104073233353935395a1303414243"),  # in two segments
    ("U", "310b850101a003020107490103"),  # out of tag order
    ("U", "3180a0030201078501014901030000"),
    ("U", "310e850101a00302010749010389017f"),  # TRUE as 7f
    ("D", "303c800100a1030101ffa200df81480003010006038837039f1f00180f3230323430313031303030303030"
          "5a0a010502087fffffffffffffffa503860100"),  # the DEFAULT sent at its value
    ("D", "30418001007e800401010401020000a200df81480003010006038837039f1f00180f32303234303130313030"
          "303030305a0a010502087fffffffffffffffa503860100"),  # [APPLICATION 30] in segments
    ("D", "308185800200c8a1030101005e020102a20d020103020101020201000201ff44026869030205a006062a86"
          "4886f70d9f1f0668c3a96c6c6f181132303234303232393132333435362e355a0a01fd0202ff7fa50b8609"
          "00ffffffffffffffff30171e0600e9007400e9170d3939313233313233353935395aa70530030201018901"
          "058a01ff8b0107"),  # [2] IMPLICIT SET OF unsorted
    ("D", "3043800101a2030201078301ff030301fffe06012b9f1f0178180f31393939313233313233353935395a0a"
          "010002088000000000000000a50486020080a703010101890101"),  # 01 01 01 in the open type
)  # fmt: skip


def _ber(hexs: str) -> str:
    return hexs.replace(" ", "")


def test_cgens_ber_decoder_reads_what_the_oracle_reads():
    """BER in: each value's DER respelled every way clause 8 permits and 10 and 11 forbid
    (`_ber_respell`), plus the spellings under IMPLICIT tags a schema-free respeller cannot
    reach: the `der` decoder reads each as the oracle's BER decode does -- to the DER of the
    value the oracle reads, or to a refusal where the oracle refuses -- and the DER-in decoder
    (`der!`) refuses every one the oracle's strict decode refuses."""
    from bcir.asn1.cgen_der import DER
    from bcir.tests.test_asn1_cgen import _ARENA, _schema_codec
    from bcir.tests.test_asn1_random_values import _ber_respell

    module = _der_module()
    checked = 0
    for root, values in _DER_VALUES.items():
        run = _schema_codec(_DER_SRC, root, [DER], values)
        if run is None:
            return
        inputs = [bytes.fromhex(_ber(h)) for r, h in _BER_VECTORS if r == root]
        for value in values:
            der = module.encode(root, value)
            inputs += [_ber_respell(der, seed) for seed in range(40)]
        lines, wants = [], []
        for data in inputs:
            for rule, strictness in (("der", Strictness.BER), ("der!", Strictness.DER)):
                try:
                    value = module.decode(root, data, strictness=strictness)
                except Asn1Error:
                    want = "refuse"
                else:
                    try:  # a value DER out has no spelling for: the open type's 01 01 01
                        want = module.encode(root, value).hex()
                    except Asn1Error:
                        want = "unwritable"
                lines.append(f"dec {rule} {_ARENA} {data.hex()}")
                wants.append((rule, data.hex(), want))
        for (rule, data, want), got in zip(wants, run(lines)):
            where = (root, rule, data, got)
            if want == "refuse":
                assert got.startswith("ERR"), where
            elif want == "unwritable":
                assert got.startswith("REENCODE 4"), where
            else:
                assert got.split()[0] == "OK" and got.split()[2] == want, where
                checked += rule == "der" and data != want
    assert checked >= 100, checked


def _mutations(data: bytes, seed: int, count: int) -> list[bytes]:
    """Deterministic near misses of `data`: a bit flipped, a length octet nudged, octets cut,
    inserted or dropped -- what a decoder has to refuse, or read exactly as the oracle does."""
    import random

    rng = random.Random(seed)
    out = []
    for _ in range(count):
        b = bytearray(data)
        for _edit in range(rng.randrange(1, 3)):
            op = rng.randrange(5)
            if not b:
                break
            at = rng.randrange(len(b))
            if op == 0:
                b[at] ^= 1 << rng.randrange(8)
            elif op == 1:
                b[at] = (b[at] + rng.choice((-1, 1, 0x80))) & 0xFF
            elif op == 2:
                del b[at:]
            elif op == 3:
                b.insert(at, rng.randrange(256))
            else:
                del b[at]
        out.append(bytes(b))
    return out


#: (root, octets) each decoder must refuse as the oracle refuses them: an EXPLICIT tag around two
#: encodings (X.690 8.14.3), a UTCTime naming month 13, a constructed string's segment tagged
#: PrintableString where 8.23.6 says OCTET STRING.
_DER_DAMAGE = (
    ("N", "63303016170f393931323331323335392b3130303013034142433016170f393931323331323335392b3130"
          "30301303414243"),
    ("N", "63183016170f393931333331323335392b313030301303414243"),
    ("N", "631a30183711130639393132333104073233353935395a1303414243"),
)  # fmt: skip


def test_cgens_der_decoders_give_the_oracles_verdict_on_damaged_input():
    """A mutation differential against the oracle: on every near miss of every value's DER, the
    `der` (BER in) decoder accepts exactly what the oracle's BER decode accepts -- writing the
    DER of the value the oracle reads, or refusing to write a value DER has no spelling for (a
    local time) -- unless the value lies outside the constraints the C carries (`admit`) or
    past what this codec holds (P_E_LIMIT); the `der!` (DER in) decoder accepts exactly what the
    oracle's strict decode accepts, under the same two exceptions."""
    from bcir.asn1.admit import violations
    from bcir.asn1.cgen_der import DER
    from bcir.tests.test_asn1_cgen import _ARENA, _schema_codec

    module = _der_module()
    accepted = refused = 0
    for root, values in _DER_VALUES.items():
        run = _schema_codec(_DER_SRC, root, [DER], values)
        if run is None:
            return
        kind = module.types[root]
        inputs = [bytes.fromhex(h) for r, h in _DER_DAMAGE if r == root]
        for index, value in enumerate(values):
            inputs += _mutations(module.encode(root, value), index * 1009 + len(root), 300)
        lines, wants = [], []
        for data in inputs:
            for rule, strictness in (("der", Strictness.BER), ("der!", Strictness.DER)):
                try:
                    got = module.decode(root, data, strictness=strictness)
                except (Asn1Error, RecursionError):
                    want = "refuse"
                else:
                    if violations(kind, got):
                        want = "outside"
                    else:
                        try:
                            want = module.encode(root, got).hex()
                        except Asn1Error:
                            want = "unwritable"
                lines.append(f"dec {rule} {_ARENA} {data.hex() or '-'}")
                wants.append((rule, data.hex(), want))
        for (rule, data, want), got in zip(wants, run(lines)):
            where = (root, rule, data, want, got)
            if want == "refuse":
                assert got.startswith("ERR"), where
                refused += 1
            elif want == "outside":
                assert got.startswith("ERR"), where
            elif want == "unwritable":
                assert got.startswith("REENCODE") or got.startswith("ERR"), where
            else:
                assert got == "ERR 5" or (got.startswith("OK") and got.split()[2] == want), where
                accepted += got.startswith("OK")
    assert accepted >= 50 and refused >= 500, (accepted, refused)


_DER_TARGET = r"""#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "t_codec.h"
static _Alignas(64) uint8_t arena_mem[1 << 16], arena2_mem[1 << 16];
static uint8_t out[1 << 16], out2[1 << 16];
/* BER in: whatever the decoder reads, DER out writes -- unless it is a value DER has no spelling
 * for -- and DER in reads that back to the same octets; DER in accepts the input exactly when
 * the input is that DER. Anything else aborts like a crash. */
static void check(const uint8_t *data, size_t size) {
  t_@ROOT@ v, w;
  t_arena a, b;
  size_t len = 0, len2 = 0;
  int st, strict;
  memset(&v, 0, sizeof v);
  memset(&w, 0, sizeof w);
  a.base = arena_mem; a.cap = sizeof arena_mem; a.used = 0;
  b.base = arena2_mem; b.cap = sizeof arena2_mem; b.used = 0;
  strict = t_der_decode_der_@ROOT@(data, size, &w, &b);
  if (t_der_decode_@ROOT@(data, size, &v, &a) != 0) {
    if (strict == 0) abort();
    return;
  }
  st = t_der_encode_@ROOT@(&v, out, sizeof out, &len);
  if (st != 0) {
    if (st != 4 || strict == 0) abort(); /* only a value DER cannot write */
    return;
  }
  if ((strict == 0) != (len == size && memcmp(out, data, size) == 0)) abort();
  memset(&w, 0, sizeof w);
  b.used = 0;
  if (t_der_decode_der_@ROOT@(out, len, &w, &b) != 0) abort();
  if (t_der_encode_@ROOT@(&w, out2, sizeof out2, &len2) != 0) abort();
  if (len2 != len || memcmp(out2, out, len) != 0) abort();
}
"""


def test_cgens_der_codecs_survive_a_sanitized_campaign():
    """The DER target above, for every root of the module, under ASan and UBSan: libFuzzer on
    the thorough tier where clang carries its runtime, deterministic mutations of the oracle's
    octets otherwise."""
    from bcir.asn1.cgen_der import DER
    from bcir.tests.test_asn1_if4 import _campaign

    module = _der_module()
    for root, values in _DER_VALUES.items():
        seeds = [module.encode(root, v) for v in values]
        _campaign(
            _DER_SRC, root, list(values), runs=60000, rules=[DER], seeds=seeds,
            target=_DER_TARGET,
        )  # fmt: skip


def test_cgens_der_codec_compiles_warning_clean_under_every_compiler():
    """The DER codec of every root above, with warnings as errors and -pedantic, under each C
    compiler the host has -- GCC's -Wextra has seen what Clang's did not (IF-4e)."""
    import os
    import shutil
    import subprocess
    import tempfile

    from bcir.asn1.cgen import generate
    from bcir.asn1.cgen_der import DER

    compilers = sorted({c for c in (shutil.which("gcc"), shutil.which("clang")) if c})
    if not compilers:
        return  # no C compiler on this host
    types = compile_module(_DER_SRC, "t.asn1").module.types
    out = generate(types, list(_DER_VALUES), prefix="t_", rules=[DER])
    runtime = os.path.join(os.path.dirname(__file__), "..", "..", "runtime", "c")
    with tempfile.TemporaryDirectory() as tmp:
        with open(os.path.join(tmp, out.header_name), "w") as f:
            f.write(out.header)
        path = os.path.join(tmp, "t.c")
        with open(path, "w") as f:
            f.write(out.source)
        for cc in compilers:
            proc = subprocess.run(
                [cc, "-std=c11", "-Wall", "-Wextra", "-Werror", "-pedantic", "-fsyntax-only",
                 "-I", tmp, "-I", runtime, path],
                capture_output=True, text=True, timeout=120,
            )  # fmt: skip
            assert proc.returncode == 0, (cc, proc.stderr[-1500:])


# --- the oracle defects IF-5b found ---------------------------------------------------------------

_SET_SRC = """S DEFINITIONS IMPLICIT TAGS ::= BEGIN
S ::= SET { a [0] SEQUENCE { x INTEGER }, b [1] INTEGER }
T ::= [0] IMPLICIT SET OF INTEGER
N ::= SEQUENCE { n [0] NULL, b BOOLEAN }
END
"""


def test_a_der_set_is_ordered_by_tag_not_by_its_octets():
    """X.690 10.3: a SET's components in X.680 8.6's tag order -- `[0] SEQUENCE` (a0) before
    `[1] INTEGER` (81) -- where the oracle sorted them as a SET OF's octets (11.6) and wrote 81
    first; asn1tools 0.167.0 writes a0 first. The strict decoder refuses the octet order, the
    schema-free walk accepts either order under a schema (`der_violations(schema=True)`) and
    only 11.6's without one, and BER reads both."""
    from bcir.asn1.der import is_der
    from bcir.asn1.schema import Module
    from bcir.asn1.tlv import decode_one

    module = Module("S", (), compile_module(_SET_SRC, "s.asn1").module.types)
    value = {"a": {"x": 1}, "b": 2}
    by_tag, by_octets = "3108a003020101810102", "3108810102a003020101"
    assert module.encode("S", value).hex() == by_tag
    assert module.decode("S", bytes.fromhex(by_tag)) == value
    try:
        module.decode("S", bytes.fromhex(by_octets))
    except Asn1Error as exc:
        assert "10.3" in str(exc), exc
    else:
        raise AssertionError("strict DER read a SET out of tag order")
    assert module.decode("S", bytes.fromhex(by_octets), strictness=Strictness.BER) == value
    tlv = decode_one(bytes.fromhex(by_tag))
    assert is_der(tlv, schema=True) and not is_der(tlv)
    assert not is_der(decode_one(bytes.fromhex("3106810102800101")), schema=True)


def test_a_set_of_under_an_implicit_tag_is_held_to_its_order():
    """X.690 11.6 under strict DER for a SET OF the schema-free walk cannot see -- one under an
    IMPLICIT tag (`a0 ...`): read as DER while unsorted until the schema-directed decode held it."""
    from bcir.asn1.schema import Module

    module = Module("S", (), compile_module(_SET_SRC, "s.asn1").module.types)
    unsorted, sorted_ = bytes.fromhex("a006020102020101"), bytes.fromhex("a006020101020102")
    assert module.encode("T", [2, 1]) == sorted_
    assert module.decode("T", sorted_) == [1, 2]
    try:
        module.decode("T", unsorted)
    except Asn1Error as exc:
        assert "11.6" in str(exc), exc
    else:
        raise AssertionError("strict DER read an unsorted SET OF under an IMPLICIT tag")
    assert module.decode("T", unsorted, strictness=Strictness.BER) == [2, 1]


def test_a_constructed_null_is_no_null():
    """X.690 8.8.1: a NULL has the primitive form and no other. The oracle read `25 00`
    and `a0 00` (`[0] IMPLICIT NULL`) as NULL under DER and BER -- DER's second spelling of the
    one value; it refuses them now, as the C twin's value decoders always did, and as cgen's
    BER decoder does."""
    from bcir.asn1.cgen_der import DER
    from bcir.asn1.codec import decode_der
    from bcir.asn1.schema import Module
    from bcir.tests.test_asn1_cgen import _ARENA, _schema_codec

    module = Module("S", (), compile_module(_SET_SRC, "s.asn1").module.types)
    for strictness in (Strictness.DER, Strictness.BER):
        for data, decode in (
            ("2500", lambda d, s: decode_der(d, strictness=s)),
            ("3005a0000101ff", lambda d, s: module.decode("N", d, strictness=s)),
        ):
            try:
                decode(bytes.fromhex(data), strictness)
            except Asn1Error as exc:
                assert "8.8.1" in str(exc), exc
            else:
                raise AssertionError(f"{data} read as NULL under {strictness}")
    primitive = "300580000101ff"
    assert module.decode("N", bytes.fromhex(primitive)) == {"n": NULL, "b": True}
    run = _schema_codec(_SET_SRC, "N", [DER], [{"n": NULL, "b": True}])
    if run is None:
        return
    assert run([f"dec der {_ARENA} 3005800001017f"])[0].split()[2] == primitive
    assert run([f"dec der {_ARENA} 3005a0000101ff"])[0].startswith("ERR")


# --- IF-5c: grouped fixed-width decode, hoisted bounds, typed sinks ------------------------------

_GROUP_SRC = """G DEFINITIONS AUTOMATIC TAGS ::= BEGIN
A ::= SEQUENCE (SIZE (0..1000)) OF INTEGER (0..259)
B ::= SEQUENCE OF INTEGER (-5..1000)
C ::= SEQUENCE (SIZE (3)) OF INTEGER (0..7)
D ::= SEQUENCE OF INTEGER (0..1099511627775)
E ::= SEQUENCE OF INTEGER (-100..100)
F ::= SEQUENCE OF INTEGER (0..255)
X ::= SEQUENCE OF INTEGER (0..7, ...)
S ::= SET OF INTEGER (0..7)
K ::= SEQUENCE { b BOOLEAN, l SEQUENCE (SIZE (3)) OF INTEGER (0..255),
  m SEQUENCE (SIZE (2)) OF INTEGER (0..7), n SEQUENCE (SIZE (2)) OF INTEGER (-100..100) }
H ::= SEQUENCE { a INTEGER (0..255), b BOOLEAN, c OCTET STRING (SIZE (4)),
  d INTEGER (-1000..1000), e INTEGER (0..4294967295), o INTEGER (0..7) OPTIONAL,
  f INTEGER (0..65535), g BOOLEAN }
END
"""
#: Each grouped root: its element bounds and how many elements a value carries at most.
_GROUP_BOUNDS = {
    "A": (0, 259, 300),
    "B": (-5, 1000, 60),
    "C": (0, 7, 3),
    "D": (0, 2**40 - 1, 40),
    "E": (-100, 100, 50),
    "F": (0, 255, 70),
}


def _group_values(root: str) -> list:
    import random

    low, high, most = _GROUP_BOUNDS[root]
    rng = random.Random(len(root) * 31 + most)
    counts = [3] * 4 if root == "C" else [0, 1, most, rng.randrange(2, most)]
    values = [[rng.randint(low, high) for _ in range(n)] for n in counts]
    if values[2]:
        values[2][0], values[2][-1] = low, high  # both bounds in the run
    return values


def _group_codecs():
    from bcir.asn1.cgen import APER, UPER
    from bcir.asn1.cgen import COER as CGEN_COER

    return [CGEN_COER, UPER, APER]


def test_cgens_grouped_runs_read_what_the_oracle_writes():
    """IF-5c's grouped decode: a SEQUENCE OF whose elements the schema proves to be one fixed
    -width field each -- a PER bit-field of 3, 8, 9, 11 or 41 bits, a COER word of 1, 2 or 8
    octets, signed or not -- is read as a run, its length checked once and each element held to
    its range. cgen's codecs write the oracle's octets and read them back to themselves, and
    every proper prefix is a truncation (ERR 2), as on the per-element path."""
    from bcir.tests.test_asn1_cgen import _ARENA, _schema_codec

    types = compile_module(_GROUP_SRC, "g.asn1").module.types
    oracle = {
        "coer": lambda k, v: oer.encode_oer(k, v, rules=COER),
        "uper": lambda k, v: per.encode_per(k, v),
        "aper": lambda k, v: per.encode_per(k, v, variant=A),
    }
    for root in _GROUP_BOUNDS:
        values = _group_values(root)
        run = _schema_codec(_GROUP_SRC, root, _group_codecs(), values)
        if run is None:
            return  # no C compiler on this host
        for index, value in enumerate(values):
            for rule, write in oracle.items():
                want = write(types[root], value).hex()
                assert run([f"enc {rule} {index}"]) == [f"OK {want}"], (root, rule, index)
                (got,) = run([f"dec {rule} {_ARENA} {want}"])
                assert got.split()[2] == want, (root, rule, got)
                cuts = run(
                    [f"dec {rule} {_ARENA} {want[: 2 * n] or '-'}" for n in range(len(want) // 2)]
                )
                assert all(c == "ERR 2" for c in cuts), (root, rule, index, cuts)
    # Runs that start mid-octet, after a BOOLEAN: a window's bit offset, and APER's 256-value
    # field, which aligns where a 255-value one does not.
    values = [
        {"b": True, "l": [0, 255, 7], "m": [7, 1], "n": [-100, 100]},
        {"b": False, "l": [1, 2, 3], "m": [0, 0], "n": [0, -1]},
    ]
    run = _schema_codec(_GROUP_SRC, "K", _group_codecs(), values)
    for index, value in enumerate(values):
        for rule, write in oracle.items():
            want = write(types["K"], value).hex()
            assert run([f"enc {rule} {index}"]) == [f"OK {want}"], ("K", rule, index)
            assert run([f"dec {rule} {_ARENA} {want}"])[0].split()[2] == want, ("K", rule)


def test_cgens_grouped_runs_refuse_an_element_out_of_range():
    """An element past its range is refused inside the run exactly as one at a time: A's 9-bit
    field holding 300 (UPER), its 2-octet word holding 300 (COER), E's word holding -101."""
    from bcir.tests.test_asn1_cgen import _ARENA, _schema_codec

    bits = (1 << 9) | 300  # UPER: a 10-bit count of 1, then the 9-bit field 300
    uper_a = (bits << 5).to_bytes(3, "big").hex()
    for root, rule, octets in (
        ("A", "uper", uper_a),
        ("A", "coer", "0101012c"),
        ("E", "coer", "01019b"),
    ):
        run = _schema_codec(_GROUP_SRC, root, _group_codecs(), [[]])
        if run is None:
            return
        assert run([f"dec {rule} {_ARENA} {octets}"]) == ["ERR 3"], (root, rule, octets)


def test_cgen_groups_only_what_the_schema_proves():
    """The proof is the schema's: an extensible constraint (X), a SET OF (S, whose order a run
    would not check), an APER field of 256 values or more (A, B, D, F), and a byte rule get the
    per-element path."""
    from bcir.asn1.cgen import APER, UPER, generate
    from bcir.asn1.cgen import COER as CGEN_COER

    types = compile_module(_GROUP_SRC, "g.asn1").module.types

    def grouped(root, rule) -> bool:
        return "IF-5c: " in generate(types, [root], prefix="t_", rules=[rule]).source

    for root in ("A", "B", "C", "D", "E", "F"):
        assert grouped(root, CGEN_COER) and grouped(root, UPER), root
    assert [r for r in ("A", "B", "C", "D", "E", "F") if grouped(r, APER)] == ["C", "E"]
    for root in ("X", "S"):
        assert not any(grouped(root, r) for r in (CGEN_COER, UPER, APER)), root
    # and each run is held to the input once, before any of it is read: one that the input does not hold costs
    # nothing of its length, and is a truncation
    for root, rule in (("A", CGEN_COER), ("A", UPER), ("C", APER), ("E", CGEN_COER)):
        lines = generate(types, [root], prefix="t_", rules=[rule]).source.splitlines()
        runs = [at for at, line in enumerate(lines) if "the run's length checked once" in line]
        assert runs, (root, rule)
        for at in runs:
            held = lines[at + 1].strip()
            assert held.startswith("if (") and held.endswith(") return T_E_TRUNC;"), (
                root,
                rule,
                held,
            )


def test_cgen_hoists_a_fixed_runs_test_and_no_further():
    """Five fixed COER fields (1 + 1 + 4 + 2 + 4 octets) take one test of 12 octets, the two after
    the OPTIONAL member one of 3; the OPTIONAL member is no part of a run. The value with and
    without it round-trips, and every proper prefix is a truncation."""
    from bcir.asn1.cgen import generate
    from bcir.tests.test_asn1_cgen import _ARENA, _schema_codec

    types = compile_module(_GROUP_SRC, "g.asn1").module.types
    source = generate(types, ["H"], prefix="t_", rules=_group_codecs()[:1]).source
    tests = sorted(line.strip() for line in source.splitlines() if "fixed fields, one test" in line)
    assert tests == [
        "T_HAVE(r, 12u); /* IF-5c: 5 fixed fields, one test */",
        "T_HAVE(r, 3u); /* IF-5c: 2 fixed fields, one test */",
        "T_NEED(w, 12u); /* IF-5c: 5 fixed fields, one test */",
        "T_NEED(w, 3u); /* IF-5c: 2 fixed fields, one test */",
    ], tests
    base = {"a": 7, "b": True, "c": b"abcd", "d": -1000, "e": 4294967295, "f": 65535, "g": False}
    values = [base, {**base, "o": 7}]
    run = _schema_codec(_GROUP_SRC, "H", _group_codecs(), values)
    if run is None:
        return
    for index, value in enumerate(values):
        want = oer.encode_oer(types["H"], value, rules=COER).hex()
        assert run([f"enc coer {index}"]) == [f"OK {want}"], index
        assert run([f"dec coer {_ARENA} {want}"])[0].split()[2] == want
        cuts = run([f"dec coer {_ARENA} {want[: 2 * n] or '-'}" for n in range(len(want) // 2)])
        assert all(c == "ERR 2" for c in cuts), cuts


_SINK_DRIVER = r"""#include <stdio.h>
#include <string.h>
#include "t_codec.h"
static int nibble(char c) { return c <= '9' ? c - '0' : c - 'a' + 10; }
int main(void) {
  static char line[1 << 16];
  static uint8_t in[1 << 15];
  static uint32_t dst[1 << 12];
  while (fgets(line, sizeof line, stdin)) {
    char rule[8], hex[1 << 15];
    long cap;
    size_t n = 0, k, count = 0;
    int st;
    if (sscanf(line, "%7s %ld %32767s", rule, &cap, hex) != 3) { puts("ERR usage"); continue; }
    if (!strcmp(hex, "-")) hex[0] = 0;
    for (k = 0; hex[k] && hex[k + 1]; k += 2) in[n++] = (uint8_t)(nibble(hex[k]) << 4 | nibble(hex[k + 1]));
    memset(dst, 0xA5, sizeof dst);
    if (!strcmp(rule, "coer")) st = t_coer_decode_A_into(in, n, cap < 0 ? NULL : dst, cap < 0 ? 5 : (size_t)cap, &count);
    else if (!strcmp(rule, "uper")) st = t_uper_decode_A_into(in, n, dst, (size_t)cap, &count);
    else st = t_aper_decode_A_into(in, n, dst, (size_t)cap, &count);
    if (st) { printf("ERR %d %s\n", st, dst[cap > 0 ? cap : 0] == 0xA5A5A5A5u ? "untouched" : "written"); continue; }
    printf("OK %zu", count);
    for (k = 0; k < count; k++) printf(" %u", dst[k]);
    puts("");
  }
  return 0;
}
"""


def test_a_typed_sink_takes_the_elements_into_the_callers_array():
    """`<rule>_decode_A_into` writes A's elements into a uint32_t array, with no arena and no
    uint16_t intermediate: the oracle's values, for every rule; a capacity short of the count
    answers P_E_LIMIT and writes nothing past it; a NULL array for a non-empty value answers
    P_E_LIMIT; a trailing octet is refused as the arena decoder refuses it. Generation refuses
    a sink type too narrow for the element's range, a root that is no SEQUENCE OF INTEGER, and a
    type that is not a C integer."""
    import os
    import subprocess
    import tempfile

    from bcir.asn1.cgen import generate
    from bcir.toolchain import host_c_compiler

    types = compile_module(_GROUP_SRC, "g.asn1").module.types
    for bad in ({"H": "uint32_t"}, {"A": "uint8_t"}, {"A": "float"}, {"Q": "uint32_t"}):
        try:
            generate(types, ["A", "H"], prefix="t_", rules=_group_codecs(), sinks=bad)
        except Asn1Error:
            continue
        raise AssertionError(f"a typed sink {bad} was generated")
    cc = host_c_compiler()
    if cc is None:
        return
    out = generate(types, ["A"], prefix="t_", rules=_group_codecs(), sinks={"A": "uint32_t"})
    assert {"t_coer_decode_A_into", "t_uper_decode_A_into", "t_aper_decode_A_into"} <= set(
        out.entry_points
    )
    with tempfile.TemporaryDirectory() as tmp:
        for name, body in (
            (out.header_name, out.header),
            ("t.c", out.source),
            ("m.c", _SINK_DRIVER),
        ):
            with open(os.path.join(tmp, name), "w") as f:
                f.write(body)
        binary = os.path.join(tmp, "sink")
        built = subprocess.run(
            [cc, "-std=c11", "-O1", "-Wall", "-Wextra", "-Werror", "-I", tmp,
             os.path.join(tmp, "m.c"), os.path.join(tmp, "t.c"), "-o", binary],
            capture_output=True, text=True, timeout=300,
        )  # fmt: skip
        assert built.returncode == 0, built.stderr[-2000:]
        values = _group_values("A")
        writers = {
            "coer": lambda v: oer.encode_oer(types["A"], v, rules=COER),
            "uper": lambda v: per.encode_per(types["A"], v),
            "aper": lambda v: per.encode_per(types["A"], v, variant=A),
        }
        lines, wants = [], []
        for value in values:
            for rule, write in writers.items():
                data = write(value).hex() or "-"
                lines.append(f"{rule} 4096 {data}")
                wants.append("OK " + " ".join([str(len(value))] + [str(x) for x in value]))
                if value:
                    lines.append(f"{rule} {len(value) - 1} {data}")
                    wants.append("ERR 5 untouched")
                    lines.append(f"{rule} 4096 {data}00")
                    wants.append("ERR 3")
        lines.append(f"coer -1 {writers['coer'](values[1]).hex()}")
        wants.append("ERR 5")
        done = subprocess.run(
            [binary], input="\n".join(lines) + "\n", capture_output=True, text=True
        )
        for line, want, got in zip(lines, wants, done.stdout.splitlines()):
            assert got.startswith(want), (line, want, got)


def test_cgens_grouped_and_hoisted_codecs_survive_a_sanitized_campaign():
    from bcir.tests.test_asn1_if4 import _campaign

    _campaign(_GROUP_SRC, "A", _group_values("A")[:3], runs=60000, aper=True)
    base = {"a": 7, "b": True, "c": b"abcd", "d": -1000, "e": 4294967295, "f": 65535, "g": False}
    _campaign(_GROUP_SRC, "H", [base, {**base, "o": 3}], runs=60000)

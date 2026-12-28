"""IF-4h: X.691 11.9.3.8's fragmentation in cgen's C, for everything a length can count.

A PER length of 16K units or more goes in fragments: 64K, 48K, 32K or 16K units after the octet
`C4`..`C1`, as many blocks as the units left allow (11.9.3.8.1), then the rest after a length of its
own, zero when none is left (11.9.3.8.3 NOTE). IF-4f built it for OCTET STRING, BIT STRING and open
types; a list, a character string, a time, an OBJECT IDENTIFIER and a wide INTEGER stayed
`P_E_LIMIT` at 16K units, and a fixed SIZE of 64K octets was refused at generation. Every one of them
is written and read now, under both variants.

Each value is encoded by the oracle and decoded by the generated C, which writes it back twice: under
the same PER variant, octet for octet the oracle's, and under COER, which counts a list by a quantity
and never fragments, octet for octet the oracle's COER -- so a decoder and an encoder that agreed on a
misreading could not agree with it. What the oracle refuses, the C refuses.

The header octets themselves are held to 11.9.3.8.1's own example (NOTE 2): 144K + 1 items are
`C4`, 64K items, `C4`, 64K items, `C1`, 16K items, `01`, one item.
"""

from __future__ import annotations

import os
import subprocess
import tempfile

from bcir.asn1 import oer, per, tool
from bcir.asn1.codec import NULL, Oid, RelativeOid
from bcir.asn1.tags import Asn1Error
from bcir.asn1.values import BitString
from bcir.frontends.asn1 import compile_module
from bcir.tests.asn1_c_codecs import BOTH as _BOTH
from bcir.tests.asn1_c_codecs import Codecs, compilers, no_warning, refuses, sanitized
from bcir.tests.test_asn1_cgen import _CC
from bcir.tests.test_gen_c import _sanitizing_compiler
from bcir.toolchain import build_units

_THOROUGH = os.environ.get("BCIR_THOROUGH") == "1"
U, A = per.PerVariant.UNALIGNED, per.PerVariant.ALIGNED
_16K = 16384
#: Every count at which 11.9.3.6-11.9.3.8 change form, and one past each; 147457 is NOTE 2's.
COUNTS = (0, 1, 127, 128, _16K - 1, _16K, _16K + 1, 2 * _16K, 3 * _16K + 5, 4 * _16K - 1,
          4 * _16K, 4 * _16K + 1, 5 * _16K, 8 * _16K, 9 * _16K + 1)  # fmt: skip
#: One count of each form, for the types whose elements take the same path as another's.
FORMS = (0, 1, 127, 128, _16K - 1, _16K, _16K + 1, 3 * _16K + 5, 4 * _16K + 1)


def _types(source: str) -> dict:
    return compile_module(source, "t.asn1").module.types


def _module(body: str) -> str:
    return f"T DEFINITIONS AUTOMATIC TAGS ::= BEGIN\n{body}\nEND\n"


def _refused(call) -> str:
    try:
        call()
    except Asn1Error as error:
        return str(error)
    raise AssertionError("the oracle accepted it")


# --- the driver -----------------------------------------------------------------------------------

_DRIVER = r"""#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "t_codec.h"
static uint8_t *arena_mem;
#define ARENA ((size_t)1 << 28)
static uint8_t *slurp(const char *path, size_t *n) {
  FILE *f = fopen(path, "rb");
  uint8_t *p;
  if (!f) exit(3);
  fseek(f, 0, SEEK_END);
  *n = (size_t)ftell(f);
  rewind(f);
  p = (uint8_t *)malloc(*n + 1u); /* its own allocation, so a sanitizer sees a read past it */
  if (!p || fread(p, 1, *n, f) != *n) exit(3);
  fclose(f);
  return p;
}
@CASES@
int main(int argc, char **argv) { /* per case: root, variant, its PER file, its COER file or "-" */
  int i;
  arena_mem = (uint8_t *)malloc(ARENA);
  if (!arena_mem) return 3;
  for (i = 1; i + 3 < argc; i += 4) {
    size_t n = 0, m = 0;
    uint8_t *in = slurp(argv[i + 2], &n), *want = strcmp(argv[i + 3], "-") ? slurp(argv[i + 3], &m) : NULL;
    const int aligned = argv[i + 1][0] == 'A';
    int known = 0;
@CALLS@
    if (!known) return 4;
    free(in);
    free(want);
    fflush(stdout);
  }
  free(arena_mem);
  return 0;
}
"""
_CASE = r"""static void run_@T@(const uint8_t *in, size_t n, const uint8_t *want, size_t m, int aligned) {
  t_@T@ v;
  t_arena a;
  uint8_t *out = (uint8_t *)malloc(n + m + 4096u + (n >> 1));
  const size_t cap = n + m + 4096u + (n >> 1);
  size_t len = 0;
  int st;
  if (!out) exit(3);
  a.base = arena_mem; a.cap = ARENA; a.used = 0;
  st = aligned ? t_aper_decode_@T@(in, n, &v, &a) : t_uper_decode_@T@(in, n, &v, &a);
  if (st) { printf("ERR %d\n", st); free(out); return; }
  st = aligned ? t_aper_encode_@T@(&v, out, cap, &len) : t_uper_encode_@T@(&v, out, cap, &len);
  printf("%s ", st == 0 && len == n && memcmp(out, in, n) == 0 ? "SAME" : "DIFF");
  if (!want) { printf("-\n"); free(out); return; }
  st = t_coer_encode_@T@(&v, out, cap, &len);
  printf("%s\n", st == 0 && len == m && memcmp(out, want, m) == 0 ? "SAME" : "DIFF");
  free(out);
}
"""


def _build(
    source: str, roots: list, *, tmp: str, sanitize: bool = False, cc=None, level="-O1", **how
):
    """The codecs of `roots` under UPER, APER and COER, `how` for `generate`, and a runner of `(root, variant, PER
    octets, COER octets or None)` cases that answers one line each."""
    from bcir.asn1.cgen import APER, COER, UPER, generate

    out = generate(_types(source), roots, prefix="t_", rules=[UPER, APER, COER], **how)
    cases = "".join(_CASE.replace("@T@", r) for r in roots)
    calls = "".join(
        f'    if (!strcmp(argv[i], "{r}")) {{ known = 1; run_{r}(in, n, want, m, aligned); }}\n'
        for r in roots
    )
    files = {"t_codec.h": out.header, "t_codec.c": out.source,
             "main.c": _DRIVER.replace("@CASES@", cases).replace("@CALLS@", calls)}  # fmt: skip
    for name, text in files.items():
        with open(os.path.join(tmp, name), "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    runtime = os.path.join(root, "runtime", "c")
    binary = os.path.join(tmp, "frag")
    cc, extra = cc or _CC, []
    if sanitize:
        extra = ["-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all"]
        cc = _sanitizing_compiler(tuple(extra))
        assert cc, (
            "no compiler here runs a program under ASan and UBSan; the thorough tier needs one"
        )
    build_units(
        [cc, "-std=c11", level, "-Wall", "-Wextra", "-Werror", *extra, "-I", tmp, "-I", runtime,
         os.path.join(tmp, "main.c"), os.path.join(tmp, "t_codec.c"),
         *(os.path.join(runtime, link) for link in out.links), "-o", binary],
        "the generated C", timeout=600,
    )  # fmt: skip

    def run(cases: list) -> list:
        argv = [binary]
        for i, (name, variant, octets, coer) in enumerate(cases):
            paths = []
            for tag, data in (("per", octets), ("coer", coer)):
                if data is None:
                    paths.append("-")
                    continue
                paths.append(os.path.join(tmp, f"case{i}.{tag}"))
                with open(paths[-1], "wb") as fh:
                    fh.write(data)
            argv += [name, "A" if variant is A else "U", *paths]
        done = subprocess.run(argv, capture_output=True, text=True, timeout=900)
        assert done.returncode == 0, (done.returncode, done.stderr[-2000:])
        lines = done.stdout.splitlines()
        assert len(lines) == len(cases), (len(lines), len(cases))
        return lines

    return run


def _cases(source: str, values: dict) -> list:
    """Every `{root: [value, ...]}` as the oracle has it, under both variants and COER."""
    types, cases = _types(source), []
    for root, held in values.items():
        for value in held:
            coer = oer.encode_oer(types[root], value, rules=oer.OerRules.CANONICAL)
            for variant in (U, A):
                cases.append((root, variant, per.encode_per(types[root], value, variant=variant), coer))  # fmt: skip
    return cases


def _held(source: str, cases: list, **how) -> int:
    """`cases` decoded and written back by the generated C, built as `how` says, octet for octet the oracle's. Returns
    how many there are (0 without a compiler)."""
    if _CC is None:
        return 0
    with tempfile.TemporaryDirectory() as tmp:
        lines = _build(source, list(dict.fromkeys(case[0] for case in cases)), tmp=tmp, **how)(
            cases
        )
    bad = [
        (root, variant.name, len(octets), line)
        for (root, variant, octets, _), line in zip(cases, lines)
        if line != "SAME SAME"
    ]
    assert not bad, bad[:6]
    return len(cases)


def _agree(source: str, values: dict, **how) -> int:
    """`_held` of `values`, {root: [value, ...]}."""
    return 0 if _CC is None else _held(source, _cases(source, values), **how)


# --- the headers -----------------------------------------------------------------------------------


def test_the_oracle_and_the_codec_write_x691s_own_fragment_example():
    """11.9.3.8.1 NOTE 2: `B ::= SEQUENCE ... OF INTEGER` of 144K + 1 items is three fragments
    of 64K, 64K and 16K items after `C4`, `C4` and `C1`, then `01` and the last item. Every item here
    is two octets (`01`, the value), so each header's place in the aligned encoding is known."""
    source = _module("B ::= SEQUENCE OF INTEGER")
    kind = _types(source)["B"]
    items = [i % 100 for i in range(9 * _16K + 1)]
    pairs = b"".join(bytes((1, v)) for v in items)
    want = b""
    at = 0
    for head, units in ((0xC4, 4 * _16K), (0xC4, 4 * _16K), (0xC1, _16K), (0x01, 1)):
        want += bytes((head,)) + pairs[2 * at : 2 * (at + units)]
        at += units
    assert at == len(items)
    assert per.encode_per(kind, items, variant=A) == want
    assert per.encode_per(kind, items, variant=U) == want  # octet-sized fields: nothing to pad
    # an exact multiple of 16K ends in a length of zero (11.9.3.8.3 NOTE)
    assert per.encode_per(kind, items[:_16K], variant=A) == b"\xc1" + pairs[: 2 * _16K] + b"\x00"
    assert _agree(source, {"B": [items, items[:_16K]]}) in (0, 4)


# --- every kind a length counts -------------------------------------------------------------------

_LISTS = _module(
    """
Ints ::= SEQUENCE OF INTEGER (0..1000)
Free ::= SEQUENCE OF INTEGER
Bits ::= SEQUENCE OF BOOLEAN
Octets ::= OCTET STRING
Item ::= SEQUENCE { id INTEGER (0..7), name UTF8String OPTIONAL, deep SEQUENCE OF BOOLEAN }
Items ::= SEQUENCE OF Item
Sized ::= SEQUENCE (SIZE (3..150000)) OF INTEGER (0..3)
Root ::= SEQUENCE (SIZE (0..20, ...)) OF INTEGER (0..255)
WideRoot ::= SEQUENCE (SIZE (2..70000, ...)) OF INTEGER (0..255)
Pair ::= SEQUENCE { a BOOLEAN, first Ints, b BOOLEAN, second Bits }
"""
)


def test_a_list_past_16k_elements_is_the_oracles_octets_under_both_variants():
    """20.6 with 11.9.3.8: a count with no bound below 64K, for elements read in a run (IF-5c's
    grouped fields), one at a time, and ones that take the arena between fragments, whose pieces
    the decoder joins."""
    values = {
        "Ints": [[(i * 37) % 1001 for i in range(n)] for n in COUNTS],
        "Free": [[(i * 7919) % 70001 - 35000 for i in range(n)] for n in FORMS],
        "Bits": [[i % 3 == 0 for i in range(n)] for n in FORMS],
        "Items": [
            [
                {"id": i % 8, "deep": [i % 2 == 0] * (i % 4)}
                | ({"name": f"n{i % 500}"} if i % 3 else {})
                for i in range(n)
            ]
            for n in (0, 5, _16K - 1, _16K, _16K + 1, 5 * _16K + 3)
        ],
    }
    ran = _agree(_LISTS, values)
    assert ran in (0, 2 * sum(len(v) for v in values.values()))


def test_a_sized_list_past_16k_elements_is_the_oracles_octets_under_both_variants():
    """20.4 and 20.6: a SIZE whose upper bound reaches 64K gives no bound to the count, a count
    outside an extensible SIZE's root goes after the bit, and so does none inside a root that
    itself reaches past 64K. A field after a list proves each decoder stops where the oracle
    does."""
    values = {
        "Sized": [[i % 4 for i in range(n)] for n in (*FORMS, 9 * _16K + 1) if n >= 3],
        "Root": [[i % 256 for i in range(n)] for n in (0, 20, 21, 128, _16K, 4 * _16K + 9)],
        "WideRoot": [
            [i % 256 for i in range(n)] for n in (0, 1, 2, 300, _16K, 70000, 70001, 5 * _16K)
        ],
        "Pair": [
            {"a": True, "first": [i % 1001 for i in range(n)], "b": False,
             "second": [i % 5 == 0 for i in range(_16K + n % 7)]}
            for n in (0, _16K, 4 * _16K + 1)
        ],
    }  # fmt: skip
    ran = _agree(_LISTS, values)
    assert ran in (0, 2 * sum(len(v) for v in values.values()))


_STRINGS = _module(
    """
Utf ::= SEQUENCE { s UTF8String, end BOOLEAN }
Ia5 ::= SEQUENCE { s IA5String, end BOOLEAN }
Num ::= SEQUENCE { s NumericString, end BOOLEAN }
Bmp ::= SEQUENCE { s BMPString, end BOOLEAN }
Sized ::= SEQUENCE { s VisibleString (SIZE (0..100000)), end BOOLEAN }
Few ::= SEQUENCE { s IA5String (FROM ("ab")), end BOOLEAN }
One ::= SEQUENCE { s IA5String (FROM ("a")) (SIZE (0..200000)), end BOOLEAN }
Ext ::= SEQUENCE { s IA5String (SIZE (0..9, ...)), end BOOLEAN }
Oct ::= SEQUENCE { b BOOLEAN, s OCTET STRING (SIZE (65536)), end BOOLEAN }
Oct2 ::= SEQUENCE { b BOOLEAN, s OCTET STRING (SIZE (70000)), end BOOLEAN }
Bit ::= SEQUENCE { b BOOLEAN, s BIT STRING (SIZE (65536)), end BOOLEAN }
OctExt ::= SEQUENCE { b BOOLEAN, s OCTET STRING (SIZE (65536, ...)), end BOOLEAN }
Arc ::= SEQUENCE { b BOOLEAN, o OBJECT IDENTIFIER, r RELATIVE-OID, end BOOLEAN }
Big ::= SEQUENCE { b BOOLEAN, n INTEGER, end BOOLEAN }
Raw ::= SEQUENCE { b BOOLEAN, o OCTET STRING, s BIT STRING, end BOOLEAN }
Time ::= SEQUENCE { b BOOLEAN, t GeneralizedTime, end BOOLEAN }
"""
)


def _string_values() -> dict:
    ascii_ = "The quick brown fox jumps over the lazy dog. "
    out = {
        "Utf": [{"s": ("é€" + ascii_) * (n // 50) + "x" * (n % 50), "end": True} for n in (0, 100, 40000, 90000)],
        "Ia5": [{"s": (ascii_ * (n // 45 + 1))[:n], "end": True} for n in COUNTS],
        "Num": [{"s": ("0123456789 " * (n // 11 + 1))[:n], "end": True} for n in COUNTS],
        "Bmp": [{"s": ("aé€" * (n // 3 + 1))[:n], "end": True} for n in (0, 3, _16K, 4 * _16K + 1)],
        "Sized": [{"s": (ascii_ * (n // 45 + 1))[:n], "end": True} for n in COUNTS if n <= 100000],
        "Few": [{"s": ("abba" * (n // 4 + 1))[:n], "end": True} for n in COUNTS],
        "One": [{"s": "a" * n, "end": True} for n in COUNTS],
        "Ext": [{"s": (ascii_ * (n // 45 + 1))[:n], "end": True} for n in (0, 9, 10, 127, _16K, 5 * _16K)],
        "Oct": [{"b": True, "s": bytes(i * 7 & 0xFF for i in range(65536)), "end": True}],
        "Oct2": [{"b": True, "s": bytes(i * 5 & 0xFF for i in range(70000)), "end": True}],
        "Bit": [{"b": True, "s": BitString(bytes(i * 3 & 0xFF for i in range(8192)), 0), "end": True}],
        "OctExt": [
            {"b": True, "s": bytes(i * 11 & 0xFF for i in range(n)), "end": True}
            for n in (0, 5, _16K, 65535, 65536, 65537)
        ],
        "Arc": [
            {"b": True, "o": Oid((1, 3, *(300 + i % 100 for i in range(n)))),
             "r": RelativeOid(tuple(i % 7 for i in range(n))), "end": True}
            for n in (1, 100, 9000, _16K + 1)
        ],
        "Big": [
            {"b": True, "n": n, "end": True}
            for n in (0, -1, 1 << 63, -(1 << (8 * 200)), 1 << (8 * _16K - 2), 1 << (8 * _16K - 1),
                      -(1 << (8 * 40000 + 3)))
        ],
        "Raw": [
            {"b": True, "o": bytes(i * 3 & 0xFF for i in range(n)),
             "s": BitString(bytes(i * 5 & 0xF8 for i in range(n)), 3 if n else 0), "end": True}
            for n in (0, _16K // 8, _16K, 5 * _16K + 1)
        ],
        "Time": [
            {"b": True, "t": "20261222120000" + (("." + "123456789" * (n // 9) + "5") if n else "") + "Z",
             "end": True}
            for n in (0, 9, 180, 18000)
        ],
    }  # fmt: skip
    return out


def test_a_string_past_16k_units_is_the_oracles_octets_under_both_variants():
    """Clauses 13, 15 to 17, 24, 25 and 30 with 11.9.3.8: characters by their number (known
    multipliers, their alphabet and SIZE applied), every other string, an OBJECT IDENTIFIER and a
    wide INTEGER by their octets, a time by its characters, and a fixed SIZE of 64K octets or bits,
    which from there takes a length (17.8, 16.11). An alphabet of one character sends lengths alone.
    `end` follows each, so a decoder that lost a unit would misread it."""
    values = _string_values()
    ran = _agree(_STRINGS, values, wide=True)
    assert ran in (0, 2 * sum(len(v) for v in values.values()))


def test_the_fragmented_codecs_are_clean_under_the_sanitizers():
    """The same C under AddressSanitizer and UBSan: the joined pieces of a list, the fixed octets
    read a fragment at a time and every loop above, over counts that take each path. The thorough
    tier's, which is where the C twins are built under the sanitizers."""
    if os.environ.get("BCIR_THOROUGH") != "1":
        return
    lists = {
        "Ints": [[i % 1001 for i in range(n)] for n in (0, _16K, 4 * _16K + 1)],
        "Items": [
            [{"id": i % 8, "name": f"n{i % 50}", "deep": [True] * (i % 4)} for i in range(n)]
            for n in (_16K, 4 * _16K + 1)
        ],
        "Root": [[i % 256 for i in range(n)] for n in (20, 21, _16K)],
    }
    strings = {k: v[:2] + v[-1:] for k, v in _string_values().items()}
    for source, values in ((_LISTS, lists), (_STRINGS, strings)):
        ran = _agree(source, values, wide=source is _STRINGS, sanitize=True)
        assert ran in (0, 2 * sum(len(v) for v in values.values()))


def _by_every_compiler(source: str, values: dict, **how) -> None:
    """The codecs of `source`, BASIC-PER's readers with them, built by gcc and by clang where they are here: neither
    has a warning under -Wall and -Wextra, and what each makes of the C is the oracle's."""
    cases = _cases(source, values) if _CC else []
    for cc in compilers():
        for level in ("-O0", "-O2", "-O3") if _THOROUGH else ("-O2",):
            with no_warning():
                assert _held(source, cases, basic=True, cc=cc, level=level, **how) > 0


def test_no_compiler_warns_of_a_list_in_fragments():
    """The library's loops over the pieces of a list, and those into an array of the caller's."""
    lists = {
        "Ints": [[i % 1001 for i in range(n)] for n in (5, 5 * _16K + 1)],
        # what is behind the first fragment takes nothing of the arena, and is still put behind that fragment
        "Items": [[{"id": 5, "deep": [True] * (i < 4 * _16K)} for i in range(5 * _16K + 1)]],
        "Root": [[i % 256 for i in range(n)] for n in (20, _16K)],
        "Set": [[i % 1000 for i in range(_16K + 1)]],
    }
    source = _LISTS.replace("END", "Set ::= SET OF INTEGER (0..100000)\nEND")
    _by_every_compiler(source, lists, sinks={"Ints": "uint16_t", "Root": "uint8_t"})


def test_no_compiler_warns_of_a_string_in_fragments():
    """Those over octets, bits and characters."""
    each = _string_values()
    names = each if _THOROUGH else ("Bmp", "Few", "One", "Ext", "Oct", "Bit", "Raw", "Time")
    _by_every_compiler(_STRINGS, {name: each[name][-1:] for name in names}, wide=True)


# --- SET OF: one order over every fragment ---------------------------------------------------------

_SETS = _module("Set ::= SET OF INTEGER (0..100000)\nTwo ::= SEQUENCE { s Set, end BOOLEAN }")


def test_a_set_past_16k_elements_is_in_one_order_across_its_fragments():
    """X.691 22.1 orders the components' encodings over the whole set; 11.9.3.8 only cuts the list
    into fragments. A set of 16K + 3 elements read and written back is the oracle's, and one whose
    first element after the fragment sorts below the last before it is refused as the oracle
    refuses it: the order does not start again at a fragment."""
    types = _types(_SETS)
    n = _16K + 3
    value = {"s": [(i * 7) % 100001 for i in range(n)], "end": True}
    octets = {v: per.encode_per(types["Two"], value, variant=v) for v in (U, A)}
    # the same elements, the two around the first fragment's end exchanged: made by the SEQUENCE OF
    # of the same shape, whose encoding BASIC-PER gives a SET OF (22.2)
    flat = _types(_SETS.replace("SET OF", "SEQUENCE OF"))
    ordered = sorted(value["s"])
    assert ordered[_16K - 1] != ordered[_16K]
    swapped = list(ordered)
    swapped[_16K - 1], swapped[_16K] = swapped[_16K], swapped[_16K - 1]
    runs = []
    for variant in (U, A):
        same = per.encode_per(flat["Two"], {"s": ordered, "end": True}, variant=variant)
        assert same == octets[variant]
        bad = per.encode_per(flat["Two"], {"s": swapped, "end": True}, variant=variant)
        _refused(lambda b=bad, v=variant: per.decode_per(b, types["Two"], variant=v))
        runs += [("Two", variant, octets[variant], None), ("Two", variant, bad, None)]
    if _CC is None:
        return
    with tempfile.TemporaryDirectory() as tmp:
        lines = _build(_SETS, ["Two"], tmp=tmp)(runs)
    assert lines == ["SAME -", "ERR 3"] * 2, lines


# --- what neither side reads ----------------------------------------------------------------------


def _bits(variant, *fields) -> bytes:
    w = per.BitWriter(variant)
    for kind, value, width in fields:
        if kind == "align":
            w.align()
        elif kind == "octets":
            w.put_octets(value)
        else:
            w.put_bits(value, width)
    return w.to_bytes()


def test_a_misspelled_fragment_is_refused_by_the_oracle_and_the_codec():
    """11.9.3.8's headers have one spelling: `m` is 1 to 4, a fragment of fewer than four blocks is
    the last before the final length (11.9.3.8.1 takes the most each time), a count past the SIZE is
    no value (20.6), a count inside an extensible SIZE's root is never sent as one outside it (20.4),
    and a fragment the input cannot hold is truncated. The C answers each as the oracle does."""
    types = _types(_LISTS)
    good = {n: [i % 256 for i in range(n)] for n in (_16K, 2 * _16K)}
    body = bytes(i % 256 for i in range(_16K))

    def root(*fields):
        return lambda v: _bits(v, ("bits", 1, 1), *fields)

    # `Root` outside its root: the bit, then the count (aligned in APER), elements of one octet each
    cases = {
        "two 16K fragments for one of 32K": ("Root", root(
            ("align", 0, 0), ("bits", 0xC1, 8), ("octets", body, 0), ("bits", 0xC1, 8),
            ("octets", body, 0), ("bits", 0, 8))),
        "no blocks": ("Root", root(("align", 0, 0), ("bits", 0xC0, 8), ("bits", 30, 8),
                                   ("octets", body[:30], 0))),
        "no blocks and nothing after them": ("Bits", lambda v: _bits(v, ("bits", 0xC0, 8))),
        "no blocks of a string": ("Octets", lambda v: _bits(
            v, ("bits", 0xC0, 8), ("bits", 30, 8), ("octets", body[:30], 0))),
        "five blocks": ("Root", root(("align", 0, 0), ("bits", 0xC5, 8), ("octets", body * 5, 0),
                                     ("bits", 0, 8))),
        "a fragment cut short": ("Root", root(("align", 0, 0), ("bits", 0xC1, 8),
                                              ("octets", body[:-9], 0))),
        "no final length": ("Root", root(("align", 0, 0), ("bits", 0xC1, 8), ("octets", body, 0))),
        "a count in the root after the bit": ("Root", root(
            ("align", 0, 0), ("bits", 7, 8), ("octets", body[:7], 0))),
        "past a SIZE of 64K or more": ("Sized", lambda v: _bits(
            v, *(f for k in range(3) for f in (("align", 0, 0), ("bits", 0xC4 if k < 2 else 0xC2, 8),
                                               ("octets", bytes(_16K if k < 2 else _16K // 2), 0))),
            ("bits", 0, 8))),
        "below a SIZE": ("Sized", lambda v: _bits(v, ("bits", 2, 8), ("bits", 0, 4))),
    }  # fmt: skip
    assert {n: len(v) for n, v in good.items()} == {_16K: _16K, 2 * _16K: 2 * _16K}
    runs, wanted = [], []
    for what, (name, make) in cases.items():
        for variant in (U, A):
            octets = make(variant)
            _refused(lambda o=octets, n=name, v=variant: per.decode_per(o, types[n], variant=v))
            runs.append((name, variant, octets, None))
            wanted.append((what, variant.name))
    # and the same shapes spelled as 11.9.3.8 spells them are read by both
    right = [
        ("Root", v, per.encode_per(types["Root"], good[n], variant=v), None)
        for n in good
        for v in (U, A)
    ]
    if _CC is None:
        return
    with tempfile.TemporaryDirectory() as tmp:
        lines = _build(_LISTS, ["Root", "Sized", "Bits", "Octets"], tmp=tmp)(runs + right)
    accepted = [w for w, line in zip(wanted, lines) if not line.startswith("ERR ")]
    assert not accepted, accepted
    assert lines[len(runs) :] == ["SAME -"] * 4


def _bits_of(n: int) -> BitString:
    return BitString(bytes(-(-n // 8)), -n % 8)


#: A type whose SIZE allows 64K units and more; the type that has its fields without a SIZE, and a bit that says that
#: the size is past the root, where it has a marker; a value of so many units; and sizes that are of the type and that
#: are not, by that bit.
_BOUNDED = (
    ("OCTET STRING (SIZE (65536))", "OCTET STRING", None, bytes, (65536,), (0, 65535, 65537, 5 * _16K)),
    ("OCTET STRING (SIZE (70000))", "OCTET STRING", None, bytes, (70000,), (_16K, 65536, 69999, 70001, 5 * _16K)),
    ("OCTET STRING (SIZE (65536, ...))", "OCTET STRING", True, bytes, (0, 65535, 65537), (65536,)),
    ("BIT STRING (SIZE (65536))", "BIT STRING", None, _bits_of, (65536,), (_16K, 65535, 65537)),
    ("BIT STRING (SIZE (20000..70000))", "BIT STRING", None, _bits_of, (20000, 70000), (_16K, 19999, 70001)),
    ("IA5String (SIZE (20000..70000))", "IA5String", None, "a".__mul__, (20000, 70000), (_16K, 19999, 70001)),
    ("SEQUENCE (SIZE (20000..70000)) OF BOOLEAN", "SEQUENCE OF BOOLEAN", None, [True].__mul__, (20000, 70000), (_16K, 19999, 70001)),
    ("SEQUENCE (SIZE (20000..70000, ...)) OF BOOLEAN", "SEQUENCE OF BOOLEAN", False, [True].__mul__, (20000, 70000), (_16K, 19999, 70001)),
    ("SEQUENCE (SIZE (20000..70000, ...)) OF BOOLEAN", "SEQUENCE OF BOOLEAN", True, [True].__mul__, (_16K, 19999, 70001), (20000, 65536, 70000)),
    ("SEQUENCE (SIZE (20000..70000, ...)) OF NULL", "SEQUENCE OF NULL", True, [NULL].__mul__, (19999, 70001), (20000, 65536)),
)  # fmt: skip


def test_a_size_is_held_over_every_fragment():
    """16.11, 17.8, 20.4, 20.6 and 30.5.7 with 11.9.3.8: how many units a string or a list has, its last length alone
    tells. An array of the caller's takes no other sizes."""
    lines = [
        "Into ::= SEQUENCE (SIZE (20000..70000)) OF INTEGER (0..3)  Loose ::= SEQUENCE OF INTEGER (0..3)"
    ]
    for at, (text, loose, past, *_) in enumerate(_BOUNDED):
        more = "" if past is None else "past BOOLEAN, "
        lines.append(f"B{at} ::= SEQUENCE {{ a BOOLEAN, v {text}, z BOOLEAN }}")
        lines.append(f"L{at} ::= SEQUENCE {{ a BOOLEAN, {more}v {loose}, z BOOLEAN }}")
    types, asks, wants = _types(_module("\n".join(lines))), [], []
    for rule in ("uper", "aper"):
        for at, (_, _, past, of, held, not_held) in enumerate(_BOUNDED):
            for n in (*held, *not_held):
                value = {"a": True, "v": of(n), "z": True} | (
                    {} if past is None else {"past": past}
                )
                octets = tool.encode(types[f"L{at}"], value, rule)
                assert refuses(types[f"B{at}"], octets, rule) == (n in not_held), (at, n, rule)
                asks.append(("dec", rule, f"B{at}", octets))
                wants.append("ERR 3" if n in not_held else f"OK {octets.hex()}")
        for n in (_16K, 19999, 20000, 70001):
            asks.append(("into", rule, "Into", tool.encode(types["Loose"], [2] * n, rule)))
            wants.append("OK 20000 40000" if n == 20000 else "ERR 3")
    if _CC is None:
        return
    roots = [f"B{at}" for at in range(len(_BOUNDED))] + ["Into"]
    how = sanitized() if _THOROUGH else {"level": "-O0"}
    codecs = Codecs(types, roots, ("uper", "aper"), sinks={"Into": "uint8_t"}, **how)
    for ask, want, got in zip(asks, wants, codecs.ask(asks)):
        assert got == want, (*ask[:3], len(ask[3]), got[:80], "and not", want[:80])


def test_what_follows_a_list_in_fragments_stands_behind_its_last_bit():
    """In ALIGNED PER each length of a list in fragments is at the start of an octet (11.9.3.8), and a number of a few bits
    that follows the last element is not (11.5.7.1): 16385 TRUE, 0 and 1 end in 1, 00 and 000001."""
    types = _types(
        _module("""
      List ::= SEQUENCE { v SEQUENCE OF BOOLEAN, x INTEGER (0..3), y INTEGER (0..63) }
      Set ::= SEQUENCE { v SET OF INTEGER (0..7), x INTEGER (0..3), y INTEGER (0..63) }""")
    )
    asks, wants = [], []
    lists = [("List", [True] * n) for n in (_16K - 1, _16K, _16K + 1, _16K + 2, 4 * _16K + 3)]
    for root, v in (*lists, ("Set", sorted(i % 8 for i in range(_16K + 2)))):
        for x, y in ((0, 1), (0, 0), (3, 63)):
            for rule in ("uper", "aper"):
                value = {"v": v, "x": x, "y": y}
                octets = tool.encode(types[root], value, rule)
                assert tool.decode(types[root], octets, rule) == value
                if (root, len(v), x, y) == ("List", _16K + 1, 0, 1):
                    assert octets.hex() == "c1" + "ff" * 2048 + "018080"
                asks.append(("dec", rule, root, octets))
                wants.append(f"OK {octets.hex()} {100 * x + y}")
    if _CC is None:
        return
    probes = dict.fromkeys(("List", "Set"), "100u * v->x + v->y")
    how = sanitized() if _THOROUGH else {"level": "-O0"}
    codecs = Codecs(types, list(types), ("uper", "aper"), probes=probes, **how)
    for ask, want, got in zip(asks, wants, codecs.ask(asks)):
        assert got == want, (*ask[:3], got[:9], got[-12:], "and not", want[-12:])


def test_a_version_passes_over_a_later_ones_addition_in_fragments():
    """19.8 and 19.9 with 11.2 and 11.9.3.8: an open type of 16K octets and more, and what comes behind it."""
    types = _types(
        _module("""
      Old ::= SEQUENCE { s SEQUENCE { a BOOLEAN, ..., b INTEGER OPTIONAL }, end INTEGER (0..255) }
      New ::= SEQUENCE { s SEQUENCE { a BOOLEAN, ..., b INTEGER OPTIONAL, c OCTET STRING OPTIONAL,
                                      d BOOLEAN OPTIONAL }, end INTEGER (0..255) }""")
    )
    asks, wants = [], []
    for n in (_16K - 2, _16K, 3 * _16K + 5, 4 * _16K, 9 * _16K):
        for rule in ("uper", "aper"):
            known = {"s": {"a": True, "b": 300}, "end": 77}
            sent = {"s": known["s"] | {"c": bytes(n), "d": True}, "end": 77}
            octets = tool.encode(types["New"], sent, rule)
            assert tool.decode(types["Old"], octets, rule) == known, (n, rule)
            asks.append(("dec", rule, "Old", octets))
            wants.append(f"OK {tool.encode(types['Old'], known, rule).hex()}")
    if _CC is None:
        return
    how = sanitized() if _THOROUGH else {"level": "-O0"}
    got = Codecs(types, ["Old"], ("uper", "aper"), **how).ask(asks)
    assert got == wants, [line[:80] for line in got]


def test_an_encoder_holds_a_one_character_alphabet_to_its_character():
    """30.5.2: in UNALIGNED PER an alphabet of one character sends no bits, so a value outside it left no
    trace. The generated encoder wrote `ab` as two characters of `FROM ("a")`, which reads back as `aa`;
    the oracle refuses the value, and so does the C now."""
    from bcir.asn1.cgen import UPER as CGEN_UPER
    from bcir.asn1.cgen import CModel, ValueWriter, generate

    source = _module('One ::= SEQUENCE { s IA5String (FROM ("a")) (SIZE (0..9)) }')
    types = _types(source)
    _refused(lambda: per.encode_per(types["One"], {"s": "ab"}, variant=U))
    assert per.encode_per(types["One"], {"s": "aa"}, variant=U) == b"\x20"
    if _CC is None:
        return
    out = generate(types, ["One"], prefix="t_", rules=[CGEN_UPER])
    writer = ValueWriter(CModel(types, ["One"], "t_"))
    decls = ""
    for name, text in (("good", "aa"), ("bad", "ab")):
        decls = writer.define(name, "One", {"s": text})
    main = (
        '#include <stdio.h>\n#include "t_codec.h"\n' + decls + "int main(void) {\n"
        "  uint8_t o[64];\n  size_t n = 0;\n  int g = t_uper_encode_One(&good, o, sizeof o, &n);\n"
        '  printf("%d %u %02x ", g, (unsigned)n, o[0]);\n'
        '  printf("%d\\n", t_uper_encode_One(&bad, o, sizeof o, &n));\n  return 0;\n}\n'
    )
    with tempfile.TemporaryDirectory() as tmp:
        for name, text in (("t_codec.h", out.header), ("t_codec.c", out.source), ("main.c", main)):
            with open(os.path.join(tmp, name), "w", encoding="utf-8", newline="\n") as fh:
                fh.write(text)
        binary = os.path.join(tmp, "one")
        built = subprocess.run(
            [_CC, "-std=c11", "-Wall", "-Wextra", "-Werror", "-I", tmp, os.path.join(tmp, "main.c"),
             os.path.join(tmp, "t_codec.c"), "-o", binary],
            capture_output=True, text=True, timeout=300,
        )  # fmt: skip
        assert built.returncode == 0, built.stderr[-2000:]
        got = subprocess.run([binary], capture_output=True, text=True, timeout=60).stdout
    assert got == "0 1 20 4\n", got


# --- IF-5c's typed sinks ---------------------------------------------------------------------------

_SINK_MAIN = r"""#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "t_codec.h"
int main(int argc, char **argv) { /* a file and the array's capacity: the count and a sum, or ERR */
  int i;
  for (i = 1; i + 2 < argc; i += 3) {
    FILE *f = fopen(argv[i + 1], "rb");
    size_t cap = (size_t)strtoul(argv[i + 2], NULL, 10), n, count = 0, k;
    uint8_t *in = (uint8_t *)malloc(1 << 22);
    uint16_t *dst = (uint16_t *)malloc((cap ? cap : 1u) * sizeof *dst);
    unsigned long long sum = 0;
    int st;
    if (!f || !in || !dst) return 3;
    n = fread(in, 1, 1 << 22, f);
    fclose(f);
    st = argv[i][0] == 'A' ? t_aper_decode_Ints_into(in, n, dst, cap, &count)
                           : t_uper_decode_Ints_into(in, n, dst, cap, &count);
    if (st) printf("ERR %d\n", st);
    else {
      for (k = 0; k < count; k++) sum = sum * 31u + dst[k];
      printf("%lu %llu\n", (unsigned long)count, sum);
    }
    free(in);
    free(dst);
  }
  return 0;
}
"""


def test_a_typed_sink_takes_every_fragment_into_the_callers_array():
    """IF-5c's `<rule>_decode_<T>_into` reads each fragment after the last in the caller's array,
    with no arena, and answers `P_E_LIMIT` when the array is one element short of the count."""
    from bcir.asn1.cgen import APER as CGEN_APER
    from bcir.asn1.cgen import UPER as CGEN_UPER
    from bcir.asn1.cgen import generate

    source = _module("Ints ::= SEQUENCE OF INTEGER (0..1000)")
    kind = _types(source)["Ints"]
    if _CC is None:
        return
    out = generate({"Ints": kind}, ["Ints"], prefix="t_", rules=[CGEN_UPER, CGEN_APER],
                   sinks={"Ints": "uint16_t"})  # fmt: skip
    argv, want = [], []
    with tempfile.TemporaryDirectory() as tmp:
        for name, text in (
            ("t_codec.h", out.header),
            ("t_codec.c", out.source),
            ("main.c", _SINK_MAIN),
        ):
            with open(os.path.join(tmp, name), "w", encoding="utf-8", newline="\n") as fh:
                fh.write(text)
        binary = os.path.join(tmp, "sink")
        built = subprocess.run(
            [_CC, "-std=c11", "-O1", "-Wall", "-Wextra", "-Werror", "-I", tmp,
             os.path.join(tmp, "main.c"), os.path.join(tmp, "t_codec.c"), "-o", binary],
            capture_output=True, text=True, timeout=300,
        )  # fmt: skip
        assert built.returncode == 0, built.stderr[-2000:]
        for n in COUNTS:
            value = [(i * 37) % 1001 for i in range(n)]
            total = 0
            for v in value:
                total = (total * 31 + v) & 0xFFFFFFFFFFFFFFFF
            for variant in (U, A):
                path = os.path.join(tmp, f"{variant.name}{n}")
                with open(path, "wb") as fh:
                    fh.write(per.encode_per(kind, value, variant=variant))
                argv += [variant.name[0], path, str(n)]
                want.append(f"{n} {total}")
                if n:
                    argv += [variant.name[0], path, str(n - 1)]
                    want.append("ERR 5")
        got = subprocess.run([binary, *argv], capture_output=True, text=True, timeout=300).stdout
    assert got.splitlines() == want

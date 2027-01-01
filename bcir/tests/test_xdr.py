"""IF-14: XDR (RFC 4506), `bcir/formats/xdr.py` (docs/BCIR_INTERFACE_PHASE_ROADMAP.md, IF-14).

* **Golden bytes** -- RFC 4506 §7's example (the "sillyprog" file, 48 octets), written and read,
  and each type's encoding as §4 describes it: two's-complement big-endian integers, IEEE floats,
  opaque data and strings padded to four octets with zeros, counted variable-length items.
* **Interoperability with libtirpc both ways** -- `rpcgen` generates C from the same XDR text,
  and over random values of a schema that uses every supported type, libtirpc reads what this
  module writes and writes it back octet for octet, and this module reads libtirpc's octets back
  to the value. Then a differential over mutated octets: what this reader accepts, libtirpc
  accepts and writes back unchanged; where libtirpc accepts what this reader refuses, the refusal
  is one of the six laxities the module declares (needs a C compiler, rpcgen and libtirpc's
  headers: `_TIRPC`).
* **The language** -- RFC 4506 §6.2's tokens (a minus sign on a decimal constant only, no
  constant run into a letter) and §6.4's syntax notes: one name space, unique member names in a
  struct's or union's scope, sizes that are unsigned constants declared before them, case values
  of the discriminant's type; a type that embeds itself refused, and a nesting bound.
* **Refusal of every unsupported type** -- quadruple at compile time; a float binary32 does not
  hold exactly, refused rather than rounded; at read time non-zero
  padding (which libtirpc accepts: this reader is the stricter), a length past its maximum, a
  bool or optional flag that is neither 0 nor 1, an undeclared enum value, a union discriminant no
  arm selects, a NUL in a string, truncation and trailing octets, each by name.

`tools/testing/faults/xdr.json` breaks each of these.
"""

from __future__ import annotations

import math
import os
import random
import shutil
import struct
import subprocess
import tempfile

from bcir.formats import xdr as X
from bcir.toolchain import host_c_compiler

_THOROUGH = os.environ.get("BCIR_THOROUGH") == "1"
_CC = host_c_compiler()
_RPCGEN = shutil.which("rpcgen")
_TIRPC_INCLUDE = "/usr/include/tirpc"
_PROBE = r"""
#include <rpc/xdr.h>
int main(void) {
    char b[4];
    XDR x;
    int v = 1;
    xdrmem_create(&x, b, sizeof b, XDR_ENCODE);
    return !(xdr_int(&x, &v) && b[3] == 1);
}
"""


def _probe_tirpc() -> bool:
    """Whether this host can build and run against libtirpc: a header on disk is not enough -- a
    compiler with its own sysroot finds the header and not the library (L2: the capability is
    that the rail runs)."""
    if not (_CC and _RPCGEN and os.path.isfile(os.path.join(_TIRPC_INCLUDE, "rpc", "xdr.h"))):
        return False
    d = tempfile.mkdtemp(prefix="xdr-probe-")
    try:
        src, exe = os.path.join(d, "probe.c"), os.path.join(d, "probe")
        with open(src, "w", newline="\n") as fh:
            fh.write(_PROBE)
        cmd = [_CC, "-std=gnu11", "-w", "-I", _TIRPC_INCLUDE, src, "-ltirpc", "-o", exe]
        if subprocess.run(cmd, capture_output=True, timeout=120).returncode:
            return False
        return subprocess.run([exe], capture_output=True, timeout=30).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False
    finally:
        shutil.rmtree(d, ignore_errors=True)


#: what `check_tests.py --require` asks of this module (tools/testing/faults/xdr.json)
_TIRPC = _probe_tirpc()
#: The CI oracle job installs libtirpc and rpcgen for these tests, so there their absence fails,
#: never skips (docs/security/laws.md L2).
_REQUIRE = os.environ.get("BCIR_REQUIRE_TIRPC") == "1"


def _have_tirpc() -> bool:
    assert _TIRPC or not _REQUIRE, (
        "BCIR_REQUIRE_TIRPC is set and no C compiler, rpcgen and libtirpc that build and run together"
    )
    return _TIRPC


#: RFC 4506 §7's data description, as this test writes it.
FILE_X = """
const MAXUSERNAME = 32;     /* max length of a user name */
const MAXFILELEN = 65535;   /* max length of a file      */
const MAXNAMELEN = 255;     /* max length of a file name */
enum filekind { TEXT = 0, DATA = 1, EXEC = 2 };
union filetype switch (filekind kind) {
case TEXT:
   void;
case DATA:
   string creator<MAXNAMELEN>;
case EXEC:
   string interpretor<MAXNAMELEN>;
};
struct file {
   string filename<MAXNAMELEN>;
   filetype type;
   string owner<MAXUSERNAME>;
   opaque data<MAXFILELEN>;
};
"""

#: RFC 4506 §7's table: john's lisp program "sillyprog", holding "(quit)".
SILLYPROG = bytes.fromhex(
    "00000009 73696c6c 7970726f 67000000"  # filename: 9, "sillyprog", 3 zero-bytes of fill
    "00000002 00000004 6c697370"  # filekind EXEC = 2; interpretor: 4, "lisp"
    "00000004 6a6f686e"  # owner: 4, "john"
    "00000006 28717569 74290000"  # file data: 6, "(quit)", 2 zero-bytes of fill
)

#: A schema using every type this profile supports, for the libtirpc round trip.
NODE_X = """
const MAXN = 16;
enum color { RED = 0, GREEN = 1, BLUE = 7 };
struct point { int x; int y; };
union shape switch (int kind) {
case 0:
   void;
case 1:
   point center;
case 2:
   point corners<4>;
default:
   opaque raw<MAXN>;
};
struct node {
   unsigned int id;
   hyper big;
   unsigned hyper ubig;
   float f;
   double d;
   bool flag;
   color c;
   opaque fixed4[4];
   opaque var<MAXN>;
   string name<MAXN>;
   int fixedarr[3];
   int vararr<MAXN>;
   point *opt;
   shape s;
   color colors<>;
};
"""


def _refused(fn, *fragments):
    try:
        fn()
    except X.XdrError as exc:
        for f in fragments:
            assert f in str(exc), (f, str(exc))
        return exc
    raise AssertionError(f"not refused: {fragments}")


def test_rfc_4506s_example_is_written_and_read():
    s = X.parse(FILE_X)
    value = {
        "filename": b"sillyprog",
        "type": ("EXEC", b"lisp"),
        "owner": b"john",
        "data": b"(quit)",
    }
    assert X.encode(s, X.Ref("file"), value) == SILLYPROG
    assert X.decode(s, X.Ref("file"), SILLYPROG) == value
    assert s.consts == {"MAXUSERNAME": 32, "MAXFILELEN": 65535, "MAXNAMELEN": 255}


def test_each_type_as_section_4_describes_it():
    s = X.parse(NODE_X)
    for decl, value, hexed in (
        ("int", -1, "ffffffff"),
        ("unsigned int", 1, "00000001"),
        ("hyper", -2, "fffffffffffffffe"),
        ("unsigned hyper", 1 << 63, "8000000000000000"),
        ("float", 1.0, "3f800000"),
        ("double", 1.0, "3ff0000000000000"),
        ("bool", True, "00000001"),
    ):
        t = X.parse(f"typedef {decl} t;").types["t"]
        assert X.encode(s, t, value).hex() == hexed, decl
        assert X.decode(s, t, bytes.fromhex(hexed)) == value
    cases = (
        ("typedef opaque t[3];", b"abc", "61626300"),
        ("typedef opaque t<>;", b"ab", "00000002 61620000"),
        ("typedef string t<8>;", b"", "00000000"),
        ("typedef int t[2];", [1, -1], "00000001 ffffffff"),
        ("typedef int t<>;", [7], "00000001 00000007"),
        ("typedef int *t;", None, "00000000"),
        ("typedef int *t;", 5, "00000001 00000005"),
        ("enum t { A = 3, B = -1 };", "B", "ffffffff"),
        (
            "union t switch (bool b) { case 1: int x; case 0: void; };",
            (True, 9),
            "00000001 00000009",
        ),
    )
    for text, value, hexed in cases:
        sch = X.parse(text)
        assert X.encode(sch, X.Ref("t"), value) == bytes.fromhex(hexed), text
        assert X.decode(sch, X.Ref("t"), bytes.fromhex(hexed)) == value, text


def test_every_unsupported_type_and_malformed_text_is_refused():
    for text, fragment in (
        ("const A = -0x10;", "no XDR token"),
        ("const A = -017;", "no XDR token"),
        ("const A = 08;", "is no XDR constant"),
        ("const A = 0x1g;", "is no XDR constant"),
        ("const A = 12ab;", "is no XDR constant"),
        (
            "enum e { A = 1 }; typedef int t[A];",
            "an unsigned constant declared before it (A is none)",
        ),
        ("typedef int t[N]; const N = 2;", "an unsigned constant declared before it (N is none)"),
        ("const N = -1; typedef int t<N>;", "an unsigned size"),
        ("typedef opaque t[4294967296];", "an unsigned size"),
        ("enum e { A = 1 }; const A = 2;", "defined twice"),
        ("enum e { A = 1 }; enum f { A = 2 };", "defined twice"),
        ("const e = 1; struct e { int x; };", "defined twice"),
        ("union u switch (int d) { case 0: int d; };", "d is declared twice in one union"),
        (
            "union u switch (int d) { case 0: int x; case 1: int x; };",
            "x is declared twice in one union",
        ),
        ("union u switch (unsigned int d) { case -1: void; };", "case -1 is no value"),
        ("union u switch (int d) { case 2147483648: void; };", "case 2147483648 is no value"),
        ("union u switch (bool d) { case 2: void; };", "case 2 is no value"),
        ("union u switch (int d) { case 1: case 1: void; };", "case 1 appears twice"),
        ("struct s { int x; s again; };", "s contains itself"),
        ("struct a { b x; }; struct b { a y[2]; };", "contains itself"),
        ("typedef a b; typedef b a;", "contains itself"),
        (
            "struct s { " + "struct { " * 70 + "int x; " + "} y; " * 70 + "};",
            "nested at most 64 deep",
        ),
        ("typedef quadruple q;", "quadruple is refused"),
        ("typedef foo bar;", "foo is not a defined type"),
        ("const A = 1; const A = 2;", "defined twice"),
        ("enum e { A = 1 }; union u switch (e d) { case 2: void; };", "case 2 is no value"),
        ("union u switch (float d) { case 0: void; };", "switches on int"),
        ("struct s { int a; int a; };", "declared twice"),
        ("struct s { int a }", "line 1: expected ';'"),
        ("typedef int t[N];", "an unsigned constant declared before it (N is none)"),
        ("enum e { A = B };", "a defined constant (B is none)"),
        ("typedef int t; $", "no XDR token"),
    ):
        _refused(lambda t=text: X.parse(t), fragment)
    # what the syntax notes admit: a linked list (through optional data), an array of itself
    # through a variable-length array, octal and hex sizes, enum identifiers as case values, and a
    # typedef chain as long as its text
    X.parse("struct m { int x; m *next; }; struct t { t kids<>; opaque o[010]; opaque h<0x10>; };")
    X.parse("enum e { A = 1, B = 2 }; union u switch (e d) { case A: case B: void; };")
    chain = X.parse("typedef int t0; " + " ".join(f"typedef t{i} t{i + 1};" for i in range(2000)))
    assert X.decode(chain, X.Ref("t2000"), bytes.fromhex("ffffffff")) == -1
    # and written from its far end; then walked whole in one go, as before anything of the schema has been resolved
    far = X.parse(
        " ".join(f"typedef t{i} t{i + 1};" for i in reversed(range(2000))) + " typedef int t0;"
    )
    assert X.decode(far, X.Ref("t2000"), bytes.fromhex("ffffffff")) == -1
    far.ends.clear()
    assert far.resolve(X.Ref("t2000")) == far.resolve(X.Ref("t0")) and len(far.ends) == 2001


def test_a_float_is_a_binary32_value_exactly():
    s = X.parse("typedef float f;")
    for x, hexed in (
        (1.5, "3fc00000"),
        (-0.0, "80000000"),
        (math.inf, "7f800000"),
        (2.0**-149, "00000001"),
    ):
        assert X.encode(s, X.Ref("f"), x).hex() == hexed
        assert struct.pack(">d", X.decode(s, X.Ref("f"), bytes.fromhex(hexed))) == struct.pack(
            ">d", x
        )
    _refused(lambda: X.encode(s, X.Ref("f"), 0.1), "no binary32 value")
    _refused(lambda: X.encode(s, X.Ref("f"), 1e39), "past binary32's range")
    _refused(lambda: X.encode(s, X.Ref("f"), True), "no float")
    # a NaN's payload is kept on the bits, signalling ones included, both ways
    for hexed in ("7fc00001", "7f800001", "ffbfffff"):
        assert X.encode(s, X.Ref("f"), X.decode(s, X.Ref("f"), bytes.fromhex(hexed))).hex() == hexed
    wide = struct.unpack(">d", bytes.fromhex("7ff8000000000001"))[0]
    _refused(lambda: X.encode(s, X.Ref("f"), wide), "payload binary32 cannot hold")


def test_zero_width_items_and_counts_are_bounded_before_they_are_read():
    s = X.parse(
        "struct point { int x; int y; }; typedef point pts<>; typedef opaque z[0]; typedef z zs<>;"
    )
    _refused(
        lambda: X.decode(s, X.Ref("pts"), bytes.fromhex("00000002 00000001 00000002")),
        "items of at least 8 octets cannot fit",
    )
    assert X.decode(s, X.Ref("zs"), bytes.fromhex("00000003")) == [b"", b"", b""]
    _refused(
        lambda: X.decode(s, X.Ref("zs"), bytes.fromhex("00000003"), X.Profile(max_items=2)),
        "zero-width items",
    )
    _refused(
        lambda: X.decode(s, X.Ref("zs"), bytes.fromhex("00010001")), "passes the maximum 65536"
    )
    u = X.parse("union u switch (int d) { case 0: void; default: int x; };")
    _refused(lambda: X.encode(u, X.Ref("u"), (0, 5)), "void carries no value")
    assert X.encode(u, X.Ref("u"), (0, None)).hex() == "00000000"


def test_a_schema_that_names_one_type_many_times_is_read_at_once():
    """Each struct has the one before it twice, so the last stands for 2^40 of the first."""

    def nested(leaf: str, deep: int, more: str = "") -> str:
        twice = (f"struct s{i} {{ s{i - 1} a; s{i - 1} b; }};" for i in range(1, deep + 1))
        return f"struct s0 {{ {leaf} }};" + "".join(twice) + more

    looked, least = [], X._least
    X._least = lambda s, t: looked.append(t) or least(s, t)
    try:
        s = X.parse(nested("int x;", 12, "typedef s12 v<>;"))
    finally:
        X._least = least
    assert len(looked) < 60 and s.least["s12"] == 4 << 12, len(looked)
    s = X.parse(nested("int x;", 40, "typedef s40 v<>; typedef s40 four[4];"))
    assert X.decode(s, X.Ref("v"), bytes(4)) == []
    assert X.parse(nested("int x;", 90)).least["s90"] == 1 << 64, "no message is as long"
    _refused(
        lambda: X.decode(s, X.Ref("v"), b"\0\0\0\1" + bytes(64)), "items of at least 4398046511104"
    )
    chain = "".join(f"struct s{i} {{ s{i - 1} a; }};" for i in range(1, 5001))
    s = X.parse("struct s0 { int x; };" + chain + "typedef s5000 v<>;")
    assert X.decode(s, X.Ref("v"), bytes(4)) == [], "a chain as long as its text"
    # and values that take no octets are counted, whatever holds them
    s = X.parse(nested("opaque x[0]; void;", 9, "typedef s9 v<>;"))
    whole = X.decode(s, X.Ref("s9"), b"")
    assert X.encode(s, X.Ref("s9"), whole) == b""
    few = X.Profile(max_items=1000)
    _refused(lambda: X.decode(s, X.Ref("s9"), b"", few), "more than 1000 zero-width items")
    few = X.Profile(max_items=0)  # none is refused where each value has octets of its own
    s = X.parse(nested("int x;", 9))
    X.decode(s, X.Ref("s9"), bytes(4 << 9), few)


def test_true_and_false_are_bools_own_and_a_void_member_takes_no_octets():
    """RFC 4506 §4.4 and §4.19: optional data is a union that switches on TRUE and FALSE."""
    s = X.parse("union u switch (bool opted) { case TRUE: int element; case FALSE: void; };")
    assert X.encode(s, X.Ref("u"), (True, 5)).hex() == "0000000100000005"
    assert X.decode(s, X.Ref("u"), bytes(4)) == (False, None)
    s = X.parse("enum e { NO = FALSE, YES = TRUE, MORE = 2 };")
    assert X.encode(s, X.Ref("e"), "YES").hex() == "00000001"
    # what the text defines itself goes first, and no size is told by another than a const
    s = X.parse("enum b { FALSE = 1, TRUE = 0 }; union u switch (b k) { case TRUE: int x; };")
    assert X.encode(s, X.Ref("u"), ("TRUE", 5)).hex() == "0000000000000005"
    assert len(X.parse("const TRUE = 3; typedef int a[TRUE];").types) == 1
    _refused(lambda: X.parse("typedef int a[TRUE];"), "TRUE is none")
    _refused(lambda: X.parse("typedef int TRUE; enum e { A = TRUE };"), "TRUE is none")
    s = X.parse("struct s { void; int a; void; hyper b; }; struct none { void; };")
    assert X.encode(s, X.Ref("s"), {"a": 1, "b": 2}).hex() == "000000010000000000000002"
    assert X.encode(s, X.Ref("none"), {}) == b"" and X.decode(s, X.Ref("none"), b"") == {}


def test_every_read_refusal_is_named():
    s = X.parse(NODE_X + "typedef string str<4>; typedef opaque bin<4>; typedef point *maybe;")
    for t, hexed, fragment in (
        ("str", "00000001 61000001", "padding octets that are not zero"),
        ("str", "00000005 61616161 61000000", "passes the maximum 4"),
        ("str", "00000001 00000000", "a string holding NUL"),
        ("bin", "00000005 61616161 61000000", "passes the maximum 4"),
        ("color", "00000002", "2 is no value of the enum"),
        ("shape", "00000002 00000005", "passes the maximum 4"),
        ("maybe", "00000002", "an optional's flag of 2"),
        ("point", "0000000100", "truncated"),
        ("point", "00000001000000020000", "octets follow the value"),
    ):
        _refused(lambda t=t, h=hexed: X.decode(s, X.Ref(t), bytes.fromhex(h)), fragment)
    flag = X.parse("typedef bool b;")
    _refused(lambda: X.decode(flag, X.Ref("b"), bytes.fromhex("00000002")), "a bool of 2")
    u = X.parse("union u switch (int d) { case 1: int x; };")
    _refused(lambda: X.decode(u, X.Ref("u"), bytes.fromhex("00000003")), "selects no arm")
    _refused(lambda: X.encode(s, X.Ref("str"), b"abcde"), "passes its maximum 4")
    _refused(lambda: X.encode(s, X.Ref("color"), "PINK"), "not an identifier of the enum")
    _refused(
        lambda: X.encode(s, X.Ref("point"), {"x": 1, "y": 2, "z": 3}), "names exactly its members"
    )
    _refused(lambda: X.encode(s, X.Ref("point"), {"x": 1 << 31, "y": 0}), "outside int")
    _refused(lambda: X.encode(s, X.Ref("node"), None), "names exactly its members")
    # RFC 4506 §8: a linked list is decoded without recursing past the profile's depth
    m = X.parse("struct m { int x; m *next; };")
    deep = None
    for i in range(25):  # two levels a node: the struct, then its optional
        deep = {"x": i, "next": deep}
    raw = X.encode(m, X.Ref("m"), deep)
    assert X.decode(m, X.Ref("m"), raw) == deep
    _refused(lambda: X.decode(m, X.Ref("m"), raw, X.Profile(max_depth=20)), "nesting past 20")
    _refused(lambda: X.encode(m, X.Ref("m"), deep, X.Profile(max_depth=20)), "nesting past 20")
    _refused(lambda: X.decode(s, X.Ref("colors" if False else "node"), b""), "truncated")


def _random_node(rng: random.Random) -> dict:
    def point():
        return {"x": rng.randint(-(1 << 31), (1 << 31) - 1), "y": rng.randint(-5, 5)}

    kind = rng.choice([0, 1, 2, 9])
    shape = {
        0: (0, None),
        1: (1, point()),
        2: (2, [point() for _ in range(rng.randint(0, 4))]),
        9: (9, bytes(rng.randrange(256) for _ in range(rng.randint(0, 16)))),
    }[kind]
    return {
        "id": rng.randint(0, (1 << 32) - 1),
        "big": rng.randint(-(1 << 63), (1 << 63) - 1),
        "ubig": rng.randint(0, (1 << 64) - 1),
        "f": struct.unpack(">f", struct.pack(">f", rng.uniform(-1e6, 1e6)))[0],
        "d": rng.uniform(-1e300, 1e300),
        "flag": rng.random() < 0.5,
        "c": rng.choice(["RED", "GREEN", "BLUE"]),
        "fixed4": bytes(rng.randrange(256) for _ in range(4)),
        "var": bytes(rng.randrange(256) for _ in range(rng.randint(0, 16))),
        "name": bytes(rng.randrange(1, 128) for _ in range(rng.randint(0, 16))),
        "fixedarr": [rng.randint(-9, 9) for _ in range(3)],
        "vararr": [rng.randint(-(1 << 31), (1 << 31) - 1) for _ in range(rng.randint(0, 16))],
        "opt": point() if rng.random() < 0.5 else None,
        "s": shape,
        "colors": [rng.choice(["RED", "BLUE"]) for _ in range(rng.randint(0, 5))],
    }


_HARNESS = r"""
#include <stdio.h>
#include <string.h>
#include "node.h"
/* each record: a 4-octet big-endian length, then a `node`; libtirpc decodes it and writes it
   back, length-prefixed, or writes length 0xffffffff when it refuses */
int main(void) {
    static char in[1 << 16], out[1 << 16];
    unsigned char len[4];
    while (fread(len, 1, 4, stdin) == 4) {
        u_int n = (u_int)len[0] << 24 | (u_int)len[1] << 16 | (u_int)len[2] << 8 | len[3];
        XDR xin, xout;
        node v;
        if (n > sizeof in || fread(in, 1, n, stdin) != n) return 2;
        memset(&v, 0, sizeof v);
        xdrmem_create(&xin, in, n, XDR_DECODE);
        xdrmem_create(&xout, out, sizeof out, XDR_ENCODE);
        if (!xdr_node(&xin, &v) || xdr_getpos(&xin) != n || !xdr_node(&xout, &v)) {
            fwrite("\xff\xff\xff\xff", 1, 4, stdout);
        } else {
            u_int m = xdr_getpos(&xout);
            unsigned char ml[4] = {(unsigned char)(m >> 24), (unsigned char)(m >> 16), (unsigned char)(m >> 8), (unsigned char)m};
            fwrite(ml, 1, 4, stdout);
            fwrite(out, 1, m, stdout);
        }
        xdr_free((xdrproc_t)xdr_node, (char *)&v);
    }
    return 0;
}
"""


def _tirpc(records: list) -> list:
    """libtirpc's verdict on each record, through C rpcgen generates from NODE_X: the octets it
    writes back after reading the record as a `node`, or None where it refuses it."""
    d = tempfile.mkdtemp(prefix="xdr-tirpc-")
    try:
        with open(os.path.join(d, "node.x"), "w", newline="\n") as fh:
            fh.write(NODE_X)
        for flag, out in (("-h", "node.h"), ("-c", "node_xdr.c")):
            done = subprocess.run(
                [_RPCGEN, flag, "-o", out, "node.x"], cwd=d, capture_output=True, timeout=60
            )
            assert done.returncode == 0, ("rpcgen", done.stderr.decode(errors="replace"))
        with open(os.path.join(d, "rt.c"), "w", newline="\n") as fh:
            fh.write(_HARNESS)
        exe = os.path.join(d, "rt")
        built = subprocess.run(
            [
                _CC,
                "-std=gnu11",
                "-w",
                "-I",
                _TIRPC_INCLUDE,
                "-I",
                d,
                os.path.join(d, "node_xdr.c"),
                os.path.join(d, "rt.c"),
                "-ltirpc",
                "-o",
                exe,
            ],
            capture_output=True,
            timeout=120,
        )
        assert built.returncode == 0, ("cc", built.stderr.decode(errors="replace"))
        blob = b"".join(struct.pack(">I", len(r)) + r for r in records)
        done = subprocess.run([exe], input=blob, capture_output=True, timeout=300)
        assert done.returncode == 0, done.stderr.decode(errors="replace")
    finally:
        shutil.rmtree(d, ignore_errors=True)
    out, i, verdicts = done.stdout, 0, []
    for _ in records:
        (n,) = struct.unpack(">I", out[i : i + 4])
        verdicts.append(None if n == 0xFFFFFFFF else out[i + 4 : i + 4 + n])
        i += 4 if n == 0xFFFFFFFF else 4 + n
    assert i == len(out)
    return verdicts


def test_libtirpc_reads_what_this_writes_and_this_reads_libtirpcs_both_ways():
    if not _have_tirpc():
        return
    s = X.parse(NODE_X)
    rng = random.Random(4506)
    values = [_random_node(rng) for _ in range(300 if _THOROUGH else 80)]
    encoded = [X.encode(s, X.Ref("node"), v) for v in values]
    for v, e, back in zip(values, encoded, _tirpc(encoded)):
        assert back is not None, ("libtirpc refused", v)
        assert back == e, v  # libtirpc wrote our octets back, octet for octet
        assert X.decode(s, X.Ref("node"), back) == v  # and we read libtirpc's octets to the value


#: Where libtirpc is laxer than this reader, by design: the module's docstring names these six.
LAXER = (
    "padding octets that are not zero",
    "a bool of",
    "an optional's flag of",
    "is no value of the enum",
    "a string holding NUL",
    f"passes the maximum {X.MAX_UNBOUNDED}",
)


def test_where_libtirpc_and_this_reader_disagree_is_declared():
    """Mutated octets to both readers. This reader accepts only what libtirpc accepts and writes
    back unchanged; where libtirpc accepts what this reader refuses, the refusal is a declared
    laxity of libtirpc's, never a defect of either."""
    if not _have_tirpc():
        return
    s = X.parse(NODE_X)
    rng = random.Random(1014)
    records = []
    for _ in range(1500 if _THOROUGH else 500):
        raw = bytearray(X.encode(s, X.Ref("node"), _random_node(rng)))
        for _ in range(rng.randint(1, 2)):
            k = rng.randrange(len(raw))
            raw[k] = rng.choice([0, 1, 2, 0xFF, rng.randrange(256)])
        records.append(bytes(raw))
    seen = {"both": 0, "neither": 0}
    for raw, theirs in zip(records, _tirpc(records)):
        try:
            X.decode(s, X.Ref("node"), raw)
        except X.XdrError as exc:
            if theirs is None:
                seen["neither"] += 1
                continue
            reason = next((f for f in LAXER if f in str(exc)), None)
            assert reason is not None, (
                "libtirpc accepts what this refuses, undeclared",
                str(exc),
                raw.hex(),
            )
            seen[reason] = seen.get(reason, 0) + 1
        else:
            assert theirs == raw, ("this accepts what libtirpc refuses or rewrites", raw.hex())
            seen["both"] += 1
    # anti-vacuity: each verdict, and most of the declared laxities, actually occurred
    assert seen["both"] > 50 and seen["neither"] > 50, seen
    assert sum(1 for f in LAXER if seen.get(f)) >= 4, seen


def test_the_reader_is_total_on_mutations():
    s = X.parse(NODE_X)
    rng = random.Random(1832)
    for _ in range(300 if _THOROUGH else 120):
        raw = bytearray(X.encode(s, X.Ref("node"), _random_node(rng)))
        for _ in range(rng.randint(1, 3)):
            k = rng.randrange(len(raw))
            raw[k] = rng.randrange(256)
        if rng.random() < 0.3:
            del raw[rng.randrange(len(raw)) :]
        try:
            X.decode(s, X.Ref("node"), bytes(raw))
        except X.XdrError:
            pass

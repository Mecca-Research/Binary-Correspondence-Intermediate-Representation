"""N3: X.692 encoding object sets compiled to C by `cgen_ecn`, held to `ecn_user.encode_with_user`.

`bcir/asn1/cgen_ecn.py` writes one C function per encoding object a PDU's class reaches, over the runtime
`runtime/c/bcir_ecn.c` (the oracle's `BitWriter`, value model, clause 24's transforms and the leaf encoders). The
native port audit's N3 row asks for octet parity with `ecn_user` over the ECN corpus, `BCIR-FrameHeader.ecn` among it;
this is that gate, refusal for refusal as well as octet for octet:

- **The ECN suite's own encodings.** Every `encode_with_user` call the oracle's ECN tests make (they pin the octets
  each clause gives), each encoding compiled once and run on the value the test gave and on values varied from it.
- **Generated encodings** (`ecn_fixtures`): every leaf object and structure, every property group and determination,
  auxiliary fields where their determinants read them, identification handles, contained types under their own object
  sets, the composite transforms of strings -- and values drawn to fit and not to fit.
- **The runtime's own refusals**: an output buffer or a scratch arena too small, a NULL value, objects nested past
  BCIR_ECN_MAX_DEPTH (where the oracle meets Python's stack), and a refusal the oracle makes only when `write` reaches
  it, generated where it is reached rather than refused at generation.

The declared boundary is `bcir_ecn.h`'s: an integer past 64 bits is BCIR_ECN_RANGE, never compared. Under
BCIR_THOROUGH=1 with a clang, the generated encodings also run under ASan and UBSan. Skips cleanly where no C
compiler is visible (the quick tier hides the host's) or outside a source checkout.
"""

from __future__ import annotations

import atexit
import importlib
import os
import random
import shutil
import subprocess
import tempfile

from bcir.asn1 import cgen_ecn
from bcir.asn1 import ecn_user as U
from bcir.asn1.ecn_transform import Composite

_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", ".."))
_C = os.path.join(_ROOT, "runtime", "c")
_CC = __import__("bcir.toolchain", fromlist=["host_c_compiler"]).host_c_compiler()
_FLAGS = ("-std=c11", "-O1", "-Wall", "-Wextra", "-Werror")

_OK, _REFUSED, _CAPACITY, _SCRATCH, _DEPTH, _RANGE, _ARG = range(7)

#: The driver the generated encoders run through: each stdin line names an encoder and a value,
#:
#:     <encoder> <output octets> <scratch octets> <value>
#:
#: a value written prefix-first -- `N` None, `T`/`F` a bool, `I<decimal>` an int, `R` an int past 64 bits, `S<hex>`
#: a str (its UTF-8; `S-` empty), `B<hex>` bytes (`B-`), `L<n>` a list of n values, `D<n>` a dict of n key-value
#: pairs, `C<unit>:<n>` a Composite of n elements -- and each answer is `<status> <reason> <octets in hex, or ->`. A
#: value past 64 bits is answered BCIR_ECN_RANGE without encoding (the declared boundary). Hosted: the driver
#: allocates; the encoders do not.
_DRIVER = r"""#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "bcir_ecn.h"

typedef bcir_ecn_status (*test_ecn_encoder)(const bcir_ecn_value *value, uint8_t *out, size_t cap, size_t *out_len,
                                            void *scratch, size_t scratch_cap, uint32_t *reason);
extern const test_ecn_encoder test_ecn_encoders[];
extern const size_t test_ecn_count;

static void *must(void *p) {
  if (!p) {
    fprintf(stderr, "test_ecn: out of memory\n");
    exit(2);
  }
  return p;
}

typedef struct cursor {
  const char *p;
  int ranged; /* a value past 64 bits was read */
  int bad;
} cursor;

static void skip(cursor *c) {
  while (*c->p == ' ') c->p++;
}

static int hexval(char ch) {
  if (ch >= '0' && ch <= '9') return ch - '0';
  if (ch >= 'a' && ch <= 'f') return ch - 'a' + 10;
  return -1;
}

static size_t read_count(cursor *c) {
  size_t n = 0;
  while (*c->p >= '0' && *c->p <= '9') n = n * 10u + (size_t)(*c->p++ - '0');
  return n;
}

/* the octets of a `S`/`B` hex run */
static uint8_t *read_hex(cursor *c, size_t *n) {
  *n = 0;
  if (*c->p == '-') {
    c->p++;
    return NULL;
  }
  const char *start = c->p;
  while (hexval(*c->p) >= 0) c->p++;
  size_t digits = (size_t)(c->p - start);
  if (digits % 2u) {
    c->bad = 1;
    return NULL;
  }
  uint8_t *out = (uint8_t *)must(malloc(digits / 2u + 1u));
  for (size_t k = 0; k < digits / 2u; ++k) out[k] = (uint8_t)(hexval(start[2 * k]) * 16 + hexval(start[2 * k + 1]));
  *n = digits / 2u;
  return out;
}

static void read_value(cursor *c, bcir_ecn_value *v);

static void read_values(cursor *c, size_t n, bcir_ecn_value **out) {
  *out = (bcir_ecn_value *)must(calloc(n ? n : 1u, sizeof(bcir_ecn_value)));
  for (size_t k = 0; k < n && !c->bad; ++k) read_value(c, &(*out)[k]);
}

static void read_value(cursor *c, bcir_ecn_value *v) {
  memset(v, 0, sizeof *v);
  skip(c);
  char tag = *c->p ? *c->p++ : 0;
  switch (tag) {
    case 'N': v->kind = BCIR_ECN_V_NONE; return;
    case 'T':
    case 'F':
      v->kind = BCIR_ECN_V_BOOL;
      v->i = tag == 'T';
      return;
    case 'R':
      c->ranged = 1;
      v->kind = BCIR_ECN_V_INT;
      return;
    case 'I': {
      int neg = *c->p == '-';
      if (neg) c->p++;
      uint64_t mag = 0;
      while (*c->p >= '0' && *c->p <= '9') mag = mag * 10u + (uint64_t)(*c->p++ - '0');
      v->kind = BCIR_ECN_V_INT;
      v->i = neg ? (int64_t)(0u - mag) : (int64_t)mag;
      return;
    }
    case 'S': {
      size_t n;
      uint8_t *octets = read_hex(c, &n);
      uint32_t *cps = (uint32_t *)must(calloc(n ? n : 1u, sizeof(uint32_t)));
      size_t at = 0, k = 0;
      while (k < n) { /* UTF-8 (surrogates passed through, as `surrogatepass` wrote them) */
        uint32_t ch = octets[k++];
        int more = ch >= 0xF0 ? 3 : ch >= 0xE0 ? 2 : ch >= 0xC0 ? 1 : 0;
        if (more) ch &= 0x3Fu >> more;
        while (more-- > 0 && k < n) ch = (ch << 6) | (octets[k++] & 0x3Fu);
        cps[at++] = ch;
      }
      free(octets);
      v->kind = BCIR_ECN_V_STR;
      v->str = cps;
      v->n = at;
      return;
    }
    case 'B': {
      size_t n;
      v->kind = BCIR_ECN_V_BYTES;
      v->bytes = read_hex(c, &n);
      v->n = n;
      return;
    }
    case 'L': {
      bcir_ecn_value *items;
      v->kind = BCIR_ECN_V_LIST;
      v->n = read_count(c);
      read_values(c, v->n, &items);
      v->items = items;
      return;
    }
    case 'D': {
      v->kind = BCIR_ECN_V_DICT;
      v->n = read_count(c);
      bcir_ecn_value *keys = (bcir_ecn_value *)must(calloc(v->n ? v->n : 1u, sizeof(bcir_ecn_value)));
      bcir_ecn_value *items = (bcir_ecn_value *)must(calloc(v->n ? v->n : 1u, sizeof(bcir_ecn_value)));
      for (size_t k = 0; k < v->n && !c->bad; ++k) {
        read_value(c, &keys[k]);
        read_value(c, &items[k]);
      }
      v->keys = keys;
      v->items = items;
      return;
    }
    case 'C': {
      bcir_ecn_value *items;
      v->kind = BCIR_ECN_V_COMPOSITE;
      v->unit = (uint32_t)read_count(c);
      if (*c->p++ != ':') c->bad = 1;
      v->n = read_count(c);
      read_values(c, v->n, &items);
      v->items = items;
      return;
    }
    default: c->bad = 1;
  }
}

static void release(const bcir_ecn_value *v) {
  if (v->kind == BCIR_ECN_V_LIST || v->kind == BCIR_ECN_V_COMPOSITE || v->kind == BCIR_ECN_V_DICT) {
    for (size_t k = 0; k < v->n; ++k) {
      release(&v->items[k]);
      if (v->keys) release(&v->keys[k]);
    }
    free((void *)v->items);
    free((void *)v->keys);
  } else if (v->kind == BCIR_ECN_V_STR) {
    free((void *)v->str);
  } else if (v->kind == BCIR_ECN_V_BYTES) {
    free((void *)v->bytes);
  }
}

/* one line, however long */
static char *read_line(FILE *in) {
  size_t cap = 4096, len = 0;
  char *buf = (char *)must(malloc(cap));
  int ch;
  while ((ch = fgetc(in)) != EOF && ch != '\n') {
    if (len + 2 >= cap) buf = (char *)must(realloc(buf, cap *= 2u));
    if (ch != '\r') buf[len++] = (char)ch;
  }
  if (ch == EOF && len == 0) {
    free(buf);
    return NULL;
  }
  buf[len] = 0;
  return buf;
}

int main(void) {
  char *line;
  while ((line = read_line(stdin)) != NULL) {
    cursor c = {line, 0, 0};
    size_t index = read_count(&c);
    skip(&c);
    size_t cap = read_count(&c);
    skip(&c);
    size_t scratch_cap = read_count(&c);
    bcir_ecn_value value;
    read_value(&c, &value);
    if (c.bad || index >= test_ecn_count) {
      fprintf(stderr, "test_ecn: a malformed case: %.200s\n", line);
      return 2;
    }
    if (c.ranged) {
      printf("%d 0 -\n", (int)BCIR_ECN_RANGE);
    } else {
      uint8_t *out = (uint8_t *)must(malloc(cap ? cap : 1u));
      void *scratch = must(malloc(scratch_cap ? scratch_cap : 1u));
      size_t len = 0;
      uint32_t reason = 0;
      bcir_ecn_status s = test_ecn_encoders[index](&value, out, cap, &len, scratch, scratch_cap, &reason);
      printf("%d %u ", (int)s, (unsigned)reason);
      if (s == BCIR_ECN_OK && len) {
        for (size_t k = 0; k < len; ++k) printf("%02x", out[k]);
        printf("\n");
      } else {
        printf("-\n");
      }
      free(out);
      free(scratch);
    }
    release(&value);
    free(line);
  }
  return 0;
}
"""

#: The ECN suite's modules: their tests are the oracle's pins of what each clause encodes.
_SUITE = (
    "test_asn1_ecn", "test_asn1_ecn_constructors", "test_asn1_ecn_containers", "test_asn1_ecn_encode",
    "test_asn1_ecn_law_parity", "test_asn1_ecn_link", "test_asn1_ecn_mapping", "test_asn1_ecn_param",
    "test_asn1_ecn_repetition", "test_asn1_ecn_syntax", "test_asn1_ecn_transform", "test_asn1_ecn_user",
)  # fmt: skip


def _usable() -> bool:
    from bcir.tests.run_all import _is_source_checkout

    return _CC is not None and _is_source_checkout()


# --- the corpus -----------------------------------------------------------------------------------------------------


def _suite_encodings() -> list[tuple]:
    """Every `encode_with_user(objects, cls, value, outer=...)` the ECN suite makes, by encoding:
    `[(objects, cls, outer, [value, ...]), ...]`. The suite's tests run with the oracle's own function, recorded."""
    calls: list[tuple] = []
    original = U.encode_with_user

    def recording(objects, cls, value, *, outer=None):
        calls.append((objects, cls, value, outer))
        return original(objects, cls, value, outer=outer)

    patched = []
    U.encode_with_user = recording
    try:
        for name in _SUITE:
            module = importlib.import_module(f"bcir.tests.{name}")
            if getattr(module, "encode_with_user", None) is original:
                module.encode_with_user = recording
                patched.append(module)
            for test in sorted(n for n in dir(module) if n.startswith("test_")):
                try:
                    getattr(module, test)()
                except Exception:  # noqa: BLE001 -- the suite's own verdicts are its own gate's; only its calls matter
                    pass
    finally:
        U.encode_with_user = original
        for module in patched:
            module.encode_with_user = original
    groups: dict = {}
    for objects, cls, value, outer in calls:
        key = (id(objects), cls if isinstance(cls, str) else id(cls), id(outer))
        groups.setdefault(key, (objects, cls, outer, []))[3].append(value)
    return list(groups.values())


def _frame_header() -> tuple:
    from bcir.asn1 import ecn_syntax

    module = ecn_syntax.frame_header_module()
    value = {"version": 5, "urgent": True, "payloadOctets": 40}
    return module.object_set(), "#Frame-header", module.outer(), [value]


def _varied(value, rng: random.Random):
    """A value of the same shape: numbers moved, flags flipped, components dropped or emptied, lists cut or grown."""
    if isinstance(value, bool):
        return not value if rng.random() < 0.5 else value
    if isinstance(value, int):
        return rng.choice(
            [
                value,
                value + 1,
                value - 1,
                0,
                -value,
                value * 2,
                rng.randint(-9, 70),
                rng.randint(0, 1 << 20),
            ]
        )
    if isinstance(value, dict):
        out = {k: (_varied(x, rng) if rng.random() < 0.6 else x) for k, x in value.items()}
        r = rng.random()
        if out and r < 0.1:
            out.pop(rng.choice(list(out)))
        elif out and r < 0.2:
            out[rng.choice(list(out))] = None
        return out
    if isinstance(value, (list, tuple)):
        out = [_varied(x, rng) if rng.random() < 0.5 else x for x in value]
        r = rng.random()
        if out and r < 0.15:
            out.pop()
        elif out and r < 0.3:
            out.append(out[rng.randrange(len(out))])
        elif r < 0.35:
            out = []
        return tuple(out) if isinstance(value, tuple) else out
    if isinstance(value, (str, bytes)):
        r = rng.random()
        if value and r < 0.3:
            return value[:-1]
        if value and r < 0.6:
            return value + value[rng.randrange(len(value)) : rng.randrange(len(value)) + 1]
        return value
    if isinstance(value, Composite):
        return Composite(tuple(_varied(list(value.elements), rng)), value.kind, value.unit)
    return value


# --- the driver -----------------------------------------------------------------------------------------------------


def _text(value) -> str:
    """`_DRIVER`'s spelling of a value."""
    if value is None:
        return "N"
    if value is True or value is False:
        return "T" if value else "F"
    if isinstance(value, int):
        return f"I{value}" if -(1 << 63) <= value < (1 << 63) else "R"
    if isinstance(value, str):
        return "S" + (value.encode("utf-8", "surrogatepass").hex() or "-")
    if isinstance(value, (bytes, bytearray)):
        return "B" + (bytes(value).hex() or "-")
    if isinstance(value, (list, tuple)):
        return f"L{len(value)} " + " ".join(_text(x) for x in value)
    if isinstance(value, dict):
        return f"D{len(value)} " + " ".join(_text(k) + " " + _text(x) for k, x in value.items())
    if isinstance(value, Composite):
        return f"C{value.unit}:{len(value.elements)} " + " ".join(_text(x) for x in value.elements)
    raise TypeError(f"no driver spelling for {type(value).__name__}")


def _build(encodings: list[tuple], *, flags: tuple = (), cc: str | None = None) -> str:
    """The driver linked with one generated encoder per encoding (`e<k>_encode`)."""
    home = tempfile.mkdtemp(prefix="bcir-cgen-ecn-")
    atexit.register(shutil.rmtree, home, True)
    sources = [
        cgen_ecn.generate(objects, cls, outer=outer, prefix=f"e{k}")
        for k, (objects, cls, outer, _) in enumerate(encodings)
    ]
    table = (
        "\n".join(sources)
        + "\ntypedef bcir_ecn_status (*test_ecn_encoder)(const bcir_ecn_value *, uint8_t *, size_t, size_t *, void *,"
        " size_t, uint32_t *);\n"
        + "extern const test_ecn_encoder test_ecn_encoders[];\nextern const size_t test_ecn_count;\n"
        + "const test_ecn_encoder test_ecn_encoders[] = {"
        + ", ".join(f"e{k}_encode" for k in range(len(sources)))
        + "};\n"
        + f"const size_t test_ecn_count = {len(sources)};\n"
    )
    generated = os.path.join(home, "test_ecn_table.c")
    with open(generated, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(table)
    driver = os.path.join(home, "driver.c")
    with open(driver, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(_DRIVER)
    exe = os.path.join(home, "ecn_driver" + (".exe" if os.name == "nt" else ""))
    runtime = os.path.join(_C, "bcir_ecn.c")
    argv = [cc or _CC, *_FLAGS, *flags, "-I", _C, runtime, driver, generated, "-o", exe]
    built = subprocess.run(argv, capture_output=True, text=True, timeout=1800)
    assert built.returncode == 0, f"the generated encoders did not build:\n{built.stderr[-4000:]}"
    return exe


def _run(exe: str, lines: list[str]) -> list[tuple[int, int, bytes]]:
    env = dict(os.environ, ASAN_OPTIONS="detect_leaks=0")
    done = subprocess.run(
        [exe], input="\n".join(lines) + "\n", capture_output=True, text=True, timeout=1800, env=env
    )
    assert done.returncode == 0, done.stderr[-3000:]
    out = []
    for line in done.stdout.splitlines():
        status, reason, octets = line.split(" ")
        out.append((int(status), int(reason), b"" if octets == "-" else bytes.fromhex(octets)))
    assert len(out) == len(lines), (len(out), len(lines))
    return out


def _oracle(objects, cls, outer, value):
    try:
        return U.encode_with_user(objects, cls, value, outer=outer)
    except Exception:  # noqa: BLE001 -- the oracle raising anything is a refusal the encoder must make too
        return None


def _parity(encodings: list[tuple], *, flags: tuple = (), cc: str | None = None) -> dict[str, int]:
    """Every value of every encoding: the generated encoder's octets are the oracle's, or both refuse."""
    exe = _build(encodings, flags=flags, cc=cc)
    lines, wants = [], []
    for k, (objects, cls, outer, values) in enumerate(encodings):
        for value in values:
            lines.append(f"{k} 65536 4194304 {_text(value)}")
            wants.append((k, value, _oracle(objects, cls, outer, value)))
    seen = {"encoded": 0, "refused": 0, "past 64 bits": 0}
    for (k, value, want), (status, reason, octets) in zip(wants, _run(exe, lines)):
        if status == _RANGE:  # the declared boundary
            seen["past 64 bits"] += 1
            continue
        if want is None and status == _REFUSED:
            seen["refused"] += 1
            continue
        if want is not None and status == _OK and octets == want:
            seen["encoded"] += 1
            continue
        raise AssertionError(
            f"encoding {k}: the generated encoder gave status {status} (reason {reason}) {octets.hex()!r}, the oracle "
            f"{'refused' if want is None else want.hex()!r}, for {str(value)[:400]}"
        )
    return seen


# --- the tests ------------------------------------------------------------------------------------------------------


def test_the_generated_encoders_are_the_oracles_over_the_ecn_suite():
    if not _usable():
        return
    encodings = _suite_encodings() + [_frame_header()]
    assert len(encodings) >= 80, len(encodings)
    rng = random.Random(3)
    varied = [
        (o, c, out, values + [_varied(v, rng) for v in values for _ in range(12)])
        for o, c, out, values in encodings
    ]
    seen = _parity(varied)
    assert seen["encoded"] >= 700 and seen["refused"] >= 300, seen
    assert seen["past 64 bits"] * 50 < seen["encoded"] + seen["refused"], seen


def test_the_frame_header_module_compiles_to_its_octets():
    """`BCIR-FrameHeader.ecn`, the section 6 gate's workload: {version 5, urgent TRUE, payloadOctets 40} is 0xAA 0x00,
    the length scaled to 4-octet units and sent first, the flag active low, two reserved bits, #OUTER's padding."""
    if not _usable():
        return
    objects, cls, outer, _ = _frame_header()
    values = [
        {"version": v, "urgent": u, "payloadOctets": p}
        for v in (0, 5, 7, 8)
        for u in (True, False)
        for p in (0, 40, 60, 61, 64)
    ]
    exe = _build([(objects, cls, outer, values)])
    got = _run(exe, [f"0 64 65536 {_text(v)}" for v in values])
    assert got[values.index({"version": 5, "urgent": True, "payloadOctets": 40})][2] == bytes(
        (0xAA, 0x00)
    )
    for value, (status, _reason, octets) in zip(values, got):
        want = _oracle(objects, cls, outer, value)
        assert (status, octets) == ((_OK, want) if want is not None else (_REFUSED, b"")), (
            value,
            status,
            octets,
            want,
        )


def test_the_generated_encoders_are_the_oracles_over_generated_encodings():
    if not _usable():
        return
    from bcir.tests import ecn_fixtures

    seen = _parity(ecn_fixtures.encodings(250, seed=1))
    assert seen["encoded"] >= 300 and seen["refused"] >= 600, seen


def test_a_refusal_that_depends_on_no_value_is_made_where_the_oracle_reaches_it():
    """An object with no `write`, or an `IntSelector` whose conditions none hold, refuses only where it is written: an
    absent optional never reaches it, so that value encodes on both rails."""
    if not _usable():
        return
    from bcir.asn1.ecn_props import IntegerBounds, OptionalityDetermination, RangeCondition

    lost = U.IntSelector(
        encodings=(
            U.ConditionalIntSpec(
                spec=U.IntSpec(width=4),
                conditions=((RangeCondition.BOUNDED_WITH_NEGATIVES, None, None),),
            ),
        ),
        bounds=IntegerBounds(0, 9),
    )
    bare = U.ConditionalIntSpec(
        spec=U.IntSpec(width=4)
    )  # a property object, not an encoding: no `write`
    encodings = []
    for inner in (lost, bare):
        spec = U.ConcatenationSpec(
            fields={
                "p": U.AuxIntSpec(width=8),
                "x": U.OptionalSpec(
                    component=inner,
                    presence=U.Optionality(OptionalityDetermination.FIELD_TO_BE_SET, "p"),
                ),
            },
            order=("p", "x"),
        )
        objects = {"#Pdu": U.UserEncodingObject("#Pdu", spec)}
        encodings.append((objects, "#Pdu", None, [{"x": None}, {"x": 3}, {}]))
    seen = _parity(encodings)  # absent (None, or no key at all) encodes; present refuses
    assert seen == {"encoded": 4, "refused": 2, "past 64 bits": 0}, seen


def _nest(depth: int) -> tuple:
    """`depth` concatenations, each the one field of the next, around one #INT."""
    spec = U.IntSpec(width=8)
    value = 7
    for _ in range(depth - 1):
        spec = U.ConcatenationSpec(fields={"in": spec})
        value = {"in": value}
    return {"#Pdu": U.UserEncodingObject("#Pdu", spec)}, "#Pdu", None, [value]


def test_the_runtime_refuses_what_it_cannot_hold():
    """A buffer or a scratch too small is its own status, never a short encoding. Objects nested past
    BCIR_ECN_MAX_DEPTH are DEPTH: a bound of the runtime's own, below the oracle's (Python's stack), declared where it
    falls -- within it the two agree, past it the oracle still encodes. A container holding itself is refused by both
    as a container opened twice, before either bound."""
    if not _usable():
        return
    frame = _frame_header()
    value = {"version": 5, "urgent": True, "payloadOctets": 40}
    within, past = _nest(64), _nest(65)
    looped = (
        {
            "#Self": U.UserEncodingObject(
                "#Self", U.ContainerSpec(contained_class="#Self", name="box")
            )
        },
        "#Self",
        None,
        [1],
    )
    exe = _build([frame, within, past, looped])
    got = _run(exe, [f"0 1 65536 {_text(value)}", f"0 2 64 {_text(value)}", f"1 64 1048576 {_text(within[3][0])}",
                     f"2 64 1048576 {_text(past[3][0])}", "3 64 1048576 I1"])  # fmt: skip
    assert [status for status, _, _ in got] == [_CAPACITY, _SCRATCH, _OK, _DEPTH, _REFUSED], got
    assert got[2][2] == _oracle(*within[:3], within[3][0]) == bytes((7,))
    assert _oracle(*past[:3], past[3][0]) == bytes((7,))  # the oracle's bound is deeper
    assert _oracle(*looped[:3], 1) is None


def test_the_runtime_contracts_hold():
    """`runtime/c/test_ecn.c`, the runtime's own contracts, as the C gate's `ecn` section runs them."""
    if not _usable():
        return
    home = tempfile.mkdtemp(prefix="bcir-ecn-contracts-")
    atexit.register(shutil.rmtree, home, True)
    exe = os.path.join(home, "test_ecn" + (".exe" if os.name == "nt" else ""))
    sources = [os.path.join(_C, "test_ecn.c"), os.path.join(_C, "bcir_ecn.c")]
    built = subprocess.run(
        [_CC, *_FLAGS, "-I", _C, *sources, "-o", exe], capture_output=True, text=True, timeout=600
    )
    assert built.returncode == 0, built.stderr[-3000:]
    ran = subprocess.run([exe], capture_output=True, text=True, timeout=600)
    assert ran.returncode == 0 and ran.stdout.strip() == "test_ecn: OK", (
        ran.stdout[-2000:] + ran.stderr[-2000:]
    )


def test_generation_is_deterministic():
    from bcir.tests import ecn_fixtures

    for objects, cls, outer, _ in ecn_fixtures.encodings(20, seed=4) + [_frame_header()]:
        first = cgen_ecn.generate(objects, cls, outer=outer, prefix="d")
        assert cgen_ecn.generate(objects, cls, outer=outer, prefix="d") == first


def _sanitizing_compiler(flags: tuple) -> str | None:
    """A clang that builds and runs a program under `flags`, or None."""
    llvm_bin = os.environ.get(
        "LLVM_BIN", ""
    )  # the toolchain check_latest.sh exports: LLVM 23's clang first
    names = ([os.path.join(llvm_bin, "clang")] if llvm_bin else []) + [shutil.which("clang")]
    env = dict(os.environ, ASAN_OPTIONS="detect_leaks=0")
    with tempfile.TemporaryDirectory() as tmp:
        source, exe = os.path.join(tmp, "probe.c"), os.path.join(tmp, "probe")
        with open(source, "w", encoding="utf-8") as fh:
            fh.write("int main(void) { return 0; }\n")
        for cc in dict.fromkeys(n for n in names if n and os.path.exists(n)):
            try:
                if (
                    subprocess.run(
                        [cc, *flags, source, "-o", exe], capture_output=True, timeout=120
                    ).returncode
                    == 0
                ):
                    if (
                        subprocess.run([exe], capture_output=True, timeout=60, env=env).returncode
                        == 0
                    ):
                        return cc
            except (OSError, subprocess.TimeoutExpired):
                continue
    return None


def test_the_generated_encoders_hold_under_the_sanitizers():
    """ASan and UBSan over the generated encodings, when the thorough tier runs the C twins."""
    if os.environ.get("BCIR_THOROUGH") != "1" or not _usable():
        return
    flags = (
        "-g",
        "-fsanitize=address,undefined",
        "-fno-sanitize-recover=all",
        "-fno-omit-frame-pointer",
    )
    cc = _sanitizing_compiler(flags)
    if (
        cc is None
    ):  # no clang here with the sanitizers' runtimes: the C-runtime job's gate runs them
        return
    from bcir.tests import ecn_fixtures

    seen = _parity(ecn_fixtures.encodings(150, seed=7) + [_frame_header()], flags=flags, cc=cc)
    assert seen["encoded"] >= 150, seen

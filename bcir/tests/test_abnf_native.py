"""IF-12, ABNF-8: generated C recognition through BCIR-GEN's C rail
(docs/BCIR_INTERFACE_PHASE_ROADMAP.md §3.1; `bcir/frontends/abnf/native.py`).

* **The plan** -- a regular root becomes BCIR-GEN token rules: the root's language and its
  non-empty viable prefixes. Over BCIR-GEN's Python scanner the plan gives ABNF-3's verdict and
  offset on every string up to a length, for random regular grammars (the prefix closure is
  syntactic, so this is its witness).
* **The C rail** -- the generated C (`bcir.gen.cemit`, never hand-written; the entry point
  `<prefix>_abnf_recognize` over the generated scanner) equals the Python plan and ABNF-3's chart
  on every verdict and offset. That holds over the vendored corpus's regular roots, the worked
  `READ` grammar and random regular grammars, on sampled words, their mutations and split
  windows; the build is warning-free C11, and ASan and UBSan join it in the thorough tier.
* **Refusals** -- a root whose closure recurses, an unbound prose value and a repeat past
  BCIR-GEN's bound are refused at generation, by name.

`tools/testing/faults/abnf-native.json` breaks each of these.
"""

from __future__ import annotations

import os
import random
import shutil
import struct
import subprocess
import tempfile

from bcir.frontends.abnf import corpus as C
from bcir.frontends.abnf import grammar as G
from bcir.frontends.abnf import native as N
from bcir.frontends.abnf import recognize as RC
from bcir.gen.lexer import Status
from bcir.tests import abnf_oracles as O
from bcir.toolchain import build_units, host_c_compiler

_THOROUGH = os.environ.get("BCIR_THOROUGH") == "1"
#: what `check_tests.py --require` asks of this module (tools/testing/faults/abnf-native.json)
_CC = host_c_compiler()
_RUNTIME = os.path.join(os.path.dirname(__file__), "..", "..", "runtime", "c")

_REQUEST = 'request = "READ" SP id SP ch CRLF\nid = 1*5DIGIT\nch = 1*3DIGIT\n'
#: A random grammar's automaton budget: one past it is refused by name (GL16), and quickly.
_SMALL = {"nfa_states": 20000, "dfa_states": 2000}

#: The vendored corpus's regular roots ABNF-8 compiles: (source, root, encoding).
_CORPUS_ROOTS = (
    ("rfc9112", "chunked-body", "octet"),
    ("rfc9112", "status-line", "octet"),
    ("rfc9112", "Transfer-Encoding", "octet"),
    ("rfc9110", "Content-Type", "octet"),
    ("rfc9110", "quoted-string", "octet"),
    ("rfc7468", "stricttextualmsg", "octet"),
    ("rfc8259", "number", "utf-8"),
    ("rfc8259", "string", "utf-8"),
    ("rfc7405", "char-val", "octet"),
)

_HARNESS = r"""
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
int PFX_abnf_recognize(const uint8_t *, size_t, const size_t *, size_t, uint64_t *, int *);
static int rd(uint32_t *v) {
    unsigned char b[4];
    if (fread(b, 1, 4, stdin) != 4) return 0;
    *v = (uint32_t)b[0] | (uint32_t)b[1] << 8 | (uint32_t)b[2] << 16 | (uint32_t)b[3] << 24;
    return 1;
}
int main(void) {
    uint32_t n, nc, i, c;
    while (rd(&n)) {
        uint8_t *d = malloc(n ? n : 1);
        size_t *cuts;
        uint64_t off;
        int tr, st;
        if (!d || fread(d, 1, n, stdin) != n || !rd(&nc)) return 2;
        cuts = malloc(sizeof(size_t) * (nc ? nc : 1));
        if (!cuts) return 2;
        for (i = 0; i < nc; i++) {
            if (!rd(&c)) return 2;
            cuts[i] = c;
        }
        st = PFX_abnf_recognize(d, n, cuts, nc, &off, &tr);
        printf("%d %llu %d\n", st, (unsigned long long)off, tr);
        free(d);
        free(cuts);
    }
    return 0;
}
"""


def _earley(compiled: RC.Compiled, data: bytes) -> tuple:
    r = compiled.recognize(data)
    status = Status.COMPLETE if r.accepted else r.status
    return (int(status), r.offset if not r.accepted else 0, int(r.reason == "truncated"))


def _reference(plan: N.Plan, data: bytes, cuts=()) -> tuple:
    status, offset, reason = N.recognize_reference(plan, data, cuts)
    return (int(status), offset, int(reason == "truncated"))


def _inputs(g: G.Grammar, root: str, rng: random.Random, n: int, utf8: bool) -> list:
    words = []
    while len(words) < n:
        w = O.sample(g, root, rng, longest=400, utf8=utf8)
        if w is not None:
            words.append(w)
    alphabet = bytes(sorted(set(b"".join(words)) | set(b"\r\n \t\x00\xff")))
    out = list(words)
    for w in words:
        out.append(O.mutate(w, rng, alphabet))
        out.append(w[: rng.randrange(len(w) + 1)])
    return out + [b""]


def _cuts(data: bytes, rng: random.Random) -> list:
    if len(data) < 2:
        return []
    return sorted(rng.sample(range(1, len(data)), min(3, len(data) - 1)))


class _Built:
    def __init__(self, plan: N.Plan, prefix: str, flags=(), cc=None):
        self.dir = tempfile.mkdtemp(prefix="abnf-native-")
        files = N.emit(plan, prefix)
        for name, text in files.items():
            with open(os.path.join(self.dir, name), "w", encoding="ascii", newline="\n") as fh:
                fh.write(text)
        with open(os.path.join(self.dir, "harness.c"), "w", encoding="ascii", newline="\n") as fh:
            fh.write(_HARNESS.replace("PFX", prefix))
        self.exe = os.path.join(self.dir, "harness")
        build_units(
            [
                cc or _CC,
                "-std=c11",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-pedantic",
                "-O1",
                *flags,
                "-I",
                self.dir,
                "-I",
                os.path.abspath(_RUNTIME),
                os.path.join(self.dir, f"{prefix}.c"),
                os.path.join(self.dir, f"{prefix}_abnf.c"),
                os.path.join(self.dir, "harness.c"),
                "-o",
                self.exe,
            ],
            f"ABNF-8 {prefix}",
            timeout=300,
        )

    def run(self, cases) -> list:
        blob = b"".join(
            struct.pack("<I", len(d))
            + d
            + struct.pack("<I", len(cuts))
            + b"".join(struct.pack("<I", c) for c in cuts)
            for d, cuts in cases
        )
        done = subprocess.run([self.exe], input=blob, capture_output=True, timeout=300)
        assert done.returncode == 0, done.stderr[-2000:]
        return [tuple(int(x) for x in line.split()) for line in done.stdout.decode().splitlines()]

    def close(self):
        shutil.rmtree(self.dir, ignore_errors=True)


def _three_rails(
    g: G.Grammar, root: str, encoding: str, prefix: str, rng, n: int, flags=(), cc=None
):
    plan = N.Plan(g, root, encoding=encoding, budget=_SMALL if root == "r0" else None)
    compiled = RC.Compiled(g, root, encoding)
    inputs = _inputs(g, root, rng, n, encoding == "utf-8")
    cases = [(d, _cuts(d, rng)) for d in inputs]
    built = _Built(plan, prefix, flags, cc or _CC)
    try:
        got = built.run(cases)
    finally:
        built.close()
    assert len(got) == len(cases)
    accepted = 0
    for (d, cuts), c_out in zip(cases, got):
        want = _earley(compiled, d)
        assert _reference(plan, d) == want, (root, d, _reference(plan, d), want)
        assert _reference(plan, d, cuts) == want, (root, d, cuts)
        assert c_out == want, (root, d, cuts, c_out, want)
        accepted += want[0] == int(Status.COMPLETE)
    assert 0 < accepted < len(cases), (root, accepted, len(cases))  # neither side vacuous
    return len(cases)


# --- the plan, without a compiler -----------------------------------------------------------------


def test_the_plan_gives_abnf_3s_verdict_and_offset_on_every_short_string():
    rng = random.Random(8)
    checked = 0
    for _ in range(80 if _THOROUGH else 30):
        text = O.random_grammar(rng, rules=rng.randint(1, 3), recursive=False)
        if len(text) > 360:  # a nested bounded repeat multiplies in the NFA: keep the draw small
            continue
        g = G.resolve(text)
        try:
            plan = N.Plan(g, "r0", budget=_SMALL)
        except N.NotRegular as exc:
            # a root matching only the empty string, or one past BCIR-GEN's automaton budget
            assert "only the empty string" in str(exc) or "states" in str(exc), str(exc)
            continue
        except G.AbnfGrammarError:
            continue
        compiled = RC.Compiled(g, "r0")
        for s in O.strings(b"abc", 5 if _THOROUGH else 4):
            assert _reference(plan, s) == _earley(compiled, s), (s, plan.root)
        checked += 1
    assert checked >= 10


def test_the_worked_request_example_and_prefix_closed_languages():
    plan = N.plan_for(_REQUEST, "request")
    assert [t.name for t in plan.grammar.tokens] == ["root", "viable"] and not plan.nullable
    c = RC.compile_grammar(_REQUEST, "request")
    for d in (b"READ 42 7\r\n", b"READ 42 7", b"READ 4x", b"", b"X", b"READ 123456 1\r\n"):
        assert _reference(plan, d) == _earley(c, d), d
    closed = N.plan_for('s = *"a"\n', "s")
    assert closed.prefix_closed and closed.nullable
    assert N.recognize_reference(closed, b"")[0] == Status.COMPLETE
    assert N.recognize_reference(closed, b"aab") == (Status.SYNTAX, 2, "invalid")


def test_a_root_the_dfa_rail_cannot_take_is_refused_by_name():
    for text, root, fragment in (
        ('e = "(" e ")" / "x"\n', "e", "rule e is recursive"),
        ('a = b\nb = "x" a / "y"\n', "a", "is recursive"),
        ("a = 300DIGIT\n", "a", "past 255"),
        ('a = ""\n', "a", "only the empty string"),
        ("a = <prose>\n", "a", "explicit binding"),
    ):
        try:
            N.plan_for(text, root)
        except G.AbnfGrammarError as exc:
            assert fragment in str(exc), (text, str(exc))
            continue
        raise AssertionError(text)
    vendored, manifest = C.load_vendored(), C.load_manifest()
    try:
        N.Plan(C.compose(vendored, manifest, "rfc8259"), "JSON-text", encoding="utf-8")
    except N.NotRegular as exc:
        assert "value" in str(exc) and "is recursive" in str(exc)
    else:
        raise AssertionError("JSON-text is not regular")


# --- the C rail --------------------------------------------------------------------------------


def test_the_generated_c_equals_python_on_every_verdict_and_offset_over_the_corpus():
    if not _CC:
        return
    rng = random.Random(9112)
    vendored, manifest = C.load_vendored(), C.load_manifest()
    total = _three_rails(G.resolve(_REQUEST), "request", "octet", "abnf_req", rng, 40)
    n = 40 if _THOROUGH else 12
    for k, (sid, root, encoding) in enumerate(_CORPUS_ROOTS):
        g = C.compose(vendored, manifest, sid)
        total += _three_rails(g, root, encoding, f"abnf_c{k}", rng, n)
    assert total > 200


def test_the_generated_c_equals_python_on_random_regular_grammars():
    if not _CC:
        return
    rng = random.Random(3629)
    built = 0
    want = 8 if _THOROUGH else 3
    for k in range(60):
        if built >= want:
            break
        text = O.random_grammar(rng, rules=rng.randint(2, 3), recursive=False)
        if len(text) > 360:
            continue
        g = G.resolve(text)
        try:
            N.Plan(g, "r0", budget=_SMALL)
        except G.AbnfGrammarError:
            continue
        _three_rails(g, "r0", "octet", f"abnf_r{k}", rng, 10)
        built += 1
    assert built >= want


def _sanitizer_cc():
    """The first compiler here that links ASan and UBSan (a clang may carry no runtime)."""
    for cc in dict.fromkeys(c for c in (_CC, shutil.which("gcc"), shutil.which("cc")) if c):
        probe = subprocess.run(
            [cc, "-fsanitize=address,undefined", "-x", "c", "-", "-o", os.devnull],
            input=b"int main(void){return 0;}",
            capture_output=True,
        )
        if probe.returncode == 0:
            return cc
    return None


def test_the_generated_c_holds_under_asan_and_ubsan():
    if not (_CC and _THOROUGH):
        return
    cc = _sanitizer_cc()
    assert cc, "no compiler here links ASan and UBSan; the thorough tier needs one"
    rng = random.Random(1071)
    flags = ("-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-g")
    vendored, manifest = C.load_vendored(), C.load_manifest()
    for k, (sid, root, encoding) in enumerate(_CORPUS_ROOTS[:4]):
        g = C.compose(vendored, manifest, sid)
        _three_rails(g, root, encoding, f"abnf_s{k}", rng, 20, flags, cc=cc)

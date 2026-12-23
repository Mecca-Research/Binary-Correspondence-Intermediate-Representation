"""GEN-4/GEN-12: the emitted C, held to the Python reference token for token and tree for tree.

The C rail executes the same tables the Python reference executes (`LexTables`, `ParseTables`);
what differs is the walker. So the differential is total: for every grammar, both dispatch layouts,
inputs that end in every status and random chunk schedules, the C driver's whole transcript --
each token, the status and its offset, the printed tree, and the widest window it had to lend --
must equal the Python mirror's. The driver copies every window into an exactly-sized heap block,
so under AddressSanitizer a read outside the window the scanner was lent is a crash (GL7, GL9).

Tiers: the quick tier hides the C compiler and these tests return; `c-runtime` and `thorough`
build. Only `thorough` adds the ASan/UBSan differential and the bounded libFuzzer campaign (which
asserts GL11 in C: one input, any split, one token stream), each where this host's compiler has
the runtime -- a missing runtime is a clean skip, never a pass.
"""

from __future__ import annotations

import os
import random
import re
import shutil
import subprocess
import tempfile

from bcir.gen import cemit, compiler
from bcir.gen.lexer import Scanner, Status, Token
from bcir.gen.parser import Parser, sexpr
from bcir.tests.test_gen_automata import MODES, TRICKY
from bcir.toolchain import build_units, host_c_compiler

_STRICT = (
    "-Wall",
    "-Wextra",
    "-Wpedantic",
    "-Werror",
    "-Wconversion",
    "-Wsign-conversion",
    "-Wshadow",
    "-Wcast-qual",
    "-Wstrict-prototypes",
    "-Wmissing-prototypes",
    "-Wundef",
)
#: what a freestanding C implementation must still provide (GCC and Clang may call these for
#: struct copies and zeroing even with -ffreestanding)
_FREESTANDING_RUNTIME = {"memcpy", "memset", "memmove", "memcmp"}

_LIMITS_GRAMMAR = """grammar Budget version 1;
encoding ASCII;
start s;
limits { input_bytes = 40; tokens = 9; token_bytes = 4; mode_depth = 2; stack_depth = 6; nodes = 14; }
lexer {
    A = "a";
    ABCD = "abcd";
    ID = [b-z]+;
    CARET = "^";
    OPEN = "(" -> push(M);
    skip WS = " "+;
    mode M { CLOSE = ")" -> pop; DEEP = "(" -> push(M); N = [0-9]+; }
}
parser {
    s : s item => append($1, $2) | item => List($1);
    item : A => $1 | ABCD => Word(span($1)) | ID => Word(span($1)) | OPEN inner CLOSE => $2
         | ID CARET item => Pow(span($1), $3);
    inner : N => Num(span($1)) | DEEP inner CLOSE => Deep($2);
}
"""


def _cc() -> str | None:
    return host_c_compiler()


#: what `check_tests.py --require` asks of this module: a fault run with no C compiler exits 2
#: instead of passing over tests that returned early (tools/testing/faults/gen-c.json)
_CC = host_c_compiler()


def _grammars() -> dict[str, str]:
    return {
        "arithmetic": compiler.builtin("arithmetic"),
        "json": compiler.builtin("json"),
        "asn1_lexical": compiler.builtin("asn1_lexical"),
        "tricky": TRICKY,
        "modes": MODES,
        "budget": _LIMITS_GRAMMAR,
    }


_COMPILED: dict[str, compiler.Compiled] = {}


def _compiled(name: str) -> compiler.Compiled:
    if name not in _COMPILED:
        _COMPILED[name] = compiler.compile_text(_grammars()[name])
    return _COMPILED[name]


def _write(directory: str, files: dict[str, str]) -> None:
    os.makedirs(directory, exist_ok=True)
    for name, body in files.items():
        with open(os.path.join(directory, name), "w", encoding="ascii", newline="\n") as f:
            f.write(body)


def _build(
    c: compiler.Compiled, layout: str, tmp: str, cc: str, flags=("-O1",), tag: str = ""
) -> str:
    """The emitted unit plus its hosted driver, built; raises BuildFailed (a build is not a test)."""
    files = cemit.emit(c.grammar, c.lex, c.parse, layout=layout)
    prefix = next(iter(files))[:-2]
    files[f"{prefix}_driver.c"] = cemit.emit_driver(prefix, c.parse is not None)
    directory = os.path.join(tmp, f"{prefix}_{layout}{tag}")
    _write(directory, files)
    exe = os.path.join(directory, "driver")
    build_units(
        [
            cc,
            "-std=c11",
            *flags,
            "-I",
            directory,
            os.path.join(directory, f"{prefix}.c"),
            os.path.join(directory, f"{prefix}_driver.c"),
            "-o",
            exe,
        ],
        f"the {prefix} {layout} driver",
        timeout=300,
    )
    return exe


def _run_c(exe: str, tmp: str, data: bytes, mode: str, capacity: int, sizes) -> list[str]:
    path = os.path.join(tmp, "input.bin")
    with open(path, "wb") as f:
        f.write(data)
    env = dict(
        os.environ,
        ASAN_OPTIONS="detect_leaks=0:abort_on_error=0",
        UBSAN_OPTIONS="print_stacktrace=1",
    )
    proc = subprocess.run(
        [exe, mode, path, str(capacity), *map(str, sizes or [])],
        capture_output=True,
        timeout=120,
        env=env,
    )
    assert proc.returncode == 0, (
        data[:80],
        proc.returncode,
        proc.stderr.decode("utf-8", "replace")[-2000:],
    )
    return proc.stdout.decode("ascii").splitlines()


def _run_py(c: compiler.Compiled, data: bytes, mode: str, capacity: int, sizes) -> list[str]:
    """The driver's protocol, run by the Python reference (an independent caller loop)."""
    names = c.lex.names
    s = Scanner(c.lex, 7)
    parser = Parser(c.parse, capacity) if mode == "parse" else None
    fed = 0 if sizes else len(data)
    si = retained = 0
    lines: list[str] = []
    while True:
        base = s.retain_from
        retained = max(retained, fed - base)
        status, tok = s.next(data[base:fed], base, fed >= len(data))
        if status == Status.NEED_INPUT:
            step = sizes[si % len(sizes)] if sizes else 1
            si += 1
            fed = min(len(data), fed + (step or 1))
            continue
        if status == Status.COMPLETE:
            tok = Token(0, len(data), 0)
        elif status != Status.OK:
            lines.append(f"status {status.name} {s.error_offset}")
            break
        if parser is None:
            if status == Status.COMPLETE:
                lines.append("status COMPLETE 0")
                break
            lines.append(f"{names[tok.kind]} {tok.begin} {tok.length}")
            continue
        verdict = parser.push(tok)
        if verdict == Status.OK:
            continue
        lines.append(
            f"status {verdict.name} {0 if verdict == Status.COMPLETE else parser.error_offset}"
        )
        if verdict == Status.COMPLETE:
            lines.append("tree " + sexpr(parser.result, names))
        break
    lines.append(f"retained {retained}")
    return lines


def _status(lines: list[str]) -> str:
    return next(line.split()[1] for line in lines if line.startswith("status "))


_WORDS = {
    "arithmetic": [b"1", b"234", b"+", b"-", b"*", b"/", b"(", b")", b" ", b"\n", b"\x80", b"#"],
    "json": [
        b'"ab"',
        b'"\\u00e9"',
        b'"\xe2\x82\xac"',
        b'"\xed\xa0\x80"',
        b"-12.5e3",
        b"01",
        b"true",
        b"null",
        b"{",
        b"}",
        b"[",
        b"]",
        b":",
        b",",
        b" ",
        b"\xff",
    ],
    "tricky": [
        b"a",
        b"abcd",
        b"abc",
        b"ab",
        b"x",
        b"if",
        b"/*",
        b"*/",
        b"/",
        b"*",
        b"1",
        b".",
        b" ",
        b"\x80",
    ],
    "modes": [b"{", b"}", b"1", b"ab", b'"', b"\\n", b" ", b"\x80"],
    "budget": [
        b"a",
        b"ab",
        b"abcd",
        b"abc",
        b"bb",
        b"bbbbb",
        b"(",
        b")",
        b"1",
        b"12345",
        b" ",
        b"\x80",
        b"b^",
        b"^",
    ],
    "asn1_lexical": [
        b"A ::= SEQUENCE { a INTEGER (0..10) }",
        b" ",
        b"\n",
        b"-- c --",
        b"/* /* x */ */",
        b"'01'B",
        b"'AF'H",
        b'"s""t"',
        b"&f",
        b"x-y",
        b"0",
        b"01",
        b"1.5E-3",
        b"0.0",
        b"\xc2\xa0",
        b"\xe2\x80\x91",
        b"\xc2\x85",
        b"\x0b",
        b"/*",
        b"\x00",
    ],
}


def _inputs(name: str, rnd: random.Random, count: int) -> list[bytes]:
    out = [b"", _WORDS[name][0]]
    if name == "json":
        out += [b'{"a":[1,2,{"b":null}],"c":"\xc3\xa9"}', b"[" * 30 + b"]" * 30]
    if name == "arithmetic":
        out += [b"2+3*4", b"-(1+2)*3/4", b"(" * 40 + b"1" + b")" * 40]
    for _ in range(count):
        out.append(b"".join(rnd.choice(_WORDS[name]) for _ in range(rnd.randint(0, 20))))
    return out


def _file_scope_data(unit: str) -> list[str]:
    """File-scope definitions that are not functions and not `static const`: mutable state."""
    bad = []
    for line in unit.splitlines():
        if not line or line[0] in " \t#}{/*" or "(" in line:
            continue
        if not line.startswith("static const "):
            bad.append(line)
    return bad


def test_every_file_scope_object_is_static_const():
    """No global mutable state, read from the source (an optimizer may promote a never-written
    `static` array to read-only storage, so the object file alone cannot answer)."""
    for name in _grammars():
        c = _compiled(name)
        for layout in cemit.LAYOUTS:
            files = cemit.emit(c.grammar, c.lex, c.parse, layout=layout)
            unit = files[next(iter(files))[:-2] + ".c"]
            assert unit.count("static const ") > 5
            assert _file_scope_data(unit) == [], (name, layout, _file_scope_data(unit)[:3])
    assert _file_scope_data("static uint8_t t[2] = {0, 1};\nint g;\nstatic const int k = 1;\n") == [
        "static uint8_t t[2] = {0, 1};",
        "int g;",
    ]


def test_the_emitted_c_is_strict_c11_and_c23_and_freestanding():
    cc = _cc()
    if cc is None:
        return
    nm = shutil.which("nm")
    compilers = [x for x in dict.fromkeys([cc, shutil.which("gcc"), shutil.which("clang")]) if x]
    with tempfile.TemporaryDirectory() as tmp:
        for name in _grammars():
            c = _compiled(name)
            for layout in cemit.LAYOUTS:
                files = cemit.emit(c.grammar, c.lex, c.parse, layout=layout)
                for text in files.values():
                    assert set(re.findall(r"#include <([^>]+)>", text)) <= {
                        "stddef.h",
                        "stdint.h",
                    }, name
                    assert '#include "' not in text or text.count('#include "') == 1
                directory = os.path.join(tmp, f"{name}_{layout}")
                _write(directory, files)
                unit = os.path.join(directory, next(iter(files))[:-2] + ".c")
                for compiler_path in compilers:
                    for std, opt in (("c11", "-O2"), ("c2x", "-O2"), ("c11", "-O0")):
                        obj = os.path.join(directory, f"unit_{std}{opt}.o")
                        proc = subprocess.run(
                            # -fno-pic: a `const` table of pointers is .rodata, not .data.rel.ro, so a
                            # data symbol (D/B) below is a writable global and nothing else; -O0
                            # keeps a never-written `static` where its declaration put it
                            [
                                compiler_path,
                                f"-std={std}",
                                opt,
                                "-ffreestanding",
                                "-fno-pic",
                                *_STRICT,
                                "-c",
                                unit,
                                "-o",
                                obj,
                            ],
                            capture_output=True,
                            text=True,
                            timeout=300,
                        )
                        assert proc.returncode == 0, (
                            name,
                            layout,
                            compiler_path,
                            std,
                            proc.stderr[-2000:],
                        )
                        if nm:
                            undefined = subprocess.run(
                                [nm, "-u", obj], capture_output=True, text=True, timeout=60
                            ).stdout.split()
                            calls = {u for u in undefined if u not in ("U",)}
                            assert calls <= _FREESTANDING_RUNTIME, (
                                name,
                                layout,
                                compiler_path,
                                calls,
                            )
                            data_syms = subprocess.run(
                                [nm, obj], capture_output=True, text=True, timeout=60
                            ).stdout
                            assert not re.search(r" [BbDd] ", data_syms), (
                                name,
                                layout,
                                "mutable global state",
                                data_syms,
                            )


def test_emission_is_deterministic_and_content_addressed():
    seen = set()
    for name in _grammars():
        c = _compiled(name)
        report = compiler.report(c)
        for layout in cemit.LAYOUTS:
            a = cemit.emit(c.grammar, c.lex, c.parse, layout=layout)
            b = cemit.emit(c.grammar, c.lex, c.parse, layout=layout)
            assert a == b
            digest = cemit.artifact_digest(a)
            assert digest == report["artifacts"][layout]
            assert digest not in seen
            seen.add(digest)
    # one octet of the grammar's meaning moves the artifact's address
    edited = compiler.compile_text(
        compiler.builtin("arithmetic").replace('PLUS   = "+";', 'PLUS   = "&";')
    )
    assert cemit.artifact_digest(cemit.emit(edited.grammar, edited.lex, edited.parse)) not in seen
    try:
        cemit.emit(edited.grammar, edited.lex, edited.parse, prefix="Bad-Prefix")
    except Exception as exc:  # noqa: BLE001 - the refusal type is the grammar error
        assert "prefix" in str(exc)
    else:
        raise AssertionError("an invalid C prefix was emitted")


def test_c_and_python_agree_on_every_token_status_offset_and_tree():
    cc = _cc()
    if cc is None:
        return
    rnd = random.Random(31)
    with tempfile.TemporaryDirectory() as tmp:
        for name in _grammars():
            c = _compiled(name)
            mode = "parse" if c.parse is not None else "lex"
            statuses = set()
            for layout in cemit.LAYOUTS:
                exe = _build(c, layout, tmp, cc)
                for data in _inputs(name, rnd, 40):
                    for sizes in (None, [1], [rnd.randint(1, 9) for _ in range(3)]):
                        want = _run_py(c, data, mode, 1 << 20, sizes)
                        got = _run_c(exe, tmp, data, mode, 1 << 20, sizes)
                        assert got == want, (name, layout, data, sizes, got[-4:], want[-4:])
                        statuses.add(_status(want))
            assert "COMPLETE" in statuses and len(statuses) >= 2, (name, statuses)


def test_c_and_python_agree_on_every_budget():
    """LIMIT parity: the token, input, token-count, mode-depth, stack and node budgets, and a
    caller arena smaller than limits.nodes -- each driven to fire, on both rails."""
    cc = _cc()
    if cc is None:
        return
    rnd = random.Random(32)
    c = _compiled("budget")
    seen = set()
    with tempfile.TemporaryDirectory() as tmp:
        exe = _build(c, "table", tmp, cc)
        cases = [
            b"a b c",
            b"abcd e",
            b"((((1))))",
            b"(1) (2) (3) (4) (5) (6) (7) (8) (9) (10)",
            b"a" * 50,
            b"ab bb abcd (1)",
        ]
        # right recursion grows the parser's stack with no mode push: stack_depth = 6 fires here
        cases += [b"b^b^a", b"b^b^b^a", b"b^b^b^b^a", b"b^b^b^b^b^b^a"]
        cases += [
            b"".join(rnd.choice(_WORDS["budget"]) for _ in range(rnd.randint(0, 14)))
            for _ in range(120)
        ]
        for data in cases:
            for capacity in (0, 3, 9, 1 << 20):
                for sizes in (None, [2]):
                    want = _run_py(c, data, "parse", capacity, sizes)
                    got = _run_c(exe, tmp, data, "parse", capacity, sizes)
                    assert got == want, (data, capacity, sizes, got, want)
                    seen.add(_status(want))
    assert {"COMPLETE", "LIMIT", "SYNTAX", "ENCODING"} <= seen, seen
    py = Parser(c.parse)
    status = Status.OK
    for tok in [Token(c.lex.names.index(n), i, 1) for i, n in enumerate(["ID", "CARET"] * 4)]:
        status = py.push(tok)
        if status != Status.OK:
            break
    assert (status, py.error_offset) == (Status.LIMIT, 6), (
        status,
        py.error_offset,
    )  # the 7th shift


def test_c_and_python_agree_on_the_asn1_corpus():
    cc = _cc()
    if cc is None:
        return
    from bcir.frontends.asn1 import corpus

    c = _compiled("asn1_lexical")
    rnd = random.Random(33)
    modules = corpus.load_vendored()
    with tempfile.TemporaryDirectory() as tmp:
        exe = _build(c, "table", tmp, cc, flags=("-O2",))
        tokens = 0
        for m in modules:
            data = m.text.encode("utf-8")
            sizes = [rnd.randint(1, 4096)]
            want = _run_py(c, data, "lex", 0, sizes)
            got = _run_c(exe, tmp, data, "lex", 0, sizes)
            assert got == want, (
                m.key,
                next((i, a, b) for i, (a, b) in enumerate(zip(got, want)) if a != b),
            )
            assert want[-2] == "status COMPLETE 0"
            tokens += len(want) - 2
            # the retained window is one token plus one chunk, never the module
            assert (
                int(want[-1].split()[1])
                <= sizes[0] + max(len(x) for x in m.text.split("\n")) + 4096
            )
    assert tokens > 30000


def _stale_harness(prefix: str) -> str:
    """A direct caller of the scanner ABI: windows that drop retained octets, end before the
    cursor, carry another generation; sticky terminal statuses; an empty window with no data."""
    P = prefix
    return f"""#include <stdio.h>
#include <string.h>
#include "{P}.h"

static void call({P}_lexer *lx, const char *text, uint64_t base, size_t length, uint32_t generation, uint32_t at_end) {{
    bcir_window_v1 w;
    bcir_token_v1 t;
    int s;
    w.data = (const uint8_t *)text;
    w.base = base;
    w.length = length;
    w.generation = generation;
    w.at_end = at_end;
    memset(&t, 0, sizeof t);
    s = (int){P}_lex_next(lx, &w, &t);
    if (s == BCIR_PARSE_OK)
        printf("%d %llu %llu retain %llu\\n", s, (unsigned long long)t.begin, (unsigned long long)t.length, (unsigned long long){P}_lexer_retain_from(lx));
    else
        printf("%d at %llu retain %llu\\n", s, (unsigned long long)lx->error_offset, (unsigned long long){P}_lexer_retain_from(lx));
}}

int main(void) {{
    {P}_lexer lx;
    {P}_lexer_init(&lx, 4u);
    call(&lx, "12+", 0, 3, 5u, 0u);
    call(&lx, "12+", 0, 3, 4u, 1u);
    {P}_lexer_init(&lx, 0u);
    call(&lx, "12", 0, 2, 0u, 0u);
    call(&lx, "34", 2, 2, 0u, 0u);
    {P}_lexer_init(&lx, 0u);
    call(&lx, "12+3", 0, 4, 0u, 0u);
    call(&lx, "", 1, 0, 0u, 0u);
    {P}_lexer_init(&lx, 0u);
    call(&lx, "12+3", 0, 4, 0u, 0u);
    call(&lx, "+3", 2, 2, 0u, 1u);
    call(&lx, "+3", 2, 2, 0u, 1u);
    call(&lx, "+3", 2, 2, 0u, 1u);
    call(&lx, "+3", 2, 2, 0u, 1u);
    {P}_lexer_init(&lx, 0u);
    call(&lx, "#", 0, 1, 0u, 1u);
    call(&lx, "#1", 0, 2, 0u, 1u);
    {P}_lexer_init(&lx, 0u);
    call(&lx, NULL, 0, 0, 0u, 1u);
    call(&lx, NULL, 0, 0, 0u, 1u);
    {P}_lexer_init(&lx, 0u);
    call(&lx, NULL, 0, 0, 0u, 0u);
    return 0;
}}
"""


def _stale_python(lex) -> list[str]:
    out: list[str] = []

    def call(s, text, base, generation, at_end):
        status, tok = s.next(text, base, bool(at_end), generation)
        if status == Status.OK:
            out.append(f"{int(status)} {tok.begin} {tok.length} retain {s.retain_from}")
        else:
            out.append(f"{int(status)} at {s.error_offset} retain {s.retain_from}")

    s = Scanner(lex, 4)
    call(s, b"12+", 0, 5, 0)
    call(s, b"12+", 0, 4, 1)
    s = Scanner(lex, 0)
    call(s, b"12", 0, 0, 0)
    call(s, b"34", 2, 0, 0)
    s = Scanner(lex, 0)
    call(s, b"12+3", 0, 0, 0)
    call(s, b"", 1, 0, 0)
    s = Scanner(lex, 0)
    call(s, b"12+3", 0, 0, 0)
    for _ in range(4):
        call(s, b"+3", 2, 0, 1)
    s = Scanner(lex, 0)
    call(s, b"#", 0, 0, 1)
    call(s, b"#1", 0, 0, 1)
    s = Scanner(lex, 0)
    call(s, b"", 0, 0, 1)
    call(s, b"", 0, 0, 1)
    s = Scanner(lex, 0)
    call(s, b"", 0, 0, 0)
    return out


def test_stale_windows_generations_and_sticky_statuses_agree():
    cc = _cc()
    if cc is None:
        return
    c = _compiled("arithmetic")
    files = cemit.emit(c.grammar, c.lex, c.parse)
    prefix = next(iter(files))[:-2]
    with tempfile.TemporaryDirectory() as tmp:
        _write(tmp, {**files, "stale.c": _stale_harness(prefix)})
        exe = os.path.join(tmp, "stale")
        build_units(
            [
                cc,
                "-std=c11",
                "-O1",
                *_STRICT[:4],
                "-I",
                tmp,
                os.path.join(tmp, f"{prefix}.c"),
                os.path.join(tmp, "stale.c"),
                "-o",
                exe,
            ],
            "the stale-window harness",
            timeout=300,
        )
        got = subprocess.run([exe], capture_output=True, text=True, timeout=60).stdout.splitlines()
    want = _stale_python(c.lex)
    assert got == want, (got, want)
    assert (
        sum(1 for line in want if line.startswith("7 ")) == 4
    )  # STALE: generation, dropped, early end, sticky


def _sanitizing_compiler(flags: tuple) -> str | None:
    """The first compiler here that builds AND runs a program under ``flags``, or None."""
    llvm_bin = os.environ.get("LLVM_BIN", "")
    names = ([os.path.join(llvm_bin, "clang")] if llvm_bin else []) + [
        shutil.which("clang"),
        shutil.which("gcc"),
        shutil.which("cc"),
    ]
    env = dict(os.environ, ASAN_OPTIONS="detect_leaks=0")
    with tempfile.TemporaryDirectory() as tmp:
        source, exe = os.path.join(tmp, "probe.c"), os.path.join(tmp, "probe")
        with open(source, "w", encoding="utf-8") as fh:
            fh.write("#include <stdint.h>\n#include <stddef.h>\nint main(void) { return 0; }\n")
        for cc in dict.fromkeys(n for n in names if n and os.path.exists(n)):
            try:
                if (
                    subprocess.run(
                        [cc, *flags, source, "-o", exe], capture_output=True, timeout=120
                    ).returncode
                    != 0
                ):
                    continue
                if subprocess.run([exe], capture_output=True, timeout=60, env=env).returncode == 0:
                    return cc
            except (OSError, subprocess.TimeoutExpired):
                continue
    return None


_SANITIZE = (
    "-O1",
    "-g",
    "-fsanitize=address,undefined",
    "-fno-sanitize-recover=all",
    "-fno-omit-frame-pointer",
)


class _Sanitizers:
    """Truthy where a compiler here runs a program under ASan and UBSan (probed once): what
    `check_tests.py --require` asks of this module, so a fault run on a host without the runtime
    exits 2 rather than passing over a test that returned early."""

    _cc: str | None = None
    _probed = False

    def compiler(self) -> str | None:
        if not _Sanitizers._probed:
            _Sanitizers._cc = _sanitizing_compiler(_SANITIZE) if _cc() is not None else None
            _Sanitizers._probed = True
        return _Sanitizers._cc

    def __bool__(self) -> bool:
        return self.compiler() is not None


_ASAN = _Sanitizers()


def test_the_differential_holds_under_asan_and_ubsan():
    if os.environ.get("BCIR_THOROUGH") != "1":
        return
    cc = _ASAN.compiler()
    if cc is None:
        return
    rnd = random.Random(34)
    with tempfile.TemporaryDirectory() as tmp:
        for name in ("arithmetic", "json", "modes", "budget", "asn1_lexical"):
            c = _compiled(name)
            mode = "parse" if c.parse is not None else "lex"
            for layout in cemit.LAYOUTS:
                exe = _build(c, layout, tmp, cc, flags=_SANITIZE, tag="_asan")
                for data in _inputs(name, rnd, 25):
                    for sizes in (None, [1], [3]):
                        capacity = 1 << 20 if name != "budget" else rnd.choice((0, 5, 1 << 20))
                        assert _run_c(exe, tmp, data, mode, capacity, sizes) == _run_py(
                            c, data, mode, capacity, sizes
                        ), (name, layout, data)


def _fuzz_target(prefix: str, with_parser: bool) -> str:
    """GL11 in C, as a libFuzzer target: the first octet picks a chunk size, the rest is the
    stream; the batch scan and the chunked scan (windows copied to exact heap blocks) must agree
    token for token, and the parser (when there is one) must end every token stream in a status."""
    P = prefix
    parse = (
        f"""
    if (sa == BCIR_PARSE_COMPLETE) {{
        static bcir_node_v1 arena[512];
        static {P}_parser ps;
        bcir_token_v1 end;
        size_t i;
        int st = BCIR_PARSE_OK;
        {P}_parser_init(&ps, arena, 512u);
        for (i = 0; i < na && i < CAP && st == BCIR_PARSE_OK; i++) st = (int){P}_parse_push(&ps, &a[i]);
        if (st == BCIR_PARSE_OK && na <= CAP) {{
            end.kind = 0u; end.flags = 0u; end.begin = size; end.length = 0u;
            st = (int){P}_parse_push(&ps, &end);
        }}
        if (st == BCIR_PARSE_OK && na <= CAP) abort();
        if (st == BCIR_PARSE_INTERNAL) abort();
    }}"""
        if with_parser
        else ""
    )
    return f"""#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include "{P}.h"

#define CAP 4096u
static bcir_token_v1 a[CAP], b[CAP];

static int scan(const uint8_t *data, size_t len, size_t chunk, bcir_token_v1 *out, size_t *n, uint64_t *err) {{
    {P}_lexer lx;
    size_t fed = chunk ? 0u : len, count = 0u;
    {P}_lexer_init(&lx, 1u);
    for (;;) {{
        bcir_window_v1 w;
        bcir_token_v1 t;
        uint64_t base = {P}_lexer_retain_from(&lx);
        size_t m = fed - (size_t)base;
        uint8_t *copy = (uint8_t *)malloc(m ? m : 1u);
        int s;
        if (copy == NULL) abort();
        if (m) memcpy(copy, data + base, m);
        w.data = copy; w.base = base; w.length = m; w.generation = 1u; w.at_end = fed >= len;
        s = (int){P}_lex_next(&lx, &w, &t);
        free(copy);
        if (s == BCIR_PARSE_NEED_INPUT) {{ fed += chunk; if (fed > len) fed = len; continue; }}
        if (s != BCIR_PARSE_OK) {{ *n = count; *err = lx.error_offset; return s; }}
        if (count < CAP) out[count] = t;
        count++;
    }}
}}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size);
int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {{
    size_t chunk, na, nb, i;
    uint64_t ea, eb;
    int sa, sb;
    if (size == 0) return 0;
    chunk = (size_t)(data[0] % 13u) + 1u;
    data++;
    size--;
    sa = scan(data, size, 0u, a, &na, &ea);
    sb = scan(data, size, chunk, b, &nb, &eb);
    if (sa != sb || na != nb || ea != eb) abort();
    for (i = 0; i < na && i < CAP; i++)
        if (a[i].kind != b[i].kind || a[i].begin != b[i].begin || a[i].length != b[i].length) abort();{parse}
    return 0;
}}
"""


def test_libfuzzer_finds_no_crash_and_no_chunk_dependence():
    if os.environ.get("BCIR_THOROUGH") != "1":
        return
    flags = ("-g", "-O1", "-fsanitize=fuzzer,address,undefined", "-fno-sanitize-recover=all")
    llvm_bin = os.environ.get("LLVM_BIN", "")
    cc = next(
        (
            x
            for x in ([os.path.join(llvm_bin, "clang")] if llvm_bin else [])
            + [shutil.which("clang")]
            if x and os.path.exists(x)
        ),
        None,
    )
    if cc is None:
        return
    with tempfile.TemporaryDirectory() as tmp:
        probe = os.path.join(tmp, "probe.c")
        with open(probe, "w", encoding="ascii") as f:
            f.write(
                "#include <stdint.h>\n#include <stddef.h>\nint LLVMFuzzerTestOneInput(const uint8_t *d, size_t n);\nint LLVMFuzzerTestOneInput(const uint8_t *d, size_t n) { (void)d; (void)n; return 0; }\n"
            )
        if (
            subprocess.run(
                [cc, *flags, probe, "-o", os.path.join(tmp, "probe")],
                capture_output=True,
                timeout=120,
            ).returncode
            != 0
        ):
            return  # no libFuzzer runtime with this clang: the CI fuzz job owns the campaign
        rnd = random.Random(35)
        for name in ("json", "asn1_lexical", "modes"):
            c = _compiled(name)
            files = cemit.emit(c.grammar, c.lex, c.parse)
            prefix = next(iter(files))[:-2]
            directory = os.path.join(tmp, name)
            _write(directory, {**files, "fuzz.c": _fuzz_target(prefix, c.parse is not None)})
            corpus_dir = os.path.join(directory, "corpus")
            os.makedirs(corpus_dir)
            for i, seed in enumerate(_inputs(name, rnd, 12)):
                with open(os.path.join(corpus_dir, f"seed{i:02d}"), "wb") as f:
                    f.write(bytes([i]) + seed)
            exe = os.path.join(directory, "fuzz")
            build_units(
                [
                    cc,
                    "-std=c11",
                    *flags,
                    "-I",
                    directory,
                    os.path.join(directory, f"{prefix}.c"),
                    os.path.join(directory, "fuzz.c"),
                    "-o",
                    exe,
                ],
                f"the {name} fuzz target",
                timeout=300,
            )
            proc = subprocess.run(
                [
                    exe,
                    "-runs=40000",
                    "-max_total_time=20",
                    "-max_len=512",
                    "-rss_limit_mb=1024",
                    corpus_dir,
                ],
                capture_output=True,
                timeout=240,
                env=dict(os.environ, ASAN_OPTIONS="detect_leaks=1"),
            )
            assert proc.returncode == 0, (name, proc.stderr.decode("utf-8", "replace")[-3000:])


def test_a_corrupted_goto_is_internal_not_a_wrong_tree():
    """The C parser refuses a GOTO entry the tables never hold (0) with INTERNAL, as the Python
    reference does; the witness edits one emitted GOTO cell to 0 and drives a reduction to it."""
    cc = _cc()
    if cc is None:
        return
    c = _compiled("arithmetic")
    files = cemit.emit(c.grammar, c.lex, c.parse)
    prefix = next(iter(files))[:-2]
    unit = files[f"{prefix}.c"]
    match = re.search(rf"static const \w+ {prefix}_goto\[\d+\]\[\d+\] = \{{\n    \{{(\d+)", unit)
    assert match and match.group(1) != "0", "the emitted GOTO table's first cell"
    files[f"{prefix}.c"] = unit[: match.start(1)] + "0" + unit[match.end(1) :]
    files[f"{prefix}_driver.c"] = cemit.emit_driver(prefix, True)
    with tempfile.TemporaryDirectory() as tmp:
        _write(tmp, files)
        exe = os.path.join(tmp, "driver")
        build_units(
            [
                cc,
                "-std=c11",
                "-O1",
                "-I",
                tmp,
                os.path.join(tmp, f"{prefix}.c"),
                os.path.join(tmp, f"{prefix}_driver.c"),
                "-o",
                exe,
            ],
            "the corrupted-goto driver",
            timeout=300,
        )
        got = _run_c(exe, tmp, b"1", "parse", 1 << 10, None)
    assert got[0] == "status INTERNAL 1", got

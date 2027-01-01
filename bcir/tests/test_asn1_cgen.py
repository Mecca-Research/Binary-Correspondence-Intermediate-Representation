"""`bcir.asn1.cgen`: ASN.1 compiled to straight-line C, held to the Python rails.

Generation-time behaviour (what is refused, how names are spelled) is pure Python and runs in
every tier. Everything else compiles the generated codecs for the ITS envelope study
(`bcir.asn1.its_native`) with the host compiler and self-skips without one, as every C-twin
test here does:

* PARITY -- every generated encoder writes the oracle's octets for every envelope, and every
  generated decoder reads them back to the value the encoder started from;
* the DIFFERENTIAL -- truncated and mutated encodings through every generated decoder: where
  the decoder accepts, the oracle accepts and both re-encode to exactly the input (the codecs
  are canonical-only); where it refuses, the oracle refuses too, or the input is a
  non-canonical spelling only the oracle's BASIC-tolerant length reader admits;
* TOTALITY -- the differential under AddressSanitizer and UndefinedBehaviorSanitizer when the
  thorough tier asks for it, and a cyclic value refused by every encoder's depth bound;
* MEMORY -- no allocator symbol in any generated object: the heap claim is checked, not stated.
"""

from __future__ import annotations

import os
import random
import re
import tempfile

from bcir.asn1 import tool
from bcir.asn1.cgen import APER, COER, UPER, ByteRule, generate
from bcir.asn1.codec import NULL as _NULL
from bcir.asn1.schema import Contained as _Contained
from bcir.asn1.schema import as_octets
from bcir.asn1.tags import Asn1Error
from bcir.frontends.asn1 import compile_module
from bcir.tests.asn1_c_codecs import has_later

_SEED = 20261009
#: The host C compiler the compiled tests build with, or None: `tools/testing/faults/its.json`
#: requires it, since without one those tests return before examining anything.
_CC = __import__("bcir.toolchain", fromlist=["host_c_compiler"]).host_c_compiler()
#: Where a codec's `links` (the one UTF-8 rail) live.
_RUNTIME_C = os.path.join(os.path.dirname(__file__), "..", "..", "runtime", "c")


def _types(text: str) -> dict:
    return compile_module(text, "t.asn1").module.types


def _said(fn, *args) -> str:
    """What `fn(*args)` is refused with."""
    try:
        fn(*args)
    except Asn1Error as error:
        return str(error)
    raise AssertionError(f"{args} was taken")


def _refusal(source: str, root: str, rules=(COER,)) -> str:
    try:
        generate(_types(source), [root], prefix="t_", rules=list(rules))
    except Asn1Error as error:
        return str(error)
    raise AssertionError(f"{root} was compiled")


# --- generation time ----------------------------------------------------------------------------


def test_a_construct_the_compiler_does_not_build_is_refused_by_name():
    """A codec that silently skipped a construct would disagree with the oracle on exactly the
    values that use it, and the parity test would report an unexplained byte."""
    head = "T DEFINITIONS AUTOMATIC TAGS ::= BEGIN\n"
    cases = {
        "S is a TIME": "S ::= TIME",
        "S_a is a TIME": "S ::= SEQUENCE { a TIME OPTIONAL }",
        "S_item is a TIME": "S ::= SEQUENCE OF TIME",
        "S needs more than 64 bits": "S ::= INTEGER (0..18446744073709551616)",
    }
    for name, body in cases.items():
        assert name in _refusal(head + body + "\nEND", "S"), name


def test_a_fixed_size_of_64k_or_more_takes_its_length_in_uper():
    """X.691 17.5 to 17.7 write a SIZE-fixed OCTET STRING bare only below 64K octets; from 64K
    17.8 gives it a length, which at that size is fragmented (11.9.3.8). The generated UPER codec
    once wrote and read the 65536 octets bare -- a wire format the oracle neither writes nor
    reads -- then refused the type by name; since IF-4h both directions go through the fragments,
    at exactly the size where the oracle's encoding changes form. COER never prefixes a fixed
    size (X.696 14.1). `test_asn1_per_fragments` holds the compiled octets to the oracle's."""
    from bcir.asn1.cgen import CModel, CType, _Emitter
    from bcir.asn1.per import encode_per

    def module(size: int) -> str:
        return _HEAD + f"S ::= SEQUENCE {{ a OCTET STRING (SIZE({size})), b BOOLEAN }}\nEND"

    for size, fragmented in ((65535, False), (65536, True), (70000, True)):
        emitter = _Emitter(CModel(_types(module(size)), ["S"], "t_"), UPER)
        big = CType("octfix", None, cname=f"oct{size}", size=size)
        wrote, read = emitter._enc_prim_uper(big, "v"), emitter._dec_prim_uper(big, "v")
        assert ("P_put_long(" in wrote, "P_get_long_into(" in read) == (fragmented, fragmented)
        assert ("P_put_octets(w, v.b" in wrote) == ("P_get_octets(r, v.b" in read) != fragmented
        generate(_types(module(size)), ["S"], prefix="t_", rules=[UPER, COER])
        bare = generate(_types(module(size)), ["S"], prefix="t_", rules=[COER]).source
        assert f"memcpy(w->p, v->a.b, {size});" in bare and "t_put_long(" not in bare
    # The oracle's form changes at the same size: bare below 64K, four 16K fragments (`c4`) at it.
    below = encode_per(_types(module(65535))["S"], {"a": bytes(65535), "b": True})
    at = encode_per(_types(module(65536))["S"], {"a": bytes(65536), "b": True})
    assert len(below) == 65536 and at[:1] == b"\xc4" and len(at) == 65539


def test_a_byte_rule_choice_without_type_codes_is_refused():
    source = "T DEFINITIONS AUTOMATIC TAGS ::= BEGIN\nS ::= CHOICE { a NULL, b NULL }\nEND"
    rule = ByteRule(name="b", type_codes={})
    assert "no type codes" in _refusal(source, "S", rules=(rule,))


def test_keywords_and_hyphens_become_c_identifiers():
    """`Payload ::= CHOICE { signed ... }` is TS 103 097's own spelling, and `signed` is C11's."""
    source = (
        "T DEFINITIONS AUTOMATIC TAGS ::= BEGIN\n"
        "S ::= CHOICE { signed OCTET STRING, time-end INTEGER (0..7) }\nEND"
    )
    out = generate(_types(source), ["S"], prefix="t_", rules=[COER, UPER])
    assert "t_octets signed_;" in out.header and "time_end;" in out.header
    assert "#define T_S_signed_ 0u" in out.header


def test_the_generated_files_name_only_the_helpers_they_use():
    """A file with no UPER codec carries no bit reader -- which is also what keeps it clean
    under -Wunused-function without suppressing the warning."""
    source = "T DEFINITIONS AUTOMATIC TAGS ::= BEGIN\nS ::= SEQUENCE { a INTEGER (0..255) }\nEND"
    coer_only = generate(_types(source), ["S"], prefix="t_", rules=[COER]).source
    assert "t_get_octets" not in coer_only and "t_pw_finish" not in coer_only
    both = generate(_types(source), ["S"], prefix="t_", rules=[COER, UPER]).source
    assert "t_pw_finish" in both


def test_nothing_a_generated_file_defines_escapes_its_prefix():
    """Two generated files link into one program, and a caller includes their headers beside
    its own code, so every name a file defines carries the file's prefix -- macros too. The
    byte-swap words and the native-word switch once leaked as `P_BSWAP16` and `P_NATIVE_WORDS`."""
    import re

    head = "T DEFINITIONS AUTOMATIC TAGS ::= BEGIN\nS ::= SEQUENCE { a INTEGER (0..65535), "
    rich = generate(
        _types(head + "b OCTET STRING, c INTEGER, d BOOLEAN }\nEND"),
        ["S"],
        prefix="t_",
        rules=[COER, UPER],
    )
    byte = generate(
        _types(head + "b OCTET STRING }\nEND"),
        ["S"],
        prefix="t_",
        rules=[ByteRule(name="b", type_codes={})],
    )
    for text in (rich.header, rich.source, byte.source):
        assert not re.search(r"\bP_[A-Za-z]", text), sorted(set(re.findall(r"\bP_\w+", text)))
        defined = (
            re.findall(r"^#\s*define\s+(\w+)", text, re.M)
            + re.findall(r"^typedef\b.*?(\w+);\s*$", text, re.M)
            + re.findall(r"^struct (\w+) \{", text, re.M)
            + re.findall(r"^(?!typedef|struct)[A-Za-z][^(;=]*?\b(\w+)\(", text, re.M)
        )
        assert len(defined) >= 10, defined
        assert [n for n in defined if not n.startswith(("t_", "T_"))] == []


def test_a_file_compiles_alone_however_few_helpers_it_needs():
    """The helper selection keeps a preprocessor conditional whole or not at all, and keeps
    the cursor types whenever the code names them. Before it did, a codec of fixed octets
    alone kept the byte-order `#if` without its `#endif` and lost the cursor typedef -- two
    reasons it did not compile. Every minimal file is checked for balance in every tier and
    compiled with warnings as errors where a C compiler exists (an unused helper would warn)."""
    import re
    import subprocess

    from bcir.toolchain import host_c_compiler

    head = "T DEFINITIONS AUTOMATIC TAGS ::= BEGIN\nS ::= SEQUENCE { "
    byte = ByteRule(name="b", type_codes={})  # V1.1.1 has no BOOLEAN and no unbounded INTEGER
    cases = [
        (body, rules)
        for body in ("a OCTET STRING (SIZE(4))", "a INTEGER (0..255)", "a OCTET STRING")
        for rules in ([COER], [UPER], [byte])
    ]
    cases += [(body, rules) for body in ("a BOOLEAN", "a INTEGER") for rules in ([COER], [UPER])]
    cc = host_c_compiler()
    with tempfile.TemporaryDirectory() as tmp:
        for body, rules in cases:
            out = generate(_types(head + body + " }\nEND"), ["S"], prefix="t_", rules=rules)
            opened = len(re.findall(r"^\s*#\s*if", out.source, re.M))
            closed = len(re.findall(r"^\s*#\s*endif", out.source, re.M))
            assert opened == closed, (body, rules, opened, closed)
            if cc is None:
                continue
            with open(os.path.join(tmp, out.header_name), "w") as f:
                f.write(out.header)
            path = os.path.join(tmp, "t_codec.c")
            with open(path, "w") as f:
                f.write(out.source)
            proc = subprocess.run(
                [cc, "-std=c11", "-Wall", "-Wextra", "-Werror", "-fsyntax-only", "-I", tmp, path],
                capture_output=True,
                text=True,
                timeout=120,
            )
            assert proc.returncode == 0, (body, rules, proc.stderr[-1500:])


def test_a_generated_file_asks_gcc_nothing_of_its_layout():
    """For -Wmisleading-indentation gcc looks up the line of every statement, and it keeps the places of a hundred: that is
    the square of a long file's length, more than half an hour of 18 MB of C. It does not look at a file with a line
    directive. Its silence is no evidence of that, for a pragma takes the message and leaves the search: the time shows it,
    beside the time without the warning. Another compiler still looks, and each line has its own number."""
    import subprocess

    from bcir.tests.asn1_c_codecs import CLANG, GCC

    types = _types("M DEFINITIONS ::= BEGIN S ::= SEQUENCE { a BOOLEAN } END")
    out = generate(types, ["S"], prefix="t_", rules=[COER])
    misled = "int t_misled(int x);\nint t_misled(int x) {\n  if (x)\n    x = 1;\n    x += 2;\n  return x;\n}\n"
    many = "".join(
        f"int t_{i}(int x);\nint t_{i}(int x) {{\n  if (x)\n    x = {i};\n  if (x > 7)\n    return 1;\n  return x;\n}}\n"
        for i in range(4000)
    )

    def asked(cc, more, *flags):
        """What `cc` says of the file with `more` behind it, and the time of a processor that this took it."""
        with tempfile.TemporaryDirectory() as tmp:
            for name, text in ((out.header_name, out.header), ("t_codec.c", out.source + more)):
                with open(os.path.join(tmp, name), "w") as f:
                    f.write(text)
            before = os.times().children_user  # for which Windows has no number
            proc = subprocess.run(
                [cc, "-std=c11", "-Wall", "-Wextra", *flags, "-fsyntax-only", "-I", tmp]
                + [os.path.join(tmp, "t_codec.c")],
                capture_output=True,
                text=True,
                timeout=120,
            )
            assert proc.returncode == 0, (cc, proc.stderr[-1500:])
            return proc.stderr, os.times().children_user - before

    if GCC is not None:
        said, _ = asked(GCC, misled)
        assert "misleading" not in said, said[-1500:]
        (_, took), (_, least) = (
            asked(GCC, many, *flags) for flags in ((), ("-Wno-misleading-indentation",))
        )
        assert took < 10 * least + 0.5, (took, least)
    if CLANG is not None:
        said, _ = asked(CLANG, misled)
        line = (out.source + misled).splitlines().index("    x += 2;") + 1
        assert f"t_codec.c:{line}:" in said and "misleading" in said, (line, said[-1500:])


def test_a_structure_with_no_components_compiles_and_round_trips_under_every_rule():
    """Its functions do nothing with the value they are handed, and DER's encoder nothing with the
    cursor either: each was an unused parameter, an error under the -Werror these files are held to,
    so `SEQUENCE {}` generated a codec that did not compile."""
    from bcir.asn1.cgen_der import DER
    from bcir.asn1.codec import encode_tlv
    from bcir.asn1.oer import encode_oer
    from bcir.asn1.per import PerVariant, encode_per

    rules = {"coer": COER, "uper": UPER, "aper": APER, "der": DER}
    inside = """SEQUENCE { a SEQUENCE {}, b SET {} OPTIONAL, c SEQUENCE {...},
                           d CHOICE { e SEQUENCE {}, ..., f SET {} } }"""
    for body, values in (
        ("SEQUENCE {}", [{}]),
        (inside, [{"a": {}, "c": {}, "d": ("e", {})}, {"a": {}, "b": {}, "c": {}, "d": ("f", {})}]),
    ):
        text = f"M DEFINITIONS AUTOMATIC TAGS ::= BEGIN T ::= {body} END"
        kind = _types(text)["T"]
        run = _schema_codec(text, "T", list(rules.values()), values)
        if run is None:
            return
        want = [encode_oer(kind, value).hex() for value in values]
        for variant in (PerVariant.UNALIGNED, PerVariant.ALIGNED):
            want += [encode_per(kind, value, variant=variant).hex() for value in values]
        want += [encode_tlv(kind.encode(value)).hex() for value in values]
        asked = [(name, i) for name in rules for i in range(len(values))]
        wrote = run([f"enc {name} {i}" for name, i in asked])
        assert wrote == [f"OK {octets}" for octets in want], (body, wrote)
        read = run([f"dec {n} 4096 {octets or '-'}" for (n, _), octets in zip(asked, want)])
        assert [reply.split(" ")[2] for reply in read] == want, (body, read)


# --- compiled: parity, differential, totality, memory ---------------------------------------------


def _harness(tmp: str, flags=("-O2",), cc=None):
    from bcir.asn1 import its_native as nat

    if not nat.native_available():
        return None
    return nat.build(tmp, flags=flags, cc=cc)


def test_every_generated_codec_writes_and_reads_the_oracles_octets():
    from bcir.asn1 import its_native as nat

    with tempfile.TemporaryDirectory() as tmp:
        binary = _harness(tmp)
        if binary is None:
            return
        want = nat.oracle_octets()
        keys = [(c, i) for c, _m, _r in nat.CODECS for i in range(4)]
        enc = nat.run(binary, [f"enc {c} {i}" for c, i in keys])
        dec = nat.run(binary, [f"dec {c} {want[(c, i)].hex()}" for c, i in keys])
    for (codec, i), got in zip(keys, enc):
        assert got == "OK " + want[(codec, i)].hex(), (codec, i, got[:60])
    for (codec, i), got in zip(keys, dec):
        parts = got.split()
        # the decoded value equals envelope i, and re-encodes to the very octets it came from
        assert parts[:2] == ["OK", str(i)] and parts[3] == want[(codec, i)].hex(), (codec, i)


def _oracle_reencode(codec: str, data: bytes):
    """What the oracle writes of the value that it reads there, and whether that has something in it that a later version
    added; or its refusal."""
    from bcir.asn1 import its_security as its
    from bcir.asn1.oer import OerRules, decode_oer, encode_oer
    from bcir.asn1.per import decode_per, encode_per

    if codec in ("v111", "coer", "uper"):
        kind = its.transcription_type()
    else:  # each TMSAO codec runs on the instance of the schema shaped for its rule
        kind = its.tmsao_type("SecuredMessage" if codec == "tmsao-coer" else "SecuredMessagePer")
    try:
        if codec == "v111":
            return its.encode_binary(its.decode_binary(data)), False
        if codec.endswith("coer"):
            value = decode_oer(kind, data, rules=OerRules.CANONICAL)
            return encode_oer(kind, value), has_later(value)
        value = decode_per(data, kind)
        return encode_per(kind, value), has_later(value)
    except Asn1Error as error:
        return error


def _differential(binary: str, per_encoding: int) -> dict:
    from bcir.asn1 import its_native as nat

    want = nat.oracle_octets()
    rng = random.Random(_SEED)
    cases = []
    for codec, _m, _r in nat.CODECS:
        for i in range(4):
            raw = want[(codec, i)]
            cases += [(codec, raw[:cut]) for cut in range(len(raw))]
            for _ in range(per_encoding):
                b = bytearray(raw)
                for _k in range(rng.randint(1, 3)):
                    b[rng.randrange(len(b))] = rng.randrange(256)
                cases.append((codec, bytes(b)))
    out = nat.run(binary, [f"dec {c} {d.hex() or '-'}" for c, d in cases], timeout=3600)
    seen = {"both accept": 0, "both refuse": 0, "non-canonical": 0, "of a later version": 0}
    for (codec, data), line in zip(cases, out):
        oracle = _oracle_reencode(codec, data)
        parts = line.split()
        if parts[0] == "OK":
            again = bytes.fromhex(parts[3]) if len(parts) > 3 else b""
            assert not isinstance(oracle, Exception), (codec, data.hex(), "C accepts", oracle)
            assert (again, False) == (data, False) == oracle, (
                codec,
                data.hex(),
                "re-encodings differ",
            )
            seen["both accept"] += 1
        else:
            assert parts[0] == "ERR", (codec, line)
            if isinstance(oracle, Exception):
                seen["both refuse"] += 1
            elif oracle[1]:  # the C has a status for it, and no value
                assert nat.STATUS[int(parts[1])] == "LIMIT", (codec, data.hex(), line)
                seen["of a later version"] += 1
            else:
                assert oracle[0] != data, (codec, data.hex(), "C refuses a canonical encoding")
                seen["non-canonical"] += 1
    return seen


def test_the_generated_decoders_agree_with_the_oracle_on_damaged_input():
    with tempfile.TemporaryDirectory() as tmp:
        binary = _harness(tmp)
        if binary is None:
            return
        seen = _differential(binary, per_encoding=40)
    # Anti-vacuity: both verdicts must actually have been exercised, on every codec's inputs.
    assert seen["both accept"] >= 100 and seen["both refuse"] >= 1000, seen


def test_a_cut_encoding_is_refused_as_truncated_by_every_decoder():
    """A proper prefix of a canonical encoding ends inside a value, so the first thing every
    decoder runs out of is input, and the refusal says TRUNC. The status is the point: a bit
    reader that over-reads past its input is still refused by the final length check, but as
    MALFORMED, so the differential's accept/refuse verdict cannot see it. Every cut of every
    envelope, including the empty input, on all five codecs."""
    from bcir.asn1 import its_native as nat

    with tempfile.TemporaryDirectory() as tmp:
        binary = _harness(tmp)
        if binary is None:
            return
        want = nat.oracle_octets()
        cases = [
            (codec, i, cut)
            for codec, _m, _r in nat.CODECS
            for i in range(4)
            for cut in range(len(want[(codec, i)]))
        ]
        out = nat.run(binary, [f"dec {c} {want[(c, i)][:cut].hex() or '-'}" for c, i, cut in cases])
    trunc = [k for k, v in nat.STATUS.items() if v == "TRUNC"]
    assert len(out) == len(cases) > 3000
    for case, line in zip(cases, out):
        assert line.split() == ["ERR", str(trunc[0])], (case, line)


def test_the_differential_holds_under_the_sanitizers():
    """ASan and UBSan over the same campaign, when the thorough tier runs the C twins."""
    if os.environ.get("BCIR_THOROUGH") != "1":
        return
    from bcir.tests.test_gen_c import _sanitizing_compiler

    flags = (
        "-O1",
        "-g",
        "-fsanitize=address,undefined",
        "-fno-sanitize-recover=all",
        "-fno-omit-frame-pointer",
    )
    cc = _sanitizing_compiler(flags)
    if cc is None:
        return
    with tempfile.TemporaryDirectory() as tmp:
        binary = _harness(tmp, flags=flags, cc=cc)
        if binary is None:
            return
        seen = _differential(binary, per_encoding=150)
    assert seen["both accept"] >= 300, seen


def test_the_bench_refuses_to_time_a_decoder_that_refuses():
    """A refused decode returns early, so timing it would report the refusal as the codec's
    speed. The bench decodes and re-encodes every case once before any clock starts and stops
    on the first failure. Witness: the TMSAO UPER entry point made to refuse what it reads."""
    import subprocess

    from bcir.asn1 import its_native as nat
    from bcir.toolchain import host_c_compiler

    cc = host_c_compiler()
    if cc is None or not nat.native_available():
        return
    good = "  return ITST_OK;\n}\n"
    with tempfile.TemporaryDirectory() as tmp:
        files = nat.sources()
        text = files["itst_codec.c"]
        end = text.index(good, text.index("int itst_uper_decode_SecuredMessagePer("))
        files["itst_codec.c"] = (
            text[:end] + "  return ITST_E_MALFORMED;\n}\n" + text[end + len(good) :]
        )
        for name, body in files.items():
            with open(os.path.join(tmp, name), "w") as f:
                f.write(body)
        binary = os.path.join(tmp, "its_harness")
        subprocess.run(
            [
                cc,
                "-std=c11",
                "-O0",
                "-I",
                tmp,
                *(os.path.join(tmp, n) for n in ("its_harness.c", "itsv_codec.c", "itst_codec.c")),
                "-o",
                binary,
                "-pthread",
            ],
            check=True,
            capture_output=True,
            timeout=600,
        )
        try:
            nat.bench(binary, rounds=4, iters=1)
        except Asn1Error as error:
            assert "bench-decode tmsao-uper 0" in str(error), error
        else:
            raise AssertionError("the bench timed a decoder that refuses its own encoding")


def test_a_cyclic_value_is_refused_by_every_encoder():
    """A caller can build a certificate whose signer points back at itself; an encoder that
    followed it would recurse until the stack ran out. Every one refuses with the bound."""
    from bcir.asn1 import its_native as nat

    with tempfile.TemporaryDirectory() as tmp:
        binary = _harness(tmp)
        if binary is None:
            return
        (line,) = nat.run(binary, ["cycle"])
    assert line.split() == ["OK"] + ["5"] * len(nat.CODECS), line  # 5 = E_LIMIT


def test_no_generated_codec_references_an_allocator():
    from bcir.asn1 import its_native as nat

    with tempfile.TemporaryDirectory() as tmp:
        if _harness(tmp) is None:
            return
        found = nat.allocator_symbols(tmp)
    if not found:
        return  # no nm on this host
    assert found == {"itsv_codec.c": set(), "itst_codec.c": set()}, found


def test_the_codecs_memory_is_measured_and_small():
    """Arena octets are exact; stack is a measured high-water bound. The study's claim is the
    order of magnitude against the paper's 12-20 KB of stack and 0.2-2.2 KB of heap, so the
    gate is deliberately loose: every codec under 4 KB of stack, the TMSAO COER codec's
    arena empty for the CAM envelope without a certificate."""
    from bcir.asn1 import its_native as nat

    with tempfile.TemporaryDirectory() as tmp:
        binary = _harness(tmp)
        if binary is None:
            return
        rows = nat.memory(binary)
    assert len(rows) == 4 * len(nat.CODECS)
    for row in rows:
        assert 0 < row.encode_stack < 4096 and 0 < row.decode_stack < 4096, row
        assert row.heap_octets == 0
    by = {(r.codec, r.envelope): r for r in rows}
    assert by[("tmsao-coer", 0)].arena_octets == 0


def test_libfuzzer_finds_no_crash_and_no_second_spelling():
    """Every generated decoder is a trust-boundary decoder, so it is fuzzed like one: the
    thorough tier runs a bounded libFuzzer campaign over all five under ASan and UBSan, and
    the target aborts when an accepted input does not re-encode to itself -- a second
    spelling of one value is reported exactly like a crash."""
    if os.environ.get("BCIR_THOROUGH") != "1":
        return
    import shutil
    import subprocess

    from bcir.asn1 import its_native as nat

    cc = shutil.which("clang")
    if cc is None:
        return
    with tempfile.TemporaryDirectory() as tmp:
        for name, text in nat.fuzz_sources().items():
            with open(os.path.join(tmp, name), "w") as f:
                f.write(text)
        corpus = os.path.join(tmp, "corpus")
        os.mkdir(corpus)
        for i, seed in enumerate(nat.seeds()):
            with open(os.path.join(corpus, f"seed{i:02d}"), "wb") as f:
                f.write(seed)
        binary = os.path.join(tmp, "fuzz_its")
        build = subprocess.run(
            [
                cc,
                "-std=c11",
                "-g",
                "-O1",
                "-fsanitize=fuzzer,address,undefined",
                "-fno-sanitize-recover=all",
                "-I",
                tmp,
                os.path.join(tmp, "fuzz_its_codecs.c"),
                os.path.join(tmp, "itsv_codec.c"),
                os.path.join(tmp, "itst_codec.c"),
                "-o",
                binary,
            ],
            capture_output=True,
            text=True,
            timeout=600,
        )
        if build.returncode != 0 and "fuzzer" in build.stderr:
            return  # this clang has no libFuzzer runtime
        assert build.returncode == 0, build.stderr[-2000:]
        run = subprocess.run(
            [binary, "-runs=200000", "-max_len=600", corpus],
            capture_output=True,
            text=True,
            timeout=900,
        )
    assert run.returncode == 0, run.stderr[-3000:]
    assert "Done 200000 runs" in run.stderr, run.stderr[-500:]


# --- the generator's contract on small schemas, compiled -------------------------------------------
#
# Each witness below builds one small schema with a short driver and holds the generated codec
# to the oracle or to its own encoder. Every one failed on the generator before its fix.


def _schema_codec(
    text: str,
    root: str,
    rules,
    values=(),
    probe: str = "",
    mutate: str = "",
    sanitize=False,
    wide: bool = False,
):
    """`root` of the module `text`, generated for `rules` and compiled with a driver: a function
    running driver lines, or None without a C compiler. Lines are `enc <rule> <i>` -- the i-th
    of `values` -> `OK <hex>` | `ERR <status>` -- and `dec <rule> <cap> <hex>` -- a decode into
    a `cap`-octet arena -> `OK <arena octets> <hex of the re-encoding>` | `ERR <status>`. The
    arena's memory is 64-aligned; `decat <rule> <off> <cap> <hex>` starts it `off` octets in.
    With the `der` rule, `der` decodes BER and `der!` reads DER alone; `decx` decodes into a
    struct filled with 0xA5 first, so a field the decoder leaves unset shows. `probe`, a C expression of
    the decoded value `v` (an unsigned number), is printed after a decode's re-encoding, or `REENCODE
    <status>` of a value that its encoder refuses; `encm <rule> <i>` encodes a copy `m` of the i-th
    value after the C statement `mutate`. `sanitize` builds it under ASan and UBSan with clang when the
    thorough tier runs the C twins."""
    import subprocess

    from bcir.asn1.cgen import CModel, ValueWriter, _rule_name

    if _CC is None:
        return None
    types = _types(text)
    out = generate(types, [root], prefix="t_", rules=list(rules), wide=wide)
    model = CModel(types, [root], "t_", wide=wide)
    cname = model.root_type(root).cname
    names = [_rule_name(r) for r in rules]
    # One C value for every rule, or one each where a DEFAULT that it leaves out has an open type in it.
    each = model.open_defaults
    writer = ValueWriter(model)
    decls = ""
    for rule in rules if each else rules[:1]:
        writer.rule = rule
        for i, value in enumerate(values):
            decls = writer.define(f"t_{_rule_name(rule)}_value{i}", root, value)
    refs = ",\n".join(
        "{"
        + (", ".join(f"&t_{n if each else names[0]}_value{i}" for i in range(len(values))) or "0")
        + "}"
        for n in names
    )
    enc = "".join(
        f'  if (!strcmp(rule, "{n}")) return t_{n}_encode_{cname}(v, out, cap, len);\n'
        for n in names
    )
    dec = "".join(
        f'  if (!strcmp(rule, "{n}")) return t_{n}_decode_{cname}(in, len, v, a);\n' for n in names
    )
    if "der" in names:  # `der` decodes BER; `der!` reads DER alone (IF-5b)
        enc += f'  if (!strcmp(rule, "der!")) return t_der_encode_{cname}(v, out, cap, len);\n'
        dec += f'  if (!strcmp(rule, "der!")) return t_der_decode_der_{cname}(in, len, v, a);\n'

    which = "".join(
        f'  if (!strcmp(rule, "{n}")) return VALUES[{k}];\n' for k, n in enumerate(names) if k
    )
    if "der" in names:
        which += f'  if (!strcmp(rule, "der!")) return VALUES[{names.index("der")}];\n'
    probe_c = f'printf(" %u", (unsigned)({probe}));' if probe else ""
    driver = f"""#include <math.h>
#include <stdio.h>
#include <string.h>
#include "t_codec.h"
{decls}
static const t_{cname} *const VALUES[][{max(len(values), 1)}] = {{{refs}}};
#define N_VALUES {len(values)}
static const t_{cname} *const *values_of(const char *rule) {{
{which}  (void)rule;
  return VALUES[0];
}}
static int nibble(char c) {{
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  return -1;
}}
static int enc(const char *rule, const t_{cname} *v, uint8_t *out, size_t cap, size_t *len) {{
{enc}  return -1;
}}
static int dec(const char *rule, const uint8_t *in, size_t len, t_{cname} *v, t_arena *a) {{
{dec}  return -1;
}}
static _Alignas(64) uint8_t arena_mem[1 << 20];
int main(void) {{
  static char line[1 << 16], arg[1 << 15];
  static uint8_t in[1 << 15], out[1 << 15];
  while (fgets(line, sizeof line, stdin)) {{
    char op[8], rule[32];
    size_t n = 0, len = 0, k;
    long i = 0;
    int st;
    if (sscanf(line, "%7s %31s", op, rule) != 2) {{ puts("ERR usage"); continue; }}
    if (!strcmp(op, "enc") || !strcmp(op, "encm")) {{
      if (sscanf(line, "%*s %*s %ld", &i) != 1 || i < 0 || i >= N_VALUES) {{ puts("ERR usage"); continue; }}
      if (!strcmp(op, "encm")) {{
        t_{cname} m = *values_of(rule)[i];
        {mutate}
        st = enc(rule, &m, out, sizeof out, &len);
      }} else {{
        st = enc(rule, values_of(rule)[i], out, sizeof out, &len);
      }}
    }} else {{
      t_{cname} v;
      t_arena a;
      long cap = 0, off = 0;
      int got;
      arg[0] = 0;
      if (!strcmp(op, "decat"))
        got = sscanf(line, "%*s %*s %ld %ld %32767s", &off, &cap, arg) - 1;
      else if (strcmp(op, "dec") && strcmp(op, "decx"))
        got = 0;
      else
        got = sscanf(line, "%*s %*s %ld %32767s", &cap, arg);
      if (got != 2 || off < 0 || off > 63 || cap < 0 || cap > (long)sizeof arena_mem - off) {{
        puts("ERR usage");
        continue;
      }}
      if (!strcmp(arg, "-")) arg[0] = 0;
      for (k = 0; arg[k] && arg[k + 1]; k += 2) {{
        int hi = nibble(arg[k]), lo = nibble(arg[k + 1]);
        if (hi < 0 || lo < 0) break;
        in[n++] = (uint8_t)(hi << 4 | lo);
      }}
      if (arg[k]) {{ puts("ERR hex"); continue; }}
      a.base = arena_mem + off; a.cap = (size_t)cap; a.used = 0;
      memset(&v, strcmp(op, "decx") ? 0 : 0xA5, sizeof v);
      st = dec(rule, in, n, &v, &a);
      if (st == 0) {{
        size_t used = a.used;
        st = enc(rule, &v, out, sizeof out, &len);
        if (st != 0) {{
          printf("REENCODE %d", st);
        }} else {{
          printf("OK %zu ", used);
          for (k = 0; k < len; k++) printf("%02x", out[k]);
        }}
        {probe_c}
        puts("");
        continue;
      }}
    }}
    if (st != 0) {{ printf("ERR %d\\n", st); continue; }}
    printf("OK ");
    for (k = 0; k < len; k++) printf("%02x", out[k]);
    puts("");
  }}
  return 0;
}}
"""
    tmp = tempfile.mkdtemp()
    for name, body in (
        (out.header_name, out.header),
        ("t_codec.c", out.source),
        ("main.c", driver),
    ):
        with open(os.path.join(tmp, name), "w", encoding="utf-8", newline="\n") as f:
            f.write(body)
    binary = os.path.join(tmp, "codec")
    cc, extra = _CC, []
    if sanitize and os.environ.get("BCIR_THOROUGH") == "1":
        from bcir.tests.test_gen_c import _sanitizing_compiler

        extra = ["-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all"]
        cc = _sanitizing_compiler(tuple(extra))
        assert cc, (
            "no compiler here runs a program under ASan and UBSan; the thorough tier needs one"
        )
    proc = subprocess.run(
        [cc, *extra, "-std=c11", "-O1", "-Wall", "-Wextra", "-Werror", "-I", tmp, "-I", _RUNTIME_C,
         os.path.join(tmp, "main.c"), os.path.join(tmp, "t_codec.c"),
         *(os.path.join(_RUNTIME_C, n) for n in out.links), "-o", binary],
        capture_output=True, text=True, timeout=600,
    )  # fmt: skip
    assert proc.returncode == 0, proc.stderr[-3000:]

    def run(lines: list[str]) -> list[str]:
        done = subprocess.run(
            [binary], input="\n".join(lines) + "\n", capture_output=True, text=True, timeout=600
        )
        assert done.returncode == 0, done.stderr[-2000:]
        return done.stdout.splitlines()

    return run


_HEAD = "T DEFINITIONS AUTOMATIC TAGS ::= BEGIN\n"
_ARENA = 1 << 20


def test_a_decoder_refuses_every_integer_its_encoder_refuses():
    """The value constraint of a variable-size INTEGER -- COER's length-prefixed forms, UPER's
    semi-constrained and unconstrained ones (`(MIN..10)` is unconstrained in PER) -- was checked
    by the encoders alone, so a decoder handed back values its own encoder then refused to
    write: decode-then-re-encode, the fuzz target's invariant, failed on them."""
    from bcir.asn1.oer import encode_oer
    from bcir.asn1.per import encode_per

    text = _HEAD + "S ::= SEQUENCE { a INTEGER (5..MAX), b INTEGER (MIN..10) }\nEND"
    loose = _types(_HEAD + "S ::= SEQUENCE { a INTEGER (0..MAX), b INTEGER }\nEND")["S"]
    semi = _types(_HEAD + "S ::= SEQUENCE { a INTEGER (5..MAX), b INTEGER }\nEND")["S"]
    good, low, high = {"a": 5, "b": 10}, {"a": 3, "b": 0}, {"a": 5, "b": 20}
    run = _schema_codec(text, "S", [COER, UPER], [good, low, high])
    if run is None:
        return
    kind = _types(text)["S"]
    got = run([f"enc {r} {i}" for r in ("coer", "uper") for i in range(3)])
    assert got == [
        "OK " + encode_oer(kind, good).hex(), "ERR 4", "ERR 4",
        "OK " + encode_per(kind, good).hex(), "ERR 4", "ERR 4",
    ]  # fmt: skip
    got = run(
        [f"dec coer {_ARENA} {encode_oer(loose, v).hex()}" for v in (good, low, high)]
        + [f"dec uper {_ARENA} {encode_per(semi, v).hex()}" for v in (good, high)]
    )
    assert [line.split()[0] for line in got] == ["OK", "ERR", "ERR", "OK", "ERR"], got
    assert got[1:3] == ["ERR 3", "ERR 3"] and got[4] == "ERR 3", got


def test_aligned_per_refuses_an_offset_past_a_range_that_its_octets_could_hold():
    """Above 255 values aligned PER gives a constrained whole number octets (X.691 11.5.7.2 to
    11.5.7.4), and they hold more offsets than most ranges have, one of a power of two too: an
    offset past the range (11.5.3) is no value, nor, beside an extensible range, the spelling of an
    addition, which has its own form."""
    for body, last, past in (
        ("INTEGER (0..255)", "ff", None),
        ("INTEGER (1..512)", "01ff", "0200"),
        ("INTEGER (0..32767, ...)", "007fff", "008000"),
        ("INTEGER (0..131071)", "8001ffff", "80020000"),
        ("INTEGER (0..9223372036854775807)", "e07fffffffffffffff", "e08000000000000000"),
    ):
        text = f"{_HEAD}T ::= {body}\nEND"
        run = _schema_codec(text, "T", [APER])
        if run is None:
            return
        kind = _types(text)["T"]
        assert (
            tool.encode(kind, tool.decode(kind, bytes.fromhex(last), "aper"), "aper").hex() == last
        )
        got = run([f"dec aper {_ARENA} {octets}" for octets in (last, past) if octets])
        assert got[0] == f"OK 0 {last}" and got[1:] == ["ERR 3"] * (past is not None), (body, got)
        if past is not None:
            assert "11.5.3" in _said(tool.decode, kind, bytes.fromhex(past), "aper"), body
    addition = "8003008000"  # 32768 beside (0..32767, ...): the extension bit, a length, the octets
    text = f"{_HEAD}T ::= INTEGER (0..32767, ...)\nEND"
    assert tool.decode(_types(text)["T"], bytes.fromhex(addition), "aper") == 32768
    assert _schema_codec(text, "T", [APER])([f"dec aper {_ARENA} {addition}"]) == [
        f"OK 0 {addition}"
    ]


def test_an_encoding_cut_to_no_octets_is_cut_short():
    """The value with nothing to say has one octet of zeros in PER (X.691 11.1.4): no octets are the
    start of it, and the status is that of every other cut. In COER the same value is no octets."""
    run = _schema_codec(_HEAD + "S ::= SEQUENCE { }\nEND", "S", [UPER, APER, COER])
    if run is None:
        return
    for rule in ("uper", "aper"):
        got = run([f"dec {rule} {_ARENA} {octets}" for octets in ("-", "00", "01", "0000")])
        assert got == ["ERR 2", "OK 0 00", "ERR 3", "ERR 3"], (rule, got)
    assert run([f"dec coer {_ARENA} {octets}" for octets in ("-", "00")]) == ["OK 0 ", "ERR 3"]


def test_a_value_is_refused_where_c_has_the_octets_that_contain_it():
    """A contents constraint is keyed by no sibling, so a C string carries its octets: the value that
    they contain is refused by name wherever the string stands, and the octets are taken."""
    from bcir.asn1.cgen import CModel, ValueWriter

    text = "OCTET STRING (CONTAINING INTEGER (0..255))"
    types = _types(
        f"{_HEAD}S ::= SEQUENCE {{ s {text} }}\nC ::= CHOICE {{ c {text} }}\n"
        f"L ::= SEQUENCE OF {text}\nEND"
    )
    value, octets = _Contained(5), b"\x05"
    for root, name, of in (
        ("S", "s", lambda held: {"s": held}),
        ("C", "c", lambda held: ("c", held)),
        ("L", "", lambda held: [held]),
    ):
        writer = ValueWriter(CModel(types, [root], "t_"))
        said = _said(writer.define, "v", root, of(value))
        assert f"cgen: C carries what {name}" in said and "as octets, not as a value" in said, said
        assert "= {0x05};" in ValueWriter(writer.m).define("v", root, of(octets)), root


def test_a_string_is_held_to_its_size_and_its_alphabet_under_every_rule():
    """X.690's octets show neither the SIZE of a character string nor its permitted alphabet (X.680
    51.5, 51.7), COER's no more than the one size of some (X.696 27.2), and PER's both of a
    known-multiplier string alone (X.691 30.6). The codec asks for both under each rule, as for the
    size of an OCTET STRING, and so refuses what `admit` does: characters are counted, not octets, and
    under an extension marker a later version may have more of them, or others."""
    from bcir.asn1.admit import violations

    kinds = (
        ('NumericString (FROM ("0".."9")) (SIZE (4))', ("0082",), ("0 82", "082", "00082")),
        ('IA5String (FROM ("a".."c" | "x"))', ("", "abcx"), ("d", "abw", "xA")),
        ("PrintableString (SIZE (1..3))", ("A", "ABC"), ("", "ABCD")),
        ("PrintableString (SIZE (2..MAX))", ("AB", "A" * 200), ("", "A")),
        ("UTF8String (SIZE (1..3))", ("abc", "\u00e9\u20ac\U00010348"), ("", "abcd")),
        ("UTF8String (SIZE (2..MAX))", ("ab", "\u20ac" * 3), ("", "\u00e9", "\U00010348")),
        (
            'UTF8String (FROM ("a".."z" | "\u00e9" | "\u20ac" | "\U00010348"))',
            ("z\u20ac\u00e9\U00010348",),
            ("A", "\u00e8", "\u20ad", "\U00010349"),
        ),
        ("BMPString (SIZE (2))", ("a\u20ac",), ("a", "a\u20acb")),
        ("BMPString (SIZE (2..3))", ("a\u20ac", "\u20ac" * 3), ("a", "a\u20acbc")),
        ('UniversalString (FROM ("a" | "\U00010348"))', ("\U00010348a",), ("b", "\u0348")),
        ("TeletexString (SIZE (0..2))", ("", "a\u00e9"), ("a\u00e9b",)),
        ("IA5String (SIZE (2..3, ...))", ("", "ab", "abcd"), ()),
        ('IA5String (FROM ("a".."b", ...))', ("ab", "c"), ()),
    )
    parts = ", ".join(f"c{at} {body}" for at, (body, _in, _out) in enumerate(kinds))
    text = f"{_HEAD}T ::= CHOICE {{ {parts} }}\nEND"
    kind = _types(text)["T"]
    given = [
        (body, (f"c{at}", value), value in known)
        for at, (body, known, others) in enumerate(kinds)
        for value in known + others
    ]
    rules = {"der": ["der", "der!"], COER: [COER], UPER: [UPER], APER: [APER]}
    values = [value for _body, value, _held in given]
    run = _schema_codec(text, "T", list(rules), values, sanitize=True)
    if run is None:
        return
    for at, (body, value, held) in enumerate(given):
        assert "..." in body or held is not bool(violations(kind, value)), (body, value)
        for rule, readers in rules.items():
            try:
                octets = tool.encode(kind, value, rule).hex()
            except Asn1Error:  # what the rule sees of it has no octets
                assert not held and rule != "der", (rule, body, value)
                octets = None
            got = run([f"enc {rule} {at}"])
            assert got == ([f"OK {octets}"] if held else ["ERR 4"]), (rule, body, value, got)
            if octets is not None:
                for line in run([f"dec {reader} {_ARENA} {octets}" for reader in readers]):
                    said = line.split()[:1] + line.split()[2:] if held else line.split()
                    assert said == (["OK", octets] if held else ["ERR", "3"]), (
                        rule,
                        body,
                        value,
                        line,
                    )


def test_a_preamble_wider_than_one_bit_read_is_written_in_pieces():
    """64 OPTIONAL components make a 64-bit preamble, wider than the 57 bits one P_put or P_get
    carries; after five bits of another field it was one shift by a negative count. The
    encoding is held to the oracle's and decodes back to itself."""
    from bcir.asn1.per import encode_per

    fields = ", ".join(f"c{i} BOOLEAN OPTIONAL" for i in range(64))
    text = (
        _HEAD + f"R ::= SEQUENCE {{ x INTEGER (0..31), s S }}\nS ::= SEQUENCE {{ {fields} }}\nEND"
    )
    value = {"x": 17, "s": {f"c{i}": i % 2 == 0 for i in range(64) if i % 3 != 1}}
    run = _schema_codec(text, "R", [UPER], [value])
    if run is None:
        return
    want = encode_per(_types(text)["R"], value).hex()
    (enc,) = run(["enc uper 0"])
    assert enc == "OK " + want, (enc, want)
    (dec,) = run([f"dec uper {_ARENA} {want}"])
    assert dec.split()[0] == "OK" and dec.split()[2] == want, dec


def test_an_extensible_integer_with_an_open_root_bound_compiles_and_round_trips():
    """`(0..MAX, ...)` has no upper root bound and `(MIN..5, ...)` no lower one; the root test
    printed the absent bound as `None`, so the generated codec did not compile."""
    from bcir.asn1.per import encode_per

    text = _HEAD + "S ::= SEQUENCE { a INTEGER (0..MAX, ...), b INTEGER (MIN..5, ...) }\nEND"
    values = [{"a": 7, "b": -3}, {"a": -1, "b": 9}]  # inside both roots, then outside both
    run = _schema_codec(text, "S", [UPER], values)
    if run is None:
        return
    kind = _types(text)["S"]
    want = [encode_per(kind, v).hex() for v in values]
    assert run([f"enc uper {i}" for i in range(2)]) == ["OK " + w for w in want]
    for w, line in zip(want, run([f"dec uper {_ARENA} {w}" for w in want])):
        assert line.split()[0] == "OK" and line.split()[2] == w, line


def test_an_extensible_integers_additions_move_no_generated_octet():
    """The relay posture on the generated codecs (docs/BCIR_LANGREF.md §17.3): `INTEGER (0..7,
    ..., 8..255)` -- whose additional set the model now carries -- is still an unbounded
    `int64_t` with no `_int_check`, and under UPER and COER the generated codecs write and read a
    value in the root (3), in the additions (9, 255) and beyond both (300, -1) as the oracle does,
    and as they do for `(0..7, ...)`, whose constraint does not write the additions."""
    from bcir.asn1.oer import encode_oer
    from bcir.asn1.per import encode_per

    values = [{"v": v} for v in (3, 9, 255, 300, -1)]
    written = {}
    for constraint in ("(0..7, ..., 8..255)", "(0..7, ...)"):
        text = _HEAD + f"S ::= SEQUENCE {{ v INTEGER {constraint} }}\nEND"
        run = _schema_codec(text, "S", [UPER, COER], values)
        if run is None:
            return
        kind = _types(text)["S"]
        for rule, oracle in ((UPER, encode_per), (COER, encode_oer)):
            want = [oracle(kind, v).hex() for v in values]
            got = run([f"enc {rule} {i}" for i in range(len(values))])
            assert got == ["OK " + w for w in want], (constraint, rule, got)
            for w, line in zip(want, run([f"dec {rule} {_ARENA} {w}" for w in want])):
                assert line.split()[0] == "OK" and line.split()[2] == w, (constraint, line)
            written.setdefault(rule, []).append(want)
    assert all(a == b for a, b in written.values()), written


def test_a_count_of_empty_elements_is_bounded_by_its_size_not_the_input():
    """A one-enumerator ENUMERATED and a single-value INTEGER encode in no bits under UPER, so
    ten of them take only the count's four bits. The decoder bounded a count by the input left
    as if each element took a bit, and refused these valid encodings as truncated; an empty
    element's count is bounded by its SIZE instead, and all of them by what a whole message may
    stand for (`test_asn1_cgen_forms`)."""
    from bcir.asn1.per import encode_per

    text = _HEAD + (
        "S ::= SEQUENCE { l SEQUENCE (SIZE(0..10)) OF ENUMERATED { y }, "
        "m SEQUENCE (SIZE(0..10)) OF INTEGER (3..3) }\nEND"
    )
    value = {"l": [0] * 10, "m": [3] * 9}
    run = _schema_codec(text, "S", [UPER], [value])
    if run is None:
        return
    want = encode_per(_types(text)["S"], value).hex()
    assert run(["enc uper 0"]) == ["OK " + want]
    (dec,) = run([f"dec uper {_ARENA} {want}"])
    assert dec.split()[0] == "OK" and dec.split()[2] == want, dec


def test_the_byte_rule_holds_a_strings_size_as_coer_does():
    """A variable OCTET STRING's SIZE bounds were checked by the COER and UPER codecs and not by
    the byte rule's, so one C value was valid under one rule and invalid under another."""
    byte = ByteRule(name="b", type_codes={})
    text = _HEAD + "S ::= SEQUENCE { a OCTET STRING (SIZE(1..32)) }\nEND"
    values = [{"a": b""}, {"a": b"x" * 40}, {"a": b"abcde"}]
    run = _schema_codec(text, "S", [COER, byte], values)
    if run is None:
        return
    got = run([f"enc {r} {i}" for r in ("coer", "b") for i in range(3)])
    assert [g.split()[0] for g in got] == ["ERR", "ERR", "OK"] * 2, got
    assert got[:2] == got[3:5] == ["ERR 4", "ERR 4"], got
    long_ = "28" + "78" * 40  # IntX 40, then forty octets
    assert run([f"dec b {_ARENA} {long_}", f"dec b {_ARENA} 00"]) == ["ERR 3", "ERR 3"]


def test_a_vector_grows_in_place_in_the_arena():
    """V1.1.1 gives a vector's length in octets, so the decoder grows its array as elements
    arrive. It moved the array at every doubling and abandoned each copy: thirty-three
    elements took 124 slots. Grown in place while it is the arena's last allocation it takes
    64, the doubling's own bound -- and a vector of one-size elements is counted by division
    and takes exactly what COER's counted vector takes."""
    byte = ByteRule(name="b", type_codes={})
    items = [{"a": i, "b": 1000 * i} for i in range(33)]
    for element, slots in (("b INTEGER (0..MAX)", 64), ("b INTEGER (0..65535)", 33)):
        text = _HEAD + (
            f"L ::= SEQUENCE {{ items SEQUENCE OF E }}\n"
            f"E ::= SEQUENCE {{ a INTEGER (0..255), {element} }}\nEND"
        )
        run = _schema_codec(text, "L", [COER, byte], [{"items": items}])
        if run is None:
            return
        enc = [line.split()[1] for line in run(["enc coer 0", "enc b 0"])]
        dec = run([f"dec coer {_ARENA} {enc[0]}", f"dec b {_ARENA} {enc[1]}"])
        used = [int(line.split()[1]) for line in dec]
        slot = used[0] // 33  # COER counts first, so its array is exactly 33 elements
        assert used == [33 * slot, slots * slot], (element, used, slot)


def test_the_arena_aligns_an_address_not_an_offset():
    """The arena is caller memory, which may start at any octet. Its allocator rounded the fill
    OFFSET up to an element's alignment, so an arena starting one octet past an 8-octet boundary
    handed out arrays one octet past one too: undefined behaviour, and a bus error on a core
    that traps misaligned loads. Each array now starts at the next aligned ADDRESS, so starting
    the arena `off` octets into aligned memory costs exactly the padding back to a boundary."""
    byte = ByteRule(name="b", type_codes={})
    text = _HEAD + "L ::= SEQUENCE { items SEQUENCE OF INTEGER (0..MAX) }\nEND"
    run = _schema_codec(text, "L", [COER, UPER, byte], [{"items": [1, 2, 3, 4, 5]}])
    if run is None:
        return
    for rule in ("coer", "uper", "b"):
        (enc,) = run([f"enc {rule} 0"])
        want = enc.split()[1]
        got = run([f"decat {rule} {off} {_ARENA - 64} {want}" for off in range(9)])
        assert all(line.split()[0] == "OK" and line.split()[2] == want for line in got), got
        used = [int(line.split()[1]) for line in got]
        # The elements are 8-aligned uint64_t: an arena `off` octets past a boundary pads
        # (8 - off) % 8 octets before its first array, and the rest is laid out as at 0.
        assert used == [used[0] + (8 - off) % 8 for off in range(9)], (rule, used)


def test_the_harness_refuses_what_is_not_hex():
    """The harness read hex with `sscanf("%2x")`, which takes one digit, a sign or a `0x`
    prefix as an octet -- so `0g` decoded as `00` and `+f` as `0f`, and an odd digit count
    stepped past the end of the string. Each is refused as what it is, before any decoder."""
    from bcir.asn1 import its_native as nat

    with tempfile.TemporaryDirectory() as tmp:
        binary = _harness(tmp)
        if binary is None:
            return
        out = nat.run(binary, [f"dec coer {bad}" for bad in ("abc", "0g", "+f", "0x12", "f")])
    assert out == ["ERR hex"] * 5, out


_IEEE = (
    "F ::= REAL (0 | WITH COMPONENTS { mantissa (-16777215..16777215), base (2), "
    "exponent (-149..104) })\n"
    "D ::= REAL (0 | WITH COMPONENTS { mantissa (-9007199254740991..9007199254740991), base (2), "
    "exponent (-1074..971) })\n"
    "N ::= REAL (0 | WITH COMPONENTS { mantissa (0..100), base (2), exponent (-3..3) })\n"
)


def _real_rules(kind, value) -> dict:
    """The oracle's octets for `value` under each rule cgen builds a REAL for."""
    from bcir.asn1 import per
    from bcir.asn1.oer import encode_oer
    from bcir.asn1.tlv import encode_tlv

    return {
        "coer": encode_oer(kind, value).hex(),
        "uper": per.encode_per(kind, value).hex(),
        "aper": per.encode_per(kind, value, variant=per.PerVariant.ALIGNED).hex(),
        "der": encode_tlv(kind.encode(value)).hex(),
    }


def test_a_real_within_ieee_bounds_is_the_oracles_on_every_rule():
    """X.696 12.2 and 12.3: a REAL whose WITH COMPONENTS constraint fits IEEE 754 binary32 or
    binary64 is a C float or double, sent by COER as those four or eight octets and by UPER, APER
    and DER as X.690 11.3.1's binary contents. Held to the oracle's octets both ways over generated
    values and the extremes (the least subnormal, the greatest finite, each sign); a value outside
    the bounds or minus zero is refused by every encoder."""
    import struct

    from bcir.asn1.cgen_der import DER
    from bcir.asn1.generate import random_value

    text = _HEAD + _IEEE + "S ::= SEQUENCE { f F, d D, n N, l SEQUENCE OF F }\nEND"
    kind = _types(text)["S"]
    f32max = struct.unpack(">f", bytes.fromhex("7f7fffff"))[0]
    values = [random_value(kind, seed) for seed in range(60)]
    values += [
        {"f": 1.401298464324817e-45, "d": 5e-324, "n": 0.0, "l": [f32max, -f32max, 0.0]},
        {"f": -f32max, "d": 1.7976931348623157e308, "n": 800.0, "l": []},
        {"f": 0.5, "d": -2.2250738585072014e-308, "n": 0.125, "l": [1.0, -1.5]},
    ]
    refused = [  # minus zero, and what the narrow bounds refuse: 101 x 2^0, 1 x 2^-4, 128 x 2^3
        {"f": -0.0, "d": 0.0, "n": 0.0, "l": []},
        {"f": 0.0, "d": 0.0, "n": 101.0, "l": []},
        {"f": 0.0, "d": 0.0, "n": 0.0625, "l": []},
        {"f": 0.0, "d": 0.0, "n": 1024.0, "l": []},
    ]
    run = _schema_codec(text, "S", [COER, UPER, APER, DER], values + refused)
    if run is None:
        return
    rules = ("coer", "uper", "aper", "der")
    want = [_real_rules(kind, v) for v in values]
    got = run([f"enc {r} {i}" for i in range(len(values)) for r in rules])
    assert got == [f"OK {w[r]}" for w in want for r in rules], next(
        (g, w) for g, w in zip(got, [f"OK {w[r]}" for w in want for r in rules]) if g != w
    )
    got = run(
        [
            f"dec {r} {_ARENA} {w['der' if r == 'der!' else r]}"
            for w in want
            for r in rules + ("der!",)
        ]
    )
    expect = [w["der" if r == "der!" else r] for w in want for r in rules + ("der!",)]
    assert [line.split()[0] for line in got] == ["OK"] * len(expect), got[:4]
    assert [line.split()[-1] for line in got] == expect
    got = run([f"enc {r} {len(values) + i}" for i in range(len(refused)) for r in rules])
    assert got == ["ERR 4"] * (len(refused) * len(rules)), got


def test_a_real_decoder_refuses_every_spelling_but_the_one():
    """Every other spelling of a REAL within IEEE bounds is refused by the decoders the oracle
    refuses it on: under COER the IEEE patterns of an infinity, a NaN and minus zero; under UPER
    and APER a decimal or special encoding, and a second binary spelling (base 16, F, an even or
    padded mantissa, a padded exponent), since X.690 11.3.1 spells a base-2 value once; and a value
    past binary32 sent to a float. DER's decoder reads BER (DER out, BER in), so the binary
    respellings decode there and re-encode to DER's one, as the oracle's BER decoder reads them,
    and DER alone refuses them; a decimal spelling is a limit of this compiler (P_E_LIMIT) under
    both, since NR3's `5.E-1` is DER's spelling of a base-10 0.5."""
    from bcir.asn1 import oer, per
    from bcir.asn1.cgen_der import DER

    text = _HEAD + _IEEE + "END"
    types = _types(text)
    f_kind, d_kind = types["F"], types["D"]
    run = _schema_codec(text, "F", [COER, UPER, APER, DER], [0.5])
    if run is None:
        return
    for pattern in ("7f800000", "ff800000", "7fc00000", "80000000"):
        try:
            oer.decode_oer(f_kind, bytes.fromhex(pattern))
        except Asn1Error:
            pass
        else:
            raise AssertionError(f"the oracle read the IEEE pattern {pattern}")
    assert (
        run([f"dec coer {_ARENA} {p}" for p in ("7f800000", "ff800000", "7fc00000", "80000000")])
        == ["ERR 3"] * 4
    )
    # 0.5's one binary spelling is 80 FF 01; each of these spells it, or nothing of the type, otherwise
    respelled = ["a0ff08", "90ff04", "8cfc01", "80fe02", "80ff0001", "81ffff01", "8301ff01"]
    others = ["03352e452d31", "40", "43", "800000"]
    past = per.encode_per(d_kind, 0.1)  # binary64's nearest 0.1: no binary32 value
    for content in respelled + others:
        octets = bytes([len(content) // 2]) + bytes.fromhex(content)
        try:
            per.decode_per(octets, f_kind)
        except Asn1Error:
            pass
        else:
            raise AssertionError(f"the oracle's UPER read {content}")
    lines = [f"dec uper {_ARENA} {len(c) // 2:02x}{c}" for c in respelled + others]
    lines += [f"dec aper {_ARENA} {len(c) // 2:02x}{c}" for c in respelled + others]
    lines += [f"dec uper {_ARENA} {past.hex()}"]
    assert run(lines) == ["ERR 3"] * len(lines), run(lines)
    der = "0903" + "80ff01"
    ber = [f"09{len(c) // 2:02x}{c}" for c in respelled]
    got = run([f"dec der {_ARENA} {b}" for b in ber])
    assert [line.split()[-1] for line in got] == [der] * len(ber), got
    assert [line.split()[0] for line in got] == ["OK"] * len(ber), got
    assert run([f"dec der {_ARENA} 0906" + "03352e452d31"]) == ["ERR 5"]
    assert run([f"dec der {_ARENA} 090140", f"dec der {_ARENA} 090143"]) == ["ERR 3"] * 2
    # 8.5.7.4 d): a counted exponent's first nine bits all zeros is no BER either
    assert run([f"dec der {_ARENA} 09058302007f01"]) == ["ERR 3"]
    got = run([f"dec der! {_ARENA} {b}" for b in ber + ["090603352e452d31"]])
    assert got == ["ERR 3"] * len(ber) + ["ERR 5"], got  # NR3's 5.E-1 is DER: a limit there too


#: An open type whose table selects its type from an INTEGER sibling: one row per kind a contained
#: value can take (a primitive, a SEQUENCE long enough to pass PER's open-type gap, NULL, 300
#: octets), a row with no type (5), an ambiguous key (6, twice) and, past `...`, keys no row has.
_CONTAINED = (
    "C ::= CLASS { &id INTEGER (0..255), &Type OPTIONAL } WITH SYNTAX { ID &id [TYPE &Type] }\n"
    "Rows C ::= { { ID 1 TYPE INTEGER (0..1000) } | { ID 2 TYPE Inner } | { ID 3 TYPE NULL } |"
    " { ID 4 TYPE OCTET STRING } | { ID 5 } | { ID 6 TYPE BOOLEAN } | { ID 6 TYPE INTEGER }, ... }\n"
    "Inner ::= SEQUENCE { a BOOLEAN, b UTF8String (SIZE (0..40)), c SEQUENCE (SIZE (0..4)) OF"
    " INTEGER (0..9) }\n"
    "S ::= SEQUENCE { id C.&id ({Rows}), v C.&Type ({Rows}{@id}), tail BOOLEAN }\n"
)


def test_an_open_type_decodes_as_the_type_its_table_selects():
    """X.682 10.19 in the generated C (`CModel._contained`): an open type whose table selects its
    type from an INTEGER sibling is decoded into `v_sel` and `v_val` -- under COER, UPER and APER,
    exactly where the oracle's decoder resolves it (`v.resolved`) -- and an encoder handed the
    contained value writes the oracle's octets for `Contained` of it. A key with no type, an
    ambiguous key, a key past the set's `...` and octets the selected type does not decode stay the
    octets they are (`v_sel` 0); a contained value whose key selects another row is refused
    (`P_E_VALUE`). Every decode re-encodes to its input -- from the contained value when resolved,
    which is the encoder's typed path -- and the 30- and 300-octet values cross PER's open-type gap
    (`P_open_gap`), whose copy back over itself is a memmove (it was a memcpy of overlapping
    ranges)."""
    from bcir.asn1 import per
    from bcir.asn1.codec import NULL
    from bcir.asn1.oer import decode_oer, encode_oer
    from bcir.asn1.schema import Contained

    text = _HEAD + _CONTAINED + "END"
    kind = _types(text)["S"]
    inner = {"a": True, "b": "x" * 30, "c": [1, 2, 3]}
    contained = [
        {"id": 1, "v": Contained(700), "tail": True},
        {"id": 2, "v": Contained(inner), "tail": False},
        {"id": 3, "v": Contained(NULL), "tail": True},
        {"id": 4, "v": Contained(bytes(range(256)) + bytes(44)), "tail": False},
    ]
    sels = [1, 2, 3, 4]  # the distinct row types, in row order
    from bcir.asn1.cgen_der import DER
    from bcir.asn1.tlv import decode_one, encode_tlv

    run = _schema_codec(
        text,
        "S",
        [COER, UPER, APER, DER],
        contained,
        probe="v.v_sel",
        mutate='m.id = 2; m.v.p = (const uint8_t *)"\\x02\\x01\\x05"; m.v.n = 3u;',
        sanitize=True,
    )
    oracle = {
        "coer": (lambda v: encode_oer(kind, v), lambda b: decode_oer(kind, b)),
        "uper": (lambda v: per.encode_per(kind, v), lambda b: per.decode_per(b, kind)),
        "aper": (
            lambda v: per.encode_per(kind, v, variant=per.PerVariant.ALIGNED),
            lambda b: per.decode_per(b, kind, variant=per.PerVariant.ALIGNED),
        ),
    }
    for rule, (encode, decode) in oracle.items():
        want = [encode(v) for v in contained]
        assert all("v.resolved" in decode(w) for w in want)  # the oracle resolves each
        five = decode(encode({"id": 1, "v": Contained(5), "tail": True}))["v"]  # INTEGER 5's octets
        unresolved = [  # octets as they are: no type (5), ambiguous (6), no row (9), not the type
            encode({"id": 5, "v": five + b"\x00", "tail": True}),
            encode({"id": 6, "v": {"coer": b"\xff"}.get(rule, b"\x80"), "tail": True}),  # TRUE
            encode({"id": 9, "v": b"\xff" * 40, "tail": False}),
            encode({"id": 1, "v": b"\xff\xff\xff\xff", "tail": True}),
            encode({"id": 1, "v": five + b"\x00", "tail": True}),  # a whole encoding, then more
        ]
        assert not any("v.resolved" in decode(w) for w in unresolved), rule
        if run is None:
            continue
        got = run([f"enc {rule} {i}" for i in range(len(contained))])
        assert got == [f"OK {w.hex()}" for w in want], (rule, got)
        lines = run([f"decx {rule} {_ARENA} {w.hex()}" for w in want + unresolved])
        assert [ln.split()[0] for ln in lines] == ["OK"] * len(lines), (rule, lines)
        assert [ln.split()[2] for ln in lines] == [w.hex() for w in want + unresolved], rule
        assert [int(ln.split()[3]) for ln in lines] == sels + [0] * len(unresolved), (rule, lines)
        # the attempt on the last allocated nothing it kept: the arena is the no-type case's
        assert lines[-1].split()[1] == lines[len(want)].split()[1], (rule, lines)
        assert run([f"encm {rule} 0"]) == ["ERR 4"], rule  # INTEGER's row under key 2 (Inner's)
    if run is None:
        return
    # DER carries the open type as its TLV and never a contained value: an encoder handed one
    # refuses it, and a decode -- into a struct whose `v_sel` starts as garbage -- leaves `v_sel` 0
    assert run([f"enc der {i}" for i in range(len(contained))]) == ["ERR 4"] * len(contained)
    assert run(["encm der 0"]) == ["ERR 4"]  # a TLV beside the contained value: still refused
    for v in contained:
        der = encode_tlv(kind.encode(v))
        line = run([f"decx der {_ARENA} {der.hex()}"])[0].split()
        assert line[0] == "OK" and line[2] == der.hex() and line[3] == "0", line
        assert decode_one(der)  # the oracle's DER, read back whole


def test_an_open_type_from_a_later_version_is_written_anew_and_sent_on_as_it_came():
    """What a later version added inside an open type (X.680 25.1) the decoder passes over, so C that
    writes the value it has read writes it without. The octets as they came are beside the value: with
    `_sel` set to 0, as a relay does, the encoder sends those."""
    text = (
        "C ::= CLASS {{ &id INTEGER UNIQUE, &Type }} WITH SYNTAX {{ &Type ID &id }}\n"
        "Rows C ::= {{ {{ Inner ID 1 }} }} Inner ::= SEQUENCE {{ a INTEGER (0..255), ...{} }}\n"
        "S ::= SEQUENCE {{ id C.&id ({{Rows}}), v C.&Type ({{Rows}}{{@id}}) }}\nEND"
    )
    ours, later = _HEAD + text.format(""), _HEAD + text.format(", b BOOLEAN")
    sent = "enc(rule, &v, out, sizeof out, &len) == 0 && len == n && !memcmp(out, in, n)"
    relay = f"v.v_sel == 1u && (v.v_sel = 0u, {sent})"
    run = _schema_codec(ours, "S", [COER, UPER, APER], probe=relay)
    if run is None:
        return
    value = {"id": 1, "v": _Contained({"a": 7})}
    longer = {"id": 1, "v": _Contained({"a": 7, "b": True})}
    for rule in ("coer", "uper", "aper"):
        known = tool.encode(_types(ours)["S"], value, rule).hex()
        came = tool.encode(_types(later)["S"], longer, rule).hex()
        got = [line.split() for line in run([f"dec {rule} {_ARENA} {came}"])]
        assert got[0][0] == "OK" and got[0][2:] == [known, "1"], (rule, came, got)


#: Types with a component whose DEFAULT, between `<<` and `>>`, has an open type in it, and values:
#: whether the component is at its DEFAULT.
_OPEN_DEFAULTS = {
    "INTEGER": (
        "R ::= SEQUENCE { e E <<DEFAULT {id 1, v INTEGER : 5}>>, z INTEGER }",
        [
            ({"z": 7}, True),
            ({"e": {"id": 1, "v": _Contained(5)}, "z": 7}, True),
            ({"e": {"id": 1, "v": _Contained(6)}, "z": 7}, False),
            ({"e": {"id": 2, "v": _Contained(True)}, "z": 7}, False),
        ],
    ),
    "NULL": (
        "R ::= SEQUENCE { e E <<DEFAULT {id 3, v NULL : NULL}>>, z INTEGER }",
        [
            ({"e": {"id": 3, "v": _Contained(_NULL)}, "z": 7}, True),
            ({"e": {"id": 3}, "z": 7}, False),
        ],
    ),
    "SEQUENCE": (
        "R ::= SEQUENCE { z INTEGER, ..., e E <<DEFAULT {id 4, v T : {x 300, y TRUE}}>> }",
        [
            ({"z": 7}, True),
            ({"e": {"id": 4, "v": _Contained({"x": 300, "y": True})}, "z": 7}, True),
            ({"e": {"id": 4, "v": _Contained({"x": 300, "y": False})}, "z": 7}, False),
        ],
    ),
    # A DEFAULT that leaves out a component whose own DEFAULT has the open type.
    "within": (
        "F ::= SEQUENCE { e E DEFAULT {id 1, v INTEGER : 5}, k INTEGER }\n"
        "R ::= SEQUENCE { f F <<DEFAULT {k 1}>>, z INTEGER }",
        [
            ({"z": 7}, True),
            ({"f": {"k": 1, "e": {"id": 1, "v": _Contained(5)}}, "z": 7}, True),
            ({"f": {"k": 1, "e": {"id": 1, "v": _Contained(4)}}, "z": 7}, False),
            ({"f": {"k": 2}, "z": 7}, False),
        ],
    ),
}
_OPEN_HEAD = """M DEFINITIONS AUTOMATIC TAGS ::= BEGIN
C ::= CLASS { &id INTEGER UNIQUE, &Type }
Rows C ::= { {&id 1, &Type INTEGER} | {&id 2, &Type BOOLEAN} | {&id 3, &Type NULL} | {&id 4, &Type T} }
T ::= SEQUENCE { x INTEGER, y BOOLEAN }
E ::= SEQUENCE { id C.&id ({Rows}), v C.&Type ({Rows}{@id}) OPTIONAL }
"""


def _open_default(name: str) -> None:
    """The generated codec of `_OPEN_DEFAULTS[name]` against the oracle. What is at its DEFAULT is
    not written; where it is, it is refused; and a decoder gives the DEFAULT in the octets of the
    rule it reads, so that what it read is encoded again as it was."""
    from bcir.asn1.cgen_der import DER

    body, rows = _OPEN_DEFAULTS[name]
    text = _OPEN_HEAD + body + "\nEND"
    plain = text.replace("<<", "").replace(">>", "")
    kind = _types(plain)["R"]
    sender = _types(re.sub("<<.*?>>", "OPTIONAL", text))["R"]  # one that writes a DEFAULT too
    run = _schema_codec(plain, "R", [COER, UPER, APER, DER], [value for value, _same in rows])
    if run is None:
        return
    for rule in ("coer", "uper", "aper", "der"):
        absent = tool.encode(kind, {"z": 7}, rule)
        for i, (value, same) in enumerate(rows):
            octets = tool.encode(kind, value, rule)
            assert (octets == absent) == same, (name, rule, value)
            typed = "Contained" in repr(value)  # which DER's encoder is not given (IF-5b)
            assert run([f"enc {rule} {i}"]) == (
                ["ERR 4"] if typed and rule == "der" else [f"OK {octets.hex()}"]
            ), (name, rule, value)
            for called in ("der", "der!") if rule == "der" else (rule,):
                got = run([f"dec {called} {_ARENA} {octets.hex()}"])[0].split()
                assert got[0] == "OK" and got[2] == octets.hex(), (name, called, value, got)
                if same and len(value) > 1:
                    sent = tool.encode(sender, value, rule).hex()
                    got = run([f"dec {called} {_ARENA} {sent}"])[0]
                    if called == "der":  # BER's reader takes what a sender may write (8.9.3 NOTE)
                        assert got.split()[0] == "OK" and got.split()[2] == octets.hex(), got
                    else:
                        assert got == "ERR 3", (name, called, value, got)


def test_a_default_with_an_open_type_in_it_is_each_rules_own():
    """The schema's DEFAULT has the open type's value in DER, and an encoding has it in the octets of
    its own rule (X.691 11.2, X.696 30): one C constant for each. The first three are by hand."""
    kind = _types(
        _OPEN_HEAD + _OPEN_DEFAULTS["INTEGER"][0].replace("<<", "").replace(">>", "") + "\nEND"
    )["R"]
    assert [tool.encode(kind, {"z": 7}, r).hex() for r in ("coer", "uper", "aper", "der")] == [
        "000107",
        "008380",
        "000107",
        "3003810107",
    ]
    _open_default("INTEGER")
    _open_default("NULL")


def test_an_additions_default_with_an_open_type_in_it_is_each_rules_own():
    _open_default("SEQUENCE")


def test_a_default_within_a_default_with_an_open_type_in_it_is_each_rules_own():
    _open_default("within")


def test_a_decoder_gives_the_default_an_open_type_has_in_its_own_rule():
    """INTEGER 5 is `01 05` under OER and PER and `02 01 05` under DER, BOOLEAN TRUE `ff`, `80` and
    `01 01 ff`, and it is the contained value too where the rule reads those: in the root, and where the
    message is of a version before the addition."""
    from bcir.asn1.cgen_der import DER

    integer = _OPEN_DEFAULTS["INTEGER"][0].replace("<<", "").replace(">>", "")
    root = {"coer": "000107", "uper": "008380", "aper": "000107", "der": "3003810107"}
    for body, sent, want in (
        (integer, root, (0x2011, 0x2011, 0x2011, 0x3020)),
        (integer.replace("id 1, v INTEGER : 5", "id 2, v BOOLEAN : TRUE"), root, (0x1FF2, 0x1802, 0x1802, 0x3010)),
        (
            "R ::= SEQUENCE { z INTEGER, ..., e E DEFAULT {id 2, v BOOLEAN : TRUE} }",
            {**root, "der": "3003800107"},
            (0x1FF2, 0x1802, 0x1802, 0x3010),
        ),
    ):  # fmt: skip
        kind = _types(f"{_OPEN_HEAD}{body}\nEND")["R"]
        run = _schema_codec(
            f"{_OPEN_HEAD}{body}\nEND",
            "R",
            [COER, UPER, APER, DER],
            probe="(v.e.v.n << 12) + (v.e.v.p[0] << 4) + v.e.v_sel",
        )
        for rule, hexed, value in zip(sent, sent.values(), want):
            assert tool.encode(kind, {"z": 7}, rule).hex() == hexed, (body, rule)
            if run is not None:
                got = run([f"decx {rule} {_ARENA} {hexed}"])[0].split()
                assert int(got[3]) == value, (body, rule, got)


def test_a_default_no_constant_can_hold_is_refused_by_name():
    """A DEFAULT with an open type that a component beside it tells the type of is a constant for each key
    (`test_asn1_cgen_forms`), and is refused where a generated decoder reads no key: from an enumerator, a
    number past 64 bits, and a component inside of one beside the DEFAULT. A value that leaves out a component
    for a DEFAULT with an open type is written for a rule, and for none it is refused."""
    from bcir.asn1.cgen import CModel, ValueWriter

    keyed = """K ::= CLASS { &id Key UNIQUE, &Type }
    Keyed K ::= { {&id one, &Type INTEGER} | {&id two, &Type BOOLEAN} }
    Key ::= ENUMERATED { one, two }
    """
    enumerator = (
        "R ::= SEQUENCE { id K.&id ({Keyed}), v K.&Type ({Keyed}{@id}) DEFAULT INTEGER : 5 }"
    )
    inside = """R ::= SEQUENCE { in SEQUENCE { id C.&id ({Rows}) },
      l SEQUENCE OF C.&Type ({Rows}{@in.id}) DEFAULT {INTEGER : 5} }"""
    number = "R ::= SEQUENCE { id C.&id ({Rows}), v C.&Type ({Rows}{@id}) DEFAULT INTEGER : 5 }"
    for body, wide in ((keyed + enumerator, False), (inside, False), (number, True)):
        types = _types(_OPEN_HEAD + body + "\nEND")
        try:
            generate(types, ["R"], prefix="t_", rules=[COER], wide=wide)
        except Asn1Error as refusal:
            assert "whose type is told by a component that this compiler reads no key from" in str(
                refusal
            ), refusal
        else:
            raise AssertionError(f"generated: {body}")
    text = _OPEN_DEFAULTS["INTEGER"][0].replace("<<", "").replace(">>", "")
    writer = ValueWriter(CModel(_types(_OPEN_HEAD + text + "\nEND"), ["R"], "t_"))
    try:
        writer.define("t_v", "R", {"z": 7})
    except Asn1Error as refusal:
        assert "each rule's own: name the rule" in str(refusal), refusal
    else:
        raise AssertionError("a DEFAULT's octets were written for no rule")


def test_a_constant_that_c_would_hold_as_another_value_is_refused():
    """Fewer octets than an array has, which C fills with zeros, or more, and a number past its C type, of which
    C keeps the low bits: each is refused by name. A number that is past its constraint alone is written, for an
    encoder to refuse."""
    from bcir.asn1.cgen import CModel, ValueWriter

    types = _types("""T DEFINITIONS AUTOMATIC TAGS ::= BEGIN
    Key ::= OCTET STRING (SIZE (4))
    Small ::= INTEGER (0..7)
    Kind ::= ENUMERATED { a (0), b (1) }
    Both ::= SEQUENCE { key Key, small Small OPTIONAL }
    END""")
    writer = ValueWriter(CModel(types, list(types), "t_"))
    for root, value, says in (
        ("Key", b"\x01\x02\x03", "cgen: value has 4 octets, not 3"),
        ("Key", b"\x01\x02\x03\x04\x05", "cgen: value has 4 octets, not 5"),
        ("Both", {"key": b""}, "cgen: key has 4 octets, not 0"),
        ("Small", 256, "cgen: value is uint8_t, which does not hold 256"),
        ("Small", -1, "cgen: value is uint8_t, which does not hold -1"),
        ("Kind", 1 << 32, "cgen: value is uint32_t, which does not hold 4294967296"),
    ):
        assert _said(writer.define, "v", root, value) == says, (root, value)
    assert not writer.decls
    for root, value, data in (
        ("Key", b"\x01\x02\x03\x04", "{.value = {{0x01, 0x02, 0x03, 0x04}}}"),
        ("Small", 255, "{.value = 255LL}"),
        ("Kind", 1, "{.value = 1u}"),
    ):
        assert writer.define("v", root, value).splitlines()[-1].endswith(f" v = {data};"), root


def test_a_default_that_nothing_tells_the_type_of_is_ders_alone():
    """What an open type has in a DEFAULT are the module's octets, DER's; where no table tells of which type they are, no
    other rule has any for that value. DER's codec has the DEFAULT, and none is generated for a rule that has not."""
    from bcir.asn1.cgen_der import DER

    text = f"{_OPEN_HEAD}R ::= SEQUENCE {{ v C.&Type DEFAULT INTEGER : 5, n INTEGER }}\nEND"
    for rule in (COER, UPER, APER):
        try:
            generate(_types(text), ["R"], prefix="t_", rules=[rule])
        except Asn1Error as refusal:
            words = (
                f"nothing tells which of its values that is, for {rule} to have octets of its own"
            )
            assert words in str(refusal), refusal
        else:
            raise AssertionError(f"generated for {rule}")
    run = _schema_codec(
        text,
        "R",
        [DER],
        [{"n": 1}, {"v": b"\x02\x01\x05", "n": 1}],
        probe="(v.v.n << 8) + v.v.p[2]",
    )
    if run is not None:
        assert run(["enc der 0", "enc der 1"]) == ["OK 3003810101"] * 2
        assert run([f"decx der {_ARENA} 3003810101"])[0].split()[2:] == ["3003810101", str(0x305)]
        assert run([f"dec der! {_ARENA} 3008a003020105810101"]) == ["ERR 3"]


def test_an_open_type_that_no_component_beside_it_tells_stays_octets():
    """X.682 10.10: the referenced component may be within another, or outside of the SEQUENCE. The
    generated C reads a key beside the open type alone, not one of the same name that is no key of it, and
    carries the octets of any other as they are;
    where all the rows that a key selects have one type, that is the type."""
    text = """M DEFINITIONS AUTOMATIC TAGS ::= BEGIN
C ::= CLASS { &id INTEGER, &n INTEGER, &Type }
Rows C ::= { {&id 1, &n 1, &Type INTEGER} | {&id 1, &n 2, &Type INTEGER} | {&id 2, &n 1, &Type BOOLEAN}
  | {&id 3, &n 1, &Type BOOLEAN} | {&id 3, &n 2, &Type NULL} }
R ::= SEQUENCE {
  a SEQUENCE { id C.&id ({Rows}) },
  down C.&Type ({Rows}{@a.id}),
  in SEQUENCE { id C.&id ({Rows}), up C.&Type ({Rows}{@id}), k BOOLEAN },
  id C.&id ({Rows}),
  one C.&Type ({Rows}{@id}) }
END"""
    kind = _types(text)["R"]
    values = [
        {"a": {"id": 2}, "down": _Contained(True), "in": {"id": 2, "up": _Contained(300), "k": True},
         "id": 1, "one": _Contained(300)},
        {"a": {"id": 1}, "down": _Contained(9), "in": {"id": 2, "up": b"\x00", "k": False}, "id": 3, "one": b"\x00"},
    ]  # fmt: skip
    header = generate(_types(text), ["R"], prefix="t_", rules=[COER]).header
    assert [f"{name}_sel" in header for name in ("down", "up", "one")] == [False, False, True]
    rules = ("coer", "uper", "aper")
    given = [as_octets(kind, value, tool.carrier(rule)) for rule in rules for value in values]
    run = _schema_codec(text, "R", [COER, UPER, APER], given, probe="v.one_sel")
    for k, rule in enumerate(rules):
        want = [tool.encode(kind, value, rule) for value in values]
        back = [tool.decode(kind, octets, rule) for octets in want]
        assert [value["down.resolved"] for value in back] == [True, 9]
        assert [value["in"].get("up.resolved") for value in back] == [300, None]
        assert [value.get("one.resolved") for value in back] == [300, None]  # 3 has two types
        if run is None:
            continue
        assert run(f"enc {rule} {2 * k + i}" for i in range(2)) == [f"OK {w.hex()}" for w in want]
        lines = [ln.split() for ln in run(f"decx {rule} {_ARENA} {w.hex()}" for w in want)]
        assert [(ln[0], ln[2], ln[3]) for ln in lines] == [
            ("OK", w.hex(), sel) for w, sel in zip(want, ("1", "0"))
        ], (rule, lines)


#: X.691 16.6, 17.3, 20.4 and 30.4: one extensible SIZE of each kind PER writes a count for, a
#: fixed root among them (17.6's two octets, written bare inside the root).
_EXT_SIZES = (
    "E ::= SEQUENCE { b BIT STRING (SIZE (1..8, ...)), o OCTET STRING (SIZE (2, ...)),"
    " p PrintableString (SIZE (1..5, ...)), l SEQUENCE (SIZE (1..3, ...)) OF INTEGER (0..7),"
    " q OCTET STRING (SIZE (0..3, ...)) }\n"
)


def test_an_extensible_size_is_the_oracles_inside_and_outside_its_root():
    """The extension bit, then the root's form inside the root and the unconstrained form outside
    it, for a BIT STRING, an OCTET STRING (a fixed root among them), a known-multiplier string and a
    SEQUENCE OF: the generated UPER and APER codecs write the oracle's octets and read them back,
    and refuse a count inside the root written after the bit -- a second spelling the oracle
    refuses (`per._size_verdict`). COER, which no SIZE extensibility reaches (X.696 8.3.?), writes
    the oracle's octets for the same values."""
    from bcir.asn1 import per
    from bcir.asn1.oer import encode_oer
    from bcir.asn1.values import BitString

    text = _HEAD + _EXT_SIZES + "END"
    kind = _types(text)["E"]
    inside = {"b": BitString(b"\xa0", 5), "o": b"\x01\x02", "p": "abc", "l": [1, 2], "q": b"\x09"}
    values = [
        inside,
        {**inside, "b": BitString(b"\xff\xf0", 4)},
        {**inside, "o": b"\x01\x02\x03\x04\x05"},
        {**inside, "p": "abcdefghi"},
        {**inside, "l": [1, 2, 3, 4, 5]},
        {**inside, "q": bytes(300)},
        {"b": BitString(b"\x80", 7), "o": b"", "p": "", "l": [], "q": b""},
    ]
    run = _schema_codec(text, "E", [COER, UPER, APER], values)
    variants = {"uper": per.PerVariant.UNALIGNED, "aper": per.PerVariant.ALIGNED}
    want = {r: [per.encode_per(kind, v, variant=x) for v in values] for r, x in variants.items()}
    want["coer"] = [encode_oer(kind, v) for v in values]
    # a count inside the root written after the extension bit, with a free length -- two octets
    # of an OCTET STRING, two elements of a SEQUENCE OF: values the root takes, so no canonical
    # encoding spells them this way
    lone = {
        "X": "X ::= OCTET STRING (SIZE (1..4, ...))",
        "Y": "Y ::= SEQUENCE (SIZE (1..4, ...)) OF BOOLEAN",
    }
    second = {}
    for name, line in lone.items():
        kind1 = _types(_HEAD + line + "\nEND")[name]
        for rule, variant in variants.items():
            w = per.BitWriter(variant)
            w.put_bit(1)
            w.align()
            w.put_octets(b"\x02")
            if name == "X":
                w.put_octets(b"\x01\x02")
            else:
                w.put_bit(1)
                w.put_bit(0)
            second[name, rule] = w.to_bytes()
            try:
                per.decode_per(second[name, rule], kind1, variant=variant)
                raise AssertionError(f"the oracle read {second[name, rule].hex()} as {name}")
            except Asn1Error:
                pass
    if run is None:
        return
    for rule, octets in want.items():
        got = run([f"enc {rule} {i}" for i in range(len(values))])
        assert got == [f"OK {w.hex()}" for w in octets], (rule, got)
        lines = run([f"dec {rule} {_ARENA} {w.hex()}" for w in octets])
        assert [ln.split()[0] for ln in lines] == ["OK"] * len(octets), (rule, lines)
        assert [ln.split()[2] for ln in lines] == [w.hex() for w in octets], rule
    for name, line in lone.items():
        lone_run = _schema_codec(_HEAD + line + "\nEND", name, [UPER, APER])
        for rule in variants:
            got = lone_run([f"dec {rule} {_ARENA} {second[name, rule].hex()}"])
            assert got == ["ERR 3"], (name, rule, got)


def test_an_enumerated_addition_is_the_oracles_on_every_rule():
    """X.691 14.3 in the generated C: an extensible ENUMERATED's addition is the extension bit and
    its index among the additions as a normally small number -- the oracle's octets under UPER and
    APER both ways, the 63rd addition the last in 11.6.1's six bits and the 64th taking 11.6.2's form -- a root value keeps the bit zero, an
    index past this version's additions is a limit (`P_E_LIMIT`, an enumerator a newer version
    added), a 6-bit index written in 11.6.2's form is refused, and COER and DER, which carry the
    number, write the oracle's octets for the same values."""
    from bcir.asn1 import per
    from bcir.asn1.cgen_der import DER
    from bcir.asn1.oer import encode_oer
    from bcir.asn1.tlv import encode_tlv

    adds = ", ".join(f"x{i}({100 + i})" for i in range(70))
    text = (
        _HEAD
        + f"E ::= ENUMERATED {{ a(0), z(9), ..., {adds} }}\nS ::= SEQUENCE {{ e E, f BOOLEAN }}\nEND"
    )
    kind = _types(text)["S"]
    values = [{"e": e, "f": e % 2 == 0} for e in (0, 9, 100, 101, 163, 164, 169)]
    run = _schema_codec(text, "S", [COER, UPER, APER, DER], values)
    variants = {"uper": per.PerVariant.UNALIGNED, "aper": per.PerVariant.ALIGNED}
    want = {r: [per.encode_per(kind, v, variant=x) for v in values] for r, x in variants.items()}
    want["coer"] = [encode_oer(kind, v) for v in values]
    want["der"] = [encode_tlv(kind.encode(v)) for v in values]
    # the 70th addition is past a 69-addition version's: its encoding, read by a decoder without it
    past = _types(_HEAD + f"E ::= ENUMERATED {{ a(0), z(9), ..., {adds}, x70(170) }}\n"
                  "S ::= SEQUENCE { e E, f BOOLEAN }\nEND")["S"]  # fmt: skip
    newer = {r: per.encode_per(past, {"e": 170, "f": True}, variant=x) for r, x in variants.items()}
    long_six = {}  # index 5 in 11.6.2's form: 1, then 1, then a semi-constrained 5
    for rule, variant in variants.items():
        w = per.BitWriter(variant)
        w.put_bit(1)
        w.put_bit(1)
        per._encode_semi_constrained(w, 5, 0)
        w.put_bit(1)  # f
        long_six[rule] = w.to_bytes()
    if run is None:
        return
    for rule, octets in want.items():
        got = run([f"enc {rule} {i}" for i in range(len(values))])
        assert got == [f"OK {w.hex()}" for w in octets], (rule, got)
        lines = run([f"dec {rule} {_ARENA} {w.hex()}" for w in octets])
        assert [ln.split()[2] for ln in lines] == [w.hex() for w in octets], (rule, lines)
    for rule in variants:
        assert run([f"dec {rule} {_ARENA} {newer[rule].hex()}"]) == ["ERR 5"], rule
        assert run([f"dec {rule} {_ARENA} {long_six[rule].hex()}"]) == ["ERR 3"], rule


_WIDE = """W ::= SEQUENCE { a INTEGER, b INTEGER OPTIONAL, c SEQUENCE OF INTEGER, d INTEGER (0..255) }
V ::= SEQUENCE { a INTEGER }
"""


def test_a_wide_integer_is_the_oracles_on_every_rule():
    """`wide`: an unconstrained INTEGER, which no bound limits, as its minimal two's complement
    octets -- an X.509 serial number's twenty, or more. On COER, UPER, APER and DER the generated
    codecs write the oracle's octets for values past 64 bits, negative ones and each octet
    boundary, and read them back; a constrained INTEGER keeps its C integer. A spelling with more
    octets than the value needs, or none, is refused on the way in as the oracle refuses it, and a
    value so held is refused on the way out (X.690 8.3.2, X.691 12.2.6, X.696 10.4 and 31.4)."""
    from bcir.asn1 import per
    from bcir.asn1.cgen_der import DER
    from bcir.asn1.codec import Strictness
    from bcir.asn1.tlv import decode_one, encode_tlv
    from bcir.asn1.oer import OerRules, decode_oer, encode_oer

    text = _HEAD + _WIDE + "END"
    kinds = _types(text)
    edges = [0, -1, 127, 128, -128, -129, 2**63 - 1, 2**63, -(2**63), -(2**63) - 1, 2**64]
    values = [
        {"a": 2**159 + 12345, "b": -(2**100), "c": edges, "d": 7},
        {"a": 0, "c": [], "d": 255},
        {"a": -(2**1000), "b": 2**1000, "c": [2**4000], "d": 0},
    ]
    variants = {"uper": per.PerVariant.UNALIGNED, "aper": per.PerVariant.ALIGNED}
    want = {
        r: [per.encode_per(kinds["W"], v, variant=x) for v in values] for r, x in variants.items()
    }
    want["coer"] = [encode_oer(kinds["W"], v) for v in values]
    want["der"] = [encode_tlv(kinds["W"].encode(v)) for v in values]
    header = generate(kinds, ["W"], prefix="t_", rules=[COER], wide=True).header
    assert "t_octets a;" in header and "uint8_t d;" in header
    narrow = generate(kinds, ["W"], prefix="t_", rules=[COER]).header
    assert "int64_t a;" in narrow  # without `wide`, the bounded C integer it was
    # Non-minimal and empty spellings of V's one INTEGER, rule by rule; the oracle refuses each.
    loose = {
        "coer": ["020001", "02ff80", "00"],
        "uper": ["020001", "02ff80", "00"],
        "aper": ["020001", "02ff80", "00"],
        "der": ["300480020001", "30048002ff80", "30028000"],  # AUTOMATIC TAGS: [0]
    }
    oracle_reads = {
        "coer": lambda b: decode_oer(kinds["V"], b, rules=OerRules.CANONICAL),  # X.696 31.4
        "uper": lambda b: per.decode_per(b, kinds["V"], variant=variants["uper"]),
        "aper": lambda b: per.decode_per(b, kinds["V"], variant=variants["aper"]),
        "der": lambda b: kinds["V"].decode(
            decode_one(b), strictness=Strictness.BER
        ),  # 8.3.2 binds BER too
    }
    for rule, read in oracle_reads.items():
        for spelling in loose[rule]:
            try:
                read(bytes.fromhex(spelling))
            except Asn1Error:
                continue
            raise AssertionError(f"the oracle read {spelling} under {rule}")
    run = _schema_codec(text, "W", [COER, UPER, APER, DER], values, wide=True)
    if run is None:
        return
    for rule, octets in want.items():
        got = run([f"enc {rule} {i}" for i in range(len(values))])
        assert got == [f"OK {w.hex()}" for w in octets], (rule, got)
        lines = run([f"dec {rule} {_ARENA} {w.hex()}" for w in octets])
        assert [ln.split()[0] for ln in lines] == ["OK"] * len(octets), (rule, lines)
        assert [ln.split()[2] for ln in lines] == [w.hex() for w in octets], rule
    lone = _schema_codec(_HEAD + _WIDE + "END", "V", [COER, UPER, APER, DER], [{"a": 5}], wide=True)
    for rule, spellings in loose.items():
        assert lone([f"dec {rule} {_ARENA} {x}" for x in spellings]) == ["ERR 3"] * len(
            spellings
        ), rule
    for statement in ("m.a.n = 0u;", "static const uint8_t z[2] = {0, 1}; m.a.p = z; m.a.n = 2u;"):
        held = _schema_codec(
            _HEAD + _WIDE + "END",
            "V",
            [COER, UPER, APER, DER],
            [{"a": 5}],
            mutate=statement,
            wide=True,
        )
        assert held([f"encm {r} 0" for r in ("coer", "uper", "aper", "der")]) == ["ERR 4"] * 4, (
            statement
        )

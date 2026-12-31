#!/usr/bin/env python3
"""Require real C and C++ answers. Never substitute the reference on refusal."""

import argparse
import ctypes as ct
import json
import random
import tempfile
from pathlib import Path

import native_build as build
import native_tables as nt
import collate
import fetch
import idna
import normalize
import security
import segment
import text_checks
import ucd
import wire
from bcir.asn1.length import decode_length, encode_length
from bcir.hosted.training import unicode_native as native
from bcir.hosted.training.bpe import BytePairTokenizer, token_source_from_corpus
from bcir.hosted.training.data import DataPreparationSpec, RawDocument, prepare_corpus
from bcir.hosted.training.unicode_idna import Options
from bcir.tests.test_unicode_training import _fixture, _RAW
from embed_chunks import LexicalHashProvider


def check(ok, where):
    if not ok:
        raise ValueError(f"native Unicode mismatch at {where!a}")


def refuses(f, *args, **kw):
    try:
        f(*args, **kw)
    except ValueError:
        return
    raise ValueError(f"unexpected native acceptance by {f.__name__}")


def load(directory):
    receipt = json.loads((directory / "receipt.json").read_text(encoding="utf-8"))
    binary = (directory / "libbcir_unicode.so").resolve()
    check(build.sha(binary.read_bytes()) == receipt["library_sha256"], "library")
    lib = native.library(binary)
    check(build.schema_check(lib) == receipt["schema"], "PORT-9")
    image = (directory / "unicode.bin").read_bytes()
    der = (directory / "records.der").read_bytes()
    check(build.sha(der) == receipt["records_sha256"], "DER receipt")
    return (
        native.NativeUnicode(
            lib, image, receipt["image_sha256"], der, generation=receipt["generation"]
        ),
        image,
        der,
    )


def index_source(e):
    manifest, files = fetch.verified(profile="characters")
    data = files["UnicodeData.txt"]
    pin = json.loads(manifest)["files"]["UnicodeData.txt"]["sha256"]
    expanded = 0
    count = 0
    for row, expected in zip(e.source(data, pin), ucd._spans(data), strict=True):
        check((row.first, row.last) == (expected.first, expected.last), expected.line)
        fields = data[row.offset : row.offset + row.length].split(b";")
        name = expected.name or b"<" + expected.stem + b", First>"
        check(
            int(fields[0], 16) == row.first
            and fields[1] == name
            and tuple(fields[2:]) == expected.properties,
            expected.line,
        )
        expanded += row.last - row.first + 1
        count += 1
    check((count, expanded) == (40555, 299382), "character source")
    refuses(e.source, data, "0" * 64)
    rows = data.splitlines(keepends=True)
    opening = next(i for i, line in enumerate(rows) if b", First>" in line)
    for bad in (
        rows[0] * 2,
        rows[0][1:],
        rows[opening],
        rows[opening + 1],
        rows[opening] + rows[opening + 1].replace(b", Last>", b"X, Last>"),
        rows[0].replace(b";0;", b";256;", 1),
    ):
        refuses(e.source, bad, build.sha(bad))
    print(f"UnicodeData: {count} indexed spans, {expanded} explicit ages and classes")


def records(e, source, raw):
    aliases = fetch.alias_index()
    for i, (lo, hi, name) in enumerate(ucd.block_ranges(fetch.verified()[1]["Blocks.txt"]), 1):
        check(e.alias("b", str(i)) == name, ("block", i))
        for p in (lo, hi):
            if not 0xD800 <= p <= 0xDFFF:
                check(e.lookup(p)[17] == i, p)
    for lo, hi, age in ucd.age_ranges(fetch.verified(profile="characters")[1]["DerivedAge.txt"]):
        major, minor = map(int, age.split(b"."))
        for p in (lo, hi):
            if not 0xD800 <= p <= 0xDFFF:
                check(e.lookup(p)[8] >> 20 == major * 16 + minor, ("age", p))
    for _, symbol in aliases.properties.items():
        for key in (symbol.short, symbol.long, *symbol.extra):
            check(e.alias("p", key) == symbol.short, key)
    for (scope, _), value in aliases.values.items():
        for key in (value.short, value.long, *value.extra):
            ref = aliases.value(scope, key)
            check(e.alias(scope, key) == (ref.short if ref else None), (scope, key))
    for item in aliases.by_name.values():
        check(e.alias("n", item.name) == f"{item.point}/{item.kind}/{item.name}", item)
    for key in ("000230.00", "23_0", "00.01", "-230", "Is230", "0", "214.0"):
        value = aliases.value("ccc", key)
        check(e.alias("ccc", key) == (value.short if value else None), key)
    check(e.lookup(0x2FE0)[17] == 0 and e.field(0x1F600, 15) is None, "missing")
    check(raw == wire.encode(source) and e.canonical_records(raw) == raw, "generation bytes")
    _, offset = decode_length(raw, 1)
    ber = b"\x30\x80" + raw[offset:] + b"\x00\x00"
    refuses(e.canonical_records, ber)
    check(e.canonical_records(ber, allow_ber=True) == raw, "BER re-emission")
    for bad in (raw[:-1], raw + b"\x00", raw[:-1] + bytes([raw[-1] ^ 1])):
        refuses(e.canonical_records, bad)
    if source.profile == nt.unicode_profiles.HANGUL_STORAGE.profile:
        values = wire.der.decode_shards(raw)
    else:
        check_nested_ber(e, raw, ber, offset)
        values = wire.der.decode_catalog(raw, paged=len(source.characters) > wire.der.MAX_RECORDS)
    check_fields(e, source, raw, values)


def shard_index(e, raw):
    """Test the C directory checks independently of a stale outer digest."""
    from bcir.tests.test_asn1_unicode import shard_fixture
    from unicode.hangul_storage_checks import malformed_shards

    if e.generation != nt.unicode_profiles.HANGUL_STORAGE.generation:
        # The normal CI build uses Latin. Cover the third root there too.
        _, raw = shard_fixture()
    envelope = wire.der.MODULE.decode(wire.der.SHARDS, raw)
    manifest = wire.der.MODULE.decode(wire.der.MANIFEST, envelope["manifest"])
    rows = (native.Record * manifest["rows"])()

    def index(data, capacity):
        # A private copy of the header keeps the live engine immutable.
        header = (native.U * 50).from_buffer_copy(e._image)
        header[24:32] = nt.words(bytes.fromhex(build.sha(data)))
        view = native.View.from_buffer_copy(e.view)
        view.header = ct.addressof(header)
        written = ct.c_size_t()
        status = e.lib.bcir_uc_records(
            ct.byref(view), data, len(data), rows, capacity, ct.byref(written)
        )
        return status, written.value

    check(index(raw, len(rows)) == (0, len(rows)), "shard index")
    check(index(raw, len(rows) - 1) == (2, 0), "short shard index")
    for broken in malformed_shards(manifest, envelope["payload"]):
        check(index(broken, len(rows)) == (1, 0), "malformed shard directory")


def check_nested_ber(e, raw, ber, offset):
    first, body = decode_length(raw, offset + 1)
    check(first.value is not None, "definite first record")
    length = first.value
    nested = (
        ber[:2]
        + b"\x30\x80"
        + raw[body : body + length]
        + b"\x00\x00"
        + raw[body + length :]
        + b"\x00\x00"
    )
    refuses(e.canonical_records, nested)
    check(e.canonical_records(nested, allow_ber=True) == raw, "nested BER")


def check_fields(e, source, raw, values):
    check(
        len(values) == e._count.value == nt.unicode_profiles.catalog_pin(e.generation).count,
        "catalog extent",
    )
    for i, (record, oracle) in enumerate(zip(source.characters, values, strict=True)):
        cp = record.code_point
        r = e.lookup(cp)
        index = e._index[i]
        check(
            (index.point, r[1] & 255, nt.SCRIPT[r[18]], r[17] - 1)
            == (cp, record.ccc, record.script, wire.BLOCK_INDEX[record.block]),
            cp,
        )
        check((r[24] - 1 if r[24] else cp) == oracle["confusableClass"], ("class", cp))
        check(
            (r[19] | (r[20] << 32)) == nt.mask(record.properties, wire.PROPERTIES),
            ("properties", cp),
        )
        # Reconstruct each record from independent native tagged reads and
        # compare with the canonical value, including absent optionals.
        fields = bytearray()
        for tag in (*range(13), *range(14, 19)):
            value = e.field(cp, tag)
            if value is None:
                continue
            fields.append((0xA0 if tag in (6, 8, 9, 11, 12, 14, 16, 17) else 0x80) + tag)
            fields.extend(encode_length(len(value)))
            fields.extend(value)
        encoded = b"\x30" + encode_length(len(fields)) + fields
        check(encoded == raw[index.offset : index.offset + index.length], ("record", cp))
    print(f"Catalog: 346 blocks, {len(values)} DER records, all field tags, aliases and ages")


def normalization(e, u):
    profile = normalize.parse(fetch.verified(profile="normalization")[1])
    for vector in profile.vectors:
        for op, targets in normalize._IDENTITIES.items():
            for i, target in enumerate(targets):
                got = e.run(op, vector.columns[i])
                check(got == vector.columns[target], (op, vector.line, i))
            if vector.line % 29 == 0:
                text = vector.columns[0]
                check(
                    e.run("quick", text, nt.FORMS.index(op))
                    == ("YMN".index(u.quick_check(op, text)),),
                    vector.line,
                )
                check(e.run(op, text, 32) == vector.columns[targets[0]], ("full", vector.line))
    for field, op in ((u.folding, "fold"), (u.nfkc_cf, "NFKC_CF")):
        for cp, value in field.items():
            check(e.run(op, chr(cp)) == value, (op, cp))
    for s in ("A\u0315\u0300", "\u1100\u1161\u11a8", "\u0301\u0323" * 4096, "a\u00ad\u0301"):
        for op in nt.FORMS:
            check(e.run(op, s) == u.normalize(op, s), ("long run", op))
        check(e.run("NFKC_CF", s) == u.nfkc_casefold(s), "NFKC_CF")
    print(
        f"Normalization: {20 * len(profile.vectors)} identities, {len(u.folding)} folds, {len(u.nfkc_cf)} NFKC_CF"
    )


def collation(e, engine):
    files = fetch.verified(profile="collation")[1]
    for name, count in collate.SUITES.items():
        shifted = name == fetch.SHORT[1]
        op = "shifted" if shifted else "key"
        invalid = total = 0
        for line, text in collate.vectors(name, files[name]):
            total += 1
            if 0xD800 <= ord(text[0]) <= 0xDFFF:
                refuses(e.run, op, text.encode("utf-8", "surrogatepass"))
                invalid += 1
            else:
                check(e.run(op, text) == engine.sort_key(text, shifted=shifted), (name, line))
        check(total == count and invalid == 30, name)
        print(f"{name}: {total - invalid} exact keys and {invalid} non-scalar refusals")


def domains(e, source):
    s = source.security
    for text in s.profile.mapping:
        check(e.run("internal", text) == s.internal_skeleton(text), text)
        if s.ltr[ord(text)]:
            check(e.run("skeleton", text) == s.skeleton(text), text)
        else:
            refuses(e.run, "skeleton", text)
    for text in (
        "foo",
        "λ",
        "pаypal",
        "a茶",
        "user١2",
        "aב",
        "a\u0301",
        "äदेव",
        "ไทย",
        "a\u200d",
        "中国",
        "한글",
    ):
        level = security.LEVELS.index(s.restriction_level(text)) + 1
        mixed = s.mixed_numbers(text)
        check(
            e.run("identifier", text)
            == (level, mixed, s.mixed_script(text), level <= 3 and not mixed),
            text,
        )
    for text in ("", "2a", ".ab"):
        refuses(e.run, "identifier", text)
    vectors = idna.parse(fetch.verified(profile="idna")[1])[-1]
    for line, text, u, a in vectors:
        if any(0xD800 <= ord(c) <= 0xDFFF for c in text):
            for op in ("ToUnicode", "ToASCII"):
                refuses(e.run, op, text.encode("utf-8", "surrogatepass"))
            continue
        check(e.run("ToUnicode", text, 15) == u, ("ToUnicode", line))
        check(e.run("ToASCII", text, 31) == a, ("ToASCII", line))
    for text in ("A_B.", "xn--", "faß.de", "a\u200cb", "א.123", "abc--xyz.com", "xn--bcher-kva"):
        for flags in range(32):
            opts = Options(
                use_std3_ascii_rules=bool(flags & 1),
                check_hyphens=bool(flags & 2),
                check_bidi=bool(flags & 4),
                check_joiners=bool(flags & 8),
            )
            check(
                e.run("ToASCII", text, flags)
                == source.idna.ascii_result(text, opts, verify_dns_length=bool(flags & 16)),
                (text, flags),
            )
        payload = e.run("punycode", text)
        check(
            payload == text.encode("punycode").decode() and e.run("unpunycode", payload) == text,
            text,
        )
    for bad in ("-", "a!", "z" * 10000, "a" * 4097 + "-"):
        refuses(e.run, "unpunycode", bad)
    print(
        f"Security: {len(s.profile.mapping)} confusables, {len(vectors)} IDNA rows and all option masks"
    )


def breaks(e):
    table = segment.parse(fetch.verified(profile="segment")[1])
    for kind, rows in (("grapheme", table.grapheme_tests), ("word", table.word_tests)):
        cuts = 0
        for line, text, positions in rows:
            data = text.encode()
            want = [(i, len(text[:i].encode())) for i in positions]
            for i in range(len(data) + 1):
                check(
                    list(e.boundaries((data[:i], b"", data[i:]), kind=kind)) == want,
                    (kind, line, i),
                )
                cuts += 1
            check(list(e.boundaries((bytes([x]) for x in data), kind=kind)) == want, (kind, line))
        for invalid in (b"\x80", b"\xc0\x80", b"\xed\xa0\x80", b"\xf0\x9f", b"\xf4\x90\x80\x80"):
            refuses(list, e.boundaries([invalid], kind=kind))
            refuses(e.run, "NFC", invalid)
        check(list(e.boundaries([b""], kind=kind)) == [], kind)
        print(f"{kind}: {len(rows)} vectors, {cuts} splits plus byte-at-a-time")


def training(e):
    rng = random.Random(846)
    texts = [
        _RAW,
        "e\u0301 é \t\r\n中中",
        "aaaaaa",
        "abababa",
        "😺🇨🇦👩\u200d💻",
        "नमस्ते",
        "АԲ Σς",
        "abc!\x00 \n \u200b",
        "عربي",
        "a" * 130,
    ]
    texts += ["".join(rng.choices("ab abc\r\nñß😺क\u0308", k=70)) for _ in range(32)]
    docs = [RawDocument(str(i), t, "fixture", "CC0", f"{i:064x}") for i, t in enumerate(texts)]
    spec = DataPreparationSpec(("CC0",), validation_permyriad=0)
    first = RawDocument("doc", _RAW, "fixture", "CC0", "a" * 64)
    check(prepare_corpus([first], spec, native=e) == _fixture(), "pinned corpus")
    corpus = prepare_corpus(docs, spec)
    check(corpus == prepare_corpus(docs, spec, native=e), "native corpus")
    for text in texts + ["a\u00ad  STRAẞE", "\u200b\u001c\u00a0a \t b\r\nc\u2002"]:
        check(e.run("lexical", text) == LexicalHashProvider._normalize_text(text), "lexical")
    for size in (260, 264, 291, 384):
        model = BytePairTokenizer.train(texts, vocab_size=size, min_frequency=1)
        actual = BytePairTokenizer.train(texts, vocab_size=size, min_frequency=1, native=e)
        check(model.to_json() == actual.to_json(), ("fit", size))
        source = token_source_from_corpus(corpus, model)
        got = token_source_from_corpus(corpus, actual, native=e)
        check(
            source.manifest == got.manifest
            and source._ids == got._ids
            and source.batch(3, 4, 32) == got.batch(3, 4, 32),
            ("token source", size),
        )
        for strategy in ("passes", "heap", "auto"):
            codec = e.tokenizer(model, strategy=strategy)
            for text in [*texts, "", "a" * 4097, "é" * 2197]:
                tokens = codec.encode(text, add_bos=True, add_eos=True)
                check(
                    tokens == model.encode(text, add_bos=True, add_eos=True),
                    ("encode", size, strategy),
                )
                check(codec.decode(tokens) == model.decode(tokens), "decode")
            for bad in ([3], [260 + size], [-1], [4 + 0x80]):
                refuses(codec.decode, bad)
    repeated = BytePairTokenizer(((101, 102, 260), (101, 102, 261), (260, 260, 262)))
    check(e.tokenizer(repeated).encode("abab") == [262], "duplicate pair")
    refuses(e.tokenizer, BytePairTokenizer((), normalization="NFC+LF"))
    refuses(e.fit, texts, vocab_size=266, work=1)
    refuses(e.tokenizer, BytePairTokenizer(((1, 2, 260),)))
    refuses(e.run, "quick", "a", 4)
    refuses(e.run, "NFC", "a", 1)
    refuses(e.run, "NFC", b"\xf0\x80\x80\x80")
    print(
        "Training: prepared corpus, lexical rev 2, four fits, both rank strategies, IDs, manifests and batches"
    )


def layouts(e, image, der):
    cold = nt.words(image)
    if cold[5]:
        del cold[-cold[5] :]
    cold[4] = cold[5] = 0
    starts = cold[50 : 50 + nt.WIDTH * cold[1] : nt.WIDTH]
    for bits in build.SHIFTS:
        data = build.layout(e.lib, cold, bits)
        candidate = native.NativeUnicode(e.lib, data, build.sha(data), generation=e.generation)
        for point in (0, 127, 128, 255, 0xD7FF, 0xE000, 0x10FFFF, *starts[::97]):
            if not 0xD800 <= point <= 0xDFFF:
                check(candidate.lookup(point) == e.lookup(point), ("layout", bits, point))
        check(candidate.run("NFC", _RAW) == e.run("NFC", _RAW), bits)
    # Rehash mutations to exercise admission independently of the outer pin.
    for i in (0, 1, 3, 4, 6, 8, 16, 50, 52, len(data) // 4 - 1):
        changed = nt.words(data)
        changed[i] ^= 0xFFFFFFFF
        buf = changed.tobytes()
        refuses(native.NativeUnicode, e.lib, buf, build.sha(buf), generation=e.generation)
    refuses(native.NativeUnicode, e.lib, image, "0" * 64, generation=e.generation)
    refuses(native.NativeUnicode, e.lib, image, e.digest, der[:-1], generation=e.generation)
    if e.generation != nt.unicode_profiles.LATIN.generation:
        refuses(native.NativeUnicode, e.lib, image, e.digest, der)
    codec = e.tokenizer(BytePairTokenizer(()))
    e.registry.setp("uc_tables[0]", 1)
    refuses(codec.encode, "ASCII")
    refuses(e.fit, ["x"], vocab_size=260)
    refuses(e.lookup, 65)
    refuses(e.run, "NFC", "x")
    print("Registry: range search and nine page sizes, integrity, offsets and R11 stale bindings")


def probes(e):
    """Small independent witnesses shared by the full gate and the RED sweep."""

    def witness(group, expected, fn, *args):
        try:
            check(fn(*args) == expected, group)
        except ValueError as exc:
            raise SystemExit(f"Native Unicode gate: FAILED\n  - {group}: {exc}") from exc

    witness("der", b"LATIN CAPITAL LETTER A", e.field, 65, 15)
    witness("normalize", "é", e.run, "NFC", "e\u0301")
    witness("segment", [(0, 0), (2, 3)], list, e.boundaries([b"e\xcc", b"\x81"]))
    witness("fold", "strasse", e.run, "fold", "Straße")
    witness("idna", ("xn--bcher-kva.de", False), e.run, "ToASCII", "bücher.de", 31)
    model = BytePairTokenizer(((101, 102, 260), (101, 102, 261)))
    witness(
        "text", "é\n", lambda: e.tokenizer(model).pipeline((b"e\xcc", b"\x81\r", b"\n")).normalized
    )
    witness("rank", [260], e.tokenizer(model).encode, "ab")
    witness("fit", ((101, 102, 260),), lambda: e.fit(["cdcd", "abab"], vocab_size=261).merges)
    witness("lookup", 1, lambda: e.lookup(65)[17])
    print("Native Unicode witnesses: PASSED")


def fault_control(directory):
    # Only immutable data come from the seed. Never use its shared library,
    # since it predates the injected source mutation.
    with tempfile.TemporaryDirectory() as work:
        lib, _ = build.compile_library(Path(work), 6, "O2", probe_only=True)
        receipt = json.loads((directory / "receipt.json").read_text(encoding="utf-8"))
        e = native.NativeUnicode(
            lib,
            (directory / "unicode.bin").read_bytes(),
            receipt["image_sha256"],
            (directory / "records.der").read_bytes(),
            generation=receipt["generation"],
        )
        probes(e)


def run(directory):
    e, image, der = load(directory)
    source = fetch.character_input(nt.unicode_profiles.catalog_pin(e.generation).profile)
    probes(e)
    index_source(e)
    records(e, source, der)
    shard_index(e, der)
    normalization(e, source.idna.normalizer)
    domains(e, source)
    breaks(e)
    text_checks.check(
        e,
        normalize.parse(fetch.verified(profile="normalization")[1]).vectors,
        segment.parse(fetch.verified(profile="segment")[1]),
        normalize._IDENTITIES["NFC"],
        check,
        refuses,
    )
    collation(e, source.collator)
    training(e)
    layouts(e, image, der)
    print(
        "Native Unicode gate: PASSED (catalog, normalize, security, idna, segment, text, collate, training, registry)"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--built", type=Path, help="reuse a trusted local native_build.py output")
    parser.add_argument(
        "--probe", action="store_true", help="recompile the RED witnesses using prebuilt data"
    )
    args = parser.parse_args()
    if args.probe:
        fault_control(args.built or build.DEFAULT)
    elif args.built:
        run(args.built)
    else:
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "native"
            build.build(path)
            run(path)

#!/usr/bin/env python3
"""Parity-first warm UC-8 host benchmarks. No model steps or timing thresholds."""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import tempfile
from functools import partial
from pathlib import Path
from time import perf_counter_ns

import native_build as build
import verify_native as gate
from bcir.hosted.training import unicode_segment
from bcir.hosted.training.data import _clean_text
from bcir.hosted.training.unicode_normalize import packaged

ASCII = "uint32_t point = cursor + 1u; /* token offset */\n"
MIX = "é e\u0301, ἂß İ ａ！ 한글 राम 👩\u200d💻 🇨🇦 عربي 中文 ਪੰਜਾਬੀ 3.14\r\n"
LEX = gate.LexicalHashProvider._normalize_text


class Samples:
    def __init__(self, output, repeat):
        self.repeat = repeat
        self.writer = csv.writer(output, lineterminator="\n")
        self.writer.writerow(
            [
                "backend",
                "shift",
                "image_bytes",
                "operation",
                "fixture",
                "input_bytes",
                "calls_per_sample",
                "median_ns",
                "iqr_ns",
                *[f"ns_{i}" for i in range(repeat)],
            ]
        )

    def time(self, config, name, fixture, n, call, expected):
        # Require equality of full outputs before a result can enter the report.
        start = perf_counter_ns()
        result = call()
        elapsed = perf_counter_ns() - start
        gate.check(result == expected, (config, name, fixture))
        calls = max(1, min(256, 1_000_000 // max(1, elapsed)))
        samples = []
        for _ in range(self.repeat):
            start = perf_counter_ns()
            for _ in range(calls):
                call()
            samples.append((perf_counter_ns() - start) // calls)
        q1, med, q3 = statistics.quantiles(samples, n=4, method="inclusive")
        self.writer.writerow([*config, name, fixture, n, calls, int(med), int(q3 - q1), *samples])


def fixture(text, engine=None):
    raw = text.encode()
    if engine is None:
        nfc = partial(packaged().engine.normalize, "NFC", text)
        boundaries = unicode_segment.packaged().utf8_boundaries
        yield "NFC", nfc
        yield "full", partial(nfc, quick=False)
        yield "lexical", partial(LEX, text)
        yield "clean", partial(_clean_text, text)
    else:
        boundaries = engine.boundaries
        yield "NFC", partial(engine.run, "NFC", raw)
        yield "full", partial(engine.run, "NFC", raw, 32)
        yield "lexical", partial(engine.run, "lexical", text)
        yield "clean", partial(engine.clean, text)
    for kind in ("word", "grapheme"):
        yield kind, lambda kind=kind: list(boundaries([raw], kind=kind))


def training(samples, config, engine):
    texts = [f"Lesson {i}. " + (MIX if i % 2 else ASCII) + str(i * 31) for i in range(64)]
    docs = [gate.RawDocument(str(i), t, "fixture", "CC0", f"{i:064x}") for i, t in enumerate(texts)]
    spec = gate.DataPreparationSpec(("CC0",), validation_permyriad=0)
    corpus = gate.prepare_corpus(docs, spec)
    length = sum(len(t.encode()) for t in texts)
    py = ("python", 0, 0)
    for label, backend in ((py, None), (config, engine)):
        samples.time(
            label,
            "prepare",
            "docs",
            length,
            partial(gate.prepare_corpus, docs, spec, native=backend),
            corpus,
        )

    for size in (264, 276, 292, 324, 388, 516):
        fit = partial(gate.BytePairTokenizer.train, texts, vocab_size=size, min_frequency=1)
        model = fit()
        gate.check(model.vocab_size == size, size)
        reference = gate.token_source_from_corpus(corpus, model)
        for label, backend in ((py, None), (config, engine)):
            samples.time(label, "fit", size, length, partial(fit, native=backend), model)

            def source(backend=backend, model=model):
                s = gate.token_source_from_corpus(corpus, model, native=backend)
                return s.manifest, s._ids, s.batch(3, 4, 32)

            samples.time(
                label,
                "source",
                size,
                length,
                source,
                (reference.manifest, reference._ids, reference.batch(3, 4, 32)),
            )
        for kind, text in (("short", MIX), ("ascii", ASCII * 200), ("mixed", MIX * 100)):
            expected = model.encode(text)
            n = len(text.encode())
            samples.time(py, f"encode-{size}", kind, n, partial(model.encode, text), expected)
            for strategy in ("heap", "passes"):
                codec = engine.tokenizer(model, strategy=strategy)
                samples.time(
                    (strategy, *config[1:]),
                    f"encode-{size}",
                    kind,
                    n,
                    partial(codec.encode, text),
                    expected,
                )


def components(samples, directory):
    """Compare public results on the same generation, including FFI crossings."""
    e, image, der = gate.load(directory)
    receipt = json.loads((directory / "receipt.json").read_text(encoding="utf-8"))
    native = (receipt["opt"], receipt["shift"], len(image))
    source = gate.fetch.latin_input()

    def pair(op, fixture, data, reference, actual):
        expected = reference()
        samples.time(("python", 0, 0), op, fixture, len(data), reference, expected)
        samples.time(native, op, fixture, len(data), actual, expected)

    manifest, files = gate.fetch.verified(profile="characters")
    raw = files["UnicodeData.txt"]
    pin = json.loads(manifest)["files"]["UnicodeData.txt"]["sha256"]
    pair(
        "index",
        "UnicodeData",
        raw,
        lambda: [(row.first, row.last) for row in gate.ucd._spans(raw)],
        lambda: [(row.first, row.last) for row in e.source(raw, pin)],
    )
    pair(
        "canonical",
        "records",
        der,
        lambda: gate.wire.der.encode_records(gate.wire.der.decode_records(der)),
        partial(e.canonical_records, der),
    )
    mixed = MIX * 8
    for shifted, op in ((False, "key"), (True, "shifted")):
        pair(
            op,
            "mixed",
            mixed.encode(),
            partial(source.collator.sort_key, mixed, shifted=shifted),
            partial(e.run, op, mixed),
        )
    name = "pаypal." * 128
    pair(
        "skeleton",
        "confusables",
        name.encode(),
        partial(source.security.skeleton, name),
        partial(e.run, "skeleton", name),
    )
    opts = gate.Options(
        use_std3_ascii_rules=True, check_hyphens=True, check_bidi=True, check_joiners=True
    )
    domain = "bücher.例子.भारत"
    pair(
        "ToASCII",
        "domain",
        domain.encode(),
        partial(source.idna.ascii_result, domain, opts, verify_dns_length=True),
        partial(e.run, "ToASCII", domain, 31),
    )
    model = gate.BytePairTokenizer.train([mixed], vocab_size=388)
    ids = model.encode(mixed)
    pair(
        "decode",
        "mixed",
        bytes(4 * len(ids)),
        partial(model.decode, ids),
        partial(e.tokenizer(model).decode, ids),
    )


def sweep(samples, work, directory):
    _, image, der = gate.load(directory)
    cold = build.nt.words(image)
    if cold[5]:
        del cold[-cold[5] :]
    cold[4] = cold[5] = 0
    inputs = {"ascii": ASCII * 200, "mixed": MIX * 100}
    oracle = {}
    for name, text in inputs.items():
        for op, call in fixture(text):
            oracle[name, op] = call()
            samples.time(("python", 0, 0), op, name, len(text.encode()), call, oracle[name, op])
    # Compile the matching immediate for each directory. Repeat the default at
    # both ends of the sweep so run-to-run drift is visible.
    rng = random.Random(846)
    configs = [
        (opt, bits)
        for opt in ("O2", "O3", "Os")
        for bits in build.SHIFTS
        if (opt, bits) != ("O3", 6)
    ]
    rng.shuffle(configs)
    default = None
    for opt, shift in [("O3", 6), ("generic", 6), *configs, ("repeat", 6)]:
        if opt == "repeat":
            engine = default
        else:
            lib, _ = build.compile_library(
                work / f"{opt}-{shift}",
                shift,
                "O3" if opt == "generic" else opt,
                specialized=opt != "generic",
            )
            data = build.layout(lib, cold, shift)
            engine = gate.native.NativeUnicode(lib, data, build.sha(data), der)
            if (opt, shift) == ("O3", 6):
                default = engine
        config = (opt, shift, 4 * len(engine._image))
        print(config, flush=True)
        for name, text in inputs.items():
            for op, call in fixture(text, engine):
                samples.time(config, op, name, len(text.encode()), call, oracle[name, op])
    training(samples, ("O3", 6, 4 * len(default._image)), default)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--built", type=Path, default=build.DEFAULT, help="trusted local build")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeat", type=int, default=7)
    parser.add_argument(
        "--components",
        action="store_true",
        help="measure source, DER and text operations separately",
    )
    args = parser.parse_args()
    if args.repeat < 5:
        parser.error("at least five samples")
    with tempfile.TemporaryDirectory() as tmp, args.output.open("x", newline="") as stream:
        if args.components:
            components(Samples(stream, args.repeat), args.built)
        else:
            sweep(Samples(stream, args.repeat), Path(tmp), args.built)

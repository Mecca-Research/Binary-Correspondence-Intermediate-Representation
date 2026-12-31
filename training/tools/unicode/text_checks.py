"""AIS-5 differential checks. No native operation supplies the expected result."""

from bcir.hosted.training import unicode_segment
from bcir.hosted.training.bpe import BytePairTokenizer
from bcir.hosted.training.unicode_normalize import nfc_lf


def reference(model, text):
    engine = unicode_segment.packaged()
    normalized = nfc_lf(text)
    return (
        normalized,
        tuple(model.encode(text)),
        *(
            tuple(engine.boundaries([s], kind=kind))
            for s in (text, normalized)
            for kind in ("grapheme", "word")
        ),
    )


def observed(batch):
    return (
        batch.normalized,
        batch.tokens,
        batch.source_graphemes,
        batch.source_words,
        batch.graphemes,
        batch.words,
    )


def check(engine, vectors, breaks, identities, verify, refuse):
    samples = [
        "",
        "\r\n\rA\r\r\n",
        "དྷ་རམ་ས་ལ། ཀཱི",
        "ལྷ་ས༎",
        "ཀཷཀཹ",
        "ཀ\u0f72\u0f71",
        "ཀ\u0f73\u0f75",
        "A\u0315\u0300",
        "\u1100\u1161\u11a8",
        "a\u0300\u0315",
        "👩‍💻🇨🇦🇫🇷",
        "a.b a'bc 3,456",
        "क्\u200dष",
        "\x00abc",
        "ທຸ່ງໄຫຫີນ",
        "த்த",
        "a" * 73,
        "ababa",
        "abc\r\nདྷ་é",
    ]
    model = BytePairTokenizer.train(samples[1:], vocab_size=350, min_frequency=1)
    codec = engine.tokenizer(model)
    # Check every identity including duplicate columns. Run equivalent inputs
    # through the stream once per cut, independently of vector multiplicity.
    unique = {}
    count = 0
    for vector in vectors:
        for i, target in enumerate(identities):
            raw = vector.columns[i]
            expected = vector.columns[target].replace("\r\n", "\n").replace("\r", "\n")
            verify(unique.setdefault(raw, expected) == expected, ("conflicting NFC", vector.line))
            count += 1
    stops = {}
    for kind, rows in (("grapheme", breaks.grapheme_tests), ("word", breaks.word_tests)):
        for line, text, positions in rows:
            cuts = tuple((i, len(text[:i].encode())) for i in positions)
            verify(stops.setdefault((text, kind), cuts) == cuts, (kind, line))
            unique.setdefault(text, nfc_lf(text))
    for text in samples:
        unique.setdefault(text, nfc_lf(text))
    splits = 0
    for text, normalized in unique.items():
        raw = text.encode()
        expected = reference(model, text)
        verify(expected[0] == normalized, ("NFC identity", repr(text)))
        for k, kind in enumerate(("grapheme", "word")):
            if (text, kind) in stops:
                verify(expected[2 + k] == stops[text, kind], ("UAX #29", kind, repr(text)))
        for i in range(len(raw) + 1):
            pieces = (raw[:i], b"", raw[i:])
            batch = codec.pipeline(pieces)
            verify(
                batch.source == pieces and observed(batch) == expected,
                ("fused split", repr(text), i),
            )
            splits += 1
        verify(
            observed(codec.pipeline(bytes([b]) for b in raw)) == expected,
            ("fused bytes", repr(text)),
        )
    for strategy in ("passes", "heap"):
        alternate = engine.tokenizer(model, strategy=strategy)
        for text in (*samples, "དྷ" * 100, "\u0301\u0323" * 513):
            verify(
                observed(alternate.pipeline([text.encode()])) == reference(model, text),
                "fused rank",
            )
    verify(observed(codec.pipeline(())) == reference(model, ""), "empty input")
    for raw in (
        b"\x80",
        b"\xc0\xaf",
        b"\xe0\x80\x80",
        b"\xed\xa0\x80",
        b"\xf4\x90\x80\x80",
        b"\xf5\x80\x80\x80",
        b"\xc3",
        b"\xe0\xa0",
        b"\xf0\x90\x80",
        b"\xc2X",
    ):
        for i in range(len(raw) + 1):
            refuse(codec.pipeline, (b"valid", raw[:i], b"", raw[i:]))
    refuse(codec.pipeline, (bytearray(b"mutable"),))
    refuse(codec.pipeline, (b"",) * 65537)
    print(
        f"AIS-5: {count} NFC identities, {len(unique)} inputs, {splits} splits plus byte-at-a-time, raw and normalized cuts and IDs"
    )

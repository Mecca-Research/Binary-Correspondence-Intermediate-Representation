"""UC-9 Devanagari. Check canonical exclusions, conjuncts and logical UTF-8 origins."""

from bcir.hosted.training.unicode_idna import Options
from slm import record_profile as rp
from unicode import generation, repertoire_checks
from unicode.hebrew_arabic_checks import check_pages, check_uncased_catalog
from unicode.lookup_checks import refuse, require


def _normalization(engine, rows):
    # QA through YYA decompose under every normalization form. The other
    # three canonical pairs with nukta must compose under NFC and NFKC.
    for cp, base in enumerate("कखगजडढफय", 0x958):
        scalar, pair = chr(cp), base + "\u093c"
        for form in ("NFD", "NFC", "NFKD", "NFKC"):
            require(
                engine.normalize(form, scalar) == engine.normalize(form, pair) == pair,
                "excluded Devanagari composition",
            )
        require(
            tuple(rp.raw_alignment(scalar)) == (((0, 3),), ((0, 3),)),
            "nukta decomposition source",
        )
    for base, composite in zip("नरळ", "ऩऱऴ", strict=True):
        pair = base + "\u093c"
        require(
            engine.normalize("NFD", composite) == pair
            and engine.normalize("NFC", pair) == engine.normalize("NFKC", pair) == composite
            and tuple(rp.raw_alignment(pair)) == (((0, 3), (3, 6)),),
            "composing nukta pair",
        )
    require(
        rows[0x93C]["ccc"] == 7
        and rows[0x94D]["ccc"] == 9
        and rp.nfc_lf("क\u094d\u093cष") == "क\u093c\u094dष"
        and tuple(rp.raw_alignment("क\u094d\u093cष"))
        == (((0, 3),), ((6, 9),), ((3, 6),), ((9, 12),)),
        "nukta and virama source order",
    )
    # A class-zero vowel sign terminates the run. Sorting through it is wrong.
    run = "\u094d\u093c" * 64
    ordered = "\u093c" * 64 + "\u094d" * 64
    require(
        rp.nfc_lf("क" + run + "ा" + run) == "क" + ordered + "ा" + ordered,
        "nonstarter run crossed its boundary",
    )


def _conjuncts(segmenter):
    # Unicode 17 Indic_Conjunct_Break. Keep this oracle independent of the
    # segmenter's property tables, including canonical composition exclusions.
    consonants = {*range(0x915, 0x93A), *range(0x958, 0x960), *range(0x978, 0x980)}
    require(
        {i for i in range(0x900, 0x980) if segmenter.lookup(i).incb == "Consonant"} == consonants
        and segmenter.lookup(0x94D).incb == "Linker",
        "Devanagari conjunct properties",
    )
    for left in sorted(consonants):
        for right in sorted(consonants):
            raw = (chr(left) + "\u094d" + chr(right)).encode()
            for i in range(len(raw) + 1):
                chunks = (raw[:i], raw[i:])
                require(
                    list(segmenter.utf8_boundaries(chunks, kind="grapheme")) == [(0, 0), (3, 9)]
                    and list(segmenter.utf8_boundaries(chunks, kind="word")) == [(0, 0), (3, 9)],
                    "GB9c or word split",
                )
    for sample, stops in (
        ("कष", (0, 1, 2)),
        ("अ्क", (0, 2, 3)),
        ("क्षि", (0, 4)),
        ("क़्ष", (0, 4)),
        ("क्\u200dषि", (0, 5)),
        ("क्\u200cषि", (0, 3, 5)),
        ("क्ाष", (0, 3, 4)),
        ("स्त्र", (0, 5)),
    ):
        pieces = [bytes([b]) for b in sample.encode()]
        require(
            list(segmenter.utf8_boundaries(pieces, kind="grapheme")) == [(i, 3 * i) for i in stops],
            "conjunct or spacing mark boundary",
        )


def check(directory, differential, order):
    source, snap, rows, segmenter = check_uncased_catalog(
        directory,
        rp.DEVANAGARI,
        (5754, 2360, 475, 4109, 12935, 132889, 719469),
        differential,
        order,
        (
            "क़िला",
            "क़िला",
            "उड़ान",
            "ऱ",
            "क़्ष",
            "क्षि। अगला॥",
            "स्त्र",
            "०१२३४५६७८९",
            "\ua8e0\U00011b09",
        ),
        (
            ("collate", "क़िला", "किला", "क़िला"),
            ("security", "भारत", "भारत", "क्ष"),
            ("idna", "भारत.example", "क\u200dष.example", "xn--h2brj9c.example"),
        ),
    )
    added = {cp for cp, row in rows.items() if row["block"].startswith("devanagari")}
    require(
        added == {*range(0x900, 0x980), *range(0xA8E0, 0xA900), *range(0x11B00, 0x11B0A)}
        and not repertoire_checks.outside(generation.records.DEVANAGARI_BLOCKS, "Deva")
        and {i for i in added if rows[i]["script"] == "Zinh"} == set(range(0x951, 0x955))
        and {i for i in added if rows[i]["script"] == "Zyyy"} == {0x964, 0x965},
        "Devanagari blocks or shared characters",
    )
    for value, cp in enumerate(range(0x966, 0x970)):
        row = rows[cp]
        require(
            (row["general_category"], row["numeric_num"], row["numeric_den"]) == ("Nd", value, 1),
            "Devanagari decimal value",
        )
    _normalization(source.collator.normalizer, rows)
    _conjuncts(segmenter)
    # UAX #9 X9 omits boundary neutrals from the visual permutation.
    # Both controls still contribute their own three raw bytes under NFC.
    for text in ("क्\u200dष", "क्\u200cष"):
        line = source.security.display.line(text)
        require(
            line.logical == (0, 1, 3)
            and line.spans == ((0, 3), (3, 6), (9, 12))
            and tuple(rp.raw_alignment(text)) == (((0, 3),), ((3, 6),), ((6, 9),), ((9, 12),)),
            "join control display and source spans",
        )
    require(
        source.security.confusable("०", "o")
        and source.security.confusable("॥", "।।")
        and source.security.check_identifier("क्षि") == "Single Script",
        "Devanagari skeleton or identifier policy",
    )
    for bad in ("कa", "१क", "क्\u200dष"):
        refuse(source.security.check_identifier, bad)
    options = Options(
        use_std3_ascii_rules=True, check_hyphens=True, check_bidi=True, check_joiners=True
    )
    for text, ace in (
        ("भारत", "xn--h2brj9c"),
        ("क़", "xn--11b2f"),
        ("क्\u200dष", "xn--11b2ezcw70k"),
        ("क्\u200cष", "xn--11b2ezcs70k"),
    ):
        require(
            source.idna.to_ascii(text, options, verify_dns_length=True) == ace
            and source.idna.to_unicode(ace, options) == (rp.nfc_lf(text), False),
            "Devanagari IDNA round trip",
        )
    for bad in ("\u093cक", "क\u200dष", "क\u200cष", "क\u093c\u200dष"):
        refuse(source.idna.to_ascii, bad, options, verify_dns_length=True)
    check_pages(directory, snap, 1339)
    repertoire_checks.reject_relabel(directory, snap, rp.NKO)

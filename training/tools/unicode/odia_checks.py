"""UC-9 Odia. Check the Oriya block, vowel origins, conjuncts and fractional numbers."""

from collections import Counter

from bcir.hosted.training.unicode_idna import Options
from slm import record_profile as rp
from unicode import generation, repertoire_checks
from unicode.hebrew_arabic_checks import check_pages, check_uncased_catalog
from unicode.lookup_checks import refuse, require


def _nukta(engine, rows):
    # RRA and RHA are excluded from composition even in NFC and NFKC.
    # Bypass Quick_Check as well to exercise the composition table directly.
    for scalar, pair in (("ଡ଼", "ଡ଼"), ("ଢ଼", "ଢ଼")):
        for form in ("NFD", "NFC", "NFKD", "NFKC"):
            for quick in (True, False):
                require(
                    engine.normalize(form, scalar, quick=quick)
                    == engine.normalize(form, pair, quick=quick)
                    == pair,
                    "Odia nukta exclusion",
                )
        require(
            tuple(rp.raw_alignment(scalar)) == (((0, 3),), ((0, 3),))
            and tuple(rp.raw_alignment(pair)) == (((0, 3),), ((3, 6),)),
            "Odia nukta source ranges",
        )

    unordered = "କ\u0b4d\u0b3cଷ"
    run = "\u0b4d\u0b3c" * 32
    ordered = "\u0b3c" * 32 + "\u0b4d" * 32
    require(
        rows[0xB3C]["ccc"] == 7
        and rows[0xB4D]["ccc"] == 9
        and rp.nfc_lf(unordered) == "କ\u0b3c\u0b4dଷ"
        and tuple(rp.raw_alignment(unordered)) == (((0, 3),), ((6, 9),), ((3, 6),), ((9, 12),))
        and rp.nfc_lf("କ" + run + "ି" + run) == "କ" + ordered + "ି" + ordered,
        "Odia mark ordering or provenance",
    )


def _vowels(engine, segmenter, consonants):
    # AI, O and AU all begin with E when decomposed. The final sign
    # has class zero, but composition must retain both original ranges.
    for vowel, split in (("ୈ", "ୈ"), ("ୋ", "ୋ"), ("ୌ", "ୌ")):
        for form in ("NFD", "NFC", "NFKD", "NFKC"):
            expected = vowel if form.endswith("C") else split
            for quick in (True, False):
                require(
                    engine.normalize(form, vowel, quick=quick)
                    == engine.normalize(form, split, quick=quick)
                    == expected
                    and engine.normalize(form, split[::-1], quick=quick) == split[::-1],
                    "Odia two-part vowel",
                )
        for base in [*map(chr, sorted(consonants)), "କ୍ଷ"]:
            start = len(base.encode())
            require(
                rp.nfc_lf(base + vowel) == rp.nfc_lf(base + split)
                and tuple(rp.raw_alignment(base + vowel))[-1] == ((start, start + 3),)
                and tuple(rp.raw_alignment(base + split))[-1]
                == ((start, start + 3), (start + 3, start + 6)),
                "Odia vowel source ranges",
            )
            for text in (base + vowel, base + split):
                raw = text.encode()
                for i in range(len(raw) + 1):
                    require(
                        list(segmenter.utf8_boundaries([raw[:i], raw[i:]], kind="grapheme"))
                        == [(0, 0), (len(text), len(raw))],
                        "Odia vowel boundary",
                    )


def _conjuncts(engine, segmenter):
    consonants = {
        *range(0xB15, 0xB29),
        *range(0xB2A, 0xB31),
        0xB32,
        0xB33,
        *range(0xB35, 0xB3A),
        0xB5C,
        0xB5D,
        0xB5F,
        0xB71,
    }
    require(
        {i for i in range(0xB00, 0xB80) if segmenter.lookup(i).incb == "Consonant"} == consonants
        and segmenter.lookup(0xB4D).incb == "Linker",
        "Odia conjunct properties",
    )
    repertoire_checks.conjunct_pairs(segmenter, consonants, "\u0b4d")
    for sample, stops in (
        ("କଷ", (0, 1, 2)),
        ("ଅ୍କ", (0, 2, 3)),
        ("କ୍ଷି", (0, 4)),
        ("କ\u0b4d\u0b3cଷ", (0, 4)),
        ("କ୍\u200dଷ", (0, 4)),
        ("କ୍\u200cଷ", (0, 3, 4)),
        ("କ୍ାଷ", (0, 4)),
        ("ସ୍ତ୍ରୀ", (0, 6)),
        ("କ୍ଡ଼", (0, 3)),
        ("ଓଡ଼ିଆ", (0, 1, 3, 4)),
        ("ଓଡ଼ିଆ", (0, 1, 4, 5)),
    ):
        pieces = [bytes([b]) for b in sample.encode()]
        require(
            list(segmenter.utf8_boundaries(pieces, kind="grapheme")) == [(i, 3 * i) for i in stops],
            "Odia conjunct or nukta endpoints",
        )
    _vowels(engine, segmenter, consonants)


def check(directory, differential, order):
    source, snap, rows, segmenter = check_uncased_catalog(
        directory,
        rp.ODIA,
        (5818, 2640, 501, 4390, 14103, 140128, 760108),
        differential,
        order,
        ("ଓଡ଼ିଆ", "ଓଡ଼ିଆ", "ଆଷାଢ଼", "କ୍ଷି", "କ଼୍ଷ", "କୈ", "କୋ", "କୌ", "୦୧୨୩୪୫୬୭୮୯", "୲୳୴୵୶୷"),
        (
            ("collate", "ନୌକା", "ନୋକା", "ନୌକା"),
            # The alternative spelling collides with the reserved skeleton.
            ("security", "ଓଡ଼ିଆ", "ଓଡ଼ିଆ", "କଟକ"),
            ("idna", "ଓଡ଼ିଆ.example", "କ\u200dଷ.example", "xn--8gcz5b7fpa.example"),
        ),
    )
    added = {cp for cp, row in rows.items() if row["block"] == "oriya"}
    require(
        len(added) == 91
        and added <= set(range(0xB00, 0xB80))
        and not repertoire_checks.outside(generation.records.ODIA_BLOCKS, "Orya")
        and Counter(rows[i]["general_category"] for i in added)
        == {"Lo": 53, "Mn": 12, "Mc": 9, "Nd": 10, "No": 6, "So": 1}
        and rows[0xB70]["general_category"] == "So",
        "Odia assignments and script coverage",
    )
    for digit in range(10):
        row = rows[0xB66 + digit]
        require(
            (row["general_category"], row["numeric_num"], row["numeric_den"]) == ("Nd", digit, 1),
            "Odia decimal digit",
        )
    fractions = ((1, 4), (1, 2), (3, 4), (1, 16), (1, 8), (3, 16))
    for cp, value in enumerate(fractions, 0xB72):
        row = rows[cp]
        require(
            row["general_category"] == "No" and (row["numeric_num"], row["numeric_den"]) == value,
            "Odia fractional number",
        )
    _nukta(source.collator.normalizer, rows)
    _conjuncts(source.collator.normalizer, segmenter)
    require(
        source.security.confusable("୦", "o")
        and source.security.confusable("୨", "9")
        and source.security.check_identifier("ଓଡ଼ିଆ") == "Single Script",
        "Odia skeleton or identifier policy",
    )
    for bad in ("କa", "୦କ", "କ୧2", "କ୍\u200dଷ"):
        refuse(source.security.check_identifier, bad)
    options = Options(
        use_std3_ascii_rules=True, check_hyphens=True, check_bidi=True, check_joiners=True
    )
    for text, ace in (
        ("ଓଡ଼ିଆ", "xn--8gcz5b7fpa"),
        ("ଓଡ଼ିଆ", "xn--8gcz5b7fpa"),
        ("କୈ", "xn--ohc6h"),
        ("କୋ", "xn--ohc2i"),
        ("କୌ", "xn--ohc4i"),
        ("କ୍ଷ", "xn--ohc2ezc"),
        ("କ୍\u200dଷ", "xn--ohc2ezc039i"),
        ("କ୍\u200cଷ", "xn--ohc2ezcw39i"),
    ):
        require(
            source.idna.to_ascii(text, options, verify_dns_length=True) == ace
            and source.idna.to_unicode(ace, options) == (rp.nfc_lf(text), False),
            "Odia IDNA round trip",
        )
    for bad in ("\u0b3cକ", "କ\u200dଷ", "କ\u200cଷ", "କ଼\u200dଷ"):
        refuse(source.idna.to_ascii, bad, options, verify_dns_length=True)
    check_pages(directory, snap, 1697)
    repertoire_checks.reject_relabel(directory, snap, rp.GUJARATI)

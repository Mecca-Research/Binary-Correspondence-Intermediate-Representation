"""UC-9 Malayalam. Split vowels, chillu letters, conjuncts and exact fractions."""

from collections import Counter

from bcir.hosted.training.unicode_idna import Options
from slm import record_profile as rp
from unicode import generation, repertoire_checks
from unicode.hebrew_arabic_checks import check_pages, check_uncased_catalog
from unicode.lookup_checks import refuse, require


def _vowels(engine, segmenter, letters, rows):
    for sign, parts in (
        ("\u0d4a", "\u0d46\u0d3e"),
        ("\u0d4b", "\u0d47\u0d3e"),
        ("\u0d4c", "\u0d46\u0d57"),
    ):
        require(
            rows[ord(sign)]["decomposition"] == " ".join(f"{ord(c):04X}" for c in parts)
            and all(rows[ord(c)]["ccc"] == 0 for c in sign + parts),
            "Malayalam vowel mapping",
        )
        for form in ("NFD", "NFC", "NFKD", "NFKC"):
            expected = sign if form.endswith("C") else parts
            for quick in (True, False):
                require(
                    engine.normalize(form, sign, quick=quick)
                    == engine.normalize(form, parts, quick=quick)
                    == expected
                    and engine.normalize(form, parts[::-1], quick=quick) == parts[::-1],
                    "Malayalam vowel normalization",
                )
        for cp in letters:
            for spelling in (sign, parts):
                text = chr(cp) + spelling
                raw = text.encode()
                spans = tuple((i, i + 3) for i in range(3, len(raw), 3))
                require(
                    rp.nfc_lf(text) == chr(cp) + sign
                    and tuple(rp.raw_alignment(text)) == (((0, 3),), spans),
                    "Malayalam vowel provenance",
                )
                for i in range(len(raw) + 1):
                    require(
                        list(segmenter.utf8_boundaries([raw[:i], raw[i:]], kind="grapheme"))
                        == [(0, 0), (len(text), len(raw))],
                        "Malayalam vowel boundary",
                    )
    # The AU length mark alone is another spelling in use. It has its own scalar identity.
    require(rp.nfc_lf("കൌ") == "കൌ" and rp.nfc_lf("കൗ") == "കൗ", "Malayalam AU length mark")


def _letters(segmenter, rows, display):
    consonants = set(range(0xD15, 0xD3B))
    require(
        {cp for cp in range(0xD00, 0xD80) if segmenter.lookup(cp).incb == "Consonant"} == consonants
        and [segmenter.lookup(cp).incb for cp in (0xD3B, 0xD3C, 0xD4D)]
        == ["Extend", "Extend", "Linker"]
        and all(rows[cp]["ccc"] == 9 for cp in (0xD3B, 0xD3C, 0xD4D)),
        "Malayalam virama properties",
    )
    repertoire_checks.conjunct_pairs(segmenter, consonants, "\u0d4d")
    for sample, stops in (
        ("ക്ഷി", (0, 4)),
        ("ക്\u200dഷ", (0, 4)),
        ("ക്\u200cഷ", (0, 3, 4)),
        ("ക\u0d3bഷ", (0, 2, 3)),
        ("ക\u0d3cഷ", (0, 2, 3)),
        ("ൻക", (0, 1, 2)),
        ("സ്ത്രീ", (0, 6)),
        ("മലയാളം", (0, 1, 2, 4, 6)),
    ):
        require(
            list(segmenter.utf8_boundaries([bytes([b]) for b in sample.encode()], kind="grapheme"))
            == [(i, 3 * i) for i in stops],
            "Malayalam cluster endpoints",
        )
    for joiner in ("\u200c", "\u200d"):
        for direction in (0, 1, None):
            line = display.line("ക്" + joiner + "ഷ", direction)
            require(
                line.logical == (0, 1, 3) and line.spans == ((0, 3), (3, 6), (9, 12)),
                "source positions after a joiner",
            )
    for chillu, base in zip("ൔൕൖൺൻർൽൾൿ", "മയഴണനരലളക", strict=True):
        legacy = base + "\u0d4d\u200d"
        # X9 omits BN from the visual map. Source alignment still covers every byte.
        for direction in (0, 1, None):
            line = display.line(legacy, direction)
            require(
                line.logical == (0, 1) and line.spans == ((0, 3), (3, 6)),
                "legacy chillu visual origins",
            )
        require(
            "LETTER CHILLU" in rows[ord(chillu)]["name"]
            and rp.nfc_lf(chillu) == chillu
            and rp.nfc_lf(legacy) == legacy
            and tuple(rp.raw_alignment(legacy)) == (((0, 3),), ((3, 6),), ((6, 9),)),
            "Malayalam chillu identity",
        )


def _numbers(rows):
    for cp in range(0xD66, 0xD70):
        row = rows[cp]
        require(
            (row["general_category"], row["numeric_num"], row["numeric_den"])
            == ("Nd", cp - 0xD66, 1),
            "Malayalam decimal digit",
        )
    for start, values in (
        (0xD58, ((1, 160), (1, 40), (3, 80), (1, 20), (1, 10), (3, 20), (1, 5))),
        (0xD70, ((10, 1), (100, 1), (1000, 1), (1, 4), (1, 2), (3, 4), (1, 16), (1, 8), (3, 16))),
    ):
        for cp, (num, den) in enumerate(values, start):
            row = rows[cp]
            require(
                (row["general_category"], row["numeric_num"], row["numeric_den"])
                == ("No", num, den),
                "Malayalam numeric value",
            )


def check(directory, differential, order):
    source, snap, rows, segmenter = check_uncased_catalog(
        directory,
        rp.MALAYALAM,
        (5870, 2944, 517, 4692, 15468, 147810, 804062),
        differential,
        order,
        (
            "മലയാളം",
            "കൊച്ചി",
            "കൊച്ചി",
            "കോട്ടയം",
            "കൌതുകം",
            "കൗതുകം",
            "ക്ഷി",
            "സ്ത്രീ",
            "ൻ",
            "ന്",
            "൦൧൨൩൪൫൬൭൮൯",
            "൘൴൸",
        ),
        (
            ("collate", "കോ", "കൊ", "കോ"),
            ("security", "മലയാളം", "മലയാളം", "കേരളം"),
            ("idna", "മലയാളം.example", "ക\u200dഷ.example", "xn--rvc1gdlg9d.example"),
        ),
    )
    added = {cp for cp, row in rows.items() if row["block"] == "malayalam"}
    require(
        len(added) == 118
        and added <= set(range(0xD00, 0xD80))
        and not repertoire_checks.outside(generation.records.MALAYALAM_BLOCKS, "Mlym")
        and Counter(rows[i]["general_category"] for i in added)
        == {"Lo": 67, "Mn": 11, "Mc": 12, "Nd": 10, "No": 16, "So": 2}
        and rows[0xD79]["name"] == "MALAYALAM DATE MARK",
        "Malayalam inventory",
    )
    _numbers(rows)
    _letters(segmenter, rows, source.security.display)
    letters = sorted(i for i in added if rows[i]["general_category"] == "Lo")
    _vowels(source.collator.normalizer, segmenter, letters, rows)
    require(
        source.security.confusable("൦", "o")
        and source.security.confusable("ൻ", "ന്\u200d")
        and source.security.check_identifier("മലയാളം") == "Single Script",
        "Malayalam skeleton or identifier policy",
    )
    for bad in ("കa", "൦ക", "ക൧2", "ന്\u200d", "൴"):
        refuse(source.security.check_identifier, bad)
    options = Options(
        use_std3_ascii_rules=True, check_hyphens=True, check_bidi=True, check_joiners=True
    )
    for text, ace in (
        ("മലയാളം", "xn--rvc1gdlg9d"),
        ("കൊ", "xn--bwc0i"),
        ("കൊ", "xn--bwc0i"),
        ("കോ", "xn--bwc2i"),
        ("കോ", "xn--bwc2i"),
        ("കൌ", "xn--bwc4i"),
        ("കൌ", "xn--bwc4i"),
        ("കൗ", "xn--bwc6k"),
        ("ക്ഷ", "xn--bwc2ezc"),
        ("ക്\u200dഷ", "xn--bwc2ezc497h"),
        ("ക്\u200cഷ", "xn--bwc2ezc097h"),
        ("ൻ", "xn--7yc"),
        ("ന്\u200d", "xn--uwc8ep99d"),
    ):
        require(
            source.idna.to_ascii(text, options, verify_dns_length=True) == ace
            and source.idna.to_unicode(ace, options) == (rp.nfc_lf(text), False),
            "Malayalam IDNA round trip",
        )
    for bad in ("\u0d4dക", "ക\u200dഷ", "ക\u200cഷ"):
        refuse(source.idna.to_ascii, bad, options, verify_dns_length=True)
    check_pages(directory, snap, 2080)
    repertoire_checks.reject_relabel(directory, snap, rp.KANNADA)

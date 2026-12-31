"""UC-9 Sinhala. Check recursive vowel composition and virama boundaries."""

from collections import Counter

from bcir.hosted.training.unicode_idna import Options
from slm import record_profile as rp
from unicode import generation, repertoire_checks
from unicode.hebrew_arabic_checks import check_pages, check_uncased_catalog
from unicode.lookup_checks import refuse, require


def _vowels(engine, segmenter, letters, rows):
    for sign, parts, expanded in (
        ("\u0dda", "\u0dd9\u0dca", "\u0dd9\u0dca"),
        ("\u0ddc", "\u0dd9\u0dcf", "\u0dd9\u0dcf"),
        ("\u0ddd", "\u0ddc\u0dca", "\u0dd9\u0dcf\u0dca"),
        ("\u0dde", "\u0dd9\u0ddf", "\u0dd9\u0ddf"),
    ):
        require(
            rows[ord(sign)]["decomposition"] == " ".join(f"{ord(c):04X}" for c in parts)
            and all(rows[ord(c)]["ccc"] == (9 if c == "\u0dca" else 0) for c in sign + parts),
            "Sinhala vowel mapping",
        )
        for spelling in dict.fromkeys((sign, parts, expanded)):
            for form in ("NFD", "NFC", "NFKD", "NFKC"):
                expected = sign if form.endswith("C") else expanded
                for quick in (True, False):
                    require(
                        engine.normalize(form, spelling, quick=quick) == expected,
                        "Sinhala vowel normalization",
                    )
            for cp in letters:
                text = chr(cp) + spelling
                raw = text.encode()
                spans = tuple((i, i + 3) for i in range(3, len(raw), 3))
                require(
                    rp.nfc_lf(text) == chr(cp) + sign
                    and tuple(rp.raw_alignment(text)) == (((0, 3),), spans),
                    "Sinhala vowel byte ranges",
                )
                for i in range(len(raw) + 1):
                    require(
                        list(segmenter.utf8_boundaries([raw[:i], raw[i:]], kind="grapheme"))
                        == [(0, 0), (len(text), len(raw))],
                        "Sinhala vowel boundary",
                    )

    require(
        rp.nfc_lf("කේා") == "කේා" and rp.nfc_lf("කේා") != "කෝ" and rp.nfc_lf("අා") != "ආ",
        "Sinhala distinct spellings",
    )


def _virama(segmenter, letters):
    # In Unicode 17 the virama extends the preceding grapheme. GB9c does
    # not join the following Sinhala letter.
    require(
        all(segmenter.lookup(cp).incb == "None" for cp in letters)
        and segmenter.lookup(0xDCA).incb == "Extend"
        and not any(
            segmenter.lookup(cp).incb in ("Consonant", "Linker") for cp in range(0xD80, 0xE00)
        ),
        "Sinhala conjunct properties",
    )
    for left in letters:
        for right in letters:
            raw = (chr(left) + "\u0dca" + chr(right)).encode()
            for i in range(len(raw) + 1):
                pieces = (raw[:i], raw[i:])
                require(
                    list(segmenter.utf8_boundaries(pieces, kind="grapheme"))
                    == [(0, 0), (2, 6), (3, 9)]
                    and list(segmenter.utf8_boundaries(pieces, kind="word")) == [(0, 0), (3, 9)],
                    "Sinhala virama split",
                )
    for sample, stops in (
        ("ක්ෂ", (0, 2, 3)),
        ("ක්\u200dෂ", (0, 3, 4)),
        ("ක්\u200cෂ", (0, 3, 4)),
        ("ශ්\u200dරී", (0, 3, 5)),
        ("සිංහල", (0, 3, 4, 5)),
    ):
        pieces = [bytes([b]) for b in sample.encode()]
        require(
            list(segmenter.utf8_boundaries(pieces, kind="grapheme")) == [(i, 3 * i) for i in stops],
            "Sinhala grapheme endpoints",
        )


def check(directory, differential, order):
    source, snap, rows, segmenter = check_uncased_catalog(
        directory,
        rp.SINHALA,
        (5886, 3033, 520, 4770, 15913, 151167, 817986),
        differential,
        order,
        ("සිංහල", "කොළඹ", "කොළඹ", "කෝට්ටේ", "කෝට්ටේ", "කෝ", "කෞ", "ක්ෂ", "෦෧෨෩෪෫෬෭෮෯", "𑇡𑇴", "෴"),
        (
            ("collate", "කෝ", "කො", "කෝ"),
            ("security", "සිංහල", "සිංහල", "කොළඹ"),
            ("idna", "සිංහල.example", "ක\u200dෂ.example", "xn--fzc2jqaf2e.example"),
        ),
    )
    main = {cp for cp, row in rows.items() if row["block"] == "sinhala"}
    archaic = {cp for cp, row in rows.items() if row["block"] == "sinhala-archaic-numbers"}
    require(
        len(main) == 91
        and main <= set(range(0xD80, 0xE00))
        and archaic == set(range(0x111E1, 0x111F5))
        and not repertoire_checks.outside(generation.records.SINHALA_BLOCKS, "Sinh")
        and Counter(rows[i]["general_category"] for i in main)
        == {"Lo": 59, "Mn": 6, "Mc": 15, "Nd": 10, "Po": 1}
        and rows[0xDF4]["name"] == "SINHALA PUNCTUATION KUNDDALIYA",
        "Sinhala inventory",
    )
    for start, category, values in (
        (0xDE6, "Nd", range(10)),
        (0x111E1, "No", (*range(1, 10), *range(10, 100, 10), 100, 1000)),
    ):
        for cp, value in enumerate(values, start):
            row = rows[cp]
            require(
                (row["general_category"], row["numeric_num"], row["numeric_den"], row["age"])
                == (category, value, 1, "7.0"),
                "Sinhala Lith digits and archaic numbers",
            )
    letters = sorted(i for i in main if rows[i]["general_category"] == "Lo")
    _virama(segmenter, letters)
    _vowels(source.collator.normalizer, segmenter, letters, rows)
    for joiner in ("\u200c", "\u200d"):
        sample = "ක්" + joiner + "ෂ"
        require(
            tuple(rp.raw_alignment(sample)) == tuple(((3 * i, 3 * i + 3),) for i in range(4))
            and source.security.display.line(sample, 0).logical == (0, 1, 3),
            "Sinhala joiner origin and display",
        )
    require(
        source.security.confusable("෪", "ජ")
        and source.security.confusable("෫", "ද")
        and source.security.check_identifier("සිංහල") == "Single Script",
        "Sinhala skeleton or identifier policy",
    )
    for bad in ("කa", "෦ක", "ක෧2", "ක්\u200dෂ", "𑇡", "෴"):
        refuse(source.security.check_identifier, bad)
    options = Options(
        use_std3_ascii_rules=True, check_hyphens=True, check_bidi=True, check_joiners=True
    )
    for text, ace in (
        ("සිංහල", "xn--fzc2jqaf2e"),
        ("කේ", "xn--3zc2k"),
        ("කේ", "xn--3zc2k"),
        ("කො", "xn--3zc6k"),
        ("කො", "xn--3zc6k"),
        ("කෝ", "xn--3zc8k"),
        ("කෝ", "xn--3zc8k"),
        ("කෝ", "xn--3zc8k"),
        ("කෞ", "xn--3zc0l"),
        ("කෞ", "xn--3zc0l"),
        ("ක්ෂ", "xn--3zc4fxa"),
        ("ක්\u200dෂ", "xn--3zc4fxa418p"),
        ("ක්\u200cෂ", "xn--3zc4fxa018p"),
        ("𑇡", "xn--ue1d"),
    ):
        require(
            source.idna.to_ascii(text, options, verify_dns_length=True) == ace
            and source.idna.to_unicode(ace, options) == (rp.nfc_lf(text), False),
            "Sinhala IDNA round trip",
        )
    for bad in ("\u0dcaක", "ක\u200dෂ", "ක\u200cෂ"):
        refuse(source.idna.to_ascii, bad, options, verify_dns_length=True)
    check_pages(directory, snap, 2191)
    repertoire_checks.reject_relabel(directory, snap, rp.MALAYALAM)

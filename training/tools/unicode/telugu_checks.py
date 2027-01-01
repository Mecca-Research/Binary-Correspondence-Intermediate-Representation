"""UC-9 Telugu. Check two-part AI, virama conjuncts and historical fraction digits."""

from collections import Counter

from bcir.hosted.training.unicode_idna import Options
from slm import record_profile as rp
from unicode import generation, repertoire_checks
from unicode.hebrew_arabic_checks import check_pages, check_uncased_catalog
from unicode.lookup_checks import refuse, require


def _vowels(engine, segmenter, consonants, rows):
    sign, split = "\u0c48", "\u0c46\u0c56"
    require(
        rows[0xC48]["decomposition"] == "0C46 0C56"
        and [rows[i]["ccc"] for i in (0xC3C, 0xC4D, 0xC55, 0xC56)] == [7, 9, 84, 91],
        "Telugu AI and combining classes",
    )
    for form in ("NFD", "NFC", "NFKD", "NFKC"):
        expected = sign if form.endswith("C") else split
        for quick in (True, False):
            require(
                engine.normalize(form, sign, quick=quick)
                == engine.normalize(form, split, quick=quick)
                == expected
                and engine.normalize(form, split[::-1], quick=quick) == split[::-1],
                "Telugu AI composition",
            )
    for base in [*map(chr, sorted(consonants)), "క్ష"]:
        start = len(base.encode())
        require(
            rp.nfc_lf(base + split) == base + sign
            and tuple(rp.raw_alignment(base + sign))[-1] == ((start, start + 3),)
            and tuple(rp.raw_alignment(base + split))[-1]
            == ((start, start + 3), (start + 3, start + 6)),
            "Telugu AI byte ranges",
        )
        for text in (base + sign, base + split):
            raw = text.encode()
            for i in range(len(raw) + 1):
                require(
                    list(segmenter.utf8_boundaries([raw[:i], raw[i:]], kind="grapheme"))
                    == [(0, 0), (len(text), len(raw))],
                    "Telugu AI boundary",
                )

    # The intervening class-84 length mark does not block class 91.
    # Its bytes must stay separate from the two contributors to AI.
    separated = "క\u0c46\u0c55\u0c56"
    unordered = "క\u0c56\u0c55\u0c4d\u0c3c"
    require(
        rp.nfc_lf(separated) == "కై\u0c55"
        and tuple(rp.raw_alignment(separated)) == (((0, 3),), ((3, 6), (9, 12)), ((6, 9),))
        and rp.nfc_lf(unordered) == "క\u0c3c\u0c4d\u0c55\u0c56"
        and tuple(rp.raw_alignment(unordered))
        == (((0, 3),), ((12, 15),), ((9, 12),), ((6, 9),), ((3, 6),)),
        "Telugu length mark, reordering or provenance",
    )


def _conjuncts(segmenter):
    consonants = {*range(0xC15, 0xC29), *range(0xC2A, 0xC3A), *range(0xC58, 0xC5B)}
    require(
        {i for i in range(0xC00, 0xC80) if segmenter.lookup(i).incb == "Consonant"} == consonants
        and segmenter.lookup(0xC4D).incb == "Linker",
        "Telugu conjunct properties",
    )
    repertoire_checks.conjunct_pairs(segmenter, consonants, "\u0c4d")
    for sample, stops in (
        ("కష", (0, 1, 2)),
        ("అ్క", (0, 2, 3)),
        ("క్షి", (0, 4)),
        ("క్రై", (0, 4)),
        ("క్\u200dష", (0, 4)),
        ("క్\u200cష", (0, 3, 4)),
        ("క్\u0c3cష", (0, 4)),
        ("స్త్రీ", (0, 6)),
        ("తెలుగు", (0, 2, 4, 6)),
    ):
        pieces = [bytes([b]) for b in sample.encode()]
        require(
            list(segmenter.utf8_boundaries(pieces, kind="grapheme")) == [(i, 3 * i) for i in stops],
            "Telugu conjunct endpoints",
        )
    return consonants


def check(directory, differential, order):
    source, snap, rows, segmenter = check_uncased_catalog(
        directory,
        rp.TELUGU,
        (5838, 2777, 508, 4550, 14860, 144036, 779768),
        differential,
        order,
        ("తెలుగు", "శైలి", "శైలి", "క్షి", "స్త్రీ", "కె\u0c55\u0c56", "౜", "౦౧౨౩౪౫౬౭౮౯", "౸౹౺౻౼౽౾"),
        (
            ("collate", "కై", "కె", "కై"),
            ("security", "తెలుగు", "తెలుగు", "విజయవాడ"),
            ("idna", "తెలుగు.example", "క\u200dష.example", "xn--1ocz5b4cb0a.example"),
        ),
    )
    added = {cp for cp, row in rows.items() if row["block"] == "telugu"}
    require(
        len(added) == 101
        and added <= set(range(0xC00, 0xC80))
        and not repertoire_checks.outside(generation.records.TELUGU_BLOCKS, "Telu")
        and Counter(rows[i]["general_category"] for i in added)
        == {"Lo": 58, "Mn": 17, "Mc": 7, "Nd": 10, "No": 7, "Po": 1, "So": 1}
        and rows[0xC5C]["age"] == "17.0"
        and rows[0xC5C]["name"] == "TELUGU ARCHAIC SHRII"
        and rows[0xC77]["general_category"] == "Po"
        and rows[0xC7F]["general_category"] == "So",
        "Telugu assignments and script coverage",
    )
    # Fraction digits encode coefficients. Odd powers of four have a
    # distinct zero digit, even powers have only one through three.
    for start, category, values in (
        (0xC66, "Nd", range(10)),
        (0xC78, "No", range(4)),
        (0xC7C, "No", range(1, 4)),
    ):
        for cp, value in enumerate(values, start):
            row = rows[cp]
            require(
                (row["general_category"], row["numeric_num"], row["numeric_den"])
                == (category, value, 1),
                "Telugu decimal or fraction digit",
            )
    consonants = _conjuncts(segmenter)
    _vowels(source.collator.normalizer, segmenter, consonants, rows)
    require(
        source.security.confusable("౦", "o")
        and source.security.confusable("ం", "౦")
        and source.security.check_identifier("తెలుగు") == "Single Script",
        "Telugu skeleton or identifier policy",
    )
    for bad in ("కa", "౦క", "క౧2", "క్\u200dష", "౜"):
        refuse(source.security.check_identifier, bad)
    options = Options(
        use_std3_ascii_rules=True, check_hyphens=True, check_bidi=True, check_joiners=True
    )
    for text, ace in (
        ("తెలుగు", "xn--1ocz5b4cb0a"),
        ("కై", "xn--zoc6h"),
        ("కై", "xn--zoc6h"),
        ("క్ష", "xn--zoc2ezc"),
        ("క్\u200dష", "xn--zoc2ezc263i"),
        ("క్\u200cష", "xn--zoc2ezcy63i"),
        ("౜", "xn--0qc"),
    ):
        require(
            source.idna.to_ascii(text, options, verify_dns_length=True) == ace
            and source.idna.to_unicode(ace, options) == (rp.nfc_lf(text), False),
            "Telugu IDNA round trip",
        )
    for bad in ("\u0c3cక", "క\u200dష", "క\u200cష", "క఼\u200dష"):
        refuse(source.idna.to_ascii, bad, options, verify_dns_length=True)
    check_pages(directory, snap, 1870)
    repertoire_checks.reject_relabel(directory, snap, rp.TAMIL)

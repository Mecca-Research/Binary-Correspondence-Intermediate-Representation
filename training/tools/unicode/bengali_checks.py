"""UC-9 Bengali. Check two-part vowels, nukta exclusions, conjuncts and numeric values."""

from collections import Counter

from bcir.hosted.training.unicode_idna import Options
from slm import record_profile as rp
from unicode import generation, repertoire_checks
from unicode.hebrew_arabic_checks import check_pages, check_uncased_catalog
from unicode.lookup_checks import refuse, require


def _normalization(engine, rows, segmenter):
    for scalar, base in (("ড়", "ড"), ("ঢ়", "ঢ"), ("য়", "য")):
        pair = base + "\u09bc"
        for form in ("NFD", "NFC", "NFKD", "NFKC"):
            require(
                engine.normalize(form, scalar) == engine.normalize(form, pair) == pair,
                "excluded Bengali nukta composition",
            )
        require(
            tuple(rp.raw_alignment(scalar)) == (((0, 3),), ((0, 3),)),
            "Bengali decomposition origin",
        )

    # The second part of O or AU is a class-zero mark. NFC composes
    # across this boundary and both input ranges belong to the result.
    for split, vowel in (("\u09c7\u09be", "ো"), ("\u09c7\u09d7", "ৌ")):
        require(
            engine.normalize("NFD", vowel) == engine.normalize("NFKD", vowel) == split
            and engine.normalize("NFC", split) == engine.normalize("NFKC", split) == vowel
            and rp.nfc_lf(split[::-1]) == split[::-1]
            and tuple(rp.raw_alignment("ক্ষ" + split))[-1] == ((9, 12), (12, 15)),
            "Bengali two-part vowel",
        )
        for label in ("ক" + split, "ক" + vowel, "ক্ষ" + split, "ক্ষ" + vowel):
            raw = label.encode()
            for offset in range(len(raw) + 1):
                chunks = (raw[:offset], raw[offset:])
                require(
                    list(segmenter.utf8_boundaries(chunks, kind="grapheme"))
                    == [(0, 0), (len(label), len(raw))],
                    "split vowel boundary",
                )
    require(
        rows[0x9BC]["ccc"] == 7
        and rows[0x9CD]["ccc"] == 9
        and rows[0x9FE]["ccc"] == 230
        and rp.nfc_lf("ক\u09cd\u09bcষ") == "ক\u09bc\u09cdষ"
        and tuple(rp.raw_alignment("ক\u09cd\u09bcষ"))
        == (((0, 3),), ((6, 9),), ((3, 6),), ((9, 12),))
        and rp.nfc_lf("ক" + "\u09fe\u09cd\u09bc" * 32)
        == "ক" + "\u09bc" * 32 + "\u09cd" * 32 + "\u09fe" * 32,
        "Bengali mark ordering and logical provenance",
    )


def _conjuncts(segmenter):
    consonants = {
        *range(0x995, 0x9A9),
        *range(0x9AA, 0x9B1),
        0x9B2,
        *range(0x9B6, 0x9BA),
        0x9DC,
        0x9DD,
        0x9DF,
        0x9F0,
        0x9F1,
    }
    require(
        {i for i in range(0x980, 0xA00) if segmenter.lookup(i).incb == "Consonant"} == consonants
        and segmenter.lookup(0x9CD).incb == "Linker",
        "Bengali conjunct properties",
    )
    repertoire_checks.conjunct_pairs(segmenter, consonants, "্")
    for sample, stops in (
        ("কষ", (0, 1, 2)),
        ("অ্ক", (0, 2, 3)),
        ("কৎ", (0, 1, 2)),
        ("ক্ষি", (0, 4)),
        ("ক়্ষ", (0, 4)),
        ("ক্\u200dষি", (0, 5)),
        ("ক্\u200cষি", (0, 3, 5)),
        ("স্ত্র", (0, 5)),
        ("ক্াষ", (0, 4)),
    ):
        pieces = [bytes([b]) for b in sample.encode()]
        require(
            list(segmenter.utf8_boundaries(pieces, kind="grapheme")) == [(i, 3 * i) for i in stops],
            "Bengali conjunct boundary",
        )


def check(directory, differential, order):
    source, snap, rows, segmenter = check_uncased_catalog(
        directory,
        rp.BENGALI,
        (5774, 2437, 480, 4189, 13224, 134792, 730503),
        differential,
        order,
        ("বাংলা", "পড়া", "পড়া", "কো", "কৌ", "ক্ষৌ", "ক়্ষ", "স্ত্র", "ৰৱ", "০১২৩৪৫৬৭৮৯", "৳১২", "ক৾"),
        (
            ("collate", "কৌ", "কো", "কৌ"),
            ("security", "বাংলা", "বাংলা", "ঢাকা"),
            ("idna", "বাংলা.example", "ক\u200dষ.example", "xn--54b7fta0cc.example"),
        ),
    )
    added = {cp for cp, row in rows.items() if row["block"] == "bengali"}
    require(
        len(added) == 96
        and added <= set(range(0x980, 0xA00))
        and not repertoire_checks.outside(generation.records.BENGALI_BLOCKS, "Beng")
        and Counter(rows[i]["general_category"] for i in added)
        == {"Lo": 55, "Mn": 10, "Mc": 10, "Nd": 10, "No": 6, "Sc": 3, "So": 1, "Po": 1},
        "Bengali assignments and script coverage",
    )
    for digit in range(10):
        row = rows[0x9E6 + digit]
        require(
            (row["general_category"], row["numeric_num"], row["numeric_den"]) == ("Nd", digit, 1),
            "Bengali digit value",
        )
    # Historical currency numerators and denominator have exact rational
    # numeric values. They are separate from the decimal digits.
    for cp, value in enumerate(((1, 16), (1, 8), (3, 16), (1, 4), (3, 4), (16, 1)), 0x9F4):
        r = rows[cp]
        require(
            r["general_category"] == "No" and (r["numeric_num"], r["numeric_den"]) == value,
            "Bengali currency value",
        )
    _normalization(source.collator.normalizer, rows, segmenter)
    _conjuncts(segmenter)
    require(
        source.security.confusable("০", "o")
        and source.security.confusable("ৰ", "র")
        and source.security.check_identifier("বাংলা") == "Single Script",
        "Bengali skeleton or identifier policy",
    )
    for bad in ("কa", "১ক", "ক১2", "ক্\u200dষ"):
        refuse(source.security.check_identifier, bad)
    options = Options(
        use_std3_ascii_rules=True, check_hyphens=True, check_bidi=True, check_joiners=True
    )
    for text, ace in (
        ("বাংলা", "xn--54b7fta0cc"),
        ("পড়া", "xn--15br9ci"),
        ("কো", "xn--p5b2i"),
        ("কৌ", "xn--p5b4i"),
        ("ক্\u200dষ", "xn--p5b2ezc687j"),
        ("ক্\u200cষ", "xn--p5b2ezc287j"),
    ):
        require(
            source.idna.to_ascii(text, options, verify_dns_length=True) == ace
            and source.idna.to_unicode(ace, options) == (rp.nfc_lf(text), False),
            "Bengali IDNA round trip",
        )
    for bad in ("\u09bcক", "ক\u200dষ", "ক\u200cষ", "ক\u09bc\u200dষ"):
        refuse(source.idna.to_ascii, bad, options, verify_dns_length=True)
    check_pages(directory, snap, 1435)
    repertoire_checks.reject_relabel(directory, snap, rp.DEVANAGARI)

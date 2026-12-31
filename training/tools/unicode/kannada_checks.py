"""UC-9 Kannada. Check recursive vowel composition and virama boundaries."""

from collections import Counter

from bcir.hosted.training.unicode_idna import Options
from slm import record_profile as rp
from unicode import generation, repertoire_checks
from unicode.hebrew_arabic_checks import check_pages, check_uncased_catalog
from unicode.lookup_checks import refuse, require


def _vowels(engine, segmenter, letters, rows):
    for sign, parts, expanded in (
        ("\u0cc0", "\u0cbf\u0cd5", "\u0cbf\u0cd5"),
        ("\u0cc7", "\u0cc6\u0cd5", "\u0cc6\u0cd5"),
        ("\u0cc8", "\u0cc6\u0cd6", "\u0cc6\u0cd6"),
        ("\u0cca", "\u0cc6\u0cc2", "\u0cc6\u0cc2"),
        ("\u0ccb", "\u0cca\u0cd5", "\u0cc6\u0cc2\u0cd5"),
    ):
        require(
            rows[ord(sign)]["decomposition"] == " ".join(f"{ord(c):04X}" for c in parts)
            and all(rows[ord(c)]["ccc"] == 0 for c in sign + parts),
            "Kannada vowel mapping",
        )
        for spelling in dict.fromkeys((sign, parts, expanded)):
            for form in ("NFD", "NFC", "NFKD", "NFKC"):
                expected = sign if form.endswith("C") else expanded
                for quick in (True, False):
                    require(
                        engine.normalize(form, spelling, quick=quick) == expected,
                        "Kannada vowel normalization",
                    )
            for cp in letters:
                text = chr(cp) + spelling
                raw = text.encode()
                spans = tuple((i, i + 3) for i in range(3, len(raw), 3))
                require(
                    rp.nfc_lf(text) == chr(cp) + sign
                    and tuple(rp.raw_alignment(text)) == (((0, 3),), spans),
                    "Kannada vowel byte ranges",
                )
                for i in range(len(raw) + 1):
                    require(
                        list(segmenter.utf8_boundaries([raw[:i], raw[i:]], kind="grapheme"))
                        == [(0, 0), (len(text), len(raw))],
                        "Kannada vowel boundary",
                    )

    # Swapping UU and the length mark gives EE followed by UU, not OO.
    unordered = "ಕ\u0ccd\u0cbcಷ"
    require(
        rp.nfc_lf("ಕ\u0cc6\u0cd5\u0cc2") == "ಕ\u0cc7\u0cc2"
        and [rows[i]["ccc"] for i in (0xCBC, 0xCCD)] == [7, 9]
        and rp.nfc_lf(unordered) == "ಕ\u0cbc\u0ccdಷ"
        and tuple(rp.raw_alignment(unordered)) == (((0, 3),), ((6, 9),), ((3, 6),), ((9, 12),)),
        "Kannada combining order or provenance",
    )


def _virama(segmenter, letters):
    # In Unicode 17 the virama extends the preceding grapheme. GB9c does
    # not join the following Kannada letter.
    require(
        all(segmenter.lookup(cp).incb == "None" for cp in letters)
        and segmenter.lookup(0xCCD).incb == "Extend"
        and not any(
            segmenter.lookup(cp).incb in ("Consonant", "Linker") for cp in range(0xC80, 0xD00)
        ),
        "Kannada conjunct properties",
    )
    for left in letters:
        for right in letters:
            raw = (chr(left) + "\u0ccd" + chr(right)).encode()
            for i in range(len(raw) + 1):
                pieces = (raw[:i], raw[i:])
                require(
                    list(segmenter.utf8_boundaries(pieces, kind="grapheme"))
                    == [(0, 0), (2, 6), (3, 9)]
                    and list(segmenter.utf8_boundaries(pieces, kind="word")) == [(0, 0), (3, 9)],
                    "Kannada virama split",
                )
    for sample, stops in (
        ("ಕ್ಷಿ", (0, 2, 4)),
        ("ಕ್\u200dಷ", (0, 3, 4)),
        ("ಕ್\u200cಷ", (0, 3, 4)),
        ("ಸ್ತ್ರೀ", (0, 2, 4, 6)),
        ("ಕನ್ನಡ", (0, 1, 3, 4, 5)),
    ):
        pieces = [bytes([b]) for b in sample.encode()]
        require(
            list(segmenter.utf8_boundaries(pieces, kind="grapheme")) == [(i, 3 * i) for i in stops],
            "Kannada grapheme endpoints",
        )


def check(directory, differential, order):
    source, snap, rows, segmenter = check_uncased_catalog(
        directory,
        rp.KANNADA,
        (5858, 2852, 513, 4621, 15163, 145872, 790210),
        differential,
        order,
        ("ಕನ್ನಡ", "ಕ್ಷಿ", "ಸ್ತ್ರೀ", "ಕೋ", "ಕೋ", "ಕೋ", "ಮೈಸೂರು", "೜", "೦೧೨೩೪೫೬೭೮೯"),
        (
            ("collate", "ಕೋ", "ಕೊ", "ಕೋ"),
            ("security", "ಕನ್ನಡ", "ಕನ್ನಡ", "ಬೆಂಗಳೂರು"),
            ("idna", "ಕನ್ನಡ.example", "ಕ\u200dಷ.example", "xn--nscyua8p.example"),
        ),
    )
    added = {cp for cp, row in rows.items() if row["block"] == "kannada"}
    require(
        len(added) == 92
        and added <= set(range(0xC80, 0xD00))
        and not repertoire_checks.outside(generation.records.KANNADA_BLOCKS, "Knda")
        and Counter(rows[i]["general_category"] for i in added)
        == {"Lo": 58, "Mn": 8, "Mc": 15, "Nd": 10, "Po": 1}
        and rows[0xCDC]["age"] == "17.0"
        and rows[0xCDC]["name"] == "KANNADA ARCHAIC SHRII"
        and rows[0xCF3]["age"] == "15.0"
        and rows[0xC84]["general_category"] == "Po",
        "Kannada assignments and script coverage",
    )
    for value in range(10):
        row = rows[0xCE6 + value]
        require(
            (row["general_category"], row["numeric_num"], row["numeric_den"]) == ("Nd", value, 1),
            "Kannada decimal digit",
        )
    letters = sorted(i for i in added if rows[i]["general_category"] == "Lo")
    _virama(segmenter, letters)
    _vowels(source.collator.normalizer, segmenter, letters, rows)
    require(
        source.security.confusable("೦", "O")
        and source.security.confusable("೧", "౧")
        and source.security.check_identifier("ಕನ್ನಡ") == "Single Script",
        "Kannada skeleton or identifier policy",
    )
    for bad in ("ಕa", "೦ಕ", "ಕ೧2", "ಕ್\u200dಷ", "೜"):
        refuse(source.security.check_identifier, bad)
    options = Options(
        use_std3_ascii_rules=True, check_hyphens=True, check_bidi=True, check_joiners=True
    )
    for text, ace in (
        ("ಕನ್ನಡ", "xn--nscyua8p"),
        ("ಕೀ", "xn--nsc0g"),
        ("ಕೇ", "xn--nsc4h"),
        ("ಕೈ", "xn--nsc6h"),
        ("ಕೊ", "xn--nsc0i"),
        ("ಕೋ", "xn--nsc2i"),
        ("ಕೋ", "xn--nsc2i"),
        ("ಕೋ", "xn--nsc2i"),
        ("ಕ್ಷ", "xn--nsc2ezc"),
        ("ಕ್\u200dಷ", "xn--nsc2ezcu80i"),
        ("ಕ್\u200cಷ", "xn--nsc2ezc870i"),
        ("೜", "xn--ouc"),
    ):
        require(
            source.idna.to_ascii(text, options, verify_dns_length=True) == ace
            and source.idna.to_unicode(ace, options) == (rp.nfc_lf(text), False),
            "Kannada IDNA round trip",
        )
    for bad in ("\u0cbcಕ", "ಕ\u200dಷ", "ಕ\u200cಷ", "ಕ಼\u200dಷ"):
        refuse(source.idna.to_ascii, bad, options, verify_dns_length=True)
    check_pages(directory, snap, 1962)
    repertoire_checks.reject_relabel(directory, snap, rp.TELUGU)

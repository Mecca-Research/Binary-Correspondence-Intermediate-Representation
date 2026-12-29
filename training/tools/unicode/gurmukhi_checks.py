"""UC-9 Gurmukhi. Check nukta, addak, virama, vowels and the original byte ranges."""

from collections import Counter

from bcir.hosted.training.unicode_idna import Options
from slm import record_profile as rp
from unicode import generation, repertoire_checks
from unicode.hebrew_arabic_checks import check_pages, check_uncased_catalog
from unicode.lookup_checks import refuse, require


def _normalization(engine, rows):
    # All six letters with canonical decompositions are composition exclusions.
    for scalar, base in (("ਲ਼", "ਲ"), ("ਸ਼", "ਸ"), ("ਖ਼", "ਖ"), ("ਗ਼", "ਗ"), ("ਜ਼", "ਜ"), ("ਫ਼", "ਫ")):
        pair = base + "\u0a3c"
        for form in ("NFC", "NFD", "NFKC", "NFKD"):
            require(
                engine.normalize(form, scalar) == engine.normalize(form, pair) == pair,
                "excluded Gurmukhi nukta composition",
            )
        require(
            tuple(rp.raw_alignment(scalar)) == (((0, 3),), ((0, 3),))
            and tuple(rp.raw_alignment(pair)) == (((0, 3),), ((3, 6),)),
            "Gurmukhi nukta origins",
        )
    # RRA is independent. The visually similar DDA with nukta stays distinct.
    require(
        rp.nfc_lf("ੜ") == "ੜ" and rp.nfc_lf("ਡ਼") == "ਡ਼",
        "Gurmukhi RRA",
    )
    require(
        rows[0xA3C]["ccc"] == 7
        and rows[0xA4D]["ccc"] == 9
        and rows[0xA71]["ccc"] == 0
        and rp.nfc_lf("ਕ਼੍ਰ") == "ਕ਼੍ਰ"
        and tuple(rp.raw_alignment("ਕ਼੍ਰ")) == (((0, 3),), ((6, 9),), ((3, 6),), ((9, 12),)),
        "Gurmukhi nukta order and logical provenance",
    )
    run = "\u0a4d\u0a3c" * 32
    ordered = "\u0a3c" * 32 + "\u0a4d" * 32
    for barrier in ("ੱ", "ਿ", "ੰ", "ਂ"):
        require(
            rp.nfc_lf("ਪ" + run + barrier + run) == "ਪ" + ordered + barrier + ordered,
            "Gurmukhi mark crossed a class-zero sign",
        )
    require(
        len({rp.nfc_lf(s) for s in ("ਕਁ", "ਕਂ", "ਕੰ", "ਕੱ", "ਕੱਂ", "ਕਂੱ")}) == 6,
        "Gurmukhi adak bindi, bindi, tippi and addak",
    )


def _boundaries(segmenter, letters):
    # In Unicode 17 the virama has InCB=Extend. Neither it nor addak
    # links two letters under GB9c. The pair remains one word.
    require(
        all(segmenter.lookup(cp).incb == "None" for cp in letters)
        and all(segmenter.lookup(cp).incb == "Extend" for cp in (0xA4D, 0xA71)),
        "Gurmukhi conjunct properties",
    )
    for left in letters:
        for right in letters:
            for sign in ("\u0a4d", "\u0a71"):
                raw = (chr(left) + sign + chr(right)).encode()
                for offset in range(len(raw) + 1):
                    parts = (raw[:offset], raw[offset:])
                    require(
                        list(segmenter.utf8_boundaries(parts, kind="grapheme"))
                        == [(0, 0), (2, 6), (3, 9)]
                        and list(segmenter.utf8_boundaries(parts, kind="word")) == [(0, 0), (3, 9)],
                        "Gurmukhi virama or addak split",
                    )
    for sample, stops in (
        ("ਕ਼੍ਖ", (0, 3, 4)),
        ("ਕ੍\u200dਖ", (0, 3, 4)),
        ("ਕ੍\u200cਖ", (0, 3, 4)),
        ("ਕ੍ਖ੍ਗ", (0, 2, 4, 5)),
        ("ਸ੍ਰੀ", (0, 2, 4)),
        ("ਸਿੱਖੀ", (0, 3, 5)),
        ("ਪੱਕਾ", (0, 2, 4)),
        ("ਕੑ", (0, 2)),
        ("ਕੵ", (0, 2)),
        ("ਅੰਮ੍ਰਿਤਸਰ", (0, 2, 4, 6, 7, 8, 9)),
    ):
        pieces = [bytes([b]) for b in sample.encode()]
        require(
            list(segmenter.utf8_boundaries(pieces, kind="grapheme")) == [(i, 3 * i) for i in stops],
            "Gurmukhi grapheme endpoints",
        )
    for vowel in "ਾਿੀੁੂੇੈੋੌ":
        raw = ("ਕ" + vowel).encode()
        require(
            list(segmenter.utf8_boundaries([raw], kind="grapheme")) == [(0, 0), (2, 6)]
            and tuple(rp.raw_alignment("ਕ" + vowel)) == (((0, 3),), ((3, 6),)),
            "Gurmukhi vowel or logical byte order",
        )


def check(directory, differential, order):
    source, snap, rows, segmenter = check_uncased_catalog(
        directory,
        rp.GURMUKHI,
        (5798, 2495, 486, 4253, 13515, 136563, 739592),
        differential,
        order,
        ("ਗੁਰਮੁਖੀ", "ਪੰਜਾਬੀ", "ਖ਼ਬਰ", "ਖ਼ਬਰ", "ਕ਼੍ਰ", "ਪੱਕਾ", "ਸਿੱਖੀ", "ਸ੍ਰੀ", "੦੧੨੩੪੫੬੭੮੯", "ੴ"),
        (
            ("collate", "ਖ਼ਬਰ", "ਖਬਰ", "ਖ਼ਬਰ"),
            ("security", "ਪੰਜਾਬੀ", "ਪੰਜਾਬੀ", "ਅੰਮ੍ਰਿਤਸਰ"),
            ("idna", "ਪੰਜਾਬੀ.example", "ਕ\u200dਖ.example", "xn--k9b1ah5el8z.example"),
        ),
    )
    added = {cp for cp, row in rows.items() if row["block"] == "gurmukhi"}
    require(
        len(added) == 80
        and added <= set(range(0xA00, 0xA80))
        and not repertoire_checks.outside(generation.records.GURMUKHI_BLOCKS, "Guru")
        and Counter(rows[i]["general_category"] for i in added)
        == {"Lo": 51, "Mn": 14, "Mc": 4, "Nd": 10, "Po": 1},
        "Gurmukhi assignments and script coverage",
    )
    for digit in range(10):
        row = rows[0xA66 + digit]
        require(
            (row["general_category"], row["numeric_num"], row["numeric_den"]) == ("Nd", digit, 1),
            "Gurmukhi digit value",
        )
    _normalization(source.collator.normalizer, rows)
    _boundaries(segmenter, sorted(i for i in added if rows[i]["general_category"] == "Lo"))
    require(
        source.security.confusable("੦", "o")
        and source.security.confusable("੧", "9")
        and source.security.check_identifier("ਪੰਜਾਬੀ") == "Single Script",
        "Gurmukhi skeleton or identifier policy",
    )
    for bad in ("ਕa", "੧ਕ", "ਕ੧2", "ਕ੍\u200dਖ"):
        refuse(source.security.check_identifier, bad)
    options = Options(
        use_std3_ascii_rules=True, check_hyphens=True, check_bidi=True, check_joiners=True
    )
    for text, ace in (
        ("ਪੰਜਾਬੀ", "xn--k9b1ah5el8z"),
        ("ਖ਼ਬਰ", "xn--e9b8bm0c"),
        ("ਖ਼ਬਰ", "xn--e9b8bm0c"),
        ("ਪੱਕਾ", "xn--d9b5b5cwk"),
        ("ਕ੍\u200dਖ", "xn--d9bc8nq07f"),
        ("ਕ੍\u200cਖ", "xn--d9bc8nm07f"),
    ):
        require(
            source.idna.to_ascii(text, options, verify_dns_length=True) == ace
            and source.idna.to_unicode(ace, options) == (rp.nfc_lf(text), False),
            "Gurmukhi IDNA round trip",
        )
    for bad in ("\u0a3cਕ", "ਕ\u200dਖ", "ਕ\u200cਖ", "ਕ਼\u200dਖ", "ਕੱ\u200dਖ"):
        refuse(source.idna.to_ascii, bad, options, verify_dns_length=True)
    check_pages(directory, snap, 1515)
    repertoire_checks.reject_relabel(directory, snap, rp.BENGALI)

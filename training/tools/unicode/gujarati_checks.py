"""UC-9 Gujarati. Check mark order, conjuncts, vowel distinctions and source bytes."""

from collections import Counter

from bcir.hosted.training.unicode_idna import Options
from slm import record_profile as rp
from unicode import generation, repertoire_checks
from unicode.hebrew_arabic_checks import check_pages, check_uncased_catalog
from unicode.lookup_checks import refuse, require


def _normalization(engine, rows, points):
    # All 91 assignments are stable as individual scalars. Nukta and
    # virama do reorder when adjacent, preserving their original spans.
    unordered = "ક\u0acd\u0abcષ"
    ordered = "ક\u0abc\u0acdષ"
    require(rows[0xABC]["ccc"] == 7 and rows[0xACD]["ccc"] == 9, "Gujarati mark classes")
    # JA + nukta and E + AA pass Quick_Check. Exercise the composition
    # table too, so a spurious mapping to ZHA or vowel sign O cannot hide.
    stable = [*(chr(cp) for cp in points), ordered, "જ઼", "કેા"]
    for form in ("NFC", "NFD", "NFKC", "NFKD"):
        for quick in (True, False):
            require(
                all(engine.normalize(form, text, quick=quick) == text for text in stable)
                and engine.normalize(form, unordered, quick=quick) == ordered,
                "Gujarati scalar stability or canonical order",
            )
    require(
        tuple(rp.raw_alignment(unordered)) == (((0, 3),), ((6, 9),), ((3, 6),), ((9, 12),))
        and tuple(rp.raw_alignment(ordered)) == (((0, 3),), ((3, 6),), ((6, 9),), ((9, 12),)),
        "Gujarati reordered byte spans",
    )
    run = "\u0acd\u0abc" * 32
    sorted_marks = "\u0abc" * 32 + "\u0acd" * 32
    for barrier in ("િ", "ુ", "ૉ", "૽"):
        require(
            rp.nfc_lf("ક" + run + barrier + run) == "ક" + sorted_marks + barrier + sorted_marks,
            "Gujarati mark crossed a class-zero sign",
        )
    require(
        len({rp.nfc_lf(t) for t in ("કૅ", "કે", "કૉ", "કો", "કેા", "કૌ")}) == 6
        and len({rp.nfc_lf(t) for t in ("જ", "જ઼", "ૹ")}) == 3,
        "Gujarati vowel or ZHA distinction",
    )


def _boundaries(segmenter):
    consonants = {
        *range(0xA95, 0xAA9),
        *range(0xAAA, 0xAB1),
        0xAB2,
        0xAB3,
        *range(0xAB5, 0xABA),
        0xAF9,
    }
    require(
        {i for i in range(0xA80, 0xB00) if segmenter.lookup(i).incb == "Consonant"} == consonants
        and segmenter.lookup(0xACD).incb == "Linker"
        and all(segmenter.lookup(i).incb == "Extend" for i in range(0xAFA, 0xB00)),
        "Gujarati conjunct properties",
    )
    repertoire_checks.conjunct_pairs(segmenter, consonants, "\u0acd")
    for sample, stops in (
        ("કષ", (0, 1, 2)),
        ("અ્ક", (0, 2, 3)),
        ("ક્ષિ", (0, 4)),
        ("ક\u0acd\u0abcષ", (0, 4)),
        ("ક્\u200dષ", (0, 4)),
        ("ક્\u200cષ", (0, 3, 4)),
        ("ક્ાષ", (0, 3, 4)),
        ("સ્ત્રી", (0, 6)),
        ("જ્ઞ", (0, 3)),
        ("ક્૽ષ", (0, 4)),
    ):
        pieces = [bytes([b]) for b in sample.encode()]
        require(
            list(segmenter.utf8_boundaries(pieces, kind="grapheme")) == [(i, 3 * i) for i in stops],
            "Gujarati conjunct endpoints",
        )
    for sign in "ાિીુૂૃૄૅેૈૉોૌૢૣ":
        for base in ("ક", "ક્ષ"):
            text = base + sign
            raw = text.encode()
            end = len(raw)
            require(
                tuple(rp.raw_alignment(text))[-1] == ((end - 3, end),),
                "Gujarati vowel provenance",
            )
            for offset in range(end + 1):
                parts = (raw[:offset], raw[offset:])
                require(
                    list(segmenter.utf8_boundaries(parts, kind="grapheme"))
                    == [(0, 0), (len(text), end)],
                    "Gujarati vowel split",
                )


def check(directory, differential, order):
    source, snap, rows, segmenter = check_uncased_catalog(
        directory,
        rp.GUJARATI,
        (5798, 2566, 496, 4321, 13808, 138387, 749920),
        differential,
        order,
        (
            "ગુજરાતી",
            "સુરત",
            "ક\u0acd\u0abcષ",
            "જ્ઞ",
            "ક્ષિ",
            "સ્ત્રી",
            "કૉ",
            "કો",
            "ૹ",
            "૦૧૨૩૪૫૬૭૮૯",
            "૱૧૨",
        ),
        (
            ("collate", "ક\u0abc\u0acdષ", "કષ", "ક\u0acd\u0abcષ"),
            ("security", "ગુજરાતી", "ગુજરાતી", "સુરત"),
            ("idna", "ગુજરાતી.example", "ક\u200dષ.example", "xn--2dcky1czdnc.example"),
        ),
    )
    added = {cp for cp, row in rows.items() if row["block"] == "gujarati"}
    require(
        len(added) == 91
        and added <= set(range(0xA80, 0xB00))
        and not repertoire_checks.outside(generation.records.GUJARATI_BLOCKS, "Gujr")
        and Counter(rows[i]["general_category"] for i in added)
        == {"Lo": 53, "Mn": 19, "Mc": 7, "Nd": 10, "Po": 1, "Sc": 1}
        and rows[0xAF0]["general_category"] == "Po"
        and rows[0xAF1]["general_category"] == "Sc",
        "Gujarati assignments and script coverage",
    )
    for digit in range(10):
        row = rows[0xAE6 + digit]
        require(
            (row["general_category"], row["numeric_num"], row["numeric_den"]) == ("Nd", digit, 1),
            "Gujarati digit value",
        )
    _normalization(source.collator.normalizer, rows, added)
    _boundaries(segmenter)
    require(
        source.security.confusable("૦", "o")
        and source.security.confusable("૩", "3")
        and source.security.check_identifier("ગુજરાતી") == "Single Script",
        "Gujarati skeleton or identifier policy",
    )
    for bad in ("કa", "૦ક", "ક૧2", "ક્\u200dષ"):
        refuse(source.security.check_identifier, bad)
    options = Options(
        use_std3_ascii_rules=True, check_hyphens=True, check_bidi=True, check_joiners=True
    )
    for text, ace in (
        ("ગુજરાતી", "xn--2dcky1czdnc"),
        ("ક્ષ", "xn--0dc2ezc"),
        ("ક\u0acd\u0abcષ", "xn--0dc2eo2e"),
        ("ક\u0abc\u0acdષ", "xn--0dc2eo2e"),
        ("ક્\u200dષ", "xn--0dc2ezc812j"),
        ("ક્\u200cષ", "xn--0dc2ezc412j"),
    ):
        require(
            source.idna.to_ascii(text, options, verify_dns_length=True) == ace
            and source.idna.to_unicode(ace, options) == (rp.nfc_lf(text), False),
            "Gujarati IDNA round trip",
        )
    for bad in ("\u0abcક", "ક\u200dષ", "ક\u200cષ", "ક઼\u200dષ"):
        refuse(source.idna.to_ascii, bad, options, verify_dns_length=True)
    check_pages(directory, snap, 1606)
    repertoire_checks.reject_relabel(directory, snap, rp.GURMUKHI)

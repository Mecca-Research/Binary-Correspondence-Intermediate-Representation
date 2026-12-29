"""UC-9 Tamil. Check pulli, split vowels, numeric signs and source byte ranges."""

from collections import Counter

from bcir.hosted.training.unicode_idna import Options
from slm import record_profile as rp
from unicode import generation, repertoire_checks
from unicode.hebrew_arabic_checks import check_pages, check_uncased_catalog
from unicode.lookup_checks import refuse, require


def _vowels(engine, segmenter, letters):
    # Independent AU starts with a letter. The other three pairs are signs.
    for vowel, split in (("ஔ", "ஔ"), ("ொ", "ொ"), ("ோ", "ோ"), ("ௌ", "ௌ")):
        for form in ("NFD", "NFC", "NFKD", "NFKC"):
            expected = vowel if form.endswith("C") else split
            for quick in (True, False):
                require(
                    engine.normalize(form, vowel, quick=quick)
                    == engine.normalize(form, split, quick=quick)
                    == expected
                    and engine.normalize(form, split[::-1], quick=quick) == split[::-1],
                    "Tamil two-part vowel",
                )
        for base in ("",) if vowel == "ஔ" else map(chr, sorted(letters)):
            start = len(base.encode())
            require(
                rp.nfc_lf(base + split) == base + vowel
                and tuple(rp.raw_alignment(base + vowel))[-1] == ((start, start + 3),)
                and tuple(rp.raw_alignment(base + split))[-1]
                == ((start, start + 3), (start + 3, start + 6)),
                "Tamil vowel source ranges",
            )
            for text in (base + vowel, base + split):
                raw = text.encode()
                for i in range(len(raw) + 1):
                    require(
                        list(segmenter.utf8_boundaries([raw[:i], raw[i:]], kind="grapheme"))
                        == [(0, 0), (len(text), len(raw))],
                        "Tamil vowel boundary",
                    )


def _pulli(segmenter, letters):
    # GB9 keeps pulli with the preceding letter. GB9c does not join the next one.
    require(
        all(segmenter.lookup(cp).incb == "None" for cp in letters)
        and segmenter.lookup(0xBCD).incb == "Extend",
        "Tamil conjunct properties",
    )
    for left in letters:
        for right in letters:
            raw = (chr(left) + "\u0bcd" + chr(right)).encode()
            for i in range(len(raw) + 1):
                parts = (raw[:i], raw[i:])
                require(
                    list(segmenter.utf8_boundaries(parts, kind="grapheme"))
                    == [(0, 0), (2, 6), (3, 9)]
                    and list(segmenter.utf8_boundaries(parts, kind="word")) == [(0, 0), (3, 9)],
                    "Tamil pulli split",
                )
    for sample, stops in (
        ("க்ஷி", (0, 2, 4)),
        ("க்\u200dஷ", (0, 3, 4)),
        ("க்\u200cஷ", (0, 3, 4)),
        ("க்க்க", (0, 2, 4, 5)),
        ("ஸ்ரீ", (0, 2, 4)),
        ("தமிழ்", (0, 1, 3, 5)),
    ):
        pieces = [bytes([b]) for b in sample.encode()]
        require(
            list(segmenter.utf8_boundaries(pieces, kind="grapheme")) == [(i, 3 * i) for i in stops],
            "Tamil grapheme endpoints",
        )


def check(directory, differential, order):
    source, snap, rows, segmenter = check_uncased_catalog(
        directory,
        rp.TAMIL,
        (5834, 2701, 502, 4458, 14400, 141878, 768134),
        differential,
        order,
        ("தமிழ்", "ஔவை", "ஔவை", "க்ஷி", "ஸ்ரீ", "கொ", "கோ", "கௌ", "௦௧௨௩௪௫௬௭௮௯", "௰௱௲௹"),
        (
            ("collate", "கோவை", "கொவை", "கோவை"),
            ("security", "தமிழ்", "தமிழ்", "சென்னை"),
            ("idna", "தமிழ்.example", "க\u200dஷ.example", "xn--rlcus7b3d.example"),
        ),
    )
    added = {cp for cp, row in rows.items() if row["block"] == "tamil"}
    require(
        len(added) == 72
        and added <= set(range(0xB80, 0xC00))
        and repertoire_checks.outside(generation.records.TAMIL_BLOCKS, "Taml")
        == {"Tamil Supplement": 51}
        and Counter(rows[i]["general_category"] for i in added)
        == {"Lo": 37, "Mn": 3, "Mc": 11, "Nd": 10, "No": 3, "So": 7, "Sc": 1}
        and rows[0xBF9]["general_category"] == "Sc"
        and rows[0xBCD]["ccc"] == 9,
        "Tamil assignments and script coverage",
    )
    for cp, value in enumerate((*range(10), 10, 100, 1000), 0xBE6):
        row = rows[cp]
        require(
            (row["general_category"], row["numeric_num"], row["numeric_den"])
            == ("Nd" if value < 10 else "No", value, 1),
            "Tamil digit or numeric sign",
        )
    letters = {cp for cp in added if rows[cp]["general_category"] == "Lo"}
    _vowels(source.collator.normalizer, segmenter, letters)
    _pulli(segmenter, letters)
    require(
        source.security.confusable("௦", "o")
        and source.security.confusable("௧", "க")
        and source.security.check_identifier("தமிழ்") == "Single Script",
        "Tamil skeleton or identifier policy",
    )
    for bad in ("கa", "௦க", "க௧2", "க்\u200dஷ"):
        refuse(source.security.check_identifier, bad)
    options = Options(
        use_std3_ascii_rules=True, check_hyphens=True, check_bidi=True, check_joiners=True
    )
    for text, ace in (
        ("தமிழ்", "xn--rlcus7b3d"),
        ("ஔ", "xn--blc"),
        ("கொ", "xn--clc0i"),
        ("கோ", "xn--clc2i"),
        ("கௌ", "xn--clc4i"),
        ("க்ஷ", "xn--clc2ezc"),
        ("க்\u200dஷ", "xn--clc2ezcs56i"),
        ("க்\u200cஷ", "xn--clc2ezc646i"),
    ):
        require(
            source.idna.to_ascii(text, options, verify_dns_length=True) == ace
            and source.idna.to_unicode(ace, options) == (rp.nfc_lf(text), False),
            "Tamil IDNA round trip",
        )
    for bad in ("\u0bcdக", "க\u200dஷ", "க\u200cஷ", "கி\u200dஷ"):
        refuse(source.idna.to_ascii, bad, options, verify_dns_length=True)
    check_pages(directory, snap, 1769)
    repertoire_checks.reject_relabel(directory, snap, rp.ODIA)

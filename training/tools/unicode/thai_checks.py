"""UC-9 Thai. Canonical reordering, source offsets and contextual collation."""

from collections import Counter

from bcir.hosted.training.unicode_idna import Options
from slm import record_profile as rp
from unicode import generation, repertoire_checks
from unicode.hebrew_arabic_checks import check_pages, check_uncased_catalog
from unicode.lookup_checks import refuse, require


def _splits(segmenter, text, grapheme, word):
    raw = text.encode()
    for kind, stops in (("grapheme", grapheme), ("word", word)):
        expected = [(i, 3 * i) for i in stops]
        for i in range(len(raw) + 1):
            require(
                list(segmenter.utf8_boundaries((raw[:i], raw[i:]), kind=kind)) == expected,
                f"Thai {kind} at byte {i} in {text!r}",
            )


def _marks(collator, segmenter, rows):
    engine = collator.normalizer
    require(
        {cp: row["ccc"] for cp, row in rows.items() if row["ccc"]}
        == {0xE38: 103, 0xE39: 103, 0xE3A: 9, **dict.fromkeys(range(0xE48, 0xE4C), 107)},
        "Thai mark classes",
    )
    for cp in range(0xE01, 0xE2F):
        letter = chr(cp)
        for vowel in "เแโใไ":
            # DUCET contracts a preposed vowel with the following consonant.
            require(
                collator.elements(vowel + letter)
                == collator.elements(letter) + collator.elements(vowel),
                "Thai contextual collation",
            )
            _splits(segmenter, vowel + letter, (0, 1, 2), (0, 1, 2))
        for low in "ฺุู":
            for tone in "่้๊๋":
                raw = letter + tone + low
                canon = letter + low + tone
                require(
                    all(
                        engine.normalize(f, raw, quick=q) == canon
                        for f in ("NFD", "NFC", "NFKD", "NFKC")
                        for q in (False, True)
                    )
                    and rp.nfc_lf(raw) == canon
                    and tuple(rp.raw_alignment(raw)) == (((0, 3),), ((6, 9),), ((3, 6),))
                    and collator.sort_key(raw) == collator.sort_key(canon),
                    "Thai mark order and exact origins",
                )
                _splits(segmenter, raw, (0, 3), (0, 3))
                _splits(segmenter, canon, (0, 3), (0, 3))
    for sample in ("ก่้", "ก้่", "กุู", "กูุ"):
        require(rp.nfc_lf(sample) == sample, "equal classes must retain order")
    for form in ("NFD", "NFC", "NFKD", "NFKC"):
        expected = "ก\u0e4dา" if "K" in form else "กำ"
        require(engine.normalize(form, "กำ") == expected, "SARA AM compatibility")
    require(
        rp.nfc_lf("กำ") != rp.nfc_lf("กํา")
        and tuple(rp.raw_alignment("กำ")) == (((0, 3),), ((3, 6),)),
        "SARA AM input",
    )
    _splits(segmenter, "น้ำ", (0, 3), (0, 2, 3))
    _splits(segmenter, "ไทย", (0, 1, 2, 3), (0, 1, 2, 3))
    _splits(segmenter, "๑๒๓", (0, 1, 2, 3), (0, 3))


def check(directory, differential, order):
    source, snap, rows, segmenter = check_uncased_catalog(
        directory,
        rp.THAI,
        (5888, 3102, 528, 4831, 16223, 152818, 828085),
        differential,
        order,
        ("ไทย", "เชียงใหม่", "กำ", "กํา", "น้ำ", "กลุ่ม", "กลุ่ม", "๐๑๒๓๔๕๖๗๘๙", "฿๑๒", "กรุงเทพ (BC17)"),
        (
            ("collate", "กุ่", "กุ", "กุ่"),
            ("security", "ไทย", "ไทย", "กรุงเทพ"),
            ("idna", "ไทย.example", "ก\u200dก.example", "xn--o3cw4h.example"),
        ),
    )
    thai = {cp: r for cp, r in rows.items() if r["block"] == "thai"}
    require(
        thai.keys() == set(range(0xE01, 0xE3B)) | set(range(0xE3F, 0xE5C))
        and thai[0xE3F]["script"] == "Zyyy"
        and Counter(r["general_category"] for r in thai.values())
        == dict(Lo=56, Mn=16, Nd=10, Po=3, Sc=1, Lm=1)
        and not repertoire_checks.outside(generation.records.THAI_BLOCKS, "Thai"),
        "Thai assigned characters and common currency",
    )
    for value in range(10):
        row = thai[0xE50 + value]
        require(
            (row["general_category"], row["numeric_num"], row["numeric_den"], row["age"])
            == ("Nd", value, 1, "1.1"),
            "Thai digits",
        )
    _marks(source.collator, segmenter, thai)
    require(
        source.security.confusable("๐", "o")
        and source.security.check_identifier("ไทย") == "Single Script",
        "Thai skeleton and identifier",
    )
    for bad in ("กa", "฿", "๑ก", "น้ำ", "ก\u200dก", "ก๑2"):
        refuse(source.security.check_identifier, bad)
    options = Options(
        use_std3_ascii_rules=True, check_hyphens=True, check_bidi=True, check_joiners=True
    )
    for text, ace in (
        ("ไทย", "xn--o3cw4h"),
        ("กุ่", "xn--12c4iyb"),
        ("กุ่", "xn--12c4iyb"),
        ("กำ", "xn--12c2h8c"),
        ("น้ำ", "xn--q3c4c8cq"),
        ("๑๒๓", "xn--c5ccd"),
    ):
        require(
            source.idna.to_ascii(text, options, verify_dns_length=True) == ace
            and source.idna.to_unicode(ace, options) == (rp.nfc_lf(text).replace("ำ", "ํา"), False),
            "Thai IDNA round trip",
        )
    for bad in ("่ก", "ก\u200dก", "ก\u200cก"):
        refuse(source.idna.to_ascii, bad, options, verify_dns_length=True)
    check_pages(directory, snap, 2278)
    repertoire_checks.reject_relabel(directory, snap, rp.SINHALA)

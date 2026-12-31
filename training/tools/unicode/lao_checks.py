"""UC-9 Lao. Keep source offsets, collation, compatibility and IDNA independent."""

from collections import Counter

from bcir.hosted.training.unicode_idna import Options
from slm import record_profile as rp
from unicode import generation, repertoire_checks
from unicode.hebrew_arabic_checks import check_pages, check_uncased_catalog
from unicode.lookup_checks import refuse, require
from unicode.vowel_checks import check_mark_orders, splits


def check(directory, differential, order):
    source, snap, rows, segmenter = check_uncased_catalog(
        directory,
        rp.LAO,
        (5894, 3166, 535, 4893, 16535, 154475, 837326),
        differential,
        order,
        (
            "ລາວ",
            "ກຳ",
            "ກໍາ",
            "ນ້ຳ",
            "ທຸ່ງໄຫຫີນ",
            "ທຸ່ງໄຫຫີນ",
            "໐໑໒໓໔໕໖໗໘໙",
            "ໜ",
            "ຫນ",
            "ໝ",
            "ກ຺ກ",
            "ວຽງຈັນ (BC17)",
        ),
        (
            ("collate", "ກຸ່", "ກຸ", "ກຸ່"),
            ("security", "ລາວ", "ລາວ", "ວຽງຈັນ"),
            ("idna", "ລາວ.example", "ກ\u200dກ.example", "xn--q7ce6a.example"),
        ),
    )
    lao = {cp: r for cp, r in rows.items() if r["block"] == "lao"}
    letters = set(range(0xE81, 0xEAF)) - {0xE83, 0xE85, 0xE8B, 0xEA4, 0xEA6}
    letters.update(range(0xEDC, 0xEE0))
    require(
        lao.keys()
        == letters
        | set(range(0xEAF, 0xEBE))
        | set(range(0xEC0, 0xEC5))
        | {0xEC6}
        | set(range(0xEC8, 0xECF))
        | set(range(0xED0, 0xEDA))
        and Counter(r["general_category"] for r in lao.values()) == dict(Lo=55, Mn=17, Nd=10, Lm=1)
        and Counter(r["bidi_class"] for r in lao.values()) == dict(L=66, NSM=17)
        and not repertoire_checks.outside(generation.records.LAO_BLOCKS, "Laoo"),
        "Lao assignment and script coverage",
    )
    for value in range(10):
        row = lao[0xED0 + value]
        require(
            (row["general_category"], row["numeric_num"], row["numeric_den"], row["age"])
            == ("Nd", value, 1, "1.1"),
            "Lao digit",
        )
    require(
        {cp: row["ccc"] for cp, row in lao.items() if row["ccc"]}
        == {0xEB8: 118, 0xEB9: 118, 0xEBA: 9, **dict.fromkeys(range(0xEC8, 0xECC), 122)},
        "Lao vowels, Pali virama and tones",
    )
    check_mark_orders(
        source.collator,
        segmenter,
        sorted(letters),
        "ເແໂໃໄ",
        "຺ຸູ",
        "່້໊໋",
        expansions={"ໜ": "ຫນ", "ໝ": "ຫມ"},
    )
    splits(segmenter, "ກ຺ກ", (0, 2, 3), (0, 2, 3))
    splits(segmenter, "ນ້ຳ", (0, 3), (0, 2, 3))
    splits(segmenter, "໑໒໓", (0, 1, 2, 3), (0, 3))
    for text in ("ກ່້", "ກ້່", "ກຸູ", "ກູຸ"):
        require(rp.nfc_lf(text) == text, "stable equal combining classes")
    for form in ("NFD", "NFC", "NFKD", "NFKC"):
        for raw, expansion in (("ກຳ", "ກໍາ"), ("ໜ", "ຫນ"), ("ໝ", "ຫມ")):
            normalized = source.collator.normalizer.normalize(form, raw)
            require(normalized == (expansion if "K" in form else raw), "Lao compatibility")
    require(
        source.security.confusable("໐", "o")
        and source.security.confusable("ໜ", "ຫນ")
        and source.security.check_identifier("ລາວ") == "Single Script",
        "Lao skeleton and identifier",
    )
    for bad in ("ກa", "໑ກ", "ນ້ຳ", "ໜ", "ກ\u200dກ", "ກ໑2"):
        refuse(source.security.check_identifier, bad)
    options = Options(
        use_std3_ascii_rules=True, check_hyphens=True, check_bidi=True, check_joiners=True
    )
    for text, ace, decoded in (
        ("ລາວ", "xn--q7ce6a", "ລາວ"),
        ("ກຸ່", "xn--p6c4iyb", "ກຸ່"),
        ("ກຸ່", "xn--p6c4iyb", "ກຸ່"),
        ("ກຳ", "xn--p6c2h8c", "ກໍາ"),
        ("ນ້ຳ", "xn--e7c4c8cq", "ນ້ໍາ"),
        ("ໜ", "xn--e7c9a", "ຫນ"),
        ("ໝ", "xn--m7ct", "ຫມ"),
        ("໑໒໓", "xn--z8ccd", "໑໒໓"),
    ):
        require(
            source.idna.to_ascii(text, options, verify_dns_length=True) == ace
            and source.idna.to_unicode(ace, options) == (decoded, False),
            "Lao IDNA mapping",
        )
    for bad in ("່ກ", "ກ\u200dກ", "ກ\u200cກ"):
        refuse(source.idna.to_ascii, bad, options, verify_dns_length=True)
    check_pages(directory, snap, 2361)
    repertoire_checks.reject_relabel(directory, snap, rp.THAI)

"""UC-9 Tibetan. Canonical exclusions, stacked letters and signed half digits."""

from bcir.hosted.training.unicode_idna import Options
from slm import record_profile as rp
from unicode import generation, repertoire_checks
from unicode.hebrew_arabic_checks import check_pages, check_uncased_catalog
from unicode.lookup_checks import refuse, require
from unicode.vowel_checks import splits


def check(directory, *, differential, order):
    source, snap, rows, segmenter = check_uncased_catalog(
        directory,
        rp.TIBETAN,
        (5968, 3325, 549, 4996, 16849, 157423, 863055),
        differential,
        order,
        ("བོད", "ལྷ་ས།", "དྷ", "དྷ", "ཀཱི", "ཀཱི", "ཀཷ", "༠༡༢༣༤༥༦༧༨༩", "ལྷ་ས (BC17)"),
        (
            ("collate", "དྷ", "ད", "དྷ"),
            ("security", "བོད", "བོད", "ལྷ"),
            ("idna", "བོད.example", "ཀ\u200dཀ.example", "xn--nddj8i.example"),
        ),
    )
    added = {cp: r for cp, r in rows.items() if r["block"] == "tibetan"}
    holes = {0xF48, 0xF6D, 0xF6E, 0xF6F, 0xF70, 0xF98, 0xFBD, 0xFCD}
    require(
        added.keys() == set(range(0xF00, 0xFDB)) - holes
        and {cp for cp, r in added.items() if r["script"] == "Zyyy"} == set(range(0xFD5, 0xFD9))
        and not repertoire_checks.outside(generation.records.TIBETAN_BLOCKS, "Tibt"),
        "Tibetan block and script coverage",
    )
    for i in range(10):
        digit, half = added[0xF20 + i], added[0xF2A + i]
        require(
            (digit["general_category"], digit["numeric_num"], digit["numeric_den"]) == ("Nd", i, 1)
            and (half["general_category"], half["numeric_num"], half["numeric_den"])
            == ("No", (2 * i + 1 if i < 9 else -1), 2),
            "Tibetan half digit",
        )
    norm = source.collator.normalizer
    exclusions = {
        0xF43: (0xF42, 0xFB7),
        0xF4D: (0xF4C, 0xFB7),
        0xF52: (0xF51, 0xFB7),
        0xF57: (0xF56, 0xFB7),
        0xF5C: (0xF5B, 0xFB7),
        0xF69: (0xF40, 0xFB5),
        0xF73: (0xF71, 0xF72),
        0xF75: (0xF71, 0xF74),
        0xF76: (0xFB2, 0xF80),
        0xF78: (0xFB3, 0xF80),
        0xF81: (0xF71, 0xF80),
        0xF93: (0xF92, 0xFB7),
        0xF9D: (0xF9C, 0xFB7),
        0xFA2: (0xFA1, 0xFB7),
        0xFA7: (0xFA6, 0xFB7),
        0xFAC: (0xFAB, 0xFB7),
        0xFB9: (0xF90, 0xFB5),
    }
    for cp, pair in exclusions.items():
        raw, expanded = chr(cp), "".join(map(chr, pair))
        require(
            all(
                norm.normalize(form, raw, quick=q) == expanded
                for form in ("NFD", "NFC")
                for q in (True, False)
            )
            and norm.normalize("NFC", expanded) == expanded
            and tuple(rp.raw_alignment(raw)) == (((0, 3),), ((0, 3),))
            and source.collator.sort_key(raw) == source.collator.sort_key(expanded),
            "Tibetan canonical exclusion or origin",
        )
    for raw, expansion in (("༌", "་"), ("ཷ", "\u0fb2\u0f71\u0f80"), ("ཹ", "\u0fb3\u0f71\u0f80")):
        for form in ("NFC", "NFD", "NFKC", "NFKD"):
            require(
                norm.normalize(form, raw) == (expansion if "K" in form else raw),
                "Tibetan compatibility",
            )
    for cp, r in added.items():
        if r["general_category"] == "Lo":
            raw = chr(cp) + "\u0f72\u0f71"
            require(
                rp.nfc_lf(raw) == rp.nfc_lf(chr(cp)) + "\u0f71\u0f72"
                and tuple(rp.raw_alignment(raw))[-2:] == (((6, 9),), ((3, 6),)),
                "Tibetan vowel order",
            )
    splits(segmenter, "ལྷ་ས", (0, 2, 3, 4), (0, 2, 3, 4))
    splits(segmenter, "བོད", (0, 2, 3), (0, 3))
    splits(segmenter, "༡༢༣", (0, 1, 2, 3), (0, 3))
    require(source.security.check_identifier("བོད") == "Single Script", "Tibetan identifier")
    options = Options(
        use_std3_ascii_rules=True, check_hyphens=True, check_bidi=True, check_joiners=True
    )
    require(
        source.idna.to_ascii("བོད", options, verify_dns_length=True) == "xn--nddj8i"
        and source.idna.to_unicode("xn--nddj8i", options) == ("བོད", False),
        "Tibetan IDNA",
    )
    for bad in ("ིཀ", "ཀ\u200dཀ", "ཀ\u200cཀ"):
        refuse(source.idna.to_ascii, bad, options, verify_dns_length=True)
    check_pages(directory, snap, 2572)
    repertoire_checks.reject_relabel(directory, snap, rp.LAO)
    print("Tibetan: 211 assigned, 207 Tibt, 17 canonical exclusions, 10 half digits")

"""UC-9 Hangul. Exercise the algorithmic syllable range against independent Unicode constants."""

from itertools import product

from bcir.hosted.training.unicode_idna import Options
from bcir.hosted.training.unicode_normalize import hangul_syllable_name
from slm import record_profile as rp
from unicode import repertoire_checks
from unicode.hebrew_arabic_checks import check_uncased_catalog
from unicode.lookup_checks import refuse, require


def syllables():
    """Enumerate the modern Jamo product independently of the normalizer's index math."""
    leads = map(chr, range(0x1100, 0x1113))
    vowels = map(chr, range(0x1161, 0x1176))
    tails = ("", *map(chr, range(0x11A8, 0x11C3)))
    for cp, (lead, vowel, tail) in zip(
        range(0xAC00, 0xD7A4), product(leads, vowels, tails), strict=True
    ):
        yield chr(cp), lead + vowel, tail


def _modern(source, rows, segmenter):
    norm = source.collator.normalizer
    for syllable, lv, tail in syllables():
        spelling = lv + tail
        row = rows[ord(syllable)]
        require(
            row["name"] is None
            and not row["decomposition"]
            and row["general_category"] == "Lo"
            and row["block"] == "hangul-syllables",
            "unexpected stored syllable fields",
        )
        for quick in (False, True):
            for form in ("NFD", "NFKD"):
                require(
                    norm.normalize(form, syllable, quick=quick) == spelling, "Hangul decomposition"
                )
            for form in ("NFC", "NFKC"):
                require(
                    norm.normalize(form, spelling, quick=quick) == syllable, "Hangul composition"
                )
        if tail:
            require(norm.normalize("NFC", norm.normalize("NFC", lv) + tail) == syllable, "LV + T")
        require(
            source.collator.sort_key(syllable) == source.collator.sort_key(spelling),
            "Hangul full collation key",
        )
        spans = tuple((i, i + 3) for i in range(0, len(spelling) * 3, 3))
        require(tuple(rp.raw_alignment(spelling)) == (spans,), "lost Jamo byte contributors")
        for kind in ("grapheme", "word"):
            require(
                list(segmenter.boundaries(spelling, kind=kind))
                == [(0, 0), (len(spelling), len(spelling) * 3)],
                "Hangul boundary inside syllable",
            )

    require(
        hangul_syllable_name(0xAC00) == "HANGUL SYLLABLE GA"
        and hangul_syllable_name(0xC544) == "HANGUL SYLLABLE A"
        and hangul_syllable_name(0xD7A3) == "HANGUL SYLLABLE HIH"
        and all(hangul_syllable_name(i) is None for i in (0xABFF, 0xD7A4)),
        "algorithmic syllable names",
    )
    for text in (
        "가\u11a7",
        "가\u11c3",
        "각\u11a8",
        "\u1100\u0301\u1161",
        "\ua960\u1161",
        "\u1100\ud7b0",
        "ㄱㅏ",
    ):
        require(norm.normalize("NFC", text) == text, "invalid modern composition")
    require(
        list(segmenter.boundaries(["한", "글"], kind="grapheme")) == [(0, 0), (1, 3), (2, 6)]
        and list(segmenter.boundaries(["한", "글"], kind="word")) == [(0, 0), (2, 6)],
        "Hangul word versus syllable boundaries",
    )


def _jamo(source, rows):
    norm = source.collator.normalizer
    compatibility = [r for r in rows.values() if r["block"] == "hangul-compatibility-jamo"]
    require(len(compatibility) == 94, "compatibility Jamo extent")
    for row in compatibility:
        raw = chr(row["code_point"])
        mapped = chr(int(row["decomposition"], 16))
        require(
            row["decomposition_type"] == "Com"
            and norm.normalize("NFC", raw) == raw
            and norm.normalize("NFD", raw) == raw
            and norm.normalize("NFKC", raw) == mapped
            and norm.normalize("NFKD", raw) == mapped,
            "Jamo compatibility mapping",
        )
    require(
        norm.normalize("NFKC", "ㄱㅏ") == "가"
        and norm.normalize("NFKC", "ㄱㅏㄱ") == "가\u1100"
        and norm.normalize("NFKC", "\u3164") == "\u1160",
        "compatibility consonants do not infer a final position",
    )
    for cp in (0xA960, 0xA97C, 0xD7B0, 0xD7C6, 0xD7CB, 0xD7FB):
        require(
            rows[cp]["script"] == "Hang" and norm.normalize("NFC", chr(cp)) == chr(cp), "old Jamo"
        )
    require(
        all(i not in rows for i in (0x3130, 0x318F, 0xA97D, 0xD7A4, 0xD7C7, 0xD7FC, 0xFFA1)),
        "outside inventory",
    )


def check(directory, *, differential, order):
    decomposed = "\u1112\u1161\u11ab\u1100\u1173\u11af"
    source, snap, rows, segmenter = check_uncased_catalog(
        directory,
        rp.HANGUL,
        (6156 + 4 * 11172, 3682, 549, 5122, 17733, 236444, 1991206),
        differential,
        order,
        (
            "가",
            "힣",
            "가\u11a8",
            decomposed,
            "한글 (BC17)",
            "ㄱㅏ",
            "\ua960\ud7b0\ud7cb",
            "서울 부산",
        ),
        (
            ("collate", "한글", "한굴", decomposed),
            ("security", "한글", "한글", "서울"),
            ("idna", "한글.example", "한\u200d글.example", "xn--bj0bj06e.example"),
        ),
    )
    # A line break is a segmentation case. The bidi API admits just one paragraph.
    paragraphs = "서울\r\n부산"
    repertoire_checks.boundaries((paragraphs,))
    refuse(source.security.display.line, paragraphs, None)
    _modern(source, rows, segmenter)
    _jamo(source, rows)
    require(source.security.check_identifier("한글") == "Single Script", "Hangul identifier")
    options = Options(
        use_std3_ascii_rules=True, check_hyphens=True, check_bidi=True, check_joiners=True
    )
    for label, ace, decoded in (
        ("가", "xn--o39a", "가"),
        ("각", "xn--p39a", "각"),
        (decomposed, "xn--bj0bj06e", "한글"),
        ("힣", "xn--u78b", "힣"),
    ):
        require(
            source.idna.to_ascii(label, options, verify_dns_length=True) == ace
            and source.idna.to_unicode(ace, options) == (decoded, False),
            "Hangul domain",
        )
    for label in ("한\u200d글", "한\u200c글", "-한글", "한글-"):
        refuse(source.idna.to_ascii, label, options, verify_dns_length=True)
    repertoire_checks.reject_relabel(directory, snap, rp.TIBETAN)
    print("Hangul: 11172 modern syllables, 451 Jamo, 94 compatibility mappings")

"""UC-9 cumulative catalogs for uncased scripts. Keep scalar identity, source bytes and display order separate."""

from collections import Counter

from bcir.hosted.training.reasoning import SearchBudget
from bcir.hosted.training.unicode_idna import Options
from db import relational
from slm import prealign_data, record_profile as rp
from unicode import generation as g, repertoire_checks as checks, verified_search
from unicode.lookup_checks import refuse, require


def check_uncased_catalog(directory, spec, metrics, differential, order, samples, policies):
    controls = rp.REPERTOIRES[: rp.REPERTOIRES.index(spec)]
    source, snap, by_cp, prior, stats = checks.catalog(directory, spec, controls)
    norm, primary, zero, cells, product, manifest, size = metrics
    differential(
        source.characters,
        count=spec.count,
        decompositions=norm,
        cyrillic=True,
        arabic=rp.ARABIC in (*controls, spec),
        devanagari=rp.DEVANAGARI in (*controls, spec),
        telugu=rp.TELUGU in (*controls, spec),
        kannada=rp.KANNADA in (*controls, spec),
        lao=rp.LAO in (*controls, spec),
    )
    order(snap.catalog, list(by_cp.values()), source.collator, primaries=primary, ignorables=zero)
    require(
        (stats["joint_tables"], stats["joint_cells"], stats["joint_cross_product"])
        == (171, cells, product)
        and stats["manifest_bytes"] == manifest
        and stats["der_bytes"] == size <= g._record_limit(spec.profile),
        "catalog extent drift",
    )
    added = by_cp.keys() - prior[controls[-1]].keys()
    script, expected = {
        rp.HEBREW: ("Hebr", {"Hebr": 88}),
        rp.ARABIC: ("Arab", {"Arab": 1382, "Zyyy": 10, "Zinh": 12}),
        rp.SYRIAC: ("Syrc", {"Syrc": 88}),
        rp.THAANA: ("Thaa", {"Thaa": 50}),
        rp.NKO: ("Nkoo", {"Nkoo": 62}),
        rp.DEVANAGARI: ("Deva", {"Deva": 164, "Zyyy": 2, "Zinh": 4}),
        rp.BENGALI: ("Beng", {"Beng": 96}),
        rp.GURMUKHI: ("Guru", {"Guru": 80}),
        rp.GUJARATI: ("Gujr", {"Gujr": 91}),
        rp.ODIA: ("Orya", {"Orya": 91}),
        rp.TAMIL: ("Taml", {"Taml": 72}),
        rp.TELUGU: ("Telu", {"Telu": 101}),
        rp.KANNADA: ("Knda", {"Knda": 92}),
        rp.MALAYALAM: ("Mlym", {"Mlym": 118}),
        rp.SINHALA: ("Sinh", {"Sinh": 111}),
        rp.THAI: ("Thai", {"Thai": 86, "Zyyy": 1}),
        rp.LAO: ("Laoo", {"Laoo": 83}),
        rp.TIBETAN: ("Tibt", {"Tibt": 207, "Zyyy": 4}),
        rp.HANGUL: ("Hang", {"Hang": 11623}),
    }[spec]
    require(Counter(by_cp[cp]["script"] for cp in added) == expected, "block and script coverage")
    selected = relational.resolve_selection(snap.catalog, ["script=" + script])
    points = list(by_cp)
    require(
        {points[i] for i in selected.rows} == {cp for cp in added if by_cp[cp]["script"] == script},
        "script filter",
    )
    for cp in added:
        r = by_cp[cp]
        require(
            all(int(r[key], 16) == cp for key in ("case_lower", "case_title", "case_upper")),
            "uncased letter",
        )
    profile = checks.tokenizer(by_cp, prior)
    prealign_data.rtl_inputs(by_cp, source, script, profile)
    segmenter = checks.boundaries(samples)
    display = source.security.display
    for text in samples:
        raw = text.encode()
        spans = {s for _, _, origins, _ in profile.aligned(raw) for s in origins}
        require(b"".join(raw[a:b] for a, b in sorted(spans)) == raw, "lost normalization inputs")
        for base in (0, 1, None):
            line = display.line(text, base)
            require(sorted(line.logical) == list(range(len(text))), "incomplete permutation")
            for i, (start, end) in zip(line.logical, line.spans, strict=True):
                require(
                    raw[start:end] == text[i].encode() and start == len(text[:i].encode()),
                    "visual origin",
                )
    service = verified_search.VerifiedSearch(directory, snap.digest)
    for policy, reference, bad, good in policies:
        for score in (0.99, 0.01):
            result = service.search(
                policy,
                reference,
                [(bad.encode(), score), (good.encode(), 1 - score)],
                SearchBudget(1, 2, 64, 128),
            )
            require(result.answer == good and result.generation == snap.digest, policy)
    return source, snap, by_cp, segmenter


def hebrew(directory, differential, order):
    source, snap, rows, _ = check_uncased_catalog(
        directory,
        rp.HEBREW,
        (3926, 1765, 251, 3220, 9225, 96638, 470277),
        differential,
        order,
        ("ש\u05c1\u05b8לוֹם", "BC17 (אב) 42", "א\u05b7ב", "א־ב", "ת״א", "אב׃"),
        (
            ("security", "שלום", "שלום", "עיר"),
            ("collate", "ש\u05b8\u05c1", "ש", "ש\u05c1\u05b8"),
            ("idna", "שלום.il", "אa.il", "שלום.il"),
        ),
    )
    engine = source.security
    require(
        checks.outside(g.records.HEBREW_BLOCKS, "Hebr") == {"Alphabetic Presentation Forms": 46},
        "outside Hebrew block",
    )
    require(
        rows[0x5B0]["bidi_class"] == "NSM" and rows[0x5D0]["bidi_class"] == "R", "Hebrew classes"
    )
    # UTS #39 section 4. Both L3 and L4 matter before prototype substitution.
    a, b = "A1<ש\u05c2", "Αש\u05ba>1"
    require(
        engine.confusable(a, b) and engine.internal_skeleton(a) != engine.internal_skeleton(b),
        "display comparison",
    )
    require(engine.display.line(b, 0).visual == "Α1<ש\u05ba", "mirroring before skeleton")
    require(engine.display.line("(אב)").visual == "(בא)", "first-strong RTL")
    require(engine.bidi_skeleton("אב", 1) == engine.internal_skeleton("בא"), "RTL paragraph")
    refuse(engine.check_identifier, "אa")
    checks.reject_relabel(directory, snap, rp.GEORGIAN)


def check_pages(directory, snap, tail):
    der = g.wire.der
    raw = (directory / snap.generation_id / "data" / g.wire.FILE).read_bytes()
    pages = der.MODULE.decode(der.PAGES, raw)
    a, b = pages
    require((len(a), len(b)) == (4096, tail), "DER partition")
    refuse(der.decode_records, raw)
    refuse(der.decode_catalog, der.encode_records(b), paged=True)
    refuse(der.decode_catalog, raw + b"\0", paged=True)
    refuse(der.decode_catalog, raw[:-1], paged=True)
    refuse(der.decode_catalog, b"\0" * (der.MAX_BYTES + 1), paged=True)
    refuse(der.encode_records, a + b[:1])
    refuse(der.encode_catalog, a + [a[-1]])
    for invalid in ([a, [a[-1]]], [a[:-1], [a[-1]] + b], [a, []], [a], [a, b, b]):
        refuse(der.decode_catalog, der.MODULE.encode(der.PAGES, invalid), paged=True)


def arabic(directory, differential, order):
    source, snap, rows, _ = check_uncased_catalog(
        directory,
        rp.ARABIC,
        (5710, 2103, 408, 3772, 11291, 120892, 676448),
        differential,
        order,
        ("دِمَشْق", "ا\u0654ريحا ١٢", "عربي (BC17) עברית", "١٢٣٫٤٥", "\ufdfa", "\U0001ee00"),
        (
            ("security", "علم", "علم", "نور"),
            ("collate", "أ", "ب", "ا\u0654"),
            ("idna", "مثال.com", "ب1١.com", "مثال.com"),
        ),
    )
    require(
        checks.outside(g.records.ARABIC_BLOCKS, "Arab") == {"Rumi Numeral Symbols": 31},
        "outside Arabic blocks",
    )
    display = source.security.display
    require(
        display.forms("بَبت") == ("initial", None, "medial", "final")
        and display.forms("باب") == ("initial", "final", "isolated")
        and display.forms("ب\u200cت") == ("isolated", None, "isolated")
        and display.forms("ب\u200dت") == ("initial", None, "final")
        and display.groups[0x628] == "BEH",
        "Arabic contextual forms",
    )
    require(display.line("ا (١٢)").visual == "(١٢) ا", "mirrored Arabic number")
    norm = source.collator.normalizer
    require(
        len(rows[0xFDFA]["decomposition"].split()) == 18
        and norm.normalize("NFKC", "\ufefb") == "لا"
        and norm.normalize("NFC", "\ufefb") == "\ufefb"
        and rows[0x1EE00]["decomposition_type"] == "Font",
        "Arabic compatibility mappings",
    )
    refuse(source.security.check_identifier, "ب1١")
    check_pages(directory, snap, 969)
    checks.reject_relabel(directory, snap, rp.HEBREW)


def syriac(directory, differential, order):
    source, snap, rows, _ = check_uncased_catalog(
        directory,
        rp.SYRIAC,
        (5710, 2155, 437, 3849, 11691, 124100, 686662),
        differential,
        order,
        ("ܒ\u0730\u0731ܐ (BC17)", "\u070fܒܐ", "ܕܐ", "ܪܐ", "ܒࡨܐ", "ܫܠܡܐ ١٢", "ܐ (אב) 12"),
        (
            ("collate", "ܒ\u0730\u0731", "ܒ", "ܒ\u0731\u0730"),
            ("idna", "ܫܠܡܐ.example", "ܫa.example", "ܫܠܡܐ.example"),
            ("security", "ܒ݁", "ܒ݀", "clear"),
        ),
    )
    require(not checks.outside(g.records.SYRIAC_BLOCKS, "Syrc"), "uncovered Syriac script")
    added = [r for r in rows.values() if r["script"] == "Syrc"]
    require(Counter(r["bidi_class"] for r in added) == {"AL": 60, "NSM": 28}, "Syriac classes")
    engine = source.security
    # The identifier policy is unchanged even where confusable marks collapse.
    require(engine.confusable("ܒ݁", "ܒ݀") and not engine.confusable("ܒ݁", "ܒ"), "Syriac dots")
    refuse(engine.check_identifier, "ܫܠܡܐ")
    display = engine.display
    require(
        {cp for cp, group in display.groups.items() if group == "DALATH RISH"}
        == {0x715, 0x716, 0x72A, 0x72F},
        "Dalath Rish group",
    )
    # S1, S2 and S3 at both end of text and an explicit boundary, with
    # intervening transparent marks, and their non-final controls.
    for left, form in (
        ("ܒ", "final-joining"),
        ("ࡨ", "final-joining"),
        ("ܘ", "final-nonjoining"),
        ("ܕ", "final-dalath-rish"),
        ("ܖ", "final-dalath-rish"),
        ("ܪ", "final-dalath-rish"),
        ("ܯ", "final-dalath-rish"),
    ):
        for mark in ("", "\u070f", "\u0711", "\u0730\u0731"):
            prefix = left + mark
            word = prefix + "ܐ" + mark
            for boundary in ("", " ", "܁", "\u200c"):
                require(display.forms(word + boundary)[len(prefix)] == form, "final Alaph")
            expected = "final" if form == "final-joining" else "isolated"
            require(display.forms(word + "ܒ")[len(prefix)] == expected, "nonfinal Alaph")
    require(
        display.forms("ܐ") == ("isolated",)
        and display.forms("ܒ\u200cܐ") == ("isolated", None, "isolated")
        and display.forms("ܒ\u200dܐ") == ("initial", None, "final-joining")
        and display.forms("ܒࡨܐ") == ("initial", "medial", "final-joining")
        and display.forms("ܒࡨ\u200cܐ") == ("initial", "final", None, "isolated")
        and display.forms("ܒࡡܒ") == ("isolated", None, "isolated"),
        "Syriac Supplement and joining controls",
    )
    marked = "ܒ\u0730\u0731ܐ"
    require(
        display.line(marked + " (BC17)").visual == "(BC17) ܐܒ\u0730\u0731"
        and display.line(marked).spans == ((6, 8), (0, 2), (2, 4), (4, 6))
        and tuple(rp.raw_alignment(marked)) == (((0, 2),), ((4, 6),), ((2, 4),), ((6, 8),)),
        "visual and NFC origins",
    )
    check_pages(directory, snap, 1057)
    checks.reject_relabel(directory, snap, rp.ARABIC)


def thaana(directory, differential, order):
    source, snap, rows, segmenter = check_uncased_catalog(
        directory,
        rp.THAANA,
        (5710, 2205, 437, 3891, 11970, 125635, 692229),
        differential,
        order,
        ("ދިވެހި", "ހައް (BC17)", "ރާއްޖެ 12", "ޱި", "ހަާއް", "\u07a6ހ", "ހް (אב) ١٢"),
        (
            ("collate", "ހާ", "ހަ", "ހާ"),
            ("security", "އް", "އް", "އަ"),
            ("idna", "ދިވެހި.mv", "ދa.mv", "ދިވެހި.mv"),
        ),
    )
    letters = (*range(0x780, 0x7A6), 0x7B1)
    signs = range(0x7A6, 0x7B1)
    require(
        not checks.outside(g.records.THAANA_BLOCKS, "Thaa")
        and {cp for cp, r in rows.items() if r["script"] == "Thaa"} == {*letters, *signs}
        and not rows.keys() & set(range(0x7B2, 0x7C0)),
        "Thaana assignment",
    )
    for group, category, bidi in ((letters, "Lo", "AL"), (signs, "Mn", "NSM")):
        require(
            all(
                (rows[cp]["general_category"], rows[cp]["bidi_class"], rows[cp]["ccc"])
                == (category, bidi, 0)
                for cp in group
            ),
            "Thaana properties",
        )

    engine = source.security
    display = engine.display
    # All ten dependent vowels and sukun have CCC zero. GB9 keeps each with
    # its base even when a chunk ends midway through a UTF-8 scalar.
    for mark in signs:
        refuse(engine.check_identifier, chr(mark) + "ހ")
        for cp in letters:
            syllable = chr(cp) + chr(mark)
            text = syllable + "އް"
            raw = text.encode()
            for split in range(len(raw) + 1):
                chunks = (raw[:split], raw[split:])
                require(
                    list(segmenter.utf8_boundaries(chunks, kind="grapheme"))
                    == [(0, 0), (2, 4), (4, 8)]
                    and list(segmenter.utf8_boundaries(chunks, kind="word")) == [(0, 0), (4, 8)],
                    "Thaana grapheme or word split",
                )
            line = display.line(text)
            require(
                line.visual == "އް" + syllable
                and line.spans == ((4, 6), (6, 8), (0, 2), (2, 4))
                and display.forms(text) == (None,) * 4,
                "Thaana mark detached in display",
            )

    require(
        list(segmenter.boundaries(["\u07a6ހ"], kind="grapheme")) == [(0, 0), (1, 2), (2, 4)]
        and list(segmenter.boundaries(["ހަާއް"], kind="grapheme")) == [(0, 0), (3, 6), (5, 10)]
        and display.line("ހައް (BC17)").visual == "(BC17) އްހަ"
        and tuple(rp.raw_alignment("ހައް")) == (((0, 2),), ((2, 4),), ((4, 6),), ((6, 8),)),
        "Thaana logical origins",
    )
    require(
        engine.check_identifier("ދިވެހި") == "Single Script"
        and not engine.confusable("ހަ", "ހާ")
        and not engine.confusable("އް", "އ")
        and rp.nfc_lf("ހަާ") != rp.nfc_lf("ހާަ"),
        "Thaana spelling distinction",
    )
    refuse(engine.check_identifier, "ހa")
    # Check RFC 5893 on the decoded label too. A final NSM inherits the
    # preceding letter, whereas an initial mark cannot start a label.
    options = Options(
        use_std3_ascii_rules=True, check_hyphens=True, check_bidi=True, check_joiners=True
    )
    domain = "ދިވެހި.mv"
    ace = "xn--hqbpi0jcw.mv"
    require(
        source.idna.to_ascii(domain, options, verify_dns_length=True) == ace
        and source.idna.to_unicode(ace, options) == (domain, False),
        "Thaana IDNA round trip",
    )
    for bad in ("\u07a6ހ", "ހa", "ހ1١", "ހ\u200dހ"):
        refuse(source.idna.to_ascii, bad + ".mv", options, verify_dns_length=True)
    check_pages(directory, snap, 1107)
    checks.reject_relabel(directory, snap, rp.SYRIAC)


def nko(directory, differential, order):
    marked = "ߞ\u07eb\u07f2ߏ"
    canonical = "ߞ\u07f2\u07ebߏ"
    source, snap, rows, segmenter = check_uncased_catalog(
        directory,
        rp.NKO,
        (5710, 2243, 448, 3961, 12251, 127327, 699064),
        differential,
        order,
        (marked, canonical, "ߒߞߏ (BC17) ߁߂", "ߞ߽ߊ", "ߞߺߊ", "߀߁߂߃߄߅߆߇߈߉", "߁߂߃.߄", "ߊߴߊߵ"),
        (
            ("collate", marked, "ߞߏ", canonical),
            ("security", "߀", "O", "clear"),
            ("idna", "ߒߞߏ.example", "ߒa.example", "xn--qsbf0b.example"),
        ),
    )
    letters = range(0x7CA, 0x7EB)
    signs = (*range(0x7EB, 0x7F4), 0x7FD)
    assigned = {cp for cp, row in rows.items() if row["script"] == "Nkoo"}
    require(
        assigned == set(range(0x7C0, 0x800)) - {0x7FB, 0x7FC}
        and not checks.outside(g.records.NKO_BLOCKS, "Nkoo")
        and Counter(rows[cp]["bidi_class"] for cp in assigned) == {"R": 48, "NSM": 10, "ON": 4},
        "NKo assignment and bidi classes",
    )
    engine = source.security
    display = engine.display
    # NKo decimal digits are strong R. Source order and numeric value
    # survive the visual permutation. The word is a single numeric run.
    digits = "߀߁߂߃߄߅߆߇߈߉"
    for value, char in enumerate(digits):
        r = rows[ord(char)]
        require(
            (r["general_category"], r["bidi_class"], r["numeric_num"], r["numeric_den"])
            == ("Nd", "R", value, 1),
            "NKo digit value",
        )
    line = display.line(digits)
    require(
        line.visual == digits[::-1]
        and line.spans == tuple((i, i + 2) for i in range(18, -1, -2))
        and display.line("ߒߞߏ (BC17) ߁߂").visual == "߂߁ (BC17) ߏߞߒ"
        and list(segmenter.boundaries([digits], kind="word")) == [(0, 0), (10, 20)]
        and list(segmenter.boundaries([digits], kind="grapheme"))
        == [(i, 2 * i) for i in range(11)],
        "NKo digit order",
    )
    # Every base is dual joining. Tone marks, dots and dantayalan are
    # transparent to joining and attach to the preceding letter under GB9.
    for sign in signs:
        r = rows[sign]
        require(
            (r["general_category"], r["bidi_class"], r["ccc"])
            == ("Mn", "NSM", 220 if sign in (0x7F2, 0x7FD) else 230),
            "NKo nonspacing sign",
        )
        for cp in letters:
            pair = chr(cp) + chr(sign)
            text = pair + "ߊ"
            require(
                display.forms(text) == ("initial", None, "final")
                and display.line(text).visual == "ߊ" + pair,
                "NKo transparent joining",
            )
            raw = text.encode()
            for split in range(len(raw) + 1):
                chunks = (raw[:split], raw[split:])
                require(
                    list(segmenter.utf8_boundaries(chunks, kind="grapheme"))
                    == [(0, 0), (2, 4), (3, 6)]
                    and list(segmenter.utf8_boundaries(chunks, kind="word")) == [(0, 0), (3, 6)],
                    "NKo mark split",
                )
    require(
        display.forms("ߒߞߏ") == ("initial", "medial", "final")
        and display.forms("ߞߺߊ") == display.forms("ߞ\u200dߊ") == ("initial", None, "final")
        and display.forms("ߞ߁ߊ") == display.forms("ߞ\u200cߊ") == ("isolated", None, "isolated"),
        "NKo lajanyalan and joining controls",
    )
    require(
        rp.nfc_lf(marked) == canonical
        and display.line(marked).spans == ((6, 8), (0, 2), (2, 4), (4, 6))
        and tuple(rp.raw_alignment(marked)) == (((0, 2),), ((4, 6),), ((2, 4),), ((6, 8),)),
        "NKo logical, visual and NFC origins",
    )
    require(
        engine.confusable("߀", "O")
        and engine.confusable("ߴ", "ߵ")
        and not engine.confusable("ߞ߫", "ߞ߬"),
        "NKo confusables",
    )
    refuse(engine.check_identifier, "ߒߞߏ")
    options = Options(
        use_std3_ascii_rules=True, check_hyphens=True, check_bidi=True, check_joiners=True
    )
    for label, ace in (
        ("ߒߞߏ", "xn--qsbf0b"),
        ("߁߂߃", "xn--csbcd"),
        (marked, "xn--qsb3a1b1a"),
        ("ߞ\u200cߊ", "xn--lsb3b405j"),
    ):
        require(
            source.idna.to_ascii(label, options, verify_dns_length=True) == ace
            and source.idna.to_unicode(ace, options) == (rp.nfc_lf(label), False),
            "NKo IDNA round trip",
        )
    for bad in ("\u07ebߞ", "ߞa", "ߞ1١", "ߞ\u200dߊ", "߁\u200cߊ"):
        refuse(source.idna.to_ascii, bad, options, verify_dns_length=True)
    check_pages(directory, snap, 1169)
    checks.reject_relabel(directory, snap, rp.THAANA)

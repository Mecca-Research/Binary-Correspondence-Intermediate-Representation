"""UC-9 cumulative RTL catalogs. Keep scalar identity, source bytes and display order separate."""

from collections import Counter

from bcir.hosted.training.reasoning import SearchBudget
from db import relational
from slm import record_profile as rp
from unicode import generation as g, repertoire_checks as checks, verified_search
from unicode.lookup_checks import refuse, require


def _stage(directory, spec, metrics, differential, order, samples, policies):
    controls = rp.REPERTOIRES[: rp.REPERTOIRES.index(spec)]
    source, snap, by_cp, prior, stats = checks.catalog(directory, spec, controls)
    norm, primary, zero, cells, product, manifest, size = metrics
    differential(
        source.characters,
        count=spec.count,
        decompositions=norm,
        cyrillic=True,
        arabic=spec == rp.ARABIC,
    )
    order(snap.catalog, list(by_cp.values()), source.collator, primaries=primary, ignorables=zero)
    require(
        (stats["joint_tables"], stats["joint_cells"], stats["joint_cross_product"])
        == (171, cells, product)
        and stats["manifest_bytes"] == manifest
        and stats["der_bytes"] == size < g.wire.der.MAX_BYTES,
        "catalog extent drift",
    )
    added = by_cp.keys() - prior[controls[-1]].keys()
    script = "Hebr" if spec == rp.HEBREW else "Arab"
    expected = {"Hebr": 88} if script == "Hebr" else {"Arab": 1382, "Zyyy": 10, "Zinh": 12}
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
    checks.boundaries(samples)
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
    return source, snap, by_cp


def hebrew(directory, differential, order):
    source, snap, rows = _stage(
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


def _pages(directory, snap):
    der = g.wire.der
    raw = (directory / snap.generation_id / "data" / g.wire.FILE).read_bytes()
    pages = der.MODULE.decode(der.PAGES, raw)
    a, b = pages
    require((len(a), len(b)) == (4096, 969), "DER partition")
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
    source, snap, rows = _stage(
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
    _pages(directory, snap)
    checks.reject_relabel(directory, snap, rp.HEBREW)

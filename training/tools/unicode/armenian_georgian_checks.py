"""UC-9 Armenian and Georgian. Preserve earlier scalar identities across both stages."""

from bcir.hosted.training.reasoning import SearchBudget
from db import relational
from slm import record_profile as rp
from unicode import generation as g, repertoire_checks as checks, verified_search
from unicode.lookup_checks import refuse, require


def _stage(directory, spec, controls, script, metrics, differential, order):
    source, snap, by_cp, prior, stats = checks.catalog(directory, spec, controls)
    raw = {r.code_point: r for r in source.characters}
    count, decompositions, primaries, cells, possible, manifest, der = metrics
    differential(source.characters, count=count, decompositions=decompositions, cyrillic=True)
    rows = list(by_cp.values())
    order(snap.catalog, rows, source.collator, primaries=primaries, ignorables=200)
    require(
        (stats["joint_tables"], stats["joint_cells"], stats["joint_cross_product"])
        == (171, cells, possible)
        and stats["manifest_bytes"] == manifest
        and stats["der_bytes"] == der < g.wire.der.MAX_BYTES
        and stats["rows"] == count < g.wire.der.MAX_RECORDS,
        "catalog or DER drift",
    )
    added = by_cp.keys() - prior[controls[-1]].keys()
    selection = relational.resolve_selection(snap.catalog, ["script=" + script])
    common = {0x10FB} if script == "Geor" else set()
    require(
        len(added) == count - controls[-1].count
        and {rows[i]["code_point"] for i in selection.rows} == added - common,
        "primary script selection differs from assigned rows",
    )
    for cp in added:
        for key in ("case_lower", "case_upper", "case_title"):
            require(int(by_cp[cp][key], 16) in added, "missing case partner")
    profile = checks.tokenizer(by_cp, prior)
    return source, snap, by_cp, raw, profile


def _probes(directory, stage, samples, pairs, policies):
    source, snap, rows, _, profile = stage
    checks.boundaries(samples)
    for text in samples:
        raw = text.encode()
        alignment = list(profile.aligned(raw))
        spans = sorted(s for _, _, origins, _ in alignment for s in origins)
        require(b"".join(raw[a:b] for a, b in spans) == raw, "lost source bytes")
    for a, b in pairs:
        require(
            source.security.confusable(a, b)
            and rows[ord(a)]["confusable_class"] == rows[ord(b)]["confusable_class"]
            and source.collator.sort_key(a) != source.collator.sort_key(b)
            and profile.encode(a.encode()) != profile.encode(b.encode())
            and rp.reduce_token(a + b, rows)["script"] == "MIXED",
            "lookalike lost its identity",
        )
        refuse(source.security.check_identifier, a + b)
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


def armenian(directory, differential, order):
    stage = _stage(
        directory,
        rp.ARMENIAN,
        (rp.LATIN, rp.GREEK, rp.CYRILLIC),
        "Armn",
        (3399, 3924, 1656, 3038, 8499, 89879, 439033),
        differential,
        order,
    )
    source, snap, rows, raw, profile = stage
    require(
        checks.outside(g.records.ARMENIAN_BLOCKS, "Armn") == {"Alphabetic Presentation Forms": 5},
        "Armenian outside the admitted block",
    )
    require(raw[0x589].script_extensions == ("Armn", "Geor", "Glag"), "Armenian full stop")
    # The simple case field stays a single scalar. Full case mapping expands the ligature.
    rule = next(r for r in raw[0x587].special if not r.conditions)
    norm = source.collator.normalizer
    require(
        rows[0x587]["case_upper"] == "0587"
        and rule.upper == (0x535, 0x552)
        and rule.title == (0x535, 0x582)
        and norm.casefold("ԵՎև") == "եվեւ"
        and norm.normalize("NFC", "և") == "և"
        and norm.normalize("NFKC", "և") == "եւ"
        and rows[0x587]["idna_mapping"] == "0565 0582"
        and profile.encode("և".encode()) != profile.encode("եւ".encode()),
        "Armenian ligature policy",
    )
    refuse(profile.encode, "\ufb13".encode())
    _probes(
        directory,
        stage,
        ("Երևան42", "և", "Հա\u0308յ", "Օր։", "օοоo"),
        (("o", "օ"), ("O", "Օ"), ("h", "հ"), ("n", "ո")),
        (
            ("security", "o", "օ", "Հայ"),
            ("collate", "օ", "o", "օ"),
            ("idna", "և.am", "ե.am", "եւ.am"),
        ),
    )
    checks.reject_relabel(directory, snap, rp.CYRILLIC)


def georgian(directory, differential, order):
    stage = _stage(
        directory,
        rp.GEORGIAN,
        (rp.LATIN, rp.GREEK, rp.CYRILLIC, rp.ARMENIAN),
        "Geor",
        (3573, 3926, 1743, 3141, 8974, 94754, 460328),
        differential,
        order,
    )
    source, snap, rows, raw, _ = stage
    require(not checks.outside(g.records.GEORGIAN_BLOCKS, "Geor"), "Georgian coverage")
    require(
        (raw[0x10FB].script, raw[0x10FB].script_extensions) == ("Zyyy", ("Geor", "Glag", "Latn")),
        "paragraph separator script",
    )
    norm = source.collator.normalizer
    # Mtavruli pairs with Mkhedruli. Asomtavruli pairs with Nuskhuri.
    for first, last, delta, excluded in (
        (0x1C90, 0x1CBF, 0x10D0 - 0x1C90, {0x1CBB, 0x1CBC}),
        (0x10A0, 0x10CD, 0x2D00 - 0x10A0, {0x10C6, *range(0x10C8, 0x10CD)}),
    ):
        for upper in range(first, last + 1):
            if upper in excluded:
                require(upper not in rows, "unassigned case gap")
                continue
            lower = upper + delta
            require(
                raw[upper].case_lower == lower
                and raw[lower].case_upper == upper
                and norm.casefold(chr(upper)) == chr(lower),
                "Georgian case pair",
            )
    require(
        rows[0x10D0]["case_title"] == "10D0"
        and rows[0x2D00]["case_title"] == "10A0"
        and norm.normalize("NFKC", "ჼ") == "ნ"
        and rows[0x10FC]["idna_mapping"] == "10DC",
        "Georgian title or modifier policy",
    )
    _probes(
        directory,
        stage,
        ("თბილისი42", "Აა", "Ⴀⴀ", "ა\u0308", "჻", "ჿօοоo"),
        (("o", "ჿ"), ("y", "ყ"), ("օ", "ჿ")),
        (
            ("security", "y", "ყ", "ქარი"),
            ("collate", "ა", "Ⴀ", "ა"),
            ("idna", "Ა.ge", "ბ.ge", "ა.ge"),
        ),
    )
    checks.reject_relabel(directory, snap, rp.ARMENIAN)

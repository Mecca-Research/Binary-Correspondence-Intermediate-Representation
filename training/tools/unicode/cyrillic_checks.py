"""UC-9 Cyrillic, including both frozen controls and mixed-script lookalikes."""

from bcir.hosted.training.reasoning import SearchBudget
from db import relational
from slm import record_profile as rp
from unicode import generation as g, repertoire_checks as checks, verified_search
from unicode.lookup_checks import require, refuse


def check(directory, differential, order):
    source, snap, by_cp, prior, stats = checks.catalog(directory, rp.CYRILLIC, (rp.LATIN, rp.GREEK))
    rows = list(by_cp.values())
    db = snap.catalog
    differential(source.characters, count=3308, decompositions=3922, cyrillic=True)
    order(db, rows, source.collator, primaries=1604, ignorables=200)
    require(
        (stats["joint_tables"], stats["joint_cells"], stats["joint_cross_product"])
        == (171, 2940, 8140),
        "Cyrillic joint coverage",
    )
    require(
        stats["manifest_bytes"] == 87648
        and stats["der_bytes"] == 428074 < g.wire.der.MAX_BYTES
        and stats["rows"] == 3308 < g.wire.der.MAX_RECORDS,
        "catalog size or DER ceiling drift",
    )
    require(
        checks.outside(g.records.CYRILLIC_BLOCKS, "Cyrl")
        == {"Phonetic Extensions": 2, "Combining Half Marks": 2},
        "Cyrillic outside the admitted blocks",
    )
    added = by_cp.keys() - prior[rp.GREEK].keys()
    inherited = {0x0485, 0x0486}
    selection = relational.resolve_selection(db, ["script=Cyrl"])
    require(
        len(added) == 506 and {rows[i]["code_point"] for i in selection.rows} == added - inherited,
        "Cyrillic script differs from its blocks",
    )
    require(
        len(relational.resolve_selection(db, ["script=Cyrl", "block=cyrillic"]).rows) == 254
        and all(
            (r.script, r.script_extensions) == ("Zinh", ("Cyrl", "Latn"))
            for r in source.characters
            if r.code_point in inherited
        ),
        "inherited Cyrillic combining marks",
    )
    for cp in added:
        for key in ("case_lower", "case_title", "case_upper"):
            require(int(by_cp[cp][key], 16) in by_cp, "missing Cyrillic case target")
    norm = source.collator.normalizer
    require(
        norm.casefold("ЁЙ\u1c89") == "ёй\u1c8a"
        and by_cp[0x1C8A]["case_upper"] == "1C89"
        and norm.normalize("NFKC", "\U0001e030\U0001e051") == "аа"
        and by_cp[0x1E051]["idna_mapping"] == "0430",
        "Cyrillic casing or compatibility forms",
    )
    profile = checks.tokenizer(by_cp, prior)
    require(
        [s for _, _, s, _ in profile.aligned("е\u0308и\u0306".encode())]
        == [((0, 2), (2, 4)), ((4, 6), (6, 8))],
        "Cyrillic byte origins",
    )
    engine = checks.boundaries(
        ("е\u0308", "и\u0306", "Київ42", "а\u0485", "оοo", "\u1c89\U0001e051", "а\U0001e08f")
    )
    require(
        list(engine.boundaries(["а\U0001e08f"], kind="grapheme")) == [(0, 0), (2, 6)],
        "supplementary combining mark",
    )
    for latin, cyrillic in (("a", "а"), ("o", "о"), ("p", "р"), ("e", "е")):
        require(
            by_cp[ord(latin)]["confusable_class"] == by_cp[ord(cyrillic)]["confusable_class"]
            and source.security.confusable(latin, cyrillic)
            and source.collator.sort_key(latin) != source.collator.sort_key(cyrillic)
            and profile.encode(latin.encode()) != profile.encode(cyrillic.encode())
            and rp.reduce_token(latin + cyrillic, by_cp)["script"] == "MIXED",
            "a skeleton is not a record identity",
        )
    for mixed in ("pаypal", "Мoсква", "оοo"):
        refuse(source.security.check_identifier, mixed)
    service = verified_search.VerifiedSearch(directory, snap.digest)
    for policy, reference, bad, good in (
        ("security", "o", "о", "ж"),
        ("security", "Москва", "Мoсква", "Київ"),
        ("collate", "ё", "е", "е\u0308"),
        ("idna", "пример.рф", "пример.org", "xn--e1afmkfd.xn--p1ai"),
    ):
        for score in (0.99, 0.01):
            answer = service.search(
                policy,
                reference,
                [(bad.encode(), score), (good.encode(), 1 - score)],
                SearchBudget(1, 2, 64, 128),
            )
            require(answer.answer == good and answer.generation == snap.digest, policy)
    checks.reject_relabel(directory, snap, rp.GREEK)

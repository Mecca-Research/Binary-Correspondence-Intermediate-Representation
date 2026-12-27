"""UC-9 Greek. Compare the cumulative generation with independent release and Latin pins."""

from bcir.hosted.training.reasoning import SearchBudget
from slm import record_profile as rp
from unicode import generation as g, repertoire_checks as checks, verified_search
from unicode.lookup_checks import require


def check(directory, differential, order):
    source, snap, by_cp, prior, stats = checks.catalog(directory, rp.GREEK, (rp.LATIN,))
    db = snap.catalog
    rows = list(by_cp.values())
    outside = checks.outside(g.records.GREEK_BLOCKS, "Grek")
    require(
        outside
        == {
            "Phonetic Extensions": 15,
            "Phonetic Extensions Supplement": 1,
            "Latin Extended-E": 1,
            "Ancient Symbols": 1,
        },
        "changed remaining Greek coverage",
    )
    differential(source.characters, count=2802, decompositions=3586)
    order(db, rows, source.collator, primaries=1445, ignorables=187)
    require(
        (stats["joint_tables"], stats["joint_cells"], stats["joint_cross_product"])
        == (171, 2623, 6809),
        "joint coverage",
    )
    require(stats["der_bytes"] == 361031 and stats["manifest_bytes"] == 75052, "catalog size drift")

    restored = checks.tokenizer(by_cp, prior)
    require(
        [s for _, _, s, _ in restored.aligned("ε\u0301".encode())] == [((0, 2), (2, 4))],
        "Greek byte origins",
    )
    engine = checks.boundaries(("ε\u0301", "Ἀθήνα", "Οδυσσεύς", "Δέλτα42", "𐅀𝈀", "ΑA"))
    require(
        list(engine.boundaries(["ε\u0301"], kind="grapheme")) == [(0, 0), (2, 4)], "Greek grapheme"
    )
    require(
        source.collator.normalizer.casefold("Σςσ") == "σσσ"
        and by_cp[962]["idna_status"] == "deviation",
        "sigma rules",
    )
    require(
        by_cp[913]["confusable_class"] == by_cp[65]["confusable_class"]
        and source.security.confusable("Α", "A")
        and source.collator.sort_key("Α") != source.collator.sort_key("A"),
        "skeleton must not collapse keys",
    )
    service = verified_search.VerifiedSearch(directory, snap.digest)
    for policy, reference, bad, good in (
        ("security", "A", "Α", "Γ"),
        ("collate", "ά", "α", "α\u0301"),
        ("idna", "δοκιμή.gr", "δοκιμή.org", "xn--jxalpdlp.gr"),
    ):
        answer = service.search(
            policy,
            reference,
            [(bad.encode(), 0.99), (good.encode(), 0.01)],
            SearchBudget(1, 2, 64, 128),
        )
        require(answer.answer == good, "Greek " + policy)
    checks.reject_relabel(directory, snap, rp.LATIN)

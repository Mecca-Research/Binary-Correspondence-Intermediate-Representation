"""UC-9 Greek. Compare the cumulative generation with independent release and Latin pins."""

from __future__ import annotations

from collections import Counter
from itertools import combinations, product

from bcir.hosted.training import unicode_segment
from bcir.hosted.training.reasoning import SearchBudget
from db import relational
from slm import record_profile as rp
from unicode import verified_search
from unicode.lookup_checks import require, refuse


def statistics(db):
    pairs = db.manifest["statistics"]["pairs"]
    counts = db.manifest["statistics"]["columns"]
    return dict(
        rows=db.rows_total,
        parts=len(db.manifest["parts"]),
        partitions=len(db.files),
        manifest_bytes=(db.set_dir / "catalog.json").stat().st_size,
        joint_tables=len(pairs),
        joint_cells=sum(len(v) for table in pairs.values() for v in table.values()),
        joint_cross_product=sum(len(a) * len(b) for a, b in combinations(counts.values(), 2)),
        joint_bytes=len(rp.wire.canonical_json(pairs).encode()),
        locator_bytes=(db.set_dir / "locator.bin").stat().st_size,
        row_bytes=sum(p.stat().st_size for p in db.files),
    )


def joined(db, rows):
    # Reconstruct all pair counts and all inverted lists directly from the scan.
    for name in db.table.indexed:
        counts = Counter(r[name] for r in rows)
        require(counts == db.distinct(name), name)
        require(
            db.postings["columns"][name]
            == {k: [i for i, r in enumerate(rows) if r[name] == k] for k in counts},
            "postings: " + name,
        )
    for a, b in combinations(db.table.indexed, 2):
        counts = Counter((r[a], r[b]) for r in rows)
        for x, y in product(db.distinct(a), db.distinct(b)):
            require(db.count_pair(a, x, b, y) == counts[x, y], "joint statistic")
    selected = relational.resolve_selection(db, [])
    for column in db.table.numeric:
        order = relational.ordered_rows(db, selected, column, False)
        expected = sorted(
            range(len(rows)), key=lambda i: (rows[i][column] is None, rows[i][column])
        )
        require(order == expected, "numeric order: " + column)
    selection = relational.resolve_selection(db, ["script=Grek", "block=greek-and-coptic"])
    require(len(selection.rows) == 117, "block is not script")
    require(db.distinct("script")["Grek"] == 500, "Greek script coverage")
    keys = set(db.ids)
    for row in rows:
        if row["script"] != "Grek":
            continue
        point = row["code_point"]
        require(rows[db.row_of(row["record_id"])] == row, f"identity join {point}")
        for target in ("case_upper", "case_lower", "case_title"):
            key = "U+" + row[target]
            if key in keys:
                require(rows[db.row_of(key)]["code_point"] == int(row[target], 16), "case join")
    return statistics(db)


def check(directory, differential, order):
    from bcir.tests.test_asn1_unicode import compiled
    from unicode import generation as g

    spec = rp.GREEK
    source = g.fetch.character_input(spec.profile)
    snap = g._publish(directory, source)
    require(
        (snap.digest, snap.records_sha256) == (spec.generation, spec.records),
        "Greek generation drift",
    )
    db = snap.catalog
    require(len(source.characters) == db.rows_total == 2802, "wrong Greek extent")
    raw = (directory / snap.generation_id / "data" / g.wire.FILE).read_bytes()
    values = g.wire.der.decode_records(raw)
    module = compiled()
    require(
        module.encode(g.wire.der.ROOT, values) == raw == g.wire.der.encode_records(values)
        and module.decode(g.wire.der.ROOT, raw) == values,
        "DER schema drift",
    )
    by_cp = rp.records(directory, spec.generation)
    rows = list(by_cp.values())
    require(db.fetch(range(len(rows))) == dict(enumerate(rows)), "Greek DER disagrees with catalog")
    latin = {k: r for k, r in by_cp.items() if "greek" not in r["block"]}
    require(rp.binding(latin) == rp.LATIN, "changed UC-8b rows")
    blocks = g.fetch.ucd.block_ranges(g.fetch.verified()[1]["Blocks.txt"])
    ages = g.fetch.ucd.age_ranges(g.fetch.verified(profile="characters")[1]["DerivedAge.txt"])
    candidates = {
        cp for lo, hi, name in blocks if name in g.records.GREEK_BLOCKS for cp in range(lo, hi + 1)
    }
    assigned = {
        cp: age.decode() for lo, hi, age in ages for cp in range(lo, hi + 1) if cp in candidates
    }
    scripts = g.fetch.script_index()
    outside = Counter(
        name
        for lo, hi, name in blocks
        if name not in g.records.GREEK_BLOCKS
        for cp in range(lo, hi + 1)
        if scripts.lookup(cp)[0] == "Grek"
    )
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
    require(list(assigned) == list(by_cp), "assigned scalar coverage")
    for r, v in zip(source.characters, values, strict=True):
        lo, hi, name = blocks[v["block"]]
        require(
            lo <= r.code_point <= hi
            and name == r.block
            and r.age == assigned[r.code_point]
            and g.wire.value_of(source, r) == v,
            "Greek join or wire ordinal",
        )
    differential(source.characters, count=2802, decompositions=3586)
    order(db, rows, source.collator, primaries=1445, ignorables=187)
    stats = joined(db, rows)
    require(
        (stats["joint_tables"], stats["joint_cells"], stats["joint_cross_product"])
        == (171, 2623, 6809),
        "joint coverage",
    )
    require(len(raw) == 361031 and stats["manifest_bytes"] == 75052, "catalog size drift")
    print("Greek catalog", stats)

    prefix, _, _ = rp.alphabet(by_cp)
    profile = rp.UnicodeRecordInterface(rp.learn([], by_cp, 260 + len(prefix)), by_cp)
    restored = rp.UnicodeRecordInterface.from_json(profile.to_json(), by_cp)
    refuse(rp.UnicodeRecordInterface.from_json, profile.to_json(), latin)
    refuse(
        rp.UnicodeRecordInterface.from_json,
        profile.to_json().replace(spec.records, rp.RECORDS),
        by_cp,
    )
    stable = " ".join(chr(cp) for cp in by_cp if rp.nfc_lf(chr(cp)) == chr(cp))
    require(restored.bpe.decode(restored.encode(stable.encode())) == stable, "scalar replay")
    require(
        [s for _, _, s, _ in restored.aligned("ε\u0301".encode())] == [((0, 2), (2, 4))],
        "Greek byte origins",
    )
    engine = unicode_segment.packaged()
    for text in ("ε\u0301", "Ἀθήνα", "Οδυσσεύς", "Δέλτα42", "𐅀𝈀", "ΑA"):
        for kind in ("word", "grapheme"):
            raw = text.encode()
            boundaries = list(engine.boundaries([text], kind=kind))
            for split in range(len(raw) + 1):
                require(
                    list(engine.utf8_boundaries([raw[:split], raw[split:]], kind=kind))
                    == boundaries,
                    "split UTF-8",
                )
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
    refuse(g.open_generation, directory, expected_digest=rp.GENERATION)
    data = directory / snap.generation_id / "data"
    profile_path = data / "profile.json"
    meta = g._read(profile_path)
    g._write(profile_path, dict(meta, profile=rp.LATIN.profile))
    refuse(g._load, data, g.history.tree_digest(data, schema=g.SCHEMA))

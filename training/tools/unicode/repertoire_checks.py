"""UC-9. Common release, catalog, tokenizer and replay checks for each cumulative stage."""

from __future__ import annotations

from collections import Counter
from itertools import combinations, product

from bcir.hosted.training import unicode_segment
from db import relational
from slm import record_profile as rp
from unicode import generation as g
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
        point = row["code_point"]
        require(rows[db.row_of(row["record_id"])] == row, f"identity join {point}")
        for target in ("case_upper", "case_lower", "case_title"):
            key = "U+" + row[target]
            if key in keys:
                require(rows[db.row_of(key)]["code_point"] == int(row[target], 16), "case join")
    return statistics(db)


def catalog(directory, spec, controls):
    """Verify independent DER, JSON, UCD and historical row representations."""
    from bcir.tests.test_asn1_unicode import compiled

    inventory = g.records.REPERTOIRES[spec.profile]
    source = g.fetch.character_input(spec.profile)
    snap = g._publish(directory, source)
    require(
        (snap.digest, snap.records_sha256) == (spec.generation, spec.records),
        "Unicode generation drift",
    )
    db = snap.catalog
    require(len(source.characters) == db.rows_total == spec.count, "wrong Unicode extent")
    raw = (directory / snap.generation_id / "data" / g.wire.FILE).read_bytes()
    der = g.wire.der
    module = compiled()
    if spec.count > 2 * der.MAX_RECORDS:
        values = der.decode_shards(raw, ids_sha256=db.manifest["artifacts"]["ids"]["sha256"])
        envelope = module.decode(der.SHARDS, raw)
        require(
            module.encode(der.SHARDS, envelope) == raw == der.encode_shards(values),
            "shard schema drift",
        )
    else:
        paged = spec.count > der.MAX_RECORDS
        values = der.decode_catalog(raw, paged=paged)
        root = der.PAGES if paged else der.ROOT
        tables = [values[: der.MAX_RECORDS], values[der.MAX_RECORDS :]] if paged else values
        require(
            module.encode(root, tables) == raw == der.encode_catalog(values)
            and module.decode(root, raw) == tables,
            "DER schema drift",
        )
    by_cp = rp.records(directory, spec.generation)
    rows = list(by_cp.values())
    require(
        db.fetch(range(len(rows))) == dict(enumerate(rows)), "Unicode DER disagrees with catalog"
    )
    require(rp.binding(by_cp) == spec, "generation row pin")
    prior = {}
    for control in controls:
        names = {name.lower().replace(" ", "-") for name in g.records.REPERTOIRES[control.profile]}
        retained = {k: r for k, r in by_cp.items() if r["block"] in names}
        require(rp.binding(retained) == control, "changed rows in " + control.profile)
        prior[control] = retained
    blocks = g.fetch.ucd.block_ranges(g.fetch.verified()[1]["Blocks.txt"])
    ages = g.fetch.ucd.age_ranges(g.fetch.verified(profile="characters")[1]["DerivedAge.txt"])
    candidates = {cp for lo, hi, name in blocks if name in inventory for cp in range(lo, hi + 1)}
    # DerivedAge also dates noncharacters. Arabic Presentation Forms-A includes
    # U+FDD0..U+FDEF. Reconstruct exclusions from the independent PropList pin.
    proplist = g.fetch.proplist_index()
    assigned = {
        cp: age.decode()
        for lo, hi, age in ages
        for cp in range(lo, hi + 1)
        if cp in candidates and "NChar" not in proplist.lookup(cp)
    }
    require(list(assigned) == list(by_cp), "assigned scalar coverage")
    scripts = g.fetch.script_index()
    for r, v in zip(source.characters, values, strict=True):
        lo, hi, name = blocks[v["block"]]
        require(
            lo <= r.code_point <= hi
            and name == r.block
            and r.age == assigned[r.code_point]
            and (r.script, r.script_extensions) == scripts.lookup(r.code_point)
            and g.wire.value_of(source, r) == v,
            "character join or wire ordinal",
        )
    stats = joined(db, rows)
    stats["der_bytes"] = len(raw)
    print(spec.profile, stats)
    return source, snap, by_cp, prior, stats


def outside(inventory, script):
    blocks = g.fetch.ucd.block_ranges(g.fetch.verified()[1]["Blocks.txt"])
    scripts = g.fetch.script_index()
    return Counter(
        name
        for lo, hi, name in blocks
        if name not in inventory
        for cp in range(lo, hi + 1)
        if scripts.lookup(cp)[0] == script
    )


def tokenizer(by_cp, prior):
    prefix, _, _ = rp.alphabet(by_cp)
    profile = rp.UnicodeRecordInterface(rp.learn([], by_cp, 260 + len(prefix)), by_cp)
    restored = rp.UnicodeRecordInterface.from_json(profile.to_json(), by_cp)
    for control, rows in prior.items():
        refuse(rp.UnicodeRecordInterface.from_json, profile.to_json(), rows)
        refuse(
            rp.UnicodeRecordInterface.from_json,
            profile.to_json().replace(profile.spec.records, control.records),
            by_cp,
        )
    stable = " ".join(chr(cp) for cp in by_cp if rp.nfc_lf(chr(cp)) == chr(cp))
    require(restored.bpe.decode(restored.encode(stable.encode())) == stable, "scalar replay")
    return restored


def boundaries(samples):
    engine = unicode_segment.packaged()
    for text in samples:
        for kind in ("word", "grapheme"):
            raw = text.encode()
            boundaries = list(engine.boundaries([text], kind=kind))
            for split in range(len(raw) + 1):
                require(
                    list(engine.utf8_boundaries([raw[:split], raw[split:]], kind=kind))
                    == boundaries,
                    "split UTF-8",
                )
    return engine


def conjunct_pairs(segmenter, consonants, virama):
    """Check GB9c and word boundaries for every pair at every UTF-8 split."""
    letters = sorted(consonants)
    for left in letters:
        for right in letters:
            raw = (chr(left) + virama + chr(right)).encode()
            for i in range(len(raw) + 1):
                chunks = (raw[:i], raw[i:])
                require(
                    list(segmenter.utf8_boundaries(chunks, kind="grapheme"))
                    == [(0, 0), (3, len(raw))]
                    and list(segmenter.utf8_boundaries(chunks, kind="word"))
                    == [(0, 0), (3, len(raw))],
                    "GB9c or word split",
                )


def reject_relabel(directory, snap, other):
    refuse(g.open_generation, directory, expected_digest=other.generation)
    data = directory / snap.generation_id / "data"
    profile_path = data / "profile.json"
    meta = g._read(profile_path)
    g._write(profile_path, dict(meta, profile=other.profile))
    refuse(g._load, data, g.history.tree_digest(data, schema=g.SCHEMA))

"""UC-9. Qualify sharded storage separately from the frozen language experiments."""

import hashlib

from bcir.hosted.training import unicode_profiles as pins
from bcir.tests.test_asn1_unicode import compiled
from unicode import generation as g
from unicode.lookup_checks import refuse, require

der = g.wire.der
SPEC = pins.HANGUL_STORAGE


def _legacy(values):
    """Recover each earlier DER image by stable identity, never by row prefix."""
    controls = pins.REPERTOIRES[: pins.REPERTOIRES.index(SPEC)]
    require(len(controls) == 23, "unexpected language control set")
    require(pins.pinned(SPEC.generation) == SPEC, "wrong Hangul generation")
    for spec in controls:
        blocks = g.records.REPERTOIRES[spec.profile]
        old = [row for row in values if g.records.BLOCKS[row["block"]] in blocks]
        require(
            len(old) == spec.count
            and hashlib.sha256(der.encode_catalog(old)).hexdigest() == spec.records,
            "historical record bytes differ for " + spec.profile,
        )


def _ranges(db, values):
    require(
        db.ids == [f"U+{row['codePoint']:04X}" for row in values]
        and all(db.row_of(key) == i for i, key in enumerate(db.ids)),
        "global primary keys",
    )
    for k in range(der.MAX_RECORDS, SPEC.count, der.MAX_RECORDS):
        pair = [k - 1, k]
        lo, hi = (values[i]["codePoint"] for i in pair)
        require(
            db.rows_in_range("code_point", lo, hi) == pair
            and db.fetch(pair) == {i: g.wire.row_of(values[i]) for i in pair},
            f"shard boundary {k}",
        )
    syllables = db.rows_in_range("code_point", 0xAC00, 0xD7A3)
    require(
        [values[i]["codePoint"] for i in syllables] == list(range(0xAC00, 0xD7A4))
        and db.rows_in_range("code_point", 0xD7A4, 0xD7AF) == [],
        "assigned Hangul syllable range",
    )


def _refusals(path, raw, manifest, payload):
    refuse(der.load_records, path, records_sha256=SPEC.records, paged=True)
    refuse(der.load_records, path, records_sha256=pins.TIBETAN.records, sharded=True)
    refuse(der.decode_shards, raw[:-1])
    refuse(der.decode_shards, raw + b"\0")
    refuse(der.decode_shards, raw, ids_sha256="00" * 32)
    for broken in malformed_shards(manifest, payload):
        refuse(der.decode_shards, broken)


def malformed_shards(manifest, payload):
    """Exercise the same structural refusals in Python and the C indexer."""
    entries = manifest["shards"]

    def changed(*, tables=entries, data=payload, **updates):
        directory = der.MODULE.encode(der.MANIFEST, manifest | {"shards": tables} | updates)
        return der.MODULE.encode(der.SHARDS, {"manifest": directory, "payload": data})

    # Re-encode the directory so a stale file pin cannot mask the fault.
    for fault in (
        {"base": 4095},
        {"base": 4097},
        {"count": 4095},
        {"first": entries[0]["last"]},
        {"octets": der.MAX_BYTES + 1},
        {"digest": bytes(32)},
    ):
        broken = [entries[0], entries[1] | fault, *entries[2:]]
        yield changed(tables=broken)
    yield changed(tables=entries[:-1])
    yield changed(tables=entries[::-1])
    yield changed(rows=manifest["rows"] - 1)
    yield changed(version=2)
    yield changed(data=payload + b"\0")
    # Substitute a different canonical table and recompute its leaf digest.
    # Its actual range must still match the manifest.
    start = entries[0]["octets"]
    foreign = payload[start : start + entries[1]["octets"]]
    swapped = entries[0] | {"octets": len(foreign), "digest": hashlib.sha256(foreign).digest()}
    yield changed(tables=[swapped, *entries[1:]], data=foreign + payload[start:])
    yield changed(rowIds=bytes(32))


def check(directory):
    snap = g.publish(directory, profile=SPEC.profile)
    path = directory / snap.generation_id / "data" / g.wire.FILE
    raw = path.read_bytes()
    require(
        (snap.digest, snap.records_sha256, snap.catalog.rows_total, len(raw))
        == (SPEC.generation, SPEC.records, SPEC.count, 1991206),
        "sharded generation drift",
    )
    require(g._read(path.parent / "manifest.json")["rows_sha256"] == SPEC.rows, "row receipt")
    values = der.load_records(path, records_sha256=SPEC.records, sharded=True)
    require(der.encode_shards(iter(values)) == raw, "sharded DER round trip")
    module = compiled()
    envelope = module.decode(der.SHARDS, raw)
    manifest = module.decode(der.MANIFEST, envelope["manifest"])
    require(
        module.encode(der.SHARDS, envelope) == raw
        and module.encode(der.MANIFEST, manifest) == envelope["manifest"]
        and [entry["count"] for entry in manifest["shards"]] == [4096] * 4 + [1907]
        and manifest["rowIds"].hex() == snap.catalog.manifest["artifacts"]["ids"]["sha256"],
        "shard contract",
    )
    _ranges(snap.catalog, values)
    _legacy(values)
    _refusals(path, raw, manifest, envelope["payload"])
    # A changed generation must never be hidden by the successful projection cache.
    with path.open("r+b") as stream:
        stream.seek(-1, 2)
        stream.write(bytes([raw[-1] ^ 1]))
    refuse(g.open_generation, directory, expected_digest=snap.digest)
    path.write_bytes(raw)
    require(g.open_generation(directory).digest == SPEC.generation, "reopen after restoration")

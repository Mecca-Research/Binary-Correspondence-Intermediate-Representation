#!/usr/bin/env python3
"""Publish and reopen an immutable Unicode character generation."""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

# Also imported by search_chunks, whose entry point is one level up.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_unicode
import fetch
import records
import schema_unicode
import wire
from build_chunks import canonical_json
from db import engine

catalog = engine.catalog()
history = engine.load("generations")
SCHEMA = "bcir-training/unicode-generation/v1"
PROFILE = records.LATIN_PROFILE
PROFILES = {
    "latin-v1": (fetch.BASE_PROFILES, schema_unicode.LEGACY_TABLE),
    "latin-v2": (fetch.COLLATION_PROFILES, schema_unicode.COLLATION_TABLE),
    "latin-v3": (fetch.SECURITY_PROFILES, schema_unicode.SECURITY_TABLE),
    "latin-v4": (fetch.LATIN_PROFILES, schema_unicode.UNICODE_TABLE),
    **{p: (fetch.sources_for(p), schema_unicode.UNICODE_TABLE) for p in records.REPERTOIRES},
}
DEFAULT_ROOT = Path("build/training/unicode/generations")
SIDECARS = {
    "ids": catalog.IDS_FILE,
    "postings": catalog.POSTINGS_FILE,
    "locator": catalog.LOCATOR_FILE,
    "numeric": catalog.NUMERIC_FILE,
    "order": catalog.ORDER_FILE,
}


@dataclass(frozen=True)
class Snapshot:
    generation_id: str
    digest: str
    parent: str | None
    pins_sha256: str
    catalog: catalog.Catalog
    records_sha256: str | None
    profile: str


def _id(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(rf"g-[0-9a-f]{{{history.ID_DIGITS}}}", value):
        raise ValueError("invalid Unicode generation id")
    return value


def _read(path: Path) -> dict:
    raw = fetch.read(path, fetch.MAX_BYTES)
    obj = fetch.strict_json_loads(raw.decode(), path.name, max_depth=5)
    if not isinstance(obj, dict) or raw != (canonical_json(obj) + "\n").encode():
        raise ValueError(f"noncanonical {path.name}")
    return obj


def _write(path: Path, value: dict) -> None:
    history._write_durably(path, canonical_json(value) + "\n")


def _inventory(directory: Path, files, dirs=()) -> None:
    """Check exact names and file kinds before traversing a stored snapshot."""
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError(f"invalid snapshot directory: {directory}")
    entries = {p.name: p for p in directory.iterdir()}
    if set(entries) != {*files, *dirs} or any(
        p.is_symlink() or not (p.is_dir() if name in dirs else p.is_file())
        for name, p in entries.items()
    ):
        raise ValueError(f"incomplete or unexpected Unicode artifacts in {directory}")


def _profile(pins: bytes, db: catalog.Catalog, name: str = PROFILE) -> dict:
    return {
        "schema": SCHEMA,
        "profile": name,
        "ucd_version": fetch.VERSION,
        "license": fetch.LICENSE,
        "sources": list(PROFILES[name][0]),
        "pins_sha256": hashlib.sha256(pins).hexdigest(),
        "blocks": list(records.REPERTOIRES.get(name, records.LATIN_BLOCKS)),
        "ids_sha256": db.manifest["artifacts"]["ids"]["sha256"],
        "row_schema": build_unicode.ROW,
        "columns_sha256": db.manifest["columns_sha256"],
        "order_by": db.table.order_by,
    }


def _record_limit(profile: str) -> int:
    return (
        wire.der.MAX_SHARDED_BYTES
        if profile == records.HANGUL_STORAGE_PROFILE
        else wire.der.MAX_BYTES
    )


def _check_files(data: Path) -> str:
    files = ["manifest.json", "LICENSE", "profile.json"]
    if (data / wire.FILE).exists():
        files.append(wire.FILE)
    _inventory(data, files, ("pins", "catalog", "chunks"))
    profile = _read(data / "profile.json").get("profile")
    if not isinstance(profile, str) or profile not in PROFILES:
        raise ValueError("unknown Unicode profile")
    if (profile in records.REPERTOIRES) != (wire.FILE in files):
        raise ValueError("incompatible Unicode record inventory")
    if wire.FILE in files and not 0 < (data / wire.FILE).stat().st_size <= _record_limit(profile):
        raise ValueError("Unicode generation record byte limit")
    _inventory(data / "pins", [f"{name}.json" for name in PROFILES[profile][0]])
    root = data / "catalog"
    _inventory(root, (catalog.CURRENT_FILE,), (catalog.SETS_DIR,))
    pointer = fetch.read(root / catalog.CURRENT_FILE, 33)
    if not re.fullmatch(rb"[0-9a-f]{32}\n", pointer):
        raise ValueError("invalid catalog pointer")
    name = pointer[:-1].decode()
    sets = root / catalog.SETS_DIR
    _inventory(sets, (), (name,))
    _inventory(sets / name, (catalog.CATALOG_FILE, *SIDECARS.values()))
    chunks = data / "chunks"
    if chunks.is_symlink() or not chunks.is_dir():
        raise ValueError("invalid Unicode rows directory")
    names = [p.name for p in catalog.chunk_files(chunks)]
    if len(names) != len(records.REPERTOIRES.get(profile, records.LATIN_BLOCKS)):
        raise ValueError("incomplete Unicode block partitions")
    _inventory(chunks, names)
    return profile


def _load(data: Path, digest: str) -> tuple[str, catalog.Catalog, str | None, str]:
    profile_name = _check_files(data)
    sources, table = PROFILES[profile_name]
    if history.tree_digest(data, schema=SCHEMA) != digest:
        raise ValueError("Unicode generation digest mismatch")

    notice = fetch.read(data / "LICENSE", fetch.MAX_BYTES)
    pins = []
    for name in sources:
        raw = fetch.read(data / "pins" / f"{name}.json", fetch.MAX_BYTES)
        fetch.checked("LICENSE", notice, fetch.pins(raw, name)["LICENSE"], fetch.NOTICE)
        pins.append(raw)

    receipt = _read(data / "manifest.json")
    db = build_unicode.open_characters(data, receipt, table=table)
    payloads = {p.name: p.read_bytes() for p in db.set_dir.iterdir()}
    if catalog.publication_id(payloads) != db.set_dir.name:
        raise ValueError("catalog set does not match its name")
    # Sidecars are normally lazy. A generation must refuse a mixed set
    # even when the first query only needs the manifest's statistics.
    for name, filename in SIDECARS.items():
        entry = db.manifest["artifacts"][name]
        if (
            entry["path"] != filename
            or hashlib.sha256(payloads[filename]).hexdigest() != entry["sha256"]
        ):
            raise ValueError(f"stale {name} sidecar")
    inventory = records.REPERTOIRES.get(profile_name, records.LATIN_BLOCKS)
    if db.rows_total != sum(inventory.values()):
        raise ValueError("wrong character count")
    if [p.name for p in db.files] != [p.name for p in catalog.chunk_files(db.chunk_dir)]:
        raise ValueError("wrong character partition order")
    rows = hashlib.sha256()
    for path in db.files:
        rows.update(path.read_bytes())
    publication = db.set_dir / catalog.CATALOG_FILE
    expected = build_unicode.catalog_receipt(publication, db.rows_total, rows.hexdigest())
    records_sha256 = None
    if profile_name in records.REPERTOIRES:
        if db.distinct("block") != {n.replace(" ", "-").lower(): c for n, c in inventory.items()}:
            raise ValueError("wrong character block distribution")
        with (data / wire.FILE).open("rb") as stream:
            raw = stream.read(_record_limit(profile_name) + 1)
        records_sha256 = hashlib.sha256(raw).hexdigest()
        expected["records_sha256"] = records_sha256
        sharded = profile_name == records.HANGUL_STORAGE_PROFILE
        projection = wire.projected_digest(
            raw,
            paged=not sharded and db.rows_total > wire.der.MAX_RECORDS,
            shard_ids=db.manifest["artifacts"]["ids"]["sha256"] if sharded else None,
        )
        if projection != rows.hexdigest():
            raise ValueError("Unicode DER and JSONL records disagree")
    if receipt != expected:
        raise ValueError("mismatched character receipt")

    profile = _profile(b"".join(pins), db, profile_name)
    if _read(data / "profile.json") != profile:
        raise ValueError("incompatible Unicode profile")
    return profile["pins_sha256"], db, records_sha256, profile_name


def open_generation(
    root: Path,
    generation_id: str | None = None,
    *,
    expected_digest: str | None = None,
    expected_pins: str | None = None,
) -> Snapshot:
    """Resolve CURRENT exactly once. An explicit id never consults CURRENT or live UCD."""
    if generation_id is None:
        generation_id = fetch.read(root / history.CURRENT_FILE, history.ID_DIGITS + 3)[:-1].decode()
    path = root / _id(generation_id)
    _inventory(path, (history.MANIFEST_FILE,), ("data",))
    manifest = _read(path / history.MANIFEST_FILE)
    digest = manifest.get("digest")
    fields = {"schema", "generation_id", "digest", "parent"}
    if "records_sha256" in manifest:
        fields.add("records_sha256")
    if (
        set(manifest) != fields
        or manifest["schema"] != SCHEMA
        or manifest["generation_id"] != generation_id
        or not isinstance(digest, str)
        or not re.fullmatch("[0-9a-f]{64}", digest)
        or generation_id != f"g-{digest[: history.ID_DIGITS]}"
        or (expected_digest is not None and digest != expected_digest)
    ):
        raise ValueError("wrong Unicode generation identity")
    parent = manifest["parent"]
    if parent is not None and _id(parent) == generation_id:
        raise ValueError("self-parented Unicode generation")
    try:
        pins, db, records_sha256, profile_name = _load(path / "data", digest)
        if ("records_sha256" in manifest) != (records_sha256 is not None) or manifest.get(
            "records_sha256"
        ) != records_sha256:
            raise ValueError("wrong Unicode record receipt")
    except (KeyError, TypeError, IndexError, catalog.CatalogError) as exc:
        raise ValueError(f"invalid Unicode generation: {exc}") from exc
    if expected_pins is not None and pins != expected_pins:
        raise ValueError("unexpected Unicode source pins")
    return Snapshot(
        generation_id,
        digest,
        parent,
        pins,
        db,
        records_sha256,
        profile_name,
    )


def publish(root: Path = DEFAULT_ROOT, *, profile: str = PROFILE) -> Snapshot:
    """Single-writer publish. Never mutate an existing generation or its parent link."""
    return _publish(root, fetch.character_input(profile))


def _publish(root: Path, source: fetch.CharacterInput) -> Snapshot:
    root.mkdir(parents=True, exist_ok=True)
    pointer = root / history.CURRENT_FILE
    parent = (
        open_generation(root).generation_id if pointer.exists() or pointer.is_symlink() else None
    )
    with tempfile.TemporaryDirectory(dir=root, prefix=".staging-") as tmp:
        stage = Path(tmp)
        data = stage / "data"
        raw = wire.encode(source)
        records_sha256 = hashlib.sha256(raw).hexdigest()
        receipt = build_unicode.write_catalog(data, source, records_sha256=records_sha256)
        catalog._publish(data, wire.FILE, raw)
        db = build_unicode.open_characters(data, receipt)
        (data / "pins").mkdir()
        for name, raw in zip(fetch.sources_for(source.profile), source.manifests, strict=True):
            catalog._publish(data / "pins", f"{name}.json", raw)
        profile = _profile(b"".join(source.manifests), db, source.profile)
        _write(data / "profile.json", profile)
        digest = history.tree_digest(data, schema=SCHEMA)
        _, staged_db, _, _ = _load(data, digest)
        if staged_db.ids != [r.record_id for r in source.characters]:
            raise ValueError("generation does not contain the admitted repertoire in order")
        generation_id = f"g-{digest[: history.ID_DIGITS]}"
        destination = root / generation_id
        _write(
            stage / history.MANIFEST_FILE,
            {
                "schema": SCHEMA,
                "generation_id": generation_id,
                "digest": digest,
                "parent": parent,
                "records_sha256": records_sha256,
            },
        )

        def matches() -> bool:
            return open_generation(root, generation_id, expected_digest=digest).digest == digest

        history.promote(stage, destination, matches)
        snapshot = open_generation(
            root, generation_id, expected_digest=digest, expected_pins=profile["pins_sha256"]
        )
        history._point_at(root, generation_id)
        return snapshot


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--publish", action="store_true")
    mode.add_argument("--verify", metavar="ID", nargs="?", const="CURRENT")
    parser.add_argument("--profile", choices=records.REPERTOIRES, help="published repertoire")
    args = parser.parse_args(argv)
    if args.profile and not args.publish:
        parser.error("--profile selects a new publication only")
    try:
        if args.publish:
            snap = publish(args.root, profile=args.profile or PROFILE)
        else:
            snap = open_generation(args.root, None if args.verify == "CURRENT" else args.verify)
    except (OSError, ValueError, history.GenerationError, catalog.CatalogError) as error:
        print(f"Unicode generation: FAILED\n  - generation: {error}", file=sys.stderr)
        return 1
    print(
        canonical_json(
            {
                "generation_id": snap.generation_id,
                "digest": snap.digest,
                "parent": snap.parent,
                "pins_sha256": snap.pins_sha256,
                "rows": snap.catalog.rows_total,
                "records_sha256": snap.records_sha256,
                "publication_id": snap.catalog.set_dir.name,
            }
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

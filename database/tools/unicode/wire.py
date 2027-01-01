"""UC-8a. Project the admitted records onto BCIR-Unicode and back onto the catalog."""

from __future__ import annotations

import hashlib
from functools import lru_cache

import fetch
import records
import schema_unicode as schema
from bcir.asn1 import unicode_record as der
from bcir.asn1.values import BitString
from build_chunks import canonical_json

FILE = "records.der"
SCRIPTS = schema.SCRIPTS.split()
PROPERTIES = sorted(schema.PROPERTIES)
TYPES = sorted(schema.TYPE_NAMES)
BLOCKS = records.BLOCKS
BLOCK_INDEX = {name: i for i, name in BLOCKS.items()}


def _bits(vocabulary, names):
    buf = bytearray((len(vocabulary) + 7) // 8)
    for name in names:
        i = vocabulary.index(name)
        buf[i // 8] |= 128 >> (i % 8)
    return BitString(bytes(buf), -len(vocabulary) % 8)


def _names(vocabulary, bits):
    return [name for i, name in enumerate(vocabulary) if bits[i]]


def value_of(source: fetch.CharacterInput, r: records.CharacterRecord) -> dict:
    """Map from the join and its three engines, independently of JSON serialization."""
    cp = r.code_point
    fields = source.security.fields(cp)
    domain = source.idna.lookup(cp)
    major, minor = map(int, r.age.split("."))
    value = {
        "codePoint": cp,
        "generalCategory": der.CATEGORIES.index(r.general_category),
        "script": SCRIPTS.index(r.script),
        "block": BLOCK_INDEX[r.block],
        "ccc": r.ccc,
        "bidiClass": der.BIDI.index(r.bidi_class),
        "uca": source.collator.weights(cp)._asdict(),
        "confusableClass": fields.confusable_class,
        "identifier": {
            "status": der.STATUSES.index(fields.identifier_status),
            "types": _bits(TYPES, fields.identifier_type),
        },
        "idna": {"status": der.IDNA.index(domain.status)},
        "age": {"major": major, "minor": minor},
        "aliases": [{"name": a.name, "kind": der.ALIASES.index(a.kind)} for a in r.name_aliases],
        "simpleCase": {"upper": r.case_upper, "lower": r.case_lower, "title": r.case_title},
        "properties": _bits(PROPERTIES, r.properties),
    }
    if r.name is not None:
        value["name"] = r.name
    if r.decomposition:
        value["decomposition"] = list(r.decomposition)
        value["decompositionType"] = der.DECOMPOSITIONS.index(r.decomposition_type)
    if r.numeric is not None:
        value["numeric"] = {"num": r.numeric[0], "den": r.numeric[1]}
    if domain.mapping:
        value["idna"]["mapping"] = list(map(ord, domain.mapping))
    return value


def encode(source: fetch.CharacterInput) -> bytes:
    values = (value_of(source, r) for r in source.characters)
    if source.profile == records.HANGUL_STORAGE_PROFILE:
        return der.encode_shards(values)
    return der.encode_catalog(list(values))


def row_of(value: dict) -> dict:
    """Reconstruct every JSON column without a catalog, host UCD or live source."""
    cp = value["codePoint"]
    if value["block"] not in BLOCKS:
        raise ValueError("block outside admitted profiles")
    block = BLOCKS[value["block"]].replace(" ", "-").lower()
    props = _names(PROPERTIES, value["properties"])
    numeric = value.get("numeric", {})
    domain = value["idna"]
    identifier = value["identifier"]
    uca = value["uca"]
    row = {
        "schema": schema.ROW,
        "ucd_version": schema.VERSION,
        "record_id": f"U+{cp:04X}",
        "source_path": f"blocks/{cp >> 16}/{block}",
        "code_point": cp,
        "general_category": der.CATEGORIES[value["generalCategory"]],
        "script": SCRIPTS[value["script"]],
        "block": block,
        "bidi_class": der.BIDI[value["bidiClass"]],
        "decomposition_type": der.DECOMPOSITIONS[value["decompositionType"]]
        if "decompositionType" in value
        else "None",
        "age": f"{value['age']['major']}.{value['age']['minor']}",
        "ccc": value["ccc"],
        "numeric_num": numeric.get("num"),
        "numeric_den": numeric.get("den"),
        **{key: "1" if flag in props else "0" for key, flag in schema.FLAGS.items()},
        "utf8_length": len(chr(cp).encode()),
        **{f"uca_{k}": uca[k] for k in ("primary", "secondary", "tertiary")},
        "uca_variable": "1" if uca["variable"] else "0",
        "confusable_class": value["confusableClass"],
        "identifier_status": der.STATUSES[identifier["status"]],
        "identifier_type": _names(TYPES, identifier["types"]),
        "idna_status": der.IDNA[domain["status"]],
        "idna_mapping": " ".join(f"{p:04X}" for p in domain.get("mapping", ())),
        "name": value.get("name"),
        "name_aliases": [
            {"name": a["name"], "kind": der.ALIASES[a["kind"]]} for a in value["aliases"]
        ],
        "decomposition": " ".join(f"{p:04X}" for p in value.get("decomposition", ())),
        **{f"case_{k}": f"{v:04X}" for k, v in value["simpleCase"].items()},
        "properties": props,
    }
    schema.UNICODE_TABLE.check_row(row)
    return row


@lru_cache(maxsize=2)
def projected_digest(raw: bytes, paged: bool = False, *, shard_ids: str | None = None) -> str:
    """Cache only successful projections by exact bytes, never by path or claimed digest."""
    digest = hashlib.sha256()
    values = (
        der.decode_shards(raw, ids_sha256=shard_ids)
        if shard_ids is not None
        else der.decode_catalog(raw, paged=paged)
    )
    for value in values:
        digest.update((canonical_json(row_of(value)) + "\n").encode())
    return digest.hexdigest()

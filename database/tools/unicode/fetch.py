#!/usr/bin/env python3
"""Verify a complete offline Unicode profile, or reproduce it in a fresh directory."""

from __future__ import annotations

import argparse
import hashlib
import http.client
import io
import os
import re
import sys
import tempfile
import time
import urllib.request
import zipfile
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import aliases
import casing
import core
import proplist
import records
import scripts
import ucd

if TYPE_CHECKING:
    import collate
    import security
    from bcir.hosted.training.unicode_idna import IDNA

TRAINING = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TRAINING.parent))
from bcir._artifact_json import strict_json_loads

VERSION = "17.0.0"
LICENSE = "Unicode-3.0"


def source_root() -> Path:
    """An installation is immutable. Select one before the first lookup."""
    default = TRAINING / "formats" / "unicode"
    return Path(os.environ.get("BCIR_UNICODE_ROOT", default)).resolve()


UCD = source_root() / "ucd"
ROOT = UCD / VERSION
ROOTS = {
    "rtl": UCD / "rtl" / VERSION,
    "blocks": ROOT,
    "characters": UCD / "characters" / VERSION,
    "aliases": UCD / "aliases" / VERSION,
    "scripts": UCD / "scripts" / VERSION,
    "core": UCD / "core" / VERSION,
    "proplist": UCD / "proplist" / VERSION,
    "case": UCD / "case" / VERSION,
    "normalization": UCD / "normalization" / VERSION,
    "collation": UCD.parent / "uca" / VERSION,
    "security": UCD.parent / "security" / VERSION,
    "idna": UCD.parent / "idna" / VERSION,
    "segment": UCD / "segment" / VERSION,
}
MANIFEST = "PINS.json"
MAX_BYTES = 32 * 1024
PART_BYTES = 512 * 1024
UCA = f"https://www.unicode.org/Public/{VERSION}/uca/"
SHORT = ("CollationTest_NON_IGNORABLE_SHORT.txt", "CollationTest_SHIFTED_SHORT.txt")
ARCHIVE = "CollationTest.zip"
# Logical filename -> (fixed number of whole-line parts, lines per full part).
PARTITIONS = {
    "BidiCharacterTest.txt": (19, 5120),
    "BidiTest.txt": (21, 24576),
    "UnicodeData.txt": (5, 8192),
    core.NAME: (4, 4096),
    "DerivedNormalizationProps.txt": (4, 4096),
    "NormalizationTest.txt": (20, 1024),
    "allkeys.txt": (5, 8192),
    "IdentifierType.txt": (2, 4096),
    "confusables.txt": (2, 5120),
    "confusablesSummary.txt": (2, 9216),
    "IdnaMappingTable.txt": (2, 5120),
    "IdnaTestV2.txt": (2, 3264),
    **{name: (6, 40960) for name in SHORT},
}
BASE = f"https://www.unicode.org/Public/{VERSION}/ucd/"
SECURITY = f"https://www.unicode.org/Public/{VERSION}/security/"


class Source(NamedTuple):
    url: str
    header: str | None
    limit: int


NOTICE = Source("https://www.unicode.org/license.txt", "UNICODE LICENSE V3", MAX_BYTES)
TEST_ARCHIVE = Source(UCA + ARCHIVE, None, 5 * 1024 * 1024)
PROFILES = {
    "rtl": {
        **{
            name: Source(
                BASE + ("extracted/" if name == "DerivedBidiClass.txt" else "") + name,
                f"# {name[:-4]}-{VERSION}.txt",
                kib * 1024,
            )
            for name, kib in (
                ("DerivedBidiClass.txt", 192),
                ("BidiBrackets.txt", 12),
                ("BidiMirroring.txt", 32),
                ("ArabicShaping.txt", 48),
                ("BidiCharacterTest.txt", 7168),
                ("BidiTest.txt", 8192),
            )
        },
        "LICENSE": NOTICE,
    },
    "blocks": {
        "Blocks.txt": Source(BASE + "Blocks.txt", f"# Blocks-{VERSION}.txt", MAX_BYTES),
        "LICENSE": NOTICE,
    },
    "characters": {
        "DerivedAge.txt": Source(
            BASE + "DerivedAge.txt", f"# DerivedAge-{VERSION}.txt", 160 * 1024
        ),
        "UnicodeData.txt": Source(BASE + "UnicodeData.txt", None, 2304 * 1024),
        "LICENSE": NOTICE,
    },
    "aliases": {
        "PropertyAliases.txt": Source(
            BASE + "PropertyAliases.txt", f"# PropertyAliases-{VERSION}.txt", 16 * 1024
        ),
        "PropertyValueAliases.txt": Source(
            BASE + "PropertyValueAliases.txt", f"# PropertyValueAliases-{VERSION}.txt", 96 * 1024
        ),
        "NameAliases.txt": Source(
            BASE + "NameAliases.txt", f"# NameAliases-{VERSION}.txt", 24 * 1024
        ),
        "LICENSE": NOTICE,
    },
    "scripts": {
        "ScriptExtensions.txt": Source(
            BASE + "ScriptExtensions.txt", f"# ScriptExtensions-{VERSION}.txt", 32 * 1024
        ),
        "Scripts.txt": Source(BASE + "Scripts.txt", f"# Scripts-{VERSION}.txt", 208 * 1024),
        "LICENSE": NOTICE,
    },
    "core": {
        core.NAME: Source(BASE + core.NAME, f"# DerivedCoreProperties-{VERSION}.txt", 1152 * 1024),
        "LICENSE": NOTICE,
    },
    "proplist": {
        proplist.NAME: Source(BASE + proplist.NAME, f"# PropList-{VERSION}.txt", 160 * 1024),
        "LICENSE": NOTICE,
    },
    "case": {
        casing.FOLDING: Source(BASE + casing.FOLDING, f"# CaseFolding-{VERSION}.txt", 96 * 1024),
        casing.SPECIAL: Source(BASE + casing.SPECIAL, f"# SpecialCasing-{VERSION}.txt", 24 * 1024),
        "LICENSE": NOTICE,
    },
    "normalization": {
        "CompositionExclusions.txt": Source(
            BASE + "CompositionExclusions.txt", f"# CompositionExclusions-{VERSION}.txt", 16 * 1024
        ),
        "DerivedNormalizationProps.txt": Source(
            BASE + "DerivedNormalizationProps.txt",
            f"# DerivedNormalizationProps-{VERSION}.txt",
            1408 * 1024,
        ),
        "NormalizationTest.txt": Source(
            BASE + "NormalizationTest.txt", f"# NormalizationTest-{VERSION}.txt", 3 * 1024 * 1024
        ),
        "LICENSE": NOTICE,
    },
    "collation": {
        "allkeys.txt": Source(UCA + "allkeys.txt", f"# allkeys-{VERSION}.txt", 2304 * 1024),
        **{
            name: Source(UCA + ARCHIVE + "#CollationTest/" + name, "# " + name, 2560 * 1024)
            for name in SHORT
        },
        "LICENSE": NOTICE,
    },
    "idna": {
        **{
            name: Source(
                f"https://www.unicode.org/Public/{VERSION}/idna/{name}", "# " + name, 800 * 1024
            )
            for name in ("IdnaMappingTable.txt", "IdnaTestV2.txt")
        },
        "DerivedJoiningType.txt": Source(
            BASE + "extracted/DerivedJoiningType.txt",
            f"# DerivedJoiningType-{VERSION}.txt",
            48 * 1024,
        ),
        "LICENSE": NOTICE,
    },
    "segment": {
        **{
            name: Source(BASE + "auxiliary/" + name, f"# {name[:-4]}-{VERSION}.txt", kib * 1024)
            for name, kib in (
                ("GraphemeBreakProperty.txt", 112),
                ("GraphemeBreakTest.txt", 144),
                ("WordBreakProperty.txt", 128),
                ("WordBreakTest.txt", 352),
            )
        },
        "emoji-data.txt": Source(BASE + "emoji/emoji-data.txt", "# emoji-data.txt", 128 * 1024),
        "LICENSE": NOTICE,
    },
    "security": {
        **{
            name: Source(SECURITY + name, "# " + name, kib * 1024)
            for name, kib in (
                ("IdentifierStatus.txt", 160),
                ("IdentifierType.txt", 544),
                ("confusables.txt", 768),
                ("confusablesSummary.txt", 768),
                ("intentional.txt", 8),
            )
        },
        "LICENSE": NOTICE,
    },
}


def _lf(data: bytes, name: str) -> bool:
    # Upstream BidiTest ends immediately after '# EOF'. Keep the exact release bytes.
    return b"\r" not in data and (
        data.endswith(b"\n")
        or (name in ("BidiTest.txt", parts("BidiTest.txt")[-1]) and data.endswith(b"\n# EOF"))
    )


def read(path: Path, limit: int) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{path.name}: expected a regular file")
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit or not _lf(data, path.name):
        raise ValueError(f"{path.name}: size or LF violation")
    return data


def _manifest(raw: bytes, profile: str) -> dict:
    sources = PROFILES[profile]
    doc = strict_json_loads(raw.decode("utf-8"), MANIFEST, max_bytes=MAX_BYTES, max_depth=3)
    fixed = {
        "schema": "bcir-training/unicode-pins/v1",
        "profile": profile,
        "license": LICENSE,
        "ucd_version": VERSION,
    }
    if (
        not isinstance(doc, dict)
        or set(doc)
        != {*fixed, "files", "pinned_on"} | ({"archive"} if profile == "collation" else set())
        or any(doc[k] != value for k, value in fixed.items())
    ):
        raise ValueError("PINS.json: unexpected source contract")
    when = doc["pinned_on"]
    if not isinstance(when, str) or date.fromisoformat(when).isoformat() != when:
        raise ValueError("PINS.json: expected a calendar date")
    files = doc["files"]
    if not isinstance(files, dict) or set(files) != set(sources) or not files:
        raise ValueError(f"PINS.json: expected exactly the {profile} profile and its notice")
    entries = (
        files.items() if profile != "collation" else (*files.items(), (ARCHIVE, doc["archive"]))
    )
    for name, entry in entries:
        source = TEST_ARCHIVE if name == ARCHIVE else sources[name]
        if (
            not isinstance(entry, dict)
            or set(entry) != {"bytes", "url", "sha256"}
            or entry["url"] != source.url
            or type(entry["bytes"]) is not int
            or not 0 < entry["bytes"] <= source.limit
            or not isinstance(entry["sha256"], str)
            or not re.fullmatch("[0-9a-f]{64}", entry["sha256"])
        ):
            raise ValueError(f"{name}: invalid source pin")
    return doc


def pins(raw: bytes, profile: str = "blocks") -> dict:
    return _manifest(raw, profile)["files"]


def checked(name: str, data: bytes, pin: dict, source: Source) -> bytes:
    if len(data) != pin["bytes"] or hashlib.sha256(data).hexdigest() != pin["sha256"]:
        raise ValueError(f"{name}: length or SHA-256 mismatch")
    if name == ARCHIVE:
        return data
    if not _lf(data, name):
        raise ValueError(f"{name}: expected LF endings")
    if source.header is not None and not data.decode("utf-8").startswith(source.header + "\n"):
        raise ValueError(f"{name}: wrong header")
    return data


def parts(name: str) -> tuple[str, ...]:
    if name not in PARTITIONS:
        return (name,)
    count, _ = PARTITIONS[name]
    return tuple(f"{Path(name).stem}-{i:03d}.txt" for i in range(count))


def source_bytes(root: Path, name: str, pin: dict) -> bytes:
    if name not in PARTITIONS:
        return read(root / name, pin["bytes"])
    # Digest the upstream file, not a platform-specific archive. The physical
    # representation has exactly one legal partition for these bytes.
    buffers = []
    names = parts(name)
    _, limit = PARTITIONS[name]
    for part in names:
        data = read(root / part, PART_BYTES)
        lines = data.count(b"\n") + int(not data.endswith(b"\n"))
        if lines > limit or (part != names[-1] and lines != limit):
            raise ValueError(f"{part}: wrong line partition")
        buffers.append(data)
    return b"".join(buffers)


def _profile(root: Path | None, profile: str) -> tuple[bytes, dict[str, bytes]]:
    """Check the closed file inventory, header, length and digest of each source."""
    root = ROOTS[profile] if root is None else root
    sources = PROFILES[profile]
    if root.is_symlink():
        raise ValueError("source directory is a symlink")
    allowed = {part for name in sources for part in parts(name)}
    for path in root.iterdir():
        if path.name != MANIFEST and path.name not in allowed:
            raise ValueError(f"{path.name}: unpinned file")
    raw = read(root / MANIFEST, MAX_BYTES)
    files = {
        name: checked(name, source_bytes(root, name, pin), pin, sources[name])
        for name, pin in pins(raw, profile).items()
    }
    return raw, files


def alias_index() -> aliases.AliasIndex:
    """Load the pinned vocabulary once, without trusting the script directory for aliases."""
    return aliases.parse(_profile(None, "aliases")[1])


def script_index(root: Path | None = None) -> scripts.ScriptIndex:
    """Admit and index the same bytes as the offline scripts verification command."""
    return scripts.parse(_profile(root, "scripts")[1], alias_index())


def core_index(root: Path | None = None) -> core.CoreIndex:
    """Resolve binary flags and Indic_Conjunct_Break from the pinned core profile."""
    return core.parse(_profile(root, "core")[1], alias_index())


def proplist_index(root: Path | None = None) -> proplist.PropListIndex:
    """Resolve the pinned PropList independently of derived properties."""
    return proplist.parse(_profile(root, "proplist")[1], alias_index())


def case_index(root: Path | None = None) -> casing.CaseIndex:
    """Read explicit folding and special casing rows against the pinned base stream."""
    return casing.parse(_profile(root, "case")[1], verified(profile="characters")[1])


BASE_PROFILES = ("blocks", "characters", "aliases", "scripts", "core", "proplist", "case")
COLLATION_PROFILES = (*BASE_PROFILES, "normalization", "collation")
SECURITY_PROFILES = (*COLLATION_PROFILES, "security")
LATIN_PROFILES = (*SECURITY_PROFILES, "idna")


class CharacterInput(NamedTuple):
    characters: tuple[records.CharacterRecord, ...]
    manifests: tuple[bytes, ...]
    notice: bytes
    collator: collate.Collator
    security: security.Security
    idna: IDNA
    profile: str


def _join(admitted, profile=records.LATIN_PROFILE):
    sources = {name: files for name, (_, files) in admitted.items()}
    notice = sources["blocks"]["LICENSE"]
    if any(files["LICENSE"] != notice for files in sources.values()):
        raise ValueError("Character profiles disagree on the Unicode notice")
    characters = sources["characters"]
    ucd.validate(characters)
    vocabulary = aliases.parse(sources["aliases"])
    props = proplist.parse(sources["proplist"], vocabulary)
    case = casing.parse(sources["case"], characters)
    script_index = scripts.parse(sources["scripts"], vocabulary)
    flags = core.parse(sources["core"], vocabulary)
    rows = records.join(
        characters,
        ucd.block_ranges(sources["blocks"]["Blocks.txt"]),
        vocabulary,
        script_index,
        flags,
        props,
        case,
        profile=profile,
    )
    return rows, props, case, script_index, flags


def latin_input() -> CharacterInput:
    return character_input(records.LATIN_PROFILE)


def sources_for(profile: str) -> tuple[str, ...]:
    if profile in (
        records.HEBREW_PROFILE,
        records.ARABIC_PROFILE,
        records.SYRIAC_PROFILE,
        records.THAANA_PROFILE,
        records.NKO_PROFILE,
        records.DEVANAGARI_PROFILE,
        records.BENGALI_PROFILE,
        records.GURMUKHI_PROFILE,
        records.GUJARATI_PROFILE,
        records.ODIA_PROFILE,
        records.TAMIL_PROFILE,
        records.TELUGU_PROFILE,
        records.KANNADA_PROFILE,
        records.MALAYALAM_PROFILE,
        records.SINHALA_PROFILE,
        records.THAI_PROFILE,
        records.LAO_PROFILE,
        records.TIBETAN_PROFILE,
        records.HANGUL_STORAGE_PROFILE,
    ):
        return (*LATIN_PROFILES, "rtl")
    return LATIN_PROFILES


def character_input(profile: str, *, rebuild=None) -> CharacterInput:
    """Bind the join and all engines to one read of the same profile manifests."""
    import collate
    import idna
    import normalize
    import security

    admitted = {name: _profile(None, name) for name in sources_for(profile)}
    if rebuild is not None:
        # The optional adapter must reproduce all source bytes, including untouched fields.
        raw, files = admitted["characters"]
        original = files["UnicodeData.txt"]
        rebuilt = rebuild(original)
        if rebuilt != original:
            raise ValueError("rebuilt UnicodeData differs from the pinned source")
        admitted["characters"] = raw, {**files, "UnicodeData.txt": rebuilt}
    rows, props, case, script_index, flags = _join(admitted, profile)
    characters = admitted["characters"][1]
    normalizer = normalize.from_sources(
        normalize.parse(admitted["normalization"][1]), characters, case
    )
    engine = collate.from_sources(admitted["collation"][1], normalizer, props, characters)
    identifiers = security.from_sources(
        admitted["security"][1], normalizer, flags, script_index, characters
    )
    domains = idna.from_sources(admitted["idna"][1], normalizer, characters)
    if "rtl" in admitted:
        import rtl

        display = rtl.parse(admitted["rtl"][1], domains.joining, characters)
        identifiers = replace(identifiers, display=display)
    return CharacterInput(
        rows,
        tuple(raw for raw, _ in admitted.values()),
        characters["LICENSE"],
        engine,
        identifiers,
        domains,
        profile,
    )


def latin_records() -> tuple[records.CharacterRecord, ...]:
    return _join({name: _profile(None, name) for name in BASE_PROFILES})[0]


def verified(root: Path | None = None, profile: str = "blocks") -> tuple[bytes, dict[str, bytes]]:
    """Return the very bytes we verified. Never reopen the source for parsing."""
    raw, files = _profile(root, profile)
    if profile == "characters":
        ucd.validate(files)
    elif profile == "aliases":
        aliases.parse(files)
    elif profile == "scripts":
        scripts.parse(files, alias_index())
    elif profile == "core":
        core.parse(files, alias_index())
    elif profile == "proplist":
        proplist.parse(files, alias_index())
    elif profile == "case":
        casing.parse(files, verified(profile="characters")[1])
    elif profile == "normalization":
        import normalize

        normalize.parse(files)
    elif profile == "collation":
        import collate

        collate.validate(files)
    elif profile == "security":
        import security

        security.parse(files)
    elif profile == "idna":
        import idna

        idna.parse(files)
    elif profile == "segment":
        import segment

        segment.parse(files)
    return raw, files


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        raise ValueError("redirect from pinned source")


def download(name: str, pin: dict, source: Source) -> bytes:
    opener = urllib.request.build_opener(NoRedirect)
    for attempt in range(3):
        try:
            with opener.open(pin["url"], timeout=15) as response:
                if response.status != 200 or response.url != pin["url"]:
                    raise ValueError(f"{name}: unexpected response")
                return checked(name, response.read(pin["bytes"] + 1), pin, source)
        except (OSError, http.client.HTTPException) as exc:
            if attempt == 2:
                raise ValueError(f"{name}: download failed") from exc
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


def short_members(data: bytes, manifest: dict) -> dict[str, bytes]:
    """Verify the archive before opening it. Read only the two bounded members in memory."""
    checked(ARCHIVE, data, manifest["archive"], TEST_ARCHIVE)
    members = {}
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            for name in SHORT:
                source = PROFILES["collation"][name]
                path = source.url.split("#")[1]
                pin = manifest["files"][name]
                if (
                    archive.namelist().count(path) != 1
                    or archive.getinfo(path).file_size != pin["bytes"]
                ):
                    raise ValueError(f"{path}: expected one member of the pinned size")
                with archive.open(path) as stream:
                    members[name] = checked(name, stream.read(pin["bytes"] + 1), pin, source)
    except (zipfile.BadZipFile, RuntimeError, EOFError) as exc:
        raise ValueError(f"{ARCHIVE}: invalid archive") from exc
    return members


def reproduce(destination: Path, profile: str = "blocks") -> None:
    """Re-fetch all pins. Publish the complete verified directory or nothing."""
    if destination.exists() or destination.is_symlink():
        raise ValueError("use a new destination; refusing to overwrite existing data")
    if profile not in PROFILES:
        raise ValueError("unknown Unicode component")
    # The empty toolkit carries source identities, never the source payloads.
    local_pin = TRAINING / "pins" / f"{profile}.json"
    raw = read(local_pin if local_pin.is_file() else ROOTS[profile] / MANIFEST, MAX_BYTES)
    manifest = _manifest(raw, profile)
    entries = manifest["files"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        stage = Path(temp) / VERSION
        stage.mkdir()
        (stage / MANIFEST).write_bytes(raw)
        members = {}
        if profile == "collation":
            data = download(ARCHIVE, manifest["archive"], TEST_ARCHIVE)
            members = short_members(data, manifest)
        for name, pin in entries.items():
            data = (
                members[name] if name in members else download(name, pin, PROFILES[profile][name])
            )
            if name in PARTITIONS:
                _, limit = PARTITIONS[name]
                lines = data.splitlines(keepends=True)
                for i, part in enumerate(parts(name)):
                    (stage / part).write_bytes(b"".join(lines[i * limit : (i + 1) * limit]))
            else:
                (stage / name).write_bytes(data)
        verified(stage, profile)
        stage.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILES, default="blocks")
    parser.add_argument("--fetch", type=Path, metavar="NEW_DIR", help="opt in to network access")
    args = parser.parse_args()
    try:
        if args.fetch is not None:
            reproduce(args.fetch, args.profile)
        else:
            verified(profile=args.profile)
    except (OSError, ValueError) as error:
        sys.exit(f"Unicode sources: FAILED\n  - pins: {error}")
    label = "" if args.profile == "blocks" else f" {args.profile}"
    print(f"Unicode {VERSION}{label} sources: PASS ({len(PROFILES[args.profile])} pins)")

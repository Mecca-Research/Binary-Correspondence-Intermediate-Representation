#!/usr/bin/env python3
"""UC-1a. Check the offline sources, or reproduce them into a fresh directory."""

from __future__ import annotations

import argparse
import hashlib
import http.client
import re
import sys
import tempfile
import time
import urllib.request
from datetime import date
from pathlib import Path

TRAINING = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TRAINING.parent))
from bcir._artifact_json import strict_json_loads

VERSION = "17.0.0"
LICENSE = "Unicode-3.0"
ROOT = TRAINING / "formats" / "unicode" / "ucd" / VERSION
MANIFEST = "PINS.json"
SOURCES = {
    "Blocks.txt": (
        f"https://www.unicode.org/Public/{VERSION}/ucd/Blocks.txt",
        f"# Blocks-{VERSION}.txt",
    ),
    "LICENSE": ("https://www.unicode.org/license.txt", "UNICODE LICENSE V3"),
}
MAX_BYTES = 32 * 1024


def read(path: Path, limit: int) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{path.name}: expected a regular file")
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit or b"\r" in data or not data.endswith(b"\n"):
        raise ValueError(f"{path.name}: size or LF violation")
    return data


def pins(raw: bytes) -> dict:
    doc = strict_json_loads(raw.decode("utf-8"), MANIFEST, max_bytes=MAX_BYTES, max_depth=3)
    fixed = {
        "schema": "bcir-training/unicode-pins/v1",
        "profile": "blocks",
        "license": LICENSE,
        "ucd_version": VERSION,
    }
    if (
        not isinstance(doc, dict)
        or set(doc) != {*fixed, "files", "pinned_on"}
        or any(doc[k] != value for k, value in fixed.items())
    ):
        raise ValueError("PINS.json: unexpected source contract")
    when = doc["pinned_on"]
    if not isinstance(when, str) or date.fromisoformat(when).isoformat() != when:
        raise ValueError("PINS.json: expected a calendar date")
    files = doc["files"]
    if not isinstance(files, dict) or set(files) != set(SOURCES) or not files:
        raise ValueError("PINS.json: expected exactly the blocks profile and its notice")
    for name, entry in files.items():
        if (
            not isinstance(entry, dict)
            or set(entry) != {"bytes", "url", "sha256"}
            or entry["url"] != SOURCES[name][0]
            or type(entry["bytes"]) is not int
            or not 0 < entry["bytes"] <= MAX_BYTES
            or not isinstance(entry["sha256"], str)
            or not re.fullmatch("[0-9a-f]{64}", entry["sha256"])
        ):
            raise ValueError(f"{name}: invalid source pin")
    return files


def checked(name: str, data: bytes, pin: dict) -> bytes:
    if len(data) != pin["bytes"] or hashlib.sha256(data).hexdigest() != pin["sha256"]:
        raise ValueError(f"{name}: length or SHA-256 mismatch")
    if not data.decode("utf-8").startswith(SOURCES[name][1] + "\n"):
        raise ValueError(f"{name}: wrong header")
    return data


def verified(root: Path = ROOT) -> tuple[bytes, dict[str, bytes]]:
    """Return the very bytes we verified. Never reopen the source for parsing."""
    if root.is_symlink():
        raise ValueError("source directory is a symlink")
    for path in root.iterdir():
        if path.name != MANIFEST and path.name not in SOURCES:
            raise ValueError(f"{path.name}: unpinned file")
    raw = read(root / MANIFEST, MAX_BYTES)
    files = {
        name: checked(name, read(root / name, pin["bytes"]), pin) for name, pin in pins(raw).items()
    }
    return raw, files


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        raise ValueError("redirect from pinned source")


def download(name: str, pin: dict) -> bytes:
    opener = urllib.request.build_opener(NoRedirect)
    for attempt in range(3):
        try:
            with opener.open(pin["url"], timeout=15) as response:
                if response.status != 200 or response.url != pin["url"]:
                    raise ValueError(f"{name}: unexpected response")
                return checked(name, response.read(pin["bytes"] + 1), pin)
        except (OSError, http.client.HTTPException) as exc:
            if attempt == 2:
                raise ValueError(f"{name}: download failed") from exc
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


def reproduce(destination: Path) -> None:
    """Re-fetch all pins. Publish the complete verified directory or nothing."""
    if destination.exists() or destination.is_symlink():
        raise ValueError("use a new destination; refusing to overwrite existing data")
    raw = read(ROOT / MANIFEST, MAX_BYTES)
    entries = pins(raw)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        stage = Path(temp) / VERSION
        stage.mkdir()
        (stage / MANIFEST).write_bytes(raw)
        for name, pin in entries.items():
            (stage / name).write_bytes(download(name, pin))
        verified(stage)
        stage.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", type=Path, metavar="NEW_DIR", help="opt in to network access")
    args = parser.parse_args()
    try:
        if args.fetch is not None:
            reproduce(args.fetch)
        else:
            verified()
    except (OSError, ValueError) as error:
        sys.exit(f"Unicode sources: FAILED\n  - pins: {error}")
    print(f"Unicode {VERSION} sources: PASS ({len(SOURCES)} pins)")

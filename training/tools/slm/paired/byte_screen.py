"""Separate from R0 recall. Matched next-byte screen on disjoint, pinned BCIR documents."""

from __future__ import annotations

import argparse
import hashlib
import random
import struct
import subprocess
from pathlib import Path

from paired import HERE, ORDER, check, run, save, sha

REVISION = "42f85f530cc5ca7519a5f61a165b6529fb6db014"
TEST = {
    "BCIR_UNICODE_DATABASE_SLM_ROADMAP.md",
    "BCIR_ASN1_X690_ABI.md",
    "BCIR_AI_SYSTEM_ROADMAP.md",
}
SKIP = {"BCIR_ORACLE_INVENTORY.md", "STATUS.md", "DEVELOPMENT_HISTORY.md"}


def write_set(path, windows):
    # Reuse the same RCL reader, 512 logits and optimizer. 4..259 encode all bytes.
    header = struct.pack("<8s8IQ16x", b"BCIRRCL1", 1, 512, len(windows), 256, 101, 0, 0, 0, 0)

    def ids(start):
        return b"".join(
            struct.pack("<256H", *(x + 4 for x in row[start : start + 256])) for row in windows
        )

    path.write_bytes(header + ids(0) + ids(1) + bytes(len(windows) * (256 + 4)))


def build(folder):
    names = subprocess.check_output(
        ["git", "ls-tree", "--full-tree", "--name-only", REVISION + ":docs"], cwd=HERE, text=True
    ).splitlines()
    seen = set()
    docs = {}
    splits = {}
    for split, total in (("test", 128), ("train", 1600)):
        windows = []
        for name in sorted(names):
            if not name.endswith(".md") or name in SKIP or (name in TEST) != (split == "test"):
                continue
            raw = subprocess.check_output(["git", "show", REVISION + ":docs/" + name], cwd=HERE)
            docs[name] = dict(split=split, sha256=hashlib.sha256(raw).hexdigest())
            for i in range(0, len(raw) - 256, 257):
                block = raw[i : i + 257]
                if block[1:] in seen:
                    continue
                seen.add(block[1:])
                windows.append(block)
        random.Random(461).shuffle(windows)
        check(len(windows) >= total, split)
        path = folder / ("bytes_" + split + ".rcl")
        write_set(path, windows[:total])
        splits[split] = dict(sha256=sha(path), windows=total)
    save(folder / "corpus.json", dict(revision=REVISION, documents=docs, splits=splits))


def screen(folder):
    build(folder)
    for tag in ORDER:
        seed, heads = tag.split("-")
        path = folder / ("byte-" + tag)
        path.mkdir()
        with (path / "fit.json").open("wb") as out:
            run(path, "../fit", heads, seed, 100, "../bytes_train.rcl", stdout=out)
        pin = sha(path / "final.bin")
        (path / "fit.sha256").write_text(pin + "  final.bin\n", encoding="ascii", newline="\n")
        with (path / "eval.jsonl").open("wb") as out:
            run(path, "../evaluate", "final.bin", "../bytes_test.rcl", stdout=out)
        check(pin == sha(path / "final.bin"), tag)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    screen(parser.parse_args().work)

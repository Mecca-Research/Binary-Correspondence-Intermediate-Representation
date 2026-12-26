"""Freeze one document split and one scalar-aligned BPE for every B1 arm."""

import hashlib
import json
import os
import re
import subprocess
import time
from collections import Counter
from pathlib import Path

import numpy as np
from native import D, ROOT, V, sha, write_json
from record_profile import GENERATION, RECORDS, UnicodeRecordInterface, learn, nfc_lf, records

REV = "1b2f645b82ce7d80688c19f99cac8663624c507a"
SPLIT_SEED = "bcir-r1-uc8b-v1"
FEATURE_SCALE = 0.006


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def feature_table(profile):
    """Six categorical fields and two 24-bit numeric codes, no trainable weights."""
    table = np.zeros((V, D), np.float32)
    for token, row in profile.features.items():
        codes = []
        for key in ("gc", "script", "block", "idna", "identifier", "shape"):
            value = (row["ccc"], row["scalars"]) if key == "shape" else row[key]
            codes.append(hashlib.sha256(f"{key}/{value}".encode()).digest()[:3])
        codes.extend(int(row[key]).to_bytes(3, "little") for key in ("uca", "confusable"))
        bits = np.unpackbits(np.frombuffer(b"".join(codes), np.uint8))
        table[token] = (2 * bits.astype(np.float32) - 1) * FEATURE_SCALE
    return table


def documents(rows):
    groups = {"research": [], "systems": []}
    for name in git("ls-tree", "-r", "--name-only", REV, "docs").decode().splitlines():
        if name.endswith(".md"):
            groups["research" if name.startswith("docs/research/") else "systems"].append(name)
    files = []
    for domain, names in groups.items():
        ordered = sorted(names, key=lambda name: digest((SPLIT_SEED + name).encode()))
        for i, name in enumerate(ordered):
            files.append(("test" if i < 6 else "dev" if i < 10 else "train", domain, name))
    # Handle duplicate paragraphs in train, development, test order. A retained
    # paragraph is removed everywhere else. Do not adapt train to future splits.
    seen = set()
    docs = []
    for split, domain, name in sorted(files, key=lambda x: ("train", "dev", "test").index(x[0])):
        raw = git("show", REV + ":" + name)
        normalized = nfc_lf(raw.decode("utf-8"))
        chunks = []
        duplicate = outside = 0
        for p in normalized.split("\n\n"):
            if not p.strip(" \n\t"):
                continue
            if any(ord(c) not in rows for c in p):
                outside += len(p.encode())
                continue
            key = digest(re.sub(rb"[ \t\n]+", b" ", p.encode()).strip())
            if key in seen:
                duplicate += len(p.encode())
                continue
            seen.add(key)
            chunks.append(p)
        text = "\n\n".join(chunks)
        # A single offline record is bounded by the byte-sequence interface.
        if len(text.encode()) > 1 << 20:
            raise ValueError(f"oversized document {name}")
        docs.append(
            dict(
                path=name,
                split=split,
                domain=domain,
                raw_sha256=digest(raw),
                raw_bytes=len(raw),
                normalized_bytes=len(normalized.encode()),
                nfc_changed=normalized.encode() != raw,
                dropped_duplicate_body_bytes=duplicate,
                dropped_outside_body_bytes=outside,
                bytes=len(text.encode()),
                sha256=digest(text.encode()),
                text=text,
            )
        )
    return docs


def prepare(out):
    start = time.perf_counter()
    rows = records(out.parent / "slm-uc")
    docs = documents(rows)
    before = time.perf_counter()
    bpe = learn((d["text"] for d in docs if d["split"] == "train"), rows, V)
    profile = UnicodeRecordInterface(bpe, rows)
    raw = profile.to_json()
    (out / "tokenizer.json").write_bytes(raw.encode())
    profile = UnicodeRecordInterface.from_json(raw, rows)
    fitted = time.perf_counter()
    lengths = np.zeros(V, np.uint16)
    nonascii = np.zeros(V, bool)
    valid = np.zeros(V, bool)
    for tok in profile.features:
        payload = profile.payload[tok]
        lengths[tok] = len(payload)
        nonascii[tok] = not payload.isascii()
        valid[tok] = nfc_lf(payload.decode()) == payload.decode()
    bins = {}
    locators = {}
    seen = set()
    rejected = 0
    for i, doc in enumerate(docs):
        text = doc.pop("text")
        ids = np.asarray(profile.encode(text.encode()), dtype=np.uint16)
        doc["tokens"] = len(ids)
        doc["tokens_sha256"] = digest(ids.tobytes())
        key = "train" if doc["split"] == "train" else doc["split"] + "_" + doc["domain"]
        data = bins.setdefault(key, [])
        spots = locators.setdefault(key, [])
        offsets = np.r_[0, np.cumsum(lengths[ids], dtype=np.int64)]
        if int(offsets[-1]) != doc["bytes"] or not valid[ids].all():
            raise ValueError("normalization round trip")
        for j in range(0, len(ids) - 256, 256):
            window = ids[j : j + 257]
            # Disallow even a repeated half-window on either target boundary.
            keys = [digest(window[k : k + 128].tobytes()) for k in (1, 129)]
            if seen.intersection(keys):
                rejected += 1
                continue
            seen.update(keys)
            data.append(window)
            spots.append([i, j, int(offsets[j]), int(offsets[j + 257])])
    encoded = time.perf_counter()
    arrays = dict(lengths=lengths, nonascii=nonascii, valid=valid)
    counts = {}
    rng = np.random.default_rng(7159)
    for name in sorted(bins):
        size = 8 if name.startswith("dev") else 32 if name.startswith("test") else len(bins[name])
        counts[name] = dict(available=len(bins[name]), selected=size)
        if len(bins[name]) < size or (name == "train" and size < 640):
            raise ValueError(f"not enough disjoint windows {name}: {len(bins[name])}")
        idx = rng.permutation(len(bins[name]))[:size]
        arrays[name] = np.stack(bins[name])[idx]
        arrays[name + "_origin"] = np.asarray(locators[name], dtype=np.int64)[idx]
    prep = time.perf_counter()
    table = feature_table(profile)
    freq = np.bincount(arrays["train"].ravel(), minlength=V)
    # Permute complete rows among similarly frequent tokens. Do not use test frequencies.
    tokens = sorted(profile.features, key=lambda t: (-freq[t], t))
    perm = np.arange(V)
    for i in range(0, len(tokens), 256):
        group = tokens[i : i + 256]
        perm[group] = rng.permutation(group)
    arrays.update(features=table, permutation=perm)
    elapsed = time.perf_counter()
    np.savez_compressed(out / "data.npz", **arrays)
    write_json(
        out / "data_manifest.json",
        dict(
            revision=REV,
            seed=SPLIT_SEED,
            documents=docs,
            generation=GENERATION,
            records=RECORDS,
            tokenizer_sha256=profile.digest,
            windows=counts,
            rejected_duplicate_windows=rejected,
            feature_scale=FEATURE_SCALE,
            visible_tokens=int(valid.sum()),
            shapes={k: list(v.shape) for k, v in arrays.items()},
            hashes={k: digest(v.tobytes()) for k, v in arrays.items()},
            archive_sha256=sha(out / "data.npz"),
            seconds=dict(
                read_and_normalize=before - start,
                fit_and_roundtrip=fitted - before,
                encode_and_window=encoded - fitted,
                select=prep - encoded,
                feature_materialization=elapsed - prep,
                write=time.perf_counter() - elapsed,
            ),
        ),
    )
    print(counts, Counter(d["split"] for d in docs), profile.digest, flush=True)


if __name__ == "__main__":
    prepare(Path(os.environ["OUT"]).resolve())

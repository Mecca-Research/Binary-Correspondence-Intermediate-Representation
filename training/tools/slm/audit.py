"""Source coverage and tokenization controls outside the model timing loop."""

import json
import os
from collections import Counter, defaultdict
from pathlib import Path

from native import ROOT, STUDY, sha, write_json
from prepare import REV, digest, git
from record_profile import UnicodeRecordInterface, nfc_lf, records
from train import SEEDS, checked_data
from bcir.hosted.training.bpe import _encode_by_rank


def coverage(profile, manifest):
    # Use the versioned script file, including code points with no Latin row.
    scripts = ROOT / "training/formats/unicode/ucd/scripts/17.0.0/Scripts.txt"
    index = {}
    for line in scripts.read_text(encoding="utf-8").splitlines():
        content = line.split("#")[0].strip()
        if content:
            points, name = map(str.strip, content.split(";"))
            endpoints = [int(p, 16) for p in points.split("..")]
            for cp in range(endpoints[0], endpoints[-1] + 1):
                index[cp] = name
    missing = defaultdict(Counter)
    per_doc = []
    for doc in manifest["documents"]:
        raw = git("show", REV + ":" + doc["path"])
        if digest(raw) != doc["raw_sha256"]:
            raise ValueError("source revision drift")
        text = nfc_lf(raw.decode())
        counts = Counter(ord(c) for c in text if ord(c) not in profile.rows)
        missing[doc["split"]].update(counts)
        per_doc.append(
            dict(
                path=doc["path"],
                split=doc["split"],
                scalars=len(text),
                outside_scalars=counts.total(),
                outside_utf8_bytes=sum(len(chr(c).encode()) * n for c, n in counts.items()),
                omitted_paragraph_body_bytes=doc["dropped_outside_body_bytes"],
                outside={f"U+{c:04X}": n for c, n in counts.most_common()},
            )
        )
    by_split = {}
    for split, counts in missing.items():
        names = Counter()
        for cp, count in counts.items():
            names[index.get(cp, "Unknown")] += count
        files = [d for d in per_doc if d["split"] == split]
        by_split[split] = dict(
            scalars=sum(d["scalars"] for d in files),
            outside_scalars=counts.total(),
            outside_utf8_bytes=sum(d["outside_utf8_bytes"] for d in files),
            by_script=dict(names.most_common()),
            outside={f"U+{c:04X}": n for c, n in counts.most_common()},
        )
    return dict(scripts_sha256=sha(scripts), documents=per_doc, by_split=by_split)


def tokenizer_control(modular, data, profile):
    results = modular / STUDY / "results"
    path = results / "bpe8192_tokenizer.json"
    if (
        sha(path)
        != json.loads((results / "data_manifest.json").read_bytes())["bpe"]["tokenizer_sha256"]
    ):
        raise ValueError("unverified archive")
    model = json.loads(path.read_bytes())["model"]
    ranks = {}
    pieces = {i: bytes([i]) for i in range(256)}
    for i, (a, b) in enumerate(model["merges"]):
        pair = (model["vocab"][a], model["vocab"][b])
        if model["vocab"][a + b] != 256 + i:
            raise ValueError("unexpected merge ID")
        ranks[pair] = (i, i + 256)
        pieces[i + 256] = pieces[pair[0]] + pieces[pair[1]]
    report = {}
    for name in ("research", "systems"):
        counts = Counter()
        for window in data["test_" + name]:
            # Kept targets only, excluding the one-token prompt of each window.
            text = profile.bpe.decode(window[1:].tolist())
            raw = text.encode()
            ids = _encode_by_rank(list(raw), ranks)
            if b"".join(pieces[i] for i in ids) != raw or nfc_lf(text) != text:
                raise ValueError("frozen tokenizer replay drift")
            offset = 0
            for tok in ids[:-1]:
                offset += len(pieces[tok])
                counts["archived_scalar_splits"] += int(raw[offset] & 192 == 128)
            counts.update(
                bytes=len(raw),
                scalars=len(text),
                archived_tokens=len(ids),
                record_tokens=len(window) - 1,
            )
        report[name] = dict(counts)
    return dict(archive_sha256=sha(path), profile_sha256=profile.digest, domains=report)


def exposure(out, data):
    """Count exact target ID exposure in each actual sampled training stream."""
    import numpy as np

    pooled = np.concatenate([data[k][:, 1:].ravel() for k in ("test_research", "test_systems")])
    stress = np.load(out / "stress.npz", allow_pickle=False)["windows"][:, 1:].ravel()
    mask = data["nonascii"]
    report = {}
    for seed in SEEDS:
        log = out / f"{seed}-plain" / "steps.jsonl"
        windows = [
            idx for line in log.read_bytes().splitlines() for idx in json.loads(line)["windows"]
        ]
        seen = data["train"][windows, 1:].ravel()
        counts = np.bincount(seen, minlength=len(mask))
        row = dict(
            total=len(seen),
            nonascii=int(mask[seen].sum()),
            unique_nonascii=len(np.unique(seen[mask[seen]])),
        )
        for name, tokens in (("pooled", pooled), ("stress", stress)):
            ids = tokens[mask[tokens]]
            row[name] = dict(
                total=len(ids),
                unique=len(np.unique(ids)),
                never_targeted=int((counts[ids] == 0).sum()),
                below_ten=int((counts[ids] < 10).sum()),
                counts_by_id={
                    str(i): dict(train_targets=int(counts[i]), test_targets=int((ids == i).sum()))
                    for i in np.unique(ids)
                },
            )
        report[seed] = row
    return report


if __name__ == "__main__":
    out = Path(os.environ["OUT"]).resolve()
    data = checked_data(out)
    profile = UnicodeRecordInterface.from_json(
        (out / "tokenizer.json").read_text(encoding="utf-8"), records(out.parent / "slm-uc")
    )
    report = coverage(profile, json.loads((out / "data_manifest.json").read_bytes()))
    write_json(out / "coverage.json", report)
    write_json(out / "exposure.json", exposure(out, data))
    write_json(
        out / "tokenizer_control.json",
        tokenizer_control(Path(os.environ["MODULAR"]), data, profile),
    )

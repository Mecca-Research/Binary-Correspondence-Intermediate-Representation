"""Repeat frozen Latin and Greek controls and measure Cyrillic and mixed-script transfer."""

from __future__ import annotations

import argparse
import os
import resource
import tempfile
from pathlib import Path

import torch
from bcir.hosted.training.stages import _module_digest
from slm import greek_transfer as gt, passage_study as passages, record_profile as rp, transfer as t
from unicode import cyrillic_notices, generation
from unicode.lookup_checks import require

GREEK_MANIFEST = "cbce381b493998e3ed61dbc48a41ec3d603b279b0d66716191a0ba7b543fc3c0"
PANELS = (*gt.LANGUAGES, "Cyrillic", "Mixed")
STAGES = (rp.LATIN, rp.GREEK, rp.CYRILLIC)


def check_archive(archive, pin=GREEK_MANIFEST):
    manifest = archive / "manifest.json"
    require(t.rag.digest(manifest.read_bytes()) == pin, "archive pin: " + archive.name)
    for name, expected in gt.read(manifest)["files"].items():
        raw = (archive / name).read_bytes()
        require(expected == dict(bytes=len(raw), sha256=t.rag.digest(raw)), name)


def compare_passages(old, new, *, same, technical):
    """Check even misses, denials, exact ranks and spans. Only clocks and bindings can move."""
    names = ["notices", "denials"]
    if technical:
        names.extend(("technical-3", "technical-16", "clarification"))
    compared = 0
    for name in names:
        path = name + ".json"
        before, after = gt.read(old / path), gt.read(new / path)
        require(before and len(before) == len(after), "passage count")
        for a, b in zip(before, after, strict=True):
            if name != "denials":
                require(min(a.pop("lookup_ns"), b.pop("lookup_ns")) > 0, "missing clock")
                require((a.pop("registry") == b.pop("registry")) == same, "registry binding")
            require((a.pop("envelope_sha256") == b.pop("envelope_sha256")) == same, "DER binding")
            require(a == b, "changed passage decision in " + path)
            compared += 1
    for capture in old.glob("*.txt"):
        require(capture.read_bytes() == (new / capture.name).read_bytes(), "capture drift")
    return compared


def prose(root, dest, repo, spec, archive, control):
    original = dest / "passages"
    passages.run(original, repo, generation=spec.generation)
    old = compare_passages(archive / "passages", original, same=spec == rp.GREEK, technical=True)
    notices = dest / "cyrillic"
    notices.mkdir()
    summary = passages.notices(
        root / "timetable",
        notices,
        spec.generation,
        cyrillic_notices.sample,
        cyrillic_notices.QUESTIONS,
        range(4),
    )
    passages.write(notices / "summary.json", summary)
    require(
        all(row["correct"] for row in gt.read(notices / "notices.json")), "Cyrillic passage drift"
    )
    for stats in summary["notices"].values():
        require(stats["changed_answers"] == 4, "missed timetable revision")
    total = len(gt.read(notices / "notices.json")) + summary["denied"]
    if spec != rp.LATIN:
        require(
            compare_passages(control / "cyrillic", notices, same=False, technical=False) == total,
            "timetable probe count",
        )
    return dict(archived=old, timetable=total)


def check_control(archive, spec, dest, receipt):
    prior = archive / "transfer" / spec.profile
    for name in ("scalar.json", "features.safetensors", "categories.q8.json"):
        require((prior / name).read_bytes() == (dest / name).read_bytes(), "control " + name)
    original = gt.read(archive / "transfer/transfer.json")[spec.profile]
    for key, value in original["projected"].items():
        require(receipt["projected"][key] == value, "projection changed: " + key)
    return gt.compare(prior, dest, control=True)


def catalog(root, out, spec, panels, scripts):
    db = root / "uc"
    snap = generation.publish(db, profile=spec.profile)
    require(snap.digest == spec.generation, "wrong generation")
    rows = rp.records(db, spec.generation)
    dest = out / spec.profile / "transfer"
    dest.mkdir(parents=True)
    receipt = gt.catalog(db, snap, rows, dest, languages=panels, scripts=scripts)
    catalog = receipt["catalog"]
    ids = [i for i, r in enumerate(rows.values()) if r["script"] == "Cyrl"]
    payload = snap.catalog.fetch(ids)
    selected = sum(len((rp.wire.canonical_json(r) + "\n").encode()) for r in payload.values())
    catalog.update(
        cyrillic_rows=len(ids),
        cyrillic_jsonl_bytes=selected,
        remaining_der_rows=(-len(rows)) % rp.der.MAX_RECORDS,
        remaining_der_bytes=(rp.der.MAX_SHARDED_BYTES if spec == rp.HANGUL else rp.der.MAX_BYTES)
        - catalog["der_bytes"],
    )
    require(len(ids) == (0 if spec in (rp.LATIN, rp.GREEK) else 504), "script admission")
    return dest, receipt, rows


def evaluate(root, out, reader, spec, archive, *, panels=PANELS, scripts=("Grek", "Cyrl")):
    dest, receipt, rows = catalog(root, out, spec, panels, scripts)
    for lang in panels:
        receipt[lang] = t.run(
            root / spec.profile / lang, dest, lang, reader, rows, generation=spec.generation
        )
    if spec in (rp.LATIN, rp.GREEK):
        receipt["archive_replay"] = check_control(archive, spec, dest, receipt)
    if spec != rp.LATIN:
        receipt["paired_replay"] = gt.compare(
            out / rp.LATIN.profile / "transfer", dest, control=False, languages=panels
        )
    return receipt


def run(studies, out, repo):
    torch.set_num_threads(1)
    archive = studies / "bcir-uc9-greek-transfer"
    check_archive(archive)
    reader = gt.verified_reader(studies / "bcir-offline-rag-slm67")
    out.mkdir(parents=True, exist_ok=False)
    result = dict(weights=gt.WEIGHTS, original_manifest=gt.MANIFEST, greek_manifest=GREEK_MANIFEST)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for index, spec in enumerate(STAGES):
            tag = spec.profile
            print("Running", tag, flush=True)
            report = evaluate(root, out, reader, spec, archive)
            report["probes"] = prose(
                root / tag, out / tag, repo, spec, archive, out / rp.LATIN.profile
            )
            result[tag] = report
            features = report["record_features"]["fields"]
            for lang, minimum in zip(PANELS, (0, 1, 2, 2), strict=True):
                item = features[lang]
                require(item["supported"] == (16 if index >= minimum else 0), lang + " coverage")
                control = result[rp.LATIN.profile]["record_features"]["fields"][lang]
                require(item["segmentation"] == control["segmentation"], "boundary drift")
                print(
                    lang,
                    item["supported"],
                    {k: report[lang]["arms"][k]["verified"]["switched"] for k in t.rag.MODES},
                    flush=True,
                )
        for spec in STAGES:
            require(len(rp.records(root / "uc", spec.generation)) == spec.count, "lost generation")
        require(_module_digest(reader) == gt.WEIGHTS, "reader changed")
    result["mkl_cbwr"] = os.environ.get("MKL_CBWR")
    result["process_maxrss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    t.save(out / "summary.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("studies", type=Path, help="Modular-AI/BCIR Model Training")
    parser.add_argument("out", type=Path)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[3])
    args = parser.parse_args()
    run(args.studies, args.out, args.repo)

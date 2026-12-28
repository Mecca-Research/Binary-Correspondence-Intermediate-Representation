"""Repeat the three archived controls before Armenian and Georgian, keeping the reader frozen."""

from __future__ import annotations

import argparse
import os
import resource
import tempfile
from pathlib import Path

import torch
from bcir.hosted.training.stages import _module_digest
from slm import cyrillic_transfer as ct, greek_transfer as gt, passage_study as passages
from slm import record_profile as rp, transfer as t
from unicode import armenian_georgian_notices as notices
from unicode.lookup_checks import require

CYRILLIC_MANIFEST = "af8c63ecc8469f335ad59f091a391a254000a34e1618727a8d6adab313d32c20"
STAGES = (*ct.STAGES, rp.ARMENIAN, rp.GEORGIAN)
PANELS = (*ct.PANELS, "Armenian", "Georgian", "Lookalikes")
SCRIPTS = ("Grek", "Cyrl", "Armn", "Geor")


def compare_control(archive, dest, receipt):
    """Compare all prior panels at their original generation, including DER bindings."""
    tag = dest.name
    prior = archive / tag
    for name in ("scalar.json", "features.safetensors", "categories.q8.json"):
        require(
            (prior / "transfer" / name).read_bytes() == (dest / "transfer" / name).read_bytes(),
            name,
        )
    for key, value in gt.read(archive / "summary.json")[tag]["projected"].items():
        require(receipt["projected"][key] == value, "projection drift: " + key)
    transfer = gt.compare(prior / "transfer", dest / "transfer", control=True, languages=ct.PANELS)
    total = sum(row["compared"] for row in transfer.values())
    for folder in ("passages", "cyrillic"):
        total += ct.compare_passages(
            prior / folder, dest / folder, same=True, technical=folder == "passages"
        )
    require(total == 2320, "incomplete Cyrillic control")
    return total


def extra_notices(root, dest, spec, baseline, *, panels=notices.PANELS):
    probes = {}
    for _, sample, questions in panels:
        name = sample.__name__
        target = dest / name
        target.mkdir()
        stats = passages.notices(root / name, target, spec.generation, sample, questions, range(4))
        passages.write(target / "summary.json", stats)
        rows = gt.read(target / "notices.json")
        require(
            len(rows) == 90 and stats["denied"] == 75 and all(r["correct"] for r in rows),
            name + " passage drift",
        )
        for arm in stats["notices"].values():
            require(arm["changed_answers"] == 4, name + " stale notice")
        probes[name] = len(rows) + stats["denied"]
        if spec != rp.LATIN:
            require(
                ct.compare_passages(baseline / name, target, same=False, technical=False)
                == probes[name],
                name + " comparison",
            )
    return probes


def run(studies, out, repo):
    torch.set_num_threads(1)
    greek = studies / "bcir-uc9-greek-transfer"
    cyrillic = studies / "bcir-uc9-cyrillic"
    ct.check_archive(greek)
    ct.check_archive(cyrillic, CYRILLIC_MANIFEST)
    reader = gt.verified_reader(studies / "bcir-offline-rag-slm67")
    out.mkdir(parents=True, exist_ok=False)
    report = dict(
        weights=gt.WEIGHTS,
        original_manifest=gt.MANIFEST,
        greek_manifest=ct.GREEK_MANIFEST,
        cyrillic_manifest=CYRILLIC_MANIFEST,
        mkl_cbwr=os.environ.get("MKL_CBWR"),
    )
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for index, spec in enumerate(STAGES):
            tag = spec.profile
            print("Running", tag, flush=True)
            receipt = ct.evaluate(root, out, reader, spec, greek, panels=PANELS, scripts=SCRIPTS)
            dest = out / tag
            baseline = out / rp.LATIN.profile
            probes = ct.prose(root / tag, dest, repo, spec, greek, baseline)
            probes.update(extra_notices(root / tag, dest, spec, baseline))
            receipt["probes"] = probes
            if spec in ct.STAGES:
                receipt["cyrillic_control"] = compare_control(cyrillic / "results", dest, receipt)
            report[tag] = receipt
            for lang, first in zip(PANELS, (0, 1, 2, 2, 3, 4, 4), strict=True):
                data = receipt["record_features"]["fields"][lang]
                require(
                    data["queries"] == 16 and data["supported"] == (16 if index >= first else 0),
                    lang + " coverage",
                )
                old = report[rp.LATIN.profile]["record_features"]["fields"][lang]
                require(data["segmentation"] == old["segmentation"], "segmentation drift")
                print(
                    lang,
                    data["supported"],
                    {k: receipt[lang]["arms"][k]["verified"]["switched"] for k in t.rag.MODES},
                    flush=True,
                )
            for script, first in (("armenian", 3), ("georgian", 4)):
                require(
                    len(receipt["projected"][script + "_top"]) == (10 if index >= first else 0),
                    script + " Q15 filter",
                )
        for spec in STAGES:
            require(len(rp.records(root / "uc", spec.generation)) == spec.count, "lost generation")
        require(_module_digest(reader) == gt.WEIGHTS, "reader changed")
    report["process_maxrss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    t.save(out / "summary.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("studies", type=Path, help="Modular-AI/BCIR Model Training")
    parser.add_argument("out", type=Path)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[3])
    args = parser.parse_args()
    run(args.studies, args.out, args.repo)

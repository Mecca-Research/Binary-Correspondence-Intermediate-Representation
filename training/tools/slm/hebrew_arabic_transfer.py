"""Replay the frozen RTL study through Arabic, optionally extending it through Syriac."""

from __future__ import annotations

import argparse
import os
import resource
import tempfile
from pathlib import Path

import torch
from bcir.hosted.training.stages import _module_digest
from slm import armenian_georgian_transfer as ag, cyrillic_transfer as ct, greek_transfer as gt
from slm import record_profile as rp, transfer as t
from unicode import hebrew_arabic_notices as notices, syriac_notices
from unicode.lookup_checks import require

PREVIOUS = "63fa00e7e2053f88187bd898a75c3e342c02e98e69c952056fd97e01a2bae039"
ARABIC_MANIFEST = "f1808cbb37d8b52402418165870f846a74864f752764c75146e65a1f6e226635"
STAGES = (*ag.STAGES, rp.HEBREW, rp.ARABIC)
PANELS = (*ag.PANELS, "Hebrew", "Arabic", "Bidirectional")
SCRIPTS = (*ag.SCRIPTS, "Hebr", "Arab")


def compare_control(archive, dest, receipt, *, panels, folders, expected):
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
    transfer = gt.compare(prior / "transfer", dest / "transfer", control=True, languages=panels)
    total = sum(row["compared"] for row in transfer.values())
    for capture in (prior / "transfer").glob("*.tsv"):
        require(
            capture.read_bytes() == (dest / "transfer" / capture.name).read_bytes(), capture.name
        )
    for folder in folders:
        total += ct.compare_passages(
            prior / folder, dest / folder, same=True, technical=folder == "passages"
        )
    require(total == expected, "incomplete archived control: " + tag)
    return total


def run(studies, out, repo, *, syriac=False):
    stages = (*STAGES, rp.SYRIAC) if syriac else STAGES
    panels = (*PANELS, "Syriac") if syriac else PANELS
    scripts = (*SCRIPTS, "Syrc") if syriac else SCRIPTS
    first_profile = (0, 1, 2, 2, 3, 4, 4, 5, 6, 6) + ((7,) if syriac else ())
    rtl_filters = (("hebrew", 5), ("arabic", 6)) + ((("syriac", 7),) if syriac else ())
    folders = ("passages", "cyrillic", "armenian", "georgian")
    torch.set_num_threads(1)
    greek = studies / "bcir-uc9-greek-transfer"
    cyrillic = studies / "bcir-uc9-cyrillic"
    ct.check_archive(greek)
    ct.check_archive(cyrillic, ag.CYRILLIC_MANIFEST)
    previous = studies / "bcir-uc9-armenian-georgian"
    ct.check_archive(previous, PREVIOUS)
    if syriac:
        arabic = studies / "bcir-uc9-hebrew-arabic"
        ct.check_archive(arabic, ARABIC_MANIFEST)
    reader = gt.verified_reader(studies / "bcir-offline-rag-slm67")
    out.mkdir(parents=True, exist_ok=False)
    report = dict(
        weights=gt.WEIGHTS,
        original_manifest=gt.MANIFEST,
        greek_manifest=ct.GREEK_MANIFEST,
        cyrillic_manifest=ag.CYRILLIC_MANIFEST,
        georgian_manifest=PREVIOUS,
        mkl_cbwr=os.environ.get("MKL_CBWR"),
    )
    if syriac:
        report["arabic_manifest"] = ARABIC_MANIFEST
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for index, spec in enumerate(stages):
            tag = spec.profile
            print("Running", tag, flush=True)
            receipt = ct.evaluate(root, out, reader, spec, greek, panels=panels, scripts=scripts)
            dest = out / tag
            baseline = out / rp.LATIN.profile
            probes = ct.prose(root / tag, dest, repo, spec, greek, baseline)
            probes.update(ag.extra_notices(root / tag, dest, spec, baseline))
            probes.update(ag.extra_notices(root / tag, dest, spec, baseline, panels=notices.PANELS))
            if syriac:
                probes.update(
                    ag.extra_notices(root / tag, dest, spec, baseline, panels=syriac_notices.PANELS)
                )
                if spec in STAGES:
                    receipt["arabic_control"] = compare_control(
                        arabic / "results",
                        dest,
                        receipt,
                        panels=PANELS,
                        folders=(*folders, "hebrew", "arabic"),
                        expected=5764,
                    )
            receipt["probes"] = probes
            if spec in ag.STAGES:
                receipt["georgian_control"] = compare_control(
                    previous / "results",
                    dest,
                    receipt,
                    panels=ag.PANELS,
                    folders=folders,
                    expected=4042,
                )
            report[tag] = receipt
            for lang, first in zip(panels, first_profile, strict=True):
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
            for script, first in rtl_filters:
                require(
                    len(receipt["projected"][script + "_top"]) == (10 if index >= first else 0),
                    script + " Q15 filter",
                )
        for spec in stages:
            require(len(rp.records(root / "uc", spec.generation)) == spec.count, "lost generation")
        require(_module_digest(reader) == gt.WEIGHTS, "reader changed")
    report["process_maxrss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    t.save(out / "summary.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("studies", type=Path, help="Modular-AI/BCIR Model Training")
    parser.add_argument("out", type=Path)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument(
        "--syriac", action="store_true", help="compare all seven controls and add Syriac"
    )
    args = parser.parse_args()
    run(args.studies, args.out, args.repo, syriac=args.syriac)

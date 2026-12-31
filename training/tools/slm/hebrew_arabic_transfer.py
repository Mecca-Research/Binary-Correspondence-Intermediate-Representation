"""Replay frozen catalog controls through the selected UC-9 script."""

from __future__ import annotations

import argparse
import json
import os
import resource
import tempfile
from pathlib import Path

import torch
from bcir.hosted.training.stages import _module_digest
from slm import armenian_georgian_transfer as ag, cyrillic_transfer as ct, greek_transfer as gt
from slm import record_profile as rp, transfer as t
from unicode import (
    bengali_notices,
    devanagari_notices,
    gujarati_notices,
    gurmukhi_notices,
    hebrew_arabic_notices as notices,
    nko_notices,
    odia_notices,
    tamil_notices,
    telugu_notices,
    kannada_notices,
    malayalam_notices,
    sinhala_notices,
    thai_notices,
    lao_notices,
    tibetan_notices,
    hangul_notices,
    syriac_notices,
    thaana_notices,
)
from unicode.lookup_checks import require

PREVIOUS = "63fa00e7e2053f88187bd898a75c3e342c02e98e69c952056fd97e01a2bae039"
ARABIC_MANIFEST = "f1808cbb37d8b52402418165870f846a74864f752764c75146e65a1f6e226635"
SYRIAC_MANIFEST = "7e956a045a3a3cb01bde79927a744fa9ac3fa0405fd69e51250823f21e8bcb66"
THAANA_MANIFEST = "17e92345e692d8dea99ded2af7e4b34a7202fbb6ed4cc60b056e501b4bfaa6db"
NKO_MANIFEST = "eb9f905b67748209da5b6f653f4eb03e25de8b3917110340abbbd545e2080a88"
DEVANAGARI_MANIFEST = "d34571f94562dcaffd95591664a77ee7341bad57c2b8398823aad880d29073ed"
BENGALI_MANIFEST = "d12989a7d226e62dd2e928511ce59551c543ed9ada65d80f7c0e306f7341057d"
GURMUKHI_MANIFEST = "e54d45eee21f9a390b9456906c1b14c82529162a651f210621fc506327f4b57c"
GUJARATI_MANIFEST = "de0989010e757de236e0b3d4e943feeb3a4287af3b900bb93ea9e76157d35277"
ODIA_MANIFEST = "0307998793908a553403b93ff0419d29e98236b7506a3a86e3b1abbdee53b2d6"
TAMIL_MANIFEST = "2cbf404fb69fb5f674bd73a31b88dde3c9f568757e4cc548fd7e0cfd73156a58"
TELUGU_MANIFEST = "82646717ec5a7c5d61346809c1f98bcba29b8c09ba5acb6f3254119e113be6c2"
KANNADA_MANIFEST = "ba8e56147b9b52a01fd219fafb58a1ad240d2f68eedef81108e28d3cca273103"
MALAYALAM_MANIFEST = "b5b79402674d7277ab93f9fbb74c3f8a528ed43ecca8d93d02984bea7934f789"
SINHALA_MANIFEST = "ad721f3020e5193ba04a8c00a934af6207457e63343166b0990984ca928ac2e7"
THAI_MANIFEST = "639cef443386239cdb89752f7ee841f33f28128e6a5eccebb799f5fb70f50385"
LAO_MANIFEST = "56cfe0060df20439bdcd863df520e7424a450891490801b1b082263053b46670"
TIBETAN_MANIFEST = "84639214e263331e2d79782f9e0794bfd0585d5ccc1b44750cfdff6b3d1cb540"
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


def _extend(root, out, spec, reader, inputs, panels, scripts, folders, notices):
    """Carry forward authenticated observations only. Rebuild all feature and UCA bindings."""
    previous, manifest, summary = inputs
    tag = spec.profile
    prior = summary[tag]
    dest, receipt, rows = ct.catalog(root, out, spec, panels, scripts)
    require(prior["catalog"]["generation"] == spec.generation, "wrong control generation")
    # Copy only named, pinned files. Never link into or modify an earlier experiment.
    for name, entry in manifest.items():
        path = Path(name)
        if path.parts[:2] != ("results", tag):
            continue
        rel = path.relative_to(Path("results") / tag)
        if rel.parts[0] not in folders and not (
            rel.parts[0] == "transfer"
            and rel.name.endswith((".tsv", "-cases.json", "-denials.json"))
        ):
            continue
        raw = (previous / path).read_bytes()
        require(t.rag.digest(raw) == entry["sha256"], "changed control " + name)
        target = dest.parent / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
    for language in panels[:-1]:
        receipt[language] = prior[language]
        for revision in (0, 1):
            for capture in t.fixture(language, revision)[0]:
                path = dest / f"{language}-{revision}-{capture.source}.tsv"
                require(path.read_bytes() == capture.raw, "changed control capture")
    target = panels[-1]
    receipt[target] = t.run(
        root / tag / target, dest, target, reader, rows, generation=spec.generation
    )
    if "archive_replay" in prior:
        receipt["archive_replay"] = prior["archive_replay"]
    baseline = out / rp.LATIN.profile
    if spec != rp.LATIN:
        receipt["paired_replay"] = gt.compare(
            baseline / "transfer", dest, control=False, languages=panels
        )
    probes = prior["probes"].copy()
    probes.update(ag.extra_notices(root / tag, dest.parent, spec, baseline, panels=notices))
    return receipt, probes


def run(
    studies,
    out,
    repo,
    *,
    syriac=False,
    thaana=False,
    nko=False,
    devanagari=False,
    bengali=False,
    gurmukhi=False,
    gujarati=False,
    odia=False,
    tamil=False,
    telugu=False,
    kannada=False,
    malayalam=False,
    sinhala=False,
    thai=False,
    lao=False,
    tibetan=False,
    hangul=False,
    reuse_thai=False,
    reuse_lao=False,
    reuse_tibetan=False,
):
    # Each extension replays the complete study immediately preceding it.
    available = (
        (rp.SYRIAC, "Syriac", "Syrc", syriac_notices.PANELS),
        (rp.THAANA, "Thaana", "Thaa", thaana_notices.PANELS),
        (rp.NKO, "NKo", "Nkoo", nko_notices.PANELS),
        (rp.DEVANAGARI, "Devanagari", "Deva", devanagari_notices.PANELS),
        (rp.BENGALI, "Bengali", "Beng", bengali_notices.PANELS),
        (rp.GURMUKHI, "Gurmukhi", "Guru", gurmukhi_notices.PANELS),
        (rp.GUJARATI, "Gujarati", "Gujr", gujarati_notices.PANELS),
        (rp.ODIA, "Odia", "Orya", odia_notices.PANELS),
        (rp.TAMIL, "Tamil", "Taml", tamil_notices.PANELS),
        (rp.TELUGU, "Telugu", "Telu", telugu_notices.PANELS),
        (rp.KANNADA, "Kannada", "Knda", kannada_notices.PANELS),
        (rp.MALAYALAM, "Malayalam", "Mlym", malayalam_notices.PANELS),
        (rp.SINHALA, "Sinhala", "Sinh", sinhala_notices.PANELS),
        (rp.THAI, "Thai", "Thai", thai_notices.PANELS),
        (rp.LAO, "Lao", "Laoo", lao_notices.PANELS),
        (rp.TIBETAN, "Tibetan", "Tibt", tibetan_notices.PANELS),
        (rp.HANGUL, "Hangul", "Hang", hangul_notices.PANELS),
    )
    count = max(
        (
            i
            for i, enabled in enumerate(
                (
                    syriac,
                    thaana,
                    nko,
                    devanagari,
                    bengali,
                    gurmukhi,
                    gujarati,
                    odia,
                    tamil,
                    telugu,
                    kannada,
                    malayalam,
                    sinhala,
                    thai,
                    lao,
                    tibetan,
                    hangul,
                ),
                1,
            )
            if enabled
        ),
        default=0,
    )
    extensions = available[:count]
    stages = STAGES + tuple(ext[0] for ext in extensions)
    panels = PANELS + tuple(ext[1] for ext in extensions)
    scripts = SCRIPTS + tuple(ext[2] for ext in extensions)
    first_profile = (0, 1, 2, 2, 3, 4, 4, 5, 6, 6) + tuple(range(len(STAGES), len(stages)))
    script_filters = (("hebrew", 5), ("arabic", 6)) + tuple(
        (ext[1].lower(), i) for i, ext in enumerate(extensions, len(STAGES))
    )
    folders = ("passages", "cyrillic", "armenian", "georgian")
    torch.set_num_threads(1)
    greek = studies / "bcir-uc9-greek-transfer"
    cyrillic = studies / "bcir-uc9-cyrillic"
    ct.check_archive(greek)
    ct.check_archive(cyrillic, ag.CYRILLIC_MANIFEST)
    previous = studies / "bcir-uc9-armenian-georgian"
    ct.check_archive(previous, PREVIOUS)
    predecessors = (
        ("arabic", "bcir-uc9-hebrew-arabic", ARABIC_MANIFEST, 5764),
        ("syriac", "bcir-uc9-syriac", SYRIAC_MANIFEST, 6393),
        ("thaana", "bcir-uc9-thaana", THAANA_MANIFEST, 7022),
        ("nko", "bcir-uc9-nko", NKO_MANIFEST, 7651),
        ("devanagari", "bcir-uc9-devanagari", DEVANAGARI_MANIFEST, 8280),
        ("bengali", "bcir-uc9-bengali", BENGALI_MANIFEST, 8909),
        ("gurmukhi", "bcir-uc9-gurmukhi", GURMUKHI_MANIFEST, 9538),
        ("gujarati", "bcir-uc9-gujarati", GUJARATI_MANIFEST, 10167),
        ("odia", "bcir-uc9-odia", ODIA_MANIFEST, 10796),
        ("tamil", "bcir-uc9-tamil", TAMIL_MANIFEST, 11425),
        ("telugu", "bcir-uc9-telugu", TELUGU_MANIFEST, 12054),
        ("kannada", "bcir-uc9-kannada", KANNADA_MANIFEST, 12683),
        ("malayalam", "bcir-uc9-malayalam", MALAYALAM_MANIFEST, 13312),
        ("sinhala", "bcir-uc9-sinhala", SINHALA_MANIFEST, 13941),
        ("thai", "bcir-uc9-thai", THAI_MANIFEST, 14570),
        ("lao", "bcir-uc9-lao", LAO_MANIFEST, 15199),
        ("tibetan", "bcir-uc9-tibetan", TIBETAN_MANIFEST, 15828),
    )[:count]
    for _, folder, digest, _ in predecessors:
        ct.check_archive(studies / folder, digest)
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
    for name, _, digest, _ in predecessors:
        report[name + "_manifest"] = digest
    reuse = None
    if reuse_thai or reuse_lao or reuse_tibetan:
        require(sum((reuse_thai, reuse_lao, reuse_tibetan)) == 1, "choose one predecessor")
        if reuse_tibetan:
            require(hangul and stages[-1] == rp.HANGUL, "--reuse-tibetan requires --hangul")
        elif reuse_lao:
            require(tibetan and stages[-1] == rp.TIBETAN, "--reuse-lao requires --tibetan")
        else:
            require(lao and stages[-1] == rp.LAO, "--reuse-thai requires --lao")
        name, folder, pin, _ = predecessors[-1]
        predecessor = studies / folder
        # check_archive authenticated this inventory, including clocks, above.
        inventory = (predecessor / "manifest.json").read_bytes()
        require(t.rag.digest(inventory) == pin, "changed predecessor inventory")
        files = json.loads(inventory)["files"]
        raw = (predecessor / "results/summary.json").read_bytes()
        require(t.rag.digest(raw) == files["results/summary.json"]["sha256"], "control summary")
        reuse = predecessor, files, json.loads(raw)
        report[f"reused_{name}_profiles"] = [spec.profile for spec in stages[:-2]]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for index, spec in enumerate(stages):
            tag = spec.profile
            print("Running", tag, flush=True)
            dest = out / tag
            if reuse and spec not in stages[-2:]:
                previous_folders = (
                    *folders,
                    "hebrew",
                    "arabic",
                    *(e[1].lower() for e in extensions[:-1]),
                )
                receipt, probes = _extend(
                    root,
                    out,
                    spec,
                    reader,
                    reuse,
                    panels,
                    scripts,
                    previous_folders,
                    extensions[-1][3],
                )
            else:
                receipt = ct.evaluate(
                    root, out, reader, spec, greek, panels=panels, scripts=scripts
                )
                baseline = out / rp.LATIN.profile
                probes = ct.prose(root / tag, dest, repo, spec, greek, baseline)
                probes.update(ag.extra_notices(root / tag, dest, spec, baseline))
                probes.update(
                    ag.extra_notices(root / tag, dest, spec, baseline, panels=notices.PANELS)
                )
                for _, _, _, extra in extensions:
                    probes.update(ag.extra_notices(root / tag, dest, spec, baseline, panels=extra))
            for offset, (name, folder, _, expected) in enumerate(predecessors):
                if index >= len(STAGES) + offset:
                    continue
                prior_panels = panels[: len(PANELS) + offset]
                prior_notices = tuple(ext[1].lower() for ext in extensions[:offset])
                receipt[name + "_control"] = compare_control(
                    studies / folder / "results",
                    dest,
                    receipt,
                    panels=prior_panels,
                    folders=(*folders, "hebrew", "arabic", *prior_notices),
                    expected=expected,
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
            for script, first in script_filters:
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
    profile = parser.add_mutually_exclusive_group()
    profile.add_argument(
        "--syriac", action="store_true", help="compare all seven controls and add Syriac"
    )
    profile.add_argument(
        "--thaana", action="store_true", help="compare all eight controls and add Thaana"
    )
    profile.add_argument("--nko", action="store_true", help="compare all nine controls and add NKo")
    profile.add_argument(
        "--devanagari", action="store_true", help="compare all ten controls and add Devanagari"
    )
    profile.add_argument(
        "--bengali", action="store_true", help="compare all eleven controls and add Bengali"
    )
    profile.add_argument(
        "--gurmukhi", action="store_true", help="compare all twelve controls and add Gurmukhi"
    )
    profile.add_argument(
        "--gujarati", action="store_true", help="compare all thirteen controls and add Gujarati"
    )
    profile.add_argument(
        "--odia", action="store_true", help="compare all fourteen controls and add Odia"
    )
    profile.add_argument(
        "--tamil", action="store_true", help="compare all fifteen controls and add Tamil"
    )
    profile.add_argument(
        "--telugu", action="store_true", help="compare all sixteen controls and add Telugu"
    )
    profile.add_argument(
        "--kannada", action="store_true", help="compare all seventeen controls and add Kannada"
    )
    profile.add_argument(
        "--malayalam", action="store_true", help="compare all eighteen controls and add Malayalam"
    )
    profile.add_argument(
        "--sinhala", action="store_true", help="compare all nineteen controls and add Sinhala"
    )
    profile.add_argument(
        "--thai", action="store_true", help="compare all twenty controls and add Thai"
    )
    profile.add_argument(
        "--lao", action="store_true", help="compare all twenty-one controls and add Lao"
    )
    parser.add_argument(
        "--reuse-thai",
        action="store_true",
        help="reuse pinned non-Lao observations before Thai, rerun both latest profiles fully",
    )
    profile.add_argument(
        "--tibetan", action="store_true", help="compare all twenty-two controls and add Tibetan"
    )
    parser.add_argument(
        "--reuse-lao",
        action="store_true",
        help="reuse pinned non-Tibetan observations before Lao, rerun both latest profiles fully",
    )
    profile.add_argument(
        "--hangul", action="store_true", help="compare all 23 controls and add Hangul"
    )
    parser.add_argument(
        "--reuse-tibetan",
        action="store_true",
        help="reuse pinned older observations and rerun Tibetan and Hangul fully",
    )
    args = parser.parse_args()
    run(
        args.studies,
        args.out,
        args.repo,
        syriac=args.syriac,
        thaana=args.thaana,
        nko=args.nko,
        devanagari=args.devanagari,
        bengali=args.bengali,
        gurmukhi=args.gurmukhi,
        gujarati=args.gujarati,
        odia=args.odia,
        tamil=args.tamil,
        telugu=args.telugu,
        kannada=args.kannada,
        malayalam=args.malayalam,
        sinhala=args.sinhala,
        thai=args.thai,
        lao=args.lao,
        tibetan=args.tibetan,
        hangul=args.hangul,
        reuse_tibetan=args.reuse_tibetan,
        reuse_thai=args.reuse_thai,
        reuse_lao=args.reuse_lao,
    )

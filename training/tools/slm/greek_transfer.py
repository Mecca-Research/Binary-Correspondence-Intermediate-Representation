"""Repeat the archived offline experiment on both pinned generations with one frozen reader."""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
import tempfile
import time
from array import array
from dataclasses import replace
from pathlib import Path
from statistics import median

import torch
from safetensors.torch import save_file

from bcir.hosted.training.prealign import FeatureEmbedding
from bcir.hosted.training.stages import _module_digest
from bcir.hosted.training.unicode_segment import packaged
from slm import record_profile as rp, transfer as t
from slm.prealign_data import PRIMARY, TOKENIZER, primary_digest
from unicode import envelope, generation, repertoire_checks, lookup, query_projection as qp
from unicode.lookup_checks import require, refuse

MANIFEST = "21c9580abd8b27d844da046b0b4b71aebbdf5b2d1e2aa285f306dc58b06d3de4"
WEIGHTS = "2b8dc07f8862ebecd49e4c231fc14b7b9efe5b4f1c4a6431d4f20cb11a11c51f"
LANGUAGES = ("Latin", "Greek")
FIXTURES = Path(__file__).parent / "fixtures"


def read(path):
    return json.loads(path.read_bytes())


def verified_reader(archive):
    manifest = (archive / "manifest.json").read_bytes()
    require(t.rag.digest(manifest) == MANIFEST, "wrong baseline evidence inventory")
    for path, entry in json.loads(manifest)["files"].items():
        raw = (archive / path).read_bytes()
        require(entry == dict(sha256=t.rag.digest(raw), bytes=len(raw)), path)
    for lang in LANGUAGES:
        for epoch in (0, 1):
            for cap in t.fixture(lang, epoch)[0]:
                require(
                    (archive / f"{lang}-{epoch}-{cap.source}.tsv").read_bytes() == cap.raw,
                    "changed capture",
                )
    return t.load_reader(archive / "reader.json", WEIGHTS)


def projection(snap, rows, out, *, scripts=("Grek",)):
    """Rebuild the SLM-5 category space in current ID order, retaining the learned Q8 tensor."""
    control = read(FIXTURES / "categories-query.json")
    raw = (FIXTURES / "categories.q8.json").read_bytes()
    categories = ("Lu", "Ll", "Nd", "Po")
    codes = array("h")
    for row in rows.values():
        c = row["general_category"]
        codes.extend([32767 * int(c == k) for k in categories] if c in categories else [-16384] * 4)
    space = lookup.Space(
        "categories",
        ("uc8-category", "1", 4),
        tuple(snap.catalog.ids),
        snap.catalog.manifest["fingerprint"],
        snap.digest,
        codes.tobytes(),
        1024,
        control["projection"],
    )
    policy = control["policy"]
    old = qp.load(raw, replace(space, generation=rp.GENERATION), policy)
    if snap.digest != rp.GENERATION:
        refuse(qp.load, raw, space, policy)
    head = replace(old, generation=snap.digest)
    space = replace(space, projection_digest=head.digest)
    (out / "categories.q8.json").write_bytes(head.encode())
    head = qp.load(head.encode(), space, policy)
    index = lookup.Index(snap, (space,), snap.digest)
    req = qp.from_hidden(index, control["hidden"], policy, ((space.name, head),), 10)
    result, der = envelope.record(index, req)
    require(envelope.replay(der, index, req) == result, "category replay mismatch")
    vector = req.q[0][1].codes
    require(list(vector) == control["q15"], "projection drift")

    def exhaustive(eligible):
        distances = [
            (sum((a - b) ** 2 for a, b in zip(vector, codes[i * 4 : i * 4 + 4], strict=True)), i)
            for i in eligible
        ]
        return [(i, d) for d, i in sorted(distances)[:10]]

    require(list(result.matches) == exhaustive(range(len(rows))), "exhaustive projection mismatch")
    report = dict(
        head=head.digest,
        q15=list(vector),
        der=t.rag.digest(der),
        top=[space.ids[i] for i, _ in result.matches],
    )
    for script in scripts:
        name = {
            "Grek": "greek",
            "Cyrl": "cyrillic",
            "Armn": "armenian",
            "Geor": "georgian",
            "Hebr": "hebrew",
            "Arab": "arabic",
            "Syrc": "syriac",
            "Thaa": "thaana",
            "Nkoo": "nko",
            "Deva": "devanagari",
            "Beng": "bengali",
            "Guru": "gurmukhi",
            "Gujr": "gujarati",
            "Orya": "odia",
            "Taml": "tamil",
            "Telu": "telugu",
            "Knda": "kannada",
            "Mlym": "malayalam",
            "Sinh": "sinhala",
            "Thai": "thai",
            "Laoo": "lao",
            "Tibt": "tibetan",
            "Hang": "hangul",
        }[script]
        sub = replace(req, terms=("script=" + script,))
        selection, encoded = envelope.record(index, sub)
        require(envelope.replay(encoded, index, sub) == selection, "filtered replay mismatch")
        eligible = [i for i, r in enumerate(rows.values()) if r["script"] == script]
        require(list(selection.matches) == exhaustive(eligible), script + " projection drift")
        report[name + "_der"] = t.rag.digest(encoded)
        report[name + "_top"] = [space.ids[i] for i, _ in selection.matches]
    return report


def feature_tables(profile, out):
    """Bind categorical indices and primary bits to actual scalar IDs, without fitting weights."""
    fields = [profile.features.get(i) for i in range(profile.bpe.vocab_size)]
    pin = profile.spec.generation
    if pin == rp.GENERATION:
        require(
            (profile.digest, primary_digest(fields)) == (TOKENIZER, PRIMARY),
            "changed SLM-7 control",
        )
    with torch.random.fork_rng(devices=[]):
        adapter = FeatureEmbedding(32, fields, pin, profile.digest, tokenizer_generation=pin)
    ids = torch.arange(len(fields))
    with torch.no_grad():
        zeros = torch.zeros((len(fields), 32))
        adapter(ids, zeros, generation=pin, tokenizer=profile.digest)
    require(
        primary_digest(fields) == hashlib.sha256(adapter.primary.numpy().tobytes()).hexdigest(),
        "frozen bit projection differs",
    )
    for other in rp.REPERTOIRES:
        if pin != other.generation:
            refuse(adapter, ids, zeros, generation=other.generation, tokenizer=profile.digest)
    save_file(
        {
            "categories": adapter.categories,
            "primary": adapter.primary,
            "content_pin": adapter.content_pin,
        },
        out / "features.safetensors",
    )
    return dict(
        content_pin=bytes(adapter.content_pin.tolist()).hex(),
        primary=primary_digest(fields),
        mapped=len(profile.features),
    )


def coverage(rows, out, languages=LANGUAGES):
    prefix, _, _ = rp.alphabet(rows)
    profile = rp.UnicodeRecordInterface(rp.learn([], rows, 260 + len(prefix)), rows)
    (out / "scalar.json").write_text(profile.to_json(), encoding="utf-8", newline="\n")
    results = {}
    tables = feature_tables(profile, out)
    for lang in languages:
        questions = t.fixture(lang, 0)[1]
        counts = []
        missing = set()
        signature = hashlib.sha256()
        for subject, relation, _ in questions:
            ok = True
            for field in (subject, relation):
                raw = field.encode()
                segment = packaged()
                for kind in ("word", "grapheme"):
                    points = list(segment.utf8_boundaries([raw], kind=kind))
                    signature.update(json.dumps(points).encode())
                # The scalar interface requires every normalized input character.
                absent = set(map(ord, rp.nfc_lf(field))).difference(rows)
                if absent:
                    refuse(profile.encode, raw)
                    missing.update(absent)
                    ok = False
                else:
                    tokens = list(profile.aligned(raw))
                    require(
                        {s for _, _, spans, _ in tokens for s in spans}
                        == {s for spans in rp.raw_alignment(field) for s in spans},
                        "span coverage",
                    )
            counts.append(ok)
        results[lang] = dict(
            supported=sum(counts),
            queries=len(counts),
            missing=sorted(missing),
            segmentation=signature.hexdigest(),
        )
    return dict(
        tokenizer=profile.digest, vocabulary=profile.bpe.vocab_size, fields=results, tables=tables
    )


def catalog(root, snap, rows, out, *, languages=LANGUAGES, scripts=("Grek",)):
    samples = []
    for _ in range(3):
        start = time.perf_counter_ns()
        reopened = generation.open_generation(root, snap.generation_id, expected_digest=snap.digest)
        samples.append(time.perf_counter_ns() - start)
    stats = repertoire_checks.statistics(reopened.catalog)
    data = root / snap.generation_id / "data"
    # Bytes of JSONL selected by an exact script filter, excluding sidecars.
    ids = tuple(i for i, r in enumerate(rows.values()) if r["script"] == "Grek")
    selected = reopened.catalog.fetch(ids)
    lengths = [len((rp.wire.canonical_json(r) + "\n").encode()) for r in selected.values()]
    stats.update(
        generation=snap.digest,
        records=snap.records_sha256,
        ucd=snap.pins_sha256,
        der_bytes=(data / "records.der").stat().st_size,
        warm_open_ns=samples,
        median_open_ms=median(samples) / 1e6,
        greek_rows=len(lengths),
        mean_greek_jsonl_bytes=sum(lengths) / len(lengths),
        data_bytes=sum(p.stat().st_size for p in data.rglob("*") if p.is_file()),
    )
    return dict(
        catalog=stats,
        record_features=coverage(rows, out, languages),
        projected=projection(snap, rows, out, scripts=scripts),
    )


def compare(archive, out, control, languages=LANGUAGES):
    """All policy denials and question/answer records must match, including byte provenance."""
    report = {}
    for lang in languages:
        for kind, n in (("cases", 384), ("denials", 80)):
            name = f"{lang}-{kind}.json"
            old, new = read(archive / name), read(out / name)
            require(len(old) == len(new) == n, "incomplete transfer panel")
            changed = 0
            for a, b in zip(old, new, strict=True):
                if kind == "cases":
                    for field in ("retrieval_ns", "read_and_replay_ns"):
                        require(min(a.pop(field), b.pop(field)) > 0, "missing timing")
                    if not control:
                        require(a.pop("registry") != b.pop("registry"), "stale registry")
                if a.pop("envelope_sha256") != b.pop("envelope_sha256"):
                    changed += 1
                require(a == b, "non-timing transfer drift in " + name)
            require(changed == (0 if control else n), "incorrect envelope binding")
            report[name] = dict(compared=n, envelopes_changed=changed, semantic_changes=0)
    return report


def run(archive, out):
    torch.set_num_threads(1)
    model = verified_reader(archive)
    out.mkdir(parents=True, exist_ok=False)
    report = dict(weights=WEIGHTS, baseline_manifest=MANIFEST)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for spec in (rp.LATIN, rp.GREEK):
            tag = spec.profile
            dest = out / tag
            dest.mkdir()
            snap = generation.publish(root / "uc", profile=tag)
            require(snap.digest == spec.generation, "unexpected transfer generation")
            rows = rp.records(root / "uc", snap.digest)
            receipt = catalog(root / "uc", snap, rows, dest)
            for lang in LANGUAGES:
                receipt[lang] = t.run(
                    root / tag / lang, dest, lang, model, rows, generation=snap.digest
                )
            receipt["drift"] = compare(archive, dest, spec == rp.LATIN)
            report[tag] = receipt
            print(tag, receipt["record_features"], receipt["projected"]["greek_top"], flush=True)
        require(_module_digest(model) == WEIGHTS, "reader changed")
        for lang in LANGUAGES:
            a, b = [
                report[p.profile]["record_features"]["fields"][lang] for p in (rp.LATIN, rp.GREEK)
            ]
            require(
                a["segmentation"] == b["segmentation"] and b["supported"] == 16, "question drift"
            )
        require(
            generation.open_generation(root / "uc", rp.ID).digest == rp.GENERATION,
            "control overwritten",
        )
    report["process_maxrss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    t.save(out / "transfer.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.archive, args.out)

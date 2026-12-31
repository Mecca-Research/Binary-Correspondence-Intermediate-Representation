"""AIS-1 evidence for the UC-9 Malayalam, Sinhala, Thai, Lao, Tibetan and Hangul studies. Run with training/tools on PYTHONPATH.

Replay the four serving modes, not the synthetic adversarial controls.
Keep the original DER bytes and separate proposal evidence from release.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

import torch
from bcir.asn1.knowledge_epoch import Kind, KnowledgeEpoch, digest
from bcir.kbcir.knowledge import Binding, Publication
from bcir.kbcir.scope import ExecutionScope
from db import sources
from slm import greek_transfer as gt, record_profile as rp, transfer as t
from unicode import epoch_lookup as el, generation, offline_rag as rag
from unicode.lookup_checks import require


def _json(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def _open(out, epoch, program):
    out.mkdir()
    raw = epoch.encode()
    require(KnowledgeEpoch.decode(raw) == epoch, "knowledge epoch round trip")
    (out / "epoch.der").write_bytes(raw)
    # Record the semantic fields so an independent implementation can reproduce DER.
    t.save(out / "pins.json", json.loads(json.dumps(asdict(epoch), default=bytes.hex)))
    return Binding(epoch, ExecutionScope(P=program))


def _seal(binding, kind, raw, admission=None):
    proof = binding.seal(kind, raw, admission=admission)
    binding.verify(proof, kind, raw, admission=admission)
    return proof.hex()


def training(root, fits, out, baseline, tokenizer, spec=rp.MALAYALAM):
    """Bind the stage records and exact checkpoint file for each independent fit."""
    script = {
        rp.MALAYALAM: "Mlym",
        rp.SINHALA: "Sinh",
        rp.THAI: "Thai",
        rp.LAO: "Laoo",
        rp.TIBETAN: "Tibt",
        rp.HANGUL: "Hang",
    }[spec]
    snap = generation.publish(root, profile=spec.profile)
    require(snap.digest == spec.generation, "training generation")
    ref = el.catalog_ref(snap)
    for seed in (101, 202, 303):
        for arm in ("off", "shuffled", "true"):
            key = f"{seed}-{arm}-direct"
            stages = gt.read(fits / script / (key + ".json"))["ledger"]["records"]
            require(
                [s["stage"] for s in stages] == ["data", "tokenizer", "prealign"]
                and stages[0]["output_sha256"] == snap.digest
                and stages[1]["output_sha256"] == tokenizer.hex(),
                "training stages",
            )
            raw = (fits / script / (key + ".safetensors")).read_bytes()
            epoch = KnowledgeEpoch(
                ref.generation, (ref,), (), tokenizer, baseline, checkpoint=digest(raw)
            )
            dest = out / key
            binding = _open(dest, epoch, "prealign")
            proofs = [_seal(binding, Kind.STAGE, _json(item)) for item in stages]
            proofs.append(_seal(binding, Kind.CHECKPOINT, raw))
            binding.check_reads(map(bytes.fromhex, proofs))
            t.save(dest / "certificates.json", proofs)


def _serve(run, model, reader, row, admission, stream, samples):
    pair = tuple(map(rag.key, row["query"]))
    facts = reader.catalog.facts

    def choose(options):
        selected, scores = t.propose(model, pair, options, facts)
        proposal = None if selected is None else facts[selected].value
        support = next((i for i in options if facts[i].pair == pair), None)
        rank = None if support is None else options.index(support) + 1
        require(
            list(options) == row["rows"]
            and scores == row["scores"]
            and proposal == row["raw"]
            and rank == row["rank"],
            "changed inference",
        )
        return support

    def legacy():
        req, result, raw = reader._retrieve(pair, row["arm"], 3)
        support = choose(tuple(i for i, _ in result.matches))
        return reader._deliver(pair, req, raw, support), raw

    def bound():
        return run.ask(reader, pair, mode=row["arm"], k=3, choose=choose)

    # Alternate within every arm and swap order on the second revision.
    # Exclude archival serialization, capture ingestion and the diagnostic checks below.
    if samples is None:
        answer, receipt = bound()
    else:
        first = (row["case"] + row["epoch"]) % 2 == 0
        calls = (legacy, bound) if first else (bound, legacy)
        elapsed, outputs = {}, {}
        for call in calls:
            start = time.perf_counter_ns()
            outputs[call] = call()
            elapsed[call] = time.perf_counter_ns() - start
        answer, receipt = outputs[bound]
        require(outputs[legacy] == (answer, receipt.lookup_der), "paired serving drift")
        samples.append(
            dict(
                case=row["case"],
                arm=row["arm"],
                legacy_first=first,
                legacy_ns=elapsed[legacy],
                bound_ns=elapsed[bound],
            )
        )
    release = asdict(answer)
    require(all(row[key] == value for key, value in release.items()), "changed release")
    require(answer.envelope_sha256 == digest(receipt.lookup_der).hex(), "lookup identity")
    proposal = {
        k: row[k]
        for k in ("arm", "case", "epoch", "query", "rows", "scores", "raw", "envelope_sha256")
    }
    proof = receipt.certificate
    run.binding.verify(proof, Kind.LOOKUP, receipt.lookup_der, admission=admission)
    stream.write(receipt.lookup_der)
    return dict(
        length=len(receipt.lookup_der),
        lookup=proof.hex(),
        inference=_seal(run.binding, Kind.INFERENCE, _json(proposal), admission),
        action=_seal(run.binding, Kind.ACTION, _json(release), admission),
    )


def serving(root, model, spec, table, out, baseline, tokenizer, timings, language="Malayalam"):
    reg = sources.Registry(root)
    panel = gt.read(table / f"{language}-cases.json")
    previous = prior = None
    for revision in (0, 1):
        at = revision + 1
        caps, queries = t.fixture(language, revision)
        for cap in caps:
            require(
                cap.raw == (table / f"{language}-{revision}-{cap.source}.tsv").read_bytes(),
                "source capture",
            )
        pub = t.ingest(reg, caps, at, spec.generation, first=revision == 0)
        service = t.reader(reg, pub, lambda at=at: at)
        epoch = el.from_index(
            service.index,
            tokenizer=tokenizer,
            plan_baseline=baseline,
            checkpoint=bytes.fromhex(gt.WEIGHTS),
        )
        require(epoch.unicode.hex() == spec.generation, "wrong Unicode generation")
        folder = out / f"{spec.profile}-{revision}"
        binding = _open(folder, epoch, "bcir.offline-facts.v1")
        if previous is None:
            publication = Publication(epoch)
        else:
            publication.publish(previous, epoch)
        run = el.Execution(publication, binding)
        admission = reg.admit(service.catalog, org="team", user="sam", purpose="retrieve", at=at)
        t.save(folder / "admission.json", asdict(admission))
        pin = digest(_json(asdict(admission)))
        selected = [r for r in panel if r["epoch"] == revision and r["arm"] in rag.MODES]
        cases = [(i, m) for i in range(len(queries)) for m in rag.MODES]
        require([(r["case"], r["arm"]) for r in selected] == cases, "incomplete serving panel")
        proofs = []
        samples = timings.setdefault(folder.name, []) if timings is not None else None
        with (folder / "lookups.der").open("wb") as stream:
            for row in selected:
                require(
                    (*row["query"], row["gold"]) == tuple(queries[row["case"]])
                    and row["registry"] == admission.generation,
                    "wrong revision",
                )
                proofs.append(_serve(run, model, service, row, pin, stream, samples))
        t.save(folder / "certificates.json", proofs)
        current = bytes.fromhex(proofs[0]["lookup"])
        if previous is not None:
            try:
                binding.check_reads([prior, current])
            except ValueError:
                pass
            else:
                raise ValueError("mixed revisions admitted")
            binding.check_reads([prior, current], migration_from=previous)
        previous, prior = epoch, current


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("studies", "results", "fits", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--timings", type=Path, help="also time paired legacy and bound requests in a separate file"
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--sinhala", action="store_true")
    group.add_argument("--lao", action="store_true")
    group.add_argument("--tibetan", action="store_true")
    group.add_argument("--hangul", action="store_true")
    group.add_argument("--thai", action="store_true")
    args = parser.parse_args()
    if args.hangul:
        target, language = rp.HANGUL, "Hangul"
    elif args.tibetan:
        target, language = rp.TIBETAN, "Tibetan"
    elif args.lao:
        target, language = rp.LAO, "Lao"
    elif args.thai:
        target, language = rp.THAI, "Thai"
    elif args.sinhala:
        target, language = rp.SINHALA, "Sinhala"
    else:
        target, language = rp.MALAYALAM, "Malayalam"
    profiles = rp.REPERTOIRES[: rp.REPERTOIRES.index(target) + 1]
    timings = {} if args.timings else None
    torch.set_num_threads(1)
    model = gt.verified_reader(args.studies / "bcir-offline-rag-slm67")
    report = gt.read(args.results / "summary.json")
    require(report["weights"] == gt.WEIGHTS, "wrong reader")
    baseline = digest(el.BASELINE.read_bytes())
    args.out.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for spec in profiles:
            table = args.results / spec.profile / "transfer"
            tokenizer = digest((table / "scalar.json").read_bytes())
            record = report[spec.profile]
            require(
                record["catalog"]["generation"] == spec.generation
                and record["record_features"]["tokenizer"] == tokenizer.hex(),
                "wrong transfer inputs",
            )
            serving(
                root / spec.profile,
                model,
                spec,
                table,
                args.out,
                baseline,
                tokenizer,
                timings,
                language,
            )
            print("Bound", spec.profile, flush=True)
        training(root / "train", args.fits, args.out, baseline, tokenizer, target)
    if args.timings:
        t.save(args.timings, timings)
    print(f"Verified two revisions for {len(profiles)} profiles and nine training ledgers")


if __name__ == "__main__":
    main()

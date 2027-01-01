"""AIS-2. Reproduce the frozen baseline and serve Sinhala, Thai, Lao, Tibetan or Hangul under each AIS-1 lease."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from dataclasses import asdict

import torch
from slm import greek_transfer as gt

from bcir.asn1.knowledge_epoch import KnowledgeEpoch, digest
from bcir.kbcir.knowledge import Binding, Publication
from bcir.kbcir.scope import ExecutionScope
from db import sources
from slm import record_profile as rp, transfer
from unicode import epoch_lookup as el, offline_rag as rag, query_checks, query_program
from unicode.lookup_checks import require


def read(path):
    return json.loads(path.read_bytes())


def serving(root, spec, table, epochs, programs, timings, model, language="Sinhala"):
    registry = sources.Registry(root)
    panel = read(table / f"{language}-cases.json")
    rows = {}
    previous = None
    for revision in (0, 1):
        name = f"{spec.profile}-{revision}"
        folder = epochs / name
        epoch = KnowledgeEpoch.decode((folder / "epoch.der").read_bytes())
        require(
            epoch.checkpoint == bytes.fromhex(gt.WEIGHTS)
            and epoch.unicode.hex() == spec.generation
            and epoch.tokenizer == digest((table / "scalar.json").read_bytes())
            and epoch.plan_baseline == digest(el.BASELINE.read_bytes()),
            "incorrect query epoch",
        )
        if previous is None:
            publication = Publication(epoch)
        else:
            publication.publish(previous, epoch)
        previous = epoch
        binding = Binding(epoch, ExecutionScope(P="bcir.offline-facts.v1"))
        lease = el.Execution(publication, binding)
        at = revision + 1
        caps, _ = transfer.fixture(language, revision)
        published = transfer.ingest(registry, caps, at, spec.generation, first=revision == 0)
        reader = transfer.reader(registry, published, lambda at=at: at)
        cases = [r for r in panel if r["epoch"] == revision and r["arm"] in rag.MODES]
        require(
            [(r["case"], r["arm"]) for r in cases]
            == [(i, m) for i in range(16) for m in rag.MODES],
            "query panel incomplete",
        )
        proofs = read(folder / "certificates.json")
        samples = timings.setdefault(name, []) if timings is not None else None
        results = []
        with (folder / "lookups.der").open("rb") as stream:
            for row, proof in zip(cases, proofs, strict=True):
                with publication.read(binding):
                    pair = tuple(map(rag.key, row["query"]))
                    req, prior, raw = reader._retrieve(pair, row["arm"], 3)
                    receipt = el.Receipt(
                        stream.read(proof["length"]), bytes.fromhex(proof["lookup"])
                    )
                    lease._verify(reader.index, req, receipt)
                    require(
                        raw == receipt.lookup_der
                        and digest(raw).hex() == row["envelope_sha256"]
                        and [i for i, _ in prior.matches] == row["rows"],
                        "archived query mismatch",
                    )
                    result = query_program.run(
                        reader.index,
                        req,
                        epoch=epoch,
                        programs=programs,
                        timings=samples,
                        expected=prior,
                    )
                    lease._verify(reader.index, req, receipt)
                    # Run the frozen reader on the program's handles, then
                    # independently check the support and release with a live grant.
                    choices = [i for i, _ in result["matches"]]
                    facts = reader.catalog.facts
                    selected, scores = transfer.propose(model, pair, choices, facts)
                    proposal = None if selected is None else facts[selected].value
                    support = next((i for i in choices if facts[i].pair == pair), None)
                    release = asdict(reader._deliver(pair, req, raw, support))
                    require(
                        scores == row["scores"]
                        and proposal == row["raw"]
                        and all(row[k] == v for k, v in release.items()),
                        "program reader or release drift",
                    )
                    lease._match(reader.index)
                    result.update(
                        case=row["case"],
                        arm=row["arm"],
                        envelope=row["envelope_sha256"],
                        inference=query_program.fingerprint([scores, proposal, release]),
                    )
                    results.append(result)
            require(not stream.read(1), "trailing query data")
        rows[name] = results
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("studies", "results", "epochs", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--timings", type=Path)
    group = parser.add_mutually_exclusive_group()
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
    else:
        target, language = (rp.THAI, "Thai") if args.thai else (rp.SINHALA, "Sinhala")
    torch.set_num_threads(1)
    model = gt.verified_reader(args.studies / "bcir-offline-rag-slm67")
    programs = {}
    timings = {} if args.timings else None
    records = {}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        baseline = query_checks.audit(root / "baseline", programs)
        for spec in rp.REPERTOIRES[: rp.REPERTOIRES.index(target) + 1]:
            table = args.results / spec.profile / "transfer"
            records.update(
                serving(
                    root / spec.profile,
                    spec,
                    table,
                    args.epochs,
                    programs,
                    timings,
                    model,
                    language,
                )
            )
            print("Executed", spec.profile, flush=True)
    data = dict(
        schema="bcir.query-study.v1",
        plan_baseline=digest(el.BASELINE.read_bytes()).hex(),
        target="x86_avx2",
        programs=programs,
        baseline=baseline,
        serving=records,
    )
    args.out.write_text(
        json.dumps(data, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    if args.timings:
        transfer.save(args.timings, timings)
    print(
        f"Verified 984 baseline decisions, {sum(map(len, records.values()))} lookups and {len(programs)} certified programs"
    )


if __name__ == "__main__":
    main()

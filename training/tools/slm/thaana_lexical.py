"""Post-hoc Thaana diagnostic. Change only the lexical retrieval depth, keeping k=3 in the study."""

from __future__ import annotations

import argparse
import tempfile
from dataclasses import asdict
from pathlib import Path

import torch

from bcir.hosted.training.stages import _module_digest
from db import sources
from slm import greek_transfer as gt, record_profile as rp, transfer
from unicode import offline_rag as rag
from unicode.lookup_checks import require
from unicode.rag_checks import ingest, reader


def measure(model, service, captures, queries, epoch):
    facts = service.catalog.facts
    payloads = {cap.source: cap.raw for cap in captures}
    for case, (subject, relation, gold) in enumerate(queries):
        pair = rag.key(subject), rag.key(relation)
        for depth in (3, 4):
            request, result, raw = service._retrieve(pair, "lexical", depth)
            ranked = [i for i, _ in result.matches]
            # Restrict even the tie diagnostic to the admitted rows.
            vector = rag.encode("lexical", pair)
            tied = sorted(
                i for i in result.admission.rows if rag.encode("lexical", facts[i].pair) == vector
            )
            selected, scores = transfer.propose(model, pair, ranked, facts)
            predicted = None if selected is None else facts[selected].value
            exact = next((i for i in ranked if facts[i].pair == pair), None)
            answer = service._deliver(pair, request, raw, exact)
            if exact is None:
                require(answer.value is None and answer.citation is None, "uncited answer")
            else:
                c = answer.citation
                require(
                    c is not None
                    and answer.value == gold
                    and c.sha256 == rag.digest(payloads[c.source])
                    and payloads[c.source][c.begin : c.end] == gold.encode(),
                    "wrong source bytes",
                )
            yield dict(
                case=case,
                epoch=epoch,
                k=depth,
                rows=ranked,
                tied=tied,
                scores=scores,
                raw=predicted,
                **asdict(answer),
            )


def run(studies, out):
    torch.set_num_threads(1)
    model = gt.verified_reader(studies / "bcir-offline-rag-slm67")
    report = {}
    with tempfile.TemporaryDirectory() as tmp:
        for spec in (rp.LATIN, rp.THAANA):
            reg = sources.Registry(Path(tmp) / spec.profile)
            rows = []
            for epoch in (0, 1):
                caps, queries = transfer.fixture("Thaana", epoch)
                pub = ingest(reg, caps, epoch + 1, spec.generation, first=epoch == 0)
                service = reader(reg, pub, lambda at=epoch + 1: at)
                rows.extend(measure(model, service, caps, queries, epoch))
            report[spec.profile] = rows
    require(_module_digest(model) == gt.WEIGHTS, "changed reader")
    transfer.save(out, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("studies", type=Path, help="Modular-AI/BCIR Model Training")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.studies, args.out)

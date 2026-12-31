"""Measure lexical depth for the selected UC-9 panel separately from the fixed k=3 study."""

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


def measure(model, service, captures, queries, epoch, depths=(3, 4)):
    facts = service.catalog.facts
    payloads = {cap.source: cap.raw for cap in captures}
    for case, (subject, relation, gold) in enumerate(queries):
        pair = rag.key(subject), rag.key(relation)
        for depth in depths:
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


def run(
    studies,
    out,
    *,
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
):
    torch.set_num_threads(1)
    model = gt.verified_reader(studies / "bcir-offline-rag-slm67")
    report = {}
    with tempfile.TemporaryDirectory() as tmp:
        if hangul:
            language, target, depths = "Hangul", rp.HANGUL, (3, 4, 8)
        elif tibetan:
            language, target, depths = "Tibetan", rp.TIBETAN, (3, 4, 8)
        elif lao:
            language, target, depths = "Lao", rp.LAO, (3, 4, 8)
        elif thai:
            language, target, depths = "Thai", rp.THAI, (3, 4, 8)
        elif sinhala:
            language, target, depths = "Sinhala", rp.SINHALA, (3, 4, 8)
        elif malayalam:
            language, target, depths = "Malayalam", rp.MALAYALAM, (3, 4, 8)
        elif kannada:
            language, target, depths = "Kannada", rp.KANNADA, (3, 4, 8)
        elif telugu:
            language, target, depths = "Telugu", rp.TELUGU, (3, 4, 8)
        elif tamil:
            language, target, depths = "Tamil", rp.TAMIL, (3, 4, 8)
        elif odia:
            language, target, depths = "Odia", rp.ODIA, (3, 4, 8)
        elif gujarati:
            language, target, depths = "Gujarati", rp.GUJARATI, (3, 4, 8)
        elif gurmukhi:
            language, target, depths = "Gurmukhi", rp.GURMUKHI, (3, 4, 8)
        elif bengali:
            language, target, depths = "Bengali", rp.BENGALI, (3, 4, 8)
        elif devanagari:
            language, target, depths = "Devanagari", rp.DEVANAGARI, (3, 4, 8)
        elif nko:
            language, target, depths = "NKo", rp.NKO, (3, 4, 8)
        else:
            language, target, depths = "Thaana", rp.THAANA, (3, 4)
        for spec in (rp.LATIN, target):
            reg = sources.Registry(Path(tmp) / spec.profile)
            rows = []
            for epoch in (0, 1):
                caps, queries = transfer.fixture(language, epoch)
                pub = ingest(reg, caps, epoch + 1, spec.generation, first=epoch == 0)
                service = reader(reg, pub, lambda at=epoch + 1: at)
                rows.extend(measure(model, service, caps, queries, epoch, depths))
            report[spec.profile] = rows
    require(_module_digest(model) == gt.WEIGHTS, "changed reader")
    transfer.save(out, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("studies", type=Path, help="Modular-AI/BCIR Model Training")
    parser.add_argument("out", type=Path)
    target = parser.add_mutually_exclusive_group()
    target.add_argument(
        "--devanagari", action="store_true", help="Measure k=3, 4 and 8 for the Devanagari panel"
    )
    target.add_argument("--nko", action="store_true", help="Measure k=3, 4 and 8 for the NKo panel")
    target.add_argument(
        "--bengali", action="store_true", help="Measure k=3, 4 and 8 for the Bengali panel"
    )
    target.add_argument(
        "--gurmukhi", action="store_true", help="Measure k=3, 4 and 8 for the Gurmukhi panel"
    )
    target.add_argument(
        "--gujarati", action="store_true", help="Measure k=3, 4 and 8 for the Gujarati panel"
    )
    target.add_argument(
        "--odia", action="store_true", help="Measure k=3, 4 and 8 for the Odia panel"
    )
    target.add_argument(
        "--tamil", action="store_true", help="Measure k=3, 4 and 8 for the Tamil panel"
    )
    target.add_argument(
        "--telugu", action="store_true", help="Measure k=3, 4 and 8 for the Telugu panel"
    )
    target.add_argument(
        "--kannada", action="store_true", help="Measure k=3, 4 and 8 for the Kannada panel"
    )
    target.add_argument(
        "--malayalam", action="store_true", help="Measure k=3, 4 and 8 for the Malayalam panel"
    )
    target.add_argument(
        "--sinhala", action="store_true", help="Measure k=3, 4 and 8 for the Sinhala panel"
    )
    target.add_argument(
        "--thai", action="store_true", help="Measure k=3, 4 and 8 for the Thai panel"
    )
    target.add_argument("--lao", action="store_true", help="Measure k=3, 4 and 8 for the Lao panel")
    target.add_argument(
        "--tibetan", action="store_true", help="Measure k=3, 4 and 8 for the Tibetan panel"
    )
    target.add_argument(
        "--hangul", action="store_true", help="Measure k=3, 4 and 8 for the Hangul panel"
    )
    args = parser.parse_args()
    run(
        args.studies,
        args.out,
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
    )

"""Offline passage quality on unmodified technical documents and bilingual notices."""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from statistics import median

from bcir.hosted.training.unicode_profiles import GREEK
from db import sources
from unicode import document_checks as fixtures, documents as docs, offline_rag as rag
from unicode.lookup_checks import require

# Existing documents with independently selected byte anchors, never query-generated answers.
INPUTS = (
    (
        "docs/BCIR_TARGET_ACCESS.md",
        "f8a4f84f285857b6459cb42216da41976549a5cc9977ebc5b38b6bb9531b113b",
    ),
    (
        "docs/BCIR_NATIVE_OBJECT_GATE.md",
        "7dc0d5d9d8463a023f4617118e9db14e07b7fed42114e6bc500684a00a8e50e1",
    ),
    (
        "training/LEARNED_EMBEDDING_GATE.md",
        "c8bd5231d08d540bf8f930de3f2fa8e0fae3ace7207d8a3b01b01ed7c7b57e62",
    ),
)
TECHNICAL = (
    ("What do hardware counters need?", 0, "need a PMU"),
    ("Which driver experiment needs to bind a device?", 0, "bind a device."),
    ("Which VM passes through a virtual PMU?", 0, "passes through a virtual PMU"),
    ("What rejects calibration on shared runners?", 0, "refuses it for any frozen cost table"),
    ("Is arbitrary graph object lowering claimed?", 1, "Arbitrary-graph object lowering"),
    (
        "What is the canonical integer-only scalar kernel?",
        1,
        'canonical "integer-only scalar kernel"',
    ),
    ("How is the ELF header verified?", 1, "ELF header is verified"),
    ("Which compiler finishes the planned kernel?", 1, "finish it to a real object"),
    ("Which provider does the corpus keep for retrieval evaluation?", 2, "corpus keeps"),
    ("What overall MRR did the hosted student reach?", 2, "0.221 against"),
    ("Which teacher is available offline?", 2, "can obtain offline"),
    (
        "What is the obstacle after tripling the training budget?",
        2,
        "Tripling the training budget bought",
    ),
)
# Shared names across independent existing documents. At k=1 the
# second matching passage cannot appear in the returned ranking.
CLARIFICATION = (
    ("decision gate", None, None, "ambiguous"),
    ("decision gate", "native object emission", 1, "Native Object Emission — the Decision Gate"),
    (
        "decision gate",
        "learned embedding provider",
        2,
        "Learned Embedding Provider — the Decision Gate",
    ),
    ("decision gate", "underwater navigation", None, "abstain"),
    ("hardware counters", None, None, "ambiguous"),
    ("hardware counters", "need a PMU", 0, "hardware counters need a PMU"),
)
QUESTIONS = (
    ("When does the Cafe\u0301 Atlas library open?", None, 0, "Café Atlas library opens"),
    ("Πότε φεύγει το πλοίο Δε\u0301λτα;", None, 1, "πλοίο Δέλτα αναχωρεί"),
    ("Ποια είναι η τιμή;", None, 1, "εισιτήριο έχει κόστος"),
    ("Atlas returns door", None, 2, "door for\r\nAtlas returns"),
    ("Where does the morning coach depart?", None, 0, "Cedar Square"),
    ("Which Aurora ferry?", None, None, "ambiguous"),
    ("Aurora ferry", "north", 0, "quay seven"),
    ("Aurora ferry", "south", 2, "pier three"),
    ("Πότε αναχωρεί η γραμμή Ορίζων;", None, None, "ambiguous"),
    ("γραμμή Ορίζων", "νότια", 2, "18:20"),
    ("γραμμή Ορίζων", "βόρεια", 1, "09:15"),
    ("Harbour Point office", None, None, "ambiguous"),
    ('"Harbor Point" office', None, 0, "closes at noon"),
    ('"Point Harbor" office', None, 1, "closes at five"),
    ("Aurora ferry", "west", None, "abstain"),
    ("Αtlas library", None, None, "abstain"),  # Greek Alpha is not a Latin A.
    ("Atlas hospital", None, None, "abstain"),
    ("Café Atlas βιβλιοθήκη", None, None, "abstain"),
    ("cards not free", None, None, "abstain"),
)


def write(path, value):
    path.write_bytes(
        (
            json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
        ).encode()
    )


def measure(service, caps, epoch, questions, k):
    rows = []
    for i, (text, qualifier, source, anchor) in enumerate(questions):
        target = None
        if source is not None:
            raw = caps[source].raw
            require(raw.count(anchor.encode()) == 1, "non-unique target anchor: " + anchor)
            target = raw.index(anchor.encode())

        def relevant(c, target=target, source=source, anchor=anchor):
            return (
                target is not None
                and c.source == caps[source].source
                and c.begin <= target
                and c.end >= target + len(anchor.encode())
            )

        for mode in docs.MODES:
            start = time.perf_counter_ns()
            query = docs.Query.parse(text, qualifier)
            req, result, der = service._retrieve(query, mode, k)
            answer = service._deliver(query, req, der)
            elapsed = time.perf_counter_ns() - start
            ranked = [service.catalog.facts[j].citation for j, _ in result.matches]
            rank = next((j + 1 for j, c in enumerate(ranked) if relevant(c)), None)
            if answer.value is not None:
                c = answer.citation
                raw = next(cap.raw for cap in caps if cap.source == c.source)
                require(
                    raw[c.begin : c.end] == answer.value.encode() and rag.digest(raw) == c.sha256,
                    "incorrect excerpt",
                )
                require(c in ranked, "release outside ranking")
            else:
                require(answer.citation is None, "citation leak")
            correct = (
                (answer.citation is not None and relevant(answer.citation))
                if source is not None
                else answer.status == anchor
            )
            rows.append(
                dict(
                    case=i,
                    epoch=epoch,
                    mode=mode,
                    k=k,
                    question=text,
                    qualifier=qualifier,
                    expected="passage" if source is not None else anchor,
                    source=source,
                    begin=target,
                    anchor=anchor,
                    rank=rank,
                    correct=correct,
                    registry=req.admission.generation,
                    lookup_ns=elapsed,
                    ranked=[(c.source, c.begin, c.end) for c in ranked],
                    **asdict(answer),
                )
            )
    return rows


def summary(rows):
    result = {}
    for mode in docs.MODES:
        group = [r for r in rows if r["mode"] == mode]
        positive = [r for r in group if r["expected"] == "passage"]
        result[mode] = dict(
            questions=len(group),
            answerable=len(positive),
            first=sum(r["rank"] == 1 for r in positive),
            retrieved=sum(bool(r["rank"]) for r in positive),
            mrr=sum(1 / r["rank"] for r in positive if r["rank"]) / len(positive),
            cited=sum(r["correct"] for r in positive),
            wrong_releases=sum(not r["correct"] and r["value"] is not None for r in group),
            by_target={
                key: dict(total=len(bucket), correct=sum(r["correct"] for r in bucket))
                for key in ("ambiguous", "abstain")
                if (bucket := [r for r in group if r["expected"] == key])
            },
            statuses=dict(Counter(r["status"] for r in group)),
            median_ms=median(r["lookup_ns"] for r in group) / 1e6,
        )
    return result


def run(out, repo, *, generation=GREEK.generation):
    out.mkdir(parents=True, exist_ok=False)
    inputs = []
    for kind, (name, pin) in zip(fixtures.KINDS, INPUTS, strict=True):
        raw = (repo / name).read_bytes()
        require(rag.digest(raw) == pin, name + " changed")
        inputs.append(rag.Capture(kind, "technical", raw))
    panel = [(q, None, source, anchor) for q, source, anchor in TECHNICAL]
    results = dict(generation=generation, inputs=INPUTS)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        reg = sources.Registry(root / "technical")
        pub = fixtures.ingest(reg, inputs, 1, generation, publish=docs.publish)
        service = fixtures.service(reg, pub, lambda: 1)
        results["technical_passages"] = pub[0].rows_total
        for k in (3, 16):
            rows = measure(service, inputs, 0, panel, k)
            write(out / f"technical-{k}.json", rows)
            results[f"technical-{k}"] = summary(rows)
        rows = measure(service, inputs, 0, CLARIFICATION, 1)
        write(out / "clarification.json", rows)
        results["clarification"] = summary(rows)
        results.update(
            notices(root / "notices", out, generation, fixtures.sample, QUESTIONS, range(4))
        )
        write(out / "summary.json", results)
        print(
            results["technical_passages"],
            "technical passages",
            sum(v["questions"] for v in results["notices"].values()),
            "notice probes",
            results["denied"],
            "denials",
        )


def notices(root, out, generation, sample, questions, changed_cases):
    """Score the same questions against two revisions with live grants."""
    reg = sources.Registry(root)
    results = {}
    rows = []
    denied = []
    now = [1]

    def deny(service, reason):
        for q, qualifier, _, _ in questions:
            ans = service.ask(q, qualifier=qualifier)
            require(
                ans.value is None and ans.citation is None and ans.status == "abstain",
                "denied release",
            )
            denied.append(
                dict(epoch=now[0], question=q, qualifier=qualifier, reason=reason, **asdict(ans))
            )

    for epoch in (0, 1):
        now[0] = epoch + 1
        caps = sample(epoch)
        for cap in caps:
            (out / f"{epoch}-{cap.source}.txt").write_bytes(cap.raw)
        pub = fixtures.ingest(reg, caps, now[0], generation, publish=docs.publish, first=epoch == 0)
        service = fixtures.service(reg, pub, lambda: now[0])
        rows.extend(measure(service, caps, epoch, questions, 3))
        deny(fixtures.service(reg, pub, lambda: now[0], "other"), "ungranted")
        deny(fixtures.service(reg, pub, lambda: now[0] + 30), "stale")
    now[0] = 3
    for kind in fixtures.KINDS:
        reg.apply([dict(op="revoke", source=kind, org="team", at=3)], base=reg.current())
    deny(service, "revoked")
    results["denied"] = len(denied)
    results["notices"] = summary(rows)
    for mode, stats in results["notices"].items():
        pairs = [
            tuple(r for r in rows if r["case"] == i and r["mode"] == mode) for i in changed_cases
        ]
        stats["changed_answers"] = sum(
            a["correct"]
            and b["correct"]
            and a["value"] != b["value"]
            and a["citation"]["revision"] != b["citation"]["revision"]
            for a, b in pairs
        )
    write(out / "notices.json", rows)
    write(out / "denials.json", denied)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[3])
    args = parser.parse_args()
    run(args.out, args.repo)

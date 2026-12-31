"""AIS-4 and Lao. Capture exact row-pair evidence and role-filtered predictions."""

from __future__ import annotations

import argparse
import json
import tempfile
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns

import torch
from bcir.asn1.knowledge_epoch import KnowledgeEpoch
from bcir.gem import equijoin
from bcir.hosted.training.stages import _module_digest
from bcir.kbcir.equijoin import plan
from bcir.kbcir.knowledge import Binding, Publication
from bcir.kbcir.scope import ExecutionScope
from db import joins, sources
from slm import greek_transfer as gt, record_profile as rp, transfer
from unicode import epoch_lookup, generation, join_lookup, lookup, offline_rag as rag
from unicode.lookup_checks import require
from unicode.query_program import fingerprint


def _time(samples, key, call, *args):
    start = perf_counter_ns()
    result = call(*args)
    samples[key] = perf_counter_ns() - start
    return result


def _nested(left, right):
    return tuple((i, j) for i, x in left if x is not None for j, y in right if x == y)


def catalogs(root):
    """Two scopes on one warm catalog. Time operators separately from projection and I/O."""
    snap = generation.publish(root, profile=rp.LAO.profile)
    require(snap.digest == rp.LAO.generation, "changed Lao catalog")
    db = snap.catalog
    keys = (*db.indexed_columns(), *db.numeric_columns(), db.table.path, db.table.key)
    raw = db.fetch(range(db.rows_total))
    columns = {key: [raw[i][key] for i in range(db.rows_total)] for key in keys}
    results = {}
    timings = {}
    for scope, where in (("thai", ("script=Thai",)), ("all", ())):
        selected = [i for i, x in enumerate(columns["script"]) if x == "Laoo"]
        targets = [i for i, x in enumerate(columns["script"]) if not where or x == "Thai"]
        require(
            len(selected) == 83 and len(targets) == (86 if where else rp.LAO.count),
            "wrong script filter",
        )
        results[scope] = {}
        timings[scope] = {}
        for key, values in columns.items():
            left = joins.Side(snap, key, ("script=Laoo",))
            right = joins.Side(snap, key, where)
            sample = {}
            a, b = _time(
                sample,
                "lower_ns",
                lambda left=left, right=right: (join_lookup.lower(left), join_lookup.lower(right)),
            )
            n = _time(sample, "catalog_count_ns", joins.cardinality, left, right)
            choice = _time(sample, "ir_count_ns", plan, a, b)
            require(choice.count == n, "different plans")
            x = [(i, values[i]) for i in selected]
            y = [(i, values[i]) for i in targets]
            oracle = _time(sample, "nested_ns", _nested, x, y)
            require(len(oracle) == n, "nested count")
            require(
                _time(sample, "catalog_ns", joins.execute, left, right) == oracle,
                "catalog row pairs",
            )
            require(_time(sample, "gem_ns", equijoin.execute, a, b) == oracle, "GEM row pairs")
            # A compact fingerprint of every emitted ordinal, including duplicate keys.
            pairs = sha256(json.dumps(oracle, separators=(",", ":")).encode()).hexdigest()
            results[scope][key] = dict(method=choice.method, count=n, pairs=pairs)
            timings[scope][key] = sample
    return dict(generation=snap.digest, columns=columns, joins=results), timings


def serving(root, epochs, batch, model, native, spec):
    reg = sources.Registry(root)
    reports = {}
    for revision in (0, 1):
        name = f"{spec.profile}-{revision}"
        prior = batch[name]
        epoch = KnowledgeEpoch.decode((epochs / name / "epoch.der").read_bytes())
        require(
            epoch.digest.hex() == prior["epoch"] and epoch.checkpoint.hex() == gt.WEIGHTS,
            "wrong epoch",
        )
        active = epoch_lookup.Execution(
            Publication(epoch), Binding(epoch, ExecutionScope(P="bcir.offline-facts.v1"))
        )
        captures, questions = transfer.fixture("Lao", revision)
        at = revision + 1
        pub = transfer.ingest(reg, captures, at, spec.generation, first=revision == 0)
        reader = transfer.reader(reg, pub, lambda at=at: at)
        facts = reader.catalog.facts
        queries = [(s, r) for s, r, _ in questions]

        def choose(pair, eligible, facts=facts):
            return transfer.propose(model, pair, eligible, facts)[0]

        records = []
        for arm in rag.MODES:
            rows = join_lookup.ground(active, reader, queries, choose, mode=arm, native=native)
            baseline = [entry for entry in prior["members"] if entry["arm"] == arm]
            for i, (item, ref) in enumerate(zip(rows, baseline, strict=True)):
                pair = tuple(map(rag.key, queries[i]))
                expected = tuple(j for j in item.ranked if facts[j].pair == pair)
                proposed, scores = transfer.propose(model, pair, item.ranked, facts)
                raw = facts[proposed].value if proposed is not None else None
                prior_digest = fingerprint([scores, raw, asdict(item.answer)])
                require(
                    ref["case"] == i
                    and ref["address"] == item.address.hex()
                    and item.ranked == tuple(j for j, _ in ref["matches"])
                    and item.eligible == expected
                    and len(expected) == 1
                    and item.selected == expected[0]
                    and item.answer.value == questions[i][2]
                    and prior_digest == ref["inference"],
                    f"joined ranking or release drift at {name} {arm} {i}",
                )
                records.append(
                    dict(
                        case=i,
                        arm=arm,
                        address=item.address.hex(),
                        eligible=expected,
                        selected=item.selected,
                        release=asdict(item.answer),
                    )
                )
        reports[name] = dict(epoch=epoch.digest.hex(), records=records)
    return reports


def districts(root, epochs, controls, model, native):
    """Hold subjects fixed. Swap the relation, then restore it as a positive control."""
    results = {}
    for lang, spec in (
        ("Malayalam", rp.MALAYALAM),
        ("Sinhala", rp.SINHALA),
        ("Thai", rp.THAI),
        ("Lao", rp.LAO),
    ):
        parent = KnowledgeEpoch.decode((epochs / (spec.profile + "-0") / "epoch.der").read_bytes())
        panels = []
        for n, panel in enumerate(controls[lang]):
            queries = [tuple(r["query"]) for r in panel]
            trial = {}
            for field in ("candidate", "query"):
                reg = sources.Registry(root / f"{lang}-{n}-{field}")
                raw = "".join(
                    f"{r[field][0]}\t{r[field][1]}\tother{i}\r\n" for i, r in enumerate(panel)
                ).encode()
                pub = transfer.ingest(
                    reg, (rag.Capture("file", "distractors", raw),), 1, spec.generation
                )
                reader = transfer.reader(reg, pub, lambda: 1)
                epoch = epoch_lookup.from_index(
                    reader.index,
                    tokenizer=parent.tokenizer,
                    plan_baseline=parent.plan_baseline,
                    checkpoint=parent.checkpoint,
                )
                active = epoch_lookup.Execution(
                    Publication(epoch), Binding(epoch, ExecutionScope(P="bcir.offline-facts.v1"))
                )
                facts = reader.catalog.facts

                def choose(pair, ids, facts=facts):
                    return transfer.propose(model, pair, ids, facts)[0]

                rows = join_lookup.ground(
                    active, reader, queries, choose, mode="structured", k=8, native=native
                )
                record = []
                for i, (item, r) in enumerate(zip(rows, panel, strict=True)):
                    negative = field == "candidate"
                    require(
                        len(item.ranked) == 8 and item.eligible == (() if negative else (i,)),
                        "district relation mask",
                    )
                    if negative:
                        require(
                            item.answer.envelope_sha256 == r["envelope"]
                            and item.answer.citation is None
                            and item.selected is None,
                            "distractor leaked",
                        )
                    if item.answer.value is not None:
                        require(
                            item.answer.value == f"other{i}" and item.answer.citation is not None,
                            "wrong district",
                        )
                    record.append(
                        dict(
                            eligible=item.eligible,
                            selected=item.selected,
                            release=asdict(item.answer),
                        )
                    )
                trial[field] = dict(epoch=epoch.digest.hex(), records=record)
            panels.append(trial)
        results[lang] = panels
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("studies", "epochs", "batches", "out", "timings"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    native = lookup.native.load_kernels()
    model = gt.verified_reader(args.studies / "bcir-offline-rag-slm67")
    history = gt.read(args.batches)
    batch = history["serving"]
    runs = {}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        data, timings = catalogs(root / "uc")
        tested = districts(root / "roles", args.epochs, history["districts"], model, native)
        for spec in rp.REPERTOIRES[: rp.REPERTOIRES.index(rp.LAO) + 1]:
            runs.update(serving(root / spec.profile, args.epochs, batch, model, native, spec))
            print("Joined", spec.profile, flush=True)
    require(
        _module_digest(model) == gt.WEIGHTS and set(batch) == set(runs), "incomplete joined replay"
    )
    args.out.write_text(
        json.dumps(
            dict(schema="bcir.join-study.v1", catalog=data, serving=runs, districts=tested),
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    transfer.save(args.timings, timings)
    print(
        "Verified",
        len(runs),
        "epochs,",
        sum(len(v["records"]) for v in runs.values()),
        "joined decisions",
    )


if __name__ == "__main__":
    main()

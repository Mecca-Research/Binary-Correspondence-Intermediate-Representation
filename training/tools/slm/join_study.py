"""AIS-4 over Lao, Tibetan and Hangul. Capture exact row-pair evidence and role-filtered predictions."""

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
from unicode.lookup_checks import refuse, require
from unicode.query_program import fingerprint


def _time(samples, key, call, *args):
    start = perf_counter_ns()
    result = call(*args)
    samples[key] = samples.get(key, 0) + (perf_counter_ns() - start)
    return result


def _nested(left, right):
    return tuple((i, j) for i, x in left if x is not None for j, y in right if x == y)


def _matching_groups(values, left, right):
    """Independent equality oracle. Each group denotes the full product of two lists."""

    def invert(rows):
        result = {}
        for i in rows:
            if values[i] is not None:
                result.setdefault(values[i], []).append(i)
        return result

    a, b = invert(left), invert(right)
    return sorted((tuple(ids), tuple(b[k])) for k, ids in a.items() if k in b)


def _hangul_catalog(snap, columns):
    """Certify every pair by its posting groups, then compare bounded explicit results."""
    selected = [i for i, script in enumerate(columns["script"]) if script == "Hang"]
    points = columns["code_point"]
    require(len(selected) == 11623, "Hangul selection")
    # Three shard transitions fall inside the syllable range. Exercise both
    # sides of each through the normal bounded catalog and GEM operators.
    width = rp.der.MAX_RECORDS
    cuts = [i for i in range(width, len(points), width) if 0xAC00 < points[i] <= 0xD7A3]
    require(len(cuts) == 3, "syllable shard extent")
    windows = [list(range(i - 4, i + 4)) for i in cuts]
    results, timings = {}, {}
    for scope, where in (("thai", ("script=Thai",)), ("all", ())):
        targets = [i for i, script in enumerate(columns["script"]) if not where or script == "Thai"]
        require(len(targets) == (86 if where else rp.HANGUL.count), "Hangul join scope")
        results[scope], timings[scope] = {}, {}
        for key, values in columns.items():
            sample = {}
            left = joins.Side(snap, key, ("script=Hang",))
            right = joins.Side(snap, key, where)
            a = _time(sample, "lower_ns", join_lookup.lower, left)
            b = _time(sample, "lower_ns", join_lookup.lower, right)
            choice = _time(sample, "ir_count_ns", plan, a, b)
            count = _time(sample, "catalog_count_ns", joins.cardinality, left, right)
            expected = _matching_groups(values, selected, targets)
            require(
                count == choice.count == sum(len(x) * len(y) for x, y in expected),
                "wrong Hangul join size",
            )
            # Compare the actual runs before expansion. Several keys have
            # over 200 million pairs but only one nonempty product.
            numeric = choice.method == "merge"
            visit_db = joins._merge if numeric else joins._probe
            visit_ir = equijoin._merge if numeric else equijoin._postings
            require(
                sorted(visit_db(left, right)) == sorted(visit_ir(a.runs, b.runs)) == expected,
                "different matching postings",
            )
            if count > joins.MAX_PAIRS:
                refuse(joins.execute, left, right)
                refuse(equijoin.execute, a, b)
            # The entire Thai scope fits. For the full catalog use the three
            # disjoint boundary windows as an independent nested-loop check.
            emitted = []
            for page in [selected] if where else windows:
                terms = (
                    "script=Hang",
                    f"code_point>={points[page[0]]}",
                    f"code_point<={points[page[-1]]}",
                )
                subset = joins.Side(snap, key, terms)
                operand = join_lookup.lower(subset)
                x = [(i, values[i]) for i in page]
                y = [(i, values[i]) for i in targets]
                oracle = _time(sample, "nested_ns", _nested, x, y)
                require(
                    _time(sample, "catalog_ns", joins.execute, subset, right) == oracle
                    and _time(sample, "gem_ns", equijoin.execute, operand, b) == oracle,
                    "different emitted Hangul pairs",
                )
                emitted.append(
                    dict(
                        first=page[0], last=page[-1], count=len(oracle), pairs=_pair_digest(oracle)
                    )
                )
            results[scope][key] = dict(
                method=choice.method, count=count, groups=_pair_digest(expected), emitted=emitted
            )
            timings[scope][key] = sample
    return dict(generation=snap.digest, columns=columns, joins=results), timings


def _pair_digest(rows):
    return sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()


def catalogs(root, target=rp.LAO):
    """Two scopes on one warm catalog. Time operators separately from projection and I/O."""
    snap = generation.publish(root, profile=target.profile)
    require(snap.digest == target.generation, "changed join catalog")
    db = snap.catalog
    keys = (*db.indexed_columns(), *db.numeric_columns(), db.table.path, db.table.key)
    raw = db.fetch(range(db.rows_total))
    columns = {key: [raw[i][key] for i in range(db.rows_total)] for key in keys}
    results = {}
    timings = {}
    if target == rp.HANGUL:
        return _hangul_catalog(snap, columns)
    script, size = {rp.LAO: ("Laoo", 83), rp.TIBETAN: ("Tibt", 207)}[target]
    for scope, where in (("thai", ("script=Thai",)), ("all", ())):
        selected = [i for i, x in enumerate(columns["script"]) if x == script]
        targets = [i for i, x in enumerate(columns["script"]) if not where or x == "Thai"]
        require(
            len(selected) == size and len(targets) == (86 if where else target.count),
            "wrong script filter",
        )
        results[scope] = {}
        timings[scope] = {}
        # Some Tibetan script × full catalog keys exceed MAX_PAIRS.
        # Partition the left side in row order before materialization. Hash
        # the same canonical pair sequence as a single small join.
        width = joins.MAX_PAIRS // len(targets)
        for key, values in columns.items():
            right = joins.Side(snap, key, where)
            sample = {}
            total = 0
            digest = sha256(b"[")
            for start in range(0, len(selected), width):
                page = selected[start : start + width]
                terms = (f"script={script}",)
                if width < len(selected):
                    points = columns["code_point"]
                    terms += (f"code_point>={points[page[0]]}", f"code_point<={points[page[-1]]}")
                left = joins.Side(snap, key, terms)
                a, b = _time(
                    sample,
                    "lower_ns",
                    lambda left=left, right=right: (
                        join_lookup.lower(left),
                        join_lookup.lower(right),
                    ),
                )
                n = _time(sample, "catalog_count_ns", joins.cardinality, left, right)
                choice = _time(sample, "ir_count_ns", plan, a, b)
                require(choice.count == n, "different plans")
                x = [(i, values[i]) for i in page]
                y = [(i, values[i]) for i in targets]
                oracle = _time(sample, "nested_ns", _nested, x, y)
                require(len(oracle) == n, "nested count")
                require(
                    _time(sample, "catalog_ns", joins.execute, left, right) == oracle,
                    "catalog row pairs",
                )
                require(_time(sample, "gem_ns", equijoin.execute, a, b) == oracle, "GEM row pairs")
                if n:
                    if total:
                        digest.update(b",")
                    digest.update(json.dumps(oracle, separators=(",", ":")).encode()[1:-1])
                    total += n
                del oracle
            digest.update(b"]")
            results[scope][key] = dict(method=choice.method, count=total, pairs=digest.hexdigest())
            timings[scope][key] = sample
    return dict(generation=snap.digest, columns=columns, joins=results), timings


def serving(root, epochs, batch, model, native, spec, language="Lao"):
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
        captures, questions = transfer.fixture(language, revision)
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
                # The solo control delivers exact evidence. The joined reader
                # can still abstain on that evidence. Check its decision from
                # the unmasked scores, retaining the solo receipt in either case.
                require(len(expected) <= 1, "ambiguous study fixture")
                support = expected[0] if expected else None
                selected = support
                solo = item.answer
                if support is not None and scores[item.ranked.index(support)] < 0.5:
                    selected = None
                    req = reader._request(pair, rag.MODES[arm], 3)
                    _, proof = active.record(reader.index, req)
                    solo = reader._deliver(pair, req, proof.lookup_der, support)
                prior_digest = fingerprint([scores, raw, asdict(solo)])
                require(
                    ref["case"] == i
                    and ref["address"] == item.address.hex()
                    and item.ranked == tuple(j for j, _ in ref["matches"])
                    and item.eligible == expected
                    and item.selected == selected
                    and item.answer.envelope_sha256 == solo.envelope_sha256
                    and item.answer.value == (questions[i][2] if selected is not None else None)
                    and item.answer.status == ("supported" if selected is not None else "abstain")
                    and (item.answer.citation is not None) == (selected is not None)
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
    profiles = (
        ("Malayalam", rp.MALAYALAM),
        ("Sinhala", rp.SINHALA),
        ("Thai", rp.THAI),
        ("Lao", rp.LAO),
    )
    if "Tibetan" in controls:
        profiles += (("Tibetan", rp.TIBETAN),)
    if "Hangul" in controls:
        profiles += (("Hangul", rp.HANGUL),)
    require(set(controls) == {name for name, _ in profiles}, "wrong district inventory")
    for lang, spec in profiles:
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
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--tibetan", action="store_true")
    group.add_argument("--hangul", action="store_true")
    args = parser.parse_args()
    if args.hangul:
        target, language = rp.HANGUL, "Hangul"
    else:
        target, language = (rp.TIBETAN, "Tibetan") if args.tibetan else (rp.LAO, "Lao")
    torch.set_num_threads(1)
    native = lookup.native.load_kernels()
    model = gt.verified_reader(args.studies / "bcir-offline-rag-slm67")
    history = gt.read(args.batches)
    batch = history["serving"]
    runs = {}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        data, timings = catalogs(root / "uc", target)
        tested = districts(root / "roles", args.epochs, history["districts"], model, native)
        for spec in rp.REPERTOIRES[: rp.REPERTOIRES.index(target) + 1]:
            runs.update(
                serving(root / spec.profile, args.epochs, batch, model, native, spec, language)
            )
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

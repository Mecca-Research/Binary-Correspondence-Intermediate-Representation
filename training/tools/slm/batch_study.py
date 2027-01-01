"""AIS-3 on the frozen Thai, Lao, Tibetan or Hangul transfer panel. Keep wall times out of the replay."""

from __future__ import annotations

import argparse
import json
import tempfile
from dataclasses import asdict
from pathlib import Path
from time import perf_counter_ns

import torch
from bcir.asn1.knowledge_epoch import KnowledgeEpoch, digest
from bcir.kbcir.knowledge import Binding, Publication
from bcir.kbcir.query_cache import ResultCache, measure
from bcir.kbcir.scope import ExecutionScope
from db import sources
from slm import greek_transfer as gt, record_profile as rp, transfer
from unicode import (
    batch_lookup as service,
    envelope,
    epoch_lookup as el,
    lookup,
    offline_rag as rag,
)
from unicode.lookup_checks import refuse, require
from unicode.query_program import fingerprint


class TimedKernels:
    """Time only the broadcast calls, including their Python/C conversions."""

    def __init__(self, native):
        self.native = native
        self.batch_prefix = native.batch_prefix
        self.ns = 0

    def batch_q15(self, *args):
        start = perf_counter_ns()
        result = self.native.batch_q15(*args)
        self.ns += perf_counter_ns() - start
        return result


def _observe(run, reader, requests):
    # This trace is a controlled repeated workload, not an estimate of
    # traffic outside this experiment. Both passes actually execute.
    reference = [run.record(reader.index, q) for q in requests]
    response = service.lookup_many(run, reader.index, requests)
    require(
        [(m.result, m.receipt) for m in response.members] == reference,
        "solo lookup differs from Python batch",
    )
    trace = [envelope.wire.decode_lookup(r.lookup_der)["address"] for _, r in reference] + [
        m.address for m in response.members
    ]
    return response, trace


def _run(mode, native, run, reader, cases, model, cache):
    kernels = TimedKernels(native)
    start = perf_counter_ns()
    pairs = [tuple(map(rag.key, row["query"])) for row in cases]
    requests = [
        reader._request(pair, rag.MODES[row["arm"]], 3)
        for pair, row in zip(pairs, cases, strict=True)
    ]
    point = perf_counter_ns()
    width = 1 if mode == "solo" else len(requests)
    responses = [
        service.lookup_many(run, reader.index, requests[i : i + width], native=kernels, cache=cache)
        for i in range(0, len(requests), width)
    ]
    ranked = perf_counter_ns()
    members = [m for r in responses for m in r.members]
    releases = []
    facts = reader.catalog.facts
    for pair, req, m in zip(pairs, requests, members, strict=True):
        run._verify(reader.index, req, m.receipt)
        choices = [i for i, _ in m.result.matches]
        selected, scores = transfer.propose(model, pair, choices, facts)
        proposal = None if selected is None else facts[selected].value
        support = next((i for i in choices if facts[i].pair == pair), None)
        release = asdict(reader._deliver(pair, req, m.receipt.lookup_der, support))
        releases.append([scores, proposal, release])
    run._match(reader.index)
    timings = dict(
        broadcast_ns=kernels.ns, lookup_ns=ranked - point, release_ns=perf_counter_ns() - start
    )
    for row, (scores, proposal, release) in zip(cases, releases, strict=True):
        require(
            scores == row["scores"]
            and proposal == row["raw"]
            and all(row[k] == v for k, v in release.items()),
            "batch inference or verified delivery drift",
        )
    return (
        members,
        [s for r in responses for s in r.scans],
        list(map(fingerprint, releases)),
        timings,
    )


def _rational(value):
    return [value.numerator, value.denominator]


def _trial(native, run, reader, cases, model, folder, order, language):
    requests = [
        reader._request(tuple(map(rag.key, r["query"])), rag.MODES[r["arm"]], 3) for r in cases
    ]
    reference, trace = _observe(run, reader, requests)
    width = len(requests)
    profile = measure(trace, width)
    cache = ResultCache(width, profile)
    # Distinct questions can have identical lexical Q15 vectors. They
    # share a cached ranking but require independent grounding decisions.
    collisions = {
        "Tibetan": ((0, 7),),
        "Hangul": ((0, 2), (6, 10), (3, 11)),
    }.get(language, ())
    unique = len(set(trace))
    require(
        trace[:width] == trace[width:]
        and unique == width - len(collisions)
        and profile.counts["hit"] == (2 * width - unique, 2 * width),
        "unexpected request reuse",
    )
    lexical = {row["case"]: i for i, row in enumerate(cases) if row["arm"] == "lexical"}
    for hit, missed in collisions:
        i, j = lexical[hit], lexical[missed]
        require(
            trace[i] == trace[j]
            and cases[i]["query"] != cases[j]["query"]
            and cases[i]["status"] == "supported"
            and cases[j]["status"] == "abstain",
            "lexical collision lost question-specific grounding",
        )
    members = reference.members
    certs = gt.read(folder / "certificates.json")
    ledger = []
    with (folder / "lookups.der").open("rb") as stream:
        for m, row, proof in zip(members, cases, certs, strict=True):
            require(
                stream.read(proof["length"]) == m.receipt.lookup_der
                and digest(m.receipt.lookup_der).hex() == row["envelope_sha256"]
                and m.receipt.certificate.hex() == proof["lookup"]
                and [i for i, _ in m.result.matches] == row["rows"],
                "saved lookup evidence drift",
            )
            ledger.append(
                dict(
                    address=m.address.hex(),
                    case=row["case"],
                    arm=row["arm"],
                    envelope=row["envelope_sha256"],
                    matches=m.result.matches,
                    price=asdict(m.price),
                    expected=_rational(m.price.expected(profile)),
                    admitted=m.price.admit(profile),
                    share=_rational(m.share),
                )
            )
        require(not stream.read(1), "extra saved lookups")
    measurements = dict(order=order)
    passes = {}
    for label in order:
        actual, scans, outputs, sample = _run(
            label, native, run, reader, cases, model, cache if label != "solo" else None
        )
        measurements[label] = sample
        require(
            [(m.result, m.receipt, m.address, m.price) for m in actual]
            == [(m.result, m.receipt, m.address, m.price) for m in members],
            "native batch result drift",
        )
        if label == "cold":
            require(tuple(actual) == members and tuple(scans) == reference.scans, "cold scan drift")
        if label == "warm":
            require(not scans and all(m.hit and not m.share for m in actual), "warm dispatch")
        if label == "solo":
            require(all(not m.hit and m.share == m.price.scan for m in actual), "solo price")
        for entry, released in zip(ledger, outputs, strict=True):
            require(
                entry.setdefault("inference", released) == released, "release changed across passes"
            )
        passes[label] = dict(
            hits=sum(m.hit for m in actual),
            calls=len(scans),
            rows=sum(s.rows for s in scans),
            bytes=sum(2 * s.rows * s.dimension for s in scans),
        )
    return dict(
        epoch=run.binding.epoch.digest.hex(),
        capacity=width,
        profile=profile.component(),
        trace=[a.hex() for a in trace],
        members=ledger,
        scans=list(map(asdict, reference.scans)),
        passes=passes,
    ), measurements


def serving(root, spec, table, epochs, native, model, language="Thai"):
    registry = sources.Registry(root)
    panel = gt.read(table / f"{language}-cases.json")
    results = {}
    timings = {}
    previous = None
    old_index = old_requests = old_cache = None
    for revision in (0, 1):
        name = f"{spec.profile}-{revision}"
        folder = epochs / name
        epoch = KnowledgeEpoch.decode((folder / "epoch.der").read_bytes())
        caps, _ = transfer.fixture(language, revision)
        at = revision + 1
        pub = transfer.ingest(registry, caps, at, spec.generation, first=revision == 0)
        reader = transfer.reader(registry, pub, lambda at=at: at)
        require(
            epoch
            == el.from_index(
                reader.index,
                tokenizer=digest((table / "scalar.json").read_bytes()),
                plan_baseline=digest(el.BASELINE.read_bytes()),
                checkpoint=bytes.fromhex(gt.WEIGHTS),
            ),
            "changed epoch",
        )
        if previous is None:
            publication = Publication(epoch)
        else:
            publication.publish(previous.binding.epoch, epoch)
            refuse(
                service.lookup_many,
                previous,
                old_index,
                old_requests,
                native=native,
                cache=old_cache,
            )
        run = el.Execution(publication, Binding(epoch, ExecutionScope(P="bcir.offline-facts.v1")))
        cases = [r for r in panel if r["epoch"] == revision and r["arm"] in rag.MODES]
        require(
            [(r["case"], r["arm"]) for r in cases]
            == [(i, m) for i in range(16) for m in rag.MODES],
            "batch inventory",
        )
        # Balance the order of the two cold runs. Warm follows cold by construction.
        order = ["cold", "warm", "solo"] if revision else ["solo", "cold", "warm"]
        with publication.read(run.binding):
            results[name], timings[name] = _trial(
                native, run, reader, cases, model, folder, order, language
            )
            if not revision:
                old_index = reader.index
                old_requests = [
                    reader._request(tuple(map(rag.key, cases[0]["query"])), rag.MODES["lexical"], 3)
                ]
                key = bytes.fromhex(results[name]["members"][0]["address"])
                old_cache = ResultCache(1, measure((key, key), 1))
                service.lookup_many(run, old_index, old_requests, native=native, cache=old_cache)
                require(
                    service.lookup_many(
                        run, old_index, old_requests, native=native, cache=old_cache
                    )
                    .members[0]
                    .hit,
                    "stale test setup",
                )
        previous = run
    return results, timings


def controls(root, studies, native):
    output = {}
    for lang, spec, misses in (("Malayalam", rp.MALAYALAM, [2, 13]), ("Sinhala", rp.SINHALA, [8])):
        registry = sources.Registry(root / lang)
        table = studies / f"bcir-uc9-{lang.lower()}" / "results" / spec.profile / "transfer"
        for rev in (0, 1):
            at = rev + 1
            caps, questions = transfer.fixture(lang, rev)
            pub = transfer.ingest(registry, caps, at, spec.generation, first=rev == 0)
            reader = transfer.reader(registry, pub, lambda at=at: at)
            epoch = el.from_index(
                reader.index,
                tokenizer=digest((table / "scalar.json").read_bytes()),
                plan_baseline=digest(el.BASELINE.read_bytes()),
                checkpoint=bytes.fromhex(gt.WEIGHTS),
            )
            run = el.Execution(
                Publication(epoch), Binding(epoch, ExecutionScope(P="bcir.offline-facts.v1"))
            )
            pairs = [(rag.key(a), rag.key(b)) for a, b, _ in questions]
            requests = [
                reader._request(pair, rag.MODES["lexical"], k) for k in (3, 4) for pair in pairs
            ]
            reference, trace = _observe(run, reader, requests)
            cache = ResultCache(len(requests), measure(trace, len(requests)))
            for warm in (False, True):
                actual = service.lookup_many(
                    run, reader.index, requests, native=native, cache=cache
                )
                require(
                    all(
                        m.hit == warm and m.result == ref.result and m.receipt == ref.receipt
                        for m, ref in zip(actual.members, reference.members, strict=True)
                    ),
                    "lexical cache drift",
                )
            for k, group in ((3, actual.members[:16]), (4, actual.members[16:])):
                absent = [
                    i
                    for i, m in enumerate(group)
                    if not any(
                        reader.catalog.facts[j].pair == pairs[i] for j, _ in m.result.matches
                    )
                ]
                require(absent == (misses if k == 3 else []), "lexical coverage changed")
                output[f"{lang}-{rev}-{k}"] = dict(
                    missing=absent, matches=[m.result.matches for m in group]
                )
    return output


def _distractors(studies, lang):
    if lang == "Hangul":
        places = ("강남", "송파", "마포", "종로", "서초", "용산", "동작", "광진")
        for relation, other in (("구청장", "부구청장"), ("구청", "주민센터")):
            for suffix in ("", "구"):
                yield [((name + suffix, relation), (name + suffix, other)) for name in places]
        return
    if lang == "Tibetan":
        places = ("སྣེ་གདོང", "སྟག་རྩེ", "ཆུ་ཤུར", "འཕན་པོ", "འདམ་གཞུང", "སྙེ་མོ", "སྟོད་ལུང", "མལ་གྲོ")
        for relation, other in (("རྫོང་དཔོན", "རྫོང་དཔོན་གཞོན་པ"), ("རྫོང་གཞུང", "ཤང་གཞུང")):
            for suffix in ("", " བོད"):
                yield [((name + suffix, relation), (name + suffix, other)) for name in places]
        return
    if lang == "Lao":
        places = (
            "ຈັນທະບູລີ",
            "ສີໂຄດຕະບອງ",
            "ໄຊເສດຖາ",
            "ສີສັດຕະນາກ",
            "ນາຊາຍທອງ",
            "ໄຊທານີ",
            "ຫາດຊາຍຟອງ",
            "ສັງທອງ",
        )
        for relation, other in (("ເຈົ້າເມືອງ", "ຮອງເຈົ້າເມືອງ"), ("ຫ້ອງການເມືອງ", "ຫ້ອງການແຂວງ")):
            for suffix in ("", " ນະຄອນຫຼວງວຽງຈັນ"):
                yield [((name + suffix, relation), (name + suffix, other)) for name in places]
        return
    if lang != "Thai":
        path = studies / f"bcir-uc9-{lang.lower()}" / "reader-diagnostic.json"
        for panel in gt.read(path)["districts"]:
            yield [
                (tuple(row["query"]), tuple(row["candidate"]))
                for row in panel["rows"]
                if row["arm"] == "wrong_relation"
            ]
        return
    places = ("บางรัก", "พญาไท", "จตุจักร", "ห้วยขวาง", "พระนคร", "คลองเตย", "บางกะปิ", "ดุสิต")
    for relation, other in (("ผู้อำนวยการเขต", "ผู้ช่วยผู้อำนวยการเขต"), ("สำนักงานเขต", "สำนักงานจังหวัด")):
        for suffix in ("", " กรุงเทพมหานคร"):
            yield [((name + suffix, relation), (name + suffix, other)) for name in places]


def districts(root, studies, results, native, model, *, lao=False, tibetan=False, hangul=False):
    """Only wrong relations are present. Even a confident proposal must fail support."""
    output = {}
    panels_by_script = (("Malayalam", rp.MALAYALAM), ("Sinhala", rp.SINHALA), ("Thai", rp.THAI))
    if lao or tibetan or hangul:
        panels_by_script += (("Lao", rp.LAO),)
    if tibetan or hangul:
        panels_by_script += (("Tibetan", rp.TIBETAN),)
    if hangul:
        panels_by_script += (("Hangul", rp.HANGUL),)
    for lang, spec in panels_by_script:
        tokenizer = digest((results / spec.profile / "transfer" / "scalar.json").read_bytes())
        panels = []
        for j, cases in enumerate(_distractors(studies, lang)):
            reg = sources.Registry(root / f"{lang}-{j}")
            raw = "".join(f"{s}\t{r}\tother{i}\r\n" for i, (_, (s, r)) in enumerate(cases)).encode()
            pub = transfer.ingest(
                reg, (rag.Capture("file", "distractors", raw),), 1, spec.generation
            )
            reader = transfer.reader(reg, pub, lambda: 1)
            epoch = el.from_index(
                reader.index,
                tokenizer=tokenizer,
                plan_baseline=digest(el.BASELINE.read_bytes()),
                checkpoint=bytes.fromhex(gt.WEIGHTS),
            )
            run = el.Execution(
                Publication(epoch), Binding(epoch, ExecutionScope(P="bcir.offline-facts.v1"))
            )
            requests = [reader._request(pair, rag.MODES["structured"], 8) for pair, _ in cases]
            reference, trace = _observe(run, reader, requests)
            cache = ResultCache(8, measure(trace, 8))
            rows = []
            for warm in (False, True):
                with run.publication.read(run.binding):
                    response = service.lookup_many(
                        run, reader.index, requests, native=native, cache=cache
                    )
                    checked = []
                    for i, ((pair, candidate), q, item, oracle) in enumerate(
                        zip(cases, requests, response.members, reference.members, strict=True)
                    ):
                        require(
                            item.hit == warm
                            and item.receipt == oracle.receipt
                            and item.result == oracle.result
                            and i in item.result.records,
                            "district cache drift",
                        )
                        run._verify(reader.index, q, item.receipt)
                        facts = reader.catalog.facts
                        require(
                            facts[i].pair == candidate and pair != candidate,
                            "incorrect district distractor",
                        )
                        selected, scores = transfer.propose(model, pair, [i], facts)
                        answer = reader._deliver(pair, q, item.receipt.lookup_der, selected)
                        require(
                            answer.value is None
                            and answer.citation is None
                            and answer.status
                            == ("unsupported" if selected is not None else "abstain"),
                            "unsupported district released",
                        )
                        checked.append(
                            dict(
                                query=pair,
                                candidate=candidate,
                                score=scores[0],
                                status=answer.status,
                                envelope=answer.envelope_sha256,
                            )
                        )
                    if warm:
                        require(rows == checked, "district release drift")
                    rows = checked
            panels.append(rows)
        output[lang] = panels
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("studies", "results", "epochs", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--timings", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--lao", action="store_true")
    group.add_argument("--tibetan", action="store_true")
    group.add_argument("--hangul", action="store_true")
    args = parser.parse_args()
    if args.hangul:
        target, language = rp.HANGUL, "Hangul"
    elif args.tibetan:
        target, language = rp.TIBETAN, "Tibetan"
    else:
        target, language = (rp.LAO, "Lao") if args.lao else (rp.THAI, "Thai")
    torch.set_num_threads(1)
    native = lookup.native.load_kernels()
    model = gt.verified_reader(args.studies / "bcir-offline-rag-slm67")
    records = {}
    timings = {}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        legacy = controls(root, args.studies, native)
        distractors = districts(
            root,
            args.studies,
            args.results,
            native,
            model,
            lao=args.lao,
            tibetan=args.tibetan,
            hangul=args.hangul,
        )
        for spec in rp.REPERTOIRES[: rp.REPERTOIRES.index(target) + 1]:
            rows, samples = serving(
                root / spec.profile,
                spec,
                args.results / spec.profile / "transfer",
                args.epochs,
                native,
                model,
                language,
            )
            records.update(rows)
            timings.update(samples)
            print("Batched", spec.profile, flush=True)
    data = dict(
        schema="bcir.batch-study.v1", serving=records, controls=legacy, districts=distractors
    )
    args.out.write_text(
        json.dumps(data, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    if args.timings:
        transfer.save(args.timings, timings)
    print(
        "Verified",
        len(records),
        "batches,",
        sum(len(row["members"]) for row in records.values()),
        "members",
    )


if __name__ == "__main__":
    main()

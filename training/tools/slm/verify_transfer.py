"""Replay the archived CPU calculation and validate all final tensor artifacts."""

from __future__ import annotations

import argparse
import itertools
import json
import tempfile
from pathlib import Path

import torch
from safetensors.torch import load_file

from bcir.hosted.training.pipeline import TrainingPipelineLedger
from slm import prealign as a
from slm import transfer as t


def read(path):
    return json.loads(path.read_bytes())


def verify_reader(directory, root):
    report = read(directory / "transfer.json")
    trained = read(directory / "reader.json")
    model = t.HostedSmallModel(t.SmallModelSpec("mlp", 4, 16, 2))
    model.load_state_dict({k: torch.tensor(v) for k, v in trained["weights"].items()})
    model.eval().requires_grad_(False)
    a.require(
        t._module_digest(model) == report["weights"] == trained["report"]["model_sha256"],
        "reader tensor mismatch",
    )
    a.require(report["generation"] == a.rp.GENERATION, "unexpected UC generation")
    rows = a.rp.records(root / "uc")
    frozen = t.frozen_reader(directory / "reader.json", report["weights"])
    reg = t.sources.Registry(root / "service")
    captures, queries = t.fixture("Greek", 0)
    pub = t.ingest(reg, captures, 1, a.rp.GENERATION)
    auth = t.reader(reg, pub, lambda: 1).index.authority
    service = t.rag.Reader(pub, auth, propose=frozen)
    for subject, relation, gold in queries:
        a.require(service.ask(subject, relation, mode="dense").value == gold, "served reader drift")
    a.require(service.ask("unseen", "unknown").value is None, "unsupported answer")
    for lang in ("Latin", "Greek"):
        fresh = t.run(root / lang, root, lang, model, rows)
        old = report[lang]
        for kind, epoch in itertools.product(t.KINDS, (0, 1)):
            name = f"{lang}-{epoch}-{kind}.tsv"
            a.require((root / name).read_bytes() == (directory / name).read_bytes(), name)
        for panel in ("denials", "cases"):
            name = f"{lang}-{panel}.json"
            before, after = read(directory / name), read(root / name)
            if panel == "cases":
                a.require(t.summarize(before) == old["arms"], "aggregate differs")
                for r in before + after:
                    for k in ("retrieval_ns", "read_and_replay_ns"):
                        a.require(r.pop(k) > 0, "bad latency")
            a.require(before == after, f"{name} replay drift")
        for arm in fresh["arms"]:
            for stats in (fresh, old):
                stats["arms"][arm].pop("median_ms")
        a.require(fresh == old, "retrieval summary differs")


def verify_alignment(directory, root):
    rows, train, held, targets = a.prepare(root / "uc")
    expected = dict(train_count=len(train[0]), pairs=targets)
    a.require(read(directory / "targets.json") == json.loads(json.dumps(expected)), "target drift")
    summary = read(directory / "summary.json")
    names = set()
    for seed in (101, 202, 303):
        report = read(directory / f"router-{seed}.json")
        router = t.HostedSmallModel(t.SmallModelSpec(**report["spec"]))
        router.load_state_dict(load_file(directory / f"router-{seed}.safetensors"))
        teacher = t._module_digest(router)
        a.require(teacher == report["report"]["model_sha256"], "router digest")
        emb = a.adapter(rows, a.data.TOKENIZER)
        prediction = router(a.tabular(emb, held[0])).argmax(-1)
        a.require(
            prediction.tolist() == report["prediction"]
            and int((prediction == held[1]).sum()) == report["correct"],
            "router predictions",
        )
        for mode, routing in itertools.product(("off", "true", "shuffled"), ("direct", "routed")):
            name = f"{seed}-{mode}-{routing}"
            names.add(name)
            run = read(directory / f"{name}.json")
            (row,) = [s for s in summary if s["run"] == name]
            ledger = TrainingPipelineLedger.from_json(a.canonical_json(run.pop("ledger")))
            a.require(
                ledger.digest == run.pop("ledger_sha256")
                and ledger.records[-1].stage == "prealign",
                "ledger mismatch",
            )
            last = ledger.records[-1]
            a.require(last.report_sha256 == a.sha256_text(a.canonical_json(run)), "report mismatch")
            a.require(
                run["recipe"]["teacher"] == (teacher if routing == "routed" else None),
                "wrong router binding",
            )
            model = a.Alignment(rows, a.data.TOKENIZER)
            model.load_state_dict(load_file(directory / f"{name}.safetensors"))
            a.require(
                t._module_digest(model) == run["model"] == last.output_sha256 == row["model"],
                "tensor mismatch",
            )
            real = torch.tensor([i for i, feature in enumerate(rows) if feature])
            perm = torch.arange(len(rows))
            perm[real] = real[
                torch.randperm(len(real), generator=torch.Generator().manual_seed(seed + 1))
            ]
            stats = a.stats(model, held, mode, perm)
            a.require(
                stats == run["held"]
                and row["correct"] == stats["route_correct"]
                and row["record_correct"] == stats["record_correct"]
                and row["record_total"] == stats["record_total"]
                and row["mae"] == stats["mean_absolute_error"]
                and row["n"] == len(held[0])
                and row["resume"] is True,
                "held-out result mismatch",
            )
    a.require(len(names) == len(summary) == 18, "incomplete panel")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        a.rp.generation.publish(root / "uc")
        verify_reader(directory, root)
        verify_alignment(directory / "prealign", root)
    print("Verified 768 retrieval cases, 160 denials, three routers and 18 prealign checkpoints")


if __name__ == "__main__":
    main()

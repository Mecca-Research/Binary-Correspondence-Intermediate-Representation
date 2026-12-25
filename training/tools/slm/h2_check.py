"""Re-score A2 from per-item outputs. Refuse unpaired data, stale weights and incomplete runs."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np

import h2_bytes as b
import h2_transfer as t
from h2_native import digest, require, sha
from h2_recall import SEEDS


def read(path):
    return json.loads(path.read_bytes())


def lines(path):
    return [json.loads(row) for row in path.read_bytes().splitlines()]


def save(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def checkpoint(folder, meta):
    p = folder / "final.npz"
    require(sha(p) == meta["checkpoint"], "checkpoint digest")
    with np.load(p, allow_pickle=False) as weights:
        x = weights["backbone" if "final" in meta else "weights"]
        require(x.shape == (meta["params"],) and np.isfinite(x).all(), "model shape")
        require(
            digest(x) == (meta["final"][1] if "final" in meta else meta["weight_digest"]),
            "backbone digest",
        )
        if "features" in weights:
            require(
                weights["features"].shape == (t.f.F + 31, t.D)
                and np.isfinite(weights["features"]).all(),
                "feature checkpoint",
            )


def transfer(root):
    protocol = read(root / "protocol.json")
    require(protocol["schedule"] == [list(j) for j in t.schedule()], "transfer plan")
    pins = t.binding(root)
    tests = read(root / "split.json")
    parts = [set(p["scalars"]) for p in tests.values()]
    require(sum(map(len, parts)) == len(set.union(*parts)), "prealignment leakage")
    require(
        {r["scalar"] for r in t.probe() if r["kind"] != "clean"} <= set(tests["test"]["scalars"]),
        "locked characters",
    )
    initial = defaultdict(set)
    paired = defaultdict(set)
    for s in SEEDS:
        require(
            np.array_equal(np.load(root / f"{s}.npy", allow_pickle=False), t.frames(s)),
            "ASCII stream",
        )
    summary = []
    for seed, arch, mode in t.schedule():
        d = root / f"{seed}-{arch}-{mode}"
        meta = read(d / "run.json")
        checkpoint(d, meta)
        require(
            meta["inputs"] == pins
            and (meta["seed"], meta["architecture"], meta["mode"]) == (seed, arch, mode),
            "inputs",
        )
        require(meta["mixers"] == {"B1": "QQQQ", "H1": "DDDM"}[arch], "partial cycle")
        initial[seed, arch].add(tuple(meta["initial"]))
        log = lines(d / "steps.jsonl")
        frozen = 16 if mode.startswith("staged") else 0
        require(
            [s["update"] for s in log] == list(range(1, 81))
            and meta["steps"] == meta["final"][0] == 80 - frozen,
            "budget",
        )
        if frozen:
            require(meta["initial"] == meta["after_align"], "backbone moved")
            if mode in ("staged", "staged-zero"):
                paired[seed, arch].add(meta["checkpoint"])
        for i, s in enumerate(log):
            require(
                s["frozen"] == (i < frozen) and ("lm_loss" in s) == (i >= frozen), "update order"
            )
            gate = (
                0.25 * min(1.0, max(i - frozen, 0) / 15.0)
                if frozen
                else (0.25 if mode == "joint" else 0.0)
            )
            require(s["gate"] == gate, "gate")
            if mode != "off":
                require(s["feature_lr"] == (0.003 if i < frozen else 0.3 * 0.003), "feature rate")
                require(("gc" in s) == ("noaux" not in mode and i >= frozen), "auxiliary condition")
                if i < 16:
                    require(set(s["alignment"]) == {"skeleton", "uca_l1", "gc"}, "alignment loss")
            require(
                all(np.isfinite(v) for v in s.values() if isinstance(v, float)), "nonfinite history"
            )
        pred = lines(d / "predictions.jsonl")
        for q, row in zip(t.probe(), pred, strict=True):
            require(all(row[key] == v for key, v in q.items()), "changed question")
            require(
                row["pred"] == int(np.argmax(row["logits"])) and len(row["logits"]) == q["classes"],
                "answer",
            )
            require(row["zeroed"] == ("zero" in mode and ord(q["scalar"]) >= 128), "fallback")
            require(row["cache_error"] <= meta["max_cache_error"] < 0.002, "cache")
        scores = t.scores(pred)
        require(meta["scores"] == scores, "scores")
        summary.append(
            dict(
                seed=seed,
                architecture=arch,
                mode=mode,
                **scores,
                seconds=meta["seconds"],
                cache_error=meta["max_cache_error"],
            )
        )
    require(
        all(len(g) == 1 for g in [*initial.values(), *paired.values()]),
        "paired initial/final weights",
    )
    return summary


def tokenizer(root):
    pins = b.inputs(root)
    summary = []
    initialization = defaultdict(set)
    orders = defaultdict(set)
    names = ("dev", "general", "tech", *b.CHALLENGE)
    for seed in SEEDS:
        for rate in b.RATES:
            for kind in ("raw", "v2"):
                d = root / f"{kind}-{seed}-{rate}"
                m = read(d / "run.json")
                checkpoint(d, m)
                require(
                    m["inputs"] == pins
                    and (m["seed"], m["lr"], m["tokenizer"]) == (seed, rate, kind),
                    "tokenizer inputs",
                )
                initialization[seed].add(tuple(m["initial"]))
                log = lines(d / "steps.jsonl")
                order = tuple(i for r in log for i in r["rows"])
                require(sorted(order) == list(range(512)) and len(log) == 64, "train coverage")
                orders[seed].add(order)
                scores = {}
                for k in names:
                    _, y, mask, counts = b.data(root, kind, k)
                    data = read(root / f"{k}.json")
                    preds = lines(d / f"{k}.jsonl")
                    require(len(data) == len(preds) == 64, "test size")
                    total = 0
                    for i, r in enumerate(preds):
                        require(
                            i == r["sample"] and r["bytes"] == counts[i] == len(data[i].encode()),
                            "byte denominator",
                        )
                        require(
                            r["target"] == y[i, : int(mask[i].sum())].tolist()
                            and len(r["bits"]) == len(r["target"]),
                            "target coverage",
                        )
                        total += sum(r["bits"])
                    scores[k] = total / int(counts.sum())
                    require(
                        abs(scores[k] - (m["dev"] if k == "dev" else m["test"][k])) < 1e-12, "BPB"
                    )
                summary.append(dict(seed=seed, tokenizer=kind, lr=rate, **scores))
    require(
        all(len(g) == 1 for g in [*orders.values(), *initialization.values()]),
        "initialization or order",
    )
    for kind, best in read(root / "selection.json").items():
        dev = {
            rate: statistics.mean(
                r["dev"] for r in summary if r["lr"] == rate and r["tokenizer"] == kind
            )
            for rate in b.RATES
        }
        require(min(dev, key=dev.get) == best, "development selection")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("transfer", "bytes", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    primary = transfer(args.transfer)
    trials = tokenizer(args.bytes)
    args.out.mkdir(parents=True, exist_ok=True)
    save(args.out / "transfer.csv", primary)
    save(args.out / "tokenizer.csv", trials)
    print(f"Verified {len(primary)} transfer and {len(trials)} tokenizer runs")

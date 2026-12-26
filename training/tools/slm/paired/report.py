"""Rebuild paired summaries from the published measurements, without executing the C engine."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, median

from paired import FILES, ORDER, check, save, sha
from selector import features, shapes

ARMS = {0: "GQA4", 4: "MPK4", 8: "MPK8"}
SEEDS = [101, 202, 303]
LENGTHS = [256, 512, 1024, 4096]


def read(path):
    return json.loads(path.read_bytes())


def lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def fit(path, tag, steps):
    meta = read(path / "fit.json")
    seed, h = map(int, tag.split("-"))
    check(
        meta["seed"] == seed
        and meta["heads"] == (h or 4)
        and meta["mpk_layers"] == (2 if h else 0)
        and meta["groups"] == 2
        and meta["steps"] == steps
        and meta["tokens"] == steps * 4096
        and meta["resume_exact"] is True,
        path,
    )
    check(
        sha(path / "final.bin") == (path / "fit.sha256").read_text(encoding="ascii").split()[0],
        path,
    )
    with (path / "steps.csv").open(encoding="ascii") as f:
        rows = list(csv.DictReader(f))
    check([int(r["step"]) for r in rows] == list(range(1, steps + 1)), path)
    for r in rows:
        check(
            all(math.isfinite(float(x)) for x in r.values())
            and 0 <= int(r["correct"]) <= int(r["scored"]) <= 4096,
            path,
        )
    check(abs(float(rows[-1]["elapsed_s"]) - meta["seconds"]) < 1e-5, path)
    return meta, [(r["lr"], r["scored"]) for r in rows]


def eval_metrics(row, stats):
    t = row["T"]
    key = Path(row["file"]).stem
    n, c, d = row["n"], row["correct"], row["scored"]
    check(key.endswith(f"_{t}") and 0 <= c <= d and 0 <= row["exact"] <= n, key)
    stats[key] = c / d
    stats[key + "_exact"] = row["exact"] / n
    if key.startswith("value_swap"):
        check(
            d == n * 4
            and row["updated"] + row["stale"] <= 2 * n
            and 0 <= c - row["updated"] <= 2 * n,
            key,
        )
        stats[key + "_updated"] = row["updated"] / (2 * n)
        stats[key + "_stale"] = row["stale"] / (2 * n)
        stats[key + "_unchanged"] = (c - row["updated"]) / (2 * n)
    if key.startswith("query_change"):
        check(n == d and n % 2 == 0 and 2 * row["pairs_correct"] <= c, key)
        stats[key + "_both"] = row["pairs_correct"] / (n / 2)
    if key.startswith("passkey"):
        bins = row["passkey_depth"]
        check(
            len(bins) == 10
            and n * 5 == d
            and sum(b for _, b in bins) == n
            and sum(a for a, _ in bins) == row["exact"],
            key,
        )
        for j, (hits, total) in enumerate(bins):
            stats[key + f"_depth_{j}"] = hits / total
    if key.startswith(("order", "fixed127")):
        check(d == n * (127 if key.startswith("fixed127") else (t - 2) // 2), key)


def timings(rows, t, stats, policy):
    cache = [r for r in rows if r["kind"] == "cache" and r["T"] == t]
    check(sorted((x["prompt"], x["fp16"]) for x in cache) == [(0, 0), (0, 1), (1, 0), (1, 1)], t)
    for mode in (0, 1):
        batch = [r for r in cache if r["fp16"] == mode]
        us = sorted(x for r in batch for x in r["steps_us"])
        check(len(us) == 64 and min(us) > 0, t)
        key = ("fp16" if mode else "fp32") + f"_{t}_"
        stats[key + "top1_changes"] = sum(r["top1_changes"] for r in batch)
        stats[key + "max_error"] = max(r["max_logit_error"] for r in batch)
        stats[key + "prefill_ms"] = mean(r["prefill_ms"] for r in batch)
        stats[key + "first_logits_ms"] = mean(r["init_ms"] + r["prefill_ms"] for r in batch)
        stats[key + "p50_us"] = median(us)
        stats[key + "p95_us"] = us[math.ceil(0.95 * len(us)) - 1]
        stats[key + "tok_s"] = 1e6 / mean(us)
    fw = [r for r in rows if r["kind"] == "forward" and r["T"] == t]
    check(
        sorted((x["prompt"], x["trial"]) for x in fw)
        == [(p, i) for p in range(2) for i in range(6)],
        t,
    )
    for r in fw:
        check(r["policy"] == int(r["trial"] in (1, 2, 5)) and r["ms"] > 0, t)
    warm = [r for r in fw if r["trial"] >= 2]
    picked = [r for r in warm if r["policy"]]
    key = f"dense_{t}_"
    stats[key + "stock_ms"] = median(r["ms"] for r in warm if not r["policy"])
    stats[key + "pick_ms"] = median(r["ms"] for r in picked)
    stats[key + "speedup"] = stats[key + "stock_ms"] / stats[key + "pick_ms"]
    for op in ("asm", "c", "fallback"):
        stats[key + op] = mean(x[op] for x in picked)
    calls = picked[0]["calls"]
    check(all(x["calls"] == calls for x in picked), t)
    check(sum(n for i, n in calls if policy[i]["pick"]) == stats[key + "asm"], t)
    check(sum(n for i, n in calls if not policy[i]["pick"]) == stats[key + "c"], t)
    stats[key + "overrides"] = sum(n for i, n in calls if policy[i]["pick"] != policy[i]["stock"])
    for field in ("stock", "pick"):
        stats[key + "predicted_" + field + "_ms"] = (
            sum(policy[i]["predicted_ns"][policy[i][field]] * n for i, n in calls) / 1e6
        )
    if t == 256:
        check(stats[key + "asm"] + stats[key + "c"] > 0, "model never used the table")


def audit_selector(costs, header):
    """Independently replay the fitted policy with scalar math and the published votes."""
    table = []
    rows = costs["held_out"]
    for r in rows:
        shape = r["shape"]
        z = [
            (x - c) / s
            for x, c, s in zip(features(shape), costs["center"], costs["scale"], strict=True)
        ]
        predicted = [
            math.exp(b + math.fsum(x * w[i] for x, w in zip(z, costs["coefficients"], strict=True)))
            for i, b in enumerate(costs["intercept"])
        ]
        check(
            all(
                math.isclose(a, b, rel_tol=1e-9)
                for a, b in zip(predicted, r["predicted_ns"], strict=True)
            ),
            shape,
        )
        action = (
            r["stock"]
            if max(predicted) < 1.05 * min(predicted)
            else int(predicted[1] < predicted[0])
        )
        check(action == r["pick"], shape)
        table.append("    {" + ", ".join(map(str, (*shape, action))) + "},")
    check(header == ("\n".join(table) + "\n").encode("ascii"), "selector header")
    best = sum(min(r["median"]) for r in rows)
    for field in ("stock", "pick"):
        score = costs["score"][field]
        selected = [r["median"][r[field]] for r in rows]
        check(
            score["ns"] == sum(selected)
            and score["regret"] == sum(selected) / best - 1
            and score["wins"]
            == sum(ns == min(r["median"]) for ns, r in zip(selected, rows, strict=True)),
            field,
        )


def report(folder):
    inputs = read(folder / "inputs.json")["files"]
    check(all(inputs[k] == v for k, v in FILES.items()), "source pins")
    suite = {k for k in inputs if k.endswith(".rcl") and not k.startswith("seed")}
    check(len(suite) == 31, "suite size")
    costs = read(folder / "costs.json")
    for group, geometry in zip(("calibration", "held_out"), shapes(), strict=True):
        check([tuple(r["shape"]) for r in costs[group]] == geometry, group)
        for r in costs[group]:
            check(
                [median(v) for v in r["ns"]] == r["median"] and all(len(v) == 9 for v in r["ns"]),
                group,
            )
    check(inputs["choices.h"] == sha(folder / "choices.h"), "choice table")
    audit_selector(costs, (folder / "choices.h").read_bytes())
    results = {}
    schedules = {}
    for tag in ORDER:
        p = folder / tag
        byte = folder / ("byte-" + tag)
        model, schedule = fit(p, tag, 650)
        other, bs = fit(byte, tag, 100)
        check(
            (schedule, bs) == schedules.setdefault(model["seed"], (schedule, bs)),
            "unpaired schedules",
        )
        stats = {
            k: model[k]
            for k in (
                "non_embedding",
                "params",
                "ff",
                "state_4k_fp16_bytes",
                "state_4k_fp32_bytes",
                "train_tok_s",
                "vmhwm_kib",
            )
        }
        stats["byte_train_tok_s"] = other["train_tok_s"]
        check(model["params"] == other["params"], tag)
        (test,) = lines(byte / "eval.jsonl")
        check(test["file"] == "bytes_test.rcl" and test["scored"] == 32768, tag)
        stats["held_bpb"] = test["loss"] / math.log(2)
        stats["byte_accuracy"] = test["correct"] / test["scored"]
        rows = lines(p / "eval.jsonl")
        evals = [r for r in rows if r["kind"] == "eval"]
        check(len(evals) == len(suite) and {r["file"] for r in evals} == suite, tag)
        for r in evals:
            eval_metrics(r, stats)
        for t in LENGTHS:
            timings(rows, t, stats, costs["held_out"])
        results[tag] = stats
    for seed in SEEDS:
        # Equal-time token exposure only. Quality is measured at equal tokens.
        elapsed = {}
        for h in ARMS:
            key = f"{seed}-{h}"
            with (folder / key / "steps.csv").open(encoding="ascii") as f:
                elapsed[key] = [float(r["elapsed_s"]) for r in csv.DictReader(f)]
        budget = min(v[-1] for v in elapsed.values())
        for key, curve in elapsed.items():
            results[key]["common_seconds"] = budget
            results[key]["common_time_tokens"] = 4096 * sum(x <= budget for x in curve)
    means, deltas = {}, {}
    for h, arm in ARMS.items():
        means[arm] = {}
        if h:
            deltas[arm] = {}
        for k in results["101-0"]:
            v = [results[f"{s}-{h}"][k] for s in SEEDS]
            means[arm][k] = mean(v)
            if h:
                diff = [x - results[f"{s}-0"][k] for x, s in zip(v, SEEDS, strict=True)]
                deltas[arm][k] = dict(values=diff, mean=mean(diff), low=min(diff), high=max(diff))
    save(
        folder / "summary.json",
        dict(seeds=SEEDS, runs=results, means=means, minus_gqa=deltas, kernels=costs["score"]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    report(parser.parse_args().work)

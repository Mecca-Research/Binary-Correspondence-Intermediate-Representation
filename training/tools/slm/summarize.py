"""Reconcile step receipts, checkpoint bytes and every saved prediction. Pair by seed."""

from __future__ import annotations

import csv
import json
import math
import os
import statistics as st
from pathlib import Path

import numpy as np

from checkpoints import load_weights
from evaluate import metrics
from native import write_json
from train import ARMS, PROTOCOL, SEEDS, digest


def read(path):
    return json.loads(path.read_bytes())


def interval(values):
    if len(values) != 3:
        raise ValueError("this design fixes three paired seeds")
    mean = st.mean(values)
    sd = st.stdev(values)
    radius = 4.302652729749464 * sd / math.sqrt(3)
    return dict(mean=mean, sd=sd, low=mean - radius, high=mean + radius, paired=values)


def row(run, when, data, stress):
    meta = read(run / "config.json")
    fit = read(run / "training.json")
    test = read(run / "evaluation.json")[when]
    lines = [json.loads(s) for s in (run / "steps.jsonl").read_bytes().splitlines()]
    total = PROTOCOL["steps"]
    if len(lines) != total or not fit["resume"]["exact"]:
        raise ValueError("incomplete training history")
    schedule = []
    for i, obs in enumerate(lines, 1):
        if (
            obs["step"] != i
            or obs["tokens"] != i * 1024
            or not all(math.isfinite(obs[k]) for k in ("loss", "grad_norm", "rms"))
        ):
            raise ValueError("step integrity")
        schedule.append(obs["windows"])
    if digest(np.array(schedule, dtype=np.int64)) != meta["schedule"]:
        raise ValueError("unexpected batch order")
    stop = total if when == "final" else fit["wall"]["step"]
    wall = sum(s["step_s"] for s in lines[:stop])
    if (
        when == "wall"
        and not wall - lines[stop - 1]["step_s"] < PROTOCOL["wall_seconds"] <= wall + 1e-8
    ):
        raise ValueError("budget mismatch")
    if when == "final" and (
        abs(wall - fit["train_s"]) > 1e-6 or fit["params_m_v"][0] != fit["final"]["sha256"]
    ):
        raise ValueError("final receipt mismatch")
    load_weights(run, when)
    record = dict(
        seed=meta["seed"],
        arm=meta["arm"],
        when=when,
        steps=stop,
        seconds=wall,
        tokens=1024 * stop,
        train_tps=1024 * stop / wall,
        eval_tps=test["eval_tokens_s"],
        train_last20_ce=st.mean(s["loss"] for s in lines[stop - 20 : stop]),
    )
    with np.load(run / (when + "_predictions.npz"), allow_pickle=False) as preds:
        all_scores = []
        for name in (
            ("research", "systems", "stress") if when == "final" else ("research", "systems")
        ):
            expected = stress if name == "stress" else data["test_" + name]
            parts = {k: preds[name + "_" + k] for k in ("target", "rank", "nll", "top", "logp")}
            targets = parts["target"]
            if not np.array_equal(targets, expected[:, 1:].ravel()):
                raise ValueError("predictions do not cover the same target bytes")
            good = parts["top"] == targets[:, None]
            if not np.array_equal(good.any(axis=1), parts["rank"] <= 5) or not np.array_equal(
                good[:, 0], parts["rank"] == 1
            ):
                raise ValueError("rank mismatch")
            if not np.allclose(parts["logp"][good], -parts["nll"][good.any(axis=1)], atol=1e-5):
                raise ValueError("probability mismatch")
            result = metrics(parts, data["lengths"], data["nonascii"])
            if result != test[name]:
                raise ValueError("aggregate mismatch")
            record[name + "_bpb"] = result["bpb"]
            record[name + "_top1"] = result["top1_pct"]
            if name != "stress":
                all_scores.append(parts)
            else:
                record["stress_nonascii_top1"] = (
                    100 * result["nonascii_correct"] / result["nonascii_count"]
                )
        joint = {k: np.concatenate([s[k] for s in all_scores]) for k in ("target", "rank", "nll")}
        pooled = metrics(joint, data["lengths"], data["nonascii"])
        if pooled != test["pooled"]:
            raise ValueError("pooled disagreement")
        record.update(
            top1=pooled["top1_pct"],
            top5=pooled["top5_pct"],
            ce=pooled["ce"],
            bpb=pooled["bpb"],
            ppl=pooled["ppl"],
            nonascii_top1=100 * pooled["nonascii_correct"] / pooled["nonascii_count"],
        )
    if when == "final":
        decode = test["decode"]
        record.update(
            decode_tps=decode["decode_tokens_s"],
            prefill_tps=decode["prefill_tokens_s"],
            p95_ms=decode["p95_ms"],
            rss_mib=fit["peak_rss_kib"] / 1024,
            setup_s=fit["setup_s"],
            checkpoint_s=fit["final"]["seconds"],
            optimizer_s=sum(s["optimizer_s"] for s in lines),
            max_grad=max(s["grad_norm"] for s in lines),
        )
    return record


def summarize(out):
    data = np.load(out / "data.npz", allow_pickle=False)
    stress = np.load(out / "stress.npz", allow_pickle=False)["windows"]
    rows = []
    for seed in SEEDS:
        controls = []
        for arm in ARMS:
            run = out / f"{seed}-{arm}"
            meta = read(run / "config.json")
            if (meta["seed"], meta["arm"]) != (seed, arm):
                raise ValueError("wrong run")
            controls.append(
                tuple(meta[k] for k in ("initial", "schedule", "protocol", "data", "engine"))
            )
            for when in ("final", "wall"):
                rows.append(row(run, when, data, stress))
        if len(set(controls)) != 1:
            raise ValueError("unpaired initialization or inputs")
    with (out / "by_seed.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for when in ("final", "wall"):
        group = {arm: [r for r in rows if r["arm"] == arm and r["when"] == when] for arm in ARMS}
        stats = {}
        for key in group["plain"][0]:
            if key in ("seed", "arm", "when"):
                continue
            values = {arm: [r[key] for r in records] for arm, records in group.items()}
            paired = {}
            for control in ("plain", "shuffle"):
                paired[control] = interval(
                    [u - b for u, b in zip(values["unicode"], values[control], strict=True)]
                )
            stats[key] = dict(
                mean={k: st.mean(v) for k, v in values.items()},
                sd={k: st.stdev(v) for k, v in values.items()},
                unicode_minus=paired,
            )
        summary[when] = stats
    final = summary["final"]
    tests = {
        "top1_" + c: final["top1"]["unicode_minus"][c]["low"] > 0.5 for c in ("plain", "shuffle")
    }
    for name in ("research_bpb", "systems_bpb"):
        tests[name] = final[name]["unicode_minus"]["plain"]["high"] <= 0.01
    for name in ("train_tps", "decode_tps"):
        v = final[name]["mean"]
        tests[name] = v["unicode"] >= 0.95 * v["plain"]
    summary["screen"] = dict(gates=tests, passed=all(tests.values()))
    write_json(out / "summary.json", summary)
    print(json.dumps(summary["screen"]))


if __name__ == "__main__":
    summarize(Path(os.environ["OUT"]).resolve())

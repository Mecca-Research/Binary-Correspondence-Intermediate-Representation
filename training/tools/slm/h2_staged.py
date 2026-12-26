"""Paired category-loss x continuation-input follow-up on fresh UC-8b characters."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

import h2_transfer as t
import h2_features as f
from h2_native import Engine, V, build, digest, require, sha, write_json

SEEDS = (404, 505, 606)
FITS = ("staged", "staged-noaux")


def holdout():
    """Exclude the whole old question bank. Fix labels before constructing any triples."""
    sec, uca = f.security.build(), f.collate.build()
    excluded = set("".join("".join(g) for g in f.BANK.values()))
    questions = []
    for component, kind in enumerate(("skeleton", "uca_l1")):
        keys = [{f.keys(c, sec, uca)[component] for c in group} for group in f.ASCII[:2]]
        require(keys[0].isdisjoint(keys[1]), "ambiguous ASCII label")
        for label, anchors in enumerate(keys):
            pool = [
                chr(i)
                for i in range(128, 0x590)
                if sec.ltr[i]
                and chr(i) not in excluded
                and f.keys(chr(i), sec, uca)[component] in anchors
            ]
            require(len(pool) >= 24, "insufficient candidates")
            for c in sorted(pool, key=lambda x: digest(b"staged-v1/" + x.encode()))[:24]:
                excluded.add(c)
                questions.append(
                    dict(
                        kind=kind,
                        scalar=c,
                        label=label,
                        classes=2,
                        tokens=[*(4 + b for b in c.encode()), 62, 36],
                    )
                )
    return questions


def evaluate(net, folder, questions, signature):
    meta = json.loads((folder / "run.json").read_bytes())
    net.start(meta["architecture"], meta["seed"])
    w = t.restore(net, folder, meta["checkpoint"], signature)
    seen = np.zeros(V, bool)
    seen[meta["seen"]] = True
    require(not seen[132:196].any(), "continuation token in training")
    answers = []
    for zero in (False, True):
        pred, drift = t.assess(net, w, seen, "staged-zero" if zero else "staged", {}, questions)
        require(all(p["zeroed"] == zero for p in pred), "unexpected zeroing")
        for task in ("skeleton", "uca_l1"):
            group = [p for p in pred if p["kind"] == task]
            require(len(group) == 48, "incomplete group")
            answers.append(
                dict(
                    arch=meta["architecture"],
                    seed=meta["seed"],
                    category=meta["mode"] == "staged",
                    zero=zero,
                    task=task,
                    n=len(group),
                    correct=sum(p["pred"] == p["label"] for p in group),
                    full=sum(p["unrestricted"] == 52 + p["label"] for p in group),
                    byte_top5=sum(p["tokens"][1] in p["byte_top5"] for p in group),
                    max_cache_error=drift,
                )
            )
        t.jsonlines(folder / ("zero.jsonl" if zero else "keep.jsonl"), pred)
    require(digest(net.weights) == meta["final"][1], "weight drift")
    net.c.a2_stop()
    return answers


def study(net, out):
    questions = holdout()
    locked = {q["scalar"] for q in questions}
    parts = f.split(locked)
    require(
        len(locked) == 96 and all(locked.isdisjoint(parts[k]["scalars"]) for k in ("train", "dev")),
        "evaluation leakage",
    )
    train, test = (f.table(net, parts[k]) for k in ("train", "test"))
    jobs = [(seed, arch, mode) for seed in SEEDS for arch in ("B1", "H1") for mode in FITS]
    write_json(
        out / "protocol.json",
        dict(
            seeds=SEEDS,
            schedule=jobs,
            questions=questions,
            prealign=f.ALIGN,
            steps=t.STEPS,
            peak=f.LR,
            feature_ratio=0.3,
            gate=0.25,
            ramp=16,
            driver=sha(Path(__file__)),
        ),
    )
    write_json(out / "split.json", parts)
    write_json(out / "probes.json", dict(fallback=t.probes(net), gradient=t.fd(net, train)))
    write_json(out / "selection.json", dict(margin=0.5, source="H2-A2 locked margin"))
    for seed in SEEDS:
        np.save(out / f"{seed}.npy", t.frames(seed))
    signature = t.binding(out)
    results = []
    for job in jobs:
        t.run(net, out, job, 0.5, train, test, {}, signature)
        folder = out / "-".join(map(str, job))
        results.extend(evaluate(net, folder, questions, signature))
    write_json(out / "fresh.json", results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("peer", "bundle", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        net = Engine(build(args.peer, Path(tmp), args.out), args.peer, args.bundle, args.out)
        try:
            study(net, args.out)
        finally:
            net.close()


if __name__ == "__main__":
    main()

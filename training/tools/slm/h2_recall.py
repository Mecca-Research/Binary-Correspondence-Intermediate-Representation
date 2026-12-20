"""Reproduce the H2-A0 mixer diagnostic using the pinned #243 engine and BCIR CPU units."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import statistics
import subprocess
import tempfile
from pathlib import Path

from native import HERE, ROOT, sha, write_json
from train import fingerprint

PEER = "7eb944250eb344d4aa719adbce5783c6d4c08fef"
SOURCES = {
    "bcir_uc_slm_engine.c": "356fba6f5aed5d1db58256c08333a1e582ca3e96b757be61995b8dda990091a8",
    "bcir_uc_slm_mixers.c": "d34ad30772e7a985d6a358bde0f3a3a982b108a431f88fe6f506a53bb8be9abd",
    "bcir_uc_slm.h": "bea21c2b5dd5e56a8603d6f5d273963f4bed28617a64f99ebeca4dbcb3ee0ad8",
    "bcir_uc_tok_feat.h": "750fa3497a4cc6465bf4c626bae608af1be4e5d5a8e7249938c9e8566d57a4b9",
}
UNITS = "asm_avx2 tensor unicode uc_bpe uc_catalog uc_idna uc_segment asn1 bpe jer sha256 runtime".split()
SEEDS = (101, 202, 303)
TASKS = ("kv_single", "kv_4pair", "value_swap", "mqar_8")
# Depth, width and repeating block length. A zero period selects all-GQA.
RATIO = {
    "B1-ref": (4, 128, 0),
    "H1-ref": (4, 128, 4),
    "B1": (12, 64, 0),
    "D3M": (12, 64, 4),
    "D2M": (12, 64, 3),
    "D1M": (12, 64, 2),
}
CALIBRATION = {
    f"{label}-{depth}x{width}": (depth, width, period)
    for depth in (4, 12)
    for width in (64, 128)
    for label, period in (("B1", 0), ("H1", 4))
}
STAGES = {"ratio": RATIO, "calibration": CALIBRATION}


def schedule(arms):
    jobs = []
    names = list(arms)
    for i, seed in enumerate(SEEDS):
        for name in names[2 * i :] + names[: 2 * i]:
            depth, width, period = arms[name]
            jobs.append(
                dict(
                    seed=seed,
                    name=name,
                    depth=depth,
                    width=width,
                    period=period,
                    arm="OPT-H1" if period else "OPT-B1",
                )
            )
    return jobs


def build(peer, work, out):
    for name, digest in SOURCES.items():
        data = (peer / "src" / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"expected {PEER} source for {name}")
        (work / name).write_bytes(data)
    source = (work / "bcir_uc_slm_engine.c").read_text(encoding="utf-8")
    anchor = "((layer % 4u) == 3u)"
    if source.count(anchor) != 1:
        raise ValueError("unexpected mixer schedule")
    source = source.replace(anchor, "(layer % h2_period == h2_period - 1u)")
    bridge = HERE / "h2_recall.inc"
    unit = work / "probe.c"
    unit.write_text(
        "static unsigned h2_period;\n#define main archived_main\n"
        + source
        + "\n#undef main\n"
        + bridge.read_text(encoding="utf-8"),
        encoding="utf-8",
        newline="\n",
    )
    cc = os.environ.get("CC", "gcc")
    flags = ["-std=c11", "-O3", "-march=native", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror"]
    runtime = ROOT / "runtime/c"
    units = [runtime / f"bcir_{name}.c" for name in UNITS]
    binary = work / "recall"
    subprocess.run(
        [
            cc,
            *flags,
            "-I",
            str(runtime),
            str(unit),
            str(work / "bcir_uc_slm_mixers.c"),
            *map(str, units),
            "-lpthread",
            "-lm",
            "-o",
            str(binary),
        ],
        check=True,
    )
    write_json(
        out / "engine.json",
        dict(
            peer=PEER,
            sources=SOURCES,
            units={p.name: sha(p) for p in units},
            flags=flags,
            compiler=subprocess.check_output([cc, "--version"], text=True).splitlines()[0],
            translation_unit=sha(unit),
            binary=sha(binary),
            bridge=sha(bridge),
            hardware=fingerprint(),
            driver=sha(Path(__file__)),
        ),
    )
    return binary


def run_one(binary, out, *, name, seed, depth, width, period, arm):
    run = out / f"{seed}-{name}"
    run.mkdir()
    proc = subprocess.run(
        [str(binary), str(period or 4), str(seed), str(depth), arm, str(width)],
        cwd=run,
        capture_output=True,
        check=True,
    )
    lines = proc.stdout.splitlines(keepends=True)
    if len(lines) != 260 + 672 + 1:
        raise ValueError("incomplete run")
    for path, group in [("steps", lines[:260]), ("predictions", lines[260:-1])]:
        (run / f"{path}.jsonl").write_bytes(b"".join(group))
    row = json.loads(lines[-1])
    weights = run / "final.f32"
    if weights.stat().st_size != row["params"] * 4:
        raise ValueError("incomplete checkpoint")
    row["weights_sha256"] = sha(weights)
    (run / "final.f32.gz").write_bytes(
        gzip.compress(weights.read_bytes(), compresslevel=3, mtime=0)
    )
    weights.unlink()
    write_json(run / "run.json", row)
    print(seed, name, row["mixers"], row["params"], row["seconds"], flush=True)


def train(peer, out, arms):
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "schedule.json", schedule(arms))
    with tempfile.TemporaryDirectory() as tmp:
        binary = build(peer, Path(tmp), out)
        checks = {}
        for period in (4, 3, 2):
            cmd = subprocess.run([str(binary), str(period)], capture_output=True, check=False)
            record = json.loads(cmd.stdout)
            checks[period] = record
            write_json(out / "preflight.json", checks)
            if cmd.returncode or not record["all_pass"]:
                raise ValueError(f"period {period} engine check failed")
        for job in schedule(arms):
            run_one(binary, out, **job)


def summarize(out, arms):
    """Recompute macro recall from answer IDs and verify pairing and mixer counts."""
    if json.loads((out / "schedule.json").read_bytes()) != schedule(arms):
        raise ValueError("different run matrix")
    by_arm = {name: [] for name in arms}
    for seed in SEEDS:
        inputs = set()
        answers = set()
        for name, (depth, width, period) in arms.items():
            folder = out / f"{seed}-{name}"
            row = json.loads((folder / "run.json").read_bytes())
            block = "D" * (period - 1) + "M" if period else "Q"
            if (row["seed"], row["layers"], row["width"], row["mixers"]) != (
                seed,
                depth,
                width,
                block * (depth // len(block)),
            ):
                raise ValueError("unexpected layer schedule")
            # Count the recurrent matrices and convolution rings along with both cache kinds.
            sizes = {"D": (32 + 4) * width * 4, "M": 4096 * (width // 2) * 4, "Q": 4096 * width * 4}
            if (
                sum(sizes[k] for k in row["mixers"]) != row["mixer_state_4k"]
                or row["history_4k"] != 4096 * 9
            ):
                raise ValueError("state accounting mismatch")
            inputs.add((row["train_sha256"], row["eval_sha256"]))
            steps = [
                json.loads(line) for line in (folder / "steps.jsonl").read_bytes().splitlines()
            ]
            if [s["step"] for s in steps] != list(range(1, 261)) or not all(
                math.isfinite(s[k]) for s in steps for k in ("loss", "grad_norm", "seconds")
            ):
                raise ValueError("invalid training history")
            preds = [
                json.loads(line)
                for line in (folder / "predictions.jsonl").read_bytes().splitlines()
            ]
            queries = [
                (t, episode, position)
                for t in range(4)
                for episode in range(96)
                for position in ((36, 39, 42, 45) if t == 3 else (45,))
            ]
            if [(p["task"], p["episode"], p["position"]) for p in preds] != queries:
                raise ValueError("incomplete prediction set")
            if any(not (69 <= p["target"] <= 84 and 0 <= p["prediction"] < 256) for p in preds):
                raise ValueError("invalid value ID")
            answers.add(tuple(p["target"] for p in preds))
            with gzip.open(folder / "final.f32.gz", "rb") as f:
                data = f.read(4 * row["params"] + 1)
            if (
                len(data) != 4 * row["params"]
                or hashlib.sha256(data).hexdigest() != row["weights_sha256"]
            ):
                raise ValueError("checkpoint mismatch")
            scores = {
                key: statistics.mean(
                    p["prediction"] == p["target"] for p in preds if p["task"] == t
                )
                for t, key in enumerate(TASKS)
            }
            by_arm[name].append(
                dict(
                    seed=seed,
                    macro=statistics.mean(scores.values()),
                    distinct_predictions=len({p["prediction"] for p in preds}),
                    **scores,
                    **{
                        k: row[k]
                        for k in (
                            "mixer_state_4k",
                            "history_4k",
                            "params",
                            "active_params",
                            "mixers",
                            "ff",
                        )
                    },
                )
            )
        if len(inputs) != 1 or len(answers) != 1:
            raise ValueError("arms saw different episodes")
    result = {}
    for name, runs in by_arm.items():
        depth, width, _ = arms[name]
        baseline = next(by_arm[key][0] for key, shape in arms.items() if shape == (depth, width, 0))
        r = runs[0]
        mixer = baseline["mixer_state_4k"] / r["mixer_state_4k"]
        state = (baseline["mixer_state_4k"] + baseline["history_4k"]) / (
            r["mixer_state_4k"] + r["history_4k"]
        )
        means = {k: statistics.mean(x[k] for x in runs) for k in (*TASKS, "macro")}
        sd = statistics.stdev(x["macro"] for x in runs)
        result[name] = dict(
            runs=runs,
            mean=means,
            macro_sd=sd,
            mixer_compression=mixer,
            compression_with_history=state,
            collapsed_seeds=[x["seed"] for x in runs if x["distinct_predictions"] == 1],
            screen=(means["macro"] >= 0.5 and state >= 4),
        )
        print(name, round(100 * means["macro"], 3), round(state, 3))
    write_json(out / "summary.json", result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--peer", type=Path, help="Pinned Modular-AI #243 study directory. Omit to re-score only."
    )
    cli.add_argument("--out", type=Path)
    cli.add_argument("--stage", choices=STAGES, default="ratio")
    cli.add_argument("--plan", action="store_true", help="Print the job matrix without training.")
    args = cli.parse_args()
    arms = STAGES[args.stage]
    if args.plan:
        print(json.dumps(schedule(arms), indent=2))
    else:
        if not args.out:
            cli.error("set --out for training or scoring")
        if args.peer:
            train(args.peer.resolve(), args.out.resolve(), arms)
        summarize(args.out.resolve(), arms)

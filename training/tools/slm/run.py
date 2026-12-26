"""Reproduce the screen or decode from one of its archived FP32 checkpoints."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from native import HERE, Model, ROOT, build, sha
from train import ARMS, PROTOCOL, SEEDS, features


def run(script, *args):
    subprocess.run(
        [sys.executable, "-u", str(HERE / script), *map(str, args)], check=True, cwd=ROOT
    )


def generation(folder):
    subprocess.run(
        [
            sys.executable,
            str(HERE.parent / "unicode" / "generation.py"),
            "--publish",
            "--root",
            str(folder),
        ],
        check=True,
        cwd=ROOT,
    )


def reproduce(modular, out):
    if out.exists() and any(out.iterdir()):
        raise ValueError("choose a fresh output directory")
    os.environ.update(
        MODULAR=str(modular), OUT=str(out), OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1"
    )
    generation(out.parent / "slm-uc")
    build(modular, out)
    run("prepare.py")
    run("preflight.py")
    for seed, order in zip(SEEDS, PROTOCOL["order"], strict=True):
        for arm in order:
            run("train.py", seed, arm)
    run("evaluate.py")
    run("summarize.py")
    run("audit.py")


def generate(args):
    import numpy as np
    from checkpoints import load_weights
    from record_profile import UnicodeRecordInterface, records
    from train import digest

    archive = args.archive.resolve()
    run = archive / f"{args.seed}-{args.arm}"
    config = json.loads((run / "config.json").read_bytes())
    if (config["seed"], config["arm"]) != (args.seed, args.arm) or config["protocol"] != sha(
        HERE / "protocol.json"
    ):
        raise ValueError("checkpoint protocol mismatch")
    if sha(archive / "data.npz") != config["data"]:
        raise ValueError("feature archive digest mismatch")
    manifest = json.loads((archive / "data_manifest.json").read_bytes())
    if sha(archive / "tokenizer.json") != manifest["tokenizer_sha256"]:
        raise ValueError("tokenizer digest mismatch")
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        generation(work / "slm-uc")
        profile = UnicodeRecordInterface.from_json(
            (archive / "tokenizer.json").read_text(encoding="utf-8"), records(work / "slm-uc")
        )
        prompt = profile.encode(args.prompt.encode())
        if not prompt or args.tokens < 1 or len(prompt) + args.tokens > 256:
            raise ValueError("require a prompt and 1..256 tokens within the 256-token context")
        data = np.load(archive / "data.npz", allow_pickle=False)
        frozen = features(data, args.arm)
        if (None if frozen is None else digest(frozen)) != config["features"]:
            raise ValueError("feature identity mismatch")
        valid = data["valid"]
        build(args.modular.resolve(), work)
        net = Model(work, args.seed, frozen)
        net.params[:] = load_weights(run, args.when)
        for pos, tok in enumerate(prompt):
            logits = net.decode(tok, pos)
        ids = []
        for pos in range(len(prompt), len(prompt) + args.tokens):
            logits[~valid] = -np.inf
            tok = int(logits.argmax())
            ids.append(tok)
            logits = net.decode(tok, pos)
        net.close()
        print(json.dumps(dict(ids=ids, continuation=profile.bpe.decode(ids)), ensure_ascii=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--modular", type=Path, required=True, help="Modular-AI checkout with the pinned R1 sources"
    )
    mode = cli.add_subparsers(dest="mode", required=True)
    train = mode.add_parser("train")
    train.add_argument("--out", type=Path, required=True)
    demo = mode.add_parser("generate")
    demo.add_argument("--archive", type=Path, required=True)
    demo.add_argument("--arm", choices=ARMS, required=True)
    demo.add_argument("--seed", type=int, choices=SEEDS, default=101)
    demo.add_argument("--when", choices=["final", "wall"], default="final")
    demo.add_argument("--prompt", required=True)
    demo.add_argument("--tokens", type=int, default=48)
    args = cli.parse_args()
    if args.mode == "train":
        reproduce(args.modular.resolve(), args.out.resolve())
    else:
        generate(args)

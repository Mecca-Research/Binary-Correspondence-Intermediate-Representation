"""Reproduce the paired R0 screen and the isolated single-thread kernel experiment."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
from pathlib import Path

from selector import calibrate

HERE = Path(__file__).resolve().parent
RUNTIME = HERE.parents[3] / "runtime/c"
ARCHIVE = "0f12f9d6a302ffae5932adb40025ba15ca089180"
GENERATOR = "125c823429da97e53c48369e10a97fdf39a8ca0d"
STUDY = "BCIR Model Training/bcir-kv-hw-math-codesign-study/src"
FILES = {
    "bcir_kv_codesign_engine.c": "31f9958d486a6b71c985d5d5a0820ab7badc96dd919a3bb832ffff2773f50f4f",
    "bcir_kv_codesign_engine.h": "05530ad628f966c7ff64f188b232f324c06fad7911b89b5d5f4f3ec379d8adf3",
    "bcir_kv_train_cli.c": "c1967c945cfe107d0a20447ed7f56aae6754bf87702e8d940bd1b3f4f1a72b45",
    "recall_gen.c": "89505ac5502bf50bb25db80d678bb8bd3dbba0ffa87459b49a7264c78011495b",
}
ORDER = "101-0 101-8 202-8 202-0 303-0 303-8 101-4 202-4 303-4".split()
FLAGS = ["gcc", "-O3", "-std=c11", "-march=x86-64-v3", "-ffp-contract=off", "-I.", f"-I{RUNTIME}"]
OBJECTS = ["local_engine.o", "bcir_asm_avx2.o", "bcir_tensor.o"]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(path, doc):
    path.write_text(
        json.dumps(doc, sort_keys=True, allow_nan=False, indent=2) + "\n",
        encoding="ascii",
        newline="\n",
    )


def check(ok, what):
    if not ok:
        raise ValueError(str(what))


def run(folder, *args, stdout=None):
    subprocess.run(list(map(str, args)), cwd=folder, stdout=stdout, check=True)


def source(path):
    text = path.read_text(encoding="utf-8")
    start = "kv_model_cfg kv_build_cfg("
    shape = "    /* MLA latent defaults"
    check(text.count(shape) == text.count(start) == 1, "engine changed")
    return text.replace(start, "unsigned study_heads = 8;\n" + start).replace(
        shape,
        "    if (arm == KV_ARM_MPK_GQA) { cfg.heads = study_heads; cfg.kv_heads = 2; cfg.hd = d / study_heads; }\n"
        + shape,
    )


def build(folder, program):
    extra = ["-Wl,--wrap=bcir_asm_avx2_mm_select_pool"] if program == "evaluate" else []
    run(
        folder,
        *FLAGS,
        "-x",
        "c",
        HERE / (program + ".inc"),
        "-x",
        "none",
        *OBJECTS,
        *extra,
        "-lm",
        "-pthread",
        "-o",
        program,
    )


def prepare(folder, modular):
    folder.mkdir(parents=True)
    for name, digest in FILES.items():
        spec = (
            f"{ARCHIVE}:{STUDY}/{name}"
            if name != "recall_gen.c"
            else f"{GENERATOR}:BCIR Model Training/bcir-bakeoff-data/src/{name}"
        )
        data = subprocess.check_output(["git", "-C", modular, "show", spec])
        check(hashlib.sha256(data).hexdigest() == digest, name)
        (folder / name).write_bytes(data)
    (folder / "local_engine.c").write_text(
        source(folder / "bcir_kv_codesign_engine.c"), encoding="utf-8", newline="\n"
    )
    run(
        folder,
        *FLAGS,
        "-c",
        "local_engine.c",
        RUNTIME / "bcir_asm_avx2.c",
        RUNTIME / "bcir_tensor.c",
    )
    run(folder, "gcc", "-O2", "-std=c11", "recall_gen.c", "-o", "gen")
    build(folder, "fit")
    for seed in (101, 202, 303):
        run(folder, "./gen", "train", 256, 2662400, seed, f"seed{seed}.rcl")


def train(folder):
    for tag in ORDER:
        seed, heads = tag.split("-")
        path = folder / tag
        path.mkdir()
        with (path / "fit.json").open("wb") as out:
            run(path, "../fit", heads, seed, 650, f"../seed{seed}.rcl", stdout=out)
        (path / "fit.sha256").write_text(
            sha(path / "final.bin") + "  final.bin\n", encoding="ascii", newline="\n"
        )


def verify_fit(folder):
    for name, pin in FILES.items():
        check(sha(folder / name) == pin, name)
    check(
        (folder / "local_engine.c").read_text(encoding="utf-8")
        == source(folder / "bcir_kv_codesign_engine.c"),
        "unexpected engine",
    )
    for tag in ORDER:
        path = folder / tag
        seed, heads = map(int, tag.split("-"))
        fit = json.loads((path / "fit.json").read_bytes())
        check(
            fit["seed"] == seed
            and fit["heads"] == (heads or 4)
            and fit["groups"] == 2
            and fit["mpk_layers"] == (2 if heads else 0)
            and fit["tokens"] == 2662400
            and fit["resume_exact"],
            tag,
        )
        check(
            sha(path / "final.bin") == (path / "fit.sha256").read_text(encoding="ascii").split()[0],
            tag,
        )
        with (path / "steps.csv").open(encoding="ascii") as stream:
            check([int(r["step"]) for r in csv.DictReader(stream)] == list(range(1, 651)), tag)


def suite(folder):
    tasks = {
        "kv1": ("kv", 1),
        "kv2": ("kv", 2),
        "kv4": ("kv", 4),
        "mqar16": ("mqar", 16),
        "order": ("ordered", 0),
        "fixed127": ("ordered", 127),
        "passkey": ("passkey", 0),
        "value_swap": ("value_swap", 0),
        "query_change": ("query_change", 0),
    }
    files = []
    for t, n in ((256, 100), (512, 40), (1024, 20), (4096, 4)):
        for label, (task, param) in tasks.items():
            if (
                label == "fixed127"
                and t == 256
                or t == 4096
                and label not in ("kv1", "kv4", "order", "fixed127", "passkey")
            ):
                continue
            name = f"{label}_{t}.rcl"
            run(
                folder,
                "./gen",
                "one",
                task,
                t,
                max(10, n) if label == "passkey" else n,
                999001,
                param,
                name,
            )
            files.append(name)
    return files


def hardware():
    info = Path("/proc/cpuinfo").read_text(encoding="ascii").split("\n\n")[0]
    fields = {
        k.strip(): v.strip() for k, v in (s.split(":", 1) for s in info.splitlines() if ":" in s)
    }
    return dict(
        cpu={
            k: fields.get(k)
            for k in (
                "vendor_id",
                "model name",
                "cpu family",
                "model",
                "stepping",
                "microcode",
                "cpu MHz",
                "cache size",
                "flags",
            )
        },
        logical=os.cpu_count(),
        affinity=sorted(os.sched_getaffinity(0)),
        mem_kib=int(Path("/proc/meminfo").read_text(encoding="ascii").splitlines()[0].split()[1]),
        os=platform.system(),
        release=platform.release(),
        python=platform.python_version(),
        gcc=subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0],
        flags=FLAGS[1:-2],
        training_workers=2,
        evaluation_workers=1,
    )


def evaluate(folder):
    verify_fit(folder)
    files = suite(folder)
    build(folder, "measure")
    calibrate(folder / "measure", folder)
    build(folder, "evaluate")
    inventory = [
        folder / n
        for n in (
            *files,
            *FILES,
            "local_engine.c",
            "seed101.rcl",
            "seed202.rcl",
            "seed303.rcl",
            "choices.h",
            "fit",
            "measure",
            "evaluate",
            "gen",
        )
    ]
    inventory += [
        RUNTIME / n
        for n in ("bcir_asm_avx2.c", "bcir_asm_avx2.h", "bcir_tensor.c", "bcir_tensor.h")
    ]
    inventory += [
        HERE / n for n in ("selector.py", "evaluate.inc", "fit.inc", "measure.inc", "paired.py")
    ]
    save(
        folder / "inputs.json",
        dict(
            host=hardware(),
            study=ARCHIVE,
            generator=GENERATOR,
            files={f.name: sha(f) for f in inventory},
        ),
    )
    for tag in ORDER:
        print("evaluating", tag, flush=True)
        with (folder / tag / "eval.jsonl").open("wb") as stream:
            run(folder, "./evaluate", tag + "/final.bin", *files, stdout=stream)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--modular", type=Path)
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    if not args.evaluate_only:
        if args.modular is None:
            parser.error("--modular is required for training")
        prepare(args.work, args.modular)
        train(args.work)
    evaluate(args.work)

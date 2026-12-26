"""Matched fixed-budget B1 training. Invoke once per arm so peak RSS is independent."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import resource
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from native import HERE, Model, sha, write_json

PROTOCOL = json.loads((HERE / "protocol.json").read_text(encoding="utf-8"))
SEEDS = PROTOCOL["training_seeds"]
ARMS = PROTOCOL["order"][0]


def fingerprint():
    cpu = Path("/proc/cpuinfo").read_text(encoding="utf-8").strip().split("\n\n")

    def fields(text):
        return {
            k.strip(): v.strip()
            for line in text.splitlines()
            if ":" in line
            for k, v in [line.split(":", 1)]
        }

    stats = [fields(row) for row in cpu]
    first = stats[0]
    limits = {}
    for f in ("cpu.max", "memory.max", "cpuset.cpus.effective"):
        path = Path("/sys/fs/cgroup") / f
        limits[f] = path.read_text(encoding="utf-8").strip() if path.is_file() else None
    from numpy.__config__ import CONFIG

    return dict(
        cpu={
            k: first.get(k)
            for k in (
                "vendor_id",
                "cpu family",
                "model",
                "model name",
                "stepping",
                "microcode",
                "cache size",
                "siblings",
                "cpu cores",
                "address sizes",
                "flags",
            )
        },
        topology=[
            {k: c.get(k) for k in ("processor", "physical id", "core id", "cpu MHz")} for c in stats
        ],
        memory={
            k: v
            for k, v in fields(Path("/proc/meminfo").read_text(encoding="utf-8")).items()
            if k in ("MemTotal", "MemAvailable", "SwapTotal", "Hugepagesize")
        },
        cgroup=limits,
        storage_bytes=shutil.disk_usage(HERE).total,
        page_bytes=os.sysconf("SC_PAGE_SIZE"),
        cpu_affinity=sorted(os.sched_getaffinity(0)),
        pool_threads=2,
        gpu_devices=[
            p.name for p in Path("/dev").iterdir() if p.name.startswith(("nvidia", "dri", "kfd"))
        ],
        system=platform.system(),
        kernel=platform.release(),
        machine=platform.machine(),
        os=platform.freedesktop_os_release()["PRETTY_NAME"],
        libc=platform.libc_ver(),
        python=sys.version,
        numpy=np.__version__,
        blas={k: CONFIG["Build Dependencies"]["blas"].get(k) for k in ("name", "version")},
        threading={k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")},
        clock=time.get_clock_info("perf_counter").implementation,
    )


def features(data, arm):
    if arm == "plain":
        return None
    if arm == "shuffle":
        return data["features"][data["permutation"]]
    if arm != "unicode":
        raise ValueError("unknown arm")
    return data["features"]


def checked_data(out):
    doc = json.loads((out / "data_manifest.json").read_bytes())
    if (
        sha(out / "data.npz") != doc["archive_sha256"]
        or sha(out / "tokenizer.json") != doc["tokenizer_sha256"]
    ):
        raise ValueError("inconsistent data or tokenizer")
    if sha(out / "b1.so") != json.loads((out / "engine.json").read_bytes())["binary_sha256"]:
        raise ValueError("engine changed")
    return np.load(out / "data.npz", allow_pickle=False)


def digest(x):
    return hashlib.sha256(memoryview(x)).hexdigest()


def state(model):
    return [digest(x) for x in (model.params, model.m1, model.m2)]


def save_weights(model, path):
    start = time.perf_counter()
    with path.open("wb") as f:
        model.params.tofile(f)
        f.flush()
        os.fsync(f.fileno())
    return {
        "file": path.name,
        "seconds": time.perf_counter() - start,
        "sha256": sha(path),
        "bytes": path.stat().st_size,
    }


def train(out, seed, arm):
    setup = time.perf_counter()
    run = out / f"{seed}-{arm}"
    run.mkdir(exist_ok=False)
    hardware = fingerprint()
    data = checked_data(out)
    batches = data["train"]
    p = PROTOCOL
    steps = p["steps"]
    schedule = np.random.default_rng(seed).permutation(len(batches))[: 4 * steps].reshape(steps, 4)
    dev = np.concatenate((data["dev_research"], data["dev_systems"]))
    frozen = features(data, arm)
    net = Model(out, seed, frozen)
    config = dict(
        seed=seed,
        arm=arm,
        hardware=hardware,
        initial=digest(net.params),
        schedule=digest(schedule),
        features=digest(frozen) if frozen is not None else None,
        protocol=sha(HERE / "protocol.json"),
        data=sha(out / "data.npz"),
        engine=sha(out / "b1.so"),
    )
    write_json(run / "config.json", config)
    stats = {"setup_s": time.perf_counter() - setup, "dev": []}
    elapsed = 0.0
    cpu = 0.0

    def update(k, lr):
        start = time.perf_counter()
        tick = time.process_time()
        batch = batches[schedule[k]]
        loss, rms = net.batch(batch, True)
        mid = time.perf_counter()
        norm = net.update(lr)
        used = time.process_time() - tick
        end = time.perf_counter()
        if not math.isfinite(norm):
            raise ValueError("nonfinite gradients")
        return loss, rms, norm, mid - start, end - mid, used

    with (run / "steps.jsonl").open("w", encoding="utf-8", newline="\n") as log:
        start = time.perf_counter()
        for k in range(steps):
            step = k + 1
            w = p["warmup"]
            lr = p["learning_rate"] * (
                step / w if k < w else 0.55 + 0.45 * math.cos(math.pi * (k - w) / (steps - w))
            )
            # Check the entire update across a real, disk-backed restart once.
            if k == steps // 2:
                restart = out / f"{seed}-{arm}-resume.npz"
                np.savez(restart, w=net.params, m=net.m1, v=net.m2, step=k)
                probe = update(k, lr)
                expected = state(net)
                net.close()
                net = Model(out, seed, frozen)
                with np.load(restart, allow_pickle=False) as saved:
                    net.params[:] = saved["w"]
                    net.m1[:] = saved["m"]
                    net.m2[:] = saved["v"]
                    net.restore(int(saved["step"]))
                restart.unlink()
            loss, rms, gn, fb, opt, used = update(k, lr)
            elapsed += fb + opt
            cpu += used
            if k == steps // 2:
                if expected != state(net) or probe[:3] != (loss, rms, gn):
                    raise ValueError("resume drift")
                stats["resume"] = {
                    "step": step,
                    "params_m_v": expected,
                    "loss": loss,
                    "exact": True,
                }
            log.write(
                json.dumps(
                    dict(
                        step=step,
                        windows=schedule[k].tolist(),
                        lr=lr,
                        loss=loss,
                        rms=rms,
                        grad_norm=gn,
                        forward_backward_s=fb,
                        optimizer_s=opt,
                        step_s=fb + opt,
                        cpu_s=used,
                        cumulative_train_s=elapsed,
                        tokens=step * 1024,
                    ),
                    allow_nan=False,
                )
                + "\n"
            )
            log.flush()
            if elapsed >= p["wall_seconds"] and "wall" not in stats:
                stats["wall"] = dict(
                    step=step, elapsed=elapsed, **save_weights(net, run / "wall.f32")
                )
            if step % 40 == 0:
                before = time.perf_counter()
                losses = [net.batch(b)[0] for b in np.split(dev, 4)]
                stats["dev"].append(
                    dict(
                        step=step,
                        research_ce=float(np.mean(losses[:2])),
                        systems_ce=float(np.mean(losses[2:])),
                        elapsed=time.perf_counter() - before,
                    )
                )
                print(seed, arm, step, round(elapsed, 2), round(loss, 4), flush=True)
    if "wall" not in stats:
        raise ValueError("equal-time budget not reached")
    if not all(np.isfinite(x).all() for x in (net.params, net.m1, net.m2)):
        raise ValueError("nonfinite state")
    stats["final"] = save_weights(net, run / "final.f32")
    stats.update(
        train_s=elapsed,
        process_train_s=cpu,
        total_with_checks_s=time.perf_counter() - start,
        tokens_s=steps * 1024 / elapsed,
        params_m_v=state(net),
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    write_json(run / "training.json", stats)
    net.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", choices=SEEDS, type=int)
    parser.add_argument("arm", choices=ARMS)
    args = parser.parse_args()
    train(Path(os.environ["OUT"]).resolve(), args.seed, args.arm)

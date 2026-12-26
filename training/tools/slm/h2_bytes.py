"""Paired raw/v2 no-feature LR control, scoring every byte of the same NFC+LF spans."""

from __future__ import annotations

import argparse
import io
import json
import math
import tempfile
import time
from pathlib import Path

import numpy as np
import prepare
from h2_native import Engine, build, digest, require, sha, uc, write_json
from h2_recall import SEEDS
from h2_transfer import jsonlines

SOURCES = {
    "train": [
        "docs/research/BCIR_FP_400M_PRECISION_AND_APPROXIMATION_REPORT_2026-12-01.md",
        "docs/BCIR_JSON_PROGRAM_REPRESENTATION.md",
    ],
    "dev": ["docs/BCIR_LANGREF.md"],
    "general": ["README.md"],
    "tech": ["docs/kernel/TELEMETRY_FRAME_ABI.md", "docs/kernel/BCIR_PLAN_SIGNATURE_ABI.md"],
}
CHALLENGE = {
    "unicode_rich": "漢字🙂αβ∉עבריתकहानी",
    "diacritic": "àáèéïñöúçâûž",
    "homoglyph": "асеіјһԁɡαιорѕухορνոս",
}
RATES = (0.002, 0.0035)


def slabs(net, out):
    meta = {}
    seen = set()
    for name, paths in SOURCES.items():
        samples = []
        count = 512 if name == "train" else 64
        for number, doc in enumerate(paths, 1):
            source = prepare.git("show", prepare.REV + ":" + doc)
            text = uc.nfc_lf(source.decode())
            meta[doc] = dict(raw=digest(source), normalized=digest(text.encode()), split=name)
            pos = 0
            while pos < len(text):
                end = pos + 1
                while end < len(text) and len(text[pos : end + 1].encode()) <= 16:
                    end += 1
                sample = text[pos:end]
                pos = end
                if len(sample.encode()) >= 12 and sample.strip() and sample not in seen:
                    seen.add(sample)
                    samples.append(sample)
                if len(samples) == count * number // len(paths):
                    break
            if len(samples) == count:
                break
        require(len(samples) == count, "insufficient spans " + name)
        write_json(out / (name + ".json"), samples)
    for name, chars in CHALLENGE.items():
        windows = []
        for i in range(64):
            u = chars[i % len(chars)] + chars[(i + 3) % len(chars)]
            text = uc.nfc_lf(f"item{i:02} {u}!")
            require(text not in seen and len(text.encode()) <= 16, "challenge overlap")
            seen.add(text)
            windows.append(text)
        write_json(out / (name + ".json"), windows)
    write_json(
        out / "corpus.json",
        dict(revision=prepare.REV, sources=meta, script=sha(Path(__file__)), lr=RATES),
    )
    for name in (*SOURCES, *CHALLENGE):
        samples = json.loads((out / (name + ".json")).read_bytes())
        for kind in ("raw", "v2"):
            y = np.zeros((len(samples), 16), np.uint32)
            mask = np.zeros_like(y, np.uint8)
            for j, s in enumerate(samples):
                ids = net.encode(s, kind == "v2")
                y[j, : len(ids)] = ids
                mask[j, : len(ids)] = 1
            x = np.roll(y, 1, axis=1)
            x[:, 0] = 36 if kind == "v2" else 32
            np.savez(
                out / f"{kind}-{name}.npz",
                x=x,
                y=y,
                mask=mask,
                counts=[len(s.encode()) for s in samples],
            )


def inputs(out):
    return {
        p.name: sha(p)
        for p in sorted(out.iterdir())
        if p.is_file()
        and p.suffix in (".json", ".bin", ".npz")
        and p.name not in ("summary.json", "selection.json")
    }


def data(out, kind, name):
    with np.load(out / f"{kind}-{name}.npz", allow_pickle=False) as src:
        return tuple(src[k] for k in ("x", "y", "mask", "counts"))


def evaluate(net, out, kind, name, folder):
    x, y, mask, counts = data(out, kind, name)
    pred = []
    for start in range(0, len(x), 8):
        block = slice(start, start + 8)
        logits = net.batch(x[block])[0].astype(np.float64)
        prob = logits - np.logaddexp.reduce(logits, axis=-1, keepdims=True)
        for i, r in enumerate(prob, start):
            n = int(mask[i].sum())
            pred.append(
                dict(
                    sample=i,
                    bytes=int(counts[i]),
                    target=y[i, :n].tolist(),
                    predicted=r[:n].argmax(-1).tolist(),
                    bits=(-r[np.arange(n), y[i, :n]] / math.log(2)).tolist(),
                )
            )
    jsonlines(folder / (name + ".jsonl"), pred)
    return sum(sum(p["bits"]) for p in pred) / int(counts.sum())


def restore(net, folder, meta):
    buf = (folder / "final.npz").read_bytes()
    require(
        digest(buf) == meta["checkpoint"] and inputs(folder.parent) == meta["inputs"], "stale fit"
    )
    with np.load(io.BytesIO(buf), allow_pickle=False) as z:
        net.weights[:] = z["weights"]
    require(digest(net.weights) == meta["weight_digest"], "decode checkpoint mismatch")


def train(net, out, kind, seed, rate, pins):
    folder = out / f"{kind}-{seed}-{rate}"
    folder.mkdir()
    meta = net.start("B1", seed)
    meta.update(lr=rate, tokenizer=kind, inputs=pins, initial=net.state())
    x, y, mask, counts = data(out, kind, "train")
    order = np.random.default_rng(seed).permutation(len(x)).reshape(-1, 8)
    log = []
    for i, b in enumerate(order):
        start = time.perf_counter()
        _, loss, norm, _ = net.batch(x[b], y=y[b], mask=mask[b], backward=True, lr=rate)
        log.append(
            dict(
                update=i + 1,
                rows=b.tolist(),
                loss=loss,
                norm=norm,
                seconds=time.perf_counter() - start,
                bytes=int(counts[b].sum()),
                tokens=int(mask[b].sum()),
            )
        )
    jsonlines(folder / "steps.jsonl", log)
    np.savez_compressed(folder / "final.npz", weights=net.weights)
    meta.update(checkpoint=sha(folder / "final.npz"), weight_digest=digest(net.weights))
    net.c.a2_stop()
    net.start("B1", seed)
    restore(net, folder, meta)
    meta["dev"] = evaluate(net, out, kind, "dev", folder)
    net.c.a2_stop()
    write_json(folder / "run.json", meta)
    print(folder.name, meta["dev"], flush=True)
    return folder, meta


def reject_mutations(net, folder, meta):
    # Exercise the same restore used before final test scoring, in an isolated copy.
    import shutil

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        probe = root / "trial"
        probe.mkdir()
        for name in meta["inputs"]:
            shutil.copyfile(folder.parent / name, root / name)
        shutil.copyfile(folder / "final.npz", probe / "final.npz")
        restore(net, probe, meta)
        for file in (
            root / "v2-dev.npz",
            root / "raw-tech.npz",
            root / "true.bin",
            root / "shuffled.bin",
            root / "engine.json",
            root / "corpus.json",
            probe / "final.npz",
        ):
            orig = file.read_bytes()
            file.write_bytes(orig[:-1] + bytes([orig[-1] ^ 1]))
            try:
                restore(net, probe, meta)
            except ValueError as exc:
                require(str(exc) == "stale fit", "unexpected refusal")
            else:
                raise ValueError("stale input reused")
            file.write_bytes(orig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("peer", "bundle", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        net = Engine(build(args.peer, Path(tmp), out), args.peer, args.bundle, out)
        slabs(net, out)
        pins = inputs(out)
        runs = [
            train(net, out, kind, seed, lr, pins)
            for seed in SEEDS
            for lr in RATES
            for kind in ("raw", "v2")
        ]
        best = {}
        for kind in ("raw", "v2"):
            means = {
                lr: float(
                    np.mean([m["dev"] for _, m in runs if m["tokenizer"] == kind and m["lr"] == lr])
                )
                for lr in RATES
            }
            best[kind] = min(means, key=means.get)
        write_json(out / "selection.json", best)
        for index, (folder, m) in enumerate(runs):
            net.start("B1", m["seed"])
            if not index:
                reject_mutations(net, folder, m)
            restore(net, folder, m)
            m["test"] = {
                k: evaluate(net, out, m["tokenizer"], k, folder)
                for k in ("general", "tech", *CHALLENGE)
            }
            m["selected"] = m["lr"] == best[m["tokenizer"]]
            write_json(folder / "run.json", m)
            net.c.a2_stop()
        net.close()
        write_json(out / "summary.json", {folder.name: m["test"] for folder, m in runs})


if __name__ == "__main__":
    main()

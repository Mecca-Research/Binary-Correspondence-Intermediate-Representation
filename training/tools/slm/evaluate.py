"""Score every target and time cached decoding, only after all paired runs exist."""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import numpy as np

from checkpoints import load_weights
from native import Model, V, sha, write_json
from prepare import digest, documents
from record_profile import UnicodeRecordInterface, records
from train import ARMS, PROTOCOL, SEEDS, checked_data, features, state


def stress_set(out, data, profile):
    """Secondary coverage check. Pick by text, never by any model score."""
    docs = documents(profile.rows)
    banned = set()
    for split in ("train", "dev_research", "dev_systems", "test_research", "test_systems"):
        for word in data[split]:
            banned.update(digest(word[j : j + 128].tobytes()) for j in (1, 129))
    other = []
    mask = data["nonascii"]
    for i, doc in enumerate(docs):
        if doc["split"] != "test":
            continue
        ids = np.asarray(profile.encode(doc["text"].encode()), np.uint16)
        for j in range(0, len(ids) - 256, 256):
            word = ids[j : j + 257]
            keys = {digest(word[k : k + 128].tobytes()) for k in (1, 129)}
            if keys.intersection(banned):
                continue
            banned.update(keys)
            count = int(mask[word[1:]].sum())
            if count:
                other.append((-count, i, j, word))
    selected = sorted(other, key=lambda x: x[:3])[:64]
    selected = selected[: len(selected) // 4 * 4]
    if not selected:
        raise ValueError("no reserved non-ASCII data")
    x = np.stack([s[3] for s in selected])
    np.savez_compressed(
        out / "stress.npz", windows=x, doc_offset=np.array([[i, j] for _, i, j, _ in selected])
    )
    return x


def token_scores(net, batch):
    """Return teacher-forced predictions. Break ties in favor of the lower token ID."""
    start = time.perf_counter()
    native_loss, _ = net.batch(batch)
    forward = time.perf_counter() - start
    targets = batch[:, 1:].ravel()
    n = len(targets)
    rows = np.arange(n)
    logits = net.logits[:n]
    gold = logits[rows, targets].astype(np.float64)
    ranks = 1 + np.count_nonzero(logits > gold[:, None], axis=1)
    ranks += np.count_nonzero((logits == gold[:, None]) & (np.arange(V) < targets[:, None]), axis=1)
    mx = logits.max(axis=1).astype(np.float64)
    log_z = np.log(np.exp(logits - mx[:, None]).sum(axis=1)) + mx
    nll = log_z - gold
    if not np.isclose(nll.mean(), native_loss, rtol=0, atol=1e-8):
        raise ValueError("independent CE disagrees")
    top = np.empty((n, 5), np.uint16)
    logp = np.empty((n, 5), np.float32)
    scratch = logits.copy()
    for rank in range(5):
        chosen = scratch.argmax(axis=1)
        top[:, rank] = chosen
        logp[:, rank] = scratch[rows, chosen] - log_z
        scratch[rows, chosen] = -np.inf
    if not np.array_equal((top == targets[:, None]).any(axis=1), ranks <= 5):
        raise ValueError("top-5 mismatch")
    return dict(target=targets, top=top, logp=logp, rank=ranks.astype(np.uint16), nll=nll), forward


def metrics(scores, lengths, nonascii):
    target = scores["target"]
    byte_count = int(lengths[target].sum())
    rank = scores["rank"]
    nll = scores["nll"]
    mask = nonascii[target]
    return dict(
        tokens=len(target),
        bytes=byte_count,
        nll_sum=float(nll.sum()),
        ce=float(nll.mean()),
        bpb=float(nll.sum() / math.log(2) / byte_count),
        ppl=math.exp(float(nll.mean())),
        top1_pct=100 * float(np.mean(rank == 1)),
        top5_pct=100 * float(np.mean(rank <= 5)),
        top1_count=int((rank == 1).sum()),
        top5_count=int((rank <= 5).sum()),
        nonascii_count=int(mask.sum()),
        nonascii_correct=int((rank[mask] == 1).sum()),
        nonascii_nll=float(nll[mask].sum()),
    )


def decode_bench(net, data, profile):
    """One warmup then six timed B=1 streaming prefill/greedy continuations."""
    valid = data["valid"]
    samples = []
    raw = []
    for j in range(-1, 6):
        name = ("research", "systems")[j % 2]
        prompt = data["test_" + name][0, :64].tolist()
        if j in (0, 1):
            net.batch(data["test_" + name][0:1, :65])
            full = net.logits[:64].copy()
            serial = np.stack([net.decode(tok, i) for i, tok in enumerate(prompt)])
            diff = float(abs(full - serial).max())
            if not diff < 0.001:
                raise ValueError(f"KV mismatch {diff}")
        start = time.perf_counter()
        for i, tok in enumerate(prompt):
            logits = net.decode(tok, i)
        prompt_s = time.perf_counter() - start
        ids = []
        timing = []
        for pos in range(64, 128):
            begin = time.perf_counter()
            logits[~valid] = -np.inf
            tok = int(logits.argmax())
            ids.append(tok)
            logits = net.decode(tok, pos)
            timing.append(time.perf_counter() - begin)
        if j < 0:
            continue
        if j < 2:
            samples.append(
                dict(
                    domain=name,
                    max_abs_logit_error=diff,
                    prompt_ids=prompt,
                    prompt=profile.bpe.decode(prompt),
                    ids=ids,
                    continuation=profile.bpe.decode(ids),
                )
            )
        elif ids != samples[j % 2]["ids"]:
            raise ValueError("non-reproducible continuation")
        raw.append(dict(domain=name, prompt_s=prompt_s, token_seconds=timing))
    latency = np.array([s for m in raw for s in m["token_seconds"]])
    return dict(
        decode_tokens_s=1 / float(latency.mean()),
        p50_ms=float(np.median(latency) * 1000),
        p95_ms=float(np.percentile(latency, 95) * 1000),
        prefill_tokens_s=384 / sum(m["prompt_s"] for m in raw),
        samples=samples,
        measurements=raw,
    )


def evaluate(out, data, profile, stress, seed, arm):
    run = out / f"{seed}-{arm}"
    config = json.loads((run / "config.json").read_bytes())
    if config["engine"] != sha(out / "b1.so") or config["data"] != sha(out / "data.npz"):
        raise ValueError("inconsistent training provenance")
    frozen = features(data, arm)
    net = Model(out, seed, frozen)
    if config["initial"] != state(net)[0] or config["features"] != (
        None if frozen is None else digest(frozen)
    ):
        raise ValueError("input mismatch")
    scores = {}
    for when in ("wall", "final"):
        start = time.perf_counter()
        net.params[:] = load_weights(run, when)
        result = {"load_seconds": time.perf_counter() - start}
        arrays = {}
        times = {}
        for name in (
            ("research", "systems", "stress") if when == "final" else ("research", "systems")
        ):
            windows = stress if name == "stress" else data["test_" + name]
            pieces = []
            times[name] = []
            for x in np.split(windows, len(windows) // 4):
                values, t = token_scores(net, x)
                pieces.append(values)
                times[name].append(t)
            merged = {k: np.concatenate([p[k] for p in pieces]) for k in pieces[0]}
            result[name] = metrics(merged, data["lengths"], data["nonascii"])
            arrays.update({name + "_" + k: v for k, v in merged.items()})
        pooled = {
            key: np.concatenate([arrays[s + "_" + key] for s in ("research", "systems")])
            for key in ("target", "rank", "nll")
        }
        result["pooled"] = metrics(pooled, data["lengths"], data["nonascii"])
        result["teacher_forced_seconds"] = times
        result["eval_tokens_s"] = len(pooled["rank"]) / sum(
            sum(times[s]) for s in ("research", "systems")
        )
        np.savez_compressed(run / (when + "_predictions.npz"), **arrays)
        if when == "final":
            result["decode"] = decode_bench(net, data, profile)
        scores[when] = result
    net.close()
    write_json(run / "evaluation.json", scores)
    print(
        seed,
        arm,
        "top1",
        scores["final"]["pooled"]["top1_pct"],
        "bpb",
        scores["final"]["pooled"]["bpb"],
        flush=True,
    )


if __name__ == "__main__":
    out = Path(os.environ["OUT"]).resolve()
    if any(
        not (out / f"{seed}-{arm}" / "training.json").exists() for seed in SEEDS for arm in ARMS
    ):
        raise ValueError("finish every run before testing")
    data = checked_data(out)
    profile = UnicodeRecordInterface.from_json(
        (out / "tokenizer.json").read_text(encoding="utf-8"), records(out.parent / "slm-uc")
    )
    stress = stress_set(out, data, profile)
    for seed, order in zip(SEEDS, PROTOCOL["order"], strict=True):
        for arm in order:
            evaluate(out, data, profile, stress, seed, arm)

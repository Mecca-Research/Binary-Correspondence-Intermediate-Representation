"""Run H2-A2 transfer, causal fallback checks and paired auxiliary controls."""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np
from h2_native import D, V, uc, Engine, build, digest, require, sha, write_json
from h2_recall import SEEDS
import h2_features as f

STEPS = 80
MODES = ("off", "joint", "staged", "staged-zero")
CONTROLS = ("staged-zero-shuffle", "staged-zero-noaux", "staged-zero-shuffle-noaux")


def schedule():
    jobs = []
    for seed in SEEDS:
        for arch in ("B1", "H1"):
            for mode in MODES:
                jobs.append((seed, arch, mode))
    return jobs + [(s, "H1", m) for s in SEEDS for m in CONTROLS]


def frames(seed):
    rng = np.random.default_rng([seed, 0x77778888])
    x = np.empty((STEPS, 8, 4, 4), np.uint32)
    for row in x.reshape(-1, 4):
        cls = int(rng.integers(4))
        group = f.ASCII[cls]
        row[:] = [36, 4 + ord(group[rng.integers(len(group))]), 62, 52 + cls]
    return x.reshape(STEPS, 8, 16)


def probe():
    rows = []
    for kind, groups in f.BANK.items():
        for label, chars in enumerate(groups):
            for c in chars:
                data = c.encode()
                pair = [36] * (2 - len(data)) + [b + 4 for b in data]
                rows.append(
                    dict(
                        kind=kind,
                        scalar=c,
                        label=label,
                        classes=len(groups),
                        tokens=pair + [62, 36],
                    )
                )
    return rows


def permutation(net):
    # One derangement within each partition. Neither examples nor targets move.
    rng = np.random.default_rng(704)
    result = {}
    for ascii_train in (True, False):
        chars = sorted(
            set("".join(r["scalar"] for r in probe() if (r["kind"] == "clean") == ascii_train))
        )
        rng.shuffle(chars)
        x = np.array(
            [[36] * (2 - len(c.encode())) + [b + 4 for b in c.encode()] for c in chars], np.uint32
        )
        rows = net.rows(x)[:, -1]
        for c, row in zip(chars, np.roll(rows, 1), strict=True):
            result[ord(c)] = row
    return result


def inputs(rows, x, seen, mode, perm):
    skip = (rows["cp"] != 0) & (rows["partial"] != 0) & (x >= 132) & (x < 196) & ~seen[x]
    if "zero" not in mode:
        skip[:] = False
    features = rows.copy()
    if "shuffle" in mode:
        for cp, target in perm.items():
            features[rows["cp"] == cp] = target
    return f.design(features), skip.astype(np.uint8)


def probes(net):
    result = {}
    for name, text in (
        ("han", "漢" * 30000),
        ("combining", "a" * 65535 + "e\u0301\u0327" * 7000),
        ("crlf", "a" * 65535 + "\r\nb"),
    ):
        s = text.encode()
        expected = uc.nfc_lf(text).encode()
        require(
            net.c.a2_normalization(s, len(s), expected, len(expected)) == 1, "normalization " + name
        )
        result[name] = digest(expected)
    partial = []
    for i, s in enumerate(net.vocab[260:], 260):
        try:
            s.decode()
        except UnicodeDecodeError:
            suffix = b"\x89" if i == 721 else b"\x81" * ((3 if s[0] < 240 else 4) - len(s))
            cp = ord((s + suffix).decode())
            ids = [i] + [b + 4 for b in suffix]
            x = np.array([ids], np.uint32)
            rows = net.rows(x)
            require(np.all(rows[0, :-1]["cp"] == 0) and rows[0, -1]["cp"] == cp, "partial scalar")
            for end in range(1, len(ids) + 1):
                require(np.array_equal(rows[:, :end], net.rows(x[:, :end].copy())), "future bytes")
            partial.append([ids, cp])
    require(len(partial) == 34 and [[721, 141], 0x2209] in partial, "UTF-8 inventory")
    result["partial"] = partial
    return result


def fd(net, train):
    checks = {}
    w = f.init(91).astype(float)
    sample = f.examples(train, 91, 0)
    losses, g = f.align(w, sample, 0.2)
    for name, lo, hi in [("features", 0, f.F), ("head", f.F, len(w))]:
        i, j = np.unravel_index(abs(g[lo:hi]).argmax(), g[lo:hi].shape)
        i += lo
        e = np.zeros_like(w)
        e[i, j] = 1.0e-6
        plus, minus = [sum(f.align(v, sample, 0.2)[0].values()) for v in (w + e, w - e)]
        num = (plus - minus) / 2.0e-6
        require(np.isclose(num, g[i, j], rtol=1e-4, atol=1e-6), name + " finite difference")
        checks[name] = [float(g[i, j]), float(num)]
    for arch in ("B1", "H1"):
        net.start(arch, 91)
        x = np.array([[721, 141, 62, 36]], np.uint32)
        y = np.array([[141, 62, 53, 36]], np.uint32)
        mask = np.array([[0, 0, 1, 0]], np.uint8)
        seen = np.zeros(V, bool)
        rows = net.rows(x)
        feats, skip = inputs(rows, x, seen, "staged-zero", {})
        require(skip.tolist() == [[0, 1, 0, 0]], "unseen continuation")
        seen[141] = True
        require(not inputs(rows, x, seen, "staged-zero", {})[1].any(), "trained token")
        delta = np.ascontiguousarray(0.25 * (feats @ w[: f.F]), np.float32)
        ref = net.state()
        dx = net.batch(x, delta, skip, y, mask, backward=True)[3]
        k = np.abs(dx[0, 1]).argmax()
        e = np.zeros_like(delta)
        e[0, 1, k] = 0.0002
        p, m = [net.batch(x, v, skip, y, mask)[1] for v in (delta + e, delta - e)]
        num = (p - m) / 0.0004
        require(
            abs(dx[0, 1, k]) > 1.0e-5 and np.isclose(num, dx[0, 1, k], atol=0.005, rtol=0.03),
            "backprop offset",
        )
        empty = net.batch(x)[0]
        zero = net.batch(x, np.zeros_like(delta), np.zeros_like(skip))[0]
        require(net.state() == ref and np.array_equal(empty, zero), "zero gate")
        checks[arch] = [float(dx[0, 1, k]), float(num)]
        net.c.a2_stop()
    return checks


def binding(out):
    # The output root is new for every trial. Even a lone LUT or validation
    # edit must invalidate a reload, including a decode-only replay.
    seeds = json.loads((out / "protocol.json").read_bytes()).get("seeds", SEEDS)
    files = (
        "engine.json",
        "true.bin",
        "shuffled.bin",
        "selection.json",
        "split.json",
        "protocol.json",
        "probes.json",
        *(f"{int(s)}.npy" for s in seeds),
    )
    return {name: sha(out / name) for name in files}


def checkpoint(net, folder, w, signature):
    path = folder / "final.npz"
    np.savez_compressed(path, backbone=net.weights, features=w)
    pin = sha(path)
    restore(net, folder, pin, signature)
    return pin


def restore(net, folder, pin, signature):
    import io

    buf = (folder / "final.npz").read_bytes()
    require(digest(buf) == pin and binding(folder.parent) == signature, "stale checkpoint or input")
    with np.load(io.BytesIO(buf), allow_pickle=False) as data:
        require(data["backbone"].shape == net.weights.shape, "wrong backbone")
        net.weights[:] = data["backbone"]
        return data["features"]


def assess(net, w, seen, mode, perm, questions):
    predictions = []
    gate = 0.0 if mode == "off" else 0.25
    for start in range(0, len(questions), 8):
        block = questions[start : start + 8]
        x = np.array([q["tokens"] for q in block], np.uint32)
        features, skip = inputs(net.rows(x), x, seen, mode, perm)
        z = gate * (features @ w[: f.F])
        logits = net.batch(x, z, skip)[0]
        for index, (q, r, g) in enumerate(zip(block, logits, skip, strict=True)):
            part = slice(index, index + 1)
            replay = net.batch(x[part], z[part], skip[part], cached=True)[0]
            drift = float(np.abs(replay - r).max())
            require(
                drift < 0.002
                and replay[2, 52 : 52 + q["classes"]].argmax()
                == r[2, 52 : 52 + q["classes"]].argmax(),
                f"cache mismatch {drift}",
            )
            label_logits = r[2, 52 : 52 + q["classes"]]
            is_multibyte = ord(q["scalar"]) >= 128
            predictions.append(
                dict(
                    **q,
                    pred=int(label_logits.argmax()),
                    cache_error=drift,
                    logits=label_logits.tolist(),
                    unrestricted=int(r[2].argmax()),
                    zeroed=bool(g[1]),
                    next_byte=int(r[0].argmax()) if is_multibyte else None,
                    byte_top5=np.argsort(-r[0], kind="stable")[:5].tolist() if is_multibyte else [],
                )
            )
    # Both input paths consume one completed scalar at a time. Recompute all
    # features from prefixes for cached inference and compare every vocabulary logit.
    x = np.array([[36, 721, 141, 62, 36, 212, 180, 62, 36, 101, 62, 52]], np.uint32)
    rows = net.rows(x)
    prefix = np.concatenate(
        [net.rows(x[:, :end].copy())[:, -1:] for end in range(1, x.size + 1)], axis=1
    )
    require(np.array_equal(prefix, rows), "prefix differs")
    a, b = inputs(rows, x, seen, mode, perm)
    c, d = inputs(prefix, x, seen, mode, perm)
    full = net.batch(x, gate * (a @ w[: f.F]), b)[0]
    cached = net.batch(x, gate * (c @ w[: f.F]), d, cached=True)
    error = float(np.abs(cached - full).max())
    require(error < 0.002 and np.array_equal(full.argmax(2), cached.argmax(2)), f"KV drift {error}")
    return predictions, max(error, max(p["cache_error"] for p in predictions))


def scores(pred):
    acc = {}
    for task in f.BANK:
        sample = [r for r in pred if r["kind"] == task]
        acc[task] = float(np.mean([r["pred"] == r["label"] for r in sample]))
        acc[task + "_full"] = float(np.mean([r["unrestricted"] == 52 + r["label"] for r in sample]))
    unique = {r["scalar"]: r for r in pred if r["next_byte"] is not None}
    acc["byte_top1"] = float(np.mean([r["tokens"][1] == r["next_byte"] for r in unique.values()]))
    acc["byte_top5"] = float(np.mean([r["tokens"][1] in r["byte_top5"] for r in unique.values()]))
    return acc


def jsonlines(path, rows):
    path.write_text(
        "".join(json.dumps(r, allow_nan=False) + "\n" for r in rows), encoding="utf-8", newline="\n"
    )


def run(net, out, job, margin, train, test, perm, signature):
    seed, arch, mode = job
    folder = out / f"{seed}-{arch}-{mode}"
    folder.mkdir()
    meta = net.start(arch, seed)
    meta.update(mode=mode, initial=net.state(), inputs=signature)
    raw = np.load(out / f"{seed}.npy", allow_pickle=False)
    opt = f.Adam(f.init(seed))
    w = opt.w
    active = mode != "off"
    aux = "noaux" not in mode
    staged = mode.startswith("staged")
    seen = np.zeros(V, bool)
    history = []
    steps = 0
    for i in range(STEPS):
        t = time.perf_counter()
        frozen = staged and i < f.ALIGN
        entry = dict(update=i + 1, frozen=frozen)
        grad = np.zeros_like(w)
        if active and i < f.ALIGN:
            entry["alignment"], grad = f.align(w, f.examples(train, seed, i), margin, aux)
        gate = 0.0
        if not frozen:
            # Paired first 64 ASCII batches. Joint and off continue for 16 more.
            x = raw[steps]
            y = np.roll(x, -1, axis=1)
            mask = np.zeros_like(x, np.uint8)
            mask[:, 2::4] = 1
            rows = net.rows(x)
            a, skip = inputs(rows, x, seen, mode, perm)
            gate = (0.25 * min(steps / 15.0, 1.0) if staged else 0.25) if active else 0.0
            z = gate * (a @ w[: f.F])
            require(gate > 0 or (not np.any(z) and not np.any(skip)), "nonzero closed gate")
            _, loss, norm, dx = net.batch(x, z, skip, y, mask, backward=True, lr=f.LR)
            entry.update(lm_loss=loss, backbone_norm=norm)
            if active:
                flat = a.reshape(-1, f.F)
                grad[: f.F] += gate * flat.T @ dx.reshape(-1, D)
                if aux:
                    entry["gc"] = f.auxiliary(w, flat, rows["gc"].ravel(), grad, 0.05)
            seen[x] = True
            steps += 1
        if active:
            rate = f.LR if frozen else 0.3 * f.LR
            entry.update(feature_lr=rate, feature_norm=opt.update(grad, rate))
        if staged and i == f.ALIGN - 1:
            meta["after_align"] = net.state()
            require(meta["after_align"] == meta["initial"], "backbone changed during prealign")
            np.save(folder / "aligned.npy", w)
        entry.update(gate=gate, seconds=time.perf_counter() - t)
        history.append(entry)
    require(steps == net.c.a2_step(), "backbone updates")
    meta.update(
        steps=steps,
        total=STEPS,
        seconds=sum(r["seconds"] for r in history),
        final=net.state(),
        feature_params=w.size if active else 0,
        seen=np.flatnonzero(seen).tolist(),
    )
    jsonlines(folder / "steps.jsonl", history)
    meta["checkpoint"] = checkpoint(net, folder, w if active else np.zeros_like(w), signature)
    # Discard and rebuild from scratch before scoring. The checkpoint is inference only.
    net.c.a2_stop()
    net.start(arch, seed)
    w = restore(net, folder, meta["checkpoint"], signature)
    require(digest(net.weights) == meta["final"][1], "weight reload")
    meta["pair_test"] = f.rank_score(w, test) if active else None
    pred, meta["max_cache_error"] = assess(net, w, seen, mode, perm, probe())
    require(meta["final"][1] == digest(net.weights), "tied head changed")
    net.c.a2_stop()
    jsonlines(folder / "predictions.jsonl", pred)
    meta["scores"] = scores(pred)
    write_json(folder / "run.json", meta)
    print(
        folder.name,
        round(meta["seconds"], 2),
        {k: round(meta["scores"][k], 3) for k in f.BANK},
        flush=True,
    )


def setup(net, out):
    write_json(
        out / "protocol.json",
        dict(
            schedule=schedule(),
            margins=f.MARGINS,
            steps=STEPS,
            prealign=f.ALIGN,
            peak=f.LR,
            feature_ratio=0.3,
            ramp=16,
            gate=0.25,
            bank=f.BANK,
        ),
    )
    parts = f.split()
    write_json(out / "split.json", parts)
    train, dev, test = (f.table(net, parts[k]) for k in ("train", "dev", "test"))
    write_json(out / "probes.json", dict(fallback=probes(net), gradient=fd(net, train)))
    for seed in SEEDS:
        np.save(out / f"{seed}.npy", frames(seed))
    margin = f.sweep(train, dev, out)
    return margin, train, test, permutation(net), binding(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("peer", "bundle", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument(
        "--pilot", action="store_true", help="Use a separate output directory for smoke tests"
    )
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        net = Engine(build(args.peer, Path(tmp), out), args.peer, args.bundle, out)
        config = setup(net, out)
        jobs = schedule()
        for job in [jobs[3], jobs[7]] if args.pilot else jobs:
            run(net, out, job, *config)
        net.close()


if __name__ == "__main__":
    main()

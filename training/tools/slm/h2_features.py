"""H2-A2 tabular SLM-7 probe. Pair labels use full keys, never the short input codes."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from h2_native import D, digest, require, write_json
import collate
import security

ASCII = ("abcdefghijklm", "nopqrstuvwxyz", "+-=<>|~^", "01234567")
HOM = ("асеіјһԁɡαι", "орѕухορνոս")
DIA = ("àáâäåçèéêëìíîï", "ñòóôöùúûüýšž")
PROPS = (DIA[0][:8], DIA[1][:8], "±×÷¬", "89")
BANK = {"clean": ASCII, "diacritic": DIA, "homoglyph": HOM, "property": PROPS}
CATS = dict(gc=31, script=16, wb=20, gb=15, idna=6, size=8)
F = sum(CATS.values()) + 12 + 48
MARGINS = (0.05, 0.2, 0.5)
ALIGN = 16
LR = 0.003


def design(rows):
    """Learnable category embeddings, property weights and two signed 24-bit projections."""
    shape = rows.shape
    rows = rows.ravel()
    x = np.zeros((len(rows), F), np.float32)
    j = 0
    for k, n in CATS.items():
        require(rows[k].max() < n, k)
        x[np.arange(len(rows)), j + rows[k].astype(int)] = 1
        j += n
    for k, n in (("props", 12), ("uca", 24), ("skel", 24)):
        bits = ((rows[k][:, None] >> np.arange(n)) & 1).astype(np.float32)
        x[:, j : j + n] = bits if n == 12 else 2 * bits - 1
        j += n
    return x.reshape((*shape, F))


def keys(ch, sec, uca):
    k = uca.sort_key(ch)
    return sec.skeleton(ch), k[: k.index(0)]


def split(held_out=()):
    sec = security.build()
    uca = collate.build()
    train = set("".join(ASCII) + " :")
    locked = set("".join("".join(v) for k, v in BANK.items() if k != "clean"))
    locked.update(held_out)
    require(not train & locked, "test leakage")
    for kind, groups, column in (("homoglyph", HOM, 0), ("diacritic", DIA, 1)):
        for label, group in enumerate(groups):
            anchors = {keys(a, sec, uca)[column] for a in ASCII[label]}
            for ch in group:
                require(keys(ch, sec, uca)[column] in anchors, f"{kind} label {ch}")
    by_script = defaultdict(list)
    for lo, hi in ((33, 0x590), (0x1E00, 0x2000), (0x2100, 0x2300), (0xFF01, 0xFF61)):
        for cp in range(lo, hi):
            ch = chr(cp)
            if sec.ltr[cp] and ch not in train | locked:
                by_script[sec.scripts.lookup(cp)[0]].append(ch)
    # Assignment depends only on the code point and script. Build no cross-split pairs.
    partitions = {"train": sorted(train), "dev": [], "test": sorted(locked)}
    for chars in by_script.values():
        order = sorted(chars, key=lambda c: digest(b"BCIR/H2-A2/" + c.encode()))
        n = len(order) // 5
        partitions["dev"].extend(order[:n])
        partitions["test"].extend(order[n : n * 2])
        partitions["train"].extend(order[n * 2 :])
    scripts = {c: sec.scripts.lookup(ord(c))[0] for s in partitions.values() for c in s}
    require(sum(map(len, partitions.values())) == len(scripts), "non-disjoint split")
    result = {}
    for split_name, chars in partitions.items():
        pairs = {}
        for column, name in enumerate(("skeleton", "uca_l1")):
            groups = defaultdict(list)
            for i, c in enumerate(chars):
                key = keys(c, sec, uca)[column]
                if key:
                    groups[key].append(i)
            clusters = list(groups.values())
            triples = []
            for k, g in enumerate(clusters):
                if len(g) < 2:
                    continue
                for j, a in enumerate(g):
                    other = clusters[(k + 1 + (a * 17) % (len(clusters) - 1)) % len(clusters)]
                    triples.append([a, g[(j + 1) % len(g)], other[a % len(other)]])
            require(triples, f"empty {name} in {split_name}")
            pairs[name] = triples
        result[split_name] = dict(
            scalars="".join(chars), scripts=[scripts[c] for c in chars], **pairs
        )
    return result


def table(net, part):
    x = np.array(
        [[36] * (4 - len(c.encode())) + [b + 4 for b in c.encode()] for c in part["scalars"]],
        np.uint32,
    )
    rows = net.rows(x)[:, -1]
    require(
        all(int(r["cp"]) == ord(c) for r, c in zip(rows, part["scalars"], strict=True)),
        "live row identity",
    )
    return (
        design(rows),
        rows["gc"].astype(int),
        [np.asarray(part[k]) for k in ("skeleton", "uca_l1")],
    )


def examples(data, seed, step):
    x, y, relations = data
    rng = np.random.default_rng([seed, step, 456])
    rows = rng.integers(len(y), size=128)
    return x[rows], y[rows], [x[r[rng.integers(len(r), size=64)]] for r in relations]


def init(seed):
    rng = np.random.default_rng([seed, 195])
    w = rng.normal(0, 0.01, (F + 31, D)).astype(np.float32)
    w[F:] *= 7
    return w


def auxiliary(w, x, y, grad, scale):
    z = x @ w[:F]
    scores = z @ w[F:].T
    ex = np.exp(scores - scores.max(1, keepdims=True))
    p = ex / ex.sum(1, keepdims=True)
    loss = float(-np.log(p[np.arange(len(y)), y]).mean())
    p[np.arange(len(y)), y] -= 1
    p *= scale / len(y)
    grad[F:] += p.T @ z
    grad[:F] += x.T @ (p @ w[F:])
    return loss


def align(w, sample, margin, aux=True):
    x, y, triples = sample
    grad = np.zeros_like(w)
    ce = auxiliary(w, x, y, grad, 1.0) if aux else 0.0
    terms = []
    for tr in triples:
        pos = tr[:, 0] - tr[:, 1]
        neg = tr[:, 0] - tr[:, 2]
        a, b = pos @ w[:F], neg @ w[:F]
        hinge = margin + (a * a - b * b).sum(1)
        active = (hinge > 0)[:, None]
        terms.append(float(np.maximum(hinge, 0).mean()))
        grad[:F] += (2 / len(tr)) * (pos.T @ (a * active) - neg.T @ (b * active))
    return dict(gc=ce, skeleton=terms[0], uca_l1=terms[1]), grad


class Adam:
    def __init__(self, weights):
        self.w = weights
        self.m = np.zeros_like(weights)
        self.v = np.zeros_like(weights)
        self.k = 0

    def update(self, grad, lr):
        self.k += 1
        norm = float(np.linalg.norm(grad))
        require(np.isfinite(norm), "adapter gradient")
        g = grad / max(norm, 1.0)
        self.m = 0.9 * self.m + 0.1 * g
        self.v = 0.999 * self.v + 0.001 * g * g
        self.w *= 1 - 0.01 * lr
        self.w -= lr * (self.m / (1 - 0.9**self.k)) / (np.sqrt(self.v / (1 - 0.999**self.k)) + 1e-8)
        return norm


def rank_score(w, data):
    x, y, pairs = data
    z = x @ w[:F]
    result = {"gc": float(((z @ w[F:].T).argmax(1) == y).mean())}
    for name, tr in zip(("skeleton", "uca_l1"), pairs, strict=True):
        a, p, n = z[tr].transpose(1, 0, 2)
        result[name] = float((((a - p) ** 2).sum(1) < ((a - n) ** 2).sum(1)).mean())
    return result


def sweep(train, dev, out):
    log = []
    for margin in MARGINS:
        opt = Adam(init(71))
        for i in range(ALIGN):
            losses, g = align(opt.w, examples(train, 71, i), margin)
            opt.update(g, LR)
        scores = rank_score(opt.w, dev)
        log.append(dict(margin=margin, dev=scores, final=losses))
    # Ties break by the smaller margin. The held-out transfer labels are never scored here.
    best = max(log, key=lambda r: r["dev"]["skeleton"] + r["dev"]["uca_l1"])["margin"]
    write_json(out / "selection.json", dict(sweep=log, margin=best))
    return best

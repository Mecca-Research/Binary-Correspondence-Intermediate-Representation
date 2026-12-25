"""Build and check the isolated H2-A2 engine. No installed runtime is modified."""

from __future__ import annotations

import ctypes as ct
import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np

import record_profile as uc
from h2_recall import UNITS
from native import HERE, ROOT, sha, write_json
from train import fingerprint

PEER = "edd2652209dcc70735229195ecdbd94b5df36cf0"
MANIFEST = "3c6f7613cdb6e60edef73e5236f8df70f3ab65935b00d8381e49596e9af5d052"
V, D = 8192, 128
FIELDS = np.dtype(
    [(k, "u1") for k in ("gc", "script", "wb", "last", "gb", "idna", "size", "flags")]
    + [("props", "<u2"), ("bucket", "<u2")]
    + [(k, "<u4") for k in ("uca", "skel", "cp", "rep", "partial")]
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(a):
    return hashlib.sha256(a).hexdigest()


def verify(peer):
    manifest = peer / "MANIFEST.json"
    require(sha(manifest) == MANIFEST, f"require Modular-AI {PEER}")
    pins = {}
    for f in json.loads(manifest.read_bytes())["files"]:
        path = f["path"]
        require(sha(peer / path) == f["sha256"], path)
        pins[path] = f["sha256"]
    return pins


def inject(src):
    # The native study replaces nonpositive gate settings with defaults. Keep
    # its built-in features off and apply an explicit, independently trained sum.
    pre = """
static float *a2_delta, *a2_dx;
static unsigned char *a2_skip;
static void a2_input(float *v, unsigned i, unsigned d) {
    if (a2_delta) for (unsigned j=0; j<d; ++j)
        v[j] = (a2_skip[i] ? 0.f : v[j]) + a2_delta[i*d+j];
}
#define main archived_engine_main
"""
    for anchor, hook in (
        (
            "memcpy(dst, P + m->off_emb + (size_t)tok * d, d * sizeof(float));",
            "a2_input(dst, i, d);",
        ),
        ("memcpy(x, P + m->off_emb + (size_t)tok * d, d * 4u);", "a2_input(x, pos, d);"),
    ):
        require(src.count(anchor) == 1, "forward hook")
        src = src.replace(anchor, anchor + "\n        " + hook)
    anchor = "for (uint32_t j = 0; j < d; ++j) ge[j] += dy[j];"
    require(src.count(anchor) == 1, "gradient hook")
    return (
        pre
        + src.replace(
            anchor,
            """if (a2_delta) memcpy(a2_dx+i*d,dy,d*sizeof(float));
        if (!a2_delta || !a2_skip[i]) """
            + anchor,
        )
        + "\n#undef main\n"
    )


def build(peer, work, out):
    pins = verify(peer)
    for path in pins:
        if path.endswith((".c", ".h")):
            content = (peer / path).read_bytes()
            require(digest(content) == pins[path], "peer source drift")
            (work / Path(path).name).write_bytes(content)
    unit = work / "engine.c"
    unit.write_text(
        inject((work / "bcir_uc_slm_engine.c").read_text(encoding="utf-8"))
        + (HERE / "h2_transfer.inc").read_text(encoding="utf-8"),
        encoding="utf-8",
        newline="\n",
    )
    tables = work / "tables.c"
    tables.write_bytes((HERE / "h2_tables.inc").read_bytes())
    runtime = ROOT / "runtime/c"
    files = [runtime / f"bcir_{k}.c" for k in UNITS]
    lib = work / "a2.so"
    cc = os.environ.get("CC", "gcc")
    flags = (
        "-std=c11 -O3 -march=native -ffp-contract=off -Wall -Wextra -Werror -fPIC -shared".split()
    )
    subprocess.run(
        [
            cc,
            *flags,
            "-I",
            runtime,
            unit,
            tables,
            work / "bcir_uc_slm_mixers.c",
            *files,
            "-lpthread",
            "-lm",
            "-o",
            lib,
        ],
        check=True,
    )
    write_json(
        out / "engine.json",
        dict(
            hardware=fingerprint(),
            peer=PEER,
            peer_manifest=MANIFEST,
            sources=pins,
            units={p.name: sha(p) for p in files},
            binary=sha(lib),
            flags=flags,
            compiler=subprocess.check_output([cc, "--version"], text=True).splitlines()[0],
            translation_unit=sha(unit),
            drivers={
                name: sha(HERE / name)
                for name in (
                    "h2_native.py",
                    "h2_features.py",
                    "h2_transfer.py",
                    "h2_tables.inc",
                    "h2_transfer.inc",
                    "h2_recall.py",
                    "native.py",
                    "record_profile.py",
                    "train.py",
                )
            },
        ),
    )
    return lib


def ptr(a):
    if a is None:
        return None
    require(a.flags.c_contiguous, "native input stride")
    return ct.c_void_p(a.ctypes.data)


class Engine:
    def __init__(self, lib, peer, bundle, out):
        self.c = c = ct.CDLL(str(lib.resolve()))
        c.a2_state.restype = ct.POINTER(ct.c_float)
        c.a2_step.restype = ct.c_uint64
        c.a2_batch.restype = ct.c_double
        results = peer / "results"
        meta = json.loads((results / "stage0_uc8b_host_and_corpus.json").read_bytes())
        receipt = meta["uc8b_receipt"]
        lut = meta["tokenizers"]["uc8b_scalar_bpe_v2"]["feature_lut"]
        img, der = bundle / "unicode.bin", bundle / "records.der"
        require(
            (sha(img), sha(der), receipt["generation_sha256"])
            == (receipt["image_sha256"], uc.RECORDS, uc.GENERATION),
            "UC-8b bundle",
        )
        raw = results / "raw_bpe8192_v1.json"
        v2 = results / "uc8b_bpe8192_v2.json"
        self.paths = [raw, v2, img, der, out / "true.bin", out / "shuffled.bin"]
        merges = np.array(json.loads(v2.read_bytes())["merges"], dtype=np.uint32)
        require(merges.shape == (7932, 3), "merge shape")
        self.vocab = [b""] * 4 + [bytes([i]) for i in range(256)]
        for a, b, i in merges:
            require(i == len(self.vocab) and 4 <= a < i and 4 <= b < i, "merge ordering")
            self.vocab.append(self.vocab[a] + self.vocab[b])
        vocab = json.loads(raw.read_bytes())["model"]["vocab"]
        base = {k: i for k, i in vocab.items() if i < 256}
        self.raw_vocab = {i: bytes(base[c] for c in k) for k, i in vocab.items() if i != 8191}
        h = sha(img).encode()
        require(
            c.a2_tables(
                bytes(img),
                h,
                bytes(der),
                sha(v2).encode(),
                bytes(out / "true.bin"),
                bytes(out / "shuffled.bin"),
                bytes(raw),
                ptr(merges),
            )
            == 1,
            "build LUT",
        )
        require(
            [sha(p) for p in self.paths[-2:]] == [lut["true_sha256"], lut["shuffled_sha256"]],
            "peer LUT mismatch",
        )
        require(c.a2_open(bytes(img), h, bytes(out / "true.bin")) == 1, "open engine")

    def close(self):
        self.c.a2_close()
        self.c.a2_free_tables()

    def encode(self, s, v2):
        data = uc.nfc_lf(s).encode()
        ids = np.zeros(len(data), np.uint32)
        n = self.c.a2_encode(int(v2), data, ct.c_size_t(len(data)), ptr(ids))
        vocab = self.vocab if v2 else self.raw_vocab
        require(n > 0 and b"".join(vocab[t] for t in ids[:n]) == data, "tokenizer round trip")
        return ids[:n].tolist()

    def rows(self, x):
        require(x.ndim == 2 and x.dtype == np.uint32, "token slab")
        rows = np.empty(x.shape, dtype=FIELDS)
        require(self.c.a2_rows(ptr(x), *x.shape, ptr(rows)) == 1, "resolve")
        return rows

    def start(self, arch, seed):
        buf = ct.create_string_buffer(5)
        ff = ct.c_uint()
        n = self.c.a2_start(arch == "H1", seed, buf, ct.byref(ff))
        mixers = buf.value.decode()
        require(n > 0 and mixers == {"H1": "DDDM", "B1": "QQQQ"}[arch], "mixer topology")
        self.weights, self.m1, self.m2 = [
            np.ctypeslib.as_array(self.c.a2_state(i), shape=(n,)) for i in range(3)
        ]
        return dict(architecture=arch, seed=seed, params=n, ff=ff.value, mixers=mixers)

    def state(self):
        return [self.c.a2_step(), *(digest(x) for x in (self.weights, self.m1, self.m2))]

    def batch(
        self, x, delta=None, skip=None, y=None, mask=None, *, backward=False, lr=0.0, cached=False
    ):
        require(x.ndim == 2 and x.dtype == np.uint32 and x.max() < V, "input tokens")
        b, t = x.shape
        require(1 <= b <= 8 and 1 <= t <= 16 and (y is None) == (mask is None), "batch")
        if y is not None:
            require(
                y.dtype == np.uint32
                and y.shape == mask.shape == x.shape
                and y.max() < V
                and mask.dtype == np.uint8
                and mask.any(),
                "supervision",
            )
        hooked = delta is not None
        if delta is None:
            delta = np.zeros((*x.shape, D), np.float32)
            skip = np.zeros_like(x, np.uint8)
        require(
            delta.dtype == np.float32
            and delta.shape == (*x.shape, D)
            and skip.dtype == np.uint8
            and skip.shape == x.shape,
            "offset",
        )
        logits = np.empty((*x.shape, V), np.float32)
        if cached:
            require(b == 1 and y is None, "decode shape")
            self.c.a2_cached(t, ptr(x), ptr(delta), ptr(skip), ptr(logits))
            return logits
        dx = np.zeros_like(delta)
        norm = ct.c_double()
        loss = self.c.a2_batch(
            b,
            t,
            ptr(x),
            ptr(y),
            ptr(mask),
            ptr(delta) if hooked else None,
            ptr(skip),
            ptr(dx),
            ptr(logits),
            int(backward),
            ct.c_float(lr),
            ct.byref(norm),
        )
        require(
            np.isfinite([loss, norm.value]).all()
            and np.isfinite(logits).all()
            and np.isfinite(dx).all(),
            "nonfinite batch",
        )
        return logits, loss, norm.value, dx

"""Build the pinned Modular-AI R1 engine with an input-only feature hook for B1.

The LM output head stays tied to the *unmodified* trainable embedding matrix.
A frozen offset has identity Jacobian w.r.t. that matrix. Neither optimizer nor
backpropagation needs a change. Both full forward and KV decode use the offset.
"""

import ctypes as ct
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from bcir.toolchain import unit_options  # noqa: E402

STUDY = "BCIR Model Training/bcir-asm-xeon-training-study"
MODULAR_REV = "6c5218f19ad7989eeffaa4f4cfc5dcaab7c6e842"
SOURCES = {
    "bcir_xeon_bakeoff_engine.c": "2c648f12bd82f2be115ee817aa44aa49390926b5c44988eab0a808ead68f4dee",
    "bcir_xeon_mixers.c": "d953e964a2d04f10b61e002a14fb2aed7e4f9f6b06e5bc1089a2419d2f526455",
    "bcir_xeon_bakeoff.h": "d9a54488a29293a706d8adfa9ddfb418908bfd6176cc3c0f3b1e68c8537b003a",
}
V, D, N = 8192, 192, 4820672


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    path.write_text(
        json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def build(modular: Path, out: Path):
    src = modular / STUDY / "src"
    for name, digest in SOURCES.items():
        if sha(src / name) != digest:
            raise ValueError(f"expected {MODULAR_REV} bytes for {name}")
    engine = (src / "bcir_xeon_bakeoff_engine.c").read_text(encoding="utf-8")
    # Refuse a changed call site before compiling. Do not modify the external checkout.
    hooks = {
        "memcpy(x_cur + i * d, P + m->off_emb + (size_t)tokens[i] * d, d * 4u);": "study_add(x_cur + i * d, tokens[i], d);",
        "memcpy(x, P + m->off_emb + (size_t)tok * d, d * 4u);": "study_add(x, tok, d);",
    }
    for anchor, hook in hooks.items():
        if engine.count(anchor) != 1:
            raise ValueError("unexpected input embedding implementation")
        engine = engine.replace(anchor, anchor + "\n    " + hook)
    generated = (
        """static const float *study_features;
static void study_add(float *x, unsigned id, unsigned width) {
    if (study_features)
        for (unsigned i=0; i<width; i++) x[i]+=study_features[id*width+i];
}
#define main archived_main
"""
        + engine
        + "\n#undef main\n"
        + (HERE / "b1_bridge.inc").read_text(encoding="utf-8")
        + "\n"
    )
    out.mkdir(parents=True, exist_ok=True)
    path = out / "paired.c"
    path.write_text(generated, encoding="utf-8", newline="\n")
    cc = os.environ.get("CC", "gcc")
    units = ["runtime/c/bcir_tensor.c", "runtime/c/bcir_asm_avx2.c"]
    flags = [
        "-std=c11",
        "-O3",
        "-march=native",
        "-ffp-contract=off",
        "-fPIC",
        "-shared",
        "-fvisibility=hidden",
        "-ffunction-sections",
        "-fdata-sections",
        "-Wl,--gc-sections",
        *unit_options([Path(u).name for u in units], cc),
    ]
    target = out / "b1.so"
    subprocess.run(
        [
            cc,
            *flags,
            f"-I{src}",
            "-Iruntime/c",
            str(path),
            str(src / "bcir_xeon_mixers.c"),
            *units,
            "-lpthread",
            "-lm",
            "-o",
            str(target),
        ],
        cwd=ROOT,
        check=True,
    )
    write_json(
        out / "engine.json",
        dict(
            modular=MODULAR_REV,
            external=SOURCES,
            units={u: sha(ROOT / u) for u in units},
            flags=flags,
            compiler=cc,
            compiler_version=subprocess.check_output([cc, "--version"], text=True).splitlines()[0],
            bridge_sha256=sha(HERE / "b1_bridge.inc"),
            translation_unit=sha(path),
            binary_sha256=sha(target),
        ),
    )


class Model:
    """Single-process owner. Views into native memory expire on close."""

    active = False

    def __init__(self, out, seed, features=None):
        if Model.active:
            raise RuntimeError("one native instance per process")
        if features is not None:
            features = np.ascontiguousarray(features, dtype=np.float32)
            if features.shape != (V, D) or not np.isfinite(features).all():
                raise ValueError("invalid frozen features")
        self.features = features
        lib = self.lib = ct.CDLL(str(out / "b1.so"))

        def fn(name, result, *args):
            f = getattr(lib, "study_" + name)
            f.argtypes = args
            f.restype = result
            return f

        ptr, u = ct.c_void_p, ct.c_uint
        self._batch = fn("batch", ct.c_double, ptr, ptr, u, u, ct.c_int, ptr)
        self.update = fn("update", ct.c_double, ct.c_float)
        self.restore = fn("restore", None, u)
        self._decode = fn("decode", ct.c_int, u, u, ptr)
        self._close = fn("close", None)
        init = fn("init", ct.c_size_t, u, ptr)
        get = fn("array", ct.POINTER(ct.c_float), ct.c_int)
        if init(seed, None if features is None else features.ctypes.data) != N:
            raise RuntimeError("B1 allocation or parameter mismatch")
        self.params, self.m1, self.m2, self.grads = [
            np.ctypeslib.as_array(get(i), shape=(N,)) for i in range(4)
        ]
        self.logits = np.ctypeslib.as_array(get(4), shape=(1024, V))
        self.closed = False
        Model.active = True

    def batch(self, windows, train=False):
        if (
            self.closed
            or windows.ndim != 2
            or not 2 <= windows.shape[1] <= 257
            or not 1 <= len(windows) <= 4
        ):
            raise ValueError("expected 1..4 rows with 2..257 tokens")
        if windows.dtype not in (np.uint32, np.uint16):
            raise ValueError("unsigned token IDs required")
        x = np.ascontiguousarray(windows[:, :-1], np.uint32)
        y = np.ascontiguousarray(windows[:, 1:], np.uint32)
        rms = ct.c_double()
        loss = self._batch(x.ctypes.data, y.ctypes.data, *x.shape, int(train), ct.byref(rms))
        if not np.isfinite([loss, rms.value]).all():
            raise ValueError("invalid batch or nonfinite result")
        return loss, rms.value

    def decode(self, token, pos):
        logits = np.empty(V, dtype=np.float32)
        if (
            self.closed
            or not 0 <= token < V
            or not 0 <= pos < 256
            or not self._decode(token, pos, logits.ctypes.data)
        ):
            raise ValueError("invalid decode")
        return logits

    def close(self):
        if not self.closed:
            self._close()
            self.closed = True
            Model.active = False


if __name__ == "__main__":
    build(Path(os.environ["MODULAR"]).resolve(), Path(os.environ["OUT"]).resolve())

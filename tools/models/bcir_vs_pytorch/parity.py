"""Parity of the PyTorch twin with BCIR MIXER-EXT: same weights, same tokens -> logits, loss, gradients.

python parity.py --lib bcir_mixer_ext.so --arm MWMG --policy fp32|amx [--B 2 --T 64]
"""

from __future__ import annotations

import argparse
import ctypes as ct
import json
import os
import sys
from array import array
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
BCIR = os.environ.get("BCIR_ROOT", str(Path(__file__).resolve().parents[3]))
WORK = os.environ.get("BCIR_VS_PT_WORK", "/tmp/bcir_vs_pytorch")  # data/, lib/, runs/, results/
sys.path.insert(0, BCIR)
sys.path.insert(0, BCIR + "/tools/models/bakeoff_r1")
import r1_run as R  # noqa: E402
from bcir.hosted.models.mixer_ext import BakeoffStream, NativeMixerExt, PrecisionPolicy  # noqa: E402
from torch_mixer import MixerModel  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", default=WORK + "/lib/base/bcir_mixer_ext.so")
    ap.add_argument("--arm", default="MWMG")
    ap.add_argument("--policy", default="fp32")
    ap.add_argument("--B", type=int, default=2)
    ap.add_argument("--T", type=int, default=64)
    ap.add_argument("--data", default=WORK + "/data/r1")
    ap.add_argument("--rec", default="float64")
    a = ap.parse_args()
    ff = R.matched_ff(a.lib, a.arm)[0]
    spec = R.make_spec(a.arm, ff, batch=a.B, time_=a.T, seed=101, threads=4)
    pol = (
        PrecisionPolicy()
        if a.policy == "fp32"
        else PrecisionPolicy(**{**PrecisionPolicy.amx().__dict__, "fp64_guard_mode": "off"})
    )
    st = BakeoffStream(Path(a.data) / "train_nowiki.bin", Path(a.data) / "order_s101.u32", time=512)
    tk, tg = st.buffers(0, 1, a.B)
    toks = array("I", [x for b in range(a.B) for x in tk[b * 512 : b * 512 + a.T]])
    tgts = array("I", [x for b in range(a.B) for x in tg[b * 512 : b * 512 + a.T]])
    out = {"arm": a.arm, "policy": a.policy, "B": a.B, "T": a.T, "rec": a.rec}
    with NativeMixerExt(a.lib, spec, pol) as m:
        lay = m.tensor_layout()
        w = torch.frombuffer(bytearray(m.weights_bytes()), dtype=torch.float32).clone()
        lib = m.lib
        lib.bcir_ext_forward.argtypes = [
            ct.c_void_p,
            ct.POINTER(ct.c_uint32),
            ct.c_uint32,
            ct.POINTER(ct.c_float),
        ]
        lib.bcir_ext_loss_backward.argtypes = [
            ct.c_void_p,
            ct.POINTER(ct.c_uint32),
            ct.POINTER(ct.c_uint32),
            ct.c_uint32,
            ct.c_int,
            ct.POINTER(ct.c_double),
            ct.POINTER(ct.c_uint64),
        ]
        lib.bcir_ext_grads_fp32_ptr.restype = ct.POINTER(ct.c_float)
        lib.bcir_ext_grads_fp32_ptr.argtypes = [ct.c_void_p]
        N = a.B * a.T
        logits = (ct.c_float * (N * R.VOCAB))()
        tok_c = (ct.c_uint32 * N)(*toks)
        tgt_c = (ct.c_uint32 * N)(*tgts)
        rc = lib.bcir_ext_forward(m._handle, tok_c, a.T, logits)
        assert rc == 0, rc
        bl = (
            torch.frombuffer(bytearray(logits), dtype=torch.float32).view(a.B, a.T, R.VOCAB).clone()
        )
        loss = ct.c_double()
        sup = ct.c_uint64()
        rc = lib.bcir_ext_loss_backward(
            m._handle, tok_c, tgt_c, a.T, 0, ct.byref(loss), ct.byref(sup)
        )
        assert rc == 0, rc
        gp = lib.bcir_ext_grads_fp32_ptr(m._handle)
        bg = (
            torch.tensor([gp[i] for i in range(m.n_params)], dtype=torch.float32)
            if m.n_params < 0
            else torch.frombuffer(
                bytearray(ct.string_at(gp, m.n_params * 4)), dtype=torch.float32
            ).clone()
        )
        bloss = loss.value
    rec = torch.float64 if a.rec == "float64" else torch.float32
    tm = MixerModel(
        lay,
        R.arm_mixers(a.arm),
        vocab=R.VOCAB,
        d=R.D,
        heads=R.H,
        kvheads=R.KV,
        ff=ff,
        T=a.T,
        rec_dtype=rec,
    )
    tm.from_bcir(w)
    for dt, tag in ((torch.float64, "torch_fp64"), (torch.float32, "torch_fp32")):
        tm2 = tm.to(dt)
        tm2.zero_grad()
        x = torch.tensor(list(toks), dtype=torch.long).view(a.B, a.T)
        y = torch.tensor(list(tgts), dtype=torch.long).view(a.B, a.T)
        lg = tm2(x)
        l = torch.nn.functional.cross_entropy(lg.reshape(-1, R.VOCAB).double(), y.reshape(-1))
        l.backward()
        tg_ = torch.zeros(len(w), dtype=torch.float64)
        for t in lay:
            n = t["rows"] * t["cols"]
            tg_[t["offset"] : t["offset"] + n] = tm2.w(t["name"]).grad.double().reshape(-1)
        dl = (lg.double() - bl.double()).abs()
        per = {}
        for t in lay:
            n = t["rows"] * t["cols"]
            gb = bg[t["offset"] : t["offset"] + n].double()
            gt = tg_[t["offset"] : t["offset"] + n]
            per[t["name"]] = float((gb - gt).norm() / (gt.norm() + 1e-30))
        worst = sorted(per.items(), key=lambda kv: -kv[1])[:6]
        out[tag] = {
            "loss_bcir": bloss,
            "loss_torch": float(l),
            "loss_diff": float(l) - bloss,
            "logit_max_abs_diff": float(dl.max()),
            "logit_rel_l2": float(dl.norm() / bl.double().norm()),
            "grad_rel_l2_global": float((bg.double() - tg_).norm() / tg_.norm()),
            "grad_rel_l2_worst": worst,
        }
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

"""Analytic work per training step (B x T tokens) for the compared models, by kernel family.

FLOPs count a multiply-add as 2. Training = forward + backward; a GEMM's backward is two GEMMs of the
forward's size (dX and dW), so a linear costs 3x its forward. Causal attention counts only the computed
lower triangle as a dense kernel computes it (T(T+1)/2 score entries per head and batch row).
Bytes are the minimum DRAM-or-cache traffic each kernel must move once (operands read, results written),
fp32 activations, at the stated weight precision; they are a lower bound, not a measurement.

    python3 flops.py   # prints JSON for B0 and MWMG at the L1 shape
"""

from __future__ import annotations

import json

B, T, D, H, KH, V = 8, 512, 256, 4, 2, 8192
DH = D // H
N = B * T
S, R = 16, 22
P = R * (R - 1) // 2


def linear(name, rows, din, dout, wbytes=2):
    f = 2 * rows * din * dout
    by = 4 * rows * din + wbytes * din * dout + 4 * rows * dout
    return {
        "name": name,
        "family": "gemm",
        "fwd_flop": f,
        "train_flop": 3 * f,
        "fwd_bytes": by,
        "train_bytes": 3 * by,
    }


def model(mixers, ff):
    k = []
    tri = T * (T + 1) // 2
    for l, m in enumerate(mixers):
        if m == "gqa":
            kvd = KH * DH
            k += [
                linear(f"L{l}.q", N, D, D),
                linear(f"L{l}.k", N, D, kvd),
                linear(f"L{l}.v", N, D, kvd),
                linear(f"L{l}.o", N, D, D),
            ]
            f = 2 * 2 * B * H * tri * DH  # scores + context
            k.append(
                {
                    "name": f"L{l}.attention",
                    "family": "attention",
                    "fwd_flop": f,
                    "train_flop": 3 * f,
                    "fwd_bytes": 4 * N * (D + 2 * KH * DH + D),
                    "train_bytes": 3 * 4 * N * (2 * D + 2 * KH * DH),
                    "exp": B * H * tri,
                }
            )
        elif m == "mpk":
            k += [
                linear(f"L{l}.q", N, D, D),
                linear(f"L{l}.k", N, D, D),
                linear(f"L{l}.v", N, D, D),
                linear(f"L{l}.r", N, D, H),
                linear(f"L{l}.o", N, D, D),
            ]
            per = (
                2 * S * DH * 2 + 2 * S * S + 3 * S * DH + 2 * S * DH + 8 * S
            )  # emis, read logits, pi, kalman, read, scalar
            f = N * H * per
            k.append(
                {
                    "name": f"L{l}.mpk_filter",
                    "family": "mpk_recurrence",
                    "fwd_flop": f,
                    "train_flop": 3 * f,
                    "fwd_bytes": 4 * N * 3 * D + 8 * N * H * S * 3,
                    "train_bytes": 3 * (4 * N * 3 * D + 8 * N * H * S * 3),
                    "exp": N * H * 2 * S,
                    "serial_steps": T,
                }
            )
        elif m == "wedge":
            k += [
                linear(f"L{l}.z", N, D, R),
                linear(f"L{l}.p", N, P, D),
                linear(f"L{l}.c", N, R, D),
                linear(f"L{l}.a", N, D, D),
                linear(f"L{l}.b", N, D, D),
                linear(f"L{l}.o", N, D, D),
            ]
            f = N * (3 * P + 2 * P + 4 * P + 4 * R)
            k.append(
                {
                    "name": f"L{l}.wedge_features",
                    "family": "wedge",
                    "fwd_flop": f,
                    "train_flop": 3 * f,
                    "fwd_bytes": 4 * N * (2 * R + P + R),
                    "train_bytes": 3 * 4 * N * (2 * R + P + R),
                }
            )
            k.append(
                {
                    "name": f"L{l}.wedge_gate",
                    "family": "elementwise",
                    "fwd_flop": 4 * N * D,
                    "train_flop": 12 * N * D,
                    "fwd_bytes": 16 * N * D,
                    "train_bytes": 48 * N * D,
                    "exp": N * D,
                }
            )
        k += [
            linear(f"L{l}.gate", N, D, ff),
            linear(f"L{l}.up", N, D, ff),
            linear(f"L{l}.down", N, ff, D),
        ]
        k.append(
            {
                "name": f"L{l}.swiglu",
                "family": "elementwise",
                "fwd_flop": 4 * N * ff,
                "train_flop": 12 * N * ff,
                "fwd_bytes": 12 * N * ff,
                "train_bytes": 36 * N * ff,
                "exp": N * ff,
            }
        )
        k.append(
            {
                "name": f"L{l}.norms+residual",
                "family": "elementwise",
                "fwd_flop": 2 * 4 * N * D + 2 * N * D,
                "train_flop": 3 * (10 * N * D),
                "fwd_bytes": 3 * 2 * 4 * N * D,
                "train_bytes": 9 * 2 * 4 * N * D,
            }
        )
    k.append(linear("head", N, D, V))
    k.append(
        {
            "name": "loss_softmax",
            "family": "loss",
            "fwd_flop": 4 * N * V,
            "train_flop": 6 * N * V,
            "fwd_bytes": 8 * N * V,
            "train_bytes": 8 * N * V,
            "exp": N * V,
        }
    )
    return k


def summary(name, mixers, ff, params):
    k = model(mixers, ff)
    fam = {}
    for x in k:
        f = fam.setdefault(x["family"], {"train_flop": 0, "train_bytes": 0, "exp": 0})
        f["train_flop"] += x["train_flop"]
        f["train_bytes"] += x["train_bytes"]
        f["exp"] += x.get("exp", 0) * 3 if x["family"] != "loss" else x.get("exp", 0)
    opt = {
        "train_flop": 12 * params,
        "train_bytes": 4 * 4 * params * 2,
    }  # AdamW: ~12 flop, w/g/m1/m2 r+w
    fam["optimizer"] = {**opt, "exp": 0}
    tot = sum(f["train_flop"] for f in fam.values())
    for f in fam.values():
        f["share"] = round(f["train_flop"] / tot, 4)
        f["intensity_flop_per_byte"] = round(f["train_flop"] / max(1, f["train_bytes"]), 1)
    return {
        "model": name,
        "tokens_per_step": N,
        "train_flop_per_step": tot,
        "train_flop_per_token": tot / N,
        "families": fam,
        "kernels": k,
    }


if __name__ == "__main__":
    out = [
        summary("B0", ["gqa"] * 6, 704, 8_621_312),
        summary("MWMG", ["mpk", "wedge", "mpk", "gqa", "mpk", "wedge"], 624, 8_608_740),
    ]
    for o in out:
        print(
            o["model"],
            f"{o['train_flop_per_step'] / 1e9:.1f} GFLOP/step",
            f"{o['train_flop_per_token'] / 1e6:.2f} MFLOP/token",
        )
        for n, f in o["families"].items():
            print(
                "  ",
                n.ljust(16),
                f"{f['train_flop'] / 1e9:8.2f} GF {100 * f['share']:5.1f}%  I={f['intensity_flop_per_byte']}  exp={f['exp'] / 1e6:.1f}M",
            )
    import sys

    if len(sys.argv) > 1:
        open(sys.argv[1], "w", encoding="utf-8", newline="\n").write(json.dumps(out, indent=1))

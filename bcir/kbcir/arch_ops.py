"""Verified reference oracle, STAR genome synthesis, and HIGGS DP allocation
for optimized small/mid-scale BCIR model architectures.

Dependency-free semantic rail mirrored by the C11 twin ``runtime/c/bcir_arch_ops.c``:
  - SSMax query scaling (arXiv:2501.19399)
  - LAuReL-RW+LR learned augmented residual (arXiv:2411.07501)
  - LinOSS-IM / LinOSS-IMEX forced harmonic oscillator SSM (arXiv:2410.03943)
  - MTA causal 2D score convolution & head mixing (arXiv:2504.00927)
  - AoE router-free low-rank expert self-selection (arXiv:2501.13074)
  - LM2 persistent gated memory bank cross-attention (arXiv:2502.06049)
  - HIGGS Hadamard incoherence + Gaussian MSE-optimal 4-bit grid & Linearity-Theorem
    DP bitwidth allocation (arXiv:2411.17525)
  - SVDQuant fused low-rank outlier absorption + 4-bit residual (arXiv:2411.05007)
  - NAMM Hann-STFT spectrogram KV eviction scorer (arXiv:2410.13166)
  - SGG online gradient-grouping MDA LR calibration (arXiv:2506.01049)
  - MTP exact lossless greedy speculative verification (arXiv:2404.19737)
  - Soup-of-Experts linear parameter-bank instantiation (arXiv:2502.01804)
  - STAR evolutionary multi-objective architecture synthesis (arXiv:2411.17800)
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import asdict, dataclass
from typing import Sequence

from ..abi.streampack_abi import encode
from ..gem.streampack import StreamPack, hydrate_pipelined
from ..model import Claim, Domain, Lane, Module, Opcode, Phase, Resource, StrideClass
from ..verify import verify_all, verify_smart_lowering
from .cost import TargetProfile, Theta
from .provenance import hash_module
from .realize import RealizationResult, optimize

# Exact 16-level symmetric Gaussian MSE-optimal Lloyd-Max / Pages-Printems
# centroids for N(0, 1) — bit-matched to bcir_arch_higgs4_grid[16].
HIGGS4_GRID: tuple[float, ...] = (
    -2.7356689,
    -2.0724480,
    -1.6216830,
    -1.2598173,
    -0.9455220,
    -0.6593457,
    -0.3898077,
    -0.1290235,
    0.1290235,
    0.3898077,
    0.6593457,
    0.9455220,
    1.2598173,
    1.6216830,
    2.0724480,
    2.7356689,
)

_MIXERS = ("gdn2", "linoss_im", "hybrid_gdn2_linoss")
_ATTNS = ("mla_softmax", "mla_ssmax", "mla_ssmax_mta")
_RESIDUALS = ("standard", "laurel_rw_lr")
_FFNS = ("dense", "moe_coer", "aoe", "soup_experts")
_MEMORIES = ("none", "lm2")
_HEADS = ("single", "mtp4")
_QUANTS = ("fp16", "uper_q4", "higgs4", "svdquant_higgs4")
_KVS = ("fp16", "l3_cold_q4", "l3_cold_q4_namm")
_OPTS = ("adabf16_sparse", "adabf16_sparse_sgg")


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(value: object) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _is_pow2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    ez = math.exp(x)
    return ez / (1.0 + ez)


# ---------------------------------------------------------------------------
# Reference numeric oracle (exact twin of runtime/c/bcir_arch_ops.c)
# ---------------------------------------------------------------------------


def ssmax_scale_q(q: Sequence[float], seq_pos_1based: int, s_param: float) -> tuple[float, ...]:
    if not q or type(seq_pos_1based) is not int or seq_pos_1based < 1:
        raise ValueError("q must be nonempty and seq_pos_1based >= 1")
    if not math.isfinite(s_param):
        raise ValueError("s_param must be finite")
    eff_n = max(seq_pos_1based, 2)
    factor = s_param * math.log(float(eff_n))
    return tuple(float(v) * factor for v in q)


def laurel_fwd(
    x: Sequence[float],
    fx: Sequence[float],
    a_r_by_d: Sequence[float],
    b_d_by_r: Sequence[float],
    r: int,
    alpha: float,
    beta: float,
) -> tuple[float, ...]:
    d = len(x)
    if d == 0 or len(fx) != d or r < 0:
        raise ValueError("invalid LAuReL dimensions")
    if r > 0 and (len(a_r_by_d) != r * d or len(b_d_by_r) != d * r):
        raise ValueError("invalid LAuReL low-rank matrix shape")
    tmp = [sum(a_r_by_d[k * d + i] * x[i] for i in range(d)) for k in range(r)]
    out: list[float] = []
    for i in range(d):
        acc = alpha * fx[i] + beta * x[i]
        for k in range(r):
            acc += b_d_by_r[i * r + k] * tmp[k]
        out.append(acc)
    return tuple(out)


def linoss_im_step(
    a_raw: Sequence[float],
    bu_t: Sequence[float],
    dt: float,
    z_state: Sequence[float],
    y_state: Sequence[float],
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    m = len(a_raw)
    if m == 0 or len(bu_t) != m or len(z_state) != m or len(y_state) != m or dt <= 0.0:
        raise ValueError("invalid LinOSS-IM inputs")
    dt2 = dt * dt
    z_out: list[float] = []
    y_out: list[float] = []
    for k in range(m):
        a = a_raw[k] if a_raw[k] > 0.0 else 0.0
        inv_denom = 1.0 / (1.0 + dt2 * a)
        z_new = inv_denom * (z_state[k] - dt * a * y_state[k] + dt * bu_t[k])
        y_new = y_state[k] + dt * z_new
        z_out.append(z_new)
        y_out.append(y_new)
    return tuple(z_out), tuple(y_out)


def linoss_imex_step(
    a_raw: Sequence[float],
    bu_t: Sequence[float],
    dt: float,
    z_state: Sequence[float],
    y_state: Sequence[float],
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    m = len(a_raw)
    if m == 0 or len(bu_t) != m or len(z_state) != m or len(y_state) != m or dt <= 0.0:
        raise ValueError("invalid LinOSS-IMEX inputs")
    z_out: list[float] = []
    y_out: list[float] = []
    for k in range(m):
        a = a_raw[k] if a_raw[k] > 0.0 else 0.0
        z_new = z_state[k] + dt * (-a * y_state[k] + bu_t[k])
        y_new = y_state[k] + dt * z_new
        z_out.append(z_new)
        y_out.append(y_new)
    return tuple(z_out), tuple(y_out)


def linoss_im_scan(
    a_raw: Sequence[float],
    bu_seq: Sequence[Sequence[float]],
    dt: float,
) -> tuple[tuple[tuple[float, ...], ...], tuple[tuple[float, ...], ...]]:
    m = len(a_raw)
    if m == 0 or not bu_seq or dt <= 0.0:
        raise ValueError("invalid LinOSS-IM scan inputs")
    z = (0.0,) * m
    y = (0.0,) * m
    zs: list[tuple[float, ...]] = []
    ys: list[tuple[float, ...]] = []
    for bu_t in bu_seq:
        z, y = linoss_im_step(a_raw, bu_t, dt, z, y)
        zs.append(z)
        ys.append(y)
    return tuple(zs), tuple(ys)


def mta_score_conv_causal(
    scores: Sequence[float],
    seq_q: int,
    seq_k: int,
    kernel: Sequence[float],
    cq: int,
    ck: int,
) -> tuple[float, ...]:
    if seq_q <= 0 or seq_k <= 0 or cq <= 0 or ck <= 0:
        raise ValueError("invalid MTA dimensions")
    if len(scores) != seq_q * seq_k or len(kernel) != cq * ck:
        raise ValueError("invalid MTA buffer sizes")
    half_ck = ck // 2
    out = [0.0] * (seq_q * seq_k)
    for q in range(seq_q):
        for k in range(seq_k):
            if k > q:
                out[q * seq_k + k] = scores[q * seq_k + k]
            else:
                acc = 0.0
                for dq in range(cq):
                    qp = q - dq
                    if qp < 0:
                        continue
                    for dk in range(ck):
                        kp = k + dk - half_ck
                        if 0 <= kp < seq_k and kp <= qp:
                            acc += kernel[dq * ck + dk] * scores[qp * seq_k + kp]
                out[q * seq_k + k] = acc
    return tuple(out)


def mta_head_mix(
    probs: Sequence[float],
    n_heads: int,
    n_elem: int,
    mix_w_groups: Sequence[float],
    c_h: int,
) -> tuple[float, ...]:
    if n_heads <= 0 or n_elem <= 0 or c_h <= 0 or n_heads % c_h != 0:
        raise ValueError("invalid MTA head_mix dimensions")
    n_groups = n_heads // c_h
    if len(probs) != n_heads * n_elem or len(mix_w_groups) != n_groups * c_h * c_h:
        raise ValueError("invalid MTA head_mix buffer sizes")
    out = [0.0] * (n_heads * n_elem)
    for g in range(n_groups):
        w_off = g * c_h * c_h
        for h_out in range(c_h):
            dst_off = (g * c_h + h_out) * n_elem
            for j in range(n_elem):
                acc = 0.0
                for h_in in range(c_h):
                    acc += (
                        mix_w_groups[w_off + h_out * c_h + h_in]
                        * probs[(g * c_h + h_in) * n_elem + j]
                    )
                out[dst_off + j] = acc
    return tuple(out)


def aoe_select_topk(
    x: Sequence[float],
    w_down_all: Sequence[float],
    n_experts: int,
    d_low: int,
    top_k: int,
) -> tuple[tuple[int, ...], tuple[float, ...], tuple[float, ...], tuple[float, ...]]:
    d_model = len(x)
    if d_model == 0 or n_experts <= 0 or d_low <= 0 or not 1 <= top_k <= n_experts:
        raise ValueError("invalid AoE arguments")
    if len(w_down_all) != n_experts * d_low * d_model:
        raise ValueError("invalid AoE w_down_all length")
    cache: list[float] = []
    norms: list[float] = []
    for e in range(n_experts):
        n2 = 0.0
        base = e * d_low * d_model
        for j in range(d_low):
            row_off = base + j * d_model
            val = sum(w_down_all[row_off + i] * x[i] for i in range(d_model))
            cache.append(val)
            n2 += val * val
        norms.append(math.sqrt(n2))
    ranked = sorted(range(n_experts), key=lambda idx: (-norms[idx], idx))[:top_k]
    max_n = max(norms[i] for i in ranked)
    exps = [math.exp(norms[i] - max_n) for i in ranked]
    total = sum(exps)
    weights = tuple(v / total for v in exps)
    return tuple(ranked), weights, tuple(norms), tuple(cache)


def lm2_step(
    e_attn: Sequence[float],
    mem_slots: Sequence[float],
    w_o_gate: Sequence[float],
    w_i_gate: Sequence[float],
    w_f_gate: Sequence[float],
    n_slots: int,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    d = len(e_attn)
    if d == 0 or n_slots <= 0 or len(mem_slots) != n_slots * d:
        raise ValueError("invalid LM2 dimensions")
    inv_sqrt_d = 1.0 / math.sqrt(float(d))
    scores = [
        sum(e_attn[i] * mem_slots[s * d + i] for i in range(d)) * inv_sqrt_d for s in range(n_slots)
    ]
    max_sc = max(scores)
    exps = [math.exp(v - max_sc) for v in scores]
    z = sum(exps)
    attn = [v / z for v in exps]
    e_next = [0.0] * d
    new_mem = list(mem_slots)
    for i in range(d):
        e_mem = sum(attn[s] * mem_slots[s * d + i] for s in range(n_slots))
        g_o = _sigmoid(w_o_gate[i] * e_mem)
        e_next[i] = e_attn[i] + g_o * e_mem
        g_i = _sigmoid(w_i_gate[i] * e_attn[i])
        g_f = _sigmoid(w_f_gate[i] * e_attn[i])
        for s in range(n_slots):
            aw = attn[s]
            new_mem[s * d + i] = (1.0 - aw * (1.0 - g_f)) * mem_slots[s * d + i] + (
                aw * g_i * e_attn[i]
            )
    return tuple(e_next), tuple(new_mem)


def fwht(values: Sequence[float]) -> tuple[float, ...]:
    n = len(values)
    if not _is_pow2(n):
        raise ValueError("FWHT length must be a power of 2")
    v = [float(x) for x in values]
    h = 1
    while h < n:
        step = h << 1
        for i in range(0, n, step):
            for j in range(h):
                a = v[i + j]
                b = v[i + j + h]
                v[i + j] = a + b
                v[i + j + h] = a - b
        h = step
    norm = 1.0 / math.sqrt(float(n))
    return tuple(x * norm for x in v)


def _higgs4_nearest(z: float) -> int:
    best = 0
    best_d = abs(z - HIGGS4_GRID[0])
    for idx in range(1, 16):
        d = abs(z - HIGGS4_GRID[idx])
        if d < best_d:
            best_d = d
            best = idx
    return best


def higgs4_quantize(
    w_rows: Sequence[float],
    rows: int,
    cols: int,
    group_size: int,
) -> tuple[bytes, tuple[float, ...]]:
    if (
        rows <= 0
        or cols <= 0
        or group_size < 16
        or not _is_pow2(group_size)
        or cols % group_size != 0
    ):
        raise ValueError("invalid HIGGS-4 quantize shape")
    if len(w_rows) != rows * cols:
        raise ValueError("w_rows length mismatch")
    n_groups = cols // group_size
    packed = bytearray(rows * (cols // 2))
    scales: list[float] = []
    for r in range(rows):
        row = w_rows[r * cols : (r + 1) * cols]
        for g in range(n_groups):
            blk = fwht(row[g * group_size : (g + 1) * group_size])
            rms = math.sqrt(sum(v * v for v in blk) / float(group_size))
            scales.append(rms)
            inv_rms = 1.0 / rms if rms > 1.0e-12 else 0.0
            base_byte = r * (cols // 2) + g * (group_size // 2)
            for j in range(0, group_size, 2):
                lo = _higgs4_nearest(blk[j] * inv_rms)
                hi = _higgs4_nearest(blk[j + 1] * inv_rms)
                packed[base_byte + j // 2] = (lo & 0x0F) | ((hi & 0x0F) << 4)
    return bytes(packed), tuple(scales)


def higgs4_matvec(
    packed_w: bytes,
    scales: Sequence[float],
    x_rotated: Sequence[float],
    rows: int,
    cols: int,
    group_size: int,
) -> tuple[float, ...]:
    if (
        rows <= 0
        or cols <= 0
        or group_size < 16
        or not _is_pow2(group_size)
        or cols % group_size != 0
    ):
        raise ValueError("invalid HIGGS-4 matvec shape")
    n_groups = cols // group_size
    if (
        len(packed_w) != rows * (cols // 2)
        or len(scales) != rows * n_groups
        or len(x_rotated) != cols
    ):
        raise ValueError("HIGGS-4 matvec buffer size mismatch")
    out: list[float] = []
    for r in range(rows):
        acc = 0.0
        for g in range(n_groups):
            base_byte = r * (cols // 2) + g * (group_size // 2)
            x_off = g * group_size
            blk_acc = 0.0
            for j in range(0, group_size, 2):
                byte = packed_w[base_byte + j // 2]
                blk_acc += HIGGS4_GRID[byte & 0x0F] * x_rotated[x_off + j]
                blk_acc += HIGGS4_GRID[byte >> 4] * x_rotated[x_off + j + 1]
            acc += scales[r * n_groups + g] * blk_acc
        out.append(acc)
    return tuple(out)


def svdquant_higgs4_matvec(
    packed_res: bytes,
    scales: Sequence[float],
    l1_rows_by_r: Sequence[float],
    l2_r_by_cols: Sequence[float],
    x_raw: Sequence[float],
    x_rotated: Sequence[float],
    rows: int,
    cols: int,
    rank: int,
    group_size: int,
) -> tuple[float, ...]:
    base = list(higgs4_matvec(packed_res, scales, x_rotated, rows, cols, group_size))
    if rank == 0:
        return tuple(base)
    if len(l1_rows_by_r) != rows * rank or len(l2_r_by_cols) != rank * cols or len(x_raw) != cols:
        raise ValueError("SVDQuant low-rank shape mismatch")
    tmp = [sum(l2_r_by_cols[k * cols + c] * x_raw[c] for c in range(cols)) for k in range(rank)]
    for r in range(rows):
        corr = sum(l1_rows_by_r[r * rank + k] * tmp[k] for k in range(rank))
        base[r] += corr
    return tuple(base)


def namm_evict_scores(
    attn_hist: Sequence[float],
    n_keys: int,
    hist_len: int,
    n_freqs: int,
    ema_gamma: float,
    mlp_w1: Sequence[float],
    mlp_b1: Sequence[float],
    mlp_w2: Sequence[float],
    mlp_b2: float,
    hidden: int,
) -> tuple[float, ...]:
    if n_keys <= 0 or hist_len <= 0 or n_freqs <= 0 or hidden <= 0 or not 0.0 < ema_gamma <= 1.0:
        raise ValueError("invalid NAMM parameters")
    in_dim = n_freqs + 1
    out: list[float] = []
    for k in range(n_keys):
        hist = attn_hist[k * hist_len : (k + 1) * hist_len]
        feat = [0.0] * in_dim
        for f in range(n_freqs):
            re = 0.0
            im = 0.0
            decay = 1.0
            angle_step = (2.0 * math.pi * f) / float(hist_len)
            for idx in range(hist_len - 1, -1, -1):
                hann = (
                    0.5 * (1.0 - math.cos((2.0 * math.pi * idx) / float(hist_len - 1)))
                    if hist_len > 1
                    else 1.0
                )
                w_val = hist[idx] * hann * decay
                ang = angle_step * idx
                re += w_val * math.cos(ang)
                im -= w_val * math.sin(ang)
                decay *= ema_gamma
            feat[f] = math.sqrt(re * re + im * im)
        feat[n_freqs] = float(k) / float(n_keys - 1) if n_keys > 1 else 0.0
        val = mlp_b2
        for h in range(hidden):
            z = mlp_b1[h] + sum(mlp_w1[h * in_dim + j] * feat[j] for j in range(in_dim))
            val += mlp_w2[h] * (z if z > 0.0 else 0.0)
        out.append(val)
    return tuple(out)


def sgg_group_scale(
    momentum: Sequence[float],
    k_clusters: int,
    global_mda: float,
    beta3: float,
    scales_ema: Sequence[float],
) -> tuple[tuple[int, ...], tuple[float, ...], tuple[float, ...]]:
    n = len(momentum)
    if n == 0 or not 1 <= k_clusters <= 8 or len(scales_ema) != k_clusters:
        raise ValueError("invalid SGG inputs")
    mean_m = sum(momentum) / float(n)
    min_m = min(momentum)
    max_m = max(momentum)
    centroids = [
        min_m + ((c / float(k_clusters - 1)) if k_clusters > 1 else 0.5) * (max_m - min_m)
        for c in range(k_clusters)
    ]
    cidx = [0] * n
    for _ in range(6):
        sums = [0.0] * k_clusters
        counts = [0] * k_clusters
        for i, v in enumerate(momentum):
            best_c = min(range(k_clusters), key=lambda c: abs(v - centroids[c]))
            cidx[i] = best_c
            sums[best_c] += v
            counts[best_c] += 1
        for c in range(k_clusters):
            if counts[c] > 0:
                centroids[c] = sums[c] / float(counts[c])
    new_scales = list(scales_ema)
    for c in range(k_clusters):
        members = [momentum[i] for i in range(n) if cidx[i] == c]
        if not members:
            continue
        stride = (len(members) + 255) // 256 if len(members) > 256 else 1
        sample = sorted(abs(v - mean_m) for v in members[::stride][:256])
        mid = len(sample) // 2
        mda_c = sample[mid] if len(sample) % 2 == 1 else 0.5 * (sample[mid - 1] + sample[mid])
        ratio = max(0.1, min(10.0, global_mda / (mda_c + 1.0e-8)))
        new_scales[c] = beta3 * new_scales[c] + (1.0 - beta3) * ratio
    return tuple(cidx), tuple(centroids), tuple(new_scales)


def mtp_verify_greedy(
    draft_tokens: Sequence[int],
    verify_argmax: Sequence[int],
) -> tuple[int, ...]:
    n_draft = len(draft_tokens)
    if len(verify_argmax) != n_draft + 1:
        raise ValueError("verify_argmax must have length n_draft + 1")
    accepted: list[int] = []
    for k in range(n_draft):
        accepted.append(int(verify_argmax[k]))
        if int(verify_argmax[k]) != int(draft_tokens[k]):
            return tuple(accepted)
    accepted.append(int(verify_argmax[n_draft]))
    return tuple(accepted)


def soup_blend(
    shared_s: Sequence[float] | None,
    expert_banks: Sequence[Sequence[float]],
    alphas: Sequence[float],
) -> tuple[float, ...]:
    if len(expert_banks) != len(alphas):
        raise ValueError("expert_banks and alphas length mismatch")
    if shared_s is not None:
        n_elems = len(shared_s)
    elif expert_banks:
        n_elems = len(expert_banks[0])
    else:
        raise ValueError("at least one bank or shared_s is required")
    for bank in expert_banks:
        if len(bank) != n_elems:
            raise ValueError("bank length mismatch")
    out: list[float] = []
    for i in range(n_elems):
        acc = float(shared_s[i]) if shared_s is not None else 0.0
        for bank, alpha in zip(expert_banks, alphas):
            acc += float(alpha) * float(bank[i])
        out.append(acc)
    return tuple(out)


# ---------------------------------------------------------------------------
# HIGGS Linearity-Theorem DP Bitwidth Allocator (arXiv:2411.17525 Sec. 5)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HiggsLayerOption:
    name: str
    bits_x10: int  # average bitwidth * 10 (e.g. 45 => 4.5 bpw)
    param_units: int  # parameter count in discrete units (e.g. thousands)
    weighted_mse: float  # linearity-theorem term alpha_l * E[||W - W_hat||^2]

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("name must be nonempty")
        if type(self.bits_x10) is not int or self.bits_x10 <= 0:
            raise ValueError("bits_x10 must be a positive integer")
        if type(self.param_units) is not int or self.param_units <= 0:
            raise ValueError("param_units must be a positive integer")
        if not math.isfinite(self.weighted_mse) or self.weighted_mse < 0.0:
            raise ValueError("weighted_mse must be finite and >= 0")

    @property
    def bit_cost(self) -> int:
        return self.param_units * self.bits_x10


@dataclass(frozen=True)
class HiggsAllocation:
    choices: tuple[HiggsLayerOption, ...]
    total_bit_cost: int
    total_weighted_mse: float
    avg_bits: float

    @property
    def digest(self) -> str:
        return _digest(
            {
                "choices": [asdict(c) for c in self.choices],
                "total_bit_cost": self.total_bit_cost,
                "total_weighted_mse": round(self.total_weighted_mse, 12),
                "avg_bits": round(self.avg_bits, 6),
            }
        )


def allocate_higgs_bitwidths_dp(
    layer_options: Sequence[Sequence[HiggsLayerOption]],
    budget_avg_bits: float,
    *,
    cost_quantum: int = 1,
) -> HiggsAllocation:
    """Exact DP allocation minimizing sum_l alpha_l * mse_l under avg bitwidth <= budget."""
    if not layer_options or budget_avg_bits <= 0.0 or cost_quantum <= 0:
        raise ValueError("invalid HIGGS DP inputs")
    total_params = 0
    for opts in layer_options:
        if not opts:
            raise ValueError("each layer must have at least one precision option")
        p0 = opts[0].param_units
        if any(o.param_units != p0 for o in opts):
            raise ValueError("all options for a layer must share param_units")
        total_params += p0
    exact_budget = int(math.floor(total_params * budget_avg_bits * 10.0 + 1e-9))
    # Restrict the quantum to a common divisor of every option cost and the exact budget
    # so rounding never inflates option costs past a feasible exact allocation.
    common = exact_budget
    for opts in layer_options:
        for opt in opts:
            common = math.gcd(common, opt.bit_cost)
    eff_quantum = max(1, math.gcd(cost_quantum, common))
    budget_units = exact_budget // eff_quantum
    # Pareto-pruned DP map: scaled_cost -> (min_mse, choice_tuple)
    dp: dict[int, tuple[float, tuple[HiggsLayerOption, ...]]] = {0: (0.0, ())}
    for opts in layer_options:
        nxt: dict[int, tuple[float, tuple[HiggsLayerOption, ...]]] = {}
        for used_q, (mse_so_far, path) in dp.items():
            for opt in opts:
                q_cost = opt.bit_cost // eff_quantum
                new_q = used_q + q_cost
                if new_q > budget_units:
                    continue
                new_mse = mse_so_far + opt.weighted_mse
                prev = nxt.get(new_q)
                if prev is None or new_mse < prev[0]:
                    nxt[new_q] = (new_mse, path + (opt,))
        if not nxt:
            raise ValueError("budget_avg_bits infeasible for minimum-bitwidth options")
        # Frontier pruning: drop dominated states with higher cost and >= mse
        pruned: dict[int, tuple[float, tuple[HiggsLayerOption, ...]]] = {}
        best_mse = math.inf
        for c_q in sorted(nxt):
            m_val, p_val = nxt[c_q]
            if m_val < best_mse - 1e-15:
                best_mse = m_val
                pruned[c_q] = (m_val, p_val)
        dp = pruned
    best_cost = min(dp, key=lambda c_q: (dp[c_q][0], c_q))
    best_mse, best_path = dp[best_cost]
    exact_cost = sum(o.bit_cost for o in best_path)
    avg_bits = (exact_cost / 10.0) / float(total_params)
    return HiggsAllocation(
        choices=best_path,
        total_bit_cost=exact_cost,
        total_weighted_mse=best_mse,
        avg_bits=avg_bits,
    )


# ---------------------------------------------------------------------------
# STAR Multi-Objective Evolutionary Architecture Synthesis (arXiv:2411.17800)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StarGenome:
    n_layers: int
    d_model: int
    n_experts: int
    top_k: int
    vocab_size: int
    mixer: str = "hybrid_gdn2_linoss"
    attention: str = "mla_ssmax_mta"
    residual: str = "laurel_rw_lr"
    ffn: str = "moe_coer"
    memory: str = "lm2"
    head: str = "mtp4"
    quant: str = "svdquant_higgs4"
    kv: str = "l3_cold_q4_namm"
    optimizer: str = "adabf16_sparse_sgg"

    def __post_init__(self) -> None:
        for name, val in (
            ("n_layers", self.n_layers),
            ("d_model", self.d_model),
            ("n_experts", self.n_experts),
            ("top_k", self.top_k),
            ("vocab_size", self.vocab_size),
        ):
            if type(val) is not int or val <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.top_k > self.n_experts:
            raise ValueError("top_k cannot exceed n_experts")
        checks = (
            ("mixer", self.mixer, _MIXERS),
            ("attention", self.attention, _ATTNS),
            ("residual", self.residual, _RESIDUALS),
            ("ffn", self.ffn, _FFNS),
            ("memory", self.memory, _MEMORIES),
            ("head", self.head, _HEADS),
            ("quant", self.quant, _QUANTS),
            ("kv", self.kv, _KVS),
            ("optimizer", self.optimizer, _OPTS),
        )
        for field_name, value, allowed in checks:
            if value not in allowed:
                raise ValueError(f"{field_name} must be one of {allowed}, got {value!r}")

    @property
    def digest(self) -> str:
        return _digest(asdict(self))


@dataclass(frozen=True)
class StarEvaluation:
    genome: StarGenome
    total_params: int
    active_params: int
    serving_mib: float
    kv_128k_mib: float
    proxy_quality_score: float
    est_decode_tok_s: float

    @property
    def digest(self) -> str:
        return _digest(
            {
                "genome": self.genome.digest,
                "total_params": self.total_params,
                "active_params": self.active_params,
                "serving_mib": round(self.serving_mib, 3),
                "kv_128k_mib": round(self.kv_128k_mib, 3),
                "proxy_quality_score": round(self.proxy_quality_score, 6),
                "est_decode_tok_s": round(self.est_decode_tok_s, 3),
            }
        )


def evaluate_star_genome(
    genome: StarGenome,
    *,
    dram_gb_s: float = 18.0,
    mtp_accept_gain: float = 1.65,
) -> StarEvaluation:
    """Analytical multi-objective fitness model grounded in BCIR 600M-1B measurements."""
    d = genome.d_model
    nl = genome.n_layers
    n_attn = max(1, nl // 4)
    n_rec = nl - n_attn
    emb = genome.vocab_size * d * 2  # input + LM head
    # Backbone: recurrent + MLA attention projections
    rec_per_l = 4 * d * d + (2 * d if genome.mixer != "gdn2" else 0)
    attn_per_l = 3 * d * d + (64 if genome.attention == "mla_ssmax_mta" else 0)
    laurel_params = nl * 2 * (8 * d + 2) if genome.residual == "laurel_rw_lr" else 0
    lm2_params = n_attn * (16 * d + 3 * d) if genome.memory in {"lm2"} else 0
    mtp_params = (3 * d * d) if genome.head == "mtp4" else 0
    # FFN / MoE / AoE / Soup
    d_ff_exp = (d * 3) // 2
    if genome.ffn == "dense":
        ffn_total = nl * 3 * d * (d * 4)
        ffn_active = ffn_total
    elif genome.ffn == "soup_experts":
        ffn_total = nl * 3 * d * (d * 4) * min(4, genome.n_experts)
        ffn_active = nl * 3 * d * (d * 4)  # merged dense specialist at serve time
    elif genome.ffn == "aoe":
        d_low = 64
        ffn_total = nl * genome.n_experts * (d * d_low + d_low * d_ff_exp + 2 * d * d_ff_exp)
        ffn_active = nl * (
            genome.n_experts * d * d_low + genome.top_k * (d_low * d_ff_exp + 2 * d * d_ff_exp)
        )
    else:  # moe_coer
        ffn_total = nl * (genome.n_experts * 3 * d * d_ff_exp + d * genome.n_experts)
        ffn_active = nl * (genome.top_k * 3 * d * d_ff_exp + d * genome.n_experts)

    total_params = (
        emb
        + n_rec * rec_per_l
        + n_attn * attn_per_l
        + ffn_total
        + laurel_params
        + lm2_params
        + mtp_params
    )
    active_params = (
        emb
        + n_rec * rec_per_l
        + n_attn * attn_per_l
        + ffn_active
        + laurel_params
        + lm2_params
        + mtp_params
    )

    bpw_map = {"fp16": 16.0, "uper_q4": 4.5, "higgs4": 4.5, "svdquant_higgs4": 4.85}
    bpw = bpw_map[genome.quant]
    serving_mib = (total_params * bpw / 8.0) / (1024.0 * 1024.0)
    active_mib = (active_params * bpw / 8.0) / (1024.0 * 1024.0)

    kv_bytes_per_tok = {"fp16": 2.0, "l3_cold_q4": 0.56, "l3_cold_q4_namm": 0.34}[genome.kv]
    kv_128k_mib = (n_attn * 131072 * (d // 4) * kv_bytes_per_tok) / (1024.0 * 1024.0) + 3.4

    # Quality proxy (higher is better; calibrated to observed architectural priors)
    q_score = math.log10(max(total_params, 1) / 1e6) * 0.45
    q_score += {"gdn2": 0.04, "linoss_im": 0.045, "hybrid_gdn2_linoss": 0.06}[genome.mixer]
    q_score += {"mla_softmax": 0.0, "mla_ssmax": 0.04, "mla_ssmax_mta": 0.065}[genome.attention]
    q_score += 0.035 if genome.residual == "laurel_rw_lr" else 0.0
    q_score += {"dense": 0.02, "moe_coer": 0.05, "aoe": 0.062, "soup_experts": 0.055}[genome.ffn]
    q_score += 0.04 if genome.memory in {"lm2"} else 0.0
    q_score += 0.035 if genome.head == "mtp4" else 0.0
    q_score += {"fp16": 0.03, "uper_q4": -0.025, "higgs4": -0.008, "svdquant_higgs4": 0.015}[
        genome.quant
    ]
    q_score += {"fp16": 0.0, "l3_cold_q4": 0.015, "l3_cold_q4_namm": 0.03}[genome.kv]
    q_score += 0.02 if genome.optimizer == "adabf16_sparse_sgg" else 0.0

    # Bandwidth + Haswell AVX2 decode estimate
    dram_ms = (active_mib * 1.048576) / dram_gb_s
    alu_penalty = {"fp16": 1.15, "uper_q4": 2.4, "higgs4": 2.5, "svdquant_higgs4": 2.65}[
        genome.quant
    ]
    base_tok_s = 1000.0 / max(dram_ms * alu_penalty + 2.0, 1.0)
    if genome.head == "mtp4":
        base_tok_s *= mtp_accept_gain
    return StarEvaluation(
        genome=genome,
        total_params=total_params,
        active_params=active_params,
        serving_mib=serving_mib,
        kv_128k_mib=kv_128k_mib,
        proxy_quality_score=q_score,
        est_decode_tok_s=base_tok_s,
    )


def _dominates(a: StarEvaluation, b: StarEvaluation) -> bool:
    better_or_eq = (
        a.proxy_quality_score >= b.proxy_quality_score
        and a.est_decode_tok_s >= b.est_decode_tok_s
        and a.serving_mib <= b.serving_mib
        and a.kv_128k_mib <= b.kv_128k_mib
    )
    strictly = (
        a.proxy_quality_score > b.proxy_quality_score
        or a.est_decode_tok_s > b.est_decode_tok_s
        or a.serving_mib < b.serving_mib
        or a.kv_128k_mib < b.kv_128k_mib
    )
    return better_or_eq and strictly


def synthesize_star_pareto(
    seed_genomes: Sequence[StarGenome],
    *,
    generations: int = 10,
    population_size: int = 24,
    seed: int = 20261206,
) -> tuple[StarEvaluation, ...]:
    """Deterministic evolutionary multi-objective STAR search over LIV genomes."""
    if not seed_genomes or generations <= 0 or population_size < 2:
        raise ValueError("invalid STAR synthesis parameters")
    rng = random.Random(seed)
    pool: dict[str, StarEvaluation] = {}
    for g in seed_genomes:
        ev = evaluate_star_genome(g)
        pool[g.digest] = ev

    def _mutate(g: StarGenome) -> StarGenome:
        field = rng.choice(
            ("mixer", "attention", "residual", "ffn", "memory", "head", "quant", "kv", "optimizer")
        )
        choices = {
            "mixer": _MIXERS,
            "attention": _ATTNS,
            "residual": _RESIDUALS,
            "ffn": _FFNS,
            "memory": _MEMORIES,
            "head": _HEADS,
            "quant": _QUANTS,
            "kv": _KVS,
            "optimizer": _OPTS,
        }[field]
        data = asdict(g)
        data[field] = rng.choice(choices)
        return StarGenome(**data)

    def _crossover(a: StarGenome, b: StarGenome) -> StarGenome:
        da = asdict(a)
        db = asdict(b)
        child = {k: (da[k] if rng.random() < 0.5 else db[k]) for k in da}
        if child["top_k"] > child["n_experts"]:
            child["top_k"] = child["n_experts"]
        return StarGenome(**child)

    for _ in range(generations):
        evals = list(pool.values())
        front = [e for e in evals if not any(_dominates(o, e) for o in evals)]
        parents = front if len(front) >= 2 else evals
        while len(pool) < population_size * 2:
            pa = rng.choice(parents).genome
            pb = rng.choice(parents).genome
            cand = _mutate(_crossover(pa, pb))
            if cand.digest not in pool:
                pool[cand.digest] = evaluate_star_genome(cand)
        # Keep non-dominated + top quality/speed trade-offs
        all_evals = list(pool.values())
        front = [e for e in all_evals if not any(_dominates(o, e) for o in all_evals)]
        if len(front) > population_size:
            front.sort(key=lambda e: (-e.proxy_quality_score, -e.est_decode_tok_s))
            front = front[:population_size]
        pool = {e.genome.digest: e for e in front}

    final = list(pool.values())
    final.sort(key=lambda e: (-e.proxy_quality_score, -e.est_decode_tok_s, e.serving_mib))
    return tuple(final)


# ---------------------------------------------------------------------------
# Canonical BCIR StreamPack Lowering for Verified STAR Genomes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LoweredArchPlan:
    evaluation: StarEvaluation
    module_hash: str
    realization: RealizationResult
    streampack: StreamPack
    encoded_bytes: bytes

    @property
    def digest(self) -> str:
        return hashlib.sha256(self.encoded_bytes).hexdigest()


def lower_arch_genome(
    genome: StarGenome,
    *,
    target: TargetProfile | None = None,
    theta: Theta | None = None,
) -> LoweredArchPlan:
    """Lower a STAR genome to a verified, hydrated, canonical StreamPack plan."""
    ev = evaluate_star_genome(genome)
    d = genome.d_model
    nl = genome.n_layers
    n_attn = max(1, nl // 4)
    n_rec = max(1, nl - n_attn)
    weight_bytes = max(64, int(ev.serving_mib * 1024.0 * 1024.0))
    kv_bytes = max(64, int(ev.kv_128k_mib * 1024.0 * 1024.0))
    has_lm2 = genome.memory in {"lm2"}
    mem_slots = 16 if has_lm2 else 1
    mtp_heads = 4 if genome.head == "mtp4" else 1

    module = Module(name=f"arch-genome:{genome.digest[:16]}")
    module.add_resource(Resource(1, Domain.RAM, 1, (weight_bytes,), name="weights_ram"))
    module.add_resource(Resource(2, Domain.RAM, 1, (kv_bytes,), name="kv_cache_ram"))
    module.add_resource(Resource(3, Domain.RAM, 4, (mem_slots, d), name="lm2_memory_l2"))
    module.add_resource(Resource(4, Domain.RAM, 4, (4, d), name="l3_activation_scratch"))
    module.add_resource(Resource(5, Domain.RAM, 4, (genome.vocab_size,), name="logits"))

    phase_id = 0
    claim_id = 0

    def emit(
        opcode: Opcode,
        lane: Lane,
        stride: StrideClass,
        *,
        count: int,
        reads: tuple[int, ...],
        writes: tuple[int, ...],
        op: str,
        cost_class: str,
    ) -> None:
        nonlocal phase_id, claim_id
        phase_id += 1
        claim_id += 1
        claim = Claim(
            claim_id,
            opcode,
            lane,
            stride,
            count=max(1, count),
            rd=reads,
            wr=writes,
            hazard="barriered",
            bounds="assumed_safe",
            domain=Domain.RAM,
            op=op,
            cost_class=cost_class,
        )
        module.add_phase(Phase(phase_id, (phase_id - 1,) if phase_id > 1 else (), [claim]))

    # 1. Mixer (GDN-2 / LinOSS-IM / hybrid) + LAuReL residual across n_rec recurrent layers
    emit(
        Opcode.T_MACC,
        Lane.T,
        StrideClass.TILE,
        count=max(1, n_rec * 4 * d * d),
        reads=(1, 4),
        writes=(4,),
        op=f"arch.mixer.{genome.mixer}",
        cost_class="compute",
    )
    # 2. Attention (MLA + SSMax / MTA) + optional LM2 persistent memory bank across n_attn layers
    attn_reads = (1, 2, 3, 4) if has_lm2 else (1, 2, 4)
    attn_writes = (2, 3, 4) if has_lm2 else (2, 4)
    emit(
        Opcode.T_MACC,
        Lane.T,
        StrideClass.TILE,
        count=max(1, n_attn * 4 * d * d),
        reads=attn_reads,
        writes=attn_writes,
        op=f"arch.attn.{genome.attention}",
        cost_class="compute",
    )
    # 3. FFN / MoE / AoE (+ HIGGS-4 / SVDQuant dequant matvec) across all nl layers
    emit(
        Opcode.T_MACC,
        Lane.T,
        StrideClass.TILE,
        count=max(1, nl * 6 * d * d),
        reads=(1, 4),
        writes=(4,),
        op=f"arch.ffn.{genome.ffn}.{genome.quant}",
        cost_class="compute",
    )
    # 4. Output head + optional MTP speculative heads
    emit(
        Opcode.T_MACC,
        Lane.T,
        StrideClass.TILE,
        count=max(1, mtp_heads * d * genome.vocab_size),
        reads=(1, 4),
        writes=(5,),
        op=f"arch.head.{genome.head}",
        cost_class="compute",
    )

    chosen_target = target or TargetProfile.for_host()
    chosen_theta = theta or Theta.cool()
    realization = optimize(module, chosen_target, chosen_theta)
    sp = hydrate_pipelined(module, realization, plan=f"arch-genome:{genome.digest[:16]}", depth=2)
    diagnostics = verify_all(
        module, result=realization, pack=sp, h=chosen_target, theta=chosen_theta
    )
    diagnostics += verify_smart_lowering(module, pack=sp)
    if diagnostics:
        message = "; ".join(f"{row.law}: {row.message}" for row in diagnostics)
        raise ValueError("arch_ops lowering failed verification: " + message)
    encoded = encode(sp)
    return LoweredArchPlan(
        evaluation=ev,
        module_hash=hash_module(module),
        realization=realization,
        streampack=sp,
        encoded_bytes=encoded,
    )

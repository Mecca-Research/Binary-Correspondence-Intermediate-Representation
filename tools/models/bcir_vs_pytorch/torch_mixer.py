"""PyTorch twin of BCIR MIXER-EXT models (GQA, MPK slot memory, global wedge head; SwiGLU, RMSNorm).

The math follows runtime/c/bcir_mixer_ext.c (ABI 8) term for term, so a model loaded from a BCIR weight
vector computes the same function. Weights keep BCIR's [out, in] layout and names; `from_bcir` reads a
flat float32 vector and its tensor layout, `to_bcir` writes one back.

`rec_dtype` is the dtype of the two recurrences BCIR keeps in FP64 (the MPK filter and the wedge prefix
sum). float64 is BCIR's own arithmetic; float32 is what a PyTorch user would usually write.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

MPK_R_EPS = 1e-4


def rms(x: torch.Tensor, g: torch.Tensor, eps: float) -> torch.Tensor:
    # bcir_tensor_rms: y = x / sqrt(mean(x^2) + eps) * g (statistic in FP32 here, FP32/FP64 in BCIR)
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * g


def rope_tables(T: int, dh: int, base: float, device=None):
    half = dh // 2
    k = torch.arange(half, dtype=torch.float64)
    f = base ** (-2.0 * k / dh)
    ang = torch.arange(T, dtype=torch.float64)[:, None] * f[None, :]
    return ang.cos().float(), ang.sin().float()


def rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # half-split rotation (bcir_tensor_rope_lent_pool): pair (k, k + half)
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)


class MPKFilter(torch.autograd.Function):
    """Not used: autograd through the explicit time loop is the reference path (see mpk_scan)."""


def mpk_scan(q, k, v, rpre, trans, u, qn, p0, br, S: int, rec_dtype=torch.float64):
    """MPK forward (mpk_fwd_worker): q, k, v [B, T, H, dh]; rpre [B, T, H]; per-head weights.
    Returns y [B, T, H, dh] in q's dtype. Sequential in T: one filter step per token."""
    B, T, H, dh = q.shape
    dt = rec_dtype
    sc = 1.0 / math.sqrt(dh)
    A = torch.softmax(trans.to(dt).view(H, S, S), dim=-1)  # row softmax of the transition logits
    U = u.to(dt).view(H, S, dh)
    Q = F.softplus(qn.to(dt))  # [H]
    P0 = F.softplus(p0.to(dt))
    R = F.softplus(rpre.to(dt) + br.to(dt)) + MPK_R_EPS  # [B, T, H]
    phi = torch.einsum("bthc,hjc->bthj", k.to(dt), U) * sc  # emission logits [B, T, H, S]
    wq = torch.softmax(torch.einsum("bthc,hjc->bthj", q.to(dt), U) * sc, dim=-1)  # read weights
    vv = v.to(dt)
    alpha = torch.full((B, H, S), 1.0 / S, dtype=dt, device=q.device)
    M = torch.zeros((B, H, S, dh), dtype=dt, device=q.device)
    P = P0.view(1, H, 1).expand(B, H, S)
    ys = []
    # unbind once: indexing x[:, t] inside the loop would make every step's backward write a full-size
    # zero tensor (SelectBackward), O(T^2) traffic; unbind's backward is one stack
    phis, wqs, Rs, vs = phi.unbind(1), wq.unbind(1), R.unbind(1), vv.unbind(1)
    Qh = Q.view(1, H, 1)
    for t in range(T):
        pi = torch.einsum("bhi,hij->bhj", alpha, A)
        a = pi * torch.exp(phis[t] - phis[t].amax(-1, keepdim=True))
        alpha = a / a.sum(-1, keepdim=True)
        Pb = P + Qh
        num = alpha * Pb
        K = num / (num + Rs[t].unsqueeze(-1))
        M = M + K.unsqueeze(-1) * (vs[t].unsqueeze(2) - M)
        P = (1.0 - K) * Pb
        ys.append(torch.einsum("bhj,bhjc->bhc", wqs[t], M))
    return torch.stack(ys, dim=1).to(q.dtype)


def wedge_head(z: torch.Tensor, rec_dtype=torch.float64):
    """Wedge features (wedge_prefix/fwd workers): z [B, T, R] -> p [B, T, R(R-1)/2], c [B, T, R]."""
    B, T, R = z.shape
    zs = z.to(rec_dtype)
    csum = torch.cumsum(zs, dim=1) - zs  # strictly earlier sum
    t = torch.arange(T, device=z.device, dtype=rec_dtype)
    scale = torch.where(t > 0, 1.0 / t.clamp(min=1).sqrt(), torch.zeros_like(t))
    v = (csum * scale.view(1, T, 1)).to(z.dtype)
    iu, ku = torch.triu_indices(R, R, offset=1, device=z.device)
    raw = z[..., iu] * v[..., ku] - z[..., ku] * v[..., iu]
    # max(|x|, 1e-6) as sqrt(max(|x|^2, 1e-12)): the same value, and no infinite sqrt slope at 0
    nrm = raw.to(rec_dtype).pow(2).sum(-1, keepdim=True).clamp(min=1e-12).sqrt()
    p = (raw.to(rec_dtype) / nrm).to(z.dtype)
    zn = z.to(rec_dtype).pow(2).sum(-1, keepdim=True).clamp(min=1e-12).sqrt()
    qv = (z.to(rec_dtype) / zn).to(z.dtype)
    # c = q^T P with P antisymmetric, P[i,k] = p_ik (i<k): c_k += q_i p_ik ; c_i -= q_k p_ik
    Pm = z.new_zeros(B, T, R, R)
    Pm[..., iu, ku] = p
    Pm = Pm - Pm.transpose(-1, -2)
    c = torch.einsum("bti,btik->btk", qv.to(rec_dtype), Pm.to(rec_dtype)).to(z.dtype)
    return p, c


class MixerModel(nn.Module):
    def __init__(
        self,
        layout,
        mixers,
        *,
        vocab,
        d,
        heads,
        kvheads,
        ff,
        T,
        mpk_states=16,
        wedge_rank=22,
        rope_base=10000.0,
        eps=1e-5,
        rec_dtype=torch.float64,
    ):
        super().__init__()
        self.mixers = list(mixers)
        self.V, self.d, self.H, self.KH, self.ff = vocab, d, heads, kvheads, ff
        self.dh = d // heads
        self.S, self.R = mpk_states, wedge_rank
        self.eps = eps
        self.rec_dtype = rec_dtype
        self.names = [t["name"] for t in layout]
        self.layout = list(layout)
        self.params = nn.ParameterDict()
        for t in layout:
            shape = (t["rows"], t["cols"]) if t["rows"] > 1 else (t["cols"],)
            self.params[t["name"].replace(".", "__")] = nn.Parameter(torch.zeros(shape))
        cos, sin = rope_tables(T, self.dh, rope_base)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def w(self, name):
        return self.params[name.replace(".", "__")]

    # ---- BCIR weight vector <-> parameters ----
    @torch.no_grad()
    def from_bcir(self, flat: torch.Tensor):
        for t in self.layout:
            n = t["rows"] * t["cols"]
            p = self.w(t["name"])
            p.copy_(flat[t["offset"] : t["offset"] + n].view_as(p))

    @torch.no_grad()
    def to_bcir(self, n_params: int) -> torch.Tensor:
        out = torch.zeros(n_params, dtype=torch.float32)
        for t in self.layout:
            n = t["rows"] * t["cols"]
            out[t["offset"] : t["offset"] + n] = self.w(t["name"]).detach().float().reshape(-1)
        return out

    def no_decay(self):
        """BCIR's apply_wd = 0 roles: norms, ZERO_NOWD and CONST_NOWD tensors (by name)."""
        nd = (
            "norm",
            ".mpk_br",
            ".mpk_trans",
            ".mpk_qn",
            ".mpk_p0",
            ".balpha",
            ".bbeta",
            ".bg",
            ".pk_rho",
            "canon",
            "mhc_",
        )
        return {t["name"] for t in self.layout if any(s in t["name"] for s in nd)}

    def attn(self, l, n1, B, T):
        H, KH, dh = self.H, self.KH, self.dh
        q = F.linear(n1, self.w(f"L{l}.wq")).view(B, T, H, dh)
        k = F.linear(n1, self.w(f"L{l}.wk")).view(B, T, KH, dh)
        v = F.linear(n1, self.w(f"L{l}.wv")).view(B, T, KH, dh)
        cos, sin = self.cos[:T].view(1, T, 1, -1), self.sin[:T].view(1, T, 1, -1)
        q, k = rope(q, cos, sin), rope(k, cos, sin)
        y = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            is_causal=True,
            enable_gqa=(KH != H),
        )
        return y.transpose(1, 2).reshape(B, T, H * dh)

    def mpk(self, l, n1, B, T):
        H, dh = self.H, self.dh
        q = F.linear(n1, self.w(f"L{l}.wq")).view(B, T, H, dh)
        k = F.linear(n1, self.w(f"L{l}.wk")).view(B, T, H, dh)
        v = F.linear(n1, self.w(f"L{l}.wv")).view(B, T, H, dh)
        rp = F.linear(n1, self.w(f"L{l}.mpk_wr"))
        y = mpk_scan(
            q,
            k,
            v,
            rp,
            self.w(f"L{l}.mpk_trans"),
            self.w(f"L{l}.mpk_u"),
            self.w(f"L{l}.mpk_qn"),
            self.w(f"L{l}.mpk_p0"),
            self.w(f"L{l}.mpk_br"),
            self.S,
            self.rec_dtype,
        )
        y = rms(y.float(), self.w(f"L{l}.o_norm"), self.eps)  # per-head RMSNorm over dh
        return y.reshape(B, T, H * dh).to(n1.dtype)

    def wedge(self, l, n1, B, T):
        z = F.linear(n1, self.w(f"L{l}.wedge_z"))
        p, c = wedge_head(z.float(), self.rec_dtype)
        p, c = p.to(n1.dtype), c.to(n1.dtype)
        g = F.linear(p, self.w(f"L{l}.wedge_p")) + F.linear(c, self.w(f"L{l}.wedge_c"))
        al = torch.sigmoid(
            F.linear(n1, self.w(f"L{l}.wedge_a")) + F.linear(g, self.w(f"L{l}.wedge_b"))
        )
        return al * n1 + (1.0 - al) * g

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        B, T = tokens.shape
        x = F.embedding(tokens, self.w("embed"))
        for l, kind in enumerate(self.mixers):
            n1 = rms(x, self.w(f"L{l}.norm1"), self.eps)
            if kind == "gqa":
                ctx = self.attn(l, n1, B, T)
            elif kind == "mpk":
                ctx = self.mpk(l, n1, B, T)
            elif kind == "wedge":
                ctx = self.wedge(l, n1, B, T)
            else:
                raise ValueError(kind)
            x = x + F.linear(ctx, self.w(f"L{l}.wo"))
            n2 = rms(x, self.w(f"L{l}.norm2"), self.eps)
            h = F.silu(F.linear(n2, self.w(f"L{l}.wgate"))) * F.linear(n2, self.w(f"L{l}.wup"))
            x = x + F.linear(h, self.w(f"L{l}.wdown"))
        x = rms(x, self.w("final_norm"), self.eps)
        return F.linear(x, self.w("lm_head"))


class BCIRAdamW:
    """bcir_opt_step (adamw_fp32): global-norm clip, then per element in FP64
    m1 = b1 m1 + (1-b1) g ; m2 = b2 m2 + (1-b2) g^2 (stored FP32) ;
    w = w (1 - lr wd [decay tensors]) - lr / bc1 * m1 / (sqrt(m2 / bc2) + eps)."""

    def __init__(
        self, named_params, no_decay, *, beta1=0.9, beta2=0.95, eps=1e-8, wd=0.1, clip=1.0
    ):
        self.items = [(n, p, n.replace("__", ".") not in no_decay) for n, p in named_params]
        self.b1, self.b2, self.eps, self.wd, self.clip = beta1, beta2, eps, wd, clip
        self.m1 = {n: torch.zeros_like(p, dtype=torch.float32) for n, p, _ in self.items}
        self.m2 = {n: torch.zeros_like(p, dtype=torch.float32) for n, p, _ in self.items}
        self.b1p = self.b2p = 1.0
        self.step_n = 0

    @torch.no_grad()
    def step(self, lr: float) -> tuple[float, bool]:
        sq = sum(p.grad.double().pow(2).sum() for _, p, _ in self.items)
        gnorm = float(sq.sqrt())
        cs = self.clip / gnorm if (self.clip > 0 and gnorm > self.clip) else 1.0
        self.b1p *= self.b1
        self.b2p *= self.b2
        bc1, bc2 = 1.0 - self.b1p, 1.0 - self.b2p
        for n, p, dec in self.items:
            g = p.grad.double() * cs
            m1 = self.b1 * self.m1[n].double() + (1 - self.b1) * g
            m2 = self.b2 * self.m2[n].double() + (1 - self.b2) * g * g
            self.m1[n].copy_(m1)
            self.m2[n].copy_(m2)
            fac = (1.0 - lr * self.wd) if (dec and self.wd > 0) else 1.0
            p.copy_(p.double() * fac - (lr / bc1) * m1 / ((m2 / bc2).sqrt() + self.eps))
        self.step_n += 1
        return gnorm, cs < 1.0

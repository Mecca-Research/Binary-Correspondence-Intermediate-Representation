"""4.8M memory-ablation backbone: Arch-7d-style 3:1 Gated DeltaNet / NoPE attention hybrid,
plus two optional additions:
  * a Titans-style deep neural memory branch (arXiv 2501.00663, MAG-style gated branch,
    2-layer MLP memory updated at test time by chunked gradient descent with momentum and decay);
  * two explicit readouts for structured retrieval: an entity pointer over question tokens
    and a compositional relation-path classifier (hop 1, hop 2 or NONE).
Exact joins happen outside the model (kb.py)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Cfg:
    vocab: int = 1280
    d: int = 224
    layers: int = 8
    pattern: str = "GGGAGGGA"  # G = gated DeltaNet, A = global NoPE softmax attention
    heads: int = 4
    ff: int = 512
    chunk: int = 64
    memory: bool = False  # Titans deep memory branch
    mem_layer: int = 5  # block that carries the memory branch
    mem_heads: int = 2
    mem_dim: int = 64
    mem_hidden: int = 128
    mem_chunk: int = 64
    mem_lr_max: float = 0.5
    readouts: bool = False  # structured-retrieval readouts
    n_rel: int = 5
    hop_readout: bool = False  # per-hop relation readout over question words, with a stop decision
    ans_readout: bool = False  # relation-matched answer readout: pointer over the returned records
    canon: bool = True  # Canon-A: causal depthwise conv (k=4) on each block's mixer input


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return (
            x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype) * self.w
        )


def gdn_chunk(q, k, v, g, beta, C):
    """Chunkwise gated delta rule. q,k,v: (B,H,T,D) fp32 with q,k L2-normalised; g: (B,H,T) log decay <= 0;
    beta: (B,H,T) in (0,1). Recurrence: S <- exp(g_t) S; S <- S + beta_t k_t (v_t - S^T k_t)^T; o_t = S^T q_t."""
    B, H, T, D = q.shape
    pad = (C - T % C) % C
    if pad:
        q, k, v = (F.pad(x, (0, 0, 0, pad)) for x in (q, k, v))
        g = F.pad(g, (0, pad))
        beta = F.pad(beta, (0, pad))
    N = q.shape[2] // C
    q, k, v = (x.reshape(B, H, N, C, D) for x in (q, k, v))
    g = g.reshape(B, H, N, C).cumsum(-1)
    beta = beta.reshape(B, H, N, C)
    kb = k * beta[..., None]
    vb = v * beta[..., None]
    tri = torch.ones(C, C, dtype=torch.bool, device=q.device)
    low_incl = torch.tril(tri)
    dmask = (g[..., :, None] - g[..., None, :]).masked_fill(~low_incl, float("-inf")).exp()
    L = (kb @ k.transpose(-1, -2)) * dmask
    L = L.masked_fill(low_incl, 0.0) if False else torch.tril(L, -1)
    eye = torch.eye(C, dtype=q.dtype, device=q.device)
    Tinv = torch.linalg.solve_triangular(eye + L, eye.expand_as(L), upper=False, unitriangular=True)
    u = Tinv @ vb  # (B,H,N,C,D)
    w = Tinv @ (kb * g.exp()[..., None])
    S = q.new_zeros(B, H, D, D)
    outs = []
    qk_all = (q @ k.transpose(-1, -2)) * dmask  # causal incl diag
    for n in range(N):
        gn = g[:, :, n]
        vnew = u[:, :, n] - w[:, :, n] @ S
        o = (q[:, :, n] * gn.exp()[..., None]) @ S + qk_all[:, :, n] @ vnew
        outs.append(o)
        glast = gn[..., -1]
        S = (
            S * glast.exp()[..., None, None]
            + (k[:, :, n] * (glast[..., None] - gn).exp()[..., None]).transpose(-1, -2) @ vnew
        )
    o = torch.stack(outs, 2).reshape(B, H, N * C, D)
    return o[:, :, :T]


def gdn_recurrent(q, k, v, g, beta):
    B, H, T, D = q.shape
    S = q.new_zeros(B, H, D, D)
    outs = []
    for t in range(T):
        S = S * g[:, :, t].exp()[..., None, None]
        kt, vt = k[:, :, t], v[:, :, t]
        u = beta[:, :, t][..., None] * (vt - (kt[..., None, :] @ S).squeeze(-2))
        S = S + kt[..., :, None] * u[..., None, :]
        outs.append((q[:, :, t][..., None, :] @ S).squeeze(-2))
    return torch.stack(outs, 2)


class GDN(nn.Module):
    def __init__(self, c: Cfg):
        super().__init__()
        d, H = c.d, c.heads
        self.H, self.D, self.C = H, d // H, c.chunk
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.ab = nn.Linear(d, 2 * H, bias=True)
        self.gate = nn.Linear(d, d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.A_log = nn.Parameter(torch.log(torch.empty(H).uniform_(1, 16)))
        self.onorm = RMSNorm(self.D)

    def forward(self, x):
        B, T, d = x.shape
        q, k, v = self.qkv(x).float().view(B, T, 3, self.H, self.D).permute(2, 0, 3, 1, 4)
        q = F.normalize(F.silu(q), dim=-1) / math.sqrt(self.D)
        k = F.normalize(F.silu(k), dim=-1)
        a, b = self.ab(x).float().view(B, T, 2, self.H).permute(2, 0, 3, 1)
        g = -self.A_log.exp()[None, :, None] * F.softplus(a - 4.0) / 16.0
        beta = torch.sigmoid(b)
        with torch.autocast("cpu", enabled=False):
            o = gdn_chunk(q, k, v, g, beta, self.C) if T > 1 else gdn_recurrent(q, k, v, g, beta)
        o = self.onorm(o).permute(0, 2, 1, 3).reshape(B, T, d)
        return self.o(o.to(x.dtype) * F.silu(self.gate(x)))


class Attn(nn.Module):
    def __init__(self, c: Cfg):
        super().__init__()
        self.H, self.D = c.heads, c.d // c.heads
        self.qkv = nn.Linear(c.d, 3 * c.d, bias=False)
        self.o = nn.Linear(c.d, c.d, bias=False)

    def forward(self, x):
        B, T, d = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.H, self.D).permute(2, 0, 3, 1, 4)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o(o.transpose(1, 2).reshape(B, T, d))


class NeuralMemory(nn.Module):
    """Titans-style deep memory M(x) = x + W2 silu(W1 x), one per head, state carried across chunks.
    Chunk c reads with M_{c-1} (strictly causal) and then writes with one gradient step of
    sum_t theta_t ||M(k_t) - v_t||^2, momentum eta_c and forgetting alpha_c (both per chunk)."""

    def __init__(self, c: Cfg):
        super().__init__()
        self.Hm, self.Dm, self.Hh, self.C, self.lr_max = (
            c.mem_heads,
            c.mem_dim,
            c.mem_hidden,
            c.mem_chunk,
            c.mem_lr_max,
        )
        inner = self.Hm * self.Dm
        self.qkv = nn.Linear(c.d, 3 * inner, bias=False)
        self.gates = nn.Linear(c.d, 3 * self.Hm, bias=True)  # theta, eta, alpha
        with torch.no_grad():
            self.gates.bias.view(3, self.Hm)[1].fill_(2.0)  # momentum ~0.88
            self.gates.bias.view(3, self.Hm)[2].fill_(-4.0)  # forget ~0.02
        self.W1_0 = nn.Parameter(torch.randn(self.Hm, self.Dm, self.Hh) / math.sqrt(self.Dm))
        self.W2_0 = nn.Parameter(torch.zeros(self.Hm, self.Hh, self.Dm))
        self.max1 = 4.0 * math.sqrt(self.Hh)  # about 4x the initial Frobenius norm of W1
        self.max2 = 4.0 * math.sqrt(self.Hh)
        self.norm = RMSNorm(self.Dm)
        self.o = nn.Linear(inner, c.d, bias=False)
        self.out_gate = nn.Linear(c.d, c.d, bias=True)
        with torch.no_grad():
            self.out_gate.bias.fill_(-2.0)

    def forward(self, x):
        B, T, d = x.shape
        Hm, Dm, C = self.Hm, self.Dm, self.C
        q, k, v = self.qkv(x).float().view(B, T, 3, Hm, Dm).permute(2, 0, 3, 1, 4)  # (B,Hm,T,Dm)
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)
        v = F.normalize(v, dim=-1)
        th, et, al = self.gates(x).float().view(B, T, 3, Hm).permute(2, 0, 3, 1)  # (B,Hm,T)
        theta = torch.sigmoid(th) * self.lr_max
        pad = (C - T % C) % C
        if pad:
            q, k, v = (F.pad(z, (0, 0, 0, pad)) for z in (q, k, v))
            theta = F.pad(theta, (0, pad))  # padded tokens write nothing
            et = F.pad(et, (0, pad), value=0.0)
            al = F.pad(al, (0, pad), value=-30.0)
        N = q.shape[2] // C
        W1 = self.W1_0.unsqueeze(0).expand(B, -1, -1, -1)
        W2 = self.W2_0.unsqueeze(0).expand(B, -1, -1, -1)
        S1 = torch.zeros_like(W1)
        S2 = torch.zeros_like(W2)
        reads = []
        with torch.autocast("cpu", enabled=False):
            reads = self._scan(q, k, v, theta, et, al, W1, W2, S1, S2, N, C)
        r = torch.cat(reads, 2)[:, :, :T]
        r = self.norm(r).permute(0, 2, 1, 3).reshape(B, T, Hm * Dm)
        return torch.sigmoid(self.out_gate(x)) * self.o(r.to(x.dtype))

    def _scan(self, q, k, v, theta, et, al, W1, W2, S1, S2, N, C):
        reads = []
        for n in range(N):
            sl = slice(n * C, (n + 1) * C)
            qn, kn, vn = q[:, :, sl], k[:, :, sl], v[:, :, sl]
            reads.append(qn + F.silu(qn @ W1) @ W2)  # read with M_{c-1}
            h = kn @ W1
            a = F.silu(h)
            err = (
                (2.0 / C) * (kn + a @ W2 - vn) * theta[:, :, sl, None]
            )  # d mean-loss / d y, weighted
            gW2 = a.transpose(-1, -2) @ err
            sg = torch.sigmoid(h)
            dh = (err @ W2.transpose(-1, -2)) * (sg * (1 + h * (1 - sg)))
            gW1 = kn.transpose(-1, -2) @ dh
            # Stabilisers: clip each chunk's inner gradient to unit Frobenius norm per head, cap momentum
            # at 0.9, and keep the fast weights inside a fixed norm ball. Without them the recall-only run
            # diverged to NaN by step 100.
            gn = torch.sqrt(
                (gW1**2).sum((-1, -2), keepdim=True) + (gW2**2).sum((-1, -2), keepdim=True)
            )
            sc = 1.0 / torch.clamp(gn, min=1.0)
            gW1, gW2 = gW1 * sc, gW2 * sc
            eta = 0.9 * torch.sigmoid(et[:, :, sl].mean(-1))[..., None, None]
            alpha = torch.sigmoid(al[:, :, sl].mean(-1))[..., None, None]
            S1 = eta * S1 - gW1
            S2 = eta * S2 - gW2
            W1 = self._ball((1 - alpha) * W1 + S1, self.max1)
            W2 = self._ball((1 - alpha) * W2 + S2, self.max2)
        return reads

    @staticmethod
    def _ball(W, r):
        n = torch.sqrt((W**2).sum((-1, -2), keepdim=True) + 1e-12)
        return W * (r / torch.clamp(n, min=r)).clamp(max=1.0)


class FFN(nn.Module):
    def __init__(self, c: Cfg):
        super().__init__()
        self.wi = nn.Linear(c.d, 2 * c.ff, bias=False)
        self.wo = nn.Linear(c.ff, c.d, bias=False)

    def forward(self, x):
        a, b = self.wi(x).chunk(2, -1)
        return self.wo(F.silu(a) * b)


class Canon(nn.Module):
    """Canon-A layer: h + causal depthwise conv1d(h), kernel 4, initialised to zero (starts as identity)."""

    def __init__(self, d, k=4):
        super().__init__()
        self.k = k
        self.conv = nn.Conv1d(d, d, k, groups=d, bias=False)
        nn.init.zeros_(self.conv.weight)

    def forward(self, h):
        y = F.pad(h.transpose(1, 2), (self.k - 1, 0))
        return h + self.conv(y).transpose(1, 2)


class Block(nn.Module):
    def __init__(self, c: Cfg, kind: str, with_mem: bool):
        super().__init__()
        self.n1, self.n2 = RMSNorm(c.d), RMSNorm(c.d)
        self.canon = Canon(c.d) if c.canon else None
        self.mix = GDN(c) if kind == "G" else Attn(c)
        self.mem = NeuralMemory(c) if with_mem else None
        self.ffn = FFN(c)

    def forward(self, x):
        h = self.n1(x)
        if self.canon is not None:
            h = self.canon(h)
        y = self.mix(h)
        if self.mem is not None:
            y = y + self.mem(h)
        x = x + y
        return x + self.ffn(self.n2(x))


class Model(nn.Module):
    def __init__(self, c: Cfg):
        super().__init__()
        self.c = c
        self.emb = nn.Embedding(c.vocab, c.d)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.blocks = nn.ModuleList(
            Block(c, kind, c.memory and i == c.mem_layer) for i, kind in enumerate(c.pattern)
        )
        self.norm = RMSNorm(c.d)
        if c.readouts:
            self.ptr_q = nn.Linear(c.d, c.d, bias=False)
            self.r1 = nn.Linear(c.d, c.n_rel)
            self.r2 = nn.Linear(c.d, c.n_rel + 1)
            if c.hop_readout:
                # One attention per hop picks the question word that names that hop's relation; one
                # classifier, shared by both hops, maps the picked word (its embedding plus a projection of
                # its hidden state) to a relation. A stop head on the question's end decides whether a
                # second hop exists. A new composition of known relation words can then be read out.
                self.hop_q = nn.Linear(c.d, 2 * c.d, bias=False)
                self.hop_k = nn.Linear(c.d, c.d, bias=False)
                self.hop_v = nn.Linear(c.d, c.d, bias=False)
                self.hop_rel = nn.Linear(c.d, c.n_rel)
                self.hop_stop = nn.Linear(c.d, 1)
            if c.ans_readout:
                # Relation-matched answer readout (2026-12-24): at the ANS token, a query built from the
                # hidden state plus an embedding of the relation the answer must come through (the last hop
                # of the path) scores each returned record at its relation token (or its NOREC token). The
                # answer is the chosen record's object, or ABSTAIN when NOREC is chosen. Supervised with the
                # record that holds the answer, so the readout must match the relation, not the record's
                # type or its position.
                self.ans_q = nn.Linear(c.d, c.d, bias=False)
                self.ans_rel = nn.Embedding(c.n_rel, c.d)
                self.ans_k = nn.Linear(c.d, c.d, bias=False)
        for n, p in self.named_parameters():
            if p.dim() == 2 and "emb" not in n:
                nn.init.normal_(p, std=0.02)
            if n.endswith(".o.weight") or n.endswith("wo.weight"):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * c.layers))

    def forward(self, tok):
        x = self.emb(tok)
        for b in self.blocks:
            x = b(x)
        h = self.norm(x)
        return h, h @ self.emb.weight.t()

    def readout(self, h, qend_b, qend_t, qmask, x=None):
        """h: (B,T,d). qend_b/qend_t: index of each question's QEND. qmask: (Q,T) bool, the question's tokens.
        x: (B,T) token ids (needed by the per-hop readout).
        Returns pointer logits over positions (Q,T), r1 logits, r2 logits (index 0 = no second hop)."""
        hq = h[qend_b, qend_t]  # (Q,d)
        ptr = torch.einsum("qd,qtd->qt", self.ptr_q(hq), h[qend_b]) / math.sqrt(self.c.d)
        ptr = ptr.masked_fill(~qmask, float("-inf"))
        if not self.c.hop_readout:
            return ptr, self.r1(hq), self.r2(hq)
        hb = h[qend_b]  # (Q,T,d)
        keys = self.hop_k(hb)
        vals = self.emb(x[qend_b]).to(hb.dtype) + self.hop_v(hb)
        q1, q2 = self.hop_q(hq).chunk(2, dim=-1)
        outs = []
        for q in (q1, q2):
            s = torch.einsum("qd,qtd->qt", q, keys) / math.sqrt(self.c.d)
            a = torch.softmax(s.masked_fill(~qmask, float("-inf")), dim=-1)
            outs.append(self.hop_rel(torch.einsum("qt,qtd->qd", a, vals)))
        l2 = torch.cat([self.hop_stop(hq), outs[1]], dim=-1)
        return ptr, outs[0], l2

    def answer_readout(self, h, x, ans_b, ans_t, cand, rel, detach=False):
        """h: (B,T,d), x: (B,T) tokens. ans_b/ans_t: (Q,) position of each question's ANS token.
        cand: (Q,K) position of each returned record's key token (its relation token, or NOREC), -1 = none.
        rel: (Q,) relation the answer comes through. Returns (Q,K) logits, -inf where there is no record.
        detach: train the readout without its loss reaching the backbone or the shared embedding."""
        if detach:
            h = h.detach()
        hq = h[ans_b, ans_t]
        q = self.ans_q(hq) + self.ans_rel(rel).to(hq.dtype)
        valid = cand >= 0
        cp = cand.clamp(min=0)
        hk = h[ans_b[:, None], cp]  # (Q,K,d)
        ek = self.emb(x[ans_b[:, None], cp]).to(hk.dtype)
        if detach:
            ek = ek.detach()
        keys = self.ans_k(hk + ek)
        s = torch.einsum("qd,qkd->qk", q, keys) / math.sqrt(self.c.d)
        return s.masked_fill(~valid, float("-inf"))


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())

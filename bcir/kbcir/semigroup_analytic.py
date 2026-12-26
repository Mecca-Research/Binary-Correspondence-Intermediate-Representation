"""C0-semigroups, Lie-Trotter/Trotter-Kato splitting, Modified Feynman-Kac & SIFK
hybrid divergence-pathwise gradients, Kalman-BSDE adjoint filtering, Cauchy contour
integration, Nachbin exponential-type bounds, and Hartley/Poisson transforms for BCIR.

Pure Python stdlib (zero external dependencies). Provides the executable conformance
oracle for the Haswell-EP C11+AVX2 engine and M1-M5 verification suite.

This module is an opt-in research/verification instrument (quarantined off the hot
planning/lowering path in tools/perf/import_graph.py).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Callable, Sequence


class SemigroupAnalyticError(ValueError):
    """Invalid generator, contour, transform dimension, or failed analytic contract."""


# ---------------------------------------------------------------------------
# Basic scalar & small dense FP64 matrix helpers (pure Python stdlib)
# ---------------------------------------------------------------------------


def _softplus(x: float) -> float:
    if x > 20.0:
        return x
    if x < -20.0:
        return math.exp(x)
    return math.log1p(math.exp(x))


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _mat_eye(n: int) -> list[list[float]]:
    return [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]


def _mat_mul(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> list[list[float]]:
    n = len(a)
    m = len(b[0])
    k_dim = len(b)
    return [[sum(a[i][k] * b[k][j] for k in range(k_dim)) for j in range(m)] for i in range(n)]


def _mat_frob(a: Sequence[Sequence[float]]) -> float:
    return math.sqrt(sum(v * v for row in a for v in row))


def _mat_frob_diff(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> float:
    return math.sqrt(sum((a[i][j] - b[i][j]) ** 2 for i in range(len(a)) for j in range(len(a[i]))))


def _jacobi_sym_eigenvalues(sym: Sequence[Sequence[float]], max_iter: int = 120) -> list[float]:
    n = len(sym)
    a = [list(row) for row in sym]
    for _ in range(max_iter):
        p, q, mx = 0, 1, 0.0
        for i in range(n):
            for j in range(i + 1, n):
                v = abs(a[i][j])
                if v > mx:
                    mx, p, q = v, i, j
        if mx < 1e-15:
            break
        app, aqq, apq = a[p][p], a[q][q], a[p][q]
        tau = (aqq - app) / (2.0 * apq)
        t = (
            (1.0 / (tau + math.hypot(1.0, tau)))
            if tau >= 0.0
            else (-1.0 / (-tau + math.hypot(1.0, tau)))
        )
        c = 1.0 / math.hypot(1.0, t)
        s = t * c
        for k in range(n):
            if k != p and k != q:
                akp, akq = a[k][p], a[k][q]
                a[k][p] = a[p][k] = c * akp - s * akq
                a[k][q] = a[q][k] = s * akp + c * akq
        a[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq
        a[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq
        a[p][q] = a[q][p] = 0.0
    return [a[i][i] for i in range(n)]


def matrix_op_norm2(m: Sequence[Sequence[float]]) -> float:
    """Exact spectral 2-norm ||M||_2 = sqrt(lambda_max(M^T M)) via Jacobi eigensolver."""
    n = len(m)
    mtm = [[sum(m[k][i] * m[k][j] for k in range(n)) for j in range(n)] for i in range(n)]
    evals = _jacobi_sym_eigenvalues(mtm)
    return math.sqrt(max(0.0, max(evals)))


def matrix_expm(a: Sequence[Sequence[float]]) -> list[list[float]]:
    """High-precision scaling-and-squaring FP64 matrix exponential exp(A)."""
    n = len(a)
    nrm = _mat_frob(a)
    s = 0
    while nrm > 0.25:
        nrm *= 0.5
        s += 1
    scale = math.ldexp(1.0, -s)
    a_s = [[a[i][j] * scale for j in range(n)] for i in range(n)]
    total = _mat_eye(n)
    term = _mat_eye(n)
    for k in range(1, 28):
        term = _mat_mul(term, a_s)
        inv_k = 1.0 / k
        for i in range(n):
            for j in range(n):
                term[i][j] *= inv_k
                total[i][j] += term[i][j]
        if _mat_frob(term) < 1e-16:
            break
    for _ in range(s):
        total = _mat_mul(total, total)
    return total


def _solve_real(
    a_in: Sequence[Sequence[float]], b_in: Sequence[Sequence[float]]
) -> list[list[float]]:
    n = len(a_in)
    m = len(b_in[0])
    a = [list(row) for row in a_in]
    b = [list(row) for row in b_in]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(a[r][col]))
        if abs(a[piv][col]) < 1e-15:
            raise SemigroupAnalyticError("Singular matrix in real linear solve")
        if piv != col:
            a[col], a[piv] = a[piv], a[col]
            b[col], b[piv] = b[piv], b[col]
        inv_d = 1.0 / a[col][col]
        for c in range(n):
            a[col][c] *= inv_d
        for c in range(m):
            b[col][c] *= inv_d
        for r in range(n):
            if r == col:
                continue
            f = a[r][col]
            if f == 0.0:
                continue
            for c in range(n):
                a[r][c] -= f * a[col][c]
            for c in range(m):
                b[r][c] -= f * b[col][c]
    return b


def _inv_complex_zI_minus_a(z: complex, a: Sequence[Sequence[float]]) -> list[list[complex]]:
    n = len(a)
    m = [[(z if i == j else 0j) - a[i][j] for j in range(n)] for i in range(n)]
    b = [[1.0 + 0j if i == j else 0j for j in range(n)] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[piv][col]) < 1e-15:
            raise SemigroupAnalyticError(f"Contour point {z} hits spectrum of A")
        if piv != col:
            m[col], m[piv] = m[piv], m[col]
            b[col], b[piv] = b[piv], b[col]
        inv_d = 1.0 / m[col][col]
        for c in range(n):
            m[col][c] *= inv_d
            b[col][c] *= inv_d
        for r in range(n):
            if r == col:
                continue
            f = m[r][col]
            if f == 0j:
                continue
            for c in range(n):
                m[r][c] -= f * m[col][c]
                b[r][c] -= f * b[col][c]
    return b


# ---------------------------------------------------------------------------
# M1: BCIR-CSD C0-Semigroup Generation, Lumer-Phillips & Trotter-Kato Splitting
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LumerPhillipsCertificate:
    """Certificate for monotonic C0-semigroup contraction ||exp(tA)||_2 <= exp(mu2 * t)."""

    mu2_log_norm: float
    strictly_contractive: bool
    growth_bound_at_t1: float


def verify_lumer_phillips_contraction(
    generator_a: Sequence[Sequence[float]],
) -> LumerPhillipsCertificate:
    """Compute logarithmic 2-norm mu_2(A) = lambda_max((A + A^T)/2) for Lumer-Phillips certification."""
    n = len(generator_a)
    if n == 0 or any(len(row) != n for row in generator_a):
        raise SemigroupAnalyticError("Generator A must be a non-empty square matrix")
    sym = [[0.5 * (generator_a[i][j] + generator_a[j][i]) for j in range(n)] for i in range(n)]
    mu2 = max(_jacobi_sym_eigenvalues(sym))
    return LumerPhillipsCertificate(
        mu2_log_norm=mu2,
        strictly_contractive=(mu2 < 0.0),
        growth_bound_at_t1=math.exp(mu2),
    )


def csd_semigroup_forward(
    x: Sequence[float], a_logits: Sequence[float], omegas: Sequence[float]
) -> list[float]:
    """BCIR Contractive Skew-Dissipative (BCIR-CSD) Cayley-Strang C0-semigroup step (dt=1)."""
    d = len(x)
    if d % 2 != 0 or len(a_logits) != d // 2 or len(omegas) != d // 2:
        raise SemigroupAnalyticError("CSD requires even d with len(a_logits)==len(omegas)==d//2")
    y = [0.0] * d
    for k in range(d // 2):
        g = math.exp(-_softplus(a_logits[k]))
        th = 0.5 * omegas[k]
        dn = 1.0 / (1.0 + th * th)
        c = (1.0 - th * th) * dn
        s = (2.0 * th) * dn
        x0, x1 = x[2 * k], x[2 * k + 1]
        y[2 * k] = g * (c * x0 - s * x1)
        y[2 * k + 1] = g * (s * x0 + c * x1)
    return y


def csd_semigroup_backward(
    x: Sequence[float],
    a_logits: Sequence[float],
    omegas: Sequence[float],
    dy: Sequence[float],
) -> tuple[list[float], list[float], list[float]]:
    """Exact analytical backward pass (including 2D exterior wedge torque dL/domega)."""
    d = len(x)
    half = d // 2
    dx = [0.0] * d
    da = [0.0] * half
    dw = [0.0] * half
    for k in range(half):
        g = math.exp(-_softplus(a_logits[k]))
        sig = _sigmoid(a_logits[k])
        th = 0.5 * omegas[k]
        dn = 1.0 / (1.0 + th * th)
        c = (1.0 - th * th) * dn
        s = (2.0 * th) * dn
        x0, x1 = x[2 * k], x[2 * k + 1]
        dy0, dy1 = dy[2 * k], dy[2 * k + 1]
        z0 = g * (c * x0 - s * x1)
        z1 = g * (s * x0 + c * x1)
        dx[2 * k] = g * (c * dy0 + s * dy1)
        dx[2 * k + 1] = g * (-s * dy0 + c * dy1)
        da[k] = -(dy0 * z0 + dy1 * z1) * sig
        dw[k] = (dy1 * z0 - dy0 * z1) * dn
    return dx, da, dw


def cayley_orthogonal(skew_c: Sequence[Sequence[float]], dt: float) -> list[list[float]]:
    """Exact SO(n) Cayley transform (I - 0.5*dt*C)^(-1) (I + 0.5*dt*C) for skew-symmetric C."""
    n = len(skew_c)
    left = [
        [(1.0 if i == j else 0.0) - 0.5 * dt * skew_c[i][j] for j in range(n)] for i in range(n)
    ]
    right = [
        [(1.0 if i == j else 0.0) + 0.5 * dt * skew_c[i][j] for j in range(n)] for i in range(n)
    ]
    return _solve_real(left, right)


def trotter_kato_split(
    b_op: Sequence[Sequence[float]],
    c_op: Sequence[Sequence[float]],
    steps: int,
    t: float = 1.0,
    method: str = "cayley_strang",
) -> list[list[float]]:
    """Compute (e^{dt B} e^{dt C})^n (lie_trotter), Strang, or BCIR Cayley-Strang splitting."""
    if steps <= 0:
        raise SemigroupAnalyticError("steps must be positive")
    n = len(b_op)
    dt = t / steps
    dt_b = [[dt * b_op[i][j] for j in range(n)] for i in range(n)]
    dt_b2 = [[0.5 * dt * b_op[i][j] for j in range(n)] for i in range(n)]
    dt_c = [[dt * c_op[i][j] for j in range(n)] for i in range(n)]
    if method == "lie_trotter":
        step_m = _mat_mul(matrix_expm(dt_b), matrix_expm(dt_c))
    elif method == "strang":
        eb2 = matrix_expm(dt_b2)
        step_m = _mat_mul(_mat_mul(eb2, matrix_expm(dt_c)), eb2)
    elif method == "cayley_strang":
        eb2 = matrix_expm(dt_b2)
        step_m = _mat_mul(_mat_mul(eb2, cayley_orthogonal(c_op, dt)), eb2)
    else:
        raise SemigroupAnalyticError(f"Unknown splitting method: {method}")
    acc = _mat_eye(n)
    for _ in range(steps):
        acc = _mat_mul(acc, step_m)
    return acc


# ---------------------------------------------------------------------------
# M2: Modified Feynman-Kac Exact Riccati PDE & Novel SIFK Hybrid Gradient Theorem
# ---------------------------------------------------------------------------


def feynman_kac_ou_exact_riccati(
    x0: Sequence[float],
    lam: float,
    sigma: float,
    kappa: float,
    c_term: float,
    t_horizon: float = 1.0,
    rk_steps: int = 2000,
) -> float:
    """Exact RK4 Riccati solution of the Ornstein-Uhlenbeck Feynman-Kac PDE at (0, x0)."""
    d = len(x0)
    x0_sq = sum(v * v for v in x0)
    b_r = c_term
    log_a = 0.0
    h = t_horizon / rk_steps
    sig2 = sigma * sigma
    for _ in range(rk_steps):
        k1b = kappa - 2.0 * lam * b_r - sig2 * b_r * b_r
        b2 = b_r + 0.5 * h * k1b
        k2b = kappa - 2.0 * lam * b2 - sig2 * b2 * b2
        b3 = b_r + 0.5 * h * k2b
        k3b = kappa - 2.0 * lam * b3 - sig2 * b3 * b3
        b4 = b_r + h * k3b
        k4b = kappa - 2.0 * lam * b4 - sig2 * b4 * b4
        k1a = -0.5 * d * sig2 * b_r
        k2a = -0.5 * d * sig2 * b2
        k3a = -0.5 * d * sig2 * b3
        k4a = -0.5 * d * sig2 * b4
        b_r += (h / 6.0) * (k1b + 2.0 * k2b + 2.0 * k3b + k4b)
        log_a += (h / 6.0) * (k1a + 2.0 * k2a + 2.0 * k3a + k4a)
    return math.exp(log_a - 0.5 * b_r * x0_sq)


def sifk_hybrid_gradient_estimate(
    theta: Sequence[float],
    loss_nonsmooth: Callable[[Sequence[float]], float],
    loss_smooth: Callable[[Sequence[float]], float],
    grad_smooth: Callable[[Sequence[float]], Sequence[float]],
    sigma: float = 0.08,
    n_pairs: int = 32,
    seed: int = 0,
) -> list[float]:
    """BCIR Hybrid Divergence-Pathwise (SIFK: Stein + BEL Feynman-Kac) Gradient Theorem.

    Computes an unbiased, control-variate-reduced gradient of E[g(theta + sigma * xi)]:
        grad_SIFK = 0.5*(grad_sm(th+s*xi) + grad_sm(th-s*xi))
                  + ((dg(th+s*xi) - dg(th-s*xi)) / (2*sigma)) * xi
    where dg = loss_nonsmooth - loss_smooth.
    """
    if sigma <= 0.0 or n_pairs <= 0:
        raise SemigroupAnalyticError("sigma and n_pairs must be positive")
    d = len(theta)
    rng = random.Random(seed)
    acc = [0.0] * d
    for _ in range(n_pairs):
        xi = [rng.gauss(0.0, 1.0) for _ in range(d)]
        tp = [theta[j] + sigma * xi[j] for j in range(d)]
        tm = [theta[j] - sigma * xi[j] for j in range(d)]
        dg_p = loss_nonsmooth(tp) - loss_smooth(tp)
        dg_m = loss_nonsmooth(tm) - loss_smooth(tm)
        gp = grad_smooth(tp)
        gm = grad_smooth(tm)
        score = (dg_p - dg_m) / (2.0 * sigma)
        for j in range(d):
            acc[j] += 0.5 * (gp[j] + gm[j]) + score * xi[j]
    inv_n = 1.0 / n_pairs
    return [v * inv_n for v in acc]


# ---------------------------------------------------------------------------
# M3: Kalman-BSDE Adjoint Filter
# ---------------------------------------------------------------------------


class KalmanBSDEFilter:
    """Split-microbatch Kalman-BSDE Adjoint Filter tracking martingale volatility Z_t."""

    def __init__(
        self,
        dim: int,
        lr: float = 0.05,
        wd: float = 0.0,
        beta2: float = 0.95,
        beta_r: float = 0.95,
        q_proc: float = 0.05,
        k_min: float = 0.02,
        k_max: float = 0.90,
    ) -> None:
        self.dim = dim
        self.lr = lr
        self.wd = wd
        self.beta2 = beta2
        self.beta_r = beta_r
        self.q_proc = q_proc
        self.k_min = k_min
        self.k_max = k_max
        self.step_count = 0
        self.y = [0.0] * dim
        self.p = [0.0] * dim
        self.r = [0.0] * dim
        self.m2 = [0.0] * dim

    def step(
        self,
        weights: list[float],
        g1: Sequence[float],
        g2: Sequence[float],
    ) -> tuple[list[float], list[float]]:
        """Apply one Kalman-BSDE step given independent split-batch gradients (g1, g2)."""
        if len(weights) != self.dim or len(g1) != self.dim or len(g2) != self.dim:
            raise SemigroupAnalyticError("Dimension mismatch in KalmanBSDEFilter.step")
        self.step_count += 1
        first = self.step_count == 1
        inv_bc2 = 1.0 / (1.0 - self.beta2**self.step_count)
        inv_bcr = 1.0 / (1.0 - self.beta_r**self.step_count)
        gains = [0.0] * self.dim
        for i in range(self.dim):
            gbar = 0.5 * (g1[i] + g2[i])
            diff = 0.5 * (g1[i] - g2[i])
            z_var = diff * diff
            self.m2[i] = self.beta2 * self.m2[i] + (1.0 - self.beta2) * gbar * gbar
            vhat = self.m2[i] * inv_bc2
            self.r[i] = self.beta_r * self.r[i] + (1.0 - self.beta_r) * z_var
            rhat = self.r[i] * inv_bcr + 1e-12
            sig_pow = self.y[i] * self.y[i] + 1e-12
            p_pred = rhat if first else (self.p[i] + self.q_proc * sig_pow)
            k_gain = max(self.k_min, min(self.k_max, p_pred / (p_pred + rhat)))
            self.y[i] = gbar if first else ((1.0 - k_gain) * self.y[i] + k_gain * gbar)
            self.p[i] = (1.0 - k_gain) * p_pred
            gains[i] = k_gain
            w = weights[i]
            w -= self.lr * self.wd * w
            w -= self.lr * self.y[i] / (math.sqrt(vhat) + 1e-8)
            weights[i] = w
        return weights, gains


# ---------------------------------------------------------------------------
# M4: Cauchy's Integral Formula Contour Quadrature & Nachbin's Theorem
# ---------------------------------------------------------------------------


def cauchy_contour_inv_sqrt(
    a_spd: Sequence[Sequence[float]],
    m_points: int = 32,
    center_w: float = 1.25,
    semi_a: float = 1.05,
    semi_b: float = 0.65,
) -> list[list[float]]:
    """Conformal w = sqrt(z) elliptical Cauchy contour quadrature for SPD A^(-1/2).

    Evaluates A^(-1/2) = (1/(pi*i)) oint_{Gamma_w} (w^2 I - A)^(-1) dw.
    """
    if m_points <= 0:
        raise SemigroupAnalyticError("m_points must be positive")
    n = len(a_spd)
    acc = [[0.0] * n for _ in range(n)]
    for m in range(m_points):
        th = (2.0 * math.pi * m) / m_points
        cth, sth = math.cos(th), math.sin(th)
        w = complex(center_w + semi_a * cth, semi_b * sth)
        inv_m = _inv_complex_zI_minus_a(w * w, a_spd)
        coef = complex((2.0 / m_points) * (semi_b * cth), (2.0 / m_points) * (semi_a * sth))
        for i in range(n):
            for j in range(n):
                acc[i][j] += (coef * inv_m[i][j]).real
    return acc


@dataclass(frozen=True)
class NachbinGrowthBound:
    """Nachbin exponential-type & Cauchy-Hadamard pole radius bound from Cauchy contour."""

    tau_estimated: float
    pole_radius_est: float
    appears_entire: bool


def verify_nachbin_exponential_type(
    func: Callable[[complex], complex],
    contour_radius: float = 1.5,
    m_points: int = 64,
    max_order: int = 14,
) -> NachbinGrowthBound:
    """Extract Taylor coefficients c_n via Cauchy's integral formula and certify Nachbin type tau."""
    if contour_radius <= 0.0 or m_points < 2 * max_order:
        raise SemigroupAnalyticError("Invalid contour_radius or m_points for Nachbin verifier")
    c_mags: list[float] = []
    for n in range(max_order + 1):
        s = 0j
        for m in range(m_points):
            th = (2.0 * math.pi * m) / m_points
            z = complex(contour_radius * math.cos(th), contour_radius * math.sin(th))
            s += func(z) * complex(math.cos(-n * th), math.sin(-n * th))
        c_mags.append(abs(s) / (m_points * (contour_radius**n)))
    best_tau = 0.0
    log_fact = 0.0
    for n in range(1, max_order + 1):
        log_fact += math.log(n)
        if n >= max(6, max_order - 4) and c_mags[n] > 1e-14:
            est = math.exp((log_fact + math.log(c_mags[n])) / n)
            if est > best_tau:
                best_tau = est
    pole_rad = (c_mags[max_order] ** (-1.0 / max_order)) if c_mags[max_order] > 1e-15 else 1e9
    # For a meromorphic function with pole at R_p, |c_n| ~ R_p^{-n} so (n!|c_n|)^{1/n} grows linearly with n
    t_mid = 0.0
    if max_order >= 12 and c_mags[max_order - 4] > 1e-14 and c_mags[max_order] > 1e-14:
        t_mid = math.exp(
            (math.lgamma(max_order - 3) + math.log(c_mags[max_order - 4])) / (max_order - 4)
        )
    t_hi = 0.0
    if c_mags[max_order] > 1e-14:
        t_hi = math.exp((math.lgamma(max_order + 1) + math.log(c_mags[max_order])) / max_order)
    appears_entire = not (t_mid > 0.0 and t_hi > 1.20 * t_mid)
    return NachbinGrowthBound(
        tau_estimated=best_tau,
        pole_radius_est=pole_rad,
        appears_entire=appears_entire,
    )


# ---------------------------------------------------------------------------
# M5: Real-to-Real Involutory DHT & Modified Poisson Kernel Semigroup
# ---------------------------------------------------------------------------


def dht_radix2(x: Sequence[float]) -> list[float]:
    """Exact orthonormal involutory real-to-real Bracewell radix-2 Discrete Hartley Transform."""
    n = len(x)
    if n == 0 or (n & (n - 1)) != 0:
        raise SemigroupAnalyticError("dht_radix2 requires power-of-two length >= 1")
    a = [float(v) for v in x]
    if n == 1:
        return a
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            a[i], a[j] = a[j], a[i]
    for i in range(0, n, 2):
        u, v = a[i], a[i + 1]
        a[i], a[i + 1] = u + v, u - v
    if n >= 4:
        for i in range(0, n, 4):
            e0, e1, o0, o1 = a[i], a[i + 1], a[i + 2], a[i + 3]
            a[i], a[i + 2] = e0 + o0, e0 - o0
            a[i + 1], a[i + 3] = e1 + o1, e1 - o1
    m = 8
    while m <= n:
        h = m >> 1
        q = m >> 2
        step = (2.0 * math.pi) / m
        ct = [math.cos(k * step) for k in range(q)]
        st = [math.sin(k * step) for k in range(q)]
        for base in range(0, n, m):
            e0, o0 = a[base], a[base + h]
            a[base], a[base + h] = e0 + o0, e0 - o0
            eq, oq = a[base + q], a[base + h + q]
            a[base + q], a[base + h + q] = eq + oq, eq - oq
            for k in range(1, q):
                k2 = h - k
                c, s = ct[k], st[k]
                ok, ok2 = a[base + h + k], a[base + h + k2]
                t1 = c * ok + s * ok2
                t2 = s * ok - c * ok2
                ek, ek2 = a[base + k], a[base + k2]
                a[base + k], a[base + h + k] = ek + t1, ek - t1
                a[base + k2], a[base + h + k2] = ek2 + t2, ek2 - t2
        m <<= 1
    inv_sn = 1.0 / math.sqrt(n)
    return [v * inv_sn for v in a]


def poisson_spherical_attention(
    q: Sequence[float],
    keys: Sequence[Sequence[float]],
    values: Sequence[Sequence[float]],
    radius: float,
) -> list[float]:
    """Zero-exp causal spherical-ball Poisson kernel attention (p=4, strictly positive)."""
    if not (0.0 < radius < 1.0) or not keys or len(keys) != len(values):
        raise SemigroupAnalyticError("Invalid radius or empty/mismatched keys/values")
    q_inv = 1.0 / math.sqrt(sum(v * v for v in q) + 1e-6)
    qh = [v * q_inv for v in q]
    a_r = 1.0 + radius * radius
    b_r = 2.0 * radius
    omr2 = (1.0 - radius) ** 2
    weights: list[float] = []
    for k in keys:
        k_inv = 1.0 / math.sqrt(sum(v * v for v in k) + 1e-6)
        cos_sim = sum(qh[c] * k[c] * k_inv for c in range(len(q)))
        den = max(a_r - b_r * cos_sim, 1e-6)
        s = omr2 / den
        weights.append((s * s) * (s * s))
    z = sum(weights)
    d_v = len(values[0])
    return [sum(weights[j] * values[j][c] for j in range(len(values))) / z for c in range(d_v)]


def verify_poisson_semigroup_and_hartley_diag(
    n: int = 128, r1: float = 0.60, r2: float = 0.75
) -> tuple[float, float]:
    """Verify exact Poisson semigroup P_{r1}*P_{r2} == P_{r1*r2} and DHT diagonalization."""
    if n <= 0 or (n & (n - 1)) != 0:
        raise SemigroupAnalyticError("n must be a power of two")

    def pk(r: float) -> list[float]:
        return [
            (1.0 - r * r) / (1.0 - 2.0 * r * math.cos(2.0 * math.pi * k / n) + r * r) / n
            for k in range(n)
        ]

    p1, p2, p12 = pk(r1), pk(r2), pk(r1 * r2)
    conv = [sum(p1[j] * p2[(k - j) % n] for j in range(n)) for k in range(n)]
    semi_err = max(abs(conv[k] - p12[k]) for k in range(n))

    rng = random.Random(2026)
    x = [rng.gauss(0.0, 1.0) for _ in range(n)]
    y = [sum(p1[j] * x[(k - j) % n] for j in range(n)) for k in range(n)]
    hx = dht_radix2(x)
    hy = dht_radix2(y)
    diag_err = 0.0
    for k in range(n):
        f = k if k <= n // 2 else (n - k)
        eig = (
            ((1.0 + r1**n) / (1.0 - r1**n)) if f == 0 else ((r1**f + r1 ** (n - f)) / (1.0 - r1**n))
        )
        diag_err = max(diag_err, abs(hy[k] - eig * hx[k]))
    return semi_err, diag_err

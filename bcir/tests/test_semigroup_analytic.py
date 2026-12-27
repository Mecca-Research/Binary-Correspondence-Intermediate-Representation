"""Tests for C0-semigroups (BCIR-CSD), Lie-Trotter/Trotter-Kato splitting,
Modified Feynman-Kac & SIFK hybrid divergence-pathwise gradient theorem,
Kalman-BSDE adjoint filter, Cauchy contour quadrature, Nachbin exponential-type
bounds, and Real-to-Real Hartley / Poisson kernel semigroup.

Pure Python stdlib (no pytest dependency).
"""

from __future__ import annotations

from contextlib import contextmanager
import math
import random
import re

from bcir.kbcir.semigroup_analytic import (
    KalmanBSDEFilter,
    SemigroupAnalyticError,
    _jacobi_sym_eigenvalues,
    cauchy_contour_inv_sqrt,
    cayley_orthogonal,
    csd_semigroup_backward,
    csd_semigroup_forward,
    dht_radix2,
    feynman_kac_ou_exact_riccati,
    matrix_expm,
    matrix_op_norm2,
    poisson_spherical_attention,
    sifk_hybrid_gradient_estimate,
    trotter_kato_split,
    verify_lumer_phillips_contraction,
    verify_nachbin_exponential_type,
    verify_poisson_semigroup_and_hartley_diag,
)


@contextmanager
def _raises(exc_type, match=None):
    try:
        yield
    except exc_type as exc:
        if match is not None and not re.search(match, str(exc)):
            raise AssertionError(f"Expected {match!r} in {str(exc)!r}") from exc
        return
    raise AssertionError(f"Expected {exc_type.__name__} to be raised")


def test_m1_lumer_phillips_vs_non_normal_kreiss_explosion():
    # Non-normal 6x6 Jordan matrix with spectral radius rho = 0.95 < 1 still amplifies transiently
    n = 6
    rho = 0.95
    m_nn = [[0.0] * n for _ in range(n)]
    for i in range(n):
        m_nn[i][i] = rho
        if i + 1 < n:
            m_nn[i][i + 1] = 1.5
    # Verify non-normal generator has positive mu2 (not dissipative)
    p = m_nn
    for _ in range(15):
        p = [[sum(p[i][k] * m_nn[k][j] for k in range(n)) for j in range(n)] for i in range(n)]
    assert matrix_op_norm2(p) > 50.0

    # BCIR-CSD generator with exact same spectral radius rho = 0.95 certifies monotonic contraction
    alpha = -math.log(rho)
    a_csd = [[0.0] * n for _ in range(n)]
    omegas = [0.5, 1.1, 1.7]
    for k in range(n // 2):
        i = 2 * k
        a_csd[i][i] = -alpha
        a_csd[i + 1][i + 1] = -alpha
        a_csd[i][i + 1] = -omegas[k]
        a_csd[i + 1][i] = omegas[k]
    cert = verify_lumer_phillips_contraction(a_csd)
    assert cert.strictly_contractive
    assert abs(cert.mu2_log_norm - (-alpha)) < 1e-12
    assert abs(cert.growth_bound_at_t1 - rho) < 1e-12
    e_csd = matrix_expm(a_csd)
    assert abs(matrix_op_norm2(e_csd) - rho) < 1e-11


def test_m1_csd_exact_lie_algebra_torque_gradcheck():
    x = [0.7, -0.4, 1.2, 0.3, -0.9, 0.8]
    a_logits = [-2.0, -0.5, 0.4]
    omegas = [0.6, -1.1, 0.85]
    dy = [0.3, -0.8, 0.5, 0.9, -0.2, 0.4]
    y = csd_semigroup_forward(x, a_logits, omegas)
    # Strictly contractive: ||y||_2 < ||x||_2
    assert math.sqrt(sum(v * v for v in y)) < math.sqrt(sum(v * v for v in x))
    dx, da, dw = csd_semigroup_backward(x, a_logits, omegas, dy)

    eps = 1e-6

    def loss_fn(xv, av, wv):
        yv = csd_semigroup_forward(xv, av, wv)
        return sum(dy[i] * yv[i] for i in range(len(dy)))

    for i in range(len(x)):
        xp, xm = list(x), list(x)
        xp[i] += eps
        xm[i] -= eps
        fd = (loss_fn(xp, a_logits, omegas) - loss_fn(xm, a_logits, omegas)) / (2.0 * eps)
        assert abs(dx[i] - fd) < 1e-8
    for k in range(len(a_logits)):
        ap, am = list(a_logits), list(a_logits)
        ap[k] += eps
        am[k] -= eps
        fd = (loss_fn(x, ap, omegas) - loss_fn(x, am, omegas)) / (2.0 * eps)
        assert abs(da[k] - fd) < 1e-8
    for k in range(len(omegas)):
        wp, wm = list(omegas), list(omegas)
        wp[k] += eps
        wm[k] -= eps
        fd = (loss_fn(x, a_logits, wp) - loss_fn(x, a_logits, wm)) / (2.0 * eps)
        assert abs(dw[k] - fd) < 1e-8


def test_m1_trotter_kato_splitting_orders_and_cayley_orthogonality():
    b_op = [
        [-0.4, 0.08, 0.0, 0.0],
        [0.08, -0.6, 0.05, 0.0],
        [0.0, 0.05, -0.5, 0.07],
        [0.0, 0.0, 0.07, -0.7],
    ]
    c_op = [
        [0.0, -0.8, 0.3, 0.0],
        [0.8, 0.0, -0.5, 0.2],
        [-0.3, 0.5, 0.0, -0.7],
        [0.0, -0.2, 0.7, 0.0],
    ]
    q = cayley_orthogonal(c_op, 0.25)
    # Q^T Q == I to machine precision
    for i in range(4):
        for j in range(4):
            dot = sum(q[r][i] * q[r][j] for r in range(4))
            assert abs(dot - (1.0 if i == j else 0.0)) < 1e-14
    a_tot = [[b_op[i][j] + c_op[i][j] for j in range(4)] for i in range(4)]
    exact = matrix_expm(a_tot)

    def rel_err(mat):
        num = math.sqrt(sum((mat[i][j] - exact[i][j]) ** 2 for i in range(4) for j in range(4)))
        den = math.sqrt(sum(exact[i][j] ** 2 for i in range(4) for j in range(4)))
        return num / den

    e_lt_8 = rel_err(trotter_kato_split(b_op, c_op, 8, method="lie_trotter"))
    e_lt_16 = rel_err(trotter_kato_split(b_op, c_op, 16, method="lie_trotter"))
    e_cs_8 = rel_err(trotter_kato_split(b_op, c_op, 8, method="cayley_strang"))
    e_cs_16 = rel_err(trotter_kato_split(b_op, c_op, 16, method="cayley_strang"))
    # Lie-Trotter halves error (~2x), Cayley-Strang quarters error (~4x)!
    assert 1.9 < (e_lt_8 / e_lt_16) < 2.15
    assert 3.85 < (e_cs_8 / e_cs_16) < 4.15


def test_m2_feynman_kac_riccati_and_sifk_gradient_theorem():
    u_val = feynman_kac_ou_exact_riccati(
        [0.7, -0.5, 0.4, -0.8], lam=0.6, sigma=0.8, kappa=0.5, c_term=0.4
    )
    assert abs(u_val - 0.46900552) < 1e-6

    # Exact smooth quadratic: SIFK with exact surrogate has ZERO variance (recovers exact gradient!)
    target = [1.0, -0.5, 0.8, -0.3]
    theta = [0.2, 0.4, -0.1, 0.7]

    def g_sm(t):
        return 0.5 * sum((t[i] - target[i]) ** 2 for i in range(len(t)))

    def grad_sm(t):
        return [t[i] - target[i] for i in range(len(t))]

    g_exact = sifk_hybrid_gradient_estimate(
        theta, g_sm, g_sm, grad_sm, sigma=0.1, n_pairs=4, seed=7
    )
    for i in range(4):
        assert abs(g_exact[i] - (theta[i] - target[i])) < 1e-13

    # Non-smooth INT4-quantized loss: SIFK stays aligned with true smoothed gradient
    def q4(v):
        return max(-8.0, min(7.0, round(v / 0.15))) * 0.15

    def g_q4(t):
        return 0.5 * sum((q4(t[i]) - target[i]) ** 2 for i in range(len(t)))

    g_sifk = sifk_hybrid_gradient_estimate(
        theta, g_q4, g_sm, grad_sm, sigma=0.08, n_pairs=64, seed=11
    )
    assert sum(g_sifk[i] * (theta[i] - target[i]) for i in range(4)) > 0.5


def test_m3_kalman_bsde_adjoint_filter_reduces_heteroscedastic_noise():
    rng = random.Random(42)
    dim = 16
    w_star = [rng.gauss(0.0, 1.0) for _ in range(dim)]
    sig = [0.02 if i < 8 else 2.0 for i in range(dim)]
    w = [0.0] * dim
    flt = KalmanBSDEFilter(dim=dim, lr=0.06, q_proc=0.05)
    init_loss = 0.5 * sum((w[i] - w_star[i]) ** 2 for i in range(dim))
    for _ in range(150):
        g1 = [(w[i] - w_star[i]) + sig[i] * rng.gauss(0.0, 1.0) for i in range(dim)]
        g2 = [(w[i] - w_star[i]) + sig[i] * rng.gauss(0.0, 1.0) for i in range(dim)]
        w, gains = flt.step(w, g1, g2)
        assert all(0.02 <= k <= 0.90 for k in gains)
    final_loss = 0.5 * sum((w[i] - w_star[i]) ** 2 for i in range(dim))
    assert final_loss < 0.25 * init_loss


def test_m4_cauchy_contour_inv_sqrt_and_nachbin_verifier():
    # Diagonalized 4x4 SPD matrix with spectrum [0.36, 0.81, 1.69, 3.61] -> sqrt in [0.6, 1.9]
    spec = [0.36, 0.81, 1.69, 3.61]
    a_spd = [[spec[i] if i == j else 0.0 for j in range(4)] for i in range(4)]
    est = cauchy_contour_inv_sqrt(a_spd, m_points=32)
    for i in range(4):
        for j in range(4):
            ref = (1.0 / math.sqrt(spec[i])) if i == j else 0.0
            assert abs(est[i][j] - ref) < 1e-8

    # Nachbin exponential-type verifier: exp((-0.15 + 0.8j)*z) -> exact tau = hypot(0.15, 0.8)
    b_csd = verify_nachbin_exponential_type(lambda z: complex(math.e) ** (complex(-0.15, 0.8) * z))
    assert b_csd.appears_entire
    assert abs(b_csd.tau_estimated - math.hypot(0.15, 0.8)) < 1e-6

    # Meromorphic pole at R = 2.0 must be flagged non-entire with pole_radius_est ~ 2.0
    b_pole = verify_nachbin_exponential_type(lambda z: 1.0 / (1.0 - 0.5 * z))
    assert not b_pole.appears_entire
    assert abs(b_pole.pole_radius_est - 2.0) < 1e-4


def test_m5_dht_involutory_and_poisson_semigroup_attention():
    rng = random.Random(101)
    for n in (8, 32, 64):
        x = [rng.gauss(0.0, 1.0) for _ in range(n)]
        hx = dht_radix2(x)
        hhx = dht_radix2(hx)
        # Involutory H^2 = I and Parseval energy ||Hx||_2 == ||x||_2
        assert max(abs(hhx[i] - x[i]) for i in range(n)) < 1e-13
        assert abs(sum(v * v for v in hx) - sum(v * v for v in x)) < 1e-12

    semi_err, diag_err = verify_poisson_semigroup_and_hartley_diag(n=64, r1=0.5, r2=0.6)
    assert semi_err < 1e-14
    assert diag_err < 1e-13

    # Spherical-ball Poisson attention focuses sharply on aligned key
    q = [1.0, 0.0, 0.0, 0.0]
    keys = [[1.0, 0.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]
    vals = [[10.0, 0.0], [0.0, 10.0], [5.0, 5.0]]
    out = poisson_spherical_attention(q, keys, vals, radius=0.9)
    assert out[0] > 9.9 and out[1] < 0.1

    # Direct closed-form comparison against reported B^8 (p=4) and p=2 Poisson kernels
    r = 0.5
    q2 = [1.0, 0.0]
    k2 = [[1.0, 0.0], [0.0, 1.0]]
    v2 = [[1.0], [0.0]]
    eps = 1e-6
    cos_aligned = 1.0 / (1.0 + eps)
    den_a = 1.0 + r * r - 2.0 * r * cos_aligned
    den_o = 1.0 + r * r
    for pwr in (4, 2):
        w_a = (1.0 - r * r) / (den_a**pwr)
        w_o = (1.0 - r * r) / (den_o**pwr)
        expected = w_a / (w_a + w_o)
        got = poisson_spherical_attention(q2, k2, v2, radius=r, exponent=pwr)[0]
        assert abs(got - expected) < 1e-12

    with _raises(SemigroupAnalyticError):
        dht_radix2([1.0, 2.0, 3.0])
    with _raises(SemigroupAnalyticError):
        poisson_spherical_attention(q, keys, vals, radius=1.2)


def test_m1_jacobi_convergence_enforced_on_large_block_diagonal():
    # 120 stable blocks [[-4, 3], [3, -4]] (evals -1, -7) + 1 unstable block [[-1, 2], [2, -1]] (eval +1)
    n_blocks = 121
    n = 2 * n_blocks
    mat = [[0.0] * n for _ in range(n)]
    for b in range(120):
        i = 2 * b
        mat[i][i] = mat[i + 1][i + 1] = -4.0
        mat[i][i + 1] = mat[i + 1][i] = 3.0
    mat[240][240] = mat[241][241] = -1.0
    mat[240][241] = mat[241][240] = 2.0
    cert = verify_lumer_phillips_contraction(mat)
    assert not cert.strictly_contractive
    assert abs(cert.mu2_log_norm - 1.0) < 1e-12

    # Unconverged Jacobi must refuse rather than emit a false certificate
    with _raises(SemigroupAnalyticError, "exceeded max_rotations"):
        _jacobi_sym_eigenvalues(mat, max_rotations=10)
    # Non-finite entries must refuse rather than short-circuit convergence
    with _raises(SemigroupAnalyticError, "finite"):
        verify_lumer_phillips_contraction([[float("nan"), 1.0], [1.0, -2.0]])

    # Stiff generator with huge negative block + small unstable block (eval +1) must NOT certify
    stiff_unstable = [[-1e14, 0.0, 0.0], [0.0, -1.0, 2.0], [0.0, 2.0, -1.0]]
    cert_stiff = verify_lumer_phillips_contraction(stiff_unstable)
    assert not cert_stiff.strictly_contractive
    assert abs(cert_stiff.mu2_log_norm - 1.0) < 1e-12

    # Stiff block-diagonal contractive generator must still certify contraction
    stiff_stable = [[-1e14, 0.0, 0.0], [0.0, -1.0, 0.5], [0.0, 0.5, -1.0]]
    cert_stiff_ok = verify_lumer_phillips_contraction(stiff_stable)
    assert cert_stiff_ok.strictly_contractive
    assert abs(cert_stiff_ok.mu2_log_norm - (-0.5)) < 1e-12

    # Dense rank-deficient matrix with exact 0 eigenvalue must converge and not certify contraction
    rank_def = [[-1.0, 1.0, 0.0], [1.0, -2.0, 1.0], [0.0, 1.0, -1.0]]
    cert_rd = verify_lumer_phillips_contraction(rank_def)
    assert not cert_rd.strictly_contractive
    assert abs(cert_rd.mu2_log_norm) < 1e-12

    # Rectangular & extreme-scale matrix_op_norm2
    assert abs(matrix_op_norm2([[3.0, 4.0]]) - 5.0) < 1e-12
    assert abs(matrix_op_norm2([[3.0], [4.0]]) - 5.0) < 1e-12
    assert abs(matrix_op_norm2([[3e200, 4e200]]) - 5e200) < 1e188

    # Overflow-safe matrix_expm on huge negative entries (terminates to exact zero) & overflow error
    assert matrix_expm([[-1e200]]) == [[0.0]]
    assert matrix_expm([[-1e308]]) == [[0.0]]
    with _raises(SemigroupAnalyticError, "overflowed"):
        matrix_expm([[1e200]])


def test_m4_cauchy_contour_auto_derives_and_validates_spectrum():
    # Spectrum outside old fixed (0.2, 2.3) ellipse: sqrt(9) = 3.0 -> must auto-enclose and hit 1/3
    est = cauchy_contour_inv_sqrt([[9.0]], m_points=32)
    assert abs(est[0][0] - (1.0 / 3.0)) < 1e-10
    est48 = cauchy_contour_inv_sqrt([[9.0]], m_points=48)
    assert abs(est48[0][0] - (1.0 / 3.0)) < 1e-15

    # Small and extreme scales must preserve scale invariance without false singularity errors
    est_tiny = cauchy_contour_inv_sqrt([[1e-16]], m_points=64)
    assert abs(est_tiny[0][0] - 1e8) / 1e8 < 1e-13
    est_sub = cauchy_contour_inv_sqrt([[1e-200]], m_points=64)
    assert abs(est_sub[0][0] - 1e100) / 1e100 < 1e-13
    est_big = cauchy_contour_inv_sqrt([[1e200]], m_points=64)
    assert abs(est_big[0][0] - 1e-100) / 1e-100 < 1e-13

    # Wide SPD spectrum [0.04, 16.0] (kappa=400) -> sqrt in [0.2, 4.0]
    a_wide = [[0.04, 0.0], [0.0, 16.0]]
    est_w = cauchy_contour_inv_sqrt(a_wide, m_points=64)
    assert abs(est_w[0][0] - 5.0) < 1e-7
    assert abs(est_w[1][1] - 0.25) < 1e-7

    # Explicit contour excluding positive root w=3 must raise
    with _raises(SemigroupAnalyticError, "does not strictly enclose"):
        cauchy_contour_inv_sqrt([[9.0]], m_points=32, center_w=1.25, semi_a=1.05, semi_b=0.65)
    # Explicit contour touching w <= 0 must raise
    with _raises(SemigroupAnalyticError, "strictly positive"):
        cauchy_contour_inv_sqrt([[1.0]], m_points=32, center_w=1.0, semi_a=1.0, semi_b=0.5)
    # Non-finite contour parameters must raise
    with _raises(SemigroupAnalyticError, "finite"):
        cauchy_contour_inv_sqrt([[1.0]], m_points=32, center_w=float("nan"), semi_a=0.5, semi_b=0.5)
    # Non-SPD input must raise
    with _raises(SemigroupAnalyticError, "strictly positive definite"):
        cauchy_contour_inv_sqrt([[-1.0, 0.0], [0.0, 2.0]], m_points=32)


def test_m4_nachbin_sparse_meromorphic_and_entire_tails():
    # Odd meromorphic response z / (1 - z^2/4): vanishing even Taylor terms, poles at +-2
    b_odd_pole = verify_nachbin_exponential_type(lambda z: z / (1.0 - (z * z) / 4.0))
    assert not b_odd_pole.appears_entire
    assert abs(b_odd_pole.pole_radius_est - 2.0) < 1e-4

    # Period-3 sparse meromorphic response z^2 / (1 - z^3/8): poles at |z| = 2
    b_p3_pole = verify_nachbin_exponential_type(lambda z: (z * z) / (1.0 - (z * z * z) / 8.0))
    assert not b_p3_pole.appears_entire
    assert abs(b_p3_pole.pole_radius_est - 2.0) < 1e-4

    # Sparse even entire function cosh(1.5*z) -> entire with exact type tau = 1.5
    b_cosh = verify_nachbin_exponential_type(
        lambda z: 0.5 * (complex(math.e) ** (1.5 * z) + complex(math.e) ** (-1.5 * z))
    )
    assert b_cosh.appears_entire
    assert abs(b_cosh.tau_estimated - 1.5) < 1e-6

    # Exact low- and high-degree polynomials (including z^10 + z^14) -> entire with tau = 0
    b_poly = verify_nachbin_exponential_type(lambda z: 1.0 + 2.0 * z + 3.0 * z * z)
    assert b_poly.appears_entire
    assert b_poly.tau_estimated == 0.0

    b_hi_poly = verify_nachbin_exponential_type(lambda z: (z**10) + (z**14))
    assert b_hi_poly.appears_entire
    assert b_hi_poly.tau_estimated == 0.0
    assert b_hi_poly.pole_radius_est >= 1e9

    # Far meromorphic pole 1 / (1 - z/10) must NOT be misclassified as an exact polynomial
    b_far_pole = verify_nachbin_exponential_type(lambda z: 1.0 / (1.0 - 0.1 * z))
    assert not b_far_pole.appears_entire
    assert abs(b_far_pole.pole_radius_est - 10.0) < 1e-3

    # Aliased high power z^64 on m_points=64 must fail interior verification rather than certify
    b_alias = verify_nachbin_exponential_type(lambda z: z**64, m_points=64)
    assert not b_alias.appears_entire

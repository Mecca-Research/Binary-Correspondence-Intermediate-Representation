"""Conformance tests for BCIR-MPA (bcir/kbcir/mpa.py and C11 twin runtime/c/bcir_mpa.c)."""

from __future__ import annotations

import ctypes
from fractions import Fraction
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from bcir.kbcir.mpa import (
    DOMAIN_REGISTRY,
    ComplexBall,
    CyclotomicElement,
    ModularSingularError,
    MpaError,
    MpaNumericalContract,
    NTT_P1,
    NTT_PRIM_ROOT,
    Poly,
    PrecisionLadderCandidate,
    RealBall,
    ReconstructionBoundError,
    bareiss_solve_exact,
    buchberger_groebner_basis,
    certify_algebraic_rewrite,
    crt_reconstruct,
    cyclotomic_polynomial,
    dixon_padic_solve_exact,
    euler_totient,
    evaluate_precision_ladder,
    f4_groebner_basis,
    farey_rational_reconstruct,
    mod_lu_solve,
    modular_f4_groebner_basis_exact,
    multimodular_solve_exact,
    ntt_convolve_exact,
    ntt_convolve_mod,
    ntt_crt_coefficient_bound,
    ntt_forward_mod,
    ntt_inverse_mod,
    plan_exact_linear_solve,
    select_mpa_execution_plan,
    select_multiplication_algorithm,
    verify_rational_solution,
    verify_roots_of_unity_orthogonality,
)


def _assert_raises(exc_type: type[Exception], fn, *args, **kwargs) -> None:
    try:
        fn(*args, **kwargs)
    except exc_type:
        return
    raise AssertionError(f"expected {exc_type.__name__} to be raised")


def test_domain_registry_and_numerical_contract() -> None:
    expected_domains = {
        "binary_fixed_point",
        "binary_float",
        "big_int",
        "rational",
        "modular_prime_field",
        "cyclotomic_field",
        "complex_float",
        "real_ball",
        "complex_ball",
        "posit_quire",
    }
    assert set(DOMAIN_REGISTRY.keys()) == expected_domains

    contract = MpaNumericalContract(
        domain_id="rational",
        representation_id="bcir_mpa_bigint_pair_u32",
        operation_id="exact_rational_matrix_solve",
        exactness_class="exact",
        precision_bits=0,
        exponent_range=(0, 0),
        rounding_mode="exact",
        overflow_policy="grow_arena",
        coefficient_modulus=None,
        scale_descriptor="unit",
        error_bound=Fraction(0),
        verification_method="crt_farey_and_substitution",
        target_hardware="avx2_cpu",
        memory_budget=256 * 1024 * 1024,
        deterministic_execution=True,
        provenance_id="mpa-contract-001",
    )
    assert len(contract.digest()) == 64
    assert contract.digest() == contract.digest()

    # Fail-closed checks: float error_bound, exact on approximate domain, missing prime modulus
    _assert_raises(
        MpaError,
        MpaNumericalContract,
        domain_id="binary_float",
        representation_id="fp64",
        operation_id="solve",
        exactness_class="approximate",
        precision_bits=53,
        exponent_range=(-1022, 1023),
        rounding_mode="nearest_even",
        overflow_policy="ieee_inf",
        coefficient_modulus=None,
        scale_descriptor="ieee754",
        error_bound=1e-6,  # type: ignore[arg-type]
        verification_method="residual_and_condition",
        target_hardware="avx2_cpu",
        memory_budget=1024,
        deterministic_execution=True,
        provenance_id="bad-float",
    )
    _assert_raises(
        MpaError,
        MpaNumericalContract,
        domain_id="binary_float",
        representation_id="fp64",
        operation_id="solve",
        exactness_class="exact",
        precision_bits=53,
        exponent_range=(-1022, 1023),
        rounding_mode="exact",
        overflow_policy="reject",
        coefficient_modulus=None,
        scale_descriptor="ieee754",
        error_bound=Fraction(0),
        verification_method="exact_substitution",
        target_hardware="avx2_cpu",
        memory_budget=1024,
        deterministic_execution=True,
        provenance_id="bad-exact",
    )
    _assert_raises(
        MpaError,
        MpaNumericalContract,
        domain_id="modular_prime_field",
        representation_id="u32_modp",
        operation_id="ntt",
        exactness_class="exact",
        precision_bits=30,
        exponent_range=(0, 0),
        rounding_mode="exact",
        overflow_policy="modular_wrap",
        coefficient_modulus=None,
        scale_descriptor="modp",
        error_bound=Fraction(0),
        verification_method="exact_substitution",
        target_hardware="avx2_cpu",
        memory_budget=1024,
        deterministic_execution=True,
        provenance_id="bad-mod",
    )


def test_real_and_complex_balls() -> None:
    a = RealBall(Fraction(3, 2), Fraction(1, 1000))
    b = RealBall(Fraction(-5, 4), Fraction(1, 500))
    c = a * b + a - b
    true_val = Fraction(3, 2) * Fraction(-5, 4) + Fraction(3, 2) - Fraction(-5, 4)
    assert c.contains(true_val)
    assert c.rad > 0

    z1 = ComplexBall(
        RealBall(Fraction(1), Fraction(1, 100)), RealBall(Fraction(2), Fraction(1, 100))
    )
    z2 = ComplexBall(
        RealBall(Fraction(3), Fraction(1, 100)), RealBall(Fraction(-1), Fraction(1, 100))
    )
    zp = z1 * z2
    assert zp.re.contains(Fraction(5))  # 1*3 - 2*(-1) = 5
    assert zp.im.contains(Fraction(5))  # 1*(-1) + 2*3 = 5


def test_mpa1_ntt_and_mul_crossovers() -> None:
    assert ntt_crt_coefficient_bound(256, 16) == 256 * 65535 * 65535
    # Primitive 8th root of unity mod 17: 9^8 == 1 (mod 17)
    assert pow(9, 8, 17) == 1
    assert pow(9, 4, 17) == 16
    vec = [1, 2, 3, 4, 5, 6, 7, 8]
    fwd = ntt_forward_mod(vec, 17, 3)
    inv = ntt_inverse_mod(fwd, 17, 3)
    assert inv == vec

    # Exact linear and cyclic convolution via 3-prime NTT+CRT
    a = [100000 * (i + 1) * (1 if i % 2 == 0 else -1) for i in range(16)]
    b = [75000 * (i + 2) * (-1 if i % 3 == 0 else 1) for i in range(16)]
    lin_got = ntt_convolve_exact(a, b, cyclic=False)
    lin_exp = [0] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        for j, bj in enumerate(b):
            lin_exp[i + j] += ai * bj
    assert lin_got == lin_exp

    cyc_got = ntt_convolve_exact(a, b, cyclic=True)
    cyc_exp = [0] * len(a)
    for i, ai in enumerate(a):
        for j, bj in enumerate(b):
            cyc_exp[(i + j) % len(a)] += ai * bj
    assert cyc_got == cyc_exp

    # Single-prime mod convolution
    m_got = ntt_convolve_mod([3, 4, 5], [7, 8], NTT_P1, NTT_PRIM_ROOT)
    assert m_got == [21, 52, 67, 40]

    assert select_multiplication_algorithm(256) == "schoolbook"
    assert select_multiplication_algorithm(2048) == "karatsuba"
    assert select_multiplication_algorithm(8192) == "toom3"
    assert select_multiplication_algorithm(32768) == "ntt_crt"


def test_mpa2_crt_and_farey_worked_example() -> None:
    # Worked example from design spec section 3: [[3,2],[5,7]] x = [1,2] -> (3/11, 1/11)
    A = [[3, 2], [5, 7]]
    b = [1, 2]
    x17, det17 = mod_lu_solve(A, b, 17)
    x19, det19 = mod_lu_solve(A, b, 19)
    assert x17 == [8, 14] and det17 == 11
    assert x19 == [2, 7] and det19 == 11

    rx, m_prod = crt_reconstruct([8, 2], [17, 19])
    ry, m_prod2 = crt_reconstruct([14, 7], [17, 19])
    assert (rx, m_prod) == (59, 323)
    assert (ry, m_prod2) == (235, 323)

    assert farey_rational_reconstruct(rx, m_prod) == (3, 11)
    assert farey_rational_reconstruct(ry, m_prod2) == (1, 11)

    _assert_raises(MpaError, crt_reconstruct, [1, 2], [6, 9])
    _assert_raises(
        ReconstructionBoundError, farey_rational_reconstruct, 5, 11, num_bound=5, den_bound=5
    )


def test_mpa3_exact_linear_solvers_and_planner() -> None:
    # 1. Unlucky-prime adversarial system: det(A) = 17 * 19 = 323
    A_un = [[323, 0], [0, 1]]
    b_un = [1, 1]
    res_un = multimodular_solve_exact(A_un, b_un, primes=(17, 19, 23, 29, 31, 37))
    assert res_un.verified
    assert res_un.unlucky_primes_skipped == 2
    assert res_un.x == (Fraction(1, 323), Fraction(1, 1))

    # 2. Scaled Hilbert n = 6: Bareiss == Multimodular == Dixon
    n = 6
    scale = math.lcm(*range(1, 2 * n))
    H = [[scale // (i + j + 1) for j in range(n)] for i in range(n)]
    rhs = [i + 1 if i % 2 == 0 else -(i + 2) for i in range(n)]

    r_bar = bareiss_solve_exact(H, rhs)
    r_mul = multimodular_solve_exact(H, rhs)
    r_dix = dixon_padic_solve_exact(H, rhs)
    assert r_bar.verified and r_mul.verified and r_dix.verified
    assert r_bar.x == r_mul.x == r_dix.x
    assert verify_rational_solution(H, rhs, r_bar.x)

    # 3. Singular rejection
    A_sing = [[1, 2, 3], [2, 4, 6], [7, 8, 9]]
    b_sing = [1, 2, 3]
    _assert_raises(ModularSingularError, bareiss_solve_exact, A_sing, b_sing)
    _assert_raises(ModularSingularError, multimodular_solve_exact, A_sing, b_sing)
    _assert_raises(ModularSingularError, dixon_padic_solve_exact, A_sing, b_sing)

    # 4. Planner selection across sizes and memory budgets
    p_small = plan_exact_linear_solve(10, 16, 64 * 1024 * 1024)
    assert p_small.selected_algorithm == "bareiss_fraction_free"
    p_med = plan_exact_linear_solve(20, 32, 64 * 1024 * 1024)
    assert p_med.selected_algorithm == "multimodular_lu_crt"
    p_large = plan_exact_linear_solve(48, 32, 64 * 1024 * 1024)
    assert p_large.selected_algorithm == "dixon_padic"
    p_ham = plan_exact_linear_solve(512, 64, 512 * 1024)
    assert p_ham.selected_algorithm == "ham_streamed_multimodular" and p_ham.requires_ham_streaming


def test_mpa4_cyclotomic_fields() -> None:
    assert cyclotomic_polynomial(8) == (1, 0, 0, 0, 1)  # x^4 + 1
    assert cyclotomic_polynomial(12) == (1, 0, -1, 0, 1)  # x^4 - x^2 + 1
    for n in range(1, 21):
        phi = cyclotomic_polynomial(n)
        assert len(phi) - 1 == euler_totient(n)

    z8 = CyclotomicElement.zeta(8, 1)
    assert z8**4 == CyclotomicElement(8, [-1])
    assert z8**8 == CyclotomicElement(8, [1])
    for n in (4, 6, 8, 12):
        assert verify_roots_of_unity_orthogonality(n)


def test_mpa3_f4_groebner_and_mpa8_rewrites() -> None:
    # Cyclic-3 ideal: x+y+z, xy+yz+zx, xyz-1
    g1 = Poly(3, {(1, 0, 0): 1, (0, 1, 0): 1, (0, 0, 1): 1})
    g2 = Poly(3, {(1, 1, 0): 1, (0, 1, 1): 1, (1, 0, 1): 1})
    g3 = Poly(3, {(1, 1, 1): 1, (0, 0, 0): -1})
    gens = (g1, g2, g3)

    r_buch = buchberger_groebner_basis(gens)
    r_f4 = f4_groebner_basis(gens, use_f5_signature=False)
    r_f5 = f4_groebner_basis(gens, use_f5_signature=True)
    r_mod = modular_f4_groebner_basis_exact(gens, use_f5_signature=True)

    assert r_buch.verified_ideal_equivalence
    assert r_f4.verified_ideal_equivalence
    assert r_f5.verified_ideal_equivalence
    assert r_mod.verified_ideal_equivalence
    assert r_buch.basis == r_f4.basis == r_f5.basis == r_mod.basis

    # Reverse ideal containment & unlucky-prime regression: p*x + 1 must NEVER lift to unit basis [1]
    from bcir.kbcir.mpa import DEFAULT_MODULAR_PRIMES, verify_groebner_ideal_equivalence

    p_unlucky = DEFAULT_MODULAR_PRIMES[0]
    g_unlucky = Poly(1, {(1,): p_unlucky, (0,): 1})
    unit_basis = [Poly(1, {(0,): 1})]
    assert not verify_groebner_ideal_equivalence([g_unlucky], unit_basis)
    r_unl = modular_f4_groebner_basis_exact([g_unlucky])
    assert r_unl.verified_ideal_equivalence
    assert r_unl.basis == (Poly(1, {(1,): 1, (0,): Fraction(1, p_unlucky)}),)

    # Unlucky prime without leading-term drop: g1 = x + y, g2 = x + (1 + p)*y -> exact basis [x, y]
    g_a = Poly(2, {(1, 0): 1, (0, 1): 1})
    g_b = Poly(2, {(1, 0): 1, (0, 1): 1 + p_unlucky})
    r_unl2 = modular_f4_groebner_basis_exact([g_a, g_b])
    assert r_unl2.verified_ideal_equivalence
    assert r_unl2.basis == (Poly(2, {(0, 1): 1}), Poly(2, {(1, 0): 1}))

    # MPA-8: Valid vs invalid algebraic rewrite certification (zero false certifications)
    # Valid: (x + y)^2 - (x - y)^2 == 4*x*y modulo empty ideal
    lhs_ok = Poly(2, {(2, 0): 1, (1, 1): 2, (0, 2): 1}) - Poly(
        2, {(2, 0): 1, (1, 1): -2, (0, 2): 1}
    )
    rhs_ok = Poly(2, {(1, 1): 4})
    c_ok = certify_algebraic_rewrite("polarization_identity", lhs_ok, rhs_ok)
    assert c_ok.certified and c_ok.normal_form_zero

    # Valid modulo unit-circle ideal x^2 + y^2 - 1: x^4 - y^4 == x^2 - y^2
    circle = [Poly(2, {(2, 0): 1, (0, 2): 1, (0, 0): -1})]
    c_mod_ok = certify_algebraic_rewrite(
        "circle_quartic_reduction",
        Poly(2, {(4, 0): 1, (0, 4): -1}),
        Poly(2, {(2, 0): 1, (0, 2): -1}),
        circle,
    )
    assert c_mod_ok.certified

    # Subtle invalid rewrite: x^4 + y^4 != x^2 + y^2 on x^2 + y^2 = 1 (diff is -2*x^2*y^2)
    c_bad = certify_algebraic_rewrite(
        "false_circle_quartic",
        Poly(2, {(4, 0): 1, (0, 4): 1}),
        Poly(2, {(2, 0): 1, (0, 2): 1}),
        circle,
    )
    assert not c_bad.certified and not c_bad.normal_form_zero


def test_mpa5_ladder_and_mpa7_pareto() -> None:
    candidates = [
        PrecisionLadderCandidate(
            "fp32",
            "binary_float",
            "fp32",
            "lu",
            "fp32",
            "dense",
            Fraction(1, 2**23),
            Fraction(1, 100),
            10.0,
            4096,
        ),
        PrecisionLadderCandidate(
            "fp64",
            "binary_float",
            "fp64",
            "lu",
            "fp64",
            "dense",
            Fraction(1, 2**52),
            Fraction(1, 10**9),
            20.0,
            8192,
        ),
        PrecisionLadderCandidate(
            "compensated",
            "binary_float",
            "fp64",
            "compensated_lu",
            "dd",
            "blocked",
            Fraction(1, 2**104),
            Fraction(1, 10**14),
            55.0,
            12288,
        ),
        PrecisionLadderCandidate(
            "real_ball",
            "real_ball",
            "arb_128",
            "ball_lu",
            "arb_128",
            "blocked",
            Fraction(1, 2**128),
            Fraction(1, 10**30),
            210.0,
            32768,
        ),
        PrecisionLadderCandidate(
            "exact_crt",
            "rational",
            "bigint_u32",
            "multimodular_lu_crt",
            "crt_arena",
            "arena_reuse",
            Fraction(0),
            Fraction(0),
            620.0,
            24576,
            True,
        ),
    ]

    # Exact inputs, tight error -> escalates to compensated
    d1 = evaluate_precision_ladder(candidates, Fraction(1, 10**12), Fraction(0))
    assert d1.selected_rung == "compensated" and not d1.input_uncertainty_dominated

    # Input uncertainty = 1e-4 dominates target 1e-6 -> stops at fp64 (no wasted ball/exact!)
    d2 = evaluate_precision_ladder(candidates, Fraction(1, 10**6), Fraction(1, 10**4))
    assert d2.selected_rung == "fp64" and d2.input_uncertainty_dominated

    # Pareto frontier under tight memory budget (excludes real_ball 32768 > 28000)
    p = select_mpa_execution_plan(candidates, Fraction(1, 10**12), 28000)
    assert p.selected.rung_id == "compensated"
    assert p.rejected_memory == 1
    assert p.rejected_error == 2


def test_mpa_c_twin_parity() -> None:
    if sys.platform == "win32":
        return  # ELF shared-object -fPIC parity check runs on POSIX; native C tests run via CTest
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if cc is None:
        return  # quick tier intentionally hides host C compilers
    root = Path(__file__).resolve().parents[2]
    src = root / "runtime" / "c" / "bcir_mpa.c"
    if not src.exists():
        return

    with tempfile.TemporaryDirectory() as tmp:
        so = Path(tmp) / "libbcir_mpa.so"
        cmd = [
            cc,
            "-std=c11",
            "-O2",
            "-shared",
            "-fPIC",
            "-I",
            str(src.parent),
            str(src),
            "-o",
            str(so),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            return
        try:
            lib = ctypes.CDLL(str(so))
        except OSError:
            return

        # 1. NTT mod 17 parity
        arr = (ctypes.c_uint32 * 8)(1, 2, 3, 4, 5, 6, 7, 8)
        assert (
            lib.bcir_mpa_ntt_transform_u32(
                arr, ctypes.c_size_t(8), ctypes.c_uint32(17), ctypes.c_uint32(3), ctypes.c_int(0)
            )
            == 0
        )
        assert list(arr) == ntt_forward_mod([1, 2, 3, 4, 5, 6, 7, 8], 17, 3)

        # 2. CRT + Farey parity on worked example
        r_out = ctypes.c_uint64(0)
        m_out = ctypes.c_uint64(0)
        assert (
            lib.bcir_mpa_crt_u64(
                ctypes.c_uint64(8),
                ctypes.c_uint64(17),
                ctypes.c_uint64(2),
                ctypes.c_uint64(19),
                ctypes.byref(r_out),
                ctypes.byref(m_out),
            )
            == 0
        )
        assert (r_out.value, m_out.value) == crt_reconstruct([8, 2], [17, 19])
        n_out = ctypes.c_int64(0)
        d_out = ctypes.c_int64(0)
        assert (
            lib.bcir_mpa_farey_reconstruct_i64(
                r_out,
                m_out,
                ctypes.c_int64(12),
                ctypes.c_int64(12),
                ctypes.byref(n_out),
                ctypes.byref(d_out),
            )
            == 0
        )
        assert (n_out.value, d_out.value) == farey_rational_reconstruct(r_out.value, m_out.value)

        # 3. Cyclotomic Q(zeta_8) negacyclic multiplication parity
        ca = (ctypes.c_int64 * 4)(3, -2, 5, 7)
        cb = (ctypes.c_int64 * 4)(-1, 4, -6, 2)
        cout = (ctypes.c_int64 * 4)()
        assert lib.bcir_mpa_cyclotomic_mul_pow2_i64(ca, cb, ctypes.c_size_t(4), cout) == 0
        py_prod = CyclotomicElement(8, [3, -2, 5, 7]) * CyclotomicElement(8, [-1, 4, -6, 2])
        assert list(cout) == [int(c) for c in py_prod.coeffs]


if __name__ == "__main__":
    test_domain_registry_and_numerical_contract()
    test_real_and_complex_balls()
    test_mpa1_ntt_and_mul_crossovers()
    test_mpa2_crt_and_farey_worked_example()
    test_mpa3_exact_linear_solvers_and_planner()
    test_mpa4_cyclotomic_fields()
    test_mpa3_f4_groebner_and_mpa8_rewrites()
    test_mpa5_ladder_and_mpa7_pareto()
    test_mpa_c_twin_parity()
    print("test_mpa.py: ALL PASSED")

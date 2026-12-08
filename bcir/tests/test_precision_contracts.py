"""Precision-contract reference planner: exact bounds, refusals, NC-2/NC-3/NC-4 contracts & Pareto DAG.

Pure Python stdlib (no pytest dependency) using exact Fractions rather than float approximations.
Does NOT claim to benchmark BF16/FP8/MXFP4 hardware or validate model perplexity.
"""

from contextlib import contextmanager
from fractions import Fraction
import re

from bcir.kbcir.precision_contracts import (
    FLOAT_FORMATS,
    ErrorBound,
    ErrorFeedbackContract,
    ErrorLedger,
    FallbackGuardContract,
    FixedWidthInterval,
    FloatFormat,
    MidRadBall,
    NumericalRepresentation,
    PrecisionContractError,
    PrecisionNode,
    PrecisionOption,
    RationalInterval,
    ball_add,
    ball_dot,
    ball_mul,
    ball_sub,
    compensated_sum_bound,
    detect_interval_cancellation,
    farey_separation,
    fixed_width_dot_overflow_check,
    higham_dot_gamma,
    ieee_ulp_spacing,
    modular_discriminant_cancellation_rewrite,
    multiply_error_bound,
    optimize_precision_pareto,
    propagate_precision,
    quantization_error_bound_real,
    quantization_error_in_q8_ticks,
    required_decimal_digits,
    signed_dot_accumulator_bits,
    timestamp_resolution_contract,
    uncertainty_dominated_cutoff,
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


def rep(storage="Q8", **kwargs):
    return NumericalRepresentation(storage=storage, compute="FP32", accumulator="FP32", **kwargs)


def option(name, error, cost, assurance="bounded", evidence_id="test:local-proof"):
    return PrecisionOption(
        name=name,
        representation=rep(),
        local_error=None if error is None else ErrorBound(error),
        cost=cost,
        assurance=assurance,
        evidence_id=evidence_id,
    )


def node(name, inputs=(), gains=(), options=None):
    return PrecisionNode(
        name,
        tuple(inputs),
        tuple(gains),
        tuple(options) if options is not None else (option("exact", 0, 2, "exact"),),
    )


def test_explicit_error_units_and_no_float_budget_rounding():
    assert ErrorBound(Fraction(1, 3), "q8_tick").amount == Fraction(1, 3)
    with _raises(PrecisionContractError):
        ErrorBound(0.1)
    with _raises(PrecisionContractError):
        ErrorBound(-1)
    with _raises(PrecisionContractError):
        ErrorBound(1, "")


def test_quantization_grid_is_not_q8_grid():
    bound = quantization_error_bound_real(-4, range_proved=True)
    assert bound.amount == Fraction(1, 32)
    assert quantization_error_in_q8_ticks(-4, range_proved=True) == 8
    assert quantization_error_in_q8_ticks(-4, rounding="truncate", range_proved=True) == 16
    assert quantization_error_in_q8_ticks(-10, range_proved=True) == 1
    assert quantization_error_in_q8_ticks(2, range_proved=True) == 512


def test_quantizer_refuses_unproven_range_or_unsupported_rounding():
    with _raises(PrecisionContractError, match="no-clipping"):
        quantization_error_bound_real(-4)
    with _raises(PrecisionContractError):
        quantization_error_bound_real(-4, rounding="stochastic", range_proved=True)
    with _raises(PrecisionContractError):
        quantization_error_bound_real(400, range_proved=True)
    with _raises(PrecisionContractError):
        quantization_error_bound_real(True, range_proved=True)


def test_symmetric_code_dot_uses_sufficient_signed_accumulator():
    for bits_a, bits_b, count in [(2, 2, 1), (4, 8, 37), (8, 8, 1024)]:
        width = signed_dot_accumulator_bits(bits_a, bits_b, count)
        biggest = count * ((1 << (bits_a - 1)) - 1) * ((1 << (bits_b - 1)) - 1)
        assert biggest <= (1 << (width - 1)) - 1
        assert -biggest >= -(1 << (width - 1))
    with _raises(PrecisionContractError):
        signed_dot_accumulator_bits(8, 8, 0)


def test_mx_storage_requires_exact_ocp_v1_metadata():
    valid = NumericalRepresentation(
        storage="MXFP4", compute="FP32", accumulator="FP32", block_size=32, scale_format="E8M0"
    )
    assert valid.block_size == 32
    with _raises(PrecisionContractError):
        NumericalRepresentation(storage="MXFP4", compute="FP32", accumulator="FP32")
    with _raises(PrecisionContractError):
        NumericalRepresentation(
            storage="MXFP8", compute="FP32", accumulator="FP32", block_size=16, scale_format="E8M0"
        )


def test_stochastic_rounding_must_be_counter_addressed():
    with _raises(PrecisionContractError, match="seed"):
        rep(rounding="stochastic")
    r = rep(rounding="stochastic", stochastic_seed=123, stochastic_counter="op42/step")
    assert r.stochastic_counter == "op42/step"
    with _raises(PrecisionContractError):
        rep(stochastic_seed=123, stochastic_counter="op42")


def test_empirical_results_cannot_masquerade_as_proof():
    x = node("x", options=[option("FP32", 0, 5, "exact")])
    y = node(
        "y",
        inputs=["x"],
        gains=[1],
        options=[
            option("fast-empirical", Fraction(1, 100), 1, "empirical", "ppl:pass"),
            option("safe", Fraction(1, 100), 4),
        ],
    )
    p = propagate_precision([x, y], {"y": ErrorBound(1)})
    assert p.selected["y"].name == "safe"
    with _raises(PrecisionContractError):
        propagate_precision(
            [x, node("y", ["x"], [1], [option("only-predicted", 0, 1, "predicted")])],
            {"y": ErrorBound(1)},
        )


def test_backward_budget_selects_cheapest_proven_implementation():
    x = node("x")
    y = node(
        "y",
        ["x"],
        [1],
        [
            option("FP64", 0, 20, "exact"),
            option("FP32", Fraction(1, 8), 3),
            option("FP8", Fraction(3, 4), 1),
        ],
    )
    p = propagate_precision([x, y], {"y": ErrorBound(1)})
    assert p.selected["y"].name == "FP32"
    assert p.output_bounds["y"].amount == Fraction(1, 8)
    assert p.local_budgets["y"].amount == Fraction(1, 2)
    assert p.total_cost == 5


def test_shared_dag_fanout_sums_sensitivities_not_min_of_paths():
    x = node(
        "x",
        options=[
            option("cheap", Fraction(1, 8), 1),
            option("wide", 0, 9, "exact"),
        ],
    )
    a = node("a", ["x"], [2])
    b = node("b", ["x"], [3])
    y = node("y", ["a", "b"], [1, 1])
    p = propagate_precision([x, a, b, y], {"y": ErrorBound(Fraction(1, 2))})
    assert p.selected["x"].name == "wide"
    assert p.local_budgets["x"].amount == Fraction(1, 40)
    assert p.output_bounds["y"].amount == 0


def test_multiple_outputs_keep_tighter_requirement():
    x = node(
        "x",
        options=[
            option("fast", Fraction(1, 16), 1),
            option("exact", 0, 9, "exact"),
        ],
    )
    a = node("a", ["x"], [1])
    b = node("b", ["x"], [4])
    p = propagate_precision([x, a, b], {"a": ErrorBound(1), "b": ErrorBound(Fraction(1, 8))})
    assert p.selected["x"].name == "exact"
    assert p.local_budgets["x"].amount == Fraction(1, 64)


def test_rejects_unordered_cycles_or_missing_dependencies():
    a = node("a", ["b"], [1])
    b = node("b")
    with _raises(PrecisionContractError, match="topological"):
        propagate_precision([a, b], {"a": ErrorBound(1)})


def test_rejects_units_not_proven_commensurate():
    x = node("x")
    y = node("y", ["x"], [1])
    with _raises(PrecisionContractError, match="common"):
        propagate_precision([x, y], {"x": ErrorBound(1, "meters"), "y": ErrorBound(1, "seconds")})
    with _raises(PrecisionContractError):
        propagate_precision([x], {"missing": ErrorBound(1)})


def test_negative_gains_rejected_and_no_qualified_implementation_refused():
    with _raises(PrecisionContractError):
        node("x", ["z"], [-1])
    with _raises(PrecisionContractError):
        option("exact-with-error", 1, 5, "exact")
    with _raises(PrecisionContractError):
        option("unproven", 0, 5, "bounded", evidence_id="")
    with _raises(PrecisionContractError, match="no qualified"):
        propagate_precision(
            [node("x", options=[option("too-inaccurate", 2, 1)])], {"x": ErrorBound(1)}
        )


def test_error_ledger_keeps_incommensurate_units_separate():
    ledger = ErrorLedger(
        representation=ErrorBound(Fraction(1, 32), "real"),
        roundoff=ErrorBound(Fraction(1, 64), "real"),
        model=ErrorBound(Fraction(3, 100), "nats"),
        transport=ErrorBound(Fraction(0), "bit_errors"),
    )
    assert ledger.total_in_unit("real").amount == Fraction(3, 64)
    assert ledger.total_in_unit("nats").amount == Fraction(3, 100)
    assert ledger.total_in_unit("q8_tick").amount == 0
    with _raises(PrecisionContractError):
        ErrorLedger(roundoff=0.01)


def test_float_formats_registry_and_exact_rational_bounds():
    assert FLOAT_FORMATS["FP32"].unit_roundoff == Fraction(1, 1 << 24)
    assert FLOAT_FORMATS["BF16"].unit_roundoff == Fraction(1, 1 << 8)
    assert FLOAT_FORMATS["MXFP4_E2M1"].block_size == 32
    assert FLOAT_FORMATS["MXFP4_E2M1"].scale_format == "E8M0"
    assert FLOAT_FORMATS["MXFP4_E2M1"].bits_per_element == Fraction(17, 4)
    with _raises(PrecisionContractError):
        FloatFormat("", 8, 24, Fraction(1), Fraction(32))

    # BCIR-FP §2B multiply sensitivity: |b||da| + |a||db| + |da||db| + e_round
    prod = multiply_error_bound(
        Fraction(3),
        Fraction(5),
        ErrorBound(Fraction(1, 10)),
        ErrorBound(Fraction(1, 5)),
        ErrorBound(Fraction(1, 100)),
    )
    assert prod.amount == Fraction(5, 10) + Fraction(3, 5) + Fraction(1, 50) + Fraction(1, 100)

    # Higham gamma_n vs Kahan compensated summation bound
    u_f32 = FLOAT_FORMATS["FP32"].unit_roundoff
    g4096 = higham_dot_gamma(4096, u_f32)
    k4096 = compensated_sum_bound(4096, u_f32, Fraction(1))
    assert k4096.amount < g4096
    with _raises(PrecisionContractError, match="vacuous"):
        higham_dot_gamma(1 << 24, u_f32)

    # BCIR-FP §4 worked example: tau=1e-6, kappa=1e5, C_N=1, guard=2 => p_min = 13
    assert required_decimal_digits(10**5, 1, Fraction(1, 10**6), guard_digits=2) == 13


def test_mpat_rational_interval_cancellation_diagnostic():
    d_ov = detect_interval_cancellation(
        RationalInterval(Fraction(99, 100), Fraction(101, 100)),
        RationalInterval(Fraction(98, 100), Fraction(100, 100)),
    )
    assert d_ov.overlaps is True
    assert d_ov.zero_in_diff is True
    assert d_ov.overlap_ratio == Fraction(1, 3)

    d_sep = detect_interval_cancellation(
        RationalInterval(Fraction(10), Fraction(12)),
        RationalInterval(Fraction(1), Fraction(2)),
    )
    assert d_sep.overlaps is False
    assert d_sep.zero_in_diff is False
    assert d_sep.overlap_ratio == 0


def test_aedaci_fallback_guard_contract_enforces_synchronous_certified_fallback():
    fast = option("FP32", Fraction(1, 1000), 2)
    safe = option("FP64", 0, 12, "exact")
    guard = FallbackGuardContract(
        name="gram_det_guard",
        primary=fast,
        fallback=safe,
        condition_threshold=Fraction(1000),
        boundary="kernel_entry",
    )
    assert guard.effective_bound().amount == Fraction(1, 1000)

    with _raises(PrecisionContractError, match="forbidden"):
        FallbackGuardContract("bad", fast, safe, Fraction(10), "hot_patch")
    with _raises(PrecisionContractError, match="certifiable"):
        FallbackGuardContract(
            "bad2", fast, option("emp", 0, 5, "empirical", "ppl"), Fraction(10), "kernel_entry"
        )
    with _raises(PrecisionContractError, match="worse"):
        FallbackGuardContract("bad3", safe, fast, Fraction(10), "kernel_entry")


def test_exact_pareto_solver_dominates_conservative_equal_share():
    # A 3-node chain where equal-share rejects the cheap option on node 2 even though
    # exact nodes 0 and 1 leave the full budget available for node 2!
    n0 = node("n0", options=[option("exact0", 0, 1, "exact")])
    n1 = node("n1", ["n0"], [1], options=[option("exact1", 0, 1, "exact")])
    n2 = node(
        "n2",
        ["n1"],
        [1],
        options=[
            option("cheap_mxfp4", Fraction(9, 10), 1),
            option("mid_bf16", Fraction(1, 4), 10),
            option("exact2", 0, 50, "exact"),
        ],
    )
    tol = {"n2": ErrorBound(Fraction(1))}
    cons = propagate_precision([n0, n1, n2], tol)
    opt = optimize_precision_pareto([n0, n1, n2], tol)
    # Conservative equal-share gives n2 only 1/3 budget -> forced to mid_bf16 (cost 12)
    assert cons.selected["n2"].name == "mid_bf16"
    assert cons.total_cost == 12
    # Exact Pareto solver assigns cheap_mxfp4 (cost 3) and proves exact forward bound 9/10 <= 1!
    assert opt.selected["n2"].name == "cheap_mxfp4"
    assert opt.total_cost == 3
    assert opt.output_bounds["n2"].amount == Fraction(9, 10)
    assert opt.total_cost < cons.total_cost


def test_exact_pareto_solver_rejects_stochastic_and_infeasible_dags():
    sr_opt = PrecisionOption(
        name="bf16_sr",
        representation=rep(rounding="stochastic", stochastic_seed=1, stochastic_counter="op0"),
        local_error=ErrorBound(Fraction(1, 100)),
        cost=1,
        assurance="bounded",
        evidence_id="sr:claim",
    )
    n0 = node("n0", options=[sr_opt, option("fp32", Fraction(1, 10), 5)])
    plan = optimize_precision_pareto([n0], {"n0": ErrorBound(Fraction(1))})
    assert plan.selected["n0"].name == "fp32"
    with _raises(PrecisionContractError, match="no feasible"):
        optimize_precision_pareto([n0], {"n0": ErrorBound(Fraction(1, 100))})


def test_reformulate_before_widening_large_coordinates_vs_local_origin():
    # BCIR-FP Exp C: at 6,400,000 m, FP32 ULP is 0.5 m -> a 1 cm displacement vanishes!
    ulp_global = ieee_ulp_spacing(6_400_000, "FP32")
    assert ulp_global == Fraction(1, 2)
    displacement_1cm = Fraction(1, 100)
    assert ulp_global > displacement_1cm  # 1 cm cannot be resolved at global origin in FP32

    # Reformulating to a local coordinate origin near 100 m drops FP32 spacing to 2^-17 (~7.63 um)
    ulp_local = ieee_ulp_spacing(100, "FP32")
    assert ulp_local == Fraction(1, 1 << 17)
    assert ulp_local * 1000 < displacement_1cm  # >1,300x finer than 1 cm without widening to FP64!


def test_reformulate_before_widening_timestamps_vs_integer_epoch():
    # BCIR-FP Exp D: at 1.8e9 s after Unix epoch, FP32 spacing is 128 s and FP64 is ~238.4 ns.
    dec = timestamp_resolution_contract(1_800_000_000, Fraction(1, 10**9))
    assert dec.fp32_spacing == Fraction(128)
    assert dec.fp64_spacing == Fraction(1, 1 << 22)
    assert dec.fp32_sufficient is False
    assert dec.fp64_sufficient is False
    assert dec.recommended_representation == "int64_epoch_plus_relative_offset"

    # Coarser 1 ms step is resolved by FP64 directly
    dec_ms = timestamp_resolution_contract(1_800_000_000, Fraction(1, 1000))
    assert dec_ms.fp32_sufficient is False
    assert dec_ms.fp64_sufficient is True
    assert dec_ms.recommended_representation == "FP64"

    # Subnormal floor: FP32 smallest positive spacing is 2^-149, so 2^-160 step at 2^-150 fails FP32
    assert ieee_ulp_spacing(Fraction(2) ** -150, "FP32") == Fraction(2) ** -149
    assert ieee_ulp_spacing(Fraction(2) ** -126, "FP32") == Fraction(2) ** -149
    assert ieee_ulp_spacing(Fraction(2) ** -1080, "FP64") == Fraction(2) ** -1074
    dec_sub = timestamp_resolution_contract(Fraction(2) ** -150, Fraction(2) ** -160)
    assert dec_sub.fp32_spacing == Fraction(2) ** -149
    assert dec_sub.fp32_sufficient is False
    assert dec_sub.fp64_sufficient is True
    assert dec_sub.recommended_representation == "FP64"

    # Overflow above max_finite: 2^200 overflows FP32 and must not certify FP32
    with _raises(PrecisionContractError, match="overflows FP32"):
        ieee_ulp_spacing(1 << 200, "FP32")
    with _raises(PrecisionContractError, match="block-scaled"):
        ieee_ulp_spacing(1, "MXFP4_E2M1")
    dec_ovf = timestamp_resolution_contract(1 << 200, 1 << 180)
    assert dec_ovf.fp32_spacing is None
    assert dec_ovf.fp32_sufficient is False
    assert dec_ovf.fp64_sufficient is True
    assert dec_ovf.recommended_representation == "FP64"

    dec_huge = timestamp_resolution_contract(1 << 2000, 1 << 1900)
    assert dec_huge.fp32_spacing is None and dec_huge.fp64_spacing is None
    assert dec_huge.fp32_sufficient is False and dec_huge.fp64_sufficient is False
    assert dec_huge.recommended_representation == "bigint_epoch_plus_relative_offset"


def test_uncertainty_dominated_cutoff_gps_and_pi_digits():
    # BCIR-FP Exp A: 1.0 m GPS receiver uncertainty vs 1.1 mm (8 decimal places) grid error
    gps_8dec = uncertainty_dominated_cutoff(
        ErrorBound(Fraction(1), "meters"),
        ErrorBound(Fraction(11, 10_000), "meters"),
        dominance_ratio=10,
    )
    assert gps_8dec.stop_widening is True

    # BCIR-FP Exp B: Earth circumference R=6.371e6 m with 10 m geoid/model uncertainty:
    # pi to 6 decimal places gives ~6.37 m (not yet dominated), 9 decimal places gives 6.37 mm (stop!)
    pi_6 = uncertainty_dominated_cutoff(
        ErrorBound(Fraction(10), "meters"),
        ErrorBound(Fraction(6371, 1000), "meters"),
        dominance_ratio=10,
    )
    pi_9 = uncertainty_dominated_cutoff(
        ErrorBound(Fraction(10), "meters"),
        ErrorBound(Fraction(6371, 1_000_000), "meters"),
        dominance_ratio=10,
    )
    assert pi_6.stop_widening is False
    assert pi_9.stop_widening is True


def test_modular_discriminant_cancellation_rewrite_fixture():
    # Exact algebraic equivalence at moderate q=1/100 (up to O(q^(terms+1)))
    rw_mod = modular_discriminant_cancellation_rewrite(Fraction(1, 100), terms=8)
    assert rw_mod.truncation_gap_rel < Fraction(1, 10**10)
    assert rw_mod.dedekind_tail_rel_bound < Fraction(1, 10**15)
    assert rw_mod.truncation_certified is True

    # Low-order truncation (q=1/100, terms=2): the 8.94% gap between finite truncations is
    # truncation error, NOT FP32 cancellation! FP32 evaluates the naive expression accurately.
    rw_trunc = modular_discriminant_cancellation_rewrite(Fraction(1, 100), terms=2)
    assert rw_trunc.truncation_gap_rel > Fraction(8, 100)
    assert rw_trunc.truncation_certified is False
    assert rw_trunc.naive_fp32_rel_err < 1e-5
    assert rw_trunc.rewrite_recommended is False

    # At small q=10^-9, Eisenstein E4^3 - E6^2 loses >3.4% in FP32 while the
    # Dedekind product q * prod(1 - q^n)^24 stays < 1e-7 without widening!
    rw_small = modular_discriminant_cancellation_rewrite(Fraction(1, 10**9), terms=4)
    assert rw_small.truncation_certified is True
    assert rw_small.rewrite_recommended is True
    assert rw_small.naive_fp32_rel_err > 1e-2
    assert rw_small.dedekind_fp32_rel_err < 1e-6

    # At q=10^-11, interval overlap flags total cancellation and naive FP32 collapses to 0
    # (100% error), while Dedekind stays < 1e-6 in plain FP32!
    rw_tiny = modular_discriminant_cancellation_rewrite(Fraction(1, 10**11), terms=4)
    assert rw_tiny.truncation_certified is True
    assert rw_tiny.fp32_cancellation.overlaps is True
    assert rw_tiny.fp32_cancellation.zero_in_diff is True
    assert rw_tiny.naive_fp32_rel_err > 0.99
    assert rw_tiny.dedekind_fp32_rel_err < 1e-6


def test_ford_farey_separation_drives_adversarial_precision_planner():
    # Neighbors 1/3 and 1/2 -> det=1, mediant=2/5, sep=1/6, strict ordering cap=1/12
    fs = farey_separation(1, 3, 1, 2)
    assert fs.determinant == 1
    assert fs.mediant == Fraction(2, 5)
    assert fs.separation == Fraction(1, 6)
    assert fs.ordering_error_cap.amount == Fraction(1, 12)

    # High-denominator neighbors 100/101 and 101/102 -> sep = 1/10302, cap = 1/20604
    fs_hi = farey_separation(100, 101, 101, 102)
    assert fs_hi.separation == Fraction(1, 10302)
    # Planner must reject coarse BF16 (u=1/256 > 1/20604) and select FP32 (u=1/2^24 < 1/20604)!
    strict_tol = ErrorBound(fs_hi.ordering_error_cap.amount - Fraction(1, 10**9))
    n_diff = node(
        "farey_cmp",
        options=[
            option("bf16", FLOAT_FORMATS["BF16"].unit_roundoff, 1),
            option("fp32", FLOAT_FORMATS["FP32"].unit_roundoff, 4),
        ],
    )
    plan = optimize_precision_pareto([n_diff], {"farey_cmp": strict_tol})
    assert plan.selected["farey_cmp"].name == "fp32"

    # Non-adjacent or unreduced fractions are refused
    with _raises(PrecisionContractError, match="reduced"):
        farey_separation(2, 4, 1, 2)
    with _raises(PrecisionContractError, match="not Farey"):
        farey_separation(1, 4, 1, 2)


def test_mid_rad_ball_arithmetic_certifies_rump_polynomial_sign():
    # Rump's classic 1988 polynomial at x=77617, y=33096:
    # f(x,y) = 333.75*y^6 + x^2*(11*x^2*y^2 - y^6 - 121*y^4 - 2) + 5.5*y^8 + x/(2*y)
    # Both IEEE FP32 and IEEE FP64 compute the WRONG (positive) sign ~+1.17e21!
    # True exact value is -54767 / 66192 ≈ -0.8273960599468214 (NEGATIVE).
    x_f, y_f = Fraction(77617), Fraction(33096)
    exact = (
        Fraction(1335, 4) * y_f**6
        + x_f**2 * (11 * x_f**2 * y_f**2 - y_f**6 - 121 * y_f**4 - 2)
        + Fraction(11, 2) * y_f**8
        + x_f / (2 * y_f)
    )
    assert exact == Fraction(-54767, 66192)

    def eval_rump_ball(prec_bits: int) -> MidRadBall:
        xb = MidRadBall.from_int(77617, prec_bits=prec_bits)
        yb = MidRadBall.from_int(33096, prec_bits=prec_bits)
        y2 = ball_mul(yb, yb)
        y4 = ball_mul(y2, y2)
        y6 = ball_mul(y4, y2)
        y8 = ball_mul(y4, y4)
        x2 = ball_mul(xb, xb)
        t1 = ball_mul(MidRadBall.from_fraction(Fraction(1335, 4), prec_bits=prec_bits), y6)
        inner = ball_sub(
            ball_sub(
                ball_sub(
                    ball_mul(ball_mul(MidRadBall.from_int(11, prec_bits=prec_bits), x2), y2),
                    y6,
                ),
                ball_mul(MidRadBall.from_int(121, prec_bits=prec_bits), y4),
            ),
            MidRadBall.from_int(2, prec_bits=prec_bits),
        )
        t2 = ball_mul(x2, inner)
        t3 = ball_mul(MidRadBall.from_fraction(Fraction(11, 2), prec_bits=prec_bits), y8)
        t4 = MidRadBall.from_fraction(x_f / (2 * y_f), prec_bits=prec_bits)
        return ball_add(ball_add(ball_add(t1, t2), t3), t4)

    # At 53-bit (FP64-width) ball precision, radius explodes past 0 -> sign is honestly UNCERTIFIED!
    b53 = eval_rump_ball(53)
    assert b53.contains_fraction(exact)
    assert b53.sign_certified() is None

    # At 160-bit ball precision, enclosure provably certifies exact value AND negative sign!
    b160 = eval_rump_ball(160)
    assert b160.contains_fraction(exact)
    assert b160.sign_certified() == -1

    # Ball dot product encloses exact rational dot
    bv = [
        MidRadBall.from_fraction(Fraction(1, 3), prec_bits=96),
        MidRadBall.from_int(7, prec_bits=96),
    ]
    bw = [
        MidRadBall.from_int(6, prec_bits=96),
        MidRadBall.from_fraction(Fraction(-2, 7), prec_bits=96),
    ]
    bd = ball_dot(bv, bw)
    assert bd.contains_fraction(Fraction(0))


def test_fixed_width_interval_fault_injection_and_error_feedback_contract():
    # int8 symmetric inputs [-127, 127], length 1024 dot needs signed 25-bit accumulator
    a8 = FixedWidthInterval(-127, 127, bits=8)
    b8 = FixedWidthInterval(-127, 127, bits=8)
    min_bits = signed_dot_accumulator_bits(8, 8, 1024)
    assert min_bits == 25
    # Fault injection: 16-bit and 24-bit accumulators MUST be refused for overflow!
    with _raises(PrecisionContractError, match="overflows signed 16-bit"):
        fixed_width_dot_overflow_check(a8, b8, 1024, accumulator_bits=16)
    with _raises(PrecisionContractError, match="overflows signed 24-bit"):
        fixed_width_dot_overflow_check(a8, b8, 1024, accumulator_bits=24)
    # 25-bit and 32-bit accumulators pass cleanly
    res = fixed_width_dot_overflow_check(a8, b8, 1024, accumulator_bits=32)
    assert res.lo == -1024 * 127 * 127 and res.hi == 1024 * 127 * 127

    # ErrorFeedbackContract enforces anti-windup bounds and refuses claiming clipping recovery
    ef = ErrorFeedbackContract(
        name="telemetry_q8_ef",
        quantizer_step=Fraction(1, 256),
        residual_bits=16,
        max_residual=Fraction(1, 128),
        state_version=1,
    )
    assert ef.clipping_loss_recoverable is False
    with _raises(PrecisionContractError, match="saturation clipping"):
        ErrorFeedbackContract(
            name="bad_ef",
            quantizer_step=Fraction(1, 256),
            residual_bits=16,
            max_residual=Fraction(1, 128),
            state_version=1,
            clipping_loss_recoverable=True,
        )

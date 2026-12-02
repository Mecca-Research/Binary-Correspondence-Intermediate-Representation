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
    ErrorLedger,
    FallbackGuardContract,
    FloatFormat,
    NumericalRepresentation,
    PrecisionContractError,
    PrecisionNode,
    PrecisionOption,
    RationalInterval,
    compensated_sum_bound,
    detect_interval_cancellation,
    higham_dot_gamma,
    multiply_error_bound,
    optimize_precision_pareto,
    propagate_precision,
    quantization_error_bound_real,
    quantization_error_in_q8_ticks,
    required_decimal_digits,
    signed_dot_accumulator_bits,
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

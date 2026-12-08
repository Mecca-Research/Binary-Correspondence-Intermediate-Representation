"""Opt-in numerical contracts and conservative graph-precision propagation.

MPAT supplies backward requirements; AEDACI supplies *qualified* fallback candidates.
Smart Numbers' learned proposals remain outside the numerical proof boundary.

This is a pure Python reference planner, not a new runtime number type or a
hardware lowering pass. Inputs are exact integers/Fractions; floats are rejected
at the contract boundary to avoid silently rounding the *error budget*.

Proof scope: a finite DAG with declared, globally valid nonnegative absolute
input-error gains (Lipschitz bounds), absolute local-error bounds in ONE common
unit, and trusted evidence for each option. The planner never interprets
measured cross-entropy, ULPs at different grids, or probabilistic SR statements
as deterministic absolute-error proofs.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Mapping, Sequence


class PrecisionContractError(ValueError):
    """A precision claim cannot be validated in this planner's proof domain."""


def _rational(value: int | Fraction, label: str) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (int, Fraction)):
        raise PrecisionContractError(f"{label} must be an exact int or Fraction")
    return Fraction(value)


@dataclass(frozen=True)
class ErrorBound:
    """Absolute bound in an explicitly named unit; never an implicit format ULP."""

    amount: Fraction
    unit: str = "real"

    def __post_init__(self) -> None:
        value = _rational(self.amount, "error amount")
        if value < 0 or not isinstance(self.unit, str) or not self.unit.strip():
            raise PrecisionContractError("error bound must be nonnegative with a named unit")
        object.__setattr__(self, "amount", value)


def quantization_error_bound_real(
    scale_exponent: int, *, rounding: str = "nearest", range_proved: bool = False
) -> ErrorBound:
    """No-clipping absolute bound for q*2**e with nearest or toward-zero rounding.

    'nearest' covers both common nearest tie rules; its bound is half a step.
    This is NOT an error bound if a code saturates, if inputs are nonfinite, or
    if conversion/scale arithmetic introduces extra unmodeled rounding.
    An explicit external range proof is required before constructing it.
    """
    if type(scale_exponent) is not int or not -300 <= scale_exponent <= 300:
        raise PrecisionContractError("scale exponent must be an integer in [-300, 300]")
    if rounding not in ("nearest", "truncate"):
        raise PrecisionContractError("unsupported deterministic quantizer rounding")
    if range_proved is not True:
        raise PrecisionContractError("quantization bound requires a no-clipping range proof")
    step = Fraction(2) ** scale_exponent
    return ErrorBound(step / 2 if rounding == "nearest" else step)


def quantization_error_in_q8_ticks(
    scale_exponent: int, *, rounding: str = "nearest", range_proved: bool = False
) -> int:
    """Conservative integer Q8-tick ceiling; never confuse grid ULP with Q8 ULP."""
    bound = quantization_error_bound_real(
        scale_exponent, rounding=rounding, range_proved=range_proved
    )
    ticks = bound.amount * 256
    return -(-ticks.numerator // ticks.denominator)


def signed_dot_accumulator_bits(bits_a: int, bits_b: int, count: int) -> int:
    """Sufficient signed width for a dot of symmetric signed quantizer codes.

    Codes are restricted to +/- (2**(bits-1)-1); products and their sum must
    be carried without overflow. This does not bound errors in the operands.
    """
    if any(type(x) is not int for x in (bits_a, bits_b, count)):
        raise PrecisionContractError("lane widths and count must be integers")
    if not (2 <= bits_a <= 4096 and 2 <= bits_b <= 4096 and count >= 1):
        raise PrecisionContractError("invalid signed code width or accumulation count")
    maximum = count * ((1 << (bits_a - 1)) - 1) * ((1 << (bits_b - 1)) - 1)
    return maximum.bit_length() + 1


_MX_FORMATS = {"MXFP8", "MXFP6", "MXFP4", "MXINT8"}


@dataclass(frozen=True)
class NumericalRepresentation:
    """Storage, compute, accumulator and rounding are separate P1/P2 contracts."""

    storage: str
    compute: str
    accumulator: str
    rounding: str = "nearest"
    overflow: str = "reject"
    block_size: int | None = None
    scale_format: str | None = None
    stochastic_seed: int | None = None
    stochastic_counter: str | None = None

    def __post_init__(self) -> None:
        if any(
            not isinstance(x, str) or not x for x in (self.storage, self.compute, self.accumulator)
        ):
            raise PrecisionContractError("numerical formats must be named")
        if self.rounding not in ("nearest", "truncate", "stochastic"):
            raise PrecisionContractError("unsupported rounding mode")
        if self.overflow not in ("reject", "saturate", "wrap", "ieee"):
            raise PrecisionContractError("unsupported overflow policy")
        if self.storage in _MX_FORMATS or self.compute in _MX_FORMATS:
            if self.block_size != 32 or self.scale_format != "E8M0":
                raise PrecisionContractError(
                    "OCP MX v1 concrete formats require 32-element blocks and E8M0 scale"
                )
        if self.rounding == "stochastic":
            if (
                type(self.stochastic_seed) is not int
                or not isinstance(self.stochastic_counter, str)
                or not self.stochastic_counter.strip()
            ):
                raise PrecisionContractError(
                    "stochastic rounding requires seed and stable operation counter identity"
                )
        elif self.stochastic_seed is not None or self.stochastic_counter is not None:
            raise PrecisionContractError("PRNG identity only applies to stochastic rounding")


@dataclass(frozen=True)
class PrecisionOption:
    """Candidate implementation with evidence, local error and estimated cost.

    'exact'/'bounded' candidates require explicit verifier evidence and a
    deterministic local error bound. 'empirical' and 'predicted' are recorded
    but never promoted to a mathematical proof by the planner.
    """

    name: str
    representation: NumericalRepresentation
    local_error: ErrorBound | None
    cost: int
    assurance: str = "predicted"
    evidence_id: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise PrecisionContractError("option requires a name")
        if type(self.cost) is not int or self.cost < 0:
            raise PrecisionContractError("cost must be a nonnegative integer")
        if not isinstance(self.representation, NumericalRepresentation):
            raise PrecisionContractError("option needs an explicit numerical representation")
        if self.local_error is not None and not isinstance(self.local_error, ErrorBound):
            raise PrecisionContractError("local error needs an ErrorBound")
        if not isinstance(self.evidence_id, str):
            raise PrecisionContractError("evidence ID must be a string")
        if self.assurance not in ("exact", "bounded", "empirical", "predicted"):
            raise PrecisionContractError("invalid assurance classification")
        if self.assurance in ("exact", "bounded"):
            if self.local_error is None or not self.evidence_id.strip():
                raise PrecisionContractError("certified options need a bound and evidence ID")
            if self.assurance == "exact" and self.local_error.amount != 0:
                raise PrecisionContractError("exact option cannot declare a nonzero local error")

    @property
    def certifiable(self) -> bool:
        return (
            self.assurance in ("exact", "bounded")
            and self.local_error is not None
            and self.representation.rounding != "stochastic"
        )


@dataclass(frozen=True)
class PrecisionNode:
    """Topologically ordered DAG node with conservative absolute-error gains."""

    name: str
    inputs: tuple[str, ...]
    gains: tuple[Fraction, ...]
    options: tuple[PrecisionOption, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise PrecisionContractError("node name is required")
        if len(self.inputs) != len(self.gains) or not self.options:
            raise PrecisionContractError("node needs aligned inputs/gains and options")
        if len(set(opt.name for opt in self.options)) != len(self.options):
            raise PrecisionContractError("option names must be unique per node")
        gains = tuple(_rational(v, "gain") for v in self.gains)
        if any(x < 0 for x in gains):
            raise PrecisionContractError("error gains cannot be negative")
        object.__setattr__(self, "gains", gains)


@dataclass(frozen=True)
class PrecisionPlan:
    """Conservative, feasible (not necessarily globally minimum-cost) selection."""

    selected: dict[str, PrecisionOption]
    local_budgets: dict[str, ErrorBound | None]
    output_bounds: dict[str, ErrorBound]
    total_cost: int


def propagate_precision(
    nodes: Sequence[PrecisionNode],
    output_tolerances: Mapping[str, ErrorBound],
) -> PrecisionPlan:
    """MPAT-inspired backward budget propagation with a forward proof check.

    For each requested output, sum ALL dependency paths, including shared DAG
    fanout, to obtain a conservative amplification per source. Share each
    output's tolerance equally among contributing nodes; select the cheapest
    analytically qualified candidate within each local budget. The final
    forward bound is independently recomputed before accepting a plan.

    This is intentionally conservative. It makes no claim of a globally optimal
    precision assignment, and rejects heterogeneous units and unsupported
    stochastic/probabilistic error claims.
    """
    if not nodes or not output_tolerances:
        raise PrecisionContractError("graph and output tolerances must be nonempty")
    by_name: dict[str, PrecisionNode] = {}
    for node in nodes:
        if not isinstance(node, PrecisionNode) or node.name in by_name:
            raise PrecisionContractError("duplicate or invalid precision node")
        for upstream in node.inputs:
            if upstream not in by_name:
                raise PrecisionContractError("nodes must be in DAG topological order")
        by_name[node.name] = node
    if any(not isinstance(bound, ErrorBound) for bound in output_tolerances.values()):
        raise PrecisionContractError("output tolerances must be explicit ErrorBound values")
    if any(out not in by_name for out in output_tolerances):
        raise PrecisionContractError("output name not present in graph")
    units = {bound.unit for bound in output_tolerances.values()}
    if len(units) != 1:
        raise PrecisionContractError("this planner needs one common absolute-error unit")
    unit = next(iter(units))
    budgets: dict[str, Fraction | None] = {name: None for name in by_name}

    for output, tolerance in output_tolerances.items():
        adjoint = {name: Fraction(0) for name in by_name}
        adjoint[output] = Fraction(1)
        for node in reversed(nodes):
            for upstream, gain in zip(node.inputs, node.gains):
                adjoint[upstream] += adjoint[node.name] * gain
        contributing = [name for name, amp in adjoint.items() if amp > 0]
        for name in contributing:
            cap = tolerance.amount / (len(contributing) * adjoint[name])
            previous = budgets[name]
            budgets[name] = cap if previous is None else min(previous, cap)

    selected: dict[str, PrecisionOption] = {}
    local_budgets: dict[str, ErrorBound | None] = {}
    for node in nodes:
        cap = budgets[node.name]
        local_budgets[node.name] = None if cap is None else ErrorBound(cap, unit)
        eligible = [
            option
            for option in node.options
            if option.certifiable
            and option.local_error is not None
            and option.local_error.unit == unit
            and (cap is None or option.local_error.amount <= cap)
        ]
        if not eligible:
            raise PrecisionContractError(f"no qualified precision option for {node.name!r}")
        selected[node.name] = min(
            eligible, key=lambda option: (option.cost, option.local_error.amount, option.name)
        )

    forward: dict[str, Fraction] = {}
    for node in nodes:
        option = selected[node.name]
        assert option.local_error is not None
        forward[node.name] = option.local_error.amount + sum(
            gain * forward[upstream] for upstream, gain in zip(node.inputs, node.gains)
        )
    outputs = {name: ErrorBound(forward[name], unit) for name in output_tolerances}
    if any(outputs[name].amount > bound.amount for name, bound in output_tolerances.items()):
        raise PrecisionContractError("forward error certificate exceeds output tolerance")
    return PrecisionPlan(
        selected=selected,
        local_budgets=local_budgets,
        output_bounds=outputs,
        total_cost=sum(option.cost for option in selected.values()),
    )


# --- Phase NC-2: Separate Error Ledger, Format Registry, Rational Bounds & Cancellation ---


@dataclass(frozen=True)
class ErrorLedger:
    """Six-slot typed error ledger (BCIR-FP): never sum incommensurate error units."""

    representation: ErrorBound | None = None
    roundoff: ErrorBound | None = None
    algorithm: ErrorBound | None = None
    model: ErrorBound | None = None
    data: ErrorBound | None = None
    transport: ErrorBound | None = None

    def __post_init__(self) -> None:
        for slot in (
            self.representation,
            self.roundoff,
            self.algorithm,
            self.model,
            self.data,
            self.transport,
        ):
            if slot is not None and not isinstance(slot, ErrorBound):
                raise PrecisionContractError("every ErrorLedger slot must be an ErrorBound or None")

    def slots_in_unit(self, unit: str) -> dict[str, ErrorBound]:
        if not isinstance(unit, str) or not unit.strip():
            raise PrecisionContractError("unit must be a nonempty string")
        pairs = (
            ("representation", self.representation),
            ("roundoff", self.roundoff),
            ("algorithm", self.algorithm),
            ("model", self.model),
            ("data", self.data),
            ("transport", self.transport),
        )
        return {k: v for k, v in pairs if v is not None and v.unit == unit}

    def total_in_unit(self, unit: str) -> ErrorBound:
        """Sum ONLY ledger entries sharing the exact requested unit."""
        matched = self.slots_in_unit(unit)
        return ErrorBound(sum((b.amount for b in matched.values()), Fraction(0)), unit)


@dataclass(frozen=True)
class FloatFormat:
    """Exact rational specification of a floating-point or OCP MX v1.0 format."""

    name: str
    exponent_bits: int
    significand_bits: int  # including implicit leading bit for IEEE/OCP floats
    max_finite: Fraction
    bits_per_element: Fraction
    block_size: int | None = None
    scale_format: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise PrecisionContractError("format name is required")
        if any(type(x) is not int or x < 1 for x in (self.exponent_bits, self.significand_bits)):
            raise PrecisionContractError("exponent and significand bit counts must be >= 1")
        max_f = _rational(self.max_finite, "max_finite")
        bpw = _rational(self.bits_per_element, "bits_per_element")
        if max_f <= 0 or bpw <= 0:
            raise PrecisionContractError("max_finite and bits_per_element must be positive")
        object.__setattr__(self, "max_finite", max_f)
        object.__setattr__(self, "bits_per_element", bpw)

    @property
    def unit_roundoff(self) -> Fraction:
        """Exact IEEE round-to-nearest unit roundoff u = 2^(-significand_bits)."""
        return Fraction(1, 1 << self.significand_bits)


FLOAT_FORMATS: dict[str, FloatFormat] = {
    "FP64": FloatFormat(
        "FP64", 11, 53, Fraction((1 << 53) - 1, 1 << 52) * (Fraction(2) ** 1023), Fraction(64)
    ),
    "FP32": FloatFormat(
        "FP32", 8, 24, Fraction((1 << 24) - 1, 1 << 23) * (Fraction(2) ** 127), Fraction(32)
    ),
    "BF16": FloatFormat("BF16", 8, 8, Fraction(255, 128) * (Fraction(2) ** 127), Fraction(16)),
    "FP16": FloatFormat("FP16", 5, 11, Fraction(65504), Fraction(16)),
    "FP8_E4M3": FloatFormat("FP8_E4M3", 4, 4, Fraction(448), Fraction(8)),
    "FP8_E5M2": FloatFormat("FP8_E5M2", 5, 3, Fraction(57344), Fraction(8)),
    "MXFP8_E4M3": FloatFormat("MXFP8_E4M3", 4, 4, Fraction(448), Fraction(33, 4), 32, "E8M0"),
    "MXFP8_E5M2": FloatFormat("MXFP8_E5M2", 5, 3, Fraction(57344), Fraction(33, 4), 32, "E8M0"),
    "MXFP6_E3M2": FloatFormat("MXFP6_E3M2", 3, 3, Fraction(28), Fraction(25, 4), 32, "E8M0"),
    "MXFP6_E2M3": FloatFormat("MXFP6_E2M3", 2, 4, Fraction(15, 2), Fraction(25, 4), 32, "E8M0"),
    "MXFP4_E2M1": FloatFormat("MXFP4_E2M1", 2, 2, Fraction(6), Fraction(17, 4), 32, "E8M0"),
    "MXINT8": FloatFormat("MXINT8", 1, 7, Fraction(127, 64), Fraction(33, 4), 32, "E8M0"),
    "BCIRQ8": FloatFormat("BCIRQ8", 1, 7, Fraction(127), Fraction(17, 2), 32, "POW2_I16"),
}


def multiply_error_bound(
    abs_a: int | Fraction,
    abs_b: int | Fraction,
    err_a: ErrorBound,
    err_b: ErrorBound,
    local_roundoff: ErrorBound | None = None,
) -> ErrorBound:
    """Exact absolute product bound: |b||da| + |a||db| + |da||db| + e_round (BCIR-FP §2B)."""
    a_mag = _rational(abs_a, "abs_a")
    b_mag = _rational(abs_b, "abs_b")
    if a_mag < 0 or b_mag < 0:
        raise PrecisionContractError("operand magnitudes must be nonnegative")
    if not isinstance(err_a, ErrorBound) or not isinstance(err_b, ErrorBound):
        raise PrecisionContractError("operand errors must be ErrorBound values")
    if err_a.unit != err_b.unit:
        raise PrecisionContractError("operand error units must match")
    round_amt = Fraction(0)
    if local_roundoff is not None:
        if not isinstance(local_roundoff, ErrorBound) or local_roundoff.unit != err_a.unit:
            raise PrecisionContractError("local roundoff must match operand error unit")
        round_amt = local_roundoff.amount
    total = b_mag * err_a.amount + a_mag * err_b.amount + err_a.amount * err_b.amount + round_amt
    return ErrorBound(total, err_a.unit)


def higham_dot_gamma(count: int, unit_roundoff: Fraction) -> Fraction:
    """Exact rational Higham factor gamma_n = (n * u) / (1 - n * u), refusing n * u >= 1."""
    if type(count) is not int or count < 1:
        raise PrecisionContractError("count must be a positive integer")
    u = _rational(unit_roundoff, "unit_roundoff")
    if u < 0:
        raise PrecisionContractError("unit_roundoff cannot be negative")
    nu = count * u
    if nu >= 1:
        raise PrecisionContractError("n * u >= 1: Higham gamma_n bound is vacuous/divergent")
    return nu / (1 - nu)


def compensated_sum_bound(
    count: int,
    unit_roundoff: Fraction,
    sum_abs: int | Fraction,
    *,
    unit: str = "real",
) -> ErrorBound:
    """Conservative rational Kahan/Neumaier compensated summation error bound (2u + n*u^2)*sum|x_i|."""
    if type(count) is not int or count < 1:
        raise PrecisionContractError("count must be a positive integer")
    u = _rational(unit_roundoff, "unit_roundoff")
    sa = _rational(sum_abs, "sum_abs")
    if u < 0 or sa < 0:
        raise PrecisionContractError("unit_roundoff and sum_abs must be nonnegative")
    if count * u >= 1:
        raise PrecisionContractError("n * u >= 1 exceeds compensated bound domain")
    factor = 2 * u + count * u * u
    return ErrorBound(factor * sa, unit)


def required_decimal_digits(
    condition_number: int | Fraction,
    algo_factor: int | Fraction,
    rel_tolerance: int | Fraction,
    *,
    guard_digits: int = 2,
) -> int:
    """Exact integer ceiling planning heuristic p_min = ceil(log10(kappa * C_N / tau)) + g (BCIR-FP §4)."""
    kappa = _rational(condition_number, "condition_number")
    cn = _rational(algo_factor, "algo_factor")
    tau = _rational(rel_tolerance, "rel_tolerance")
    if kappa < 1 or cn <= 0 or tau <= 0:
        raise PrecisionContractError("require kappa >= 1, algo_factor > 0, rel_tolerance > 0")
    if type(guard_digits) is not int or guard_digits < 0:
        raise PrecisionContractError("guard_digits must be a nonnegative integer")
    ratio = (kappa * cn) / tau
    if ratio <= 1:
        return guard_digits
    # Exact ceiling of log10(ratio) without float rounding
    p = 0
    pow10 = Fraction(1)
    while pow10 < ratio:
        pow10 *= 10
        p += 1
    return p + guard_digits


@dataclass(frozen=True)
class RationalInterval:
    """Exact rational enclosure [lo, hi] for MPAT interval/cancellation analysis."""

    lo: Fraction
    hi: Fraction

    def __post_init__(self) -> None:
        lo = _rational(self.lo, "lo")
        hi = _rational(self.hi, "hi")
        if lo > hi:
            raise PrecisionContractError("interval lo must be <= hi")
        object.__setattr__(self, "lo", lo)
        object.__setattr__(self, "hi", hi)

    @property
    def width(self) -> Fraction:
        return self.hi - self.lo

    @property
    def max_abs(self) -> Fraction:
        return max(abs(self.lo), abs(self.hi))


@dataclass(frozen=True)
class CancellationDiagnostic:
    """Explicit separation between interval overlap sensitivity and verified error (BCIR-FP §5)."""

    overlaps: bool
    overlap_ratio: Fraction
    diff_interval: RationalInterval
    zero_in_diff: bool


def detect_interval_cancellation(
    left: RationalInterval, right: RationalInterval
) -> CancellationDiagnostic:
    """MPAT §6.3 exact rational interval overlap & subtraction cancellation diagnostic."""
    if not isinstance(left, RationalInterval) or not isinstance(right, RationalInterval):
        raise PrecisionContractError("left and right must be RationalInterval values")
    diff = RationalInterval(left.lo - right.hi, left.hi - right.lo)
    ov_lo = max(left.lo, right.lo)
    ov_hi = min(left.hi, right.hi)
    overlaps = ov_lo <= ov_hi
    if not overlaps:
        ratio = Fraction(0)
    else:
        union_w = max(left.hi, right.hi) - min(left.lo, right.lo)
        ratio = Fraction(1) if union_w == 0 else (ov_hi - ov_lo) / union_w
    zero_in_diff = diff.lo <= 0 <= diff.hi
    return CancellationDiagnostic(
        overlaps=overlaps,
        overlap_ratio=ratio,
        diff_interval=diff,
        zero_in_diff=zero_in_diff,
    )


# --- Phase NC-4: AEDACI Safe-Boundary Conditional Fallback Contract ---

_FORBIDDEN_BOUNDARIES = {"async", "asynchronous", "hot_patch", "hot-patch", "kernel_daemon"}


@dataclass(frozen=True)
class FallbackGuardContract:
    """AEDACI conditional precision escalation bound to a synchronous, replayable boundary."""

    name: str
    primary: PrecisionOption
    fallback: PrecisionOption
    condition_threshold: Fraction
    boundary: str
    residual_threshold: ErrorBound | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise PrecisionContractError("guard name is required")
        if not isinstance(self.primary, PrecisionOption) or not isinstance(
            self.fallback, PrecisionOption
        ):
            raise PrecisionContractError("primary and fallback must be PrecisionOption values")
        if not self.fallback.certifiable:
            raise PrecisionContractError("AEDACI fallback must be deterministic and certifiable")
        thresh = _rational(self.condition_threshold, "condition_threshold")
        if thresh < 1:
            raise PrecisionContractError("condition_threshold must be >= 1")
        if not isinstance(self.boundary, str) or not self.boundary.strip():
            raise PrecisionContractError("guard requires an explicit synchronous boundary name")
        if self.boundary.strip().lower() in _FORBIDDEN_BOUNDARIES:
            raise PrecisionContractError(
                "asynchronous or hot-patch numerical fallback is forbidden"
            )
        if self.primary.local_error is not None and self.fallback.local_error is not None:
            if self.primary.local_error.unit != self.fallback.local_error.unit:
                raise PrecisionContractError("primary and fallback error units must match")
            if self.fallback.local_error.amount > self.primary.local_error.amount:
                raise PrecisionContractError("fallback error bound cannot be worse than primary")
        if self.residual_threshold is not None:
            if not isinstance(self.residual_threshold, ErrorBound):
                raise PrecisionContractError("residual_threshold must be an ErrorBound")
            if (
                self.fallback.local_error is not None
                and self.residual_threshold.unit != self.fallback.local_error.unit
            ):
                raise PrecisionContractError(
                    "residual_threshold unit must match fallback error unit"
                )
        object.__setattr__(self, "condition_threshold", thresh)

    def effective_bound(self) -> ErrorBound:
        """Proven worst-case error bound under the guard (when primary is certified or residual-gated)."""
        assert self.fallback.local_error is not None
        if self.primary.certifiable and self.primary.local_error is not None:
            return ErrorBound(
                max(self.primary.local_error.amount, self.fallback.local_error.amount),
                self.fallback.local_error.unit,
            )
        if self.residual_threshold is not None:
            return ErrorBound(
                max(self.residual_threshold.amount, self.fallback.local_error.amount),
                self.fallback.local_error.unit,
            )
        raise PrecisionContractError(
            "uncertified primary without residual_threshold cannot yield a deterministic effective_bound"
        )


# --- Phase NC-3: Exact Constrained Global Minimum-Cost Pareto DAG Solver ---


def optimize_precision_pareto(
    nodes: Sequence[PrecisionNode],
    output_tolerances: Mapping[str, ErrorBound],
    *,
    max_states: int = 100_000,
) -> PrecisionPlan:
    """Exact constrained minimum-cost certifiable DAG assignment (BCIR-FP §8/NC-3).

    Because the forward recurrence E(v) = e(v) + sum_u L(v,u) * E(u) is exact and
    linear in local errors e(v), every requested output y satisfies
    E(y) = sum_v A(y, v) * e(v) where A(y, v) sums all DAG paths from v to y.
    This solver finds the provably globally minimum-cost certifiable assignment
    subject to E(y) <= tau_y for all outputs y, using exact Fraction Pareto-dominance
    pruning, then independently recomputes the forward recurrence before accepting.
    """
    if not nodes or not output_tolerances:
        raise PrecisionContractError("graph and output tolerances must be nonempty")
    if type(max_states) is not int or max_states < 1:
        raise PrecisionContractError("max_states must be a positive integer")
    by_name: dict[str, PrecisionNode] = {}
    for node in nodes:
        if not isinstance(node, PrecisionNode) or node.name in by_name:
            raise PrecisionContractError("duplicate or invalid precision node")
        for upstream in node.inputs:
            if upstream not in by_name:
                raise PrecisionContractError("nodes must be in DAG topological order")
        by_name[node.name] = node
    if any(not isinstance(bound, ErrorBound) for bound in output_tolerances.values()):
        raise PrecisionContractError("output tolerances must be explicit ErrorBound values")
    if any(out not in by_name for out in output_tolerances):
        raise PrecisionContractError("output name not present in graph")
    units = {bound.unit for bound in output_tolerances.values()}
    if len(units) != 1:
        raise PrecisionContractError("this planner needs one common absolute-error unit")
    unit = next(iter(units))

    out_names = tuple(output_tolerances.keys())
    tols = tuple(output_tolerances[k].amount for k in out_names)
    n_out = len(out_names)

    # Exact path-sum adjoint A[out_idx][node_name]
    adjoints: list[dict[str, Fraction]] = []
    for out in out_names:
        adj = {name: Fraction(0) for name in by_name}
        adj[out] = Fraction(1)
        for node in reversed(nodes):
            for upstream, gain in zip(node.inputs, node.gains):
                adj[upstream] += adj[node.name] * gain
        adjoints.append(adj)

    # Filter certifiable options per node and prune strictly dominated options per node
    node_opts: list[list[PrecisionOption]] = []
    for node in nodes:
        cands = [
            opt
            for opt in node.options
            if opt.certifiable and opt.local_error is not None and opt.local_error.unit == unit
        ]
        if not cands:
            raise PrecisionContractError(f"no qualified precision option for {node.name!r}")
        # Sort by (cost, local_error, name) and keep Pareto non-dominated (strictly decreasing error as cost rises)
        cands.sort(key=lambda o: (o.cost, o.local_error.amount, o.name))
        pruned: list[PrecisionOption] = []
        best_err: Fraction | None = None
        for opt in cands:
            assert opt.local_error is not None
            if best_err is None or opt.local_error.amount < best_err:
                pruned.append(opt)
                best_err = opt.local_error.amount
        node_opts.append(pruned)

    # Compute exact suffix minimum achievable error contribution per output for feasibility pruning
    n_nodes = len(nodes)
    suffix_min_err = [[Fraction(0)] * n_out for _ in range(n_nodes + 1)]
    for i in range(n_nodes - 1, -1, -1):
        name = nodes[i].name
        min_e = min(opt.local_error.amount for opt in node_opts[i] if opt.local_error is not None)
        for j in range(n_out):
            suffix_min_err[i][j] = suffix_min_err[i + 1][j] + adjoints[j][name] * min_e

    # Pareto frontier DP: map exact error_tuple -> (min_cost, choice_tuple)
    frontier: dict[tuple[Fraction, ...], tuple[int, tuple[int, ...]]] = {
        (Fraction(0),) * n_out: (0, ())
    }
    for i, node in enumerate(nodes):
        name = node.name
        next_front: dict[tuple[Fraction, ...], tuple[int, tuple[int, ...]]] = {}
        rem_min = suffix_min_err[i + 1]
        for err_vec, (cur_cost, choices) in frontier.items():
            for opt_idx, opt in enumerate(node_opts[i]):
                assert opt.local_error is not None
                e_loc = opt.local_error.amount
                new_err = tuple(err_vec[j] + adjoints[j][name] * e_loc for j in range(n_out))
                if any(new_err[j] + rem_min[j] > tols[j] for j in range(n_out)):
                    continue
                new_cost = cur_cost + opt.cost
                new_choices = choices + (opt_idx,)
                prev = next_front.get(new_err)
                if prev is None or (new_cost, new_choices) < prev:
                    next_front[new_err] = (new_cost, new_choices)
        if not next_front:
            raise PrecisionContractError(
                "no feasible certified precision assignment within tolerances"
            )
        # Pareto-prune dominated states: for 1 output (common case) O(S log S); general O(S^2) bounded by max_states
        items = sorted(next_front.items(), key=lambda kv: (kv[1][0], kv[0], kv[1][1]))
        if n_out == 1:
            kept: dict[tuple[Fraction, ...], tuple[int, tuple[int, ...]]] = {}
            best_e: Fraction | None = None
            for ev, val in items:
                if best_e is None or ev[0] < best_e:
                    kept[ev] = val
                    best_e = ev[0]
            frontier = kept
        else:
            kept_list: list[tuple[tuple[Fraction, ...], tuple[int, tuple[int, ...]]]] = []
            for ev, val in items:
                c_cur = val[0]
                dominated = False
                for kev, kval in kept_list:
                    if kval[0] <= c_cur and all(kev[j] <= ev[j] for j in range(n_out)):
                        dominated = True
                        break
                if not dominated:
                    kept_list.append((ev, val))
            frontier = dict(kept_list)
        if len(frontier) > max_states:
            raise PrecisionContractError("Pareto state frontier exceeded max_states")

    _, (best_cost, best_choices) = min(frontier.items(), key=lambda kv: (kv[1][0], kv[0], kv[1][1]))

    selected = {nodes[i].name: node_opts[i][best_choices[i]] for i in range(n_nodes)}
    # Independent forward verification pass
    forward: dict[str, Fraction] = {}
    for node in nodes:
        opt = selected[node.name]
        assert opt.local_error is not None
        forward[node.name] = opt.local_error.amount + sum(
            gain * forward[upstream] for upstream, gain in zip(node.inputs, node.gains)
        )
    outputs = {name: ErrorBound(forward[name], unit) for name in output_tolerances}
    if any(outputs[name].amount > bound.amount for name, bound in output_tolerances.items()):
        raise PrecisionContractError("forward error certificate exceeds output tolerance")

    local_budgets: dict[str, ErrorBound | None] = {
        node.name: selected[node.name].local_error for node in nodes
    }
    return PrecisionPlan(
        selected=selected,
        local_budgets=local_budgets,
        output_bounds=outputs,
        total_cost=best_cost,
    )


# --- Phase NC-5: Ford/Farey Separation, Reformulation Contracts, Ball & Fixed-Width ---


@dataclass(frozen=True)
class FareySeparation:
    """Exact arithmetic separation between neighboring reduced fractions a/b and c/d."""

    left: Fraction
    right: Fraction
    mediant: Fraction
    determinant: int
    separation: Fraction
    ordering_error_cap: ErrorBound


def farey_separation(a: int, b: int, c: int, d: int, *, unit: str = "real") -> FareySeparation:
    """Verify Farey adjacency |a*d - b*c| == 1 and derive the strict ordering cap 2*eps < 1/(b*d).

    If two Farey neighbors a/b and c/d are independently approximated with absolute
    error <= eps, then 2*eps < 1/(b*d) is sufficient to preserve strict ordering.
    We return eps_strict_half = 1/(2*b*d) as the exact upper boundary (any certified
    error strictly below this boundary guarantees preserved order).
    """
    if any(type(x) is not int for x in (a, b, c, d)):
        raise PrecisionContractError("Farey numerator/denominator inputs must be exact integers")
    if b <= 0 or d <= 0:
        raise PrecisionContractError("Farey denominators must be positive integers")
    from math import gcd

    if gcd(abs(a), b) != 1 or gcd(abs(c), d) != 1:
        raise PrecisionContractError("Farey inputs must be reduced fractions (coprime)")
    det = abs(a * d - b * c)
    if det != 1:
        raise PrecisionContractError(
            f"fractions {a}/{b} and {c}/{d} are not Farey neighbors (|ad-bc|={det} != 1)"
        )
    sep = Fraction(1, b * d)
    return FareySeparation(
        left=Fraction(a, b),
        right=Fraction(c, d),
        mediant=Fraction(a + c, b + d),
        determinant=det,
        separation=sep,
        ordering_error_cap=ErrorBound(sep / 2, unit),
    )


def ieee_ulp_spacing(magnitude: int | Fraction, fmt_name: str) -> Fraction:
    """Exact binary ULP spacing at a nonzero finite magnitude for an unblocked IEEE format.

    Accounts for both the format's subnormal grid floor and its finite upper limit:
      - |x| > max_finite: raises PrecisionContractError (overflow)
      - 0 < |x| < 2^e_min: clamped to the subnormal spacing 2^(e_min - (p - 1))
      - 2^e_min <= |x| <= max_finite: 2^(floor(log2(|x|)) - (p - 1))
    where e_min = 1 - ((1 << (exponent_bits - 1)) - 1) and p = significand_bits.
    Used by reformulate-before-widening contracts (e.g., 6,400,000 m in FP32 => 0.5 m).
    """
    if fmt_name not in FLOAT_FORMATS:
        raise PrecisionContractError(f"unknown format {fmt_name!r}")
    fmt = FLOAT_FORMATS[fmt_name]
    if fmt.block_size is not None:
        raise PrecisionContractError(
            f"format {fmt_name!r} is block-scaled; ieee_ulp_spacing requires an unblocked IEEE format"
        )
    mag = abs(_rational(magnitude, "magnitude"))
    if mag == 0:
        raise PrecisionContractError("magnitude must be nonzero for IEEE binary ULP spacing")
    if mag > fmt.max_finite:
        raise PrecisionContractError(
            f"magnitude {mag} overflows {fmt_name} max_finite ({fmt.max_finite})"
        )
    # Exact floor(log2(mag)) for positive rational num/den
    num, den = mag.numerator, mag.denominator
    k = num.bit_length() - den.bit_length()
    if (num << max(0, -k)) < (den << max(0, k)):
        k -= 1
    bias = (1 << (fmt.exponent_bits - 1)) - 1
    e_min = 1 - bias
    eff_k = max(k, e_min)
    exp = eff_k - (fmt.significand_bits - 1)
    return Fraction(2) ** exp


@dataclass(frozen=True)
class UncertaintyCutoffDecision:
    """Formal decision on whether widening numerical digits reduces total error."""

    stop_widening: bool
    input_uncertainty: ErrorBound
    numerical_error: ErrorBound
    dominance_ratio: Fraction
    achieved_ratio: Fraction | None


def uncertainty_dominated_cutoff(
    input_uncertainty: ErrorBound,
    numerical_error: ErrorBound,
    *,
    dominance_ratio: int | Fraction = 10,
) -> UncertaintyCutoffDecision:
    """Decide whether numerical error is already dominated by input/model uncertainty.

    When input_uncertainty >= dominance_ratio * numerical_error in the same unit,
    adding extra numerical digits cannot materially reduce total error.
    """
    if not isinstance(input_uncertainty, ErrorBound) or not isinstance(numerical_error, ErrorBound):
        raise PrecisionContractError("uncertainty and numerical_error must be ErrorBound values")
    if input_uncertainty.unit != numerical_error.unit:
        raise PrecisionContractError("input_uncertainty and numerical_error units must match")
    dom = _rational(dominance_ratio, "dominance_ratio")
    if dom < 1:
        raise PrecisionContractError("dominance_ratio must be >= 1")
    if numerical_error.amount == 0:
        return UncertaintyCutoffDecision(
            stop_widening=True,
            input_uncertainty=input_uncertainty,
            numerical_error=numerical_error,
            dominance_ratio=dom,
            achieved_ratio=None,
        )
    ratio = input_uncertainty.amount / numerical_error.amount
    return UncertaintyCutoffDecision(
        stop_widening=ratio >= dom,
        input_uncertainty=input_uncertainty,
        numerical_error=numerical_error,
        dominance_ratio=dom,
        achieved_ratio=ratio,
    )


@dataclass(frozen=True)
class TimestampRepresentationDecision:
    """Reformulate-before-widening check for absolute timestamps vs integer epoch + offset."""

    epoch_seconds: Fraction
    required_step: Fraction
    fp32_spacing: Fraction | None
    fp64_spacing: Fraction | None
    fp32_sufficient: bool
    fp64_sufficient: bool
    recommended_representation: str


def timestamp_resolution_contract(
    epoch_seconds: int | Fraction,
    required_step_seconds: int | Fraction,
) -> TimestampRepresentationDecision:
    """Prove whether absolute float timestamps resolve required_step or must split epoch+offset."""
    ep = _rational(epoch_seconds, "epoch_seconds")
    req = _rational(required_step_seconds, "required_step_seconds")
    if ep <= 0 or req <= 0:
        raise PrecisionContractError("epoch_seconds and required_step_seconds must be positive")
    if ep <= FLOAT_FORMATS["FP32"].max_finite:
        u32: Fraction | None = ieee_ulp_spacing(ep, "FP32")
        ok32 = u32 <= req
    else:
        u32 = None
        ok32 = False
    if ep <= FLOAT_FORMATS["FP64"].max_finite:
        u64: Fraction | None = ieee_ulp_spacing(ep, "FP64")
        ok64 = u64 <= req
    else:
        u64 = None
        ok64 = False
    fallback_rec = (
        "int64_epoch_plus_relative_offset"
        if ep <= (1 << 63) - 1
        else "bigint_epoch_plus_relative_offset"
    )
    rec = "FP32" if ok32 else ("FP64" if ok64 else fallback_rec)
    return TimestampRepresentationDecision(
        epoch_seconds=ep,
        required_step=req,
        fp32_spacing=u32,
        fp64_spacing=u64,
        fp32_sufficient=ok32,
        fp64_sufficient=ok64,
        recommended_representation=rec,
    )


@dataclass(frozen=True)
class ModularDiscriminantRewrite:
    """BCIR algebraic rewrite witness for Ramanujan's modular discriminant Delta(q).

    Compares the cancellation-prone Eisenstein difference (E4(q)^3 - E6(q)^2) / 1728
    against the cancellation-free factored Dedekind product q * prod_{n>=1}(1 - q^n)^24.
    Each FP32 evaluation's rounding error is measured against its own exact truncated
    expression, while truncation discrepancy against the common infinite series Delta_inf(q)
    is bounded separately before certifying a rewrite.
    """

    q: Fraction
    terms: int
    e4_cubed_exact: Fraction
    e6_squared_exact: Fraction
    delta_naive_exact: Fraction
    delta_dedekind_exact: Fraction
    fp32_cancellation: CancellationDiagnostic
    naive_fp32_rel_err: float
    dedekind_fp32_rel_err: float
    truncation_gap_rel: Fraction
    dedekind_tail_rel_bound: Fraction
    truncation_certified: bool
    rewrite_recommended: bool


def _sigma_k(n: int, k: int) -> int:
    total = 0
    for d in range(1, n + 1):
        if n % d == 0:
            total += d**k
    return total


def _round_fp32(val: float) -> float:
    import struct

    return struct.unpack("!f", struct.pack("!f", val))[0]


def modular_discriminant_cancellation_rewrite(
    q: int | Fraction,
    *,
    terms: int = 8,
    max_truncation_rel: Fraction = Fraction(1, 10_000),
) -> ModularDiscriminantRewrite:
    """Detect Eisenstein cancellation on Delta(q) = (E4^3 - E6^2)/1728 and certify Dedekind rewrite."""
    qv = _rational(q, "q")
    if qv <= 0 or qv >= Fraction(1, 2):
        raise PrecisionContractError("q must be a positive rational strictly less than 1/2")
    if type(terms) is not int or not 2 <= terms <= 24:
        raise PrecisionContractError("terms must be an integer in [2, 24]")
    max_trunc = _rational(max_truncation_rel, "max_truncation_rel")
    if max_trunc <= 0:
        raise PrecisionContractError("max_truncation_rel must be positive")

    # Exact truncated q-series for E4(q) and E6(q)
    e4 = Fraction(1)
    e6 = Fraction(1)
    qp = Fraction(1)
    for n in range(1, terms + 1):
        qp *= qv
        e4 += 240 * _sigma_k(n, 3) * qp
        e6 -= 504 * _sigma_k(n, 5) * qp
    e4_3 = e4 * e4 * e4
    e6_2 = e6 * e6
    delta_naive_exact = (e4_3 - e6_2) / 1728

    # Cancellation-free Dedekind product q * prod_{n=1..terms} (1 - q^n)^24
    prod = Fraction(1)
    qp = Fraction(1)
    for n in range(1, terms + 1):
        qp *= qv
        prod *= (Fraction(1) - qp) ** 24
    delta_dedekind_exact = qv * prod

    # Separate truncation bounds against the common infinite-series target Delta_inf(q):
    # For 0 < q < 1/2, prod_{n>N}(1 - q^n)^24 >= 1 - 24 * q^(N+1) / (1 - q).
    dedekind_tail_rel_bound = min(
        Fraction(1), Fraction(24) * (qv ** (terms + 1)) / (Fraction(1) - qv)
    )
    truncation_gap_rel = abs(delta_naive_exact - delta_dedekind_exact) / abs(delta_dedekind_exact)
    truncation_certified = truncation_gap_rel <= max_trunc and dedekind_tail_rel_bound <= max_trunc

    # Interval enclosure of FP32 rounding around E4^3 and E6^2
    u32 = FLOAT_FORMATS["FP32"].unit_roundoff
    rad_e4 = 4 * u32 * abs(e4_3)
    rad_e6 = 3 * u32 * abs(e6_2)
    diag = detect_interval_cancellation(
        RationalInterval(e4_3 - rad_e4, e4_3 + rad_e4),
        RationalInterval(e6_2 - rad_e6, e6_2 + rad_e6),
    )

    # Simulate IEEE FP32 evaluation of naive difference vs Dedekind product
    qf = _round_fp32(float(qv))
    e4f = _round_fp32(1.0)
    e6f = _round_fp32(1.0)
    qpf = _round_fp32(1.0)
    for n in range(1, terms + 1):
        qpf = _round_fp32(qpf * qf)
        e4f = _round_fp32(e4f + _round_fp32(_round_fp32(float(240 * _sigma_k(n, 3))) * qpf))
        e6f = _round_fp32(e6f - _round_fp32(_round_fp32(float(504 * _sigma_k(n, 5))) * qpf))
    e4_3f = _round_fp32(_round_fp32(e4f * e4f) * e4f)
    e6_2f = _round_fp32(e6f * e6f)
    delta_naive_f32 = _round_fp32(_round_fp32(e4_3f - e6_2f) / _round_fp32(1728.0))

    prodf = _round_fp32(1.0)
    qpf = _round_fp32(1.0)
    for n in range(1, terms + 1):
        qpf = _round_fp32(qpf * qf)
        term = _round_fp32(_round_fp32(1.0) - qpf)
        # (1 - q^n)^24 via squaring chain in FP32
        t2 = _round_fp32(term * term)
        t4 = _round_fp32(t2 * t2)
        t8 = _round_fp32(t4 * t4)
        t16 = _round_fp32(t8 * t8)
        t24 = _round_fp32(t16 * t8)
        prodf = _round_fp32(prodf * t24)
    delta_ded_f32 = _round_fp32(qf * prodf)

    # Measure each FP32 evaluation's rounding/cancellation error against its OWN exact expression
    ref_naive = float(delta_naive_exact)
    ref_ded = float(delta_dedekind_exact)
    naive_rel = abs(delta_naive_f32 - ref_naive) / abs(ref_naive) if ref_naive != 0.0 else 0.0
    ded_rel = abs(delta_ded_f32 - ref_ded) / abs(ref_ded) if ref_ded != 0.0 else 0.0
    cancellation_advantage = diag.overlaps or (naive_rel > 10.0 * max(ded_rel, 1e-7))
    return ModularDiscriminantRewrite(
        q=qv,
        terms=terms,
        e4_cubed_exact=e4_3,
        e6_squared_exact=e6_2,
        delta_naive_exact=delta_naive_exact,
        delta_dedekind_exact=delta_dedekind_exact,
        fp32_cancellation=diag,
        naive_fp32_rel_err=naive_rel,
        dedekind_fp32_rel_err=ded_rel,
        truncation_gap_rel=truncation_gap_rel,
        dedekind_tail_rel_bound=dedekind_tail_rel_bound,
        truncation_certified=truncation_certified,
        rewrite_recommended=truncation_certified and cancellation_advantage,
    )


@dataclass(frozen=True)
class MidRadBall:
    """Exact-integer dyadic midpoint-radius ball [mid - rad, mid + rad] for reference checks.

    Represented as mid = mid_m * 2**mid_e and rad = rad_m * 2**rad_e with exact Python ints,
    using outward rounding at `prec_bits` so exact real values are provably contained.
    """

    mid_m: int
    mid_e: int
    rad_m: int
    rad_e: int
    prec_bits: int = 128

    def __post_init__(self) -> None:
        if any(
            type(x) is not int
            for x in (self.mid_m, self.mid_e, self.rad_m, self.rad_e, self.prec_bits)
        ):
            raise PrecisionContractError("MidRadBall components must be exact integers")
        if self.rad_m < 0 or self.prec_bits < 8:
            raise PrecisionContractError("radius must be nonnegative and prec_bits >= 8")

    @staticmethod
    def _round_mid_with_err(m: int, e: int, prec_bits: int) -> tuple[int, int, int, int]:
        if m == 0:
            return 0, 0, 0, 0
        bl = abs(m).bit_length()
        if bl <= prec_bits:
            return m, e, 0, 0
        shift = bl - prec_bits
        # Round toward zero and add full remainder bound <= 2**shift to radius (strictly outward!)
        sign = -1 if m < 0 else 1
        am = abs(m)
        q = am >> shift
        rem = am - (q << shift)
        if rem != 0:
            return sign * q, e + shift, rem, e
        return sign * q, e + shift, 0, 0

    @staticmethod
    def _ceil_rad(rm: int, re: int, rad_bits: int = 32) -> tuple[int, int]:
        if rm == 0:
            return 0, 0
        bl = rm.bit_length()
        if bl <= rad_bits:
            return rm, re
        shift = bl - rad_bits
        q = (rm + ((1 << shift) - 1)) >> shift
        return q, re + shift

    @classmethod
    def from_int(cls, value: int, *, prec_bits: int = 128) -> MidRadBall:
        if type(value) is not int:
            raise PrecisionContractError("value must be an exact int")
        mm, me, rm, re = cls._round_mid_with_err(value, 0, prec_bits)
        rm, re = cls._ceil_rad(rm, re)
        return cls(mm, me, rm, re, prec_bits)

    @classmethod
    def from_fraction(cls, value: Fraction, *, prec_bits: int = 128) -> MidRadBall:
        v = _rational(value, "value")
        if v == 0:
            return cls(0, 0, 0, 0, prec_bits)
        num, den = v.numerator, v.denominator
        sign = -1 if num < 0 else 1
        anum = abs(num)
        # Choose exponent e so floor(anum * 2^(-e) / den) has ~prec_bits bits
        shift = (prec_bits + 2) + den.bit_length() - anum.bit_length()
        if shift >= 0:
            scaled = anum << shift
            e = -shift
        else:
            scaled = anum >> (-shift)
            e = -shift
            # Account for dropped low bits if shift < 0
            rem_lo = anum - (scaled << (-shift))
            q, r = divmod(scaled, den)
            rm = 1 if (r != 0 or rem_lo != 0) else 0
            return cls(sign * q, e, rm, e, prec_bits)
        q, r = divmod(scaled, den)
        rm = 1 if r != 0 else 0
        mm, me, em, ee = cls._round_mid_with_err(sign * q, e, prec_bits)
        # Combine truncation error em*2^ee + rm*2^e conservatively
        if rm == 0 and em == 0:
            return cls(mm, me, 0, 0, prec_bits)
        if rm == 0:
            cm, ce = cls._ceil_rad(em, ee)
            return cls(mm, me, cm, ce, prec_bits)
        if em == 0:
            cm, ce = cls._ceil_rad(rm, e)
            return cls(mm, me, cm, ce, prec_bits)
        emin = min(e, ee)
        tot = (rm << (e - emin)) + (em << (ee - emin))
        cm, ce = cls._ceil_rad(tot, emin)
        return cls(mm, me, cm, ce, prec_bits)

    def mid_fraction(self) -> Fraction:
        return Fraction(self.mid_m) * (Fraction(2) ** self.mid_e)

    def rad_fraction(self) -> Fraction:
        return Fraction(self.rad_m) * (Fraction(2) ** self.rad_e)

    def contains_fraction(self, value: int | Fraction) -> bool:
        v = _rational(value, "value")
        return abs(v - self.mid_fraction()) <= self.rad_fraction()

    def sign_certified(self) -> int | None:
        """Return +1, -1, or 0 ONLY if the entire ball has a certified sign; else None."""
        mf = self.mid_fraction()
        rf = self.rad_fraction()
        if mf - rf > 0:
            return 1
        if mf + rf < 0:
            return -1
        if mf == 0 and rf == 0:
            return 0
        return None


def _add_rads(r1m: int, r1e: int, r2m: int, r2e: int) -> tuple[int, int]:
    if r1m == 0:
        return MidRadBall._ceil_rad(r2m, r2e)
    if r2m == 0:
        return MidRadBall._ceil_rad(r1m, r1e)
    emin = min(r1e, r2e)
    tot = (r1m << (r1e - emin)) + (r2m << (r2e - emin))
    return MidRadBall._ceil_rad(tot, emin)


def ball_add(a: MidRadBall, b: MidRadBall) -> MidRadBall:
    prec = min(a.prec_bits, b.prec_bits)
    if a.mid_m == 0:
        mm, me, em, ee = MidRadBall._round_mid_with_err(b.mid_m, b.mid_e, prec)
    elif b.mid_m == 0:
        mm, me, em, ee = MidRadBall._round_mid_with_err(a.mid_m, a.mid_e, prec)
    else:
        emin = min(a.mid_e, b.mid_e)
        s = (a.mid_m << (a.mid_e - emin)) + (b.mid_m << (b.mid_e - emin))
        mm, me, em, ee = MidRadBall._round_mid_with_err(s, emin, prec)
    rm, re = _add_rads(a.rad_m, a.rad_e, b.rad_m, b.rad_e)
    rm, re = _add_rads(rm, re, em, ee)
    return MidRadBall(mm, me, rm, re, prec)


def ball_sub(a: MidRadBall, b: MidRadBall) -> MidRadBall:
    neg_b = MidRadBall(-b.mid_m, b.mid_e, b.rad_m, b.rad_e, b.prec_bits)
    return ball_add(a, neg_b)


def ball_mul(a: MidRadBall, b: MidRadBall) -> MidRadBall:
    prec = min(a.prec_bits, b.prec_bits)
    mm, me, em, ee = MidRadBall._round_mid_with_err(a.mid_m * b.mid_m, a.mid_e + b.mid_e, prec)
    # |ma|*rb + |mb|*ra + ra*rb + em
    t1m, t1e = abs(a.mid_m) * b.rad_m, a.mid_e + b.rad_e
    t2m, t2e = abs(b.mid_m) * a.rad_m, b.mid_e + a.rad_e
    t3m, t3e = a.rad_m * b.rad_m, a.rad_e + b.rad_e
    rm, re = _add_rads(t1m, t1e, t2m, t2e)
    rm, re = _add_rads(rm, re, t3m, t3e)
    rm, re = _add_rads(rm, re, em, ee)
    return MidRadBall(mm, me, rm, re, prec)


def ball_dot(xs: Sequence[MidRadBall], ys: Sequence[MidRadBall]) -> MidRadBall:
    if not xs or len(xs) != len(ys):
        raise PrecisionContractError("ball_dot requires nonempty equal-length ball sequences")
    acc = ball_mul(xs[0], ys[0])
    for x, y in zip(xs[1:], ys[1:]):
        acc = ball_add(acc, ball_mul(x, y))
    return acc


@dataclass(frozen=True)
class FixedWidthInterval:
    """Checked two's-complement N-bit signed integer interval with explicit overflow detection."""

    lo: int
    hi: int
    bits: int

    def __post_init__(self) -> None:
        if any(type(x) is not int for x in (self.lo, self.hi, self.bits)):
            raise PrecisionContractError("FixedWidthInterval bounds and bits must be exact ints")
        if self.bits < 2 or self.lo > self.hi:
            raise PrecisionContractError("require bits >= 2 and lo <= hi")
        min_v = -(1 << (self.bits - 1))
        max_v = (1 << (self.bits - 1)) - 1
        if self.lo < min_v or self.hi > max_v:
            raise PrecisionContractError(
                f"interval [{self.lo}, {self.hi}] overflows signed {self.bits}-bit range "
                f"[{min_v}, {max_v}]"
            )

    @property
    def width(self) -> int:
        return self.hi - self.lo


def fixed_width_dot_overflow_check(
    a_interval: FixedWidthInterval,
    b_interval: FixedWidthInterval,
    count: int,
    accumulator_bits: int,
) -> FixedWidthInterval:
    """Prove signed accumulator_bits excludes wraparound/saturation for a length-count dot."""
    if not isinstance(a_interval, FixedWidthInterval) or not isinstance(
        b_interval, FixedWidthInterval
    ):
        raise PrecisionContractError("inputs must be FixedWidthInterval values")
    if type(count) is not int or count < 1:
        raise PrecisionContractError("count must be a positive integer")
    if type(accumulator_bits) is not int or accumulator_bits < 2:
        raise PrecisionContractError("accumulator_bits must be an integer >= 2")
    prods = (
        a_interval.lo * b_interval.lo,
        a_interval.lo * b_interval.hi,
        a_interval.hi * b_interval.lo,
        a_interval.hi * b_interval.hi,
    )
    lo = count * min(prods)
    hi = count * max(prods)
    return FixedWidthInterval(lo, hi, accumulator_bits)


@dataclass(frozen=True)
class ErrorFeedbackContract:
    """Stateful streaming error-feedback quantizer contract (BCIR-FP §2/§5).

    Explicitly tracks residual state version, anti-windup clamp R_max, and replay
    identity; never claims to recover information lost to input clipping/saturation.
    """

    name: str
    quantizer_step: Fraction
    residual_bits: int
    max_residual: Fraction
    state_version: int
    clipping_loss_recoverable: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise PrecisionContractError("error-feedback contract requires a name")
        step = _rational(self.quantizer_step, "quantizer_step")
        rmax = _rational(self.max_residual, "max_residual")
        if step <= 0 or rmax < 0:
            raise PrecisionContractError("quantizer_step must be > 0 and max_residual >= 0")
        if type(self.residual_bits) is not int or self.residual_bits < 4:
            raise PrecisionContractError("residual_bits must be an integer >= 4")
        if type(self.state_version) is not int or self.state_version < 1:
            raise PrecisionContractError("state_version must be an integer >= 1")
        if self.clipping_loss_recoverable is not False:
            raise PrecisionContractError(
                "error feedback cannot claim to recover information lost to saturation clipping"
            )
        object.__setattr__(self, "quantizer_step", step)
        object.__setattr__(self, "max_residual", rmax)

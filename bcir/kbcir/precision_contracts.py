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

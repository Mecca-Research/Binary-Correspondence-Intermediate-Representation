"""IF-8 and IF-9: the paired ratio, its A/A control, a row's verdict and the claim rule.

A timed row is measured in rounds. Each round runs BCIR, the comparator and BCIR again (the A/A
control) back to back, in an order that alternates between rounds, so a drift on the host moves
all three alike. A round gives two ratios -- comparator over BCIR, and BCIR's second run over its
first -- and each set of ratios is summarized as its geometric mean with a 95% Student-t interval
on the logarithms (`paired_ratio`). Ratios multiply, so their logarithms are what averages.

A row's verdict (`verdict`) is valid only when the A/A interval lies inside its band: a host on
which BCIR is not within the band of itself cannot say anything about BCIR and another codec. A
valid row is *resolved* when the comparator's interval excludes 1. Sizes are exact and need no
interval.

`docs/BCIR_INTERFACE_PHASE_ROADMAP.md` §4.3 lets a sentence "BCIR's ASN.1 is faster or smaller than
X" out of a measurement record only when the comparator did the same work, the ratio resolved on
x86-64 and on aarch64 with the A/A inside its band on each, the workload was a whole process, and
the sentence names the workload, the comparator and the metric. `claim` applies it to rows and
returns the sentence, or None with the reason.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

#: The A/A control's band: BCIR against itself within +/-5% (its interval's ends inside it).
AA_BAND = 0.05
#: The host classes §4.3 requires a time ratio to resolve on.
HOST_CLASSES = ("x86-64", "aarch64")


def _betacf(a: float, b: float, x: float) -> float:
    """The continued fraction of the regularized incomplete beta function (modified Lentz)."""
    tiny, eps = 1e-300, 1e-15
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 400):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            return h
    raise ArithmeticError("the incomplete beta's continued fraction did not converge")


def _betai(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    front = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def t_cdf(t: float, df: int) -> float:
    """Student's t distribution with `df` degrees of freedom, at `t`."""
    tail = 0.5 * _betai(df / 2.0, 0.5, df / (df + t * t))
    return 1.0 - tail if t >= 0 else tail


def t_quantile(p: float, df: int) -> float:
    """The `p` quantile of Student's t (bisection on `t_cdf`): exact, for any df >= 1."""
    if not 0.0 < p < 1.0 or df < 1:
        raise ValueError(f"no t quantile for p={p}, df={df}")
    low, high = -1e6, 1e6
    for _ in range(200):
        mid = (low + high) / 2.0
        if t_cdf(mid, df) < p:
            low = mid
        else:
            high = mid
    return (low + high) / 2.0


@dataclass(frozen=True)
class Ratio:
    """A geometric mean of paired ratios and its 95% interval."""

    mean: float
    low: float
    high: float
    rounds: int


def paired_ratio(numerator: list[float], denominator: list[float]) -> Ratio:
    """The geometric mean of `numerator[i] / denominator[i]` and its 95% Student-t interval. Every
    time must be positive and finite, and there must be at least three rounds: two leave one degree
    of freedom, whose interval is too wide to resolve anything a claim would rest on."""
    if len(numerator) != len(denominator):
        raise ValueError("a paired ratio needs as many numerators as denominators")
    if len(numerator) < 3:
        raise ValueError(f"a paired ratio needs three rounds or more, not {len(numerator)}")
    for value in (*numerator, *denominator):
        if not (isinstance(value, (int, float)) and math.isfinite(value) and value > 0):
            raise ValueError(f"a time is positive and finite, not {value!r}")
    logs = [math.log(a / b) for a, b in zip(numerator, denominator)]
    n = len(logs)
    mean = math.fsum(logs) / n
    var = math.fsum((x - mean) ** 2 for x in logs) / (n - 1)
    half = t_quantile(0.975, n - 1) * math.sqrt(var / n)
    return Ratio(math.exp(mean), math.exp(mean - half), math.exp(mean + half), n)


def aa_valid(aa: Ratio, band: float = AA_BAND) -> bool:
    """Whether the A/A control's whole interval lies inside `1 +/- band`."""
    return aa.low >= 1.0 / (1.0 + band) and aa.high <= 1.0 + band


def verdict(ratio: Ratio, aa: Ratio, band: float = AA_BAND) -> str:
    """A time row's verdict, its ratio being the comparator's time over BCIR's: `invalid-aa` when
    the control left its band, `bcir-faster` or `comparator-faster` when the interval excludes 1,
    and `unresolved` otherwise."""
    if not aa_valid(aa, band):
        return "invalid-aa"
    if ratio.low > 1.0:
        return "bcir-faster"
    if ratio.high < 1.0:
        return "comparator-faster"
    return "unresolved"


def size_verdict(bcir: int, comparator: int) -> str:
    """A size row's verdict: sizes are exact, so the comparison needs no interval."""
    if bcir <= 0 or comparator <= 0:
        raise ValueError("a size is a positive number of octets")
    if bcir < comparator:
        return "bcir-smaller"
    if comparator < bcir:
        return "comparator-smaller"
    return "equal"


@dataclass(frozen=True)
class Row:
    """One measured (workload, comparator, metric, host class): `verdict` from `verdict` or
    `size_verdict`, `same_work` when the comparator's output decoded to BCIR's abstract values,
    `whole_process` when the timed unit was a whole process."""

    workload: str
    comparator: str
    metric: str
    host: str
    verdict: str
    same_work: bool
    whole_process: bool


_WIN = {"bcir-faster": "faster", "bcir-smaller": "smaller"}


def claim(rows: list[Row], workload: str, comparator: str, metric: str) -> tuple[str | None, str]:
    """§4.3 for one (workload, comparator, metric): the scoped sentence when every condition
    holds, else None, with the reason either way."""
    mine = [
        r for r in rows if (r.workload, r.comparator, r.metric) == (workload, comparator, metric)
    ]
    if not mine:
        return None, "no row measured it"
    if not all(r.same_work for r in mine):
        return None, "the comparator's output did not decode to BCIR's abstract values"
    if metric != "size" and not all(r.whole_process for r in mine):
        return None, "the workload was not timed as a whole process"
    # a size too: the sentence names both host classes, and a comparator built for one of them has
    # shown nothing on the other
    missing = [h for h in HOST_CLASSES if h not in {r.host for r in mine}]
    if missing:
        return None, f"no row on {', '.join(missing)}"
    verdicts = {r.verdict for r in mine}
    if "invalid-aa" in verdicts:
        return None, "the A/A control left its band on some host"
    if len(verdicts) != 1:
        return None, f"the hosts disagree: {', '.join(sorted(verdicts))}"
    (only,) = verdicts
    if only not in _WIN:
        return None, f"the row is {only}"
    return (
        f"On the {workload} workload, BCIR's ASN.1 is {_WIN[only]} than {comparator} by {metric}.",
        "every condition of §4.3 holds",
    )

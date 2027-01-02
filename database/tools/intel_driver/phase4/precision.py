"""Local storage contracts on typed projection boundaries.

Arithmetic and input activations are held fixed in the *real* graph.
These bounds cover weight reconstruction only. They never authorize an
IEEE reassociation, an e-class merge or a whole-model logit guarantee.
"""

from dataclasses import dataclass
from fractions import Fraction
from math import isqrt

from bcir.kbcir.precision_contracts import (
    ErrorBound,
    NumericalRepresentation,
    PrecisionNode,
    PrecisionOption,
    optimize_precision_pareto,
)


def _magnitude(v):
    if type(v) not in (int, Fraction) or v < 0:
        raise ValueError("nonnegative rational required")
    return Fraction(v)


@dataclass(frozen=True)
class Image:
    """Caller supplies verified max |W| across original and decoded, and max |ΔW|."""

    storage: str
    nbytes: int
    peak: Fraction
    delta: Fraction
    evidence: str

    def __post_init__(self):
        if type(self.nbytes) is not int or self.nbytes < 1:
            raise ValueError("invalid encoded size")
        if _magnitude(self.delta) > 2 * _magnitude(self.peak):
            raise ValueError("inconsistent magnitude")
        if not self.evidence.strip():
            raise ValueError("missing reconstruction evidence")


def projection_plan(kind, left, right=(), *, width, gamma, relative, head=64):
    """Minimize encoded bytes within an absolute local perturbation budget.

    Inputs are rows of RMSNorm with positive epsilon and scale bounded
    by gamma. relative is a fraction of a conservative magnitude envelope,
    never an observed relative error. A product joins distinct projections.
    """
    if type(width) is not int or width <= 0:
        raise ValueError("width")
    factor = width * _magnitude(gamma)
    ratio = _magnitude(relative)
    if ratio > 1 or kind not in ("projection", "attention", "swiglu"):
        raise ValueError("unknown region or budget")
    if not left or bool(right) != (kind != "projection"):
        raise ValueError("arity")

    def source(key, options):
        if len({v.storage for v in options}) != len(options):
            raise ValueError("duplicate storage")
        return PrecisionNode(
            key,
            (),
            (),
            tuple(
                PrecisionOption(
                    v.storage,
                    NumericalRepresentation(v.storage, "fp32", "fp32"),
                    ErrorBound(factor * v.delta),
                    v.nbytes,
                    "bounded" if v.delta else "exact",
                    v.evidence,
                )
                for v in options
            ),
        )

    nodes = [source("left", left)]
    a = factor * max(v.peak for v in left)
    envelope = a
    if right:
        nodes.append(source("right", right))
        b = factor * max(v.peak for v in right)
        if kind == "attention":
            if type(head) is not int or head <= 0 or head % 2 or isqrt(head) ** 2 != head:
                raise ValueError("need even square RoPE head dimension")
            # Orthogonal RoPE preserves the vector 2-norm. The scaled
            # inner product is bounded by sqrt(head) * a * b.
            scale = isqrt(head)
            gains = (scale * b, scale * a)
            envelope = scale * a * b
        else:
            # |SiLU(x)| <= |x| and |SiLU'(x)| <= 1 + |x| exp(-|x|) <= 2.
            gains = (2 * b, a)
            envelope = a * b
        join = PrecisionOption(
            kind,
            NumericalRepresentation("fp32", "fp32", "fp32"),
            ErrorBound(0),
            0,
            "exact",
            "unchanged real-valued consumer",
        )
        nodes.append(PrecisionNode(kind, ("left", "right"), gains, (join,)))
    budget = ErrorBound(envelope * ratio)
    return optimize_precision_pareto(nodes, {nodes[-1].name: budget}), budget

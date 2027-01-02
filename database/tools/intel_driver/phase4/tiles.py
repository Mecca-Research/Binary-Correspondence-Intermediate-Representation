"""Bounded KERN_20 transpose panels and compiler-local tile experiments.

See README.md for public references. This module has no compiler dependency.
"""

from dataclasses import dataclass
from math import gcd
from statistics import median

from ..phase3 import layout


@dataclass(frozen=True)
class Variant:
    compiler: str
    unroll: int
    panel: int

    def __post_init__(self):
        if self.compiler not in ("gcc", "icx"):
            raise ValueError("compiler")
        if type(self.unroll) is not int or self.unroll not in (1, 2, 4):
            raise ValueError("unroll")
        if type(self.panel) is not int or self.panel not in (0, 1):
            raise ValueError("panel")

    @property
    def options(self):
        return (f"-DBCIR_TILE_UNROLL={self.unroll}", f"-DBCIR_TILE_PANEL={self.panel}")

    def pressure(self, tier):
        """Conservative vector live set if every unrolled B pair stays live.

        The compiler may stream columns, fold loads or spill. This is a
        scheduling estimate and needs comparison with generated code.
        """
        if type(tier) is not int or tier not in (1, 2, 3):
            raise ValueError("tier")
        mr = (6, 8, 12)[tier - 1]
        registers = 16 if tier == 1 else 32
        return registers - (2 * mr + 2 * self.unroll + 1)

    def transpose(self, tier, k, cache):
        """One left block only. Storage is reserved for the largest block."""
        self.pressure(tier)
        if type(k) is not int or not 1 <= k <= 448 or cache.line != 64 or cache.sets < 1:
            raise ValueError("unsupported panel geometry")
        rows = (6, 8, 12)[tier - 1]
        pitch = (((k + 15) // 16) | 1) * 16 if self.panel else k
        return dict(
            pitch=pitch,
            rows=rows,
            bytes_reserved=rows * 4 * (464 if self.panel else 448),
            bytes_written=rows * 4 * k,
            row_start_sets=cache.sets // gcd(cache.sets, pitch // 16) if pitch % 16 == 0 else None,
        )


def candidates(compiler, tier):
    """Return budget-feasible trials. Keep legacy unroll four as a separate control."""
    return tuple(
        v
        for panel in (0, 1)
        for u in (1, 2, 4)
        if (v := Variant(compiler, u, panel)).pressure(tier) >= 0
    )


@dataclass(frozen=True)
class Observation:
    variant: Variant
    context: layout.Identity
    ns: tuple[int, ...]
    exact: bool
    # dX, dW, vocabulary forward/dX/dW, residual. Zero selects the legacy path.
    route: tuple[int, ...]

    def __post_init__(self):
        ceiling = self.context.tier
        if (
            type(ceiling) is not int
            or ceiling not in (1, 2, 3)
            or type(self.route) is not tuple
            or len(self.route) != 6
            or any(type(t) is not int or not 0 <= t <= ceiling for t in self.route)
        ):
            raise ValueError("invalid execution route")


def select(reference, trials):
    """Pick one whole-update experiment within a single calibrated compiler.

    A changed binary must have its own distinct identity. No transplant to
    another compiler, host, shape or worker set. The caller must verify the
    returned identity at dispatch. A candidate cannot earn admission by
    winning an isolated stage while regressing the enclosing update.
    """
    from dataclasses import replace

    ref = reference.context
    if reference.exact is not True or ref.operation != "training":
        raise ValueError("need an exact full-update control")
    best = reference
    for trial in trials:
        if (
            trial.variant.compiler != reference.variant.compiler
            or any(trial.variant.pressure(t) < 0 for t in trial.route if t)
            or (
                trial.context.binary == ref.binary
                and (trial.variant != reference.variant or trial.route == reference.route)
            )
        ):
            continue
        current = replace(ref, binary=trial.context.binary)
        if layout.choose(trial.context, current, reference.ns, trial.ns, identical=trial.exact):
            if median(trial.ns) < median(best.ns):
                best = trial
    return best

"""Intel HAM, single-solve transient storage and guarded StreamPack prices.

Public contracts: BCIR #860 and #877, bcir/hosted/models/native_pack.py
(PX-4), bcir/kbcir/static_memory.py (G26), docs/kernel/BCIR_STREAMPACK_ABI.md.
The byte bound is a statement about the virtual arena. Rounding it up
gives a lower bound on the cost of lending whole lines at an aligned base.
Neither objective promises cache residency.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass, replace
from functools import cached_property
from hashlib import sha256
from statistics import median

from .. import placement
from ..phase3 import stream

LINE = 64


def _round(n, quantum):
    return -(-n // quantum) * quantum


def _items(rows):
    from bcir.hosted.models.native_pack import TRANSIENT
    from bcir.kbcir.static_memory import LayoutItem

    return sorted(
        (LayoutItem(p.rid, p.size, LINE, p.first, p.last + 1) for p in rows if p.bank in TRANSIENT),
        key=lambda r: (r.first_tick, -r.size, r.rid),
    )


@dataclass(frozen=True)
class Arena:
    """An immutable PX-4 placement, reusable for identical resource lifetimes.

    Only the layout is reused. Rebuild the pack from the current trainer and
    check every C word, HAM dependency and budget on every prepare.
    """

    source: tuple
    placements: tuple
    extent: int
    bound: int
    objective: str
    expansions: int

    @property
    def charged(self):
        return _round(self.extent, LINE) if self.objective == "line" else self.extent

    @property
    def gap(self):
        return self.charged - _round(self.bound, LINE if self.objective == "line" else 1)

    @property
    def transient(self):
        return (-(-self.charged // 4), 0)

    def verify(self):
        from bcir.hosted.models.native_pack import TRANSIENT
        from bcir.kbcir.static_memory import StaticAllocation, _has_live_alias, layout_lower_bound

        if (
            self.objective not in ("line", "byte")
            or type(self.placements) is not tuple
            or type(self.source) is not tuple
            or len({p.rid for p in self.source}) != len(self.source)
        ):
            raise ValueError("invalid arena")
        live = []
        for p, q in zip(self.source, self.placements, strict=True):
            if p.bank in TRANSIENT:
                if q != replace(p, bank="activations", offset=q.offset):
                    raise ValueError("changed transient lifetime")
                live.append(
                    StaticAllocation(
                        q.rid, q.bank, q.offset, q.size, LINE, q.first, q.last, q.first, q.last + 1
                    )
                )
            elif p != q:
                raise ValueError("moved a permanent resource")
        if (
            _has_live_alias(live)
            or max((r.end for r in live), default=0) != self.extent
            or self.bound != layout_lower_bound(_items(self.source))
        ):
            raise ValueError("invalid arena lifetime, extent or bound")

    def bind(self, tp, trainer):
        if tp.placements != self.source or trainer.transient != self.transient:
            raise ValueError("arena does not fit current training pack")
        if self.objective == "line" and ctypes.addressof(trainer.buffers["activations"]) % LINE:
            raise ValueError("line objective requires an aligned arena")
        self.verify()
        return self


def plan(tp, *, objective="line", budget=4096, per_line=64):
    """Bound the entire pack's expansions and skip work with zero potential.

    Start with G26's incumbent for each disconnected part. No part can
    improve total cost below the global concurrent-live bound, or below
    the largest completed part. Spend at most per_line expansions for
    each remaining line of potential savings, including partial lines
    in byte mode. A positive gap is unresolved, never a proof.
    """
    from bcir.kbcir.static_memory import exact_layout, incumbent_layout, layout_lower_bound

    if objective not in ("line", "byte"):
        raise ValueError("invalid arena objective")
    stream._integer(budget)
    stream._integer(per_line, low=1)
    quantum = LINE if objective == "line" else 1
    items = _items(tp.placements)
    bound = layout_lower_bound(items)
    floor = _round(bound, quantum)
    parts = []
    reach = 0
    for r in items:
        if not parts or r.first_tick >= reach:
            parts.append([])
        parts[-1].append(r)
        reach = max(reach, r.last_tick)
    candidates = [(part, incumbent_layout(part)) for part in parts]
    offsets = {}
    extent = spent = 0
    for part, best in sorted(candidates, key=lambda pair: -pair[1].extent):
        gap = _round(best.extent, quantum) - floor
        if gap > 0 and spent < budget:
            cap = min(budget - spent, per_line * -(-gap // LINE))
            best = exact_layout(part, cap)
            spent += best.expansions
        offsets.update(best.offsets)
        extent = max(extent, best.extent)
        floor = max(floor, _round(extent, quantum))
    placed = tuple(
        replace(p, bank="activations", offset=offsets[p.rid]) if p.rid in offsets else p
        for p in tp.placements
    )
    arena = Arena(tp.placements, placed, extent, bound, objective, spent)
    arena.verify()
    return arena


class Window(stream.Window):
    """Single-owner Phase 3 invalidation checks with a validated layout."""

    def __init__(self, trainer, profile, budget, epoch, optimizer, *, arena, binary):
        if type(arena) is not Arena or type(binary) is not bytes or len(binary) != 32:
            raise ValueError("expected arena and build digest")
        self.arena = arena
        super().__init__(trainer, profile, budget, epoch, optimizer)
        self.scope += (binary, arena.objective, sha256(self._prepared.plan).digest())

    def _prepare(self, trainer, profile, budget):
        return stream.ham.prepare(trainer, profile, budget, arena=self.arena)


@dataclass(frozen=True)
class Cost:
    """Paired, fully guarded windows of exactly count updates per observation.

    Each block rotates the two routes across the same trainer pools.
    Include both weight stamps and all validity checks in both timings.
    Require a stable aggregate win and a win on each independent pool.
    """

    scope: tuple
    count: int
    # (pack ns, resident ns) by pool and then by trial
    pools: tuple[tuple[tuple[int, int], ...], ...]

    def __post_init__(self):
        stream._integer(self.count, low=1)
        if (
            type(self.scope) is not tuple
            or not self.scope
            or type(self.pools) is not tuple
            or len(self.pools) < 2
        ):
            raise ValueError("missing workload or rotated pools")
        for pool in self.pools:
            if type(pool) is not tuple or len(pool) < 3 or len(pool) != len(self.pools[0]):
                raise ValueError("insufficient paired windows")
            for pair in pool:
                if type(pair) is not tuple or len(pair) != 2:
                    raise ValueError("invalid window timings")
                for n in pair:
                    stream._integer(n, low=1)

    @cached_property
    def resident(self):
        return placement.stable_gain([p for pool in self.pools for p in pool]) and all(
            median(a / b for a, b in pool) > 1 for pool in self.pools
        )

    def use(self, scope, count):
        return self.scope == scope and self.count == stream._integer(count, low=1) and self.resident

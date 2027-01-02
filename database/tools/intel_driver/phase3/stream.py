"""Opt-in reuse of a locally verified program or one immutable KV head.

Public sources: BCIR #860 (memory access), #863 (head-major KV), #877
(experimental ABI 6), docs/kernel/BCIR_STREAMPACK_ABI.md and
docs/kernel/BCIR_HAM_MEMORY_FABRIC.md. Only callers with exclusive control of
a trusted trainer may use a window. Epochs and timings carry no authority.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import cached_property
from hashlib import sha256
from statistics import median

from .. import placement
from ..phase2 import ham


def _integer(n, *, low=0):
    if type(n) is not int or n < low:
        raise ValueError("invalid nonnegative count")
    return n


@dataclass(frozen=True)
class Epoch:
    """Host-owned revisions. Schema is the workload schema, independent of wire ABI."""

    schema: int
    generation: int
    weights: int
    placement: int
    # Include every external resource, even when its generations are below
    # the registry maxima (StreamPack v4, R11).
    resources: tuple[tuple[int, int, int], ...] = ()

    def __post_init__(self):
        _integer(self.schema, low=1)
        for n in (self.generation, self.weights, self.placement):
            _integer(n)
        if not isinstance(self.resources, tuple):
            raise ValueError("expected immutable resource revisions")
        previous = -1
        for row in self.resources:
            if type(row) is not tuple or len(row) != 3:
                raise ValueError("invalid resource revision")
            rid, mapping, data = row
            if any(_integer(v) > 0xFFFFFFFF for v in row) or rid <= previous:
                raise ValueError("expected sorted unique u32 resource revisions")
            previous = rid


@dataclass(frozen=True)
class Price:
    """Matched development rounds of (original ns, reused ns, extra setup ns).

    Original and reused cost one operation each. Charge the median setup once
    per window and require strictly positive savings at the lower quartile.
    Prices never bypass the exact kernel or any validity check.
    """

    scope: tuple
    samples: tuple[tuple[int, int, int], ...]

    def __post_init__(self):
        if (
            not isinstance(self.scope, tuple)
            or not self.scope
            or not isinstance(self.samples, tuple)
            or len(self.samples) < 5
        ):
            raise ValueError("insufficient paired timings")
        for triple in self.samples:
            if type(triple) is not tuple or len(triple) != 3:
                raise ValueError("invalid timing sample")
            a, b, setup = triple
            _integer(a, low=1)
            _integer(b, low=1)
            _integer(setup)

    @cached_property
    def minimum(self):
        pairs = [(a, b) for a, b, _ in self.samples]
        if not placement.stable_gain(pairs):
            return None
        gain = sorted(a - b for a, b in pairs)[(len(pairs) - 1) // 4]
        if gain <= 0:
            return None
        return int(median(setup for _, _, setup in self.samples) // gain) + 1

    def use(self, scope, count):
        _integer(count, low=1)
        threshold = self.minimum
        return self.scope == scope and threshold is not None and count >= threshold


@dataclass(frozen=True)
class KV:
    """A frozen token-major image. Each chunk contains one head of one token."""

    tokens: int
    heads: int
    chunk: int

    def __post_init__(self):
        for n in (self.tokens, self.heads, self.chunk):
            _integer(n, low=1)

    @property
    def stride(self):
        return self.heads * self.chunk

    @property
    def head_size(self):
        return self.tokens * self.chunk

    def extract(self, source, head):
        if type(source) is not bytes or len(source) != self.head_size * self.heads:
            raise ValueError("invalid KV image")
        if _integer(head) >= self.heads:
            raise ValueError("invalid head index")
        rows = memoryview(source).cast("B", (self.tokens * self.heads, self.chunk))
        return rows[head :: self.heads].tobytes()


@dataclass(frozen=True)
class View:
    data: bytes
    offset: int
    stride: int


class HeadCache:
    """One bounded entry for repeated reads of the same head of the same image.

    A miss keeps token-major access unless an exact workload price covers
    extraction. Cache hits retain the existing converted head at no extra cost.
    """

    def __init__(self, layout: KV, budget, reader: str):
        if not isinstance(layout, KV) or type(reader) is not str or not reader:
            raise ValueError("missing layout or reader identity")
        self.layout = layout
        self.budget = _integer(budget)
        self.reader = reader
        self.invalidate()

    def invalidate(self):
        self._image = self._key = self._view = None

    def scope(self, epoch, head):
        if not isinstance(epoch, Epoch) or _integer(head) >= self.layout.heads:
            raise ValueError("invalid head or epoch")
        # Assembly readers bind a particular build and CPU in their identity.
        # Include a live mask where the OS exposes it (sched_getaffinity(2)).
        try:
            affinity = tuple(sorted(os.sched_getaffinity(0)))
        except (AttributeError, OSError):
            affinity = None
        return ("kv", self.reader, self.layout, epoch, head, affinity)

    def view(self, source, head, epoch, reads, price=None):
        layout = self.layout
        if type(source) is not bytes or len(source) != layout.head_size * layout.heads:
            raise ValueError("expected an immutable KV snapshot")
        key = self.scope(epoch, head)
        _integer(reads, low=1)
        if self._image is source and self._key == key and layout.head_size <= self.budget:
            return self._view
        self.invalidate()
        if (
            layout.head_size > self.budget
            or layout.heads == 1
            or price is None
            or not price.use(key, reads)
        ):
            return View(source, head * layout.chunk, layout.stride)
        self._view = View(layout.extract(source, head), 0, layout.chunk)
        self._image, self._key = source, key
        return self._view


class StaleProgram(ValueError):
    """Rebuild from the current model and planner before training again."""


def _binding(trainer):
    # Match ABI 6 group contents (including scales and decay flags), not a
    # Python object address. ABI 5 has no group table.
    groups = getattr(trainer, "_groups", None)
    return (
        trainer.spec,
        trainer.batch_size,
        trainer.context_length,
        trainer.contract,
        getattr(trainer, "hybrid", None),
        trainer.transient,
        trainer.program_decisions(steps=1),
        (getattr(trainer.state, "group_count", 0), bytes(groups) if groups is not None else None),
        trainer.state.pool,
    )


def _weights(trainer):
    return trainer.state.step, sha256(trainer.buffers["weights"]).digest()


class Window:
    """A single-owner native program for one shape and one model lineage.

    The native C entry still checks each submitted program. Internal AdamW
    updates advance this window's weight stamp. A load, external step, epoch
    change or failed transaction discards the program. Callers must advance
    epochs on updates to external state or placement policy. No concurrent
    mutation and no callbacks between validation and completion.
    """

    def _prepare(self, trainer, profile, budget):
        return ham.prepare(trainer, profile, budget)

    def __init__(self, trainer, profile, budget, epoch, optimizer):
        if not isinstance(epoch, Epoch):
            raise ValueError("missing program epoch")
        self._prepared = self._prepare(trainer, profile, _integer(budget, low=1))
        self._epoch = epoch
        self._optimizer = optimizer
        self._topology = profile.topology
        self._binding = _binding(trainer)
        self._stamp = _weights(trainer)
        self.scope = (
            "native",
            self._topology,
            self._prepared.artifact.workload_digest,
            epoch,
            optimizer,
            trainer.threads,
            self._binding[:6],
            self._binding[-2],
        )

    @property
    def valid(self):
        return self._prepared is not None

    def invalidate(self):
        self._prepared = None

    def verify(self, epoch, optimizer):
        if not self.valid:
            raise StaleProgram("discarded program")
        trainer = self._prepared.trainer
        try:
            if (
                epoch != self._epoch
                or optimizer != self._optimizer
                or ham.probe() != self._topology
                or _binding(trainer) != self._binding
                or _weights(trainer) != self._stamp
            ):
                raise StaleProgram("trainer or workload changed")
        except BaseException:
            self.invalidate()
            raise

    def train(self, batches, epoch, optimizer, price=None):
        """Charge validity guards once per tuple of already materialized batches.

        A failed native call may have committed earlier steps. Never retry
        automatically. Obtain the trainer state before deciding how to resume.
        """
        if type(batches) is not tuple or not batches:
            raise ValueError("expected a nonempty window")
        self.verify(epoch, optimizer)
        prepared = self._prepared
        resident = price is not None and price.use(self.scope, len(batches))
        try:
            events = tuple(
                prepared.run(x, y, resident=resident, optimizer=optimizer)[0] for x, y in batches
            )
            stamp = _weights(prepared.trainer)
            if stamp[0] != self._stamp[0] + len(batches):
                raise StaleProgram("unexpected native step")
            self._stamp = stamp
            return events
        except BaseException:
            self.invalidate()
            raise

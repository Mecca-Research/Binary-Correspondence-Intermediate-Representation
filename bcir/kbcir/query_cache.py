"""AIS-3. Exact G22 pricing and a bounded, request-scoped cache of row handles.

The cache never owns text or permissions. Its trusted caller constructs the
canonical lookup address *after* resolving the current authority and selection.
All four prices use one unit, e.g. payload bytes, never floating-point odds.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from threading import Lock

from .expectation import BranchProfile, MarkovProgram, expected_cost
from .knowledge import input_key


def _check_capacity(capacity):
    if type(capacity) is not int or capacity < 1:
        raise ValueError("invalid result cache capacity")


def _remember(entries, capacity, key, value):
    entries[key] = value
    entries.move_to_end(key)
    if len(entries) > capacity:
        entries.popitem(last=False)


def measure(addresses, capacity):
    """Replay the observed address stream against the same LRU replacement rule."""
    _check_capacity(capacity)
    seen = OrderedDict()
    taken = observed = 0
    for key in addresses:
        observed += 1
        taken += key in seen
        _remember(seen, capacity, key, True)
    return BranchProfile({"hit": (taken, observed)})


@dataclass(frozen=True)
class Price:
    scan: int
    probe: int
    hit: int
    fill: int

    def __post_init__(self):
        if any(type(x) is not int or x < 0 for x in (self.scan, self.probe, self.hit, self.fill)):
            raise ValueError("invalid cache price")

    def expected(self, profile):
        p = profile.probability("hit")
        return expected_cost(
            MarkovProgram(
                {
                    ("probe", "hit"): (p, self.probe),
                    ("probe", "miss"): (1 - p, self.probe),
                    ("hit", "done"): (1, self.hit),
                    ("miss", "done"): (1, self.scan + self.fill),
                },
                "probe",
                "done",
            )
        )

    def admit(self, profile):
        return self.expected(profile) < self.scan


@dataclass(frozen=True)
class Rank:
    matches: tuple[tuple[int, int], ...]
    shortlist: tuple[int, ...] | None = None


class ResultCache:
    """A service-local LRU. Only read/write handles for an admitted, exact request."""

    def __init__(self, capacity, profile):
        _check_capacity(capacity)
        self._capacity = capacity
        self._counts = profile.counts["hit"] if "hit" in profile else None
        self._lock = Lock()
        self._entries = OrderedDict()

    def _key(self, epoch, address, price):
        if type(address) is not bytes or len(address) != 32:
            raise ValueError("invalid request digest")
        if self._counts is None or not price.admit(BranchProfile({"hit": self._counts})):
            return None
        return input_key(address.hex(), epoch, role="lookup.q15")

    def get(self, epoch, address, price):
        key = self._key(epoch, address, price)
        if key is None:
            return None
        with self._lock:
            if key not in self._entries:
                return None
            self._entries.move_to_end(key)
            return self._entries[key]

    def put(self, epoch, address, price, rank):
        if type(rank) is not Rank:
            raise ValueError("expected Q15 row handles")
        key = self._key(epoch, address, price)
        if key is not None:
            with self._lock:
                _remember(self._entries, self._capacity, key, rank)

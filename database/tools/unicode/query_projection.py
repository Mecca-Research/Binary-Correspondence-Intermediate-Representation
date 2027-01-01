"""SLM-5. A generation-bound BCIRQ8 projection at the hosted lookup boundary."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass

from bcir.kbcir.native_ai import NativeQuantizedTensor
from unicode import lookup as l


def _digest(value):
    if type(value) is not str or not re.fullmatch("[0-9a-f]{64}", value):
        raise l.PlanError("generation: expected full projection pin")
    return value


@dataclass(frozen=True)
class Frozen:
    generation: str
    policy: str
    provider: tuple[str, str, int]
    width: int
    tensor: NativeQuantizedTensor

    def __post_init__(self):
        _digest(self.generation)
        _digest(self.policy)
        name, revision, rows = self.provider
        tensor = self.tensor
        if (
            type(self.provider) is not tuple
            or not all(type(x) is str and x.strip() for x in (name, revision))
            or type(rows) is not int
            or not 1 <= rows <= l.plan.MAX_DIMENSION
            or type(self.width) is not int
            or not 1 <= self.width <= l.plan.MAX_DIMENSION
            or not isinstance(tensor, NativeQuantizedTensor)
            or tensor.bits != 8
            or type(tensor.exponents) is not tuple
            or self.width % tensor.group_size
            or tensor.element_count != self.width * rows
        ):
            raise l.PlanError("space: invalid projection shape or BCIRQ8 tensor")

    def encode(self):
        fields = dict(
            format="bcir.lookup.projection.v1",
            generation=self.generation,
            policy=self.policy,
            provider=self.provider,
            width=self.width,
            group=self.tensor.group_size,
            exponents=self.tensor.exponents,
            codes=self.tensor.codes.hex(),
        )
        return (
            json.dumps(fields, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
        ).encode("ascii")

    @property
    def digest(self):
        return hashlib.sha256(self.encode()).hexdigest()


def freeze(generation, policy, provider, weights, *, group_size=64):
    """Export output-major weights. A group must end inside its own row."""
    if (
        not weights
        or len(weights) != provider[2]
        or not weights[0]
        or any(len(row) != len(weights[0]) for row in weights)
    ):
        raise l.PlanError("space: expected one equal-width row per space dimension")
    flat = [float(x) for row in weights for x in row]
    if any(not math.isfinite(x) for x in flat):
        raise l.PlanError("space: nonfinite weight")
    tensor = l.native.quantize_q8(flat, group_size=group_size)
    return Frozen(generation, policy, provider, len(weights[0]), tensor)


def load(raw, space, policy):
    """The expected projection digest comes from trusted ingest, never the artifact itself."""
    if type(raw) is not bytes or hashlib.sha256(raw).hexdigest() != _digest(
        space.projection_digest
    ):
        raise l.PlanError("generation: projection bytes differ")
    try:
        doc = json.loads(raw)
        codes = bytes.fromhex(doc["codes"])
        tensor = NativeQuantizedTensor(8, doc["group"], len(codes), tuple(doc["exponents"]), codes)
        head = Frozen(
            doc["generation"], doc["policy"], tuple(doc["provider"]), doc["width"], tensor
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise l.PlanError("invalid projection artifact") from exc
    if raw != head.encode() or head.generation != space.generation or head.policy != policy:
        raise l.PlanError("generation: projection, policy or serialization differs")
    if head.provider != space.provider:
        raise l.PlanError("space: projection provider or dimension differs")
    return head


def normalize(values):
    if not all(math.isfinite(x) for x in values):
        raise l.PlanError("space: nonfinite projection")
    norm = math.sqrt(math.fsum(x * x for x in values))
    if not math.isfinite(norm) or norm <= 0:
        raise l.PlanError("space: undefined projection direction")
    return tuple(l.embed.quantize_q15([[x / norm for x in values]]))


def project(h, head, *, build_dir=None):
    """Project an already pooled hidden state, with no framework dependency."""
    if len(h) != head.width or any(type(v) not in (float, int) or not math.isfinite(v) for v in h):
        raise l.PlanError("space: hidden state shape or value")
    values = l.native.q8_rows_dot(list(h), head.tensor, rows=head.provider[2], build_dir=build_dir)
    return l.Vector(head.provider, normalize(values), head.generation, head.digest)


def from_hidden(index, h, policy, heads, k, **options):
    """Build a hosted request with the service's ordered, previously loaded heads."""
    spaces = {s.name: s for s in index.spaces}
    if len(spaces) != len(index.spaces) or len(heads) not in (1, 2):
        raise l.PlanError("space: missing or ambiguous projection")
    queries = []
    for name, head in heads:
        space = spaces.get(name)
        if space is None or head.provider != space.provider:
            raise l.PlanError("space: wrong projection")
        if (
            head.policy != policy
            or head.generation != index.snapshot.digest
            or head.digest != space.projection_digest
        ):
            raise l.PlanError("generation: stale projection or policy")
        queries.append((name, project(h, head)))
    return l.LookupRequest(index.snapshot.digest, tuple(queries), k, **options)

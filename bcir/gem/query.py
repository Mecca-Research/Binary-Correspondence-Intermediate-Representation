"""GEM+ lowering and execution for the six AIS-2 lookup claims.

A program owns the control flow. Its data operands are borrowed for one
authenticated invocation and never embedded in the reusable StreamPack.
"""

from __future__ import annotations

import heapq
import json
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256

from ..asn1.streampack import decode_pack, encode_pack
from ..kbcir import TARGETS, query
from ..kbcir.realize import optimize
from ..kbcir.weights import PERF
from ..model import Claim, Domain, Lane, Module, Opcode, Phase, Resource, StrideClass
from ..verify import verify, verify_smart_lowering
from .exact import certify_schedule, certify_selection
from .schedule import schedule_plan
from .streampack import hydrate

OPS = ("resolve", "intersect", "seek", "topk", "fuse", "fetch")


def module_for(shape, backend, fusion, materialize):
    """One dispatch per phase. Each reads its predecessor's output handle."""
    module = Module(name="lookup_" + shape)
    for rid, name in enumerate(("request", *OPS), 1):
        module.add_resource(Resource(rid=rid, domain=Domain.RAM, shape=(1,), name=name))
    suffix = {"topk": backend, "fuse": fusion or "shards", "fetch": materialize}
    for pid, name in enumerate(OPS):
        op = "query." + name + ("." + suffix[name] if name in suffix else "")
        claim = Claim(
            id=pid + 1,
            opcode=Opcode.GEM_DISPATCH,
            lane=Lane.U,
            stride_class=StrideClass.SCALAR,
            count=1,
            rd=(pid + 1,),
            wr=(pid + 2,),
            op=op,
            domain=Domain.RAM,
        )
        module.add_phase(Phase(phase_id=pid, deps=(pid - 1,) if pid else (), claims=[claim]))
    return module


def _verify(module):
    errors = verify(module) + verify_smart_lowering(module)
    if errors:
        raise ValueError(f"illegal query module: {errors}")


@dataclass(frozen=True)
class Program:
    der: bytes
    slots: tuple
    certificates: str

    def commands(self):
        pack = decode_pack(self.der)
        if encode_pack(pack) != self.der or len(pack.segments) != len(OPS):
            raise ValueError("noncanonical or partial query")
        codes = []
        for n, (seg, slot) in enumerate(zip(pack.segments, self.slots, strict=True), 1):
            parts = seg.opcode.split(".")
            if (
                parts[:2] != ["query", OPS[n - 1]]
                or slot[0] != seg.claim_id
                or (seg.claim_id, seg.phase_id, seg.reads, seg.writes) != (n, n - 1, (n,), (n + 1,))
            ):
                raise ValueError("invalid query schedule")
            codes.append(OPS.index(parts[1]) + 1)
        return bytes(codes)


@lru_cache(maxsize=1)
def _check_family():
    _verify(module_for("family", "reference", None, "none"))


@lru_cache(maxsize=256)
def _lower(shape, backend, fusion, mode, theta, target_name, epoch):
    target = TARGETS[target_name]
    module = module_for(shape, backend, fusion, mode)
    _verify(module)
    result = optimize(module, target, theta)
    placed = schedule_plan(module, result, target)
    slots = tuple(
        (s.claim_id, s.domain, s.start, s.finish)
        for s in sorted(placed.slots, key=lambda s: s.start)
    )
    if any(left[3] > right[2] for left, right in zip(slots, slots[1:])):
        raise ValueError("query dependency overlap")
    selection = certify_selection(module, result, target, theta, PERF, knowledge_epoch=epoch)
    schedule = certify_schedule(module, result, target, theta, PERF, knowledge_epoch=epoch)
    if selection.score != selection.optimum or schedule.heuristic != placed.makespan:
        raise ValueError("query certificate mismatch")
    proofs = json.dumps(
        [selection.to_dict(), schedule.to_dict()], sort_keys=True, separators=(",", ":")
    )
    pack = hydrate(module, result, plan="lookup-" + shape)
    program = Program(encode_pack(pack), slots, proofs)
    program.commands()
    return program


def prepare(q, host, objective, units, *, target="x86_avx2", epoch=None):
    _check_family()
    decision = query.plan(q, host, objective, units)
    p = decision.winner
    if p is None:
        raise ValueError("no legal query plan")
    if p.backend == "q8":
        raise ValueError("lossy Q8 execution is outside the Q15 query family")
    # The solver certifies the dispatch graph for this shape. Rows, the
    # request and the epoch are bound by the serving envelope at invocation.
    dims = [(s.dim, s.shard) for s in q.spaces]
    args = (
        q.selection.count,
        tuple(t.op for t in q.selection.predicates),
        q.protected,
        dims,
        q.k,
        q.breadth,
        q.fusion,
        p.backend,
        p.materialize,
        objective,
        p.cost.v,
    )
    shape = sha256(json.dumps(args, separators=(",", ":")).encode()).hexdigest()
    return decision, _lower(shape, p.backend, q.fusion, p.materialize, host.theta, target, epoch)


def _prefixes(space, allowed, k):
    """Local prefixes suffice for a global top-k. Sum fusion needs every score."""
    codes = memoryview(space.packed).cast("h")

    def score(i):
        start = i * space.dim
        return sum(
            (x - y) ** 2
            for x, y in zip(space.vector, codes[start : start + space.dim], strict=True)
        ), i

    for start in range(0, len(space.ids), space.shard):
        rows = range(start, min(len(space.ids), start + space.shard))
        yield from heapq.nsmallest(k, (score(i) for i in rows if i in allowed))


def _oracle(q, commands):
    pool = None
    for op in commands:
        if op == 1:
            allowed, postings, ranges = q.selection.resolve()
        elif op == 2:
            query.Selection.intersect(allowed, postings)
        elif op == 3:
            query.Selection.seek(allowed, ranges)
        elif op == 4:
            take = len(allowed) if q.fusion == "sum" else q.k * q.breadth
            first = heapq.nsmallest(take, _prefixes(q.spaces[0], allowed, take))
        elif op == 5:
            ranked = first
            if q.fusion == "sum":
                second = {i: d for d, i in _prefixes(q.spaces[1], allowed, take)}
                ranked = heapq.nsmallest(q.k, ((d + second[i], i) for d, i in first))
            elif q.fusion == "cascade":
                pool = {i for _, i in first}
                ranked = heapq.nsmallest(q.k, _prefixes(q.spaces[1], pool, q.k))
        elif op == 6:
            return tuple((i, d) for d, i in ranked), None if pool is None else tuple(sorted(pool))
    raise ValueError("query did not fetch")


def execute(
    q, host, objective, units, program, *, native=None, epoch=None, target="x86_avx2", trace=False
):
    """Recheck a supplied pack against current facts before dispatching either rail.

    Fetch returns late row handles. Reading text still requires the owner's
    fresh lease. A saved plan or a proof never grants access.
    """
    decision, expected = prepare(q, host, objective, units, epoch=epoch, target=target)
    if program != expected:
        raise ValueError("stale or changed query program")
    commands = expected.commands()
    hits, shortlist = _oracle(q, commands) if native is None else native.query_q15(q, commands)
    rows = decision.rows
    eligible = range(q.selection.count) if rows is None else set(rows)
    if (
        len(hits) != min(q.k, len(eligible))
        or len({i for i, _ in hits}) != len(hits)
        or any(i not in eligible or d < 0 for i, d in hits)
        or tuple(sorted(hits, key=lambda hit: (hit[1], hit[0]))) != hits
    ):
        raise ValueError("invalid ranked handles")
    if q.fusion == "cascade" and (
        shortlist is None
        or len(shortlist) != min(q.k * q.breadth, len(eligible))
        or any(i not in eligible for i in shortlist)
        or any(i not in shortlist for i, _ in hits)
    ):
        raise ValueError("invalid cascade shortlist")
    if trace:
        scans = tuple(s for s in q.scans(rows, shortlist) if s.admitted)
        p = decision.winner
        cost = query.price(q, host, units, p.backend, p.materialize, scans, len(eligible))
        return hits, scans, cost
    return hits

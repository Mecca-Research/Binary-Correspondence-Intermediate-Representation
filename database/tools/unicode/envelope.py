"""SLM-4. Encode only decisions made by the planner. Replay against trusted live inputs."""

from __future__ import annotations

import hashlib
import json
import struct
from dataclasses import asdict, astuple

from bcir.asn1 import unicode_record as wire
from bcir.asn1.codec import Strictness
from unicode import lookup as l


def _pin(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")
    ).digest()


def _inputs(index, request, objective, host, selection):
    spaces = []
    for space, vector in l._resolve(index, request):
        model, revision, dim = space.provider
        item = dict(
            name=space.name,
            model=model,
            revision=revision,
            dimension=dim,
            shard=space.shard_size,
            codes=space.codes_digest,
            query=struct.pack(f">{dim}h", *vector.codes),
        )
        if space.projection_digest is not None:
            item["projection"] = bytes.fromhex(space.projection_digest)
        spaces.append(item)
    catalog = index.snapshot.catalog
    inputs = dict(
        version=1,
        generation=bytes.fromhex(request.generation),
        engine=bytes.fromhex(index.engine_generation),
        catalog=bytes.fromhex(catalog.manifest["fingerprint"]),
        rowIds=_pin(catalog.ids),
        mask=_pin(selection.rows),
        admitted=selection.admitted,
        spaces=spaces,
        terms=list(request.terms),
        k=request.k,
        fusion=request.fusion or "single",
        breadth=request.breadth,
        text=request.want_text,
        objective=objective.name,
        pressures=list(astuple(request.theta)),
        available=sorted(host.available),
        cached=host.kernel_cached,
        pricing=_pin(
            [
                asdict(host.model),
                l.plan.DIMS,
                l.plan._weights(objective.value),
                l.plan.theta_factor(request.theta),
            ]
        ),
    )
    if request.admission is not None:
        # The caller supplies the original receipt again. Live time is always service-owned.
        inputs["receipt"] = _pin(asdict(request.admission))
    return inputs


def _decision(index, request, objective, host):
    plans = l.candidates_for(index, request, objective, host)
    return _describe(index, request, objective, host, plans, l.plan.choose(plans, objective))


def _describe(index, request, objective, host, plans, chosen):
    inputs = _inputs(index, request, objective, host, chosen.selection)
    return dict(
        inputs=inputs,
        address=wire.lookup_address(inputs),
        candidates=[
            dict(backend=p.backend, legal=p.legal, refusals=list(p.refusals), cost=list(p.cost.v))
            for p in plans
        ],
        selected=chosen.backend,
    )


def _outcome(result):
    score_format = ">d" if result.chosen.backend == "q8" else ">Q"
    return dict(
        scans=[
            dict(rows=s.rows, eligible=s.admitted, dimension=s.dim, k=s.k, masked=s.masked)
            for s in result.scans
        ],
        realized=list(result.realized_cost.v),
        matches=[dict(row=i, score=struct.pack(score_format, d)) for i, d in result.matches],
    )


def _finish(index, request, result):
    if result.admission is not None:
        l._current(index, request, result.admission.at)


def record(index, request, objective=l.Objective.EXACTNESS, host=l.Host()):
    """Return (result, canonical DER). Neither text nor credentials go on the wire."""
    decision = _decision(index, request, objective, host)
    result = l.run(index, request, objective, host)
    raw = wire.encode_lookup(decision | _outcome(result))
    _finish(index, request, result)
    return result, raw


def replay(raw, index, request, objective=l.Objective.EXACTNESS, host=l.Host()):
    """The envelope supplies evidence only. Never let its fields select a host or grant."""
    saved = wire.decode_lookup(raw, strictness=Strictness.BER)
    expected = _decision(index, request, objective, host)
    if saved["inputs"] != expected["inputs"] or saved["address"] != expected["address"]:
        raise l.PlanError("lookup input commitment differs")
    for candidate, prior in zip(expected["candidates"], saved["candidates"], strict=True):
        if prior != candidate:
            raise l.PlanError(f"candidate {candidate['backend']} differs")
    if saved["selected"] != expected["selected"]:
        raise l.PlanError("selected backend differs")
    result = l.run(index, request, objective, host)
    if saved != expected | _outcome(result):
        raise l.PlanError("scan, cost or ranking differs")
    _finish(index, request, result)
    return result

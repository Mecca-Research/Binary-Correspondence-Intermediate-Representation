"""A1–A5, R24, pin substitution and live policy for LookupEnvelope."""

from __future__ import annotations

from dataclasses import replace
from unittest.mock import patch

from bcir.asn1 import unicode_record as wire
from bcir.asn1.codec import Strictness
from bcir.asn1.length import decode_length
from bcir.tests import test_asn1_law_parity, test_asn1_unicode, test_c_asn1
from unicode import envelope as e, lookup as l
from unicode.lookup_checks import refuse, require
from unicode.lookup_examples import ALL, example, protected


def _swap(raw):
    # Exchange two valid adjacent components while preserving all lengths.
    _, first = decode_length(raw, 1)
    size, start = decode_length(raw, first + 1)
    second = start + size.value
    size, start = decode_length(raw, second + 1)
    stop = start + size.value
    return raw[:first] + raw[second:stop] + raw[first:second] + raw[stop:]


def envelope(directory):
    import source_checks

    test_asn1_law_parity.test_unicode_r24_fixture_matches_the_installed_schema()
    parsed = test_asn1_unicode.compiled()
    # Additive root on the UC-8 arc. Pre-existing record octets survive.
    old = test_asn1_unicode.FIXTURE.read_bytes()
    require(
        parsed.encode(wire.ROOT, parsed.decode(wire.ROOT, old)) == old, "lost UC-8a compatibility"
    )
    index, query = example(11, 3, 4, "cascade")
    host = l.Host(ALL, True)
    query = replace(query, k=2, theta=l.Theta.hot())
    result, raw = e.record(index, query, host=host)
    value = wire.decode_lookup(raw)
    require(parsed.decode(wire.LOOKUP_ROOT, raw) == value, "typed reader")
    require(
        parsed.encode(wire.LOOKUP_ROOT, value) == wire.encode_lookup(value) == raw, "DER identity"
    )
    require(value["address"] == wire.lookup_address(value["inputs"]), "wrong address")
    require(
        len(value["candidates"]) == 4 and all(len(p["cost"]) == 12 for p in value["candidates"]),
        "planner lost axes",
    )
    require(any(p["refusals"] and not p["legal"] for p in value["candidates"]), "lost refusals")
    foreign = test_asn1_unicode.indefinite(raw)
    refuse(wire.decode_lookup, foreign)
    normalized = wire.encode_lookup(wire.decode_lookup(foreign, strictness=Strictness.BER))
    require(
        normalized == raw and e.replay(foreign, index, query, host=host) == result,
        "BER normalization or replay",
    )
    for malformed in (_swap(raw), raw[:-1], raw + b"\0", bytes(wire.MAX_BYTES + 1)):
        refuse(wire.decode_lookup, malformed, strictness=Strictness.BER)
    if test_c_asn1._compiler():
        exe = test_c_asn1._build(str(directory))
        for data in (raw, foreign, raw[:-1], raw + b"\0", _swap(raw)):
            test_c_asn1._compare(exe, str(directory), data, "lookup")
    for i in range(4):
        changed = wire.decode_lookup(raw)
        p = changed["candidates"][i]
        p["legal"] = not p["legal"]
        try:
            e.replay(wire.encode_lookup(changed), index, query, host=host)
        except l.PlanError as error:
            require(p["backend"] in str(error), "replay must identify candidate")
        else:
            raise ValueError("forged verdict")
    for field in (
        "cost",
        "refusals",
        "selected",
        "score",
        "scan",
        "realized",
        "address",
        "generation",
        "mask",
        "codes",
    ):
        changed = wire.decode_lookup(raw)
        if field == "cost":
            changed["candidates"][0]["cost"][11] += 1
        elif field == "refusals":
            changed["candidates"][0]["refusals"].append("fake")
        elif field == "selected":
            changed["selected"] = "fake"
        elif field == "score":
            changed["matches"][0]["score"] = b"\xff" * 8
        elif field == "scan":
            changed["scans"][0]["eligible"] += 1
        elif field == "realized":
            changed["realized"][0] += 1
        elif field == "address":
            changed["address"] = bytes(32)
        else:
            inputs = changed["inputs"]
            if field == "codes":
                inputs["spaces"][0]["codes"] = bytes(32)
            else:
                inputs[field] = bytes(32)
            changed["address"] = wire.lookup_address(inputs)
        refuse(e.replay, wire.MODULE.encode(wire.LOOKUP_ROOT, changed), index, query, host=host)
    # Force a change outside the winning rows. Checking the winner alone would miss it.
    a, b = index.spaces
    other = replace(a, packed=a.packed[:-2] + b"\x01\x01")
    for idx, req, h in (
        (replace(index, spaces=(other, b)), query, host),
        (index, replace(query, breadth=4), host),
        (index, replace(query, q=query.q[::-1]), host),
        (index, query, replace(host, kernel_cached=False)),
        (index, query, replace(host, model=replace(host.model, ns_per_kmac_reference=1))),
    ):
        with patch.object(l, "run", side_effect=AssertionError("unverified plan executed")):
            refuse(e.replay, raw, idx, req, host=h)
    for fusion, backend, objective in (
        ("sum", "both", l.Objective.EXACTNESS),
        (None, "q8", l.Objective.LATENCY),
    ):
        idx, q = example(8, 64, 4, fusion)
        h = l.Host(frozenset({backend}), True)
        r, der = e.record(idx, q, objective, h)
        require(
            e.replay(der, idx, q, objective, h) == r and r.chosen.backend == backend,
            "backend replay",
        )
    first, req, head = protected(directory / "one")
    second, fresh, _ = protected(directory / "two")
    req = replace(req, want_text=True)
    r, cert = e.record(first, req)
    replayed = e.replay(cert, second, replace(fresh, want_text=True))
    require(
        r.matches == replayed.matches and r.records == replayed.records and r.records,
        "second directory",
    )
    require(e.record(second, replace(fresh, want_text=True))[1] == cert, "host path leaked")
    first.authority.registry.apply([dict(source_checks.SAVE, op="revoke", at=10)], base=head)
    refuse(e.replay, cert, first, req)
    print("SLM-4 typed replay passed for two roots, four candidates, DER, BER and live revocation")

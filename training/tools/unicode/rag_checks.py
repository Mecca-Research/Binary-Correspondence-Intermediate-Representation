"""Offline registry-backed fixtures shared with the transfer study."""

from __future__ import annotations

from dataclasses import replace

from db import sources
from unicode import lookup, offline_rag as rag
from unicode.lookup_checks import refuse, require

KINDS = ("file", "download", "link")


def ingest(registry, captures, at, generation, *, first=True, publish=rag.publish):
    events = []
    if first:
        events.append(dict(op="policy", org="team", purposes=["retrieve"], at=at))
    payloads = {}
    for c in captures:
        base = dict(org="team", at=at, source=c.source)
        if first:
            events.extend(
                [
                    dict(
                        base,
                        op="register",
                        kind=c.source,
                        locator=f"https://example.invalid/{c.source}"
                        if c.source == "link"
                        else f"offline/{c.source}." + ("tsv" if publish is rag.publish else "txt"),
                        refresh_after=30,
                        retain_for=60,
                    ),
                    dict(base, op="save"),
                    dict(base, op="grant", user="sam", purposes=["retrieve"]),
                ]
            )
        events.append(
            dict(
                base,
                op="capture",
                object=c.object,
                payload=c.source,
                provenance="local-fixture",
                license="fixture",
            )
        )
        payloads[c.source] = c.raw
    head = registry.apply(events, base=registry.current(), payloads=payloads)
    events = []
    for c in captures:
        item = dict(org="team", source=c.source, object=c.object)
        rev = registry.describe(**item)["revision"]
        events.append(dict(item, op="validate", revision=rev, at=at))
    registry.apply(events, base=head)
    return publish(registry, "team", captures, at, generation)


def reader(registry, published, clock, user="sam"):
    return rag.Reader(published, lookup.Authority(registry, "team", user, "retrieve", clock))


def check(directory):
    from slm.record_profile import GENERATION

    reg = sources.Registry(directory)
    caps = tuple(
        rag.Capture(kind, "v", data.encode())
        for kind, data in zip(
            KINDS,
            (
                "Z\tregion\tWest\r\nA\tport\tCafé\r\n",
                "Δέλτα\tλιμάνι\tΠειραιάς\n",
                "A\tregion\tSouth\n",
            ),
            strict=True,
        )
    )
    now = [1]
    pub = ingest(reg, caps, 1, GENERATION)
    refuse(rag.publish, reg, "team", caps, 1, "0" * 64)
    service = reader(reg, pub, lambda: now[0])
    auth = service.index.authority

    def bad_choice(pair, choices):
        return next(i for i, fact in choices.items() if fact.pair != pair)

    bad = rag.Reader(pub, auth, propose=bad_choice)
    require(bad.ask("A", "port").status == "unsupported", "accepted an unsupported model row")
    outside = rag.Reader(pub, auth, propose=lambda pair, choices: -1)
    refuse(outside.ask, "A", "port")
    denied_reader = rag.Reader(pub, replace(auth, user="other"), propose=bad_choice)
    require(denied_reader.ask("A", "port").value is None, "empty ranking reached proposer")
    for mode in rag.MODES:
        for source, s, r, value in (
            (0, "a", "port", "Café"),
            (1, "Δε\u0301λτα", "λιμάνι", "Πειραιάς"),
            (2, "A", "region", "South"),
        ):
            reply = service.ask(s, r, mode=mode)
            c = reply.citation
            require(reply.value == value and c.source == KINDS[source], "wrong fact")
            require(caps[source].raw[c.begin : c.end] == value.encode(), "not a UTF-8 byte span")
    for s, r in (("port", "a"), ("Z", "port"), ("A", "missing")):
        require(service.ask(s, r).value is None, "unsupported release")
    denied = reader(reg, pub, lambda: 1, "other")
    require(denied.ask("A", "port").citation is None, "denial")
    refuse(rag.publish, reg, "team", [replace(caps[0], raw=b"A\tport\tx")], 1, GENERATION)
    pair = ("a", "port")
    req, result, raw = service._retrieve(pair, "hybrid", 2)
    i = result.matches[0][0]
    refuse(service._deliver, pair, req, raw, -1)
    refuse(service._deliver, pair, req, raw[:-1], i)
    wrong = result.matches[1][0]
    rejected = service._deliver(pair, req, raw, wrong)
    require(rejected.status == "unsupported" and rejected.value is None, "wrong proposal")
    changed = (replace(caps[0], raw=b"A\tport\tEast\n"), *caps[1:])
    pub2 = ingest(reg, changed, 2, GENERATION, first=False)
    now[0] = 2
    refuse(service._deliver, pair, req, raw, i)
    require(service.ask(*pair).value is None, "superseded index")
    new = reader(reg, pub2, lambda: now[0])
    require(new.ask(*pair).value == "East", "updated fact")
    conflict = (*changed[:2], replace(caps[2], raw=b"A\tport\tother\n"))
    pub3 = ingest(reg, conflict, 3, GENERATION, first=False)
    now[0] = 3
    latest = reader(reg, pub3, lambda: now[0])
    require(latest.ask(*pair, k=1).status == "conflict", "hidden conflict")
    req, result, raw = latest._retrieve(pair, "hybrid", 2)
    reg.apply([dict(op="revoke", source="file", org="team", at=3)], base=reg.current())
    refuse(latest._deliver, pair, req, raw, result.matches[0][0])
    require(latest.ask(*pair).value == "other", "revoked row affected result")
    now[0] = 33
    require(latest.ask(*pair).value is None, "freshness boundary")

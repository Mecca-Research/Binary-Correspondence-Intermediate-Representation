"""Natural document retrieval and policy witnesses. All locations are inert."""

from __future__ import annotations

from dataclasses import replace

from bcir.hosted.training.unicode_profiles import GREEK
from db import sources
from unicode import documents as docs, lookup, offline_rag as rag
from unicode.lookup_checks import refuse, require
from unicode.rag_checks import KINDS, ingest


def sample(epoch):
    """Two versions of a local notice, a download and a saved page."""
    hour, door, fare = (("09:30", "blue", "€12"), ("10:45", "green", "€15"))[epoch]
    texts = (
        f"# Visitor notes\r\nThe Café Atlas library opens at {hour}. Reading cards are free.\r\n\r\n"
        "The north Aurora ferry departs from quay seven. The Harbor Point office closes at noon.\r\n"
        "The morning coach leaves from Cedar Square.\r\n",
        f"Δελτίο επισκεπτών\n\nΤο πλοίο Δέλτα αναχωρεί στις {hour}. Το εισιτήριο έχει κόστος {fare}.\n\n"
        "Η βόρεια γραμμή Ορίζων αναχωρεί στις 09:15. The Point Harbor office closes at five.\n",
        f"Harbour bulletin\n\nThe south Aurora ferry leaves from pier three. Use the {door} door for\r\nAtlas returns. "
        "Η νότια γραμμή Ορίζων αναχωρεί στις 18:20. Reading cards are free.\n",
    )
    return tuple(
        rag.Capture(kind, f"notice-{i}", text.encode())
        for i, (kind, text) in enumerate(zip(KINDS, texts, strict=True))
    )


def service(reg, pub, clock, user="sam"):
    return docs.Reader(pub, lookup.Authority(reg, "team", user, "retrieve", clock))


def check(directory):
    now = [1]
    reg = sources.Registry(directory)
    caps = sample(0)
    pub = ingest(reg, caps, 1, GREEK.generation, publish=docs.publish)
    reader = service(reg, pub, lambda: now[0])
    refuse(rag.Reader, pub, reader.index.authority)
    refuse(docs.publish, reg, "team", caps, 1, "0" * 64)
    refuse(docs.publish, reg, "team", [replace(caps[0], raw=b"wrong bytes")], 1, GREEK.generation)
    for raw in (b"", b"x\xff", b"no\x00text", b"a" * (docs.MAX_PASSAGE + 1)):
        refuse(list, docs._passages(replace(caps[0], raw=raw), "r", rag.digest(raw)))
    for question in ("", "the", 'a "broken phrase', '""', "q" * 513):
        refuse(reader.ask, question)
    refuse(reader.ask, "atlas", qualifier="")
    refuse(reader.ask, "atlas", mode="structured")
    for i, passage in enumerate(pub[0].facts):
        c = passage.citation
        raw = next(cap.raw for cap in caps if cap.source == c.source)
        require(
            raw[c.begin : c.end] == passage.text.encode() and rag.digest(raw) == c.sha256,
            f"wrong passage span {i}",
        )
    for question in ("Aurora ferry", "γραμμή Ορίζων", "harbor point office"):
        answer = reader.ask(question, k=1)
        require(
            answer.status == "ambiguous" and answer.value is None and answer.citation is None,
            "ambiguity below k",
        )
    for q, qualifier, expected in (
        (
            "When does the Cafe\u0301 Atlas library open?",
            None,
            "The Café Atlas library opens at 09:30.",
        ),
        ("Πότε φεύγει το πλοίο Δε\u0301λτα;", None, "Το πλοίο Δέλτα αναχωρεί στις 09:30."),
        ("Aurora ferry", "south", "The south Aurora ferry leaves from pier three."),
        ('"Point Harbor" office', None, "The Point Harbor office closes at five."),
        ("reading cards", None, "Reading cards are free."),
        ("door Atlas returns", None, "Use the blue door for\r\nAtlas returns."),
    ):
        require(reader.ask(q, qualifier=qualifier, k=10).value == expected, "wrong excerpt: " + q)
    for q in (
        "Café Atlas hospital",
        "Αtlas library",
        "Atlas 漢",
        "not free cards",
        "missing",
        '"Harbor office Point"',
    ):
        require(reader.ask(q).status == "abstain", "released near match: " + q)
    denied = service(reg, pub, lambda: 1, "other")
    require(denied.ask("Aurora ferry", k=1).status == "abstain", "disclosed hidden alternatives")
    query = docs.Query.parse("Aurora ferry", None)
    req, _, der = reader._retrieve(query, "hybrid", 1)
    refuse(reader._deliver, query, req, der[:-1])
    reg.apply([dict(op="revoke", source="link", org="team", at=1)], base=reg.current())
    refuse(reader._deliver, query, req, der)
    require(
        reader.ask("Aurora ferry", k=10).value == "The north Aurora ferry departs from quay seven.",
        "hidden evidence affected ambiguity",
    )
    req, _, der = reader._retrieve(query, "hybrid", 1)
    now[0] = 2
    newer = ingest(reg, sample(1)[:2], 2, GREEK.generation, publish=docs.publish, first=False)
    refuse(reader._deliver, query, req, der)
    require(reader.ask("Atlas library").value is None, "old revision")
    current = service(reg, newer, lambda: now[0])
    require(
        current.ask("Atlas library", k=10).value == "The Café Atlas library opens at 10:45.",
        "new revision",
    )
    req, _, der = current._retrieve(query, "hybrid", 1)
    now[0] = 32
    refuse(current._deliver, query, req, der)
    require(current.ask("Atlas library").status == "abstain", "stale release")


def check_notices(directory, generation, sample, questions):
    """Exercise supported, ambiguous and denied questions against raw captures."""
    reg = sources.Registry(directory)
    now = [1]
    for epoch in (0, 1):
        now[0] = epoch + 1
        caps = sample(epoch)
        pub = ingest(reg, caps, now[0], generation, publish=docs.publish, first=epoch == 0)
        reader = service(reg, pub, lambda: now[0])
        for query, qualifier, source, anchor in questions:
            result = reader.ask(query, qualifier=qualifier, k=1 if anchor == "ambiguous" else 3)
            if source is None:
                require(
                    result.status == anchor and result.value is None and result.citation is None,
                    "unsafe notice release",
                )
                continue
            c = result.citation
            cap = caps[source]
            require(cap.raw.count(anchor.encode()) == 1, "non-unique notice anchor")
            require(
                result.status == "passage"
                and c is not None
                and c.source == cap.source
                and c.sha256 == rag.digest(cap.raw)
                and cap.raw[c.begin : c.end] == result.value.encode()
                and anchor in result.value,
                "notice source citation",
            )
        other = service(reg, pub, lambda: now[0], "other")
        for query in (questions[4][0], questions[0][0]):
            denied = other.ask(query)
            require(
                denied.status == "abstain" and denied.value is None and denied.citation is None,
                "hidden timetable",
            )

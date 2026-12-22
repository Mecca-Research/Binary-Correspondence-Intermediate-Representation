"""Executable source lifecycle examples shared by the focused and full database gates."""

from __future__ import annotations

import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from db import engine, retrieval

TRACKER = engine.REPO_ROOT / "docs/BCIR_UNICODE_DATABASE_SLM_ROADMAP.md"


def next_slice(text: str) -> str:
    start = "### Database delivery tracker"
    if text.count(start) != 1:
        raise ValueError("expected one database delivery tracker")
    section = text.split(start)[1].split("\n#")[0]
    lines = [line for line in section.splitlines() if line.startswith("|")]
    if lines[:2] != ["| Slice | State | Evidence or exit test |", "|---|---|---|"]:
        raise ValueError("missing tracker header")
    names, states = [], []
    for line in lines[2:]:
        left, name, state, proof, right = map(str.strip, line.split("|"))
        if left or right or not name or name in names or not proof:
            raise ValueError("missing or duplicate slice, or missing evidence")
        names.append(name)
        states.append(state)
    if not names or names[0] != "Data foundation extension" or states[0] != "complete":
        raise ValueError("missing completed foundation")
    frontier = states.index("next")
    if states != ["complete"] * frontier + ["next"] + ["queued"] * (len(states) - frontier - 1):
        raise ValueError("expected completed builds, one next slice, then the queue")
    return names[frontier]


def refuses(report, group, call, *args, **kwargs):
    try:
        call(*args, **kwargs)
    except (ValueError, OSError):
        report.require(True, group)
        return
    report.require(False, f"{group}: accepted invalid input to {call.__name__}")


def tracker(report):
    text = TRACKER.read_text(encoding="utf-8")
    successor = next_slice(text)
    for replacement in ("queued", "complete", "Next"):
        refuses(
            report, "source-tracker", next_slice, text.replace("| next |", f"| {replacement} |")
        )
    refuses(report, "source-tracker", next_slice, text.replace("| complete |", "| next |", 1))
    refuses(report, "source-tracker", next_slice, text.replace("| next |", "| next | extra |", 1))
    if "| queued |" in text:
        refuses(report, "source-tracker", next_slice, text.replace("| queued |", "| next |", 1))
    report.note(f"next database slice: {successor}")


ITEM = dict(org="team", source="guide", object="chapter")
READER = dict(org="team", user="sam", purpose="retrieve", at=10)
QUERY = dict(READER, **{k: ITEM[k] for k in ("source", "object")})
PAYLOAD = b"\x00caf\xc3\xa9\r\n"
REGISTER = dict(
    op="register",
    at=1,
    org="team",
    source="guide",
    kind="link",
    locator="https://example.invalid/guide",
    refresh_after=10,
    retain_for=20,
)
SAVE = dict(op="save", org="team", source="guide", at=2)
CAPTURE = dict(ITEM, op="capture", at=3, payload="page", provenance="edition-1", license="fixture")
POLICY = dict(org="team", op="policy", at=4, purposes=["retrieve", "train"])
GRANT = dict(
    org="team", op="grant", source="guide", at=5, user="sam", purposes=["retrieve", "train"]
)
FIRST = [REGISTER, SAVE, CAPTURE, POLICY, GRANT]


def initial(registry):
    head = registry.apply(FIRST, base=None, payloads={"page": PAYLOAD})
    revision = registry.describe(**ITEM)["revision"]
    return head, dict(ITEM, revision=revision)


def fixture():
    rows = [{"id": "A", "text": "one"}, {"id": "B", "text": "two"}]
    return SimpleNamespace(
        manifest={"fixture": 1},
        ids=["A", "B"],
        rows_total=2,
        fetch=lambda indices: {i: rows[i] for i in indices},
    )


def publish(registry, catalog, keys):
    head, target = initial(registry)
    events = [dict(target, op="validate", at=6), dict(target, op="index", keys=keys, at=7)]
    return registry.apply(events, base=head, catalog=catalog), target


def lifecycle(report):
    from db import sources

    with tempfile.TemporaryDirectory() as work:
        reg = sources.Registry(Path(work))
        head = reg.apply([REGISTER], base=None)
        refuses(
            report, "source-lifecycle", reg.apply, [CAPTURE], base=head, payloads={"page": PAYLOAD}
        )
        report.require(reg.current() == head, "source-lifecycle: unsaved capture moved CURRENT")
        head = reg.apply(FIRST[1:], base=head, payloads={"page": PAYLOAD})
        before = reg.describe(**ITEM)
        target = dict(ITEM, revision=before["revision"])
        report.require(
            reg.decide(**QUERY)["reason"] == "unvalidated", "source-lifecycle: trusted raw capture"
        )
        for op in ("index", "approve"):
            extra = {"keys": ["A"]} if op == "index" else {}
            refuses(
                report,
                "source-lifecycle",
                reg.apply,
                [dict(target, op=op, at=6, **extra)],
                base=head,
                catalog=fixture(),
            )
        head = reg.apply([dict(target, op="validate", at=6)], base=head)
        report.require(
            reg.decide(**QUERY)["reason"] == "unindexed", "source-lifecycle: unindexed retrieval"
        )
        head = reg.apply([dict(target, op="approve", at=7)], base=head)
        train = dict(QUERY, purpose="train")
        report.require(
            reg.decide(**train)["allowed"], "source-lifecycle: explicit approval ignored"
        )
        for at, reason in ((13, "stale"), (23, "expired")):
            report.require(
                reg.decide(**dict(train, at=at))["reason"] == reason,
                f"source-lifecycle: missing {reason}",
            )
        head = reg.apply([dict(CAPTURE, at=14)], base=head, payloads={"page": PAYLOAD})
        report.require(
            reg.decide(**dict(train, at=14))["allowed"],
            "source-lifecycle: same refresh lost approval",
        )
        head = reg.apply([dict(CAPTURE, at=15)], base=head, payloads={"page": PAYLOAD + b"!"})
        after = reg.describe(**ITEM)
        report.require(
            all(before[k] == after[k] for k in ("source_id", "object_id"))
            and after["previous"] == before["revision"] != after["revision"]
            and before["sha256"] != after["sha256"],
            "source-lifecycle: wrong identity on change",
        )
        refuses(
            report, "source-lifecycle", reg.apply, [dict(target, op="approve", at=16)], base=head
        )
        head = reg.apply([dict(ITEM, revision=after["revision"], op="validate", at=16)], base=head)
        for q, reason in ((train, "unapproved"), (QUERY, "unindexed")):
            report.require(
                reg.decide(**dict(q, at=16))["reason"] == reason,
                "source-lifecycle: inherited authority",
            )
        head = reg.apply(
            [dict(CAPTURE, at=17, provenance="edition-2")],
            base=head,
            payloads={"page": PAYLOAD + b"!"},
        )
        report.require(
            reg.describe(**ITEM)["revision"] != after["revision"],
            "source-lifecycle: provenance ignored",
        )
        last = reg.describe(**ITEM)["revision"]
        reg.apply(
            [dict(CAPTURE, at=37, provenance="edition-2")],
            base=head,
            payloads={"page": PAYLOAD + b"!"},
        )
        report.require(
            reg.describe(**ITEM)["revision"] != last, "source-lifecycle: expired approval revived"
        )


def policy(report):
    from db import sources

    with tempfile.TemporaryDirectory() as work:
        reg = sources.Registry(Path(work))
        cat = fixture()
        head, target = publish(reg, cat, ["A"])
        receipt = reg.decide(**QUERY)
        train = dict(QUERY, purpose="train")
        report.require(
            receipt["allowed"] and reg.replay(receipt), "source-policy: retrieval refused"
        )
        report.require(not reg.decide(**train)["allowed"], "source-policy: implicit training")
        for q in (dict(QUERY, org="other"), dict(QUERY, user="other"), dict(QUERY, source="other")):
            report.require(
                not reg.decide(**q)["allowed"], "source-policy: foreign request admitted"
            )
        head = reg.apply(
            [dict(target, op="approve", at=10), dict(POLICY, at=10, purposes=["retrieve"])],
            base=head,
        )
        report.require(not reg.decide(**train)["allowed"], "source-policy: grant overrode policy")
        head = reg.apply([dict(POLICY, at=10), dict(GRANT, at=10, purposes=["train"])], base=head)
        report.require(
            not reg.decide(**QUERY)["allowed"] and reg.decide(**train)["allowed"],
            "source-policy: independent grants ignored",
        )
        check = dict(ITEM, user="sam", at=10, revision=target["revision"], generation=head)
        report.require(
            reg.check_bytes(PAYLOAD, **check), "source-policy: approved training bytes refused"
        )
        refuses(report, "source-policy", reg.check_bytes, PAYLOAD.replace(b"\r\n", b"\n"), **check)
        refuses(report, "source-policy", reg.check_bytes, PAYLOAD, **dict(check, revision="0" * 64))
        head = reg.apply([dict(target, op="withdraw", at=10)], base=head)
        refuses(report, "source-policy", reg.check_bytes, PAYLOAD, **check)
        refuses(report, "source-policy", reg.check_bytes, PAYLOAD, **dict(check, generation=head))
        head = reg.apply([dict(GRANT, at=10, purposes=[])], base=head)
        report.require(not reg.decide(**QUERY)["allowed"], "source-policy: empty grant admitted")
        head = reg.apply([dict(GRANT, at=10), dict(SAVE, op="revoke", at=10)], base=head)
        report.require(
            reg.replay(receipt) and not reg.decide(**QUERY)["allowed"],
            "source-policy: historical permission revived",
        )
        refuses(report, "source-policy", reg.apply, [dict(GRANT, at=10)], base=head)
        for change in (
            dict(allowed=1),
            dict(generation="../"),
            dict(user="other"),
            dict(generation=head),
            dict(revision="0" * 64),
            dict(extra=3),
        ):
            refuses(report, "source-policy", reg.replay, dict(receipt, **change))


def storage(report):
    from db import sources

    with tempfile.TemporaryDirectory() as work:
        reg = sources.Registry(Path(work) / "left")
        head, target = initial(reg)
        other = sources.Registry(Path(work) / "right")
        again = other.apply(
            [dict(reversed(list(e.items()))) for e in FIRST], base=None, payloads={"page": PAYLOAD}
        )
        report.require(
            head == again and reg.verify()["events"] == 5, "source-storage: non-reproducible log"
        )
        path = reg.root / head / "events.json"
        raw = path.read_bytes()
        report.require(
            PAYLOAD not in raw and b'"payload"' not in raw, "source-storage: retained payload"
        )
        report.require(
            head == "74f74a7005ddb690b221f69701955e8b8c84c1edf3f9237778b7ae49697fdf53",
            "source-storage: generation drift",
        )
        report.note(f"source fixture generation: {head}")
        for bad in (
            [],
            [dict(POLICY, at=0)],
            [dict(POLICY, at=True)],
            [dict(POLICY, at=6, purposes=["write"])],
            [dict(REGISTER, at=6)],
            [dict(SAVE, at=6, op="other")],
            [dict(CAPTURE, at=6, sha256="0" * 64)],
            [dict(CAPTURE, at=6, payload="/missing")],
            [dict(GRANT, at=6, user="")],
            [dict(target, op="validate", at=6), dict(target, op="index", at=7, keys=["unknown"])],
        ):
            refuses(
                report,
                "source-storage",
                reg.apply,
                bad,
                base=head,
                catalog=fixture(),
                payloads={"page": PAYLOAD},
            )
        refuses(report, "source-storage", reg.apply, [dict(GRANT, at=6)], base=None)
        refuses(report, "source-storage", reg.decide, **dict(QUERY, at=4))
        refuses(report, "source-storage", sources.parse_json, b'{"at":1,"at":2}')
        report.require(
            reg.current() == head and reg.decide(**QUERY)["reason"] == "unvalidated",
            "source-storage: partial batch published",
        )
        event = [dict(target, op="validate", at=6)]
        with patch.object(
            engine.load("generations"), "_point_at", side_effect=OSError("interrupted")
        ):
            refuses(report, "source-storage", reg.apply, event, base=head)
        report.require(reg.current() == head, "source-storage: interrupted update changed pointer")
        updated = reg.apply(event, base=head)
        report.require(
            updated != head and reg.verify(head)["events"] == 5, "source-storage: lost history"
        )
        refuses(report, "source-storage", reg.apply, event, base=head)
        path.write_bytes(raw.replace(b"edition-1", b"edition-2"))
        refuses(report, "source-storage", reg.verify, head)
        (reg.root / "CURRENT").write_bytes(b"../\n")
        refuses(report, "source-storage", reg.verify)
        (reg.root / "CURRENT").unlink()
        refuses(report, "source-storage", reg.apply, [REGISTER], base=None)
        all_sources = [dict(REGISTER, source=kind, kind=kind) for kind in sources.KINDS]
        third = sources.Registry(Path(work) / "third")
        third.apply(all_sources, base=None)
        report.require(third.verify()["sources"] == 6, "source-storage: source classes missing")


def scope(report, catalog=None):
    from db import sources

    with tempfile.TemporaryDirectory() as work:
        reg = sources.Registry(Path(work))
        real = catalog is not None
        cat = catalog if real else fixture()
        if real:
            code = set(retrieval.eligible(cat, ["kind=code"]).rows)
            first = min(code)
            second = next(i for i in range(cat.rows_total) if i not in code)
            rest = next(i for i in code if i != first)
            keys = [cat.ids[first], cat.ids[second]]
            terms = ["kind=code"]
        else:
            first, rest = 0, 1
            keys = ["A"]
            terms = []
        head, target = publish(reg, cat, keys)
        if not real:
            for bad_keys in ([], ["A", "A"], ["C"]):
                refuses(
                    report,
                    "source-scope",
                    reg.apply,
                    [dict(target, op="index", keys=bad_keys, at=7)],
                    base=head,
                    catalog=cat,
                )
            second_item = dict(CAPTURE, object="different", at=7)
            head = reg.apply([second_item], base=head, payloads={"page": PAYLOAD})
            other = dict(ITEM, object="different")
            revision = reg.describe(**other)["revision"]
            refuses(
                report,
                "source-scope",
                reg.apply,
                [
                    dict(other, op="validate", at=7, revision=revision),
                    dict(other, op="index", at=7, revision=revision, keys=keys),
                ],
                base=head,
                catalog=cat,
            )
        admission = reg.admit(cat, terms, **READER)
        report.require(admission.rows == (first,), "source-scope: wrong predicate intersection")
        report.require(
            reg.fetch(cat, admission, [first], at=10) == retrieval.records(cat, [first]),
            "source-scope: wrong row",
        )
        for change in (dict(user="other"), dict(org="other"), dict(purpose="train"), dict(at=13)):
            report.require(
                reg.admit(cat, **dict(READER, **change)).rows == (),
                "source-scope: empty mask became unrestricted",
            )
        refuses(report, "source-scope", reg.fetch, cat, admission, [rest], at=10)
        refuses(report, "source-scope", reg.fetch, cat, admission, [first], at=13)
        if real:
            refuses(report, "source-scope", reg.fetch, cat, admission, [second], at=10)
        else:
            cat.manifest["fixture"] = 2
            report.require(
                reg.admit(cat, **READER).rows == (), "source-scope: reused key in another catalog"
            )
            refuses(report, "source-scope", reg.fetch, cat, admission, [first], at=10)
            cat.manifest["fixture"] = 1
            cat.fetch([first])[first]["text"] = "changed"
            refuses(report, "source-scope", reg.fetch, cat, admission, [first], at=10)
            cat = fixture()
        reg.apply([dict(GRANT, at=11, purposes=[])], base=head)
        refuses(report, "source-scope", reg.fetch, cat, admission, [first], at=11)
        report.require(
            reg.admit(cat, **dict(READER, at=11)).rows == (), "source-scope: revoked row leaked"
        )


def cli(report):
    import contextlib
    import io
    import json

    import source_registry

    with tempfile.TemporaryDirectory() as work:

        def run(expected, *args):
            output = io.StringIO()
            errors = io.StringIO()
            with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
                code = source_registry.main(["--root", work, *map(str, args)])
            report.require(
                code == expected, f"source-cli: {args[0]} returned {code}, {errors.getvalue()}"
            )
            return json.loads(output.getvalue()) if output.getvalue() else {}

        events = Path(work) / "events.json"
        payload = Path(work) / "input.bin"
        payload.write_bytes(PAYLOAD)
        events.write_text(json.dumps(FIRST), encoding="utf-8", newline="\n")
        run(1, "apply", events, "--base", "new")
        result = run(0, "apply", events, "--base", "new", "--payload", f"page={payload}")
        report.require(result == run(0, "verify"), "source-cli: verification disagrees")
        item = ["--org", "team", "--source", "guide", "--object", "chapter"]
        data = run(0, "describe", *item)
        report.require(
            data["sha256"] == "6422002873dae147cfceb88431463911809389c40d54f5c1c2e44a74bd40bf15",
            "source-cli: transformed payload",
        )
        request = ["decide", *item, "--user", "sam", "--purpose", "train", "--at", "10"]
        receipt = run(3, *request)
        target = dict(ITEM, revision=data["revision"])
        events.write_text(
            json.dumps([dict(target, op=op, at=6) for op in ("validate", "approve")]),
            encoding="utf-8",
            newline="\n",
        )
        run(0, "apply", events, "--base", result["generation"])
        report.require(run(0, *request)["allowed"], "source-cli: authorization missing")
        events.write_text(json.dumps(receipt), encoding="utf-8", newline="\n")
        report.require(
            run(0, "replay", events) == {"historical_match": True}, "source-cli: replay failed"
        )

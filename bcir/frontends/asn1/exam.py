"""asn1c's own compiler tests as an exam of the front end (IF-1).

asn1c keeps a directory of small module sets for its compiler, and the end of a file's name says what its authors expect of
it: `OK` that it is read, `SW` that it is read with a warning, `SE` that it has no meaning, and `NP` that it is no notation.
The files are BSD-2-Clause and stay where they are, in the checkout that the comparator harness builds asn1c from
(`tools/compare/pins.json`). Here is `EXAM.json`: the digest of them, what this front end says of each that it refuses, and
beside each verdict that is not asn1c's the clause that decides it. So a refusal for another reason is a finding, as another
verdict is, and as one that asn1c's authors do not share and nobody has looked at.
"""

from __future__ import annotations

import hashlib
import json
import os
import re

from .corpus import CORPUS_DIR, CorpusError

EXAM = "EXAM.json"
EXAM_SCHEMA = "bcir.asn1.corpus.exam/1"
#: The most octets of one file that are read: the longest has some tens of thousands.
_MOST = 1 << 20
_NOT_READ = re.compile(r"-(SE|NP)\.asn1", re.ASCII)


def is_to_be_read(name: str) -> bool:
    """Whether asn1c's authors expect that a compiler reads the file. One whose name does not say is a case of something that
    asn1c reads."""
    return _NOT_READ.search(name) is None


def refusal(text: str, name: str) -> str | None:
    """What the front end says of the modules of `text`, one set, where it refuses them. Another error than its own is a
    crash, which is said too (L1)."""
    from .lexer import Asn1SyntaxError
    from .lower import Asn1SemanticError, lower_modules
    from .parser import parse_modules

    try:
        lower_modules({node.name: node for node in parse_modules(text, name)})
    except (Asn1SyntaxError, Asn1SemanticError) as exc:
        return str(exc).removeprefix(f"{name}:")
    except Exception as exc:  # noqa: BLE001 -- a finding of its own, and the rest are asked all the same
        return f"crash: {type(exc).__name__}: {exc}"
    return None


def sit(directory: str) -> dict:
    """The exam, sat: how many files there are, the digest of them all, what is said of each that is refused, and the names
    of those on which asn1c's authors say otherwise."""
    names = sorted(name for name in os.listdir(directory) if name.endswith(".asn1"))
    if not names:
        raise CorpusError(f"{directory} has no .asn1 file")
    digest, refused = hashlib.sha256(), {}
    for name in names:
        with open(os.path.join(directory, name), "rb") as fh:
            data = fh.read(_MOST + 1)
        if len(data) > _MOST:
            raise CorpusError(f"{name} has more than {_MOST} octets")
        digest.update(f"{hashlib.sha256(data).hexdigest()} {name}\n".encode())
        said = refusal(data.decode("utf-8-sig", "replace"), name)
        if said is not None:
            refused[name] = said
    apart = [name for name in names if (name in refused) == is_to_be_read(name)]
    return {"files": len(names), "sha256": digest.hexdigest(), "refused": refused, "apart": apart}


def load_exam(root: str = CORPUS_DIR) -> dict:
    with open(os.path.join(root, EXAM), encoding="utf-8") as fh:
        record = json.load(fh)
    if record.get("schema") != EXAM_SCHEMA:
        raise CorpusError(f"{EXAM}: schema {record.get('schema')!r}, not {EXAM_SCHEMA!r}")
    return record


def recorded(sat: dict, record: dict) -> dict:
    """`record` made again of the exam as it was `sat`, with the clauses that it has. A verdict that is newly apart from
    asn1c's has none, and is a finding until someone has written it."""
    clauses = {name: record["apart"].get(name, "") for name in sat["apart"]}
    return {**record, **sat, "apart": clauses}


def exam_problems(sat: dict, record: dict) -> list[str]:
    """Every difference between the exam as it was `sat` and the recorded one. Empty is the exam holding."""
    if sat["sha256"] != record["sha256"]:
        return [
            f"the {sat['files']} files are not the {record['files']} that the record is made of"
        ]
    problems = []
    for name in sorted({*sat["refused"], *record["refused"]}):
        now, then = sat["refused"].get(name), record["refused"].get(name)
        if now != then:
            problems.append(f"{name}: {now or 'read'} (the record: {then or 'read'})")
    for name in sorted({*sat["apart"], *record["apart"]}):
        if name not in sat["apart"]:
            problems.append(f"{name}: a clause against asn1c's verdict, which is the same")
        elif not record["apart"].get(name):
            problems.append(f"{name}: no clause against asn1c's verdict, which is another")
    return problems


__all__ = [
    "EXAM",
    "EXAM_SCHEMA",
    "exam_problems",
    "is_to_be_read",
    "load_exam",
    "recorded",
    "refusal",
    "sit",
]

"""IF-1: the real-world grammar corpus (`bcir.frontends.asn1.corpus`).

Public protocol modules -- PKIX, CMS, S/MIME, the PKCS series, OCSP; SNMP, LDAP, Kerberos and
TSP by pin -- are the front end's conformance input; 3GPP's modules, which are by pin too, have their own
tests (`test_asn1_3gpp`). What is tested here:

* **The pins hold, and nothing unpinned is read** -- every vendored file against its SHA-256, and
  *RED*: an unpinned file, a changed octet, a missing file, an empty pin, a source whose length,
  digest or extracted module set is not the pinned one, each refused.
* **The census is the committed one** -- each vendored module compiles to its type-inventory
  digest or is refused naming its construct, exactly as `CENSUS.json` records; no refusal is
  unclassified, and every construct rule still names a refusal somewhere in the corpus.
* **Each construct rule has a witness** -- a module written for the construct is refused under its
  name, so a rule is never only matched by the corpus it was written against.
* **The inventory digest separates what differs** -- two modules differing in one tag, one flag,
  one enumeration value or one referenced type differ in their digest; order of assignment does not.
* **Extraction and import resolution** -- on synthetic RFC text and synthetic module sets.
* **asn1c's own compiler tests are an exam** (`bcir.frontends.asn1.exam`) -- what the front end says of each is recorded,
  and each verdict that is not the one asn1c's authors expect has its clause. CI's `compare-harness` job sits it, over the
  checkout that it builds asn1c from; what a change of the files, of a verdict or of a reason gives is tested here.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import io
import json
import os
import re
import shutil
import tempfile

from bcir.frontends.asn1 import compile_module, lower_modules
from bcir.frontends.asn1 import corpus as C
from bcir.frontends.asn1 import exam as E
from bcir.frontends.asn1.parser import parse_module
from bcir.tests import asn1_lower_fixtures as lf


def _refused(text: str) -> dict:
    """The census row of one module on its own."""
    return C.census([C.Module("w", "W", text)])["w/W"]


def _expect_corpus_error(fn, *needles):
    try:
        fn()
    except C.CorpusError as exc:
        for needle in needles:
            assert needle in str(exc), (needle, str(exc))
        return
    raise AssertionError("expected CorpusError")


# --- extraction --------------------------------------------------------------------------------------------------

_RFC = """\
RFC 9999                    A Test Document                     May 2026


   The DEFINITIONS keyword opens a module; this sentence is prose.

   Test-Module { iso(1) 2 }
   -- a comment between the reference and DEFINITIONS (as RFC 4511 has)
   DEFINITIONS IMPLICIT TAGS ::=


Author                       Informational                      [Page 3]
\f
RFC 9999                    A Test Document                     May 2026


   BEGIN
     T ::= INTEGER
   END  -- of Test-Module

   Twice DEFINITIONS ::= BEGIN A ::= BOOLEAN END

   Appendix: Twice again.

   Twice DEFINITIONS ::= BEGIN
     A ::= INTEGER
   END
"""


def test_extraction_crosses_a_page_break_and_keeps_a_later_copy():
    modules = dict(C.extract_rfc_modules(_RFC))
    assert sorted(modules) == ["Test-Module", "Twice"]
    first = modules["Test-Module"]
    assert first.startswith("   Test-Module { iso(1) 2 }\n   -- a comment")
    assert first.endswith("   END  -- of Test-Module\n")
    assert "[Page 3]" not in first and "RFC 9999" not in first and "\f" not in first
    assert (
        "INTEGER" in modules["Twice"] and "BOOLEAN" not in modules["Twice"]
    )  # the later copy wins
    lowered = compile_module(first, "Test-Module")
    assert sorted(lowered.module.types) == ["T"]


def test_prose_naming_definitions_is_not_a_module():
    text = "   The DEFINITIONS clause is explained below.\n\n   M DEFINITIONS ::= BEGIN\n     T ::= INTEGER\n   END\n"
    assert [name for name, _ in C.extract_rfc_modules(text)] == ["M"]


# --- the license header ------------------------------------------------------------------------------------------


def test_the_vendored_header_carries_the_license_and_parses_as_comments():
    source = {"id": "rfc9999", "url": "https://www.rfc-editor.org/rfc/rfc9999.txt", "year": 2026}
    source["license"] = "Code Components under the Simplified BSD License"
    header = C.vendored_header(source)
    assert "Copyright (c) 2026 IETF Trust" in header
    assert "Simplified BSD License" in header and "Section 4.c" in header
    for line in header.splitlines():
        assert line == "" or (line.startswith("--") and "--" not in line[2:]), line  # X.680 12.6.3
    lowered = compile_module(header + "M DEFINITIONS ::= BEGIN T ::= INTEGER END\n", "M")
    assert sorted(lowered.module.types) == ["T"]


# --- the pins ----------------------------------------------------------------------------------------------------


def test_every_vendored_module_is_pinned_and_licensed():
    manifest = C.load_manifest()
    vendored = [s for s in manifest["sources"] if s["vendored"]]
    modules = C.load_vendored()
    assert len(modules) == sum(len(s["modules"]) for s in vendored) >= 40  # not vacuous
    by_source = {s["id"]: s for s in vendored}
    for m in modules:
        assert m.text.startswith(C.vendored_header(by_source[m.source])), m.key
    for source in manifest["sources"]:  # every source, vendored or fetched, is pinned
        for part in C.source_parts(source):
            assert part["bytes"] > 0 and len(part["sha256"]) == 64, source["id"]
        assert source["modules"] and all(len(e["sha256"]) == 64 for e in source["modules"]), source[
            "id"
        ]
        if "parts" in source:  # files of modules, each with a pin of its own (test_asn1_bodies)
            assert not source["vendored"] and len(source["parts"]) > 0, source["id"]
            continue
        rfc = f"https://www.rfc-editor.org/rfc/{source['id']}.txt"
        assert source["url"] == rfc or C.source_file(source) == f"{source['id']}.zip", source["id"]


def _copy_corpus() -> str:
    directory = tempfile.mkdtemp(prefix="bcir-asn1-corpus-")
    target = os.path.join(directory, "corpus")
    shutil.copytree(C.CORPUS_DIR, target)
    return target


def test_red_an_unpinned_file_is_refused():
    root = _copy_corpus()
    try:
        with open(os.path.join(root, "rfc5912", "Extra.asn1"), "w", encoding="utf-8") as fh:
            fh.write("Extra DEFINITIONS ::= BEGIN END\n")
        _expect_corpus_error(lambda: C.load_vendored(root), "rfc5912/Extra.asn1", "not pinned")
    finally:
        shutil.rmtree(os.path.dirname(root))


def test_red_a_changed_octet_is_refused():
    root = _copy_corpus()
    try:
        path = os.path.join(root, "rfc8017", "PKCS-1.asn1")
        with open(path, "rb") as fh:
            data = bytearray(fh.read())
        data[-5] ^= 0x01
        with open(path, "wb") as fh:
            fh.write(bytes(data))
        _expect_corpus_error(
            lambda: C.load_vendored(root), "rfc8017/PKCS-1.asn1", "is not the pinned"
        )
    finally:
        shutil.rmtree(os.path.dirname(root))


def test_red_a_missing_file_and_an_empty_pin_are_refused():
    root = _copy_corpus()
    try:
        os.remove(os.path.join(root, "rfc5958", "AsymmetricKeyPackageModuleV1.asn1"))
        _expect_corpus_error(lambda: C.load_vendored(root), "pinned but missing")
        shutil.rmtree(root)
        shutil.copytree(C.CORPUS_DIR, root)
        path = os.path.join(root, C.MANIFEST)
        with open(path, encoding="utf-8") as fh:
            manifest = json.load(fh)
        next(s for s in manifest["sources"] if s["id"] == "rfc8018")["modules"][0]["sha256"] = ""
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(manifest, fh)
        _expect_corpus_error(lambda: C.load_vendored(root), "no pinned SHA-256")
        source = next(s for s in manifest["sources"] if s["id"] == "rfc8018")
        for bad in ("../PKCS5v2-1.asn1", "PKCS5v2-1.txt"):
            source["modules"][0]["file"] = bad
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(manifest, fh)
            _expect_corpus_error(lambda: C.load_vendored(root), "not a plain .asn1 name")
    finally:
        shutil.rmtree(os.path.dirname(root))


def test_red_a_pin_is_lowercase_hex_of_sha256_length_only():
    data = b"x"
    good = hashlib.sha256(data).hexdigest()
    C.require_digest(data, good, "x")
    for bad in (good.upper(), good[:-1], good + "0", "", None, "٠" * 64):
        _expect_corpus_error(lambda bad=bad: C.require_digest(data, bad, "x"), "no pinned SHA-256")


def _pinned_source(text: str, *, vendored: bool = False) -> dict:
    data = text.encode("utf-8")
    source = {
        "id": "rfc9999",
        "url": "https://www.rfc-editor.org/rfc/rfc9999.txt",
        "year": 2026,
        "license": "Code Components under the Simplified BSD License",
        "vendored": vendored,
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }
    header = C.vendored_header(source) if vendored else ""
    source["modules"] = [
        {"name": name, "sha256": hashlib.sha256((header + body).encode("utf-8")).hexdigest()}
        for name, body in C.extract_rfc_modules(text)
    ]
    return source


def test_a_source_is_held_to_its_length_digest_module_set_and_module_digests():
    for vendored in (False, True):
        source = _pinned_source(_RFC, vendored=vendored)
        modules = C.extract_source(source, _RFC.encode("utf-8"))
        assert [m.name for m in modules] == ["Test-Module", "Twice"]
        assert modules[0].text.startswith(C.vendored_header(source)) == vendored
    source = _pinned_source(_RFC)
    _expect_corpus_error(
        lambda: C.extract_source(source, _RFC.encode("utf-8") + b"\n"), "octets, not the pinned"
    )
    flipped = _RFC.replace("INTEGER", "INTEGEr", 1).encode("utf-8")
    _expect_corpus_error(lambda: C.extract_source(source, flipped), "is not the pinned")
    extra = dict(source, modules=source["modules"] + [{"name": "Ghost", "sha256": "0" * 64}])
    _expect_corpus_error(
        lambda: C.extract_source(extra, _RFC.encode("utf-8")), "are not the pinned"
    )
    wrong = dict(
        source, modules=[dict(source["modules"][0], sha256="0" * 64), source["modules"][1]]
    )
    _expect_corpus_error(
        lambda: C.extract_source(wrong, _RFC.encode("utf-8")), "rfc9999/Test-Module"
    )


def _with_errata(source: dict, name: str, *errata: tuple[str, str]) -> dict:
    """`source` whose module `name` quotes these errata, each (printed, corrected)."""
    quoted = [
        {"id": 7000 + k, "url": f"https://www.rfc-editor.org/errata/eid{7000 + k}"}
        | {"printed": printed, "corrected": corrected}
        for k, (printed, corrected) in enumerate(errata)
    ]
    modules = [dict(m, errata=quoted) if m["name"] == name else m for m in source["modules"]]
    return dict(source, modules=modules)


def test_an_erratum_a_module_quotes_corrects_what_is_printed_once_or_refuses():
    """The RFC Editor's verified errata of a module that is no ASN.1 as it is printed. The pin is
    of the text as printed; the reader is given the text as corrected."""
    source, data = _pinned_source(_RFC), _RFC.encode("utf-8")
    plain = {m.name: m.text for m in C.extract_source(source, data)}
    once = _with_errata(
        source, "Test-Module", ("T ::= INTEGER", "T ::= REAL"), ("T ::= REAL", "U ::= REAL")
    )
    read = {m.name: m.text for m in C.extract_source(once, data)}
    assert read["Test-Module"] == plain["Test-Module"].replace("T ::= INTEGER", "U ::= REAL")
    assert read["Twice"] == plain["Twice"]  # an erratum is of the module that quotes it
    for printed in ("T ::= BOOLEAN", " ::="):  # nowhere, and in more places than one
        count = plain["Test-Module"].count(printed)
        assert count != 1  # the test's own premise
        wrong = _with_errata(source, "Test-Module", (printed, "x"))
        _expect_corpus_error(
            lambda wrong=wrong: C.extract_source(wrong, data),
            "rfc9999/Test-Module: what erratum 7000 corrects",
            f"is printed {count} times, not once",
        )


def test_the_corpus_quotes_only_errata_that_make_a_module_readable():
    """What the manifest says of its errata: each names its page, changes the text, and stands on a
    module that is refused without it, which the census therefore could not hold otherwise."""
    quoting = {
        (source["id"], entry["name"]): entry
        for source in C.load_manifest()["sources"]
        for entry in source["modules"]
        if "errata" in entry
    }
    assert quoting
    for entry in quoting.values():
        for erratum in entry["errata"]:
            assert sorted(erratum) == ["corrected", "id", "printed", "url"], erratum
            assert erratum["url"] == f"https://www.rfc-editor.org/errata/eid{erratum['id']}"
            assert erratum["printed"] != erratum["corrected"]
    order = [s["id"] for s in C.load_manifest()["sources"]]
    vendored = C.load_vendored()
    checked = 0
    for key, entry in quoting.items():
        if "file" not in entry:
            continue  # a fetched source: the census of `--sources` holds it
        path = os.path.join(C.CORPUS_DIR, key[0], entry["file"])
        with open(path, encoding="utf-8") as fh:
            printed = C.Module(*key, fh.read())
        corrected = next(m for m in vendored if (m.source, m.name) == key)
        assert corrected.text != printed.text
        as_printed = [printed if m is corrected else m for m in vendored]
        name = "/".join(key)
        assert C.census(vendored, order)[name]["status"] == "compiled", name
        assert C.census(as_printed, order)[name]["status"] == "refused", name
        checked += 1
    assert checked >= 2


# --- the census --------------------------------------------------------------------------------------------------


def test_the_vendored_census_is_the_committed_one():
    manifest = C.load_manifest()
    order = [s["id"] for s in manifest["sources"]]
    doc = C.census_document(C.load_vendored(), None, order)
    committed = C.load_census()
    assert doc["vendored"] == committed["vendored"]
    assert C.census_problems(doc, committed) == []


def test_every_refusal_names_a_construct_and_every_construct_names_a_refusal():
    committed = C.load_census()
    named = set()
    for section in ("vendored", "all"):
        assert committed[section], section  # not vacuous
        for key, row in committed[section].items():
            if row["status"] == "refused":
                assert row["construct"] not in ("", "unclassified") and row["stage"] != "crash", (
                    key,
                    row,
                )
                named.add(row["construct"])
            else:
                assert (
                    row["status"] == "compiled" and row["types"] >= 0 and len(row["digest"]) == 64
                ), key
    unused = [label for stage, label, _ in C.CONSTRUCTS if stage == "parse" and label not in named]
    assert unused == [], (
        f"rules naming no refusal any longer (retire them with their construct): {unused}"
    )
    assert set(committed["vendored"]) < set(committed["all"])


def test_red_the_census_refuses_a_moved_row_and_an_unclassified_one():
    committed = C.load_census()
    moved = json.loads(json.dumps(committed))
    key = next(k for k, r in moved["vendored"].items() if r["status"] == "compiled")
    moved["vendored"][key]["digest"] = "0" * 64
    assert any(key in p for p in C.census_problems(moved, committed))
    unnamed = json.loads(json.dumps(committed))
    key = next(k for k, r in unnamed["vendored"].items() if r["status"] == "refused")
    unnamed["vendored"][key]["construct"] = "unclassified"
    assert any("names no construct" in p for p in C.census_problems(unnamed, unnamed))


#: One module per parse rule, written for it, in the rule's order: (expected construct, text).
_WITNESSES = (
    (
        "X.208 MACRO definition (withdrawn from X.680)",
        'W DEFINITIONS ::= BEGIN\n  M MACRO ::=\n  BEGIN\n    TYPE NOTATION ::= "S" type (T)\n  END\nEND\n',
    ),
    (
        "X.208 macro value notation (an SMI macro instance)",
        'W DEFINITIONS ::= BEGIN\n  x MODULE-IDENTITY\n    LAST-UPDATED "199505241811Z"\n  ::= { 1 2 }\nEND\n',
    ),
    (
        "X.208 unnamed component (X.680 requires an identifier)",
        "W DEFINITIONS ::= BEGIN\n  T ::= SEQUENCE {\n    name INTEGER,\n    CHOICE { a INTEGER, b BOOLEAN }\n  }\nEND\n",
    ),
    (
        "TAGS without a tag default (a source defect)",
        "W\nDEFINITIONS TAGS ::=\nBEGIN\n  T ::= INTEGER\nEND\n",
    ),
    (
        "a comment wrapped onto a line without its -- (a source defect)",
        "W DEFINITIONS ::= BEGIN\n  T ::= INTEGER {\n    a (0),\n    -- a comment that runs on\n       past its line.\n    b (1) }\nEND\n",
    ),
    (
        "a comment wrapped onto a line without its -- (a source defect)",
        "W DEFINITIONS ::= BEGIN\n  V ::= INTEGER\n    (CONSTRAINED BY\n      {-- version MUST\n  be odd --})\nEND\n",
    ),
    (
        "a comment whose hyphen is printed as a dash (a source defect)",
        "W DEFINITIONS ::= BEGIN\n  T ::= INTEGER -\u2013 a word processor's hyphen\nEND\n",
    ),
)


def test_each_construct_rule_names_its_own_witness():
    parse_rules = [i for i, (stage, _, _) in enumerate(C.CONSTRUCTS) if stage == "parse"]
    fired = []
    for construct, text in _WITNESSES:
        row = _refused(text)
        assert row["status"] == "refused", (construct, row)
        assert C.classify(row, text) == construct, (construct, row, C.classify(row, text))
        fired.append(C.rule_index(row, text))
    assert fired == parse_rules, (fired, parse_rules)  # every rule, by its own witness, in order


def test_a_compiled_row_names_no_construct_and_an_unknown_refusal_is_unclassified():
    assert C.classify({"status": "compiled"}, "") == ""
    assert (
        C.classify(
            {"status": "refused", "stage": "parse", "message": "w/W:1:1: something new"}, "W"
        )
        == "unclassified"
    )
    assert C.classify(
        {"status": "refused", "stage": "crash", "message": "KeyError: x"}, ""
    ).startswith("crash")


def test_imports_resolve_in_the_own_source_then_the_latest_and_refuse_honestly():
    lib = "M DEFINITIONS ::= BEGIN T ::= {} END\n"
    lib_old = "M DEFINITIONS ::= BEGIN S ::= INTEGER END\n"  # carries no T
    lib_new = "M DEFINITIONS ::= BEGIN T ::= BOOLEAN END\n"
    user = "U DEFINITIONS ::= BEGIN IMPORTS T FROM M; V ::= SEQUENCE { t T } END\n"
    modules = [
        C.Module("s1", "M", lib_old),
        C.Module("s2", "M", lib_new),
        C.Module("s3", "U", user),
    ]
    assert (
        C.census(modules, ["s1", "s2", "s3"])["s3/U"]["status"] == "compiled"
    )  # the latest source: s2
    late_old = C.census(modules, ["s2", "s1", "s3"])["s3/U"]  # now the latest is s1, which has no T
    assert late_old["status"] == "refused" and late_old["stage"] == "lower", late_old
    own = C.census(
        [C.Module("s1", "M", lib_new), C.Module("s2", "M", lib_old), C.Module("s2", "U", user)],
        ["s2", "s1"],
    )
    assert own["s2/U"]["status"] == "refused", (
        own
    )  # its own source's M wins, though s1 is the latest
    absent = C.census([C.Module("s1", "U", user)])
    assert absent["s1/U"] == {
        "status": "refused",
        "stage": "import",
        "message": "imports M, which no corpus source carries",
    }
    broken = C.census([C.Module("s1", "M", lib), C.Module("s1", "U", user)])
    assert broken["s1/M"]["status"] == "refused" and broken["s1/U"]["message"].endswith(
        "which is refused"
    )
    named = {
        C.classify(row, "")
        for rows in (absent, broken)
        for row in rows.values()
        if row["stage"] == "import"
    }
    assert named == {
        label for stage, label, _ in C.CONSTRUCTS if stage == "import"
    }  # each has its witness


def test_a_module_is_read_without_one_that_is_not_there_only_where_that_is_asked_for():
    """`census(..., absent=True)`: as `compile_module` reads a module by itself, and so refused only where a type or a
    value needs what the absent one has. Whatever compiles without that being asked for is what it was."""
    bodies = {
        "Fine": "T ::= INTEGER (0..7)",
        "Idle": "IMPORTS T FROM Fine FAR FROM Gone; U ::= T S FAR ::= {{&id 1}}",
        "Needs": "IMPORTS Far FROM Gone; U ::= SEQUENCE { a Far }",
        "Uses": "IMPORTS U FROM Idle; V ::= SEQUENCE { u U }",
        "Lost": "IMPORTS U FROM Needs; V ::= SEQUENCE { u U }",
    }
    given = [
        C.Module("s", name, f"{name} DEFINITIONS ::= BEGIN {body} END\n")
        for name, body in bodies.items()
    ]
    plain, read = C.census(given), C.census(given, absent=True)
    said = {
        name: tuple(rows[f"s/{name}"].get("message", "compiled") for rows in (plain, read))
        for name in bodies
    }
    gone = "imports Gone, which no corpus source carries"
    assert said == {
        "Fine": ("compiled", "compiled"),
        "Idle": (gone, "compiled"),
        "Needs": (gone, "module Needs: 'Far' is imported from Gone, which is not available"),
        "Uses": ("imports Idle (s/Idle), which is refused", "compiled"),
        "Lost": ("imports Needs (s/Needs), which is refused",) * 2,
    }
    assert read["s/Fine"] == plain["s/Fine"] and read["s/Idle"]["types"] == 1
    assert (plain["s/Needs"]["stage"], read["s/Needs"]["stage"]) == ("import", "lower")
    # and so where the other of two that import from one another is read first, and asks for it for an object that nothing
    # of its own uses, which it does without
    texts = (
        "Left DEFINITIONS ::= BEGIN IMPORTS Z FROM Right far FROM Gone; Q ::= Z "
        "T ::= SEQUENCE { n INTEGER (CONSTRAINED BY {T : {n far}}) } END\n",
        "Right DEFINITIONS ::= BEGIN IMPORTS T FROM Left; Z ::= INTEGER KT ::= CLASS { &T } "
        "o KT ::= {&T T} END\n",
    )
    for order in (texts, texts[::-1]):
        rows = C.census([C.Module("s", text.split()[0], text) for text in order], absent=True)
        assert "T.n.n: 'far' is imported from Gone, which is not available" in rows["s/Left"].get(
            "message", ""
        ), rows
        assert rows["s/Right"]["status"] == "refused", rows


def test_a_module_without_imports_takes_from_those_that_it_names():
    """X.680 13.17: which they are is said by its external references. The census reads it with them as it does a module that
    imports: after them, or together with one that names it too; refused where one of them is, or where nothing carries one."""
    bodies = {
        "User": "T ::= Wrong.A",
        "Same": "IMPORTS C, KLS FROM Low; T ::= SEQUENCE { c C (0..3), n KLS.&n, m INTEGER (0..v) } v INTEGER ::= 5",
        "Mid": "T ::= SEQUENCE { c Low.C (0..3), n Low.KLS.&n, m INTEGER (0..v) } v INTEGER ::= 5",
        "Low": "C ::= INTEGER (0..7) KLS ::= CLASS { &n C }",
        "Left": "A ::= SEQUENCE { b Right.B OPTIONAL }",
        "Right": "B ::= SEQUENCE { a Left.A OPTIONAL }",
        "Wrong": "A ::= SEQUENCE { b NULL, b NULL }",
        "Idle": "T ::= INTEGER KLS ::= Gone.FAR",
        "Needs": "T ::= Gone.Ty",
        "Shut": "EXPORTS ; T ::= INTEGER",
        "Asks": "T ::= Shut.T",
    }
    given = [
        C.Module("s", name, f"{name} DEFINITIONS ::= BEGIN {body} END\n")
        for name, body in bodies.items()
    ]
    gone = "imports Gone, which no corpus source carries"
    for modules in (given, given[::-1]):
        plain, read = C.census(modules), C.census(modules, absent=True)
        said = {name: plain[f"s/{name}"].get("message", "compiled") for name in bodies}
        assert said == {
            **dict.fromkeys(("Same", "Mid", "Low", "Left", "Right", "Shut"), "compiled"),
            "Wrong": "A: 'b' names two components (X.680 25.14)",
            "User": "imports Wrong (s/Wrong), which is refused",
            "Idle": gone,
            "Needs": gone,
            "Asks": "T: 'Shut.T' is of Shut, which does not offer it",
        }
        assert plain["s/Mid"]["digest"] == plain["s/Same"]["digest"]
        assert read["s/Idle"]["types"] == 1
        assert "T: 'Gone.Ty' is of Gone, which is not available" == read["s/Needs"]["message"]
    named = [parse_module(module.text, module.name).externals for module in given[:4]]
    assert named == [("Wrong",), (), ("Low",), ()]
    both = "IMPORTS A FROM N; T ::= N.A"  # one with an IMPORTS clause takes from those that it lists there
    assert parse_module(f"M DEFINITIONS ::= BEGIN {both} END", "M").externals == ()


def test_modules_that_import_one_another_are_lowered_together():
    a = "A DEFINITIONS ::= BEGIN IMPORTS Y FROM B; X ::= SEQUENCE { y Y } END\n"
    b = "B DEFINITIONS ::= BEGIN IMPORTS X FROM C; Y ::= INTEGER END\n"
    c = "C DEFINITIONS ::= BEGIN IMPORTS Y FROM B X FROM A; Z ::= SEQUENCE OF X END\n"
    d = "D DEFINITIONS ::= BEGIN IMPORTS X FROM A; W ::= SEQUENCE { x X } END\n"
    rows = C.census(
        [C.Module("s", "D", d), C.Module("s", "A", a), C.Module("s", "B", b), C.Module("s", "C", c)]
    )
    assert all(r["status"] == "compiled" for r in rows.values()), (
        rows
    )  # a three-module cycle, and one above it
    bad = "B DEFINITIONS ::= BEGIN IMPORTS X FROM C; Y ::= Nope END\n"
    rows = C.census([C.Module("s", "A", a), C.Module("s", "B", bad), C.Module("s", "C", c)])
    assert rows["s/B"]["stage"] == "lower" and "Nope" in rows["s/B"]["message"], rows
    assert rows["s/A"] == {
        "status": "refused",
        "stage": "import",
        "message": "imports B (s/B), which is refused",
    }
    # a cycle member importing a refused member is refused for it, never lowered as if it were not
    assert rows["s/C"]["stage"] == "import", rows
    outside = "B DEFINITIONS ::= BEGIN IMPORTS X FROM C Q FROM O; Y ::= INTEGER END\n"
    broken = "O DEFINITIONS ::= BEGIN Q ::= Nope END\n"
    modules = [C.Module("s", "O", broken), C.Module("s", "A", a), C.Module("s", "B", outside)]
    rows = C.census(modules + [C.Module("s", "C", c)])
    assert rows["s/B"]["message"] == "imports O (s/O), which is refused", rows
    for key in ("s/A", "s/C"):  # refused before the group is lowered: no member lowers without B
        assert rows[key]["stage"] == "import" and "(s/B)" in rows[key]["message"], rows


def test_a_class_field_type_resolves_where_the_class_is_written():
    """X.681 9.5: a value field's declared type is a reference in the class's own module. Contents imports IES and
    Container but neither Id, Crit nor Pick: its objects' `ID 1`, `CRIT reject` and `PICK a : 4` are read against
    them as Containers resolves them, `IES.&id` written in Contents is Id's INTEGER (0..65535), `IES.&pick` is
    Pick's CHOICE -- so AUTOMATIC TAGS make its tag explicit (X.680 31.2.7) -- and a field type named nowhere is
    still refused."""
    rows = C.census([C.Module("s", n, t) for n, t in lf.CLASS_HOME_MODULES])
    assert all(r["status"] == "compiled" for r in rows.values()), rows
    lowered = {}
    C.census([C.Module("s", n, t) for n, t in lf.CLASS_HOME_MODULES], lowered_out=lowered)
    probe = lowered["s/Contents"].types["Probe"]
    ident, pick = probe.components
    assert (ident.type.constraint.lower, ident.type.constraint.upper) == (0, 65535), ident.type
    assert pick.explicit and pick.type.alternatives[0].name == "a", pick
    column = lowered["s/Contents"].types["Setup"].components[0].type.element.components[1].type
    assert column.table_values == (0, 1) and column.enumeration[2] == ("notify", 2), (
        column
    )  # CRIT read as Crit
    broken = [
        (n, t.replace("Crit ::= ENUMERATED", "Crit2 ::= ENUMERATED"))
        for n, t in lf.CLASS_HOME_MODULES
    ]
    rows = C.census([C.Module("s", n, t) for n, t in broken])
    # a class is held to X.681 in the module it is written in, whether that module uses it or not
    want = "module Containers: 'Crit' is imported from Common, which does not offer it"
    assert rows["s/Containers"]["message"] == want, rows
    assert rows["s/Contents"]["message"] == "imports Containers (s/Containers), which is refused"
    # a field type read before it is built is read where the class is written too: Containers'
    # CHOICE, not Contents' own INTEGER `Pick`, so A's tag on B is EXPLICIT
    lowered = {}
    rows = C.census([C.Module("s", n, t) for n, t in lf.CLASS_HOME_CYCLE], lowered_out=lowered)
    assert all(r["status"] == "compiled" for r in rows.values()), rows
    assert lowered["s/Contents"].types["A"].components[0].explicit


def test_an_import_with_an_object_identifier_finds_its_module_by_it():
    lib = "Lib-2009 { 1 2 3 } DEFINITIONS ::= BEGIN T ::= INTEGER END\n"
    user = "U DEFINITIONS ::= BEGIN IMPORTS T FROM Lib { 1 2 3 }; V ::= SEQUENCE { t T } END\n"
    rows = C.census([C.Module("s", "Lib-2009", lib), C.Module("s", "U", user)])
    assert rows["s/U"]["status"] == "compiled" and rows["s/U"]["resolved_by_oid"] == [
        "Lib -> s/Lib-2009"
    ], rows
    other = "U DEFINITIONS ::= BEGIN IMPORTS T FROM Lib { 9 9 }; V ::= SEQUENCE { t T } END\n"
    rows = C.census([C.Module("s", "Lib-2009", lib), C.Module("s", "U", other)])
    assert rows["s/U"]["message"] == "imports Lib, which no corpus source carries", rows


# --- the type inventory ------------------------------------------------------------------------------------------


def _digest(body: str) -> str:
    return C.inventory_digest(
        compile_module(f"M DEFINITIONS AUTOMATIC TAGS ::= BEGIN\n{body}\nEND\n", "M")
    )


def test_the_inventory_digest_separates_what_differs_and_ignores_order():
    base = (
        "A ::= SEQUENCE { a [1] INTEGER, b BOOLEAN OPTIONAL, c SEQUENCE { z INTEGER } OPTIONAL,"
        " d INTEGER DEFAULT 3, ... }\nE ::= ENUMERATED { x(0), y(1) }\nL ::= SEQUENCE OF A"
        "\nO ::= OCTET STRING (CONTAINING INTEGER)"
    )
    variants = (
        base.replace("z INTEGER", "z BOOLEAN"),  # an inline type is in the inventory in full
        base.replace("DEFAULT 3", "DEFAULT 4"),
        base.replace("[1] INTEGER", "[1] INTEGER (0..255)"),
        base.replace("y(1) }", "y(1), ... }"),
        base.replace("[1]", "[2]"),
        base.replace("BOOLEAN OPTIONAL", "BOOLEAN"),
        base.replace(", ... }", " }"),
        base.replace("y(1)", "y(2)"),
        base.replace("SEQUENCE OF A", "SEQUENCE OF E"),
        base.replace("b BOOLEAN", "e BOOLEAN"),
        # X.682 11: a contents constraint is no subtype constraint, and was in no inventory at all
        base.replace("CONTAINING INTEGER", "CONTAINING BOOLEAN"),
        base.replace(" (CONTAINING INTEGER)", ""),
        base.replace("INTEGER)", "INTEGER ENCODED BY { 2 1 2 1 })"),
    )
    reference = _digest(base)
    assert _digest(base) == reference  # stable
    assert (
        _digest("\n".join(reversed(base.split("\n")))) == reference
    )  # order of assignment is not content
    assert (
        _digest(base.replace("x(0), y(1)", "y(1), x(0)")) == reference
    )  # nor of an enumeration's root
    digests = [_digest(v) for v in variants]
    assert reference not in digests and len(set(digests)) == len(digests), digests


def test_the_inventory_holds_what_a_type_is_written_as():
    """What XML calls an item of a list, what a string contains and what an object or a constraint tells of an open type
    (X.680 26.10, X.681 14.12) is in no other part of a type, and two modules that differ in that alone have two
    inventories."""
    named = "N ::= INTEGER\nO ::= INTEGER\nCh ::= CHOICE { n N, o [1] BOOLEAN }\nK ::= CLASS { &id INTEGER, &V }\n"

    def line(body):
        lowered = compile_module(
            f"M DEFINITIONS AUTOMATIC TAGS ::= BEGIN\n{named}{body}\nEND\n", "M"
        )
        return next(each for each in C.type_inventory(lowered) if each.startswith("T = "))

    for body, shown in (
        ("T ::= SEQUENCE OF {}", "of({}Primitive"),
        ("T ::= SET OF {}", "of({}Primitive"),
        ("T ::= OCTET STRING (CONTAINING {})", "<{}Primitive"),
        (
            "T ::= SEQUENCE {{ i K.&id ({{S}}), v K.&V ({{S}}{{@i}}) }}\nS K ::= {{ {{&id 1, &V {}}} }}",
            "",
        ),
    ):
        lines = {way: line(body.format(way)) for way in ("INTEGER", "N", "O", "n < Ch")}
        assert lines["INTEGER"] == lines["n < Ch"], (body, lines)
        assert len(set(lines.values())) == 3, (body, lines)
        for way, name in (
            ("INTEGER", ""),
            ("N", "N "),
            ("O", "O "),
        ):  # a table is in there by its digest
            assert shown.format(name) in lines[way], (body, lines)
    # a constraint that BCIR does not read leaves no trace in the type, but the name of its reference is gone (26.10.2)
    assert (
        len(
            {line(f"T ::= SEQUENCE {{ v K.&V ({way}) }}") for way in ("N", "N (CONSTRAINED BY {})")}
        )
        == 2
    )


def test_the_inventory_holds_what_a_constraint_only_names():
    """What no encoding shows, a constraint on a SEQUENCE, a CHOICE or an open type, a type in one, and what one takes
    from objects; and a constraint on a type that contains itself, which only the reference in it tells of."""
    base = (
        "K ::= CLASS { &id INTEGER UNIQUE, &T }\nS K ::= { {&id 1, &T BOOLEAN} | {&id 2, &T NULL} }\n"
        "A ::= SEQUENCE { a INTEGER OPTIONAL, v K.&T (INTEGER (0..5) | BOOLEAN), o OCTET STRING, i INTEGER (S.&id),"
        " l SEQUENCE OF INTEGER, c CHOICE { x INTEGER, y NULL } (WITH COMPONENTS {x (1)}) }"
        " (WITH COMPONENTS {..., a PRESENT, o (CONTAINING SEQUENCE { n INTEGER })})\n"
        "R ::= SEQUENCE { n INTEGER, r R (WITH COMPONENTS {..., n (1..5)}) OPTIONAL, l L (SIZE (1..3)) OPTIONAL }\n"
        "L ::= SEQUENCE OF R\nU ::= SEQUENCE { n INTEGER, u [7] W OPTIONAL }\nW ::= [5] U (WITH COMPONENTS {..., u ABSENT})"
    )
    variants = [
        base.replace(old, new)
        for old, new in (
            ("a PRESENT", "a ABSENT"),
            ("{..., a PRESENT", "{a PRESENT"),
            ("(INTEGER (0..5) | BOOLEAN)", "(INTEGER (0..6) | BOOLEAN)"),
            ("(INTEGER (0..5) | BOOLEAN)", ""),
            ("SEQUENCE { n INTEGER })", "SEQUENCE { n BOOLEAN })"),
            ("n INTEGER })})", "n INTEGER } ENCODED BY {2 1 2 1})})"),
            ("{&id 2, &T NULL}", "{&id 3, &T NULL}"),
            ("&T NULL} }", "&T NULL}, ... }"),
            ("(WITH COMPONENTS {x (1)})", "(x : 1)"),
            ("l SEQUENCE OF INTEGER", "l SEQUENCE (WITH COMPONENT (0..9)) OF INTEGER"),
            ("n (1..5)", "n (1..6)"),
            (" (WITH COMPONENTS {..., n (1..5)})", ""),
            ("(SIZE (1..3))", "(SIZE (1..4))"),
            (" (WITH COMPONENTS {..., u ABSENT})", ""),
        )
    ]
    assert base not in variants
    digests = [_digest(text) for text in [base, *variants]]
    assert len(set(digests)) == len(digests), digests
    # A type of another module that one names has no line in this one's inventory.
    box = "Box ::= SEQUENCE { o OCTET STRING }\nK ::= CLASS { &V Box }"
    for held in (
        "T ::= Box (WITH COMPONENTS {o (CONTAINING Inner)})",
        "T ::= K.&V ({ {&V {Box (WITH COMPONENTS {o (CONTAINING Inner)})}} })",
    ):
        digests = []
        for inner in ("INTEGER", "BOOLEAN"):
            lib = parse_module(f"N DEFINITIONS ::= BEGIN Inner ::= {inner} END", "N")
            text = f"M DEFINITIONS ::= BEGIN\nIMPORTS Inner FROM N;\n{box}\n{held}\nEND"
            lowered = lower_modules({"N": lib, "M": parse_module(text, "M")})
            digests.append(C.inventory_digest(lowered["M"]))
        assert digests[0] != digests[1], held


def test_a_recursive_type_has_a_finite_inventory():
    text = "T ::= SEQUENCE { v INTEGER, next T OPTIONAL }\nU ::= CHOICE { leaf INTEGER, node SEQUENCE OF U }"
    lowered = compile_module(f"M DEFINITIONS AUTOMATIC TAGS ::= BEGIN\n{text}\nEND\n", "M")
    inventory = C.type_inventory(lowered)
    assert len(inventory) == 2 and all(len(line) < 1000 for line in inventory), inventory
    assert C.inventory_digest(lowered) == _digest(text)
    from bcir.asn1 import schema as s
    from bcir.asn1.tags import Universal

    loop = s.Sequence(
        name="Loop", components=()
    )  # a cycle no Reference breaks: shaped once, then named
    loop.components = (
        s.Component("v", s.Primitive(Universal.INTEGER, "INTEGER")),
        s.Component("next", loop, optional=True),
    )
    shape = C._shape(
        loop
    )  # terminates: the inner visit of Loop names it `#cycle` inside next's digest
    assert (
        shape == C._shape(loop) and shape.startswith("Sequence[-](v:") and shape.endswith(":-:O)")
    ), shape


def test_a_crash_is_a_row_never_an_exception():
    module = C.Module("s", "M", "M DEFINITIONS ::= BEGIN T ::= INTEGER END\n")
    real = C.inventory_digest

    def boom(lowered):
        raise KeyError("inventory")

    C.inventory_digest = boom
    try:
        row = C.census([module])["s/M"]
    finally:
        C.inventory_digest = real
    assert row == {"status": "refused", "stage": "crash", "message": "KeyError: 'inventory'"}, row
    assert C.classify(row, module.text).startswith("crash")
    assert C.census([module])["s/M"]["status"] == "compiled"


def test_every_vendored_module_that_parses_prints_and_reparses_to_itself():
    from bcir.frontends.asn1 import parse_module, print_module

    checked = 0
    for module in C.load_vendored():
        try:
            node = parse_module(module.text, module.key)
        except Exception:  # noqa: BLE001 -- a refusal the census records; the law is over the rest
            continue
        assert parse_module(print_module(node), module.key) == node, module.key
        checked += 1
    assert checked >= 40, checked  # the round-trip law, over real modules, not vacuously


def test_the_inventory_holds_what_an_open_type_resolves_to():
    def digest(setting: str, extensible: str = ", ...") -> str:
        return _digest(
            "C ::= TYPE-IDENTIFIER\n"
            f"o C ::= {{ {setting} IDENTIFIED BY {{ 1 2 }} }}\n"
            f"S C ::= {{ o{extensible} }}\n"
            "P ::= SEQUENCE { id C.&id({S}), v C.&Type({S}{@id}) }"
        )

    reference = digest("INTEGER")
    assert digest("INTEGER") == reference
    assert digest("BOOLEAN") != reference  # the object's type setting
    assert digest("INTEGER", "") != reference  # the set's extensibility


# --- asn1c's compiler tests ----------------------------------------------------------------------------------------


def _files(directory: str, texts: dict[str, bytes]) -> None:
    for name, octets in texts.items():
        with open(os.path.join(directory, name), "wb") as fh:
            fh.write(octets)


def _module(body: str, name: str = "M") -> bytes:
    return f"{name} DEFINITIONS ::= BEGIN {body} END\n".encode()


def test_an_exam_says_what_is_refused_and_what_its_authors_say_otherwise():
    """OK and SW are read and SE and NP are not, and a name that says nothing is of a file that is read. What is said of a
    refused one is recorded without its name. A byte order mark is no part of a text, another file no part of an exam, and
    the modules of one file are one set. Octets that are no UTF-8 are refused where the notation is, and not in a comment."""
    texts = {
        "1-OK.asn1": _module("IMPORTS B FROM N; A ::= B") + _module("B ::= INTEGER", "N"),
        "2-OK.asn1": _module("A ::= SEQUENCE { a BOOLEAN DEFAULT 1 }"),
        "3-SE.asn1": _module("A ::= B"),
        "4-SE.asn1": _module("A ::= INTEGER"),
        "5-SW.asn1": _module("A ::= INTEGER"),
        "6-NP.asn1": _module("garbage"),
        "7.asn1": b"\xef\xbb\xbf" + _module("A ::= INTEGER"),
        "8.txt": b"no module",
        "9-OK.asn1": _module("A ::= INTEGER") + b"-- \xe9\n",
        "9-SE.asn1": _module("A ::= INTEGER") + b"\xe9\n",
    }
    with tempfile.TemporaryDirectory() as tmp:
        _files(tmp, texts)
        sat = E.sit(tmp)
        assert (sat["files"], sat["apart"]) == (9, ["2-OK.asn1", "4-SE.asn1"]), sat
        assert sorted(sat["refused"]) == ["2-OK.asn1", "3-SE.asn1", "6-NP.asn1", "9-SE.asn1"]
        assert sat["refused"]["2-OK.asn1"].startswith("A.a: ")
        assert sat["refused"]["6-NP.asn1"].startswith("1:33: ")
        # Every octet of a file and its name are in the digest, and nothing else is.
        os.rename(os.path.join(tmp, "1-OK.asn1"), os.path.join(tmp, "1-SW.asn1"))
        renamed = E.sit(tmp)
        assert renamed["sha256"] != sat["sha256"]
        assert {**renamed, "sha256": sat["sha256"]} == sat
        os.rename(os.path.join(tmp, "1-SW.asn1"), os.path.join(tmp, "1-OK.asn1"))
        _files(tmp, {"8.txt": b"another", "7.asn1": texts["7.asn1"] + b"\n"})
        assert E.sit(tmp)["sha256"] != sat["sha256"]
        _files(tmp, {"7.asn1": texts["7.asn1"]})
        assert E.sit(tmp) == sat


def test_red_an_exam_without_a_file_and_one_of_too_many_octets_are_refused():
    with tempfile.TemporaryDirectory() as tmp:
        _files(tmp, {"a.txt": b""})
        _expect_corpus_error(lambda: E.sit(tmp), "has no .asn1 file")
        whole = _module("A ::= INTEGER")
        _files(tmp, {"a-OK.asn1": whole + b" " * ((1 << 20) - len(whole))})
        assert E.sit(tmp)["refused"] == {}
        _files(tmp, {"a-OK.asn1": whole + b" " * ((1 << 20) - len(whole) + 1)})
        _expect_corpus_error(lambda: E.sit(tmp), "a-OK.asn1", "1048576 octets")
        _files(tmp, {E.EXAM: b'{"schema": "another"}'})
        _expect_corpus_error(lambda: E.load_exam(tmp), "'another'", E.EXAM_SCHEMA)


def test_red_a_crash_is_said_of_its_file_and_the_others_are_asked():
    lower = importlib.import_module(
        "bcir.frontends.asn1.lower"
    )  # the package has a function of that name
    whole, crashed = lower.lower_modules, []

    def once(nodes):
        if not crashed:
            crashed.append(1)
            raise ValueError("no refusal")
        return whole(nodes)

    lower.lower_modules = once
    try:
        with tempfile.TemporaryDirectory() as tmp:
            _files(tmp, {f"{k}-OK.asn1": _module("A ::= INTEGER") for k in range(2)})
            assert E.sit(tmp)["refused"] == {"0-OK.asn1": "crash: ValueError: no refusal"}
    finally:
        lower.lower_modules = whole


def test_an_exam_is_held_to_its_record():
    """Another verdict, another reason, a verdict apart from asn1c's that has no clause and a clause where there is none to
    be decided are each a finding; so are other files, of which nothing else is said."""
    sat = {
        "files": 4,
        "sha256": "5a",
        "refused": {"a-SE": "one", "b-OK": "two"},
        "apart": ["b-OK", "c-SE"],
    }
    record = E.recorded(
        sat, {"schema": E.EXAM_SCHEMA, "about": "it", "apart": {"b-OK": "x", "d": "y"}}
    )
    assert record == {
        "schema": E.EXAM_SCHEMA,
        "about": "it",
        **sat,
        "apart": {"b-OK": "x", "c-SE": ""},
    }
    unsaid = "c-SE: no clause against asn1c's verdict, which is another"
    assert E.exam_problems(sat, record) == [unsaid]
    whole = {**record, "apart": {"b-OK": "x", "c-SE": "z"}}
    assert E.exam_problems(sat, whole) == []
    for change, said in (
        ({"refused": {"a-SE": "one"}}, ["b-OK: two (the record: read)"]),
        ({"refused": {**sat["refused"], "d-SE": "three"}}, ["d-SE: read (the record: three)"]),
        ({"refused": {"a-SE": "one", "b-OK": "2"}}, ["b-OK: two (the record: 2)"]),
        ({"apart": {"b-OK": "x"}}, [unsaid]),
        (
            {"apart": {**whole["apart"], "a-SE": "w"}},
            ["a-SE: a clause against asn1c's verdict, which is the same"],
        ),
        (
            {"sha256": "5b", "refused": {}},
            ["the 4 files are not the 4 that the record is made of"],
        ),
    ):
        assert E.exam_problems(sat, {**whole, **change}) == said, change


def test_the_tool_sits_the_exam_and_makes_its_record_again():
    """With `--update` the record is made again, but no clause is: the exam fails until each verdict that is not asn1c's
    has its own, which the next update keeps."""
    from bcir.tests import test_asn1_3gpp

    tool = test_asn1_3gpp._tool()
    if tool is None:
        return  # an installed wheel carries no tools

    def ran(*options: str) -> tuple[int, list[str]]:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = tool.main(["--exam", files, "--root", root, *options])
        return code, out.getvalue().splitlines()

    with tempfile.TemporaryDirectory() as files, tempfile.TemporaryDirectory() as root:
        path = os.path.join(root, E.EXAM)
        _files(files, {"a-OK.asn1": _module("A ::= B"), "b-SE.asn1": _module("A ::= B")})
        empty = {"files": 0, "sha256": "", "refused": {}, "apart": {}}
        tool._write_json(path, {"schema": E.EXAM_SCHEMA, "about": "it", **empty})
        other = "FAIL the 2 files are not the 0 that the record is made of"
        assert ran() == (1, [other])
        unsaid = "FAIL a-OK.asn1: no clause against asn1c's verdict, which is another"
        assert ran("--update") == (1, ["wrote EXAM.json: 2 files, 2 of them refused", unsaid])
        assert ran() == (1, [unsaid])
        record = E.load_exam(root)
        assert record["about"] == "it" and list(record["apart"]) == ["a-OK.asn1"]
        record["apart"]["a-OK.asn1"] = "B is assigned nowhere"
        tool._write_json(path, record)
        holds = "asn1c's exam: holds (2 files, 2 refused; 1 verdicts are not asn1c's, each with its clause)"
        assert ran() == (0, [holds])
        assert ran("--update") == (0, ["wrote EXAM.json: 2 files, 2 of them refused", holds])
        assert E.load_exam(root) == record


def test_the_exams_record_has_a_clause_for_each_verdict_that_is_not_asn1cs():
    record = E.load_exam()
    refused, apart = record["refused"], record["apart"]
    assert list(refused) == sorted(refused) and list(apart) == sorted(apart)
    assert re.fullmatch(r"[0-9a-f]{64}", record["sha256"], re.ASCII)
    assert {name for name in refused if E.is_to_be_read(name)} <= set(apart)
    for name, why in apart.items():
        assert (name in refused) == E.is_to_be_read(name), name
        assert re.search(r"\(X\.6\d\d (Annex )?[A-Z0-9][^)]*\)", why, re.ASCII), (name, why)
    for name, said in refused.items():
        assert said and not said.startswith("crash") and name not in said, (name, said)
    assert len(refused) > 50 and len(apart) - len(set(refused) & set(apart)) >= 1  # not vacuously


def test_ci_sits_the_exam_over_the_checkout_that_asn1c_is_built_from():
    """The job that fetches asn1c at its pin is the one that has its tests (L2), and there they are asked after."""
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    workflow = os.path.join(root, ".github", "workflows", "ci.yml")
    if not os.path.isfile(workflow):
        return  # an installed wheel carries no workflow
    with open(workflow, encoding="utf-8") as fh:
        jobs = re.split(r"\n  (?=[a-z][a-z0-9-]*:\n)", fh.read())
    asked = "run: python3 tools/asn1/corpus.py --exam build/compare/src/asn1c/tests/tests-asn1c-compiler\n"
    (job,) = [j for j in jobs if "corpus.py --exam" in j]
    assert job.startswith("compare-harness:") and asked in job
    assert job.index("--work build/compare --fetch --build --require-comparators") < job.index(
        asked
    )

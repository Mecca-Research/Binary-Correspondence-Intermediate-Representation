"""IF-1: the real-world grammar corpus (`bcir.frontends.asn1.corpus`).

Public protocol modules -- PKIX, CMS, S/MIME, the PKCS series, OCSP; SNMP, LDAP, Kerberos and
TSP by pin -- are the front end's conformance input. What is tested here:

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
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile

from bcir.frontends.asn1 import compile_module
from bcir.frontends.asn1 import corpus as C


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
        assert source["bytes"] > 0 and len(source["sha256"]) == 64, source["id"]
        assert source["modules"] and all(len(e["sha256"]) == 64 for e in source["modules"]), source[
            "id"
        ]
        assert source["url"] == f"https://www.rfc-editor.org/rfc/{source['id']}.txt"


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
                    row["status"] == "compiled" and row["types"] > 0 and len(row["digest"]) == 64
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


#: One module per construct rule, written for it: (expected construct, module text).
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
        "universal type redefined or imported (1988 PKIX practice)",
        "W DEFINITIONS ::= BEGIN\n  UniversalString ::= [UNIVERSAL 28] IMPLICIT OCTET STRING\nEND\n",
    ),
    (
        "IMPORTS FROM a module named by a DefinedValue (X.680 13.15)",
        "W DEFINITIONS ::= BEGIN\n  IMPORTS a FROM M m\n  B FROM N;\n  T ::= INTEGER\nEND\n",
    ),
    ("X.681 TYPE-IDENTIFIER", "W DEFINITIONS ::= BEGIN\n  C ::= TYPE-IDENTIFIER\nEND\n"),
    (
        "COMPONENTS OF (X.680 25.5)",
        "W DEFINITIONS ::= BEGIN\n  A ::= SEQUENCE { a INTEGER }\n  B ::= SEQUENCE { COMPONENTS OF A, b BOOLEAN }\nEND\n",
    ),
    (
        "X.681 object or object-set field of a class (&Field CLASS)",
        "W DEFINITIONS ::= BEGIN\n  K ::= CLASS {\n    &id INTEGER UNIQUE,\n    &Set K OPTIONAL\n  }\nEND\n",
    ),
    (
        "SEQUENCE value notation ({ identifier value, ... })",
        "W DEFINITIONS ::= BEGIN\n  S ::= SEQUENCE { a INTEGER, b BOOLEAN }\n  s S ::= { a 1, b TRUE }\nEND\n",
    ),
    (
        "TAGS without a tag default (a source defect)",
        "W\nDEFINITIONS TAGS ::=\nBEGIN\n  T ::= INTEGER\nEND\n",
    ),
    (
        "a comment wrapped onto a line without its -- (a source defect)",
        "W DEFINITIONS ::= BEGIN\n  T ::= INTEGER {\n    a (0),\n    -- a comment that runs on\n       past its line.\n    b (1) }\nEND\n",
    ),
)


def test_each_construct_rule_names_its_own_witness():
    for construct, text in _WITNESSES:
        row = _refused(text)
        assert row["status"] == "refused", (construct, row)
        assert C.classify(row, text) == construct, (construct, row, C.classify(row, text))
    parse_rules = {label for stage, label, _ in C.CONSTRUCTS if stage == "parse"}
    assert parse_rules == {construct for construct, _ in _WITNESSES}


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
    cyc_a = "A DEFINITIONS ::= BEGIN IMPORTS Y FROM B; X ::= INTEGER END\n"
    cyc_b = "B DEFINITIONS ::= BEGIN IMPORTS X FROM A; Y ::= INTEGER END\n"
    cycle = C.census([C.Module("s", "A", cyc_a), C.Module("s", "B", cyc_b)])
    assert cycle["s/A"]["message"] == "import cycle: s/A -> s/B -> s/A", cycle
    assert cycle["s/B"]["message"] == "imports A (s/A), which is refused", cycle
    named = {
        C.classify(row, "")
        for rows in (absent, broken, cycle)
        for row in rows.values()
        if row["stage"] == "import"
    }
    assert named == {
        label for stage, label, _ in C.CONSTRUCTS if stage == "import"
    }  # each import rule has its witness


# --- the type inventory ------------------------------------------------------------------------------------------


def _digest(body: str) -> str:
    return C.inventory_digest(
        compile_module(f"M DEFINITIONS AUTOMATIC TAGS ::= BEGIN\n{body}\nEND\n", "M")
    )


def test_the_inventory_digest_separates_what_differs_and_ignores_order():
    base = (
        "A ::= SEQUENCE { a [1] INTEGER, b BOOLEAN OPTIONAL, c SEQUENCE { z INTEGER } OPTIONAL,"
        " d INTEGER DEFAULT 3, ... }\nE ::= ENUMERATED { x(0), y(1) }\nL ::= SEQUENCE OF A"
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
        base.replace("b BOOLEAN", "c BOOLEAN"),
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

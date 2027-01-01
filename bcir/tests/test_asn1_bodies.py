"""IF-1S: the modules that ITU-T and ETSI publish, in the grammar corpus, and the one form of an earlier edition
that a module may be read with.

Neither body's text is in the tree: what the tree holds of a source is its pins, so the files read here are made
up in the tests, with modules of our own. What is tested:

* **A source is described as its body publishes it** -- ITU-T's files of modules, ETSI's archives of a
  deliverable and the files on its forge, each by a URL of that body and a pin, none of them vendored.
* **A source in parts is held to each pin** -- the number of its files, each file's length and digest, and what
  the files hold: modules and nothing else, no name twice.
* **An archive of files alone is read as its entry says** -- the files that it names, nothing that looks like a
  module passed over, and no document.
* **A file is read in the encoding that its source names**, and by no guess.
* **The tool fetches each part by its pin, and pins each part.**
* **An earlier form is refused unless it is named** -- X.680 51.8.3's, which X.880's module of 1994 writes: read
  under its name where the constraint is a user-defined one, and it says what the module says without it; a
  contents constraint, and what an EXCEPT leaves out, stay refused. The corpus names it for one module, and
  both command lines take the name.
* **A vendored file names its license as its RFC does** -- the Simplified BSD License, or the Revised BSD
  License of the RFCs since 2021.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import os
import re
import shutil
import tempfile
import zipfile

from bcir.frontends import threegpp as T
from bcir.frontends.asn1 import __main__ as driver
from bcir.frontends.asn1 import corpus as C
from bcir.frontends.asn1 import spec as A
from bcir.frontends.asn1.lexer import Asn1SyntaxError
from bcir.frontends.asn1.lower import compile_module
from bcir.frontends.asn1.parser import EARLIER, USER_DEFINED_BESIDE, parse_module
from bcir.frontends.asn1.printer import print_module
from bcir.tests import asn1_earlier_rows as rows

_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", ".."))

_ALPHA = "Alpha DEFINITIONS ::= BEGIN A ::= INTEGER END\n"
_BETA = "Beta { 1 2 3 } DEFINITIONS AUTOMATIC TAGS ::=\nBEGIN\n  B ::= BOOLEAN\nEND\n"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _pinned(name: str, text: str) -> dict:
    return {"name": name, "sha256": _sha(text.encode("utf-8"))}


def _refused(call, words: str, kind=C.CorpusError) -> None:
    try:
        call()
    except kind as exc:
        assert words in str(exc), (words, str(exc))
        return
    raise AssertionError(f"not refused: {words}")


# --- the manifest ------------------------------------------------------------------------------------------------

_ITU = re.compile(
    r"https://www\.itu\.int/wftp3/Public/t/fl/itu-t/([xq])/([xq]\d+)/[0-9A-Za-z-]+/[A-Za-z0-9-]+\.asn"
)
_DELIVERED = re.compile(
    r"https://www\.etsi\.org/deliver/etsi_[a-z]+/\d+_\d+/\d+/\d+\.\d+\.\d+_\d+/[a-z]+_\d+v\d+p0\.zip"
)
_FORGE = re.compile(
    r"https://forge\.etsi\.org/rep/[A-Za-z0-9_./-]+/-/raw/[0-9a-f]{40}/[A-Za-z0-9-]+\.asn"
)


def _bodies() -> list[dict]:
    """The sources that are neither an RFC nor a 3GPP specification."""
    sources = C.load_manifest()["sources"]
    return [s for s in sources if not re.fullmatch(r"(rfc|ts)\d+", s["id"])]


def test_a_source_is_described_as_its_body_publishes_it():
    """ITU-T's is a Recommendation's files of modules; ETSI's is a deliverable's archive of files, which has
    no document, or files on its forge at a commit that is named whole. None is vendored, and each says so."""
    bodies = _bodies()
    assert len(bodies) >= 5 and len({s["id"] for s in bodies}) == len(bodies)
    kinds = set()
    for s in bodies:
        assert s["vendored"] is False and "never vendored" in s["license"], s["id"]
        assert s.get("encoding", "utf-8") in A.ENCODINGS, s["id"]
        if re.fullmatch(r"[xq]\d+", s["id"]):
            kinds.add("ITU-T")
            assert s["title"].startswith("ITU-T ") and "ITU" in s["license"], s["id"]
            for part in s["parts"]:
                found = _ITU.fullmatch(part["url"])
                assert found and found.group(2) == s["id"] and found.group(1) == s["id"][0], part
        elif re.fullmatch(r"etsi\d+", s["id"]):
            kinds.add("ETSI's deliverables")
            assert s["title"].startswith("ETSI ") and _DELIVERED.fullmatch(s["url"]), s["id"]
            assert s["document"] is False and s["files"] and "marks" not in s, s["id"]
            assert 0 < s["bytes"] <= T.ARCHIVE_LIMIT and re.fullmatch(r"[0-9a-f]{64}", s["sha256"])
        else:
            kinds.add("ETSI's forge")
            assert s["id"].startswith("etsi-") and "BSD 3-Clause" in s["license"], s["id"]
            assert all(_FORGE.fullmatch(part["url"]) for part in s["parts"]), s["id"]
        for part in s.get("parts", ()):
            assert set(part) == {"url", "bytes", "sha256"} and part["bytes"] > 0, (s["id"], part)
            assert re.fullmatch(r"[0-9a-f]{64}", part["sha256"]), (s["id"], part)
        if "parts" in s:
            urls = [part["url"] for part in s["parts"]]
            assert len(set(urls)) == len(urls) >= 1 and "url" not in s and "bytes" not in s, s["id"]
    assert kinds == {"ITU-T", "ETSI's deliverables", "ETSI's forge"}


def test_the_census_has_what_the_bodies_publish():
    """Every module of theirs has its row; X.880's and the two TCAP recommendations' compile whole, and so do
    ETSI's ITS modules. What stays refused of ETSI's lawful interception names the module that is missing."""
    census = C.load_census()["all"]
    of = {s["id"]: [f"{s['id']}/{m['name']}" for m in s["modules"]] for s in _bodies()}
    assert all(key in census for keys in of.values() for key in keys)
    for sid in ("x880", "q773", "q775", "etsi-its"):
        assert of[sid] and all(census[key]["status"] == "compiled" for key in of[sid]), sid
    refused = {key: census[key] for key in of["etsi101671"] if census[key]["status"] != "compiled"}
    assert refused and all(row["stage"] == "import" for row in refused.values()), refused
    assert "TS101909201" in refused["etsi101671/HI2Operations"]["message"]


# --- a source in parts -------------------------------------------------------------------------------------------


def _in_parts(*texts: str, **more) -> tuple[dict, list[bytes]]:
    """A source of the files `texts`, pinned, and those files."""
    data = [text.encode("utf-8") for text in texts]
    parts = [
        {"url": f"https://www.itu.int/x/x999/1/F{k}.asn", "bytes": len(d), "sha256": _sha(d)}
        for k, d in enumerate(data)
    ]
    modules = [_pinned("Alpha", _ALPHA), _pinned("Beta", _BETA)]
    return {"id": "x999", "parts": parts, "modules": modules, **more}, data


def test_a_source_in_parts_is_held_to_each_pin():
    """Its files are as many as its pins, each of the pinned length and digest; they hold modules and nothing
    else, in the order of the files, and no name twice. A comment beside a module is no part of it."""
    source, data = _in_parts("-- the first\n" + _ALPHA, _BETA + "\n-- and no more\n")
    assert C.extract_source(source, data) == [
        C.Module("x999", "Alpha", _ALPHA),
        C.Module("x999", "Beta", _BETA),
    ]
    assert [C.part_file(source, k) for k in (0, 1)] == ["x999.1.asn", "x999.2.asn"]
    assert C.source_parts(source) == source["parts"]
    _refused(lambda: C.source_file(source), "x999: a source in parts is more than one file")
    _refused(lambda: C.extract_source(source, data[:1]), "x999: 1 files, not the pinned 2")
    _refused(
        lambda: C.extract_source(source, [data[0], data[1] + b"\n"]),
        f"x999: x999.2.asn: {len(data[1]) + 1} octets, not the pinned {len(data[1])}",
    )
    flipped = data[0].replace(b"first", b"fIrst")
    _refused(lambda: C.extract_source(source, [flipped, data[1]]), "x999: x999.1.asn: SHA-256 ")
    for texts, why in (
        ((_ALPHA, _ALPHA), "x999: two modules of one name: Alpha"),
        (("-- nothing\n", _BETA), "x999: x999.1.asn holds no module"),
        ((_ALPHA, "stray\n" + _BETA), "x999: x999.2.asn: 'stray' stands in no module"),
    ):
        wrong, files = _in_parts(*texts)
        _refused(lambda wrong=wrong, files=files: C.extract_source(wrong, files), why)
    one, file = _in_parts(_ALPHA + _BETA)  # a file may hold more than one
    assert [m.name for m in C.extract_source(one, file)] == ["Alpha", "Beta"]
    extra, files = _in_parts(_ALPHA, _BETA)
    extra["modules"] = extra["modules"][:1]
    _refused(lambda: C.extract_source(extra, files), "are not the pinned ['Alpha']")


# --- an archive of files alone -----------------------------------------------------------------------------------


def _archive(files: dict[str, bytes]) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as made:
        for name, data in files.items():
            made.writestr(name, data)
    return out.getvalue()


def _delivered(files: dict[str, bytes], named: list[str], **more) -> tuple[dict, bytes]:
    data = _archive(files)
    source = {
        "id": "etsi999",
        "url": "https://www.etsi.org/deliver/etsi_ts/999900_999999/999999/01.01.01_60/ts_999999v010101p0.zip",
        "document": False,
        "files": named,
        "bytes": len(data),
        "sha256": _sha(data),
        "modules": [_pinned("Alpha", _ALPHA), _pinned("Beta", _BETA)],
        **more,
    }
    return source, data


def test_an_archive_of_files_alone_is_read_as_its_entry_says():
    """The files that the entry names are read, in its order; a file that holds a module header and is not
    named is refused unless the entry says why it is left out; and there is no document, nor a mark."""
    files = {"Alpha,ver1.txt": _ALPHA.encode(), "Beta.asn": _BETA.replace("\n", "\r\n").encode()}
    source, data = _delivered(files, ["Alpha,ver1.txt", "Beta.asn"])
    assert [(m.name, m.text) for m in C.extract_source(source, data)] == [
        ("Alpha", _ALPHA),
        ("Beta", _BETA),
    ]
    assert C.source_file(source) == C.part_file(source, 0) == "etsi999.zip"
    only, data = _delivered(files, ["Alpha,ver1.txt"])
    only["modules"] = only["modules"][:1]
    _refused(
        lambda: C.extract_source(only, data),
        "etsi999: 'Beta.asn': a module header is not read, and not named with a reason",
    )
    only["left_out"] = [{"file": "Beta.asn", "why": "the same module as another source has it"}]
    assert [m.name for m in C.extract_source(only, data)] == ["Alpha"]
    only["left_out"].append({"file": "Gamma.asn", "why": "a file that the archive does not hold"})
    _refused(
        lambda: C.extract_source(only, data),
        "etsi999: 'Gamma.asn': a module header is named as left out, and is not there",
    )
    missing, data = _delivered(files, ["Alpha,ver1.txt", "Gamma.asn"])
    _refused(lambda: C.extract_source(missing, data), "etsi999: the archive has no file Gamma.asn")
    marked, data = _delivered(files, ["Alpha,ver1.txt", "Beta.asn"], marks="ASN1START")
    _refused(
        lambda: C.extract_source(marked, data),
        "etsi999: an archive without a document has nothing that is marked",
    )
    as_3gpp, data = _delivered(files, ["Alpha,ver1.txt", "Beta.asn"])
    del as_3gpp["document"]
    _refused(lambda: C.extract_source(as_3gpp, data), "etsi999: the archive holds 0 Word documents")
    with_doc, data = _delivered({**files, "ts_999999.docx": b"PK"}, ["Alpha,ver1.txt", "Beta.asn"])
    _refused(
        lambda: C.extract_source(with_doc, data),
        "etsi999: the archive holds a Word document, ts_999999.docx, and is read as one with a document",
    )
    inner = _archive({"Beta.asn": _BETA.encode()})
    nested, packed = _delivered(
        {"Alpha,ver1.txt": _ALPHA.encode(), "more.zip": inner},
        ["Alpha,ver1.txt", "more.zip/Beta.asn"],
    )
    assert [m.name for m in C.extract_source(nested, packed)] == ["Alpha", "Beta"]
    deep, data = _delivered({"outer.zip": _archive({"more.zip": inner})}, ["outer.zip/more.zip"])
    _refused(
        lambda: C.extract_source(deep, data), "etsi999: outer.zip/more.zip: an archive two deep"
    )
    _refused(lambda: T.held(b"no archive at all"), "not an archive of files", T.SpecError)
    kept, T.ARCHIVE_LIMIT = T.ARCHIVE_LIMIT, len(packed) - 1  # the bound that 3GPP's archives have
    try:
        _refused(
            lambda: C.extract_source(nested, packed),
            f"etsi999: an archive of {len(packed)} octets is over the {len(packed) - 1} bound",
        )
    finally:
        T.ARCHIVE_LIMIT = kept


def test_a_file_is_read_in_the_encoding_that_its_source_names():
    """UTF-8 where the source says nothing, and Windows-1252 where it says so, as ETSI's files are: a file
    that is neither is refused, and so is an encoding that is none of the two."""
    text = "-- see clause\u00a0D.5, \u201cas it says\u201d\n" + _ALPHA
    cp1252 = text.encode("cp1252")
    source, data = _delivered({"A.txt": cp1252, "B.txt": _BETA.encode()}, ["A.txt", "B.txt"])
    _refused(lambda: C.extract_source(source, data), "etsi999: A.txt is no UTF-8: ")
    named, data = _delivered(
        {"A.txt": cp1252, "B.txt": _BETA.encode()}, ["A.txt", "B.txt"], encoding="cp1252"
    )
    assert [m.text for m in C.extract_source(named, data)] == [_ALPHA, _BETA]
    assert A.file_modules("A.txt", cp1252, "cp1252") == [("Alpha", _ALPHA)]
    undefined, data = _delivered(
        {"A.txt": b"-- \x81\n" + _ALPHA.encode(), "B.txt": _BETA.encode()},
        ["A.txt", "B.txt"],
        encoding="cp1252",
    )
    _refused(lambda: C.extract_source(undefined, data), "etsi999: A.txt is no Windows-1252: ")
    other, data = _delivered(
        {"A.txt": cp1252, "B.txt": _BETA.encode()}, ["A.txt", "B.txt"], encoding="latin-1"
    )
    _refused(
        lambda: C.extract_source(other, data),
        "etsi999: 'latin-1' is no encoding that the files of a source are read in",
    )
    parts, files = _in_parts(text, _BETA, encoding="cp1252")
    files[0] = cp1252
    parts["parts"][0].update(bytes=len(cp1252), sha256=_sha(cp1252))
    assert [m.name for m in C.extract_source(parts, files)] == ["Alpha", "Beta"]
    assert sorted(A.ENCODINGS) == ["cp1252", "utf-8"]


# --- the tool ----------------------------------------------------------------------------------------------------


def _tool(name: str = "corpus.py"):
    """`tools/asn1/corpus.py`, or another tool beside it, or None where there is no checkout of it (an
    installed wheel)."""
    path = os.path.join(_ROOT, "tools", "asn1", name)
    if not os.path.isfile(path):
        return None
    spec = importlib.util.spec_from_file_location(f"bcir_asn1_bodies_{name[:-3]}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_tool_fetches_each_part_by_its_pin_and_pins_each():
    """Each file of a source in parts is asked for at its own URL, held to its own pin and kept under its
    own name; one that is there is not asked for again; a part that is not the pinned octets is refused by
    the name of its file, and nothing of it is kept. Pinning records each part and what the entry says of
    how a module is read."""
    tool = _tool()
    if tool is None:
        return
    source, data = _in_parts(_ALPHA, _BETA)
    source["modules"][0]["earlier"] = [USER_DEFINED_BESIDE]
    manifest = {"schema": C.MANIFEST_SCHEMA, "sources": [source]}
    served = {part["url"]: octets for part, octets in zip(source["parts"], data)}
    asked = []

    def urlopen(request, timeout):
        asked.append(request.full_url)
        assert request.get_header("User-agent") == "corpus-fetch/1" and timeout > 0
        return io.BytesIO(served[request.full_url])

    directory = tempfile.mkdtemp(prefix="bcir-asn1-bodies-")
    kept = tool.urllib.request.urlopen
    tool.urllib.request.urlopen = urlopen
    try:
        assert tool.fetch(directory, manifest) == ["x999"]
        assert asked == [part["url"] for part in source["parts"]]
        assert sorted(os.listdir(directory)) == ["x999.1.asn", "x999.2.asn"]
        assert tool._source_octets(directory, source) == data
        assert tool.fetch(directory, manifest) == [] and len(asked) == 2
        vendored, fetched = tool.sourced_modules(directory, manifest)
        assert vendored == [] and [m.key for m in fetched] == ["x999/Alpha", "x999/Beta"]
        assert fetched[0].earlier == (USER_DEFINED_BESIDE,) and fetched[1].earlier == ()
        os.remove(os.path.join(directory, "x999.2.asn"))
        _refused(lambda: tool._source_octets(directory, source), "x999: no x999.2.asn in ")
        served[source["parts"][1]["url"]] = data[1].replace(b"BOOLEAN", b"INTEGER")
        _refused(lambda: tool.fetch(directory, manifest), "x999: x999.2.asn: SHA-256 ")
        assert sorted(os.listdir(directory)) == ["x999.1.asn"]
        # pinning: what the directory holds becomes the pins, and the entry keeps how a module is read
        served[source["parts"][1]["url"]] = data[1]
        assert tool.fetch(directory, manifest) == ["x999"]
        root = tempfile.mkdtemp(prefix="bcir-asn1-bodies-root-")
        stale = json.loads(json.dumps(manifest))
        for part in stale["sources"][0]["parts"]:
            part.update(bytes=1, sha256="0" * 64)
        with open(os.path.join(root, C.MANIFEST), "w", encoding="utf-8") as fh:
            json.dump(stale, fh)
        assert tool.pin(directory, root)["sources"] == [source]
        with open(os.path.join(root, C.MANIFEST), encoding="utf-8") as fh:
            assert json.load(fh)["sources"] == [source]
        with open(os.path.join(root, C.MANIFEST), "w", encoding="utf-8") as fh:
            json.dump({**manifest, "sources": [{**source, "vendored": True}]}, fh)
        _refused(
            lambda: tool.pin(directory, root),
            "x999: a source in parts is fetched, and never vendored",
        )
        shutil.rmtree(root)
    finally:
        tool.urllib.request.urlopen = kept
        shutil.rmtree(directory)


# --- the form of an earlier edition ------------------------------------------------------------------------------


def test_an_earlier_form_is_refused_unless_it_is_named():
    """Every row is refused by X.680 51.8.3 as it stands. Under the form's name the rows with a user-defined
    constraint are read, and say what the same module says without that constraint; a contents constraint
    beside other elements, and what an EXCEPT leaves out, are refused under the name too."""
    read = 0
    for row in rows.ROWS:
        for earlier in (frozenset(), EARLIER):
            try:
                made = compile_module(row.text, "m", None, earlier)
            except Asn1SyntaxError as exc:
                assert rows.ALONE in str(exc) and not (earlier and row.read), (row.what, str(exc))
                continue
            assert earlier and row.read, row.what
            assert C.type_inventory(made) == C.type_inventory(compile_module(row.plain, "m")), (
                row.what
            )
            read += 1
    assert read == sum(row.read for row in rows.ROWS) >= 7 and read < len(rows.ROWS) - 3


def test_the_form_is_named_by_the_caller_and_by_nothing_else():
    """No form is read by default; a name that is none is the caller's mistake; a module that is printed
    reads back the same under the name; and a module that lacks the form says the same either way."""
    assert EARLIER == {USER_DEFINED_BESIDE} and USER_DEFINED_BESIDE == "X.680 51.8.3"
    row = rows.ROWS[0]
    assert parse_module(row.plain).earlier == frozenset()
    node = parse_module(row.text, "m", EARLIER)
    assert node.earlier == EARLIER and parse_module(print_module(node), "m", EARLIER) == node
    _refused(lambda: parse_module(print_module(node), "m"), rows.ALONE, Asn1SyntaxError)
    for name in ("X.680 51.8.4", "51.8.3", ""):
        _refused(
            lambda name=name: parse_module(row.plain, "m", {name}),
            f"no earlier reading is known as {name!a}",
            ValueError,
        )
    plain, named = compile_module(row.plain, "m"), compile_module(row.plain, "m", None, EARLIER)
    assert C.type_inventory(plain) == C.type_inventory(named)


def test_the_census_reads_a_module_as_its_entry_says():
    """A module's entry names the form, and the census reads that module with it and no other module: one
    that writes the form without an entry that names it is refused, and what imports it with it."""
    text = rows.ROWS[0].text
    user = "N DEFINITIONS ::= BEGIN IMPORTS T FROM M; U ::= T END\n"
    for earlier, status in (((USER_DEFINED_BESIDE,), "compiled"), ((), "refused")):
        modules = [C.Module("s", "M", text, earlier), C.Module("s", "N", user)]
        census = C.census(modules)
        assert [census[key]["status"] for key in ("s/M", "s/N")] == [status, status], census
    assert rows.ALONE in census["s/M"]["message"] and census["s/N"]["stage"] == "import"
    named = [
        f"{s['id']}/{m['name']}"
        for s in C.load_manifest()["sources"]
        for m in s["modules"]
        if "earlier" in m
    ]
    assert named == ["x880/Remote-Operations-Generic-ROS-PDUs"]
    entry = next(
        m
        for s in C.load_manifest()["sources"]
        for m in s["modules"]
        if m["name"] == "Remote-Operations-Generic-ROS-PDUs"
    )
    assert entry["earlier"] == [USER_DEFINED_BESIDE]
    assert C.load_census()["all"][named[0]]["status"] == "compiled"


# --- the command lines -------------------------------------------------------------------------------------------


def _said(call) -> tuple[int, str, str]:
    """What `call` returns, and what it wrote to stdout and stderr."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        status = call()
    return status, out.getvalue(), err.getvalue()


def test_the_command_lines_take_the_forms_name():
    """`python -m bcir.frontends.asn1 --earlier` and `tools/asn1/cli.py --earlier`: the module is refused as it
    stands and read under the form's name, printed and checked under it too; a name that is none is said to be
    none, and the option without a name is said to lack one."""
    row = rows.ROWS[0]
    directory = tempfile.mkdtemp(prefix="bcir-asn1-bodies-cli-")
    path = os.path.join(directory, "M.asn1")
    try:
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(row.text)
        named = ["--earlier", USER_DEFINED_BESIDE]
        for mode in ("--list", "--print", "--check"):
            status, out, err = _said(lambda mode=mode: driver.main([mode, path]))
            assert status == 1 and not out and rows.ALONE in err, (mode, err)
            status, out, err = _said(lambda mode=mode: driver.main([mode, *named, path]))
            assert status == 0 and not err and bool(out) == (mode != "--check"), (mode, out, err)
        status, out, _err = _said(lambda: driver.main(["--print", *named, path]))
        assert parse_module(out, "m", EARLIER) == parse_module(row.text, "m", EARLIER)
        status, out, err = _said(lambda: driver.main(["--earlier", "X.680 51.8.4", path]))
        assert (status, out, err) == (
            1,
            "",
            "bcir-asn1c: no earlier reading is known as 'X.680 51.8.4'\n",
        )
        status, out, err = _said(lambda: driver.main([path, "--earlier"]))
        assert (status, out, err) == (1, "", "bcir-asn1c: --earlier needs the name of a form\n")
        cli = _tool("cli.py")
        if cli is None:
            return
        layout = ["layout", "-m", path, "-t", "T", "--rule", "uper"]
        status, out, err = _said(lambda: cli.main(layout))
        assert status == 2 and not out and rows.ALONE in err, err
        status, out, err = _said(lambda: cli.main([*layout, *named]))
        assert status == 0 and not err and "T" in out, (out, err)
        status, out, err = _said(lambda: cli.main([*layout, "--earlier", "51.8.3"]))
        assert (status, out) == (2, "") and "no earlier reading is known as '51.8.3'" in err, err
        view = ["view", "-m", path, "-t", "S", "--rule", "coer", *named]
        assert _said(lambda: cli.main(view))[0] in (
            0,
            1,
        )  # read: a view of it, or a refusal that is the view's
    finally:
        shutil.rmtree(directory)


# --- the license of what is vendored -----------------------------------------------------------------------------

_STATEMENT = (
    "Copyright (c) 2025 IETF Trust and the persons identified as the document authors.\n"
    "Code Components extracted from this document must include {} text as described in\n"
    "Section 4.e of the Trust Legal Provisions and are provided without warranty.\n\n"
)


def test_a_vendored_file_names_the_license_as_its_rfc_does():
    """The Trust Legal Provisions call a Code Component's terms the Simplified BSD License, and since 2021 the
    Revised BSD License. A source's entry names one of the two, its files carry that name and no other, and
    pinning refuses an RFC whose own statement names the other one, or none."""
    vendored = [s for s in C.load_manifest()["sources"] if s["vendored"]]
    assert {C.source_license(s) for s in vendored} == set(C.LICENSES)
    for s in vendored:
        name = C.source_license(s)
        other = next(each for each in C.LICENSES if each != name)
        header = C.vendored_header(s)
        assert f"the {name} set forth" in header and other not in header, s["id"]
        assert (name == "Revised BSD License") == (s["id"] in ("rfc9654", "rfc9810")), s["id"]
    for wrong in ("", "a BSD License", " and ".join(C.LICENSES)):
        _refused(
            lambda wrong=wrong: C.source_license({"id": "rfc1", "license": wrong}),
            "rfc1: its license names ",
        )
    tool = _tool()
    if tool is None:
        return
    directory = tempfile.mkdtemp(prefix="bcir-asn1-bodies-license-")
    root = os.path.join(directory, "corpus")
    os.mkdir(root)
    try:
        for stated, entered, why in (
            ("Revised BSD License", "Revised BSD License", None),
            ("Simplified BSD License", "Simplified BSD License", None),
            (
                "Revised BSD License",
                "Simplified BSD License",
                "rfc99999: its text names the Revised BSD License, and its entry the Simplified BSD License",
            ),
            (
                "Simplified BSD License",
                "Revised BSD License",
                "rfc99999: its text names the Simplified BSD License, and its entry the Revised BSD License",
            ),
            (
                "GNU General Public License",
                "Revised BSD License",
                "rfc99999: no TLP 4.e Code Component",
            ),
        ):
            source = {
                "id": "rfc99999",
                "url": "https://www.rfc-editor.org/rfc/rfc99999.txt",
                "license": f"Code Components under the {entered}; vendored",
                "vendored": True,
                "bytes": 1,
                "sha256": "0" * 64,
                "modules": [],
            }
            with open(os.path.join(root, C.MANIFEST), "w", encoding="utf-8") as fh:
                json.dump({"schema": C.MANIFEST_SCHEMA, "sources": [source]}, fh)
            with open(os.path.join(directory, "rfc99999.txt"), "w", encoding="utf-8") as fh:
                fh.write(_STATEMENT.format(stated) + _BETA)
            if why:
                _refused(lambda: tool.pin(directory, root), why)
                continue
            pinned = tool.pin(directory, root)["sources"][0]
            assert pinned["year"] == 2025 and [m["name"] for m in pinned["modules"]] == ["Beta"]
            with open(os.path.join(root, "rfc99999", "Beta.asn1"), encoding="utf-8") as fh:
                written = fh.read()
            assert written == C.vendored_header(pinned) + _BETA and f"the {stated} set" in written
            assert [m.text for m in C.load_vendored(root)] == [written]
    finally:
        shutil.rmtree(directory)

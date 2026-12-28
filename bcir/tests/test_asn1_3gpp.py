"""IF-1: 3GPP's published modules in the grammar corpus (`bcir.frontends.threegpp`, `bcir.frontends.asn1.spec`).

3GPP reserves reproduction of its specifications: what the tree holds of them is pins and what BCIR says of
the text, so the documents read here are made up in the tests, with modules of our own. What is tested:

* **An archive is read as 3GPP publishes one, or refused by what is wrong with it** -- its length, its
  digest, its one Word document, each bound, and a document whose elements do not close.
* **A paragraph is the text that it shows** -- its breaks, hyphens, symbols and character references, without
  what was deleted or moved away.
* **The modules are the ones that are marked** -- in each of the three ways that specifications mark them, and
  in files beside the document -- and nothing that looks like one is passed over: a mark that is not known, an
  unclosed part, text in no module, a header that is not read are refusals that name it.
"""

from __future__ import annotations

import warnings
import zipfile

from bcir.frontends import threegpp as T
from bcir.frontends.asn1 import spec as A
from bcir.tests import word_fixtures as W


def _said(fn, *args, **kwargs) -> str:
    """What a refusal says; reading that is no refusal fails the test."""
    try:
        got = fn(*args, **kwargs)
    except T.SpecError as exc:
        return str(exc)
    raise AssertionError(f"read, not refused: {ascii(got)[:200]}")


def _with(name: str, value: int, fn, *args) -> str:
    """What is refused with the reader's bound `name` at `value`."""
    kept = getattr(T, name)
    setattr(T, name, value)
    try:
        return _said(fn, *args)
    finally:
        setattr(T, name, kept)


# --- the archive -------------------------------------------------------------------------------------------------


def _encrypted(archive: bytes) -> bytes:
    """The archive with its first file said to be encrypted, in both of the places that say so."""
    out = bytearray(archive)
    out[6] |= 1  # the local header's general purpose flag
    out[archive.index(b"PK\x01\x02") + 8] |= 1  # the central directory's
    return bytes(out)


def test_an_archive_is_refused_by_what_is_wrong_with_it():
    """Each archive that is not one Word document of text, with files beside it, is refused by name."""
    good = W.archive(W.p("text"))
    assert T.document_xml(good).count("text") == 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # zipfile warns of the name that is there twice
        twice = W.zipped({"a.txt": b"1", "b.txt": b"2"}).replace(b"b.txt", b"a.txt")
    damaged = W.zipped({"spec.docx": b"\x00" * 64}, zipfile.ZIP_STORED).replace(
        b"\x00" * 64, b"\x01" * 64
    )
    for archive, why in (
        (b"no archive", "not a 3GPP archive"),
        (W.zipped({}), "0 Word documents (.docx), not one: nothing"),
        (W.zipped({"25331.doc": b"x"}), "0 Word documents (.docx), not one: 25331.doc"),
        (
            W.zipped({"a.docx": b"x", "b.DOCX": b"y"}),
            "2 Word documents (.docx), not one: a.docx, b.DOCX",
        ),
        (twice, "two files of one name"),
        (damaged, "spec.docx: Bad CRC-32"),
        (_encrypted(good), "spec.docx: "),
        (
            W.zipped({"spec.docx": W.docx("")}, zipfile.ZIP_BZIP2),
            "packed by method 12, not deflated",
        ),
        (W.zipped({"spec.docx": b"x"}), "not a Word document: File is not a zip file"),
        (W.zipped({"spec.docx": W.zipped({"other.xml": b""})}), "it holds no word/document.xml"),
        (
            W.zipped({"spec.docx": W.zipped({"word/document.xml": b"\xe9"})}),
            "document.xml is no UTF-8",
        ),
        (W.archive("<!-- a comment -->"), "document.xml holds a declaration"),
    ):
        assert why in _said(T.document_xml, archive), (why, _said(T.document_xml, archive))
    assert "not the pinned octets" in _said(T.document_xml, good, "0" * 64)


def test_an_archives_bounds_hold_before_anything_is_unpacked():
    """The archive's octets, what its document unpacks to, its files and theirs: one over is refused."""
    body = W.p("text " * 100)
    good = W.archive(
        body, {"a.txt": b"x" * 40, "b.zip": W.zipped({"c.txt": b"y" * 40, "d.txt": b"z" * 40})}
    )
    xml = len(T.document_xml(good).encode())
    assert "over the" in _with("ARCHIVE_LIMIT", len(good) - 1, T.document_xml, good)
    assert "word/document.xml of" in _with("XML_LIMIT", xml - 1, T.document_xml, good)
    assert "3 files are over the 2 bound" in _with("FILES_LIMIT", 2, T.document_xml, good)
    assert "5 files" not in _with("FILES_LIMIT", 2, T.document_xml, good)
    names = {"a.txt": 40, "b.zip/c.txt": 40, "b.zip/d.txt": 40}
    assert {name: len(data) for name, data in T.attached(good).items()} == names
    # One bound for the files together, those in an archive among them.
    many = W.archive("", {f"{n}.txt": bytes(2000) for n in range(4)})
    assert "2.txt of 2000 octets is over the 1000 bound" in _with(
        "ARCHIVE_LIMIT", 5000, T.attached, many
    )
    inner = W.archive("", {"b.zip": W.zipped({f"{n}.txt": bytes(2000) for n in range(4)})})
    assert "2.txt of 2000 octets is over the 1000 bound" in _with(
        "ARCHIVE_LIMIT", 5000, T.attached, inner
    )
    more = W.archive(
        "", {"a.zip": W.zipped({"1": b"", "2": b""}), "b.zip": W.zipped({"3": b"", "4": b""})}
    )
    assert "4 files beside the document are over the 3 bound" in _with(
        "FILES_LIMIT", 3, T.attached, more
    )
    deep = W.archive("", {"b.zip": W.zipped({"c.zip": W.zipped({})})})
    assert "b.zip/c.zip: an archive two deep" in _said(T.attached, deep)


def test_a_document_whose_elements_do_not_close_is_refused():
    """Text would be lost without a word where a paragraph, a table or a deletion is left open or closed
    twice; a cell's span and a character reference are held to what they can be."""
    for body, why in (
        ("</w:p>", "closes a w:p that it does not open"),
        ("<w:p>", "ends inside a w:p"),
        ("</w:tbl>", "closes a w:tbl that it does not open"),
        ("<w:tbl>", "ends inside a w:tbl"),
        ("</w:del>" + W.p("lost"), "closes a w:del that it does not open"),
        ("<w:del>" + W.p("lost"), "ends inside a w:del"),
        ("<w:moveFrom>" + W.p("lost"), "ends inside a w:moveFrom"),
        ('<w:gridSpan w:val="-1"/>', "gives a cell the gridSpan '-1'"),
        (W.p("&#x110000;"), "names the character #x110000, which is none"),
        (W.p("&#55296;"), "names the character #55296, which is none"),
    ):
        said = _said(list, T.paragraphs(T.document_xml(W.archive(body))))
        assert why in said, (body, said)


def test_a_paragraph_is_the_text_that_it_shows():
    """Runs join, whatever the file has between them; a break is a line's end and a tab a space; a symbol is
    the character it shows, a space where that is not known; a character reference is its character; deleted
    and moved text is none, hidden text is; a paragraph within another stands before it and leaves it whole."""
    run = "<w:r>\n<w:t>{}</w:t>\n</w:r>".format
    symbol = '<w:r><w:sym w:font="Symbol" w:char="{}"/></w:r>'.format
    box = f"<w:p>{run('out')}<w:r><w:pict>{W.p('in', 'TextBox')}</w:pict></w:r>{run('side')}</w:p>"
    body = (
        f"<w:p>{run('a')}{run('b &lt; &#65;&#x42; &amp;lt;')}<w:r><w:br/></w:r>{run('c')}<w:r><w:tab/><w:cr/></w:r></w:p>"
        + f"<w:p>{symbol('F07B')}{symbol('f07d')}{symbol('F0B7')}<w:r><w:noBreakHyphen/></w:r></w:p>"
        + f"<w:p>{run('kept')}<w:del>{run('gone')}<w:r><w:tab/></w:r></w:del>{run('.')}</w:p>"
        + f"<w:moveFrom>{W.p('moved')}</w:moveFrom>"
        + box
        + '<w:p><w:pPr><w:pStyle w:val="A&amp;B"/></w:pPr><w:r><w:rPr><w:vanish/></w:rPr><w:t>hidden</w:t></w:r></w:p>'
        + "<w:p/>"
    )
    assert list(T.paragraphs(T.document_xml(W.archive(body)))) == [
        ("", "ab < AB &lt;\nc \n"),
        ("", "{} -"),
        ("", "kept."),
        ("", ""),
        ("TextBox", "in"),
        ("", "outside"),
        ("A&B", "hidden"),
        ("", ""),
    ]


# --- the modules that a document marks ---------------------------------------------------------------------------

#: Two modules of our own, a line each: one with an object identifier and a comment, one that takes from it.
_GAUGE = """\
Gauge-Reports { iso(1)
  example(99) }

DEFINITIONS AUTOMATIC TAGS ::=

BEGIN -- the END of a comment
Report ::= SEQUENCE { level INTEGER (0..7), ... }
END"""
_PANEL = """\
Panel-Reports DEFINITIONS AUTOMATIC TAGS ::= BEGIN
IMPORTS Report FROM Gauge-Reports;
Panel ::= SEQUENCE OF Report
END"""
_BOTH = [("Gauge-Reports", _GAUGE + "\n"), ("Panel-Reports", _PANEL + "\n")]
_START, _STOP = W.p("-- ASN1START", "PL"), W.p("-- ASN1STOP", "PL")


def _lines(text: str, style: str = "PL") -> str:
    """A text as a document sets it, a paragraph to a line."""
    return "".join(W.p(line, style) for line in text.split("\n"))


def _read(body: str, marks: str | None, **kwargs) -> list[tuple[str, str]]:
    beside = kwargs.pop("beside", None)
    return A.modules(W.archive(body, beside), marks, **kwargs)


def test_each_way_of_marking_gives_the_same_modules():
    """The same two modules between ASN1START and ASN1STOP, in parts and whole; in the style PL, a line of
    theirs in another; between hidden marks, interrupted; and in files beside the document."""
    prose = W.p("Prose that names DEFINITIONS and the END of a module, -- ASN1START in it.")
    head, tail = _GAUGE.split("\nReport")
    comment = _lines("-- ****\n-- what the module is for\n-- ****")
    marked = (
        prose
        + _START + comment + _lines(head) + _STOP
        + prose
        + _START + _lines("Report" + tail) + _STOP
        + _START + _lines(_PANEL) + comment + _STOP
        + prose
    )  # fmt: skip
    assert _read(marked, "ASN1START") == _BOTH
    styled = (
        prose
        + W.p("9.2.1.4", "PL")  # a table's cell in the same style, no part of what follows
        + W.p("a cell")
        + comment
        + _lines(head)
        + W.p("Report" + tail.split("\n")[0])  # the line that lost the style
        + _lines("END")
        + prose
        + _lines(
            _PANEL.replace("END", "END -\u2013 of Panel-Reports")
        )  # its comment's dash misprinted
    )
    assert _read(styled, "PL") == _BOTH
    assert (
        _read(prose + W.p(_PANEL.replace("\n", "</w:t><w:br/><w:t>"), "PL") + prose, "PL")
        == _BOTH[1:]
    )
    hidden = (
        prose
        + _lines(".$" + head, "Source")
        + W.p(".#", "Source") + prose + W.p(".$", "Source")
        + _lines(("Report" + tail).removesuffix("END") + ".#END", "Source")
        + prose
        + _lines(".$" + _PANEL.removesuffix("END") + ".#END")
    )  # fmt: skip
    assert _read(hidden, ".$") == _BOTH
    files = {"gauge.asn": _GAUGE.replace("\n", "\r\n"), "more.zip": W.zipped({"panel.asn": _PANEL})}
    named = ("gauge.asn", "more.zip/panel.asn")
    assert _read(prose, None, files=named, beside=files) == _BOTH


def test_an_example_is_no_module_and_a_mark_that_is_not_known_is_refused():
    """A part that an example's mark opens is passed over, however it closes; a comment that names a mark in
    some other spelling is refused, whatever it was meant to be."""
    example = W.p("-- /bad example/ ASN1START   -- Later release") + _lines("Thing ::= NULL")
    whole = _START + _lines(_PANEL) + _STOP
    for closed in (W.p("-- /example/ ASN1STOP"), _STOP, ""):
        assert _read(example + closed + whole + example + closed, "ASN1START") == _BOTH[1:]
    for mark in (
        "-- ASN1STOP of the module",
        "--ASN1START--",
        "-- [example] ASN1START",
        "-- TAG, ASN1STOP",
    ):
        assert "is no mark that is known" in _said(_read, whole + W.p(mark), "ASN1START"), mark


def test_a_part_ends_at_its_stop_or_with_its_module():
    """A part that no ASN1STOP closes is read to its module's END, at the document's end and before the
    next part, and refused where no module ends in it; an ASN1STOP closes one part, once."""
    after = W.p("9.5 The clause after it") + W.p("prose")
    opened = _START + _lines(_PANEL) + after
    assert _read(opened, "ASN1START") == _BOTH[1:]
    assert _read(opened + _START + _lines(_GAUGE) + _STOP, "ASN1START") == _BOTH[::-1]
    cut = _START + _lines(_PANEL.removesuffix("END")) + after
    for body in (cut, cut + _START + _lines("END") + _STOP):
        assert "has no ASN1STOP, and no module ends in it" in _said(_read, body, "ASN1START")
    assert "closes a part that no ASN1START opens" in _said(_read, _STOP, "ASN1START")
    assert "closes a part that no ASN1START opens" in _said(
        _read, _START + _lines(_PANEL) + _STOP + _STOP, "ASN1START"
    )


def test_marked_text_is_modules_and_nothing_else():
    """Around the modules that are marked stand white space and comments; anything else is quoted. A module
    has a name, a BEGIN and an END."""
    loose = "Loose ::= INTEGER"
    for text, why in (
        (f"{loose}\n{_PANEL}", "'Loose ::= INTEGER' stands in no module"),
        (f"{_PANEL}\n-- a comment\n{loose}", "'Loose ::= INTEGER' stands in no module"),
        (f"{_PANEL} {loose}", "'Loose ::= INTEGER' stands in no module"),
        ("DEFINITIONS ::= BEGIN END", "a module header without a name"),
        ("9.3 Panel-Reports DEFINITIONS ::= BEGIN END", "stands in no module"),
        ("Panel-Reports DEFINITIONS ::= IMPORTS; END", "Panel-Reports has no BEGIN"),
        ("Panel-Reports DEFINITIONS ::= BEGIN -- END", "Panel-Reports has no END"),
        ("Panel-Reports DEFINITIONS ::= BEGIN APP-END END-ED", "Panel-Reports has no END"),
    ):
        said = _said(_read, _START + _lines(text) + _STOP, "ASN1START")
        assert why in said and said.startswith("the document: "), (text, said)
    assert "module.asn: 'Loose ::= INTEGER' stands" in _said(
        _read, "", None, files=["module.asn"], beside={"module.asn": loose}
    )


def test_a_hidden_mark_stands_only_where_it_marks_something():
    """ ".$name" opens one module at a time, ".#" and ".$" interrupt and resume it, ".#END" closes it."""
    one = _lines(".$" + _PANEL.removesuffix("END") + ".#END")
    opened = _lines(".$" + _PANEL.removesuffix("\nEND"))
    for body, why in (
        (
            opened + one,
            "'.$Panel-Reports DEFINITIONS AUTOMATIC TAGS ::= BEGIN' opens a module inside",
        ),
        (one + W.p(".#"), "'.#' stands where it marks nothing"),
        (one + W.p(".#END"), "'.#END' stands where it marks nothing"),
        (one + W.p(".$"), "'.$' stands where it marks nothing"),
        (opened + W.p(".$"), "'.$' stands where it marks nothing"),
        (opened + W.p(".#") + W.p(".#END"), "'.#END' stands where it marks nothing"),
        (opened, "the document ends inside a module"),
    ):
        said = _said(_read, body, ".$")
        assert why in said, (why, said)
    assert "the document ends inside a module" in _said(_read, _lines(_PANEL[:-3]), "PL")


def test_a_module_header_that_is_not_read_is_named_with_a_reason_or_refused():
    """What the archive holds of a module header is accounted for: a module that the document prints and
    does not mark, a header without a name, a file beside the document -- each is read, or named as left
    out as often as it is there, and nothing is named that is not there."""
    whole = _START + _lines(_PANEL) + _STOP
    nameless = W.p("G.2 Messages") + _lines("DEFINITIONS IMPLICIT TAGS ::=\n")
    example = _lines(_GAUGE)
    beside = {"old.txt": _PANEL, "read.me": "The modules of old.txt, without DEFINITIONS."}
    unread = "a module header is not read, and not named with a reason"
    body = whole + example + nameless + nameless
    for left_out, said in (
        ((), f"'', 'Gauge-Reports', 'old.txt': {unread}"),
        (("", "", "Gauge-Reports"), f"'old.txt': {unread}"),
        (("", "Gauge-Reports", "old.txt"), f"'': {unread}"),
        (
            ("", "", "Gauge-Reports", "old.txt", "read.me"),
            "'read.me': a module header is named as left out",
        ),
        (
            ("", "", "Gauge-Reports", "Gauge-Reports", "old.txt"),
            "'Gauge-Reports': a module header is named as",
        ),
    ):
        got = _said(_read, body, "ASN1START", left_out=left_out, beside=beside)
        assert got.startswith(said), (left_out, got)
    left_out = ("", "", "Gauge-Reports", "old.txt")
    assert _read(body, "ASN1START", left_out=left_out, beside=beside) == _BOTH[1:]
    # A module that is read where it is marked and printed again elsewhere is a header that is not read.
    assert _said(_read, whole + _lines(_PANEL), "ASN1START") == f"'Panel-Reports': {unread}"
    # Beside the files that are read, the document's own prints are not.
    files = {"panel.asn": _PANEL, "other.asn": _GAUGE}
    assert _said(_read, "", None, files=["panel.asn"], beside=files) == f"'other.asn': {unread}"
    assert _said(
        _read, _lines(_PANEL), None, files=["panel.asn"], beside={"panel.asn": _PANEL}
    ).startswith("'Panel-Reports': ")


def test_each_file_that_is_named_is_there_and_holds_modules():
    for files, beside, why in (
        (["gone.asn"], {}, "the archive has no file gone.asn"),
        (["empty.asn"], {"empty.asn": "-- nothing"}, "empty.asn holds no module"),
        (["latin.asn"], {"latin.asn": b"-- \xe9"}, "latin.asn is no UTF-8"),
        (
            ["a.asn", "b.asn"],
            {"a.asn": _PANEL, "b.asn": _PANEL},
            "two modules of one name: Panel-Reports",
        ),
    ):
        assert why in _said(_read, "", None, files=files, beside=beside), why
    twice = _START + _lines(_PANEL + "\n" + _PANEL) + _STOP
    assert "two modules of one name: Panel-Reports" in _said(_read, twice, "ASN1START")


def test_a_header_far_below_its_name_has_none():
    """How far above DEFINITIONS a name is looked for is bounded, from the start of a line."""
    apart = f"Panel-Reports\n{' ' * 5000}\nDEFINITIONS ::= BEGIN END"
    assert A.headers("Panel-Reports\nDEFINITIONS ::=\n" + apart) == ["Panel-Reports", ""]

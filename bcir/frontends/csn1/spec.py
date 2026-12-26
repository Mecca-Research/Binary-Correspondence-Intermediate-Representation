"""IF-13: the CSN.1 descriptions of a 3GPP specification, out of the archive 3GPP publishes.

A specification is fetched as its archive (`24007-k10.zip`, `44060-j00.zip`), pinned by length and
SHA-256, and never vendored: 3GPP's copyright notice reserves reproduction, so the tree holds the
pins and the census, and the text is read where it is fetched. The archive holds one Word document;
its `word/document.xml` is read here as text, by a tokenizer that knows the handful of WordprocessingML
elements that carry text -- nothing in it is executed, and nothing outside that member is opened.

A CSN.1 description is set in a table, one cell or several, and continued across rows where it
spans a page, or (TS 24.008) in paragraphs of a CSN.1 style; a table is a CSN.1 block when one of its cells holds a definition ("::="), and the
block's text is the paragraphs of the cells standing where a defining cell stands, in document
order (`blocks`). Three things in the Word file are not the
characters they show, and each is read as the character it shows:

* a brace drawn from the Symbol font (`<w:sym w:font="Symbol" w:char="F07B"/>`) is "{" -- the
  specifications set some opening braces that way, and dropping them unbalances the description;
* a line break inside a paragraph (`<w:br/>`, `<w:cr/>`) is a line break, and a tab a space;
* a non-breaking hyphen is "-".

Text that was deleted or moved away (`w:delText`, `w:moveFrom`) is not text of the document.
"""

from __future__ import annotations

import hashlib
import io
import re
import zipfile
from dataclasses import dataclass

#: The most a specification's archive, its document and its document.xml may hold.
ARCHIVE_LIMIT = 64 << 20
XML_LIMIT = 96 << 20

#: Symbol-font characters as the character they show (the Private Use Area spelling Word records).
_SYMBOL = {"F07B": "{", "F07D": "}", "F07C": "|", "F03C": "<", "F03E": ">"}

_TOKEN = re.compile(r"<(/?)(w:[A-Za-z]+)((?:[^>\"']|\"[^\"]*\"|'[^']*')*?)(/?)>|<[^>]*>|([^<]+)")
_ATTR = re.compile(r"([A-Za-z:]+)=\"([^\"]*)\"")
_ENTITY = re.compile(r"&(#x[0-9A-Fa-f]+|#[0-9]+|lt|gt|amp|quot|apos);")
_NAMED = {"lt": "<", "gt": ">", "amp": "&", "quot": '"', "apos": "'"}


class SpecError(ValueError):
    """An archive refused: not the pinned octets, not one Word document, over a bound."""


@dataclass(frozen=True)
class Block:
    """One CSN.1 table: its text, and the heading (clause) it stands under."""

    index: int
    clause: str
    text: str


def _unescape(text: str) -> str:
    def one(m):
        e = m.group(1)
        if e.startswith("#x"):
            return chr(int(e[2:], 16))
        if e.startswith("#"):
            return chr(int(e[1:]))
        return _NAMED[e]

    return _ENTITY.sub(one, text)


def document_xml(archive: bytes, sha256: str | None = None) -> str:
    """The `word/document.xml` of the one Word document in a 3GPP archive, held to `sha256`."""
    if len(archive) > ARCHIVE_LIMIT:
        raise SpecError(f"an archive of {len(archive)} octets is over the {ARCHIVE_LIMIT} bound")
    if sha256 is not None and hashlib.sha256(archive).hexdigest() != sha256:
        raise SpecError(
            f"the archive is not the pinned octets ({hashlib.sha256(archive).hexdigest()})"
        )
    try:
        outer = zipfile.ZipFile(io.BytesIO(archive))
        docs = [i for i in outer.infolist() if i.filename.lower().endswith(".docx")]
        if len(docs) != 1 or docs[0].file_size > ARCHIVE_LIMIT:
            raise SpecError(
                f"the archive holds {len(docs)} Word documents, not one within the bound"
            )
        inner = zipfile.ZipFile(io.BytesIO(outer.read(docs[0])))
        info = inner.getinfo("word/document.xml")
        if info.file_size > XML_LIMIT:
            raise SpecError(
                f"document.xml of {info.file_size} octets is over the {XML_LIMIT} bound"
            )
        data = inner.read(info)
    except (zipfile.BadZipFile, KeyError, OSError) as exc:
        raise SpecError(f"not a 3GPP archive: {exc}") from exc
    if len(data) > XML_LIMIT:
        raise SpecError("document.xml is over its bound")
    return data.decode("utf-8")


def _defines(text: str) -> bool:
    """Whether a cell holds a definition: "::=", or the specifications' own spellings of it with a
    space or a no-break space between the colons ("< name > : :=", "< name > :: =")."""
    return re.search(r"::=|:\s+:\s*=|::\s+=", text) is not None


def blocks(xml: str) -> list[Block]:
    """Every CSN.1 block of a document, in order, each under the last heading before it.

    Within a table, a cell is part of the block when it stands where a defining cell stands: the
    same first grid column and the same span. A description continued over rows keeps its column,
    while a bit diagram beside it (one column per bit) or a field's explanation in the next column
    does not -- they are the table's other content, never CSN.1.

    Outside a table, a block is a run of paragraphs in a CSN.1 paragraph style (TS 24.008's
    "CSN1-noborder"), with the unstyled paragraphs between two of them -- the lines of a description
    the style was not applied to -- and never one after the last."""
    out: list[Block] = []
    depth = 0  # tables open (a table may hold another)
    skip = 0  # inside w:moveFrom
    in_text = False
    style = ""
    para: list[str] = []
    heading = ""
    cells: list[tuple[int, int, str]] = []  # (first grid column, span, text) of the outer table
    cell: list[str] = []
    column = span = 0
    run: list[str] = []  # CSN.1 paragraphs outside a table (a "CSN1" paragraph style)
    kept = 0  # how much of `run` ends on a CSN.1 paragraph

    def flush():
        nonlocal run, kept
        text_ = "\n".join(run[:kept])
        if kept and _defines(text_):
            out.append(Block(len(out), heading, text_))
        run, kept = [], 0

    for m in _TOKEN.finditer(xml):
        close, tag, attrs, empty, text = m.groups()
        if text is not None:
            if in_text and not skip:
                para.append(_unescape(text))
            continue
        if tag is None:
            continue
        if tag == "w:moveFrom":
            skip += -1 if close else (0 if empty else 1)
            continue
        if tag == "w:t":
            in_text = not close and not empty
            continue
        if close:
            if tag == "w:p":
                line = "".join(para)
                if depth:
                    cell.append(line)
                elif style.lower().startswith("csn1"):
                    run.append(line)
                    kept = len(run)
                elif style == "" and run:
                    run.append(line)  # kept only if a CSN.1 paragraph follows it
                else:
                    flush()
                    if style.lower().startswith("heading") or re.fullmatch(r"H\d", style):
                        heading = " ".join(line.split())
                para, style = [], ""
            elif tag == "w:tc" and depth == 1:
                cells.append((column, span, "\n".join(cell)))
                column += span
                cell = []
            elif tag == "w:tbl":
                depth -= 1
                if depth == 0:
                    places = {(c, n) for c, n, t in cells if _defines(t)}
                    if places:
                        joined = "\n".join(t for c, n, t in cells if (c, n) in places)
                        out.append(Block(len(out), heading, joined))
                    cells = []
            continue
        if tag == "w:tbl":
            if depth == 0:
                flush()
            depth += 1
        elif tag == "w:tr" and depth == 1:
            column = 0
        elif tag == "w:tc" and depth == 1:
            span, cell = 1, []
        elif tag == "w:gridSpan" and depth == 1:
            span = int(dict(_ATTR.findall(attrs)).get("w:val", "1") or 1)
        elif tag == "w:gridBefore" and depth == 1:
            column += int(dict(_ATTR.findall(attrs)).get("w:val", "0") or 0)
        elif tag == "w:p":
            para, style = [], ""
        elif tag == "w:pStyle":
            style = dict(_ATTR.findall(attrs)).get("w:val", "")
        elif skip:
            continue
        elif tag in ("w:br", "w:cr"):
            para.append("\n")
        elif tag == "w:tab":
            para.append(" ")
        elif tag == "w:noBreakHyphen":
            para.append("-")
        elif tag == "w:sym":
            a = dict(_ATTR.findall(attrs))
            para.append(_SYMBOL.get(a.get("w:char", "").upper(), " "))
    flush()
    return out


def read(archive: bytes, sha256: str | None = None) -> list[Block]:
    """The CSN.1 blocks of a 3GPP archive."""
    return blocks(document_xml(archive, sha256))

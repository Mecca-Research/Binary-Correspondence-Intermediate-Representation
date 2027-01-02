"""A specification as 3GPP publishes it: an archive of one Word document and, for some, files beside it.

`https://www.3gpp.org/ftp/Specs/archive/38_series/38.331/38331-j50.zip` is TS 38.331 V19.5.0. 3GPP
reserves reproduction of its specifications, so an archive is fetched by its pinned length and SHA-256 and
read where it was fetched; the tree holds pins and what BCIR says of the text, never the text. The corpora
that read specifications read them here, so that a paragraph is one text to both: CSN.1's descriptions
(IF-13, `csn1/spec.py`) and the ASN.1 modules (IF-1, `asn1/spec.py`).

The document is `word/document.xml` of the archive's one `.docx`, read as text by a tokenizer that knows the
handful of WordprocessingML elements that carry text or a table's structure (`walk`). Nothing in an archive
is executed or written anywhere, and nothing outside it is opened. What the Word file holds is read as the
character that it shows:

* a character drawn from the Symbol font (`<w:sym w:font="Symbol" w:char="F07B"/>`) is that character --
  the specifications set some braces so, and dropping one unbalances what it stands in -- and a space where
  `_SYMBOL` does not name it;
* a line break inside a paragraph (`<w:br/>`, `<w:cr/>`) is a line break, and a tab a space;
* a non-breaking hyphen is "-", and a character reference is its character.

Text that was deleted or moved away (`w:del`, `w:moveFrom`) is not text of the document; hidden text is (TS
29.002 marks its modules with it). An archive that is not as described here is refused by what is wrong with
it (`SpecError`): each bound is held where the octets are read, never after.
"""

from __future__ import annotations

import hashlib
import io
import re
import zipfile
import zlib
from collections.abc import Iterator

__all__ = [
    "ARCHIVE_LIMIT",
    "FILES_LIMIT",
    "XML_LIMIT",
    "SpecError",
    "attached",
    "document_xml",
    "paragraphs",
    "walk",
]

#: The most octets that an archive, its document, and all the files beside it together may hold.
ARCHIVE_LIMIT = 64 << 20
#: The most octets that the document's `word/document.xml` may hold.
XML_LIMIT = 96 << 20
#: The most files that an archive may hold, those of the archives in it counted.
FILES_LIMIT = 4096

#: Symbol-font characters as the character they show (the Private Use Area spelling Word records).
_SYMBOL = {"F07B": "{", "F07D": "}", "F07C": "|", "F03C": "<", "F03E": ">"}

#: An element that carries text or structure, with the text that follows its tag; every other tag is passed
#: over. An attribute's value holds no "<" (XML 1.0 [10]), so that no tag is looked for past the next one.
_TOKEN = re.compile(
    r"<(/?)w:(p|t|pStyle|tbl|tr|tc|gridSpan|gridBefore|br|cr|tab|noBreakHyphen|sym|moveFrom|del)(?=[\s/>])"
    r"((?:[^<>\"']|\"[^\"<]*\"|'[^'<]*')*?)(/?)>([^<]*)"
)
_ATTR = re.compile(r"([A-Za-z:]+)=\"([^\"]*)\"")
_ENTITY = re.compile(r"&(#x[0-9A-Fa-f]{1,6}|#[0-9]{1,7}|lt|gt|amp|quot|apos);")
_NAMED = {"lt": "<", "gt": ">", "amp": "&", "quot": '"', "apos": "'"}

#: What reading a member of an archive that is damaged, encrypted or packed some other way raises.
_UNREADABLE = (zipfile.BadZipFile, KeyError, OSError, RuntimeError, EOFError, zlib.error)


class SpecError(ValueError):
    """An archive refused: not the pinned octets, not one Word document, over a bound, not as it is read."""


def _unescape(text: str) -> str:
    def one(m):
        e = m.group(1)
        if not e.startswith("#"):
            return _NAMED[e]
        code = int(e[2:], 16) if e.startswith("#x") else int(e[1:])
        if code > 0x10FFFF or 0xD800 <= code < 0xE000:
            raise SpecError(f"document.xml names the character {e}, which is none")
        return chr(code)

    return _ENTITY.sub(one, text) if "&" in text else text


def _opened(octets: bytes, what: str) -> tuple[zipfile.ZipFile, list[zipfile.ZipInfo]]:
    """An archive and what it lists: files of distinct names, no more of them than `FILES_LIMIT`."""
    try:
        archive = zipfile.ZipFile(io.BytesIO(octets))
        listed = [i for i in archive.infolist() if not i.is_dir()]
    except _UNREADABLE as exc:
        raise SpecError(f"{what}: {exc}") from exc
    if len(listed) > FILES_LIMIT:
        raise SpecError(f"{what}: {len(listed)} files are over the {FILES_LIMIT} bound")
    if len({i.filename for i in listed}) != len(listed):
        raise SpecError(f"{what}: two files of one name")
    return archive, listed


def _member(archive: zipfile.ZipFile, info: zipfile.ZipInfo, limit: int) -> bytes:
    """A file of an archive, within `limit` octets: by the size that is declared before anything is
    unpacked, and what is unpacked is never more than that size. `zipfile` stops there for a file that is
    stored or deflated, which 3GPP's are; the other packings it unpacks a piece at a time, however large
    the piece turns out."""
    if info.file_size > limit:
        raise SpecError(f"{info.filename} of {info.file_size} octets is over the {limit} bound")
    if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
        raise SpecError(f"{info.filename} is packed by method {info.compress_type}, not deflated")
    try:
        return archive.read(info)
    except _UNREADABLE as exc:
        raise SpecError(f"not a 3GPP archive: {info.filename}: {exc}") from exc


def _within(archive: bytes) -> None:
    """Refuse an archive over the bound, before it is hashed or opened: with a document or without."""
    if len(archive) > ARCHIVE_LIMIT:
        raise SpecError(f"an archive of {len(archive)} octets is over the {ARCHIVE_LIMIT} bound")


def _document(archive: bytes, sha256: str | None):
    """The archive, held to its bound and to `sha256` before it is opened, what it lists, and its document."""
    _within(archive)
    if sha256 is not None and hashlib.sha256(archive).hexdigest() != sha256:
        raise SpecError(
            f"the archive is not the pinned octets ({hashlib.sha256(archive).hexdigest()})"
        )
    outer, listed = _opened(archive, "not a 3GPP archive")
    docs = [i for i in listed if i.filename.lower().endswith(".docx")]
    if len(docs) != 1:
        held = ", ".join(sorted(i.filename for i in listed)[:4]) or "nothing"
        raise SpecError(f"the archive holds {len(docs)} Word documents (.docx), not one: {held}")
    return outer, listed, docs[0]


def document_xml(archive: bytes, sha256: str | None = None) -> str:
    """The `word/document.xml` of the one Word document in a 3GPP archive, held to `sha256`."""
    outer, _listed, doc = _document(archive, sha256)
    inner, _parts = _opened(_member(outer, doc, ARCHIVE_LIMIT), "not a Word document")
    try:
        info = inner.getinfo("word/document.xml")
    except KeyError as exc:
        raise SpecError("not a Word document: it holds no word/document.xml") from exc
    try:
        xml = _member(inner, info, XML_LIMIT).decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SpecError(f"document.xml is no UTF-8: {exc}") from exc
    if "<!" in xml:  # an entity, a comment or a CDATA section: text that `walk` would read past
        raise SpecError("document.xml holds a declaration, which a Word document has none of")
    return xml


def attached(archive: bytes) -> dict[str, bytes]:
    """The files beside the document, by name, and those of an archive beside it as `archive/file`: all
    of them, within one bound. An archive inside such an archive is refused, not passed over."""
    outer, listed, doc = _document(archive, None)
    return _beside(outer, listed, doc)


def held(archive: bytes) -> dict[str, bytes]:
    """The files of an archive that holds no document, by name, as `attached` gives those beside one: what a
    body other than 3GPP delivers of a specification's modules alone. An archive with a Word document is
    read as 3GPP's are, and is refused here."""
    _within(archive)
    outer, listed = _opened(archive, "not an archive of files")
    if docs := sorted(i.filename for i in listed if i.filename.lower().endswith(".docx")):
        raise SpecError(
            f"the archive holds a Word document, {docs[0]}, and is read as one with a document"
        )
    return _beside(outer, listed, None)


def _beside(outer: zipfile.ZipFile, listed: list, doc) -> dict[str, bytes]:
    """Every file that an archive lists but `doc`, within one bound, with those of an archive among them."""
    out: dict[str, bytes] = {}
    room, count = ARCHIVE_LIMIT, 0
    for info in listed:
        if info is doc:
            continue
        found = {info.filename: _member(outer, info, room)}
        if info.filename.lower().endswith(".zip"):
            inner, files = _opened(found.pop(info.filename), info.filename)
            for part in files:
                if part.filename.lower().endswith(".zip"):
                    raise SpecError(f"{info.filename}/{part.filename}: an archive two deep")
                within = _member(inner, part, room - sum(map(len, found.values())))
                found[f"{info.filename}/{part.filename}"] = within
        room -= sum(map(len, found.values()))
        count += len(found)
        if count > FILES_LIMIT:
            raise SpecError(f"{count} files beside the document are over the {FILES_LIMIT} bound")
        out.update(found)
    return out


def walk(xml: str) -> Iterator[tuple[str, str, str]]:
    """A document in order, as (event, value, text): a paragraph where it ends, as ("p", its style, its
    text), and what a table is made of around the paragraphs that it holds, each where it opens and with a
    "/" where it closes: "tbl", "tr", "tc", and "span" and "before", whose values are a cell's `w:gridSpan`
    and a row's `w:gridBefore`. A paragraph that stands in another (a text box) ends before that one. What
    closes and was not open, or is open at the end, is refused: text would be lost without a word."""
    open_: list[list] = []  # the paragraphs that are open, each [style, parts of its text]
    within = {"tbl": 0, "moveFrom": 0, "del": 0}  # how many of each are open
    skip = 0  # inside w:moveFrom or w:del
    for m in _TOKEN.finditer(xml):
        close, tag, attrs, empty, text = m.groups()
        if tag in within and not empty:
            within[tag] += -1 if close else 1
            if within[tag] < 0:
                raise SpecError(f"document.xml closes a w:{tag} that it does not open")
            skip = within["moveFrom"] + within["del"]
        if tag == "t":
            if text and open_ and not (close or empty or skip):
                open_[-1][1].append(_unescape(text))
        elif tag == "p":
            if close:
                if not open_:
                    raise SpecError("document.xml closes a w:p that it does not open")
                style, parts = open_.pop()
                yield "p", style, "".join(parts)
            elif empty:
                yield "p", "", ""
            else:
                open_.append(["", []])
        elif tag in ("tbl", "tr", "tc"):
            if not empty:
                yield close + tag, "", ""
        elif close or tag in within:
            continue
        elif tag in ("gridSpan", "gridBefore"):
            value = dict(_ATTR.findall(attrs)).get("w:val", "")
            if value and not re.fullmatch(r"[0-9]{1,4}", value, re.ASCII):
                raise SpecError(f"document.xml gives a cell the {tag} {value[:20]!a}")
            yield {"gridSpan": "span", "gridBefore": "before"}[tag], value, ""
        elif not open_:
            continue
        elif tag == "pStyle":
            open_[-1][0] = _unescape(dict(_ATTR.findall(attrs)).get("w:val", ""))
        elif skip:
            continue
        elif tag in ("br", "cr"):
            open_[-1][1].append("\n")
        elif tag == "tab":
            open_[-1][1].append(" ")
        elif tag == "noBreakHyphen":
            open_[-1][1].append("-")
        elif tag == "sym":
            shown = dict(_ATTR.findall(attrs)).get("w:char", "").upper()
            open_[-1][1].append(_SYMBOL.get(shown, " "))
    left = ["p"] * len(open_) + [tag for tag, count in within.items() if count]
    if left:
        raise SpecError(f"document.xml ends inside a w:{left[0]}")


def paragraphs(xml: str) -> Iterator[tuple[str, str]]:
    """The document's paragraphs in order, each its style and its text, those of its tables among them."""
    for event, style, text in walk(xml):
        if event == "p":
            yield style, text

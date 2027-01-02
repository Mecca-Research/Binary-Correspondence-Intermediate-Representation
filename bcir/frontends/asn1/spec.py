"""IF-1: the ASN.1 modules of a 3GPP specification, out of the archive that 3GPP publishes.

A specification is fetched as its archive, pinned by length and SHA-256, and never vendored
(`bcir.frontends.threegpp`, which reads the archive and says what a paragraph's text is). It marks its ASN.1
for a reader to take out, in one of three ways that the corpus's manifest names by the mark (`MARKS`), or it
has the modules in files beside the document:

* `ASN1START`: between a paragraph "-- ASN1START" and a paragraph "-- ASN1STOP" stands ASN.1, and what the
  marked parts hold, in order, are the modules, one part each or in hundreds. The mark is the whole paragraph
  (TS 38.331 A.3.1.1); one with a word before its name ("-- /example/ ASN1START") opens an example, which is
  no part of the protocol.
* `PL`: a module is set in the paragraph style PL ("programming language"). It runs from the paragraphs of
  that style that its header stands in to its END in another, those between of another style among them: a
  module printed so has lines that lost the style.
* `.$`: hidden text marks the modules, ".$name" before one and ".#END" for its END, ".#" where one is
  interrupted and ".$" where it goes on (TS 29.002 17.1.6).

What is read is accounted for. Text that is marked as ASN.1 and stands in no module is refused, and so is a
module header that the document prints, or a file beside it that holds one, unless it is read or the manifest
names it with the reason why it is left out: a new module, a renamed one or a mark that is spelled some other
way is a refusal by name (`SpecError`), never a module less.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence

from ..threegpp import SpecError, attached, document_xml, held, paragraphs

__all__ = ["MARKS", "SpecError", "headers", "modules", "split"]

_COMMENT = re.compile(r"--.*?(?:--|$)", re.MULTILINE)
_WORD = r"(?<![A-Za-z0-9_-]){}(?![A-Za-z0-9_-])"
#: A module's header from DEFINITIONS to "::=", and what stands before it: a name that starts its line, or
#: follows the mark that does, and the object identifier that the name may have.
_DEFINITIONS = re.compile(_WORD.format("DEFINITIONS") + r"[\sA-Z]*::=")
_REFERENCE = re.compile(
    r"^\s*(?:\.\$)?([A-Za-z][A-Za-z0-9-]*)\s*(?:\{[^{}]*\}\s*)?\Z", re.MULTILINE
)
_HEADER = re.compile(_WORD.format("DEFINITIONS"))
_BEGIN = re.compile(r"\s*" + _WORD.format("BEGIN"))
_END = re.compile(_WORD.format("END"))
#: How much text above DEFINITIONS a module's name and object identifier stand in.
_REACH = 4096

_START, _STOP = "ASN1START", "ASN1STOP"
#: A mark, as the whole paragraph, and an example's, which a comment may follow.
_MARK = re.compile(rf"\s*--\s*(?:({_START}|{_STOP})\s*|/[^/]*/\s*({_START}|{_STOP})\b.*)", re.ASCII)


def _code(text: str) -> str:
    """The text with its comments blanked, each character still where it stood."""
    return _COMMENT.sub(lambda m: " " * len(m.group(0)), text)


def _named(code: str, at: int, header: re.Match) -> tuple[str, int]:
    """The name of the module whose DEFINITIONS is `header`, and where it stands: in the lines above, down
    from `at`, or "" where there is none."""
    top = max(at, code.rfind("\n", 0, max(0, header.start() - _REACH)) + 1)
    name = _REFERENCE.search(code[top : header.start()])
    return (name.group(1), top + name.start(1)) if name else ("", header.start())


def headers(text: str) -> list[str]:
    """The name in each module header of a text, in order: "" where a header has none."""
    code = _code(text)
    return [_named(code, 0, header)[0] for header in _DEFINITIONS.finditer(code)]


def split(text: str, where: str) -> list[tuple[str, str]]:
    """The modules that a text of nothing else holds, each as (its name, its text from that name to its
    END): what stands around them is white space and comments, or the text is refused."""
    code = _code(text)
    out, at = [], 0
    while header := _DEFINITIONS.search(code, at):
        name, start = _named(code, at, header)
        if code[at:start].strip():
            raise SpecError(f"{where}: {_line(code[at:start])} stands in no module")
        if not name:
            raise SpecError(f"{where}: a module header without a name")
        begin = _BEGIN.match(code, header.end())
        end = _END.search(code, begin.end()) if begin else None
        if not end:
            raise SpecError(f"{where}: {name} has no {'END' if begin else 'BEGIN'}")
        out.append((name, text[start : end.end()] + "\n"))
        at = end.end()
    if code[at:].strip():
        raise SpecError(f"{where}: {_line(code[at:])} stands in no module")
    return out


def _line(code: str) -> str:
    """The first line with anything on it, for a message."""
    return ascii(next(x for x in code.split("\n") if x.strip()).strip()[:60])


def _between_marks(document: Iterable[tuple[str, str]]) -> Iterator[str]:
    """What stands between ASN1START and ASN1STOP, as one text. A part ends at its ASN1STOP; one that has
    none before the next ASN1START or the document's end is read to the END of the module that ends in it
    (TS 37.483 V19.5.0 leaves its last ASN1STOP out), and refused where none does."""
    out: list[str] = []
    part: list[str] | None = None  # the part that is open
    example = False  # whether it is one that is no part of the protocol

    def unclosed():
        text = "\n".join(part)
        end = _END.search(_code(text))
        if not end:
            raise SpecError(f"a part that {_START} opens has no {_STOP}, and no module ends in it")
        out.append(text[: end.end()])

    for _style, text in document:
        mark = _MARK.fullmatch(text)
        if mark is None:
            if text.lstrip().startswith("--") and (_START in text or _STOP in text):
                raise SpecError(f"{_line(text)} is no mark that is known")
            if part is not None:
                part.append(text)
        elif _START in mark.groups():
            if part is not None and not example:
                unclosed()
            part, example = [], mark.group(2) is not None
        elif part is None:
            raise SpecError(f"{_STOP} closes a part that no {_START} opens")
        else:
            if not example:
                out.append("\n".join(part))
            part = None
    if part is not None and not example:
        unclosed()
    yield "\n".join(out)


def _in_style(document: Iterable[tuple[str, str]]) -> Iterator[str]:
    """Each module that is set in the style PL, from the paragraphs of that style above its DEFINITIONS."""
    lines: list[str] = []
    inside = False
    for style, text in document:
        if style != "PL":
            if inside:
                lines.append(text)
            else:
                lines = []
            continue
        code = _code(text)
        header = None if inside else _HEADER.search(code)
        inside = inside or header is not None
        end = _END.search(code, header.end() if header else 0) if inside else None
        lines.append(text[: end.end()] if end else text)
        if end:
            yield "\n".join(lines)
            lines, inside = [], False
    if inside:
        raise SpecError("the document ends inside a module")


def _in_hidden_marks(document: Iterable[tuple[str, str]]) -> Iterator[str]:
    """Each module between ".$name" and ".#END"."""
    lines: list[str] | None = None  # of the module that is open
    paused = False  # between ".#" and ".$"
    for _style, text in document:
        mark, rest = text[:2], text[2:]
        if mark == ".$" and rest.strip():
            if lines is not None:
                raise SpecError(f"{_line(text)} opens a module inside another")
            lines, paused = [rest], False
        elif mark in (".$", ".#") and (lines is None or paused is (mark == ".#")):
            raise SpecError(f"{_line(text)} stands where it marks nothing")
        elif mark == ".$":
            paused = False
        elif mark == ".#" and not rest.strip():
            paused = True
        elif mark == ".#":
            yield "\n".join([*lines, rest])
            lines = None
        elif lines is not None and not paused:
            lines.append(text)
    if lines is not None:
        raise SpecError("the document ends inside a module")


#: How a specification marks its modules, by the mark that the manifest names.
MARKS = {_START: _between_marks, "PL": _in_style, ".$": _in_hidden_marks}


#: What a source may say that its files are encoded in: UTF-8 where it says nothing, and Windows-1252,
#: which ETSI's files of modules are. No file is read by a guess.
ENCODINGS = {"utf-8": "UTF-8", "cp1252": "Windows-1252"}


def _file_text(name: str, data: bytes, encoding: str = "utf-8") -> str:
    if encoding not in ENCODINGS:
        raise SpecError(f"{encoding!a} is no encoding that the files of a source are read in")
    try:
        return data.decode(encoding).replace("\r\n", "\n")
    except UnicodeDecodeError as exc:
        raise SpecError(f"{name} is no {ENCODINGS[encoding]}: {exc}") from exc


def file_modules(name: str, data: bytes, encoding: str = "utf-8") -> list[tuple[str, str]]:
    """The modules of a file that holds modules and nothing else, each as (its name, its text): one at the
    least. The file is text in `encoding`, one of `ENCODINGS`."""
    found = split(_file_text(name, data, encoding), name)
    if not found:
        raise SpecError(f"{name} holds no module")
    return found


def modules(
    archive: bytes,
    marks: str | None = None,
    files: Sequence[str] = (),
    left_out: Sequence[str] = (),
    document: bool = True,
    encoding: str = "utf-8",
) -> list[tuple[str, str]]:
    """The modules of a specification's archive, each as (its name, its text), in the order in which they
    are printed: those that its document marks by `marks`, or those of its `files` ("archive/file" for a
    file in an archive beside the document). `left_out` names what holds a module header and is not read: a
    module that the document prints, "" where its header has no name, and a file beside the document.
    Without a `document` the archive holds files alone, as ETSI delivers a specification's modules: then
    there is nothing that `marks` could mark. Its `files` are text in `encoding`, one of `ENCODINGS`."""
    if marks is not None and marks not in MARKS:
        raise SpecError(f"{marks!a} is no way of marking modules that is known")
    if not document and marks is not None:
        raise SpecError("an archive without a document has nothing that is marked")
    printed = list(paragraphs(document_xml(archive))) if document else []
    beside = attached(archive) if document else held(archive)
    found: list[tuple[str, str]] = []
    if marks is not None:
        for text in MARKS[marks](printed):
            found += split(text, "the document")
    for name in files:
        if name not in beside:
            raise SpecError(f"the archive has no file {name}")
        found += file_modules(name, beside[name], encoding)
    names = Counter(name for name, _text in found)
    if twice := sorted(name for name, count in names.items() if count > 1):
        raise SpecError(f"two modules of one name: {', '.join(twice)}")
    others = Counter(headers("\n".join(text for _style, text in printed)))
    if marks is not None:
        others -= names  # each printed once, where it is read
    others.update(
        name
        for name, data in beside.items()
        if name not in files and headers(data.decode("latin-1"))
    )
    named = Counter(left_out)
    for unread, why in (
        (others - named, "is not read, and not named with a reason"),
        (named - others, "is named as left out, and is not there"),
    ):
        if unread:
            raise SpecError(f"{', '.join(sorted(map(ascii, unread)))}: a module header {why}")
    return found

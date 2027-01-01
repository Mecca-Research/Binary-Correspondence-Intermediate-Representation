"""IF-13: the CSN.1 descriptions of a 3GPP specification, out of the archive 3GPP publishes.

A specification is fetched as its archive (`24008-k10.zip`, `44060-j00.zip`), pinned by length and
SHA-256, and never vendored: 3GPP's copyright notice reserves reproduction, so the tree holds the
pins and the census, and the text is read where it is fetched. `bcir.frontends.threegpp` reads the
archive and its document, and says there what a paragraph's text is.

A CSN.1 description is set in a table, one cell or several, and continued across rows where it
spans a page, or (TS 24.008) in paragraphs of a CSN.1 style; a table is a CSN.1 block when one of
its cells holds a definition ("::="), and the block's text is the paragraphs of the cells standing
where a defining cell stands, in document order (`blocks`).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..threegpp import SpecError, document_xml, walk

__all__ = ["Block", "SpecError", "blocks", "read"]


@dataclass(frozen=True)
class Block:
    """One CSN.1 table: its text, and the heading (clause) it stands under."""

    index: int
    clause: str
    text: str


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
    heading = ""
    cells: list[tuple[int, int, str]] = []  # (first grid column, span, text) of the outer table
    cell: list[str] = []
    column, span = 0, 1
    run: list[str] = []  # CSN.1 paragraphs outside a table (a "CSN1" paragraph style)
    kept = 0  # how much of `run` ends on a CSN.1 paragraph

    def flush():
        nonlocal run, kept
        text_ = "\n".join(run[:kept])
        if kept and _defines(text_):
            out.append(Block(len(out), heading, text_))
        run, kept = [], 0

    for event, value, line in walk(xml):
        if event == "p" and depth:
            cell.append(line)
        elif event == "p" and value.lower().startswith("csn1"):
            run.append(line)
            kept = len(run)
        elif event == "p" and value == "" and run:
            run.append(line)  # kept only if a CSN.1 paragraph follows it
        elif event == "p":
            flush()
            if value.lower().startswith("heading") or re.fullmatch(r"H\d", value):
                heading = " ".join(line.split())
        elif event == "tbl":
            if depth == 0:
                flush()
            depth += 1
        elif event == "/tbl":
            depth -= 1
            if depth == 0:
                places = {(c, n) for c, n, t in cells if _defines(t)}
                if places:
                    joined = "\n".join(t for c, n, t in cells if (c, n) in places)
                    out.append(Block(len(out), heading, joined))
                cells = []
        elif depth != 1:
            continue
        elif event == "tr":
            column = 0
        elif event == "tc":
            span, cell = 1, []
        elif event == "span":
            span = int(value or 1)
        elif event == "before":
            column += int(value or 0)
        elif event == "/tc":
            cells.append((column, span, "\n".join(cell)))
            column += span
            cell = []
    flush()
    return out


def read(archive: bytes, sha256: str | None = None) -> list[Block]:
    """The CSN.1 blocks of a 3GPP archive."""
    return blocks(document_xml(archive, sha256))

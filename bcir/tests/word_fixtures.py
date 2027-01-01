"""Archives as 3GPP publishes them, made up: a Word document of the paragraphs that a test writes, and files
beside it. Nothing here is taken from a specification."""

from __future__ import annotations

import io
import zipfile


def zipped(files: dict[str, bytes | str], method: int = zipfile.ZIP_DEFLATED) -> bytes:
    """An archive of the files, by name, in their order."""
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", method) as z:
        for name, data in files.items():
            z.writestr(name, data)
    return out.getvalue()


def docx(body: str) -> bytes:
    """A Word document whose `word/document.xml` has the body."""
    return zipped(
        {
            "word/document.xml": '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            f"<w:body>{body}</w:body></w:document>"
        }
    )


def archive(body: str, beside: dict[str, bytes | str] | None = None) -> bytes:
    """A specification's archive: its document, and the files beside it."""
    return zipped({"spec.docx": docx(body), **(beside or {})})


def p(text: str, style: str = "") -> str:
    """A paragraph: `text` is XML text, in one run."""
    ppr = f'<w:pPr><w:pStyle w:val="{style}"/></w:pPr>' if style else ""
    return f'<w:p>{ppr}<w:r><w:t xml:space="preserve">{text}</w:t></w:r></w:p>'


def tc(inner: str, span: int = 1) -> str:
    """A table's cell, of `span` grid columns."""
    pr = f'<w:tcPr><w:gridSpan w:val="{span}"/></w:tcPr>' if span > 1 else ""
    return f"<w:tc>{pr}{inner}</w:tc>"

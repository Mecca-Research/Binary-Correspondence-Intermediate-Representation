"""PEM, the textual encoding of RFC 7468: octets in base64 between a line `-----BEGIN label-----` and a
line `-----END label-----`. What stands around the blocks says nothing (§2).

A boundary is a line of its own, blanks at its end apart. Between the two, white space may stand anywhere
(§3, Figure 2), and any other character that is not base64 is refused, though §2 would have a reader pass it
over: two texts would then be one certificate. A block without its END, an END without its BEGIN and two
labels that differ are refused too. The text is gone through once.
"""

from __future__ import annotations

import base64
import binascii
import re

from bcir.refusals import Refusal

#: §3's preeb and posteb, from the start of a line to its end: a label has neither two spaces or hyphens
#: side by side nor one at either end, and it may be empty.
_LINE = re.compile(
    r"(?<![^\r\n])-----(BEGIN|END) ((?:[!-,.-~]+(?:[ -][!-,.-~]+)*)?)-----[ \t]*(?![^\r\n])"
)
_WHITE = re.compile("[ \t\r\n\v\f]+")  # §2's whitespace


class PemError(Refusal, ValueError):
    """A text whose blocks do not begin, end and hold base64 as RFC 7468 has it."""


def blocks(text: str) -> list[tuple[str, bytes]]:
    """The blocks of a text, in their order: the label of each, and its octets."""
    out: list = []
    label, at = None, 0
    for line in _LINE.finditer(text):
        this = f"PEM block {len(out) + 1}"
        if line[1] == "BEGIN":
            if label is not None:
                raise PemError(f"{this} does not end before another begins")
            label, at = line[2], line.end()
            continue
        if label is None:
            raise PemError(f"{this} ends and does not begin")
        if line[2] != label:
            raise PemError(f"{this} begins as {label:.40} and ends as {line[2]:.40}")
        try:
            octets = base64.b64decode(_WHITE.sub("", text[at : line.start()]), validate=True)
        except (binascii.Error, ValueError):
            raise PemError(f"{this} holds something that is not base64") from None
        out.append((label, octets))
        label = None
    if label is not None:
        raise PemError(f"PEM block {len(out) + 1} does not end")
    return out


__all__ = ["PemError", "blocks"]

"""How a canonical rule of text holds a document to its one spelling: CANONICAL-JER (`jer`), CXER (`xer`).

Such a rule has one text of a value, and the basic rule beside it has many. Its decoder reads a document as the
basic rule, writes the value that it read again, and refuses the document at the first octet that is another one:
the encoder is the definition, where a check for each choice it makes would be a second one and drift from it.

What an encoder writes of the value alone is not always what the document has to be. The value model has DER's
octets for what an open type or a string holds, and nothing for what only a later version of a type names; and a
value that the basic rule has a spelling of may have none in the canonical one. So the encoder is given the parts
of the document beside the value, and a `Read`, which has the rest."""

from __future__ import annotations

import os

from .tags import Asn1Error

_MARK = "\0"


class Read:
    """What a decoder knows of a document beside the value, for the one canonical text of that."""

    __slots__ = ("inside", "later", "refused")

    def __init__(self) -> None:
        #: The type and the value of what each open type and each string with a contents constraint
        #: holds, and the part of the document that is its encoding, by the part that holds it and the
        #: type around it (`id`). XER has the name of the element before them. The value model has DER's
        #: octets in both, and those a SET OF's items in another order than the document.
        self.inside: dict[tuple[int, int], tuple] = {}
        #: How many parts were written that a later version of their type names.
        self.later = 0
        #: Why each value of the document is refused that the canonical rule does not write (`or_mark`).
        self.refused: list[Asn1Error] = []


def or_mark(read: Read, write, *args) -> str:
    """The text that `write` gives of a value in a document. One that it refuses is the document's fault
    at that place: a mark stands there, a character that no text of these rules has as itself, so that the
    two differ there at the latest. What a string contains has none: a value that DER has octets of has a
    canonical text, and what a later version added is the text that came."""
    try:
        return write(*args)
    except Asn1Error as error:
        read.refused.append(error)
        return f"{_MARK}{len(read.refused) - 1}{_MARK}"


def hold_spelling(rail: str, rule: str, again: str, text: str, read: Read) -> None:
    """Refuse the document `text` unless it is `again`, what the canonical `rule` of `rail` writes of the
    value that was read from it, at the first octet that is another one."""
    if again == text:
        return
    at = len(os.path.commonprefix((again, text)))
    offset, start, stop = len(text[:at].encode("utf-8")), max(at - 12, 0), at + 28
    mark, more = again.find(_MARK, at, stop), ""
    if mark >= 0:  # a value that the rule has no spelling of
        why = read.refused[int(again[mark:].split(_MARK, 2)[1])]
        if mark == at:
            raise Asn1Error(str(why), offset)
        stop, more = mark, f" ({why})"
    raise Asn1Error(
        f"{rail}: {rule} writes this value with {again[start:stop]!r}{more} where the document "
        f"has {text[start : at + 28]!r}",
        offset,
    )


__all__ = ["Read", "hold_spelling", "or_mark"]

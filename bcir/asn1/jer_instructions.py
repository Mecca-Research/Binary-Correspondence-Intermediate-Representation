"""The JER encoding instructions: Rec. ITU-T X.697 (02/2021) clauses 14 to 19.

What each of them is, and nothing of what it does to an encoding, which is `jer.py`'s. They stand by
themselves because two make them: the front end, of the type prefixes and of the encoding control section
that a module writes (X.697 10, 11), which puts them on the types that it builds, and a caller of the codec,
who gives them to types of a module that writes none (`jer.JerInstructions`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from functools import cached_property


class NameKeyword(Enum):
    """§16.1.1's `Keyword` — a case change applied to an identifier instead of a new name."""

    CAPITALIZED = "CAPITALIZED"
    UPPERCAMELCASED = "UPPERCAMELCASED"
    UPPERCASED = "UPPERCASED"
    LOWERCAMELCASED = "LOWERCAMELCASED"
    LOWERCASED = "LOWERCASED"


def apply_name_keyword(identifier: str, keyword: NameKeyword) -> str:
    """§16.1.5.1-§16.1.5.5 — the five case operations, exactly as written.

    Each clause is narrower than its name suggests and the differences matter.
    `UPPERCASED` raises the lower-case letters and nothing else, so it leaves hyphens and digits
    alone, while `UPPERCAMELCASED` removes hyphens. `CAPITALIZED` changes exactly one character.
    """
    if keyword is NameKeyword.CAPITALIZED:  # §16.1.5.1
        return identifier[:1].upper() + identifier[1:]
    if keyword is NameKeyword.UPPERCASED:  # §16.1.5.2
        return "".join(c.upper() if c.islower() else c for c in identifier)
    if keyword is NameKeyword.LOWERCASED:  # §16.1.5.4
        return "".join(c.lower() if c.isupper() else c for c in identifier)
    # §16.1.5.3 and §16.1.5.5 differ only in whether the first character is raised.
    out: list[str] = []
    raise_next = keyword is NameKeyword.UPPERCAMELCASED
    for character in identifier:
        if character == "-":  # c) / b): hyphens removed
            raise_next = True
            continue
        out.append(character.upper() if raise_next and character.islower() else character)
        raise_next = False
    return "".join(out)


@dataclass(frozen=True)
class Array:
    """§14 — a sequence type encodes as a JSON array instead of a JSON object."""


@dataclass(frozen=True)
class Base64:
    """§15 — an octetstring encodes as Base64 (RFC 2045 §6.8) instead of hexadecimal."""


@dataclass(frozen=True)
class Name:
    """§16 — replaces the JSON member name of a sequence, set or choice component."""

    new: "str | NameKeyword"

    def applied(self, identifier: str) -> str:
        if isinstance(self.new, NameKeyword):
            return apply_name_keyword(identifier, self.new)
        return self.new


@dataclass(frozen=True)
class ObjectAs:
    """§17 — a set-of of two-component sequences encodes as a JSON object (a "map").

    Named `ObjectAs` rather than `Object` so nothing in this module shadows the builtin.
    """


@dataclass(frozen=True)
class Text:
    """§18 — replaces the JSON strings that identify an enumerated type's items."""

    changes: tuple[tuple[str, "str | NameKeyword"], ...]
    #: Whether a control section gives it to every type of a kind (§12), not all of which need have the items that it
    #: names: it says something of those that do.
    targeted: bool = field(default=False, compare=False, repr=False)

    @cached_property
    def _by_identifier(self) -> dict[str, "str | NameKeyword"]:
        """Each identifier is named once (§18.2.2), so that every item of a type looks its string up."""
        return dict(self.changes)

    def applied(self, identifier: str) -> str:
        # §18.1.5: ALL is for the items that the instruction does not name, so it is asked last.
        new = self._by_identifier.get(identifier, self._by_identifier.get("ALL"))
        if isinstance(new, NameKeyword):
            return apply_name_keyword(identifier, new)
        return identifier if new is None else new


@dataclass(frozen=True)
class Unwrapped:
    """§19 — a choice encodes as its chosen alternative alone, with no wrapping object."""


@dataclass(frozen=True)
class Not:
    """§9.1's `NegatingInstruction`, which takes an instruction off a type again (§13.2). It holds a
    *category* and no instruction, since the notation has the keyword alone there: `NOT NAME`, whatever
    name was given."""

    category: type


#: §9.7 names the category of an instruction by its production, so the Python class *is* the category. Here by the
#: keyword that the notation has for each (§8.5).
CATEGORIES: dict[str, type] = {
    "ARRAY": Array,
    "BASE64": Base64,
    "NAME": Name,
    "OBJECT": ObjectAs,
    "TEXT": Text,
    "UNWRAPPED": Unwrapped,
}

__all__ = [
    "CATEGORIES",
    "Array",
    "Base64",
    "Name",
    "NameKeyword",
    "Not",
    "ObjectAs",
    "Text",
    "Unwrapped",
    "apply_name_keyword",
]

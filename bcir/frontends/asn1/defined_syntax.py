"""The syntax a class gives its objects: X.681 clause 10's `WITH SYNTAX { ... }`.

The list is grammar for the objects of the class (11.6), so two things read it. The parser reads an
object in it, deciding at each optional group whether the group is there (10.10), and the lowering
holds the list itself to the rules that make that decision possible (10.9, 10.12). Both ask what a
group can begin with and what can come where it could have been, and both ask it here.

A list is kept in the tree as its items in order: a word, a comma, a field name, `[` and `]`. Here an
optional group is a list inside the list (`grouped`).
"""

from __future__ import annotations

from collections import Counter
from typing import NamedTuple

#: X.681 10.6: the words a syntax cannot have, since each begins a setting, or ends the module.
NO_LITERAL = frozenset(
    {
        "ABSTRACT-SYNTAX",
        "BIT",
        "BOOLEAN",
        "CHARACTER",
        "CHOICE",
        "CONTAINING",
        "DATE",
        "DATE-TIME",
        "DURATION",
        "EMBEDDED",
        "END",
        "ENUMERATED",
        "EXTERNAL",
        "FALSE",
        "INSTANCE",
        "INTEGER",
        "MINUS-INFINITY",
        "NOT-A-NUMBER",
        "NULL",
        "OBJECT",
        "OCTET",
        "OID-IRI",
        "PLUS-INFINITY",
        "REAL",
        "RELATIVE-OID",
        "RELATIVE-OID-IRI",
        "SEQUENCE",
        "SET",
        "TIME",
        "TIME-OF-DAY",
        "TRUE",
        "TYPE-IDENTIFIER",
    }
)


def is_field(item: str) -> bool:
    """Whether an item of a syntax is a field's name, where that field's setting goes (10.8)."""
    return item.startswith("&")


def grouped(items) -> list:
    """The items of a syntax with each `[ ... ]` as a list of its own, the brackets gone."""
    open_lists: list[list] = [[]]
    for item in items:
        if item == "[":
            open_lists.append([])
        elif item == "]":
            group = open_lists.pop()
            open_lists[-1].append(group)
        else:
            open_lists[-1].append(item)
    return open_lists[0]


def first(items) -> tuple[list, bool]:
    """What `items` can begin with, a group's items among them while everything before is a group, and
    whether all of them can be absent."""
    found: list = []
    for item in items:
        if not isinstance(item, list):
            return [*found, item], False
        found += first(item)[0]
    return found, True


class After(NamedTuple):
    """The place after the group at `index` of `items`, and after what holds those the place `around`: None
    for the braces of the whole syntax."""

    items: list
    index: int
    around: After | None

    def can_be(self, word: str) -> bool:
        """Whether `word` can come next where the group at the place is absent, or has ended: what the items
        after it can begin with, and where all of those can be absent, what comes after them."""
        place = self
        while place is not None:
            for at in range(place.index + 1, len(place.items)):
                item = place.items[at]
                if not isinstance(item, list):
                    return item == word
                if word in first(item)[0]:
                    return True
            place = place.around
        return False


#: The kinds of a class's fields for whose settings one of the kind could be taken. A type is never written as
#: an object or a set is; but `NULL` is a type and a value, and braces hold a value, an object and a set alike.
_BESIDE_TYPES = ("value", "value-set", "object", "object-set")
_EITHER = {kind: _BESIDE_TYPES for kind in _BESIDE_TYPES} | {
    "type": ("type", "value"),
    "value": ("type", *_BESIDE_TYPES),
}


class _Next:
    """What can come next at a place of a syntax: the words, and the first field of each kind, those of the
    list that the place is in before what can come after that list."""

    def __init__(self, around: _Next | None) -> None:
        self._words: set[str] = set()
        self._fields: dict[str, tuple[int, str]] = {}
        self._around = around
        self._place = 0

    def before(self, items, fields: dict) -> None:
        """Have `items` able to come too, before all that could."""
        for item in reversed(items):
            self._place -= 1
            if is_field(item):
                self._fields[fields[item].kind] = (self._place, item)
            else:
                self._words.add(item)

    def has(self, word: str) -> bool:
        return word in self._words or (self._around is not None and self._around.has(word))

    def field(self, kinds) -> str | None:
        """The first field of one of `kinds`."""
        found = [self._fields[kind] for kind in kinds if kind in self._fields]
        if found:
            return min(found)[1]
        return None if self._around is None else self._around.field(kinds)


def violation(fields: dict, items) -> str | None:
    """Why the grouped syntax `items` breaks the rules of X.681 10 on a class with `fields`, each an
    `ast.ClassField` by its name, or None."""
    named: Counter[str] = Counter()
    pending = [items]
    while pending:
        for item in pending.pop():
            if isinstance(item, list):
                pending.append(item)
            elif is_field(item):
                named[item] += 1
    for name in named:
        if name not in fields:
            return f"its WITH SYNTAX names {name}, which is no field of the class (X.681 10.9)"
        if named[name] > 1:
            return f"its WITH SYNTAX has {name} twice (X.681 10.9)"
    for name in fields:
        if name not in named:
            return f"its WITH SYNTAX leaves out {name} (X.681 10.9)"
    return _ambiguity(fields, items, None)


def _ambiguity(fields: dict, items, around: _Next | None) -> str | None:
    """X.681 10.12 a) to c) for the groups of `items`, after which what is `around` them can come: why the first
    group that breaks one does, or None. They are gone through from the last to the first, for what can come
    after each is known then."""
    found = None
    follow = _Next(around)
    for item in reversed(items):
        if not isinstance(item, list):
            follow = _Next(None)
            follow.before([item], fields)
            continue
        begin, _ = first(item)
        found = _ambiguous(fields, item, begin, follow) or _ambiguity(fields, item, follow) or found
        follow.before(begin, fields)
    return found


def _ambiguous(fields: dict, group: list, begin: list, follow: _Next) -> str | None:
    """Why an optional group that can begin with `begin` is none, where `follow` can come after it, or None."""
    if not any(isinstance(item, list) or is_field(item) for item in group):
        words = " ".join(group)
        return f"an optional group of its WITH SYNTAX, [{words}], has no field (X.681 10.12 a)"
    for one in filter(is_field, begin):
        other = follow.field(_EITHER[fields[one].kind])
        if other:
            return (
                f"in its WITH SYNTAX a setting could be that of {one} or of {other} (X.681 10.12 b)"
            )
    words = [item for item in begin if not is_field(item)]
    setting = follow.field(_EITHER) if words else None
    if setting:
        return (
            f"in its WITH SYNTAX the group that begins with {words[0]!a} is followed by "
            f"{setting}, not by a word (X.681 10.12 c)"
        )
    again = next((word for word in words if follow.has(word)), None)
    if again:
        return (
            f"in its WITH SYNTAX {again!a} begins an optional group and what follows it "
            f"(X.681 10.12 c)"
        )
    return None


__all__ = ["NO_LITERAL", "After", "first", "grouped", "is_field", "violation"]

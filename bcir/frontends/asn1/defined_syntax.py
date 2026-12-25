"""The syntax a class gives its objects: X.681 clause 10's `WITH SYNTAX { ... }`.

The list is grammar for the objects of the class (11.6), so two things read it. The parser reads an
object in it, deciding at each optional group whether the group is there (10.10), and the lowering
holds the list itself to the rules that make that decision possible (10.9, 10.12). Both ask what a
group can begin with and what can come where it could have been, and both ask it here.

A list is kept in the tree as its items in order: a word, a comma, a field name, `[` and `]`. Here an
optional group is a list inside the list (`grouped`).
"""

from __future__ import annotations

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


def after(items, index: int, follow: list) -> list:
    """What can come next where the group at `index` is absent, or has ended: what the items after it
    can begin with, and `follow`, what comes after the list, when all of those can be absent."""
    found, absent = first(items[index + 1 :])
    return found + follow if absent else found


def _either(one, other) -> bool:
    """Whether one setting could be that of either field. A type is never written as an object or a set
    is; but `NULL` is a type and a value, and braces hold a value, an object and a set alike."""
    kinds = {one.kind, other.kind}
    return "type" not in kinds or kinds <= {"type", "value"}


def violation(fields: dict, items) -> str | None:
    """Why the grouped syntax `items` breaks the rules of X.681 10 on a class with `fields`, each an
    `ast.ClassField` by its name, or None."""
    named: list[str] = []
    pending = [items]
    while pending:
        for item in pending.pop():
            if isinstance(item, list):
                pending.append(item)
            elif is_field(item):
                named.append(item)
    for name in named:
        if name not in fields:
            return f"its WITH SYNTAX names {name}, which is no field of the class (X.681 10.9)"
        if named.count(name) > 1:
            return f"its WITH SYNTAX has {name} twice (X.681 10.9)"
    for name in fields:
        if name not in named:
            return f"its WITH SYNTAX leaves out {name} (X.681 10.9)"
    return _ambiguity(fields, items, [])


def _ambiguity(fields: dict, items, follow: list) -> str | None:
    """X.681 10.12 a) to c) for the groups of `items`, after which `follow` can come."""
    for index, group in enumerate(items):
        if not isinstance(group, list):
            continue
        if not any(isinstance(item, list) or is_field(item) for item in group):
            words = " ".join(group)
            return f"an optional group of its WITH SYNTAX, [{words}], has no field (X.681 10.12 a)"
        begin, _ = first(group)
        rest = after(items, index, follow)
        next_settings = list(filter(is_field, rest))
        for one in filter(is_field, begin):
            for other in next_settings:
                if _either(fields[one], fields[other]):
                    return (
                        f"in its WITH SYNTAX a setting could be that of {one} or of {other} "
                        f"(X.681 10.12 b)"
                    )
        words = [item for item in begin if not is_field(item)]
        if words and next_settings:
            return (
                f"in its WITH SYNTAX the group that begins with {words[0]!a} is followed by "
                f"{next_settings[0]}, not by a word (X.681 10.12 c)"
            )
        again = next((word for word in words if word in rest), None)
        if again:
            return (
                f"in its WITH SYNTAX {again!a} begins an optional group and what follows it "
                f"(X.681 10.12 c)"
            )
        found = _ambiguity(fields, group, rest)
        if found:
            return found
    return None


__all__ = ["NO_LITERAL", "after", "first", "grouped", "is_field", "violation"]

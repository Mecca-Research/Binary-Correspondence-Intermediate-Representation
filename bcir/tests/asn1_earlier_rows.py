"""The form of an earlier edition that a module may be read with (`parser.EARLIER`), as rows for both front ends.

X.680 (02/2021) 51.8.3 lets an inner type constraint that holds a contents, a table or a user-defined constraint
stand alone only. X.880's module of 1994 writes one with a user-defined constraint in a union. Each row is a module
with such a form: `read` says whether it is read where the caller names the form, and `plain` is the same module
without the constraint that no model reads, which says the same. Without the name every row is refused alike. Under
the name a contents constraint beside other elements stays refused, and so does what an EXCEPT leaves out.
"""

from __future__ import annotations

from typing import NamedTuple

ALONE = (
    "an inner type constraint that holds a contents, a table or a user-defined constraint is written "
    "alone, without an extension marker or another element (X.680 51.8.3)"
)


class Row(NamedTuple):
    what: str
    text: str
    read: bool
    plain: str = ""


_HEAD = "M DEFINITIONS AUTOMATIC TAGS ::= BEGIN\nS ::= SEQUENCE { a INTEGER OPTIONAL, b BOOLEAN, c OCTET STRING }\n"
_ODD = "(CONSTRAINED BY {-- as the text says --})"
_HELD = "(CONTAINING INTEGER)"


def _row(what: str, constraint: str, read: bool = True) -> Row:
    """A type under `constraint`, where `~` stands for the user-defined constraint on `b` and `^^` for the
    contents constraint on `c`; and the same type with neither."""
    written = constraint.replace("~", f"b {_ODD}").replace("^^", f"c {_HELD}")
    plain = constraint.replace("~", "b").replace("^^", "c")
    text = f"{_HEAD}T ::= S ({written})\nEND\n"
    return Row(what, text, read, f"{_HEAD}T ::= S ({plain})\nEND\n" if read else "")


ROWS = (
    _row(
        "one side of a union, as X.880 writes it",
        "WITH COMPONENTS {..., a ABSENT} | WITH COMPONENTS {..., a PRESENT, ~}",
    ),
    _row("the other side of a union", "WITH COMPONENTS {..., ~} | WITH COMPONENTS {..., a ABSENT}"),
    _row("with an extension marker", "WITH COMPONENTS {..., a PRESENT, ~}, ..."),
    _row(
        "with what follows a marker",
        "WITH COMPONENTS {..., ~}, ..., WITH COMPONENTS {..., a ABSENT}",
    ),
    _row("in an intersection", "WITH COMPONENTS {..., ~} ^ WITH COMPONENTS {..., a PRESENT}"),
    _row(
        "a contents constraint in a union, which a model reads",
        "WITH COMPONENTS {..., ^^} | WITH COMPONENTS {..., a ABSENT}",
        read=False,
    ),
    _row(
        "a contents constraint beside a user-defined one",
        "WITH COMPONENTS {..., ~, ^^} | WITH COMPONENTS {..., a ABSENT}",
        read=False,
    ),
    _row(
        "what an EXCEPT keeps", "WITH COMPONENTS {..., ~} EXCEPT WITH COMPONENTS {..., a PRESENT}"
    ),
    _row(
        "what an EXCEPT leaves out",
        "WITH COMPONENTS {..., a PRESENT} EXCEPT WITH COMPONENTS {..., ~}",
        read=False,
    ),
    _row("what ALL EXCEPT leaves out", "ALL EXCEPT WITH COMPONENTS {..., ~}", read=False),
    _row(
        "what an EXCEPT in a union leaves out",
        "WITH COMPONENTS {..., a ABSENT} | (WITH COMPONENTS {..., a PRESENT} EXCEPT WITH COMPONENTS {..., ~})",
        read=False,
    ),
    Row(
        "in a constraint that is read again, on a component",
        "M DEFINITIONS AUTOMATIC TAGS ::= BEGIN\n"
        "U ::= SEQUENCE { s SEQUENCE { a INTEGER OPTIONAL, b BOOLEAN } }\n"
        f"T ::= U (WITH COMPONENTS {{ s (WITH COMPONENTS {{..., a ABSENT}} | WITH COMPONENTS {{..., b {_ODD}}}) }})\n"
        "END\n",
        True,
        "M DEFINITIONS AUTOMATIC TAGS ::= BEGIN\n"
        "U ::= SEQUENCE { s SEQUENCE { a INTEGER OPTIONAL, b BOOLEAN } }\n"
        "T ::= U (WITH COMPONENTS { s (WITH COMPONENTS {..., a ABSENT} | WITH COMPONENTS {..., b}) })\n"
        "END\n",
    ),
)

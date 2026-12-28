"""A library's record of what it lent: one value that the tests of each set of encoding rules write.

It has what can go wrong between two rule sets and shows in neither alone: components of APPLICATION class that a
canonical order puts before the others, a SET whose definition has them in another order than their tags, one SEQUENCE
in three places, a list of a type with a name and a DEFAULT, and tags that are IMPLICIT beside one that is not.
"""

from __future__ import annotations

#: `Loan` and the types that it is made of, for a module with EXPLICIT TAGS.
TYPES = """Loan ::= [APPLICATION 0] IMPLICIT SET {
    reader Person,
    shelf [0] VisibleString,
    ticket Ticket,
    taken [1] Day,
    surety [2] Person,
    books [3] IMPLICIT SEQUENCE OF Book DEFAULT {} }
Book ::= SET { author Person, printed [0] Day }
Person ::= [APPLICATION 1] IMPLICIT SEQUENCE {
    given VisibleString, middle VisibleString, family VisibleString }
Ticket ::= [APPLICATION 2] IMPLICIT INTEGER
Day ::= [APPLICATION 3] IMPLICIT VisibleString"""

MODULE = f"Library DEFINITIONS ::= BEGIN\n{TYPES}\nEND"

LENT = {
    "reader": {"given": "Ada", "middle": "K", "family": "Lind"},
    "shelf": "Maps",
    "ticket": 51,
    "taken": "20260917",
    "surety": {"given": "Bo", "middle": "T", "family": "Lind"},
    "books": [
        {"author": {"given": "Cai", "middle": "T", "family": "Lind"}, "printed": "19571111"},
        {"author": {"given": "Dia", "middle": "B", "family": "Moor"}, "printed": "19590717"},
    ],
}

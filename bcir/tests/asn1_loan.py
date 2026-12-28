"""A library's record of what it lent: values that the tests of each set of encoding rules write.

`Loan` has what can go wrong between two rule sets and shows in neither alone: components of APPLICATION class that a
canonical order puts before the others, a SET whose definition has them in another order than their tags, one SEQUENCE
in three places, a list of a type with a name and a DEFAULT, and tags that are IMPLICIT beside one that is not.

Three modules have it. In `MODULE` nothing is constrained. In `TIGHT` a name has letters alone and a day eight digits, and
only PER and OER write the same value in less for that (X.691 10.3, X.696 8.2). In `OPEN` nearly everything may grow in a
later version: the types, the sizes and the range of a ticket, and one of the books has a component that came later.
`DESK` has the rest that versions bring: version brackets in a SEQUENCE and in a CHOICE, and components that belong to
the root and stand after the additions.
"""

from __future__ import annotations

_LOAN = """Loan ::= [APPLICATION 0] IMPLICIT SET {
    reader Person,
    shelf [0] VisibleString,
    ticket Ticket,
    taken [1] Day,
    surety [2] Person,
    books [3] IMPLICIT SEQUENCE OF Book DEFAULT {} }
Book ::= SET { author Person, printed [0] Day }
"""

#: `Loan` and the types that it is made of, for a module with EXPLICIT TAGS.
TYPES = f"""{_LOAN}Person ::= [APPLICATION 1] IMPLICIT SEQUENCE {{
    given VisibleString, middle VisibleString, family VisibleString }}
Ticket ::= [APPLICATION 2] IMPLICIT INTEGER
Day ::= [APPLICATION 3] IMPLICIT VisibleString"""

MODULE = f"Library DEFINITIONS ::= BEGIN\n{TYPES}\nEND"

TIGHT = f"""Library DEFINITIONS ::= BEGIN
{_LOAN}Person ::= [APPLICATION 1] IMPLICIT SEQUENCE {{ given Called, middle Called (SIZE (1)), family Called }}
Ticket ::= [APPLICATION 2] IMPLICIT INTEGER
Day ::= [APPLICATION 3] IMPLICIT VisibleString (SIZE (8) ^ FROM ("0".."9"))
Called ::= VisibleString (SIZE (1..30) ^ FROM ("A".."Z" | "a".."z"))
END"""

OPEN = """Library DEFINITIONS ::= BEGIN
Loan ::= [APPLICATION 0] IMPLICIT SET {
    reader Person,
    shelf [0] VisibleString,
    ticket Ticket,
    taken [1] Day,
    surety [2] Person,
    books [3] IMPLICIT SEQUENCE (SIZE (2..5, ...)) OF Book OPTIONAL,
    ... }
Book ::= SET {
    author Person,
    printed [0] Day,
    ...,
    state [1] IMPLICIT ENUMERATED { sound (1), worn (2), lost (3) } OPTIONAL }
Person ::= [APPLICATION 1] IMPLICIT SEQUENCE { given Called, middle Called (SIZE (1)), family Called, ... }
Ticket ::= [APPLICATION 2] IMPLICIT INTEGER (0..999, ...)
Day ::= [APPLICATION 3] IMPLICIT VisibleString (SIZE (8, ..., 4..7) ^ FROM ("0".."9"))
Called ::= VisibleString (SIZE (1..30, ...) ^ FROM ("A".."Z" | "a".."z"))
END"""

DESK = """Desk DEFINITIONS AUTOMATIC TAGS ::= BEGIN
Visit ::= SEQUENCE {
    desk INTEGER (100..107),
    member BOOLEAN,
    asked CHOICE { number INTEGER, ..., [[ loud BOOLEAN, words IA5String ]], ... },
    ...,
    [[ code NumericString (SIZE (4)), late BOOLEAN OPTIONAL ]],
    ...,
    remark BMPString OPTIONAL,
    clerk PrintableString OPTIONAL }
END"""

LENT = {
    "reader": {"given": "Ada", "middle": "K", "family": "Lind"},
    "shelf": "Maps",
    "ticket": 83,
    "taken": "20260917",
    "surety": {"given": "Bo", "middle": "T", "family": "Lind"},
    "books": [
        {"author": {"given": "Cai", "middle": "T", "family": "Lind"}, "printed": "18980414"},
        {"author": {"given": "Dia", "middle": "B", "family": "Moor"}, "printed": "19630926"},
    ],
}
#: As `LENT`, the second book by what a later version of `OPEN` has of it: it is worn.
LENT_WORN = {**LENT, "books": [LENT["books"][0], {**LENT["books"][1], "state": 2}]}

#: Values of `Visit`: with the bracket, without it, and with the first component of the bracket and one after it.
VISITS = (
    {"desk": 107, "member": True, "asked": ("loud", True), "code": "2026", "late": True},
    {"desk": 107, "member": True, "asked": ("number", 7), "remark": "hi", "clerk": "Eve"},
    {"desk": 100, "member": False, "asked": ("words", "x"), "code": "9990", "remark": "z"},
)

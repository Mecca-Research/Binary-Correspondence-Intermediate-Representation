"""Modules for the ASN.1 lowering's parity (PORT-9, slice 2): generated to compile, and to be refused, in every way
the lowering decides.

`asn1_front_fixtures` generates modules from the notation's grammar, which is what a parser's parity needs; most of
them name types no module assigns, so the lowering refuses them at its first reference. The modules here are
generated from the lowering's own decisions instead: each type is built from names that are assigned (or, now and
then, from one that is not), so a module reaches the rules a module compiles by -- the tag default and X.680 31.2.7,
automatic tagging, extension markers and version brackets, constraints whose bounds are named values, contained
subtypes and serial application, DEFAULT values of every kind, COMPONENTS OF and selection types, recursive types,
X.683's templates with every kind of dummy, X.681's classes, objects and object sets as tables, open type values --
and, in `module_sets`, modules that import from one another, around cycles and through re-exports. A small share of
each module is wrong on purpose (a name no one assigns, a value of the wrong type, two alternatives with one tag), so
the refusals are reached too.
"""

from __future__ import annotations

import functools
import itertools
import math
import random
import re

from bcir.asn1 import constraints as c
from bcir.asn1.schema import Asn1Type, Reference
from bcir.frontends.asn1.corpus import Module
from bcir.frontends.asn1.lexer import Asn1SyntaxError
from bcir.frontends.asn1.lower import Asn1SemanticError, lower
from bcir.frontends.asn1.parser import parse_module
from bcir.frontends.asn1.printer import print_module

#: A value each time type holds, and one that is none.
TIMES = {
    "UTCTime": ('"991231235959Z"', '"9912312359Z"', '"859906210627Z"'),
    "GeneralizedTime": ('"20260102030405Z"', '"20260102030405.5Z"', '"20261302030405Z"'),
    "DATE": ('"2024-02-29"', '"1582-01-01"', '"2023-02-29"'),
    "TIME-OF-DAY": ('"24:00:00"', '"23:59:60"', '"24:00:01"'),
    "DATE-TIME": ('"2020-12-31T24:00:00"', '"1999-01-01T00:00:00"', '"2020-12-32T00:00:00"'),
    "DURATION": ('"P1Y2M3DT4H5M6S"', '"PT0,25H"', '"P1X"'),
}
#: Values each restricted character string type holds, by its cells too where X.680 41.8 gives it some.
TEXTS = {
    "UTF8String": ('"abc"', '""', '"a""b"', "{ 0, 1, 246, 11 }", '{ "x", "y" }'),
    "IA5String": ('"abc"', '"Hello, World!"', "{ 1, 11 }", '{ "tab" }'),
    "PrintableString": ('"Hello World"', '"a=b"', '{ "ab", "cd" }'),
    "VisibleString": ('"a_b"', '""'),
    "NumericString": ('"0123"', '"1 2"'),
    "BMPString": ('"abc"', "{ 0, 0, 32, 172 }"),
    "GeneralString": ('"abc"', '""'),
    "UniversalString": ('"abc"', "{ 0, 16, 255, 255 }"),
}
#: REAL's value notation (X.680 21), each kind.
REALS = (
    "0",
    "5",
    "-7",
    "1.5",
    "-0.0",
    "3.14159E0",
    "1.50E3",
    "0.001",
    "PLUS-INFINITY",
    "MINUS-INFINITY",
    "NOT-A-NUMBER",
    "{ mantissa 5, base 10, exponent -1 }",
    "{ mantissa -3, base 2, exponent 7 }",
    "{ mantissa 1200, base 10, exponent 0 }",
)


class LowerGen:
    """One module's assignments, each built only from what the module (or one it imports) assigns.

    `types` is what each assigned type holds, by its kind (int, enum, bits, str, octets, bool, null, oid, roid, real,
    iri, time, seq, set, choice, seqof, setof, embedded, or opaque where this generator writes no value of it); an
    inline type is one more entry, under a key no reference names (`#7`)."""

    def __init__(
        self, rng: random.Random, name: str = "M", imports: tuple = (), wrong: float = 0.02
    ):
        self.rng = rng
        self.name = name
        self.wrong = wrong
        self.lines: list[str] = []
        self.types: dict[str, str] = {}
        self.base: dict[str, str] = {}  # the built-in type under a str, iri or time
        self.ranges: dict[str, tuple[int, int]] = {}  # an INTEGER's root, as far as this knows it
        self.enums: dict[str, list[str]] = {}
        self.bits: dict[str, list[str]] = {}
        self.element: dict[str, str] = {}  # a SEQUENCE OF's or SET OF's element
        self.seqs: dict[str, list[tuple[str, str, bool]]] = {}  # (component, its type, droppable)
        self.choices: dict[str, list[tuple[str, str]]] = {}
        self.values: dict[
            str, tuple[str, str]
        ] = {}  # value name -> (its kind, its type as written)
        self.imported = imports  # (module, names, kinds) the module may use
        self.counter = 0

    def fresh(self, stem: str) -> str:
        self.counter += 1
        return f"{stem}{self.counter}"

    def chance(self, p: float) -> bool:
        return self.rng.random() < p

    def oops(self) -> bool:
        return self.rng.random() < self.wrong

    def hold(self, kind: str, key: str | None = None, **facts) -> str:
        """What a type written here holds, under `key`, or under one no reference names."""
        key = key or self.fresh("#")
        self.types[key] = kind
        for fact, value in facts.items():
            getattr(self, fact)[key] = value
        return key

    def same(self, key: str, name: str, source: "LowerGen | None" = None) -> None:
        """`name` holds what `key` does, here or in the module `source` writes."""
        source = source or self
        self.types[name] = source.types[key]
        for fact in ("base", "ranges", "enums", "bits", "element", "seqs", "choices"):
            if key in getattr(source, fact):
                getattr(self, fact)[name] = getattr(source, fact)[key]

    # --- values ---------------------------------------------------------------------------------------------------

    def int_value(self) -> str:
        names = [v for v, (k, _) in self.values.items() if k == "int"]
        if names and self.chance(0.3):
            return self.rng.choice(names)
        if self.oops():
            return self.rng.choice(["undefined-value", "TRUE", '"text"', "1.5"])
        return str(self.rng.choice([0, 1, 2, 3, 7, 64, 255, 1000, -1, -128, 2**40, -(2**70)]))

    def value_of(self, key: str, depth: int = 0) -> str | None:
        """A value of the type `key`, or None where this generator writes none."""
        kind = self.types.get(key, "opaque")
        if self.oops():
            return self.rng.choice(
                ["nothing-assigned", "{ 1, 2 }", "NULL", "'0101'B", "x : 1", "{ a 1 }", "2.5"]
            )
        if kind == "int":
            return self.int_value()
        if kind == "enum":  # an imported enumeration's items are its module's: `e0` is one of them
            return self.rng.choice(self.enums.get(key) or ["e0"])
        if kind == "bits":
            names = self.bits.get(key) or []
            if names and self.chance(0.6):
                chosen = self.rng.sample(names, self.rng.randint(0, len(names)))
                return "{ " + ", ".join(chosen) + " }"
            return self.rng.choice(["'1010'B", "'0'B", "''B", "'A5'H", "'F0F'H", "'1000'B"])
        if kind == "str":
            if self.oops():
                return self.rng.choice(
                    [
                        '"\u00e9\t\u20ac"',
                        "{ 0, 0, 216, 0 }",
                        "{ 1, 11 }",
                        '{ "a", { 0, 17, 0, 0 } }',
                    ]
                )
            return self.rng.choice(TEXTS[self.base.get(key, "UTF8String")])
        if kind == "time":
            good = TIMES[self.base.get(key, "DATE")]
            return good[2] if self.oops() else self.rng.choice(good[:2])
        if kind == "iri":
            absolute = self.base.get(key) == "OID-IRI"
            if self.oops():
                absolute = not absolute
            return self.rng.choice(['"/ISO/a/1"', '"/2/é"'] if absolute else ['"a/b"', '"17"'])
        if kind == "real":
            return "1.5E+3" if self.oops() else self.rng.choice(REALS)
        if kind == "octets":
            return self.rng.choice(["'00FF'H", "''H", "'1'B", "'DEADBEEF'H"])
        if kind == "bool":
            return self.rng.choice(["TRUE", "FALSE"])
        if kind == "null":
            return "NULL"
        if kind == "oid":
            return self.oid_value()
        if kind == "roid":
            return self.rng.choice(["{ 10646 5 1 }", "{ 0 }"])
        if kind == "embedded":
            data = "string-value" if self.base.get(key) == "CHARACTER STRING" else "data-value"
            which = self.rng.choice(
                [
                    "fixed : NULL",
                    "syntax : { 1 2 840 }",
                    "presentation-context-id : -129",
                    "syntaxes : { abstract { 1 2 3 }, transfer { 2 1 1 } }",
                    "context-negotiation : { presentation-context-id 3, transfer-syntax { 2 1 1 } }",
                ]
            )
            return f"{{ identification {which}, {data} '00FF'H }}"
        if kind in ("seqof", "setof") and depth < 3:
            held = [
                self.value_of(self.element.get(key, ""), depth + 1)
                for _ in range(self.rng.randint(0, 3))
            ]
            return None if None in held else "{ " + ", ".join(held) + " }"
        if kind in ("seq", "set") and depth < 3 and key in self.seqs:
            parts = []
            for name, held, droppable in self.seqs[key]:
                if droppable and self.chance(0.5):
                    continue
                value = self.value_of(held, depth + 1)
                if value is None:
                    if droppable:
                        continue
                    return None
                parts.append(f"{name} {value}")
            if kind == "set" or self.oops():
                self.rng.shuffle(parts)  # a SET's in any order; a SEQUENCE's, now and then, wrongly
            return "{ " + ", ".join(parts) + " }"
        if kind == "choice" and depth < 3:
            for name, held in self.rng.sample(
                self.choices.get(key, []), len(self.choices.get(key, []))
            ):
                value = self.value_of(held, depth + 1)
                if value is not None:
                    return f"{name} : {value}"
        return None

    def oid_value(self) -> str:
        names = [v for v, (k, _) in self.values.items() if k == "oid"]
        if names and self.chance(0.4):
            return "{ " + self.rng.choice(names) + " " + str(self.rng.randint(0, 9)) + " }"
        return self.rng.choice(
            ["{ iso 3 6 1 }", "{ 1 2 840 113549 }", "{ joint-iso-itu-t 5 }", "{ itu-t(0) 4 }"]
        )

    # --- constraints ------------------------------------------------------------------------------------------------

    def int_constraint(self, within: tuple[int, int] | None = None) -> tuple[str, tuple[int, int]]:
        """A constraint on an INTEGER whose root is `within`, and the root it leaves."""
        least, most = within or (-5, 300)
        least, most = max(least, -(2**40)), min(most, 2**40)
        if most - least < 4:
            return f"({least}..{most})", (least, most)
        lo, hi = sorted(self.rng.sample(range(least, min(most, least + 400) + 1), 2))
        mid = (lo + hi) // 2
        forms = [
            (f"({lo}..{hi})", (lo, hi)),
            (f"({lo}..{hi}, ...)", (lo, hi)),
            (f"({lo}..{hi}, ..., {hi + 1}..{hi + 9})", (lo, hi)),
            (f"(MIN..{hi})", (least, hi)),
            (f"({lo}..MAX)", (lo, most)),
            (f"(MIN<..{hi})", (least, hi)),
            (f"({lo} | {hi})", (lo, hi)),
            (f"({lo}..<MAX)", (lo, most)),
            (f"(({lo}..{hi}) ^ ({lo}..MAX))", (lo, hi)),
            (f"(ALL EXCEPT {mid})", (least, most)),
            (f"({lo}..{hi} EXCEPT {mid})", (lo, hi)),
            (f"({lo}..{hi} EXCEPT {lo})", (lo, hi)),
            (f"(INTEGER ({lo}..{hi}))", (lo, hi)),  # a type written where a contained one is named
            (f"(INCLUDES INTEGER ({lo}..{hi}, ...))", (lo, hi)),
            (f"((({lo}..{mid}) | ({hi}..{hi})) ^ ({mid}..{hi}))", (mid, hi)),
            (f"({lo}..{hi}) (CONSTRAINED BY {{ -- words -- }})", (lo, hi)),
        ]
        ints = [n for n in self.ranges if n[0] != "#" and self.types.get(n) == "int"]
        if ints:
            other = self.rng.choice(ints)
            low, high = self.ranges[other]
            if low <= most and high >= least:
                forms.append((f"({other})", (max(low, least), min(high, most))))
                forms.append((f"(INCLUDES {other})", (max(low, least), min(high, most))))
                forms.append((f"({other} | {lo}..{hi})", (min(low, lo), max(high, hi))))
        if self.oops():
            forms = [
                (text, (lo, hi))
                for text in (
                    f"({hi + 10}..{lo})",
                    "(undefined-bound..5)",
                    "(MIN)",
                    '("a")',
                    "(SIZE (1))",
                    "(1.5..2)",
                    "(BOOLEAN)",
                    f"(({lo}..{lo}) ^ ({hi}..{hi}))",  # disjoint: refused, whichever part is the lower
                    f"(({hi}..{hi}) ^ ({lo}..{lo}))",
                    f"({lo}..{hi}) ({hi + 1}..{hi + 2})",
                )
            ]
        text, root = self.rng.choice(forms)
        if self.chance(0.15) and root[1] - root[0] >= 4:  # serial application
            more, root = self.int_constraint(root)
            text = f"{text} {more}"
        return text, root

    def size_constraint(self) -> str:
        lo = self.rng.randint(0, 4)
        hi = lo + self.rng.randint(0, 40)
        return self.rng.choice(
            [
                f"(SIZE ({lo}..{hi}))",
                f"(SIZE ({lo}..{hi}, ...))",
                f"(SIZE ({lo}..MAX, ...))",
                f"(SIZE ({self.int_value() if self.oops() else hi}))",
                f"SIZE ({lo}..MAX)",
                f"(SIZE ({lo}) | SIZE ({hi}))",
                f"(SIZE ({lo}..{hi} EXCEPT {hi + 1}))",
                f"(SIZE ({lo}..{hi})) (SIZE ({hi}))",
                f"(SIZE (MIN..{hi}))",
                f"(SIZE (INTEGER ({lo}..{hi})))",
            ]
        )

    def text_constraint(self, base: str) -> str:
        """A constraint on the string type `base`, every character it names one of the type's."""
        numeric = base == "NumericString"
        one, two = ('"0".."4"', '"3".."9"') if numeric else ('"a".."m"', '"g".."z"')
        forms = [
            "",
            self.size_constraint(),
            f"(FROM ({one}))",
            f"(FROM ({one}), ...)",
            f"(FROM ({two}) ^ SIZE (1..8))",
            f"(FROM ({one}) ^ FROM ({two}))",
            f"(FROM ({one})) (SIZE (2..5))",
            f"(SIZE (1..5) | FROM ({two}))",
            f"(FROM ({one} | {two}))",
            f"(FROM (MIN..{two.split('..')[1]}))",
            f"(FROM ({one.split('..')[0]}<..MAX))" if base != "UniversalString" else "",
            f"(FROM (ALL EXCEPT {two}))",
            f"({TEXTS[base][0]})",
            f"(SIZE (1..9)) ({TEXTS[base][0]} | {TEXTS[base][0]})",
        ]
        if base in ("VisibleString", "IA5String", "UTF8String"):
            forms += [
                "(NumericString)",
                "(FROM (PrintableString))",
                "(PrintableString (SIZE (1..4)))",
            ]
        if self.oops():
            forms = [
                '(FROM ("a".."c") ^ FROM ("x".."z"))',
                "(1..5)",
                '(FROM ("ab".."c"))',
                "(BOOLEAN)",
                '(FROM ("\u20ac" | "\u00e9"))',
                '("\u65e5\u672c")',
                "(FROM ({ 0, 0, 216, 0 }))",
                "(FROM (MIN))",
                "(SIZE (-1))",
            ]
        return self.rng.choice(forms)

    # --- types ------------------------------------------------------------------------------------------------------

    def reference(self, kinds: tuple[str, ...] | None = None) -> str | None:
        def fits(name: str, k: str) -> bool:
            if name[0] == "#" or k.startswith("class") or k == "tmpl":
                return False
            return kinds is None or k in kinds

        names = [t for t, k in self.types.items() if fits(t, k)]
        imported = [
            (mod, n)
            for mod, names_, kinds_ in self.imported
            for n, k in zip(names_, kinds_)
            if fits(n, k)
        ]
        if imported and self.chance(0.3):
            mod, n = self.rng.choice(imported)
            return f"{mod}.{n}" if self.chance(0.2) else n
        return self.rng.choice(names) if names else None

    def tag(self, kind: str = "int") -> str:
        cls = self.rng.choice(["", "", "", "APPLICATION ", "PRIVATE ", "UNIVERSAL "])
        mode = self.rng.choice(["", "", " IMPLICIT", " EXPLICIT"])
        if kind in ("choice", "opaque") and mode == " IMPLICIT" and not self.oops():
            mode = ""  # X.680 31.2.7
        return f"[{cls}{self.rng.randint(0, 400)}]{mode} "

    def type_of_kind(self, kind: str, depth: int) -> tuple[str, str]:
        """A fresh inline type of `kind`: its text, and the key that says what it holds."""
        if kind == "int":
            named = ""
            if self.chance(0.2):
                named = " { low(0), high(" + str(self.rng.randint(1, 99)) + ") }"
                if self.oops():
                    named = self.rng.choice([" { low(0), low(1) }", " { low(0), high(0) }"])
            if not self.chance(0.6):
                return "INTEGER" + named, self.hold("int", ranges=(-(2**40), 2**40))
            text, root = self.int_constraint()
            return f"INTEGER{named} {text}", self.hold("int", ranges=root)
        if kind == "bool":
            return "BOOLEAN", self.hold("bool")
        if kind == "null":
            return "NULL", self.hold("null")
        if kind == "oid":
            if self.chance(0.15):
                return "RELATIVE-OID", self.hold("roid")
            return "OBJECT IDENTIFIER", self.hold("oid")
        if kind == "real":
            forms = [
                "",
                "",
                " (0..10)",
                " (1.5 | 2.25)",
                " (-1.5E3..MAX)",
                " (ALL EXCEPT 1.5)",
                " (WITH COMPONENTS { mantissa (-16777215..16777215), base (2), exponent (-149..104) })",
                " (0 | WITH COMPONENTS { mantissa (-16777215..16777215), base (2), exponent (-149..104) })",
                " (WITH COMPONENTS { ..., base (2) }) (0..100)",
                " (WITH COMPONENTS { ..., mantissa (0..9) })",
                " (WITH COMPONENTS { base (10) } | -0 | PLUS-INFINITY)",
                " (WITH COMPONENTS { mantissa (1<..MAX, ..., 1), base (2 | 10), exponent })",
                " (WITH COMPONENTS { mantissa (ALL EXCEPT -9..9), base (ALL EXCEPT 10) } ^ 0.0001..1.5E9)",
                " (MIN<..<MAX EXCEPT NOT-A-NUMBER)",
                " (-0<..{mantissa 3, base 2, exponent -5}, ..., NOT-A-NUMBER)",
                " ((ALL EXCEPT 0) | WITH COMPONENTS { ..., base (2) }) (0..<PLUS-INFINITY)",
            ]
            if self.oops():
                forms = [
                    ' ("a")',
                    " (SIZE (3))",
                    " (1.5<)",
                    " (2.5..1.5)",
                    " (1.5) (2.5)",
                    " (TRUE..2.5)",
                    " (WITH COMPONENTS { base (2), mantissa (1) })",
                    " (WITH COMPONENTS { mantissa (0), base (2) })",
                    " (WITH COMPONENTS { base (3) })",
                    " (WITH COMPONENTS { base (2) PRESENT })",
                    " (WITH COMPONENTS { significand (1) })",
                    " (WITH COMPONENTS { base (2) }) (WITH COMPONENTS { base (10) })",
                    " (PLUS-INFINITY<..MAX, ...) (0..<MAX) (3)",
                ]
            return "REAL" + self.rng.choice(forms), self.hold("real")
        if kind == "iri":
            base = self.rng.choice(["OID-IRI", "RELATIVE-OID-IRI"])
            return base, self.hold("iri", base=base)
        if kind == "time":
            base = self.rng.choice(sorted(TIMES))
            first, second, bad = TIMES[base]
            forms = ["", "", "", f" ({first})", f" ({first} | {second})"]
            if base in ("DATE", "TIME-OF-DAY", "DATE-TIME", "DURATION"):
                forms += [f" ({second}..{first})", f" (MIN..{first})", f" (ALL EXCEPT {first})"]
            if self.oops():
                forms = [f" ({bad})", " (5)"]
            return base + self.rng.choice(forms), self.hold("time", base=base)
        if kind == "pdv":
            base = self.rng.choice(["EXTERNAL", "EMBEDDED PDV", "CHARACTER STRING"])
            text = base
            if (
                self.oops()
            ):  # a constraint on one can fix its identification (X.691 28.1), and is refused
                fixed = "WITH COMPONENTS { ..., identification (WITH COMPONENTS { fixed }) }"
                text += self.rng.choice(
                    [f" ({fixed})", f" ({fixed} | {fixed})", f" (ALL EXCEPT {fixed})", " (5)"]
                )
                if self.chance(0.5):
                    text = f"[{self.rng.randint(0, 9)}] {text}"
            elif self.chance(0.2):
                text += " (CONSTRAINED BY { -- words -- })"
            held = "opaque" if base == "EXTERNAL" else "embedded"
            if base == "EXTERNAL" and self.oops():
                held = "seq"  # a value of it is refused by name
            return text, self.hold(held, base=base, **({"seqs": []} if held == "seq" else {}))
        if kind == "bits":
            names = [f"b{k}" for k in range(self.rng.randint(1, 4))]
            numbers = self.rng.sample(range(0, 12), len(names))
            if self.oops():
                numbers[-1] = self.rng.choice([numbers[0], 2**25])
            items = ", ".join(f"{n}({k})" for n, k in zip(names, numbers))
            text = f"BIT STRING {{ {items} }}"
            if self.chance(0.5):
                least = max(numbers) + 1
                text += " " + self.rng.choice(
                    [
                        f"(SIZE ({least}))",
                        f"(SIZE ({least}..{least + 5}))",
                        f"(SIZE (4..{least + 2}, ...))",
                        f"(SIZE (2 | {least + 3}))",
                        "(SIZE (1..MAX))",
                    ]
                )
            return text, self.hold("bits", bits=names)
        if kind == "str":
            base = self.rng.choice(sorted(TEXTS))
            text = f"{base} {self.text_constraint(base)}".strip()
            return text, self.hold("str", base=base)
        if kind == "octets":
            text = "OCTET STRING" + (" " + self.size_constraint() if self.chance(0.4) else "")
            if self.chance(0.1):
                text = f"OCTET STRING (CONTAINING {self.reference() or 'INTEGER'})"
            return text, self.hold("octets")
        if kind == "seqof":
            word = self.rng.choice(["SEQUENCE", "SET"])
            elem = self.reference(("int", "str", "bits", "oid", "real", "enum")) or "INTEGER"
            known = elem.split(".")[-1]
            held = known if known in self.types else self.hold("int")
            key = self.hold("setof" if word == "SET" else "seqof", element=held)
            if not self.chance(0.4):
                return f"{word} OF {elem}", key
            lo = self.rng.randint(0, 3)
            hi = str(lo + self.rng.randint(0, 9))
            bound = self.int_value() if self.oops() else self.rng.choice([hi, "MAX"])
            ext = ", ..." if self.chance(0.3) else ""
            return f"{word} (SIZE ({lo}..{bound}{ext})) OF {elem}", key
        return self.constructed(kind, depth)

    KINDS = (
        "int",
        "int",
        "bool",
        "str",
        "oid",
        "octets",
        "null",
        "seqof",
        "real",
        "bits",
        "iri",
        "time",
        "pdv",
    )

    def constructed(self, kind: str, depth: int, name: str | None = None) -> tuple[str, str]:
        key = self.hold(kind, name)
        members: list[tuple[str, str, bool]] = []
        items: list[str] = []
        n = self.rng.randint(0 if kind != "choice" else 1, 5)
        tagged_all = self.chance(0.9 if kind == "choice" else 0.3)
        markers = 0
        for k in range(n):
            cname = f"c{k}"
            ref = self.reference() if self.chance(0.5) else None
            if ref == name:
                ref = None  # a type that holds itself is `recursive`'s
            if ref and (depth >= 2 or self.chance(0.6)):
                text, held = ref, ref.split(".")[-1]
                if held not in self.types:
                    held = self.hold("opaque")
            else:
                more = ("seq", "set", "choice") if depth < 2 else ()
                text, held = self.type_of_kind(self.rng.choice(self.KINDS + more), depth + 1)
            holds = self.types[held]
            tag = self.tag(holds) if tagged_all or self.chance(0.2) else ""
            text = f"{cname} {tag}{text}"
            droppable = False
            if kind != "choice":
                if self.chance(0.2):
                    text += " OPTIONAL"
                    droppable = True
                elif self.chance(0.35):
                    named = [
                        v for v, (_k, written) in self.values.items() if ref and written == ref
                    ]
                    value = (
                        self.rng.choice(named)
                        if named and self.chance(0.5)
                        else self.value_of(held)
                    )
                    if value is not None:
                        text += f" DEFAULT {value}"
                        droppable = True
            items.append(text)
            members.append((cname, held, droppable or markers == 1))
            if self.chance(0.12) and markers < 2:
                items.append("...")
                markers += 1
        if self.chance(0.15):
            optional = kind != "choice"  # a CHOICE's alternatives are never OPTIONAL
            group = ", ".join(
                f"g{k} [{500 + k}] INTEGER" + (" OPTIONAL" if optional and self.chance(0.4) else "")
                for k in range(self.rng.randint(1, 3))
            )
            if markers == 0:
                items.append("...")
            items.append(f"[[ {group} ]]")
        if kind != "choice" and self.chance(0.12):
            # another type of its kind: the type itself is refused, now and then
            others = [
                t for t, k in self.types.items() if k == kind and t[0] != "#" and t in self.seqs
            ]
            if name and self.oops():
                others = [name]
            if others:
                items.insert(0, f"COMPONENTS OF {self.rng.choice(others)}")
                self.types[key] = "opaque"  # its component names may be the ones written here
        if kind == "choice":
            self.choices[key] = [(c, t) for c, t, _d in members]
        else:
            self.seqs[key] = members
        word = {"seq": "SEQUENCE", "set": "SET", "choice": "CHOICE"}[kind]
        return f"{word} {{ " + ", ".join(items) + " }", key

    def enumeration(self) -> tuple[str, list[str]]:
        """An ENUMERATED: some items numbered, its additions ascending (X.680 20)."""
        root = [f"e{k}" for k in range(self.rng.randint(1, 5))]
        spare = self.rng.sample(range(-3, 20), len(root))
        items = [f"{e}({n})" if self.chance(0.4) else e for e, n in zip(root, spare)]
        added = [f"x{k}" for k in range(self.rng.randint(0, 3))] if self.chance(0.4) else None
        if added is not None:
            numbers = sorted(self.rng.sample(range(30, 60), len(added)))
            if self.oops():
                numbers.reverse()
            items += ["..."] + [
                f"{e}({n})" if self.chance(0.5) else e for e, n in zip(added, numbers)
            ]
        if self.oops():
            items.insert(0, root[-1])
        return f"ENUMERATED {{ {', '.join(items)} }}", root + (added or [])

    def assignment(self) -> None:
        roll = self.rng.random()
        imported_templates = [
            n for _, names, kinds in self.imported for n, k in zip(names, kinds) if k == "tmpl"
        ]
        if (
            imported_templates and roll < 0.15
        ):  # another module's template, in its own environment (X.683 9.8)
            arg = self.reference() or self.rng.choice(
                ["INTEGER", "[3] BOOLEAN", "SEQUENCE { a INTEGER }"]
            )
            if self.chance(0.3):
                arg = "[" + str(self.rng.randint(0, 9)) + "] " + arg
            name = self.fresh("Use")
            self.lines.append(f"{name} ::= {self.rng.choice(imported_templates)} {{ {arg} }}")
            self.types[name] = "opaque"
            return
        if roll < 0.08:
            name = self.fresh("Enum")
            text, items = self.enumeration()
            self.lines.append(f"{name} ::= {text}")
            self.hold("enum", name, enums=items)
        elif roll < 0.42:
            kind = self.rng.choice(self.KINDS)
            name = self.fresh(kind.capitalize() if kind != "int" else "Int")
            text, held = self.type_of_kind(kind, 0)
            if self.chance(0.15):
                text = self.tag(self.types[held]) + text
            self.lines.append(f"{name} ::= {text}")
            self.same(held, name)
        elif roll < 0.68:
            kind = self.rng.choice(["seq", "seq", "set", "choice"])
            name = self.fresh({"seq": "Seq", "set": "Set", "choice": "Choice"}[kind])
            text, _held = self.constructed(kind, 0, name)
            if self.chance(0.12):
                text = self.tag(kind) + text
            self.lines.append(f"{name} ::= {text}")
        elif roll < 0.71 and any(k[0] != "#" for k in self.choices):
            choice = self.rng.choice(sorted(k for k in self.choices if k[0] != "#"))
            alts = self.choices[choice] or [("c0", "")]
            name = self.fresh("Sel")
            alt, held = self.rng.choice(alts)
            if self.oops():
                alt = "no-such-alt"
            self.lines.append(f"{name} ::= {alt} < {choice}")
            if held in self.types:
                self.same(held, name)
            else:
                self.types[name] = "opaque"
        elif roll < 0.77:
            self.alias()
        elif roll < 0.84:
            name = self.fresh("v")
            target = self.reference()
            held = target.split(".")[-1] if target else ""
            value = self.value_of(held) if held in self.types else None
            if value is not None:
                self.lines.append(f"{name} {target} ::= {value}")
                self.values[name] = (self.types[held], target)
            else:
                self.lines.append(f"{name} INTEGER ::= {self.int_value()}")
                self.values[name] = ("int", "INTEGER")
        elif roll < 0.87:
            name = self.fresh("oid")
            self.lines.append(f"{name} OBJECT IDENTIFIER ::= {self.oid_value()}")
            self.values[name] = ("oid", "OBJECT IDENTIFIER")
        elif roll < 0.91:
            self.recursive()
        elif roll < 0.95:
            self.parameterized()
        else:
            self.information_objects()

    def alias(self) -> None:
        """A type that is another one, constrained once more (X.680 50.11)."""
        target = self.reference(("int", "str", "octets", "seqof", "setof", "real", "bits"))
        if target is None:
            return
        held = target.split(".")[-1]
        name = self.fresh("Alias")
        kind = self.types.get(held, "opaque")
        text = ""
        if kind == "int":
            text, root = self.int_constraint(self.ranges.get(held))
            self.same(held, name)
            self.ranges[name] = root
        elif held in self.types:
            text = {
                "str": self.rng.choice(["(SIZE (0..MAX))", "(CONSTRAINED BY { })"]),
                "octets": "(SIZE (0..MAX, ...))",
                "seqof": "(SIZE (0..MAX))",
                "setof": "(SIZE (0..MAX))",
                "real": self.rng.choice(
                    [
                        "(0..100)",
                        "(WITH COMPONENTS { ..., base (2) })",
                        "(-0..MAX)",
                        "(-7.25<..1E30)",
                    ]
                ),
                "bits": "(SIZE (0..64))",
            }[kind]
            self.same(held, name)
        self.lines.append(f"{name} ::= {target} {text}")
        self.types.setdefault(name, "opaque")

    def recursive(self) -> None:
        """A recursive type, and a type that names it: under a tag, or under a constraint its own is applied to once
        the type it names is built."""
        name = self.fresh("Rec")
        self.types[name] = "opaque"
        form = self.rng.choice(
            [
                f"SEQUENCE {{ v INTEGER, next {name} OPTIONAL }}",
                f"SEQUENCE {{ kids SEQUENCE OF {name} }}",
                f"CHOICE {{ leaf INTEGER, node [0] {name} }}",
                f"CHOICE {{ leaf INTEGER, node SEQUENCE OF {name} }}",
                f"SEQUENCE {{ a [1] IMPLICIT {name} OPTIONAL }}",
                "",
            ]
            + ([name] if self.oops() else [])  # names only itself: no type
        )
        if form:
            self.lines.append(f"{name} ::= {form}")
            return
        through = self.fresh("Rec")
        self.types[through] = "opaque"
        size = self.rng.choice([" (SIZE (1..2))", " (SIZE (0..MAX, ...))", ""])
        mutual = [f"{name} ::= SEQUENCE OF {through}", f"{through} ::= {name}{size}"]
        user = self.fresh("Use")
        self.types[user] = "opaque"
        mutual.append(f"{user} ::= {self.rng.choice([self.tag(), ''])}{through} (SIZE (2..9))")
        self.rng.shuffle(mutual)
        self.lines += mutual

    def parameterized(self) -> None:
        templates = [t for t, k in self.types.items() if k == "tmpl" and t not in self.lines_text()]
        if templates and self.chance(
            0.6
        ):  # another module's template, instantiated here (X.683 9.8)
            arg = self.reference() or self.rng.choice(
                ["INTEGER", "[3] BOOLEAN", "SEQUENCE { a INTEGER }"]
            )
            self.lines.append(f"{self.fresh('Use')} ::= {self.rng.choice(templates)} {{ {arg} }}")
            return
        name = self.fresh("Tmpl")
        form = self.rng.choice(
            ["type-value", "type", "valueset", "valueset", "class", "nested", "bounds", "object"]
        )
        if form == "type-value":
            self.lines.append(
                f"{name} {{ Elem, INTEGER : ub }} ::= SEQUENCE (SIZE (1..ub)) OF Elem"
            )
            elem = self.reference(("int", "bool", "str")) or "INTEGER"
            self.lines.append(
                f"{self.fresh('Use')} ::= {name} {{ {elem}, {self.rng.randint(1, 9)} }}"
            )
            self.lines.append(
                f"{self.fresh('Use')} ::= {name} {{ {elem}, {self.rng.randint(1, 9)} }}"
            )
        elif form == "type":
            self.lines.append(f"{name} {{ T }} ::= SEQUENCE {{ item [0] T, tail [1] T OPTIONAL }}")
            self.types[name] = "tmpl"
            for _ in range(self.rng.randint(1, 3)):
                arg = self.reference() or self.rng.choice(
                    ["INTEGER", "BOOLEAN", "[5] IMPLICIT INTEGER"]
                )
                self.lines.append(f"{self.fresh('Use')} ::= {name} {{ {arg} }}")
        elif form == "valueset":
            body = self.rng.choice(
                [
                    "SEQUENCE { x INTEGER (Allowed) }",
                    "SEQUENCE { x INTEGER (Allowed | 90..99), y INTEGER (0..50) (Allowed) }",
                    "SEQUENCE OF INTEGER (INTEGER (Allowed))",
                ]
            )
            self.lines.append(f"{name} {{ INTEGER : Allowed }} ::= {body}")
            sets = ["{ 1 | 2 | 3 }", "{ 1..9, ... }", "{ 1..9, ..., 20 }", "{ ALL EXCEPT 5 }"]
            named = self.reference(("int",))
            if named:
                sets += [
                    named,
                    f"{{ {named} }}",
                    f"{self.name}.{named}" if "." not in named else named,
                ]
            if self.oops():
                sets = ["{ }", "{ TRUE }", '{ "a" }', "7", "NoSuchSet"]
            self.lines.append(f"{self.fresh('Use')} ::= {name} {{ {self.rng.choice(sets)} }}")
        elif form == "bounds":  # each dummy a value, where a constraint takes one
            governor, held, first, second = self.rng.choice(
                [
                    ("INTEGER", "INTEGER (0..v | w)", "5", "9"),
                    ("INTEGER", "IA5String (SIZE (1..v)) (SIZE (w))", "7", "3"),
                    ("IA5String", "IA5String (v | w)", '"ab"', '{ "c", { 1, 11 } }'),
                    ("IA5String", "IA5String (FROM (v..w))", '"a"', '"f"'),
                    ("REAL", "REAL (v..w)", "-1.5", "{ mantissa 3, base 10, exponent 1 }"),
                    ("REAL", "REAL (-9.5<..w | v)", "-15", "0.25"),
                    (
                        "INTEGER",
                        "REAL (WITH COMPONENTS { mantissa (v..w), base (2) } | 0.5)",
                        "5",
                        "9",
                    ),
                    ("BOOLEAN", "BOOLEAN (v)", "TRUE", "FALSE"),
                ]
            )
            if self.oops():
                first = self.rng.choice(["NULL", '"\u00e9"', "TRUE", "2.5"])
            self.lines.append(
                f"{name} {{ {governor} : v, {governor} : w }} ::= SEQUENCE {{ x {held} DEFAULT "
                + ("v }" if self.oops() else ("w }" if governor != "INTEGER" else "3 }"))
            )
            self.lines.append(f"{self.fresh('Use')} ::= {name} {{ {first}, {second} }}")
        elif form == "object":  # an object, and what `.&field` of the dummy that stands for it is
            cls = self.fresh("CLASS-").upper()
            self.types[cls] = "class-own"
            self.lines.append(
                f"{cls} ::= CLASS {{ &id INTEGER UNIQUE, &Type, &next {cls} OPTIONAL }} WITH SYNTAX "
                "{ ID &id TYPE &Type [NEXT &next] }"
            )
            one, two = self.fresh("obj"), self.fresh("obj")
            self.lines.append(f"{one} {cls} ::= {{ ID 4 TYPE BOOLEAN }}")
            self.lines.append(
                f"{two} {cls} ::= {{ ID 6 TYPE {self.reference() or 'NULL'} NEXT {one} }}"
            )
            sole = self.fresh("Sole-")  # a component relation constraint names its set (X.682 10.7)
            self.lines.append(f"{sole} {{ {cls} : one }} {cls} ::= {{ one }}")
            body = self.rng.choice(
                [
                    f"SEQUENCE {{ v {cls}.&Type ({{ob}}), n INTEGER DEFAULT ob.&id }}",
                    f"SEQUENCE {{ n INTEGER (0..ob.&id), s {cls}.&id ({{ob, ...}}) }}",
                    f"SEQUENCE {{ i {cls}.&id ({{ob}}), v {cls}.&Type ({{{sole} {{ob}}}}{{@i}}) }}",
                ]
            )
            self.lines.append(f"{name} {{ {cls} : ob }} ::= {body}")
            actual = self.rng.choice([one, two, two, "{ ID 9 TYPE INTEGER }"])
            if self.oops():
                actual = self.rng.choice(["7", "no-such-object", f"{{ {one} }}"])
            self.lines.append(f"{self.fresh('Use')} ::= {name} {{ {actual} }}")
        elif form == "class":
            self.information_objects(template=name)
        else:
            inner = self.fresh("Inner")
            self.lines.append(f"{inner} {{ T }} ::= CHOICE {{ one [0] T, two [1] T }}")
            self.lines.append(f"{name} {{ T }} ::= SEQUENCE {{ wrap {inner} {{ T }} }}")
            self.lines.append(
                f"{self.fresh('Use')} ::= {name} {{ {self.reference() or 'INTEGER'} }}"
            )

    def information_objects(self, template: str | None = None) -> None:
        # a class of this module, or (when one is imported) another module's: its objects are then read by the
        # lowering in the class's syntax, which the parser did not have (`Lowerer._settings_of`)
        imported_classes = [t for t, k in self.types.items() if k.startswith("class")]
        if imported_classes and self.chance(0.5):
            cls = self.rng.choice(imported_classes)
            with_syntax = self.types[cls] == "class-ws"
        else:
            cls = self.fresh("CLASS-").upper()
            with_syntax = self.chance(0.6)
            self.lines.append(
                f"{cls} ::= CLASS {{ &id INTEGER UNIQUE, &Type OPTIONAL, &flag BOOLEAN DEFAULT FALSE, "
                f"&next {cls} OPTIONAL }}"
                + (
                    " WITH SYNTAX { ID &id [TYPE &Type] [FLAG &flag] [NEXT &next] }"
                    if with_syntax
                    else ""
                )
            )
            self.types[cls] = "class-ws" if with_syntax else "class"
        objs = []
        for k in range(self.rng.randint(1, 3)):
            obj = self.fresh("obj")
            t = self.reference() or "INTEGER"
            nxt = objs[-1] if objs and self.chance(0.4) else None
            if with_syntax:
                body = (
                    f"ID {k + 1}"
                    + (f" TYPE {t}" if self.chance(0.8) else "")
                    + (" FLAG TRUE" if self.chance(0.3) else "")
                )
                body += f" NEXT {nxt}" if nxt else ""
            else:
                body = f"&id {k + 1}" + (f", &Type {t}" if self.chance(0.8) else "")
                body += f", &next {nxt}" if nxt else ""
            self.lines.append(f"{obj} {cls} ::= {{ {body} }}")
            objs.append(obj)
            if self.chance(
                0.3
            ):  # a value from an object (X.681 15), through an object field now and then
                path = f"{obj}.&next.&id" if nxt and self.chance(0.5) else f"{obj}.&id"
                vname = self.fresh("v")
                self.lines.append(f"{vname} INTEGER ::= {path}")
                self.values[vname] = ("int", "INTEGER")
        objset = self.fresh("Set-")
        inline = "{ ID 9 TYPE BOOLEAN }" if with_syntax else "{ &id 9, &Type BOOLEAN }"
        members = " | ".join(objs + ([inline] if self.chance(0.4) else []))
        self.lines.append(
            f"{objset} {cls} ::= {{ {members}{', ...' if self.chance(0.4) else ''} }}"
        )
        name = self.fresh("Msg")
        if self.chance(0.25):
            # X.682 10.3: the object set of a simple table constraint, written in place; a component relation constraint
            # names one (10.7), which is the same for having the same objects (10.15)
            spec = " | ".join(objs[: self.rng.randint(1, len(objs))]) + (
                ", ..." if self.chance(0.5) else ""
            )
            few = self.fresh("Few-")
            self.lines.append(f"{few} {cls} ::= {{ {spec} }}")
            related = spec if self.oops() else few
            self.lines.append(
                f"{name} ::= SEQUENCE {{ id {cls}.&id ({{{spec}}}), val {cls}.&Type ({{{related}}}{{@id}}) }}"
            )
            self.types[name] = "seq"
            return
        if self.chance(0.25):
            self.related(cls, objset, name)
            return
        if self.chance(
            0.25
        ):  # X.683: a parameterized object set, instantiated in a table constraint
            pset = self.fresh("PSet-")
            self.lines.append(f"{pset} {{ {cls} : extra }} {cls} ::= {{ {objs[0]} | extra }}")
            self.lines.append(
                f"{name} ::= SEQUENCE {{ id {cls}.&id ({{{pset} {{{objs[-1]}}}}}), "
                f"val {cls}.&Type ({{{pset} {{{objs[-1]}}}}}{{@id}}) }}"
            )
            self.types[name] = "seq"
            return
        if template:
            self.lines.append(
                f"{template} {{ {cls} : Objs }} ::= SEQUENCE {{ id {cls}.&id ({{Objs}}), "
                f"val {cls}.&Type ({{Objs}}{{@id}}) }}"
            )
            self.lines.append(f"{name} ::= {template} {{ {{{objset}}} }}")
        else:
            self.lines.append(
                f"{name} ::= SEQUENCE {{ id {cls}.&id ({{{objset}}}), val {cls}.&Type ({{{objset}}}{{@id}}), "
                f"flag {cls}.&flag OPTIONAL }}"
            )
        self.types[name] = "seq"
        if self.chance(0.6):
            self.lines.append(
                f"{self.fresh('Open')} ::= SEQUENCE {{ v {cls}.&Type DEFAULT {self.open_value()} }}"
            )

    def related(self, cls: str, objset: str, name: str) -> None:
        """X.682 10.8 to 10.15: a relation of a type or of a value, up out of the structure it is in or down into one
        beside it, by one name or more."""
        rng = self.rng

        def by(*ats: str) -> str:
            of = rng.choice(["&Type", "&Type", "&flag", "&id", "&next.&id"])
            return f"{cls}.{of} ({{{objset}}}{{{rng.choice(ats)}}})"

        key = f"id {cls}.&id ({{{objset}}})"
        forms = [
            [f"a {by('@head.id', '@.head.id')}", f"head SEQUENCE {{ {key}, n NULL }}"],
            [key, f"in SEQUENCE {{ n NULL, a {by('@id', '@..id')} }}"],
            [key, f"in SEQUENCE OF SEQUENCE {{ a {by('@id', '@...id')} OPTIONAL }}"],
            [key, f"in SEQUENCE OF {by('@id', '@.id')}"],
            [key, f"in CHOICE {{ a [0] {by('@id', '@.id')}, b [1] NULL }}"],
            [
                key,
                f"two SET {{ id [0] {cls}.&next.&id ({{{objset}}}), a [1] {by('@id, @.id', '@.id', '@two.id')} }}",
            ],
            [key, f"in OCTET STRING (CONTAINING {by('@id', '@.id')})"],
            [f"pick CHOICE {{ {key}, b NULL }}", f"a {by('@pick.id', '@.pick.id')} OPTIONAL"],
            [key, f"a {by('@other')}", f"other {cls}.&flag ({{{objset}}}{{@id}})"],
        ]
        if (
            self.oops()
        ):  # to nothing, to a list, past the outermost, to a component of another kind, to itself
            forms = [
                [key, f"a {by('@no', '@.id.no', '@..id', '@a')}"],
                [key, f"in SEQUENCE OF SEQUENCE {{ a {by('@..id', '@....id', '@.id')} }}"],
                [f"id {rng.choice([f'{cls}.&id', 'INTEGER', f'{cls}.&Type'])}", f"a {by('@id')}"],
                [f"pick CHOICE {{ {key}, a [1] {by('@pick.id')} }}"],
            ]
        parts = rng.choice(forms)
        if self.chance(0.6):  # whatever the module's default is, no two have one tag
            split = [part.split(" ", 1) for part in parts]
            parts = [f"{name} [{number}] {of}" for number, (name, of) in enumerate(split)]
        of = rng.choice(["SEQUENCE", "SEQUENCE", "SET"])
        self.lines.append(f"{name} ::= {of} {{ {', '.join(parts)} }}")
        self.types[name] = "seq"

    def open_value(self) -> str:
        """An open type value (X.681 14.6): its DER is the default the inventory carries -- a sign octet, a long
        length, a tag number past 30, a SET OF to sort."""
        long = "".join(
            f"{self.rng.randrange(256):02X}" for _ in range(self.rng.choice([1, 130, 200]))
        )
        return self.rng.choice(
            [
                "INTEGER : 5",
                f"INTEGER : {self.rng.choice([127, 128, 255, 256, -128, -129, 32768, -1])}",
                f"[{self.rng.choice([30, 31, 40, 200])}] INTEGER : 7",
                "[31] INTEGER : 7",  # the first tag number past the one-octet form
                "[APPLICATION 31] BOOLEAN : TRUE",
                "[APPLICATION 100] INTEGER : 1",
                f"OCTET STRING : '{long}'H",
                "SET OF INTEGER : { 3, 1, 2, 300, -5 }",
                "SET OF OCTET STRING : { 'FF'H, '00'H, '0000'H, 'FF00'H }",
                'UTF8String : "open"',
                "BOOLEAN : TRUE",
            ]
        )

    def lines_text(self) -> str:
        return "\n".join(self.lines)

    def text(
        self,
        count: int,
        tag_default: str | None = None,
        header_oid: str = "",
        exports: str = "",
        imports: str = "",
    ) -> str:
        for _ in range(count):
            self.assignment()
        if self.oops():
            self.lines.append("Broken ::= SEQUENCE { a Nowhere-Assigned }")
        tags = tag_default or self.rng.choice(
            ["", "EXPLICIT TAGS", "IMPLICIT TAGS", "AUTOMATIC TAGS", "AUTOMATIC TAGS"]
        )
        head = f"{self.name}{header_oid} DEFINITIONS {tags} ::= BEGIN\n"
        return head + exports + imports + "\n".join(self.lines) + "\nEND\n"


#: S1AP's shape (TS 36.413 as asn1c's examples carry it): a class written in one module, whose value fields' types
#: only that module imports, and object sets of that class written in a module that imports the class alone.
CLASS_HOME_MODULES = (
    (
        "Common",
        "Common DEFINITIONS AUTOMATIC TAGS ::= BEGIN\n"
        "Id ::= INTEGER (0..65535)\nCrit ::= ENUMERATED { reject, ignore, notify }\n"
        "Pick ::= CHOICE { a INTEGER, b BOOLEAN }\nEND\n",
    ),
    (
        "Containers",
        "Containers DEFINITIONS AUTOMATIC TAGS ::= BEGIN\nIMPORTS Id, Crit, Pick FROM Common;\n"
        "IES ::= CLASS { &id Id UNIQUE, &crit Crit, &pick Pick OPTIONAL, &Value }"
        " WITH SYNTAX { ID &id CRIT &crit [PICK &pick] TYPE &Value }\n"
        "Field { IES : Set } ::= SEQUENCE { id IES.&id ({Set}), crit IES.&crit ({Set}{@id}),"
        " value IES.&Value ({Set}{@id}) }\n"
        "Container { IES : Set } ::= SEQUENCE (SIZE (0..16)) OF Field {{Set}}\nEND\n",
    ),
    (
        "Contents",
        "Contents DEFINITIONS AUTOMATIC TAGS ::= BEGIN\nIMPORTS IES, Container FROM Containers;\n"
        "Setup ::= SEQUENCE { ies Container {{SetupIEs}}, ... }\n"
        "SetupIEs IES ::= { { ID 1 CRIT reject PICK a : 4 TYPE INTEGER } |"
        " { ID 2 CRIT ignore TYPE BOOLEAN }, ... }\n"
        "Probe ::= SEQUENCE { id IES.&id ({SetupIEs}), pick IES.&pick ({SetupIEs}{@id}) OPTIONAL }\n"
        "END\n",
    ),
)


#: A class whose field type is a CHOICE still being built when a module that imports the class tags
#: it: Contents' B is the field, A tags B, and the CHOICE holds an A (the two modules import each
#: other). Contents names a `Pick` of its own, an INTEGER: the field's type is Containers' CHOICE, so
#: A's IMPLICIT-environment tag on B is EXPLICIT (X.680 31.2.7), read from Containers' definition.
CLASS_HOME_CYCLE = (
    (
        "Containers",
        "Containers DEFINITIONS AUTOMATIC TAGS ::= BEGIN\nIMPORTS A FROM Contents;\n"
        "Pick ::= CHOICE { a INTEGER, c A }\n"
        "IES ::= CLASS { &id INTEGER UNIQUE, &pick Pick OPTIONAL } WITH SYNTAX { ID &id [PICK &pick] }\n"
        "END\n",
    ),
    (
        "Contents",
        "Contents DEFINITIONS IMPLICIT TAGS ::= BEGIN\nIMPORTS IES FROM Containers;\n"
        "B ::= IES.&pick\nA ::= SEQUENCE { x [0] B OPTIONAL }\nPick ::= INTEGER\nEND\n",
    ),
)


#: What a module offers, spelled for one `name`: K's and N's assign the same names to different things, so which of
#: them a reference in M denotes shows in what M's type T is. Their classes' WITH SYNTAX swap two fields' words.
_OFFERED = """Ty{name} ::= NULL
Ty ::= INTEGER (0..{n})
Ch ::= CHOICE {{ from{name} INTEGER (0..{n}) }}
Se ::= SEQUENCE {{ from{name} INTEGER }}
P {{X}} ::= SEQUENCE {{ from{name} X }}
Pv {{INTEGER:n}} ::= INTEGER (0..n | {n}00)
Pc {{CL}} ::= SEQUENCE {{ from{name} CL.&id }}
top INTEGER ::= {n}
oid OBJECT IDENTIFIER ::= {{ 1 2 {n} }}
En ::= ENUMERATED {{ red({n}), green(1) }}
Nn ::= INTEGER {{ most({n}) }}
CLS ::= CLASS {{ &id INTEGER (0..{n}00) UNIQUE, &other INTEGER, &Type }} WITH SYNTAX {{ ID {fields} TYPE &Type }}
ob CLS ::= {{ ID {n} CODE {m} TYPE BOOLEAN }}
Os CLS ::= {{ ob, ... }}
PSet {{CLS:one}} CLS ::= {{ one, ... }}
"""
_OFFERS = {
    "K": _OFFERED.format(name="K", n=3, m=4, fields="&other CODE &id"),
    "N": _OFFERED.format(name="N", n=7, m=8, fields="&id CODE &other"),
}

#: The names of another module's a body uses, and the body: every kind of name, everywhere one can stand.
IMPORT_BODIES = (
    ("Ty", "T ::= Ty"),
    ("Ty", "T ::= SEQUENCE { a [0] Ty DEFAULT 2 }"),
    ("Ty", "T ::= INTEGER (Ty)"),
    ("Ty", "T ::= INTEGER (INCLUDES Ty | 20)"),
    ("Ty", "T ::= SEQUENCE (SIZE (Ty)) OF NULL"),
    ("Ty", "Q {X} ::= SEQUENCE { q X }\nT ::= Q {Ty}"),
    ("Ty", "Q {INTEGER:Vs} ::= INTEGER (Vs)\nT ::= Q {Ty}"),
    ("Ty", "Q {INTEGER:Vs} ::= INTEGER (Vs)\nT ::= Q {{Ty}}"),
    ("Ch", "T ::= SEQUENCE { a [0] Ch, b Ch OPTIONAL }"),
    ("Ch", "T ::= from# < Ch"),
    ("Se", "T ::= SEQUENCE { COMPONENTS OF Se }"),
    ("Se", "T ::= SEQUENCE { s Se DEFAULT { from# 2 } }"),
    ("P", "T ::= P { NULL }"),
    ("Pv", "T ::= Pv { 5 }"),
    ("Pv, top", "T ::= Pv { top }"),
    ("Pc, CLS", "T ::= Pc { CLS }"),
    ("CLS", "Q {CL} ::= SEQUENCE { q CL.&id }\nT ::= Q { CLS }"),
    ("top", "T ::= INTEGER (0..top)"),
    ("top", "T ::= INTEGER (top | top..12)"),
    ("top", "T INTEGER ::= { top | 1 }"),
    ("top", "T ::= OCTET STRING (SIZE (top))"),
    ("top", "T ::= SEQUENCE { a INTEGER DEFAULT top }"),
    ("top", "T ::= SEQUENCE { c CHOICE { a INTEGER } DEFAULT a : top }"),
    ("top", "T ::= SEQUENCE { c SEQUENCE OF INTEGER DEFAULT { top, 2, top } }"),
    ("top", "T ::= SEQUENCE { c SEQUENCE { a INTEGER } DEFAULT { a top } }"),
    ("oid", "T ::= SEQUENCE { a OBJECT IDENTIFIER DEFAULT oid }"),
    ("oid", "T ::= SEQUENCE { a OBJECT IDENTIFIER DEFAULT { oid 9 } }"),
    ("En", "T ::= SEQUENCE { a En DEFAULT red }"),
    ("Nn", "T ::= SEQUENCE { a Nn DEFAULT most }"),
    ("CLS", "mine CLS ::= { ID 5 CODE 6 TYPE NULL }\nT ::= SEQUENCE { i CLS.&id ({mine}) }"),
    (
        "CLS, ob",
        "Mine CLS ::= { ob | { ID 5 CODE 6 TYPE NULL } }\nT ::= SEQUENCE { i CLS.&id ({Mine}), t CLS.&Type ({Mine}{@i}) }",
    ),
    ("CLS, Os", "T ::= SEQUENCE { i CLS.&id ({Os}), t CLS.&Type ({Os}{@i}) }"),
    (
        "CLS, Os",
        "Mine CLS ::= { Os | { ID 5 CODE 6 TYPE NULL } }\nT ::= SEQUENCE { t CLS.&Type ({Mine}) }",
    ),
    ("CLS, Os", "Q {CLS:Set} ::= SEQUENCE { t CLS.&Type ({Set}) }\nT ::= Q {Os}"),
    ("CLS, ob", "Q {CLS:Set} ::= SEQUENCE { t CLS.&Type ({Set}) }\nT ::= Q {{ob}}"),
    ("CLS, ob", "Q {CLS:one} ::= SEQUENCE { a INTEGER DEFAULT one.&id }\nT ::= Q {ob}"),
    ("CLS, ob, PSet", "Mine CLS ::= { PSet {ob}, ... }\nT ::= SEQUENCE { t CLS.&Type ({Mine}) }"),
    ("ob", "five INTEGER ::= ob.&id\nT ::= INTEGER (0..five)"),
)

#: Modules a name of which means nothing, or more than one thing, and IMPORTS X.680 13 does not allow: what M
#: imports (None where it has no IMPORTS clause, "" for an empty one), M's body, and the refusal's words.
IMPORT_REFUSALS = (
    (
        "Ty FROM K Ty FROM N",
        "T ::= Ty",
        "'Ty' is imported from K and from N; write it with its module, as K.Ty",
    ),
    ("top FROM K top FROM N", "T ::= INTEGER (0..top)", "'top' is imported from K and from N"),
    (
        "CLS FROM K CLS FROM N",
        "T ::= SEQUENCE { i CLS.&id }",
        "'CLS' is imported from K and from N",
    ),
    ("P FROM K P FROM N", "T ::= P { NULL }", "'P' is imported from K and from N"),
    ("TyK FROM K TyN FROM N", "T ::= Ty", "'Ty' is not imported, and K and N each assign one"),
    (
        "TyK FROM K TyN FROM N",
        "T ::= INTEGER (0..top)",
        "'top' is not imported, and K and N each assign one",
    ),
    (
        "TyK FROM K TyN FROM N",
        "T ::= P { NULL }",
        "'P' is not imported, and K and N each assign one",
    ),
    (None, "T ::= TyK", "type 'TyK' is referenced but never assigned"),  # K is in the same file
    ("", "T ::= TyK", "type 'TyK' is referenced but never assigned"),
    (
        "TyN FROM N",
        "T ::= SEQUENCE { a TyK, b TyN }",
        "type 'TyK' is referenced but never assigned",
    ),
    ("TyK FROM N", "T ::= TyK", "module M: 'TyK' is imported from N, which does not offer it"),
    (
        "Ty FROM K TyK FROM N",
        "T ::= TyK",
        "module M: 'TyK' is imported from N, which does not offer it",
    ),
    ("Ty FROM Gone", "T ::= Ty", "module M: 'Ty' is imported from Gone, which is not available"),
    (None, "T ::= Gone.Ty", "T: 'Gone.Ty' is of Gone, which is not available"),
    (None, "T ::= K.Gone", "T: 'K.Gone' is of K, which does not offer it"),
    (
        None,
        "T ::= SEQUENCE { COMPONENTS OF K.Gone }",
        "T: 'K.Gone' is of K, which does not offer it",
    ),
    (
        None,
        "T ::= SEQUENCE { a OBJECT IDENTIFIER DEFAULT { K.gone 9 } }",
        "T.a: 'K.gone' is of K, which does not offer it",
    ),
    (
        None,
        "T ::= SEQUENCE { a INTEGER DEFAULT K.gone }",
        "T.a: 'K.gone' is of K, which does not offer it",
    ),
    (None, "T ::= K.Gone { NULL }", "T: 'K.Gone' is of K, which does not offer it"),
    (
        "CLS, gone FROM K",
        "S CLS ::= { K.gone }\nT ::= SEQUENCE { t CLS.&Type ({S}) }",
        "S: 'K.gone' is of K, which does not offer it",
    ),
    # an external reference names another module (14.6), and what IMPORTS lists from it where M has the clause
    (
        None,
        "T ::= SEQUENCE { a M.T2 }\nT2 ::= NULL",
        "M.T2 names this module, and an external reference",
    ),
    (
        "Ty FROM K",
        "T ::= INTEGER (0..M.most)\nmost INTEGER ::= 5",
        "M.most names this module, and an",
    ),
    (
        "Ty FROM K",
        "T ::= K.TyK",
        "K.TyK refers to what IMPORTS does not list from K (X.680 13.16 c, 14.7)",
    ),
    (
        "Ty FROM K",
        "T ::= N.Ty",
        "N.Ty refers to what IMPORTS does not list from N (X.680 13.16 c, 14.7)",
    ),
    ("Ty FROM K", "T ::= INTEGER (0..K.top)", "K.top refers to what IMPORTS does not list from K"),
    (
        "CLS FROM K",
        "T ::= SEQUENCE { a N.CLS.&id }",
        "N.CLS refers to what IMPORTS does not list from N",
    ),
    (
        "",
        "T ::= K.Ty",
        "K.Ty refers to what IMPORTS does not list from K",
    ),  # `IMPORTS;` (13.16 NOTE 2)
    # the clause itself (13.1, 13.16 e, f)
    ("Ty FROM K TyK FROM K", "T ::= NULL", "IMPORTS lists symbols of K twice (X.680 13.16 e)"),
    ("Ty FROM M", "T ::= NULL", "IMPORTS lists symbols of M itself (X.680 13.16 e)"),
    ("Ty,, TyK FROM K", "T ::= NULL", "expected a symbol, found ','"),
    ("Ty, FROM K", "T ::= NULL", "expected a symbol, found 'FROM'"),
    ("FROM K", "T ::= NULL", "expected a symbol, found 'FROM'"),
    ("Ty TyK FROM K", "T ::= NULL", "expected 'FROM', found 'TyK'"),
    (
        "Ty FROM K WITH SUCCESSORS",
        "T ::= Ty",
        "WITH SUCCESSORS selects by the object identifier of K, and",
    ),
    (
        "Ty FROM K WITH DESCENDANTS",
        "T ::= Ty",
        "WITH DESCENDANTS selects by the object identifier of K, and",
    ),
    # a module that lists what it EXPORTS offers nothing else (13.13 b, 13.16 b)
    (
        "Hid FROM Shut",
        "T ::= Hid",
        "module M: 'Hid' is imported from Shut, which does not offer it",
    ),
    ("Ty FROM Shut", "T ::= Hid", "type 'Hid' is referenced but never assigned"),
    (
        "hid FROM Shut",
        "T ::= INTEGER (0..hid)",
        "T: 'hid' is imported from Shut, which does not offer it",
    ),
    (
        "HID FROM Shut",
        "T ::= SEQUENCE { i HID.&id }",
        "T.i: 'HID' is imported from Shut, which does not offer it",
    ),
    (None, "T ::= Shut.Hid", "T: 'Shut.Hid' is of Shut, which does not offer it"),
    (
        "TyK FROM Shut",
        "T ::= TyK",
        "module M: 'TyK' is imported from Shut, which does not offer it",
    ),
    (
        "top FROM Shut",
        "T ::= INTEGER (0..top)",
        "T: 'top' is imported from Shut, which does not offer it",
    ),
    # an object identifier no module has leaves the name to decide, but not for a selection
    (
        "Ty FROM Gone { 1 3 9 }",
        "T ::= Ty",
        "module M: 'Ty' is imported from Gone, which is not available",
    ),
    (
        "Ty FROM Two { 1 3 3 } WITH SUCCESSORS",
        "T ::= Ty",
        "is imported from Two, which is not available",
    ),
    (
        "Ty FROM Two { 1 3 2 1 } WITH DESCENDANTS",
        "T ::= Ty",
        "is imported from Two, which is not available",
    ),
    ("Ty FROM K", "T ::= NULL\nT ::= BOOLEAN", "T is assigned twice in this module"),
    (
        "Ty FROM K",
        "a INTEGER ::= 1\nT ::= NULL\na INTEGER ::= 2",
        "a is assigned twice in this module",
    ),
    (
        "CLS FROM K",
        "T CLS ::= { { ID 1 CODE 2 TYPE NULL } }\nT ::= NULL",
        "T is assigned twice in this module",
    ),
    ("Ty FROM K", "T {X} ::= SEQUENCE { x X }\nT ::= NULL", "T is assigned twice in this module"),
    (
        "Ty, top FROM Both",
        "T ::= Ty",
        "module M: 'Ty' is imported from Both, which does not offer it",
    ),
    ("Ty, top FROM Both", "T ::= INTEGER (0..top)", "'top'"),
)
#: Beside K, N and M in every refusal: one that imports the same names from two others, and X.680 13 lets it pass
#: on neither of them; one that lists what it exports; and one with an object identifier.
_BESIDE = (
    Module(
        "s",
        "Both",
        "Both DEFINITIONS ::= BEGIN\nIMPORTS Ty, top FROM K Ty, top FROM N;\nB ::= NULL\nEND\n",
    ),
    Module(
        "s",
        "Shut",
        "Shut DEFINITIONS ::= BEGIN\nEXPORTS Ty;\nIMPORTS TyK, top FROM K;\nTy ::= NULL\nHid ::= NULL\nhid INTEGER ::= 3\n"
        "HID ::= CLASS { &id INTEGER }\nEND\n",
    ),
    Module("s", "Two", "Two { 1 3 2 } DEFINITIONS ::= BEGIN\nTy ::= NULL\nEND\n"),
)

#: Modules refused for what they EXPORT (X.680 13.13 a): beside K and N, the text and the refusal's words.
EXPORT_REFUSALS = (
    (
        "EXPORTS Gone;\nT ::= NULL",
        "EXPORTS lists 'Gone', which the module neither assigns nor imports",
    ),
    (
        "EXPORTS T, gone;\nT ::= NULL",
        "EXPORTS lists 'gone', which the module neither assigns nor imports",
    ),
    (
        "EXPORTS Ty;\nIMPORTS Ty FROM K;\nTy ::= NULL",
        "EXPORTS lists 'Ty', which the module assigns or imports more than once",
    ),
    (
        "EXPORTS Ty;\nIMPORTS Ty FROM K Ty FROM N;\nT ::= NULL",
        "EXPORTS lists 'Ty', which the module assigns or imports more than once",
    ),
    ("EXPORTS T T2;\nT ::= NULL\nT2 ::= NULL", "expected ';', found 'T2'"),
    ("EXPORTS T,;\nT ::= NULL", "expected a symbol, found ';'"),
)


class ObjectGen:
    """A module of X.681's object layer: a class with a field of each kind, objects that set some of its fields, sets
    of them by each operation and by reference, and each notation that takes something from them. `lines` holds its
    assignments, which mean the same in any order."""

    _TYPES = (  # a type, a value of it and a value set of it
        ("INTEGER", "5", "{1 | 2}"),
        ("INTEGER (0..9)", "5", "{1 | 2, ...}"),
        ("BOOLEAN", "TRUE", "{TRUE}"),
        ("IA5String", '"ab"', '{"ab" | "c"}'),
        ("SEQUENCE { a INTEGER }", "{ a 4 }", None),
        ("NULL", "NULL", None),
    )
    _FIELDS = (
        "&id INTEGER UNIQUE",
        "&Type OPTIONAL",
        "&val &Type OPTIONAL",
        "&Vals &Type OPTIONAL",
        "&num INTEGER DEFAULT 7",
        "&Nums INTEGER DEFAULT {1..3}",
        "&next KLS OPTIONAL",
        "&Subs KLS OPTIONAL",
    )
    _SYNTAX = "ID &id [TYPE &Type [VALUE &val] [VALUES &Vals]] [NUM &num] [NUMS &Nums] [NEXT &next] [SUBS &Subs]"

    def __init__(self, rng: random.Random):
        self.rng = rng
        self.lines: list[str] = []
        self.objects: dict[str, set[str]] = {}  # each object, with the fields it sets
        self.sets: list[str] = []
        self.users = [f"M{k}" for k in range(rng.randint(2, 4))]
        self.words = rng.random() < 0.5
        syntax = f" WITH SYNTAX {{ {self._SYNTAX} }}" if self.words else ""
        self.lines.append(f"KLS ::= CLASS {{ {', '.join(self._FIELDS)} }}{syntax}")
        if rng.random() < 0.3:
            self.lines.append("ALIAS ::= KLS")
        for _ in range(rng.randint(2, 5)):
            self.object()
        for _ in range(rng.randint(2, 4)):
            self.set()
        for name in self.users:
            self.user(name)
        for k in range(rng.randint(3, 7)):
            self.taken(k)
        if rng.random() < 0.3:
            self.instances()

    def chance(self, p: float) -> bool:
        return self.rng.random() < p

    def cls(self) -> str:
        return "ALIAS" if "ALIAS ::= KLS" in self.lines and self.chance(0.4) else "KLS"

    def written(self, number: int) -> tuple[str, set[str]]:
        """An object in braces whose `&id` is `number`, and the fields it sets."""
        rng = self.rng
        settings = [("ID", "id", str(number))]
        if self.chance(0.8):
            kind, value, values = rng.choice(self._TYPES)
            if self.chance(0.3):  # a type that has the set of its own object in it
                kind, value, values = (
                    rng.choice([*self.users, "SEQUENCE OF M0", "Alias"]),
                    None,
                    None,
                )
            settings.append(("TYPE", "Type", kind))
            if value and self.chance(0.5):
                settings.append(("VALUE", "val", value))
            if values and self.chance(0.5):
                settings.append(("VALUES", "Vals", values))
        if self.chance(0.4):
            settings.append(("NUM", "num", str(rng.randint(-2, 200))))
        if self.chance(0.4):
            settings.append(("NUMS", "Nums", rng.choice(["{4}", "{1..5, ...}", "{2 | 9..12}"])))
        if self.objects and self.chance(0.5):
            settings.append(("NEXT", "next", rng.choice([*self.objects])))
        if self.objects and self.chance(0.5):
            settings.append(("SUBS", "Subs", self.spec(depth=1, sets=[])))
        if self.chance(0.02):  # a value of a type the object does not say
            settings.append(("VALUE", "val", "5"))
        text = (
            " ".join(f"{word} {what}" for word, _, what in settings)
            if self.words
            else ", ".join(f"&{field} {what}" for _, field, what in settings)
        )
        return f"{{ {text} }}", {field for _, field, _ in settings}

    def object(self) -> None:
        name, number = f"o{len(self.objects)}", len(self.objects) + 1
        if self.chance(0.03):
            number = 1  # an identifier two objects have
        text, fields = self.written(number)
        followed = [o for o, held in self.objects.items() if "next" in held]
        if followed and self.chance(0.15):
            text, fields = f"{self.rng.choice(followed)}.&next", {"id"}
        elif self.objects and self.chance(0.1):
            same = self.rng.choice([*self.objects])
            text, fields = same, self.objects[same]
        self.lines.append(f"{name} {self.cls()} ::= {text}")
        self.objects[name] = fields

    def term(self, sets: list[str]) -> str:
        """One element of an object set."""
        rng = self.rng
        among = [*self.objects] * 3 + sets * 2
        among += [
            f"{o}.&next" for o, held in self.objects.items() if "next" in held or self.chance(0.02)
        ]
        among += (
            [f"{o}.&Subs" for o in self.objects]
            + [f"{s}.&next" for s in sets]
            + [f"{s}.&Subs" for s in sets]
        )
        if self.chance(0.1):
            return self.written(rng.randint(50, 90))[0]
        return rng.choice(among)

    def expression(self, depth: int, sets: list[str]) -> str:
        if depth == 0 or self.chance(0.3):
            return self.term(sets)
        one, two = (self.expression(depth - 1, sets) for _ in range(2))
        form = self.rng.choice(
            [
                "{} | {}",
                "{} UNION {}",
                "{} | {}",
                "({}) ^ ({})",
                "({}) INTERSECTION ({})",
                "({}) EXCEPT ({})",
            ]
        )
        return form.format(one, two)

    def spec(self, depth: int, sets: list[str]) -> str:
        root = "..." if self.chance(0.05) else self.expression(depth, sets)
        if root != "..." and self.chance(0.4):
            root += ", ..." + (f", {self.expression(1, sets)}" if self.chance(0.3) else "")
        return f"{{ {root} }}"

    def set(self) -> None:
        name = f"S{len(self.sets)}"
        self.lines.append(f"{name} {self.cls()} ::= {self.spec(2, self.sets)}")
        self.sets.append(name)

    def held(self, name: str) -> tuple[str, str]:
        """An object set where a simple table constraint has one, and where a component relation constraint does, which
        names it (X.682 10.7)."""
        if self.chance(0.15):
            spec = self.spec(1, self.sets)
            self.lines.append(f"Of{name} {self.cls()} ::= {spec}")
            return spec, spec if self.chance(0.03) else f"{{Of{name}}}"
        named = f"{{{self.rng.choice(self.sets)}}}"
        return named, named

    def user(self, name: str) -> None:
        """A type with a component of each column it takes, those of one table by the row their identifier has."""
        rng, cls = self.rng, self.cls()
        held, by = self.held(name)
        parts = [f"id {cls}.&id ({held})"]
        some = [
            f"t {cls}.&Type ({by}{{@id}})",
            f"v {cls}.&val ({by}{{@id}})",
            f"w {cls}.&Vals ({by}{{@id}})",
            f"n {cls}.&num ({by}{{@id}})",
            f"m {cls}.&Nums ({held})",
            f"nt {cls}.&next.&Type ({by}{{@id}})",
            f"ni {cls}.&next.&id ({held})",
            f"si {cls}.&Subs.&id ({held})",
            f"any {cls}.&Type",
            f"num {cls}.&num",
            f"x INTEGER ({rng.choice(self.sets)}.&num | 250)",
            f"y SEQUENCE OF {cls}.&Type ({by}{{@id}})",
            f"z OCTET STRING (CONTAINING {cls}.&Type ({by}{{@id}}))",
            f"q SEQUENCE {{ t {cls}.&Type ({by}{{{rng.choice(['@id', '@..id'])}}}) }}",
        ]
        parts += [f"{part} OPTIONAL" for part in some if self.chance(0.35)]
        rng.shuffle(parts)
        self.lines.append(
            f"{name} ::= {rng.choice(['SEQUENCE', 'SEQUENCE', 'SET'])} {{ {', '.join(parts)} }}"
        )

    def taken(self, k: int) -> None:
        """An assignment of something an object or a set gives."""
        rng, one, some = self.rng, self.rng.choice([*self.objects]), self.rng.choice(self.sets)
        having = lambda field: [o for o, held in self.objects.items() if field in held] or [one]  # noqa: E731
        self.lines.append(
            rng.choice(
                [
                    f"T{k} ::= {rng.choice(having('Type'))}.&Type",
                    f"T{k} INTEGER ::= {{ {some}.&id }}",
                    f"T{k} INTEGER ::= {{ {some}.&num | 300, ... }}",
                    f"T{k} INTEGER ::= {{ {one}.&Nums }}",
                    f"T{k} ::= INTEGER ({some}.&Nums ^ (0..8))",
                    f"T{k} ::= INTEGER (-9..{one}.&num)",
                    f"T{k} ::= SEQUENCE {{ a INTEGER DEFAULT {one}.&num, b {rng.choice(having('Type'))}.&Type OPTIONAL }}",
                    f"v{k} INTEGER ::= {one}.&num",
                    f"v{k} INTEGER ::= {rng.choice(having('next'))}.&next.&id",
                    f"x{k} KLS ::= {rng.choice(having('next'))}.&next",
                    f"X{k} KLS ::= {{ {some}.&next, ... }}",
                    f"X{k} KLS ::= {some}.&Subs"
                    if self.chance(0.05)
                    else f"X{k} KLS ::= {{ {some} }}",
                    f"T{k} ::= SEQUENCE {{ t KLS.&Type DEFAULT INTEGER : {k} }}",
                    f"P{k} {{KLS : Of}} ::= SEQUENCE {{ i KLS.&id ({{Of}}), t KLS.&Type ({{Of}}{{@i}}) }}\n"
                    f"T{k} ::= P{k} {{{{{some}}}}}",
                    f"P{k} {{KLS : of}} ::= SEQUENCE {{ i KLS.&id ({{of}}), t KLS.&Type ({{Q{k} {{of}}}}{{@i}}), n INTEGER (-9..of.&num) }}\n"
                    f"Q{k} {{KLS : of}} KLS ::= {{of}}\nT{k} ::= P{k} {{{one}}}",
                ]
            )
        )

    def instances(self) -> None:
        self.lines += [
            "i1 TYPE-IDENTIFIER ::= { BOOLEAN IDENTIFIED BY {1 2 3} }",
            "i2 TYPE-IDENTIFIER ::= { M0 IDENTIFIED BY {1 2 4} }",
            f"Ids TYPE-IDENTIFIER ::= {{ i1 | i2{self.rng.choice(['', ', ...'])} }}",
            f"Inst ::= INSTANCE OF TYPE-IDENTIFIER{self.rng.choice([' ({Ids})', ''])}",
        ]

    def text(self, name: str, shuffled: random.Random | None = None) -> str:
        lines = ["Alias ::= M0", *self.lines]
        if shuffled:
            shuffled.shuffle(lines)
        body = "\n".join(lines)
        return f"{name} DEFINITIONS AUTOMATIC TAGS ::= BEGIN\n{body}\nEND\n"


class TemplateGen:
    """Parameterized types and references to them, each with the type it denotes written out by hand (X.683 9.7).

    A piece of notation is drawn as a tuple of texts and of the places in them that depend on who reads them: a name of
    the module, which another module may give something else; a dummy, in the form its place takes; a reference to
    another template with its actuals. `said` is the piece as the notation writes it, and `meant` the piece with each
    name spelled for the module that wrote it, each dummy replaced by its actual and each reference by the type it
    denotes. `modules` has the first, in one module or with the templates in another; `plain` the second."""

    #: What a module calls by each name, and what another does by the same one.
    _NAMES = {
        "five": "%s INTEGER ::= 5",
        "word": '%s IA5String ::= "ab"',
        "Few": "%s INTEGER ::= {1 | 3..6}",
        "Words": '%s IA5String ::= {"ab" | "cd"}',
        "Num": "%s ::= INTEGER (0..100)",
        "Flag": "%s ::= [APPLICATION 1] BOOLEAN",
        "ob": "%s KLS ::= {&id 1, &T INTEGER}",
        "Obs": "%s KLS ::= {{&id 1, &T INTEGER} | {&id 2, &T BOOLEAN}}",
    }
    _THERE = {
        "five": "%s INTEGER ::= 6",
        "word": '%s IA5String ::= "cd"',
        "Few": "%s INTEGER ::= {2 | 5..7, ...}",
        "Words": '%s IA5String ::= {"cd" | "e"}',
        "Num": "%s ::= INTEGER (0..200)",
        "Flag": "%s ::= [APPLICATION 2] SEQUENCE { f NULL }",
        "ob": "%s KLS ::= {&id 2, &T NULL}",
        "Obs": "%s KLS ::= {{&id 2, &T IA5String}, ...}",
    }
    _KLS = "KLS ::= CLASS { &id INTEGER UNIQUE, &T }"
    #: The places a dummy of each kind can stand; `@` is the dummy, as `~` the class that governs it.
    _PLACES = {
        "type": (
            "@", "@ OPTIONAL", "SEQUENCE OF @", "SET OF el @", "OCTET STRING (CONTAINING @)", "SEQUENCE { y @ }",
            "CHOICE { y [0] @, z [1] NULL }", "[7] EXPLICIT @",
        ),
        "value": (
            "INTEGER (0..@)", "INTEGER (@)", "INTEGER (@ | 200)", "INTEGER DEFAULT @", "OCTET STRING (SIZE (@))",
            "SEQUENCE (SIZE (0..@)) OF NULL", "INTEGER { it(@) } DEFAULT it", "ENUMERATED { a(@), b(200) }",
            "BIT STRING { b(@) }", "[@] NULL", "REAL DEFAULT {mantissa @, base 2, exponent 0}",
            "OBJECT IDENTIFIER DEFAULT {1 2 @}", "SEQUENCE { a INTEGER } DEFAULT {a @}", "CHOICE { a INTEGER } DEFAULT a : @",
            "SEQUENCE OF INTEGER DEFAULT {@, 1}", "SEQUENCE { a INTEGER } (WITH COMPONENTS { a (0..@) })",
            "REAL (0..{mantissa @, base 10, exponent 0})", "INTEGER (0..7, ..., @)",
        ),
        "string": ("IA5String DEFAULT @", "IA5String (@)", 'IA5String (@ | "zz")', "IA5String (FROM (@))"),
        "set": (
            "@", "@ OPTIONAL", "SEQUENCE OF @", "INTEGER (@)", "INTEGER (@ | 200)", "INTEGER (ALL EXCEPT @)",
            "OCTET STRING (SIZE (@))", "SEQUENCE { a INTEGER } (WITH COMPONENTS { a (@) })",
        ),
        "strings": ("@", "IA5String (@)", 'IA5String (@ | "zz")', "SET OF @"),
        "class": ("@.&id",),
        "object": ("INTEGER (@.&id)", "INTEGER DEFAULT @.&id", "@.&T"),
        "objects": ("~.&id ({@})", "SEQUENCE { i [0] ~.&id ({@}), t [1] ~.&T ({@}{%i}) }", "INTEGER (@.&id)"),
    }  # fmt: skip
    _GOVERNORS = {
        "value": "INTEGER",
        "string": "IA5String",
        "set": "INTEGER",
        "strings": "IA5String",
    }

    def __init__(self, rng: random.Random, apart: bool):
        self.rng, self.apart = rng, apart
        self.templates: list[
            tuple[list, tuple]
        ] = []  # each its dummies, (name, kind, governor), and its body
        self.uses: list[tuple] = []
        self.extra: list[str] = []  # what the plain module names, and the others write in place
        for _ in range(rng.randint(2, 5)):
            self.templates.append(self.template())
        for _ in range(rng.randint(2, 4)):
            self.uses.append(self.call([], "u"))

    def name(self, what: str, who: str) -> tuple:
        return ("name", what, who)

    # --- drawing

    def template(self) -> tuple[list, tuple]:
        rng, dummies = self.rng, []
        for k in range(rng.randint(1, 4)):
            kind = rng.choice(("type", "type", *self._PLACES))
            governor = self._GOVERNORS.get(kind)
            if kind in ("object", "objects"):
                classes = [name for name, held, _ in dummies if held == "class"]
                governor = rng.choice([*classes, "KLS"])
            capital = kind in ("type", "set", "strings", "class", "objects")
            name = f"D{k}" if capital else f"d{k}"
            if kind == "class":
                name = f"CLS{k}"
            dummies.append((name, kind, governor))
        body, tag = ["SEQUENCE { "], 0
        for dummy in dummies * rng.randint(1, 2) if dummies else []:
            body += [f"c{tag} [{tag}] ", *self.place(dummies, dummy), ", "]
            tag += 1
        if self.templates and rng.random() < 0.8:
            body += [f"c{tag} [{tag}] ", self.call(dummies, "t"), " OPTIONAL, "]
            tag += 1
        body.append(f"c{tag} [{tag}] NULL }}")
        return dummies, tuple(body)

    def place(self, dummies: list, dummy: tuple) -> list:
        """A type that has the dummy in it."""
        name, kind, governor = dummy
        text, out = self.rng.choice(self._PLACES[kind]).replace("%", "@@"), []
        for part in re.split("(@@|@|~)", text):
            if part == "@@":
                out.append("@.")
            elif part == "~":
                held = governor != "KLS"
                out.append(("dummy", governor, "class") if held else "KLS")
            elif part == "@":
                inside = "(" in (out[-1] if out and isinstance(out[-1], str) else "")
                form = {"set": "set" if inside else "type", "strings": "set" if inside else "type"}
                out.append(("dummy", name, form.get(kind, kind)))
            else:
                out.append(part)
        return out

    def call(self, dummies: list, who: str) -> tuple:
        """A reference to a template, its actuals from the dummies of the one that writes it and from the module `who`
        is of."""
        at = self.rng.randrange(len(self.templates))
        actuals, classes = [], {}
        for name, kind, governor in self.templates[at][0]:
            chosen = self.actual(kind, classes.get(governor, "KLS"), dummies, who)
            if kind == "class":
                classes[name] = chosen
            actuals.append(chosen)
        return ("call", at, tuple(actuals))

    def actual(self, kind: str, cls, dummies: list, who: str) -> tuple:
        rng, name = self.rng, lambda what: self.name(what, who)
        own = [
            d
            for d in dummies
            if d[1] == kind and (cls == "KLS" or kind not in ("object", "objects"))
        ]
        own = [d for d in own if kind not in ("object", "objects") or d[2] == "KLS"]
        if own and rng.random() < 0.6:
            dummy = rng.choice(own)[0]
            if kind in ("set", "strings", "objects") and rng.random() < 0.5:
                return ("braces", ("dummy", dummy, "set" if kind != "objects" else "objects"))
            return ("dummy", dummy, kind)
        if kind == "type" and self.templates and rng.random() < 0.15:
            return self.call(dummies, who)
        if kind == "type":
            return rng.choice((
                ("INTEGER",), ("INTEGER (0..", name("five"), ")"), (name("Num"),), (name("Flag"),), ("[3] IMPLICIT OCTET STRING",),
                ("SEQUENCE { p ", name("Num"), ", q [9] ", name("Flag"), " }"), ("CHOICE { r [4] NULL, s ", name("Flag"), " }"),
                ("SEQUENCE OF ", name("Num")), ("NULL",),
            ))  # fmt: skip
        if kind == "value":
            return rng.choice((("4",), (name("five"),), ("7",)))
        if kind == "string":
            return rng.choice((('"ab"',), (name("word"),)))
        if kind == "set":
            return rng.choice((
                ("braces", "1 | 4"), ("braces", "0..", name("five")), ("braces", "1..5, ..."), ("braces", name("Few"), " | 9"),
                ("braces", name("Few")), (name("Few"),), ("INTEGER (2..", name("five"), ")"), (name("Num"),),
            ))  # fmt: skip
        if kind == "strings":
            return rng.choice(
                (("braces", '"ab" | "x"'), ("braces", name("Words")), (name("Words"),))
            )
        if kind == "class":
            return ("KLS",)
        if kind == "object":
            return rng.choice(
                ((name("ob"),), ("braces", "&id ", name("five"), ", &T ", name("Num")))
            )
        return rng.choice((
            ("braces", name("Obs")), ("braces", name("ob")), (name("Obs"),), ("braces", name("Obs"), " | {&id 9, &T ", name("Flag"), "}"),
            ("braces", name("ob"), ", ..."),
        ))  # fmt: skip

    # --- as it is written

    def said(self, piece) -> str:
        if isinstance(piece, str):
            return piece
        if piece[0] == "name":
            return piece[1]
        if piece[0] == "dummy":
            return piece[1]
        if piece[0] == "call":
            return f"P{piece[1]} {{{', '.join(map(self.said, piece[2]))}}}"
        if piece[0] == "braces":
            return "{" + "".join(map(self.said, piece[1:])) + "}"
        return "".join(map(self.said, piece))

    # --- as it is meant: a type, a value, an object and a class by its text, a set of any by its elements'

    def spelled(self, what: str, who: str) -> str:
        if not self.apart:
            return what
        return f"{'T' if what[0].isupper() else 't'}{who}{what}"

    def meant(self, piece, bound: dict) -> str:
        if isinstance(piece, str):
            return piece
        if piece[0] == "name":
            return self.spelled(piece[1], piece[2])
        if piece[0] == "dummy":
            kind, text = bound[piece[1]]
            if kind in self._GOVERNORS and kind in ("set", "strings"):
                return f"{self._GOVERNORS[kind]} ({text})"  # a contained subtype where it is in a constraint
            if kind == "objects":
                return self.called("X", text, "{%s}")
            return text
        if piece[0] == "call":
            dummies, body = self.templates[piece[1]]
            given = {
                name: (kind, self.given(kind, actual, bound))
                for (name, kind, _), actual in zip(dummies, piece[2])
            }
            return "".join(self.meant(part, given) for part in body)
        return "".join(self.meant(part, bound) for part in piece)

    def given(self, kind: str, actual, bound: dict) -> str:
        """What an actual gives a dummy of `kind`."""
        if kind in ("set", "strings", "objects"):
            if actual[0] == "braces":
                return "".join(self.meant(part, bound) for part in actual[1:])
            if actual[0] == "dummy":
                return bound[actual[1]][1]  # the set it is, with its marker
        if kind == "object" and actual[0] == "braces":
            return self.called("x", "".join(self.meant(part, bound) for part in actual[1:]), "{%s}")
        return self.meant(actual, bound)

    def called(self, stem: str, text: str, form: str) -> str:
        """The plain module's name for an object, or a set of them, that is written where it is used."""
        line = f"KLS ::= {form % text}"
        if line not in self.extra:
            self.extra.append(line)
        return f"{stem}{self.extra.index(line)}"

    # --- the modules

    def _definitions(self, names: dict, who: str | None) -> list[str]:
        return [
            text % (what if who is None else self.spelled(what, who))
            for what, text in names.items()
        ]

    def modules(self) -> list[Module]:
        templates = []
        for k, (dummies, body) in enumerate(self.templates):
            params = (f"{governor} : {name}" if governor else name for name, _, governor in dummies)
            templates.append(f"P{k} {{{', '.join(params)}}} ::= {self.said(body)}")
        uses = [f"T{k} ::= {self.said(use)}" for k, use in enumerate(self.uses)]
        here = self._definitions(self._NAMES, None)
        head = "%s DEFINITIONS EXPLICIT TAGS ::= BEGIN\n%s"
        if not self.apart:
            lines = [self._KLS, *here, *templates, *uses]
            self.rng.shuffle(lines)
            return [Module("gen", "Mine", (head % ("Mine", "")) + "\n".join(lines) + "\nEND\n")]
        there = [self._KLS, *self._definitions(self._THERE, None), *templates]
        taken = ", ".join(["KLS", *(f"P{k} {{}}" for k in range(len(templates)))])
        return [
            Module("gen", "Lib", (head % ("Lib", "")) + "\n".join(there) + "\nEND\n"),
            Module(
                "gen",
                "Mine",
                (head % ("Mine", f"IMPORTS {taken} FROM Lib;\n"))
                + "\n".join([*here, *uses])
                + "\nEND\n",
            ),
        ]

    def plain(self) -> str:
        """One module with each use's type written out."""
        uses = [f"T{k} ::= {self.meant(use, {})}" for k, use in enumerate(self.uses)]
        names = self._definitions(self._NAMES, "u" if self.apart else None)
        if self.apart:
            names += self._definitions(self._THERE, "t")
        extra = [
            f"{'X' if '&id' not in line[:12] else 'x'}{k} {line}"
            for k, line in enumerate(self.extra)
        ]
        lines = [self._KLS, *names, *extra, *uses]
        return "Plain DEFINITIONS EXPLICIT TAGS ::= BEGIN\n" + "\n".join(lines) + "\nEND\n"


def offering(name: str, offers: str | None = None, oid: str = "", imports: str = "") -> Module:
    """The module `name` with what `offers`, K or N (by default `name`), assigns, and `imports` in its IMPORTS."""
    head = f"{name} {{ {oid} }}" if oid else name
    taken = f"IMPORTS {imports};\n" if imports else ""
    return Module(
        "s",
        name,
        f"{head} DEFINITIONS AUTOMATIC TAGS ::= BEGIN\n{taken}{_OFFERS[offers or name]}END\n",
    )


def importing(imports: str | None, body: str, offers: str = "") -> Module:
    """M, with `imports` in its IMPORTS, a clause it has not where that is None, and what `offers`, K or N, assigns
    before its `body`."""
    head = "" if imports is None else f"IMPORTS {imports};\n"
    own = _OFFERS[offers] if offers else ""
    return Module("s", "M", f"M DEFINITIONS AUTOMATIC TAGS ::= BEGIN\n{head}{own}{body}\nEND\n")


def qualified(names: str, body: str, module: str) -> str:
    """`body` with each of `names`, comma-separated, written `module.name`."""
    any_of = "|".join(names.split(", "))
    return re.sub(rf"(?<![\w&])(?<!\w\.)({any_of})(?!\w)", rf"{module}.\1", body)


def import_forms(names: str, body: str, module: str) -> list[tuple[str, list[Module]]]:
    """The ways M can mean `module`'s `names` in `body`, where the other of K and N assigns them too. The first has
    `module` alone in its reach, so nothing else can be meant: every later one is the same module M."""
    body, other = body.replace("#", module), "N" if module == "K" else "K"
    both = [offering("K"), offering("N")]
    listed = importing(f"Ty{other} FROM {other} {names} FROM {module}", body)
    passed = Module(
        "s", "Via", f"Via DEFINITIONS ::= BEGIN\nIMPORTS {names} FROM {module};\nV ::= NULL\nEND\n"
    )
    # `module` where it imports from Via as Via does from it: the two are lowered together, and M after them.
    around = [offering(other), offering(module, imports="V FROM Via"), passed]
    # Each of K and N under an object identifier, and an older and a newer edition of `module` that offers the
    # other's names: the identifier says which is meant, whatever the module is called (X.680 13.11, 13.16 f).
    known = [offering("K", oid="1 3 75"), offering("N", oid="1 3 78")]
    arcs = "1 3 75" if module == "K" else "1 3 78"
    editions = [
        offering("E3", other, f"{arcs} 3"),
        offering("E5", module, f"{arcs} 5"),
        offering("E4", other, f"{arcs} 4"),
    ]
    return [
        ("alone", [offering(module), importing(f"{names} FROM {module}", body)]),
        ("listed", [*both, listed]),
        ("listed, the other order", [*both[::-1], listed]),
        ("listed twice", [*both, importing(f"{names}, {names} FROM {module}", body)]),
        ("external", [*both, importing(None, qualified(names, body, module))]),
        ("unlisted, in one imported module", [*both, importing(f"Ty{module} FROM {module}", body)]),
        (
            "listed and external",
            [*both, importing(f"{names} FROM K {names} FROM N", qualified(names, body, module))],
        ),
        ("passed on", [*both, passed, importing(f"Ty{other} FROM {other} {names} FROM Via", body)]),
        (
            "passed on, external",
            [
                *both,
                passed,
                importing(
                    f"{names} FROM Via",
                    qualified(names, body, module).replace(f"{module}.", "Via."),
                ),
            ],
        ),
        ("out of a cycle", [*around, listed]),
        (
            "passed on out of a cycle",
            [*around, importing(f"Ty{other} FROM {other} {names} FROM Via", body)],
        ),
        (
            "by identifier, as the other's name",
            [*known, importing(f"{names} FROM {other} {{ {arcs} }}", body)],
        ),
        (
            "by identifier, external",
            [*known, importing(f"{names} FROM Ka {{ {arcs} }}", qualified(names, body, "Ka"))],
        ),
        (
            "the latest successor",
            [*editions, importing(f"{names} FROM E3 {{ {arcs} 3 }} WITH SUCCESSORS", body)],
        ),
        (
            "the last descendant",
            [*editions, importing(f"{names} FROM E {{ {arcs} }} WITH DESCENDANTS", body)],
        ),
        ("its own", [offering(other), importing(f"Ty{other} FROM {other}", body, module)]),
        (
            "its own and imported",
            [offering(other), importing(f"{names} FROM {other}", body, module)],
        ),
    ]


def import_sets() -> list[list[Module]]:
    """Every form of every body, meaning K's names and N's by turns, and every refusal, as sets of modules."""
    out = [
        mods
        for k, (names, body) in enumerate(IMPORT_BODIES)
        for _, mods in import_forms(names, body, "KN"[k % 2])
    ]
    out += [refused_import(imports, body) for imports, body, _ in IMPORT_REFUSALS]
    return out + [refused_export(body) for body, _ in EXPORT_REFUSALS]


#: Beside M in every set of `IDENTIFIED`: modules under object identifiers next to each other, of which each has another
#: `Ty`, one that assigns values which are such identifiers or their start, and one that passes those on.
_NUMBERED = tuple(
    Module("s", name, f"{name}{oid} DEFINITIONS ::= BEGIN\n{body}\nEND\n")
    for name, oid, body in (
        ("Old", " { 1 3 4 4 }", "Ty ::= NULL"),
        ("New", " { 1 3 4 5 }", "Ty ::= BOOLEAN"),
        ("Newer", " { 1 3 4 6 }", "Ty ::= INTEGER"),
        (
            "Base",
            " { 1 3 1 }",
            "ID ::= OBJECT IDENTIFIER\nbase ID ::= { 1 3 4 }\nat5 ID ::= { base 5 }\nn INTEGER ::= 5",
        ),
        ("Via", "", "IMPORTS base, at5 FROM Base { 1 3 1 };\nV ::= NULL"),
        ("Short", " { 2 0 0 }", "Ty ::= OCTET STRING"),
        ("Other", " { 0 0 1 }", "Ty ::= REAL"),
        ("Long", f" {{ 1 3 {'7 ' * 127}}}", "Ty ::= OCTET STRING"),
    )
)
_LATE = "its object identifier is that of {}, and has to be written as arcs to be found by"


def _defined(*values: str) -> str:
    """The assignments of `values`, each `name { arcs }` or `name name2`, of type OBJECT IDENTIFIER."""
    return "\n".join("{} OBJECT IDENTIFIER ::= {}".format(*v.split(" ", 1)) for v in values)


_P = " p{INTEGER: n} OBJECT IDENTIFIER ::= { 1 3 4 n }"  # a template of them, with a dummy `n`


def _chain(length: int) -> str:
    """`length` values, each of them the next, and the last of them New's object identifier."""
    ends = [f"v{k} v{k + 1}" for k in range(length - 1)]
    return _defined(*ends, f"v{length - 1} {{ 1 3 4 5 }}")


#: What IMPORTS identifies a module by (X.680 13.9, 13.11, 13.16 e): M's IMPORTS, what it assigns, and what the `Ty` that it
#: takes is then, or the refusal's words. M is `{ 1 3 9 }`.
IDENTIFIED = (
    ("Ty FROM Old", "", "NULL"),
    ("Ty FROM Old { 1 3 4 5 }", "", "BOOLEAN"),
    # a value reference: one that the module assigns, however far that leads
    ("Ty FROM Old n5", _defined("n5 { 1 3 4 5 }"), "BOOLEAN"),
    ("Ty FROM Old { n5 }", _defined("n5 { 1 3 4 5 }"), "BOOLEAN"),
    ("Ty FROM Old { start 5 }", _defined("start { iso identified-organization 4 }"), "BOOLEAN"),
    (
        "Ty FROM Old one",
        _defined("one two", "two { three 5 }", "three { four 4 }", "four { iso(1) 3 }"),
        "BOOLEAN",
    ),
    ("Ty FROM Old v0", _chain(63), "BOOLEAN"),
    # or takes from another module, listed or by an external reference, and from one that passes it on
    ("at5 FROM Base { 1 3 1 } Ty FROM Old at5", "", "BOOLEAN"),
    ("at5 FROM Base Ty FROM Old at5", "", "BOOLEAN"),
    ("Ty FROM Old at5 at5 FROM Base", "", "BOOLEAN"),
    ("base FROM Base Ty FROM Old { base 5 }", "", "BOOLEAN"),
    ("at5 FROM Base Ty FROM Old Base.at5", "", "BOOLEAN"),
    ("base FROM Base Ty FROM Old { Base.base 5 }", "", "BOOLEAN"),
    ("at5 FROM Via Ty FROM Old at5", "", "BOOLEAN"),
    ("base FROM Via Ty FROM Old mine", _defined("mine { base 5 }"), "BOOLEAN"),
    ("at5 FROM Ghost { 1 3 1 } Ty FROM Old at5", "", "BOOLEAN"),
    # its own assignment and not the one that it takes
    ("at5 FROM Base Ty FROM New at5", _defined("at5 { 1 3 4 4 }"), "NULL"),
    # with a selection, and one that no module has
    ("Ty FROM Old n5 WITH SUCCESSORS", _defined("n5 { 1 3 4 5 }"), "INTEGER"),
    ("Ty FROM Old start WITH DESCENDANTS", _defined("start { 1 3 4 }"), "INTEGER"),
    ("Ty FROM Old n8", _defined("n8 { 1 3 4 8 }"), "NULL"),
    # what is not written as arcs is read later: the name has led to the module by then, or to another
    ("Ty FROM New { 1 3 4 five }", "five INTEGER ::= 5", "BOOLEAN"),
    ("Ty FROM New { 1 3 4 x(five) }", "five INTEGER ::= 5", "BOOLEAN"),
    ("Ty FROM New p{5}", _P, "BOOLEAN"),
    ("Ty FROM New { start five }", _defined("start { 1 3 4 }") + " five INTEGER ::= 5", "BOOLEAN"),
    ("Ty FROM Old { 1 3 4 five }", "five INTEGER ::= 5", _LATE.format("New")),
    ("Ty FROM Old { 1 3 4 x(five) }", "five INTEGER ::= 5", _LATE.format("New")),
    ("Ty FROM Old { five(five) 3 4 }", "five INTEGER ::= 1", "NULL"),
    ("Ty FROM Old { one 3 4 5 }", "one INTEGER ::= 1", _LATE.format("New")),
    (
        "Ty FROM Old p{5}",
        _P,
        "IMPORTS from Old: " + _LATE.format("New"),
    ),
    ("Ty FROM Old v0", _chain(64), _LATE.format("New")),
    (
        "Ty FROM Old { 1 3 4 nine } WITH SUCCESSORS",
        "nine INTEGER ::= 9",
        _LATE.format("no module at hand"),
    ),
    # as a letter that X.660 has beneath { 0 0 }, and is a RELATIVE-OID beneath these arcs
    ("Ty FROM Short { 2 0 a }", "a RELATIVE-OID ::= { 0 }", "OCTET STRING"),
    ("Ty FROM Short { joint-iso-itu-t 0 a }", "a RELATIVE-OID ::= { 0 }", "OCTET STRING"),
    ("Ty FROM Old { 2 0 a }", "a RELATIVE-OID ::= { 0 }", _LATE.format("Short")),
    # what a reference stands for is followed over 128 arcs
    ("Ty FROM Old { long 7 }", _defined(f"long {{ 1 3 {'7 ' * 126}}}"), "OCTET STRING"),
    (
        "Ty FROM Old { long 7 7 }",
        _defined("long { part 7 }", f"part {{ 1 3 {'7 ' * 124}}}"),
        "OCTET STRING",
    ),
    ("Ty FROM Old long", _defined(f"long {{ 1 3 {'7 ' * 127}}}"), _LATE.format("Long")),
    (
        "Ty FROM Old { long 7 }",
        _defined("long { part 7 7 }", f"part {{ 1 3 {'7 ' * 124}}}"),
        _LATE.format("Long"),
    ),
    # 13.16 e: none is another's, nor the module's own
    (
        "Ty FROM Old { 1 3 4 4 } base FROM Base { 1 3 4 4 }",
        "",
        "module M: IMPORTS from Base: its object identifier is that of Old (X.680 13.16 e)",
    ),
    (
        "base FROM Base n4 Ty FROM Old { iso identified-organization(3) 4 4 }",
        _defined("n4 { 1 3 4 4 }"),
        "IMPORTS from Old: its object identifier is that of Base (X.680 13.16 e)",
    ),
    ("Ty FROM Old { 1 3 4 7 } base FROM Base { 1 3 4 7 }", "", "is that of Old (X.680 13.16 e)"),
    ("Ty FROM Old { 1 3 9 }", "", "from Old: its object identifier is that of M itself (X.680"),
    ("Ty FROM Old me", _defined("me { 1 3 9 }"), "is that of M itself (X.680 13.16 e)"),
    # 13.9 b: a value reference comes from no module that one identifies
    (
        "at5 FROM Base n1 Ty FROM Old at5",
        _defined("n1 { 1 3 1 }"),
        "IMPORTS from Old: 'at5' is from Base, which a value reference identifies itself (X.680 13.9 b)",
    ),
    ("at5 FROM Base { n 1 } Ty FROM Old at5", _defined("n { 1 3 }"), "'at5' is from Base, which a"),
    ("at5 FROM Base n1 Ty FROM Old Base.at5", _defined("n1 { 1 3 1 }"), "'Base.at5' is from Base"),
    ("base FROM Base n1 Ty FROM Old { base 4 }", _defined("n1 { 1 3 1 }"), "'base' is from Base"),
    (
        "base FROM Base n1 Ty FROM Old mine",
        _defined("n1 { 1 3 1 }", "mine more", "more { base 4 }"),
        "'base' is from Base",
    ),
    (
        "base FROM Base n1 Ty FROM New p{5}",
        _defined("n1 { 1 3 1 }") + " p{INTEGER: n} OBJECT IDENTIFIER ::= { base n }",
        "'base' is from Base",
    ),
    ("Ty, o FROM Old o", "", "IMPORTS from Old: 'o' is from Old, which a value reference"),
    ("n FROM Base n1 Ty FROM New p{n}", _defined("n1 { 1 3 1 }") + _P, "'n' is from Base, which a"),
    ("n FROM Base n1 Ty FROM New p{INTEGER: n}", _defined("n1 { 1 3 1 }") + _P, "'n' is from Base"),
    ("n FROM Base n1 Ty FROM New q", _defined("n1 { 1 3 1 }", "q p{n}") + _P, "'n' is from Base"),
    # but a dummy is none of those, whatever the module takes from others, nor is a type
    ("n FROM Base n1 Ty FROM New p{5}", _defined("n1 { 1 3 1 }") + _P, "BOOLEAN"),
    (
        "ID FROM Base n1 Ty FROM New p{ID, { 1 3 4 }}",
        _defined("n1 { 1 3 1 }") + " p{X, X: o} OBJECT IDENTIFIER ::= { o 5 }",
        "BOOLEAN",
    ),
    # 13.9: it is of type OBJECT IDENTIFIER, and there
    ("Ty FROM Old five", "five INTEGER ::= 5", "'five' is a value of INTEGER, which is none of"),
    ("Ty FROM Old gone", "", "module M: IMPORTS from Old: 'gone' is neither"),
    ("Ty FROM Old { iso gone 5 }", "", "from Old: object identifier arc 'gone' has no number"),
    ("Ty FROM Old { 1 50 }", "", "IMPORTS from Old: "),
    ("Ty FROM Old o", _defined("o { o 1 }"), "value 'o' is defined in terms of itself"),
    ("Ty FROM Old o", _defined("o u", "u o"), "is defined in terms of itself"),
)


#: The same with a module that is not at hand: the census refuses each for that, and where that one is passed over
#: (`census(..., absent=True)`, `lower_modules`) the name says which module is meant by a value of it.
IDENTIFIED_BY_ABSENT = (
    ("at5 FROM Gone Ty FROM Old at5", "", "NULL"),
    ("base FROM Gone Ty FROM Old { base 5 }", "", "NULL"),
    ("base FROM Gone Ty FROM Old mine", _defined("mine { base 5 }"), "NULL"),
    ("Ty FROM Old at5 at5 FROM Gone x FROM Base { 1 3 4 4 }", "", "NULL"),
    ("base FROM Gone n1 Ty FROM Old { base 5 }", _defined("n1 { 1 3 8 }"), "'base' is from Gone"),
    ("at5 FROM Gone Ty FROM Old at5 base FROM Base { 1 3 9 }", "", "is that of M itself"),
)


def identified(imports: str, body: str) -> list[Module]:
    """Those modules and M, which has `imports` in its IMPORTS and `body`, and of which T is the `Ty` that it takes."""
    text = f"M {{ 1 3 9 }} DEFINITIONS ::= BEGIN\nIMPORTS {imports};\nT ::= Ty\n{body}\nEND\n"
    return [*_NUMBERED, Module("s", "M", text)]


def _reference(rng: random.Random, made: list[str], found: re.Match) -> str:
    """`FROM Mod { arcs }` with a value reference for all of the arcs or for the first of them, which `made` assigns."""
    arcs, name = found[2].split(), f"ident{len(made)}"
    kept = rng.choice((0, 0, 1, 2))  # how many arcs stay after the reference
    made.append(f"{name} OBJECT IDENTIFIER ::= {{ {' '.join(arcs[: len(arcs) - kept])} }}")
    if rng.random() < 0.3:
        made.append(f"{name}by OBJECT IDENTIFIER ::= {name}")
        name += "by"
    return (
        f"{found[1]}{{ {' '.join([name, *arcs[len(arcs) - kept :]])} }}"
        if kept
        else found[1] + name
    )


def referred(mods: list[Module], seed: int) -> list[Module]:
    """`mods` with each object identifier in an IMPORTS a value reference, or with one at its start, to what the module then
    assigns: the module it is of is the same."""
    rng, out = random.Random(seed), []
    for mod in mods:
        head, semicolon, rest = mod.text.partition(";")
        if "IMPORTS" not in head:
            out.append(mod)
            continue
        made: list[str] = []
        change = functools.partial(_reference, rng, made)
        head = re.sub(r"( FROM [\w-]+ )\{ ([\d ]+) \}", change, head)
        end = rest.rindex("END")
        text = head + semicolon + rest[:end] + "".join(line + "\n" for line in made) + rest[end:]
        out.append(Module(mod.source, mod.name, text))
    return out


#: The order of the sources in the census of `twins`: the latest is no other than the last of these.
TWINS_ORDER = ["b", "a", "c"]


def twins() -> list[tuple[Module, str]]:
    """A census in which two sources print a module under one identifier: each module with a `Ty`, and what that is in it."""
    twin = "{} {{ 1 3 7 }} DEFINITIONS ::= BEGIN\nTy ::= {}\nEND\n"
    taker = "{} DEFINITIONS ::= BEGIN\nIMPORTS Ty FROM {} {{ 1 3 7 }};\nT ::= Ty\nEND\n"
    return [
        (Module("a", "Twin", twin.format("Twin", "NULL")), "NULL"),
        (Module("b", "Twin", twin.format("Twin", "BOOLEAN")), "BOOLEAN"),
        (Module("b", "Cousin", twin.format("Cousin", "INTEGER")), "INTEGER"),
        # by the name: its own source's, then the latest that has one
        (Module("a", "ByName", taker.format("ByName", "Twin")), "NULL"),
        (Module("b", "ByName", taker.format("ByName", "Twin")), "BOOLEAN"),
        (Module("c", "ByName", taker.format("ByName", "Twin")), "NULL"),
        (Module("a", "OtherName", taker.format("OtherName", "Cousin")), "INTEGER"),
        # by no name of theirs: its own source's, then the latest's, and of one source the last by its name
        (Module("a", "NoName", taker.format("NoName", "Gone")), "NULL"),
        (Module("b", "NoName", taker.format("NoName", "Gone")), "BOOLEAN"),
        (Module("c", "NoName", taker.format("NoName", "Gone")), "NULL"),
    ]


def identified_sets() -> list[tuple[list[Module], list[str] | None]]:
    """The censuses in which a module is found by what IMPORTS identifies it by, each with its order of the sources."""
    out = [(identified(*case[:2]), None) for case in IDENTIFIED + IDENTIFIED_BY_ABSENT]
    said = [mod for mod, _ in twins()]
    out += [(said, TWINS_ORDER), (said[::-1], TWINS_ORDER), (said, None)]
    given = [*((mods, None) for mods in module_sets(60, seed=21)), *source_sets(120, seed=22)]
    return out + [(referred(mods, seed), order) for seed, (mods, order) in enumerate(given)]


def refused_import(imports: str | None, body: str) -> list[Module]:
    return [offering("K"), offering("N"), *_BESIDE, importing(imports, body)]


def refused_export(body: str) -> list[Module]:
    return [offering("K"), offering("N"), importing(None, body)]


class RelationGen:
    """A module of one structure with a related type in it (X.682 10.7), and what 10.8 to 10.15 make of its
    at-notations. That is found here from where both components are in the whole, as the steps that lead to each: a name,
    or `of` into a list or into what a string contains. No front end has the whole when it reads an at-notation."""

    HEAD = (
        "KLT ::= CLASS { &id INTEGER UNIQUE, &n INTEGER, &Type }\n"
        "S KLT ::= {{&id 1, &n 10, &Type INTEGER} | {&id 2, &n 20, &Type BOOLEAN}}\n"
        "S2 KLT ::= {{&id 1, &n 10, &Type NULL}}\n"
    )
    #: What a component can be related to, by the field it is of.
    KEYS = {"KLT.&id ({S})": "&id", "KLT.&n ({S})": "&n"}
    OTHERS = ("NULL", "INTEGER", "KLT.&id ({S2})", "KLT.&Type ({S})", "KLT.&id")
    RECORDS, STRUCTURES = ("SEQUENCE", "SET"), ("SEQUENCE", "SET", "CHOICE")

    def __init__(self, rng: random.Random):
        self.rng = rng
        #: What is at each place: a structure, `SEQUENCE OF`, `SET OF`, `CONTAINING`, or the type itself.
        self.kinds: dict[tuple[str, ...], str] = {}
        self.parts: dict[tuple[str, ...], list[str]] = {}
        self._draw(())
        leaves = [place for place in self.kinds if place not in self.parts]
        self.place = rng.choice(leaves)
        self.field = rng.choice(("&Type", "&Type", "&n"))
        self.ats = [self._at() for _ in range(rng.choice((1, 1, 1, 2)))]
        #: The names down and the levels up of each component it is related to, or None where one names none it can be.
        found = [self.related(*at) for at in self.ats]
        self.relation = None if None in found else found
        ats = ", ".join(f"@{'.' * dots}{'.'.join(names)}" for dots, names in self.ats)
        self.kinds[self.place] = f"KLT.{self.field} ({{S}}{{{ats}}})"
        apart: list[str] = []
        body = self._written((), apart)
        rng.shuffle(apart)
        at = rng.randint(0, len(apart))
        lines = [*apart[:at], f"A ::= {body}", *apart[at:]]
        self.text = (
            "M DEFINITIONS AUTOMATIC TAGS ::= BEGIN\n" + self.HEAD + "\n".join(lines) + "\nEND\n"
        )

    def _draw(self, place: tuple[str, ...]) -> None:
        rng, draw = self.rng, self.rng.random()
        if len(place) == 4 or (place and draw < 0.35):
            self.kinds[place] = rng.choice((*self.KEYS, *self.KEYS, *self.OTHERS))
            return
        if draw < 0.55 if place else draw < 0.1:
            self.kinds[place] = rng.choice(("SEQUENCE OF", "SET OF", "CONTAINING"))
            self.parts[place] = ["of"]
        else:
            self.kinds[place] = rng.choice(("SEQUENCE", *self.STRUCTURES))
            self.parts[place] = rng.sample("abcd", rng.randint(1, 4))
        for name in self.parts[place]:
            self._draw((*place, name))

    def _at(self) -> tuple[int, tuple[str, ...]]:
        """The dots and the names of an at-notation: of a component that can be named, more often than not."""
        rng, drawn = self.rng, []
        keys = [place for place, kind in self.kinds.items() if kind in self.KEYS]
        for _ in range(12):
            names = tuple(rng.choices("abcd", k=rng.randint(1, 3)))
            if keys and rng.random() < 0.9:
                to = rng.choice(keys)
                names = tuple(name for name in to[rng.randrange(len(to) or 1) :] if name != "of")
            drawn.append((rng.choice((0, 1, 1, 2, 3, 4)), names or ("a",)))
        legal = [at for at in drawn if self.related(*at)]
        return rng.choice(legal if legal and rng.random() < 0.8 else drawn)

    def related(self, dots: int, names: tuple[str, ...]) -> tuple[tuple[str, ...], int, str] | None:
        """The names that lead down to the component from the innermost structure both are in, how many SEQUENCEs and
        SETs up from the related type's own that one is, and the field the component is of; None where 10.8 to 10.15
        have the at-notation name none."""
        around = [self.place[:k] for k in range(len(self.place))]
        records = [place for place in around if self.kinds[place] in self.RECORDS]
        if not records:
            return None
        start = next(place for place in around if self.kinds[place] in self.STRUCTURES)
        if dots:
            levels = [place for place in around if self.kinds[place] != "CONTAINING"]
            up = levels.index(records[-1]) - (dots - 1)
            if up < 0:
                return None
            start = levels[up]
        to = start
        for name in names:
            if self.kinds[to] not in self.STRUCTURES or name not in self.parts[to]:
                return None
            to = (*to, name)
        if to == self.place or self.kinds[to] not in self.KEYS:
            return None
        both = next(k for k, (a, b) in enumerate(zip(to, self.place)) if a != b)
        if self.kinds[to[:both]] == "CHOICE":
            return None
        return to[both:], sum(len(place) > both for place in records), self.KEYS[self.kinds[to]]

    def _written(self, place: tuple[str, ...], apart: list[str]) -> str:
        """The type at `place`; a structure the related type is not in may be one of `apart`, by its name."""
        rng, kind = self.rng, self.kinds[place]
        if place not in self.parts:
            return kind
        inside = [self._written((*place, name), apart) for name in self.parts[place]]
        if kind == "CONTAINING":
            return f"OCTET STRING (CONTAINING {inside[0]})"
        if kind not in self.STRUCTURES:
            return f"{kind} {inside[0]}"
        shown = [f"{name} {text}" for name, text in zip(self.parts[place], inside)]
        if kind != "CHOICE":
            shown = [f"{text} OPTIONAL" if rng.random() < 0.25 else text for text in shown]
        if rng.random() < 0.15:
            shown.insert(rng.randint(1, len(shown)), "...")
        text = f"{kind} {{ {', '.join(shown)} }}"
        if place == self.place[: len(place)] or rng.random() < 0.7:
            return text
        apart.append(f"Part{len(apart)} ::= {text}")
        return f"Part{len(apart) - 1}"

    def within(self, value) -> list[tuple[object, list]]:
        """Each value of the related type in `value`, a value of the structure with no octets in it (`Contained`), with
        those of the components it is related to: None for one that is absent."""
        found = []

        def part(place, there, name):
            if self.kinds[place] == "CHOICE":
                return there[1] if there[0] == name else None
            return there.get(name)

        def down(place, there, around):
            if there is None:
                return
            around = {**around, place: there}
            if place == self.place:
                beside = []
                for names, up, _field in self.relation:
                    records = [p for p in around if p != place and self.kinds[p] in self.RECORDS]
                    at = records[-1 - up]
                    to = around[at]
                    for name in names:
                        to = None if to is None else part(at, to, name)
                        at = (*at, name)
                    beside.append(to)
                found.append((there, beside))
                return
            step = self.place[len(place)]
            if self.kinds[place] == "CONTAINING":
                down((*place, step), there.value, around)
            elif step == "of":
                for each in there:
                    down((*place, step), each, around)
            else:
                down((*place, step), part(place, there, step), around)

        down((), value, {})
        return found


def relation_modules(count: int, seed: int) -> list[RelationGen]:
    """`count` modules of a structure with a relation in it, each with what the relation is (`RelationGen`)."""
    return [RelationGen(random.Random(f"{seed}.{k}")) for k in range(count)]


def modules(count: int, seed: int) -> list[tuple[str, str]]:
    """`count` single modules, each about a dozen assignments."""
    rng = random.Random(seed)
    return [(f"gen{k}", LowerGen(rng).text(rng.randint(4, 16))) for k in range(count)]


def object_modules(count: int, seed: int, order: int = 0) -> list[tuple[str, str]]:
    """`count` modules of the object layer (`ObjectGen`), their assignments as they were made, or shuffled another way
    for each `order` above 0."""
    out = []
    for k in range(count):
        gen = ObjectGen(random.Random(f"{seed}.{k}"))
        shuffled = random.Random(f"{seed}.{k}.{order}") if order else None
        out.append((f"obj{k}", gen.text(f"Obj{k}", shuffled)))
    return out


def _said(constraint) -> str:
    """A constraint by what it says: one taken from objects, in a component list too, by its values and not by its
    text."""
    if constraint is None:
        return "None"
    said = str(constraint)
    taken = [each for each in c.elements(constraint) if isinstance(each, c.FromObjects)]
    for each in sorted(taken, key=lambda each: -len(each.text)):  # `M.S.&n` before the `S.&n` in it
        said = said.replace(each.text, f"{each.column!r}{'...' if each.extensible else ''}")
    return said


def _cell(value) -> str:
    """A cell of a table that is no type."""
    return _said(value) if isinstance(value, c.Constraint) else repr(value)


def meaning(kind, depth: int = 8, over: tuple = (), instructed: bool = True):
    """What a lowered type is, `depth` types deep, but for the names its parts were built under, for which of two types a
    tag was written with, and for a tag that an IMPLICIT one stands in place of (X.680 31.2.7): `over` holds those of the
    component it is. Where it is not to be `instructed`, its encoding instructions are left out: what it is to every
    rule but JER."""
    if depth == 0:
        return "..."
    held = [*over]
    while isinstance(kind, Reference):  # each with the tags that are written over what it names
        held += kind.tags
        kind = kind.resolved()
    held += getattr(kind, "tags", None) or ()
    tags = []
    for cls, number, explicit in reversed(held):
        layer = explicit or bool(tags and tags.pop(0)[2])
        tags.insert(0, (int(cls), number, layer))
    out = [type(kind).__name__, tags]
    out.append(sorted(map(repr, kind.final_instructions().values())) if instructed else None)
    out.append(_said(getattr(kind, "constraint", None)))
    for name in (
        "universal", "enumeration", "enum_extension", "enum_extensible", "named_bits", "numbers", "encoded_by",
        "table_values", "table_extensible", "extensible", "trailing", "identifier", "field", "value_field", "governing",
        "governing_fields", "governing_levels",
    ):  # fmt: skip
        held = getattr(kind, name, None)
        out.append([_cell(v) for v in held] if name == "table_values" and held else repr(held))
    relation = getattr(kind, "table_relation", None)
    if relation is not None:
        out.append(
            (
                relation.field,
                relation.governing,
                relation.governing_fields,
                relation.governing_levels,
            )
        )
        for row in relation.table.rows:  # of whose types the open types beside it say what they are
            cells = ((f, "a type" if isinstance(v, Asn1Type) else _cell(v)) for f, v in row.items())
            out.append(sorted(cells))
    for name in ("contains", "element"):
        inner = getattr(kind, name, None)
        out.append(None if inner is None else meaning(inner, depth - 1, (), instructed))
    table = getattr(kind, "table", None)
    if table is not None:
        out.append((table.object_class, table.extensible))
        for row in table.rows:
            cells = (
                (f, meaning(v, depth - 1, (), instructed) if isinstance(v, Asn1Type) else _cell(v))
                for f, v in row.items()
            )
            out.append(sorted(cells))
    for comp in getattr(kind, "components", None) or getattr(kind, "alternatives", None) or ():
        tag = () if comp.tag is None else ((comp.tag_class, comp.tag, comp.explicit),)
        default = repr(comp.default) if comp.has_default else None
        called = repr(comp.instructions) if instructed else None
        flags = (comp.optional, comp.extension, bool(comp.group), default, called)
        out.append((comp.name, flags, meaning(comp.type, depth - 1, tag, instructed)))
    return out


def orders(names: list, most: int, rng: random.Random) -> list:
    """Every order of `names`, or `most` of them: as they are, the other way round, and others."""
    if math.factorial(len(names)) <= most:
        return list(itertools.permutations(names))
    return [names, names[::-1], *(rng.sample(names, len(names)) for _ in range(most - 2))]


def in_other_orders(rules, seed: int):
    """Each module of `rules` (clause, text, the words of its refusal or None) that makes two assignments or more, with
    them the other way round and in an order drawn from `seed`: its clause, the text, what it is, and what it is to be:
    "refused", or the meaning of each of its types, as the module of the rule has them. One that the rule permits is
    not refused as it is written either, or there is nothing to hold the other orders to."""

    def means(module):
        types = lower(module).module.types
        return {name: meaning(types[name], 5) for name in sorted(types)}

    def what(module):
        try:
            return means(module)
        except Asn1SemanticError:
            return "refused"

    rng = random.Random(seed)
    for clause, text, words in rules:
        try:
            count = len(parse_module(text, "order").assignments)
        except Asn1SyntaxError:
            continue  # refused before there is an order
        if count < 2:
            continue
        wanted = "refused" if words is not None else means(parse_module(text, "order"))
        for order in [*range(count)][::-1], rng.sample(range(count), count):
            module = parse_module(text, "order")
            module.assignments = [module.assignments[k] for k in order]
            yield clause, print_module(module), what(module), wanted


def _ring_type(rng: random.Random, names: list[str], depth: int = 0) -> tuple:
    """A type that refers to `names`: ("ref", a name), ("leaf", None), ("choice", its alternatives) or ("sequence",
    its components), each of those with whether it is OPTIONAL."""
    at = rng.random()
    if at < 0.45 or depth > 2:
        return "ref", rng.choice(names)
    if at < 0.55:
        return "leaf", None
    parts = [_ring_type(rng, names, depth + 1) for _ in range(rng.randint(1, 3))]
    return (
        ("choice", [(part, False) for part in parts])
        if at < 0.75
        else ("sequence", [(part, rng.random() < 0.25) for part in parts])
    )


def _holds_one(kind: tuple, names: set[str]) -> bool:
    """Whether each value of a ring's type holds one of a type in `names`."""
    what, of = kind
    if what == "ref":
        return of in names
    if what == "choice":
        return all(_holds_one(part, names) for part, _ in of)
    return what == "sequence" and any(_holds_one(part, names) for part, may_go in of if not may_go)


def ring_modules(count: int, seed: int) -> list[tuple[str, set[str]]]:
    """`count` modules of types that lead to one another, two in three of them parameterized, and which of the
    parameterized ones have no end (X.683 8.8): what is sure to hold one of a type is found by adding to it whatever
    is sure to hold one of those, for each type anew."""
    rng, out, numbered = random.Random(seed), [], itertools.count()

    def written(kind: tuple, plain: set[str], actual: str) -> str:
        what, of = kind
        if what in ("leaf", "ref"):
            return "NULL" if of is None else of if of in plain else f"{of} {{{actual}}}"
        at = next(numbered)
        parts = ", ".join(
            f"n{at}x{k} [{k}] {written(part, plain, actual)}{' OPTIONAL' if may_go else ''}"
            for k, (part, may_go) in enumerate(of)
        )
        return f"{what.upper()} {{ {parts} }}"

    for _ in range(count):
        names = [f"T{k}" for k in range(rng.randint(1, 7))]
        plain = {name for name in names if rng.random() < 0.3}
        kinds, lines = {}, []
        for name in names:
            what = rng.choice(("choice", "sequence", "sequence"))
            parts = [(_ring_type(rng, names), False) for _ in range(rng.randint(1, 3))]
            if what == "sequence":
                parts = [(part, rng.random() < 0.2) for part, _ in parts]
            if name not in plain and what == "choice":
                parts.append((("ref", name), False))  # a use of the dummy that is no end
            kinds[name] = what, parts
            text = written(kinds[name], plain, "NULL" if name in plain else "X")
            if name not in plain and what == "sequence":
                text = text.replace("{ ", "{ own [30] X OPTIONAL, ", 1)
            lines.append(f"{name}{'' if name in plain else ' {X}'} ::= {text}")
        endless = set()
        for name in set(names) - plain:
            sure: set[str] = set()
            while name not in sure:
                more = {each for each in names if _holds_one(kinds[each], sure | {name})}
                if more <= sure:
                    break
                sure |= more
            else:
                endless.add(name)
        out.append(("M DEFINITIONS ::= BEGIN\n" + "\n".join(lines) + "\nEND\n", endless))
    return out


def template_modules(count: int, seed: int) -> list[tuple[list[Module], str]]:
    """`count` modules of parameterized types with their uses, every other one with the templates in a module of their
    own, and for each a module that writes out what they denote (`TemplateGen`)."""
    drawn = [TemplateGen(random.Random(f"{seed}.{k}"), apart=bool(k % 2)) for k in range(count)]
    return [(gen.modules(), gen.plain()) for gen in drawn]


def module_sets(count: int, seed: int) -> list[list[Module]]:
    """`count` sets of two to four modules that import from one another: in order, around a cycle, through a module
    that only re-exports, and by object identifier under another name."""
    rng = random.Random(seed)
    out = []
    for k in range(count):
        n = rng.randint(2, 4)
        names = [f"Mod{k}x{j}" for j in range(n)]
        gens = [LowerGen(rng, names[j]) for j in range(n)]
        texts = []
        made: list[tuple[str, list[str], list[str]]] = []
        for j, g in enumerate(gens):
            sources = [m for m in made if rng.random() < 0.8]
            if j == 0 and n > 2 and rng.random() < 0.3:
                sources = []  # a module a later one imports from, and which (below) imports a later one back
            g.imported = tuple(sources)
            for mod, ns, ks in sources:  # the importer may use what it imports
                for nm, kd in zip(ns, ks):
                    if nm not in g.types:
                        g.same(nm, nm, gens[names.index(mod)])
                    if rng.random() < 0.3:  # written with its module, a namesake here or not
                        g.same(nm, f"{mod}.{nm}", gens[names.index(mod)])
            g.text(rng.randint(3, 10))
            mine = [
                t
                for t, kd in g.types.items()
                if t[0] != "#" and "." not in t and not any(t in ns for _, ns, _ in sources)
            ]
            kinds = [g.types[t] for t in mine]
            made.append((names[j], mine, kinds))
        for j, g in enumerate(gens):
            sources = g.imported
            lines = []
            for mod, ns, _ in sources:
                picked = [x for x in ns if rng.random() < 0.9] or ns[:1]
                if not picked:
                    continue
                oid = f" {{ 1 3 {k} {names.index(mod)} }}" if rng.random() < 0.3 else ""
                lines.append(f"{', '.join(picked)} FROM {mod}{oid}")
            if j == 0 and n > 2 and rng.random() < 0.5 and made[-1][1]:  # around a cycle
                lines.append(f"{made[-1][1][0]} FROM {names[-1]}")
            imports = "IMPORTS " + "\n  ".join(lines) + ";\n" if lines else ""
            oid = f" {{ 1 3 {k} {j} }}" if rng.random() < 0.5 else ""
            body = g.text(0, header_oid=oid, imports=imports)
            texts.append(Module("set", names[j], body))
        out.append(texts)
    return out


def source_sets(count: int, seed: int) -> list[tuple[list[Module], list[str]]]:
    """`count` censuses across two or three sources, with the census's `order`: module names that more than one
    source carries (an import resolves to its own source's first, then to the latest source in `order` that has
    one), module identifiers that more than one module shares (which `twins` says more of), imports by object identifier
    under another module's name (a note in `resolved_by_oid`), and module names a key must escape."""
    rng = random.Random(seed)
    out = []
    for k in range(count):
        sources = [f"src{k}{chr(97 + j)}" for j in range(rng.randint(2, 3))]
        names = [f"Mod{k}n{j}" for j in range(rng.randint(2, 4))]
        oids = [f"{{ 1 9 {k} {rng.randint(0, 2)} }}" for _ in range(6)]
        modules: list[Module] = []
        for index in range(rng.randint(3, 6)):
            source, name = rng.choice(sources), rng.choice(names)
            oid = rng.choice(oids) if rng.random() < 0.5 else ""
            imports = []
            for other in rng.sample(names, rng.randint(0, 2)):
                if other == name:
                    continue
                by = f" {rng.choice(oids)}" if rng.random() < 0.4 else ""
                imports.append(f"T FROM {other}{by}")
            body = f"T ::= INTEGER (0..{index})\n"
            if imports:
                body = (
                    "IMPORTS "
                    + "\n  ".join(imports)
                    + ";\n"
                    + f"U ::= SEQUENCE {{ a T, b BOOLEAN }}\nV ::= INTEGER (0..{index})\n"
                )
            modules.append(Module(source, name, f"{name} {oid} DEFINITIONS ::= BEGIN\n{body}END\n"))
        if (
            rng.random() < 0.4
        ):  # a name a key escapes: a control character, a quote, a character past ASCII
            odd = rng.choice(["Odd\x01Name", 'Odd"Name', "Odd\\Name", "Odd\u00e9Name", "Odd\tName"])
            modules.append(
                Module(rng.choice(sources), odd, "Odd DEFINITIONS ::= BEGIN\nT ::= BOOLEAN\nEND\n")
            )
        seen: dict = {}
        for m in modules:  # one module per key: a later one of a key would replace the earlier
            seen[m.key] = m
        order = sources[:]
        rng.shuffle(order)
        out.append((list(seen.values()), order))
    return out

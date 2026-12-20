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

import random

from bcir.frontends.asn1.corpus import Module

STRINGS = (
    "UTF8String",
    "IA5String",
    "PrintableString",
    "VisibleString",
    "NumericString",
    "BMPString",
)


class LowerGen:
    """One module's assignments, each built only from what the module (or one it imports) assigns."""

    def __init__(
        self, rng: random.Random, name: str = "M", imports: tuple = (), wrong: float = 0.04
    ):
        self.rng = rng
        self.name = name
        self.wrong = wrong
        self.lines: list[str] = []
        self.types: dict[
            str, str
        ] = {}  # name -> kind: int, enum, bits, str, octets, bool, null, oid, seq, set, choice, seqof
        self.enums: dict[str, list[str]] = {}
        self.bits: dict[str, list[str]] = {}
        self.seqs: dict[str, list[tuple[str, str]]] = {}  # name -> [(component, its type name)]
        self.choices: dict[str, list[tuple[str, str]]] = {}
        self.values: dict[
            str, tuple[str, str]
        ] = {}  # value name -> (its type kind, the type it is written with)
        self.imported = imports  # (module, names, kinds) the module may use
        self.counter = 0

    def fresh(self, stem: str) -> str:
        self.counter += 1
        return f"{stem}{self.counter}"

    def chance(self, p: float) -> bool:
        return self.rng.random() < p

    def oops(self) -> bool:
        return self.rng.random() < self.wrong

    # --- values ---------------------------------------------------------------------------------------------------

    def int_value(self) -> str:
        names = [v for v, (k, _) in self.values.items() if k == "int"]
        if names and self.chance(0.3):
            return self.rng.choice(names)
        if self.oops():
            return self.rng.choice(["undefined-value", "TRUE", '"text"'])
        return str(self.rng.choice([0, 1, 2, 3, 7, 64, 255, 1000, -1, -128, 2**40, -(2**70)]))

    def value_of(self, type_name: str, depth: int = 0) -> str:
        kind = self.types.get(type_name, "int")
        if self.oops():
            return self.rng.choice(
                ["nothing-assigned", "{ 1, 2 }", "NULL", "'0101'B", "x : 1", "{ a 1 }"]
            )
        if kind == "int":
            return self.int_value()
        if (
            kind == "enum"
        ):  # an imported enumeration's items are its module's: `e0` is always one of them
            return self.rng.choice(self.enums.get(type_name) or ["e0"])
        if kind == "bits":
            names = self.bits.get(type_name) or []
            if names and self.chance(0.6):
                return (
                    "{ " + ", ".join(self.rng.sample(names, self.rng.randint(0, len(names)))) + " }"
                )
            return self.rng.choice(["'1010'B", "'0'B", "''B", "'A5'H", "'F0F'H"])
        if kind == "str":
            return self.rng.choice(['"abc"', '""', '"Hello World"', '"a""b"', '"0123"'])
        if kind == "octets":
            return self.rng.choice(["'00FF'H", "''H", "'1'B", "'DEADBEEF'H"])
        if kind == "bool":
            return self.rng.choice(["TRUE", "FALSE"])
        if kind == "null":
            return "NULL"
        if kind == "oid":
            return self.oid_value()
        if kind == "seqof":
            return "{ " + ", ".join(self.int_value() for _ in range(self.rng.randint(0, 3))) + " }"
        if kind in ("seq", "set") and depth < 2:
            comps = self.seqs.get(type_name, [])
            chosen = [(n, t) for n, t in comps if self.chance(0.7)]
            if kind == "seq" and self.chance(0.1):
                self.rng.shuffle(chosen)  # out of order, now and then
            return "{ " + ", ".join(f"{n} {self.value_of(t, depth + 1)}" for n, t in chosen) + " }"
        if kind == "choice" and depth < 2:
            alts = self.choices.get(type_name, [])
            if alts:
                n, t = self.rng.choice(alts)
                return f"{n} : {self.value_of(t, depth + 1)}"
        return "{}"

    def oid_value(self) -> str:
        names = [v for v, (k, _) in self.values.items() if k == "oid"]
        if names and self.chance(0.4):
            return "{ " + self.rng.choice(names) + " " + str(self.rng.randint(0, 9)) + " }"
        return self.rng.choice(
            ["{ iso 3 6 1 }", "{ 1 2 840 113549 }", "{ joint-iso-itu-t 5 }", "{ itu-t(0) 4 }"]
        )

    # --- constraints ------------------------------------------------------------------------------------------------

    def int_constraint(self) -> str:
        lo, hi = sorted(self.rng.sample(range(-5, 300), 2))
        forms = [
            f"({lo}..{hi})",
            f"({lo}..{hi}, ...)",
            f"({lo}..{hi}, ..., {hi + 1}..{hi + 9})",
            f"(MIN..{hi})",
            f"({lo}..MAX)",
            f"({lo} | {hi})",
            f"({lo}<..<{hi})",
            f"(0..{self.int_value()})",
            f"(({lo}..{hi}) ^ ({lo + 1}..MAX))",
            f"(({lo}..{hi}) ^ ({hi + 1}..{hi + 9}))",  # disjoint: refused, whichever part is the lower
            f"(({hi + 1}..{hi + 9}) ^ ({lo}..{hi}))",
            f"((({lo}..{lo + 1}) | ({hi}..{hi + 2})) ^ ({hi}..{hi + 5}))",  # a union's span inside an intersection
        ]
        ints = [t for t, k in self.types.items() if k == "int"]
        if ints:
            forms.append(f"({self.rng.choice(ints)} ^ {lo}..{hi})")
            forms.append(f"(INCLUDES {self.rng.choice(ints)})")
        if self.oops():
            forms = [f"({hi + 10}..{lo})", "(undefined-bound..5)", "(MIN)"]
        out = self.rng.choice(forms)
        if self.chance(0.15):
            out += " " + self.rng.choice(
                ["(0..1000)", "(1..2)", "(SIZE (1))"]
            )  # serial application
        return out

    def size_constraint(self) -> str:
        lo = self.rng.randint(0, 4)
        hi = lo + self.rng.randint(0, 40)
        return self.rng.choice(
            [
                f"(SIZE ({lo}..{hi}))",
                f"(SIZE ({lo}..{hi}, ...))",
                f"(SIZE ({self.int_value()}))",
                f"SIZE ({lo}..MAX)",
                f"(SIZE ({lo}) | SIZE ({hi}))",
            ]
        )

    # --- types ------------------------------------------------------------------------------------------------------

    def reference(self, kinds: tuple[str, ...] | None = None) -> str | None:
        def fits(k: str) -> bool:
            return not k.startswith("class") and k != "tmpl" and (kinds is None or k in kinds)

        names = [t for t, k in self.types.items() if fits(k)]
        imported = [
            (mod, n)
            for mod, names_, kinds_ in self.imported
            for n, k in zip(names_, kinds_)
            if fits(k)
        ]
        if imported and self.chance(0.3):
            mod, n = self.rng.choice(imported)
            return f"{mod}.{n}" if self.chance(0.2) else n
        return self.rng.choice(names) if names else None

    def tag(self) -> str:
        cls = self.rng.choice(["", "", "", "APPLICATION ", "PRIVATE ", "UNIVERSAL "])
        mode = self.rng.choice(["", "", " IMPLICIT", " EXPLICIT"])
        return f"[{cls}{self.rng.randint(0, 40)}]{mode} "

    def type_of_kind(self, kind: str, depth: int) -> tuple[str, str]:
        """(type text, kind) for a fresh inline type of `kind`."""
        if kind == "int":
            named = ""
            if self.chance(0.2):
                named = " { low(0), high(" + str(self.rng.randint(1, 99)) + ") }"
            return "INTEGER" + named + (
                " " + self.int_constraint() if self.chance(0.6) else ""
            ), "int"
        if kind == "bool":
            return "BOOLEAN", "bool"
        if kind == "null":
            return "NULL", "null"
        if kind == "oid":
            return self.rng.choice(["OBJECT IDENTIFIER", "RELATIVE-OID"]) if self.chance(
                0.15
            ) else "OBJECT IDENTIFIER", "oid"
        if kind == "str":
            base = self.rng.choice(STRINGS)
            c = self.rng.choice(
                [
                    "",
                    self.size_constraint(),
                    '(FROM ("a".."z"))',
                    '(FROM ("0".."9") ^ SIZE (1..8))',
                    '(FROM ("a".."m") ^ FROM ("g".."z"))',
                    '(FROM ("a".."c") ^ FROM ("x".."z"))',
                ]
            )
            return f"{base} {c}".strip(), "str"
        if kind == "octets":
            return "OCTET STRING" + (
                " " + self.size_constraint() if self.chance(0.4) else ""
            ), "octets"
        if kind == "seqof":
            elem = self.reference(("int",)) or "INTEGER"
            word = self.rng.choice(["SEQUENCE", "SET"])
            if self.chance(0.4):
                lo = self.rng.randint(0, 3)
                bound = self.rng.choice([str(lo + self.rng.randint(0, 9)), "MAX", self.int_value()])
                ext = ", ..." if self.chance(0.3) else ""
                return f"{word} (SIZE ({lo}..{bound}{ext})) OF {elem}", "seqof"
            return f"{word} OF {elem}", "seqof"
        if kind in ("seq", "set", "choice"):
            return self.constructed(kind, depth), kind
        return "INTEGER", "int"

    def constructed(self, kind: str, depth: int, name: str | None = None) -> str:
        comps: list[tuple[str, str]] = []
        items: list[str] = []
        n = self.rng.randint(0 if kind != "choice" else 1, 5)
        tagged_all = self.chance(0.6 if kind == "choice" else 0.3)
        markers = 0
        for k in range(n):
            cname = f"c{k}"
            ref = self.reference() if self.chance(0.5) else None
            if ref and (depth >= 2 or self.chance(0.6)):
                tname, tkind = ref, self.types.get(ref.split(".")[-1], "int")
            else:
                tname, tkind = self.type_of_kind(
                    self.rng.choice(
                        ["int", "bool", "str", "oid", "octets", "null", "seqof"]
                        + (["seq", "choice"] if depth < 2 else [])
                    ),
                    depth + 1,
                )
            text = f"{cname} " + (self.tag() if tagged_all or self.chance(0.2) else "") + tname
            if kind != "choice":
                if self.chance(0.2):
                    text += " OPTIONAL"
                elif self.chance(0.25) and ref and tkind in ("seq", "choice", "seqof"):
                    named = [v for v, (k, t) in self.values.items() if t == ref]
                    text += " DEFAULT " + (
                        self.rng.choice(named)
                        if named and self.chance(0.5)
                        else self.value_of(ref.split(".")[-1])
                    )
                elif self.chance(0.25) and tkind in (
                    "int",
                    "bool",
                    "str",
                    "oid",
                    "null",
                    "enum",
                    "bits",
                    "octets",
                ):
                    holder = (
                        ref.split(".")[-1]
                        if ref and tkind != "int"
                        else (ref.split(".")[-1] if ref else "")
                    )
                    if holder and holder in self.types:
                        text += " DEFAULT " + self.value_of(holder)
                    else:
                        text += " DEFAULT " + {
                            "int": self.int_value(),
                            "bool": "TRUE",
                            "str": '"x"',
                            "oid": "{ 1 3 6 }",
                            "null": "NULL",
                            "octets": "'00'H",
                        }.get(tkind, "0")
            items.append(text)
            comps.append((cname, ref.split(".")[-1] if ref else ""))
            if self.chance(0.12) and markers < 2:
                items.append("...")
                markers += 1
        if self.chance(0.15):
            optional = kind != "choice"  # a CHOICE's alternatives are never OPTIONAL
            group = ", ".join(
                f"g{k} INTEGER" + (" OPTIONAL" if optional and self.chance(0.4) else "")
                for k in range(self.rng.randint(1, 3))
            )
            if markers == 0:
                items.append("...")
            items.append(f"[[ {group} ]]")
        if kind != "choice" and self.chance(0.12):
            # the type itself now and then (refused: it includes itself), another type of its kind otherwise
            seqs = [
                t for t, k in self.types.items() if k == kind and (t != name or self.chance(0.1))
            ]
            if seqs:
                items.insert(0, f"COMPONENTS OF {self.rng.choice(seqs)}")
        if name:
            store = self.choices if kind == "choice" else self.seqs
            store[name] = [(c, t) for c, t in comps if t]
        word = {"seq": "SEQUENCE", "set": "SET", "choice": "CHOICE"}[kind]
        return f"{word} {{ " + ", ".join(items) + " }"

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
            self.types[name] = "seq"
            return
        if roll < 0.10:
            name = self.fresh("Enum")
            items = [
                f"e{k}" + (f"({self.rng.randint(-3, 20)})" if self.chance(0.4) else "")
                for k in range(self.rng.randint(1, 5))
            ]
            if self.chance(0.3):
                items.insert(self.rng.randint(1, len(items)), "...")
            self.lines.append(f"{name} ::= ENUMERATED {{ {', '.join(items)} }}")
            self.types[name] = "enum"
            self.enums[name] = [i.split("(")[0] for i in items if i != "..."]
        elif roll < 0.17:
            name = self.fresh("Bits")
            names = [f"b{k}" for k in range(self.rng.randint(1, 4))]
            numbers = self.rng.sample(range(0, 12), len(names))
            self.lines.append(
                f"{name} ::= BIT STRING {{ {', '.join(f'{n}({k})' for n, k in zip(names, numbers))} }}"
            )
            self.types[name] = "bits"
            self.bits[name] = names
        elif roll < 0.45:
            name = self.fresh("Int" if self.chance(0.5) else "Str")
            kind = (
                "int"
                if name.startswith("Int")
                else self.rng.choice(["str", "octets", "bool", "oid", "null", "seqof"])
            )
            text, kind = self.type_of_kind(kind, 0)
            if self.chance(0.15):
                text = self.tag() + text
            self.lines.append(f"{name} ::= {text}")
            self.types[name] = kind
        elif roll < 0.75:
            kind = self.rng.choice(["seq", "seq", "set", "choice"])
            name = self.fresh({"seq": "Seq", "set": "Set", "choice": "Choice"}[kind])
            self.types[name] = kind
            text = self.constructed(kind, 0, name)
            if self.chance(0.12):
                text = self.tag() + text
            self.lines.append(f"{name} ::= {text}")
        elif roll < 0.79 and self.choices:
            choice = self.rng.choice(sorted(self.choices))
            alts = self.choices[choice] or [("c0", "")]
            name = self.fresh("Sel")
            alt = self.rng.choice(alts)[0] if not self.oops() else "no-such-alt"
            self.lines.append(f"{name} ::= {alt} < {choice}")
            self.types[name] = "int"
        elif roll < 0.82:
            name = self.fresh("v")
            target = self.reference(
                ("int", "enum", "bool", "oid", "str", "bits", "seq", "choice", "seqof")
            )
            if target:
                self.lines.append(f"{name} {target} ::= {self.value_of(target.split('.')[-1])}")
                self.values[name] = (self.types.get(target.split(".")[-1], "int"), target)
            else:
                self.lines.append(f"{name} INTEGER ::= {self.int_value()}")
                self.values[name] = ("int", "INTEGER")
        elif roll < 0.86:
            name = self.fresh("oid")
            self.lines.append(f"{name} OBJECT IDENTIFIER ::= {self.oid_value()}")
            self.values[name] = ("oid", "OBJECT IDENTIFIER")
        elif roll < 0.90:
            name = self.fresh("Rec")  # a recursive type, through a constructor or not
            form = self.rng.choice(
                [
                    f"SEQUENCE {{ v INTEGER, next {name} OPTIONAL }}",
                    f"SEQUENCE {{ kids SEQUENCE OF {name} }}",
                    f"CHOICE {{ leaf INTEGER, node [0] {name} }}",
                    f"CHOICE {{ leaf INTEGER, node SEQUENCE OF {name} }}",
                    f"SEQUENCE {{ a [1] IMPLICIT {name} OPTIONAL }}",
                    name,  # names only itself: no type
                ]
            )
            self.lines.append(f"{name} ::= {form}")
            self.types[name] = "seq"
        elif roll < 0.94:
            self.parameterized()
        else:
            self.information_objects()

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
        form = self.rng.choice(["type-value", "type", "valueset", "class", "nested"])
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
            self.lines.append(
                f"{name} {{ INTEGER : Allowed }} ::= SEQUENCE {{ x INTEGER (Allowed) }}"
            )
            self.lines.append(f"{self.fresh('Use')} ::= {name} {{ {{ 1 | 2 | 3 }} }}")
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
        if self.chance(0.25):  # X.682 10.3: the object set written in place
            spec = " | ".join(objs[: self.rng.randint(1, len(objs))]) + (
                ", ..." if self.chance(0.5) else ""
            )
            self.lines.append(
                f"{name} ::= SEQUENCE {{ id {cls}.&id ({{{spec}}}), val {cls}.&Type ({{{spec}}}{{@id}}) }}"
            )
            self.types[name] = "seq"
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


def modules(count: int, seed: int) -> list[tuple[str, str]]:
    """`count` single modules, each about a dozen assignments."""
    rng = random.Random(seed)
    return [(f"gen{k}", LowerGen(rng).text(rng.randint(4, 16))) for k in range(count)]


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
                    g.types.setdefault(nm, kd)
            g.text(rng.randint(3, 10))
            mine = [t for t, kd in g.types.items() if not any(t in ns for _, ns, _ in sources)]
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
    one), module identifiers that more than one module shares (the first keeps it), imports by object identifier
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

"""Random modules whose assignments lead to one another in every way that the notation has, legal or not, in one piece or cut
in two that import from each other, and perhaps from a third that is not there.

A type, a value, a value set, a class, an object, an object set and a parameterized one of them may each name any other: as
a component, in a constraint, a DEFAULT or a named number, as a setting, a table or an actual parameter. So a module may be
circular in each of these ways too. Whether it then defines anything, and what, is said by its definitions, and nothing about
it may depend on which of them is written first, on which module they are in, or on what was asked for before.

What is written has the kind that is asked for where it stands, a number for a bound, and a value by the notation of its
type, which `parts` has to know. A name that is needed at once is mostly one that comes after the name it is written for in
an order that no reader knows, so that such needs seldom close a circle: with the chance `back` it is any name. With the
chance `strays` a type or a value is of another kind than what is asked for. About half of the modules are legal.
"""

from __future__ import annotations

import collections
import random
import re

_NUMBERS = ("0", "1", "2", "3", "5", "7")
#: The kinds of types, a record's the most often.
_KINDS = ("int", "rec", "rec", "rec", "rec", "cho", "cho", "list", "bits", "enum", "text", "octets")
#: The kinds that need no other type.
_SIMPLE = ("int", "bits", "enum", "text", "octets")
#: The components of a record that the class KA governs, and its field that each of them is of.
_FIELDS = {"n": "&n", "w": "&v", "t": "&T"}
#: The deepest that braces are written in one another.
_DEEPEST = 6


class LinkGen:
    """One module: `lines` has the text of each assignment by the name that it assigns."""

    def __init__(self, rng: random.Random, strays: float = 0.005, back: float = 0.05):
        self.rng, self.strays, self.back = rng, strays, back
        self.lines: dict[str, str] = {}
        automatic = "AUTOMATIC TAGS"
        self.tags = rng.choice((automatic, automatic, "IMPLICIT TAGS", "EXPLICIT TAGS", ""))
        #: The kind of each type by its name; a type written in place has a name here too, `#1`.
        self.kinds = {f"T{k}": rng.choice(_KINDS) for k in range(rng.randint(2, 4))}
        #: What each type has in it: name -> (type, OPTIONAL, DEFAULT or nothing).
        self.parts: dict[str, dict[str, tuple[str, str]]] = {}
        self.types = list(self.kinds)
        self.inline = 0
        #: The type that governs each value set and each value, `int` being an INTEGER of no name.
        self.value_sets = {f"V{k}": self._governor() for k in range(rng.randint(0, 1))}
        self.values = {f"v{k}": self._governor() for k in range(rng.randint(0, 2))}
        some = rng.random() < 0.6
        self.classes = ["KA"] if some else []
        #: Each object, with the type that it has for &T.
        self.objects = {f"o{k}": rng.choice(self.types) for k in range(some and rng.randint(1, 2))}
        self.sets = [f"S{k}" for k in range(some and rng.randint(0, 2))]
        #: The type that KA's fields for a value have.
        self.field = rng.choice(self.types)
        #: Each parameterized assignment: what it assigns, and what governs its last dummy.
        self.templates: dict[str, tuple[str, str]] = {}
        for k in range(rng.randint(0, 2)):
            form = rng.choice(
                ("int", "rec", "value", *(("object", "set", "table") if some else ()))
            )
            governors = [
                "int",
                "int",
                *self.types,
                *self.classes,
                *("X" * (form in ("int", "rec"))),
            ]
            letter = "p" if form in ("value", "object") else "P"
            self.templates[f"{letter}{k}"] = (
                form,
                "KA" if form == "table" else rng.choice(governors),
            )
        #: What governs each dummy in the assignment that is being written.
        self.dummies: dict[str, str] = {}
        for name in self.types:
            self._shape(name)
        every = [*self.classes, *self.templates, *self.types, *self.value_sets, *self.values]
        every += [*self.objects, *self.sets]
        self.rank = dict(zip(rng.sample(every, len(every)), range(len(every))))
        for self.at in every:
            self.lines[self.at] = self._assignment(self.at)

    # -- the module
    def module(self, order=None) -> str:
        """The module, with its assignments in `order`."""
        return self._module("M", order or self.lines, {}, False)

    def cut(self, first, order=None, named: bool = False, gone=()) -> list[tuple[str, str]]:
        """The same in two modules, M with the assignments `first` and N with the rest, by their names: each imports from
        the other what it uses of it or, `named`, writes it with the other's name and has no IMPORTS (X.680 13.17). Those
        that are `gone` are in a third, Gone, which is none of the two."""
        home = {name: "M" if name in first else "N" for name in self.lines}
        home.update(dict.fromkeys(gone, "Gone"))
        return [(name, self._module(name, order or self.lines, home, named)) for name in "MN"]

    def _module(self, name: str, order, home: dict, named: bool) -> str:
        """The module `name`, with those of the assignments that have it for a `home`, or none."""
        used = collections.defaultdict(set)

        def said(word) -> str:
            other = home.get(word.group(), name)
            if other == name:
                return word.group()
            used[other].add(word.group())
            return f"{other}." * named + word.group()

        ours = [self.lines[each] for each in order if home.get(each, name) == name]
        lines = [re.sub(r"(?<![&\w])[A-Za-z]\w*", said, line) for line in ours]
        lists = [
            ", ".join(each + " {}" * (each in self.templates) for each in sorted(used[other]))
            + f" FROM {other}"
            for other in sorted(used)
        ]
        head = f"IMPORTS {' '.join(lists)};\n" if used and not named else ""
        return wrapped(head + "\n".join(lines), name, self.tags)

    # -- what is drawn
    def _chance(self, share: float) -> bool:
        return self.rng.random() < share

    def _one(self, *options):
        return self.rng.choice(options)

    def _governor(self) -> str:
        return "int" if self._chance(0.5) else self.rng.choice(self.types)

    def _named(self, names) -> str | None:
        """One of `names`, needed at once where it is written: mostly one after the name that this is written for."""
        names = list(names)
        if names and self._chance(self.back):
            return self.rng.choice(names)
        after = [name for name in names if self.rank[name] > self.rank[self.at]]
        return self.rng.choice(after) if after else None

    def _of_kind(self, kind: str) -> str | None:
        return self._named(name for name in self.types if self.kinds[name] == kind)

    def _assignment(self, name: str) -> str:
        if name in self.classes:
            return f"{name} ::= {self._class()}"
        if name in self.templates:
            return self._template(name)
        if name in self.kinds:
            return f"{name} ::= {self._body(name)}"
        if name in self.value_sets:
            of = self.value_sets[name]
            governor = "INTEGER" if of == "int" else of
            return f"{name} {governor} ::= {{{self._constraint(of, 1)}}}"
        if name in self.values:
            of = self.values[name]
            return f"{name} {self._integer() if of == 'int' else of} ::= {self.value(of)}"
        return f"{name} KA ::= {self._object(name) if name in self.objects else self._set()}"

    # -- what a type is made of
    def _shape(self, name: str, depth: int = 0) -> None:
        """What the type `name` has in it, before any of it is written."""
        kind, parts = self.kinds[name], {}
        if kind == "rec":
            names = "abcd"[: self.rng.randint(1, 3)]
            hows = ("OPTIONAL", "OPTIONAL", "DEFAULT", "DEFAULT", "")
        elif kind == "cho":
            names, hows = "pqr"[: self.rng.randint(1, 3)], ("",)
        else:
            names, hows = ("" if kind != "list" else ("each",)), ("",)
        for part in names:
            of, how = self._part(depth), self.rng.choice(hows)
            if kind == "rec" and not how and of in self.types:
                how = "OPTIONAL"
            parts[part] = of, how
        if kind == "rec" and self.sets and self._chance(0.3):
            parts["n"] = "int", self._one("", "OPTIONAL")
            for part, of in (("t", "open"), ("w", self.field)):
                if self._chance(0.5):
                    parts[part] = of, "OPTIONAL"
        self.parts[name] = parts

    def _part(self, depth: int) -> str:
        """The type of a part: one of the module's, mostly, or one that is written in place."""
        if self._chance(0.55):
            return self.rng.choice(self.types)
        self.inline += 1
        name = f"#{self.inline}"
        self.kinds[name] = self.rng.choice(
            _SIMPLE + ("int",) if depth or self._chance(0.7) else _KINDS
        )
        self._shape(name, depth + 1)
        return name

    def _body(self, name: str) -> str:
        """The type `name` as it is defined, or written in place."""
        kind, parts = self.kinds[name], self.parts[name]
        base = self._of_kind(kind) if self._chance(0.2) else None
        if base and kind != "int":  # another of its kind, with a constraint or a tag
            self.parts[name] = self.parts[base]
            return self._one(base, f"[5] {base}", *(f"{base} {self._applied(base)}" for _ in "12"))
        if kind == "int":
            return self._integer()
        if kind in _SIMPLE:
            return self._simple(kind)
        if kind == "list":
            sizes = "", "", f"(SIZE (0..{self.number()})) ", f"SIZE ({self.number()}..MAX) "
            listed = f"{self._one(*sizes)}OF {self._type(parts['each'][0])}"
            return f"{self._one('SEQUENCE', 'SEQUENCE', 'SET')} {listed}"
        numbered = self.tags != "AUTOMATIC TAGS" and self._chance(0.8)
        lines = []
        for index, (part, (of, how)) in enumerate(parts.items()):
            tag = f"[{index}] " if numbered else ""
            lines.append(f"{part} {tag}{self._component(part, of, how)}".rstrip())
        if kind == "cho":
            return f"CHOICE {{ {', '.join(lines)} }}"
        included, made = self._of_kind("rec"), self._instance("table")
        if included and self._chance(0.06):
            lines.append(f"COMPONENTS OF {included}")
        if made and self._chance(0.5):
            lines.append(f"e [9] {made} OPTIONAL")
        if self._chance(0.1):
            lines.append("...")
        return f"{self._one('SEQUENCE', 'SEQUENCE', 'SET')} {{ {', '.join(lines)} }}"

    def _component(self, part: str, of: str, how: str) -> str:
        if part in _FIELDS:
            if part == "n":
                self.table = self._named(self.sets) or self.rng.choice(self.sets)
            at = "" if part == "n" else "{@n}"
            return f"KA.{_FIELDS[part]} ({{{self.table}}}{at}) {how}"
        text = self._type(of)
        return f"{text} DEFAULT {self.value(of)}" if how == "DEFAULT" else f"{text} {how}"

    def _type(self, name: str) -> str:
        """A type that takes the values of `name`: itself, with a tag or a constraint, a field, or an alternative."""
        if name.startswith("#"):
            return self._body(name)
        if self._chance(self.strays):
            return self.rng.choice(self.types)
        if self._chance(0.2):
            return f"{name} {self._applied(name)}"
        if self._chance(0.05):
            return f"[7] {name}"
        if self.classes and name == self.field and self._chance(0.1):
            return "KA.&v"
        has = self._named(each for each, of in self.objects.items() if of == name)
        if has and self._chance(0.15):
            return f"{has}.&T"
        choice = self._of_kind("cho") if self._chance(0.2) else None
        parts = [part for part, (of, _) in self.parts.get(choice, {}).items() if of == name]
        return f"{parts[0]} < {choice}" if parts else name

    # -- constraints
    def _applied(self, name: str) -> str:
        """A constraint in its parentheses that the type `name` may have."""
        if self._chance(0.1):
            governor = "INTEGER" if name.startswith("#") else name
            return f"(CONSTRAINED BY {{{governor} : {self.value(name)}}})"
        return f"({self._constraint(name)})"

    def _constraint(self, name: str, depth: int = 0) -> str:
        """What a constraint on the type `name`, `int` for an INTEGER of no name, says within its parentheses."""
        kind, parts = self.kinds.get(name, "int"), self.parts.get(name, {})
        contained = self._named(each for each, of in self.value_sets.items() if of == name)
        if kind == "int":
            contained = contained or self._of_kind("int")
            options = [self.number, lambda: f"0..{self.number()}", lambda: f"{self.number()}..MAX"]
            chosen = self._named(self.sets)
            options += [lambda: f"{chosen}.&n"] * (chosen is not None)
        else:
            contained = contained or (name if name in self.types else None)
            options = [lambda: self.value(name)]
        if contained:
            options += [lambda: contained]
        if kind in ("list", "bits", "text", "octets"):
            sizes = (
                lambda: f"SIZE (0..{self.number()})",
                lambda: f"SIZE ({self._constraint('int', 1)})",
            )
            options += sizes
        if kind == "list":
            options += [lambda: f"WITH COMPONENT {self._applied(parts['each'][0])}"]
        named = [part for part, (of, _) in parts.items() if of != "open" and part not in _FIELDS]
        if kind in ("rec", "cho") and named and depth < 3:
            part = self.rng.choice(named)
            of, how = parts[part]
            inner = f"({self._constraint(of, depth + 1)})"
            inner += self._one("", "", " PRESENT", " ABSENT") if how == "OPTIONAL" else ""
            options += [lambda: f"WITH COMPONENTS {{..., {part} {inner}}}"] * 3
        if depth < 2:
            one = self._constraint(name, depth + 2)
            options += [
                lambda: f"{one} | {self._constraint(name, depth + 2)}",
                lambda: f"ALL EXCEPT ({one})",
            ]
        if not depth:
            options += [lambda: f"{self._constraint(name, 1)}, ..."]
        return self.rng.choice(options)()

    # -- types without parts
    def number(self, defined: bool = False) -> str:
        """A number as a bound or a value of INTEGER has it, or as `defined` a named number does, which may not be the
        value of a field (X.680 20.1)."""
        of_int = (name for name, of in self.values.items() if self.kinds.get(of, "int") == "int")
        options = [
            (0.35, self._named(of_int)),
            (0.12, None if defined else self._named(self.objects)),
            (0.2, self._instance("value")),
            (0.4, next((name for name, of in self.dummies.items() if of == "int"), None)),
        ]
        for share, name in options:
            if name and self._chance(share):
                return f"{name}.&n" if name in self.objects else name
        return self.rng.choice(_NUMBERS)

    def _integer(self) -> str:
        options = ["INTEGER", f"INTEGER ({self._constraint('int')})"]
        options += [f"INTEGER {{one ({self.number(True)}), two (9)}}"]
        whole = self._of_kind("int")
        if whole:
            options += [whole, f"{whole} ({self._constraint('int')})"]
        options += ["KA.&n"] * len(self.classes)
        name = self._instance("int")
        return self.rng.choice(options + [name] * (name is not None))

    def _simple(self, kind: str) -> str:
        size = self._one("", f" (SIZE (0..{self.number()}))", f" (SIZE ({self.number()}..MAX))")
        if kind == "bits":
            return f"BIT STRING {{x ({self.number(True)}), y (4)}}{size}"
        if kind == "enum":
            return f"ENUMERATED {{red ({self.number(True)}), blue (9){self._one('', ', ...')}}}"
        if kind == "text":
            return "IA5String" + self._one(size, size, ' (FROM ("a".."z"))')
        return "OCTET STRING" + self._one(
            size, size, f" (CONTAINING {self.rng.choice(self.types)})"
        )

    # -- values
    def value(self, of: str, depth: int = 0) -> str:
        """A value of the type `of`, or of `int`, in the notation of that type."""
        kind = self.kinds.get(of, "int")
        if self._chance(self.strays) or depth > _DEEPEST:
            return self._one(*(self.values or ("5",)), "{}", "5", "red")
        name = self._named(name for name, governor in self.values.items() if governor == of)
        if name and self._chance(0.3):
            return name
        name = self._named(self.objects) if of == self.field else None
        if name and self._chance(0.15):
            return f"{name}.&v"
        if kind == "int":
            return self.number()
        if kind in _SIMPLE:
            some = {
                "bits": ("'0101'B", "''B", "{}", "{x}"),
                "enum": ("red", "blue"),
                "text": ('""', '"ab"'),
            }
            return self._one(*some.get(kind, ("''H", "'00FF'H")))
        parts = self.parts[of]
        if kind == "list":
            count = 0 if depth > 1 else self.rng.randint(0, 2)
            return f"{{{', '.join(self.value(parts['each'][0], depth + 1) for _ in range(count))}}}"
        if kind == "cho":
            few = [part for part, (each, _) in parts.items() if self.kinds[each] in _SIMPLE]
            part = self.rng.choice(list(parts) if depth < 2 or not few else few)
            return f"{part} : {self.value(parts[part][0], depth + 1)}"
        given = []
        for part, (each, how) in parts.items():
            if how and (depth > 1 or self._chance(0.5)):
                continue
            inner = self._open(depth) if each == "open" else self.value(each, depth + 1)
            given.append(f"{part} {inner}")
        return f"{{{', '.join(given)}}}"

    def _open(self, depth: int) -> str:
        of = self.rng.choice(self.types)
        return self._one("INTEGER : 5", f"{of} : {self.value(of, depth + 2)}")

    # -- classes, objects and object sets
    def _class(self) -> str:
        numbers = (
            "INTEGER OPTIONAL",
            f"INTEGER (0..{self.number()}) OPTIONAL",
            f"INTEGER DEFAULT {self.number()}",
        )
        fields = [f"&n {self._one(numbers[0], *numbers)}"]
        for name, default in (
            (f"&v {self.field}", self.value(self.field)),
            ("&T", self.rng.choice(self.types)),
        ):
            fields.append(f"{name} {self._one('OPTIONAL', 'OPTIONAL', f'DEFAULT {default}')}")
        fields += ["&o KA OPTIONAL", "&O KA OPTIONAL", "&Few INTEGER OPTIONAL"]
        return f"CLASS {{ {', '.join(fields)} }}"

    def _object(self, name: str = "", depth: int = 0) -> str:
        """An object: the one called `name`, or one that is written in place."""
        other = self._named(self.objects)
        if (
            other
            and self._chance(0.12 if name else 0.4)
            and (not name or self.objects[name] == self.objects[other])
        ):
            return self._one(other, other, other, f"{other}.&o")
        made = self._instance("object")
        if made and not name and self._chance(0.3):
            return made
        given = []
        if self._chance(0.9):
            given.append(f"&n {self.number()}")
        if self._chance(0.4):
            given.append(f"&v {self.value(self.field)}")
        if name:
            given.append(f"&T {self.objects[name]}")
        elif self._chance(0.4):
            given.append(f"&T {self._one(self.rng.choice(self.types), 'INTEGER', self._integer())}")
        if self._chance(0.15):
            given.append(f"&Few {{{self._constraint('int', 1)}}}")
        if depth < 1 and self._chance(0.2):
            given.append(f"&o {self._object('', depth + 1)}")
        if depth < 1 and self._chance(0.2):
            given.append(f"&O {self._set(depth + 1)}")
        return f"{{{', '.join(given)}}}"

    def _set(self, depth: int = 0) -> str:
        parts = []
        for _ in range(self.rng.randint(1, 2)):
            chosen, made = self._named(self.sets), self._instance("set")
            if chosen and self._chance(0.3):
                parts.append(self._one(chosen, f"{chosen}.&O"))
            elif made and self._chance(0.4):
                parts.append(made)
            else:
                parts.append(self._object("", depth + 1))
        return f"{{{' | '.join(parts)}{self._one('', '', ', ...')}}}"

    # -- parameterized assignments, and references to their instances
    def _template(self, name: str) -> str:
        form, of = self.templates[name]
        governor = "INTEGER" if of == "int" else of
        number = self.kinds.get(of, "other" if of in ("KA", "X") else "int") == "int"
        self.dummies = {"d": "int" if number else of}
        some = self.rng.choice(self.types)
        if form == "table":
            body = (
                f"SEQUENCE {{ n KA.&n ({{D}}), t KA.&T ({{D}}{{@n}}) OPTIONAL, m {some} OPTIONAL }}"
            )
            head = f"{name} {{KA : D}} ::= {body}"
        elif form == "int":
            body = f"INTEGER {{ one (1) }} (CONSTRAINED BY {{X, {governor} : d}})"
            if number:
                body = f"INTEGER (({self._constraint('int', 1)}) | d) (CONSTRAINED BY {{X}})"
            head = f"{name} {{X, {governor} : d}} ::= {body}"
        elif form == "rec":
            use = "y INTEGER (0..d) OPTIONAL" if number else f"y {governor} DEFAULT d"
            use = "y INTEGER DEFAULT d.&n" if of == "KA" else use
            how = self._one("", "", " OPTIONAL")  # and then of another tag than what follows
            body = f"SEQUENCE {{ x X{how}, {use}, m {some} OPTIONAL }}"
            head = f"{name} {{X, {governor} : d}} ::= {body}"
        elif form == "value":
            body = self._one("d.&n", "d.&n", "d.&o.&n") if of == "KA" else self.number()
            body = "1" if body == "d" else body  # X.683 8.10
            head = (
                f"{name} {{{governor} : d}} INTEGER (CONSTRAINED BY {{{governor} : d}}) ::= {body}"
            )
        else:
            settings = f"{{&n 3, &T {governor} (CONSTRAINED BY {{{governor} : d}})}}"
            if number:
                settings = f"{{&n d, &T {some}}}"
            elif of == "KA":
                settings = "{&n 1, &o d}"
            if form == "set":
                settings = f"{{{settings}{self._one('', ' | d') if of == 'KA' else ''}}}"
            head = f"{name} {{{governor} : d}} KA ::= {settings}"
        self.dummies = {}
        return head

    def _instance(self, form: str) -> str | None:
        """A reference to an instance of a parameterized assignment of what is asked for: `form`."""
        if self.dummies or not self._chance(0.5):
            return None
        fits = [name for name, (of, _) in self.templates.items() if of == form]
        name = (
            self._named(fits)
            if form in ("value", "object", "set")
            else self.rng.choice(fits or [None])
        )
        if name is None:
            return None
        if form == "table":
            chosen = self._named(self.sets) or "{&n 1, &T INTEGER}"
            return f"{name} {{{{{chosen}}}}}"
        self.dummies = {"": ""}  # an actual has no instance in it
        of, actual = self.templates[name][1], self.rng.choice(self.types)
        given = self._object("", 1) if of == "KA" else self.value(actual if of == "X" else of)
        self.dummies = {}
        return f"{name} {{{actual}, {given}}}" if form in ("int", "rec") else f"{name} {{{given}}}"


class ActualGen(LinkGen):
    """Types with instances of templates whose actuals are types written in place, most of which lead back to the type that
    has the instance: by what they include, a component, what a string contains or what a constraint names. Where the
    templates are in a module of their own (`two`), an actual is read by the module that writes it once the one of the
    template asks for it, and so perhaps while it is being read."""

    def __init__(self, rng: random.Random):
        self.rng = rng
        self.tags = rng.choice((*["AUTOMATIC TAGS"] * 3, "IMPLICIT TAGS", "EXPLICIT TAGS"))
        self.types = [f"T{k}" for k in range(rng.randint(1, 3))]
        #: How many dummies each template has.
        self.templates = {f"P{k}": rng.choice((1, 1, 1, 1, 2)) for k in range(rng.randint(2, 4))}
        self.templates |= {name: 1 for name in ("p0", "o0") if rng.random() < 0.4}
        self.lines = {"KB": "KB ::= CLASS { &Type }"} if "o0" in self.templates else {}
        self.lines["C"] = f"C ::= CHOICE {{ q {self._one('NULL', *self.types)}, w [1] NULL }}"
        #: The actuals so far: one text may stand for two dummies.
        self.actuals: list[str] = []
        for name in self.templates:
            self.lines[name] = self._template(name)
        for name in self.types:
            self.lines[name] = f"{name} ::= {self._record()}"

    def two(self, order=None, named: bool = False) -> list[tuple[str, str]]:
        """The types in M, and the templates in N."""
        return self.cut({name for name in self.lines if name[0] in "TC"}, order, named)

    def _template(self, name: str) -> str:
        if name == "p0":
            return f"p0 {{X}} INTEGER (CONSTRAINED BY {{X}}) ::= {self._one('3', '5')}"
        if name == "o0":
            return f"o0 {{X}} KB ::= {{&Type {self._one('X', 'X', '[4] X', 'SEQUENCE OF X')}}}"
        bodies = [
            "SEQUENCE { a INTEGER, x X OPTIONAL }",
            "SEQUENCE { x X }",
            "SEQUENCE OF X",
            "SET OF X",
            "CHOICE { x X, n [9] NULL }",
            "X (CONSTRAINED BY {})",
            "[3] X",
            "[3] EXPLICIT X",
            "SEQUENCE { COMPONENTS OF X }",
            "SEQUENCE { k [8] INTEGER, COMPONENTS OF X }",
            f"SEQUENCE {{ t [7] {self._one(*self.types)} OPTIONAL, x X }}",
        ]
        others = [each for each in self.templates if each[0] == "P" and each > name]
        if others:  # none hands its dummy to itself, by any way
            other = self._one(*others)
            handed = self._one("X", "X", "SEQUENCE OF X", "SEQUENCE { z X OPTIONAL }")
            made = f"{other} {{{', '.join([handed] * self.templates[other])}}}"
            bodies += [f"SEQUENCE {{ x {made} OPTIONAL, y [6] X OPTIONAL }}"] * 4 + [made] * 2
        body = self._one(*bodies)
        if self.templates[name] == 1:
            return f"{name} {{X}} ::= {body}"
        return f"{name} {{X, Y}} ::= SEQUENCE {{ x [0] {body}, y [1] Y OPTIONAL }}"

    def _instance(self, depth: int = 0) -> str:
        name = self._one(*(each for each in self.templates if each != "p0"))
        given = ", ".join(self._actual(depth) for _ in range(self.templates[name]))
        return f"{name} {{{given}}}" + ".&Type" * (name == "o0")

    def _actual(self, depth: int = 0) -> str:
        if self.actuals and self._chance(0.5):
            return self._one(*self.actuals)
        some = self._one(*self.types)
        options = [
            *[f"SEQUENCE {{ COMPONENTS OF {some} }}"] * 2,
            f"SEQUENCE {{ c {some} OPTIONAL }}",
            f"SEQUENCE OF {some}",
            f"[5] SEQUENCE {{ COMPONENTS OF {some} }}",
            f"[5] EXPLICIT {some}",
            f"CHOICE {{ t {some}, n [1] NULL }}",
            f"OCTET STRING (CONTAINING {some})",
            some,
            "q < C",
            "INTEGER",
        ]
        if depth < 2:
            options += [self._instance(depth + 1)] * 2
            if "p0" in self.templates:
                bound = f"INTEGER (0..p0 {{{self._actual(depth + 1)}}})"
                options += [f"SEQUENCE {{ COMPONENTS OF {some}, m [2] {bound} OPTIONAL }}"] * 2
        self.actuals.append(self._one(*options))
        return self.actuals[-1]

    def _record(self) -> str:
        lines = []
        for at, name in enumerate("rsu"[: self.rng.randint(1, 3)]):
            tag = "" if self.tags == "AUTOMATIC TAGS" else f"[{10 + at}] "
            made = self._instance()
            forms = [f"{name} {tag}{made} OPTIONAL"] * 8
            forms += [f"COMPONENTS OF {made}", f"{name} {tag}SEQUENCE OF {made} OPTIONAL"]
            if "p0" in self.templates:
                number = f"p0 {{{self._actual()}}}"
                forms += [
                    f"{name} {tag}INTEGER (0..{number}) OPTIONAL",
                    f"{name} {tag}INTEGER DEFAULT {number}",
                ]
            lines.append(self._one(*forms))
        return f"{self._one('SEQUENCE', 'SEQUENCE', 'SET')} {{ {', '.join(lines)} }}"


def wrapped(body: str, name: str = "M", tags: str = "AUTOMATIC TAGS") -> str:
    return f"{name} DEFINITIONS {tags} ::= BEGIN\n{body}\nEND\n"


def link_modules(count: int, seed: int, strays: float = 0.005, back: float = 0.05):
    """`count` modules, of which each is the same whatever `count` is."""
    for k in range(count):
        yield LinkGen(random.Random(f"{seed}.{k}"), strays, back)


#: Types that lead back to themselves along a chain, from `A0` to `Z`, of which each is the one before it under a
#: constraint or by another name. What asks for one of them while they are read goes along the chain, and a module may have
#: one of any length. Rows of the definitions round the chain, and of what is behind the name in each definition of it.
LONG_WAYS = {
    "a tag over a CHOICE that is narrowed": (
        ("A0 ::= CHOICE { n [1] NULL, x [7] Z }",),
        " (WITH COMPONENTS {..., n ABSENT})",
    ),
    "an automatic tag over one": (
        ("A0 ::= CHOICE { n [1] NULL, x SEQUENCE { a Z DEFAULT y : 5 }, y [2] INTEGER }",),
        " (WITH COMPONENTS {..., n ABSENT})",
    ),
    "a DEFAULT of a type that is narrowed": (
        (
            "A0 ::= SEQUENCE { a SEQUENCE OF Z OPTIONAL, y INTEGER OPTIONAL }",
            "U ::= SEQUENCE { a A0 DEFAULT u }",
            "u Z ::= {y 5}",
        ),
        " (WITH COMPONENTS {..., a ABSENT})",
    ),
    "a tag over an instance with a value of a type that leads back to it": (
        (
            "A0 ::= P {Q, v}",
            "P {X, X : v} ::= CHOICE { n [1] NULL, x SEQUENCE { q X DEFAULT v } }",
            "Q ::= SEQUENCE { a [5] Z OPTIONAL, z INTEGER OPTIONAL }",
            "v Q ::= {z 1}",
        ),
        "",
    ),
    "a tag over an instance with an object of a class that leads back to it": (
        (
            "A0 ::= P {{&n 1}}",
            "P {K : o} ::= CHOICE { n [1] NULL, x INTEGER (o.&n) }",
            "K ::= CLASS { &n INTEGER, &v Q DEFAULT {z 1} }",
            "Q ::= SEQUENCE { a [5] Z OPTIONAL, z INTEGER OPTIONAL }",
        ),
        "",
    ),
}


def long_way(what: str, many: int) -> list[str]:
    """The assignments of `LONG_WAYS[what]` with a chain of so many definitions."""
    others, step = LONG_WAYS[what]
    names = ["A0", *(f"A{k}" for k in range(1, many)), "Z"]
    chain = [f"{name} ::= {before}{step}" for before, name in zip(names, names[1:])]
    return [*others, *chain]


def actual_modules(count: int, seed: int):
    """`count` modules whose actuals lead back (`ActualGen`), of which each is the same whatever `count` is."""
    for k in range(count):
        yield ActualGen(random.Random(f"actual.{seed}.{k}"))

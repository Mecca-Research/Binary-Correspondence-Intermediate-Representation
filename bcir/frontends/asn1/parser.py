"""Recursive-descent parser for ASN.1: X.680 (02/2021), with the information objects of X.681, the
constraints of X.682 and the parameterization of X.683.

Production names in the comments are the Recommendations' own, so this file can be read against
the standard's grammar rather than against a paraphrase of it.

WHAT IS REFUSED, LOUDLY. PER's encoding instructions (X.695) raise `Asn1SyntaxError` naming the
Recommendation: they change what PER writes. A front end that silently skipped them would produce a
type model that disagrees with the module -- which is the one outcome a schema compiler must never
have. JER's (X.697) are read, and those that change nothing any rule here writes, XER's (X.693 8, 9)
and those of an encoding reference unknown to X.680 (31.3.2), are passed over and named in
`ast.ModuleNode.ignored`. A constraint whose value set the model does not evaluate is kept as its
text (`_constraint`).
"""

from __future__ import annotations

import contextlib

from bcir.asn1 import constraints
from bcir.asn1.tags import Universal
from bcir.asn1.values import iri_violation

from . import ast
from .defined_syntax import NO_LITERAL, After, first, is_field
from .lexer import Asn1SyntaxError, Token, tokenize

#: Distinguishes "this endpoint is MIN/MAX" (None) from "a value only its type can read" --
#: conflating them would silently turn an unread bound into an unbounded one.
_UNREAD = object()
_ONLY_IN_A_RANGE = "MIN, MAX or `Value <` is a subtype element only in a range (X.680 51.4)"
_SIMPLE_ONLY = "INSTANCE OF takes a simple table constraint (X.681 C.10)"
_NO_OBJECTS = (
    "an object set is no value, and a table constraint is one on a field of a class, written alone "
    "(X.682 8.1, 10.1)"
)

_ALONE = (
    "an inner type constraint that holds a contents, a table or a user-defined constraint is written "
    "alone, without an extension marker or another element (X.680 51.8.3)"
)

#: A form that a module of an earlier edition writes and X.680 (02/2021) refuses, by the clause that
#: refuses it. A caller that names one has the module read with that form in it; nobody names one by
#: default. X.880's module of 1994, which MAP, CAP, TCAP and X.500 import, puts a user-defined
#: constraint into one side of a union of inner type constraints. Such a constraint is one that no
#: model reads, there as where it stands alone. Two things stay refused under the name too: a
#: contents or a table constraint beside other elements, which would be read of values that it does
#: not constrain, and any of the three in what an EXCEPT leaves out, since a constraint that no model
#: reads leaves nothing out.
USER_DEFINED_BESIDE = "X.680 51.8.3"
EARLIER = frozenset({USER_DEFINED_BESIDE})


def earlier_readings(names) -> frozenset[str]:
    """`names` as the earlier readings that they are: one that is none is the caller's mistake."""
    asked = frozenset(names)
    if unknown := sorted(asked - EARLIER):
        raise ValueError(f"no earlier reading is known as {unknown[0]!a}")
    return asked


#: X.680 Table 1 built-in types that need no extra notation to parse.
_SIMPLE_BUILTINS = {
    "BOOLEAN",
    "NULL",
    "REAL",
    "UTF8String",
    "NumericString",
    "PrintableString",
    "TeletexString",
    "T61String",
    "VideotexString",
    "IA5String",
    "GraphicString",
    "VisibleString",
    "ISO646String",
    "GeneralString",
    "UniversalString",
    "BMPString",
    "ObjectDescriptor",
    "UTCTime",
    "GeneralizedTime",
    "DATE",
    "TIME-OF-DAY",
    "DATE-TIME",
    "DURATION",
    "EXTERNAL",
    "TIME",
    "OID-IRI",
    "RELATIVE-OID-IRI",
    "RELATIVE-OID",
}

#: The encoding reference whose instructions are refused by name, and the Recommendation that says how one is defined:
#: X.695 has none of its own that a type can be given, and one that PER does not know is an error (X.691 9.3.1). Of the
#: others of X.680 Annex E, TAG is a tag's own, JER's are read (X.697), and XER's change nothing that BASIC-XER or CXER
#: writes, which pass over them (X.693 8, 9).
_REFUSED_INSTRUCTIONS = {"PER": "X.695"}

#: X.697 9.1's instructions, by their keywords.
_JER_INSTRUCTIONS = frozenset({"ARRAY", "BASE64", "NAME", "OBJECT", "TEXT", "UNWRAPPED"})
#: X.697 16.1.1's Keyword: what is done to an identifier in place of a new name for it.
_JER_KEYWORDS = frozenset(
    {"CAPITALIZED", "UPPERCAMELCASED", "UPPERCASED", "LOWERCAMELCASED", "LOWERCASED"}
)
#: X.697 12.3.1's BuiltInTypeIdentification.
_JER_BUILT_IN = (
    ("CHOICE",),
    ("ENUMERATED",),
    ("OCTET", "STRING"),
    ("SEQUENCE",),
    ("SET", "OF"),
)

#: The restricted character string types and their universal numbers (X.680 Table 1): the
#: types a 1988 module may restate, and import, before its compilers knew them.
UNIVERSAL_RESTATABLE = {
    "UTF8String": 12,
    "NumericString": 18,
    "PrintableString": 19,
    "TeletexString": 20,
    "T61String": 20,
    "VideotexString": 21,
    "IA5String": 22,
    "GraphicString": 25,
    "VisibleString": 26,
    "ISO646String": 26,
    "GeneralString": 27,
    "UniversalString": 28,
    "BMPString": 30,
}

#: Reserved words that begin a value, not a type: what `parse_value` never reads as the type of
#: an open type value (`NULL` is both, and `NULL : NULL` is read as type, then value).
_SPECIAL_REALS = ("PLUS-INFINITY", "MINUS-INFINITY", "NOT-A-NUMBER")
_VALUE_WORDS = frozenset(
    {"TRUE", "FALSE", "PLUS-INFINITY", "MINUS-INFINITY", "NOT-A-NUMBER", "CONTAINING"}
)
#: X.680 51.8.10's PresenceConstraint.
_PRESENCE = ("PRESENT", "ABSENT", "OPTIONAL")
#: The lexical items that are values as they stand.
_LITERALS = ("number", "realnumber", "cstring", "bstring", "hstring")

#: X.681 Annex A and Annex B: the two "useful" information object classes. X.681 defines them,
#: and every module may use them without importing them. Each is read by this parser from its
#: definition as the Recommendation writes it, so it is a class like any other: an object of
#: it is spelled in its WITH SYNTAX, `{ Type IDENTIFIED BY id }`, and `TYPE-IDENTIFIER.&Type`
#: is an open type.
PREDEFINED_CLASS_DEFINITIONS = {
    "TYPE-IDENTIFIER": (
        "CLASS { &id OBJECT IDENTIFIER UNIQUE, &Type } WITH SYNTAX { &Type IDENTIFIED BY &id }"
    ),
    "ABSTRACT-SYNTAX": (
        "CLASS { &id OBJECT IDENTIFIER UNIQUE, &Type,"
        " &property BIT STRING { handles-invalid-encodings(0) } DEFAULT {} }"
        " WITH SYNTAX { &Type IDENTIFIED BY &id [HAS PROPERTY &property] }"
    ),
}
_PREDEFINED: dict = {}


def predefined_classes() -> dict:
    """The X.681 useful classes, by name, as `ClassAssignment`s (read once)."""
    if not _PREDEFINED:
        text = (
            "X681 DEFINITIONS ::= BEGIN\n"
            + "".join(f"{name} ::= {body}\n" for name, body in PREDEFINED_CLASS_DEFINITIONS.items())
            + "END\n"
        )
        module = Parser(text, "<X.681 Annex A, Annex B>", _bootstrap=True).parse_module()
        _PREDEFINED.update((a.name, a) for a in module.assignments)
    return dict(_PREDEFINED)


class _UnreadRelation(Asn1SyntaxError):
    """An at-notation in text that is kept and read apart from the components it names (`Parser._hold_kept`)."""


class Parser:
    def __init__(
        self, text: str, source: str = "<asn1>", _bootstrap: bool = False, earlier=frozenset()
    ):
        #: The forms of an earlier edition that this text may have (`EARLIER`).
        self.earlier = earlier_readings(earlier)
        # X.680 reserves the useful classes' names (12.38); as references to their X.681
        # definitions they are objectclassreferences, read like any other.
        self.tokens = [
            Token("typereference", t.text, t.line, t.column)
            if t.kind == "reserved" and t.text in PREDEFINED_CLASS_DEFINITIONS
            else t
            for t in tokenize(text, source)
        ]
        self.index = 0
        self.source = source
        #: Where each brace of the text is closed, by the place of the token that opens it (`_closing`).
        self._closed: dict[int, int] | None = None
        #: Whether the inner type constraint being read holds a general constraint (`_holds_general`),
        #: and whether one that a model reads (`_holds_read`).
        self._general = False
        self._read = False
        #: Whether a name is one of a parameterized assignment, for an object in the syntax of its class,
        #: read where the module's assignments are known (`Lowerer._reparse`), else None: `_takes_actuals`.
        self.templates = None
        #: The text of each exception specification read (X.680 53), for the parameterized assignment
        #: it is in.
        self.exceptions: list[str] = []
        #: The SEQUENCE, SET, CHOICE, SEQUENCE OF and SET OF types the text is inside of here, the outermost
        #: first: the levels an at-notation goes up (X.682 10.10).
        self._around: list[str] = []
        #: How many of those are around notation that the lowering reads apart from them, and what it is
        #: (`_apart`).
        self._beyond: tuple[int, str] = (0, "")
        self._bootstrap = _bootstrap
        self._new_module()

    def _new_module(self) -> None:
        """What one module's text has said so far, empty again: a module of a file is read as it
        is alone, not against a namesake class, or a namesake type, that a module before it in the
        file defines."""
        #: The names assigned a class so far, and those of the useful classes.
        self.classes_seen: set[str] = (
            set() if self._bootstrap else set(PREDEFINED_CLASS_DEFINITIONS)
        )
        #: The symbols this module imports: `POLICY ::= ATTRIBUTE` names an imported class.
        self.imported_symbols: set[str] = set()
        #: Type names assigned so far: `v Count ::= 7` is a value of the type `Count`, never an
        #: object of a class `Count`, and the spelling cannot say so when the name is all
        #: capitals (`x C ::= red`), so a type already seen settles it (`_names_a_class`).
        self.types_seen: set[str] = set()
        #: The encoding reference of a `[...]` that names none (X.680 13.5).
        self.default_reference = "TAG"
        #: The encoding instructions passed over (`ast.ModuleNode.ignored`), by the token each begins with: what is
        #: read in one way and then in another passes over them again.
        self.ignored: dict[int, tuple[int, str]] = {}
        #: Whether the module's extension additions so far are all brackets with a version number, or
        #: none of them is (X.680 25.16); None before the first.
        self.versioned: bool | None = None

    # --- token plumbing ---------------------------------------------------------------

    @property
    def current(self) -> Token:
        return self.tokens[self.index]

    def peek(self, offset: int = 0) -> Token:
        return self.tokens[min(self.index + offset, len(self.tokens) - 1)]

    def error(self, message: str, token: Token | None = None) -> Asn1SyntaxError:
        tok = token or self.current
        return Asn1SyntaxError(message, tok.line, tok.column, self.source)

    def at(self, kind: str, text: str | None = None, offset: int = 0) -> bool:
        tok = self.peek(offset)
        return tok.kind == kind and (text is None or tok.text == text)

    def at_punct(self, text: str, offset: int = 0) -> bool:
        return self.at("punct", text, offset)

    def at_word(self, text: str, offset: int = 0) -> bool:
        return self.at("reserved", text, offset)

    def take(self) -> Token:
        tok = self.current
        if tok.kind != "end":
            self.index += 1
        return tok

    def accept(self, kind: str, text: str | None = None) -> Token | None:
        if self.at(kind, text):
            return self.take()
        return None

    def expect(self, kind: str, text: str | None = None) -> Token:
        if not self.at(kind, text):
            want = f"{text!a}" if text else kind
            raise self.error(f"expected {want}, found {self.current.text!a}")
        return self.take()

    def expect_punct(self, text: str) -> Token:
        return self.expect("punct", text)

    # --- clause 13: module definition -------------------------------------------------

    def _module_reference(self) -> Token:
        """A module's name, spelled as a type reference is (X.680 12.5), so no reserved word: the useful
        classes' names are read as references everywhere else."""
        if self.current.text in PREDEFINED_CLASS_DEFINITIONS:
            raise self.error(f"expected typereference, found {self.current.text!a}")
        return self.expect("typereference")

    def parse_module(self) -> ast.ModuleNode:
        self._new_module()
        name = self._module_reference().text
        oid, iri = self._definitive_identification()
        self.expect("reserved", "DEFINITIONS")
        if self.at("typereference") and self.at_word("INSTRUCTIONS", 1):
            self.default_reference = self._encoding_reference()
            self.take()

        tag_default = "EXPLICIT"
        for keyword in ("EXPLICIT", "IMPLICIT", "AUTOMATIC"):
            if self.at_word(keyword):
                self.take()
                self.expect("reserved", "TAGS")
                tag_default = keyword
                break

        extensibility = False
        if self.at_word("EXTENSIBILITY"):
            self.take()
            self.expect("reserved", "IMPLIED")
            extensibility = True

        self.expect_punct("::=")
        self.expect("reserved", "BEGIN")

        exports, templates, imports = self.parse_module_body_header(name)
        module = ast.ModuleNode(
            name=name,
            oid=oid,
            tag_default=tag_default,
            extensibility_implied=extensibility,
            imports=imports or (),
            exports=exports,
            iri=iri,
            exported_templates=templates,
        )
        body = self.index
        assigned: set[str] = set()
        while not (self.at_word("END") or self.at_word("ENCODING-CONTROL")):
            tok = self.current
            if tok.kind == "end":
                raise self.error("module is missing its END (X.680 13.1)")
            assignment = self.parse_assignment()
            if assignment.name in assigned:  # which of the two a reference means, nothing says
                raise self.error(f"{assignment.name} is assigned twice in this module", tok)
            assigned.add(assignment.name)
            made = getattr(assignment, "body", assignment)
            if isinstance(made, ast.TypeAssignment) and not self._may_name_a_class(made.type):
                self.types_seen.add(assignment.name)
            module.assignments.append(assignment)
        module.externals = self._external_references(self.tokens[body : self.index], name, imports)
        module.instructions = self._encoding_control_sections(imports or ())
        self.expect("reserved", "END")
        module.ignored = tuple(said for _, said in sorted(self.ignored.items()))
        return module

    def _definitive_identification(self) -> tuple[ast.OidValue | None, str | None]:
        """X.680 13.1's DefinitiveIdentification: the module's own object identifier, written in
        numbers and X.660's names and with no defined value (13.8), and the IRIValue that may follow
        it."""
        opening = self.current
        if not self.at_punct("{"):
            return None, None
        oid = self._module_identifier()
        for arc in oid.arcs:
            if not isinstance(arc.number, int | None) or arc.number is None and "." in arc.name:
                raise self.error(
                    "a module's own object identifier holds no defined value (X.680 13.8)", opening
                )
        if not self.at("cstring"):
            return oid, None
        label = self.take()
        problem = iri_violation(Universal.OID_IRI, label.text)
        if problem:
            raise self.error(problem, label)
        return oid, label.text

    def _module_identifier(self) -> ast.OidValue:
        """The object identifier that names a module, its own or the one IMPORTS takes from."""
        opening = self.current
        oid = self.parse_oid_value()
        if not oid.arcs:
            raise self.error(
                "an object identifier value has at least one component (X.680 32.3)", opening
            )
        return oid

    # --- encoding references (X.680 13.5, 31.3, 54) ------------------------------------------

    def _encoding_reference(self) -> str:
        """An encodingreference: a typereference with no lower-case letter (X.680 12.25)."""
        token = self.expect("typereference")
        if any(c.islower() for c in token.text):
            raise self.error(
                f"{token.text} is no encoding reference, which has no lower-case letter "
                f"(X.680 12.25)",
                token,
            )
        return token.text

    def _ignore_instructions(self, reference: str, start: int, ends: tuple[str, ...]) -> None:
        """Pass over the encoding instructions of `reference`, which token `start` begins, to the first item of
        `ends`. PER's are refused by name. XER's say nothing to BASIC-XER and CXER (X.693 8, 9), nor
        does a reference that X.680 Annex E does not list to any encoding rule known here: a tool warns
        about it and ignores what it governs (31.3.2 NOTE 2, 54.4 NOTE 1)."""
        at = self.tokens[start]
        standard = _REFUSED_INSTRUCTIONS.get(reference)
        if standard:
            raise self.error(
                f"{reference} encoding instructions ({standard}) are not supported", at
            )
        while not (self.current.kind in ("punct", "reserved") and self.current.text in ends):
            stray = ends == ("]",) and any(map(self.at_punct, ("[", "[[", "]]")))
            if self.current.kind == "end" or stray:
                raise self.error(
                    f"the {reference} encoding instruction that begins here has no end", at
                )
            self.take()
        self.ignored[start] = at.line, reference

    def _jer_instruction(self) -> ast.JerInstruction:
        """X.697 9.1's EncodingInstruction, from its keyword to the `]` after it."""
        negated = self.accept("typereference", "NOT") is not None
        word = self.current
        if word.kind not in ("typereference", "reserved") or word.text not in _JER_INSTRUCTIONS:
            raise self.error(
                f"expected a JER encoding instruction (X.697 9.1), found {word.text!a}"
            )
        self.take()
        changes: list[tuple[str | None, object]] = []
        # A negated one is its keyword alone (16.1.2, 18.1.2).
        if word.text == "NAME" and not negated:
            self.expect("typereference", "AS")
            changes.append((None, self._jer_name()))
        elif word.text == "TEXT" and not negated:
            changed: set[str] = set()
            while not changes or self.accept("punct", ","):
                at = self.current
                identifier = (self.accept("reserved", "ALL") or self.expect("identifier")).text
                self.expect("typereference", "AS")
                new = self._jer_name()
                if identifier in changed:
                    raise self.error(f"a TEXT changes {identifier} twice (X.697 18.2.2)", at)
                if identifier == "ALL" and not isinstance(new, str):
                    raise self.error("a TEXT changes ALL by a keyword (X.697 18.2.2)", at)
                changed.add(identifier)
                changes.append((identifier, new))
        self.expect_punct("]")
        return ast.JerInstruction(word.text, negated, tuple(changes))

    def _jer_name(self):
        """What a NAME or a TEXT has after AS (X.697 16.1.1, 18.1.1): a keyword, as the word it is, or a character
        string's value, which may be a reference to one (9.5)."""
        found = self.current
        if self.at("typereference") and found.text in _JER_KEYWORDS:
            return self.take().text
        if not (
            found.kind in ("cstring", "identifier") or self.at_punct("{") or self._external_value()
        ):
            raise self.error(
                f"expected a keyword of X.697 16.1.1 or a character string, found {found.text!a}"
            )
        return self.parse_value()

    def _jer_section(self, imports) -> tuple[ast.TargetedInstruction, ...]:
        """X.697 11.1: what a JER encoding control section gives the types of its module, one item or more."""
        items: list[ast.TargetedInstruction] = []
        while not items or self.at_punct("["):
            self.expect_punct("[")
            instruction = self._jer_instruction()
            targets = [self._jer_target(imports)]
            while self.accept("punct", ","):
                targets.append(self._jer_target(imports))
            items.append(ast.TargetedInstruction(instruction, tuple(targets)))
        return tuple(items)

    def _jer_target(self, imports) -> str:
        """X.697 12.1.4's Targets: ALL, the types of the module's own type assignments; a built-in type, wherever it
        stands; or ALL IMPORTS FROM a module that IMPORTS names (12.4.2)."""
        if self.accept("reserved", "ALL"):
            if not self.accept("reserved", "IMPORTS"):
                return "ALL"
            self.expect("reserved", "FROM")
            module = self._module_reference()
            if all(module.text != group.module for group in imports):
                raise self.error(
                    f"ALL IMPORTS FROM {module.text}, and the module takes nothing from "
                    f"{module.text} in its IMPORTS (X.697 12.4.2)",
                    module,
                )
            return f"ALL IMPORTS FROM {module.text}"
        for words in _JER_BUILT_IN:
            if all(self.at_word(word, offset) for offset, word in enumerate(words)):
                self.index += len(words)
                return " ".join(words)
        raise self.error(
            f"expected ALL or one of CHOICE, ENUMERATED, OCTET STRING, SEQUENCE and SET OF (X.697 12.1.4), "
            f"found {self.current.text!a}"
        )

    def _encoding_control_sections(self, imports) -> tuple[ast.TargetedInstruction, ...]:
        """X.680 54.1: after the assignments, the encoding instructions the module gives its types,
        one section for each encoding reference; JER's are what is returned."""
        read: set[str] = set()
        instructions: tuple[ast.TargetedInstruction, ...] = ()
        while self.at_word("ENCODING-CONTROL"):
            start = self.index
            self.take()
            reference = self._encoding_reference()
            if reference == "TAG" or reference in read:
                raise self.error(
                    f"{reference} has "
                    + ("no" if reference == "TAG" else "one")
                    + " encoding control section (X.680 54.2, 54.3)",
                    self.tokens[start],
                )
            read.add(reference)
            if reference == "JER":
                instructions = self._jer_section(imports)
            else:
                self._ignore_instructions(reference, start, ("END", "ENCODING-CONTROL"))
        return instructions

    def parse_module_body_header(self, name: str):
        """EXPORTS, None where the module exports everything (X.680 13.14), the names it writes with
        braces, and IMPORTS, None where it has no such clause, which `IMPORTS;` is not (13.16 NOTE 2,
        13.17)."""
        exports: tuple[str, ...] | None = None
        templates: tuple[str, ...] = ()
        imports: list[ast.SymbolsFromModule] | None = None
        if self.at_word("EXPORTS"):
            self.take()
            if self.at_word("ALL"):
                self.take()
            else:
                exports, templates = ((), ()) if self.at_punct(";") else self.parse_symbol_list()
            self.expect_punct(";")
        if self.at_word("IMPORTS"):
            self.take()
            imports = []
            taken_from = {name}
            while not self.at_punct(";"):
                symbols, braced = self.parse_symbol_list()
                self.imported_symbols.update(symbols)
                self.expect("reserved", "FROM")
                at = self._module_reference()
                module_name = at.text
                if module_name in taken_from:
                    raise self.error(
                        f"IMPORTS lists symbols of {module_name} "
                        + ("itself" if module_name == name else "twice")
                        + " (X.680 13.16 e)",
                        at,
                    )
                taken_from.add(module_name)
                oid, defined = None, None
                if self.at_punct("{"):
                    oid = self._module_identifier()
                elif self._external_value() or not (
                    self.current.kind != "identifier"
                    or self.at_punct(",", 1)
                    or self.at_word("FROM", 1)
                    or (self.at_punct("{", 1) and self.at_punct("}", 2))
                ):
                    # X.680 13.1's AssignedIdentifier as a DefinedValue. An identifier
                    # after the module reference is the next list's first symbol only when a
                    # comma, FROM or `{}` follows it; anything else makes it this module's value.
                    defined = self._instance_or_name()
                selection = None
                if self.at_word("WITH") and self.peek(1).text in ("SUCCESSORS", "DESCENDANTS"):
                    self.take()
                    selection = self.take().text
                    if oid is None and defined is None:
                        raise self.error(
                            f"WITH {selection} selects by the object identifier of {module_name}, "
                            f"and none is given (X.680 13.16 f)",
                            at,
                        )
                imports.append(
                    ast.SymbolsFromModule(symbols, module_name, oid, defined, selection, braced)
                )
            self.expect_punct(";")
        return exports, templates, None if imports is None else tuple(imports)

    def parse_symbol_list(self) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """X.680 13.1's SymbolList: one Symbol, or more with a comma between each two; and those written
        `Name {}`, as only what a parameterized assignment defines may be (X.683 9.1)."""
        symbols: list[str] = []
        templates: list[str] = []
        while True:
            token = self.current
            if token.kind not in ("typereference", "identifier") and not (
                token.kind == "reserved" and token.text in UNIVERSAL_RESTATABLE
            ):
                raise self.error(f"expected a symbol, found {token.text!a}")
            symbols.append(self.take().text)
            if self.at_punct("{") and self.at_punct("}", 1):
                self.take()
                self.take()
                templates.append(symbols[-1])
            if not self.accept("punct", ","):
                return tuple(symbols), tuple(templates)

    def _external_references(self, body: list[Token], name: str, imports) -> tuple[str, ...]:
        """X.680 14.6, 14.7, 13.16 c: what the module's `body` writes as `Module.name` names another
        module, and, where the module has an IMPORTS clause, a symbol that clause lists from there.
        Where it has none, the modules named, each once (13.17)."""
        listed = None if imports is None else {item.module: item.symbols for item in imports}
        named = []
        for module, dot, symbol in zip(body, body[1:], body[2:]):
            if (
                module.kind != "typereference"
                or (dot.kind, dot.text) != ("punct", ".")
                or symbol.kind not in ("typereference", "identifier")
            ):
                continue
            if module.text == name:
                problem = "names this module, and an external reference names another (X.680 14.6)"
            elif listed is not None and symbol.text not in listed.get(module.text, ()):
                problem = (
                    f"refers to what IMPORTS does not list from {module.text} (X.680 13.16 c, 14.7)"
                )
            else:
                named.append(module.text)
                continue
            raise self.error(f"{module.text}.{symbol.text} {problem}", module)
        return tuple(dict.fromkeys(named)) if imports is None else ()

    def parse_assignment(self):
        tok = self.current
        if tok.kind == "reserved" and tok.text in UNIVERSAL_RESTATABLE and self.at_punct("::=", 1):
            return self._universal_restatement()
        if tok.kind not in ("typereference", "identifier") or (
            tok.text in PREDEFINED_CLASS_DEFINITIONS and not self._bootstrap  # reserved (12.38)
        ):
            raise self.error(f"expected an assignment, found {tok.text!a}")
        name = self.take().text
        # X.683 §8.2: a parameterized assignment is an ordinary one with a ParameterList after
        # the initial reference (`Set {P} CLASS ::= {...}` puts it BETWEEN two references).
        save, excepted = self.index, len(self.exceptions)
        params, governors = self._parameter_list()
        if params is None:
            self.index = save
            return self.parse_assignment_body(name)
        with self._hiding(params):
            body = self.parse_assignment_body(name)
        exceptions = tuple(self.exceptions[excepted:])
        return ast.ParameterizedAssignment(name, params, body, governors, exceptions)

    @contextlib.contextmanager
    def _hiding(self, dummies: tuple[str, ...]):
        """While the rest of a parameterized assignment is read: its `dummies` hide what else has their
        names (X.683 8.4), so what this module has said of those says nothing here."""
        known = (self.types_seen, self.classes_seen, self.imported_symbols)
        hidden = [names & set(dummies) for names in known]
        for names, those in zip(known, hidden):
            names -= those
        try:
            yield
        finally:
            for names, those in zip(known, hidden):
                names |= those

    def _names_a_class(self, name: str) -> bool:
        """X.681 §7.1: an objectclassreference has no lower-case letter. A class seen so far is
        a class and a type seen so far a type, whatever the spelling; an unseen name with a
        lower-case letter is a TYPE. That makes `Name Type ::= {...}` a value set rather than an
        object set, and `v Type ::= 7` a value rather than an object."""
        if name in self.classes_seen:
            return True
        if name in self.types_seen or name == "ANY":
            return False  # ANY: X.208's open type, which X.680 no longer reserves (a typereference)
        return not any(c.islower() for c in name)

    def _may_name_a_class(self, node) -> bool:
        """Whether `node`, read as a type, is a reference spelled as a class's is and not known to be a
        type's, with actual parameters or without: what is assigned it is a class or a type by what it
        turns out to name, further on or in another module (`Lowerer.settle`)."""
        return (
            isinstance(node, (ast.TypeRef, ast.ParameterizedRef))
            and not any(c.islower() for c in node.name)
            and (node.module is not None or node.name not in self.types_seen)
        )

    def _universal_restatement(self) -> ast.TypeAssignment:
        """`UniversalString ::= [UNIVERSAL 28] IMPLICIT OCTET STRING`: a 1988 module (RFC 5280's
        PKIX1Explicit88) stating a character string type X.680 defines, for compilers older
        than the type. X.680 reserves the name (12.38), so this is read only when it says what
        X.690 8.23.3 already does -- the universal tag over OCTET STRING -- and is kept, as the
        module wrote it. A restatement that says anything else is refused."""
        token = self.take()
        self.expect_punct("::=")
        body = self.parse_type()
        number = UNIVERSAL_RESTATABLE[token.text]
        if not (
            isinstance(body, ast.Tagged)
            and body.tag_class == "UNIVERSAL"
            and body.number == number
            and body.mode == "IMPLICIT"
            and isinstance(body.inner, ast.Builtin)
            and body.inner.name == "OCTET STRING"
        ):
            raise self.error(
                f"{token.text} is X.680's own type; a module may restate it only as "
                f"[UNIVERSAL {number}] IMPLICIT OCTET STRING (X.690 8.23.3)",
                token,
            )
        return ast.TypeAssignment(token.text, body)

    def _class_alias_ahead(self, name: str) -> bool:
        """`NAME ::= OTHER` where both are objectclassreferences (X.681 7.1: no lower-case
        letter) and OTHER is a class: one seen so far, a useful class, or an imported name
        with no lower-case letter. An unseen local name stays a type, as `_names_a_class`
        would not decide for a forward reference that might be one."""
        target = self.current
        if any(c.islower() for c in name) or target.kind != "typereference":
            return False
        if any(c.islower() for c in target.text) or target.text in self.types_seen:
            return False
        if self.at_punct(".", 1) or self.at_punct("{", 1) or self.at_punct("(", 1):
            return False  # a field of the class, a parameterized class, a constraint
        return target.text in self.classes_seen or target.text in self.imported_symbols

    def _class_alias(self, name: str) -> ast.ClassAssignment:
        alias = self.take().text
        if alias in self.classes_seen:  # and not only imported, when it may be a type's name
            self.classes_seen.add(name)
        return ast.ClassAssignment(name, alias=alias)

    def _starts_no_object(self, offset: int) -> bool:
        """Whether the token at `offset` begins a value no information object can be. An object is
        braced, or a reference, perhaps to another module's or from another object's field (X.681
        11.3, 15): not a literal, not `identifier : Value`, and not the `Type : Value` of an open
        type."""
        tok = self.peek(offset)
        if tok.kind == "identifier":
            return self.at_punct(":", offset + 1) or self.at_punct("<", offset + 1)
        if tok.kind == "typereference":
            return not (self.at_punct(".", offset + 1) and self.at("identifier", offset=offset + 2))
        return tok.kind != "punct" or tok.text in ("-", "[")

    def _value_set(self):
        """X.680 §16.7 `ValueSet ::= "{" ElementSetSpecs "}"`, as a constraint."""
        self.expect_punct("{")
        spec = self._element_set_specs()
        self.expect_punct("}")
        return spec

    def parse_assignment_body(self, name: str):
        """What `name`, already consumed with its ParameterList if it has one, is assigned."""
        a_value = name[:1].islower()
        # X.681 §11.1/§12.1: an information object or object set is `<name> CLASSNAME ::=
        # { ... }` -- TWO references before the assignment, where a type assignment has
        # one. That two-token lookahead is the whole discriminator. The second may name its
        # module (`Module.CLASSNAME`), of which only the spelling says what it is.
        external = self.at_punct(".", 1) and self.at("typereference", offset=2)
        after = 3 if external else 1
        if (
            self.at("typereference")
            and self.at_punct("::=", after)
            and (
                not any(c.islower() for c in self.peek(2).text)
                if external
                else self._names_a_class(self.current.text)
            )
            and not (a_value and self._starts_no_object(after + 1))
        ):
            return self.parse_object_or_set(name)
        if a_value:
            value_type = self.parse_type()
            self.expect_punct("::=")
            return ast.ValueAssignment(name, value_type, self.parse_value())
        if not self.at_punct("::="):
            # X.680 §15.6 ValueSetTypeAssignment `Name Type ::= { ElementSetSpecs }`: a
            # type whose values are the set. It is a constrained type, and lowered as one.
            value_type = self.parse_type()
            self.expect_punct("::=")
            held = ast.Constrained(value_type, (self._value_set(),))
            return ast.TypeAssignment(name, held, value_set=True)
        self.take()
        if self.at_word("CLASS"):
            self.classes_seen.add(name)
            return self.parse_class(name)
        if self._class_alias_ahead(name):
            return self._class_alias(name)
        return ast.TypeAssignment(name, self.parse_type())

    def _parameter_list(self):
        """X.683 §8.3 `{ [Governor ":"] DummyReference , ... }`, or (None, ()).

        Returns (None, ()) without consuming when the braces are NOT a parameter list --
        `Name {1 2 3}` is a value assignment's braced value and `Name {a(1)}` an
        enumeration, so the shape has to be checked rather than assumed from the brace.
        """
        save = self.index
        if not self.at_punct("{"):
            return None, ()
        self.take()
        params: list[str] = []
        governors: list[object] = []
        while True:
            governor = None
            if not (self.at_punct(",", 1) or self.at_punct("}", 1)):
                # A Governor precedes the ":" (§8.3). Parse it as a type and require the
                # colon; anything else means these braces were never a parameter list.
                try:
                    governor = self.parse_type()
                except Asn1SyntaxError:
                    self.index = save
                    return None, ()
                if not self.at_punct(":"):
                    self.index = save
                    return None, ()
                self.take()
            if (
                self.current.kind not in ("typereference", "identifier")
                or self.current.text in PREDEFINED_CLASS_DEFINITIONS  # reserved (X.680 12.38)
            ):
                self.index = save
                return None, ()
            params.append(self.take().text)
            governors.append(governor)
            if not self.accept("punct", ","):
                break
        if not self.at_punct("}"):
            self.index = save
            return None, ()
        self.take()
        # A ParameterList is followed by the rest of the assignment; if what follows cannot
        # begin one, the braces were something else entirely.
        if not (
            self.at_punct("::=")
            or self.at("typereference")
            or self.at("reserved")
            or self.at("identifier")
        ):
            self.index = save
            return None, ()
        return tuple(params), tuple(governors)

    # --- X.681: information object classes, objects, and object sets ------------------

    def parse_class(self, name: str) -> ast.ClassAssignment:
        """X.681 9.3's ObjectClassDefn, `CLASS { FieldSpec, ... }`, and the WITH SYNTAX clause.

        The syntax is how an object of the class is written (10), and no choice: 11.4 makes every
        object of a class that has one use it. So the list is kept whole, and an object is read
        back into its settings by it (`object_settings`)."""
        self.expect("reserved", "CLASS")
        self.expect_punct("{")
        fields = [self._field_spec()]
        while self.accept("punct", ","):
            fields.append(self._field_spec())
        self.expect_punct("}")
        syntax: tuple[str, ...] = ()
        if self.accept("reserved", "WITH"):
            self.expect("reserved", "SYNTAX")
            syntax = self._syntax_list()
        return ast.ClassAssignment(name, tuple(fields), syntax)

    def _field_spec(self) -> ast.ClassField:
        """One of X.681 9.4's seven FieldSpecs. The letter after `&` and what follows the name say which:
        nothing, a type field; another field, a value (set) field of the type that one holds (9.8,
        9.10); a class, an object (set) field; and a type, a value (set) field of that type."""
        token = self.expect("fieldreference")
        name = token.text
        if len(name) < 2:
            raise self.error("a field reference needs a name after '&'", token)
        a_set = name[1].isupper()
        declared = governor = type_field = None
        unique = False
        if (
            self.at_punct(",")
            or self.at_punct("}")
            or self.at_word("UNIQUE")
            or self.at_word("OPTIONAL")
            or self.at_word("DEFAULT")
        ):
            if not a_set:
                raise self.error(f"the value field {name} has no type (X.681 9.6)", token)
            kind = "type"
        elif self.current.kind == "fieldreference":
            type_field = self.take().text
            while self.accept("punct", "."):
                type_field += "." + self.expect("fieldreference").text
            kind = "value-set" if a_set else "value"
        elif self._class_ahead():
            governor = self._class_reference()
            kind = "object-set" if a_set else "object"
        else:
            declared = self.parse_type()
            kind = "value-set" if a_set else "value"
            unique = not a_set and bool(self.accept("reserved", "UNIQUE"))
        if self.at_word("UNIQUE"):
            raise self.error("UNIQUE is said of a value field with a type of its own (X.681 9.6)")
        optional = bool(self.accept("reserved", "OPTIONAL"))
        default = None
        has_default = not optional and self.at_word("DEFAULT")
        if has_default:
            if unique:
                raise self.error(f"{name} is UNIQUE, and such a field has no DEFAULT (X.681 9.6)")
            self.take()
            start = self.index
            try:
                default = self._setting(kind)
                if not (self.at_punct(",") or self.at_punct("}")):
                    raise self.error(f"expected '}}', found {self.current.text!a}")
            except Asn1SyntaxError as problem:
                if governor is None or governor in self.classes_seen:
                    raise
                # A type named in capitals, as in `parse_object_or_set`, and a value (set) of it.
                self.index = start
                kind = "value-set" if a_set else "value"
                declared, governor = ast.type_called(governor), None
                try:
                    default = self._setting(kind)
                except Asn1SyntaxError:
                    raise problem from None
        return ast.ClassField(
            name,
            declared,
            optional,
            unique,
            kind,
            governor,
            type_field,
            default,
            has_default,
        )

    def _class_ahead(self) -> bool:
        """Whether a class's name comes next, `CLASS` or `Module.CLASS`, and stands alone: `CLASS.&Type`
        is a type, and so is a name with braces or a constraint after it."""
        if not self.at("typereference"):
            return False
        name = self.current.text
        if self.at_punct(".", 1) and self.at("typereference", offset=2):
            end, a_class = 3, not any(c.islower() for c in self.peek(2).text)
        else:
            end, a_class = 1, self._names_a_class(name)
        if self.at_word("UNIQUE", end) and (end == 3 or name not in self.classes_seen):
            return False  # it is a type's name: the one kind of field that can be UNIQUE has a type
        return a_class and not any(self.at_punct(mark, end) for mark in ".{(")

    def _class_reference(self) -> str:
        """X.681 9.2's DefinedObjectClass, `CLASS` or `Module.CLASS`."""
        name = self.expect("typereference").text
        if self.at_punct(".") and self.at("typereference", offset=1):
            self.take()
            name = f"{name}.{self.take().text}"
        return name

    def _syntax_list(self) -> tuple[str, ...]:
        """X.681 10.5's SyntaxList: words, commas, field names and the brackets of its optional
        groups, in the order written. `[[` and `]]` are two brackets each here (10.5 NOTE 2)."""
        opening = self.expect_punct("{")
        items: list[str] = []
        held = [0]  # how many items each open list has so far, the innermost last
        while not self.at_punct("}"):
            token = self.current
            if token.kind == "punct" and token.text in ("[", "[[", "]", "]]"):
                for mark in token.text:
                    items.append(mark)
                    if mark == "[":
                        held[-1] += 1
                        held.append(0)
                        continue
                    if len(held) == 1:
                        raise self.error(
                            "the WITH SYNTAX list's optional groups do not balance (X.681 10.5)"
                        )
                    if not held.pop():
                        raise self.error("an optional group of a WITH SYNTAX is empty (X.681 10.5)")
            else:
                self._hold_syntax_item(token)
                items.append(token.text)
                held[-1] += 1
            self.take()
        if len(held) > 1:
            raise self.error("the WITH SYNTAX list's optional groups do not balance (X.681 10.5)")
        if not items:
            raise self.error("a WITH SYNTAX list is empty (X.681 10.5)", opening)
        self.take()
        return tuple(items)

    def _hold_syntax_item(self, token: Token) -> None:
        """Refuse a token that is no field name, comma or word a syntax can have (X.681 7.9, 10.6,
        10.7)."""
        if token.kind == "fieldreference" or (token.kind == "punct" and token.text == ","):
            return
        if token.kind not in ("typereference", "reserved"):
            raise self.error(
                f"a WITH SYNTAX has words, commas and field names, and {token.text!a} is none "
                f"(X.681 10.5)",
                token,
            )
        if not all(c.isupper() or c == "-" for c in token.text):
            raise self.error(
                f"{token.text} is no word of a WITH SYNTAX: one has capital letters and hyphens "
                f"only (X.681 7.9)",
                token,
            )
        if token.text in NO_LITERAL:
            raise self.error(f"{token.text} cannot be a word of a WITH SYNTAX (X.681 10.6)", token)

    def _setting(self, kind: str):
        """X.681 11.7's Setting for a field of `kind`, which decides how it is read."""
        if kind == "type":
            return self.parse_type()
        if kind == "value":
            return self.parse_value()
        if kind == "value-set":
            return self._value_set()
        return self._object() if kind == "object" else self._object_set()

    def parse_object_or_set(self, name: str):
        """An information object (X.681 11.1), or for a capital `name` an object set (12.1). An object in
        braces is kept as its text: what it says, only the syntax of its class tells, and that class
        may be defined further on, or in another module."""
        object_class = self._class_reference()
        self.expect_punct("::=")
        start = self.index
        if not name[0].isupper():
            held = self._object()
            if not self.at_punct(":") or object_class in self.classes_seen:
                return ast.ObjectAssignment(name, object_class, held)
            # `object.&Type : Value`: a value, of an open type named in capitals (X.681 14.6).
            self.index = start
            return ast.ValueAssignment(name, ast.type_called(object_class), self.parse_value())
        try:
            return ast.ObjectSetAssignment(name, object_class, self._object_set())
        except Asn1SyntaxError as problem:
            # A type named in capitals that this module assigns further on, or imports: a value set
            # of it (X.680 16.6). A class seen so far is a class, and the braces are then wrong.
            if object_class in self.classes_seen:
                raise
            self.index = start
            try:
                values = self._value_set()
            except Asn1SyntaxError:
                raise problem from None
        held = ast.Constrained(ast.type_called(object_class), (values,))
        return ast.TypeAssignment(name, held, value_set=True)

    def _braced(self) -> ast.BracedActual:
        start = self.index
        self._skip_braces()
        self._hold_kept(start, "braces")
        return ast.BracedActual(self._raw_span(start, self.index))

    def _object(self):
        """X.681 11.3's Object: one written in braces, a reference, one taken from another object or a
        parameterized one."""
        if self.at_punct("{"):
            return self._braced()
        if self.current.kind == "identifier" or self._external_value():
            return self._referenced_objects()
        raise self.error(f"expected an information object, found {self.current.text!a}")

    def _object_set(self) -> ast.ObjectSetSpec:
        """X.681 12.3's ObjectSet: `{ Root }`, `{ Root, ..., Additional }` and the forms between."""
        self.expect_punct("{")
        if self.at_punct("}"):
            raise self.error("an object set has an object, or `...` (X.681 12.3)")
        root = additions = None
        extensible = bool(self.accept("punct", "..."))
        if not extensible:
            root = self._object_unions()
            if self.accept("punct", ","):
                self.expect_punct("...")
                extensible = True
        if extensible and self.accept("punct", ","):
            additions = self._object_unions()
        self.expect_punct("}")
        return ast.ObjectSetSpec(root, extensible, additions)

    def _object_unions(self):
        """X.680 50.1's set arithmetic over objects (X.681 12.3): unions, of intersections, of
        elements with an exclusion each."""
        parts = [self._object_intersections()]
        while self.at_punct("|") or self.at_word("UNION"):
            self.take()
            parts.append(self._object_intersections())
        return parts[0] if len(parts) == 1 else ast.SetOperation("|", tuple(parts))

    def _object_intersections(self):
        parts = [self._object_exclusion()]
        while self.at_punct("^") or self.at_word("INTERSECTION"):
            self.take()
            parts.append(self._object_exclusion())
        return parts[0] if len(parts) == 1 else ast.SetOperation("^", tuple(parts))

    def _object_exclusion(self):
        base = self._object_element()
        if not self.accept("reserved", "EXCEPT"):
            return base
        return ast.SetOperation("EXCEPT", (base, self._object_element()))

    def _object_element(self):
        """X.681 12.10's ObjectSetElements, or an ElementSetSpec in parentheses."""
        if self.accept("punct", "("):
            held = self._object_unions()
            self.expect_punct(")")
            return held
        if self.at_punct("{"):
            return self._braced()
        if self.current.kind in ("identifier", "typereference"):
            return self._referenced_objects()
        if self.at_word("ALL"):
            raise self.error("ALL EXCEPT is of values, not of objects (X.680 50.3)")
        raise self.error(
            "an object set element must be an object, a reference or '...' (X.681 12.3)"
        )

    def _object_reference(self) -> str:
        """A DefinedObject or DefinedObjectSet (X.681 11.3, 12.3): a reference, or X.680 14.6's external
        reference `modulereference.reference`, kept as `"Module.Name"` -- no ASN.1 reference contains
        a dot, so the spelling is unambiguous and the lowerer resolves it in the named module."""
        name = self.take().text
        if (
            name[:1].isupper()
            and self.at_punct(".")
            and (self.at("typereference", offset=1) or self.at("identifier", offset=1))
        ):
            self.take()
            name = f"{name}.{self.take().text}"
        return name

    def _instance_or_name(self):
        """A reference to a value, an object or an object set: its name, or with actual parameters a
        parameterized one (X.683 9.2)."""
        name = self._object_reference()
        if not (self.at_punct("{") and self._takes_actuals(name)):
            return name
        module_name, _, plain = name.rpartition(".")
        return ast.ParameterizedRef(plain, self._actual_parameter_list(), module_name or None)

    def _takes_actuals(self, name: str) -> bool:
        """Whether braces after the reference `name` are its actual parameters. Nothing else can come there,
        except in an object written in the syntax of its class, `{v {1 | 2}}` for `&v &Set`: there it is
        what `templates` says of the name."""
        return self.templates is None or self.templates(name)

    def _defined_value(self):
        """X.680 14.1's DefinedValue, by its name or with actual parameters."""
        found = self._instance_or_name()
        return ast.RefValue(found) if isinstance(found, str) else found

    def _referenced_objects(self):
        """X.681 15.1's ReferencedObjects -- an object or an object set by its reference, or a
        parameterized one -- and the FieldName after it, if there is one, which makes it information
        taken from them."""
        found = self._instance_or_name()
        fields = []
        while self.at_punct(".") and self.peek(1).kind == "fieldreference":
            self.take()
            fields.append(self.take().text)
        return ast.ObjectFieldRef(found, tuple(fields)) if fields else found

    def _fields_ahead(self) -> tuple[str, ...]:
        """The FieldName after the reference that comes next, `ref.&a.&b`, `Module.ref.&a` or
        `ref { ... }.&a`: () when there is none, and the reference is of something else."""
        at = 1
        if (
            self.at("typereference")
            and self.at_punct(".", 1)
            and self.peek(2).kind in ("typereference", "identifier")
        ):
            at = 3
        if self.at_punct("{", at):
            closed = self._closing(self.index + at)
            if closed is None:
                return ()
            at = closed + 1 - self.index
        fields = []
        while self.at_punct(".", at) and self.peek(at + 1).kind == "fieldreference":
            fields.append(self.peek(at + 1).text)
            at += 2
        return tuple(fields)

    def object_settings(self, fields: dict, syntax: list) -> tuple[ast.FieldSetting, ...]:
        """The settings of an object written in braces, whose class has `fields` (by name) and `syntax`
        (`defined_syntax.grouped`). X.681 11.4 leaves no choice: a class with a WITH SYNTAX has its
        objects in it (11.6), and any other in `{ &field Setting, ... }` (11.5)."""
        self.expect_punct("{")
        settings: list[ast.FieldSetting] = []
        if syntax:
            self._defined_syntax(fields, syntax, None, settings)
        elif not self.at_punct("}"):
            seen: set[str] = set()
            while True:
                token = self.expect("fieldreference")
                if token.text not in fields:
                    raise self.error(f"{token.text} is no field of the class (X.681 11.5)", token)
                if token.text in seen:
                    raise self.error(f"{token.text} is set twice (X.681 11.5)", token)
                seen.add(token.text)
                value = self._setting(fields[token.text].kind)
                settings.append(ast.FieldSetting(token.text, value))
                if not self.accept("punct", ","):
                    break
        self.expect_punct("}")
        return tuple(settings)

    def _defined_syntax(
        self, fields: dict, items: list, around: After | None, settings: list
    ) -> None:
        """Read what `items` of a syntax ask for, which are a group at the place `around` (X.681 11.6)."""
        for index, item in enumerate(items):
            if isinstance(item, list):
                place = After(items, index, around)
                if self._begins(fields, item, place):
                    before, token = len(settings), self.current
                    self._defined_syntax(fields, item, place, settings)
                    if len(settings) == before:
                        raise self.error(
                            f"{token.text} is written without a setting of its optional group "
                            f"(X.681 10.12 d)",
                            token,
                        )
            elif is_field(item):
                settings.append(ast.FieldSetting(item, self._setting(fields[item].kind)))
            elif self._literal() == item:
                self.take()
            else:
                raise self.error(
                    f"object does not match the WITH SYNTAX of its class: expected "
                    f"{item!a} (X.681 11.4/11.6)"
                )

    def _literal(self) -> str | None:
        """The word or the comma that comes next in an object, which a syntax can ask for (10.7)."""
        token = self.current
        if token.kind in ("typereference", "reserved") or self.at_punct(","):
            return token.text
        return None

    def _begins(self, fields: dict, group: list, place: After) -> bool:
        """X.681 10.10: whether an optional group is there, since the next item can be its first. A word
        the syntax has there is that word, and not a type's name in a setting (10.6 NOTE)."""
        begin, _ = first(group)
        word = self._literal()
        if word in begin:
            return True
        settings = any(self._starts(fields[item].kind) for item in begin if is_field(item))
        return settings and not (word and place.can_be(word))

    def _starts(self, kind: str) -> bool:
        """Whether the next item can be the first of a setting of a field of that kind: a set is in
        braces, an object in them or a reference, and a type is never in braces."""
        braced = self.at_punct("{")
        if kind in ("value-set", "object-set"):
            return braced
        if kind == "object":
            return braced or self.current.kind in ("identifier", "typereference")
        return not self.at_punct("}") and not (braced and kind == "type")

    def _parse_table_constraint(self, simple: str = ""):
        """X.682 10.3 and 10.7, when `({ObjectSet})` or `({DefinedObjectSet} {@a, @.b})` comes next; only
        the first of them where `simple` says why.

        None otherwise, with nothing read, and it is an ordinary constraint of a type: a fixed-type
        value field takes those too, whose value in braces, `({1 2 3})`, is no object set. What can
        be both is a table constraint (X.681 14.3)."""
        if not (self.at_punct("(") and self.at_punct("{", 1)):
            return None
        save = self.index
        opening = self.take()
        try:
            spec = self._object_set()
        except _UnreadRelation:  # nor is one in a value
            raise
        except Asn1SyntaxError:
            spec = None
        if spec is None or not any(self.at_punct(mark) for mark in "{!)"):
            self.index = save
            return None
        root = spec.root
        named = isinstance(root, str) and _unqualified(root)[0].isupper() and not spec.extensible
        notations = []
        if self.at_punct("{"):
            if simple:
                raise self.error(simple, opening)
            of_a_template = isinstance(root, ast.ParameterizedRef) and root.name[0].isupper()
            if (
                not (named or (of_a_template and not spec.extensible))
                or self.tokens[save + 2].kind != "typereference"
            ):
                raise self.error(
                    "a component relation constraint names one object set (X.682 10.7)",
                    self.tokens[save + 1],
                )
            self.take()
            notations.append(self._at_notation())
            while self.accept("punct", ","):
                notations.append(self._at_notation())
            self.expect_punct("}")
        self._exception_spec()
        self.expect_punct(")")
        if named:
            return ast.TableConstraintNode(root, tuple(notations))
        return ast.TableConstraintNode("", tuple(notations), spec)

    def _at_notation(self) -> str:
        """X.682 10.7's AtNotation as written: `@a.b`, or `@.a` and `@..a` with a dot for each level
        (10.10), which is what the lowering counts."""
        at = self.expect_punct("@")
        dots = ""
        while self.current.kind == "punct" and self.current.text in (".", "..", "..."):
            dots += self.take().text
        names = [self.expect("identifier").text]
        while self.accept("punct", "."):
            names.append(self.expect("identifier").text)
        written = f"@{dots}{'.'.join(names)}"
        self._hold_levels(written, len(dots), at)
        return written

    def _hold_levels(self, written: str, dots: int, at: Token) -> None:
        """X.682 10.10 of an at-notation: it is within a SEQUENCE or SET. With no dot, its first name is one
        of the outermost SEQUENCE, SET or CHOICE around it, and with one of the innermost SEQUENCE or
        SET, or of what is a level further out for each more dot. That has components, so it is no
        list (10.8), and is part of what the lowering reads with it (`_apart`)."""
        structures = [k for k, kind in enumerate(self._around) if kind in ("SEQUENCE", "SET")]
        if not structures:
            raise self.error(
                "an at-notation is for a component within a SEQUENCE or SET (X.682 10.10)", at
            )
        if dots:
            parent = structures[-1] - (dots - 1)
        else:
            parent = next(k for k, kind in enumerate(self._around) if not kind.endswith(" OF"))
        if parent < 0:
            raise self.error(
                f"{written} goes up {_levels(dots - 1)} from the innermost SEQUENCE or SET, which has "
                f"{structures[-1]} around it (X.682 10.10)",
                at,
            )
        if self._around[parent].endswith(" OF"):
            raise self.error(
                f"{written} goes up to a {self._around[parent]}, which has no component to name "
                f"(X.682 10.8)",
                at,
            )
        outside, what = self._beyond
        if parent < outside:
            raise self.error(
                f"{written} is in {what} and names a component outside of it, which this compiler "
                f"does not read (X.682 10.10)",
                at,
            )

    @contextlib.contextmanager
    def _inside(self, kind: str):
        """While the parts of a `kind` are read, one more level (X.682 10.10)."""
        self._around.append(kind)
        try:
            yield
        finally:
            self._around.pop()

    @contextlib.contextmanager
    def _apart(self, what: str):
        """While `what` is read, which the lowering reads apart from what is around it: an at-notation in it
        that points out of it would be bound to nothing there, or to another component of the same
        name, so it is refused (`_hold_levels`)."""
        before, self._beyond = self._beyond, (len(self._around), what)
        try:
            yield
        finally:
            self._beyond = before

    def _hold_kept(self, start: int, what: str) -> None:
        """The tokens from `start` on are kept as text, `what`, and read apart from what is around them,
        where an at-notation says which component it names (`_apart`)."""
        if self._around:
            for at in self.tokens[start : self.index]:
                if at.kind == "punct" and at.text == "@":
                    words = f"an at-notation in {what} is not read by this compiler (X.682 10.10)"
                    raise _UnreadRelation(words, at.line, at.column, self.source)

    def _raw_span(self, start: int, stop: int) -> str:
        """The tokens in [start, stop) as normalized text.

        Normalized rather than verbatim because the round-trip law compares ASTs: what has
        to survive is the token sequence, not the author's whitespace. Re-lexing this
        string yields the same tokens, so the law holds without the parser having to keep
        byte offsets.

        The text is read again by itself, so a prefix in it that leaves its encoding reference to the module's
        default (X.680 31.3.3) is written with it.
        """
        written: list[Token] = []
        for at in range(start, stop):
            token = self.tokens[at]
            written.append(token)
            if token.kind != "punct" or token.text != "[":
                continue
            named, colon = self.tokens[at + 1], self.tokens[min(at + 2, stop - 1)]
            reference = self.default_reference
            if named.kind == "typereference" and colon.kind == "punct" and colon.text == ":":
                reference = named.text
            elif reference != "TAG":
                written.append(Token("typereference", reference, token.line, token.column))
                written.append(Token("punct", ":", token.line, token.column))
            if reference not in ("TAG", "JER", *_REFUSED_INSTRUCTIONS):
                self.ignored[at] = token.line, reference
        return render_tokens(written)

    # --- clauses 16-31: types ---------------------------------------------------------

    def parse_type(self):
        node = self.parse_untagged_type()
        # §49: a trailing constraint restricts the value set. It changes no tag and no
        # structure -- so DER never sees it -- but OER and PER choose the encoding from
        # it, so it is attached to the node rather than dropped. A serial application of
        # constraints (§49.9) intersects: each one further restricts the last.
        of_a_class = isinstance(node, ast.InstanceOf) or (
            isinstance(node, ast.OpenTypeNode) and node.object_class is not None
        )
        held_by_a_table = of_a_class and node.table is not None
        collected = []
        while self.at_punct("(") or (
            (self.at_word("SIZE") or self.at_word("FROM")) and self.at_punct("(", 1)
        ):
            opening = self.current
            simple = _SIMPLE_ONLY if isinstance(node, ast.InstanceOf) else ""
            table = self._parse_table_constraint(simple) if of_a_class else None
            if table is not None and held_by_a_table:
                raise self.error(
                    "a second table constraint of one type is not read by this compiler (X.682 10.21)",
                    opening,
                )
            held_by_a_table = held_by_a_table or table is not None
            collected.append(self._constraint() if table is None else table)
        if collected:
            node = ast.Constrained(node, tuple(collected))
        return node

    def parse_untagged_type(self):
        if self.at_punct("["):
            return self.parse_tagged_type()
        tok = self.current

        if tok.kind == "reserved":
            if tok.text == "INSTANCE":
                return self._instance_of()
            if tok.text in _SIMPLE_BUILTINS:
                self.take()
                return ast.Builtin(tok.text)
            if tok.text == "INTEGER":
                self.take()
                return ast.Builtin("INTEGER", self.parse_named_numbers(self.parse_signed_number))
            if tok.text == "ENUMERATED":
                self.take()
                named, extensible, additions = self.parse_enumerations()
                return ast.Builtin("ENUMERATED", named, extensible, additions)
            if tok.text == "BIT":
                self.take()
                self.expect("reserved", "STRING")
                return ast.Builtin("BIT STRING", self.parse_named_numbers(self.parse_number))
            if tok.text == "OCTET":
                self.take()
                self.expect("reserved", "STRING")
                return ast.Builtin("OCTET STRING")
            if tok.text == "OBJECT":
                self.take()
                self.expect("reserved", "IDENTIFIER")
                return ast.Builtin("OBJECT IDENTIFIER")
            if tok.text == "CHARACTER":
                self.take()
                self.expect("reserved", "STRING")
                return ast.Builtin("CHARACTER STRING")
            if tok.text == "EMBEDDED":
                self.take()
                self.expect("reserved", "PDV")
                return ast.Builtin("EMBEDDED PDV")
            if tok.text == "SEQUENCE":
                return self.parse_sequence()
            if tok.text == "SET":
                return self.parse_set()
            if tok.text == "CHOICE":
                return self.parse_choice()
            raise self.error(f"{tok.text!a} is a reserved word, not a type")

        if tok.kind == "identifier" and self.at_punct("<", 1):  # X.680 30 a SelectionType
            name = self.take().text
            self.take()
            return ast.SelectionType(name, self.parse_type())
        if tok.kind == "identifier" and self._fields_ahead():
            return self._field_type()

        if tok.kind == "typereference":
            # ANY / ANY DEFINED BY is withdrawn X.680:1988 notation -- the 2021 edition
            # dropped both `ANY` and `DEFINED` from the reserved words of Table 3, which
            # is why they arrive here as ordinary typereferences and are matched on TEXT.
            # RFC 5280's 1988 module still uses the spelling, and it means exactly what
            # X.681 §14 calls an open type, so accepting it is not accepting a dialect:
            # both spellings lower to the same OpenType.
            if tok.text == "ANY":
                self.take()
                governed = None
                if self.at("typereference", "DEFINED"):
                    self.take()
                    self.expect("reserved", "BY")
                    governed = self.expect("identifier").text
                return ast.OpenTypeNode(governed_by=governed)
            if self._fields_ahead():
                return self._field_type()
            module_name = None
            if self.at_punct(".", 1) and self.at("typereference", offset=2):
                # `Module.Type` -- an external type reference (§14.1)
                module_name = self.take().text
                self.take()
            name = self.take().text
            written = f"{module_name}.{name}" if module_name else name
            if self.at_punct("{") and self._takes_actuals(written):  # X.683 §9.2 ParameterizedType
                return ast.ParameterizedRef(name, self._actual_parameter_list(), module_name)
            return ast.TypeRef(name, module_name)

        raise self.error(f"expected a type, found {tok.text!a}")

    def _field_type(self):
        """`CLASS.&Field` (X.681 14.1), or a type or a value set taken from an object or an object set,
        `obj.&Type` and `Set.&id` (15.1).

        A table constraint applies to an ObjectClassFieldType alone (X.682 10.1), so it is read here
        and not among a type's constraints: `({Set}{@a})` is no ElementSetSpec, and `({Set})` would
        read as a value in braces."""
        found = self._referenced_objects()
        if isinstance(found.object, str) and _unqualified(found.object)[0].isupper():
            field = ".".join(found.fields)
            table = self._parse_table_constraint()
            return ast.OpenTypeNode(object_class=found.object, field=field, table=table)
        return found

    def _instance_of(self):
        """X.681 Annex C: `INSTANCE OF Class`, and `INSTANCE OF Class ({Set})` with the set its
        objects are of."""
        self.expect("reserved", "INSTANCE")
        self.expect("reserved", "OF")
        name = self._class_reference()
        return ast.InstanceOf(name, self._parse_table_constraint(_SIMPLE_ONLY))

    def _actual_parameter_list(self) -> tuple:
        """X.683 §9.5 `{ ActualParameter , ... }`.

        An ActualParameter may be a Type, a Value, an ObjectSet or a class reference (§9.5).
        A bare reference is kept as its NAME rather than being forced into a type node: at
        parse time there is nothing to say whether `Supported` is a type or an object set,
        and §9.6 makes that the instantiation's business, not the parser's.
        """
        self.expect_punct("{")
        actuals: list[object] = []
        while True:
            tok = self.current
            # a reference, or one of another module's values or objects (`Module.value`)
            end = 3 if self._external_value() else 1
            if tok.kind in ("typereference", "identifier") and (
                self.at_punct(",", end) or self.at_punct("}", end)
            ):
                actuals.append(self._object_reference())
            elif self.at_punct("{"):
                # A braced actual is an object, an object set, a value set or a braced value,
                # and only the dummy it binds says which (§9.6): kept as its tokens, read by
                # the lowering in the production the dummy's kind names.
                actuals.append(self._braced())
            elif self._starts_an_actual_value():
                actuals.append(self.parse_value())
            else:
                with self._apart("an actual parameter"):
                    actual = self.parse_type()
                if self.accept("punct", ":"):  # a value of an open type (X.681 14.6)
                    actual = ast.OpenTypeValue(actual, self.parse_value())
                actuals.append(actual)
            if not self.accept("punct", ","):
                break
        self.expect_punct("}")
        return tuple(actuals)

    def _starts_an_actual_value(self) -> bool:
        """At an ActualParameter that is a Value by its first tokens (X.683 9.5): a literal (`Bounded
        {64}`), `CONTAINING Value`, `identifier : Value`, a value from an object, `object.&field` (X.681
        15.1), or a value or an object with actual parameters of its own. NULL stays a type here (it
        is both); a value dummy reads the NULL type as the value."""
        tok = self.current
        if tok.kind in _LITERALS or self.at_punct("-"):
            return True
        if tok.kind == "reserved":
            return tok.text in _VALUE_WORDS
        if tok.kind == "identifier" and self.at_punct(":", 1):
            return True
        fields = self._fields_ahead()
        if not fields and self.at_punct("{", 3 if self._external_value() else 1):
            return tok.kind == "identifier" or self._external_value()
        return self._from_object_value()

    def _from_object_value(self) -> bool:
        """At `object.&field` or `object.&link.&field` with every name in it a small one: a value, or an
        object, taken from an object (X.681 15.5). One of a set, or of a field that is a set or a
        type, is no single value."""
        if not (self.current.kind == "identifier" or self._external_value()):
            return False
        fields = self._fields_ahead()
        return bool(fields) and all(name[1:2].islower() for name in fields)

    def parse_tagged_type(self):
        """X.680 31.1.5's PrefixedType: a tag, `[ EncodingReference Class ClassNumber ]` with IMPLICIT or
        EXPLICIT before the type (31.2.1), or the encoding instruction of an encoding reference that
        is not TAG (31.3.1). One that names no reference has the module's default (13.5)."""
        start = self.index
        self.expect_punct("[")
        reference = self.default_reference
        if self.at("typereference") and self.at_punct(":", 1):
            reference = self._encoding_reference()
            self.take()
        if reference == "JER":
            instruction = self._jer_instruction()
            return ast.Prefixed(instruction, self.parse_type())
        if reference != "TAG":
            self._ignore_instructions(reference, start, ("]",))
            self.take()
            return self.parse_type()
        tag_class = ""
        for keyword in ("UNIVERSAL", "APPLICATION", "PRIVATE"):
            if self.at_word(keyword):
                tag_class = self.take().text
                break
        number = self._defined_number(self.parse_number)
        self.expect_punct("]")
        mode = None
        if self.at_word("IMPLICIT") or self.at_word("EXPLICIT"):
            mode = self.take().text
        return ast.Tagged(tag_class, number, self.parse_type(), mode)

    def parse_sequence(self):
        self.expect("reserved", "SEQUENCE")
        if self.at_word("OF") or self.at_punct("(") or self.at_word("SIZE"):
            return self._sequence_of()
        with self._inside("SEQUENCE"):
            return ast.SequenceType(self.parse_component_list())

    def _sequence_of(self):
        # `SEQUENCE SIZE (1..64) OF T` -- the constraint bounds the OCCURRENCE COUNT
        # (§51.5.2), so it belongs to the sequence-of type and not to its element.
        collected = []
        while self.at_punct("(") or self.at_word("SIZE"):
            collected.append(self._constraint())
        self.expect("reserved", "OF")
        with self._inside("SEQUENCE OF"):
            name, element = self.parse_maybe_named_type()
        node = ast.SequenceOfType(element, name)
        return ast.Constrained(node, tuple(collected)) if collected else node

    def parse_set(self):
        self.expect("reserved", "SET")
        if self.at_word("OF") or self.at_punct("(") or self.at_word("SIZE"):
            collected = []
            while self.at_punct("(") or self.at_word("SIZE"):
                collected.append(self._constraint())
            self.expect("reserved", "OF")
            with self._inside("SET OF"):
                name, element = self.parse_maybe_named_type()
            node = ast.SetOfType(element, name)
            return ast.Constrained(node, tuple(collected)) if collected else node
        with self._inside("SET"):
            return ast.SetType(self.parse_component_list())

    def parse_choice(self):
        self.expect("reserved", "CHOICE")
        with self._inside("CHOICE"):
            return ast.ChoiceType(self.parse_component_list(choice=True))

    def parse_maybe_named_type(self):
        """`Type` or `identifier Type` (§25.1) -- the identifier is documentation."""
        if (
            self.current.kind == "identifier"
            and not self.at_punct(",", 1)
            and not self.at_punct("}", 1)
            and not self.at_punct("<", 1)  # `identifier < Type`, a SelectionType (X.680 30.1)
            and not self.at_punct(".", 1)  # `object.&Type`, or a parameterized object's
            and not self.at_punct("{", 1)
        ):
            return self.take().text, self.parse_type()
        return None, self.parse_type()

    def parse_component_list(self, choice: bool = False) -> tuple[object, ...]:
        """X.680 25.1's ComponentTypeLists, or a CHOICE's AlternativeTypeLists (29.1): the extension
        root, a marker, the additions, and a second marker, after which a SEQUENCE or SET goes on with
        its root. A CHOICE has an alternative before its marker, and nothing after the second."""
        self.expect_punct("{")
        items: list[object] = []
        markers = 0
        version = 1  # of the last bracket: "the specification with no additions is version 1"
        if not choice and self.accept("punct", "}"):
            return ()
        while True:
            at = self.current
            if self.at_punct("...") and (items or not choice):
                if markers == 2:
                    raise self.error(
                        "a component list has two extension markers at most (X.680 25.1)"
                    )
                self.take()
                if not markers:
                    self._exception_spec()
                markers += 1
                items.append(ast.ExtensionMarker())
                if choice and markers == 2:
                    break
            elif self.at_punct("[["):
                if markers != 1:
                    raise self.error(
                        "a version bracket holds extension additions, which come after the first "
                        "extension marker and before the second (X.680 25.1)"
                    )
                group = self.parse_extension_group(choice)
                self._hold_version(group.version, version, at)
                version = group.version or version
                items.append(group)
            else:
                if markers == 1:
                    self._hold_version(None, version, at)
                items.append(self._component_type(choice))
            if not self.accept("punct", ","):
                break
        self.expect_punct("}")
        return tuple(items)

    def _hold_version(self, number: int | None, before: int, at: Token) -> None:
        """X.680 25.16, which 29.6 asks of a CHOICE too: a module numbers all of its extension
        additions, each in a bracket `[[ 2: ... ]]`, or none; and the numbers of one insertion point
        ascend from 2."""
        if self.versioned is None:
            self.versioned = number is not None
        if self.versioned != (number is not None):
            raise self.error(
                "a module gives every one of its extension additions a version number, or none of "
                "them (X.680 25.16)",
                at,
            )
        if number is not None and number <= before:
            raise self.error(
                f"version number {number} is not above {before}, the version before it (X.680 25.16)",
                at,
            )

    def parse_extension_group(self, choice: bool) -> ast.ExtensionGroup:
        """X.680 25.1's ExtensionAdditionGroup, `[[ a INTEGER, b BOOLEAN OPTIONAL ]]`, or a CHOICE's
        ExtensionAdditionAlternativesGroup (29.1): one component or more, after the number of the
        version that added them where the module numbers its versions."""
        self.expect_punct("[[")
        version = None
        if self.at("number") and self.at_punct(":", 1):
            version = self.parse_number()
            self.take()
        members = [self._component_type(choice)]
        while self.accept("punct", ","):
            members.append(self._component_type(choice))
        self.expect_punct("]]")
        return ast.ExtensionGroup(tuple(members), version)

    def _component_type(self, choice: bool):
        """X.680 25.1's ComponentType, or the NamedType that is a CHOICE's alternative (29.1)."""
        if not self.at_word("COMPONENTS"):
            return self.parse_component(choice)
        if choice:
            raise self.error("COMPONENTS OF has no place in a CHOICE (X.680 29.1)")
        self.take()
        self.expect("reserved", "OF")
        with self._apart("the type of a COMPONENTS OF"):
            return ast.ComponentsOf(self.parse_type())

    def parse_component(self, choice: bool) -> ast.ComponentNode:
        name = self.expect("identifier").text
        node = self.parse_type()
        optional, default, has_default = False, None, False
        if not choice:
            if self.at_word("OPTIONAL"):
                self.take()
                optional = True
            elif self.at_word("DEFAULT"):
                self.take()
                default, has_default = self.parse_value(), True
        return ast.ComponentNode(name, node, optional, default, has_default)

    def parse_named_numbers(self, number) -> tuple[ast.NamedNumber, ...]:
        """X.680 19.1, 22.1: `{ name(number), ... }` where the type has one, `number` reading each: an
        INTEGER's has a sign, and a named bit's has none."""
        if not self.accept("punct", "{"):
            return ()
        out = [self._named_number(number)]
        while self.accept("punct", ","):
            out.append(self._named_number(number))
        self.expect_punct("}")
        return tuple(out)

    def _named_number(self, number, required: bool = True) -> ast.NamedNumber:
        """`identifier ( SignedNumber | DefinedValue )`, or an enumeration's item, which may have no
        number (X.680 20.1)."""
        name = self.expect("identifier").text
        if not required and not self.at_punct("("):
            return ast.NamedNumber(name, None)
        self.expect_punct("(")
        value = self._defined_number(number)
        self.expect_punct(")")
        return ast.NamedNumber(name, value)

    def _defined_number(self, number):
        """What `number` reads, or the DefinedValue X.680 admits in its place: the INTEGER value a
        module names, which the lowering looks up (19.4, 20.2, 22.3, 31.2.3, 32.4)."""
        if self.at("identifier") or self._external_value():
            return self._defined_value()
        return number()

    def parse_enumerations(self):
        """X.680 20.1: one item or more, and after them a marker, which additions may follow.

        Returns `(root, extensible, additions)`. The split is kept because X.691 §14 gives an
        item after the marker a different encoding from one before it; flattening the two made
        an extension item indistinguishable from a root value downstream. An item written without a
        number is given its own here, unless a value gives some item one: then the lowering does.
        """
        self.expect_punct("{")
        root: list[ast.NamedNumber] = []
        additions: list[ast.NamedNumber] = []
        extensible = False
        while True:
            if root and not extensible and self.accept("punct", "..."):
                self._exception_spec()
                extensible = True
            else:
                item = self._named_number(self.parse_signed_number, required=False)
                (additions if extensible else root).append(item)
            if not self.accept("punct", ","):
                break
        self.expect_punct("}")
        if any(not isinstance(item.number, int | None) for item in root + additions):
            return tuple(root), extensible, tuple(additions)
        numbered, added = numbered_items(root, additions)
        return numbered, extensible, added

    def parse_number(self) -> int:
        return int(self.expect("number").text)

    def parse_signed_number(self) -> int:
        negative = self.accept("punct", "-")
        value = self.parse_number()
        if negative and value == 0:
            raise self.error("-0 is no SignedNumber (X.680 19.2)", negative)
        return -value if negative else value

    # --- clause 17: values ------------------------------------------------------------

    def _external_value(self) -> bool:
        """At `Module.value`, a value or an object of another module (X.680 14.6)."""
        return (
            self.at("typereference") and self.at_punct(".", 1) and self.at("identifier", offset=2)
        )

    def parse_value(self):
        tok = self.current
        external = self._external_value()
        taken = self._fields_ahead() if tok.kind == "identifier" or external else ()
        if (taken and taken[-1][1:2].isupper()) or (
            not external
            and (
                tok.kind == "typereference"
                or (tok.kind == "reserved" and tok.text not in _VALUE_WORDS)
                or (tok.kind == "identifier" and self.at_punct("<", 1))
                or self.at_punct("[")
            )
        ):
            # X.681 14.6: `Type : Value`, a value of an open type. Nothing else in a value
            # position starts with a type (a valuereference starts lower-case, and neither `<` nor a
            # type field follows one), and no value starts with `[`, which a tagged type does.
            save = self.index
            try:
                with self._apart("the type of a value"):
                    open_type = self.parse_type()
                if self.at_punct(":"):
                    self.take()
                    return ast.OpenTypeValue(open_type, self.parse_value())
            except Asn1SyntaxError:
                pass
            self.index = save
        if tok.kind in ("number", "realnumber") or self.at_punct("-"):
            # X.680 21.6 `realnumber | "-" realnumber`. A number is a realnumber too, so one is
            # kept as the integer until the lowering knows its type; `-0` is only a REAL's.
            sign = "-" if self.accept("punct", "-") else ""
            if self.at("realnumber") or (sign and self.at("number") and self.current.text == "0"):
                return ast.RealNumber(sign + self.take().text)
            value = int(self.expect("number").text)
            return ast.IntValue(-value if sign else value)
        if tok.kind == "cstring":
            return ast.StrValue(self.take().text)
        if tok.kind == "bstring":
            self.take()
            # X.680 22.9: the first bit is the leading bit of the first octet, so the bits are
            # padded on the RIGHT to whole octets, as an hstring's digits are. Read as a number,
            # `'101'B` came out right-aligned as 0x05 and printed back as `'000'B`.
            size = (len(tok.text) + 7) // 8
            data = int(tok.text.ljust(size * 8, "0"), 2).to_bytes(size, "big") if tok.text else b""
            return ast.BitsValue(data, len(tok.text))
        if tok.kind == "hstring":
            self.take()
            padded = tok.text + "0" * (len(tok.text) % 2)
            return ast.BitsValue(bytes.fromhex(padded), len(tok.text) * 4)
        if tok.kind == "reserved":
            if tok.text in ("TRUE", "FALSE"):
                self.take()
                return ast.BoolValue(tok.text == "TRUE")
            if tok.text == "NULL":
                self.take()
                return ast.NullValue()
            if tok.text in _SPECIAL_REALS:
                return ast.SpecialReal(self.take().text)
        if self.at_word("CONTAINING"):  # X.680 22.9, 23.3
            self.take()
            return ast.ContainingValue(self.parse_value())
        if tok.kind == "identifier" or external:
            if self.at_punct(":", 1):  # X.680 29.11 a CHOICE value
                name = self.take().text
                self.take()
                return ast.ChoiceValue(name, self.parse_value())
            if taken:  # X.681 15: a value from an object, through any object fields on the way
                found = self._referenced_objects()
                return ast.FieldValue(found.object, found.fields)
            # A bare identifier is an ENUMERATED item or a valuereference; which one is
            # a question about the TYPE, so it stays unresolved until lowering.
            return self._defined_value()
        if self.at_punct("{"):
            return self.parse_braced_value()
        raise self.error(f"expected a value, found {tok.text!a}")

    def parse_braced_value(self) -> ast.BracedValue:
        """`{ ... }` — recorded in EVERY reading the text admits, not resolved here.

        `{ 1 }` is a valid SEQUENCE OF INTEGER value and a valid one-arc OBJECT
        IDENTIFIER value, and X.680 gives the parser nothing to choose between them --
        the governing type does that, in `lower.value`. So both readings are carried
        and `None` marks a reading the text rules out (a comma makes it not an OID; a
        `name(number)` arc makes it not a value list).
        """
        start = self.index
        self.expect_punct("{")
        items = self._try_value_list(start)
        arcs = self._try_arc_list(start)
        named = self._try_named_list(start)
        if items is None and arcs is None and named is None:
            raise self.error(
                "brace content is neither a value list, a SEQUENCE value nor an object identifier",
                self.tokens[start],
            )
        # Leave the cursor after the closing brace regardless of which reading parsed.
        self.index = start
        self._skip_braces()
        return ast.BracedValue(items, arcs, named)

    def _try_named_list(self, start: int):
        """Re-parse the brace body as a SEQUENCE or SET value, `{ identifier Value, ... }`
        (X.680 25.18); None if it cannot be one."""
        self.index = start
        try:
            self.expect_punct("{")
            if self.accept("punct", "}"):
                return ()
            named: list[ast.NamedValue] = []
            while True:
                name = self.expect("identifier").text
                named.append(ast.NamedValue(name, self.parse_value()))
                if not self.accept("punct", ","):
                    break
            self.expect_punct("}")
            return tuple(named)
        except Asn1SyntaxError:
            return None

    def _try_value_list(self, start: int):
        """Re-parse the brace body as `{ v, v, ... }`; None if it cannot be one."""
        self.index = start
        try:
            self.expect_punct("{")
            if self.accept("punct", "}"):
                return ()
            items: list[object] = []
            while True:
                items.append(self.parse_value())
                if not self.accept("punct", ","):
                    break
            self.expect_punct("}")
            return tuple(items)
        except Asn1SyntaxError:
            return None

    def _try_arc_list(self, start: int):
        """Re-parse the brace body as an OID arc list; None if it cannot be one."""
        self.index = start
        try:
            return self.parse_oid_value().arcs
        except Asn1SyntaxError:
            return None

    def parse_oid_value(self) -> ast.OidValue:
        """X.680 32.3's ObjectIdentifierValue, or 33.3's RelativeOIDValue: which one, and so what a
        name alone may stand for, is the lowering's to say."""
        self.expect_punct("{")
        arcs: list[ast.OidArc] = []
        while not self.at_punct("}"):
            if self.at("identifier") and self.at_punct("(", 1):
                name = self.take().text
                self.take()
                number = self._defined_number(self.parse_number)
                self.expect_punct(")")
                arcs.append(ast.OidArc(name, number))
            elif self.at("identifier") or self._external_value():
                # A name, or an OBJECT IDENTIFIER, RELATIVE-OID or INTEGER value (X.680 32.3)
                found = self._instance_or_name()
                named = isinstance(found, str)
                arcs.append(ast.OidArc(found, None) if named else ast.OidArc(None, found))
            else:
                tok = self.take()
                if tok.kind != "number":
                    raise self.error(f"expected an object identifier arc, found {tok.text!a}", tok)
                arcs.append(ast.OidArc(None, int(tok.text)))
        self.expect_punct("}")
        return ast.OidValue(tuple(arcs))

    # --- clause 49: constraints (consumed, not modelled) --------------------------------

    def _constraint(self):
        """Parse a constraint into the model (X.680 clauses 49–51).

        Constraints used to be consumed and thrown away, which was sound for DER — §49
        defines a constraint as a restriction on the VALUE SET, and X.690 encodes a value
        the same way regardless. It is NOT sound for OER or PER, which choose the encoding
        FROM the constraint, so they are now built.

        An element that only the type constrained can read (a pattern, `WITH COMPONENTS`, a value of a
        type with components) is held to its notation and kept as `constraints.Unmodelled`, its text,
        for the lowering: PER chooses the encoding from what is AROUND it -- `SIZE (1..4) ^ PATTERN
        "a*"` is a SIZE, a union with one is nothing, and one applied after `(SIZE (1..4), ...)` takes
        the extension bit away (X.691 10.3.20, 10.3.21). Anything else is read or refused: a form
        dropped here was a type encoded as an unconstrained one (`_constraint_element`).

        Two X.682 forms are modelled rather than skipped: §11's CONTAINING / ENCODED BY,
        which says what the contents octets ARE and so cannot be dropped, and §9's
        CONSTRAINED BY, which is recorded because §9 NOTE 1 calls it a form of comment and
        deleting an author's stated intent is not the same as ignoring it.
        """
        if self.at_punct("(") and (self.at_word("CONTAINING", 1) or self.at_word("ENCODED", 1)):
            return self._contents_constraint()
        if self.at_punct("(") and self.at_word("CONSTRAINED", 1):
            return self._user_defined_constraint()
        if self.at_word("SIZE"):
            self.take()
            return constraints.Size(self._constraint_spec())
        if self.at_word("FROM"):
            self.take()
            return constraints.PermittedAlphabet(self._constraint_spec())
        return self._constraint_spec()

    def parse_value_element(self):
        """A value or a range (X.680 51.2, 51.4) that `_constraint_element` keeps as its text, the type it
        is of being what reads it. Each end is the value's node, or None for MIN and MAX."""
        low = None if self.at_word("MIN") else self._element_value()
        if low is None:
            self.take()
        lower_open = bool(self.accept("punct", "<"))
        if not self.accept("punct", ".."):
            if lower_open or low is None:
                raise self.error(_ONLY_IN_A_RANGE)
            return constraints.SingleValue(low)
        upper_open = bool(self.accept("punct", "<"))
        high = None if self.at_word("MAX") else self._element_value()
        if high is None:
            self.take()
        return constraints.ValueRange(low, high, lower_open, upper_open)

    def _element_value(self):
        """A Value in a set of values. Braces that hold an object set are none: they are a table constraint
        out of its place."""
        start = self.index
        try:
            return self.parse_value()
        except Asn1SyntaxError:
            stop, self.index = self.index, start
            if self.at_punct("{"):
                try:
                    self._object_set()
                except Asn1SyntaxError:
                    pass
                else:
                    raise self.error(_NO_OBJECTS, self.tokens[start]) from None
            self.index = stop
            raise

    def parse_pattern(self):
        """X.680 51.9's PatternConstraint: its value, a character string or a reference to one."""
        self.expect("reserved", "PATTERN")
        if not (self.at("cstring") or self.at("identifier") or self._external_value()):
            raise self.error(
                "PATTERN takes a character string, or a reference to one (X.680 51.9.2)"
            )
        return self.parse_value()

    def parse_item_constraint(self) -> str:
        """X.680 51.8.4's constraint on every element of a list, `WITH COMPONENT (...)`: its text, the
        list's type being what says how it is read (`parse_inner_constraint`)."""
        self.expect("reserved", "WITH")
        self.expect("reserved", "COMPONENT")
        return self._inner_text()

    def parse_component_constraints(self) -> tuple[bool, list]:
        """X.680 51.8.5's MultipleTypeConstraints, `WITH COMPONENTS { ... }`: whether it begins with
        `...`, and for each component it names the name, the text of its constraint or None, and its
        presence word or None."""
        self.expect("reserved", "WITH")
        self.expect("reserved", "COMPONENTS")
        self.expect_punct("{")
        partial = bool(self.accept("punct", "..."))
        if partial:
            self.expect_punct(",")
        found = []
        while True:
            name = self.expect("identifier").text
            written = self._inner_text() if self.at_punct("(") else None
            present = next((word for word in _PRESENCE if self.accept("reserved", word)), None)
            found.append((name, written, present))
            if not self.accept("punct", ","):
                break
        self.expect_punct("}")
        return partial, found

    def _inner_text(self) -> str:
        start = self.index
        inner = self.parse_inner_constraint()
        self._general = _holds_general(inner) or self._general
        self._read = _holds_read(inner) or self._read
        return self._raw_span(start, self.index)

    def parse_inner_constraint(self):
        """The one Constraint an inner type constraint puts on a component or an element (X.680 51.8.4,
        51.8.9): any that 49.6 has, a table constraint where it can be no other."""
        start = self.index
        self.expect_punct("(")
        self.index = start
        try:
            return self._constraint()
        except Asn1SyntaxError:
            self.index = start
            table = self._parse_table_constraint()
            if table is None:
                raise
            return table

    def _contents_constraint(self):
        """X.682 §11.1: `( CONTAINING Type [ENCODED BY Value] )` or `( ENCODED BY Value )`."""
        self.expect_punct("(")
        contained = None
        encoded_by = None
        if self.at_word("CONTAINING"):
            self.take()
            contained = self.parse_type()
        if self.at_word("ENCODED"):
            self.take()
            self.expect("reserved", "BY")
            encoded_by = self.parse_value()  # §11.2: an OBJECT IDENTIFIER
        self._exception_spec()
        self.expect_punct(")")
        return ast.ContentsConstraintNode(contained, encoded_by)

    def _user_defined_constraint(self):
        """X.682 9.1's `( CONSTRAINED BY { ... } )`. What the constraint is, its comments say; its parameters
        are read here, for their notation, and their text is kept, which the lowering reads for what
        they name."""
        self.expect_punct("(")
        self.expect("reserved", "CONSTRAINED")
        self.expect("reserved", "BY")
        start = self.index
        self.constraint_parameters()
        raw = self._raw_span(start, self.index)
        self._exception_spec()
        self.expect_punct(")")
        return ast.UserDefinedConstraintNode(raw)

    def constraint_parameters(self) -> tuple:
        """X.682 9.3's UserDefinedConstraintParameters in their braces, none or more: a type, an object set or
        a class as a type is read, since a name in capitals can be each of them; and a value or an
        object after its governor as an `OpenTypeValue`, one in braces as their text."""
        self.expect_punct("{")
        found: list[object] = []
        if self.accept("punct", "}"):
            return ()
        with self._apart("a user-defined constraint"):
            while True:
                parameter = self.parse_type()
                if self.accept("punct", ":"):
                    held = self._braced() if self.at_punct("{") else self.parse_value()
                    parameter = ast.OpenTypeValue(parameter, held)
                found.append(parameter)
                if not self.accept("punct", ","):
                    break
        self.expect_punct("}")
        return tuple(found)

    def _constraint_spec(self):
        """X.680 49.6 `"(" ElementSetSpecs ExceptionSpec ")"`."""
        self.expect_punct("(")
        spec = self._element_set_specs()
        self._exception_spec()
        self.expect_punct(")")
        return spec

    def _element_set_specs(self):
        """X.680 50.1 `RootElementSetSpec [ "," "..." [ "," AdditionalElementSetSpec ] ]`."""
        first = self.current
        if self.at_punct("..."):
            raise self.error("a set of values has values before `...` (X.680 50.1)")
        read = self._element_set_spec()
        if self.accept("punct", ","):
            self.expect_punct("...")
            # The AdditionalElementSetSpec: invisible to every encoding (X.691 §13.1, X.696 §8.2.2 g),
            # and kept, so the model, the printer and every structural key built from the constraint
            # tell `(0..7, ..., 8..255)` from `(0..7, ...)`.
            additions = self._element_set_spec() if self.accept("punct", ",") else None
            read = constraints.Extensible(read, additions)
        beside = _holds_general(read) and not isinstance(read, constraints.Unmodelled)
        earlier = USER_DEFINED_BESIDE in self.earlier
        if beside and not (earlier and not _holds_read(read) and not _leaves_out_general(read)):
            raise self.error(_ALONE, first)
        return read

    def _exception_spec(self) -> None:
        """X.680 53 `ExceptionSpec ::= "!" ExceptionIdentification | empty`, which a constraint or
        an extension marker ends with: a number, a value, or `Type : Value` telling the
        application what to do on an error. It restricts no value and no encoding sees it, so it
        is read and only its text is kept, apart; inside a constraint it used to take the constraint
        away with it."""
        if not self.accept("punct", "!"):
            return
        start = self.index
        if self.at("number") or self.at_punct("-"):
            self.parse_signed_number()
        elif (self.at("identifier") or self._external_value()) and not (
            self.at_punct("<", 1) or self._fields_ahead()
        ):
            self._defined_value()
        else:
            with self._apart("an exception specification"):
                self.parse_type()
            self.expect_punct(":")
            self.parse_value()
        self.exceptions.append(self._raw_span(start, self.index))

    def _element_set_spec(self):
        """X.680 50.1 `ElementSetSpec ::= Unions | ALL Exclusions`: ALL EXCEPT is a whole set, or one
        in parentheses, and never one side of another operator."""
        if not self.at_word("ALL"):
            return self._unions()
        self.take()
        self.expect("reserved", "EXCEPT")
        return constraints.Except(None, self._constraint_element())

    def _unions(self):
        """X.680 50.1 `A | B`, spelled `|` or `UNION`."""
        parts = [self._intersections()]
        while self.at_punct("|") or self.at_word("UNION"):
            self.take()
            parts.append(self._intersections())
        return parts[0] if len(parts) == 1 else constraints.Union(tuple(parts))

    def _intersections(self):
        """X.680 50.1 `A ^ B`, spelled `^` or `INTERSECTION`."""
        parts = [self._exclusion()]
        while self.at_punct("^") or self.at_word("INTERSECTION"):
            self.take()
            parts.append(self._exclusion())
        return parts[0] if len(parts) == 1 else constraints.Intersection(tuple(parts))

    def _exclusion(self):
        """X.680 50.1 `A EXCEPT B`: one element each side, bound more tightly than `^`, so `A ^ B
        EXCEPT C ^ D` excludes C from B alone. It used to end the whole intersection and make it
        unrepresentable, and `A EXCEPT B ^ C` did not parse at all."""
        base = self._constraint_element()
        if not self.at_word("EXCEPT"):
            return base
        self.take()
        return constraints.Except(base, self._constraint_element())

    def _constraint_element(self):
        """§51 SubtypeElements: read, or read for its notation and kept as `Unmodelled`.

        Kept is what only the type constrained can read, which the lowering does: a pattern, an inner
        type constraint, a property setting, and a value written in braces, quotes and B or H, or as a
        real number, a NULL or a CHOICE value."""
        if self.accept("punct", "("):  # `"(" ElementSetSpec ")"`: no marker of its own (50.6)
            spec = self._element_set_spec()
            self.expect_punct(")")
            return spec
        if self.at_word("ALL"):
            raise self.error(
                "ALL EXCEPT among other elements is written in parentheses (X.680 50.1)"
            )
        if self.at_word("CONTAINING") or self.at_word("ENCODED"):
            raise self.error(
                "a contents constraint is a constraint of its own, and no element of a set of values "
                "(X.680 22.19, X.682 11.1)"
            )
        if self.at_word("SIZE"):
            self.take()
            return constraints.Size(self._constraint_spec())
        if self.at_word("FROM"):
            self.take()
            return constraints.PermittedAlphabet(self._constraint_spec())
        if self.at_word("WITH") or self.at_word("PATTERN") or self.at_word("SETTINGS"):
            return self._kept(self.index, self._worded_element)
        if self.at_word("INCLUDES"):
            self.take()  # §51.3 `INCLUDES Type`: the same element as a bare `Type`
            return self._contained_type()
        tok = self.current
        if (
            (
                tok.kind == "typereference"
                and not (self.at_punct(".", 1) and self.at("identifier", offset=2))
            )
            or (
                tok.kind == "reserved"
                and tok.text not in _VALUE_WORDS
                and tok.text not in ("NULL", "MIN", "MAX")
            )
            or self.at_punct("[")
        ):
            return self._contained_type()
        if tok.kind == "identifier" and self.at_punct("<", 1) and not self.at_punct("..", 2):
            return self._contained_type()  # `identifier < Type`, and no open end of a range
        if self._fields_ahead() and not self._from_object_value():
            return self._contained_type()  # `object.&Type`, `object.&Set.&id` (X.681 15.5)
        start = self.index
        low = self._endpoint_value(lower=True)
        if low is _UNREAD:
            return self._kept(start, self.parse_value_element)
        lower_open = bool(self.accept("punct", "<"))
        if not self.at_punct(".."):
            if lower_open or low is None:
                raise self.error(_ONLY_IN_A_RANGE)
            if self.at_punct(":"):  # `identifier : Value`
                return self._kept(start, self.parse_value_element)
            return constraints.SingleValue(low)
        self.take()
        upper_open = bool(self.accept("punct", "<"))
        high = self._endpoint_value(lower=False)
        if high is _UNREAD:
            return self._kept(start, self.parse_value_element)
        return constraints.ValueRange(low, high, lower_open, upper_open)

    def _contained_type(self):
        """§51.3 a ContainedSubtype, every value of the type, or on an open type §51.6's
        TypeConstraint: the type by its name, or by its text when it is written in place
        (`IA5String`, `INTEGER (0..3)`, `Module.Type`). Only the lowering knows the type
        constrained, so it reads the one as the other."""
        start = self.index
        with self._apart("a constraint"):
            self.parse_type()
        if self.at_punct(":"):  # `Type : Value`, a value of an open type (X.681 14.6)
            raise self.error(
                "an open type takes a type as its constraint, and no value (X.680 51.1, 51.6)"
            )
        return constraints.TypeReference(self._raw_span(start, self.index))

    def _kept(self, start: int, read):
        """The element that begins at token `start`, read by `read` for its notation and kept as its text
        (`constraints.Unmodelled`): what it says is the type's to tell, which the lowering has."""
        self.index = start
        tok = self.current
        outer, self._general, self._read = (self._general, self._read), False, False
        try:
            read()
        except Asn1SyntaxError:
            if self.index == start:
                raise self.error(f"expected a subtype element, found {tok.text!a}", tok) from None
            raise
        finally:
            general, held = self._general, self._read
            self._general, self._read = outer
        self._hold_kept(start, "a constraint")
        text = self._raw_span(start, self.index)
        return constraints.Unmodelled(text, general=general, read=held)

    def _worded_element(self) -> None:
        """An element that a word begins (X.680 51.1): a pattern, the property settings of a TIME
        (51.10), or an inner type constraint."""
        if self.at_word("PATTERN"):
            self.parse_pattern()
        elif self.accept("reserved", "SETTINGS"):
            self.expect("cstring")
        elif self.at_word("COMPONENT", 1):
            self.parse_item_constraint()
        else:
            self.parse_component_constraints()

    def _endpoint_value(self, lower: bool):
        """§51.4.4 `Value | MIN` / `Value | MAX`; None is the unbounded endpoint."""
        if self.at_word("MIN") if lower else self.at_word("MAX"):
            self.take()
            return None
        tok = self.current
        if self.at_word("MIN") or self.at_word("MAX"):
            raise self.error("MIN is a range's lower endpoint and MAX its upper one (X.680 51.4)")
        if self.at_punct("-") and (self.peek(1).kind == "realnumber" or self.peek(1).text == "0"):
            return _UNREAD  # a REAL's value, minus zero among them (21.6)
        if tok.kind == "number" or self.at_punct("-"):
            return self.parse_signed_number()
        if tok.kind == "cstring":
            self.take()
            return tok.text  # a permitted-alphabet endpoint
        if tok.kind == "reserved" and tok.text in ("TRUE", "FALSE"):
            self.take()
            return tok.text == "TRUE"
        if self._from_object_value():  # `object.&field` (X.681 15.5), kept as its text
            start = self.index
            self._referenced_objects()
            return constraints.ValueReference(self._raw_span(start, self.index))
        if tok.kind == "identifier" or self._external_value():
            # §51: an endpoint may be a DefinedValue -- `(0..ub)`, `SIZE (1..ub-name)`.
            # What `ub` denotes (a module value, an imported one, a dummy an instantiation
            # binds) is the lowering's question; dropping the constraint here was the old
            # answer, and under PER and OER it changed the octets.
            start = self.index
            name = self._instance_or_name()
            if not isinstance(name, str):  # one with actual parameters, kept as its text
                name = self._raw_span(start, self.index)
            return constraints.ValueReference(name)
        return _UNREAD

    def _closing(self, opened: int) -> int | None:
        """The place of the token that closes the brace opened at `opened`, None where the text ends before.
        What is in braces is read in each way that it may be meant, so braces within one another are asked for
        any number of times: all are matched once."""
        if self._closed is None:
            self._closed, within = {}, []
            for at, token in enumerate(self.tokens):
                if token.kind != "punct":
                    continue
                if token.text == "{":
                    within.append(at)
                elif token.text == "}" and within:
                    self._closed[within.pop()] = at
        return self._closed.get(opened)

    def _skip_braces(self) -> None:
        """Past the braces that open here."""
        closed = self._closing(self.index)
        if closed is None:
            self.index = len(self.tokens) - 1
            raise self.error("unterminated {")
        self.index = closed + 1


def _holds_general(constraint) -> bool:
    """Whether a general constraint is `constraint`, or is in an inner type constraint in it (X.680 51.8.3)."""
    if isinstance(constraint, (constraints.Union, constraints.Intersection)):
        return any(map(_holds_general, constraint.parts))
    if isinstance(constraint, constraints.Extensible):
        return _holds_general(constraint.root) or _holds_general(constraint.additions)
    if isinstance(constraint, constraints.Except):
        return _holds_general(constraint.base) or _holds_general(constraint.excluded)
    general = (ast.ContentsConstraintNode, ast.UserDefinedConstraintNode, ast.TableConstraintNode)
    return isinstance(constraint, general) or getattr(constraint, "general", False)


def _holds_read(constraint) -> bool:
    """Whether a contents or a table constraint is `constraint`, or is in an inner type constraint in it:
    the general constraints that a model reads (`_holds_general` has the user-defined ones too)."""
    if isinstance(constraint, (constraints.Union, constraints.Intersection)):
        return any(map(_holds_read, constraint.parts))
    if isinstance(constraint, constraints.Extensible):
        return _holds_read(constraint.root) or _holds_read(constraint.additions)
    if isinstance(constraint, constraints.Except):
        return _holds_read(constraint.base) or _holds_read(constraint.excluded)
    read = (ast.ContentsConstraintNode, ast.TableConstraintNode)
    return isinstance(constraint, read) or getattr(constraint, "read", False)


def _leaves_out_general(constraint) -> bool:
    """Whether what an EXCEPT in `constraint` leaves out holds a general constraint (`_holds_general`)."""
    if isinstance(constraint, (constraints.Union, constraints.Intersection)):
        return any(map(_leaves_out_general, constraint.parts))
    if isinstance(constraint, constraints.Extensible):
        return _leaves_out_general(constraint.root) or _leaves_out_general(constraint.additions)
    if isinstance(constraint, constraints.Except):
        return _holds_general(constraint.excluded) or _leaves_out_general(constraint.base)
    return False


def _unqualified(name: str) -> str:
    """A reference without the module `Module.name` names (X.680 14.6)."""
    return name.rpartition(".")[2]


def _levels(count: int) -> str:
    return f"{count} level" if count == 1 else f"{count} levels"


def numbered_items(
    root, additions
) -> tuple[tuple[ast.NamedNumber, ...], tuple[ast.NamedNumber, ...]]:
    """An enumeration's root and additions with a number for every item, X.680's own where one is
    written without (`_numbered`): the parser's where every number is written out, the lowering's
    where a value names one."""
    numbered = _numbered(root, {item.number for item in root if item.number is not None})
    return numbered, _numbered(additions, {item.number for item in numbered}, ascending=True)


def _numbered(items, taken: set[int], ascending: bool = False) -> tuple[ast.NamedNumber, ...]:
    """X.680 20.3's and 20.6's values for the enumeration items written without one. In the root they
    are the integers from 0 up that no item of the root names, in the order written: `{a(1), b, c}`
    has b 0 and c 2. After the marker (`ascending`) each is the smallest that the root does not have
    and that is above every addition before it: `{a, z(25), ..., d}` has d 1."""
    out = []
    free = 0
    for item in items:
        number = item.number
        if number is None:
            while free in taken:
                free += 1
            number = free
            free += 1
        elif ascending:
            free = max(free, number + 1)
        out.append(ast.NamedNumber(item.name, number))
    return tuple(out)


def render_tokens(tokens) -> str:
    """Tokens as text that re-lexes to the same tokens: a string keeps its quotes, its doubled
    inner quotes (§12.14) and its B/H suffix, which the lexer strips from `Token.text`."""
    out: list[str] = []
    for tok in tokens:
        if tok.kind == "end":
            continue
        if tok.kind == "cstring":
            out.append('"' + tok.text.replace('"', '""') + '"')
        elif tok.kind == "bstring":
            out.append(f"'{tok.text}'B")
        elif tok.kind == "hstring":
            out.append(f"'{tok.text}'H")
        else:
            out.append(tok.text)
    return " ".join(out)


def parse_module(text: str, source: str = "<asn1>", earlier=frozenset()) -> ast.ModuleNode:
    """Parse exactly one ModuleDefinition; trailing text is an error, not ignored. `earlier` names the
    forms of an earlier edition that the module may have (`EARLIER`): none, unless the caller says so."""
    parser = Parser(text, source, earlier=earlier)
    module = parser.parse_module()
    if parser.current.kind != "end":
        raise parser.error(f"unexpected {parser.current.text!a} after END")
    module.earlier = parser.earlier
    return module


def parse_modules(text: str, source: str = "<asn1>") -> list[ast.ModuleNode]:
    """Parse a file holding one or more modules (X.680 §13.1 ModuleDefinition*)."""
    parser = Parser(text, source)
    out: dict[str, ast.ModuleNode] = {}
    while parser.current.kind != "end":
        at = parser.current
        node = parser.parse_module()
        if node.name in out:
            raise parser.error(f"module {node.name} is defined twice (X.680 13.7)", at)
        out[node.name] = node
    return list(out.values())


__all__ = ["Parser", "numbered_items", "parse_module", "parse_modules", "render_tokens"]

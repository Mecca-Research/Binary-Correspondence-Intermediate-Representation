"""Recursive-descent parser for the X.680 (02/2021) notation subset BCIR consumes.

Production names in the comments are X.680's own, so this file can be read against the
standard's grammar rather than against a paraphrase of it.

WHAT IS PARSED. Clause 13 module structure (identifier, tag default, extensibility,
imports/exports), clause 16-31 types: the built-in types, SEQUENCE / SET / CHOICE /
SEQUENCE OF / SET OF, tagged types, and the clause 17 values needed for DEFAULT.

WHAT IS REFUSED, LOUDLY. X.681 information object classes, X.682 constraint expressions
beyond the shapes below, and X.683 parameterization raise `Asn1SyntaxError` naming the
Recommendation that defines them. A front-end that silently skipped them would produce
a type model that disagrees with the module -- which is the one outcome a schema
compiler must never have. Constraints are PARSED AND DISCARDED rather than refused
(§49: a constraint restricts the value set, it does not change the tag or the
structure, so discarding one cannot change a DER encoding) -- with the exception noted
at `_constraint`, where a constraint carries an encoding consequence.
"""

from __future__ import annotations

from bcir.asn1 import constraints
from bcir.asn1.values import character_at

from . import ast
from dataclasses import replace

from .lexer import Asn1SyntaxError, Token, tokenize

#: Distinguishes "this endpoint is MIN/MAX" (None) from "a value the constraint model
#: does not read" -- conflating them would silently turn an unread bound into an
#: unbounded one.
_UNREAD = object()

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

#: Constructs from the companion Recommendations, refused by name rather than by a
#: generic "unexpected token" so the failure tells the reader which phase would add it.
_OUT_OF_SCOPE = {
    "CLASS": "X.681 information object classes",
    "ENCODING-CONTROL": "X.692 encoding control sections",
}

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


class Parser:
    def __init__(self, text: str, source: str = "<asn1>", _bootstrap: bool = False):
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
        #: Class definitions seen so far, by name. X.681 §11.4 makes reading an object body
        #: depend on whether its class declared WITH SYNTAX, so the class has to be in hand
        #: BEFORE its objects are parsed -- which it is, since a module defines a class
        #: before the objects of that class. An object whose class has not been seen falls
        #: back to the §7 capitalisation rule rather than failing.
        self.classes_seen: dict[str, ast.ClassAssignment] = (
            {} if _bootstrap else predefined_classes()
        )
        #: The symbols this module imports: `POLICY ::= ATTRIBUTE` names an imported class.
        self.imported_symbols: set[str] = set()
        #: Where a class this parser has not seen is looked up: lowering re-reads an object
        #: of an imported class with the imports in hand (`Lowerer._reparse`).
        self.class_lookup = None
        #: Type names assigned so far: `v Count ::= 7` is a value of the type `Count`, never an
        #: object of a class `Count`, and the spelling cannot say so when the name is all
        #: capitals (`x C ::= red`), so a type already seen settles it (`_names_a_class`).
        self.types_seen: set[str] = set()
        #: "size" or "alphabet" while the elements of a SIZE or a FROM are read, else None.
        self._within: str | None = None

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

    def parse_module(self) -> ast.ModuleNode:
        name = self.expect("typereference").text
        oid = self.parse_oid_value() if self.at_punct("{") else None
        self.expect("reserved", "DEFINITIONS")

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

        exports, imports = self.parse_module_body_header()
        module = ast.ModuleNode(
            name=name,
            oid=oid,
            tag_default=tag_default,
            extensibility_implied=extensibility,
            imports=imports,
            exports=exports,
        )
        while not self.at_word("END"):
            if self.current.kind == "end":
                raise self.error("module is missing its END (X.680 13.1)")
            assignment = self.parse_assignment()
            body = getattr(assignment, "body", assignment)
            if isinstance(body, ast.TypeAssignment):
                self.types_seen.add(assignment.name)
            module.assignments.append(assignment)
        self.expect("reserved", "END")
        return module

    def parse_module_body_header(self):
        exports: tuple[str, ...] | None = None
        imports: list[ast.SymbolsFromModule] = []
        if self.at_word("EXPORTS"):
            self.take()
            if self.at_word("ALL"):
                self.take()
            else:
                exports = tuple(self.parse_symbol_list())
            self.expect_punct(";")
        if self.at_word("IMPORTS"):
            self.take()
            while not self.at_punct(";"):
                symbols = tuple(self.parse_symbol_list())
                self.imported_symbols.update(symbols)
                self.expect("reserved", "FROM")
                module_name = self.expect("typereference").text
                oid, defined = None, None
                if self.at_punct("{"):
                    oid = self.parse_oid_value()
                elif self.current.kind == "identifier" and not (
                    self.at_punct(",", 1) or self.at_word("FROM", 1) or self.at_punct("{", 1)
                ):
                    # X.680 13.? an AssignedIdentifier that is a DefinedValue. An identifier
                    # after the module reference is the next list's first symbol only when a
                    # comma or FROM follows it; anything else makes it this module's value.
                    defined = self.take().text
                selection = None
                if self.at_word("WITH") and self.peek(1).text in ("SUCCESSORS", "DESCENDANTS"):
                    self.take()
                    selection = self.take().text
                imports.append(ast.SymbolsFromModule(symbols, module_name, oid, defined, selection))
            self.expect_punct(";")
        return exports, tuple(imports)

    def parse_symbol_list(self) -> list[str]:
        symbols: list[str] = []
        while self.current.kind in ("typereference", "identifier") or (
            self.current.kind == "reserved" and self.current.text in UNIVERSAL_RESTATABLE
        ):
            symbols.append(self.take().text)
            # A symbol may be followed by `{}` marking a parameterized reference (X.683).
            if self.at_punct("{") and self.at_punct("}", 1):
                self.take()
                self.take()
            if not self.accept("punct", ","):
                break
        return symbols

    def parse_assignment(self):
        tok = self.current
        if tok.kind == "reserved" and tok.text in UNIVERSAL_RESTATABLE and self.at_punct("::=", 1):
            return self._universal_restatement()
        if self.at_word("ENCODING-CONTROL"):
            raise self.error(
                f"{_OUT_OF_SCOPE['ENCODING-CONTROL']} are not supported (roadmap phase G)"
            )
        # X.681 §11.1/§12.1: an information object or object set is `<name> CLASSNAME ::=
        # { ... }` -- TWO references before the assignment, where a type assignment has
        # one. That two-token lookahead is the whole discriminator.
        if (
            tok.kind in ("typereference", "identifier")
            and self.peek(1).kind == "typereference"
            and self.at_punct("::=", 2)
            and self._names_a_class(self.peek(1).text)
            and not (tok.kind == "identifier" and self._starts_a_literal(3))
        ):
            return self.parse_object_or_set()
        # X.683 §8.2: a parameterized assignment is an ordinary one with a ParameterList
        # after the initial reference. It is spotted here, before the X.681 two-token
        # lookahead below, because `Set {P} CLASS ::= {...}` puts the list BETWEEN the two
        # references and would otherwise not look like an object set assignment at all.
        if tok.kind in ("typereference", "identifier") and self.at_punct("{", 1):
            save = self.index
            name = self.take().text
            params, governors = self._parameter_list()
            if params is not None:
                body = self.parse_assignment_body(name)
                return ast.ParameterizedAssignment(name, params, body, governors)
            self.index = save
        if tok.kind == "typereference":
            name = self.take().text
            if not self.at_punct("::="):
                # X.680 §15.6 ValueSetTypeAssignment `Name Type ::= { ElementSetSpecs }`: a
                # type whose values are the set. It is a constrained type, and lowered as one.
                value_type = self.parse_type()
                self.expect_punct("::=")
                within = self._value_set()
                if _component_lists_only(within):  # dropped here as `_constraint` drops it
                    return ast.TypeAssignment(name, value_type)
                return ast.TypeAssignment(name, ast.Constrained(value_type, (within,)))
            self.expect_punct("::=")
            if self.at_word("CLASS"):
                assignment = self.parse_class(name)
                self.classes_seen[assignment.name] = assignment
                return assignment
            if self._class_alias_ahead(name):
                return self._class_alias(name)
            # `Set CLASS ::= { obj | obj }` -- an object SET assignment (X.681 §12.1).
            # It is told from a type assignment by the class name standing where a type
            # would: `Algorithms ALGORITHM ::= {...}` has already consumed `Algorithms`.
            return ast.TypeAssignment(name, self.parse_type())
        if tok.kind == "identifier":
            name = self.take().text
            value_type = self.parse_type()
            self.expect_punct("::=")
            return ast.ValueAssignment(name, value_type, self.parse_value())
        raise self.error(f"expected an assignment, found {tok.text!a}")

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
        target = self.take().text
        seen = self.classes_seen.get(target)
        assignment = ast.ClassAssignment(
            name,
            seen.fields if seen else (),
            seen.with_syntax if seen else (),
            alias=target,
        )
        self.classes_seen[name] = assignment
        return assignment

    def _starts_a_literal(self, offset: int) -> bool:
        """Whether the token at `offset` begins a value no information object can be (X.681 §11:
        an object is braced or a reference): a number, a string, a sign, or a value keyword."""
        tok = self.peek(offset)
        if tok.kind in _LITERALS:
            return True
        if tok.kind == "punct" and tok.text == "-":
            return True
        return tok.kind == "reserved" and tok.text in (
            "TRUE",
            "FALSE",
            "NULL",
            "PLUS-INFINITY",
            "MINUS-INFINITY",
            "NOT-A-NUMBER",
        )

    def _value_set(self):
        """X.680 §16.7 `ValueSet ::= "{" ElementSetSpecs "}"`, as a constraint."""
        self.expect_punct("{")
        root = self._unions()
        extensible, additions = False, None
        if self.accept("punct", ","):
            self.expect_punct("...")
            extensible = True
            if self.accept("punct", ","):
                additions = self._unions()  # §49.4 AdditionalElementSetSpec
        self.expect_punct("}")
        return constraints.Extensible(root, additions) if extensible else root

    def parse_assignment_body(self, name: str):
        """Parse whatever follows an assignment's (already consumed) reference name."""
        if (
            self.at("typereference")
            and self.at_punct("::=", 1)
            and self._names_a_class(self.current.text)
            and not (name[:1].islower() and self._starts_a_literal(2))
        ):
            return self.parse_object_or_set(name)
        if self.at_punct("::="):
            self.take()
            if self.at_word("CLASS"):
                assignment = self.parse_class(name)
                self.classes_seen[assignment.name] = assignment
                return assignment
            return ast.TypeAssignment(name, self.parse_type())
        value_type = self.parse_type()
        self.expect_punct("::=")
        return ast.ValueAssignment(name, value_type, self.parse_value())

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
        while not self.at_punct("}"):
            governor = None
            mark = self.index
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
            if self.current.kind not in ("typereference", "identifier", "fieldreference"):
                self.index = save
                return None, ()
            params.append(self.take().text)
            governors.append(governor)
            if not self.accept("punct", ","):
                break
        if not self.at_punct("}") or not params:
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
        _ = mark
        return tuple(params), tuple(governors)

    # --- X.681: information object classes, objects, and object sets ------------------

    def parse_class(self, name: str) -> ast.ClassAssignment:
        """X.681 §9.1 `CLASS { &field ..., ... }`, plus the WITH SYNTAX clause.

        WITH SYNTAX defines a *user-friendly notation* for writing objects of the class
        (§10). It changes how an object is spelled, never what an encoding looks like -- but
        it is not discardable: §11.4 makes an object of a class that HAS a WithSyntaxSpec use
        DefinedSyntax, so `{"A" 1 INTEGER}` can only be read back into field settings by
        knowing the syntax list's field order. The literal words between the fields are
        decoration and are dropped; the `&field` order is kept.
        """
        self.expect("reserved", "CLASS")
        self.expect_punct("{")
        fields: list[ast.ClassField] = []
        while not self.at_punct("}"):
            token = self.expect("fieldreference")
            field_name = token.text
            if len(field_name) < 2:
                raise self.error("a field reference needs a name after '&'", token)
            upper = field_name[1].isupper()
            kind, declared, governor, type_field = ("type" if upper else "value"), None, None, None
            if not (
                self.at_punct(",")
                or self.at_punct("}")
                or self.at_word("OPTIONAL")
                or self.at_word("UNIQUE")
                or self.at_word("DEFAULT")
            ):
                # X.681 9.4: what follows the name says which FieldSpec this is. A class
                # makes it an object (set) field; a type, a value (set) field; another
                # field, a value (set) field whose type that field sets (9.8, 9.9).
                if (
                    self.current.kind == "typereference"
                    and self._names_a_class(self.current.text)
                    and not self.at_punct(".", 1)
                ):
                    governor = self.take().text
                    kind = "object-set" if upper else "object"
                elif self.current.kind == "fieldreference":
                    type_field = self.take().text
                    kind = "value-set" if upper else "value"
                else:
                    declared = self.parse_type()
                    kind = "value-set" if upper else "value"
            unique = bool(self.accept("reserved", "UNIQUE"))
            optional = bool(self.accept("reserved", "OPTIONAL"))
            if self.at_word("DEFAULT"):
                self.take()
                self._skip_setting(kind)
            fields.append(
                ast.ClassField(
                    field_name,
                    kind == "type",
                    declared,
                    optional,
                    unique,
                    kind,
                    governor,
                    type_field,
                )
            )
            if not self.accept("punct", ","):
                break
        self.expect_punct("}")
        syntax: list[str] = []
        if self.at_word("WITH"):
            self.take()
            self.expect("reserved", "SYNTAX")
            start = self.index
            if not self.at_punct("{"):
                # X.681 10.1: the SyntaxList is braced. Read from another token, the list took
                # that token for its `{` and kept the real one, and printed unbalanced.
                self.expect_punct("{")
            self._skip_balanced("{", "}")
            # Everything between the braces except the braces themselves. `[` and `]` mark
            # an OPTIONAL group (§10.5); they are kept so the object reader can tell an
            # omitted group from a mismatch.
            syntax = []
            for i in range(start + 1, self.index - 1):
                text = self.tokens[i].text
                # `]]` closes two nested optional groups here, not a version bracket (X.681 10.5).
                syntax.extend(list(text) if text in ("[[", "]]") else [text])
            depth = 0
            for text in syntax:
                depth += {"[": 1, "]": -1}.get(text, 0)
                if depth < 0:
                    break
            if depth != 0:
                raise self.error(
                    "the WITH SYNTAX list's optional groups do not balance (X.681 10.5)"
                )
        return ast.ClassAssignment(name, tuple(fields), tuple(syntax))

    def parse_object_or_set(self, name: str | None = None):
        """X.681 §11.1 an information object, §12.1 an object set.

        Both are recorded rather than interpreted: their content selects WHICH type an
        open type contains, which is X.682's table-constraint machinery. Recording the
        names keeps the module's shape honest -- a later phase can resolve them without
        the parser having quietly dropped them.
        """
        name = self.take().text if name is None else name
        object_class = self.expect("typereference").text
        self.expect_punct("::=")
        start = self.index
        if not self.at_punct("{"):
            self.take()
            return ast.ObjectAssignment(name, object_class, self._raw_span(start, self.index))
        # A capitalised name denotes an object SET (§12.1); a lower-case one an object.
        is_set = name[0].isupper()
        cls = self.classes_seen.get(object_class)
        try:
            if is_set:
                elements, extensible = self._parse_object_set_body(cls)
            else:
                settings = self._parse_object_body(cls)
        except Asn1SyntaxError:
            # An object or set this front-end cannot read yet must not fail the module:
            # X.681 §11.3 admits ObjectFromObject and ParameterizedObject forms that need
            # X.683. Fall back to recording the raw span, which is what the printer and the
            # round-trip law consume -- the associated table simply gains no row from it,
            # and a table constraint naming it will say so rather than resolve wrongly.
            self.index = start
            self._skip_balanced("{", "}")
            raw = self._raw_span(start, self.index)
            members = tuple(
                self.tokens[i].text
                for i in range(start, self.index)
                if self.tokens[i].kind in ("typereference", "identifier")
            )
            if is_set:
                return ast.ObjectSetAssignment(name, object_class, members, raw)
            return ast.ObjectAssignment(name, object_class, raw)
        raw = self._raw_span(start, self.index)
        members = tuple(
            self.tokens[i].text
            for i in range(start, self.index)
            if self.tokens[i].kind in ("typereference", "identifier")
        )
        if is_set:
            return ast.ObjectSetAssignment(
                name, object_class, members, raw, tuple(elements), extensible
            )
        return ast.ObjectAssignment(name, object_class, raw, tuple(settings))

    def _parse_object_body(self, cls) -> list:
        """X.681 §11.5 DefaultSyntax `{&field setting, ...}` / §11.6 DefinedSyntax.

        Which one applies is decided by the CLASS, not by looking at the tokens: §11.4 says
        DefaultSyntax iff the class has no WithSyntaxSpec. A class with WITH SYNTAX spells
        its objects positionally (`{"A" 1 INTEGER}`), so the field names come from the
        syntax list rather than from the object body.
        """
        self.expect_punct("{")
        settings: list[ast.FieldSetting] = []
        if cls is not None and cls.with_syntax:
            self._match_syntax(cls, tuple(cls.with_syntax), settings)
        else:
            while not self.at_punct("}"):
                field_name = self.expect("fieldreference").text
                settings.append(ast.FieldSetting(field_name, self._parse_setting(cls, field_name)))
                if not self.accept("punct", ","):
                    break
        self.expect_punct("}")
        return settings

    def _skip_setting(self, kind: str) -> None:
        """Pass over a DEFAULT setting (X.681 9.5-9.11), which no table column holds."""
        if kind == "type":
            self.parse_type()
        elif self.at_punct("{"):
            self._skip_balanced("{", "}")
        else:
            self.parse_value()

    def _lookup_class(self, name: str | None):
        if name is None:
            return None
        found = self.classes_seen.get(name)
        if found is None and self.class_lookup is not None:
            found = self.class_lookup(name)
        return found

    def _match_syntax(self, cls, syntax: tuple, settings: list) -> None:
        """Read an object in its class's DefinedSyntax (X.681 11.6): each `&field` a setting,
        each literal word itself, and each `[ ... ]` an optional group (10.5), nested or not,
        present exactly when the object's next token is the group's first literal. Anything
        else is a mismatch, which sends `parse_object_or_set` down the raw-span fallback rather
        than producing a half-read object that would put a wrong row in a table."""
        i = 0
        while i < len(syntax):
            token = syntax[i]
            if token == "[":
                depth, j = 1, i + 1
                while depth:
                    if j == len(syntax):
                        raise self.error("an optional group of the WITH SYNTAX is not closed")
                    depth += {"[": 1, "]": -1}.get(syntax[j], 0)
                    j += 1
                group = syntax[i + 1 : j - 1]
                first = group[0] if group else None
                present = (
                    first is not None
                    and not self.at_punct("}")
                    and (first.startswith("&") or first == "[" or self.current.text == first)
                )
                if present:
                    self._match_syntax(cls, group, settings)
                i = j
                continue
            if token.startswith("&"):
                settings.append(ast.FieldSetting(token, self._parse_setting(cls, token)))
            elif self.current.text == token:
                self.take()  # a literal word of the syntax
            else:
                raise self.error(
                    f"object does not match the WITH SYNTAX of its class: expected "
                    f"{token!a} (X.681 11.4/11.6)"
                )
            self.accept("punct", ",")
            i += 1

    def _parse_setting(self, cls, field_name: str):
        """§11.7: a Setting is a TYPE for a type field and a VALUE for a value field.

        The distinction cannot be made from the tokens alone -- `INTEGER` is a type and `1`
        is a value, but a value field's setting may itself be a defined value whose name
        looks like a type reference. The class definition is the authority, and the leading
        capital of the field name is the fallback X.681 §7 gives when the class is unknown.
        """
        field = next((f for f in cls.fields if f.name == field_name), None) if cls else None
        kind = field.kind if field is not None and field.kind else ""
        if kind in ("object", "object-set", "value-set"):
            # X.681 11.7: an object, an object set or a value set. Read it to its end -- an
            # inline object in its class's syntax, a set in braces -- and record its text.
            start = self.index
            if self.at_punct("{"):
                if kind == "object":
                    self._parse_object_body(self._lookup_class(field.governor))
                elif kind == "object-set":
                    self._parse_object_set_body(self._lookup_class(field.governor))
                else:
                    self._skip_balanced("{", "}")
            else:
                self.take()  # a defined object, object set or value set
            return ast.ObjectsSetting(kind, self._raw_span(start, self.index))
        if field is not None:
            is_type_field = field.is_type_field
        else:
            is_type_field = len(field_name) > 1 and field_name[1].isupper()
        return self.parse_type() if is_type_field else self.parse_value()

    def _parse_object_set_body(self, cls):
        """X.681 §12.3 `{ obj | obj, ... }`.

        The separator is `|` (union) but real modules also use `,`; both are accepted since
        §12.3 NOTE 1 makes the set the union of its elements either way.
        """
        self.expect_punct("{")
        elements: list[object] = []
        extensible = False
        while not self.at_punct("}"):
            if self.at_punct("..."):
                self.take()
                extensible = True  # §12.3
            elif self.at_punct("{"):
                elements.append(tuple(self._parse_object_body(cls)))
            elif self.at("typereference") or self.at("identifier"):
                elements.append(self._set_element_reference())  # a defined object / object set
            else:
                raise self.error(
                    "an object set element must be an object, a reference or '...' (X.681 12.3)"
                )
            if not (self.accept("punct", "|") or self.accept("punct", ",")):
                break
        self.expect_punct("}")
        return elements, extensible

    def _object_reference(self) -> str:
        """A DefinedObject or DefinedObjectSet (X.681 §11.1, §12.1): a reference, or X.680
        §14.6's external reference `modulereference.reference`, kept as `"Module.Name"` -- no
        ASN.1 reference contains a dot, so the spelling is unambiguous and the lowerer resolves
        it in the named module. The external form used to fail the set's body, and the
        fallback recorded the set with neither its elements nor its extension marker: RFC
        5911's `DigestAlgorithmSet ::= { CryptographicMessageSyntaxAlgorithms-2009.
        MessageDigestAlgs, ... }` lowered as an EMPTY, INEXTENSIBLE set, so every CMS digest
        algorithm's parameters admitted no value at all (found by IF-3's value checker)."""
        name = self.take().text
        if self.at_punct(".") and (
            self.at("typereference", offset=1) or self.at("identifier", offset=1)
        ):
            self.take()
            name = f"{name}.{self.take().text}"
        return name

    def _set_element_reference(self):
        """An object set element written as a reference: a defined object or set (possibly
        external, `_object_reference`), a parameterized one (X.683 §9.2), or an object field of
        an object (X.681 §15, `obj.&field`)."""
        name = self._object_reference()
        if self.at_punct("{"):  # X.683 §9.2 a parameterized object (set)
            return ast.ParameterizedRef(name, self._actual_parameter_list())
        if self.at_punct(".") and self.peek(1).kind == "fieldreference":
            fields = []
            while self.at_punct(".") and self.peek(1).kind == "fieldreference":
                self.take()
                fields.append(self.take().text)
            return ast.ObjectFieldRef(name, tuple(fields))
        return name

    def _parse_table_constraint(self, class_name: str | None = None):
        """X.682 §10.3/§10.7, when the next tokens are `({ObjectSet} [{@...}])`.

        Returns None when there is no table constraint, leaving the ordinary constraint path
        (and its subtype constraints) untouched -- an ObjectClassFieldType may carry either.
        """
        if not (self.at_punct("(") and self.at_punct("{", 1)):
            return None
        save = self.index
        self.take()  # "("
        try:
            spec = self._table_object_set(class_name)
        except Asn1SyntaxError:
            spec = None
        if spec is None:
            self.index = save  # a braced VALUE, not an ObjectSet
            return None
        ats: list[str] = []
        if self.at_punct("{"):  # §10.7 ComponentRelationConstraint
            self.take()
            while not self.at_punct("}"):
                if not self.at_punct("@"):
                    self.index = save
                    return None
                self.take()
                # §10.10: the dots after `@` count enclosing levels, so they are kept
                # verbatim -- `@.x` and `@...x` mean different parents.
                text = "@"
                while self.at_punct("."):
                    self.take()
                    text += "."
                parts = [self.expect("identifier").text]
                while self.at_punct("."):
                    self.take()
                    parts.append(self.expect("identifier").text)
                ats.append(text + ".".join(parts))
                if not self.accept("punct", ","):
                    break
            self.expect_punct("}")
        self._exception_spec()
        if not self.at_punct(")"):
            self.index = save
            return None
        self.take()  # ")"
        if (
            len(spec.elements) == 1
            and isinstance(spec.elements[0], str)
            and spec.elements[0][:1].isupper()
            and not spec.extensible
        ):
            # One plain object set reference: the historical shape, unchanged.
            return ast.TableConstraintNode(spec.elements[0], tuple(ats))
        return ast.TableConstraintNode("", tuple(ats), spec)

    def _table_object_set(self, class_name):
        """X.681 §12.3 `{ ObjectSetSpec }` inside a table constraint, or None for a braced value.

        Elements: a defined object set or object, a parameterized one (`Pick {cn}`), an inline
        object of the constrained class, the extension marker. `|`, `UNION` and `,` separate
        them (§12.3 NOTE 1). A first element that is none of these -- `({1 2 3})` -- means the
        braces were a value, and the caller falls back to the subtype path.
        """
        start = self.index
        self.expect_punct("{")
        cls = self.classes_seen.get(class_name) if class_name else None
        elements: list[object] = []
        extensible = False
        while not self.at_punct("}"):
            if self.at_punct("..."):
                self.take()
                extensible = True
            elif self.at_punct("{"):
                elements.append(tuple(self._parse_object_body(cls)))
            elif self.at("typereference") or self.at("identifier"):
                elements.append(self._set_element_reference())
            else:
                return None
            if self.at_word("UNION"):
                self.take()
            elif not (self.accept("punct", "|") or self.accept("punct", ",")):
                break
        self.expect_punct("}")
        if not elements and not extensible:
            return None
        return ast.ObjectSetSpec(tuple(elements), extensible, self._raw_span(start, self.index))

    def _raw_span(self, start: int, stop: int) -> str:
        """The tokens in [start, stop) as normalized text.

        Normalized rather than verbatim because the round-trip law compares ASTs: what has
        to survive is the token sequence, not the author's whitespace. Re-lexing this
        string yields the same tokens, so the law holds without the parser having to keep
        byte offsets.
        """
        return render_tokens(self.tokens[start:stop])

    # --- clauses 16-31: types ---------------------------------------------------------

    def parse_type(self):
        node = self.parse_untagged_type()
        # §49: a trailing constraint restricts the value set. It changes no tag and no
        # structure -- so DER never sees it -- but OER and PER choose the encoding from
        # it, so it is attached to the node rather than dropped. A serial application of
        # constraints (§49.9) intersects: each one further restricts the last.
        collected = []
        while self.at_punct("(") or (
            (self.at_word("SIZE") or self.at_word("FROM")) and self.at_punct("(", 1)
        ):
            built = self._constraint()
            if built is not None:
                collected.append(built)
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
            if tok.text in _OUT_OF_SCOPE:
                raise self.error(f"{_OUT_OF_SCOPE[tok.text]} are not supported")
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
            # `CLASS.&Field` -- an information object class field reference. A TYPE
            # field (`&Type`, capitalised after the ampersand) is an OPEN TYPE; a VALUE
            # field (`&id`) has whatever type the class declared for it, which the
            # lowering resolves from the class definition.
            if self.at_punct(".", 1) and self.peek(2).kind == "fieldreference":
                class_name = self.take().text
                self.take()
                field = self.take().text
                # X.682 §10.1: a TABLE CONSTRAINT may only be applied to an
                # ObjectClassFieldType, so this is the one place it can appear. It is parsed
                # here rather than by the general constraint path because `({Set}{@a})` is
                # not an ElementSetSpec -- the general path would read `{Set}` as a braced
                # value and lose the AtNotation entirely.
                table = self._parse_table_constraint(class_name)
                return ast.OpenTypeNode(object_class=class_name, field=field, table=table)
            # `Module.Type` -- an external type reference (§14.1).
            if self.at_punct(".", 1) and self.peek(2).kind == "typereference":
                module_name = self.take().text
                self.take()
                return ast.TypeRef(self.take().text, module_name)
            name = self.take().text
            if self.at_punct("{"):  # X.683 §9.2 ParameterizedType
                return ast.ParameterizedRef(name, self._actual_parameter_list())
            return ast.TypeRef(name)

        raise self.error(f"expected a type, found {tok.text!a}")

    def _instance_of(self):
        """X.681 Annex C: `INSTANCE OF Class` is its associated type,

            [UNIVERSAL 8] IMPLICIT SEQUENCE {
                type-id  Class.&id,
                value    [0] Class.&Type }

        and `INSTANCE OF Class ({Set})` puts the table on the pair: `type-id` takes `({Set})`
        and `value` takes `({Set}{@.type-id})`, so the value's type is the one the set gives
        the object `type-id` identifies. It is built here, as that SEQUENCE, so everything
        after the parser reads it as the type it is. The tag on `value` is explicit whatever
        the module's default, as every tag on an open type is (X.680 31.2.7)."""
        self.expect("reserved", "INSTANCE")
        self.expect("reserved", "OF")
        class_name = self.expect("typereference").text
        id_table = self._parse_table_constraint(class_name)
        value_table = None
        if id_table is not None:
            if id_table.at_notations:
                raise self.error("INSTANCE OF takes a simple table constraint (X.681 C.10)")
            value_table = replace(id_table, at_notations=("@.type-id",))
        return ast.Tagged(
            "UNIVERSAL",
            8,
            ast.SequenceType(
                (
                    ast.ComponentNode(
                        "type-id",
                        ast.OpenTypeNode(object_class=class_name, field="&id", table=id_table),
                    ),
                    ast.ComponentNode(
                        "value",
                        ast.Tagged(
                            "",
                            0,
                            ast.OpenTypeNode(
                                object_class=class_name, field="&Type", table=value_table
                            ),
                            "EXPLICIT",
                        ),
                    ),
                )
            ),
            "IMPLICIT",
        )

    def _actual_parameter_list(self) -> tuple:
        """X.683 §9.5 `{ ActualParameter , ... }`.

        An ActualParameter may be a Type, a Value, an ObjectSet or a class reference (§9.5).
        A bare reference is kept as its NAME rather than being forced into a type node: at
        parse time there is nothing to say whether `Supported` is a type or an object set,
        and §9.6 makes that the instantiation's business, not the parser's.
        """
        self.expect_punct("{")
        actuals: list[object] = []
        while not self.at_punct("}"):
            tok = self.current
            if tok.kind in ("typereference", "identifier") and (
                self.at_punct(",", 1) or self.at_punct("}", 1)
            ):
                actuals.append(self.take().text)
            elif self.at_punct("{"):
                # A braced actual is an object, an object set, a value set or a braced value,
                # and only the dummy it binds says which (§9.6): kept as its tokens, read by
                # the lowering in the production the dummy's kind names.
                start = self.index
                self._skip_balanced("{", "}")
                actuals.append(ast.BracedActual(self._raw_span(start, self.index)))
            elif (
                tok.kind in _LITERALS
                or self.at_punct("-")
                or (tok.kind == "reserved" and tok.text in ("TRUE", "FALSE"))
            ):
                # §9.5: an ActualParameter may be a Value -- `Bounded {64}`. NULL stays a
                # type here (it is both); a value dummy reads the NULL type as the value.
                actuals.append(self.parse_value())
            else:
                actuals.append(self.parse_type())
            if not self.accept("punct", ","):
                break
        self.expect_punct("}")
        return tuple(actuals)

    def parse_tagged_type(self):
        """§31: `[ EncodingReference : Class ClassNumber ] (IMPLICIT|EXPLICIT)? Type`."""
        self.expect_punct("[")
        tag_class = ""
        for keyword in ("UNIVERSAL", "APPLICATION", "PRIVATE"):
            if self.at_word(keyword):
                tag_class = self.take().text
                break
        number = int(self.expect("number").text)
        self.expect_punct("]")
        mode = None
        if self.at_word("IMPLICIT") or self.at_word("EXPLICIT"):
            mode = self.take().text
        return ast.Tagged(tag_class, number, self.parse_type(), mode)

    def parse_sequence(self):
        self.expect("reserved", "SEQUENCE")
        if self.at_word("OF") or self.at_punct("(") or self.at_word("SIZE"):
            return self._sequence_of()
        return ast.SequenceType(self.parse_component_list())

    def _sequence_of(self):
        # `SEQUENCE SIZE (1..64) OF T` -- the constraint bounds the OCCURRENCE COUNT
        # (§51.5.2), so it belongs to the sequence-of type and not to its element.
        collected = []
        while self.at_punct("(") or self.at_word("SIZE"):
            built = self._constraint()
            if built is not None:
                collected.append(built)
        self.expect("reserved", "OF")
        name, element = self.parse_maybe_named_type()
        node = ast.SequenceOfType(element, name)
        return ast.Constrained(node, tuple(collected)) if collected else node

    def parse_set(self):
        self.expect("reserved", "SET")
        if self.at_word("OF") or self.at_punct("(") or self.at_word("SIZE"):
            collected = []
            while self.at_punct("(") or self.at_word("SIZE"):
                built = self._constraint()
                if built is not None:
                    collected.append(built)
            self.expect("reserved", "OF")
            name, element = self.parse_maybe_named_type()
            node = ast.SetOfType(element, name)
            return ast.Constrained(node, tuple(collected)) if collected else node
        return ast.SetType(self.parse_component_list())

    def parse_choice(self):
        self.expect("reserved", "CHOICE")
        return ast.ChoiceType(self.parse_component_list(choice=True))

    def parse_maybe_named_type(self):
        """`Type` or `identifier Type` (§25.1) -- the identifier is documentation."""
        if (
            self.current.kind == "identifier"
            and not self.at_punct(",", 1)
            and not self.at_punct("}", 1)
        ):
            return self.take().text, self.parse_type()
        return None, self.parse_type()

    def parse_component_list(self, choice: bool = False) -> tuple[object, ...]:
        self.expect_punct("{")
        items: list[object] = []
        if self.accept("punct", "}"):
            return ()
        while True:
            if self.at_punct("..."):
                self.take()
                self._exception_spec()
                items.append(ast.ExtensionMarker())
            elif self.at_punct("[["):
                items.append(self.parse_extension_group(choice))
            elif self.at_word("COMPONENTS"):
                if choice:
                    raise self.error("COMPONENTS OF has no place in a CHOICE (X.680 29.1)")
                self.take()
                self.expect("reserved", "OF")
                items.append(ast.ComponentsOf(self.parse_type()))
            else:
                items.append(self.parse_component(choice))
            if not self.accept("punct", ","):
                break
        self.expect_punct("}")
        return tuple(items)

    def parse_extension_group(self, choice: bool) -> ast.ExtensionGroup:
        """`[[ a INTEGER, b BOOLEAN OPTIONAL ]]` (X.680 §25.1).

        A version number may prefix the members (`[[ 2: a INTEGER ]]`); it identifies the
        version that added the group and has no effect on the encoding, so it is consumed
        and dropped rather than modelled.
        """
        self.expect_punct("[[")
        if self.at("number") and self.at_punct(":", 1):
            self.take()
            self.take()
        members: list[object] = []
        while not self.at_punct("]]"):
            members.append(self.parse_component(choice))
            if not self.accept("punct", ","):
                break
        self.expect_punct("]]")
        return ast.ExtensionGroup(tuple(members))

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
        """§19.1/§22.1: an optional `{ name(number), ... }` list, `number` reading each: an
        INTEGER's has a sign, and a named bit's has none."""
        if not self.at_punct("{"):
            return ()
        self.take()
        out: list[ast.NamedNumber] = []
        if self.accept("punct", "}"):
            return ()
        while True:
            item = self.expect("identifier").text
            self.expect_punct("(")
            out.append(ast.NamedNumber(item, number()))
            self.expect_punct(")")
            if not self.accept("punct", ","):
                break
        self.expect_punct("}")
        return tuple(out)

    def parse_enumerations(self):
        """§20.1: enumeration items may be bare identifiers, and `...` may appear.

        Returns `(root, extensible, additions)`. The split is kept because X.691 §14 gives an
        item after the marker a different encoding from one before it; flattening the two made
        an extension item indistinguishable from a root value downstream.
        """
        self.expect_punct("{")
        out: list[tuple[str, int | None]] = []
        additions: list[tuple[str, int | None]] = []
        extensible = False
        while True:
            if self.at_punct("..."):
                self.take()
                self._exception_spec()
                extensible = True
            else:
                item = self.expect("identifier").text
                number = None
                if self.accept("punct", "("):
                    number = self.parse_signed_number()
                    self.expect_punct(")")
                (additions if extensible else out).append((item, number))
            if not self.accept("punct", ","):
                break
        self.expect_punct("}")
        root = _numbered(out, {n for _item, n in out if n is not None})
        added = _numbered(additions, {n.number for n in root}, ascending=True)
        return root, extensible, added

    def parse_number(self) -> int:
        return int(self.expect("number").text)

    def parse_signed_number(self) -> int:
        negative = self.accept("punct", "-")
        value = self.parse_number()
        if negative and value == 0:
            raise self.error("-0 is no SignedNumber (X.680 19.2)", negative)
        return -value if negative else value

    # --- clause 17: values ------------------------------------------------------------

    def parse_value(self):
        tok = self.current
        if (
            tok.kind == "typereference"
            or (tok.kind == "reserved" and tok.text not in _VALUE_WORDS)
            or self.at_punct("[")
        ):
            # X.681 14.6: `Type : Value`, a value of an open type. Nothing else in a value
            # position starts with a type (a valuereference starts lower-case), and no value
            # starts with `[`: a tagged type, which INSTANCE OF's associated type prints as.
            save = self.index
            try:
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
        if tok.kind == "identifier":
            if self.at_punct(":", 1):  # X.680 29.11 a CHOICE value
                name = self.take().text
                self.take()
                return ast.ChoiceValue(name, self.parse_value())
            if self.at_punct(".", 1) and self.peek(2).kind == "fieldreference":
                # X.681 15: a value from an object, through any object fields on the way.
                name = self.take().text
                fields = []
                while self.at_punct(".") and self.peek(1).kind == "fieldreference":
                    self.take()
                    fields.append(self.take().text)
                return ast.FieldValue(name, tuple(fields))
            # A bare identifier is an ENUMERATED item or a valuereference; which one is
            # a question about the TYPE, so it stays unresolved until lowering.
            return ast.RefValue(self.take().text)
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
        self._skip_balanced("{", "}")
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
        self.expect_punct("{")
        arcs: list[ast.OidArc] = []
        while not self.at_punct("}"):
            tok = self.take()
            if tok.kind == "number":
                arcs.append(ast.OidArc(None, int(tok.text)))
            elif tok.kind == "identifier":
                if self.accept("punct", "("):
                    number = int(self.expect("number").text)
                    self.expect_punct(")")
                    arcs.append(ast.OidArc(tok.text, number))
                else:
                    arcs.append(ast.OidArc(tok.text, None))
            else:
                raise self.error(f"expected an object identifier arc, found {tok.text!a}", tok)
        self.expect_punct("}")
        return ast.OidValue(tuple(arcs))

    # --- clause 49: constraints (consumed, not modelled) --------------------------------

    def _constraint(self):
        """Parse a constraint into the model (X.680 clauses 49–51), or None if unusable.

        Constraints used to be consumed and thrown away, which was sound for DER — §49
        defines a constraint as a restriction on the VALUE SET, and X.690 encodes a value
        the same way regardless. It is NOT sound for OER or PER, which choose the encoding
        FROM the constraint, so they are now built.

        An element whose value set this model does not evaluate (a pattern, `WITH COMPONENT`, a
        property setting) is kept as `constraints.Unmodelled`: PER chooses the encoding from what
        is AROUND it -- `SIZE (1..4) ^ PATTERN "a*"` is a SIZE, a union with one is nothing, and one
        applied after `(SIZE (1..4), ...)` takes the extension bit away (X.691 10.3.20, 10.3.21) --
        and a conforming peer reads those rules, whatever this model can evaluate. An inner type
        constraint on a whole component list (`WITH COMPONENTS`) is None, since no type it can
        apply to has a PER- or OER-visible constraint. Anything else is read or refused: a form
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
        if (
            self.at_punct("(")
            and self.at_word("WITH", 1)
            and self.at_word("COMPONENTS", 2)
            and self.at_punct("{", 3)
        ):
            start = self.index
            try:
                found = self._real_components()
            except Asn1SyntaxError:
                found = None
            if found is not None:
                return found
            self.index = start
        if self.at_word("SIZE"):
            self.take()
            return constraints.Size(self._specs_within("size"))
        if self.at_word("FROM"):
            self.take()
            return constraints.PermittedAlphabet(self._specs_within("alphabet"))
        found = self._element_set_specs()
        return None if _component_lists_only(found) else found

    def _real_components(self):
        """`( WITH COMPONENTS { mantissa (a..b), base (2), exponent (c..d) } )` as a
        `constraints.RealComponents`, or None for any other inner subtype constraint: a
        component other than these three, a presence constraint, a bound that is not an integer
        literal, or a base other than exactly 2 (with base 10 admitted the IEEE forms of X.696
        §12.2 and §12.3 do not apply, and the base-2 value set is not the type's). Every other
        inner subtype constraint is consumed unmodelled, as it always was."""
        self.expect_punct("(")
        self.take()  # WITH
        self.take()  # COMPONENTS
        self.expect_punct("{")
        seen: dict[str, tuple] = {}
        while True:
            name = self.expect("identifier").text
            if name in seen or name not in ("mantissa", "base", "exponent"):
                return None
            if not self.at_punct("("):
                return None  # a presence constraint alone, or nothing: not a bound
            inner = self._element_set_specs()
            if isinstance(inner, constraints.SingleValue):
                low = high = inner.value
            elif isinstance(inner, constraints.ValueRange) and not (
                inner.lower_open or inner.upper_open
            ):
                low, high = inner.lower, inner.upper
            else:
                return None
            if any(
                v is not None and (isinstance(v, bool) or not isinstance(v, int))
                for v in (low, high)
            ):
                return None
            seen[name] = (low, high)
            if (
                self.at("reserved", "PRESENT")
                or self.at("reserved", "ABSENT")
                or self.at("reserved", "OPTIONAL")
            ):
                return None
            if self.accept("punct", ","):
                continue
            break
        self.expect_punct("}")
        self._exception_spec()
        self.expect_punct(")")
        if seen.get("base") != (2, 2):
            return None
        return constraints.RealComponents(
            mantissa=seen.get("mantissa", constraints.UNBOUNDED),
            exponent=seen.get("exponent", constraints.UNBOUNDED),
        )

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
        """X.682 §9.1: `( CONSTRAINED BY { ... } )`, recorded verbatim."""
        self.expect_punct("(")
        self.expect("reserved", "CONSTRAINED") if self.at(
            "reserved", "CONSTRAINED"
        ) else self.take()
        if self.at_word("BY"):
            self.take()
        start = self.index
        if self.at_punct("{"):
            self._skip_balanced("{", "}")
        raw = self._raw_span(start, self.index)
        self._exception_spec()
        self.expect_punct(")")
        return ast.UserDefinedConstraintNode(raw)

    def _element_set_specs(self):
        """§49.4 `RootElementSetSpec [ "," "..." [ "," AdditionalElementSetSpec ] ]`."""
        self.expect_punct("(")
        if self.at_word("CONTAINING") or self.at_word("ENCODED"):
            raise self.error(
                "a CONTAINING / ENCODED BY constraint changes the contents octets "
                "(X.680 36), so it cannot be discarded like a value-set constraint"
            )
        root = self._unions()
        extensible, additions = False, None
        if self.accept("punct", ","):
            self.expect_punct("...")
            extensible = True
            if self.accept("punct", ","):
                # The AdditionalElementSetSpec: invisible to every encoding (X.691 §13.1, X.696
                # §8.2.2 g), and kept, so the model, the printer and every structural key built
                # from the constraint tell `(0..7, ..., 8..255)` from `(0..7, ...)`.
                additions = self._unions()
        self._exception_spec()
        self.expect_punct(")")
        return constraints.Extensible(root, additions) if extensible else root

    def _exception_spec(self) -> None:
        """X.680 53 `ExceptionSpec ::= "!" ExceptionIdentification | empty`, which a constraint or
        an extension marker ends with: a number, a value, or `Type : Value` telling the
        application what to do on an error. It restricts no value and no encoding sees it, so it
        is read and not kept; inside a constraint it used to take the constraint away with it."""
        if not self.accept("punct", "!"):
            return
        if self.at("number") or self.at_punct("-"):
            self.parse_signed_number()
        elif self.at("identifier") and not self.at_punct("<", 1):
            self.take()
        elif self.at("typereference") and self.at_punct(".", 1) and self.at("identifier", offset=2):
            self.index += 3  # §14.6 `modulereference.valuereference`
        else:
            self.parse_type()
            self.expect_punct(":")
            self.parse_value()

    def _specs_within(self, what: str):
        """The element set specs of a SIZE ("size") or a FROM ("alphabet"), whose every element
        decides octets: one this model does not read is refused there, never kept unread."""
        outer, self._within = self._within, what
        try:
            return self._element_set_specs()
        finally:
            self._within = outer

    def _unions(self):
        """§49.6 `A | B`, spelled `|` or `UNION`."""
        parts = [self._intersections()]
        while self.at_punct("|") or self.at_word("UNION"):
            self.take()
            parts.append(self._intersections())
        return parts[0] if len(parts) == 1 else constraints.Union(tuple(parts))

    def _intersections(self):
        """§49.7 `A ^ B`, spelled `^` or `INTERSECTION`."""
        parts = [self._exclusion()]
        while self.at_punct("^") or self.at_word("INTERSECTION"):
            self.take()
            parts.append(self._exclusion())
        return parts[0] if len(parts) == 1 else constraints.Intersection(tuple(parts))

    def _exclusion(self):
        """§49.8 `A EXCEPT B`, and `ALL EXCEPT B`: one element each side, bound more tightly than
        `^`, so `A ^ B EXCEPT C ^ D` excludes C from B alone. It used to end the whole
        intersection and make it unrepresentable, and `A EXCEPT B ^ C` did not parse at all."""
        if self.at_word("ALL"):
            self.take()
            if not self.at_word("EXCEPT"):
                raise self.error("ALL is a subtype element only in ALL EXCEPT (X.680 50.8)")
            base = None
        else:
            base = self._constraint_element()
            if not self.at_word("EXCEPT"):
                return base
        self.take()
        return constraints.Except(base, self._constraint_element())

    def _constraint_element(self):
        """§51 SubtypeElements: read, kept as `Unmodelled`, or refused.

        Kept is what no encoding rule sees whatever it holds: a pattern, an inner type constraint,
        a property setting, a table (`({Set})`), and a value written in braces, quotes and B or H,
        or as a real number, a NULL or a CHOICE value, since a single value restricts nothing PER
        or OER sees outside an INTEGER (X.691 10.3.17). Refused is what would decide octets and is
        not read: a value named through a module or an object, and anything unread inside SIZE or
        FROM."""
        if self.at_punct("("):  # a parenthesised element set
            return self._element_set_specs()
        if self.at_word("SIZE"):
            self.take()
            return constraints.Size(self._specs_within("size"))
        if self.at_word("FROM"):
            self.take()
            return constraints.PermittedAlphabet(self._specs_within("alphabet"))
        if self.at_word("WITH") or self.at_word("PATTERN") or self.at_word("SETTINGS"):
            return self._unread(self.index)
        if self.at_word("INCLUDES"):
            self.take()  # §51.3 `INCLUDES Type`: the same element as a bare `Type`
            return self._contained_type()
        tok = self.current
        if (
            tok.kind == "typereference"
            and not (self.at_punct(".", 1) and self.at("identifier", offset=2))
        ) or (
            tok.kind == "reserved"
            and tok.text not in _VALUE_WORDS
            and tok.text not in ("NULL", "MIN", "MAX")
        ):
            return self._contained_type()
        start = self.index
        low = self._endpoint_value(lower=True)
        if low is _UNREAD:
            return self._unread(start)
        lower_open = bool(self.accept("punct", "<"))
        if not self.at_punct(".."):
            if lower_open or low is None:
                raise self.error(
                    "MIN, MAX or `Value <` is a subtype element only in a range (X.680 51.4)"
                )
            if self.at_punct(":"):  # `identifier : Value`
                return self._unread(start)
            return constraints.SingleValue(low)
        self.take()
        upper_open = bool(self.accept("punct", "<"))
        high = self._endpoint_value(lower=False)
        if high is _UNREAD:
            return self._unread(start)
        return constraints.ValueRange(low, high, lower_open, upper_open)

    def _contained_type(self):
        """§51.3 a ContainedSubtype, every value of the type, or on an open type §51.6's
        TypeConstraint: the type by its name, or by its text when it is written in place
        (`IA5String`, `INTEGER (0..3)`, `Module.Type`). Only the lowering knows the type
        constrained, so it reads the one as the other."""
        start = self.index
        self.parse_type()
        return constraints.TypeReference(self._raw_span(start, self.index))

    def _unread(self, start: int):
        """The element that begins at token `start`, kept as its text (`constraints.Unmodelled`)."""
        self.index = start
        tok = self.current
        self._skip_element()
        if self.index == start:
            raise self.error(f"expected a subtype element, found {tok.text!a}", tok)
        if self._within:
            of = "SIZE" if self._within == "size" else "a permitted alphabet"
            raise self.error(f"{of} holds an element this compiler does not read (X.680 51)", tok)
        return constraints.Unmodelled(self._raw_span(start, self.index))

    def _endpoint_value(self, lower: bool):
        """§51.4.4 `Value | MIN` / `Value | MAX`; None is the unbounded endpoint."""
        if self.at_word("MIN") if lower else self.at_word("MAX"):
            self.take()
            return None
        tok = self.current
        if self.at_word("MIN") or self.at_word("MAX"):
            raise self.error("MIN is a range's lower endpoint and MAX its upper one (X.680 51.4)")
        if tok.kind == "number" or (self.at_punct("-") and self.peek(1).kind != "realnumber"):
            return self.parse_signed_number()
        if tok.kind == "cstring":
            self.take()
            return tok.text  # a permitted-alphabet endpoint
        if tok.kind == "reserved" and tok.text in ("TRUE", "FALSE"):
            self.take()
            return tok.text == "TRUE"
        if tok.kind in ("identifier", "typereference") and self.at_punct(".", 1):
            raise self.error(
                "a constraint's value is read when it is written or named, not taken from a module "
                "or an object (`Module.value`, `object.&field`)",
                tok,
            )
        if tok.kind == "identifier":
            # §51: an endpoint may be a DefinedValue -- `(0..ub)`, `SIZE (1..ub-name)`.
            # What `ub` denotes (a module value, an imported one, a dummy an instantiation
            # binds) is the lowering's question; dropping the constraint here was the old
            # answer, and under PER and OER it changed the octets.
            self.take()
            return constraints.ValueReference(tok.text)
        if self._within == "alphabet" and self.at_punct("{"):
            return self._cells()
        return _UNREAD

    def _cells(self):
        """§41.8 a Quadruple `{group, plane, row, cell}` or Tuple `{column, row}` inside FROM: the
        character it names, or `_UNREAD` when the braces hold anything else."""
        start, cells = self.index, []
        self.take()
        while self.at("number") and len(cells) < 4:
            cells.append(int(self.take().text))
            if not self.accept("punct", ","):
                break
        found = character_at(tuple(cells)) if self.accept("punct", "}") else None
        if found is None:
            self.index = start
            return _UNREAD
        return found

    def _skip_element(self) -> None:
        """Consume one element of a set spec whose form this model does not represent: to the `|`,
        `^`, `,`, `!` or operator word that ends it, or the `)` or `}` that closes the spec around
        it, past whatever nests inside it. A value set's spec is braced (X.680 16.7), and counting
        parentheses alone ran `{ ALL EXCEPT 1 }` past its brace to the end of the module."""
        depth = 0
        while self.current.kind != "end":
            if self.at_punct("(") or self.at_punct("{"):
                depth += 1
            elif self.at_punct(")") or self.at_punct("}"):
                if depth == 0:
                    return
                depth -= 1
            elif depth == 0 and (
                self.at_punct("|")
                or self.at_punct("^")
                or self.at_punct(",")
                or self.at_punct("!")
                or self.at_word("UNION")
                or self.at_word("INTERSECTION")
                or self.at_word("EXCEPT")
            ):
                return
            self.take()

    def _skip_balanced(self, opener: str, closer: str) -> None:
        depth = 0
        while self.current.kind != "end":
            if self.at_punct(opener):
                depth += 1
            elif self.at_punct(closer):
                depth -= 1
                if depth == 0:
                    self.take()
                    return
            self.take()
        raise self.error(f"unterminated {opener}")


def _numbered(items, taken: set[int], ascending: bool = False) -> tuple[ast.NamedNumber, ...]:
    """X.680 20's values for the enumeration items written without one. In the root they are the
    integers from 0 up that no item of the root names, in the order written: `{a(1), b, c}` has
    b 0 and c 2. After the marker (`ascending`) each is the smallest that the root does not have
    and that is above every addition before it: `{a, z(25), ..., d}` has d 1."""
    out = []
    free = 0
    for item, number in items:
        if number is None:
            while free in taken:
                free += 1
            number = free
            free += 1
        elif ascending:
            free = max(free, number + 1)
        out.append(ast.NamedNumber(item, number))
    return tuple(out)


def _component_lists_only(constraint) -> bool:
    """Whether every element of `constraint` is an inner type constraint on a component list
    (`WITH COMPONENTS { ... }`). Only a SEQUENCE, SET, CHOICE, REAL and the types defined as
    one take it, and no constraint on those is PER- or OER-visible (X.691 10.3.14, 10.3.18), so it
    says nothing about an encoding -- not even that an earlier constraint's extensibility is
    gone, since those types' own markers outlive any constraint (10.3.22)."""
    if isinstance(constraint, constraints.Unmodelled):
        return constraint.text.startswith("WITH COMPONENTS")
    if isinstance(constraint, (constraints.Union, constraints.Intersection)):
        return all(_component_lists_only(part) for part in constraint.parts)
    if isinstance(constraint, constraints.Extensible):
        return _component_lists_only(constraint.root) and (
            constraint.additions is None or _component_lists_only(constraint.additions)
        )
    if isinstance(constraint, constraints.Except):
        return (constraint.base is None or _component_lists_only(constraint.base)) and (
            _component_lists_only(constraint.excluded)
        )
    return False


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


def parse_module(text: str, source: str = "<asn1>") -> ast.ModuleNode:
    """Parse exactly one ModuleDefinition; trailing text is an error, not ignored."""
    parser = Parser(text, source)
    module = parser.parse_module()
    if parser.current.kind != "end":
        raise parser.error(f"unexpected {parser.current.text!a} after END")
    return module


def parse_modules(text: str, source: str = "<asn1>") -> list[ast.ModuleNode]:
    """Parse a file holding one or more modules (X.680 §13.1 ModuleDefinition*)."""
    parser = Parser(text, source)
    out: list[ast.ModuleNode] = []
    while parser.current.kind != "end":
        out.append(parser.parse_module())
    return out


__all__ = ["Parser", "parse_module", "parse_modules", "render_tokens"]

"""Lower a parsed X.680 module onto the `bcir.asn1.schema` encoder model.

Three X.680 rules live here rather than in the parser, because each needs the whole
module in view:

* **§31.2.1 the tag default.** A `[0] Type` with no IMPLICIT/EXPLICIT keyword means
  whichever the module's `DEFINITIONS ... TAGS` header declared. The parser keeps
  `mode=None` so the printer can reproduce the source; this pass resolves it.
* **§31.2.7 the CHOICE exception.** In an IMPLICIT or AUTOMATIC module a tag is still
  EXPLICIT when it is applied to a CHOICE or an open type. An implicit tag REPLACES
  the base tag, and a CHOICE has no tag of its own (§29.1) -- replacing it would erase
  the only marker of which alternative was chosen. This is a correctness rule, not a
  style one: getting it wrong produces octets a conforming peer cannot decode.
* **§12.3 / Annex automatic tagging.** In an AUTOMATIC TAGS module, a SEQUENCE / SET /
  CHOICE whose components bear NO tags at all has context tags 0, 1, 2, … assigned in
  order. The "none of them are tagged" precondition matters -- a partially tagged list
  keeps the author's tags untouched.

Recursion is handled with a lazy reference (`schema.Reference`) rather than refused: real
modules define mutually recursive types, and the encoder model is eager dataclasses
that cannot be built bottom-up for a cycle. Every encoding rule follows the reference through
`schema.resolve` and holds a value to `schema.MAX_RECURSION` levels of it; the containment
graph (`containment_graph`, `recursive_types`) names each cycle for a rail that cannot carry one.
"""

from __future__ import annotations

import dataclasses
import enum
import hashlib
import itertools
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from decimal import Decimal

from bcir.asn1 import constraints as _constraints
from bcir.asn1.codec import NULL, Asn1Null, Oid, RelativeOid
from bcir.asn1.pdv import associated_type, pdv_name
from bcir.asn1.schema import (
    MAX_RECURSION,
    Asn1Type,
    Choice,
    Component,
    IncompleteReference,
    Module,
    ObjectSetTable,
    OpenType,
    Primitive,
    Reference,
    Sequence,
    SequenceOf,
    Set,
    SetOf,
    additions_violation,
    flat_components,
    resolve,
    settled_bits,
)
from bcir.asn1.tags import Asn1Error, TagClass, Universal
from bcir.asn1.values import (
    MAX_NAMED_BITS,
    BitString,
    base10_value,
    binary64,
    char_admitted,
    character_at,
    exact_binary64,
    iri_violation,
    is_restricted_string,
    oid_violation,
    real_key,
    time_violation,
)

from . import ast
from .lexer import Asn1SyntaxError

#: X.680 Table 1: built-in type name -> universal class tag number.
UNIVERSAL_OF = {
    "BOOLEAN": Universal.BOOLEAN,
    "INTEGER": Universal.INTEGER,
    "BIT STRING": Universal.BIT_STRING,
    "OCTET STRING": Universal.OCTET_STRING,
    "NULL": Universal.NULL,
    "OBJECT IDENTIFIER": Universal.OBJECT_IDENTIFIER,
    "ObjectDescriptor": Universal.OBJECT_DESCRIPTOR,
    "EXTERNAL": Universal.EXTERNAL,
    "REAL": Universal.REAL,
    "ENUMERATED": Universal.ENUMERATED,
    "EMBEDDED PDV": Universal.EMBEDDED_PDV,
    "UTF8String": Universal.UTF8_STRING,
    "RELATIVE-OID": Universal.RELATIVE_OID,
    "TIME": Universal.TIME,
    "NumericString": Universal.NUMERIC_STRING,
    "PrintableString": Universal.PRINTABLE_STRING,
    "TeletexString": Universal.TELETEX_STRING,
    "T61String": Universal.TELETEX_STRING,
    "VideotexString": Universal.VIDEOTEX_STRING,
    "IA5String": Universal.IA5_STRING,
    "UTCTime": Universal.UTC_TIME,
    "GeneralizedTime": Universal.GENERALIZED_TIME,
    "GraphicString": Universal.GRAPHIC_STRING,
    "VisibleString": Universal.VISIBLE_STRING,
    "ISO646String": Universal.VISIBLE_STRING,
    "GeneralString": Universal.GENERAL_STRING,
    "UniversalString": Universal.UNIVERSAL_STRING,
    "CHARACTER STRING": Universal.CHARACTER_STRING,
    "BMPString": Universal.BMP_STRING,
    "DATE": Universal.DATE,
    "TIME-OF-DAY": Universal.TIME_OF_DAY,
    "DATE-TIME": Universal.DATE_TIME,
    "DURATION": Universal.DURATION,
    "OID-IRI": Universal.OID_IRI,
    "RELATIVE-OID-IRI": Universal.RELATIVE_OID_IRI,
}


class Asn1SemanticError(Exception):
    """A module that parses but does not describe a usable type."""


class _SchemaRefusal(Asn1SemanticError, Asn1Error):
    """A schema-level refusal (`Asn1Error`) met while lowering: a CHOICE whose alternatives share a tag, a constraint
    no value satisfies, a reference that names only itself. It is the module's refusal, in the words the schema
    model gave it, so the census reads it as one (`corpus.census`'s "lower" stage) rather than as the front end
    raising instead of refusing; it stays an `Asn1Error` for a caller that catches the schema's errors."""


def _refusing(build):
    """`build()`, a schema-level refusal it raises made the module's (`_SchemaRefusal`)."""
    try:
        return build()
    except Asn1SemanticError:
        raise
    except Asn1Error as exc:
        raise _SchemaRefusal(str(exc)) from None


class _Forward(Reference):
    """A forward reference to a type still being built (a recursive definition).

    It is the one placeholder every encoding rule follows (`bcir.asn1.schema.Reference`),
    and it also names the lowerer building its target. A tag over the reference has to be
    decided before that target exists (X.680 §31.2.7: EXPLICIT over a CHOICE or an open
    type), and only that lowerer can read the definition it is building
    (`Lowerer._forward_choice_or_open`). The link is dropped once the module is complete."""

    def __init__(self, target_name: str, registry: dict, name: str, cycle, lowerer, tags=()):
        super().__init__(target_name, registry, name, cycle, tags)
        self.lowerer = lowerer


@dataclass
class LoweredModule:
    """A compiled module plus the metadata the encoder model does not carry."""

    module: Module
    tag_default: str
    node: ast.ModuleNode | None = None
    #: type name -> (TagClass, number, mode) for a type ASSIGNED a tag
    #: (`Name ::= [APPLICATION 1] IMPLICIT SEQUENCE {...}`), as written. The type itself
    #: carries the tag (`Asn1Type.tags`), so a direct encode, a component and an element
    #: naming it all put it on the wire; this is the record of what the source said.
    assigned_tags: dict[str, tuple] = field(default_factory=dict)
    #: The modules this one was lowered against, so a parameterized assignment it defines
    #: can be instantiated by another module in THIS module's environment (X.683 §9.8).
    imports: dict = field(default_factory=dict)

    def __getattr__(self, item):  # convenience delegation
        if item in ("module", "imports", "node"):  # never delegate the fields themselves
            raise AttributeError(item)
        return getattr(self.module, item)

    @property
    def recursive(self) -> dict[str, tuple[str, ...]]:
        """Every recursive type, with the strongly connected component of the containment
        graph it belongs to (`recursive_types`): `{"A": ("A", "B"), "B": ("A", "B")}`.
        Computed when asked, so lowering a module does not pay for it."""
        cached = self.__dict__.get("_recursive")
        if cached is None:
            cached = recursive_types(self.node) if self.node is not None else {}
            self.__dict__["_recursive"] = cached
        return cached


class Lowerer:
    def __init__(self, node: ast.ModuleNode, imports: dict[str, Module] | None = None):
        self.node = node
        self.assignments = node.type_assignments()
        #: X.681 §9 class definitions, by name. Needed because `CLASS.&field` resolves to
        #: the field's DECLARED type when it is a value field, and only to an open type
        #: when it is a type field -- the class definition is the only place that says
        #: which, so a front-end without this table has to guess.
        self.classes = {a.name: a for a in node.assignments if isinstance(a, ast.ClassAssignment)}
        self.imported = imports or {}
        self.types: dict[str, Asn1Type] = {}
        self.assigned_tags: dict[str, tuple] = {}
        self.objects = {a.name: a for a in node.assignments if isinstance(a, ast.ObjectAssignment)}
        self.object_sets = {
            a.name: a for a in node.assignments if isinstance(a, ast.ObjectSetAssignment)
        }
        self._tables: dict[str, ObjectSetTable] = {}
        #: X.683 §8.2 parameterized assignments, by name. They are NOT lowered eagerly:
        #: §9.7 makes instantiation a substitution of actuals for dummy references, so
        #: there is nothing to build until a reference supplies them.
        self.parameterized = {
            a.name: a for a in node.assignments if isinstance(a, ast.ParameterizedAssignment)
        }
        #: Instances of parameterized types, by their structural key (X.683 §9.7). The key
        #: is built from actuals in which every enclosing dummy has already been replaced,
        #: so it names what the instance MEANS; nothing is ever installed in the module's
        #: own tables under a dummy's name, which is what made the old memo capture names.
        self._instances: dict[str, Asn1Type] = {}
        self._instances_in_progress: set[str] = set()
        #: The substituted body of each instance being built, by key: what a tag over a
        #: recursive reference to that instance is decided from (§31.2.7).
        self._instance_bodies: dict[str, object] = {}
        #: Lowerers of imported modules whose templates this module instantiates, by name.
        self._children: dict[str, Lowerer] = {}
        #: Rows of objects lowered in ANOTHER module and handed in as actuals (§9.8).
        self._prebuilt_rows: dict[str, dict] = {}
        self._in_progress: set[str] = set()
        #: The types and instances being built, in the order their definitions were entered,
        #: as (key, name): the path a recursive reference's containment cycle is read from.
        self._building: list[tuple[str, str]] = []
        #: Every recursive reference this lowerer made, checked once the module is complete.
        self._forwards: list[_Forward] = []
        #: The SEQUENCEs, SETs and CHOICEs whose distinct tags wait for a type still being built.
        self._deferred_tags: list[Sequence | Set | Choice] = []
        #: The constraints written on a type still being built, each as its refusal.
        self._unapplied: list[str] = []
        #: Tags decided over a reference before its type was built, with the decision:
        #: confirmed against the built type once the module is complete.
        self._decided_early: list[tuple[_Forward, bool]] = []
        #: Value assignments being lowered: `a INTEGER ::= b` with `b INTEGER ::= a` names
        #: itself, and is refused rather than recursed (`_assigned_value`).
        self._values_in_progress: set[str] = set()
        #: What each template's dummies stand for, by (template, position): it depends on the
        #: template alone, so it is decided once rather than at every instantiation.
        self._dummy_kinds: dict[tuple[str, int], str] = {}
        #: The dummies whose kind is being decided: one governed by itself is refused, not followed.
        self._classifying: set[tuple[str, int]] = set()
        #: The COMPONENTS OF expansions whose components are being lowered, as (id(owner), id(body)), since
        #: the last named type entered: `S ::= SEQUENCE { c SEQUENCE { COMPONENTS OF S } }` would include
        #: S's components inside one of them again at every level, a type with no end.
        self._including: list[tuple[int, str]] = []
        #: The selection types being built, as (id(owner), CHOICE, alternative): `a < C` naming itself.
        self._selecting: set[tuple[int, str, str]] = set()

    # --- entry point ------------------------------------------------------------------

    def run(self) -> LoweredModule:
        for name in self.node.exports or ():
            listed = [
                item.module for item in self.node.imports for each in item.symbols if each == name
            ]
            made = len(listed) + (_assigned(self.node, name, object) is not None)
            if made != 1:
                raise Asn1SemanticError(
                    f"module {self.node.name}: EXPORTS lists {name!a}, which the module "
                    f"{'assigns or imports more than once' if made else 'neither assigns nor imports'} "
                    f"(X.680 13.13 a)"
                )
        for name in self.assignments:
            self._type_by_name(name)
        self._finish(self.node.name)
        for name, assignment in self.node.value_assignments().items():
            self._assigned_value(assignment, name)  # one no type uses is held to its type too
        self._finish(self.node.name)
        label = f"module {self.node.name}"
        oid = self._oid(self.node.oid, label, definitive=True) if self.node.oid else ()
        module = Module(self.node.name, oid, dict(self.types))
        return LoweredModule(
            module,
            self.node.tag_default,
            self.node,
            dict(self.assigned_tags),
            dict(self.imported),
        )

    def _finish(self, module: str) -> None:
        """What waited for the module to be complete, decided now -- over this lowerer and the
        lowerers of imported modules whose templates it instantiated (§9.8), each check over
        all of them before the next:

          * every recursive reference names a type: `A ::= B` with `B ::= A` passes through
            no constructor, so it names no type at all and has no value to encode;
          * no constraint was written on one of them, whose type was not there to read it on;
          * a tag decided over a reference before its type existed agrees with the type built
            (§31.2.7), so a definition the syntax was misread from is refused, never encoded;
          * the distinct tags of every SEQUENCE, SET and CHOICE that holds one still being built
            when it was (X.680 §25.6, §27.3, §29.3)."""
        lowerers: list[Lowerer] = []
        pending = [self]
        while pending:
            lowerer = pending.pop()
            if all(lowerer is not done for done in lowerers):
                lowerers.append(lowerer)
                pending.extend(lowerer._children.values())
        for forward in (f for lowerer in lowerers for f in lowerer._forwards):
            try:
                resolve(forward)
            except Asn1Error:
                raise Asn1SemanticError(
                    f"module {module}: {forward.name} is defined only as a reference to itself "
                    f"({' -> '.join(forward.cycle)}); a recursive definition has to pass "
                    f"through a SEQUENCE, SET, CHOICE, SEQUENCE OF or SET OF, or it names no "
                    f"type"
                ) from None
        for message in (m for lowerer in lowerers for m in lowerer._unapplied):
            raise Asn1SemanticError(message)
        for reference, decided in (d for lowerer in lowerers for d in lowerer._decided_early):
            if _refusing(lambda reference=reference: _needs_explicit_tag(reference)) != decided:
                raise Asn1SemanticError(
                    f"module {module}: a tag over {reference.name} was decided "
                    f"{'EXPLICIT' if decided else 'IMPLICIT'} before {reference.name} was "
                    f"built, and the type built disagrees (X.680 31.2.7); tag the reference "
                    f"EXPLICITly"
                )
        for kind in (c for lowerer in lowerers for c in lowerer._deferred_tags):
            try:
                kind.check_tags()
            except Asn1Error as exc:
                raise Asn1SemanticError(f"module {module}: {exc}") from None
            if isinstance(kind, Choice):
                kind.tags_checked = True
        for lowerer in lowerers:
            for forward in lowerer._forwards:
                forward.lowerer = None  # the schema does not keep a lowerer alive
            lowerer._forwards, lowerer._decided_early, lowerer._deferred_tags = [], [], []

    def _held_tags(self, built):
        """`built`, a SEQUENCE or SET, once the tags of its components are known to be distinct."""
        try:
            built.check_tags()
        except IncompleteReference:
            self._deferred_tags.append(built)  # decided once the module is complete
        except Asn1Error as exc:
            raise Asn1SemanticError(str(exc)) from None
        return built

    def _oid(
        self, value: ast.OidValue, label: str, *, relative: bool = False, definitive: bool = False
    ) -> tuple[int, ...]:
        """The arcs an object identifier value lists (X.680 32.3), or a RELATIVE-OID one (33.3). Each
        is a number, `name(number)`, a name X.660 gives an arc from where the value has come to --
        which wins over a value of that name (32.8), and which a RELATIVE-OID value has no use for --
        or a DefinedValue: an INTEGER's one arc, or all of an OBJECT IDENTIFIER value's at the start
        (32.5) and of a RELATIVE-OID value's from the second arc on (32.6). A module's own object
        identifier (`definitive`) names no defined value (13.8)."""
        arcs: list[int] = []
        for at, arc in enumerate(value.arcs):
            name = arc.name
            if arc.number is not None and not (
                name is None and isinstance(arc.number, ast.PreLowered)
            ):
                arcs.append(self._number(arc.number, label, "32.4"))
                continue
            known = None if relative else _ARC_NAMES.get(tuple(arcs), {}).get(name)
            if known is not None:
                arcs.append(known)
                continue
            if name is None:
                defined = arc.number.payload  # a template's dummy (X.683 9.7)
            else:
                found = None if definitive else self._value_named(name)
                if found is None:
                    raise Asn1SemanticError(
                        f"{label}: object identifier arc {name!a} "
                        + (
                            "names no value"
                            if "." in name
                            else f"has no number and is not a well-known arc name; write it as "
                            f"{name}(n)"
                        )
                    )
                defined = found[1]._assigned_value(found[0], name)
            if type(defined) is int:
                number = arc.number if name is None else ast.RefValue(name)
                arcs.append(self._number(number, label, "32.4"))
            elif isinstance(defined, RelativeOid) and (relative or len(arcs) > 1):
                arcs.extend(defined)
            elif isinstance(defined, Oid) and not (relative or at):
                arcs.extend(defined)
            else:
                called = next(text for kinds, text in _HELD_AS if isinstance(defined, kinds))
                raise Asn1SemanticError(
                    f"{label}: object identifier component {'a dummy' if name is None else ascii(name)} "
                    f"is {called}, which has no place there "
                    f"(X.680 {'33.5' if relative else '32.5, 32.6'})"
                )
        problem = oid_violation(arcs, relative=relative)
        if problem:
            raise Asn1SemanticError(f"{label}: {problem}")
        return tuple(arcs)

    def _number(self, number, label: str, clause: str, signed: bool = False) -> int:
        """A number as the notation writes it, or the INTEGER value named in its place: the module's
        value of that name, never the name the type itself gives a number (X.680 19.4, 22.5)."""
        if isinstance(number, ast.RefValue):
            found = self._value_named(number.name)
            if found is None:
                raise Asn1SemanticError(
                    f"{label}: {number.name!a} stands for a number and names no value (X.680 {clause})"
                )
            value = found[1]._assigned_value(found[0], number.name, _INTEGER)
        else:
            value = number.payload if isinstance(number, ast.PreLowered) else number
        if type(value) is not int or (value < 0 and not signed):
            raise Asn1SemanticError(
                f"{label}: {number.name if isinstance(number, ast.RefValue) else 'a dummy'} is no "
                f"{'' if signed else 'non-negative '}INTEGER value (X.680 {clause})"
            )
        return value

    # --- types ------------------------------------------------------------------------

    def _type_by_name(self, name: str) -> Asn1Type:
        if name in self.types:
            return self.types[name]
        if name in self._in_progress:
            return self._forward(name, self.types, name)  # a recursive definition
        if name not in self.assignments:
            found = self._imported_type(name)
            if found is not None:
                return found
            source = self._source(name)
            raise Asn1SemanticError(
                f"module {self.node.name}: type {name!a} is referenced but never "
                f"assigned, and no IMPORTS provides it"
                if source is None
                else f"module {self.node.name}: type {name!a} is imported from {source}, which "
                + ("does not offer it" if source in self.imported else "is not available")
            )
        self._in_progress.add(name)
        self._building.append((name, name))
        # a named type: its recursion is a Reference, so no COMPONENTS OF expansion is open inside it
        including, self._including = self._including, []
        try:
            built = self._type(self.assignments[name], name)
        finally:
            self._in_progress.discard(name)
            self._building.pop()
            self._including = including
        self.types[name] = built
        return built

    # --- names of other modules (X.680 13) -----------------------------------------------

    def _source(self, name: str) -> str | None:
        """The module IMPORTS lists `name` from, None where it lists it from none. A name two
        modules' lists share means neither by itself: it is written with its module."""
        sources = _sources(self.node, name)
        if len(sources) > 1:
            raise Asn1SemanticError(
                f"module {self.node.name}: {name!a} is imported from {' and from '.join(sources)}; "
                f"write it with its module, as {sources[0]}.{name} (X.680 13)"
            )
        return sources[0] if sources else None

    def _named_modules(self) -> list[tuple[str, object]]:
        """The modules IMPORTS takes something from, in its order: where a name it does not list may
        still come from. A module it does not mention is out of reach, whatever file it is in."""
        named = dict.fromkeys(item.module for item in self.node.imports)
        return [(name, self.imported[name]) for name in named if name in self.imported]

    def _only(self, name: str, found: dict):
        """The one thing the imported modules assign under `name`, which IMPORTS does not list:
        `found` by module. Two that differ are not chosen between."""
        if len(found) > 1:
            raise Asn1SemanticError(
                f"module {self.node.name}: {name!a} is not imported, and {' and '.join(found)} "
                f"each assign one; name its module in IMPORTS"
            )
        return next(iter(found.values()), None)

    def _imported_type(self, name: str):
        """The type `name`, which this module does not assign, denotes: the one its module offers
        when IMPORTS lists it (`_exported_type`), else the one an imported module assigns
        (RFC 6960's OCSP-2013-08 uses CRLReason and never imports it). None when there is none."""
        source = self._source(name)
        if source is not None:
            return _exported_type(self.imported.get(source), name)
        reach = self._named_modules()
        only = self._only(
            name, {key: m for key, m in reach if name in m.types and _exports(m, name)}
        )
        return None if only is None else only.types[name]

    def _named_type(self, node: ast.TypeRef):
        """The type a reference denotes, None when its module offers none of that name."""
        if node.module is None or node.module == self.node.name:
            return self._type_by_name(node.name)
        return _exported_type(self.imported.get(node.module), node.name)

    def _imported_assignment(self, name: str, kind):
        """The assignment of `kind` that `name`, which this module does not assign, denotes, with
        the lowerer of the module that makes it: from the module IMPORTS lists it from, else from
        the one imported module that makes one. None when no module does."""
        source = self._source(name)
        if source is not None:
            return self._offered(source, name, kind)
        found = {}
        for module_name, imported in self._named_modules():
            made = _assigned(getattr(imported, "node", None), name, kind)
            if made is not None and _exports(imported, name):
                found[module_name] = (made, module_name, imported)
        only = self._only(name, found)
        return None if only is None else (only[0], self._child(*only[1:]))

    def _offered(self, module_name: str, name: str, kind, via: tuple = ()):
        """The assignment of `kind` a module offers under `name`, with its lowerer: one it makes, or
        one it imports from one module, and so passes on (RFC 5912's PKIX1Explicit-2009 passes
        ORAddress on). `_exported_type` asks the same of a type."""
        imported = self.imported.get(module_name)
        inner = getattr(imported, "node", None)
        if inner is None or id(inner) in via or not _exports(imported, name):
            return None
        made = _assigned(inner, name, kind)
        if made is not None:
            return made, self._child(module_name, imported)
        sources = _sources(inner, name)
        if len(sources) != 1:
            return None
        return self._child(module_name, imported)._offered(
            sources[0], name, kind, via + (id(inner),)
        )

    def _elsewhere(self, name: str, kind):
        """`_imported_assignment` for a reference as written: `Module.name` is what that module
        offers, or this module's own when it names this one."""
        module_name, dot, plain = name.rpartition(".")
        if not dot:
            return self._imported_assignment(name, kind)
        if module_name != self.node.name:
            return self._offered(module_name, plain, kind)
        made = _assigned(self.node, plain, kind)
        return (made, self) if made is not None else self._imported_assignment(plain, kind)

    def _forward(self, key: str, registry: dict, name: str) -> _Forward:
        """A reference to the type or instance `key`, still being built: it closes the
        containment cycle from `key` through everything entered since, back to `key`."""
        keys = [entry[0] for entry in self._building]
        start = keys.index(key) if key in keys else len(keys)
        cycle = tuple(entry[1] for entry in self._building[start:]) + (name,)
        forward = _Forward(key, registry, name, cycle, self)
        self._forwards.append(forward)
        return forward

    def _type(self, node, label: str) -> Asn1Type:
        if isinstance(node, ast.PreLowered):
            if node.kind != _TYPE:
                raise Asn1SemanticError(
                    f"{label}: a {node.kind} actual is used where a type is required"
                )
            if node.tag is None:
                return node.payload
            # A tagged actual standing where no component peels its tag -- the whole body of
            # `Id {T} ::= T`, an element of SEQUENCE OF T: the tag goes with the type, as
            # resolved in the module that wrote it (X.683 9.8).
            cls, number, explicit = node.tag
            return self._with_tag(node.payload, cls, number, explicit)
        if isinstance(node, ast.DummyType):
            return self._type(node.actual, label)
        if isinstance(node, ast.TypeRef):
            found = self._named_type(node)
            if found is None:
                raise Asn1SemanticError(
                    f"{label}: external reference {node.module}.{node.name} is not "
                    f"available; pass the module in `imports`"
                )
            return found

        if isinstance(node, ast.ParameterizedRef):
            return self._instantiate(node, label)

        if isinstance(node, ast.Constrained):
            built = self._type(node.inner, label)
            return self._apply_constraints(built, node.constraints, label)

        if isinstance(node, ast.OpenTypeNode):
            return self._open_type(node, label)

        if isinstance(node, ast.Builtin):
            return self._builtin(node, label)

        if isinstance(node, ast.Tagged):
            # A tagged type (`Name ::= [APPLICATION 1] IMPLICIT SEQUENCE {...}`, or an
            # element's `SEQUENCE OF [0] INTEGER`). X.680 §31 makes it a type, so the tag is
            # the built type's own (`Asn1Type.tags`) and goes wherever the type goes: a
            # direct encode, every component and element naming it, and the tag-ordered SETs
            # and CHOICEs of X.691 §21 / X.696 §18.2. The type model used to carry tags on
            # components only, so a component's own tag over a tagged type, an element's tag
            # and an outermost encode all dropped one (audit 2026-10-06 §4.4).
            inner, number, mode, cls = self._peel(node, label)
            self.assigned_tags[label] = (cls, number, mode)
            built = self._type(inner, label)
            return self._with_tag(built, cls, number, self._explicit(mode, built, inner))

        if isinstance(node, ast.SequenceOfType):
            element = self._type(node.element, f"{label} element")
            name = f"SEQUENCE OF {_render_name(node.element)}"
            return SequenceOf(element, name, **_item_names(node))

        if isinstance(node, ast.SetOfType):
            element = self._type(node.element, f"{label} element")
            return SetOf(element, f"SET OF {_render_name(node.element)}", **_item_names(node))

        if isinstance(node, ast.SequenceType):
            comps, ext, trailing = self._components(node.components, label, ast.SequenceType)
            return self._held_tags(Sequence(comps, label, ext, trailing=trailing))

        if isinstance(node, ast.SetType):
            comps, ext, trailing = self._components(node.components, label, ast.SetType)
            return self._held_tags(Set(comps, label, ext, trailing=trailing))

        if isinstance(node, ast.SelectionType):
            return self._selection(node, label)

        if isinstance(node, ast.ChoiceType):
            alts, ext, _ = self._components(node.alternatives, label, ast.ChoiceType)
            built = _refusing(lambda: Choice(alts, label, ext))
            if not built.tags_checked:  # a recursive alternative: decided once the module is
                self._deferred_tags.append(built)
            return built

        raise Asn1SemanticError(f"{label}: unsupported type node {type(node).__name__}")

    def _apply_constraints(self, built: Asn1Type, applied, label: str) -> Asn1Type:
        """Attach a constraint to the type it constrains.

        Only the types whose ENCODING depends on a constraint carry one: an integer or a
        string (X.696 §10/§13/§14/§27) and a sequence-of/set-of (its SIZE bounds the
        occurrence count). A constraint on anything else is dropped, because there is no
        encoding decision for it to inform -- and it is still checked for satisfiability
        first, so an empty value set is not silently discarded along with it.
        """
        from bcir.asn1.constraints import component_lists_only, require_satisfiable, serial

        built = self._followed(built)
        # X.682 §11 CONTAINING / ENCODED BY and §9 CONSTRAINED BY are not element set specs
        # and never reach the value-set machinery: §11 says what the contents octets ARE,
        # and §9 is explicitly "a special form of ASN.1 comment" (§9 NOTE 1). Each keeps its
        # place in the series as None, since a constraint no encoding sees still ends the
        # extensibility of the ones before it (X.691 §10.3.20).
        contents = [c for c in applied if isinstance(c, ast.ContentsConstraintNode)]
        identified = pdv_name(built)
        if identified in ("EMBEDDED PDV", "CHARACTER STRING") and any(
            not isinstance(c, ast.UserDefinedConstraintNode) for c in applied
        ):
            raise Asn1SemanticError(
                f"{label}: a constraint on {identified} can fix its identification, and PER then "
                f"encodes the data value alone (X.691 10.3.15, 28.1, 31.1); this compiler does "
                f"not read one"
            )
        # A component list on any type but REAL says nothing about an encoding, and REAL's are read.
        real = _universal_of(built) == Universal.REAL
        for constraint in applied:
            if component_lists_only(constraint) and not (real or isinstance(built, Reference)):
                _held_constraint(constraint, built, label)
        applied = [
            None
            if isinstance(c, (ast.ContentsConstraintNode, ast.UserDefinedConstraintNode))
            else c
            for c in applied
            if real or not component_lists_only(c)
        ]
        if contents:
            spec = contents[0]
            if (
                not isinstance(built, Primitive)
                or built.universal not in (Universal.OCTET_STRING, Universal.BIT_STRING)
                or built.named_bits
            ):
                raise Asn1SemanticError(
                    f"{label}: a contents constraint applies only to OCTET STRING and to "
                    f"BIT STRING without a NamedBitList (X.682 11.3)"
                )
            built = replace(
                built,
                contains=(
                    self._type(spec.contained, f"{label} CONTAINING")
                    if spec.contained is not None
                    else None
                ),
                encoded_by=self._encoded_by(spec.encoded_by, label),
            )
        if not applied:
            return built
        unread = next((c for c in applied if c is not None), None)
        if unread is not None and isinstance(built, Reference):
            # Refused once the module is complete (`_finish`): a type that names only itself is that
            # before it is a type this constraint cannot be read on.
            self._unapplied.append(
                f"{label}: constraint {unread} is applied to {built.name}, a type that contains "
                f"itself and is still being built here; write it where {built.name} is defined"
            )
            return built
        inner = getattr(built, "constraint", None)
        characters = None
        if isinstance(built, Primitive) and is_restricted_string(built.universal):
            characters = int(built.universal)
        resolved = self._read_constraints(built, applied, label)
        combined = serial(resolved)
        if inner is not None:
            # SERIAL APPLICATION (X.680 §50.11, X.691 §10.3.20/§10.3.21). `NameString
            # (SIZE(1))` constrains a type that is ALREADY constrained, and the effective
            # constraint is the intersection of the two, not the outer one: the outer SIZE
            # narrows the length while NameString's permitted alphabet survives untouched.
            # Overwriting here silently widened the alphabet back to the base type's, which
            # is invisible to BER/DER/OER -- they encode the value identically either way --
            # and changes the WIDTH of every character under PER (X.691 §30.5.2).
            #
            # §50.11 also DROPS the parent's extension marker: the serially applied
            # constraint behaves "as if the constraint had been applied to the parent type
            # without its extension marker". So the parent is stripped before intersecting,
            # and the result is extensible only if the OUTER constraint says so. The same holds
            # of two constraints written one after the other on one type, which `serial` applies
            # above: `(SIZE (1..10, ...)) (FROM ("A".."D"))` kept its bit (X.691 B.3, A14).
            combined = serial((inner, combined))
        _refusing(lambda: require_satisfiable(combined, label, characters))
        if isinstance(built, (Primitive, SequenceOf, SetOf)):
            return replace(built, constraint=combined)
        return built

    def _read_constraints(self, built: Asn1Type, applied, label: str) -> list:
        """Each of the constraints `applied` to `built` one after another, None for one that holds no
        values, with its names and contained subtypes replaced by what they stand for and every value
        it writes one that the type has."""
        from bcir.asn1.constraints import closed_ends, outside_root, serial

        inner = getattr(built, "constraint", None)
        universal = _universal_of(built)
        ended = universal == Universal.REAL or (universal and is_restricted_string(universal))
        resolved = []
        for constraint in applied:
            if constraint is not None:
                before = serial([inner, *resolved, None])
                if universal == Universal.REAL:
                    constraint = self._real_constraint(constraint, built, before, label)
                # The parent type holds what the constraint itself writes. A contained subtype may be
                # wider than its parent, and then contributes the values the two share (X.680 51.3).
                read = self._resolve_constraint(constraint, built, label, contained=False)
                read = _held_constraint(read, built, label)
                read = self._resolve_constraint(read, built, label, parent=before)
                constraint = _refusing(
                    lambda c=read, parent=before: closed_ends(
                        c, parent, int(universal) if ended else None, label
                    )
                )
            resolved.append(constraint)
        if universal == Universal.INTEGER:
            for index, constraint in enumerate(applied):
                parent = serial([inner, *resolved[:index], None])
                if parent is None or constraint is None:
                    continue
                written = self._resolve_constraint(constraint, built, label, contained=False)
                named = outside_root(parent, written)
                if named:
                    raise Asn1SemanticError(
                        f"{label}: constraint {written} names {named[0]}, which the type it is "
                        f"applied to does not have in its extension root (X.680 50.11; X.691 B.3)"
                    )
        return resolved

    def _real_constraint(self, constraint, built: Asn1Type, before, label: str):
        """`constraint` of a REAL with the elements read that the parser kept as text, not knowing the
        type: its component lists, and the values and ranges only a REAL has. A number is a REAL
        value here, base 2 where `before`, the constraint so far, leaves no other (X.680 21.8)."""
        governor = replace(built, constraint=before)

        def value(node, scope=None):
            if isinstance(node, int) and not isinstance(node, bool):
                node = ast.IntValue(node)
            if not isinstance(node, ast.VALUES):
                return node  # MIN or MAX, a name, a dummy's value or one of another type
            return self.value(_substitute(node, scope) if scope else node, governor, label)

        def go(node, scope=None):
            if isinstance(node, _constraints.Unmodelled):
                if node.text.startswith("WITH COMPONENTS "):
                    return self._real_components(node, label)
                if node.text.startswith(("WITH ", "PATTERN ", "SETTINGS ")):
                    return node  # no element of a REAL: `_held_constraint` refuses it
                return go(self._reparse(node.text, "REAL value or range", label), node.scope)
            if isinstance(node, _constraints.SingleValue):
                return _constraints.SingleValue(value(node.value, scope))
            if isinstance(node, _constraints.ValueRange):
                low, high = value(node.lower, scope), value(node.upper, scope)
                return replace(node, lower=low, upper=high)
            if isinstance(node, (_constraints.Union, _constraints.Intersection)):
                return type(node)(tuple(map(go, node.parts)))
            if isinstance(node, _constraints.Extensible):
                return _constraints.Extensible(
                    go(node.root), None if node.additions is None else go(node.additions)
                )
            if isinstance(node, _constraints.Except):
                return _constraints.Except(
                    None if node.base is None else go(node.base), go(node.excluded)
                )
            return node

        return go(constraint)

    def _real_components(self, node, label: str) -> _constraints.RealComponents:
        """X.680 51.8's inner type constraint on REAL's associated type (21.5), kept as the text of
        `node`: its components in order, each at most once, none of them OPTIONAL, and each
        constraint one of an INTEGER."""
        partial, written = self._reparse(node.text, "component list", label)
        held, left = [], list(_REAL_PARTS)
        for name, constraint, present in written:
            if name not in left:
                known = name in _REAL_PARTS
                why = "once each, in that order (X.680 51.8.6)" if known else "and no other (21.5)"
                raise Asn1SemanticError(
                    f"{label}: {name!a} in a REAL's WITH COMPONENTS: it has the components mantissa, "
                    f"base and exponent, {why}"
                )
            del left[: left.index(name) + 1]
            if present:
                raise Asn1SemanticError(
                    f"{label}: {present} constrains a component marked OPTIONAL (X.680 51.8.10.1), and "
                    f"a REAL's {name} is not"
                )
            if isinstance(constraint, ast.ContentsConstraintNode):
                raise Asn1SemanticError(
                    f"{label}: a contents constraint applies only to OCTET STRING and to BIT STRING "
                    f"without a NamedBitList (X.682 11.3), not to a REAL's {name}"
                )
            if constraint is None or isinstance(constraint, ast.UserDefinedConstraintNode):
                held.append((name, None))
                continue
            where, kind = f"{label}.{name}", _REAL_PARTS[name]
            if node.scope:
                constraint = _substitute_constraint(constraint, node.scope)
            read = self._read_constraints(kind, [constraint], where)[0]
            whole = _constraints.serial([kind.constraint, read])
            _refusing(lambda c=whole, at=where: _constraints.require_satisfiable(c, at))
            held.append((name, read))
        return _constraints.RealComponents(tuple(held), partial)

    def _resolve_constraint(
        self, constraint, built: Asn1Type, label: str, contained: bool = True, parent=None
    ):
        """Resolve every name a subtype constraint mentions (X.680 §51).

        A value reference becomes the value it names -- a value of this module, of a module it
        imports, or an item of the constrained type -- and a contained subtype becomes its
        type's own constraint. A name that resolves to nothing is a refusal: the constraint is
        never attached with one left in it, because under PER and OER dropping it changes the
        octets (`constraints.require_satisfiable` refuses any that survives). Without `contained`,
        a contained subtype stays the name it is, for a reader of what the constraint writes. With it,
        one that has no value of the type `parent` leaves is refused (§C.6.2)."""
        if not isinstance(constraint, _constraints.Constraint) or not _constraints.references(
            constraint
        ):
            return constraint

        def value_of(reference, context):
            return self._constraint_value(reference.name, context, built, label)

        characters = None
        if isinstance(built, Primitive) and is_restricted_string(built.universal):
            characters = int(built.universal)

        def subtype_of(reference, context):
            shared = self._contained_subtype(reference.name, context, built, label)
            there = _constraints.PermittedAlphabet(shared) if context == "alphabet" else shared
            governing = _constraints.ValueRange(0, None) if context == "size" else parent
            if _constraints.is_unsatisfiable(_constraints.serial([governing, there]), characters):
                raise Asn1SemanticError(
                    f"{label}: contained subtype {reference.name} shares no value with the type "
                    f"that governs it (X.680 C.6.2)"
                )
            return shared

        return _constraints.resolve_references(
            constraint, value_of, subtype_of if contained else None
        )

    def _constraint_value(self, name: str, context: str, built: Asn1Type, label: str):
        governor = _INTEGER if context == "size" else built
        value = self._named_value(name, governor, label, what="the constraint names")
        if context == "size":
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise Asn1SemanticError(
                    f"{label}: SIZE bound {name!a} is {_constraints.shown(value)}, not a non-negative integer "
                    f"(X.680 51.5)"
                )
        elif context == "alphabet":
            if not isinstance(value, str):
                raise Asn1SemanticError(
                    f"{label}: FROM bound {name!a} is not a character string (X.680 51.7)"
                )
        elif isinstance(built, Primitive) and built.universal == Universal.INTEGER:
            if isinstance(value, bool) or not isinstance(value, int):
                raise Asn1SemanticError(
                    f"{label}: value bound {name!a} is {_constraints.shown(value)}, not an INTEGER value "
                    f"(X.680 51.4)"
                )
        return value

    def _contained_subtype(self, name: str, context: str, built: Asn1Type, label: str):
        """§51.3: the element is every value of the type `name` names or writes that the type
        constrained has too -- its constraint, or MIN..MAX, and between two string types the
        characters they share (`constraints.contained_characters`).

        Of an extensible type, every value of its extension root: the type being defined inherits
        neither the marker nor the additions (§52.4), and is extensible only by a marker of its
        own. After `A ::= INTEGER (0..10, ..., 12)`, `INTEGER (A)` is `0..10` and takes no
        extension bit, and `INTEGER (A, ...)` takes one. On an open type it is §51.6's
        TypeConstraint, which says what the octets hold and changes none."""
        target = self._type(self._reparse(name, "type", label), f"{label}.contained")
        if isinstance(built, OpenType):
            return _constraints.ValueRange(None, None)
        if isinstance(target, Reference):
            if not target.ready():
                raise Asn1SemanticError(
                    f"{label}: {name} is used as a contained subtype of itself (X.680 51.3)"
                )
            target = _refusing(lambda: resolve(target))
        everything = _constraints.ValueRange(None, None)
        parent, parts = _INTEGER if context == "size" else built, []
        if not isinstance(parent, Reference) and (
            type(parent) is not type(target)
            or (isinstance(parent, Primitive) and parent.universal != target.universal)
        ):
            shared = None
            if all(
                isinstance(t, Primitive) and is_restricted_string(t.universal)
                for t in (parent, target)
            ):
                shared = _constraints.contained_characters(parent.universal, target.universal)
            if shared is None:
                raise Asn1SemanticError(
                    f"{label}: contained subtype {name} is of type {target.name}, not a subtype of "
                    f"{parent.name} (X.680 51.3)"
                )
            if shared != everything:
                parts.append(
                    shared if context == "alphabet" else _constraints.PermittedAlphabet(shared)
                )
        constraint = getattr(target, "constraint", None)
        if constraint is not None:
            constraint = _constraints.without_extension(constraint)
            if context == "alphabet" and isinstance(constraint, _constraints.PermittedAlphabet):
                constraint = constraint.inner  # its values' characters, as FROM itself reads them
            parts.append(constraint)
        if not parts:
            return everything
        return parts[0] if len(parts) == 1 else _constraints.Intersection(tuple(parts))

    def _open_type(self, node: ast.OpenTypeNode, label: str) -> Asn1Type:
        """Resolve `ANY [DEFINED BY x]` and `CLASS.&field` (X.681 §14/§15).

        A `CLASS.&Type` reference is genuinely open. A `CLASS.&id` reference is NOT: the
        class declared a type for that value field, so lowering it to an open type would
        throw away information the module supplied and turn a checkable OBJECT IDENTIFIER
        into opaque octets.
        """
        if node.object_class is not None:
            declared, home = self._class_home(node.object_class)
            if declared is None:
                raise Asn1SemanticError(
                    f"{label}: information object class {node.object_class!a} is "
                    f"referenced but never defined in this module"
                )
            for field in declared.fields:
                if field.name != node.field:
                    continue
                table = self._table_for(node, label)
                if field.is_type_field:
                    governing, columns = self._governing(node, declared, label)
                    return OpenType(
                        f"{declared.name}{node.field}",  # named alike whether or not the
                        # reference names the class's module
                        table=table,
                        field=node.field,
                        governing=governing,
                        governing_fields=columns,
                    )
                if field.type is None:
                    raise Asn1SemanticError(
                        f"{label}: {node.object_class}{node.field} is a value field with "
                        f"no declared type, so it has no encoding"
                    )
                built = home._type(field.type, label)
                if table is not None and isinstance(built, Primitive):
                    # X.682 §10.6 b): a value field is restricted to its column. This rides
                    # on `table_values`, NOT `constraint` -- X.691 §10.3.4 makes a table
                    # constraint invisible to PER, so narrowing `constraint` here would
                    # change the field's encoded WIDTH from a constraint the encoder is
                    # required not to see.
                    column = table.column(node.field)
                    if column:
                        built = replace(built, table_values=tuple(column))
                return built
            raise Asn1SemanticError(f"{label}: {node.object_class} has no field {node.field!a}")
        governed = f" DEFINED BY {node.governed_by}" if node.governed_by else ""
        return OpenType(f"ANY{governed}")

    # --- X.683 parameterization ----------------------------------------------------------
    #
    # Hygiene is the whole design. An instance is lowered from its template's body with every
    # dummy reference replaced structurally (`_substitute`) by what the instantiation bound
    # it to, so a name left in the body is resolved where the TEMPLATE was written -- this
    # module's assignments, or an imported module's -- and never through another template's
    # bindings. Nothing is installed in the module's tables under a dummy's name, and an
    # actual written in braces is registered once under a content-addressed name that no
    # assignment can share. The memo key is built from actuals with every enclosing dummy
    # already replaced, so it names what the instance means.

    def _instantiate(self, node: ast.ParameterizedRef, label: str) -> Asn1Type:
        """X.683 §9.7: build the type a parameterized reference denotes."""
        template, owner = self._template(node, label)
        self._check_arity(template, node, label)
        if not isinstance(template.body, ast.TypeAssignment):
            raise Asn1SemanticError(
                f"{label}: only a parameterized TYPE assignment can be referenced as a "
                f"type; {node.name} assigns a {type(template.body).__name__}"
            )
        if owner is not self:
            bindings = owner._bind(
                template, self._prelower_all(owner, template, node, label), label
            )
            return owner._lower_instance(template, bindings, label)
        return self._lower_instance(template, self._bind(template, node.actuals, label), label)

    def _check_arity(self, template, node, label: str) -> None:
        if len(node.actuals) != len(template.params):
            raise Asn1SemanticError(
                f"{label}: {node.name} takes {len(template.params)} parameter(s), "
                f"{len(node.actuals)} supplied (X.683 9.6)"
            )

    def _template(self, node: ast.ParameterizedRef, label: str):
        """The parameterized assignment a reference names, and the lowerer of its module."""
        if node.module in (None, self.node.name) and node.name in self.parameterized:
            return self.parameterized[node.name], self
        found = self._elsewhere(_reference(node), ast.ParameterizedAssignment)
        if found is not None:
            return found
        raise Asn1SemanticError(
            f"{label}: {_reference(node)!a} is referenced with actual parameters but is not a "
            f"parameterized assignment of this module or of a module it imports (X.683 9.2)"
        )

    def _child(self, module_name: str, imported) -> "Lowerer":
        """A lowerer for an imported module, so its templates lower in its own environment."""
        if isinstance(imported, _Sibling):
            return imported.lowerer  # lowered beside this one: its own lowerer is its environment
        child = self._children.get(module_name)
        if child is None:
            child = Lowerer(imported.node, getattr(imported, "imports", None) or {})
            child.types.update(imported.module.types)
            child.assigned_tags.update(getattr(imported, "assigned_tags", {}) or {})
            self._children[module_name] = child
        return child

    def _governor(self, template, index: int):
        governors = template.governors or ()
        return governors[index] if index < len(governors) else None

    def _dummy_kind(self, template, index: int) -> str:
        """X.683 §8.3/§8.4: what the dummy at `index` stands for, from its governor."""
        key = (template.name, index)
        kind = self._dummy_kinds.get(key)
        if kind is None:
            if key in self._classifying:
                raise Asn1SemanticError(
                    f"{template.name}: dummy {template.params[index]} is governed by itself (X.683 8.3)"
                )
            self._classifying.add(key)
            try:
                kind = self._dummy_kinds[key] = self._classify_dummy(template, index)
            finally:
                self._classifying.discard(key)
        return kind

    def _classify_dummy(self, template, index: int) -> str:
        dummy, governor = template.params[index], self._governor(template, index)
        if governor is None:
            return _CLASS if _used_as_class(template.body, dummy) else _TYPE
        if isinstance(governor, ast.TypeRef):
            other = _reference(governor)
            if other in template.params:  # a DummyGovernor
                governed = self._dummy_kind(template, template.params.index(other))
                if governed == _CLASS:
                    return _OBJECT if dummy[:1].islower() else _OBJECT_SET
                return _VALUE if dummy[:1].islower() else _VALUE_SET
            if self._class(other) is not None:
                return _OBJECT if dummy[:1].islower() else _OBJECT_SET
        return _VALUE if dummy[:1].islower() else _VALUE_SET

    def _class(self, name: str, _via: tuple = ()):
        """A class definition visible here: this module's, an imported module's, or one of
        X.681's useful classes. An alias the parser could not fill in (`POLICY ::= ATTRIBUTE`
        of an imported ATTRIBUTE) is the class it names, under its own name (X.681 9.1)."""
        return self._class_home(name, _via)[0]

    def _class_home(self, name: str, _via: tuple = ()):
        """`_class`'s definition, with the lowerer of the module that wrote its fields: a value
        field's declared type is a reference in THAT module (X.680 14.4, X.681 9.5) -- S1AP's
        `&id ProtocolIE-ID` is written in S1AP-Containers, which imports ProtocolIE-ID; a module
        that only imports the class need not import the field's type, and may not see it."""
        found = self.classes.get(name)
        if found is None and name not in _via:
            imported = self._elsewhere(name, ast.ClassAssignment)
            if imported is not None:  # resolved in the module that defines it, aliases and all
                return imported[1]._class_home(imported[0].name, _via + (name,))
        if found is None:
            from .parser import predefined_classes

            found = predefined_classes().get(name)
        if found is not None and found.alias is not None and not found.fields:
            if name in _via:
                raise Asn1SemanticError(
                    f"class {name} is defined in terms of itself: {' -> '.join(_via + (name,))}"
                )
            target, home = self._class_home(found.alias, _via + (name,))
            if target is None:
                return None, self
            return replace(target, name=name, alias=found.alias), home
        return found, self

    def _bind(self, template, actuals, label: str) -> dict:
        """One binding per dummy, each checked against what its dummy stands for (§9.6)."""
        out = {}
        for index, (dummy, actual) in enumerate(zip(template.params, actuals)):
            out[dummy] = self._binding(template, index, actual, f"{label}[{template.name}]", out)
        return out

    def _binding(self, template, index: int, actual, label: str, bound=None) -> _Binding:
        dummy = template.params[index]
        kind = self._dummy_kind(template, index)
        governor = self._governor(template, index)
        if (
            bound
            and isinstance(governor, ast.TypeRef)
            and governor.module is None
            and governor.name in template.params
            and governor.name in bound
        ):
            # X.683 8.3 a DummyGovernor (`{ALGORITHM-TYPE, ALGORITHM-TYPE:AlgorithmSet}`): the
            # governor is what the earlier dummy is bound to, the class or type it names here.
            held = bound[governor.name]
            if held.kind == _CLASS:
                governor = ast.TypeRef(held.actual)
            elif held.kind in (_TYPE, _VALUE_SET):
                governor = held.as_type(governor.name)
        where = f"{label}: the actual for {dummy}"
        if isinstance(actual, ast.PreLowered):
            return self._adopt(kind, governor, actual, where)
        if kind == _TYPE:
            actual = self._type_actual(actual, where)
            return _Binding(_TYPE, actual, key="type:" + _key(actual))
        if kind == _VALUE:
            node = self._value_actual(actual, where)
            value = self.value(node, self._type(governor, f"{where} governor"), where)
            return _Binding(
                _VALUE, ast.PreLowered(_VALUE, value, key=_key(value)), key="value:" + _key(value)
            )
        if kind == _VALUE_SET:
            element = self._set_actual(actual, where)
            return _Binding(
                _VALUE_SET,
                ast.Constrained(governor, (element,)),
                element,
                key="valueset:" + _key(element) + "/" + _key(governor),
            )
        if kind == _CLASS:
            name = _reference(actual) if isinstance(actual, ast.TypeRef) else actual
            if not isinstance(name, str) or self._class(name) is None:
                raise Asn1SemanticError(f"{where} must be an information object class (X.683 9.6)")
            return _Binding(_CLASS, name, key="class:" + name)
        name = self._object_actual(kind, governor, actual, where)
        return _Binding(kind, name, key=f"{kind}:{name}")

    def _type_actual(self, actual, where: str):
        """The type an actual names or writes (X.683 9.6)."""
        named = isinstance(actual, str) and not _names_a_value(actual)
        if not named and isinstance(actual, (str, ast.BracedActual, *ast.VALUES)):
            raise Asn1SemanticError(f"{where} must be a type (X.683 9.6)")
        return ast.TypeRef(actual) if named else actual

    def _value_actual(self, actual, where: str):
        """The value an actual names or writes (X.683 9.6)."""
        if isinstance(actual, str) and _names_a_value(actual):
            return ast.RefValue(actual)
        if isinstance(actual, ast.BracedActual):
            return self._reparse(actual.raw, "value", where)
        if isinstance(actual, ast.Builtin) and actual.name == "NULL":
            return ast.NullValue()  # NULL is both a type and a value; the governor decides
        if isinstance(actual, ast.VALUES):
            return actual
        raise Asn1SemanticError(f"{where} must be a value (X.683 9.6)")

    def _set_actual(self, actual, where: str):
        """The element an actual names or writes for a value set (X.683 9.6)."""
        if isinstance(actual, ast.BracedActual):
            return self._reparse(actual.raw, "value-set", where)
        if isinstance(actual, (str, ast.TypeRef)):
            return _constraints.TypeReference(_spelled(actual))
        raise Asn1SemanticError(f"{where} must be a value set (X.683 9.6)")

    def _object_actual(self, kind: str, governor, actual, where: str) -> str:
        """The name of the object or object set an actual names or writes in place (X.683 9.6)."""
        class_name = _reference(governor) if isinstance(governor, ast.TypeRef) else None
        if isinstance(actual, ast.BracedActual):
            return self._register_inline(kind, actual.raw, class_name, where)
        if isinstance(actual, ast.ParameterizedRef):
            return self._object_instance(actual, where)
        if not isinstance(actual, (str, ast.TypeRef)):
            raise Asn1SemanticError(f"{where} must be an object or object set (X.683 9.6)")
        name = actual if isinstance(actual, str) else _reference(actual)
        known, assigned, what = self.objects, ast.ObjectAssignment, "an object"
        if kind == _OBJECT_SET:
            known, assigned, what = self.object_sets, ast.ObjectSetAssignment, "an object set"
        if not (
            name in known
            or name in self._tables
            or name in self._prebuilt_rows
            or self._elsewhere(name, assigned)
        ):
            raise Asn1SemanticError(f"{where} must be {what}; {name!a} is not one (X.683 9.6)")
        return name

    def _adopt(self, kind: str, governor, actual: ast.PreLowered, where: str) -> _Binding:
        """Bind an actual another module lowered (§9.8) under a content-addressed name."""
        if actual.kind != kind:
            raise Asn1SemanticError(f"{where} must be a {kind}, not a {actual.kind} (X.683 9.6)")
        if kind == _VALUE:  # the key of a value is its content, wherever it was lowered
            return _Binding(kind, actual, key="value:" + actual.key)
        key = f"pre:{kind}:{actual.key}"
        if kind == _TYPE:
            return _Binding(kind, actual, key=key)
        if kind == _VALUE_SET:
            return _Binding(
                kind, ast.Constrained(governor, (actual.payload,)), actual.payload, key=key
            )
        name = self._synthetic("Imported", key)
        if kind == _CLASS:
            self.classes.setdefault(name, replace(actual.payload, name=name))
        elif kind == _OBJECT_SET:
            self._tables.setdefault(name, actual.payload)
        else:
            self._prebuilt_rows.setdefault(name, actual.payload)
        return _Binding(kind, name, key=key)

    def _prelower_all(self, owner: "Lowerer", template, node: ast.ParameterizedRef, label: str):
        """Lower each actual HERE, where it is written, for a template of another module."""
        out = []
        written: dict = {}
        for index, actual in enumerate(node.actuals):
            kind = owner._dummy_kind(template, index)
            governor = owner._governor(template, index)
            if (
                isinstance(governor, ast.TypeRef)
                and governor.module is None
                and governor.name in written
            ):
                # X.683 8.3 a DummyGovernor: the class or type the earlier actual names, as
                # written here (`AlgorithmIdentifier{DIGEST-ALGORITHM, {HashAlgs}}`).
                held_kind, held_actual, held = written[governor.name]
                if held_kind == _CLASS:
                    governor = (
                        held_actual
                        if isinstance(held_actual, ast.TypeRef)
                        else ast.TypeRef(held_actual)
                    )
                elif held_kind in (_TYPE, _VALUE_SET):
                    governor = held
            dummy = template.params[index]
            out.append(
                self._prelower(kind, governor, owner, actual, f"{label}[{node.name}]", dummy)
            )
            written[dummy] = (kind, actual, out[-1])
        return tuple(out)

    def _prelower(
        self, kind: str, governor, owner: "Lowerer", actual, label: str, dummy: str
    ) -> ast.PreLowered:
        here = self.node.name
        where = f"{label}: the actual for {dummy}"
        if kind == _TYPE:
            node = self._type_actual(actual, where)
            inner, number, mode, cls = self._peel(node, label)
            built = self._type(inner, label)
            tag = None if number is None else (cls, number, self._explicit(mode, built, inner))
            return ast.PreLowered(
                _TYPE, built, key=f"{here}:{_key(node)}", tag=tag, reference=_reference_name(node)
            )
        if kind == _VALUE:
            node = self._value_actual(actual, where)
            value = self.value(node, owner._type(governor, f"{where} governor"), where)
            return ast.PreLowered(_VALUE, value, key=_key(value))
        if kind == _VALUE_SET:
            element = self._set_actual(actual, where)
            governor = owner._type(governor, label)
            element = self._resolve_constraint(
                element, governor, label, parent=getattr(governor, "constraint", None)
            )
            return ast.PreLowered(_VALUE_SET, element, key=f"{here}:{_key(element)}")
        if kind == _CLASS:
            name = _reference(actual) if isinstance(actual, ast.TypeRef) else actual
            found = self._class(name) if isinstance(name, str) else None
            if found is None:
                raise Asn1SemanticError(
                    f"{label}: {name!a} is not an information object class (X.683 9.6)"
                )
            return ast.PreLowered(_CLASS, found, key=f"{here}:class:{name}")
        name = self._object_actual(kind, governor, actual, where)
        if kind == _OBJECT_SET:
            return ast.PreLowered(
                _OBJECT_SET, self._object_set_table(name, label), key=f"{here}:set:{name}"
            )
        row = self._prebuilt_rows.get(name)
        if row is None:
            obj, holder = self._object_named(name, label)
            row = holder._row(holder._settings_of(obj, label), obj.object_class, label)
        return ast.PreLowered(_OBJECT, row, key=f"{here}:obj:{name}")

    def _lower_instance(self, template, bindings: dict, label: str) -> Asn1Type:
        key = (
            f"{self.node.name}.{template.name}{{" + ",".join(b.key for b in bindings.values()) + "}"
        )
        built = self._instances.get(key)
        if built is not None:
            return built
        if key in self._instances_in_progress:
            # A template that refers to itself with the same actuals is a recursive TYPE,
            # which X.680 permits; it is a lazy reference to the instance being built.
            return self._forward(key, self._instances, f"{template.name}{{...}}")
        if len(self._instances_in_progress) >= _MAX_INSTANCE_DEPTH:
            raise Asn1SemanticError(
                f"{label}: instantiating {template.name} nests {_MAX_INSTANCE_DEPTH} templates "
                f"deep; a template whose recursive reference changes its own actuals denotes "
                f"an infinite family of types (X.683 9.7)"
            )
        substituted = _substitute(template.body.type, bindings)
        self._instances_in_progress.add(key)
        self._instance_bodies[key] = substituted
        self._building.append((key, f"{template.name}{{...}}"))
        # an instance: its recursion is a Reference, so no COMPONENTS OF expansion is open inside it
        including, self._including = self._including, []
        try:
            built = self._type(substituted, f"{label}[{template.name}]")
        finally:
            self._instances_in_progress.discard(key)
            del self._instance_bodies[key]
            self._building.pop()
            self._including = including
        self._instances[key] = built
        return built

    def _object_instance(self, ref: ast.ParameterizedRef, label: str) -> str:
        """Instantiate a parameterized object or object set; its content-addressed name."""
        template, owner = self._template(ref, label)
        self._check_arity(template, ref, label)
        body = template.body
        if not isinstance(body, (ast.ObjectSetAssignment, ast.ObjectAssignment)):
            raise Asn1SemanticError(
                f"{label}: {ref.name} is a parameterized {type(body).__name__}, used where an "
                f"object or object set is required (X.683 9.2)"
            )
        if owner is not self:
            bindings = owner._bind(template, self._prelower_all(owner, template, ref, label), label)
            name = owner._object_instance_bound(template, bindings, label)
            key = f"{owner.node.name}:{name}"
            if isinstance(body, ast.ObjectSetAssignment):
                return self._adopt(
                    _OBJECT_SET,
                    None,
                    ast.PreLowered(_OBJECT_SET, owner._object_set_table(name, label), key=key),
                    label,
                ).actual
            obj = owner.objects[name]
            row = owner._row(owner._settings_of(obj, label), obj.object_class, label)
            return self._adopt(_OBJECT, None, ast.PreLowered(_OBJECT, row, key=key), label).actual
        return self._object_instance_bound(
            template, self._bind(template, ref.actuals, label), label
        )

    def _object_instance_bound(self, template, bindings: dict, label: str) -> str:
        key = f"{template.name}{{" + ",".join(b.key for b in bindings.values()) + "}"
        name = self._synthetic(template.name, key)
        body = _substitute(template.body, bindings)
        if isinstance(body, ast.ObjectSetAssignment):
            if name not in self.object_sets:
                elements = tuple(
                    self._set_element(e, body.object_class, label) for e in body.elements
                )
                self.object_sets[name] = replace(body, name=name, elements=elements)
        elif name not in self.objects:
            self.objects[name] = replace(body, name=name)
        return name

    def _set_element(self, element, class_name: str, label: str):
        """A parameterized reference inside an object set becomes the instance's name."""
        if isinstance(element, ast.ParameterizedRef):
            return self._object_instance(element, label)
        return element

    def _synthetic(self, prefix: str, key: str) -> str:
        """A content-addressed name for something written in place: a lexable reference (it
        may be re-read inside a braced actual) that no assignment of the module can share."""
        stem = "".join(c if c.isalnum() else "-" for c in prefix).strip("-") or "X"
        while "--" in stem:
            stem = stem.replace("--", "-")
        name = f"Bcir-{stem}-{_digest(key)}"
        if name in self.assignments or name in self.parameterized:
            raise Asn1SemanticError(f"the module assigns {name!a}, a name the front end reserves")
        return name

    def _register_inline(self, kind: str, raw: str, class_name: str | None, label: str) -> str:
        """An object or object set written as a braced actual, registered once by content."""
        if class_name is None or self._class(class_name) is None:
            raise Asn1SemanticError(f"{label}: a braced {kind} needs its class as the governor")
        name = self._synthetic("Inline", f"{kind}\x00{class_name}\x00{raw}")
        if kind == _OBJECT_SET and name not in self.object_sets:
            elements, extensible = self._reparse(raw, "object-set", label, class_name)
            elements = tuple(self._set_element(e, class_name, label) for e in elements)
            self.object_sets[name] = ast.ObjectSetAssignment(
                name, class_name, (), raw, elements, extensible
            )
        elif kind == _OBJECT and name not in self.objects:
            settings = self._reparse(raw, "object", label, class_name)
            self.objects[name] = ast.ObjectAssignment(name, class_name, raw, tuple(settings))
        return name

    def _reparse(self, raw: str, production: str, label: str, class_name: str | None = None):
        """Read a braced actual in the production its dummy names (§9.6), or what a constraint writes
        in place and only its type can read: another type, or a REAL's value, range or components."""
        from .parser import Parser

        parser = Parser(raw, f"{label}<actual>")
        parser.class_lookup = self._class
        cls = self._class(class_name) if class_name else None
        try:
            if production == "object-set":
                out = parser._parse_object_set_body(cls)
            elif production == "object":
                out = parser._parse_object_body(cls)
            elif production == "value":
                out = parser.parse_value()
            elif production == "type":
                out = parser.parse_type()
            elif production == "REAL value or range":
                out = parser.parse_real_element()
            elif production == "component list":
                out = parser.parse_real_components()
            else:
                out = parser._value_set()
        except Asn1SyntaxError as exc:
            raise Asn1SemanticError(f"{label}: {raw!a} is not a {production}: {exc}") from None
        if parser.current.kind != "end":
            raise Asn1SemanticError(f"{label}: {raw!a} has text after the {production}")
        return out

    def _encoded_by(self, node, label: str) -> tuple | None:
        """X.682 §11.2: the ENCODED BY value, which shall be an OBJECT IDENTIFIER.

        `{2 1 1}` is ambiguous in isolation -- the parser reads a braced literal as a
        `BracedValue` carrying BOTH readings -- so the arcs are taken from whichever shape
        arrived rather than assuming one. Anything that is not an object identifier is a
        specification error under §11.2 and is refused instead of being dropped.
        """
        if node is None:
            return None
        if isinstance(node, ast.OidValue):
            return self._oid(node, label)
        arcs = getattr(node, "arcs", None)
        if arcs:
            return self._oid(ast.OidValue(arcs), label)
        raise Asn1SemanticError(
            f"{label}: ENCODED BY takes an object identifier value (X.682 11.2)"
        )

    def _table_for(self, node: ast.OpenTypeNode, label: str):
        """The associated table (X.681 §13) of the object set a table constraint names."""
        if node.table is None:
            return None
        if node.table.spec is not None:
            return self._object_set_table(
                self._spec_set(node.table.spec, node.object_class, label), label
            )
        return self._object_set_table(node.table.object_set, label)

    def _spec_set(self, spec: ast.ObjectSetSpec, class_name: str, label: str) -> str:
        """X.682 §10.3: a table constraint's ObjectSet written in place, registered by content."""
        elements = tuple(self._set_element(e, class_name, label) for e in spec.elements)
        name = self._synthetic("Spec", _key((class_name, elements, spec.extensible)))
        if name not in self.object_sets:
            self.object_sets[name] = ast.ObjectSetAssignment(
                name, class_name, (), "", elements, spec.extensible
            )
        return name

    def _object_set_table(self, name: str, label: str):
        """Build one object set's associated table, resolving references and unions."""
        if name in self._tables:
            return self._tables[name]
        assignment = self.object_sets.get(name)
        if assignment is None:
            imported = self._elsewhere(name, ast.ObjectSetAssignment)
            if imported is not None:  # an imported set: its table is built in its own module
                found, owner = imported
                self._tables[name] = owner._object_set_table(found.name, label)
                return self._tables[name]
            raise Asn1SemanticError(
                f"{label}: table constraint names object set {name!a}, which this module "
                f"does not define (X.682 10.4)"
            )
        rows: list[dict] = []
        elements, extensible = self._set_body(assignment, label)
        of_class = assignment.object_class.rpartition(".")[2]  # without its module
        self._tables[name] = ObjectSetTable(of_class, (), extensible)
        for element in elements:
            if isinstance(element, ast.ParameterizedRef):
                element = self._object_instance(element, label)
            if isinstance(element, ast.ObjectFieldRef):
                inner_rows, inner_ext = self._objects_from_object(element, label)
                rows.extend(inner_rows)
                extensible = extensible or inner_ext
                continue
            if isinstance(element, str):
                if element in self._prebuilt_rows:  # an object lowered in another module
                    rows.append(self._prebuilt_rows[element])
                    continue
                if element in self._tables and element not in self.object_sets:
                    inner = self._tables[element]  # a set lowered in another module
                    rows.extend(inner.rows)
                    extensible = extensible or inner.extensible
                    continue
                # §12.5: a referenced object set is spliced in and its extension marker is
                # inherited; a referenced OBJECT contributes its single row.
                nested = self.object_sets.get(element)
                if nested is not None:
                    inner = self._object_set_table(element, label)
                    rows.extend(inner.rows)
                    extensible = extensible or inner.extensible
                    continue
                obj = self.objects.get(element)
                if obj is None:
                    # `element` may name its module (X.680 14.6, `parser._object_reference`)
                    imported_set = self._elsewhere(element, ast.ObjectSetAssignment)
                    if imported_set is not None:
                        inner = imported_set[1]._object_set_table(imported_set[0].name, label)
                        rows.extend(inner.rows)
                        extensible = extensible or inner.extensible
                        continue
                    imported_obj = self._elsewhere(element, ast.ObjectAssignment)
                    if imported_obj is not None:
                        found, owner = imported_obj
                        settings = owner._settings_of(found, label)
                        rows.append(owner._row(settings, found.object_class, label))
                        continue
                    raise Asn1SemanticError(
                        f"{label}: object set {name!a} references {element!a}, which is "
                        f"neither a defined object nor a defined object set"
                    )
                rows.append(
                    self._row(self._settings_of(obj, label), assignment.object_class, label)
                )
                continue
            rows.append(self._row(element, assignment.object_class, label))
        table = ObjectSetTable(of_class, tuple(rows), extensible)
        self._tables[name] = table
        return table

    def _set_body(self, assignment: ast.ObjectSetAssignment, label: str) -> tuple[tuple, bool]:
        """An object set's elements and extension marker. The parser reads a set's body in its
        class's syntax only when it has seen the class; a set of an imported class written in
        that class's WITH SYNTAX (RFC 5912's `HashAlgorithms DIGEST-ALGORITHM ::= { { IDENTIFIER
        id-sha1 PARAMS TYPE NULL ARE preferredPresent } | ... }`) is kept as its text and read
        here, where the class is visible (X.681 12.1) -- as `_settings_of` reads one object --
        never taken as an empty, inextensible set. That reading made every hash algorithm's
        parameters admit no value (found by IF-3's value checker)."""
        elements, extensible = tuple(assignment.elements), assignment.extensible
        body = (assignment.raw or "").strip()
        if elements or extensible or not body.startswith("{") or body.replace(" ", "") == "{}":
            return elements, extensible
        out, extensible = self._reparse(body, "object-set", label, assignment.object_class)
        return tuple(out), extensible

    def _objects_from_object(self, ref: ast.ObjectFieldRef, label: str) -> tuple[tuple, bool]:
        """X.681 §15: the rows an object set gains from `obj.&field[.&field...]` -- the object or
        object set an object field of `obj` holds, read in the class the field governs (X.681
        9.10, 9.11). An OPTIONAL object field the object does not set contributes no row."""
        obj, owner = self._object_named(ref.object, label)
        for index, field_name in enumerate(ref.fields):
            cls = owner._class(obj.object_class)
            spec = next((f for f in getattr(cls, "fields", ()) if f.name == field_name), None)
            if spec is None or spec.kind not in ("object", "object-set") or not spec.governor:
                raise Asn1SemanticError(
                    f"{label}: {ref.object}.{'.'.join(ref.fields)}: {field_name} is not an object "
                    f"or object set field of {obj.object_class} (X.681 15.2)"
                )
            setting = next(
                (s for s in owner._settings_of(obj, label) if s.name == field_name), None
            )
            if setting is None:
                return (), False  # an OPTIONAL field left unset: the set it denotes is empty
            raw = getattr(setting.value, "raw", "").strip()
            last = index == len(ref.fields) - 1
            if spec.kind == "object-set":
                if not last:
                    raise Asn1SemanticError(
                        f"{label}: {ref.object}.{'.'.join(ref.fields)}: a field of an object set "
                        f"is not an object (X.681 15.3)"
                    )
                elements, extensible = owner._reparse(raw, "object-set", label, spec.governor)
                name = owner._synthetic("FromObject", _key((spec.governor, raw)))
                owner.object_sets.setdefault(
                    name,
                    ast.ObjectSetAssignment(
                        name, spec.governor, (), raw, tuple(elements), extensible
                    ),
                )
                table = owner._object_set_table(name, label)
                return table.rows, table.extensible
            if raw.startswith("{"):
                obj = ast.ObjectAssignment(
                    f"{ref.object}.{field_name}",
                    spec.governor,
                    raw,
                    tuple(owner._reparse(raw, "object", label, spec.governor)),
                )
            else:
                obj, owner = owner._object_named(raw, label)
            if last:
                return (owner._row(owner._settings_of(obj, label), spec.governor, label),), False
        return (), False

    def _row(self, settings, class_name: str, label: str) -> dict:
        """One row of the associated table: a field name -> cell mapping (§13.4 a)).

        A type field's cell is a lowered `Asn1Type`; a value field's cell is a Python value.
        That asymmetry is §13.1's, not an implementation shortcut -- the columns of a class
        genuinely hold different kinds of thing.
        """
        declared, home = self._class_home(class_name)
        by_name = {f.name: f for f in declared.fields} if declared else {}
        row: dict = {}
        for setting in settings:
            field = by_name.get(setting.name)
            if isinstance(setting.value, ast.ObjectsSetting):
                continue  # an object, object set or value set: no column of the table (X.682 10)
            is_type = (
                field.is_type_field
                if field is not None
                else len(setting.name) > 1 and setting.name[1].isupper()
            )
            if is_type:
                row[setting.name] = self._type(setting.value, f"{label}.{setting.name}")
            else:
                governor = (
                    home._type(field.type, label)
                    if field is not None and field.type is not None
                    else None
                )
                row[setting.name] = self.value(setting.value, governor, f"{label}.{setting.name}")
        return row

    def _governing(self, node: ast.OpenTypeNode, declared, label: str):
        """Turn §10.7's AtNotation list into (component paths, matching class columns).

        §10.10's level counting is deliberately NOT resolved to an absolute path here: the
        dots count enclosing constructions, and the decoder walks the value it is building,
        so the path is kept relative and the leading dots are recorded by stripping them.
        The column each path matches comes from §10.15 -- the referenced components are
        ObjectClassFieldTypes of the same class, so their FIELD is what names the column,
        and it is looked up when the constrained type is assembled (see `_bind_governing`).
        """
        if node.table is None or not node.table.at_notations:
            return (), ()
        paths: list[tuple[str, ...]] = []
        for at in node.table.at_notations:
            body = at.lstrip("@").lstrip(".")
            paths.append(tuple(body.split(".")))
        return tuple(paths), ()

    def _builtin(self, node: ast.Builtin, label: str) -> Asn1Type:
        universal = UNIVERSAL_OF.get(node.name)
        if universal is None:
            raise Asn1SemanticError(f"{label}: unknown built-in type {node.name!a}")
        node = self._numbered(node, label)
        _check_named(node, label)
        named = tuple((n.name, n.number) for n in node.named)
        if universal == Universal.ENUMERATED:
            return Primitive(
                int(universal),
                node.name,
                enumeration=named,
                enum_extensible=bool(node.extensible or self.node.extensibility_implied),
                enum_extension=tuple((n.name, n.number) for n in node.extension_named) or None,
            )
        associated = associated_type(universal)
        if associated is not None:
            return associated  # EXTERNAL, EMBEDDED PDV, CHARACTER STRING: the SEQUENCE of each
        return Primitive(int(universal), node.name, numbers=named)

    def _numbered(self, node: ast.Builtin, label: str) -> ast.Builtin:
        """`node` with a number for each name it lists: the value a DefinedValue names (X.680 19.1,
        20.1, 22.1), and one for each enumeration item written without (20.3, 20.6), which waits for
        those."""
        items = node.named + node.extension_named
        if all(type(item.number) is int for item in items):
            return node
        clause = {"INTEGER": "19.4", "ENUMERATED": "20.1", "BIT STRING": "22.3"}[node.name]
        numbers = iter(
            [
                item.number
                if item.number is None
                else self._number(item.number, label, clause, signed=node.name != "BIT STRING")
                for item in items
            ]
        )
        named, added = (
            tuple(replace(item, number=next(numbers)) for item in listed)
            for listed in (node.named, node.extension_named)
        )
        if node.name == "ENUMERATED":
            from .parser import numbered_items

            named, added = numbered_items(named, added)
        return replace(node, named=named, extension_named=added)

    def _components(self, nodes, label: str, of) -> tuple[tuple[Component, ...], bool, int]:
        """The component list of a SEQUENCE or SET, or the alternatives of a CHOICE (`of` is the
        node class), built; whether the type is extensible; and how many root components follow a
        second marker.

        One `...` ends the extension root and opens the additions; a second closes the pair, and what
        is written after it is root again (X.680 25.1), which PER encodes as if it stood before the
        markers (X.691 19.9 NOTE 2)."""
        automatic = self._automatic_tags(nodes, label, of)
        included: list[tuple[int, str]] = []
        if any(isinstance(item, ast.ComponentsOf) for item in _unbracketed(nodes)):
            nodes = self._components_of(nodes, of, label, tuple(self._including), included)
        self._including.extend(included)
        try:
            return self._component_entries(nodes, label, of, automatic)
        finally:
            del self._including[len(self._including) - len(included) :]

    def _component_entries(self, nodes, label: str, of, automatic: bool):
        """`_components` once COMPONENTS OF is expanded."""
        choice = of is ast.ChoiceType
        names: set[str] = set()
        for item in _unbracketed(nodes):
            if isinstance(item, ast.ComponentNode):
                if item.name in names:
                    raise Asn1SemanticError(
                        f"{label}: {item.name!a} names two "
                        + ("alternatives (X.680 29.10)" if choice else "components (X.680 25.14)")
                    )
                names.add(item.name)
        # X.680 25.10: automatic tags number the root first, what follows a second marker with it,
        # and the additions after all of it, a bracket's members each on its own, so that a later
        # version's addition gives no component a new tag.
        root = itertools.count()
        added = itertools.count(sum(isinstance(n, ast.ComponentNode) for n in _root(nodes)))

        out: list[Component] = []
        written: list = []  # what each entry of `out` was built from
        markers = trailing = 0
        for item in nodes:
            if isinstance(item, ast.ExtensionMarker):
                markers += 1
                continue
            bracket = isinstance(item, ast.ExtensionGroup)
            members = item.components if bracket else (item,)
            within = f"{label}.group{len(out)}" if bracket else label
            made = []
            for member in members:
                where = f"{within}.{member.name}"
                if automatic:
                    # Over the type as it is written or included, a tag of its own and all.
                    number = next(added if markers == 1 else root)
                    inner, tag, mode, cls = member.type, number, None, TagClass.CONTEXT
                else:
                    # A type ASSIGNED a tag carries it itself (`Asn1Type.tags`), so a component that
                    # names one shows it untagged, and a tag of the component's own is one more layer
                    # (or, IMPLICIT, replaces the type's outermost).
                    inner, tag, mode, cls = self._peel(member.type, where)
                kind = self._type(inner, where)
                explicit = self._explicit(mode, kind, inner)
                default, has_default = self._default(member, kind, where)
                made.append(
                    Component(
                        name=member.name,
                        type=kind,
                        tag=tag,
                        explicit=explicit,
                        optional=member.optional,
                        extension=markers == 1 and (choice or not bracket),
                        **({"tag_class": cls} if cls is not None else {}),
                        **({"default": default} if has_default else {}),
                    )
                )
            if bracket and not choice:
                # An addition of its own: one open type to PER and OER, which hold its members as a
                # SEQUENCE (X.691 19.9, X.696 16.5). A CHOICE's is only a way to write them (X.691
                # 23.8 NOTE): each is an alternative with its own index.
                group = self._bind_governing(tuple(made), members, label)
                held = Sequence(group, f"{label}.group")
                name = f"[[{len(out)}]]"
                out.append(Component(name, held, extension=True, optional=True, group=group))
                written.append(item)
            else:
                out.extend(made)
                written.extend(members)
            trailing += markers == 2
        extensible = markers > 0 or self.node.extensibility_implied
        return self._bind_governing(tuple(out), written, label), extensible, trailing

    def _bind_governing(self, built: tuple, entries, label: str) -> tuple:
        """Fill in each table-constrained open type's governing COLUMNS (X.682 §10.15).

        §10.15 requires the referenced components to be ObjectClassFieldTypes of the same
        class as the referencing one, so a referenced component's own `&field` is what names
        the column its value has to match. That is knowable only once the sibling list
        exists, which is why it happens here and not in `_open_type`.

        A path this list cannot resolve is left unbound rather than guessed: `OpenType.resolve`
        returns None for an incomplete binding, so the open type keeps its octets instead of
        being decoded as the wrong type.
        """
        fields: dict[str, str] = {}
        for item in entries:
            if not isinstance(item, ast.ComponentNode):
                continue  # a version bracket
            node = _beneath(item.type)
            if isinstance(node, ast.OpenTypeNode) and node.field:
                fields[item.name] = node.field

        def bind(kind):
            """`kind` with each unbound open type it holds bound to its sibling's column: the
            component itself, or held behind a CONTAINING constraint (`extnValue OCTET STRING
            (CONTAINING EXTENSION.&ExtnType({ExtensionSet}{@extnID}))`, X.682 §11 over §10), or
            as the element of a SEQUENCE OF or SET OF. Only the component itself was bound, so
            every X.509 extension's value resolved to all of its table's rows at once and no
            JER encoder could encode it (found by IF-3's differential)."""
            if isinstance(kind, OpenType) and kind.governing and not kind.governing_fields:
                columns = tuple(fields.get(path[-1], "") for path in kind.governing)
                return replace(kind, governing_fields=columns) if all(columns) else kind
            if isinstance(kind, Primitive) and kind.contains is not None:
                contains = bind(kind.contains)
                return kind if contains is kind.contains else replace(kind, contains=contains)
            if isinstance(kind, (SequenceOf, SetOf)) and not isinstance(kind.element, Reference):
                element = bind(kind.element)
                return kind if element is kind.element else replace(kind, element=element)
            return kind

        out = []
        for comp in built:
            inner = bind(comp.type)
            if inner is not comp.type:
                comp = replace(comp, type=inner)
            out.append(comp)
        return tuple(out)

    def _components_of(self, nodes, of, label: str, via: tuple, included: list) -> tuple:
        """X.680 25.5, 27.2: each `COMPONENTS OF Type` replaced by the components the referenced type
        writes in its extension ROOT -- before the first `...` and after the second, never an
        addition, a version bracket or a marker -- in order, nested inclusions expanded in the
        referenced type's own module, and as they are written: automatic tagging of that type is not
        theirs (25.10 NOTE 3). Type is a SEQUENCE in a SEQUENCE and a SET in a SET. A component
        another module wrote is lowered there, with its tag resolved by that module's TagDefault, and
        arrives here pre-lowered."""
        out: list = []
        for node in nodes:
            if isinstance(node, ast.ExtensionGroup):
                members = self._components_of(node.components, of, label, via, included)
                node = replace(node, components=members)
            if not isinstance(node, ast.ComponentsOf):
                out.append(node)
                continue
            body, owner, name = self._referenced_body(node.type, label)
            kind, clause = ("SEQUENCE", "25.5") if of is ast.SequenceType else ("SET", "27.2")
            if not isinstance(body, of):
                raise Asn1SemanticError(
                    f"{label}: COMPONENTS OF {name} needs a {kind} type (X.680 {clause})"
                )
            if of is ast.SequenceType and not any(
                isinstance(item, (ast.ComponentNode, ast.ComponentsOf))
                for item in _unbracketed(body.components)
            ):
                raise Asn1SemanticError(
                    f"{label}: COMPONENTS OF {name} has no component to include (X.680 25.5)"
                )
            key = (id(owner), id(body))  # the body, not the name: two inline types are two types
            if key in via:
                raise Asn1SemanticError(f"{label}: COMPONENTS OF {name} includes itself")
            included.append(key)
            spliced = owner._components_of(
                tuple(_root(body.components)), of, f"{label}.{name}", via + (key,), included
            )
            for item in spliced:
                if owner is not self and isinstance(item, ast.ComponentNode):
                    item = owner._pre_lowered_component(item, f"{label}.{name}")
                out.append(item)
        return tuple(out)

    def _selection(self, node: ast.SelectionType, label: str) -> Asn1Type:
        """X.680 30: `alt < Choice` is the type of the alternative `alt` as the CHOICE writes it
        -- a tag written on the alternative included, an automatic tag (a transformation of the
        CHOICE, not of the alternative's type) not -- built in the module that wrote it."""
        body, owner, name = self._referenced_body(node.type, label, "a CHOICE")
        if not isinstance(body, ast.ChoiceType):
            raise Asn1SemanticError(
                f"{label}: {node.name} < {name} needs a CHOICE type (X.680 30.2)"
            )
        key = (id(owner), name, node.name)
        if key in self._selecting:
            raise Asn1SemanticError(f"{label}: {node.name} < {name} selects itself (X.680 30)")
        for item in _unbracketed(body.alternatives):
            if isinstance(item, ast.ComponentNode) and item.name == node.name:
                self._selecting.add(key)
                try:
                    return owner._type(item.type, f"{label} ({node.name} < {name})")
                finally:
                    self._selecting.discard(key)
        raise Asn1SemanticError(f"{label}: {name} has no alternative {node.name!a} (X.680 30.2)")

    def _referenced_body(self, node, label: str, what: str = "a SEQUENCE or SET", seen: tuple = ()):
        """The SEQUENCE or SET a COMPONENTS OF names, as written, with the lowerer of the module
        that wrote it: an inline type, a type of this module, or one an import brings."""
        node = _beneath(node)
        if isinstance(node, (ast.SequenceType, ast.SetType, ast.ChoiceType)):
            return node, self, "(inline)"
        if not isinstance(node, ast.TypeRef):
            raise Asn1SemanticError(f"{label}: {what} type is needed here")
        owner, name = self, node.name
        if node.module in (None, self.node.name) and name in self.assignments:
            body = self.assignments[name]
        else:
            found = self._elsewhere(_reference(node), ast.TypeAssignment)
            if found is None:
                raise Asn1SemanticError(
                    f"{label}: {what} type is needed here, and no type {_reference(node)} is visible"
                )
            body, owner = found[0].type, found[1]
        body = _beneath(body)
        if isinstance(body, ast.TypeRef):  # `B ::= A`: follow it, in the module that wrote it
            key = (id(owner), name)
            if key in seen:
                raise Asn1SemanticError(
                    f"{label}: {name} is defined only as a reference to itself, so it is not {what} type"
                )
            return owner._referenced_body(body, label, what, seen + (key,))
        return body, owner, name

    def _pre_lowered_component(self, item: ast.ComponentNode, label: str) -> ast.ComponentNode:
        """A component this module wrote, lowered here for a list another module includes it in:
        its type built and its tag resolved by this module's TagDefault (X.683 9.8's rule for an
        actual, which is the same question), its DEFAULT value lowered against it."""
        inner, number, mode, cls = self._peel(item.type, f"{label}.{item.name}")
        built = self._type(inner, f"{label}.{item.name}")
        tag = None if number is None else (cls, number, self._explicit(mode, built, inner))
        default = item.default
        if item.has_default:
            value = self.value(item.default, built, f"{label}.{item.name}")
            default = ast.PreLowered(_VALUE, value, key=_key(value))
        return replace(
            item,
            type=ast.PreLowered(_TYPE, built, key=f"{self.node.name}:{label}.{item.name}", tag=tag),
            default=default,
        )

    def _automatic_tags(self, nodes, label: str, of) -> bool:
        """X.680 25.3, 29.2: whether automatic tagging numbers this list's components. It does in a
        module of AUTOMATIC TAGS when none of them is written with a tag, a bracket's members
        included; what COMPONENTS OF brings in has no say (25.4). An addition with a tag would take
        the numbers of a root written without one, so it is refused (25.9, 29.4)."""
        if self.node.tag_default != "AUTOMATIC":
            return False
        root = [item for item in _root(nodes) if isinstance(item, ast.ComponentNode)]
        if any(_peel_tag(item.type)[1] is not None for item in root):
            return False
        for item in _unbracketed(nodes):
            if isinstance(item, ast.ComponentNode) and _peel_tag(item.type)[1] is not None:
                if not root:
                    return False
                raise Asn1SemanticError(
                    f"{label}: extension addition {item.name!a} has a tag, and automatic tagging "
                    f"numbers the root, which has none "
                    f"(X.680 {'29.4' if of is ast.ChoiceType else '25.9'})"
                )
        return True

    def _peel(self, node, label: str):
        """`_peel_tag`, its number read where a value names it (X.680 31.2.3)."""
        inner, number, mode, cls = _peel_tag(node)
        if number is not None:
            number = self._number(number, label, "31.2.3")
        return inner, number, mode, cls

    def _needs_explicit_tag(self, built: Asn1Type) -> bool:
        """§31.2.7 for `built`, including a recursive reference whose type is not built yet.

        That one is read from the definition it is being built from, by the lowerer building
        it, and the decision is confirmed against the type built once the module is complete
        (`_finish`), so a definition the syntax is misread from is refused, never encoded.
        Taking "not built yet" for "not a CHOICE" made `neg [1] Expr` inside
        `Expr ::= CHOICE {...}` an IMPLICIT tag over a CHOICE, and the module failed to lower."""
        if not isinstance(built, Reference):
            return isinstance(built, (Choice, OpenType)) and not built.tags
        decided = self._built_choice_or_open(built, frozenset())
        self._decided_early.append((built, decided))
        return decided

    def _built_choice_or_open(self, built: Asn1Type, seen: frozenset) -> bool:
        """Whether `built` is a CHOICE or an open type, through any chain of references -- one
        still being built is answered by the lowerer building it."""
        for _ in range(MAX_RECURSION):
            if built.tags:  # a tagged type has a tag an IMPLICIT one can replace
                return False
            if not isinstance(built, Reference):
                return isinstance(built, (Choice, OpenType))
            if not built.ready():
                lowerer = getattr(built, "lowerer", None)
                return lowerer is not None and lowerer._forward_choice_or_open(built, seen)
            built = built.resolved()
        return False

    def _forward_choice_or_open(self, forward: Reference, seen: frozenset) -> bool:
        """Whether the type or instance this lowerer is still building under `forward`'s name
        is a CHOICE or an open type, read from its definition."""
        key = (id(self), forward.target_name)
        if key in seen:
            return False  # no constructor on the way round: refused when the module completes
        if forward.registry is self._instances:
            definition = self._instance_bodies.get(forward.target_name)
        else:
            definition = self.assignments.get(forward.target_name)
        return self._reads_as_choice_or_open(definition, {}, seen | {key})

    def _reads_as_choice_or_open(self, node, dummies: dict, seen: frozenset) -> bool:
        """Whether the type the syntax `node` denotes in this module is a CHOICE or an open
        type, following what `_type` builds from it: constraints and an assignment's own tag
        are looked through (the type built is the inner one), names are followed to their
        definitions, and a template's dummies -- `dummies` maps each to (the lowerer that
        wrote the actual, the actual, that lowerer's dummies) -- are read as their actuals."""
        while True:
            if isinstance(node, ast.Constrained):
                node = node.inner
            elif isinstance(node, ast.DummyType):
                node = node.actual
            elif isinstance(node, ast.Tagged):  # a tagged type is built with a tag of its own
                return False
            elif isinstance(node, ast.ChoiceType):
                return True
            elif isinstance(node, ast.OpenTypeNode):
                # `ANY` and `CLASS.&Type` are open; `CLASS.&id` is the type the class
                # declared for that value field, as `_open_type` builds it.
                declared, home = (
                    self._class_home(node.object_class) if node.object_class else (None, self)
                )
                field = next(
                    (f for f in getattr(declared, "fields", ()) if f.name == node.field), None
                )
                if field is None or field.is_type_field or field.type is None:
                    return True
                if home is not self:  # the field's type is a reference where the class is written
                    return home._reads_as_choice_or_open(field.type, {}, seen)
                node, dummies = field.type, {}
            elif isinstance(node, ast.PreLowered):
                if node.kind != _TYPE or node.tag is not None:  # a tagged actual is tagged
                    return False
                return self._built_choice_or_open(node.payload, seen)
            elif isinstance(node, (str, ast.TypeRef)):
                ref = ast.TypeRef(node) if isinstance(node, str) else node
                if ref.module is None and ref.name in dummies:
                    lowerer, actual, outer = dummies[ref.name]
                    return lowerer._reads_as_choice_or_open(actual, outer, seen)
                own = ref.module in (None, self.node.name)
                if own and ref.name in self.types:
                    return self._built_choice_or_open(self.types[ref.name], seen)
                if not own or ref.name not in self.assignments:
                    found = self._imported_type(ref.name) if own else self._named_type(ref)
                    return found is not None and self._built_choice_or_open(found, seen)
                key = (id(self), ref.name)
                if key in seen:
                    return False
                node, dummies, seen = self.assignments[ref.name], {}, seen | {key}
            elif isinstance(node, ast.ParameterizedRef):
                try:
                    template, owner = self._template(node, "X.680 31.2.7")
                except Asn1SemanticError:
                    return False  # refused where the reference itself is lowered
                key = (id(owner), "template", template.name)
                if (
                    key in seen
                    or not isinstance(template.body, ast.TypeAssignment)
                    or len(template.params) != len(node.actuals)
                ):
                    return False
                inner = {
                    param: (self, actual, dummies)
                    for param, actual in zip(template.params, node.actuals)
                }
                return owner._reads_as_choice_or_open(template.body.type, inner, seen | {key})
            else:  # SEQUENCE, SET, their OFs and every builtin have a base tag
                return False

    def _with_tag(self, built: Asn1Type, cls, number: int, explicit: bool) -> Asn1Type:
        """`built` under one more tag of its own, outermost (X.680 §31), as a copy: the type
        it was built from keeps its own tags. IMPLICIT over a tagged type replaces that type's
        outermost tag and keeps the form of the layer it replaces (X.690 §8.14.4); over an
        untagged type it replaces the universal tag."""
        own = built.tags
        if explicit or not own:
            tags = ((cls, number, explicit),) + tuple(own)
        else:
            tags = ((cls, number, own[0][2]),) + tuple(own[1:])
        if isinstance(built, Reference):  # a type still being built: tag the reference
            forward = _Forward(
                built.target_name,
                built.registry,
                built.name,
                built.cycle,
                getattr(built, "lowerer", None),
                tags,
            )
            self._forwards.append(forward)
            return forward
        tagged = _refusing(lambda: replace(built, tags=tags))
        if isinstance(tagged, Choice) and not tagged.tags_checked:
            self._deferred_tags.append(tagged)
        return tagged

    def _followed(self, built: Asn1Type) -> Asn1Type:
        """The type a recursive reference names, once that is built, under the tags the reference was
        given; any other type itself. `A ::= B` met while `B` was being built leaves A a reference
        to B for good, and a constraint on A is one on B's type: on the reference it was dropped."""
        if not isinstance(built, Reference) or isinstance(_resolved(built), Reference):
            return built
        target = self._followed(built.resolved())
        for cls, number, explicit in reversed(built.tags):
            target = self._with_tag(target, cls, number, explicit)
        return target

    def _explicit(self, mode: str | None, built: Asn1Type, node) -> bool:
        """X.680 31.2.7, 31.2.9: whether a tag written with `mode` over `node`, the type `built`, is
        EXPLICIT. Over a CHOICE or an open type without a tag it is, whatever the module's default,
        and over a dummy reference, which may stand for one."""
        if mode == "EXPLICIT":
            return True
        dummy = _is_dummy(node)
        untagged = dummy or self._needs_explicit_tag(built)
        if mode == "IMPLICIT":
            if untagged:
                raise Asn1SemanticError(
                    f"IMPLICIT cannot tag {'a dummy reference' if dummy else 'a CHOICE or an open type'}: "
                    f"an implicit tag replaces the base tag and "
                    f"{'it may stand for a type without one' if dummy else 'neither has one'} "
                    f"(X.680 31.2.9)"
                )
            return False
        return untagged or self.node.tag_default == "EXPLICIT"

    # --- values -----------------------------------------------------------------------

    def _default(self, item: ast.ComponentNode, built: Asn1Type, label: str):
        if not item.has_default:
            return None, False
        return self.value(item.default, built, label), True

    def value(self, node, built: Asn1Type, label: str):
        """Turn a parsed value into the Python object the encoder model expects, one `built` has."""
        built = _resolved(built)
        value = self._value(node, built, label)
        problem = _misfit(built, value)
        if problem:
            raise Asn1SemanticError(f"{label}: {problem}")
        return value

    def _value(self, node, built: Asn1Type, label: str):
        if isinstance(node, ast.PreLowered):
            if node.kind != _VALUE:
                raise Asn1SemanticError(
                    f"{label}: a {node.kind} actual is used where a value is required"
                )
            return node.payload  # lowered where the instantiation is written (X.683 9.8)
        if pdv_name(built) == "EXTERNAL" and not isinstance(node, ast.RefValue):
            raise Asn1SemanticError(
                f"{label}: a value of EXTERNAL is written as X.680 37.5's associated type, not "
                f"the SEQUENCE that encodes it (X.690 8.18.1), and this compiler does not read one"
            )
        if isinstance(node, ast.IntValue):
            universal = _universal_of(built)
            if universal == Universal.REAL:
                return self._real(str(node.value), built, label)
            if universal == Universal.ENUMERATED:
                raise Asn1SemanticError(
                    f"{label}: a value of {built.name} is one of its identifiers, not the number "
                    f"{node.value} (X.680 20)"
                )
            return node.value
        if isinstance(node, ast.RealNumber):
            return self._real(node.text, built, label)
        if isinstance(node, ast.SpecialReal):
            return _SPECIAL_REALS[node.name]
        if isinstance(node, ast.StrValue):
            return node.value
        if isinstance(node, ast.BoolValue):
            return node.value
        if isinstance(node, ast.NullValue):
            if isinstance(built, OpenType):
                # `parameters NULL` of X.208's ANY (RFC 3370): the one value that names its type,
                # held as every open type's value is, by its encoding.
                return b"\x05\x00"
            return NULL
        if isinstance(node, ast.BitsValue):
            if isinstance(built, Primitive) and built.universal == int(Universal.BIT_STRING):
                # A BIT STRING value keeps its length in bits (X.680 22): `'101'B` is three bits,
                # not the octet that holds them.
                bits = BitString(node.data, len(node.data) * 8 - node.bits)
                return self._settled(built, bits, label)
            if isinstance(built, OpenType):
                raise Asn1SemanticError(
                    f"{label}: a bstring or hstring is not a value of {built.name}, which is "
                    f"`Type : Value` (X.681 14.6)"
                )
            return node.data
        if isinstance(node, ast.OidValue):
            return Oid(self._oid(node, label))
        if isinstance(node, ast.BracedValue):
            return self._braced(node, built, label)
        if isinstance(node, ast.RefValue):
            return self._named_value(node.name, built, label)
        if isinstance(node, ast.ChoiceValue):
            return self._choice_value(node, built, label)
        if isinstance(node, ast.OpenTypeValue):
            return self._open_type_value(node, built, label)
        if isinstance(node, ast.FieldValue):
            return self._field_value(node, built, label)
        if isinstance(node, ast.ContainingValue):
            raise Asn1SemanticError(
                f"{label}: a CONTAINING value is what an encoding of the value in it holds, which "
                f"depends on the rules in use (X.680 22.9, 23.3), and this compiler does not write one"
            )
        raise Asn1SemanticError(f"{label}: unsupported value {type(node).__name__}")

    @staticmethod
    def _real(text: str, built: Asn1Type, label: str) -> float | Decimal:
        """X.680 21.8: a realnumber names the base-10 value it writes, or, of a REAL held to base 2,
        the base-2 value nearest it. Zero has no base."""
        binary = _constraints.real_bases(getattr(built, "constraint", None)) == {2}
        try:
            return binary64(text) if binary else base10_value(text)
        except Asn1Error as exc:
            raise Asn1SemanticError(f"{label}: {exc}") from None

    def _real_sequence(self, node: ast.BracedValue, label: str) -> float | Decimal:
        """X.680 21.5's associated type, `{mantissa 5, base 10, exponent -1}`: the one notation that
        says which base a value has."""
        parts = [(n.name, n.value) for n in node.named or ()]
        if [name for name, _value in parts] != ["mantissa", "base", "exponent"]:
            raise Asn1SemanticError(
                f"{label}: a REAL in braces is {{mantissa M, base B, exponent E}} (X.680 21.5)"
            )
        mantissa, base, exponent = (
            self.value(value, _INTEGER, f"{label}.{name}") for name, value in parts
        )
        if mantissa == 0 or base not in (2, 10):
            raise Asn1SemanticError(
                f"{label}: a REAL in braces has a mantissa that is not 0 and base 2 or 10 "
                f"(X.680 21.5), not mantissa {mantissa} and base {base}"
            )
        try:
            if base == 10:
                return base10_value(f"{mantissa}E{exponent}")
            return exact_binary64(mantissa < 0, abs(mantissa), exponent)
        except Asn1Error as exc:
            raise Asn1SemanticError(f"{label}: {exc}") from None

    def _choice_value(self, node: ast.ChoiceValue, built: Asn1Type, label: str):
        """X.680 29.11: `identifier : Value`, the (alternative, value) pair a CHOICE encodes."""
        if not isinstance(built, Choice):
            raise Asn1SemanticError(
                f"{label}: `{node.name} : ...` is a CHOICE value, not a {built.name}"
            )
        for alt in built.alternatives:
            if alt.name == node.name:
                return (node.name, self.value(node.value, alt.type, f"{label}.{node.name}"))
        raise Asn1SemanticError(f"{label}: {node.name!a} is not an alternative of {built.name}")

    def _open_type_value(self, node: ast.OpenTypeValue, built: Asn1Type, label: str) -> bytes:
        """X.681 14.6: `Type : Value` -- an open type holds the complete encoding of a value of
        the type written before the colon (`OpenType`), so that is what it lowers to."""
        from bcir.asn1.tlv import encode_tlv

        if built is not None and not isinstance(built, (OpenType, Reference)):
            raise Asn1SemanticError(
                f"{label}: `Type : Value` is a value of an open type, not of {built.name} "
                f"(X.681 14.6)"
            )
        contained = self._type(node.type, f"{label} (open type value)")
        value = self.value(node.value, contained, label)
        try:
            return encode_tlv(contained.encode(value))
        except Asn1Error as exc:
            raise Asn1SemanticError(
                f"{label}: the open type value does not encode: {exc}"
            ) from None

    def _settings_of(self, obj: ast.ObjectAssignment, label: str) -> tuple:
        """An object's field settings. The parser reads an object in its class's syntax only
        when it has seen the class; an object of an imported class, whose WITH SYNTAX it did not
        have, is kept as its text and read here, where the class is visible (X.681 11.4) --
        never taken as an object with no settings, which would put an empty row in its table."""
        if obj.settings or not obj.raw or not obj.raw.lstrip().startswith("{"):
            return obj.settings
        settings = tuple(self._reparse(obj.raw, "object", label, obj.object_class))
        if self.objects.get(obj.name) is obj:
            self.objects[obj.name] = replace(obj, settings=settings)
        return settings

    def _object_named(self, name: str, label: str):
        """An information object by name, with the lowerer of the module that assigned it: its
        settings are read in that module, by its names."""
        found = self.objects.get(name)
        if found is not None:
            return found, self
        elsewhere = self._elsewhere(name, ast.ObjectAssignment)
        if elsewhere is not None:
            return elsewhere
        raise Asn1SemanticError(f"{label}: {name!a} is not an information object (X.681 15)")

    def _field_value(self, node: ast.FieldValue, built: Asn1Type, label: str):
        """X.681 15 ValueFromObject: `obj.&field`, following each object field on the way
        (`kwa.&smimeCaps.&id`). The last field is a value field; its setting is read in the
        module of the object that holds it, against the type the value stands for here."""
        obj, owner = self._object_named(node.object, label)
        for index, field_name in enumerate(node.fields):
            settings = owner._settings_of(obj, label)
            setting = next((s for s in settings if s.name == field_name), None)
            if setting is None:
                raise Asn1SemanticError(
                    f"{label}: object {obj.name} sets no {field_name} (X.681 15)"
                )
            if index == len(node.fields) - 1:
                if isinstance(setting.value, ast.ObjectsSetting):
                    raise Asn1SemanticError(
                        f"{label}: {obj.name}.{field_name} is an object or set, not a value"
                    )
                return owner.value(setting.value, built, label)
            held = setting.value
            if not (isinstance(held, ast.ObjectsSetting) and held.kind == "object"):
                raise Asn1SemanticError(
                    f"{label}: {obj.name}.{field_name} is not an object field (X.681 15)"
                )
            declared = owner._class(obj.object_class)
            governor = next(
                (f.governor for f in getattr(declared, "fields", ()) if f.name == field_name), None
            )
            if held.raw.replace("-", "").isalnum():  # a defined object
                obj, owner = owner._object_named(held.raw, label)
            else:  # an object written in place, in its class's syntax
                inline = owner._reparse(held.raw, "object", label, governor)
                obj = ast.ObjectAssignment(f"{obj.name}{field_name}", governor, "", tuple(inline))
        raise Asn1SemanticError(f"{label}: a value from an object names no field (X.681 15)")

    def _braced(self, node: ast.BracedValue, built: Asn1Type, label: str):
        """Resolve a `{ ... }` value against the type that governs it.

        The parser deliberately left this open (see `ast.BracedValue`): `{ 1 }` reads as
        both a one-element SEQUENCE OF value and a one-arc OBJECT IDENTIFIER, and only
        the type here can say which. A type that admits neither reading is an error
        rather than a default, because a DEFAULT the encoder can never compare equal to
        would quietly disable X.690 §11.5 for that component.
        """
        if isinstance(built, (SequenceOf, SetOf)):
            items, name = node.items, built.identifier
            if name is not None and items != ():  # X.680 26.12: each item is written with its name
                items = None if node.named is None else [item.value for item in node.named]
                if items is None or any(item.name != name for item in node.named):
                    raise Asn1SemanticError(
                        f"{label}: {built.name} needs a value {{ {name} value, ... }} (X.680 26.12)"
                    )
            if items is None:
                raise Asn1SemanticError(
                    f"{label}: {built.name} needs a value list, {{ value, ... }} (X.680 26.11)"
                )
            return [self.value(item, built.element, label) for item in items]
        if isinstance(built, Primitive) and built.universal in (
            int(Universal.OBJECT_IDENTIFIER),
            int(Universal.RELATIVE_OID),
        ):
            if node.arcs is None:
                raise Asn1SemanticError(
                    f"{label}: {built.name} needs object identifier arcs, but the "
                    f"braced value is a comma-separated value list"
                )
            relative = built.universal == int(Universal.RELATIVE_OID)
            arcs = self._oid(ast.OidValue(node.arcs), label, relative=relative)
            return RelativeOid(arcs) if relative else Oid(arcs)
        if isinstance(built, (Sequence, Set)):
            return self._component_values(node, built, label)
        if isinstance(built, Primitive) and built.universal == int(Universal.BIT_STRING):
            return self._named_bits(node, built, label)
        if isinstance(built, Primitive) and is_restricted_string(built.universal):
            return self._characters(node, built, label)
        if _universal_of(built) == Universal.REAL:
            return self._real_sequence(node, label)
        if node.items == ():
            # `{}` against a constructed type with no element: an empty SEQUENCE/SET.
            return {}
        raise Asn1SemanticError(
            f"{label}: a braced value needs a SEQUENCE OF / SET OF or OBJECT "
            f"IDENTIFIER type, not {built.name}"
        )

    def _characters(self, node: ast.BracedValue, built: Asn1Type, label: str) -> str:
        """X.680 41.8 a character string value in braces: a Quadruple `{group, plane, row, cell}`
        of a UniversalString, UTF8String or BMPString, a Tuple `{column, row}` of an IA5String,
        or a CharacterStringList of those, strings and value references end to end."""
        items = node.items or ()
        cells = tuple(v.value for v in items if isinstance(v, ast.IntValue))
        if cells and len(cells) == len(items):
            wide = built.universal in _QUADRUPLE_STRINGS
            found = character_at(cells) if len(cells) == (4 if wide else 2) else None
            if found is None or not (wide or built.universal == Universal.IA5_STRING):
                raise Asn1SemanticError(
                    f"{label}: {{{', '.join(map(str, cells))}}} is no character of {built.name}: a "
                    f"UniversalString, UTF8String or BMPString one is {{group, plane, row, cell}} and "
                    f"an IA5String one {{column, row}} (X.680 41.8)"
                )
            return found
        parts = [self.value(v, built, label) for v in items if not isinstance(v, ast.IntValue)]
        if not items or len(parts) != len(items) or not all(isinstance(p, str) for p in parts):
            raise Asn1SemanticError(
                f"{label}: a character string value in braces lists strings, characters by their "
                f"cells and value references (X.680 41.8)"
            )
        return "".join(parts)

    def _named_bits(self, node: ast.BracedValue, built: Asn1Type, label: str):
        """X.680 22.7: a BIT STRING value as the named bits that are one, `{ secret, topSecret }`:
        those bits set, and no more after the last of them than the type's SIZE asks for
        (`settled_bits`; `{}` is the empty bitstring where it asks for none)."""
        if node.items is None or not all(isinstance(v, ast.RefValue) for v in node.items):
            raise Asn1SemanticError(
                f"{label}: a BIT STRING value in braces lists named bits, `{{ name, ... }}`"
            )
        positions = set()
        for item in node.items:
            bit = _item_value(item.name, built)
            if bit is None:
                raise Asn1SemanticError(
                    f"{label}: {item.name!a} is no named bit of {built.name} (X.680 22)"
                )
            if bit >= MAX_NAMED_BITS:
                raise Asn1SemanticError(
                    f"{label}: {item.name!a} is bit {bit}, and a value of named bits has at most "
                    f"{MAX_NAMED_BITS} here"
                )
            positions.add(bit)
        length = max(positions, default=-1) + 1
        octets = bytearray((length + 7) // 8)
        for bit in positions:
            octets[bit // 8] |= 0x80 >> (bit % 8)
        return self._settled(built, BitString(bytes(octets), len(octets) * 8 - length), label)

    @staticmethod
    def _settled(built: Asn1Type, bits: BitString, label: str) -> BitString:
        """`settled_bits`, its refusal the value's."""
        try:
            return settled_bits(built, bits)
        except Asn1Error as exc:
            raise Asn1SemanticError(f"{label}: {exc}") from None

    def _component_values(self, node: ast.BracedValue, built: Asn1Type, label: str) -> dict:
        """X.680 25.18, 27.7: a SEQUENCE or SET value, `{ identifier Value, ... }`, as the dict
        the encoder takes: each named component once, in the SEQUENCE's order, every component
        that is neither OPTIONAL, DEFAULT nor an extension addition present."""
        if node.named is None:
            raise Asn1SemanticError(
                f"{label}: {built.name} needs a value {{ identifier value, ... }} (X.680 25.18)"
            )
        components = flat_components(built.components)
        position = {c.name: i for i, c in enumerate(components)}
        out: dict = {}
        last = -1
        for named in node.named:
            if named.name not in position:
                raise Asn1SemanticError(f"{label}: {built.name} has no component {named.name!a}")
            if named.name in out:
                raise Asn1SemanticError(f"{label}: component {named.name!a} is given twice")
            if isinstance(built, Sequence) and position[named.name] < last:
                raise Asn1SemanticError(
                    f"{label}: {named.name!a} is out of the SEQUENCE's order (X.680 25.18)"
                )
            last = position[named.name]
            component = components[last]
            out[named.name] = self.value(named.value, component.type, f"{label}.{named.name}")
        missing = [
            c.name
            for c in components
            if c.name not in out and not (c.optional or c.has_default or c.extension)
        ]
        if missing:
            raise Asn1SemanticError(f"{label}: {built.name} value lacks {', '.join(missing)}")
        violation = additions_violation(built, out)
        if violation:
            raise Asn1SemanticError(f"{label}: {violation}")
        return out

    def _value_named(self, name: str):
        """The value assignment a reference names, with the lowerer of the module that makes it."""
        own = self.node.value_assignments().get(name)
        return (own, self) if own is not None else self._elsewhere(name, ast.ValueAssignment)

    def _assigned_value(self, assignment: ast.ValueAssignment, label: str, wanted=None):
        """The value a value assignment denotes, lowered against the type IT was assigned
        (X.680 §16.2): `x C ::= red` is C's `red` wherever `x` is used, so it cannot be read
        against the type that names it, `wanted`, which has to be one its values map to (C.6.1).
        A value that names itself on the way is refused."""
        name = assignment.name
        if name in self._values_in_progress:
            raise Asn1SemanticError(
                f"{label}: value {name!a} is defined in terms of itself (X.680 16.2)"
            )
        self._values_in_progress.add(name)
        try:
            governor = self._type(assignment.type, f"{label} (value {name})")
            if not _maps_to(governor, wanted):
                raise Asn1SemanticError(
                    f"{label}: {name!a} is a value of {_resolved(governor).name}, which is none of "
                    f"{_resolved(wanted).name} (X.680 C.6.1)"
                )
            return self.value(assignment.value, governor, label)
        finally:
            self._values_in_progress.discard(name)

    def _named_value(self, name: str, built: Asn1Type, label: str, what: str = "DEFAULT"):
        """A bare identifier as a value: one the type names (`_item_value`), or a
        valuereference assigned elsewhere in the module."""
        item = _item_value(name, built)
        if item is not None:
            return item
        found = self._value_named(name)
        if found is not None:  # lowered in ITS module: its names, its enumerations
            return found[1]._assigned_value(found[0], label, built)
        raise Asn1SemanticError(
            f"{label}: {what} {name!a}, which is neither an enumeration item of "
            f"{built.name} nor a value assigned in this module or one it imports"
            if what != "DEFAULT"
            else f"{label}: DEFAULT {name!a} is neither an enumeration item of "
            f"{built.name} nor a value assigned in this module or one it imports"
        )


def _item_value(name: str, built) -> int | None:
    """The number `built` gives the identifier `name`: an ENUMERATED's item, an INTEGER's named number
    or a BIT STRING's named bit. None where it gives it none."""
    if not isinstance(built, Primitive):
        return None
    return dict(built.enum_items() + built.numbers).get(name)


#: The names X.660 gives arcs, by the arcs that lead to them: what an object identifier value may write
#: with no number (X.680 32.7), so that `{ iso standard 8571 1 }` is 1.0.8571.1.
_ARC_NAMES: dict[tuple[int, ...], dict[str, int]] = {
    (): {"itu-t": 0, "ccitt": 0, "iso": 1, "joint-iso-itu-t": 2, "joint-iso-ccitt": 2},
    (0,): {
        "recommendation": 0,
        "question": 1,
        "administration": 2,
        "network-operator": 3,
        "identified-organization": 4,
        "r-recommendation": 5,
    },
    (0, 0): {letter: number for number, letter in enumerate("abcdefghijklmnopqrstuvwxyz", 1)},
    (1,): {
        "standard": 0,
        "registration-authority": 1,
        "member-body": 2,
        "identified-organization": 3,
    },
}


#: X.680 §8.1 tag classes, as spelled in the notation. An empty class name is the default
#: context-specific case (`[0]`), which is why it maps to CONTEXT rather than UNIVERSAL.
_TAG_CLASSES = {
    "": TagClass.CONTEXT,
    "UNIVERSAL": TagClass.UNIVERSAL,
    "APPLICATION": TagClass.APPLICATION,
    "PRIVATE": TagClass.PRIVATE,
}


def _peel_tag(node):
    """Split `[class n] IMPLICIT Type` into (Type, n, mode, class); 4x None if untagged.

    A type actual lowered in another module keeps the tag it was written with, its mode
    already resolved there (X.683 §9.8), so it is peeled with that mode spelled out."""
    if isinstance(node, ast.PreLowered) and node.tag is not None:
        cls, number, explicit = node.tag
        return replace(node, tag=None), number, ("EXPLICIT" if explicit else "IMPLICIT"), cls
    if isinstance(node, ast.Tagged):
        cls = _TAG_CLASSES.get(node.tag_class)
        if cls is None:
            raise Asn1SemanticError(f"unknown tag class {node.tag_class!a}")
        return node.inner, node.number, node.mode, cls
    return node, None, None, None


def _beneath(node):
    """The type `node` is, under its tags and constraints and the mark of a dummy."""
    while True:
        if isinstance(node, (ast.Tagged, ast.Constrained)):
            node = node.inner
        elif isinstance(node, ast.DummyType):
            node = node.actual
        else:
            return node


def _is_dummy(node) -> bool:
    """Whether the type a tag is written over is a dummy reference, constrained or not."""
    while isinstance(node, ast.Constrained):
        node = node.inner
    return isinstance(node, ast.DummyType)


def _unbracketed(nodes):
    """The items of a component list, a version bracket's in its place."""
    for node in nodes:
        if isinstance(node, ast.ExtensionGroup):
            yield from node.components
        else:
            yield node


def _root(nodes):
    """The items of a component list's extension root: those before its first marker and after its
    second (X.680 25.1)."""
    markers = 0
    for node in nodes:
        if isinstance(node, ast.ExtensionMarker):
            markers += 1
        elif markers != 1:
            yield node


def containment_graph(node: ast.ModuleNode) -> dict[str, tuple[str, ...]]:
    """Each type (or parameterized type) the module assigns -> the ones its definition names.

    The edges are the references a value's encoding follows: components, elements,
    alternatives, tagged and constrained types, and the template a parameterized reference
    instantiates. A name in a constraint (a contained subtype) is not containment, and a
    reference into another module cannot close a cycle in this one."""
    names = set(node.type_assignments())
    names |= {a.name for a in node.assignments if isinstance(a, ast.ParameterizedAssignment)}
    graph: dict[str, tuple[str, ...]] = {}
    for assignment in node.assignments:
        if isinstance(assignment, ast.TypeAssignment):
            body = assignment.type
        elif isinstance(assignment, ast.ParameterizedAssignment) and isinstance(
            assignment.body, ast.TypeAssignment
        ):
            body = assignment.body.type
        else:
            continue
        found: set[str] = set()
        stack = [body]
        while stack:
            item = stack.pop()
            if isinstance(item, (ast.TypeRef, ast.ParameterizedRef)):
                if item.module in (None, node.name) and item.name in names:
                    found.add(item.name)
                if isinstance(item, ast.ParameterizedRef):
                    stack.extend(item.actuals)
            elif isinstance(item, ast.Constrained):
                stack.append(item.inner)  # the constraints are not containment
            elif isinstance(item, (tuple, list)):
                stack.extend(item)
            elif dataclasses.is_dataclass(item) and not isinstance(item, type):
                stack.extend(getattr(item, f.name) for f in dataclasses.fields(item))
        graph[assignment.name] = tuple(sorted(found))
    return graph


def recursive_types(node: ast.ModuleNode) -> dict[str, tuple[str, ...]]:
    """Every type on a cycle of the containment graph, with its strongly connected component
    (Tarjan's algorithm, iterative so a long chain of definitions cannot exhaust the stack).
    A type is recursive when its component has more than one member or it names itself."""
    graph = containment_graph(node)
    index: dict[str, int] = {}
    low: dict[str, int] = {}
    on_stack: set[str] = set()
    stack: list[str] = []
    out: dict[str, tuple[str, ...]] = {}
    counter = 0
    for root in sorted(graph):
        if root in index:
            continue
        work = [(root, iter(graph[root]))]
        index[root] = low[root] = counter
        counter += 1
        stack.append(root)
        on_stack.add(root)
        while work:
            name, edges = work[-1]
            advanced = False
            for nxt in edges:
                if nxt not in graph:
                    continue
                if nxt not in index:
                    index[nxt] = low[nxt] = counter
                    counter += 1
                    stack.append(nxt)
                    on_stack.add(nxt)
                    work.append((nxt, iter(graph[nxt])))
                    advanced = True
                    break
                if nxt in on_stack:
                    low[name] = min(low[name], index[nxt])
            if advanced:
                continue
            work.pop()
            if work:
                parent = work[-1][0]
                low[parent] = min(low[parent], low[name])
            if low[name] == index[name]:
                members = []
                while True:
                    top = stack.pop()
                    on_stack.discard(top)
                    members.append(top)
                    if top == name:
                        break
                component = tuple(sorted(members))
                if len(component) > 1 or name in graph[name]:
                    for member in component:
                        out[member] = component
    return dict(sorted(out.items()))


#: X.680 21.6's special values, as the model's floats.
_SPECIAL_REALS = {
    "PLUS-INFINITY": math.inf,
    "MINUS-INFINITY": -math.inf,
    "NOT-A-NUMBER": math.nan,
}


def _universal_of(built) -> int | None:
    built = _resolved(built)
    return built.universal if isinstance(built, Primitive) else None


#: What a value is called where the type it is written for has none such, by how the model holds it.
_HELD_AS = (
    (Asn1Null, "NULL"),
    (bool, "a BOOLEAN value"),
    (int, "an INTEGER value"),
    ((float, Decimal), "a REAL value"),
    (str, "a character string"),
    (BitString, "a BIT STRING value"),
    (bytes, "a bstring or hstring"),
    (Oid, "an OBJECT IDENTIFIER value"),
    (RelativeOid, "a RELATIVE-OID value"),
    (dict, "a SEQUENCE or SET value"),
    (list, "a SEQUENCE OF or SET OF value"),
    (tuple, "a CHOICE value"),
)
#: How the model holds each type's values, a character string and a time being a `str`.
_HOLDS = {
    Universal.BOOLEAN: bool,
    Universal.INTEGER: int,
    Universal.BIT_STRING: BitString,
    Universal.OCTET_STRING: bytes,
    Universal.NULL: Asn1Null,
    Universal.OBJECT_IDENTIFIER: Oid,
    Universal.REAL: (float, Decimal),
    Universal.ENUMERATED: int,
    Universal.RELATIVE_OID: RelativeOid,
}


def _misfit(built: Asn1Type | None, value) -> str | None:
    """Why `value` is no value of `built`, or None: the one check a DEFAULT, an assigned value, an
    actual parameter and an object's field are held to. A DEFAULT of another type equals no value
    the encoder meets, so it switched X.690 11.5 off for its component, and a decoder gave it back
    for one that is absent. Asked of each value where it is read, so a composite is held to its
    kind and what is in it was already held to its own; whether a value meets its type's constraint
    is not asked here."""
    built = _resolved(built)
    if isinstance(built, Primitive):
        wanted = _HOLDS.get(built.universal, str)
    elif isinstance(built, (Sequence, Set)):
        wanted = dict
    elif isinstance(built, (SequenceOf, SetOf)):
        wanted = list
    elif isinstance(built, Choice):
        wanted = tuple
    elif isinstance(built, OpenType):
        wanted = bytes  # the encoding of a `Type : Value` (X.681 14.6)
    else:
        return None  # no governor is known, or one that is still being built
    held, called = next(pair for pair in _HELD_AS if isinstance(value, pair[0]))
    if held != wanted:
        return f"{called} is not a value of {built.name}"
    if not isinstance(value, str):
        return None
    number = built.universal
    if number in (Universal.OID_IRI, Universal.RELATIVE_OID_IRI):
        return iri_violation(number, value)
    if not is_restricted_string(number):
        return time_violation(number, value)
    strange = next((c for c in value if not char_admitted(number, ord(c))), None)
    if strange is not None:
        return f"{value!a} holds {strange!a}, which is no character of {built.name} (X.680 41)"
    return None


#: The string types whose values map to one another's (X.680 C.5.2).
_MAPPED_STRINGS = frozenset(
    (
        Universal.UTF8_STRING,
        Universal.NUMERIC_STRING,
        Universal.PRINTABLE_STRING,
        Universal.IA5_STRING,
        Universal.VISIBLE_STRING,
        Universal.UNIVERSAL_STRING,
        Universal.BMP_STRING,
    )
)


def _maps_to(governor: Asn1Type, wanted: Asn1Type | None) -> bool:
    """Whether a value of `governor` can stand where one of `wanted` is asked for (X.680 C.4-C.6):
    of two types with no components they are the same type under their tags, constraints and named
    numbers, or two strings of C.5.2. What a type with components needs is asked of its values
    (`_misfit`)."""
    here, there = _resolved(governor), _resolved(wanted)
    if not (isinstance(here, Primitive) and isinstance(there, Primitive)):
        return True
    return here.universal == there.universal or {here.universal, there.universal} <= _MAPPED_STRINGS


def _held_constraint(constraint, built: Asn1Type, label: str):
    """`constraint` once every value it writes is one of `built`'s: `INTEGER ("a")` names no INTEGER,
    bounded nothing, and the type was encoded as an unconstrained one.

    A range of a DATE, TIME-OF-DAY, DATE-TIME or DURATION is kept by its text alone. X.680 orders
    times by rules of their own, and no encoding sees such a range (X.691 10.3.18), so the checker
    answers that it does not know what one admits."""
    universal = _universal_of(built)
    kind = _resolved(built)
    described = universal == Universal.OBJECT_DESCRIPTOR  # a string, of no restricted string type
    strings = universal is not None and is_restricted_string(universal) and not described
    lists = isinstance(kind, (SequenceOf, SetOf))
    fielded = isinstance(kind, (Sequence, Set, Choice)) or universal in _FIELDED

    def held(value) -> None:
        problem = _misfit(built, value)
        if universal == Universal.ENUMERATED and not problem:
            # One of its identifiers, or the number one of them has, which is the same item to every rail.
            if value not in {number for _name, number in kind.enum_items()}:
                problem = f"{value} is the number of no item of {built.name} (X.680 20)"
        if problem:
            raise Asn1SemanticError(f"{label}: constraint {constraint}: {problem}")

    def applies(applicable: bool, what: str, clause: str) -> None:
        if not applicable:
            raise Asn1SemanticError(
                f"{label}: constraint {constraint}: {what}, not {kind.name} (X.680 {clause})"
            )

    def go(node):
        if isinstance(node, _constraints.SingleValue):
            held(node.value)
        elif isinstance(node, _constraints.Size):
            sized = lists or strings or described or universal in _SIZED
            applies(sized, "SIZE constrains a string, a SEQUENCE OF or a SET OF", "51.5")
        elif isinstance(node, _constraints.PermittedAlphabet):
            applies(strings or described, "FROM constrains a restricted character string", "51.7")
            for value in _constraints.written(node.inner):  # the parent's values too (51.7.3)
                if isinstance(value, str):
                    held(value)
        elif isinstance(node, _constraints.Unmodelled):
            for word, applicable, what, clause in (
                ("PATTERN ", strings, "a restricted character string", "51.9"),
                ("WITH COMPONENT ", lists, "a SEQUENCE OF or a SET OF", "51.8.4"),
                ("WITH COMPONENTS ", fielded, "a type with components", "51.8.5"),
                ("SETTINGS ", universal == Universal.TIME, "a TIME type", "51.10"),
            ):
                if node.text.startswith(word):
                    applies(applicable, f"{word}constrains {what}", clause)
            if _writes_a_real(node.text):
                applies(False, "a REAL value constrains a REAL", "51.2.2")
            return _constraints.Unmodelled(node.text)
        elif isinstance(node, _constraints.ValueRange) and universal in _ORDERED_TIMES:
            for end in (node.lower, node.upper):
                if end is not None:
                    held(end)
            return _constraints.Unmodelled(str(node).removeprefix("(").removesuffix(")"))
        elif isinstance(node, _constraints.ValueRange) and node != _EVERY_VALUE:
            ranged = universal in (Universal.INTEGER, Universal.REAL)
            applies(
                ranged,
                "a value range constrains an INTEGER, a REAL or a DATE, TIME-OF-DAY, DATE-TIME or "
                "DURATION",
                "51.4.2",
            )
        elif isinstance(node, (_constraints.Union, _constraints.Intersection)):
            return type(node)(tuple(map(go, node.parts)))
        elif isinstance(node, _constraints.Extensible):
            additions = None if node.additions is None else go(node.additions)
            return _constraints.Extensible(go(node.root), additions)
        elif isinstance(node, _constraints.Except):
            base = None if node.base is None else go(node.base)
            return _constraints.Except(base, go(node.excluded))
        return node

    return go(constraint)


def _writes_a_real(text: str) -> bool:
    """Whether a subtype element kept as `text` is a value, or a range with an end, in a notation that
    only a REAL has (X.680 21.6): a realnumber with a point or an exponent, minus zero, or a special
    value."""
    from .lexer import tokenize

    depth, starts, negative = 0, True, False
    for tok in tokenize(text, "<element>"):
        if starts and tok.text not in ("<", "-"):
            special = tok.kind == "reserved" and tok.text in _SPECIAL_REALS
            if tok.kind == "realnumber" or special or (negative and tok.text == "0"):
                return True
            starts = False
        negative = tok.text == "-"
        depth += (tok.text in ("(", "{")) - (tok.text in (")", "}"))
        starts = starts or (depth == 0 and tok.text == "..")
    return False


#: X.680's clause on each type whose notation names numbers.
_NAMING_CLAUSES = {"INTEGER": 19, "ENUMERATED": 20, "BIT STRING": 22}


def _check_named(node: ast.Builtin, label: str) -> None:
    """The identifiers of an INTEGER's named numbers, an enumeration's items or a BIT STRING's named
    bits are distinct, and so are their numbers, the additions' with the root's (X.680 19, 20, 22).
    An enumeration's additions ascend (X.691 14.1). Two of one name were the last one's number."""
    clause = f"(X.680 {_NAMING_CLAUSES.get(node.name)})"
    names: set[str] = set()
    held: dict[int, str] = {}
    for item in node.named + node.extension_named:
        if item.name in names:
            raise Asn1SemanticError(f"{label}: {node.name} names {item.name!a} twice {clause}")
        if item.number in held:
            raise Asn1SemanticError(
                f"{label}: {node.name} gives {held[item.number]!a} and {item.name!a} the one value "
                f"{item.number} {clause}"
            )
        names.add(item.name)
        held[item.number] = item.name
    for before, item in zip(node.extension_named, node.extension_named[1:]):
        if item.number < before.number:
            raise Asn1SemanticError(
                f"{label}: ENUMERATED's addition {item.name!a} has the value {item.number}, below "
                f"the {before.number} of {before.name!a} before it (X.680 20, X.691 14.1)"
            )


def _needs_explicit_tag(built: Asn1Type) -> bool:
    """X.680 §31.2.7: a tag over a CHOICE or an OPEN TYPE is always EXPLICIT.

    Both have no tag of their own -- a CHOICE shows the chosen alternative's tag (§29.1),
    an open type the contained value's -- so an implicit tag would have nothing to
    replace and would erase the only discriminator on the wire.
    """
    for _ in range(MAX_RECURSION):
        if built.tags:  # a tagged CHOICE has a tag an IMPLICIT one can replace
            return False
        if not isinstance(built, Reference):
            break
        built = built.resolved()
    return isinstance(built, (Choice, OpenType))


def _element_of(built: Asn1Type | None):
    return built.element if isinstance(built, (SequenceOf, SetOf)) else None


def _reference_name(node) -> str | None:
    """The type reference `node` is written as under its tags and constraints, which names it in XML
    (X.680 26.10), or None."""
    node = _beneath(node)
    if isinstance(node, ast.PreLowered):
        return node.reference
    return node.name if isinstance(node, ast.TypeRef) else None


def _item_names(node) -> dict:
    """What a SEQUENCE OF or SET OF calls its items (X.680 26.9, 26.10)."""
    return {"identifier": node.element_name, "reference": _reference_name(node.element)}


def _render_name(node) -> str:
    if isinstance(node, ast.DummyType):
        return _render_name(node.actual)
    if isinstance(node, ast.TypeRef):
        return node.name
    if isinstance(node, ast.Builtin):
        return node.name
    if isinstance(node, ast.SequenceOfType):
        return f"SEQUENCE OF {_render_name(node.element)}"
    if isinstance(node, ast.SetOfType):
        return f"SET OF {_render_name(node.element)}"
    return {ast.SequenceType: "SEQUENCE", ast.SetType: "SET", ast.ChoiceType: "CHOICE"}.get(
        type(node), "TYPE"
    )


def lower(node: ast.ModuleNode, imports: dict[str, Module] | None = None) -> LoweredModule:
    """One module, against the `imports` lowered already, each by its name (`lower_modules`)."""
    return lower_modules({node.name: node}, imports)[node.name]


def _sources(node: ast.ModuleNode, name: str) -> list[str]:
    """The modules a module's IMPORTS lists `name` from, each once."""
    return list(dict.fromkeys(item.module for item in node.imports if name in item.symbols))


def _assigned(node: ast.ModuleNode | None, name: str, kind):
    """The assignment of `kind` a module makes under `name`, None where it makes none."""
    for assignment in node.assignments if node is not None else ():
        if isinstance(assignment, kind) and assignment.name == name:
            return assignment
    return None


def _exports(module, name: str) -> bool:
    """Whether other modules may refer to `name` in `module`: where it lists what it EXPORTS, only
    what it lists (X.680 13.13 b, 13.14)."""
    node = getattr(module, "node", None)
    return node is None or node.exports is None or name in node.exports


def _exported_type(module, name: str, via: tuple = ()):
    """`name` as `module` offers it: its own type, or one it imports from one module and so passes
    on. None where it offers none, or where the module is not there to ask."""
    if module is None or id(module) in via or not _exports(module, name):
        return None
    if name in module.types:
        return module.types[name]
    node = getattr(module, "node", None)
    sources = _sources(node, name) if node is not None else ()
    if len(sources) != 1:  # none, or two: X.680 13 lets a module pass on neither of those
        return None
    return _exported_type(
        (getattr(module, "imports", None) or {}).get(sources[0]), name, via + (id(module),)
    )


def _resolved(built):
    """A recursive reference's target, once the module is complete; any other type itself."""
    if isinstance(built, Reference):
        try:
            return resolve(built)
        except Asn1Error:
            return built
    return built


class SiblingRefused(Asn1SemanticError):
    """A sibling module (`lower_modules`) could not build a type this module needs from it: the
    refusal is the sibling's, and is reported as the sibling's, not as this module's."""

    def __init__(self, module: str, key: str, cause: Exception):
        super().__init__(f"imports from {module}, which refuses: {cause}")
        self.module, self.key = module, key


class _SiblingTypes(Mapping):
    """A sibling module's types, each built by its own lowerer when first asked for."""

    def __init__(self, lowerer: "Lowerer", key: str):
        self._lowerer, self._key = lowerer, key

    def __contains__(self, name) -> bool:
        return name in self._lowerer.assignments

    def __getitem__(self, name):
        if name not in self._lowerer.assignments:
            raise KeyError(name)
        try:
            return self._lowerer._type_by_name(name)
        except (Asn1SemanticError, Asn1SyntaxError) as exc:
            raise SiblingRefused(self._lowerer.node.name, self._key, exc) from exc

    def __iter__(self):
        return iter(self._lowerer.assignments)

    def __len__(self) -> int:
        return len(self._lowerer.assignments)


class _Sibling:
    """A module lowered beside this one (`lower_modules`), seen through its own lowerer: the
    attributes an imported `LoweredModule` offers, live."""

    def __init__(self, lowerer: "Lowerer", key: str):
        self.lowerer = lowerer
        self.module = self  # `imported.module.types`, as a LoweredModule spells it
        self.types = _SiblingTypes(lowerer, key)

    @property
    def node(self):
        return self.lowerer.node

    @property
    def imports(self):
        return self.lowerer.imported

    @property
    def assigned_tags(self):
        return self.lowerer.assigned_tags


def sibling_lowerers(
    nodes: dict[str, ast.ModuleNode], reach: dict[str, dict[str, object]]
) -> dict[str, "Lowerer"]:
    """One lowerer per module of a set that import one another. `reach[key]` is what the names of
    modules denote in the module `key`: a key of `nodes`, seen as a `_Sibling`, or a module already
    lowered. X.680 lets two modules import from each other (RFC 5912's PKIX1Explicit-2009 and
    PKIX1Implicit-2009 do), which no import order can lower one at a time; a type one of them needs
    from the other is built, by the other's lowerer, when it is first referenced. `run()` each to
    lower it."""
    lowerers = {key: Lowerer(node, {}) for key, node in nodes.items()}
    siblings = {key: _Sibling(lowerer, key) for key, lowerer in lowerers.items()}
    for key, lowerer in lowerers.items():
        lowerer.imported = {
            name: siblings[found] if isinstance(found, str) else found
            for name, found in reach[key].items()
        }
    return lowerers


def identifier(oid: ast.OidValue | None) -> tuple[int, ...] | None:
    """The arcs of a module's object identifier, its own or the one IMPORTS gives it, where each is a
    number or a name X.660 gives one. None for none, and for one that names a defined value, whose
    module the name decides."""
    arcs: list[int] = []
    for arc in oid.arcs if oid is not None else ():
        number = arc.number
        if number is None:
            number = _ARC_NAMES.get(tuple(arcs), {}).get(arc.name)
        if type(number) is not int:
            return None
        arcs.append(number)
    return tuple(arcs) or None


def denoted(item: ast.SymbolsFromModule, known: dict, named):
    """Which module an IMPORTS list takes from, as its key in `known`, which gives each module's
    `identifier`; `named` is the key of the one of that name, or None. The object identifier decides
    where a module has it (X.680 13.11): that module; WITH SUCCESSORS, the latest of it and those
    that differ from it by a greater last arc; WITH DESCENDANTS, the largest of it and those beneath
    it (13.16 f). Where none has it the name decides, whatever its module's identifier (RFC 6268
    prints a wrong one), but for a selection, which said what else would do."""
    wanted = identifier(item.oid)
    if wanted is None:
        return named

    def meets(arcs: tuple[int, ...]) -> bool:
        if item.selection == "SUCCESSORS":
            return arcs[:-1] == wanted[:-1] and arcs[-1] >= wanted[-1]
        return (arcs[: len(wanted)] if item.selection == "DESCENDANTS" else arcs) == wanted

    found = [(arcs, key) for key, arcs in known.items() if arcs is not None and meets(arcs)]
    if found:
        return max(found, key=lambda pair: pair[0])[1]
    return None if item.selection and known.get(named) is not None else named


def lower_modules(
    nodes: dict[str, ast.ModuleNode], imports: dict[str, Module] | None = None
) -> dict[str, LoweredModule]:
    """`lower` for modules that import one another (`sibling_lowerers`), by module name, beside the
    `imports` lowered already. What a module's IMPORTS calls a module is the one `denoted` finds;
    any other name of a module is its own (X.680 13.17)."""
    imports = imports or {}
    modules = {**imports, **{name: name for name in nodes}}
    known = {name: module.oid or None for name, module in imports.items()}
    known.update({name: identifier(node.oid) for name, node in nodes.items()})
    reach = {}
    for name, node in nodes.items():
        others = {key: arcs for key, arcs in known.items() if key != name}
        reach[name] = {key: modules[key] for key in others}
        for item in node.imports:
            found = denoted(item, others, item.module if item.module in others else None)
            if found is not None:
                reach[name][item.module] = modules[found]
            else:
                reach[name].pop(item.module, None)
    return {name: lowerer.run() for name, lowerer in sibling_lowerers(nodes, reach).items()}


#: The governor of a SIZE bound: a length is an INTEGER value (X.680 §51.5).
_INTEGER = Primitive(Universal.INTEGER, "INTEGER")
#: The components of REAL's associated type (X.680 21.5).
_REAL_PARTS = {
    "mantissa": _INTEGER,
    "base": replace(
        _INTEGER,
        constraint=_constraints.Union((_constraints.SingleValue(2), _constraints.SingleValue(10))),
    ),
    "exponent": _INTEGER,
}
#: The types whose subtypes X.680 51 also writes as a range of times.
_ORDERED_TIMES = (Universal.DATE, Universal.TIME_OF_DAY, Universal.DATE_TIME, Universal.DURATION)
#: The types besides the restricted strings and the lists a SIZE constrains, and the ones besides
#: SEQUENCE, SET and CHOICE that WITH COMPONENTS does (X.680 Tables 11 and 12).
_SIZED = (Universal.BIT_STRING, Universal.OCTET_STRING)
_FIELDED = (Universal.REAL, Universal.TIME)
#: MIN..MAX: what a contained subtype of any type at all is, where that type has no constraint.
_EVERY_VALUE = _constraints.ValueRange(None, None)
#: The string types whose characters a Quadruple names; a Tuple is IA5String's (X.680 41.8).
_QUADRUPLE_STRINGS = (Universal.UTF8_STRING, Universal.UNIVERSAL_STRING, Universal.BMP_STRING)

#: X.683 §8.3-§8.4: what a dummy reference stands for.
_TYPE, _VALUE, _VALUE_SET, _CLASS, _OBJECT, _OBJECT_SET = (
    "type",
    "value",
    "value-set",
    "class",
    "object",
    "object-set",
)

#: How deep instantiations may nest before the definition is called non-terminating. A
#: template whose recursive reference grows its own actuals (`T {X} ::= ... T {SEQUENCE OF
#: X}`) denotes an infinite family; it is refused rather than allowed to exhaust the stack.
_MAX_INSTANCE_DEPTH = 64


@dataclass(frozen=True)
class _Binding:
    """One dummy reference bound by an instantiation (X.683 §9.7).

    `actual` is the replacement in AST form: a type node for a type, a `PreLowered` value for
    a value (lowered against the governor where the instantiation is written), a constrained
    governor for a value set, a module-level or synthetic NAME for a class, object or object
    set. `element` is a value set's constraint element. `key` is the structural identity the
    instance is memoised under."""

    kind: str
    actual: object
    element: object = None
    key: str = ""

    def as_type(self, dummy: str):
        if self.kind in (_TYPE, _VALUE_SET):
            return self.actual
        raise Asn1SemanticError(f"dummy {dummy} stands for a {self.kind}, not a type (X.683 9.6)")

    def as_value(self, dummy: str):
        if self.kind == _VALUE:
            return self.actual
        raise Asn1SemanticError(f"dummy {dummy} stands for a {self.kind}, not a value (X.683 9.6)")

    def as_name(self, dummy: str, kinds: tuple[str, ...]) -> str:
        if self.kind in kinds and isinstance(self.actual, str):
            return self.actual
        raise Asn1SemanticError(
            f"dummy {dummy} stands for a {self.kind}, where {' or '.join(kinds)} is required "
            f"(X.683 9.6)"
        )

    def as_actual(self, dummy: str):
        """The binding passed on as an actual parameter of a nested reference."""
        if self.kind == _VALUE_SET:
            return ast.PreLowered(_VALUE_SET, self.element, key=self.key)
        return self.actual


def _key(node) -> str:
    """A structural identity for memoising an instance: equal for actuals that mean the same
    thing, built from content -- never from `repr`, which is not a content address."""
    if isinstance(node, (float, Decimal)):
        return f"real({real_key(node)})"
    if node is None or isinstance(node, (bool, int, str)):
        return json.dumps(node)
    if isinstance(node, (bytes, bytearray)):
        return "x" + bytes(node).hex()
    if isinstance(node, ast.PreLowered):
        return f"pre({node.kind}:{node.key})"
    if isinstance(node, enum.Enum):
        return f"{type(node).__name__}.{node.name}"
    if isinstance(node, (tuple, list)):
        return "[" + ",".join(_key(item) for item in node) + "]"
    if isinstance(node, (set, frozenset)):
        return "{" + ",".join(sorted(_key(item) for item in node)) + "}"
    if isinstance(node, dict):
        items = sorted((_key(k), _key(v)) for k, v in node.items())
        return "{" + ",".join(f"{k}:{v}" for k, v in items) + "}"
    if dataclasses.is_dataclass(node) and not isinstance(node, type):
        inner = ",".join(
            f"{f.name}={_key(getattr(node, f.name))}" for f in dataclasses.fields(node) if f.compare
        )
        bound = getattr(node, "scope", None) or {}  # text means what the dummies it names stand for
        inner += "".join(f",{name}={bound[name].key}" for name in sorted(bound))
        return f"{type(node).__name__}({inner})"
    state = getattr(node, "__dict__", None)
    if state is not None:
        return f"{type(node).__name__}{_key(dict(state))}"
    slots = [s for klass in type(node).__mro__ for s in getattr(klass, "__slots__", ())]
    if slots:
        return (
            f"{type(node).__name__}{_key({s: getattr(node, s) for s in slots if hasattr(node, s)})}"
        )
    raise Asn1SemanticError(f"an actual of kind {type(node).__name__} has no structural identity")


def _digest(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def _used_as_class(body, dummy: str) -> bool:
    """Whether a template body uses `dummy` as an information object class (`dummy.&f`)."""
    if isinstance(body, ast.OpenTypeNode):
        return body.object_class == dummy or (
            body.table is not None and _used_as_class(body.table, dummy)
        )
    if isinstance(body, (tuple, list)):
        return any(_used_as_class(item, dummy) for item in body)
    if dataclasses.is_dataclass(body) and not isinstance(body, type):
        return any(_used_as_class(getattr(body, f.name), dummy) for f in dataclasses.fields(body))
    return False


def _substitute(node, bindings: dict):
    """Replace every dummy reference in `node` by what its binding denotes (X.683 §9.7).

    The walk is structural over the AST, which §9.8's NOTE asks for: the actual is re-lowered
    in its own right rather than having its spelling pasted in. It is also total over the
    places a dummy can stand -- a type, a value, a value set, a class, an object or object set
    -- including the actual parameters of a nested reference and the elements of an object
    set, so an instance is lowered with no dummy left in it and needs no help from the
    module's tables. Strings are names only in the positions handled here; a string field
    anywhere else is data and is never rewritten."""
    if isinstance(node, (str, ast.PreLowered)) or node is None:
        return node
    if isinstance(node, ast.TypeRef):
        binding = bindings.get(node.name) if node.module is None else None
        return node if binding is None else ast.DummyType(binding.as_type(node.name))
    if isinstance(node, ast.RefValue):
        binding = bindings.get(node.name)
        return node if binding is None else binding.as_value(node.name)
    if isinstance(node, ast.OidArc) and node.number is None:
        binding = bindings.get(node.name)
        return node if binding is None else ast.OidArc(None, binding.as_value(node.name))
    if isinstance(node, ast.ParameterizedRef):
        return replace(node, actuals=tuple(_substitute_actual(a, bindings) for a in node.actuals))
    if isinstance(node, (ast.FieldValue, ast.ObjectFieldRef)):  # `obj.&field` (X.681 15)
        binding = bindings.get(node.object)
        if binding is None:
            return node
        return replace(node, object=binding.as_name(node.object, (_OBJECT,)))
    if isinstance(node, ast.TableConstraintNode):
        object_set = node.object_set
        if object_set in bindings:
            object_set = bindings[object_set].as_name(object_set, (_OBJECT_SET,))
        spec = node.spec
        if spec is not None:
            spec = replace(
                spec, elements=tuple(_substitute_element(e, bindings) for e in spec.elements)
            )
        return replace(node, object_set=object_set, spec=spec)
    if isinstance(node, ast.OpenTypeNode):
        object_class = node.object_class
        if object_class is not None and object_class in bindings:
            object_class = bindings[object_class].as_name(object_class, (_CLASS,))
        table = _substitute(node.table, bindings)
        return replace(node, object_class=object_class, table=table)
    if isinstance(node, ast.Constrained):
        return replace(
            node,
            inner=_substitute(node.inner, bindings),
            constraints=tuple(_substitute_constraint(c, bindings) for c in node.constraints),
        )
    if isinstance(node, ast.ObjectSetAssignment):
        return replace(
            node, elements=tuple(_substitute_element(e, bindings) for e in node.elements)
        )
    if isinstance(node, ast.ObjectAssignment):
        return replace(node, settings=tuple(_substitute(f, bindings) for f in node.settings))
    if isinstance(node, ast.FieldSetting):
        return replace(node, value=_substitute(node.value, bindings))
    if isinstance(node, (tuple, list)):
        return type(node)(_substitute(item, bindings) for item in node)
    if dataclasses.is_dataclass(node) and not isinstance(node, type):
        changes = {}
        for f in dataclasses.fields(node):
            value = getattr(node, f.name)
            if isinstance(value, (tuple, list)) or (
                dataclasses.is_dataclass(value) and not isinstance(value, type)
            ):
                new = _substitute(value, bindings)
                if new is not value:
                    changes[f.name] = new
        return replace(node, **changes) if changes else node
    return node


def _names_a_value(name: str) -> bool:
    """Whether `name`, or `Module.name`, is a valuereference and no typereference (X.680 12.2, 12.4)."""
    return name.rpartition(".")[2][:1].islower()


def _reference(node: ast.TypeRef | ast.ParameterizedRef) -> str:
    """A reference as written: `Name`, or `Module.Name`."""
    return node.name if node.module is None else f"{node.module}.{node.name}"


def _spelled(reference: str | ast.TypeRef) -> str:
    """A reference as the parser keeps one inside a constraint, `Module . Name` for an external one."""
    if isinstance(reference, str):
        return reference
    return f"{reference.module} . {reference.name}" if reference.module else reference.name


def _substitute_actual(actual, bindings: dict):
    """An actual parameter of a NESTED reference: a dummy name is replaced by what it is bound
    to, so the nested instance's memo key names its meaning, not the enclosing spelling."""
    if isinstance(actual, ast.TypeRef) and actual.module is None:
        actual = actual.name
    if isinstance(actual, str):
        binding = bindings.get(actual)
        return actual if binding is None else binding.as_actual(actual)
    if isinstance(actual, ast.BracedActual):
        return _substitute_braced(actual, bindings)
    return _substitute(actual, bindings)


def _substitute_element(element, bindings: dict):
    """An element of an object set: a reference, a parameterized reference, an inline object."""
    if isinstance(element, str):
        binding = bindings.get(element)
        return element if binding is None else binding.as_name(element, (_OBJECT, _OBJECT_SET))
    if isinstance(element, tuple):  # an inline object: its settings may name dummies
        return tuple(_substitute(setting, bindings) for setting in element)
    return _substitute(element, bindings)


def _substitute_constraint(constraint, bindings: dict):
    """A subtype constraint: a value dummy (`SIZE (1..ub)`) becomes the value it is bound to,
    and a value-set dummy used as a contained subtype becomes that set's element."""
    if isinstance(constraint, (ast.ContentsConstraintNode, ast.UserDefinedConstraintNode)):
        return _substitute(constraint, bindings)
    if not isinstance(constraint, _constraints.Constraint):
        return constraint

    def value_of(reference, context):
        binding = bindings.get(reference.name)
        if binding is None:
            return reference  # a module value: resolved when the constraint is attached
        if binding.kind != _VALUE:
            raise Asn1SemanticError(
                f"dummy {reference.name} stands for a {binding.kind}, but the constraint "
                f"uses it as a value (X.683 9.6)"
            )
        return binding.actual.payload

    def subtype_of(reference, context):
        binding = bindings.get(reference.name)
        if binding is None or binding.kind == _TYPE:  # a type written in place may name dummies
            return _constraints.TypeReference(_substitute_text(reference.name, bindings))
        if binding.kind == _VALUE_SET:  # a contained subtype, so without its marker (§52.4)
            return _constraints.without_extension(binding.element)
        raise Asn1SemanticError(
            f"dummy {reference.name} stands for a {binding.kind}, but the constraint uses it "
            f"as a contained subtype (X.683 9.6)"
        )

    def unread(node):  # read once its type is known, and the dummies it names with it
        return replace(node, scope=_named_in(node.text, bindings))

    return _constraints.resolve_references(constraint, value_of, subtype_of, unread)


def _named_in(text: str, bindings: dict) -> dict | None:
    """The dummies that notation kept as its `text` names, each with what it stands for, or None. The
    others are no part of what the text means: a key that held them told a template's reference to
    itself from the instance it is, as soon as one of its actuals held such a text."""
    from .lexer import tokenize

    words = {t.text for t in tokenize(text, "<text>") if t.kind in ("identifier", "typereference")}
    return {name: bindings[name] for name in bindings if name in words} or None


def _substitute_braced(actual: ast.BracedActual, bindings: dict) -> ast.BracedActual:
    """A braced actual inside a template body, its dummies replaced (`_substitute_text`)."""
    text = _substitute_text(actual.raw, bindings)
    return actual if text == actual.raw else ast.BracedActual(text)


def _substitute_text(raw: str, bindings: dict) -> str:
    """A braced actual, or a type a constraint writes in place, is kept as tokens inside a
    template body, so a dummy it mentions is replaced token by token -- the whole token, never a
    substring -- by the NAME or literal value it is bound to. A dummy bound to a structured
    value or type has no such spelling, and is refused rather than spliced as text."""
    from .lexer import Token, tokenize
    from .parser import render_tokens

    tokens = tokenize(raw, "<actual>")
    if not any(t.text in bindings for t in tokens if t.kind in ("identifier", "typereference")):
        return raw
    out = []
    for tok in tokens:
        binding = bindings.get(tok.text) if tok.kind in ("identifier", "typereference") else None
        if binding is None:
            out.append(tok)
            continue
        if binding.kind in (_CLASS, _OBJECT, _OBJECT_SET) and isinstance(binding.actual, str):
            out.append(Token("typereference", binding.actual, tok.line, tok.column))
            continue
        if binding.kind == _TYPE and isinstance(binding.actual, ast.TypeRef):
            module, name = binding.actual.module, binding.actual.name
            out.append(Token("typereference", module or name, tok.line, tok.column))
            if module:
                out.append(Token("punct", ".", tok.line, tok.column))
                out.append(Token("typereference", name, tok.line, tok.column))
            continue
        if binding.kind == _TYPE and binding.actual == ast.Builtin(
            getattr(binding.actual, "name", "")
        ):
            out.append(Token("reserved", binding.actual.name, tok.line, tok.column))
            continue
        value = binding.actual.payload if binding.kind == _VALUE else None
        if isinstance(value, bool):
            out.append(Token("reserved", "TRUE" if value else "FALSE", tok.line, tok.column))
        elif isinstance(value, int):
            out.append(Token("number", str(value), tok.line, tok.column))
        elif isinstance(value, str):
            out.append(Token("cstring", value, tok.line, tok.column))
        else:
            raise Asn1SemanticError(
                f"{raw!a} names dummy {tok.text}, bound to a "
                f"{binding.kind} that has no single-token spelling; name it instead (X.683 9.7)"
            )
    return render_tokens(out)


def compile_module(
    text: str, source: str = "<asn1>", imports: dict[str, Module] | None = None
) -> LoweredModule:
    """Parse and lower one ASN.1 module in a single call."""
    from .parser import parse_module

    return lower(parse_module(text, source), imports)


__all__ = [
    "Asn1SemanticError",
    "Asn1SyntaxError",
    "LoweredModule",
    "Lowerer",
    "SiblingRefused",
    "UNIVERSAL_OF",
    "compile_module",
    "containment_graph",
    "lower",
    "lower_modules",
    "recursive_types",
    "sibling_lowerers",
]

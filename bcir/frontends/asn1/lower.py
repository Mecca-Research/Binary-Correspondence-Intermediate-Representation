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

import collections
import contextlib
import dataclasses
import enum
import functools
import hashlib
import itertools
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from decimal import Decimal
from typing import NamedTuple

from bcir.asn1 import constraints as _constraints
from bcir.asn1.arcs import arc_number, number_needed
from bcir.asn1.codec import NULL, Asn1Null, Oid, RelativeOid
from bcir.asn1.jer_instructions import CATEGORIES, Name, NameKeyword, Text
from bcir.asn1.pdv import associated_type, pdv_name
from bcir.asn1.schema import (
    Asn1Type,
    Choice,
    Component,
    DefaultToRead,
    IncompleteReference,
    Module,
    ObjectSetTable,
    OpenType,
    Primitive,
    Reference,
    Relation,
    Row,
    Sequence,
    SequenceOf,
    Set,
    SetOf,
    Way,
    additions_violation,
    anew,
    derived,
    flat_components,
    holds_default,
    instructed,
    resolve,
    settled_bits,
    subtype,
)
from bcir.asn1.tags import Asn1Error, TagClass, Universal
from bcir.asn1.tlv import encode_tlv
from bcir.asn1.values import (
    MAX_NAMED_BITS,
    TIME_TYPES,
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

from . import ast, printer
from .defined_syntax import grouped, violation
from .lexer import Asn1SyntaxError
from .parser import PREDEFINED_CLASS_DEFINITIONS, Parser, predefined_classes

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


class _NotAtHand(Asn1SemanticError):
    """A name IMPORTS takes from a module that is not there to read. What needs it is refused where
    something uses it, and otherwise passed over, as the import itself is (`Lowerer._hold_objects`)."""


#: Inside no body (`_Shared.inside`).
_NOWHERE: tuple[frozenset, int] = (frozenset(), 0)


class _Wait(Exception):
    """What is being read needs what `unit` is, which is still being read itself. It is no refusal, and no error
    of the schema's, so all pass it on: to the innermost of what is being read that can wait, a type, a constraint, a
    DEFAULT or a check, which is read again later; or, where nothing on the way can, to `unit` itself,
    which is then defined in terms of itself and refused in the words of its last need, `problem`."""

    def __init__(self, unit: _Unit, problem: str):
        super().__init__(problem)
        self.unit = unit
        self.problem = problem


class _Count:
    """What is counted while something is read (`Lowerer._spend`): for good if that is read to its end, and not if it has
    to wait, since it is then read again. What is kept counts for itself, and what is `part_of` something else with
    that, whenever it is read. What is only looked at, and is read `again` as what it is, counts then. So a module
    counts the same in every order of its assignments, and what is counted of it is never more than it is in the end."""

    def __init__(self, part_of: _Count | None = None, again: bool = False):
        self.part_of, self.again, self.amounts = part_of, again, collections.Counter()
        #: Whether what is counted was read; None while it is being read.
        self.kept: bool | None = None

    def add(self, whose: Lowerer, amount: int) -> int:
        """`amount` more of what `whose`'s definitions stand for, and how much that is now: of all that was read, or of what
        is only looked at."""
        count = self
        while count.kept and count.part_of is not None:
            count = count.part_of
        if count.kept is not False:
            count.amounts[whose] += amount
            if count.again:
                return count.amounts[whose]
            whose.size += amount
        return whose.size

    def counts(self) -> bool:
        """Whether what is counted is there: neither it nor what it is a part of was given up to be read again."""
        count = self
        while count is not None and count.kept is not False:
            count = count.part_of
        return count is None

    def end(self, kept: bool) -> None:
        self.kept = kept and not self.again
        if not self.again and (not kept or self.part_of is not None):
            for whose, amount in self.amounts.items():
                whose.size -= amount
                if kept:
                    self.part_of.add(whose, amount)


@dataclass(eq=False)
class _Unit:
    """Something that is read once: a type of its own, what a constraint makes of a type, a DEFAULT, a value, a
    check. What needs one that is still being read is read again after it (`_Wait`), so a module is legal, and says
    what it says, whatever the order of its assignments: X.680 3.8.61 lets one definition lead back to
    itself, and only what cannot be known without itself is refused, whichever part of it is read first."""

    #: What a type is called in the containment cycles it closes (`Lowerer._forward`).
    name: str
    #: What reads it, where it is not `done`.
    read: object = None
    #: The bodies it is read inside, and how many instances led to it (`_Shared.inside`).
    inside: tuple = _NOWHERE
    busy: bool = False
    done: bool = False
    #: The unit it had to wait for when it was last tried, one around it, and the words for what it needed it for.
    needs: tuple[_Unit, str] | None = None
    #: Why there is no such thing, once it is refused, laid to its module. What was finished before that may
    #: hold a reference to it, and what follows that reference is refused for this, and for nothing of its own.
    refusal: Exception | None = None
    #: What a value and a DEFAULT are. A type is kept by its name, or by its key.
    made: object = None
    #: The module it is part of, by a lowerer of it: what is wrong with it is that one's refusal. What has no name of its
    #: own there is part of what it is first read for (`_Shared.whose`).
    whose: Lowerer | None = None
    #: What counts it, where it is kept by no name or key: as a part of what it is first read for.
    part_of: _Count | None = None

    def held_up(self, problem: str = "") -> _Wait | None:
        """That what needs this one now has to wait, and for which: itself while it is being read, or what
        that waits for, whose words are then the ones that count; None where it can be read. One that was
        refused stays so: what it needs is the same whatever else is read."""
        if self.refusal is not None:
            raise self.refusal
        unit = self
        while not unit.done:
            if unit.busy:
                return _Wait(unit, problem)
            if unit.needs is None:
                return None
            unit, problem = unit.needs
        return None


@dataclass(eq=False)
class _Narrowing(_Unit):
    """What a constraint makes of a type (`Lowerer._once_built`)."""

    #: The type it is on, or a reference to that.
    of: Asn1Type | None = None


class _EmptyColumn(Asn1SemanticError):
    """Information from objects none of which has the field it is taken from (X.681 15.13): refused, but
    where it is all there is of the setting of a field that may be left out (`_left_out`)."""


class _Forward(Reference):
    """A forward reference to a type still being built (a recursive definition).

    It is the one placeholder every encoding rule follows (`bcir.asn1.schema.Reference`),
    and it also names the lowerer building its target. A tag over the reference has to be
    decided before that target exists (X.680 §31.2.7: EXPLICIT over a CHOICE or an open
    type), and only that lowerer can read the definition it is building
    (`Lowerer._forward_choice_or_open`): `definition`, where no name of the module says it.
    What the target waits for may be there by the time something asks for it, so it is read
    then (`settle`). The links are dropped once the module is complete."""

    def __init__(
        self,
        target_name: str,
        registry: dict,
        name: str,
        cycle,
        lowerer,
        tags=(),
        definition=None,
        unit: _Unit | None = None,
    ):
        super().__init__(target_name, registry, name, cycle, tags)
        self.lowerer = lowerer
        self.definition = definition
        #: The reading of its target.
        self.unit = unit

    def settle(self) -> None:
        """Have the target read, if it is not and no longer has to wait."""
        unit = self.unit
        if unit is None or unit.done or unit.refusal is not None or unit.held_up() is not None:
            return
        with contextlib.suppress(_Wait):
            unit.read()

    def ready(self) -> bool:
        self.settle()
        return super().ready()

    def resolved(self) -> Asn1Type:
        self.settle()
        if self.unit is not None and self.unit.refusal is not None and not super().ready():
            raise self.unit.refusal
        return super().resolved()

    def defined(self) -> Asn1Type:
        """Of a type under a constraint that is still to be read, the type constrained: a constraint leaves
        its tags, and what a value of it is written as, what they are."""
        if isinstance(self.unit, _Narrowing) and not super().ready():
            return self.unit.of
        return self.resolved()


class _DefaultToRead(DefaultToRead):
    """A DEFAULT whose value needs what is still being read (`Lowerer._default`)."""

    def __init__(self, lowerer: Lowerer, unit: _Unit, problem: str):
        super().__init__()
        self.lowerer = lowerer
        self.unit = unit
        self.problem = problem

    def value(self):
        return self.lowerer._asked(self.unit, self.problem).made


@dataclass(eq=False)
class _Class:
    """An information object class (X.681 9). A name for a class is that class (8.2), under the name."""

    name: str
    #: Its fields by name, in the order written.
    fields: dict
    #: Its WITH SYNTAX, `defined_syntax.grouped`.
    syntax: list
    #: The lowerer of the module that defines it, whose names its fields' types and defaults use (X.680
    #: 14.4): S1AP's `&id ProtocolIE-ID` is written in S1AP-Containers, which imports ProtocolIE-ID; a
    #: module that only imports the class need not import the field's type, and may not see it.
    home: "Lowerer"
    #: Which definition it is, `Module{oid}.NAME`; the name alone of one of X.681's own; and with what
    #: its actuals are, after a `#`, for an instance of a parameterized one.
    identity: str
    #: Whose refusal it is where what it gives a field is wrong (`_Shared.whose`): its module's, or an instance's of
    #: the one that it was made for.
    whose: "Lowerer"
    #: The types of its fixed-type value and value set fields, by the names `_fixed_type` gives them,
    #: and the reading of each.
    types: dict = field(default_factory=dict)
    units: dict = field(default_factory=dict)

    @property
    def defined(self) -> str:
        """The name its definition has."""
        return self.identity.rpartition(".")[2].partition("#")[0]

    @functools.cached_property
    def unique(self) -> tuple[str, ...]:
        """The names of its identifier fields (X.681 9.9)."""
        return tuple(f.name for f in self.fields.values() if f.unique)


@dataclass(eq=False)
class _Object:
    """An information object (X.681 11): what it has in each field of its class.

    A value, a value set, an object and an object set are read when the object is. A type is read when
    something needs it, for good once the module's own types are all built (`Lowerer._finish`), and
    so is a value whose type is one: a message's object holds the message, whose parameters are an open
    type over the object set that object is in, and reading it at once left either the type or the
    table without the other."""

    cls: _Class
    name: str
    #: Whose refusal it is where a setting of its own is wrong, as `_Class.whose` is of a DEFAULT.
    whose: "Lowerer"
    #: Each field with a setting, a DEFAULT's among them (9.6), in the class's order: as written, and
    #: the lowerer that reads it.
    settings: dict = field(default_factory=dict)
    #: What those are: a type, a value, a value set as its constraint, an `_Object` or an `_Objects`.
    cells: dict = field(default_factory=dict)
    #: The types, values and value sets of `cells`: the object's row of an associated table (13.4 a).
    row: Row = field(default_factory=Row)
    #: The name of each type of the row, for a reference to it.
    called: dict = field(default_factory=dict)
    #: Its content, by which one object is told from another (X.680 50 over X.681 12.3).
    key: str = ""
    completed: bool = False

    def told_of(self, f: ast.ClassField) -> "Lowerer":
        """Whose refusal it is where what it has in `f` is wrong."""
        return self.cls.whose if self.settings[f.name][0] is f.default else self.whose


@dataclass(eq=False)
class _Objects:
    """An information object set (X.681 12), or the objects a field gives (15)."""

    cls: _Class
    name: str
    objects: tuple
    extensible: bool
    #: Its associated table (13), once a table constraint names it.
    table: ObjectSetTable | None = None
    completed: bool = False

    @functools.cached_property
    def key(self) -> str:
        marker = "+" if self.extensible else ""
        return _digest(
            self.cls.identity + marker + ",".join(sorted(obj.key for obj in self.objects))
        )


@dataclass(eq=False)
class _Column:
    """What a reference to a field of an object or an object set names (X.681 15.2): the cells that
    `objects`, of the class `cls`, have in `field`."""

    cls: _Class
    field: ast.ClassField
    objects: list
    #: Whether the first part of the notation is an object, not an object set (15.4).
    single: bool
    #: Whether there may be other objects, an extensible set's.
    extensible: bool
    text: str

    @property
    def means(self) -> str | None:
        """X.681 15.5's Table 1: which of the five things it is, None for what it does not permit."""
        kind = self.field.kind
        if self.field.type_field is not None:
            return "a value" if self.single and kind == "value" else None
        return _FROM_AN_OBJECT[kind] if self.single else _FROM_A_SET[kind]

    def empty(self, label: str) -> _EmptyColumn:
        """The refusal where not one of the objects has the field (X.681 15.13)."""
        return _EmptyColumn(
            f"{label}: {self.text}: no object has a {self.field.name} there (X.681 15.13)"
        )


#: X.681 Table 1's third column for each kind of field, of an object and of an object set.
_FROM_AN_OBJECT = {
    "value": "a value",
    "value-set": "a value set",
    "type": "a type",
    "object": "an object",
    "object-set": "an object set",
}
_FROM_A_SET = {
    "value": "a value set",
    "value-set": "a value set",
    "type": None,
    "object": "an object set",
    "object-set": "an object set",
}


class _Shared:
    """What the lowerers of modules lowered together have in common: those of the modules, and one of
    each imported module whose templates or objects they use. A table of one may hold types of
    another, so what waits for the types to be built waits here."""

    def __init__(self):
        #: The tables with columns of linked objects (X.681 13.4 b), by the set's content and the columns.
        self.wide: dict[tuple, ObjectSetTable] = {}
        #: How a type is written (`_notation`), by the identity of its node, which is kept with it.
        self.names: dict[int, tuple[tuple, object]] = {}
        #: What an object has in a field that is a type, or has its type in another field, by the field and what the object
        #: is: the reading of it, and what that made, by its name. All objects that say the same have the one of the first.
        self.fields: dict[str, tuple[_Unit, dict]] = {}
        #: Whose refusal it would be were something wrong with what is being read: the lowerer of the module that it is
        #: part of. An instance of a parameterized assignment, a constraint, a check or whatever else is written in place is
        #: part of what it is read for, whichever module's lowerer reads it.
        self.whose: Lowerer | None = None
        #: What is to be done once the types are built, after whose it is. It stays here until it is done,
        #: so what a refused module leaves is there for the module it belongs to.
        self.later: collections.deque = collections.deque()
        #: What is checked once all that is being read is there, each after whose it is (`Lowerer._finish`): every recursive
        #: reference made; the tags decided over a reference before its type was built, with the decision;
        #: the SEQUENCEs, SETs and CHOICEs whose distinct tags waited for a type still being built; and the two types of
        #: which one was named where the other was asked for, with the refusal and the clause where they are not alike.
        self.forwards: list[tuple[Lowerer, _Forward]] = []
        self.decided_early: list[tuple[Lowerer, tuple[_Forward, bool]]] = []
        self.deferred_tags: list[tuple[Lowerer, Sequence | Set | Choice]] = []
        self.to_be_alike: list[tuple[Lowerer, tuple[Asn1Type, Asn1Type, str, str]]] = []
        self.definitions = _Definitions()
        #: The inner type constraints that are being completed, from the outermost to the innermost.
        self.completing: list = []
        #: The rows whose types were read since `_cut_cycles` last saw them, and what each is called. Those that it saw,
        #: which keep all that they lead to; and which strongly connected component each thing of that is in, by its identity.
        self.rows: list[tuple[dict, dict]] = []
        self.rows_seen: list[dict] = []
        self.components: dict[int, int] = {}
        #: The bodies being read in place of a reference to each, since the last type with a name of its own
        #: was entered: what a COMPONENTS OF includes, and what a selection takes, as its lowerer's identity
        #: and its own; and how many instances of parameterized types led to the last. One inside itself
        #: has no end: `S ::= SEQUENCE { c SEQUENCE { COMPONENTS OF S } }`.
        self.inside: tuple[frozenset, int] = _NOWHERE
        #: What counts what is being read; and what was counted of which there may be more, after whose it is, with how much
        #: it was then and what counted it: a constraint with an inner type constraint, and a tagged reference.
        self.count = _Count()
        self.weighed: list[tuple[Lowerer, object, int, _Count]] = []
        #: The classes that are known to have a finite object (`_hold_finite`), by their identity; and what is known to hold
        #: no open type of a class's field (`_has_field_type`), by the identity of each, which is kept.
        self.finite: set[str] = set()
        self.without_fields: dict[int, object] = {}


class _Level(NamedTuple):
    """One of the types around the one being built, as they are written: a SEQUENCE, SET, CHOICE, SEQUENCE OF
    or SET OF, which is a level of X.682 10.10. `items` are the components or alternatives by their names, with
    those that COMPONENTS OF brought in, and none in a list; `name` is the one on the way down to that type,
    None in a list; and `outer` is what is around this one."""

    node: object
    label: str
    items: dict[str, ast.ComponentNode]
    name: str | None
    outer: _Level | None


class _Body(NamedTuple):
    """The type some notation denotes as it is written, with the lowerer that reads what is in it, a name for
    it, how many instances of parameterized types led to it, and what is around it (`_Level`)."""

    node: object
    owner: Lowerer
    name: str
    instances: int
    around: _Level | None = None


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
    imports: Mapping = field(default_factory=dict)
    #: How many types, values and elements of constraints its definitions stand for (`_MAX_EXPANSION`).
    size: int = 0
    #: What its text says of names, for the modules that import from it.
    index: "_Index | None" = field(default=None, repr=False, compare=False)
    #: How each type that it assigns is written (`Component.notation`).
    notations: dict[str, tuple] = field(default_factory=dict, repr=False, compare=False)
    #: What its IMPORTS identifies a module by where a value reference is in that: the `ast.SymbolsFromModule`, and
    #: the arcs.
    identified: tuple[tuple, ...] = field(default=(), repr=False, compare=False)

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
    def __init__(
        self,
        node: ast.ModuleNode,
        imports: Mapping | None = None,
        shared: _Shared | None = None,
        index: "_Index | None" = None,
    ):
        self._shared = shared or _Shared()
        #: Which of the modules lowered together this is, as `SiblingRefused` names it, and the lowerer
        #: of the one this works for: itself, or for a module read for its templates the one that reads it.
        self.key: str | None = None
        self.lowered_for: Lowerer = self
        #: What of the module has been read so far, counted (`_spend`).
        self.size = 0
        #: The module as a key names it, with its identifier if it has one: two can have one name.
        arcs = " ".join(map(str, identifier(node.oid) or ()))
        self._called = f"{node.name}{{{arcs}}}" if arcs else node.name
        self._enter(index or _Index(node))
        self.imported = {} if imports is None else imports
        self.types: dict[str, Asn1Type] = {}
        self.assigned_tags: dict[str, tuple] = {}
        #: What names of this module denote, once read: its own, those it imports, and the ones
        #: `_synthetic` makes for what is written in place.
        self._read_classes: dict[str, _Class] = {}
        #: Whether a name is a class's, or leads away, as far as `_known_as` has been asked; and whether a parameterized
        #: assignment's is that of classes, as far as `_makes_a_class` has.
        self._class_names: dict[str, bool | str | None] = {}
        self._class_templates: dict[str, bool] = {}
        self._read_objects: dict[str, _Object] = {}
        self._read_sets: dict[str, _Objects] = {}
        #: The reading of each object and object set of the module, and of each instance of one, by that name.
        self._object_units: dict[str, _Unit] = {}
        #: The reading of each value, a value assignment's by its name and an instance's by its structural key:
        #: its type and it. And the types, with the reading of each: one of its own, that a value may lead back to.
        self._value_units: dict[str, _Unit] = {}
        self._governors: dict[str, Asn1Type] = {}
        self._governor_units: dict[str, _Unit] = {}
        #: Instances of parameterized types, by their structural key (X.683 §9.7). The key
        #: is built from actuals in which every enclosing dummy has already been replaced,
        #: so it names what the instance MEANS; nothing is ever installed in the module's
        #: own tables under a dummy's name, which is what made the old memo capture names.
        self._instances: dict[str, Asn1Type] = {}
        self._instance_units: dict[str, _Unit] = {}
        #: The substituted body of each instance being built, by key: what a tag over a
        #: recursive reference to that instance is decided from (§31.2.7).
        self._instance_bodies: dict[str, object] = {}
        #: The components of each structure an at-notation has led into, or its alternatives, by their
        #: names, and by the identity of its notation, which is kept (`_items_of`).
        self._read_items: dict[int, tuple] = {}
        self._ends: dict[tuple[int, bool], tuple] = {}
        #: What each reference with actual parameters read here is an instance of, by the reference
        #: itself, which is kept: known before the types of its actuals are built, which may lead back to it.
        self._known_instances: dict[int, tuple] = {}
        #: The same by what a reference says, and each type that is an actual for a template of another module, by its key:
        #: what is written twice is read once, so it is no matter which of the two is read first.
        self._written_instances: dict[str, tuple] = {}
        self._type_actuals: dict[str, ast.PreLowered] = {}
        #: Each JER encoding instruction of the module's text that was read, by its notation, which is kept; what the
        #: control section gives the types that a target stands for (`_given`); and the types imported, by the module
        #: and the type, each as it is with what the section gives those.
        self._instructions: dict[int, tuple] = {}
        self._targeted: dict[tuple[str | None, bool], dict] = {}
        self._imported_as: dict[tuple[str, int], tuple] = {}
        #: Lowerers of modules lowered already, by the identity of each, for what is read of them for this one (`_child`).
        self._children: dict[int, Lowerer] = {}
        #: The reading of each type of the module, by its name.
        self._type_units: dict[str, _Unit] = {}
        #: The types and instances being built, in the order their definitions were entered: the path a
        #: recursive reference's containment cycle is read from.
        self._building: list[_Unit] = []
        #: Whether `read` is done.
        self._read = False

    def _enter(self, index: "_Index") -> None:
        """The module this lowerer reads, by what its text says of names, and its assignments by kind and name."""
        self.index, self.node = index, index.node
        self.assignments = index.types
        self.classes, self.objects = index.classes, index.objects
        self.object_sets, self.parameterized = index.object_sets, index.parameterized
        #: Whether the module has a JER encoding control section, and whether that gives ALL of its types something.
        self._gives = bool(self.node.instructions)
        self._gives_all = any("ALL" in item.targets for item in self.node.instructions)
        #: Which of them lead back to themselves, and what needs which (`_hold_template`), once asked for.
        self._template_cycles: dict[str, tuple[str, ...]] | None = None
        self._endless_templates: frozenset[str] | None = None
        self._circular_governors: frozenset[tuple[str, str]] | None = None

    # --- names in capitals (X.680 12.2, X.681 7.1) ----------------------------------------------

    def settle(self) -> None:
        """Settle what the parser had to take by its spelling. A class's name has no lower-case letter
        (X.681 7.1) and a type's may have none (X.680 12.2), so `x SEQ ::= {a 1}`, `Few SEQ ::= {x | y}`,
        `&v SEQ` and `TMSI ::= IMSI` are of a class or of a type by what SEQ and IMSI turn out to be, further
        on in the module or in another. To be asked once the modules it imports from are known, and
        before anything of it is read."""
        assignments = [self._settled_as(made) for made in self.node.assignments]
        if any(new is not old for new, old in zip(assignments, self.node.assignments)):
            self._enter(_Index(replace(self.node, assignments=assignments)))

    def _settled_as(self, made, dummies: tuple[str, ...] = ()):
        """The assignment `made`, or the one of another kind its text is; `dummies` are what names in it
        denote before anything else has them (X.683 8.4)."""
        if isinstance(made, ast.ParameterizedAssignment):
            body = self._settled_as(made.body, made.params)
            return made if body is made.body else replace(made, body=body)

        def of(name: str | None) -> bool | None:
            return None if name is None or name in dummies else self._is_class(name)

        if isinstance(made, ast.TypeAssignment):
            if isinstance(made.type, ast.ParameterizedRef):  # of a class's template (X.683 9.2)
                a_class = self._makes_a_class(made.type)
                return ast.ClassAssignment(made.name, alias=made.type) if a_class else made
            named = _reference(made.type) if isinstance(made.type, ast.TypeRef) else None
            a_class = of(named)
            if a_class is None and named not in (None, *dummies) and not _has_lower(made.name):
                a_class = self._leads_away(named)  # for all that anything at hand says
            return ast.ClassAssignment(made.name, alias=named) if a_class else made
        if isinstance(made, ast.ClassAssignment):
            if isinstance(made.alias, str) and of(made.alias) is False:
                return ast.TypeAssignment(made.name, ast.type_called(made.alias))
            fields = tuple(f if of(f.governor) is not False else _of_a_type(f) for f in made.fields)
            return made if fields == made.fields else replace(made, fields=fields)
        if isinstance(made, (ast.ObjectAssignment, ast.ObjectSetAssignment)):
            if of(made.object_class) is False:
                return _made_of_a_type(made)
        return made

    def _makes_a_class(self, ref: ast.ParameterizedRef) -> bool:
        """Whether the parameterized assignment `ref` names defines a class, or names one that does. It is asked once of
        each on the way."""
        at, through, says = self, [], False
        while _reference(ref) not in at._class_templates:
            name = _reference(ref)
            at._class_templates[name] = False
            through.append((at, name))
            found = None
            with contextlib.suppress(Asn1SemanticError):  # a name of two things, as in `_is_class`
                found = at._parameterized(name)
            if found is None:
                break
            template, at = found
            if isinstance(template.body, ast.ClassAssignment):
                says = True
                break
            ref = getattr(template.body, "type", None)
            if isinstance(ref, ast.TypeRef) and _reference(ref) not in template.params:
                says = at._is_class(_reference(ref)) is True
                break
            if not isinstance(ref, ast.ParameterizedRef):
                break
        else:
            says = at._class_templates[_reference(ref)]
        for each, name in through:
            each._class_templates[name] = says
        return says

    def _is_class(self, name: str) -> bool | None:
        """Whether `name` denotes a class here, or a type; None where nothing at hand says."""
        says = self._known_as(name)
        return says if isinstance(says, bool) else None

    def _leads_away(self, name: str) -> str | None:
        """The name in capitals that is one of a module that is not at hand (`_absent`), if `name` is that, or is
        another one for it: whether of a class or of a type nothing at hand says. None for any other name."""
        says = self._known_as(name)
        return says if isinstance(says, str) else None

    def _known_as(self, name: str) -> bool | str | None:
        """What `_is_class` or `_leads_away` says of `name`; None of one that is nothing, or only another name for
        itself. It is asked once of each name on the way."""
        at, through, says = self, [], None
        while name not in at._class_names:
            at._class_names[name] = None
            through.append((at, name))
            made, owner = at.classes.get(name) or at.assignments.get(name), at
            if made is None:
                with contextlib.suppress(
                    Asn1SemanticError
                ):  # a name of two things, which its use refuses
                    found = at._elsewhere(name, (ast.ClassAssignment, ast.TypeAssignment))
                    made, owner = found or (None, at)
            if made is None:
                says = True if name in PREDEFINED_CLASS_DEFINITIONS else None
                spelled = not _has_lower(name.rpartition(".")[2])  # as a class's, or a type's
                if says is None and spelled and at._absent(name) is not None:
                    says = name
                break
            a_class = isinstance(made, ast.ClassAssignment)
            if isinstance(made, ast.TypeAssignment):
                made = made.type
            another = made.alias if a_class else None
            if isinstance(made, ast.TypeRef):
                another = _reference(made)
            elif isinstance(made, ast.ParameterizedRef):
                a_class = owner._makes_a_class(made)
            if not isinstance(another, str) or _has_lower(another.rpartition(".")[2]):
                says = a_class
                break
            at, name = owner, another
        else:
            says = at._class_names[name]
        for each, name in through:
            each._class_names[name] = says
        return says

    # --- entry point ------------------------------------------------------------------

    def read(self) -> None:
        """Read what the module says of types, for `run`. Modules that are lowered together are all read before the
        first of them is run: that passes over what is not at hand and no type of any of them uses."""
        if self._read:
            return
        with self._lowering():
            for name in self.node.exports or ():
                made = len(self.index.listed(name)) + (self.index.assigned(name) is not None)
                if made != 1:
                    raise Asn1SemanticError(
                        f"module {self.node.name}: EXPORTS lists {name!a}, which the module "
                        f"{'assigns or imports more than once' if made else 'neither assigns nor imports'} "
                        f"(X.680 13.13 a)"
                    )
            self._hold_symbols()
            for template in self.parameterized.values():
                self._hold_template(template)
            for name in self.assignments:
                self._type_by_name(name)
            self._finish()
        self._read = True

    def run(self) -> LoweredModule:
        """The module lowered."""
        self.read()
        with self._lowering():
            # What no type uses is held to its own rules too: instructions, values, and classes with their objects.
            for item in self.node.instructions:
                self._instruction(item.instruction, targeted=True)
            for assignment in self.node.value_assignments().values():
                with contextlib.suppress(_NotAtHand):
                    self._assigned_value(assignment)
            self._hold_objects()
            self._finish(passing=True)
            label = f"module {self.node.name}"
            oid = self._oid(self.node.oid, label, definitive=True) if self.node.oid else ()
            identified = self._identified(oid, label)
            notations = {name: self._notation(self.assignments[name], name) for name in self.types}
        return LoweredModule(
            Module(self.node.name, oid, dict(self.types)),
            self.node.tag_default,
            self.node,
            dict(self.assigned_tags),
            self.imported,
            self.size,
            self.index,
            notations,
            identified,
        )

    def _identified(self, own: tuple[int, ...], label: str) -> tuple[tuple, ...]:
        """What the IMPORTS of the module, whose own object identifier is `own`, identifies each of the others by is
        a value of that type (X.680 13.9), and none of them is another's or `own` (13.16 e). Those with a value
        reference in them are returned, each with its arcs (`Links.hold`). One whose value is of a module that is
        not at hand is passed over."""
        held, out = {own: f"{self.node.name} itself"} if own else {}, []
        seen: set[str] = set()
        for item in self.node.imports:
            where, references = f"{label}: IMPORTS from {item.module}", _references(item)
            self._hold_apart(references, seen, where)
            try:
                if item.oid is not None:
                    arcs = self._oid(item.oid, where)
                elif item.defined_value is not None:
                    value = item.defined_value
                    value = ast.RefValue(value) if isinstance(value, str) else value
                    arcs = tuple(self.value(value, _AN_OBJECT_IDENTIFIER, where))
                else:
                    continue
            except _NotAtHand:
                continue
            if arcs in held:
                raise Asn1SemanticError(
                    f"{where}: its object identifier is that of {held[arcs]} (X.680 13.16 e)"
                )
            held[arcs] = item.module
            if references:
                out.append((item, arcs))
        return tuple(out)

    def _hold_apart(self, names: list[str], seen: set[str], where: str) -> None:
        """X.680 13.9 a, b: each of the value references `names`, which are in what IMPORTS identifies a module by,
        is of a value that the module assigns, with such references alone in it, or of one that it takes from a
        module which it identifies without any. Those that were `seen` are so."""
        names = list(names)
        while names:
            name = names.pop()
            if name in seen:
                continue
            seen.add(name)
            made = self.index.assigned(name)
            if made is not None:
                dummies = getattr(made, "params", ())
                within = _references(getattr(getattr(made, "body", made), "value", None))
                names += [name for name in within if name not in dummies]
                continue
            module, dot, _ = name.rpartition(".")
            for other in [module] if dot else self.index.listed(name):
                if other in self.index.by_reference:
                    raise Asn1SemanticError(
                        f"{where}: {name!a} is from {other}, which a value reference identifies itself (X.680 13.9 b)"
                    )

    @contextlib.contextmanager
    def _lowering(self):
        """While this module is lowered for itself. What is wrong in it may be come upon in reading one that it
        imports from, and is its own refusal still."""
        try:
            with self._asking(self):
                yield
        except SiblingRefused as exc:
            if exc.key != self.key:
                raise
            raise exc.cause from None

    def _hold_symbols(self) -> None:
        """X.683 9.1: what EXPORTS or IMPORTS writes `Name {}` is what a parameterized assignment
        defines, where the module that makes it is at hand."""
        listed = [("EXPORTS", name, self._any(name)) for name in self.node.exported_templates]
        for item in self.node.imports:
            for name in item.templates:
                listed.append(("IMPORTS", name, self._offered(item.module, name, object)))
        for clause, name, found in listed:
            if found is not None and not isinstance(found[0], ast.ParameterizedAssignment):
                raise Asn1SemanticError(
                    f"module {self.node.name}: {clause} lists {name} {{}}, which is no parameterized "
                    f"assignment (X.683 9.1)"
                )

    def _any(self, name: str):
        """The assignment `name` denotes here, whatever its kind, with its module's lowerer."""
        made = self.index.assigned(name)
        return (made, self) if made is not None else self._elsewhere(name, object)

    def _finish(self, passing: bool = False) -> None:
        """What waited for all that is being read to be there: the associated tables that types hold, whose own
        types may be any of a module's (`_use`), and then each check, before the next over all that was made
        since the last time, by whichever lowerer: one module's instance of another's template (§9.8) is made by that
        other's, which may have been run. Each is the refusal of the module that it was made for. `passing`,
        over what is not at hand, which no type uses (`run`):

          * every recursive reference names a type: `A ::= B` with `B ::= A` passes through
            no constructor, so it names no type at all and has no value to encode;
          * a tag decided over a reference before its type existed agrees with the type built
            (§31.2.7), so a definition the syntax was misread from is refused, never encoded;
          * the distinct tags of every SEQUENCE, SET and CHOICE that holds one still being built
            when it was (X.680 §25.6, §27.3, §29.3);
          * of a value named, or a type contained, where a value of another type is asked for, that the two are of
            identical definitions (§C.3): what is in them may be anything that is read.

        What was counted while something in it waited is counted again, now that it is there."""
        self._complete_tables(passing)
        shared, there, known = self._shared, [], {}
        absent = (_NotAtHand,) if passing else ()
        for whose, forward in shared.forwards:
            with contextlib.suppress(*absent), self._asking(whose):
                try:
                    resolve(forward)
                except Asn1Error:
                    raise Asn1SemanticError(_only_itself(whose.node.name, forward)) from None
                there.append(forward)
        for whose, held, weight, count in shared.weighed:
            if count.counts():
                with contextlib.suppress(*absent), self._asking(whose):
                    tagged = isinstance(held, Reference)
                    there_now = _tags_of(_leads(held)) if tagged else _weight(held, known)
                    self._spend(there_now - weight)
        for whose, (reference, decided) in shared.decided_early:
            with contextlib.suppress(*absent), self._asking(whose):
                if _refusing(lambda at=reference: _needs_explicit_tag(at)) != decided:
                    raise Asn1SemanticError(
                        f"module {whose.node.name}: a tag over {reference.name} was decided "
                        f"{'EXPLICIT' if decided else 'IMPLICIT'} before {reference.name} was "
                        f"built, and the type built disagrees (X.680 31.2.7); tag the reference "
                        f"EXPLICITly"
                    )
        for whose, kind in shared.deferred_tags:
            with contextlib.suppress(*absent), self._asking(whose):
                try:
                    kind.check_tags()
                except Asn1Error as exc:
                    raise Asn1SemanticError(f"module {whose.node.name}: {exc}") from None
                if isinstance(kind, Choice):
                    kind.tags_checked = True
        for whose, (one, other, said, clause) in shared.to_be_alike:
            with contextlib.suppress(*absent), self._asking(whose):
                way = shared.definitions.apart(one, other)
                if way is not None:
                    raise Asn1SemanticError(_two_definitions(said, way, clause))
        for forward in there:  # the schema keeps no lowerer alive
            forward.lowerer = forward.definition = forward.unit = None
        shared.forwards, shared.decided_early, shared.deferred_tags = [], [], []
        shared.to_be_alike, shared.weighed = [], []

    def _later(self, what) -> None:
        """Have `what()` done once the types being built are (`_complete_tables`)."""
        self._shared.later.append((self._shared.whose, what))

    @contextlib.contextmanager
    def _doing(self, unit: _Unit):
        """While `unit` is read."""
        shared = self._shared
        outer, shared.inside = shared.inside, unit.inside
        unit.whose = (unit.whose or shared.whose).lowered_for
        unit.busy, unit.needs, unit.refusal = True, None, None
        try:
            with self._counted(unit.part_of), self._asking(unit.whose), anew():
                try:
                    yield
                except _Wait as waiting:
                    if waiting.unit is unit:  # it needs itself
                        raise Asn1SemanticError(waiting.problem) from None
                    unit.needs = waiting.unit, waiting.problem
                    raise
            unit.done = True
        except (Asn1SemanticError, Asn1SyntaxError) as exc:
            laid = isinstance(exc, (SiblingRefused, _NotAtHand))
            unit.refusal = exc if laid else SiblingRefused(unit.whose, exc)
            raise
        finally:
            unit.busy, shared.inside = False, outer

    def _spend(self, amount: int) -> None:
        """Count `amount` more types, values and elements of constraints for the module whose they are."""
        whose = self._shared.whose or self
        if self._shared.count.add(whose, amount) > _MAX_EXPANSION:
            raise Asn1SemanticError(
                f"module {whose.node.name}: its definitions stand for more than {_MAX_EXPANSION} types, "
                f"values and elements of constraints"
            )

    @contextlib.contextmanager
    def _counted(self, part_of: _Count | None = None, again: bool = False):
        """While something is read that is kept once it is read, or is `part_of` something else, or is only looked at and
        is read `again` as what it is."""
        shared, count = self._shared, _Count(part_of, again)
        outer, shared.count, kept = shared.count, count, True
        try:
            yield
        except _Wait:
            kept = False  # and nothing else is read again: not what is refused, passed over or left out
            raise
        finally:
            count.end(kept)
            shared.count = outer

    def _weigh(self, held) -> None:
        """Count the elements of a constraint, each as often as it is part of it, or the tags of a type: what is there
        now, and the rest in the end (`_finish`)."""
        shared, known = self._shared, {}
        weight = _tags_of((held,)) if isinstance(held, Asn1Type) else _weight(held, known)
        self._spend(weight)
        if known or isinstance(held, Reference):  # with an inner type constraint, or a type to come
            shared.weighed.append((shared.whose or self, held, weight, shared.count))

    def _asked(self, unit: _Unit, problem: str) -> _Unit:
        """`unit`, no type, once it is read, which is now if it is not and need not wait. If what asks is on the way
        of reading it, it is defined in terms of itself: `problem`."""
        if not unit.done:
            waits = unit.held_up(problem)
            if waits is not None:
                raise waits
            unit.read()
        return unit

    def _wait(self, reference: Reference, problem: str | None = None):
        """Put off what is being read, which needs the type that `reference` names: one still being read, or one that
        waits for such a one. If that is what is being read itself, this is what is wrong with it (`problem`), as it is if the
        type waits for none and so names nothing."""
        reference = _as_far(reference)
        itself = _only_itself(self.node.name, reference)
        unit = getattr(reference, "unit", None)
        waits = None if unit is None else unit.held_up(itself if problem is None else problem)
        raise waits or Asn1SemanticError(itself)

    def _there(self, built: Asn1Type, problem: str | None = None) -> Asn1Type:
        """The type `built` is or names, which what is being read needs, without the tags of a reference to it."""
        if not isinstance(built, Reference):
            return built
        if isinstance(_resolved(built), Reference):
            self._wait(built, problem)
        return self._followed(built.resolved())

    def _tried(self, unit: _Unit, what) -> bool:
        """Have `unit` read, by `what()`: now, or, where that needs what is still being read, once it no longer has to
        wait; whether it was now."""

        def read() -> None:
            if not unit.done:
                with self._doing(unit):
                    what()

        unit.read, unit.part_of = read, self._shared.count
        with contextlib.suppress(_Wait):
            read()
        if not unit.done:
            self._later(read)
        return unit.done

    def _do(self, what) -> None:
        """Do `what()`, now or once what it needs is there."""
        self._tried(_Unit("", inside=self._shared.inside), what)

    def _complete_tables(self, passing: bool = False) -> None:
        """Do what waited for the types to be built, and what that makes wait, in order. What is refused
        stays, and is refused of every module that comes to it: its table has not all its types. `passing`,
        what needs what is not at hand is passed over."""
        absent = (_NotAtHand,) if passing else ()
        while self._shared.later:
            whose, what = self._shared.later[0]
            with contextlib.suppress(*absent), self._asking(whose):
                what()
            self._shared.later.popleft()
        _cut_cycles(self._shared)

    @contextlib.contextmanager
    def _asking(self, owner: "Lowerer"):
        """While what the module of `owner` says is read: what is wrong there is that module's refusal, whichever
        module's lowering came to it, and stays its refusal through all that needs it (`SiblingRefused`)."""
        shared, whose = self._shared, owner.lowered_for
        outer, shared.whose = shared.whose, whose
        try:
            yield
        except (SiblingRefused, _NotAtHand):
            raise
        except (Asn1SemanticError, Asn1SyntaxError) as exc:
            if whose is outer:
                raise
            raise SiblingRefused(whose, exc) from exc
        finally:
            shared.whose = outer

    def _held_tags(self, built):
        """`built`, a SEQUENCE or SET, once the tags of its components are known to be distinct."""
        try:
            built.check_tags()
        except IncompleteReference:  # decided once its types are there
            self._shared.deferred_tags.append((self._shared.whose, built))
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
        root = None  # what the first arc is called before its number
        for at, arc in enumerate(value.arcs):
            name, instance = arc.name, None
            if name is None and isinstance(arc.number, ast.ParameterizedRef):
                instance = arc.number  # of any of the three types a component may be a value of
                name = _reference(instance)
            elif arc.number is not None:
                root = root if at else name
                arcs.append(self._number(arc.number, label, "32.4"))
                continue
            known = None if relative or instance is not None else arc_number(name, arcs)
            if known is not None:
                why = number_needed(name, arcs, root)
                if why:
                    raise Asn1SemanticError(
                        f"{label}: object identifier arc {name!a} is written with its number, {name}({known}){why}"
                    )
                arcs.append(known)
                continue
            if instance is not None:
                defined = self._value_instance(instance, label)
            elif arc.bound is not None:
                defined = self._mapped(arc.bound, f"dummy {name}", None, label)  # X.683 9.7
            else:
                found = None if definitive else self._value_named(name)
                if found is None:
                    problem = f"{label}: object identifier arc {name!a} " + (
                        "names no value"
                        if "." in name
                        else f"has no number and is not a well-known arc name; write it as "
                        f"{name}(n)"
                    )
                    raise (
                        Asn1SemanticError(problem)
                        if definitive
                        else self._unknown(name, label, problem)
                    )
                defined = self._value_of(found, name)
            if type(defined) is int:
                number = instance or ast.RefValue(name, arc.bound)
                arcs.append(self._number(number, label, "32.4"))
            elif isinstance(defined, RelativeOid) and (relative or len(arcs) > 1):
                self._spend(_weight_of_a_value(defined))
                arcs.extend(defined)
            elif isinstance(defined, Oid) and not (relative or at):
                self._spend(_weight_of_a_value(defined))
                arcs.extend(defined)
            else:
                called = next(text for kinds, text in _HELD_AS if isinstance(defined, kinds))
                raise Asn1SemanticError(
                    f"{label}: object identifier component {name!a} is {called}, which has no place there "
                    f"(X.680 {'33.5' if relative else '32.5, 32.6'})"
                )
        problem = oid_violation(arcs, relative=relative)
        if problem:
            raise Asn1SemanticError(f"{label}: {problem}")
        return tuple(arcs)

    def _number(self, number, label: str, clause: str, signed: bool = False) -> int:
        """A number as the notation writes it, or the INTEGER value named in its place: the module's
        value of that name, never the name the type itself gives a number (X.680 19.4, 22.5)."""
        if isinstance(number, ast.ParameterizedRef):
            value = self._value_instance(number, label, _INTEGER)
        elif isinstance(number, ast.RefValue) and number.bound is not None:
            value = self._mapped(number.bound, f"dummy {number.name}", _INTEGER, label)
        elif isinstance(number, ast.RefValue):
            found = self._value_named(number.name)
            if found is None:
                raise self._unknown(
                    number.name,
                    label,
                    f"{label}: {number.name!a} stands for a number and names no value (X.680 {clause})",
                )
            value = self._value_of(found, number.name, _INTEGER)
        else:
            value = number
        if type(value) is not int or (value < 0 and not signed):
            raise Asn1SemanticError(
                f"{label}: {number if isinstance(number, int) else number.name} is no "
                f"{'' if signed else 'non-negative '}INTEGER value (X.680 {clause})"
            )
        return value

    # --- types ------------------------------------------------------------------------

    def _type_by_name(self, name: str) -> Asn1Type:
        if name in self.types:
            return self.types[name]
        if name not in self.assignments:
            found = self._imported_type(name)
            if found is not None:
                return found
            source, where = self._source(name), f"module {self.node.name}"
            raise self._unknown(
                name,
                where,
                f"{where}: type {name!a} is referenced but never assigned, and no IMPORTS provides it"
                if source is None
                else f"{where}: type {name!a} is imported from {source}, which does not offer it",
            )
        unit = self._type_units.get(name)
        if unit is None:
            read = functools.partial(self._type_by_name, name)
            unit = self._type_units[name] = _Unit(name, read, whose=self)
        if unit.held_up() is None:
            with self._entering(unit):
                built = self._type(self.assignments[name], name)
                self.types[name] = self._as_assigned(built, name)
        return self.types.get(name) or self._forward(name, self.types, unit)

    @contextlib.contextmanager
    def _entering(self, unit: _Unit):
        """While the type that `unit` is, one of its own, is built: its recursion is a reference to it (`_forward`),
        and it is inside no body read in place. One that has to wait is built later, and what asked for it has
        a reference meanwhile. (A `with` block, for a call that builds it would be one more Python frame at
        each level of nesting.)"""
        self._building.append(unit)
        try:
            with self._doing(unit):
                yield
        except _Wait:
            self._later(unit.read)
        finally:
            self._building.pop()

    @contextlib.contextmanager
    def _reading(self, inside: tuple):
        """While what is `inside` those bodies is read (`_Shared.inside`)."""
        outer, self._shared.inside = self._shared.inside, inside
        try:
            yield
        finally:
            self._shared.inside = outer

    @staticmethod
    def _step(inside: tuple, body: _Body, held, refusal: str) -> tuple:
        """`inside`, and in it `held`, which is the notation of `body` or a part of it, unless it is there."""
        step = (id(body.owner), id(held))
        if step in inside[0]:
            raise Asn1SemanticError(refusal)
        return inside[0] | {step}, body.instances

    def _unknown(self, name: str, where: str, message: str) -> Asn1SemanticError:
        """The refusal, at `where`, of a reference that nothing answers: `message`, unless the name is a
        parameterized assignment's and is written as if it were not, or is one that leads away."""
        if self._is_template(name):
            return Asn1SemanticError(
                f"{where}: {name} is parameterized, and is written without its actual parameters "
                f"(X.683 9.2)"
            )
        away = self._leads_away(name)
        if away not in (None, name):
            return _NotAtHand(
                f"{where}: {name} is another name for {away}, whose module is not available"
            )
        return self._unanswered(name, where, message)

    def _unanswered(self, name: str, where: str, message: str) -> Asn1SemanticError:
        """The refusal, at `where`, of a reference that nothing answers: `message` or, where it is one to another module,
        that this offers nothing by that name, or that it is not there to ask, which is a refusal of its own kind
        (`_NotAtHand`)."""
        module, _dot, plain = name.rpartition(".")
        listed = [module] if module else self.index.sources(name)
        absent = self._absent(name)
        if absent is not None:
            how = "imported from" if not module and absent in listed else "of"
            return _NotAtHand(f"{where}: {name!a} is {how} {absent}, which is not available")
        if len(listed) == 1 and self._maker(self.imported.get(listed[0]), plain) is None:
            how = "of" if module else "imported from"
            message = f"{where}: {name!a} is {how} {listed[0]}, which does not offer it"
        return Asn1SemanticError(message)

    def _absent(self, name: str) -> str | None:
        """The module that is not there to ask what `name` is: one that IMPORTS takes it from, the one that `name` says
        itself, or one that either passes it on from (`_maker`). None where each is at hand."""
        module, _dot, plain = name.rpartition(".")
        for asked in [module] if module else self.index.sources(plain):
            at, seen = self.imported, set()
            while True:
                held = at.get(asked)
                if held is None:
                    return asked
                index = getattr(held, "index", None)
                if index is None or id(index) in seen or not index.exports(plain):
                    break
                seen.add(id(index))
                sources = [] if index.assigned(plain) is not None else index.sources(plain)
                if len(sources) != 1:
                    break
                at, asked = held.imports, sources[0]
        return None

    # --- names of other modules (X.680 13) -----------------------------------------------

    def _maker(self, module, name: str):
        """The module that makes what `module` offers by `name`: itself or, where it imports that from one module and so
        passes it on (RFC 5912's PKIX1Explicit-2009 passes ORAddress on), that one. None where it offers none, or one on
        the way is not there to ask. It is asked once of each of them."""
        way = []
        while module is not None:
            index = getattr(module, "index", None)
            if index is None:  # its types are there, and not its text
                break
            if name in index.makers:
                module = index.makers[name]
                break
            index.makers[name] = None  # so far: it may lead back to itself
            way.append(index)
            sources = index.sources(name) if index.exports(name) else ()
            if index.exports(name) and index.assigned(name) is not None:
                break
            # none, or two: X.680 13 lets a module pass on neither of those
            module = module.imports.get(sources[0]) if len(sources) == 1 else None
        for index in way:
            index.makers[name] = module
        return module

    def _exported_type(self, module, name: str):
        """The type `name` as `module` offers it, its own or one that it passes on (`_maker`). None where it offers none."""
        maker = self._maker(module, name)
        return maker.types[name] if maker is not None and name in maker.types else None

    def _source(self, name: str) -> str | None:
        """The module IMPORTS lists `name` from, None where it lists it from none. A name two
        modules' lists share means neither by itself: it is written with its module."""
        sources = self.index.sources(name)
        if len(sources) > 1:
            raise Asn1SemanticError(
                f"module {self.node.name}: {name!a} is imported from {' and from '.join(sources)}; "
                f"write it with its module, as {sources[0]}.{name} (X.680 13)"
            )
        return sources[0] if sources else None

    def _named_modules(self) -> list[tuple[str, object]]:
        """The modules IMPORTS takes something from, in its order: where a name it does not list may
        still come from. A module it does not mention is out of reach, whatever file it is in."""
        named = self.index.modules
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
            return self._exported_type(self.imported.get(source), name)
        found = {}
        for module_name, module in self._named_modules():
            index = getattr(module, "index", None)
            if name in module.types and (index is None or index.exports(name)):
                found[module_name] = module
        only = self._only(name, found)
        return None if only is None else only.types[name]

    def _named_type(self, node: ast.TypeRef):
        """The type a reference denotes, None when its module offers none of that name. One written with a
        module names another than this (X.680 14.6), which the parser sees to."""
        if node.module is None:
            return self._type_by_name(node.name)
        return self._exported_type(self.imported.get(node.module), node.name)

    def _imported_assignment(self, name: str, kind):
        """The assignment of `kind` that `name`, which this module does not assign, denotes, with
        the lowerer of the module that makes it: from the module IMPORTS lists it from, else from
        the one imported module that makes one. None when no module does."""
        source = self._source(name)
        if source is not None:
            return self._offered(source, name, kind)
        found = {}
        for module_name, module in self._named_modules():
            index = getattr(module, "index", None)
            made = None if index is None else index.assigned(name, kind)
            if made is not None and index.exports(name):
                found[module_name] = made, module
        only = self._only(name, found)
        return None if only is None else (only[0], self._child(only[1]))

    def _offered(self, module_name: str, name: str, kind):
        """The assignment of `kind` a module offers under `name`, with its lowerer: one it makes, or one that it passes
        on (`_maker`). `_exported_type` asks the same of a type."""
        maker = self._maker(self.imported.get(module_name), name)
        index = getattr(maker, "index", None)
        made = None if index is None else index.assigned(name, kind)
        return None if made is None else (made, self._child(maker))

    def _elsewhere(self, name: str, kind):
        """`_imported_assignment` for a reference as written: `Module.name` is what that module
        offers."""
        module_name, dot, plain = name.rpartition(".")
        if not dot:
            return self._imported_assignment(name, kind)
        return self._offered(module_name, plain, kind)

    def _forward(self, key: str, registry: dict, unit: _Unit, definition=None) -> _Forward:
        """A reference to the type or instance `key`, which `unit` is still to be: while it is being built it closes
        the containment cycle from it through everything entered since, back to it."""
        start = self._building.index(unit) if unit in self._building else len(self._building)
        cycle = tuple(each.name for each in self._building[start:]) + (unit.name,)
        forward = _Forward(key, registry, unit.name, cycle, self, definition=definition, unit=unit)
        self._shared.forwards.append((self._shared.whose, forward))
        return forward

    def _type(self, node, label: str, around: _Level | None = None) -> Asn1Type:
        """The type `node` denotes. `around` is what it is written in, which an at-notation in it counts (X.682
        10.10): a tag, a constraint and a contents constraint are no level, and what a reference
        leads to is written elsewhere."""
        self._spend(1)
        if isinstance(node, ast.PreLowered):
            if node.kind != _TYPE:
                raise Asn1SemanticError(
                    f"{label}: a {node.kind} actual is used where a type is required"
                )
            node = self._built_actual(node)
            if node.tag is None:
                return node.payload
            # A tagged actual standing where no component peels its tag -- the whole body of
            # `Id {T} ::= T`, an element of SEQUENCE OF T: the tag goes with the type, as
            # resolved in the module that wrote it (X.683 9.8).
            cls, number, explicit = node.tag
            return self._tagged(node.payload, cls, number, explicit)
        if isinstance(node, ast.DummyType):
            return self._type(node.actual, label)
        if isinstance(node, ast.TypeRef):
            found = self._named_type(node)
            if found is None:
                what = f"{label}: {_reference(node)!a} is no type of {node.module}"
                raise self._unknown(_reference(node), label, what)
            return self._as_imported(found, node)

        if isinstance(node, ast.ParameterizedRef):
            return self._as_imported(self._instantiate(node, label), node)

        if isinstance(node, ast.Constrained):
            node = _with_its_table(node)
            built = self._type(node.inner, label, around)
            self._hold_contents(node, built, label)
            return self._apply_constraints(built, node.constraints, label, around)

        if isinstance(node, ast.OpenTypeNode):
            return self._open_type(node, label, around)

        if isinstance(node, ast.ObjectFieldRef):
            return self._type_from(node, label)

        if isinstance(node, ast.InstanceOf):
            return self._instance_of(node, label)

        if isinstance(node, ast.Builtin):
            return self._as_written(self._builtin(node, label), node)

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
            built = self._type(inner, label, around)
            return self._tagged(built, cls, number, self._explicit(mode, built, inner))

        if isinstance(node, ast.Prefixed):
            category, instruction = self._instruction(node.instruction)
            built = self._type(node.inner, label, around)
            return self._instructed(built, {category: instruction})

        if isinstance(node, (ast.SequenceOfType, ast.SetOfType)):
            of, name = SetOf, "SET OF"
            if isinstance(node, ast.SequenceOfType):
                of, name = SequenceOf, "SEQUENCE OF"
            within = _Level(node, label, {}, None, around)
            element = self._type(node.element, f"{label} element", within)
            called = {"identifier": node.element_name, **self._called_type(node.element, label)}
            built = of(element, f"{name} {_render_name(node.element)}", **called)
            return self._as_written(built, node)

        if isinstance(node, ast.SequenceType):
            comps, ext, trailing = self._components(node, label, around)
            built = self._held_tags(Sequence(comps, label, ext, trailing=trailing))
            return self._as_written(built, node)

        if isinstance(node, ast.SetType):
            comps, ext, trailing = self._components(node, label, around)
            return self._held_tags(Set(comps, label, ext, trailing=trailing))

        if isinstance(node, ast.SelectionType):
            return self._selection(node, label)

        if isinstance(node, ast.ChoiceType):
            alts, ext, _ = self._components(node, label, around)
            built = _refusing(lambda: Choice(alts, label, ext))
            if not built.tags_checked:  # a recursive alternative: decided once that is there
                self._shared.deferred_tags.append((self._shared.whose, built))
            return self._as_written(built, node)

        raise Asn1SemanticError(f"{label}: unsupported type node {type(node).__name__}")

    # --- encoding instructions (X.680 31.3, 54; X.697 8 to 13) ----------------------------------

    def _instruction(self, node: ast.JerInstruction, targeted: bool = False) -> tuple[type, object]:
        """The category of the instruction `node`, which this module writes, one of its control section where it is
        `targeted`, and what it is, None for one that takes that off (X.697 13.2): one for every type that it is given
        to. No type depends on a string in it, and the type of that may have the instruction itself: they are read once
        the types are there, and the module has them all."""
        known = self._instructions.get(id(node))
        if known is None:
            category = CATEGORIES[node.keyword]
            to_come = {Name: (None,), Text: (None, targeted)}.get(category, ())
            made = None if node.negated else category(*to_come)
            if node.changes:
                self._later(functools.partial(self._read_strings, node, made))
            known = self._instructions[id(node)] = node, category, made
        return known[1:]

    def _read_strings(self, node: ast.JerInstruction, made: Name | Text) -> None:
        """Give `made` what the instruction `node` has after each AS (X.697 16.1, 18.1): a keyword, or a character string,
        which counts for nothing that is read (`_counted`)."""
        label = f"module {self.node.name}: a JER {node.keyword}"
        with self._counted(again=True):
            changes = tuple(
                (of, NameKeyword(new) if isinstance(new, str) else self._string(new, label))
                for of, new in node.changes
            )
        if isinstance(made, Name):
            object.__setattr__(made, "new", changes[0][1])
        else:
            object.__setattr__(made, "changes", changes)

    def _string(self, node, label: str) -> str:
        """The value `node` of a restricted character string type, where nothing says which of them it is (X.697 9.5):
        two numbers are an IA5String's character and four another's (X.680 41.8)."""
        items = isinstance(node, ast.BracedValue) and node.items or ()
        if items and all(map(_in_a_string, items)):
            return "".join(self._string(item, label) for item in items)
        cells = sum(isinstance(item, ast.IntValue) for item in items)
        return self.value(node, _IA5_STRING if cells == 2 else _UTF8_STRING, label)

    def _given(self, target: str | None, assigned: bool = False) -> dict:
        """What the JER encoding control section gives the types that `target` stands for, by category, and to one that
        is a type assignment's what it gives ALL of those too: the last of each category in the order of the
        section (X.697 12.2, 12.3, 13.1.3). It is this module's, whichever the type is read for."""
        given = self._targeted.get((target, assigned))
        if given is None:
            with self._asking(self):
                given = self._targeted[target, assigned] = dict(
                    self._instruction(item.instruction, targeted=True)
                    for item in self.node.instructions
                    if target in item.targets or (assigned and "ALL" in item.targets)
                )
        return given

    def _instructed(self, built: Asn1Type, given: dict) -> Asn1Type:
        """`built` with the instructions `given` to it: a type of its own, for they are nothing to what it is made of. A
        NAME is a component's (`_name_given`), and no type has one."""
        given = {category: made for category, made in given.items() if category is not Name}
        if not given:
            return built
        return self._once_built(self._followed(built), lambda of: instructed(of, given))

    def _as_written(self, built: Asn1Type, node) -> Asn1Type:
        """`built`, just made of `node`, a type that this module writes in place, with what the control section gives
        every one of its kind (X.697 12.3)."""
        return self._instructed(built, self._given(_target(node))) if self._gives else built

    def _as_imported(self, found: Asn1Type, node) -> Asn1Type:
        """`found`, the type that the reference `node` denotes, with what the control section gives all that IMPORTS
        lists from its module: here alone, for what another module takes of this one is without it (X.697 12.4)."""
        if not self._gives or (node.module is None and self.index.assigned(node.name) is not None):
            return found
        source = self._source(node.name) if node.module is None else node.module
        if source not in self.index.listed(node.name):
            return found
        known = self._imported_as.get((source, id(found)))
        if known is None:
            made = self._instructed(found, self._given(f"ALL IMPORTS FROM {source}"))
            known = self._imported_as[source, id(found)] = found, made
        return known[1]

    def _as_assigned(self, built: Asn1Type, name: str) -> Asn1Type:
        """`built`, the type that this module assigns to `name`, with what the control section gives ALL of those (X.697
        12.2). The prefixes that the type is written under come after that, from the inside out (13.1.4)."""
        if not self._gives_all or name in self.index.value_sets:
            return built
        node, after = self.assignments[name], set()
        while isinstance(node, (ast.Prefixed, ast.Tagged, ast.Constrained)):
            if isinstance(node, ast.Prefixed):
                after.add(CATEGORIES[node.instruction.keyword])
            node = node.inner
        given = self._given(_target(node), assigned=True)
        return self._instructed(built, {c: made for c, made in given.items() if c not in after})

    def _name_given(self, node) -> Name | None:
        """The NAME of a component whose type is written `node` (X.697 16.1.3): of its prefixes the outermost that is one
        or takes one off, else what the control section gives the types of its kind. What a reference names has none
        for it (9.9)."""
        while True:
            if isinstance(node, ast.Prefixed) and node.instruction.keyword == "NAME":
                return self._instruction(node.instruction)[1]
            if isinstance(node, (ast.Prefixed, ast.Tagged, ast.Constrained)):
                node = node.inner
            elif isinstance(node, ast.DummyType):
                node = node.actual
            elif isinstance(node, ast.PreLowered) and node.written is not None:
                return node.written[1]._name_given(node.written[0])
            else:
                return self._given(_target(node)).get(Name) if self._gives else None

    def _hold_contents(self, node: ast.Constrained, built: Asn1Type, label: str) -> None:
        """X.682 11.3: a type with a contents constraint has no other constraint, beside it or by the references
        it is reached through, which say so of a type that is still being built. A table constraint is one
        of a class's field, not of the type it has."""
        applied = [c for c in node.constraints if not isinstance(c, ast.TableConstraintNode)]
        contents, before = _contents_among(applied), []
        if contents or (applied and isinstance(built, Reference)):
            with self._counted(again=True):
                self._reads_as(node.inner, frozenset(), True, before)
        held = (
            getattr(built, "contains", None)
            or getattr(built, "encoded_by", None)
            or _contents_among(before)
        )
        if contents:
            held = held or len(applied) > 1 or before or getattr(built, "constraint", None)
        if applied and held:
            raise Asn1SemanticError(_ONE_CONSTRAINT.format(label))

    def _hold_parameters(self, node: ast.UserDefinedConstraintNode, label: str) -> None:
        """X.682 9.3: each parameter of a user-defined constraint is a type, an object set or a class that there
        is, or a value of its governor, a type, or an object of it, a class."""
        for parameter in self._reparse(node.raw or "{}", "parameter list", label):
            governor, held = parameter, None
            if isinstance(parameter, ast.OpenTypeValue):
                governor, held = parameter.type, parameter.value
            cls, built = self._names(governor, node.scope or {}, label)
            if held is None:
                continue
            if isinstance(held, ast.BracedActual):
                held = replace(held, scope=node.scope)
            elif node.scope and not (cls is not None and isinstance(held, ast.RefValue)):
                held = _substitute(held, node.scope)
            if cls is not None:
                self._hold_object(held, cls, node.scope or {}, label)
            elif built is not None:
                self.value(held, built, label)
            else:
                raise Asn1SemanticError(
                    f"{label}: a value in a user-defined constraint has a type, or a class, before it "
                    f"(X.682 9.3)"
                )

    def _hold_object(self, node, cls: _Class, scope: dict, label: str) -> None:
        """An object after its class in a user-defined constraint (X.682 9.3), as a value is read."""
        if isinstance(node, ast.RefValue):
            node = _renamed(node.name, scope, _OBJECT)
        written = (str, ast.BracedActual, ast.FieldValue, ast.ParameterizedRef)
        if not isinstance(node, written):
            raise Asn1SemanticError(
                f"{label}: an object of {cls.name} follows it in a user-defined constraint (X.682 9.3)"
            )
        self._object_of(node, cls, f"{cls.name} object", label)

    def _names(self, node, scope: dict, label: str) -> tuple[_Class | None, Asn1Type | None]:
        """What a parameter of a user-defined constraint names, or the governor of one: a class, a type, or
        neither for an object set."""
        name = _reference(node) if isinstance(node, (ast.TypeRef, ast.ParameterizedRef)) else ""
        if isinstance(node, ast.TypeRef) and name in scope:
            binding = scope[name]
            if binding.kind == _CLASS:
                return self._class_of(binding.as_name(name, (_CLASS,)), label), None
            if binding.kind == _OBJECT_SET:
                self._object_set(binding.as_name(name, (_OBJECT_SET,)), label)
                return None, None
            return None, self._type(ast.DummyType(binding.as_type(name)), label)
        if isinstance(node, ast.TypeRef):
            cls = self._class(name)
            if cls is not None:
                return cls, None
            if self._has_objects(name, _OBJECT_SET):
                self._object_set(name, label)
                return None, None
        node = _substitute(node, scope) if scope else node
        if isinstance(node, ast.ParameterizedRef):
            kinds = (ast.TypeAssignment, ast.ClassAssignment, ast.ObjectSetAssignment)
            what = "a type, an object set or a class"
            template, _, _ = self._instance(node, kinds, what, label)
            if isinstance(template.body, ast.ClassAssignment):
                return self._class_instance(node, label, ()), None
            if isinstance(template.body, ast.ObjectSetAssignment):
                held = self._object_instance(node, label)
                self._later(lambda: [self._complete(obj) for obj in _objects_in(held)])
                return None, None
        return None, self._type(node, label)

    def _apply_constraints(
        self, built: Asn1Type, applied, label: str, around: _Level | None = None
    ) -> Asn1Type:
        """`built` under the constraints written after it, each applied after the ones before it.

        An encoding rule reads those of an integer, a string, a REAL and a list (X.691 10.3, X.696 8.2). Of
        a SEQUENCE, a SET, a CHOICE and an open type none does, and the checker of values holds values
        to them (`schema.subtype`). A general constraint (X.682 8.1) is no subtype constraint, and has no
        place in the series: X.682 11 says what the contents octets ARE, 9 is a comment of a
        kind (9 NOTE 1), and a table constraint is the field's (`_open_type`). So the extensibility
        of the constraints before one is what it was (X.680 50.11's NOTE)."""
        built = self._followed(built)
        applied = [self._set_written(c, label) for c in applied]
        for constraint in applied:
            if isinstance(constraint, ast.UserDefinedConstraintNode):
                self._do(functools.partial(self._hold_parameters, constraint, label))
        contents = [c for c in applied if isinstance(c, ast.ContentsConstraintNode)]
        subtypes = [c for c in applied if not isinstance(c, _GENERAL)]
        if not (contents or subtypes):
            if any(isinstance(c, ast.TableConstraintNode) for c in applied):
                self._do(lambda: _hold_identification(self._there(built), label))
            return built

        def made_of(of: Asn1Type) -> Asn1Type:
            _hold_identification(of, label)
            if contents:
                _hold_a_string(of, label)
                of = derived(of, **self._contents(contents[0], label, around))
            return self._under(of, subtypes, label) if subtypes else of

        return self._once_built(built, made_of)

    def _under(self, built: Asn1Type, applied, label: str) -> Asn1Type:
        """`built` under the subtype constraints `applied`."""
        combined = self._combined(built, applied, label)
        if isinstance(built, (Primitive, SequenceOf, SetOf)):
            return derived(built, constraint=combined)
        return subtype(built, combined)

    def _once_built(self, built: Asn1Type, made_of) -> Asn1Type:
        """What `made_of` makes of `built` by a constraint, if all that it needs is there. If something it needs is
        still being read, `built` itself or what the constraint has a value or the values of, it is a
        reference, whose own name for it no other reference has, to what is made once that is there."""
        registry: dict[str, Asn1Type] = {}
        named = built.target_name if isinstance(built, Reference) else built.name
        unit = _Narrowing(built.name, inside=self._shared.inside, of=built)

        def made() -> None:
            registry[named] = made_of(self._there(built))

        if self._tried(unit, made) and not isinstance(built, Reference):
            return registry[named]
        tags, cycle = (built.tags, built.cycle) if isinstance(built, Reference) else ((), ())
        forward = _Forward(named, registry, built.name, cycle, self, tags, unit=unit)
        forward.narrowed = True
        self._shared.forwards.append((self._shared.whose, forward))
        return forward

    def _contents(self, node: ast.ContentsConstraintNode, label: str, around: _Level | None):
        """What a contents constraint says a string holds (X.682 11), as a `Primitive` has it: the type and how it is
        written, and the rules of its encoding, each None where it is not said."""
        contained, called = None, {"reference": None, "notation": None}
        if node.contained is not None:
            contained = self._type(node.contained, f"{label} CONTAINING", around)
            called = self._called_type(node.contained, label)
        encoded_by = self._encoded_by(node.encoded_by, label)
        return {"contains": contained, **called, "encoded_by": encoded_by}

    def _combined(self, built: Asn1Type, applied, label: str):
        """The one constraint that `applied`, each after the other, and the one `built` has make."""
        from bcir.asn1.constraints import require_satisfiable, serial

        inner = getattr(built, "constraint", None)
        characters = _characters_of(built)
        combined = serial(self._read_constraints(built, applied, label))
        if inner is not None:
            # SERIAL APPLICATION (X.680 §50.11, X.691 §10.3.20/§10.3.21). `NameString
            # (SIZE(1))` constrains a type that is ALREADY constrained, and the effective
            # constraint is the intersection of the two, not the outer one: the outer SIZE
            # narrows the length while NameString's permitted alphabet survives untouched.
            # Overwriting here silently widened the alphabet back to the base type's, which
            # is invisible to BER/DER/OER -- they encode the value identically either way --
            # and changes the WIDTH of every character under PER (X.691 §30.5.2).
            #
            # §50.11 also DROPS the parent's extension marker: what is written after it
            # applies to the parent's root alone. So the parent is stripped before intersecting,
            # and the result is extensible only if the OUTER constraint says so. The same holds
            # of two constraints written one after the other on one type, which `serial` applies
            # above: `(SIZE (1..10, ...)) (FROM ("A".."D"))` kept its bit (X.691 B.3, A14).
            combined = serial((inner, combined))
        _refusing(lambda: require_satisfiable(combined, label, characters))
        return combined

    def _read_constraints(self, built: Asn1Type, applied, label: str) -> list:
        """Each of the constraints `applied` to `built` one after another, with its names and contained
        subtypes replaced by what they stand for and every value it writes one that the type has."""
        from bcir.asn1.constraints import closed_ends, outside_root, serial

        inner = getattr(built, "constraint", None)
        universal = _universal_of(built)
        ended = universal == Universal.REAL or (universal and is_restricted_string(universal))
        resolved, written = [], []
        for constraint in applied:
            before = serial([inner, *resolved, None])
            self._weigh(before)  # what each is applied to is a type too (X.680 50.8)
            # The parent type holds what the constraint itself writes. A contained subtype may be
            # wider than its parent, and then contributes the values the two share (X.680 51.3).
            read = self._written_constraint(constraint, built, before, label)
            written.append(read)
            read = self._resolve_constraint(read, built, label, parent=before)
            closed = _refusing(
                lambda c=read, parent=before: closed_ends(
                    c, parent, int(universal) if ended else None, label
                )
            )
            resolved.append(closed)
            self._weigh(closed)
        kind = _defined(built)
        added = _additions(kind)
        for index, constraint in enumerate(written):
            parent = serial([inner, *resolved[:index], None]) if _told_apart(kind) else None
            if parent is not None:  # each value is looked up in it
                values = _constraints.written(constraint)
                self._spend(parent.look_ups * sum(map(_weight_of_a_value, values)))
            named = outside_root(parent, constraint, added)
            if named:
                value = str(_constraints.SingleValue(named[0]))[1:-1]
                raise Asn1SemanticError(
                    f"{label}: constraint {constraint} names {value}, which the type it is applied to does "
                    f"not have in its extension root (X.680 50.8, 50.10, 50.11)"
                )
            size = _constraints.size_below_zero(constraint)
            if size is not None:
                raise Asn1SemanticError(
                    f"{label}: constraint {constraint} names the size {size}, and a size is an "
                    f"INTEGER (0..MAX) (X.680 51.5.3)"
                )
        return resolved

    def _written_constraint(self, constraint, built: Asn1Type, before, label: str):
        """`constraint`, applied to `built` after what `before` says of it, with each name of a value in it
        replaced by that value, one of the type's. A contained subtype stays the name it is."""
        read = self._kept_constraint(constraint, built, before, label)
        read = self._resolve_constraint(read, built, label, contained=False)
        return _held_constraint(read, built, label)

    def _kept_constraint(self, constraint, built: Asn1Type, before, label: str):
        """`constraint` on `built` with the elements read that the parser kept as text, not knowing the type:
        an inner type constraint, a pattern, and a value, or a range, that is written in braces, as a
        bstring or hstring, as a real number, a NULL or a CHOICE value. What says nothing of this type
        stays its text, and is refused with it (`_held_constraint`). A number is a REAL's value where
        the type is one, base 2 where `before`, the constraint so far, leaves no other (X.680 21.8)."""
        kind, real = _resolved(built), _universal_of(built) == Universal.REAL
        governor = replace(kind, constraint=before) if real else kind
        lists = isinstance(kind, (SequenceOf, SetOf))
        fielded = isinstance(kind, (Sequence, Set, Choice)) and pdv_name(kind) is None

        def value(node, scope=None):
            if isinstance(kind, OpenType):
                raise Asn1SemanticError(
                    f"{label}: an open type takes a type as its constraint, and no value (X.680 51.1, "
                    f"51.6)"
                )
            if real and isinstance(node, int) and not isinstance(node, bool):
                node = ast.IntValue(node)
            if not isinstance(node, (*ast.VALUES, ast.ParameterizedRef)):
                return node  # MIN or MAX, a name, or a value the parser read
            return self._value(_substitute(node, scope) if scope else node, governor, label)

        def go(node):
            if type(node) is _constraints.Unmodelled:
                return kept(node)
            if isinstance(node, _constraints.SingleValue):
                return _constraints.SingleValue(value(node.value))
            if isinstance(node, _constraints.ValueRange):
                return replace(node, lower=value(node.lower), upper=value(node.upper))
            if isinstance(node, _constraints.Size):
                return _constraints.Size(self._kept_constraint(node.inner, _INTEGER, None, label))
            if isinstance(node, _constraints.PermittedAlphabet):
                return _constraints.PermittedAlphabet(go(node.inner))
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

        def kept(node):
            word = node.text.partition(" ")[0]
            if node.text.startswith("WITH COMPONENTS "):
                if real:
                    return self._real_components(node, label)
                return self._component_constraints(node, kind, label) if fielded else node
            if word == "WITH":
                if not lists:
                    return node
                text = self._reparse(node.text, "constraint on elements", label)
                made, where = _constraints.WithComponent(), f"{label} element"
                self._constrain(made, (), text, kind.element, where, node.scope)
                return made
            if word == "PATTERN":
                if not _is_a_string(kind):
                    return node
                written = self._reparse(node.text, "pattern", label, node.scope)
                expression = _constraints.SingleValue(self.value(written, _A_PATTERN, label))
                return _constraints.Unmodelled(f"PATTERN {str(expression)[1:-1]}")
            if word == "SETTINGS":
                return node
            if node.text == "NULL" and isinstance(kind, OpenType):
                return _constraints.TypeReference(node.text, node.scope)  # its TypeConstraint
            read = self._reparse(node.text, "value or range", label)
            if isinstance(read, _constraints.SingleValue):
                return _constraints.SingleValue(value(read.value, node.scope))
            lower, upper = value(read.lower, node.scope), value(read.upper, node.scope)
            return replace(read, lower=lower, upper=upper)

        return go(constraint)

    def _component_constraints(
        self, node, kind: Asn1Type, label: str
    ) -> _constraints.WithComponents:
        """X.680 51.8.5's inner type constraint on `kind`, a SEQUENCE, a SET or a CHOICE, kept as the text of
        `node`: each component it names is one there is, named once, a SEQUENCE's in their order
        (51.8.6). PRESENT, ABSENT or OPTIONAL is said of one marked OPTIONAL (51.8.10.1), and of a
        CHOICE's alternative the first of them at most once, or the second (51.8.10.2)."""
        partial, written = self._reparse(node.text, "component list", label)
        chosen, what = isinstance(kind, Choice), "component"
        if chosen:
            parts, what = kind.alternatives, "alternative"
        else:
            parts = flat_components(kind.components)
        self._spend(len(parts))
        known = {part.name: part for part in parts}
        order = {name: at for at, name in enumerate(known)}
        held, seen, last, present = [], set(), -1, None
        for name, text, word in written:
            part = known.get(name)
            said = f"{label}: WITH COMPONENTS"
            if part is None:
                raise Asn1SemanticError(
                    f"{said} names {name!a}, and {kind.name} has no such {what} (X.680 51.8.6)"
                )
            if name in seen:
                raise Asn1SemanticError(f"{said} names {name!a} twice (X.680 51.8.6)")
            if isinstance(kind, Sequence) and order[name] < last:
                raise Asn1SemanticError(
                    f"{said} names {name!a} out of the order of {kind.name}'s components (X.680 51.8.6)"
                )
            seen.add(name)
            last = order[name]
            if chosen and word == "OPTIONAL":
                raise Asn1SemanticError(
                    f"{label}: an alternative is constrained to be PRESENT or ABSENT (X.680 51.8.10.2), "
                    f"and {name!a} of {kind.name} is OPTIONAL there"
                )
            if chosen and word == "PRESENT":
                if present is not None:
                    raise Asn1SemanticError(
                        f"{said} has PRESENT for {present!a} and for {name!a}, and a value has one "
                        f"alternative (X.680 51.8.10.2)"
                    )
                present = name
            if word and not chosen and not (part.origin or part).optional:
                raise Asn1SemanticError(
                    f"{label}: {word} constrains a component marked OPTIONAL (X.680 51.8.10.1), and "
                    f"{name!a} of {kind.name} is not"
                )
            held.append((name, text, word, part.type))
        made = _constraints.WithComponents(
            tuple((name, None, word) for name, _, word, _ in held), partial
        )
        for at, (name, text, _word, of) in enumerate(held):
            if text is not None:
                self._constrain(made, (at,), text, of, f"{label}.{name}", node.scope)
        return made

    def _constrain(self, made, at: tuple, text: str, kind: Asn1Type, where: str, scope) -> None:
        """Complete `made`, an inner type constraint, `at` its component, by the constraint that `text` puts on
        that or on the elements, a `kind`: now, or once what it needs is there."""

        def complete() -> None:
            of = self._there(kind)
            self._shared.completing.append(made)
            try:
                made.complete(*at, self._inner_constraint(text, of, where, scope))
            finally:
                self._shared.completing.pop()

        self._do(complete)

    def _inner_constraint(self, text: str, kind: Asn1Type, where: str, scope):
        """The constraint that an inner type constraint puts on a component or an element, a `kind`, from its
        `text` (X.680 51.8): as it is written, without what the type itself says, and None for one
        that no model reads."""
        constraint = self._reparse(text, "constraint", where, scope)
        if isinstance(constraint, ast.UserDefinedConstraintNode):
            self._hold_parameters(constraint, where)
            return None
        if isinstance(constraint, ast.TableConstraintNode):
            raise Asn1SemanticError(
                f"{where}: a table constraint in an inner type constraint is one this compiler does "
                f"not read (X.680 51.8.3, X.682 10.1)"
            )
        contents = isinstance(constraint, ast.ContentsConstraintNode)
        holds = getattr(kind, "contains", None) or getattr(kind, "encoded_by", None)
        if holds or (contents and getattr(kind, "constraint", None)):
            raise Asn1SemanticError(_ONE_CONSTRAINT.format(where))
        if contents:
            _hold_a_string(kind, where)
            held = self._contents(constraint, where, None)
            contained, encoded_by = held["contains"], held["encoded_by"]
            called = ("", "") if contained is None else self._told(constraint.contained)
            return _constraints.Containing(contained, *called, encoded_by=encoded_by)
        read = self._read_constraints(kind, [constraint], where)[0]
        whole = _constraints.serial([getattr(kind, "constraint", None), read])
        characters = _characters_of(kind)
        _refusing(lambda: _constraints.require_satisfiable(whole, where, characters))
        return read

    def _real_components(self, node, label: str) -> _constraints.RealComponents:
        """X.680 51.8's inner type constraint on REAL's associated type (21.5), kept as the text of
        `node`: its components in order, each at most once, none of them OPTIONAL, and each
        constraint one of an INTEGER."""
        partial, written = self._reparse(node.text, "component list", label)
        held, left = [], list(_REAL_PARTS)
        for name, text, present in written:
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
            read, where = None, f"{label}.{name}"
            if text is not None:
                read = self._inner_constraint(text, _REAL_PARTS[name], where, node.scope)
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
            return self._constraint_value(reference, context, built, label)

        characters = _characters_of(built)

        def subtype_of(reference, context):
            parts = self._contained_subtype(reference, context, built, label)
            # What a FROM names is a string of the type, whatever a constraint before leaves of that.
            governing = None if context == "alphabet" else parent
            if context == "size":
                governing = _constraints.ValueRange(0, None)
            if _constraints.is_unsatisfiable(_constraints.serial([governing, *parts]), characters):
                raise Asn1SemanticError(
                    f"{label}: contained subtype {reference.name} shares no value with the type "
                    f"that governs it (X.680 C.6.2)"
                )
            if context == "size" and _constraints.reaches_below_zero(parts):
                parts = [governing, *parts]
            if len(parts) > 1:
                return _constraints.Intersection(tuple(parts))
            one = parts[0] if parts else _constraints.ValueRange(None, None)
            if context == "alphabet" and isinstance(one, _constraints.PermittedAlphabet):
                return one.inner  # its values' characters, as FROM itself reads them
            return one

        return _constraints.resolve_references(
            constraint, value_of, subtype_of if contained else None
        )

    def _constraint_value(self, reference, context: str, built: Asn1Type, label: str):
        name, governor = reference.name, _INTEGER if context == "size" else built
        dummy = (reference.scope or {}).get(name)
        if dummy is not None:
            value = self.value(ast.RefValue(name, dummy.as_named()), governor, label)
        elif "&" in name or "{" in name:  # from an object (X.681 15), or with actual parameters
            value = self.value(
                self._reparse(name, "value", label, reference.scope), governor, label
            )
        else:
            value = self._named_value(name, governor, label, what="the constraint names")
        if context == "size" and value < 0:
            raise Asn1SemanticError(
                f"{label}: SIZE bound {name!a} is {value}, not a non-negative integer (X.680 51.5)"
            )
        return value

    def _contained_subtype(self, reference, context: str, built: Asn1Type, label: str) -> list:
        """§51.3: the element is every value of the type `name` names or writes that the type
        constrained has too: what is in each of the constraints this answers, which are its own and,
        between two string types, the characters they share (`constraints.contained_characters`).

        Of an extensible type, every value of its extension root: the type being defined inherits
        neither the marker nor the additions (§52.4), and is extensible only by a marker of its
        own. After `A ::= INTEGER (0..10, ..., 12)`, `INTEGER (A)` is `0..10` and takes no
        extension bit, and `INTEGER (A, ...)` takes one. On an open type it is §51.6's
        TypeConstraint, which says what the octets hold and changes none. A type with components, a list
        and an enumeration has the values of its own definition (§C.4), and what it contains is a
        subtype of that one, or of one that is identical to it (§C.3).

        A value set taken from objects, `INTEGER (Set.&id)`, is that field's type under a table
        constraint (X.681 15.8), which no encoding rule sees and a checker of values does."""
        name, node = reference.name, self._contained_type(reference, label)
        target = self._type(node, f"{label}.contained")
        if isinstance(built, OpenType):
            written = _reference_itself(node), self._notation(node, label)
            return [_constraints.OfType(target, *self._told(node), *written)]
        if pdv_name(built) is not None:
            raise Asn1SemanticError(
                f"{label}: contained subtype {name} constrains {built.name}, which takes none (X.680 51.1)"
            )
        itself = f"{label}: {name} is used as a contained subtype of itself (X.680 51.3)"
        target = _as_far(target)
        if isinstance(target, Reference):
            self._wait(target, itself)
        parent, parts = _INTEGER if context == "size" else built, []
        no_subtype = f"{label}: contained subtype {name} is of type {target.name}, not a subtype of {parent.name}"
        if _one_kind(parent, target):
            self._hold_alike(target, parent, no_subtype, "51.3, C.3")
        else:
            shared = None
            if all(
                isinstance(t, Primitive) and is_restricted_string(t.universal)
                for t in (parent, target)
            ):
                shared = _constraints.contained_characters(parent.universal, target.universal)
            if shared is None:
                raise Asn1SemanticError(
                    _two_definitions(no_subtype, _item_apart(target, parent), "51.3")
                )
            if shared != _constraints.ValueRange(None, None):
                parts.append(_constraints.PermittedAlphabet(shared))
        constraint = getattr(target, "constraint", None)
        if constraint is not None:
            self._weigh(constraint)
            held = {id(made) for made in self._shared.completing}
            if held and any(id(e) in held for e in _constraints.elements(constraint)):
                raise Asn1SemanticError(itself)
            parts.append(_constraints.without_extension(constraint))
        column = getattr(target, "table_values", None)
        if column is not None:
            if context != "value":
                raise Asn1SemanticError(
                    f"{label}: {name} takes its values from objects, and this compiler does not read "
                    f"a {'SIZE' if context == 'size' else 'FROM'} that does"
                )
            parts.append(
                _constraints.FromObjects(name, column=column, extensible=target.table_extensible)
            )
        return parts

    def _contained_type(self, reference, label: str):
        """The type a contained subtype names or writes, as a node: what its `scope` has for all of it, a
        dummy's or one built where it was written, or its text read here."""
        held = (reference.scope or {}).get(reference.name)
        if held is not None:
            return held.as_type(reference.name)
        return self._reparse(reference.name, "type", label, reference.scope)

    def _told(self, node) -> tuple[str, str]:
        """Which type the notation `node` of this module is, by that notation, and what it is called there."""
        key = (
            node.key if isinstance(node, ast.PreLowered) else f"{self._called}:{_brief(_key(node))}"
        )
        return key, _reference_name(node) or _render_name(_beneath(node))

    def _notation(self, node, label: str) -> tuple:
        """How `node`, a type read by now, is written, as `Component.notation` has it. The type reference is the one under
        its tags and constraints. It is "" for a type that is written in full, and for one that leads back to itself. A
        selection has that of the alternative (X.692 11.3), the type of a field the one that the class or the object has
        there, and an instance of a parameterized type that of its definition."""
        names, passed, owner, found = self._shared.names, {}, self, (None, None, None, "")
        with self._counted(again=True):
            while node is not None and id(node) not in passed:
                if id(node) in names:
                    found = names[id(node)][0]
                    break
                passed[id(node)] = node, owner._first_tag(node, label)
                node = _beneath(node)
                if isinstance(node, ast.TypeRef):
                    found = None, owner.index, node.module, node.name
                    break
                node, owner = owner._written_there(node, label)
        for at, (kept, tag) in reversed(passed.items()):
            found = found[0] if tag is None else tag, *found[1:]
            names[at] = found, kept
        return found

    def _first_tag(self, node, label: str) -> int | None:
        """The number of the tag that `node` is written with, under its constraints and the mark of a dummy."""
        while isinstance(node, (ast.Constrained, ast.DummyType)):
            node = node.inner if isinstance(node, ast.Constrained) else node.actual
        if isinstance(node, ast.PreLowered):  # an actual, which has it before the type is read
            return node.tag and node.tag[1]
        return self._peel(node, label)[1]

    def _called_type(self, node, label: str) -> dict:
        """What a list has of the notation of its element's type `node`, and a string of what it contains."""
        return {"reference": _reference_itself(node), "notation": self._notation(node, label)}

    def _written_there(self, node, label: str) -> tuple:
        """Where `node`, a type under no tag and no reference by its name, has its type from: that as it is written there
        and the lowerer that reads it, or None."""
        if isinstance(node, ast.PreLowered) and node.written is not None:
            return node.written
        if isinstance(node, ast.SelectionType):
            item, body = self._alternative(node, label, self._shared.inside[1])
            return item.type, body.owner
        if isinstance(node, ast.ParameterizedRef) and id(node) in self._known_instances:
            _, template, owner, bindings = self._known_instances[id(node)]
            return owner._instance_body(template, bindings), owner
        if isinstance(node, (ast.OpenTypeNode, ast.ObjectFieldRef)):
            return self._written_as(node, label)
        return None, self

    # --- information object classes (X.681 9, 10) --------------------------------------------
    #
    # A class, an object and an object set are each read once, when something first names them, by the
    # lowerer of the module that defines them, and those no type uses before the module is done.

    def _class(self, name: str, _via: tuple = ()) -> _Class | None:
        """The class `name` denotes here, None for none: one this module or an imported one defines,
        under any name either has for it (X.681 8.2, 9.2), or one of X.681's own (8.4)."""
        cls = self._read_classes.get(name)
        if cls is not None:
            return cls
        step = (id(self), name)
        if step in _via:
            names = [each for each, _ in itertools.groupby(said for _, said in (*_via, step))]
            with self._asking(self):
                raise Asn1SemanticError(
                    f"class {name} is defined in terms of itself: {' -> '.join(names)}"
                )
        made, owner = self.classes.get(name), self
        if made is None:
            made, owner = self._elsewhere(name, ast.ClassAssignment) or (None, self)
        if made is None:
            made = predefined_classes().get(name)
            return None if made is None else self._defined_class(made, name)
        if owner is not self or made.name != name:
            cls = owner._class(made.name, (*_via, step))
        else:
            with self._asking(self):
                if made.alias is None:
                    return self._defined_class(made, f"{self._called}.{name}")
                cls = self._class_called(made.alias, name, f"class {name}", (*_via, step))
        if cls is not None:
            self._read_classes[name] = cls
        return cls

    def _class_called(self, other, name: str, label: str, via: tuple) -> _Class | None:
        """The class `other` names, called `name`: a class's name, or with actual parameters a
        parameterized one's (X.681 9.2, X.683 9.2)."""
        if isinstance(other, ast.ParameterizedRef):
            target = self._class_instance(other, label, via)
        else:
            target = self._class(other, via)
        return None if target is None else replace(target, name=name)

    def _class_instance(self, ref: ast.ParameterizedRef, label: str, via: tuple) -> _Class:
        """The class a parameterized reference denotes (X.683 9.7), the same one for the same actuals:
        its fields are those of the template, read where that is."""
        template, owner, bindings = self._instance(ref, ast.ClassAssignment, "a class", label)
        name = owner._synthetic(template.name, _instance_key(template, bindings))
        cls = owner._read_classes.get(name)
        if cls is None:
            if len(via) > _MAX_INSTANCE_DEPTH:
                raise Asn1SemanticError(
                    f"{label}: {template.name} is {_MAX_INSTANCE_DEPTH} instances deep; an instance "
                    f"that changes its own actuals has no end (X.683 9.7)"
                )
            made = _substitute(template.body, bindings)
            if made.alias is None:
                identity = f"{owner._called}.{template.name}#{name.rpartition('-')[2]}"
                return owner._defined_class(made, identity, name)
            step = (id(owner), name)
            cls = owner._class_called(made.alias, template.name, label, (*via, step))
            if cls is None:
                raise owner._unknown(
                    made.alias, label, f"{label}: {made.alias!a} is no class (X.681 9.2)"
                )
            owner._read_classes[name] = cls
        return cls

    def _class_of(self, name: str, label: str) -> _Class:
        cls = self._class(name)
        if cls is None:
            raise self._unknown(
                name,
                label,
                f"{label}: information object class {name!a} is referenced but never defined in "
                f"this module",
            )
        return cls

    def _defined_class(
        self, made: ast.ClassAssignment, identity: str, known: str | None = None
    ) -> _Class:
        """The class an ObjectClassDefn defines (X.681 9.3), `known` here by its name or, an instance
        of a parameterized one, by another."""
        known = known or made.name
        fields = {f.name: f for f in made.fields}
        if len(fields) < len(made.fields):
            seen: set = set()
            twice = next(f.name for f in made.fields if f.name in seen or seen.add(f.name))
            raise Asn1SemanticError(f"class {made.name} has two fields {twice} (X.681 9.13)")
        syntax = grouped(made.with_syntax)
        cls = _Class(made.name, fields, syntax, self, identity, self._shared.whose)
        self._read_classes[known] = cls  # a field may be of objects of the class itself (9.11)
        try:
            for f in made.fields:
                with contextlib.suppress(_NotAtHand):  # which the objects with that field mind
                    if f.governor is not None:
                        _governor_class(cls, f)
                    elif f.type_field is not None:
                        _hold_type_field(cls, f)
            _hold_finite(cls, self._shared.finite)
            problem = violation(cls.fields, cls.syntax) if cls.syntax else None
            if problem:
                raise Asn1SemanticError(f"class {made.name}: {problem}")
        except (Asn1SemanticError, _Wait):
            del self._read_classes[known]
            raise
        return cls

    def _fixed_type(self, cls: _Class, f: ast.ClassField) -> Asn1Type:
        """The type a value or value set field is given in the class (X.681 9.6, 9.9), built once, by the
        names of the module that defines the class, and called `CLASS.&field`."""
        where, home = f"{cls.defined}.{f.name}", cls.home
        if where not in cls.types:
            unit = cls.units.get(where)
            if unit is None:
                read = functools.partial(self._fixed_type, cls, f)
                unit = cls.units[where] = _Unit(where, read, whose=cls.whose)
            if unit.held_up() is None:
                with home._entering(unit):
                    cls.types[where] = home._type(f.type, where)
            if where not in cls.types:
                return home._forward(where, cls.types, unit, f.type)
        built = self._followed(cls.types[where])
        if not isinstance(
            built, Reference
        ):  # a name for a type that was being built is a reference to it
            cls.types[where] = built
        return built

    def _hold_class(self, name: str) -> None:
        """The class this module defines as `name`, there or as an instance of a parameterized one, with
        what only its objects would read: the types of its fields, and their defaults (X.681 9.5 to
        9.12)."""
        cls, made = self._class(name), self.classes[name]
        if _has_lower(name):
            raise Asn1SemanticError(
                f"class {name}: a class's name has no lower-case letter (X.681 7.1)"
            )
        if cls is None:
            raise self._unknown(
                made.alias,
                f"class {name}",
                f"class {name}: {made.alias!a} is no information object class (X.681 9.2)",
            )
        instance, home = isinstance(made.alias, ast.ParameterizedRef), cls.home
        for f in cls.fields.values() if instance else made.fields:
            where = f"{name}.{f.name}"
            if f.type is not None and _has_field_type(
                self._fixed_type(cls, f), self._shared.without_fields
            ):
                raise Asn1SemanticError(
                    f"class {name}: the type of {f.name} holds the open type of a class's field "
                    f"(X.681 14.2 a)"
                )
            if not f.has_default:
                continue
            if f.kind == "type":
                home._type(f.default, where)
            elif f.type_field is None:
                home._setting(cls, f, f.default, where)
            else:  # the DEFAULT is of the one the type field has, in this class or a linked one (9.8 b)
                holder, named, _ = self._field(cls, f.type_field, where)
                kind = holder.home._type(named.default, f"{holder.defined}.{named.name}")
                home._read_as(f, f.default, kind, where)

    def _field(self, cls: _Class, name: str, label: str) -> tuple[_Class, ast.ClassField, bool]:
        """The field a FieldName reaches from `cls` (X.681 9.14), with the class that has it, and
        whether an object set field is on the way."""
        *links, last = name.split(".")
        sets = False
        for link in links:
            f = cls.fields.get(link)
            if f is None or f.governor is None:
                raise Asn1SemanticError(
                    f"{label}: {link} is not an object or object set field of {cls.name} "
                    f"(X.681 9.14)"
                )
            cls, sets = _governor_class(cls, f), sets or f.kind == "object-set"
        f = cls.fields.get(last)
        if f is None:
            raise Asn1SemanticError(f"{label}: {cls.name} has no field {last!a}")
        return cls, f, sets

    # --- information objects (X.681 11) --------------------------------------------------------

    def _hold_objects(self) -> None:
        """What the module says of classes, objects and object sets, all of it read: what no type uses
        is held to X.681 too. What is out of reach is left, as an import no type uses is."""
        for name in self.classes:
            with contextlib.suppress(_NotAtHand):
                self._hold_class(name)
        pending: list[_Object] = []
        for name in self.objects:
            with contextlib.suppress(_NotAtHand):
                pending.append(self._object(name, name))
        for name in self.object_sets:
            with contextlib.suppress(_NotAtHand):
                pending.extend(self._object_set(name, name).objects)
        seen: set[int] = set()
        for obj in pending:  # which grows by the objects each of them is linked to
            if id(obj) in seen:
                continue
            seen.add(id(obj))
            with contextlib.suppress(_NotAtHand):
                self._complete(obj)
            for cell in obj.cells.values():
                pending.extend(_objects_in(cell))

    def _has_objects(self, name: str, kind: str) -> bool:
        """Whether `name` denotes an object here, or with `kind` _OBJECT_SET an object set."""
        read, assigned, node = self._read_objects, self.objects, ast.ObjectAssignment
        if kind == _OBJECT_SET:
            read, assigned, node = self._read_sets, self.object_sets, ast.ObjectSetAssignment
        return name in read or name in assigned or self._elsewhere(name, node) is not None

    def _once(self, units: dict, key: str, what: str, clause: str, read, instance: bool = False):
        """The value, object or object set that `read()` makes, read once and kept in `units` by its `key`, or an
        `instance` of a parameterized one: it shall not need itself, nor instances without end."""
        unit = units.get(key)
        if unit is None:
            depth = self._shared.inside[1] + 1 if instance else 0
            if depth > _MAX_INSTANCE_DEPTH:
                raise Asn1SemanticError(
                    f"{what} is {_MAX_INSTANCE_DEPTH} instances deep; an instance that changes its own "
                    f"actuals has no end (X.683 9.7)"
                )
            whose = None if instance else self
            unit = units[key] = _Unit(key, inside=(frozenset(), depth), whose=whose)
        if not unit.done:
            waits = unit.held_up(f"{what} is defined in terms of itself ({clause})")
            if waits is not None:
                raise waits
            with self._doing(unit):
                unit.made = read()
        return unit.made

    def _object(self, name: str, label: str) -> _Object:
        """The information object `name` denotes: one written under that name, or the one that name's
        assignment refers to (X.681 11.3)."""
        obj = self._read_objects.get(name)
        if obj is not None:
            return obj
        made, owner = self.objects.get(name), self
        if made is None:
            made, owner = self._elsewhere(name, ast.ObjectAssignment) or (None, self)
        if made is None:
            raise self._unknown(
                name, label, f"{label}: {name!a} is not an information object (X.681 15)"
            )
        if owner is not self or made.name != name:
            obj = owner._object(made.name, label)
        else:

            def read() -> _Object:
                cls = self._class_of(made.object_class, name)
                return self._object_of(made.object, cls, name, name)

            obj = self._once(self._object_units, name, f"object {name}", "X.681 11.2", read)
        self._read_objects[name] = obj
        return obj

    def _object_of(self, node, cls: _Class, name: str, label: str) -> _Object:
        """The object one of X.681 11.3's notations defines, of the class `cls`; one written in place
        is called `name`."""
        if isinstance(node, ast.BracedActual):
            return self._written_object(node, cls, name, label)
        held = self._denoted(node, label)
        if not isinstance(held, _Object):
            raise Asn1SemanticError(f"{label}: {held.name} is an object set, not an object")
        return _of_class(held, cls, label, "X.681 11.3")

    def _denoted(self, node, label: str) -> _Object | _Objects:
        """The object or the object set a notation without braces denotes (X.681 11.3, 12.10)."""
        if isinstance(node, ast.ParameterizedRef):
            return self._object_instance(node, label)
        if isinstance(node, (ast.ObjectFieldRef, ast.FieldValue)):
            return self._objects_from(node, label)
        held = self._read_objects.get(node) or self._read_sets.get(node)
        if held is not None:
            return held
        return self._object(node, label) if _names_a_value(node) else self._object_set(node, label)

    def _written_object(
        self, node: ast.BracedActual, cls: _Class, name: str, label: str
    ) -> _Object:
        """An object in braces, in the syntax of its class (X.681 11.4), called `name`. A field the
        text leaves out has its DEFAULT, if there is one (9.5 to 9.12)."""
        written = {
            setting.name: setting.value
            for setting in self._reparse(node.raw, "object", label, node.scope, cls)
        }
        obj = _Object(cls, name, self._shared.whose)
        self._spend(len(cls.fields))
        for f in cls.fields.values():
            if f.name in written:
                obj.settings[f.name] = (written[f.name], self)
            elif f.has_default:
                obj.settings[f.name] = (f.default, cls.home)
            elif not f.optional:
                raise Asn1SemanticError(
                    f"{label}: {f.name} is not set, and every object of {cls.name} has one "
                    f"(X.681 11.5)"
                )
        for f in cls.fields.values():
            if f.kind == "type" or f.type_field is not None:
                continue
            while f.name in obj.settings and f.name not in obj.cells:
                setting, owner = obj.settings[f.name]
                try:
                    with self._asking(obj.told_of(f)):
                        cell = owner._setting(cls, f, setting, f"{name}.{f.name}")
                except _EmptyColumn as problem:
                    _left_out(obj, f, problem)
                    continue
                obj.cells[f.name] = cell
                if f.governor is None:
                    obj.row[f.name] = cell
        content = [cls.identity]  # which object it is, by what it has
        for field_name, (setting, owner) in obj.settings.items():
            cell = obj.cells.get(field_name)
            if isinstance(cell, (_Object, _Objects)):
                content.append(f"{field_name} {cell.key}")
            elif cell is not None and not _told_by_its_text(cell):
                content.append(f"{field_name} {_key(cell)}")
            else:
                content.append(f"{field_name} {owner._called} {_key(setting)}")
        obj.key = _digest("\n".join(content))
        self._later(functools.partial(self._complete_at_hand, obj))
        return obj

    def _complete_at_hand(self, obj: _Object) -> None:
        """`_complete` of an object that is written, in place or under a name: it is held to X.681 in all that it says,
        whichever of its fields are used. What is out of reach is left, as an import no type uses is."""
        with contextlib.suppress(_NotAtHand):
            self._complete(obj)

    def _setting(self, cls: _Class, f: ast.ClassField, node, where: str):
        """What `node` sets a field of `cls` to that is no type, nor has one for its type (X.681 11.7)."""
        if f.kind == "object":
            return self._object_of(node, _governor_class(cls, f), where, where)
        if f.kind == "object-set":
            return self._objects_of(node, _governor_class(cls, f), where, where)
        return self._read_as(f, node, self._fixed_type(cls, f), where)

    def _read_as(self, f: ast.ClassField, node, kind: Asn1Type, where: str):
        """The value, or for a value set field the constraint its values meet, that `node` writes of
        the type `kind`."""
        kind = self._there(
            kind,
            f"{where}: {kind.name}, the type of the field, needs what the field has for its own "
            f"definition (X.681 11.2, 12.2)",
        )
        if f.kind == "value":
            return self.value(node, kind, where)
        return self._combined(kind, (self._set_written(node, where),), where)

    def _cell(self, obj: _Object, name: str):
        """What `obj` has in the field `name`, read if it is not yet; None for nothing."""
        if name in obj.cells or name not in obj.settings:
            return obj.cells.get(name)
        f, (node, owner) = obj.cls.fields[name], obj.settings[name]
        content = f"{name} {obj.key}"
        if content not in self._shared.fields:
            read = functools.partial(self._cell, obj, name)
            unit = _Unit(f"{obj.name}.{name}", read, whose=obj.told_of(f))
            self._shared.fields[content] = unit, {}
        unit, made = self._shared.fields[content]
        where = unit.name
        with self._asking(obj.whose):
            try:
                if where in made:
                    pass
                elif f.kind != "type":  # a value or a value set whose type another field has
                    with self._counted():
                        kind = self._type_field(obj, f, where)
                        made[where] = owner._read_as(f, node, kind, where)
                elif unit.held_up() is None:
                    with owner._entering(unit):
                        made[where] = owner._type(node, where)
            except _EmptyColumn as problem:
                _left_out(obj, f, problem)
                del self._shared.fields[content]  # it has another setting now, or none
                return self._cell(obj, name)
        if f.kind == "type":
            if where not in made:
                return owner._forward(where, made, unit, node)
            cell = self._followed(made[where])
            if isinstance(cell, Reference):
                return cell  # a type still being built, read again when it is not
            # a name for a type that was being built is a reference to it for good
            made[where] = cell
            obj.called[name] = _reference_name(node) or where
            obj.row.names[name] = _reference_itself(node)
            obj.row.notations[name] = owner._notation(node, where)
        obj.cells[name] = obj.row[name] = made[where]
        return made[where]

    def _type_field(self, obj: _Object, f: ast.ClassField, where: str) -> Asn1Type:
        """The type `obj` has for the field `f`, which is set, in the field that holds it (X.681 11.8,
        11.9). A field set to information from objects that have none is not set (15.13)."""
        kind = self._linked_cell(obj, f.type_field)
        if kind is None:
            node, owner = obj.settings[f.name]
            owner._hold_taken(node, where)
            raise Asn1SemanticError(
                f"{where}: it is set, and {f.type_field}, which has its type, is not "
                f"(X.681 {'11.8' if f.kind == 'value' else '11.9'})"
            )
        return kind

    def _hold_taken(self, node, label: str) -> None:
        """Hold a value or a value set taken from objects to be there to take (X.681 15.13)."""
        if isinstance(node, ast.FieldValue):
            self._taken_value(node, label)
        elif _takes_values(node):
            self._type(self._reparse(node.name, "type", label, node.scope), f"{label}.contained")

    def _linked_cell(self, obj: _Object, name: str):
        """`_cell` for a FieldName that goes through object fields (X.681 9.8)."""
        *links, last = name.split(".")
        for link in links:
            obj = obj.cells.get(link)
            if obj is None:
                return None
        return self._cell(obj, last)

    def _complete(self, obj: _Object) -> None:
        """Read what is left of `obj`, its types and the values that have one for their type. The
        types of the module are all built by now, so none of them is a reference to one that is not."""
        if obj.completed:
            return
        for name in list(obj.settings):
            self._cell(obj, name)
        row = {name: obj.row[name] for name in obj.cls.fields if name in obj.row}
        obj.row.clear()  # the tables hold this one
        obj.row.update(row)
        self._shared.rows.append((obj.row, obj.called))
        obj.completed = True

    # --- information object sets (X.681 12) ------------------------------------------------------

    def _object_set(self, name: str, label: str) -> _Objects:
        """The information object set `name` denotes (X.681 12.1)."""
        held = self._read_sets.get(name)
        if held is not None:
            return held
        made, owner = self.object_sets.get(name), self
        if made is None:
            made, owner = self._elsewhere(name, ast.ObjectSetAssignment) or (None, self)
        if made is None:
            raise self._unknown(
                name, label, f"{label}: {name!a} is not an information object set (X.681 12)"
            )
        if owner is not self or made.name != name:
            held = owner._object_set(made.name, label)
        else:

            def read() -> _Objects:
                cls = self._class_of(made.object_class, name)
                return self._objects_of(made.spec, cls, name, name)

            held = self._once(self._object_units, name, f"object set {name}", "X.681 12.2", read)
        self._read_sets[name] = held
        return held

    def _objects_of(self, spec: ast.ObjectSetSpec, cls: _Class, name: str, label: str) -> _Objects:
        """The set an ObjectSetSpec gives: its root and its additions (X.681 12.3), by X.680 50's set
        arithmetic, an object being itself by its content. A set that has a part in it, one that is
        taken away among them, makes it extensible when it is (X.681 12.5, X.680 50.9)."""
        numbers, extensible = itertools.count(1), spec.extensible

        def gather(node) -> dict[str, _Object]:
            nonlocal extensible
            if node is None:
                return {}
            if isinstance(node, ast.BracedActual):
                obj = self._written_object(node, cls, f"{name}.{next(numbers)}", label)
                return {obj.key: obj}
            if not isinstance(node, ast.SetOperation):
                held = self._denoted(node, label)
                if (
                    _objects_in(held) or not held.extensible
                ):  # RFC 5958 has `{...}` of another class
                    _of_class(held, cls, label, "X.681 12.10")
                extensible = extensible or getattr(held, "extensible", False)
                self._spend(len(_objects_in(held)))
                return {obj.key: obj for obj in _objects_in(held)}
            found, *others = map(gather, node.parts)
            for other in others:
                if node.op == "|":
                    for key in other:
                        found.setdefault(key, other[key])
                else:
                    wanted = node.op == "^"
                    found = {key: found[key] for key in found if (key in other) == wanted}
            return found

        objects = gather(ast.SetOperation("|", (spec.root, spec.additions)))
        self._spend(len(objects) * max(len(cls.unique) - 1, 0))
        held = _Objects(cls, name, tuple(objects.values()), extensible)
        self._hold_identifiers(held, label)
        return held

    def _hold_identifiers(self, held: _Objects, label: str) -> None:
        """X.681 9.7: a value of a UNIQUE field is one object's among the objects of a set. A value that may have
        several forms, as a time has its texts, is told by its DER."""
        for name in held.cls.unique:
            told = [obj for obj in held.objects if name in obj.cells]
            if len(told) < 2:
                continue
            kind = self._fixed_type(held.cls, held.cls.fields[name])
            key = _key if _told_apart(kind) else functools.partial(_der_key, kind)
            first: dict[str | bytes, _Object] = {}
            for obj in told:
                other = first.setdefault(key(obj.cells[name]), obj)
                if other is not obj:
                    raise Asn1SemanticError(
                        f"{label}: {other.name} and {obj.name} have one value in {name}, which is "
                        f"UNIQUE (X.681 9.7)"
                    )

    # --- information from objects (X.681 15) ------------------------------------------------------

    def _column_of(self, node, label: str, *wanted: str) -> _Column:
        """What `node`, a reference to a field of an object or of an object set, denotes, which is to
        be one of `wanted` (X.681 15.5)."""
        held = self._denoted(node.object, label)
        text = ".".join((held.name, *node.fields))
        cls, f, sets = self._field(held.cls, ".".join(node.fields), f"{label}: {text}")
        objects, extensible = self._linked(held, node.fields[:-1])
        column = _Column(cls, f, objects, isinstance(held, _Object) and not sets, extensible, text)
        if column.means is None:
            field = "a type" if f.kind == "type" else f"a variable-type {f.kind.replace('-', ' ')}"
            raise Asn1SemanticError(
                f"{label}: {text}: {field} field of {'an object' if column.single else 'a set'} gives "
                f"nothing (X.681 15.5, 15.11)"
            )
        if column.means not in wanted:
            raise Asn1SemanticError(
                f"{label}: {text} is {column.means}, and {' or '.join(wanted)} is needed here "
                f"(X.681 15.5)"
            )
        return column

    def _type_from(self, node: ast.ObjectFieldRef, label: str) -> Asn1Type:
        """The type an object has in a type field; or the values objects have in a value or a value set
        field, which are the type of that field under a table constraint (X.681 15.7, 15.8)."""
        column = self._column_of(node, label, "a type", "a value set")
        cells = [self._cell(obj, column.field.name) for obj in column.objects]
        cells = [cell for cell in cells if cell is not None]
        if not cells and not column.extensible:
            raise column.empty(label)
        if column.field.kind == "type":
            return cells[0]
        return self._with_column(
            self._fixed_type(column.cls, column.field), cells, column.extensible, label
        )

    def _objects_from(self, node, label: str) -> _Object | _Objects:
        """The object an object field of an object holds, or the union of what such a field, or an object
        set field, holds for each of a set's objects (X.681 15.10), which may be empty (15.12)."""
        column = self._column_of(node, label, "an object", "an object set")
        cells = [obj.cells.get(column.field.name) for obj in column.objects]
        if column.means == "an object":
            if not cells or cells[0] is None:
                raise column.empty(label)
            return cells[0]
        objects: dict[str, _Object] = {}
        self._spend(sum(len(_objects_in(cell)) for cell in cells))
        for obj in (obj for cell in cells for obj in _objects_in(cell)):
            objects.setdefault(obj.key, obj)
        extensible = column.extensible or any(getattr(cell, "extensible", False) for cell in cells)
        governor = _governor_class(column.cls, column.field)
        return _Objects(governor, column.text, tuple(objects.values()), extensible)

    def _field_value(self, node: ast.FieldValue, built: Asn1Type, label: str):
        """The value an object has in a value field (X.681 15.1), read with that object, of a type whose
        values are ones of `built` (X.680 C.6.1)."""
        column, obj, cell = self._taken_value(node, label)
        f = column.field
        governor = (
            self._linked_cell(obj, f.type_field)
            if f.type_field
            else self._fixed_type(column.cls, f)
        )
        self._hold_mapping(column.text, governor, built, label)
        return cell

    def _taken_value(self, node: ast.FieldValue, label: str) -> tuple:
        """The column `node` names of an object, that object, and the value it has there."""
        column = self._column_of(node, label, "a value")
        for obj in column.objects:  # one, or none where a link on the way is not set
            cell = self._cell(obj, column.field.name)
            if cell is not None:
                return column, obj, cell
        raise column.empty(label)

    # --- the types of a class's fields, and associated tables (X.681 13, 14) ----------------------

    def _open_type(
        self, node: ast.OpenTypeNode, label: str, around: _Level | None = None
    ) -> Asn1Type:
        """`ANY [DEFINED BY x]`; the type of a class's field, `CLASS.&field` (X.681 14); or the type a
        field of an object set gives, `Set.&field` (15.8), which reads the same.

        A type field, and a value or value set field whose type is one, is an open type. A value field
        with a type of its own is that type and no open one: lowering it to an open type would throw
        away information the module supplied and turn a checkable OBJECT IDENTIFIER into opaque
        octets."""
        if node.object_class is None:
            governed = f" DEFINED BY {node.governed_by}" if node.governed_by else ""
            return OpenType(f"ANY{governed}")
        if self._class(node.object_class) is None and self._has_objects(
            node.object_class, _OBJECT_SET
        ):
            if node.table is not None:
                raise Asn1SemanticError(
                    f"{label}: a table constraint is one on a field of a class, and "
                    f"{node.object_class} is an object set (X.682 10.1)"
                )
            fields = tuple(node.field.split("."))
            return self._type_from(ast.ObjectFieldRef(node.object_class, fields), label)
        cls = self._class_of(node.object_class, label)
        holder, f, _ = self._field(cls, node.field, label)
        if f.governor is not None:
            raise Asn1SemanticError(
                f"{label}: {cls.name}.{node.field} is an "
                f"{'object' if f.kind == 'object' else 'object set'} field, and the type of a field "
                f"is that of one with values or a type (X.681 14.5)"
            )
        held, relation = None, {}
        if node.table is not None:
            held = self._table_for(node.table, cls, label)
            relation = self._relation(node.table, cls, held, around, label)
        path = node.field.removesuffix(f.name)  # "&link." for each link on the way
        columns = relation.get("governing_fields", ())
        if f.type is not None:
            built = self._fixed_type(holder, f)
            if held is None:
                return built
            objects, extensible = self._linked(held, node.field.split(".")[:-1])
            cells = [self._cell(obj, f.name) for obj in objects]
            cells = [cell for cell in cells if cell is not None]
            if relation:
                table = self._spread(held, (node.field, *columns))
                relation = {"table_relation": Relation(table, node.field, **relation)}
            return self._with_column(built, cells, extensible, label, relation)
        built = OpenType(
            f"{cls.name}{node.field}",  # alike whether or not the reference names the class's module
            field=path + (f.type_field or f.name),
            value_field=node.field if f.type_field else None,
        )
        if held is None:
            return built
        table = self._spread(held, (built.field, built.value_field, *columns))
        return replace(built, table=table, **relation)

    def _relation(
        self, table: ast.TableConstraintNode, cls: _Class, held: _Objects, around, label: str
    ) -> dict:
        """What the at-notations of a component relation constraint name (X.682 10.7), for the type that has it
        (`OpenType.governing`, `Relation`): the way down to each referenced component, how many SEQUENCE and
        SET types up it begins, and the field each is of, whose column its value is looked for in."""
        named = [self._referenced(at, cls, held, around, label) for at in table.at_notations]
        if not named:
            return {}
        levels, paths, fields = zip(*named)
        levels = levels if any(levels) else ()
        return {"governing": paths, "governing_fields": fields, "governing_levels": levels}

    def _referenced(
        self, at: str, cls: _Class, held: _Objects, around: _Level | None, label: str
    ) -> tuple[int, tuple[str, ...], str]:
        """The referenced component `at` names from a component of `cls` constrained by `held`, `around`
        which is what encloses it: how many SEQUENCE and SET types up the innermost one with both of them
        is, the names that lead down from there, and the field of the class it is of."""
        names = at.lstrip("@.").split(".")
        dots = len(at) - len(at.lstrip("@.")) - 1
        way: list[_Level] = []  # from the innermost out
        while around is not None:
            way.append(around)
            around = around.outer
        structures = [
            k
            for k, level in enumerate(way)
            if isinstance(level.node, (ast.SequenceType, ast.SetType))
        ]
        if not structures:
            raise Asn1SemanticError(
                f"{label}: an at-notation is for a component within a SEQUENCE or SET (X.682 10.10)"
            )
        if dots:  # 10.10 b), and else a): the outermost one that has components
            here = structures[0] + dots - 1
        else:
            here = max(k for k, level in enumerate(way) if not _is_a_list(level.node))
        if here >= len(way) or _is_a_list(way[here].node):
            raise Asn1SemanticError(
                f"{label}: {at} goes up to no SEQUENCE, SET or CHOICE (X.682 10.10)"
            )
        said = f"{label}: {at}"
        # As long as the names lead down the way to the referencing component, the two are in one structure.
        while True:
            level, name = way[here], names[0]
            item = self._item(level.items, name, level.node, level.label, said)
            if not (
                len(names) > 1
                and here
                and level.name == name
                and _beneath(item.type) is way[here - 1].node
            ):
                break
            here -= 1
            del names[0]
        if isinstance(level.node, ast.ChoiceType) and level.name != name:
            raise Asn1SemanticError(
                f"{said}: {name} and {level.name} are alternatives of one CHOICE, and a value has "
                f"only one of them (X.682 10.14)"
            )
        # From there on the names lead down by themselves, through what a reference names too.
        owner = self
        for before, name in itertools.pairwise(names):
            body = owner._written(item.type, said, 0, "a SEQUENCE, SET or CHOICE", name=before)
            node, owner = body.node, body.owner
            if not isinstance(node, (ast.SequenceType, ast.SetType, ast.ChoiceType)):
                raise Asn1SemanticError(
                    f"{said}: {before} is no SEQUENCE, SET or CHOICE, and has no {name} (X.682 10.8)"
                )
            item = self._item(owner._items_of(node, said), name, node, before, said)
        field = owner._hold_referenced(item, names[-1], cls, held, said)
        if len(names) == 1 and level.name == names[0]:
            raise Asn1SemanticError(
                f"{said}: {names[0]} is the component this constraint is on, and a relation is with others "
                f"(X.682 3.4.1)"
            )
        return structures.index(here), tuple(names), field

    @staticmethod
    def _item(items: dict, name: str, node, of: str, said: str) -> ast.ComponentNode:
        """The component, or the alternative, `name` of the structure `node` (X.682 10.9)."""
        if name not in items:
            what = "alternative" if isinstance(node, ast.ChoiceType) else "component"
            raise Asn1SemanticError(f"{said}: {of} has no {what} {name} (X.682 10.9)")
        return items[name]

    def _items_of(self, node, label: str) -> dict[str, ast.ComponentNode]:
        """The components of a SEQUENCE or SET this module writes, those it includes among them, or the
        alternatives of a CHOICE, by their names."""
        known = self._read_items.get(id(node))
        if known is None:
            nodes = node.alternatives if isinstance(node, ast.ChoiceType) else node.components
            if any(isinstance(item, ast.ComponentsOf) for item in _unbracketed(nodes)):
                with self._counted(again=True):
                    nodes = self._components_of(nodes, type(node), label, _NOWHERE)
            known = self._read_items[id(node)] = node, _by_name(nodes)
        return known[1]

    def _hold_referenced(
        self, item: ast.ComponentNode, name: str, cls: _Class, held: _Objects, said: str
    ) -> str:
        """X.682 10.15 of a referenced component this module writes: its type is that of a field of `cls` that
        has a value or a value set, constrained by the object set `held`. That field."""
        body = self._written(item.type, said, 0, "a field's", name=name, field=True)
        node, owner, of = body.node, body.owner, None
        if isinstance(node, ast.OpenTypeNode) and node.object_class is not None:
            of = owner._class(node.object_class)
        if of is None:
            raise Asn1SemanticError(
                f"{said}: {name} is of no field of {cls.name}, as a referenced component is "
                f"(X.682 10.15)"
            )
        if of.identity != cls.identity:
            theirs, ours = of.name, cls.name
            if theirs == ours:
                theirs, ours = of.identity, cls.identity
            raise Asn1SemanticError(
                f"{said}: {name} is of a field of {theirs}, not of {ours} (X.682 10.15)"
            )
        _, f, _ = owner._field(of, node.field, said)
        if f.kind not in ("value", "value-set"):
            raise Asn1SemanticError(
                f"{said}: {name} is of {node.field}, which is no value or value set field "
                f"(X.682 10.15)"
            )
        if node.table is None or owner._table_for(node.table, of, said).key != held.key:
            raise Asn1SemanticError(
                f"{said}: {name} is not constrained by {held.name}, as a referenced component is "
                f"(X.682 10.15)"
            )
        if f.type is None:
            raise Asn1SemanticError(
                f"{said}: the type of {name}, {node.field}, is what {f.type_field} holds, and a "
                f"relation with one is not read by this compiler (X.682 10.19)"
            )
        return node.field

    def _table_for(self, node: ast.TableConstraintNode, cls: _Class, label: str) -> _Objects:
        """The object set a table constraint on a field of `cls` names, or writes in place (X.682
        10.3), which is of that class (10.4)."""
        if node.spec is None:
            held = self._object_set(node.object_set, label)
        else:
            name = self._synthetic("Spec", f"{cls.identity} {_key(node.spec)}")
            held = self._read_sets.get(name)
            if held is None:
                with self._counted():
                    held = self._objects_of(node.spec, cls, cls.name, label)
                self._read_sets[name] = held
        _of_class(held, cls, label, "X.682 10.4")
        if not held.objects and not held.extensible:
            raise Asn1SemanticError(
                f"{label}: a table constraint's object set is empty (X.681 12.3, 15.12)"
            )
        return held

    def _with_column(
        self, built: Asn1Type, cells, extensible: bool, label: str, relation: dict | None = None
    ) -> Asn1Type:
        """`built`, the type of a field that has a value or a value set, whose values are to be in a column of an
        associated table (X.682 10.6 b). This rides on `table_values`, NOT `constraint` -- X.691
        10.3.4 makes a table constraint invisible to PER, so narrowing `constraint` here would change
        the field's encoded WIDTH from a constraint the encoder is required not to see."""
        built = self._followed(built)
        if isinstance(built, Reference):
            return self._once_built(
                built, lambda t: self._with_column(t, cells, extensible, label, relation)
            )
        if isinstance(built, OpenType):  # ANY: no value of it is told from another here
            return built
        if built.table_values is not None and not built.table_extensible:
            # A field whose own type is taken from an object set: a value is in both columns.
            known = built.table_values
            if not extensible:
                self._spend(_look_ups(known) * _look_ups(cells))
            cells = known if extensible else _cells_shared(known, cells, _told_apart(built))
            extensible = False
        held = {"table_values": tuple(cells), "table_extensible": extensible, **(relation or {})}
        return derived(built, **held)

    def _linked(self, held: _Object | _Objects, links) -> tuple[list[_Object], bool]:
        """The objects that `links`, names of object and object set fields, lead to from `held` one after
        another, and whether there may be others: an extensible set's (X.681 15.3)."""
        cells, extensible = [held], getattr(held, "extensible", False)
        for link in (*links, None):
            self._spend(sum(len(_objects_in(cell)) for cell in cells))
            objects = [obj for cell in cells for obj in _objects_in(cell)]
            if link is not None:
                cells = [obj.cells.get(link) for obj in objects]
                extensible = extensible or any(getattr(cell, "extensible", False) for cell in cells)
        return objects, extensible

    def _use(self, held: _Objects) -> ObjectSetTable:
        """The associated table of an object set (X.681 13), which a type is now to hold. Its rows are
        the objects' own, and have their types once the module's are built (`_finish`): one of
        them may be the type being built here."""
        if held.table is None:
            held.table = _table_of(held, tuple(obj.row for obj in held.objects))
        if not held.completed:

            def complete():
                for obj in held.objects:
                    self._complete(obj)
                held.completed = True

            self._later(complete)
        return held.table

    def _spread(self, held: _Objects, columns) -> ObjectSetTable:
        """The associated table of `held` with those of `columns` that belong to linked objects, named
        `&link.&field` (X.681 13.2 b). A table with every such column has no end where a class is
        linked to itself (13.2 NOTE), and what a link nothing names holds is no reason for a row."""
        table = self._use(held)
        chains = tuple(sorted({column for column in columns if column and "." in column}))
        if not chains:
            return table
        wide = self._shared.wide.get((held.key, chains))
        if wide is None:
            wide = self._shared.wide[held.key, chains] = _table_of(held, ())
            self._later(lambda: self._fill(wide, held, chains))
        return wide

    def _fill(self, wide: ObjectSetTable, held: _Objects, chains: tuple[str, ...]) -> None:
        """The rows of a table with columns of linked objects (X.681 13.4 b): each object's, once for
        each row of what its links hold. A link that is not set leaves the row, its cells empty; one
        that holds an empty set leaves none."""
        extensible, asked = held.extensible, 0

        def hold(count: int) -> None:
            if count > _MAX_ROWS:
                raise Asn1SemanticError(
                    f"{held.name}: its associated table with the columns of linked objects takes "
                    f"more than {_MAX_ROWS} rows to make"
                )

        def rows(obj: _Object, names, links: dict) -> list[dict]:
            """The rows `obj` gives, of its own columns `names` and of those that its `links` are to give: each
            cell with what its type is called, and with how it is written (`Row.names`, `Row.notations`)."""
            nonlocal extensible, asked
            asked += 1 + len(names) + len(links)
            self._complete(obj)
            said = obj.called, obj.row.names, obj.row.notations
            found = [
                {
                    name: (obj.row[name], *(each.get(name) for each in said))
                    for name in names
                    if name in obj.row
                }
            ]
            for link, wanted in links.items():
                cell = obj.cells.get(link)
                if cell is None:
                    continue
                extensible = extensible or getattr(cell, "extensible", False)
                more = []
                for other in _objects_in(cell):
                    more += rows(other, wanted.own, wanted.links)
                    hold(len(more) * len(found))  # before they are made
                found = [
                    {**row, **{f"{link}.{name}": cell for name, cell in each.items()}}
                    for row in found
                    for each in more
                ]
            return found

        filled, links = [], _by_link(chains)
        for obj in held.objects:
            self._complete(obj)
            filled += rows(obj, list(obj.row), links)
            hold(len(filled))
        self._spend(asked + sum(map(len, filled)))
        made = []
        for row in filled:
            cells, called, *written = (
                {name: each[at] for name, each in row.items()} for at in range(4)
            )
            names, notations = (
                {name: each for name, each in of.items() if each is not None} for of in written
            )
            made.append(Row(cells, names, notations))
            self._shared.rows.append((made[-1], called))
        object.__setattr__(wide, "rows", tuple(made))
        object.__setattr__(wide, "extensible", extensible)

    def _instance_of(self, node: ast.InstanceOf, label: str) -> Asn1Type:
        """X.681 Annex C: `INSTANCE OF Class` is the SEQUENCE of C.7 with the tag of C.4, and under a
        table constraint that of X.682 Annex A."""
        cls = self._class_of(node.object_class, label)
        if cls.identity != "TYPE-IDENTIFIER":
            raise Asn1SemanticError(
                f"{label}: INSTANCE OF is of a class that is TYPE-IDENTIFIER, and {cls.name} is "
                f"another one (X.681 C.1)"
            )
        chosen = node.table and replace(node.table, at_notations=("@.type-id",))
        named = ast.OpenTypeNode(None, node.object_class, "&id", node.table)
        held = ast.OpenTypeNode(None, node.object_class, "&Type", chosen)
        held = ast.SequenceType(
            (
                ast.ComponentNode("type-id", named),
                ast.ComponentNode("value", ast.Tagged("", 0, held, "EXPLICIT")),
            )
        )
        built = replace(self._type(held, label), extensible=False)
        return self._with_tag(built, TagClass.UNIVERSAL, int(Universal.EXTERNAL), False)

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
        try:
            template, owner, bindings = self._instance(node, ast.TypeAssignment, "a type", label)
        except _Wait as waiting:
            return self._instantiated_later(node, label, waiting)
        return owner._lower_instance(template, bindings, label)

    def _instantiated_later(
        self, node: ast.ParameterizedRef, label: str, waiting: _Wait
    ) -> Reference:
        """A reference to the type of `node`, one of whose actual parameters is a value of a type that is still
        being read, and with it all that tells which instance it is."""
        name, registry = f"{_reference(node)}{{...}}", {}
        needs, whose = (waiting.unit, waiting.problem), self._shared.whose
        unit = _Unit(name, inside=self._shared.inside, needs=needs, whose=whose)

        def read() -> None:
            if not unit.done:
                with self._doing(unit):
                    found = self._instance(node, ast.TypeAssignment, "a type", label)
                    template, owner, bindings = found
                    registry[name] = owner._lower_instance(template, bindings, label)

        unit.read = read
        self._later(read)
        return self._forward(name, registry, unit, node)

    def _instance(self, node: ast.ParameterizedRef, kinds, what: str, label: str) -> tuple:
        """What a parameterized reference used where `what` is required is an instance of (X.683 9.2 to
        9.8): the template, which assigns one of `kinds`, the lowerer of its module, and what its
        dummies stand for there. A reference read again, or one written like it, is what it was found to be, which
        is known while the types of its actuals are built."""

        def held(body):
            if not isinstance(body, kinds):
                raise Asn1SemanticError(
                    f"{label}: {node.name} is a parameterized {_CALLED[type(body)]}, used where "
                    f"{what} is required (X.683 9.2)"
                )

        known = self._known_instances.get(id(node))
        if known is None:
            written = _brief(_key(node))
            known = self._written_instances.get(written)
        if known is not None:
            self._known_instances[id(node)] = node, *known[1:]
            template, owner, bindings = known[1:]
            held(template.body)
            return template, owner, bindings
        template, owner = self._template(node, label)
        self._check_arity(template, node, label)
        if getattr(template.body, "object_class", None) not in template.params:
            held(template.body)
        with self._counted():
            bindings = self._bound(owner, template, node, label)
        body = _made(template.body, bindings)
        held(body)
        template = replace(template, body=body)
        known = self._known_instances[id(node)] = node, template, owner, bindings
        self._written_instances[written] = known
        return template, owner, bindings

    def _bound(
        self,
        owner: "Lowerer",
        template,
        node: ast.ParameterizedRef,
        label: str,
        partly: list | None = None,
    ) -> dict:
        """What the dummies of `template`, which `owner` has, stand for in the reference `node`
        written here: an actual for a template of another module is lowered first (§9.8). For `partly`
        see `_bind`."""
        if owner is not self:
            lowered = self._prelower_all(owner, template, node, label, partly)
            return owner._bind(template, lowered, label, partly)
        return self._bind(template, dict(zip(template.params, node.actuals)), label, partly)

    def _partly_bound(self, node: ast.ParameterizedRef) -> tuple | None:
        """The type that `node` is an instance of, as it is written with its actuals that are types, classes and
        objects, the lowerer that reads it, the key of those, and why any of them has to wait: which kind of
        type it is depends on no value and on no set (`_reads_as`). None for a reference to none, which is
        refused where it is lowered."""
        label, waits = "X.683 9.7", []
        try:
            template, owner = self._template(node, label)
            self._check_arity(template, node, label)
            bindings = self._bound(owner, template, node, label, waits)
            body = _made(template.body, bindings)
        except (Asn1SemanticError, Asn1SyntaxError):
            return None
        if not isinstance(body, ast.TypeAssignment):
            return None
        return _substitute(body.type, bindings), owner, _instance_key(template, bindings), waits

    def _check_arity(self, template, node, label: str) -> None:
        if len(node.actuals) != len(template.params):
            raise Asn1SemanticError(
                f"{label}: {node.name} takes {len(template.params)} parameter(s), "
                f"{len(node.actuals)} supplied (X.683 9.6)"
            )

    def _template(self, node: ast.ParameterizedRef, label: str):
        """The parameterized assignment a reference names, and the lowerer of its module, which refuses
        one that is none (X.683 8)."""
        found = self._parameterized(_reference(node))
        if found is None:
            raise self._unanswered(
                _reference(node),
                label,
                f"{label}: {_reference(node)!a} is referenced with actual parameters but is not a "
                f"parameterized assignment of this module or of a module it imports (X.683 9.2)",
            )
        template, owner = found
        with self._asking(owner):
            owner._hold_template(template)
        return template, owner

    def _parameterized(self, name: str):
        """The parameterized assignment `name` denotes, with the lowerer of its module, or None."""
        if name in self.parameterized:
            return self.parameterized[name], self
        return self._elsewhere(name, ast.ParameterizedAssignment)

    def _is_template(self, name: str) -> bool:
        """Whether `name` is known to be of a parameterized assignment: one at hand, or one IMPORTS writes
        with braces (X.683 9.1). A name of two things is taken for one, which the reference is refused for."""
        module, _dot, plain = name.rpartition(".")
        try:
            if self._parameterized(name) is not None:
                return True
        except Asn1SemanticError:
            return True
        return any(module in ("", each) for each in self.index.braced(plain))

    def _may_be_template(self, name: str, unsure: list[str]) -> bool:
        """`_is_template`, and of a name whose module is not at hand, which alone could say, that it may be: it is one
        of the `unsure`."""
        if self._is_template(name):
            return True
        absent = self._absent(name) is not None
        if absent:
            unsure.append(name)
        return absent

    # --- what a parameterized assignment is (X.683 8) ------------------------------------------

    def _hold_template(self, template: ast.ParameterizedAssignment) -> None:
        """Hold a parameterized assignment of this module to what X.683 8 says of it whatever its actuals
        are. Whether the notation in it is right for what a dummy stands for is asked of each instance
        (8.2 NOTE 2)."""
        if template.name not in self.index.held:
            self.index.held[template.name] = self._uses_held(template)

    def _uses_held(self, template: ast.ParameterizedAssignment) -> dict[str, tuple[str, ...]]:
        """What the uses of each dummy of `template` let it stand for, each held to agree (X.683 8)."""
        name, params, body = template.name, template.params, template.body
        governors = dict(zip(params, template.governors or (None,) * len(params)))
        place: dict[str, int] = {}
        for index, dummy in enumerate(params):
            if place.setdefault(dummy, index) != index:
                raise Asn1SemanticError(f"{name} has two dummies {dummy} (X.683 8.4)")
        for dummy in params:
            if governors[dummy] is None and _names_a_value(dummy):
                raise Asn1SemanticError(
                    f"{name}: dummy {dummy} stands for a value or an object, and has no governor "
                    f"(X.683 8.3)"
                )
        used: set[str] = set()  # by a governor or an exception specification
        for dummy, governor in governors.items():
            for other in sorted(_uses(governor, place), key=place.__getitem__):
                if other == dummy:
                    raise Asn1SemanticError(
                        f"{name}: dummy {dummy} is governed by itself (X.683 8.11)"
                    )
                if governors[other] is not None:
                    raise Asn1SemanticError(
                        f"{name}: dummy {dummy} is governed by {other}, which has a governor of its "
                        f"own (X.683 8.9)"
                    )
                used.add(other)
        if isinstance(body, ast.ValueAssignment) and isinstance(body.value, ast.BracedActual):
            self._reparse(body.value.raw, "value", name)  # which it is not (`_read_at_last`)
        if isinstance(body, ast.TypeAssignment) and isinstance(body.type, ast.Constrained):
            for held in body.type.constraints:
                if isinstance(held, ast.BracedActual):
                    self._reparse(held.raw, "value-set", name)
        alone = _right_side(body)
        if alone in params and not (
            isinstance(body, ast.ValueAssignment) and self._has_item(body.type, alone, params)
        ):
            raise Asn1SemanticError(f"{name} is assigned its dummy {alone} alone (X.683 8.10)")
        for text in template.exceptions:
            used.update(_named_in(text, place) or ())
        values = list(_typed_values(body))
        fits, uses = {}, _uses(body, place)
        for dummy in params:
            kinds = self._kinds(dummy, governors[dummy])
            fits[dummy] = tuple(kind for kind in kinds if kind in uses.get(dummy, kinds))
            if not fits[dummy] or (
                fits[dummy] == (_OBJECT,)
                and any(
                    value == dummy and self._has_item(kind, value, params) is False
                    for kind, value in values
                )
            ):
                raise Asn1SemanticError(
                    f"{name}: the uses of dummy {dummy} do not agree with one another, or not with "
                    f"its governor (X.683 8.5)"
                )
            if dummy not in uses and dummy not in used:
                raise Asn1SemanticError(f"{name}: dummy {dummy} is not used (X.683 8.6)")
        self._hold_recursion(template)
        return fits

    def _kinds(self, dummy: str, governor) -> tuple[str, ...]:
        """What a dummy may stand for (X.683 8.3), by its spelling and by what governs it, where that is
        known to be a type or a class."""
        if governor is None:
            return _TYPE, _CLASS
        a_class = (
            self._is_class(_reference(governor)) if isinstance(governor, ast.TypeRef) else False
        )
        value, held = (_VALUE, _OBJECT) if _names_a_value(dummy) else (_VALUE_SET, _OBJECT_SET)
        return (value, held) if a_class is None else (held,) if a_class else (value,)

    def _has_item(self, node, name: str, dummies) -> bool | None:
        """Whether `name` is an item or a number of the type written as `node` in a template that has
        `dummies`, and so no reference where a value of the type is written (X.680 19.12, 20.11). None
        where an instance alone can say."""
        node, owner, seen = _beneath(node), self, set()
        if _alone(node) in dummies:
            return None
        while isinstance(node, ast.TypeRef):
            body = (
                None
                if node.module not in (None, owner.node.name)
                else owner.assignments.get(node.name)
            )
            if body is None:
                found = owner._elsewhere(_reference(node), ast.TypeAssignment)
                if found is None:
                    return None
                body, owner = found[0].type, found[1]
            if id(body) in seen:
                return None
            seen.add(id(body))
            node = _beneath(body)
        if isinstance(node, ast.Builtin):
            items = () if node.name == "BIT STRING" else (*node.named, *node.extension_named)
            return any(item.name == name for item in items)
        listed = (ast.SequenceType, ast.SetType, ast.ChoiceType, ast.SequenceOfType, ast.SetOfType)
        return False if isinstance(node, listed) else None

    def _hold_recursion(self, template: ast.ParameterizedAssignment) -> None:
        """What X.683 8.6 to 8.8 and 8.11 say of a parameterized assignment that leads back to itself, by
        references with actual parameters and, a type, by any."""
        name, body, dummies = template.name, template.body, frozenset(template.params)
        if self._template_cycles is None:
            self._template_cycles = _cycles(
                {
                    each.name: tuple(
                        dict.fromkeys(
                            ref.name
                            for ref in _with_actuals((each.governors, each.body))
                            if ref.module is None and ref.name in self.parameterized
                        )
                    )
                    for each in self.parameterized.values()
                }
            )
        around = self._template_cycles.get(name, ())

        def back(notation) -> list[ast.ParameterizedRef]:
            return [
                ref for ref in _with_actuals(notation) if ref.module is None and ref.name in around
            ]

        for dummy, governor in zip(template.params, template.governors):
            if back(governor) or (name, dummy) in self._governed_by_their_own():
                raise Asn1SemanticError(
                    f"{name}: the governor of dummy {dummy} needs {name} itself (X.683 8.11)"
                )
        of_values = (ast.ValueAssignment, ast.ObjectAssignment, ast.ObjectSetAssignment)
        if around and isinstance(body, of_values):
            raise Asn1SemanticError(
                f"{_CALLED[type(body)]} {name} is defined in terms of itself (X.683 8.6)"
            )
        for ref in back(body):
            for actual in ref.actuals:
                if _alone(actual) not in dummies and _uses(actual, dummies):
                    raise Asn1SemanticError(
                        f"{name}: {ref.name} leads back to it, and has an actual that holds a dummy "
                        f"among other notation (X.683 8.7)"
                    )
        if self._endless_templates is None:
            self._endless_templates = self._without_end()
        if name in self._endless_templates:
            raise Asn1SemanticError(
                f"{_CALLED[type(body)]} {name} leads back to itself, and neither through what is "
                f"OPTIONAL nor through a choice with an alternative that does not (X.683 8.8)"
            )

    def _governed_by_their_own(self) -> frozenset[tuple[str, str]]:
        """The parameterized assignments of this module, each with a dummy of it whose governor is a type that
        holds one of that assignment (X.683 8.11): by the definitions that the types written in it name, as they
        are written, in whichever module. A dummy's name in its own assignment names none, and what
        the field of a class has for its type is not followed."""
        if self._circular_governors is not None:
            return self._circular_governors
        held: dict[tuple[int, str], tuple] = {}  # each definition, its lowerer and its dummies

        def named(at: Lowerer, notation, dummies) -> list[tuple[int, str]]:
            """The definitions that the types in `notation`, which `at` reads, name."""
            found = []
            for ref in _types_held(notation):
                if ref.module is None and ref.name in dummies:
                    continue
                made, own = None, ref.module in (None, at.node.name)
                with contextlib.suppress(Asn1SemanticError):  # a name of two, which its use refuses
                    if isinstance(ref, ast.ParameterizedRef):
                        made = at._parameterized(_reference(ref))
                    elif own and ref.name in at.assignments:
                        made = at.assignments[ref.name], at
                    else:
                        made = at._elsewhere(_reference(ref), ast.TypeAssignment)
                if made is not None:
                    step = id(made[1]), ref.name
                    held.setdefault(step, (*made, getattr(made[0], "params", ())))
                    found.append(step)
            return found

        governed = {
            (each.name, dummy): named(self, governor, each.params)
            for each in self.parameterized.values()
            for dummy, governor in zip(each.params, each.governors)
        }
        graph: dict[tuple[int, str], tuple] = {}
        waiting = [step for steps in governed.values() for step in steps]
        while waiting:
            step = waiting.pop()
            if step not in graph:
                notation, at, dummies = held[step]
                if isinstance(notation, ast.ParameterizedAssignment):
                    notation = notation.governors, notation.body
                graph[step] = tuple(dict.fromkeys(named(at, notation, dummies)))
                waiting.extend(graph[step])
        around = _cycles(graph)
        self._circular_governors = frozenset(
            (name, dummy)
            for (name, dummy), steps in governed.items()
            for step in steps
            if (id(self), name) in around and around.get(step) is around[id(self), name]
        )
        return self._circular_governors

    def _without_end(self) -> frozenset[str]:
        """The parameterized types and classes of this module of which each instance needs another of the
        same (X.683 8.8), by the definitions of this module."""
        defined = {
            each.name: (_defines(each.body), frozenset(each.params))
            for each in self.parameterized.values()
        }
        defined.update({name: (node, ()) for name, node in self.assignments.items()})

        def needs(name: str, leads) -> bool:
            node, hidden = defined[name]
            return _needs(
                node,
                lambda ref: (
                    ref.module is None
                    and ref.name in defined
                    and ref.name not in hidden
                    and leads(ref.name)
                ),
            )

        needed_by: dict[str, dict[str, None]] = {name: {} for name in defined}
        for name in defined:
            needs(name, lambda other, name=name: needed_by[other].setdefault(name))
        around = _cycles({name: tuple(by) for name, by in needed_by.items()})
        endless, waiting = set(around), list(around)

        def needs_its_own(name: str) -> bool:
            """Whether it needs one of its own circle that is not known to have an end."""
            return needs(name, lambda other: other in endless and around[other] is around[name])

        def comes_back(start: str) -> bool:
            back, waiting = {start}, [start]  # what holds one of `start` in each of its values
            while waiting:
                for name in needed_by[waiting.pop()]:
                    if name in endless and needs(name, back.__contains__):
                        if name == start:
                            return True
                        if name not in back:
                            back.add(name)
                            waiting.append(name)
            return False

        while waiting:
            name = waiting.pop()
            if name in endless and not needs_its_own(name):
                endless.discard(name)
                waiting.extend(other for other in needed_by[name] if other in endless)
        return frozenset(
            name for name in self.parameterized if name in endless and comes_back(name)
        )

    def _child(self, module) -> "Lowerer":
        """The lowerer of an imported module, so its templates lower in its own environment. One that is lowered beside
        this one has its own; and of one that is lowered already there is one for all that is read of it for the module
        that this works for, whichever way that comes there."""
        if isinstance(module, _Sibling):
            return module.lowerer
        children = self.lowered_for._children
        if id(module) not in children:
            child = Lowerer(module.node, module.imports, self._shared, module.index)
            child.lowered_for, child.types = self.lowered_for, module.module.types
            children[id(module)] = child
        return children[id(module)]

    def _governor(self, template, index: int, bound: dict) -> tuple:
        """What governs the dummy at `index` (X.683 8.3), with the kind of thing the dummy then stands
        for: a class, or a type as the node this module reads it from. What it names dummies for, itself
        one or not, they are `bound` to. (None, None) for no governor."""
        governors = template.governors or ()
        governor = governors[index] if index < len(governors) else None
        if governor is None:
            return None, None
        dummy = template.params[index]
        if not isinstance(governor, ast.TypeRef):
            governor = _substitute(governor, bound)
        elif _reference(governor) not in bound:
            governor = self._class(_reference(governor)) or governor
        else:
            held = bound[governor.name]
            governor = self._class(held.actual) if held.kind == _CLASS else held.actual
        if isinstance(governor, _Class):
            return governor, _OBJECT if dummy[:1].islower() else _OBJECT_SET
        return governor, _VALUE if dummy[:1].islower() else _VALUE_SET

    def _dummies(self, template) -> list[tuple[int, str]]:
        """The dummies of a template, those a governor may name, which have none themselves (X.683
        8.9), before the others."""
        governors = template.governors or ()
        numbered = list(enumerate(template.params))
        return sorted(numbered, key=lambda each: any(governors[each[0] : each[0] + 1]))

    def _ungoverned(self, owner: "Lowerer", template, dummy: str, actual) -> str:
        """Whether a dummy without a governor stands for a class or for a type (X.683 8.3 a): which its
        template, one of `owner`'s, uses it as, and where it may be either, which its actual is."""
        fits = owner.index.held[template.name][dummy]
        if len(fits) == 1:
            return fits[0]
        if isinstance(actual, ast.PreLowered):
            return _CLASS if actual.kind == _CLASS else _TYPE
        name = _reference(actual) if isinstance(actual, ast.TypeRef) else actual
        named = isinstance(name, str) and not _names_a_value(name)
        return _CLASS if named and self._class(name) is not None else _TYPE

    def _bind(self, template, actuals: dict, label: str, partly: list | None = None) -> dict:
        """One binding per dummy, each checked against what its dummy stands for (§9.6). With `partly`, one
        for each type, class and object that needs nothing that is still being read, and why another
        has to wait goes there."""
        out, bound = {}, {}
        for index, dummy in self._dummies(template):
            if partly is not None and dummy not in actuals:
                continue
            where = f"{label}[{template.name}]: the actual for {dummy}"
            try:
                governor, kind = self._governor(template, index, bound)
                if kind is None:
                    kind = self._ungoverned(self, template, dummy, actuals[dummy])
                    bound[dummy] = self._binding(kind, None, actuals[dummy], where, dummy)
                    out[dummy] = bound[dummy]
                elif partly is None or kind == _OBJECT:
                    out[dummy] = self._binding(kind, governor, actuals[dummy], where, dummy)
            except _Wait as waiting:
                if partly is None:
                    raise
                partly.append(waiting)
        return {dummy: out[dummy] for dummy in template.params if dummy in out}

    def _binding(self, kind: str, governor, actual, where: str, dummy: str) -> _Binding:
        """What binds a dummy to its actual: one written here, one of its kind another module lowered
        (§9.8), or one a dummy of this module passes on."""
        actual = _passed_on(kind, actual)
        _hold_kind(kind, actual, where)
        passed = isinstance(actual, ast.PreLowered) and actual.kind == kind
        if kind == _VALUE:
            wanted = self._type(governor, f"{where} governor")
            held = self._held_value(self._value_actual(actual, where), wanted, where)
            return _Binding(kind, held, key="value:" + held.key)
        if kind == _VALUE_SET:
            wanted = self._type(governor, f"{where} governor")
            element = self._held_set(actual, wanted, where, dummy)
            held = ast.Constrained(governor, (element,))
            key = actual.key if passed else self._set_key(element, actual)
            return _Binding(kind, held, key="valueset:" + key)
        if passed:
            return self._adopt(kind, actual)
        if kind == _TYPE:
            actual = self._type_actual(actual, where)
            return _Binding(_TYPE, actual, key="type:" + _brief(_key(actual)))
        if kind == _CLASS:
            name, cls = self._class_actual(actual, where)
            return _Binding(_CLASS, name, key="class:" + cls.identity)
        name, held = self._object_actual(kind, governor, actual, where)
        return _Binding(kind, name, key=f"{kind}:{held.key}")

    def _held_value(self, node, governor: Asn1Type, where: str) -> ast.PreLowered:
        """The actual `node` for a value, one of the type that governs its dummy (X.680 C.6.3)."""
        built = self._written_by(governor, node, where)
        value = self.value(node, built, where)
        return ast.PreLowered(_VALUE, value, key=_value_key(value, built), governor=governor)

    def _held_set(self, actual, governor: Asn1Type, where: str, dummy: str):
        """The actual for a value set, a constraint on the type that governs its dummy, whose values it
        selects (X.680 C.6.3, C.6.4): one that says the same wherever it is read again, with its names
        replaced by what they stand for here, and by its type each contained subtype."""
        if isinstance(actual, ast.PreLowered) and actual.kind == _VALUE_SET:
            element = actual.payload
            if actual.governor is not None:
                passed = self._type(actual.governor, where)
                self._hold_mapping("each value of the set", passed, governor, where)
        else:
            element = self._set_actual(actual, where, dummy)
        governor = self._there(governor, _NEEDED.format(where, governor.name))
        before = getattr(governor, "constraint", None)
        element = self._written_constraint(element, governor, before, where)
        self._read_constraints(governor, [element], where)

        def contained(reference, context):
            node = self._contained_type(reference, where)
            if not isinstance(node, ast.PreLowered):
                built = self._type(node, f"{where}.contained")
                node = ast.PreLowered(_TYPE, built, key=self._told(node)[0])
            return replace(reference, scope={reference.name: _Binding(_TYPE, node, key=node.key)})

        return _constraints.resolve_references(element, lambda name, context: name, contained)

    def _type_actual(self, actual, where: str):
        """The type an actual names or writes (X.683 9.6)."""
        name = _reference(actual) if isinstance(actual, ast.TypeRef) else actual
        if (
            isinstance(actual, (ast.BracedActual, *ast.VALUES))
            or _is_a_value(actual)
            or (isinstance(name, str) and self._is_class(name))
        ):
            raise Asn1SemanticError(f"{where} must be a type (X.683 9.6)")
        if isinstance(actual, ast.PreLowered) and actual.kind == _VALUE_SET:
            return ast.Constrained(actual.governor, (actual.payload,))
        return ast.type_called(actual) if isinstance(actual, str) else actual

    def _value_actual(self, actual, where: str):
        """The value an actual names or writes (X.683 9.6), or a dummy passes on."""
        if isinstance(actual, ast.PreLowered) and actual.kind == _VALUE:
            return actual
        if isinstance(actual, ast.Builtin) and actual.name == "NULL":
            return ast.NullValue()  # NULL is both a type and a value; the governor decides
        if isinstance(actual, (ast.BracedActual, *ast.VALUES)):
            return actual
        if _is_a_value(actual):
            return ast.RefValue(actual) if isinstance(actual, str) else actual
        raise Asn1SemanticError(f"{where} must be a value (X.683 9.6)")

    def _set_key(self, element, actual) -> str:
        """The structural identity of the value set that `actual` writes in this module, the constraint `element`:
        by what that says or, as parts of it may still wait to be read, by the notation (`_told_by_its_text`)."""
        return f"{self._called}:{_brief(_key(actual if _told_by_its_text(element) else element))}"

    def _set_actual(self, actual, where: str, dummy: str):
        """The element an actual writes for a value set (X.683 9.6), or the one that a type is, which
        selects the values of the governor that are values of it (X.680 C.6.4)."""
        if isinstance(actual, ast.BracedActual):
            return self._set_written(actual, where)
        if isinstance(actual, ast.VALUES) or _is_a_value(actual):
            raise Asn1SemanticError(f"{where} must be a value set (X.683 9.6)")
        if isinstance(actual, (str, ast.TypeRef)):
            return _constraints.TypeReference(_spelled(actual))
        held = _Binding(_TYPE, actual, key="type:" + _brief(_key(actual)))
        return _constraints.TypeReference(dummy, {dummy: held})

    def _set_written(self, node, label: str):
        """The constraint a value set in braces is (X.680 16.7), one kept as its text read now."""
        if isinstance(node, ast.BracedActual):
            return self._reparse(node.raw, "value-set", label, node.scope)
        return node

    def _class_actual(self, actual, where: str) -> tuple[str, _Class]:
        """The class an actual names, with that name (X.683 9.6)."""
        name = _reference(actual) if isinstance(actual, ast.TypeRef) else actual
        cls = self._class(name) if isinstance(name, str) else None
        if cls is None:
            problem = f"{where} must be an information object class (X.683 9.6)"
            raise (
                self._unknown(name, where, problem)
                if isinstance(name, str)
                else Asn1SemanticError(problem)
            )
        return name, cls

    def _object_actual(self, kind: str, cls: _Class, actual, where: str) -> tuple:
        """The object or object set an actual names or writes in place (X.683 9.6), of the class that
        governs its dummy, and the name the instance uses for it."""
        what = "an object" if kind == _OBJECT else "an object set"
        if isinstance(actual, ast.BracedActual):
            name = self._synthetic("Inline", f"{kind} {cls.identity} {_key(actual)}")
            single = kind == _OBJECT
            read, clause = self._read_objects, "X.681 11.2"
            if not single:
                read, clause = self._read_sets, "X.681 12.2"
            if name not in read:
                made, how = actual, self._written_object
                if not single:
                    made = self._reparse(actual.raw, "object-set", where, actual.scope)
                    how = self._objects_of
                written = functools.partial(how, made, cls, cls.name, where)
                read[name] = self._once(self._object_units, name, where, clause, written)
            return name, read[name]
        if isinstance(actual, (str, ast.TypeRef)):
            name = actual if isinstance(actual, str) else _reference(actual)
            if not self._has_objects(name, kind):
                raise self._unknown(
                    name, where, f"{where} must be {what}; {name!a} is not one (X.683 9.6)"
                )
            held = self._object(name, where) if kind == _OBJECT else self._object_set(name, where)
        elif isinstance(actual, (ast.ParameterizedRef, ast.ObjectFieldRef, ast.FieldValue)):
            held = self._denoted(actual, where)
            if isinstance(held, _Object) != (kind == _OBJECT):
                raise Asn1SemanticError(f"{where} must be {what} (X.683 9.6)")
            name = self._filed(kind, held)
        else:
            raise Asn1SemanticError(f"{where} must be an object or object set (X.683 9.6)")
        return name, _of_class(held, cls, where, "X.683 8.12")

    def _filed(self, kind: str, held) -> str:
        """The name under which this module's notation can say `held`, a class, an object or an object
        set that has none here: named by its content, and it keeps its own name for a reader."""
        name = self._synthetic("Actual", f"{kind} {held.identity if kind == _CLASS else held.key}")
        read = {
            _CLASS: self._read_classes,
            _OBJECT: self._read_objects,
            _OBJECT_SET: self._read_sets,
        }[kind]
        read.setdefault(name, held)
        return name

    def _adopt(self, kind: str, actual: ast.PreLowered) -> _Binding:
        """Bind a type, a class, an object or an object set another module lowered (§9.8). Its key is its
        content, wherever it was lowered, so that a template's reference to itself is the instance it
        is."""
        if kind == _TYPE:
            return _Binding(kind, actual, key=f"pre:{kind}:{actual.key}")
        return _Binding(kind, self._filed(kind, actual.payload), key=f"{kind}:{actual.key}")

    def _prelower_all(
        self,
        owner: "Lowerer",
        template,
        node: ast.ParameterizedRef,
        label: str,
        partly: list | None,
    ) -> dict:
        """Lower each actual HERE, where it is written, for a template of another module. For `partly` see
        `_bind`."""
        out, bound = {}, {}
        for index, dummy in owner._dummies(template):
            actual, where = node.actuals[index], f"{label}[{node.name}]"
            try:
                governor, kind = owner._governor(template, index, bound)
                if kind is None:
                    kind = self._ungoverned(owner, template, dummy, actual)
                    out[dummy] = self._prelower(kind, None, owner, actual, where, dummy)
                    bound[dummy] = owner._adopt(kind, out[dummy])
                elif partly is None or kind == _OBJECT:
                    out[dummy] = self._prelower(kind, governor, owner, actual, where, dummy)
            except _Wait as waiting:
                if partly is None:
                    raise
                partly.append(waiting)
        return out

    def _prelower(
        self, kind: str, governor, owner: "Lowerer", actual, label: str, dummy: str
    ) -> ast.PreLowered:
        here = self._called
        where = f"{label}: the actual for {dummy}"
        actual = _passed_on(kind, actual)
        _hold_kind(kind, actual, where)
        passed = isinstance(actual, ast.PreLowered) and actual.kind == kind
        if kind == _TYPE and passed:
            return actual  # by its own key: templates that hand it to one another come to an end
        if kind == _TYPE:
            node = self._type_actual(actual, where)
            key = f"{here}:{_brief(_key(node))}"
            if key not in self._type_actuals:
                inner, number, mode, cls = self._peel(node, label)
                made = self._type_actuals[key] = ast.PreLowered(
                    _TYPE,
                    None,
                    key=key,
                    tag=None if number is None else (cls, number, None),
                    reference=_reference_name(node),
                    written=(inner, self),
                )
                read = functools.partial(self._build_actual, made, label, mode)
                object.__setattr__(made, "unbuilt", _Unit(where, read))
            return self._type_actuals[key]
        if kind == _VALUE:
            wanted = owner._type(governor, f"{where} governor")
            return self._held_value(self._value_actual(actual, where), wanted, where)
        if kind == _VALUE_SET:
            wanted = owner._type(governor, f"{where} governor")
            element = self._held_set(actual, wanted, where, dummy)
            key = actual.key if passed else self._set_key(element, actual)
            return ast.PreLowered(_VALUE_SET, element, key=key)
        if kind == _CLASS:
            cls = self._class_actual(actual, where)[1]
            return ast.PreLowered(_CLASS, cls, key=cls.identity)
        held = self._object_actual(kind, governor, actual, where)[1]
        return ast.PreLowered(kind, held, key=held.key)

    def _built_actual(self, actual: ast.PreLowered) -> ast.PreLowered:
        """`actual` with the type it is, which the lowerer that wrote it builds when it is first asked for:
        by then the reference it is an actual of is known for the instance it denotes. It counts for itself, and
        not with what asks first, which may have to wait for something else. It is read once: an instance that it leads to
        and that has it for an actual too, the first or another one, waits for it."""
        unit = actual.unbuilt
        if unit is not None:
            self._asked(unit, f"{unit.name} is defined in terms of itself (X.680 3.8.61)")
            object.__setattr__(actual, "payload", unit.made)
            object.__setattr__(actual, "unbuilt", None)
        return actual

    def _build_actual(self, actual: ast.PreLowered, label: str, mode: str | None) -> None:
        """Read the type that `actual` is, which this module writes, tagged as `mode` says."""
        unit, (node, _) = actual.unbuilt, actual.written
        unit.inside = frozenset(), self._shared.inside[1]
        with self._doing(unit):
            unit.made = self._type(node, label)
            if actual.tag is not None:
                explicit = self._explicit(mode, unit.made, node)
                object.__setattr__(actual, "tag", (*actual.tag[:2], explicit))

    def _lower_instance(self, template, bindings: dict, label: str) -> Asn1Type:
        """The type an instance of `template` is, one for every reference with the same actuals. It is called
        by the place of the first that is read, which is a name for messages and no part of what it is: of
        modules that import from one another, any may be read first. A template that refers to itself with
        the same actuals is a recursive TYPE, which X.680 permits, and one that changes them on the way has no
        end."""
        key = f"{self.node.name}.{_instance_key(template, bindings)}"
        built = self._instances.get(key)
        if built is not None:
            return built
        unit = self._instance_units.get(key)
        if unit is None:
            read = functools.partial(self._lower_instance, template, bindings, label)
            inside = frozenset(), self._shared.inside[1] + 1
            unit = self._instance_units[key] = _Unit(f"{template.name}{{...}}", read, inside)
        if unit.held_up() is None:
            if unit.inside[1] > _MAX_INSTANCE_DEPTH:
                raise _endless(label, template.name)
            body = self._instance_body(template, bindings)
            with self._entering(unit):
                self._instances[key] = self._type(body, f"{label}[{template.name}]")
            for binding in bindings.values():  # one that perhaps only an exception names
                if getattr(binding.actual, "unbuilt", None) is not None:
                    self._do(functools.partial(self._built_actual, binding.actual))
        return self._instances.get(key) or self._forward(key, self._instances, unit)

    def _instance_body(self, template, bindings: dict):
        """The type an instance of `template` is, as it is written with the actuals for the dummies: the same
        notation for the same actuals, whose identity `_Shared.inside` goes by."""
        key = f"{self.node.name}.{_instance_key(template, bindings)}"
        body = self._instance_bodies.get(key)
        if body is None:
            body = self._instance_bodies[key] = _substitute(template.body.type, bindings)
        return body

    def _value_instance(
        self, ref: ast.ParameterizedRef, label: str, wanted: Asn1Type | None = None
    ):
        """The value a parameterized reference denotes (X.683 9.2, 9.7), one that maps to a value of
        `wanted` as one an assignment names does (`_value_of`)."""
        template, owner, bindings = self._instance(ref, ast.ValueAssignment, "a value", label)
        key, units = _instance_key(template, bindings), owner._value_units

        def read() -> tuple[Asn1Type, object]:
            made = _substitute(template.body, bindings)
            return owner._governed_value(key, made, f"{label}[{template.name}]")

        what = f"value {template.name}"
        governor, value = owner._once(units, key, what, "X.683 8.6", read, instance=True)
        self._hold_mapping(ascii(_reference(ref)), governor, wanted, label)
        return value

    def _object_instance(self, ref: ast.ParameterizedRef, label: str) -> _Object | _Objects:
        """The object or object set a parameterized reference denotes (X.683 9.2, 9.7)."""
        kinds = (ast.ObjectSetAssignment, ast.ObjectAssignment)
        template, owner, bindings = self._instance(ref, kinds, "an object or object set", label)
        single = isinstance(template.body, ast.ObjectAssignment)
        name = owner._synthetic(template.name, _instance_key(template, bindings))
        read = owner._read_objects if single else owner._read_sets
        if name not in read:

            def build() -> _Object | _Objects:
                body = _substitute(template.body, bindings)
                cls = owner._class_of(body.object_class, label)
                if single:
                    return owner._object_of(body.object, cls, template.name, label)
                return owner._objects_of(body.spec, cls, template.name, label)

            what, clause = ("object", "X.681 11.2") if single else ("object set", "X.681 12.2")
            what, units = f"{what} {template.name}", owner._object_units
            read[name] = owner._once(units, name, what, clause, build, instance=True)
        return read[name]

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

    def _reparse(
        self, raw: str, production: str, label: str, scope=None, cls: _Class | None = None
    ):
        """Read a braced actual in the production its dummy names (§9.6), an object in braces in the
        syntax of `cls`, or what a constraint writes in place and only its type can read: another
        type, a value or a range, a pattern, or an inner type constraint. `scope` is what the dummies in
        it stand for."""
        parser, unsure = Parser(raw, f"{label}<actual>", earlier=self.node.earlier), []
        try:
            if production == "object-set":
                out = parser._object_set()
            elif production == "object":
                if cls.syntax:
                    parser.templates = lambda name: (
                        name not in (scope or {}) and self._may_be_template(name, unsure)
                    )
                out = parser.object_settings(cls.fields, cls.syntax)
            elif production == "value":
                out = parser.parse_value()
            elif production == "type":
                out = parser.parse_type()
            elif production == "value or range":
                out = parser.parse_value_element()
            elif production == "pattern":
                out = parser.parse_pattern()
            elif production == "component list":
                out = parser.parse_component_constraints()
            elif production == "constraint on elements":
                out = parser.parse_item_constraint()
            elif production == "constraint":
                out = parser.parse_inner_constraint()
            elif production == "parameter list":
                out = parser.constraint_parameters()
            else:
                out = parser._value_set()
        except Asn1SyntaxError as exc:
            if unsure:
                raise _NotAtHand(
                    f"{label}: {unsure[0]} is of a module that is not available, which alone says "
                    f"whether the braces after it are its actual parameters (X.683 9.2)"
                ) from None
            article = "an" if production[0] == "o" else "a"
            raise Asn1SemanticError(
                f"{label}: {raw!a} is not {article} {production}: {exc}"
            ) from None
        if parser.current.kind != "end":
            raise Asn1SemanticError(f"{label}: {raw!a} has text after the {production}")
        if not scope:
            return out
        constrains = production in ("value-set", "constraint")
        return (_substitute_constraint if constrains else _substitute)(out, scope)

    def _encoded_by(self, node, label: str) -> tuple | None:
        """X.682 11.2: the value after ENCODED BY, which is one of type OBJECT IDENTIFIER, however written."""
        if node is None:
            return None
        return tuple(self.value(node, _AN_OBJECT_IDENTIFIER, f"{label} ENCODED BY"))

    def _builtin(self, node: ast.Builtin, label: str) -> Asn1Type:
        universal = UNIVERSAL_OF.get(node.name)
        if universal is None:
            raise Asn1SemanticError(f"{label}: unknown built-in type {node.name!a}")
        self._spend(len(node.named) + len(node.extension_named))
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

    def _components(
        self, node, label: str, around: _Level | None = None
    ) -> tuple[tuple[Component, ...], bool, int]:
        """The component list of a SEQUENCE or SET, or the alternatives of a CHOICE, built; whether the
        type is extensible; and how many root components follow a second marker. `around` is what
        the type is written in (`_type`).

        One `...` ends the extension root and opens the additions; a second closes the pair, and what
        is written after it is root again (X.680 25.1), which PER encodes as if it stood before the
        markers (X.691 19.9 NOTE 2)."""
        of = type(node)
        nodes = node.alternatives if of is ast.ChoiceType else node.components
        automatic = self._automatic_tags(nodes, label, of)
        included = [item.type for item in _unbracketed(nodes) if isinstance(item, ast.ComponentsOf)]
        if included:
            nodes = self._components_of(nodes, of, label, self._shared.inside)
        for held in included:
            if not isinstance(held, ast.TypeRef):  # as what has a name is by its assignment
                inside = frozenset(), self._shared.inside[1]
                self._later(functools.partial(self._hold_included, held, label, inside))
        return self._component_entries(node, nodes, label, automatic, around)

    def _hold_included(self, node, label: str, inside: tuple) -> None:
        """Hold the type that `COMPONENTS OF` includes the components of to what a type has to be, which it is itself: its
        additions and the tags that its components have there are not those that are included (X.680 25.5)."""
        if not isinstance(node, ast.ParameterizedRef):
            label = f"{label}.(inline)"
        with self._reading(inside), self._counted(again=True):
            self._type(node, label)

    def _component_entries(self, of, nodes, label: str, automatic: bool, around: _Level | None):
        """`_components` of `of` once COMPONENTS OF is expanded, which gives `nodes`."""
        choice = isinstance(of, ast.ChoiceType)
        items = _by_name(nodes)
        if len(items) < sum(isinstance(item, ast.ComponentNode) for item in _unbracketed(nodes)):
            names = [item.name for item in _unbracketed(nodes) if hasattr(item, "name")]
            raise Asn1SemanticError(
                f"{label}: {_second(names)!a} names two "
                + ("alternatives (X.680 29.10)" if choice else "components (X.680 25.14)")
            )
        # X.680 25.10: automatic tags number the root first, what follows a second marker with it,
        # and the additions after all of it, a bracket's members each on its own, so that a later
        # version's addition gives no component a new tag.
        root = itertools.count()
        added = itertools.count(sum(isinstance(n, ast.ComponentNode) for n in _root(nodes)))

        out: list[Component] = []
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
                # One that COMPONENTS OF brought in is read where it is written.
                within_this = _Level(of, label, items, member.name, around)
                level = getattr(member, "around", None) or within_this
                with self._reading(getattr(member, "inside", self._shared.inside)):
                    kind = self._type(inner, where, level)
                    explicit = self._explicit(mode, kind, inner)
                    default, has_default = self._default(member, kind, where)
                    called = self._name_given(inner)
                    notation = self._notation(member.type, where)
                made.append(
                    Component(
                        name=member.name,
                        type=kind,
                        tag=tag,
                        explicit=explicit,
                        optional=member.optional,
                        extension=markers == 1 and (choice or not bracket),
                        notation=notation,
                        **({"tag_class": cls} if cls is not None else {}),
                        **({"default": default} if has_default else {}),
                        **({"instructions": {Name: called}} if called is not None else {}),
                    )
                )
            if bracket and not choice:
                # An addition of its own: one open type to PER and OER, which hold its members as a
                # SEQUENCE (X.691 19.9, X.696 16.5). A CHOICE's is only a way to write them (X.691
                # 23.8 NOTE): each is an alternative with its own index.
                group = tuple(made)
                held = Sequence(group, f"{label}.group")
                name = f"[[{len(out)}]]"
                out.append(Component(name, held, extension=True, optional=True, group=group))
            else:
                out.extend(made)
            trailing += markers == 2
        extensible = markers > 0 or self.node.extensibility_implied
        return tuple(out), extensible, trailing

    def _components_of(self, nodes, of, label: str, inside: tuple) -> tuple:
        """X.680 25.5, 27.2: each `COMPONENTS OF Type` replaced by the components the referenced type
        writes in its extension ROOT -- before the first `...` and after the second, never an
        addition, a version bracket or a marker -- in order, nested inclusions expanded in the
        referenced type's own module, and as they are written: automatic tagging of that type is not
        theirs (25.10 NOTE 3). Type is a SEQUENCE in a SEQUENCE and a SET in a SET. A component
        another module wrote is lowered there, with its tag resolved by that module's TagDefault, and
        arrives here pre-lowered; one of this module keeps what it is to be read `inside`, and what
        is `around` it where it is written: the components included with it, and no others."""
        out: list = []
        for node in nodes:
            if isinstance(node, ast.ExtensionGroup):
                node = replace(
                    node, components=self._components_of(node.components, of, label, inside)
                )
            if not isinstance(node, ast.ComponentsOf):
                out.append(node)
                continue
            body = self._written(node.type, label, inside[1])
            kind, clause = ("SEQUENCE", "25.5") if of is ast.SequenceType else ("SET", "27.2")
            if not isinstance(body.node, of):
                raise Asn1SemanticError(
                    f"{label}: COMPONENTS OF {body.name} needs a {kind} type (X.680 {clause})"
                )
            if of is ast.SequenceType and not any(
                isinstance(item, (ast.ComponentNode, ast.ComponentsOf))
                for item in _unbracketed(body.node.components)
            ):
                raise Asn1SemanticError(
                    f"{label}: COMPONENTS OF {body.name} has no component to include (X.680 25.5)"
                )
            within = self._step(
                inside, body, body.node, f"{label}: COMPONENTS OF {body.name} includes itself"
            )
            owner, where = body.owner, f"{label}.{body.name}"
            root = tuple(_root(body.node.components))
            included = owner._components_of(root, of, where, within)
            self._spend(len(included))
            items = _by_name(included)
            for item in included:
                if type(item) is ast.ComponentNode:
                    parts = item.name, item.type, item.optional, item.default, item.has_default
                    level = _Level(body.node, where, items, item.name, body.around)
                    item = ast.IncludedComponent(*parts, inside=within, around=level)
                if isinstance(item, ast.IncludedComponent) and owner is not self:
                    if not isinstance(item.type, ast.PreLowered):  # as what a third module wrote is
                        with self._reading(item.inside):
                            item = owner._pre_lowered_component(item, where)
                out.append(item)
        return tuple(out)

    def _selection(self, node: ast.SelectionType, label: str) -> Asn1Type:
        """X.680 30: `alt < Choice` is the type of the alternative `alt` as the CHOICE writes it
        -- a tag written on the alternative included, an automatic tag (a transformation of the
        CHOICE, not of the alternative's type) not -- built in the module that wrote it."""
        inside = self._shared.inside
        item, body = self._alternative(node, label, inside[1])
        chosen = f"{node.name} < {body.name}"
        with self._reading(
            self._step(inside, body, item, f"{label}: {chosen} selects itself (X.680 30)")
        ):
            around = body.owner._among_alternatives(item, body)
            return body.owner._type(item.type, f"{label} ({chosen})", around)

    def _among_alternatives(self, item: ast.ComponentNode, body: _Body) -> _Level:
        """What is around the type of `item`, an alternative of the CHOICE `body` that this module writes
        (`_type`)."""
        items = self._items_of(body.node, body.name)
        return _Level(body.node, body.name, items, item.name, body.around)

    def _alternative(self, node: ast.SelectionType, label: str, instances: int, seen=None):
        """The alternative a selection names, as its CHOICE writes it, and that CHOICE."""
        body = self._written(node.type, label, instances, "a CHOICE", seen)
        if not isinstance(body.node, ast.ChoiceType):
            raise Asn1SemanticError(
                f"{label}: {node.name} < {body.name} needs a CHOICE type (X.680 30.2)"
            )
        item = body.owner._items_of(body.node, label).get(node.name)
        if item is None:
            raise Asn1SemanticError(
                f"{label}: {body.name} has no alternative {node.name!a} (X.680 30.2)"
            )
        return item, body

    def _written(
        self,
        node,
        label: str,
        instances: int,
        what: str = "a SEQUENCE or SET",
        seen: set | None = None,
        name: str | None = None,
        field: bool = False,
    ) -> _Body:
        """The SEQUENCE, SET or CHOICE that COMPONENTS OF, a selection or an at-notation names, as it is written:
        an inline type, or what a reference leads to, whatever kind it is of (X.680 14, 16.3): the name of a type of
        this module or of one it imports, an instance of a parameterized type (X.683 9.2), a type given for a dummy,
        the type of a field (X.681 14, 15) and that of an alternative. A tag and a constraint are not the body's.
        `name` is the last of the references gone through, which are `seen`, and `instances` how many of
        parameterized types led here. With `field` a field of a class, `CLASS.&field`, is what is looked for, and not
        the type it has. Each definition keeps what it leads to (`_ends`), so that of n uses of a chain of n
        definitions one alone goes along it."""
        seen, passed, owner, around = set() if seen is None else seen, [], self, None
        while True:
            node = _beneath(node)
            while isinstance(node, ast.PreLowered) and node.written is not None:
                node, owner = node.written
                node = _beneath(node)
            if isinstance(node, (ast.SequenceType, ast.SetType, ast.ChoiceType)):
                end, named = _Body(node, owner, name or "(inline)", instances, around), None
                break
            if (
                field
                and isinstance(node, ast.OpenTypeNode)
                and owner._class(node.object_class or "")
            ):
                end, named = _Body(node, owner, name, instances), None
                break
            led = owner._led_to(node, label, instances, what, seen)
            if led is None or led[1] is None:  # a builtin type, or an open one
                named = led and led[0]
                if named is None and name is None:
                    raise Asn1SemanticError(f"{label}: {what} type is needed here")
                end = _Body(node, owner, named or name, instances)
                break
            name, node, owner, instances, around = led
            known = owner._ends.get((id(node), field))
            if known is not None and instances + known[0].instances <= _MAX_INSTANCE_DEPTH:
                end, named = known[0], known[0].name or name
                end = end._replace(name=named, instances=instances + end.instances)
                break
            step = (id(owner), id(node))
            if step in seen:
                raise Asn1SemanticError(
                    f"{label}: {name} is defined only as a reference to itself, so it is not {what} type"
                )
            seen.add(step)
            passed.append((owner, node, instances))
        for owner, node, before in reversed(passed):
            seen.discard((id(owner), id(node)))
            kept = end._replace(name=named, instances=end.instances - before)
            owner._ends[id(node), field] = kept, node
            named = end.name
        return end

    def _led_to(self, node, label: str, instances: int, what: str, seen: set) -> tuple | None:
        """The definition that `node`, a type this module writes, leads to: what it is called, the type as it is written there
        (None for an open type), the lowerer that reads it, how many instances led there and what is around it. None for a
        type that leads to none."""
        if isinstance(node, ast.TypeRef):
            body = None if node.module is not None else self.assignments.get(node.name)
            if body is not None:
                return node.name, body, self, instances, None
            found = self._elsewhere(_reference(node), ast.TypeAssignment)
            if found is None:
                missing = f"{label}: {what} type is needed here, and no type {_reference(node)} is visible"
                raise self._unknown(_reference(node), label, missing)
            return node.name, found[0].type, found[1], instances, None
        if isinstance(node, ast.ParameterizedRef):
            if instances >= _MAX_INSTANCE_DEPTH:
                raise _endless(label, node.name)
            template, owner, bindings = self._instance(node, ast.TypeAssignment, "a type", label)
            body = owner._instance_body(template, bindings)
            return f"{_reference(node)}{{...}}", body, owner, instances + 1, None
        if isinstance(node, ast.ObjectFieldRef) or getattr(node, "field", None) is not None:
            held = node.object if isinstance(node, ast.ObjectFieldRef) else node.object_class
            fields = node.fields if isinstance(node, ast.ObjectFieldRef) else (node.field,)
            through = isinstance(held, ast.ParameterizedRef)
            if through and instances >= _MAX_INSTANCE_DEPTH:
                raise _endless(label, held.name)
            name = ".".join((f"{_reference(held)}{{...}}" if through else str(held), *fields))
            return name, *self._written_as(node, label), instances + through, None
        if isinstance(node, ast.SelectionType):
            item, held = self._alternative(node, label, instances, seen)
            around = held.owner._among_alternatives(item, held)
            return f"{node.name} < {held.name}", item.type, held.owner, held.instances, around
        return None

    def _pre_lowered_component(self, item: ast.IncludedComponent, label: str) -> ast.ComponentNode:
        """A component this module wrote, lowered here for a list another module includes it in:
        its type built and its tag resolved by this module's TagDefault (X.683 9.8's rule for an
        actual, which is the same question), its DEFAULT value read against it."""
        inner, number, mode, cls = self._peel(item.type, f"{label}.{item.name}")
        built = self._type(inner, f"{label}.{item.name}", item.around)
        tag = None if number is None else (cls, number, self._explicit(mode, built, inner))
        default = item.default
        if item.has_default:
            default = self._default_to_read(item, built, f"{label}.{item.name}")
        return replace(
            item,
            type=ast.PreLowered(
                _TYPE,
                built,
                key=f"{self.node.name}:{label}.{item.name}",
                tag=tag,
                written=(inner, self),
                dummy=_is_dummy(item.type),
            ),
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
        if isinstance(node, ast.PreLowered) and node.tag is not None:
            node = self._built_actual(node)  # whose tag is EXPLICIT over some types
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
        self._shared.decided_early.append((self._shared.whose, (built, decided)))
        return decided

    def _built_choice_or_open(self, built: Asn1Type, seen: frozenset) -> bool:
        """Whether `built` is a CHOICE or an open type, through any chain of references -- one
        still being built is answered by the lowerer building it."""
        way = Way()
        while way.on(built):
            if built.tags:  # a tagged type has a tag an IMPLICIT one can replace
                return False
            if not isinstance(built, Reference):
                return isinstance(built, (Choice, OpenType))
            unit = getattr(built, "unit", None)
            if isinstance(unit, _Narrowing):
                built = unit.of  # a constraint leaves its type what it is
            elif built.ready():
                built = built.resolved()
            else:
                lowerer = getattr(built, "lowerer", None)
                return lowerer is not None and lowerer._forward_choice_or_open(built, seen)
        return False

    def _forward_choice_or_open(self, forward: Reference, seen: frozenset) -> bool:
        """Whether the type or instance this lowerer is still building under `forward`'s name
        is a CHOICE or an open type, read from its definition."""
        at, _lowerer, seen = self._notation_of(forward, seen, False)
        if isinstance(at, Asn1Type):
            return self._built_choice_or_open(at, seen)
        return isinstance(at, (ast.ChoiceType, ast.OpenTypeNode))

    def _notation_of(self, forward: Reference, seen: frozenset, body: bool) -> tuple:
        """`_reads_as` of the type or instance this lowerer is to build under `forward`'s name."""
        definition = forward.definition
        key = (id(self) if definition is None else id(forward.registry), forward.target_name)
        if key in seen:
            return None, self, seen  # refused when the module completes (`_finish`)
        if definition is None and forward.registry is self._instances:
            definition = self._instance_bodies.get(forward.target_name)
        elif definition is None:
            definition = self.assignments.get(forward.target_name)
        with self._counted(again=True):
            return self._reads_as(definition, seen | {key}, body)

    def _reads_as(self, node, seen: frozenset, body: bool, passed: list | None = None) -> tuple:
        """What the syntax `node` denotes in this module, read without building anything: the type at the end of
        its references as it is written, or as it was built where it is already, with the lowerer that reads what is in
        it and what was `seen`; None for one that has no end, or is refused where the reference itself is lowered. It
        follows what `_type` builds from it: a constraint is looked through, a name is followed to its definition, a
        selection to its alternative, and a reference with actual parameters to the instance it was found to be, or to
        what its actuals that tell a type make of its template (`_partly_bound`). With `body` it looks
        through a tag too and takes no type that was built, as `_written` does. Every constraint it looks through is
        added to `passed`."""
        end = (None, self, seen)
        while True:
            if isinstance(node, ast.Constrained):
                if passed is not None:
                    passed.extend(node.constraints)
                node = node.inner
            elif isinstance(node, ast.Prefixed) or (body and isinstance(node, ast.Tagged)):
                node = node.inner
            elif isinstance(node, ast.DummyType):
                node = node.actual
            elif isinstance(node, (ast.OpenTypeNode, ast.ObjectFieldRef)):
                try:
                    written, owner = self._written_as(node, "X.680 31.2.7")
                except Asn1SemanticError:
                    return end
                key = (id(owner), id(written))
                if written is None:
                    return ast.OpenTypeNode(), owner, seen
                return end if key in seen else owner._reads_as(written, seen | {key}, body, passed)
            elif isinstance(node, ast.PreLowered):
                tagged = node.tag is not None and not body  # which is a type of its own
                if node.kind != _TYPE or tagged:
                    return end
                if not body and node.payload is not None:
                    return node.payload, self, seen
                if node.written is None:
                    return end
                return node.written[1]._reads_as(node.written[0], seen, body, passed)
            elif isinstance(node, (str, ast.TypeRef)):
                ref = ast.TypeRef(node) if isinstance(node, str) else node
                own = ref.module is None
                if own and not body and ref.name in self.types:
                    return self.types[ref.name], self, seen
                if not own or ref.name not in self.assignments:
                    if body:
                        found = self._elsewhere(_reference(ref), ast.TypeAssignment)
                        key = (id(found and found[1]), id(found and found[0]))
                        if found is None or key in seen:
                            return end
                        return found[1]._reads_as(found[0].type, seen | {key}, body, passed)
                    built = self._imported_type(ref.name) if own else self._named_type(ref)
                    return built, self, seen
                key = (id(self), ref.name)
                if key in seen:
                    return end
                node, seen = self.assignments[ref.name], seen | {key}
            elif isinstance(node, ast.ParameterizedRef):
                if id(node) in self._known_instances:
                    _, template, owner, bindings = self._known_instances[id(node)]
                    written = owner._instance_body(template, bindings)
                    key = (id(owner), id(written))
                else:  # its body is made anew each time, so one that changes its actuals ends by a bound
                    made = sum(len(key) == 3 for key in seen)
                    found = self._partly_bound(node) if made < _MAX_INSTANCE_DEPTH else None
                    if found is None:
                        return end
                    written, owner, instance, waits = found
                    key = (id(owner), instance, "{...}")
                    if waits and key not in seen:
                        told = owner._reads_as(written, seen | {key}, body, passed)
                        if told[0] is None:
                            raise waits[0]
                        return told
                return end if key in seen else owner._reads_as(written, seen | {key}, body, passed)
            elif isinstance(node, ast.SelectionType):
                choice, lowerer, _ = self._reads_as(node.type, seen, True)
                if not isinstance(choice, ast.ChoiceType):
                    return end
                item = lowerer._items_of(choice, node.name).get(node.name)
                if item is None or (key := (id(lowerer), id(item))) in seen:
                    return end
                return lowerer._reads_as(item.type, seen | {key}, body, passed)
            else:  # a tagged type, SEQUENCE, SET, their OFs and every builtin: a tag of its own
                return node, self, seen

    def _written_as(self, node, what: str) -> tuple:
        """The type a reference to a field denotes, as it is written in the class or in the object that
        gives it, and the lowerer that reads it there; None for an open type (X.681 14, 15). `what` says
        where a refusal is."""
        if isinstance(node, ast.OpenTypeNode):
            if node.object_class is None:
                return None, self
            cls = self._class(node.object_class)
            if cls is not None:
                holder, f, _ = self._field(cls, node.field, what)
                return f.type, holder.home
            node = ast.ObjectFieldRef(node.object_class, tuple(node.field.split(".")))
        column = self._column_of(node, what, "a type", "a value set")
        if column.field.kind != "type":
            return column.field.type, column.cls.home
        for obj in column.objects:
            if column.field.name in obj.settings:
                return obj.settings[column.field.name]
        raise column.empty(what)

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
                getattr(built, "definition", None),
                getattr(built, "unit", None),
            )
            forward.narrowed = built.narrowed  # the two name one type
            self._shared.forwards.append((self._shared.whose, forward))
            return forward
        return derived(built, tags=tags)

    def _tagged(self, built: Asn1Type, cls, number: int, explicit: bool) -> Asn1Type:
        """`_with_tag`, for a tag the notation writes."""
        tagged = self._with_tag(built, cls, number, explicit)
        self._weigh(tagged)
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

    def _default(self, item: ast.ComponentNode, built: Asn1Type, label: str) -> tuple:
        """The DEFAULT of `item`, a component of the type `built`, and whether it has one: its value, or what
        stands for that where it needs what is still being read."""
        if not item.has_default:
            return None, False
        held = self._default_to_read(item, built, label)
        return (held.unit.made if held.unit.done else held), True

    def _default_to_read(
        self, item: ast.ComponentNode, built: Asn1Type, label: str
    ) -> DefaultToRead:
        """What stands for the value of the DEFAULT of `item`, which is read now where nothing has to be waited for."""
        held = item.default
        if not isinstance(held, DefaultToRead):  # which another module has read, or is to
            unit = _Unit(label, inside=self._shared.inside)
            problem = f"{label}: the DEFAULT is defined in terms of itself (X.680 3.8.61)"
            held = _DefaultToRead(self, unit, problem)

            def read() -> None:
                unit.made = self.value(item.default, built, label)
                self._hold_defaults_in(built, unit.made)
                held.settle(unit.made)

            self._tried(unit, read)
        return held

    def _hold_defaults_in(self, built: Asn1Type, value) -> None:
        """Have the DEFAULT of each component there that `value`, one of the type `built`, has components of: one it
        leaves out has that value (X.680 25.12), and one it gives is held against it wherever a DEFAULT is not to be
        written (X.690 11.5). So no DEFAULT is a part of its own value, which would have no end."""
        parts = [(built, value)]
        while parts:
            kind, value = parts.pop()
            kind = self._there(kind)
            if _misfit(kind, value) is not None:
                continue  # a value of another definition, named here, which `_finish` refuses
            if isinstance(kind, (SequenceOf, SetOf)):
                parts += [(kind.element, item) for item in value]
            elif isinstance(kind, Choice):
                name, inner = value
                if name in kind.named():
                    parts.append((kind.named()[name].type, inner))
            elif isinstance(kind, (Sequence, Set)):
                unread = kind.told("unread", lambda kind=kind: _unread(kind))
                while unread:  # one that waits stays here
                    if isinstance(unread[-1].default, DefaultToRead):
                        unread[-1].default.value()
                    unread.pop()
                at = kind.told("places", lambda kind=kind: _places(kind))
                named = sorted(at.keys() & value.keys(), key=lambda name, at=at: at[name][0])
                parts += [(at[name][1].type, value[name]) for name in named]

    def value(self, node, built: Asn1Type, label: str):
        """Turn a parsed value into the Python object the encoder model expects, one `built` has."""
        built = self._written_by(built, node, label)
        value = self._value(node, built, label)
        self._spend(_weight_of_a_value(value))
        problem = _misfit(built, value)
        if problem:
            raise Asn1SemanticError(f"{label}: {problem}")
        return value

    def _written_by(self, built: Asn1Type, node, label: str) -> Asn1Type:
        """The type `built` names, for its value `node` to be read by. A constraint on it that is still to be
        read says nothing of how its values are written, but of a BIT STRING's bits and of a REAL's base
        (X.680 22.7, 21.8); nor do the numbers that an INTEGER gives names, but of one of those names."""
        kind = _defined(built)
        if isinstance(kind, Primitive) and kind.universal in (Universal.BIT_STRING, Universal.REAL):
            kind = _as_far(built)
        if isinstance(kind, Reference):
            lowerer, at = getattr(kind, "lowerer", None), None
            if lowerer is not None and not kind.narrowed:
                at, _, _ = lowerer._notation_of(kind, frozenset(), True)
            if isinstance(at, ast.Builtin) and at.name == "INTEGER":
                called = node.name if isinstance(node, ast.RefValue) else None
                if all(item.name != called for item in at.named):
                    return _INTEGER
            self._wait(kind, _NEEDED.format(label, kind.name))
        return kind

    def _value(self, node, built: Asn1Type, label: str):
        if isinstance(node, ast.PreLowered):
            if node.kind != _VALUE:
                raise Asn1SemanticError(
                    f"{label}: a {node.kind} actual is used where a value is required"
                )
            return self._mapped(node, "the actual", built, label)
        if isinstance(node, ast.ParameterizedRef):
            return self._value_instance(node, label, built)
        if pdv_name(built) == "EXTERNAL" and not isinstance(node, ast.RefValue):
            raise Asn1SemanticError(
                f"{label}: a value of EXTERNAL is written as X.680 37.5's associated type, not "
                f"the SEQUENCE that encodes it (X.690 8.18.1), and this compiler does not read one"
            )
        if isinstance(node, ast.BracedActual):
            written = self._reparse(node.raw, "value", label, node.scope)
            return self._value(written, built, label)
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
            if node.bound is not None and _item_value(node.name, built) is None:
                return self._mapped(node.bound, f"dummy {node.name}", built, label)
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

    def _mapped(self, held: ast.PreLowered, what: str, wanted: Asn1Type | None, label: str):
        """The value an actual parameter is, read where the instance is written (X.683 9.8): one of the type
        that governs its dummy, which maps to one of the type `wanted` where the dummy stands. An object
        is none."""
        if held.kind != _VALUE:
            raise Asn1SemanticError(
                f"{label}: {what} stands for a {held.kind}, not a value (X.683 9.6)"
            )
        self._hold_mapping(what, held.governor, wanted, label)
        return held.payload

    def _hold_mapping(
        self, what: str, governor: Asn1Type | None, wanted: Asn1Type | None, label: str
    ) -> None:
        """X.680 C.6.1: `what`, a value of `governor`, is written where a value of `wanted` is asked for."""

        def hold() -> None:
            for kind in map(_defined, (governor, wanted)):
                if isinstance(kind, Reference):
                    self._wait(kind, _NEEDED.format(label, kind.name))
            self._hold_alike(
                governor,
                wanted,
                f"{label}: {what} is a value of {_defined(governor).name}, which is none of "
                f"{_defined(wanted).name}",
                "C.6.1",
            )

        if governor is not None and wanted is not None:
            self._do(hold)

    def _hold_alike(self, one: Asn1Type, other: Asn1Type, said: str, clause: str) -> None:
        """Hold that the values of the type `one` are values of `other`'s, which `said` denies by `clause`: at once as
        far as the two are different types, and of two with types in them once those are all read."""
        if not _maps_to(one, other):
            raise Asn1SemanticError(
                _two_definitions(said, _item_apart(_defined(one), _defined(other)), clause)
            )
        if not isinstance(_defined(one), Primitive):
            self._shared.to_be_alike.append((self._shared.whose, (one, other, said, clause)))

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
        alt = built.named().get(node.name)
        if alt is None:
            raise Asn1SemanticError(f"{label}: {node.name!a} is not an alternative of {built.name}")
        return (node.name, self.value(node.value, alt.type, f"{label}.{node.name}"))

    def _open_type_value(self, node: ast.OpenTypeValue, built: Asn1Type, label: str) -> bytes:
        """X.681 14.6: `Type : Value` -- an open type holds the complete encoding of a value of
        the type written before the colon (`OpenType`), so that is what it lowers to."""
        if built is not None and not isinstance(built, (OpenType, Reference)):
            raise Asn1SemanticError(
                f"{label}: `Type : Value` is a value of an open type, not of {built.name} "
                f"(X.681 14.6)"
            )
        contained = self._type(node.type, f"{label} (open type value)")
        value = self.value(node.value, contained, label)
        self._hold_defaults_in(contained, value)
        try:
            return encode_tlv(contained.encode(value))
        except Asn1Error as exc:
            raise Asn1SemanticError(
                f"{label}: the open type value does not encode: {exc}"
            ) from None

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
        listed = all(map(_in_a_string, items))
        parts = [self.value(v, built, label) for v in items] if listed else []
        if not parts or not all(isinstance(p, str) for p in parts):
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
        names, positions = built.named(), set()
        for item in node.items:
            bit = names.get(item.name)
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
        self._spend(len(components))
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

        def hold() -> None:  # which can need the DEFAULT of an addition
            violation = additions_violation(built, out)
            if violation:
                raise Asn1SemanticError(f"{label}: {violation}")

        self._do(hold)
        return out

    def _value_named(self, name: str):
        """The value assignment a reference names, with the lowerer of the module that makes it."""
        own = self.index.assigned(name, ast.ValueAssignment)
        return (own, self) if own is not None else self._elsewhere(name, ast.ValueAssignment)

    def _assigned_value(self, assignment: ast.ValueAssignment) -> tuple[Asn1Type, object]:
        """The type a value assignment of this module gives its value, and that value. One that needs itself
        is refused. What is wrong with it is said of it, whatever it is needed for."""
        name = assignment.name
        read = functools.partial(self._governed_value, name, assignment, name)
        return self._once(self._value_units, name, f"value {name!a}", "X.680 16.2", read)

    def _governed_value(
        self, key: str, assignment: ast.ValueAssignment, label: str
    ) -> tuple[Asn1Type, object]:
        """What `assignment` gives, a value by its name or an instance's by its `key`: the type written there, and
        the value read against that type (X.680 16.2), by the names of this module."""
        governor = self._governing(key, assignment.type, label)
        return governor, self.value(assignment.value, governor, label)

    def _governing(self, key: str, node, label: str) -> Asn1Type:
        """The type `node` of the value `key`, one of its own: the value can be known before all of that is, as where
        it is an end of a range in it."""
        built = self._governors.get(key)
        if built is not None:
            return built
        unit = self._governor_units.get(key)
        if unit is None:
            read = functools.partial(self._governing, key, node, label)
            inside = frozenset(), self._shared.inside[1]
            unit = self._governor_units[key] = _Unit(label, read, inside)
        if unit.held_up() is None:
            with self._entering(unit):
                self._governors[key] = self._type(node, label)
        return self._governors.get(key) or self._forward(key, self._governors, unit, node)

    def _value_of(self, found: tuple, label: str, wanted: Asn1Type | None = None):
        """The value of `found`, an assignment `_value_named` found: `x C ::= red` is C's `red` wherever
        `x` is used, so it is not read against the type that names it, `wanted`, which has to be one
        its values map to (X.680 C.6.1)."""
        assignment, owner = found
        governor, value = owner._assigned_value(assignment)
        self._hold_mapping(ascii(assignment.name), governor, wanted, label)
        return value

    def _named_value(self, name: str, built: Asn1Type, label: str, what: str = ""):
        """A bare identifier as a value: one the type names (`_item_value`), or a
        valuereference assigned elsewhere in the module."""
        item = _item_value(name, built)
        if item is not None:
            return item
        found = self._value_named(name)
        if found is not None:
            return self._value_of(found, label, built)
        named = f"{what} {name!a}, which" if what else ascii(name)
        raise self._unknown(
            name,
            label,
            f"{label}: {named} is neither an enumeration item of {built.name} nor a value assigned "
            f"in this module or one it imports",
        )


def _item_value(name: str, built) -> int | None:
    """The number `built` gives the identifier `name`: an ENUMERATED's item or an INTEGER's named number.
    None where it gives it none. A BIT STRING's bits are named in braces, and nowhere else (X.680 22.9)."""
    if not isinstance(built, Primitive) or built.universal == Universal.BIT_STRING:
        return None
    return built.named().get(name)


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
    already resolved there (X.683 §9.8), so it is peeled with that mode spelled out. A type under
    an encoding prefix is tagged where the one after the prefix is (X.680 25.2), and has the prefix
    without the tag as well."""
    if isinstance(node, ast.PreLowered) and node.tag is not None:
        cls, number, explicit = node.tag
        return replace(node, tag=None), number, ("EXPLICIT" if explicit else "IMPLICIT"), cls
    if isinstance(node, ast.Tagged):
        cls = _TAG_CLASSES.get(node.tag_class)
        if cls is None:
            raise Asn1SemanticError(f"unknown tag class {node.tag_class!a}")
        return node.inner, node.number, node.mode, cls
    if isinstance(node, ast.Prefixed):
        inner, number, mode, cls = _peel_tag(node.inner)
        return (node if number is None else replace(node, inner=inner)), number, mode, cls
    return node, None, None, None


def _beneath(node):
    """The type `node` is, under its tags, encoding prefixes and constraints and the mark of a dummy."""
    while True:
        if isinstance(node, ast.Constrained):
            node = _with_its_table(node).inner
        elif isinstance(node, (ast.Tagged, ast.Prefixed)):
            node = node.inner
        elif isinstance(node, ast.DummyType):
            node = node.actual
        else:
            return node


def _is_dummy(node) -> bool:
    """Whether the type a tag is written over is a dummy reference, constrained or not, and under an encoding
    prefix or none."""
    while isinstance(node, (ast.Constrained, ast.Prefixed)):
        node = node.inner
    return isinstance(node, ast.DummyType) or getattr(node, "dummy", False)


def _in_a_string(item) -> bool:
    """Whether the value `item` may stand in a CharacterStringList (X.680 41.8): a string, a character by its cells
    or a reference, and no list."""
    if isinstance(item, ast.BracedValue):
        return all(isinstance(cell, ast.IntValue) for cell in item.items or ())
    return not isinstance(item, ast.IntValue)


def _target(node) -> str | None:
    """What a JER encoding control section calls the types of the kind of `node`, written in place (X.697 12.3.1)."""
    if isinstance(node, ast.Builtin):
        return node.name if node.name in ("ENUMERATED", "OCTET STRING") else None
    called = {ast.SequenceType: "SEQUENCE", ast.SetOfType: "SET OF", ast.ChoiceType: "CHOICE"}
    return called.get(type(node))


def _with_its_table(node: ast.Constrained) -> ast.Constrained:
    """`node` with a table constraint that comes after another constraint of a class's field given to the field,
    as one that comes first is (X.682 10.1). It keeps its place among the constraints."""
    for constraint in node.constraints:
        if isinstance(constraint, ast.TableConstraintNode):
            return replace(node, inner=replace(node.inner, table=constraint))
    return node


def _is_a_list(node) -> bool:
    return isinstance(node, (ast.SequenceOfType, ast.SetOfType))


def _by_name(nodes) -> dict[str, ast.ComponentNode]:
    """The components, or the alternatives, of a list by their names, the first of each."""
    items: dict[str, ast.ComponentNode] = {}
    for item in _unbracketed(nodes):
        if isinstance(item, ast.ComponentNode):
            items.setdefault(item.name, item)
    return items


def _second(names: list[str]) -> str:
    """The first of `names` that is there again before it."""
    seen: set[str] = set()
    return next(name for name in names if name in seen or seen.add(name))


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
    instantiates. A name in a constraint (a contained subtype) is not containment, a template's
    dummy hides a type of its name (X.683 8.4), and a reference into another module cannot close a
    cycle in this one."""
    assigned = set(node.type_assignments())
    assigned |= {a.name for a in node.assignments if isinstance(a, ast.ParameterizedAssignment)}
    graph: dict[str, tuple[str, ...]] = {}
    for assignment in node.assignments:
        names = assigned - set(getattr(assignment, "params", ()))
        if isinstance(assignment, ast.TypeAssignment):
            body = assignment.type
        elif isinstance(assignment, ast.ParameterizedAssignment) and isinstance(
            assignment.body, ast.TypeAssignment
        ):
            body = assignment.body.type
        else:
            continue
        found = {ref.name for ref in _types_held(body) if ref.module in (None, node.name)}
        graph[assignment.name] = tuple(sorted(found & names))
    return graph


def _types_held(notation):
    """Every reference to a type by which `notation` holds one: a component's, an element's, an alternative's, an
    actual parameter's, and none of a constraint's. An actual without a small letter may be a type's name, or a
    class's or an object set's."""
    stack = [notation]
    while stack:
        item = stack.pop()
        if isinstance(item, (ast.TypeRef, ast.ParameterizedRef)):
            yield item
            for actual in getattr(item, "actuals", ()):
                named = isinstance(actual, str) and actual[:1].isupper()
                stack.append(ast.type_called(actual) if named else actual)
        elif isinstance(item, ast.Constrained):
            stack.append(item.inner)
        elif isinstance(item, (tuple, list)):
            stack.extend(item)
        elif dataclasses.is_dataclass(item) and not isinstance(item, type):
            stack.extend(getattr(item, f.name) for f in dataclasses.fields(item))


def recursive_types(node: ast.ModuleNode) -> dict[str, tuple[str, ...]]:
    """Every type on a cycle of the containment graph, with its strongly connected component."""
    return _cycles(containment_graph(node))


def _cycles(graph: dict[str, tuple[str, ...]]) -> dict[str, tuple[str, ...]]:
    """Every name on a cycle of `graph`, with its strongly connected component (Tarjan's algorithm,
    iterative so a long chain of definitions cannot exhaust the stack): one whose component has more
    than one member, or that names itself."""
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


# --- information objects (X.681) -----------------------------------------------------------

#: How many rows an associated table may have once it has columns of linked objects: each object's row
#: is there once for every combination of what its links hold (X.681 13.4 b).
_MAX_ROWS = 65_536

#: The most types, values and elements of constraints that the definitions of a module may stand for, a bound of BCIR's own.
#: What a name stands for counts as often as something is made of it: with `A ::= INTEGER (B | B)`, `B ::= INTEGER (C | C)`
#: and so on, every line doubles what the first stands for. 3GPP's NR RRC, the largest module we know, counts 47,000.
_MAX_EXPANSION = 1 << 19


def _as_value(node):
    """What an object's notation says where the class it was read for is a type: a value by its reference,
    or from an object's field, or in braces."""
    if isinstance(node, str):
        return ast.RefValue(node)
    if isinstance(node, ast.BracedActual):
        return _read_at_last(node, "value")
    return (
        ast.FieldValue(node.object, node.fields) if isinstance(node, ast.ObjectFieldRef) else node
    )


def _as_values(spec: ast.ObjectSetSpec):
    """What an object set's notation says where its class is a type: a value set."""
    return _read_at_last(ast.BracedActual(printer.object_set(spec)), "value-set")


def _read_at_last(text: ast.BracedActual, production: str):
    """`text` read as the value or the value set it turned out to be; it stays text where it is none, for
    what asks for it to say so."""
    parser = Parser(text.raw, "<text>")
    try:
        read = parser.parse_value() if production == "value" else parser._value_set()
    except Asn1SyntaxError:
        return text
    return read if parser.current.kind == "end" else text


def _made_of_a_type(made):
    """The object or object set assignment `made`, read as one of a value or of a value set: what its
    class was taken for is a type."""
    governor = ast.type_called(made.object_class)
    if isinstance(made, ast.ObjectAssignment):
        return ast.ValueAssignment(made.name, governor, _as_value(made.object))
    held = ast.Constrained(governor, (_as_values(made.spec),))
    return ast.TypeAssignment(made.name, held, value_set=True)


def _of_a_type(f: ast.ClassField) -> ast.ClassField:
    """The field `f`, read as one of objects, of the type its governor turned out to be."""
    kind = "value" if f.kind == "object" else "value-set"
    default = f.default
    if f.has_default:
        default = _as_value(default) if kind == "value" else _as_values(default)
    return replace(f, type=ast.type_called(f.governor), governor=None, kind=kind, default=default)


def _has_lower(name: str) -> bool:
    """Whether `name` has a lower-case letter, as a class's has not (X.681 7.1)."""
    return any(c.islower() for c in name)


def _governor_class(cls: _Class, f: ast.ClassField) -> _Class:
    """The class that governs an object or object set field of `cls` (X.681 9.11, 9.12)."""
    governor = cls.home._class(f.governor)
    if governor is None:
        raise cls.home._unknown(
            f.governor,
            f"class {cls.defined}",
            f"class {cls.defined}: its field {f.name} is governed by {f.governor!a}, which is no "
            f"information object class (X.681 {'9.11' if f.kind == 'object' else '9.12'})",
        )
    return governor


def _hold_type_field(cls: _Class, f: ast.ClassField) -> None:
    """X.681 9.8, 9.10: the field that has the type of a variable-type value or value set field is a
    type field, of the class itself or of one its object fields lead to; and it may be left out, or
    has a DEFAULT, as the values do that need it."""
    clause = "9.8" if f.kind == "value" else "9.10"
    *links, last = f.type_field.split(".")
    holder = cls
    for link in links:
        step = holder.fields.get(link)
        holder = _governor_class(holder, step) if step and step.kind == "object" else None
        if holder is None:
            break
    named = holder.fields.get(last) if holder is not None else None
    if named is None or named.kind != "type":
        raise Asn1SemanticError(
            f"class {cls.name}: {f.name} takes its type from {f.type_field}, which is no type field "
            f"of the class or of one that its object fields lead to (X.681 {clause})"
        )
    if named.optional and not f.optional:
        raise Asn1SemanticError(
            f"class {cls.name}: {f.name} is not OPTIONAL, and {f.type_field}, which has its type, is "
            f"(X.681 {clause} a)"
        )
    if f.has_default and not named.has_default:
        raise Asn1SemanticError(
            f"class {cls.name}: {f.name} has a DEFAULT, and {f.type_field}, which has its type, has "
            f"none (X.681 {clause} b)"
        )


def _hold_finite(cls: _Class, finite: set[str]) -> None:
    """X.681 9.15: where an object of a class needs others, and those one of that class again, one of
    the fields on the way is OPTIONAL or has a DEFAULT; there would be no first object of it. Those that are known
    to have one, and so need none that has not, are `finite`: each class is gone through once."""
    way, at = [(cls, "", iter(cls.fields.values()))], {cls.identity: 0}
    while way:
        needing, _name, fields = way[-1]
        for f in fields:
            if f.governor is None or f.optional or f.has_default:
                continue
            try:
                governor = _governor_class(needing, f)
            except _NotAtHand:
                continue
            if governor.identity in finite:
                continue
            name = f"{needing.defined}.{f.name}"
            if governor.identity in at:
                around = way[at[governor.identity] :]
                back = [*(each for _cls, each, _fields in around[1:]), name]
                raise Asn1SemanticError(
                    f"class {around[0][0].name} has no finite object: {', '.join(back)} "
                    f"{'leads' if len(back) == 1 else 'lead'} back to it, and "
                    f"{'is not' if len(back) == 1 else 'none of them is'} OPTIONAL or given a "
                    f"DEFAULT (X.681 9.15)"
                )
            at[governor.identity] = len(way)
            way.append((governor, name, iter(governor.fields.values())))
            break
        else:
            way.pop()
            finite.add(needing.identity)


def _has_field_type(kind: Asn1Type, without: dict[int, object]) -> bool:
    """Whether `kind` is, or holds, the open type of a class's field. What is known to hold none is `without` one."""
    seen, pending = {}, [kind]
    while pending:
        at = pending.pop()
        if id(at) in seen or id(at) in without:
            continue
        seen[id(at)] = at
        if isinstance(at, OpenType):
            if at.field is not None:
                return True
        elif isinstance(at, Reference):
            if (
                at.ready()
            ):  # one that is not is refused, or names no type, and its module is refused for that
                pending.append(at.resolved())
        else:
            pending.extend(_leads_to(at))
    without.update(seen)
    return False


def _of_class(held, cls: _Class, label: str, clause: str):
    """`held`, an object or an object set, once it is one of `cls`: the class its own assignment names,
    under whatever name (X.681 8.2). Two definitions alike in every way are two classes."""
    if held.cls.identity != cls.identity:
        theirs, ours = held.cls.name, cls.name
        if theirs == ours:
            theirs, ours = held.cls.identity, cls.identity
        raise Asn1SemanticError(
            f"{label}: {held.name} is an object{' set' if isinstance(held, _Objects) else ''} of "
            f"{theirs}, not of {ours} ({clause})"
        )
    return held


def _told_by_its_text(cell) -> bool:
    """Whether a cell is a value set that is told from another by its notation, as a type is: one with a type
    in it, or with an inner type constraint, whose own parts may still wait for a type (X.680 51.6, 51.8)."""
    typed = (_constraints.OfType, _constraints.WithComponent, _constraints.WithComponents)
    return isinstance(cell, _constraints.Constraint) and any(
        isinstance(element, typed) for element in _constraints.elements(cell)
    )


def _objects_in(cell) -> tuple:
    """The objects a cell holds: an object field's one, an object set field's, and none of any other."""
    if isinstance(cell, _Objects):
        return cell.objects
    return (cell,) if isinstance(cell, _Object) else ()


def _der_key(kind: Asn1Type, value) -> bytes | str:
    """What two values of `kind` have alike in any two forms of one value: their DER, and where there is none, as of a
    local time (X.690 11.7.1), what they are in the model."""
    try:
        return encode_tlv(kind.encode(value))
    except Asn1Error:
        return _key(value)


def _takes_values(node) -> bool:
    """Whether a value set is all of it one taken from objects, `{Set.&id}` (X.681 15.8)."""
    return isinstance(node, _constraints.TypeReference) and "&" in node.name


def _left_out(obj: _Object, f: ast.ClassField, problem: _EmptyColumn) -> None:
    """X.681 15.13: information from objects that have none is no setting, except of a field that may
    be left out, and nothing else beside it. Such a field is left out, or has its DEFAULT."""
    node, owner = obj.settings[f.name]
    alone = isinstance(node, (ast.FieldValue, ast.ObjectFieldRef, ast.OpenTypeNode))
    if not (alone or _takes_values(node)) or node is f.default or not (f.optional or f.has_default):
        raise Asn1SemanticError(str(problem)) from None
    if f.has_default:
        obj.settings[f.name] = (f.default, obj.cls.home)
    else:
        del obj.settings[f.name]


def _look_ups(cells) -> int:
    """How many times something is looked up at most to say whether the cells of a column have a value."""
    return sum(cell.look_ups if isinstance(cell, _constraints.Constraint) else 1 for cell in cells)


def _cells_shared(known, cells, told_apart: bool) -> tuple:
    """What a cell of one column and a cell of another both hold: each is a value, or a value set as
    the constraint its values meet. Where one value has several forms (`_told_apart`), two that differ
    may be one, and what looks a value up with its type finds that out (`schema.cell_test`)."""
    shared = []
    for pair in itertools.product(known, cells):
        one, other = pair
        sets = [isinstance(cell, _constraints.Constraint) for cell in pair]
        if all(sets) or not (told_apart or (not any(sets) and _key(one) == _key(other))):
            shared.append(
                _constraints.Intersection(
                    tuple(c if s else _constraints.SingleValue(c) for c, s in zip(pair, sets))
                )
            )
        elif sets[0]:
            shared.extend([other] if _constraints.cell_admits(one, other) else [])
        elif _constraints.cell_admits(other, one):
            shared.append(one)
    return tuple(shared)


class _Linked:
    """What a table's columns want of the objects at one link (X.681 13.2 b): fields of theirs, and what those are
    linked to."""

    def __init__(self):
        self.own: list[str] = []
        self.further: list[str] = []

    @functools.cached_property
    def links(self) -> dict[str, "_Linked"]:
        """`further` by link, once there is an object that may have it: a column can be longer than any chain of
        objects is."""
        return _by_link(self.further)


def _by_link(chains) -> dict[str, _Linked]:
    """The columns `chains` of linked objects by the link that each begins with."""
    links: dict[str, _Linked] = {}
    for chain in chains:
        link, _, rest = chain.partition(".")
        wanted = links.setdefault(link, _Linked())
        (wanted.further if "." in rest else wanted.own).append(rest)
    return links


def _table_of(held: _Objects, rows: tuple[dict, ...]) -> ObjectSetTable:
    """A table of `held`. The identifier fields are those of its own class (X.681 9.9): several of its
    objects may be linked to one object, with one value of an identifier field there."""
    return ObjectSetTable(held.cls.name, rows, held.extensible, held.cls.unique)


def _leads_to(node) -> list:
    """What `node`, a type or a row or table of types, holds: every type in it, and an open type's table.
    A reference to a type by its name holds none. A type holds the list of its components or alternatives, as the one
    that it is under another tag or constraint does, and what is in that is asked of the list."""
    if isinstance(node, tuple):
        return [each.type for each in node]
    if isinstance(node, dict):
        return [cell for cell in node.values() if isinstance(cell, Asn1Type)]
    if isinstance(node, ObjectSetTable):
        return list(node.rows)
    if isinstance(node, OpenType):
        return [node.table] if node.table is not None else []
    if isinstance(node, Primitive):
        return [node.contains] if node.contains is not None else []
    if isinstance(node, (SequenceOf, SetOf)):
        return [node.element]
    if isinstance(node, Choice):
        return [node.alternatives]
    if isinstance(node, (Sequence, Set)):
        return [node.components]
    return []


def _reaches(node) -> list | tuple:
    """What `_leads_to` says, and what is no part of its type: the table of the relation a value is in, and
    its constraint, which leads to the types that it names."""
    if isinstance(node, _constraints.Constraint):
        return _constraints.types_in(node)
    held = _leads_to(node)
    relation = getattr(node, "table_relation", None)
    if relation is not None:
        held.append(relation.table)
    if getattr(node, "constraint", None) is not None:
        held.append(node.constraint)
    return held


def _strong_components(roots, found: dict[int, int]) -> None:
    """Which strongly connected component each node `_reaches` finds from `roots` is in, by the nodes'
    identities (Tarjan's algorithm, iterative as in `recursive_types`): put in `found`, where those are
    that are known."""
    index: dict[int, int] = {}
    low: dict[int, int] = {}
    stack: list[int] = []
    for root in roots:
        if id(root) in found:
            continue
        index[id(root)] = low[id(root)] = len(index)
        stack.append(id(root))
        work = [(id(root), iter(_reaches(root)))]
        while work:
            at, others = work[-1]
            for other in others:
                if id(other) in found:
                    continue
                if id(other) not in index:
                    index[id(other)] = low[id(other)] = len(index)
                    stack.append(id(other))
                    work.append((id(other), iter(_reaches(other))))
                    break
                low[at] = min(low[at], index[id(other)])  # on the stack
            else:
                work.pop()
                if work:
                    low[work[-1][0]] = min(low[work[-1][0]], low[at])
                if low[at] == index[at]:
                    while at not in found:
                        found[stack.pop()] = at


def _cut_cycles(shared: _Shared) -> None:
    """Put a reference in each row where a type of it leads back to the row, as a type that contains
    itself has one (`_Forward`): a message's object holds the message, whose parameters are an open type
    over the object set that object is in. No row waits for a type by now, so what one leads to is what it will be."""
    rows, shared.rows = shared.rows, []
    component = shared.components
    _strong_components([row for row, _ in rows], component)
    shared.rows_seen.extend(row for row, _ in rows)
    cuts = [
        (row, name, called.get(name) or name)
        for row, called in rows
        for name, cell in row.items()
        if isinstance(cell, Asn1Type) and component.get(id(cell)) == component[id(row)]
    ]
    for row, name, called in cuts:
        row[name] = Reference(called, {called: row[name]}, called, (called, called))


#: X.680 21.6's special values, as the model's floats.
_SPECIAL_REALS = {
    "PLUS-INFINITY": math.inf,
    "MINUS-INFINITY": -math.inf,
    "NOT-A-NUMBER": math.nan,
}


def _universal_of(built) -> int | None:
    built = _defined(built)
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
    built = _defined(built)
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


#: The types whose values map to one another's though they are of different types: the strings of X.680 C.5.2, with the
#: two times that are VisibleStrings under a tag (46.3, 47.3), and an ObjectDescriptor, which is a GraphicString under
#: one (48.3).
_MAPPED_STRINGS = (
    frozenset(
        (
            Universal.UTF8_STRING,
            Universal.NUMERIC_STRING,
            Universal.PRINTABLE_STRING,
            Universal.IA5_STRING,
            Universal.VISIBLE_STRING,
            Universal.UNIVERSAL_STRING,
            Universal.BMP_STRING,
            Universal.GENERALIZED_TIME,
            Universal.UTC_TIME,
        )
    ),
    frozenset((Universal.GRAPHIC_STRING, Universal.OBJECT_DESCRIPTOR)),
)


def _maps_to(governor: Asn1Type, wanted: Asn1Type) -> bool:
    """Whether a value of `governor` can stand where one of `wanted` is asked for (X.680 C.4-C.6), as far as the types
    in them do not tell. Which of its values does is asked of each (`_misfit`)."""
    here, there = _defined(governor), _defined(wanted)
    if _one_kind(here, there):
        return True
    kinds = {getattr(kind, "universal", None) for kind in (here, there)}
    return any(kinds <= group for group in _MAPPED_STRINGS)


def _one_kind(one: Asn1Type, other: Asn1Type) -> bool:
    """Whether two types are the same but for what is in them, under their tags, their constraints and the names of their
    numbers or bits (X.680 C.4.2 to C.4.6): an enumeration by its items, and an open type by the field that it is of,
    `ANY DEFINED BY a` being an ANY. What is in two that have types in them is compared once those are read
    (`_Definitions`)."""
    if type(one) is not type(other):
        return False
    if isinstance(one, Primitive):
        return one.universal == other.universal and _item_apart(one, other) is None
    if isinstance(one, OpenType):
        return one.name == other.name or one.field is other.field is None
    if isinstance(one, (SequenceOf, SetOf)):
        return one.identifier == other.identifier
    return one.extensible == other.extensible and pdv_name(one) == pdv_name(other)


def _two_definitions(said: str, way: str | None, clause: str) -> str:
    """The words for two types that are not of one definition, which `said` begins: with the way to where they are apart,
    if that is within them."""
    return f"{said}{f': the two definitions are apart at {way}' if way else ''} (X.680 {clause})"


def _item_apart(one: Asn1Type, other: Asn1Type) -> str | None:
    """The first item that only one of two enumerations has, or has there: those of the root in the order of their names,
    each with its number (X.680 C.3.2.2 c), and then the additions as they are written. "..." where only one of two
    enumerations, SEQUENCEs, SETs or CHOICEs has the marker; None for any other two types."""
    if type(one) is not type(other):
        return None
    if isinstance(one, (Sequence, Set, Choice)):
        return None if one.extensible == other.extensible else "..."
    if {getattr(kind, "universal", None) for kind in (one, other)} != {Universal.ENUMERATED}:
        return None
    alike, itself = one.told("alike", set), other.told("itself", object)
    if itself not in alike:
        for mine, theirs in (
            (_root_items(one), _root_items(other)),
            (one.enum_extension or (), other.enum_extension or ()),
        ):
            if mine != theirs:
                pairs = itertools.zip_longest(mine, theirs)
                return next((other or one)[0] for one, other in pairs if one != other)
        alike.add(itself)
    return None if one.enum_extensible == other.enum_extensible else "..."


def _root_items(kind: Primitive) -> tuple:
    """The items of an enumeration's root, each with its number, in the order of their names."""
    return tuple(sorted(kind.enumeration or ()))


def _held_constraint(constraint, built: Asn1Type, label: str):
    """`constraint` once every value it writes is one of `built`'s: `INTEGER ("a")` names no INTEGER,
    bounded nothing, and the type was encoded as an unconstrained one.

    A range of a DATE, TIME-OF-DAY, DATE-TIME or DURATION is kept by its text alone. X.680 orders
    times by rules of their own, and no encoding sees such a range (X.691 10.3.18), so the checker
    answers that it does not know what one admits."""
    universal = _universal_of(built)
    kind = _resolved(built)
    described = universal == Universal.OBJECT_DESCRIPTOR
    strings = _is_a_string(kind)
    lists = isinstance(kind, (SequenceOf, SetOf))
    fielded = isinstance(kind, (Sequence, Set, Choice)) or universal in _FIELDED
    # One of its identifiers, or the number one of them has, which is the same item to every rail.
    items = None
    if universal == Universal.ENUMERATED:
        items = kind.told("numbers", lambda: frozenset(kind.named().values()))

    def held(value) -> None:
        problem = _misfit(built, value)
        if items is not None and not problem and value not in items:
            problem = f"{value} is the number of no item of {built.name} (X.680 20)"
        if problem:
            raise Asn1SemanticError(f"{label}: constraint {constraint}: {problem}")

    def applies(applicable: bool, what: str, clause: str) -> None:
        if not applicable:
            raise Asn1SemanticError(
                f"{label}: constraint {constraint}: {what}, not {kind.name} (X.680 {clause})"
            )

    def go(node, alphabet=False):
        if isinstance(node, _constraints.SingleValue):
            held(node.value)
        elif isinstance(node, _constraints.Size):  # a constraint on an INTEGER (51.5.3)
            sized = lists or strings or described or universal in _SIZED
            applies(sized, "SIZE constrains a string, a SEQUENCE OF or a SET OF", "51.5")
            return _constraints.Size(_held_constraint(node.inner, _INTEGER, label))
        elif alphabet and isinstance(
            node, (_constraints.PermittedAlphabet, _constraints.Unmodelled)
        ):
            raise Asn1SemanticError(
                f"{label}: constraint {node}: FROM holds a value, a type, a range or a SIZE, and no other "
                f"element (X.680 51.7.3)"
            )
        elif isinstance(node, _constraints.PermittedAlphabet):  # one on its string type (51.7.3)
            applies(strings or described, "FROM constrains a restricted character string", "51.7")
            return _constraints.PermittedAlphabet(go(node.inner, True))
        elif type(node) is _constraints.Unmodelled:
            for word, applicable, what, clause in (
                ("PATTERN ", strings, "a restricted character string", "51.9"),
                ("WITH COMPONENT ", lists, "a SEQUENCE OF or a SET OF", "51.8.4"),
                ("WITH COMPONENTS ", fielded, "a type with components", "51.8.5"),
                ("SETTINGS ", universal == Universal.TIME, "a TIME type", "51.10"),
            ):
                if node.text.startswith(word):
                    applies(applicable, f"{word}constrains {what}", clause)
            return _constraints.Unmodelled(node.text)
        elif isinstance(node, _constraints.ValueRange) and universal in _ORDERED_TIMES:
            for end in (node.lower, node.upper):
                if end is not None:
                    held(end)
            return _constraints.Unmodelled(str(node).removeprefix("(").removesuffix(")"))
        elif isinstance(node, _constraints.ValueRange):
            applies(
                not alphabet or universal in _constraints.BY_CHARACTERS,
                "a range in a FROM is of the characters of a BMPString, IA5String, NumericString, "
                "PrintableString, UTF8String, UniversalString or VisibleString",
                "51.1",
            )
            applies(
                alphabet or universal in (Universal.INTEGER, Universal.REAL),
                "a value range constrains an INTEGER, a REAL or a DATE, TIME-OF-DAY, DATE-TIME or "
                "DURATION",
                "51.4.2",
            )
            for end in (node.lower, node.upper):
                if end is not None:
                    held(end)
        elif isinstance(node, (_constraints.Union, _constraints.Intersection)):
            return type(node)(tuple(go(part, alphabet) for part in node.parts))
        elif isinstance(node, _constraints.Extensible):
            additions = None if node.additions is None else go(node.additions, alphabet)
            return _constraints.Extensible(go(node.root, alphabet), additions)
        elif isinstance(node, _constraints.Except):
            base = None if node.base is None else go(node.base, alphabet)
            return _constraints.Except(base, go(node.excluded, alphabet))
        return node

    return go(constraint)


def _contents_among(constraints) -> bool:
    """Whether one of the `constraints` is a contents constraint (X.682 11)."""
    return any(isinstance(c, ast.ContentsConstraintNode) for c in constraints)


def _hold_identification(built: Asn1Type, label: str) -> None:
    """That `built`, under a constraint that is no user-defined one, is not EMBEDDED PDV or CHARACTER STRING."""
    identified = pdv_name(built)
    if identified in ("EMBEDDED PDV", "CHARACTER STRING"):
        raise Asn1SemanticError(
            f"{label}: a constraint on {identified} can fix its identification, and PER then "
            f"encodes the data value alone (X.691 10.3.15, 28.1, 31.1); this compiler does "
            f"not read one"
        )


def _hold_a_string(built: Asn1Type, label: str) -> None:
    """X.682 11.3: the types that a contents constraint is one on."""
    strings = (Universal.OCTET_STRING, Universal.BIT_STRING)
    if not isinstance(built, Primitive) or built.universal not in strings or built.named_bits:
        raise Asn1SemanticError(
            f"{label}: a contents constraint applies only to OCTET STRING and to "
            f"BIT STRING without a NamedBitList (X.682 11.3)"
        )


def _is_a_string(kind: Asn1Type) -> bool:
    """Whether `kind` is a restricted character string type, which ObjectDescriptor is not (X.680 41, 48)."""
    universal = kind.universal if isinstance(kind, Primitive) else None
    return is_restricted_string(universal) and universal != Universal.OBJECT_DESCRIPTOR


def _places(kind: Sequence | Set) -> dict[str, tuple[int, Component]]:
    """Each component of a SEQUENCE or SET as a value has it (`flat_components`), by its name, with where it is."""
    return {part.name: (at, part) for at, part in enumerate(flat_components(kind.components))}


def _unread(kind: Sequence | Set) -> list[Component]:
    """The components of a SEQUENCE or SET whose DEFAULTs may still be to be read, the first last."""
    parts = flat_components(kind.components)
    return [part for part in reversed(parts) if isinstance(part.default, DefaultToRead)]


def _told_apart(kind) -> bool:
    """Whether a value of `kind` has one form in the model, so that a constraint which names one is held to
    the constraints before it (X.680 50.10, 50.11). One with parts may have a component at its DEFAULT or
    leave it out, a time has several notations, and a bit string with named bits any zeros at its end."""
    if not isinstance(kind, Primitive) or (kind.universal == Universal.BIT_STRING and kind.numbers):
        return False
    return kind.universal in _TOLD_APART or is_restricted_string(kind.universal)


def _additions(kind):
    """A test of whether a value is one that `kind` has among its extension additions: an item, an
    alternative or a component that its extension root does not have (X.680 50.8)."""
    if isinstance(kind, Primitive) and kind.enum_extension:
        numbers = kind.told("additions", lambda: frozenset(n for _, n in kind.enum_extension))
        return lambda value: value in numbers
    if not isinstance(kind, (Sequence, Set, Choice)):
        return lambda value: False

    def tell() -> frozenset:
        chosen = isinstance(kind, Choice)
        parts = kind.alternatives if chosen else flat_components(kind.components)
        return frozenset(part.name for part in parts if part.extension)

    names = kind.told("additions", tell)
    if isinstance(kind, Choice):
        return lambda value: value[0] in names
    return lambda value: not names.isdisjoint(value)


def _characters_of(kind: Asn1Type) -> int | None:
    """The number of the string type whose characters a constraint on `kind` ranges over, or None."""
    held = isinstance(kind, Primitive) and is_restricted_string(kind.universal)
    return int(kind.universal) if held else None


class _Definitions:
    """Which of the types that were compared are of identical definitions (X.680 C.3), whatever tags and constraints each
    has itself (C.4.2, C.4.3).

    The standard compares two notations once every name in them is replaced by what it stands for. Here it is what they
    were read as, so nothing is apart that is identical there, but two ways to write one thing are one: MIN and the number
    that it is, a version bracket with its number and without. Of the tags of a part the outermost counts, by its class and
    number, since an IMPLICIT one leaves nothing of the next; and none counts of a CHOICE whose root is tagged 0 to n-1, as
    automatic tagging does: C.3.2.2 h) puts the alternatives in the order of their names before C.3.2.3 d) tags them,
    and C.7.3 has two orders of them as two definitions. Of a time's DEFAULT, and of a constraint on a time or an
    EXTERNAL, only that there is one counts, since names and ways to write a time stand in it as they were written. And
    types that name a class or an object set are compared as others are, where C.3.3 takes no two for identical: RFC 5912
    has DEFAULTs of such types that are named values."""

    def __init__(self):
        #: Of what was found to be alike, by identity, each toward the one that stands for all that are alike to it, and
        #: for how many that one stands: what is alike to one of them is alike to every other.
        self._toward: dict[int, int] = {}
        self._many: dict[int, int] = {}
        self._kept: list = []  # whose identities those are, which are another's once a thing is gone

    def apart(self, one: Asn1Type, other: Asn1Type) -> str | None:
        """The way to the first place where the definitions of two types are apart, by the names of components: "" for the
        types themselves, None where they are identical. What leads back to what is being compared is alike there."""
        alike = False
        try:
            found = self._found_apart(one, other)
            alike = found is None
        finally:
            if not alike:  # so what was taken for alike on the way may be none
                self.__init__()
        names = []
        while found:
            found, name = found
            names += [name] if name else []
        path = (f".{name}" if name[0] != " " else name for name in reversed(names))
        return None if alike else "".join(path)[1:]

    def _found_apart(self, one: Asn1Type, other: Asn1Type) -> tuple | None:
        """The place that `apart` answers, as the place that it is in and its name there."""
        defaults, todo = [], [((), one, other)]
        while todo:
            way, *pair = todo.pop()
            mine, theirs = map(_resolved, pair)
            if mine is theirs:
                continue
            if not _one_kind(mine, theirs):
                item = _item_apart(mine, theirs)
                return way if item is None else (way, item)
            types: list[tuple[str, Asn1Type, Asn1Type]] = []  # what is next, each by its name here
            if way and not _said_alike(mine, theirs, types):
                return way
            if not self._known(_inside(mine), _inside(theirs)):
                parts = _listed(mine), _listed(theirs)
                by_place = isinstance(mine, Choice) and all(map(_tagged_by_place, parts))
                for a, b in itertools.zip_longest(*parts):
                    if a is None or b is None or not a.like(b, by_place and not a.extension):
                        return way, (b or a).name
                    if a.held is not None:
                        defaults.append(((way, a.name), a.held, b.held))
                    types.append((a.name, a.type, b.type))
            todo += [((way, name), a, b) for name, a, b in reversed(types)]
        for at, a, b in defaults:
            if _key(a.default) != _key(b.default) and not holds_default(b, a.default):
                return at
        return None

    def _known(self, one, other) -> bool:
        """Whether two are known to be alike, as they are from now on, if nothing is found apart."""
        a, b = id(one), id(other)
        while a in self._toward:
            a = self._toward[a]
        while b in self._toward:
            b = self._toward[b]
        if a == b:
            return True
        if self._many.get(a, 1) > self._many.get(b, 1):
            a, b = b, a
        self._toward[a] = b
        self._many[b] = self._many.get(b, 1) + self._many.get(a, 1)
        self._kept += (one, other)
        return False


def _inside(kind: Asn1Type):
    """What is in a type, which is its own whatever tags and constraints it is under; None of one without parts."""
    names = ("components", "alternatives", "element")
    return next((getattr(kind, name) for name in names if hasattr(kind, name)), None)


class _Part(NamedTuple):
    """A component, an alternative or an element, and what a definition says of it beside its type."""

    name: str
    extension: bool
    bracket: int | None  # which among those of its definition, if it is in one
    optional: bool
    has_default: bool
    tag: tuple | None  # the outermost
    type: Asn1Type
    held: Component | None  # itself, where its DEFAULT is to be compared

    def like(self, other: _Part, whatever_its_tag: bool) -> bool:
        return self[:5] == other[:5] and (whatever_its_tag or self.tag == other.tag)


def _listed(kind: Asn1Type) -> list[_Part]:
    """The parts of a definition in the order in which two are compared: the additions after the root, and the root of a
    SET or a CHOICE by its names (X.680 C.3.2.2 g, h; C.3.2.4)."""
    if isinstance(kind, (SequenceOf, SetOf)):
        element = kind.element
        return [_Part(" element", False, None, False, False, _outermost(element), element, None)]
    root = [comp for comp in _inside(kind) if not comp.extension]
    if not isinstance(kind, Sequence):
        root.sort(key=lambda comp: comp.name)
    out, brackets = [], 0
    for comp in (*root, *(comp for comp in _inside(kind) if comp.extension)):
        brackets += comp.group is not None
        bracket = None if comp.group is None else brackets
        for each in (comp,) if comp.group is None else comp.group:
            own = () if each.tag is None else ((each.tag_class, each.tag),)
            tag, kept = _outermost(each.type, own), each.has_default and not _is_a_time(each.type)
            out.append(
                _Part(
                    each.name,
                    comp.extension,
                    bracket,
                    each.optional,
                    each.has_default,
                    tag,
                    each.type,
                    each if kept else None,
                )
            )
    return out


def _tagged_by_place(parts: list[_Part]) -> bool:
    """Whether the alternatives of a CHOICE's root have the tags [0], [1] and so on, in some order."""
    root = [part.tag for part in parts if not part.extension]
    return set(root) == {(TagClass.CONTEXT, k) for k in range(len(root))}


def _is_a_time(kind: Asn1Type) -> bool:
    return getattr(_resolved(kind), "universal", None) in TIME_TYPES


def _outermost(kind: Asn1Type, own: tuple = ()) -> tuple | None:
    """The class and number of the outermost tag that a part of the type `kind` has, `own` where it is written on the part
    itself; None of one that has but the tag of its built-in type."""
    while not own:
        own = tuple(tag[:2] for tag in kind.tags or ())
        if not isinstance(kind, Reference):
            break
        kind = kind.resolved()
    return own[0] if own else None


def _said_alike(mine: Asn1Type, theirs: Asn1Type, types: list) -> bool:
    """Whether two definitions say the same of a part of the type `mine` and of one of the type `theirs`, two of one kind
    (`_one_kind`), beside what is in those types. The types in what they say go to `types`, to be compared after that."""
    if isinstance(mine, OpenType) and mine.name != theirs.name:  # `KLT.&T`, `ANY DEFINED BY a`
        return False
    if {*getattr(mine, "numbers", ())} != {*getattr(theirs, "numbers", ())}:
        return False
    a, b = getattr(mine, "constraint", None), getattr(theirs, "constraint", None)
    if _is_a_time(mine) or pdv_name(mine) is not None:
        a, b = a is not None, b is not None
    others = (
        "contains", "encoded_by", "table_values", "table_extensible", "table_relation", "table", "field", "value_field",
        "governing", "governing_fields", "governing_levels",
    )  # fmt: skip
    return _alike(a, b, types) and all(
        _alike(getattr(mine, name, None), getattr(theirs, name, None), types) for name in others
    )


def _alike(one, other, types: list) -> bool:
    """Whether two constraints, two tables or whatever else definitions say come to the same: the parts of a union or an
    intersection in the order written, however they are put in parentheses."""
    if one is other:
        return True
    if isinstance(one, Asn1Type) and isinstance(other, Asn1Type):
        types.append(("", one, other))
        return _outermost(one) == _outermost(other)
    if type(one) is not type(other):
        return False
    if isinstance(one, (_constraints.OfType, _constraints.Containing)):
        rules = (getattr(each, "encoded_by", None) for each in (one, other))
        return len({*rules}) == 1 and _alike(one.type, other.type, types)
    if isinstance(one, _constraints.FromObjects):
        return one.extensible == other.extensible and _alike(one.column, other.column, types)
    if isinstance(one, (_constraints.Union, _constraints.Intersection)):
        one, other = _flattened(one), _flattened(other)
    elif isinstance(one, dict):  # a row of a table
        if one.keys() != other.keys():
            return False
        one, other = [*one.values()], [other[name] for name in one]
    elif isinstance(one, _MADE_OF_OTHERS):
        names = [f.name for f in dataclasses.fields(one)]
        one, other = ([getattr(each, name) for name in names] for each in (one, other))
    elif not isinstance(one, (tuple, list)):
        return _key(one) == _key(other)
    return len(one) == len(other) and all(map(_alike, one, other, itertools.repeat(types)))


def _flattened(held) -> list:
    """The parts of a union, or of an intersection, those of one in it among them."""
    out = []
    for part in held.parts:
        out += _flattened(part) if type(part) is type(held) else [part]
    return out


#: What a definition says that is made of constraints, of types and of names.
_MADE_OF_OTHERS = (
    _constraints.Extensible,
    _constraints.Except,
    _constraints.Size,
    _constraints.PermittedAlphabet,
    _constraints.WithComponent,
    _constraints.WithComponents,
    ObjectSetTable,
    Relation,
)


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
    way = Way()
    while way.on(built):
        if built.tags:  # a tagged CHOICE has a tag an IMPLICIT one can replace
            return False
        if not isinstance(built, Reference):
            break
        built = built.resolved()
    return isinstance(built, (Choice, OpenType))


def _reference_name(node) -> str | None:
    """The type reference `node` is written as under its tags and constraints, or None."""
    node = _beneath(node)
    if isinstance(node, ast.PreLowered):
        return node.reference
    return node.name if isinstance(node, ast.TypeRef) else None


def _reference_itself(node) -> str:
    """The type reference that `node` is, its prefixes aside: the name that XML has for a value of it (X.680 26.10, X.681
    14.12). It is "" for any other type, a constrained reference too, which has the name of Table 4 there. A dummy is
    what its actual is (X.683 9.7)."""
    while not isinstance(node, ast.TypeRef):
        if isinstance(node, (ast.Tagged, ast.Prefixed)):
            node = node.inner
        elif isinstance(node, ast.DummyType):
            node = node.actual
        elif isinstance(node, ast.PreLowered) and node.written is not None:
            node = node.written[0]
        else:
            return ""
    return node.name


def _render_name(node) -> str:
    if isinstance(node, ast.DummyType):
        return _render_name(node.actual)
    if isinstance(node, ast.Prefixed):  # another type to JER alone
        return _render_name(node.inner)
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


class _Index:
    """What the text of a module says of names, each looked up and not searched for. It is one for all that read the
    module, its own lowerer and those of the modules that import from it (`LoweredModule.index`)."""

    def __init__(self, node: ast.ModuleNode):
        self.node = node
        self.types = node.type_assignments()
        #: X.681's assignments: classes (9), objects (11) and object sets (12). `CLASS.&field` is the
        #: type the class gives a value field, and an open type only of a type field, so a front end
        #: that does not read the class has to guess which. And X.683 8.2's parameterized assignments.
        #: They are NOT lowered eagerly: 9.7 makes instantiation a substitution of actuals for dummy
        #: references, so there is nothing to build until a reference supplies them.
        self.classes, self.objects, self.object_sets, self.parameterized = (
            {made.name: made for made in node.assignments if isinstance(made, kind)}
            for kind in (
                ast.ClassAssignment,
                ast.ObjectAssignment,
                ast.ObjectSetAssignment,
                ast.ParameterizedAssignment,
            )
        )
        #: Those of the last that were found to be ones (`_hold_template`), each with what its uses of each
        #: dummy let that stand for.
        self.held: dict[str, dict[str, tuple[str, ...]]] = {}
        #: The module that makes what this one offers by a name, once that was asked for (`_maker`).
        self.makers: dict[str, object] = {}
        #: A name is assigned once: the parser refuses it twice.
        self._assigned = {made.name: made for made in node.assignments}
        #: Those of the types that are value sets (X.680 16.6), which is an assignment of another kind.
        self.value_sets = frozenset(
            made.name for made in node.assignments if getattr(made, "value_set", False)
        )
        self._listed: dict[str, list[str]] = {}
        self._braced: dict[str, list[str]] = {}
        for item in node.imports:
            for name in item.symbols:
                self._listed.setdefault(name, []).append(item.module)
            for name in item.templates:
                self._braced.setdefault(name, []).append(item.module)
        self._exported = None if node.exports is None else frozenset(node.exports)
        #: What its IMPORTS takes from each module, none of them twice (13.16 e).
        self.groups = {item.module: item for item in node.imports}
        self.modules = tuple(self.groups)
        #: Those that it identifies by a value reference, or with one in the object identifier (13.9).
        self.by_reference = frozenset(item.module for item in node.imports if _references(item))

    def assigned(self, name: str, kind=object):
        """The assignment of `kind` the module makes under `name`, None where it makes none."""
        made = self._assigned.get(name)
        return made if isinstance(made, kind) else None

    def listed(self, name: str) -> list[str]:
        """The module of each place at which its IMPORTS lists `name`."""
        return self._listed.get(name, [])

    def braced(self, name: str) -> list[str]:
        """The module of each place at which its IMPORTS writes `name {}` (X.683 9.1)."""
        return self._braced.get(name, [])

    def sources(self, name: str) -> list[str]:
        """The modules its IMPORTS lists `name` from, each once."""
        return list(dict.fromkeys(self.listed(name)))

    def exports(self, name: str) -> bool:
        """Whether other modules may refer to `name` in it: where it lists what it EXPORTS, only what it
        lists (X.680 13.13 b, 13.14)."""
        return self._exported is None or name in self._exported


def _only_itself(module: str, reference: Reference) -> str:
    """What is wrong with a definition that comes back to itself and to no type on the way."""
    return (
        f"module {module}: {reference.name} is defined only as a reference to itself "
        f"({' -> '.join(reference.cycle)}); a recursive definition has to pass "
        f"through a SEQUENCE, SET, CHOICE, SEQUENCE OF or SET OF, or it names no "
        f"type"
    )


def _defined(built):
    """The type `built` names, as far as its references lead by now, but for the constraints that are still to
    be read (`_Forward.defined`)."""
    way = Way()
    with contextlib.suppress(Asn1Error):
        while isinstance(built, Reference) and way.on(built):
            built = built.defined()
    return built


def _as_far(built):
    """The type `built` names, as far as its references lead by now."""
    way = Way()
    with contextlib.suppress(Asn1Error):
        while isinstance(built, Reference) and way.on(built):
            built = built.resolved()
    return built


def _resolved(built):
    """A recursive reference's target, once the module is complete; any other type itself."""
    there = _as_far(built)
    return built if isinstance(there, Reference) else there


class SiblingRefused(Asn1SemanticError):
    """A sibling module (`lower_modules`) could not build a type this module needs from it, or one of
    an object of it: the refusal, `cause`, is the sibling's, and is reported as the sibling's, not
    as this module's, whatever modules it was needed through."""

    def __init__(self, sibling: "Lowerer", cause: Exception):
        super().__init__(f"imports from {sibling.node.name}, which refuses: {cause}")
        self.module, self.key, self.cause = sibling.node.name, sibling.key, cause


class _SiblingTypes(Mapping):
    """A sibling module's types, each built by its own lowerer when first asked for."""

    def __init__(self, lowerer: "Lowerer"):
        self._lowerer = lowerer

    def __contains__(self, name) -> bool:
        return name in self._lowerer.assignments

    def __getitem__(self, name):
        if name not in self._lowerer.assignments:
            raise KeyError(name)
        try:
            return self._lowerer._type_by_name(name)
        except _NotAtHand as exc:  # which its own module is refused for
            raise SiblingRefused(self._lowerer, exc) from exc

    def __iter__(self):
        return iter(self._lowerer.assignments)

    def __len__(self) -> int:
        return len(self._lowerer.assignments)


class _Sibling:
    """A module lowered beside this one (`lower_modules`), seen through its own lowerer: the
    attributes an imported `LoweredModule` offers, live."""

    def __init__(self, lowerer: "Lowerer"):
        self.lowerer = lowerer
        self.module = self  # `imported.module.types`, as a LoweredModule spells it
        self.types = _SiblingTypes(lowerer)

    @property
    def node(self):
        return self.lowerer.node

    @property
    def imports(self):
        return self.lowerer.imported

    @property
    def index(self):
        return self.lowerer.index


class _Reach(Mapping):
    """What the names of modules denote in one of them: what its IMPORTS takes from, None where that is no module at
    hand, and what `others` has by any other name. A module lowered beside it is there by its key, and is what `beside`
    has by that: a `_Sibling` until all of them are run, and from then on what its lowerer made (`all_run`)."""

    def __init__(self, taken: Mapping, others: Mapping, beside: dict[str, object]):
        self._taken, self._others, self.beside = taken, others, beside

    def __getitem__(self, name):
        found = self._taken[name] if name in self._taken else self._others.get(name)
        if found is None:
            raise KeyError(name)
        return self.beside[found] if isinstance(found, str) else found

    def __iter__(self):
        return (name for name in {**self._others, **self._taken} if name in self)

    def __len__(self) -> int:
        return sum(1 for _name in self)


def sibling_lowerers(
    nodes: dict[str, ast.ModuleNode], reach: dict[str, Mapping], others: Mapping | None = None
) -> dict[str, "Lowerer"]:
    """One lowerer per module of a set that import one another. `reach[key]` is what the names of modules denote in the
    module `key`, and `others` what a name that is not there does: a key of `nodes`, a module already lowered, or None
    for no module at hand. X.680 lets two modules import from each other (RFC 5912's PKIX1Explicit-2009 and
    PKIX1Implicit-2009 do), which no import order can lower one at a time; a type one of them needs
    from the other is built, by the other's lowerer, when it is first referenced. `read()` each, then
    `run()` each to lower it, and then say that they are (`all_run`)."""
    shared, beside = _Shared(), {}
    lowerers = {key: Lowerer(node, {}, shared) for key, node in nodes.items()}
    for key, lowerer in lowerers.items():
        beside[key] = _Sibling(lowerer)
        lowerer.key, lowerer.imported = key, _Reach(reach[key], others or {}, beside)
    for lowerer in lowerers.values():
        lowerer.settle()
    return lowerers


def all_run(lowerers: dict[str, "Lowerer"], made: dict[str, LoweredModule]) -> None:
    """What the lowerers of `sibling_lowerers` have `made`, by the same keys, once each of them is run. A module stands
    for more by now where one that was run after it had more of it read. And it has the others as they are lowered, as
    what imports from it later has them: what that needs of any of them is read for it and is part of it (`_child`)."""
    for key, module in made.items():
        lowerer = lowerers[key]
        module.size = lowerer.size
        module.index.makers.clear()
        lowerer.imported.beside[key] = module


def identifier(oid: ast.OidValue | None) -> tuple[int, ...] | None:
    """The arcs of a module's object identifier, its own or the one IMPORTS gives it, where each is a
    number or a name X.660 gives one. None for none, and for one with a value reference in it
    (`Links`)."""
    return _numbers(oid.arcs) if oid is not None else None


def _numbers(written) -> tuple[int, ...] | None:
    """The arcs `written`, each a number or a name X.660 gives one, or None."""
    arcs: list[int] = []
    for arc in written:
        number = arc.number
        if number is None:
            number = arc_number(arc.name, arcs)
        if type(number) is not int:
            return None
        arcs.append(number)
    return tuple(arcs) or None


def _references(value) -> list[str]:
    """The value references in an OBJECT IDENTIFIER value as it is written (X.680 32.3), or in what an
    `ast.SymbolsFromModule` identifies its module by. A name that X.660 gives a number there is none (32.8)."""
    if isinstance(value, ast.SymbolsFromModule):
        value = value.oid if value.oid is not None else value.defined_value
    if isinstance(value, ast.OpenTypeValue):  # an actual parameter with what governs it
        value = value.value
    if isinstance(value, ast.RefValue):
        value = value.name
    if isinstance(value, str):
        return [value] if _names_a_value(value) else []
    if isinstance(value, ast.ParameterizedRef):
        return [
            _reference(value),
            *(name for actual in value.actuals for name in _references(actual)),
        ]
    names, above = [], []
    for arc in getattr(value, "arcs", None) or ():
        number = arc_number(arc.name, above) if arc.number is None else arc.number
        if type(number) is not int:
            names += _references(arc.name if number is None else number)
            number = None
        above.append(number)
    return names


def denoted(
    wanted: tuple[int, ...] | None,
    selection: str | None,
    known: Mapping,
    named,
    itself=None,
    near=lambda key: 0,
):
    """Which module an IMPORTS list takes from, as its key in `known`, which gives each module's
    `identifier`: `wanted` are the arcs of the one that the list gives, if it does, `named` is the key of
    the module of the name there, or None, and `itself` that of the module whose list it is. The object
    identifier decides where a module has it (X.680 13.11): that module; WITH SUCCESSORS, the latest of it and
    those that differ from it by a greater last arc; WITH DESCENDANTS, the largest of it and those beneath it
    (13.16 f). Of two with one identifier, as where two documents print one module, it is the one of that
    name, and of others the one for which `near` gives most, whatever order they are in. Where none has it the
    name decides, whatever its module's identifier (RFC 6268 prints a wrong one), but for a selection, which
    said what else would do."""
    if wanted is None:
        return named

    def meets(arcs: tuple[int, ...]) -> bool:
        if selection == "SUCCESSORS":
            return arcs[:-1] == wanted[:-1] and arcs[-1] >= wanted[-1]
        return (arcs[: len(wanted)] if selection == "DESCENDANTS" else arcs) == wanted

    found = [
        (arcs, key == named, near(key), key)
        for key, arcs in known.items()
        if arcs is not None and key != itself and meets(arcs)
    ]
    if found:
        return max(found)[-1]
    other = known.get(named) if named != itself else None
    return None if selection and other is not None else named


class Links:
    """Which module each list of IMPORTS takes from, found before any of them is lowered, since the names in the
    list are that one's. `nodes` are the modules by their keys, `known` has the `identifier` of each,
    `named(key, name)` is the key of the one that a name alone means in the module `key`, or None, and
    `near(key, other)` says how near to that module another is, of two with one identifier (`denoted`)."""

    #: How many definitions, and lists of IMPORTS that pass one on, are followed to a value, and over how many arcs
    #: in all of them: as many as RFC 2578 3.5 lets an identifier have.
    MOST, ARCS = 64, 128

    def __init__(self, nodes: Mapping, known: Mapping, named, near=lambda key, other: 0):
        self.nodes, self.known, self.named, self.near = nodes, known, named, near
        self._said: dict[object, _Index] = {}
        self._taken: dict[tuple, object] = {}

    def taken(self, key, item: ast.SymbolsFromModule):
        """The key of the module that `item`, of the IMPORTS of the module `key`, takes from, or None for none at
        hand."""
        if (key, item.module) not in self._taken:
            self._taken[key, item.module] = self._denoted(key, item, self._arcs(key, item))
        return self._taken[key, item.module]

    def _denoted(self, key, item: ast.SymbolsFromModule, arcs: tuple[int, ...] | None):
        named = self.named(key, item.module)
        return denoted(
            arcs, item.selection, self.known, named, key, lambda other: self.near(key, other)
        )

    def _arcs(self, key, item: ast.SymbolsFromModule) -> tuple[int, ...] | None:
        """The arcs of what `item` identifies its module by: a value reference (X.680 13.9) that is all of that, or its
        start, stands for the value it is of. None where there is no such, or one is not written so: then the name
        decides, and is held to the value when that is read (`hold`)."""
        value, parts, room = item.oid or item.defined_value, [], self.ARCS
        for _ in range(self.MOST):
            names, arcs = _references(value), getattr(value, "arcs", None) or ()
            if not names:
                return _numbers(itertools.chain(arcs, *reversed(parts))) if arcs else None
            if arcs and (arcs[0].number is not None or arc_number(arcs[0].name, []) is not None):
                return None  # it is a later arc
            parts.append(arcs[1:])
            key, value = self._leads(key, names[0])
            room -= len(getattr(value, "arcs", None) or ())
            if room < 0:
                return None
        return None

    def _leads(self, key, name: str) -> tuple:
        """What the value reference `name` in the module `key` leads to, and in which module: the value that is assigned
        there, or, where it is taken from another, the reference in that. 13.9 b has it from one that no such
        reference identifies."""
        if key not in self.nodes:
            return None, None
        if key not in self._said:
            self._said[key] = _Index(self.nodes[key])
        index, (module, dot, called) = self._said[key], name.rpartition(".")
        made = index.assigned(name, ast.ValueAssignment)
        if made is not None:
            return key, made.value
        sources = [module] if dot else index.sources(name)
        item = index.groups.get(sources[0]) if len(sources) == 1 else None
        if item is None or item.module in index.by_reference:
            return None, None
        return self.taken(key, item), called

    def hold(self, key, module: LoweredModule) -> None:
        """X.680 13.11 for the module `key`, which is `module` as it is lowered: what a value reference in its IMPORTS
        says of another is what that was `taken` for before there was the value."""
        for item, arcs in module.identified:
            meant = self._denoted(key, item, arcs)
            if meant != self.taken(key, item):
                other = (
                    self.nodes[meant].name if meant in self.nodes else meant or "no module at hand"
                )
                raise Asn1SemanticError(
                    f"module {module.node.name}: IMPORTS from {item.module}: its object identifier is that of {other}, "
                    f"and has to be written as arcs to be found by (X.680 13.11)"
                )


def lower_modules(
    nodes: dict[str, ast.ModuleNode], imports: dict[str, Module] | None = None
) -> dict[str, LoweredModule]:
    """`lower` for modules that import one another (`sibling_lowerers`), by module name, beside the
    `imports` lowered already. What a module's IMPORTS calls a module is the one `Links` finds;
    any other name of a module is its own (X.680 13.17)."""
    imports = imports or {}
    modules = {**imports, **{name: name for name in nodes}}
    known = {name: module.oid or None for name, module in imports.items()}
    known.update({name: identifier(node.oid) for name, node in nodes.items()})
    written = {name: getattr(module, "node", None) for name, module in imports.items()}
    links = Links(
        {name: node for name, node in {**written, **nodes}.items() if node is not None},
        known,
        lambda key, name: name if name in known and name != key else None,
    )
    reach = {}
    for name, node in nodes.items():
        reach[name] = taken = {name: None}
        for item in node.imports:
            taken[item.module] = modules.get(links.taken(name, item))
    lowerers = sibling_lowerers(nodes, reach, modules)
    for lowerer in lowerers.values():
        lowerer.read()
    made = {name: lowerer.run() for name, lowerer in lowerers.items()}
    for name, module in made.items():
        links.hold(name, module)
    all_run(lowerers, made)
    return made


#: The governor of a SIZE bound: a length is an INTEGER value (X.680 §51.5).
_INTEGER = Primitive(Universal.INTEGER, "INTEGER")
#: The governor of the value after ENCODED BY (X.682 11.2).
_AN_OBJECT_IDENTIFIER = Primitive(Universal.OBJECT_IDENTIFIER, "OBJECT IDENTIFIER")
#: What the string of an encoding instruction is read as (`Lowerer._string`).
_UTF8_STRING = Primitive(Universal.UTF8_STRING, "UTF8String")
_IA5_STRING = Primitive(Universal.IA5_STRING, "IA5String")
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
#: The types besides the restricted strings whose values have one form each (`_told_apart`).
_TOLD_APART = (
    Universal.BOOLEAN,
    Universal.INTEGER,
    Universal.BIT_STRING,
    Universal.OCTET_STRING,
    Universal.NULL,
    Universal.OBJECT_IDENTIFIER,
    Universal.REAL,
    Universal.ENUMERATED,
    Universal.RELATIVE_OID,
)
#: The types besides the restricted strings and the lists a SIZE constrains, and the ones besides
#: SEQUENCE, SET and CHOICE that WITH COMPONENTS does (X.680 Tables 11 and 12).
_SIZED = (Universal.BIT_STRING, Universal.OCTET_STRING)
_FIELDED = (Universal.REAL, Universal.TIME, Universal.DURATION)
#: What a PATTERN is a value of (X.680 51.9.2).
_A_PATTERN = Primitive(Universal.UNIVERSAL_STRING, "UniversalString")
#: The GeneralConstraints (X.682 8.1), which are no subtype constraints.
_GENERAL = (
    ast.ContentsConstraintNode,
    ast.UserDefinedConstraintNode,
    ast.TableConstraintNode,
)
_ONE_CONSTRAINT = (
    "{}: a type with a contents constraint has no other constraint, written with it or by a reference "
    "(X.682 11.3)"
)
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
    governor for a value set, and for a class, object or object set a NAME the template's module
    has for it, its own or a synthetic one. `key` is the structural identity the instance is
    memoised under."""

    kind: str
    actual: object
    key: str = ""

    def as_type(self, dummy: str):
        if self.kind in (_TYPE, _VALUE_SET):
            return self.actual
        raise Asn1SemanticError(f"dummy {dummy} stands for a {self.kind}, not a type (X.683 9.6)")

    def as_named(self) -> ast.PreLowered:
        """What a name in small letters is bound to where a value is written, or an actual parameter that
        may be one: the value, or an object by its name here, which is no value but where the type has an
        item of the dummy's name (X.683 8.4 NOTE)."""
        if self.kind == _VALUE:
            return self.actual
        return ast.PreLowered(self.kind, self.actual, key=self.key)

    def as_name(self, dummy: str, kinds: tuple[str, ...]) -> str:
        if self.kind in kinds and isinstance(self.actual, str):
            return self.actual
        raise Asn1SemanticError(
            f"dummy {dummy} stands for a {self.kind}, where {' or '.join(kinds)} is required "
            f"(X.683 9.6)"
        )

    def with_actuals(self, dummy: str) -> None:
        raise Asn1SemanticError(
            f"dummy {dummy} stands for a {self.kind}, and takes no actual parameters (X.683 9.3)"
        )

    def as_actual(self):
        """The binding as the actual parameter of a reference in its template. A value set is passed on as
        the one it is, so that a template that hands its own to itself is the instance it is."""
        if self.kind != _VALUE_SET:
            return self.actual
        key, governor = self.key.removeprefix("valueset:"), self.actual.inner
        return ast.PreLowered(_VALUE_SET, self.actual.constraints[0], key=key, governor=governor)


class _Use:
    """What stands for a dummy where its template is read for what it is used as (`_uses`): it does for
    every use, and `fits` is what the dummy can stand for in all of them (X.683 8.5). What it governs is
    read as of `kind`, a class or a type."""

    key = ""

    def __init__(self, kind: str):
        self.kind = kind
        self.fits = {_TYPE, _VALUE, _VALUE_SET, _CLASS, _OBJECT, _OBJECT_SET}

    def as_type(self, dummy: str):
        self.fits &= {_TYPE, _VALUE_SET}
        return ast.TypeRef(dummy)

    def as_named(self) -> ast.PreLowered:
        self.fits &= {_VALUE, _OBJECT}
        return ast.PreLowered(_VALUE, None)

    def as_name(self, dummy: str, kinds: tuple[str, ...]) -> str:
        self.fits &= set(kinds)
        return dummy

    def as_actual(self):
        return ast.PreLowered(self.kind, None)

    def with_actuals(self, dummy: str) -> None:
        self.fits.clear()


class _Trial(dict):
    """The `dummies` of a template, each bound to what it is used as once it is asked for."""

    def __init__(self, dummies, kind: str):
        self.dummies, self.kind = dummies, kind

    def __contains__(self, name) -> bool:
        return name in self.dummies

    def __missing__(self, name) -> _Use:
        self[name] = _Use(self.kind)
        return self[name]

    def get(self, name, default=None):
        return self[name] if name in self else default


#: What is wrong with a type that needs a value of its own for its definition: where, and which type.
_NEEDED = "{}: a value of {} is needed for the definition of that type itself (X.680 3.8.61)"


def _endless(label: str, name: str) -> Asn1SemanticError:
    return Asn1SemanticError(
        f"{label}: instantiating {name} nests {_MAX_INSTANCE_DEPTH} templates deep; a template whose recursive "
        f"reference changes its own actuals denotes an infinite family of types (X.683 9.7)"
    )


#: What each assignment a parameterized one may be (X.683 8.2) is called.
_CALLED = {
    ast.TypeAssignment: "type",
    ast.ValueAssignment: "value",
    ast.ClassAssignment: "class",
    ast.ObjectAssignment: "object",
    ast.ObjectSetAssignment: "object set",
}


def _weight(constraint, known: dict[int, int]) -> int:
    """How many elements `constraint` is written out as, each as often as it is part of it, with what the values among them
    are made of. `known` has the weight of each inner type constraint: one may be part of many."""
    if constraint is None:
        return 0
    if isinstance(constraint, (_constraints.WithComponent, _constraints.WithComponents)):
        weight = known.get(id(constraint))
        if weight is None:
            parts = _constraints.parts_of(constraint)
            weight = 1 + sum(1 + _weight(part, known) for part in parts)
            known[id(constraint)] = weight
        return weight
    if isinstance(constraint, _constraints.SingleValue):
        return _weight_of_a_value(constraint.value)
    if isinstance(constraint, _constraints.ValueRange):
        ends = (constraint.lower, constraint.upper)
        return 1 + sum(_digits(end) for end in ends if end is not None)
    if isinstance(constraint, _constraints.FromObjects):
        cells = constraint.column
        return 1 + sum(
            _weight(cell, known)
            if isinstance(cell, _constraints.Constraint)
            else _weight_of_a_value(cell)
            for cell in cells
        )
    if isinstance(constraint, _constraints.Unmodelled):
        return 1 + len(constraint.text)
    if isinstance(constraint, _constraints.Containing):
        return 1 + len(constraint.encoded_by or ())
    return 1 + sum(_weight(part, known) for part in _constraints.parts_of(constraint))


def _tags_of(kinds) -> int:
    """How many tags a tagged type has one within another, those that an IMPLICIT one took the place of left out:
    `kinds` is the type, or a reference and what that leads to."""
    return 1 + sum(explicit for kind in kinds for _, _, explicit in kind.tags)


def _leads(kind: Asn1Type):
    """`kind`, and if that is a reference what it stands for, down to the type."""
    yield kind
    while isinstance(kind, Reference):
        kind = kind.resolved()
        yield kind


def _weight_of_a_value(value) -> int:
    """How many values `value` is made of, itself among them, and how many characters, octets, arcs and digits."""
    if isinstance(value, dict):
        return 1 + sum(map(_weight_of_a_value, value.values()))
    if isinstance(value, (str, bytes)):
        return 1 + len(value)
    if isinstance(value, (list, tuple)):  # an object identifier's arcs among them
        return 1 + sum(map(_weight_of_a_value, value))
    return 1 + (len(value.octets) if isinstance(value, BitString) else _digits(value))


def _digits(number) -> int:
    """How many digits a number has, if it is a long one: what holds up to 18 is one value like any other."""
    if isinstance(number, Decimal):
        digits = len(number.as_tuple().digits)
    elif type(number) is int and not -_LONG < number < _LONG:
        digits = len(str(abs(number)))
    else:
        return 0
    return digits if digits > 18 else 0


#: The first number of 19 digits.
_LONG = 10**18


def _brief(key: str) -> str:
    """`key`, what something is by its structure, as part of another key: a digest where it is long. A template may write
    each of its actuals twice into one that it hands on, and so may that one's."""
    return key if len(key) <= 64 else hashlib.sha256(key.encode("utf-8")).hexdigest()


def _instance_key(template, bindings: dict) -> str:
    """The structural identity of an instance: the template, and what each dummy stands for."""
    return f"{template.name}{{" + ",".join(b.key for b in bindings.values()) + "}"


def _value_key(value, governor: Asn1Type) -> str:
    """The structural identity of a value of `governor`: it, and the types it maps to (`_maps_to`)."""
    kind = _defined(governor)
    called = str(int(kind.universal)) if isinstance(kind, Primitive) else type(kind).__name__
    return f"{called} {_brief(_key(value))}"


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
    if isinstance(node, ast.DummyType):
        if node.key is None:
            object.__setattr__(node, "key", _brief(_key(node.actual)))
        return f"DummyType({node.key})"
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


def _made(body, bindings: dict):
    """What a template's body assigns once its dummies are bound. One governed by a dummy in capitals was
    taken for an object or an object set, and is that where the dummy stands for a class (X.683 8.5
    NOTE)."""
    if not isinstance(body, (ast.ObjectAssignment, ast.ObjectSetAssignment)):
        return body
    governor = bindings.get(body.object_class)
    return body if governor is None or governor.kind == _CLASS else _made_of_a_type(body)


def _uses(notation, dummies) -> dict[str, set[str]]:
    """The `dummies` that a template's `notation` names, each with what it can stand for wherever that is
    (X.683 8.5), which what an instance does with it (`_substitute`) says. What a dummy in capitals governs
    is of a class or of a type, and is read as either."""
    uses: dict[str, set[str]] = {}
    for kind in (_CLASS, _TYPE):
        trial = _Trial(dummies, kind)
        _substitute(_made(notation, trial), trial)
        for dummy, use in trial.items():
            uses.setdefault(dummy, set()).update(use.fits)
    return uses


def _alone(notation) -> str | None:
    """The name a governor or an actual parameter consists of, None where it is more."""
    if isinstance(notation, ast.TypeRef) and notation.module is None:
        return notation.name
    return notation if isinstance(notation, str) else None


def _right_side(body) -> str | None:
    """The name that is all of what an assignment assigns, or None (X.683 8.10)."""
    made = _defines(body)
    if isinstance(body, ast.ValueAssignment):
        made = body.value.name if isinstance(body.value, ast.RefValue) else None
    elif isinstance(body, ast.ObjectAssignment):
        made = body.object
    return _alone(made)


def _typed_values(notation):
    """Each reference in small letters that is a value of a type written with it, in `notation`: the type and
    the name."""
    if isinstance(notation, (tuple, list)):
        for part in notation:
            yield from _typed_values(part)
    elif dataclasses.is_dataclass(notation) and not isinstance(notation, type):
        kind = getattr(notation, "type", None)
        value = getattr(notation, "default", None) or getattr(notation, "value", None)
        if kind is not None and isinstance(value, ast.RefValue):
            yield kind, value.name
        for f in dataclasses.fields(notation):
            yield from _typed_values(getattr(notation, f.name))


def _defines(body):
    """The type a type assignment gives, or the class a class assignment names, if it names one."""
    return (
        getattr(body, "type", None)
        if isinstance(body, ast.TypeAssignment)
        else getattr(body, "alias", None)
    )


def _written(reference):
    """What a constraint names or writes in place, read from its text."""
    parser = Parser(reference.name, "<constraint>")
    a_type = isinstance(reference, _constraints.TypeReference)
    return parser.parse_type() if a_type else parser.parse_value()


def _with_actuals(notation) -> list[ast.ParameterizedRef]:
    """Every reference with actual parameters in `notation`, in its order: those of its actual parameters
    and of what its constraints write too, and none of what is kept as its text, which only a class or a
    governor can read. Of a value in braces, those that every reading of it has: as components, where it can
    be a list of them, it has no others."""
    if isinstance(notation, (_constraints.TypeReference, _constraints.ValueReference)):
        return _with_actuals(_written(notation)) if "{" in notation.name else []
    if isinstance(notation, ast.BracedValue):
        readings = (notation.named, notation.items, notation.arcs)
        return _with_actuals(next((each for each in readings if each is not None), None))
    found = [notation] if isinstance(notation, ast.ParameterizedRef) else []
    if isinstance(notation, (tuple, list)):
        parts = notation
    elif dataclasses.is_dataclass(notation) and not isinstance(notation, type):
        parts = [getattr(notation, f.name) for f in dataclasses.fields(notation)]
    else:
        return found
    for part in parts:
        found.extend(_with_actuals(part))
    return found


def _needs(node, leads) -> bool:
    """Whether every value of the type `node` holds one of a type that `leads` says yes of, each reference
    it needs asked: not what an OPTIONAL component or an extension addition holds, nor a list, which may be
    empty, nor an alternative beside one that needs none (X.683 8.8)."""
    if isinstance(node, (ast.TypeRef, ast.ParameterizedRef)):
        return bool(leads(node))
    if isinstance(node, (ast.Tagged, ast.Prefixed)):
        return _needs(node.inner, leads)
    if isinstance(node, ast.Constrained):
        held = [_needs(node.inner, leads)]
        held += [_needs(each, leads) for each in _contained_in(node.constraints)]
        return any(held)
    if isinstance(node, (ast.SequenceType, ast.SetType)):
        items = _root(node.components)
        return any(
            [_needs(item.type, leads) for item in items if not getattr(item, "optional", False)]
        )
    if isinstance(node, ast.ChoiceType):
        items = [each for each in _unbracketed(node.alternatives) if hasattr(each, "type")]
        return bool(items) and all([_needs(item.type, leads) for item in items])
    return False


def _contained_in(constraints) -> list:
    """The types whose values `constraints` say something is, or holds the encoding of."""
    if isinstance(constraints, _constraints.TypeReference):
        return [_written(constraints)]
    if isinstance(constraints, ast.ContentsConstraintNode):
        return [constraints.contained]
    if isinstance(constraints, (tuple, list)):
        return [each for item in constraints for each in _contained_in(item)]
    if isinstance(constraints, _constraints.Constraint):
        parts = tuple(getattr(constraints, f.name) for f in dataclasses.fields(constraints))
        return _contained_in(parts)
    return []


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
    if isinstance(node, ast.RefValue) or (isinstance(node, ast.OidArc) and node.number is None):
        # A name the type has for an item, a number or a bit, or X.660 for an arc, is that still (X.683
        # 8.4 NOTE), so the name stays with what it stands for elsewhere.
        binding = bindings.get(node.name)
        return node if binding is None else replace(node, bound=binding.as_named())
    if isinstance(node, ast.ParameterizedRef):
        if node.module is None and node.name in bindings:
            bindings[node.name].with_actuals(node.name)
        return replace(node, actuals=tuple(_substitute_actual(a, bindings) for a in node.actuals))
    if isinstance(node, (ast.BracedActual, ast.UserDefinedConstraintNode)):
        # Text, read where what it is for is known, and the dummies it names with it.
        return node if node.scope else replace(node, scope=_named_in(node.raw, bindings))
    if isinstance(node, (ast.FieldValue, ast.ObjectFieldRef)):  # `obj.&field` (X.681 15)
        return replace(node, object=_substitute_element(node.object, bindings))
    if isinstance(node, ast.SetOperation):
        return replace(node, parts=tuple(_substitute_element(p, bindings) for p in node.parts))
    if isinstance(node, ast.ObjectSetSpec):
        return replace(
            node,
            root=_substitute_element(node.root, bindings),
            additions=_substitute_element(node.additions, bindings),
        )
    if isinstance(node, ast.TableConstraintNode):
        return replace(
            node,
            object_set=_renamed(node.object_set, bindings, _OBJECT_SET),
            spec=_substitute(node.spec, bindings),
        )
    if isinstance(node, ast.OpenTypeNode):
        return replace(
            node,
            object_class=_renamed(node.object_class, bindings, _CLASS, _OBJECT_SET),
            table=_substitute(node.table, bindings),
        )
    if isinstance(node, ast.InstanceOf):
        return replace(
            node,
            object_class=_renamed(node.object_class, bindings, _CLASS),
            table=_substitute(node.table, bindings),
        )
    if isinstance(node, ast.Constrained):
        return replace(
            node,
            inner=_substitute(node.inner, bindings),
            constraints=tuple(_substitute_constraint(c, bindings) for c in node.constraints),
        )
    if isinstance(node, ast.ObjectSetAssignment):
        return replace(
            node,
            object_class=_renamed(node.object_class, bindings, _CLASS),
            spec=_substitute(node.spec, bindings),
        )
    if isinstance(node, ast.ObjectAssignment):
        return replace(
            node,
            object_class=_renamed(node.object_class, bindings, _CLASS),
            object=_substitute_element(node.object, bindings),
        )
    if isinstance(node, ast.FieldSetting):
        return replace(node, value=_substitute_setting(node.value, bindings))
    if isinstance(node, ast.JerInstruction):
        if _substitute(node.changes, bindings) != node.changes:
            raise Asn1SemanticError(
                f"a JER {node.keyword} names a dummy, and a value in an encoding instruction is one that "
                f"its module defines or imports (X.697 9.5)"
            )
        return node
    if isinstance(node, ast.ClassField):
        governor = bindings.get(node.governor)
        if governor is not None and governor.kind != _CLASS:  # a type in capitals (`_made`)
            node = _of_a_type(node)
        return replace(
            node,
            type=_substitute(node.type, bindings),
            governor=_renamed(node.governor, bindings, _CLASS),
            default=_substitute_setting(node.default, bindings),
        )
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
    to, so the nested instance's memo key names its meaning, not the enclosing spelling. One in small
    letters stays with it: the type that governs the nested dummy may have an item of the name, which is
    what it is then (X.680 19.12, 20.11)."""
    if isinstance(actual, ast.TypeRef) and actual.module is None:
        actual = actual.name
    if isinstance(actual, str):
        binding = bindings.get(actual)
        if binding is None:
            return actual
        return (
            ast.RefValue(actual, binding.as_named())
            if _names_a_value(actual)
            else binding.as_actual()
        )
    return _substitute(actual, bindings)


def _passed_on(kind: str, actual):
    """An actual for a dummy that stands for a `kind`: where it is a dummy of the template it is written
    in, in small letters, and no value is asked for, what that one stands for, whatever it is called."""
    if kind == _VALUE or not isinstance(actual, ast.RefValue) or actual.bound is None:
        return actual
    return actual.bound if actual.bound.kind == _VALUE else actual.bound.payload


def _hold_kind(kind: str, actual, where: str) -> None:
    """X.683 9.6: what a dummy that is passed on stands for is of the `kind` asked for. A value set does
    for a type (8.5), and a type for a value set (X.680 C.6.4)."""
    if isinstance(actual, ast.PreLowered) and actual.kind != kind:
        if {kind, actual.kind} != {_TYPE, _VALUE_SET}:
            raise Asn1SemanticError(f"{where} must be a {kind}, not a {actual.kind} (X.683 9.6)")


def _is_a_value(actual) -> bool:
    """Whether an actual parameter is a value or an object by the spelling of the reference it is, with
    actual parameters or without."""
    if isinstance(actual, ast.ParameterizedRef):
        actual = actual.name
    return isinstance(actual, str) and _names_a_value(actual)


def _substitute_setting(setting, bindings: dict):
    """What a field of a class is set to, or defaults to."""
    if isinstance(setting, _constraints.Constraint):
        return _substitute_constraint(setting, bindings)
    return _substitute_element(setting, bindings)


def _renamed(name: str | None, bindings: dict, *kinds: str) -> str | None:
    """`name`, or the name of what it stands for where it is a dummy, which is to be one of `kinds`."""
    return bindings[name].as_name(name, kinds) if name in bindings else name


def _substitute_element(element, bindings: dict):
    """An object or object set where one is written: a reference, or another notation for one."""
    if isinstance(element, str):
        return _renamed(element, bindings, _OBJECT, _OBJECT_SET)
    return _substitute(element, bindings)


def _substitute_constraint(constraint, bindings: dict):
    """A subtype constraint: what it names keeps the dummies it names with it, and is read when the
    constraint is attached, by the type that tells an item of its own from a value."""
    kept = (
        ast.ContentsConstraintNode,
        ast.UserDefinedConstraintNode,
        ast.TableConstraintNode,
        ast.BracedActual,
    )
    if isinstance(constraint, kept):
        return _substitute(constraint, bindings)
    if not isinstance(constraint, _constraints.Constraint):
        return constraint

    def value_of(reference, context):
        return replace(reference, scope=_named_in(reference.name, bindings))

    def subtype_of(reference, context):
        if reference.name in bindings:
            bindings[reference.name].as_type(reference.name)
        return replace(reference, scope=_named_in(reference.name, bindings))

    def unread(node):  # read once its type is known, and the dummies it names with it
        return replace(node, scope=_named_in(node.text, bindings))

    return _constraints.resolve_references(constraint, value_of, subtype_of, unread)


def _named_in(text: str, bindings: dict) -> dict | None:
    """The dummies that notation kept as its `text` names, each with what it stands for, or None. The
    others are no part of what the text means: a key that held them told a template's reference to
    itself from the instance it is, as soon as one of its actuals held such a text."""
    from .lexer import tokenize

    words = (t.text for t in tokenize(text, "<text>") if t.kind in ("identifier", "typereference"))
    return {name: bindings[name] for name in dict.fromkeys(words) if name in bindings} or None


def compile_module(
    text: str,
    source: str = "<asn1>",
    imports: dict[str, Module] | None = None,
    earlier=frozenset(),
) -> LoweredModule:
    """Parse and lower one ASN.1 module in a single call. `earlier` names the forms of an earlier
    edition that it may have (`parser.EARLIER`): none, unless the caller says so."""
    from .parser import parse_module

    return lower(parse_module(text, source, earlier), imports)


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

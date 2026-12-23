"""The parse tree for the X.680 subset the BCIR ASN.1 rail consumes.

This is deliberately a *syntactic* tree, not the encoder's type model: it keeps
unresolved type references as references, keeps the module's tag default un-applied,
and keeps DEFAULT values as written. Resolution and tag-default application happen in
`lower.py`, so a fault in either is attributable to one place and the printer can
reproduce the module as the author wrote it (the round-trip law in `printer.py`).
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class NamedNumber:
    """X.680 19.1, 20.1, 22.1: `identifier(number)` in INTEGER, ENUMERATED and BIT STRING.

    The number is a `RefValue` where the module names a value for it, `a(n)`, which the lowering
    reads. An ENUMERATED that names one keeps None for an item written without a number, since what
    is left to give it (20.3) depends on that value; any other is numbered when it is parsed."""

    name: str
    number: object  # int | RefValue | None


@dataclass(frozen=True)
class RealNumber:
    """X.680 12.9's realnumber with its sign, as written: `-1.5E3`, or `-0`, minus zero."""

    text: str


@dataclass(frozen=True)
class SpecialReal:
    """X.680 21.6's SpecialRealValue: PLUS-INFINITY, MINUS-INFINITY or NOT-A-NUMBER."""

    name: str


@dataclass(frozen=True)
class OidArc:
    """One component of an OBJECT IDENTIFIER or RELATIVE-OID value (X.680 32.3): a number, a name
    -- an X.660 arc or a value's -- or `name(number)`, whose number a value may name too."""

    name: str | None
    number: object  # int | RefValue | None


# --- values (X.680 clause 17) ---------------------------------------------------------


@dataclass(frozen=True)
class IntValue:
    value: int


@dataclass(frozen=True)
class StrValue:
    value: str


@dataclass(frozen=True)
class BoolValue:
    value: bool


@dataclass(frozen=True)
class NullValue:
    pass


@dataclass(frozen=True)
class BitsValue:
    """A bstring/hstring value; `bits` is the bit count, `data` the octets."""

    data: bytes
    bits: int


@dataclass(frozen=True)
class RefValue:
    """A bare identifier used as a value: an ENUMERATED item, or a valuereference."""

    name: str


@dataclass(frozen=True)
class OidValue:
    arcs: tuple[OidArc, ...]


@dataclass(frozen=True)
class BracedValue:
    """`{ ... }` — a SEQUENCE OF / SET OF value, or an OBJECT IDENTIFIER value.

    X.680 does not tell these apart syntactically. `{ 1 }` is a one-element
    SEQUENCE OF INTEGER value AND a one-arc OBJECT IDENTIFIER value; `{}` is an empty
    value of either. Only the governing type decides, so the parser records every
    reading the text admits and `lower.value` picks using the component's type.

    Guessing from shape instead is not a small inaccuracy: reading
    `strides [2] SEQUENCE OF INTEGER DEFAULT { 1 }` as an OID makes the DEFAULT
    incomparable to any encoded value, so X.690 §11.5 never omits it and the module
    silently produces different octets than the same schema written by hand.
    """

    #: The value-list reading, or None when the text cannot be one.
    items: tuple[object, ...] | None = ()
    #: The object-identifier reading, or None when the text cannot be one.
    arcs: tuple[OidArc, ...] | None = ()
    #: The SEQUENCE / SET value reading, `{ identifier Value, ... }` (X.680 25.18, 27.7), or
    #: None when the text cannot be one: or the value of a SEQUENCE OF or SET OF whose element has a
    #: name, `{ n Value, ... }` (26.12). `{ a 1 }` is that AND a two-arc object identifier.
    named: "tuple[NamedValue, ...] | None" = None


@dataclass(frozen=True)
class NamedValue:
    """`identifier Value`, one component of a SEQUENCE or SET value (X.680 25.18)."""

    name: str
    value: object


@dataclass(frozen=True)
class ChoiceValue:
    """`identifier : Value`, a CHOICE value (X.680 29.11)."""

    name: str
    value: object


@dataclass(frozen=True)
class OpenTypeValue:
    """`Type : Value`, a value of an open type (X.681 14.6): the type it is, and the value."""

    type: object
    value: object


@dataclass(frozen=True)
class ContainingValue:
    """`CONTAINING Value` (X.680 22.9, 23.3): a BIT STRING or OCTET STRING value as the encoding of a
    value of the type its contents constraint names."""

    value: object


@dataclass(frozen=True)
class FieldValue:
    """`object.&field`, or `object.&obj.&field` through an object field: a value from an
    information object (X.681 15, ValueFromObject)."""

    object: str
    fields: tuple[str, ...]


#: The nodes a Value is read as, wherever one is written (X.680 17).
VALUES = (
    IntValue,
    StrValue,
    BoolValue,
    NullValue,
    SpecialReal,
    RealNumber,
    BitsValue,
    OidValue,
    BracedValue,
    RefValue,
    ChoiceValue,
    OpenTypeValue,
    ContainingValue,
    FieldValue,
)


@dataclass(frozen=True)
class ObjectFieldRef:
    """`object.&field`, or `object.&obj.&field`, as an ELEMENT of an object set: X.681 §15's
    ObjectFromObject and ObjectSetFromObjects, the object or object set an object field of an
    object holds. RFC 5911 builds every `SMimeCaps` set this way
    (`{ kwa-aes128-wrap.&smimeCaps | ... }`)."""

    object: str
    fields: tuple[str, ...]


# --- types (X.680 clauses 16-31) ------------------------------------------------------


@dataclass(frozen=True)
class TypeRef:
    """A reference to a type assigned elsewhere, possibly in another module."""

    name: str
    module: str | None = None


@dataclass(frozen=True)
class Builtin:
    """A built-in type named by its X.680 keyword, e.g. INTEGER or UTF8String."""

    name: str
    #: NamedNumbers for INTEGER (§19.1), ENUMERATED (§20.1), BIT STRING (§22.1). For an
    #: extensible ENUMERATED this is the extension ROOT only -- the items after the marker
    #: live in `extension_named`, because X.691 §14 encodes the two differently.
    named: tuple[NamedNumber, ...] = ()
    #: True when an ENUMERATED carries an extension marker `...` (§20.1).
    extensible: bool = False
    #: §20.1: the enumeration items declared AFTER the `...`. Kept apart from `named` so a
    #: codec cannot mistake one for a root value; BER/DER/OER encode the value either way,
    #: but X.691 §14.2 encodes a root INDEX and §14.3 an extension index, so merging the two
    #: lists gave an extension item the index -- and therefore the meaning -- of a root one.
    extension_named: tuple[NamedNumber, ...] = ()


@dataclass(frozen=True)
class Tagged:
    """A tagged type (§31): `[class number] IMPLICIT/EXPLICIT Type`.

    `mode` is None when the module's TagDefault applies -- keeping it unresolved is what
    lets the printer reproduce the source and lets `lower.py` own the §31.2.7 rule.
    """

    tag_class: str  # "" (context) | UNIVERSAL | APPLICATION | PRIVATE
    number: object  # int, or the RefValue of a value that is one (31.2.1)
    inner: object
    mode: str | None = None  # None | IMPLICIT | EXPLICIT


@dataclass(frozen=True)
class Constrained:
    """A type with one or more X.680 clause 51 subtype constraints applied.

    Kept as a WRAPPER rather than a field on every type node so that a serial application
    of constraints (§49.9) round-trips in the order written — and so that the printer can
    reproduce `INTEGER (0..255) (0..100)` rather than silently folding it to one.
    """

    inner: object
    constraints: tuple[object, ...] = ()


@dataclass(frozen=True)
class OpenTypeNode:
    """An open type — X.681 §14, reached two ways.

    `ANY` / `ANY DEFINED BY x` is the withdrawn X.680:1988 spelling that RFC 5280's
    1988 module still uses; `CLASS.&Field` where the field is a TYPE field is the modern
    one. Both mean the same thing: the schema does not fix this component's type.

    `governed_by` records the sibling component (`DEFINED BY x`) or the object set
    (`({Algorithms}{@algorithm})`) that a peer uses to work out the contained type. It is
    kept because it is real information a caller can act on, and dropped from the
    encoding because X.690 encodes the contained value the same way regardless.
    """

    governed_by: str | None = None
    #: The information object class the field came from, when reached via `CLASS.&Field`.
    object_class: str | None = None
    field: str | None = None
    #: The X.682 §10 table constraint applied to this ObjectClassFieldType, when one was
    #: written. It is what turns an opaque open type into a RESOLVABLE one: the object set
    #: names the candidate rows and the AtNotation names the sibling that selects among them.
    table: object | None = None


@dataclass(frozen=True)
class ClassField:
    """One field of an information object class (X.681 §9)."""

    name: str  # including the leading `&`
    #: A TYPE field (`&Type`, capitalised) versus a VALUE field (`&id`).
    is_type_field: bool
    type: object | None = None  # the declared type of a value field
    optional: bool = False
    unique: bool = False
    #: X.681 9.4's FieldSpec kind: "type", "value", "value-set", "object" or "object-set".
    #: An upper-case field is a type field, a value set field (`&Set Type`) or an object set
    #: field (`&Set CLASS`); a lower-case one a value field or an object field (`&obj CLASS`).
    kind: str = ""
    #: The class an object or object set field holds (X.681 9.10, 9.11).
    governor: str | None = None
    #: The type field whose setting is this value (set) field's type (X.681 9.8, 9.9: `&value
    #: &Type`). The printer writes it: without it the field printed `&value` alone, which X.681
    #: has no FieldSpec for.
    type_field: str | None = None


@dataclass(frozen=True)
class ClassAssignment:
    """`NAME ::= CLASS { ... } WITH SYNTAX { ... }` (X.681 §9.1)."""

    name: str
    fields: tuple[ClassField, ...] = ()
    #: The WITH SYNTAX list as its full token sequence, fields AND literal words, in order
    #: (X.681 §10). It changes only how an OBJECT is spelled, never an encoding -- but §11.4
    #: makes the spelling mandatory: with a WithSyntaxSpec an object MUST use DefinedSyntax.
    #: The literals have to be kept, not just the `&field`s: `{&Type IDENTIFIED BY &id}`
    #: puts two words between the settings, and an object body that is matched positionally
    #: against fields alone stops at the first literal it did not expect.
    with_syntax: tuple[str, ...] = ()
    #: `NAME ::= OTHER` (X.681 9.1, ObjectClass ::= DefinedObjectClass): the class this one
    #: names. Its fields and syntax are copied when the parser has seen OTHER; an imported
    #: OTHER is resolved by lowering, which sees the module's imports.
    alias: str | None = None


@dataclass(frozen=True)
class FieldSetting:
    """One `PrimitiveFieldName Setting` of an object (X.681 §11.5).

    `value` is a value node for a value field and a TYPE node for a type field -- which is
    the whole point of the machinery: a type field's setting IS a type, and that is what an
    open type governed by this object resolves to.
    """

    name: str  # including the leading `&`
    value: object


@dataclass(frozen=True)
class ObjectsSetting:
    """The setting of an object or object set field, or of a value set field (X.681 11.7): an
    object, a set of them, or a value set. Recorded, not lowered: a table's columns are its
    type and value fields, the ones a table constraint selects by (X.682 10)."""

    kind: str  # "object", "object-set" or "value-set"
    raw: str


@dataclass(frozen=True)
class ObjectAssignment:
    """`obj CLASS ::= { ... }` (X.681 §11.1).

    `raw` is the object's body as a normalized token stream, kept so the printer can
    reproduce the assignment and the round-trip law keeps covering these modules.
    `settings` is the interpreted form: dropping it is what left table constraints
    unresolvable, because an object with no readable field settings contributes no row to
    the associated table of §13.
    """

    name: str
    object_class: str
    raw: str = ""
    settings: tuple[FieldSetting, ...] = ()


@dataclass(frozen=True)
class ObjectSetAssignment:
    """`Set CLASS ::= { obj | obj, ... }` (X.681 §12.1).

    `elements` holds each member: either an inline `ObjectAssignment`-shaped body or the
    name of a defined object / object set to splice in (§12.5 inherits an extension marker
    through such a reference). `extensible` records the `...` of §12.3.
    """

    name: str
    object_class: str
    objects: tuple[str, ...] = ()
    raw: str = ""
    elements: tuple[object, ...] = ()
    extensible: bool = False


@dataclass(frozen=True)
class ParameterizedAssignment:
    """`Name {P1, P2} ::= <body>` — X.683 §8.2.

    The body is kept as an UNRESOLVED assignment node. §9.7 makes instantiation a
    substitution of actual parameters for dummy references, so there is nothing to lower
    until a reference supplies them: lowering the body eagerly would have to invent types
    for the dummies, and any type it invented would be wrong for some instantiation.

    `governors` records each parameter's optional `Governor ":"` prefix (§8.3). It is not
    consulted when substituting -- §9.6 says the ACTUAL parameter's form is what has to fit
    -- but dropping it would lose the module's own statement of intent.
    """

    name: str
    params: tuple[str, ...]
    body: object
    governors: tuple[object, ...] = ()


@dataclass(frozen=True)
class ParameterizedRef:
    """`Name {Actual1, Actual2}` — X.683 §9.2, a reference that supplies actuals."""

    name: str
    actuals: tuple[object, ...] = ()
    module: str | None = None


@dataclass(frozen=True)
class ContentsConstraintNode:
    """X.682 §11 `CONTAINING Type [ENCODED BY oid]` / `ENCODED BY oid`.

    Unlike a value-set constraint this one says what the contents octets ARE, so it cannot
    be discarded: §11.4 makes the octet/bit string's abstract value the ENCODING of another
    type. It is only valid on OCTET STRING and on BIT STRING without a NamedBitList (§11.3).
    """

    contained: object | None = None
    encoded_by: object | None = None


@dataclass(frozen=True)
class UserDefinedConstraintNode:
    """X.682 §9 `CONSTRAINED BY { ... }`.

    §9 NOTE 1 calls this "a special form of ASN.1 comment": it is explicitly not fully
    machine-processable, and X.691 §10.3.3 makes it not PER-visible. So it is RECORDED and
    never consulted by an encoder -- keeping it is what lets a module round-trip through the
    printer without the front-end having silently deleted part of the author's intent.
    """

    raw: str = ""


@dataclass(frozen=True)
class TableConstraintNode:
    """X.682 §10.3 `({ObjectSet})` / §10.7 `({ObjectSet}{@a,@.b})`.

    `at_notations` is empty for a SimpleTableConstraint. Each entry is the raw AtNotation
    text (`@errorCategory`, `@.errorCode`, `@...errorId`), kept verbatim because §10.10's
    level counting is positional and re-deriving it from a parsed form would lose the dots.
    """

    object_set: str
    at_notations: tuple[str, ...] = ()
    #: X.682 §10.3 makes a SimpleTableConstraint an ObjectSet, so the braces may hold more
    #: than one name: a union (`{A | B}`), a parameterized object set (`{Pick {cn}}`), an
    #: inline object. One plain reference keeps the historical shape (`object_set` names it
    #: and `spec` is None); anything else is the spec, and `object_set` is empty.
    spec: "ObjectSetSpec | None" = None


@dataclass(frozen=True)
class BracedActual:
    """X.683 §9.5 a braced actual parameter, kept as its tokens: an object, an object set, a
    value set or a braced value, which only the dummy it binds can tell apart (§9.6)."""

    raw: str


@dataclass(frozen=True)
class ObjectSetSpec:
    """X.681 §12.3 the elements of an object set written in place: references to objects and
    object sets (`str`), parameterized references (`ParameterizedRef`), inline objects (a tuple
    of `FieldSetting`), and whether the set carries the extension marker."""

    elements: tuple[object, ...] = ()
    extensible: bool = False
    #: The braces as normalized tokens: an inline object of a class with WITH SYNTAX can only
    #: be printed the way it was written, so the printer reproduces this rather than guessing.
    raw: str = ""


@dataclass(frozen=True)
class PreLowered:
    """An actual parameter already lowered in the module that wrote it (X.683 §9.8).

    A parameterized assignment imported from another module is instantiated in ITS module's
    environment -- its own references, classes and tag default -- while the actual
    parameters keep the meaning they have where the instantiation is written: §9.8's NOTE
    says the actual's tagging environment applies, not the dummy's. So the instantiating
    module lowers each actual and hands it over in this node: `kind` is what the dummy
    stands for, `payload` the lowered thing (an `Asn1Type`, a value, an associated table, an
    object row, a class definition), `key` its structural identity for memoising, and `tag`
    the actual's own tag as `(class, number, explicit)` resolved in the writer's module.
    It exists only inside the front end; nothing prints or parses it.
    """

    kind: str
    payload: object = field(compare=False, hash=False)
    key: str = ""
    tag: tuple | None = None
    #: The type reference a type actual was written as (X.680 26.10).
    reference: str | None = None


@dataclass(frozen=True)
class DummyType:
    """The type an instance has where its template names a type dummy (X.683 §9.7): `actual`, marked
    as standing there. A tag on a dummy reference is EXPLICIT whatever the actual is, since another
    actual may be a CHOICE or an open type (X.680 §31.2.7 c), so the mark outlives the substitution.
    It exists only inside the front end; nothing prints or parses it."""

    actual: object


@dataclass(frozen=True)
class SequenceOfType:
    element: object
    #: The element's identifier when written `SEQUENCE OF name Type` (§25.1).
    element_name: str | None = None


@dataclass(frozen=True)
class SetOfType:
    element: object
    element_name: str | None = None


@dataclass(frozen=True)
class ComponentNode:
    name: str
    type: object
    optional: bool = False
    default: object | None = None
    has_default: bool = False


@dataclass(frozen=True)
class SelectionType:
    """`identifier < Type` (X.680 30): the type of the alternative `identifier` of the CHOICE
    `Type`, as that alternative is written -- with any tag written on it."""

    name: str
    type: object


@dataclass(frozen=True)
class ComponentsOf:
    """`COMPONENTS OF Type` in a SEQUENCE or SET (X.680 25.5, 27.2): the referenced type's
    extension-root components, included at this point of the list. Expanded by lowering, which
    can see the referenced type wherever it is assigned."""

    type: object


@dataclass(frozen=True)
class ExtensionMarker:
    """`...` in a component list (§25.1): the extension root ends here.

    A SECOND marker closes an "extension marker pair": X.691 §19.9 NOTE 2 makes components
    written after it part of the extension ROOT again, "encoded as if they were defined
    immediately before the extension marker pair".
    """


@dataclass(frozen=True)
class ExtensionGroup:
    """`[[ a, b ]]` — a version bracket (X.680 §25.1), one extension addition GROUP.

    A group is present or absent as a unit and, per X.691 §19.9, is encoded as a SEQUENCE
    of its members which is then wrapped as a single open type field -- so one bit in the
    addition bitmap covers the whole bracket, however many components it holds.

    `version` is the number of `[[ 2: ... ]]` (25.16), which no encoding sees.
    """

    components: tuple[object, ...] = ()
    version: int | None = None


@dataclass(frozen=True)
class SequenceType:
    components: tuple[object, ...] = ()


@dataclass(frozen=True)
class SetType:
    components: tuple[object, ...] = ()


@dataclass(frozen=True)
class ChoiceType:
    alternatives: tuple[object, ...] = ()


# --- module structure (X.680 clause 13) -----------------------------------------------


@dataclass(frozen=True)
class TypeAssignment:
    name: str
    type: object


@dataclass(frozen=True)
class ValueAssignment:
    name: str
    type: object
    value: object


@dataclass(frozen=True)
class SymbolsFromModule:
    symbols: tuple[str, ...]
    module: str
    oid: OidValue | None = None
    #: X.680 13.9 AssignedIdentifier as a DefinedValue: `FROM UpperBounds upperBounds`, the
    #: module named by a value assigned its object identifier.
    defined_value: str | None = None
    #: `WITH SUCCESSORS` or `WITH DESCENDANTS` (X.680 13.16 f): the module, or the latest at hand of
    #: its later versions or of those beneath it (`lower.denoted`).
    selection: str | None = None


@dataclass
class ModuleNode:
    name: str
    oid: OidValue | None = None
    #: EXPLICIT (§13.4 default), IMPLICIT, or AUTOMATIC.
    tag_default: str = "EXPLICIT"
    extensibility_implied: bool = False
    imports: tuple[SymbolsFromModule, ...] = ()
    exports: tuple[str, ...] | None = None  # None = EXPORTS ALL
    assignments: list[object] = field(default_factory=list)
    #: The module's OID-IRI after its object identifier (X.680 13.1): the same node by its labels.
    iri: str | None = None
    #: The encoding instructions passed over, as (line, reference): those of an encoding reference
    #: X.680 Annex E does not list, which a tool warns about and ignores (31.3.2, 54.4). No part of
    #: what the module says to the encodings known here, so of no comparison either.
    ignored: tuple[tuple[int, str], ...] = field(default=(), compare=False)

    def type_assignments(self) -> dict[str, object]:
        return {a.name: a.type for a in self.assignments if isinstance(a, TypeAssignment)}

    def value_assignments(self) -> dict[str, ValueAssignment]:
        return {a.name: a for a in self.assignments if isinstance(a, ValueAssignment)}


__all__ = [
    "VALUES",
    "ChoiceValue",
    "ComponentsOf",
    "ContainingValue",
    "FieldValue",
    "NamedValue",
    "ObjectsSetting",
    "OpenTypeValue",
    "SelectionType",
    "RealNumber",
    "SpecialReal",
    "BitsValue",
    "BoolValue",
    "BracedActual",
    "BracedValue",
    "Builtin",
    "ChoiceType",
    "ClassAssignment",
    "ClassField",
    "ComponentNode",
    "Constrained",
    "ExtensionMarker",
    "IntValue",
    "ModuleNode",
    "NamedNumber",
    "NullValue",
    "ObjectAssignment",
    "ObjectSetAssignment",
    "ObjectSetSpec",
    "OidArc",
    "OidValue",
    "OpenTypeNode",
    "PreLowered",
    "RefValue",
    "SequenceOfType",
    "SequenceType",
    "SetOfType",
    "SetType",
    "StrValue",
    "SymbolsFromModule",
    "Tagged",
    "TypeAssignment",
    "TypeRef",
    "ValueAssignment",
]

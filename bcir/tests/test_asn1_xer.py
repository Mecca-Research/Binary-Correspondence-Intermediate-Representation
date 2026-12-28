"""The functions of the XER rail (`bcir/asn1/xer.py`), and what its clause rows cannot say.

The clauses of X.693 are in `test_asn1_x693`, a peer that was written from them in `test_asn1_xer_peer`, and the texts
of values are held there. Here are a record whose two encodings are written out by hand and counted, the names of types
as a caller gives them, the arguments, and types and values that no module has and a caller in Python may make.
"""

from __future__ import annotations

from bcir.asn1 import pdv, xer
from bcir.asn1.codec import NULL, Asn1Error, Oid
from bcir.asn1.schema import (
    Choice,
    Component,
    Contained,
    ObjectSetTable,
    OpenType,
    Primitive,
    Reference,
    Sequence,
    SequenceOf,
    Set,
    SetOf,
)
from bcir.asn1.tags import Universal
from bcir.asn1.tlv import encode_tlv
from bcir.asn1.xer import (
    ASN1_NAMESPACE,
    ASN1_NAMESPACE_OID,
    BASIC_XER_OID,
    CANONICAL_XER_OID,
    EXTENDED_XER_OID,
    XML_PROLOG,
    XerRules,
    XerTypeNames,
    canonical_realnumber,
    decode_xer,
    encode_xer,
    escape_xmlcstring,
    rules_oid,
    xml_type_name,
)
from bcir.frontends.asn1 import compile_module
from bcir.tests.asn1_loan import LENT, MODULE

BASIC, CANONICAL = XerRules.BASIC, XerRules.CANONICAL
_INTEGER = Primitive(Universal.INTEGER, "INTEGER")
_BOOLEAN = Primitive(Universal.BOOLEAN, "BOOLEAN")
_TEXT = Primitive(Universal.UTF8_STRING, "UTF8String")


def _refuses(action, needle: str) -> None:
    try:
        action()
    except Asn1Error as error:
        assert needle in str(error), f"expected {needle!r} in {error}"
        return
    raise AssertionError(f"expected a refusal mentioning {needle!r}")


# --- one record, by hand -----------------------------------------------------------------

#: The CXER of `LENT`: the types of a component's class APPLICATION first, by their numbers, and then the tags [0] to [3].
_CXER = (
    "<Loan>"
    "<reader><given>Ada</given><middle>K</middle><family>Lind</family></reader>"
    "<ticket>83</ticket>"
    "<shelf>Maps</shelf>"
    "<taken>20260917</taken>"
    "<surety><given>Bo</given><middle>T</middle><family>Lind</family></surety>"
    "<books>"
    "<Book>"
    "<author><given>Cai</given><middle>T</middle><family>Lind</family></author>"
    "<printed>18980414</printed>"
    "</Book>"
    "<Book>"
    "<author><given>Dia</given><middle>B</middle><family>Moor</family></author>"
    "<printed>19630926</printed>"
    "</Book>"
    "</books>"
    "</Loan>"
)
#: What a sender of BASIC-XER may make of it: the order of the definition, and white-space wherever there is no string.
_BASIC = """<?xml version="1.0" encoding="UTF-8"?>
<Loan >
\t<reader>
\t\t<given>Ada</given>
\t\t<middle>K</middle>      \n\
\t\t<family>Lind</family>
\t</reader>
\t<shelf>Maps</shelf>
\t<ticket> 83 </ticket>
\t<taken>20260917</taken\t>
\t<surety><given>Bo</given><middle>T</middle><family>Lind</family></surety>
\t<books>
\t\t<Book> <author>
\t\t\t<given>Cai</given><middle>T</middle><family>Lind</family>
\t\t</author> <printed>18980414</printed> </Book>
\t\t<Book> <printed>19630926</printed> <author>
\t\t\t<given>Dia</given><middle>B</middle><family>Moor</family>
\t\t</author> </Book>
\t</books>
</Loan>
"""
#: How often each element is in it.
_ELEMENTS = {"Loan": 1, "reader": 1, "surety": 1, "books": 1, "Book": 2, "author": 2, "printed": 2, "ticket": 1,
             "shelf": 1, "taken": 1, "given": 4, "middle": 4, "family": 4}  # fmt: skip


def _loan() -> tuple:
    types = compile_module(MODULE, "loan").module.types
    return types["Loan"], {"names": XerTypeNames(types)}


def test_a_record_is_the_elements_that_its_types_name():
    kind, named = _loan()
    assert encode_xer(kind, LENT, **named).decode() == _CXER
    assert decode_xer(_CXER, kind, **named) == LENT
    # Each element has its name twice and five characters beside it, and the rest is values.
    tags = sum(times * (2 * len(name) + 5) for name, times in _ELEMENTS.items())
    values = len("Ada K Lind 83 Maps 20260917 Bo T Lind".replace(" ", ""))
    values += len("Cai T Lind 18980414 Dia B Moor 19630926".replace(" ", ""))
    assert (tags, values, len(_CXER)) == (403, 61, 464)


def test_a_sender_of_basic_xer_has_the_order_of_the_definition_and_white_space():
    """8.1.4, 8.3.4, and X.680 27.9, 28.3: a SET's components come in any order, and so do the items of a SET OF. This
    rail's encoder has the type's order of the first and the value's of the others, and leaves a DEFAULT out."""
    kind, named = _loan()
    basic = encode_xer(kind, LENT, rules=BASIC, **named).decode()
    ticket, shelf = "<ticket>83</ticket>", "<shelf>Maps</shelf>"
    assert basic == _CXER.replace(ticket + shelf, shelf + ticket)
    for text in (basic, _BASIC, _CXER):
        assert decode_xer(text, kind, rules=BASIC, **named) == LENT
    for text in (basic, _BASIC):
        _refuses(lambda t=text: decode_xer(t, kind, **named), "CXER writes this value with")
    kind = compile_module(
        "M DEFINITIONS ::= BEGIN T ::= SEQUENCE { s SET OF INTEGER, d INTEGER DEFAULT 5 } END",
        "loan",
    ).module.types["T"]
    text = encode_xer(kind, {"s": [9, 10], "d": 5}, name="T", rules=BASIC)
    assert text == b"<T><s><INTEGER>9</INTEGER><INTEGER>10</INTEGER></s></T>"


def test_a_canonical_document_is_what_the_encoder_writes_of_its_value():
    """CXER has one encoding of a value (9.1), so its decoder holds a document to the encoder, and to no list of what a
    sender might have done. An encoder that writes a value in another way shows that it does: the document is refused
    where the two part, and BASIC-XER reads both."""
    kind, named = _loan()
    escape = xer.escape_xmlcstring
    xer.escape_xmlcstring = lambda value: escape(value).replace("Lind", "Lynd")
    try:
        _refuses(lambda: decode_xer(_CXER, kind, **named), "CXER writes this value with")
        _refuses(lambda: decode_xer(_CXER, kind, **named), "><family>Lynd</")
        assert decode_xer(_CXER, kind, rules=BASIC, **named) == LENT
    finally:
        xer.escape_xmlcstring = escape
    assert decode_xer(_CXER, kind, **named) == LENT


# --- names -------------------------------------------------------------------------------


def test_the_name_of_a_type_is_its_reference_or_the_one_of_table_4():
    """X.680 14.2, 26.10. A type is one object under all of its names, and the first that is registered is its name."""
    kind, named = _loan()
    book = next(comp for comp in kind.components if comp.name == "books").type.element
    assert xml_type_name(kind, named["names"]) == "Loan"
    assert xml_type_name(book, named["names"]) == "Book"
    assert xml_type_name(book) == xml_type_name(kind) == "SET"
    assert xml_type_name(book, XerTypeNames({"First": book, "Second": book})) == "First"
    assert xml_type_name(book, XerTypeNames().add("Added", book)) == "Added"
    assert xml_type_name(Primitive(Universal.IA5_STRING, "IA5String")) == "IA5String"
    for of, name in (
        (SequenceOf(_INTEGER), "SEQUENCE_OF"),
        (SetOf(_INTEGER), "SET_OF"),
        (Sequence(()), "SEQUENCE"),
        (Choice((Component("a", _INTEGER),)), "CHOICE"),
        (OpenType("OPEN"), "OPEN_TYPE"),
        (pdv.EXTERNAL, "SEQUENCE"),
        (pdv.EMBEDDED_PDV, "SEQUENCE"),
        (pdv.CHARACTER_STRING, "SEQUENCE"),
    ):
        assert xml_type_name(of) == name


def test_a_caller_names_what_no_notation_does():
    """X.680 26.10, X.681 14.12: what is read from a module has the names that are written there, whatever a caller calls
    its types. A list, a string and a table that are built in Python have those that the caller gives, or Table 4's."""
    types = compile_module(
        "M DEFINITIONS ::= BEGIN N ::= INTEGER L ::= SEQUENCE OF INTEGER S ::= OCTET STRING (CONTAINING N) END",
        "names",
    ).module.types
    number, items, string = (types[name] for name in "NLS")
    names = XerTypeNames({"Told": items.element}).add("Told", number)
    given = {"name": "T", "names": names}
    assert encode_xer(items, [5], **given) == b"<T><INTEGER>5</INTEGER></T>"
    assert encode_xer(string, Contained(5), **given) == b"<T><N>5</N></T>"
    row = {"&id": 1, "&V": number}
    opened = OpenType(
        "V",
        table=ObjectSetTable("C", (row,)),
        field="&V",
        governing=(("i",),),
        governing_fields=("&id",),
    )
    beside = Sequence((Component("i", _INTEGER), Component("v", opened)))
    for kind, value, text in (
        (SequenceOf(number), [5], "<{0}>5</{0}>"),
        (SetOf(number), [5], "<{0}>5</{0}>"),
        (Primitive(Universal.OCTET_STRING, "O", contains=number), Contained(5), "<{0}>5</{0}>"),
        (beside, {"i": 1, "v": Contained(5)}, "<i>1</i><v><{0}>5</{0}></v>"),
    ):
        for told, name in ((names, "Told"), (None, "INTEGER")):
            text_told = f"<T>{text.format(name)}</T>"
            assert encode_xer(kind, value, name="T", names=told).decode() == text_told
            decode_xer(text_told, kind, name="T", names=told)
            other = f"<T>{text.format('Other')}</T>"
            _refuses(
                lambda k=kind, o=other, t=told: decode_xer(o, k, name="T", names=t), f"<{name}>"
            )


def test_a_document_is_named_by_the_caller_or_by_its_type():
    """8.3.1, and X.680 14.2: XML keeps the names that begin with its own to itself."""
    thing = Sequence((Component("x", _INTEGER),))
    names = XerTypeNames({"XMLThing": thing})
    assert encode_xer(thing, {"x": 1}).decode() == "<SEQUENCE><x>1</x></SEQUENCE>"
    for given in ({"names": names}, {"name": "XMLThing"}, {"name": "XMLThing", "names": names}):
        text = encode_xer(thing, {"x": 1}, **given).decode()
        assert text == "<_XMLThing><x>1</x></_XMLThing>"
        assert decode_xer(text, thing, **given) == {"x": 1}
        _refuses(lambda g=given: decode_xer("<XMLThing><x>1</x></XMLThing>", thing, **g), "8.3.1")
    for name in ("Thing", "INTEGER", "BIT_STRING", "OPEN_TYPE", "ISO646String", "_XMLThing"):
        assert encode_xer(thing, {"x": 1}, name=name).decode() == f"<{name}><x>1</x></{name}>"
    # A typereference has a capital letter first and is no reserved word (X.680 12.2.1, 12.2.2).
    for name in (
        *("", "a b", "a>", "A--b", "A-", "1a", "é", "A_b", "A.b", "_A", "XML-", "thing", "true"),
        *("TRUE", "BIT", "OID-IRI", "INSTANCE"),
    ):
        _refuses(lambda n=name: encode_xer(thing, {"x": 1}, name=n), "is no name of a type")
        _refuses(lambda n=name: decode_xer("<A/>", thing, name=n), "is no name of a type")
        _refuses(lambda n=name: XerTypeNames({n: thing}), "is no name of a type")


# --- arguments ---------------------------------------------------------------------------


def test_the_prolog_is_the_callers_choice_and_none_of_cxers():
    """8.2.1 has two alternatives, of which 9.1.1 leaves the empty one."""
    text = encode_xer(_INTEGER, 1, name="T", prolog=True, rules=BASIC).decode()
    assert text == XML_PROLOG + "<T>1</T>"
    assert decode_xer(text, _INTEGER, name="T", rules=BASIC) == 1
    _refuses(lambda: encode_xer(_INTEGER, 1, name="T", prolog=True), "9.1.1")
    _refuses(lambda: decode_xer(text, _INTEGER, name="T"), "CXER writes this value with '<T>1</T>'")


def test_the_rule_object_identifiers():
    """40.2, 40.3 and 16.9."""
    assert BASIC_XER_OID == (2, 1, 5, 0)
    assert CANONICAL_XER_OID == (2, 1, 5, 1)
    assert EXTENDED_XER_OID == (2, 1, 5, 2)
    assert ASN1_NAMESPACE_OID == (2, 1, 5, 2, 0, 1)
    assert ASN1_NAMESPACE == "urn:oid:2.1.5.2.0.1"
    assert rules_oid(BASIC) == BASIC_XER_OID and rules_oid(CANONICAL) == CANONICAL_XER_OID


def test_the_text_of_a_real_and_of_a_string():
    """9.2 and X.680 12.15.4, 12.15.5, for whoever writes one without a type."""
    for value, text in (
        (0.0, "0"),
        (-0.0, "-0"),
        (1.0, "1.0E0"),
        (-1.0, "-1.0E0"),
        (0.5, "5.0E-1"),
        (314.159, "3.14159E2"),
        (1234.0, "1.234E3"),
        (1e300, "1.0E300"),
        (1e-5, "1.0E-5"),
    ):
        assert canonical_realnumber(value) == text, value
    assert escape_xmlcstring("a<b>&c") == "a&lt;b&gt;&amp;c"
    assert escape_xmlcstring("\x00\x1f") == "<nul/><is1/>"
    assert escape_xmlcstring("\t\n\r") == "\t\n\r"
    for character in "\ud800\ufffe\uffff":
        _refuses(lambda c=character: escape_xmlcstring("a" + c), "12.15.1")


# --- what a caller in Python may make ----------------------------------------------------


def test_a_value_may_be_given_in_the_forms_that_the_other_rails_take():
    """An item by its identifier, an object identifier by its text, an open type's value as octets of DER."""
    color = Primitive(Universal.ENUMERATED, "ENUMERATED", enumeration=(("red", 0), ("blue", 2)))
    for value in (2, "blue"):
        assert encode_xer(color, value, name="T").decode() == "<T><blue/></T>"
    assert decode_xer("<T><blue/></T>", color, name="T") == 2
    arcs = Primitive(Universal.OBJECT_IDENTIFIER, "OBJECT IDENTIFIER")
    for value in ("2.1.5.1", (2, 1, 5, 1), [2, 1, 5, 1], Oid((2, 1, 5, 1))):
        assert encode_xer(arcs, value, name="T").decode() == "<T>2.1.5.1</T>"
    _refuses(lambda: encode_xer(arcs, 5, name="T"), "expected a tuple of arcs")
    bare = Primitive(Universal.ENUMERATED, "ENUMERATED")
    _refuses(lambda: encode_xer(bare, 1, name="T"), "no enumeration")
    _refuses(lambda: decode_xer("<T><one/></T>", bare, name="T"), "no enumeration")


def test_a_type_that_no_notation_has_is_refused_by_its_number():
    odd = Primitive(63, "ODD")
    _refuses(lambda: encode_xer(odd, 1, name="T"), "no XMLValue notation for UNIVERSAL 63")
    _refuses(lambda: decode_xer("<T/>", odd, name="T"), "no XMLValue notation for UNIVERSAL 63")
    _refuses(lambda: encode_xer(odd, 1), "UNIVERSAL 63 has no xmlasn1typename")
    _refuses(lambda: xml_type_name(object()), "has no XML tag name")


def test_a_set_with_untagged_choices_is_ordered_by_the_smallest_tag_in_each():
    """9.6.1, for a CHOICE in a CHOICE too, and without the alternatives that a version added."""
    deep = Choice((Component("deep", _INTEGER, tag=9),))
    parts = (
        Component("small", _INTEGER, tag=3),
        Component("nested", deep, explicit=True),
        Component("added", _BOOLEAN, tag=1, extension=True),
    )
    kind = Set(
        (
            Component("plain", _INTEGER, tag=2),
            Component("picked", Choice(parts, extensible=True)),
            Component("last", _INTEGER, tag=4),
        )
    )
    value = {"plain": 1, "picked": ("added", True), "last": 2}
    text = "<T><plain>1</plain><picked><added><true/></added></picked><last>2</last></T>"
    assert encode_xer(kind, value, name="T").decode() == text
    assert decode_xer(text, kind, name="T") == value


def _inner() -> tuple[Sequence, bytes, XerTypeNames]:
    inner = Sequence((Component("n", _INTEGER),), "Inner")
    return inner, encode_tlv(inner.encode({"n": 7})), XerTypeNames({"Inner": inner})


def test_a_string_has_the_octets_of_what_it_contains_in_the_value_model():
    """The value of a string with a contents constraint is DER's octets there, or what they are of; its text is an
    element (9.3.1, 9.4), or for BASIC-XER the digits of an XML document (X.682 11.4) and none of DER's."""
    inner, octets, names = _inner()
    kind = Primitive(Universal.OCTET_STRING, "OCTET STRING", contains=inner)
    given = {"name": "T", "names": names}
    element = "<Inner><n>7</n></Inner>"
    for rules in (CANONICAL, BASIC):
        for value in (octets, Contained({"n": 7})):
            assert encode_xer(kind, value, rules=rules, **given).decode() == f"<T>{element}</T>"
        assert decode_xer(f"<T>{element}</T>", kind, rules=rules, **given) == octets
    in_hex = f"<T>{element.encode().hex()}</T>"
    assert decode_xer(in_hex, kind, rules=BASIC, **given) == octets
    _refuses(lambda: decode_xer(in_hex, kind, **given), "CXER writes this value with '<T><Inner>")
    of_der = f"<T>{octets.hex()}</T>"
    _refuses(lambda: decode_xer(of_der, kind, rules=BASIC, **given), "8.1.1")
    # with other rules by name it is no element (X.680 23.4), and the octets are what was given
    named = Primitive(Universal.OCTET_STRING, "O", contains=inner, encoded_by=(2, 1, 2, 1))
    for value in (octets, Contained({"n": 7})):
        assert encode_xer(named, value, **given).decode() == f"<T>{octets.hex().upper()}</T>"


def test_an_open_type_that_the_table_tells_is_a_value_and_another_one_octets():
    """8.5 with X.681 14.6 and 9.12; and a decoder adds the value beside the octets (X.682 10.19)."""
    inner, octets, names = _inner()
    table = ObjectSetTable("C", ({"&id": 1, "&Type": inner},), extensible=True)
    opened = OpenType(
        "OPEN", table=table, field="&Type", governing=(("id",),), governing_fields=("&id",)
    )
    kind = Sequence((Component("id", _INTEGER), Component("body", opened)), "Outer")
    given = {"name": "T", "names": names}
    text = "<T><id>1</id><body><Inner><n>7</n></Inner></body></T>"
    read = {"id": 1, "body": octets, "body.resolved": {"n": 7}}
    for rules in (CANONICAL, BASIC):
        for value in ({"id": 1, "body": octets}, {"id": 1, "body": Contained({"n": 7})}, read):
            assert encode_xer(kind, value, rules=rules, **given).decode() == text
        assert decode_xer(text, kind, rules=rules, **given) == read
    unknown, digits = (
        {"id": 9, "body": octets},
        f"<T><id>9</id><body>{octets.hex().upper()}</body></T>",
    )
    assert encode_xer(kind, unknown, rules=BASIC, **given).decode() == digits
    assert decode_xer(digits, kind, rules=BASIC, **given) == unknown
    _refuses(lambda: encode_xer(kind, unknown, **given), "9.12")
    _refuses(lambda: decode_xer(digits, kind, **given), "9.12")


def test_the_items_of_a_list_built_in_python_are_named_by_their_types():
    """A list that was lowered from notation says itself what its items are called, and the names tell it of others."""
    inner, _octets, names = _inner()
    given = {"name": "T", "names": names}
    for of, value, text in (
        (SequenceOf(inner), [{"n": 1}], "<T><Inner><n>1</n></Inner></T>"),
        (
            SequenceOf(Reference("Inner", {"Inner": inner})),
            [{"n": 1}],
            "<T><Inner><n>1</n></Inner></T>",
        ),
        (
            SetOf(_TEXT),
            ["b", "ab", "a"],
            "<T><UTF8String>a</UTF8String><UTF8String>ab</UTF8String><UTF8String>b</UTF8String></T>",
        ),
        (SequenceOf(_BOOLEAN), [True, False], "<T><true/><false/></T>"),
        (SequenceOf(Primitive(Universal.NULL, "NULL")), [NULL, NULL], "<T><NULL/><NULL/></T>"),
    ):
        assert encode_xer(of, value, **given).decode() == text
        read = decode_xer(text, of, **given)
        assert read == (sorted(value) if isinstance(of, SetOf) else value), text

"""What a reader says when it refuses (laws L1, every exit is a verdict, and L3, a bound lives where the resource commits).

A message is as long as its sender likes. A refusal that repeats the whole of a name, a text or a number takes it into every
log on its way, and a number of more digits than Python converts (4,300) ends the refusal itself in an error that is none of
the reader's. So the rules of ASN.1, the readers of the other formats and the writers are given names, texts, numbers and
values of 5,000 characters, digits and items here, brackets that open 5,000 times and characters that have no octets. What
comes back is a value or the reader's own refusal, in at most 400 characters (`bcir/refusals.py`).
"""

from __future__ import annotations

import ast
import functools
import importlib
import inspect
import pkgutil
import re
from decimal import Decimal

from bcir.asn1 import tool
from bcir.asn1.admit import violations
from bcir.asn1.codec import NULL, Oid, RelativeOid
from bcir.asn1.emit import EmitRules, emit, flatten
from bcir.asn1.encode_plan import compile_encode_plan
from bcir.asn1.gser import decode_gser, encode_gser
from bcir.asn1.schema import Component
from bcir.asn1.tags import Asn1Error, encode_tag
from bcir.asn1.values import BitString
from bcir.contract import document, jsontext
from bcir.contract.model import ContractError
from bcir.formats import cbor, cddl, msgpack, protobuf, sdxf, xdr, xml10, xsd_regex
from bcir.frontends.abnf import reader as abnf
from bcir.frontends.asn1 import compile_module
from bcir.frontends.csn1 import notation as csn1
from bcir.net import dns, http
from bcir.pkix import pem
from bcir.refusals import MOST, Refusal
from bcir.smime import mime

_MANY = 5000  # characters, digits, arcs, items, brackets: more digits than Python converts

# --- the rules of ASN.1 ---------------------------------------------------------------------------

_TYPES = """M DEFINITIONS AUTOMATIC TAGS ::= BEGIN
  A1 ::= UTCTime  A2 ::= GeneralizedTime  A3 ::= DATE  A4 ::= TIME-OF-DAY  A5 ::= DATE-TIME  A6 ::= DURATION
  B1 ::= OID-IRI  B2 ::= RELATIVE-OID-IRI  B3 ::= OBJECT IDENTIFIER  B4 ::= RELATIVE-OID
  C1 ::= PrintableString  C2 ::= NumericString  C3 ::= VisibleString  C4 ::= UTF8String  C5 ::= BMPString
  C6 ::= IA5String ("a" | "b")  C7 ::= PrintableString (FROM ("a".."c"))
  D1 ::= INTEGER (0..7)  D2 ::= REAL  D3 ::= BOOLEAN  D4 ::= ENUMERATED {a, b}  D5 ::= NULL
  E1 ::= BIT STRING (SIZE (0..3))  E2 ::= OCTET STRING (SIZE (3))
  F1 ::= SEQUENCE { a INTEGER, b PrintableString OPTIONAL }  F2 ::= CHOICE { a INTEGER }  F3 ::= SEQUENCE OF BOOLEAN
END"""
_RULES = tuple(rule for rule in tool.RULE_NAMES if rule != "ber")  # which is read, and not written
_TEXTS = tuple(
    each * (_MANY // len(each))
    for each in ("x", "\u00e9", "9", "/1", "1.2.", "2020-01-01", '"', "/1/-", "-1")
)
_VALUES = (
    *_TEXTS,
    b"x" * _MANY,
    list(range(_MANY)),
    {"a" * _MANY: 1},
    {"a": "x" * _MANY},
    {"a": 1, "b": "\u00e9" * _MANY},
    ("a" * _MANY, 1),
    ("a", "x" * _MANY),
    (10**_MANY, 1),
    BitString(b"x" * _MANY, 0),
    Oid((1, 2, *range(_MANY))),
    Oid((3, 4, *range(_MANY))),
    10**_MANY,
    -(10**_MANY),
)


def _told(call, *given, **more) -> str:
    """What the refusal says, or nothing where there is none. Any error that is no refusal is an error of the test."""
    try:
        call(*given, **more)
    except (Asn1Error, Refusal) as exc:
        return str(exc)
    return ""


def _types() -> dict:
    return compile_module(_TYPES, "m").types


def test_a_rule_of_asn1_shows_a_part_of_the_value_that_it_does_not_write():
    long = []
    for name, kind in _types().items():
        rails = {rule: functools.partial(tool.encode, kind, rule=rule) for rule in _RULES}
        rails["gser"] = functools.partial(encode_gser, kind)
        try:
            plan = compile_encode_plan(kind, module="M", type_name=name)
        except Asn1Error:
            pass  # a type that the plan rail does not have
        else:
            rails["plan"] = functools.partial(flatten, plan)
        for value in _VALUES:
            said = [(rail, _told(write, value)) for rail, write in rails.items()]
            said += [("the checker", each) for each in violations(kind, value)]
            long += [(name, rail, len(each), each[:80]) for rail, each in said if len(each) > MOST]
    assert not long, (len(long), long[:4])


def _messages(name: str, kind, text: str):
    """Messages in which `text` stands where a value does, or a name: (the rule, the message)."""
    octets = text.encode()
    sized = b"\x82" + len(octets).to_bytes(2, "big") + octets
    for tag in Component("a", kind).expected_tags():
        yield "ber", encode_tag(tag) + sized
    for rule in ("der", "uper", "aper", "coer", "boer"):
        yield rule, octets
    for rule in ("coer", "boer"):
        yield rule, sized
    for rule in ("xer", "cxer"):
        yield rule, f"<{name}>{text}</{name}>".encode()
        yield rule, f"<{text}/>".encode()
    for rule in ("jer", "cjer"):
        for form in ('"{}"', '{{"{}":1}}', "[{}]", "{}"):
            yield rule, form.format(text).encode()
    for form in ('"{}"', "{{ a {} }}", "{{ {} 1 }}", "{}:1", "{}"):
        yield "gser", form.format(text).encode()


def test_a_rule_of_asn1_shows_a_part_of_the_message_that_it_does_not_read():
    long, read = [], 0
    for name, kind in _types().items():
        for text in _TEXTS:
            for rule, message in _messages(name, kind, text):
                if rule == "gser":
                    said = _told(decode_gser, message, kind)
                else:
                    said = _told(tool.decode, kind, message, rule)
                read += not said
                if len(said) > MOST:
                    long.append((name, rule, len(said), said[:80]))
    assert not long, (len(long), long[:4])
    assert read > 100, "the messages are to be read by the types that have such values"


#: What a refusal of ASN.1 shows whole, in each module of the rules: a name that the ASN.1 module gives, which has at most
#: 1,024 characters, one character of a string, a few characters from where the reader stands, and what only a caller
#: within BCIR names.
_SHOWN_WHOLE = {
    "admit": {"ch", "comp.name"},
    "codec": set(),
    "constraints": {"self.name", "named[0]", "end"},
    "emit": {"kind", "rules"},
    "gser": {"text.decode()", "pattern.pattern.decode()", "name", "c.name", "comp.name"},
    "jer": {
        *("comp.name", "alt.name", "target.name", "name", "named[name]", "of_kind[shape]"),
        *("one", "other"),
    },
    "oer": {"comp.name", "alt.name"},
    "per": {"ch", "comp.name"},
    "schema": {"comp.name", "member.name", "taken.name", "self.target_name", "lacking", "missing"},
    "tags": set(),
    "values": set(),
    "xer": {"comp.name", "text[at:at + 12]", "node.text[end:end + 24]"},
}


def test_a_text_that_a_message_gives_is_cut_wherever_a_rule_of_asn1_shows_it():
    """The two tests above cannot come to every refusal. So each `!r` and `!a` in the text of one has a bound, or shows
    what `_SHOWN_WHOLE` says why it needs none; a number, which has neither, is shown by `value_shown`."""
    for module, whole in _SHOWN_WHOLE.items():
        tree = ast.parse(inspect.getsource(importlib.import_module(f"bcir.asn1.{module}")))
        named = [each for each in ast.walk(tree) if isinstance(each, ast.FunctionDef)]
        reprs = {
            id(part) for each in named if each.name.startswith("__") for part in ast.walk(each)
        }
        shown: dict[str, int] = {}
        for part in ast.walk(tree):
            if isinstance(part, ast.FormattedValue) and part.conversion >= 0:
                bound = ast.unparse(part.format_spec) if part.format_spec else ""
                if id(part) not in reprs and not re.search(r"\.[1-8][0-9]'", bound):
                    shown[ast.unparse(part.value)] = part.lineno
        assert set(shown) == whole, (module, {k: n for k, n in shown.items() if k not in whole})


_KINDS = """M DEFINITIONS AUTOMATIC TAGS ::= BEGIN
  A ::= BOOLEAN  B ::= INTEGER  C ::= ENUMERATED {a, b}  D ::= REAL  E ::= NULL  F ::= OCTET STRING  G ::= BIT STRING
  H ::= UTF8String  I ::= UTCTime  J ::= DATE  K ::= OBJECT IDENTIFIER  L ::= RELATIVE-OID  M ::= OID-IRI
  N ::= SEQUENCE { a INTEGER OPTIONAL }  O ::= SET { a INTEGER OPTIONAL }  P ::= SEQUENCE OF BOOLEAN
  Q ::= SET OF BOOLEAN  R ::= CHOICE { a INTEGER, b BOOLEAN }
END"""
_LISTS = ([], [True], [False, True])  # as DER orders a SET OF them
#: Values of each type, each of its one kind in Python. Each is given for every other type as well.
_OF_A_KIND = {
    "A": (True, False),
    "B": (0, 1, 5, -1),
    "C": (0, 1),
    "D": (1.0, 1.5, Decimal(1), Decimal("1.5")),
    "E": (NULL,),
    "F": (b"", b"1", b"\x01\x02"),
    "G": (BitString(b"\x80", 0), BitString(b"\x80", 7)),
    "H": ("", "a", "1", "1.2", "/1/2", "2020-01-01", "200101000000Z"),
    "I": ("200101000000Z",),
    "J": ("2020-01-01",),
    "K": (Oid((1, 2)), Oid((2, 100, 3))),
    "L": (RelativeOid((1,)), RelativeOid((1, 2))),
    "M": ("/1/2",),
    "N": ({}, {"a": 1}),
    "O": ({}, {"a": 1}),
    "P": _LISTS,
    "Q": _LISTS,
    "R": (("a", 1), ("b", True)),
}
_NO_GSER = ("J", "M")  # types of X.680 (2008), which RFC 3641 does not have
_OF_NO_KIND = (
    None,
    (),
    (1,),
    (1, 2),
    ([1], 2),
    ({"a": 1}, 2),
    ({1}, 2),
    [1, 2],
    [([1], 2)],
    {"z": 1},
    {"b": True},
    {1: 1},
    {1},
    1j,
    object(),
    range(2),
    type,
)
#: What else some of the rules take: an item of an enumeration by its name, arcs that are no `Oid`, or in a text of numbers
#: apart by full stops, a tuple for a list, and the one alternative of a CHOICE as a mapping. An XML text does not say the
#: base of a REAL.
_STANDS_FOR = {
    "C": (("a", 0),),
    "D": ((1.0, Decimal(1)), (1.5, Decimal("1.5"))),
    "K": tuple((each, Oid((1, 2))) for each in ("1.2", (1, 2), [1, 2], RelativeOid((1, 2)))),
    "L": (
        ("1", RelativeOid((1,))),
        ((1,), RelativeOid((1,))),
        (Oid((2, 100, 3)), RelativeOid((2, 100, 3))),
        *((each, RelativeOid((1, 2))) for each in ("1.2", (1, 2), [1, 2], Oid((1, 2)))),
    ),
    "P": (((), []),),
    "Q": (((), []),),
    "R": (({"a": 1}, ("a", 1)), ({"b": True}, ("b", True))),
}


def _is(one, other) -> bool:
    """Whether the two are one value of one kind: `True` is no 1 and 1.0 is none, though Python has them equal."""
    return type(one) is type(other) and repr(one) == repr(other)


def test_a_rule_of_asn1_writes_a_value_of_its_types_kind_and_no_other():
    """What it writes is read as the value that it was given: `flatten`, the front half of the plan rail, made an INTEGER
    of 1.7, five octets of 5 and an empty SEQUENCE of whatever was none."""
    given = [value for values in _OF_A_KIND.values() for value in values] + [*_OF_NO_KIND]
    written = 0
    for name, kind in compile_module(_KINDS, "m").types.items():
        rails = {
            rule: (
                functools.partial(tool.encode, kind, rule=rule),
                functools.partial(tool.decode, kind, rule=rule),
            )
            for rule in _RULES
        }
        if name not in _NO_GSER:
            rails["gser"] = (
                functools.partial(encode_gser, kind),
                functools.partial(decode_gser, kind=kind),
            )
        try:
            plan = compile_encode_plan(kind, module="M", type_name=name)
        except Asn1Error:
            pass  # a type that the plan rail does not have
        else:
            rails["plan"] = (
                functools.partial(_by_the_plan, plan),
                functools.partial(tool.decode, kind, rule="coer"),
            )
        others = _STANDS_FOR.get(name, ())
        for value in given:
            of_it = any(_is(value, each) for each in _OF_A_KIND[name])
            assert of_it == (not violations(kind, value)), (name, value, "the checker")
            for rail, (write, read) in rails.items():
                try:
                    octets = write(value)
                except Asn1Error:
                    assert not of_it, (name, rail, value, "refused")
                    continue
                back = read(octets)
                stands_for = any(_is(value, one) and _is(back, other) for one, other in others)
                assert (of_it and _is(back, value)) or stands_for, (
                    name,
                    rail,
                    value,
                    "written as",
                    back,
                )
                written += 1
    assert written > 400, written


def _by_the_plan(plan, value) -> bytes:
    return emit(plan, flatten(plan, value), rules=EmitRules.COER)


# --- the readers of the other formats -------------------------------------------------------------

_READERS_OF = (
    "bcir.formats",
    "bcir.contract",
    "bcir.smime",
    "bcir.net",
    "bcir.pkix",
    "bcir.cms",
    "bcir.tls",
    "bcir.crypto",
    "bcir.frontends.abnf",
    "bcir.frontends.csn1",
)
#: Errors that no message has a part in: a library that is not there, a corpus file that is not as pinned, a search given up.
_NO_REFUSALS = {
    "bcir.crypto.intree.Unavailable",
    "bcir.frontends.abnf.corpus.CorpusError",
    "bcir.frontends.abnf.sample._TooLong",
    "bcir.frontends.csn1.corpus.CorpusError",
}


def _errors() -> dict:
    """Each class of error that a module of the readers defines."""
    found = {}
    for package in map(importlib.import_module, _READERS_OF):
        names = [package.__name__]
        names += [each.name for each in pkgutil.walk_packages(package.__path__, names[0] + ".")]
        for module in map(importlib.import_module, names):
            for name, kind in vars(module).items():
                if inspect.isclass(kind) and issubclass(kind, Exception):
                    if kind.__module__ == module.__name__:
                        found[f"{module.__name__}.{name}"] = kind
    return found


def test_each_error_of_a_reader_holds_its_text():
    """A message of the reader's may show whatever it likes: the class of the error has the bound."""
    errors = _errors()
    free = {name for name, kind in errors.items() if not issubclass(kind, Refusal)}
    assert free == _NO_REFUSALS, free ^ _NO_REFUSALS
    for name, kind in errors.items():
        if name in free:
            continue
        module = importlib.import_module(kind.__module__)
        codes = getattr(module, "CODES", None) or getattr(module, "ALERTS", None) or ["a code"]
        given = dict.fromkeys(("text", "message", "detail"), "x" * _MANY + "the end")
        given |= {"kind": "a kind", "layer": "a layer", "status": 400}
        given |= dict.fromkeys(("code", "alert"), next(iter(codes)))
        error = kind(**{n: given[n] for n in inspect.signature(kind).parameters if n in given})
        assert 0 < len(str(error)) <= MOST, (name, len(str(error)))
        assert str(error).endswith("the end"), name
        for part, value in vars(error).items():
            assert len(ascii(value)) <= MOST + 2, (name, part, len(value))
    short = Refusal("a text of a few words")
    assert str(short) == "a text of a few words"


_D = "9" * _MANY  # a number of too many digits
_F = "F" * _MANY
_LONE = "\ud800"  # a surrogate alone, which no octets stand for
_PROTO = 'syntax = "proto2"; '
_CONTRACT = (
    '{"format":"bcir-contract","version":0,"name":"a","revision":1,"root":"A","types":{"A":%s}}'
)


def _nested(begin: str, end: str, inside: str = "") -> str:
    return begin * _MANY + inside + end * _MANY


def _of_octets(read):
    return lambda text: read(text.encode("utf-8", "surrogatepass"))


def _definitions(text: str):
    """CSN.1's reader goes on behind a definition that it refuses, and gives the refusals beside those it has read."""
    definitions, refused = csn1.parse(text)
    for _, why in refused:
        raise csn1.Csn1Error(why)
    return definitions


def _headers(fields: str) -> str:
    return f"POST / HTTP/1.1\r\nHost: a\r\n{fields}\r\n\r\n"


#: (the reader, what reads, its error, {a text: some words of the refusal, or nothing where the text is read})
_HOSTILE = (
    (
        "XML",
        _of_octets(xml10.read),
        xml10.XmlError,
        {
            f"<a>&#{_D};</a>": "is no XML character",
            f"<a>&#x{_F};</a>": "is no XML character",
            f"<a b='&#{_D};'/>": "is no XML character",
            f"<a>&#{'0' * _MANY}65;</a>": "",
            f"<?xml version='1.{_D}'?><a/>": "outside this profile",
            _nested("<a>", "</a>"): "nested past 256",
            f"<a>{_LONE}</a>": "is not utf-8",
        },
    ),
    (
        "JSON",
        jsontext.read,
        jsontext.JsonError,
        {
            _D: "",
            f"1e{_D}": "",
            _nested("[", "]"): "nesting past 64",
            _nested('{"a":', "}"): "nesting past 64",
            f'"{_LONE}"': "surrogate",
            '"\\ud800"': "surrogate",
        },
    ),
    (
        "a contract",
        document.read_contract,
        ContractError,
        {
            (_CONTRACT % '{"kind":"boolean"}').replace(
                '"version":0', f'"version":{_D}'
            ): "contract.version: a number of 5000 characters",
            _CONTRACT
            % f'{{"kind":"integer","min":"-{_D}","max":"0"}}': "types.A.min: a number of 5001 characters",
            _CONTRACT
            % f'{{"kind":"integer","min":"{_D}x","max":"0"}}': "a decimal integer string is expected",
            _CONTRACT
            % _nested(
                '{"kind":"list","min":0,"max":1,"item":', "}", '{"kind":"boolean"}'
            ): "nesting past 64",
        },
    ),
    (
        "XDR",
        xdr.parse,
        xdr.XdrError,
        {
            f"const a = {_D};": "a number of 5000 characters",
            f"const a = -{_D};": "a number of 5001 characters",
            f"const a = 0x{_F};": "a number of 5002 characters",
            f"const a = 0{'7' * _MANY};": "a number of 5001 characters",
            f"typedef int a[{_D}];": "a number of 5000 characters",
            f"enum e {{ a = {_D} }};": "a number of 5000 characters",
            f"struct a {_nested('{ struct ', ' x; }', '{ int y; }')};": "nested at most 64 deep",
            f"typedef int {_LONE};": "is no XDR token",
            f"union u switch (int d) {{ case {_D}: void; }};": "a number of 5000 characters",
        },
    ),
    (
        "Protocol Buffers",
        lambda text: protobuf.Pool().add("x.proto", _PROTO + text),
        protobuf.ProtoError,
        {
            f"message M {{ optional int32 a = {_D}; }}": "a number of 5000 characters",
            f"message M {{ optional int32 a = 1 [default = {_D}]; }}": "a number of 5000 characters",
            f"message M {{ optional double a = 1 [default = {_D}]; }}": "a number of 5000 characters",
            f"message M {{ optional double a = 1 [default = -1{'0' * 400}]; }}": "",
            f"message M {{ optional double a = 1 [default = 1e{_D}]; }}": "",
            f"message M {{ reserved {_D}; }}": "a number of 5000 characters",
            f"message M {{ extensions 1 to {_D}; }}": "a number of 5000 characters",
            f"enum E {{ a = -{_D}; }}": "a number of 5000 characters",
            f"enum E {{ a = 0x{_F}; }}": "a number of 5002 characters",
            f"message M {_nested('{ message M ', '}', '{}')}": "nested at most 64 deep",
            f"message M {_nested('{ optional group G = 1 ', '}', '{}')}": "nested at most 64 deep",
            f"option (x) = {_nested('{ a ', '}')};": "",
            f"option (x) = {_nested('{ a: [', '] }')};": "",
            f"option (x) = {{ a: {_D} }};": "a number of 5000 characters",
            f'import "{_LONE}";': "a surrogate",
        },
    ),
    (
        "CDDL",
        cddl.compile_cddl,
        cddl.CddlError,
        {
            f"a = {_D}": "more than 1024 characters",
            f"a = -{_D}": "more than 1024 characters",
            f"a = 1.{_D}": "more than 1024 characters",
            f"a = 1e{_D}": "more than 1024 characters",
            f"a = #6.{_D}(int)": "more than 1024 characters",
            f"a = {_nested('[', ']')}": "nests past 64 levels",
            f"a = {_nested('(', ')', 'int')}": "nests past 64 levels",
            f"a = '{_LONE}'": "no surrogates",
        },
    ),
    (
        "XSD's regular expressions",
        xsd_regex.regular,
        xsd_regex.RegexError,
        {
            f"a{{{_D}}}": "more than 65536 parts",
            f"a{{1,{_D}}}": "more than 65536 parts",
            _nested("(", ")"): "more than 64 groups",
            _nested("[a-[", "]]"): "[ stands for itself only as",
        },
    ),
    (
        "CBOR's diagnostic notation",
        cbor.parse_diagnostic,
        cbor.CborError,
        {
            _D: "more than 1024 digits",
            f"-{_D}": "more than 1024 digits",
            f"{_D}(1)": "more than 1024 digits",
            f"1e{_D}": "more than 1024 digits",
            f"simple({_D})": "more than 1024 digits",
            f"1_{_D}": "text follows the item",
            _nested("[", "]"): "nesting past 256",
            _nested("1(", ")", "1"): "nesting past 256",
            f'"{_LONE}"': "half a surrogate pair",
        },
    ),
    (
        "MIME",
        _of_octets(mime.parse),
        mime.MimeError,
        {
            f"Content-Type: multipart/mixed; boundary={_D}\r\n\r\n": "a header line of 5040 octets",
            f"Content-Type: {_nested('(', ')')}\r\n\r\n": "a header line of 10014 octets",
        },
    ),
    (
        "a Content-Type",
        mime.parse_content_type,
        mime.MimeError,
        {
            f"a/b; c={_D}": "",
            f"a/b{_nested('(', ')')}": "malformed Content-Type parameter",
            f"a/b; c={_LONE}": "a token or a quoted string",
        },
    ),
    (
        "HTTP",
        _of_octets(lambda octets: http.Reader("request").feed(octets)),
        http.HttpError,
        {
            _headers(f"Content-Length: {_D}"): "not one decimal number",
            _headers("Transfer-Encoding: chunked") + "F" * 1000 + "\r\n": "a chunked body past",
            _headers("Transfer-Encoding: chunked") + _F + "\r\n": "a line past 1024 octets",
            f"GET /{_LONE} HTTP/1.1\r\nHost: a\r\n\r\n": "a request target of no",
            f"GET http://a:{_D}/ HTTP/1.1\r\nHost: a\r\n\r\n": "",
        },
    ),
    (
        "HTTP's answers",
        _of_octets(lambda octets: http.Reader("response").feed(octets)),
        http.HttpError,
        {f"HTTP/1.1 {_D} OK\r\n\r\n": "a status line outside"},
    ),
    (
        "a DNS name",
        dns.name,
        dns.DnsError,
        {
            "\u00e9.org": "a name in ASCII is expected",
            _LONE: "a name in ASCII is expected",
            "a" * _MANY: "a label of 5000 octets",
            ".".join("a" * _MANY): "a name of 10001 octets",
            "a..b": "an empty label",
        },
    ),
    (
        "PEM",
        pem.blocks,
        pem.PemError,
        {
            f"-----BEGIN {_D}-----\n": "does not end",
            f"-----BEGIN A-----\n{_LONE}\n-----END A-----\n": "not base64",
        },
    ),
    (
        "ABNF",
        abnf.read_rules,
        abnf.AbnfSyntaxError,
        {
            f"a = %d{_D}\r\n": "is past this reader's bound",
            f'a = {_D}"a"\r\n': "is past this reader's bound",
            f"a = {_nested('(', ')', '%d1')}\r\n": "nest past 64 levels",
            f"a = {_nested('[', ']', '%d1')}\r\n": "nest past 64 levels",
            f'a = "{_LONE}"\r\n': "outside what ABNF's own grammar admits",
            f"{'a' * _MANY} = \r\n": "begins no element",
        },
    ),
    (
        "CSN.1",
        _definitions,
        csn1.Csn1Error,
        {
            f"< a > ::= bit ({_D});": "a number of 5000 characters",
            f"< a > ::= bit ({_nested('(', ')', '1')});": "brackets nested past 64",
            f"< a > ::= {_nested('{', '}', 'bit')};": "brackets nested past 64",
            f"< a > ::= {_nested('< b : ', '>', 'bit')};": "brackets nested past 64",
            f"< a > ::= bit * {_nested('(', ')', '1')};": "brackets nested past 64",
            f"< a > ::= {_LONE};": "no description starts with",
        },
    ),
)


def test_a_reader_ends_in_its_own_refusal_whatever_a_text_holds():
    for what, read, error, texts in _HOSTILE:
        for text, words in texts.items():
            try:
                read(text)
            except error as exc:
                said = str(exc)
                assert words and words in said, (what, text[:40], said[:200])
                assert len(said) <= MOST, (what, text[:40], len(said))
            else:
                assert not words, (what, text[:40], "read")


# --- the writers ----------------------------------------------------------------------------------

_BIG = 10**_MANY
_STRUCT = xdr.parse("""struct s {
  int i; unsigned int u; hyper h; bool b; float f; double d; opaque o[4]; opaque v<4>; string t<4>; int a[2]; int l<2>;
  int *p; enum { A = 1 } e; union switch (int k) { case 1: int x; } n;
};""")
_RIGHT = {
    "i": 1, "u": 1, "h": 1, "b": True, "f": 1.0, "d": 1.0, "o": b"abcd", "v": b"", "t": b"a", "a": [1, 2], "l": [],
    "p": None, "e": "A", "n": (1, 1),
}  # fmt: skip
_WRONG_IN_XDR = {
    "i": (_BIG, -(1 << 31) - 1, 1 << 31, "1", 1.0, True, None),
    "u": (_BIG, -1, 1 << 32, [_BIG]),
    "h": (_BIG, 1 << 63),
    "b": (1, None),
    "f": (_BIG, "1", 1e300, 0.1, True),
    "d": (_BIG, "1", [_BIG]),
    "o": (b"abc", "abcd", _BIG),
    "v": (b"abcde", "a"),
    "t": ("a", b"abcde", b"a\0", _BIG),
    "a": ([1], [1, 2, 3], [1, _BIG], _BIG),
    "l": ([1, 2, 3], ["1"]),
    "p": ("1", _BIG),
    "e": ("B", 1, _BIG, [1], "a" * _MANY),
    "n": ((2, 1), (_BIG, 1), (1, _BIG), 1),
}
_POOL = protobuf.Pool().add(
    "x.proto",
    """syntax = "proto2"; package p;
    enum E { A = 0; B = 2; } message S {}
    message M {
      optional int32 a = 1; optional int64 b = 2; optional uint32 c = 3; optional uint64 d = 4; optional sint32 e = 5;
      optional sint64 f = 6; optional fixed32 g = 7; optional fixed64 h = 8; optional sfixed32 i = 9; optional sfixed64 j = 10;
      optional bool k = 11; optional float l = 12; optional double m = 13; optional string n = 14; optional bytes o = 15;
      optional E p = 16; optional S q = 17; repeated int32 r = 18; repeated int32 s = 19 [packed = true];
      map<string, int32> t = 20; map<int32, E> u = 21; optional group V = 22 {} repeated E w = 23 [packed = true];
    }""",
)
_FIELDS = {f.name: f for f in _POOL.message("p.M").fields.values()}
_S32, _U32 = ((1 << 31) - 1, -(1 << 31)), ((1 << 32) - 1, 0)
_S64, _U64 = ((1 << 63) - 1, -(1 << 63)), ((1 << 64) - 1, 0)
_IN_PROTO = {
    "a": _S32, "b": _S64, "c": _U32, "d": _U64, "e": _S32, "f": _S64, "g": _U32, "h": _U64, "i": _S32, "j": _S64,
    "k": (True, False), "l": (1.5, 2), "m": (1.5, 2), "n": ("a", "\u00e9"), "o": (b"a", b""), "p": (0, 2),
    "r": ([1, -1],), "s": ([1, -1],), "t": ({"a": 1},), "u": ({1: 2},), "w": ([2, 0],),
}  # fmt: skip
_WRONG_IN_PROTO = {
    **{
        name: (_BIG, _IN_PROTO[name][0] + 1, _IN_PROTO[name][1] - 1, True, "1", 1.0, None)
        for name in "abcdefghij"
    },
    "k": (1, 0, "x", None),
    "l": (_BIG, "1.5", None, True),
    "m": (_BIG, "1.5", None, True),
    "n": (
        _BIG,
        b"a",
        _LONE,
        "\udcc3\udca9",
        None,
    ),  # the last stands for the octets of another text
    "o": (5, "a", [1, 2], None),
    "p": (1, _BIG, "A", True),
    "q": (1, None, {}, protobuf.Value(_POOL.message("p.M"))),
    "r": (1, None, [1 << 31], ["1"], {1: 1}),
    "s": (1, None, [1 << 31], ["1"]),
    "t": ([1], None, {1: 1}, {"a": 1 << 31}, {"a": 1, 2: 2}),
    "u": ({1: 1}, {"1": 0}, {1 << 31: 0}),
    "v": (protobuf.Value(_POOL.message("p.S")), 1),
    "w": ([1], [0, 2, _BIG]),
}


#: What a chunk of SDXF has no form for: its data type, whether it is an array, and the values.
_WRONG_IN_SDXF = (
    (sdxf.STRUCTURE, False, (None, True, 5, _BIG, 1.5, "a", b"a", [1], [_BIG], {1: 1}, object())),
    (sdxf.STRUCTURE, True, ([],)),
    (sdxf.BITS, False, (None, True, 5, 1.5, "a", [b"a"], {1: 1}, object())),
    (sdxf.CHAR, True, (None, 5, b"ab", "ab", ["a"], [b"a", b"ab"], [None], object())),
    (sdxf.NUMERIC, False, (None, True, _BIG, 1 << 63, 1.5, "1", b"1", [1], object())),
    (sdxf.NUMERIC, True, (None, True, 5, "1", b"1", {1: 1}, ["1"], [True], [_BIG], object())),
    (sdxf.FLOAT, False, (None, True, _BIG, "1", b"1", [1.0], object())),
    (sdxf.FLOAT, True, (None, 1.0, ["1"], [True], [_BIG])),
    (sdxf.UTF8, False, (None, True, 5, 1.5, b"a", _LONE, ["a"], object())),
    (sdxf.UTF8, True, (None, "ab", [b"a"], [_LONE], object())),
    (sdxf.PENDING, False, (b"", [])),
)


def _in_proto(name: str, value) -> bytes:
    message = protobuf.Value(_POOL.message("p.M"))
    message.fields[_FIELDS[name].number] = value
    return protobuf.encode(_POOL, message, deterministic=True)


#: (the writer, what writes, its error, the values that it has no form for)
_WRITERS = (
    ("CBOR", cbor.encode, cbor.CborError, (object(), _LONE, [_LONE], {1: _LONE})),
    (
        "a tag of CBOR",
        lambda v: cbor.encode(cbor.Tag(v, 1)),
        cbor.CborError,
        (_BIG, 1 << 64, -1, "1", 1.0, None, True),
    ),
    (
        "a simple value of CBOR",
        cbor.Simple,
        cbor.CborError,
        (_BIG, 256, -1, 24, "1", 1.0, None, True),
    ),
    (
        "MessagePack",
        msgpack.pack,
        msgpack.MsgpackError,
        (_BIG, -_BIG, 1 << 64, [_BIG], object(), _LONE),
    ),
    (
        "a map of MessagePack",
        lambda v: msgpack.pack(msgpack.MsgMap(v)),
        msgpack.MsgpackError,
        (None, True, 1, "ab", b"ab", [1], ["ab"], [(1,)], [(1, 2, 3)], [(1, _BIG)], object()),
    ),
    (
        "the type of an extension of MessagePack",
        lambda v: msgpack.Ext(v, b"a"),
        msgpack.MsgpackError,
        (_BIG, 128, -129, -1, 1.0, "1", None, True),
    ),
    (
        "an extension of MessagePack",
        lambda v: msgpack.Ext(1, v),
        msgpack.MsgpackError,
        (None, True, 1, _BIG, "a", [1], object()),
    ),
    (
        "the seconds of MessagePack",
        msgpack.Timestamp,
        msgpack.MsgpackError,
        (_BIG, 1 << 63, 1.0, "1", None, True),
    ),
    (
        "the nanoseconds of MessagePack",
        lambda v: msgpack.Timestamp(1, v),
        msgpack.MsgpackError,
        (_BIG, 10**9, -1, 1.0, "1", None, True),
    ),
    *(
        (
            f"{kind} {'one after another ' if several else ''}in SDXF",
            lambda v, kind=kind, several=several: sdxf.encode(sdxf.Chunk(1, kind, v, several)),
            sdxf.SdxfError,
            wrong,
        )
        for kind, several, wrong in _WRONG_IN_SDXF
    ),
    (
        "a float of four octets in SDXF",
        lambda v: sdxf.encode(sdxf.Chunk(1, sdxf.FLOAT, v, width=4)),
        sdxf.SdxfError,
        (_BIG, 1e300),
    ),
    (
        "an ID of SDXF",
        lambda v: sdxf.Chunk(v, sdxf.CHAR, "a"),
        sdxf.SdxfError,
        (_BIG, 0, 1 << 16, 1.0, "1", None, True),
    ),
    (
        "a data type of SDXF",
        lambda v: sdxf.Chunk(1, v, 1),
        sdxf.SdxfError,
        (_BIG, 7, -1, 3.0, "1", None, True),
    ),
    (
        "a float's octets in SDXF",
        lambda v: sdxf.Chunk(1, sdxf.FLOAT, 1.0, width=v),
        sdxf.SdxfError,
        (_BIG, 2, 4.0, "4", True),
    ),
    (
        "JSON",
        jsontext.write,
        jsontext.JsonError,
        (_BIG, [_BIG], {1: 1}, _LONE, {_LONE: 1}, 1.5, object()),
    ),
    *(
        (
            f"{name} of XDR",
            lambda v, name=name: xdr.encode(_STRUCT, _STRUCT.types["s"], {**_RIGHT, name: v}),
            xdr.XdrError,
            wrong,
        )
        for name, wrong in _WRONG_IN_XDR.items()
    ),
    *(
        (
            f"{name} of Protocol Buffers",
            functools.partial(_in_proto, name),
            protobuf.ProtoError,
            wrong,
        )
        for name, wrong in _WRONG_IN_PROTO.items()
    ),
)


def test_a_writer_refuses_a_value_that_it_has_no_form_for():
    """And does not write another in its place: a number has low bits that any field of octets takes."""
    assert set(_WRONG_IN_XDR) == set(_RIGHT) and set(_WRONG_IN_PROTO) == set(_FIELDS)
    s = _STRUCT.types["s"]
    assert (
        xdr.decode(_STRUCT, s, xdr.encode(_STRUCT, s, _RIGHT)) == _RIGHT
    )  # the values beside each
    for what, write, error, values in _WRITERS:
        for value in values:
            shown = (
                f"a number of {value.bit_length()} bits"
                if type(value) is int
                else ascii(type(value))
            )
            try:
                octets = write(value)
            except error as exc:
                assert 0 < len(str(exc)) <= MOST, (what, shown, len(str(exc)))
            else:
                raise AssertionError((what, shown, "written as", octets))


def test_what_protocol_buffers_writes_is_read_as_it_was():
    for name, values in _IN_PROTO.items():
        for value in values:
            number = _FIELDS[name].number
            back = protobuf.decode(_POOL, "p.M", _in_proto(name, value)).fields[number]
            assert back == value and type(back) is type(value) or name in "lm", (name, value, back)


if __name__ == "__main__":
    for test in [test for name, test in sorted(globals().items()) if name.startswith("test_")]:
        test()

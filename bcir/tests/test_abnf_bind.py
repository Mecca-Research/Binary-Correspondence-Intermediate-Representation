"""IF-12, ABNF-5 to ABNF-7: typed bindings to ASN.1 values, the `ABNFBindingV1` sidecar, and GSER
(docs/BCIR_INTERFACE_PHASE_ROADMAP.md §3.1).

* **ABNF-5** -- `READ 42 7` becomes `Request {requestId 42, channel 7}`, admitted by IF-3's
  checker; `READ 99999 999` matches the grammar and is refused by the ASN.1 constraints (V_grammar
  holds, V_type does not); an ambiguous match is refused, since its captures would be too.
* **ABNF-6** -- the sidecar compiles once into a descriptor, and the descriptor is what executes;
  a rule bound twice, a mandatory field unbound, a stale grammar digest, an unknown key and a
  conversion the type cannot hold are refused at compile time; a typed sink sees nothing of a
  message that is then refused; the formatting profile writes text its grammar reads back.
* **ABNF-7** -- every IF-3 generated value of every corpus type GSER reaches goes ASN.1 -> GSER ->
  ASN.1 to the same abstract value, and its text is recognized, with one derivation, by the ABNF
  grammar derived from its type; GSER is never a canonical rule; RFC 3641's own examples read.

`tools/testing/faults/abnf-bind.json` breaks each of these.
"""

from __future__ import annotations

import functools
import hashlib
import json
import math
import os
from decimal import Decimal

from bcir.asn1 import admit, gser, schema, tool
from bcir.asn1.admit import same_value
from bcir.asn1.codec import NULL, Asn1Error, Oid
from bcir.asn1.generate import random_value
from bcir.asn1.schema import Contained
from bcir.asn1.values import BitString
from bcir.frontends.abnf import binding as B
from bcir.frontends.abnf import grammar as G
from bcir.frontends.abnf import recognize as RC
from bcir.frontends.asn1 import compile_module
from bcir.frontends.asn1.corpus import compiled_vendored
from bcir.gen.lexer import Status

_THOROUGH = os.environ.get("BCIR_THOROUGH") == "1"

_ASN1 = """R DEFINITIONS AUTOMATIC TAGS ::= BEGIN
Request ::= SEQUENCE { requestId INTEGER (0..65535), channel INTEGER (0..255) }
Command ::= SEQUENCE {
  verb     ENUMERATED { get, put, delete },
  path     IA5String (SIZE (1..64)),
  verbose  BOOLEAN,
  tags     SEQUENCE (SIZE (0..8)) OF IA5String,
  body     OCTET STRING OPTIONAL,
  target   Target }
Target ::= SEQUENCE { host IA5String, port INTEGER (1..65535) DEFAULT 80 }
END
"""

_REQUEST = """\
request    = "READ" SP request-id SP channel CRLF
request-id = 1*5DIGIT
channel    = 1*3DIGIT
"""

_COMMAND = """\
command  = verb SP path [SP flag] *(SP "#" tag) [SP "body=" body] SP "@" target CRLF
verb     = %s"GET" / %s"PUT" / %s"DELETE"
path     = "/" *pchar
pchar    = ALPHA / DIGIT / "/" / "-" / "."
flag     = "-v"
tag      = 1*ALPHA
body     = 1*(ALPHA / DIGIT)
target   = host [":" port]
host     = 1*(ALPHA / DIGIT / "." / "-")
port     = 1*5DIGIT
"""


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def _request_sidecar(**over) -> dict:
    doc = {
        "format": B.FORMAT,
        "grammar": {"sha256": _sha(_REQUEST), "root": "request"},
        "asn1": {"module": "R", "type": "Request"},
        "bind": {
            "requestId": {"rule": "request-id", "as": "integer"},
            "channel": {"rule": "channel", "as": "integer"},
        },
        "emit": [
            {"text": "READ "},
            {"field": "requestId"},
            {"text": " "},
            {"field": "channel"},
            {"text": "\r\n"},
        ],
    }
    doc.update(over)
    return doc


def _command_sidecar() -> dict:
    return {
        "format": B.FORMAT,
        "grammar": {"sha256": _sha(_COMMAND), "root": "command"},
        "asn1": {"type": "Command"},
        "bind": {
            "verb": {
                "rule": "verb",
                "as": "enumerated",
                "values": {"GET": "get", "PUT": "put", "DELETE": "delete"},
            },
            "path": {"rule": "path", "as": "text"},
            "verbose": {"rule": "flag", "as": "present"},
            "tags": {"rule": "tag", "as": "list", "of": {"as": "text"}, "separator": " #"},
            "body": {"rule": "body", "as": "octets"},
            "target": {
                "rule": "target",
                "as": "sequence",
                "bind": {
                    "host": {"rule": "host", "as": "text"},
                    "port": {"rule": "port", "as": "integer"},
                },
                "emit": [{"field": "host"}, {"text": ":"}, {"field": "port"}],
            },
        },
        "emit": [
            {"field": "verb"},
            {"text": " "},
            {"field": "path"},
            {"text": " -v"},
            {"text": " #"},
            {"field": "tags"},
            {"text": " body="},
            {"field": "body"},
            {"text": " @"},
            {"field": "target"},
            {"text": "\r\n"},
        ],
    }


@functools.lru_cache(maxsize=1)
def _module():
    return compile_module(_ASN1)


def _refused(fn, *fragments, error=B.BindingError):
    try:
        fn()
    except error as exc:
        for f in fragments:
            assert f in str(exc), (f, str(exc))
        return exc
    raise AssertionError(f"not refused: {fragments}")


# --- ABNF-5: the worked example ------------------------------------------------------------------


def test_read_42_7_is_a_request_and_read_99999_999_is_refused_by_its_constraints():
    d = B.compile_binding(_request_sidecar(), _REQUEST, _module())
    ok = d.decode(b"READ 42 7\r\n")
    assert ok.accepted and ok.value == {"requestId": 42, "channel": 7}
    assert admit.admits(d.kind, ok.value)
    bad = d.decode(b"READ 99999 999\r\n")
    assert bad.verdict == "type" and bad.status == Status.COMPLETE  # V_grammar held
    assert bad.value == {"requestId": 99999, "channel": 999}
    assert len(bad.detail) == 2 and all(
        "not admitted" in v or "range" in v or "65535" in v or "255" in v for v in bad.detail
    )
    syntax = d.decode(b"READ 123456 1\r\n")
    assert syntax.verdict == "grammar" and syntax.status == Status.SYNTAX and syntax.offset == 10
    # the same value in the worked example's other representations
    assert tool.encode(d.kind, ok.value, "coer").hex() == "002a07"
    assert gser.encode_gser(d.kind, ok.value) == b"{ requestId 42, channel 7 }"
    assert d.encode(ok.value) == b"READ 42 7\r\n"


def test_an_ambiguous_match_is_refused_because_its_captures_would_be():
    text = (
        'request = "READ" SP a SP b CRLF\na = 1*DIGIT [ SP 1*DIGIT ]\nb = [ 1*DIGIT SP ] 1*DIGIT\n'
    )
    sidecar = _request_sidecar(grammar={"sha256": _sha(text), "root": "request"})
    sidecar["bind"] = {
        "requestId": {"rule": "a", "as": "integer"},
        "channel": {"rule": "b", "as": "integer"},
    }
    del sidecar["emit"]
    d = B.compile_binding(sidecar, text, _module())
    out = d.decode(b"READ 1 2 3\r\n")
    assert out.verdict == "ambiguous" and out.status == Status.AMBIGUOUS


def test_every_conversion_nested_scopes_lists_and_the_formatting_profile():
    d = B.compile_binding(_command_sidecar(), _COMMAND, _module())
    msg = b"PUT /a/b-c -v #x #yz body=Q2x @example.org:8080\r\n"
    out = d.decode(msg)
    assert out.accepted, out
    assert out.value == {
        "verb": 1,
        "path": "/a/b-c",
        "verbose": True,
        "tags": ["x", "yz"],
        "body": b"Q2x",
        "target": {"host": "example.org", "port": 8080},
    }
    assert d.encode(out.value) == msg
    short = d.decode(b"GET /x @h\r\n")
    assert short.accepted and short.value == {
        "verb": 0,
        "path": "/x",
        "verbose": False,
        "tags": [],
        "target": {"host": "h"},
    }
    assert d.decode(b"get /x @h\r\n").verdict == "grammar"  # %s: case-sensitive verbs
    assert d.decode(b"GET /x @h:0\r\n").verdict == "type"  # port (1..65535)
    tags = b"GET /x " + b" ".join(b"#t" for _ in range(9)) + b" @h\r\n"
    assert d.decode(tags).verdict == "type"  # SIZE (0..8)


def test_a_scalar_capture_matched_twice_is_refused():
    text = 'request = "READ" 1*(SP request-id) SP "#" channel CRLF\nrequest-id = 1*5DIGIT\nchannel = 1*3DIGIT\n'
    sidecar = _request_sidecar(grammar={"sha256": _sha(text), "root": "request"})
    del sidecar["emit"]
    d = B.compile_binding(sidecar, text, _module())
    assert d.decode(b"READ 1 #2\r\n").accepted
    out = d.decode(b"READ 1 3 #2\r\n")
    assert out.verdict == "capture" and "matched 2 times" in out.detail[0]


def test_a_typed_sink_sees_nothing_of_a_refused_message():
    d = B.compile_binding(_request_sidecar(), _REQUEST, _module())
    seen = []
    out = d.decode_into(b"READ 42 7\r\n", lambda path, value: seen.append((path, value)))
    assert out.accepted and seen == [(("requestId",), 42), (("channel",), 7)]
    seen.clear()
    out = d.decode_into(b"READ 99999 7\r\n", lambda path, value: seen.append((path, value)))
    assert out.verdict == "type" and seen == []


def test_the_formatting_profile_is_held_to_its_grammar():
    d = B.compile_binding(_request_sidecar(), _REQUEST, _module())
    _refused(lambda: d.encode({"requestId": 70000, "channel": 1}), "not a value of its type")
    broken = _request_sidecar(
        emit=[
            {"text": "READ"},
            {"field": "requestId"},
            {"text": " "},
            {"field": "channel"},
            {"text": "\r\n"},
        ]
    )
    db = B.compile_binding(broken, _REQUEST, _module())
    _refused(lambda: db.encode({"requestId": 1, "channel": 2}), "does not read back")


# --- ABNF-6: the sidecar compiles once, and its refusals ----------------------------------------


def test_the_sidecar_compiles_into_a_descriptor_with_its_digest():
    sidecar = _request_sidecar()
    d1 = B.compile_binding(json.dumps(sidecar), _REQUEST, _module())
    d2 = B.compile_binding(sidecar, _REQUEST, _module().module)
    assert d1.digest == d2.digest and len(d1.digest) == 64
    assert [f.name for f in d1.fields] == ["requestId", "channel"]
    reordered = json.loads(json.dumps(sidecar, sort_keys=True))
    assert B.compile_binding(reordered, _REQUEST, _module()).digest == d1.digest
    changed = _request_sidecar()
    changed["bind"]["channel"]["rule"] = "request-id"
    changed["bind"]["requestId"]["rule"] = "channel"
    assert B.compile_binding(changed, _REQUEST, _module()).digest != d1.digest


def test_each_compile_time_refusal_is_named():
    m = _module()
    cases = [
        (dict(_request_sidecar(), format="bcir.abnf.binding/2"), "is not bcir.abnf.binding/1"),
        (dict(_request_sidecar(), extra=1), "unknown key 'extra'"),
        (
            _request_sidecar(grammar={"sha256": "0" * 64, "root": "request"}),
            "not the one the binding pins",
        ),
        (_request_sidecar(asn1={"type": "Nope"}), "has no type 'Nope'"),
        (_request_sidecar(asn1={"module": "Q", "type": "Request"}), "names module 'Q'"),
    ]
    twice = _request_sidecar()
    twice["bind"]["channel"]["rule"] = "request-id"
    cases.append((twice, "rule request-id is bound twice"))
    unbound = _request_sidecar()
    del unbound["bind"]["channel"]
    del unbound["emit"]
    cases.append((unbound, "mandatory component 'channel' of Request is unbound"))
    unreachable = _request_sidecar()
    unreachable["bind"]["channel"]["rule"] = "DQUOTE"
    cases.append((unreachable, "not reachable"))
    wrong = _request_sidecar()
    wrong["bind"]["channel"]["as"] = "text"
    cases.append((wrong, "`text` cannot hold"))
    unknown_conv = _request_sidecar()
    unknown_conv["bind"]["channel"]["as"] = "float"
    cases.append((unknown_conv, "no conversion 'float'"))
    no_comp = _request_sidecar()
    no_comp["bind"]["nope"] = {"rule": "channel", "as": "integer"}
    cases.append((no_comp, "has no component 'nope'"))
    bad_emit = _request_sidecar(emit=[{"field": "nope"}])
    cases.append((bad_emit, "no bound field 'nope'"))
    for sidecar, fragment in cases:
        _refused(lambda s=sidecar: B.compile_binding(s, _REQUEST, m), fragment)
    _refused(lambda: B.compile_binding("{not json", _REQUEST, m), "not JSON")
    cmd = _command_sidecar()
    cmd["bind"]["verb"]["values"] = {"GET": "get", "get": "put"}
    cmd["bind"]["verb"]["case"] = "insensitive"
    _refused(lambda: B.compile_binding(cmd, _COMMAND, m), "two texts of the table are one")
    cmd = _command_sidecar()
    cmd["bind"]["path"]["as"] = "integer"  # an IA5String
    _refused(lambda: B.compile_binding(cmd, _COMMAND, m), "`integer` cannot hold")
    cmd = _command_sidecar()
    cmd["bind"]["verb"]["values"] = {"GET": "fetch"}
    _refused(lambda: B.compile_binding(cmd, _COMMAND, m), "'fetch' is not an identifier")


# --- ABNF-7: GSER ------------------------------------------------------------------------------


@functools.lru_cache(maxsize=1)
def _corpus() -> tuple:
    return tuple(
        (key, name, lowered.module.types[name])
        for key, lowered in sorted(compiled_vendored().items())
        for name in sorted(lowered.module.types)
    )


def _has_open_type(kind, seen=None) -> bool:
    seen = set() if seen is None else seen
    kind = schema.resolve(kind)
    if id(kind) in seen:
        return False
    seen.add(id(kind))
    if isinstance(kind, schema.OpenType):
        return True
    inner = [c.type for c in getattr(kind, "components", ()) or ()]
    inner += [a.type for a in getattr(kind, "alternatives", ()) or ()]
    if hasattr(kind, "element"):
        inner.append(kind.element)
    return any(_has_open_type(k, seen) for k in inner)


def _gser_case(kind, value):
    """'ok', or the refusal GSER names for this value."""
    try:
        text = gser.encode_gser(kind, value)
    except Asn1Error as exc:
        return f"refused: {exc}"
    back = gser.decode_gser(text, kind)
    assert admit.same_value(kind, back, value), (text, back, value)
    assert gser.encode_gser(kind, back) == text  # one spelling
    return text


def test_rfc_3641s_own_spellings_read():
    m = compile_module(
        """G DEFINITIONS AUTOMATIC TAGS ::= BEGIN
        S ::= SEQUENCE { b BOOLEAN, i INTEGER, r REAL, o OCTET STRING, bits BIT STRING,
                         oid OBJECT IDENTIFIER, s UTF8String, n NULL,
                         e ENUMERATED { red, green }, l SEQUENCE OF INTEGER,
                         c CHOICE { x INTEGER, y BOOLEAN } }
        END"""
    ).module
    kind = m.types["S"]
    text = (
        b"{ b TRUE, i -12, r 1.5E-1, o '0A1B'H, bits '0101'B, oid 1.2.840.113549, "
        b's "say ""hi""", n NULL, e green, l { 1, 2 }, c y:FALSE }'
    )
    v = gser.decode_gser(text, kind)
    assert v == {
        "b": True,
        "i": -12,
        "r": Decimal("0.15"),
        "o": b"\x0a\x1b",
        "bits": BitString(b"\x50", 4),
        "oid": Oid((1, 2, 840, 113549)),
        "s": 'say "hi"',
        "n": NULL,
        "e": 1,
        "l": [1, 2],
        "c": ("y", False),
    }
    assert gser.encode_gser(kind, v) == text
    # the forms the writer does not use, read all the same
    assert gser.decode_gser(b"'A'H", m.types["S"].components[4].type) == BitString(b"\xa0", 4)
    r = m.types["S"].components[2].type
    assert gser.decode_gser(b"{ mantissa 3, base 2, exponent -1 }", r) == 1.5
    assert gser.decode_gser(b"0.015E1", r) == Decimal("0.15")
    for bad in (b"01", b"-0", b"1.5e1", b"1.5E01", b"inf", b"1_0"):
        try:
            gser.decode_gser(
                bad,
                m.types["S"].components[1].type
                if bad[:1] in b"0-1" and b"E" not in bad and b"e" not in bad
                else r,
            )
        except Asn1Error:
            continue
        raise AssertionError(bad)
    for x in (math.nan, -0.0):
        try:
            gser.encode_gser(r, x)
        except Asn1Error as exc:
            assert "no form" in str(exc)
            continue
        raise AssertionError(x)


def test_gser_carries_every_generated_value_back_and_its_derived_grammar_reads_it():
    corpus = _corpus()
    stride = 1 if _THOROUGH else 7
    seeds = 2 if _THOROUGH else 1
    carried = refused = recognized = unrecognizable = 0
    reasons = set()
    for key, name, kind in corpus[::stride]:
        try:
            grammar = gser.grammar_for(kind)
        except Asn1Error as exc:
            grammar = None
            reasons.add(str(exc).split(":")[0])
        compiled = None
        for seed in range(seeds):
            value = random_value(kind, seed)
            text = _gser_case(kind, value)
            if isinstance(text, str):
                refused += 1
                # GSER refuses only an open type of no type that is told -- where canonical JER, which
                # writes an open type as its contained type too, refuses as well
                assert "table selects none" in text or "no form" in text, (key, name, text)
                try:
                    tool.encode(kind, value, "cjer")
                except Asn1Error:
                    continue
                raise AssertionError(("GSER refused what CJER writes", key, name, text))
            carried += 1
            if grammar is None:
                unrecognizable += 1
                continue
            if compiled is None:
                compiled = RC.Compiled(G.resolve(grammar), "gser-value")
            r = compiled.recognize(text)
            assert r.accepted, (key, name, text[:200], r)
            # one derivation, unless an open type's rows write alike (the union is not the table)
            assert r.derivations == 1 or _has_open_type(kind), (key, name, text[:200], r)
            recognized += 1
    assert carried > 2 * refused and recognized == carried - unrecognizable, (
        carried,
        refused,
        recognized,
        unrecognizable,
        reasons,
    )
    assert unrecognizable * 4 < carried, (unrecognizable, carried, reasons)


def test_the_grammar_of_an_open_type_has_each_type_that_it_may_be_told():
    """Those of its table's rows, and the one that its own constraint names (X.680 51.6), which a value has where the
    table selects no row. A text of another type is no derivation."""
    types = compile_module("""M DEFINITIONS AUTOMATIC TAGS ::= BEGIN
K ::= CLASS { &id INTEGER UNIQUE, &T }
S K ::= {{&id 1, &T BOOLEAN} | {&id 2, &T IA5String}, ...}
A ::= K.&T (Pair)
B ::= SEQUENCE { id K.&id ({S}), v K.&T ({S}{@id}) (Pair) }
D ::= SEQUENCE { id K.&id ({S}), v K.&T ({S}{@id}) }
E ::= SEQUENCE OF K.&T (E)
Pair ::= SEQUENCE { x INTEGER, y NULL OPTIONAL }
END""").module.types
    pair = Contained({"x": 5})
    for name, value in (
        ("A", pair), ("B", {"id": 9, "v": pair}), ("B", {"id": 1, "v": Contained(True)}),
        ("B", {"id": 2, "v": Contained("ab")}), ("D", {"id": 1, "v": Contained(True)}),
        ("E", [Contained([]), Contained([Contained([])])]),
    ):  # fmt: skip
        text = gser.encode_gser(types[name], value)
        grammar = RC.Compiled(G.resolve(gser.grammar_for(types[name])), "gser-value")
        read = grammar.recognize(text)
        assert read.accepted and read.derivations == 1, (name, text, read)
        for other in (b"7", b"{ y NULL }", b"{ id 9, v 7 }", b"{ id 9, v { y NULL } }", b"{ 7 }"):
            assert not grammar.recognize(other).accepted, (name, other)
    # what nothing tells is never written, so that no text is one of it
    grammar = RC.Compiled(G.resolve(gser.grammar_for(types["D"])), "gser-value")
    assert not grammar.recognize(b"{ id 9, v { x 5 } }").accepted


def test_gser_is_never_a_canonical_rule():
    from bcir.asn1 import realization, selection

    assert gser.CANONICAL is False
    assert "gser" not in tool.RULE_NAMES  # nothing the transcoder offers as a rule
    assert "gser" not in realization.GENERATED_RULES  # nothing a generated codec realizes
    assert all("gser" not in c.name.lower() for c in selection.ALL_CANDIDATES)  # nor selection


def test_gser_writes_one_spelling_reals_exactly_and_defaults_left_out():
    m = _module().module
    target = m.types["Target"]
    assert gser.encode_gser(target, {"host": "h", "port": 80}) == b'{ host "h" }'
    assert gser.encode_gser(target, {"host": "h", "port": 81}) == b'{ host "h", port 81 }'
    real = compile_module("Z DEFINITIONS ::= BEGIN R ::= REAL END").module.types["R"]
    for x in (
        5e-324,
        2.2250738585072014e-308,
        1.7976931348623157e308,
        0.1 + 0.2,
        1e23,
        -123.456,
        2.0**-1074 * 3,
    ):
        text = gser.encode_gser(real, x)  # a base-2 value: RFC 3641 3.19's SequenceValue
        assert gser.decode_gser(text, real) == x, (x, text)
        assert b", base 2, " in text and b"E" not in text
    assert gser.encode_gser(real, 0.375) == b"{ mantissa 3, base 2, exponent -3 }"
    for written, value in (("1.5E-1", "0.15"), ("1.2E2", "120"), ("-7E-400", "-7E-400")):
        text = gser.encode_gser(real, Decimal(value))  # "realnumber: positive base 10 REAL value"
        assert text == written.encode() and same_value(real, gser.decode_gser(text, real), Decimal(value))  # fmt: skip
    ten = gser.decode_gser(b"{ mantissa 15, base 10, exponent -2 }", real)
    assert type(ten) is Decimal and same_value(real, ten, Decimal("0.15"))
    assert not same_value(real, 0.5, Decimal("0.5"))  # X.680 21.5: the base is part of the value
    for bad in (b"{ mantissa 0, base 2, exponent 1 }", b"{ mantissa 1, base 2, exponent 5000 }"):
        try:
            gser.decode_gser(bad, real)
        except Asn1Error:
            continue
        raise AssertionError(bad)
    octets = m.types["Command"].components[4].type
    for bad in (b"'0a'H", b"'0A'h", b"'0A1'H", b"'0A'"):
        try:
            gser.decode_gser(bad, octets)
        except Asn1Error:
            continue
        raise AssertionError(bad)


def test_the_gser_decoder_is_total_and_refuses_by_name():
    kind = _module().module.types["Command"]
    good = gser.encode_gser(kind, random_value(kind, 3))
    import random

    rng = random.Random(3641)
    for _ in range(300 if _THOROUGH else 80):
        b = bytearray(good)
        for _ in range(rng.randint(1, 3)):
            k = rng.randrange(len(b))
            b[k] = rng.choice(b"{},\" ':ABx0123456789-")
        try:
            v = gser.decode_gser(bytes(b), kind)
        except Asn1Error:
            continue
        gser.encode_gser(kind, v)
    for bad, fragment in (
        (b"{ verb get }", "lacks its mandatory component"),
        (b"{ nope 1 }", "has no component 'nope'"),
        (b'{ path "x", verb get }', "out of definition order"),
        (b"{ verb get, verb put }", "appears twice"),
    ):
        try:
            gser.decode_gser(bad, kind)
        except Asn1Error as exc:
            assert fragment in str(exc), (bad, str(exc))
            continue
        raise AssertionError(bad)

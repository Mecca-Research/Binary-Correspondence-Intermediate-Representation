"""A reader's work is in proportion to its message (law L3: a bound lives where the resource commits).

A message comes from someone else, and a reader whose work grows with the square of its length can be kept busy for hours by a
message that a line carries in a second. Each row of `_READERS` is a message of so many parts that made one reader or writer
here do that once: a list searched through for each new item, a text cut again after each part, a scan to the end of the text
from each of its lines. Sixteen times the parts are to cost about sixteen times the work, and the test asks for less than
sixty-four; the square is two hundred and fifty-six. The time is the processor's, and the best of three.
"""

from __future__ import annotations

import json
import time

from bcir.asn1 import jer
from bcir.asn1.codec import Asn1Error
from bcir.asn1.values import decode_oid, encode_oid
from bcir.contract import document
from bcir.formats import cddl, protobuf, xdr
from bcir.frontends.abnf import recognize as abnf
from bcir.frontends.asn1 import Asn1SemanticError, compile_module
from bcir.frontends.csn1 import notation as csn1
from bcir.net import http
from bcir.pkix import pem
from bcir.cms import enveloped, signed
from bcir.cms.signed import CmsError
from bcir.crypto.policy import ALGORITHMS
from bcir.crypto.provider import Provider
from bcir.smime import mime
from bcir.tests.test_abnf_qualify import _framer

_RECORD = compile_module(
    "M DEFINITIONS ::= BEGIN R ::= SEQUENCE { a INTEGER, ... } END", "m"
).types["R"]


_ARC = 1 << 127  # nineteen octets each


def _refused(kind, read, *words):
    """`read` as something that refuses, with those words."""

    def refuses(message):
        try:
            read(message)
        except kind as exc:
            assert all(word in str(exc) for word in words), str(exc)[:200]
        else:
            raise AssertionError(f"read, and not refused as {words}")

    return refuses


def _each(form: str, between: str = ""):
    """`form` for each of n parts, where `#` is its number."""
    return lambda n: between.join(form.replace("#", str(k)) for k in range(n))


_HEAD = b"GET / HTTP/1.1\r\nhost: x\r\na: %s\r\n\r\n"
_CHUNKED = b"POST / HTTP/1.1\r\nhost: x\r\ntransfer-encoding: chunked\r\n\r\n5\r\nhello\r\n0\r\na: %s\r\n\r\n"
_PROTO = 'syntax = "proto2"; message M { %s }'
_ESCAPES = r"\x41\101\n\u0041"


def _request(message):
    (read,) = http.Reader("request").feed(message)
    return read


def _framed(message):
    frame = _framer().frame(message, role="request")
    assert frame.complete, frame
    return frame


def _of_proto(text):
    return protobuf.Pool().add("x.proto", text)


def _of_an_enumeration(n: int):
    """An array of each item of an enumeration of n."""
    schema = xdr.parse(f"enum e {{ {_each('a# = #', ', ')(n)} }}; typedef e a<>;")
    return schema, schema.types["a"], [f"a{k}" for k in range(n)]


def _packed(n: int):
    """The message of a packed field that has each number of a closed enumeration of n."""
    pool = _of_proto(
        _PROTO % f"enum E {{ {_each('A# = #;')(n)} }} repeated E a = 1 [packed = true];"
    )
    value = protobuf.Value(pool.message("M"))
    value.fields[1] = list(range(n))
    return pool, "M", protobuf.encode(pool, value)


def _of_a_contract(item: dict, values: list):
    """A contract whose one type is a list of `item`, that type, and `values` as JSON has them."""
    types = {"A": {"kind": "list", "max": len(values), "item": item}}
    contract = document.read_contract(
        json.dumps(
            {
                "format": "bcir-contract",
                "version": 0,
                "name": "a",
                "revision": 1,
                "root": "A",
                "types": types,
            }
        )
    )
    return contract, contract.types["A"], values


def _of_rules(form: str):
    """An ABNF grammar of n rules, each `form` of the next one, and of one that is a letter."""
    return lambda n: (
        "".join(f"r{k} = {form.replace('#', str(k + 1))}\r\n" for k in range(n)) + f'r{n} = "x"\r\n'
    )


def _abnf(text):
    return abnf.compile_grammar(text, "r0")


_PARTS = b"Content-Type: multipart/mixed; boundary=b\r\n\r\n"


def _tlv(tag: int, *parts: bytes) -> bytes:
    body = b"".join(parts)
    size = len(body).to_bytes(4, "big").lstrip(b"\0")
    return bytes((tag, len(body)) if len(body) < 128 else (tag, 0x80 | len(size), *size)) + body


def _cms(kind: int, *data: bytes) -> bytes:
    """A ContentInfo of id-data's arc and `kind`, which holds a SEQUENCE of these parts."""
    arc = bytes.fromhex("2a864886f70d0107") + bytes((kind,))
    return _tlv(0x30, _tlv(6, arc), _tlv(0xA0, _tlv(0x30, *data)))


class _Names(Provider):
    """A backend that names every algorithm, and has none: nothing is asked of it here."""

    def algorithms(self):
        return frozenset(ALGORITHMS)


def _envelope(names: list) -> bytes:
    """An EnvelopedData for the holder of each of the keys: one KEKRecipientInfo each."""
    wrap, cbc = (
        bytes.fromhex("300b0609608648016503040105"),
        bytes.fromhex("06096086480165030401 02"),
    )
    infos = [
        _tlv(0xA2, b"\2\1\4", _tlv(0x30, _tlv(4, name)), wrap, _tlv(4, bytes(24))) for name in names
    ]
    cipher = _tlv(0x30, cbc, _tlv(4, bytes(16)))
    data = _tlv(6, bytes.fromhex("2a864886f70d010701"))
    content = _tlv(0x30, data, cipher, _tlv(0x80, bytes(16)))
    return _cms(3, b"\2\1\2", _tlv(0x31, *infos), content)


def _signed_with_attributes(n: int) -> bytes:
    data, sha512 = _tlv(6, bytes.fromhex("2a864886f70d010701")), "300b0609608648016503040203"
    told = [_tlv(0x30, _tlv(6, bytes.fromhex("2a864886f70d010903")), _tlv(0x31, data))]
    told.append(_tlv(0x30, _tlv(6, bytes.fromhex("2a864886f70d010904")), _tlv(0x31, _tlv(4, b"x"))))
    told += [_tlv(0x30, _tlv(6, bytes((42, 129, k))), _tlv(0x31, b"\5\0")) for k in range(n % 128)]
    told += [
        _tlv(0x30, _tlv(6, bytes((42, 130 + (k >> 7), k & 127))), _tlv(0x31, b"\5\0"))
        for k in range(n - n % 128)
    ]
    name = _tlv(0x30, _tlv(0x31, _tlv(0x30, b"\6\3\x55\4\3", _tlv(12, b"a"))))
    algorithm = bytes.fromhex(sha512)
    signer = _tlv(
        0x30,
        b"\2\1\1",
        _tlv(0x30, name, b"\2\1\7"),
        algorithm,
        _tlv(0xA0, *sorted(told)),
        bytes.fromhex("300506032b6570"),
        _tlv(4, bytes(64)),
    )
    return _cms(2, b"\2\1\1", _tlv(0x31, algorithm), _tlv(0x30, data), _tlv(0x31, signer))


#: (what the message is, the parts of the small one, the message of n parts, what reads it)
_READERS = (
    (
        "JSON whose last member is there twice",
        1000,
        lambda n: ('{"a": 1, ' + _each('"b#": 0', ", ")(n) + f', "b{n - 1}": 0}}').encode(),
        _refused(
            Asn1Error,
            lambda m: jer.decode_jer(m, _RECORD, rules=jer.JerRules.BASIC),
            "more than once",
        ),
    ),
    (
        "a class whose last field is there twice",
        250,
        lambda n: (
            f"M DEFINITIONS ::= BEGIN C ::= CLASS {{ {_each('&T#', ', ')(n)}, &T{n - 1} }} END"
        ),
        _refused(Asn1SemanticError, lambda m: compile_module(m, "m"), "two fields"),
    ),
    (
        "a Content-Type of many parameters",
        1600,
        lambda n: "text/plain" + _each("; a#=b")(n),
        mime.parse_content_type,
    ),
    (
        "a header field folded onto many lines",
        500,
        lambda n: b"Subject: x\r\n" + (b" " + b"y" * 60 + b"\r\n") * n + b"\r\n",
        mime.parse,
    ),
    ("an XDR enumeration", 400, lambda n: f"enum e {{ {_each('a# = #', ', ')(n)} }};", xdr.parse),
    ("an XDR structure", 400, lambda n: f"struct s {{ {_each('int a#;')(n)} }};", xdr.parse),
    (
        "an XDR union",
        400,
        lambda n: f"union u switch (int d) {{ {_each('case #: int a#;')(n)} }};",
        xdr.parse,
    ),
    (
        "an XDR union whose last arm's name is there twice",
        400,
        lambda n: (
            f"union u switch (int d) {{ {_each('case #: int a#;')(n)} default: int a{n - 1}; }};"
        ),
        _refused(xdr.XdrError, xdr.parse, "twice"),
    ),
    (
        "a chain of XDR typedefs, and unions whose discriminants are at its end",
        100,
        lambda n: (
            "typedef int a0; "
            + "".join(f"typedef a{k} a{k + 1}; " for k in range(n))
            + _each(f"union u# switch (a{n} d) {{ case 0: void; }}; ")(n)
        ),
        xdr.parse,
    ),
    # a reader that takes a part of a number for the number begins a type anew behind each digit
    ("a CDDL choice in an array", 250, lambda n: f"a = [* ({_each('#', ' / ')(n)})]", cddl.parse),
    (
        "a CDDL map of many entries",
        100,
        lambda n: f"a = {{{_each('b#: int', ', ')(n)}}}",
        cddl.parse,
    ),
    (
        "a PEM text of many blocks",
        400,
        lambda n: "-----BEGIN X-----\nQUFB\n-----END X-----\n" * n,
        pem.blocks,
    ),
    # one value, whose rule `*field-content` the RFC's own grammar derives in very many ways
    ("an HTTP header value of one word", 500, lambda n: _HEAD % (b"y" * n), _request),
    ("an HTTP header value of digits and commas", 250, lambda n: _HEAD % (b"1," * n), _request),
    ("the value of a field behind the chunks", 500, lambda n: _CHUNKED % (b"y" * n), _framed),
    (
        "a string of many escapes in a .proto file",
        4000,
        lambda n: _PROTO % f'optional string a = 1 [default = "{_ESCAPES * n}"];',
        _of_proto,
    ),
    (
        "a CSN.1 description of many bits, each far from the next",
        1000,
        lambda n: f"< a > ::= {('0' + ' ' * 200) * n};",
        csn1.parse,
    ),
    (
        "a CSN.1 name that many blanks divide",
        100,
        lambda n: f"< a > ::= <a b : bit (3)> <c : bit (val({' ' * n}a{' ' * n}b))>;",
        csn1.parse,
    ),
    (
        "XDR values of a wide enumeration",
        150,
        _of_an_enumeration,
        lambda given: xdr.decode(*given[:2], xdr.encode(*given)),
    ),
    (
        "Protocol Buffers' values of a wide closed enumeration",
        150,
        _packed,
        lambda given: protobuf.decode(*given),
    ),
    ("ABNF rules, each above the one that it is", 400, _of_rules("r#"), _abnf),
    ("ABNF rules, each above the one that it can do without", 100, _of_rules("[r#]"), _abnf),
    (
        "an ABNF rule of parts that can all be left out",
        200,
        lambda n: f'r0 = {_each("[a]", " ")(n)}\r\na = "x"\r\n',
        _abnf,
    ),
    (
        "a contract's types, each above the one that it has",
        300,
        lambda n: json.dumps(
            {
                "format": "bcir-contract",
                "version": 0,
                "name": "a.b",
                "revision": 1,
                "root": "A0",
                "types": {
                    **{
                        f"A{k}": {"kind": "list", "min": 1, "max": 2, "item": {"ref": f"A{k + 1}"}}
                        for k in range(n)
                    },
                    f"A{n}": {"kind": "boolean"},
                },
            }
        ),
        document.read_contract,
    ),
    (
        "a contract's values of a wide enumeration",
        400,
        lambda n: _of_a_contract(
            {"kind": "enum", "items": [{"name": f"i{k}", "number": k} for k in range(n)]},
            [f"i{k}" for k in range(n)],
        ),
        lambda given: document.from_json(*given),
    ),
    (
        "a contract's values of a wide choice",
        300,
        lambda n: _of_a_contract(
            {
                "kind": "choice",
                "alternatives": [
                    {"id": k + 1, "name": f"i{k}", "type": {"kind": "boolean"}} for k in range(n)
                ],
            },
            [{f"i{k}": True} for k in range(n)],
        ),
        lambda given: document.from_json(*given),
    ),
    (
        "an entity of many parts",
        250,
        lambda n: _PARTS + b"--b\r\n\r\none\ntwo\n\r\n" * n + b"--b--\r\n",
        mime.parse,
    ),
    (
        "a part of many lines that end in LF alone",
        1500,
        lambda n: _PARTS + b"--b\r\n\r\n" + b"-\n" * n + b"--b--\r\n",
        mime.parse,
    ),
    ("a field of many addresses", 250, lambda n: "a (c) <a@b>, " * n, mime.mailboxes),
    ("comments in one another", 1500, lambda n: "(" * n + ")" * n + "a@b", mime.mailboxes),
    ("a quoted name of many escapes", 1500, lambda n: '"' + '\\"' * n + '" <a@b>', mime.mailboxes),
    (
        "an envelope for many recipients who are others",
        40,
        lambda n: _envelope([bytes((k >> 8, k & 255)) for k in range(n)]),
        _refused(
            CmsError,
            lambda m: enveloped.open_message(m, enveloped.Kek(b"k", b""), [_Names()]),
            "recipient",
        ),
    ),
    ("a signer with many attributes", 40, _signed_with_attributes, signed.read_signed),
    ("an object identifier of many arcs", 5000, lambda n: (2, *range(_ARC, _ARC + n)), encode_oid),
    ("its octets", 4000, lambda n: encode_oid((2, *range(n))), decode_oid),
)


def _clock(processor=time.process_time):
    """`processor`, where it is seen to go in steps of less than a tenth of a millisecond, and else the time of day.
    Windows counts a process's time in steps of 15.6 ms, whatever `time.get_clock_info` says of it: a short message is
    read in none of them, and a long one in one."""
    for _ in range(3):  # a step may be long once, where the machine did other work
        began = now = processor()
        while now == began:
            now = processor()
        if now - began < 1e-4:
            return processor
    return time.perf_counter


def _cost(clock, read, message) -> float:
    """The least time of three readings of `message`."""
    best = float("inf")
    for _ in range(3):
        began = clock()
        read(message)
        best = min(best, clock() - began)
    return best


def test_sixteen_times_the_parts_are_not_the_square_of_the_work():
    clock, over = _clock(), []
    for what, parts, make, read in _READERS:
        small, large = make(parts), make(16 * parts)
        for _ in range(3):  # a machine that does other work may say more once, and not three times
            ratio = _cost(clock, read, large) / max(_cost(clock, read, small), 1e-5)
            if ratio < 64:
                break
        else:
            over.append(f"{what}: {ratio:.0f} times the work")
    assert not over, over


def test_a_clock_that_goes_in_long_steps_measures_nothing_here():
    coarse, fine = (lambda: time.perf_counter() // 0.015625 * 0.015625), time.perf_counter
    assert _clock(coarse) is time.perf_counter and _clock(lambda: fine()) is not time.perf_counter


def test_each_message_is_read_as_it_was():
    """The readers answer as they should where they are measured: what is right is read, with all of its parts."""
    media, parameters = mime.parse_content_type("text/plain" + _each("; a#=b")(300))
    assert media == "text/plain" and parameters == {f"a{k}": "b" for k in range(300)}
    folded = mime.parse(b"Subject: x\r\n" + b" y\r\n\tz\r\n" * 300 + b"\r\nbody")
    assert folded.fields == [("Subject", "x" + " y z" * 300)] and folded.body == b"body"
    assert len(xdr.parse(f"enum e {{ {_each('a# = #', ', ')(300)} }};").types["e"].items) == 300
    assert decode_oid(encode_oid((2, *range(300)))) == (2, *range(300))
    for value in (b"y" * 8000, b"1," * 3000 + b"1", b"y z" * 2000):
        assert _request(_HEAD % value).headers[-1][1] == value
    assert _framed(_CHUNKED % (b"y" * 8000)).content == b"hello"
    entity = mime.parse(_PARTS + b"--b\r\n\r\none\ntwo\n\r\n" * 300 + b"--b--\r\n")
    assert [part.body for part in mime.parts(entity)] == [b"one\r\ntwo\r\n"] * 300
    assert mime.mailboxes("a (c) <a@b>, " * 300) == ["a@b"] * 300
    assert mime.mailboxes("(" * 3000 + ")" * 3000 + '"' + '\\"' * 3000 + '" <a@b>') == ["a@b"]
    assert len(signed.read_signed(_signed_with_attributes(300)).signers[0].attributes) == 302
    pool = _of_proto(_PROTO % f'optional string a = 1 [default = "{_ESCAPES * 300}"];')
    assert pool.message("M").fields[1].default == "AA\nA" * 300
    schema, kind, items = _of_an_enumeration(300)
    assert xdr.decode(schema, kind, xdr.encode(schema, kind, items)) == items
    assert protobuf.decode(*_packed(300)).fields[1] == list(range(300))


if __name__ == "__main__":
    test_each_message_is_read_as_it_was()
    test_sixteen_times_the_parts_are_not_the_square_of_the_work()

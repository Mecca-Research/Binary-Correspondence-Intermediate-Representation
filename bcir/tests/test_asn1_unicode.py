"""UC-8a. Installed-wheel witnesses for the Unicode record transfer syntax."""

import copy
from pathlib import Path

from bcir.asn1 import Asn1Error, unicode_record as der
from bcir.asn1.codec import Strictness
from bcir.asn1.length import decode_length
from bcir.asn1.values import BitString

DIRECTORY = Path(der.__file__).parent
FIXTURE = DIRECTORY / "unicode-latin.der"
DIGEST = "988c90e7e5e01fd62d0a2e12b916b81aef26c70d006027aed9fb3955e6e5fda7"


def _reject(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except Asn1Error:
        return
    raise AssertionError(f"{fn.__name__} accepted invalid Unicode records")


def compiled():
    from bcir.frontends.asn1 import compile_module

    path = DIRECTORY / "BCIR-Unicode.asn1"
    return compile_module(path.read_text(encoding="utf-8"), path.name).module


def indefinite(raw):
    _, start = decode_length(raw, 1)
    return b"\x30\x80" + raw[start:] + b"\x00\x00"


def test_unicode_record_contract():
    original = FIXTURE.read_bytes()
    values = der.load_records(FIXTURE, records_sha256=DIGEST)
    assert [v["codePoint"] for v in values] == list(range(256))
    assert values[0]["aliases"][0]["name"] == "NULL"
    assert values[0xBC]["numeric"] == {"num": 1, "den": 4}
    assert values[0xDF]["idna"]["mapping"] == [115, 115]
    assert der.encode_records(values) == original
    foreign = indefinite(original)
    _reject(der.decode_records, foreign)
    decoded = der.decode_records(foreign, strictness=Strictness.BER)
    assert decoded == values and der.encode_records(decoded) == original
    _reject(der.load_records, FIXTURE, records_sha256="0" * 64)


def test_unicode_record_schema():
    from bcir.asn1.constraints import effective_size_constraint, effective_value_constraint
    from bcir.asn1.schema import Primitive, Sequence, SequenceOf

    parsed = compiled()
    assert parsed.name == der.MODULE.name
    assert parsed.oid == der.MODULE.oid == (1, 3, 6, 1, 4, 1, 62596, 5)
    assert parsed.types.keys() == der.MODULE.types.keys()
    for name, hand in der.MODULE.types.items():
        other = parsed.types[name]
        assert type(other) is type(hand), name
        if isinstance(hand, Sequence):

            def shape(kind, module):
                names = {id(v): k for k, v in module.types.items()}
                return [
                    (c.name, names[id(c.type)], c.tag, c.explicit, c.optional, c.has_default)
                    for c in kind.components
                ]

            assert shape(hand, der.MODULE) == shape(other, parsed), name
            assert len({c.tag for c in hand.components}) == len(hand.components)
            continue
        if isinstance(hand, Primitive):
            assert (hand.universal, hand.enumeration) == (other.universal, other.enumeration), name
        if isinstance(hand, SequenceOf):
            assert parsed.types[hand.element.name] is other.element
        for bounds in (effective_size_constraint, effective_value_constraint):
            assert bounds(hand.constraint) == bounds(other.constraint), name
    raw = FIXTURE.read_bytes()
    assert parsed.encode(der.ROOT, der.decode_records(raw)) == raw


def test_unicode_record_refusals():
    raw = FIXTURE.read_bytes()
    values = der.decode_records(raw)
    single = der.encode_records(values[:1])
    for i in range(len(single)):
        _reject(der.decode_records, single[:i])
    for bad in (raw + b"\x00", b"\x30\x00", b"\x00" * (der.MAX_BYTES + 1)):
        _reject(der.decode_records, bad)
    _reject(der.decode_records, indefinite(single), strictness="BER")
    # A sender that holds no record to its schema's enumerations: the reader has to.
    sender = copy.deepcopy(der.MODULE)
    for kind in sender.types.values():
        if getattr(kind, "enumeration", None):
            kind.enum_extensible = True
    for changed in (
        {"codePoint": 0xD800},
        {"codePoint": 0x110000},
        {"ccc": 256},
        {"generalCategory": 27},
        {"block": 346},
        {"script": 174},
        {"numeric": {"num": 0, "den": 0}},
        {"numeric": {"num": 2, "den": 4}},
        {"decomposition": [1]},
        {"decomposition": [1] * 19, "decompositionType": 0},
        {"decompositionType": 1},
        {"confusableClass": 1},
        {"properties": BitString(b"\x00")},
        {"idna": {"status": 2}},
        {"idna": {"status": len(der.IDNA)}},
        {"name": "a" * 257},
        {"aliases": values[0]["aliases"] * 2},
        {"simpleCase": {"lower": 0, "upper": 0, "title": 0xDFFF}},
    ):
        bad = [values[0] | changed]
        _reject(der.encode_records, bad)
        _reject(der.decode_records, sender.encode(der.ROOT, bad))
    for bad in ([], values[:2][::-1], [values[0]] * 2, [values[0]] * (der.MAX_RECORDS + 1)):
        _reject(der.encode_records, bad)
    _reject(der.encode_records, [values[0] | {"unknown": 1}])
    _reject(der.encode_records, [values[0] | {"ccc": True}])


def shard_fixture():
    # The smallest third table. These synthetic scalars test storage only.
    prototype = der.decode_records(FIXTURE.read_bytes())[0]
    rows = [prototype | {"codePoint": cp} for cp in range(8193)]
    return rows, der.encode_shards(iter(rows))


def test_unicode_shard_contract():
    rows, raw = shard_fixture()
    _reject(der.encode_catalog, rows)
    _reject(der.encode_shards, rows[:-1])
    _reject(der.encode_shards, rows[:-1] + [rows[-2]])
    assert der.decode_shards(raw) == rows
    _reject(der.decode_catalog, raw, paged=True)
    _reject(der.decode_catalog, raw, paged=False)
    _reject(der.decode_shards, FIXTURE.read_bytes())
    _reject(der.decode_shards, indefinite(raw))
    _reject(der.load_records, FIXTURE, records_sha256=DIGEST, paged=True, sharded=True)

    envelope = der.MODULE.decode(der.SHARDS, raw)
    directory = der.MODULE.decode(der.MANIFEST, envelope["manifest"])
    assert [s["count"] for s in directory["shards"]] == [4096, 4096, 1]

    def malformed(manifest):
        return der.MODULE.encode(der.SHARDS, envelope | {"manifest": manifest})

    _reject(der.decode_shards, malformed(bytes(der.MAX_MANIFEST_BYTES + 1)))
    for count in (2, 17):
        bad = directory | {"shards": directory["shards"][:1] * count}
        _reject(der.decode_shards, malformed(der.MODULE.encode(der.MANIFEST, bad)))


if __name__ == "__main__":
    test_unicode_record_contract()
    test_unicode_record_schema()
    test_unicode_record_refusals()
    test_unicode_shard_contract()

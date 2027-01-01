"""IF-11: the contract registry and the native BCIR JSON contract/value frontend, with its ASN.1/JER
bridge (`bcir/contract/`; docs/BCIR_INTERFACE_PHASE_ROADMAP.md IF-11, UDSI-0 and UDSI-1).

* **SI-04, generated interface** -- the native frontend reads a contract and a value **without
  the ASN.1 frontend** (a fresh interpreter loads no `bcir.asn1` or `bcir.frontends.asn1`
  module); the contract equals its ASN.1-authored equivalent, written by hand and read back
  through the bridge; digests are deterministic and move with every bound; the generated C
  binding (cgen over the bridged types) encodes octet for octet what the DER provider encodes.
* **SI-01, representability** -- random contracts and values through every admitted provider
  (BCIR JSON, DER, canonical JER, UPER, COER, XDR, Protocol Buffers): each gives the value back;
  what a provider cannot map is refused whole, by name, never encoded in part.
* **SI-02, bounds and refusal** -- out-of-bound values refused before any octet is written, by
  path; mutated octets end in a value or a `ContractError` on every provider; the documents'
  refusals (duplicate or unknown members, fractions, non-canonical integers and base64, a value
  bound to another contract's digest).
* **The registry** -- compatibility as value-set inclusion: over random pairs, a compatible
  writer's random values the reader admits, and every incompatibility comes with a witness the
  writer admits and the reader refuses; `evolve` under its policies; name and revision
  collisions.
* **SI-05, service traces** -- random call sequences (retries, unknown methods, malformed
  requests, failing and misbehaving handlers) answered alike directly and through a serialized
  loopback, on every provider.

`tools/testing/faults/contract.json` breaks each of these.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import tempfile

from bcir.contract import asn1_bridge, cbind, document, providers, registry, service
from bcir.contract import model as M
from bcir.toolchain import host_c_compiler

_THOROUGH = os.environ.get("BCIR_THOROUGH") == "1"
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_CC = host_c_compiler()

COUNTER = {
    "format": "bcir-contract", "version": 0, "name": "example.counter", "revision": 1, "root": "Counter",
    "types": {
        "Counter": {"kind": "record", "fields": [
            {"id": 1, "name": "n", "type": {"kind": "integer", "min": "0", "max": "18446744073709551615"}},
            {"id": 2, "name": "delta", "type": {"kind": "integer", "min": "-1000", "max": "1000"}},
            {"id": 3, "name": "tags", "type": {"kind": "list", "item": {"ref": "Tag"}, "max": 4}},
            {"id": 4, "name": "c", "type": {"kind": "choice", "alternatives": [
                {"id": 1, "name": "a", "type": {"kind": "boolean"}},
                {"id": 7, "name": "b", "type": {"kind": "bytes", "max": 8}},
                {"id": 8, "name": "notes", "type": {"kind": "list", "item": {"ref": "Note"}, "min": 1, "max": 3}}]}},
            {"id": 5, "name": "note", "optional": True, "type": {"ref": "Note"}},
            {"id": 9, "name": "kid", "optional": True, "type": {"ref": "Counter"}}]},
        "Tag": {"kind": "enum", "items": [{"name": "x", "number": 3}, {"name": "y", "number": 7}]},
        "Note": {"kind": "text", "max": 8},
    },
    "methods": [{"id": 1, "name": "bump", "request": {"ref": "Counter"}, "response": {"ref": "Counter"}}],
}  # fmt: skip

#: The same contract, authored in ASN.1 by hand: the bridge must read it back equal (SI-04).
COUNTER_ASN1 = """Example-Counter DEFINITIONS AUTOMATIC TAGS ::= BEGIN
Counter ::= SEQUENCE {
  n [1] INTEGER (0..18446744073709551615),
  delta [2] INTEGER (-1000..1000),
  tags [3] SEQUENCE (SIZE (0..4)) OF Tag,
  c [4] CHOICE { a [1] BOOLEAN, b [7] OCTET STRING (SIZE (0..8)), notes [8] SEQUENCE (SIZE (1..3)) OF Note },
  note [5] Note OPTIONAL,
  kid [9] Counter OPTIONAL
}
Tag ::= ENUMERATED { x(3), y(7) }
Note ::= UTF8String (SIZE (0..8))
END
"""

VALUE = {"n": 2**64 - 1, "delta": -5, "tags": ["x", "y"], "c": ("notes", ["h\u00e9", "\u6c34"]), "note": "abc",
         "kid": {"n": 1, "delta": 0, "tags": [], "c": ("a", True)}}  # fmt: skip


def _counter() -> M.Contract:
    return document.read_contract(json.dumps(COUNTER))


def _refused(fn, *fragments, error=M.ContractError):
    try:
        fn()
    except error as exc:
        for f in fragments:
            assert f in str(exc), (f, str(exc))
        return exc
    raise AssertionError(f"not refused: {fragments}")


# --- SI-04 ---------------------------------------------------------------------------------------


def test_si04_the_native_frontend_needs_no_asn1_module():
    code = (
        "import json, sys\n"
        "from bcir.contract import document\n"
        f"c = document.read_contract({json.dumps(json.dumps(COUNTER))})\n"
        "v = document.read_value(c, document.write_value(c, {'n': 1, 'delta': 2, 'tags': [], 'c': ('a', False)}))\n"
        "print(sorted(m for m in sys.modules if m.startswith(('bcir.asn1', 'bcir.frontends.asn1'))))\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=_ROOT, timeout=120,
                          env={**os.environ, "PYTHONPATH": _ROOT})  # fmt: skip
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "[]", done.stdout


def test_si04_the_contract_is_its_asn1_authored_equivalent():
    from bcir.frontends.asn1 import compile_module

    c = _counter()
    authored = asn1_bridge.from_asn1(compile_module(COUNTER_ASN1).types, c.name, c.revision, c.root)
    assert authored.types == c.types
    # the bridge both ways, and what a contract cannot say refused by name
    assert (
        asn1_bridge.from_asn1(asn1_bridge.compile_contract(c), c.name, 1, c.root).types == c.types
    )
    for text, fragment in (
        ("A ::= SEQUENCE { n INTEGER (0..1) }", "no ID"),
        ("A ::= SEQUENCE { n [1] INTEGER }", "unbounded INTEGER"),
        ("A ::= SEQUENCE { n [1] INTEGER (0..9) DEFAULT 3 }", "DEFAULT"),
        ("A ::= SEQUENCE { n [1] INTEGER (0..9), ... }", "extension marker"),
        ("A ::= SEQUENCE { s [1] OCTET STRING }", "unbounded size"),
        ("A ::= SEQUENCE { r [1] REAL }", "no contract form"),
        # of more than its members one by one, or of one by more than its ends
        (
            "A ::= SEQUENCE { b [1] BOOLEAN OPTIONAL } (WITH COMPONENTS {b PRESENT})",
            "A: (WITH COMPONE",
        ),
        (
            "A ::= SEQUENCE { l [1] B (WITH COMPONENTS {b PRESENT}) }\nB ::= SEQUENCE { b [1] BOOLEAN OPTIONAL }",
            "A.l: (WITH COMPONENTS {b PRESENT}) has no contract form",
        ),
        (
            "A ::= SEQUENCE { b [1] BOOLEAN OPTIONAL, a [2] A (WITH COMPONENTS {..., b PRESENT}) OPTIONAL }",
            "A.a: (WITH COMPONENTS {..., b PRESENT}) has no contract form",
        ),
        (
            "A ::= CHOICE { b [1] BOOLEAN, c [2] BOOLEAN } (b : TRUE)",
            "A: (b : TRUE) has no contract form",
        ),
        (
            "A ::= SEQUENCE { l [1] SEQUENCE (WITH COMPONENT (1..5)) OF INTEGER (0..9) }",
            "A.l: (WITH COMPONENT (1..5)) has no contract form",
        ),
        ('A ::= SEQUENCE { s [1] UTF8String (FROM ("a".."z")) }', 'A.s: (FROM ("a".."z")) has no'),
        ("A ::= SEQUENCE { n [1] INTEGER (0..9, ...) }", "A.n: (0..9, ...) has no contract form"),
        ("A ::= SEQUENCE { n [1] INTEGER (1 | 5) }", "A.n: (1 | 5) has no contract form"),
        ("A ::= SEQUENCE { n [1] INTEGER (0..MAX) }", "unbounded INTEGER"),
        ("A ::= SEQUENCE { b [1] BOOLEAN (TRUE) }", "A.b: (TRUE) has no contract form"),
        ("A ::= SEQUENCE { e [1] ENUMERATED { x, y } (y) }", "A.e: (1) has no contract form"),
        (
            "A ::= SEQUENCE { o [1] OCTET STRING (CONTAINING BOOLEAN) }",
            "A.o: a contents constraint has no contract form",
        ),
        (
            "K ::= CLASS { &id INTEGER (0..9) }\nA ::= SEQUENCE { n [1] K.&id ({{&id 5}}) }",
            "A.n: a table constraint has no contract form",
        ),
    ):
        types = compile_module(f"T DEFINITIONS AUTOMATIC TAGS ::= BEGIN\n{text}\nEND\n").types
        _refused(lambda t=types: asn1_bridge.from_asn1(t, "t", 1, "A"), fragment)
    ends = compile_module(
        "T DEFINITIONS AUTOMATIC TAGS ::= BEGIN\nA ::= SEQUENCE { n [1] INTEGER (0<..<9), o [2] OCTET STRING (SIZE (5)),"
        "\n  m [3] INTEGER (0..99) (10..20) (MIN..15), s [4] UTF8String (SIZE (0..9)) (SIZE (MIN..4 ^ 1..8)) }\nEND"
    ).types
    read = asn1_bridge.from_asn1(ends, "t", 1, "A").types["A"].fields
    assert [f.type for f in read] == [M.Int(1, 8), M.Bytes(5, 5), M.Int(10, 15), M.Text(1, 4)]
    # a size put on a list that is still being built, whose own name says another, and one under a tag there
    ring = compile_module(
        "T DEFINITIONS AUTOMATIC TAGS ::= BEGIN\nL ::= SEQUENCE (SIZE (0..9)) OF A\n"
        "A ::= SEQUENCE { l [1] L (SIZE (1..3)) OPTIONAL, m [2] M OPTIONAL }\nM ::= [9] L (SIZE (2..5))\nEND"
    ).types
    read = asn1_bridge.from_asn1(ring, "t", 1, "A").types
    sizes = [(kind.min, kind.max) for kind in (read["L"], *(f.type for f in read["A"].fields))]
    assert sizes == [(0, 9), (1, 3), (2, 5)], read


def test_si04_digests_are_deterministic_and_move_with_every_bound():
    c = _counter()
    shuffled = dict(reversed(list(COUNTER.items())))
    shuffled["types"] = dict(reversed(list(COUNTER["types"].items())))
    respelled = json.dumps(shuffled, indent=3)
    assert M.contract_digest(document.read_contract(respelled)) == M.contract_digest(c)
    assert document.contract_text(
        document.read_contract(document.contract_text(c))
    ) == document.contract_text(c)
    for path, new in (
        (("types", "Note", "max"), 9),
        (("types", "Tag", "items", 0, "number"), 4),
        (("revision",), 2),
    ):
        changed = json.loads(json.dumps(COUNTER))
        node = changed
        for k in path[:-1]:
            node = node[k]
        node[path[-1]] = new
        assert M.contract_digest(document.read_contract(json.dumps(changed))) != M.contract_digest(
            c
        ), path
    # the three identities stay apart: one value, one value digest, a wire digest per provider
    vd = M.value_digest(c, c.root_type(), VALUE)
    wires = {p.name: M.wire_digest(p.encode(c, VALUE)) for p in providers.all_providers()}
    assert len(set(wires.values())) == len(wires) and vd not in wires.values()


def test_si04_the_generated_c_binding_encodes_what_the_der_provider_encodes():
    if _CC is None:
        return
    c = _counter()
    rng = random.Random(1101)
    values = [VALUE] + [
        _random_value(c, c.root_type(), rng) for _ in range(30 if _THOROUGH else 12)
    ]
    out = cbind.c_binding(c, ("der",), prefix="bc_")
    decls, cname = cbind.c_values(c, values, prefix="bc_")
    refs = ", ".join(f"&bc_value{i}" for i in range(len(values)))
    main = f"""#include <stdio.h>
#include "{out.header_name}"
{decls}
static const bc_{cname} *const V[] = {{{refs}}};
int main(void) {{
  static uint8_t buf[1 << 16];
  for (size_t i = 0; i < sizeof V / sizeof V[0]; i++) {{
    size_t len = 0;
    if (bc_der_encode_{cname}(V[i], buf, sizeof buf, &len)) {{ puts("ERR"); continue; }}
    for (size_t k = 0; k < len; k++) printf("%02x", buf[k]);
    puts("");
  }}
  return 0;
}}
"""
    runtime = os.path.join(_ROOT, "runtime", "c")
    with tempfile.TemporaryDirectory() as tmp:
        for name, body in (
            (out.header_name, out.header),
            ("codec.c", out.source),
            ("main.c", main),
        ):
            with open(os.path.join(tmp, name), "w", encoding="utf-8", newline="\n") as fh:
                fh.write(body)
        exe = os.path.join(tmp, "binding")
        built = subprocess.run(
            [_CC, "-std=c11", "-O1", "-Wall", "-Werror", "-I", tmp, "-I", runtime, os.path.join(tmp, "main.c"),
             os.path.join(tmp, "codec.c"), *(os.path.join(runtime, n) for n in out.links), "-o", exe],
            capture_output=True, text=True, timeout=600,
        )  # fmt: skip
        assert built.returncode == 0, built.stderr[-3000:]
        lines = subprocess.run([exe], capture_output=True, text=True, timeout=120).stdout.split()
    der = providers.Asn1("der")
    assert lines == [der.encode(c, v).hex() for v in values]


# --- random contracts and values ---------------------------------------------------------------------


def _random_type(rng: random.Random, names: list, depth: int):
    roll = rng.random()
    if depth > 2 or roll < 0.45:
        kind = rng.choice(
            ["int", "int64", "bool", "bytes", "text", "enum", "ref"]
            if names
            else ["int", "bool", "bytes", "text", "enum"]
        )
        if kind == "int":
            lo = rng.randint(-1000, 1000)
            return M.Int(lo, lo + rng.randint(0, 5000))
        if kind == "int64":
            return M.Int(0, 2**64 - 1) if rng.random() < 0.5 else M.Int(-(2**63), 2**63 - 1)
        if kind == "bool":
            return M.Bool()
        if kind in ("bytes", "text"):
            hi = rng.randint(0, 12)
            lo = rng.randint(0, hi)
            return M.Bytes(lo, hi) if kind == "bytes" else M.Text(lo, hi)
        if kind == "enum":
            nums = rng.sample(range(-5, 50), rng.randint(1, 4))
            return M.Enum(tuple((f"e{k}", n) for k, n in enumerate(nums)))
        return M.Ref(rng.choice(names))
    if roll < 0.65:
        hi = rng.randint(0, 4)
        return M.List(_random_type(rng, names, depth + 1), rng.randint(0, hi), hi)
    if roll < 0.85:
        ids = rng.sample(range(1, 40), rng.randint(1, 4))
        return M.Record(
            tuple(
                M.Field(i, f"f{i}", _random_type(rng, names, depth + 1), rng.random() < 0.3)
                for i in ids
            )
        )
    ids = rng.sample(range(1, 40), rng.randint(1, 3))
    return M.Choice(tuple(M.Field(i, f"a{i}", _random_type(rng, names, depth + 1)) for i in ids))


def _random_contract(rng: random.Random) -> M.Contract:
    while True:
        types = {}
        names = []
        for k in range(rng.randint(1, 3)):
            name = f"T{k}"
            types[name] = _random_type(rng, list(names), 0)
            names.append(name)
        root = rng.choice(names)
        try:
            return M.validate(M.Contract("random.c", 1, root, types))
        except M.ContractError:
            continue


def _random_value(c: M.Contract, t, rng: random.Random, depth: int = 0):
    r = c.resolve(t)
    if isinstance(r, M.Int):
        return rng.choice([r.lo, r.hi, rng.randint(r.lo, r.hi)])
    if isinstance(r, M.Bool):
        return rng.random() < 0.5
    if isinstance(r, M.Bytes):
        return bytes(rng.randrange(256) for _ in range(rng.randint(r.min, r.max)))
    if isinstance(r, M.Text):
        return "".join(
            rng.choice("az\u00e9\u6c34\U0001f600") for _ in range(rng.randint(r.min, r.max))
        )
    if isinstance(r, M.Enum):
        return rng.choice(r.items)[0]
    if isinstance(r, M.List):
        n = rng.randint(r.min, r.max) if depth < 4 else r.min
        return [_random_value(c, r.item, rng, depth + 1) for _ in range(n)]
    if isinstance(r, M.Record):
        return {f.name: _random_value(c, f.type, rng, depth + 1) for f in r.fields
                if not f.optional or (depth < 3 and rng.random() < 0.5)}  # fmt: skip
    if isinstance(r, M.Choice):
        finite = M._finite_types(c)
        alts = (
            [f for f in r.alternatives if M._finite(f.type, finite)]
            if depth >= 3
            else list(r.alternatives)
        )
        if depth >= 3:
            f = alts[0]
            return (f.name, registry.minimal(c, f.type))
        f = rng.choice(alts)
        return (f.name, _random_value(c, f.type, rng, depth + 1))
    raise AssertionError(r)


# --- SI-01 ------------------------------------------------------------------------------------


def test_si01_every_provider_gives_back_every_value_it_admits():
    rng = random.Random(2011)
    stats = {"encoded": 0, "unsupported": 0}
    for _ in range(60 if _THOROUGH else 25):
        c = _random_contract(rng)
        for p in providers.all_providers():
            try:
                p.ledger(c)
            except providers.Unsupported:
                stats["unsupported"] += 1
                _refused(
                    lambda p=p, c=c: p.encode(c, registry.minimal(c, c.root_type())),
                    error=providers.Unsupported,
                )
                continue
            for _ in range(4):
                v = _random_value(c, c.root_type(), rng)
                assert p.decode(c, p.encode(c, v)) == v, (p.name, c.types, v)
                stats["encoded"] += 1
    assert stats["encoded"] > 300, stats


def test_si01_an_xml_document_is_named_as_its_type_is():
    """X.693 8.3.1, X.680 14.2: the element has the name of the contract's type, for the root and for any other type of
    it, and a document of another name is none of the type's."""
    c, cxer = _counter(), providers.Asn1("cxer")
    value = registry.minimal(c, c.root_type())
    text = cxer.encode(c, value)
    assert text.startswith(b"<Counter>") and text.endswith(b"</Counter>"), text
    note = registry.minimal(c, c.types["Note"])
    assert cxer.encode(c, note, "Note").startswith(b"<Note"), note
    assert cxer.decode(c, cxer.encode(c, note, "Note"), "Note") == note
    other = text.replace(b"Counter>", b"SEQUENCE>")
    _refused(lambda: cxer.decode(c, other), "the document element is <SEQUENCE>, and not <Counter>")


def test_si01_what_a_provider_cannot_map_is_refused_whole():
    def one(field_type, fid=1):
        return M.validate(
            M.Contract("u.c", 1, "R", {"R": M.Record((M.Field(fid, "f", field_type),))})
        )

    cases = (
        (
            providers.Xdr(),
            M.validate(M.Contract("u.c", 1, "R", {"R": M.Record(())})),
            "no empty struct",
        ),
        (providers.Xdr(), one(M.Int(0, 2**64)), "no XDR integer holds the range"),
        (providers.Protobuf(), one(M.Int(-1, 2**64 - 1)), "no 64-bit integer holds the range"),
        (providers.Protobuf(), one(M.Bool(), 19000), "numbers no field 19000"),
        (providers.Protobuf(), one(M.Bool(), 2**29), "numbers no field"),
    )
    for p, c, fragment in cases:
        _refused(lambda p=p, c=c: p.ledger(c), fragment, error=providers.Unsupported)
    # the ledger names exact and validated mappings per path
    led = registry.ledger(_counter(), providers.all_providers())
    assert set(led["asn1-der"].values()) == {"exact"}
    assert led["xdr"]["Note"] == "validated" and led["xdr"]["Counter.n"] == "exact"
    assert led["protobuf"]["Counter.c"] == "validated" and led["protobuf"]["Counter.n"] == "exact"


# --- SI-02 ---------------------------------------------------------------------------------------


def test_si02_bounds_and_refusals():
    c = _counter()
    for bad, fragment in (
        ({**VALUE, "n": 2**64}, "$.n"),
        ({**VALUE, "delta": True}, "$.delta"),
        ({**VALUE, "tags": ["z"]}, "$.tags[0]"),
        ({**VALUE, "note": "x" * 9}, "$.note"),
        ({**VALUE, "c": ("b", b"x" * 9)}, "$.c.b"),
        ({**VALUE, "c": ("notes", [])}, "$.c.notes"),
        ({**VALUE, "extra": 1}, "'extra' is no field"),
        ({k: v for k, v in VALUE.items() if k != "n"}, "required field n"),
        ({**VALUE, "note": "\ud800"}, "surrogate"),
    ):
        for p in providers.all_providers():
            _refused(lambda p=p, b=bad: p.encode(c, b), fragment)
    rng = random.Random(202)
    seen = {"value": 0, "refused": 0}
    for p in providers.all_providers():
        good = p.encode(c, VALUE)
        for _ in range(150 if _THOROUGH else 50):
            raw = bytearray(good)
            for _ in range(rng.randint(1, 3)):
                raw[rng.randrange(len(raw))] = rng.randrange(256)
            try:
                p.decode(c, bytes(raw))
                seen["value"] += 1
            except M.ContractError:
                seen["refused"] += 1
    assert seen["refused"] > 100, seen


def test_si02_the_documents_refuse_what_has_no_one_meaning():
    c = _counter()
    good = json.loads(document.write_value(c, VALUE))
    for doc, fragment in (
        ('{"format": "bcir-contract", "format": "x"}', "twice in one object"),
        (json.dumps({**COUNTER, "extra": 1}), "'extra' is no member"),
        (json.dumps({**COUNTER, "revision": 1.0}), "an integer literal"),
        (
            json.dumps({**COUNTER, "types": {"Note": {"kind": "text", "max": 8, "pattern": "x"}}}),
            "'pattern' is no member",
        ),
        (
            json.dumps(
                {
                    **COUNTER,
                    "types": {"Bad": {"kind": "integer", "min": "05", "max": "9"}},
                    "root": "Bad",
                }
            ),
            "decimal integer string",
        ),
        (json.dumps({**COUNTER, "types": {"Bad": {"kind": "float"}}, "root": "Bad"}), "no kind"),
        (json.dumps({**COUNTER, "root": "Nope"}), "root 'Nope'"),
        (
            json.dumps(
                {
                    **COUNTER,
                    "types": {
                        "A": {
                            "kind": "record",
                            "fields": [{"id": 1, "name": "a", "type": {"ref": "A"}}],
                        }
                    },
                    "root": "A",
                }
            ),
            "no finite value",
        ),
    ):
        _refused(lambda d=doc: document.read_contract(d), fragment)
    for change, fragment in (
        ({"digest": "0" * 64}, "the contract digest differs"),
        ({"revision": 2}, "written for"),
        ({"value": {**good["value"], "n": "-0"}}, "no '-0'"),
        ({"value": {**good["value"], "delta": "+5"}}, "decimal integer string"),
        ({"value": {**good["value"], "c": {"b": "AR=="}}}, "unused bits are not zero"),
        ({"value": {**good["value"], "c": {"a": True, "b": "AA=="}}}, "exactly one member"),
        ({"type": "Nope"}, "no type of the contract"),
    ):
        _refused(lambda ch=change: document.read_value(c, json.dumps({**good, **ch})), fragment)


# --- the registry -------------------------------------------------------------------------------


def _mutate(c: M.Contract, rng: random.Random) -> M.Contract:
    """A neighbour of `c`: one bound moved, one field or item added or removed, one presence flipped."""
    d = json.loads(document.contract_text(c))
    t = d["types"][d["root"]]
    while "ref" in t:
        t = d["types"][t["ref"]]
    for _ in range(rng.randint(1, 2)):
        roll = rng.random()
        if t["kind"] == "integer":
            t[rng.choice(["min", "max"])] = str(
                int(t[rng.choice(["min", "max"])]) + rng.randint(-3, 3)
            )
        elif t["kind"] in ("bytes", "text", "list"):
            t["max"] = max(0, t["max"] + rng.randint(-2, 2))
            t["min"] = min(t["min"], t["max"])
        elif t["kind"] == "enum" and roll < 0.5 and len(t["items"]) > 1:
            t["items"].pop(rng.randrange(len(t["items"])))
        elif t["kind"] == "enum":
            t["items"].append({"name": f"z{rng.randint(0, 99)}", "number": rng.randint(60, 99)})
        elif t["kind"] == "record" and t["fields"] and roll < 0.4:
            f = rng.choice(t["fields"])
            f["optional"] = not f["optional"]
        elif t["kind"] == "record" and t["fields"] and roll < 0.7:
            t["fields"].pop(rng.randrange(len(t["fields"])))
        elif t["kind"] == "record":
            t["fields"].append(
                {
                    "id": 99,
                    "name": "added",
                    "optional": rng.random() < 0.5,
                    "type": {"kind": "boolean"},
                }
            )
        elif t["kind"] == "choice" and len(t["alternatives"]) > 1:
            t["alternatives"].pop(rng.randrange(len(t["alternatives"])))
    try:
        return document.read_contract(json.dumps(d))
    except M.ContractError:
        return c


def test_compatibility_is_value_set_inclusion_with_a_witness():
    rng = random.Random(311)
    verdicts = {True: 0, False: 0}
    for _ in range(150 if _THOROUGH else 60):
        w = _random_contract(rng)
        r = _mutate(w, rng) if rng.random() < 0.8 else w
        v = registry.compatible(w, r)
        verdicts[v.ok] += 1
        if v.ok:
            for _ in range(10):
                x = _random_value(w, w.root_type(), rng)
                M.check(r, r.root_type(), x)  # every writer value is a reader value
        else:
            M.check(w, w.root_type(), v.witness)
            _refused(lambda r=r, v=v: M.check(r, r.root_type(), v.witness))
    assert verdicts[True] > 15 and verdicts[False] > 15, verdicts


def _nested(deep: int, more: dict | None = None, **changed) -> M.Contract:
    """Each record has the one before it twice, so the last stands for 2^deep of the first."""
    twice = {
        f"R{k}": M.Record(tuple(M.Field(i + 1, n, M.Ref(f"R{k - 1}")) for i, n in enumerate("ab")))
        for k in range(1, deep + 1)
    }
    types = {"R0": M.Record((M.Field(1, "x", M.Int(0, 9)),)), **twice, **(more or {}), **changed}
    return M.validate(M.Contract("a.deep", 1, f"R{deep}", types))


def test_a_comparison_makes_a_value_only_to_show_it_and_each_type_once():
    made, minimal = [], registry.minimal
    registry.minimal = lambda *given: made.append(given[1]) or minimal(*given)
    try:
        assert registry.compatible(_nested(40), _nested(40)).ok and not made
        less = M.Record((M.Field(1, "x", M.Int(0, 8)),))
        v = registry.compatible(_nested(12), _nested(12, R0=less))
        assert not v.ok and v.path == "$" + ".a" * 12 + ".x" and len(made) < 80, len(made)
    finally:
        registry.minimal = minimal
    w = _nested(12)
    M.check(w, w.root_type(), v.witness)
    _refused(
        lambda: M.check(_nested(12, R0=less), w.root_type(), v.witness), "not an integer in 0..8"
    )
    assert not registry.compatible(_nested(40), _nested(40, R0=less)).ok


def test_a_witness_is_as_small_as_shows_it_and_none_is_past_the_bound():
    most = registry.MAX_WITNESS
    for kind, one in ((M.Bytes, b"\0"), (M.Text, "a"), (lambda *n: M.List(M.Int(0, 9), *n), [0])):

        def pair(w, r, kind=kind):
            """The verdict on a writer's sizes against a reader's, alone and within a record."""
            alone, within = (
                [M.Contract("a.b", 1, "T", {"T": t(kind(*size))}) for size in (w, r)]
                for t in (lambda t: t, lambda t: M.Record((M.Field(1, "x", t),)))
            )
            alone, within = registry.compatible(*alone), registry.compatible(*within)
            assert not alone.ok and not within.ok and within.path == "$.x"
            assert within.witness == (None if alone.witness is None else {"x": alone.witness})
            return alone.witness

        assert pair((0, M.MAX_SIZE), (0, 100)) == one * 101
        assert pair((200, 500), (0, 100)) == one * 200
        assert pair((3, 500), (5, 500)) == one * 3
        assert pair((0, M.MAX_SIZE), (0, most - 1)) == one * most
        assert pair((0, M.MAX_SIZE), (0, most)) is None
        assert pair((most + 1, most + 9), (most + 2, most + 9)) is None
        c = M.Contract("a.b", 1, "T", {"T": kind(most + 1, most + 1)})
        _refused(lambda c=c: registry.minimal(c, c.root_type()), "characters or items is made")


def test_the_types_with_a_finite_value_are_found_in_any_order():
    """Against the least fixed point by its definition: every type looked at until none is new."""

    def by_definition(c):
        finite: set = set()
        while True:
            new = {n for n, t in c.types.items() if n not in finite and M._finite(t, finite)}
            if not new:
                return finite
            finite |= new

    rng = random.Random(8)

    def draw(deep=0):
        roll = rng.randrange(4 if deep < 3 else 1)
        if roll == 0:
            return M.Ref(rng.choice("ABCDEF")) if rng.random() < 0.8 else M.Bool()
        if roll == 1:
            return M.List(draw(deep + 1), rng.randrange(2), 3)
        parts = [M.Field(i + 1, "abc"[i], draw(deep + 1)) for i in range(rng.randint(1, 3))]
        if roll == 3:
            return M.Choice(tuple(parts))
        return M.Record(
            tuple(
                M.Field(p.id, p.name, p.type, rng.random() < 0.2) for p in parts[rng.randrange(2) :]
            )
        )

    sizes = set()
    for _ in range(3000 if _THOROUGH else 600):
        c = M.Contract("a.b", 1, "A", {n: draw() for n in "ABCDEF"})
        finite = M._finite_types(c)
        assert finite == by_definition(c), c.types
        sizes.add(len(finite))
    assert sizes == set(range(7)), sizes


def test_the_registry_admits_revisions_by_policy():
    reg = registry.Registry()
    c1 = _counter()
    d1 = reg.add(c1)
    assert reg.by_digest(d1) is c1 and reg.add(c1) == d1
    clash = json.loads(json.dumps(COUNTER))
    clash["types"]["Note"]["max"] = 9
    _refused(
        lambda: reg.add(document.read_contract(json.dumps(clash))), "taken by another contract"
    )

    def revision(n, mutate):
        d = json.loads(json.dumps(COUNTER))
        d["revision"] = n
        mutate(d)
        return document.read_contract(json.dumps(d))

    def add_optional(d):
        d["types"]["Counter"]["fields"].append(
            {"id": 20, "name": "extra", "optional": True, "type": {"kind": "boolean"}}
        )

    def add_required(d):
        d["types"]["Counter"]["fields"].append(
            {"id": 21, "name": "must", "type": {"kind": "boolean"}}
        )

    def widen(d):
        d["types"]["Note"]["max"] = 16

    def both(*fs):
        return lambda d: [f(d) for f in fs]

    reg.evolve(revision(2, add_optional), "backward")
    _refused(
        lambda: reg.evolve(revision(3, both(add_optional, add_required)), "backward"),
        "requires and the writer never sends",
    )
    reg.evolve(revision(3, both(add_optional, widen)), "backward")
    _refused(lambda: reg.evolve(revision(4, add_optional), "full"), "breaks full compatibility")
    _refused(lambda: reg.evolve(revision(5, both(add_optional, widen)), "sideways"), "policy")


# --- SI-05 ---------------------------------------------------------------------------------------


def _handlers():
    def bump(req):
        if req["delta"] == 999:
            raise RuntimeError("the handler fails")
        if req["delta"] == 998:
            return {"n": -1}  # a response its type refuses
        out = dict(req)
        out["n"] = min(req["n"] + 1, 2**64 - 1)
        return out

    return {"bump": bump}


def test_si05_direct_and_loopback_answer_alike_on_every_provider():
    c = _counter()
    rng = random.Random(505)
    for p in providers.all_providers():
        direct = service.Service(c, _handlers())
        loop = service.Loopback(service.Service(c, _handlers()), p)
        seqs = list(range(1, 30))
        statuses = set()
        # one call per status first, on fresh sequence numbers; then a random sequence with retries
        base = {"n": 1, "delta": 0, "tags": [], "c": ("a", True)}
        for k, (method, req, raw) in enumerate((
            ("bump", base, None), ("nope", base, None), ("bump", {"n": -1}, b"\xff\xfe garbage"),
            ("bump", {**base, "delta": 999}, None), ("bump", {**base, "delta": 998}, None),
        )):  # fmt: skip
            a = direct.call(1000 + k, method, req)
            b = loop.call(1000 + k, method, req if raw is None else None, raw_body=raw)
            assert a == b, (p.name, method, a, b)
            statuses.add(a[0])
        for _ in range(60 if _THOROUGH else 30):
            seq = rng.choice(seqs)  # repeats are retries
            roll = rng.random()
            req = _random_value(c, c.root_type(), rng)
            if roll < 0.1:
                req["delta"] = 999
            elif roll < 0.2:
                req["delta"] = 998
            if roll < 0.3 and roll >= 0.2:
                a = direct.call(seq, "nope", req)
                b = loop.call(seq, "nope", req)
            elif roll < 0.4 and roll >= 0.3:
                a = direct.call(seq, "bump", {"n": -1})
                b = loop.call(seq, "bump", None, raw_body=b"\xff\xfe garbage")
            else:
                a = direct.call(seq, "bump", req)
                b = loop.call(seq, "bump", req)
            assert a == b, (p.name, seq, a, b)
            statuses.add(a[0])
        assert statuses == set(service.STATUSES), (p.name, statuses)

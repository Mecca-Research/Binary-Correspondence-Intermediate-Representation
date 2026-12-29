"""J4 part 2 — the commuting projection between the `bcir.asn1.*` dialect and JER.

§7.1 of the JSON roadmap sets this phase's gate, and it names two *different* laws:

    MLIR -> JER -> MLIR   is the identity on the dialect
    JER -> MLIR -> JER    is byte-identical under the canonical profile

**The asymmetry is deliberate and is the thing most likely to be got wrong.** Canonical
JER defines exactly one octet string per abstract value, so a byte claim is meaningful
there and a failure points at an octet. MLIR textual assembly defines no such thing —
`mlir-opt` may reprint attributes in another order and stay correct, and the fixture
corpus is hand-aligned into columns — so a byte claim about MLIR text would be a
statement about a *formatter*, and would fail for reasons unrelated to whether the
projection is right. What must survive that direction is the dialect: the operations,
their symbols, their attributes and their nesting.

The corpus is `mlir/test/passes/verify_asn1.mlir` — the real law fixtures, including the
NEGATIVE ones. That is on purpose: a projection is not a filter, and a module that R24
rejects must round-trip exactly as faithfully as one it accepts. Testing only the legal
modules would hide precisely the case where a lossy projection is dangerous, because a
module that loses an attribute on the way through could come back *legal*.
"""

from __future__ import annotations

import dataclasses
import json
import os
import random
import re

from bcir.asn1.dialect import (
    ATTRIBUTES,
    KEYWORDS,
    MODULE_TYPE,
    PROJECTION_VERSION,
    DialectComponent,
    DialectModule,
    DialectOperation,
    DialectType,
    emit_mlir,
    jer_to_module,
    module_to_jer,
    module_to_value,
    parse_mlir,
    value_to_module,
)
from bcir.asn1.jer import JerRules, decode_jer, encode_jer
from bcir.asn1.jer_bounded import JerBoundedError, decode_bounded
from bcir.asn1.tags import Asn1Error

_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", ".."))
_FIXTURE = os.path.join(_ROOT, "mlir", "test", "passes", "verify_asn1.mlir")


def _corpus() -> tuple[DialectModule, ...]:
    return parse_mlir(open(_FIXTURE, encoding="utf-8").read())


def test_the_corpus_parses_into_a_nontrivial_set_of_modules():
    """A parser that silently matched nothing would make every law below vacuous.

    This is the guard that keeps the rest of the file honest: every other test iterates
    the corpus, so a regex that stopped matching would turn them all green at once.
    """
    modules = _corpus()
    assert len(modules) >= 20, f"the fixture corpus collapsed to {len(modules)} modules"
    names = {m.name for m in modules}
    assert "BCIR_StreamPack" in names, "the positive StreamPack fixture vanished"
    assert "transcodes" in names, "the transcode fixtures vanished"
    # Every operation kind the dialect has must actually appear, or a whole arm of the
    # CHOICE would go untested by everything below.
    kinds = {o.op for m in modules for o in m.operations}
    assert kinds == {"encode", "decode", "transcode", "projection"}, sorted(kinds)
    # And the type side must carry components, constraints and element references.
    assert any(t.components for m in modules for t in m.types)
    assert any(t.element for m in modules for t in m.types)
    assert any(
        t.constraint_low is not None or t.size_low is not None for m in modules for t in m.types
    )


def test_mlir_to_jer_to_mlir_is_the_identity_on_the_dialect():
    """§7.1's first law, over every fixture module — legal and illegal alike."""
    for module in _corpus():
        assert jer_to_module(module_to_jer(module)) == module, module.name


def test_jer_to_mlir_to_jer_is_byte_identical():
    """§7.1's second law. Bytes, because canonical JER is where bytes are defined."""
    for module in _corpus():
        octets = module_to_jer(module)
        reparsed = parse_mlir(emit_mlir(jer_to_module(octets)))
        assert len(reparsed) == 1, module.name
        assert module_to_jer(reparsed[0]) == octets, module.name


def test_emitting_and_reparsing_mlir_is_the_identity_on_the_dialect():
    """The text rail alone, so a failure above can be localized to a side.

    Without this, a bug in the emitter and a compensating bug in the parser would keep
    both round trips green while the projected JER was wrong.
    """
    for module in _corpus():
        again = parse_mlir(emit_mlir(module))
        assert len(again) == 1 and again[0] == module, module.name


def test_the_projection_is_a_projection_and_not_a_filter():
    """A module R24 REJECTS must round-trip as faithfully as one it accepts.

    This is the case that matters most and is easiest to get wrong. `cer_module` declares
    non-canonical rules and `transcode_identity` transcodes a syntax to itself; both are
    R24 failures. If the projection quietly dropped or normalized what makes them
    illegal, they would come back *legal* — a projection that launders its input is worse
    than one that refuses it, because nothing downstream can tell.
    """
    by_name = {m.name: m for m in _corpus()}
    cer = by_name["cer_module"]
    assert cer.rules == "cer", "the illegal rules value was normalized away"
    assert jer_to_module(module_to_jer(cer)).rules == "cer"

    identity = by_name["transcode_identity"]
    op = identity.operations[0]
    assert op.from_rules == op.to_rules == "der", "the illegal transcode was repaired"
    assert jer_to_module(module_to_jer(identity)).operations[0] == op


def test_every_operation_field_survives_the_round_trip():
    """Field by field, not just record equality, so a dropped attribute is named.

    Record equality already covers this, but it reports "these differ" rather than which
    attribute vanished — and an attribute that silently stops projecting is exactly the
    failure this phase exists to prevent.
    """
    for module in _corpus():
        back = jer_to_module(module_to_jer(module))
        for before, after in zip(module.operations, back.operations, strict=True):
            for slot in (
                "op",
                "name",
                "type",
                "rules",
                "strict_der",
                "strict_canonical",
                "source",
                "from_rules",
                "to_rules",
                "preserve_value",
                "native",
                "additive",
            ):
                assert getattr(before, slot) == getattr(after, slot), (
                    f"{module.name}.{before.name}: {slot} was "
                    f"{getattr(before, slot)!r}, came back {getattr(after, slot)!r}"
                )


def test_an_operation_cannot_carry_another_arms_fields():
    """X.680 §29's CHOICE, doing the job the flat record could not.

    A `SEQUENCE` of optional `native`/`from`/`to`/`rules` fields would let an encode
    travel with a `native` attribute — expressible and meaningless. The CHOICE makes the
    contradiction unrepresentable rather than merely refused, which is the same argument
    J4 part 1 used to keep `BCIR_Asn1Rules` one enum instead of a (family, profile) pair.
    """
    smuggler = DialectOperation(
        op="encode",
        name="e",
        type="T",
        rules="der",
        native="streampack",
        additive=True,
        preserve_value=True,
    )
    module = DialectModule(
        name="M",
        oid=(1, 3, 6, 1, 4, 1, 62596, 99),
        rules="der",
        default_tagging="implicit",
        operations=(smuggler,),
    )
    back = jer_to_module(module_to_jer(module))
    carried = back.operations[0]
    assert carried.op == "encode" and carried.rules == "der"
    # The other arm's fields did not travel: they are not part of what an encode IS.
    assert carried.native is None and not carried.additive and not carried.preserve_value
    # And the JSON itself shows one alternative, keyed by name (X.697 §31.3).
    document = json.loads(module_to_jer(module))
    assert list(document["operations"][0]) == ["encode"], document["operations"][0]


def test_the_canonical_projection_omits_a_flag_that_is_false():
    """BCIR's canonical JER, as X.690 §11.5: a component equal to its DEFAULT is not encoded.

    The flags are DEFAULT FALSE rather than OPTIONAL for exactly this reason — absent and
    `false` are the same fact, and admitting both spellings would give one module two
    canonical forms.
    """
    plain = DialectOperation(op="decode", name="d", type="T", rules="ber")
    strict = DialectOperation(op="decode", name="d", type="T", rules="ber", strict_canonical=True)
    base = dict(
        name="M", oid=(1, 3, 6, 1, 4, 1, 62596, 98), rules="der", default_tagging="implicit"
    )
    quiet = json.loads(module_to_jer(DialectModule(**base, operations=(plain,))))
    loud = json.loads(module_to_jer(DialectModule(**base, operations=(strict,))))
    assert "strictCanonical" not in quiet["operations"][0]["decode"]
    assert loud["operations"][0]["decode"]["strictCanonical"] is True


def test_the_projection_carries_its_version_and_refuses_another():
    """A reader must not infer the shape from which members happen to be present.

    Inferring a version from a shape is how a format acquires two incompatible readings
    of one document; the version is carried so a reader can refuse instead of guess.
    """
    module = _corpus()[0]
    value = module_to_value(module)
    assert value["version"] == PROJECTION_VERSION
    value["version"] = PROJECTION_VERSION + 1
    try:
        value_to_module(value)
    except Asn1Error as error:
        assert "refuses rather than inferring" in str(error)
    else:
        raise AssertionError("a future projection version was silently accepted")


def test_the_projected_document_goes_through_the_bounded_reader():
    """The projection is a trust boundary like any other, so J1's limits apply.

    A dialect module that arrived over a wire is attacker-chosen input. `decode_bounded`
    enforces every §4.3 limit before a value graph exists; this pins that the projected
    schema is readable through it, and that a document exceeding a limit is refused with
    a structured diagnostic rather than parsed.
    """
    from bcir.asn1.jer_bounded import STRICT_LIMITS

    module = _corpus()[0]
    octets = module_to_jer(module)
    assert value_to_module(decode_bounded(octets, MODULE_TYPE)) == module
    # And a ceiling the document exceeds is a refusal, not a parse.
    tight = STRICT_LIMITS.tightened(input_bytes=len(octets) - 1)
    try:
        decode_bounded(octets, MODULE_TYPE, limits=tight)
    except JerBoundedError as error:
        assert error.diagnostic.code.value == "input-too-large"
    else:
        raise AssertionError("the bounded reader ignored its input ceiling")


def test_the_parser_refuses_an_attribute_form_it_cannot_represent():
    """Fail closed. A silently ignored attribute is an attribute that vanishes.

    The parser covers the value forms this dialect uses and nothing wider. That bound is
    what makes it safe to hand-write, and it is only safe if the boundary is a refusal
    rather than a skip — otherwise a module carrying an unsupported attribute would
    project to a *smaller* module than it was given, and round-trip cleanly while doing it.
    """
    text = """
    bcir.asn1.module @Odd attributes {
      oid = array<i64: 1, 3, 6>,
      rules = #bcir.asn1_rules<der>,
      default_tagging = #bcir.asn1_tagging<implicit>
    } {
      bcir.asn1.type @T attributes { kind = "primitive", universal = 2 : i64,
                                     weird = dense<[1, 2]> : tensor<2xi64> } { }
    }
    """
    try:
        parse_mlir(text)
    except Asn1Error as error:
        assert "bcir.asn1.type has no attribute weird" in str(error), str(error)
    else:
        raise AssertionError("an unrepresentable attribute was silently dropped")


_MODULE = (
    "bcir.asn1.module @M attributes { oid = array<i64: 1, 3>, rules = #bcir.asn1_rules<der>, "
    "default_tagging = #bcir.asn1_tagging<explicit> } { %s }"
)
#: What no operation of a module is, and a part of what the reader says of it.
_NO_OPERATION = {
    "bcir.asn1.sign @a { type = @T }": "bcir.asn1.sign is no operation of a module",
    'bcir.asn1.component { name = "a", type = @T }': "is no operation of a module",
    "bcir.asn1.module @N": "bcir.asn1.module is no operation of a module",
    "bcir.gem.plan @a { }": "expected an operation of bcir.asn1",
    "%0 = arith.constant 1 : i32": "expected an operation of bcir.asn1",
    "and more": "expected an operation of bcir.asn1",
    "{ }": "expected an operation of bcir.asn1",
    '"bcir.asn1.encode"() { }': "expected an operation of bcir.asn1",
    "bcir.asn1.encode @a": "expected `{`",
    "bcir.asn1.encode a { }": "expected a symbol",
    "bcir.asn1.encode @a { type = @T }": "bcir.asn1.encode needs the attribute rules",
    "bcir.asn1.encode @a { type = @T, rules = #bcir.asn1_rules<per> }": "a keyword of asn1_rules",
    "bcir.asn1.encode @a { type = @T, rules = #bcir.asn1_rules<> }": "a keyword of asn1_rules",
    "bcir.asn1.encode @a { type = @T, rules = #bcir.asn1_rules<der, ber> }": "expected `>`",
    "bcir.asn1.encode @a { type = @T, rules = #bcir.asn1_tagging<explicit> }": "expected `#bcir.asn1_rules<`",
    "bcir.asn1.encode @a { type = @T, rules = der }": "expected `#bcir.asn1_rules<`",
    "bcir.asn1.encode @a { type = @T, rules = #bcir.asn1_rules <der> }": "expected `#bcir.asn1_rules<`",
    "^bb0: ^bb1:": "expected an operation of bcir.asn1",
    'bcir.asn1.type @T attributes { kind = "a" } { } ^bb1: bcir.asn1.encode @e { type = @T, rules = #bcir.asn1_rules<der> }': (
        "expected an operation of bcir.asn1"
    ),
    "bcir.asn1.encode @a { type = @T, rules = #bcir.asn1_rules<der>, strict_der }": (
        "bcir.asn1.encode has no attribute strict_der"
    ),
    'bcir.asn1.type @T { kind = "choice" } { }': "expected `attributes`",
    'bcir.asn1.type @T attributes { kind = "choice" }': "expected `{`",
    'bcir.asn1.type @T attributes { kind = "choice" } { bcir.asn1.encode @e { } }': (
        "bcir.asn1.encode is no component of a type"
    ),
    'bcir.asn1.type @T attributes { kind = "choice" } { bcir.asn1.type @U { } }': (
        "bcir.asn1.type is no component of a type"
    ),
}
#: What no attributes of a type are.
_NO_ATTRIBUTES = {
    "": "bcir.asn1.type needs the attribute kind",
    "universal = 2 : i64": "bcir.asn1.type needs the attribute kind",
    'kind = "a", kind = "b"': "bcir.asn1.type has kind twice",
    'kind = "a", weird = 1 : i64': "bcir.asn1.type has no attribute weird",
    'kind = "a", rules = #bcir.asn1_rules<der>': "bcir.asn1.type has no attribute rules",
    'kind = "a" universal = 2 : i64': "expected `,`",
    'kind = "a",': "expected the name of an attribute",
    'kind = "a",, element = @T': "expected the name of an attribute",
    '"kind" = "a"': "expected the name of an attribute",
    "kind": "expected `=`",
    "kind = a": "expected a string",
    "kind = 'a'": "expected a string",
    'kind = "a': "expected a string",
    'kind = "a\n"': "expected a string",
    'kind = "\\q"': "expected a string",
    'kind = "\\F"': "expected a string",
    'kind = "\\FF"': "a string that is not UTF-8",
    'kind = "a", universal = "2"': "expected an integer",
    'kind = "a", universal = dense<[1]> : tensor<1xi64>': "expected an integer",
    'kind = "a", universal = 2 : i32': "expected `i64`",
    'kind = "a", universal = 2.5 : i64': "expected `,`",
    'kind = "a", universal = 0x2 : i64': "expected `,`",
    'kind = "a", universal = 9223372036854775808 : i64': "9223372036854775808 is no i64",
    'kind = "a", universal = -9223372036854775809 : i64': "-9223372036854775809 is no i64",
    'kind = "a", element = T': "expected a symbol",
    'kind = "a", element = @': "expected a string",
    'kind = "a", element = @M::@T': "expected `,`",
    'kind = "a", element = @a-b': "expected `,`",
    'kind = "a", element = @0': "expected a string",
    'kind = "a", element = @$a': "expected a string",
    'kind = "a", element = @""': "a symbol without a name",
    'kind = "a",\f universal = 2': "expected the name of an attribute",
    f"{'a' * 5000} = 1": f"bcir.asn1.type has no attribute {'a' * 80}",
    f"universal = {'9' * 5000}": f"{'9' * 80} is no i64",
}
#: What no arcs of a module are.
_NO_ARCS = {
    "array<1, 3>": "expected `i64`",
    "array<i64: >": "expected an integer",
    "array<i64: 1, >": "expected an integer",
    "array<i64 1>": "expected `:`",
    "array<i32: 1>": "expected `i64`",
    "[1, 3]": "expected `array`",
}
#: What a text of modules does not have between them.
_NOT_BETWEEN = {
    "bcir.asn1.type @T attributes { } { }": "bcir.asn1.type outside of a bcir.asn1.module",
    "bcir.asn1.sign": "bcir.asn1.sign outside of a bcir.asn1.module",
    '"bcir.asn1.module"() ({ }) { }': "MLIR's generic form of an operation is not read",
    'other.op { a = "b }': "a string that does not end",
    "bcir.asn1.module": "expected a symbol",
    "bcir.asn1.module @M": "expected `attributes`",
}


def _said(call, *given) -> str:
    try:
        call(*given)
    except Asn1Error as error:
        return str(error)
    return "nothing"


def test_what_the_subset_does_not_have_is_refused_wherever_it_stands():
    """The reader looked for the operations that it knew and passed over all else: a signature, an operation of another
    dialect, a word, an attribute with a name of its own. What came back was a smaller module than the text's."""
    kind = "bcir.asn1.type @T attributes { %s } { }"
    texts = {_MODULE % text: words for text, words in _NO_OPERATION.items()}
    texts |= {_MODULE % (kind % text): words for text, words in _NO_ATTRIBUTES.items()}
    whole = _MODULE % (kind % 'kind = "a"')
    texts |= {f"{whole} {text}": words for text, words in _NOT_BETWEEN.items()}
    texts |= {f"{text} {whole}": words for text, words in _NOT_BETWEEN.items() if " " in text}
    texts |= {whole.replace("array<i64: 1, 3>", text): words for text, words in _NO_ARCS.items()}
    for text, words in texts.items():
        said = _said(parse_mlir, text)
        assert words in said and len(said) < 200, (text[-90:], words, said[:300])
    assert parse_mlir(whole), "and what stands around each of them is read"


def test_a_module_that_does_not_end_is_refused():
    whole = emit_mlir(_corpus()[0]).rstrip()
    assert whole.endswith("}") and parse_mlir(whole)
    begins = whole.index("module") + len("module")
    for at in range(begins, len(whole)):
        assert _said(parse_mlir, whole[:at]) != "nothing", (at, whole[:at][-40:])


def test_what_is_no_part_of_the_dialect_stands_between_the_modules():
    """The file of another dialect's operations that a module is found in: their strings and comments name none."""
    whole = _MODULE % ""
    beside = """
      // bcir.asn1.module @N, in a comment
      func.func @bcir.asn1.type() attributes { a = "bcir.asn1.module", b = "\\"bcir.asn1.type" } { return }
      other.bcir.asn1.module @N   my_bcir.asn1.type   !bcir.asn1.type   "bcir.asn1.type" : i1
    """
    assert parse_mlir(f"{beside}{whole}{beside}// -----{beside}{whole}") == parse_mlir(whole) * 2
    assert parse_mlir(beside) == ()


#: A text as MLIR's lexer takes it, and the value that it stands for: for the string `kind`, the symbol `element` and the
#: number `universal` of a type.
_READ_AS = {
    "kind": {
        '"a"': "a",
        '""': "",
        '"\\n\\t\\"\\\\"': '\n\t"\\',
        '"\\22\\5C\\0A\\5c"': '"\\\n\\',
        '"\\C3\\A9\u00e9"': "\u00e9\u00e9",
        '"// } bcir.asn1.type"': "// } bcir.asn1.type",
    },
    "element": {
        "@T": "T",
        "@_a$b.0": "_a$b.0",
        '@"a-b"': "a-b",
        '@"0"': "0",
        '@"a b"': "a b",
        '@"T"': "T",
    },
    "universal": {
        "2 : i64": 2,
        "2": 2,
        "-1:i64": -1,
        "9223372036854775807 : i64": (1 << 63) - 1,
        "-9223372036854775808 : i64": -1 << 63,
        "0002": 2,
        "-" + "0" * 5000 + "2": -2,
    },
}


def test_an_attribute_is_read_as_mlir_reads_it():
    for name, forms in _READ_AS.items():
        for text, value in forms.items():
            given = f"{name} = {text}" + ("" if name == "kind" else ', kind = "a"')
            for blank in (" ", '\n// a comment, with a } and a " in it\n', "//\r"):
                (module,) = parse_mlir(
                    _MODULE % f"bcir.asn1.type @T attributes {{{blank}{given}{blank}}}{blank}{{}}"
                )
                back = getattr(module.types[0], name)
                assert back == value and type(back) is type(value), (name, text, back)
                assert parse_mlir(emit_mlir(module)) == (module,), (name, text)


def test_the_attributes_are_those_that_the_dialect_declares():
    """`ATTRIBUTES` beside the operations' own arguments, read out of `BCIRAsn1Ops.td`."""
    path = os.path.join(_ROOT, "mlir", "include", "BCIR", "BCIRAsn1Ops.td")
    forms = {
        "SymbolNameAttr": "the operation's own name",
        "StrAttr": "string",
        "I64Attr": "integer",
        "FlatSymbolRefAttr": "symbol",
        "UnitAttr": "unit?",
        "DenseI64ArrayAttr": "array",
        "BCIR_Asn1RulesAttr": "rules",
        "BCIR_Asn1TaggingAttr": "tagging",
    }
    forms |= {f"OptionalAttr<{name}>": f"{form}?" for name, form in forms.items()}
    text = open(path, encoding="utf-8").read()
    operations = re.findall(
        r'BCIR_Op<"asn1\.(\w+)".*?let arguments = \(ins (.*?)\);', text, re.DOTALL
    )
    declared = {
        name: {each: forms[form] for form, each in re.findall(r"([\w<>]+):\$(\w+)", arguments)}
        for name, arguments in operations
    }
    named = {
        name
        for name, attributes in declared.items()
        if attributes.pop("sym_name", None) is not None
    }
    assert declared == ATTRIBUTES
    path = os.path.join(_ROOT, "mlir", "include", "BCIR", "BCIRAttrs.td")
    text = open(path, encoding="utf-8").read()
    for form, name in (("rules", "Asn1Rules"), ("tagging", "Asn1Tagging")):
        (cases,) = re.findall(rf'BCIR_Enum<"{name}".*?\[(.*?)\]>;', text, re.DOTALL)
        assert sorted(re.findall(r', "(\w+)">', cases)) == sorted(KEYWORDS[form]), form
    assert named == set(ATTRIBUTES) - {"component"}  # which has a name of its own, and no symbol


_NAMES = (
    "T",
    "a-b",
    "0",
    "0a",
    "a b",
    '"',
    "\\",
    "\n",
    "\0",
    "\x7f",
    "\u00e9",
    "\U0001f600",
    "// {",
    "} }",
    "@M",
    "::",
)


def _drawn(rng: random.Random) -> DialectModule:
    def text() -> str:
        return "".join(rng.choice(_NAMES) for _ in range(rng.randrange(3)))

    def name() -> str:  # of a symbol
        return text() + rng.choice(_NAMES)

    def number() -> int:
        return rng.choice((0, 2, -1, (1 << 63) - 1, -1 << 63, rng.getrandbits(40)))

    def some(what):
        return what() if rng.random() < 0.5 else None

    def rules() -> str:
        return rng.choice(KEYWORDS["rules"])

    def component() -> DialectComponent:
        mode = some(lambda: rng.choice(("implicit", "explicit")))
        flags = rng.random() < 0.5, rng.random() < 0.5
        return DialectComponent(text(), name(), some(number), mode, *flags, some(text))

    def operation() -> DialectOperation:
        own = {
            "encode": lambda: {"rules": rules(), "source": some(name)},
            "decode": lambda: {
                "rules": rules(),
                "strict_der": rng.random() < 0.5,
                "strict_canonical": rng.random() < 0.5,
            },
            "transcode": lambda: {
                "from_rules": rules(),
                "to_rules": rules(),
                "preserve_value": rng.random() < 0.5,
            },
            "projection": lambda: {"native": text(), "additive": rng.random() < 0.5},
        }
        what = rng.choice(tuple(own))
        return DialectOperation(what, name(), name(), **own[what]())

    def kind() -> DialectType:
        parts = tuple(component() for _ in range(rng.randrange(3)))
        numbers = (some(number) for _ in range(4))
        return DialectType(name(), text(), some(number), some(name), *numbers, parts)

    arcs = tuple(number() for _ in range(rng.randrange(4)))
    kinds, operations = (
        tuple(each() for _ in range(rng.randrange(3))) for each in (kind, operation)
    )
    return DialectModule(
        name(), arcs, rules(), rng.choice(("implicit", "explicit")), kinds, operations
    )


def test_a_module_of_any_names_is_read_as_it_was_written():
    """The corpus has the names of a C program. A symbol may have a blank, a quotation mark or what begins a comment, and
    a DEFAULT any octets: each is written as MLIR's lexer reads it, and both projections give it back."""
    rng = random.Random(24)
    drawn = [_drawn(rng) for _ in range(300)]
    for module in drawn:
        text = emit_mlir(module)
        assert text.isascii() and parse_mlir(text) == (module,), text
        assert jer_to_module(module_to_jer(module)) == module
    assert parse_mlir("\n// -----\n".join(map(emit_mlir, drawn))) == tuple(drawn)


def test_a_string_is_written_in_the_characters_that_print():
    """As MLIR's own printer writes it: a backslash twice, every other octet that does not print by its two digits."""
    module = DialectModule(
        "M", (1, 3), "der", "explicit", (DialectType("T", ' ~\x7f\x1f\\"\n\u00e9'),)
    )
    assert r'kind = " ~\7F\1F\\\"\0A\C3\A9"' in emit_mlir(module)


def test_the_two_rules_of_a_transcoding_keep_their_places():
    """A pair that is read and written the wrong way round is read as it was written."""
    (module,) = parse_mlir(
        _MODULE
        % "bcir.asn1.transcode @t { type = @T, from = #bcir.asn1_rules<ber>, to = #bcir.asn1_rules<der> }"
    )
    (found,) = module.operations
    assert (found.from_rules, found.to_rules) == ("ber", "der")
    assert "from = #bcir.asn1_rules<ber>, to = #bcir.asn1_rules<der>" in emit_mlir(module)
    document = module_to_jer(module)
    assert document.index(b'"from":"ber"') < document.index(b'"to":"der"')


def test_a_region_without_operations_is_a_block():
    """`{ }` is a region without a block, which MLIR's verifier refuses for a module: an empty module has a block's label.
    MLIR's own printer leaves it out, and what it prints is read too."""
    empty = DialectModule("M", (1, 3), "der", "explicit")
    text = emit_mlir(empty)
    assert text.endswith("} {\n^bb0:\n}\n") and parse_mlir(text) == (empty,)
    assert parse_mlir(text.replace("^bb0:", "")) == (empty,)
    kind = 'bcir.asn1.type @T attributes { kind = "choice" } { %s }'
    for label in ("^bb0:", "^0 :", "^a.b-c$ :"):
        texts = (_MODULE % f"{label} {kind % each}" for each in ("", label))
        assert all(parse_mlir(text) == parse_mlir(_MODULE % (kind % "")) for text in texts)


def test_what_has_no_text_is_refused_and_not_written_as_another():
    whole = DialectModule("M", (1, 3), "der", "explicit")
    kind, component = DialectType("T", "choice"), DialectComponent("a", "T")
    encode = DialectOperation("encode", "e", "T", rules="der")
    replace = dataclasses.replace
    records = [
        replace(whole, name="\ud800"),
        replace(whole, name=5),
        replace(whole, name=""),
        replace(whole, oid=(1, 1 << 63)),
        replace(whole, oid=(1, "3")),
        replace(whole, oid=(1, True)),
        replace(whole, rules="der> }, a = #bcir.asn1_rules<der"),
        replace(whole, rules=None),
        replace(whole, default_tagging=""),
        *(
            replace(whole, types=(replace(kind, **{name: value}),))
            for name, value in (
                ("kind", None),
                ("name", None),
                ("universal", 1 << 63),
                ("universal", True),
                ("size_low", "1"),
                ("element", 5),
                ("components", (replace(component, name=None),)),
                ("components", (replace(component, tagging="x y"),)),
                ("components", (replace(component, default_value=b"a"),)),
            )
        ),
        *(
            replace(whole, operations=(replace(encode, **{name: value}),))
            for name, value in (("op", "sign"), ("op", "type"), ("rules", None), ("type", None))
        ),
    ]
    for record in records:
        said = _said(emit_mlir, record)
        assert (
            "has no text as the" in said or "no bcir.asn1 operation" in said or "surrogate" in said
        ), said
    assert parse_mlir(emit_mlir(replace(whole, types=(kind,), operations=(encode,))))


def test_a_brace_inside_a_string_does_not_end_the_attribute_dictionary():
    """The scanner is quote-aware, and this is why.

    `default_value = "}"` is legal — DEFAULT values are rendered as text — and a naive
    brace counter would end the dictionary there and parse the rest of the module as
    something else entirely.
    """
    text = """
    bcir.asn1.module @Braces attributes {
      oid = array<i64: 1, 3, 6>,
      rules = #bcir.asn1_rules<der>,
      default_tagging = #bcir.asn1_tagging<implicit>
    } {
      bcir.asn1.type @S attributes { kind = "sequence" } {
        bcir.asn1.component { name = "a", type = @S, has_default, default_value = "}" }
      }
      bcir.asn1.encode @e { type = @S, rules = #bcir.asn1_rules<der> }
    }
    """
    modules = parse_mlir(text)
    assert len(modules) == 1
    assert modules[0].types[0].components[0].default_value == "}"
    assert [o.name for o in modules[0].operations] == ["e"], (
        "the operation after the brace-carrying string was lost"
    )
    assert jer_to_module(module_to_jer(modules[0])) == modules[0]


def test_the_projection_is_the_same_type_under_another_transfer_syntax():
    """The schema is not where the realization choice lives (roadmap §0).

    One type model, several syntaxes: the same `MODULE_TYPE` that produced the JER above
    encodes under BASIC JER too, and the two decode to the same value. This is what makes
    the projection a *transfer syntax* question rather than a schema question, and it is
    the property J4 part 1's `bcir.asn1.transcode` names on the law rail.
    """
    module = _corpus()[0]
    value = module_to_value(module)
    canonical = encode_jer(MODULE_TYPE, value, rules=JerRules.CANONICAL)
    basic = encode_jer(MODULE_TYPE, value, rules=JerRules.BASIC)
    # Compared as octets and as modules, never as raw ASN.1 values. A decoded SEQUENCE OF
    # is a list where `module_to_value` built a tuple, and an omitted DEFAULT comes back
    # present — both are representation differences in the intermediate form, not
    # differences in the value it denotes. Asserting equality there would be testing
    # Python container identity, and would have to be "fixed" by making the pivot produce
    # whatever the decoder happens to return, which is the tail wagging the dog.
    assert (
        encode_jer(
            MODULE_TYPE,
            decode_jer(canonical, MODULE_TYPE, rules=JerRules.CANONICAL),
            rules=JerRules.CANONICAL,
        )
        == canonical
    )
    assert value_to_module(decode_jer(canonical, MODULE_TYPE, rules=JerRules.CANONICAL)) == module
    assert value_to_module(decode_jer(basic, MODULE_TYPE, rules=JerRules.BASIC)) == module


# --- §6.3: StreamPack over JER ---------------------------------------------------------------


def _packs():
    from bcir.examples import PROGRAMS
    from bcir.gem import hydrate
    from bcir.kbcir import optimize
    from bcir.kbcir.cost import TargetProfile, Theta

    h, theta = TargetProfile.x86_avx512(), Theta.cool()
    for name, build in sorted(PROGRAMS.items()):
        module = build()
        yield name, hydrate(module, optimize(module, h, theta))


def test_a_streampack_survives_the_jer_projection():
    """The same round-trip law the DER and OER projections already hold to."""
    from bcir.asn1.streampack import decode_pack_jer, encode_pack_jer

    count = 0
    for name, pack in _packs():
        assert decode_pack_jer(encode_pack_jer(pack)) == pack, name
        count += 1
    assert count >= 10, f"corpus degenerated to {count} program(s)"


def test_the_native_streampack_bytes_survive_the_jer_round_trip():
    """§6.3, as a test rather than a promise: **additive** means the frozen wire format is
    unchanged by a trip through JSON.

    This is the claim that keeps JER from becoming a second definition of a StreamPack. It
    compares the NATIVE octets, not the JSON — a projection that round-tripped its own
    text while perturbing the artifact would satisfy a weaker test and be useless.
    """
    from bcir.abi.streampack_abi import decode as abi_decode
    from bcir.abi.streampack_abi import encode as abi_encode
    from bcir.asn1.streampack import decode_pack_jer, encode_pack_jer

    for name, pack in _packs():
        native = abi_encode(pack)
        rebuilt = abi_encode(decode_pack_jer(encode_pack_jer(abi_decode(native))))
        assert rebuilt == native, name


def test_the_jer_projection_is_canonical_and_idempotent():
    """One StreamPack, one canonical JER spelling — the property a digest rests on."""
    from bcir.asn1.streampack import decode_pack_jer, encode_pack_jer

    for name, pack in _packs():
        raw = encode_pack_jer(pack)
        assert encode_pack_jer(decode_pack_jer(raw)) == raw, name


def test_jer_is_larger_than_the_binary_projections_and_that_is_recorded():
    """§1's boundary, kept honest by measurement rather than by assertion.

    JER is a build-, control- and load-plane format. The roadmap says so; this checks the
    reason is real, so nobody later proposes it for a hot path on the assumption that the
    cost is small. If this ever fails because JER got *smaller* than DER, that is a
    finding worth having rather than a test to relax.
    """
    from bcir.asn1.streampack import encode_pack, encode_pack_jer, encode_pack_oer

    for name, pack in _packs():
        der, oer, jer = (
            len(encode_pack(pack)),
            len(encode_pack_oer(pack)),
            len(encode_pack_jer(pack)),
        )
        assert jer > der > oer, f"{name}: der={der} oer={oer} jer={jer}"

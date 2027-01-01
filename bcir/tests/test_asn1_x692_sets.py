"""X.692 18.2: each built-in encoding object set gives a type the encodings of its rules, as one and part by part.

The rows are in `asn1_x692_sets`. The types of the differentials are those of `asn1_random_schemas`. What CER writes has
BER's reader for its peer, which shares neither the lengths nor the orders with it."""

from __future__ import annotations

import functools
import os
import random
import re

from bcir.asn1 import tool
from bcir.asn1.codec import Strictness
from bcir.asn1.ecn_builtin import PER
from bcir.asn1.ecn_codec import Codec
from bcir.asn1.ecn_plan import Planner
from bcir.asn1.ecn_spec import constructed, link
from bcir.asn1.generate import Budget, GenerationRefused, random_value
from bcir.asn1.schema import BER, DER, TEXT, Later, Sequence, Set, as_contained, as_octets, finished
from bcir.asn1.tlv import Asn1Error, decode_one, encode_tlv
from bcir.asn1.values import BitString
from bcir.frontends.asn1 import compile_module
from bcir.tests import asn1_x692_sets as rows
from bcir.tests.asn1_random_schemas import versions

#: The rule of BCIR's that each set has the encodings of. CER has none.
_RULES = {
    "PER-BASIC-ALIGNED": "baper",
    "PER-BASIC-UNALIGNED": "buper",
    "PER-CANONICAL-ALIGNED": "aper",
    "PER-CANONICAL-UNALIGNED": "uper",
    "DER": "der",
    "BER": "ber",
}
_SETS = (*_RULES, "CER")
_THOROUGH = os.environ.get("BCIR_THOROUGH") == "1"
_SEEDS = 120 if _THOROUGH else 24
#: Two types without an encoding class (11.2.2) have others in their place, and an open type a DEFAULT less.
_CLASSLESS = (("RELATIVE-OID-IRI", "RELATIVE-OID"), ("OID-IRI", "OBJECT IDENTIFIER"))
#: Objects that say what X.691 says: with one in it, a type is encoded part by part, and no longer as one. Where one of
#: them encodes all that a bit string contains, 25.1.8 has that filled up to an octet, and X.691 11.1.3.2 leaves it as it
#: is: no type of `_cases` has such a string.
_SAME = "flag #BOOLEAN ::= { ENCODING-SPACE } nil #NULL ::= { ENCODING-SPACE } "


def _codec(module, name: str, objects: str, others=()) -> Codec:
    imports = ", ".join(sorted({f"#{name}", *others}))
    body = f"IMPORTS {imports} FROM {module.node.name}; {objects}"
    spec = link(f"Yard ENCODING-DEFINITIONS ::= BEGIN {body} END", (module,))
    return Planner(spec).codec(spec.structure("Yard", f"#{name}"), spec.set("Yard", "Dock"))


def _whole(module, name: str, by: str) -> Codec:
    return _codec(module, name, f"Dock #ENCODINGS ::= {by}")


def _parted(by: str) -> str:
    return f"{_SAME} Dock #ENCODINGS ::= {{ flag | nil }} COMPLETED BY {by}"


def _in_parts(module, name: str, by: str) -> Codec:
    return _codec(module, name, _parted(by))


def _harbour(body: str, tags: str = "AUTOMATIC"):
    return compile_module(f"Harbour DEFINITIONS {tags} TAGS ::= BEGIN {body} END")


def _drawn(notation: str):
    """A module of `asn1_random_schemas`, of types that have an encoding class each."""
    for old, new in _CLASSLESS:
        notation = notation.replace(old, new)
    return compile_module(notation, "drawn")


def _drawn_values(kind, r: random.Random) -> list:
    """A small and a longer value of a type, if it has them, with octets of BER in them."""
    values = []
    for length in (4, 1200):
        budget = Budget(length=length, bits=9 * length, depth=2, items=2)
        try:
            value = random_value(kind, r, budget=budget, octets=None)
        except GenerationRefused:
            continue
        values.append(as_octets(kind, value, TEXT))
    return values


@functools.cache
def _cases() -> tuple:
    """(module, name, type, values) of random types."""
    cases = []
    for seed in range(_SEEDS):
        r = random.Random(seed)
        for notation in versions(r, told=seed % 2 == 0):
            module = _drawn(notation)
            for name in ("T", "R"):
                kind = module.module.types[name]
                cases.append((module, name, kind, _drawn_values(kind, r)))
    return tuple(cases)


def _by_the_rule(kind, value, rule: str) -> bytes | None:
    try:
        return tool.encode(kind, as_contained(kind, value, TEXT), "der" if rule == "ber" else rule)
    except Asn1Error:
        return None


def _read_by_the_rule(kind, data: bytes, rule: str):
    """The value that a rule reads, with octets of BER in it, or None."""
    try:
        value = tool.decode(kind, data, rule)
    except Asn1Error:
        return None
    return as_octets(kind, as_contained(kind, value, tool.carrier(rule)), TEXT)


def _read_by_ber(kind, data: bytes):
    value = finished(kind, kind.decode(decode_one(data), strictness=Strictness.BER), BER)
    return as_octets(kind, as_contained(kind, value, BER), TEXT)


def _definite(value):
    """The value with the octets in it that are an encoding in the definite form. Those of an open type that nothing
    tells are the message's own, which CER has in the other form, and so are those of an alternative that this version
    does not name, of which its tag alone is compared here."""
    if isinstance(value, Later):
        return value.key
    if isinstance(value, bytes):
        try:
            return encode_tlv(decode_one(value))
        except Asn1Error:
            return value
    if isinstance(value, dict):
        return {name: _definite(inner) for name, inner in value.items()}
    return type(value)(map(_definite, value)) if isinstance(value, (list, tuple)) else value


def _octets(bits: str) -> bytes:
    """These bits, and zeros up to an octet."""
    bits = bits.replace(" ", "")
    return int(bits.ljust(-(-len(bits) // 8) * 8, "0"), 2).to_bytes(-(-len(bits) // 8), "big")


def _damaged(data: bytes, r: random.Random) -> bytes:
    out, how = bytearray(data), r.randrange(5)
    if not out or how == 0:
        return bytes(out) + bytes(r.randrange(1, 3))
    if how == 1:
        del out[r.randrange(len(out)) :]
    else:
        out[r.randrange(min(len(out), 60))] ^= 1 << r.randrange(8)
    return bytes(out)


def _taken(codec: Codec, data: bytes):
    try:
        return [codec.decode(data)]
    except Asn1Error as refusal:
        return str(refusal)


def _reads_as_the_rule(codec: Codec, kind, data: bytes, rule: str) -> bool | None:
    """That the codec takes these octets for the value that the rule takes them for, or that both refuse them. Whether
    they were taken, None where that is not to be compared."""
    read = _taken(codec, data)
    if isinstance(read, str) and "what it contains" in read:
        return None  # the rule's own rail has the octets themselves then, which are not BER's
    wanted = _read_by_the_rule(kind, data, rule)
    assert isinstance(read, str) == (wanted is None), (rule, data.hex(), read, wanted)
    if wanted is None:
        return False
    if rule == "ber":  # whose octets of what is contained may be any that BER has
        read = [as_octets(kind, as_contained(kind, read[0], BER), TEXT)]
    try:
        assert DER.encode(kind, read[0]) == DER.encode(kind, wanted), (rule, data.hex())
    except Asn1Error:  # the octets of an open type that nothing tells, which are the rule's
        assert read[0] == wanted, (rule, data.hex())
    return True


def _hold(codec: Codec, kind, value, rule: str, r: random.Random) -> int:
    """That the codec has the encoding of the rule for a value, reads it, and reads what is near to it as the rule does.
    How many encodings were near it and right."""
    data = _by_the_rule(kind, value, rule)
    if data is None:
        try:
            codec.encode(value)
        except Asn1Error:
            return 0
        raise AssertionError((rule, value, "is no value of its type"))
    assert codec.encode(value) == data, (rule, value)
    assert _reads_as_the_rule(codec, kind, data, rule) is not False, (rule, value)
    near = [_damaged(data, r) for _ in range(6)]
    return sum(one != data and bool(_reads_as_the_rule(codec, kind, one, rule)) for one in near)


def test_each_set_has_the_encodings_of_its_rules():
    r, near = random.Random(1), 0
    for module, name, kind, values in _cases():
        for by, rule in _RULES.items():
            codec = _whole(module, name, by)
            for value in values:
                near += _hold(codec, kind, value, rule, r)
    assert near > 100, near


def test_per_part_by_part_is_what_it_is_as_one():
    r, near, opened = random.Random(2), 0, 0
    for module, name, kind, values in _cases():
        for by in PER:
            try:
                codec = _in_parts(module, name, by)
            except Asn1Error as refusal:
                said = str(refusal)
                assert "BCIR has PER" in said or "elements of a #SET-OF" in said, said
                continue
            opened += type(codec.whole.op).__name__ != "PerLeaf"
            for value in values:
                near += _hold(codec, kind, value, _RULES[by], r)
    assert near > 100 and opened > 40, (near, opened)


def test_types_at_the_edges_have_the_encodings_of_the_rules():
    r = random.Random(5)
    for row in rows.EDGES:
        module = _harbour(row.types, row.tags)
        kind = module.module.types["Load"]
        for by, rule in _RULES.items():
            codecs = [_whole(module, "Load", by)]
            if by in PER and not ("CANONICAL" in by and "SET OF" in row.types):
                codecs.append(_in_parts(module, "Load", by))
            for codec in codecs:
                for value in row.values:
                    assert _by_the_rule(kind, value, rule) is not None, (row.types, rule, value)
                    _hold(codec, kind, value, rule, r)
                for bits, canonical in row.bits if "UNALIGNED" in by else ():
                    taken = _reads_as_the_rule(codec, kind, _octets(bits), rule)
                    assert taken is (canonical or "BASIC" in by), (row.types, by, bits)
        codec = _whole(module, "Load", "CER")
        for value in row.values:
            data = codec.encode(value)
            assert codec.whole.op.same(value, codec.decode(data)), (row.types, value)
            assert codec.whole.op.same(value, _read_by_ber(kind, data)), (row.types, value)


def test_a_list_in_fragments_is_one_part_by_part():
    """X.691 11.9.3.8: more elements than one number of them counts."""
    module = _harbour("Load ::= SEQUENCE { b BOOLEAN, l SEQUENCE OF BOOLEAN }")
    value = {"b": True, "l": [True, False, False] * 5500}
    codec = _in_parts(module, "Load", "PER-BASIC-ALIGNED")
    data = codec.encode(value)
    assert data == _by_the_rule(module.module.types["Load"], value, "baper")
    assert codec.decode(data) == value


#: X.691 11.2 and 11.9 for an open type of fewer than 128 octets, as an object of its own says it.
_OPEN = (
    "#Counted {< #Any >} ::= #CONCATENATION { len #INT (0..255), body #Any } counted {< #Any, #ENCODINGS:Now >} "
    "#Counted {< #Any >} ::= { ENCODE STRUCTURE { body body {< len >} STRUCTURED WITH line } WITH Now } line "
    "#CONCATENATION ::= { ENCODING-SPACE } body {< REFERENCE:r >} #OPEN-TYPE ::= { ENCODING-SPACE SIZE "
    "variable-with-determinant MULTIPLE OF octet USING r VALUE-PADDING JUSTIFIED left:0 UNUSED BITS DETERMINED BY "
    "not-needed } open #OPEN-TYPE ::= { REPLACE STRUCTURE WITH #Counted ENCODED BY counted } "
)


def test_bits_that_are_no_whole_octets_contain_no_encoding_by_rules_of_octets():
    """X.682 11.4, X.691 11.1.4: a set that has the type as one refuses them as its parts do, to read and to write."""
    types = (
        "Load ::= SEQUENCE { b BOOLEAN, c BIT STRING (CONTAINING Four) } Four ::= INTEGER (0..15)"
    )
    module, said = _harbour(types), "5 bits are no whole octets, which an encoding by"
    whole = {"b": True, "c": BitString(b"\x02\x01\x05", 0)}
    five = {"b": True, "c": BitString(b"\x50", 3)}
    for by, octets, short in (
        ("PER-BASIC-ALIGNED", "800850", "800550"),
        ("PER-CANONICAL-ALIGNED", "800850", "800550"),
        ("CER", "30808001ff8104000201050000", "30808001ff810203500000"),
    ):
        codecs = [_whole(module, "Load", by)]
        codecs += [_in_parts(module, "Load", by)] if by in PER else []
        for codec in codecs:
            assert codec.encode(whole) == bytes.fromhex(octets), (by, codec.encode(whole).hex())
            assert codec.decode(bytes.fromhex(octets)) == whole, by
            for ask, given in ((codec.decode, bytes.fromhex(short)), (codec.encode, five)):
                try:
                    ask(given)
                except Asn1Error as refusal:
                    assert said in str(refusal), (by, str(refusal))
                else:
                    raise AssertionError((by, "bits that are no whole octets are taken"))


#: Types that contain themselves, and whether they have a value. X.680 3.8.61 leaves it to the writer of a module that a
#: type has one: a string that contains itself and nothing else has none.
WITHIN_ITSELF = (
    ("Load ::= OCTET STRING (CONTAINING Load)", False),
    ("Load ::= BIT STRING (CONTAINING Load)", False),
    ("Load ::= OCTET STRING (CONTAINING Hold) Hold ::= BIT STRING (CONTAINING Load)", False),
    (
        "Load ::= OCTET STRING (CONTAINING Hold) Hold ::= SEQUENCE { a Load OPTIONAL, b INTEGER (0..7) }",
        True,
    ),
    ("Load ::= SEQUENCE { a OCTET STRING (CONTAINING Load) OPTIONAL, b BOOLEAN }", True),
    ("Load ::= SEQUENCE OF BIT STRING (CONTAINING Load)", True),
    ("Load ::= CHOICE { a NULL, b OCTET STRING (CONTAINING Load) }", True),
)


def _places(node, most: int = 64) -> int:
    """How many places a structure has, each counted once. One with more than `most` is taken to have no end."""
    seen, waiting = {}, [node]
    while waiting:
        at = waiting.pop()
        if id(at) not in seen:
            seen[id(at)] = at
            assert len(seen) <= most, "the structure has no end"
            inner = [part.node for part in at.parts or ()]
            waiting += [one for one in (at.beneath(), at.element, at.contents, *inner) if one]
    return len(seen)


def test_a_type_that_contains_itself_has_a_structure_with_an_end():
    """X.692 11.3.4.3 d): what a string contains has the structure of the type that is contained. Where that is the
    string's own type, the structure leads back to itself. Made anew each time that it is asked, it has no end, and
    a planner that walks all of it does not come back."""
    r, held = random.Random(6), 0
    for types, valued in WITHIN_ITSELF:
        module = _harbour(types)
        kind = module.module.types["Load"]
        body = "IMPORTS #Load FROM Harbour; Dock #ENCODINGS ::= PER-BASIC-UNALIGNED"
        spec = link(f"Yard ENCODING-DEFINITIONS ::= BEGIN {body} END", (module,))
        assert _places(spec.place(spec.structure("Yard", "#Load"))) < 16, types
        values = _drawn_values(kind, r)
        assert bool(values) is valued, (types, values)
        for by in PER:
            for codec in (_whole(module, "Load", by), _in_parts(module, "Load", by)):
                for value in values:
                    _hold(codec, kind, value, _RULES[by], r)
                    held += 1
    assert held >= 8 * sum(valued for _types, valued in WITHIN_ITSELF), held


def test_an_object_for_open_types_that_says_what_per_does_gives_what_per_gives():
    """Where an encoding in one has no bits it has none here, and an octet by X.691 11.1."""
    r, same = random.Random(4), 0
    objects = f"{_OPEN} Dock #ENCODINGS ::= {{ open }} COMPLETED BY PER-BASIC-UNALIGNED"
    for seed in range(12):
        module = _drawn(versions(random.Random(seed), told=True)[0])
        for name in ("Told", "Asked"):
            kind, codec = module.module.types[name], _codec(module, name, objects)
            for _ in range(12):
                value = random_value(kind, r, budget=Budget(length=3, bits=20, depth=2, items=2))
                value = as_octets(kind, value, TEXT)
                wanted, got = _by_the_rule(kind, value, "buper"), codec.encode(value)
                if got == wanted:
                    assert DER.encode(kind, codec.decode(got)) == DER.encode(kind, value)
                    same += 1
                else:
                    assert len(got) < len(wanted), (value, got, wanted)
    assert same > 250, same


def test_cer_is_read_by_ber_as_the_same_value():
    r, near = random.Random(3), 0
    for module, name, kind, values in _cases():
        codec = _whole(module, name, "CER")
        for value in values:
            if _by_the_rule(kind, value, "der") is None:
                continue
            data, der = codec.encode(value), DER.encode(kind, value)
            assert DER.encode(kind, _read_by_ber(kind, data)) == der, (value, data.hex())
            assert DER.encode(kind, codec.decode(data)) == der, (value, data.hex())
            for _ in range(6):
                one = _damaged(data, r)
                read = _taken(codec, one)
                if one == data or isinstance(read, str):
                    continue
                peer = _read_by_ber(kind, one)
                try:
                    assert DER.encode(kind, read[0]) == DER.encode(kind, peer), one.hex()
                except Asn1Error:
                    assert _definite(read[0]) == _definite(peer), one.hex()
                near += 1
    assert near > 60, near


def test_the_canonical_rules_of_x690_clause_9():
    for row in rows.CANONICAL:
        codec = _whole(_harbour(row.types, row.tags), "Load", "CER")
        for value, text, *read in row.values:
            data = bytes.fromhex(text)
            assert codec.encode(value) == data, (row.clause, row.types, value)
            want = read[0] if read else value
            assert codec.decode(data) == want, (row.clause, row.types, codec.decode(data))
        for text, part in row.unread:
            said = _taken(codec, bytes.fromhex(text))
            assert isinstance(said, str) and part in said, (row.clause, row.types, text[:80], said)
        for text, value in row.later:
            assert codec.decode(bytes.fromhex(text)) == value, (row.clause, row.types, text[:80])
        for value, part in row.unwritten:
            try:
                said = codec.encode(value).hex()
            except Asn1Error as refusal:
                said = str(refusal)
            assert part in said, (row.clause, row.types, value, said)


def test_a_structure_without_a_type_is_encoded_as_the_type_it_corresponds_to():
    for row in rows.ALIKE:
        module = _harbour(f"Load ::= {row.kind}", "EXPLICIT")
        sets = [(f"Dock #ENCODINGS ::= {by}", by) for by in _SETS if row.per or by not in PER]
        sets = [one for one in sets if row.ber or one[1] in PER]
        sets += [(_parted(by), by) for by in PER if row.per]
        for text, by in sets:
            text = f"#Load ::= {row.structure} {text}"
            spec = link(f"Yard ENCODING-DEFINITIONS ::= BEGIN {text} END")
            codec = Planner(spec).codec(spec.structure("Yard", "#Load"), spec.set("Yard", "Dock"))
            of_type = _whole(module, "Load", by)
            for value in row.values:
                data = codec.encode(value)
                assert data == of_type.encode(value), (text, value)
                assert of_type.whole.op.same(value, codec.decode(data)), (text, value)


def test_what_a_structure_without_a_type_does_not_say_is_refused():
    for structure, by, part in rows.UNLIKE:
        text = f"#Load ::= {structure} Dock #ENCODINGS ::= {by}"
        spec = link(f"Yard ENCODING-DEFINITIONS ::= BEGIN {text} END")
        try:
            Planner(spec).codec(spec.structure("Yard", "#Load"), spec.set("Yard", "Dock"))
        except Asn1Error as refusal:
            assert part in str(refusal), (structure, str(refusal))
            continue
        raise AssertionError((structure, by, "is planned"))


def test_a_structure_without_a_type_is_at_most_so_deep():
    levels = " ".join(f"#L{i} ::= #SEQUENCE {{ a #L{i - 1} }}" for i in range(1, 102))
    text = f"#L0 ::= #BOOLEAN {levels} Dock #ENCODINGS ::= PER-BASIC-UNALIGNED"
    spec = link(f"Yard ENCODING-DEFINITIONS ::= BEGIN {text} END")
    value = functools.reduce(lambda inner, _: {"a": inner}, range(100), True)
    codec = Planner(spec).codec(spec.structure("Yard", "#L100"), spec.set("Yard", "Dock"))
    assert codec.encode(value) == b"\x80" and codec.decode(b"\x80") == value
    try:
        Planner(spec).codec(spec.structure("Yard", "#L101"), spec.set("Yard", "Dock"))
    except Asn1Error as refusal:
        assert "more than 100 deep" in str(refusal), refusal
        return
    raise AssertionError("no bound held")


def _unmarked(notation: str) -> str:
    """The same types without what no structure of a module says and no mapping gives it (11.3.4.3 b, 11.3.4.4 d): markers
    and brackets of versions, names of bits, and with those a DEFAULT that has them."""
    kept = "WITH COMPONENTS {..., "
    text = notation.replace(kept, "\0").replace("[[ ", "").replace(" ]]", "")
    text = text.replace("{ ... }", "{ }").replace("..., ", "").replace(", ...", "")
    text = re.sub(r"BIT STRING \{[^}]*\}", "BIT STRING", text)
    return re.sub(r"DEFAULT \{(\S* ?\{)?[xy]\}+", "OPTIONAL", text).replace("\0", kept)


def _as_text(node, names: set) -> str | None:
    """The structure of a place as a module may write it, with the classes that it names in `names`. None where it has
    the characters of a constraint, which no structure can have (11.3.4.3 c)."""
    if node.alphabet is not None:
        return None
    if node.element is not None:
        inner = _as_text(node.element, names)
        return inner and f"[#TAG({node.number})] {inner}"
    out, limits = node.cls.name, node.size or node.bounds
    if not node.cls.builtin:
        names.add(out)
        return None if limits else out  # what a type has there of its own, the name does not say
    if node.parts is not None:
        parts = []
        for part in node.parts:
            text = _as_text(part.node, names)
            if text is None:
                return None
            optional = "" if part.optional is None else " OPTIONAL-ENCODING #OPTIONAL"
            parts.append(f"{part.name or ''} {text}{optional}")
        out += f" {{ {', '.join(parts)} }}"
    if limits is None:
        return out
    ends = (
        "MIN" if limits.low is None else limits.low,
        "MAX" if limits.high is None else limits.high,
    )
    return f"{out} (SIZE ({ends[0]}..{ends[1]}))" if node.size else f"{out} ({ends[0]}..{ends[1]})"


def _mapped_alike(module, name: str, names: set) -> str | None:
    """An object that maps the fields of a type onto a structure which is written like it (19.3.12)."""
    cls = f"#{name}"
    spec = link(
        f"Yard ENCODING-DEFINITIONS ::= BEGIN IMPORTS {cls} FROM {module.node.name}; END", (module,)
    )
    top = spec.place(spec.structure("Yard", cls))
    try:
        tag, at = constructed(top)
    except Asn1Error:  # a type that is no constructor, or behind two tags (19.3.4)
        return None
    body = _as_text(at, names)
    if body is None or at.cls.category() == "alternatives":
        return None
    if at.cls.category() == "repetition":  # whose elements are to be in a concatenation (19.3.14)
        element = at.parts[0]
        if element.name is None:
            return None
        body = body.replace("{", "{ #SEQUENCE {", 1)
        body = body[: body.rindex("}")] + "}" + body[body.rindex("}") :]
    tagged = "" if tag is None else f"[#TAG({tag.number})] "
    return f"#Other ::= {tagged}{body} mapped {cls} ::= {{ USE #Other MAPPING FIELDS WITH In }}"


def test_fields_onto_a_structure_that_is_written_like_a_type_have_its_encodings():
    """What no structure says goes with the values of the components: automatic tags and all others with their classes, a
    DEFAULT, what a string contains, the items of an enumeration and the types that others tell (11.3.4.3, 19.3.15)."""
    same = 0
    for seed in range(200 if _THOROUGH else 30):
        r = random.Random(seed)
        for notation in versions(r, told=seed % 2 == 0):
            module = _drawn(_unmarked(notation))
            for name in ("T", "R"):
                names: set = set()
                mapped = _mapped_alike(module, name, names)
                if mapped is None:
                    continue
                kind = module.module.types[name]
                values = _drawn_values(kind, r)
                for by in _SETS:
                    # The elements of a list stand in a #SEQUENCE here, of which only PER has no trace.
                    alike = "UNALIGNED" in by or isinstance(kind, (Sequence, Set))
                    of_type = _whole(module, name, by)
                    for own in (by, f"{{ flag }} COMPLETED BY {by}")[: 1 + (by in PER)]:
                        text = f"{mapped} {_SAME} In #ENCODINGS ::= {own} Dock #ENCODINGS ::= {{ mapped }} COMPLETED BY {by}"
                        try:
                            codec = _codec(module, name, text, names)
                        except Asn1Error as refusal:
                            assert own != by and "elements of a #SET-OF" in str(refusal), refusal
                            continue
                        same += sum(_maps_alike(codec, of_type, value, alike) for value in values)
    assert same > 300, same


def _maps_alike(codec: Codec, of_type: Codec, value, alike: bool) -> bool:
    """That a value has by a mapping what it has by its type, and is read as the same one."""
    bits = _refused_or(of_type.bits, value)
    got = _refused_or(codec.bits, value)
    if bits is None or got is None:
        assert bits is got, value
        return False
    assert not alike or got == bits or (got, bits) == ("", "0" * 8), (
        got,
        bits,
    )  # X.691 11.1 has an octet for nothing
    assert codec.read(got)[0] == of_type.read(bits)[0], value
    return True


def _refused_or(fn, value):
    try:
        return fn(value)
    except Asn1Error:
        return None

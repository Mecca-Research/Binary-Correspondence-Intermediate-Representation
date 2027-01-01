"""A peer of the JER rail that has the octets of a plan's descriptor (`bcir.asn1.jer_plan`) and nothing else.

It is written from the clauses of X.697 (02/2021) and not from `bcir.asn1.jer`, so that it is a second opinion on each:
`Peer.read` reads every text that a sender may write (6.3) and refuses every other, `Peer.write` writes a value as
CANONICAL-JER has it, or with a `random.Random`, as some sender may, and `Peer.canonical` says whether CANONICAL-JER reads
a text. What a descriptor lacks this peer cannot make up, so that it also shows that one is enough (`test_asn1_jer_peer`).
It shares the conversions of a leaf's text with the rail (`bcir.asn1.values`, `arcs`), which have tests of their own.

A string that contains an encoding (24.4, 25.4) has `Contained` of the value here, and one ENCODED BY some rule its octets.
An alternative or an item that a later version of the type added has the value that the rail gives it (`schema.Later`).
One rule is not of the standard but of the rail, whose value of such a string is the octets that X.690 11 gives its
contents: a GeneralizedTime in there that does not say how far it is from UTC has none (11.7.1), and is refused.
"""

from __future__ import annotations

import base64
import json
import re
from decimal import Decimal
from typing import NamedTuple

from bcir.asn1.arcs import xml_arcs
from bcir.asn1.codec import NULL, Oid, RelativeOid
from bcir.asn1.schema import Contained, Later
from bcir.asn1.tags import Asn1Error, Universal
from bcir.asn1.values import (
    BitString,
    base10_value,
    binary64,
    canonical_time,
    decode_string_octets,
    encode_string,
    oid_violation,
    text_violation,
)

VERSION, COMPILER = "4", "bcir-asn1c/jer-plan/3"
#: What the rail calls the transfer syntax that `Peer.read` reads.
SYNTAX = "BASIC-JER"


class Refused(Exception):
    """A text that is no encoding of the type, or a descriptor that this peer does not know."""


# --- JSON, as ECMA-404 has it ---------------------------------------------------------------


class Members(list):
    """A JSON object: its (name, value) pairs as they stand, a repeated name among them."""


class Number(str):
    """The characters of a JSON number."""


class Components(dict):
    """The components of a SEQUENCE or SET by their identifiers, and `later`, what stood among them that only a
    later version of the type names: the members of an object, or the elements of an array."""

    later: list = []


def _constant(name: str):
    raise Refused(f"{name} is no JSON")


def tree(text: str):
    """The JSON value that `text` is, and nothing after it."""
    try:
        found = json.loads(
            text,
            object_pairs_hook=Members,
            parse_int=Number,
            parse_float=Number,
            parse_constant=_constant,
        )
        json.dumps(found, ensure_ascii=False).encode()  # 7.6.2: no surrogate alone
    except (ValueError, RecursionError) as error:
        raise Refused(f"no JSON text: {error}") from None
    return found


def string(text: str) -> str:
    """A JSON string with the escapes that ECMA-404 9 requires."""
    short = {
        '"': '\\"',
        "\\": "\\\\",
        "\b": "\\b",
        "\f": "\\f",
        "\n": "\\n",
        "\r": "\\r",
        "\t": "\\t",
    }
    return '"' + "".join(short.get(c) or (f"\\u{ord(c):04x}" if c < " " else c) for c in text) + '"'


def shape(item) -> str:
    """Which of JSON's kinds of value it is, as a descriptor calls them."""
    if item is None or isinstance(item, bool):
        return {None: "null", True: "true", False: "false"}[item]
    if isinstance(item, str):
        return "number" if isinstance(item, Number) else "string"
    return "object" if isinstance(item, Members) else "array"


def nesting(item) -> int:
    """How deep it nests: 1 for a value that holds none."""
    inner = [each for _name, each in item] if isinstance(item, Members) else item
    return 1 + max(map(nesting, inner), default=0) if isinstance(item, list) else 1


def spelt(item, rng=None) -> str:
    """The JSON value `item`, or with `rng`, as some sender writes it who chose the order of the members (27.3.3,
    30.3.3), the white space, and an escape for any character (7.6.3). An array and a number stay as they are."""

    def gap() -> str:
        return rng.choice(("", "", "", " ", "\n", "\t ", "\r\n")) if rng else ""

    def letter(c: str) -> str:
        if not rng or rng.random() < 0.8:
            return string(c)[1:-1]
        if c == "/":
            return "\\/"
        units = c.encode("utf-16-be")
        code = "".join(
            f"\\u{int.from_bytes(units[at : at + 2]):04x}" for at in range(0, len(units), 2)
        )
        return code if rng.random() < 0.5 else code.upper().replace("\\U", "\\u")

    def written(item) -> str:
        if isinstance(item, Members):
            members = rng.sample(item, len(item)) if rng else item
            inner = ",".join(
                f"{gap()}{written(str(name))}{gap()}:{gap()}{written(each)}{gap()}"
                for name, each in members
            )
            return "{" + (inner or gap()) + "}"
        if isinstance(item, list):
            return (
                "[" + (",".join(f"{gap()}{written(each)}{gap()}" for each in item) or gap()) + "]"
            )
        if isinstance(item, Number):
            return str(item)
        if isinstance(item, str):
            return '"' + "".join(map(letter, item)) + '"'
        return "null" if item is None else "true" if item else "false"

    return gap() + written(item) + gap()


# --- the descriptor -------------------------------------------------------------------------


class Node(NamedTuple):
    at: str
    kind: str
    json: frozenset
    depth: int | None
    octets: int | None
    dup: str
    ext: bool
    instructions: list
    terms: dict
    universal: int
    later: int
    never: str | None
    ref: str
    items: list
    dispatch: dict
    members: list


class Member(NamedTuple):
    index: int
    name: str
    id: str
    addition: int | None
    required: bool
    mandatory: bool
    place: int
    null_absent: bool
    default: str | None
    at: str


#: A word: characters other than a space and a quotation mark, and JSON strings.
_WORD = re.compile(r'(?:[^ "]|"(?:[^"\\]|\\.)*")+')
_HEAD = ("plan-version", "compiler", "module", "type", "source-sha256", "family", "profile")
_HEAD += ("instruction-sha256", "direct-builder")
_SAID = {
    "node": ("kind", "json", "depth", "octets", "dup", "ext", "instr", "constraint"),
    "item": ("id", "name"),
    "member": ("name", "id", "add", "req", "mand", "place", "null", "def"),
}
_MORE = {"node": ("universal", "later", "never", "ref")}
_KINDS = frozenset(
    "boolean integer enumerated real null bitstring octetstring oid relative-oid string array sequence set "
    "sequence-of set-of object-map choice unwrapped-choice ref".split()
)
_TERMS = frozenset(("size", "named", "values", "containing", "encoded-by"))


def _plain(word: str) -> str:
    return json.loads(word) if word.startswith('"') else word


def _known(what: str, one, known) -> None:
    if one not in known:
        raise Refused(f"a descriptor with {what} {one!r}, which this peer does not know")


def load(octets: bytes) -> tuple[dict[str, str], dict[str, Node]]:
    """The head and the nodes of a descriptor by their paths. One that says a thing this peer does not know is
    refused: it could be what decides the reading of a text."""
    *lines, end = octets.decode("utf-8").split("\n")
    assert end == ""
    head: dict[str, str] = {}
    nodes: dict[str, Node] = {}
    for number, line in enumerate(lines):
        words = _WORD.findall(line)
        assert " ".join(words) == line, line
        if number < len(_HEAD):
            assert words[0] == _HEAD[number], line
            head[words[0]] = _plain(words[1])
            continue
        what, at, *rest = words
        if what == "dispatch":
            name, index = rest
            nodes[at].dispatch[_plain(name)] = int(index)
            continue
        _known("a line", what, _SAID)
        index = None if what == "node" else int(rest.pop(0))
        said = dict(word.split("=", 1) for word in rest)
        assert tuple(said)[: len(_SAID[what])] == _SAID[what], line
        for key in tuple(said)[len(_SAID[what]) :]:
            _known(f"a {what} that has", key, _MORE.get(what, ()))
        if what == "node":
            _known("a node of kind", said["kind"], _KINDS)
            terms = [] if said["constraint"] == "-" else said["constraint"].split(";")
            terms = {term.partition("=")[0]: term.partition("=")[2] for term in terms}
            for term in terms:
                _known("a constraint", term, _TERMS)
            nodes[at] = Node(
                at,
                said["kind"],
                frozenset(said["json"].split("|")),
                *(
                    None if said[bound] == "?" else int(said[bound])
                    for bound in ("depth", "octets")
                ),
                said["dup"],
                said["ext"] == "1",
                said["instr"].split("|"),
                terms,
                int(said.get("universal", 0)),
                int(said.get("later", 0)),
                _plain(said["never"]) if "never" in said else None,
                said.get("ref", ""),
                [],
                {},
                [],
            )
        elif what == "item":
            nodes[at].items.append((index, _plain(said["id"]), _plain(said["name"])))
        else:
            nodes[at].members.append(
                Member(
                    index,
                    _plain(said["name"]),
                    _plain(said["id"]),
                    None if said["add"] == "-" else int(said["add"]),
                    said["req"] == "1",
                    said["mand"] == "1",
                    int(said["place"]),
                    said["null"] == "absent",
                    None if said["def"] == "-" else _plain(said["def"]),
                    f"{at}/{said['id']}",
                )
            )
    _known("the version", head["plan-version"], (VERSION,))
    _known("the compiler", head["compiler"], (COMPILER,))
    return head, nodes


# --- the peer -------------------------------------------------------------------------------

_HEX = re.compile("(?:[0-9A-Fa-f]{2})*")
#: 23.2, Table 2, by what a descriptor calls each value.
_SPECIAL = {"-0": ("-0", -0.0), "INF": ("inf", float("inf")), "-INF": ("-inf", float("-inf")),
            "NaN": ("nan", float("nan"))}  # fmt: skip
_OCTETS = frozenset((7, 20, 21, 25, 27))  # 38.2: the strings of ISO 2022's characters
_INSTANTS = frozenset({Universal.UTC_TIME, Universal.GENERALIZED_TIME})
_IRIS = frozenset({Universal.OID_IRI, Universal.RELATIVE_OID_IRI})
_BLANK = "\t\n\r "


def iri_of(text: str) -> str:
    """The IRI that `text` is, whose labels and solidi may have white-space between them (X.680 12.1.4, 34.3, 35.3),
    and none before the first of them or after the last."""
    first, *labels = text.split("/")
    if not labels:
        return text
    *between, last = (label.lstrip(_BLANK) for label in labels)
    return "/".join(
        (first.rstrip(_BLANK) or first, *(label.rstrip(_BLANK) for label in between), last)
    )


def spelt_iri(value: str, gap) -> str:
    """The IRI with what `gap()` gives on each side of a solidus, but not before the first item."""
    return re.sub("/", lambda solidus: (gap() if solidus.start() else "") + "/" + gap(), value)


def _later(value: dict) -> list:
    return value.later if isinstance(value, Components) else []


def _refuse_unless(so, node: Node, why: str) -> None:
    if not so:
        raise Refused(f"{node.at} {node.kind}: {why}")


class Peer:
    def __init__(self, descriptor: bytes) -> None:
        self.head, self.nodes = load(descriptor)
        #: How many strings the value that is being read is contained in.
        self.inside = 0

    def node(self, at: str) -> Node:
        node = self.nodes[at]
        return self.node(node.ref) if node.kind == "ref" else node

    # --- reading -----------------------------------------------------------------------------

    def read(self, text: str):
        """The value whose encoding `text` is."""
        self.inside = 0
        try:
            return self._read(".", tree(text))
        # A leaf's text that is none, by the rail's own conversions.
        except (Asn1Error, RecursionError) as error:
            raise Refused(str(error)) from None

    def canonical(self, text: str) -> bool:
        """Whether `text` is an encoding, and the one that CANONICAL-JER has of its value."""
        try:
            return self.write(self.read(text)) == text
        except (Asn1Error, Refused):  # a time may have none
            return False

    def _read(self, at: str, item):
        node = self.node(at)
        # X.697 31.2: a later version of such a CHOICE has any value that is of none of its alternatives here.
        open_ended = node.kind == "unwrapped-choice" and node.ext
        _refuse_unless(
            open_ended or shape(item) in node.json, node, f"no value of it is {shape(item)}"
        )
        return getattr(self, "_read_" + node.kind.replace("-", "_"))(node, item)

    def _read_boolean(self, node, item):
        return item

    def _read_null(self, node, item):
        return NULL

    def _read_integer(self, node, item):
        whole = isinstance(item, Number) and re.fullmatch("-?[0-9]+", item)
        _refuse_unless(whole, node, "a number with no fraction and no exponent (21)")
        return int(item)

    def _read_enumerated(self, node, item):
        found = [number for number, _id, name in node.items if name == item]
        _refuse_unless(found or node.ext, node, "the name of an item (22)")
        return found[0] if found else Later(SYNTAX, item)  # X.680 6

    def _read_real(self, node, item):
        values = node.terms.get("values")
        there = (
            {"2", "10", "0", "-0", "inf", "-inf", "nan"}
            if values is None
            else set(values.split("|"))
        )
        bases = there & {"2", "10"}
        if shape(item) == "string":
            named, value = _SPECIAL.get(item, ("", None))
            _refuse_unless(named in there, node, "a special value of the type (23.2)")
            return value
        if isinstance(item, Members):  # 23.4
            _refuse_unless(len(bases) != 1 and len(item) == 1, node, "a number (23.3)")
            ((name, inner),) = item
            _refuse_unless(
                name == "base10Value" and isinstance(inner, Number), node, "base10Value (23.4)"
            )
            value = base10_value(inner)
            _refuse_unless(
                "10" in there and value, node, "a number of base 10 that is not 0 (23.1.2)"
            )
            return value
        value = base10_value(item) if bases == {"10"} else binary64(item)
        _refuse_unless(
            ("0" if not value else "10" if bases == {"10"} else "2") in there, node, "a value (7.2)"
        )
        return value or 0.0

    def _hexed(self, node, item) -> bytes:
        _refuse_unless(shape(item) == "string", node, "a JSON string (24.2, 25.3)")
        _refuse_unless(_HEX.fullmatch(item), node, "hexadecimal digits (24.2, 25.3)")
        return bytes.fromhex(item)

    def _size(self, node) -> int | None:
        """The one number of bits that a value has (24.1 a), or None."""
        low, _, high = node.terms["size"].partition("..")
        return int(low) if low == high else None

    def _settled(self, node, bits: BitString) -> BitString:
        """The one of the values with these named bits that the type's sizes have (X.680 22.7)."""
        ranges = node.terms.get("named")
        if ranges is None:
            return bits
        there = [at for at in range(bits.bit_length) if bits.octets[at // 8] >> 7 - at % 8 & 1]
        count = there[-1] + 1 if there else 0
        for low, high in (one.split("..") for one in ranges.split("|") if one):
            if high == "MAX" or count <= int(high):
                count = max(count, int(low))
                break
        octets = (bits.octets + bytes(count // 8 + 1))[: (count + 7) // 8]
        return BitString(octets, -count % 8)

    def _contents(self, node) -> str | None:
        """Where the plan has what the string contains, if it does."""
        inside = f"{node.at}{{}}"
        return inside if inside in self.nodes else None

    def _member_containing(self, node, item):
        if "containing" in node.terms and isinstance(item, Members):
            if [name for name, _inner in item] == ["containing"]:  # 24.4, 25.4
                return self._contained(node, item[0][1])
        return None

    def _contained(self, node, item) -> Contained:
        self.inside += 1
        value = Contained(self._read(self._contents(node), item))
        self.inside -= 1
        return value

    def _opened(self, node, octets: bytes):
        """What octets that are the encoding of something contain (X.682 11.4)."""
        try:
            text = octets.decode()
        except UnicodeDecodeError as error:
            raise Refused(f"{node.at}: {error}") from None
        return self._contained(node, tree(text))

    def _read_bitstring(self, node, item):
        found = self._member_containing(node, item)
        if found:
            return found
        size = self._size(node)
        if size is None:  # 24.3
            pair = dict(item) if isinstance(item, Members) and len(item) == 2 else {}
            _refuse_unless(set(pair) == {"value", "length"}, node, "a value and its length (24.3)")
            octets, length = (
                self._hexed(node, pair["value"]),
                self._read_integer(node, pair["length"]),
            )
        else:  # 24.2
            octets, length = self._hexed(node, item), size
        _refuse_unless(
            length >= 0 and len(octets) == (length + 7) // 8,
            node,
            "as many octets as bits (24.2.1)",
        )
        least, _, most = node.terms["size"].partition("..")
        _refuse_unless(
            not most or int(least) <= length and (most == "MAX" or length <= int(most)),
            node,
            "a number of bits that the size constraint has (7.2.8)",
        )
        bits = BitString(octets, -length % 8)
        _refuse_unless(
            not octets or not octets[-1] & (1 << bits.unused) - 1,
            node,
            "a padding bit set (24.2.1)",
        )
        if self._contents(node) is None:
            return self._settled(node, bits)
        _refuse_unless(not bits.unused, node, "whole octets (X.682 11.4)")
        return self._opened(node, octets)

    def _read_octetstring(self, node, item):
        found = self._member_containing(node, item)
        if found:
            return found
        if "BASE64" in node.instructions:  # 25.2
            _refuse_unless(shape(item) == "string", node, "Base64 (25.2)")
            line = item.replace("\r", "").replace("\n", "")
            try:
                octets = base64.b64decode(line, validate=True)
            except ValueError as error:
                raise Refused(str(error)) from None
            _refuse_unless(base64.b64encode(octets).decode() == line, node, "Base64 (RFC 2045 6.8)")
        else:
            octets = self._hexed(node, item)
        return octets if self._contents(node) is None else self._opened(node, octets)

    def _read_oid(self, node, item):
        relative = node.kind == "relative-oid"
        arcs = xml_arcs(node.at, item, relative=relative)
        problem = oid_violation(arcs, relative=relative)
        _refuse_unless(not problem, node, problem)
        return RelativeOid(arcs) if relative else Oid(arcs)

    _read_relative_oid = _read_oid

    def _read_string(self, node, item):
        universal = Universal(node.universal)
        if node.universal in _OCTETS:
            return decode_string_octets(universal, self._hexed(node, item))
        if universal in _IRIS:
            item = iri_of(item)
        problem = text_violation(universal, item)
        _refuse_unless(not problem, node, problem)
        if self.inside and universal in _INSTANTS:
            canonical_time(universal, item)
        return item

    def _once(self, node, item) -> None:
        names = [name for name, _inner in item]
        _refuse_unless(
            node.dup == "keep" or len(set(names)) == len(names), node, "each member once (27.3)"
        )

    def _read_sequence(self, node, item):
        self._once(node, item)
        found, found.later = Components(), []
        for name, inner in item:
            if name in node.dispatch:
                member = node.members[node.dispatch[name]]
                if inner is not None or not member.null_absent:  # 27.3.4
                    found[member.id] = self._read(member.at, inner)
            elif name != node.never or inner is not None:
                _refuse_unless(node.ext, node, f"no member {name!r}")
                found.later.append((name, inner))
        return self._whole(node, found, any(inner is not None for _name, inner in found.later))

    _read_set = _read_sequence

    def _read_array(self, node, item):
        ordered = sorted(node.members, key=lambda member: member.place)
        _refuse_unless(node.ext or len(item) <= len(ordered), node, "no element more (27.2.1)")
        found = Components()
        found.later = item[len(ordered) :]
        for member in ordered:
            inner = item[member.place] if member.place < len(item) else None  # 27.2.2
            if inner is None and member.null_absent:
                continue
            of = self.node(member.at)
            null = "null" in of.json or of.kind == "unwrapped-choice" and of.ext
            _refuse_unless(member.place < len(item) or null, node, f"no {member.id}")
            found[member.id] = self._read(member.at, inner)
        return self._whole(node, found, any(inner is not None for inner in found.later))

    def _whole(self, node, found: Components, later: bool) -> Components:
        """The value with these components: with each DEFAULT, and refused where they are those of no version of the
        type (X.680 25.13, 25.15). `later` says whether it has one of a later version."""
        there, gap = {}, None
        for member in node.members:
            if member.id not in found:
                _refuse_unless(not member.required, node, f"no {member.id}")
                if member.default is not None:
                    found[member.id] = self._read(member.at, tree(member.default))
            elif member.addition is not None and not self._at_default(member, found[member.id]):
                there[member.addition] = True
        for member in node.members:
            if member.addition is None or not member.mandatory or member.id in found:
                continue
            _refuse_unless(member.addition not in there, node, f"no {member.id} (X.680 25.13)")
            gap = member.addition if gap is None else gap
        if gap is not None and node.kind != "set":
            _refuse_unless(
                not later and max(there, default=-1) < gap, node, "an addition out of turn (25.15)"
            )
        return found

    def _at_default(self, member, value) -> bool:
        if member.default is None:
            return False
        try:
            return self.text(member.at, value) == member.default
        except Asn1Error:  # a time without a canonical text, whose DEFAULT has its own
            return isinstance(value, str) and string(value) == member.default

    def _read_sequence_of(self, node, item):
        return [self._read(f"{node.at}[]", inner) for inner in item]

    _read_set_of = _read_sequence_of

    def _pair(self, node) -> tuple[Member, Member]:
        key, value = self.node(f"{node.at}[]").members
        return key, value

    def _read_object_map(self, node, item):
        self._once(node, item)
        key, value = self._pair(node)
        return [
            {key.id: self._read(key.at, name), value.id: self._read(value.at, inner)}
            for name, inner in item
        ]

    def _read_choice(self, node, item):
        _refuse_unless(len(item) == 1, node, "an object with one member (31.3)")
        ((name, inner),) = item
        if name not in node.dispatch:
            _refuse_unless(node.ext, node, f"no alternative {name!r}")
            return Later(SYNTAX, name), spelt(inner).encode()  # X.680 6
        member = node.members[node.dispatch[name]]
        return member.id, self._read(member.at, inner)

    def _read_unwrapped_choice(self, node, item):
        found = [member for member in node.members if shape(item) in self.node(member.at).json]
        # 19.2.3: several that are objects are told by the names in them, one of a later version too.
        if len(found) > 1 or (node.ext and shape(item) == "object" and self._named(found)):
            names = {name for name, _inner in item}
            found = [m for m in found if self._needed(m) <= names <= set(self.node(m.at).dispatch)]
        if not found and node.ext:
            return Later(SYNTAX, None), spelt(item).encode()  # X.680 6
        _refuse_unless(len(found) == 1, node, f"no alternative that is {shape(item)} (31.2)")
        return found[0].id, self._read(found[0].at, item)

    def _named(self, members) -> bool:
        """Whether each of them is of a type beside which 19.2.3 has another that is an object: a sequence or a set
        without an extension marker, which an EMBEDDED PDV and a CHARACTER STRING are none of (X.680 36, 44)."""
        kinds = [self.node(member.at) for member in members]
        return all(
            kind.kind in ("sequence", "set") and not kind.ext and kind.never is None
            for kind in kinds
        )

    def _needed(self, member) -> set[str]:
        return {inner.name for inner in self.node(member.at).members if inner.required}

    # --- writing -----------------------------------------------------------------------------

    def write(self, value, rng=None) -> str:
        """The text of `value` in CANONICAL-JER, or with `rng`, one that some sender may write."""
        text = self.text(".", value, rng)
        return spelt(tree(text), rng) if rng else text

    def text(self, at: str, value, rng=None) -> str:
        node = self.node(at)
        return getattr(self, "_text_" + node.kind.replace("-", "_"))(node, value, rng)

    def _text_boolean(self, node, value, rng):
        return "true" if value else "false"

    def _text_null(self, node, value, rng):
        return "null"

    def _text_integer(self, node, value, rng):
        return "-0" if rng and not value and rng.random() < 0.3 else str(value)

    def _text_enumerated(self, node, value, rng):
        if isinstance(value, Later):
            return string(value.key)
        return next(string(name) for number, id, name in node.items if value in (number, id))

    def _text_real(self, node, value, rng):
        if value != value:
            return '"NaN"'
        if value in (float("inf"), float("-inf")):
            return '"INF"' if value > 0 else '"-INF"'
        if isinstance(value, Decimal):
            sign, digits, exponent = value.as_tuple()
            kept = str(int("".join(map(str, digits)))).rstrip("0")
            exponent += len(digits) - len("".join(map(str, digits)).rstrip("0"))
            more = rng.randrange(3) if rng else 0
            number = str(Decimal((sign, tuple(map(int, kept + "0" * more)), exponent - more)))
            return "{" + f'"base10Value":{number}' + "}" if "object" in node.json else number
        if not value:
            return (
                '"-0"'
                if str(value) == "-0.0"
                else rng.choice(("0", "0.0", "0e7", "-0"))
                if rng
                else "0"
            )
        return (
            rng.choice((repr(value), str(Decimal(value)), f"{value:.17e}")) if rng else repr(value)
        )

    def _hex_text(self, octets: bytes, rng) -> str:
        digits = octets.hex().upper()
        return string("".join(rng.choice((d, d.lower())) for d in digits) if rng else digits)

    def _inner_text(self, node, value: Contained, rng) -> str | None:
        """What a string contains, as the member `containing`; None where its octets are written."""
        if "containing" in node.terms and not (rng and rng.random() < 0.4):
            return '{"containing":' + self.text(self._contents(node), value.value, rng) + "}"
        return None

    def _inner_octets(self, node, value: Contained, rng) -> bytes:
        inner = self.text(self._contents(node), value.value, rng)
        return (spelt(tree(inner), rng) if rng else inner).encode()

    def _text_bitstring(self, node, value, rng):
        if isinstance(value, Contained):
            inner = self._inner_text(node, value, rng)
            if inner is not None:
                return inner
            value = BitString(self._inner_octets(node, value, rng), 0)
        value = self._settled(node, value)
        size = self._size(node)
        if size is not None:
            assert value.bit_length == size
            return self._hex_text(value.octets, rng)
        return f'{{"value":{self._hex_text(value.octets, rng)},"length":{value.bit_length}}}'

    def _text_octetstring(self, node, value, rng):
        if isinstance(value, Contained):
            inner = self._inner_text(node, value, rng)
            if inner is not None:
                return inner
            value = self._inner_octets(node, value, rng)
        if "BASE64" not in node.instructions:
            return self._hex_text(value, rng)
        line = base64.b64encode(value).decode()
        return string(
            "".join(c + rng.choice(("", "", "\r\n", "\n")) for c in line) if rng else line
        )

    def _text_oid(self, node, value, rng):
        arcs = [str(arc) for arc in value]
        if rng:
            arcs = [rng.choice((arc, arc, f"some-name({arc})")) for arc in arcs]
            if node.kind == "oid" and rng.random() < 0.5:  # 32: X.660 names the arcs of the root
                arcs[0] = ("itu-t", "iso", "joint-iso-itu-t")[value[0]]
        return string(".".join(arcs))

    _text_relative_oid = _text_oid

    def _text_string(self, node, value, rng):
        universal = Universal(node.universal)
        if node.universal in _OCTETS:
            return self._hex_text(encode_string(universal, value), rng)
        if not rng and (universal in _INSTANTS or universal == Universal.DURATION):
            value = canonical_time(universal, value)
        if rng and universal in _IRIS:
            value = spelt_iri(value, lambda: rng.choice(("", "", "", " ", "\t\n")))
        return string(value)

    def _part(self, node, member, value: dict, rng) -> str | None:
        """The text of a component, None where the text has none: it is absent, or at its DEFAULT and left out. An
        addition at its DEFAULT is left out where the value lacks a mandatory one before it, which an earlier version
        would miss (X.680 25.15)."""
        if member.id not in value:
            return None
        if self._at_default(member, value[member.id]):
            before = range(0 if member.addition is None else member.addition + 1)
            if node.kind == "set":
                before = before[-1:]
            lacking = any(
                m.addition in before and m.mandatory and m.id not in value for m in node.members
            )
            if not rng or lacking or rng.random() < 0.5:
                return None
        return self.text(member.at, value[member.id], rng)

    def _text_sequence(self, node, value, rng):
        members, later = [], [f"{string(name)}:{spelt(item)}" for name, item in _later(value)]
        for member in node.members:
            if member.index == node.later:
                members, later = members + later, []
            text = self._part(node, member, value, rng)
            if text is None and rng and member.null_absent and rng.random() < 0.3:
                text = "null"  # 27.3.4
            if text is not None:
                members.append(f"{string(member.name)}:{text}")
        if node.never is not None and rng and rng.random() < 0.5:
            members.append(f"{string(node.never)}:null")
        return "{" + ",".join(members + later) + "}"

    _text_set = _text_sequence

    def _text_array(self, node, value, rng):
        ordered = sorted(node.members, key=lambda member: member.place)
        elements = [self._part(node, member, value, rng) or "null" for member in ordered]  # 27.2.1
        elements += map(spelt, _later(value))
        while elements and elements[-1] == "null" and not (rng and rng.random() < 0.5):  # 27.2.2
            elements.pop()
        return "[" + ",".join(elements) + "]"

    def _text_sequence_of(self, node, value, rng):
        return "[" + ",".join(self.text(f"{node.at}[]", item, rng) for item in value) + "]"

    def _text_set_of(self, node, value, rng):
        items = [self.text(f"{node.at}[]", item, rng) for item in value]
        return "[" + ",".join(rng.sample(items, len(items)) if rng else sorted(items)) + "]"

    def _text_object_map(self, node, value, rng):
        key, held = self._pair(node)
        pairs = [
            f"{self.text(key.at, i[key.id], rng)}:{self.text(held.at, i[held.id], rng)}"
            for i in value
        ]
        return "{" + ",".join(rng.sample(pairs, len(pairs)) if rng else sorted(pairs)) + "}"

    def _text_choice(self, node, value, rng):
        id, inner = value
        if isinstance(id, Later):
            name, text = id.key, inner.decode()
        else:
            member = next(member for member in node.members if member.id == id)
            name, text = member.name, self.text(member.at, inner, rng)
        return text if node.kind == "unwrapped-choice" else "{" + f"{string(name)}:{text}" + "}"

    _text_unwrapped_choice = _text_choice

"""The canonical order of a SET OF in the generated C (X.690 11.6, X.696 31.8, X.691 22.1).

An element is ordered by the encoding it has of its own, which begins on an octet boundary. In a message aligned PER may pad
it otherwise, so what a decoder or an encoder compares is not the bits as they stand there. The oracle has the octets for
every element type below. What the C does besides is counted, not timed: an element is encoded once, or twice where a set
is not in its order, however deep it stands; a sort compares and moves no more than the set's size and its logarithm
allow, whatever a peer chose; and the room an encoder needs is what the generated header says, to the octet.

`test_asn1_canonical_bytes` holds the oracle's own order to encodings written by hand."""

import os
import random
import re
import subprocess
import tempfile

from bcir.asn1 import cgen, tool
from bcir.asn1.cgen_der import DER
from bcir.asn1.generate import Budget, random_value
from bcir.asn1.tags import Asn1Error
from bcir.tests.test_asn1_cgen import _ARENA, _CC, _RUNTIME_C, _schema_codec, _types

# --- the order, over many element types -----------------------------------------------------------

#: Element types whose own encodings and places differ in every way there is: bits alone, octets that are aligned or not, and
#: twice in one element, with a tail that puts the next one at any bit; a padding that is first within an inner set; an
#: extension after its presence bits, a set within a set, or within an open type, a type that holds sets of itself.
_ELEMENTS = {
    "bits": "SET OF BOOLEAN",
    "octet": "SET OF INTEGER (0..255)",
    "signed": "SET OF INTEGER (-2147483648..2147483647)",
    "wide": "SET OF INTEGER (0..70000)",
    "strings": "SET OF OCTET STRING",
    "short": "SET OF OCTET STRING (SIZE (0..5))",
    "named": "SET OF BIT STRING",
    "text": "SET OF IA5String (SIZE (0..9))",
    "later": "SET OF SEQUENCE { a INTEGER (0..7), ..., b INTEGER (0..255) OPTIONAL, c BOOLEAN OPTIONAL }",
    "padded": """SET OF SEQUENCE {
        f BOOLEAN, a INTEGER (0..7) OPTIONAL, o OCTET STRING OPTIONAL, z BOOLEAN }""",
    "twice": "SET OF SEQUENCE { f BOOLEAN, o OCTET STRING, p OCTET STRING, z BIT STRING (SIZE (0..7)) }",
    "choice": "SET OF CHOICE { a BOOLEAN, b INTEGER (0..65535), c OCTET STRING, ..., d INTEGER (0..3) }",
    "sets": "SET OF SET OF INTEGER (0..1000)",
    "within": """SEQUENCE { l BOOLEAN, e INTEGER (0..511), s SET OF SEQUENCE {
        k INTEGER (0..3), t SET OF SEQUENCE { m INTEGER (0..15), u OCTET STRING OPTIONAL } } }""",
    "counted": "SET OF SET (SIZE (1..2)) OF SEQUENCE { u OCTET STRING, z BIT STRING (SIZE (0..7)) }",
    "added": """SEQUENCE { k BOOLEAN, ..., s SET OF INTEGER (0..300),
        [[ t SET OF OCTET STRING OPTIONAL, u INTEGER (0..7) ]] }""",
    "sized": "SET (SIZE (0..6)) OF INTEGER (0..300)",
    "grown": "SET (SIZE (0..2, ...)) OF INTEGER (0..300)",
    "lists": "SET OF SEQUENCE OF INTEGER (0..300)",
    "tree": "Tree",
}
_TREE = "Tree ::= SEQUENCE { n INTEGER (0..63), s SET OF Tree OPTIONAL, o OCTET STRING OPTIONAL }"


def _choice_of(names) -> str:
    alternatives = ", ".join(f"{name} {_ELEMENTS[name]}" for name in names)
    return (
        f"M DEFINITIONS AUTOMATIC TAGS ::= BEGIN\nX ::= CHOICE {{ {alternatives} }}\n{_TREE}\nEND"
    )


def _reads(kind, data: bytes, rule: str) -> bool:
    try:
        tool.decode(kind, data, rule)
    except Asn1Error:
        return False
    return True


def _in_the_oracles_order(names, seed: int, count: int) -> None:
    """The generated codecs of a CHOICE of `names` write what the oracle writes of `count` values of each, and read the
    elements in the order drawn (as BASIC-OER and BASIC-PER send them) where the oracle does."""
    text = _choice_of(names)
    kind = _types(text)["X"]
    rng = random.Random(seed)
    values = [
        (name, random_value(alternative.type, rng, budget=Budget(items=rng.choice((2, 3, 6, 12)))))
        for name, alternative in zip(names, kind.alternatives)
        for _ in range(count)
    ]
    run = _schema_codec(text, "X", [cgen.COER, cgen.UPER, cgen.APER], values, sanitize=True)
    given = {"coer": "boer", "uper": "buper", "aper": "baper"}
    lines, wanted, read = [], [], {True: 0, False: 0}
    for index, value in enumerate(values):
        for rule in given:
            octets = tool.encode(kind, value, rule)
            lines.append(f"enc {rule} {index}")
            wanted.append(f"OK {octets.hex()}")
            for data in (octets, tool.encode(kind, value, given[rule])):
                verdict = _reads(kind, data, rule)
                read[verdict] += 1
                lines.append(f"dec {rule} {_ARENA} {data.hex()}")
                wanted.append(data.hex() if verdict else "ERR 3")
    assert min(read.values()) >= len(names) * count // 4, read
    if run is None:
        return
    for line, want, got in zip(lines, wanted, run(lines)):
        if line.startswith("dec") and got.startswith("OK "):
            got = got.split()[2]
        assert got == want, (line[:300], want[:300], got[:300])


def test_elements_of_one_field_are_in_the_oracles_order():
    names = (
        "bits",
        "octet",
        "signed",
        "wide",
        "strings",
        "short",
        "named",
        "text",
        "sized",
        "grown",
    )
    _in_the_oracles_order(names, 1, 24)


def test_elements_of_several_fields_are_in_the_oracles_order():
    _in_the_oracles_order(("later", "padded", "twice", "choice", "lists"), 2, 60)


def test_sets_within_sets_are_in_the_oracles_order():
    _in_the_oracles_order(("sets", "within", "counted", "added", "tree"), 3, 60)


# --- a relay: BER in, whatever its order ----------------------------------------------------------

_RELAY = """M DEFINITIONS AUTOMATIC TAGS ::= BEGIN
X ::= CHOICE { many SEQUENCE { f BOOLEAN, s SET OF INTEGER (0..100000) }, tree Node, long Some }
Node ::= SEQUENCE { n INTEGER (0..255), s SET OF Node OPTIONAL }
Some ::= SET OF CHOICE { o OCTET STRING, n INTEGER (0..255) }
Alone ::= SEQUENCE OF INTEGER (0..100000)
END"""

#: What the relay counts, by the function it is counted in: the element encodings, the comparisons with the octets that they can
#: read, and the octets moved within DER's output.
_COUNTED = {
    "t_coer_enc_Node": "t_counted[0]++;",
    "t_uper_enc_Node": "t_counted[0]++;",
    "t_aper_enc_Node": "t_counted[0]++;",
    "t_der_enc_Node": "t_counted[0]++;",
    "t_cmp_own": "t_counted[1]++;"
    " t_counted[2] += (a->end - a->at < b->end - b->at ? a->end - a->at : b->end - b->at) / 8u;",
    "t_der_below": "t_counted[1]++; { const size_t p = t_der_size(x), q = t_der_size(y); t_counted[2] += p < q ? p : q; }",
    "t_der_reverse": "t_counted[3] += (size_t)(b - a);",
}

_RELAY_C = r"""#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "t_codec.h"
extern unsigned long long t_counted[4];
static int enc(const char *rule, const t_X *v, uint8_t *out, size_t cap, size_t *len) {
  if (!strcmp(rule, "coer")) return t_coer_encode_X(v, out, cap, len);
  if (!strcmp(rule, "uper")) return t_uper_encode_X(v, out, cap, len);
  if (!strcmp(rule, "aper")) return t_aper_encode_X(v, out, cap, len);
  return t_der_encode_X(v, out, cap, len);
}
int main(void) { /* a line: the path of a BER message, a rule, and the room its encoder has */
  static char line[4096], path[4000], rule[16];
  while (fgets(line, sizeof line, stdin)) {
    const size_t most = (size_t)1 << 26;
    unsigned long room;
    size_t n, len = 0, k;
    uint8_t *in, *out;
    FILE *f;
    t_arena a = {0};
    t_X v;
    int st;
    if (sscanf(line, "%3999s %15s %lu", path, rule, &room) != 3 || !(f = fopen(path, "rb"))) return 2;
    fseek(f, 0, SEEK_END);
    n = (size_t)ftell(f);
    rewind(f);
    in = malloc(n + 1u);
    out = malloc(room ? room : 1u); /* no octet more, so that a sanitizer sees a write past it */
    a.base = malloc(most);
    a.cap = most;
    if (!in || !out || !a.base || fread(in, 1, n, f) != n) return 2;
    fclose(f);
    st = t_der_decode_X(in, n, &v, &a);
    if (st != 0) { printf("ERR in %d\n", st); return 0; }
    memset(t_counted, 0, sizeof t_counted);
    st = enc(rule, &v, out, room, &len);
    if (st != 0) {
      printf("ERR %d\n", st);
    } else {
      printf("OK %llu %llu %llu %llu ", t_counted[0], t_counted[1], t_counted[2], t_counted[3]);
      for (k = 0; k < len; k++) printf("%02x", out[k]);
      puts("");
    }
    free(in); free(out); free(a.base);
  }
  return 0;
}
"""

_RULES = ("coer", "uper", "aper", "der")


class _Relay:
    """The relay compiled, with a directory for its messages."""

    def __init__(self, tmp: str):
        out = cgen.generate(
            _types(_RELAY), ["X"], prefix="t_", rules=[cgen.COER, cgen.UPER, cgen.APER, DER]
        )
        source = out.source
        for name, statement in _COUNTED.items():
            source, found = re.subn(
                rf"(static (?:int|void) {name}\([^;{{]*\) \{{[^\n]*\n)",
                lambda at, statement=statement: f"{at[1]}  {statement}\n",
                source,
            )
            assert found == 1, (name, found)
        counted = "extern unsigned long long t_counted[4];\nunsigned long long t_counted[4];\n"
        at = source.index("\n", source.rindex("#include")) + 1
        source = source[:at] + counted + source[at:]
        self.tmp, self.messages = tmp, 0
        for name, body in (
            (out.header_name, out.header),
            ("t_codec.c", source),
            ("main.c", _RELAY_C),
        ):
            with open(os.path.join(tmp, name), "w", encoding="utf-8", newline="\n") as f:
                f.write(body)
        cc, extra = _CC, []
        if os.environ.get("BCIR_THOROUGH") == "1":
            from bcir.tests.test_gen_c import _sanitizing_compiler

            extra = ["-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all"]
            cc = _sanitizing_compiler(tuple(extra))
            assert cc, (
                "no compiler here runs a program under ASan and UBSan; the thorough tier needs one"
            )
        self.binary = os.path.join(tmp, "relay")
        built = subprocess.run(
            [cc, *extra, "-std=c11", "-O1", "-Wall", "-Wextra", "-Werror", "-DT_MAX_DEPTH=64",
             "-I", tmp, "-I", _RUNTIME_C, os.path.join(tmp, "main.c"), os.path.join(tmp, "t_codec.c"),
             *(os.path.join(_RUNTIME_C, n) for n in out.links), "-o", self.binary],
            capture_output=True, text=True, timeout=600,
        )  # fmt: skip
        assert built.returncode == 0, built.stderr[-3000:]

    def message(self, octets: bytes) -> str:
        self.messages += 1
        path = os.path.join(self.tmp, f"m{self.messages}")
        with open(path, "wb") as f:
            f.write(octets)
        return path

    def run(self, asked) -> list[str]:
        lines = "".join(f"{path} {rule} {room}\n" for path, rule, room in asked)
        ran = subprocess.run(
            [self.binary], input=lines, capture_output=True, text=True, timeout=600
        )
        assert ran.returncode == 0, ran.stderr[-3000:]
        return ran.stdout.splitlines()


def _tlv(tag: int, contents: bytes) -> bytes:
    size = len(contents)
    if size < 128:
        return bytes((tag, size)) + contents
    octets = size.to_bytes((size.bit_length() + 7) // 8, "big")
    return bytes((tag, 0x80 | len(octets))) + octets + contents


def _number(tag: int, value: int) -> bytes:
    return _tlv(tag, value.to_bytes(value.bit_length() // 8 + 1, "big"))


def _message(value) -> bytes:
    """`value` of `X` in BER, a SET OF in the order it is given in."""
    name, held = value
    if name == "many":
        numbers = b"".join(_number(2, n) for n in held["s"])
        return _tlv(0xA0, _tlv(0x80, b"\xff" if held["f"] else b"\0") + _tlv(0xA1, numbers))
    if name == "long":
        return _tlv(
            0xA2, b"".join(_tlv(0x80, v) if how == "o" else _number(0x81, v) for how, v in held)
        )

    def node(tag: int, of) -> bytes:
        below = b"".join(node(0x30, n) for n in of.get("s", ()))
        return _tlv(tag, _number(0x80, of["n"]) + (_tlv(0xA1, below) if "s" in of else b""))

    return node(0xA1, held)


def test_a_set_past_16k_elements_is_sorted_over_its_fragments():
    """X.691 11.9.3.8 cuts a list of 16K elements or more into fragments, and 22.1 orders the whole: BER brings the elements
    in any order, and each rule's encoder writes the oracle's octets, a length between the fragments, none of them moved
    with an element."""
    kind = _types(_RELAY)["X"]
    rng = random.Random(4)
    values = []
    for n in (2, 16383, 16384, 16385, 40000, 65536, 65537):
        numbers = [rng.randrange(100001) for _ in range(n)]
        orders = [numbers, sorted(numbers, reverse=True)]
        orders += [sorted(numbers)] if n == 16385 else []
        values += [("many", {"f": bool(n % 2), "s": s}) for s in orders]
    wanted = [[tool.encode(kind, value, rule) for rule in _RULES] for value in values]
    if _CC is None:
        return
    with tempfile.TemporaryDirectory() as tmp:
        relay = _Relay(tmp)
        asked = [
            (path, rule, 1 << 22)
            for path in (relay.message(_message(value)) for value in values)
            for rule in _RULES
        ]
        got = [line.split()[-1] for line in relay.run(asked)]
    for (path, rule, _), want, octets in zip(asked, (w for row in wanted for w in row), got):
        assert octets == want.hex(), (os.path.basename(path), rule, len(octets), octets[:80])


def _chain(depth: int, order: int) -> dict:
    """A node with two below it, one of them with two below it, and so on, `depth` levels: 2 * depth + 1 nodes."""
    node = {"n": 7}
    for level in range(depth):
        leaf = {"n": 3 + level}
        node = {"n": 200 - level, "s": [node, leaf][::order]}
    return node


def _log2(n: int) -> int:
    return max(1, (n - 1).bit_length())


def _in_order(kind, value, rule: str, octets: bytes) -> bool:
    """Whether the sets of `value` are given in the order that `octets`, its encoding by `rule`, has them in."""
    given = {"coer": "boer", "uper": "buper", "aper": "baper"}
    return (tool.encode(kind, value, given[rule]) if rule in given else _message(value)) == octets


def test_a_sort_costs_what_the_size_of_a_set_allows():
    """What a peer sends cannot make an encoder's work grow past its size. A node of a tree is encoded once where every set is
    in its order, and at most twice where one is not, at 40 levels as at two. The n elements of a set are ordered with n - 1
    comparisons where they are in order, and n log n more where they are not (n log^2 n for DER, whose elements are moved
    within the output). No comparison reads more than the shorter of the two, so that long elements with one
    beginning are read once for each merge that they are in."""
    kind = _types(_RELAY)["X"]
    trees = [("tree", _chain(depth, order)) for depth in (1, 2, 11, 40) for order in (1, -1)]
    n = 5000
    ordered = [3 * i for i in range(n)]
    sets = [
        ("many", {"f": True, "s": numbers})
        for numbers in (ordered, ordered[::-1], ordered[n // 2 :] + ordered[: n // 2], [9] * n)
    ]
    rng = random.Random(5)
    held = [("n", 9)] * n
    for at, last in zip(rng.sample(range(n), 8), (5, 3, 8, 1, 7, 2, 6, 4)):
        held[at] = ("o", bytes(2999) + bytes((last,)))
    sets.append(("long", held))
    asked = []
    for value in (*trees, *sets):
        for rule in _RULES:
            octets = tool.encode(kind, value, rule)
            asked.append((value, rule, octets, _in_order(kind, value, rule, octets)))
    assert {in_order for *_, in_order in asked} == {False, True}
    if _CC is None:
        return
    with tempfile.TemporaryDirectory() as tmp:
        relay = _Relay(tmp)
        paths = {id(value): relay.message(_message(value)) for value in (*trees, *sets)}
        lines = relay.run([(paths[id(value)], rule, 1 << 22) for value, rule, *_ in asked])
    rounds = _log2(n)
    for ((name, value), rule, octets, in_order), line in zip(asked, lines):
        line = line.split()
        assert line[0] == "OK" and line[-1] == octets.hex(), (name, rule, line[:6])
        nodes, comparisons, read, moved = map(int, line[1:5])
        if name == "tree":
            there = 2 * str(value).count("'s'") + 1
            most = there if in_order or rule == "der" else 2 * there
            assert there <= nodes <= most, (there, rule, nodes, in_order)
            continue
        if in_order:
            assert (comparisons, moved) == (n - 1, 0), (name, rule, comparisons, moved)
        most = 2 + (rounds**2 if rule == "der" else rounds)
        assert comparisons <= n * most, (name, rule, comparisons, n * most)
        assert read <= len(octets) * most, (name, rule, read, len(octets) * most)
        assert moved <= (2 * len(octets) * rounds**2 if rule == "der" else 0), (rule, moved)


#: The octets of a message of `X` before the one that its set begins in: a tag, a BOOLEAN and a count for COER; the bits of an
#: index, a BOOLEAN and a count for PER, the count octet-aligned in the aligned variant.
_BEFORE = {
    "many": {"coer": 1 + 1 + 2, "uper": (2 + 1 + 8) // 8, "aper": 2},
    "long": {"coer": 1 + 2, "uper": (2 + 8) // 8, "aper": 2},
}


def test_an_encoder_takes_the_room_its_header_names():
    """An encoder allocates nothing, and needs no room but its encoding's where every SET OF is given in its order. Where one is
    not, COER's and PER's take sixteen octets for each element of a set of two or more while it is written, behind what is
    written, and the set's own encoding once more; DER's takes none. With an octet less the answer is `ERR 1`, and nothing
    is written past the room there is."""
    for rule in (cgen.COER, cgen.UPER, cgen.APER, DER):
        for root in ("X", "Alone"):
            header = cgen.generate(_types(_RELAY), [root], prefix="t_", rules=[rule]).header
            said = "sixteen octets for each element" in header
            assert said == (root == "X" and rule != DER), (rule, root)
    kind = _types(_RELAY)["X"]
    many = ([5], [5, 9], [9, 5], [9, 9], [70000, 300, 2, 1], [1, 2, 300, 70000], [4, 4, 3, 4])
    a, b, c = ("o", b"abc"), ("n", 4), ("o", b"")
    cases = [("many", {"f": True, "s": held}, held) for held in many]
    cases += [("long", held, held) for held in ([a], [c, a, b], [b, a, c], [a, a, a], [b, c, c, a])]
    if _CC is None:
        return
    with tempfile.TemporaryDirectory() as tmp:
        relay = _Relay(tmp)

        def least(value, rule: str, want: int) -> None:
            octets = tool.encode(kind, value, rule)
            path = relay.message(_message(value))
            answers = relay.run([(path, rule, room) for room in range(want + 3)])
            assert answers[:want] == ["ERR 1"] * want, (rule, value, want, answers[-4:])
            for line in answers[want:]:
                assert line.startswith("OK ") and line.endswith(" " + octets.hex()), (rule, value)

        sorted_ = 0
        for name, value, held in cases:
            for rule in _RULES:
                octets = tool.encode(kind, (name, value), rule)
                want = len(octets)
                if rule != "der" and not _in_order(kind, (name, value), rule, octets):
                    want += 16 * len(held) + len(octets) - _BEFORE[name][rule]
                    sorted_ += 1
                least((name, value), rule, want)
        assert sorted_ == 5 * 3, sorted_
        # Two sets of two within one of two, and none in its order: the most room is taken when the second of them ends. There
        # are its octets, those before them, a copy of its own, its table and the outer one's. The first has given its back.
        below = [{"n": 9}, {"n": 3}]
        tree = {"n": 1, "s": [{"n": 5, "s": below}, {"n": 2, "s": below}]}
        assert tool.encode(kind, ("tree", tree), "coer").hex() == (
            "818001010280020102000300098005010200030009"
        )
        for rule, before, own in (("coer", 17, 4), ("uper", 8, 4), ("aper", 13, 4)):
            least(("tree", tree), rule, before + 2 * own + 2 * 32)
        least(("tree", tree), "der", len(tool.encode(kind, ("tree", tree), "der")))

#!/usr/bin/env python3
"""IF-1, IF-4: the generated C of 3GPP's protocols, and of ITU-T's and ETSI's, held to the oracle on random values.

    python3 tools/asn1/codecs.py --sources DIR                     # every protocol, as CI does
    python3 tools/asn1/codecs.py --sources DIR --only ts38413      # one of them
    python3 tools/asn1/codecs.py --sources DIR --only ts36459 --sanitize   # under ASan and UBSan

`DIR` holds the corpus's fetched sources (`tools/asn1/corpus.py --sources DIR --fetch`). For each protocol
of `PROTOCOLS`, `bcir.asn1.cgen` compiles every type of its modules for the rule that the specification
names, BASIC-PER or BER, not its PDUs alone: a PDU carries its messages and their elements in open types, and
an open type whose octets do not decode stays octets, so a wrong element would not show in the PDU. A type
that `cgen` does not compile is a finding. The C writes the canonical form, CANONICAL-PER or DER, and has two
decoders: one of the rule that a peer writes by, and one of the canonical form alone. What is held, of every
type that has a value:

- **Out.** Random values (`bcir.asn1.generate`), given to the C encoder as C constants, are written as the
  oracle writes them. An open type is given as the value that it contains, and the encoder writes that.
- **In.** The oracle's octets, read by the C decoder into memory that holds other octets than zeros, are
  written again as they came; and as many open types are read as values (X.682 10.19) as on the oracle.
- **Damage.** Of octets that were changed, cut short or added to, the same: read by both, as many open types
  as values, and written again alike, or refused by both. Octets cut short are refused as cut short, and an
  octet after the value as malformed.
- **Other spellings.** What X.690 lets a sender of BER choose, a length in more octets than it needs or
  indefinite, and each spelling that a reader of BASIC-PER has for the same value (`bcir.asn1.per` lists them,
  `bcir.tests.asn1_per_sender` writes them, within open types too), is read as that value; and by the decoder
  of the canonical form it is refused, or left in its open type as octets, as on the oracle.
- **The next version.** Of a protocol with one alternative and one item more in each type that has an extension
  marker, a value is read and sent on by the oracle of this version, and is the same value to the next one, less
  the components that this one does not know (X.680 6, 7.1). The C, which has a value for such an alternative and
  such an item (`cgen.generate(..., later=True)`), sends on the same octets.

What is not held: a type whose table has no row to take a value from. What an OCTET STRING contains (X.682 11)
is octets to the C, and its type is held on its own. A number that the C has no room for, one past 64 bits of
an INTEGER with a bound, is read by the C as its limit and is not given to it to write; the line says how many
there were. A source of another body than 3GPP that has a module that compiles and is not among the protocols is
in `NOT_HELD`, with the reason: its modules are read all the same, for the protocols that import them.

Each protocol has a line, with the number of its findings, and each of the first of them one of its own. The
exit code is 1 when there is one, and 2 when the check could not run: no compiler, or no sources.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import multiprocessing
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from bcir.asn1 import cgen, tool  # noqa: E402
from bcir.asn1.admit import canonical, violations  # noqa: E402
from bcir.asn1.generate import GenerationRefused, random_value  # noqa: E402
from bcir.asn1.length import encode_length  # noqa: E402
from bcir.asn1.schema import (  # noqa: E402
    RESOLVED_SUFFIX,
    Contained,
    Later,
    as_contained,
    as_octets,
)
from bcir.asn1.tags import Asn1Error, encode_tag  # noqa: E402
from bcir.asn1.tlv import decode_one  # noqa: E402
from bcir.frontends.asn1 import Asn1SemanticError, Asn1SyntaxError  # noqa: E402
from bcir.frontends.asn1 import corpus as C  # noqa: E402
from bcir.tests.asn1_c_codecs import OF_LATER, as_canonical  # noqa: E402
from bcir.tests.asn1_per_sender import BEYOND, LEFT, Sender  # noqa: E402
from bcir.tests.asn1_random_schemas import known, later_version  # noqa: E402

#: Each protocol by its source in the corpus, and the encoding rule that its specification names: BASIC-PER,
#: aligned or unaligned, or BER.
PROTOCOLS = {
    "ts24080": "ber",
    "ts25413": "baper",
    "ts25423": "baper",
    "ts25433": "baper",
    "ts25453": "baper",
    "ts25469": "baper",
    "ts29002": "ber",
    "ts29078": "ber",
    "ts33128": "ber",
    "ts36331": "buper",
    "ts36413": "baper",
    "ts36423": "baper",
    "ts36443": "baper",
    "ts36444": "baper",
    "ts36455": "baper",
    "ts36459": "baper",
    "ts37355": "buper",
    "ts37473": "baper",
    "ts37483": "baper",
    "ts38331": "buper",
    "ts38413": "baper",
    "ts38423": "baper",
    "ts38455": "baper",
    "ts38473": "baper",
    # What ITU-T and ETSI publish as files: remote operations and TCAP, which MAP and CAP are written in, and
    # the ITS messages (the Common Data Dictionary, CAM and DENM), in unaligned PER.
    "x880": "ber",
    "q773": "ber",
    "etsi-its": "buper",
}

#: The sources of the other bodies that have a module that compiles and no protocol here, each with the reason.
NOT_HELD = {
    "q775": "its modules define classes of the notation, and no type",
    "etsi101671": (
        "Password-Name holds an OBJECT IDENTIFIER to one value. No rule sees that, and the checker alone holds "
        "a value to it (LangRef 17): the C reads another, where this check expects every violation refused"
    ),
}

#: The canonical form of each of these rules, which is what the generated C writes.
_WRITES = {"ber": "der", "baper": "aper", "buper": "uper"}
_RUNTIME = os.path.join(ROOT, "runtime", "c")
_FLAGS = ("-std=c11", "-O0", "-Wall", "-Wextra", "-Werror", "-Wno-unused-function")
_SANITIZE = ("-fsanitize=address,undefined", "-fno-sanitize-recover=all")
_MINUTES = 30  # what one compile, or one run of the C, may take before it is a finding
#: Statuses of the generated C: octets that end inside a value, octets that spell none, a value that the
#: encoder has no octets for, and what no C value carries.
_TRUNC, _MALFORMED, _VALUE, _LIMIT = 2, 3, 4, 5


@dataclasses.dataclass
class Row:
    """What was held of one protocol, and the findings."""

    name: str
    rule: str
    types: int = 0
    values: int = 0
    octets: int = 0
    opened: int = 0
    damaged: int = 0
    read: int = 0
    respelled: int = 0
    relayed: int = 0
    later: int = 0
    source: int = 0
    seconds: float = 0.0
    limit: int = 0
    no_value: list = dataclasses.field(default_factory=list)
    findings: list = dataclasses.field(default_factory=list)

    def text(self) -> str:
        return (
            f"{self.name} {self.rule}: {self.types} types, {self.values} values in {self.octets} octets, "
            f"{self.opened} open types read as values, {self.respelled} spelled in another way, "
            f"{self.damaged} damaged ({self.read} read), {self.relayed} of the next version ({self.later} with an "
            f"alternative or an item of it), {self.source >> 10} KB of C, {self.seconds:.0f} s; "
            f"no value: {', '.join(self.no_value) or 0}; past what C carries: {self.limit}; "
            f"findings: {len(self.findings)}"
        )


# --- a value as the C model has it --------------------------------------------------------------------------------


def _in_c(k, value):
    """`value`, as the oracle has read it, without the value of each open type that has a part in it for which C has
    none (`_fits`): that is the octets that came to C."""
    if k.kind == "seq":
        made = dict(value)
        for m in k.members:
            if m.name in value:
                made[m.name] = _in_c(m.kind, value[m.name])
            typed = value.get(m.name + RESOLVED_SUFFIX) if m.keys else None
            of = _contained(m, value) if typed is not None else None
            if of is not None:
                inner = _in_c(of, {"value": typed} if of.wrapper else typed)
                made[m.name + RESOLVED_SUFFIX] = inner["value"] if of.wrapper else inner
                if not _fits(of, inner):
                    del made[m.name + RESOLVED_SUFFIX]
        return made
    if k.kind == "choice" and not isinstance(value[0], Later):
        return value[0], _in_c(next(m.kind for m in k.members if m.name == value[0]), value[1])
    if k.kind == "seqof":
        return [_in_c(k.element.kind, item) for item in value]
    return value


def _parts(k, value):
    """Every part of `value`, a value of the C type `k`, that is an INTEGER, an ENUMERATED or an open type with a
    table: as (member, the part), a part being None where the open type is not there as a value. And an alternative of
    a later version, as what tells it, with None for its member."""
    if k.kind == "seq":
        for m in k.members:
            if m.name not in value:
                continue
            held = value[m.name]
            if m.keys:
                typed = held.value if isinstance(held, Contained) else None
                typed = value.get(m.name + RESOLVED_SUFFIX, typed)
                yield m, typed
                of = _contained(m, value) if typed is not None else None
                if of is not None:
                    yield from _parts(of, {"value": typed} if of.wrapper else typed)
            else:
                yield from _part(m, held)
    elif k.kind == "choice" and isinstance(value[0], Later):
        yield None, value[0]
    elif k.kind == "choice":
        yield from _part(next(m for m in k.members if m.name == value[0]), value[1])
    elif k.kind == "seqof":
        for item in value:
            yield from _part(k.element, item)


def _part(m, value):
    if m.kind.kind in ("int", "enum"):
        yield m, value
    else:
        yield from _parts(m.kind, value)


def _contained(m, siblings: dict):
    """The C type of what the open type `m` contains beside `siblings`, None for a NULL and where the table
    that C has tells no type."""
    key = tuple(siblings.get(g.name) for g in m.governing)
    return next((m.contained[sel - 1] for of, sel in m.keys if of == key), None)


def _opened(k, value) -> int:
    """How many open types in `value` are there as values, at any depth, among those that C resolves."""
    return sum(1 for m, part in _parts(k, value) if m and m.keys and part is not None)


def _typed(k, value):
    """`value`, which the oracle read, as C writes it again: from the value that an open type contains where C
    has read it as one, and not from the octets that came. They are the same but where a later version wrote
    them, whose additions this one passes over."""
    if k.kind == "seq":
        held = {m.name: _typed(m.kind, value[m.name]) for m in k.members if m.name in value}
        for m in k.members:
            if m.keys and m.name + RESOLVED_SUFFIX in value:
                inner, of = value[m.name + RESOLVED_SUFFIX], _contained(m, value)
                if of is not None:
                    inner = (
                        _typed(of, {"value": inner})["value"] if of.wrapper else _typed(of, inner)
                    )
                held[m.name] = Contained(inner)
        return held
    if k.kind == "choice" and not isinstance(value[0], Later):
        return value[0], _typed(next(m.kind for m in k.members if m.name == value[0]), value[1])
    if k.kind == "seqof":
        return [_typed(k.element.kind, item) for item in value]
    return value


def _fits(k, value) -> bool:
    """Whether C has a value for each part of `value`: a number that the C type of an INTEGER or an ENUMERATED holds,
    and of what a later version added an index that it has the bits for (`cgen._later_items`)."""
    for m, part in _parts(k, value):
        if m is None:
            low, end, part = 0, 1 << 64, part.key if isinstance(part.key, int) else 0
        elif m.keys:
            continue
        elif isinstance(part, Later):
            low, end, part = 0, 1 << 14, part.key
        elif m.kind.kind == "enum" and m.kind.extensible:  # whose last numbers are such indices
            low, end = cgen._ctype_range(m.kind.ctype)[0], cgen._later_items(m.kind)[1]
        else:
            low, end = cgen._ctype_range(m.kind.ctype)
            end += 1
        if not low <= part < end:
            return False
    return True


# --- the driver -----------------------------------------------------------------------------------------------------


def _counters(model, prefix: str) -> tuple[str, dict]:
    """C functions that count the open types a decoded value has as values, one for each struct that can have
    one: their text, and each struct's function by its C name."""
    reach: set[str] = set()
    structs = [c for c in model.structs() if c.kind in ("seq", "choice", "seqof")]

    def held(c):
        for m in c.members + ([c.element] if c.element is not None else []):
            yield m.kind
            yield from (t for t in m.contained if t is not None)

    moved = True
    while moved:
        moved = False
        for c in structs:
            if c.cname not in reach and (
                any(m.keys for m in c.members) or any(k.cname in reach for k in held(c))
            ):
                reach.add(c.cname)
                moved = True
    names = {name: f"opened_{name}" for name in reach}
    out = [
        f"static unsigned long {names[c.cname]}(const {prefix}{c.cname} *v);\n"
        for c in structs
        if c.cname in reach
    ]

    def of(m, at: str) -> str:
        if m.kind.kind not in ("seq", "choice", "seqof") or m.kind.cname not in reach:
            return ""
        return f"n += {names[m.kind.cname]}({at if m.pointer else '&' + at});"

    for c in structs:
        if c.cname not in reach:
            continue
        body = []
        if c.kind == "seq":
            for m in c.members:
                code = of(m, f"v->{m.field}")
                if m.keys:
                    cases = "".join(
                        f" case {sel}u: n += {names[t.cname]}(v->{m.field}_val.{t.cname}); break;"
                        for sel, t in enumerate(m.contained, 1)
                        if t is not None and t.cname in reach
                    )
                    code = f"if (v->{m.field}_sel) {{ n++; switch (v->{m.field}_sel) {{{cases} default: break; }} }}"
                if code:
                    body.append(
                        f"  if (v->has_{m.field}) {{ {code} }}\n" if m.optional else f"  {code}\n"
                    )
        elif c.kind == "choice":
            body.append("  switch (v->tag) {\n")
            for i, m in enumerate(c.members):
                if code := of(m, f"v->u.{m.field}"):
                    body.append(f"  case {i}u: {code} break;\n")
            body.append("  default: break;\n  }\n")
        else:
            body.append(
                f"  size_t i;\n  for (i = 0; i < v->n; i++) {{ {of(c.element, 'v->v[i]')} }}\n"
            )
        out.append(
            f"static unsigned long {names[c.cname]}(const {prefix}{c.cname} *v) {{\n"
            f"  unsigned long n = 0;\n{''.join(body)}  return n;\n}}\n"
        )
    return "".join(out), names


_MAIN = r"""
static int nibble(char c) {
  return c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : -1;
}
/* One line a request: `e V` writes value V; `d T HEX` reads a value of type T from HEX, `-` for none, as a peer
   may write it, and writes it again; and `d!T HEX` reads the canonical form alone. */
int main(void) {
  static char line[LINE];
  uint8_t *out = malloc(LINE), *room = malloc(ROOM);
  if (out == NULL || room == NULL) return 3;
  while (fgets(line, sizeof line, stdin)) {
    char *at = line + 2;
    size_t len = 0, k;
    unsigned long i = strtoul(at, &at, 10), opened = 0;
    int st;
    if (line[0] == 'e') {
      if (i >= sizeof VALUES / sizeof *VALUES) return 4;
      st = TYPES[VALUES[i].type].enc(VALUES[i].value, out, LINE, &len);
    } else {
      size_t n = 0;
      uint8_t *in, *value;
      P_arena a;
      if (i >= sizeof TYPES / sizeof *TYPES || *at++ != ' ') return 4;
      in = malloc(strlen(at) / 2 + 1);
      value = malloc(TYPES[i].size);
      if (in == NULL || value == NULL) return 3;
      for (; nibble(at[0]) >= 0 && nibble(at[1]) >= 0; at += 2) in[n++] = (uint8_t)(nibble(at[0]) << 4 | nibble(at[1]));
      if (*at != '-' && *at != '\n') return 4;
      if (n == 0) { free(in); in = malloc(1); } else in = realloc(in, n);
      if (in == NULL) return 3;
      memset(value, 0xA5, TYPES[i].size);
      a.base = room; a.cap = ROOM; a.used = 0;
      st = (line[1] == '!' ? TYPES[i].strict : TYPES[i].dec)(in, n, value, &a);
      if (st == 0) {
        opened = TYPES[i].opened(value);
        st = (line[1] == '!' ? TYPES[i].enc : TYPES[i].send)(value, out, LINE, &len);
        if (st != 0) printf("UNWRITABLE ");
      }
      free(in);
      free(value);
    }
    if (st != 0) printf("ERR %d", st);
    else printf("OK %lu ", opened);
    for (k = 0; st == 0 && k < len; k++) printf("%02x", out[k]);
    puts("");
    fflush(stdout); /* so that the line that a crash comes after is known */
  }
  free(out);
  free(room);
  return ferror(stdin) || ferror(stdout) ? 3 : 0;
}
"""


def _driver(
    model, source, rule: str, roots: list[str], decls: str, values: list[tuple[int, str]]
) -> str:
    """The C program that reads and writes values of `roots` as its standard input asks."""
    P, writes = model.prefix, _WRITES[rule]
    peers, strict = ("decode", "decode_der") if rule == "ber" else ("decode_basic", "decode")
    sends = "encode" if rule == "ber" else "encode_basic"  # what a peer's octets had, as it came
    counters, names = _counters(model, P) if rule != "ber" else ("", {})
    out = ["#include <stdio.h>\n#include <stdlib.h>\n#include <string.h>\n#include <math.h>\n"]
    out.append(f'#include "{source.header_name}"\n')
    out.append("#define LINE (1u << 22)\n#define ROOM (1u << 26)\n" + counters)
    out.append("static unsigned long none(const void *v) { (void)v; return 0; }\n")
    rows = []
    for i, root in enumerate(roots):
        T = model.root_type(root).cname
        out += (
            f"static int {name}{i}(const void *v, uint8_t *o, size_t c, size_t *n) "
            f"{{ return {P}{writes}_{entry}_{T}((const {P}{T} *)v, o, c, n); }}\n"
            for name, entry in (("e", "encode"), ("r", sends))
        )
        for name, entry in (("d", peers), ("s", strict)):
            out.append(
                f"static int {name}{i}(const uint8_t *in, size_t n, void *v, {P}arena *a) "
                f"{{ return {P}{writes}_{entry}_{T}(in, n, ({P}{T} *)v, a); }}\n"
            )
        opened = "none"
        if T in names:
            opened = f"o{i}"
            out.append(
                f"static unsigned long o{i}(const void *v) {{ return {names[T]}((const {P}{T} *)v); }}\n"
            )
        rows.append(f"{{e{i}, r{i}, d{i}, s{i}, {opened}, sizeof({P}{T})}}")
    out.append(
        "static const struct {\n  int (*enc)(const void *, uint8_t *, size_t, size_t *);\n"
        "  int (*send)(const void *, uint8_t *, size_t, size_t *);\n"
        f"  int (*dec)(const uint8_t *, size_t, void *, {P}arena *);\n"
        f"  int (*strict)(const uint8_t *, size_t, void *, {P}arena *);\n"
        "  unsigned long (*opened)(const void *);\n  size_t size;\n} TYPES[] = {\n"
        + ",\n".join(rows)
        + "\n};\n"
    )
    out.append(decls)
    out.append(
        "static const struct { unsigned type; const void *value; } VALUES[] = {\n"
        + ",\n".join(f"{{{t}u, &{name}}}" for t, name in values)
        + "\n};\n"
    )
    out.append(_MAIN.replace("P_arena", f"{P}arena"))
    return "".join(out)


# --- the differential -----------------------------------------------------------------------------------------------


def _damage(data: bytes, rng: random.Random) -> tuple[str, bytes]:
    """`data` with something wrong, and what: a bit or up to three octets changed, cut short, or longer."""
    how = rng.choice(("bit", "octets", "cut", "more") if data else ("more",))
    if how == "cut":
        return how, data[: rng.randrange(len(data))]
    if how == "more":
        return how, data + bytes([rng.randrange(256)])
    out = bytearray(data)
    for _ in range(1 if how == "bit" else rng.randint(1, 3)):
        at = rng.randrange(len(out))
        out[at] = out[at] ^ (1 << rng.randrange(8)) if how == "bit" else rng.randrange(256)
    return how, bytes(out)


def _respelled(data: bytes, rng: random.Random) -> bytes:
    """The DER `data` with lengths as BER lets a sender write them (X.690 8.1.3): indefinite, or in more
    octets than the fewest."""

    def spell(tlv) -> bytes:
        tag, body = encode_tag(tlv.tag), tlv.content
        if tlv.constructed:
            body = b"".join(spell(child) for child in tlv.children)
            if rng.random() < 0.4:
                return tag + b"\x80" + body + b"\x00\x00"
        if rng.random() < 0.4:
            octets = (len(body).bit_length() + 7) // 8 + 1
            return tag + bytes([0x80 | octets]) + len(body).to_bytes(octets, "big") + body
        return tag + encode_length(len(body)) + body

    return spell(decode_one(data))


def _oracle(model, root: str, data: bytes, reading: str) -> str:
    """What the C is to say of `data`, in the driver's words: read under `reading` and written again in the
    canonical form as the oracle does, or `ERR`, with the status where it is known.

    The generated decoders hold each value to the constraints of its type, which the oracle's X.690 decoders
    leave to `admit`: there its word is asked as well. Two things that the oracle reads are past what C reads: a
    number that its C type does not hold, or an index of a later version (`_fits`); and in DER, where no value of this
    version has one, a component of a later version. And BER and BASIC-PER are read where the canonical form has no
    octets, for a time in another syntax, or in BER for what is no DER in an open type or in an alternative of a later
    version: the encoder refuses what was read."""
    kind, c, writes = model.types[root], model.root_type(root), _WRITES.get(reading, reading)
    try:
        value = tool.decode(kind, data, reading)
    except Asn1Error:
        return "ERR"
    if writes == "der":
        for found in violations(kind, value):
            if not any(words in found for words in OF_LATER):
                return "ERR"
    held = _in_c(c, {"value": value} if c.wrapper else value)
    if not _fits(c, held):
        return f"ERR {_LIMIT}"
    typed = _typed(c, held)
    if writes != "der":
        # What a peer sent of a later version goes on as it came: by the encoder of BASIC-PER.
        typed = as_canonical(typed)
    try:
        again = tool.encode(kind, typed["value"] if c.wrapper else typed, writes)
    except Asn1Error:
        return f"UNWRITABLE ERR {_VALUE}"
    if reading == "der" and again != data:
        return f"ERR {_LIMIT}"
    return f"OK {_opened(c, held) if writes != 'der' else 0} {again.hex()}"


class _Questions:
    """What the C is asked, line by line, and what it is to answer: over `seeds` values of each root, and
    `damaged` copies of each value's octets, and as many values of each in its next version, `later`."""

    def __init__(self, row: Row, model, seeds: int, damaged: int, damage, later) -> None:
        self.row, self.model, self.damage = row, model, damage
        self.rule, self.writes = row.rule, _WRITES[row.rule]
        self.writer = cgen.ValueWriter(model, self.writes)
        self.values: list[tuple[int, str]] = []  # each value's root and its C constant's name
        self.lines: list[str] = []
        self.answers: list[tuple[str, str, str]] = []  # the root, what was asked, and the answer
        for at, root in enumerate(model.roots):
            rng = random.Random(f"{row.name} {root}")
            for seed in range(seeds):
                try:
                    value = random_value(model.types[root], seed, octets=None)
                except GenerationRefused:
                    row.no_value.append(root)
                    break
                self._value(at, root, seed, value, rng, damaged)
            if later is not None and root not in later:
                row.findings.append(f"{root}: the next version has no such type")
            for seed in range(seeds if later is not None and root in later else 0):
                self._relayed(at, root, seed, later[root])

    def _ask(self, line: str, root: str, what: str, answer: str) -> None:
        self.lines.append(line)
        self.answers.append((root, what, answer))

    def _value(self, at: int, root: str, seed: int, value, rng, damaged: int) -> None:
        row, kind = self.row, self.model.types[root]
        want = tool.encode(kind, value, self.writes)
        row.values += 1
        row.octets += len(want)
        octets = as_octets(kind, value, tool.carrier(self.writes))
        # A value that the C has no room for: it reads the octets as its limit, and is given nothing to write.
        beyond = _oracle(self.model, root, want, self.writes) == f"ERR {_LIMIT}"
        row.limit += beyond
        if beyond:
            pass
        elif self._constant(at, root, value) or self._constant(at, root, octets):
            asked = f"e {len(self.values) - 1}"
            self._ask(asked, root, f"seed {seed}: written", f"OK 0 {want.hex()}")
        else:
            row.findings.append(f"{root}: seed {seed}: C has no constant of it")
        reads = [("whole", want)] + [self.damage(want, rng) for _ in range(damaged)]
        other = self._respelled(kind, value, want, rng)
        if other != want:
            row.respelled += 1
            reads += [("respelled", other), ("respelled and damaged", self.damage(other, rng)[1])]
        for how, data in reads:
            for op, reading in (("d ", self.rule), ("d!", self.writes)):
                answer = _oracle(self.model, root, data, reading)
                if how == "whole" or (how == "respelled" and op == "d "):
                    said = answer.split()[-1] if how == "whole" else self._meant(kind, data)
                    if how == "whole" and beyond:
                        pass  # the limit is the answer
                    elif said != want.hex():
                        row.findings.append(
                            f"{root}: seed {seed}: the oracle does not read its {how} octets"
                        )
                    elif how == "whole" and op == "d ":
                        row.opened += int(answer.split()[1])
                else:
                    row.damaged += 1
                    row.read += answer.startswith("OK")
                if answer == "ERR" and how in ("cut", "more"):
                    answer = f"ERR {_TRUNC if how == 'cut' else _MALFORMED}"
                asked = f"seed {seed}: {how} {op.strip()} {data.hex()[:120]}"
                self._ask(f"{op}{at} {data.hex() or '-'}", root, asked, answer)

    def _relayed(self, at: int, root: str, seed: int, theirs) -> None:
        """A value of `theirs`, the next version of `root`, read and sent on by this one."""
        row, ours, rule = self.row, self.model.types[root], tool.carrier(self.rule)
        sends = "der" if self.rule == "ber" else self.rule
        try:
            value = random_value(theirs, seed, octets=None)
        except GenerationRefused:
            return
        octets = tool.encode(theirs, value, self.writes)
        row.relayed += 1
        try:
            got = tool.decode(ours, octets, self.rule)
            sent = tool.encode(ours, as_contained(ours, got, rule), sends)
            have = canonical(theirs, tool.decode(theirs, sent, sends), tool.carrier(sends))
        except Asn1Error as exc:
            row.findings.append(f"{root}: seed {seed}: of the next version, not sent on: {exc}")
            return
        found = violations(ours, got, rule)
        row.later += any(words in one for one in found for words in OF_LATER)
        if have != canonical(theirs, known(ours, value)):
            said = "of the next version, sent on as another value"
            row.findings.append(f"{root}: seed {seed}: {said}")
        asked = f"seed {seed}: of the next version d {octets.hex()[:120]}"
        answer = _oracle(self.model, root, octets, self.rule)
        self._ask(f"d {at} {octets.hex() or '-'}", root, asked, answer)

    def _respelled(self, kind, value, want: bytes, rng) -> bytes:
        """`value` as a peer may write it."""
        if self.rule == "ber":
            return _respelled(want, rng)
        octets, _taken = Sender(self.writes, rng, LEFT | BEYOND).message(kind, value)
        return octets

    def _meant(self, kind, data: bytes) -> str:
        """What a peer's `data` says, in the canonical form and as the oracle has read it. Not as C has: an open
        type whose type C's tables do not tell is octets in C, and is written again as it came."""
        try:
            value = tool.decode(kind, data, self.rule)
            value = as_contained(kind, value, tool.carrier(self.rule))
            return tool.encode(kind, value, self.writes).hex()
        except Asn1Error:
            return "ERR"

    def _constant(self, at: int, root: str, value) -> bool:
        """`value` as a C constant: not where C has no type for what an open type contains, whose octets are
        given then, nor where a number is past its C type."""
        kept = len(self.writer.decls)
        try:
            self.writer.define(f"value{len(self.values)}", root, value)
        except Asn1Error:
            del self.writer.decls[kept:]
            return False
        self.values.append((at, f"value{len(self.values)}"))
        return True


def _held(
    row: Row, types: dict, cc: str, seeds: int, damaged: int, flags, damage, tamper, later
) -> None:
    roots = []
    for root in types:
        try:
            cgen.CModel(types, [root], "t_", wide=True, later=True)
            roots.append(root)
        except Asn1Error as exc:
            row.findings.append(f"{root}: no codec: {exc}")
    model = cgen.CModel(types, roots, "t_", wide=True, later=True)
    basic, rules = row.rule != "ber", [_WRITES[row.rule]]
    source = cgen.generate(
        types, roots, rules=rules, prefix="t_", wide=True, basic=basic, later=True
    )
    row.types, row.source = len(roots), len(source.source)
    asked = _Questions(row, model, seeds, damaged, damage, later)
    if not asked.lines:
        return  # which is a finding: nothing is held
    program = _driver(model, source, row.rule, roots, "".join(asked.writer.decls), asked.values)
    with tempfile.TemporaryDirectory() as tmp:
        files = {
            source.header_name: source.header,
            "t_codec.c": tamper(source.source),
            "main.c": program,
        }
        for file, body in files.items():
            with open(os.path.join(tmp, file), "w", encoding="utf-8", newline="\n") as fh:
                fh.write(body)
        binary = os.path.join(tmp, "codecs")
        sources = [os.path.join(tmp, f) for f in files if f.endswith(".c")]
        sources += [os.path.join(_RUNTIME, f) for f in source.links]
        argv = [cc, *_FLAGS, *flags, "-I", tmp, "-I", _RUNTIME, *sources, "-o", binary]
        how = {"capture_output": True, "text": True, "timeout": 60 * _MINUTES}
        built = subprocess.run(argv, **how)
        if built.returncode != 0:
            row.findings.append(f"the generated C does not compile: {built.stderr[:1500]}")
            return
        run = subprocess.run([binary], input="\n".join(asked.lines) + "\n", **how)
    replies = run.stdout.splitlines()
    if run.returncode != 0 or len(replies) != len(asked.lines):
        where = asked.answers[len(replies)][:2] if len(replies) < len(asked.answers) else "its end"
        row.findings.append(
            f"the generated C ended with {run.returncode} after {len(replies)} of {len(asked.lines)} "
            f"lines, at {where}: {run.stderr[-1500:]}"
        )
    for (root, what, answer), got in zip(asked.answers, replies):
        if got != answer and not (answer == "ERR" and got.startswith("ERR ")):
            row.findings.append(f"{root}: {what}: C {got[:160]}, the oracle {answer[:160]}")


def check(
    name: str,
    types: dict,
    rule: str,
    *,
    cc: str,
    seeds: int = 2,
    damaged: int = 4,
    flags: tuple = (),
    later: dict | None = None,
    damage=_damage,
    tamper=lambda text: text,
) -> Row:
    """The codecs of `types` for `rule`, `ber`, `baper` or `buper`, held to the oracle: `seeds` values of each
    type, and `damaged` copies of each value's octets, and `seeds` values of each type in its next version, by its
    name in `later`. For the tests of this check itself, `damage` says what a copy is, and `tamper` changes the
    generated C."""
    started = time.monotonic()
    row = Row(name, rule)
    try:
        _held(row, types, cc, seeds, damaged, flags, damage, tamper, later)
    except (Asn1Error, OSError, subprocess.TimeoutExpired) as exc:
        row.findings.append(f"not held to the end: {type(exc).__name__}: {str(exc)[:1500]}")
    if not row.findings and not (row.values and row.damaged):
        row.findings.append(f"nothing is held: {row.values} values, {row.damaged} damaged")
    row.seconds = time.monotonic() - started
    return row


# --- the protocols of the corpus ------------------------------------------------------------------------------------

#: The types of each protocol, and those of its next version, by their names.
_LOWERED: dict[str, dict] = {}
_NEXT: dict[str, dict] = {}


def _in_its_next(module: C.Module) -> C.Module:
    """`module` in its next version, or as it is where the front end does not read it, as the census says."""
    try:
        return dataclasses.replace(module, text=later_version(module.text))
    except (Asn1SyntaxError, Asn1SemanticError):
        return module


def _lower(modules: list[C.Module], order: list[str], into: dict[str, dict]) -> None:
    """Into `into` every type of those of `modules` that compile, by its protocol and its name."""
    lowered: dict = {}
    C.census(modules, order, lowered)
    for key, module in lowered.items():
        protocol, name = key.split("/", 1)
        for root, kind in module.module.types.items():
            of = into.setdefault(protocol, {})
            of[root if root not in of else f"{name}.{root}"] = kind


def lower(directory: str) -> None:
    """Every type of each protocol's modules that compile, out of the corpus's sources in `directory`, in this
    version and in the next, for `_one`: once in a process, and a process that is forked has them."""
    if _LOWERED:
        return
    manifest = C.load_manifest()
    modules = []
    for source in manifest["sources"]:
        if (
            source["id"] in PROTOCOLS or source["id"] in NOT_HELD
        ):  # the second for what imports them
            modules += C.extract_source(source, C.read_source(directory, source))
    order = [source["id"] for source in manifest["sources"]]
    _lower(modules, order, _LOWERED)
    _lower([_in_its_next(module) for module in modules], order, _NEXT)


def _one(name: str, how: dict) -> Row:
    return check(name, _LOWERED.get(name, {}), PROTOCOLS[name], later=_NEXT.get(name, {}), **how)


def _count(text: str) -> int:
    if (count := int(text)) < 1:
        raise argparse.ArgumentTypeError("at least 1")
    return count


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sources", metavar="DIR", required=True, help="the corpus's fetched sources")
    ap.add_argument("--only", metavar="ID", nargs="+", choices=PROTOCOLS, help="these protocols")
    ap.add_argument("--seeds", type=_count, default=2, help="values of each type (default: 2)")
    ap.add_argument("--damaged", type=_count, default=4, help="damaged copies of each (default: 4)")
    ap.add_argument("--jobs", type=_count, default=2, help="protocols at a time (default: 2)")
    ap.add_argument("--cc", default="clang", help="the C compiler (default: clang)")
    ap.add_argument("--sanitize", action="store_true", help="run the C under ASan and UBSan")
    args = ap.parse_args(argv)
    cc = shutil.which(args.cc)
    if cc is None:
        print(f"asn1 codecs: UNAVAILABLE no C compiler {args.cc}")
        return 2
    try:
        lower(args.sources)
    except (C.CorpusError, OSError) as exc:
        print(f"asn1 codecs: UNAVAILABLE {exc}")
        return 2
    chosen = args.only or list(PROTOCOLS)
    how = {"cc": cc, "seeds": args.seeds, "damaged": args.damaged}
    how["flags"] = _SANITIZE if args.sanitize else ()
    findings = 0
    forks = "fork" in multiprocessing.get_all_start_methods()
    context = multiprocessing.get_context("fork" if forks else None)
    with concurrent.futures.ProcessPoolExecutor(args.jobs, context, lower, (args.sources,)) as pool:
        for job in concurrent.futures.as_completed(
            [pool.submit(_one, name, how) for name in chosen]
        ):
            row = job.result()
            print(row.text(), flush=True)
            for finding in row.findings[:8]:
                print(f"  - {row.name}: {finding}", flush=True)
            findings += len(row.findings)
    print(
        f"asn1 codecs: {'FAIL' if findings else 'PASS'} {len(chosen)} protocols, {findings} finding(s)"
    )
    return 1 if findings else 0


if __name__ == "__main__":
    raise SystemExit(main())

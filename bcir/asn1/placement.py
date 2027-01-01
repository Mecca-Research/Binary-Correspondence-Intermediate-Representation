"""Where each encoding rule fits: what a boundary requires decides first, and what it is short of decides then.

`selection.py` says which rule should carry one value, and `certified.py` when a measurement may decide that.
Neither says where in a system each rule belongs: on a ring between a driver and its server, in a control record
between two processes, in a message between devices, in an artifact that is signed, in a shard of tokens. This
module does, by the three laws that the other two have (LangRef 17.6):

* **Legality first.** A boundary names the properties that it requires of an encoding: that one value has one
  encoding, that every field is whole octets, that the size is fixed, and so on (`PROPERTIES`). Each is a fact of a
  type under a rule. It follows from the rule's own clauses, or the layout report proves it from the schema
  (`layout.py`), or the generator answers it (`cgen.generate` compiles the type or refuses it). None is measured. A
  rule that lacks one is no candidate at that boundary, however small or fast it is.
* **Then the cost.** Among the rules that are left the boundary's axis decides, and the axis here is octets, which
  are exact: the same value under the same rule has the same length on every host. A verdict says how far it
  reaches (`DECIDED`): by the requirements alone, for every value of the type, or for the values of the tape.
* **Two truths.** Times decide nothing here. `native` times the generated C on the host that runs it, and what it
  returns is marked as indicative. A timing objective is `select_certified`'s to decide, from a frozen table of a
  measured target, and it refuses without one.

No rule of the five has two of the properties: octets that are fixed from outside (`given-layout`), and words in
the order of the host that a consumer reads where they lie (`host-words`). A boundary that requires one of them
is placed outside the fixed rules, with what its `otherwise` names: a layout of a device or of a standard is
ECN's to say (X.692; LangRef 17.4), and an array that is read in place stays the native layout that it is.

The types are BCIR's own (`MODULE`), one for each boundary, with the constraints that such a record has. The
tapes are made here from a seed, by the distribution that each boundary states, so every number of `report` is
the same on every host. `tools/asn1/placement.py` writes the record from it.
"""

from __future__ import annotations

import functools
import hashlib
import os
import random
import re
from dataclasses import dataclass

from . import views
from .layout import layout
from .selection import SELECTABLE, _equivalent
from .tags import Asn1Error

PLACEMENT_VERSION = 1

#: One type for each boundary. `Header` has the fields of `bcir/net/ecn/BCIR-IPv4.ecn`'s #Pdu, as an ASN.1 type.
MODULE = """
BCIR-Placement DEFINITIONS AUTOMATIC TAGS ::= BEGIN

Header ::= SEQUENCE {
  version      INTEGER (0..15),
  ihl          INTEGER (0..15),
  dscp         INTEGER (0..63),
  ecn          INTEGER (0..3),
  totalLength  INTEGER (0..65535),
  id           INTEGER (0..65535),
  flags        INTEGER (0..7),
  fragOffset   INTEGER (0..8191),
  ttl          INTEGER (0..255),
  protocol     INTEGER (0..255),
  checksum     INTEGER (0..65535),
  src          OCTET STRING (SIZE (4)),
  dst          OCTET STRING (SIZE (4)),
  options      OCTET STRING (SIZE (0..40))
}

RingRecord ::= SEQUENCE {
  kind      ENUMERATED { submit, complete, fault, credit },
  queue     INTEGER (0..65535),
  sequence  INTEGER (0..4294967295),
  address   INTEGER (0..18446744073709551615),
  length    INTEGER (0..4294967295),
  status    INTEGER (-32768..32767)
}

Control ::= SEQUENCE {
  kind      ENUMERATED { open, close, map, unmap, submit, complete, fault, credit },
  channel   INTEGER (0..65535),
  sequence  INTEGER (0..4294967295),
  length    INTEGER (0..16777215),
  urgent    BOOLEAN,
  deadline  INTEGER (0..18446744073709551615),
  name      OCTET STRING (SIZE (0..32)) OPTIONAL
}

Report ::= SEQUENCE {
  station    INTEGER (0..1023),
  cause      ENUMERATED { periodic, event, request },
  latitude   INTEGER (-900000000..900000000),
  longitude  INTEGER (-1800000000..1800000000),
  speed      INTEGER (0..16383) OPTIONAL,
  heading    INTEGER (0..3599) OPTIONAL,
  lanes      SEQUENCE (SIZE (0..8)) OF INTEGER (0..15)
}

Part ::= SEQUENCE {
  path    UTF8String (SIZE (1..96)),
  size    INTEGER (0..18446744073709551615),
  digest  OCTET STRING (SIZE (32))
}

Manifest ::= SEQUENCE {
  version  INTEGER (1..255),
  name     UTF8String (SIZE (1..64)),
  digest   OCTET STRING (SIZE (32)),
  parts    SEQUENCE (SIZE (1..16)) OF Part
}

Shard12 ::= SEQUENCE (SIZE (4096)) OF INTEGER (0..4095)

Shard17 ::= SEQUENCE (SIZE (4096)) OF INTEGER (0..99999)

Example ::= SEQUENCE {
  id      INTEGER (0..4294967295),
  source  INTEGER (0..65535),
  split   ENUMERATED { train, validation, test },
  weight  INTEGER (0..1000),
  tokens  SEQUENCE (SIZE (1..512)) OF INTEGER (0..49999)
}

Sample ::= SEQUENCE {
  source   INTEGER (0..255),
  counter  INTEGER (0..4294967295),
  value    INTEGER (-2147483648..2147483647),
  stamp    INTEGER (0..18446744073709551615)
}

END
"""

#: The five rules that may be selected (`selection.SELECTABLE`, in its order), each with the name that `tool.py`
#: and the layout report have for it and the name of its generated C; None where there is none.
RULES = (
    ("DER", "der", None, "der"),
    ("CANONICAL-PER-UNALIGNED", "uper", "uper", "uper"),
    ("CANONICAL-PER-ALIGNED", "aper", "aper", "aper"),
    ("COER", "coer", "coer", "coer"),
    ("JER-BCIR-CANONICAL", "cjer", None, None),
)

#: What a boundary can require, and where each answer comes from.
PROPERTIES = {
    "canonical": "one value has one encoding, so the octets can be digested and compared (LangRef 17.2)",
    "octet-fields": "every field is whole octets: X.690 and X.696 write octets, X.691 and JSON do not",
    "fixed-size": "every value of the type has the same length: the layout report's least and most bits are equal",
    "bounded": "no value of the type is longer than a bound that the layout report gives",
    "self-delimiting": "a reader without the schema finds where a value ends and can pass over it (X.690's "
    "lengths, JSON's grammar; X.691 7.2 and X.696 6.2 say that theirs cannot)",
    "text": "a person reads and writes it",
    "generated-c": "the generator compiles the type under the rule to C that encodes and decodes",
    "given-layout": "the octets are fixed from outside: a device's, a table's or a standard's, with computed "
    "checks and fields that size other fields",
    "host-words": "words in the order of the host, which a consumer reads where they lie",
}

#: How far a verdict reaches.
DECIDED = {
    "requirement": "one rule has all that the boundary requires",
    "every value": "the layout report proves it: the rule's longest encoding is no longer than any other's "
    "shortest",
    "tape": "by the octets of the tape's values, which another distribution of values may change",
    "no budget": "the boundary is short of nothing, and DER stays (LangRef 17.6)",
    "no rule": "no fixed rule has what the boundary requires",
}


@dataclass(frozen=True)
class Boundary:
    """A place where octets cross from one part of a system to another."""

    name: str
    domain: str
    root: str
    #: Names of `PROPERTIES` that an encoding must have here.
    requires: tuple[str, ...]
    #: "octets" where the boundary is short of room, "none" where it is short of nothing.
    objective: str
    #: How many values the tape has.
    count: int
    #: What it is, and which document owns it.
    says: str
    where: str
    #: The distribution of the tape's values.
    values: str
    #: What carries it where no fixed rule may.
    otherwise: str = ""


_FIXED_RECORD = ("canonical", "octet-fields", "fixed-size", "generated-c")
_BOUNDED_MESSAGE = ("canonical", "bounded", "generated-c")

BOUNDARIES = (
    Boundary(
        "device-layout",
        "kernel and drivers",
        "Header",
        ("given-layout",),
        "octets",
        64,
        "a header, a register block or a table whose octets a device or a standard has fixed",
        "LangRef 17.4; docs/kernel/BCIR_ACPI_AML_ROADMAP.md 2.2; the packet codecs of IF-24",
        "IPv4 headers with random fields, 0 to 40 octets of options, and the checksum that RFC 1071 gives",
        otherwise="ECN (X.692)",
    ),
    Boundary(
        "ring-record",
        "kernel and drivers",
        "RingRecord",
        _FIXED_RECORD,
        "octets",
        256,
        "a record of fixed width on a submission or completion ring",
        "docs/kernel/BCIR_DRIVER_KERNEL_ROADMAP.md 7.1 and 7.4",
        "a sequence that counts up, eight queues, page-aligned addresses of 48 bits, lengths of 1 to 16 pages, "
        "a status that is 0 in 15 of 16",
    ),
    Boundary(
        "ipc-control",
        "IPC",
        "Control",
        ("canonical", "octet-fields", "bounded", "generated-c"),
        "octets",
        256,
        "a small control record between two processes, or between a service and its client",
        "docs/kernel/BCIR_DRIVER_KERNEL_ROADMAP.md 7.4; docs/BCIR_AI_SYSTEM_ROADMAP.md (control records on rings)",
        "a sequence that counts up, 64 channels, lengths below 65,536, a deadline in half of them, a name of 8 to "
        "24 octets in a quarter",
    ),
    Boundary(
        "device-message",
        "kernel and drivers",
        "Report",
        _BOUNDED_MESSAGE,
        "octets",
        256,
        "a message between devices, over a link on which every bit is sent",
        "docs/kernel/BCIR_PLATFORM_VM_AND_SENTINEL_ROADMAP.md (bounded types with generated decoders)",
        "numbers uniform over their ranges, a speed in three quarters, a heading in half, 0 to 8 lanes",
    ),
    Boundary(
        "signed-artifact",
        "interchange",
        "Manifest",
        ("canonical", "self-delimiting"),
        "none",
        32,
        "an artifact that is signed or named by its digest: a manifest, a certificate, a knowledge epoch",
        "LangRef 17.2 (DER out, BER in); bcir/asn1/knowledge_epoch.py; bcir/pkix",
        "names and paths of ASCII letters, random digests, 1 to 16 parts, sizes below 2^32",
    ),
    Boundary(
        "authoring",
        "interchange",
        "Manifest",
        ("text",),
        "octets",
        32,
        "what a person writes and reads: a manifest's source, a configuration, a dump for a defect",
        "docs/kernel/BCIR_DRIVER_KERNEL_ROADMAP.md 3.1 (never in an interrupt, DMA, submission or completion path)",
        "the values of signed-artifact",
    ),
    Boundary(
        "token-hot",
        "language models",
        "Shard12",
        ("host-words",),
        "octets",
        4,
        "tokens that a training or inference loop reads where they lie",
        "bcir/frontends/models/token_shards.py (BTKS); runtime/c/bcir_tokload.h",
        "4,096 tokens uniform below 4,096",
        otherwise="the native layout (BTKS)",
    ),
    Boundary(
        "token-store",
        "language models",
        "Shard12",
        _BOUNDED_MESSAGE,
        "octets",
        4,
        "a shard of tokens that is stored or sent, of a vocabulary of 4,096",
        "bcir/frontends/models/token_shards.py (what a shard is today)",
        "4,096 tokens uniform below 4,096",
    ),
    Boundary(
        "token-store-wide",
        "language models",
        "Shard17",
        _BOUNDED_MESSAGE,
        "octets",
        4,
        "the same of a vocabulary of 100,000",
        "bcir/frontends/models/token_shards.py (what a shard is today)",
        "4,096 tokens uniform below 100,000",
    ),
    Boundary(
        "example-record",
        "language models",
        "Example",
        _BOUNDED_MESSAGE,
        "octets",
        64,
        "one example of a training set, with its tokens",
        "docs/BCIR_AI_SYSTEM_ROADMAP.md (the train service's records)",
        "an id that counts up, 1,024 sources, 32 to 512 tokens uniform below 50,000",
    ),
    Boundary(
        "telemetry-sample",
        "language models",
        "Sample",
        _FIXED_RECORD,
        "octets",
        256,
        "a sample of a counter, written at a high rate while a run is measured",
        "docs/kernel/BCIR_DRIVER_KERNEL_ROADMAP.md 4.3 (telemetry discipline)",
        "a counter that counts up, 64 sources, values uniform over 32 bits, a stamp that rises",
    ),
)


@functools.cache
def types() -> dict:
    """The types of `MODULE`."""
    from bcir.frontends.asn1 import compile_module

    return compile_module(MODULE).types


def boundary(name: str) -> Boundary:
    for one in BOUNDARIES:
        if one.name == name:
            return one
    raise Asn1Error(f"placement: no boundary is called {name!r}")


def _rule(name: str) -> tuple:
    for row in RULES:
        if row[0] == name:
            return row
    raise Asn1Error(f"placement: {name!r} is no rule that may be selected")


@functools.cache
def _laid_out(root: str, rule: str):
    """The layout report of a type under a rule, or None where the rule has none."""
    report = _rule(rule)[2]
    return None if report is None else layout(types()[root], report, root)


@functools.cache
def compiles(root: str, rule: str) -> bool:
    """Whether the generator writes C for the type under the rule."""
    from . import cgen

    generated = _rule(rule)[3]
    if generated is None:
        return False
    try:
        cgen.generate(types(), [root], prefix="p_", rules=[generated])
    except Asn1Error:
        return False
    return True


def properties(root: str, rule: str) -> dict[str, bool]:
    """Each of `PROPERTIES` for a type under a rule."""
    candidate = next(c for c in SELECTABLE if c.name == rule)
    report = _laid_out(root, rule)
    return {
        "canonical": candidate.canonical,
        "octet-fields": rule in ("DER", "COER"),
        "fixed-size": report is not None and report.max_bits == report.min_bits,
        "bounded": report is not None and report.max_bits is not None,
        "self-delimiting": rule in ("DER", "JER-BCIR-CANONICAL"),
        "text": rule == "JER-BCIR-CANONICAL",
        "generated-c": compiles(root, rule),
        "given-layout": False,
        "host-words": False,
    }


# --- the tapes --------------------------------------------------------------------------------------------------------


def _letters(rng: random.Random, low: int, high: int) -> str:
    return "".join(chr(97 + rng.randrange(26)) for _ in range(rng.randrange(low, high + 1)))


def _header(rng: random.Random, i: int) -> dict:
    options = rng.randbytes(4 * rng.randrange(11)) if i % 4 == 3 else b""
    return {
        "version": 4,
        "ihl": 5 + len(options) // 4,
        "dscp": rng.randrange(64),
        "ecn": rng.randrange(4),
        "totalLength": 20 + len(options) + rng.randrange(1480),
        "id": rng.randrange(1 << 16),
        "flags": rng.randrange(8),
        "fragOffset": rng.randrange(1 << 13),
        "ttl": rng.randrange(256),
        "protocol": rng.choice((1, 6, 17)),
        "src": rng.randbytes(4),
        "dst": rng.randbytes(4),
        "options": options,
    }


def _ring(rng: random.Random, i: int) -> dict:
    return {
        "kind": rng.randrange(4),
        "queue": rng.randrange(8),
        "sequence": i,
        "address": rng.randrange(1 << 36) << 12,
        "length": 4096 * rng.randrange(1, 17),
        "status": -rng.randrange(1, 40) if rng.randrange(16) == 0 else 0,
    }


def _control(rng: random.Random, i: int) -> dict:
    value = {
        "kind": rng.randrange(8),
        "channel": rng.randrange(64),
        "sequence": i,
        "length": rng.randrange(1 << 16),
        "urgent": rng.randrange(8) == 0,
        "deadline": (1 << 50) + rng.randrange(1 << 40) if i % 2 else 0,
    }
    if i % 4 == 1:
        value["name"] = rng.randbytes(rng.randrange(8, 25))
    return value


def _report(rng: random.Random, i: int) -> dict:
    value = {
        "station": rng.randrange(1024),
        "cause": rng.randrange(3),
        "latitude": rng.randrange(-900000000, 900000001),
        "longitude": rng.randrange(-1800000000, 1800000001),
        "lanes": [rng.randrange(16) for _ in range(rng.randrange(9))],
    }
    if i % 4:
        value["speed"] = rng.randrange(1 << 14)
    if i % 2:
        value["heading"] = rng.randrange(3600)
    return value


def _manifest(rng: random.Random, i: int) -> dict:
    return {
        "version": 1,
        "name": _letters(rng, 8, 40),
        "digest": rng.randbytes(32),
        "parts": [
            {
                "path": _letters(rng, 8, 64),
                "size": rng.randrange(1 << 32),
                "digest": rng.randbytes(32),
            }
            for _ in range(rng.randrange(1, 17))
        ],
    }


def _shard(limit: int):
    return lambda rng, i: [rng.randrange(limit) for _ in range(4096)]


def _example(rng: random.Random, i: int) -> dict:
    return {
        "id": i,
        "source": rng.randrange(1024),
        "split": 0 if rng.randrange(10) else rng.randrange(1, 3),
        "weight": rng.randrange(1001),
        "tokens": [rng.randrange(50000) for _ in range(rng.randrange(32, 513))],
    }


def _sample(rng: random.Random, i: int) -> dict:
    return {
        "source": rng.randrange(64),
        "counter": i,
        "value": rng.randrange(-(1 << 31), 1 << 31),
        "stamp": (1 << 50) + 1000 * i + rng.randrange(1000),
    }


_MAKERS = {
    "Header": _header,
    "RingRecord": _ring,
    "Control": _control,
    "Report": _report,
    "Manifest": _manifest,
    "Shard12": _shard(4096),
    "Shard17": _shard(100000),
    "Example": _example,
    "Sample": _sample,
}


@functools.cache
def _values(root: str, count: int) -> tuple:
    seed = int.from_bytes(hashlib.sha256(f"bcir-placement:{root}".encode()).digest()[:8], "big")
    rng = random.Random(seed)
    made = [_MAKERS[root](rng, i) for i in range(count)]
    if root == "Header":
        made = [_with_checksum(value) for value in made]
    return tuple(made)


def tape(one: Boundary) -> tuple:
    """The values of a boundary's tape."""
    return _values(one.root, one.count)


def _given(value: dict) -> bytes:
    """The octets that the layout has for a header: `bcir/net/ecn/BCIR-IPv4.ecn`'s, by X.692's codec."""
    from bcir.net.packets import _codec

    return _codec("BCIR-IPv4").encode({k: v for k, v in value.items() if k != "checksum"})


def _with_checksum(value: dict) -> dict:
    """The header with the checksum that its layout computes, so that a fixed rule has the number at hand."""
    return {**value, "checksum": int.from_bytes(_given(value)[10:12], "big")}


# --- the costs, and the verdict ---------------------------------------------------------------------------------------


@functools.cache
def encodings(root: str, count: int, rule: str) -> tuple | None:
    """The tape's values under a rule, or None where one of them has no encoding that reads back as itself."""
    candidate = next(c for c in SELECTABLE if c.name == rule)
    kind, out = types()[root], []
    for value in _values(root, count):
        try:
            octets = candidate.encode(kind, value)
            if not _equivalent(candidate.decode(octets, kind), value):
                return None
        except Asn1Error:
            return None
        out.append(bytes(octets))
    return tuple(out)


@dataclass(frozen=True)
class Placement:
    boundary: str
    admissible: tuple[str, ...]
    #: The rule that the boundary has, or None where it is placed `otherwise`.
    rule: str | None
    #: A key of `DECIDED`.
    decided: str


def place(one: Boundary) -> Placement:
    """The rule of a boundary: of those that have what it requires, the one that its axis prefers."""
    unknown = [p for p in one.requires if p not in PROPERTIES]
    if unknown:
        raise Asn1Error(f"placement: {one.name} requires {unknown[0]!r}, which is no property")
    order = [row[0] for row in RULES]
    admissible = tuple(
        rule
        for rule in order
        if all(properties(one.root, rule)[p] for p in one.requires)
        and encodings(one.root, one.count, rule) is not None
    )
    if not admissible:
        return Placement(one.name, (), None, "no rule")
    if len(admissible) == 1:
        return Placement(one.name, admissible, admissible[0], "requirement")
    if one.objective == "none":
        rule = "DER" if "DER" in admissible else admissible[0]
        return Placement(one.name, admissible, rule, "no budget")
    totals = {rule: sum(map(len, encodings(one.root, one.count, rule))) for rule in admissible}
    # exact octets, then the order that the candidates are declared in (`certified.TIE_BREAK`)
    rule = min(admissible, key=lambda r: (totals[r], order.index(r)))
    reports = {r: _laid_out(one.root, r) for r in admissible}
    proved = all(
        reports[rule] is not None
        and reports[rule].max_bits is not None
        and reports[r] is not None
        and (reports[rule].max_bits + 7) // 8 <= (reports[r].min_bits + 7) // 8
        for r in admissible
        if r != rule
    )
    return Placement(one.name, admissible, rule, "every value" if proved else "tape")


def matches(one: Boundary) -> dict[str, int]:
    """For a boundary of a given layout: of how many of the tape's values each rule writes the layout's octets."""
    if "given-layout" not in one.requires:
        return {}
    given = [_given(value) for value in tape(one)]
    out = {}
    for rule, *_ in RULES:
        written = encodings(one.root, one.count, rule)
        out[rule] = 0 if written is None else sum(a == b for a, b in zip(written, given))
    return out


def fixed_view(one: Boundary):
    """The view of a boundary's type under the rule that it is placed with, where every encoding has the same
    places (`views.py`); None where the boundary has no fixed rule or the type no fixed places."""
    placed = place(one)
    generated = None if placed.rule is None else _rule(placed.rule)[3]
    if generated not in ("coer", "uper"):
        return None
    try:
        return views.view(types(), one.root, prefix="v_", rule=generated)
    except Asn1Error:
        return None


def _row(one: Boundary, rule: str) -> dict:
    written, report = encodings(one.root, one.count, rule), _laid_out(one.root, rule)
    sizes = None if written is None else [len(octets) for octets in written]
    return {
        "properties": sorted(p for p, has in properties(one.root, rule).items() if has),
        "octets": None
        if sizes is None
        else {"total": sum(sizes), "least": min(sizes), "most": max(sizes)},
        "bits": None if report is None else {"least": report.min_bits, "most": report.max_bits},
    }


def report() -> dict:
    """Every boundary with its rules' facts and its verdict: exact, and the same on every host."""
    out = []
    for one in BOUNDARIES:
        placed = place(one)
        row = {
            "name": one.name,
            "domain": one.domain,
            "root": one.root,
            "says": one.says,
            "where": one.where,
            "requires": list(one.requires),
            "objective": one.objective,
            "count": one.count,
            "values": one.values,
            "rules": {rule: _row(one, rule) for rule, *_ in RULES},
            "admissible": list(placed.admissible),
            "placed": placed.rule if placed.rule is not None else one.otherwise,
            "fixed_rule": placed.rule is not None,
            "decided": placed.decided,
        }
        seen_at = fixed_view(one)
        if seen_at is not None:
            row["view"] = {
                "rule": seen_at.rule,
                "octets": seen_at.octets,
                "header": seen_at.header_name,
            }
        if "given-layout" in one.requires:
            row["writes_the_layout"] = matches(one)
        out.append(row)
    return {
        "version": PLACEMENT_VERSION,
        "module": hashlib.sha256(MODULE.encode()).hexdigest(),
        "rules": [rule for rule, *_ in RULES],
        "properties": dict(PROPERTIES),
        "decided": dict(DECIDED),
        "boundaries": out,
    }


# --- the generated C, timed where it runs: indicative ------------------------------------------------------------------

#: Reads a tape of encodings, reads each into a value and writes it again, and holds what it wrote to what it read.
#: Then it times each way over the whole tape, `passes` times in each of `rounds`, and prints the shortest round.
#: With 0 passes it takes as many as fill about twenty milliseconds, by what one pass took.
_DRIVER = r"""
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "p_codec.h"

static uint64_t now_ns(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (uint64_t)t.tv_sec * 1000000000u + (uint64_t)t.tv_nsec;
}

static uint32_t u32(const uint8_t *at) {
  return (uint32_t)at[0] | (uint32_t)at[1] << 8 | (uint32_t)at[2] << 16 | (uint32_t)at[3] << 24;
}

int main(int argc, char **argv) {
  enum { KEPT = 1 << 26, PASSING = 1 << 22 };
  unsigned rounds = argc > 2 ? (unsigned)strtoul(argv[2], NULL, 10) : 1u;
  unsigned passes = argc > 3 ? (unsigned)strtoul(argv[3], NULL, 10) : 1u;
  FILE *f = argc > 1 ? fopen(argv[1], "rb") : NULL;
  uint8_t *whole, *tape, *out, **at;
  size_t *size, have, most = 0, i;
  uint64_t read_ns = UINT64_MAX, write_ns = UINT64_MAX, into_ns = UINT64_MAX, octets = 0, sum = 0;
  uint32_t count;
  unsigned r, p;
  ROOT *kept, *one;
  p_arena keeps, passing;
  long end;
  if (f == NULL || fseek(f, 0, SEEK_END) != 0 || (end = ftell(f)) < 4 || fseek(f, 0, SEEK_SET) != 0) return 2;
  have = (size_t)end;
  whole = tape = (uint8_t *)malloc(have);
  if (tape == NULL || fread(tape, 1, have, f) != have) return 2;
  fclose(f);
  count = u32(tape);
  at = (uint8_t **)calloc(count + 1u, sizeof *at);
  size = (size_t *)calloc(count + 1u, sizeof *size);
  kept = (ROOT *)calloc(count + 1u, sizeof *kept);
  one = (ROOT *)calloc(1, sizeof *one);
  keeps.base = (uint8_t *)malloc(KEPT);
  keeps.cap = KEPT;
  keeps.used = 0;
  passing.base = (uint8_t *)malloc(PASSING);
  passing.cap = PASSING;
  passing.used = 0;
  if (at == NULL || size == NULL || kept == NULL || one == NULL || keeps.base == NULL || passing.base == NULL)
    return 3;
  have -= 4;
  for (i = 0, tape += 4; i < count; i++) {
    size_t n;
    if (have < 4 || (n = u32(tape)) > have - 4) return 4;
    /* each encoding in memory of its own size, so that a sanitizer sees a read beyond it */
    at[i] = (uint8_t *)malloc(n ? n : 1u);
    if (at[i] == NULL) return 3;
    memcpy(at[i], tape + 4, n);
    size[i] = n;
    tape += 4 + n;
    have -= 4 + n;
    octets += n;
    if (n > most) most = n;
  }
  if (have != 0) return 4;
  out = (uint8_t *)malloc(most + 1u);
  if (out == NULL) return 3;
  for (i = 0; i < count; i++) {
    size_t n = 0;
    if (READ(at[i], size[i], &kept[i], &keeps) != 0) return 10;
    if (WRITE(&kept[i], out, most, &n) != 0 || n != size[i] || memcmp(out, at[i], n) != 0) return 11;
    if (most > 0 && size[i] > 0 && WRITE(&kept[i], out, size[i] - 1u, &n) == 0) return 12;
  }
  if (passes == 0u) {
    uint64_t t0 = now_ns(), took;
    for (i = 0; i < count; i++) {
      size_t n = 0;
      passing.used = 0;
      sum += (uint64_t)READ(at[i], size[i], one, &passing) + (uint64_t)WRITE(&kept[i], out, most, &n);
    }
    took = now_ns() - t0;
    passes = took >= 20000000u ? 1u : (unsigned)(20000000u / (took ? took : 1u));
    if (passes > 1000000u) passes = 1000000u;
    if (passes == 0u) passes = 1u;
  }
  for (r = 0; r < rounds; r++) {
    uint64_t t0 = now_ns(), t1, t2;
    for (p = 0; p < passes; p++)
      for (i = 0; i < count; i++) {
        passing.used = 0;
        sum += (uint64_t)READ(at[i], size[i], one, &passing);
      }
    t1 = now_ns();
    for (p = 0; p < passes; p++)
      for (i = 0; i < count; i++) {
        size_t n = 0;
        sum += (uint64_t)WRITE(&kept[i], out, most, &n) + n;
      }
    t2 = now_ns();
    if (t1 - t0 < read_ns) read_ns = t1 - t0;
    if (t2 - t1 < write_ns) write_ns = t2 - t1;
#ifdef INTO
    { /* the typed sink: the elements of a list straight into the caller's array */
      static SINK sunk[SINK_ROOM];
      uint64_t t3;
      for (p = 0; p < passes; p++)
        for (i = 0; i < count; i++) {
          size_t n = 0;
          if (INTO(at[i], size[i], sunk, SINK_ROOM, &n) != 0) return 13;
          sum += n + (uint64_t)sunk[p % SINK_ROOM];
        }
      t3 = now_ns();
      if (t3 - t2 < into_ns) into_ns = t3 - t2;
    }
#endif
  }
  printf("%lu %llu %llu %llu %u %llu %llu\n", (unsigned long)count, (unsigned long long)octets,
         (unsigned long long)read_ns, (unsigned long long)write_ns, passes, (unsigned long long)into_ns,
         (unsigned long long)sum);
  for (i = 0; i < count; i++) free(at[i]);
  free(at);
  free(size);
  free(kept);
  free(one);
  free(keeps.base);
  free(passing.base);
  free(out);
  free(whole);
  return 0;
}
"""

_RUNTIME_C = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "..", "runtime", "c"))


def tape_octets(root: str, count: int, rule: str) -> bytes:
    """The tape under a rule as the driver reads it: a count, then each encoding behind its length, little-endian."""
    written = encodings(root, count, rule)
    if written is None:
        raise Asn1Error(f"placement: {root} has no tape under {rule}")
    out = [len(written).to_bytes(4, "little")]
    for octets in written:
        out += [len(octets).to_bytes(4, "little"), octets]
    return b"".join(out)


def run_native(
    root: str,
    count: int,
    rule: str,
    *,
    cc: str,
    flags: tuple[str, ...] = ("-O2",),
    rounds: int = 1,
    passes: int = 1,
    sink: tuple[str, int] | None = None,
) -> dict:
    """The generated C of a type under a rule over the tape: it reads each encoding, writes the value again, and
    the octets are the oracle's, or this raises. Returns the shortest round of each way, in nanoseconds for a
    value; with one round and one pass, which a test asks for, the times say nothing. With 0 passes the driver
    takes as many as fill about twenty milliseconds. `sink` is a type of C and a count for a list of numbers: its
    typed sink (`<rule>_decode_<T>_into`, IF-5c) is run and timed as well."""
    import subprocess
    import tempfile

    from . import cgen

    generated = _rule(rule)[3]
    if generated is None or not compiles(root, rule):
        raise Asn1Error(f"placement: there is no generated C for {root} under {rule}")
    sinks = None if sink is None else {root: sink[0]}
    source = cgen.generate(types(), [root], prefix="p_", rules=[generated], sinks=sinks)
    name = cgen.CModel(types(), [root], "p_").root_type(root).cname
    defines = [
        f"-DROOT=p_{name}",
        f"-DREAD=p_{generated}_decode_{name}",
        f"-DWRITE=p_{generated}_encode_{name}",
    ]
    if sink is not None:
        defines += [
            f"-DINTO=p_{generated}_decode_{name}_into",
            f"-DSINK={sink[0]}",
            f"-DSINK_ROOM={sink[1]}u",
        ]
    with tempfile.TemporaryDirectory() as tmp:
        files = {source.header_name: source.header, "p_codec.c": source.source, "main.c": _DRIVER}
        for file, body in files.items():
            with open(os.path.join(tmp, file), "w", encoding="utf-8", newline="\n") as fh:
                fh.write(body)
        with open(os.path.join(tmp, "tape.bin"), "wb") as fh:
            fh.write(tape_octets(root, count, rule))
        sources = [os.path.join(tmp, "main.c"), os.path.join(tmp, "p_codec.c")]
        sources += [os.path.join(_RUNTIME_C, link) for link in source.links]
        binary = os.path.join(tmp, "placement")
        argv = [
            cc,
            "-std=c11",
            *flags,
            *defines,
            "-I",
            tmp,
            "-I",
            _RUNTIME_C,
            *sources,
            "-o",
            binary,
        ]
        built = subprocess.run(argv, capture_output=True, text=True, timeout=600)
        if built.returncode != 0:
            raise Asn1Error(
                f"placement: the generated C of {root} under {rule} does not compile: {built.stderr[:800]}"
            )
        ran = subprocess.run(
            [binary, os.path.join(tmp, "tape.bin"), str(rounds), str(passes)],
            capture_output=True,
            text=True,
            timeout=600,
        )
    if ran.returncode != 0:
        what = {10: "does not read an encoding of the oracle's", 11: "writes other octets than the oracle",
                12: "writes into less room than its encoding takes",
                13: "does not read an encoding into its typed sink"}.get(ran.returncode, "ended")  # fmt: skip
        raise Asn1Error(
            f"placement: the generated C of {root} under {rule} {what} ({ran.returncode}): {ran.stderr[-400:]}"
        )
    values, octets, read_ns, write_ns, passes, into_ns, _sum = (
        int(word) for word in ran.stdout.split()
    )
    if values != count or octets != sum(map(len, encodings(root, count, rule))):
        raise Asn1Error(
            f"placement: the driver of {root} under {rule} read another tape than it was given"
        )
    return {
        "values": values,
        "octets": octets,
        "passes": passes,
        "read_ns": read_ns / (values * passes),
        "write_ns": write_ns / (values * passes),
        "into_ns": None if sink is None else into_ns / (values * passes),
    }


def native(cc: str, *, rounds: int = 15) -> dict:
    """Each boundary's type under each rule that has generated C, timed on this host. The answer is indicative:
    one host, whatever else runs on it, and no frozen table."""
    import platform
    import subprocess

    rows, seen = {}, {}
    for one in BOUNDARIES:
        if one.root in seen:
            rows[one.name] = seen[one.root]
            continue
        per_rule = {}
        for rule, *_ in RULES:
            if not compiles(one.root, rule) or encodings(one.root, one.count, rule) is None:
                continue
            timed = run_native(one.root, one.count, rule, cc=cc, rounds=rounds, passes=0)
            per_rule[rule] = {
                "read_ns": round(timed["read_ns"], 1),
                "write_ns": round(timed["write_ns"], 1),
                "passes": timed["passes"],
            }
        rows[one.name] = seen[one.root] = per_rule
    in_place = {}
    for one in BOUNDARIES:
        placed = place(one)
        seen_at = fixed_view(one)
        if seen_at is None:
            continue
        written = encodings(one.root, one.count, placed.rule)
        took = views.run(seen_at, list(written), cc=cc, rounds=rounds)
        in_place[one.name] = {"rule": placed.rule, "read_ns": round(took / one.count, 1)}
        if (
            seen_at.count
        ):  # an array: the generated sink into the same type of C, beside the view's read
            ctype = re.search(
                r"static inline int \w+_read\(const uint8_t \*s, size_t n, (\w+) \*dst\)",
                seen_at.header,
            )
            sunk = run_native(
                one.root,
                one.count,
                placed.rule,
                cc=cc,
                rounds=rounds,
                passes=0,
                sink=(ctype.group(1), seen_at.count),
            )
            in_place[one.name]["sink_ns"] = round(sunk["into_ns"], 1)
    version = subprocess.run([cc, "--version"], capture_output=True, text=True).stdout.splitlines()
    model = ""
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as fh:
            model = next(
                (line.split(":", 1)[1].strip() for line in fh if line.startswith("model name")), ""
            )
    except OSError:
        pass
    return {
        "host": {
            "machine": platform.machine(),
            "system": platform.system(),
            "cpu": model,
            "compiler": version[0] if version else cc,
            "flags": "-std=c11 -O2",
            "rounds": rounds,
        },
        "rows": rows,
        "in_place": in_place,
    }


# --- the record -------------------------------------------------------------------------------------------------------

RECORD = "docs/research/BCIR_ENCODING_RULE_PLACEMENT_2027-01-01.md"
STORE = "docs/measurements/asn1_placement.json"

_SHORT = {
    "DER": "DER",
    "CANONICAL-PER-UNALIGNED": "UPER",
    "CANONICAL-PER-ALIGNED": "APER",
    "COER": "COER",
    "JER-BCIR-CANONICAL": "JER",
}

_ANSWER = """| Rule | Where it fits | What decides |
|---|---|---|
| **ECN** (X.692) | Octets that a device or a standard has fixed: registers, descriptor rings, packet headers, firmware tables. | No fixed rule writes them (3.1). The generated C is freestanding and allocates nothing (`cgen_ecn_codec.py`). |
| **COER** (X.696) | Records of a fixed width on a ring. Small control records between processes. Samples of telemetry. The projection of a native record. | Every field is whole octets, and a type without OPTIONAL and lists has one size. A field is then read where it lies (`views.py`). |
| **UPER** (X.691, canonical) | Numbers of a small range in bulk, stored or sent: shards of tokens, the tokens of an example. Messages between devices on a narrow link. | The fewest octets. Elements of one width are still read in place. |
| **APER** (X.691, canonical) | Where a standard names it, as 3GPP's S1AP does. No boundary of BCIR's own. | It has no fixed size, and where size decides it is not the smallest (4.4). |
| **DER** (X.690) | What is signed, or named by its digest, or walked by a reader that has no schema: manifests, certificates, knowledge epochs. | One encoding for a value, and lengths that a reader follows. Never on a ring. |
| **Canonical JER** (BCIR's profile of X.697) | What a person writes and reads. It is compiled before anything runs. | It is text. |
| **BER, BASIC-PER, BASIC-OER, JER** | Read, and never written. | A value has more than one encoding under them (LangRef 17.2). |
| **A native layout** | Words that a loop reads where they lie: a shard of tokens in a training run (BTKS), the frozen records of the runtime. | No rule has words in the order of the host. ASN.1's part there is a projection beside the layout, or a description of it in ECN. |
"""


def _n(value) -> str:
    return "none" if value is None else f"{value:,}"


def _span(pair, unit: str = "") -> str:
    if pair is None:
        return "no report"
    least, most = pair["least"], pair["most"]
    return (
        f"{_n(least)}{unit}"
        if least == most
        else f"{_n(least)} to {'no bound' if most is None else _n(most)}{unit}"
    )


def _boundary_section(number: int, b: dict) -> list[str]:
    out = [
        f"### 3.{number} `{b['name']}`: {b['says']}",
        "",
        f"- **Whose it is:** {b['domain']}; {b['where']}.",
        f"- **Requires:** {', '.join(f'`{p}`' for p in b['requires'])}.",
        f"- **Tape:** {_n(b['count'])} values of `{b['root']}`: {b['values']}.",
        "",
        "| Rule | Of what is required, it has | Octets on the tape | Octets of one value | Bits of any value |",
        "|---|---|---|---|---|",
    ]
    for rule, row in b["rules"].items():
        has = [p for p in b["requires"] if p in row["properties"]]
        lacks = [p for p in b["requires"] if p not in row["properties"]]
        said = (
            "all"
            if not lacks
            else ("none" if not has else f"not {', '.join(f'`{p}`' for p in lacks)}")
        )
        octets = row["octets"]
        out.append(
            f"| {_SHORT[rule]} | {said} | {_n(octets['total']) if octets else 'no encoding'} | "
            f"{_span(octets) if octets else ''} | {_span(row['bits'])} |"
        )
    admissible = ", ".join(_SHORT[r] for r in b["admissible"]) or "none"
    placed = _SHORT.get(b["placed"], b["placed"])
    out += [
        "",
        f"**Left after the requirements:** {admissible}. **Placed:** {placed}. **Decided:** {b['decided']}.",
    ]
    if "writes_the_layout" in b:
        wrote = b["writes_the_layout"]
        out += [
            "",
            f"The layout is `bcir/net/ecn/BCIR-IPv4.ecn`'s. Of the {_n(b['count'])} headers, the fixed rules write "
            f"the octets that the layout has for {', '.join(f'{_n(wrote[r])} ({_SHORT[r]})' for r in wrote)}.",
        ]
    if "view" in b:
        v = b["view"]
        out += [
            "",
            f"Every encoding has the same places, so a field is read where it lies: "
            f'`views.view(types, "{b["root"]}")` writes `{v["header"]}`, over {_n(v["octets"])} octets.',
        ]
    return out + [""]


def _rests(by: dict) -> str:
    """Section 4, with the numbers of the report."""

    def total(name: str, rule: str) -> str:
        return _n(by[name]["rules"][rule]["octets"]["total"])

    def most(name: str, rule: str) -> str:
        return _n(by[name]["rules"][rule]["octets"]["most"])

    U, A, C = "CANONICAL-PER-UNALIGNED", "CANONICAL-PER-ALIGNED", "COER"
    return f"""## 4. What the verdicts rest on

### 4.1 The kernel and its drivers

The driver roadmap keeps two things apart (3.1, 7.1). The UAPI and the rings use fixed-width typed records. ASN.1
with JER is a rail for authoring and interchange, and no interrupt, DMA, submission or completion path parses it.
This record does not move that line. It says which rule an ASN.1 type has on each side of it.

- **A layout that is given.** The IPv4 header of IF-24 is the example. No fixed rule writes its octets for any
  header of the tape. UPER comes nearest, since its numbers are the header's own bits. It still puts a length before
  the options, where the header's `ihl` says how long they are, and it leaves the checksum to its caller. Such
  layouts are ECN's. What a driver links is the compiled codec (`cgen_ecn_codec.py` over
  `runtime/c/bcir_ecn_codec.c`): freestanding, without allocation and without recursion.
- **A record on a ring.** `RingRecord` has {most("ring-record", C)} octets under COER for every value, and each
  field begins at an octet. UPER has the same size here with fields that begin within octets. APER is smaller on
  the tape ({total("ring-record", A)} octets against {total("ring-record", C)}) and has no fixed size.
- **A message between devices.** Where every bit is sent, UPER has {total("device-message", U)} octets on the tape,
  APER {total("device-message", A)} and COER {total("device-message", C)}.

### 4.2 IPC

A control record with an optional name has no fixed size under any rule. COER is the one rule whose fields are whole
octets and whose size has a bound, with {total("ipc-control", C)} octets on the tape. APER would have
{total("ipc-control", A)}, with a length before each number above two octets and fields that a reader shifts for.
The roadmap's native IPC (7.4) leaves the encoding of its control messages open. By this record it is COER where
such a message is an ASN.1 type, and the fixed native record where it is not.

### 4.3 Language models

- **Tokens in a loop.** A training or inference loop reads tokens where they lie. No rule has words in the order of
  the host, so the shard that a loop reads stays the native layout (BTKS). A rule would add a pass over every token.
- **Tokens that are stored or sent.** Under UPER a token has the bits of its vocabulary. A shard of 4,096 tokens of
  a vocabulary of 4,096 has {most("token-store", U)} octets, against {most("token-store", C)} under COER: a quarter
  fewer for every value. With a vocabulary of 100,000 it is {most("token-store-wide", U)} against
  {most("token-store-wide", C)}. Each token has one width, so token `i` begins at bit `i` times that width, and a
  view reads it without reading the shard.
- **An example with its tokens.** UPER has {total("example-record", U)} octets on the tape, APER
  {total("example-record", A)} and COER {total("example-record", C)}. The tokens have 16 bits under all three, so
  size hardly tells them apart. Where two have the same octets, the order in which the candidates are declared
  decides, and that is no reason of its own. What would tell them apart is the time to read, which this record does
  not decide.
- **Telemetry.** A sample has {most("telemetry-sample", C)} octets under COER for every value, as a ring record
  has.
- **Artifacts.** A manifest, a knowledge epoch and a lookup envelope are signed or named by a digest, and stay DER.

### 4.4 APER

APER is placed on no boundary. On the control record it has the fewest octets of all, because it writes a number
above two octets in as few octets as the number has, behind a length. It pays for that with sizes that follow the
values, so it has no fixed places. Where it is smallest, a boundary requires whole octets or a fixed size. Where
size alone decides, UPER is smaller. BCIR speaks APER where a peer's standard names it, as the telecom workload of
IF-9 does. It is no choice of BCIR's own.

### 4.5 What this does not decide

- **Times.** Section 5 is one host. A boundary that is short of time needs a frozen table of its target.
- **Other values.** A verdict that is decided by the tape is a statement about the tape's values.
- **Later versions.** No type here has an extension marker. A type with one has no fixed size under any rule.
- **The frozen layouts.** StreamPack, the control record, the telemetry frame and BTKS stay as they are. A rule
  beside one of them is a projection, and the native octets stay the authority.
- **Adoption.** Each roadmap decides for its own boundary. This record is what such a decision can cite.
"""


def _times(by: dict, indicative: dict | None) -> list[str]:
    out = ["## 5. Times on one host (indicative)", ""]
    if not indicative:
        return out + [
            "Not measured in this copy: `python3 tools/asn1/placement.py --write --measure` measures.",
            "",
        ]
    host = indicative["host"]
    out += [
        f"Host: {host['cpu'] or host['machine']}, {host['system']} {host['machine']}; {host['compiler']}, "
        f"`{host['flags']}`; the shortest of {host['rounds']} rounds. A shared, virtual host, and no calibration "
        "target.",
        "",
        "Nanoseconds for one value of the tape. *Read* is the generated decoder into a value with an arena, *write* "
        "the generated encoder. *In place* is the view: `check` and every field of a record, or all elements of an "
        "array into the caller's own, checked as they are read; *sink* is the generated decoder's typed sink into "
        "the same array.",
        "",
        "| Boundary | Type | "
        + " | ".join(f"{s} read / write" for s in ("DER", "UPER", "APER", "COER"))
        + " | In place |",
        "|---|---|---|---|---|---|---|",
    ]
    # in the order of the boundaries, one row for a type: what was stored comes back in another order
    seen, in_place = set(), indicative.get("in_place", {})
    for name, b in by.items():
        root, rows = b["root"], indicative["rows"].get(name)
        if root in seen or rows is None:
            continue
        seen.add(root)
        names = [other for other in by if by[other]["root"] == root]
        views_of = [
            f"{_SHORT[in_place[other]['rule']]} {in_place[other]['read_ns']:,}"
            + (f" (sink {in_place[other]['sink_ns']:,})" if "sink_ns" in in_place[other] else "")
            for other in names
            if other in in_place
        ]
        cells = []
        for rule in ("DER", "CANONICAL-PER-UNALIGNED", "CANONICAL-PER-ALIGNED", "COER"):
            cells.append(
                f"{rows[rule]['read_ns']:,} / {rows[rule]['write_ns']:,}" if rule in rows else ""
            )
        label = ", ".join(f"`{other}`" for other in names)
        out.append(f"| {label} | `{root}` | " + " | ".join(cells) + f" | {', '.join(views_of)} |")
    return out + [""]


def render(exact: dict, indicative: dict | None = None) -> str:
    """The record: what `report` has, in words and tables, and what `native` measured where it was measured."""
    by = {b["name"]: b for b in exact["boundaries"]}
    out = [
        "# Where each ASN.1 encoding rule fits (2027-01-01)",
        "",
        "*Written by `python3 tools/asn1/placement.py --write` from `bcir/asn1/placement.py`. `--check` and "
        "`bcir/tests/test_asn1_placement.py` hold it to the code. Do not edit it by hand.*",
        "",
        "The interface phase built the encoding rules of X.690 to X.697 on every rail. This record says where each "
        "of them belongs in BCIR's own system: in the kernel and its drivers, in IPC, and where language models "
        "are processed and trained. It answers by the law that encoding selection already has (LangRef 17.6). A "
        "boundary names what it requires of an encoding, and a rule that lacks one of those properties is no "
        "candidate there. Among the rules that are left, the fewest octets decide.",
        "",
        "Three kinds of statement are kept apart:",
        "",
        "- **Exact.** Every property, size and verdict of sections 1 to 4. They follow from the schema and the "
        "rules, and are the same on every host.",
        "- **Indicative.** The times of section 5. They are of one host, and decide nothing here. A timing "
        "objective is `select_certified`'s to decide, from a frozen table of a measured target.",
        "- **Not said.** Nothing here compares BCIR with another format, so nothing here is a claim under the "
        "interface roadmap's 4.3.",
        "",
        "## 1. The answer",
        "",
        _ANSWER,
        "## 2. What a boundary can require",
        "",
        "| Property | What it says, and where the answer comes from |",
        "|---|---|",
        *(f"| `{name}` | {said} |" for name, said in exact["properties"].items()),
        "",
        "How far a verdict reaches:",
        "",
        "| Decided | Meaning |",
        "|---|---|",
        *(f"| {name} | {said} |" for name, said in exact["decided"].items()),
        "",
        "The candidates are the five rules that may be selected (`selection.SELECTABLE`): DER, UPER and APER in "
        "their canonical variants, COER, and BCIR's canonical profile of JER.",
        "",
        "## 3. The boundaries",
        "",
        "The types are `placement.MODULE`. The values of each tape come from a seed and the distribution that is "
        "named with it.",
        "",
    ]
    for number, b in enumerate(exact["boundaries"], 1):
        out += _boundary_section(number, b)
    out += [_rests(by)]
    out += _times(by, indicative)
    out += [
        "## 6. How to run it again",
        "",
        "```bash",
        "python3 tools/asn1/placement.py --check             # the record and the store are what the code computes",
        "python3 tools/asn1/placement.py --text              # the verdicts",
        "python3 tools/asn1/placement.py --write --measure   # measure on this host, then write both",
        "```",
        "",
        f"The exact part is `{STORE}`'s `exact`; the measurement is its `indicative`. Schema version "
        f"{exact['version']}; module {exact['module'][:16]}.",
        "",
    ]
    return "\n".join(out)


__all__ = [
    "BOUNDARIES",
    "DECIDED",
    "MODULE",
    "PLACEMENT_VERSION",
    "PROPERTIES",
    "RECORD",
    "RULES",
    "STORE",
    "Boundary",
    "Placement",
    "boundary",
    "compiles",
    "encodings",
    "fixed_view",
    "matches",
    "native",
    "place",
    "properties",
    "render",
    "report",
    "run_native",
    "tape",
    "tape_octets",
    "types",
]

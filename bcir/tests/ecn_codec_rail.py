"""The tables of `cgen_ecn_codec`, compiled with the runtime they are for, beside the oracle that they are made from.

`Rail` compiles the tables of some codecs into one program and asks it for encodings and values, and `differences` holds
its answers to those of `ecn_codec`: the same verdict, the same number of bits, the same octets and the same values. The
verdicts that are the runtime's own are named there."""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
from collections import Counter
from collections.abc import Iterable
from typing import NamedTuple

from bcir.asn1 import cgen_ecn_codec as cgen
from bcir.asn1.cgen_ecn_codec import NotGenerated, Shapes, Tree
from bcir.asn1.ecn_codec import Codec
from bcir.asn1.ecn_spec import Specification, link
from bcir.asn1.schema import BoundReached
from bcir.asn1.tlv import Asn1Error
from bcir.asn1.values import value_shown
from bcir.frontends.asn1 import compile_module

RUNTIME = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "..", "runtime", "c"))
WARNINGS = ("-Wall", "-Wextra", "-Wpedantic", "-Wconversion", "-Werror")
_POSIX = "-D_POSIX_C_SOURCE=200809L"

#: Each line of the input asks a codec by its number for one thing,
#:
#:     <codec> e|d|a <octets for the encoding> <octets of scratch memory> <a value, or octets in hex>
#:
#: `e` to encode a value, `d` to decode octets, `a` to encode again what was decoded from them. A value is the letter
#: of its form, `a` for the first one of the header, what it is of its own, a blank, and its parts; in an answer the
#: mark stands before the blank. An answer is the status, the number of bits, the octets or the value, and where
#: something is wrong and what, with tabs between them. All that the runtime is given has its own memory of just its
#: size, so that a sanitizer sees a step beyond any of it.
_DRIVER = r"""#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "t_codec.h"

static const bcir_ecn_codec *const codecs[] = {CODECS};

static void **pieces;
static size_t held;
static const char *at;

static void *room(size_t size) {
  void *made = malloc(size ? size : 1u);
  void **more = realloc(pieces, (held + 1u) * sizeof *more);
  if (!made || !more) abort();
  pieces = more;
  pieces[held++] = made;
  return made;
}

static void clean(void) {
  while (held) free(pieces[--held]);
}

static size_t number(void) {
  char *end;
  size_t got = strtoull(at, &end, 10);
  at = end + (*end == ' ' || *end == ':' || *end == ',');
  return got;
}

static uint8_t *octets(size_t size) {
  uint8_t *made = room(size);
  size_t i;
  for (i = 0; i < size; i++, at += 2) {
    char two[3] = {at[0], at[1], 0};
    made[i] = (uint8_t)strtoul(two, NULL, 16);
  }
  return made;
}

static void read_value(bcir_ecn_value *v) {
  size_t i, parts;
  memset(v, 0, sizeof *v);
  v->form = (uint8_t)(*at++ - 'a');
  if (v->form == BCIR_ECN_INTEGER || v->form == BCIR_ECN_BOOLEAN) {
    char *end;
    v->of.number = strtoll(at, &end, 10);
    at = end;
  } else if (v->form >= BCIR_ECN_BITS) {
    v->count = number();
  }
  if (v->form == BCIR_ECN_BITS || v->form == BCIR_ECN_OCTETS)
    v->of.octets = octets(v->form == BCIR_ECN_BITS ? (v->count + 7u) / 8u : v->count);
  if (v->form == BCIR_ECN_TEXT) {
    uint32_t *text = room(v->count * sizeof *text);
    for (i = 0; i < v->count; i++) text[i] = (uint32_t)number();
    v->of.text = text;
  }
  if (*at == ' ') at++;
  if (v->form < BCIR_ECN_LIST) return;
  parts = v->form == BCIR_ECN_CHOSEN ? 1u : v->count;
  if (parts) {
    bcir_ecn_value *made = room(parts * sizeof *made);
    for (i = 0; i < parts; i++) {
      read_value(&made[i]);
      if (i) made[i - 1u].next = &made[i];
    }
    v->of.first = made;
  }
}

static void show(const bcir_ecn_value *v) {
  size_t i, parts;
  const bcir_ecn_value *one;
  putchar('a' + v->form);
  if (v->form == BCIR_ECN_INTEGER || v->form == BCIR_ECN_BOOLEAN) printf("%" PRId64, v->of.number);
  if (v->form >= BCIR_ECN_BITS) printf("%zu", v->count);
  if (v->form >= BCIR_ECN_BITS && v->form <= BCIR_ECN_TEXT) putchar(':');
  if (v->form == BCIR_ECN_BITS || v->form == BCIR_ECN_OCTETS)
    for (i = 0; i < (v->form == BCIR_ECN_BITS ? (v->count + 7u) / 8u : v->count); i++) printf("%02x", v->of.octets[i]);
  if (v->form == BCIR_ECN_TEXT)
    for (i = 0; i < v->count; i++) printf("%" PRIu32 ",", v->of.text[i]);
  if (v->mark) putchar(v->mark == BCIR_ECN_BY_DEFAULT ? '\'' : v->mark == BCIR_ECN_SET_BY_ENCODER ? '"' : '?');
  putchar(' ');
  if (v->form < BCIR_ECN_LIST) return;
  parts = v->form == BCIR_ECN_CHOSEN ? 1u : v->count;
  for (i = 0, one = v->of.first; i < parts; i++, one = one->next) show(one);
}

static void answer(const char *line) {
  bcir_ecn_why why = {"?", "?"};
  bcir_ecn_status status = BCIR_ECN_OK;
  uint64_t bits = 0, i;
  const bcir_ecn_codec *codec;
  const bcir_ecn_value *read = NULL;
  bcir_ecn_value given;
  size_t capacity, scratch;
  char way;
  at = line;
  codec = codecs[number()];
  way = *at;
  at += 2;
  capacity = number();
  scratch = number();
  if (way == 'e') {
    read_value(&given);
    read = &given;
  } else {
    size_t size = strlen(at) / 2u;
    status = bcir_ecn_decode(codec, octets(size), size, &read, &bits, room(scratch), scratch, &why);
  }
  if (way != 'd' && status == BCIR_ECN_OK) {
    uint8_t *out = room(capacity);
    memset(out, 0xA5, capacity);
    status = bcir_ecn_encode(codec, read, out, capacity, &bits, room(scratch), scratch, &why);
    printf("%d\t%" PRIu64 "\t", (int)status, bits);
    if (status == BCIR_ECN_OK)
      for (i = 0; i < (bits + 7u) / 8u; i++) printf("%02x", out[i]);
  } else {
    printf("%d\t%" PRIu64 "\t", (int)status, bits);
    if (status == BCIR_ECN_OK) show(read);
  }
  printf("\t%s\t%s\n", why.where ? why.where : "", why.what ? why.what : "");
  clean();
}

int main(void) {
  size_t size = 0;
  char *line = NULL;
  ssize_t got;
  while ((got = getline(&line, &size, stdin)) > 0) {
    if (line[got - 1] == '\n') line[got - 1] = 0;
    answer(line);
    fflush(stdout);
  }
  free(line);
  free(pieces);
  return 0;
}
"""


#: What the numbers of the header's forms and statuses are, `test_cgen_ecn_codec` holding them to it.
FORMS = (
    "NOTHING",
    "NULL",
    "INTEGER",
    "BOOLEAN",
    "BITS",
    "OCTETS",
    "TEXT",
    "LIST",
    "PARTS",
    "CHOSEN",
)
STATUSES = ("OK", "REFUSED", "CAPACITY", "SCRATCH", "BOUND", "RANGE", "ARG")


class Answer(NamedTuple):
    status: str
    bits: int
    body: str
    where: str
    what: str


class Question(NamedTuple):
    """What codec number `codec` is asked, by the way it goes: a value for "e", and bits for "d" and "a"."""

    codec: int
    way: str
    given: object
    capacity: int = 1 << 16
    scratch: int = 1 << 22


def written(tree: Tree) -> str:
    """A value as the program reads it."""
    out = [chr(ord("a") + FORMS.index(tree.form))]
    if tree.form in ("INTEGER", "BOOLEAN"):
        out.append(str(tree.content))
    elif tree.form in ("BITS", "OCTETS"):
        out.append(f"{tree.count}:{tree.content.hex()}")
    elif tree.form == "TEXT":
        out.append(f"{tree.count}:" + "".join(f"{one}," for one in tree.content))
    elif tree.form in ("LIST", "PARTS", "CHOSEN"):
        out.append(str(tree.count))
    out.append(" ")
    if tree.form in ("LIST", "PARTS", "CHOSEN"):
        out += [written(one) for one in tree.content or ()]
    return "".join(out)


def octets_of(bits: str) -> bytes:
    """These bits, and zeros up to an octet."""
    bits += "0" * (-len(bits) % 8)
    return int(bits or "0", 2).to_bytes(len(bits) // 8, "big")


class Rail:
    """The program that has the tables of some codecs."""

    def __init__(self, codecs: Iterable[Codec], compiler: str, flags=("-O0",)):
        codecs = list(codecs)
        self.shapes = [Shapes().of(codec.whole.op) for codec in codecs]
        self.made = cgen.generate({f"c{i}": codec for i, codec in enumerate(codecs)}, prefix="t_")
        self._place = tempfile.TemporaryDirectory(prefix="bcir-ecn-")
        names = ", ".join(f"&{one}" for one in self.made.entry_points)
        texts = {
            self.made.header_name: self.made.header,
            "t_codec.c": self.made.source,
            "driver.c": _DRIVER.replace("CODECS", names),
        }
        for name, text in texts.items():
            with open(os.path.join(self._place.name, name), "w", encoding="utf-8") as file:
                file.write(text)
        self._program = os.path.join(self._place.name, "driver")
        sources = [os.path.join(self._place.name, name) for name in ("t_codec.c", "driver.c")]
        sources.append(os.path.join(RUNTIME, "bcir_ecn_codec.c"))
        done = subprocess.run(
            [
                compiler,
                "-std=c11",
                _POSIX,
                *WARNINGS,
                *flags,
                f"-I{RUNTIME}",
                f"-I{self._place.name}",
            ]
            + ["-o", self._program, *sources],
            capture_output=True,
            text=True,
        )
        assert done.returncode == 0, done.stderr[:4000]

    def _line(self, question: Question) -> str:
        i, way, given, capacity, scratch = question
        body = written(self.shapes[i].tree(given)) if way == "e" else octets_of(given).hex()
        return f"{i} {way} {capacity} {scratch} {body}\n"

    def ask(self, questions: list[Question]) -> list[Answer]:
        lines = [self._line(one) for one in questions]
        options = {"ASAN_OPTIONS": "detect_leaks=0", "UBSAN_OPTIONS": "print_stacktrace=1"}
        done = subprocess.run(
            [self._program],
            input="".join(lines),
            capture_output=True,
            text=True,
            timeout=900,
            env={**os.environ, **options},
        )
        got = done.stdout.splitlines()
        assert done.returncode == 0 and len(got) == len(lines), (
            f"{self._program} ends with {done.returncode} at question {len(got)}: "
            f"{lines[min(len(got), len(lines) - 1)][:400]} {done.stderr[:4000]}"
        )
        answers = [one.split("\t") for one in got]
        return [Answer(STATUSES[int(one[0])], int(one[1]), *one[2:]) for one in answers]


def specification(text: str, types: str = "", extensions=()) -> Specification:
    """A module Yard with this body, which imports what it names of the types of a module of ASN.1."""
    imports, modules = "", ()
    if types:
        module = compile_module(f"Harbour DEFINITIONS AUTOMATIC TAGS ::= BEGIN {types} END")
        named = {"Load", *re.findall(r"#([A-Z][A-Za-z]*)", text)} & set(module.module.types)
        imports = f"IMPORTS {', '.join(f'#{name}' for name in sorted(named))} FROM Harbour;"
        modules = (module,)
    text = f"Yard ENCODING-DEFINITIONS ::= BEGIN {imports} {text} END"
    return link(text, modules, set(extensions))


def told(codec: Codec, way: str, given) -> tuple[str, object]:
    """What the oracle says to a question: "OK" with bits, or with a value and how many bits it has, or the verdict of
    the runtime that its refusal is, and that."""
    try:
        if way == "e":
            return "OK", codec.bits(given)
        got = codec.read(given + "0" * (-len(given) % 8))
        return "OK", got if way == "d" else codec.bits(got[0])
    except BoundReached as refusal:
        return "BOUND", str(refusal)
    except Asn1Error as refusal:
        return "REFUSED", str(refusal)


def differences(rail: Rail, codecs: list[Codec], questions: list[Question]) -> tuple[Counter, list]:
    """How often each verdict was given by both, and the questions to which the program answers otherwise than the
    oracle, `codecs` being its codecs. A number of more than 64 bits is RANGE, where the oracle refuses the encoding or
    has a value that the runtime has no form for."""
    counts: Counter = Counter()
    differ = []
    for question, got in zip(questions, rail.ask(questions)):
        i, way, given, *_ = question
        verdict, said = told(codecs[i], way, given)
        fine = got.status == verdict
        if got.status == "RANGE":
            fine = verdict == "REFUSED" or (
                verdict == "OK" and way != "e" and _beyond(rail, i, way, said)
            )
        elif fine and verdict == "OK" and way == "d":
            value, bits = said
            body = got.body.replace("'", "").replace('"', "")
            fine = (got.bits, body) == (bits, written(rail.shapes[i].tree(value)))
        elif fine and verdict == "OK":
            fine = (got.bits, got.body) == (len(said), octets_of(said).hex())
        counts[way, got.status] += 1
        if not fine:
            differ.append((i, way, value_shown(given, 300), verdict, value_shown(said, 300), got))
    return counts, differ


def _beyond(rail: Rail, i: int, way: str, said) -> bool:
    if way == "a":
        return True  # it has been read, and `d` was asked for that
    try:
        rail.shapes[i].tree(said[0])
    except NotGenerated:
        return True
    return False

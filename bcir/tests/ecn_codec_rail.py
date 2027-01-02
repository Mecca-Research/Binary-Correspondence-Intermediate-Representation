"""The tables of `cgen_ecn_codec`, compiled with the runtime they are for, beside the oracle that they are made from.

`Rail` compiles the tables of some codecs into one program and asks it for encodings and values, and `differences` holds
its answers to those of `ecn_codec`: the same verdict, the same number of bits, the same octets and the same values. The
verdicts that are the runtime's own are named there."""

from __future__ import annotations

import functools
import os
import re
import subprocess
import tempfile
from collections import Counter
from collections.abc import Iterable
from typing import NamedTuple

from bcir.asn1 import cgen_ecn_codec as cgen
from bcir.asn1.cgen_ecn_codec import NOTHING, NotGenerated, Shape, Shapes, Tree
from bcir.asn1.ecn_codec import MISSING, Bounds, Codec, Containing
from bcir.asn1.ecn_spec import Specification, link
from bcir.asn1.schema import BoundReached, Contained
from bcir.asn1.tlv import Asn1Error
from bcir.asn1.values import value_shown
from bcir.frontends.asn1 import compile_module
from bcir.toolchain import build_units

RUNTIME = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "..", "runtime", "c"))
WARNINGS = ("-Wall", "-Wextra", "-Wpedantic", "-Wconversion", "-Werror")
_POSIX = "-D_POSIX_C_SOURCE=200809L"

#: Each line of the input asks a codec by its number for one thing,
#:
#:     <codec> e|d|a|g <octets for the encoding> <octets of scratch memory> <elements without bits> <a value, or octets in hex>
#:
#: `e` to encode a value, `d` to decode octets, `a` to encode again what was decoded from them, and `g` the same without
#: what the decoder says that nobody has to give. Values are as `ecn_codec_text.h` has them. `TOLD` octets of scratch
#: memory ask for as many as the runtime tells ahead of each call. A number of elements without bits is the caller's
#: bound on them for a decoder, which is then asked by `bcir_ecn_decode_within`, and `TOLD` there is no bound of the
#: caller's. An answer is the status, the number of bits, the
#: octets or the value, where something is wrong and what, and how much scratch memory was told for the last call, 0
#: where that was not asked for, with tabs between them. All that the runtime is given has its own memory of just its size, so that a
#: sanitizer sees a step beyond any of it.
_DRIVER = r"""#include "ecn_codec_text.h"
#include "t_codec.h"

static const bcir_ecn_codec *const codecs[] = {CODECS};

/* How many values a value is made of, itself among them. */
static size_t values_of(const bcir_ecn_value *value) {
  size_t parts = value->form == BCIR_ECN_CHOSEN ? 1u : value->form >= BCIR_ECN_LIST ? value->count : 0u, i, count = 1;
  const bcir_ecn_value *at = parts ? value->of.first : NULL;
  for (i = 0; i < parts && at != NULL; i++, at = at->next) count += values_of(at);
  return count;
}

static void answer(const char *at) {
  bcir_ecn_why why = {"?", "?"};
  bcir_ecn_status status = BCIR_ECN_OK;
  uint64_t bits = 0;
  const bcir_ecn_codec *codec = codecs[ecn_read_size(&at)];
  const bcir_ecn_value *read = NULL;
  bcir_ecn_value given;
  ecn_text shown = {NULL, 0, 0}, less = {NULL, 0, 0};
  char way = *at;
  size_t capacity, scratch, asked, most, told = 0;
  bcir_ecn_bounds bounds = {0};
  const bcir_ecn_bounds *within = NULL;
  at += 2;
  capacity = ecn_read_size(&at);
  scratch = asked = ecn_read_size(&at);
  most = ecn_read_size(&at);
  if (most != (size_t)-1) {
    bounds.empty = (uint32_t)most;
    within = &bounds;
  }
  if (way == 'e') {
    ecn_read_value(&at, &given);
    read = &given;
  } else {
    size_t size = strlen(at) / 2u;
    const uint8_t *octets = ecn_read_octets(&at, size);
    if (asked == (size_t)-1 && within == NULL) scratch = told = bcir_ecn_decode_scratch(codec, size);
    if (asked == (size_t)-1 && within != NULL) scratch = told = bcir_ecn_decode_scratch_within(codec, within, size);
    if (within == NULL)
      status = bcir_ecn_decode(codec, octets, size, &read, &bits, ecn_room(scratch), scratch, &why);
    else
      status = bcir_ecn_decode_within(codec, within, octets, size, &read, &bits, ecn_room(scratch), scratch, &why);
  }
  if (way == 'g' && status == BCIR_ECN_OK) {
    ecn_show_value(&less, read, ECN_NEEDED);
    at = less.of;
    ecn_read_value(&at, &given);
    read = &given;
  }
  if (way != 'd' && status == BCIR_ECN_OK) {
    uint8_t *out = ecn_room(capacity);
    memset(out, 0xA5, capacity);
    if (asked == (size_t)-1) scratch = told = bcir_ecn_encode_scratch(codec, values_of(read), capacity);
    status = bcir_ecn_encode(codec, read, out, capacity, &bits, ecn_room(scratch), scratch, &why);
    if (status == BCIR_ECN_OK) ecn_put_octets(&shown, out, (size_t)((bits + 7u) / 8u));
  } else if (status == BCIR_ECN_OK) {
    ecn_show_value(&shown, read, ECN_MARKED);
  }
  printf("%d\t%" PRIu64 "\t%s\t%s\t%s\t%zu\n", (int)status, bits, shown.of ? shown.of : "",
         why.where ? why.where : "", why.what ? why.what : "", told);
  free(shown.of);
  free(less.of);
  ecn_clean();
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
  return 0;
}
"""


#: The octets of scratch memory that ask the program for as many as the runtime tells: the greatest number of them.
TOLD = (1 << 64) - 1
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
    #: How many octets of scratch memory the runtime told for the last call, where it was asked to.
    told: int = 0


class Question(NamedTuple):
    """What codec number `codec` is asked, by the way it goes: a value for "e", and bits for the others. `marked` is what
    a decoder has to say of the bits with its marks, where that is known."""

    codec: int
    way: str
    given: object
    marked: str | None = None
    capacity: int = 1 << 16
    scratch: int = 1 << 17
    #: The caller's bound on the elements without bits of a message that is read (`bcir_ecn_bounds`), where it has one.
    empty: int | None = None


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


def _with(text: str, mark: str) -> str:
    """The text of a value, with a mark of it."""
    form, blank, parts = text.partition(" ")
    return form + mark + blank + parts


def marked(given: Tree, read: Tree, shape: Shape, default=MISSING) -> str:
    """What a decoder says of the encoding of the value `given`, which is `read` back: with a mark at what nobody gave a
    value, for the DEFAULT that it has, or as an encoder set it. A null needs no mark, and a structure has them within."""
    if given.form == "NOTHING":
        if default is not MISSING:
            return _with(_whole(shape.tree(default, True)), "'")
        if read.form not in ("NOTHING", "NULL", "PARTS"):
            return _with(written(read), '"')
    if read.form not in ("LIST", "PARTS", "CHOSEN"):
        return written(read)
    mine = [NOTHING] * read.count if given.form == "NOTHING" else given.content
    if shape.in_order and given.form == "LIST":
        mine = _as_read(list(mine), read.content, shape.parts[0])
    out = [written(read._replace(content=()))]
    for i, part in enumerate(read.content):
        inner = shape.parts[{"LIST": 0, "PARTS": i, "CHOSEN": read.count}[read.form]]
        otherwise = shape.defaults[i] if read.form == "PARTS" else MISSING
        out.append(marked(mine[i], part, inner, otherwise))
    return "".join(out)


def _as_read(given: list[Tree], read: tuple[Tree, ...], shape: Shape) -> list[Tree]:
    """The elements that were given in the order in which they are read: that of their encodings (X.691 22.1)."""
    out = []
    for one in read:
        at = next((i for i, mine in enumerate(given) if _read_as(mine, one, shape)), None)
        if at is None:
            return given + out  # what was read is another value, which is said elsewhere
        out.append(given.pop(at))
    return out


def _read_as(given: Tree, read: Tree, shape: Shape, default=MISSING) -> bool:
    """Whether a value that is given is read so. What nobody gives is read as nothing, or as its DEFAULT: as that is
    written, so that a component which the DEFAULT itself leaves to a DEFAULT of its own is read as nothing."""
    if given.form == "NOTHING":
        if default is MISSING or read.form == "NOTHING":
            return read.form == "NOTHING"
        return _read_as(shape.tree(default), read, shape)
    if given.form != read.form or given.count != read.count:
        return False
    if read.form not in ("LIST", "PARTS", "CHOSEN"):
        return given.content == read.content
    mine = list(given.content)
    if shape.in_order and read.form == "LIST":
        mine = _as_read(mine, read.content, shape.parts[0])
    for i, (one, other) in enumerate(zip(mine, read.content)):
        inner = shape.parts[{"LIST": 0, "PARTS": i, "CHOSEN": read.count}[read.form]]
        otherwise = shape.defaults[i] if read.form == "PARTS" else MISSING
        if not _read_as(one, other, inner, otherwise):
            return False
    return True


def _whole(tree: Tree) -> str:
    """A DEFAULT as it stands in the tables: with a mark at each component that is at its own."""
    if tree.form not in ("LIST", "PARTS", "CHOSEN"):
        return written(tree)
    parts = (_with(_whole(one), "'") if one.by_default else _whole(one) for one in tree.content)
    return written(tree._replace(content=())) + "".join(parts)


def octets_of(bits: str) -> bytes:
    """These bits, and zeros up to an octet."""
    bits += "0" * (-len(bits) % 8)
    return int(bits or "0", 2).to_bytes(len(bits) // 8, "big")


def _compiled(compiler: str, flags: Iterable[str], *given: str) -> None:
    command = [compiler, "-std=c11", _POSIX, *WARNINGS, *flags, f"-I{RUNTIME}", *given]
    build_units(command, "the build of X.692's tables or their runtime", timeout=900)


@functools.cache
def _runtime(compiler: str, flags: tuple[str, ...]) -> tempfile.TemporaryDirectory:
    """Where the runtime is, compiled once for all tables that are asked with these flags."""
    place = tempfile.TemporaryDirectory(prefix="bcir-ecn-")
    source = os.path.join(RUNTIME, "bcir_ecn_codec.c")
    _compiled(compiler, flags, "-c", source, "-o", os.path.join(place.name, "runtime.o"))
    return place


def contents_as_one(codec: Codec) -> bool:
    """Whether PER encodes as one a string of the plan with what it contains. The Python rail reads what such a string
    contains once it has read all that stands around it (`PerLeaf._read`), and the runtime where the string stands. Both
    count the same of a message, which is within a caller's bound for both or for neither. But of a message that is
    beyond the bound and refused besides, each says what it meets first."""
    seen, waiting = set(), [codec.whole.op]
    while waiting:
        op = waiting.pop()
        if id(op) in seen:
            continue
        seen.add(id(op))
        if isinstance(op, Containing) and getattr(op, "as_one", False):
            return True
        waiting += cgen._parts_of(op)
    return False


class Rail:
    """The program that has the tables of some codecs."""

    def __init__(self, codecs: Iterable[Codec], compiler: str, flags=("-O0",)):
        codecs = list(codecs)
        self.shapes = [Shapes().of(codec.whole.op) for codec in codecs]
        self.later = [contents_as_one(codec) for codec in codecs]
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
        runtime = os.path.join(_runtime(compiler, tuple(flags)).name, "runtime.o")
        given = (f"-I{self._place.name}", *sources, runtime, "-o", self._program)
        _compiled(compiler, flags, *given)

    def _line(self, question: Question) -> str:
        i, way, given, _, capacity, scratch, empty = question
        body = written(self.shapes[i].tree(given)) if way == "e" else octets_of(given).hex()
        return f"{i} {way} {capacity} {scratch} {TOLD if empty is None else empty} {body}\n"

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
        return [
            Answer(STATUSES[int(one[0])], int(one[1]), *one[2:5], int(one[5])) for one in answers
        ]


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


def told(codec: Codec, way: str, given, empty: int | None = None) -> tuple[str, object]:
    """What the oracle says to a question: "OK" with bits, or with a value and how many bits it has, or the verdict of
    the runtime that its refusal is, and that. `empty` is the caller's bound on the elements without bits of what is
    read."""
    try:
        if way == "e":
            return "OK", codec.bits(given)
        bounds = None if empty is None else Bounds(empty)
        got = codec.read(given + "0" * (-len(given) % 8), bounds)
        return "OK", got if way == "d" else codec.bits(got[0])
    except BoundReached as refusal:
        return "BOUND", str(refusal)
    except Asn1Error as refusal:
        return "REFUSED", str(refusal)


def _parsed(text: str) -> tuple:
    """A value as the program writes it: its form, whether nobody has to give it, and its parts."""
    waiting = text.split(" ")[::-1]

    def one() -> tuple:
        word = waiting.pop()
        form, own = FORMS[ord(word[0]) - ord("a")], word[1:].rstrip("\"'")
        many = {"LIST": own, "PARTS": own, "CHOSEN": 1}.get(form, 0)
        return form, word[-1] in "\"'", [one() for _ in range(int(many))]

    return one()


def _needed(shape: Shape, value, shown: tuple):
    """A value that the oracle has read without what the program marks in its own (`shown`), which nobody has to give."""
    form, marked, parts = shown
    if marked or value is MISSING or form == "NOTHING":
        return MISSING
    if isinstance(value, Contained) or not isinstance(value, (dict, list, tuple)):
        return value
    if form == "CHOSEN":
        return value[0], _needed(shape.part(value[0]), value[1], *parts)
    if form == "LIST":
        return [_needed(shape.parts[0], one, part) for one, part in zip(value, parts)]
    out = {
        name: _needed(inner, value.get(name, MISSING), part)
        for name, inner, part in zip(shape.names, shape.parts, parts)
    }
    return {name: one for name, one in out.items() if one is not MISSING}


def answered(
    shape: Shape,
    codec: Codec,
    question: Question,
    got: Answer,
    read: Answer | None = None,
    later: bool = False,
) -> tuple[bool, tuple]:
    """Whether the program answers as the oracle, whose verdict that is. Where the oracle reads a value that the runtime has
    no form for, that is RANGE. An absent component has its DEFAULT whole there, with those of its own components. What is
    left of a value without its marks is written as the oracle writes just that; `read` is what the program has read then.
    Under a caller's bound a message that is refused without it too is wrong in two ways; where the two rails read in
    another order (`later`, which is `contents_as_one`), each may say either."""
    way, given = question.way, question.given
    marks = read is not None and read.status == "OK"
    verdict, said = told(codec, "d" if marks else way, given, question.empty)
    if marks and verdict == "OK":
        verdict, said = told(codec, "e", _needed(shape, said[0], _parsed(read.body)))
    fine = got.status == verdict
    if got.status == "RANGE":
        fine = verdict == "OK" and way != "e" and _beyond(shape, way, said)
    elif fine and verdict == "OK" and way == "d" and _beyond(shape, way, said):
        fine = False
    elif fine and verdict == "OK" and way == "d":
        value, bits = said
        body = got.body.replace("'", "").replace('"', "")
        fine = (got.bits, body) == (bits, written(shape.tree(value, True)))
        fine = fine and question.marked in (None, got.body)
    elif fine and verdict == "OK":
        fine = (got.bits, got.body) == (len(said), octets_of(said).hex())
    if not fine and later and question.empty is not None and way != "e":
        twice = {"BOUND", "REFUSED"}
        fine = {verdict, got.status} == twice and told(codec, "d", given)[0] == "REFUSED"
    return fine, (verdict, value_shown(said, 300))


def differences(
    rail: Rail, codecs: list[Codec], questions: list[Question], damaged: bool = False
) -> tuple[Counter, list]:
    """How often each verdict was given by both, and the questions to which the program answers otherwise than the
    oracle, `codecs` being its codecs. What can be written as it was read has to be written without its marks as well. In
    bits that are `damaged` there may be something wrong behind a number of more than 64 bits, which the program does not
    get to."""
    counts: Counter = Counter()
    differ, read, again = [], {}, {}
    for question, got in zip(questions, rail.ask(questions)):
        i, way, given, *_ = question
        asked = i, given, question.empty
        if way == "d":
            read[asked] = got
        elif way == "a":
            again[asked] = got.status
        before = read.get(asked) if way == "g" else None
        fine, said = answered(rail.shapes[i], codecs[i], question, got, before, rail.later[i])
        fine = fine or (damaged and way != "e" and (got.status, said[0]) == ("RANGE", "REFUSED"))
        if way == "g" and again.get(asked) == "OK":
            fine = fine and got.status == "OK"
        counts[way, got.status] += 1
        if not fine:
            differ.append((i, way, value_shown(given, 300), *said, got))
    return counts, differ


def _beyond(shape: Shape, way: str, said) -> bool:
    if way != "d":
        return True  # it has been read, and `d` was asked for that
    try:
        shape.tree(said[0])
    except NotGenerated:
        return True
    return False

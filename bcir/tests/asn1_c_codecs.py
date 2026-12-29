"""The generated C of many types at once, compiled one time with a program that a test asks questions of.

`Codecs(types, roots, rules, values)` compiles what `bcir.asn1.cgen` generates for `roots` under `rules`, and
`ask` runs it over a list of requests, one answer each:

- `("enc", rule, i)`, the i-th of `values`, each a pair of a root and a value, written: `OK <hex>`;
- `("dec", rule, root, octets)`, `octets` read as a value of `root`, and what was read written again:
  `OK <hex>`, or `UNWRITABLE <status>` where the encoder refuses it. Where `probes` has a C expression for the
  root, over `v`, the value that was read, its number stands behind. With a rule more, that rule writes it;
- `("room", rule, root, octets, writing)`, the same, and written once more into each room up to the one that its octets
  take: `OK <hex>`, or `ROOM <n>` for the first in which the encoder does not do what it has to, which is to answer
  `P_E_SPACE` and to write nothing past the end of one that is too small;
- `("into", rule, root, octets)`, `octets` read as a list into the array of the C type that `sinks` has for the
  root: `OK <count> <sum>`, of its elements;
- `("enc bits", "uper", i)` and `("dec bits", rule, root, bits)`, by `uper` or `buper`, the first two of what a BIT
  STRING contains, `bits` a `BitString`: `OK <hex> <number of bits>`.

`ERR <status>` is a refusal. A decoder is given a struct filled with 0xA5, so that a field it leaves unset shows,
and its input in a block of the input's own size, so that a sanitizer sees a read past it. A reading rule may have
no encoder of its own, and is written again by the canonical one: `buper` and `baper`, BASIC-PER, by `uper` and
`aper` (`basic`), and `der!`, DER alone, beside `der`, which reads BER. With `later` the two of BASIC-PER have one.

`held` asks the C and the oracle the same: values, what they are written as, and damaged copies of that. `by_hand`
holds both to octets that a test has.

C that a compiler refuses, or warns of, has answered nothing: `toolchain.BuildFailed`, which no fault counts as
caught by. A test whose subject is that very thing builds with each of `compilers` under `no_warning`.

`bcir.tests.test_asn1_cgen._schema_codec` is the same for one root, with arenas, probes and mutated values.
"""

from __future__ import annotations

import contextlib
import os
import random
import re
import shutil
import subprocess
import tempfile
from collections import Counter
from typing import NamedTuple

from bcir.asn1 import tool
from bcir.asn1.admit import violations
from bcir.asn1.cgen import CModel, ValueWriter, generate
from bcir.asn1.schema import (
    RESOLVED_SUFFIX,
    Choice,
    Contained,
    Enclosing,
    Later,
    OpenType,
    Sequence,
    SequenceOf,
    Set,
    SetOf,
    as_contained,
    flat_components,
    resolve,
    split_root,
    told_type,
)
from bcir.asn1.tags import Asn1Error, Universal
from bcir.tests.asn1_random_schemas import known
from bcir.toolchain import BuildFailed, build_units, compiler_identity, host_c_compiler

_RUNTIME_C = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "..", "runtime", "c"))
#: Each reading rule that is not a generated rule's own name: that rule, and its entry point's.
READS = {"buper": ("uper", "decode_basic"), "baper": ("aper", "decode_basic"), "der!": ("der", "decode_der")}  # fmt: skip
#: And with `later`, each writing rule that is not a generated rule's own name.
WRITES = {"buper": ("uper", "encode_basic"), "baper": ("aper", "encode_basic")}
SANITIZE = ("-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all")
GCC, CLANG = shutil.which("gcc"), shutil.which("clang")
#: For a table of faults whose tests need the warnings of both.
BOTH = GCC and CLANG

_MAIN = r"""
static int nibble(char c) {
  return c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : -1;
}
/* The first room, up to the `len` octets that `enc` writes, where it does not answer 1, or 0 to the last, or writes
 * past the end. */
static size_t room_for(int (*enc)(const void *, uint8_t *, size_t, size_t *), const void *value, size_t len) {
  uint8_t *out = malloc(len + 1u);
  size_t cap, n, i;
  if (out == NULL) exit(3);
  for (cap = 0; cap <= len; cap++) {
    memset(out, 0xA5, len + 1u);
    if (enc(value, out, cap, &n) != (cap < len)) break;
    for (i = cap; i <= len && out[i] == 0xA5; i++) {}
    if (i <= len) break;
  }
  free(out);
  return cap;
}
int main(void) {
  static char line[LINE];
  static _Alignas(64) uint8_t room[ROOM];
  uint8_t *out = malloc(LINE);
  if (out == NULL) return 3;
  while (fgets(line, sizeof line, stdin)) {
    char *at = line + 1;
    unsigned long i = strtoul(at, &at, 10), k = strtoul(at, &at, 10);
    unsigned long to = strchr("drB", line[0]) != NULL ? strtoul(at, &at, 10) : 0u; /* the writer */
    unsigned long unused = line[0] == 'B' ? strtoul(at, &at, 10) : 0u;
    size_t len = 0, n = 0;
    const char *what = "ERR";
    char probed[24] = "";
    unsigned long long sum = 0;
    int st;
    if (line[0] == 'e') {
      if (k >= sizeof VALUES / sizeof *VALUES || i >= sizeof ENC / sizeof *ENC) return 4;
      st = ENC[i][VALUES[k].root](VALUES[k].value, out, LINE, &len);
    } else if (line[0] == 'b') {
      if (k >= sizeof VALUES / sizeof *VALUES || i > 1u || BITS_OUT[i][VALUES[k].root] == NULL) return 4;
      st = BITS_OUT[i][VALUES[k].root](VALUES[k].value, out, LINE, &len);
    } else {
      uint8_t *in, *value;
      P_arena a;
      if (i >= sizeof DEC / sizeof *DEC || k >= sizeof SIZES / sizeof *SIZES || *at++ != ' ') return 4;
      if (to >= sizeof ENC / sizeof *ENC) return 4;
      in = malloc(strlen(at) / 2 + 1);
      value = malloc(SIZES[k]);
      if (in == NULL || value == NULL) return 3;
      for (; nibble(at[0]) >= 0 && nibble(at[1]) >= 0; at += 2) in[n++] = (uint8_t)(nibble(at[0]) << 4 | nibble(at[1]));
      if (*at != '-' && *at != '\n') return 4;
      in = realloc(in, n ? n : 1u);
      if (in == NULL) return 3;
      memset(value, 0xA5, SIZES[k]);
      a.base = room; a.cap = sizeof room; a.used = 0;
      if (line[0] == 'i') {
        st = INTO[i][k](in, n, &len, &sum);
        if (st == 0) printf("OK %lu %llu\n", (unsigned long)len, sum);
        len = 0;
      } else if (line[0] == 'B') {
        if (BITS_IN[i][k] == NULL || to > 1u || BITS_OUT[to][k] == NULL || unused > 7u || unused > 8u * n) return 4;
        st = BITS_IN[i][k](in, 8u * n - unused, value, &a);
        if (st == 0) {
          st = BITS_OUT[to][k](value, out, LINE, &len);
          what = "UNWRITABLE";
        }
      } else {
        st = DEC[i][k](in, n, value, &a);
      }
      if (st == 0 && (line[0] == 'd' || line[0] == 'r')) {
        if (PROBES[k] != NULL) snprintf(probed, sizeof probed, " %llu", PROBES[k](value));
        st = ENC[to][k](value, out, LINE, &len);
        what = "UNWRITABLE";
        if (st == 0 && line[0] == 'r' && (n = room_for(ENC[to][k], value, len)) <= len) {
          st = (int)n;
          what = "ROOM";
        }
      }
      free(in);
      free(value);
    }
    if (st != 0 || what[0] == 'R') printf("%s %d\n", what, st);
    if (st != 0 || what[0] == 'R' || line[0] == 'i') continue;
    if (line[0] == 'b' || line[0] == 'B') {
      snprintf(probed, sizeof probed, " %lu", (unsigned long)len);
      len = (len + 7u) / 8u;
    }
    printf("OK ");
    for (k = 0; k < len; k++) printf("%02x", out[k]);
    puts(probed);
  }
  free(out);
  return ferror(stdin) || ferror(stdout) ? 3 : 0;
}
"""


def writer(reading: str, later: bool = False) -> str:
    """The rule by which what `reading` read is written again."""
    return reading if later and reading in WRITES else READS.get(reading, (reading,))[0]


class Given(NamedTuple):
    """A value for `Codecs` that no notation has: C's initializer of its struct."""

    init: str


class Codecs:
    """What `cgen` generates for `roots` of `types` under `rules`, compiled; `values` are for `enc`."""

    def __init__(
        self, types, roots, rules, values=(), *, probes=None, basic=False, wide=False, sanitize=False,
        cc=None, level="-O1", sinks=None, equality=False, later=False,
    ) -> None:  # fmt: skip
        self.roots, self.rules = list(roots), list(rules)
        self.reads = self.rules + [
            r for r, (of, _) in READS.items() if of in self.rules and (basic or of == "der")
        ]
        self.writes = self.rules + [r for r in WRITES if later and r in self.reads]
        self.sinks = dict(sinks or {})
        self.source = generate(
            types,
            self.roots,
            rules=self.rules,
            prefix="t_",
            basic=basic,
            wide=wide,
            sinks=self.sinks,
            equality=equality,
            later=later,
        )
        model = CModel(types, self.roots, "t_", wide=wide, later=later)
        self._tmp = tempfile.TemporaryDirectory()
        self._binary = os.path.join(self._tmp.name, "codecs")
        self._sanitized = sanitize
        files = {
            self.source.header_name: self.source.header,
            "t_codec.c": self.source.source,
            "main.c": self._program(model, values, probes or {}),
        }
        for name, body in files.items():
            with open(
                os.path.join(self._tmp.name, name), "w", encoding="utf-8", newline="\n"
            ) as fh:
                fh.write(body)
        build_units(
            [cc or host_c_compiler(), "-std=c11", level, "-Wall", "-Wextra", "-Werror", *(SANITIZE if sanitize else ()),
             "-I", self._tmp.name, "-I", _RUNTIME_C, *(os.path.join(self._tmp.name, f) for f in files if f.endswith(".c")),
             *(os.path.join(_RUNTIME_C, f) for f in self.source.links), "-o", self._binary],
            "the generated C", timeout=1200,
        )  # fmt: skip

    def _program(self, model, values, probes: dict[str, str]) -> str:
        names = [model.root_type(root).cname for root in self.roots]
        out = ["#include <math.h>\n#include <stdio.h>\n#include <stdlib.h>\n#include <string.h>\n"]
        out.append(f'#include "{self.source.header_name}"\n')
        out.append("#define LINE (1u << 22)\n#define ROOM (1u << 24)\n")
        for write in self.writes:
            rule, entry = WRITES.get(write, (write, "encode"))
            out += (
                f"static int e_{write}_{i}(const void *v, uint8_t *o, size_t c, size_t *n) "
                f"{{ return t_{rule}_{entry}_{T}((const t_{T} *)v, o, c, n); }}\n"
                for i, T in enumerate(names)
            )
        for at, read in enumerate(self.reads):
            rule, entry = READS.get(read, (read, "decode"))
            out += (
                f"static int d{at}_{i}(const uint8_t *in, size_t n, void *v, t_arena *a) "
                f"{{ return t_{rule}_{entry}_{T}(in, n, (t_{T} *)v, a); }}\n"
                for i, T in enumerate(names)
            )
        each = range(len(names))
        rows = ",\n".join(f"{{{', '.join(f'e_{rule}_{i}' for i in each)}}}" for rule in self.writes)
        out.append(
            f"static int (*const ENC[][{len(names)}])(const void *, uint8_t *, size_t, size_t *) = {{\n{rows}}};\n"
        )
        rows = ",\n".join(
            f"{{{', '.join(f'd{at}_{i}' for i in each)}}}" for at in range(len(self.reads))
        )
        out.append(
            f"static int (*const DEC[][{len(names)}])(const uint8_t *, size_t, void *, t_arena *) = {{\n{rows}}};\n"
        )
        out.append(
            f"static const size_t SIZES[] = {{{', '.join(f'sizeof(t_{T})' for T in names)}}};\n"
        )
        for at, rule in enumerate(self.rules):
            out += (
                f"static int s{at}_{i}(const uint8_t *in, size_t n, size_t *count, unsigned long long *sum) {{\n"
                f"  static {self.sinks[root]} to[ROOM / sizeof({self.sinks[root]})];\n  size_t k;\n"
                f"  int st = t_{rule}_decode_{names[i]}_into(in, n, to, sizeof to / sizeof *to, count);\n"
                f"  for (k = 0; st == 0 && k < *count; k++) *sum += (unsigned long long)to[k];\n  return st;\n}}\n"
                for i, root in enumerate(self.roots) if root in self.sinks
            )  # fmt: skip
        rows = ",\n".join(
            f"{{{', '.join(f's{at}_{i}' if root in self.sinks else 'NULL' for i, root in enumerate(self.roots))}}}"
            for at in range(len(self.rules))
        )
        out.append(
            f"static int (*const INTO[][{len(names)}])(const uint8_t *, size_t, size_t *, unsigned long long *) = "
            f"{{\n{rows}}};\n"
        )
        writes = "const void *v, uint8_t *out, size_t cap, size_t *bits"
        takes = "const uint8_t *in, size_t bits, void *v, t_arena *a"
        rows = {}  # of the entry points for what a BIT STRING contains, by root
        for entry, has, given in (
            ("encode_bits", writes, "v, out, cap, bits"),
            ("encode_basic_bits", writes, "v, out, cap, bits"),
            ("decode_bits", takes, "in, bits, v, a"),
            ("decode_basic_bits", takes, "in, bits, v, a"),
        ):
            of = {i: f"t_uper_{entry}_{T}" for i, T in enumerate(names)}
            of = {i: name for i, name in of.items() if name in self.source.entry_points}
            out += (
                f"static int {entry}_{i}({has}) {{ return {name}({given}); }}\n"
                for i, name in of.items()
            )
            rows[entry] = ", ".join(f"{entry}_{i}" if i in of else "NULL" for i in each)
        out.append(
            f"static int (*const BITS_OUT[][{len(names)}])({writes}) = "
            f"{{{{{rows['encode_bits']}}}, {{{rows['encode_basic_bits']}}}}};\n"
            f"static int (*const BITS_IN[][{len(names)}])({takes}) = "
            f"{{{{{rows['decode_bits']}}}, {{{rows['decode_basic_bits']}}}}};\n"
        )
        asked = {self.roots.index(root): test for root, test in probes.items()}
        out += (
            f"static unsigned long long p{i}(const void *of) "
            f"{{ const t_{names[i]} *v = of; return (unsigned long long)({test}); }}\n"
            for i, test in asked.items()
        )
        rows = ", ".join(f"p{i}" if i in asked else "NULL" for i in each)
        out.append(f"static unsigned long long (*const PROBES[])(const void *) = {{{rows}}};\n")
        writer, given, decls = ValueWriter(model, self.rules[0]), "", ""
        for i, (root, value) in enumerate(values):
            if isinstance(value, Given):
                given += f"static const t_{model.root_type(root).cname} value{i} = {value.init};\n"
            else:
                decls = writer.define(f"value{i}", root, value)
        rows = ", ".join(
            f"{{{self.roots.index(root)}u, &value{i}}}" for i, (root, _) in enumerate(values)
        )
        out.append(
            f"{decls}{given}static const struct {{ unsigned root; const void *value; }} VALUES[] = "
            f"{{{rows or '{0u, NULL}'}}};\n"
        )
        return "".join(out) + _MAIN.replace("P_arena", "t_arena")

    def ask(self, requests) -> list[str]:
        """The answer to each of `requests`."""
        lines, of_bits = [], ("uper", "buper")
        for what, rule, *rest in requests:
            if what == "enc":
                lines.append(f"e{self.writes.index(rule)} {rest[0]}")
            elif what == "enc bits":
                lines.append(f"b{of_bits.index(rule)} {rest[0]}")
            elif what == "dec bits":
                root, bits = rest
                at, to = of_bits.index(rule), int(rule in WRITES and rule in self.writes)
                lines.append(
                    f"B{at} {self.roots.index(root)} {to} {bits.unused} {bits.octets.hex() or '-'}"
                )
            elif what in ("dec", "room"):
                root, octets, *to = rest
                to = self.writes.index(*to or (writer(rule, rule in self.writes),))
                lines.append(
                    f"{what[0]}{self.reads.index(rule)} {self.roots.index(root)} {to} {octets.hex() or '-'}"
                )
            else:
                root, octets = rest
                lines.append(
                    f"i{self.rules.index(rule)} {self.roots.index(root)} {octets.hex() or '-'}"
                )
        ran = subprocess.run(
            [self._binary], input="\n".join(lines) + "\n", capture_output=True, text=True, timeout=1200,
            env=dict(os.environ, ASAN_OPTIONS="detect_leaks=0"),
        )  # fmt: skip
        answers = ran.stdout.splitlines()
        assert ran.returncode == 0 and len(answers) == len(lines), (
            f"ended with {ran.returncode} after {len(answers)} of {len(lines)} answers, at "
            f"{lines[len(answers)][:200] if len(answers) < len(lines) else 'its end'}: {ran.stderr[-2000:]}"
        )
        return answers


def compilers() -> list:
    """The compilers that are here, one of each family: gcc warns of what clang does not, and the other way."""
    found = {compiler_identity(cc)[0]: cc for cc in (host_c_compiler(), GCC, CLANG) if cc}
    return list(found.values())


@contextlib.contextmanager
def no_warning():
    """For a test of that the C compiles without a warning: what the compiler says is what the test found."""
    try:
        yield
    except BuildFailed as refused:
        raise AssertionError(str(refused)) from None


def sanitized() -> dict:
    """What `Codecs` and `held` take for C under ASan and UBSan, with a compiler that has both."""
    from bcir.tests.test_gen_c import _sanitizing_compiler

    cc = _sanitizing_compiler(SANITIZE)
    assert cc, "no compiler here runs a program under ASan and UBSan; the thorough tier needs one"
    return {"sanitize": True, "cc": cc}


#: What `admit` says of an enumerator, or of an alternative, that a later version added: every decoder reads them.
OF_LATER = ("is in neither its root or additions", "a later version added")
#: And of what a string or an open type contains, that by the name of its field: no decoder in C opens a string, and one
#: that opens an open type leaves the octets alone where they are no value of the type that its table tells.
OF_CONTENTS = re.compile(
    r"<contained>|of the CONTAINING type|<open>|: [\w-]*&[\w-]+: |: OPEN TYPE: "
)


def _objected(kind, value, rule: str) -> str:
    """ "no", "yes", or "maybe": what the constraint checker says of `value`, whose strings have octets of `rule`.
    It has words of its own for what a later version added (`OF_LATER`) and for what C leaves to its caller
    (`OF_CONTENTS`), and of a value past the root of a constraint with an extension marker it says that it is outside
    the constraint, as of one that no version has."""
    found = [f for f in violations(kind, value, tool.carrier(rule)) if not OF_CONTENTS.search(f)]
    found = [f for f in found if not any(words in f for words in OF_LATER)]
    return "no" if not found else "maybe" if all(", ..." in one for one in found) else "yes"


def has_later(value) -> bool:
    """Whether `value`, as a decoder of the oracle has it, has a `Later` in it, but for what is in an open type."""
    return any(True for _ in _laters(value))


def _laters(value):
    """Each `Later` in `value`, but for what is in an open type."""
    if isinstance(value, dict):
        for name, v in value.items():
            if not name.endswith(RESOLVED_SUFFIX):
                yield from _laters(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from _laters(v)
    elif isinstance(value, Later):
        yield value


def _opens(kind, name: str) -> bool:
    """Whether C has a value for what the open type `name` of the SEQUENCE or SET `kind` contains, beside its octets:
    one of the root, whose type a table tells by INTEGERs of that root (`CModel._contained`)."""
    root = {comp.name: comp for comp in split_root(kind)[0]}
    of = resolve(root[name].type) if name in root else None
    if not isinstance(of, OpenType) or of.table is None or any(of.governing_levels):
        return False
    beside = [root.get(path[0]) if len(path) == 1 else None for path in of.governing]
    return bool(beside) and all(
        comp is not None
        and not comp.has_default
        and getattr(resolve(comp.type), "universal", None) == Universal.INTEGER
        for comp in beside
    )


def in_c(kind, value, came, rule: str, *, later: bool = False):
    """`value`, which is what `rule` has read, `came`, with what each open type and string contains (`as_contained`), as
    C has it: the octets that came, but for an open type that C opens (`_opens`). One that holds what C has no value
    for stays those too: a `Later` without `later`, or past what C has for one (`_beyond_c`); a number past 64 bits."""
    kind = resolve(kind)
    if isinstance(value, Contained):
        return came
    if isinstance(kind, (Sequence, Set)):
        made, here = {}, Enclosing(kind, value, None, tool.carrier(rule))
        for comp in flat_components(kind.components):
            if comp.name not in value:
                continue
            held, octets = value[comp.name], came[comp.name]
            if isinstance(held, Contained) and _opens(kind, comp.name):
                told = told_type(resolve(comp.type), here)
                read = came.get(comp.name + RESOLVED_SUFFIX, held.value)
                without = not later and has_later(read)
                if not (without or _beyond_c(told, read, later) or _past_64_bits(read)):
                    made[comp.name] = Contained(in_c(told, held.value, read, rule, later=later))
                    continue
            made[comp.name] = in_c(comp.type, held, octets, rule, later=later)
        return made
    if isinstance(kind, (SequenceOf, SetOf)):
        return [in_c(kind.element, v, came[i], rule, later=later) for i, v in enumerate(value)]
    if isinstance(kind, Choice) and value[0] in kind.named():
        return value[0], in_c(kind.named()[value[0]].type, value[1], came[1], rule, later=later)
    return value


def as_canonical(value):
    """`value` with each `Later` in it as the canonical rule of its variant would have read it."""
    if isinstance(value, Later):
        return value.canonical()
    if isinstance(value, Contained):
        return Contained(as_canonical(value.value))
    if isinstance(value, dict):
        return {name: as_canonical(v) for name, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(map(as_canonical, value))
    return value


def _opened(value) -> bool:
    """Whether an open type in `value`, as C has it (`in_c`), is there as the value that it contains."""
    if isinstance(value, dict):
        return any(map(_opened, value.values()))
    if isinstance(value, (list, tuple)):
        return any(map(_opened, value))
    return isinstance(value, Contained)


def _written(kind, value, reading: str, writing: str, later: bool = False) -> str:
    """`value`, which came by `reading`, as the C's encoder of `writing` has it. DER's codec resolves no open type: what
    BER's reader found in one stays the octets that came, and is refused where they are no DER; and one that another
    rule's reader opened is refused. That of BASIC-PER writes what the oracle's has octets for, and as the canonical
    one does."""
    try:
        if reading not in ("ber", "der"):
            opened = as_contained(kind, value, tool.carrier(reading))
            value = in_c(kind, opened, value, reading, later=later)
            if writing == "der" and _opened(value):
                return "UNWRITABLE"
        octets = tool.encode(kind, value, writing)
        if writing in WRITES:
            octets = tool.encode(kind, as_canonical(value), WRITES[writing][0])
        return "OK " + octets.hex()
    except Asn1Error:
        return "UNWRITABLE"


def _past_64_bits(value) -> bool:
    """Whether a number in `value`, one in a DURATION's notation as well, is past what a C integer holds; one in what an
    open type was read as is not in question, since that stays octets then."""
    if isinstance(value, dict):
        return any(_past_64_bits(v) for k, v in value.items() if not k.endswith(RESOLVED_SUFFIX))
    if isinstance(value, (list, tuple)):
        return any(map(_past_64_bits, value))
    if isinstance(value, str) and re.fullmatch("P[0-9YMWDTHS.,]+", value):
        return any(int(number) >> 63 for number in re.findall("[0-9]+", value))
    return isinstance(value, int) and not -(1 << 63) <= value < 1 << 63


def _beyond_c(kind, value, later: bool) -> bool:
    """Whether what a later version added has no value in C, which has 64 bits for an alternative's index, and for an
    item one of the numbers of the C type, or with `later` one that is its own: past the last 65536 of them, which stand
    for an index each, up to 2^14 in a syntax (`cgen._later_items`). One in what an open type was read as is not in
    question."""
    without = [later and isinstance(one.key, int) and one.key >> 64 for one in _laters(value)]

    def leaf(kind, value):
        if getattr(kind, "enum_extensible", False):
            signed = any(not 0 <= n <= 127 for _name, n in kind.enumeration)
            signed |= any(not 0 <= n < 1 << 32 for _name, n in kind.enum_items())
            low, high = (-(1 << 63), 1 << 63) if signed else (0, 1 << 32)
            by_index = isinstance(value, Later)
            without.append(
                value.key >= 1 << 14 if by_index else not low <= value < high - later * (1 << 16)
            )
        return value

    known(kind, value, leaf)
    return any(without)


def oracles(
    kind,
    octets: bytes,
    reading: str,
    holds: bool | None = True,
    *,
    later: bool = False,
    writing: str = "",
) -> tuple[str, ...]:
    """The answers that the oracle has for `octets` read under `reading`, and written again by `writing`. First is the
    likeliest.

    The generated C holds a value to its constraint: under BER and DER, where the oracle leaves that to `admit`, what
    that objects to is refused, and under COER it may be (`holds`; a table's constraint is held by neither, and with
    None any may be left, since C has a test for a size, a range and an alphabet alone).

    It has a status of its own, a limit, for a number past 64 bits, in the decoder of DER alone for an addition that a
    later version made to a SEQUENCE or SET, and in each for an alternative, or for an item of an ENUMERATED: with
    `later` for one alone that C has no value for (`_beyond_c`)."""
    own = READS.get(reading, (reading,))[0]
    writing = writing or writer(reading, later)
    given = {"der": "ber", "der!": "der"}.get(reading, reading)
    try:
        value = tool.decode(kind, octets, given)
    except Asn1Error:
        return ("ERR",)
    objected = (
        "no" if holds is False or own not in ("der", "coer") else _objected(kind, value, given)
    )
    if objected == "yes" and own == "der" and holds:
        return ("ERR",)
    if (has_later(value) and not later) or _beyond_c(kind, value, later):
        # Which of several things is wrong C says first is its own to say; and an untagged CHOICE among other components
        # is told by its tags in the C of DER without `later`, and by those alone.
        limit = ("ERR 5", "ERR 3") if own == "der" else ("ERR 5",)
        return limit if objected == "no" else ("ERR",)
    said = _written(kind, value, given, writing, later)
    if reading == "der!" and _written(kind, value, given, "der", later) != "OK " + octets.hex():
        said = "ERR 5"
    answers = {"no": (said,), "maybe": (said, "ERR"), "yes": ("ERR", said)}[objected]
    return (*answers, "ERR 5") if _past_64_bits(value) else answers


def damaged(octets: bytes, rng: random.Random) -> bytes:
    """`octets` cut off, with one after them, or with bits or octets of them changed."""
    how = rng.randrange(4)
    if how == 0:
        return octets[: rng.randrange(len(octets))] if octets else b"\0"
    if how == 1 or not octets:
        return octets + bytes([rng.randrange(256)])
    out = bytearray(octets)
    for _ in range(rng.randint(1, 3)):
        at = rng.randrange(len(out))
        out[at] = out[at] ^ 1 << rng.randrange(8) if how == 2 else rng.randrange(256)
    return bytes(out)


def held(types, rules, values, *, copies=0, extra=(), holds=True, later=False, **how) -> Counter:
    """The generated C and the oracle asked alike under every one of `rules`: of `values`, {root: [value, ...]}, what
    each is written as; of that, and of `copies` damaged copies of it, what is read; and of `extra`, (root, rule,
    octets), what is read. The first answer that is not the oracle's is raised; what is returned are the numbers of
    answers, by rule and by what they are: of the written, `(rule, "wrote")` and `(rule, "refused")`, and of the read,
    `(reading, "OK")`, `(reading, "ERR")` and `(reading, "UNWRITABLE")`. Without a C compiler they are the oracle's."""
    given = [(root, value) for root, each in values.items() for value in each]
    rng, asks, wants = random.Random(7), [], []
    reads = {rule: [rule, *(r for r, (of, _) in READS.items() if of == rule)] for rule in rules}

    def read(rule, root, octets) -> None:
        for reading in reads[rule]:
            asks.append(("dec", reading, root, octets))
            wants.append(oracles(types[root], octets, reading, holds, later=later))

    for rule in rules:
        for i, (root, value) in enumerate(given):
            try:
                octets = tool.encode(types[root], value, rule)
                said = (f"OK {octets.hex()}",)
                if holds and rule in ("der", "coer"):
                    objected = _objected(types[root], value, rule)
                    if objected == "maybe":
                        said = (*said, "ERR")
                    elif objected == "yes":
                        said, octets = ("ERR", *said) if rule == "coer" else ("ERR",), None
            except Asn1Error:
                octets, said = None, ("ERR",)
            asks.append(("enc", rule, i))
            wants.append(said)
            for copy in range(0 if octets is None else copies + 1):
                read(rule, root, damaged(octets, rng) if copy else octets)
    for root, rule, octets in extra:
        read(rule, root, octets)
    if host_c_compiler() is None:
        return Counter(_kind(ask, want[0]) for ask, want in zip(asks, wants))
    basic = any(rule in ("uper", "aper") for rule in rules)
    codecs = Codecs(types, list(values), rules, given, basic=basic, later=later, **how)
    seen = Counter()
    for ask, want, got in zip(asks, wants, codecs.ask(asks)):
        if not any(got == one or " " not in one and got.startswith(one + " ") for one in want):
            of = given[ask[2]] if ask[0] == "enc" else ask[3].hex()
            raise AssertionError(
                (*ask[:3], str(of)[:300], "C", got[:300], "oracle", str(want)[:300])
            )
        seen[_kind(ask, got)] += 1
    return seen


def refuses(kind, octets: bytes, rule: str) -> bool:
    """Whether the oracle reads no value of `kind` in `octets`."""
    try:
        tool.decode(kind, octets, rule)
    except Asn1Error:
        return True
    return False


def in_octets(fields: str, aligned: bool) -> bytes:
    """The complete encoding by PER that has `fields`, bits with spaces between them: at a `|` the ALIGNED variant goes
    on at the start of an octet, and no bits at all are one 0 bit (X.691 11.1)."""
    bits = ""
    for field in fields.split():
        bits += "0" * (-len(bits) % 8 if aligned else 0) if field == "|" else field
    whole = max(1, -(-len(bits) // 8))
    return int(bits.ljust(8 * whole, "0"), 2).to_bytes(whole, "big")


def by_hand(types, rows, *, refused=(), **how) -> None:
    """Each of `rows`, (root, value, {rule: octets, or None where the value has none}), is on the oracle and in the C
    what is written there, and is read back. Of `refused`, (root, rule, octets), neither reads one."""
    asks, wants = [], []
    for at, (root, value, each) in enumerate(rows):
        for rule, want in each.items():
            where = (rule, str(types[root])[:200], str(value)[:80])
            asks.append(("enc", rule, at))
            wants.append("ERR 4" if want is None else f"OK {want.hex()}")
            try:
                said = tool.encode(types[root], value, rule)
            except Asn1Error:
                said = None
            assert said == want, (*where, said and said.hex(), "and not", want and want.hex())
            if want is not None:
                back = tool.encode(types[root], tool.decode(types[root], want, rule), rule)
                assert back == want, (*where, want.hex(), "is read as", back.hex())
                asks.append(("dec", rule, root, want))
                wants.append(f"OK {want.hex()}")
    for root, rule, octets in refused:
        assert refuses(types[root], octets, rule), (rule, str(types[root])[:200], octets.hex())
        asks.append(("dec", rule, root, octets))
        wants.append("ERR 3")
    if host_c_compiler() is None:
        return
    rules = [*dict.fromkeys(READS.get(ask[1], (ask[1],))[0] for ask in asks)]
    basic = any(ask[1] in ("buper", "baper") for ask in asks)
    roots = sorted({ask[2] if ask[0] == "dec" else rows[ask[2]][0] for ask in asks})
    codecs = Codecs(types, roots, rules, [row[:2] for row in rows], basic=basic, **how)
    for ask, want, got in zip(asks, wants, codecs.ask(asks)):
        assert got == want, (*ask[:2], str(ask[2:])[:300], "C", got[:300], "and not", want[:300])


def _kind(ask, answer: str) -> tuple[str, str]:
    word = answer.split()[0]
    return ask[1], word if ask[0] == "dec" else {"OK": "wrote"}.get(word, "refused")

"""The generated C of many types at once, compiled one time with a program that a test asks questions of.

`Codecs(types, roots, rules, values)` compiles what `bcir.asn1.cgen` generates for `roots` under `rules`, and
`ask` runs it over a list of requests, one answer each:

- `("enc", rule, i)`, the i-th of `values`, each a pair of a root and a value, written: `OK <hex>`;
- `("dec", rule, root, octets)`, `octets` read as a value of `root`, and what was read written again:
  `OK <hex>`, or `UNWRITABLE <status>` where the encoder refuses it. Where `probes` has a C expression for the
  root, over `v`, the value that was read, its number stands behind.

`ERR <status>` is a refusal. A decoder is given a struct filled with 0xA5, so that a field it leaves unset shows,
and its input in a block of the input's own size, so that a sanitizer sees a read past it. A reading rule may have
no encoder of its own, and is written again by the canonical one: `buper` and `baper`, BASIC-PER, by `uper` and
`aper` (`basic`), and `der!`, DER alone, beside `der`, which reads BER.

`bcir.tests.test_asn1_cgen._schema_codec` is the same for one root, with arenas, probes and mutated values.
"""

from __future__ import annotations

import os
import subprocess
import tempfile

from bcir.asn1.cgen import CModel, ValueWriter, generate
from bcir.toolchain import host_c_compiler

_RUNTIME_C = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "..", "runtime", "c"))
#: Each reading rule that is not a generated rule's own name: that rule, and its entry point's.
READS = {"buper": ("uper", "decode_basic"), "baper": ("aper", "decode_basic"), "der!": ("der", "decode_der")}  # fmt: skip
SANITIZE = ("-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all")

_MAIN = r"""
static int nibble(char c) {
  return c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : -1;
}
int main(void) {
  static char line[LINE];
  static _Alignas(64) uint8_t room[ROOM];
  uint8_t *out = malloc(LINE);
  if (out == NULL) return 3;
  while (fgets(line, sizeof line, stdin)) {
    char *at = line + 1;
    unsigned long i = strtoul(at, &at, 10), k = strtoul(at, &at, 10);
    size_t len = 0, n = 0;
    const char *what = "ERR";
    char probed[24] = "";
    int st;
    if (line[0] == 'e') {
      if (k >= sizeof VALUES / sizeof *VALUES || i >= sizeof ENC / sizeof *ENC) return 4;
      st = ENC[i][VALUES[k].root](VALUES[k].value, out, LINE, &len);
    } else {
      uint8_t *in, *value;
      P_arena a;
      if (line[0] != 'd' || i >= sizeof DEC / sizeof *DEC || k >= sizeof SIZES / sizeof *SIZES || *at++ != ' ') return 4;
      in = malloc(strlen(at) / 2 + 1);
      value = malloc(SIZES[k]);
      if (in == NULL || value == NULL) return 3;
      for (; nibble(at[0]) >= 0 && nibble(at[1]) >= 0; at += 2) in[n++] = (uint8_t)(nibble(at[0]) << 4 | nibble(at[1]));
      if (*at != '-' && *at != '\n') return 4;
      in = realloc(in, n ? n : 1u);
      if (in == NULL) return 3;
      memset(value, 0xA5, SIZES[k]);
      a.base = room; a.cap = sizeof room; a.used = 0;
      st = DEC[i].read[k](in, n, value, &a);
      if (st == 0) {
        if (PROBES[k] != NULL) snprintf(probed, sizeof probed, " %llu", PROBES[k](value));
        st = ENC[DEC[i].writes][k](value, out, LINE, &len);
        what = "UNWRITABLE";
      }
      free(in);
      free(value);
    }
    if (st != 0) {
      printf("%s %d\n", what, st);
      continue;
    }
    printf("OK ");
    for (k = 0; k < len; k++) printf("%02x", out[k]);
    puts(probed);
  }
  free(out);
  return ferror(stdin) || ferror(stdout) ? 3 : 0;
}
"""


class Codecs:
    """What `cgen` generates for `roots` of `types` under `rules`, compiled; `values` are for `enc`."""

    def __init__(
        self, types, roots, rules, values=(), *, probes=None, basic=False, wide=False, sanitize=False,
        cc=None,
    ) -> None:  # fmt: skip
        self.roots, self.rules = list(roots), list(rules)
        self.reads = self.rules + [
            r for r, (of, _) in READS.items() if of in self.rules and (basic or of == "der")
        ]
        self.source = generate(
            types, self.roots, rules=self.rules, prefix="t_", basic=basic, wide=wide
        )
        model = CModel(types, self.roots, "t_", wide=wide)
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
        built = subprocess.run(
            [cc or host_c_compiler(), "-std=c11", "-O1", "-Wall", "-Wextra", "-Werror", *(SANITIZE if sanitize else ()),
             "-I", self._tmp.name, "-I", _RUNTIME_C, *(os.path.join(self._tmp.name, f) for f in files if f.endswith(".c")),
             *(os.path.join(_RUNTIME_C, f) for f in self.source.links), "-o", self._binary],
            capture_output=True, text=True, timeout=1200,
        )  # fmt: skip
        assert built.returncode == 0, built.stderr[-3000:]

    def _program(self, model, values, probes: dict[str, str]) -> str:
        names = [model.root_type(root).cname for root in self.roots]
        out = ["#include <math.h>\n#include <stdio.h>\n#include <stdlib.h>\n#include <string.h>\n"]
        out.append(f'#include "{self.source.header_name}"\n')
        out.append("#define LINE (1u << 22)\n#define ROOM (1u << 24)\n")
        for rule in self.rules:
            out += (
                f"static int e_{rule}_{i}(const void *v, uint8_t *o, size_t c, size_t *n) "
                f"{{ return t_{rule}_encode_{T}((const t_{T} *)v, o, c, n); }}\n"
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
        rows = ",\n".join(f"{{{', '.join(f'e_{rule}_{i}' for i in each)}}}" for rule in self.rules)
        out.append(
            f"static int (*const ENC[][{len(names)}])(const void *, uint8_t *, size_t, size_t *) = {{\n{rows}}};\n"
        )
        rows = ",\n".join(
            f"{{{self.rules.index(READS.get(read, (read,))[0])}, {{{', '.join(f'd{at}_{i}' for i in each)}}}}}"
            for at, read in enumerate(self.reads)
        )
        out.append(
            "static const struct {\n  unsigned writes;\n"
            f"  int (*read[{len(names)}])(const uint8_t *, size_t, void *, t_arena *);\n}} DEC[] = {{\n{rows}}};\n"
        )
        out.append(
            f"static const size_t SIZES[] = {{{', '.join(f'sizeof(t_{T})' for T in names)}}};\n"
        )
        asked = {self.roots.index(root): test for root, test in probes.items()}
        out += (
            f"static unsigned long long p{i}(const void *of) "
            f"{{ const t_{names[i]} *v = of; return (unsigned long long)({test}); }}\n"
            for i, test in asked.items()
        )
        rows = ", ".join(f"p{i}" if i in asked else "NULL" for i in each)
        out.append(f"static unsigned long long (*const PROBES[])(const void *) = {{{rows}}};\n")
        writer, decls = ValueWriter(model, self.rules[0]), ""
        for i, (root, value) in enumerate(values):
            decls = writer.define(f"value{i}", root, value)
        rows = ", ".join(
            f"{{{self.roots.index(root)}u, &value{i}}}" for i, (root, _) in enumerate(values)
        )
        out.append(
            f"{decls}static const struct {{ unsigned root; const void *value; }} VALUES[] = "
            f"{{{rows or '{0u, NULL}'}}};\n"
        )
        return "".join(out) + _MAIN.replace("P_arena", "t_arena")

    def ask(self, requests) -> list[str]:
        """The answer to each of `requests`."""
        lines = []
        for what, rule, *rest in requests:
            if what == "enc":
                lines.append(f"e{self.rules.index(rule)} {rest[0]}")
            else:
                root, octets = rest
                lines.append(
                    f"d{self.reads.index(rule)} {self.roots.index(root)} {octets.hex() or '-'}"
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

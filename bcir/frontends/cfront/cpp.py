"""A C preprocessor for the frontend (ladder stage L7): object-, function- and variadic-like `#define`
macros (with `#` stringize, `##` paste, `__VA_ARGS__` and C23 `__VA_OPT__`), `#undef`, conditional
compilation (`#if`/`#ifdef`/`#ifndef`/
`#elif`/`#elifdef`/`#elifndef`/`#else`/`#endif`) with a constant-expression evaluator (`defined`,
`__has_include`, `__has_embed`, `__has_attribute`, `__has_builtin`, `__has_c_attribute`), the
predefined macros `__FILE__`/`__LINE__`/`__DATE__`/`__TIME__`
(and the static `__STDC__`/`__STDC_VERSION__`/`__STDC_HOSTED__`), the `#line` directive, the
`_Pragma` operator, `#include` of project headers, and C23 `#embed`.

It runs *before* the lexer/parser, producing fully-expanded source text (the lexer still skips any
residual `#`-line, but after this pass there are none). Translation phase 3 happens here too: line
continuations are spliced and comments are replaced by a single space *before* directives are
scanned, so a comment in a macro body or on a directive line is gone and a `#define` that only
appears inside a comment never takes effect (a block comment keeps its newlines so `__LINE__` holds).
`#include`/`#embed` resolve against an
in-memory file map (the real driver path mounts a header search path); the resulting text is what
both the parser and the Clang behaviour-equivalence harness consume, so the comparison validates the
lowering of the *preprocessed* program.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..._artifact_json import read_bounded_text
from .abi import HOST, TargetABI
from .stdheaders import header_text
from .clex import (
    IDENT_MAX,
    NONASCII,
    CLexError,
    char_constant_units,
    int_literal_parts,
    parse_int_literal,
)

_PREDEFINED = {"__STDC__": "1", "__STDC_VERSION__": "202311L", "__STDC_HOSTED__": "1"}
# dynamic predefined macros: expanded per source position, not stored as static bodies.
_DYNAMIC = ("__FILE__", "__LINE__")
# feature-test operators usable in #if (and reported as `defined`); evaluated in _eval.
_HAS_OPS = ("__has_include", "__has_embed", "__has_attribute", "__has_builtin", "__has_c_attribute")
_SUPPORTED_ATTRS = frozenset({"packed", "aligned"})  # attributes the L8 ABI honours (GCC __x__ ok)
#: The feature-test operators whose parenthesized operand the twin's `#if` walk reads as tokens.
#: `__has_c_attribute`'s operand naming PORT-3's attribute: `bcir::timing`, each name also as `__x__` (C23 6.7.13.2)
_TIMING_ATTRIBUTE = re.compile(r"\s*(?:bcir|__bcir__)\s*::\s*(?:timing|__timing__)\s*", re.ASCII)
_HAS_PAREN = ("__has_attribute", "__has_builtin", "__has_c_attribute")
#: The reason both rails refuse a `defined` with no name, or with `(` and a name but no `)`, for (CF-PPLIMITS).
_BAD_DEFINED = "malformed defined operator"
#: The white space a directive line is read across, as the twin reads it (`bcir_cpp.c`): a space or a tab before its
#: `#`, between the `#` and its name and after the name, the name a run of ASCII identifier characters. `str.strip`
#: had read every Unicode space as white space -- `\u00a0#define K 3u` defined `K` here and was refused by the twin --
#: and the name had ended only at a space, so `#define\tK 3u` was an unknown directive here (CF-PPLIMITS).
#: A form feed and a vertical tab are that white space too, as they are everywhere the twin's `pp_space` reads one:
#: `#\finclude <stdint.h>` was a null directive here, its header unread (CF-PPSPLITS).
_DIRECTIVE_SPACE = " \t\f\v"
_DIRECTIVE_NAME = re.compile(r"[A-Za-z0-9_]*", re.ASCII)
#: The ASCII white space a directive's operand is stripped of at its ends: never a character past ASCII, which stays
#: in the operand for the reader that refuses it (NONASCII).
_ASCII_SPACE = " \t\r\f\v"
# preprocessing tokens: identifier, number, string, char, or punctuation (multi-char first).
_PUNCT = [
    "<<=",
    ">>=",
    "...",
    "->",
    "++",
    "--",
    "<<",
    ">>",
    "<=",
    ">=",
    "==",
    "!=",
    "&&",
    "||",
    "##",
    "+=",
    "-=",
    "*=",
    "/=",
    "%=",
    "&=",
    "|=",
    "^=",
    "#",
    "+",
    "-",
    "*",
    "/",
    "%",
    "&",
    "|",
    "^",
    "~",
    "!",
    "<",
    ">",
    "=",
    "(",
    ")",
    "{",
    "}",
    "[",
    "]",
    ";",
    ",",
    ".",
    ":",
    "?",
]
#: ASCII (CF-PPLIMITS): `\w` and `\d` had taken every Unicode letter and digit, so `café` was one name here and `caf`
#: and two bytes on the twin; and a character no alternative matched was dropped -- `x + caf€` lowered as `x + caf` --
#: where the twin hands each such byte on as a token of its own.
#: A quote with no closing one takes the rest of the text, as the twin's `ntok_quoted` and Clang and GCC read it (C11
#: 6.4p3 leaves a lone `'` or `"` undefined): the oracle had cut a lone quote off as a token of its own, so `S(')`
#: stringized to `"'"` where the twin and both compilers ran out of the argument list (CF-DIGITSEP). And a C23 digit
#: separator is a pp-number's only as `pp-number ' digit` or `pp-number ' nondigit` (6.4.8), the `'` and the character
#: after it one step, so a sign after `'e` is no exponent's: `[\w.']` had taken any `'`, so `F(1',')` passed two
#: arguments and `1'c'` was one number, where Clang and GCC read `1` and `','`, and `1'c` and an unterminated `'`.
_TOKEN_RE = re.compile(
    r'"(?:\\.|[^"\\])*(?:"|\\)?'  # string, or an unterminated one to the end (and a backslash ending it)
    r"|'(?:\\.|[^'\\])*(?:'|\\)?"  # char, likewise
    r"|(?:u8|[LuU])'(?:\\.|[^'\\])*(?:'|\\)?"  # a prefixed char: one token (C11 6.4.4.4), its `L` no macro (CF-PPARITH)
    r"|\.?\d(?:[eEpP][-+]|'[A-Za-z0-9_]|[\w.])*"  # pp-number (6.4.8: ints, hex/bin, floats w/ exp+suffix, C23 seps)
    r"|[A-Za-z_]\w*"  # identifier
    rf"|{'|'.join(re.escape(p) for p in _PUNCT)}"  # the punctuators, longest first
    r"|\\"  # a stray backslash is its own token (a path in a stringize arg `#x` -> `"C:\\tmp"`)
    r"|\S",  # any other character, one token: the lexer refuses it (`@`, a NUL, one past ASCII)
    re.ASCII,
)


class CPPError(Exception):
    """A preprocessing error. `pos` is a source byte offset when known (else a file-level banner)."""

    def __init__(self, message: str, pos: int | None = None):
        super().__init__(message)
        self.pos = pos


#: The reasons both rails give when a function-like macro's invocation runs past its line (C11 6.10.3p10: a new-line
#: is white space inside one): its argument list never closes before the end of the unit, a directive stands where
#: the arguments continue (6.10.3p11 leaves that undefined; both rails refuse it), or `__LINE__` stands on a
#: continued line -- Clang and GCC give such a token its own line, which neither rail tracks per token (CSUB-1).
UNTERMINATED_ARGS = "unterminated macro argument list"
DIRECTIVE_IN_ARGS = "preprocessing directive inside macro arguments"
LINE_IN_CONTINUED_ARGS = "__LINE__ on a continued line of a macro invocation"
#: ... and the one each refuses `__LINE__` for on a line a backslash-newline continues, where the continuation holds it
#: (`_splice`): Clang and GCC give a `__LINE__` after the splice the line it stands on, which neither rail tracks per
#: token (CF-SPLICELINE; the twin's `PP_LINE_ON_SPLICED`). One before the splice, or reached through a macro named
#: there, is the line the logical line starts on, as both compilers read it where they agree.
LINE_ON_SPLICED = "__LINE__ on a line a backslash continues"
#: The one reason both rails refuse an `#embed` for whose header name C23's parameters follow (`limit`, `prefix`,
#: `suffix`, `if_empty`): neither reads them, and both had read the whole file past a `limit(1)` (CF-INCLUDEX).
EMBED_PARAMETERS = "#embed parameters are not supported"
#: The most macros a unit holds at once, the predefined ones and each `-D` included, and the one reason both rails
#: refuse one more for: the twin's hide sets name a macro by a 16-bit index (`BCIR_CPP_MAX_MACROS`). The twin had
#: stopped at 1024, the oracle at none (CF-MACROCAP).
_MAX_MACROS = 65534
TOO_MANY_MACROS = "too many macros"


class _Incomplete(Exception):
    """A source line's expansion ended inside a function-like macro invocation (`open`: its argument list is open)
    or on a function-like macro's name with nothing after it: the next line may continue it (C11 6.10.3p10).
    Raised only by a rescan of a source line's text (`top`); `_run` joins the next line and expands again."""

    def __init__(self, open_: bool):
        super().__init__("open" if open_ else "name")
        self.open = open_


#: The empty hide set (C11 6.10.3.4: the macros a token may no longer be replaced by).
_NO_HIDE: frozenset = frozenset()
#: The deepest an argument's prescan nests: an argument is rescanned as if it were the rest of the file (6.10.3.1), and
#: an invocation inside it prescans its own arguments in turn. C11 5.2.4.1's 63 nesting levels; the twin's
#: `PPX_MAX_DEPTH`. The oracle had recursed without a bound, to a `RecursionError` at some 400 levels (L1).
_MAX_PRESCAN_DEPTH = 63
#: The most work one expansion -- a source line, or a directive's operand -- does before it is refused: each token
#: taken from what is pending, each token written into a replacement, each byte of a token a rescan outputs or a `#`
#: or `##` spells, and each element of a hide set first made count one. An expansion the blue-paint rule bounds can
#: still grow exponentially (`#define L1 L0 L0`, ...), and a bound is where the resource commits (L3): this one bounds
#: the time and the memory alike, and the twin counts the same events (`PPX_MAX_WORK`), so both refuse one unit.
_MAX_WORK = 1 << 22
EXPANSION_TOO_LARGE = "macro expansion is too large"
EXPANSION_TOO_DEEP = "macro expansion nesting too deep"
#: A file's conditional groups nest at most this deep (C11 5.2.4.1: 63 levels at least), as the twin's
#: `cpp_process` holds them (CF-PPGROUP); a group past it is refused, once its own directive is read
MAX_COND_NESTING = 64
COND_TOO_DEEP = "conditional nesting too deep"
#: The last presumed line number a line may have (C11 6.10.4p3 bounds `#line`'s operand by it), held as the twin
#: holds `__LINE__`, in an `int`: a line past it is refused where it is read (O2b)
MAX_PRESUMED_LINE = 2147483647
PRESUMED_RANGE = "presumed line number is out of range"

#: The standard pragmas (C11 6.10.6p2, 7.3.4, 7.6.1, 7.12.2; C23 7.6.2-7.6.3), read before macro replacement: a
#: `#pragma STDC` or a `_Pragma("STDC ...")` of a name here and one of the switches is written out as the marker
#: `PRAGMA_STDC_MARKER + NAME + "_" + SWITCH`, which the parser takes at file scope or at the start of a compound
#: statement (`cparse._claim_pragmas`), and has no effect on lowering: the rails never contract `a * b + c` (two
#: claims), which ON permits and OFF forbids, and assume the default floating-point environment, which FENV_ACCESS OFF
#: states. Every other STDC pragma is refused in Clang's words, as the twin's `pragma_stdc` refuses it (CSUB-6b): the
#: rails model no floating-point environment, so FENV_ACCESS ON and C23's FENV_ROUND and FENV_DEC_ROUND are none of
#: theirs. A pragma of any other namespace is accepted and has no effect, as before.
PRAGMA_STDC_MARKER = "__bcir_pragma_stdc_"
PRAGMA_STDC_NAMES = ("FP_CONTRACT", "FENV_ACCESS", "CX_LIMITED_RANGE")
PRAGMA_STDC_SWITCHES = ("ON", "OFF", "DEFAULT")
PRAGMA_STDC_ROUNDING = ("FENV_ROUND", "FENV_DEC_ROUND")
PRAGMA_STDC_UNKNOWN = "unknown pragma in STDC namespace"
PRAGMA_STDC_SWITCH = "expected 'ON' or 'OFF' or 'DEFAULT' in pragma"
PRAGMA_STDC_EXTRA = "expected end of directive in pragma"
PRAGMA_STDC_NO_FENV = "is not supported: the rails model no floating-point environment"
PRAGMA_OPERAND = "_Pragma takes a parenthesized string literal"
PRAGMA_STDC_PLACE = "can only appear at file scope or at the start of a compound statement"


def pragma_stdc_place(marker: str) -> str:
    """The refusal of the standard pragma whose marker is `marker` where it may not appear (C11 7.12.2p2, 7.6.1p2,
    7.3.4p2), in Clang's words: the parser's (`cparse._claim_pragmas`) and the twin's (`pragma_misplaced`)."""
    name = marker[len(PRAGMA_STDC_MARKER) :].rsplit("_", 1)[0]
    return f"'#pragma STDC {name}' {PRAGMA_STDC_PLACE}"


@dataclass
class Macro:
    name: str
    body: list  # replacement tokens: (token, whether white space comes before it)
    params: list | None = None  # None == object-like; [] == nullary function-like
    variadic: bool = False


def _tokens(s: str) -> list[str]:
    return _TOKEN_RE.findall(s)


def _width(t: str) -> int:
    """The bytes of the spelling `t` in UTF-8: what the twin charges a spelling's work by (`_charge`)."""
    return len(t) if t.isascii() else len(t.encode("utf-8", "surrogatepass"))


def _tokens_ws(s: str) -> list[tuple[str, bool]]:
    """`_tokens(s)`, each with whether white space comes just before it in `s`: what the `#` operator keeps of the
    spacing between an argument's tokens (C11 6.10.3.2p2)."""
    return [
        (m.group(), m.start() > 0 and s[m.start() - 1] in _ASCII_SPACE)
        for m in _TOKEN_RE.finditer(s)
    ]


def _is_id(t: str) -> bool:
    return bool(t) and (t[0].isascii() and t[0].isalpha() or t[0] == "_")


def _digit(c: str) -> bool:
    """An ASCII decimal digit -- `str.isdigit` takes `٣` and `²` too (CF-PPLIMITS)."""
    return "0" <= c <= "9" and len(c) == 1


#: The one reason each rail gives for a macro name, and for a macro parameter, longer than
#: `IDENT_MAX` (CF-LIMITS): C11 5.2.4.1's 63 significant initial characters, the bound both lexers
#: hold an identifier to (CF-BUF). A macro name never reaches a lexer -- the preprocessor replaces
#: it -- so it is bounded where a directive reads it. The twin's preprocessor (`bcir_cpp.c`) holds a
#: name in 64 bytes and gives these reasons.
MACRO_NAME_TOO_LONG = "macro name is too long"
MACRO_PARAM_TOO_LONG = "macro parameter is too long"
_NEEDS_NAME = "conditional directive requires an identifier"
#: A name as the tokenizer reads one (`_TOKEN_RE`), so a directive reads the name its text spells: ASCII, the
#: one the twin's `macro_name` reads.
_NAME_RE = re.compile(r"[ \t]*([A-Za-z_]\w*)", re.ASCII)


def _macro_name(text: str, why: str) -> tuple[str, int]:
    """The macro name a directive reads at the start of `text` -- the one `#define` or `-D` defines,
    `#undef` removes, `#ifdef`/`#ifndef`/`#elifdef`/`#elifndef`/`defined` tests -- and the index just
    past it: the identifier there (`_NAME_RE`). A CPPError with `why`, the directive's own reason
    (the twin's), when none starts there, with MACRO_NAME_TOO_LONG when it is longer than IDENT_MAX, and
    with NONASCII when a non-ASCII character runs on from it -- `#ifdef café` beside `#define caf 5` had
    tested `café` here and `caf` on the twin (CF-PPLIMITS)."""
    m = _NAME_RE.match(text)
    if m is None:
        raise CPPError(why)
    if len(m.group(1)) > IDENT_MAX:
        raise CPPError(MACRO_NAME_TOO_LONG)
    if not text[m.end() : m.end() + 1].isascii():
        raise CPPError(NONASCII)
    return m.group(1), m.end()


#: The most parameters a function-like macro takes (the twin's `Macro.params`), and a parameter's name.
_MAX_PARAMS = 16
#: The twin's preprocessor holds a logical line to 8 190 bytes (`BCIR_CPP_LINE`), a macro's replacement to 1 023
#: (`Macro.body`) and an invocation to 16 arguments (`BCIR_CPP_ARGS`); this rail holds the same, in its words, so a
#: unit one rail refuses for its size the other does too (CF-PPSPLITS).
_MAX_LINE = 8190
_MAX_BODY = 1023
_MAX_ARGS = 16
_PARAM_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _params(rest: str, i: int) -> tuple[list[str], int]:
    """The parameter list of a function-like `#define` from just past its `(` at `rest[i]`, and the index just past
    its `)`: names separated by commas, with spaces and tabs around them, a last `...` (`__VA_ARGS__`). Read by the
    twin's grammar, for its reasons (CF-PPLIMITS) -- the oracle had split the text at commas and taken whatever lay
    between them as a parameter, so `F(a b)`, `F(1)`, `F(a, a)`, `F(a` and seventeen parameters defined a macro here
    that the twin refused, and `F(café)` one named `café`."""
    params: list[str] = []

    def skip(k: int) -> int:
        while rest[k : k + 1] in (" ", "\t"):
            k += 1
        return k

    while True:
        i = skip(i)
        if rest[i : i + 1] == ")":
            return params, i + 1
        if params:
            if rest[i : i + 1] != ",":
                raise CPPError("invalid macro parameter list")
            i = skip(i + 1)
            if i >= len(rest) or rest[i] == ")":
                raise CPPError("invalid macro parameter list")
        if len(params) >= _MAX_PARAMS:
            raise CPPError("too many macro parameters")
        if rest.startswith("...", i):
            params.append("__VA_ARGS__")
            i = skip(i + 3)
            if rest[i : i + 1] != ")":
                raise CPPError("variadic macro parameter must be last")
            return params, i + 1
        if not rest[i : i + 1].isascii():
            raise CPPError(NONASCII)
        m = _PARAM_RE.match(rest, i)
        if m is None:
            raise CPPError("invalid macro parameter")
        if len(m.group()) > IDENT_MAX:
            raise CPPError(MACRO_PARAM_TOO_LONG)
        if m.group() in params:
            raise CPPError("duplicate macro parameter")
        params.append(m.group())
        i = m.end()
        if not rest[i : i + 1].isascii():
            raise CPPError(NONASCII)


def _bound_names(toks: list[str]) -> list[str]:
    """`toks`, the tokens of an evaluated `#if`/`#elif`, refused when a name it looks up -- a macro
    name, though one too long to have been defined -- is longer than IDENT_MAX (the twin reads them
    before and after expansion)."""
    for t in toks:
        m = _NAME_RE.match(t)
        if m is not None and len(m.group(1)) > IDENT_MAX:
            raise CPPError(MACRO_NAME_TOO_LONG)
    return toks


class Preprocessor:
    def __init__(
        self,
        includes: dict | None = None,
        embeds: dict | None = None,
        search_paths: list | None = None,
        defines: dict | None = None,
        abi: TargetABI | None = None,
    ):
        self.includes = includes or {}  # name -> header text (the in-memory mount)
        self.abi = abi or HOST  # the target whose character types a `#if` reads (CF-PPARITH)
        self.embeds = embeds or {}  # name -> bytes
        self.search_paths = list(search_paths or [])  # -I dirs (+ the source dir): on-disk headers
        self._disk_cache: dict[str, str | None] = {}  # resolved header name -> text (or None)
        self.macros: dict[str, Macro] = {n: Macro(n, _tokens_ws(v)) for n, v in _PREDEFINED.items()}
        date, clock = _translation_datetime()  # __DATE__/__TIME__: object macros (string bodies)
        self.macros["__DATE__"] = Macro("__DATE__", _tokens_ws(f'"{date}"'))
        self.macros["__TIME__"] = Macro("__TIME__", _tokens_ws(f'"{clock}"'))
        for n, v in (defines or {}).items():  # -D name[=value]  (value "" -> defined as 1)
            _macro_name(n, "macro name must be an identifier")  # read as `#define` reads it
            self.macros[n] = Macro(n, _tokens_ws(str(v) if v != "" else "1"))
        self._depth = 0
        self._cur_file = "<source>"  # __FILE__: the file currently being processed
        self._cur_line = 0  # __LINE__: its presumed line number
        self._cur_spliced = False  # its continuation holds `__LINE__` (`_splice`)
        self._presumed = 0  # presumed line of the *next* line (#line sets it)
        self._incstack: list = []  # active #include sites: (including_file, line), outer-first
        self.linemap: list = []  # per output line: (file, line, include-stack snapshot)
        self.dep_paths: list = []  # on-disk headers resolved by _resolve, in first-hit order
        #   (the -M/-MM dependency-output source, Phase 3)

    # --- public ---
    def process(self, text: str, name: str = "<source>") -> str:
        # a NUL: the twin's drivers refuse it (`READ-ERR`), for a C string ends there (CF-PPLIMITS)
        if "\0" in text:
            raise CPPError("the source holds a NUL byte")
        out: list[str] = []
        self._incstack, self.linemap = [], []
        self._run(*self._logical_lines(text), out, name)
        return "\n".join(out) + "\n"

    def _out(self, out: list, text: str) -> None:
        """Append a finished output line, recording its provenance (origin file + presumed line + the
        active #include stack) in `linemap` so a diagnostic offset maps back to where it really is."""
        out.append(text)
        self.linemap.append((self._cur_file, self._cur_line, tuple(self._incstack)))

    # --- header resolution: the in-memory mount first, then the on-disk search path ---
    def _resolve(self, target: str) -> str | None:
        """The header text for `target`: the mounted map, else searched on disk (-I dirs + source
        dir), else None. Quoted and angle includes share the search path here (a driver MVP)."""
        if target in self.includes:
            return self.includes[target]
        if target in self._disk_cache:
            return self._disk_cache[target]
        import os  # noqa: PLC0415

        text = None
        for d in self.search_paths:
            p = os.path.join(d, target)
            if os.path.isfile(p):
                try:
                    text = read_bounded_text(p, "C header", max_bytes=16 << 20)
                except ValueError as exc:
                    raise CPPError(str(exc)) from exc
                self.dep_paths.append(p)  # first on-disk hit -> a build dependency (-M/-MM)
                break
        self._disk_cache[target] = text
        return text

    # --- line handling ---
    @staticmethod
    def _logical_lines(text: str) -> list[str]:
        # phase 2 then phase 3: splice backslash-newlines, then replace every comment with a space
        # (before directives are scanned, so a `#define` *inside* a comment is never executed and a
        # comment in a macro body / on a directive line is gone). Runs for the source and headers.
        # Phase 1 first: a CRLF end of line is a new-line, so a CRLF file splices and ends its directives as an LF
        # file does on both rails. A line then ends at a new-line and nowhere else -- not at a form feed, a `\x1c`,
        # a NEL or a U+2028, where `str.splitlines` ends one and the twin's reader does not: `return x\x1c + 1u;`
        # lowered here with the character gone and was refused there, and a NEL in code vanished before the reader
        # that refuses a character past ASCII saw it (CF-PPSPLITS).
        spliced, flagged = _splice(text.replace("\r\n", "\n"))
        lines = _strip_comments(spliced).split("\n")
        if (
            lines and lines[-1] == ""
        ):  # the new-line that ends the last line ends no further, empty line
            lines.pop()
        # the twin's bound, on the line as its reader sees it: after its comments are gone (a 70 KB comment on
        # one line lowers on both rails)
        for line in lines:
            if len(line.encode("utf-8")) > _MAX_LINE:
                raise CPPError("preprocessor line too long")
        return lines, flagged

    def _run(self, lines: list[str], flagged: frozenset, out: list[str], name: str) -> None:
        # conditional stack: each entry is [currently_active, any_branch_taken, parent_active, else_read]
        cond: list[list[bool]] = []

        def active() -> bool:
            return all(c[0] for c in cond)

        # __FILE__/__LINE__ track the current file + presumed line; the line starts at 1 and counts
        # up, but `#line` can reset both, and a nested #include saves/restores them (each file numbers
        # from 1 in its own name).
        saved = (self._cur_file, self._cur_line, self._presumed)
        self._cur_file, self._presumed = name, 1
        try:
            i = 0
            while i < len(lines):
                raw = lines[i]
                self._cur_spliced = i in flagged
                i += 1
                if self._presumed > MAX_PRESUMED_LINE:
                    raise CPPError(PRESUMED_RANGE)
                self._cur_line = self._presumed
                self._presumed += 1
                line = raw.lstrip(_DIRECTIVE_SPACE)
                if line.startswith("#"):
                    self._directive(line[1:].lstrip(_DIRECTIVE_SPACE), cond, out, name, active)
                    continue
                if active():
                    text, extra = self._source_line(raw, lines, i)
                    self._out(out, text)
                    # each line the invocation continued onto keeps its place: an empty output line of its own, so
                    # every line after it maps back to where it is (`linemap`, `__LINE__`)
                    for _ in range(extra):
                        self._cur_line = self._presumed
                        self._presumed += 1
                        self._out(out, "")
                    i += extra
        finally:
            self._cur_file, self._cur_line, self._presumed = saved
        if cond:
            raise CPPError(f"unterminated #if in {name}")

    def _source_line(self, raw: str, lines: list[str], i: int) -> tuple[str, int]:
        """The expansion of the text line `raw`, whose next line is `lines[i]`, and how many lines after it the
        expansion took. A new-line is white space inside a function-like macro's invocation (C11 6.10.3p10), so an
        argument list still open at the end of the line continues on the next, and a function-like macro's name
        that ends a line is invoked by a `(` that opens the next line that is not blank. Each line taken is joined to
        the text with a space and the whole expanded again (`_Incomplete`), held to the line bound. A directive
        where the arguments continue is refused (6.10.3p11), and so is `__LINE__` on a continued line, whose line
        neither rail tracks per token (`LINE_IN_CONTINUED_ARGS`). The twin's `cpp_process` joins the same lines."""
        text, extra = raw, 0
        while True:
            try:
                return self._expand_text(text, top=True), extra
            except _Incomplete as inc:
                j = i + extra
                if inc.open:
                    if j >= len(lines):
                        raise CPPError(UNTERMINATED_ARGS) from None
                    take = j + 1
                else:
                    k = j
                    while k < len(lines) and not lines[k].strip(_ASCII_SPACE):
                        k += 1
                    if k >= len(lines) or not lines[k].lstrip(_ASCII_SPACE).startswith("("):
                        return self._expand_text(
                            text
                        ), extra  # the name invokes nothing: it is itself
                    take = k + 1
                for nxt in lines[j:take]:
                    if nxt.lstrip(_DIRECTIVE_SPACE).startswith("#"):
                        raise CPPError(DIRECTIVE_IN_ARGS) from None
                    if "__LINE__" in _tokens(nxt) and "__LINE__" not in self.macros:
                        raise CPPError(LINE_IN_CONTINUED_ARGS) from None
                    text += " " + nxt
                extra = take - i
                if len(text.encode("utf-8")) > _MAX_LINE:
                    raise CPPError("preprocessor line too long") from None

    def _directive(self, d: str, cond, out, name, active) -> None:
        op = _DIRECTIVE_NAME.match(d).group()
        rest = d[len(op) :].strip(_ASCII_SPACE)
        parent = all(c[0] for c in cond)
        # a name running on past ASCII -- `#café`, `#\u00a0define` -- in a group read: the twin's reason
        if not d[len(op) : len(op) + 1].isascii() and active():
            raise CPPError(NONASCII)

        if op in ("ifdef", "ifndef", "if", "elifdef", "elifndef", "elif", "else", "endif"):
            self._conditional(op, rest, cond, parent)
            return
        if not active():
            return  # skip directives in an inactive branch
        if op == "define":
            self._define(rest)
        elif op == "undef":
            self.macros.pop(_macro_name(rest, "#undef requires an identifier")[0], None)
        elif op == "include":
            self._include(rest, out, name)
        elif op == "embed":
            self._out(out, self._embed(rest))
        elif op == "line":
            self._line(rest)
        elif op in ("error",):
            raise CPPError(f"#error {self._expand_text(rest)}")
        elif op == "pragma":
            marker = _pragma_stdc(
                rest
            )  # a standard pragma's line in the output; any other has no effect
            if marker:
                self._out(out, marker)
        elif op in ("warning", ""):
            pass  # accepted, no effect on lowering
        else:
            raise CPPError(f"unknown directive #{op}")

    def _conditional(self, op, rest, cond, parent) -> None:
        # A directive in a skipped group is processed only through its name (C11 6.10.1p6), as is
        # an `#elif...` after a group was taken: its operand is never read, so no macro name or
        # expression in it can refuse the unit.
        if op in ("ifdef", "ifndef", "if"):
            if op == "ifdef":
                taken = parent and self._defined(_macro_name(rest, _NEEDS_NAME)[0])
            elif op == "ifndef":
                taken = parent and not self._defined(_macro_name(rest, _NEEDS_NAME)[0])
            else:
                taken = parent and self._eval(rest) != 0
            if len(cond) >= MAX_COND_NESTING:
                raise CPPError(COND_TOO_DEEP)
            # a group: whether it is read, whether one of its parts was, its parent's state, its #else seen
            cond.append([parent and taken, taken, parent, False])
        elif op == "endif":
            if not cond:
                raise CPPError("#endif without #if")
            cond.pop()
        else:  # elif / elifdef / elifndef / else
            if not cond:
                raise CPPError(f"#{op} without #if")
            top = cond[-1]
            # a group's #else is its last part (C11 6.10.1p1's if-section), in a group read or skipped
            if top[3]:
                raise CPPError(f"#{op} after #else")
            par = top[2]
            if op == "else":
                top[3] = True
                take = not top[1]
            elif op == "elifdef":
                take = (not top[1]) and par and self._defined(_macro_name(rest, _NEEDS_NAME)[0])
            elif op == "elifndef":
                take = (not top[1]) and par and not self._defined(_macro_name(rest, _NEEDS_NAME)[0])
            else:  # elif
                take = (not top[1]) and (par and self._eval(rest) != 0)
            top[0] = par and take
            top[1] = top[1] or take

    # --- #define ---
    def _define(self, rest: str) -> None:
        nm, nameend = _macro_name(rest, "macro name must be an identifier")
        if nm not in self.macros and len(self.macros) >= _MAX_MACROS:
            raise CPPError(TOO_MANY_MACROS)
        if nameend < len(rest) and rest[nameend] == "(":  # function-like
            params, i = _params(rest, nameend + 1)
            variadic = bool(params) and params[-1] == "__VA_ARGS__"
            self.macros[nm] = Macro(nm, _tokens_ws(self._body(rest[i:])), params, variadic)
        else:  # object-like
            self.macros[nm] = Macro(nm, _tokens_ws(self._body(rest[nameend:])))

    @staticmethod
    def _body(text: str) -> str:
        """A macro's replacement text, held to the twin's `Macro.body` (CF-PPSPLITS)."""
        body = text.strip(_ASCII_SPACE)
        if len(body.encode("utf-8")) > _MAX_BODY:
            raise CPPError("macro replacement is too large")
        return body

    @staticmethod
    def _check_arity(mac, args: list) -> None:
        """As many arguments as parameters (C11 6.10.3p4), the variadic part free to be empty, and never more than
        the twin carries; `M()` of a macro of no parameters passes no argument (the twin's invocation reader)."""
        params = mac.params or []
        variadic = bool(params) and params[-1] == "__VA_ARGS__"
        need = len(params) - 1 if variadic else len(params)
        given = 0 if (len(args) == 1 and not args[0] and need == 0) else len(args)
        if len(args) > _MAX_ARGS or (not variadic and given > len(params)):
            raise CPPError("too many macro arguments")
        if given < need:
            raise CPPError("too few macro arguments")

    # --- #line ---
    def _line(self, rest: str) -> None:
        """`#line digits ["file"]` — the presumed line number of the *following* line becomes
        `digits` (decimal), and __FILE__ becomes `"file"` if given. Operands are macro-expanded
        first (C23 6.10.5). The number is a decimal digit sequence (6.10.4p3) in 1..2147483647, or the directive
        is refused, as the twin refuses it (CF-PPSPLITS: `#line 12abc` once read 12 here, nothing there)."""
        toks = self._expand(_tokens_ws(rest))
        if not toks or not re.fullmatch(r"[0-9]+", toks[0], re.ASCII):
            raise CPPError("#line number is not a decimal digit sequence")
        number = int(toks[0])
        if not 1 <= number <= 2147483647:
            raise CPPError("#line number is out of range")
        self._presumed = number
        for t in toks[1:]:  # an optional new file name
            if t[:1] == '"':
                self._cur_file = _unescape_str(t)
                break

    # --- #include / #embed ---
    def _include(self, rest: str, out, name) -> None:
        target, system, _after = self._header_operand(
            rest, "#include"
        )  # (tokens after it ignored, as Clang's)
        text = self._resolve(target)
        if text is None and system:
            # a standard header no search path holds: the frontend's own, for the target (`stdheaders`, CSUB-1) --
            # else one it models intrinsically (its types; the twin's `builtin_header`)
            text = header_text(target, self.abi)
            if text is None:
                return
        if (
            text is None
        ):  # in the twin's words, which had named the search path no more than these (CF-INCLUDEX)
            raise CPPError(f"#include {target} not found")
        # a NUL in a header, in the twin's words (`bcir_cpp.c`); the tokenizer had dropped it (CF-PPLIMITS)
        if "\0" in text:
            raise CPPError(f"#include {target} contains NUL")
        if self._depth >= 64:
            raise CPPError("#include nesting too deep")
        self._depth += 1
        self._incstack.append((name, self._cur_line))  # the #include site, for the diagnostic frame
        try:
            self._run(*self._logical_lines(text), out, target)
        finally:
            self._incstack.pop()
            self._depth -= 1

    def _has_header(self, operand: str) -> bool:
        """`__has_include`'s answer for `operand`: the header resolves, or is a `<...>` one this frontend supplies
        itself (`stdheaders`), as `#include` reads it (CSUB-1)."""
        target, system, _after = self._header_operand(operand, "__has_include")
        if self._resolve(target) is not None:
            return True
        return system and header_text(target, self.abi) is not None

    def _has_embed(self, operand: str) -> str:
        """`__has_embed`'s answer for `operand` (C23 6.10.1): 1 where the resource holds bytes, 2 where it is empty, 0
        where it is not found (`__STDC_EMBED_FOUND__`, `_EMPTY__`, `_NOT_FOUND__`), its name read as `#embed` reads
        one. It had answered 1 for an empty one, and the twin had not read the operator at all (CF-INCLUDEX)."""
        target, _system, after = self._header_operand(operand, "__has_embed")
        if after.strip(_ASCII_SPACE):
            raise CPPError(EMBED_PARAMETERS)
        data = self.embeds.get(target)
        return "0" if data is None else "1" if data else "2"

    def _embed(self, rest: str) -> str:
        target, _system, after = self._header_operand(rest, "#embed")
        # `limit(1)` and C23's other parameters: read by neither rail (CF-INCLUDEX)
        if after.strip(_ASCII_SPACE):
            raise CPPError(EMBED_PARAMETERS)
        data = self.embeds.get(target)
        if data is None:
            raise CPPError(f"#embed {target} not found")
        return ", ".join(str(b) for b in data)

    def _header_operand(self, rest: str, kind: str) -> tuple[str, bool, str]:
        """(the header's name, whether it is a `<...>` one, the text after it) of a `#include`, `#embed` or
        `__has_include` operand `rest` (`kind` names which, for the refusal), read as the twin's `header_operand`
        reads it (CF-INCLUDEX). A header name written as one, `"..."` or `<...>`, is read as it stands: no macro is
        replaced inside it (C11 6.10.2p2-3), where `<stdint.h>` had been expanded, so a macro named `stdint` changed
        the header. Any other operand is macro-expanded and must then be one (6.10.2p4): the twin had refused every
        computed operand (`malformed #include`), and the oracle had taken a bare name for a quoted one. A name whose
        `>` or `"` never comes, and one past 1023 bytes, are refused on both rails."""
        text = rest.strip(_ASCII_SPACE)
        if not text.startswith(("<", '"')):
            text = self._expand_text(text).strip(_ASCII_SPACE)
            if not text.startswith(("<", '"')):
                raise CPPError(f"malformed {kind}")
        end = text.find(">" if text[0] == "<" else '"', 1)
        if end < 0:
            raise CPPError(f"unterminated {kind} name")
        target = text[1:end]
        if len(target.encode("utf-8", "surrogatepass")) > 1023:
            raise CPPError(f"{kind} name too long")
        return target, text[0] == "<", text[end + 1 :]

    # --- macro expansion ---
    def _defined(self, name: str) -> bool:
        """Whether `name` is a defined macro for `#ifdef`/`defined()` — the macro table plus the
        dynamic predefined macros (`__FILE__`/`__LINE__`) and the `__has_*` feature-test operators,
        none of which are stored in the table."""
        return name in self.macros or name in _DYNAMIC or name in _HAS_OPS

    def _dynamic_value(self, t: str) -> str:
        """The expansion of a dynamic predefined macro at the current source position."""
        if t == "__LINE__":
            if self._cur_spliced:
                raise CPPError(LINE_ON_SPLICED)
            return str(self._cur_line)
        esc = self._cur_file.replace("\\", "\\\\").replace('"', '\\"')  # __FILE__: a string literal
        return f'"{esc}"'

    def _expand_text(self, text: str, top: bool = False) -> str:
        return _join(self._expand(_tokens_ws(text), top))

    def _expand(self, toks: list, top: bool = False) -> list[str]:
        """`toks` -- pairs of a token and whether white space comes before it -- fully macro-replaced (`_rescan`), each
        starting with no hide set. One expansion: its work (`_charge`) and the hide sets it makes (`_hide`) are counted
        afresh, so each source line and each directive's operand is held to the bounds on its own."""
        self._work = 0
        self._hides = {_NO_HIDE: _NO_HIDE}
        return [t for t, _, _ in self._rescan([(t, _NO_HIDE, ws) for t, ws in toks], top, 0)]

    def _charge(self, n: int) -> None:
        """Count `n` units of this expansion's work, refused past `_MAX_WORK` (`EXPANSION_TOO_LARGE`)."""
        self._work += n
        if self._work > _MAX_WORK:
            raise CPPError(EXPANSION_TOO_LARGE)

    def _hide(self, hs: frozenset) -> frozenset:
        """The hide set `hs`, kept once per expansion: one not seen before is charged an element each, as the twin's
        interned sets are (`hs_intern`)."""
        seen = self._hides.get(hs)
        if seen is None:
            self._charge(len(hs))
            self._hides[hs] = seen = hs
        return seen

    def _rescan(self, items: list, top: bool, depth: int) -> list:
        """Macro replacement of `items` -- triples of a token, its hide set and whether white space comes before it --
        by Prosser's algorithm (the one C11 6.10.3.4 describes): a macro's replacement is rescanned *along with the
        tokens after it* (6.10.3.4p1), so a replacement that ends in a function-like macro's name is invoked by a `(`
        that follows it (`#define G F`, `G(1)`), and a replacement may take its arguments from what follows (`#define
        LP f(`, `LP 1)`). A token once passed is output and never looked at again: `f LP 1)` of `#define LP (` leaves
        `f` itself. A token whose hide set holds its macro is painted (6.10.3.4p2) and stays itself. An object-like
        macro's replacement adds its name to the hide set of the name's token; a function-like one's adds its name to
        the intersection of the name's and the closing `)`'s. Iterative over a stack, so a long replacement chain
        recurses nowhere; only an argument's prescan recurses, `depth` deep, to `_MAX_PRESCAN_DEPTH`. `top`: the
        items are a source line's, which the next line may continue -- the end of them inside an invocation, or just
        after a function-like macro's name, raises `_Incomplete` (`_source_line`). The oracle had rescanned a
        replacement on its own, so `G(1)` stayed `F(1)`; the twin had rescanned a whole line until it stopped
        changing, with no hide sets, so `f(1)(2)` of `#define f(x) (x) + f` was `(1) + (2) + f` there, where C gives
        `(1) + f(2)` (CSUB-1)."""
        stack = items[::-1]
        out: list = []
        while stack:
            self._charge(1)
            t, hs, ws = stack.pop()
            if _is_id(t) and t in self.macros and t not in hs:
                mac = self.macros[t]
                if mac.params is None:  # object-like
                    # C 6.10.4.3: `##` pastes ANY two adjacent replacement-list tokens, not only ones adjacent to a
                    # parameter -- so an OBJECT-macro body `a##c` / `1##2` pastes too: the one substitute/paste path
                    self._push(
                        stack, *self._substitute(mac, [], self._hide(hs | {t}), depth, []), ws
                    )
                    continue
                if stack and stack[-1][0] == "(":  # function-like: invoked by a `(` next
                    args, close, commas = self._collect_args(stack, top)
                    self._check_arity(mac, args)
                    hide = self._hide(self._hide(hs & close) | {t})
                    self._push(stack, *self._substitute(mac, args, hide, depth, commas), ws)
                    continue
                if top and not stack:  # its `(` may open the next line
                    raise _Incomplete(False)
            elif _is_id(t) and t in _DYNAMIC:  # __FILE__ / __LINE__ (a #define wins)
                t = self._dynamic_value(t)
            elif t == "_Pragma" and stack and stack[-1][0] == "(":
                # `_Pragma("...")` is the pragma its destringized operand spells (C11 6.10.9): a standard one leaves its
                # marker in the text, where the directive leaves it a line; any other, nothing. Its one operand is
                # replaced first, as an argument is prescanned (Clang and GCC read `_Pragma(S(STDC FP_CONTRACT OFF))`
                # of `#define S(x) #x`), and must then be a string literal (the twin's `ppx_rescan_step`)
                args = self._collect_args(stack, top)[0]
                if len(args) != 1:
                    raise CPPError(PRAGMA_OPERAND)
                if depth >= _MAX_PRESCAN_DEPTH:
                    raise CPPError(EXPANSION_TOO_DEEP)
                text = _destringize(_pragma_operand(self._rescan(list(args[0]), False, depth + 1)))
                if text is None:
                    raise CPPError(PRAGMA_OPERAND)
                marker = _pragma_stdc(text)
                if not marker:
                    continue
                t, hs = marker, _NO_HIDE
            self._charge(_width(t))
            out.append((t, hs, ws))
        return out

    @staticmethod
    def _push(stack: list, rep: list, carry: bool, ws: bool) -> None:
        """`rep`, the replacement of a macro whose name had white space before it or not (`ws`), onto the pending
        `stack`: its first token takes the name's spacing, and the next pending token after it takes the white space
        an empty run at its end handed on (`carry`) -- or, where it is empty, the name's too: what `#` keeps of it
        (6.10.3.2p2), as Clang and GCC keep it (`S(a E/b)` of an empty `E` through a two-level `S` spells `"a /b"`,
        and `S(H()y)` of `#define H(p) x p` `"x y"`)."""
        if (carry or (ws and not rep)) and stack:
            t, h, _ = stack[-1]
            stack[-1] = (t, h, True)
        if rep:
            t, h, _ = rep[0]
            rep[0] = (t, h, ws)
            stack.extend(reversed(rep))

    def _collect_args(self, stack: list, top: bool) -> tuple[list, frozenset, list]:
        """The arguments of the invocation whose `(` is on top of the reversed `stack`, popped through the `)` that
        closes it: lists of (token, hide set, white space) split at the commas outside nested parentheses, the
        closing `)`'s hide set, and whether white space came before each comma between them (which `#__VA_ARGS__`
        spells). Running out of tokens is `_Incomplete` for a source line (`top`), else refused."""
        self._charge(1)
        stack.pop()  # the `(`
        depth, args, cur, commas = 0, [], [], []
        while stack:
            self._charge(1)
            item = stack.pop()
            t = item[0]
            if t == "(":
                depth += 1
            elif t == ")":
                if depth == 0:
                    args.append(cur)
                    return args, item[1], commas
                depth -= 1
            elif t == "," and depth == 0:
                args.append(cur)
                commas.append(item[2])
                cur = []
                continue
            cur.append(item)
        if top:
            raise _Incomplete(True)
        raise CPPError(UNTERMINATED_ARGS)

    def _substitute(
        self, mac: Macro, args: list, hs: frozenset, depth: int, commas: list
    ) -> tuple[list, bool]:
        """The replacement of an invocation of `mac` with `args`, each token's hide set joined with `hs` (Prosser's
        `hsadd`). C11/C23 6.10.4.1: a parameter has TWO replacement forms. As an operand of `#` or `##` it is the
        RAW argument (6.10.4.2, 6.10.4.3) -- an empty one a placemarker; everywhere else the argument COMPLETELY
        macro-replaced first, as if it were the rest of the file (the argument prescan, at `depth + 1`, refused past
        `_MAX_PRESCAN_DEPTH`) -- what makes the two-level `XSTR(__LINE__)` the line NUMBER, and an argument that is
        itself a macro call (`INC(VAL)` with `VAL == INC(5)`) expand all the way down. A prescan runs only for a
        parameter that is replaced so, and at most once: `S(F(1))` of `#define S(x) #x` stringizes `F(1)` even where
        `F` takes two arguments. `commas`: the spacing of the commas between the arguments, which the variadic
        part keeps, with no hide set. With the replacement, the white space an empty run at its end hands on."""
        params = mac.params or []
        amap: dict[str, list] = {}
        for k, p in enumerate(params):
            if p == "__VA_ARGS__":
                flat: list = []
                for n, a in enumerate(args[k:]):
                    if n:
                        flat.append((",", _NO_HIDE, commas[k + n - 1]))
                    flat += a
                amap[p] = flat
            else:
                amap[p] = args[k] if k < len(args) else []
        prescanned: dict[str, list] = {}

        def expanded(p: str) -> list:
            if p not in prescanned:
                if depth >= _MAX_PRESCAN_DEPTH:
                    raise CPPError(EXPANSION_TOO_DEEP)
                prescanned[p] = self._rescan(list(amap[p]), False, depth + 1)
            return prescanned[p]

        out, carry = self._subst_tokens(mac.body, amap, expanded)
        rep = [
            (t, self._hide(h | hs), ws) for t, h, ws in out if t
        ]  # a placemarker is gone once the pastes are done
        return rep, carry

    def _subst_tokens(self, body: list, amap: dict, expanded) -> tuple[list, bool]:
        """`body`'s tokens -- pairs of a token and whether white space comes before it -- with each parameter replaced
        (`_substitute`), `#` stringized and `##` pasted, as triples of a token, its hide set and its spacing: a body
        token's hide set empty, a pasted one's the intersection of its operands' (Prosser's `glue`). An empty operand
        of `##` is a placemarker (C 6.10.4.3): `a ## b` with an empty side yields the other side and no literal `##`,
        and `x a##b` of an empty `a` keeps `x` its own token. The left operand of `##` is the RAW argument too:
        `CAT(X, 2)` of `#define CAT(a, b) a##b` is `X2` whatever `X` names -- the oracle had pasted the prescanned one
        (`12`), and spliced an empty operand into the token before it (CSUB-1). A `#` stringizes only a parameter
        (6.10.3.2p1); before anything else it is a token (`#define H # x`). Each run a body token puts here -- itself,
        an argument, a stringized or pasted token, `__VA_OPT__`'s content -- takes that body token's spacing on its
        first token, and an empty run hands its white space on to the next (`put`) -- past the end of the list too,
        returned with the tokens: what `#` keeps (6.10.3.2p2)."""
        out: list = []
        carry = False  # white space an empty run handed on

        def put(run: list, ws: bool) -> None:
            nonlocal carry
            self._charge(len(run))
            if not run:
                carry = carry or ws
                return
            t, h, _ = run[0]
            out.append((t, h, ws or carry))
            out.extend(run[1:])
            carry = False

        i = 0
        while i < len(body):
            t, ws = body[i]
            nxt = body[i + 1][0] if i + 1 < len(body) else None
            if t == "__VA_OPT__" and nxt == "(":  # C23 __VA_OPT__
                content, i = _balanced(body, i + 1)
                inner, inner_carry = (
                    self._subst_tokens(content, amap, expanded)
                    if amap.get("__VA_ARGS__")
                    else ([], False)
                )
                put(inner, ws)
                carry = carry or inner_carry
                continue
            if t == "#" and nxt in amap:  # stringize (RAW arg)
                spelled = _stringize(amap[nxt])
                self._charge(_width(spelled))
                put([(spelled, _NO_HIDE, False)], ws)
                i += 2
                continue
            if t == "##" and nxt is not None:  # paste (RAW operands; placemarkers)
                right = amap[nxt] if nxt in amap else [(nxt, _NO_HIDE, body[i + 1][1])]
                if out and out[-1][0]:  # a token on the left
                    if right:
                        lt, lh, lws = out[-1]
                        glued = lt + right[0][0]
                        self._charge(_width(glued))
                        out[-1] = (glued, self._hide(lh & right[0][1]), lws)
                        put(right[1:], right[1][2] if len(right) > 1 else False)
                    # x ## placemarker -> x
                else:  # a placemarker on the left: it takes the right side's place
                    pws = out.pop()[2] if out else False
                    put(right if right else [("", _NO_HIDE, False)], pws)
                i += 2
                continue
            if t in amap:
                if nxt == "##":  # the left operand of `##`: the raw argument
                    put(amap[t] if amap[t] else [("", _NO_HIDE, False)], ws)
                else:
                    put(expanded(t), ws)  # the prescanned argument
                i += 1
                continue
            put([(t, _NO_HIDE, ws)], ws)
            i += 1
        return out, carry

    # --- constant-expression evaluation (#if / #elif) ---
    def _defined_walk(self, expr: str) -> str:
        """`expr` with each `defined X` and `defined(X)` replaced by 1 or 0, read token by token as the twin's
        `eval_if` reads it: a name longer than IDENT_MAX refused where it stands, a non-ASCII character outside a
        literal refused (NONASCII), and `defined`'s operand read as `#ifdef` reads one (`_macro_name`) -- no name,
        or `(` and a name with no `)`, refused as `malformed defined operator`. Two regular expressions had matched
        only a well-formed `defined` and left a malformed one standing, to be refused as a malformed expression
        (CF-PPLIMITS). A `__has_*` operator's parenthesized operand is its own (the passes below read it); the twin
        skips it as this does."""
        out, last, pos = [], 0, 0
        while (m := _TOKEN_RE.search(expr, pos)) is not None:
            t, pos = m.group(), m.end()
            if _is_id(t) and len(t) > IDENT_MAX:
                raise CPPError(MACRO_NAME_TOO_LONG)
            if not t[0].isascii():
                raise CPPError(NONASCII)
            if t == "defined":
                rest = expr[pos:]
                j = len(rest) - len(rest.lstrip(" \t"))
                if rest[j : j + 1] == "(":
                    name, k = _macro_name(rest[j + 1 :], _BAD_DEFINED)
                    close = _TOKEN_RE.search(rest, j + 1 + k)
                    if close is None or close.group() != ")":
                        raise CPPError(_BAD_DEFINED)
                    end = close.end()
                else:
                    name, end = _macro_name(rest, _BAD_DEFINED)
                out += [expr[last : m.start()], "1" if self._defined(name) else "0"]
                pos = last = m.end() + end
            elif t == "__has_include":
                # to the first `(` after it and the `)` that closes it, as the twin
                o = expr.find("(", pos)
                if o >= 0:
                    depth, e = 1, o + 1
                    while e < len(expr) and depth:
                        depth += {"(": 1, ")": -1}.get(expr[e], 0)
                        e += 1
                    pos = e
            elif t in _HAS_PAREN:  # a `(` next, then the tokens to the `)` that closes it
                o = _TOKEN_RE.search(expr, pos)
                if o is not None and o.group() == "(":
                    depth, pos = 1, o.end()
                    while depth and (a := _TOKEN_RE.search(expr, pos)) is not None:
                        pos = a.end()
                        depth += {"(": 1, ")": -1}.get(a.group(), 0)
        return "".join(out) + expr[last:]

    def _eval(self, expr: str) -> int:
        # handle defined / the __has_* operators BEFORE macro expansion, then expand. A `defined`
        # operand and every name the expression looks up, before and after expansion, are macro
        # names: each is bounded (CF-LIMITS).
        expr = self._defined_walk(expr)
        expr = re.sub(
            r"\b__has_include\s*\(([^)]*)\)",
            lambda m: "1" if self._has_header(m.group(1)) else "0",
            expr,
        )
        expr = re.sub(
            r"\b__has_embed\s*\(([^)]*)\)",
            lambda m: self._has_embed(m.group(1)),
            expr,
        )
        # feature-test macros for supported language features: only the L8 ABI attributes are
        # honoured today (no compiler builtins, no C23 [[...]] attributes), reported conservatively.
        expr = re.sub(
            r"\b__has_attribute\s*\(\s*(\w+)\s*\)",
            lambda m: "1" if m.group(1).strip("_") in _SUPPORTED_ATTRS else "0",
            expr,
            flags=re.ASCII,
        )
        expr = re.sub(r"\b__has_builtin\s*\([^)]*\)", "0", expr)
        # ... and of the C23 attributes, PORT-3's `bcir::timing` (1, as Clang answers for a vendor attribute it
        # implements) -- the standard ones each rail drops are reported absent, as before
        expr = re.sub(
            r"\b__has_c_attribute\s*\(([^)]*)\)",
            lambda m: "1" if _TIMING_ATTRIBUTE.fullmatch(m.group(1)) else "0",
            expr,
        )
        items = _tokens_ws(expr)
        _bound_names([t for t, _ in items])
        toks = self._expand(items)
        return _ConstEval(toks, self.abi).parse()


def _translation_datetime() -> tuple[str, str]:
    """The `__DATE__` ("Mmm dd yyyy", space-padded day) and `__TIME__` ("hh:mm:ss") strings. Frozen
    from `SOURCE_DATE_EPOCH` (the reproducible-builds convention, interpreted as UTC) when it is a
    plain integer, else the current UTC time. The C twin shares the exact convention, so the
    dual-rail output is byte-identical whenever the epoch is pinned."""
    import os, time  # noqa: PLC0415,E401

    epoch = os.environ.get("SOURCE_DATE_EPOCH", "")
    tm = time.gmtime(int(epoch)) if epoch.isascii() and epoch.isdigit() else time.gmtime()
    mon = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")[
        tm.tm_mon - 1
    ]
    return (
        f"{mon} {tm.tm_mday:2d} {tm.tm_year}",
        f"{tm.tm_hour:02d}:{tm.tm_min:02d}:{tm.tm_sec:02d}",
    )


def _balanced(toks: list, k: int) -> tuple[list, int]:
    """The items -- pairs of a replacement-list token and its spacing -- strictly inside the parenthesis at
    ``toks[k]`` (a ``(``) and the index just past the matching ``)`` (used for ``__VA_OPT__(...)``)."""
    j, depth, inner = k + 1, 1, []
    while j < len(toks):
        t = toks[j][0]
        if t == "(":
            depth += 1
        elif t == ")":
            depth -= 1
            if depth == 0:
                return inner, j + 1
        inner.append(toks[j])
        j += 1
    return inner, j


_DIGITS = frozenset("0123456789")
_IDSTART = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_")
_IDCHARS = _IDSTART | _DIGITS


def _splice(text: str) -> tuple[str, frozenset]:
    """Translation phase 2, the line count kept: each backslash-newline deleted -- each physical line but the last
    that ends with a backslash loses it and joins the next, as `str.replace("\\\n", "")` deletes them, one pass left
    to right -- and the new-lines it deleted put back where the logical line ends, so each line after it keeps its
    physical number. `__LINE__` after a spliced line had been one less for every splice above it, on both rails
    (CF-SPLICELINE; the twin's `splice_lines`). Also the (0-based) lines whose continuation holds the text
    `__LINE__`, which a `__LINE__` expanded there is refused on (`LINE_ON_SPLICED`)."""
    phys = text.split("\n")
    out: list[str] = []
    flagged: set[int] = set()
    k = 0
    while k < len(phys):
        start, parts, holds = len(out), [], False
        while k < len(phys) - 1 and phys[k].endswith("\\"):
            parts.append(phys[k][:-1])
            k += 1
            holds = holds or "__LINE__" in phys[k]
        parts.append(phys[k])
        k += 1
        out.append("".join(parts))
        out.extend([""] * (len(parts) - 1))
        if holds:
            flagged.add(start)
    return "\n".join(out), frozenset(flagged)


def _strip_comments(text: str) -> str:
    """Translation phase 3: replace every `//` and `/* */` comment with a single space, leaving
    string/char literals untouched. A block comment keeps the newlines it spanned, so `__LINE__`
    and the per-line directive scan stay aligned with the source. An identifier and a preprocessing number (6.4.2,
    6.4.8) are copied whole, so a C23 digit separator (`1'000`, `0xca'fe`) -- a `'` inside a pp-number -- is not
    mistaken for a char-literal quote, and the quote after an identifier is one: a `'` flanked by hex digits had been
    taken for a separator in `u8'a'` (and `case'a'`), the constant's closing quote then opening a literal that ran
    past the next comment, which survived as tokens (CF-CONSTEXPR2; the twin's `strip_comments`). A literal whose
    quote does not close ends at its line, as Clang and GCC end one (C 6.4p3 leaves it undefined): it had run on to the
    next quote anywhere after it, so the `'` of `don't` in a `#if 0` group kept a later `// it's` comment from being
    stripped, and the unit was refused (CF-STRIPQUOTE). The text is spliced first (phase 2), as the twin's is."""
    out: list[str] = []
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c in _IDCHARS or (c == "." and i + 1 < n and text[i + 1] in _DIGITS):
            j, num = i + 1, c not in _IDSTART  # a pp-number begins with a digit or `.digit`
            while j < n:
                ch = text[j]
                if num and ch in "eEpP" and j + 1 < n and text[j + 1] in "+-":
                    j += 2  # an exponent's sign
                elif num and ch == "'" and j + 1 < n and text[j + 1] in _IDCHARS:
                    j += 2  # a digit separator
                elif ch in _IDCHARS or (num and ch == "."):
                    j += 1
                else:
                    break
            out.append(text[i:j])
            i = j
            continue
        if c in "\"'":
            out.append(c)  # a string/char literal: copy verbatim
            i += 1
            while i < n:
                ch = text[i]
                if ch == "\\" and i + 1 < n:  # an escape: copy the pair (incl. \" \')
                    out.append(ch)
                    out.append(text[i + 1])
                    i += 2
                    continue
                # an open one ends at its line, as Clang's and GCC's does (CF-STRIPQUOTE)
                if ch == "\n":
                    break
                out.append(ch)
                i += 1
                if ch == c:  # the closing quote
                    break
            continue
        if c == "/" and i + 1 < n and text[i + 1] == "/":  # line comment -> one space
            i += 2
            while i < n and text[i] != "\n":
                i += 1
            out.append(" ")
            continue
        if c == "/" and i + 1 < n and text[i + 1] == "*":  # block comment -> space + kept \n's
            i += 2
            nl = 0
            while i + 1 < n and not (text[i] == "*" and text[i + 1] == "/"):
                if text[i] == "\n":
                    nl += 1
                i += 1
            i += 2  # consume the closing */
            out.append(" " + "\n" * nl)
            continue
        out.append(c)
        i += 1
    return "".join(out)


def _unescape_str(tok: str) -> str:
    """The bytes of a `"..."` string-literal token (drop the quotes, resolve `\\` escapes)."""
    body = tok[1:-1] if len(tok) >= 2 and tok[-1] == '"' else tok[1:]
    out, i = [], 0
    while i < len(body):
        if body[i] == "\\" and i + 1 < len(body):
            out.append(body[i + 1])
            i += 2
        else:
            out.append(body[i])
            i += 1
    return "".join(out)


# Two characters that, side by side, may begin a punctuator longer than the token they end (C 6.4.6):
# the first two of a multi-character one (the ellipsis's `..` is its own rule, in `_pastes`). Whether it
# does is maximal munch's to say (6.4p4): `+` then `++`, written with no space, lexes as `++` `+`, so
# `a + ++g` spelled `a+++g` is `(a++) + g`; `--` then `>` lexes as `--` `>` again. The twin keeps the
# same set (`bcir_cpp.c`, `pastes`).
_PASTE_PAIRS = frozenset(
    ("<<", "<=", ">>", ">=", "->", "++", "--", "==", "!=", "&&", "||", "##",
     "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=")
)  # fmt: skip
_PUNCT_RE = re.compile("|".join(re.escape(p) for p in _PUNCT))  # longest first: maximal munch


def _is_ppnum(t: str) -> bool:
    """Whether the preprocessing token `t` is a pp-number (C 6.4.8): a digit, or `.` and a digit, first."""
    return _digit(t[:1]) or (t[:1] == "." and _digit(t[1:2]))


def _pastes(prev: str, t: str) -> bool:
    """Whether the token `t`, written right after the token `prev`, would lex as part of another token:
    two words run together, a comment opens (`y / *p` spelled `y/*p`, C 6.4.9), a punctuator runs on
    into a longer one, two `.` start an ellipsis (`..` is no punctuator, so maximal munch over two
    tokens cannot see it), a pp-number runs on through a `.`, an exponent's sign or a `'` (C23's digit separator,
    6.4.8: `1.5 'c'` spelled `1.5'c'` is one pp-number, on both rails until CSUB-1), or a `.` begins a number. A
    space between them keeps them two (the twin's `pastes`, byte for byte)."""
    a, b = prev[-1], t[0]
    if (_is_id(a) or _digit(a)) and (_is_id(b) or _digit(b)):
        return True
    if (a == "/" and b in "*/") or (a == "." and b == "."):
        return True
    if a + b in _PASTE_PAIRS:
        m = _PUNCT_RE.match(prev + t[:2])
        if m is not None and len(m.group()) > len(prev):
            return True
    if _is_ppnum(prev) and (b in ".'" or (a in "eEpP" and b in "+-")):
        return True
    if b == "'" and a in "LuU8":  # a word that may be an encoding prefix (CF-PPARITH)
        return True
    return a == "." and _digit(b)


def _pragma_stdc(text: str) -> str | None:
    """The marker a pragma whose text after `pragma` is `text` writes out (`PRAGMA_STDC_MARKER`), or None for one not
    in the STDC namespace, which has no effect; a standard pragma the rails do not take is refused. Its tokens are read
    as written: no macro replaces a word of one (C11 6.10.6p2). The twin's `pragma_stdc`."""
    toks = _tokens(text)
    if not toks or toks[0] != "STDC":
        return None
    name = toks[1] if len(toks) > 1 else ""
    if name in PRAGMA_STDC_ROUNDING:
        raise CPPError(f"pragma STDC {name} {PRAGMA_STDC_NO_FENV}")
    if name not in PRAGMA_STDC_NAMES:
        raise CPPError(PRAGMA_STDC_UNKNOWN)
    switch = toks[2] if len(toks) > 2 else ""
    if switch not in PRAGMA_STDC_SWITCHES:
        raise CPPError(PRAGMA_STDC_SWITCH)
    if len(toks) > 3:
        raise CPPError(PRAGMA_STDC_EXTRA)
    if name == "FENV_ACCESS" and switch == "ON":
        raise CPPError(f"pragma STDC FENV_ACCESS ON {PRAGMA_STDC_NO_FENV}")
    return f"{PRAGMA_STDC_MARKER}{name}_{switch}"


def _pragma_operand(arg: list) -> str:
    """The spelling of `_Pragma`'s one argument when it is one token, or an encoding prefix and the string literal
    written against it (`L"..."`, which each preprocessor reads as two tokens); else "" (no string literal)."""
    if len(arg) == 1:
        return arg[0][0]
    if (
        len(arg) == 2
        and arg[0][0] in ("u8", "L", "u", "U")
        and arg[1][0].startswith('"')
        and not arg[1][2]
    ):
        return arg[0][0] + arg[1][0]
    return ""


def _destringize(lit: str) -> str | None:
    """`_Pragma`'s operand (C11 6.10.9p1): the string literal `lit` with its encoding prefix and its quotes deleted,
    each `\\"` a `"` and each `\\\\` a `\\`, then its comments replaced (phase 3, `_strip_comments`); None when `lit` is no
    string literal, or one its line ends before it closes. The twin's `destringize`."""
    body = lit
    for pfx in ("u8", "L", "u", "U"):
        if body.startswith(pfx + '"'):
            body = body[len(pfx) :]
            break
    if not body.startswith('"'):
        return None
    out, i, n = [], 1, len(body)
    while i < n:
        ch = body[i]
        if ch == "\\" and i + 1 < n:
            nx = body[i + 1]
            out.append(nx if nx in '"\\' else ch + nx)
            i += 2
        elif ch == '"':
            return _strip_comments("".join(out)) if i == n - 1 else None
        else:
            out.append(ch)
            i += 1
    return None


def _join(toks: list[str]) -> str:
    """The tokens as one line of text, with a space only between two that would otherwise lex as
    another (`_pastes`), so the text re-lexes to exactly these tokens."""
    out, prev = "", ""
    for t in toks:
        if not t:
            continue
        if prev and _pastes(prev, t):
            out += " "
        out += t
        prev = t
    return out


def _stringize(items: list) -> str:
    """The `#`-operator spelling of an argument (C11 6.10.3.2p2): its preprocessing tokens -- `items`, each a token,
    its hide set and whether white space came before it -- with one space where white space came between two of them
    and none elsewhere, the leading and trailing white space gone, wrapped in `"..."`: `S(a + b)` is `"a + b"` and
    `S(a+b)` `"a+b"`, as Clang and GCC spell them (both rails had spelled the tokens as `_join` writes a line, `"a+b"`
    for both, CSUB-1). A `\\` is inserted before each `"` and `\\` *that is part of a character-constant or
    string-literal token* -- and ONLY there: a bare backslash floating in the token stream (`S(a\\b)` -> `"a\\b"`,
    like clang/gcc) is NOT doubled, but one inside a literal is (`S("q")` -> `"\\"q\\""`, `S("c:\\t")` ->
    `"\\"c:\\\\t\\""`). So the escape is applied per-token to literals, not blanket to the joined text."""
    out = []
    for n, (t, _, ws) in enumerate(items):
        if n and ws:
            out.append(" ")
        if (t[:1] in ('"', "'") or _CHAR_TOKEN.match(t)) and len(
            t
        ) >= 2:  # a literal -> escape \ and "
            out.append(t.replace("\\", "\\\\").replace('"', '\\"'))
        else:  # any other token, incl. a bare `\`, verbatim
            out.append(t)
    return '"' + "".join(out) + '"'


#: The reasons both rails refuse a `#if`/`#elif` expression for (CF-PPARITH; the twin's `bcir_cpp.c` gives the same
#: words). One the grammar does not admit -- nothing, a token no operand or operator is (a string, a floating
#: constant, `=`), two operands with no operator between them, an unclosed `(`, a `?` with no `:` -- is malformed,
#: wherever it stands. The rest are C's undefined behaviour or constraint violations in an evaluated operand (6.6p3,
#: 6.6p4, 6.5.5p5, 6.5.7p3-4): a signed result past `intmax_t`, a division by zero, a shift by a negative count or
#: by 64 or more, a negative value shifted left, a comma operator. An operand C leaves unevaluated -- the right of
#: `&&` after 0 and of `||` after a nonzero, the arm of `?:` not taken -- refuses for none of them.
PP_MALFORMED = "malformed #if expression"
PP_OVERFLOW = "integer overflow in #if expression"
PP_SHIFT = "invalid shift in #if expression"
PP_DIVZERO = "division by zero in #if expression"
PP_COMMA = "comma operator in #if expression"
#: The bounds the twin holds a `#if` to, held here too: 512 tokens after expansion, each at most 63 characters, and
#: at most 63 nested parentheses and conditional operators (C11 5.2.4.1's minimum).
PP_TOO_MANY = "too many tokens in #if expression"
PP_SPELLING_LONG = "preprocessor token too long"
PP_DEEP = "#if expression nested too deeply"
_PP_MAX_TOKENS, _PP_MAX_TOKEN, _PP_MAX_DEPTH = 512, 63, 63

_M64 = (1 << 64) - 1
_IMAX = (1 << 63) - 1
_CHAR_TOKEN = re.compile(r"(?:u8|[LuU])?'")


@dataclass(frozen=True)
class _PPValue:
    """A `#if` operand (C11 6.10.1p4): its 64 bits, and whether it is a `uintmax_t` (else an `intmax_t`)."""

    bits: int
    unsigned: bool

    def signed(self) -> int:
        return self.bits - (1 << 64) if self.bits >> 63 else self.bits

    def value(self) -> int:
        return self.bits if self.unsigned else self.signed()


_ZERO, _ONE = _PPValue(0, False), _PPValue(1, False)


class _ConstEval:
    """The `#if`/`#elif` constant expression (C11 6.10.1), evaluated as C says: every operand an `intmax_t` or a
    `uintmax_t` -- an integer constant unsigned where its suffix has `u` or its value is past `INTMAX_MAX`, a
    character constant by the target's character types, `true` 1 and any other identifier 0 -- and each operator by
    the usual arithmetic conversions (an unsigned operand makes both unsigned; a shift takes its left operand's
    type; `!`, a comparison, `&&` and `||` give an `int`). Python's unbounded `int` had read `-1 > 0u` as false and
    `0xFFFFFFFFFFFFFFFF == -1` had raised a bare ValueError; a character constant had been 0, `?:` taken whole and an
    unclosed `(` or a trailing token ignored (CF-PPARITH; the twin's `ce_*`)."""

    _BINARY = {
        "||": 1, "&&": 2, "|": 3, "^": 4, "&": 5, "==": 6, "!=": 6, "<": 7, ">": 7, "<=": 7, ">=": 7,
        "<<": 8, ">>": 8, "+": 9, "-": 9, "*": 10, "/": 10, "%": 10,
    }  # fmt: skip

    def __init__(self, toks: list[str], abi: TargetABI):
        for k, t in enumerate(
            toks
        ):  # each token in turn, as the twin reads them: its name, its length, its count
            _bound_names([t])
            if len(t) > _PP_MAX_TOKEN:
                raise CPPError(PP_SPELLING_LONG)
            if k >= _PP_MAX_TOKENS:
                raise CPPError(PP_TOO_MANY)
        self.t, self.i, self.abi = toks, 0, abi

    def parse(self) -> int:
        v = self._comma(True, 0)
        if self.i != len(self.t):
            raise CPPError(PP_MALFORMED)
        return int(v.bits != 0)

    def _peek(self):
        return self.t[self.i] if self.i < len(self.t) else None

    def _expect(self, tok: str) -> None:
        if self._peek() != tok:
            raise CPPError(PP_MALFORMED)
        self.i += 1

    def _comma(self, live: bool, depth: int) -> _PPValue:
        v = self._cond(live, depth)
        while self._peek() == ",":
            if live:
                raise CPPError(PP_COMMA)
            self.i += 1
            v = self._cond(live, depth)
        return v

    def _cond(self, live: bool, depth: int) -> _PPValue:
        c = self._binary(1, live, depth)
        if self._peek() != "?":
            return c
        if depth >= _PP_MAX_DEPTH:
            raise CPPError(PP_DEEP)
        self.i += 1
        a = self._comma(live and c.bits != 0, depth + 1)
        self._expect(":")
        b = self._cond(live and c.bits == 0, depth + 1)
        return _PPValue((a if c.bits else b).bits, a.unsigned or b.unsigned)

    def _binary(self, minp: int, live: bool, depth: int) -> _PPValue:
        lhs = self._unary(live, depth)
        while True:
            op = self._peek()
            p = self._BINARY.get(op)
            if p is None or p < minp:
                return lhs
            self.i += 1
            rlive = live and not (op == "&&" and not lhs.bits) and not (op == "||" and lhs.bits)
            lhs = _apply(op, lhs, self._binary(p + 1, rlive, depth), live)

    def _unary(self, live: bool, depth: int) -> _PPValue:
        ops = []
        while self._peek() in ("+", "-", "~", "!"):
            ops.append(self.t[self.i])
            self.i += 1
        v = self._primary(live, depth)
        for op in reversed(ops):
            if op == "!":
                v = _PPValue(int(v.bits == 0), False)
            elif op == "~":
                v = _PPValue(~v.bits & _M64, v.unsigned)
            elif op == "-":
                if not v.unsigned and v.bits == 1 << 63 and live:
                    raise CPPError(PP_OVERFLOW)
                v = _PPValue(-v.bits & _M64, v.unsigned)
        return v

    def _primary(self, live: bool, depth: int) -> _PPValue:
        t = self._peek()
        if t is None:
            raise CPPError(PP_MALFORMED)
        self.i += 1
        if t == "(":
            if depth >= _PP_MAX_DEPTH:
                raise CPPError(PP_DEEP)
            v = self._comma(live, depth + 1)
            self._expect(")")
            return v
        if _digit(t[:1]):
            return _int_lit(t)
        if _CHAR_TOKEN.match(t):
            return _char_lit(t, self.abi)
        if _NAME_RE.fullmatch(t):
            return (
                _ONE if t == "true" else _ZERO
            )  # C23 6.10.1p11: `true` is 1, any other identifier 0
        raise CPPError(PP_MALFORMED)


def _int_lit(t: str) -> _PPValue:
    """An integer constant of a `#if`, read as the lexer reads one (`clex.parse_int_literal`): its digits checked
    against its base and its suffix checked, a malformed one (`08`, `1lL`) or one no type holds refused as the lexer
    refuses it, in an operand C leaves unevaluated too, for it is no constant at all (CF-SUFFIX). It is a
    `uintmax_t` where its suffix has `u` or its value is past `INTMAX_MAX` (6.10.1p4; a hexadecimal, octal or binary
    one: 6.4.4.1p5), else an `intmax_t` (CF-PPARITH)."""
    try:
        value = parse_int_literal(t)
        _value, _decimal, suffix = int_literal_parts(t)
    except CLexError as e:
        raise CPPError(str(e)) from None
    return _PPValue(value, "u" in suffix.lower() or value > _IMAX)


def _char_lit(t: str, abi) -> _PPValue:
    """A character constant of a `#if` (6.10.1p4), read as Clang and GCC read one: a plain one by the target's plain
    `char` -- its byte sign-extended, or zero-extended and the operand a `uintmax_t` where `char` is unsigned (so
    `'a' - 98 < 0` is false on AArch64); a multi-character one packed big-endian into an `int`'s 32 bits and
    extended likewise -- a `u8` one an `unsigned char`, a `u` and a `U` one `char16_t` and `char32_t`, unsigned, an
    `L` one the target's `wchar_t`. Refused for `clex.CHAR_UNSUPPORTED` in any operand (CF-PPARITH)."""
    bits = 8 * abi.wchar_size
    try:
        prefix, units = char_constant_units(t, bits)
    except CLexError as e:
        raise CPPError(str(e)) from None
    if prefix == "":
        bits, signed, v = 8, abi.char_signed, units[0]
        if len(units) > 1:
            bits, v = 32, 0
            for u in units:
                v = ((v << 8) | u) & 0xFFFFFFFF
    elif prefix == "L":
        signed, v = abi.wchar_signed, units[0]
    else:
        bits, signed, v = {"u8": 8, "u": 16, "U": 32}[prefix], False, units[0]
    if signed and v >> (bits - 1):
        v -= 1 << bits
    return _PPValue(v & _M64, not signed)


def _apply(op: str, a: _PPValue, b: _PPValue, live: bool) -> _PPValue:
    """`a op b` in C's `#if` arithmetic; `live` where C evaluates it, so its undefined behaviour refuses the unit
    (an unevaluated one's value is never read, but its type still decides a `?:`'s)."""
    if op in ("||", "&&"):
        return _PPValue(
            int(bool(a.bits) or bool(b.bits)) if op == "||" else int(bool(a.bits) and bool(b.bits)),
            False,
        )
    if op in ("<<", ">>"):
        n = b.value()
        if not 0 <= n < 64:
            if live:
                raise CPPError(PP_SHIFT)
            return _PPValue(0, a.unsigned)
        if op == ">>":
            return _PPValue((a.bits if a.unsigned else a.signed()) >> n & _M64, a.unsigned)
        if not a.unsigned and live and (a.signed() < 0 or a.signed() << n > _IMAX):
            raise CPPError(PP_OVERFLOW)
        return _PPValue(a.bits << n & _M64, a.unsigned)
    u = a.unsigned or b.unsigned
    x, y = (a.bits, b.bits) if u else (a.signed(), b.signed())
    if op in ("==", "!=", "<", ">", "<=", ">="):
        return _PPValue(
            int(
                {"==": x == y, "!=": x != y, "<": x < y, ">": x > y, "<=": x <= y, ">=": x >= y}[op]
            ),
            False,
        )
    if op in ("&", "|", "^"):
        return _PPValue({"&": x & y, "|": x | y, "^": x ^ y}[op] & _M64, u)
    if op in ("/", "%"):
        if y == 0:
            if live:
                raise CPPError(PP_DIVZERO)
            return _PPValue(0, u)
        q = abs(x) // abs(y) * (1 if (x < 0) == (y < 0) else -1)  # C truncates toward zero
        if (
            not u and q > _IMAX and live
        ):  # INTMAX_MIN / -1, whose remainder is undefined too (6.5.5p6)
            raise CPPError(PP_OVERFLOW)
        r = q if op == "/" else x - q * y
    else:
        r = {"+": x + y, "-": x - y, "*": x * y}[op]
    if not u and not -(1 << 63) <= r <= _IMAX and live:
        raise CPPError(PP_OVERFLOW)
    return _PPValue(r & _M64, u)


def preprocess(
    text: str,
    *,
    includes: dict | None = None,
    embeds: dict | None = None,
    search_paths: list | None = None,
    defines: dict | None = None,
    name: str = "<source>",
    return_map: bool = False,
    abi: TargetABI | None = None,
):
    """Preprocess `text` to the flat translation-unit string. With `return_map=True`, also return the
    per-output-line provenance map (file, line, #include stack) so diagnostics resolve to their
    origin file even across inlined includes. `abi` is the target whose character types a `#if` reads (the host's,
    x86-64 Linux, when None; CF-PPARITH)."""
    p = Preprocessor(includes, embeds, search_paths, defines, abi)
    out = p.process(text, name)
    return (out, p.linemap) if return_map else out

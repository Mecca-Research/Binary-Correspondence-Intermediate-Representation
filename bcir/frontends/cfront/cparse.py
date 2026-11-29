"""Recursive-descent parser for the C-frontend subset (L1–L4) → the `cast` AST.

Grammar (the slice drivers/kernels need): a translation unit is a sequence of struct/union
declarations and function definitions; statements are declarations, assignments, returns, `if`/
`while` (parsed for grammar stability; lowered at L6), and expression statements; expressions use
standard C precedence with `[]` / `.` / `->` / call postfixes.
"""

from __future__ import annotations

import dataclasses
import re

from . import cast
from .abi import HOST
from .clex import KEYWORDS, Tok, char_constant, parse_int_literal, tokenize
from .cpp import PRAGMA_STDC_MARKER, pragma_stdc_place
from .ctype_model import int_literal_type
from .ctype_model import HALF_FLOATS, is_scalar_name
from .diagnostics import FixIt, SourceDiagnostic, Span
from ...model import Timing
from .lower import (
    ICE_NOT,
    BF_WIDTH,
    DIM_RANGE,
    ENUM_INCOMPLETE,
    ENUM_NOT_INT,
    AGG_BLOCK_TAGGED,
    AGG_TYPE_NAME,
    ALIGN_AGG,
    ALIGN_LARGE,
    ALIGN_PLACE,
    ALIGN_POW2,
    ALIGN_TYPE,
    FN_RET_FP,
    FP_PARAM_ROWS,
    FP_PARAM_VLA,
    GENERIC_QUALIFIED,
    QUAL_DEEP,
    QUAL_LEVELS,
    ROW_PTR_ELEM,
    ROW_PTR_PLACE,
    TYPEOF_SCOPE,
    OFFSETOF_BITFIELD,
    OFFSETOF_DESIGNATOR,
    OFFSETOF_INCOMPLETE,
    OFFSETOF_NOT_AGG,
    STATIC_ASSERT_FAILED,
    ATTR_VENDOR,
    VENDOR_HINTS,
    VENDOR_PREFIXES,
    TIMING_COUNT,
    TIMING_COUNTS,
    TIMING_FIELD,
    TIMING_FIELDS,
    TIMING_FLAG,
    TIMING_NESTED,
    TIMING_PLACE,
    TIMING_SYNTAX,
    TIMING_TEXT,
    TIMING_TEXTS,
    TIMING_TWICE,
    TIMING_UNKNOWN,
    TYPE_NAME_NAMED,
    CAST_ARRAY,
    ATOMIC_LITERAL,
    VOLATILE_PTR,
    CLowerError,
    fold_constant,
    layout_aggregates,
)


#: the spellings of PORT-3's attribute, `bcir::timing` (C23 6.7.13.2: a prefix and a token may be written `__x__`)
_BCIR_PREFIX = frozenset({"bcir", "__bcir__"})
_TIMING_NAME = frozenset({"timing", "__timing__"})
#: a timing name's literal, whole: its quotes and at most 63 letters, digits, `_`, `.` and `-` (`TIMING_TEXT`)
_TIMING_LITERAL = re.compile(r'"[A-Za-z0-9_.\-]{0,63}"', re.ASCII)


def _bare(name: str) -> str:
    """An attribute prefix or name with the `__x__` spelling C23 6.7.13.2 allows taken off."""
    return name[2:-2] if len(name) > 4 and name.startswith("__") and name.endswith("__") else name


def _name_rooted(node) -> bool:
    """`node` is a name and its `[..]` `.m` `->m` selectors, `v`, `a[i]`, `p->in` -- the operand the twin's CF-PAREN
    pass takes in `(&P)->m` (`up_operand_end`)."""
    while isinstance(node, (cast.Member, cast.Index)):
        node = node.base
    return isinstance(node, cast.Name)


def _row_ptr_rows_ok(base: cast.TypeRef, dims: tuple) -> bool:
    """Whether `base [dims]` is a row a pointer to an array may point at -- a member's `T (*m)[N]` (CSUB-2d) and a cast's
    `(T (*)[N])` (CSUB-2f) alike: one dimension of 1 to 65535 plain scalars -- not a pointer, a typedef'd array, a
    function pointer, a struct or union, a `typeof`, a `_BitInt`, a `va_list`, `void`, a volatile or `_Atomic` one
    (`ROW_PTR_ELEM`; the twin's `row_ptr_row_ok`)."""
    return not (
        len(dims) != 1
        or not 0 < dims[0] <= 65535
        or base.ptr
        or base.array
        or base.funcptr
        or base.aggregate
        or base.typeof_var
        or base.typeof_expr is not None
        or base.bit_width
        or base.base in ("va_list", "void")
        or "volatile" in base.quals
        or "_Atomic" in base.quals
    )


class CParseError(Exception):
    """A parse error. `pos` is the source byte offset of the offending token (for the caret); `fixit`
    is an optional suggested edit (e.g. inserting a missing `;`)."""

    def __init__(self, message: str, pos: int | None = None, fixit: "FixIt | None" = None):
        super().__init__(message)
        self.pos = pos
        self.fixit = fixit


#: `_Static_assert` (C11 6.7.10) and `static_assert` (C23's keyword; C11's <assert.h> macro for it).
_STATIC_ASSERT = ("_Static_assert", "static_assert")
#: The floating constants <math.h> spells with a builtin (`stdheaders`): each a constant of the type its name ends in,
#: spelled as written for the backend, which reads it as the C library's header does (CSUB-1; the twin's
#: `float_builtin`). `__builtin_nan*` takes the empty string literal, the rest nothing.
_FLOAT_BUILTINS = frozenset(
    {
        "__builtin_nanf",
        "__builtin_nan",
        "__builtin_nanl",
        "__builtin_inff",
        "__builtin_inf",
        "__builtin_infl",
    }
    | {"__builtin_huge_valf", "__builtin_huge_val", "__builtin_huge_vall"}
)

# punctuation whose absence is a high-confidence fix-it: suggest inserting it after the prior token.
_FIXABLE_PUNCT = frozenset({";", ")", "}", "]"})

# Recursion-depth cap for the recursive-descent grammar. A pathologically deeply-nested input (e.g.
# 100000 nested `(`, `{{{...}}}`, or `int a[((((...))))]`) would otherwise drive the mutually-recursive
# descent (_comma/_assign/_ternary/_binary/_unary/_postfix/_primary->`(`->_comma; _block<->_stmt;
# _init_value; _type_spec; _const_eval) past Python's native recursion limit and raise an UNCAUGHT
# RecursionError -- which is NOT in pipeline._FALLBACK_PHASE, so compile_with_fallback would CRASH instead
# of routing to fallback. _descend() bumps a depth counter at every recursive-cycle entry and raises a
# clean CParseError ("nesting too deep") on overflow; CParseError IS a fallback phase, so deep input
# routes to LLVM (needs_fallback=True) exactly as the C twin returns a clean rc-1 PARSE-ERR -- the two
# rails agree on the over-deep boundary. The cap is set well below the per-level frame budget that trips
# Python's default 1000-frame limit (~17 frames/level -> RecursionError near depth 58), so this guard
# fires FIRST with a clean error rather than a crash, yet far above any real program's nesting.
_MAX_DEPTH = 50


# type-start keywords (a statement beginning with one of these is a declaration).
def ast_walk(node):
    """Yield `node` and every cast-node reachable from it (dataclass fields, tuples/lists) --
    a generic expression-tree walk for structural guards (e.g. no-call-in-global-init)."""
    import dataclasses  # noqa: PLC0415

    stack = [node]
    while stack:
        cur = stack.pop()
        if isinstance(cur, (tuple, list)):
            stack.extend(cur)
        elif dataclasses.is_dataclass(cur) and not isinstance(cur, type):
            yield cur
            stack.extend(getattr(cur, f.name) for f in dataclasses.fields(cur))


_TYPE_KW = frozenset(
    {
        "void",
        "_Bool",
        "bool",
        "char",
        "short",
        "int",
        "long",
        "unsigned",
        "signed",
        "float",
        "double",
        "_Float16",
        "__bf16",
        "_Complex",
        "complex",
        "const",
        "volatile",
        "static",
        "extern",
        "inline",
        "_Thread_local",
        "thread_local",
        "struct",
        "union",
        "_BitInt",
    }
)  # C23 bit-precise integer `_BitInt(N)` (a type-start keyword)
# the qualifiers a `*` may carry (C11 6.7.6.1p1), by the name a function type spells each with
_PTR_QUAL = {
    "const": "const",
    "volatile": "volatile",
    "restrict": "restrict",
    "__restrict": "restrict",
    "__restrict__": "restrict",
}


def _qual_levels(levels: tuple, pos: int | None = None) -> tuple:
    """`levels`, the qualifiers of each `*` from the base out, refused when one past the eighth is qualified
    (`QUAL_DEEP`, as the twin's per-level masks refuse it, CF-QUALS)."""
    if any(levels[QUAL_LEVELS:]):
        raise CParseError(QUAL_DEEP, pos=pos)
    return levels


def _join_levels(inner: cast.TypeRef, n: int, outer: tuple) -> tuple:
    """The qualifiers of each `*` of `inner`'s pointer levels, then of `n` more around them (`outer`, one tuple
    per `*`): the `ptr_quals` of a declarator over a type that is a pointer already -- `typedef char *str_t;
    str_t *const *p` is `char **const *` (CF-QUALS). () when none is qualified."""
    levels = tuple(inner.ptr_quals or ((),) * inner.ptr) + tuple(outer or ((),) * n)
    return _qual_levels(levels) if any(levels) else ()


# the qualifiers and storage classes a declaration may spell after its type specifier (C11 6.7p1)
_TRAILING_SPEC = frozenset(
    {"const", "volatile", "static", "extern", "inline", "_Thread_local", "thread_local"}
)
# ... and the ones a file-scope declaration of objects may spell before a struct or union it defines
_OBJECT_SPEC = frozenset({"const", "volatile", "static", "extern", "_Thread_local", "thread_local"})
# thread storage duration (C11 6.2.4p4): the C11 keyword and C23's
_THREAD_SPEC = frozenset({"_Thread_local", "thread_local"})
# `typeof` / `typeof_unqual` (C23) / `__typeof__` (GNU): a type-specifier whose type is the operand's
# -- supported for a type-name operand `typeof(int*)` and a bare in-scope variable `typeof(x)`.
_TYPEOF_KW = frozenset({"typeof", "typeof_unqual", "__typeof__"})
# binary operators by ascending precedence groups (C order).
_PRECEDENCE = [
    ("||",),
    ("&&",),
    ("|",),
    ("^",),
    ("&",),
    ("==", "!="),
    ("<", ">", "<=", ">="),
    ("<<", ">>"),
    ("+", "-"),
    ("*", "/", "%"),
]
_COMPOUND = {
    "+=": "+",
    "-=": "-",
    "*=": "*",
    "/=": "/",
    "%=": "%",
    "&=": "&",
    "|=": "|",
    "^=": "^",
    "<<=": "<<",
    ">>=": ">>",
}


class _Descend:
    """The context manager returned by _Parser._descend(): decrements the parser's recursion-depth
    counter on exit (the increment + overflow check happen in _descend before this is constructed)."""

    __slots__ = ("_p",)

    def __init__(self, p: "_Parser"):
        self._p = p

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._p._depth -= 1
        return False


def _constant_dims(tref: cast.TypeRef, pos) -> None:
    """Refuse a dimension that is no integer constant expression where C requires one (C11 6.7.6.2p2): an object or a
    typedef at file scope, or a member of a struct or union, which cannot have a variably modified type. The oracle had read
    `int n = 3; static int g[n];`, `static int g[(int)1.5L];` and a member `int a[(int)2.5L]` as variable-length,
    and lowered them, where Clang refuses each and the twin's `ce_dim` refuses each in these words (CF-FILEVLA)."""
    if tref.vla is not None or tref.vla_dims:
        raise CParseError(ICE_NOT, pos=pos)


class _Parser:
    def __init__(self, toks: list[Tok], tags: set, abi=None):
        # a standard pragma's marker (`cpp.PRAGMA_STDC_MARKER`) is a token of its own kind, `PRAGMA`: taken where a
        # standard pragma may appear (`_claim_pragmas`), and refused at the first look anywhere else (`peek`, `nxt`)
        # or, past one no look reached, once the unit is read (`_unclaimed_pragmas`; CSUB-6b, the twin's `pk`)
        self.t = [
            Tok("PRAGMA", tk.text, tk.pos)
            if tk.kind == "IDENT" and tk.text.startswith(PRAGMA_STDC_MARKER)
            else tk
            for tk in toks
        ]
        self.i = 0
        self._claimed: set[int] = set()  # the markers taken where they may appear, by index
        self._syncing = False  # recovery skipping to a boundary: a marker it passes is reported once the unit is read
        self.tags = tags  # known struct/union tags (for type detection)
        # the target's data model: an integer constant's type and the integer constant expressions folded here (an
        # enumerator, a case label, an array dimension, a designator) take its `long` and pointer widths, as the
        # twin's single pass does (CF-ENUMFOLD)
        self.abi = abi or HOST
        self.typedefs: dict[str, cast.TypeRef] = {}  # typedef name -> the aliased type
        self.enums: dict[str, int] = {}  # enumerator name -> its integer value
        # enum tag -> the integer type its enumeration is compatible with (`_enum_body`; CF-ENUMOBJ)
        self.enum_tags: dict[str, str] = {}
        # the names the function being parsed declares, one map per block scope, innermost last (its parameters
        # first): an object's name to None, an enumerator's to its value. The innermost declaration of a name is
        # the one it denotes (C11 6.2.1p4): an object hides an enumerator of an enclosing scope and a block's own
        # enumerator an outer object or enumerator, to the end of its block (`_enumerator`; CF-ENUMSCOPE, a
        # block's enumerators CF-CONSTEXPR2)
        self.scopes: list[dict] = []
        self.recover = False  # panic-mode recovery: collect diagnostics, don't raise
        self.diags: list = []  # list[SourceDiagnostic] accumulated when recover is on
        self.unit: cast.Unit | None = (
            None  # the unit being built (so a nested inline aggregate registers)
        )
        self._anon_ctr = 0  # synthesizes unique tags for tagless inline aggregates
        self._layout_memo = None  # (the aggregate definitions laid out, their layouts): `_layouts`
        self._depth = 0  # recursive-descent nesting depth (see _MAX_DEPTH / _descend)
        self._declared: set = set()  # the file-scope functions declared so far (`Func.declared`)
        # `_Alignas(N)` in the declaration being parsed: `align_ok` while an object declaration's specifiers are read
        # (`_decl_stmt`), `align` the strictest N they ask (C11 6.7.5p6; CSUB-2)
        self.align_ok = False
        self.align = 0
        # a statement `[[bcir::timing(...)]]` leads is being parsed: a second inside it is refused (PORT-3)
        self.timed = False
        # an untagged `struct { ... }` defined by the specifiers being read: `agg_ok` while a block declaration's are
        # (`_decl_stmt`); each one the function defines, by its synthesized tag, with its source spelling, which the
        # emit's typedef spells it by (`Func.block_types`; CSUB-2)
        self.agg_ok = False
        self._block_types: dict = {}
        # how C names each anonymous aggregate (`$anonN`, `Unit.anon_spelling`): the file-scope typedef that
        # names it (`typedef struct {...} P;`), else the named member it is the type of -- the aggregate that
        # holds the member, the member's name, and its declarator's `*`s and array dimensions
        self._anon_typedef: dict = {}
        self._anon_member: dict = {}
        self._anon_ptrdef: dict = {}  # ... else a typedef of a pointer to it: `typedef struct {...} *PP;`

    def _descend(self) -> "_Descend":
        """Enter one recursive-grammar level; raise CParseError on overflow (caught as a fallback phase so
        deep input routes to LLVM, never an uncaught RecursionError). Used as `with self._descend():` at
        each recursive-cycle entry point so a pathological deeply-nested input fails cleanly + crash-free,
        matching the C twin's depth guard (both rails route over-deep input to fallback / a clean error)."""
        self._depth += 1
        if self._depth > _MAX_DEPTH:
            self._depth -= (
                1  # unwind the counter on the failing entry so recovery mode stays consistent
            )
            raise CParseError("nesting too deep", pos=self.peek().pos)
        return _Descend(self)

    # --- error recovery (panic mode): on a parse error, record a diagnostic and skip to the next
    # synchronization boundary, so one run reports several independent errors instead of just the
    # first. Each helper consumes at least one token off a non-boundary error, so progress (and
    # therefore termination) is guaranteed.
    def _record(self, e: "CParseError") -> None:
        pos = getattr(e, "pos", None)
        span = Span.at(pos) if pos is not None else None
        fixits = [e.fixit] if getattr(e, "fixit", None) is not None else []
        self.diags.append(
            SourceDiagnostic("error", str(e), span=span, fixits=fixits, phase="parse")
        )

    def _sync_toplevel(self) -> None:
        """Skip to the next top-level boundary: past a depth-0 `;` (a global/forward decl) or the
        `}` that closes the body we were parsing, so `parse_unit` can resume at the next declaration."""
        self._syncing = True
        try:
            self._sync_toplevel_to()
        finally:
            self._syncing = False

    def _sync_toplevel_to(self) -> None:
        depth = 0
        while not self.at("EOF"):
            t = self.nxt()
            if t.kind == "PUNCT" and t.text == "{":
                depth += 1
            elif t.kind == "PUNCT" and t.text == "}":
                depth -= 1
                if depth <= 0:
                    return
            elif t.kind == "PUNCT" and t.text == ";" and depth == 0:
                return

    def _sync_stmt(self) -> bool:
        """Skip to the next statement boundary inside a block: past a depth-0 `;`, returning True to
        resume the block. Returns False at the block's own closing `}` (left for `_block` to consume)
        or at EOF, so the block loop stops instead of spinning."""
        self._syncing = True
        try:
            return self._sync_stmt_to()
        finally:
            self._syncing = False

    def _sync_stmt_to(self) -> bool:
        depth = 0
        while not self.at("EOF"):
            if depth == 0 and self.at("PUNCT", "}"):
                return False
            t = self.nxt()
            if t.kind == "PUNCT" and t.text == "{":
                depth += 1
            elif t.kind == "PUNCT" and t.text == "}":
                depth -= 1
            elif t.kind == "PUNCT" and t.text == ";" and depth == 0:
                return True
        return False

    # --- token helpers ---
    def peek(self, k: int = 0) -> Tok:
        tok = self.t[min(self.i + k, len(self.t) - 1)]
        if k == 0 and tok.kind == "PRAGMA" and not self._syncing:
            tok = self._misplaced_pragma()
        return tok

    def nxt(self) -> Tok:
        tok = self.t[self.i]
        if tok.kind == "PRAGMA" and not self._syncing:
            tok = self._misplaced_pragma()
        self.i += 1
        return tok

    def _misplaced_pragma(self) -> Tok:
        """The standard pragma at the cursor, looked at where no statement or declaration may begin with one: refused.
        A recovering parse (the diagnostics entry) reports it and goes on as though it were not written -- it leaves
        the stream, with any after it -- and returns the token after them."""
        tok = self.t[self.i]
        if not self.recover:
            raise CParseError(pragma_stdc_place(tok.text), pos=tok.pos)
        while self.t[self.i].kind == "PRAGMA":
            tok = self.t.pop(self.i)
            self._record(CParseError(pragma_stdc_place(tok.text), pos=tok.pos))
            self._claimed = {j - 1 if j > self.i else j for j in self._claimed}
        return self.t[self.i]

    def _claim_pragmas(self) -> None:
        """Take the standard pragmas here, at file scope or at the start of a compound statement, before its first
        declaration or statement (C11 7.12.2p2, 7.6.1p2, 7.3.4p2): the only places one may appear."""
        while self.t[self.i].kind == "PRAGMA":
            self._claimed.add(self.i)
            self.i += 1

    def _unclaimed_pragmas(self) -> None:
        """A marker no look reached and no place took -- skipped over by a scan -- refused once the unit is read."""
        for j, tok in enumerate(self.t):
            if tok.kind == "PRAGMA" and j not in self._claimed:
                e = CParseError(pragma_stdc_place(tok.text), pos=tok.pos)
                if not self.recover:
                    raise e
                self._record(e)

    def at(self, kind: str, text: str | None = None) -> bool:
        tk = self.peek()
        return tk.kind == kind and (text is None or tk.text == text)

    def _prev_end(self) -> int:
        """The source offset just past the last consumed token -- where a missing `;`/`)` belongs."""
        if self.i == 0:
            return self.peek().pos
        prev = self.t[self.i - 1]
        return prev.pos + len(prev.text)

    def eat(self, kind: str, text: str | None = None) -> Tok:
        if not self.at(kind, text):
            tk = self.peek()
            fix = None
            if (
                kind == "PUNCT" and text in _FIXABLE_PUNCT
            ):  # suggest inserting the missing punctuation
                ins = self._prev_end()  # right after the prior token (Clang-style)
                fix = FixIt(Span(ins, ins), text)
            raise CParseError(
                f"expected {text or kind!r}, got {tk.kind} {tk.text!r}", pos=tk.pos, fixit=fix
            )
        return self.nxt()

    # --- unit ---
    def _attributes(self, alignas: bool = True) -> dict:
        """Consume `__attribute__((packed))` / `__attribute__((aligned(N)))` / `alignas(N)` runs, plus a
        C23 `[[ ... ]]` attribute run (`_attribute_run`). The only C23 attributes acted on are the value-neutral hints
        `[[unsequenced]]` / `[[reproducible]]` (recorded in the dict); any other standard attribute is scanned over
        and dropped, a vendor's hint too (`gnu::const`), and any other vendor's attribute (`gnu::packed`) refused
        (CF-VENDORATTR). PORT-3's timing leads a statement alone (`TIMING_PLACE`)."""
        attrs: dict = {}
        while True:
            if self._at_attribute_run():
                at = self.peek().pos
                # a timing appertains to a statement's claims alone
                if self._attribute_run(attrs) is not None:
                    raise CParseError(TIMING_PLACE, pos=at)
            elif self.at("IDENT", "__attribute__"):
                self.nxt()
                self.eat("PUNCT", "(")
                self.eat("PUNCT", "(")
                while not self.at("PUNCT", ")"):
                    a = self.eat("IDENT").text
                    if a in ("packed", "__packed__"):
                        attrs["packed"] = True
                    elif a in ("aligned", "__aligned__"):
                        self.eat("PUNCT", "(")
                        attrs["aligned"] = self._const_int()
                        self.eat("PUNCT", ")")
                    if self.at("PUNCT", ","):
                        self.nxt()
                self.eat("PUNCT", ")")
                self.eat("PUNCT", ")")
            elif alignas and (self.at("IDENT", "alignas") or self.at("IDENT", "_Alignas")):
                self.nxt()
                self.eat("PUNCT", "(")
                attrs["aligned"] = self._const_int()
                self.eat("PUNCT", ")")
            else:
                return attrs

    def _at_attribute_run(self) -> bool:
        """The cursor is on a C23 attribute run's `[[` (a `[` is a token of its own, so two adjacent ones)."""
        return self.at("PUNCT", "[") and self.peek(1).kind == "PUNCT" and self.peek(1).text == "["

    def _at_run_end(self) -> bool:
        return self.at("PUNCT", "]") and self.peek(1).kind == "PUNCT" and self.peek(1).text == "]"

    def _attribute_run(self, attrs: dict):
        """One C23 `[[ ... ]]` run, the cursor on its `[[`: `[[unsequenced]]` / `[[reproducible]]` recorded in `attrs`,
        PORT-3's `bcir::timing(...)` read into a `Timing` -- returned, and in `attrs["timing"]`, where a second one, in
        this run or another, is refused (`TIMING_TWICE`) -- and every other standard attribute scanned over and dropped,
        its arguments whatever they are (the run ends at the first `]]`). An attribute starts the run or follows a comma
        outside any parenthesis; one of the `bcir` prefix other than `timing` is refused (`TIMING_UNKNOWN`), and one of
        any other prefix unless it is a GNU or Clang hint (`VENDOR_HINTS`; `ATTR_VENDOR`, CF-VENDORATTR). Returns the
        run's timing, or None. The twin's `c23_attr_run`."""
        self.nxt()  # consume the opening `[[`
        self.nxt()
        timing = None
        start, depth = True, 0
        while not self._at_run_end():  # scan to the closing `]]`
            tk = self.peek()
            if tk.kind == "EOF":
                raise CParseError("unterminated [[...]] attribute", pos=tk.pos)
            if (
                start
                and tk.kind == "IDENT"
                and self.peek(1).kind == "PUNCT"
                and self.peek(1).text == ":"
                and self.peek(2).kind == "PUNCT"
                and self.peek(2).text == ":"
            ):
                # another vendor's: dropped if a hint, else refused (CF-VENDORATTR)
                if tk.text not in _BCIR_PREFIX:
                    name = self.peek(3)
                    if not (
                        _bare(tk.text) in VENDOR_PREFIXES
                        and name.kind == "IDENT"
                        and _bare(name.text) in VENDOR_HINTS
                    ):
                        raise CParseError(ATTR_VENDOR, pos=tk.pos)
                    # the prefix, `::` and the hint's name; its arguments are scanned below
                    for _ in range(4):
                        self.nxt()
                    start = False
                    continue
                self.nxt()  # the prefix and its `::`
                self.nxt()
                self.nxt()
                name = self.peek()
                if name.kind != "IDENT" or name.text not in _TIMING_NAME:
                    raise CParseError(TIMING_UNKNOWN, pos=tk.pos)
                if "timing" in attrs:
                    raise CParseError(TIMING_TWICE, pos=tk.pos)
                self.nxt()
                timing = attrs["timing"] = self._timing_args()
                if not (self.at("PUNCT", ",") or self._at_run_end()):
                    raise CParseError(TIMING_SYNTAX, pos=self.peek().pos)
                start = False
                continue
            if tk.kind == "IDENT" and tk.text in ("unsequenced", "reproducible"):
                attrs["reproducible"] = True  # both hints fold to one fusion-legality flag
            if tk.kind == "PUNCT" and tk.text == "(":
                depth += 1
            elif tk.kind == "PUNCT" and tk.text == ")":
                depth -= 1
            start = depth == 0 and tk.kind == "PUNCT" and tk.text == ","
            self.nxt()  # robust to args/namespaces: skip every other token
        self.nxt()  # eat the closing `]]`
        self.nxt()
        return timing

    def _timing_args(self) -> Timing:
        """`bcir::timing`'s arguments, the cursor after its name: none, `()`, or `(field = value, ...)`, each of the
        model's eight fields at most once (`TIMING_FIELD`) -- a name one string literal (`TIMING_TEXT`), a count an
        integer constant expression of 64 bits (`TIMING_COUNT`), `critical_path` 0 or 1 (`TIMING_FLAG`). A field it
        does not name keeps the model's default. The twin's `timing_args`."""
        fields: dict = {}
        if not self.at("PUNCT", "("):
            return Timing()
        self.nxt()
        if not self.at("PUNCT", ")"):
            while True:
                key = self.peek()
                if key.kind != "IDENT":
                    raise CParseError(TIMING_SYNTAX, pos=key.pos)
                if key.text not in TIMING_FIELDS or key.text in fields:
                    raise CParseError(TIMING_FIELD, pos=key.pos)
                self.nxt()
                if not self.at("OP", "="):
                    raise CParseError(TIMING_SYNTAX, pos=self.peek().pos)
                self.nxt()
                fields[key.text] = self._timing_value(key.text)
                if not self.at("PUNCT", ","):
                    break
                self.nxt()
        if not self.at("PUNCT", ")"):
            raise CParseError(TIMING_SYNTAX, pos=self.peek().pos)
        self.nxt()
        return Timing(**fields)

    def _timing_value(self, field: str):
        """One timing field's value, the cursor after its `=`."""
        at = self.peek()
        if field in TIMING_TEXTS:
            if at.kind != "STRING" or not _TIMING_LITERAL.fullmatch(at.text):
                raise CParseError(TIMING_TEXT, pos=at.pos)
            self.nxt()
            # one literal: adjacent ones would be another spelling of one name
            if self.at("STRING"):
                raise CParseError(TIMING_TEXT, pos=at.pos)
            return at.text[1:-1]
        value = self._const_int()
        if field == "critical_path":
            if value not in (0, 1):
                raise CParseError(TIMING_FLAG, pos=at.pos)
            return bool(value)
        if not -(1 << 63) <= value < (1 << 63):
            raise CParseError(TIMING_COUNT, pos=at.pos)
        return value

    def _attributed_stmt(self):
        """A statement or a block declaration C23 attribute runs lead (6.8p1, 6.7p1), the cursor on the first `[[`.
        Every attribute but PORT-3's timing is dropped, as at file scope. A timing leads a statement -- the claims it
        lowers carry it (`cast.Timed`) -- never a declaration, a label or a null statement, which would time none
        (`TIMING_PLACE`), nor one inside a statement another annotates (`TIMING_NESTED`). The twin's `p_attributed`."""
        at = self.peek().pos
        attrs: dict = {}
        while self._at_attribute_run():
            self._attribute_run(attrs)
        timing = attrs.get("timing")
        if timing is None:
            return self._stmt()
        label = (
            self.at("IDENT")
            and self.peek(1).kind == "PUNCT"
            and self.peek(1).text == ":"
            and not (self.peek(2).kind == "PUNCT" and self.peek(2).text == ":")
        )
        if (
            self._is_decl_start()
            or label
            or self.at("PUNCT", ";")
            or any(
                self.at("IDENT", w) for w in ("static_assert", "_Static_assert", "case", "default")
            )
        ):  # it would time no claim: a declaration's, a label's (C23 6.8.1), a null statement's
            raise CParseError(TIMING_PLACE, pos=at)
        if self.timed:
            raise CParseError(TIMING_NESTED, pos=at)
        self.timed = True
        try:
            body = self._stmt()
        finally:
            self.timed = False
        return cast.Timed(timing, body)

    def parse_unit(self) -> cast.Unit:
        unit = cast.Unit()
        self.unit = unit
        self._claim_pragmas()
        while not self.at("EOF"):
            if not self.recover:
                self._toplevel_item(unit)
                self._claim_pragmas()
                continue
            try:  # panic-mode recovery: keep going past
                self._toplevel_item(unit)  # a bad declaration to report the next
            except CParseError as e:
                self._record(e)
                self._sync_toplevel()
            self._claim_pragmas()
        self._unclaimed_pragmas()
        unit.anon_spelling = {
            tag: sp for tag in unit.aggregates if (sp := self._anon_spell(tag, unit)) is not None
        }
        unit.typedef_names = frozenset(self.typedefs)
        return unit

    def _anon_spell(self, tag: str, unit: cast.Unit) -> str | None:
        """How C names the anonymous aggregate `tag`, or None when it cannot: the name a file-scope typedef
        gives it (`typedef struct {...} P;` -> `P`; `typedef struct {...} *PP;` -> `__typeof__(*(PP)0)`, the
        pointee of a null pointer of that type), or the type of the named member it is -- `struct {...}
        m[N];` in `P` -> `__typeof__(((P *)0)->m[0])`, a `*` before the member for each pointer level --
        through the spelling of the aggregate that holds the member, up to one a typedef names or that has a
        tag. The emit spells an anonymous aggregate by its synthesized tag, which no compiler knows (CF-ANON);
        the twin's `anon_spelling` walks the same chain."""
        if not tag.startswith("$anon"):
            return None
        chain, top = [], tag
        while (
            top.startswith("$anon")
            and top not in self._anon_typedef
            and top not in self._anon_ptrdef
        ):
            if top not in self._anon_member:
                return None
            chain.append(top)
            top = self._anon_member[top][0]
        if not chain and tag not in self._anon_typedef and tag not in self._anon_ptrdef:
            return None
        if top in self._anon_typedef:
            spelling = self._anon_typedef[top]
        elif top in self._anon_ptrdef:  # only a pointer typedef names it: the pointee of a null one
            pname, stars = self._anon_ptrdef[top]
            spelling = f"__typeof__({'*' * stars}({pname})0)"
        else:
            spelling = f"{unit.aggregates[top].kind} {top}"
        for x in reversed(chain):  # the innermost aggregate's member first
            _parent, member, stars, dims = self._anon_member[x]
            spelling = f"__typeof__({'*' * stars}(({spelling} *)0)->{member}{'[0]' * dims})"
        return spelling

    def _spelled(self, start: int, end: int) -> str:
        """The tokens `start` to `end` as C text, one space apart -- what they spell, their own spellings (a
        literal's prefix and quotes, an attribute) kept: the linkable emit's copy of a type definition."""
        return " ".join(t.text for t in self.t[start:end])

    def _toplevel_item(self, unit: cast.Unit) -> None:
        """Parse one top-level item (typedef / enum / aggregate definition / function / global)."""
        # A C23 `[[unsequenced]]`/`[[reproducible]]` (or any leading attribute) may precede a function /
        # global. `_attributes()` returns {} when the next token is not an attribute, so this is a no-op
        # before a typedef / enum / struct / plain type -- NON-DISTURBANCE for every existing item.
        if self.peek().kind == "IDENT" and self.peek().text in _STATIC_ASSERT:
            self._static_assert()  # a static assertion declares nothing: checked, then gone
            return
        if self.at("IDENT", "__bcir_builtin") and self.peek(1).text == "typedef":
            # a typedef of a standard header the frontend supplies (`stdheaders`): defined here, and not written out
            # again by the linkable emit, which includes the real header (CSUB-1; the twin's `try_top_decl`)
            self.nxt()
            self.storage = set()
            self._typedef(unit)
            return
        # an `_Alignas(N)` is left for the specifiers to read: of an object it is kept, of anything else refused (CSUB-2)
        lead = self._attributes(alignas=False)
        self.storage = set()  # per-item storage-class record (see _type_spec)
        if self.at("IDENT", "typedef"):  # a type alias (resolved at parse time)
            start = self.i
            self._typedef(unit)
            unit.type_defs.append(self._spelled(start, self.i))
            return
        if self.at("IDENT", "enum"):
            save = self.i
            self.nxt()
            tag = self.eat("IDENT").text if self.at("IDENT") else ""
            if self.at("PUNCT", "{"):  # an enum definition: register the values
                self._enum_body(tag)
                self.eat("PUNCT", ";")
                unit.type_defs.append(self._spelled(save, self.i))
                return
            self.i = save  # `enum tag` used as a type
        if self._aggregate_definition(unit):  # `[static] struct t { ... } [a, b];`
            return
        if self.at("IDENT", "struct") or self.at("IDENT", "union"):
            save = self.i
            self.nxt()
            self._attributes()
            tag = self.eat("IDENT").text if self.at("IDENT") else ""
            # `struct tag;` -- a forward declaration: the tag names an incomplete type until
            # (unless) it is defined (CF-SELFREF)
            if tag and self.at("PUNCT", ";"):
                self.nxt()
                unit.type_defs.append(self._spelled(save, self.i))
                return
            self.i = save  # a struct *type* (func ret / global)
        self.align_ok, self.align = (
            True,
            0,
        )  # a declaration of objects may ask an alignment; a function may not
        try:
            base = self._type_spec()
        finally:
            self.align_ok = False
        align, align_at = self.align, self.peek().pos
        if self._fn_returning_fp_at():  # `T (*f(P))(Q)` (CF-FPRET)
            raise CParseError(FN_RET_FP, pos=self.peek().pos)
        # a global may be a function pointer, an array of them or a pointer to one (CF-FPTAB)
        tref, name = self._declarator_or_funcptr(base)
        if self.at("PUNCT", "("):  # a function definition (or a prototype)
            if align:
                raise CParseError(ALIGN_PLACE, pos=align_at)
            fn = self._func_body(
                tref,
                name,
                reproducible=bool(lead.get("reproducible")),
                static="static" in self.storage,
            )
            if fn is not None:  # None == a prototype (recorded in protos)
                unit.funcs.append(fn)
        else:  # file-scope global variables: one per declarator off the specifier (C11 6.7p1)
            self._globals(unit, base, tref, name, align)

    def _globals(
        self, unit: cast.Unit, base: cast.TypeRef, tref: cast.TypeRef, name: str, align: int = 0
    ) -> None:
        """The declarators of one file-scope declaration, `T a[3], *p, b = 5;`, each a global of its own
        type -- its `*`s and dimensions its own, the specifier's storage class every one's -- then its `;`.
        The first declarator (`tref`, `name`) is already parsed. The twin's `p_global`."""
        extern, static = "extern" in self.storage, "static" in self.storage
        while True:
            if tref.row_ptr:  # `T (*g)[N]` at file scope (CSUB-2d)
                raise CParseError(ROW_PTR_PLACE, pos=self.peek().pos)
            _constant_dims(tref, self.peek().pos)
            unit.globals.append(
                dataclasses.replace(
                    self._global(tref, name, extern=extern, static=static), align=align
                )
            )
            if not self.at("PUNCT", ","):
                break
            self.nxt()
            tref, name = self._declarator_or_funcptr(base)
        self.eat("PUNCT", ";")

    def _aggregate_definition(self, unit: cast.Unit) -> bool:
        """A struct or union defined at file scope -- `struct t { ... };`, and one whose declaration goes on to
        declare objects of it, `static struct t { ... } a, b[2];` (C11 6.7.2.1): its storage classes and
        qualifiers, then the definition, then the declarators, globals of `struct t`. An untagged one declaring
        objects is refused: the emit names a struct by its tag. False, the cursor unmoved, when the item is not
        a definition. The twin's `try_top_decl`."""
        save = self.i
        storage, quals = set(), []
        while self.peek().kind == "IDENT" and self.peek().text in _OBJECT_SPEC:
            word = self.nxt().text
            (quals.append if word in ("const", "volatile") else storage.add)(word)
        if not (self.at("IDENT", "struct") or self.at("IDENT", "union")):
            self.i = save
            return False
        head = self.i
        kind = self.nxt().text
        attrs = self._attributes()
        tag = self.eat("IDENT").text if self.at("IDENT") else ""
        if not self.at("PUNCT", "{"):
            self.i = save
            return False
        agg = self._aggregate_body(kind, tag, attrs)
        unit.aggregates[agg.tag] = agg
        self.tags.add(agg.tag)
        if tag:  # the definition alone -- its storage class and declarators are the globals' (CF-LINKEMIT)
            unit.type_defs.append(self._spelled(head, self.i) + " ;")
        if self.at("PUNCT", ";"):
            self.nxt()
            return True
        if not tag:
            raise CParseError(
                "an object of an untagged struct or union at file scope is not supported",
                pos=self.peek().pos,
            )
        self.storage = storage
        base = cast.TypeRef(base=agg.tag, aggregate=kind, quals=tuple(quals))
        tref, name = self._declarator(base)
        self._globals(unit, base, tref, name)
        return True

    def _typedef(self, unit: cast.Unit) -> None:
        """`typedef <type> <name>;` -- register `name` -> the aliased type (resolved at parse time,
        so the lowered claim graph is identical to spelling the underlying type out). Handles scalar/
        pointer/qualified aliases, `typedef struct/union [tag] {...} Name;`, and `typedef enum {...}
        Name;`."""
        self.eat("IDENT", "typedef")
        if self.at("IDENT", "enum"):
            base = cast.TypeRef(base=self._enum_spec())  # its compatible integer type (CF-ENUMOBJ)
        elif self.at("IDENT", "struct") or self.at("IDENT", "union"):
            kind = self.nxt().text
            attrs = self._attributes()
            tag = self.eat("IDENT").text if self.at("IDENT") else ""
            if self.at("PUNCT", "{"):
                if not tag:
                    # anonymous: a synthesized tag, unique as an inline member's is -- two of them had
                    # shared the empty tag, and the second one's layout was lost
                    tag = f"$anon{self._anon_ctr}"
                    self._anon_ctr += 1
                agg = self._aggregate_body(kind, tag, attrs)
                unit.aggregates[agg.tag] = agg
                self.tags.add(agg.tag)
                tag = agg.tag
            base = cast.TypeRef(base=tag, aggregate=kind)
        else:
            base = self._type_spec()
            if base.typeof_var or base.typeof_expr is not None:  # no scope to type it in: refused
                raise CParseError(TYPEOF_SCOPE, pos=self.peek().pos)  # as the twin refuses it
        # `typedef T *(*NAME)(PARAMS);`: a pointer return (CF-FPRET)
        base = self._fp_return_stars(base)
        if self._row_ptr_declarator_at(self._skip_stars(0)):  # `typedef T (*NAME)[N];` (CSUB-2d)
            raise CParseError(ROW_PTR_PLACE, pos=self.peek().pos)
        if self.at("PUNCT", "(") and self.peek(1).kind == "OP" and self.peek(1).text == "*":
            tref, name = self._funcptr_declarator(base)  # typedef RET (*NAME)(PARAMS);
        else:
            tref, name = self._declarator(base)
            _constant_dims(
                tref, self.peek().pos
            )  # a file-scope typedef names no variably modified type
            if (
                tref.aggregate
                and tref.base.startswith("$anon")
                and not tref.ptr
                and not tref.array
                and tref.base not in self._anon_member
            ):  # `typedef struct {...} P;`: C names the aggregate `P`
                self._anon_typedef.setdefault(tref.base, name)
            elif tref.aggregate and tref.base.startswith("$anon") and tref.ptr and not tref.array:
                # `typedef struct {...} *PP;`: C names the aggregate through the pointer
                self._anon_ptrdef.setdefault(tref.base, (name, tref.ptr))
        self.typedefs[name] = tref
        self.eat("PUNCT", ";")

    def _funcptr_declarator(self, ret: cast.TypeRef, abstract: bool = False):
        """`( * NAME ) ( param-type-list )` — a function-pointer declarator. Returns a funcptr TypeRef
        (carrying the return + parameter types for faithful emit) and the declared NAME. The name is
        also stashed in ``base`` so a later use of the alias renders verbatim. `abstract`: a parameter's,
        `( * ) ( ... )`, whose name may be left out."""
        self.eat("PUNCT", "(")
        self.eat("OP", "*")
        # the function pointer's own qualifiers (`(*const fp)`), then the `*`s of a pointer to one -- `(**pp)(...)`
        # (CF-FPTAB) -- each with its own (CF-QUALS)
        own = self._star_quals()
        ptr, pq = self._stars()
        name = self.eat("IDENT").text if not abstract or self.at("IDENT") else ""
        dims = []  # `(*t[2])(...)`: an array of function pointers, each dimension a constant
        while self.at("PUNCT", "["):
            self.nxt()
            dim = 0 if self.at("PUNCT", "]") else self._dim(self._assign())
            if not isinstance(dim, int):
                raise CParseError(
                    "a variable-length array of function pointers is not supported",
                    pos=self.peek().pos,
                )
            if len(dims) == 3:  # at most three, as for any array here (the twin's `fp_inline_decl`)
                raise CParseError(
                    "an array of function pointers of more than 3 dimensions is not supported",
                    pos=self.peek().pos,
                )
            dims.append(dim)
            self.eat("PUNCT", "]")
        self.eat("PUNCT", ")")
        self.eat("PUNCT", "(")
        params: list[cast.TypeRef] = []
        variadic = False
        if self.at("IDENT", "void") and self.peek(1).text == ")":
            self.nxt()
        elif not self.at("PUNCT", ")"):
            while True:
                if params and self.at("PUNCT", "..."):  # `(T, ...)`: a variadic function (CF-FPRET)
                    self.nxt()
                    variadic = True
                    break
                pt = self._type_spec()
                n, levels = self._stars()  # a pointer parameter, each `*` with its qualifiers
                if n:
                    pt = cast.TypeRef(
                        base=pt.base,
                        ptr=pt.ptr + n,
                        aggregate=pt.aggregate,
                        quals=pt.quals,
                        ptr_quals=_join_levels(pt, n, levels),
                    )
                if self.at("IDENT"):  # an optional parameter name (ignored)
                    self.nxt()
                params.append(self._fp_array_param(pt))
                if self.at("PUNCT", ","):
                    self.nxt()
                    continue
                break
        self.eat("PUNCT", ")")
        fp = cast.TypeRef(
            base=name, funcptr=True, func_ret=ret, func_params=tuple(params), func_variadic=variadic
        )
        # a function pointer's `quals` are its own, the pointee of a `*` around it (CF-QUALS)
        return dataclasses.replace(fp, ptr=ptr, array=tuple(dims), quals=own, ptr_quals=pq), name

    def _is_funcptr_declarator(self, abstract: bool = False, at: int = 0) -> bool:
        """True if the cursor is at `( * NAME ) (` — a function-pointer declarator (`int (*g)(int)`),
        as opposed to the row-pointer `( * NAME ) [` form that `_declarator` handles -- or at a pointer to
        one, `( * * NAME ) (`, or an array of them, `( * NAME [ N ] ) (` (CF-FPTAB). `abstract`: a
        parameter's, which may leave the name out -- `( * ) (`. `at`: tokens past the cursor."""
        if not (
            self.peek(at).kind == "PUNCT"
            and self.peek(at).text == "("
            and self.peek(at + 1).kind == "OP"
            and self.peek(at + 1).text == "*"
        ):
            return False
        k = self._skip_stars(at + 1)
        if self.peek(k).kind == "IDENT":
            k += 1
        elif not abstract:
            return False
        while self.peek(k).kind == "PUNCT" and self.peek(k).text == "[":  # a dimension's tokens
            depth = 0
            while True:
                tk = self.peek(k)
                if tk.kind == "EOF":
                    return False
                if tk.kind == "PUNCT" and tk.text == "[":
                    depth += 1
                elif tk.kind == "PUNCT" and tk.text == "]":
                    depth -= 1
                    if depth == 0:
                        break
                k += 1
            k += 1
        return (
            self.peek(k).kind == "PUNCT"
            and self.peek(k).text == ")"
            and self.peek(k + 1).kind == "PUNCT"
            and self.peek(k + 1).text == "("
        )

    def _declarator_or_funcptr(self, base: cast.TypeRef, abstract: bool = False):
        """A declarator (param or local position) that may be an inline function-pointer
        `RET (*NAME)(PARAMS)` — for which there is no typedef name, so the full signature is captured.
        `abstract`: a parameter's, whose name may be left out (`uint32_t *`, `uint32_t (*)(uint32_t)`);
        the name is then ""."""
        base = self._fp_return_stars(base, abstract)
        if self._is_funcptr_declarator(abstract):
            return self._funcptr_declarator(base, abstract)
        return self._declarator(base, abstract)

    def _fp_array_param(self, pt: cast.TypeRef) -> cast.TypeRef:
        """A parameter of a function-pointer type declared as an array, `T name[N]` or `T name[]` (CSUB-2): a pointer
        to `T` (C11 6.7.6.3p7), as a definition's array parameter decays (`lower._param_type`) and as the twin's
        `fp_param_list` reads it -- `bcir_shard_manifest.h`'s `const uint8_t digest[32]`. The dimension is read as
        any is (`_dim`), and must be a constant (`FP_PARAM_VLA`). A second dimension, or an element that is an array
        already, would make a pointer to an array, which no function type spells here (`FP_PARAM_ROWS`)."""
        if not self.at("PUNCT", "["):
            return pt
        pos = self.peek().pos
        self.nxt()
        if not self.at("PUNCT", "]") and not isinstance(self._dim(self._assign()), int):
            raise CParseError(FP_PARAM_VLA, pos=pos)
        self.eat("PUNCT", "]")
        if self.at("PUNCT", "[") or pt.array:
            raise CParseError(FP_PARAM_ROWS, pos=pos)
        levels = tuple(pt.ptr_quals or ((),) * pt.ptr) + ((),)
        return dataclasses.replace(
            pt, ptr=pt.ptr + 1, ptr_quals=_qual_levels(levels) if any(levels) else ()
        )

    def _fn_returning_fp_at(self) -> bool:
        """Whether the cursor is at `( * NAME (` -- the declarator of a function that returns a function pointer,
        `T (*f(P))(Q)`, which neither rail parses (`FN_RET_FP`)."""
        if not (self.at("PUNCT", "(") and self.peek(1).kind == "OP" and self.peek(1).text == "*"):
            return False
        k = self._skip_stars(1)
        return (
            self.peek(k).kind == "IDENT"
            and self.peek(k + 1).kind == "PUNCT"
            and self.peek(k + 1).text == "("
        )

    def _fp_return_stars(self, base: cast.TypeRef, abstract: bool = False) -> cast.TypeRef:
        """The `*`s between a specifier and a function-pointer declarator, `T *(*pf)(T *)`, belong to the
        function's return type -- a pointer (CF-FPRET): taken into `base`, the cursor left on the
        declarator's `(`. Anything else is left for the declarator, `base` unchanged."""
        k = self._skip_stars(0)
        if not k or not self._is_funcptr_declarator(abstract, at=k):
            return base
        n, levels = self._stars()  # each `*` of the return with its qualifiers (CF-QUALS)
        return dataclasses.replace(base, ptr=base.ptr + n, ptr_quals=_join_levels(base, n, levels))

    def _enum_spec(self) -> str:
        """`enum [tag] [{...}]` at the parser's position: the integer type the enumeration is compatible with, as
        `_enum_body` decides it -- a tag without a body names the one its definition gave; one no definition has
        given is refused (`ENUM_INCOMPLETE`), never read as an `int`."""
        tk = self.eat("IDENT", "enum")
        tag = self.eat("IDENT").text if self.at("IDENT") and not self.at("PUNCT", "{") else ""
        if self.at("PUNCT", "{"):
            return self._enum_body(tag)
        if tag not in self.enum_tags:
            raise CParseError(ENUM_INCOMPLETE, pos=tk.pos)
        return self.enum_tags[tag]

    def _enum_body(self, tag: str) -> str:
        """Parse `{ A, B = expr, C }` -- assign each enumerator its C value (prev+1, or the given
        constant, folded in C's types: `_const_eval`) and register it so a later use resolves to that
        integer literal. An enumeration constant is an `int` (C11 6.4.4.3): a value no int holds, given or
        counted on from INT_MAX, is refused (`ENUM_NOT_INT`, 6.7.2.2p2), never cut to one. Returns the integer
        type the enumerated type is compatible with (6.7.2.2p4) -- `unsigned int` where no enumerator is negative
        on a target that makes it so (`TargetABI.enum_unsigned`: GCC and Clang on System V), else `int` -- and
        records it for the tag (CF-ENUMOBJ: both rails had typed every enum object `int`)."""
        self.eat("PUNCT", "{")
        value = 0
        negative = False
        while not self.at("PUNCT", "}"):
            tk = self.eat("IDENT")
            if self.at("OP", "="):
                self.nxt()
                value = self._const_eval(self._ternary())  # the full conditional-expression
                # level (C 6.7.2.2: an enum value
                # is a constant-expression)
            if not -(1 << 31) <= value < 1 << 31:
                raise CParseError(ENUM_NOT_INT, pos=tk.pos)
            # in scope just after its own enumerator (6.2.1p7): a block's to the end of the block (CF-CONSTEXPR2)
            (self.scopes[-1] if self.scopes else self.enums)[tk.text] = value
            negative = negative or value < 0
            value += 1
            if self.at("PUNCT", ","):
                self.nxt()
        self.eat("PUNCT", "}")
        compatible = "unsigned int" if self.abi.enum_unsigned and not negative else "int"
        if tag:
            self.enum_tags[tag] = compatible
        return compatible

    def _dim(self, e):
        """An array declarator's dimension: its value when it is an integer constant expression -- the array is
        then no variable-length one, whatever the expression's form (`N`, `2 + 1`, `N * 2`; C11 6.7.6.2p4) --
        else the expression, a runtime dimension. A constant outside 0..INT_MAX is refused (`DIM_RANGE`), as the
        twin's `ce_dim` refuses one (CF-ENUMFOLD)."""
        try:
            v = fold_constant(e, self.abi, layouts=self._layouts).v
        except CLowerError:
            return e
        return self._dim_in_range(v)

    def _dim_in_range(self, v: int) -> int:
        """A constant dimension `v`, refused outside 0..INT_MAX (`DIM_RANGE`) -- the one range check of `_dim` and
        `_const_dim`, as the twin's `ce_dim` is."""
        if not 0 <= v < 1 << 31:
            raise CParseError(DIM_RANGE, pos=self.peek().pos)
        return v

    def _const_eval(self, node) -> int:
        """Fold an integer constant expression -- an enumerator's value, a case label, a designator, a
        type-name's dimension -- in C's own types on the target, as C evaluates one (`lower.fold_constant`,
        the predicate a static's initializer folds with; CF-ENUMFOLD): an operand C does not evaluate (`0 &&
        e`, the arm `?:` does not take) is not folded. One that is no integer constant expression, or whose
        arithmetic C leaves undefined (a division by zero, a signed overflow), is refused for that one reason
        (`ICE_NOT`). A `sizeof` or `_Alignof` of a type-name reads the unit's aggregates laid out so far
        (`_layouts`; CF-CONSTEXPR2)."""
        try:
            return fold_constant(node, self.abi, layouts=self._layouts).v
        except CLowerError as e:
            raise CParseError(str(e), pos=self.peek().pos) from None

    def _layouts(self) -> dict:
        """The unit's aggregates defined so far, laid out on the target (`lower.layout_aggregates`), for a `sizeof` or
        `_Alignof` an integer constant expression folds (CF-CONSTEXPR2): laid out again only when a definition was
        added or completed since. A definition the layout refuses is refused here for that reason."""
        defs = self.unit.aggregates if self.unit is not None else {}
        seen = tuple(defs.values())
        if (
            self._layout_memo is None
            or len(self._layout_memo[0]) != len(seen)
            or any(a is not b for a, b in zip(self._layout_memo[0], seen))
        ):
            try:
                self._layout_memo = (seen, layout_aggregates(defs, self.abi))
            except CLowerError as e:
                raise CParseError(str(e), pos=self.peek().pos) from None
        return self._layout_memo[1]

    def _const_int(self) -> int:
        """The integer constant expression at the cursor -- a conditional-expression -- folded (`_const_eval`), where
        C takes one and both rails had read a literal only: a bit-field's width, `_BitInt(N)`'s width, `aligned(N)`
        and `alignas(N)` (CF-CONSTEXPR2; the twin's `ce_fold`). `enum { W = 3 }; ... uint32_t a : W;` had been refused
        here and laid out with a width of 0 by the twin -- a member as wide as its type."""
        return self._const_eval(self._ternary())

    def _static_assert(self) -> None:
        """`_Static_assert ( constant-expression , string-literal ) ;` (C11 6.7.10), or `static_assert` and C23's form
        with no message, the cursor on the keyword -- at file scope, in a block, or among an aggregate's members. The
        expression is an integer constant expression folded on the target (`_const_int`: a `sizeof`, `_Alignof` or
        `offsetof` of the unit's types laid out so far), and one that is zero is refused for `STATIC_ASSERT_FAILED`
        at the assertion's keyword; any other declares nothing. Both rails had read one as a call of a function of
        that name (the twin: `R18: call to undefined function _Static_assert`) or refused it at file scope (`expected
        a type`, CSUB-1). The twin's `p_static_assert`."""
        at = self.nxt().pos
        self.eat("PUNCT", "(")
        value = self._const_int()
        if self.at("PUNCT", ","):
            self.nxt()
            if not self.at("STRING"):
                raise CParseError("expected a string literal", pos=self.peek().pos)
            while self.at("STRING"):  # adjacent literals are one (translation phase 6)
                self.nxt()
        self.eat("PUNCT", ")")
        self.eat("PUNCT", ";")
        if value == 0:
            raise CParseError(STATIC_ASSERT_FAILED, pos=at)

    def _const_dim(self) -> int:
        """... and a dimension where C takes only a constant one -- a compound literal's `(T[N]){...}` (6.5.2.5p1)
        and a row pointer's `(*p)[N]` -- refused outside 0..INT_MAX (`DIM_RANGE`), as `_dim` refuses one (the twin's
        `ce_dim`)."""
        return self._dim_in_range(self._const_int())

    def _bit_width(self, named: bool) -> int:
        """A bit-field's width, the cursor past its `:` (`_const_int`): a negative one, or a named one of zero, is
        refused (`BF_WIDTH`, C11 6.7.2.1p4) -- one wider than its type when the aggregate is laid out."""
        w = self._const_int()
        if w < 0 or (named and w == 0):
            raise CParseError(BF_WIDTH, pos=self.peek().pos)
        return w

    def _global(
        self, tref: cast.TypeRef, name: str, extern: bool = False, static: bool = False
    ) -> cast.Global:
        init = None
        if self.at("OP", "="):
            self.nxt()
            # the initializer a local takes (CF-GBRACE): an expression, or a brace list whose entries are
            # expressions or lists, positional or designated (`[i] =`, `.m =`, a chain) -- walked in lowering
            # as C walks the current object; a flat list of expressions had refused a nested one
            init = self._init_value()
            # C 6.7.10: a file-scope initializer must be a CONSTANT expression -- a CALL in it
            # is invalid C (gcc/clang: "initializer element is not constant"). Reject it here
            # rather than mislower: before prototypes landed this was caught incidentally (the
            # `T k(void);` line was a parse error); now the prototype parses, so guard the
            # construct itself. Routes to fallback under --fallback like any rejected form.
            for node in ast_walk(init):
                if isinstance(node, (cast.CallExpr, cast.CallMember, cast.CallPtr)):
                    raise CParseError(
                        f"file-scope initializer of {name!r} calls a "
                        f"function (not a constant expression)",
                        pos=self.peek().pos,
                    )
        return cast.Global(
            type=tref,
            name=name,
            init=init,
            extern_decl=extern,
            static_storage=static,
            thread_storage=bool(self.storage & _THREAD_SPEC),
        )

    def _aggregate_body(self, kind: str, tag: str, attrs: dict) -> cast.Aggregate:
        self.eat("PUNCT", "{")
        members = []
        while not self.at("PUNCT", "}"):
            if self.peek().kind == "IDENT" and self.peek().text in _STATIC_ASSERT:
                self._static_assert()  # a member declaration list takes one (C11 6.7.2.1p1)
                continue
            matt = self._attributes()  # member-leading `_Alignas(N)`/`alignas(N)`/
            malign = matt.get(
                "aligned", 0
            )  # `__attribute__((aligned(N)))` -- over-aligns this member
            inline_agg = False  # `struct {...}` / `union {...}` defined inline as a member
            if self.at("IDENT", "struct") or self.at("IDENT", "union"):
                save = self.i
                ikind = self.nxt().text
                iattrs = self._attributes()
                itag = (
                    self.eat("IDENT").text
                    if (self.at("IDENT") and not self.at("PUNCT", "{"))
                    else ""
                )
                if self.at("PUNCT", "{"):  # an INLINE aggregate definition (anonymous or tagged)
                    if not itag:
                        itag = f"$anon{self._anon_ctr}"
                        self._anon_ctr += 1
                    iagg = self._aggregate_body(ikind, itag, {**iattrs, **matt})
                    self.unit.aggregates[iagg.tag] = iagg
                    self.tags.add(iagg.tag)
                    base = cast.TypeRef(base=iagg.tag, aggregate=ikind)
                    inline_agg = True
                else:
                    self.i = save  # `struct Tag member;` -- not an inline definition
            if inline_agg and self.at(
                "PUNCT", ";"
            ):  # ANONYMOUS member: an inline aggregate, no declarator --
                self.nxt()  # its leaves promote into THIS aggregate (name "" marks it)
                members.append((base, "", 0, malign))
                continue
            if not inline_agg:
                base = self._type_spec()
            while True:  # one or more declarators off one specifier:
                if self.at("PUNCT", ":"):  # an UNNAMED/zero-width bitfield `type : width;` (no
                    self.nxt()  # declarator): it positions the layout cursor but is not
                    w = self._bit_width(False)  # accessible -- name "" + a scalar base marks it
                    members.append((base, "", w, malign))
                    if self.at("PUNCT", ","):
                        self.nxt()
                        continue
                    break
                fbase = self._fp_return_stars(base)  # `T *(*name)(params)` (CF-FPRET)
                if self._row_ptr_declarator_at(self._skip_stars(0)):  # `T (*name)[N]` (CSUB-2d)
                    tref, name = self._row_ptr_member(base)
                elif (
                    self.at("PUNCT", "(") and self.peek(1).kind == "OP" and self.peek(1).text == "*"
                ):
                    tref, name = self._funcptr_declarator(
                        fbase
                    )  # `RET (*name)(params)` -- a funcptr member
                else:  # (8-byte; set from a funcptr value, called
                    tref, name = self._declarator(
                        base
                    )  #   `unsigned x, y, z;` / `unsigned a:3, b:5;`  `o->fn(a)`)
                    _constant_dims(tref, self.peek().pos)
                    if inline_agg and base.base.startswith("$anon"):
                        # `struct {...} m;`: the anonymous type is m's, its first declarator's
                        member = (tag, name, tref.ptr, len(tref.array))
                        self._anon_member.setdefault(base.base, member)
                width = 0
                if self.at("PUNCT", ":"):  # bitfield:  type name : width;
                    self.nxt()
                    width = self._bit_width(True)
                members.append(
                    (tref, name, width, malign)
                )  # `malign` applies to every declarator here
                if self.at("PUNCT", ","):  # another member off the same specifier
                    self.nxt()
                    continue
                break
            self.eat("PUNCT", ";")
        self.eat("PUNCT", "}")
        trailing = self._attributes()  # `} __attribute__((packed))` (caller eats `;`)
        attrs = {**attrs, **trailing}
        return cast.Aggregate(
            kind=kind,
            tag=tag,
            members=tuple(members),
            packed=bool(attrs.get("packed")),
            align=attrs.get("aligned", 0),
        )

    # --- types ---
    def _type_spec(self) -> cast.TypeRef:
        # depth guard: _type_spec recurses via `typeof(type-name)` / `_Atomic(type-name)` -> _type_spec.
        with self._descend():
            return self._type_spec_inner()

    def _type_spec_inner(self) -> cast.TypeRef:
        # an alignment specifier belongs to this run of specifiers alone: a nested type name (`typeof(T)`,
        # `_Atomic(T)`) is read with none allowed -- and so does the definition of an untagged aggregate
        align_ok, self.align_ok = self.align_ok, False
        agg_ok, self.agg_ok = self.agg_ok, False
        try:
            return self._type_spec_run(align_ok, agg_ok)
        finally:
            self.align_ok, self.agg_ok = align_ok, agg_ok

    def _alignas(self, align_ok: bool) -> None:
        """`_Alignas ( N )` / `alignas ( N )` at the cursor, among a declaration's specifiers (C11 6.7.5): kept in
        `self.align` where an object declaration asks for one (`align_ok`), the strictest of several (6.7.5p6), and
        refused anywhere else (`ALIGN_PLACE`) and in its type-name form `_Alignas(T)` (`ALIGN_TYPE`). N is 0 (no effect,
        6.7.5p6) or a power of two (`ALIGN_POW2`) at most 4096 (`ALIGN_LARGE`), checked here, as the twin's
        `alignas_spec` checks it; against the object's type it is checked where each declarator ends
        (`lower._object_align`)."""
        pos = self.peek().pos
        k, depth = (
            1,
            0,
        )  # a declaration that defines the struct it aligns: refused first (`ALIGN_AGG`)
        while True:
            t = self.peek(k)
            depth += (t.text == "(") - (t.text == ")") if t.kind == "PUNCT" else 0
            k += 1
            if depth <= 0 or t.kind == "EOF":
                break
        if self.peek(k).kind == "IDENT" and self.peek(k).text in ("struct", "union"):
            k += 1 + (self.peek(k + 1).kind == "IDENT")
            if self.peek(k).kind == "PUNCT" and self.peek(k).text == "{":
                raise CParseError(ALIGN_AGG, pos=pos)
        if not align_ok:
            raise CParseError(ALIGN_PLACE, pos=pos)
        self.nxt()
        self.eat("PUNCT", "(")
        if self._is_decl_start():
            raise CParseError(ALIGN_TYPE, pos=pos)
        n = self._const_int()
        if n < 0 or n & (n - 1):
            raise CParseError(ALIGN_POW2, pos=pos)
        if n > 4096:
            raise CParseError(ALIGN_LARGE, pos=pos)
        self.align = max(self.align, n)
        self.eat("PUNCT", ")")

    def _block_aggregate(self, kind: str, agg_ok: bool) -> str:
        """`struct { ... }` / `union { ... }` at the cursor (past the keyword) among a block declaration's specifiers
        (`agg_ok`): the untagged aggregate it defines, under a synthesized tag, its source spelling kept for the emit's
        typedef (`Func.block_types`) and C's name for it that typedef's, `__bcir_anonN` -- an identifier reserved to
        the implementation (C11 7.1.3), which no source declares. Anywhere else, refused (`AGG_TYPE_NAME`). The
        twin's `block_aggregate`."""
        pos = self.peek().pos
        if not agg_ok:
            raise CParseError(AGG_TYPE_NAME, pos=pos)
        head = self.i - 1
        tag = f"$anon{self._anon_ctr}"
        self._anon_ctr += 1
        agg = self._aggregate_body(kind, tag, {})
        self.unit.aggregates[tag] = agg
        self.tags.add(tag)
        self._block_types[tag] = self._spelled(head, self.i)
        self._anon_typedef[tag] = f"__bcir_anon{tag[len('$anon') :]}"
        return tag

    def _type_spec_run(self, align_ok: bool, agg_ok: bool = False) -> cast.TypeRef:
        quals: list[str] = []
        words: list[str] = []
        aggregate = ""
        base = ""
        bit_width = 0  # a C23 `_BitInt(N)` width (set when a `_BitInt` is seen)
        saw_bitint = False  # `_BitInt` seen (separate from bit_width, since N==0 is
        td: cast.TypeRef | None = (
            None  #   falsy -- the validation below rejects it as out-of-range)
        )
        while self.at("IDENT"):
            w = self.peek().text
            if w == "_BitInt":  # C23 `_BitInt ( N )` -- a bit-precise integer type
                self.nxt()
                self.eat("PUNCT", "(")
                bit_width = self._const_int()
                self.eat("PUNCT", ")")
                if saw_bitint:  # a second `_BitInt` in one specifier run -> fallback
                    raise CParseError("duplicate `_BitInt` type specifier")
                saw_bitint = True
                words.append("_BitInt")
                continue
            if (
                w == "_Atomic" and self.peek(1).text == "("
            ):  # `_Atomic ( type-name )` -- atomic type specifier
                self.nxt()
                self.eat("PUNCT", "(")
                inner = self._type_spec()
                ip, ipq = self._stars()
                self.eat("PUNCT", ")")
                return cast.TypeRef(
                    base=inner.base,
                    ptr=ip,
                    array=inner.array,
                    aggregate=inner.aggregate,
                    quals=tuple(quals) + ("_Atomic",) + inner.quals,
                    ptr_quals=ipq,
                )
            if w in ("const", "volatile", "_Atomic"):
                quals.append(w)
                self.nxt()
            elif w in ("_Alignas", "alignas"):  # an alignment specifier (CSUB-2)
                self._alignas(align_ok)
            elif w in ("static", "extern", "_Thread_local", "thread_local", "inline"):
                self.storage.add(w)  # recorded (linkable emit reads `extern` and
                self.nxt()  # `static`); otherwise storage/inline ignored
            elif w in ("struct", "union"):
                aggregate = w
                self.nxt()
                if self.at("PUNCT", "{"):  # an untagged definition: a block declaration's (CSUB-2)
                    base = self._block_aggregate(w, agg_ok)
                    break
                if (
                    self.peek().kind == "IDENT"
                    and self.peek(1).kind == "PUNCT"
                    and self.peek(1).text == "{"
                ):
                    raise CParseError(
                        AGG_BLOCK_TAGGED if agg_ok else AGG_TYPE_NAME, pos=self.peek().pos
                    )
                base = self.eat("IDENT").text  # the tag
                break
            elif w == "enum":  # `enum [tag] [{...}]` -> its compatible integer type (CF-ENUMOBJ)
                base = self._enum_spec()
                break
            elif (
                w in _TYPEOF_KW and not words and not aggregate
            ):  # typeof(type-name) / typeof(variable)
                unqual = w == "typeof_unqual"
                self.nxt()
                self.eat("PUNCT", "(")
                if self._is_decl_start():  # typeof ( type-name ), incl. `typeof(int*)`
                    inner = self._type_spec()
                    ip, ipq = self._stars()
                    self.eat("PUNCT", ")")
                    self._trailing_specs(quals)
                    # `volatile typeof(T *)`: the pointer's own qualifier, refused as `T *volatile` is
                    if "volatile" in quals and (ip or inner.ptr):
                        raise CParseError(VOLATILE_PTR, pos=self.peek().pos)
                    iquals = inner.quals
                    if unqual and not (ip or inner.ptr):  # a pointer's qualifiers are its pointee's
                        iquals = ()
                    return cast.TypeRef(
                        base=inner.base,
                        ptr=ip + inner.ptr,
                        array=inner.array,
                        aggregate=inner.aggregate,
                        quals=tuple(quals) + iquals,
                        ptr_quals=ipq,
                        # `typeof(typeof(a))`: the inner operand, which rebuilding the type had dropped
                        # ("unknown type ''"), where the twin reads it (CF-TYPEOFARR)
                        typeof_var=inner.typeof_var,
                        typeof_expr=inner.typeof_expr,
                        typeof_unqual=unqual or inner.typeof_unqual,
                    )
                expr = self._expr()  # typeof ( expression ) -- a general operand
                self.eat("PUNCT", ")")
                self._trailing_specs(quals)
                if isinstance(expr, cast.Name):  # a bare in-scope variable keeps the fast path
                    return cast.TypeRef(
                        base="", typeof_var=expr.ident, quals=tuple(quals), typeof_unqual=unqual
                    )
                return cast.TypeRef(
                    base="", typeof_expr=expr, quals=tuple(quals), typeof_unqual=unqual
                )
            elif (
                w in ("va_list", "__builtin_va_list") and not words and not aggregate
            ):  # variadic cursor type
                self.nxt()
                base = "va_list"
                break
            elif not words and self._typedef_visible(w):  # a typedef name -> expand the alias
                td = self.typedefs[w]
                self.nxt()
                break
            elif w in _TYPE_KW or is_scalar_name(w):
                # a 2-byte float where the target has none: i386 Linux (CSUB-6d), in Clang's words
                if w in HALF_FLOATS and not self.abi.float16:
                    raise CParseError(f"{w} is not supported on this target", pos=self.peek().pos)
                if w not in _TYPE_KW and words:
                    # `typedef unsigned long size_t;`: a <stdint.h> or <stddef.h> name is a typedef name, no keyword,
                    # so after a type it is the declarator, as any name is -- a unit may declare it itself (CF-RTFP;
                    # the twin's `p_type`), and its typedef then names the type, as the twin's does
                    break
                words.append(w)
                self.nxt()
                if w not in _TYPE_KW:  # ... and alone it is the whole type
                    break
            else:
                break
        # declaration specifiers come in any order (C11 6.7p1): a qualifier or storage class after a
        # struct/union tag or a typedef name (`struct s static x`, `uint32_t_alias volatile y`) is the
        # same specifier it is before one -- the scalar keyword run above already took those it met
        self._trailing_specs(quals)
        if td is not None:  # merge the alias with any leading quals
            # a qualifier of a pointer typedef qualifies the pointer, not what it points to (C11 6.7.8p3: a
            # typedef is the type it names): `const str_t p` of `typedef char *str_t` is `char *const p`, and a
            # `volatile` one is a volatile pointer (CF-QUALS)
            if "volatile" in quals and (td.ptr or td.funcptr):
                raise CParseError(VOLATILE_PTR, pos=self.peek().pos)
            if td.funcptr:  # a function-pointer alias carries its own shape
                if "const" in quals and not td.ptr and not td.array:
                    return dataclasses.replace(td, quals=tuple(sorted({"const", *td.quals})))
                if "const" in quals:  # `const opp_t pp` of `typedef op_t *opp_t`: its outer `*`
                    levels = list(td.ptr_quals or ((),) * td.ptr)
                    if levels:
                        levels[-1] = tuple(sorted({"const", *levels[-1]}))
                        return dataclasses.replace(td, ptr_quals=_qual_levels(tuple(levels)))
                return td
            levels = td.ptr_quals
            if td.ptr and "const" in quals:
                outer = list(td.ptr_quals or ((),) * td.ptr)
                outer[-1] = tuple(sorted({"const", *outer[-1]}))
                levels, quals = _qual_levels(tuple(outer)), [q for q in quals if q != "const"]
            return cast.TypeRef(
                base=td.base,
                ptr=td.ptr,
                array=td.array,
                aggregate=td.aggregate,
                quals=tuple(quals) + td.quals,
                ptr_quals=levels,
            )
        if saw_bitint:  # C23 `_BitInt(N)`: the spelling carries N + signedness;
            return self._bitint_typeref(
                words, bit_width, quals
            )  # lowering builds the `bitint` CType from it
        if not aggregate and not base:  # `enum [tag]` already set base="int"; only
            base = self._canon_scalar(words)  # canonicalize a scalar keyword run otherwise
        return cast.TypeRef(base=base, aggregate=aggregate, quals=tuple(quals))

    @staticmethod
    def _bitint_typeref(words: list[str], bit_width: int, quals) -> cast.TypeRef:
        """Build the TypeRef for a `_BitInt(N)` keyword run. The supported subset is a single `_BitInt`
        with at most one of `signed`/`unsigned` (and cv-quals, already split off): `_BitInt(N)` /
        `signed _BitInt(N)` are signed, `unsigned _BitInt(N)` unsigned. Any other word in the run (a base
        int keyword, a second `_BitInt`, a width N<2 or N>64) is rejected -- a CParseError routes the whole
        unit to fallback, the conservative boundary. The `base` is the verbatim emit spelling."""
        extra = [x for x in words if x not in ("_BitInt", "signed", "unsigned")]
        if extra or words.count("_BitInt") != 1 or ("signed" in words and "unsigned" in words):
            raise CParseError(f"unsupported `_BitInt` type specifier {' '.join(words)!r}")
        if not (2 <= bit_width <= 64):  # the faithful-emit subset (N<2 / N>64 -> fallback)
            raise CParseError(f"`_BitInt({bit_width})` is outside the supported width range 2..64")
        signed = "unsigned" not in words
        spelling = f"_BitInt({bit_width})" if signed else f"unsigned _BitInt({bit_width})"
        return cast.TypeRef(base=spelling, quals=tuple(quals), bit_width=bit_width)

    @staticmethod
    def _canon_scalar(words: list[str]) -> str:
        if not words:
            raise CParseError("expected a type")
        # `signed char` is a DISTINCT type from plain `char`: it is signed on every target, whereas
        # plain `char`'s signedness is implementation-defined (signed on x86, unsigned on ARM). Keep it
        # so the emit spells it faithfully. For every OTHER integer, `signed` is the default -- drop it.
        if set(words) == {"signed", "char"}:
            return "signed char"
        # C99 `_Complex` (the <complex.h> spelling is `complex`): `<float> _Complex` in either keyword
        # order; a bare `_Complex` with no float keyword means `double _Complex`.
        if "_Complex" in words or "complex" in words:
            rest = [w for w in words if w not in ("_Complex", "complex", "signed")]
            flt = " ".join(rest) if rest else "double"
            if flt not in ("float", "double", "long double"):
                raise CParseError(f"unsupported _Complex element type {flt!r}")
            return f"{flt} _Complex"
        # a 2-byte float (CSUB-6d) takes no other type specifier: a sign as Clang refuses it, any other in one reason
        halves = [w for w in words if w in HALF_FLOATS]
        if halves:
            others = list(words)
            others.remove(halves[0])
            if any(w in ("signed", "unsigned") for w in others):
                raise CParseError(f"'{halves[0]}' cannot be signed or unsigned")
            if others:
                raise CParseError(f"'{halves[0]}' cannot be combined with '{others[0]}'")
            return halves[0]
        words = [w for w in words if w != "signed"]
        if not words:
            return "int"  # a bare `signed` == int
        joined = " ".join(words)
        # canonicalize the legal multi-word combos; otherwise it's a single fixed-width name.
        table = {
            "unsigned": "unsigned int",
            "unsigned int": "unsigned int",
            "long long": "long long",
            "unsigned long": "unsigned long",
            "unsigned long long": "unsigned long long",
            "unsigned char": "unsigned char",
            "unsigned short": "unsigned short",
        }
        return table.get(joined, words[-1] if len(words) == 1 else joined)

    def _star_quals(self) -> tuple:
        """The qualifiers after a `*` (C11 6.7.6.1p1), consumed: `const` and `restrict`, which a function type
        spells and compares (CF-QUALS). A `volatile` one makes the pointer object volatile, every access of which
        C performs as written (6.7.3p7) and no lowering here does -- refused, as the twin refuses it."""
        quals = set()
        while self.at("IDENT") and self.peek().text in _PTR_QUAL:
            q = _PTR_QUAL[self.peek().text]
            if q == "volatile":
                raise CParseError(VOLATILE_PTR, pos=self.peek().pos)
            quals.add(q)
            self.nxt()
        return tuple(sorted(quals))

    def _stars(self) -> tuple:
        """The `*`s at the cursor and each one's qualifiers, consumed: their count and their `ptr_quals` (one
        tuple per `*`, from the base out; () when none is qualified)."""
        levels, pos = [], self.peek().pos
        while self.at("OP", "*"):
            self.nxt()
            levels.append(self._star_quals())
        return len(levels), (_qual_levels(tuple(levels), pos) if any(levels) else ())

    def _skip_stars(self, k: int) -> int:
        """Past the `*`s at `k` tokens from the cursor and their qualifiers (a lookahead; nothing consumed)."""
        while self.peek(k).kind == "OP" and self.peek(k).text == "*":
            k += 1
            while self.peek(k).kind == "IDENT" and self.peek(k).text in _PTR_QUAL:
                k += 1
        return k

    def _row_ptr_declarator_at(self, k: int = 0) -> bool:
        """`( * name ) [` at `k` tokens from the cursor: a pointer-to-array declarator `T (*name)[N]` (C11 6.7.6.1),
        which a function-pointer declarator `T (*name)(P)` shares its first four tokens with (the twin's
        `row_ptr_at`)."""

        def tok(j, kind, text):
            t = self.peek(k + j)
            return t.kind == kind and t.text == text

        return (
            tok(0, "PUNCT", "(")
            and tok(1, "OP", "*")
            and self.peek(k + 2).kind == "IDENT"
            and self.peek(k + 2).text not in _PTR_QUAL
            and tok(3, "PUNCT", ")")
            and tok(4, "PUNCT", "[")
        )

    def _row_ptr_type_name_at(self) -> bool:
        """`( * ) [` at the cursor: the abstract declarator of a pointer-to-array type name, `T (*)[N]` (C11 6.7.7), which
        an abstract function-pointer one, `T (*)(P)`, shares its first three tokens with (the twin's
        `row_ptr_name_at`)."""
        return (
            self.at("PUNCT", "(")
            and self.peek(1).kind == "OP"
            and self.peek(1).text == "*"
            and self.peek(2).kind == "PUNCT"
            and self.peek(2).text == ")"
            and self.peek(3).kind == "PUNCT"
            and self.peek(3).text == "["
        )

    def _row_ptr_type_name(self, base: cast.TypeRef) -> cast.TypeRef:
        """A cast's type name `T (*)[N]` (CSUB-2f), `bcir_cpp.c`'s `(char (*)[BCIR_CPP_NAME])blk`: a pointer to a row of
        N scalars, the type a member `T (*m)[N]` has, of the same rows (`ROW_PTR_ELEM`) -- the cursor on its `(`, the
        `)` closing the cast after it. A compound literal of the type, `(T (*)[N]){...}`, is no cast and is refused
        (`ROW_PTR_PLACE`), as the twin refuses both."""
        pos = self.peek().pos
        self.nxt()  # (
        self.nxt()  # *
        self.nxt()  # )
        dims = []
        while self.at("PUNCT", "["):
            self.nxt()
            dims.append(0 if self.at("PUNCT", "]") else self._const_dim())
            self.eat("PUNCT", "]")
        if not _row_ptr_rows_ok(base, tuple(dims)):
            raise CParseError(ROW_PTR_ELEM, pos=pos)
        self.eat("PUNCT", ")")
        if self.at("PUNCT", "{"):
            raise CParseError(ROW_PTR_PLACE, pos=self.peek().pos)
        return dataclasses.replace(base, array=(0, dims[0]), row_ptr=True)

    def _row_ptr_member(self, base: cast.TypeRef):
        """A member `T (*name)[N]` (CSUB-2d), `bcir_cir.h`'s `char (*calls)[BCIR_CIR_NAME]`: a pointer to a row of N
        scalars, laid out as a pointer, whose `p->m[k][j]` steps by the row. A row of more than one dimension, of no
        constant size or past 65535, or of an element no plain scalar is (a struct, a pointer, a function pointer, a
        typedef'd array, a `typeof`, a `_BitInt`, a volatile or `_Atomic` one), is refused (`ROW_PTR_ELEM`), as the
        twin refuses it."""
        pos = self.peek().pos
        if not self.at("PUNCT", "("):  # `T *(*m)[N]`: a row of pointers
            raise CParseError(ROW_PTR_ELEM, pos=pos)
        tref, name = self._declarator(base)
        if not _row_ptr_rows_ok(base, tref.array[1:]):
            raise CParseError(ROW_PTR_ELEM, pos=pos)
        return tref, name

    def _declarator(self, base: cast.TypeRef, abstract: bool = False):
        """Parse `*` pointer prefixes, the name, and `[N]` array suffixes onto `base`. `abstract`: a
        parameter's, whose name may be left out (the name is then ""). Each `*` keeps its qualifiers
        (`ptr_quals`, CF-QUALS); `restrict` is an aliasing hint no layout reads."""
        ptr, pq = self._stars()
        # pointer-to-array declarator `(*name)[N]...` -- a "row pointer" (what `T m[][N]` decays to);
        # modeled as the equivalent multi-dim array param (outer dim unspecified) so `m[i][j]` flattens
        # row-major exactly as for `T m[A][N]`. The remaining vendor-header declarator form.
        if ptr == 0 and self.at("PUNCT", "("):
            save = self.i
            self.nxt()  # (
            # the row pointer's own qualifiers: a top-level `const` or `restrict` of the parameter
            inner, _quals = self._stars()
            if (
                inner == 1
                and self.at("IDENT")
                and self.peek(1).kind == "PUNCT"
                and self.peek(1).text == ")"
            ):
                nm = self.nxt().text  # the name
                self.nxt()  # )
                if self.at("PUNCT", "["):
                    dims = []
                    while self.at("PUNCT", "["):
                        self.nxt()
                        dims.append(0 if self.at("PUNCT", "]") else self._const_dim())
                        self.eat("PUNCT", "]")
                    return cast.TypeRef(
                        base=base.base,
                        ptr=0,
                        array=tuple([0] + dims),
                        aggregate=base.aggregate,
                        quals=base.quals,
                        typeof_var=base.typeof_var,
                        typeof_expr=base.typeof_expr,
                        typeof_unqual=base.typeof_unqual,
                        bit_width=base.bit_width,
                        row_ptr=True,
                    ), nm
            self.i = save  # not `(*name)[..]` -> a normal declarator
        name = self.eat("IDENT").text if not abstract or self.at("IDENT") else ""
        dims = []
        vla = None
        vla_dims: tuple = ()
        raw: list = []  # per-dim: an int (literal) or an expression (runtime)
        while self.at("PUNCT", "["):
            self.nxt()
            if self.at("PUNCT", "]"):
                raw.append(0)  # an incomplete `[]` dimension
            else:
                raw.append(self._dim(self._assign()))  # a constant: a static dim, else a runtime
            self.eat("PUNCT", "]")
        if any(not isinstance(d, int) for d in raw):  # at least one RUNTIME dim -> a VLA
            if len(raw) > 3:
                raise CParseError(
                    "a variable-length array of more than 3 dimensions is not supported"
                )
            if len(raw) == 1:
                vla = raw[0]  # a 1-D VLA -- the existing representation (unchanged path)
                dims = [0]
            else:
                vla_dims = tuple(raw)  # a MULTI-dim VLA `T a[m][n]` -- per-dim (literal | expr)
                dims = [0] * len(raw)
        else:
            dims = raw  # all-literal -> a static (possibly multi-dim) array
        if (
            base.funcptr
        ):  # `binop_fn fn` -- the funcptr shape, and the pointers to it and the arrays of it
            if vla is not None or vla_dims:  # (`op_t *p`, `op_t ops[3]`) keep it too (CF-FPTAB)
                raise CParseError(
                    "a variable-length array of function pointers is not supported",
                    pos=self.peek().pos,
                )
            if ptr == 0 and not dims:
                return base, name
            shaped = dataclasses.replace(
                base,
                ptr=base.ptr + ptr,
                array=tuple(dims) + tuple(base.array),
                ptr_quals=_join_levels(base, ptr, pq),
            )
            return shaped, name
        if ptr and base.array:  # `row_t *p` of `typedef T row_t[N]`: a pointer to an array has no
            raise CParseError(  # TypeRef spelling (it would read as an array of pointers)
                "a pointer to a typedef'd array is not supported", pos=self.peek().pos
            )
        return cast.TypeRef(
            base=base.base,
            ptr=ptr + base.ptr,  # base.ptr != 0 only for typeof(T*)
            # the declarator's own dims are the outer ones: `row_t rw[2]` is two `row_t`s
            array=tuple(dims) + tuple(base.array),
            vla=vla,
            vla_dims=vla_dims,
            aggregate=base.aggregate,
            quals=base.quals,
            typeof_var=base.typeof_var,
            typeof_expr=base.typeof_expr,
            typeof_unqual=base.typeof_unqual,
            bit_width=base.bit_width,
            ptr_quals=_join_levels(base, ptr, pq),
        ), name

    # --- functions ---
    def _func_body(
        self, ret: cast.TypeRef, name: str, reproducible: bool = False, static: bool = False
    ) -> cast.Func:
        self.eat("PUNCT", "(")
        params = []
        variadic = False
        # the list's own scope: a parameter hides a typedef of its name from the end of its declarator, so no later
        # parameter's type is read through it -- `f(uint32_t T, T x)` (C11 6.2.1p4, p7; the twin binds each as read)
        listed: dict = {}
        self.scopes.append(listed)
        try:
            if not (self.at("PUNCT", ")") or self.at("IDENT", "void") and self.peek(1).text == ")"):
                while True:
                    if self.at("PUNCT", "..."):  # a trailing `...` -- the function is variadic
                        self.nxt()
                        variadic = True
                        break
                    ptype = self._type_spec()
                    # a prototype may leave a parameter unnamed (`T g(uint32_t *, uint32_t);`); a definition
                    # names every one it binds, which the check below the list asks
                    ptype, pname = self._declarator_or_funcptr(ptype, abstract=True)
                    params.append(cast.Param(ptype, pname))
                    if pname:
                        listed[pname] = None
                    if self.at("PUNCT", ","):
                        self.nxt()
                        continue
                    break
            elif self.at("IDENT", "void"):
                self.nxt()
        finally:
            self.scopes.pop()
        self.eat("PUNCT", ")")
        if self.at("PUNCT", ";"):  # a PROTOTYPE (`T name(params);`): record the
            self.nxt()  # signature -- a cross-TU callee (Phase 3 linking)
            self.unit.protos[name] = (
                ret,
                tuple(p.type for p in params),
            )  # or an in-unit forward decl
            # `T name(P, ...);`: its `extern` declaration keeps the `...` (CF-EXTDESIG)
            if variadic:
                self.unit.variadic_protos.add(name)
            self._declared.add(name)
            return None
        if any(not p.name for p in params):
            raise CParseError(
                f"a parameter of the definition of {name!r} has no name", pos=self.peek().pos
            )
        # the function is in scope from its declarator on, so its own body may name it (C11 6.2.1p7)
        self._declared.add(name)
        declared = frozenset(self._declared)
        # the parameters' scope encloses the body's block
        self.scopes.append(dict.fromkeys(p.name for p in params))
        self._block_types = {}  # the untagged aggregates its block declarations define (CSUB-2)
        try:
            body = self._block()
        finally:
            self.scopes.pop()
        block_types, self._block_types = tuple(self._block_types.items()), {}
        return cast.Func(
            ret=ret,
            name=name,
            params=tuple(params),
            body=body,
            variadic=variadic,
            reproducible=reproducible,
            static_fn=static,
            declared=declared,
            block_types=block_types,
        )

    # --- statements ---
    def _block(self) -> tuple:
        with self._descend():  # depth guard: _block<->_stmt nesting (`{{{...}}}`) cycle
            self.eat("PUNCT", "{")
            self._claim_pragmas()  # a function's body, a block, a statement expression's
            stmts = []
            self.scopes.append({})  # a block is a scope: the names it declares end with it,
            tags = dict(self.enum_tags)  # its enumeration tags too (CF-CONSTEXPR2)
            try:
                while not self.at("PUNCT", "}"):
                    if not self.recover:
                        stmts.append(self._stmt())
                        continue
                    try:  # statement-level recovery: a bad
                        stmts.append(self._stmt())  # statement doesn't abandon the block
                    except CParseError as e:
                        self._record(e)
                        if not self._sync_stmt():  # hit the block's `}` / EOF -> stop
                            break
            finally:
                self.scopes.pop()
                self.enum_tags = tags
            self.eat("PUNCT", "}")
            return tuple(stmts)

    def _enumerator(self, w: str):
        """The value of the enumerator `w` names where it is read, or None: the innermost declaration of `w` is
        the one it denotes (C11 6.2.1p4) -- a name the function declares in a block scope enclosing this point (a
        local, a parameter, a loop's own declaration) hides an enumerator of an enclosing scope, which is then no
        constant (CF-ENUMSCOPE), and an enumerator a block declares hides an outer object or enumerator to the end
        of the block (CF-CONSTEXPR2; the twin's `visible_enum`). Reading the enumerator there had folded it in
        place of the object."""
        for scope in reversed(self.scopes):
            if w in scope:
                return scope[w]
        return self.enums.get(w)

    def _trailing_specs(self, quals: list) -> None:
        """The specifiers after a type's name -- a struct tag, a typedef name, a `typeof(...)`: a qualifier or
        storage class there is the one before it (C11 6.7p1), so `typeof(x) volatile y` is `volatile typeof(x) y`.
        One scan for each: the `typeof` branch had returned before the scan the others make, so the unit was a
        parse error where the twin lowered it (CF-TYPEOFARR)."""
        while self.at("IDENT") and self.peek().text in _TRAILING_SPEC:
            w = self.nxt().text
            if w in ("const", "volatile"):
                quals.append(w)
            else:
                self.storage.add(w)

    def _typedef_visible(self, w: str) -> bool:
        """Whether `w` names a typedef where it is read: a name the function declares in a block scope enclosing this
        point -- a local, a parameter, a loop's own declaration, an enumerator a block declares -- hides a file-scope
        typedef of its name from the end of its declarator to the end of its block (C11 6.2.1p4, p7), so it starts
        no declaration there, no cast and no `sizeof` type-name (CF-TYPEDEFSCOPE; the twin's `visible_typedef`).
        Reading the typedef there had refused `uint32_t T = s; T = T * 3u;`, read `T * x;` as a declaration and
        `(T) - s` as a cast, and taken `sizeof(T)` for the type's size: the last two silently."""
        return w in self.typedefs and not any(w in scope for scope in self.scopes)

    def _is_decl_start(self) -> bool:
        """A declaration starts with a type: a keyword, a scalar or typedef name. A struct tag alone is
        not one -- tags have their own name space (C11 6.2.3), so a local `s` beside a `struct s` is an
        expression statement, never a declaration."""
        if not self.at("IDENT"):
            return False
        w = self.peek().text
        return (
            w in _TYPE_KW
            or w in _TYPEOF_KW
            or w == "enum"
            or is_scalar_name(w)
            or w in ("va_list", "__builtin_va_list", "_Atomic")
            or w in ("_Alignas", "alignas")  # an alignment specifier opens a declaration (CSUB-2)
            or self._typedef_visible(w)
        )

    def _stmt(self):
        # `[[...]] stmt` / `[[...]] T x;` (C23), PORT-3's timing among them
        if self._at_attribute_run():
            return self._attributed_stmt()
        if self.at("PUNCT", ";"):  # empty statement -> a no-op (e.g. the
            self.nxt()  # body of `for(...);` / `while(...);`, `if(c);`)
            return cast.Seq(())
        if self.at("PUNCT", "{"):
            return cast.Block(self._block())  # bare `{ ... }` -> an inline-lowered scope
        if self.at("IDENT", "return"):
            self.nxt()
            val = None if self.at("PUNCT", ";") else self._expr()
            self.eat("PUNCT", ";")
            return cast.Return(val)
        if self.at("IDENT", "if"):
            return self._if()
        if self.at("IDENT", "while"):
            self.nxt()
            self.eat("PUNCT", "(")
            cond = self._expr()
            self.eat("PUNCT", ")")
            return cast.While(cond, self._block() if self.at("PUNCT", "{") else (self._stmt(),))
        if self.at("IDENT", "for"):
            return self._for()
        if self.at("IDENT", "switch"):
            return self._switch()
        if self.at("IDENT", "do"):
            self.nxt()
            body = self._block() if self.at("PUNCT", "{") else (self._stmt(),)
            self.eat("IDENT", "while")
            self.eat("PUNCT", "(")
            cond = self._expr()
            self.eat("PUNCT", ")")
            self.eat("PUNCT", ";")
            return cast.DoWhile(cond, body)
        if self.at("IDENT", "break"):
            self.nxt()
            self.eat("PUNCT", ";")
            return cast.Break()
        if self.at("IDENT", "continue"):
            self.nxt()
            self.eat("PUNCT", ";")
            return cast.Continue()
        if self.at("IDENT", "goto"):
            self.nxt()
            if self.at("OP", "*"):  # `goto *expr;` -- a computed (indirect) goto (GNU)
                self.nxt()
                target = self._expr()
                self.eat("PUNCT", ";")
                return cast.ComputedGoto(target)
            label = self.eat("IDENT").text
            self.eat("PUNCT", ";")
            return cast.Goto(label)
        if self._at_asm_stmt():
            return self._asm()  # GNU inline assembly (ASM1 trusted opaque edge)
        if self.at("IDENT") and self.peek(1).kind == "PUNCT" and self.peek(1).text == ":":
            name = self.nxt().text  # `label:` — the labeled stmt follows
            self.eat("PUNCT", ":")
            return cast.Label(name)
        if self.peek().kind == "IDENT" and self.peek().text in _STATIC_ASSERT:
            self._static_assert()  # a block item that declares nothing: no statement
            return cast.Seq(())
        if self.at("IDENT", "static") or self._is_decl_start():
            return self._decl_stmt()
        expr = self._incdec() or self._expr()  # i++ / ++i / i-- / --i, else an expression
        self.eat("PUNCT", ";")
        return cast.ExprStmt(expr)

    def _for(self) -> cast.For:
        """`for (init ; cond ; step) body` — desugars onto the while machinery in lowering:
        `init; while(cond){ body; step }` (no `break`/`continue` yet, so this is exact)."""
        self.eat("IDENT", "for")
        self.eat("PUNCT", "(")
        # the loop's own declaration is in scope to the end of its body (6.8.5p5)
        self.scopes.append({})
        try:
            if self.at("PUNCT", ";"):  # empty init
                init = None
                self.nxt()
            elif self._is_decl_start():
                init = self._decl_stmt()  # a declaration (consumes its `;`)
            else:
                # one or more comma-separated expressions (`r = 0, w = 0`), run in order once before the loop:
                # the comma operator in its other dominant position, read as the step's pieces are (CSUB-5c)
                parts = [cast.ExprStmt(self._incdec() or self._expr())]
                while self.at("PUNCT", ","):
                    self.nxt()
                    parts.append(cast.ExprStmt(self._incdec() or self._expr()))
                init = parts[0] if len(parts) == 1 else cast.Seq(tuple(parts))
                self.eat("PUNCT", ";")
            cond = cast.IntLit(1) if self.at("PUNCT", ";") else self._expr()
            self.eat("PUNCT", ";")
            step = None if self.at("PUNCT", ")") else self._for_step()
            self.eat("PUNCT", ")")
            body = self._block() if self.at("PUNCT", "{") else (self._stmt(),)
        finally:
            self.scopes.pop()
        return cast.For(init, cond, step, body)

    def _for_step(self):
        """The for-loop step: one or more comma-separated simple expressions (`i++, j--`), each an
        inc/dec or an assignment, run in order at the end of every iteration (the comma operator in
        its dominant position). A single element returns a bare ExprStmt; several wrap in a Seq."""
        parts = [cast.ExprStmt(self._incdec() or self._assign())]
        while self.at("PUNCT", ","):
            self.nxt()
            parts.append(cast.ExprStmt(self._incdec() or self._assign()))
        return parts[0] if len(parts) == 1 else cast.Seq(tuple(parts))

    def _incdec(self):
        """`i++` / `++i` / `i--` / `--i` with the value discarded (statement / for-clause) -> the
        assignment `i = i ± 1`. Returns the Assign, or None (consuming nothing) if not an inc/dec -- or if the
        operand is more than a name (`++h.next->v`, `++p[i]`, `++*p`), which the expression grammar parses as
        an increment of that lvalue (CF-SPLIT2: taking `++h` here refused the rest of the statement)."""
        if (self.at("OP", "++") or self.at("OP", "--")) and not (
            self.peek(1).kind == "IDENT"
            and not (
                (self.peek(2).kind == "PUNCT" and self.peek(2).text in (".", "[", "("))
                or (self.peek(2).kind == "OP" and self.peek(2).text in ("->", "++", "--"))
            )
        ):
            return None
        if self.at("OP", "++") or self.at("OP", "--"):
            op = self.nxt().text[0]
            tk = self.eat("IDENT")
            nm = cast.Name(tk.text, pos=tk.pos)
            return cast.Assign(nm, cast.Binary(op, nm, cast.IntLit(1)))
        if self.at("IDENT") and self.peek(1).kind == "OP" and self.peek(1).text in ("++", "--"):
            tk = self.nxt()
            op = self.nxt().text[0]
            nm = cast.Name(tk.text, pos=tk.pos)
            return cast.Assign(nm, cast.Binary(op, nm, cast.IntLit(1)))
        return None

    def _at_asm_stmt(self) -> bool:
        """Whether the cursor begins a GNU inline-asm STATEMENT. `asm` is NOT a keyword (it stays a usable
        ISO-C identifier under -std=c11), so it is recognized CONTEXTUALLY: the `asm`/`__asm__` token must be
        FOLLOWED BY `(` (basic/extended asm) or a `volatile`/`__volatile__`/`goto`/`inline` qualifier
        (extended asm). Otherwise `asm` is an ordinary identifier (`int asm = 3; asm = 4; return asm + 1;`)
        and this falls through to the normal declaration/expression-statement parsing. (`__asm__` IS a reserved
        keyword, but is recognized the same way so a stray `__asm__;` still degrades gracefully.)"""
        if not (self.at("IDENT", "asm") or self.at("IDENT", "__asm__")):
            return False
        nxt = self.peek(1)
        return (nxt.kind == "PUNCT" and nxt.text == "(") or (
            nxt.kind == "IDENT" and nxt.text in ("volatile", "__volatile__", "goto", "inline")
        )

    def _asm_template(self) -> str:
        """The asm TEMPLATE string: a string literal with adjacent-literal concatenation (`"a\\n" "b"`),
        returned as the SOURCE spelling (quotes intact) so it re-emits verbatim. Concatenation is legitimate
        for the template (unlike a constraint/clobber, which is exactly one token -- see _asm_single_string)."""
        if not self.at("STRING"):
            tk = self.peek()
            raise CParseError(
                f"expected a string literal in asm, got {tk.kind} {tk.text!r}", pos=tk.pos
            )
        text = self.nxt().text
        while self.at("STRING"):  # adjacent literals concatenate (kept adjacent,
            text += " " + self.nxt().text  # like the expression-level string concatenation)
        return text

    def _asm_single_string(self, what: str) -> str:
        """Exactly ONE string-literal token (a constraint or a clobber) -- NO adjacent-literal concatenation,
        so a missing comma (`"cc" "memory"`) is a clean CParseError, not a silently-merged operand. Returned
        as the SOURCE spelling (quotes intact)."""
        if not self.at("STRING"):
            tk = self.peek()
            raise CParseError(
                f"expected a {what} string literal in asm, got {tk.kind} {tk.text!r}", pos=tk.pos
            )
        return self.nxt().text

    def _asm_operand(self):
        """One extended-asm operand: `[ [ symbolic-name ] ] "constraint" ( expr )`. The optional bracketed
        symbolic name (`[name]`) precedes the constraint (exactly one string token); the operand is a
        parenthesized expression (reused for both outputs and inputs -- the output-lvalue restriction is
        enforced in lowering with an honest diagnostic). Returns (symbolic_name | None, constraint_str, expr)."""
        name = None
        if self.at("PUNCT", "["):  # an optional `[symbolic-name]`
            self.nxt()
            name = self.eat("IDENT").text
            self.eat("PUNCT", "]")
        constraint = self._asm_single_string("constraint")
        self.eat("PUNCT", "(")
        expr = self._expr()  # reuse the expression/lvalue parser
        self.eat("PUNCT", ")")
        return (name, constraint, expr)

    def _asm_operands(self) -> tuple:
        """A (possibly empty) comma-separated operand list, terminated by `:` or `)`. An empty section
        (`: :`) is valid."""
        if self.at("PUNCT", ":") or self.at("PUNCT", ")"):
            return ()
        ops = [self._asm_operand()]
        while self.at("PUNCT", ","):
            self.nxt()
            ops.append(self._asm_operand())
        return tuple(ops)

    def _asm_clobbers(self) -> tuple:
        """A (possibly empty) comma-separated clobber list of string literals (`"memory"`, `"cc"`, …), each
        exactly ONE token (a missing comma is a clean error), terminated by `:` or `)`."""
        if self.at("PUNCT", ":") or self.at("PUNCT", ")"):
            return ()
        clob = [self._asm_single_string("clobber")]
        while self.at("PUNCT", ","):
            self.nxt()
            clob.append(self._asm_single_string("clobber"))
        return tuple(clob)

    def _asm_labels(self) -> tuple:
        """The `asm goto` label list — a comma-separated list of label identifiers, terminated by `)`."""
        if self.at("PUNCT", ")"):
            return ()
        labels = [self.eat("IDENT").text]
        while self.at("PUNCT", ","):
            self.nxt()
            labels.append(self.eat("IDENT").text)
        return tuple(labels)

    def _asm(self) -> cast.AsmStmt:
        """GNU inline assembly as a statement (ASM1 — a trusted opaque effect edge):
          basic:    `asm ( "template" ) ;`
          extended: `asm [volatile|__volatile__] ( "template" [: outputs [: inputs [: clobbers [: labels]]]] ) ;`
        Both `asm` and `__asm__` introduce it. The TEMPLATE + constraints + clobbers are kept as source
        spellings so they re-emit verbatim (ISA-neutral pass-through); the operands reuse the normal
        expression/lvalue parsers. A malformed asm raises a clean CParseError rather than crashing."""
        self.nxt()  # the `asm` / `__asm__` keyword
        is_volatile = False
        is_goto = False
        while (
            self.at("IDENT", "volatile")
            or self.at("IDENT", "__volatile__")
            or self.at("IDENT", "inline")
            or self.at("IDENT", "goto")
        ):
            qual = self.nxt().text  # asm-qualifiers: volatile / inline / goto (any order)
            if qual in ("volatile", "__volatile__"):
                is_volatile = True
            elif qual == "goto":
                is_goto = True  # `asm goto` -- a label list (parsed; rejected below)
            # `inline` is accepted + ignored (a size hint, value-neutral)
        self.eat("PUNCT", "(")
        template = self._asm_template()
        outputs: tuple = ()
        inputs: tuple = ()
        clobbers: tuple = ()
        labels: tuple = ()
        is_basic = not self.at("PUNCT", ":")  # BASIC == no colon sections at all (so the emit can
        #   re-render the basic form ONLY for a true basic asm,
        #   not an all-empty EXTENDED asm -- else a non-volatile
        #   `asm("x" : :)` would round-trip to volatile/barriered)
        if self.at("PUNCT", ":"):  # extended form: at least the outputs section
            self.nxt()
            outputs = self._asm_operands()
            if self.at("PUNCT", ":"):
                self.nxt()
                inputs = self._asm_operands()
                if self.at("PUNCT", ":"):
                    self.nxt()
                    clobbers = self._asm_clobbers()
                    if is_goto and self.at(
                        "PUNCT", ":"
                    ):  # the 5th section: ONLY `asm goto` has labels -- a
                        self.nxt()  #   non-goto trailing `: labels` falls through to the
                        labels = (
                            self._asm_labels()
                        )  #   `)` and raises a clean syntax error (not a misleading
                        #   "asm goto" downstream message)
        else:
            is_volatile = True  # a BASIC asm is implicitly volatile (§6.47.1)
        self.eat("PUNCT", ")")
        self.eat("PUNCT", ";")
        return cast.AsmStmt(
            template=template,
            outputs=outputs,
            inputs=inputs,
            clobbers=clobbers,
            is_volatile=is_volatile,
            goto_labels=labels,
            is_goto=is_goto,
            is_basic=is_basic,
        )

    def _switch(self):
        """`switch (disc) { case C: ...; break; default: ...; }` -> a real C `switch`: the
        discriminant + a flat body sequence (`Case` / `Default` labels interleaved with statements,
        `break;` preserved as a `Break`). Cross-clause fallthrough is modeled exactly (the body runs
        from the matched label until a break), and the case labels are folded constant expressions."""
        self.eat("IDENT", "switch")
        self.eat("PUNCT", "(")
        disc = self._expr()
        self.eat("PUNCT", ")")
        self.eat("PUNCT", "{")
        self._claim_pragmas()  # a switch's body is a compound statement too
        body: list = []
        while not self.at("PUNCT", "}"):
            if self.at("IDENT", "case"):
                self.nxt()
                body.append(cast.Case(self._const_eval(self._expr())))  # case <const>:
                self.eat("PUNCT", ":")
            elif self.at("IDENT", "default"):
                self.nxt()
                self.eat("PUNCT", ":")
                body.append(cast.Default())
            else:
                body.append(self._stmt())  # a statement (incl. `break;` -> cast.Break)
        self.eat("PUNCT", "}")
        return cast.Switch(disc, tuple(body))

    def _if(self) -> cast.If:
        self.eat("IDENT", "if")
        self.eat("PUNCT", "(")
        cond = self._expr()
        self.eat("PUNCT", ")")
        then = self._block() if self.at("PUNCT", "{") else (self._stmt(),)
        els: tuple = ()
        if self.at("IDENT", "else"):
            self.nxt()
            els = self._block() if self.at("PUNCT", "{") else (self._stmt(),)
        return cast.If(cond, then, els)

    def _decl_stmt(self):
        """A local declaration, possibly with several comma-separated declarators sharing one
        type-specifier: `T a = x, b, c = z;` == `T a = x; T b; T c = z;`. Each declarator re-derives
        its own pointer/array shape from the base (so `int *p, q;` types p pointer, q int)."""
        self.storage = set()  # this declaration's own storage classes, wherever they are spelled
        start = self.i
        self.align_ok, self.align = (
            True,
            0,
        )  # an object declaration: `_Alignas(N)` may be among its specifiers
        # ... and the definition of the untagged aggregate it declares objects of (CSUB-2)
        self.agg_ok = True
        try:
            base = self._type_spec()
        finally:
            self.align_ok = self.agg_ok = False
        align = self.align
        # `enum [tag] { ... };`: a declaration of the enumeration's constants (and tag) alone, in scope to the end of
        # the block (C11 6.7p2; CF-CONSTEXPR2)
        spec = {t.text for t in self.t[start : self.i]}
        if self.at("PUNCT", ";") and "enum" in spec and not spec & {"struct", "union"}:
            self.nxt()
            return cast.Seq(())
        # a block-scope `extern` names an object defined elsewhere, never a new local: binding it as
        # one read an uninitialized object (CF-STORAGE)
        if "extern" in self.storage:
            raise CParseError(
                "a block-scope extern declaration is not supported", pos=self.peek().pos
            )
        # `static` in any position: `volatile static T n` and `T static n` are static (6.7p1)
        is_static = "static" in self.storage
        # thread storage is kept (CF-TLS): each thread has its own object. At block scope it needs `static` too
        # (C11 6.7.1p3; a block-scope `extern` is refused above)
        is_thread = bool(self.storage & _THREAD_SPEC)
        if is_thread and not is_static:
            raise CParseError(
                "a block-scope `_Thread_local` object that is not `static`", pos=self.peek().pos
            )
        decls = []
        while True:
            tref, name = self._declarator_or_funcptr(base)
            # in scope from the end of its declarator, its own initializer included (6.2.1p7)
            if self.scopes:
                self.scopes[-1][name] = None
            init = None
            if self.at("OP", "="):
                self.nxt()
                init = self._init_value()
            decls.append(
                cast.Decl(
                    tref,
                    name,
                    init,
                    static_storage=is_static,
                    thread_storage=is_thread,
                    align=align,
                )
            )
            if self.at("PUNCT", ","):  # another declarator off the same specifier
                self.nxt()
                continue
            break
        self.eat("PUNCT", ";")
        return decls[0] if len(decls) == 1 else cast.Seq(tuple(decls))

    def _init_value(self):
        """A declarator initializer: a scalar expression, or a braced aggregate initializer (positional
        + `[i]=` / `.field=` designators) for a struct/union/array local."""
        if not self.at("PUNCT", "{"):
            return self._expr()
        with (
            self._descend()
        ):  # depth guard: nested braced initializers (`{{{...}}}`) self-recurse here
            return self._init_value_braced()

    def _init_value_braced(self):
        self.nxt()
        entries = []
        while not self.at("PUNCT", "}"):
            key = None
            if self.at("PUNCT", "[") or self.at(
                "PUNCT", "."
            ):  # a designator (possibly a nested chain)
                steps = []  # .a.b / .v[i] / [i][j] -> a step list
                while self.at("PUNCT", "[") or self.at("PUNCT", "."):
                    if self.at("PUNCT", "["):
                        self.nxt()
                        steps.append(("a", self._const_eval(self._expr())))
                        self.eat("PUNCT", "]")
                    else:
                        self.nxt()
                        steps.append(("m", self.eat("IDENT").text))
                self.eat("OP", "=")
                # one designator keeps the scalar key (int index / str field); a chain is a tuple of steps
                key = steps[0][1] if len(steps) == 1 else tuple(steps)
            # the value may itself be a braced initializer (a nested aggregate: a struct's array member
            # `{ {e0,e1,..}, n }`, or a nested struct/array) -- recurse through `_init_value`.
            entries.append((key, self._init_value()))
            if self.at("PUNCT", ","):
                self.nxt()
        self.eat("PUNCT", "}")
        return cast.AggInit(entries=tuple(entries))

    # --- expressions (precedence climbing) ---
    def _expr(self):
        return self._assign()

    def _comma(self):
        """A FULL expression with the comma operator (lowest precedence): `a, b` evaluates `a` for its side
        effects, discards it, and yields `b`. Only valid where C allows a full `expression` -- used for the
        PRIMARY parenthesized `( ... )`. Call ARGUMENTS and initializer ELEMENTS keep `_assign` (there the
        comma is a separator, not the operator), so `f(a, b)` / `{a, b}` are unaffected."""
        with (
            self._descend()
        ):  # depth guard: _comma is the parenthesized-expression re-entry (`(...)`)
            e = self._assign()
            while self.at("PUNCT", ","):
                self.nxt()
                e = cast.Binary(",", e, self._assign())
            return e

    def _assign(self):
        lhs = self._ternary()
        if self.at("OP", "="):
            self.nxt()
            return cast.Assign(lhs, self._assign())
        if self.peek().kind == "OP" and self.peek().text in _COMPOUND:
            op = _COMPOUND[self.nxt().text]
            return cast.Assign(lhs, cast.Binary(op, lhs, self._assign()))
        return lhs

    def _ternary(self):
        cond = self._binary(0)
        if self.at("PUNCT", "?"):  # cond ? then : els  (right-associative)
            self.nxt()
            then = self._assign()  # the middle is a full expression
            self.eat("PUNCT", ":")
            els = self._assign()  # the else nests another conditional
            return cast.Ternary(cond, then, els)
        return cond

    def _binary(self, level: int):
        if level >= len(_PRECEDENCE):
            return self._unary()
        lhs = self._binary(level + 1)
        while self.peek().kind == "OP" and self.peek().text in _PRECEDENCE[level]:
            op = self.nxt().text
            rhs = self._binary(level + 1)
            lhs = cast.Binary(op, lhs, rhs)
        return lhs

    def _unary(self):
        # depth guard: _unary is a recursive-cycle entry (unary `+`/`-`/`*`/`&`/`++` chains, and
        # _unary->_postfix->_primary->`(`->_comma re-entry). Bump/check once per level, then delegate.
        with self._descend():
            return self._unary_inner()

    def _unary_inner(self):
        if self.at("IDENT", "__real__") or self.at(
            "IDENT", "__imag__"
        ):  # GNU complex part extraction
            op = self.nxt().text
            return cast.Unary(op, self._unary())
        if self.at("OP", "&&"):  # `&&label` -- a label's address as a value (GNU)
            self.nxt()
            return cast.LabelAddr(self.eat("IDENT").text)
        if self.peek().kind == "OP" and self.peek().text in (
            "++",
            "--",
        ):  # PREFIX ++a / --a -> yields the NEW value
            op = self.nxt().text[0]
            return cast.IncDec(op, self._unary(), prefix=True)
        # `+` included: it promotes its operand (C11 6.5.3.3p2), which the parser had dropped -- so `sizeof(+c)`
        # was `sizeof(c)` and `_Generic(+c, ...)` chose by `c`'s type, on both rails (CF-UNARY)
        if self.peek().kind == "OP" and self.peek().text in ("+", "-", "~", "!", "*", "&"):
            op = self.nxt().text
            return cast.Unary(op, self._unary())
        if self._is_cast():  # (type)operand — a cast binds at the unary level
            self.eat("PUNCT", "(")
            tref = self._fp_type_name(self._type_spec())
            ptr, pq = (
                self._stars()
            )  # `(uint32_t *)p` — a pointer cast; `(char *const *)p` (CF-QUALS)
            # `(T (*)[N])p`: a cast to a pointer to a row (CSUB-2f)
            if not ptr and self._row_ptr_type_name_at():
                return cast.Cast(self._row_ptr_type_name(tref), self._unary())
            dims = []
            while self.at("PUNCT", "["):  # `(int[N]){...}` / `(int[]){...}` — an array type-name
                self.nxt()
                dims.append(0 if self.at("PUNCT", "]") else self._const_dim())
                self.eat("PUNCT", "]")
            self.eat("PUNCT", ")")
            if ptr and tref.array:  # a pointer to a typedef'd array: no TypeRef spelling
                raise CParseError(
                    "a pointer to a typedef'd array is not supported", pos=self.peek().pos
                )
            # the type-name keeps a typedef's pointer and array shape (`(ip)v` of `typedef T *ip`, a
            # `(row_t){...}` literal of `typedef T row_t[N]`), which rebuilding it from its base dropped -- and a
            # function pointer's return and parameters (`(op_t)f`, CF-RTFP), which rebuilding it dropped too
            tref = dataclasses.replace(
                tref,
                ptr=tref.ptr + ptr,
                array=tuple(dims) + tuple(tref.array),
                ptr_quals=_join_levels(tref, ptr, pq),
            )
            literal = self.at("PUNCT", "{")
            # a cast names no array type (C11 6.5.4p2), and no rail models an `_Atomic` object a compound literal
            # would make (CF-RTFP)
            if tref.array and not literal:
                raise CParseError(CAST_ARRAY, pos=self.peek().pos)
            if literal and "_Atomic" in tref.quals and not tref.ptr:
                raise CParseError(ATOMIC_LITERAL, pos=self.peek().pos)
            if literal:  # `(type){ init }` — a C99 compound literal, not a cast
                # supported in rvalue position (`f((struct P){...})`, `x = (struct P){...}`), under `&`
                # (`&(int){v}`), and now with direct postfix on the literal (`(struct P){...}.field`,
                # including nested `.a.b` -- the literal is an lvalue, so it reads like any struct base).
                return self._postfix_tail(cast.CompoundLiteral(tref, self._init_value()))
            return cast.Cast(tref, self._unary())
        return self._postfix()

    def _is_cast(self) -> bool:
        """At `(`, decide whether it opens a cast `(type-name)` rather than a parenthesized expr."""
        if not self.at("PUNCT", "("):
            return False
        nxt = self.peek(1)
        if nxt.kind != "IDENT":
            return False
        w = nxt.text
        return (
            w in _TYPE_KW
            or w in _TYPEOF_KW
            or w
            in (
                "struct",
                "union",
                "enum",
                "const",
                "volatile",
                "_Atomic",
                "_Alignas",  # read as a type name, whose specifiers refuse it (ALIGN_PLACE; CSUB-2)
                "alignas",
            )  # `(_Atomic T *)p` (CF-RTFP)
            or is_scalar_name(w)
            or self._typedef_visible(w)
        )

    def _postfix(self):
        return self._postfix_tail(self._primary())

    def _postfix_tail(self, node):
        """Apply the postfix operators (`[i]`, `.f`, `->f`, `(args)`) to an already-parsed base — shared
        by `_postfix` (after a primary) and `_unary` (a compound literal, so `(struct P){...}.f` works).
        A parenthesized dereference folds into the chain (CF-PAREN): `(*X)[i]` is `X[0][i]` (C11 6.5.2.1p2)
        and `(*X).f` is `X->f` (6.5.2.3p4) -- the row a row pointer addresses is indexed where it lies (not
        loaded as a scalar), a struct member through the pointer (not a load of the whole struct) -- the
        spelling the twin rewrites the tokens to before it parses."""
        while True:
            if self.at("PUNCT", "["):
                self.nxt()
                idx = self._expr()
                self.eat("PUNCT", "]")
                if isinstance(node, cast.Unary) and node.op == "*":
                    node = cast.Index(node.operand, cast.IntLit(0))
                node = cast.Index(node, idx)
            elif self.at("PUNCT", "."):
                self.nxt()
                field = self.eat("IDENT").text
                if isinstance(node, cast.Unary) and node.op == "*":
                    node = cast.Member(node.operand, field, arrow=True)
                else:
                    node = cast.Member(node, field, arrow=False)
            elif self.at("OP", "->"):
                self.nxt()
                field = self.eat("IDENT").text
                if isinstance(node, cast.Unary) and node.op == "&" and _name_rooted(node.operand):
                    # `(&v)->m` is `v.m` (C11 6.5.2.3p4, 6.5.3.2p3), as a macro writes it over an object
                    # (`bcir_kplan.c`'s `MS_OP(&v, i)`): the object's own member, the spelling the twin's CF-PAREN
                    # pass rewrites the tokens to, of a name-rooted operand alike (CSUB-2e)
                    node = cast.Member(node.operand, field, arrow=False)
                elif (
                    isinstance(node, cast.Unary)
                    and node.op == "&"
                    and isinstance(node.operand, cast.Unary)
                    and node.operand.op == "*"
                    and _name_rooted(node.operand.operand)
                ):
                    # `(&*p)->m` is `p->m`: `&*E` is `E` (6.5.3.2p3), as the twin's CF-PAREN pass reads it
                    node = cast.Member(node.operand.operand, field, arrow=True)
                else:
                    node = cast.Member(node, field, arrow=True)
            elif (
                self.at("PUNCT", "(") and isinstance(node, cast.Name) and node.ident == "va_arg"
            ):  # va_arg(ap, T) -- 2nd operand is a type-name
                self.nxt()
                ap = self._expr()
                self.eat("PUNCT", ",")
                tref = self._type_spec()
                ptr, pq = self._stars()
                tref = cast.TypeRef(
                    base=tref.base,
                    ptr=ptr,
                    aggregate=tref.aggregate,
                    quals=tref.quals,
                    ptr_quals=pq,
                )
                self.eat("PUNCT", ")")
                node = cast.VaArg(ap, tref)
            elif self.at("PUNCT", "("):
                self.nxt()
                args = []
                if not self.at("PUNCT", ")"):
                    while True:
                        args.append(self._expr())
                        if self.at("PUNCT", ","):
                            self.nxt()
                            continue
                        break
                self.eat("PUNCT", ")")
                if isinstance(node, cast.Name):
                    node = cast.CallExpr(node.ident, tuple(args))
                elif isinstance(node, cast.Member):  # o->fnptr(args): dispatch table
                    node = cast.CallMember(node, tuple(args))
                else:  # `(*fp)(x)`, `ops[i](x)`: a call through the expression's value (CF-FPTAB)
                    node = cast.CallPtr(node, tuple(args))
            elif self.peek().kind == "OP" and self.peek().text in (
                "++",
                "--",
            ):  # POSTFIX a++ / a-- -> OLD value
                op = self.nxt().text[0]
                node = cast.IncDec(op, node, prefix=False)
            else:
                break
        return node

    def _sizeof(self):
        """`sizeof ( type-name )` or `sizeof unary-expr` -> a SizeOf node folded to a constant in
        lowering (the type model -- incl. struct/union layout -- is only known there)."""
        self.eat("IDENT", "sizeof")
        if self.at("PUNCT", "("):
            save = self.i
            self.nxt()
            if self._is_decl_start() and not self._literal_follows():  # sizeof ( type-name )
                # -- not `sizeof (T[N]){...}`, a compound literal's unary-expression form (CF-RTFP)
                tref = self._abstract_type_name()
                self.eat("PUNCT", ")")
                return cast.SizeOf(type=tref)
            self.i = save  # not a type -> `sizeof ( expr )`
        return cast.SizeOf(expr=self._unary())  # sizeof expr / sizeof (expr)

    def _offsetof(self):
        """`__builtin_offsetof ( type-name , member-designator )`, the cursor on the keyword -- <stddef.h>'s `offsetof`
        (C11 7.19p3): the byte offset of the designated member, a `size_t` integer constant laid out on the target from
        the unit's aggregates laid out so far (`_layouts`). The designator is a member name, then any run of `.name`
        and `[constant]`; one of a type no struct or union (`OFFSETOF_NOT_AGG`), naming a member the aggregate lacks
        or stepping into one no aggregate or array (`OFFSETOF_DESIGNATOR`), of a bit-field (`OFFSETOF_BITFIELD`, 7.19p3)
        at a negative subscript, or into an incomplete aggregate (`OFFSETOF_INCOMPLETE`) is refused. The twin's
        `offsetof_value` (CSUB-1)."""
        self.nxt()
        self.eat("PUNCT", "(")
        tref = self._abstract_type_name()
        self.eat("PUNCT", ",")
        if tref.ptr or tref.array or tref.aggregate not in ("struct", "union"):
            raise CParseError(OFFSETOF_NOT_AGG, pos=self.peek().pos)
        layouts = self._layouts()
        agg = layouts.get(tref.base)
        if agg is None or agg.incomplete:
            raise CParseError(OFFSETOF_INCOMPLETE, pos=self.peek().pos)
        cur, off, member = agg, 0, True  # `member`: the next designator is a name
        while True:
            if member:
                tk = self.eat("IDENT")
                if not cur.is_aggregate:
                    raise CParseError(OFFSETOF_DESIGNATOR, pos=tk.pos)
                done = cur
                if cur.incomplete and cur.name in layouts:
                    done = layouts[cur.name]
                try:
                    ftype, foff, _bo, bw = done.field(tk.text)
                except KeyError:
                    raise CParseError(OFFSETOF_DESIGNATOR, pos=tk.pos) from None
                if bw:
                    raise CParseError(OFFSETOF_BITFIELD, pos=tk.pos)
                cur, off = (
                    (layouts.get(ftype.name, ftype) if ftype.is_aggregate else ftype),
                    off + foff,
                )
            if self.at("PUNCT", "."):
                self.nxt()
                member = True
                continue
            if self.at("PUNCT", "["):
                self.nxt()
                at = self.peek().pos
                k = self._const_int()
                self.eat("PUNCT", "]")
                if cur.kind != "array" or k < 0:
                    raise CParseError(OFFSETOF_DESIGNATOR, pos=at)
                elem = cur.of
                if elem.is_aggregate:
                    elem = layouts.get(elem.name, elem)
                cur, off, member = elem, off + k * elem.size, False
                continue
            break
        self.eat("PUNCT", ")")
        return cast.IntLit(off, "size_t")

    def _float_builtin(self):
        """`__builtin_nanf("")`, `__builtin_inff()`, `__builtin_huge_valf()` and their `double` and `long double` forms,
        the cursor on the name: the floating constant <math.h>'s `NAN`, `INFINITY` and `HUGE_VAL*` spell (`stdheaders`),
        kept as its spelling (`cast.FloatLit`), as a floating literal is, for the backend to read (CSUB-1)."""
        name = self.nxt().text
        self.eat("PUNCT", "(")
        arg = ""
        if name.startswith("__builtin_nan"):
            tk = self.peek()
            if tk.kind != "STRING" or tk.text != '""':
                raise CParseError(f"{name} takes the empty string literal", pos=tk.pos)
            self.nxt()
            arg = '""'
        self.eat("PUNCT", ")")
        return cast.FloatLit(f"{name}({arg})")

    def _literal_follows(self) -> bool:
        """Whether the parenthesized type name starting at the cursor (past its `(`) is a compound literal's: a `{`
        follows its `)` (CF-RTFP; the twin's `literal_close`). Nothing is consumed."""
        k, depth = 0, 0
        while self.peek(k).kind != "EOF":
            t = self.peek(k)
            if t.kind == "PUNCT" and t.text in ("(", "["):
                depth += 1
            elif t.kind == "PUNCT" and t.text in (")", "]"):
                if not depth:
                    break
                depth -= 1
            k += 1
        nxt = self.peek(k + 1)
        return self.peek(k).text == ")" and nxt.kind == "PUNCT" and nxt.text == "{"

    def _fp_type_name(self, tref: cast.TypeRef) -> cast.TypeRef:
        """The rest of a type name whose specifier is `tref`, where it is a function pointer -- `(R (*)(P))f`,
        `(R (**)(P))p`, `(T *(*)(P))f`, `sizeof(R (*)(P))`: its abstract declarator, read as a parameter's is
        (CF-RTFP; the twin's `p_cast_type`) -- else `tref` as it was. A type name declares no identifier (C11
        6.7.7p1)."""
        if not self._is_funcptr_declarator(True, at=self._skip_stars(0)):
            return tref
        tref, name = self._declarator_or_funcptr(tref, abstract=True)
        if name:
            raise CParseError(TYPE_NAME_NAMED, pos=self.peek().pos)
        return tref

    def _abstract_type_name(self) -> cast.TypeRef:
        """A type-name as `sizeof ( ... )` and `_Alignof ( ... )` take it (C11 6.7.7): the specifier, then
        any `*`s, then any array dimensions `[N]` (integer constant expressions). The specifier's own
        TypeRef is kept whole -- a typedef's array dimensions, a `_BitInt(N)` width, a `typeof` operand --
        where rebuilding it from its base and qualifiers alone had dropped them (`sizeof(row_t)` of
        `typedef uint16_t row_t[6]` was 2, not 12). A pointer to an array type (`T (*)[N]`, or `*` after
        an array typedef) has no TypeRef spelling and is refused (CF-SIZEOF)."""
        tref = self._fp_type_name(self._type_spec())  # `sizeof(uint32_t (*)(uint32_t))` (CF-RTFP)
        ptr, pq = self._stars()  # `sizeof(uint32_t *)` etc.
        dims = []
        while self.at("PUNCT", "["):  # `sizeof(uint32_t[10])`: an array of what precedes
            self.nxt()
            dims.append(self._const_eval(self._assign()))
            self.eat("PUNCT", "]")
        if ptr and tref.array:
            raise CParseError(
                "a pointer to an array type-name is not supported", pos=self.peek().pos
            )
        return dataclasses.replace(
            tref,
            ptr=tref.ptr + ptr,
            array=tuple(dims) + tuple(tref.array),
            ptr_quals=_join_levels(tref, ptr, pq),
        )

    def _alignof(self):
        """`_Alignof ( type-name )` / `alignof(...)` -> a constant: the type's alignment (folded in
        lowering from the shared layout model; unlike sizeof, only the type-name form is valid C)."""
        self.nxt()  # _Alignof / alignof
        self.eat("PUNCT", "(")
        tref = self._abstract_type_name()
        self.eat("PUNCT", ")")
        return cast.AlignOf(tref)

    def _generic(self):
        """`_Generic ( assignment-expr , (type-name : assignment-expr | default : assignment-expr)+ )`
        (C11 §6.5.1.1) -- a type-name label / `default` per association; lowering selects on the
        controlling expression's static type and evaluates only the chosen association's expression."""
        self.nxt()  # _Generic
        self.eat("PUNCT", "(")
        controlling = self._expr()  # the controlling expression (unevaluated)
        self.eat("PUNCT", ",")
        assocs = []
        while True:
            if self.at("IDENT", "default"):
                self.nxt()
                tref = None
            else:
                at = self.peek().pos
                tref = self._type_spec()
                ptr, pq = self._stars()  # a pointer type-name label, e.g. `int *`
                # a qualified one -- `const char *`, `char *const *`, `const int` -- neither rail tells from
                # the unqualified one, the controlling expression's type carrying no qualifier (CF-QUALS)
                if tref.quals or pq or tref.ptr_quals:
                    raise CParseError(GENERIC_QUALIFIED, pos=at)
                tref = cast.TypeRef(
                    base=tref.base, ptr=ptr, aggregate=tref.aggregate, quals=tref.quals
                )
            self.eat("PUNCT", ":")
            assocs.append((tref, self._expr()))
            if self.at("PUNCT", ","):
                self.nxt()
                continue
            break
        self.eat("PUNCT", ")")
        return cast.Generic(controlling, tuple(assocs))

    def _primary(self):
        if self.at("INT"):
            tk = self.nxt()  # type from the suffix + magnitude (§6.4.4.1), with the target's `long`
            return cast.IntLit(
                parse_int_literal(tk.text, tk.pos), int_literal_type(tk.text, self.abi.long_size)
            )
        if self.at("CHAR"):  # a character constant: its value, typed by its prefix (CF-CONSTEXPR2)
            return cast.IntLit(*char_constant(self.nxt().text, self.abi))
        # a floating-point literal (1.5 / 3.14f), its spelling without C23 separators: what its claim names and
        # the emit writes, which C11 reads as `1` and an open `'` (CF-DIGITSEP; the twin's `flt_spelling`)
        if self.at("FLOAT"):
            tk = self.nxt()
            # a `_Float16` constant where the target has none (CSUB-6d), as Clang refuses it
            if tk.text[-3:] in ("f16", "F16") and not self.abi.float16:
                raise CParseError(
                    f"invalid suffix '{tk.text[-3:]}' on floating constant", pos=tk.pos
                )
            return cast.FloatLit(tk.text.replace("'", ""))
        if self.at("STRING"):
            text = self.nxt().text
            while self.at("STRING"):  # adjacent literals concatenate (phase 6),
                text += " " + self.nxt().text  # kept adjacent so escapes don't merge
            return cast.StringLit(text)
        if self.at("IDENT"):
            w = self.peek().text
            k = self._enumerator(w)
            if k is not None:  # an enumerator in scope -> its integer literal
                self.nxt()
                return cast.IntLit(k)
            if w == "sizeof":
                return self._sizeof()
            if w in ("_Alignof", "alignof"):
                return self._alignof()
            if w == "_Generic":
                return self._generic()
            if w in ("true", "false"):  # C23's predefined constants: a `bool` (6.4.4.6)
                self.nxt()
                return cast.IntLit(int(w == "true"), "bool")
            if w == "__builtin_offsetof" and self.peek(1).text == "(":
                return self._offsetof()
            if w in _FLOAT_BUILTINS and self.peek(1).text == "(":
                return self._float_builtin()
            if w in KEYWORDS and w != "sizeof":
                raise CParseError(f"unexpected keyword {w!r} in expression", pos=self.peek().pos)
            tk = self.nxt()
            return cast.Name(tk.text, pos=tk.pos)
        if self.at("PUNCT", "("):
            if self.peek(1).text == "{":  # `({ ... })` -- a GCC statement expression
                self.nxt()
                stmts = self._block()
                self.eat("PUNCT", ")")
                return cast.StmtExpr(stmts)
            self.nxt()
            e = self._comma()  # a full expression: the comma OPERATOR is allowed here
            self.eat("PUNCT", ")")
            return e
        tk = self.peek()
        raise CParseError(f"unexpected {tk.kind} {tk.text!r}", pos=tk.pos)


def parse_unit(src: str, abi=None) -> cast.Unit:
    """Parse one C translation unit (the L1–L4 subset) into the `cast` AST, raising on the first
    error (the compile path needs a well-formed AST). `abi`: the target the unit is lowered for (the
    host's by default) -- its integer constants and the constant expressions folded at parse take its
    data model."""
    toks = tokenize(src)
    return _Parser(toks, set(), abi).parse_unit()


def parse_with_recovery(src: str, abi=None) -> tuple[cast.Unit, list]:
    """Parse with panic-mode recovery, returning the (partial) AST and *every* parse diagnostic the
    run found -- the diagnostics entry uses this so one invocation reports several errors. A CLexError
    still propagates (lexer recovery is a separate concern)."""
    p = _Parser(tokenize(src), set(), abi)
    p.recover = True
    unit = p.parse_unit()
    return unit, p.diags

"""The reference scanner (GEN-3..GEN-5): longest match over the minimal DFA, resumable, with modes.

`LexTables` is the one derivation of the lexer's tables from a grammar; this module's `Scanner`
runs them in Python and `bcir.gen.cemit` writes the same tables into C, so the two rails execute
one artifact and differ only in the language that walks it.

The scanner is *streaming*: the caller owns the input and lends it as a window -- the octets of
the stream from absolute offset ``base`` -- and the scanner keeps only offsets and the automaton's
state between calls. A token that a window boundary splits is finished on the next call without
rereading what was already consumed; the caller may drop every octet before `Scanner.retain_from`.
Batch scanning is the one-window case, and GL11 says the two agree: the token stream is a function
of the input alone, never of how it was split (bcir/tests/test_gen_lexer.py holds every split
of a corpus; test_gen_c.py holds the C twin to the same).

Semantics (docs/languages/BCIR_GRAMMAR_LANGREF.md §4):

* Longest match; a tie of equal length goes to the earlier-declared rule.
* The scan reads at most ``limits.token_bytes`` octets from a token's start: a longer candidate is
  ``LIMIT`` -- never a shorter token, which would be a different tokenization (GL16 bounds the
  work; it never changes the answer).
* No rule matches at a token start: ``SYNTAX`` at the token's start, unless the automaton died on
  an octet outside the encoding profile, which is ``ENCODING`` at that octet.
* A ``skip`` token is consumed and not returned; its mode action still applies.
* ``push(M)`` saves the current mode and enters M (``LIMIT`` past ``limits.mode_depth``); ``pop``
  restores the saved mode (``SYNTAX`` with nothing saved); ``mode(M)`` replaces the current mode.
* Input ends in INITIAL with nothing saved, or the stream is ``SYNTAX`` at its end.
* A terminal status (anything but OK and NEED_INPUT) is sticky.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass

from . import automata, gir

#: Mode-action opcodes, shared with the C tables.
OP_NONE, OP_PUSH, OP_POP, OP_MODE = 0, 1, 2, 3


class Status(enum.IntEnum):
    """The generated parser ABI's status model (docs/languages/BCIR_GRAMMAR_ABI.md §3)."""

    OK = 0
    NEED_INPUT = 1
    COMPLETE = 2
    SYNTAX = 3
    ENCODING = 4
    LIMIT = 5
    AMBIGUOUS = 6
    STALE = 7
    INTERNAL = 8


@dataclass(frozen=True)
class Token:
    kind: int
    begin: int
    length: int


@dataclass(frozen=True)
class LexTables:
    grammar: str
    digest: str
    names: tuple  # token name by kind; [0] is "$end"
    modes: tuple
    classes: tuple  # 256 class ids
    class_count: int
    trans: tuple  # [state][class]
    accept: tuple  # [state] -> kind
    starts: tuple  # [mode] -> state
    skip: tuple  # [kind] -> bool
    op: tuple  # [kind] -> OP_*
    arg: tuple  # [kind] -> mode index
    foreign: int  # mask of octets outside the profile
    limits: dict
    backup: tuple  # per mode: int or None

    @classmethod
    def build(cls, g: gir.Grammar, auto: automata.Automaton | None = None) -> LexTables:
        auto = auto or automata.compile_lexer(g)
        modes = {m: i for i, m in enumerate(g.modes)}
        op = [OP_NONE]
        arg = [0]
        for t in g.tokens:
            if not t.action:
                op.append(OP_NONE)
                arg.append(0)
            elif t.action[0] == "pop":
                op.append(OP_POP)
                arg.append(0)
            else:
                op.append(OP_PUSH if t.action[0] == "push" else OP_MODE)
                arg.append(modes[t.action[1]])
        return cls(
            grammar=g.name,
            digest=g.digest,
            names=(gir.EOF_NAME,) + tuple(t.name for t in g.tokens),
            modes=g.modes,
            classes=auto.partition.classes,
            class_count=auto.partition.count,
            trans=auto.trans,
            accept=auto.accept,
            starts=auto.starts,
            skip=(False,) + tuple(t.skip for t in g.tokens),
            op=tuple(op),
            arg=tuple(arg),
            foreign=((1 << 256) - 1) & ~g.alphabet,
            limits=dict(g.limits),
            backup=auto.backup,
        )


class Scanner:
    """One lexer instance over one input stream (one ``generation``)."""

    def __init__(self, tables: LexTables, generation: int = 0):
        self.t = tables
        self.generation = generation
        self.state = 0  # automaton state of the token in progress; 0: none in progress
        self.mode = 0
        self.cursor = 0  # absolute offset of the next octet to read
        self.token_begin = 0
        self.last_accept = 0  # end of the longest accepted prefix (valid when last_rule)
        self.last_rule = 0
        self.stack: list[int] = []
        self.emitted = 0
        self.status = Status.OK
        self.error_offset = 0

    @property
    def retain_from(self) -> int:
        """Every octet before this absolute offset may be discarded by the caller."""
        return self.token_begin if self.state else self.cursor

    def _fail(self, status: Status, offset: int) -> tuple[Status, None]:
        self.status = status
        self.error_offset = offset
        return status, None

    def next(
        self, window: bytes, base: int = 0, at_end: bool = True, generation: int | None = None
    ):
        """The next token: ``(Status.OK, Token)``, or ``(status, None)``."""
        if self.status not in (Status.OK, Status.NEED_INPUT):
            return self.status, None
        t = self.t
        limits = t.limits
        if (self.generation if generation is None else generation) != self.generation:
            return self._fail(Status.STALE, self.cursor)
        end = base + len(window)
        if base > self.retain_from or end < self.cursor:
            return self._fail(Status.STALE, self.cursor)
        while True:
            if self.state == 0:
                if self.cursor == end:
                    if not at_end:
                        self.status = Status.NEED_INPUT
                        return Status.NEED_INPUT, None
                    if self.stack or self.mode != 0:
                        return self._fail(Status.SYNTAX, self.cursor)
                    self.status = Status.COMPLETE
                    return Status.COMPLETE, None
                self.token_begin = self.cursor
                self.state = t.starts[self.mode]
                self.last_rule = 0
            dead_octet = -1
            while self.cursor < end:
                if self.cursor >= limits["input_bytes"]:
                    return self._fail(Status.LIMIT, self.cursor)
                if self.cursor - self.token_begin >= limits["token_bytes"]:
                    return self._fail(Status.LIMIT, self.token_begin)
                octet = window[self.cursor - base]
                nxt = t.trans[self.state][t.classes[octet]]
                if nxt == automata.DEAD:
                    dead_octet = octet
                    break
                self.state = nxt
                self.cursor += 1
                if t.accept[nxt]:
                    self.last_rule = t.accept[nxt]
                    self.last_accept = self.cursor
            else:
                if not at_end:
                    self.status = Status.NEED_INPUT
                    return Status.NEED_INPUT, None
            # the automaton died (or the input ended): settle on the longest accept
            if self.last_rule == 0:
                if dead_octet >= 0 and t.foreign >> dead_octet & 1:
                    return self._fail(Status.ENCODING, self.cursor)
                return self._fail(Status.SYNTAX, self.token_begin)
            kind = self.last_rule
            token = Token(kind, self.token_begin, self.last_accept - self.token_begin)
            self.cursor = self.last_accept
            self.state = 0
            op = t.op[kind]
            if op == OP_PUSH:
                if len(self.stack) >= limits["mode_depth"]:
                    return self._fail(Status.LIMIT, token.begin)
                self.stack.append(self.mode)
                self.mode = t.arg[kind]
            elif op == OP_POP:
                if not self.stack:
                    return self._fail(Status.SYNTAX, token.begin)
                self.mode = self.stack.pop()
            elif op == OP_MODE:
                self.mode = t.arg[kind]
            if t.skip[kind]:
                continue
            if self.emitted >= limits["tokens"]:
                return self._fail(Status.LIMIT, token.begin)
            self.emitted += 1
            self.status = Status.OK
            return Status.OK, token


def tokenize(tables: LexTables, data: bytes) -> tuple[list[Token], Status, int]:
    """Batch mode: every token of ``data``, the final status and its offset (0 on COMPLETE)."""
    s = Scanner(tables)
    out: list[Token] = []
    while True:
        status, tok = s.next(data, 0, True)
        if status != Status.OK:
            return out, status, s.error_offset
        out.append(tok)


def tokenize_chunked(tables: LexTables, data: bytes, sizes) -> tuple[list[Token], Status, int]:
    """Streaming mode over a split of ``data``: the window holds only what the scanner says it
    must retain plus the next chunk, so this also proves the retention contract."""
    s = Scanner(tables)
    out: list[Token] = []
    sizes = list(sizes) or [len(data) or 1]
    fed = 0
    i = 0
    while True:
        base = s.retain_from
        at_end = fed >= len(data)
        status, tok = s.next(data[base:fed], base, at_end)
        if status == Status.OK:
            out.append(tok)
            continue
        if status == Status.NEED_INPUT:
            fed = min(len(data), fed + max(1, sizes[i % len(sizes)]))
            i += 1
            continue
        return out, status, s.error_offset

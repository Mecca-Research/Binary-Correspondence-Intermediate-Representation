# BCIR grammar ABI: the generated C's runtime and artifact contract

> **Status: version 1, landed 2026-12-05 with BCIR-GEN's first milestone.** This document is the
> contract between a unit `bcir.gen.cemit` emits and the code that calls it. The status values and
> the three shared types of §3 and §4 are **frozen**: each generated header defines them under one
> guard (`BCIR_GEN_ABI_V1`), and every unit from any grammar agrees on them byte for byte. New
> capability lands append-only, as a version 2 beside them (§8). The language the tables come from
> is [`BCIR_GRAMMAR_LANGREF.md`](BCIR_GRAMMAR_LANGREF.md); the order of work is
> [`BCIR_GENERATOR_ROADMAP.md`](BCIR_GENERATOR_ROADMAP.md).

## 1. The artifact

`bcir-gen emit-c GRAMMAR --out DIR [--prefix P] [--dispatch table|switch] [--driver]` writes:

| File | What | Ships |
|---|---|---|
| `P.h` | the ABI types, the grammar's constants and enumerations, the state structs and the entry points | yes |
| `P.c` | the tables and the code that walks them | yes |
| `P_driver.c` (`--driver`) | the hosted harness the differential gate runs (§7) | no: a test fixture |

The prefix `P` is `[a-z_][a-z0-9_]*`, at most 32 characters; by default it is the grammar's name in
lower case. Every grammar-specific identifier starts with `P_` or its upper-case form, and the
shared ABI types are defined once under their guard, so units from several grammars link into one
program.

**Freestanding.** The unit includes only `<stddef.h>` and `<stdint.h>`, calls no library function,
allocates nothing and holds **no global mutable state**: every file-scope object is `static const`
(`test_every_file_scope_object_is_static_const`). The gate compiles it as C11 and as C2x with
`-ffreestanding -fno-pic -Wall -Wextra -Wpedantic -Werror -Wconversion -Wsign-conversion` and the
further warnings the test's `_STRICT` lists, at `-O2` and at `-O0`, on each compiler the host has.
It checks that the object's only undefined symbols are the four a freestanding environment must
provide to GCC and Clang (`memcpy`, `memmove`, `memset`, `memcmp`, which a compiler may call for a
struct copy), and that it defines no writable data symbol (`test_the_emitted_c_is_strict_c11_and_c23_and_freestanding`). It runs as code in a
driver or a kernel with no runtime beneath it.

**Deterministic and content-addressed.** The same grammar, prefix and dispatch give the same bytes.
The header's banner carries the grammar's digest (`LANGREF` §8), the automaton's size, the dispatch,
the backup bound of each mode and the parsing strategy. `cemit.artifact_digest` is a `sha256:`
over the emitted files, and `bcir-gen emit-c` prints it
(`test_emission_is_deterministic_and_content_addressed`). An artifact is regenerated, never edited.

## 2. Ownership

The caller owns everything with a lifetime:

- the **input**, lent one window at a time (§5.2);
- the **scanner state** `P_lexer`, one per stream, a fixed-size struct whose mode stack is sized by
  the grammar's `mode_depth`;
- the **parser state** `P_parser`, a fixed-size struct whose stack is sized by `stack_depth`;
- the **node arena**, an array of `bcir_node_v1` the parser fills (§6.2).

The generated code keeps no pointer into the input beyond a call. It keeps the arena pointer it was
given at `P_parser_init`, and the caller keeps that arena alive for as long as it reads the tree.
Nothing is freed, because nothing is allocated. This is the repository's freestanding memory class
([`C_MEMORY_DISCIPLINE.md`](C_MEMORY_DISCIPLINE.md)).

## 3. The status model

```c
typedef enum {
    BCIR_PARSE_OK = 0,
    BCIR_PARSE_NEED_INPUT = 1,
    BCIR_PARSE_COMPLETE = 2,
    BCIR_PARSE_SYNTAX = 3,
    BCIR_PARSE_ENCODING = 4,
    BCIR_PARSE_LIMIT = 5,
    BCIR_PARSE_AMBIGUOUS = 6,
    BCIR_PARSE_STALE = 7,
    BCIR_PARSE_INTERNAL = 8
} bcir_parse_status;
```

The numbering is frozen, and the Python rail's `bcir.gen.lexer.Status` carries the same values
(`test_the_status_numbering_is_the_abi`).

| Status | Scanner (`P_lex_next`) | Parser (`P_parse_push`) | Terminal |
|---|---|---|---|
| `OK` | a token was written to `*out` | the token was consumed | no |
| `NEED_INPUT` | the window ended before the token was decided; lend a longer one, or end the stream | — | no |
| `COMPLETE` | the stream ended cleanly (`LANGREF` §4.2) | the input was accepted; `p->result` is the tree | yes |
| `SYNTAX` | no rule matches at the token's start, or the stream ended inside a mode, or a `pop` had nothing to restore | the token cannot follow; `error_offset` is its start | yes |
| `ENCODING` | an octet outside the grammar's profile; `error_offset` is that octet | — | yes |
| `LIMIT` | `token_bytes`, `input_bytes`, `tokens` or `mode_depth` would be exceeded | `stack_depth` or the arena would be exceeded | yes |
| `AMBIGUOUS` | reserved: never returned by version 1 | reserved: never returned by version 1 | yes |
| `STALE` | a generation mismatch, or a window that breaks §5.2's contract | — | yes |
| `INTERNAL` | a NULL argument | a NULL argument, or a table entry the generator never writes | yes |

**Terminal statuses are sticky.** Each state struct records its status. Once it is terminal, every
later call returns the same status, and `error_offset` keeps the offset of the first failure.

**`LIMIT` is never `SYNTAX`.** Running out of a budget says nothing about whether the input is
grammatical, so the two are always distinct
(`test_budgets_are_limit_never_syntax`, `test_c_and_python_agree_on_every_budget`).

**`AMBIGUOUS` is reserved.** Version 1 generates only deterministic tables. An unresolved conflict
is refused when the grammar is compiled (GL5), so no generated parser meets one at run time. The
value is kept for the adaptive and generalized strategies of GEN-16.

**`INTERNAL` is a broken invariant, never a verdict on the input.** The parser checks every `GOTO`
entry it reads. A corrupted table yields `INTERNAL`, not a wrong tree
(`test_a_corrupted_goto_is_internal_not_a_wrong_tree`).

## 4. The shared types

### 4.1 `bcir_token_v1`

```c
typedef struct {
    uint32_t kind;   /* token kind; 0 is end of input */
    uint32_t flags;  /* reserved, 0 */
    uint64_t begin;  /* absolute stream offset */
    uint64_t length;
} bcir_token_v1;
```

`kind` is the token's registry identity: 1..n in declaration order, enumerated in the header as
`P_TOK_NAME`. Kind 0, `P_TOK_EOF`, is end of input. Offsets are absolute in the stream, not
relative to a window. A token never carries a pointer: its text is `[begin, begin + length)` of the
caller's input, so a caller that has discarded those octets can still report where the token was.

### 4.2 `bcir_window_v1`

```c
typedef struct {
    const uint8_t *data;
    uint64_t base;
    size_t length;
    uint32_t generation; /* must equal the scanner's */
    uint32_t at_end;     /* nonzero: the stream ends at base + length */
} bcir_window_v1;
```

The window lends the scanner the stream's octets `[base, base + length)` for one call. `data` may be
NULL only when `length` is 0; otherwise the call is `INTERNAL`.

### 4.3 `bcir_node_v1`

```c
typedef struct {
    uint32_t kind;
    uint32_t tag;      /* BCIR_NODE_TREE, BCIR_NODE_TOKEN or BCIR_NODE_SPAN */
    uint64_t begin;
    uint64_t length;
    uint32_t first;
    uint32_t last;
    uint32_t next;
    uint32_t reserved;
} bcir_node_v1;
```

| `tag` | `kind` | `begin`, `length` | `first`, `last` | `next` |
|---|---|---|---|---|
| `BCIR_NODE_TREE` (0) | the node kind (`P_NODE_Kind`) | 0, **the child count** | the first and last child | the next sibling |
| `BCIR_NODE_TOKEN` (1) | the token kind | the token's range | 0 | the next sibling |
| `BCIR_NODE_SPAN` (2) | the token kind | the token's range | 0 | the next sibling |

`first`, `last`, `next` and the parser's `result` are **record index + 1**, and 0 means none, so a
zero-filled record is a valid empty one. The records form a forest of singly linked child lists in
the caller's array, and walking one needs no allocation.

### 4.4 Since the blueprint's sketch

The blueprint sketched `bcir_token_v1` and a `bcir_lexer_state_v1`. The token landed as sketched.
The scanner state became a per-grammar struct, `P_lexer`, because its mode stack is sized by the
grammar's `mode_depth`. It keeps the sketch's fields (`state`, `mode`, `cursor`, `token_begin`,
`last_accept`, `last_rule`, `generation`) and adds four: `depth`, `status`, `emitted` and
`error_offset`. Three things the sketch named are not yet defined, and each is a later,
append-only version: tagged-capture registers (GEN-6), partial UTF-8 state (with the Unicode
profiles, UC-n), and incremental reparse state (GEN-17).

## 5. The scanner

```c
void P_lexer_init(P_lexer *lx, uint32_t generation);
uint64_t P_lexer_retain_from(const P_lexer *lx);
bcir_parse_status P_lex_next(P_lexer *lx, const bcir_window_v1 *w, bcir_token_v1 *out);
const char *P_token_name(uint32_t kind);
```

### 5.1 Semantics

`P_lex_next` implements `LANGREF` §4: longest match, then declaration order; skip tokens consumed
silently; mode actions; the four budgets; `ENCODING` at the foreign octet. The tables are those the
Python reference runs (`bcir.gen.lexer.LexTables`). The C rail is a second walker of one artifact,
held to the first on every token, status, offset and retained length by
`test_c_and_python_agree_on_every_token_status_offset_and_tree` across the three packaged grammars
and three test grammars (longest-match traps, modes and tight budgets), both dispatch layouts and
three chunk schedules.

### 5.2 The window protocol

1. Initialize the scanner with the stream's generation.
2. Before each call, ask `P_lexer_retain_from`. The window must start **at or before** it and end
   **at or after** everything the scanner has read: in practice it starts exactly at
   `retain_from`, and the caller may discard every earlier octet. `retain_from` never decreases.
3. On `OK`, take the token and call again.
4. On `NEED_INPUT`, call again with a window that extends further, or that sets `at_end`. The
   scanner resumes from its stored state and does not reread consumed octets, except within the
   mode's backup bound.
5. On `COMPLETE`, the stream ended cleanly. A parser is then pushed the end token
   `{kind 0, flags 0, begin = end of stream, length 0}`.

A window that starts after `retain_from` (it dropped octets the scanner still needs), ends before
the cursor (it shrank), overflows the 64-bit offset space or carries another generation is `STALE`
(`test_stale_windows_generations_and_sticky_statuses_agree`). The scanner reads only inside the
window it was lent: the differential harness copies each window into a heap block of exactly that
size, so under ASan any read outside it is a crash (GL7, GL9;
`test_the_differential_holds_under_asan_and_ubsan`).

**The streaming law (GL11).** The tokens, final status and offset are a function of the input
alone, never of how it was split into windows. A libFuzzer target scans each input in one window
and again in windows of fuzzer-chosen sizes, and aborts if the two differ
(`test_libfuzzer_finds_no_crash_and_no_chunk_dependence`).

**Retention.** The caller keeps at most one token in progress, plus the mode's backup bound, plus
one chunk. The bound is in the header banner, and `bcir-gen check` reports it.

### 5.3 Dispatch

Two realizations of one automaton are emitted. They are the first two points of the blueprint's
lexer strategy space, and the gate holds them to identical results (GL15):

| `--dispatch` | Realization |
|---|---|
| `table` | a 256-entry octet-to-class map and a dense `trans[state][class]` array of the narrowest unsigned type that holds every state number |
| `switch` | a direct-coded step function: one `switch` per state on the class, with each row's most common target as its `default` |

`auto` is `table` until GEN-13 prices the choice. Which one is faster on a given host is a
measurement, and none has been made (`BCIR_GENERATOR_ROADMAP.md` §9).

## 6. The parser

```c
void P_parser_init(P_parser *p, bcir_node_v1 *arena, uint32_t arena_length);
bcir_parse_status P_parse_push(P_parser *p, const bcir_token_v1 *tok);
const char *P_node_kind_name(uint32_t kind);
```

### 6.1 The push protocol

The parser is a push parser. The caller hands it one token at a time and pushes the end token
last. It never holds a token array, so a scanner and a parser compose with no intermediate buffer.
That composition is the blueprint's fused mode:

```c
P_lexer lx;   P_parser ps;   bcir_node_v1 arena[N];   bcir_token_v1 tok;
P_lexer_init(&lx, generation);
P_parser_init(&ps, arena, N);
for (;;) {
    bcir_window_v1 w = window_from(P_lexer_retain_from(&lx));   /* the caller's input */
    bcir_parse_status s = P_lex_next(&lx, &w, &tok);
    if (s == BCIR_PARSE_NEED_INPUT) { read_more(); continue; }
    if (s == BCIR_PARSE_COMPLETE) tok = (bcir_token_v1){0u, 0u, end_of_stream, 0u};
    else if (s != BCIR_PARSE_OK) return s;                 /* lx.error_offset */
    s = P_parse_push(&ps, &tok);
    if (s == BCIR_PARSE_COMPLETE) return s;                /* the tree: arena[ps.result - 1] */
    if (s != BCIR_PARSE_OK) return s;                      /* ps.error_offset */
}
```

`OK` means the token was shifted. Reductions run inside the call before the shift, so one push may
create several records. There are **no default reductions**: a token that cannot follow is
`SYNTAX` at its own `begin`, on the push that delivers it. An unknown kind, including a skip
token, is `SYNTAX` too. The Python `bcir.gen.parser.parse_bytes` is the same loop, and the two are
held to each other on every split of the input (`test_gl11_the_fused_pipeline_is_chunk_invariant`).

### 6.2 The arena

`P_parser_init` takes the caller's array and its length, and uses `min(arena_length, P_MAX_NODES)`
records of it. Records are appended in order and never moved or freed. The count is exactly the
one `LANGREF` §9 states for the `nodes` limit:

- one per created node (`Kind(…)`);
- one per token or span placed as a child;
- one for an accepted bare token (a start symbol whose value is a token).

A pass-through creates none, and `append` adds children to an existing record. When the arena is
full, the push is `LIMIT`. Nothing has been published at that point: `result` is set only on
`COMPLETE`, so a partial tree is never mistaken for an accepted one.

### 6.3 Sizes

`P_parser` holds `stack_depth + 1` entries of 32 bytes each: about 8 KiB at the default
`stack_depth` of 256. `P_lexer` holds `mode_depth` 16-bit modes. Both have a fixed size, known at
compile time, so they can live in static storage, on a stack, or inside another struct. The
emitted tables use the narrowest integer type that holds their values. `bcir-gen check` reports
their sizes in bytes as `exact` rows (`BCIR_GENERATOR_ROADMAP.md` §9).

## 7. Verification of this contract

| Property | Witness |
|---|---|
| strict C11 and C2x, freestanding, no undefined library calls, no writable data | `test_the_emitted_c_is_strict_c11_and_c23_and_freestanding`, `test_every_file_scope_object_is_static_const` |
| the C rail equals the Python rail: tokens, statuses, offsets, trees and the retained window | `test_c_and_python_agree_on_every_token_status_offset_and_tree` |
| the same at every budget, with arena capacities 0, 3, 9 and 2^20 | `test_c_and_python_agree_on_every_budget` |
| the same over every IF-1 ASN.1 corpus module | `test_c_and_python_agree_on_the_asn1_corpus` |
| `STALE`, generations and stickiness | `test_stale_windows_generations_and_sticky_statuses_agree` |
| no out-of-window read, no undefined behaviour | `test_the_differential_holds_under_asan_and_ubsan` (thorough tier) |
| no crash and no chunk dependence on arbitrary input | `test_libfuzzer_finds_no_crash_and_no_chunk_dependence` (thorough tier, Clang with its fuzzer runtime) |
| the gate can fail | `tools/testing/faults/gen-c.json`: ten injected defects in the emitter, each caught by its own test |

## 8. Versioning

The emitter's version (`cemit.EMITTER_VERSION`) is in every banner. A change to the generated code
that keeps this contract moves the artifact digest and not the ABI. A change to anything in §3 or
§4 is a new ABI version. It gets a new guard and new type names (`bcir_token_v2`, …) beside the
version 1 types, never in place of them, landed on both rails in one change. This is the rule the
repository's other frozen formats follow.

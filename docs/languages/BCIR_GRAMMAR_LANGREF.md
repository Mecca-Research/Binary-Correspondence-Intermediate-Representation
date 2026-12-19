# BCIR grammar LangRef: the `.bgr` notation and what it means

> **Status: normative for BCIR-GEN's first milestone (2026-12-05).** This document defines the
> language `bcir.gen.notation` reads and the semantics `bcir.gen` executes on both of its rails:
> the Python reference (`bcir/gen/`) and the generated C (`bcir.gen.cemit`). Where this text and
> the code disagree, the disagreement is a defect in one of them; the tests named beside each rule
> are the arbiter until it is fixed. The order of work is
> [`BCIR_GENERATOR_ROADMAP.md`](BCIR_GENERATOR_ROADMAP.md); the C runtime contract is
> [`BCIR_GRAMMAR_ABI.md`](BCIR_GRAMMAR_ABI.md).

## 1. What a grammar is

A grammar is one file of printable ASCII (tab, CR and LF allowed; any other character is refused
with its line). It is the source of one canonical object, the **Grammar IR** (GIR,
`bcir.gen.gir.Grammar`):

    G = (Σ, T, N, P, S, A, M, C, Ω)

| Part | In the notation | In the GIR |
|---|---|---|
| Σ, the input alphabet | `encoding` | an encoding profile: a set of octet values |
| T, the tokens | the lexer section's rules | `TokenRule`s, kinds 1..n in declaration order; 0 is end of input |
| N, the nonterminals | the parser section's left-hand sides | names, in definition order |
| P, the productions | the parser section's alternatives | `Production`s, indices 0..n−1 in declaration order |
| S, the start symbol | `start` | a nonterminal |
| A, the actions | `=> …` after an alternative | `Pass`, `Make` or `Append`, typed and linear (§6) |
| M, the lexical modes | `mode M { … }` | `INITIAL` and the declared modes |
| C, the constraints | `precedence` | levels of `left`, `right` and `nonassoc` |
| Ω, the limits and policy | `limits`, `target` | the budgets of §9 and the strategy of §7 |

A grammar is **untrusted input to the generator**. Reading it is bounded (at most 2^20
characters, 4,096 lexical rules, 16,384 productions, 64 symbols in a body, 64 action arguments)
and total: every input ends in a `Grammar` or a `GrammarError` naming a law and a line, never in
another exception (`test_the_notation_parser_is_total_on_mutated_grammars`).

## 2. The file

```
grammar Arithmetic version 1;
encoding ASCII;
start expression;
limits { stack_depth = 256; input_bytes = 1048576; }
lexer {
    fragment DIGIT = [0-9];
    NUMBER = DIGIT+;
    PLUS   = "+";
    MINUS  = "-";
    skip WS = [ \t\r\n]+;
}
precedence { left PLUS, MINUS; }
parser {
    expression : expression PLUS expression  => Add($1, $3)
               | expression MINUS expression => Sub($1, $3)
               | NUMBER                      => Integer(span($1));
}
target { strategy = lalr1; dispatch = table; }
```

- **Header.** `grammar NAME version N;` comes first. `N` is a decimal number from 1 to 2^31−1
  with no leading zero.
- **Sections.** After the header come `encoding`, `start`, `limits`, `lexer`, `precedence`,
  `parser` and `target`, **in that order, each at most once** (`test_sections_have_one_order`).
  `encoding` and `lexer` are required. `start` is required exactly when `parser` is present.
- **White space and comments.** Space, tab, CR and LF separate items. `// …` runs to the end of
  the line; `/* … */` does not nest, and an unclosed one is refused.
- **Identifiers.** `[A-Za-z_][A-Za-z0-9_]*`, at most 64 characters. These words are reserved and
  name nothing: `grammar version encoding start limits lexer precedence parser target fragment skip
  mode push pop empty prec span append left right nonassoc INITIAL`. A token, a nonterminal and a
  node kind never share a name (GL1).
- **Numbers.** Decimal, no sign, no leading zero, each bounded by the place it appears.

### 2.1 `encoding`

| Profile | Σ | Status |
|---|---|---|
| `ASCII` | octets 0x00–0x7F | admitted |
| `BYTE` | octets 0x00–0xFF | admitted |
| `UTF8`, `UTF16`, `UTF32` | Unicode scalar values | **refused under GL13** until the Unicode database (UC-n) supplies the character classes and version pins they need <!-- claim: gen-unicode-profiles-refused --> |

A pattern may mention only symbols of its profile (an `\xHH` above 0x7F in an `ASCII` grammar is
refused). Input octets outside the profile are an `ENCODING` error at that octet (§4.4).

### 2.2 `lexer`

```
lexer {
    fragment NAME = pattern;            // top level only; inlined where it is used
    [skip] TOKEN = pattern [-> action]; // a rule of mode INITIAL
    mode M {
        [skip] TOKEN = pattern [-> action];
    }
}
```

Fragments and modes are declared at the section's top level, never inside a mode. A fragment is
visible to the rules and fragments after it. A rule's **action** is `push(M)`, `pop` or `mode(M)` (§4.5). A `skip`
token is recognized and consumed but never delivered; its action still applies. Every declared
mode must have a rule and must be entered by some rule (GL2).

### 2.3 `precedence`

```
precedence {
    left PLUS, MINUS;      // lowest
    left MUL, DIV;
    right POW;
    nonassoc LESS;          // highest
}
```

Levels are listed from lowest to highest. A name is a token, or a name used only as a production's
`prec` marker (Yacc's `%prec` pseudo-token). Each name appears once. A skip token or a
nonterminal is refused (GL2).

### 2.4 `parser`

```
parser {
    lhs : SYMBOL SYMBOL … [prec NAME] [=> action]
        | empty [=> action]
        | … ;
}
```

A nonterminal's alternatives are listed in one place. An empty body is written `empty`, never as
nothing. `prec NAME` gives the production the precedence of `NAME` (§7.2). Each body symbol is a
non-skip token or a nonterminal (GL2). The same body under the same nonterminal twice is refused
(GL1).

### 2.5 `limits` and `target`

`limits { key = N; … }` sets the budgets of §9. `target { key = value; … }` sets the options of
§7.4. An unknown key, a key set twice, or a value out of range is refused with its line.

## 3. Regular expressions

A rule's pattern is a regular expression over Σ. The language is small and gives everything one
spelling, so that no position changes what a character means (`bcir/gen/regex.py`):

| Form | Meaning |
|---|---|
| `"if"` | a literal: printable ASCII with the escapes `\\ \" \n \r \t \xHH` |
| `[a-z_\-]` | a class: characters, inclusive ranges and the same escapes, plus `\] \[ \- \^`; a hyphen or caret inside a class is **always** escaped |
| `[^"\n]` | a negated class: Σ minus the listed symbols |
| `.` | every symbol of Σ except newline (0x0A), as in lex and re2c |
| `NAME` | a fragment declared earlier |
| `( r )` | grouping |
| `r s` | concatenation (juxtaposition; white space between atoms is insignificant) |
| `r \| s` | alternation |
| `r*` `r+` `r?` | repetition |
| `r{n}` `r{m,}` `r{m,n}` | bounded repetition, 0 ≤ m ≤ n ≤ 255 and n ≥ 1 |

Precedence, tightest first: postfix repetition, concatenation, alternation.

**Refused, each with an offset** (`test_every_refusal_names_its_reason`): an empty alternative,
group, class or literal (write `r?`); stacked postfix operators (`a*+` is possessive in PCRE and
means nothing here); an unknown escape; a reversed range; a symbol outside Σ; a class that matches
nothing; a raw control or non-ASCII character; nesting past 64 groups; a pattern past 4,096
nodes; and, after fragments are inlined, a pattern deeper than 192 or larger than 2^16 nodes (a
chain of fragments that each double the last is refused before anything walks it:
`test_a_doubling_fragment_chain_is_refused_before_any_walk_of_it`).

**There is no backtracking construct**: no back-references, lookaround, lazy or possessive
quantifiers, or anchors. Every pattern denotes a regular language, and the generator compiles it
to a finite automaton (GEN-3); nothing interprets a pattern at scan time.

### 3.1 The normal form

`regex.normalize` is the form the grammar's digest covers (§8). It flattens concatenations and
alternations; drops ε from a concatenation; merges the symbol sets of an alternation into one set;
removes duplicate arms and orders the rest by their canonical text (inside one rule an alternation
is commutative: the automaton, not the order, decides a match); reads `r{1,1}` as `r` and `r{0,0}`
as ε; and collapses nested unbounded repetitions (`(r+)*` = `(r*)+` = `r*`, `(r+)+` = `r+`).
Spellings of one language that differ only in those ways share a normal form; any change to the
language changes it (`test_equivalent_spellings_share_one_normal_form`,
`test_any_change_of_language_changes_the_normal_form`). `regex.to_text` writes the normal form
back as a pattern that parses to the same normal form.

## 4. Scanning semantics

These are the rules both rails execute, the reference `bcir.gen.lexer.Scanner` and the emitted
`<prefix>_lex_next`; `bcir/tests/test_gen_lexer.py` and `test_gen_c.py` hold them, and
`bcir/tests/gen_oracles.py` restates them independently of the automaton, by regular-expression
derivatives.

### 4.1 Longest match, then declaration order

At a token's start, among the rules of the current mode, the rule matching the **longest** prefix
wins. Among rules matching prefixes of that same length, the **earlier-declared** rule wins
(GL3). A rule that can never win — every string it matches is matched at least as long by an
earlier rule — is refused, naming the rule that shadows it
(`test_gl3_a_shadowed_rule_is_refused_with_its_shadow`). Reserved words are therefore declared
before the identifier rule. A token rule that matches the empty string is refused (GL10): it could
never make progress.

### 4.2 Statuses and offsets

Every scanner call returns one status of the ABI (`BCIR_GRAMMAR_ABI.md` §3). Offsets are absolute
octet offsets in the stream.

| Situation | Status | Offset |
|---|---|---|
| a token was recognized | `OK` | the token's `begin` |
| the window ends and the token may continue | `NEED_INPUT` | — |
| input ended in `INITIAL` with no mode saved | `COMPLETE` | 0 |
| no rule matches at a token's start | `SYNTAX` | the token's start |
| … because the automaton died on an octet outside Σ | `ENCODING` | that octet |
| input ended inside a mode, or `pop` with no mode saved | `SYNTAX` | the end / the token's start |
| a budget of §4.3 would be exceeded | `LIMIT` | as §4.3 says |
| a window that breaks the contract of §4.6, or a generation mismatch | `STALE` | the cursor |

**A terminal status is sticky**: once a scanner has returned anything but `OK` or `NEED_INPUT`,
every later call returns the same status and offset (`test_terminal_statuses_are_sticky_and_need_input_is_not`).

### 4.3 Budgets never change the answer

A budget bounds work; it never turns one tokenization into another (GL16). Exceeding one is
`LIMIT`, never `SYNTAX`: running out of room says nothing about the input's grammaticality.

- **`token_bytes`.** Deciding a token reads at most `token_bytes` octets from its start, counting
  the octet that ends it, except at the end of input. If the decision needs more, the result is
  `LIMIT` at the token's start: never the shorter token, which would be a different
  tokenization (`test_token_bytes_reads_at_most_the_budget_from_a_tokens_start`).
- **`input_bytes`.** A read at or past absolute offset `input_bytes` is `LIMIT` at that offset.
- **`tokens`.** Delivering more than `tokens` non-skip tokens is `LIMIT` at the extra token's
  start.
- **`mode_depth`.** A `push` past `mode_depth` saved modes is `LIMIT` at the pushing token's start.

`gen_oracles.reference_tokens` states the same rules over the derivative oracle, and the two rails
are held to it on random inputs at every budget
(`test_budgets_hold_to_the_oracle_on_random_input`, `test_c_and_python_agree_on_every_budget`).

### 4.4 Encoding

An `ENCODING` error is reported **at the foreign octet**, not at the token's start
(`test_encoding_is_reported_at_the_foreign_octet`):

- In `arithmetic` (`ASCII`), `12` followed by 0x80 delivers `NUMBER 12` and then reports
  `ENCODING` at offset 2: the scan for a longer number died on the foreign octet, backed up to the
  accepted token, and the next token starts at the octet no rule can read.
- Mid-token, with nothing accepted yet: in a string mode whose escape rule has read `\`, a
  following 0x80 is `ENCODING` at that octet (2), not at the escape's start (1).
- Under `BYTE` no octet is foreign, so ill-formed UTF-8 inside a JSON string is that string's
  `SYNTAX`, at the string's start.

### 4.5 Modes

Each rule belongs to a mode; only the current mode's rules compete. The scanner starts in
`INITIAL` with nothing saved.

- `push(M)` saves the current mode and enters `M`; past `mode_depth` saved modes it is `LIMIT`.
- `pop` restores the most recently saved mode; with nothing saved it is `SYNTAX`.
- `mode(M)` replaces the current mode and saves nothing.

The action applies after the token is recognized, whether or not it is a `skip` token. Input that
ends anywhere but `INITIAL` with nothing saved is `SYNTAX` at the end. The mode stack is how a
grammar counts nesting: X.680's nesting block comments are a `push` on `/*` and a `pop` on `*/`,
and their depth is the `mode_depth` budget (`bcir/gen/grammars/asn1_lexical.bgr`).

### 4.6 Streaming: windows, retention and generations

The caller owns the input. Each call lends the scanner a **window**: the stream's octets from
absolute offset `base` for `length` octets, a flag saying whether the stream ends there, and a
generation. Between calls the scanner keeps only offsets and the automaton's state.

- **Retention.** `retain_from` is the earliest offset the scanner may still need: the start of the
  token in progress, or the cursor when there is none. The caller may discard every octet before
  it. `retain_from` never moves backwards
  (`test_gl11_random_splits_of_longer_inputs`'s caller asserts it on every call).
- **The window contract.** A window must start at or before `retain_from` and end at or after the
  cursor. A window that starts later (it dropped octets the scanner still needs), ends earlier (it
  shrank), or overflows the offset space, is `STALE`.
- **Generations.** A scanner is created with a generation, and every window carries one. A
  mismatch is `STALE`: input from another generation of the source is never mixed into this one.
- **`NEED_INPUT`.** When the window ends before a token is decided and the stream does not end
  there, the call returns `NEED_INPUT` and consumes nothing that a later window cannot resume. The
  next call takes a window that extends further, or ends the stream.
- **Resumption costs no rereading.** A token split by a window boundary continues from the stored
  state on the next call; the scanner never rereads octets it has already stepped past, except for
  the backup of §4.7.

**GL11: the token stream is a function of the input alone.** Batch scanning is the one-window case.
Every split of a short input, random splits of long ones, the IF-1 ASN.1 corpus in any split, and
the C twin under every chunk schedule all produce the batch result: the same tokens, status and
offset (`test_gl11_every_split_of_a_short_input_scans_alike`,
`test_a_corpus_module_scans_alike_in_any_split`, the libFuzzer target of
`test_libfuzzer_finds_no_crash_and_no_chunk_dependence`).

The retained window is at most one token in progress plus its backup plus one chunk
(`test_the_retained_window_is_one_token_plus_one_chunk`).

### 4.7 Backup and linear time

Longest match reads past the last accepting position to look for a longer token, and backs up when
none comes. For each mode the generator computes the **backup bound**: the most octets a scan can
read past its last accept before it must back up (`automata.backup`;
`test_backup_bound_is_exact_and_tight` checks it is exact against every string up to length 7).

- A bound *k* makes the scanner linear: every octet is read at most *k* + 1 times.
- No bound means some input costs O(*n* · `token_bytes`). The report says so (`linear: false`).
  Under `target { backup = bounded; }` such a grammar is refused (GL10). The default,
  `backup = report`, admits it and records the fact.

## 5. Grammar analysis

For a grammar with a parser section, `bcir.gen.analysis` computes nullable, FIRST and FOLLOW as
least fixpoints and refuses what no strategy can serve:

- **GL2**: a nonterminal the start symbol never reaches.
- **GL10**: a nonterminal that derives no terminal string, and a derivation cycle `A ⇒+ A` that
  consumes nothing (it makes every parse through `A` infinitely ambiguous and a predictive parser
  loop).

## 6. Typed actions

An action says what tree a production builds, from a closed registry of operations. **No action
executes host code**, and parsing a construct never authorizes anything (GL12).

| Form | Blueprint operation | Value |
|---|---|---|
| `=> $i` | pass-through | the value of the *i*-th body symbol |
| `=> Kind(arg, …)` | `node.create` | a new node of kind `Kind` with the arguments as children |
| `=> append($i, arg, …)` | `node.append` | the *i*-th value, a node, with the arguments appended |
| `span($i)` (an argument) | `capture.span` | the source range of the *i*-th symbol, a token |
| `$i` (an argument) | — | the *i*-th value: a token (a leaf) or a node |

- **Default.** An alternative with no action builds `lhs($1, …, $n)`; writing that action out
  gives the same production identity (`test_an_explicit_default_action_is_the_default`).
- **Typed.** A node kind's arity is fixed by its first use; another arity is refused, naming both
  lines. A kind some `append` extends is variadic and has no fixed arity. `append` extends a node only: a target that may be a token is refused. `span` takes a
  terminal. Every `$i` lies inside the body.
- **Linear.** An action uses each body value at most once, so `append` extends its node in place
  and no tree is shared.
- **Determined.** A nonterminal whose value only ever passes itself on is refused.
- **Node kinds** are registered in order of first appearance and never share a name with a token.

The printed form both rails share:

    (Kind child …)     a node
    NAME@begin+length  a token placed as a child
    @begin+length      a span

## 7. Parsing strategies

### 7.1 Admissibility before price

`bcir.gen.parser.compile_parser` first decides which strategies the grammar admits, each with its
evidence, then chooses among the admitted ones:

| `strategy` | Construction | Emits C |
|---|---|---|
| `lalr1` | the LR(0) collection with LALR(1) lookaheads propagated to a fixpoint | yes |
| `lr1` | Knuth's canonical LR(1) collection, bounded by `lr_states` | yes |
| `ll1` | the LL(1) prediction table; `LL1Parser` runs it as the reference | **no**: generated LL(1) code is GEN-8b <!-- claim: gen-ll1-has-no-c-emitter --> |
| `auto` (default) | every LR strategy, then the admitted one with fewer states (LALR(1) when both are admitted) | yes |

A requested strategy the grammar does not admit is a refusal that carries the evidence: for LL(1)
the nonterminal, the lookahead and the competing productions (`left-recursive` where that is the
cause); for LR the state's items, the lookahead and both actions. All three constructions build the
same trees on every grammar they all admit (`test_ll1_and_both_lr_tables_build_the_same_tree`,
`test_lalr1_and_lr1_agree_on_random_token_strings`).

### 7.2 Precedence is semantics

Shift/reduce conflicts are resolved by Yacc's rules (Bison manual, "Operator Precedence"). A
production's precedence is its `prec` marker's, otherwise that of its last terminal that has one.
The higher precedence wins. At equal precedence, `left` reduces, `right` shifts, and `nonassoc`
makes the pair a syntax error. Every resolution is recorded with the tables
(`ParseTables.resolved`) and counted in the report (`resolved_by_precedence`).

Precedence decides **which tree** the input means, so it is part of the grammar's semantics and its
digest. No optimization chooses a tree because it is cheaper.

### 7.3 Unresolved conflicts are refused

What Yacc and Bison resolve silently, BCIR refuses under `ambiguity = reject_unresolved` (GL5):

- a shift/reduce conflict with no precedence on one side (Bison shifts);
- every reduce/reduce conflict (Bison takes the earlier production).

The dangling `else` is the standard example: it is refused until the grammar says what it means
(`right THEN; right ELSE;`, with the short form at `THEN`'s level through `prec THEN`), and then
the `else` binds to the nearest `if` (`test_dangling_else_is_refused_until_precedence_decides_it`).

**There are no default reductions.** Both rails detect an error on the first token that cannot
follow, so `SYNTAX`'s offset is that token's start.

### 7.4 The target block

| Key | Values (default first) | Meaning |
|---|---|---|
| `language` | `C23` | the emitted language; the unit is also valid C11 |
| `allocation` | `caller_arena` | the tree goes into an arena the caller lends |
| `ambiguity` | `reject_unresolved` | §7.3 |
| `strategy` | `auto`, `lalr1`, `lr1`, `ll1` | §7.1 |
| `optimize` | `latency`, `size`, `throughput` | recorded in the digest; read by GEN-13's pricing, which has not landed, so it changes no table today |
| `dispatch` | `auto`, `table`, `switch` | the scanner's C realization (`BCIR_GRAMMAR_ABI.md` §5); `auto` is `table` until GEN-13 prices the choice |
| `backup` | `report`, `bounded` | §4.7 |

## 8. The canonical form and the digest

`Grammar.canonical()` is a JSON object holding the GIR: name and version, encoding, start, every
limit, the modes, each token's name, kind, mode, skip flag, normal-form pattern and action, the
precedence levels, each production's left side, body, canonical action and `prec`, the node kinds
and every target option. `Grammar.digest` is `sha256:` over its sorted, compact ASCII JSON.

The digest is a content address of the **semantics, not the spelling**. White space, comments,
fragment names and the regular-expression spellings §3.1 folds leave it unchanged
(`test_spelling_never_moves_the_digest`). Any change to what the grammar accepts, how it tokenizes,
how it resolves a conflict, what tree it builds or what budget it enforces changes it
(`test_every_semantic_change_moves_the_digest`). Token priority is declaration order, so reordering
two rules changes the digest even where the shadow check would refuse neither.

The emitted C carries the digest in its banner, and `cemit.artifact_digest` addresses the emitted
files themselves (`test_emission_is_deterministic_and_content_addressed`).

## 9. Limits

Each limit has a default and a hard maximum. The maxima are what the generated C's integer widths
carry; a larger value is refused rather than truncated.

| Limit | Default | Maximum | Bounds |
|---|---|---|---|
| `input_bytes` | 16 MiB | 2^40 | the stream's length (§4.3) |
| `token_bytes` | 4,096 | 2^30 | one token's decision (§4.3) |
| `tokens` | 2^20 | 2^32 − 1 | delivered tokens (§4.3) |
| `mode_depth` | 16 | 255 | saved modes (§4.5) |
| `stack_depth` | 256 | 65,535 | the parser's stack; exceeding it is `LIMIT` |
| `nodes` | 2^20 | 2^32 − 2 | arena records: one per created node, one per token or span placed as a child, one for an accepted bare token |
| `nfa_states` | 65,536 | 2^20 | the generator's NFA (GL16) |
| `dfa_states` | 4,096 | 65,535 | the generator's subset construction (GL16) |
| `lr_states` | 4,096 | 65,535 | the generator's LR collections (GL16) |

The last three bound **the generator**, which is itself a resource consumer: a grammar can ask for
an exponential automaton, and the answer is a refusal, not an exhausted host
(`test_gl16_the_generators_own_budgets_refuse_cleanly`, `test_lr_state_budget_is_gl16`).

## 10. Refusals

Every refusal is a `GrammarError` whose `law` is a Grammar Law (GL1–GL16,
[`BCIR_GENERATOR_ROADMAP.md`](BCIR_GENERATOR_ROADMAP.md) §5) or `syntax` for the notation itself,
with a 1-based line where one applies. `bcir-gen` exits 1 on a refusal and prints it.

| Law | Refused here |
|---|---|
| `syntax` | anything §2's notation does not admit |
| GL1 | a name declared twice, a reserved word as a name, a node kind named like a token, a duplicate production |
| GL2 | an undeclared symbol or mode, a mode never entered or with no rules, a skip token in a body, an unreachable nonterminal, a precedence name that is no token and no marker |
| GL3 | a rule no input can ever produce, with the rule that shadows it |
| GL5 | an unresolved conflict, an inadmissible requested strategy, or `ll1` requested for emission |
| GL10 | a token matching the empty string, a nonterminal deriving no terminal string, a cycle consuming nothing, an unbounded backup under `backup = bounded` |
| GL12 | an action outside the body, a value used twice, a span of a nonterminal, an `append` to a token, an undetermined value, a node kind built with two arities |
| GL13 | the `UTF8`, `UTF16` and `UTF32` profiles |
| GL16 | the generator's NFA, DFA or LR budget exceeded |

## 11. The packaged grammars

`bcir/gen/grammars/` ships with the package; `compiler.builtin(NAME)` and `bcir-gen …
builtin:NAME` read them.

| Grammar | What it proves |
|---|---|
| `arithmetic` | precedence and associativity as semantics; trees evaluated against Python's own arithmetic (migration rung M0) |
| `json` | RFC 8259's lexical and structural grammar over `BYTE`; trees compared to `json.loads`, mutated documents accepted exactly as `json.loads` accepts them (M3's scalar half) |
| `asn1_lexical` | X.680 clause 12's lexical items, with modes for nesting comments, tokenized as the hand-written front-end lexer does over every IF-1 corpus module (M4) |

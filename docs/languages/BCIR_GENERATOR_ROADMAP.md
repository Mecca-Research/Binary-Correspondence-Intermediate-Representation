# BCIR-GEN: the grammar compiler — roadmap

> **Status (2026-12-05): the first milestone has landed.** GEN-0 to GEN-5 are in: a
> dependency-free, streaming, allocation-bounded C lexer generator over a canonical grammar
> representation, with Python/C differential parity. The parser rungs landed with it: GEN-7, GEN-9
> and GEN-12, GEN-8 and GEN-10 in part (GEN-8b and GEN-10b are open), and GEN-11 in its first
> form. **GEN-6, tagged captures, is next** (§4).
>
> By the owner's direction, GEN-0 to GEN-5 belong to the interface phase
> ([`../BCIR_INTERFACE_PHASE_ROADMAP.md`](../BCIR_INTERFACE_PHASE_ROADMAP.md), Stage G). They
> landed beside IF-2 and do not change the phase's IF order (§11).
>
> This roadmap owns BCIR-GEN's order, its candidate law registry and its migration ladder. The
> language is defined in [`BCIR_GRAMMAR_LANGREF.md`](BCIR_GRAMMAR_LANGREF.md); the generated C's
> runtime contract is [`BCIR_GRAMMAR_ABI.md`](BCIR_GRAMMAR_ABI.md). Landing notes go in
> [`../DEVELOPMENT_HISTORY.md`](../DEVELOPMENT_HISTORY.md), not here.

## 1. The answer in brief

**What BCIR-GEN is.** One grammar compiler in place of four tools. It reads a grammar once into a
canonical Grammar IR, then builds what Yacc/Bison (LR parsing), re2c (DFA lexing), Ragel (state
machines) and ANTLR4 (lexer modes, adaptive LL) each build. Every construction answers to the same
laws, and legality is decided before cost. That is BCIR's own order, applied to language
processing:

    K_BCIR^G = min over π ∈ Legal(G, H) of M(π, Θ)   subject to   R(π, Θ) ⪯ B(H, Θ)

Here a realization π is a recognition algorithm, a table layout, a dispatch, a memory discipline
and an emission backend. A π is legal only if it keeps the reference's language, tokens, trees and
effects on every input of the declared profile.

**What exists (`bcir/gen/`).**

| Component | Blueprint name | What runs |
|---|---|---|
| `notation.py`, `gir.py` | BCIR-GIR | the `.bgr` notation, read by a bounded, total parser into a checked GIR with registry identities and a content address over its semantics |
| `regex.py`, `automata.py`, `lexer.py` | BCIR-LEX | a regular-expression core with one normal form; the octet partition, Thompson NFA, subset construction and minimization; exact DFA equivalence; the backup bound; a resumable scanner with modes, budgets and generations |
| `analysis.py`, `lr.py`, `parser.py` | BCIR-PAR | nullable, FIRST and FOLLOW; LL(1) with conflict evidence; canonical LR(1) and LALR(1); Yacc precedence; unresolved conflicts refused; a bounded push parser that builds typed, linear trees; the fused pipeline |
| `cemit.py` | the C rail | one freestanding, heap-free C11/C23 unit per grammar: the scanner in table or switch dispatch, the LR push parser, a caller-owned arena |
| `compiler.py`, `__main__.py` | the driver | `bcir-gen check`, `tokenize`, `parse` and `emit-c`, where every exit is a verdict |

**What holds it.** The two rails are held to each other on every token, status, offset and tree.
Both are held to a third, independent restatement of the scanning rules by regular-expression
derivatives (`bcir/tests/gen_oracles.py`). The parser is held to Python's own arithmetic and to
`json.loads`. The ASN.1 lexical grammar is held to the hand-written X.680 lexer over the whole IF-1
corpus. The C rail runs under ASan and UBSan, and a libFuzzer target checks that chunking changes
no result. Two fault tables, `tools/testing/faults/gen.json` and `gen-c.json`, inject a defect for
each law the gates enforce, and each defect is caught by its own test (§5).

**What it does not do yet:**
- tagged captures (GEN-6);
- K_BCIR's choice among realizations (GEN-13);
- SIMD (GEN-14);
- protocol state machines (GEN-15);
- adaptive or generalized parsing (GEN-16);
- incremental reparsing (GEN-17);
- importers (GEN-18);
- a certificate checker or self-hosting (GEN-19);
- any Unicode profile (UC-n).

Nothing here claims to be faster than any other tool (§9, §12).

## 2. The design in one page

- **One canonical grammar.** `G = (Σ, T, N, P, S, A, M, C, Ω)`. Every token, production, node kind
  and mode has a stable registry identity: its declaration order, never a pointer or a hash order.
  `Grammar.digest` addresses the semantics, not the spelling (LangRef §8).
- **Semantics separated from algorithm, and algorithm separated from execution.** The grammar says
  what is accepted, how it tokenizes, which tree it means and what budgets bind it. Which automaton
  layout, parsing algorithm, dispatch or language realizes that is a choice among legal candidates.
  Two realizations are equal when the differential says so, not when their source looks alike.
- **Admissibility before price.** Each strategy is admitted or refused with its evidence before any
  is chosen (LangRef §7.1). An inadmissible strategy is never patched silently. What Bison resolves
  silently, BCIR refuses (GL5).
- **Precedence is semantics.** It decides which tree an input means, so it is in the digest, and
  no optimization may trade it for speed.
- **Budgets bound work and never change answers.** `LIMIT` is never `SYNTAX`. The generator has
  budgets of its own (GL16).
- **Streaming is the general case.** Batch mode is one window. The token stream is a function of the
  input alone (GL11).
- **No host code in a grammar.** Actions come from a closed, typed, linear registry (GL12).
  Parsing a construct never authorizes executing it.
- **Freestanding output.** The generated C includes `<stddef.h>` and `<stdint.h>` only. It
  allocates nothing and has no global mutable state. The caller owns the input, the state and the
  arena (ABI §1–§2).

## 3. Where it lives and how to run it

| Path | What |
|---|---|
| `bcir/gen/` | the Python reference: the executable semantics |
| `bcir/gen/grammars/*.bgr` | packaged grammars: `arithmetic`, `json`, `asn1_lexical` (shipped as package data) |
| `bcir/tests/test_gen_*.py`, `bcir/tests/gen_oracles.py` | the gates and the independent oracle |
| `tools/testing/faults/gen.json`, `gen-c.json` | the fault tables (`red_sweep.py`) |
| `docs/languages/BCIR_GRAMMAR_LANGREF.md`, `BCIR_GRAMMAR_ABI.md` | the language and the C contract |

```bash
python -m bcir.gen check builtin:json                 # the report: exact counts and table sizes, as JSON
python -m bcir.gen tokenize builtin:arithmetic FILE   # one NAME begin length line per token
python -m bcir.gen parse builtin:arithmetic FILE      # the tree as an s-expression
python -m bcir.gen emit-c builtin:json --out build/gen --dispatch switch --driver
python3 tools/testing/red_sweep.py --faults tools/testing/faults/gen.json
python3 tools/testing/red_sweep.py --faults tools/testing/faults/gen-c.json   # needs a C compiler
```

The quick tier runs the Python gates and hides compilers on purpose, so the C differential skips
there. The thorough tier restores the host's compilers and runs the C differential, the ASan/UBSan
differential and, where Clang has its fuzzer runtime, the libFuzzer target.

## 4. The ladder, GEN-0 to GEN-19

Each rung is one gateable slice. Verification starts at GEN-0 and continues through every rung.

| Rung | Deliverable | State | Gate |
|---|---|---|---|
| **GEN-0** | Research, the grammar LangRef, the threat model and the compatibility inventory | **landed** 2026-12-05 | the LangRef; this roadmap's §6 and §7 |
| **GEN-1** | The canonical GIR and the grammar registry | **landed** | identities in declaration order; the digest invariant under spelling and moved by every semantic change; GL1, GL2, GL12 and GL13 refusals; the notation parser total on mutated grammars |
| **GEN-2** | The regular-expression AST and NFA construction | **landed** | one normal form per language, checked against the derivative oracle; every refusal with its offset; nesting and fragment blow-up refused before any walk |
| **GEN-3** | DFA construction, minimization and validation | **landed** | the DFA's scan equals the reference scan; minimization minimal by independent table filling, and language-preserving by exact product equivalence; the backup bound exact and tight; GL3 shadows refused |
| **GEN-4** | Scalar C lexer generation | **landed** | strict C11/C2x, freestanding, no writable data; C equals Python in table and switch dispatch |
| **GEN-5** | Streaming state and lexical modes | **landed** | every split of short inputs; `retain_from` monotone; the retained window bounded; modes; the four budgets against the oracle; `STALE`; sticky statuses |
| **GEN-6** | Tagged captures and TDFA | **next** | sub-token captures (re2c's tags, Laurikari's TNFA, Trofimovich's TDFA) with POSIX or leftmost-greedy disambiguation declared; capture registers in the ABI as a version-2 append; the derivative oracle extended to captures |
| **GEN-7** | FIRST/FOLLOW, nullable and grammar diagnostics | **landed** | the textbook fixpoints; unreachable, non-productive and ε-cyclic grammars refused with evidence |
| **GEN-8** | LL(1) and recursive-descent generation | **analysis landed**; **GEN-8b open** | LL(1) admitted or refused with the conflicting productions; the reference table driver builds the LR parsers' trees. Generated LL(1) or recursive-descent C is GEN-8b (§10, D4) |
| **GEN-9** | Canonical LR(1) generation | **landed** | Knuth's collection, bounded by `lr_states`; admits the LR(1)-but-not-LALR(1) grammar; emittable |
| **GEN-10** | LALR/IELR and precedence resolution | **LALR(1) and precedence landed**; **GEN-10b (IELR) open** | LALR(1) by lookahead propagation; LALR(1) and LR(1) trees agree on random token strings; dangling `else`, `nonassoc` and reduce/reduce cases |
| **GEN-11** | Typed syntax-tree and semantic-action IR | **first form landed** | `node.create`, `node.append` and `capture.span` as typed, linear actions; arity and linearity refused at generation time. The blueprint's `capture.integer`, `scope.*`, `symbol.*`, `event.emit` and `diagnostic.emit` are GEN-11b |
| **GEN-12** | The parser runtime ABI and C/Python parity | **landed** | ABI version 1; C equals Python on every packaged and test grammar, every budget and the ASN.1 corpus; ASan/UBSan; a corrupt table is `INTERNAL` |
| **GEN-13** | K_BCIR grammar cost and layout optimization | open | the report's `exact` rows become K_BCIR cost-vector entries; dispatch, table compression and strategy chosen under a certificate; every candidate held to the reference by the existing differentials (GL15); measured rows only per §9 |
| **GEN-14** | SIMD-assisted lexing | open | vectorized classification for eligible modes, held to the scalar scanner on every split. JSON (M3) is measured against the JER SIMD structural index already in the tree |
| **GEN-15** | FSM/EFSM streaming and protocol generation | open | BCIR-FSM lowering onto the existing `bcir.fsm.*` and `bcir.parse.*` ops, not a second state-machine representation; the ETL transducer (M2) and the interface phase's protocol grammars |
| **GEN-16** | Adaptive LL prediction | open | ALL(*)-style prediction, or GLR, with `AMBIGUOUS` (reserved in ABI v1) as its verdict; actions pure or deferred while speculating |
| **GEN-17** | Incremental and fused parsing | **fused landed**; incremental open | fused: the push parser over the scanner with no token array, chunk-invariant on both rails. Incremental: reparse of edited regions, with the generation identity covering lexical modes and context |
| **GEN-18** | External grammar-format importers | open | an ABNF importer first, for IF-12; then explicitly bounded subsets of Yacc/Bison, re2c, Ragel and ANTLR4 grammars, each with its refusals listed (§7) |
| **GEN-19** | Independent validation and self-hosting | open | a Menhir-style certificate: `Generate(G) → (P, C)`, then `Validate(G, P, C)` by a checker far simpler than the generator; M10, the `.bgr` notation compiled by BCIR-GEN |

## 5. The Grammar Laws, GL1–GL16

**These laws are candidates.** They are not part of the normative verifier registry R1–R25: no
`bcir-opt` pass checks them, and the law rail has no GL clause. Each one is enforced where it says,
by a refusal when a grammar is compiled or by a status at run time. Each has a witness, and every
fault named here is caught by its own witness. Promotion to the law rail waits on the MLIR
projection (§10, D2).

| Law | Invariant | Enforced by | Witness | Fault | State |
|---|---|---|---|---|---|
| GL1 | Unique grammar, symbol and production identities | `gir.check`, the notation reader | `test_gl1_identities`, `test_registry_identities_follow_declaration_order` | G-GIR3 | enforced |
| GL2 | All references resolve to declared entities | `gir.check`; `analysis` (unreachable nonterminals) | `test_gl2_references`, `test_the_analysis_refuses_what_no_strategy_can_serve` | G-GIR4 | enforced |
| GL3 | Canonical token priority and longest-match semantics | `automata.determinize` (the lowest kind wins a tie); the shadow check | `test_token_priority_is_declaration_order_and_part_of_the_identity`, `test_gl3_a_shadowed_rule_is_refused_with_its_shadow`, `test_the_dfa_scan_is_the_reference_scan` | G-A2, G-A4, G-L1 | enforced |
| GL4 | Valid and deterministic automaton transitions | by construction: total DFAs over a canonical partition with one shared dead state; LR tables with no default reductions; a table entry the generator never writes is `INTERNAL` | `test_the_partition_is_the_coarsest_refinement_with_canonical_ids`, `test_the_joined_automaton_shares_one_dead_state`, `test_a_corrupted_goto_is_internal_not_a_wrong_tree` | G-A1, G-C6, G-C9 | enforced |
| GL5 | No unresolved ambiguity in deterministic profiles | `lr.tables` under `reject_unresolved`; the LL(1) evidence | `test_reduce_reduce_and_unresolved_shift_reduce_are_refused`, `test_dangling_else_is_refused_until_precedence_decides_it`, `test_nonassoc_makes_the_pair_a_syntax_error` | G-P3–G-P7 | enforced |
| GL6 | Semantic preservation across grammar transformations | each transformation that exists is checked: normalization against the derivative oracle, minimization by exact equivalence, LALR merging against canonical LR(1) | `test_the_derivative_oracle_agrees_with_itself_on_spellings`, `test_minimization_is_minimal_and_language_preserving`, `test_lalr1_and_lr1_agree_on_random_token_strings` | G-RX2, G-A3 | **partial**: there are no grammar-level rewrites yet (inlining, left factoring); each will arrive with its own check |
| GL7 | Bounds-checked input access | the window contract; the scanner reads only the window it was lent | `test_the_differential_holds_under_asan_and_ubsan` (exactly-sized window copies) | G-C2, G-C10 | enforced (C rail, thorough tier) |
| GL8 | Valid stack and arena operations | `stack_depth` and arena capacity checked before each write; `LIMIT` | `test_budgets_are_limit_never_syntax`, `test_c_and_python_agree_on_every_budget` | G-P8, G-P10, G-C3, G-C4 | enforced |
| GL9 | Explicit input and capture lifetimes | `retain_from`, the window contract and generations; `STALE` | `test_stale_windows_and_generations_are_refused`, `test_stale_windows_generations_and_sticky_statuses_agree`, `test_the_retained_window_is_one_token_plus_one_chunk` | G-L7, G-C5 | enforced for input; captures come with GEN-6 |
| GL10 | Progress or bounded termination | nullable tokens, non-productive nonterminals and ε-cycles refused; the backup bound computed and, under `backup = bounded`, required | `test_gl10_a_token_that_matches_the_empty_string_is_refused`, `test_the_analysis_refuses_what_no_strategy_can_serve`, `test_an_unbounded_backup_is_refused_when_the_target_asks` | G-P2 | enforced |
| GL11 | Consistent streaming and batch results | the resumable scanner; the push parser | `test_gl11_every_split_of_a_short_input_scans_alike`, `test_gl11_random_splits_of_longer_inputs`, `test_gl11_the_fused_pipeline_is_chunk_invariant`, `test_libfuzzer_finds_no_crash_and_no_chunk_dependence` | G-L4, G-C10 | enforced |
| GL12 | Typed and authorized semantic effects | a closed action registry; arity, linearity and determinacy checked at generation time | `test_gl12_typed_linear_actions`, `test_push_parser_is_sticky_and_typed_values_are_linear` | G-GIR2 | enforced for the first form's actions |
| GL13 | Versioned encoding and Unicode semantics | `ASCII` and `BYTE` admitted; `UTF8`, `UTF16` and `UTF32` refused until UC-n | `test_gl13_unicode_profiles_are_declared_refusals`, the claim `gen-unicode-profiles-refused` | G-GIR5 | enforced as a refusal |
| GL14 | Valid generation and artifact provenance | the grammar digest in every banner; the artifact's content address; deterministic emission | `test_spelling_never_moves_the_digest`, `test_every_semantic_change_moves_the_digest`, `test_emission_is_deterministic_and_content_addressed` | G-GIR1 | **partial**: there is no signed generation record and no certificate binding until GEN-13 and GEN-19 |
| GL15 | Semantic equivalence of optimized backends | table against switch dispatch, C against Python, minimized against unminimized | `test_c_and_python_agree_on_every_token_status_offset_and_tree`, `test_equivalence_is_exact` | G-A3, G-C6 | enforced for the realizations that exist |
| GL16 | Independent enforcement of resource budgets | the run-time budgets of LangRef §9; the generator's own NFA, DFA and LR budgets, checked inside each construction | `test_gl16_the_generators_own_budgets_refuse_cleanly`, `test_lr_state_budget_is_gl16`, `test_budgets_hold_to_the_oracle_on_random_input` | G-A6, G-L2, G-L6, G-C1 | enforced |

The fault tables also cover what no single law names: `ENCODING` reported at the token's start
(G-L3), a terminal status that is not sticky (G-L5), FOLLOW dropping a trailer (G-P1), associativity
swapped (G-P4), `append` reversed (G-P9, G-C4), X.680's comment rules (G-M4a, G-M4b), a surrogate in
a JSON string (G-M3), a library header in the artifact (G-C8), and a rejected input exiting 0
(G-CLI1).

## 6. Threat model (GEN-0)

A grammar compiler sits on two trust boundaries, and a generated engine sits on a third.

| Boundary | Adversary controls | What could go wrong | What holds |
|---|---|---|---|
| **Grammar → generator** | the `.bgr` text | exhausting the host through a huge pattern, deep nesting, fragment doubling or an exponential subset or LR construction; a crash that is not a verdict | input bounded to 2^20 printable-ASCII characters and bounded counts; regex nesting and inlined size checked before any walk; NFA, DFA and LR budgets checked inside each construction (GL16); a total parser (`test_the_notation_parser_is_total_on_mutated_grammars`, `test_the_parser_is_total_on_random_text`) |
| **Input → generated engine** | every octet, and how the stream is split | an out-of-window read; quadratic work from longest-match backup; stack or arena exhaustion; a different token stream under a different split, which lets two parsers of one stream disagree | the window contract (GL7, GL9); the computed backup bound, refusable under `backup = bounded` (GL10); bounded, recursion-free stack and arena with `LIMIT` (GL8); split invariance on both rails and under libFuzzer (GL11); ASan and UBSan |
| **Generated artifact → its consumer** | nothing, if the build is honest | a tampered or stale artifact; hidden state; a partial tree read as accepted | deterministic bytes with the grammar digest in the banner and a content address (GL14); no global mutable state; `result` published only on `COMPLETE`; terminal statuses sticky |

**Rules inherited from the blueprint.**
- There is no backtracking regular-expression construct, so there is no catastrophic backtracking.
- Nullable repetition and non-progressing cycles are refused.
- The generator's own budgets are checked.
- Actions cannot execute code, so a speculative parse has no effects to undo.
- No error recovery in version 1: every error is terminal, so recovery is never mistaken for
  validation.

**Out of scope for now, and named:**
- Timing side channels: table lookups depend on the data, so a generated scanner is not
  constant-time.
- Unicode confusables and normalization, which arrive with UC-n.
- The hosted differential driver, which is a test fixture and does not ship.
- A grammar author who writes a different language from the one intended: that is a semantic
  error, which the trees of the M-rungs check against independent readers.

## 7. Compatibility inventory (GEN-0)

What each studied tool offers, and what BCIR-GEN does with it. "Refused" is a decision; "later" names
the rung.

| Tool | Feature | BCIR-GEN |
|---|---|---|
| **Yacc/Bison** | `%left` `%right` `%nonassoc` `%prec` | `precedence { … }` and `prec NAME`, Yacc's rules exactly (LangRef §7.2) |
| | `%start`, `%token`, `%type`/`%union` | `start`; the lexer section; node kinds with fixed arity |
| | silent shift preference, earlier-rule reduce/reduce, `%expect` | **refused**: GL5 refuses every unresolved conflict |
| | default reductions | **none**: errors are reported at the first token that cannot follow |
| | `%define lr.type canonical-lr` / `ielr` | `strategy = lr1` / IELR later (GEN-10b) |
| | push parser (`api.push-pull push`) | the only mode |
| | `%glr-parser` | later (GEN-16); `AMBIGUOUS` is reserved for it |
| | the `error` token and recovery | not in version 1 |
| | C code in actions, mid-rule actions | **refused**: typed actions only (GL12) |
| | `%locations` | absolute spans on every token and `span($i)` |
| **re2c** | longest match, then the first rule | the same (GL3), with shadowed rules refused |
| | `YYFILL` streaming | windows, `NEED_INPUT` and `retain_from` (LangRef §4.6) |
| | conditions | modes, with `mode(M)`, and also `push`/`pop` |
| | tags and captures | later (GEN-6) |
| | `-8`/`-u`/`-w` encodings | **refused** until UC-n (GL13); `ASCII` and `BYTE` today |
| | nested-if, bitmap and computed-goto code generation | `table` and `switch` today; the rest of the space is GEN-13's |
| **Ragel** | scanners (`\|* … *\|`) | longest-match modes |
| | actions embedded at entering, leaving and finishing transitions | **refused** as host code; protocol machines later as typed events (GEN-15) |
| | priorities and guarded concatenation | not adopted: one priority rule, declaration order |
| **ANTLR4** | lexer modes, `pushMode`, `popMode`, `mode`, `skip` | `push(M)`, `pop`, `mode(M)`, `skip`, with the mode stack bounded by `mode_depth` |
| | channels | not in version 1 |
| | ALL(*) adaptive prediction | later (GEN-16) |
| | semantic predicates, embedded actions | **refused** (GL12); typed contextual predicates come with GEN-11b |
| | direct left recursion rewriting | not needed: LR takes left recursion natively |
| | parse-tree listeners and visitors | the tree as records in the caller's arena (ABI §4.3) |
| **lex/flex** | start conditions | modes |
| | `.` excludes newline | the same |
| | trailing context `r/s`, `REJECT`, `yymore` | **refused**: trailing context returns with captures (GEN-6) |

## 8. Migration rungs, M0–M10

The generator is proved on BCIR's own front ends, from the simplest to the C front end, which
migrates late. A rung lands when the generated component agrees with the existing one, or with an
independent reader, over a corpus. The hand-written component stays authoritative until its rung
says otherwise.

| Rung | Target | What it proves | State |
|---|---|---|---|
| M0 | Arithmetic expressions | precedence and tree construction | **landed**: `grammars/arithmetic.bgr`; trees evaluated with `Fraction` against Python's arithmetic; dangling-else and `nonassoc` cases |
| M1 | BCIRfile | strict syntax and canonical parsing | open |
| M2 | ETL finite-state machines | streaming recognition and actions | open; with GEN-15 (the transducer in `bcir/etl/fsm.py`) |
| M3 | JSON, lexical and structural | encoding correctness, then SIMD | **scalar half landed**: `grammars/json.bgr` over `BYTE`, with RFC 8259's UTF-8 well-formedness in its string rule; trees equal `json.loads`; mutated documents accepted exactly when `json.loads` accepts them. The SIMD half comes with GEN-14 |
| M4 | ASN.1 lexical grammar | modes, and standards-specific rules | **landed**: `grammars/asn1_lexical.bgr` tokenizes every IF-1 corpus module and the front end's test modules as `bcir/frontends/asn1/lexer.py` does, in any split and on the C rail, and random strings of what no module has (every newline of X.680 12.1.6, the no-break space and hyphen, a control character in a string, a realnumber); nested comments are a mode stack bounded by `mode_depth`. The hand lexer stays the front end's |
| M5 | ASN.1 parser | nested productions and schema construction | open; needs GEN-11b's actions to build the schema |
| M6 | ROP/MAP and macro assembly | BCIR-specific language integration | open |
| M7 | C lexer | the full supported literal and token semantics | open (late) |
| M8 | C parser | declarators, typedef context and precedence | open (late): typedef names need contextual predicates. The C preprocessor stays independent |
| M9 | Network protocols | bounded streaming and event generation | open; with GEN-15, IF-12 and IF-24 |
| M10 | The BCIR-GIR source notation | bootstrap and self-hosting | open (GEN-19) |

## 9. Measurement: what may be claimed

**Exact rows.** `bcir-gen check` reports counts and table sizes at the emitted integer widths. They
are deterministic static sizes, the `exact` class, and gate anywhere. As of 2026-12-23:

| Grammar | NFA | subset | DFA | octet classes | backup | lexer table bytes (class-compressed / dense) | parser | states | ACTION / GOTO bytes |
|---|---|---|---|---|---|---|---|---|---|
| `arithmetic` | 25 | 12 | 10 | 10 | 0 | 356 / 2,560 | lalr1 | 16 | 144 / 16 |
| `json` | 157 | 67 | 44 | 40 | 2 | 2,016 / 11,264 | lalr1 | 27 | 351 / 189 |
| `asn1_lexical` | 2,026 | 770 | 712 | 88 | unbounded in `INITIAL`, 0 in `BLOCK` | 125,568 / 364,544 | — | — | — |

`asn1_lexical`'s `INITIAL` backup is unbounded because of X.680's `""` inside a cstring. After
`"a"`, a further `"` reopens the string, and the scan reads on looking for a closing quote. It
backs up only when no `"` follows anywhere, up to the end of input or the `token_bytes` budget.
Such input is an error on both lexers. The scan after the backup starts at the reopened quote and
ends the stream (`SYNTAX` there, or `LIMIT`), so on this grammar the extra work is one rescan of
the input's tail. The backup analysis is per token and cannot see that, so the report says
`linear: false`. The grammar is admitted under `backup = report` and would be refused under
`backup = bounded`. Making grammars like this provably linear is a GEN-13 candidate, by Reps's
maximal-munch memoization.

**No timed rows yet.** No wall-clock number, and no comparison with re2c, Ragel, Bison, Berkeley
Yacc or ANTLR4, has been measured. None is claimed. GEN-13 owns the measurement, on IF-8's comparator
harness and under the repository's measurement rules: a `ratio` row on one host is scoped to that
host, and a `wall` row is never a gate. The comparison has to be fair. Two tools are compared only
with equivalent grammar semantics, equivalent output (token spans against token spans, trees
against trees) and equivalent validation. A lexer that emits spans is never compared with a parser
that builds trees.

**The blueprint's engineering targets** are objectives, not results:

| Target | Where it stands |
|---|---|
| token-stream and tree parity: 100% on the qualified corpus | met on this milestone's corpora: the packaged and test grammars, the ASN.1 corpus and the JSON mutation set |
| streaming chunk-boundary parity: 100% on exhaustive bounded cases | met: every split of short inputs, on both rails |
| zero unauthorized semantic effects | met by construction: there is no effectful action to authorize |
| zero sanitizer findings | met in the thorough tier's ASan/UBSan differential; the libFuzzer target runs where Clang has its fuzzer runtime |
| zero heap allocations in the freestanding runtime | met: no allocation in the unit, checked by its undefined symbols |
| scalar lexer competitive with re2c; LR parser competitive with Bison's C | not measured (GEN-13) |
| positive end-to-end SIMD benefit | not started (GEN-14) |
| reproducible, independently validated optimization selection | not started (GEN-13, GEN-19) |

## 10. Decisions

- **D1. The Python rail is the reference; C is emitted, not hand-written.** A hosted C++ generator
  comes only under the native port audit's rule for the hosted toolchain: one C++23 library behind
  a C façade, with its outputs re-checked by the C and MLIR verifiers. It also needs a consumer
  that the Python rail cannot serve.
- **D2. The MLIR projection is deferred, and it will reuse the existing ops.** The law rail already
  has `bcir.parse.grammar`, `.token`, `.rule` and `.lower_to_fsm`
  (`mlir/include/BCIR/BCIRParseOps.td`) and `bcir.fsm.machine`, `.state`, `.transition`, `.stack`,
  `.capture` and `.reduce` (`BCIRTransducerOps.td`). BCIR-GEN's GIR and tables lower onto those,
  extended append-only for modes, associativity and typed actions. It will not add a second
  state-machine representation. The GL registry stays candidate until that projection and its
  parity gate exist. That gate belongs to the MLIR rail (`ctest -L mlir`, CI's `mlir-rail-validate`).
- **D3. Unicode profiles wait for the Unicode database.** `UTF8`, `UTF16` and `UTF32` are refused
  under GL13. They are lifted by UC-n with the one UAX implementation the Unicode roadmap names, and
  never through Python's `unicodedata`.
- **D4. GEN-8b, generated LL(1) or recursive-descent C, is deferred.** Every LL(1) grammar is
  LR(1), so the LR emitters already serve every grammar LL(1) admits. The LL(1) table driver stays
  as a differential and as evidence. Requesting `ll1` for emission is refused, naming GEN-8b.
- **D5. GEN-10b, IELR(1), is deferred** until a grammar needs canonical LR(1)'s power at LALR(1)'s
  size. Meanwhile canonical LR(1) is emittable and bounded by `lr_states`.
- **D6. No default reductions and no `%expect`.** An error is reported on the first token that
  cannot follow, and every conflict is resolved by the grammar or refused.
- **D7. Generated units are self-contained.** There is no shared generated-parser runtime library
  in `runtime/c/`. Each unit carries the ABI types under one guard, so there is no second library to
  version and nothing for `runtime/manifest.json` to list. A generated unit that ships inside a
  BCIR component enters the manifest as that component's source, with its grammar digest in its
  banner.
- **D8. `optimize` and `dispatch = auto` are recorded but inert** until GEN-13 prices them. `auto`
  is `table`.
- **D9. The notation is printable ASCII.** The generator never decodes a grammar's text.

## 11. Place in the interface program and the dependency order

- **GEN-0 to GEN-5 are part of the interface phase**, as its Stage G. They landed on 2026-12-05,
  after IF-2 and before IF-3. IF-3 is still next.
- **IF-12 (ABNF) compiles through BCIR-GEN.** Its importer is GEN-18's first format. GEN-6's
  captures come before it, because RFC 9112's and RFC 3986's grammars extract fields. ABNF grammars
  have no scanner. Whether one compiles to the lexer, to the parser over single-octet tokens, or to
  a split between them is IF-12's decision, made by measurement.
- **IF-24 and IF-25's protocol state machines** (HTTP/1.1 message framing, DNS) are GEN-15's first
  consumers, and M9's.
- **The ASN.1 front end.** M4 holds a generated X.680 lexer to the hand-written one. PORT-9's C++
  front end is a further reader, and M5 is a candidate for the parser.
- **JSON.** M3's scalar grammar is the baseline GEN-14's SIMD lexing must equal. IF-10's compiled
  JSON investigation may use it as a comparator.
- **Unicode.** UC-n lifts GL13 (D3).
- **The AI system.** A generated scanner and parser are freestanding engines, so a service that runs
  one gets the IR-side twin and parity gate the AI-system roadmap requires.

## 12. What this roadmap does not claim

- No speed or size advantage over re2c, Ragel, Bison, Berkeley Yacc or ANTLR4. Nothing has been
  measured (§9).
- No production front end uses generated code yet. The hand-written ASN.1 lexer is still the front
  end's.
- GL1–GL16 are candidates, not R-laws (§5).
- No Unicode profile (GL13), no error recovery, no captures, and no generalized or adaptive parsing.
- No proof. The derivative oracle, the differentials and the fault tables are testing. A checked
  certificate is GEN-19.
- The libFuzzer target has not run on the development host that built this milestone: its Clang
  lacks the fuzzer runtime. It runs where the runtime exists, and its harness was exercised there
  through a stand-in `main`.

## 13. Sources

All public:

- D. E. Knuth, "On the translation of languages from left to right," *Information and Control*
  8(6), 1965 — canonical LR(k).
- F. DeRemer and T. Pennello, "Efficient computation of LALR(1) look-ahead sets," *ACM TOPLAS*
  4(4), 1982 — LALR(1) as canonical LR(1) with equal cores merged.
- A. V. Aho, M. S. Lam, R. Sethi and J. D. Ullman, *Compilers: Principles, Techniques, and Tools*,
  2nd ed., 2006 — §3.7–§3.9 (Thompson's construction, subset construction, state minimization) and
  §4.4–§4.8 (FIRST/FOLLOW, LL(1), LR(1), LALR(1) by propagation, precedence in ambiguous
  grammars).
- K. Thompson, "Regular expression search algorithm," *CACM* 11(6), 1968.
- E. F. Moore, "Gedanken-experiments on sequential machines," *Automata Studies*, 1956.
- J. A. Brzozowski, "Derivatives of regular expressions," *JACM* 11(4), 1964; S. Owens, J. Reppy
  and A. Turon, "Regular-expression derivatives re-examined," *JFP* 19(2), 2009 — the independent
  oracle.
- T. Reps, "'Maximal-munch' tokenization in linear time," *ACM TOPLAS* 20(2), 1998 — the backup
  analysis (GL10).
- J. E. Denny and B. A. Malloy, "The IELR(1) algorithm for generating minimal LR(1) parser tables
  for non-LR(1) grammars with conflict resolution," *Science of Computer Programming* 75(11),
  2010 — GEN-10b.
- V. Laurikari, "NFAs with tagged transitions, their conversion to deterministic automata and
  application to regular expressions," SPIRE 2000; U. Trofimovich, "Tagged deterministic finite
  automata with lookahead," 2017 — GEN-6.
- T. Parr, S. Harwell and K. Fisher, "Adaptive LL(*) parsing: the power of dynamic analysis,"
  OOPSLA 2014 — GEN-16.
- J.-H. Jourdan, F. Pottier and X. Leroy, "Validating LR(1) parsers," ESOP 2012 — GEN-19.
- The GNU Bison manual (the parser algorithm: shift/reduce, operator precedence, default
  reductions, push parsers); the re2c manual (longest match, `YYFILL`, conditions, tags); the
  Ragel user guide (scanners, embedded actions); the ANTLR4 documentation (lexer modes); the GCC
  manual on freestanding environments (`memcpy`, `memmove`, `memset`, `memcmp`).
- ITU-T X.680 (02/2021) clause 12 (M4); IETF RFC 8259 (M3).

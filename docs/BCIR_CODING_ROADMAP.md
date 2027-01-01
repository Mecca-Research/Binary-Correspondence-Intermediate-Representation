# Coding agent and computer science curriculum

[System sequence](BCIR_UNICODE_DATABASE_SLM_ROADMAP.md) ·
[Language evaluation](BCIR_LANGUAGE_EVALUATION_ROADMAP.md) ·
[Knowledge retrieval](BCIR_WIKIPEDIA_ROADMAP.md) ·
[Existing corpus phases](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/ROADMAP.md)

**Status — planned after the Unicode optimization and kernel trials.**
Preserve the LLVM seed and its gates. This plan extends the existing subject
ladder. Modular AI owns lessons, approved source snapshots, evaluation and
training runs. BCIR owns typed records, queries, parsers, lowering, verification
and execution. No external codebase is approved for ingestion by this plan.

## Start with a runnable LLVM course

1. Inventory the existing LLVM chapters, runnable examples, diagnostics,
   exercise prompts, solutions and graders separately. Rebuild with LLVM 18
   and 23. Record which assertions depend on a language edition, compiler,
   target or optimization level.
2. For each concept, provide a specification citation, minimal valid example,
   common misconception, worked derivation, independent exercise, hidden
   tests, rubric and a transfer task. Cover SSA and dominance, types, memory,
   control flow, functions, data layout, optimization legality, MLIR dialects,
   lowering, code generation, debug information and performance measurement.
3. Trace a small program from source through AST, LLVM IR, MLIR where relevant,
   BCIR and observable output. Pair valid rewrites with nearby counterexamples.
   Use checked semantics, diagnostics and behavioral tests to verify results.
   Keep target-dependent behavior explicit.
4. Compare retrieval-only, lessons-only, source-only, and lessons with retrieval
   using the same question IDs and compute budget. Begin with reading and
   tracing, then editing, synthesis and repository maintenance. Require a
   passing independent test and an explanation of the governing rule.

## Indexed curriculum

Use stable IDs for languages, versions, constructs, symbols, types, concepts,
lessons, examples, prerequisites, tasks, test results and source spans.
Separate spelling from binding and scope. Keep original byte offsets and
source text. Use Unicode normalization for lookup according to each
language's rules. Preserve distinctions that affect program semantics.

| Collection | Useful relations | Independent evidence |
| --- | --- | --- |
| Specifications | defines, requires, changes in version | Edition, section and normative wording |
| Programs | defines, imports, calls, reads, writes, owns | Parser and type checker output with locations |
| Transformations | lowers to, preserves, requires precondition | IR verifier, differential output and test result |
| Curriculum | prerequisite, example, counterexample, misconception | Reviewed exercise and held-out transfer rubric |
| Repository tasks | issue, pre-change revision, change, tests | Reproducible build, hidden tests, regression result |

The query planner filters by language, toolchain, platform, rights and
generation. Then rank by exact symbols, lexical postings, graph neighbors
and optional embeddings. Measure an attention head's incremental gain over
these baselines. Include ambiguous names, overloads, shadowed identifiers,
version changes and code with no applicable example. An unsupported mapping
must remain unknown. Do not assume all languages lower through LLVM.

## Expansion by prerequisite

| Stage | Languages or systems | Lessons and projects |
| --- | --- | --- |
| C1 | LLVM IR, MLIR and BCIR | Small interpreter, control-flow graph, constant folding and verified lowering |
| C2 | Computer architecture, assembly, Verilog, VHDL, C, C++, Rust, shell and build systems | Memory, ownership, cache locality, OS interfaces, concurrency, build graphs and a portable data structure library |
| C3 | Python, JavaScript, TypeScript, Java, C#, Go, Kotlin and Swift | Objects, generics, exceptions, modules, managed runtimes, async execution, testing and a service with a typed client |
| C4 | SQL, HTML, CSS, XML, JSON, PHP, Ruby, Dart and Lua | Relational algebra, indexes, transactions, accessibility, schemas, UI state, embedded scripting and a query-backed application |
| C5 | R, Julia, MATLAB or Octave, Fortran, CUDA and portable compute APIs | Numerical analysis, precision, statistics, linear algebra, parallel reductions, scientific computing and reproducible profiling |
| C6 | Haskell, OCaml, F#, Scala, Lisp, Scheme, Erlang, Elixir, Prolog and specialized languages | Functional programming, type systems, interpreters, actors, logic and constraint solving |
| C7 | COBOL, Ada, Visual Basic, Delphi, Objective-C and other demand-ranked systems | Legacy data formats, language interoperability, deterministic scheduling, migration and maintenance |
| C8 | Multi-repository capstones | Algorithms and complexity, compilers, networks, distributed systems, databases, graphics, ML infrastructure, reliability and software engineering |

Interleave discrete mathematics, data structures, algorithms, complexity,
program correctness, debugging, documentation and responsible data use
throughout. Add complexity analysis to every algorithm project, and test
correctness before timing. Approve each language independently with its own
reference tools, platform matrix, maintainers and retirement policy. Use
kernel evidence to choose which compiler and driver examples to prioritize.

## Open-source intake and grading

- Start with small, maintained projects with explicit compatible licenses,
  identifiable contributors and reproducible tests. Record project, commit,
  path, blob, SPDX expression, copyright, attribution, permitted uses and
  withdrawal status. Review submodules and vendored dependencies separately.
  Quarantine unlicensed, generated, duplicated or unreviewed material.
- Keep large source snapshots in content-addressed storage. Publish manifests,
  rights and lesson references in Modular AI. Keep compiled objects, dependency
  caches, model weights, generated API dumps and repetitive logs outside the
  default teaching text. Store only reviewed, useful diagnostics as examples.
- Split by upstream family, forks and time before extracting snippets.
  Deduplicate by source hash, normalized tokens and syntax where appropriate.
  Reserve unseen projects and future revisions for transfer. Hold solutions,
  accepted patches and hidden tests outside the accessible training and
  retrieval splits. Run untrusted builds in isolated disposable workers with
  fixed toolchains, no credentials, disabled external access and resource limits.
- Gate each lesson on deterministic reference results, refusal of invalid
  fixtures, a non-vacuous grader and replayable provenance. CI checks the
  affected subject and shared contracts on each change. Run the broader
  compiler, architecture and regression matrix before promotion.

## Decision record

Report compilation, type-check and verifier rates separately from first-attempt
functional correctness, hidden-test coverage, regression rate and explanation
quality. Include repair steps, retrieved bytes, model tokens, latency, memory
and tool cost. For each stage compare matched seeds and held-out project
families. Publish paired intervals and failures by language. Advance only if
the skill transfers to unfamiliar programs without degrading earlier courses.
If retrieval finds the correct rule but the patch fails, add worked reasoning
and tests. If the rule is missing, improve indexing before scaling weights.

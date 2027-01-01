# Contributing

Thanks for improving BCIR and the LLVM training material. This repository keeps
runtime code, design notes, and agent-readable examples side by side, so new
contributions should make it obvious which files are runnable, which files are
expected failures, and which files are documentation-only.

## Repository layout

This repo holds two separate things; keep contributions on the right side of
the line (see [`AGENTS.md`](AGENTS.md) and
[`docs/BCIR_Repo_Structure.md`](docs/BCIR_Repo_Structure.md)):

- **`bcir/`** — the executable conformance oracle (Python): the K_BCIR optimizer,
  GEM, M5 transduction, ROP/MAP front-ends, lowering (AOT/JIT), telemetry, verifier.
- **`mlir/`** — the IR law: the TableGen/ODS dialect family, the compiled
  `bcir-opt`, and the IRDL projection. `tools/` holds the validation scripts.
- **Database** — [engine and access commands](database/README.md).
- **Corpus** — [Modular AI coding](https://github.com/Mecca-Research/Modular-AI/tree/main/coding)
  owns the examples, data, grading and Unicode conformance jobs. The training paths
  and commands below refer to its assembled CI checkout. Use its assembly script
  before working on those examples. They are outside the BCIR build gates.

## Documentation and example naming conventions

Use filenames as part of the contract with readers and verification scripts.
Prefer lowercase, hyphen-separated topic names, and keep related prompt,
solution, input, and expected-output files adjacent.

### LLVM IR examples: `.ll`

Use `.ll` for complete, known-good LLVM IR modules that are expected to parse,
assemble, and pass the LLVM verifier under a modern LLVM toolchain using opaque
pointers.

- Place standalone training modules under a chapter-local `examples/` directory,
  for example `training/llvm/04-memory/examples/global-counter.ll`.
- Use descriptive topic names such as `loop-metadata.ll`,
  `mixed-stride-byte-offset.ll`, or `register-binding.ll`.
- For optimization snapshots, make the role obvious in the filename: use
  `name-before.ll`, `name-after-mem2reg.ll`, `name-after-simplifycfg.ll`, or
  `name-after-o2.ll`.
- Do not use `.ll` for deliberately broken IR unless the filename includes
  `invalid`; prefer `.invalid.ll.txt` for expected-failure fixtures.

### Exercise solutions: `.solution.ll`

Use `.solution.ll` for checked-in LLVM IR reference answers to exercises, for
example `training/llvm/exercises/001-add.solution.ll`.

- Pair the solution with a sibling `NNN-topic.prompt.md` file.
- Keep the numeric exercise prefix stable once published so links and learner
  progress references do not drift.
- A `.solution.ll` file must be a complete known-good module and is verified by
  `training/llvm/tools/verify-exercises.sh`.
- If a written answer is more appropriate than LLVM IR, use `NNN-topic.solution.md`
  instead of forcing a synthetic `.ll` file.

### Invalid LLVM IR fixtures: `.invalid.ll.txt`

Use `.invalid.ll.txt` for intentionally broken LLVM IR that should be rejected by
`llvm-as`, the LLVM verifier, or a documented pass, for example
`016-fix-phi-predecessor.invalid.ll.txt`.

- Keep invalid fixtures as text so broad known-good `.ll` sweeps cannot assemble
  them accidentally.
- Include the failure mode in the prompt, nearby prose, or a local README:
  parser error, verifier error, semantic-only hazard, or pass-specific failure.
- If LLVM accepts the file but the lesson is still intentionally invalid at a
  semantic level, add the marker required by
  `training/llvm/tools/verify-invalid-fixtures.sh` so the fixture is not mistaken
  for an accidentally valid parser/verifier failure.

### MLIR examples: `.mlir`

Use `.mlir` for MLIR dialect sketches, LLVM-dialect examples, and MLIR-to-LLVM
review fixtures.

- Put standalone bridge examples under `training/llvm/14-mlir-bridge/examples/`
  when they are part of the chapter corpus.
- Name files for the dialect boundary or lowering concept they demonstrate, such
  as `bcir-dialect-sketch.mlir` or `llvm-dialect-lowering.mlir`.
- `.mlir` files are not LLVM IR modules and should not be listed in the
  standalone LLVM IR manifest.
- Run `training/llvm/tools/verify-mlir-examples.sh`; it skips cleanly when
  `mlir-opt` is unavailable and parses examples when the MLIR toolchain exists.

### Binary-analysis evidence: `.csv`

Use `.csv` for checked-in trace, counter, or BCSA feature samples, especially
under `training/llvm/15-binary-analysis/examples/`.

- Name files by schema family and scenario, for example
  `dynamic-trace-sample.csv`, `perf-counter-sample.csv`, or
  `bcsa-feature-variant-wide.csv`.
- Keep headers stable and include at least one representative data row.
- If you introduce a new CSV schema family, update the schema expectations in
  `training/llvm/tools/verify-csv-schema.sh` or document why the file is outside
  that fixture-scoped check.
- CSV artifacts are evidence inputs, not LLVM IR; do not add them to
  `training/llvm/examples/README.md`.

### Prompt and solution Markdown files

Use Markdown for learner-facing prompts, written diagnoses, and review answers.

- Exercise prompts should use `NNN-topic.prompt.md`.
- Written exercise answers should use `NNN-topic.solution.md`.
- BCIR mapping prompts that are not numbered exercises may use descriptive names
  such as `bcir-operation.prompt.md`, `diagnostic-metadata.prompt.md`, or
  `ham-hint.prompt.md` beside the examples they discuss.
- A prompt should state the task, the command or review procedure to run, and the
  expected observation. A solution should be concise but specific enough for an
  agent or human reviewer to compare behavior.

## Updating the standalone example manifest

`training/llvm/examples/README.md` is the top-level manifest for known-good
standalone LLVM IR examples. Add or update entries there whenever a contribution
adds, removes, or renames a complete `*/examples/*.ll` file that should be part
of the repository-wide assembly and verifier guarantee.

Do **not** add these files to the manifest:

- `.ll.txt` or `.invalid.ll.txt` expected-failure fixtures;
- `.mlir` MLIR bridge files;
- `.csv` evidence artifacts;
- Markdown prompts or written solutions;
- illustrative fenced snippets that remain embedded in prose.

After changing standalone `.ll` examples, run
`training/llvm/tools/verify-manifest.sh` to confirm the manifest matches the
files discovered by the verification policy.

## BCIR mapping examples

BCIR mapping examples live in `training/llvm/bcir-mapping/` and should connect a
BCIR concept to concrete LLVM IR lowering behavior.

- Put runnable lowered LLVM IR in `training/llvm/bcir-mapping/examples/*.ll` and
  include it in `training/llvm/examples/README.md`.
- Use nearby Markdown prompts for review tasks that ask contributors or agents
  to explain a lowering rather than assemble a new module.
- Preserve source-level BCIR concepts in the file name when possible:
  `vertex-edge-attribute.ll`, `claim-resource-lookup.ll`,
  `hardware-aware-gem-lowering.ll`, `bcir-op-runtime-wrapper.ll`, or
  `mixed-stride-byte-offset.ll`.
- If you add source-like `.bcir.txt` fragments, keep them non-empty, include the
  required BCIR markers or operation keywords, and provide expected lowered LLVM
  IR companions as described by `training/llvm/tools/verify-bcir-mapping.sh`.
- If you add real `.bcir` assembler fixtures under `bcir-mapping/examples/`, add
  a sibling `<name>.generated.ll` expected output unless you are intentionally
  refreshing generated outputs with `UPDATE_BCIR_MAPPING=1`.

## Metadata-preservation examples

Metadata-preservation examples are most useful when they demonstrate both the
payload and why it must survive lowering or optimization.

- Prefer descriptive names such as `debug-location-preserved.ll`,
  `diagnostic-metadata-preservation.ll`, or `profile-branch-weights.ll`.
- Keep debug locations, diagnostic metadata, branch weights, TBAA, loop metadata,
  and BCIR-specific tags minimal but complete enough for `llvm-as` and
  `opt -passes=verify`.
- If the example is a before/after optimization snapshot, name the files with the
  pass relationship and document how to compare or regenerate them.
- Add a prompt when the lesson is a review task, such as checking that a lowering
  carried `!dbg`, diagnostic tags, or profile metadata through to the final IR.

## Python style

`ruff format` is the Python style and `ruff check` the lint, both under the configuration in
`pyproject.toml` (`[tool.ruff]`) and the exact ruff pin in the `dev` extra. Install the hooks
once (`pip install -e ".[dev]" && pre-commit install`) and they format and lint what you
commit; CI's "Python style" job runs the same two commands over the whole tree with the same
pin, so a hook can never rewrite a file CI accepts. Do not hand-format around the tool: the
tree was reformatted once (2026-09-04) so that a formatted file never drags a stranger's
reflow into an unrelated change. The C++ rails have their own policy (`.clang-format`), and
`runtime/c` is deliberately outside any formatter.

## Verification scripts to run

Run the smallest set that covers the files you changed while iterating, and prefer
the checked-in scripts over ad-hoc command loops. Execute scripts from the repository root.

### Required pre-PR CI-equivalence gate

Before committing or publishing a PR update, inspect `.github/workflows/ci.yml`
and map every job and matrix cell the change can affect. Run focused regressions
and the bounded local gates supported by the development host, then use GitHub
Actions for unavailable Python versions, operating systems, architectures, and
toolchains. The default `python -m bcir.tests.run_all` invocation on one machine
is not a substitute for the CI matrix. Changes to shared Python semantics, the
runner, tool discovery, compiler harnesses, or workflows affect all oracle and
host-portability cells even when those cells execute remotely.

At minimum, run focused regressions and the complete quick oracle locally when
the host supports them, and judge the change on the newest LLVM/Clang/MLIR 23,
Node 24 and Python 3.15 as well (`bash tools/local/check_latest.sh`, the first row below): a pass on
the CI-default Clang 18 / GCC 13 / Python 3.12 alone is not evidence about 23 or 3.15. The complete thorough oracle, generated differential/fuzz
campaigns, C runtime and pinned model gate, LLVM training, MLIR rail, docs
governance, the Python cells (the 3.11 floor, the 3.12 and 3.15 host matrix, the
3.13-3.15 `python-newer` cells), and native aarch64 jobs remain required CI
evidence when affected. Do not emulate a missing architecture on a constrained
workstation. Hardware-only coverage absent from both the host and CI must be an
explicit PR skip with residual risk, not a fabricated substitute. Record exact
commands and results in the PR body, run `git diff --check`, and verify tests leave
tracked files unchanged.

A change to a rail also carries its before/after audit against its parent, on one host:
`python tools/perf/ab_audit.py --before <parent> --group <groups it touches> --markdown ab.md`
(GEM+ roadmap §0.4). Its table goes into the PR body; it exits 1 on a regression, an output
change the PR does not declare (`--expect-change`), or a metric that disappeared, and a
regression lands only with its explanation (`--explain ROW=reason`).

After pushing, wait for the complete Actions run. A PR with a failing or still
pending required check is not ready for handoff.

| Change type | Required checks |
|---|---|
| Any change, before it is committed or published (the newest toolchain) | `python3 tools/local/latest_toolchain.py status` (the installed LLVM/Clang/MLIR 23 and Node 24 are the newest releases; `install-node` and `BCIR_LOCAL_FULL=1 bash tools/local/setup_mlir.sh` fetch them), then `bash tools/local/check_latest.sh`: a `clang23` preset tree with section and build parity, the `fuzzer` preset, `check_runtime.sh`, the thorough tier with `BCIR_REQUIRE_LLVM=1` on Node 24, and the `mlir` preset, all on 23 (`.claude/skills/bcir-latest-toolchain/SKILL.md`; CI's `*-llvm-latest` jobs and the `cmake-build` `clang23` cell are the remote half) |
| Any known-good `training/llvm/**/examples/*.ll` file | `./training/llvm/tools/verify-examples.sh` and `./training/llvm/tools/verify-manifest.sh` |
| Exercise `.solution.ll` files | `./training/llvm/tools/verify-exercises.sh` |
| Invalid fixtures (`.invalid.ll.txt` or other expected failures) | `./training/llvm/tools/verify-invalid-fixtures.sh` |
| Opaque-pointer migration or typed-pointer teaching material | `./training/llvm/tools/verify-opaque-pointers.sh` |
| Optimization before/after golden examples | `./training/llvm/tools/verify-opt-diff.sh` |
| MLIR bridge examples | `./training/llvm/tools/verify-mlir-examples.sh` |
| CSV binary-analysis fixtures | `./training/llvm/tools/verify-csv-schema.sh` |
| BCIR mapping examples or fragments | `./training/llvm/tools/verify-bcir-mapping.sh` |
| Anything the `training/llvm/22-bcir-approach/` tables are regenerated from, even with `training/` untouched: a K_BCIR score or lane choice, a policy weight, the IRDL projection, or a new non-test `bcir/` module that passes a cost axis by keyword (the `axes` table counts those files) | `python3 training/llvm/tools/verify-bcir-approach.py`; on drift, `--update` and check the chapter's prose still holds. A regenerated chapter moves the corpus fingerprint the plan baseline is bound to: rebuild `build/training/chunks` and `build/training/catalog` (`build_chunks.py`, `catalog.py`), `python3 training/tools/plan_baseline.py --record` (only its `corpus` field may move; `--compare` then reports every plan unchanged), and `python3 training/tools/verify_database.py --require-native` |
| Portable backend smoke coverage | `./training/llvm/tools/smoke-llc.sh` |
| Interpreter smoke coverage | `./training/llvm/tools/smoke-lli.sh` |
| BOLT fixture changes | `./training/llvm/tools/smoke-bolt.sh` |
| Where an encoding rule fits, and the fixed views (`bcir/asn1/placement.py`, `bcir/asn1/views.py`, the COER list bound of `bcir/asn1/layout.py`, `tools/asn1/placement.py`) | `python3 tools/asn1/placement.py --check` (the record `docs/research/BCIR_ENCODING_RULE_PLACEMENT_2027-01-01.md` and `docs/measurements/asn1_placement.json` are what the code computes; `--write` after a change that moves a verdict or a size, `--write --measure` for the times, which are indicative), `bcir/tests/test_asn1_placement.py`, `test_asn1_placement_record.py` and `test_asn1_views.py` (the last two build C under ASan and UBSan where a compiler has them) |
| The live ring and the telemetry envelope (`bcir/gem/ring.py`, `bcir/abi/telemetry_envelope.py`, `bcir/telemetry_intake.py`, `bcir/signal_table.py`, `runtime/c/bcir_ring.*`, `runtime/c/bcir_telemetry_envelope.*`) | `python tools/c/check_ring.py`, `bash tools/c/check_runtime.sh`; after changing a law or code a fault anchors into, `python tools/testing/red_sweep.py --faults tools/testing/faults/ring.json`; after changing a built-in signal definition, `python -m bcir.signal_table --emit` |
| The data-plane hand-off and the manifest-of-shards (`bcir/gem/handoff.py`, `bcir/abi/shard_manifest.py`, `runtime/c/bcir_handoff.*`, `runtime/c/bcir_shard_manifest.*`, `bcir_hydrate_generations`, `runtime/cpp/bcir_handoff.*`, `runtime/cpp/bcir_orchestrator.*`, the Stage 3 exit flow `runtime/c/test_stage3.h`) | `python tools/c/check_handoff.py` (the oracle, the C twin and the C++ seam), `bash tools/c/check_runtime.sh`, `bash tools/cpp/check_handoff.sh`; after changing a law or code a fault anchors into (including the plane, the intake and the ring, which the Stage 3 flow crosses), `python tools/testing/red_sweep.py --faults tools/testing/faults/handoff.json` |
| The declared alias facts of the elementwise kernel (`bcir/lower/alias_facts.py`, the emitters in `bcir/lower/llvm.py` / `c_kernel.py` / `specialist.py` / `wasm.py`, R12's reader `bcir/verify/alias.py`) | `python tools/perf/check_alias.py --require-llvm` (every emitter's facts against the declaration, the refusals, the one-fact differential, the self-check bindings, R12's forgeries, and the rows LLVM judges: its alias analysis, clang's IR for the C kernel, every runner the host has); after changing a law or code a fault anchors into, `python tools/testing/red_sweep.py --faults tools/testing/faults/alias.json` |
| The StreamPack encoder's compiled record layouts (`bcir/abi/streampack_abi.py`: `_segment_bytes`, `_prefetch_bytes`, `_block_bytes`, `_trace_bytes`, `_generation_bytes`, the encode contract's fast paths) | `python tools/perf/check_encode.py` (byte for byte and refusal for refusal the encoder before, kept verbatim in `bcir/tests/encode_fixtures.py`, and the call floor); after changing code a fault anchors into, `python tools/testing/red_sweep.py --faults tools/testing/faults/encode.json`; the C byte identity is `tools/c/check_runtime.sh` |
| The cfront escape analysis, indirect-call narrowing and effect footprint (`bcir/frontends/cfront/escape.py`; the twin's `esc_*` in `runtime/c/bcir_cfront.c`, `bcir-cc --emit-effects` / `--emit-escape`; the lowering's `init_refs`) | `python tools/perf/check_escape.py --require-cc` (the corpus counts, the generated units' constructed verdicts and targets, the dynamic commute witness, and both reports byte for byte on both rails); after changing a rule or code a fault anchors into, `python tools/testing/red_sweep.py --faults tools/testing/faults/escape.json` |
| Data movement (`bcir/kbcir/movement.py`: the spec, the transform, the joint planner, the plan producer and MV1–MV11; the ExecutionPlan v3 wire in `bcir/abi/execution_plan_abi.py` and the twin's `ep_check_move_v3` / `ep_generations_end` / `bcir_ep_binding` in `runtime/c/bcir_runtime.c`; the v3 projection in `bcir/asn1/execution_plan.py`) | `python tools/perf/check_movement.py --require-cc` (the implicit cross-tier reads, every fixture at the independently enumerated optimum, each law variant refused by exactly its own law, every planned plan lawful and round-tripped, the ASN.1 decoders held to the wire laws, and both rails verdict for verdict); after changing a law or code a fault anchors into, `python tools/testing/red_sweep.py --faults tools/testing/faults/movement.json` |
| `volatile` through the cfront rails (`bcir/frontends/cfront/{ctype_model,lower,emit}.py`; the twin's `ty_mmio` / `mark_access` / `order_device_claims` / `vol_*` in `runtime/c/bcir_cfront.c`) | `python tools/perf/check_volatile.py --require-cc` (every place `volatile` can sit, against every access form, at eight widths, on both rails, judged by Clang); after changing the model or code a fault anchors into, `python tools/testing/red_sweep.py --faults tools/testing/faults/volatile.json` |
| The cfront initializer, value, static-table, operand and round-trip laws on both rails, the name limit and growable emit, the constant folding and enumerator scope, an enum object's compatible type, the `#if` arithmetic, the preprocessor's limits and the canon's value numbers (`bcir/frontends/cfront/{clex,cparse,lower,emit,cpp}.py`, the canon's static lines and value numbers in `bcir/verify/__init__.py`, `runtime/c/bcir_cfront.c` and its IR and result types `runtime/c/bcir_cir.h` / `bcir_cfront.h`, the twin's preprocessor `runtime/c/bcir_cpp.c` and the integer-constant reader the two share, `runtime/c/bcir_intlit.h`, its drivers `runtime/c/test_cfront.c`, `test_cfront_loop.c` and `bcir_cc.c`, the twin's verifier `runtime/c/bcir_verify.c`) | the cfront tests (`bcir/tests/test_c_cfront.py`, `test_cfront_roundtrip.py`), `bash tools/c/sanitize_cfront.sh` for the twin's memory and `bash tools/c/check_memory_discipline.sh` for its allocation failures, `python3 tools/testing/ubsan_witnesses.py -j 2` for the witnesses themselves (every original an emit runs against, built once more under Clang's UBSan -- GCC's where Clang cannot build it -- and run first: a witness that runs undefined behaviour has no verdict of its own); after changing a law or code a fault anchors into, `python tools/testing/red_sweep.py --faults tools/testing/faults/cfront-gaps.json` (and `cfront-values.json`, `cfront-statics.json`, `cfront-roundtrip.json`, `cfront-operands.json`, `cfront-buf.json`, `cfront-splits.json`, `cfront-decls.json`, `cfront-globals.json`, `cfront-calls.json`, `cfront-consts.json`, `cfront-enumscope.json`, `cfront-fptab.json`, `cfront-fpret.json`, `cfront-extdesig.json`, `cfront-quals.json`, `cfront-unary.json`, `cfront-filescope.json`, `cfront-enumobj.json`, `cfront-pparith.json`, `cfront-constexpr2.json`, `cfront-typedefscope.json`, `cfront-pplimits.json`), each run through `tools/testing/check_tests.py` and needing a C compiler, and after changing a fixture or the UBSan gate `cfront-ubgate.json` and `cfront-ubtests.json` (run through `ubsan_witnesses.py`, needing Clang's UBSan runtime) and `ubsan-witnesses.json` (needing a UBSan runtime) |
| The delta chain (`bcir/kbcir/delta.py`, `bcir/gem/delta_pack.py`, `bcir/verify/delta.py`, `bcir/gem/delta_chain.py`; and anything they share with the full chain: `realize._DISCOUNT` / `_relax_column`, `streampack.step_records` / `double_buffer`, the StreamPack encoder's contract functions, the verifiers' units) | `python tools/perf/check_delta.py` (every delta link against the chain from scratch, the forged plans and packs, the malformed deltas); after changing a law or code a fault anchors into, `python tools/testing/red_sweep.py --faults tools/testing/faults/delta.json` |
| The K_BCIR planner and its native twin (`bcir/kbcir/realize.py`, `bcir/kbcir/realize_reference.py`, R9 in `bcir/verify/__init__.py`, `bcir/abi/planner_abi.py`, `runtime/c/bcir_kplan.*`) | `python tools/c/check_planner.py` (the compact planner against the reference and the C twin, the malformed records, R9's forgeries), `bash tools/c/check_runtime.sh`; after changing a law or code a fault anchors into, `python tools/testing/red_sweep.py --faults tools/testing/faults/planner.json` |
| The EFT dispatch's hazard frontier (`bcir/gem/concurrency.py`: `hazard_frontier`, `_frontier_predecessors`, `_with_fences`; `schedule.phase_frontiers` and its readers `schedule_eft`, `EftPlacer`, `overlap.optimize_scheduled`) | `bcir/tests/test_hazard_frontier.py` (the closure against the full DAG, every placement and trial slot for slot, the sweep's plan) and `python tools/perf/gemplus_baseline.py --compare --group planner` (`optimize_scheduled.edges.512` at 511); after changing code a fault anchors into, `python tools/testing/red_sweep.py --faults tools/testing/faults/frontier.json` |
| Transport replay (`bcir/telemetry_replay.py`: the envelope log, its seal and its replay through the intake) | `bcir/tests/test_telemetry_replay.py` (capture and replay, the ring's overwrites as gaps, each tamper case refused by its own law, the C twin's intake on a replayed log); after changing a law or code a fault anchors into, `python tools/testing/red_sweep.py --faults tools/testing/faults/replay.json` |
| The before/after audit (`tools/perf/ab_audit.py`: its graders `grade_harness` / `grade_audit` / `grade_rows`, `merge_rounds`, the child's rows) | `bcir/tests/test_ab_audit.py` (each regression class refused, the honest version passed, the child and two-tree paths run over the `selftest` row) |
| The GEM+ harness's measured floors (`tools/perf/gemplus_baseline.py`: `Metric.floor_key`, `floor_violated`, `emission_floor` and the per-row floor helpers; `bcir/kbcir/provenance.py`'s `rendered_stream` / `fnv_chain`; `bcir/performance_audit.py`'s `AUDIT_FIXTURES`; `runtime/c/test_kplan.c --bench-floor`) | `bcir/tests/test_gemplus_floors.py` (each floor held to the work it stands for; the roadmap's §0.3 list pinned to the harness) and `python tools/perf/gemplus_baseline.py --compare --group <group>` for the groups touched (it exits 1 when a value is past its floor); after changing code a fault anchors into, `python tools/testing/red_sweep.py --faults tools/testing/faults/floors.json` |
| The build (`CMakeLists.txt`, `cmake/**`, `CMakePresets.json`, `runtime/manifest.json`, `runtime/*/CMakeLists.txt`, `tools/build/**`, BCIR Make's `bcir/make/**`), a migrated gate section (`tools/c/sections/**`, the manifest's `sections`, `variants`, `kernels` and `delegated`, `runtime/c/kernels/**`, `tools/build/mutate.py`, `tools/build/sanitizer.py`, `tools/build/emit_kernel.py`), or any new/moved/renamed `runtime/c/*.c`, `runtime/cpp/*.cpp`, fuzz target or harness | `python tools/build/manifest.py --check`; `cmake --preset gcc && cmake --build --preset gcc && ctest --test-dir build/cmake-gcc -L build -j 2 && ctest --test-dir build/cmake-gcc -L section -j 2`, the same with the `clang` preset, and the `fuzzer` preset's `ctest -L fuzz` on Clang (the `cmake-build` CI job); `bash tools/c/check_runtime.sh` when a section or the gate changed; `python -m bcir.tests.run_all --tier quick -j 2` (`test_build_manifest`, `test_make`, `test_make_run`, `test_make_rails`, `test_make_twin`); `ctest -L build` runs BCIR Make's own gate (`build-make`, `tools/build/make_gate.py`), the twin's parity over its generated corpus (`build-make-parity`) and the pins (`build-pins`) |
| Security-assurance rails (`tools/security/**`, `.gitleaks.toml`) | `python tools/security/scan_secrets.py`, `python tools/security/audit_dependencies.py`, `python tools/security/audit_tool_boundaries.py`, `python tools/security/run_decoder_campaign.py`, `python tools/security/run_malformed_differential.py`, `python tools/security/independent_review.py --self-check` |

For IR changes outside the training corpus, run the relevant gate:

```bash
# bcir/ (the oracle) -- no third-party deps:
python -m bcir.tests.run_all

# runtime/c + runtime/cpp (the C rails and the seam) -- CMake over runtime/manifest.json:
cmake --preset default && cmake --build --preset default && ctest --preset build

# mlir/ (the dialect law) -- needs libmlir-NN-dev + llvm-NN-dev (+ llvm-NN-tools, mlir-NN-tools):
bash tools/wsl/tblgen_check.sh        # ODS generators
MLIR_DIR=/usr/lib/llvm-NN/lib/cmake/mlir cmake --preset mlir -DBCIR_REQUIRE_LIT=ON
cmake --build --preset mlir --target bcir-opt
ctest --preset mlir                   # (the label `mlir`, two workers)
                                      # IRDL projection, ODS examples, passes, bytecode, and the
                                      # lit suite: every fixture's RUN lines (mlir/lit.cfg.py)
```

Some training scripts intentionally skip when optional tools such as `llvm-as`,
`opt`, `llc`, `lli`, `mlir-opt`, or `llvm-bolt` are not installed. A clean skip
is acceptable only when the script says the tool is optional for that check;
missing required fixtures or manifest drift should fail the contribution.

## Future helper scripts

If generated indexes or manifests grow beyond the current checked-in scripts,
prefer adding explicit repository-root tools such as
`training/llvm/tools/generate-example-index.sh` or
`training/llvm/tools/verify-generated-indexes.sh`. New scripts should be
executable, documented in `training/llvm/tools/README.md`, fail closed when
required fixtures disappear, and be wired into CI when they protect repository
health.

## LLVM training dataset stability

The files under `training/llvm/dataset/` describe a small curated evaluation
set exported from tracked exercises and grading manifests. Do not describe or
expand it as a scaled fine-tuning corpus. Generated JSON Lines files are build
artifacts and stay out of version control unless maintainers intentionally
publish a versioned release snapshot.

Treat the dataset contract as an API:

- **IDs are permanent.** Once an exercise ID is exported, do not rename, reuse,
  or renumber it. Retire an exercise explicitly rather than assigning its ID to
  different content.
- **Semantic changes require an export-version decision.** Changes to the task,
  accepted answer kind, required artifacts, verification behavior, rubric, or
  split meaning must be reviewed for a schema/export version bump. Editorial
  fixes that do not alter meaning still change content checksums and should be
  called out in review.
- **Solutions cannot silently change scoring behavior.** A reference-solution
  update must be accompanied by review of the declarative checks and points.
  If the accepted behavior changes, update the rubric intentionally and make
  the compatibility impact explicit.
- **Provenance and licensing are mandatory.** Every exported record must retain
  repository-relative source and manifest paths, source-lineage/leakage data,
  and an SPDX license identifier backed by the repository license.
- **Splits are curated, not random.** Assign new exercises in
  `training/llvm/dataset/splits-v1.json` by concept family and source lineage.
  Prompt templates, generated variants, and exercises derived from one seed
  belong to one indivisible leakage group and cannot cross evaluation splits.

After changing any numbered exercise, autograder manifest, split assignment, or
dataset tool, run:

```sh
python3 training/llvm/tools/verify-exercise-manifests.py
python3 training/llvm/tools/verify-dataset-export.py
```

## Grader and dataset contribution requirements

Changes to numbered training exercises or evaluation tooling must preserve the
closed-loop contract:

- **Exercise manifests:** every numbered prompt has exactly one schema-valid
  manifest. Prompt, solution, artifact, tool, minimum-version, timeout,
  determinism, difficulty, license, and tool-absence fields must be accurate.
- **Scoring rubrics:** every check has a stable ID, dimension, deterministic
  pass/fail condition, and explicit points. Points sum exactly to the manifest
  score. Skipped optional checks earn no points and reduce score confidence.
- **Dataset provenance:** exports retain repository-relative source and manifest
  paths, SPDX license, source lineage/leakage group, split assignment, exporter
  identity, and SHA-256 checksums. Never mix unrelated or externally sourced
  material without documenting its license and lineage.
- **Stable IDs:** exercise IDs, exported IDs, leakage-group IDs, and published
  check IDs are append-only API identifiers. Do not renumber or reuse them;
  retire obsolete entries explicitly and review schema/version implications.
- **Grader self-tests:** reference answers must earn full raw scores with the
  required toolchain, partial fixtures must demonstrate nontrivial partial
  credit, malformed attempts must fail safely, and deterministic export tests
  must remain byte-identical.
- **Held-out isolation:** model-visible evaluation bundles use solution-free
  export/preparation paths. Reference content and `*.solution.*` siblings may be
  used by trusted oracle/self-test code only, never supplied to the evaluated
  model.

Required integration checks for such a change are:

```bash
python3 training/llvm/tools/verify-exercise-manifests.py
python3 -m unittest discover -s training/llvm/autograder/tests -p 'test_*.py'
python3 training/llvm/tools/grade-exercises.py --self-test --format json
python3 training/llvm/tools/verify-dataset-export.py
```

# Repository map for agents

This repository contains **two separate things**. Do not conflate them.

## 1. The BCIR IR (the project) — `bcir/` + `mlir/`

The IR is realized as two cooperating trees:

| Path     | What it is |
|----------|------------|
| `bcir/`  | the **executable conformance oracle** (Python, dependency-free, runnable today): the K_BCIR optimizer, GEM hydration/execution, M5 event transduction, ROP/MAP front-ends, LLVM lowering (AOT clang + JIT lli), the data-DNA telemetry loop, and the R1–R25 verifier reference |
| `mlir/`  | the **IR law**: the TableGen/ODS dialect family, the **compiled `bcir-opt`** (`lib/BCIRDialect.cpp` + `tools/bcir-opt.cpp`), and the pure-data **IRDL projection** |

The Python package is the runnable conformance reference for the MLIR dialect law
(see [`docs/PARITY.md`](docs/PARITY.md)); they must agree. `tools/` holds the
validation scripts (tblgen / IRDL round-trip / build + check `bcir-opt`).

> History: an earlier C++ skeleton (`ir/surface`, `ir/core`, `ir/llvm`,
> `ir/runtime`) was the first milestone. It has been **retired** — its semantics
> are subsumed by the `bcir/` oracle and the compiled `mlir/` dialect. The repo is
> now a single tree (see `docs/BCIR_Repo_Structure.md`).

## 2. Database engine and training corpus

BCIR owns the [database toolkit](database/README.md). Modular AI owns the
[coding corpus](https://github.com/Mecca-Research/Modular-AI/tree/main/coding),
its data-backed tests and the Unicode studies. BCIR's default training recipe
reads tracked Markdown under docs and database. Modular AI CI assembles the
complete historical training tree in a temporary checkout for full training.
Keep these dependencies one-way. BCIR must build without downloading data.
Interpret historical training paths relative to that assembled checkout.

## Where to work

**The next build phase starts at the master roadmap's §11, item 1**
([`docs/BCIR_MASTER_ROADMAP.md`](docs/BCIR_MASTER_ROADMAP.md)): the interface phase that §3.4
sizes. IF-1 (the real-world ASN.1 grammar corpus), IF-2 (the front-end refusals its census found)
and IF-3 (schema-driven random values: `bcir/asn1/generate.py` held to the constraint checker
`bcir/asn1/admit.py`, and the every-rule, every-rail differential whose census in
`bcir/tests/test_asn1_random_values.py` is IF-4's work list) have landed, and so has IF-4; IF-5,
IF-6 and IF-7 have landed too. ABNF (IF-12) has landed as the ten slices of the interface roadmap's
§3.1 (`bcir/frontends/abnf/`, its corpus `tools/abnf/corpus.py` and qualification
`tools/abnf/qualify.py`, GSER `bcir/asn1/gser.py`, the BCIR-GEN import `native.py`); IF-14 (XDR),
IF-15 (CBOR, CDDL), IF-16 (Protocol Buffers), IF-17 (XML 1.0) and IF-18 (MessagePack, SDXF) have
landed in `bcir/formats/`, and IF-11 (the contract registry and native BCIR JSON frontend) in
`bcir/contract/`; Stage E's IF-19 (the cryptographic provider contract, `bcir/crypto/`, gated by
`tools/crypto/vectors.py` and `tools/crypto/constant_time.py`) has landed too, and IF-20 (X.509 and PKIX path
validation, `bcir/pkix/`, gated by `tools/pkix/conformance.py` over x509-limbo and NIST PKITS), IF-21 (CMS and
the PKCS formats, `bcir/cms/`, gated by `tools/cms/interop.py` against OpenSSL), IF-22 (S/MIME 4.0 over MIME,
`bcir/smime/`, gated by `tools/smime/interop.py` over RFC 9216, RFC 4134 and OpenSSL) and IF-23 (TLS 1.3 as a
sans-I/O engine, research-grade, `bcir/tls/`, gated by `tools/tls/interop.py` over RFC 8448 and OpenSSL; what an outside reviewer needs is `docs/security/TLS13_REVIEW_PACKET.md`); Stage F's
IF-24 (packet and name codecs as ECN modules, `bcir/net/`, gated by `tools/net/captures.py` over tcpdump's
captures, dpkt and dnspython) and IF-25 (HTTP/1.1 on IF-12's grammar, `bcir/net/http.py`, and the hosted
transports and io_uring, `bcir/hosted/net/`, gated by `tools/net/transports.py` against curl and OpenSSL) have
landed; IF-8's comparator harness (`tools/compare/compare.py` over `bcir/compare/`, CI `compare-harness` on both
host classes) runs the comparators of `tools/compare/pins.json` beside BCIR's codecs, asn1c's octets equal to BCIR's on every rule both encode, and asn1scc on x86-64 over bounded twins of the schemas; IF-9's general-serialization record (`docs/research/BCIR_IF9_GENERAL_SERIALIZATION_2026-12-20.md`, written by `tools/compare/claims.py` from both host classes' jobs) has landed, and so have its telecom workload (`bcir/compare/telecom.py`: S1AP from asn1c's pinned checkout, BCIR's and asn1c's typed handlers held to the oracle's fold, measured in `docs/research/BCIR_IF9_TELECOM_S1AP_2026-12-20.md`) and its ITS workload with signatures (`bcir/compare/its.py`, one OpenSSL verifier for both codecs, measured in `docs/research/BCIR_IF9_ITS_SIGNED_2026-12-20.md`), and its certificate workload (`bcir/compare/certs.py`: Mozilla's roots through cgen's DER decoder with `wide` INTEGERs against OpenSSL's `d2i_X509` and `X509_verify`, identical verdicts), and selected-field access is a metric of its own (`schema.SELECT`, the drivers' `select` mode); IF-10's H1, H3 and H4 have landed (`bcir/compare/jsonfmt.py`, measured by `tools/compare/jsonfmt.py` into `docs/research/BCIR_IF10_COMPILED_JSON_2026-12-20.md` and `BCIR_IF10_INFERRED_CONSTRAINTS_2026-12-20.md`: schemaless `JsonValue` a STOP, its canonical identity a GO, inferred constraints a STOP), and so has H2 (its corpus contracts, `bcir/compare/jsondocs.py`, run in the harness as IF-9's JSON datasets; schema-bound a STOP, `docs/research/BCIR_IF10_SCHEMA_BOUND_JSON_2026-12-20.md`), every hypothesis decided; IF-13 (CSN.1, `bcir/frontends/csn1/`, its corpus fetched by `tools/csn1/corpus.py` and held in CI's
`csn1-corpus` job against TS 44.060, TS 24.008 and osmo-pcu's published results) completes Stage D. The foundation phase that §3.1 sizes follows it, beginning with Unicode UC-1, and then the
driver order resumes. §3.2 says what
sends work back to drivers; §3.3 says how the database, Unicode and the laboratory become one
system. Read `.claude/context/BCIR_DIGEST.md` first.

- Changing the IR semantics/optimizer → `bcir/` (with parity in `mlir/`).
- Finishing the ASN.1 compiler backend, the peer notations and formats, the cryptographic
  standards or networking (IF-n) → [`docs/BCIR_INTERFACE_PHASE_ROADMAP.md`](docs/BCIR_INTERFACE_PHASE_ROADMAP.md)
  §3. ASN.1 code is in `bcir/asn1/` (the generated-C backend is `cgen.py`; its X.690 rule, DER out
  and BER in, `cgen_der.py` over `runtime/c/bcir_asn1.c`; a generated codec named in a selection
  certificate, `realization.py`; the CLI `tools/asn1/cli.py` over `tool.py`, and the bit-layout report
  `layout.py`; the security-regression corpus `runtime/c/security-regression/`, gated by
  `tools/c/security_regression.py`; X.697's encoding instructions, `jer_instructions.py`; when two schemas are
  one, `identity.py`; a refusal that shows a value cuts it, `value_shown`, as `bcir/refusals.py` does outside ASN.1. X.692's codec is
  `ecn_notation.py`, `ecn_defined.py`, `ecn_generated.py`, `ecn_structure.py` and `ecn_spec.py` for what a specification
  says, `ecn_plan.py` for what it decides, `ecn_codec.py`, `ecn_builtin.py`, `ecn_mappings.py`, `ecn_transforms.py` and `cer.py`
  for the bits, and `bcir/net/packets.py` runs on it; its generated C is `cgen_ecn_codec.py`, the plan as tables, over
  `runtime/c/bcir_ecn_codec.c`, which encodes and decodes; the rail before it, `ecn.py`, `ecn_user.py`, `ecn_syntax.py` and their
  kin, writes only: R25 and the frame header (`BCIR-FrameHeader.ecn`, `ecn_plan.frame_header_codec`) stand on the codec, and
  nothing but that rail's own tests and `cgen_ecn.py` over `runtime/c/bcir_ecn.c` stands on it until the owner retires it; BCIR's own ECN extensions,
  outside X.692 and refused unless enabled, are `ecn_bcir.py`), its C twins in `runtime/c/`; the front end's C++ twins
  (PORT-9) are `runtime/cpp/bcir_asn1_front.cpp` and `bcir_asn1_lower.cpp`. The grammar corpus is
  `bcir/frontends/asn1/testdata/corpus/`: a front-end change that moves a census row reruns `python3 tools/asn1/corpus.py --sources DIR --fetch --update`,
  and one that moves a verdict on asn1c's compiler tests, or its words, `--exam DIR --update`, with a clause for each verdict that is not asn1c's.
  3GPP's specifications are in it by pinned digest and are never vendored (their reader is `spec.py` over `bcir/frontends/threegpp.py`),
  and so are ITU-T's and ETSI's modules, file by file (a source's `parts`; `test_asn1_bodies`); a module of an earlier edition is read with
  the form that its manifest entry names and with no other (`parser.EARLIER`);
  `python3 tools/asn1/codecs.py --sources DIR` holds the generated C of their protocols to the oracle, and of ITU-T's remote operations and TCAP and ETSI's ITS
  messages (a source of theirs that is not held is named there, with the reason); CI's `asn1-corpus` job runs both.
  Where each rule belongs -- on a ring, in IPC, between devices, in what is signed, in a shard of tokens -- is `placement.py`, whose
  record `python3 tools/asn1/placement.py --check` holds; a field read where it lies, without a decoder, is `views.py`. Review each corpus, test suite or comparator's license before use, and fetch by
  pinned digest where redistribution is unclear. ABNF is `bcir/frontends/abnf/` (the reader, resolution, the
  recognizer, and the corpus under `testdata/corpus/`, re-checked by `python3 tools/abnf/corpus.py
  --check`; `--sources DIR --fetch --update` after a change that moves a census row). No claim that ASN.1 is faster or smaller than
  another format passes outside a measurement record unless that roadmap's §4.3 rule holds.
- CSN.1 (IF-13) → `bcir/frontends/csn1/`: the reader (`notation.py`), the extraction from 3GPP's archives
  (`spec.py`), the reference codec (`codec.py`), the corpus with its pins, errata and supplement
  (`corpus.py`, `testdata/corpus/`) and the independent oracle (`independent.py`). The specifications
  are fetched by pinned digest, never vendored: `python3 tools/csn1/corpus.py --sources DIR --fetch --check`,
  and `--update` after a change that moves a census row. An erratum quotes the printed text and
  applies exactly as often as it says; a construction the reader does not know is a refusal, never a guess.
- Measuring BCIR against other codecs (IF-8, IF-9) → `tools/compare/compare.py` over `bcir/compare/`: the
  neutral schemas and value tapes (`schema.py`), each comparator's schema (`idl.py`) and driver
  (`drivers.py`) emitted from them, the paired ratio and §4.3's claim rule (`stats.py`). Pins live in
  `tools/compare/pins.json` (the CI cache key). A row that does not fold to the dataset's fold and write
  back its tape is no row, and a refusal outside the harness's `CENSUS` fails it.
- Building the grammar compiler, BCIR-GEN (GEN-n, migration rungs M0–M10) → [`docs/languages/BCIR_GENERATOR_ROADMAP.md`](docs/languages/BCIR_GENERATOR_ROADMAP.md)
  §4. The language is [`docs/languages/BCIR_GRAMMAR_LANGREF.md`](docs/languages/BCIR_GRAMMAR_LANGREF.md),
  the generated C's contract [`docs/languages/BCIR_GRAMMAR_ABI.md`](docs/languages/BCIR_GRAMMAR_ABI.md).
  - The Python reference is `bcir/gen/`, and its packaged grammars are `bcir/gen/grammars/*.bgr`
    (package data).
  - The C is emitted by `cemit.py`, never hand-written, and is held to the Python rail by
    `bcir/tests/test_gen_c.py`.
  - The independent oracle is `bcir/tests/gen_oracles.py`.
  - Faults: `tools/testing/faults/gen.json` and `gen-c.json`.
  - GL1–GL16 are candidate laws, not R-laws.
  - A Unicode profile waits for UC-n (GL13).
- Building the Unicode 17.0 database (UC-n) → [`training/UNICODE_ROADMAP.md`](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/UNICODE_ROADMAP.md)
  §10. Its paths are fixed in §5.5:
  - the rail under `database/tools/unicode/`;
  - the vendored, SHA-256-pinned UCD under `Modular-AI/coding/formats/unicode/`;
  - the one UAX #15 implementation in `bcir/hosted/training/unicode_normalize.py`, which
    `database/` imports and never the reverse;
  - the DER record in `bcir/asn1/` (UC-8).

  Gate: `verify_unicode.py` beside `verify_database.py`. Faults:
  `Modular-AI/ci/faults/training-unicode.json`. `unicodedata` is restricted to an explicit version-checked import with exact source parity
  and to the differential oracle in Modular AI.
- Building the small-language-model laboratory (SLM-n) → [`training/SLM_ROADMAP.md`](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/SLM_ROADMAP.md)
  §6. Each slice names the UC-n it needs; nothing starts before UC-3. Its check groups are sections
  of `verify_unicode.py`, and its faults go in `Modular-AI/ci/faults/training-slm.json`.
- Joining the database, Unicode and the laboratory into one system, or defining the AI workloads'
  OS processes and their IPC (AIS-n) → [`docs/BCIR_AI_SYSTEM_ROADMAP.md`](docs/BCIR_AI_SYSTEM_ROADMAP.md)
  §6. Its slices start after the foundation phase's exit. Each engine a service runs gets an IR-side
  twin whose parity gate lives corpus-side, so the one-way corpus law holds.
- Porting an oracle module to C or C++ → [`docs/research/BCIR_NATIVE_PORT_AUDIT_2026-11-09.md`](docs/research/BCIR_NATIVE_PORT_AUDIT_2026-11-09.md).
  What runs on a target, in a driver or on the artifact path goes to C (`runtime/c/`). The hosted
  toolchain goes to one C++23 library behind a C ABI façade (`pmr` arenas, `std::expected`, no
  exception across the façade), and its plans are re-checked by the C and MLIR verifiers. Do not
  move existing C to C++, and do not add a fourth copy of an algorithm that already has a C twin
  and an MLIR pass.
- Expanding the verified C subset (CSUB-n) → [`docs/research/BCIR_C_SUBSET_AUDIT_2026-11-10.md`](docs/research/BCIR_C_SUBSET_AUDIT_2026-11-10.md)
  §4. Each rung lands on both rails, the Python front end (`bcir/frontends/cfront/`) and the C
  twin (`runtime/c/bcir_cfront.c`, `bcir_cpp.c`), with a Clang-equivalence witness. R18 (no
  recursion) and the fallback boundary for vector code stay as they are.
- Changing the IR law (ops/types/attrs) → `mlir/` (validate with `tools/` and the `mlir` preset's
  `ctest -L mlir`, whose lit suite runs every fixture's RUN lines as written: `mlir/lit.cfg.py`).
- Writing/curating training material → `Modular-AI/coding/<subject>/` (compiler material: `Modular-AI/coding/llvm/`).
- Changing what the IR trains on → the corpus recipe `tools/models/configs/bcir-corpus-860k.json`
  and the rail `tools/models/train_rail.sh` (CTest `train-corpus`, label `train`, `BCIR_TRAIN_STEPS`;
  BCIR Make's task `train.corpus`; the qualification job), whose witness `tools/models/train_rail.py`
  holds `train.corpus.unselected` at 0 -- the corpus itself stays in Modular AI, read as data (§2).
- Adding or moving a C/C++ source → `runtime/manifest.json` (the one source list; CMake reads it,
  `tools/build/manifest.py --check` holds the gates and harnesses to it) → [`docs/BCIR_BUILD_ROADMAP.md`](docs/BCIR_BUILD_ROADMAP.md).
- Changing a migrated runtime-gate section → its `tools/c/sections/<name>.sh` (BCIR Make runs that
  one file as a task whose verdict the gate shows, and the `c-section-<name>` CTest entry runs it too;
  `build-section-parity` proves BCIR Make's and CMake's builds agree).
- Changing a fault-injection witness, an optimisation sweep, a C11 build or a sanitizer build → the
  manifest's `variants` (one spelling of each injected fault, applied by `tools/build/mutate.py` for
  BCIR Make and CMake alike; one sanitizer predicate, `tools/build/sanitizer.py`).
- Changing a test of C the Python oracle emits (the E-series kernels) → the manifest's `kernels` and
  its driver under `runtime/c/kernels/` (one writer, `tools/build/emit_kernel.py`, for BCIR Make
  and CMake alike).
- Adding a gate `tools/c/check_runtime.sh` calls that builds its own binaries → the manifest's
  `delegated` (its own CTest entry; the gate calls it under `BCIR_SKIP_DELEGATED_GATES`, M16).
- Building the decode or train kernels (`bcir_decode.c`, `bcir_train.c`, `test_decode.c`) anywhere → pass
  `-ffp-contract=off` beside the source (M17 holds the manifest's units, the gates and the Python builds).
- Building the decoder's units (`bcir_models`) for a time you record or ship → take their flags from the
  manifest through `bcir.toolchain.unit_options`, never spelled beside your own (M18: on x86-64 the
  JCC-erratum mitigation, an option only x86 compilers know, held in the manifest and the three speed builds).
- Writing a driver's documents, code or tests → public sources only, cited (the Sources rule in
  [`docs/kernel/BCIR_DRIVER_KERNEL_ROADMAP.md`](docs/kernel/BCIR_DRIVER_KERNEL_ROADMAP.md) §8.3); nothing
  from material distributed under confidentiality terms enters the tree, a commit message or a PR.
- Program transformation (PTS-n), reflection (RFL-n), the network layers (NET-n), federated
  memory (FMEM-n), the virtual environment and sandboxing (VENV-n) or the benchmark program
  (BENCH-n) → [`docs/BCIR_LANGUAGE_AND_SYSTEMS_ROADMAP.md`](docs/BCIR_LANGUAGE_AND_SYSTEMS_ROADMAP.md).
  All proposed; none starts before IF-4 to IF-6, and its §6 order is a suggestion the owner has not
  yet accepted. Its §6.1 records the phase after the interface phase by the owner's direction: serialization
  and compilation without a parser, then native code generation measured against LLVM and MLIR. Nothing of
  it is built.
- Architecture → [`docs/BCIR_Repo_Structure.md`](docs/BCIR_Repo_Structure.md).

## Non-negotiable pre-PR validation

Do not commit, push, or open/update a PR merely because the default local Python
suite passes. Read [`.github/workflows/ci.yml`](.github/workflows/ci.yml), map the
affected jobs, and run the relevant checks available on the development host.
Use GitHub Actions for unavailable operating systems, Python versions, and native
architectures. A pass on a different environment is not equivalent evidence, and
resource-constrained workstations must not emulate ARM to manufacture it.

During iteration, focused tests are appropriate. Before a commit or PR update:

On the local development workstation, serialize heavy gates and cap parallel work
at two workers. Use `-j 2` for the Python runner,
`CMAKE_BUILD_PARALLEL_LEVEL=2` for builds (the presets in `CMakePresets.json` already say two), and
`-DLLVM_TRAINING_LIT_JOBS=2` for the LLVM-training aggregate. Do not run the
Python, C sanitizer/fuzzer, model, LLVM-training, or MLIR gates concurrently.

1. Run focused regressions and the bounded complete quick oracle locally. Run
   broader local gates only when the host and resource budget support them.
2. Judge the change on the newest LLVM/Clang/MLIR 23, Node 24 and Python 3.15 as well as
   on the CI-default Clang 18 / GCC 13 / Python 3.12 (the declared floor is 3.11):
   `python3 tools/local/latest_toolchain.py status`, then `bash tools/local/check_latest.sh`
   ([`.claude/skills/bcir-latest-toolchain`](.claude/skills/bcir-latest-toolchain/SKILL.md)).
   A Clang-18-only pass is not evidence about 23, nor a 3.12-only pass about 3.15.
3. Delegate the full Python/differential/fuzz, C runtime/model, LLVM training,
   MLIR, Windows, and native ARM matrix to GitHub Actions as appropriate.
4. Treat hardware-only validation that neither the local host nor CI provides as
   an explicit, documented skip. Never hide it or replace it with unsafe emulation.
5. Confirm tests leave tracked files unchanged and run `git diff --check`.
6. After publishing, wait for the full Actions run and fix every failure before
   handing off the PR as complete.

The command inventory and tool-gated rules live in
[`CONTRIBUTING.md`](CONTRIBUTING.md#required-pre-pr-ci-equivalence-gate).

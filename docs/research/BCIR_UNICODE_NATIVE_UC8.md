# Compiling Unicode 17 for BCIR through UC-8b

The [Unicode contract](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/UNICODE_LANGREF.md) and the
[merged implementation in #846](https://github.com/Mecca-Research/Binary-Correspondence-Intermediate-Representation/pull/846)
define the output. Use the native path for repeated work over an admitted
generation. Use the existing Python path as the control and for publication.
The measurements below cover host preprocessing. No model was trained.

## Build and reproduce

Use a little-endian Linux host with Python 3.11+, CMake 3.21+, a C11/C23
compiler for the runtime and BCIR driver, and a C++23 compiler for the
hosted solver. Run these from the repository root, in order.

```sh
export CMAKE_BUILD_PARALLEL_LEVEL=2
python3 training/tools/unicode/native_build.py --out build/unicode-native --opt O3 --shift 6
python3 training/tools/unicode/verify_native.py --built build/unicode-native
python3 tools/testing/red_sweep.py --faults tools/testing/faults/unicode-native.json
python3 training/tools/unicode/verify_unicode.py
python3 training/tools/unicode/bench_native.py --output build/uc-grid.csv
python3 training/tools/unicode/bench_native.py --components --output build/uc-components.csv
```

Choose fresh destinations. The build publishes only after it has checked
the compiled helpers, type inventory, table admission and a named record.
The output includes the Unicode notice, source, compiler explanations,
attestations, library, table image, DER stream and receipt. Keep the
receipt with the build. A digest next to an executable only detects drift
against a trusted copy. Load only locally built or independently authenticated
code. CI uses `verify_native.py` without a directory to build from scratch.
The RED run recompiles each mutant and reads only previously generated data.

### Two compiler paths and one runtime

- [#836](https://github.com/Mecca-Research/Binary-Correspondence-Intermediate-Representation/pull/836)
  supplies the BCIR C subset, its native compiler, and the hosted C++23
  conventions. [The driver](../../database/tools/unicode/native_build.py)
  compiles the page selector and pair hash with `compile_unit` and records
  the K_BCIR plans. CMake builds `bcir-cc` from the manifest unless
  `--bcir-cc` names an existing trusted build. The driver checks all six
  C translation units against the BCIR verifier and records their hashes.
  DER traversal uses an explicit stack to satisfy R18. Compare the emitted C from
  both compilers to the input functions at 1,114,112 points and as many
  multiplicative hash keys. The target in the plan describes the cost
  model. The host C/C++ compilers generate the actual machine code.
- [The C++23 compiler](../../runtime/cpp/bcir_uc_compiler.h) lowers the
  range directory and fits byte-pair rules with the solver's injected
  allocator and error handling. An allocation failure leaves the output
  untouched. The PORT-9 census and Python ASN.1 front end must produce the
  same inventory for all 29 types in [BCIR-Unicode](../../bcir/asn1/BCIR-Unicode.asn1).
  This is a Unicode compiler using BCIR's C subset and the host C++ toolchain.
- The [C ABI](../../runtime/c/bcir_unicode.h) and [BPE ABI](../../runtime/c/bcir_uc_bpe.h)
  work for C and C++ callers. The freestanding kernels use caller storage.
  The hosted adapter allocates output and scratch space and checks registry
  bindings. The Python reference stays available without a compiler or a
  dynamic library. The corpus imports the IR in one direction only.

## Coverage of the merged slices

| Slice | Compiled operation | What must agree |
|---|---|---|
| UC-1, UC-2a | Verify the input hash, index each 15-field UnicodeData row, match First/Last endpoints and properties, check age coverage and combining class against the table. Keep source offsets. | 40,555 spans covering 299,382 points including surrogate source rows. Text decoding refuses surrogate scalars. |
| UC-2b | Scope the alias key before binary search. Intern script extensions, case rules and flags. Store block and age at change points. | Alias namespaces, 346 blocks, age endpoints, scripts, combining classes and both property limbs. |
| UC-3a/b | Compile sorted ranges and variable-length pools once per admitted generation. Bind the image and records as separate resources. | Generation, break pins, image and DER hashes, extents, every indexed page, row order, missing records and R11 invalidation. |
| UC-4 | Quick check or full decomposition, stable canonical ordering, composition, Hangul, folding and NFKC_CF. | 400,680 normalization identities, 1,585 folds and 10,583 NFKC_CF mappings. Exercise long combining runs. |
| UC-5 | Index DUCET contractions by first scalar, handle discontiguous matches, shifted and ordinary keys and implicit weights. | 208,040 ordinary and 229,830 shifted keys from the two SHORT suites, plus 60 non-scalar refusals. |
| UC-6a | Internal and LTR skeletons, script intersections, digit sets and restriction levels. | 6,565 confusable mappings and identifier witnesses. The LTR contract still rejects unsupported directionality. |
| UC-6b | Nontransitional IDNA, optional checks and bounded Punycode. | 6,391 IDNA rows plus 32 flag combinations on edge cases. A failed candidate is diagnostic only. |
| UC-7 | Clean corpus text, normalize NFC+LF, compute lexical revision 2 text, fit merges and compile immutable pair ranks. | Exact prepared corpus, vocabulary, IDs, digest, train split and batch replay. Preserve the first rank on duplicate pairs. |
| UC-8a | Index records by scalar. Read borrowed component spans and re-emit the pinned DER stream. | Reconstruct 2,285 records across the 41-column projection, including missing optionals. Strict DER rejects indefinite encodings. Explicit BER mode rewrites lengths subject to the same DER hash. |
| UC-8b | Carry partial UTF-8, significant units, parity and grapheme state across chunks. | Both coordinates at every cut of 766 grapheme and 1,944 word vectors, 17,346 byte splits and byte-at-a-time feeds. |

The offline Python validators still own file acquisition, grammar validation,
the profile join and database publication. This preserves the older generation
readers. The compiled image is a derived index. Its coverage of scalar
properties does not grant a database row outside the admitted Latin stage.
The native source scanner consumes preverified, pinned UnicodeData bytes.
It does not admit new source grammars or publish a database.

## Binding and training

```python
from pathlib import Path
from bcir.hosted.training import BytePairTokenizer
from bcir.hosted.training.unicode_native import NativeUnicode, library

def load_generation(directory: Path, trusted_image_sha256: str):
    lib = library((directory / "libbcir_unicode.so").resolve())
    return NativeUnicode(lib, (directory / "unicode.bin").read_bytes(),
                         trusted_image_sha256, (directory / "records.der").read_bytes())

def train_vocabulary(engine, documents):
    model = BytePairTokenizer.train(documents, vocab_size=388, native=engine)
    encoder = engine.tokenizer(model)
    return model, [encoder.encode(text) for text in documents]
```

Pass the same `native=engine` to `prepare_corpus` and
`token_source_from_corpus`. Keep the original training split policy.
Use `engine.boundaries(chunks, kind="word")` for byte chunks. Results are
scalar and byte offsets in **the input of that call**. Rebind after an
R11 change. An old tokenizer must fail even on the ASCII shortcut.

The generation is `g-10d1b427d12456d1`. For shift 6 the expected image
SHA-256 is `043430c6f58cdadec68f45e4931f415530ceb4bf2cde7659c695f4ea99f7c1fc`.
Other layouts have different digests. The image header holds the full
generation, independent break pin and DER digests. The receipt also binds
the compiler and image. Full hashes control admission. The short resource
generation counters track changes during execution. Range search uses
shift 0. Shifts 4 through 12 select a page of 16 to 4,096 scalars. One
word names a uniform row or points to a dense leaf. The C reader checks
all leaf entries against the ranges before dispatch. No hardware-specific
instruction set is required.

The C ABI caps text calls at 2²⁴ input bytes and 2²⁴ output words. The
hosted fit caps the total normalized bytes at 2²⁴, vocabulary at 65,535
and work at a configurable budget. Separators prevent cross-document
merges. Every eligible pair is charged independently of hash iteration.
Special IDs cannot appear in native merge rules. Legacy unversioned
tokenizers remain on their original path. The native API refuses stale,
malformed or over-budget requests. Discard partially written caller buffers
on error and restart a failed stream.

## Host measurements

The [compiler sweep](uc8-native-grid.csv) contains 476 rows. The
[component runs](uc8-native-components.csv) add 14. Each row includes
the sample count through its seven timing columns, calls per sample,
median and interquartile range in nanoseconds. The
[benchmark](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/tools/unicode/bench_native.py) checks complete
outputs before timing. These are warm, single-process measurements on a
shared AMD EPYC 9V74 vCPU with GCC/G++ 14.2 and CPython 3.12.16.
Compilation, table admission and model steps are outside the timed loops.
All native timings include Python calls through the C ABI. CPU clocks and
placement were uncontrolled.

### Compiler and registry layout

For each of `-O2`, `-O3` and `-Os`, measure binary search and all nine
page shifts. The two repeated fixtures are 9,800 ASCII bytes of code and
10,300 UTF-8 bytes with combining marks, mixed scripts, emoji and CRLF.
A score below sums one median for each of NFC, cleaning, lexical
normalization, word and grapheme segmentation. Forced full NFC is a
separate diagnostic. The score is a workload assumption, not a latency
measured in one fused call.

| Selection | Flags and shift | Image bytes | Sum of medians |
|---|---|---:|---:|
| Lowest image size | O3, 0 | 6,978,432 | 6.122 ms combined |
| Smallest paged image | O3, 7 | 7,415,168 | 4.433 ms combined |
| Lowest ASCII score | O2, 5 | 7,455,488 | 2.707 ms ASCII |
| Lowest mixed and combined scores | O3, 9 | 7,515,520 | 1.669 ms mixed, 4.408 ms combined |
| Next combined configuration | O2, 10 | 7,625,856 | 4.418 ms combined |
| Reproduction default | O3, 6 | 7,417,216 | 4.841 ms combined, 4.650 ms repeat |
| Generic C helpers | O3, 6 | 7,417,216 | 4.823 ms combined |

An identical default run at the end shifted individual medians by up to
11.9%. The first three combined scores are close. Keep the conservative
64-scalar default and use `--opt O3 --shift 9` as a mixed-text candidate
for a new host. Recheck shifts 7 and 10 under the actual memory budget.
The generic comparison does not establish a speed advantage for the
emitted immediates. Pages clearly helped repeated property work. For
example, mixed lexical normalization fell from 518 to 190 µs and mixed
NFC from 411 to 153 µs at the default versus range search. Returning
each boundary to Python accounts for work beyond scalar classification.

| Operation | Python median | Native O3 shift 6 median |
|---|---:|---:|
| ASCII word breaks | 12.002 ms | 0.881 ms |
| Mixed word breaks | 6.473 ms | 0.633 ms |
| Mixed grapheme breaks | 4.804 ms | 0.710 ms |
| Mixed lexical normalization | 3.314 ms | 0.190 ms |
| Mixed NFC with quick check | 3.418 ms | 0.153 ms |
| Mixed NFC with full decomposition forced | 2.794 ms | 0.144 ms |
| UnicodeData range index | 199.654 ms | 19.002 ms |
| Ordinary / shifted key, 824 bytes | 277 / 285 µs | 57 / 54 µs |
| LTR skeleton, 1,024 bytes | 588 µs | 16 µs |
| ToASCII, one 27-byte domain | 29 µs | 6 µs |
| DER replay of the Latin stream | 1,277.9 ms | 3.19 ms |

Read each comparison within its contract. The NFC reference receives
an existing string and the native NFC kernel receives bytes. For ASCII,
the reference can return the same object in 135 ns while the C call
decodes and re-encodes in 39.7 µs. Keep the no-CR ASCII shortcut for
training. On the mixed fixture, the cost of quick checking can outweigh
the work saved. Both paths remain available. Source indexing compares
the same span endpoints after admission. Python validates field grammars,
while C checks a pinned stream, indexes the fields and joins ages.
Python DER replay builds typed objects. C reconstructs lengths and
checks the final bytes against a known generation. These last two rows
do not measure interchangeable general-purpose validators.

### Tokenization and training input

The 64 synthetic documents are independent. The fit uses minimum frequency
one to reach all six vocabulary sizes. The source timings include encoder
construction, document encoding, the manifest and one deterministic
batch. The comparison uses the v2 Python heap and the C++ fit with the C
encoder. The long fixtures below reuse their prepared native rank tables.

| Vocabulary | Python fit | C++ fit | Python source | Native source | ASCII passes / heap | Mixed passes / heap |
|---:|---:|---:|---:|---:|---:|---:|
| 264 | 6.13 ms | 0.54 ms | 1.55 ms | 0.92 ms | 128 / 184 µs | 272 / 352 µs |
| 276 | 17.24 ms | 1.04 ms | 2.13 ms | 0.87 ms | 186 / 237 µs | 341 / 414 µs |
| 292 | 30.86 ms | 1.60 ms | 2.00 ms | 0.90 ms | 256 / 411 µs | 384 / 454 µs |
| 324 | 53.88 ms | 2.47 ms | 2.25 ms | 2.24 ms | 255 / 619 µs | 535 / 445 µs |
| 388 | 75.32 ms | 4.02 ms | 3.28 ms | 0.75 ms | 381 / 701 µs | 954 / 474 µs |
| 516 | 92.55 ms | 5.02 ms | 3.62 ms | 0.79 ms | 590 / 692 µs | 1,463 / 426 µs |

Corpus preparation took 2.72 ms in Python and 1.24 ms on the native
path. Results vary by merge depth and document length. At 324 entries
the source medians nearly coincide. Measure the whole input path before
budgeting time for an experiment.

The measured strategy rows force each alternative. The default native
selector uses passes at 4,096 normalized bytes or more with at most 32
merges for mixed text or 256 for ASCII. Else it uses the indexed heap.
The size guard separates the measured short and long examples. It is a
heuristic, with no measured crossover at precisely 4,096. Override with
`engine.tokenizer(model, strategy="passes")` or `strategy="heap"`.
Changing the policy cannot change the IDs. Repeat the sweep on natural
training shards before adjusting the thresholds or attributing any
training-step speedup to the port.

## Interface and hardware follow-ups

[PR #838](https://github.com/Mecca-Research/Binary-Correspondence-Intermediate-Representation/pull/838)
is an independent interface branch. The [optional check](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/tools/unicode/check_interface.py)
passes this branch's ASN.1 module to that checkout's code generator. At
`7924f25dabf330bb809890fff98b1d98321f95d3` its generated IF-5b codec
decoded 2,285 records and reproduced the same DER bytes from both strict
DER and indefinite outer BER. Strict decoding rejected indefinite,
truncated and trailing data. This tests the integration without a
cross-branch import at runtime.

```sh
python3 training/tools/unicode/check_interface.py --tree ../if838 --records build/unicode-native/records.der
```

| Dependency | Experiment still open | Control |
|---|---|---|
| #838, BCIR-JSON formatting | Compile a JSON reader and writer from the same schema once the formatting and canonicalization rules land. Time scanning, typed conversion, hydration and emission separately. | Compare all projected columns, optional fields, exact rational values, negative inputs and the resulting DER hash. Keep benchmark CSV and the build receipt outside the wire protocol. |
| Driver, kernel and HAM | Price residency, page placement, cache and transfer costs. Compare fused UTF-8 and property loops, vector scans and hardware-specific peepholes under actual feature discovery. | Preserve scalar fallback, exact offsets and error outcomes. Gather counters per host before changing dispatch. |
| UC-9 | Remeasure script density, page sizes and joint statistics at each admission. Include shaping and bidi inputs for RTL, complex clusters for Brahmic scripts and Hangul. | Freeze the Latin control. Check the 4,096-record DER cap before expansion and version or partition the envelope. |
| UC-10 | Add Unihan, radical and stroke spaces, reserved tag 13, real sharding and full implicit-weight buckets. Revisit exact versus approximate lookup at measured scale. | Measure catalog ceilings and each ≤65,536-row shard, the byte cap and the full collation suites. |
| UC-11 | Reconcile every remaining block and release totals. Repeat the layout, provider and vocabulary comparisons over the full repertoire. | Require the full conformance battery and reconciled LangRef. |

## SLM-1 handoff after merge

Follow the [joint build order](../BCIR_UNICODE_DATABASE_SLM_ROADMAP.md)
and [architecture recipes](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/SLM_ROADMAP.md#7-evaluation).
Freeze v5 and the segmentation receipt. Replay the Python control, then
change only the input backend. Prove raw-to-normalized spans and token
alignment before feature ablations. Compare H1 for general text and state
size, B1 for technical loss and decode, and B0 for recall under identical
inputs. Keep architecture decisions separate from throughput on synthetic
documents. Database work and UC-9 onward can advance by priority on
separate inputs while SLM-1 uses the frozen generation.

# Intel CPU driver, Phase 1

Use this module explicitly in an assembled lab. The ordinary protected
reader, K_BCIR planner, training ABI and portable defaults are unchanged.
The driver accelerates fixed operations on a trusted catalog. It grants
no access to the catalog or its backing files. Do not accept native library
paths, row masks, feature flags, callbacks or plans from a request.

## Training

Use a process-local placement.Scheduler before creating the native pool.
Give each operation a key containing its shape, implementation revision and
model configuration. Supply a training-only probe which starts and joins
two threads in the current mask, including the caller, destroys its pool
and returns elapsed nanoseconds and a digest of the outputs. The pool
must honor the inherited mask. Place the entire measured worker lifetime
inside the activation context.

~~~python
scheduler = placement.Scheduler()
choice = scheduler.select(operation, trial)
with choice.activate():
    train_with_new_two_thread_pool()
~~~

On Intel Linux the scheduler compares the default first two allowed CPUs
to the first pair with different reported L2 groups, when that alternative
exists. The cache includes exposed features, mask, L2 groups and quota.
Each of four training samples runs in both orders across the probe, two
pairs per order. A changed result aborts calibration. Only three or more
wins and a median ratio of at least 1.05 permit moving. A changed host,
unavailable topology or inconclusive measurements leave the worker's
original CPU set alone. Affinity changes apply to the current thread and
its new workers only. The context restores the original mask on exit.
The scheduler never modifies the guest quota or other processes. Respect
the workload's existing worker limits when a probe is unavailable.

## Evidence

The hosted CMake library `bcir_intel_q15` lives in `runtime/c`.
The test adapter reads that library's sources and compile options from
`runtime/manifest.json` to build a shared object for ctypes.
Use the normal assembled tools import path. Without a kernel,
evidence.evaluate uses the grouped Python execution and existing distance
definition. To evaluate the native implementation on Linux, build in
a fresh private directory and pass the resulting handle explicitly.

~~~python
from intel_driver import evidence, scan

library = scan.Library(scan.build(private_directory))
(tier, tile), timings = scan.calibrate(library, open_samples)
kernel = evidence.Kernel(library, tier, tile)
answers = evidence.evaluate(reader, capture, queries, parse, predict, kernel=kernel)
~~~

Each calibration sample consists of a development Batch paired with
independent Python Ranking results. All available variants must pass
the same checks before the timing sweep. The medians include the Python
foreign-function call and exclude packing. Use a representative workload.
Build once at startup. Recalibrate on a new CPU or when shapes change.
Portable systems can omit the native library entirely.

Only exact, two-provider offline facts with top three and width 128 use
this path. The fused kernel borrows dense and structured Q15 bytes. It
processes at most eight questions and 16 or 32 admitted rows per tile.
It sums squared differences before top-three selection, breaks ties by
ascending row ID and reduces exact key support and conflicting values
over the whole admission. Local equality IDs preserve full string
equality. Only admitted metadata enters that mapping. It packs neither
a dense distance matrix nor the two spaces. The portable C,
AVX2, AVX-512VL, AVX-512F and AVX-512 VNNI paths have identical integer
contracts. Compiler CPU detection gates ISA entry points. VNNI uses
word products and a correction for wrapped 16-bit subtraction. A
signed 32-bit dot or lossy byte conversion alone cannot preserve the
full Q15 distance.

The wire envelope commits the original logical reference plan and
portable cost. The physical CPU path is measured separately. Each
batch plans, scores and fetches the union of the ranked rows inside a
live scope. After prediction it repeats the process and re-encodes the
entire canonical DER decision. The original envelope is internally
generated. There is no caller-supplied proof or persisted acceptance
bit. Both records must agree. The verifier still checks the original
capture, exact NFC fields and source spans. Final admission is live
even on null requests with a lookup. The optional six-state table is
restricted to immutable, single-candidate evidence features. Compile a
new table for a new checkpoint or schema.

Run the focused tests from the repository root with
`python -m unittest database.tests.test_intel_driver`.
The training fixtures, driver calibrations and performance records
belong in Modular AI.

## Phase 2

See the [Intel driver profile](phase2/README.md) for the Haswell and
HAM research register, optional projection unit, guarded timing choices,
native StreamPack preparation and scoped evidence engine.

## Phase 3

See [training and layout calibration](phase3/README.md) for tied-input
gradient cancellation, blocked backward projection, StreamPack lifetimes,
per-batch evidence reuse and measured compiler decisions.

## Phase 4

See [compiler calibration and arena reuse](phase4/README.md) for the
bounded transpose option, full-update comparison, cache-line pricing
and learned evidence refusal.

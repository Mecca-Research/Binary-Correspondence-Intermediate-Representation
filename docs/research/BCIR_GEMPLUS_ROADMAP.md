# GEM+ build roadmap

The build plan for GEM+, TMSAO certification, and the optimizer work behind them. Every slice
below names the measured numbers it must move, the comparative test that decides whether it
did, and what happens in each of the three possible outcomes.

Grounded in three documents, all in this tree:

- [`BCIR_TMSAO_ARCHITECTURE_AND_PERFORMANCE_REPORT.md`](BCIR_TMSAO_ARCHITECTURE_AND_PERFORMANCE_REPORT.md)
  — the measured baseline. Every target number here is quoted from it.
- [`BCIR_TMSAO_ASN1_JSON_DRIVER_PROPOSAL.md`](BCIR_TMSAO_ASN1_JSON_DRIVER_PROPOSAL.md) — the
  architecture proposal this refines into build steps.
- [`BCIR_SECURITY_AUDIT_2026-08-12.md`](BCIR_SECURITY_AUDIT_2026-08-12.md) and
  [`BCIR_SECURITY_AUDIT_2026-08-12b.md`](BCIR_SECURITY_AUDIT_2026-08-12b.md) — the correctness
  closure that had to land first, and the two items it deliberately left for this work.
- [`BCIR_GEMPLUS_TMSAO_STAGED_PLAN_2026-09-04.md`](BCIR_GEMPLUS_TMSAO_STAGED_PLAN_2026-09-04.md)
  — the 2026-09-04 review that re-staged this roadmap: the disposition of the earlier
  assessment's findings against the tree, today's re-measurement, the contracts the slices
  were missing (G11–G18), and the PR-sized sections in order.
- [`BCIR_GEMPLUS_TMSAO_AUDIT_2026-10-06.md`](BCIR_GEMPLUS_TMSAO_AUDIT_2026-10-06.md) — the audit
  of #758–#808 against the original plan: every roadmap slice landed, and what the plan asked
  for that no slice carried, which is the completion ladder of §9.

---

## 0. The measurement discipline, and why it comes first

The instruction this roadmap is built to satisfy: *a comparative test per update; no gain means
investigate why; a gain means analyse its magnitude and how much more is still available.*
That is a loop, and a loop needs a fixed point to measure against, so the baseline is frozen in
code before any slice is written:

```
python tools/perf/gemplus_baseline.py --list      # the frozen metrics and their floors
python tools/perf/gemplus_baseline.py --compare   # re-measure and grade
```

### 0.1 Three kinds of row, and only two of them gate

Building the harness taught something that changes how every slice below is judged, and it was
learned by getting it wrong:

> The harness's first run called `optimize_scheduled.512` a **15.9% REGRESSION**. It was not
> one — the baseline host is a Ryzen 5 2600 under WSL with Python 3.10, and the measuring host
> was neither. The *same run* measured the slowdown **ratio** at 68.95 against a baseline of
> 69.2: **0.4% apart, on an unrelated machine.**

So metrics are classified by what survives a change of machine:

| kind | example | grades on any host? |
|---|---|---|
| `exact` | a solver's optimum, a fraction over a fixed corpus, a byte extent | **yes** — deterministic, zero variance |
| `ratio` | a ratio of two *timed* quantities | yes, with a wide band — cancels the machine's speed, not its variance |
| `wall` | an absolute millisecond | **no** — reported `INDICATIVE`, never blocks a slice |

The `ratio` band is 25% because the same host produced 68.95 and then 76.29 minutes apart. The
`exact` band is 2% because a solver's optimum does not vary at all.

**A ratio is only as steady as the timing of its two sides.** `verify.plan.scope.overhead` used
to time three planner calls, then three verifier calls. Measured that way, it read 0.68 to 1.47
on an idle container and 0.54 to 2.19 under a phased load on its CPU, giving false GAIN and
REGRESSION verdicts in both directions. `paired_ratios` times the two sides back to back, in
rounds of the thread's CPU time (`thread_clock`). A load then reaches both sides or neither, and
the row reads 0.90 to 0.99 idle and 0.93 to 1.01 under the same load (VPS-STABLE in the
development history). Any new ratio of two callables in one thread should be timed the same way.
The compiled `native.*` rows follow the same rule in C. Their two kernels run in one program, in
paired rounds (`bcir.bench._paired_rounds_c`), and each row is the median of three programs.
`ring.throughput` takes each side's best of 16 repeats, because no pair cancels where the host
puts the ring's two threads (NATIVE-PAIRED).

**A slice is gated on its `exact` rows.** Wall rows are evidence for a human, not a gate. This
is not a lowering of standards — it is the only way the gate means the same thing on CI, on a
laptop, and on the report's host.

The confirmation that this classification is right: the §6.2 divergence fixture in the harness
reproduces the report's ratio as **1.9922178988** against the report's 51200/25700 = **1.9922**,
while its absolute costs are 4× the report's. The structure carries; the milliseconds do not.

### 0.2 The per-slice analysis protocol

Every slice ends with this, written into its PR:

**On GAIN** — three numbers, not one:
1. **Magnitude**: the measured improvement, on `exact` rows first.
2. **Remaining headroom**: `(incumbent − bound) / incumbent` from the harness. A 5% gain on a
   row with 90% headroom left is a different result from a 5% gain that closes the gap, and
   the certificate has to say which.
3. **What the residual gap is made of**: name the mechanism still costing the difference. "The
   remaining 40% is the digest recomputation G3 has not landed yet" is an answer; "further
   optimization possible" is not. This is what promotes a slice's claim from TMSAO-4 to
   TMSAO-2 — a gap is only a gap when its size is known.

**On NO-CHANGE** — a finding, not a pass. Exactly one of:
- **(a) mis-assigned** — the slice does not touch this path. Move the metric to the slice that
  does, and say which.
- **(b) cancelled** — the win happened and something else consumed it. The cost model is
  incomplete; find the consumer and add a metric for it.
- **(c) already at the bound** — the operation cannot improve. Prove it against the bound and
  **retire the row**, recording the proof. This outcome is a success and should be reported as
  one: a metric retired with a proof is a closed optimality question.

**On REGRESSION** — the slice does not land until it is explained. If the regression is a
deliberate trade (exactness bought with time, say), the trade is stated and a new metric is
added for the thing that got better.

### 0.3 Floors measured beside the value

**Every row carries a lower bound.** Most are frozen: quoted from the report, or proved by the
slice that added the row (`bound`). Thirteen rows had no floor, so no optimality statement was
available for them. As of 2026-09-30 each of the thirteen measures its floor **in the same run
as its value** (`Metric.floor_key`): the same process, host, fixture and clock. That is the only
condition under which a trivial solution is a floor at all (laws.md L23). A floor frozen in
milliseconds on one host bounds nothing on another, and a call count moves with the
interpreter, so these floors are measured rather than frozen:

```
static_memory.digest.2048             planner.calls
planner.native.scale4                 kbcir-streampack.delta
kbcir-streampack.delta.calls          streampack.encode.calls
streampack.encode                     kbcir-streampack.full.calls
audit.kbcir-streampack.scale4         audit.static-lifetime-planner.scale4
audit.mixed-wave-token-eft.scale4     audit.iterative-phase-dag.scale4
verify.plan.scope.overhead            hydrate.native.scale4
train.step.ms                         its.coer.vs.binary
its.uper.vs.binary
```

The last four, `hydrate.native.scale4` (CXX4), `train.step.ms` (NDT-GEM),
`its.coer.vs.binary` (ITS) and `its.uper.vs.binary` (C-PERF), came with their rows: a row added
after 2026-09-30 brings its floor with it.

`test_the_roadmap_lists_the_harness_floors` pins this block to the harness's measured-floor
rows, and pins the unbounded set to empty. §0.3 once listed five unbounded rows while the harness
had thirteen, and that drift is not repeated silently.

A floor is work every implementation does, so the incumbent can meet it but never beat it. A
value past its floor means the floor measured something else, and the harness refuses the table
(`floor_violated`: an exact floor is held exactly, a timed one past the kind's noise band). Each
floor is held to the work it stands for (`bcir/tests/test_gemplus_floors.py`;
`tools/testing/faults/floors.json` injects 20 defects, all caught). One run on the development
container gave the readings below (4 vCPUs, CPython 3.11.15, `--compare`, 2026-09-30):

| Floor | Rows | Reading (value / floor) |
|---|---|---|
| **The digest's own arithmetic.** The FNV-1a chain alone over the pre-rendered canonical stream (`provenance.fnv_chain`). It returns the same digest, and the chain is sequential in its bytes, so this is the Ω(n) argument over the bytes that must be hashed, measured. | `static_memory.digest.2048` | 50.7 / 40.4 ms: within 1.26× of the floor. What remains is the walk and the rendering |
| **Emission.** The call, plus one constructor call per record the output must carry fresh (`emission_floor`). Each distinct value is counted once, and a value the previous link or the delta already holds is not counted. The currency charges calls, not bytecode, so this is all an implementation cannot avoid: an update costs at least its change (Ramalingam and Reps' bounded incremental computation). | `planner.calls`, `kbcir-streampack.delta.calls`, `kbcir-streampack.full.calls`, `streampack.encode.calls` | 655,393 / 65,539 (a step per claim, the result, each distinct Candidate and CostVector); 489 / 13 (the one-claim delta's change: the link, result and step, candidate, cost vector, pack and block, module and phase, and the three R7 verdicts its count adds); 3,689,720 / 166,923; 989,245 / 1: the wire image is one bytes object, so an encoder that batches each layout has a constant floor. Every count is per code object (`bcir/tests/call_counts.py`): until AUDIT-0 they were `pstats` totals, which merge every dataclass `__init__` into one row and so dropped the very constructor calls these floors count |
| **Writing the output once.** A memory roofline: the fixed-size realization (`test_kplan --bench-floor`), the delta link's pack bytes, and the wire image, each timed with its value; since CXX4 also the native hydrate's StreamPack (`--bench-hydrate-floor`). | `planner.native.scale4`, `kbcir-streampack.delta`, `streampack.encode`, `hydrate.native.scale4` | 3.73 ms / 24 µs; 0.0112 / 0.00059; 0.335 / 0.0015; 2.58 ms / 0.014 ms (a 712,521-byte pack: the hydrate sits 180x above storing it) |
| **The case's own fixture.** Each audit case builds its fixture inside its timed interval (`performance_audit.AUDIT_FIXTURES`), and no GEM slice touches that work. The static-lifetime plan also carries its module digest, so the chain is output there. | the four `audit.*` rows | kbcir-streampack 209 / 13.5 ms; static-lifetime 257 / 52.0 ms; mixed-wave-token-eft 38.8 / 10.3 ms; iterative-phase-dag 20.1 / 3.7 ms |
| **R9's own work.** Each chosen step's cost is re-derived once through the shared predicate. The re-derived costs must sum to the plan's score. | `verify.plan.scope.overhead` | 0.68 / 0.059 |
| **The codec at its memory roofline** (ITS). A generated codec on the certificate envelope cannot do less than write its encoding once and read it once: two `memcpy` of its own octets (216 for COER, 203 for the PER instance's UPER), timed in the same harness and run, over the same run's V1.1.1 binary encode + decode (`its_native.bench`). | `its.coer.vs.binary`, `its.uper.vs.binary` | 0.64 / 0.14 and 1.41 / 0.14 (2026-10-09, clang 18 -O2): COER at 0.64 of binary's cost; UPER, the smallest encoding, at 1.41 -- its remaining gap is the bit-aligned octet runs. Both divide one compiled codec by another, so like the `native.*` rows they are host-dependent: graded on the baseline host, INDICATIVE elsewhere |
| **The step's counted work at its kernel's best rate** (NDT-GEM). G26's roofline compute term over the native training step's program (`native_program.training_step_program`): every contraction the step must perform, at the best rate `bcir_tensor_mm` reaches on any of the step's own GEMM shapes, timed alone in the same run. A bound on this host's kernel (TMSAO-3), not on the silicon. | `train.step.ms` | 3.4 / 0.78 ms (2026-10-11, NDT-CLANG, built by the host's default clang 18; #814's NDT-PERF kernel read 4.6 / 1.3 on the same host, NDT-GEM 6.9 / 2.8, its parent 10.0 / 2.8) |
| **The corpus the step trains on** (TRAIN-RAIL). The tracked Markdown files of `docs/` and `training/` -- the two roots the one-way corpus law names -- that the train rail's recipe does not select, read from the recipe's own selection (`corpus_documents`) with no training run. Before the rail the lab recipe read `docs/` alone. | `train.corpus.unselected` | 0 (2026-10-12, TRAIN-RAIL; 328 before it: every file of `training/`) |

**The lower-bound stack (§4) bounds none of these, and this corrects an earlier plan in this
section.** G4's stack bounds a schedule's *makespan*: the quality of the answer. The audit rows
time *computing* the answer, and a makespan floor says nothing about how fast a planner may
run. The honest floor of a timed case is the work inside its timed interval that no
implementation avoids. These floors are sound and mostly loose, and the large headroom is the
statement. The rows sit between 1.3× their floor (the digest) and ~230× (the encoder's time),
and the encoder's call count sits a million times over its constant floor. A row moves toward its
floor only by doing less interpretation per record. The native planner is the existence proof:
3.73 ms where the Python planner takes 65 ms for the same plan on the same host. A slice that
improves one of these rows now states its gap to a measured floor (TMSAO-2 for that row's
number), not a TMSAO-4 claim.

### 0.4 Before and after, on one host

The frozen harness grades a tree against numbers measured on another machine. A slice also has
to show what it changed against its own parent, on one host, and that is a different question:
`tools/perf/ab_audit.py --before <parent>` answers it. It runs the harness and the bounded
performance audit in both trees, and times the hot paths the slice touches in alternating
rounds, each tree in its own process so each imports its own `bcir`:

```
python tools/perf/ab_audit.py --before origin/main --group sp,sched --markdown ab.md
```

Every `exact` row and every output digest must match, or move only where the slice declares it
(`--expect-change`); between two trees on one interpreter an `exact` row is bit-identical unless
the change moved it, so it is graded with zero tolerance. A hot path's call count is exact for
one interpreter and graded the same way: both trees are read with this checkout's counter
(`bcir/tests/call_counts.py`), one entry per code object. The row groups are `sp` and `sp8` (the
K_BCIR -> StreamPack chain), `sched` (the schedulers and the phase DAG), `audit` (the
performance audit's cases) and `asn1` (the ASN.1 front end over the repository's own modules and
an X.683 module). A `ratio` row is held to its 25% band, and one that leaves it in either
direction is measured again in both trees, alternating, and graded on the median; a time is
reported as the before/after ratio and never graded. A metric present before and gone after is a
failure: it is coverage lost. A regression lands only with its explanation recorded
(`--explain ROW=reason`), and the table goes into the PR. The first run of the tool proved the
point of the exact rows: fifty calls injected into the planner read 1.04x *faster* on the clock
and were refused by the call count (73,761 -> 73,811). `bcir/tests/test_ab_audit.py` feeds the
tool each kind of change it exists to catch.

---

## 1. Scope identity: `S`

The proposal's

```
S = digest(P, H, W, Theta, A, B, O, M, U, G)
```

is what every certificate is *about*. Nothing below can be trusted before it exists, because
today's digest is provably incomplete — the 2026-08-12 audit showed that scaling a DRAM tier's
factors by 32 moves a plan's score from **51,200 to 1,574,912 with the digest unchanged**.

| Component | Content | Where it is today |
|---|---|---|
| `P` | program, input contract, R-laws, semantics, precision, admitted approximation | `hash_module` (claims in declared order since S0-D; the scope names the order as a component) |
| `H` | topology, ISA/capabilities, banks, links, capacities | `hash_target` (the memory hierarchy folded since S0-D, from `target.capability` `mem_tier_names` / `mem_tier_values` on the law rail) |
| `W` | workload shapes, input distribution, concurrency, SLOs, horizon | `kbcir.workload.Workload` (S2-E): shapes, batch, concurrency, service level, horizon, the expected counts of dynamic claims — declared, digested with the scope, held to the module |
| `Θ` | firmware, microcode, driver, OS, clocks, thermal, contention, wear | `hash_theta`, partial |
| `A` | admitted transformations, libraries, kernels, schedules, search boundary | implicit in `candidates_for` |
| `B` | capacity, security, reliability, temperature, power, policy caps | `Budget`, partial |
| `O` | objective relation: lexicographic, Pareto, robust, constrained, scalarized | scalarized only |
| `M` | measurement protocol, warm-up, sampling, counters, outliers, environment | `EncodingCostTable`, partial |
| `U` | uncertainty model, confidence/prediction coverage | intervals exist for JER J6 only |
| `G` | generations of profile, calibration, firmware, driver, model, artifacts | `cal_gen`, `map_gen`, `data_gen`, partial |

**The hard part is not the list, it is that `P` and `H` are recomputed in C++.**
`BCIRVerifyPass.cpp`'s `hashModuleFromIR` and `hashTargetFromIR` walk the IR field by field for
R13's cross-check. Widening either hash is a two-rail change that must land in one commit, or
the rails silently disagree about a content address — which is exactly why the security audit
fixed the *consequence* (`replay()` now compares the produced plan, not just the digest) and
left the hash itself to this roadmap.

---

## 2. Certificate classes

| Class | Permitted statement | What must exist |
|---|---|---|
| **TMSAO-1** | exact optimum over the declared finite model | complete candidate census + proof |
| **TMSAO-2** | best bounded result | valid lower bound + absolute and relative gap |
| **TMSAO-3** | best measured admitted realization | prediction interval + search coverage |
| **TMSAO-4** | heuristic incumbent | legality and reproducibility only — **no optimality claim** |

Every certificate carries: all scope hashes and generations; legality verdicts and replay
identities; candidate census or search coverage; incumbent `U` and lower bound `L`; absolute
gap `U−L` and relative gap `(U−L)/max(|U|,ε)`; solver, budget, stopping reason, deterministic
tie-break; the complete execution plan and target code identity; raw samples, intervals,
outlier policy and unavailable counters; rollback artifact and invalidation predicates.

**Everything BCIR emits today is TMSAO-4.** The audit's §6.6 finding is the reason: RCSP is
exact over the *layered candidate graph* only, and the composed problem — selection, schedule,
placement, memory — is not solved exactly by anything. Saying so is the precondition for
improving it.

The ladder is also the roadmap's success measure. **G4 is the first slice that can produce a
TMSAO-2 certificate**, because it is the first to compute a lower bound.

---

## 3. The slices

Ordered by dependency, not by size. Each names its gate.

### G0 — `ExecutionScopeV1` and the class ladder — **LANDED**

*Closes: the audit's open provenance item. Report P0. Unlocks: every later certificate.*

`bcir/kbcir/scope.py`. The versioned canonical serialization of `S`, plus the four
certificate classes and the gap arithmetic.

| Gate | Baseline | Result |
|---|---|---|
| `exact` A scope digest separates two plans that differ | collided (51,200 vs 1,574,912, one digest) | **distinct**, `diff` names `H` |
| `exact` Declared claim order changes the digest | collided (3,840 vs 4,352, one digest) | **distinct**, `diff` names `P` |
| `exact` An optimality class is refused over an undeclared model | n/a | TMSAO-1/2 refused without `P`, `H`, `A`, `O` |
| `exact` Equal scopes serialize to equal bytes | n/a | insertion order and set order both canonical (a set in its members' written order since PORT-6j: by `repr` before it, which string hashing moved for a frozenset) |

**The design decision worth recording, because the obvious approach was wrong.** The direct
repair is to add the memory tiers to `hash_target`. That is a *cross-rail* hash:
`BCIRVerifyPass.cpp` recomputes it field for field for R13, and `TargetCapabilityOp` carries
no ODS attribute for the tiers, so widening it is a dialect change that must land on both
rails in one commit or they silently disagree about a content address.

So the two jobs were separated rather than merged. `hash_module`/`hash_target` keep doing
cross-rail agreement, unchanged and still correct at it; `ExecutionScopeV1` is the complete
identity certificates bind to, and it *contains* the target hash as one field. The gap closes
now, R13 keeps working, and the dialect change becomes optional rather than blocking.

**Still open from this slice**, deliberately and separately:

- ~~widening `hash_target` with a `DenseI64ArrayAttr` for the tiers plus the matching C++ walk,
  so the MLIR rail can recompute the same complete identity.~~ **Landed as S0-D** (2026-09-05):
  `mem_tier_names` / `mem_tier_values` on `target.capability`, the widened `hashTargetFromIR` / `hashModuleFromIR`
  (declared claim order), the emitter writing every hashed field, and the two-rail regression
  `test_hash_parity.py`.
- the `wall` row `static_memory.plan.2048` (301.02 ms): untouched here, and it is G3's.

### G1 — one canonical schedule artifact — **landed (S1-A, 2026-09-05)**

*Report P0.1. The audit's sharpest correctness finding.*

`price_scheduled` (fixed waves, round-robin bins) and `schedule_eft` (LPT/EFT with locality)
were two different algorithms, and the objective read one while the executor ran the other.

| Gate | Baseline | Target | Outcome |
|---|---|---|---|
| `exact` `pricing.eft.divergence` | **1.9922** | **1.0** — both read one artifact | **1.0 exactly** (GAIN, at the bound); `price_waves_legacy` still measures 1.9922 on the same fixture — the witness |
| `exact` Token execution and the priced schedule agree | not checked | identical slot assignment | **met**: `schedule_plan` is the artifact; `price_scheduled(...).schedule.slots == execute_tokens(...).slots` (and `schedule_eft`'s) on every corpus program, both modes |
| `wall` `audit.mixed-wave-token-eft.scale4` | 48.05 ms | no regression | 26.43 → 26.07 ms A/B on the same host, result digest identical (13/13 audit cases identical) |

What landed: `gem.schedule.schedule_plan` places the plan's own step costs by the hazard-
honoring LPT/EFT dispatch, with `concurrency.hazard_predecessors` — RAW/WAR/WAW plus the
`barriered`/`volatile` fence edges — built over every claim of a phase BEFORE the tail split
and the sparse tail dispatched on its own stream inside the same loop (assessment row 6: a
gather no longer starts before its producer finishes; a fence is overlapped by nothing);
`price_scheduled` reads that placement (`.schedule` is the artifact), `optimize_scheduled`
sweeps it, and `BCIRSchedule.h` is the law-rail twin shared by `-bcir-overlap`,
`-bcir-schedule-eft`, `-bcir-async` and `-bcir-power-rail` (`schedule_hazards.mlir`; the gate
checks the priced makespan equals the placed one on the corpus). The CSE credit now requires
the complete semantic identity and excludes atomic, barriered, volatile, effectful, sparse and
isolated-domain claims on both rails (row 7; `cost_model_cse_neg.mlir`). The schedule-
predecessor re-coupling of the old pricer is retired with it: durations are the plan's step
costs, the sum of the durations is the serial bound, and R9 holds by construction.

This is a **correctness** metric wearing a performance costume. Any value but 1.0 means
`M(π,Θ)` denotes two things, and no certificate above TMSAO-4 is possible while it does.

### G2 — incremental delta pricing — **landed (S2-A, 2026-09-13)**

*Report P1.4. The largest visible win in the baseline.*

`optimize_scheduled` recomputes the whole makespan per trial. Cache per-phase/bin
contributions and reprice only the affected chain.

| Gate | Baseline | Target | Headroom today |
|---|---|---|---|
| `ratio` `optimize_scheduled.slowdown.512` | 69.2× | ≤ 8× | **6.27× after S1-A**; **3.5× after S2-A** (A/B on one idle host, 6.4× → 3.5×: the price read from the placer's records instead of a second placement, the candidate map built once); **2.8× after the hazard frontier** (2026-09-30, A/B 10.9× → 2.8× on one busy host: the serial chain's O(n²) hazard edges, the last of the fixed overhead, cut to n − 1) — under the harness bound of 4× |
| `wall` `optimize_scheduled.512` | 1,703.66 ms | ≤ 200 ms | **83 ms after S1-A**, **60 ms after S2-A** (98 → 60 ms A/B on one host; 1,148 ms on the same host before S1-A; indicative) |
| `wall` `optimize_scheduled.256` | 435.73 ms | ≤ 100 ms | **29 ms after S1-A**, **23 ms after S2-A** (35 → 23 ms A/B; 287 ms before S1-A; indicative) |
| `exact` The plan chosen is unchanged | — | **identical assignment** | **met**: the delta search returns the reference sweep's assignment claim by claim, with the same step costs, price and artifact, on 1,344 (fixture, target, Θ, policy) cases — 12 corpus programs, the harness fixtures, the general-case and adoption fixtures and 40 generated hazard-bearing modules |
| `ratio` `optimize_scheduled.general.slowdown.512` (the general case: 256 step-shortening trials, 16 phases) | 44.5× (S1-D, this host) | ≤ 8× | **4.7×** (605 → 67 ms A/B on one host) |
| `exact` `sweep.replacement.fraction` (claims re-placed per trial / claims) | 1.0 | the affected phase (1/16) | **0.0625**, at the bound |
| `exact` `optimize_scheduled.edges.512` (the hazard edges the sweep's dispatch reads) | 130,816 = n(n − 1)/2 | n − 1 = 511 | **511**, at the bound (2026-09-30): a chain's closure is a total order, so every covering pair must be an edge |

The last row is the one that matters. A faster sweep that picks a *different* plan has not
been made faster; it has been changed. Delta pricing must be an exact refactor of the same
search, proved by comparing assignments claim by claim.

S1-A moved the first three rows, with the mechanism named: the canonical pricer made a full
re-placement per trial cost ~8 ms at 512 claims (1,100× the serial pass — the harness refused
it as a regression), so the sweep now builds the hazard DAG once, re-prices only the two steps
an alternative touches, and places only alternatives that SHORTEN one of them (a step that only
lengthens cannot lower a placement of step costs except through a list-scheduling anomaly,
which is not a property of the plan). The assignment is identical to the exhaustive sweep's on
the 11 corpus programs, the 256- and 512-claim harness fixtures and 150 generated modules under
cool and hot Θ and two policies — and in every one of those cases both sweeps return the serial
optimum, because under the coupled cost model a wider lane is never longer for its own step and
the successor coupling does not distinguish vector widths. What remained for G2 was the general
case — many step-shortening trials — where each trial still re-placed the whole module.

S2-A closed it with the report's own mechanism, made exact. The general case is reachable with
the real cost model: under the ENERGY policy a 64-element claim's scalar realization is cheaper
for its own step than vec8, but the serial optimum picks vec8 when a large vector successor
shares a read operand (the locality discount on the successor outweighs the claim's own extra
cost), so the scalar alternative shortens its own step and the sweep must place it —
`bcir/tests/sweep_fixtures.general_fixture` has one such trial per pair of claims, 256 trials at
512 claims, and measured RED at 44.5× the serial pass with every trial re-placing all 512
claims. `gem.schedule.EftPlacer` records the base placement once — per phase: the span, the
residency at entry and exit, the pop order — and prices a trial as the cached prefix, the
changed phase replayed from the last checkpoint at or before the first pop the change can move
(the pop order is a function of the hazard edges and the durations alone: a shortened claim is
popped no earlier than before, a lengthened one at the first base pop whose key its new key
beats), and every later phase skipped with its cached span unless it touches a rid the replay
moved between streams. The dispatch itself is one predicate (`_PhaseDispatch.run`, of which
`_dispatch` is the one-shot form) so `schedule_eft`, `execute_tokens` and the replay cannot
drift, and the placer's `schedule()` is `schedule_eft`'s artifact on every fixture, trial and
adoption (6,840 random trials, 1,690 adoptions). The sweep also stopped paying for what it
already had: the candidate map `optimize` built and the final artifact the placer holds. Not
claimed: a sub-linear replay inside one phase of independent claims — there the LPT order puts
a lengthened successor first and the placement is inherently sequential (the single-phase
general fixture goes 44× → 27×); the phase-level mechanism is what the report named, and the
harness fixture's residual is the serial chain's O(n²) hazard edges, which the dispatch reads
once per placement.

That residual closed on 2026-09-30. `concurrency.hazard_frontier` keeps, per resource, the last
writer and the readers since that write. That is the same transitive closure as
`hazard_predecessors` in O(resource touches) edges: every dropped edge is implied by a path
through the kept ones. The dispatch pushes a claim when its last predecessor is popped and
releases it at the latest predecessor finish. A dropped predecessor is an ancestor of a kept one,
so it pops earlier and, with non-negative durations, finishes no later. The pop order and every
release time are therefore unchanged, and each placement is the full DAG's, slot for slot.
`schedule.phase_frontiers` feeds `schedule_eft`, `EftPlacer` and `optimize_scheduled`.
`hazard_predecessors` stays the published DAG, because the token plan's awaits and the exact
solver's symmetry classes read it literally.

On the §6.3 chain the dispatch reads 511 edges where it read 130,816
(`optimize_scheduled.edges.512`, exact, at its proved floor). An interleaved A/B against the
parent on one busy host moved the slowdown ratio from 10.9× to 2.8×, under the 4× bound, and
the 512-claim wall row from 85.8 to 19.1 ms. The general case does not move, because its trials
are not edge-bound. Held by `bcir/tests/test_hazard_frontier.py`:
- the frontier's edges are a subset with the same closure, over 400 random phases and the
  sweep fixtures' modules;
- every placement is the same on 84 fixtures × 3 targets × 2 policies;
- every trial and adoption prices the same;
- the sweep adopts the same plan.

`tools/testing/faults/frontier.json` catches 6 of 6 injected defects.

### G3 — canonical digest computed once — **landed (S1-B, 2026-09-12)**

*Report P1.6. Cheap, and it unblocks measurement everywhere else.*

The profile found module hashing at ~0.65 s of a 4.8M-call run, with three independent hashes
of one immutable module: the planner hashes, the verifier hashes again, an independent client
hashes a third time. Replace recursive canonical flattening with an iterative stream, cache
immutable module identity, and expose an identity-bound API — **while keeping the verifier's
right to recompute at a trust boundary**, which is the whole reason the third hash exists.

| Gate | Baseline | Target | Outcome (A/B on one host; the baseline host is ~1.4× slower) |
|---|---|---|---|
| `exact` `static_memory.digests.2048` (full digests over plan + verify + client) | 3 | 1 | **1** — the planner mints the identity, its verifier and the client validate it by content |
| `wall` `static_memory.digest.2048` | 88.05 ms | ≤ 30 ms | 64.7 → **37.4 ms** here (projected ~50 ms on the baseline host: the per-byte FNV chain in the interpreter is the residual) |
| `wall` `static_memory.verify.2048` | 157.88 ms | ≤ 90 ms | 100.3 → **39.3 ms** identity-bound (71 ms recomputing); the bound is met; **15.8 ms** since S1-D's alias sweep |
| `wall` `static_memory.plan.2048` | 301.02 ms | ≤ 120 ms | 196.1 → **114.1 ms** from a fresh identity (70 ms with it cached); the bound is met; **84.3 ms** since S1-D's alias sweep |
| `exact` A cache cannot survive mutation | — | mutation invalidates; cross-module substitution refused | **witnessed**: a declared mutation drops the cache; an undeclared in-place edit is refused by the verifier's content check; module A's identity presented for module B is refused |

What landed: `provenance.canonical_stream` is the one iterative walk that produces the R13 item
sequence; `hash_module` chains it (bit-identical to the recursive flattening on the corpus,
60 generated modules and the 2,048-resource fixture, so no pinned digest moved on either rail);
`module_identity(module)` computes the digest once per module revision and caches it on the
module (`Module.revision`, bumped by `add_resource`, `add_phase` and `touch()`), and
`digest_of(module, identity)` is the verifier's side of the identity-bound API: it validates the
identity against the module's canonical stream — a complete content check at the cost of the walk
(3 ms at 2,048 resources against 37 ms for the digest) — and recomputes otherwise, refusing
under `strict`. `plan_static_memory` mints the identity once and hands it to its internal
verify; an external `verify_static_memory_plan(..., identity=...)` validates it; `build_manifest`
and `scope_for` read it; R13's `verify_manifest`, `replay` and `reproduces` recompute (`fresh`),
which is the trust boundary the third hash exists for. The law rail is unchanged: `-bcir-verify`
recomputes `hashModuleFromIR` from the IR by design.

The security half of that last row is not optional: a digest cache that survives a mutation is
the Class-B "vacuous check" defect from the audit, rebuilt. The cache here is keyed on the
revision and re-checked against the module's census, and no verifier trusts the revision: an
identity is accepted only when the module's content is exactly what it describes.

### G4 — bounded exact solvers and the lower-bound stack — **landed (S2-B, 2026-09-13)**

*Report P1.5. **The first slice that can emit TMSAO-2.***

Add dependency-free branch-and-bound for small fixtures, and the lower-bound stack: critical
path, work/capacity, hierarchical Roofline, communication cut, queue/network-calculus,
allocation peak/clique, occupancy, energy-at-minimum-work. Report the **maximum valid** bound
against the incumbent.

| Gate | Baseline | Target | Outcome |
|---|---|---|---|
| `exact` `eft.suboptimal.2domains` | 11.07% of 1,716 | 0% on the proof rail, or a stated gap on every instance | **0%** — every instance proved (stop reason `optimal`, at most 3,076 expansions); the heuristic alone still reads 190 / 1,716, kept as the witness row `eft.heuristic.suboptimal.2domains` |
| `exact` `eft.worst.2domains` | 1.1333× | 1.0 on the proof rail | **1.0** (the heuristic's 17/15 kept as the witness); the report's three-domain row added and closed the same way (18 / 1,716, 7/6 → 0 / 1.0) |
| `exact` `optimize_scheduled.quality` | 1.00696× | 1.0 on the proof rail | **1.0** — the one-sweep re-selection equals the exhaustive candidate enumeration on every module of `exact_fixtures.quality_corpus` (56 shaped and seeded four-claim modules × two policies); the report's 55,552 / 55,168 fixture was the retired wave pricer's and is not reconstructible under the canonical artifact |
| `exact` Every certificate carries `L`, `U`, and both gaps | absent | present | **present**: `gem.exact.certify_schedule` binds `L`, `U`, the heuristic's and the incumbent's gap, the stop reason, the budget and the bound stack to the `ExecutionScopeV1` digest; TMSAO-1 when the search closes, TMSAO-2 on a budget stop, TMSAO-4 with the reason when the scope is undeclared |
| `exact` `solver.unproved.fraction` / `solver.gap.p95` (Stage 2 exit) | 1.0 / 0.0625 (the heuristic's own p95 gap) | 0 / 0 | **0 / 0** over the pooled 2- and 3-domain corpus |

**The gap is the product, not the speed.** A slice that leaves the heuristic exactly as fast
and merely states how far from optimal it is has still moved BCIR from TMSAO-4 to TMSAO-2, and
that is a bigger step than any constant factor in this document.

What landed (S2-B): `gem.exact.exact_schedule`, a dependency-free branch-and-bound over one
phase's active schedules (phase barriers compose serially, so the module's optimum is the sum
of its phases' optima) under the artifact's own eligibility rules — the tail stream for sparse
claims, the knee for bandwidth claims — with the incumbent seeded by the heuristic's placement,
symmetry breaking on interchangeable empty streams and identical claims, a budget in node
expansions and, on a budget stop, the least bound over the subtrees never entered as `L`. The
bound stack at every node is the strongest of critical path, work over the streams' frontier,
bandwidth work over the knee and the tail's serial work, each named in the certificate. The
corpus of section 6.1 is pinned and reproduced exactly (`bcir/tests/exact_fixtures.py`: all
1,716 nondecreasing six-job multisets with values 1–8; `schedule_eft` gives the report's 190 /
1.0078 / 17:15 and 18 / 1.0013 / 7:6), and the solver is held to oracles that share no code with
it — the partition optimum on that corpus, the enumeration of every active schedule on 108
hazard-bearing tiny modules. `exact_selection` is the same discipline for the schedule-aware
candidate selection. The artifact is never replaced — the placement every rail reads and the
twins reproduce stays `schedule_eft`'s; the exact rail certifies it. Not claimed: proofs at
production scale (a budget stop states its gap), the remaining members of the stack the report
lists (hierarchical roofline, communication cut, queue calculus, occupancy, energy at minimum
work — bounds on quantities the schedule does not yet model), and the interval-graph memory DP
(still with G5's residual).

### G5 — schedule-aware liveness and bounded exact memory — **landed (S1-D, 2026-09-12)**

*Report P0.2 + P1.5. Carries a latent-correctness condition.*

`live_intervals` uses topological phase positions; `execute_tokens` legally overlaps phases.
The audit did **not** find a deployed corruption path — the static map is not currently fed
into token execution — and established the integration condition instead: *static memory must
be computed from the final schedule's intervals, or the verifier must prove the schedule
refines the phase order the plan used.*

| Gate | Baseline | Target | Outcome |
|---|---|---|---|
| `exact` The two-phase alias fixture | aliases at offset 0 | rejected, or disjoint storage | **both**: the phase-liveness plan held to the token placement is refused ("does not refine the phase order"); a plan computed from the placement gives the two disjoint storage, and one computed from the barriered placement still shares offset 0 because it is safe there |
| `exact` `memory.suboptimal.fraction` | 38.6% of 500 | 0% on the proof rail, or a stated gap | **0%** — every fixture of the corpus solved to a proved optimum within the budget (first-fit alone: 40.4% on this corpus, measured RED) |
| `exact` `memory.worst.ratio` | 1.6154× (21 vs 13 units) | 1.0 on the proof rail | **1.0** (first-fit alone: 1.6× on this corpus) |
| `exact` `memory.real.bytes` | 1,344 B | 832 B on the proof rail | **832 B** on the witness that reproduces the report's worst case through the real planner (first-fit: 1,344 B, the report's number) |

First-fit stays the predictable fast path (byte-identical to the historical layout under phase
liveness: the audit fixture's offsets did not move), and the verifier's alias law is an exact
sweep over the ticks with the live rows' addresses in one sorted list — A/B on one host against
the S1-C commit, `static_memory.verify.2048` 35.0 → 15.8 ms and `static_memory.plan.2048`
100.7 → 84.3 ms with all 13 audit result digests identical. What landed: `static_memory.schedule_intervals`
derives every resource's half-open liveness interval from the canonical placement (the first
touching slot's start to the last one's finish), `plan_static_memory(..., schedule=)` computes
the plan in that domain and binds it to the placement by digest, and every plan names its
`liveness` domain; `verify_static_memory_plan(..., schedule=)` refuses a phase-liveness plan the
placement does not refine and recomputes a schedule-liveness plan's intervals from it.
`exact_layout` is the bounded exact solver — a complete branch-and-bound over aligned offsets
below the first-fit incumbent, budgeted in candidate placements (work units, never seconds) —
and every bank summary records the concurrent-live lower bound, the extent, the gap and the
stop reason (`first-fit`, `optimal`, `budget`); the verifier re-runs the solver under the plan's
own budget rather than trust the stop reason or the offsets. The lifetimes travel in
`ExecutionPlanV1` v2 (the liveness byte and the tick tail, append-only, the lowest carrying
version emitted), the C twin and the codec refuse two lifetimes of one bank that alias, and
`verify_execution_plan` refuses a plan whose lifetimes do not cover its schedule. The report's
corpus is not in the tree; `bcir/tests/memory_fixtures.py` reproduces its shape (500
seven-resource fixtures) and its worst case exactly (21 vs 13 units, 1,344 vs 832 bytes). The
integration condition the report set — static memory from the final schedule's intervals, or a
verifier that proves the schedule refines the phase order — is met on both branches. Not
claimed: the exact solver at production scale (the 512-resource audit fixture stops on its
budget and keeps the first-fit incumbent with a stated gap — the interval-graph dynamic
programming the staged plan names for G4/G5 is the next lever) and any joint placement of
memory with the schedule (G6/G8).

### G6 — typed regions and the semiring registry — **landed (S2-D, 2026-09-13), affine first**

*Report P2. The architectural slice.*

A graph of typed regions, each with a strong local model **and a conservative expansion back
to claims**: affine/polyhedral, SDF/CSDF, timed-event (max-plus), tensor index-map, state
machine/Petri, equivalence graph, opaque claim DAG as the universal fallback. Plus the typed
objective registry — min-plus, max-plus, min-max, Boolean, lexicographic, Pareto, stochastic —
each verifying closure, identities, comparison semantics and overflow policy.

Every region must supply: a verifier, a conservative claim expansion, a cost/lower-bound
interface, and refusal conditions.

| Gate | Baseline | Target | Outcome (S2-D) |
|---|---|---|---|
| `ratio` `native.gather-avoidance` | 5.58× | **no regression** | 4.53× → 4.44× A/B on this host (medians of 3; the samples overlap) — no regression; the slice touches neither selection nor lowering |
| `ratio` `native.blocked-reduction` | 11.68× | **no regression** | 15.00× → 15.56× A/B — no regression |
| `ratio` `native.direct-stride` | 1.27× | **no regression** | 1.315× → 1.314× A/B — no regression |
| `ratio` `native.dense-parity` | 0.98–1.01× | stays in band | 1.003× → 1.004× A/B — in band |

The four `native.*` rows are **host-dependent ratios** and are graded only on the baseline host
(`Metric.host_dependent`; INDICATIVE elsewhere, reported and never blocking). A ratio cancels the
machine out only when both sides are timed in one process; these divide one compiled kernel by
another, so they measure this host's gather penalty rather than the code. S2-D first shipped them
graded against the report's host, where this machine's lower band tripped a REGRESSION verdict on
about one run in thirty — a gate firing on the machine. The same-host A/B above is how they are
read.
| `exact` Every region expands conservatively to claims | — | differential test per region | **met**: `regions.unexpanded.claims` 542 → 0 — `expand(region_graph(module))` is the module claim for claim on the 53-module corpus and the plan `optimize` selects over the expansion is the plan over the module; forged regions (non-consecutive claims, wrong maps, a model on an opaque region) are refused by the verifier |
| `exact` Every objective carries its laws | 2 names, no laws | verified before admission | **met**: `objectives.unverified` 2 → 0 — six entries admitted only through `verify_objective`; a lawless operator is refused |

What landed (S2-D): `kbcir.regions` — typed regions with a verifier, a conservative expansion,
a cost interface and refusal conditions, two kinds: **affine** (a maximal run of consecutive
claims of one phase whose accesses are 1-D affine maps with static trip counts, the local model
being the access maps and the dependence distances) and **opaque** (the universal fallback,
carrying the named refusal: `dynamic-trip-count`, `volatile`, `fence`, `atomic`, `sparse`,
`cacheline-indexed`, `tile`, `lane`, `stride`, `extent`, `count`); `region_graph` partitions
every phase, recognizes and re-verifies (on the corpus of 53 modules: 105 affine and 140 opaque regions), and
`region_floor` is the cost interface — for every claim the cheapest of its deforested candidates
under the most favourable coupling the access maps allow, a floor no realization of the region
can go below (never above the plan's score on the corpus × 2 targets × 2 Θ × 4 policies; tighter
by exactly the discount where no read is shared). `kbcir.objectives` — the typed objective
registry: `min_plus`, `max_plus`, `min_max`, `boolean`, `lexicographic`, `pareto`, each with its
combine/select/identities/order, the laws it claims and a declared overflow policy (`checked`
refuses outside i64, `saturate` clamps), proved by `verify_objective` before admission; one
layered relaxation `dag_best_path` reproduces the planner's min-plus path and the exact
scheduler's max-plus critical path to the digit. `gem.exact.certify_selection` and the dispatch
law's `path` kind (the report's §11.3 first row: the min-plus rail is exact) certify a plan's
selection — `L == U == optimum`, TMSAO-1 under a declared scope — and report the region graph's
structural floor with the coupling's price stated. Not claimed: the other region kinds the
report lists (SDF/CSDF, timed-event max-plus, tensor index maps, state machines, equivalence
graphs — opaque today, the conservative answer), a polyhedral depth above one (a tile claim is
opaque), a registry attribute on the law rail (`BCIR_Semiring` keeps the two shared names; a
wider attribute is a cross-rail change taken deliberately), and any silicon certificate from
the native rows on this host (its tenancy is `virtualized`).

The native rows are **guardrails, not targets**. They are what BCIR is for — the audit's §4.4
shows the wins come from preserving enough structure to avoid a gather or pick a blocked
reduction, not from graph representation itself. A regions refactor that speeds up the planner
and loses a 11.68× structural win is a net loss.

"Semiring" must not become a label that admits arbitrary operators without their laws.

### G7 — repair the native measurement rig — **landed (S0-F)**

*Report P0.3. Small, and it invalidated a number that was in use.*

The microbench used `(k * 16) % n` with a power-of-two `n`, so `gcd(n,16) = 16` and the walk
visited `n/16` unique elements — a nominal 32 MiB buffer with a **2 MiB** working set. It also
printed `native microbench (bare-metal)` under WSL and under this session's hypervisor alike.

| Gate | Baseline | Target | S0-F |
|---|---|---|---|
| `exact` Unique elements visited | n/16 | n (coprime stride or proved full-cycle permutation) | n: the walk runs the gcd(stride, n) cosets of ⟨stride⟩ in Z_n, each a full cycle, and a non-timed **census** counts the unique elements per regime (`unique=n/n/n` in the provenance; `strided_order` is the Python twin and the test pins the parent's n/gcd as the witness) |
| `exact` Provenance under virtualization | claims bare-metal | refuses the claim | the rig attests hypervisor flag, hypervisor nodes, DMI, WSL, container and the PMU event source, derives a **tenancy** (`virtualized` / `containerized` / `bare-metal` / `unproven`) and reserves "bare-metal" for no virtualization signal plus an exposed PMU; `CalibratedProfile.from_json` refuses a provenance whose claim the evidence does not attest and `calibrate_native(require_baremetal=True)` refuses every other tenancy |
| `exact` Report contents | ratios only | raw samples, intervals, working-set census, counter availability | `NativeEvidence`: one raw sample per repeat and its (min, median, max, MAD), the census and working-set bytes, PMU source, `perf_event_paranoid`, governor, RAPL, clocksource, the observed timer quantum, OS/arch/compiler; the reader re-derives the Q8 ratios from the medians and refuses a disagreeing summary |

A `native.*` row is a silicon certificate only where its evidence says `bare-metal`; on this
session's host it says `virtualized: hypervisor-flag`, which is the refusal made mechanical.

### G8 — data movement as a first-class transformation — LANDED (S5-C, 2026-09-26)

*Report P2.10. HAM and Semantic Swap.*

A movement edge records source and destination bank, byte range, route, coherence action,
generation, event, overlap window, and whether it is direct, peer, staged, rematerialized,
compressed or evicted. The optimizer chooses movement and compute **jointly** — pricing
transfers after placement is a disconnected step and cannot be optimal.

Semantic Swap stays explicit and correctness-neutral: immutable weights may be dropped and
reloaded; recomputable activations may be rematerialized only from a replay-certified
producer; mutable state requires generation-checked writeback; approximation requires an
accuracy certificate; deadlines and backpressure prevent "optimal" plans that thrash storage.

Gate: new metrics, plus **no regression** on every row above.

| Gate | Before | Outcome (harness group `movement`, counted by `bcir/tests/movement_fixtures.py`) |
|---|---|---|
| `exact` Every tier crossing is an explicit move | the example programs read RAM and HBM in one claim | **met** — `movement.implicit_cross_tier` 9 → **0**: each crossing is a `mem.move.{far,near}` claim over a per-(resource, bank, episode) copy, one plan edge each |
| `exact` Movement and compute chosen jointly | `channels.orchestrate`'s site choice, movement priced after | **met at the optimum** — `movement.excess` 597,840 → **0** ticks over eleven fixtures, every one planned by exhaustive enumeration of its site/remat/compression space (TMSAO-1), re-derived by an independent brute force |
| `exact` Semantic Swap correctness-neutral | no law; the parent's R9 refused every plan that moves data, legal or not | **met** — MV1–MV11 over (M, spec, M′, plan): 30 variants, each refused by exactly its own law (`movement.laws.misattributed` 30 → **0**, `movement.laws.accepted` **0**); every planned plan lawful (`movement.plans.unlawful` 9 → **0**) |
| `exact` The plan carries what moves | no edge; the parent's codec had no move tail | **met** — ExecutionPlan v3 (move tail + source/spec binding, append-only): `movement.roundtrip.mismatch` 9 → **0**; both rails verdict for verdict, `movement.parity.mismatch` 11 → **0**; the ASN.1 projection held to the wire laws, `movement.asn1.accepted` 18 → **0** |
| `exact` No regression | — | **held** — a plan that moves nothing is the parent's byte for byte (`movement.identity.drift` **0**); every existing row unchanged |

What landed (S5-C; the reference is [`BCIR_DATA_MOVEMENT.md`](../kernel/BCIR_DATA_MOVEMENT.md); since PORT-6, 2026-11-30, the transform, the laws and the planner's search also run in the hosted C++ library, `runtime/cpp/bcir_movement.cpp`, case for case with the oracle):

- **A module transform, not a second scheduler.** The optimizer chooses each claim's site and
  transforms M into M′ -- explicit move claims over copy resources, in inbound/outbound/final
  phases because the scheduler orders a phase by claim id -- and M′ is realized, placed, laid out
  and minted by the machinery every rail already shares.
- **Semantic Swap as classes.** Immutable resources drop and reload; recomputable ones
  rematerialize only from a `replay_safe` producer, with a replay certificate; mutable ones are
  written back home at their final version; a lossy codec needs every reader's R17 tolerance and
  an accuracy certificate; capacity is Belady eviction with an anti-thrash law; a deadline bounds
  the makespan.
- **Laws that trust nothing the planner kept.** MV1–MV11 derive the copy relation positionally,
  the banks from the plan's lifetimes and the versions by replay, and are total: a malformed
  transform is answered by its law, never by a traceback.
- **Found on the way:** the parent's R9 lifetime cover compared phase ids with positions (fixed);
  the C plan/pack binding located the generation vector at the body's end (fixed with one locator
  predicate); a v3 wire with an all-zero binding was refused by the C twin and read by Python
  (the wire version now decides); the ASN.1 plan decoders applied no wire law (fixed). Open, and
  recorded: `realize` prices a far move like a near one (a four-rail change).

### G9 — export declared alias facts to LLVM — LANDED (S5-A, 2026-09-25)

*New, from the [advanced-technique triage](BCIR_ADVANCED_TECHNIQUE_TRIAGE.md). Small, and it
fixes a false assertion the emitter was making.*

BCIR does not need an alias analysis. Every claim DECLARES its read and write RIDs, its
`hazard`, its `bounds` and its `volatile` flag — declared aliasing, which is strictly stronger
than any inferred result. The emitter was discarding all of it and writing `noalias` on every
pointer unconditionally, which is a *false* fact on any in-place graph: `Claim(rd=(1,2),
wr=(1,))` is `A[i] = A[i] + B[i]`, and A and C were both declared not to alias while both being
resource 1. `noalias` is an assertion LLVM reorders across, so that is undefined behaviour, not
a missed optimization.

| Gate | Before | Outcome (harness row, counted over the corpus of `bcir/tests/alias_fixtures.py`) |
|---|---|---|
| `exact` No `noalias` on a pointer pair sharing a RID | 3 of 3 on an in-place graph | **landed** (the first half) — 1 of 3, the disjoint case still gets all three; LLVM's own analysis draws no false fact: `alias.llvm.false_noalias` **0 → 0** |
| `exact` Alias scopes derived from the RID partition | absent | **met** — one scope per resource in one domain per kernel, on every access: `alias.scope.mismatch` 2,646 → **0**; the scopes alone prove every declared-disjoint pair: `alias.llvm.scope_facts.missing` 300 → **0** |
| `exact` TBAA from the declared element type | absent | **met** — clang's C/C++ tag for the element type (`float` / `int`), on every access: `alias.tbaa.mismatch` 2,646 → **0** |
| `exact` `volatile` carried through to LLVM | fenced in BCIR only | **met** — every access of a volatile claim, on the LLVM kernel and every C emitter: `alias.volatile.mismatch` 1,533 → **0** |
| `exact` Two modules differing only in an alias fact differ in the emitted facts | — | **met** — `alias.differential.silent` 1,072 → **0** over the partition, volatility, the hazard, an element size and the element type, on six emitters |
| `ratio` `native.*` | see baseline | **must not regress: held by construction** — every source the four rows compile is byte-identical to the parent's (30 of 30: each row's own program and parameters, on all six targets) |
| `exact` The facts compose with the C code around the kernel | — | **met** — inlined into a C caller, LLVM removes the caller's redundant `long` store and reload the kernel's TBAA proves disjoint, and keeps both across a barrier: `alias.llvm.caller_memory` 56 → **0** |

What landed (S5-A; the reference is [`BCIR_ALIAS_FACTS.md`](../kernel/BCIR_ALIAS_FACTS.md)):

- **One derivation** (`bcir/lower/alias_facts.py`). `kernel_facts` reads the declaration once —
  the RID partition of (A, B, C), the element type the lowering contract names and every operand
  resource's declared size, the volatility, the hazard's fence — and every emitter of the
  elementwise claim and both R12s read it. It replaces four predicates that disagreed (L14): the
  LLVM emitter's, two all-or-nothing `restrict` rules in the C backend, and the hot-shape
  specialist's, which wrote `restrict` on all three pointers of an in-place claim.
- **The LLVM kernel** carries `noalias` on exactly the exclusive pointers, one alias scope per
  resource (`!alias.scope` its own, `!noalias` every other), clang's TBAA tag for the element
  type, `volatile` on every access of a volatile claim, and a barriered claim's `fence seq_cst`
  before the first access and after the last. **The C emitters** (kernel, gather form,
  specialist, ABI header, Q-fixed kernel) carry `restrict`, `volatile` and
  `atomic_thread_fence`; the header states the plan's contract, not "non-overlapping" for every
  claim.
- **The subset refuses what it does not generate.** An `atomic` hazard needs atomic element
  operations and an unknown one names no ordering: both were lowered to plain accesses, and every
  ordered kernel then failed its own R12. A 4-byte kernel over a resource declaring 8-byte
  elements, or naming an undeclared one, addressed the wrong bytes. All are refused by name on
  every emitter (`alias.refusal.accepted` 602 → **0**).
- **R12 holds every fact on both backends** (`bcir/verify/alias.py`), a false fact and a dropped
  one named apart, and it is total (L1). The emitter and its law now agree on every lawful kernel
  (`alias.r12.rejected` 336 → **0**), and each of 21 kinds of forged fact is named
  (`alias.r12.forgery.accepted` 1,084 → **0**) — among them an access spelled without its
  alignment, a fence narrowed to one thread, and a C read that sheds `volatile` through a cast.
- **Every self-check runs the declared aliasing** — one buffer per resource on the LLVM AOT/JIT
  harness, the C and Q-fixed self-checks and the WASM node harness (`alias.harness.unaliased`
  75 → **0**). The node harness also computed `+` whatever the claim declared, so a SUB or MUL
  kernel could never pass it (`alias.exec.failed` 9 → **0**).
- **The two paths to LLVM agree**: clang's IR for the C kernel carries the LLVM kernel's
  `noalias` parameters, TBAA types, volatility and fences (`alias.backends.disagree` 132 → **0**).

The landed half was the correctness half; this is the rest of the declared facts, and the
measurement says plainly what it buys (see the reference). **The kernel alone is at its bound**:
with three pointers at most one resource is shared, so `noalias` already carried the whole
partition, and the `-O2` code of every unique kernel is byte-identical to the parent's (112 of
112, clang 18 and 23, two x86 levels). **Inlined into a C caller, the facts pay**: the kernel's
TBAA tags share clang's type system, so LLVM proves the kernel's accesses disjoint from the
caller's own `long` data and removes one dead store and one reload per call site, which `noalias`
parameters cannot do (`alias.llvm.caller_memory` 56 → **0**; a barriered kernel keeps both, its
fences ordering the caller's memory). The scopes will pay the same way inside a kernel once one
carries two shared classes — G8's fused movement kernels. What changes besides: `volatile` and the
barrier reach LLVM, the refusals replace miscompiles, and every self-check executes the aliasing
it claims.

### G10 — escape analysis and indirect-call target narrowing — LANDED (S5-B, 2026-09-25)

*New, from the same triage. Follows G6 — escape analysis over typed regions beats it over the
opaque claim DAG.*

Neither ThinLTO nor CHA applies directly: a BCIR `Module` is whole-program by construction, so
there is no link step to be thin about, and there are no vtables. Two underlying capabilities
are missing and are worth having on their own.

- **Escape analysis.** `bounds_provenance` already records *why* a bounds contract is what it is
  (`declared_extent`, `recovered_count`, `snapshot_extent`, …). A resource whose provenance is
  `declared_extent` and whose RID never crosses a call boundary provably does not escape, which
  licenses stack placement or a bank-local arena slot instead of a heap resource — composing
  directly with the static-memory arena.
- **Indirect-call target narrowing.** `callee_sig` already carries a declared callee *type* on
  `c.call.indirect`. Narrowing it to a single admitted target over BCIR's own declared call graph
  turns an opaque effect edge into a known one, which unblocks fusion and reordering across it.

| Gate | Before | Outcome (harness row, over the cfront corpus and the fixtures of `bcir/tests/escape_fixtures.py`) |
|---|---|---|
| `exact` Resources proved non-escaping on the cfront corpus | none proved | **met, at its bound** — all 39 declared-extent local arrays: `escape.unproved` 39 → **0** |
| `exact` Indirect edges resolved to exactly one target | none narrowed | **met** — 4 of the corpus's 22 sites resolved and 7 narrowed to known functions. `icall.unknown` 22 → **15** sits at the open world's floor: each of the other 15 calls a pointer an exported function takes as a parameter. `icall.unresolved` 22 → **18**, against a floor of 16: two sites resolve only under a flow-sensitive analysis |
| `ratio` `native.*` | see baseline | **must not regress: held by construction** — the slice changes the cfront frontend and its C twin, and no module the four rows import or compile |
| `exact` The footprint behind `commute` is sound | a store read as a read; no write through a pointer, to a static or to the heap | **met** — `effects.commute.unsound` 119 → **0** over 1,867 pairs a dynamic witness decides |
| `exact` The verdicts and targets are the constructed ones | none reported | **met** — `escape.verdict.mismatch` 73 → **0**, `icall.target.mismatch` 20 → **0** over 24 generated units |
| `exact` Both rails agree | the rails disagreed on 24 units and the twin had no escape report | **met** — `effects.parity.mismatch` 24 → **0**, `escape.parity.mismatch` 200 → **0** over 200 units |

What landed (S5-B; the reference is [`BCIR_ESCAPE_ANALYSIS.md`](../kernel/BCIR_ESCAPE_ANALYSIS.md)):

- **One analysis behind three answers** (`bcir/frontends/cfront/escape.py`, and the twin's `esc_*`
  in `runtime/c/bcir_cfront.c`). It is Andersen's analysis over the whole unit, in an open world,
  and it replaces the footprint `CompileResult.commute` read. That footprint recorded every store
  as a read of its base, so two functions racing on one array were reported to commute. Both rails
  were wrong the same way, and they disagreed on 24 units besides.
- **Measured against a judge that shares no code with it.** Generated units carry their verdicts
  and targets by construction, a dynamic witness runs every pair of functions in both orders, and
  386 forms cover every declaration kind against every access form in every storage place. The
  forms found two defects of the twin's port that the corpus lacked the constructs to show.
- **`native.*` is untouched.** The rows emit their kernels through `bcir.bench`, which imports no
  cfront module and compiles no twin source.


### G11 — `ExecutionPlanV1`: the plan as bytes — **landed (S1-C, 2026-09-12)**

*New, from the 2026-09-04 review. The canonical plan cannot be Python objects if the C twin,
the MLIR rail and a resident executor are to read it.*

An append-only StreamPack v4 record family carrying what G1 makes canonical: schedule slots
(claim, stream, bin, start, duration), lifetimes and addresses (from G5), movement edges (for
G8), and the per-resource generation vectors (R11, the closure item S0-2 — landed as the
StreamPack v4 record by S0-E, which the plan carries forward). A C twin decodes it;
BCAB gains a kind for it; the ASN.1 projection follows the StreamPack precedent. The pack stays
the executable; the plan is what the pack was derived from and what every reader prices.

| Gate | Target | Outcome (harness row, counted failures over fixed corpora, 0 at the bound) |
|---|---|---|
| `exact` `plan.abi.roundtrip` | Python encode → C decode → Python re-encode is byte-identical | **met**: 26/26 corpus plans (12 programs × 2 placements + the audit fixture × 2) — `plan.abi.mismatches` 26 → **0** |
| `exact` `plan.readers.agree` | pricing, token execution, static memory and StreamPack lowering read the plan and produce identical traces | **met**: the pricer's makespan and slots, both executors' placements, the re-placement from the plan's own step costs, the static-memory lifetimes and the pack hydrated from the plan's bytes are identical on every fixture — `plan.readers.disagreements` 27 → **0** |
| `exact` Stale generation vector | a pack whose plan carries an older vector for any resource is refused by both rails | **met**: registry moved / resource declared after minting / pack older than its plan, refused on the Python rail (R11) and the C rail (`BCIR_ERR_STALE`) — `plan.stale.accepted` 6 → **0** |
| `exact` Malformed plan | truncated, duplicated, out-of-order and unknown-claim records refused before publication | **met**: 39 (variant, rail) pairs — truncated, trailing, CRC, magic, version, flags, reserved, mode, knee, duplicated claim, stream, duration, makespan, lane, width, unsorted vector, lifetime alignment, movement kind on both rails; unknown claim, phase order and a missing claim on the rail that holds the module — `plan.malformed.accepted` 39 → **0** |

What landed: `gem.execution_plan` is the abstract value — one `PlanStep` per claim carrying the
realization (candidate, lane, width, the plan's own cost) and the canonical placement (stream,
start, duration) G1 made canonical, the static-memory planner's `Lifetime` rows, the G8
`MovementEdge` family (declared, carried and verified at G11; G8 fills it since S5-C, as v3) and
the registry's generation vector; `plan_from_realization` mints it bound to the module (the
S1-B identity API) and the target, `schedule_of` / `realization_of` are the readers.
`abi.execution_plan_abi` is the frozen v1 wire format (`docs/kernel/BCIR_EXECUTION_PLAN_ABI.md`:
a 64-byte header with the `u64` fields 8-aligned, four length-prefixed record families, a CRC
trailer, the StreamPack's append-only discipline); `runtime/c/bcir_execution_plan.h` is the
freestanding C twin — `bcir_ep_verify` applies the same wire laws, `bcir_ep_check_generation_vector`
the R11 predicate, and `bcir_ep_check_pack` binds a pack to its plan by bytes (one segment per
step with the step's claim, phase, lane and width; identical vectors); `verify_execution_plan`
is the oracle's verifier (R9 structure against the module, R13 binding, the placement re-derived
from the plan's own costs, R11, the pack). BCAB gained kind 25 / format 13 with the full wire
verification in both readers and the MLIR `bcir.artifact.variant` kind; the `BCIR-ExecutionPlan`
ASN.1 module (`{ 1 3 6 1 4 1 62596 3 }`) projects it under DER, OER and JER with the native
octets surviving byte for byte. Indicative wall numbers on this host at the audit's 4,096-claim
fixture: the plan is 218 KB to the pack's 713 KB, encodes in 17.8 ms and decodes in 27.7 ms
(the pack: 40.0 / 77.2 ms); minting it — the placement plus the digest binding — costs 82 ms,
so a reader that holds the bytes reads the placement in a third of the time re-running the
dispatch takes (37 ms) and never re-derives the digest. Not claimed: a law-rail plan op (the
MLIR rail links the C decoder) and a C DER → native fast path for the plan.

### G12 — the dispatch law, work-unit budgets, resumable search — **landed (S2-C, 2026-09-13)**

*New. Turns "a solver portfolio" into a deterministic choice the certificate can name.*

A dispatch function from (region kind, instance size, requested certificate class, work budget)
to solver, recorded in the certificate with the budget, the stop reason and the bound source.
Budgets are counted in the solver's own work units — expansions, relaxations, evaluations —
never seconds, so a certificate class means the same thing on every host. Search state
(frontier, incumbent, bound, stop reason) is a content-addressed artifact; resuming from it
reproduces the same continuation. A plan diff (which claims moved, which bins changed, which
bound tightened) is the structured answer to "what is the residual gap made of".

| Gate | Target | Outcome |
|---|---|---|
| `exact` `dispatch.incumbent.first` | a legal incumbent exists at every interruption point of every solver | **met** — `dispatch.incumbent.missing` 26 → 0 over the interruption corpus (budget 0 included: the fast rail's answer stands, the exact layout no longer refuses a zero budget, the exhaustive selection is seeded with the sweep's assignment) |
| `exact` `solver.budget.units` | two runs with equal budgets and inputs produce identical plans and stop reasons | **met** — identical plans, stop reasons, expansions and state digests on the six-job corpus and the memory witness |
| `exact` Resume reproduces | continuing from a checkpoint equals the uninterrupted run | **met** — `search.resume.unavailable` 393 → 0: `exact_schedule`, `exact_layout` and `exact_selection` return content-addressed states (`SearchState`, `LayoutSearchState`, `SelectionSearchState`) and run(b₁) then resume(b₂) equals run(b₁+b₂), three legs included, on 1,118 splits of the six-job corpus, multi-phase random modules, the memory corpus and the selection corpus; a state refuses inputs it was not taken from |
| `exact` The learned ranker cannot remove a candidate | the census is identical with and without it | **met** — `dispatch.ranked` holds any ranker to a permutation of the census (`CensusError` otherwise) and `policy_ranking` orders the portfolio by the L2 gate's weights with every entry kept |
| `exact` Every certificate records its dispatch | absent | **met** — `dispatch.unrecorded` 12 → 0: `certify_schedule` dispatches through the law and records rail, solver, units, budget, stop reason, bound source and the class granted |

What landed (S2-C): `gem.dispatch` — the law as a table over (region kind, instance size,
requested class, work budget): a `TMSAO-4` request or a zero budget dispatches the fast rail
(`schedule_eft`, `first_fit_layout`, the one-sweep `optimize_scheduled`), a `TMSAO-3` request
the fast rail too because a measured-best claim needs `W` and the measured corpus (G13), and a
`TMSAO-1`/`TMSAO-2` request the proof rail (`exact_schedule`, `exact_layout`,
`exact_selection`) with the budget, expected to close up to the bounded size and to stop on its
budget above it; one runner per region kind returns the result with its `DispatchRecord`. The
exact scheduler's budget became the module's, consumed phase by phase in topological order (a
phase that closes hands the remainder on; one that exhausts it leaves the later phases pending
with the heuristic as their incumbent and the root stack as their bound), which is what makes
a checkpoint resume exactly; the memory and selection solvers keep their own units. `gem.diff`
is the plan and certificate diff — moves (stream, start, duration), re-selections (candidate,
width), re-pricings (the same candidate at another cost: the context coupling moved),
re-layouts (bank, offset), the makespans and the regret, the bounds when certificates are
given — the regret ledger generalized. Not claimed: a native solver owning a certificate
(G17), the measured rail (G13), and content-addressed *storage* of states (they are artifacts
with digests; the append-only store is G13's).

### G13 — the workload component `W` and the measured-candidate corpus — LANDED (S2-E, 2026-09-13)

*New. The scope table marked `W` "not modelled"; best-fit dispatch cannot fit work it cannot see.*

A declared workload descriptor — shapes, batch, concurrency, service-level requirement,
horizon — becomes the `W` component of `ExecutionScopeV1`, and the B1 measured schedule
artifacts (`schedule_artifact.py`) become the replay corpus and candidate database that
*informs* dispatch through the L2 replay gate (`portfolio.py`) and never decides legality.

| Gate | Target | Outcome (S2-E) |
|---|---|---|
| `exact` A scope digest separates two workloads | plans for `W₁` and `W₂` on one program carry distinct digests | **met** — `scope.workload.collisions` 36 → 0: `certify_schedule`, `certify_selection` and `certify_measured` take the declared workload, `W` is digested with the scope and `diff` names it; the same workload twice is the same scope |
| `exact` Replay-gate no-regression | a policy promoted by the corpus never loses to the incumbent on the logged episodes | **met** — `replay.subset.admitted` 24 → 0: the measured replay gate replays every logged episode of the scope or refuses, its certificate names the corpus head and the logged count, and the portfolio refuses a certificate over a subset; on the random corpus an admitted certificate is exactly "the candidate's pooled median never above the incumbent's on any logged episode" |
| `exact` The measured rail is dispatched over evidence | a TMSAO-3 request with a declared `W` and corpus evidence runs the measured rail | **met** — `dispatch.measured.unavailable` 12 → 0; without `W`, without evidence, or for a schedule or memory region the fast rail runs and the decision says which is missing |

What landed (S2-E): `kbcir.workload.Workload` — the declaration (shapes from the module's
resources, batch, concurrency, a `best-effort` / `latency` / `throughput` service level with its
budget or rate, horizon, a `static` or `dynamic` input distribution with the expected counts of
dynamic claims), integers and names only so the scope can digest it, validated on construction,
held to the module by `verify_workload`, and classed (`interactive` / `batch` / `nominal`) for
the L2 table; `scope_for(workload=)` and the three certifiers carry it as `W`. `kbcir.measured`
— the measured-candidate corpus: `MeasuredPlan` (the plan a policy selected for (program,
target, workload, Θ) as an assignment digest, the raw samples one per repeat, the PMU counters,
the host's attestation by the S0-F rig's rule, the source commit), `MeasuredCorpus`
(append-only: digests chained, the head the identity of the whole history, a corpus read back
refused when an entry was altered, removed or reordered or the chain forged, `extends` the only
relation two versions may have, duplicate evidence refused), `measure_plans` (B1's discipline
for whole plans: warm-up excluded, one lap per repeat under the OS counters, the PMU when
exposed), `from_schedule_artifact` (B1's matmul artifacts enter the same corpus with the
tenancy `unproven`, since B1 recorded none) and `replay_measured` — the L2 replay gate over
measured evidence: every logged episode of the scope, judged by the pooled median wall time, a
candidate without evidence on one episode refused rather than judged on the rest;
`ReplayCertificate` carries the corpus head and the logged count and is admitting only when it
covers the log. `PolicyPortfolio.select(theta, workload)` is now the table over (runtime class,
workload class): a runtime constraint outranks the workload; under a nominal runtime an
interactive workload takes the latency schedule and a batch one the throughput schedule.
`gem.dispatch`: the `measured` rail — a TMSAO-3 request with a declared `W`, a whole-plan
region (`path`, `selection`) and evidence in the corpus dispatches `measured_best` (units:
samples); `solve_measured` ranks the census by the corpus's pooled medians and returns the
measured-best policy's plan **re-derived from the planner** (evidence whose assignment digest
the planner no longer reproduces is stale and unused); `gem.exact.certify_measured` binds the
class to the scope with `W` and `M` inside it. The ladder now holds a measured claim to its
scope (`MEASURED_COMPONENTS` = P, H, W, M) and to the **two-target rule**: TMSAO-3 only when
the prediction interval comes from attested silicon on two materially different targets with
counters; on this host (`virtualized`) every measured certificate is TMSAO-4 and says so. Not
claimed: a silicon certificate (Stage 6); `W` in the cross-rail manifest digest
(`build_manifest` is recomputed by the MLIR verifier field for field — a manifest `W` is an
S0-D-pattern change on both rails); an input distribution beyond the expected counts of dynamic
claims; the append-only store as a service (it is a file with a chain, read and extended by a
library).

### G14 — control-plane record ABI — LANDED (S3-A, 2026-09-23)

*New, Stage 3. Lease, generation, quiescence, activation, rollback and cancellation were prose
and an `admit(map_gen, data_gen)` argument.*

Small, fixed, versioned records with a C twin and a DER/COER projection, carried across every
boundary (L2–L5 of the review's level table), so a stale generation is refused by bytes rather
than by convention. Capability-scoped handles and signatures are part of the first record, not
a later hardening.

| Gate | Target | Outcome (S3-A) |
|---|---|---|
| `exact` `control.record.bytes` | every record is bounded and versioned; an unknown version or a trailing byte is refused on both rails | **met** — `control.abi.mismatches` 29 → 0 (every kind, scope and reason survives the C twin byte for byte, its MAC accepted on both rails) and `control.malformed.accepted` 82 → 0 (one variant per wire law, refused on both rails with the same status) |
| `exact` Stale generation refused | activation with an older generation than the resident one fails at every boundary | **met** — `control.stale.accepted` 25 → 0: a record of every kind minted against a generation the plane has left, a pack or plan from an older registry (including a resource moved under unchanged maxima, and one with no vector) refused on both rails; the trusted loader and context-shard activation express the one `is_stale` predicate and `verify_control_record` holds a generation record to the module's registry (R11) |
| `exact` Quiescent switch | a generation switches only at a phase/event boundary; a switch requested mid-phase is deferred, never applied | **met** — `control.deferred.lost` 16 → 0: deferred (the resident generation unmoved, its bytes held in one pending slot), then applied exactly once at the boundary or refused there and reported; never applied early, twice, or lost. The naive row — "a mid-phase switch applied" — was already 0 on the parent (it *refused*), which is why the gate counts deferrals lost |

What landed (S3-A): `ControlRecordV1`
([`BCIR_CONTROL_PLANE_ABI.md`](../kernel/BCIR_CONTROL_PLANE_ABI.md)) — a 64-byte header (the
`expect` compare-and-swap witness, the capability, the boundary, the issuer's sequence, the
lease, the subject), one fixed body per kind (100 + 8..64 bytes, 192 declared), an HMAC-SHA256
MAC (the root key on a grant, `lease_key(root, id)` otherwise) and a CRC — the CRC a keyless
reader's corruption gate, the MAC authority. `bcir.abi.control_abi` is the codec (eleven wire
laws in one order, the encoder refusing what the decoder refuses); `bcir.gem.control` holds the
values, `registry_digest` (the generation vector's own bytes), `rollback_token`, `lease_key`,
the shared `is_stale` and **`ControlPlane`** — the resident state (generation, live artifact
and rollback target, registry, boundary counter, in-flight count, drain, an eight-lease table,
one pending switch) deciding each record applied, deferred or refused in the specification's
order (a refused record changes nothing), crossing phase and event boundaries, and admitting
packs and plans by the installed registry. `runtime/c/bcir_control_plane.{h,c}` is the
freestanding twin, decision for decision: two new statuses (`BCIR_ERR_CONTROL` 17,
`BCIR_ERR_MAC` 18, append-only), the shared SHA-256/HMAC from S3-A0, a `--api` harness for
the fail-closed laws no record reaches (a plane without a key verifies nothing), and a
structure-aware libFuzzer target that seals records under the plane's key and asserts the
plane's invariants after every operation. `bcir/asn1/BCIR-ControlPlane.asn1`
(`{ 1 3 6 1 4 1 62596 4 }`) projects the record under DER, canonical OER and JER — the body a
CHOICE whose alternative is the kind — and holds decoded values to the codec's laws.
`tools/perf/gemplus_baseline.py --group control` measures six exact rows over one fixture
module both rails and `tools/c/check_runtime.sh` grade; the parity traces compare every
verdict, refusal, status and resident state digest after every operation of 52 scenarios
(`control.decisions.nonconforming` 64 → 0, `control.traces.divergent` 52 → 0). No BCAB kind (a
bundle is immutable; a control record is a decision with a lifetime) and no MLIR source. Not
claimed: the BCIR UAPI (still unfrozen until UART and virtio-blk demonstrate their lifecycles);
a transport (G15 carries these records; a boundary here is a function call); a signature scheme
(HMAC under a shared root key proves possession of the key); capability enforcement beyond the
record; replay protection beyond sequences, the `expect` witness and lease ids that never recur.

### G15 — the live shared ring — LANDED (S3-B, 2026-09-23)

*New, Stage 3. The telemetry frame was frozen and byte-identical; the transport under it was not
built.*

A single-producer/single-consumer shared ring with head/tail, acquire/release publication,
per-slot sequence numbers, a declared overwrite or backpressure policy and exact loss
accounting — the "version-zero triple" of the 2026-09-03 analysis — carrying telemetry records
first and G14 control records second, with restart, stale-generation, wrap, saturation and
peer-death tests on both rails.

| Gate | Target | Outcome (S3-B) |
|---|---|---|
| `exact` `ring.loss.accounting` | records lost to overwrite are counted exactly; a consumer that falls behind sees the count, never a torn record | **met** — `ring.loss.unaccounted` 140 → 0 and `ring.torn.delivered` 140 → 0 over 70 scripted scenarios on both rails; on the parent a reader a lap behind received the survivors and no count, and a slot read mid-rewrite came back with the fields of two records and no error. The concurrent runs (threads; processes with a peer SIGKILLed and taken over) end with nothing torn or unaccounted (`ring.concurrent.violations` 6 → 0), race-free under ThreadSanitizer |
| `exact` Sequence continuity | gaps, reorders and duplicates are reported as the frame ABI already does for frames | **met** — `ring.sequence.misreported` 22 → 0: the intake and the BTLM decoder express one predicate (`SequenceTracker`; the frame decoder's counts unchanged over 20,000 random streams) |
| `ratio` `ring.throughput` | records per second against a `memcpy` floor of the same bytes, indicative on shared hosts | **measured** — 26× on the reference host (the baseline, the slice's first measurement). There it is dominated by thread placement: pinned per vCPU pair it read ~13–49× within one hour, and a minimal unchecked Lamport queue ~1.1–6× under the same pinning, so no ring change is attributable on that host. INDICATIVE (host-dependent); a faithful A/B needs pinned threads on an attested host |

What landed (S3-B): the version-zero triple. **TelemetryEnvelopeV0**
([`TELEMETRY_ENVELOPE_ABI.md`](../kernel/TELEMETRY_ENVELOPE_ABI.md)) — a 64-byte header carrying
source, session, generation, signal, sequence, the producer's own loss count and a clock with its
unit, a fixed payload per kind (a sample, or the frozen DataDNA record) and a CRC; wire laws in one
order on both rails, one spelling per record. **The generated signal table** — every built-in
registry definition as a 64-byte row, `runtime/c/bcir_signal_table.h` generated and drift-checked,
the BCIR/vendor/device ID ranges and the unknown-required-signal law. **The host intake** — the
wire laws, a bounded stream table, continuity classified before any refusal, unknown signals and
stale generations refused (`is_stale`, G14's predicate). **The live ring**
([`BCIR_LIVE_RING_ABI.md`](../kernel/BCIR_LIVE_RING_ABI.md)) — a region of seven one-writer
cache lines and `slot_count` slots: a per-slot seqlock under acquire/release publication,
BACKPRESSURE (refuse and count) or OVERWRITE (lose and count, exactly), double-buffered
accounting, and epochs with takeover of a peer proved dead; CONTROL rings are BACKPRESSURE with
slots that carry the control record's declared bound, and the 52 G14 scenarios decide identically
through one (`ring.control.divergent` 104 → 0). `bcir/gem/ring.py` is the oracle,
`runtime/c/bcir_ring.{h,c}` the freestanding C11 twin; four statuses appended
(`BCIR_ERR_TELEMETRY` 19, `_RING` 20, `_FULL` 21, `_BUSY` 22). Every scripted scenario decides
identically on both rails down to the region's bytes after every operation
(`ring.traces.divergent` 70 → 0), every malformed region and envelope is refused with its
declared status (`ring.malformed.accepted` 112 → 0), stale epochs and generations are refused
(`ring.stale.accepted` 10 → 0), and the table and corpus are byte-identical on both rails
(`ring.abi.mismatches` 29 → 0). The C gate adds ThreadSanitizer (and the race it must report
when the atomics are made plain), the seqlock-removed mutant it must fail, -O0 == -O3 == the
oracle, and a libFuzzer target over hostile and honest regions; a committed fault table injects
22 defects across both rails and every one is caught by its own row. The lease-key cache G14 deferred
landed with it (a lease's key derived once at the grant; leased records now verify as fast as
root-key ones). No MLIR source, no ASN.1 module and no BCAB kind: version zero carries no
compatibility promise. Not claimed: MPSC; death detection (a takeover needs the embedding's
proof); blocking or wake-up; authentication of what the ring carries; a transport beyond one host;
any v1 freeze before the UART and virtio-blk traces.

### G16 — data-plane hand-off — LANDED (S3-C, 2026-09-24)

*New, Stage 3. The C++ seam is specified and single-node real; this makes its contract hold.*

Borrowed zero-copy views with explicit lifetime, generation gating at `admit()` against the
live registry generation, the dynamic-graph builder that freezes a fresh StreamPack per step
through the C/IR rail, and the manifest-of-shards format for graphs too large to ship as one
pack. The node level (MPI/NCCL) stays a declared stub until a cluster exists.

| Gate | Target | Outcome (S3-C) |
|---|---|---|
| `exact` No copy where a borrow suffices | the hand-off moves bytes once; a view outliving its owner is refused | **met**. `handoff.copies` 80 → 0: every segment view the C++ seam's dispatches read lies inside the slot the view names, and the bytes are written once. `handoff.lifetime.unrefused` 68 → 0: a released, reused, aborted, forged or returned handle or view is refused `BCIR_ERR_LIFETIME` on all three rails, and so is each of the ten C++ witnesses (a view after its owner's scope or its arena, a moved owner, a double return, a foreign arena …). On the parent, a view into a reused buffer dispatched the next step's bytes without any error, and a freed one read freed memory (ASan) |
| `exact` Generation gating | `admit()` refuses a pack older than the registry generation | **met**. `handoff.stale.admitted` 42 → 0, `handoff.stale.dispatched` 90 → 0, `handoff.fresh.refused` 90 → 0. Admission is the live plane's one predicate (`bcir_ctl_admit_pack`; the manifest gate shares `bcir_ctl_pack_registry_digest`). Dispatch runs only what was admitted at the resident generation *of the same registry*: a restarted plane under another registry is refused. On the parent's own seam, `admit(data, len)` admitted 9 of 9 stale packs, 8 of 9 when handed the live maxima, and `dispatch()` ran every one |
| `exact` Shard manifest | shards by digest reassemble to the whole-pack bytes | **met**. `handoff.shards.mismatches` 392 → 0 (manifest, frame and shards identical on the oracle, the C twin and the C++ cut; every whole reassembles byte for byte), `handoff.shards.malformed.accepted` 68 → 0, `handoff.reentry.divergent` 115 → 0 (every shard, admitted and run by itself, reproduces the whole's dispatch) |

What landed (S3-C):

- **The pack table** ([`BCIR_DATA_PLANE_HANDOFF.md`](../kernel/BCIR_DATA_PLANE_HANDOFF.md)):
  `bcir/gem/handoff.py` ↔ the freestanding `runtime/c/bcir_handoff.{h,c}`.
  - Fixed slots over the caller's storage, with epoch-bearing handles that never wrap.
  - Write once, borrow and pin, and release; a pinned slot retires instead of being reused under
    a reader.
  - Admission records the generation and the registry digest. Dispatch runs as a plane phase, so
    a switch requested mid-dispatch lands at its boundary.
  - The state digest is compared after every operation on all three rails
    (`handoff.traces.divergent` 77 → 0; `handoff.decisions.nonconforming` 349 → 0).
- **The per-step freeze** `bcir_hydrate_generations` ↔ `freeze_claims`, byte-identical. A v4
  pack is bound to the live registry, and a step that touches a resource its registry does not
  declare is refused at the freeze (`handoff.builder.violations` 422 → 0).
- **The manifest-of-shards** BSHM v0
  ([`BCIR_SHARD_MANIFEST_ABI.md`](../kernel/BCIR_SHARD_MANIFEST_ABI.md)): the hydrated-layout
  law, canonical sub-packs and a frame, one total reassembly predicate. `BCIR_ERR_LIFETIME` 23
  and `BCIR_ERR_SHARD` 24 are appended.
- **The C++ seam** ([`CPP_HANDOFF_BOUNDARY.md`](../languages/CPP_HANDOFF_BOUNDARY.md)).
  - `PackArena`, `Reservation`, `PackOwner`, `PackView` and `Borrow` over the table.
  - `Orchestrator::admit` is no longer virtual.
  - The **dynamic-graph backend is real**: `GraphBuilder` freezes straight into a slot, and
    `step()` is freeze → admit → run → release.
  - The distributed backend's partition and `cut()` are real, while cross-node dispatch stays a
    stub that throws.
- **Timing.** `handoff.dispatch.overhead` went from 1.95× to about 1.01× of the direct C walk.
  The parent re-verified the whole pack twice per dispatch; every per-dispatch check is now O(1),
  and the verification runs once, at `admit()`.
- **The gates.**
  - The C gate section, with its dispatch-generation mutant.
  - The C++ gate, with its double-return mutant, ASan and UBSan.
  - A libFuzzer target over manifests, shard sets, table scripts and freezes.
  - The decoder campaign's `manifest` surface.
  - A committed fault table: 34 injected defects across the oracle, the C twin and the C++ seam,
    each caught by its own row. The table's first sweep found two defects in the gate itself: a
    frame spelled three times in the oracle, and a corpus-build traceback.

Not claimed: a cross-node transport, a pack table shared across processes, and reduction
across ranks.

### G17 — compact indexed planner, then native parity — LANDED (S4-A, 2026-09-24)

*New, Stage 4. The profile's hot spot: Python objects per claim, immutable values rebuilt.*

Replace per-claim dataclass churn with compact indexed arrays behind the same API, proved by
byte-identical plans over the corpus; then the proposal's CXX2/CXX3 native planner, which may
own a certificate only after it reproduces the Python plan byte for byte over a generated
corpus — the same way the C twins earn their rails.

| Gate | Target |
|---|---|
| `exact` `planner.parity` | identical plan bytes before and after, and Python versus native |
| `exact` `planner.calls` | Python call count at scale 8 (6.06 M in the profile) reduced by a stated factor |
| `wall` `audit.kbcir-streampack.scale4` | indicative only |

What landed (S4-A):

- **The compact planner** (`bcir/kbcir/realize.py`), behind the same API.
  - The offer is one derivation, `fused_offer`: per claim, row tuples `(lane, width, name,
    base, rw)` from one enumeration (`_offer_rows`) over one arithmetic (`_base_cost`), with the
    CSE and deforestation discounts applied in the same pass, and no `Candidate` or `CostVector`
    built. `fused_candidates` and `result.cand_map` (a lazy `OfferMap`) are views of it.
  - `optimize` derives the weights once per phase and prices each realization once for both
    path contexts (`_edge_cost_pair`, which `edge_cost` now delegates to). It relaxes each column
    against the previous column's cheapest narrow and wide predecessor, first on a tie, exactly
    as `dag_shortest_path` does, over two flat arrays.
  - The pre-G17 planner is kept verbatim as `realize_reference`, read only by the parity gate.
- **R9's single-candidate re-derivation.** `verify_plan` prices only the realizations the plan
  names, from the same offer (`fused_offer(module, h, only=...)`), and derives the weights once
  per phase.
- **The native planner** (`runtime/c/bcir_kplan.{h,c}`, freestanding;
  [`BCIR_PLANNER_ABI.md`](../kernel/BCIR_PLANNER_ABI.md)).
  - It reads the planner's whole input as one version-zero record (BKPI) and writes the plan as
    another (BKPR).
  - Its arithmetic is 128-bit and exact over the declared domain. It refuses only a value the
    record cannot carry, exactly when the Python encoder does. `BCIR_ERR_PLANNER` 25 is
    appended.
- **Measured.**
  - `planner.calls` fell from 3,419,172 to 589,858 at scale 8 (5.80×; 5.76× at scale 4) as
    `pstats` totals; counted per code object at AUDIT-0 it is 3,549,217 to 655,393 (5.42×; 5.38×
    at scale 4). That is
    CPython 3.11 on the parent; the tests compare the two planners in one process, because counts
    differ between interpreters.
  - `verify.plan.scope.overhead` fell from 1.07 to about 0.73.
  - The native planner plans the 4,096-claim audit fixture in about 3.4 ms, against about 33 ms
    for the compact planner and 73 ms for the reference on this host. At scale 8 it takes 29 ms,
    against 421 and 754.
  - The review's 6.06 M was the whole K_BCIR→StreamPack chain at scale 8 before S0-A made R9
    re-derive the offer; that chain now reads 3.51 M, down from 9.20 M.
  - `audit.kbcir-streampack.scale4` (`wall`, indicative) was measured A/B against the parent
    on one host, over three alternating rounds with the median of five runs each: 201–219 ms
    before, 117–137 ms after, with the same result digest. The chain still runs `verify`
    (1.65 M calls at scale 8, untouched), `hydrate_pipelined` and `verify_pack`, so the
    planner's 5.8× shows up as about 1.6× on the whole chain.
- **The gates.**
  - The exact rows, each at 0: `planner.parity` 8,430 → 0, `planner.malformed.accepted` 148 → 0
    and `planner.r9.misjudged` 232 → 0.
  - The C gate section, with its carry mutant.
  - A libFuzzer target.
  - The decoder campaign's `planner` and `realization` surfaces.
  - A committed fault table of 29 defects, each caught by its own row. Its first sweep missed
    three, and in each case the witness, not the code, was wrong (L11).

Found and fixed inside the slice:

- R9 never bound a step to the phase that declares its claim. A forged phase on a first step
  passed.
- R9 answered two forgeries with a traceback: a plain-int lane, and an unhashable phase.

Not claimed: the MLIR `-bcir-plan` pass (unchanged); the CXX3 joint solvers (Python only); a
certificate produced natively.

### G18 — incremental re-verification and delta StreamPack — LANDED (S4-B, 2026-09-24)

*New, Stage 4. Incremental plans are only honest if the laws are re-checked incrementally
**and** the incremental verifier is proven equal to the full one.*

Dependency-scoped re-verification of the R-laws after a delta plan, a delta StreamPack that
re-emits only changed segments, and the differential that keeps both truthful.

| Gate | Target |
|---|---|
| `exact` `verify.delta.identity` | delta verification equals full verification over the corpus, including every injected violation |
| `exact` Delta pack identity | a delta-emitted pack equals the full re-emission byte for byte |
| `ratio` `kbcir-streampack.delta` | incremental re-plan against the full re-plan, a stated mechanism |

What landed (S4-B; the reference is [`BCIR_DELTA_CHAIN.md`](../kernel/BCIR_DELTA_CHAIN.md)):

- **The declared delta** (`bcir/kbcir/delta.py`).
  - A `Delta` carries claim and resource replacements, each addressed by its own id or RID, so a
    delta keeps the module's shape.
  - Every rail refuses what v0 does not admit with `DeltaError`, before anything moves: a
    malformed or undeclared replacement, a module declaring a claim id twice (one predicate,
    `_unique_where`), a module changed outside a delta (its revision moved, S1-B).
  - `apply_delta` is the reference application, sharing everything it does not replace.
- **The incremental plan.** `IncrementalOffer` keeps `fused_offer` with its position indexes and
  re-derives only the delta's dependency cone: the edited claims, later readers of an operand
  written differently, later holders of an identity that moved, claims reading a resource whose
  tier moved. The discount is one rule table (`realize._DISCOUNT`) both evaluations read.
  `IncrementalPlan` re-relaxes through the one relaxation `optimize` runs
  (`realize._relax_column`) and stops at the first column that leaves the next one's input as it
  was. The constant shift beyond it is lazy (a Fenwick tree), and the path is spliced where it
  rejoins the old one. A count edit re-relaxes one column of 512; a read edit, two.
- **The delta StreamPack** (`bcir/gem/delta_pack.py`). Per-record encodings are joined in chunks
  of 256. A delta re-emits only the changed steps' records (`streampack.step_records`, which
  `hydrate` also uses), the double buffers of the transitions whose reads moved, and the
  replaced resources' generation records. They are checked and written by the encoder's own
  contract functions and writers, in its order, so a pack the wire refuses raises what `encode`
  raises, and the next delta re-emits in full.
- **The incremental verdict** (`bcir/verify/delta.py`).
  - The three verifiers were refactored into units (per claim, pair, step, cost, segment,
    prefetch), and stay byte-identical over 13,288 modules and 45,195 plan/pack verdicts.
  - `VerifyState` re-derives only the units whose inputs moved. What moved is found by object
    identity, never by asking the planner, and with an offer of its own (L9).
  - It rebuilds, counted, only outside the delta's shape and for modules with event phases (EV3
    reads the whole flow).
- **`DeltaChain`** (`bcir/gem/delta_chain.py`) advances all three. Every link equals `full_chain`
  of the declared module.
- **Measured.**
  - A one-claim delta of the audit fixture costs **491 calls** at scale 8 (32,768 claims), and
    491 at scale 4. The chain from scratch costs 10,855,666 on the parent and 10,142,998 on this
    tree, about 20,650× in one process.
  - `kbcir-streampack.delta` is ~0.0098 at scale 4 (1.8 ms against 226 ms) and ~0.007 at scale 8
    (~17–20 ms against 2.38 s).
  - What remains linear is C-level list copying and the pack's one join and CRC, so the time is
    not constant; the calls are.
  - Building the chain costs ~1.45× one chain from scratch.
  - `audit.kbcir-streampack.scale4` (`wall`, indicative) A/B against the parent: 137–151 ms
    before, 144–145 ms after, neutral. The unit refactor adds 1–4 calls per record to
    `hydrate`, `encode`, `verify_plan` and `verify_pack`; `verify`'s claim laws dropped from
    1.65 M to 0.58 M calls at scale 8.
- **The gates.**
  - The exact rows, each at 0: `planner.delta.parity` 2,064 → 0, `pack.delta.identity`
    2,064 → 0, `verify.delta.identity` 4,128 → 0 and `delta.malformed.accepted` 51 → 0.
  - The corpus: 258 cases × (a build + 7 deltas) over every claim and resource field, the
    offer's cones, the wire's refusals with their repair, and the event laws, plus a forged plan
    and pack on every step.
  - A committed fault table of 31 defects, each caught by its own row. Its first sweep missed
    four: an unobservable counter (removed), a forgery pair the rotations could never schedule,
    and two unit paths reachable only through a stale plan (L11).

Found and fixed inside the slice:

- `apply_delta` admitted a module declaring a claim id twice when the delta named another claim;
  the states refused it.
- A `Delta` whose replacements were not tuples raised a `TypeError`, not a verdict (L1).
- Sharing the relaxation first cost `optimize` a call per column. Weighing each phase once per run
  of columns cancels it: `planner.calls` stays 589,858 (655,393 counted per code object, AUDIT-0).

Not claimed: a native twin of the delta chain; incremental verification on the MLIR rail; deltas
that insert, remove or move claims or resources or change the scope; incremental event laws;
sublinear wall time (the per-delta copies are O(n) at C speed).

### SP-ENC — the StreamPack encoder's record layouts, compiled — LANDED (2026-09-25)

*A performance slice with no law in it: S4-B's first recommendation. The encoder was 74% of the
calls of the chain from scratch.*

- **What landed** (`bcir/abi/streampack_abi.py`). Each record kind is one function, which builds
  the record one of two ways:
  - a plain record -- every field of its exact type, no fence names -- in one `struct` call,
    through the precompiled layout of its shape (its string lengths and array counts, cached per
    kind up to 1,024 shapes);
  - any other record, and any plain one a layout cannot carry, field by field, refused exactly as
    the `_Writer` rail refused it.

  The encode contract takes an exact fast path per record and falls through to the full check.
- **`struct` is not the contract** (L4). It packs `True` and any object with `__index__`, and the
  wire refuses both, so a layout only ever sees exact types. An `int` subclass the contract
  accepts takes the field path.
- **The reference** is the encoder as it was before, kept verbatim
  (`bcir/tests/encode_fixtures.py::encode_reference`). `streampack.encode.parity` holds the two
  byte for byte and refusal for refusal over:
  - every honest pack in every wire version and spelling;
  - every field of every record kind forged, one field and two at a time;
  - every forged record handed to the record functions directly.

  The C twin's re-encode still equals the Python encoding byte for byte.
- **Measured** (CPython 3.11, one process):

  | Row | RED (parent) | GREEN |
  |---|---:|---:|
  | `streampack.encode.calls` (`exact`, scale 8) | 7,543,875 | **989,245** (7.6× fewer) |
  | `streampack.encode` (`ratio`, scale 4) | 1.0 | **~0.30** (3.3× faster) |
  | `kbcir-streampack.full.calls` (`exact`, scale 8) | 10,110,215 | **3,555,585** (2.8× fewer) |
  | `streampack.encode.parity` (`exact` guard) | 0 | **0** |

  The delta chain re-emits its records through the same functions: a one-claim delta falls from
  491 to 472 calls at scale 8, and the chain from scratch it is measured against from 10,142,998
  to 3,588,368.

- **What the residual is made of.** About 2 µs per segment and 1.2 µs per prefetch remain: the
  string encodes, the exact-type tests, the shape lookup and the one `pack`. That is the
  per-record floor of a pure-Python encoder, and the next step down is native (the C twin, which
  the runtime already has). In the chain from scratch, the planner and the three verdicts are now
  the larger share.
- **The gates.** `tools/perf/check_encode.py` is the gate. `tools/testing/faults/encode.json`
  injects 22 defects, each caught by its own row. Two of them take the saving itself away (a
  plain path never taken), and `streampack.encode.calls.over` catches those.
- **Found inside the slice.**
  - The first plain layout read a missing fence array (`None`) as an empty one, where the field
    path refused it (L14).
  - The first fault sweep charged one defect to the wrong row. The call floor refuses to time
    two encoders that disagree, and its refusal hid the parity row's finding; the gate now
    grades each row on its own (L1).
  - The array helpers walked an array twice, which is sound only for the tuple or list the plain
    layouts admit; the field path hands them everything else, so an iterable that yields its
    items once raised `struct.error` where `_Writer` packed it (L14). An array that is not a
    tuple or a list is now walked once, as `_Writer` walks it.

Not claimed: `decode` is unchanged; no native encoder in the oracle.

---

## 4. The sublinearity question, answered precisely

The proposal asks for 4× workloads to grow "well below 4×". The honest statement, which the
report already makes and this roadmap adopts:

> If the algorithm must inspect or emit every item, **Ω(n) makes 4× the asymptotic floor.**
> Sublinear total time is possible only by changing the *admitted work*: incremental/delta
> plans, templates, compression, sparsity, memoization, resident state, or avoiding
> materialization. That is valuable — and it is a **different certificate**.

So the baseline rows split into two kinds, and they are graded differently:

**Ω(n)-floored rows.** `audit.iterative-phase-dag` (5.78× for 4× claims),
`audit.bounded-overwrite-ring` (4.03×), `q8-q4-blocks` (3.95×), `lstm-gru` (4.04×). These are
at or near their floor already. The available win is the **constant factor**, and a slice
claiming more than that is claiming something impossible. `4.03×` for 4× work is a *result*,
not a defect.

**Rows where the admitted work can change.** `optimize_scheduled` (quadratic → linear, G2),
the triple digest (three hashes → one, G3), `kbcir-streampack` at 71.67× for 64× claims
(incremental plans). These are where sublinear-in-the-old-work is genuinely available, and
each must say **which mechanism** bought it — delta, cache, or avoided materialization —
because the certificate class depends on it. A cached result is TMSAO-4 unless the cache's
invalidation predicate is part of the scope.

---

## 5. The learned-optimization boundary

ML may generate candidates, rank a frontier, predict residuals, choose measurement locations,
or forecast resource pressure. It may **not** decide legality, silently alter an in-flight
plan, or disable a check.

Promotion requires: a finite preverified candidate vocabulary; measured out-of-sample
evidence; hard capacity/policy checks; a quiescent generation switch; W^X and
signature/provenance checks; rollback and stale-generation rejection.

This is the same boundary the security audit enforced on the certificate: a model that ranks
candidates is inside the scope `A`, and its generation belongs in `G`. A model that changes
what is *legal* is outside the architecture entirely.

---

## 6. Order of work — the six stages

Re-staged on 2026-09-04 (the review in
[`BCIR_GEMPLUS_TMSAO_STAGED_PLAN_2026-09-04.md`](BCIR_GEMPLUS_TMSAO_STAGED_PLAN_2026-09-04.md)
§6–§7 carries the exit gates and the PR-sized sections). Stage-local ids `S0-n` are the
correctness-closure items that are prerequisites rather than GEM+ slices.

```
Stage 0  correctness closure remainder     S0-1 two-rail hash widening (B7)             <- LANDED (S0-D)
                                           S0-2 R11 per-resource generation vectors     <- LANDED (S0-E)
                                           S0-3 verify checkpoints in bcir-optimize/-hydrate + the inert fixtures  <- LANDED (S0-B)
                                           S0-4 EV1–EV3 in verify_all                 <- LANDED (S0-A)
                                           S0-5 module-scoped verifier walks             <- LANDED (S0-B)
                                           S0-6 shared structural-law corpus, both rails    <- LANDED (S0-C)
                                           S0-7 R9 re-derives offer/cost/feasibility; C R9 width/cost  <- LANDED (S0-A)
                                           S0-8 lowering tail contract; convolution overflow fixture  <- fixture + checked arithmetic LANDED (S0-C); tail contract LANDED (S0-G)
                                           S0-9 ODS→IRDL inventory gate                  <- LANDED (S0-B)
                                           S0-10 bcir-performance-audit rename + wording sweep  <- LANDED (S0-A)
                                           G7   native measurement repair          <- LANDED (S0-F)
Stage 1  one canonical plan and its ABI    G1 → G3 → G11 → G5               ALL LANDED: G1 (S1-A); G3 (S1-B); G11 (S1-C); G5 (S1-D)
Stage 2  best-fit solver portfolio         G2 → G4 (first TMSAO-2) → G12 → G6 → G13   ALL LANDED: G2 (S2-A); G4 (S2-B); G12 (S2-C); G6 (S2-D); G13 (S2-E)
Stage 3  IPC at every level                G14 → G15 → G16                  ALL LANDED: G14 (S3-A); G15 (S3-B); G16 (S3-C) — exit gate met
Stage 4  performance program               G17, G18                         ALL LANDED: G17 (S4-A); G18 (S4-B) — exit gate met; the encoder compiled (SP-ENC)
Stage 5  movement, alias, escape           G8, G9 remainder, G10        ALL LANDED: G9 (S5-A); G10 (S5-B); G8 (S5-C)
Stage 6  physical evidence                 two targets, PMU/energy — hardware-gated
```

G0 is landed. Stage 1 needs S0-1 and S0-2 (the identity the plan binds to and the vectors it
carries); Stage 2 needs G1 and G11; Stage 3 needs G11, and G14 precedes G16; Stage 4 needs G1
and G18's differential; Stage 5 needs G6; Stage 6 needs hardware. G3 and G7 are out of
dependency order on purpose: both are small, and each removes a false number from the table.

The [advanced-technique triage](BCIR_ADVANCED_TECHNIQUE_TRIAGE.md) records why the rest of the
standard advanced-compiler catalogue is absent: four techniques are already built, five are the
slices above under other names, and six belong to LLVM — where BCIR's job is to supply the
declared fact, not to reimplement the pass.

---

## 7. What this roadmap will not claim

- **No "TMSAO achieved" before G4 and multi-target evidence.** The report is explicit that
  optimality claims need repeatable evidence on at least one x86 CPU and one materially
  different target, with PMU counters, and this host has neither PMU nor RAPL.
- **No silicon certificate from a virtualized measurement.** G7 exists to make that refusal
  mechanical instead of a matter of discipline.
- **No optimality claim on a row with no lower bound.** No row is in that state since
  2026-09-30. The thirteen that were measure their floor in the same run as their value (§0.3),
  and a floor that is loose is reported as the headroom it is, not tightened by assumption.
- **No sublinear claim on an Ω(n) operation** without naming the admitted work that changed.
- **No IPC claim beyond one host.** Since G15 a second process runs the ring's contract over a
  shared mapping (and is SIGKILLed and taken over). Since G16 a shard set is a format that nodes
  can admit and run, but it has crossed no network. A device has not run the ring either, and the
  node level stays a declared stub until a cluster exists.
- **No cached or incremental result above TMSAO-4** unless its invalidation predicate is in the
  scope and the incremental verifier has been proved equal to the full one.

---

## 8. Current state, 2026-09-30

`tools/perf/gemplus_baseline.py --compare`, run on a host that is not the baseline's (Python
3.11, no PMU). Every group was measured, and no row regressed (2026-09-30, the development
container). Where a row's floor is measured in the same run (§0.3), the reading gives the value
and then the floor.

| Row | Slice | Baseline | Today | Verdict |
|---|---|---:|---:|---|
| `pricing.eft.divergence` | G1 | 1.9922 | **1.0** (S1-A, 2026-09-05) | GAIN, at the bound — one artifact; the retired pricer still reads 1.9922 on the fixture as the witness |
| `optimize_scheduled.slowdown.512` | G2 | 69.2× | **6.27×** (S1-A) → **3.5×** (S2-A, 2026-09-13) → **2.8×** (the hazard frontier, 2026-09-30; 2.55× in this run) | GAIN, under the 4× bound (A/B on one host). The serial chain's O(n²) hazard-edge residual is closed |
| `optimize_scheduled.edges.512` | G2 | 130,816 | **511** (2026-09-30) | GAIN, at the bound. The dispatch reads each resource's frontier: n − 1 edges on the chain, its proved floor |
| `optimize_scheduled.general.slowdown.512` / `sweep.replacement.fraction` | G2 | 44.5× / 1.0 (S1-D, this host) | **4.7× / 0.0625** (S2-A, 2026-09-13) | GAIN, the fraction at the bound — 256 step-shortening trials each re-place one phase of sixteen; the assignment is the reference sweep's claim by claim |
| `static_memory.digests.2048` | G3 | 3 | **1** (S1-B, 2026-09-12) | GAIN, at the bound — one digest per plan-and-verify chain; the verifier still recomputes at a trust boundary |
| `plan.abi.mismatches` / `plan.readers.disagreements` / `plan.stale.accepted` / `plan.malformed.accepted` | G11 | 26 / 27 / 6 / 39 | **0 / 0 / 0 / 0** (S1-C, 2026-09-12) | GAIN, at the bound — the plan has bytes: every corpus plan survives the C twin, every reader reproduces its trace from the bytes, every stale and malformed fixture is refused on every rail that can see it |
| `memory.suboptimal.fraction` / `memory.worst.ratio` / `memory.real.bytes` | G5 | 38.6% / 1.6154× / 1,344 B | **0% / 1.0 / 832 B** (S1-D, 2026-09-12) | GAIN, at the bound — the bounded exact solver proves every corpus fixture and the witness reproduces the report's worst case; the two-phase alias fixture is refused against the token placement and gets disjoint storage when planned from it |
| five `wall` rows | G0–G3 | — | 1.5–3× faster; `optimize_scheduled.512` 1,148 → 83 ms and `static_memory.plan.2048` 196 → 114 → 84 ms (S1-D's alias sweep) A/B on one host | INDICATIVE — a faster host and interpreter, not evidence; the A/B is the same host |
| `eft.suboptimal.2domains` / `eft.worst.2domains` / `eft.mean.2domains` (+ the 3-domain rows) | G4 | 11.07% / 1.1333× / 1.0078 | **0 / 1.0 / 1.0** (S2-B, 2026-09-13) | GAIN, at the bound — the proof rail proves every instance; the heuristic's numbers are kept as witness rows |
| `optimize_scheduled.quality` / `solver.unproved.fraction` / `solver.gap.p95` | G4 | 1.00696× / 1.0 / 0.0625 | **1.0 / 0 / 0** (S2-B, 2026-09-13) | GAIN, at the bound — every certificate carries L, U and both gaps |
| `search.resume.unavailable` / `dispatch.incumbent.missing` / `dispatch.unrecorded` | G12 | 393 / 26 / 12 (the parent tree) | **0 / 0 / 0** (S2-C, 2026-09-13) | GAIN, at the bound — every proof-rail solver resumes exactly, has an incumbent at every interruption point, and every certificate names its dispatch |
| `regions.unexpanded.claims` / `objectives.unverified` | G6 | 542 / 2 (the parent tree) | **0 / 0** (S2-D, 2026-09-13) | GAIN, at the bound — every claim in a verified region whose expansion is the module; every objective admitted with its laws |
| `native.*` (four rows) | G6 | 5.58× / 11.68× / 1.27× / 0.98–1.01× (the report's host) | 4.44× / 15.56× / 1.314× / 1.004× on this host (S2-D), A/B against the parent 4.53× / 15.00× / 1.315× / 1.003× | no regression — measured through `bcir.bench` on a `virtualized` host: a guardrail, not a silicon certificate. Host-dependent, so INDICATIVE off the baseline host and read as the same-host A/B |
| `scope.workload.collisions` / `replay.subset.admitted` / `dispatch.measured.unavailable` | G13 | 36 / 24 / 12 (the parent tree) | **0 / 0 / 0** (S2-E, 2026-09-13) | GAIN, at the bound — `W` in every certificate's scope, a corpus certificate covers the log or is refused, the measured rail runs over evidence; every measured certificate on this `virtualized` host is TMSAO-4 by the two-target rule |
| `control.abi.mismatches` / `control.malformed.accepted` / `control.stale.accepted` / `control.deferred.lost` / `control.decisions.nonconforming` / `control.traces.divergent` | G14 | 29 / 82 / 25 / 16 / 64 / 52 (the parent tree) | **0 / 0 / 0 / 0 / 0 / 0** (S3-A, 2026-09-23) | GAIN, at the bound — the control plane has bytes: every record survives the C twin, every wire law refuses on both rails with one status, stale generations are refused at every boundary, a mid-phase switch is deferred and decided exactly once, and the two rails' traces are identical to the state digest |
| `ring.abi.mismatches` / `ring.malformed.accepted` / `ring.loss.unaccounted` / `ring.torn.delivered` / `ring.sequence.misreported` / `ring.stale.accepted` / `ring.traces.divergent` / `ring.control.divergent` / `ring.concurrent.violations` | G15 | 29 / 112 / 140 / 140 / 22 / 10 / 70 / 104 / 6 (the parent tree) | **0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0** (S3-B, 2026-09-23) | GAIN, at the bound — the transport has bytes and laws: nothing torn, nothing unaccounted, continuity as the frame ABI reports it, stale epochs and generations refused, the two rails identical to the region's bytes, and the same with the peers truly concurrent and dying |
| `ring.throughput` | G15 | 26× (the slice's first measurement, the reference host, as the ratio of the medians of five repeats) | 24–44× unpinned, ~13–49× pinned per vCPU pair, on that host. Each side's best of 16 repeats since NATIVE-PAIRED: 15.0–19.0× over twelve runs of one build on a four-vCPU VM, where the medians' ratio read 16.3–44.9× | INDICATIVE — host-dependent: two threads hand a 124-byte envelope across cores against one thread's `memcpy`; placement dominates (a minimal unchecked queue reads ~1.1–6× under the same pinning). The best repeats read lower than the medians, so a reading below 26× is the instrument's until the baseline is re-read on its host |
| `handoff.stale.admitted` / `handoff.stale.dispatched` / `handoff.fresh.refused` / `handoff.lifetime.unrefused` / `handoff.copies` / `handoff.builder.violations` / `handoff.decisions.nonconforming` / `handoff.shards.mismatches` / `handoff.shards.malformed.accepted` / `handoff.reentry.divergent` / `handoff.traces.divergent` | G16 | 42 / 90 / 90 / 68 / 80 / 422 / 349 / 392 / 68 / 115 / 77 (the parent tree) | **0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0** (S3-C, 2026-09-24) | GAIN, at the bound. The data plane has laws: bytes are written once and read in place, a dead view is refused, only what the live plane admitted at the resident generation of the same registry runs, a step's freeze binds the live registry, and shards reassemble to the whole or are refused. Three rails are identical to the state digest |
| `handoff.stage3.stale.accepted` / `handoff.stage3.flow.divergent` | Stage 3 exit | 18 / 75 (the parent tree) | **0 / 0** (S3-C, 2026-09-24) | GAIN, at the bound. One generation flows plan → control → data → telemetry → evidence on three rails, the old one is refused at each of six boundaries, and the telemetry ring's loss equals the intake's gap count exactly |
| `handoff.dispatch.overhead` | G16 | 1.95× (the parent's seam) | **~1.01×** (S3-C) | GAIN. The parent verified the whole pack twice per dispatch (`shard()`, then the walk); now every per-dispatch check is O(1) and the verification runs once, at `admit()`. A single-core ratio, so the band holds across hosts |
| `planner.parity` / `planner.malformed.accepted` / `planner.r9.misjudged` | G17 | 8,430 / 148 / 232 (the parent tree) | **0 / 0 / 0** (S4-A, 2026-09-24) | GAIN, at the bound. The native planner reproduces the Python plan byte for byte over the generated corpus, refuses every malformed input, and R9 judges every forgery |
| `planner.calls` / `planner.native.scale4` | G17 | 3,549,217 / 3.41 ms | **655,393** (floor 65,539) / **3.73 ms** (floor 0.024 ms) | GAIN / INDICATIVE. Counted per code object since AUDIT-0 (the `pstats` totals were 3,419,172 and 589,858). 90% of the calls are above the emission floor; the native plan sits 155× above writing its realization once |
| `planner.delta.parity` / `pack.delta.identity` / `verify.delta.identity` / `delta.malformed.accepted` | G18 | 2,064 / 2,064 / 4,128 / 51 (the parent tree) | **0 / 0 / 0 / 0** (S4-B, 2026-09-24) | GAIN, at the bound. Every link of the delta chain equals the chain from scratch on the declared module |
| `kbcir-streampack.delta` / `kbcir-streampack.delta.calls` | G18 | 1.0 / 10,855,666 | **0.0112** (floor 0.00059) / **489** (floor 13; 472 as a `pstats` total) | GAIN. A one-claim delta costs 1.1% of the chain from scratch; its floor is its change, 12 records at every scale |
| `streampack.encode.parity` / `streampack.encode.calls` / `streampack.encode` / `kbcir-streampack.full.calls` | SP-ENC | 0 / 7,543,875 / 1.0 / 10,110,215 | **0 / 989,245** (floor 1) / **0.335** (floor 0.0015) / **3,689,720** (floor 166,923; counted per code object, AUDIT-0) | GAIN; the parity guard is held at 0. The compiled encoder is byte-identical to the one it replaced |
| the fifteen `alias.*` rows | G9 | 648 / 2,646 / 2,646 / … (the parent tree; the false-`noalias` guard 0) | **all 0** (S5-A, 2026-09-25) | GAIN, at the bound. The declared alias facts reach LLVM (`noalias`, alias scopes, TBAA, volatility), and LLVM judges them |
| `escape.unproved` / `icall.unknown` / `icall.unresolved` / the five mismatch and soundness rows | G10 | 39 / 22 / 22 / 73, 20, 119, 24, 200 (the parent tree) | **0 / 15 / 18 / all 0** (S5-B, 2026-09-25) | GAIN. `escape.unproved` and `icall.unknown` are at their floors (the open world's 15); `icall.unresolved` is 2 above its floor of 16 |
| the five `volatile.*` rows | CF-VOL | 356 / 369 / 69 / 0 / 282 (the parent tree) | **all 0** (CF-VOL, 2026-09-25) | GAIN, at the bound. Clang judges `volatile` through both cfront rails |
| the nine `movement.*` rows | G8 | 9 / 597,840 / 0 / 30 / 0 / 9 / 9 / 18 / 11 (the parent tree) | **all 0** (S5-C, 2026-09-26) | GAIN, at the bound. Every fixture is at the joint objective's optimum, and each law variant is refused by its own law |
| `verify.plan.r9.vacuous` / `verify.plan.scope.overhead` | S0-A / G17 | 1.0 / 1.07× | **0** / **0.68–0.87×** over two runs (floor 0.06) | GAIN, at the bound / GAIN or NO-CHANGE by the run. G17 made both sides of the ratio faster together (the compact planner, and R9's single-candidate re-derivation); scope-aware R9 sits 11–15× above re-deriving each step once |
| `static_memory.digest.2048` and the four `audit.*` rows | G0–G3 | 88.05 / 275.22 / 566.35 / 48.05 / 34.62 ms (the report's host) | **50.7** (floor 40.4) / **209** (13.5) / **257** (52.0) / **38.8** (10.3) / **20.1** (3.7) ms | INDICATIVE, each with its gap to a measured floor (§0.3). The digest sits 1.26× above its own arithmetic |

Since S2-B BCIR emits TMSAO-1 and TMSAO-2 certificates on the proof rail. Since S2-E the
measured rail exists, but it grants TMSAO-3 to nothing on this host: the two-target rule keeps
it hardware-gated (Stage 6). Since 2026-09-30 every row of the table has a floor (§0.3). What
remains without one is only what needs hardware: the PMU and energy rows of Stage 6.

---

## 9. The completion ladder (2026-10-06)

The [2026-10-06 audit](BCIR_GEMPLUS_TMSAO_AUDIT_2026-10-06.md) found every slice above landed
and named what the original plan asked for that none of them carried. This is that work, in
priority order: P0 is correctness, P1 is the honesty of a certificate and the oracle's own cost,
P2 widens the portfolio, P3 needs hardware. One gated slice per entry, the slice ID in the PR
title, and every slice ends with the before/after audit of §0.4 in its PR. The audit's item
numbers are in the second column.

| Slice | Item | Content | Gate | Status |
|---|---|---|---|---|
| **AUDIT-0** | — | the audit, this ladder, `tools/perf/ab_audit.py` | the tool fails on each kind of change it grades (`test_ab_audit.py`); RED on an injected planner change | **landed** |
| **ASN1-H** (P0) | 21 | hygienic X.683 substitution: dummies substituted structurally everywhere they appear, nothing installed in the module's shared tables, a memo key that names what was substituted; value parameters and every form of actual; names in constraints resolved or refused (X.680 §51); §9.8's templates of another module | both captures of audit §4.1 resolve lexically; lowering is independent of assignment order; a named bound gives the literal's PER/OER octets (`test_asn1_parameterization.py`, each test RED on the parent) | **landed** |
| **ASN1-R** (P0) | 18 | recursive types on every encoding rule, from a type containment graph: one `schema.Reference` every rail follows, one recursion bound on every rail in both directions, a JER plan `ref` back-edge, recursive CHOICEs and recursive template instances lowered, a type defined only as itself refused | the audit's §4.2 types round-trip on DER, PER, OER, XER and JER and compile to a JER plan; nesting is bounded on untrusted input on every decoder; the write plan's refusal names the cycle; the SCCs are exact (`test_asn1_recursion.py`, each test RED on the parent) | **landed** |
| **ASN1-T** (P0) | — | a tagged type the type model can hold: a component's own tag over a type with an assignment-level tag keeps both (X.680 §31), and a tagged assignment encodes with its tag (audit §4.4, found by ASN1-R's review) | `ticket [3] Ticket` with `Ticket ::= [APPLICATION 1] SEQUENCE {...}` gives X.690's octets; every rail on which tags are invisible is unchanged (`test_asn1_tagged_types.py`, RED on the parent) | **landed** |
| **ASN1-N** (P0) | 20 | one abstract value for NULL, `codec.NULL`, on every rail (audit §4.5, found by ASN1-R's review) | a value any rail decodes encodes on every other rail; `None` and a value of another type are refused as a NULL on every rail (`test_asn1_null.py`, RED on the parent) | **landed** |
| **G19 EXEC-EXACT** (P1) | 1 | the proved optimum is the plan that runs: a plan may state its placement (header flag bit 0), `exact_plan` mints the solver's incumbent wherever it beats the dispatch (the canonical plan, byte for byte, everywhere else), and the readers take the slots from the bytes | `eft.executed.suboptimal.2domains` 11.07% -> 0 and `.3domains` 1.05% -> 0 on the proof rail; the verifier (R9) holds an explicit placement by its legality (`placement_violations`), the canonical one by equality as before; the flag on the native codec, the ASN.1 projection (v4) and the C twin, every undefined bit refused (`test_exec_exact.py`, RED on the parent) | **landed** |
| **OR-GC** (P1) | 17 | the cyclic collector out of the oracle's pure hot paths (`bcir._collector.paused` on the planner and the scheduled planner's sweep, hydrate, decode, R8/R9 and the plan's verifier, the three schedulers, plan minting, the plan decoder and the delta chain's build and apply); slots on its hot value types (`CostVector`, `Candidate`) | `gc.collections.{planner,hydrate,decode,verify_plan,schedule_eft,plan_path}.4` 75/42/47/70/24/48 -> 0; `gc.cyclic_garbage.hot_paths.4` held at 0 and per path by a witness (`test_collector.py`, RED on the parent); every output byte-identical | **landed** |
| **G21 PLAN-SIGN** (P1) | 6 | the plan bound by SHA-256 and signed: a detached PlanStatementV1 binds the plan's bytes, the scope, the module, the pack and the certificate (a statement rather than an ExecutionPlan v4 record -- the plan's versions are cumulative and v3's binding law cannot hold for a plan that moves nothing; `docs/kernel/BCIR_PLAN_SIGNATURE_ABI.md`) | Ed25519 on both rails over the RFC 8032 vectors, signatures byte-identical; a TrustStoreV1 with rotation, revocation and expiry that refuses small-order keys (the identity key forges every message under RFC 8032 alone); every forgery refused with the same verdict on both rails (`test_plan_sign.py`, `test_c_plan_sign.py`, the `plan_sign` section, `fuzz_plan_sign` asserting unforgeability); `plan_sign.forgeries.accepted` 29 -> 0 and `plan_sign.verdicts.misjudged` 32 -> 0 over the 32-case corpus; the statement and the store are decoder-campaign surfaces | **landed** |
| **G22** (P2) | 8 | expected cost: an expectation objective with its laws, Markov loops, `U` in the scope (`kbcir.expectation`: the exact absorbing-chain mean; the registry's `sum` kind and its `expectation` semiring; `compose`'s `Loop` region, exact means and refused out-of-range probabilities; a measured `BranchProfile` as the scope's `U`) | the registry admits it only with its laws (an order, an idempotent choice, an unweighted combine each refused); `expectation.corpus.misstated` 8 -> 0 against hand-derived means; `expectation.compose.disagreements` 60 -> 0 against the Markov solve of the unrolled region graph (`test_expectation.py`) | **landed** |
| **G23 / G24** (P2) | 11, 12 | SDF/CSDF and timed-event (max-plus cycle-time) regions (`model.graph.StreamRate`, optional and digest-excluded; `kbcir.dataflow`: balance equations, repetition vector, liveness, FIFO bounds; the max-plus cycle time by Karp over A0* A1; the `sdf` and `timed` region kinds) | each kind verified, expanded to the identity, floored (an iteration floor; the period floor is the cycle time) and refused (`rate`, `open-stream`, `inconsistent-rates`, `deadlock`) on its own corpus: `regions.dataflow.misjudged` 14 -> 0 against hand-derived models, `regions.timed.cycle_time.disagreements` 60 -> 0 against an enumeration of every simple cycle, and the self-timed execution periodic at exactly the cycle time (`test_dataflow.py`) | **landed** |
| **G25 / G26** (P2) | 15, 3 | red-blue pebble / communication-cut and hierarchical-roofline bounds; exact memory at production scale (`kbcir.io_bounds`: the pebble bound for an order -- compulsory loads, compulsory stores, the capacity excess -- and the hierarchical roofline over it; `static_memory`: the alignment-aware concurrent-live bound, and a best-fit incumbent portfolio for the exact rail) | the pebble bound held to an exact optimal-I/O dynamic program: `io.pebble.unsound` 0 over 300 generated instances, `io.pebble.loose.fraction` 295/300 -> 31/300, the check shown to fire on three unsound variants; the 512-resource fixture's gap reduced and stated: `memory.production.gap.512` 1,508 -> 352 bytes (bound 5,400 -> 6,468, layout 6,908 -> 6,820); the communication cut between domains, queue/network calculus, occupancy and energy are declared not built | **landed** (gap stated) |
| **G27** (P2) | 14 | the depth of optimization priced by its value; straight-line modules delegated to LLVM (`gem.dispatch`: `OptimizationValue`, `priced_budget`, `dispatch_by_value`, `solve_memory_by_value` / `solve_schedule_by_value`, `delegation`; `lower.llvm`: `straight_line_claim`, `emit_delegated_ll`, `compare_delegated`) | the dispatch law weighs the gap against the work: no priced search spends more than `executions x gap / price` work units (`dispatch.value.overspend` 462 -> 0 over the memory and six-job schedule corpora); a delegated module's output equals the planned one byte for byte under clang -O2 (`dispatch.delegation.mismatch` 16 -> 0) (`test_value_dispatch.py`) | **landed** |
| **G28** (P2) | 9, 14 | a dependency-free exact ILP/CSP; the joint schedule × memory optimum; an optional hosted CP-SAT adapter (`kbcir.csp`: linear rows, cumulative, 2-D no-overlap, branch and bound with bounds propagation and a node budget; `kbcir.joint`: one region's starts and offsets solved together, seeded with the schedule-then-layout pipeline; the dispatch law's `joint` kind; `hosted.cpsat`) | held to brute force on small fixtures (TMSAO-1): `csp.optimum.disagreements` 150 -> 0, `joint.optimum.disagreements` 40 -> 0 against a reference enumerating every start vector, `joint.excess` 26 -> 0 (the parent's pipeline's loss); the adapter held to the in-tree solver on all 190 (where `ortools` is installed; `BCIR_REQUIRE_CPSAT=1` makes its absence a failure) (`test_csp.py`) | **landed** |
| **G29** (P2) | 13b | LLVM's poison: no-wrap and in-bounds facts the verifier proves, exported under R12 (`model.graph.Resource.value_range`, optional and digest-excluded; `lower.poison`: `prove_no_wrap` by exact interval arithmetic over the signed and the unsigned readings, `!range` on the loads, `judge`; `verify.poison`: R12 reads the flags and ranges back) | LLVM judges each fact: its own range reasoning re-derives every exported flag and none BCIR misses (`poison.facts.missed` 77 -> 0, `poison.facts.unjudged` 0); a forged fact is refused: `poison.forged.accepted` 74 -> 0 over 200 forgeries; every proof survives wrapped arithmetic (`test_poison.py`) | **landed** |
| **G30 / G31 / G32** (P2) | 14 | polyhedral depth two; MLIR Transform export; the 38 unprojected IRDL operations | per slice. G32: 37 of the 38 projected with their operand and result constraints (the driver-subset core, the GEM model seams, the ECN objects), each exercised by a generic-syntax corpus file stock `mlir-opt` round-trips and each constraint held by a refused mistyped twin (`test_irdl_inventory.py`); `bcir.asm` stays declared, its reason the IRDL limit it meets (one constraint variable binds one type for a whole variadic group, so its heterogeneous operands have no IRDL spelling). G31: the matmul's tiling plan exported as a Transform-dialect script (`lower.transform`: a `linalg.matmul` payload and `tile_using_for` with the plan's tile sizes and its loop order as the `interchange`) that stock `mlir-opt --transform-interpreter` applies; the `scf.for` nest MLIR builds visits exactly the plan's tile origins in order on 24 plans (`transform.export.mismatch` 24 -> 0), the inverse interchange caught on both 3-cycles (`test_transform_export.py`). G30: a claim may declare its 2-D loop nest (`model.graph.LoopNest`, optional and digest-excluded) and is then a `nest` region (`kbcir.polyhedral.nest_model`: the exact dependence distances, the access equation solved per source instance; interchange, rectangular tiling and per-loop parallel legality), or opaque with the refusal `nest`; held to a reference that enumerates every instance pair and simulates each order on 160 generated nests (`nest.dependence.disagreements` and `nest.legality.disagreements` 160 -> 0), three wrong analyses caught (`test_polyhedral.py`) | **landed** (`check_inventory`: 132 of 133 projected; depth two, the oracle rail) |
| **CXX0 / CXX4** (P2) | 17 | the oracle inventory, regenerated by a tool (`tools/perf/oracle_inventory.py`: every oracle module, its twin read from the C units' own comments, the gates that build it, the A/B audit's hot paths); native hydrate (`bcir_kp_hydrate`: BKPI + BKPR + the BKPB binding to the oracle's StreamPack) | a committed inventory (`docs/BCIR_ORACLE_INVENTORY.md`, `--check` in docs governance); the C hydrate byte-identical to the oracle's over the planner's corpus and the hydrate's own cases (`hydrate.native.parity` 3,375 -> 0), every malformed record refused alike on both rails (`hydrate.native.malformed.accepted` 48 -> 0), -O0 == -O3 == the oracle and a fault-injected build caught (the `kplan` section), fuzzed with every plan the planner makes (`test_native_hydrate.py`, `test_oracle_inventory.py`) | **landed** (CXX3 open) |
| **ASN1-B** (P2) | 19, 20 | semantic bounds at the point of application: canonical-JER sizes from value constraints after substitution (`asn1.jer_bounds`: `max_octets`, `witness`) | bounds checked against the encoder on generated values: every bound reached by a valid witness and none exceeded by 15,048 sampled valid values over 817 types, parameterized types bounded as applied (`asn1.jer.bound.unstated` 549 -> 0, `asn1.jer.bound.loose` 3 -> 0, `asn1.jer.bound.unsound` 0) (`test_asn1_jer_bounds.py`) | **landed** |
| **NDT-GEM** (P2) | — | the native decoder trainer (#810) as a GEM+ program: `native_program.training_step_program` states the C step from the spec alone -- every arena span in the C plan's order, the values they hold, one step per kernel call with its GEMMs and counted contraction work -- so G25/G26's roofline and concurrent-live bound price it; the B^T GEMM path packed per tile, bit-identical | `train.plan.mismatch` 12 -> 0 (the program against `bcir_decoder_make_plan` over six specs), `train.mm.mismatch` held at 0 against an independent binary32 emulation on 20 cases and in the C harness under C11/C23, six wrong kernels and plans caught (`test_native_program.py`, `test_native_decoder.py`); `train.step.ms` 10.0 -> 6.9 ms (-31%, bit-identical) against a floor measured beside it | **landed** |
| **NDT-PERF** (P1) | — | the native trainer's kernels at training speed, every output bit unchanged (#814): a register-blocked GEMM (portable C, and AVX2 and AVX-512 instances chosen per call), attention through it under causal masks with an in-place backward, AdamW's passes with the same instances and a preflight skipped only under a proof; measured kernel by kernel and in a 9.84M decoder trained on BCIR and on PyTorch from identical weights, data and rates ([the 2026-10-11 report](BCIR_NATIVE_TRAINING_PERFORMANCE_2026-10-11.md)) | at B=8, T=128 a step 12,297 -> 1,702 ms on BCIR's own kernels (GEMMs 5.2 -> 48.8 GFLOP/s), the state bit-identical across GCC 13, clang 18 and clang 23 and every instance; the trained model equal to PyTorch's (test 1.6319 nats per byte on both) at 2.2x eager PyTorch's step time; `train.step.ms` 4.6 ms against a 1.3 ms floor on the report's host (clang 18; NDT-GEM's reading was 6.9 against 2.8), the floor moving with the kernel's own best rate | **landed** |
| **NDT-CLANG** (P1) | — | the same kernel as fast under clang as under GCC: the packed tile aligned to a cache line (clang does not realign the stack for it), a store-back clang can keep in registers, an unswitched packing loop | bit-identical across GCC 13, clang 18 and clang 23 and every instance; against main, interleaved, the step's AVX-512 GEMMs 1,905 -> 1,175 ms on clang 18, 1,604 -> 1,396 on clang 23, 1,234 -> 1,161 on GCC 13, and a training step 2.02x / 1.23x / 1.05x faster; `train.step.ms` 4.6 -> 3.4 ms against a 0.78 ms floor; three faults in `ndt-clang.json`, each caught | **landed** |
| **NDT-MEM** (P2) | — | lay the native step's transient values out by lifetime: GEM+'s incumbent layout reaches the concurrent-live bound on the program, the C ABI's fixed spans do not | `train.memory.transient` 1.326 -> 1.0: the step's pack placed by lifetime at 754,176 bytes over a 754,176-byte bound (TMSAO-1), the C plan's spans 999,424 (PX-4, below) | **landed** (PX-4) |
| **TRAIN-0** (P0) | — | the training-acceleration ladder ([BCIR_TRAINING_ACCELERATION_ROADMAP.md](BCIR_TRAINING_ACCELERATION_ROADMAP.md)): where the native step's 870 ms gap to eager PyTorch is (GEMMs under contract v1, whose one rounded multiply and one rounded add per term cap the kernel at half of an FMA peak; one thread against four; libm's `expf`), the ceiling each lever leaves, the slices TRAIN-RAIL, NDT-THREADS, NDT-FMA, NDT-EXP, NDT-SCHED and NDT-ATTN with the exact row each gates on, and the one-way corpus law under which `training/` becomes the IR's training data | the budget the ladder adds up to: one thread 1,632 -> about 875 ms against PyTorch's 762, four threads about 270 against 257; each slice's exact row (`train.state.threads.mismatch`, `train.mm.fused.mismatch`, `train.exp.mismatch`, `train.corpus.unselected`, `train.plan.executed.mismatch`) named before its code | **landed** |
| **TRAIN-RAIL** (P0) | — | the training corpus as the IR's data, one way (the one-way corpus law, `AGENTS.md` §2): the corpus recipe `tools/models/configs/bcir-corpus-860k.json` (`docs/` with `training/`) trained on the native trainer by `tools/models/train_rail.sh` -- CTest's `train-corpus` (label `train`, `BCIR_TRAIN_STEPS`), BCIR Make's task `train.corpus` (the same script and count; a corpus edit retrains, a runtime edit elsewhere does not) and the qualification job (200 steps, then qualified) | `train.corpus.unselected` 328 -> 0, read from the recipe's selection without a training run; the witness fires on the docs recipe (exit 1) and refuses a manifest it cannot read (exit 2); the IR's libraries and tools build without the corpus | **landed** |
| **NDT-THREADS** (P1) | — | a caller-owned deterministic thread pool for the native trainer (`bcir_tensor_pool`: pthreads on POSIX, Win32 threads on Windows, one thread elsewhere; ABI 2 names it in the state; `NativeDecoder(threads=n)`): the GEMM over (column block, 64-row range) so every output element keeps its depth order, attention over (batch, query head) forward and (batch, KV head) backward with the query heads of one KV head in order, SiLU, the SwiGLU VJP, the residual and gate paths, RMSNorm, RoPE and the AdamW commit over fixed chunks; the loss, the embedding scatter, the gamma VJP and the update's norm pass serial | `train.state.threads.mismatch` 0: the state after three steps of the threads bench at 2, 3 and 4 threads is the one-thread state, bit for bit; the C harness holds every pool kernel and three training steps at 1..4 threads to the serial kernels and the scalar references; the runtime gate's `decoder_train_tsan` section holds the partitions race-free under ThreadSanitizer and fires on an injected one (one KV head's query heads on two threads); `tools/testing/faults/ndt-threads.json` | **landed** |
| **NDT-FMA** (P1) | — | the fused GEMM contract (v2) beside v1 in the native trainer: one IEEE `fmaf` per term for k ascending, a portable `fmaf` instance and AVX2+FMA / AVX-512 instances fusing in registers, selected by the state's `contract` (ABI 3) and named in the checkpoint; v1 stays the default of every gate, row and record | `train.mm.fused.mismatch` 0: the fused kernel against an exact rational emulation rounded once per term (`round_f32`); the C harness holds every fused instance to the `fmaf` loop and the fused state apart from v1's at every thread count; `ndt-fma.json` | **landed** |
| **NDT-EXP** (P2) | — | a BCIR-owned exponential (`bcir_tensor_expf`: Cody-Waite reduction, degree-7 polynomial, two exact power-of-two scalings, no libm, no fma, one operation sequence on the scalar, AVX2 and AVX-512 instances) under SiLU, the SwiGLU VJP and the attention softmax when the state's `exp` contract bit is set | `train.exp.mismatch` 0 over 2^24 inputs across the instances; `train.exp.ulp.max` 1 against exp in double rounded to binary32, the stated bound held exactly; the C harness holds the v2 kernels to their definitions and the four contracts' states apart and each identical at 1..4 threads; `ndt-exp.json` | **landed** |
| **NDT-MEASURE** (P1) | — | the comparison re-run after NDT-THREADS, NDT-FMA and NDT-EXP ([BCIR_NDT_MEASURE_2026-10-12.md](BCIR_NDT_MEASURE_2026-10-12.md)): the `identity` stage per contract and thread count, a `bcir-breakdown` stage timing the step's kernels through the entry points the trainer calls under the run's pool and contracts, and the 1,000-step language-model run on three and four threads under v1 and `fused+exp` | every state its contract's own and identical at 1..4 threads; the 1,000-step v1 run on three threads ends in the 10-11 one-thread run's state (`aed5ffbf…`); the `fused+exp` run trains at 819 ms a step against v1's 989 on three threads, the same held-out model to four decimals (validation 1.5003, test 1.6319 nats per byte); the step by kernel at 1, 3 and 4 threads under each contract, read against the training roadmap's §2 budget row by row | **landed** |
| **NDT-KBLOCK** (P1) | — | the blocked fused GEMM contract (v3) beside v1 and v2 in the native trainer: the depth split by one rule (whole 448-blocks while two remain, then half the rest rounded up to 16, then the rest), each block's fused chain from zero added to c in order -- the arithmetic OpenBLAS's `sgemm` performs on its SkylakeX target, found bit for bit by NDT-MEASURE's follow-up on every one of the trainer's shapes; BCIR's own kernel on every host; `NativeDecoder.use_cblas` admits a CBLAS provider under v3 only by a differential over the trainer's own shapes at beta 0 and 1, so the state is one state with the provider or without it | `train.mm.kblock.mismatch` 0 of 40 against an exact rational emulation (the split rule on both rails); `train.mm.provider.unsound` 0 wherever the OpenBLAS wheel is importable (the verdict is the differential's whether the host admits -- the Intel host, 0 of 30 differences -- or refuses -- PR #817's AMD host, 14 of 30, recorded by `train.mm.provider.differences`, never graded off the baseline host); the C harness holds every instance to the K-blocked fmaf chains and the six contracts' states apart and each identical at 1..4 threads; `ndt-kblock.json` | **landed** |
| **NDT-BLOCK** (P1) | — | the v3 GEMM kernel's register block and packing under the same contract (only the schedule changed): AVX-512 and AVX2 instances in intrinsics (8 x 48 and 6 x 16 accumulators, eleven loads per 24 fused multiply-adds, a third of the old block's tile traffic from L2 per fma), the tile packed by vector (masked row loads, 16 x 16 register transposes of B^T), the transposed-A operand prefetched, 128-row pool tasks; the generic instance keeps the plain-C block | `train.mm.kblock.mismatch` 0 over every instance the host runs (NDT-KBLOCK's row, now per instance); the kernel-rate record 61.2 -> 99.4 GFLOP/s work-weighted at one thread on the step's shapes against OpenBLAS's 88.8 in the same process, 135.9 -> 218.9 on the pool at four against OpenBLAS's 219.1; the six contract/thread identity rows on three builds end in the kblock states; the 1,000-step run ends in `d7fc618c…` at 516 ms a step on four threads (753 before); `ndt-kblock.json` NK7-NK10 | **landed** |
| **NDT-REDUCE** (P1) | — | the reductions the pool left serial, on it in the serial order (the loss's rows, the gamma VJP's row sums, the embedding scatter: bit-identical under every contract), the update's first pass and preflight one task per fixed chunk (verdicts and maxima exact), and the clipping norm under a declared contract (the `reduce` bit: chunks of `bcir_decoder_reduce_chunk` elements, each chunk's chain from zero, the sums in chunk order; the oracle emulates both norms, `bcir_decoder_gradient_norm` reports the square); NDT-NORM landed with it | `train.norm.reduce.mismatch` 0 of 6 norms and 8 chunk counts; `train.state.threads.mismatch` 0 under v1 and `reduce`; the C harness's serial references for the pooled loss and scatter, twelve contracts' states and events at one to four threads, the update against both norm references; `ndt-reduce.json` NR1-NR11, 11 of 11 caught; measured in a same-session pair at four threads: the update 47.5 -> 39.6 ms, the rest 94.0 -> 127.4, the step 619.8 -> 659.6; the 1,000-step run 625.8 ms a step ending in `5137e013…`, the same held-out model | **landed** |
| **NDT-SCHED-0** (P2) | — | NDT-SCHED's first item: the two VJPs of a linear (`dx`, `dW`) as one pool job (`bcir_tensor_mm_pair_pool`: the first GEMM's tasks then the second's, each with its own partition, bit-identical to the two entries), one barrier in place of two for the step's 43 linears, the narrow projections' idle threads on the other product's tasks; the breakdown harness times the VJPs as the trainer runs them | the C harness: every shape pair under the three GEMM contracts in both orders against the two entries, and the twelve contracts' states at one to four threads through the trainer's pairs; `ndt-threads.json` NT9-NT10; measured in 3 same-session pairs at four threads: the backward pass 631.9 / 633.8 / 622.4 -> 601.0 / 586.3 / 594.6 ms (-30.9 / -47.5 / -27.8), the step 684.2 / 679.4 / 659.3 -> 645.1 / 681.7 / 668.1 | **landed** |
| **NDT-SCAN** (P1) | — | the step's whole-buffer passes on the pool: the finiteness scans of the weights, the activations and the gradients and the gradients' zero fill as one task per chunk (16,384 elements, or the length over 1,024 rounded up when that is more; a scan's chunks report into the caller's stack, which ORs them), and the attention's zero fills in the tasks that own the slices (each head's probabilities and context columns, each KV head's dk/dv and its query heads' dq) -- every verdict and every value the serial pass's, at every thread count; and the BCIR exponential's clamp is total over NaN (a NaN reached an integer conversion, which C leaves undefined; a UBSan build of the trainer's harness found it -- every non-NaN input's result unchanged, the NaN still returned) | `scan_references` and the NaN-filled attention outputs in the C harness, the harness under UBSan; `ndt-scan.json` NS1-NS9, `ndt-exp.json` NE6; in place (`measurements/2026-10-13/scan/attribution.py`: a clock read after every statement of the step), the serial passes were 11% of the four-thread step (the activations' scan 27.3 ms, the gradients' fill 8.5, the attention's fills 8.0 + 4.2, the weights' and the gradients' scans 6.7 + 6.2, of 571.4); 3 in-place pairs: the serial passes 60.9 / 68.4 / 68.3 -> 17.4 / 16.2 / 18.6 ms (-43.5 / -52.2 / -49.7); 6 breakdown pairs at four threads under `kblock+exp+reduce`: the step 575.4 / 634.9 / 601.2 / 653.9 / 682.9 / 621.1 -> 550.9 / 588.2 / 615.7 / 616.6 / 642.6 / 563.4 ms (-24.4 / -46.6 / +14.6 / -37.2 / -40.3 / -57.7, below in 5 of 6), the forward stage 213.3 / 223.2 / 219.4 / 233.0 / 263.7 / 201.5 -> 199.9 / 201.4 / 194.0 / 213.9 / 230.6 / 199.4 (-13.4 / -21.9 / -25.4 / -19.0 / -33.1 / -2.1); the 20-step state at one and four threads the same on both trees (4bf4e057…) | **landed** |
| **NDT-PASS** (P2) | — | the update's first pass as vector loops: one refusal flag without a branch, the maxima as the largest int32 bit patterns (a non-negative float orders as its bits; the -0.0 second moment the pass admits reads as INT32_MIN and never wins, as the select from +0.0 never took it), AVX2 and AVX-512 instances, every verdict and maximum the scalar loop's | the C harness: a first moment only the preflight refuses at either end of either chunk and at the instances' block edges; `ndt-pass.json` NV1-NV2, `ndt-perf.json` NP8 re-anchored; in place at four threads the first pass 23.2 / 20.3 / 24.6 -> 12.0 / 14.6 / 13.2 ms ([slices/](measurements/2026-10-13/slices/)) | **landed** |
| **NDT-ATTN-1..3** (P1) | — | the attention's masked products at the kernel's rate: the in-place backward's probability adjoint evaluated once per row block (its first 256 columns' tiles kept between the two passes), and the forward's scores and context and the backward's dv, dq and dk as AVX-512 register blocks of eight rows with `mm_block`'s v1 arithmetic exactly (no 64-wide column block computed whole above the diagonal, no channel padding, no per-term mask test; a ragged tail of rows through the kernel) -- the probabilities, the context and the adjoints the reference loops' bit for bit | the C harness's attention reference with a 330-token context and the blocks' edges (t = 7..40, d = 1..49), finite and not; `ndt-attn.json` NA1-NA9, `ndt-perf.json` NP1-NP6 still caught; the kernels alone at one thread, best of 21: the forward 11.12 / 11.22 / 11.31 -> 9.09 / 9.28 / 9.42 ms, the backward 14.71 / 14.55 / 15.36 -> 8.36 / 8.95 / 8.96; in place at four threads the attention backward 46.8 / 39.8 / 44.5 -> 23.1 / 26.3 / 27.2 ([slices/](measurements/2026-10-13/slices/)) | **landed** (tiled attention open) |
| **NDT-POOL** (P1) | — | the pool's tasks claimed from one counter (GCC's and Clang's atomics; task t on thread t mod threads elsewhere), the hot path without the lock (the generation's release store publishes a job, one atomic decrement reports it), a waiting thread 64 pauses, 512 yields, then asleep -- which thread runs a task never reaches a result | the C harness's `pool_claims`; the ThreadSanitizer section race-free, its injected fault still reported; `ndt-threads.json` NT2, NT11-NT12; an empty four-task job 77.4 / 85.3 -> 3.6 / 3.3 us; the step's GEMM shapes' work-weighted median 179.6 / 174.2 / 196.1 -> 199.7 / 210.1 / 222.0 GFLOP/s; the step in place 535.8 / 482.1 / 554.4 -> 431.3 / 422.1 / 412.6 ms ([pool/](measurements/2026-10-13/pool/)); with three of four CPUs held by other processes the largest job 12% slower | **landed** |
| **NDT-PAGES** (P1) | — | the trainer's state on one private anonymous mapping advised `MADV_HUGEPAGE` (2 MB transparent huge pages) before any page is touched, the first buffer on a 2 MB boundary, where Python exposes the advice (Linux); ctypes arrays elsewhere or with `huge_pages=False` -- no kernel's arithmetic depends on an address | the placement witness; `ndt-pages.json` NG1-NG8; the 20-step state `4bf4e057…`; the step alternated in one process 403.9 / 405.5 -> 349.2 / 341.4 ms at four threads, 1101.8 -> 1009.9 at one; the step's GEMM time 286.3 / 273.4 -> 242.3 / 228.7 ms at four threads; the step in place 407.8 / 381.0 / 388.0 -> 348.0 / 340.0 / 330.6 ms ([pages/](measurements/2026-10-14/pages/)) | **landed** |
| **NDT-LANES** (P1) | — | the step's per-row chains -- RMSNorm's sums and its VJP's dot, the softmax's maximum and sum, the attention backward's dot -- as the 16 lanes of an AVX-512 vector over transposed 16 x 16 blocks, each lane its row's chain in column order; the softmax's exponentials in those blocks under the exp contract; the gamma adjoint's column sums in registers | the C harness's references; `ndt-lanes.json` NL1-NL11; the 20-step state `4bf4e057…`; in place at four threads the attention forward 11.10 -> 8.56 ms, the RMSNorm VJP 6.34 -> 4.48, RMSNorm 2.62 -> 1.45 ([lanes/](measurements/2026-10-16/lanes/)) | **landed** |
| **NDT-ROPE** (P2) | — | RoPE's frequencies once per range of pairs and position range, each position's angles once, the rotation over a head's pairs contiguously -- every value the per-pair kernel's | the C harness's per-pair reference (two shapes, forward and inverse, serial and pooled); `ndt-rope.json` NO1-NO5; the 20-step state `4bf4e057…`; in place at four threads RoPE forward 2.05 -> 0.96 ms, backward 2.53 -> 1.13 ([rope/](measurements/2026-10-16/rope/)) | **landed** |
| **NDT-ATTN-5** (P2) | — | the attention backward's probability-adjoint tiles as AVX-512 register blocks over a KV head's values transposed once per task (only the blocks holding some `j <= i`), the v1 kernel's arithmetic for those operands | the C harness's attention reference; `ndt-attn.json` NA10-NA14; the 20-step state `4bf4e057…`; in place at four threads the attention backward 13.64 -> 12.37 ms ([dp/](measurements/2026-10-16/dp/)) | **landed** |
| **NDT-BETA** (P1) | — | the blocked GEMM's beta scaling in its first K block's epilogue -- under beta 0 the terms added to +0.0 without reading C, under any other beta the loaded C scaled by the same rounded product -- with no pass over C before the kernel (NDT-GEMM-L1's probe: the kernel's loop alone at the FMA probe's rate at every depth, the rest of a task its pack and that pass) | the C harness's blocked-contract test (a depth of zero at four betas, +0.0 for a zero product at a negative alpha under beta 0); `ndt-kblock.json` NK3b, NK11-NK17; the 20-step state `4bf4e057…`; the step's GEMM shapes alone at four threads 198.6 -> 175.3 ms a step, in place 199.6 -> 179.5 ([beta/](measurements/2026-10-16/beta/)) | **landed** |
| **NDT-SCHED-1** (P2) | — | NDT-SCHED's second item: the linears that read one input as one pool job (`bcir_tensor_mm_group_pool`: a chain of calls into one C, a tile's task running each chained call's task for it in turn, beside independent calls each with its own partition) -- the forward's q, k, v and gate, up; the backward's input adjoints a chain into one dx, the weight adjoints beside it -- six barriers fewer a layer, the results the separate calls' bit for bit | the C harness's group tests (a chain of three with two independent products, each alone, both serial fallbacks, three contracts, every thread count); `ndt-threads.json` NT13-NT18; the 20-step state `4bf4e057…`; in place at four threads the GEMMs 179.5 -> 171.3 ms a step, the step 254.2 -> 241.2, every round ([sched1/](measurements/2026-10-16/sched1/)) | **landed** |
| **NDT-FUSE** (P1) | — | the step's passes that stopped short of a neighbour, merged: the SwiGLU forward's SiLU and gate product in one pass (the two roundings the passes made); the RMSNorm VJP adding its dx into the residual's adjoint; a fresh gradient's first writers in place of its zero fill on BCIR's GEMM (the weight adjoints at beta 0, the gamma adjoints' sums from +0.0; an untied embedding still filled, a provider's GEMM keeping the fill and beta 1); a run's closing gradient scan taken by the update's first pass, the refusals in the separate scans' order -- every state the one it was | the C harness's `fused_passes`; `ndt-fuse.json` NU1-NU14; an old-against-new differential of every observable byte; the 20-step state `4bf4e057…`; in place at four threads, eight rounds rotated with 8b4f23d, everything but the GEMMs 68.2 -> 64.5 ms a step ([fuse/](measurements/2026-10-16/fuse/)) | **landed** |
| **NDT-ATTN-6** (P2) | — | the AVX-512 attention's register blocks from +0.0 in registers on a head's first write (dk and dv on a KV head's first query head), the zero fills only where no block writes, the scores' future lanes stored as +0.0 by their last channel block, the scores' key panel packed by 16 x 16 register transposes -- every value the fills gave | `ndt-fuse.json` NZ1-NZ7; the same differential and state; in place at four threads the attention forward 9.01 -> 7.59 ms a step and the backward 12.59 -> 11.61, everything but the GEMMs 64.5 -> 61.3, the step 228.9 -> 221.8 with NDT-FUSE ([fuse/](measurements/2026-10-16/fuse/)) | **landed** |
| **NDT-ATTN-7** (P2) | — | the AVX-512 attention's context and transposed products take a block's diagonal terms over all eight rows, a row that does not take a term merge-masked out of its sum, so the blocks' register arrays are indexed by constants (the loop bounded by the term had kept them in memory at -O3: 21 of the context's 24 accumulators stored to the stack every step of its main loop) -- every value as it was, NaN for NaN | `ndt-attn.json` NA5 and NA8 re-anchored, NA15-NA16; the old-against-new differential of every observable byte; a NaN-payload differential over twelve shapes; the 20-step state `4bf4e057…`; in place at four threads the attention forward 7.63 -> 6.65 ms a step and the backward 12.03 -> 10.06, every round of eight ([attn7/](measurements/2026-10-16/attn7/)) | **landed** |
| **NDT-PREPACK** (P2) | — | the pooled blocked GEMM's tiles packed once, in a pack phase into a workspace the pool's tasks read, in place of every 128-row task packing its own | each call's C the same from both trees; the step's GEMM shapes alone at four threads 10.0% slower, in place the GEMMs 173.0 -> 178.4 ms a step ([prepack/](measurements/2026-10-16/prepack/)) | **measured, not kept** |
| **NDT-SCAN-W** (P1) | — | the forward's verdict on its activations taken by their writers (the RMSNorm, the SwiGLU product and the attention read back what their tasks wrote, a region answering through another its value reaches, the attention reading its keys, the logits scanned after the head) in place of one scan of the 171 MB arena after the forward -- the one scan's verdict, no value touched | `writer_verdicts` in the C harness; `ndt-scanw.json` SW1-SW17; an old-against-new verdict differential over crafted states; the 20-step state `4bf4e057…`; in place at four threads everything but the GEMMs 56.0 -> 50.3 ms a step, every round of eight ([scanw/](measurements/2026-10-17/scanw/)) | **landed** |
| **NDT-UPDATE** (P1) | — | the AdamW update's commit with its two shared divisions as `div_shared` (y = RN(1/d) once a call, two FMA corrections, the second Markstein's theorem, `copysign` for a zero) on its AVX-512 and new AVX2+FMA instances, and its first pass under the reduce contract two chunks a task, each chunk's chain in index order under the streams' reads -- the same quotients, verdicts and norm | `update_pairs` in the C harness and the dispatched division against the division over 268,444,464 float dividends; `ndt-update.json` UP1-UP14; 24,245 divisors times every float dividend, 0 mismatches; the 20-step state `4bf4e057…`; in place at four threads the update 15.33 -> 10.06 ms a step, every round of eight ([update/](measurements/2026-10-17/update/)) | **landed** |
| **NDT-PACK** (P2) | — | the pooled blocked GEMM's packed tiles kept between a thread's tasks: the task index column block by column block, a per-job-keyed copy of one column block's tiles, groups of column blocks | every C the same as base's; in place the GEMMs 143.7 -> 142.2 / 141.5 ms a step, inside base's 132.9-165.4 ([pack/](measurements/2026-10-17/pack/)) | **measured, not kept** |
| **NDT-BF16** (P1) | — | the bf16 GEMM contract: the tile unit's `TDPBF16PS` pinned bit for bit first (two lanes a 32-term block from +0.0, each fused step flushed when tiny by IEEE tininess after rounding with the exponent unbounded, `c = daz(c) + (E + O)`; the operands nearest-even after DAZ), portable, AVX-512 (MXCSR FTZ and DAZ around its kernel) and AMX (host checks and a differential, once a process) instances over operands packed into lent workspace; the native trainer's `BCIR_DT_CONTRACT_BF16` (state ABI 4) | `train.mm.bf16.mismatch` 0 of 28; an independent `__float128` reference 0 of 963 cases (GCC 13, Clang 18, Clang 23), 0 of 718 below AMX, 0 of 473 portable; `ndt-bf16.json` NB1-NB17; one state through the tile, AVX-512 and portable instances (`e91ae701…`); the step 188.1 -> 79.8 ms at four threads ([bf16/](measurements/2026-10-17/bf16/)) | **landed** |
| **ATTN-FMA** (P2) | — | the attention's products under a fused contract: every multiply-add of the scores, the context and the backward's products one IEEE `fmaf` over v1's terms in v1's order (`BCIR_TENSOR_ATTENTION_FUSED`: portable `fmaf`, AVX2+FMA and AVX-512 instances, the register blocks instantiated v1 and fused from one body); the native trainer's `BCIR_DT_CONTRACT_ATTN` with any GEMM contract or none | the C harness's `fmaf` reference loops (192 cases, 180 apart from v1); the tensor unit's probe of the contract each attention job ran; `ndt-attnfma.json` AF1-AF17; one state per contract through the tile, AVX-512, AVX2 and portable builds (`08da09e8…`, `562b9bd8…`), the states without the bit kept (`4bf4e057…`, `e91ae701…`); in place the attention 14.5 -> 11.3 ms of the four-thread step, the step 80.0 -> 77.6 ms under `bf16+exp+reduce` ([attnfma/](measurements/2026-10-18/attnfma/)); LM-ATTN: 2.015x compiled PyTorch's bf16 over five paired seeds, the held-out loss within ±0.01 nats | **landed** |
| **BF16-KERN / BF16-PANELS-1** (P2) | — | the bf16 contract's AMX kernel with its B tiles streamed and the next block's C prefetched for writing; the SwiGLU block's outputs written by their producers as the bf16 GEMMs' panels (A and B, A and A^T) and read pre-packed, where every GEMM they feed is whole 32-tiles and the slots 64-byte aligned | the writers held to the binary32 entries' values converted in place (values at a bfloat16 midpoint among them), the grouped entry to the same calls packed, the trainer to one state with the panels and without them; `ndt-panels.json` PN1-PN34, PK1; the comparison decoder's states unchanged (`08da09e8…`, `e91ae701…`, `4bf4e057…`); the four-thread step x1.063 (1.049-1.076), three libraries a step each in turn ([panels/](measurements/2026-10-18/panels/)); LM-PANELS: x1.078 (1.054-1.102) over the same contract before them in the same states and 2.282x compiled PyTorch's bf16 over five paired seeds, the held-out loss within ±0.01 nats ([panels/lm/](measurements/2026-10-18/panels/lm/)); a NaN element held to a quiet NaN, which one the compiled code's | **landed** |
| **BF16-ATTN / ATTN-SOFT** (P2) | — | the attention's six products on bfloat16 operands (`BCIR_DT_CONTRACT_ATTNBF16`, `+attnbf16`, with a bf16 GEMM contract alone): each element of the scores, the context and the backward's dP, dQ, dV and dK the bf16 GEMM contract's over the depth tiles the causal mask reaches, dV and dK computed transposed, the softmax, the dot and the score adjoint v1's binary32; a task per (batch, KV head) in regions of the trainer's workspace; portable, AVX-512 and AMX instances, one result, the AMX kernel split into begin/blocks/end. The binary32 softmax's scale folded into its exponential's argument, every value as it was (ATTN-SOFT) | the C harness's `attention_bf16_reference` against a reference written apart from the unit (912 cases, 288 with a key the softmax hides), `trainer_attnbf16`, the Python witness; `ndt-attnbf16.json` AB1-AB36; one state, `fcd6b43b…`, through the AMX, AVX-512, AVX2 and portable builds, the binary32 states unchanged (`08da09e8…`); one layer's attention x1.280 (1.245-1.299) at four threads, the step x1.029 (1.018-1.042); ATTN-SOFT and the kernel's split inside the A/A controls' band ([attnbf16/](measurements/2026-10-19/attnbf16/)); FACTS-PASS and WEIGHT-PANELS screened, not kept ([screens/](measurements/2026-10-19/screens/)); 1,000 steps on five paired seeds at 2.315 times compiled PyTorch bf16's tokens a second (2.194-2.444), the test cross-entropy +0.00006 nats from it (-0.00157 to +0.00169), inside the ±0.01 margin ([attnbf16/lm/](measurements/2026-10-19/attnbf16/lm/)) | **landed** |
| **GEO-3: WS-PLAN / REMAT / MEM-PLAN** (P2) | — | the bf16 workspace's exact need (the step's groups as issued, operands two calls read alike packed once, panels not at all, by `bcir_tensor_mm_bf16_group_panels_workspace`), the panels' need and the floor; admission from the floor, every product's refusal the step's CAPACITY; the bf16 attention's regions for the state's pool; per-layer recompute (state ABI 5: kept slots then one shared slot, the re-run to the hidden activation, the highest recomputed layer free); `memory_plan` in the order the measured frontier prices (each set at the need and then at the panels' need, the floor after every set; TMSAO-4); the step program under a recompute set | `train.plan.remat.mismatch` 0 (new); `trainer_workspace_plan`, `trainer_recompute`, the two Python witnesses; every (recompute set, workspace tier) the all-kept state (identity: 265 runs at one thread, 223 at four, 223 in the library build); `geo3.json` GW1-GW12, RM1-RM6 and `geo3-py.json` GP1-GP9, all caught, and the 79 older entries in the files GEO-3 changed re-swept: 79 of 79 caught; the frontier: a re-run layer x1.012-1.090 for 10.5-25 MiB, the panels' tier x1.006-1.044 (no resolvable cost), the floor x1.32-1.75 ([geo3/](measurements/2026-10-19/geo3/)) | **landed** |
| **PX-1 (TRACE)** (P1) | — | the native step's launches held to the program GEM+ prices: `native_launch.run_launches` states every launch one `bcir_decoder_run_accum` call issues (each call to the tensor unit, a provider or the pool; the job it shares, its entry, shapes, scalars and the arena span of every operand) from `training_step_program`'s buffers and the trainer's decisions alone, and a build defining `BCIR_DT_TRACE_PROBE` records the launches the C issues -- the first rung of the training roadmap's PX ladder (the step executed from its plan: PX-2..PX-6) | `train.plan.executed.mismatch` 221 -> 0 (new; the parent held no call's launches to a plan); the launches' GEMMs the program's, shape for shape, under every recompute set; the trace build the library's state on 27 decision sets; each of the eight C faults of `px-trace.json` trains the clean library's bits while its trace leaves the plan on 21 to 221 of the 221 calls; `px-trace.json` PX1-PX8, PT1-PT4, PM1-PM7: 19 of 19 caught | **landed** |
| **PX-2a (PACK)** (P1) | — | the native step run from the program GEM+ prices: `bcir_decoder_run_program` takes one call's launches as data (PX-1's records, the host's checks and the update in place), checks the whole program before anything runs -- each record's grammar; each operand's space, bounds, size, alignment and disjointness from what its job writes; each GEMM job one the state's kernels take (entry, roles, groups, panels, workspace); the weights read only once known finite; the call's micro-batches, updates and steps -- and runs each record through the step's own helpers; `native_launch.step_program` states the program for a state and the planner's choices -- the first half of PX-2 (PX-2b: the program as a StreamPack over an `ExecutionPlanV1`, executed through `bcir_sp_execute`) | `train.plan.program.mismatch` 356 -> 0 (new; the parent ran no step from a program): every run the C step's state and events bit for bit, its trace its program; 48 malformed programs refused with nothing written; a failing run stops where the step stops; `fuzz_decoder_train.c` 20,000 runs under clang 18 and 100,000 under clang 23 with ASan and UBSan, no finding; `px-program.json` PG1-PG25, PM8-PM19: 37 of 37 caught; the runner's cost not resolvable: the program x1.0035 of the fixed sequence (0.977-1.030) under bf16 at four threads, x1.0070 (0.991-1.023) under binary32, x1.0170 (0.984-1.051) at one thread, each inside its A/A control's width, the check about 12 us a step, every run the fixed sequence's state over 1,000 steps ([px2/](measurements/2026-10-20/px2/)) | **landed** |
| **PX-2b (PACK)** (P1) | — | the native step run from BCIR's own artifacts: `native_pack.training_pack` states PX-2a's program as a module -- one claim a kernel call, one phase a launch, the resources the program's values (a write of a transient span a new value that ends the values it meets, a read the span's live value, a read of a dead span refused by the builder) -- planned by K_BCIR, hydrated by GEM into a StreamPack, its `ExecutionPlanV1` placing every value; `bcir_decoder_lower_pack` verifies the two (`bcir_ep_check_pack`: the alias law among the plan's laws) and lowers each claim `bcir_sp_execute` dispatches to the record that runs it -- names from a closed vocabulary, dimensions and flags from the state, places from the lifetimes, each live at the claim's phase -- writing nothing unless every claim lowers | `train.plan.pack.mismatch` 356 -> 0 (new; the parent ran no step from a StreamPack): every pack lowers to its program's words and trains the C step's state and events bit for bit; another legal placement trains the same bits; twenty-three refusal classes, each at its reason with nothing written; `fuzz_decoder_pack.c` 20,000 runs under clang 18 and 100,000 under clang 23 with ASan and UBSan, no finding; `px-pack.json` PK1-PK33, PM1-PM13, PN1-PN3, PF1-PF5: 54 of 54 caught; the plan walk's claim check linear on GEM's ascending plans (QUAL-LIN's rule) and the lowering one walk of the plan's laws (`bcir_ep_check_pack_lifetimes`), a ten-step lowering 121 -> 48 ms, `ep-walk.json` EW1-EW6: 6 of 6 caught; the lowering's cost not resolvable when made in every call (x1.0195, 0.997-1.042, under bf16 at four threads; x1.0037 under binary32; A/A x0.9979 and x0.9923), 47-55 ms a ten-step pack and nothing once lowered, the alias law the one part left quadratic -- swept in O(n log n) since ALIAS-SWEEP, below ([px2b/](measurements/2026-10-20/px2b/)) | **landed** |
| **PX-4 (PLACE)** (P1) | — | the native step's transient values placed by their lifetimes (NDT-MEM): `native_pack.place_by_lifetime` lays every activation and scratch value of a pack out in one bank with the static memory planner -- the values split where none is live across a phase, each part by `exact_layout` (the incumbent portfolio, then the bounded branch and bound), the parts sharing addresses -- and the trainer lends only what the placement holds: `bcir_decoder_run_program` takes the activation and scratch arenas at the lengths the caller lent, every operand inside them and the run's arguments apart from them (the fixed step still needs the plan's spans: CAPACITY), and `NativeDecoder(transient=...)` lends what a placement sizes; `native_pack.placed_words` states the words the lowering of a placed pack must write (the relocation's oracle) | `train.memory.transient` 1.326 -> 1.0: 754,176 bytes over a 754,176-byte bound at the bench shape (TMSAO-1, a proved optimum); across the corpus the extent at the bound in 254 of the 356 placed runs (each proved) and 32 or 52 bytes above it in the other 102 (the exact search's budget, no proof; each gap read beside the row, never counted in it); `train.plan.place.mismatch` 356 -> 0 (new; the parent placed no value by its lifetime): every placed pack lowers to its program's words at the placed places, places no two live values in one byte and trains the C step's state and events bit for bit on a trainer lending exactly the placement -- the program's update checking the state as its run admitted it, which the first C run found reading the fixed step's spans; a placed trainer refuses the fixed step (CAPACITY), an arena one float short and a value moved past its end (INVALID), each with nothing written; both trainer harnesses fuzzed on lent arenas (20,000 runs under clang 18 and 100,000 under clang 23 each, ASan and UBSan, no finding); `px-place.json`, `px-place-corpus.json` and `px-place-fuzz.json` (the harnesses' room and lending, held by a replay of each harness): 19/19, 4/4 and 4/4 RED; no cost and no gain this host resolves for running on the placed arena -- placed / C spans x1.0022 (95% interval 0.987-1.018) under bf16 at four threads and x1.0086 (0.981-1.037) under binary32, beside A/A controls of x1.0107 (0.998-1.023) and x1.0193 (0.991-1.048) ([px4/](measurements/2026-10-20/px4/)) | **landed** |
| **PX-5 (LAYOUT)** (P1) | — | the trainer's kernel layouts as GF(2) maps beside the integer-affine ones (Triton's linear layouts): `bcir.kbcir.linear_layout` (`LinearLayout`: images of input bits, XOR apply, compose, one elimination for the rank, kernel and preimages, inverse, conversion; `TiledLayout`: a GF(2) tile under a mixed-radix grid with masked tails) and `native_layouts` stating the bf16 A and B (VNNI) tiles, packs and panels, the panel writers' conversion, the AVX-512 B tile, the 16 x 16 register transpose and its four stages, the A broadcast -- each packer held to its statement bit for bit (BCIR_DT_LAYOUT_PROBE), every instance | every packer's output the statement's on ragged shapes, every padding offset +0.0, every instance the same bytes; the transpose's stages compose to the transpose; `px-layout.json` 31/31 RED, `px-layout-c.json` 21/21 RED | **landed** |
| **PX-3 (CHOOSE)** (P1) | — | the step program's per-site choices taken from measured candidates: seven choice sites a layer (the q/k/v and gate/up projections' grouping, the SwiGLU panels, the down, o, gate/up and q/k/v VJPs' grouping) and the head's VJP, each launch labelled with its site; a job clock (BCIR_DT_TIME_PROBE) reads every site's launches in place; `native_choose.measure` runs every alternative in rotated rounds on one trainer into a frozen, generation-tagged `ChoiceTable` (geometric mean and Student-t interval in Q8, the shape and host it names); `choose` takes only alternatives resolved faster; the chosen program is planned and verified (R9) as a pack like any other | `train.plan.choose.mismatch` 351 -> 0 (new: 27 state cases under every kind switched alone and seeded mixes, traced and held to the C step's bits; 283 of them programs of their own); measured on the 9.84M decoder at four threads: under bf16 every alternative slower at its sites (x1.035-x1.156, each interval above 1.0), under binary32 none either way (x0.965-x1.070), so `choose` keeps the defaults; the program priced slowest x1.064 (1.043-1.086) end to end under bf16 and x0.9995 (0.975-1.025) under binary32; `px-choose.json` 33/33 and `px-choose-c.json` 16/16 RED | **landed** (the instance and thread-split sites and their prices in K_BCIR's candidates: PX-3b) |
| **PX-3b (DISPATCH)** (P1) | — | the kernel instance and the pool's thread split as choices of the step program: words 41 and 42 of a program's records name, per job, the instance its GEMMs or attention products run (one bit `bcir_tensor.h` numbers -- 1 portable, 2 AVX2, 4 AVX-512, 8 AMX -- the job's family admits; the widest by default) and the workers it runs on (`bcir_tensor_pool_cap`: all the pool's threads by default; the workers past a cap report every generation without claiming a task); the `bcir_tensor_*_variant_pool` entries return the instance they ran, the trace records it and the workers, the run leaves the pool's cap as it found it; `native_launch.step_program(dispatch=...)` states a dispatch per kind (a GEMM's role, an attention, every other kernel), `native_choose.measure` prices it in place (`dispatch:<kind>`, its alternatives the host's) into a table naming the host's instance masks, and `choose_dispatch` takes only alternatives resolved faster (PX-3b-1); and the measured prices carried into K_BCIR's own candidates on its three rails (PX-3b-2): a target's frozen, generation-tagged `MeasuredPrices` table offers a claim of a priced (op, count), after each of its own realizations, that realization run each priced alternative (`<name>@<alternative>`, compute and memory scaled by the entry's Q8 after the discount; control ops never) -- on the oracle (`realize._offer_rows`, R9 re-deriving it, `hash_target` folding it), the C planner (BKPI/BKPR version 1, `bcir_kplan.c`) and the law rail (the capability's `measured_*` attributes, `appendMeasured`, `kbcir.plan_alternative`, R9, R13) alike; `native_choose.measured_prices` keys the trainer's picks on the program's claims, and the C lowering of the pack reads each plan step's alternative into the job's dispatch words | `train.plan.dispatch.mismatch` 1,153 -> 0 (new: 27 state cases under every dispatch kind switched alone and seeded mixes, the same runs on every host, traced and held to the C step's bits; 1,063 of them programs of their own); every admitted instance of every family the plain entry's bits at caps one, two and all, the instance probe seeing the kernels that ran; the programs the host cannot dispatch refused with nothing written; measured on the 9.84M decoder at four threads on this AMX host: under bf16 no alternative faster at its sites (AVX-512 for AMX x4.74-x10.11 on the GEMMs, the portable instance x274-x646, fewer workers x0.92-x3.82), so the default kept; under binary32 the embedding scatter at one worker x0.848 (0.734-0.980) at its sites, chosen, and x1.0101 (0.990-1.030) end to end beside A/A x0.989, not resolvable; every GEMM and attention on the portable instance x215 (bf16) and x62.5 (binary32) end to end, as the sites' readings predict; `px-dispatch.json` 28 of 28 and `px-dispatch-c.json` 34 of 34 RED; PX-3b-2: `planner.measured.parity` 456 -> 0 (new: 114 version-1 records, R9, the plan's price, the native planner's bytes and the native hydrate's pack), `planner.malformed.accepted` 188 -> 0 (the version-1 laws among them), `train.plan.measured.mismatch` 54 -> 0 (new: seeded tables over the 27 state cases, the picks priced, planned and lowered by the C, the dispatched program's words and the C step's bits), the law rail held to the oracle's plans, alternatives and m_target on `plan_measured.mlir` and to the table's refusals on the structural corpus, `px-measured.json` 20 of 20 and `px-measured-c.json` 11 of 11 RED | **landed** |
| **ALIAS-SWEEP** (P1) | — | the ExecutionPlanV1 alias law in O(n log n) on both rails, PX-2b's follow-up: a sweep over the lifetimes' ticks (at one tick the ends before the starts, the intervals being half-open) keeps the live lifetimes ranked by (bank, offset) in a Fenwick tree and checks a lifetime that starts against its two live neighbours alone -- until a pair is found the live lifetimes of one bank lie apart -- and the first lifetime aliasing an earlier one, the pairwise law's verdict, is a binary search of sweeps run only once the whole holds a pair; the codec's `first_alias`, and in the C twin `bcir_ep_verify_lent` and `bcir_ep_check_pack_walk` over scratch the caller lends (`bcir_ep_sweep_bytes`: 62 bytes a lifetime and 4, any alignment, no heap; the lowering lends its executor's bytes), the pairwise law kept, heap-free, where none is lent | every verdict the pairwise law's: the codec's on 3,000 crowded draws (equal ticks, touching spans, three banks) and each moved apart, its message the same pair; the C twin's lent, unlent and one byte short the codec's on 400 crowded plans, a third with a lifetime breaking its own law, the lifetimes a walk hands over the same both ways and no byte past the lent scratch written; both rails n log n (16x the lifetimes under 64x the time); `fuzz_streampack.c` aborting on any disagreement; `alias-sweep.json` AP1-AP8 and `alias-sweep-c.json` AC1-AC10 RED; measured on the 9.84M decoder's packs (binary32, one thread): a ten-step lowering 51.2 -> 26.8 ms, its plan verifier 20.7 -> 1.5 ms, the codec's law 82.2 -> 6.2 ms, and over GEM's reuse shape 2,712 -> 24.2 ms at 8,000 lifetimes ([alias-sweep/](measurements/2026-10-21/alias-sweep/)) | **landed** |
| **OT/BG (BG0)** (P1) | — | PR #821's backend-optimality experiments and entry gates made executable ([the ledger](BCIR_OT_BG_LEDGER.md)): `tools/perf/ot_contract.py` holds BG0, the measurement contract -- the comparator routes, gap kinds and host capabilities as closed vocabularies, the record every experiment writes held to one shape, the sixteen experiments (OT-01 to OT-16) as a registry and the eight gates (BG0 to BG7) as requirements over evidence (a record measured, a GEM+ row at its bound, a capability, a driver-ladder milestone attested by a report, another gate's PASS); `tools/perf/ot_run.py` runs what this host can and writes every record, unavailable naming the capabilities a host lacks and never simulated | BG0 and BG1 PASS on this host: every experiment's record under the contract, five measured on BCIR's rails (OT-01: the first common block and its backward within its binary32 bound on all nine shapes of the proposal's CPU grid, the worst 0.366 of its bound; OT-03: 27 of 27 state cases one state from the direct loop, the program and the pack; OT-04: one intervention, the state kept, x0.9543 (0.915-0.995) beside A/A x0.9689 (0.927-1.013), not resolvable beside its control; OT-06: the C plan's arena x1.326 of G26's bound, placed x1.0; OT-14: the trace probe x1.0159 (0.973-1.060) beside A/A x0.9772 (0.941-1.015), not resolvable beside its control), the four `train.plan.*` rows BG1 reads at 0; BG2 and BG4-BG7 UNAVAILABLE (a GPU, QEMU, a device rig), BG3 OPEN (the UART D0-D2 report); `ot-contract.json` OC1-OC15 RED ([ot/](measurements/2026-10-21/ot/README.json)). **The PyTorch and Triton routes (2026-10-22):** `tools/perf/ot_torch.py` runs P-EAGER in OT-01, the capture cost of P-FX, P-AOT and P-IND (OT-02), P-EAGER and P-IND in the block portfolio with T-DSL rows from a Triton-CPU session over this tree's tensor unit (OT-05), the training frontier (OT-10) and Inductor's cache lifecycle (OT-11), nine experiments measured: the 9.84M decoder trains at 272 ms a step against eager's 533 and Inductor's 390; B-DIRECT's GEMM 2.2-3.4 times Triton-CPU's; the SwiGLU block as the trainer runs it (kblock+exp) faster than PyTorch's in 16 of 18 comparisons at four threads and 10 of 18 at one, slower only on the largest block at one thread (512 x 768 x 1024, 1.37-1.38 times) and on 512 x 257 x 1025 against Inductor (1.10 times) -- the first run's one-thread 1.17-1.44 times was v1's libm SiLU passes, which the trainer does not run -- with the k-blocked GEMM's large-A and transposed (weight-adjoint) forms behind MKL's there, the next training target ([block-parts/](measurements/2026-10-22/block-parts/README.json)); `ot-contract.json` OC1-OC48 RED ([ot/](measurements/2026-10-22/ot/README.json)) | **started** |
| **PX-6 (GPU)** (P2) | — | the step program lowered for a device and synchronized there: its launches as device kernels, its jobs' ordering and the host's checks as device synchronization, the same program words and the same verdicts | hardware-gated: this host has no device, so an explicit skip here, never an emulated pass | **pending** (continues in a local session on the hardware) |
| **ITS** (P2) | — | the ITS security-envelope study (`docs/research/BCIR_ITS_ASN1_BINARY_STUDY.md`): TS 103 097 V1.1.1's binary rules reconstructed and held to the 2015 paper's published lengths; the same values under BCIR's ASN.1 rules on a one-to-one transcription and on a TMSAO schema (prose rules in the type, three integers shaped, an X.683 PER instance); every bit attributed to content or framing (`its_study`); `cgen` compiling the modules to straight-line C for COER, UPER and the V1.1.1 byte rule over one value model | `its.reconstruction.mismatch` 0, `its.size.binary.wins` 0 of 12 (the paper: 3 of 4 lost), `its.size.uper.avg` 97.7 octets (binary 108.6, EXI-opt 98.4; floor 96.1), `its.codec.parity.mismatch` 0 of 40, `its.coer.vs.binary` 0.64; the generated decoders through a 0-failure oracle differential under ASan/UBSan and libFuzzer (`test_asn1_cgen.py`, `test_its_security.py`) | **landed** |
| **OER-EXT** (P1) | — | X.696 extensibility on every OER rail, found by the ITS study: §16.2.2's extension bit led no preamble on `oer.py`, the E1 emitter, its C twin or the plan-driven C decoder, and §16.4/§16.5 additions and §20.2 extension alternatives were spelled as root ones; the bench's field builders read the plan's constraint again (they had read attributes plan version 3 removed), the C PER plan decoder's SIZE lower bound and §17.8 alignment, and the bench decodes every case once before timing it | byte vectors cross-checked against an independent OER codec (`test_asn1_oer.py`, `test_asn1_emit.py`, `test_c_oer.py`, `test_c_per_plan.py`, `test_asn1_native_bench.py`) | **landed** |
| **C-PERF** (P2) | — | the C ASN.1 rail made faster with identical outputs: the PER bit reader an octet at a time and a string body skipped rather than read (the plan-driven PER decode 1.9 -> 0.36 µs ALIGNED, 2.0 -> 0.27 µs UNALIGNED on a 200-octet record); the generated codecs' cursors in registers, word-at-a-time bit I/O, single-load big-endian words; the per-field primitives forced inline (GCC's unit-growth limit had left the bit writer out of line, so every field went through memory), one test serving the bit reader's fast path and its truncation check, no reader address escaping into the slow path | the TMSAO UPER codec 2.9-3.3x faster to encode and 1.6-1.8x to decode under GCC 13, 1.5-1.75x under clang 18 (interleaved A/B, same outputs); `its.uper.vs.binary` 1.41 against its floor 0.14, `its.coer.encode.floor` 4.5 and `its.coer.decode.floor` 4.5 against bound 1.0; next: bounds checks hoisted over fixed-size runs, an APER codec (octet-aligned key and signature runs at 102.0 octets average) | partly landed |
| **DOCS** | — | the current-state audit's GEM+ section | docs governance; the audit's item table reconciled with the ladder (§1.1 there), S6 named an explicit hardware skip | **landed** |
| **S6** (P3) | 16 | TMSAO-3 | two materially different physical targets with PMU counters | hardware-gated: an explicit skip, never simulated |

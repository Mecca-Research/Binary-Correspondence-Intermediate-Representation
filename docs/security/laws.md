# The Security Gate Laws

A registry of the durable engineering laws extracted from the PR #749
adversarial hardening campaign (Claude ⇄ Codex, 30+ review rounds, ~100
closed findings). The Python gates that produced these laws are one
implementation; the laws are the contract. When BCIR components migrate to
C++ and C, **the laws port, the code does not** — each entry carries a port
note saying what the law becomes on the native side.

Witnesses name the tests that prove the law can fire -- for the campaign's
own laws, in `bcir/tests/test_security_assurance.py`; for a law learned on
another rail, in the gate that owns it. Every law was learned from at least
one live finding; none is speculative.

## The harvest protocol

Each finding from an adversarial review round is graded on two axes:

* **Severity** (T0–T3): T0 verdict-flipping on realistic input · T1
  crash/resource/evasion on hostile input · T2 contract drift between
  paths or platforms · T3 spec-exotica inside declared subsets.
* **Harvest**: **NEW-LAW** (establishes a law not yet in this registry —
  the registry gains an entry) · **INSTANCE** (a new entry point to a
  registered law — the law gains a witness) · **LOCAL** (a fix with no
  transfer value beyond the code it touches).

The rolling three-round NEW-LAW rate is the loop's vital sign, tracked on
the campaign ledger alongside severity.

## The staleness rule (declared, not discretionary)

The adversarial review loop on a PR is **stale** when **three consecutive
review rounds yield zero NEW-LAW findings**. On staleness: merge the PR,
freeze its gate contracts as the version's baseline, and redeploy the loop
to the next newborn component — the loop's value density is highest against
fresh contracts, and a stale loop optimizes one implementation instead of
BCIR.

## The laws

### L1 — Every exit is a verdict
Every path out of a gate returns one of PASS / FAIL / INVALID-VACUOUS /
UNAVAILABLE-SKIPPED — error paths included. A traceback in place of a
structured report is itself a defect: it skips the JSON artifact and the
exit-code contract. Witnesses: `test_campaign_launch_failure_is_structured`,
`test_compiled_verifier_timeout_is_a_structured_failure`,
`test_q8_read_io_failure_is_not_graceful`,
`test_seed_construction_failure_is_a_structured_campaign_verdict`,
`test_secret_scan_discovery_failure_is_a_verdict`,
`test_unreadable_expected_inventory_is_a_failing_report` (a gate's own
reference data is input too),
`test_expected_inventory_requires_its_fields` (an ABSENT field is not
an empty one),
`test_differential_setup_failure_is_a_verdict` (fixtures built by the
oracle under test fail like anything else),
`test_malformed_verifier_diagnostics_are_a_disagreement` (a verifier's
RETURN value is input too, not only what it raises),
`test_staged_archive_spool_failure_is_a_finding` (the temporary file a
gate writes is I/O like any other),
`test_compiled_fixture_io_failure_is_a_verdict` (a guard on BUILDING the
fixture is not a guard on WRITING it),
`test_inventory_depth_bomb_is_a_verdict` (every token valid and the
parser still bottoms out — a size cap is no defence against depth).
Post-campaign instance: `test_unwritable_requirements_are_a_verdict` (the
advisory rail's own temporary directory and requirements file are
resources of the run; a full or read-only TMPDIR is that run's fail-closed
verdict, not a traceback out of the required audit).
Post-campaign instance (the installed-environment audit, 2026-09-04):
`test_installed_mode_enumeration_failure_is_a_verdict` (broken distribution
metadata makes `importlib.metadata` raise; in a required job that is a
structured FAIL with the reason, never a traceback).
Review instance (#761, 2026-09-05):
`test_a_manifest_whose_root_is_not_an_object_is_a_finding_not_a_traceback`
(`[]` and `null` are valid JSON; the ODS→IRDL inventory gate dereferenced
the decoded root and raised `AttributeError` in place of its verdict, with
no `--json-out` report and no exit code).
S3-B instance (2026-09-23): the G15 grading function (`ring_fixtures.measure`)
raised `FileNotFoundError` when the harness it was handed did not exist, and let
any exception but the codec's own escape -- a traceback where nine rows belonged.
Every rail call is now a count (a rail that raises, or prints what cannot be
parsed, fails every fixture it was handed), and `tools/c/check_ring.py` exits 0,
1 or 2 (UNAVAILABLE, never a pass); the C gate refuses to score a mutant it could
not grade as a catch.
S3-C instance (2026-09-24): the G16 fault table's first sweep sent one defect
through the grader and got a traceback instead of a row. The shards had lost
their vector, so the manifest encoder refused its own output. The self-check did
its job, but it fired while `measure()` was still *building* the hostile corpus
it grades against, outside every fail-closed wrapper. The corpora are the
oracle's own splits and freezes, so a defect in the oracle can surface first as
a corpus that cannot be built. Every corpus is now built through one guard that
fails each row the corpus feeds (`handoff_fixtures._built`), and so is the Stage
3 exit flow. The witness patches `split` to raise and asserts named rows, not an
exception.
S4-A instance (2026-09-24): R9 raised on two forgeries where it owed a verdict. A
realization whose lane was a plain int reached the diagnostic's `.name`
(`AttributeError`), and an unhashable phase id reached the phase-order lookup
(`TypeError`). On the parent that was 176 of the 232 misjudgments
`planner.r9.misjudged` counts, 88 each. The compact admissibility would have added a
third: it builds a set of the (lane, width, name) triples it must re-derive, so an
unhashable name raised while the set was built. All three now answer with an R9
diagnostic: `_lane_name` is total, and each lookup is guarded. Witnesses:
`test_r9_is_total_over_an_unhashable_forgery`, and the `int-lane@`,
`unhashable-name@` and `unhashable-phase@` forgeries in
`planner_fixtures.r9_forgeries`, each held scoped and unscoped. The row counts a
verdict that raised as misjudged.
S4-B instance (2026-09-24): a `Delta` whose replacements were not tuples (`None`, a
list, a generator) raised `TypeError` from the admission loop. That is a traceback
where the contract promises `DeltaError` before anything moves. The admission now
refuses the shape first. Witnesses: the malformed-delta corpus
(`delta_fixtures.malformed_deltas`: `the resources None`, `the claims a list`, `the
claims a generator`), graded on every rail by `delta.malformed.accepted`, which
counts an exception of any other type as accepted. The grader follows the same
rule: a mechanism that raises fails every comparison it owns, and a corpus that
cannot be built fails its rows (`delta_fixtures._built`), so the parent tree, where
every mechanism is absent, grades to a number rather than a traceback.
S5-A instance (2026-09-25): R12 now reads the alias facts of a kernel's text -- its
parameters, its accesses' attachments and the metadata graph they name -- and text
is untrusted input: a dangling `!12`, a list that names itself, a truncated line.
`verify.alias` answers every one of them with an R12 finding and never raises.
Witness: `test_r12_reads_any_text_without_raising` (every eighth-length prefix of a
kernel, a kernel with dangling and self-referential nodes, one with no function).
The grader holds the emitters to the same rule: a lowering that raises anything but
`NotImplementedError` for a module it must refuse is counted as having lowered it
(`alias.refusal.accepted`) -- a traceback is not a refusal.
SP-ENC instance (2026-09-25): a gate grading two rows let one row's refusal hide the other's
finding. `check_encode.py` measured the parity row and then the call floor, and the call floor
refuses to time two encoders that disagree. Under a defect that changed the bytes, the grader
raised after the parity row had fired, the report named only `grader`, and the fault sweep read
it as the wrong check. Each row is now graded on its own, and a row that raises is reported
beside the rows that did not (`tools/perf/check_encode.py`; the fault `Plain v3 segment: the
layout swaps the phase and the width`).
S5-C instances (2026-09-26):
- `verify_movement` judges a transform and a plan the planner did not mint, and before this
  slice four such inputs raised `KeyError`: an edge naming no source resource, an isolated
  register's lifetime in an undeclared bank, a spec with no home for a resource, and a remat of a
  producer reading an unplaced register. A fifth input was worse than a traceback: a copy
  re-declared in the MMIO domain passed every law, because the exemption meant for device
  registers also covered copies. The laws now check what the relation is judged over before any
  lookup, look homes up totally, and hold copies out of isolated domains. Witnesses: the law
  variants `edge.unknown`, `claim.undeclared`, `copy.isolated`, `spec.homeless`,
  `lifetime.undeclared`, `lifetime.domain`, `edge.isolated` and `remat.device_input`, each refused
  by exactly its own law. Faults: `Totality: ...` in `tools/testing/faults/movement.json`.
- The grader repeated SP-ENC's lesson one level up. The law variants are minted from the planned
  corpus, so a planner or transform defect that dropped the edge a variant breaks made
  `law_variants()` raise, and the fault sweep read three such defects as `grader`. The law rows are
  now their own section: a corpus that lost an edge leaves them unmeasured (a `rows` finding), and
  the planner rows report the defect.
CF-GSTRUCT instances (2026-09-29): a frontend's refusal is its verdict, and both cfront rails had
paths that ended in a crash instead. The twin bound a file-scope struct with struct index -1 and read
`c->s[-1]` on every member access: 19 of 26 forms on struct globals crashed the parent twin, and a
member access on a scalar (`x.n`) died on SIGSEGV. The oracle raised a bare `KeyError` out of
`compile_unit` on a pointer to a struct it had not laid out (an opaque handle, or the self-referential
`struct node *next`), a traceback the pipeline cannot route to its fallback. The twin now finds the
struct index once for both of its consumers, and refuses a member access on a non-struct; the oracle's
two type resolvers share one total lookup (`_aggregate`, L14). Witnesses:
`test_a_member_access_on_a_non_struct_is_refused_on_both_rails` (the refusal, never a signal),
`test_a_pointer_to_an_incomplete_struct_lowers_and_only_its_layout_is_refused` (since CF-SELFREF the
pointer lowers on both rails; a use that needs the layout is the refusal). Faults: `twin: a member access
on a non-struct reads c->s[-1]`, `oracle: an undefined struct is a bare KeyError`.
**Port note:** every C gate function returns a status enum on every path;
`abort()`/uncaught exceptions in gate code are defects by definition.

### L2 — A gate must be able to fire
Prove RED before landing GREEN. Refuse zero iteration budgets and empty
corpora; require executed negative cases; ask of every checker "what input
makes every loop iterate zero times?" and feed it that input in a test.
A `--require-X` flag is the same claim in a smaller frame: it promises
the rail RAN, so a preflight that only proves the rail was *discoverable*
leaves the run green over zero executions.
Witnesses: `test_decoder_that_accepts_everything_is_a_finding`,
`test_secret_scan_of_the_current_tree_is_non_vacuous`,
`test_ci_exercises_the_declared_python_floor` (a support claim no job
exercises is asserted by nothing),
`test_require_compiled_demands_the_rail_actually_ran` (discovery resolved
once per campaign, and every unavailable required witness is a
disagreement).
Post-campaign instances (the advisory rail, 2026-09-03):
`test_advisory_requirements_are_handed_to_the_engine_as_files` (the rail
handed pip-audit `--requirement -`, which the engine refuses; the rail had
never run, so every green it reported was over zero executions — found the
day it first ran live), `test_require_advisory_fails_when_the_engine_is_absent`
(the job that installs the engine requires it; elsewhere the skip is
recorded, never silent), `test_advisory_over_zero_dependencies_is_vacuous`
(an engine that exits 0 over an install set it collected nothing from has
audited nothing).
Installed-environment audit instances: `test_installed_mode_requires_an_engine`
(an environment audit with no engine is nothing, and has no flag to opt out),
`test_installed_mode_refuses_an_environment_missing_what_it_claims` (a job that
claims to audit the model-lab closure but runs in an interpreter without torch
has audited some other environment; the missing expectation is a FAIL that
names it, and the engine still ran over what was there). Live instance: the
gate fired on its first CI run, on both runners, over `setuptools` 78.1.0 that
torch's CPU wheel had pulled from the PyTorch index (2026-09-04 audit F12) —
a gate that can fire, and did, before anything else was proven about it.
S0-A instances (the verifier, 2026-09-04): EV1–EV3 lived in
`kbcir.events.check_event_phases` with their own tests and were wired into no
entry point, so the canonical `verify(module)` could not fire on an unarmed
interrupt source — a law nobody calls holds vacuously
(`test_ev_laws_are_part_of_the_canonical_verifier`). R9's cost re-derivation
was vacuous for every caller that omitted the target, and the performance
audit's own K_BCIR→StreamPack case verified its plan with no scope at all, so
a forged step cost passed 4,096 times out of 4,096
(`test_r9_refuses_a_forged_step_cost_only_the_scope_can_see`; the harness row
`verify.plan.r9.vacuous` freezes that 1.0 and now reads 0.0). The C rail's R9
accepted any `cost` and any `width`
(`test_c_planner_width_contract_and_r9_rederives_costs`).
S0-B instances (the MLIR rail, 2026-09-04): two compiled fixtures
(`verify_timing_lifetime.mlir`, `cost_model_barrier.mlir`) carried RUN lines
and expected-error markers that no runner executed, so their five R19–R21
negatives asserted nothing (`test_mlir_fixture_inventory.py` named them
before the runner did); `bcir-optimize` and `bcir-hydrate` advertised
verifier checkpoints and ran no verifier, so an illegal module planned and
hydrated (`pipeline_checkpoints.mlir` refuses it under both); and R2 held
vacuously across modules -- a root-global registry map let one module's
claim resolve another's resource (`verify_module_scope.mlir`).
S0-C instances (both rails, 2026-09-05): the parent build admitted every defect
shape the structural corpus now carries -- a duplicate phase id, a dependency on
an undeclared phase, an i32 device-register address under a 64-bit target, an
unsorted or arity-mismatched manifest artifact record, a calibration certificate
whose constants the capability never used, an M5 field of width 0 -- and
`-bcir-schedule` put a phase before the phase it depends on; on the oracle a
zero stride folded to 1, a negative count verified clean, and an HBM-only MAP
program was refused. The corpus's own comparison is witnessed:
`test_findings_name_every_kind_of_disagreement` injects each way a rail can
disagree with the corpus and asserts each is a finding.
Review instances (#761/#762, 2026-09-05): the ODS→IRDL inventory gate counted
a `//`-commented `irdl.operation` as projected and stayed PASS over a
projection that defined one operation less
(`test_a_commented_out_declaration_is_not_a_declaration`); the
fixture-execution gate counted a `#`-commented runner line as an execution --
green on the exact scenario it exists to catch
(`test_a_commented_out_reference_is_not_an_execution`); and the corpus's
`also_laws` was an allowlist, so a rail that dropped a required diagnostic
passed the subset check
(`test_a_declared_additional_law_is_required_not_merely_allowed`). A text
gate reads its sources the way their compilers do (`active_text`,
`active_shell_text`), and a documented requirement is asserted, never merely
permitted.
S0-E instance (2026-09-05): the maxima-only R11 was a rule whose loop iterated
zero times over its own defect class -- a resource that moved while another
held the maximum, or one declared after hydration, kept the header tags equal to
the registry maxima, so the parent build ACCEPTED both on all three rails (the
oracle over `vector_add`, the C `bcir_sp_check_generation` over the mutator's
`stale_vector`, `-bcir-verify` over a two-resource registry). StreamPack v4's
per-resource vector makes each a refusal, and the adversarial gate keeps the RED
as a witness: `stale_vector`, `missing_vector_entry` and `undeclared_vector_rid`
must pass the maxima-only API and fail the vector
(`test_c_rejects_stale_generation_vectors_per_resource`,
`test_generation_drift_under_the_maxima_is_R11`, `verify_generation_vector.mlir`).
S0-F instance (2026-09-05): the native rig's strided pass iterated n times over
n/16 elements -- `(k * 16) % n` on a power-of-two n -- and reported a
"cache-defeating" regime whose working set was one sixteenth of the buffer;
nothing counted what the walk touched, so the claim could not fail. The walk is
now a proved full-cycle permutation AND a non-timed census counts the unique
elements per regime into the evidence the table carries
(`test_strided_order_is_a_full_cycle_permutation` pins the parent's n/gcd,
`test_native_rig_reports_census_samples_and_an_attested_tenancy` reads the
count back). A measurement's coverage claim needs a witness like any other gate.
S1-A instances (2026-09-05): the divergence row's fixture was built to exhibit
the defect it tracks, and the slice that fixed it keeps the fixture able to fire
-- `test_the_divergence_fixture_still_reproduces_the_reports_own_number` drives
the retired pricer (`price_waves_legacy`) over the same four claims and requires
the report's 1.9922, while `test_the_divergence_row_reads_one_artifact` requires
exactly 1.0 from the canonical price; a fixture that no longer exhibits the
defect cannot grade the fix. The RED was recorded on both rails before any code
moved: a gather placed at 0 before its producer's 5248 by the oracle's three
schedulers and the law rail's three passes, a fence overlapped by a
data-independent claim, and the CSE copy credit granted to a duplicate over a
different count, offset or immediate and to atomic, barriered and volatile
duplicates (`schedule_hazards.mlir` and `cost_model_cse_neg.mlir` pin the
refusals; `test_schedule.py` / `test_fusion.py` are the oracle twins). The
harness itself refused the first cut of the canonical pricer: a full
re-placement per trial made the re-selection sweep 1,100x the serial pass and
the `ratio` row reported REGRESSION -- a gate that fired on the slice that
introduced the regression, before the slice claimed credit.
S1-B instances (2026-09-12): the digest cache the roadmap warned would rebuild
the Class-B vacuous check if it survived a mutation is held to the negative
first -- `test_an_undeclared_in_place_edit_cannot_pass_a_verifier` edits a claim
field with no declaration and requires the verifier to refuse the cached
identity and report the digest mismatch, `test_cross_module_substitution_is_refused`
presents module A's identity for module B, and the exact harness row
`static_memory.digests.2048` counted three full digests per plan-and-verify chain
on the parent (RED) before reading one. A cache that cannot be shown to be
refused is a cache that has passed nothing.
S1-C instances (2026-09-12): the plan-as-bytes gates are counted failures over
fixed corpora and were measured on the parent first -- 26 corpus plans that
could not round-trip, 27 readers that could not read, 6 stale and 39 malformed
(variant, rail) pairs that nothing could refuse -- so the rows had somewhere
to fall from; every malformed variant is minted through a raw writer that
bypasses the codec's laws (`plan_fixtures.raw_encode`), because an encoder
that refuses to emit a malformed plan cannot also be the witness that the
decoder refuses one.
S1-D instances (2026-09-12): the alias fixture was composed with the token
placement and shown to alias before the planner learned schedule liveness, and
the static-memory verifier is held to forgeries the exact rail invites -- a
forged stop reason, a forged lower bound, an offset moved to an alias-free but
non-solver position, a first-fit plan claiming the exact rail's stop reason --
each refused by recomputation, never by reading the plan's own claim about
itself (`test_the_verifier_recomputes_an_exact_layout_rather_than_trust_it`).
S2-A instance (2026-09-13): the general case was made reachable and measured
RED before it was priced incrementally (`sweep_fixtures.general_fixture`: one
step-shortening trial per pair, every trial a full re-placement), and the delta
search is held to the full re-placement it replaces, kept alive as
`optimize_scheduled(delta=False)`: the same assignment claim by claim, the same
step costs, price and artifact on 1,344 cases, and the placer to `schedule_eft`
on 6,840 random trials and 1,690 adoptions -- a faster sweep that picked a
different plan would not have been made faster; it would have been changed.
S2-B instance (2026-09-13): the exact rail is held to oracles that share no
code with it -- the partition optimum on the section 6.1 corpus
(`exact_fixtures.partition_optimum`, a symmetry-broken search over loads) and
the enumeration of every active schedule of a tiny module
(`active_schedule_optimum`, no bound, no symmetry breaking) -- and a
certificate is refused its optimality rung when the scope is undeclared
(`certify_schedule` without a policy: TMSAO-4 with the reason), so the solver
cannot certify itself and a certificate cannot over-claim.
S2-C instance (2026-09-13): a resumed search is held to the uninterrupted run
it claims to equal -- run(b1) then resume(b2) against run(b1 + b2), plans,
bounds, stop reasons, expansions and state digests alike -- and a ranker is
held to the census it claims to order (`dispatch.ranked` refuses a removed,
added or duplicated member), so neither "anytime" nor "learned" can quietly
change what a certificate ranges over.
S2-D instance (2026-09-13): a region is recognized, then RE-VERIFIED against
the module before it is returned, and the verifier is held to forgeries --
non-consecutive claims, a foreign claim, wrong access maps, a local model on
an opaque region, an empty region, a graph of another module -- each refused;
an objective is admitted to the registry only after `verify_objective` proves
its laws on samples, and a lawless operator (a non-associative combine, an
order `select` does not realize) is refused by name, so "semiring" cannot
become a label that admits arbitrary operators.
S2-E instance (2026-09-13): the measured replay gate replays EVERY logged
episode of a scope or refuses -- a candidate without evidence on one episode
is not judged on the rest -- and a `ReplayCertificate` that names a corpus is
admitting only when it covers the log, so the portfolio refuses a
one-episode certificate over a three-episode corpus
(`replay.subset.admitted` 24 -> 0); the corpus reader re-derives the digest
chain and refuses an altered, removed or reordered entry and a forged head;
the class ladder refuses TMSAO-3 without W and M declared and without a
prediction interval from attested silicon on two targets, naming the tenancy
the samples came from.
S2-D/S2-E follow-up instance (2026-09-13): the law has a DUAL a gate can fail
just as badly -- a gate that fires on the machine instead of on the code. The
four `native.*` rows were graded against the baseline host's band although they
divide one compiled kernel by another, so they measure this host's gather
penalty; on this machine that produced a REGRESSION verdict on about one run in
thirty, which is noise wearing a verdict's clothes. `Metric.host_dependent`
reports them INDICATIVE off the baseline host. Ask of every new row both
questions: what input makes it fire when it should not, and what input makes it
stay green when it should not.
S3-A instance (2026-09-23): the obvious quiescent-switch row -- "a switch
requested mid-phase was applied" -- read 0 on the parent tree, because the
loader and context-shard activation REFUSED a mid-phase switch; a refusal is
not a deferral, so the G14 gate counts deferrals LOST (16 on the parent, 0 at
the bound). The C section of `tools/c/check_runtime.sh` proves it can fire: it
rebuilds the plane with the deferral law removed and requires a row to go red,
and refuses to grade the mutant if the law's line changed and the edit did not
apply. Eight injected C faults were each caught by at least one row, and the
state-digest comparison caught the one no verdict saw (a digest that dropped
the drain flag: 52 divergent traces, every decision still conforming). The C
tests fail closed in a checkout: a missing harness source is a failure, never
a skip.
S3-B instance (2026-09-23): the G15 rows' evidence that they can fire is
committed, not narrated: `tools/testing/faults/ring.json` injects 22 defects,
each one law on one rail -- the seqlock re-check, the lap count, the full ring,
the epoch law, a deposed producer, the takeover repair, the progress
publication, the geometry CRC and the control-slot law; the envelope's CRC and
session law, the gap count, the stale generation and the unknown REQUIRED
signal; the table's bytes; the control transport -- and `red_sweep.py` saw all
22 fire their own row (a green control first; every injection and restore
proved by digest). ThreadSanitizer is held to the same standard: the C gate
makes the relaxed atomic stores plain and requires a race REPORT, not merely a
failure. Its absence has an owner: the x86 C runtime job installs the TSan
runtime and sets `BCIR_REQUIRE_TSAN=1`, so there an unavailable TSan fails,
while a runner without it (the aarch64 job) prints an explicit skip -- all three
branches (available, absent, absent-but-required) driven before landing.
S3-C instance (2026-09-24): `tools/testing/faults/handoff.json` injects 34
defects across the oracle, the C twin and the C++ seam. Each one is a single
law: the admission, the registry binding, the epoch, a moved owner, dispatch in
place, the freeze's header and claim laws, the manifest's wire laws, the
partition, the sub-pack and frame spellings, the reassembly predicate, and both
state digests. Through the Stage 3 exit flow it also covers the *other*
boundaries one generation crosses: the plane's compare-and-swap, the intake's
stale law, and the telemetry ring's loss count. The first sweep caught 29, and
both misses were defects in the gate, not the table. One was a public frame
spelling that no row measured (L14); the other was a corpus-build traceback
(L1). After the fixes, all 34 fire their own row.
S4-A instances (2026-09-24): R9 had no rule for one field a step carries. It checked
each step's realization against its claim's offer, and the order of the steps'
phases, but never that a step's phase is the phase that declares its claim. So a
step moved to a phase the module never declares was accepted: 56 of the RED row's
232, scoped and unscoped. The corpus that found it forges each field a step carries
once, at the first and at the last step (`planner_fixtures.r9_forgeries`). That asks
one question of a verifier: which field of the record it verifies does no rule read?
R9 now binds the phase (`claim X: realized in phase P; the module declares it in
phase Q`), and the forgery counts in the row. `tools/testing/faults/planner.json`
injects 29 defects, each one law on one rail:
- the Python planner's tie-breaks, couplings and sink;
- the offer's CSE and deforestation state;
- R9's lane identity, phase binding, lane diagnostic and base-cost compare;
- the C planner's twins of these, its phase roots, its Θ weighting and its 128-bit
  carry;
- both decoders' wire laws, and the encoder's primary-resource rule.

The first sweep caught 26. Each miss was a witness that could not see its law
(L11). After the fixes, all 29 fire their own row.
S5-B instance (2026-09-25): the G10 parity rows skipped every unit the twin
refused. A twin whose every report failed therefore compared nothing, and both rows
read 0. A refusal now counts on the row whose report failed. The one exception is
the pinned preprocessor limit (`escape_fixtures.TWIN_PREPROCESSOR_LIMITS`), and the
parity test holds that pin exact: a pinned unit that starts to compile fails it.
CF-LIMITS (2026-10-01) closed that limit on the twin, so the pin is now empty and the same
test holds it empty: every corpus unit is compared.
Fault: `Twin driver: every report fails, so the twin reports on nothing`.
CF-VOL instance (2026-09-25): `tools/testing/faults/volatile.json` injects 23 defects, on
both rails, into the device-region type rule, a global's domain, R3's ordering pass, the
access mark, the exact-width slot and volatile spelling of the emit, the effect report's
device rule, the pointer cast, a global's value type, the array-of-pointers declaration
and the file-scope pointer read through. The first sweep caught all 23, one of them on a
row it did not name: a loaded value that stays volatile does not break R3 -- the ordering
pass makes every claim touching it a device claim -- it re-reads the device at each use,
which the emit row sees. The expectation was wrong, not the gate; the table names the row
that owns the law.
S5-C instance (2026-09-26): the decoder fuzzer had walked the ExecutionPlan twin over every
input since G11. But its corpus held only a StreamPack and every plan is CRC-sealed, so no mutant
ever reached a plan law. The target now also runs each input with its CRC repaired, the BCIRQ8
checksum repair, and its corpus holds v1, v2 and v3 plans. The first v2 seed chosen was 85 KB and
ran 12 inputs per second; the small one runs 585. A seed's size is the campaign's budget. The
Python decoder campaign had no plan surface at all; it has one now (`plan`, a v3 movement plan,
sealed).
Ring drain instance (2026-09-30): the two-process harness's drain race (a consumer that read `stop`
after its EMPTY) needed a preemption at one instruction, so no test could count on it: the gate
could not fire on demand. A `--procs` run now takes a drain window that forces the interleaving on
every run, and the window is itself held to firing. A window run must report the window it
declared and at least one nap inside it, or the run is a violation. The table's first sweep caught
two of the three new faults. The third, a harness that never opens its window, passed because the
check compared the report against the argv it built, which the fault had also emptied. The check now
compares against the window the run declared. Faults: the late `stop` read, a consumer that never
naps, a run that drops its window (`ring.json`, 25 of 25).
Ring late-kill instance (2026-10-18): the same law, a second interleaving. A supervisor descheduled
between seeing the producer pass half the stream and killing it let the producer finish and detach
first, and the successor's takeover of a detached producer was rightly refused: CI hit it once, two
violations with every record delivered. It too needed a preemption, so the killed peer now parks
three quarters of the way through the stream, and a `--procs` run may declare a kill delay that puts
the kill after the park on every run. A late run must report its delay and its peer parked, or the
run is a violation. Faults: a producer and a consumer that never park, a supervisor that ignores its
delay, a fixture that never passes it (`ring.json`, 29 of 29).
RING-PARK instance (2026-10-19): the forcing was itself a timing assumption. The late run held the
supervisor 100 ms after the mark and took the peer to have parked by then; on a loaded aarch64 runner
(four cores, the suite's other workers, a 32-slot ring) the peers took longer, both late kills found
them short of the park, and the L2 check scored the two runs: right to refuse them, wrong to depend on
the host. An interleaving forced by a sleep is forced only on a host as fast as the sleep assumes. The
supervisor now holds until the peer reports it has parked (`await_park`, bounded: a peer that ends
unparked is a refusal), and a stall run stops the killed peer 300 ms at the supervisor's mark -- slower
than the old hold on every host -- and must report the whole stall, or it is a violation. Faults: a
fixed hold for each peer, a supervisor that never waits, a peer that never stalls, a fixture that never
passes the stall (`ring.json`, 33 of 33).
**Port note:** identical in any language; fault injection is part of the
gate's definition of done.

### L3 — Bounds live where the resource commits
A cap checked after materialization is not a cap. Decompressors allocate
their declared dictionaries before emitting a byte (found three separate
ways: xz streams, ZIP LZMA members, `ast.parse`); `stat` follows symlinks
while the read that follows does not care what `stat` said; a declared size
is not a read bound — read one byte past the cap and refuse the remainder.
Witnesses: `test_xz_dictionary_memory_is_bounded`,
`test_zip_symlink_under_lzma_is_uninspectable`,
`test_oversized_python_source_is_a_finding`,
`test_symlinked_pyproject_is_unasserted`,
`test_tar_probe_never_parses_compressed_bytes`,
`test_assignment_matcher_is_linear_time` (a quadratic matcher commits
CPU the same way a decompressor commits memory),
`test_staged_blobs_are_bounded_before_materializing` (a compressed
object commits memory when it is expanded, not when it is listed),
`test_concatenated_xz_streams_are_bounded` (a stream COUNT is a
resource: empty streams advance no output cap at all),
`test_worktree_source_read_is_bounded` (stat answers about the past;
the read is the commitment),
`test_secret_scan_worktree_read_is_bounded` (the same bound, the third
rail to receive it),
`test_expected_inventory_is_bounded_at_ingress` (a gate's own reference
data allocates like any other input),
`test_concatenated_compressed_streams_are_counted` (the same stream-COUNT
bound the xz rail got, on gzip and bzip2 — a budget that measures the
wrong resource is not a budget).
Review instances (#762, 2026-09-05): `-bcir-verify` derived `4*strided_q8`
unchecked -- a ratio above INT64_MAX/4 passes R8's floor, and the signed
overflow was undefined behaviour where the law owes a refusal (a wrap prices
the derivation at 1); the product goes through `checkedMulNonnegative` like
every other product in the pass (`calibration.strided_q8_overflow`, both
rails). The oracle's `BinaryField` admitted an end offset the law rail's
signed 64-bit field arithmetic cannot represent (`m5.field.end_overflow`).
CF-PPLIMITS instance (2026-10-02): the token bound the cfront rails share was
declared the compile's work budget, but the structural canon behind every
digest spelled a value number as its whole dataflow tree, so its bytes grew as
the square of a dependency chain and as 2^n over n doublings -- 18 doublings,
500 bytes of source, built 32 MB, and a probe of 8 000 chained locals passed
4 GiB on the twin. A token count bounds the input, not what the canon commits.
A budget on the canon was the first answer, and it refused the digest of valid
C the corpus already held -- CF-CONSTEXPR2's 3 000-term chains, 153 to 380 MB
of canon: a bound that refuses what the rails agreed on is a regression of its
own. Each rail now numbers a value by the FNV-1a of its op and its reads'
numbers, so what the canon commits is linear in what the lowering committed.
Witness: `test_the_canon_numbers_each_value_once_and_is_linear_on_both_rails`.
Faults (`cfront-pplimits.json`): `PO17`-`PO19`, `PT17`-`PT21`.
CF-NAMECACHE instance (2026-10-03): the twin's first per-function name table
fell back to the slow walks when its allocation failed -- a slower success
where the memory discipline owes the compile's failure (every block released,
no unit, no partial text). The fault-allocator sweep of `cfront-pplimits.json`
found it through `runtime/c/test_memory_discipline.c`: a resource bound is
only honest if a failed allocation is a failure. Fault
(`cfront-namecache.json`): `NC1`.
CF-CALLARGS instance (2026-10-03): a bound that drops the excess is no bound.
The twin's claim held six reads, so its call parser kept a call's first six
arguments and dropped the rest, marking the claim for the escape analysis to
refuse -- but the compile succeeded, `ok=1`, with an emit that passed six
arguments to a function of seven, which C refuses, and a digest the oracle's
no longer. A bound on what a structure carries is a refusal at the point of
entry, in the same words on both rails, or the structure is widened to what
the law admits: both rails carry twenty-four arguments now (sixteen until the
tensor kernels' calls of eighteen, CSUB-6a) and refuse a twenty-fifth alike
(`a call of more than 24 arguments is not supported`). Witness:
`test_a_call_carries_twenty_four_arguments_and_a_twenty_fifth_is_refused_on_both_rails`.
Faults (`cfront-calls.json`): `CL46` (the drop restored), `CL47` (the oracle
lowers one more than the limit).
**Port note:** this is the memory-safety law. In Python these failures were
OOMs; in C the same shapes are allocator abuse and heap corruption. Every
`malloc` sized from input data is an L3 site.

### L4 — Attribute or refuse; never subset a grammar
A hand-rolled parser for a subset of a language has an unbounded surface of
valid spellings it misreads, and an adversary needs only one. Anything a
reader cannot fully attribute must fail closed — and the stable resolution
is to delete the subset reader entirely (this PR raised the Python floor to
3.11 and removed its TOML fallback for exactly this reason, after the
spelling family produced more findings than any other component).
An AMBIGUOUS document is the same defect from the other side: `json.loads`
keeps the last value for a repeated key, so a document saying two things
parses as one of them and the contradiction is never attributed.
Witnesses: `test_scalar_dependency_fields_are_unasserted`,
`test_wrong_shaped_metadata_tables_are_unasserted`,
`test_dependency_groups_fail_closed`,
`test_expected_inventory_rejects_duplicate_keys` (the review parser has
refused this since R23; the two now share one predicate, see L14).
Post-campaign instances: `test_unusable_advisory_output_is_a_verdict` (the
engine's JSON report is input to the gate, parsed strictly — a duplicate
key, a missing or mis-typed field, a depth that bottoms out the parser
under the byte cap — and anything else is the run's fail-closed verdict
with the tail retained, never a traceback);
`test_floor_pins_refuse_what_they_cannot_attribute` (the floor grammar is
two shapes, declared in the tool; a URL, marker, wildcard, compound or
arbitrary-equality declaration is refused and reported, never approximated
into a pin the declaration did not make).
S5-A instance (2026-09-25): R12's reader of an emitted kernel is a hand-rolled
reader of LLVM IR and of C, and a review before the slice landed found it
subsetting both. It recognized an access only when spelled with its alignment --
`load float, ptr %p` is the same load, and the parser fills the alignment in -- so a
plain load in a volatile claim was invisible and passed. It read
`fence syncscope("singlethread") seq_cst` as the barrier: a fence that orders a
thread against its own signal handlers and nothing else. And it took the C
kernel's parameter qualifiers as the facts of every access while the body could
shed them, through a cast or an address, or return between the barrier's fences.
The reader now attributes every `load` and `store` in any spelling the IR parser
accepts (an operand it cannot attribute is an `unreadable` finding). It names a
fence's sync scope (`syncscope("")` is the system scope's spelled-out name). And it
holds a C body to the shape that makes the declarations the whole story: operands
used only by subscript, no address taken, no `return` in a barriered kernel.
Witnesses: the forgery kinds `fence.narrow`, `volatile.bare`, `c.fence.narrow`,
`c.fence.return`, `c.volatile.cast` and `c.volatile.address` in `alias_fixtures`
(252 forged kernels, 196 of which the earlier reader accepted; the signal fence
was already refused, and holds the C rail to the same rule), each with a fault in
`tools/testing/faults/alias.json`.
SP-ENC instance (2026-09-25): an encoder can widen a grammar too, from the other side. `struct`
packs `True` as 1 and any object with `__index__` as its index, and the StreamPack contract
refuses both (`_checked_uint`: an `int`, not a `bool`, in range). A fast path that handed fields
straight to `struct` would have widened the wire's integer language to `struct`'s. The compiled
layouts take only exact types -- an `int` subclass the contract accepts goes to the field path
with everything else -- so `struct` only ever refuses a value (out of range), never accepts one.
Witnesses: `test_struct_packs_what_the_wire_refuses_so_a_layout_sees_only_exact_types`, the
`True` and `_Index` forgeries of `encode_fixtures`, and three faults in
`tools/testing/faults/encode.json` (a bool claim id, an `__index__` target, a bool stride).
CF-PPLIMITS instance (2026-10-02): the oracle read C source with Python's own predicates at seven sites --
`str.isalpha`/`isalnum` for an identifier, `isdigit` for a number, `\w` and `\d` in the preprocessor's tokenizer,
`\d` for a `#line` number, `str.strip` for a directive line, `split(",")` for a parameter list -- each a larger
language than the twin's ASCII reader: `int café;`, `#line ٣`, `\u00a0#define K 3u` and `F(a b)` lowered on the oracle
alone, and `#ifdef café` beside `#define caf 5` took the other branch. Each site reads the twin's grammar now
(`re.ASCII`, `_alpha`/`_alnum`/`_digit`, `[0-9]+`, `_DIRECTIVE_SPACE`, `_params`), and a character past ASCII outside
a literal is refused on both rails for one reason, `NONASCII`. Witnesses:
`test_a_name_that_runs_into_a_non_ascii_character_is_refused_alike_on_both_rails`,
`test_a_macro_parameter_list_is_read_by_one_grammar_on_both_rails`. Faults (`cfront-pplimits.json`): `PO6`-`PO10`,
`PO13`-`PO16`, `PT12`-`PT16`.
CF-PPSPLITS instance (2026-10-03): an eighth site, the line itself. `str.splitlines` ends a line at a form feed, a
vertical tab, `\x1c`-`\x1e`, a NEL, U+2028 and U+2029, where C and the twin end one at a new-line alone: the oracle
lowered `return x\x1c + 1u;` with the character gone where the twin refuses it, a NEL in code vanished before the
reader that refuses a character past ASCII saw it, and `}\f#define K 1u` was a directive here and text there; and
`_DIRECTIVE_SPACE` read a space and a tab alone where the twin's `pp_space` reads a form feed and a vertical tab too,
so `#\finclude <stdint.h>` was a null directive with its header unread. The oracle splits at the new-line alone now, a
CRLF end of line mapped first (translation phase 1, as the twin's line reader reads it), and `_DIRECTIVE_SPACE` is
`pp_space`'s set. Witnesses: `test_a_line_ends_at_a_new_line_alone_on_both_rails`,
`test_form_feed_and_vertical_tab_are_white_space_on_both_rails`. Faults (`cfront-ppsplits.json`): `PS13`-`PS18`.
**Port note:** BCIR wire formats get grammar-complete parsers generated
from the registry, or refusal. No "good enough" readers in C, ever.

### L5 — Everything committed is scannable data
File contents are a fraction of what a repository publishes: tree-entry
names, directory components, symlink target blobs, archive member names
and link targets, and every text encoding (BOM-marked UTF-16/32, BOM-less
UTF-16, escaped spellings, block scalars) all ship in every clone and all
carry secrets. A scanner's coverage claim is over committed *data*, not
over "files".
Witnesses: `test_credential_shaped_filenames_are_findings`,
`test_symlink_target_text_is_scanned`,
`test_archive_member_names_are_scanned_for_secrets`,
`test_bomless_utf16_text_is_scanned`,
`test_yaml_block_scalar_secrets_are_findings`,
`test_json_escaped_credential_keys_are_findings`,
`test_toml_multiline_string_secrets_are_findings`,
`test_single_line_toml_multiline_secrets_are_findings`,
`test_bomless_utf16_with_cjk_preamble_is_scanned`,
`test_utf16_probe_survives_a_split_surrogate_pair`,
`test_escaped_toml_delimiters_do_not_end_the_value`,
`test_yaml_escaped_credential_keys_are_findings`,
`test_wrapped_mapping_values_are_findings` (a value may reach its key
across a line break in JSON and YAML alike),
`test_dotted_toml_keys_reach_the_continuation_collectors`,
`test_escaped_keys_reach_the_continuation_collectors` (two closed
defects compose into a third that neither fix covered),
`test_bomless_utf32_text_is_scanned` (three NULs per ASCII character
read as binary to every density heuristic),
`test_quoted_dotted_key_segments_are_matched`,
`test_escaped_quotes_in_quoted_key_segments`,
`test_escaped_quotes_inside_inline_values` (an escaped delimiter ends a
value only if the grammar forgets the escape),
`test_multilingual_bomless_utf32_is_scanned` (NUL density is an
ASCII-shaped assumption; decode validity is not),
`test_yaml_node_properties_precede_the_credential` (an anchor or tag NAMES
the node; the value behind it is the same credential),
`test_yaml_explicit_mapping_keys_are_scanned` (`? key` / `: value` is the
same mapping across two lines),
`test_folded_yaml_quoted_scalars_are_scanned` (a quoted scalar folds; the
key half has no closing quote and the value half has no key).
**Port note:** format-level knowledge; transfers verbatim to any scanner
in any language.

### L6 — Suppress by value shape, never by position
Placeholder allowlists inspect the matched value (filler runs, placeholder
words, template references, short whitespace-bearing prose) — never the
line, file, or tree the match sits in. Positional suppression lets a real
credential hide beside an innocuous neighbor.
Witnesses: `test_schema_prose_is_not_a_secret`,
`test_unquoted_passphrases_are_findings`.
**Port note:** identical everywhere.

### L7 — A report is an egress surface
The gate's own output can republish what it found: findings carry
fingerprints, never values; a path that matched is redacted in every report
field (findings, metadata lists, console), component by component; output
survives strict encodings. A crash while reporting is a double failure —
the finding is lost and the gate lied about its verdict.
Witnesses: `test_credential_shaped_names_are_redacted_in_every_report_field`,
`test_secret_bearing_directories_are_redacted`,
`test_credential_in_non_utf8_filename_is_redacted`,
`test_boundary_findings_survive_strict_stdout`,
`test_non_utf8_archive_member_names_are_findings_not_crashes`,
`test_dependency_declarations_are_redacted_in_reports` (a PEP 508 direct
reference can CARRY a credential, and no scanner rule reads URL
userinfo), `test_advisory_output_is_redacted` (a wrapped tool's stdout and
error text are report fields too),
`test_url_username_only_credentials_are_redacted` (userinfo is credential
material by POSITION — redacting only the password half left a token used
as the username intact),
`test_reviewer_findings_are_redacted` (a reviewer QUOTES the code it
reviews, so its findings are the field guaranteed to carry the secret;
redacted through the scan's own predicate, so a report cannot remove less
than the scan would report).
Post-campaign instance: `test_advisory_output_is_redacted` now drives a stub
engine that names the requirement on stderr and in its JSON report, as
pip-audit does, and every field of the structured advisory (`stderr_tail`,
`vulnerable`, `skipped`, `stdout_tail`) passes through the one redaction
predicate.
**Port note:** harsher in C — every format string and every buffer holding
a matched value is an L7 site.

### L8 — Child processes die as trees; pipes drain under budgets
Every spawned tool runs in its own session/group; timeouts and overflows
kill the whole tree (POSIX session kill, Windows tree terminator); both
pipes drain under per-stream byte budgets; a pipe still open after the
reap is a verdict ("descendants held the pipes"), not a hang; and the
put-down itself is total — it never raises inside the bound it protects.
Witnesses: `test_bounded_runner_expires_and_caps`,
`test_flooding_c_campaign_is_bounded`,
`test_reviewer_put_down_kills_the_tree_on_windows`,
`test_put_down_never_raises_from_the_tree_terminator`,
`test_compiled_verifier_descendants_are_a_structured_failure`,
`test_c_campaign_timeout_covers_every_target_the_wrapper_runs` (the bound
is every registered target at its own time bound over the workers, read
from the wrapper that runs them: a fixed multiple sized for 16 targets fell
short at 20).
**Port note:** `posix_spawn` + process groups / Job Objects; the shape is
identical, the primitives change.

### L9 — The instrument must be unswallowable and unfoolable by its subject
A watchdog the bounded code can catch is not a bound (the decode watchdog
derives from `BaseException` because a decoder's `except Exception` wrapped
it into that surface's own graceful rejection). An accounting the subject
can satisfy by accident is not an accounting (a blanket exception tuple
counted unchecked indexing as graceful rejection). An opted-in engine whose
failure is metadata is theater — its verdict gates.
Witnesses: `test_decoder_watchdog_cannot_be_swallowed`,
`test_verifier_watchdog_cannot_be_swallowed` (the differential's watchdog
derived from `Exception` for eleven rounds after the decoder's did not —
one law, two rails, one spelling, see L14),
`test_implementation_errors_are_never_graceful`,
`test_gitleaks_nonzero_fails_the_scan`.
S4-B instance (2026-09-24): the incremental verdict (`verify.delta.VerifyState`)
could have asked the planner which columns it changed. The planner reports them
(`IncrementalPlan.changed`), and trusting that report would make the verdict only as
right as the thing it verifies. Instead, the verdict finds what changed by object
identity between the old and the new module, plan and pack. It also keeps an
`IncrementalOffer` of its own, advanced from the module alone. Witnesses:
- `test_the_verdict_never_reads_the_offer_the_plan_carries`: a plan naming a
  realization no module offers, carrying a candidate map that claims it does, draws
  R9 exactly as the full verifier does;
- the forged rail of `verify.delta.identity`, which hands the verdict the plan or
  the pack of the step before (`plan.stale`, `pack.stale`: a planner or emitter
  that did not move) and a forged field on every step, and must equal the full
  verdict each time.
S5-A instances (2026-09-25): two self-checks that could not hit the law they ran
under. Every harness of the elementwise kernel -- the LLVM AOT/JIT harness, the C and
Q-fixed self-checks, the WASM node harness -- allocated three private buffers
whatever the claim's RIDs said. An in-place claim (`rd=(1, 2), wr=(1,)`) therefore
never ran in place, and no alias fact the kernel carried was ever executed against
the aliasing it describes. Each now binds one buffer per declared resource and checks
every buffer against its snapshot, so a write through a read pointer fails too
(`alias.harness.unaliased` 75 → 0). The node harness also computed `A + B` whatever
the claim's operation: its only witness had ever been `vector_add`, so a correct SUB
or MUL kernel failed it and nothing noticed. The execution corpus rotates the
operation across the partitions (`alias.exec.failed` 9 → 0).
**Port note:** in C the watchdog is a separate process; in-process signals
are swallowable by longjmp-style recovery just as exceptions are.

### L10 — Every surface declares its rejection contract
Each decoder names the exact error type/code with which it rejects
malformed input, and only that counts as rejection; an undeclared surface
has an empty graceful set, so a new decoder must state its contract rather
than inherit one. S1-C instance (2026-09-12): the ExecutionPlanV1 decoder
declares its contract on both rails before its first reader exists --
`AbiError` on the oracle, and on the C rail the named codes `BCIR_ERR_PLAN`
(a plan law), `BCIR_ERR_LANE` / `BCIR_ERR_WIDTH` (the range gate),
`BCIR_ERR_PROVENANCE` (a duplicated claim, a pack that is not the plan's
lowering), `BCIR_ERR_GENERATION`, `BCIR_ERR_STALE`, `BCIR_ERR_OVERFLOW`,
`BCIR_ERR_TRAILING`, `BCIR_ERR_RESERVED`, `BCIR_ERR_VERSION` -- and the stale
witnesses assert the code (`vector=BCIR_ERR_STALE`, `pack=BCIR_ERR_STALE`),
never merely a nonzero exit. A skipped rail needs an owner: the job that installed
the tool passes `--require-<rail>`, making absence a failure exactly where
absence is unexpected.
Witnesses: `test_decoder_seed_rejection_is_a_finding`,
`test_implementation_errors_are_never_graceful`,
`test_unseeded_c_fuzzing_is_recorded_as_unavailable`.
Post-campaign instance: `test_ci_owns_the_advisory_rail` (exactly one job
installs pip-audit, pinned, and that job passes `--require-advisory`; the
audit asserts the inventory only everywhere else).
Installed-environment audit instance: `test_ci_owns_the_installed_audit` (the
hosted model jobs, whose torch wheels come from an index that is not PyPI,
install the engine pinned into a scratch venv of their own, hand it to the
rail as `PIP_AUDIT`, and pass `--installed` with the three names the audit
must find; `test_ci_owns_the_advisory_rail` now pins that every job installing
the engine is a job that requires it, and only those).
S0-G instance (2026-09-05): the LLVM kernel's self-check harness called the
kernel only at the claim's own count -- a multiple of the vector width by
construction -- so the vector loop that stepped to `n` itself never met the
runtime `n` it was wrong for, and every lowering test was green over a
miscompile. The harness now drives every kernel with `count + 7`, a
sub-width count and zero behind canaries, and the parent's kernel fails it
(`FAIL n=1031: wrote past n at 1031`); R12 holds the contract in the text
(`test_missing_tail_contract_is_R12`, `test_harness_drives_the_tail_contract`).
A witness exercises the input the law is about, not the one that flatters it.
**Port note:** the C header's error enum IS the contract; the fuzz harness
whitelists those values and nothing else.

### L11 — A witness must hit the law it exists to test, on every rail
`rejected == true` is not parity: a witness that drifts into syntax rot or
a broader check keeps the differential green while its target law
regresses. Each rejecting witness declares its expected law per rail
(Python law, text reason, compiled diagnostic marker), and diagnostics are
captured head-biased so the marker survives note floods. The assertion
itself is under the same discipline: a witness that checks for a *substring*
of what should have been removed still passes on output where the law is
violated — it must pin the whole shape.
Witnesses: `test_python_witness_paired_to_its_intended_law`,
`test_witness_rejected_for_the_wrong_law_is_a_disagreement`,
`test_compiled_diagnostic_marker_survives_long_notes`,
`test_dependency_declarations_are_redacted_in_reports` (asserts the
redacted requirement exactly, not that a host substring is present).
S0-C instance (2026-09-05): every case of the structural corpus declares the
law family and the diagnostic each rail must produce; a refusal under another
law or for another reason is a finding (`structural_corpus.findings`), and the
law-rail projection pins one `expected-error` per expected diagnostic, so a
case that trips two laws (the MAP device-register write: R3 and R5) declares
both rather than passing on either.
Review instances (#762, 2026-09-05): three M5 descriptor rules had a twin on
one rail only -- the tokenless grammar and the duplicate record NAME (refused
by the oracle's constructors, admitted by the op verifiers, which see symbols
and not names) and the field end overflow (refused by `BinaryFieldOp`,
admitted by the oracle) -- and none had a corpus case, so the differential
could not see them. Each has both twins and its case now
(`m5.grammar.no_tokens`, `m5.format.duplicate_record_name`,
`m5.field.end_overflow`): a construct absent from the corpus is untested,
however many tests run over it.
S4-A instances (2026-09-24): the native planner computes in 128 bits, and every
operation was observable except one. A mutant that drops the carry out of the low
word (`r.hi = a.hi + b.hi`) passed the whole parity corpus, including the wide-path
fixture built to carry a losing path heavier than 2**64. That fixture's large
terms come from multiplication, and the multiply's high word was correct.
`carry_case` makes the carry the only route to the verdict: each term fits a u64,
and only their sum passes 2**63 - 1, so the planner must refuse it. The mutant is
a committed step of `tools/c/check_runtime.sh`, and the step requires the grader to
exit 1. The planner fault table's first sweep missed three faults, and each miss
was a witness that could not see its law:
- A CSE fault that stops bumping an operand's version is visible only when an
  operand is rewritten twice before a duplicate reads it. No corpus module did
  that. The CSE coverage module now does (claims 520-523).
- A dropped base-cost compare in R9's admissibility was masked. With Θ in scope,
  R9 re-derives each step's cost, and that alone refuses a forged base, so the
  witness never reached the law it was named for. R9 is now graded without Θ as
  well, where the offer is the only guard of a realization's base.
- The variant for `an undeclared resource carries a domain or addressing model`
  undeclared the seed's HBM resource, which is also a claim's primary resource. On
  the clean tree its law fired first. With that law removed, the next one (`an
  undeclared primary resource`) refused the record with the same status. The
  variant now undeclares a resource that one claim only writes, so no other law
  reads its declaration. Reaching the law is not enough: a malformed witness must
  break that law and no other, and only a sweep that removes the law can show it.
  `test_every_law_has_a_malformed_witness` covers the half a clean tree can show:
  every `_refuse` message in the BKPI decoder and `check_input` must be reached by
  some variant. When it was written, two laws had none: this one, and `the claims
  reference more operands than the record carries`.
S4-B instances (2026-09-24): the delta fault table's first sweep missed four of 32
defects. Three were witnesses that could not reach their law:
- The pack's stale flag (a refused pack leaves the state behind its plan) is only
  observable if something the refused delta changed survives the repair. The repair
  restored everything, so a state that ignored the refusal re-derived the same
  bytes. The refused delta now carries an emittable edit that must survive it.
- Two verdict paths (a step whose claim's offer moved, and the next step's cost)
  are reachable only when a step object is unchanged while its inputs moved. An
  honest planner never does that, and the rotating forgeries rarely did it on a
  module whose cones were wide. The stale plan is now forged on every cone round.
- The stale pack and the generation edit sat on rotations of lengths 8 and 10.
  Since x ≡ 7 (mod 8) and x ≡ 2 (mod 10) has no solution, the pair was never
  scheduled. The plan and pack forgeries now rotate on coprime lengths.
The fourth miss was not a witness; it is recorded under L22.
S5-A instances (2026-09-25): three gates that could not fire where they had to.
- The baseline harness graded a row by its fractional change from the baseline, and
  returned 0.0 for a zero baseline. A guard row held at zero -- a count that must stay
  zero, like `alias.llvm.false_noalias` -- therefore graded NO-CHANGE at any value it
  climbed to. A move off zero now counts as the whole of it, and a zero baseline is
  admitted only on an `exact`, lower-is-better row whose bound is zero. Witness:
  `test_a_guard_row_held_at_zero_can_still_regress`.
- The rows LLVM itself judges need clang, llvm-link and opt, and without them they are
  NOT-MEASURED. In the two CI jobs that install LLVM for the suite, NOT-MEASURED would
  silently remove the only judge that shares no code with the emitters, so those jobs
  set `BCIR_REQUIRE_LLVM=1` and the test fails instead; `check_alias.py
  --require-llvm` is the gate's spelling, and the fault table runs with it.
- R12's forgery row first counted a forgery as caught when R12 said anything new.
  A law that called a false fact "dropped" -- or reported a forged scope as a
  malformed TBAA tag -- passed. Each forgery now names the finding it must produce
  (`alias_fixtures.FORGERY_FINDS`); the family's name where the parent's own R12
  already had that family, so the parent is credited where it fired.
S5-B instance (2026-09-25): the first sweep of `tools/testing/faults/escape.json`
caught 18 of 19. A fault that dropped static locals from the footprints fired only
the parity row, not the witness row it names. No two generated functions touched one
static, so no pair had two orders that only the static told apart. Each generated
unit now ends with two exported functions that differ only through a static local of
a helper both call. The text is fixed and follows the random functions, so the truths
are unchanged. Witness:
`test_the_witness_tells_apart_two_orders_only_a_shared_static_separates`.
CF-VOL instance (2026-09-25): the volatile gate's first run over the repaired twin
reported 362 forms as emit and behaviour mismatches -- every twin form it compared --
while the same forms, probed one by one, were right. The judges build a unit's original
and emitted C into one translation unit, and the twin's driver makes `--emit-c`
self-contained by including `bcir_quarantine.h` whenever an access is masked; the judges
inline that ABI, so the include failed, and a judge that cannot build fails closed on
every entry of its unit. The rows measured the judges' own translation unit, on one rail.
`volatile_fixtures.twin` now drops the driver's include, as the oracle's emit (which has
none) was always judged. Witness: the rows at 0 over the masked `aptr` forms.
CF-IDX instance (2026-09-25): the G10 forms held `X[0][i]` on an array of pointers and on a
pointer to pointers, in every storage place, and both rails' effect and escape reports agreed
on all of them -- while both rails lowered the chain as a two-dimensional index into the
table, reading a pointer as a number. The forms are compared, never run, and a differential
between two rails that share a misreading agrees: parity is a witness for divergence, not for
a lowering. The volatile gate's behaviour harness runs the same shape (the `aptr`, `aptr1` and
`aparam` forms) and counted 134 mismatches on the parent. Faults: `Oracle index: a subscript
chain is flattened ...` and `Twin index: a subscript chain is flattened ...`.
S5-C instances (2026-09-26):
- A law variant must break only its own law. The tolerance variant (a reader's tolerance set to
  0) was also refused by the accuracy certificate, which digests the readers' tolerances, so a
  fault disabling the tolerance law went NOT CAUGHT. The variant now re-derives its certificate
  for the intolerant reader. The parent refused every variant, but by R9 or R13, never by the law
  the variant breaks: its R9 also refused the legal plans. A refusal is a witness only for the law
  that issued it, so `movement.laws.misattributed` counts the others.
- On every rail: the v3 wire laws applied on the Python codec only when the decoded plan "needed"
  v3. So a v3 buffer whose binding and tails were all zero was read by Python as the v2 plan it
  re-encodes to, while the C twin refused it. The malformed variants now run through both
  decoders (`plan_fixtures.v3_variants`, `movement.parity.mismatch`), and the wire version decides
  which laws apply.
CF-ATOMIC and CF-PASTE instances (2026-09-29):
- A single-threaded differential cannot see atomicity. The parent's byte-copy emit of an `_Atomic`
  access returned every value the original did, so the behaviour harness passed it; and the digest
  did not read an access's order, so two sources differing only in `_Atomic` digested alike and
  parity passed too. What fails on a lost update is the emit's spelling of each access (an exact
  count of `_Atomic` lvalues per function) and a concurrent witness: `acc_bump` from four threads,
  which lost 52 to 65% of the updates on the parent and loses none now. The digest now names the
  order (`c.load!atomic`), and a test holds six pairs differing only in `_Atomic` to different
  digests. Faults: `the digest canon forgets !atomic` (both rails), `an atomic lvalue spelled
  plain` (each emit).
- Parity is a witness for divergence, not for a lowering: both preprocessors re-spelled `a + ++g` as
  `a+++g`, so both rails lowered `(a++) + g`, digest-equal. The witnesses that hit the law are the
  reference differentials (clang and gcc token lists) over a fixture that holds the construct
  (`cfront_pp_avoidpaste.c`) and a generated property: the joined text re-lexes to its tokens. The
  oracle's tokenizer does not model comments, so the property alone passes a join that opens one
  (`y/*p`); the twin's byte-identical text caught that fault, and `cfront_paste.c`, lowered, does.
CF-SIZEOF and CF-DECAY instances (2026-09-29):
- The structural digest reads a claim's operation, operands, immediates and domain, never a temp's
  type. So two rails that give a value the same wrong type agree: of 28 forms that use an array as a
  value, 20 digested equal on the parent while both rails typed `la + 1` or `p - q` a 32-bit integer and
  their emits failed to compile or computed another value. Parity is a witness for divergence only;
  the witnesses that hit the typing law run each emit against the original
  (`test_an_array_value_decays_to_its_address_on_both_rails`, `cfront_decay.c`) and hold a member
  array's value apart from its first element in the digest
  (`test_a_decayed_member_array_digests_apart_from_its_element`). Faults: `oracle: an array operand of +
  is an integer`, `twin: p - q is an unsigned 32-bit`.
- A refusal is a witness only for the reason it states. The sizeof refusal test passed on the parent
  oracle's `use of undeclared identifier` for a function designator and on a parse error for a
  forward-declared struct, so the fault removing the function-designator check went NOT CAUGHT: its VLA
  path looked the name up first, and the check was unreachable. Each refusal now asserts its own reason
  on each rail (`_SIZEOF_REFUSED`). Faults: `oracle: a function designator is looked up as an object`,
  `oracle: the VLA fast path looks a function designator up as an object`.
CF-GAPS instances (2026-09-29):
- Parity is a witness for divergence, not for a lowering, once more: both rails kept only a leading
  `static`, so `volatile static uint32_t n` and `const extern uint32_t g` lowered to the same claim graph
  on both, and both emits read an uninitialized local. The digest does not read an object's storage
  duration. The witness that hits the law runs each function repeatedly in lockstep with its emit
  (`test_storage_classes_in_any_position_run_as_the_original_on_both_rails`, three rounds), where a
  local in place of a static diverges. Faults: `O12 only a leading static honored`, `T9 only a leading
  static honored`.
- A differential over state must fix the state and the order, or it measures the harness. A probe that
  ran the original and then its emit against one set of globals reported every non-idempotent update
  (`g[i][j] += 7`) as a mismatch by construction. The fixture's first entry summed calls that write the
  globals the next call reads, an order C leaves unspecified, so GCC and Clang disagreed on the original
  itself -- and the differential excluded the fixture as `xcc-divergent`, silently. The driver now resets
  every global before each call, and the entry sequences its calls in statements.
- An exclusion must be decided by the property it names, never by a neighbor's refusal. The round-trip
  gate classified an emit that names a struct only the original defines as "not re-parseable" because the
  parser refused a pointer to an undefined struct. When CF-SELFREF made that pointer legal, three
  fixtures' emits re-parsed, and the gate reported drift in a volatile-load asymmetry it had never
  examined. It now names the undefined tags itself (`_reparse`), and its included set is the parent's.
- The digest reads a claim's operands, never how an emit spells them, so the same claim can be spelled
  wrong two ways at once. An array stored into a pointer member is one claim graph on both rails, and
  the oracle's emit copied the array's first bytes into the pointer (`memcpy(&h.p, &arr, 8)`: a wild
  pointer, read back as one) while the twin's did not compile (`uint64_t _v = arr`); `T *p = 0;` was
  digest-equal on both and neither emit compiled (`int t = 0u; p = t;`). The witnesses build and run each
  emit against the original (`test_arrays_stored_into_pointer_slots_decay_on_both_rails`,
  `test_null_pointer_constants_run_as_the_original_on_both_rails`). Faults: `O19 an array stored through
  memcpy copies its bytes`, `T19`/`T20` (the twin's two store paths), and one per site that takes a null
  pointer constant, `O20`-`O22`, `T21`-`T25`.
CF-GAPS follow-up instances (2026-09-30):
- A digest witnesses what its canon reads, and the canon read no static's value. The oracle declared
  `static int64_t n = -5;` with `-5u`; the twin folded `~0u` into a `uint64_t` untyped, gave a second
  scope's same-name static the first's value, and dropped a static pointer's `static`: each
  digest-equal on both rails. The canon now carries one `static NAME = INIT` line per static with a
  nonzero image, and two witnesses hit it: repeated calls in lockstep with each emit
  (`test_static_tables_run_as_the_original_on_both_rails`), and two tables one value apart digesting
  apart on both rails (`test_static_table_image_is_in_the_canon_not_the_body_on_both_rails`). Faults:
  `SO2`/`ST3` (a canon drops the image), `SO1b`/`ST1b` (an image loses its leaves).
- A fold landed on one rail is a split on accepted input. The byte-offset volatile fold first landed on
  the oracle alone, so a source that writes the emit's own spelling,
  `*(volatile T *)((char *)p + K)`, lowered to one claim on the oracle and five on the twin -- a form
  no fixture held and no generator produces. It folds on both rails now, and the witness digests the
  folding forms and the near misses alike on both
  (`test_a_volatile_access_at_a_literal_byte_offset_folds_alike_on_both_rails`). Faults: `O28`,
  `T40`-`T42`.
CF-TERNARY instance (2026-09-30): the twin decides an operand's purity once, by a speculative
lowering memoized by the operand's first token. A memo that answered every lookup with its first
entry is invisible to a fixture whose functions' conditionals are all pure or all guarded, and every
function first written for `cfront_condeval.c` was one or the other. `ce_mixed` puts a pure and a
guarded conditional in one function, in both orders, so a stale answer computes a division eagerly
or branches where the oracle selects. Fault: `TT6`.
CF-NULLARG instance (2026-09-30): a null pointer constant argument takes its parameter's type, and
the twin parses in one pass, so it types calls once the unit is parsed. A fixture whose callees are all
defined before their callers passes a twin that types from earlier definitions alone, and so would
not witness that pass. `cfront_nullarg_link.c` calls callees defined after the call, prototyped
only, and variadic. Faults: `TN1`-`TN3`, `ON3`, `ON4`.
Transport replay instance (2026-09-30): the envelope log's first fault sweep caught 5 of 7. The
two defects it missed, an unchecked digest and hex read by the host parser, were masked by other
laws: every tamper case also changed the event count or the report, so a replay that skipped the
digest or the grammar still refused each case, for another reason. Each case now isolates one law. A
resealed log (`_reseal` recomputes the count and the digest after the tamper) reaches the grammar
and report laws alone, and a forged record the intake decides exactly as the original reaches only
the digest. Faults: `replay.json`, 7 of 7.
CF-RTFP instance (2026-10-01): a witness that compares claim graphs cannot see a defect that leaves
them as they are. An `_Atomic` cast that kept its qualifier (`O54` as first written) declared the
emit's temp `_Atomic` and changed no claim, so the test comparing the cast's graph with the plain
cast's passed with it in place; and both rails' emits stored a function pointer through a generic
`void (**)(void)` slot and read it back as the member's type -- digest-equal, undefined (C11 6.5p7),
and turned by GCC at -O2 into a call through a null pointer. The witness for an emit is the emit run
against the original, under each compiler and at the optimization level a user builds with: holding
every probe's emit to the original under Clang and GCC found the slot store, the pointer compound
literal and Clang's rejection of the `_Atomic` cast, none of which a digest records. Witnesses:
`_RTFP_LOWERED` in `test_function_pointer_types_refused_and_lowered_alike_on_both_rails`, each emit run
at -O2 under both compilers; `test_an_atomic_aggregate_cast_or_literal_is_refused_on_both_rails`.
Faults (`cfront-roundtrip.json`): `O54`, `O58`, `O59`, `T77`, `T78`.
CF-UNARY instance (2026-10-01): two rails that agree are a witness that they agree, not that either
reads C. Both parsers dropped a unary `+`, so `sizeof(+c)` of a `char` was 1 and `_Generic(+h, int:
...)` chose by `h`'s own type on each rail, digest-equal -- and the twin's byte-offset reader skipped a
`+` *because* the oracle's parser dropped it, so the parity gate certified the misreading on both. The
oracle's emit named a global that only a condition, a `switch` or an early `return` read as its raw rid
temp, which nothing declared; the digest hashes claims, not names, so no parity row saw that either.
Each was found by running the emit against the original: on the parent, both emits of `uo_plus` and
`uo_parts` return values the original does not, and the oracle's `uo_gconds` does not build. A rule
the two rails share is held to C itself, by the compilers, not by each other.
Witnesses: `cfront_unaryops.c` in
`test_unary_operators_controlling_expressions_and_void_values_run_as_the_original`; `_CARD5_LOWERED`'s
`+`, part, bit-field and control-only units in
`test_void_values_struct_conditions_and_unary_operands_refused_and_lowered_alike`. Faults
(`cfront-unary.json`): `UO1`, `UO17`-`UO21`, `UO29`, `UO30`, `UT22`.
CF-LINKEMIT instance (2026-10-01): a witness that supplies what the artifact lacks tests itself. The
check that the oracle's linkable emit defines each global with the original's bytes built the emit after
the source's own struct definitions, which the emit did not carry, so an artifact that named every struct
undefined passed it; and a second test pinned the emit's refusal of `const char *tab[] = {"a"}` as the
expected outcome. The emit is held now as a user meets it: built alone, then built with another unit's
`extern` declarations of what it defines after it -- a global defined without its `const` is another
type (C11 6.2.7p2) -- then linked with a driver and run against the original, under Clang and GCC. Of the
236 fixtures' linkable emits, 94 had built alone; 218 do. The second step found one more definition of
another type, an `enum` global defined as `int`, which is recorded rather than fixed here.
Witnesses: `test_linkable_emit_defines_what_the_source_defines`,
`test_file_scope_fixture_linkable_emit_builds_alone_and_runs_as_the_original`, and the globals' bytes
check of `test_file_scope_initializers_and_thread_storage_run_as_the_original_on_both_rails`, now given
nothing of the source. Faults (`cfront-filescope.json`): `FS7`-`FS14`.
CF-ENUMOBJ instance (2026-10-02): a rule that differs by target needs a witness on each target, the ones
nothing here can run included. Both rails typed every enum object `int`, digest-equal -- the shared
misreading of the CF-UNARY instance -- where GCC and Clang make an enumeration with no negative enumerator
`unsigned int` on System V and the MSVC ABI keeps `int`. Running the emit against the original holds the
System V rule on this x86-64 Linux host; it cannot hold the MSVC one. So each unit of
`_ENUMOBJ_TARGET_UNITS` is lowered by both rails for each target and compiled beside the original by Clang
for that target, to IR at `-O1`, and the two functions' folded constants compared: the target's rule
witnessed by the compiler that defines it, without running it. A fault on one rail's MSVC table breaks
parity on that target, but the same misreading on both rails -- EO8 and ET8 injected together -- passes
every other test, parity included; only this witness fires. On the parent, 36 of the 64
rail-target-unit triples folded otherwise. Witnesses: `test_enum_objects_fold_as_clang_folds_them_on_each_target`,
`test_enum_objects_take_their_compatible_type_on_both_rails`. Faults (`cfront-enumobj.json`): `EO2`, `EO8`,
`ET2`, `ET8`.

CF-PPARITH instance (2026-10-02): where the language leaves a reading to the implementation, the witness is the
implementation, per target -- and two implementations can part. Both preprocessors evaluated `#if` in a signed host
integer, so `#if -1 > 0u` took `#else` on both rails, digest-equal; parity, comparing the rails, saw nothing. The
witness keeps the branch `clang -target T -E` keeps for each of the four targets, so the AArch64 reading of a
character constant (a `uintmax_t`, plain `char` being unsigned) is held without an AArch64 host, and GCC judges the
host's two `char`s. On one form the two compilers part -- GCC reads a multi-character constant as a signed `int`
whatever `char` is -- and the test names it and asks only the compiler both rails follow. Witnesses:
`test_if_expressions_take_the_branch_clang_takes_on_each_target`,
`test_if_branches_lowered_by_both_rails_run_as_the_original`. Faults (`cfront-pparith.json`): `PO4`, `PO6`, `PO20`,
`PT4`, `PT5`, `PT18`.
**Port note:** this is BCIR's oracle/law/twin differential method itself;
the pairing discipline applies to every future rail unchanged.

### L12 — Platform divergence is a defect or a declared boundary
The same condition handled differently across platforms (case-literal
globs on Linux vs case-folding hosts, sessionless Windows, SIGALRM) is
either fixed to parity or declared a boundary in the tool's own docstring —
never left implicit. Declared boundaries are honored in review instead of
re-litigated.
Witnesses: `test_uppercase_python_suffix_is_audited`,
`test_reviewer_put_down_kills_the_tree_on_windows`,
`test_staged_symlink_inputs_are_refused_not_dereferenced` (the dependency
rail's BOTH audited inputs, two rounds after the scan and boundary rails),
`test_staged_inventory_decodes_strictly` (a lenient decode on one path and
a strict one on its sibling is the gate disagreeing with itself),
`test_staged_symlinks_are_recorded_not_parsed` (the index path and the
worktree path of one gate are two paths, and must agree),
`test_staged_symlinks_are_not_classified_by_suffix` (the same divergence
on the second rail, one round later).
CI-ARM instance (2026-10-01): a witness that runs undefined behaviour has no
verdict of its own -- the platform supplies one. `cfront_unaryops.c`'s
`uo_parts` converted a negative `double` to `uint32_t` (C11 6.3.1.4p1), which
x86-64 wraps and AArch64 saturates, so its emits ran as the original on every
x86-64 job and not on the native AArch64 one. A UBSan sweep of the tests that
run an emit against the original found five more such witnesses that no
platform here exposed; each is now defined. Witnesses:
`test_unary_operators_controlling_expressions_and_void_values_run_as_the_original`
and `test_elements_that_are_pointers_run_as_the_original`, on the native
AArch64 job.
CF-CHARELEM instance (2026-10-01): a divergence a compiler flag selects is
witnessed on every host. A plain `char` is signed on x86-64 and unsigned on
AArch64 Linux; the twin declared a `char` element's temp `int8_t`, which agreed
with the original on every x86-64 job and would not where `char` is unsigned.
The fixture's emits now run against the original under `-funsigned-char` as
well, which gives an x86-64 host AArch64's `char` -- a flag of the compiler,
not an emulation of the target -- and the twin spells the element `char`.
Witnesses: `test_file_scope_objects_run_as_the_original_with_either_char`.
Faults (`cfront-filescope.json`): `FS18`, `FS19`.
CF-UBGATE instance (2026-10-02): the definedness of a witness is a gate, not a
sweep someone remembers to run -- and a gate placed where every witness is
built, not at the harness paths someone knows. CI-ARM's sweep patched
`_build_run_c` and `host_link_args` and found five older fixtures whose
originals overflow `int`; `tools/testing/ubsan_witnesses.py` instead puts a
compiler shim first on `PATH`, so every program a cfront test links from
sources outside the runtime is built once more under UBSan and run first,
whichever harness built it. Its first run found seven more the sweep's paths
never reached: three units of `compile_unit(check_clang=True)` and the
integer-promotion test's driver overflowing a signed type, two fixtures
shifting a negative `long` left under their tests' drivers, and the
differential's own fairness fingerprint converting an overflowing complex part
to `int64_t` -- a defect of the harness, not of any fixture. Each is defined now, each
keeping what it tests; a report fails the `cfront-ubsan` CI job, which
installs the runtime and so passes `--require-ubsan` (L2: there an absent
runtime fails instead of skipping). Witnesses:
`test_the_gate_fires_on_a_witness_whose_original_runs_undefined_behaviour`,
`test_a_shimmed_witness_fails_on_undefined_behaviour_and_runs_a_defined_one_unchanged`,
`test_the_ci_job_that_installs_the_runtime_requires_it`.
Faults (`cfront-ubgate.json`): `UB1`-`UB5`, each fixture made undefined again;
(`cfront-ubtests.json`): `UB6`-`UB13`, each of the seven again;
(`ubsan-witnesses.json`): `UW1`-`UW22`, the gate's own -- `UW17` GCC's
sanitized twin built at `-O1`, where GCC, comparing an original with an emit
that overflows alike, folds the comparison and deletes both checks: the gate's
own fault sweep found six of the thirteen faults running clean under GCC's
runtime so. GCC's check is a pure function of its operands, deleted with any
value nothing reads; Clang's is a call no optimizer deletes. So Clang's UBSan
is the gate's instrument, at `-O2` (`UW19`, `UW20`, `UW22`), and GCC's builds
unoptimized only what Clang cannot (`UW17`, `UW21`) -- an instrument an
optimizer can fold away is no instrument (L9).
MAKE-GATE-TREES instance (2026-10-19): one gate's two paths are its run and its copy. The make
gate's change step copies the tracked tree, and a target that reads a tree whole is tagged from
every file on disk under it, so an untracked file there made the copy disagree with the run it
copies: over a working tree whose new records were not yet added, the train task re-ran in the
copy, where its corpus law could not ask git for an index, and the gate failed eleven minutes in.
It already refused an untracked read by name before any run; it now refuses an untracked file
under a read tree the same way (`untracked_tree_files`, over the walk the tags hash). Witness:
`test_the_gate_names_an_untracked_file_under_a_tree_a_target_reads`; faults `make-gate.json`
MG1-MG5.
**Port note:** substitute endianness, ABI, and libc variance for the same
discipline.

### L13 — A gate honors the configuration surface of the tool it wraps
If the wrapped tool reads `CLANG`, `BCIR_OPT`, or a preset's build
directory, the gate's preflight resolves the same configuration — a
preflight stricter than its tool reports available rails as unavailable
and fails `--require` runs that would have passed.
Witnesses: `test_configured_clang_is_honored`,
`test_debug_preset_build_is_discovered`,
`test_configured_bcir_opt_command_name_is_resolved` (a configured value
may be a PATH or a command NAME; the wrapper accepts both).
Post-campaign instance: `test_configured_advisory_engine_is_honored`
(`PIP_AUDIT` names the engine as `CLANG` and `BCIR_OPT` name theirs, a path
or a command name through the same resolution the default takes; a
configured engine that does not resolve is reported, never replaced by
PATH's).
**Port note:** identical everywhere.

### L14 — One predicate per repeated defect
The same defect fixed N times locally is how there come to be N defects;
the drain/put-down/redaction/fingerprint predicates are shared modules
(`tools/security/proc_bounds.py`) precisely because their gaps recurred
per-copy until they were unified. A scope rollback is an audit of every
fix layered on the stripped code, never a bare revert.
A shared predicate must also be TOTAL: one carrying an unstated
precondition (`redacted_path` returned `<redacted-path>` for any path with
no matching component, correct only because its single caller tested the
path first) is a defect held in reserve for the second caller.
Witnesses: the shared modules and their tests, e.g.
`test_bounded_runner_expires_and_caps`,
`test_boundary_audit_paths_are_redacted` (the scan rail had redacted
secret-bearing path components for sixteen rounds; the boundary rail
printed them to the CI log until it imported the same predicate).
S0-A instances (2026-09-04): the planner's DAG edge weight and R9's re-derived
step cost are one function (`realize.edge_cost`, wrapped by `step_cost`). The
first scoped R9 re-derived from `candidates_for` while the planner priced from
`fused_candidates`, and rejected 3,840 of the planner's own 4,096 steps until
the two shared the offer as well as the price. On the C rail
`bcir_plan_base_cost` moved into `bcir_plan.h` as a header inline so
`bcir_plan.c` and `bcir_verify.c` compute one base cost without every build
that links the verifier needing a new object.
S0-B instance (2026-09-04): the scope of an MLIR pass is ONE predicate
(`BCIRPassSupport.h` `forEachScope` / `walkScope`), shared by `-bcir-verify`,
`-bcir-select-realization`, `-bcir-rcsp` and the GEM batch/schedule/lower passes -- the
finding was the same root-global walk landed in each of them separately.
S0-C instances (2026-09-05): the isolated-domain rule, the triple -> pointer-width
table and the canonical phase order are each ONE predicate with a declared mirror
(`model.ISOLATED_DOMAINS` / `isIsolatedDomain`; `kbcir.cost.pointer_width` /
`pointerWidthOfTriple`; `model.topological_phase_ids` / `canonicalPhaseOrder`),
and the corpus checks that the mirrors agree -- five phase orders and two
isolated-domain rules were in use before.
S0-D instance (2026-09-05): the two cross-rail content hashes are ONE definition each
with a declared mirror (`provenance.hash_target` / `hashTargetFromIR`, `hash_module` /
`hashModuleFromIR`) and were widened on both rails in one commit -- the memory
hierarchy via two dialect attributes with a pinned default, the declared claim order by
dropping a sort on both sides -- with `test_hash_parity.py` driving the law rail over
emitted modules and their real manifests. A hash widened on one rail is a content
address the rails disagree about, which is worse than the gap it closes.
Review instances (#761/#762, 2026-09-05): S0-A's R9 re-derivation had landed on
the oracle and the C rail and not on the law rail, so `bcir-optimize`'s trailing
checkpoint accepted any `kbcir.plan_width` / `plan_cost` / `plan_score` the plan
pass -- or a forger -- wrote: the dominant defect shape once more, a mechanism
on two rails out of three. `-bcir-verify` re-derives the emitted plan through the
planner's own `cm::` functions (`verify_plan_annotations.mlir`: the emitted plan
accepted, four corruptions refused). The ROP frontend's pre-scan registered every
rid and not its domain, so a forward-declared MMIO register derived RAM -- a
shared predicate with an unstated precondition (declaration before use) that its
second caller violated (`test_rop_forward_declared_resource_keeps_its_declared_domain`).
And the pointer-width mirror is compared entry for entry out of both sources
(`test_the_pointer_width_tables_are_one_table_on_both_rails`), not on the
handful of triples the corpus happens to use: `arm64_32` was 64 on both.
S0-E instance (2026-09-05): R11 per resource is ONE predicate declared once
(`BCIR_STREAMPACK_ABI.md` §v4: vector present -> every entry matches the live
registry and every declared resource has an entry; vector absent -> stale against
any registry that declares resources) and mirrored on all three rails in one PR
(`verify_pack::_verify_generation_vector`, `bcir_sp_check_generation_vector`,
`BCIRVerifyPass.cpp`'s R11 walk over the `generations` triples), with the vector's
well-formedness (ascending RIDs, header maxima) shared by the encoder and the
decoder (`_validate_generation_vector`, `bcir_sp_verify_semantic`, and
`GEMStreamPackOp::verify`) and the ASN.1 projection carrying the same record. The
legacy maxima API was kept, not re-implemented, so the two R11 forms cannot drift.
S0-F instance (2026-09-05): the native rig's tenancy verdict is ONE predicate with a
declared Python twin (`attest()` in `bcir_microbench.c` / `microbench.host_attestation`),
and the test holds the rig to the twin field by field. The first test read fewer
signals than the rig (no DMI, no cgroup markers) and the GitHub aarch64 runner -- a
DMI-attested VM that also exposes a PMU -- called the rig wrong for saying
"virtualized": a mirror that checks a subset is a second rule, and it disagrees on
exactly the host that matters.
S1-A instances (2026-09-05): the scheduling hazard is ONE predicate
(`concurrency.hazard_conflict` / `hazard_predecessors`, mirrored by
`BCIRSchedule.h::hazardConflict` / `hazardPredecessors`) -- the bundle
reorderer's fence-aware `_conflict` now delegates to it, and the two schedulers
and both pricers build their DAGs from it, where before the tail split preceded
a data-only DAG over the main claims and the fence lived in the bundle rail
alone. The placement is ONE artifact (`gem.schedule.schedule_plan` /
`BCIRSchedule.h`): `price_scheduled`, `schedule_eft`, `execute_tokens`,
`optimize_scheduled` and the four law-rail passes read the same placement, so
the objective cannot denote a schedule the executor never runs -- the finding
was the same defect on both rails, a pricer and a scheduler that agreed on
nothing but the serial bound. The CSE identity and eligibility are ONE pair of
predicates with declared mirrors (`realize.cse_identity` / `cse_eligible` and
`cm::cseIdentity` / `cseEligible`), and the categorical exclusion precedes the
identity comparison on both rails; the oracle additionally refuses the fields
the IR does not carry (`imm`, `tolerance_ulp`, `quantized_bits`) rather than
credit a duplicate the law rail could not refuse.
S1-B instance (2026-09-12): the R13 canonical item sequence of a module is ONE
walk (`provenance.canonical_stream`) that `hash_module` chains and a
`ModuleIdentity` is validated against, where before the planner, the verifier and
the client each re-flattened the module to hash it -- the same sequence produced
three times, and the digest recomputed three times because no caller could prove
the module had not moved. One producer of the sequence, one memoized renderer of
its items (`_fnv_items`, exact ints and strs only, so a bool never takes an int's
memo and `hash_target` keeps rendering `scalable` as the law rail does), and one
verifier-side predicate (`digest_of`) that decides whether an identity may be
reused: by content, never by the revision counter that keys the cache.
S1-C instance (2026-09-12): the plan's wire laws are ONE predicate per rail --
`validate_plan`, applied by the encoder before publication and by the decoder
on read, and `ep_walk` in the C twin, the single bounded walk every entry point
(`bcir_ep_verify`, the four record walks, the R11 check, the plan/pack binding)
runs -- so the 39 malformed pairs are refused by the same code on every path
in, and the harness rows and the tests measure one definition of each gate
(`bcir/tests/plan_fixtures.py`) rather than two that could drift.
S1-D instance (2026-09-12): the alias law is ONE predicate in three places that
must agree -- `StaticAllocation.overlaps` / `_has_live_alias` on the planner's
rows, `validate_plan` on the plan's bytes (`lifetimes_alias` since ALIAS-SWEEP)
and `ep_lifetimes_alias` in the C twin (`ep_lifetime_aliases_before` until
ALIAS-SWEEP) -- all judged on the same half-open ticks; and the liveness interval is
computed by ONE function (`schedule_intervals`) the planner, the verifier and the
plan-bytes verifier share, so "does the schedule refine the phase order" and
"do the lifetimes cover the schedule" are the same question asked of the same
intervals.
ALIAS-SWEEP instance (2026-10-21): a faster law is a second spelling of the same
verdict, so it lands beside the first and is held to it, not swapped in for it.
The sweep (`first_alias` in the codec, `ep_sweep_first_alias` in the C twin) asks
only the pairs that can alias first -- a lifetime that starts against its two
live neighbours by (bank, offset) -- so its tick half is the sweep's order (at one
tick the ends before the starts: the half-open ticks) and only its byte half is
the predicate's. The pairwise walk stays the reference the differentials run
against -- `_pairwise_first_alias` in the codec's tests, and in the C twin
`ep_first_alias_rewalk`, its path when no scratch is lent -- on draws crowded at
exactly the boundaries a sweep's order decides: equal ticks, touching spans,
three banks.
S2-A instance (2026-09-13): the dispatch is ONE loop -- `_PhaseDispatch.run`,
of which `_dispatch` is the one-shot form -- run by `schedule_eft`,
`execute_tokens` and the placer's checkpointed replay alike, so the incremental
price cannot drift from the placement it prices; `EftPlacer.schedule()` is
`schedule_eft`'s artifact by construction and by test on every fixture, trial
and adoption.
S2-B instance (2026-09-13): the exact scheduler's eligibility -- which stream
may run a sparse, a bandwidth or a compute claim -- is `_PhaseDispatch.eligible`,
the artifact's own rule, read rather than restated, so a certificate proves a
bound over exactly the placements the executor could make.
S2-C instance (2026-09-13): the choice of solver is ONE function
(`gem.dispatch.dispatch`, a table over region kind, size, requested class and
budget) that every runner and every certificate go through, so "which rail
ran" is read from the record, never inferred from the result.
S2-D instance (2026-09-13): a region's expansion is ONE thing -- exactly the
claims it was recognized from, in declared order (the identity on the
carrier) -- so a stronger local model can never change what the planner
selects over; and the region floor prices candidates through the planner's own
edge predicate (`realize.edge_cost`'s coupling, `fused_candidates`' costs),
not a second cost model, so a floor and a score cannot disagree about what a
step costs.
S2-E instance (2026-09-13): the plan a measured entry names is ONE digest
(`measured.assignment_digest` over the planner's own steps), computed by the
producer when it measures and by the consumer when it re-derives, so stale
evidence is recognized by the predicate that filed it; the host attestation
is the S0-F rig's `host_attestation`, not a second reading of the same
files; and the workload's class is one function (`Workload.classify`) the
portfolio's table reads rather than a second rule over the same fields.
S2-D/S2-E follow-up instance (2026-09-13): a package name is owned by ONE
module. `kbcir.regions` and `kbcir.compose` both listed `Region`, and because
`_NAME_TO_MOD` is a flattening comprehension the later entry silently won:
`bcir.kbcir.Region` changed meaning with no import error, and the loser stayed
in `__all__`. Reachability tests do not catch this -- the name still resolves,
to the wrong object. The predicate is now one test over all three lazy packages
(`test_perf.test_the_export_table_has_no_duplicate_names`), so the next
collision is a failure rather than a rebinding.
S3-A instance (2026-09-23): staleness is ONE predicate (`gem.control.is_stale`,
mirrored by the C plane): the trusted loader and context-shard activation stopped
spelling `generation <= live` twice and express the witness it names. The wire
laws are one ordered predicate per rail -- the encoder and the decoder share
`validate_control`, and the ASN.1 projection re-runs it on decode instead of
restating the laws -- and the two rails name the same first violation. runtime/c
has one SHA-256 (S3-A0), linked by the BCAB reader and the control plane alike;
the registry digest hashes the generation vector's own wire bytes, so the
StreamPack and plan readers feed one walk; and the closed sets (kinds, scopes,
refusals, capabilities, the record bound) are read out of the C header by the
tests, not mirrored into a third list.
S3-B instance (2026-09-23): telemetry continuity is ONE predicate,
`telemetry.SequenceTracker` (C: `bcir_seq_observe`), which the BTLM stream
decoder and the envelope intake both express -- and the refactor is
behaviour-identical to the decoder's own copy over 20,000 random streams across
the 2**31 boundary. The intake's stale-generation law is G14's `is_stale`, not a
third spelling. The G15 rows are graded by one function behind one entry point,
`tools/c/check_ring.py`, which the C gate and the fault table both call where the
gate had carried a copy of its own. The ring's shared constants are read out of
`bcir_ring.h` by the tests, and the control slot is derived from the record ABI's
bound and held to it on both rails (a test, and a `_Static_assert` where the two
headers meet).
S3-C instance (2026-09-24): the oracle spelled a shard set's frame three times:
`frame_of`, and again inline in `split` and in `reassemble`. The grader compared
the C twin only against `split`, so the public function could drift from both the
split and `bcir_shm_frame` while no row moved (the fault table's `NOT CAUGHT`).
There is now one private `_frame`, and the grader reads the frame and the shards
through `frame_of` and `sub_pack`, the twins of the C calls the harness prints.
The same slice made the registry binding one predicate:
`bcir_ctl_pack_registry_digest` is used by `bcir_ctl_admit_pack`, by the shard
manifest's encoder and by its reassembly, where the manifest had been about to
carry a digest of its own. The Stage 3 exit flow is written once for both native
rails (`runtime/c/test_stage3.h`, the data boundary supplied through a table of
operations), not twice.

The #719 trap recurred in the same slice. `bcir/tests/test_cpp_handoff.py` kept
its own copy of the C++ seam's source list and its own copy of the gate's reject
probe. The focused runs never touched it, and the complete quick tier caught it:
two link failures against the pre-G16 API. The test now builds through
`handoff_fixtures.build_cpp_program`, the one C++ build every harness uses. It
shares one artifact minter with the gate (`seam_artifacts`), and one committed
probe (`test_orchestrator --reject`, which must also admit the clean pack, L2).
S4-A instance (2026-09-24): a fast path is where a second spelling is born. The
compact planner added three code paths: a flat offer table, an indexed DP, and a
single-candidate re-derivation for R9, which needs only the realization a step
names. Each was a natural place to write a new cost function. Instead, there is one
base cost (`_base_cost`, which `candidates_for` also uses), one enumeration
(`_offer_rows`, whose `only=` restricts it to the triples a plan names, for R9) and
one edge pair (`_edge_cost_pair`, which `edge_cost` wraps). The pre-G17 planner
survives verbatim only as `realize_reference`, which only the parity gate reads,
and that gate holds the two to identical plans. The native planner shares one
source list between the gate and the harness (`kplan_sources` /
`planner_fixtures.C_UNITS`, read out of both files by
`test_the_gate_and_the_harness_link_the_same_sources`; since BUILD-8 the gate's
list is the manifest closure BCIR Make links, which the test reads through
`bcir/tests/gate_links.py`), and one UTF-8 predicate with the runtime
(`bcir_utf8_valid`, made public for the op table).
S4-B instance (2026-09-24): an incremental mechanism is a second derivation of a
full one, which is exactly where second spellings are born. Five were avoided, and
one was found:
- the discount is one rule table (`realize._DISCOUNT[duplicate][consumes][fenced]`),
  read by `fused_offer`'s walk and by the incremental offer's indexed re-derivation;
- the relaxation is one function (`realize._relax_column`) that `optimize` and
  `IncrementalPlan` both run;
- the records are built by `streampack.step_records` and `double_buffer`, which
  `hydrate`, `hydrate_pipelined` and the delta pack all call;
- the wire contract is the encoder's own functions (`_validate_header_contract`,
  `_validate_segment`, `_validate_prefetch`, `_wire_version`, `_record_bytes`),
  factored out of `encode` byte-identically;
- the verdict is the three verifiers' own units, re-assembled in their order.
The found one: "each claim id is declared once" was spelled four times across the
rails (the offer, the plan, `apply_delta`, the verdict), and `apply_delta`'s spelling
checked only the ids a delta replaced, so it admitted a module the states refused.
One predicate, `kbcir.delta._unique_where`, now decides it on every rail. The
replacement addressing is one function as well (`_addressed`). Witness:
`test_a_module_a_delta_cannot_address_is_refused_by_every_state`, which names both
the duplicated id and an id declared once.
S5-A instance (2026-09-25): "which pointers are disjoint" was spelled four times,
and the four disagreed. The LLVM emitter wrote `noalias` per position (G9's landed
half); two C emitters wrote `restrict` on all three pointers or none (so an in-place
claim lost B's, and a claim reading one resource twice kept A's and B's); and the
hot-shape specialist wrote `restrict` on all three whatever the claim declared -- on
an in-place claim, a false assertion about the pointer it writes, which is the defect
G9's first half removed from one emitter of four. One derivation,
`lower.alias_facts.kernel_facts`, now decides the partition, the element type, the
volatility and the hazard's fence for every emitter (the LLVM kernel, the C kernel,
the gather form, the specialist, the ABI header, the Q-fixed kernel) and for R12 on
both backends. Witnesses: `alias.noalias.mismatch` over six emitters, and
`alias.backends.disagree`, which compares clang's IR for the C kernel with the LLVM
kernel's facts.
SP-ENC instance (2026-09-25): the compiled encoder decides every record twice -- a plain layout,
and the field path -- and the first plain layout spelled "no fence names" as `not
seg.fence_before`, which calls `None` empty where the field path (and the encoder before it)
refused it: two predicates for one decision, disagreeing where nobody looked. The parity row
holds both paths to one reference, the encoder before kept verbatim, over every field forged.
Witnesses: the `None` fence forgeries of `encode_fixtures`, and the fault `Plain segment: a
missing fence array reads as an empty one`.
A second SP-ENC instance, the precondition half: the array helpers `_u32_array_bytes` and
`_u64_array_bytes` walked their argument twice (checked, then packed), which is sound for exactly
the containers the plain layouts' guard admits -- a tuple or a list. That precondition lived in
the guard, not in the helpers, and the field path is their second caller: it receives precisely
what the guard rejects. An iterable that yields its items once packed under `_Writer` and raised
`struct.error` here; the string-array helper took an empty `len()` to mean no items, where
`_Writer` writes `len()` as the count and walks the array regardless. Each helper now carries the
predicate itself (`type(xs) in _SEQUENCES`; anything else is walked once, as `_Writer` walks it).
Witnesses:
`test_an_array_is_walked_once_as_the_writer_walks_it`, the generator and `_Once` forgeries of
`encode_fixtures`, and four faults in `tools/testing/faults/encode.json` that nothing else in
the corpus catches.
S5-B instances (2026-09-25): two decisions of the G10 analysis were read from how a lowering
spelled something, and the two lowerings spell it differently.
- "Is this a device access" was the claim's domain. The oracle marks `p[i]` through a
  `volatile T *` MMIO; the twin lowers it as an ordinary load. One predicate over the
  access's base resource (`escape._device`, `esc_device`) now decides it on both rails. The
  oracle's lowering always marks such a load, so the base half is unobservable through it;
  its witness re-spelled the claim. CF-VOL then moved the base rule into R3's pass on both
  rails, and the predicate now reads the domain alone (an L22 instance below; witness
  `test_a_device_access_is_read_from_the_domain_r3_gives_it`).
- "Is this variable touched in place or read through" came from the twin's resource kind,
  and the twin models a file-scope pointer's slot as a scalar. The oracle read the
  declaration. The twin now reads the declaration too (`bcir_resource.is_pointer`). Witnesses:
  `test_a_file_scope_pointer_is_read_through_not_touched_in_place`, 12 forms, and two faults,
  one where the flag is set and one where it is read.
CF-VOL instances (2026-09-25):
- "Is this storage a device region" was decided per declaration site, on each rail -- a
  pointer parameter here, a volatile struct there -- and never for a global, a member
  pointer, a cast or a temp, so whether a register access was ordered depended on where the
  program kept its handle. Both rails now ask the declared type one question
  (`CType.touches_mmio`, `ty_mmio`), and one pass (`_order_device_claims`,
  `order_device_claims`) makes every claim touching such a region device-domain and ordered.
  Faults: `... a pointer to volatile storage is not a device region` and `... R3's pass
  leaves a claim touching a device region ordinary`, one per rail.
- "Is this base the address, or does it hold the address" was spelled at six sites of the
  twin's emitter, five of them inline, and each missed a file-scope pointer's slot
  (`is_pointer`), so `*gp = v` wrote into the pointer variable. One predicate,
  `holds_pointer`, answers for all six. Witnesses: the `gptr` `dst`/`dld`/`pst` forms, and
  the fault `Twin emit: a file-scope pointer is addressed in place, not read through`.
CF-IDX instances (2026-09-25):
- "Is this an array of pointers" was `kind == SCALAR && count > 1` at two sites of the twin
  and "is this local an array" was `count > 1` at six: four declaration branches, the bounds
  class and the guard. Each missed a one-element array, which was declared as a scalar,
  subscripted unguarded and read as a value. Two predicates now answer for every site
  (`ptr_array`, `decl_array`), and both are total: a VLA and a file-scope table are arrays too.
  Faults: `Twin index: a one-element array is declared as a scalar` and `... an element of a
  one-element array of pointers is loaded as a value`.
- A subscript chain `q[j][i]`, a dereference `*q[j]` and a pointer sum `*(q[j] + i)` all load
  a pointer element and continue from it, in an expression and in a store. The twin takes that
  step in one function (`step_to_elem_ptr`), and the oracle reaches all three through
  `_lvalue(Index)`. Faults: `Twin index: a store *(q[j] + i) indexes the table, ...`,
  `Twin index: *q[j] dereferences the table's first element, ...` and `Oracle index: a
  dereference of a subscripted element *q[j] is refused`.
CF-MEMCONV instances (2026-09-25):
- "What type do these bytes land as" was answered by the stored VALUE at every byte-copy store,
  on both rails, so a float slot took an integer's bits. Both rails now ask one predicate at
  every such store (`_store_conversion`, `store_conv`). The oracle has one store site (`_write`);
  the twin creates one at twelve, so its store helpers convert and return the value they stored,
  and the parity digest over a fixture that reaches every site catches a site that skips the
  predicate. Faults, injected by hand: a predicate that keeps the value's class, on either rail.
- The twin spelled the member store three times: the helper, the statement path, and the store
  through a pointer member. The third lacked the `_Bool` flag and the bitfield unit. All three are
  now the helper. The explicit cast and the conversion share one lowering (`_cast_value`,
  `emit_cast`), so a conversion is spelled exactly as `(T)v` is.
CF-CALIGN instances (2026-09-25):
- "What is this scalar's alignment" was answered at two sites of the twin, a member's placement and
  `_Alignof`, both by the size, while the oracle answers it once (`CType.align`). The twin now asks
  one predicate at both (`scalar_align`, under `type_layout` for `sizeof` and `_Alignof`), and a
  cross-target test compares the two rails' folded layout constants on every target. Faults, injected
  by hand: the predicate aligning a complex or a `long double` to its size, and each site bypassing it.
- A type's `_Atomic` was applied by the oracle's local resolver (`_resolve_type`) and dropped by its
  member resolver (`_resolve_member_type`), as `volatile` had been before CF-VOL. Both now ask
  `_atomic_type`, which lays the type out by the ABI's promotion and refuses an aggregate; the twin
  asks `atomic_layout`. Faults: a member dropping `_Atomic`, and either rail skipping the promotion
  or ignoring the ABI's width.
- "Does a type-name start here" was one list spelled at five sites of the twin, and none admitted
  `_Atomic`, so `sizeof(_Atomic T)` was a parse error there and a fold on the oracle. The oracle
  asks two predicates (`_is_decl_start`, `_is_cast`), and so does the twin now (`starts_decl_type`,
  `starts_type_name`), with the same answer for `_Atomic`. Fault: `sizeof(_Atomic T)` not a
  type-name on the twin.
S5-C instances (2026-09-26):
- "Where does a plan's generation vector end" was answered at two sites of the C twin: the R11
  locator and the plan/pack binding. v3 moved the answer, because the binding trailer now follows
  the vector, and only the locator learned it, so the binding called every matching v3 pack stale.
  Both now ask `ep_generations_end`. Witness: the v3 C test binds every planned plan to its pack.
  Fault: `C twin: the generation vector is located at the body's end ...`.
- The malformed v3 moves and bindings are one list (`plan_fixtures.v3_variants`), read by the
  Python codec test, the C test, the C gate, the ASN.1 row and the harness row. The ASN.1
  projection asks the native predicate (`validate_plan`) in both directions instead of
  re-deriving laws; before, it asked none.
Five cfront instances (2026-09-29):
- "What is an 8-byte scalar's alignment" was answered by the size on both rails; both now ask the
  ABI table through the predicate that answers for every other scalar (`scalar_align`). "Where does
  a bitfield start" was two answers on the twin, a named one and an unnamed one, and one on the
  oracle; each rail now asks `bitfield_start`, the Itanium rule over alignment and size. Faults: each
  rail's `scalar_align` ignoring the table.
- "What order does this access carry" is one predicate on the oracle (`_access_order`), shared by the
  load, the store and the read-modify-write. The twin creates an access at 22 sites, each asking
  `mark_atomic`; a site that skips it changes the digest, since the canon reads the order.
  Fault: a member load that skips it.
- "What is `v[i]`'s element type" was answered by the base's type at the twin's four subscript
  read-modify-write sites, so through a pointer the value was typed as the pointer; they now ask
  `index_elem_ctype`. And a `_Bool` pointee was recorded on a temp pointer but not on a parameter's or
  a local's, so a typed atomic store through `_Atomic _Bool *` stored the raw byte; all three sites
  now record it. Fault: `a _Bool * parameter forgets its pointee`.
- "Does a space go between these two tokens" was one predicate on each preprocessor that knew only
  words. It is still one predicate per rail (`_pastes`, `pastes`), asked at every site that writes
  a token, and exact where the text is final: the last pass, and a gathered argument, which `#`
  keeps. Faults: thirteen, one per rule per rail, and each site guessing where it must be exact.
CF-GAPS follow-up instance (2026-09-30):
- "Copy the source before the table grows" was a step taken by hand at each twin site that makes a
  temporary from another resource: `temp_like` and `atomic_value_temp` copied it before `add_res`,
  and `tempptr` read it through a pointer into the table afterwards -- a heap use-after-free that only
  the sanitized twin saw. The three now ask one function (`res_copy`), and the rule is written into
  `docs/languages/C_MEMORY_DISCIPLINE.md`. Witness: `cfront_resgrow.c` makes a pointer temporary at
  every count across the table's first growth, and `tools/c/sanitize_cfront.sh` runs every fixture
  through the sanitized twin.
CF-TERNARY instance (2026-09-30): the twin returned the same bare placeholder temp from each of its
void-valued sites -- a void call, a cross-TU void call, `free`, the `va_*` builtins, a statement
expression ending in a statement -- so nothing downstream could tell a void value from a value: a void
conditional assigned it, a void function returned it (`return t;`), and `(void)e` cast `e` to
`uint32_t`. The sites now make it through one function (`void_temp`, which marks the resource
`is_void`), and every reader asks one predicate (`void_value`), the twin of the oracle's `_VOID_RID`.
Witnesses: `ce_void` in `cfront_condeval.c`,
`test_a_void_function_returns_a_void_expression_alike_on_both_rails`. Faults: `TV1`-`TV3`, `OV1`, `OV2`.
CF-FPTAB instance (2026-10-01): the kind of operand `*`, `[]`, `.` and `->` take was checked at some
sites and defaulted at the rest. The oracle's `_addr` path typed the pointee of anything `uint32_t`
(`base_ct.of or scalar("uint32_t")`), so `*s` of an integer read memory at `s`; the twin's statement
store, `*(NAME + e)` and subscript fast paths took any named object, and its member path read `s->x`
of a struct as `s.x`. The same invalid form lowered through one path and was refused through the
next, for a different reason on each rail. One predicate per operator decides it now, at every site
and with one reason string: `_indexable` / `names_object_ptr` for `*` and `[]` (the twin's checked
where every named subscript is parsed, `array_index_n`), `_member_agg` / `member_base_ok` for `.` and
`->`. The default was the unstated precondition: a type named where none applies.
Witnesses: `_FPTAB_REFUSED` in
`test_operands_of_call_star_subscript_and_member_are_refused_alike_on_both_rails`. Faults: `FO4`,
`FO5`, `FO15`, `FT4`, `FT5`, `FT10`, `FT16`.
CF-FPRET instance (2026-10-01): what a call's value takes after it -- `.` of a struct, `->` and `[`
of a pointer, a call through a function pointer -- was decided at one call site of the twin's four:
a direct call took `mk(x).f`, while a call through a function-pointer object, through a value and
through a member took nothing, so `m(s).a` was refused where the oracle lowered it. The member
calls' two sites each kept a copy of the result-type ladder, which typed a pointer or a function
pointer by its width alone. One predicate now takes the postfix at every site (`call_result`, by
the function type's return), and one typing serves both member sites (`field_call_temp`, over
`fp_result_temp`); on the oracle, one reader answers what a call returns for every question asked
of it (`_call_ret`, for `_fn_valued`, `_fn_value_type` and `_call_ptr`). The copied ladder was the
unstated precondition: a type known where the copy was made.
Witnesses: `_FPRET_CALLS` in `test_function_pointers_returned_by_calls_run_as_the_original`.
Faults (`cfront-fpret.json`): `FO2`, `FO7`, `FO11`, `FT4`, `FT5`, `FT6`, `FT15`.
CF-EXTDESIG instance (2026-10-01): "is this name a function" was asked at five sites per rail with
two answers. The oracle's `sizeof` and `_fn_valued` counted a prototyped function, its value path
and `_fn_type` only a defined one, and the address-of and `_lvalue` none, so `sizeof &ext` lowered
while `ext`, `&ext` and `ext = g` were each an undeclared identifier; the twin asked `callee_ret` (an
earlier definition) at `sizeof`, a definition-or-defined-later prototype at the designator, and
nothing at `&` or a store. One predicate per rail answers now -- the oracle's `_designator` and the
twin's `declared_ret` -- at the value, the address, `sizeof`, a call through `(&f)` and every store
or step, each refused for one reason (`FN_NOT_LVALUE`). The precondition held outside the predicate
was "the unit defines it", where the question each site asked was "a declaration declares it here".
Witnesses: `_EXTDESIG_REFUSED` and `_EXTDESIG_LOWERED` in
`test_designators_of_prototyped_functions_refused_and_lowered_alike_on_both_rails`. Faults
(`cfront-extdesig.json`): `XO1`, `XO6`, `XO8`, `XO9`, `XT1`, `XT2`, `XT5`, `XT6`, `XT8`, `XT9`, `XT11`.
CF-IDXARROW instance (2026-10-01): "is the element of `base[i]` the struct a member is read from" was
answered at six twin sites, none of them asking it: the read, the store, the step, the compound
assignment, the address and the assignment-as-value each took `->` after a subscript as `.` over the
element's own slot whenever the base pointed at structs at any depth, so `arr[i]->m` of an array of
pointers read the pointer's bytes as the struct -- a silent miscompile the oracle never had, its one
`_addr` having no subscript base. One predicate, `index_member_ok`, now answers it for every site
(`aos_elem_field`, `aos_member_array`, `elem_field`), and the precondition the sites held outside it --
"a subscript lands on the struct" -- is the predicate's own (`index_elem_sidx`). Two sites that had
flattened every subscript of `pp[i][j].f` to one index walk the chain as the rest do (`index_chain`).
Witnesses: `_IDXARROW_REFUSED`, `cfront_idxarrow.c` and `_IDXARROW_LOCALS` in
`test_elements_that_are_pointers_run_as_the_original`. Faults (`cfront-quals.json`): `IT1`-`IT5`.
CF-RTFP instance (2026-10-01): "what does this type name name" was read by each site on its own. The
oracle's cast path rebuilt the type from its base and its `*`s, so a function-pointer typedef's
function type was dropped (`(op_t)f`, an unknown type) and an abstract function-pointer declarator
was a parse error, while `sizeof` read its operand another way; the twin's cast branch, `sizeof`,
`_Alignof` and the byte-offset fold's cast each called `p_type`, which reads no declarator, and
`sizeof` of a compound literal answered from the lowered value -- the pointer the array decays to,
a silent miscompile. One reader per rail answers now (the oracle's `_fp_type_name`, the twin's
`p_cast_type` with `fp_name_dims`), read by every cast, `sizeof`, `_Alignof`, the fold's cast and the
slot store, and a compound literal under `sizeof` is read by its type name (`_literal_follows`,
`literal_close`, `sz_literal`). The precondition held outside the reader was "a type name is a
specifier and `*`s", which the emit's own casts break.
Witnesses: `cfront_rtfp.c` and `_RTFP_CALLS` in
`test_casts_to_function_pointer_and_atomic_types_run_as_the_original`; `_RTFP_REFUSED`, `_RTFP_LOWERED`
and `_RTFP_UNITS` in `test_function_pointer_types_refused_and_lowered_alike_on_both_rails`; the round
trip's `test_function_pointer_and_atomic_emits_reach_a_fixed_point`. Faults (`cfront-roundtrip.json`):
`O39`, `O52`, `T51`, `T62`, `T63`, `T64`.
CF-UNARY and CF-STRUCTCOND instance (2026-10-01): "may this operand take this operator" was answered
per path. The oracle's value path refused a struct under `-`, `~` and `!` (CF-STRUCTARITH) while its
`sizeof`, `typeof` and `_Generic` typing asked its own question, so `sizeof(-a)` of a struct and
`sizeof(-p)` of a pointer were refused for reasons of their own, `_Generic(+a, ...)` and
`__typeof__(-a)` lowered, and `-p` of a pointer lowered as a value; the twin asked in a pass over the
claims the unit ended with (`agg_unary_operands`), which never saw the claims a speculative lowering
under `sizeof`, `typeof` or `_Generic` makes and discards. The precondition held outside the check --
"the claims a unit ends with are every claim it made" -- is false wherever a lowering is speculative.
One predicate per rail now answers for every operator, read as each lowers and by every typing path
(`_unary_operand`, `unary_operand_ok`); one for every controlling expression (`_condition`,
`cond_value_ok`, a `switch`'s on top); and one split of a value from a void one (`_rvalue` refuses what
`_rvalue_void` returns, read only where C discards the value; the twin's `void_read` at each
statement's end).
Witnesses: `_CARD5_REFUSED`'s `sizeof`, `typeof` and `_Generic` forms in
`test_void_values_struct_conditions_and_unary_operands_refused_and_lowered_alike`. Faults
(`cfront-unary.json`): `UO4`, `UO5`, `UO12`, `UO31`, `UO32`, `UT4`, `UT5`, `UT14`, `UT24`-`UT26`.
CF-SUFFIX instance (2026-10-01): two readers of one constant are two languages. The twin's lexer read an
integer constant through `int_literal` and its `#if` through `strtol`, so `0777` was 511 in code and 777 in
a `#if`, and a malformed digit or suffix stopped `strtol` short of it; the oracle's `#if` read through
Python's `int` past any run of `u`s and `l`s; and both lexers took any such run as a suffix (`1lL`, `1uu`,
`1lll`, which raised a bare `KeyError` in the oracle). Each rail now has one reader, shared by its lexer
and its `#if` -- `clex.int_literal_parts`, which `cpp._int_lit` reads through, and the twin's
header-only `bcir_intlit.h`, which keeps the preprocessor from linking the front end -- and it holds
the suffix C spells.
Witnesses: `_CARD4_REFUSED`'s suffixes and `_CARD4_LOWERED`'s `#if` units in
`test_malformed_constants_refused_and_file_scope_forms_lowered_alike`. Faults (`cfront-filescope.json`):
`FS1`, `FS2`, `FS15`, `FS16`.
CF-CONSTEXPR2 instance (2026-10-02): the second reader is where the old reading survives. CF-PPARITH gave each rail
one reader of a character constant for `#if`, typed by the target; the parser kept its own (`parse_char_literal`,
the twin's `parse_char`), which read every constant as signed bytes, so `'\xff'` was 255 in a `#if` and -1 in code
on AArch64. Both now read through the `#if`'s reader (`clex.char_constant`, the twin's `char_value`). The same shape
recurred four times in the slice: the parser's `sizeof` of a type-name lays out through `lower_unit`'s own
`layout_aggregates`, not a second layout; the twin's `sizeof` reads its type-name through the one reader
`p_sizeof` uses (`sizeof_type_name`); a dimension's range is one check (`_dim_in_range`) for every site that takes
a constant one; and "is this member an array" is one predicate (`farr`) at the 22 sites that each tested a nonzero
element count, which a zero-length member does not have.
Witnesses: `test_character_constants_sizes_and_float_casts_fold_to_clangs_values_on_each_target`,
`test_a_wide_character_constant_is_a_code_unit_of_its_targets_wchar_t_on_both_rails`,
`test_constant_expressions_c_takes_lower_and_run_as_the_original_on_both_rails`. Faults (`cfront-constexpr2.json`):
`KO6`, `KO10`, `KO21`, `KT7`, `KT8`, `KT25`, `KT34`.
CF-TYPEDEFSCOPE instance (2026-10-02): "is this name a type here" was asked at five sites per rail -- a declaration's
start, a cast's, `sizeof`'s, a type specifier's, and on the twin a token pre-pass that runs before any local exists --
each against the typedef table alone, so a local hiding the name was invisible to all five, and two of them read
`(T) - s` and `sizeof(B)` as the type without a word. Each rail now asks one predicate (`_typedef_visible`,
`visible_typedef`), and the pre-pass feeds it the names a block's declarations bind. The emit had the same shape one
level down: which names a hoisted local may take was answered from the parameters and the globals on the oracle and
from the earlier locals alone on the twin, so a block's `g` beside a global `g` read after the block became the global
in the twin's emit. Both now reserve one set -- every name the emit spells other than as one of the function's own
objects. The slice's first sweep showed the set had been read off the source, not the emit: both faults dropping a
callee from it passed, for the emits call a unit's function as `bcir_f`, so no source name ever met it. Probing the
emit's own spellings found what the source cannot see -- `memcpy`, which spells every member store, a libc callee a
block's local outlived, `bcir_f` itself, a `size_t` temporary, and the twin's store helper `_v`, which a parameter of
that name made a silent miscompile (`{ uint32_t _v = _v; ... }`) -- and the twin's `x_2` for a second `x`, which a
source's own `x_2` redefined. The set is one list per rail now, read by a test out of both sources, plus each callee as
the emit calls it, applied to parameters too, and no suffix is another object's name. A review of the slice
found the oracle's question asked one scope too late as well: a parameter entered `scopes` with the body, so
`f(uint32_t T, T x)` lowered there, where the twin, binding each parameter as it reads it, refused it as Clang does;
the parameter list is a scope of its own now.
Witnesses: `test_a_block_scope_name_hides_a_typedef_on_both_rails`,
`test_a_hidden_typedef_name_starts_no_declaration_or_cast_on_both_rails`,
`test_both_emits_keep_their_objects_off_the_names_they_spell_for_themselves`. Faults (`cfront-typedefscope.json`):
`HO1`, `HO3`, `HO7`, `HO8`, `HO12`, `HT1`, `HT3`, `HT7`, `HT10`, `HT11`, `HT13`, `HT18`.
**Port note:** identical everywhere.

### L15 — Discovery is reconciled; skips are scoped prefixes
What a gate scans is checked against what the repository tracks: a tracked
file the walk never yielded is a finding, discovery failure inside a
checkout is a FAIL (never a downgrade), and generated-tree skips are path
prefixes with named roots — a skip matched anywhere lets tracked code hide
in a directory that shares a name.
Witnesses: `test_nested_build_directories_are_still_audited`,
`test_tool_boundaries_scan_is_non_vacuous`,
`test_staged_secrets_are_scanned` (the INDEX is part of what the
repository tracks: the next commit records it, not the worktree),
`test_index_flagged_paths_are_staged_scanned` (an entry the VCS was
told to stop comparing is one the gate must compare itself),
`test_staged_python_blobs_are_audited` (every rail reconciles, through
one shared predicate — see L14),
`test_staged_dependency_metadata_is_audited` (the third rail; the same
defect went unfixed on it for two rounds after the first two closed it),
`test_staged_expected_inventory_is_audited` (a rail reconciles every input
it reads, not just the one the first fix reached).
Post-campaign instances: `test_advisory_skipped_dependency_is_a_finding` (a
dependency the engine could not collect is a `skip_reason` entry in its
report; the gate runs the engine `--strict` and refuses the entry
independently, because a skip inside the audited set is coverage lost, not
a quieter pass); `test_advisory_coverage_is_reconciled_against_the_declaration`
(what the engine audited is checked against what was declared: pip-audit's
resolver run drops its scratch venv's own setuptools from the report, so
the one security-motivated floor in the tree was audited by nothing and
exited 0 — the floor run now covers it by name, and a declared name neither
run reports is a FAIL that says which).
Installed-environment audit instance:
`test_installed_mode_reconciles_coverage_and_findings` (every distribution the
interpreter sees must come back audited; the repository's own distribution is
the one declared exclusion, reported, because an unrelated project may own
that name on PyPI).
S0-B instances (2026-09-04): `test_mlir_fixture_inventory.py` reconciles the
fixture directory against the runner scripts both ways (a fixture nothing
runs, a reference to no fixture), reading both rather than a third list;
`tools/irdl/check_inventory.py` reconciles the ODS dialect, the IRDL
projection and the manifest of declared-unprojected operations both ways,
and refuses an empty inventory as vacuous.
S0-C instance (2026-09-05): the law-rail fixture `structural_corpus.mlir` is
GENERATED from the corpus and `--check` refuses drift in the quick tier, so the
cases `check_passes.sh` executes are the cases the oracle runs -- never a third
list that can fall behind either.
**Port note:** identical everywhere.

### L16 — Never green yourself by editing the neighbor
When a gate false-positives on another component, the defect is in the
gate. Rewording the other tree to placate a rule creates the cross-tree
dependency the repository map forbids — the campaign's single P1 finding
was exactly this, and the resolution was to restore the neighbor verbatim
and narrow the rule where it lived.
Witness: `test_schema_prose_is_not_a_secret`.
**Port note:** a process law; it survives every migration.

### L17 — A name an extractor can turn into a path is a path
Archive member names and link targets are filesystem inputs: normalized
across separator conventions and drive-absolute spellings, checked for
traversal in every representation, read through their exact entry (a
later same-named member must not alias the read), bounded, and fail-closed
when unreadable or encrypted.
Witnesses: `test_zip_symlink_targets_are_checked_for_traversal`,
`test_legacy_v7_tar_members_are_inspected`,
`test_corrupt_zip_symlink_payload_is_unreadable_not_a_crash`.
**Port note:** the C extractor's path validation is a security boundary,
not a convenience; every representation an OS will accept must be checked.

### L18 — A heuristic declares its scope in the tool, exactly
A static detector can always be beaten by one more language feature, and a
reviewer will find them one per round — each finding valid, the sum an
interpreter nobody asked for. Declare the scope in the tool's own
docstring; be exact inside it (`args=`, f-strings, shell helpers were
in-scope completions); refuse to grow outside it, answering soundness
findings by pointing at the declaration. Fifteen alias-tracking fixes were
rolled back under this law.
Witnesses: the `audit_tool_boundaries` module docstring;
`test_fstring_subprocess_commands_are_flagged` where present in the suite.
S0-F instance (2026-09-05): the native cost rig printed `native microbench
(bare-metal)` as a literal -- a scope it never checked, so it held under WSL
and under this session's hypervisor. The tenancy is now DERIVED in the tool
from the host's own signals (hypervisor flag and nodes, DMI, WSL, container,
the PMU event source) with the closed set `bare-metal` / `virtualized` /
`containerized` / `unproven`, "bare-metal" reserved for no virtualization
signal plus an exposed PMU, and the reader refuses a provenance whose claim
the evidence does not attest
(`test_native_rig_reports_census_samples_and_an_attested_tenancy`,
`test_calibrate_native_refuses_an_unproved_bare_metal_claim`). A label a
tool cannot check is a scope it has not declared.
**Port note:** identical for any static analysis shipped as a gate.

### L19 — Unit tests mock the expensive rail
The quick tier stays host-independent and bounded: unit tests of a gate
fake the C fuzzer, compiled verifier, pip-audit, and gitleaks; an optional
engine the host happens to have must not change a unit verdict; heavy work
runs only in the serialized job that owns it — and the fake must cover the
FULL spawn path, because a test that fakes `which` but not the spawn
really executes on one platform and tracebacks on another.
Witnesses: `test_dependency_inventory_must_be_asserted_before_advisories`,
`test_c_campaign_runs_in_its_own_session`,
`test_configured_clang_is_honored`.
Post-campaign instance: the advisory tests fake `which` and the bounded
runner together (and clear `PIP_AUDIT`), and `test_advisory_output_is_redacted`
runs a stub engine end to end, so a host's real pip-audit never decides a
unit verdict and the spawn path is exercised wherever the stub can execute.
Installed-environment audit instance: the enumeration of the interpreter is a
seam (`_installed_distributions`) the witnesses replace, so the quick tier
never audits the host it runs on; `test_installed_mode_audits_the_interpreter_by_exact_public_pin`
fakes both the seam and the bounded runner.
S0-A instance (2026-09-04): `test_find_bcir_opt_never_returns_stock_mlir_opt`
resolved the finder against the real repository root, so on a host that had
built the MLIR rail in-tree (`build/mlir-build/bcir-opt`) the finder rightly
returned that real binary and the unit verdict flipped; it now searches a
temporary root, and what the host has built no longer decides it.
**Port note:** identical; in C the "fake" is a stub binary on PATH.

### L20 — Reserved implementation values are not valid domain values
A container's sentinel keys are part of its contract: BCIR claim IDs -1
and -2 collided with `DenseMap`'s empty and tombstone keys, turning valid
domain input into assertion failures or misfiled entries. Domain
identifiers are validated against the implementation's reserved values at
ingestion.
Witness: the claim-id guard in `mlir/lib/passes/BCIRVerifyPass.cpp`.
**Port note:** a C++-specific discovery of a universal law — every hash
map, every tagged union, every "impossible" enum value is an L20 site.

### L21 — A package must contain what it registers
The shipped artifact is a claim about itself: every test the packaged
runner registers, every fixture a registered test reads, must either be
in the package or be a **declared, reported** absence. This repository
had already learned the rule for data — `pyproject.toml` ships the ASN.1
sources because "an sdist/wheel without them installs a package whose own
tests cannot run" — but not for code: four registered test modules import
the repo-only `tools/` tree, which the wheel does not ship, so discovery
raised `ModuleNotFoundError` and took the whole suite down before a single
test executed. A skip is honest only where absence is expected, so the
runner distinguishes the two environments: in a source checkout the tree
is present and any import error stays fatal; in an installed environment
the module is skipped **by name, on stdout**, and a run that collected
nothing is INVALID/VACUOUS rather than a pass.
**A skip is where a shipping defect hides.** An exclusion converts "the
wheel is broken" into "this module does not run here", and the two read
identically in a green run. `bcir/kbcir/tables/*.json` is library data —
`tile_prior`, `bayescal` and `microbench` read it to apply a measured
profile — so an installed wheel without it raised `cannot read calibrated
profile` from `close_loop()` itself, for every user, not only from a test.
The registry had absorbed that as one more repo-only module, taking six
runnable tests with it. Read every entry as a question about the PACKAGE
first and the test second.
Witnesses: `test_registered_suite_survives_missing_repo_only_trees`,
`test_packaged_library_data_is_registered_for_shipping` (the exclusion was
masking a defect in the shipped library, not classifying a test),
`test_packaged_asn1_modules_are_read_from_the_package` (the second such
exclusion in two rounds: the resource WAS shipped, and a
working-directory-relative `open` could not find it — checked over the
syntax, so a docstring describing the defect is not the defect),
`test_repo_only_modules_are_classified_before_import` (import failure
catches only the modules that import a missing tree; the ones that
import cleanly and then read a missing asset must be declared),
`test_repo_only_registry_covers_the_compiling_tiers` (a registry
validated at a tier that hides the toolchain is not validated: the
quick tier's `which` gate made 23 C-compiling modules self-skip).
**Port note:** the same law, harder to see in C: an installed library
whose CTest manifest names build-tree fixtures, a pkg-config file
pointing at headers the install step never copied, a `make check` that
passes only in the source directory. The manifest is the promise; the
install tree is the audit.

### L22 — Every rule admits a witness
A law's rows are proved both ways: an illegal case the row refuses AND a
legal case it admits. A row whose admissible set is empty under the other
rules in force is not strictness, it is a defect no green run can show. The
R12 address-width table carried 16-bit contracts for `avr` and `msp430`
while the op-level address floor refused every operand narrower than 32
bits: on those targets an i16 address failed the floor and an i32 address
failed R12, so no MMIO or atomic access was legal and every fixture over
them would have been an illegal case (#762 review, 2026-09-05). This is the
dual of L2: prove the gate can PASS on the input it exists to admit, not
only that it can fire. The structural corpus asks it per law family (a legal
and an illegal case each,
`test_the_corpus_is_non_trivial_and_declares_every_rail`); this law asks it
per row, and the rows below the floor are gone from both tables rather than
kept as a contract nothing can meet.
Witnesses: `test_the_pointer_width_tables_are_one_table_on_both_rails` (no
tabulated width below `ADDRESS_FLOOR_BITS` / `kAddressFloorBits`, on either
rail), the corpus's `addr.i32_under_arm64_32` and `addr.i32_under_riscv32`
(a legal address per tabulated width class),
`verify_plan_annotations.mlir` `@plan_ok` (the plan the planner emits is
accepted before four corruptions are refused).
S3-B instance (2026-09-23): S3-A declared the control record bound, 192 bytes, as
"the slot stride G15's ring may adopt" -- but a ring slot spends 24 bytes on its
header, so a 192-byte slot carries 168: a record of the bound was a legal case no
such ring could admit (every v1 kind fits, which is why nothing failed). The
geometry law now refuses a CONTROL ring below 256 bytes, and both halves have
witnesses: `geometry-control-slot` (a 192-byte control ring refused on both rails)
and `test_a_control_ring_carries_every_legal_control_record` (a record of the
bound delivered). The slice's naming rule has its witness in one program:
`test_the_live_ring_and_the_v1_ring_emitter_coexist_in_one_program` compiles,
links and runs the v1 emitter's output beside the live ring, whose C API had
claimed three of the names that emitter emits.
S3-C instance (2026-09-24): the pack table's dispatch law binds an admission to
(generation, registry digest), and the second half had no witness. In every
one-plane scenario, a registry change also moves the generation, so the
generation check alone refused every stale dispatch, and a table that ignored the
registry passed. A plane that restarts reaches generation 1 again, and only the
binding tells the two incarnations apart. That case now has witnesses in both
directions, on all three rails: `admission/restart-other-registry` (refused) and
`admission/restart-same-registry` (still admitted, so the binding is exactly the
pair, not the plane's identity). A mutant that drops the registry compare fires
`handoff.stale.dispatched` on each rail that runs the table.
S4-B instance (2026-09-24): the delta pack kept a counter of the step prefetches
beside the section itself. Its one consumer was the header's u32 bound and the
index in a refusal that no reachable pack can make. A fault that froze the counter
passed the whole corpus, because no value a pack in memory can hold observes it.
It was removed rather than witnessed: the count is now the new section's own
length, built before validation. State that no reachable input can observe is not
a check; it is a defect held in reserve.
S5-A instance (2026-09-25): the subset gate's hazard refusal (`find_elementwise`)
could not be observed through any emitter, because every emitter derives the facts
next and `kernel_facts` refuses the same claim through the same predicate
(`hazard_refusal`) to stay total. A fault that removed the gate's call went uncaught
by the emitter rows. The gate is the one every lowering entry point passes, including
one that never derives facts -- `llvm.harness_trip_counts` -- and that is where its
witness now sits (`test_the_subset_refuses_what_it_does_not_generate_on_every_emitter`).
S5-B instance (2026-09-25): the cfront corpus, the generated units and the fuzz programs
all agreed byte for byte on both rails while the twin's port of the G10 analysis had two
defects: it touched a file-scope pointer in place, and it read an index load through a
volatile pointer as an ordinary load. None of those programs held either construct. A
sweep of every declaration kind against every access form, in every storage place, found
both (12 and 30 forms). It generated 1,078 functions; both rails lower 625 of them, and
386 of those are C a compiler accepts. The 386 are pinned (`escape_fixtures.FORMS`) and
compared in the parity rows.
CF-VOL instance (2026-09-25): no unit of the cfront corpus held a pointer-to-pointer cast,
a signed or float file-scope variable in arithmetic, or a local array of pointers to a
scalar, and each was a miscompile on at least one rail. A cast's result was an integer
temp on both (the oracle's 32 bits wide, truncating the address), so the emitted C did not
compile under a current Clang; the twin typed every file-scope variable as `uint32_t`, so
`(g >> 1) < 0` was false for a negative `int32_t g` and `-g` truncated a float -- with the
digests equal, because the digest carries no types; and the twin declared an array of
pointers as the pointer-wide integer. The volatile corpus reached all three because a
volatile place is reached through them (`(volatile T *)raw`, a volatile float global,
`volatile T *q[2]`). Re-sweeping the G10 forms afterwards added 90 that both rails now
lower. Witnesses: `cfront_globaltype.c`, `cfront_volatile_width.c`, the `vcast`, `vglobal`
and `aptr` forms.
CF-STATIC instance (2026-09-25): no unit of the cfront corpus held a `static` local array or
struct, and both rails emitted every such object as a scalar, so the emitted C did not compile. The
units were reported clean, and the digest agreed, since it carries no declarations. Only a harness
that builds and runs the emitted C sees it. The CF-IDX fixture reached one by chance, as a table for
a callee. Witness: `cfront_staticarr.c`.
CF-CALIGN instance (2026-09-25): the cfront corpus held one `_Complex` member, at offset 0
(`cfront_complexmember.c`), where aligning it to its size moves no member. It held no `_Atomic`
member, no typedef'd complex, and no cross-target `sizeof` of either. Each was a layout defect on
at least one rail: the twin's complex alignment and typedef size, and both rails' missing atomic
promotion. The atomic defect had also lain behind an accident. The twin's size alignment placed an
`_Atomic double _Complex` member where Clang does, so fixing the complex alignment alone would have
moved it, and the rails would then have agreed on the wrong offset. Witnesses: `cfront_complexalign.c`,
`test_scalar_alignment_matrix_dual_rail`.
CF-VOL follow-up instance (2026-09-26): the escape table's sweep over the cfront series caught 25
of 26. The G10 device rule read a load's base resource as well as its domain, a second reading
kept for a twin that once lowered `p[i]` through a `volatile T *` as an ordinary load. CF-VOL's R3
pass makes every claim touching a device region MMIO-domain on both rails before any analysis
runs, so no input reached the second reading, and the fault that removed it passed the whole
corpus. It was removed on both rails rather than witnessed, as the S4-B counter was: the base rule
lives in R3's pass alone, and the table's fault moved there, one per rail, both caught by the
effect parity row (27 of 27). Witnesses: the two R3 faults in `tools/testing/faults/escape.json`,
and `test_a_device_access_is_read_from_the_domain_r3_gives_it`, which re-spells the load
RAM-domain and finds an ordinary read.
Cfront instances (2026-09-29): the corpus held no construct any of these five defects needed. It
reached `_Atomic` objects only by name and through the C11 generics, never through a pointer, a
member or a subscript, and no concurrent witness existed. No layout held an 8-byte member on i386,
an array-of-pointers member, or `packed` written after the closing brace. And no source held two
tokens that run together, `a + ++g` or `-NEG(a)`. Each rail was wrong alike on the i386 layouts and
on the paste, so parity agreed. Witnesses: `cfront_atomicaccess.c`, the i386 layout test,
`cfront_ptrmember.c`, `cfront_trailpacked.c`, `cfront_paste.c` and `cfront_pp_avoidpaste.c`.
CF-TERNARY instance (2026-09-30): the predicate that lets an operand C may leave unevaluated be
computed anyway first refused a claim that was volatile, in the device domain, or atomic. Only the
first test could decide. When the predicate runs, the lowering has already marked a device access
volatile as it made it (R3's pass gives the rest their device domain later), and an atomic access
is a load, a store or a read-modify-write, none of them on the predicate's list. No input made the
other two fire, so no fault in them could be caught; they were removed on both rails rather than kept
as defense no witness reaches, and no digest moved. The volatile test's witness is `ce_volatile` in
`cfront_condeval.c`, a volatile local and a volatile global read in an arm. Faults: `OT4`, `TT4`.
**Port note:** identical everywhere; in C the shape is a range check whose
lower bound another check has already raised past its upper bound, or an
`enum` value no `switch` arm admits.

### L23 — Every objective is scored against its trivial solution
A reported optimization number is evidence about the mechanism it was meant
to train only beside the value reachable by ignoring that mechanism
entirely. Ask of every objective "what does this score for a model that
never consulted its input?", compute it, and publish it in the same
artifact: a descent from a large loss to a small one is a descent and
nothing more until the floor is beside it. Distilling this repository's own
lexical provider into a hosted embedding student over its own corpus
reported `0.5135 -> 0.0383`, which reads like learning; the loss reached by
any mutually orthogonal embedding — which encodes nothing about the teacher
at all — was 0.0161 on the same targets, the student's off-diagonal Gram
correlated with the teacher's at 0.146, and its held-out error (0.0465)
never reached the floor. Every number that run reported was consistent with
learning. The objective is `mse_loss(E @ E.T, targets)` over an L2-normalized
`E`, so the diagonal contributes exactly zero for any model and the whole
objective is the off-diagonal fit — a regime where the trivial solution
scores well by construction, and best of all where the teacher is most
nearly orthogonal (2026-09-10 embedding experiment,
`training/LEARNED_EMBEDDING_GATE.md` §2).
A one-sided bound has the same defect from the other end: a discrimination
cap refuses a collapsed embedding set at ~1.0, and the input that scores
BEST on it is orthogonal noise, which cannot rank anything either. So the
floor is not a verdict on its own — the same exercise checks that the
untrained student starts on the far side of it (else the comparison says
nothing) and that the trained student has not collapsed.
The repository had already articulated this law on another rail and not
carried it across: `training/tools/verify_retrieval.py` scores its model
against two null strategies — a seeded random ranker and a query-ignoring
constant ranker — gates a 20x lift over each, and requires a shuffled index
to collapse to the noise floor. Three nulls on the retrieval rail; none on
the training rail that feeds it. That is L14 in its usual shape: a mechanism
landed on one rail out of two.
Witnesses:
`test_relational_reference_loss_is_the_floor_that_ignores_the_teacher`
(bcir/tests/test_hosted_training_pipeline.py: the floor is computable, total,
exactly zero for a teacher with nothing to teach, and is the shared objective
evaluated at the trivial solution — with a probe whose diagonal differs from
the targets', because one that matches cannot see a reduction that skips the
diagonal); the `mse_loss` binding in `tools/models/test_training_pipeline.py`
(the pure-Python objective IS the stage's own, at the identity and away from
it, so a reduction change moves the loss and the floor together or fails);
and `exercise_relational_targets` / `exercise_embedding_distillation` in
`training/tools/verify_ml_components.py` (a teacher whose Gram is the
identity is refused as vacuous; the reported loss must equal the objective
evaluated on the model the stage returned; the untrained student must start
above the floor; the trained student must not have collapsed).
`MIN_LIFT_OVER_RANDOM` / `MIN_LIFT_OVER_CONSTANT` / `MAX_SHUFFLED_FRACTION`
in `verify_retrieval.py` are the law's origin evidence, predating the finding
by a rail. This law came from an experiment rather than an adversarial review
round, so it does not move the staleness counter below.
S3-B instance (2026-09-23): the live ring's throughput row was first published
beside "a minimal unchecked queue measures ~15x -- the floor for any two-thread
handoff here", a floor measured with the threads wherever the scheduler put them.
Pinned to each vCPU pair of the same host within one hour, that floor read
~1.1-6x and the ring ~13-49x (82-313 ns per record, `memcpy` steady at ~6.4 ns):
the comparison had measured placement on both sides, and the "floor" was an
artifact of it. A trivial solution is a floor only under the conditions of the
number it bounds -- same placement, same host state -- and on a host that cannot
hold those fixed (a virtualized 4-vCPU runner) the honest report is the range and
the refusal to attribute, which is what the row, the ABI spec and the roadmap now
say. The claim was retracted before the PR opened.
GEM+ floors instance (2026-09-30): thirteen harness rows had no lower bound, and the harness's
convention of a frozen `bound` could not carry one for them. A millisecond floor frozen on one host
bounds nothing on another, and a call count moves with the interpreter. Each now measures its floor
in the same run as its value (`Metric.floor_key`: same process, host, fixture and clock), which is
this law's condition for a trivial solution to be a floor at all. A value past its floor blocks the
table, because a floor is work every implementation does and so cannot be beaten. Each floor is held
to the work it stands for:
- the digest floor returns the digest;
- the verifier floor's re-derived costs sum to the plan's score;
- the emission floor of a delta is its change;
- each audit floor is the fixture its case calls, once.

The plan this replaced, bounding the audit rows with G4's lower-bound stack, was the wrong objective:
that stack bounds a schedule's makespan, not the time to compute one. Faults: `floors.json`, 20 of
20.
**Port note:** every cost model, speedup ratio and calibration is an L23
site. A plan's price is evidence only against the unfused serial plan; a
kernel's timing only against the baseline it replaced; a coverage number
only against what an empty corpus would report. BCIR already prices a
`ratio` row and re-derives R9's step cost for exactly this reason.

### L24 — An artifact's bytes do not depend on the host that wrote them
A generated file is evidence only if two hosts generate the same one. Python's
text mode translates `"\n"` to the platform's line ending on write, so
`open(p, "w")` and `Path.write_text` without `newline=` emit LF on Linux and
CRLF on Windows from identical source and identical logic — and everything
*derived* from those bytes moves with them while the contents stay logically
equal. `training/tools/build_chunks.py` wrote the retrieval corpus that way:
on Windows the corpus fingerprint, every per-file `sha256` the catalog
manifest records, every part's content digest, and `locator.bin` — whose byte
offsets shift with the length of every line before them — all differed, so two
hosts disagreed about the content address of an identical corpus and a
generation published on one could never verify on the other (2026-09-11,
`training/DATABASE_ROADMAP.md`, defect 5). Six further generators write
*tracked* files the same way, and CI already byte-gates two of them with
`git diff --exit-code` after a fresh emission — a trip-wire that would have
caught this the first time it ran on a host that chose CRLF, and never did
because it runs on ubuntu.
The defect is invisible to the obvious witness. Every drift gate over those
files compares in *text* mode, where universal newlines translate CRLF back to
`"\n"` on read, so each one stays green while the file on disk differs (L11).
What finally surfaced it was pinning a fingerprint into the repository and
letting the Windows host-portability job read it back — a cross-host
comparison of the artifact itself, which nothing had ever done.
A repository that declares this for its tracked tree has not thereby declared
it for what its tools generate: `.gitattributes` opens `* text=auto eol=lf`
and cannot reach a file written at run time.
Witnesses: `test_every_generator_pins_its_line_ending` (no artifact-producing
module under `bcir/`, `tools/`, `training/` or `.claude/` lets the host
choose), `test_the_matcher_sees_both_spellings_and_neither_false_positive`
(the predicate itself, against writes that must and must not be flagged),
`test_no_tracked_text_file_carries_a_carriage_return` (the index, derived
rather than curated), and `check_line_endings` in `verify_database.py` (the
built corpus on disk).
**Port note:** the C shape is any text-mode `fopen` on Windows, where `"w"`
performs the same translation `"wb"` does not; the general shape is any
serializer whose output depends on the platform rather than on its input —
a locale-dependent number format, a path separator, a hash of a `struct`
with padding, a directory listing in filesystem order.

### L25 — A fault injection must reach the code under test
A RED sweep is the only evidence that a gate can fail, so the sweep's own
integrity is load-bearing: a sweep that cannot distinguish *the check did not
fire* from *the defect never arrived* produces a sentence that reads as evidence
in both directions and is one in neither. The injection is a claim about the
process the gate ran in, and until that is established the run has measured
nothing.

CPython makes this concrete. A cached `.pyc` is revalidated against the source's
`(mtime, size)`, so restoring a fault whose replacement is the **same length** —
`ORDERED_INDEX_SHARE = 0.70` becoming `= 0.55`, a digit for a digit — can leave a
cache the interpreter still believes, and the next subprocess imports bytecode
compiled from the other version of the file. Observed 2026-09-11: a sweep over
`verify_langref.py` reported "a threshold moves in the code and not in the
document — DID NOT FIRE" against a checker that was, in fact, defective in a
different way; the fault had been compiled away and the run proved nothing about
either. The same mechanism runs the other way and is worse: faulted bytecode
surviving a restore makes the *next* fault's red run look like a catch.

Four properties make a sweep's verdict worth reading, and all four are mechanical
rather than remembered:
1. **Bytecode is discarded** before the gate runs and again after each restore.
2. **The injection is confirmed to have landed** — the file is re-read and its
   digest compared — so an anchor that matched nothing is a harness error, not a
   fault that went uncaught. An anchor matching twice is equally refused: two
   defects attributed to one check.
3. **The restore is confirmed byte-exact** before the next fault, because a sweep
   that corrupts the tree it audits is worse than no sweep.
4. **The clean tree is GREEN first.** "It went red with the fault in" means
   nothing if it was already red; the control run is the experiment, not a
   formality, and its absence invalidates every row.
A sweep is also subject to L2 in its own right: an empty fault table, or one whose
entries all fail to anchor, is a failure and not a clean run.
The general shape is the *instrumented-subject* error — L9 says the instrument
must be unswallowable by its subject; this says the instrument must be able to
show that it touched its subject at all. Any harness that mutates a system it
also measures owes the same four proofs.
Witnesses: `tools/testing/red_sweep.py` is the single implementation (L14), and
`bcir/tests/test_red_sweep.py` drives each refusal — an empty table, an anchor
matching zero or two sites, a replacement identical to its anchor, a control run
that is already red, and a restore that does not reproduce the original bytes.
The committed fault tables under `tools/testing/faults/` are the standing
evidence that the gates they name can fail.
S3-B instance (2026-09-23): the RED simulation replaced each G15 entry point with
one that raises, and its first version replaced `encode_envelope` in the module
whose corpus builders also call it -- the "absent codec" fault broke the fixtures
before any rail saw them, and the rows would have counted a harness error as a
rail's failure. The corpora are now built before anything is patched, and the
rows the fixture set did not touch reproduce exactly (29 / 22 / 10 / 104 / 6):
that is the control. The slice's own mutation campaign first ran from a scratch
script with no bytecode discipline; it is committed as
`tools/testing/faults/ring.json` and run by the one harness that proves each
injection landed.
CF-GAPS instance (2026-09-30): with the control green and every anchor landing, one
fault still came back NOT CAUGHT against the whole test list -- `T15`, the pointee size
the twin back-fills into a pointer member when its struct is completed
(`complete_struct_refs`). The injection landed; nothing observable read it, because every
stride through such a member took the struct's own size. `typeof` of the member does read
it: `sr_typeof_next` in `cfront_selfref.c` subscripts through that type, and T15 now
diverges the twin's emit from the original. A NOT CAUGHT is a question about the witness
before it is one about the check. The campaign first ran from a scratch script; it is
committed as `tools/testing/faults/cfront-*.json`, run by `red_sweep` through
`tools/testing/check_tests.py`, which names each failing test as a finding.
Final-sweep instance (2026-10-02): a fault goes equivalent under a change to another line, and only a sweep of its
whole table on the final head sees it. Each cfront slice swept its own table and the faults whose anchors it moved;
the last serialized sweep of every table, on CF-PPLIMITS's commit, came back with three NOT CAUGHT whose lines no
slice had touched. T45 (`cfront-values.json`) and CL15 (`cfront-calls.json`) cut the alias branches the twin's
`c.const` and `c.select` emits had taken for a function-pointer temp; CF-FPTAB then taught `tty` to spell every
function-pointer value by its alias, so the branches chose what `decl_ty` already chose -- three places deciding one
type (L14) -- and the cut reached nothing. GB8 (`cfront-globals.json`) dropped a literal from the oracle's record of
character-array initializers, which the linkable emit read to refuse every other literal; CF-LINKEMIT rendered a
pointer's literal too, and the record stopped deciding anything outside FS10, the fault that re-injects the old
refusal. The branches are gone and `tty` is the one place, which a new fault (FT19) cuts; T45 and CL15 cut the alias
where each temp takes it, and GB8 refuses a literal the record holds, FS10's mirror. Each changes the output its test
reads, and is caught.
Witnesses: `test_null_pointer_constants_run_as_the_original_on_both_rails`,
`test_function_designator_arms_select_a_function_pointer_on_both_rails`,
`test_tables_of_function_pointers_and_calls_through_them_run_as_the_original`,
`test_file_scope_initializers_and_thread_storage_run_as_the_original_on_both_rails`. Faults: `cfront-values.json`
`T45`, `cfront-calls.json` `CL15`, `cfront-globals.json` `GB8`, `cfront-fptab.json` `FT19`.
RED-VACUITY instance (2026-10-19): a fault the compiler rejects never reached the test that names it. The native
trainer's C harness, its library and bcir-qualify build under `-Werror`, so a mutant that leaves a name unused fails
the build; the test gate named the failing test, and the sweep scored RED for a defect no assertion examined -- the
treatment stopped the apparatus, and the run read as the subject's response. `NL7` (`ndt-lanes.json`) was found
re-anchoring it; a scan of every committed C-path fault, each built as its check builds it, found fourteen on the
head, in nine tables (twelve under clang, two under GCC alone). The property is held by the instrument now, not remembered: the builds a test runs before it tests anything
raise `bcir.toolchain.BuildFailed`, `check_tests.py` reports that as the finding `build` -- the C gates' finding for a
harness that did not build -- and `red_sweep.py` scores a fault whose check did not fire beside it DOES NOT BUILD,
never RED. Re-crafted to compile, `PK1` came back NOT CAUGHT: the AMX kernel it breaks is withdrawn by its own
admission differential and never runs, so the harness now holds the differential to passing wherever the instance is
offered. A NOT CAUGHT is a question about the witness; a RED is one about the apparatus first.
Witnesses: `test_a_fault_that_stops_the_build_is_not_a_catch`, `test_the_check_firing_beside_a_build_finding_is_still_red`,
`test_every_gate_that_builds_a_harness_reports_the_finding_the_sweep_reads`,
`test_a_test_whose_own_build_failed_is_the_build_finding` (`test_red_sweep.py`),
`test_a_build_that_fails_names_itself_and_its_first_error` (`test_toolchain.py`),
`test_a_trainer_that_does_not_build_raises_build_failed`, `test_a_twin_build_the_compiler_refuses_is_build_failed`.
Faults: `red-vacuity.json` `RV1`-`RV9`, and the re-crafted entries.
**Port note:** the C/C++ shape is a stale object file or a `ccache` hit after a
same-size source edit, and any build system whose staleness test is coarser than
content — timestamps, sizes, or a hash of the command line rather than of the
translation unit. The language-independent shape is any experiment that reports a
negative result without first showing the treatment was applied.

## Campaign classification summary

Every review-thread finding from the campaign (240 threads, rounds 1–42)
is graded under the harvest protocol. The full per-finding
index is `docs/security/pr749-harvest.csv`; the campaign ledger tracks the
same data round by round.

| Grade | Findings | Share | Meaning |
|---|---|---|---|
| **NEW-LAW** | 20 | **8.3%** | Originated a registry law (L1–L13, L15–L21; L14 emerged from the repetition itself, not one finding) |
| **INSTANCE** | 181 | **75.4%** | New entry point to a registered law — the law gained a witness |
| **LOCAL** | 39 | **16.2%** | No transfer value beyond the code touched |

Rounds through 31 were graded retroactively; from round 32 every finding
is graded at triage. Rounds 32 and 33 were both zero-NEW-LAW, taking the
staleness counter to 2 of 3 — and round 34 **reset it to 0**, because one
of its four findings (the packaged runner) established L21, the first law
in the registry about the shipped artifact rather than a gate's internals.

That reset deserves its caveat, because the harvest protocol is exactly
gameable here: whether a finding is NEW-LAW depends on whether a registry
entry is written for it. L21 is claimed on three grounds — it names a
surface (distribution) no existing law covers, the repository had already
articulated the same rule independently for data files in
`pyproject.toml`, and it ports to C/C++ without translation. Read the
other way — as an instance of L12's "declare the boundary, never leave it
implicit" — the counter would stand at 3 of 3 and the loop would be
stale. The other three round-34 findings were unambiguous instances, and
the loop's overall trend remains a thinning one.

Round 35 produced five findings and **no new law**, so the counter stands
at **1 of 3**. Its sharpest result was an instance of L21 itself: the law
was one round old and its implementation already proved incomplete —
import-time classification caught only the modules that import a missing
tree, not the ones that import cleanly and then read a missing asset. A
newly declared law being tested and found under-implemented is the loop
working exactly as intended, and it is the strongest argument yet that
laws should be landed with their full witness set rather than their first
one.

Round 36 produced five findings and no new law, so the counter stands at
**2 of 3**. Its pattern is worth recording: three of the five were the
index/worktree reconciliation and the ingress cap built in rounds 33–35
applied unevenly — the dependency rail never got the reconciliation, the
worktree read never got the `cap + 1` its staged sibling had, and the
staged path never learned the symlink check its worktree sibling always
had. That is **L14** (one predicate per repeated defect) reasserting
itself: a mechanism landed on two rails out of three is a defect on the
third, and the loop found each one.

Round 37 produced six findings and no new law, so **the staleness rule
fires**: three consecutive zero-NEW-LAW rounds. The pattern that began in
round 36 sharpened rather than broke — every one of the six was an
already-registered law reaching one path and not its sibling: the cap that
landed on the boundary audit but not the secret scan, the inventory shape
check that validated fields without requiring them, escaped keys and
wrapped values each handled but not composed, dotted keys crossed by the
inline rule but not the collectors, the repo-only registry validated at a
tier that hides the toolchain, and the seed guard given to the decoder
campaign but not the differential. The registry has been stable for three
rounds while its implementation catches up — which is precisely the
condition the rule was written to detect.

Round 38 (seven findings, again all instances) was run at the owner's
request after the rule had already fired, and it did not disturb the
reading: a BOM-less UTF-32 probe beside the UTF-16 one, quoted segments
beside bare ones in dotted keys, `staged_mode` on the second rail a round
after the first, an ingress cap on the inventory beside the one on
pyproject, and two more unguarded paths. Its one genuinely new *surface*
was L7's: a PEP 508 direct reference carries a credential in URL
userinfo, which no scanner rule reads, so the dependency audit was
republishing it through `--json-out` — a real leak, and still an instance
of a law the registry already held.

Round 39 (six findings, again all instances) is the fifth consecutive
zero-NEW-LAW round, and its shape is the clearest evidence yet that the
loop has turned inward: **three of the six were follow-ons to round 38's
own fixes**. The leak closed in round 38 had been witnessed by a substring
check — `"example.com" in text` — which any redaction shape that keeps the
host would satisfy, so the witness did not hit its law (**L11**); it is now
structural equality on the parsed field. The redaction itself reached the
declared block but not pip-audit's own `stdout_tail` and `error`, so the
same credential still had an exit (**L7**, the second half of one leak).
And the BOM-less UTF-32 probe added in round 38 classified by NUL density,
which is an ASCII-shaped assumption: a CJK document encoded in UTF-32
carries too few NULs to pass the threshold, so the probe written to stop
treating UTF-32 as binary still treated *multilingual* UTF-32 as binary
(**L5**) — decode validity replaced the density count. The remaining three
are the familiar sibling-path pattern: staged-inventory reconciliation
reaching the expected-inventory blob a round after it reached the declared
metadata (**L15**), and escaped quotes handled in one quoting branch but
not the other, twice (**L5**).

This round also introduced a third reviewer. One of the six came from
CodeQL rather than Codex, and it landed on a *witness* rather than a gate —
the one place a review loop is structurally blind to itself, since a test
that passes is not evidence that it would fail. That is worth naming as
the loop's own limit, not a defect it found.

Round 40 (three findings, all instances) is the sixth consecutive
zero-NEW-LAW round, and it is the first to produce a finding graded
**L14** — the law that until now had no originating finding because it
emerged from repetition rather than from any single defect. The boundary
audit copied credential-shaped display paths verbatim into its findings
and its symlink inventory, and printed them to the CI log; the secret scan
has redacted exactly those components since round 24. Sixteen rounds, one
rail apart, same defect. Wiring the boundary rail to the scan rail's
`redacted_path` then exposed a second-order version of the same law: the
predicate was **partial**, returning `<redacted-path>` for any path with no
matching component, and was correct only because its one caller tested the
path first. A shared predicate carrying an unstated precondition is a
defect held in reserve for its second caller — which is what five
previously-green boundary tests said the moment the second caller arrived.
The predicate is now total.

The other two were the round-38-and-39 pattern continuing. YAML node
properties (`password: !!str "x"`, `password: &dbpass x`) stand between a
key and its scalar without changing the scalar, and every RHS rule stopped
at the property — one fragment now steps over them for the inline,
wrapped and block-scalar rules alike, while an *alias* (`*name`) stays
suppressed because it points at another node rather than holding a value.
And the dependency-URL redaction, closed in round 38 and extended in
round 39, was still matching only `user:secret@`: a token used as the
whole username survived, and a username beside a password was preserved
verbatim. Userinfo is credential material by position, so position is what
it redacts now. That is the same leak reaching its third round — which is
the clearest possible statement that the loop is finishing its own work
rather than opening new ground.

Round 41 (nine findings, all instances) is the seventh consecutive
zero-NEW-LAW round, and the largest since round 38. It is also the round
that most clearly separates *what the loop finds* from *what the fix turns
out to be* — because on its best finding the two were different laws.

Codex reported that the packaged runner excluded the whole
`test_calibrator` module although six of its seven tests need no
repository asset, and proposed narrowing the classification. Running the
module against the staged wheel tree confirmed the count exactly — and
named the asset: `bcir/kbcir/tables/x86_64_reference.json`. That file is
not a test fixture. `tile_prior`, `bayescal` and `microbench` read it to
apply a measured profile, `package-data` shipped the ASN.1 sources beside
it but not the tables, and so **every installed wheel raised `cannot read
calibrated profile` from `close_loop()` itself** — a library defect, for
every user, that had been sitting inside a test-runner exclusion. The fix
is to ship the table (L21), not to narrow the skip; the skip then
dissolves on its own. The corollary is now written into L21: *a skip is
where a shipping defect hides*, because an exclusion turns "the wheel is
broken" into "this module does not run here" and the two read identically
in a green run.

The rest divide into three familiar shapes. **YAML keeps yielding
spellings**: explicit mapping keys (`? key` / `: value`) and folded
double-quoted scalars join round 40's node properties — three rounds, one
law, one format, each a production of the same grammar that the rule set
had not enumerated. That is the strongest argument yet for how the C port
should begin: from the format's productions, not from the accumulated
regexes. **The staged rail is still catching up to the worktree rail**:
neither audited input checked `staged_mode`, so a staged symlink's TARGET
was parsed as metadata, and the staged inventory decoded with `replace`
where every sibling read decodes strictly — a gate that disagrees with
itself across two paths (L12), for the third and fourth time. And **two
budgets measured the wrong resource or nothing at all**: concatenated
gzip/bzip2 members advance the logical output cap by zero, exactly as
concatenated xz streams did before round 34 fixed only xz (L3, L14); and a
`RecursionError` from a 40 KiB depth bomb escaped before any report
existed, where the review parser has caught the same shape since round 30
(L1, L14).

The remaining finding is the campaign's cleanest L9: the differential's
`_VerifyHang` derived from `Exception` while the decoder campaign's
`_DecodeHang` has derived from `BaseException` since round 30 — so a
verifier wrapping its work in `except Exception` caught its own watchdog,
returned an ordinary verdict, and was accepted as having answered in time,
with the one-shot timer already spent. Eleven rounds, one law, two rails,
two spellings.

Round 42 (four findings, all instances) is the eighth consecutive
zero-NEW-LAW round, and it settles what round 41 opened. The corollary
written into L21 last round — *a skip is where a shipping defect hides* —
was tested immediately: Codex reported a second over-broad exclusion, the
`test_asn1_constraints` module skipped whole for one of its 21 tests, and
underneath it was the same class of defect. The ASN.1 module the test
compiles **is** shipped; the test opened it as
`open("bcir/asn1/BCIR-StreamPack.asn1")`, a path relative to the working
directory, which resolves only when a test happens to run from the
repository root and fails inside the very wheel that ships the file.
The ECN reader of that time (`ecn_syntax.frame_header_source`, retired
with its rail on 2027-01-02) had read its module through
`importlib.resources` since it was written, with a docstring explaining
exactly why; the two `.asn1` modules beside it had no such reader. One
predicate now (`bcir.asn1.module_source`), shared by all three.

Two rounds, two exclusions, two different underlying defects — a missing
`package-data` entry and a working-directory-relative read — so the
registry was **re-derived** rather than edited twice: every one of its 64
entries was run against a freshly staged wheel tree, per test rather than
per module. Four more entries were excluding modules that pass entirely in
the wheel. With the two Codex found, five entries were hiding **98
runnable tests**, among them 181 in the security suite this very campaign
depends on. The regeneration note now says to read a candidate entry as a
question about the package first and the test second, and records the trap
that made the first survey worthless: importing `bcir.tests.run_all` from
the checkout binds `bcir` to the repository, so every module under test
comes from there and the survey reports uniformly clean.

The other three are single-line statements of laws the registry already
holds. A reviewer QUOTES the code it reviews, so `security_concerns` and
`summary` are the report fields guaranteed to carry whatever secret it
just found, and this rail copied them into `--json-out` verbatim (L7) —
now redacted through the scan's own predicate, so a report cannot remove
less than the scan would report. `json.loads` keeps the last value for a
repeated key, so an inventory declaring `"runtime": ["hidden-package==1"]`
and later `"runtime": []` audited clean while saying two things (L4) — the
review parser has refused exactly that since round 23. And
`--require-compiled` proved only that `bcir-opt` was *discoverable* at
startup: every per-case call re-resolved it, and only `FAIL` became a
disagreement, so a binary that vanished mid-run left every witness
`UNAVAILABLE/SKIPPED` and the report `PASS` over zero compiled executions
(L2). Discovery is resolved once per campaign now, and an unavailable
required witness is a disagreement.

Where the instances concentrated (finding count per law, origin included):
L5 scannable-data coverage 39 · L3 resource-commit bounds 25 · L1
every-exit-a-verdict 21 · L11 witness/law pairing 13 · L15 discovery
reconciliation 12 · L8 process trees/pipes 10 · L10 rejection contracts 9 ·
L18 heuristic scope 9 · L7 report-as-egress 9 · L2 gate-can-fire 8 · L4
attribute-or-refuse 7 · L17 names-are-paths 7 — the remaining laws
account for the rest. The two heaviest laws are exactly the two that port
hardest into C (allocation bounds and data-coverage claims), which is the
campaign's transfer thesis in one line.

Where the noise concentrated: the deleted Python 3.10 TOML fallback
absorbed 21 findings (8.8% of the entire campaign — the single largest
family, all LOCAL, resolved by raising the floor to 3.11 per L4), and the
rolled-back alias/dataflow tracking in the boundary audit absorbed 13 more
(5.4%, resolved by declaring scope per L18). Those two structural changes
retire **87% of all LOCAL findings** — the loop's zero-yield surface —
which is what steers future review rounds toward NEW-LAW territory.

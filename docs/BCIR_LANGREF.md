# BCIR Language Reference — v0.2.0 (normative)

BCIR is the IR *law*; MLIR is the forge used to express, verify, transform, and
lower that law during bootstrap; LLVM/Clang are backends and interoperability
targets, **not** the conceptual center.

This revision describes package version `0.2.0`. The `0.3b` release notes are an
unreleased draft and do not change this document's version or compatibility claims.

> **Source-of-truth rule.** BCIR semantics live in this document and in the
> dialect definitions under `mlir/`. The Python package under `bcir/` is the
> **executable conformance oracle** — it must agree with this document, never
> override it (see [`PARITY.md`](PARITY.md)). C++ may implement the engine; it may
> not become the definition of BCIR.

## 0. Stance

BCIR is a multi-level IR specification:
`syntax · types · attributes · operations · verification laws · rewrite laws ·
cost laws · execution laws · lowering contracts`. It is a **correspondence IR**:
it preserves the chain from semantic intent to physical execution and asks not
merely whether a program is structurally valid but whether the computation is
physically, temporally, and contractually **executable**.

## 1. The multi-level IR

| Level | Name | Question |
|---|---|---|
| BCIR-0 | Semantic Claim Graph | What computation/state transformation is intended? |
| BCIR-1 | Shaped Data Graph | What tensors/columns/buffers/sparse maps/records/layouts exist? |
| BCIR-2 | Registry / Placement Candidate Graph | Where can resources live; what domain constraints apply? |
| BCIR-3 | K_BCIR Correspondence Plan | Which realization path π is selected under H and Θ? |
| BCIR-4 | GEM Stream IR | What lane schedule, StreamPack, fences, prefetch contracts execute? |
| BCIR-5 | Target Lowering IR | LLVM / vector / GPU / SPIR-V / PTX / WASM / future BCIR-native binary. |

`K_BCIR(G | H, Θ) = min_π Σ_i T_i ⊗ f_i(π)` maps BCIR-2 → BCIR-3: a shortest-path
search over representation and machine-state space, not a one-shot
source→binary pipeline.

## 2. Central equation

The normative form is **constrained series-parallel**:

```
K_BCIR(G | H, Θ) = min_{π ∈ Legal(G,H)}  M(π, Θ)    subject to    R(π, Θ) ⪯ B(H, Θ)
```

- `G` — the goal graph (a BCIR program); `π` — a realization plan (lane/stride
  class, batching, schedule, prefetch).
- `M(π, Θ)` — the **schedule-aware price**: the makespan of the **one canonical
  schedule artifact** of π (`gem.schedule.schedule_plan`, G1). The plan's step
  costs `T_i ⊗ f_i(π)` — the textual-chain coupling the planner summed and R9
  re-derives — are placed by the hazard-honoring LPT/EFT dispatch the executor
  runs: series composition (claims chained on one affinity domain, the
  decoupled GGG tail on its own stream, successive phases) accumulates with
  (min,+) ⊗; parallel composition (claims co-executing on distinct domains)
  combines with **max**. The dependency DAG is built over every claim of a
  phase before the tail split — RAW/WAR/WAW hazards and the ordering fences
  (`barriered` / `volatile` claims, overlapped by nothing) — so a gather that
  reads what a wave claim writes waits for it. Phase-barriered (`eft`) or
  token-pipelined (`tokens`), it is the same placement over different edge
  sets, and `gem.overlap.price_scheduled(...).schedule` *is* the artifact the
  executors return. Σ of the durations is the serial bound, so
  `makespan + overlap_gain = serial` holds by construction (R9).
- `R(π, Θ)` — the additive resource ledger, `Σ_i T_i ⊗ f_i(π)` per dimension
  (`T_i` a 12-d cost vector; `⊗` element-wise Q8 coupling, **not** scalar
  multiply).
- `B(H, Θ)` — live budgets (thermal cap, power cap, …), Θ-dependent: a hot
  machine makes wide SIMD *infeasible*, not merely expensive.
- Solved exactly by label dominance over the layered DAG of **legal**
  candidates (RCSP, `kbcir.rcsp.optimize_constrained`); Pareto-optimal plans
  that no weight vector can reach are recovered by `kbcir.rcsp.pareto_plans`.
  All arithmetic is integer/Q8 and deterministic.

**Degenerate case (the scalarized default rail).** With no budgets (B = ∞) and
serial composition (one domain, textual chaining), M reduces to the weighted
sum and selection to the tropical (min,+) shortest path:

```
K_BCIR(G | H, Θ) = min_π  Σ_i  T_i ⊗ f_i(π)  =  min_π  C_H(π, Θ)
```

with `score = w(H,Θ,phase,policy) · (T_i ⊗ f_i(π))`. This degenerate form is
the default rail (`kbcir.realize.optimize`) and the worked-example constants
(vec16, score 7808) are pinned to it; the constrained rail reproduces it
exactly under an unbounded budget. Budget feasibility and scheduled-price
consistency (makespan + overlap_gain = serial) are verifier obligations under
law R9 (`bcir.kbcir.budget`, `bcir.kbcir.scheduled_price`, `-bcir-verify`).

**Temperature (the soft generalization).** The tropical (min,+) selection is the
zero-temperature limit of a log-sum-exp dynamic program:

```
F_T(G | H, Θ) = −T · log Σ_{π ∈ Legal} exp( −score(π) / T )   →   min_π score(π)   as T → 0
```

`F_T` is the Gibbs free energy over realization plans; at `T > 0` it yields a
*posterior over plans* (per-claim marginals, an expected cost vector) and is
**differentiable** — `∂F_T/∂w = E_π[C]`, the expected sufficient statistic — so
the optimizer becomes a learnable layer (`kbcir.softdp`). This is an L2/L3
offline organ (LangRef §13): learning happens at `T > 0`, then anneals and
**freezes** to a `T = 0` integer table for the certified hot path. At `T = 0` it
delegates to `optimize` and is bit-exact; the degenerate-case law (`F_T ≤`
hard score, with equality at `T = 0`) is a verifier obligation under R9
(`bcir.kbcir.soft_select`).

## 3–9. Laws (summary)

- **Module law (§3).** A module is a registry-governed execution universe;
  registries precede claims; plans derive from legal claims; a GEM stream may not
  exist without an originating BCIR plan.
- **Registry-first memory (§4).** Raw pointers are outlawed at the core level.
  `Address = (RID, layout, domain, offset, generation)`.
- **Claim law (§5).** The primitive object is the *claim*, not the instruction:
  `op + resources + contract + phase + cost + verification + ≥1 legal realization`.
- **Phase DAG (§6).** Execution order is a phase graph (acyclic), not textual
  order. A phase may carry an **event source** (`Phase.event`, Part VII A1): a
  non-empty source names the interrupt/event that TRIGGERS the phase — first-class
  asynchronous entry. The EV laws govern it on both rails (`kbcir/events.py`, the
  R3/EV seam in `-bcir-verify`): **EV1** an event phase declares no phase deps
  (hazards + masking order it, never program order); **EV2** the source must be armed
  by an explicit `irq.unmask:<src>` claim in the program flow (enablement is a claim
  over the controller resource, never implicit); **EV3** (the interrupt-context
  ordering seam) a resource written by an event phase may be touched by program
  claims only inside a masked window (`irq.mask:<src>` … `irq.unmask:<src>`) or as a
  `Lane.A` atomic. `event` defaults to `""` and is digest-excluded — the entire
  pre-A1 corpus is untouched (non-disturbance, measured).
- **Lane law (§7).** Lanes are execution-geometry types: `U` unit/stride, `UX`
  cacheline-local, `T` tile, `GGG` gather/scatter (always legal, must be
  minimized), `A` atomic, `H` hazard/provenance.
- **K_BCIR cost (§8).** Cost is *in the IR* — a 12-d `costvec`
  (compute, memory, fabric, sync, compile, thermal, power, reliability, security,
  accuracy, contention, verification). Illegal paths are rejected before scoring;
  Pareto pruning precedes scalar selection; the selected path hydrates GEM.
- **GEM Stream IR (§9).** The StreamPack is the hot artifact; the BCIR graph is
  the dormant semantic artifact. A pack retains provenance and generation tags
  and is rehydrated (patch/repack/replan) on mismatch. Scheduling is
  duration-aware (`bcir.gem.schedule`): EFT waves with locality affinity and the
  bandwidth knee, or the `!bcir.token` DAG. StreamPack v1 is frozen; v2 adds
  pipelining/double-buffer records, v3 adds segment dispatch/channel metadata, and v4 adds
  the per-resource generation vector (R11 per resource, every hydrated pack) under the
  append-only rules in [`BCIR_STREAMPACK_ABI.md`](kernel/BCIR_STREAMPACK_ABI.md).
- **Artifact selection envelope.** BCAB v1 binds a StreamPack to exact standard backend
  payloads and selects by target/feature/manifest/calibration/R12 policy. It is separately
  versioned because it does not change StreamPack or BCIR semantics; see
  [`BCIR_ARTIFACT_BUNDLE_ABI.md`](kernel/BCIR_ARTIFACT_BUNDLE_ABI.md).

### The naked-pointer policy (normative, §4)

C-frontend pointers enter the registry-first model (§4) as pointer *resources*, and every
dereference lowers to a load/store claim carrying a `bounds` strength. The policy is:

- **Known / recoverable extent → checked (`masked`).** An indexed access whose extent the
  frontend can recover — a local/static array's declared shape, or a `malloc`/`calloc`
  element count (a stable name, or a side-effect-free expression snapshotted at the
  allocation) — is promoted `assumed_safe → masked` and carries the `verify=bounds`
  contract (R7), discharged at runtime by the `BCIR_CHK` quarantine guard: transparent
  in-bounds; out-of-bounds, a provenance-recorded quarantine (abort by default; a strong
  override may recover only through the recorded two-truth decide, §14).
- **Unknown naked pointer → `assumed_safe` (trusted).** No runtime check is emitted; the
  access is trusted to land in its allocation.
- **`malloc`/`free` → optional R21 lifetime diagnostics.** Allocation/free events are
  stamped so R21 (§10) surfaces use-after-free / double-free — advisory by default,
  promotable to a fallback/reject verdict (`--r21`,
  [`CFRONT_GUIDE.md`](languages/CFRONT_GUIDE.md)).
- **No silent proof of unknown extents.** BCIR never fabricates a bound it cannot
  recover; the unprovable keeps the `--fallback`/quarantine contract.

Both C-front rails enforce this identically (oracle `lower.py::_access_bounds`/`_bind_extent`,
twin `bcir_cfront.c`; the bounds decision is part of the R13 digest, so a one-rail split
is a hard parity failure). The supported surface and ownership discipline are
[`CFRONT_GUIDE.md`](languages/CFRONT_GUIDE.md) and
[`C_MEMORY_DISCIPLINE.md`](languages/C_MEMORY_DISCIPLINE.md).

## 10. Verifier laws (R1–R25)

R1 registry uniqueness · R2 registry resolution · R3 domain legality ·
R4 phase-DAG legality · R5 hazard legality · R6 lane legality · R7 bounds
legality · R8 cost completeness · R9 plan legality · R10 stream provenance ·
R11 generation validity · R12 lowering legality · **R13 policy provenance** ·
**R14 CIM/PIM dispatch** (PIM only for `reduce.*`) · **R15 DVFS clock** (Q8 ∈
[64,512]; no PIM overclock) · **R16 allocator placement** (L1 ≤ 64 KiB / L2 ≤ 4 MiB) ·
**R17 accuracy contract** (a claim's static Q8-ULP error bound ≤ its declared tolerance;
a long `reduce.*` is bounded by `count` ULP naive but 1 ULP compensated, so a tight
tolerance forces `precision="compensated"`) · **R18 compositional call graph** (every
`kbcir.call` resolves to a `kbcir.func` and the call graph is acyclic — no recursion;
the law-rail form of `compose.plan_composite`'s undefined-callee + recursion rejections).
R14–R18 are first-class `-bcir-verify` laws, dual-rail with
`verify.{verify_cim,verify_dvfs,verify_allocator,verify_accuracy}`. On the oracle the
module's R13 digest is computed once per module revision from one iterative canonical
stream (`provenance.canonical_stream` / `module_identity`, G3) and shared through an
identity-bound API: a verifier handed a `ModuleIdentity` accepts it only when the
module's canonical stream is exactly what the identity describes (`digest_of`) and
recomputes otherwise — `verify_manifest`, `replay` and `reproduces` always recompute,
and the law rail always recomputes from the IR. Since G11 (S1-C) the plan itself has a
byte form, `ExecutionPlanV1` ([`kernel/BCIR_EXECUTION_PLAN_ABI.md`](kernel/BCIR_EXECUTION_PLAN_ABI.md)):
`verify_execution_plan` holds R9 over it (every claim the module declares is stepped once,
in the declared phase and in topological phase order; the placement is what the canonical
dispatch produces from the plan's own step costs -- or, for a plan that states its placement
(header flag bit 0, G19: the exact solver's optimum, minted by `gem.execution_plan.exact_plan`),
a legal phase-barriered placement of those costs, `gem.schedule.placement_violations`:
eligibility, durations, the phase barrier, the hazard edges, one claim at a time per stream,
the makespan), R13 (the plan's `module_hash` and
`target_hash` are this module's and this target's, validated through the identity API),
R11 (the carried generation vector is the live registry's, entry for entry) and R10/R11
across artifacts (the pack is the lowering of its plan — one segment per step with the
step's claim, phase, lane and width — and a pack whose plan carries an older vector is
stale); the freestanding C twin (`bcir_ep_verify`, `bcir_ep_check_generation_vector`,
`bcir_ep_check_pack`) refuses the same bytes. Since G21 a plan is signed by a detached
`PlanStatementV1` ([`kernel/BCIR_PLAN_SIGNATURE_ABI.md`](kernel/BCIR_PLAN_SIGNATURE_ABI.md)):
SHA-256 binds the plan's bytes, its scope, module, pack and certificate, and an Ed25519
signature (RFC 8032) is checked on both rails against a trust store with rotation, revocation and
expiry that admits no small-order key. Since G5 (S1-D) a static memory plan names the
liveness domain its lifetimes live in — topological phase positions, or the canonical
placement's own half-open ticks (`kbcir.static_memory.schedule_intervals`) — and is held to
the placement it is composed with: a phase-liveness plan the placement does not refine is
refused (the report's two-phase alias fixture under the token placement), a schedule-liveness
plan's intervals are recomputed from the placement it is bound to by digest, and the plan
bytes (ExecutionPlanV1 v2) carry the domain and the ticks so the alias law holds by bytes on
both rails; the bounded exact layout behind first-fit records its concurrent-live lower bound,
its gap and its stop reason, which the verifier recomputes under the plan's own budget. R13
additionally
**recomputes** a manifest's digest from its component hashes (byte-identical to
`provenance._digest`) and **cross-checks every component hash** — `m_theta` / `m_policy` /
`m_target` / `m_module` — against the in-IR `kbcir.theta` / `kbcir.policy` (unfolded
base) / `target.capability` / `bcir.module` (`hash_*`), so neither the digest nor any input
identity is taken on trust. Since S0-D the two structural hashes cover every plan-affecting
input: `hash_target` folds the memory hierarchy (`target.capability` `mem_tier_names` /
`mem_tier_values` — the tier names, a channel's own included, and per tier the latency, the
bandwidth and latency Q8 factors and the capacity; absent = the default hierarchy) and `hash_module` folds the claims in their declared order, on both
rails. —
every decision rule in force (gain schedule, cost table) carries a generation
tag and an admitting certificate: a promoted portfolio entry requires its
replay certificate, a calibrated profile must present its frozen table with
matching generation and constants, a regret ledger's books must balance. Rule
swaps are never silent. Encoded as IR via the `bcir.verify.*` op family. The
runnable full set lives in `bcir/verify`, one entry point per correspondence
artifact — `verify(module)` R1–R8(static) and EV1–EV3, `verify_plan` R8–R9
(scope-aware: given the target, Θ and policy it re-derives every step's realized
cost through the planner's own predicate and checks `R(π,Θ) ⪯ B` against a
budget; without the scope it checks candidate membership and coverage only),
`verify_pack` R10–R11, `verify_lowering` R12, `verify_provenance` R13 — and the
MLIR-native `-bcir-verify` pass enforces the structurally checkable form of all
of R1–R25 on the dialect.

**Structural well-formedness and the shared corpus (S0-6).** The structurally checkable
form of R1, R3, R4, R7, R12 and R13 is ONE law on both rails, held to by the shared
structural-law corpus (`bcir/verify/structural_corpus.py`; its generated law-rail projection
`mlir/test/passes/structural_corpus.mlir`). R1 also requires a registry entry to describe a
real extent — positive shape extents, an element count within signed 64-bit, a power-of-two
`align`; an empty shape is an *unknown* extent, which R7 then
cannot check statically. R3's isolated-domain rule: a resource in a device-isolated domain
(MMIO; the memory tiers RAM/HBM/VRAM/CXL/NVM are what a claim stages across) is touched only
by a claim declaring that domain, while such a claim may carry tier operands (the value an
MMIO write stores, the index a register read uses). R4 also
requires phase *identity* — one phase per id, every dependency a declared phase — and every
consumer that orders phases uses the one canonical dependency-first order
(`model.topological_phase_ids` / `canonicalPhaseOrder`). R7 also requires a non-negative
count and offset, a positive `stride_k` and an extent within signed 64-bit. R12 also
requires a first-class integer address (`volatile_load` / `volatile_store` / `atomic_rmw` /
`atomic_cas`) to have the declared target's pointer width, from one triple→width table
(`kbcir.cost.pointer_width` / `pointerWidthOfTriple`; no row below the 32-bit address floor,
so every row admits an address, and the floor itself holds on both rails whatever the
target). R13 holds a manifest's artifact
record to one arity, sorted unique names and a matching `n_artifacts`, refuses a component
hash for an object the enclosing module does not carry, and holds a calibrated capability's
constants to its certificate. The descriptors of the target (`TargetProfile` /
`target.capability`), of the event-transduction layer (`binary.*`, `event.*`, `fsm.*`,
`parse.*`) and of a `gem.conv` validate at construction on both rails under the same rules,
and the MAP/ROP front-ends derive a claim's domain from the resources it touches.

**Device protocol laws (R3-uart; UART slice U1, oracle rail).** A unit that includes a generated
UART-16550 register header (`runtime/c/uart16550_regs.h`, slice U0 of
[`kernel/BCIR_UART_DRIVER_BLUEPRINT.md`](kernel/BCIR_UART_DRIVER_BLUEPRINT.md)) embeds its
placement's `uart_regmap_contract`; the oracle's C front end attests it against the device registry
and holds the unit's register accesses — named by offset, direction and DLAB state, as the device
names them — to five protocol laws under `R3-uart:` (`bcir/frontends/devices/uart_laws.py`): the
DLAB bracket (only DLL, DLM and LCR inside it, straight-line), divisor sanity (never 0; within 3% of
a declared rate), FCR gating, reconfiguration only after an LSR read on every path, and read effects
(a volatile read the plan never merges). They are advisory (`CompileResult.uart_diagnostics`, out
of the frontend verdict like R21) and vacuous on a unit without the contract. The contract's
attestation is on every rail: `-bcir-verify`'s R3-uart clause holds a `bcir.regmap_contract` op to
the registry (its placement, stride, base offset, every register at base + slot × stride, its FCR
reset and reference clock), and `bcir-cc --emit-uart` attests the literal as
`bcir-cfront --emit-uart` does, byte for byte. The five laws' `-bcir-verify` clauses and C-twin
form are the next slice.

**Timing + lifetime laws (R19/R20/R21).** Three further laws over the
register-transfer / naked-pointer-safety tracks. They are driven by *optional*
claim metadata (absent by default, so the entire scalar / C-frontend subset is
unconstrained — the non-disturbance invariant, exactly as R14–R17 are vacuous for
it), now carried on the dialect as the `#bcir.timing` / `#bcir.lifetime` attributes
(`OptionalAttr` on `bcir.claim` / `load` / `store`):

- **R19 (synchronous-timing legality)** and **R20 (clock-domain-crossing)** —
  over the optional `#bcir.timing` block (`model.graph.Timing`, §5.11): a declared
  timing block must be internally consistent — a valid `sync_type`; non-negative
  `latency_cycles` / `setup_hold_margin` / `clock_frequency_mhz`; a synchronous
  claim carries a positive clock; the setup/hold margin fits within the stage
  latency (R19) — and a RAW dependency that crosses clock domains must be
  synchronized (the consumer declares `sync_type='mixed'` or a barriered hazard),
  else it is an unguarded crossing (R20). C source gives a statement's claims a
  timing with the C23 attribute `[[bcir::timing(field = value, ...)]]` (PORT-3),
  on both C front ends, and the C verifier (`bcir_verify.c`) holds both laws in the
  oracle's words (`docs/languages/CFRONT_GUIDE.md`, "Timing annotations").
- **R21 (pointer-lifetime legality: use-after-free / double-free)** — over the
  optional `#bcir.lifetime` annotation (`model.graph.Lifetime`, this §10): walking the
  claim order against the freed set, a read of a freed-and-not-reallocated resource
  is a use-after-free, a `free` of an already-freed resource is a double-free, and a
  write (reassignment / `alloc`) re-validates.

**Fixed-rate streams (GEM+ G23 / G24).** A claim may declare itself an actor of a
synchronous -- or cyclo-static -- dataflow graph with the *optional* `StreamRate`
(`model.graph.StreamRate`): per FIFO resource it reads, the tokens each firing consumes;
per FIFO it writes, the tokens each firing produces and the delays it starts with. Like
`timing` it is absent by default and digest-excluded from R13, so no existing claim, plan or
content address moves. It is **not a legality law**: `kbcir.regions` recognizes a run of
stream claims as an `sdf` region (the repetition vector that balances every FIFO, one live
iteration's schedule, its FIFO bounds) or, when homogeneous with every latency declared, a
`timed` region (the max-plus cycle time, a lower bound on every schedule's period); a run the
dataflow model refuses -- inconsistent rates, deadlock, an open stream -- is an opaque region
naming why, exactly as an affine refusal is. The model lives on the oracle rail
(`kbcir.dataflow`); the law rail carries no stream attribute yet.

**Depth-two loop nests (GEM+ G30).** A claim may declare the 2-D loop nest it is with the
*optional* `LoopNest` (`model.graph.LoopNest`): extents `(R, C)` and, per operand in the
claim's own order (its reads, then its writes), an affine map `(rid, offset, row stride, col
stride)` -- iteration `(i, j)` touches `offset + i * row stride + j * col stride`. Iterations
run in lexicographic order and each reads every operand before it writes any. Like `stream`
it is absent by default and digest-excluded from R13, so no existing claim, plan or content
address moves, and it is **not a legality law**: `kbcir.regions` recognizes the claim as a
`nest` region whose local model (`kbcir.polyhedral.nest_model`) is the exact set of
dependence distances (flow, anti, output) and what they make legal -- interchange iff no
distance has a negative column component, rectangular tiling iff every distance is
non-negative in both, the outer loop parallel iff no dependence is carried by it, the inner
iff none is carried by it. A nest that is malformed, whose maps do not name the claim's
operands, or whose map leaves its resource is an opaque region with the refusal `nest`.
Depth three and beyond, skewing, fusion across claims and symbolic extents are not built; the
law rail carries no nest attribute yet.

**ASN.1 encoding-rule legality (R24).** Over the `bcir.asn1.*` schema operations
(§17's ASN.1 rail and §18's profile, [`BCIR_ASN1_X690_ABI.md`](BCIR_ASN1_X690_ABI.md)). R24 checks the
faults decidable from the **type alone**, before any value exists — which is why they
belong on the law rail rather than in the oracle's encoder: a SET whose components
share a tag is undecodable for every value it could ever hold, and X.680 §24.4/§25.3
say so about the type. The rules: encoding rules must be `der` on a module and on an
`asn1.encode` (X.690 clause 10 + 11 — BER and CER leave the octets to the sender, and
BCIR digests what it emits); a module OID must be well-formed under X.690 §8.19.4
(root arc 0–2, second arc 0–39 beneath arcs 0 and 1); a universal tag number must be
assigned by X.680 Table 1 (0, 15 and 37+ are reserved); a primitive names a universal
tag and a constructor does not; a `sequence_of`/`set_of` names an element type and
nothing else does; component tags within a type are distinct; OPTIONAL and DEFAULT are
exclusive (X.680 §25.5) and a DEFAULT carries its value (needed for §11.5's omission);
a SET does not mix tagged and untagged components (it is order-free on the wire, X.690
§8.11.2); a `strict_der` or `strict_canonical` decode does not also declare it accepts
a non-canonical syntax, and `strict_der` is not claimed outside X.690; a
`bcir.asn1.transcode` emits a canonical target, does not transcode a syntax to itself,
and reads a canonical source when it claims `preserve_value`; and an
`asn1.projection` is marked **additive** — a projection that replaced a frozen wire
format would invalidate every digest taken over the native octets, so the IR refuses to
express one. Vacuous for IR with no `bcir.asn1.*` operation (the non-disturbance
invariant R14–R25 also hold to). Oracle twins: `asn1.schema` and `asn1.der`.

`#bcir.asn1_rules` names **every transfer syntax the repository speaks** — the X.690
three, X.691's four PER variants, X.696's OER/COER, X.693's XER/CXER, and X.697's JER
plus BCIR's canonical JER profile. It is one enum rather than a (family, profile) pair
of attributes, because a transfer syntax is what a peer either speaks or does not;
family, canonicality and PER alignment are **derived** from it in `BCIRDialect.cpp`, so
no two attributes can disagree about one syntax. `ber`/`cer`/`der` keep integer values
0/1/2, so the extension is additive and pre-existing artifacts are unaffected.

R24's emission law is stated over the derived predicate: **BCIR emits only a syntax
whose octets are a function of the abstract value**, because it digests what it emits.
DER is the X.690 member of that set; CANONICAL-PER, COER, CXER and BCIR's canonical JER
are the others. `cer` fails it despite its name — X.690 §9.1 makes the indefinite length
form mandatory for constructed CER encodings, so a CER artifact is not byte-stable.
`strict_canonical` is the family-neutral spelling of `strict_der`, which R24 now holds
to X.690. `bcir.asn1.transcode` names one value in two syntaxes.

The law has no operation for JER's encoding instructions yet, nor for the identity of a compiled
descriptor ([`BCIR_ASN1_JSON_ROADMAP.md`](BCIR_ASN1_JSON_ROADMAP.md) §5.3). The oracle holds the first to
X.697 (§17.2), and hashes the second (§17.5).

**X.692 ECN encoding-definition legality (R25).** Over the `bcir.ecn.*` operations. A
`bcir.ecn.module` holds what an encoding definition module says of one encoding object set:
encoding classes assigned from built-in ones (clause 16), one §16.5 concatenation structure
whose textual order is the transmission order, and the encoding objects of the set. The oracle
twin is X.692's codec ([`ecn_defined.py`](../bcir/asn1/ecn_defined.py) with `ecn_spec.py` and
`ecn_plan.py`): for each rule `test_asn1_ecn_law_parity` has the fixture that trips the law and
a text in the notation that the codec refuses for the same reason, or the reason why the
notation cannot write what the IR can.

R25 exists for a sharper version of R24's reason. An encoding definition module is written
once and applied to *many* types, so a fault that only fires on the right value can sit in one
indefinitely. Every rule below is a statement about the specification, decidable with no value
in hand: §9.5.2's one object per class in a set; §21.11.5's Comparison required by the last
three range conditions and forbidden to the first five; §22.2.2.2's `ALIGNED TO ANY` requiring
a start pointer; §22.8.2.2's `USING` present **if and only if** the determination is not
`not-needed`, with §22.8.2.3 and §22.8.2.5 confining each transform list to one determination;
§22.12.2.3, §22.12.2.2 and §21.14.5 on the unit a bit reversal divides, which may be the
repetitions of a repetition space but not for a reversal by halves; §23.7.2.4's one of
`IF`/`IF-ALL`/`ELSE`; §23.7.2.7's `subtract:lower-bound` only under a condition that
guarantees a lower bound; §22.1.2.8's `REPLACE STRUCTURE` forbidding `INSERT AT HEAD` and
requiring `ENCODED BY`; `REPLACE STRUCTURE` excluding every other group (§23.1.2.2 and its kin
in each category), which a replacement of components does not; and Annex C.1's governor for
each kind of dummy parameter, for a value the type of a class's field (§17.2.4) and never a
type alone. Negative fixtures are in `mlir/test/passes/verify_ecn.mlir`, one per rule, with
positive modules, the frame header first, so an over-firing law is caught too.

The bit-level *values* — patterns, widths, transform operands — stay in the oracle, for the
same reason the ASN.1 ops carry a type's shape and not its values: "this pattern is 0101" is
not a proposition that can be false. What the IR holds is every property whose *combination*
with another property can be.

**Shape + dtype laws (R22/R23) — the D2 promotion.** The E3–E6 `check_*` validators'
"structurally valid tensors" guarantee, made law over the `gem.*` tensor claims:

- **R22 (shape consistency)** — a producer→consumer **gem seam** hands over one
  tensor, so both ends must agree: on the MLIR rail, a `gem.activation` adjacent to a
  `gem.matmul` (the fusion contract) must declare a shape extent equal to the matmul's
  `m*n`; on the oracle rail, `verify.verify_shape` checks the written→read `count`
  handover between gem claims. Spec-level shape/extent/kind rules from the E3–E6
  checkers ride the same number via `verify.verify_ml_spec`.
- **R23 (dtype compatibility)** — the dtype handover at a gem seam: an activation
  epilogue adjacent to a `gem.conv` / `gem.attention` must declare the producer's
  dtype; the E3–E6 quarantine dtype rules (a transcendental needs `f32`) ride the
  same number at the spec level (`verify_ml_spec`). The model-rail `Claim` carries no
  dtype, so structural R23 is MLIR-side by design.

Both are **vacuous by default** (no gem seam / no spec checked — the whole scalar /
C-frontend corpus is untouched), with negative `-verify-diagnostics` cases in
`mlir/test/passes/verify_shape_dtype.mlir` and the oracle suite in
`bcir/tests/test_shape_dtype_laws.py`.

The same R22/R23 adjacency discipline extends to the **rung-5 LLM decode ops**
(open-weight ladder §7.4: `bcir.gem.embedding`, `bcir.gem.rmsnorm`, `bcir.gem.rope` —
the law-rail records of the rung-3 reference decoder's stages). Op-level laws:
positive extents everywhere; `gamma_len == dim` on the normalizer; RoPE's `dim` must
be **even** (the rotation pairs channels `2k/2k+1`); rmsnorm/rope are `f32` (their
sqrt/cos/sin ride the trusted libm edge — the attention-softmax quarantine rule).
Seam laws: an `embedding → rmsnorm` pair must agree on the gathered extent
(`rows*dim == n_ids*dim`, R22) and hand the dtype over (R23); a `rope → attention`
pair must agree on the head width (`d_k == rope dim`, R22 — a mismatch means the
rotation straddled head boundaries) and the dtype (R23). Vacuous with no adjacent
pair; negatives in `mlir/test/passes/verify_llm_ops.mlir`; oracle twin
`bcir/frontends/models/decode.py` (`decoder_layer_reference` composes exactly this
chain).

The rung's remaining ops complete the same discipline: **`bcir.gem.gqa_attention`**
(grouped-query attention — `n_heads` query heads over `n_kv_heads` shared K/V heads;
`n_kv_heads == n_heads` is plain MHA) and **`bcir.gem.kv_cache`** (the per-layer,
per-kv-head roped K/V row store; `capacity = 0` is the unbounded reference posture).
Op-level laws: `n_kv_heads` must divide `n_heads` and sit in `[1, n_heads]` (GQA
shares **whole** head groups — the constraint `DecoderSpec` enforces oracle-side);
GQA is `f32` (its softmax rides the libm edge); a nonzero-capacity cache refuses
`pos > capacity` (the paged-serving over-fill lie). Seam laws: a
`rope → gqa_attention` pair rides the plain-attention `d_k` handover (R22) + dtype
(R23); a `kv_cache → gqa_attention` pair must agree on the shared head geometry
(`n_kv_heads` and `d_k`, R22) and the dtype (R23). Oracle twins:
`gqa_attention_reference` and `KVCache`/`decode_with_kv_cache` (bit-for-bit against
naive recompute); C twins: `runtime/c/bcir_decode.c::bcir_gqa_attention` /
`bcir_gqa_attention_row` (the cached row is the full recompute's last row **bitwise**,
one shared kernel path).

The **driver-seam hardening laws** (Phase D, the D-R rules) ride the same numbers:
**`bcir.device_manifest`** is the static hardware schema (D-R1) — bank names/tiers/
capacities/native tiles + the row-major Q8 interconnect distance matrix, verified
internally consistent (parallel arrays; positive capacities/tiles; a square,
zero-diagonal, positive-off-diagonal, **symmetric** distance matrix — an interconnect
is a metric). The seam law: a `gem.matmul` adjacent to a manifest must submit tiles
that are **multiples of the device's native tile** (R22 — a 15×15 tile against a
16-native device is runtime fragmentation, refused at compile time). Discovery is
veto-not-steer by construction: no adaptive re-planning op exists. Oracle twins:
`kbcir/device_manifest.py` (`check_device_manifest`, `check_strided_view`,
`check_bank_moves` — memory-tier crossings need an explicit `mem.move.*`; MMIO exempt,
its ordering is the R3 rail — and `probe_agree`); negatives in
`mlir/test/passes/verify_device_manifest.mlir`.

R19/R20/R21 are **first-class `-bcir-verify` MLIR laws**, dual-rail with the
oracle's `verify.verify_timing` / `verify.verify_lifetime` (run through
`verify.verify_smart_lowering` alongside R14–R17 and R22), each with a negative
`-verify-diagnostics` case in `mlir/test/passes/verify_timing_lifetime.mlir`, so the
generated status ([`STATUS.md`](STATUS.md)) now reports the first-class set as
**R1–R25**. R21 detection runs on both driver rails; it is *advisory* by default
(surfaced, never gates), and the `bcir-cc` / `bcir-cfront` drivers expose a `--r21`
policy — `advisory` (default) · `fallback` (route the unit to the LLVM backend,
exit 2) · `reject` (a hard verify error, exit 1) — so a detected use-after-free /
double-free can gate the production compile, with the two rails drawing the same
exit code (the parity gate in `tools/c/check_runtime.sh`). Remaining pointer-safety work
is the bounds-promotion of array parameters under a dominating-bound proof and the
offline ML policy table.

**Volatile & atomic ordering are structural.** A
volatile-qualified access is a first-class **`volatile` qualifier on the claim rail**
(`Claim.volatile` / the MLIR `is_volatile` claim attr — distinct from
`bcir.volatile_load/store`, the lowered integer-address MMIO accessors), not a
resource string tag: **R5 requires an ordered (atomic/barriered) hazard on a volatile
claim**, and the optimizer fences it exactly like `barriered` (`bundle._conflict` /
`-bcir-bundle` never reorder or bundle across it). The C frontend stamps it on every
MMIO access (`domain=MMIO, hazard=barriered, volatile=true`), so the law holds by
construction; the qualifier is digest-excluded (R13) and false by default
(non-disturbance). Atomic RMW/CAS are likewise **first-class MLIR ops** —
`bcir.atomic_rmw` (`add|sub|xor|exchange`) and `bcir.atomic_cas` (strong/`weak`) —
carrying the existing `#bcir.mem_ordering` attr (absent = `seq_cst`; a CAS derives
its failure ordering by the LLVM strongest-failure rule) and lowering to
`llvm.atomicrmw` / `llvm.cmpxchg`, lifting the cfront `c.atomic.*` / `c.c11atom.*` /
`c.cmpxchg.*` opcode-string claims into structures the ordering law sees
(`atomic_ops*.mlir`, `verify_volatile.mlir`, `test_volatile_atomic_law.py`). The
remaining Phase 2 areas — indirect-call callee type+effect, pointer
extent-provenance, the ABI contract op — are the next increments.

**Barriers are first-class ordering edges (ASM3b).** A `barriered`-hazard claim is
not only un-reorderable itself — it *fences other claims*. No claim may be reordered
across a barrier, and a producer→consumer pair spanning one does **not** receive the
deforestation (fusion) cost discount. This is enforced in the optimizer, not the
verdict laws: `bundle._conflict` treats a barriered claim as conflicting with every
other claim (so `find_bundles` / `_legal_reorder` never move a claim past it), and
`realize.fused_candidates` skips the ×0.75 memory deforestation factor when the
consumer is barriered or a shared operand was produced by a barriered producer (the
fence forces the intermediate to materialize). The MLIR cost model
(`BCIRCostModel.h::fusedColumns`) mirrors the discount-skip **byte-for-byte** — an
oracle/MLIR divergence here would be an R13 breach — pinned by
`mlir/test/passes/cost_model_barrier.mlir`. The scope is **every** `barriered` claim:
memory fences, MMIO loads/stores, port-I/O, and volatile/`"memory"`-clobber inline
asm. This is a **structural** property, **not** a new verdict R-law (barriers stay
off the legality value-path); `verify.verify_barrier_ordering` checks a realized plan
respects the fence, *advisory* and out of the frontend verdict like R21. It is a safe
no-op on any module carrying no barriered claim.

**Order-parameterized memory fences (SEG6.1).** The cfront recognizes the
memory-fence intrinsics and lowers them to `barriered` `BARRIER` claims whose
**kind** rides the op string — `c.fence` (full / seq_cst), `c.fence.acquire` (load
fence), `c.fence.release` (store fence) — which `emit.py` realizes as the per-ISA
hardware barrier behind `--target` (x86 `mfence`/`lfence`/`sfence`; aarch64 `dmb
ish`/`ishld`/`ishst`; riscv64 `fence rw,rw`/`r,rw`/`rw,w`). The order-taking forms
`__atomic_thread_fence(order)` (GCC/Clang) and `atomic_thread_fence(order)` (C11
`<stdatomic.h>`) now **parse their `memory_order` argument** and route to the kind it
implies, recognizing both the C11 `memory_order_*` constants and the GCC `__ATOMIC_*`
macro spellings (which share the integer values relaxed=0, consume=1, acquire=2,
release=3, acq_rel=4, seq_cst=5): `acquire`/`consume` → `c.fence.acquire`, `release`
→ `c.fence.release`, and `seq_cst`/`acq_rel`/`relaxed` — plus any **non-constant** or
unrecognized order — fold conservatively to the full `c.fence` (a stronger fence never
under-synchronizes, so the fold is sound and never crashes the lowering). The
`acquire`/`release`/`seq_cst` orderings carry end-to-end to the MLIR `BCIR_MemOrdering`
enum and lower to `llvm.fence acquire`/`release`/`seq_cst`
(`mlir/test/passes/memory_ordering.mlir`); the BCIR↔LLVM ordering map is the identity
mirrored by `bcir/lower/memory_model.py`. The full-fence op string stays the
backward-compatible `c.fence` so the existing `__atomic_thread_fence(5)` /
`__sync_synchronize` claims are unchanged.

**C-twin dual-rail fence parity (SEG7).** The byte-identical C reimplementation
(`runtime/c/bcir_cfront.c`) that backs the dual-rail digest parity gate mirrors the
SEG6.1 *lowering* exactly: the order-taking forms route the fence **kind** by the first
argument's order (an unshadowed `memory_order_*` / `__ATOMIC_*` name resolves to an int
const claim identical to a same-valued literal, with the same env→func→constant shadow
precedence as the oracle), so the dual-rail **digest** now covers `acquire`/`release`/
`seq_cst` symmetrically — verified by the extended `runtime/c/cfront_atomic.c` corpus
under `bcir/tests/test_c_cfront.py` / `tools/c/check_runtime.sh`. The C twin re-emits
**portable** C (`__atomic_thread_fence(__ATOMIC_ACQUIRE/RELEASE/SEQ_CST)`); the per-ISA
fence asm is Python-only by design, so the C twin carries no per-ISA emit.

## 11. Rewrite laws (the building-blocks engine)

Lane promotion (`GGG→UX→U(k)→U`), tile formation, layout (`AoS→SoA→AoSoA`),
prefetch introduction, GGG quarantine. A rewrite is legal **only if** it does not
increase the selected K_BCIR cost (or strictly improves legality) and the module
still passes R1–R12. Encoded via `bcir.opt.*`.

The **composition** engine that applies them is an e-graph / equality saturation
(`kbcir.egraph`, `bcir.egraph.extract`) — the realization of the liked/unliked-pair
model. **Liked pairs** are e-classes: an atom or a shared subexpression is a class
(the identity `a = a`, the memory module), and hashconsing finds common
subexpressions for free (CSE). **Unliked pairs** are operators and the rewrites
they enable: a rewrite proves two forms equal and *merges* their classes
(congruence closure), folding an unliked result toward a simpler liked attractor
(`x+0→x`, `1+1→2`, `a*b+a*c→a*(b+c)`). **Resolution** `Res(·)` is one round of
rewriting + congruence rebuild; **extraction** picks the min-cost representative
per class. Because extraction returns the minimum, the optimized cost is always
≤ the input cost — an R9 obligation.

**The Axiom of Memory Modules — `a = Lim(Res(U))`.** Resolution is *monotone* (a
merged class never un-merges) over a *bounded* lattice (finitely many e-nodes
under a terminating rule set), so by Knaster–Tarski/Kleene the iteration
`Res^k(U)` converges to a least fixpoint

```
Lim(Res(U)) = Res^∞(U) = the smallest X with Res(X) = X      (≡ saturation).
```

A **memory module** is the extraction of that fixpoint, *frozen* and
*generation-tagged*: `memory = Extract(Lim(Res(U)))` (`kbcir.memory`,
`bcir.kbcir.memory_module`). The **admissibility law** (the fixpoint witness) is
the bridge from the e-graph engine (§11) to the provenance spine (§13): an
artifact may be frozen into a generation **only if** resolution reached its
fixpoint —

```
saturated == True   ⇒   admissible as memory.
```

A *budget cutoff* is a partial `Res^k(U)`, `k < ∞`; freezing it pins a
non-canonical, still-improvable representative as "memory," and because a cutoff
is budget/order dependent while the fixpoint is canonical (confluence), two runs
that cut off differently need not agree — breaking the determinism the manifest
depends on. Idempotence `Res(Lim(Res(U))) = Lim(Res(U))` makes a memory module
its own attractor — the `a = a` identity at module scope — so re-resolving a
frozen module reproduces it; the verifier exploits this for tamper-evidence
(`verify.verify_memory` independently re-resolves rather than trusting the
recorded witness, the analog of `verify_manifest` recomputing the digest).
Witnessed by R13.

Nothing is globally immutable: a liked pair holds *within* a generation; across
generations it is an unliked pair resolved by rehydration, and the provenance
manifest pins identity. A frozen memory module's generation + content fingerprint
chain into that manifest (`manifest_for(..., memory=…)`), so an admissible
(saturated) extraction is itself part of a plan's commit hash.

**`bcir.gem.autodiff` — the closed-set autodiff DAG as a law object (B3).** The
same content-addressed / hash-consed machinery underwrites a *differentiable* DAG:
B3 (`bcir/kbcir/autodiff.py`) models reverse-mode AD as local backward rewrites
over an expression DAG built from a **closed vocabulary**
`{const, var, neg, add, sub, mul, div, dot, select}` (`autodiff.CLOSED_SET`,
derived from `_ARITY` as the single source of truth). The closure property —
differentiating any expression in that set produces a gradient DAG that stays in
the *same* set, no foreign op kind ever appears — is what lets the MLIR law rail
carry the forward DAG as a **first-class serialized op** with a fixed-vocabulary
verifier. `bcir.gem.autodiff` is an attribute-carrying (no-SSA-operand) plan op,
exactly like the sibling `gem.matmul`/`activation` plan records. It serializes one
hash-consed forward `Tape` as **parallel per-node arrays** (the node count =
`opcodes.size()`):

- `n_inputs` — the number of `var` leaves (function inputs);
- `opcodes` — per node, the op kind as a fixed code (`0=const 1=var 2=neg 3=add
  4=sub 5=mul 6=div 7=dot 8=select`, mirroring `_ARITY`'s order);
- `arities` — per node, its operand count (fixed by `_ARITY` except the **variadic
  `dot`**, an even `2k` operands carried per node);
- `arg_base` + `args` — the flattened operand node-indices; node `i`'s operands are
  `args[arg_base[i] : arg_base[i]+arities[i]]`;
- `consts` — per node a payload: a `const`'s integer value, a `var`'s input slot in
  `[0, n_inputs)`, or the `-1` sentinel for a non-leaf;
- `output` — the result node index.

Its verifier (`hasVerifier`) is the **closed-set law** — the op-level structural
well-formedness check the sibling gem ops run inline, **not** a new
globally-numbered R-law: (1) *closed vocabulary* — every opcode is in
`{const..select}` (a foreign code is rejected, the law the closure proof
underwrites); (2) *arity* — each node's operand count matches `_ARITY` (the
variadic `dot` carries an even `2k` arity); (3) *DAG / index bounds* — every
operand index references a **strictly earlier** node (`< i`, guaranteeing
acyclicity + topological order; no forward / out-of-range refs), a `var`'s slot is
in `[0, n_inputs)`, and `output` is a valid node index; (4) *payload consistency* —
a leaf carries a payload, a non-leaf the `-1` sentinel, and the parallel arrays are
equal length with `args` holding exactly `sum(arities)` operands. (Phase 2a: the op
+ verifier + round-trip only; the lowering/cost pass is a follow-up. The op carries
the DAG *structure* — op/operands/leaf-slot — with the `const` value as an integer
payload; a float `const` value is out of scope for this structural law object.)

**`bcir.asm` — verbatim inline assembly as a law op (ASM1, SEG8.1).** GNU extended
inline asm (`__asm__`/`__asm__ __volatile__`) is a **trusted opaque effect edge**: on
the cfront rail it is the `c.asm:` / `c.asm.volatile:` claim
(`bcir/frontends/cfront/lower.py::_asm_stmt` + `AsmInfo`); `bcir.asm` is its
**MLIR-rail twin**, closing the gap where inline asm was cfront-only (the MLIR rail had
`bcir.barrier` for fences but nothing for inline asm). It carries the assembly
**verbatim** (ISA-neutral pass-through), the closest sibling op being `bcir.barrier` —
a `"memory"`-clobber / `volatile` form is an ordering fence. Fields (mirroring
`AsmInfo`):

- `asm_template` — the asm template string in the user's (cfront/C source) **GCC operand
  syntax** (e.g. `"mfence"`, `"movl %1, %0"`). The lowering **translates** the GCC operand
  syntax to LLVM-IR `$`-syntax before storing it on `llvm.inline_asm` (`%%`→`%`,
  `%<letter><N>`→`${N:<letter>}`, `%<N>`→`$N` incl. multi-digit, a literal `$`→`$$`; exotic
  `%[name]`/`%P`/`%=` are **rejected** at lowering with a clear diagnostic), since a verbatim
  GCC `%w1` fails `llc: invalid register name`. Named `asm_template`, not `template`, since
  `template` is a C++ keyword the ODS-generated accessors would collide with;
- `is_volatile` — a `__asm__ __volatile__` (a side-effecting edge that must not be
  DCE'd); the lowering *always* marks `has_side_effects` (asm is conservatively
  side-effecting), so this records the source spelling for round-trip;
- `out_constraints` / `in_constraints` — the per-operand constraints, each output
  already an output constraint (e.g. `"=r"`), each input a plain constraint (e.g.
  `"r"`, `"Nd"`);
- `clobbers` — the clobber list, **bare** (e.g. `"memory"`, `"cc"`); the lowering
  renders each as a `~{...}` constraint **entry** (LLVM has no separate clobber field);
- operands `$args` are **outputs-then-inputs** in the cfront SSA order (the first
  `out_constraints.size()` operands are the output lvalue SSA values); results
  `$results` are one per output constraint.

Its verifier (`hasVerifier`) is the op-level structural well-formedness check (**not** a
new globally-numbered R-law): `args.size() == out_constraints + in_constraints` and
`results.size() == out_constraints`. The lowering (`-convert-bcir-to-llvm`) emits
`llvm.inline_asm` — a **single** LLVM constraint string built as the out constraints,
then the in constraints, then each clobber as a `~{<clobber>}` entry, all comma-joined
(e.g. outs `["=r"]`, ins `["r"]`, clobbers `["memory"]` → `"=r,r,~{memory}"`),
`has_side_effects`, default (AT&T) dialect. The LLVM `call asm` operand list is the
**input operands only** (a write-only `"="` output is the *result*, never an asm-call
argument), so the lowering passes `args[out_constraints.size():]`. **Lowering scope (the
first slice):** 0 or 1 result, write-only `"="` outputs; a multi-output asm (LLVM
returns a struct needing `extractvalue` unpacking) and read-write `"+"` outputs are a
follow-on (SEG8.x) — the lowering rejects `results.size() > 1` **and** any `"+"`
out-constraint with a clear diagnostic rather than shipping wrong/invalid LLVM. (A `"+"`
output is read-write, not a `"="` result: it lowers to `llvm.inline_asm … "+r,r" %x :
(i32) -> i32`, which opt/llc reject — *“inline asm without outputs must return void”* —
so the full `"+"` handling, the tied input + matching constraint, is the same SEG8.x
follow-on.) This establishes the `llvm.inline_asm` lowering the **SEG8.2** port-I/O op
(`bcir.portio`, per-ISA x86 `in`/`out` emitted *as* inline asm) reuses. The lowering is
**assemble-checked** end-to-end (one coherently resolved `mlir-translate` / `llc`
toolset, ending in `llc -filetype=obj`), not just FileCheck text. (Tests:
`mlir/test/passes/inline_asm_roundtrip.mlir`, `inline_asm.mlir`,
`inline_asm_verify_neg.mlir`, `inline_asm_lower_neg.mlir`,
`asm_lowering_smoke.mlir`.)

**`bcir.portio` — x86 port-mapped I/O as a law op (ASM2, SEG8.2).** The x86
`in`/`out` instructions (port-mapped I/O) are a **trusted opaque effect edge**: on
the cfront rail this is the `c.portio.in.{b,w,l}:` / `c.portio.out.{b,w,l}:` claim
(`bcir/frontends/cfront/lower.py::_portio` + `emit.py::_portio_stmt`); `bcir.portio`
is its **MLIR-rail twin**, **reusing** the `llvm.inline_asm` lowering `bcir.asm`
established (SEG8.1) — port I/O *is* x86 inline asm. Port I/O is volatile + ordered
(barriered), off the legality value-path, and **x86-only** (ARM/RISC-V have no port
I/O, only MMIO; the cfront claim raises an honest diagnostic on a non-x86 target).
Fields:

- `direction` — `in` (a READ: the port is the input, the read value is the result) or
  `out` (a void WRITE: value-then-port are the inputs, no result), an `#bcir.port_dir`
  enum mirroring the cfront `c.portio.in.*` / `c.portio.out.*` suffix;
- `width` — the access width in **bits**, one of `{8, 16, 32}` (verifier-checked),
  mapping to the GCC operand-size modifier **b=8 / w=16 / l=32** (the cfront `{b,w,l}`
  suffix);
- operands keyed off `direction`: `in` takes **one** operand `$port`; `out` takes
  **two**, `$value, $port` (value first — the Linux `out(value, port)` order);
- results keyed off `direction`: `in` produces **one** result (the read value); `out`
  produces **none**.

Its verifier (`hasVerifier`) is the op-level structural well-formedness check (**not**
a new globally-numbered R-law): `width ∈ {8,16,32}`; `in` ⇒ one operand + one result;
`out` ⇒ two operands + zero results; the in-result / out-value integer width equals the
op width (`i8`/`i16`/`i32`) and the port is an integer. The lowering
(`-convert-bcir-to-llvm`) selects the x86 template from `(direction, width)` in
**LLVM-IR operand syntax** (verified to assemble via `llc` to `inb %dx,%al` etc.) —
`in`: `inb ${1:w}, ${0:b}` / `inw ${1:w}, ${0:w}` / `inl ${1:w}, ${0:k}`; `out`:
`outb ${0:b}, ${1:w}` / `outw ${0:w}, ${1:w}` / `outl ${0:k}, ${1:w}`, where the
accumulator is `${0:b}`/`${0:w}`/`${0:k}` (al/ax/eax) and the port is `${1:w}` (the
16-bit `dx`) — and emits `llvm.inline_asm` via the **same generic attribute-list builder**
as `bcir.asm` (so it compiles identically on LLVM-20 and the CI's LLVM-22, where the
positional `InlineAsmOp` builder gained a `tail_call_kind` parameter). The constraint
string is `"={ax},N{dx}"` for `in` (output `={ax}`, then input `N{dx}`; the call operand
is the port only — the `={ax}` output is the *result*) and `"{ax},N{dx}"` for `out` (two
inputs `value, port`, no output). The **fully-qualified register names** are what LLVM’s
x86 backend needs: cfront’s GCC `%w1`/`=a,Nd` spellings are correct on the C→clang path
but `llc` rejects them on this MLIR→LLVM path (*“invalid register name”* / *“couldn’t
allocate output register”*) — clang’s frontend does the `%b0`→`${0:b}`, `=a`→`={ax}`,
`Nd`→`N{dx}` translation, which the frontend-less MLIR rail emits directly. `has_side_effects`
is **always** set (port I/O is volatile, never DCE'd/reordered — like the cfront
`__volatile__`). The lowering is **assemble-checked** end-to-end (one coherently resolved
`mlir-translate | llc` toolset), not just FileCheck text. Like `bcir.asm`, it does
**not** need the Python oracle's MLIR emitter to produce it yet (the oracle→MLIR wiring
is a later increment).
(Tests: `mlir/test/passes/portio_roundtrip.mlir`, `portio.mlir`, `portio_verify_neg.mlir`,
`asm_lowering_smoke.mlir`.)

**`bcir.volatile_load` / `bcir.volatile_store` — first-class MMIO on the law rail
(SEG8.2 / D1.2).** A memory-mapped device-register access is an **ordered volatile**
read/write. On the cfront rail this is a `volatile`-qualified register: the resource is
marked `domain=Domain.MMIO, access="volatile"` (`bcir/frontends/cfront/lower.py`) and
`emit.py` renders the ordered volatile access `*(volatile T *)(ptr + off)`. Until now the
MLIR rail carried MMIO only as the `Domain.MMIO` **enum value** on a claim/resource, with
device access riding the barrier/hazard machinery; these two ops make the MMIO **accessor**
first-class, as it already is in cfront emit. They are the **lowered** accessor — the
post-bounds-check device access — so they take the resolved integer register **address**
(mirroring the cfront emit `*(volatile T*)(intaddr)`); the RID/extent/bounds contract (R3)
stays at the `bcir.claim`/`bcir.load` layer, exactly as in cfront (the claim carries the
isolation law; the emit is a raw ordered volatile access).

- `bcir.volatile_load $addr : iN -> T` — `$addr` is the device-register address (a
  **signless integer**, e.g. an `i64` physical address); the result `$value` is the
  register's natural width (`i8`/`i16`/`i32`/…).
- `bcir.volatile_store $value, $addr : T, iN` — the void counterpart.

The lowering (`-convert-bcir-to-llvm`) emits `llvm.inttoptr $addr` to an opaque
`!llvm.ptr` then a **volatile** `llvm.load` / `llvm.store` (`volatile` set via the generated
setter, not a positional builder arg, so it is stable across LLVM-20 and the CI's LLVM-22).
`volatile` is **always** set — a device read/write must never be elided, duplicated, or
reordered with other volatile accesses (the MMIO guarantee, matching the cfront `volatile`).
The verifier requires `$value` to be a **scalar** hardware-register type (an integer or
float — a vector/index/struct device register is rejected) and `$addr` to be an integer of
at least **pointer width (≥ 32 bits)** so a too-narrow address is not silently zero-extended
into the device pointer (the oracle's `verify_address_width` refuses the same floor). Like `bcir.asm`/`bcir.portio`, the oracle→MLIR wiring is a later
increment. (Tests:
`mlir/test/passes/volatile_mmio_roundtrip.mlir`, `volatile_mmio.mlir`,
`volatile_mmio_verify_neg.mlir`.)

**`bcir.creg_read` / `bcir.creg_write` — x86-64 control-register access (boot/CPU-state
asm edge, D1.3).** Reading/writing a control register (`CR0`/`CR2`/`CR3`/`CR4`/`CR8`) has
no C value-semantics — it is the **irreducible-assembly** tier (a trusted opaque effect
edge, like `bcir.asm`/`bcir.portio`). **Unlike** those two, it has **no cfront dual-rail
twin** (the cfront rail expresses control-register access only as a raw `c.asm` blob), so
the template is authored **directly in LLVM-IR inline-asm syntax** (`$0` operand,
single-`%` register) — empirically the exact form clang emits for
`__asm__("mov %%cr3, %0" : "=r"(v))`. (`bcir.asm` and `bcir.portio` carry GCC operand
syntax and the lowering **translates** it to this LLVM-IR `${N:mod}` form; the creg
templates, having no cfront dual-rail twin, are simply authored in the LLVM-IR form
directly. All three are now **assemble-checked** through `mlir-translate | llc`, not just
FileCheck text.) x86-only.

- `bcir.creg_read <crN> -> i64` — `reg` is a `#bcir.ctrl_reg` enum
  (`cr0`/`cr2`/`cr3`/`cr4`/`cr8`); the result is the 64-bit register value (control
  registers are 64-bit in long mode, verifier-enforced).
- `bcir.creg_write <crN>, $value : i64` — the void counterpart.

The lowering (`-convert-bcir-to-llvm`) emits `llvm.inline_asm has_side_effects` with
`"mov %<crN>, $0"`, `"=r,~{memory}"` for a read (returns `i64`) and `"mov $0, %<crN>"`,
`"r,~{memory}"` for a write (no result). The `~{memory}` clobber is carried on **both** the
read and the write: a control register reflects/controls the live memory system — a `CR3`
write reloads the page tables and flushes the TLB, `CR0`/`CR4` toggle paging/protection, and
a `CR2`/`CR3` *read* observes that live state — so each access is an **ordering point** vs
ordinary memory ops (`has_side_effects` alone only orders vs other side-effecting asm, not vs
plain loads/stores). `has_side_effects` is **always** set (a control register is not a pure
value: `CR2` holds the faulting address, `CR3` the live page-table base). Built via the
**same generic attribute-list `InlineAsmOp` builder** as `bcir.asm` (LLVM-20/22 stable).
(Tests: `mlir/test/passes/creg_roundtrip.mlir`, `creg.mlir`, `creg_verify_neg.mlir`.)

**`bcir.msr_read` / `bcir.msr_write` — x86-64 model-specific-register access (boot/CPU-state
asm edge, D1.4).** The same Tier-1 trusted-opaque-edge family as `bcir.creg_*` (no C
value-semantics, **no cfront dual-rail twin** — the cfront rail expresses MSR access only
as a raw `c.asm` blob — so the template is authored directly in LLVM-IR inline-asm syntax).
**Unlike `creg`**, the register is **not** an enum but a **runtime index** (`rdmsr`/`wrmsr`
select the MSR numbered by `ECX`), and the 64-bit value is **split across `EDX:EAX`**
(high:low). x86-only.

- `bcir.msr_read $index : i32 -> i64` — `index` is the MSR number (placed in `ECX`); the
  result is the 64-bit MSR value.
- `bcir.msr_write $index, $value : i32, i64` — the void counterpart.

The lowering (`-convert-bcir-to-llvm`) keeps the op surface a **clean 64-bit register** (the
`EDX:EAX` split is an ISA detail of `rdmsr`/`wrmsr`, not part of the op contract): a read
lowers to a **multi-output** `llvm.inline_asm has_side_effects "rdmsr", "={ax},={dx},{cx},
~{memory}"` returning `!llvm.struct<(i32, i32)>`, then **reassembles** the i64 as
`(zext hi) << 32 | zext lo` (the kernel `native_read_msr` idiom); a write **splits** the i64
into its low/high halves (`trunc` / `lshr`+`trunc`) and feeds `llvm.inline_asm
has_side_effects "wrmsr", "{cx},{ax},{dx},~{memory}"` `(index, low, high)` with no result.
The `~{memory}` clobber is carried on **both** the read and the write: an MSR is live CPU
state (`IA32_EFER` toggles long mode, `IA32_APIC_BASE` relocates the local APIC, the
`SYSENTER`/`STAR` MSRs install syscall entry points), so each access is an **ordering point**
vs ordinary memory ops, exactly as for `creg`. `has_side_effects` is **always** set. Both
lowerings are **assemble-checked** through `mlir-translate | llc` (the `rdmsr`/`wrmsr`
opcodes appear in the emitted object), not just FileCheck text. (Tests:
`mlir/test/passes/msr_roundtrip.mlir`, `msr.mlir`, and the assemble-smoke fixture
`asm_lowering_smoke.mlir`.)

**`bcir.entry` — x86-64 long-mode C handoff (ASM4).** This top-level symbol op is the
irreducible no-prologue edge below the verified C driver rail:

```mlir
bcir.entry @bcir_boot stack @bcir_stack_top target @bcir_kernel_main
```

Its lowering appends LLVM module assembly that loads the stack-top symbol into `RSP`, aligns
down to 16 bytes, pushes a zero sentinel so the tail-jumped SysV C entry observes ordinary
function-entry alignment, clears `RBP` and DF, and jumps to the `noreturn` C target. It is not
a compiler-generated naked function: LLVM deliberately constrains naked-function IR, while
module assembly preserves the exact entry sequence. All three symbols must match the unambiguous
`[A-Za-z_][A-Za-z0-9_.$]*` assembler subset, preventing directive injection and AT&T
immediate-prefix ambiguity.

This op starts in **x86-64 long mode**. It does not implement a reset vector, A20, real/protected/
long-mode transitions, page tables, relocation, UEFI/bootloader protocol, or AP startup. Those
remain explicit platform boot-stub work and must not be inferred from the `entry` name.

**`bcir.descriptor_load`, `bcir.task_register_load`, and `bcir.segment_reload` — x86
descriptor/segment state (ASM5).** These typed side-effecting operations remove raw-template
ambiguity at the boot edge:

- `bcir.descriptor_load <gdt|idt>, %addr : i64` emits `lgdt` or `lidt` through a pointer to
  the architectural ten-byte pseudo-descriptor;
- `bcir.task_register_load %selector : i16` emits `ltr` with a structurally 16-bit selector;
- `bcir.segment_reload %data, %code : i16, i16` loads DS/ES/SS and uses a unique-label far
  return to reload CS. FS/GS bases are intentionally managed through their MSRs.

Each is `has_side_effects` with a memory clobber. The lowering emits real object code and the
gate disassembles it with `llvm-objdump`; tests never execute these privileged instructions.

**`bcir.interrupt_trampoline` — normal x86-64 interrupt/trap entry (ASM6).** A top-level
trampoline normalizes the processor frame, saves every integer GPR, calls a verified C body with
one borrowed frame pointer in RDI, restores state, removes `vector,error_code`, and returns with
`iretq`:

```mlir
bcir.interrupt_trampoline @irq32 vector 32 handler @dispatch {
  swapgs_on_user = true
}
```

The vector is in `[0,255]`, except that the ordinary op unconditionally refuses vectors
1 (#DB), 2 (NMI), 8 (#DF), 18 (#MC), and 29 (AMD #VC). Linux likewise gives #VC an
IST/nesting-specific entry rather than its ordinary IDT path. For accepted vectors, the lowering owns the
hardware-error-code set `{10,11,12,13,14,17,21,30}`; all others receive a synthetic
zero before the vector word. Callers cannot supply an error-code boolean that would shift
the return frame.
The fixed frame exposed by [`bcir_x86_interrupt.h`](../runtime/c/bcir_x86_interrupt.h) is:

```text
r15 r14 r13 r12 r11 r10 r9 r8 rdi rsi rbp rdx rcx rbx rax
vector error_code rip cs rflags rsp ss
```

The frame is always 176 bytes. AMD64 long mode pushes saved `SS:RSP` for every interrupt and
`iretq` consumes them even on a same-CPL return; they are not an optional user-only tail. This is
pinned against the [AMD64 system-programming interrupt contract](https://docs.amd.com/v/u/en-US/24593_3.44_APM_Vol2),
not inferred from CPL. The trampoline owns the frame and the C handler borrows it for the call. A
handler may edit saved return state but may not change the saved CS RPL or retain the pointer. C is compiled with
`-mno-red-zone -mgeneral-regs-only`;
SIMD/FPU state is outside this ABI until an explicit XSAVE policy lands. Editing RIP/CS while CET
shadow stacks are active also requires a corresponding shadow-stack update policy; otherwise #CP may
veto the return.

The shim starts with `cli`. It accepts only original CPL0/CPL3 frames, records the original
CS RPL in private callee-saved state, and traps with `ud2` if the C body changes that RPL;
this preserves the selector-validation, return-protection, and `swapgs` policy chosen on entry. When
`swapgs_on_user` is true, exact CPL3 entry executes `swapgs`, fences before C, and pairs the
exit from the private entry state. Editing other permitted return fields therefore cannot
desynchronize GS. A separate paranoid GS/IST/nesting operation, plus CR3/PTI policy where
applicable, is required for the five refused vectors.

This normal edge does not emit Linux-style alternatives for SMAP `clac`, CET/IBT, CR3/PTI, or
entry-side speculation mitigations. A platform must keep those features disabled/known-safe or add a
separately verified feature-specific entry policy before binding this op to a production IDT.

`x86_driver_edges.mlir` pins parsing/lowering and unsafe-symbol/policy refusals;
`asm_lowering_smoke.mlir` plus `tools/wsl/check_asm_lowering.sh` emits and disassembles a real
object, checks all eight accepted hardware-error vectors, the ordinary no-error control,
the five unconditional refusals, stack handoff, descriptor/segment instructions, `cli`,
private RPL/`swapgs` pairing, `lfence`, the `ud2` class guard, and `iretq`.

## 12. Lowering contracts

BCIR-4 → BCIR-5 lowering is governed by R12: each lowered op preserves the BCIR
semantic (lane geometry, bounds, hazard, precision) or carries an explicit
discharge in `bcir.trace`. LLVM is the **first** backend, not the center.
Encoded via `bcir.isa.*` / `bcir.target.lower_contract`.

**Declared alias facts (G9).** A claim declares its resources, hazard and volatility, and a
resource its element size, so a lowering carries these as facts rather than inferring them,
and R12 holds each emitted fact to the declaration (`verify.alias`; a *false* fact and a
*dropped* one are both findings). For the elementwise kernel `C = A op B`
(`lower.alias_facts`): a pointer is *exclusive* when no other operand names its resource,
and only an exclusive pointer carries LLVM `noalias` or C `restrict`; each resource is one
alias scope in one domain per kernel, an access naming its own in `!alias.scope` and every
other in `!noalias`; every access carries the TBAA tag clang gives the element type's C type
(the kernel is called through that C ABI, so the tag asserts nothing C's effective-type rule
does not); every access of a volatile claim is volatile; a `barriered` claim is fenced
`seq_cst` before its first access and after its last. What the subset does not generate is
refused, never lowered to plain accesses: an `atomic` hazard (atomic element operations), an
unknown one, an operand resource that is undeclared or declares another element size.

**Modular Mapping Functions (`kbcir.mapping`).** A lowering — and any
representation change — is a mapping function `f` between cost-bearing
representations, and R12 imposes two further laws on it:

- **Objective-support preservation.** `Supp(J)` is the set of cost dimensions on
  which the objective `J` is nonzero — *where the objective matters*. A legal map
  must carry that support forward,

  ```
  f(Supp(J)) ⊆ Supp(J')
  ```

  so a lowering may sharpen, rescale, or fuse a cost but may not silently **drop**
  a dimension that mattered (lose the thermal / security / accuracy / verification
  term) unless it carries an explicit discharge — the same escape R12 already
  grants bounds/hazard/precision. The objective's footprint is an invariant of
  legal lowering (`verify.verify_support_preservation`, R12).
- **Commutativity / path independence.** If two conversion paths reach the same
  target — a direct map `Φ` and a two-step `Ψ` then `Λ` — they must agree:

  ```
  Λ ∘ Ψ = Φ
  ```

  A result may not depend on which legal path produced it. This is the
  PARITY/manifest discipline generalized to **any** representation rail:
  oracle↔MLIR parity, manifest replay (`reproduces`), JSON round-trips, and any
  future rail are instances of one commuting-square law
  (`verify.verify_commutativity`, R12).

## 13. Learning placement (normative policy)

Learning and measurement enter BCIR only where decisions are slow enough to
amortize inference, reversible at the next checkpoint, and produce artifacts
the R-laws can check. The placement criterion is the **amortization
inequality** — place learning at a layer only if

```
E[improvement per decision]  >>  decision rate x inference cost
```

— stratified by timescale, **never by importance**:

- **L0 (the hot path — PROHIBITED).** No learned inference executes on the hot
  path: lane-promotion *application*, prefetch issue, bounds masks, the
  StreamPack ABI, stackify, fences. At hot-path rates even a nanosecond-scale
  inference swamps what it optimizes. Decisions are **compiled out**: the
  binary artifact carries decisions, never models. This prohibition is law,
  not guidance.
- **L1 (plan time — frozen tables only).** Learning and measurement supply
  *inputs to exact search, never the search*: cost tables T_i, tier factors,
  gather penalties, coupling factors — produced offline, **quantized to
  integer Q8, frozen, generation-tagged** (`bcir.kbcir.calibration`,
  `kbcir.microbench.CalibratedProfile`, `cal_gen` on the target capability).
  The table may be a point estimate (microbench) or a **Bayesian posterior with
  a certified conformal error bar** (`kbcir.bayescal`): a conjugate-Gaussian
  (VI-exact) posterior over each ratio + a distribution-free split-conformal
  `±δ` at a stated coverage, optionally inferred likelihood-free by **ABC** with
  the GEM/`optimize` forward model as the simulator. The frozen artifact is
  still Q8 integers plus an integer `δ`; the conformal guarantee lets later
  selection be made *robust* over the credible interval. Plan-time "inference"
  is a table lookup; determinism and the pinned scores are preserved by
  construction. The verifier gates table well-formedness — and the conformal
  guarantee (coverage in (0,1), `δ ≥ 0`, no interval from ≤ 1 sample) — under
  R8/R13. The loop is **closed and certified** (`kbcir.calibloop`): measure →
  freeze → apply → replan emits a `CalibrationCertificate` whose **win** is the
  measured cost of *not* recalibrating (the stale plan, faithfully rescored on
  the machine telemetry reports, minus the recalibrated optimum); it is
  admissible only when `cal_gen ≥ 1` and `win ≥ 0` (R13,
  `verify.verify_calibration`). Measurement stays offline (L2/L3); the frozen
  table and every downstream decision are integer and reproducible.
- **L2 (checkpoints — portfolio + replay gate).** Gain schedules (policy
  weight vectors, thresholds) adapt only at checkpoints, only as members of a
  **portfolio of frozen, generation-tagged policies**
  (`bcir.kbcir.portfolio`), selected at plan time by a router. The router may be
  the deterministic workload-class table (`classify`) or a **learned
  Mixture-of-Experts gate** — a GNN over the claim graph trained on the regret
  ledger (`kbcir.moegate`, `bcir.kbcir.moe_gate`). The gate is the *safe*
  learning regime: it only *selects among already-certified experts*, never
  emits a table or policy; it deploys **frozen** (Q8 integer routing,
  deterministic across hosts) and only behind an admitting replay certificate.
  A schedule swap or a gate deployment requires that **replay certificate**
  (`bcir.kbcir.replay_certificate`): counterfactual replay on logged Θ episodes,
  judged by the incumbent's scheduled metric M(π,Θ), zero regressions over ≥ 1
  episodes (verified under R9/R13). The network proposes a route; the verifier
  disposes. Shadow → canary → promote; never silent.
- **L3 (the meta-policy — measured, human-actuated).** Where the
  heuristic/learned boundary itself sits is a measured question: the **regret
  ledger** (`kbcir.regret`, `bcir.kbcir.regret_ledger`) continuously books each
  deployed rule's gap to the hindsight-best alternative under one neutral
  yardstick. The retune trigger is **not a magic threshold** but the **MDL /
  Bayesian-evidence** two-part code: a swap is recommended iff it shortens the
  total description length,

  ```
  ΔL = Σ_i regret_i/best_i  −  (k/2)·ln(N)  >  0
       \___ data fit (saving) _/   \__ BIC complexity _/
  ```

  i.e. the accumulated *relative* regret (the bits the deployed rule wastes)
  must outweigh the model-complexity penalty of specifying and certifying the
  swap (the large-sample Bayesian evidence, Schwarz 1978). Few episodes of small
  regret never flag — that would be overfitting noise — while sustained or large
  regret does. The verdict is a recommendation, never an actuation: a flagged
  rule is a *candidate* for retuning, the swap still goes through the L2 replay
  gate, and **R13 (policy provenance)** witnesses the chain *and the evidence* —
  a verdict is illegal unless it is consistent with its MDL margin (retune ⟺
  data_fit > complexity). Actuation stays human by policy; any future automation
  of the flip must run behind both the gate and R13.

**Provenance is the spine.** Every decision rule in force is frozen and
generation-tagged; a **provenance manifest** (`kbcir.provenance`,
`bcir.kbcir.provenance_manifest`) chains a plan's inputs and those generations
into a single content hash — the commit hash of a plan. Manifest equality ⇒ an
identical plan, so the constantly-updating computation DAG is reproducible and
debuggable: an immutable plan is a *committed* manifest (a closed branch), a
candidate under evaluation is an *open* branch, and `diff` reports which
generation moved between two runs. Nothing is globally immutable, but everything
is immutable *within its generation*. R13 (`verify.verify_manifest`) requires a
deployed plan's manifest to reproduce its recorded score and shape on replay.

The **memory module** (§11, `kbcir.memory`) is the e-graph's contribution to this
spine: a frozen, generation-tagged *saturated* extraction `a = Lim(Res(U))`. Its
admissibility law — `saturated == True ⇒ admissible`, the fixpoint witness as the
admitting certificate — is what lets it earn a generation tag at all; a budget
cutoff `Res^k(U)` may not be frozen. An admissible module's generation +
fingerprint chain into the manifest (`manifest_for(..., memory=…)`), and R13
(`verify.verify_memory`, folded into `verify_provenance`) independently
re-resolves the stored representative to confirm it is a genuine fixpoint before
admitting it. This ties the building-blocks engine (the e-graph) to the
version-DAG spine (the manifest) with one checkable law.

The legality laws (R1–R12), lane semantics, and hazard contracts are **never
learnable**: they are laws, not preferences.

## 14. The two-truth separation (MOPC)

What makes §13 *enforceable* rather than aspirational is that BCIR carries **two
distinct kinds of truth** and quarantines them apart (`kbcir.twotruth`):

- **Classical truth `v`** — deterministic, binary, generation-independent: the
  legality verdicts of the R-laws. A claim is legal or it is not; a manifest
  reproduces or it does not; a memory module is a fixpoint or it is not. There is
  no "0.7 legal." This is the only truth `verify.*` speaks (a `Diagnostic` carries
  no confidence).
- **Graded truth `(v, w)`** — a *graded proposition*: a value carried with a
  confidence `w ∈ [0,1]`. This is the learned/measured machinery — the softdp
  plan posterior (§2), the bayescal conformal interval (§13 L1), the regret
  ledger's evidence (§13 L3). It answers *which legal plan is best*, never
  *whether a plan is legal*.

**The quarantine (the single most important discipline, enforced not stated): a
graded proposition may inform but never become a legality verdict.** Graded truth
is kept out of the verifier. The only sanctioned crossing is a `decide` — an
explicit, *recorded* collapse of a graded proposition to a classical value at a
frozen threshold (the anneal/freeze of §2/§13 made auditable). The crossing is
never silent, and **R13** (`verify.verify_quarantine`) is the guard that no
confidence-weighted value reaches the R-laws except as the classical value of a
recorded decision. The graded algebra (`g_and`/`g_or`/`g_not` — "dynamic truth
tables that learn") lives entirely on the graded side: it proposes, and the
classical laws dispose. This is the safe way to import learned dynamic truth —
keep it out of the verifier.

## 15. The enriched-operad memory interface (the higher intelligence layer)

The memory module (§11, `a = Lim(Res(U))`) is already an **operad**: its e-nodes
are operations, the operators are the composition `γ`, the atoms are the identity
`η`, and the extraction tree is the operad's operation tree. The higher
intelligence layer **enriches** that operad with labels and indexes
(`kbcir.operad`, `O_L = ((O_L(n)), γ_L, η_L, L, I)`) to make memory navigable,
traceable, and queryable — without touching the deterministic spine:

- **Labeling `L`.** A hierarchical, descriptive label per operation
  (`L(op) = (L1, L2, …)`, e.g. `("MEMORY","op","mul")`). Composition preserves it,
  `L(γ_L(…)) = f_L(L(parent), L(children…))` (`f_label`).
- **Indexing `I`.** A **content-addressed** index — the FNV fingerprint of
  `(name, label, child indexes)` — kept consistent under composition
  `I(γ_L(…)) = f_I(…)` (`f_index`). Content addressing (**not** random UUIDs) is
  the discipline that keeps the layer deterministic: structurally identical
  operations get the *same* index, so CSE / the liked-pair identity `a = a` falls
  out for free and reproducibility is preserved.
- **Trace.** Reverse mapping from any operation to its constituent sources (the
  operation tree `T = (V,E)`, the `SourceMap`); rewrites are recorded as
  **2-cells** (the higher-category layer: transformations between operations).

**Where it sits.** Labels and indexes are *interpretive* metadata, quarantined on
the graded side of §14: they may **inform** planning, retrieval, and debugging but
are never read by the R-laws. The lower IR (StreamPack, realized plan) carries
decisions, not labels — so the layer is conditionally activatable
(`enable_labeling` / `enable_indexing`), matching the cost/benefit tiering: full
on the memory interface, selective in pipelines, off on the hot path. Its own
integrity (label consistency, content-addressed index uniqueness, mapping
integrity) is checkable under R13 (`verify.verify_enriched`) — the analog of
`verify_memory` for the enriched structure. `enrich_memory` lifts a frozen memory
module into this operad: the deterministic fixpoint, made intelligent.

## 16. BCIRQ8 v1 decoder-artifact contract

BCIRQ8 is the deterministic, weight-only signed-int8 persistence format for BCIR's
reference Llama/SwiGLU decoder. It is a model artifact, not a second numerical oracle:
reading it reconstructs exactly the per-group values produced by
`bcir.kbcir.quantize.quantize_per_group`. Python owns the canonical writer/reader in
`bcir.frontends.models.weights_io`; the portable hosted-C loader is
`runtime/c/bcir_q8_model.{h,c}`. The standalone `bcir-llama` realization accepts
verified token IDs; raw-text tokenization remains outside the C executable.

### 16.1 Scalar encoding and file invariants

- All integers and IEEE-754 binary64 fields are **little-endian**. Magic is the eight
  bytes `BCIRQ8\0\0`; version is `1`; the endian marker is `0x01020304`.
- Each weight code is signed int8 in the canonical symmetric range `[-127,127]`;
  `-128` is invalid. Each contiguous group has one signed-int16 power-of-two exponent
  `e`, currently constrained by both readers to `[-300,300]`. Element `i` reconstructs
  as `ldexp(code[i], exponent[i/group_size])`.
- `group_size` is in `[1,65535]`; the pinned real-model gate uses 32. BCIRQ8 v1 fixes
  `bits=8`. Generic Q4 and other low-bit oracle experiments do **not** change this wire
  format; they require a new, explicitly versioned artifact contract.
- The header is 224 bytes and each directory entry is 48 bytes. The directory starts at
  byte 224. The payload and every exponent/code span are eight-byte aligned; all
  alignment padding and reserved fields are zero.
- The file contains weights only. KV cache, RoPE inverse frequencies, activations, and
  tokenizer text machinery are runtime state. Ingest validates the auxiliary RoPE
  inverse-frequency tensor, then readers reconstruct it from `rope_base`.

### 16.2 Fixed 224-byte header

| Offset | Width | Field |
|---:|---:|---|
| 0 | 8 | magic `BCIRQ8\0\0` |
| 8 | 2 | `version` (`1`) |
| 10 | 2 | `header_size` (`224`) |
| 12 | 4 | endian marker `0x01020304` |
| 16 | 4 | flags; bit 0 means tied embedding/LM head; all other bits reserved |
| 20 | 2 | `group_size` |
| 22 | 1 | `bits` (`8`) |
| 23 | 1 | reserved zero |
| 24 | 24 | six `u32`: vocabulary, model width, query heads, KV heads, layers, FFN width |
| 48 | 4 | context length (`u32`) |
| 52 | 12 | BOS, EOS, and PAD token IDs (`i32`; `-1` may denote absent) |
| 64 | 8 | RoPE base (`f64`, finite and positive) |
| 72 | 8 | RMSNorm epsilon (`f64`, finite and positive) |
| 80 | 4 | tensor count |
| 84 | 4 | directory-entry size (`48`) |
| 88 | 8 | directory offset (`224`) |
| 96 | 8 | aligned payload offset |
| 104 | 8 | exact file size |
| 112 | 4 | CRC-32 of bytes `[directory_offset,file_size)` |
| 116 | 4 | header CRC-32, computed with this field zero |
| 120 | 32 | source checkpoint SHA-256 |
| 152 | 32 | source config SHA-256 |
| 184 | 32 | tokenizer SHA-256 |
| 216 | 8 | reserved zero |

Model geometry is valid only when all six dimensions are positive, `d_model` is
divisible by `n_heads`, `n_heads` is divisible by `n_kv_heads`, and head width is even.
The C loader additionally bounds the signed layer index representation.

### 16.3 Fixed 48-byte tensor directory

| Offset | Width | Field |
|---:|---:|---|
| 0 | 2 | tensor ID (`u16`) |
| 2 | 2 | layer (`i16`; `-1` for global tensors) |
| 4 | 1 | rank (`1` or `2`) |
| 5 | 1 | flags (zero in v1) |
| 6 | 2 | reserved zero |
| 8 | 4 | dimension 0 |
| 12 | 4 | dimension 1 (`1` for rank 1) |
| 16 | 4 | element count |
| 20 | 4 | group count, exactly `ceil(element_count/group_size)` |
| 24 | 4 | tensor CRC-32 over exponent bytes followed by code bytes |
| 28 | 4 | reserved zero |
| 32 | 8 | aligned exponent-array offset |
| 40 | 8 | aligned code-array offset |

Readers require exact dimensions/counts, unique `(tensor_id,layer)` keys, bounded and
non-overlapping spans, canonical CRCs, and this directory order:

1. embedding (`id=1`, global);
2. for each layer in ascending order: attention norm `10`, Q/K/V/O projections
   `11/12/13/14`, FFN norm `15`, gate/up/down projections `16/17/18`;
3. final norm (`100`, global);
4. LM head (`101`, global) only when embeddings are untied.

The exact tensor count is therefore `2 + 9*n_layers + (0 if tied else 1)`. Unknown,
missing, duplicated, reordered, overlapping, unaligned, truncated, non-canonical, or
CRC-invalid data is rejected before a decoder object is constructed.

### 16.4 Interfaces, ownership, and reproducibility gate

```python
write_q8_decoder(path, spec, weights, group_size=32,
                 source_hashes=hashes, tokenizer_ids=ids)
spec, weights, metadata = read_q8_decoder(path)
```

```c
void bcir_q8_model_init(bcir_q8_model *);
int bcir_q8_model_load(const char *, bcir_q8_model *, char *, size_t);
int bcir_q8_model_load_with_allocator(const char *, bcir_q8_model *,
                                      char *, size_t,
                                      const bcir_host_allocator *);
void bcir_q8_model_free(bcir_q8_model *);
int bcir_llama_generate_greedy(const bcir_q8_model *, const int32_t *, size_t,
                               size_t, int32_t *, double *);
```

The Python writer uses a same-directory temporary file, flushes and `fsync`s it, and
atomically replaces the destination. Equal inputs produce byte-identical artifacts. The C
loader zero-initializes outputs on reported failure, supports allocator injection, and has
an idempotent destroy contract for initialized/owned models.

`python tools/models/run_real_model_gate.py` is the always-on composition gate; `--offline`
requires an already verified cache. It publishes only
`build/model-gate/parity-report.json`. Checkpoints, tokenizers, logits, executables, and
derived BCIRQ8 weights remain local cache/build products and must not be committed. Model
provenance and license pins live in
[`THIRD_PARTY_MODELS.md`](machine-learning/THIRD_PARTY_MODELS.md).

## 17. ASN.1 in BCIR

ASN.1 is BCIR's **external contract language**. A StreamPack, a BCAB bundle and a
telemetry frame all cross a boundary where the peer is not BCIR, and X.680's abstract
syntax plus a named transfer syntax is how that boundary is stated once and checked on
every rail. This section describes what is built; §18's profile bullet states the
interoperability boundary, and the exclusions live in
[`BCIR_ASN1_BUILDOUT_ROADMAP.md`](BCIR_ASN1_BUILDOUT_ROADMAP.md).

### 17.1 Three rails, one specification

The same ASN.1 fact is carried on all three of BCIR's rails, and a disagreement between
them is a bug in whichever rail is wrong — never a tolerance:

| Rail | Artifact | What it answers |
|---|---|---|
| Python oracle | `bcir/asn1/`, `bcir/frontends/asn1/` | what the octets ARE, executably |
| MLIR law | `bcir.asn1.*` (R24), `bcir.ecn.*` (R25) | what a schema may legally SAY, statically |
| C twin | `runtime/c/bcir_{asn1,per,per_plan,oer,jer,xer}.c` | what a freestanding driver can READ |

The C twins are differentials, not reimplementations: each is driven by a corpus the
Python rail encoded, and the gate compares field values, not just exit codes. Two of this
build's sharper defects were found exactly there — a decoder that reported a mid-octet PER
string at the octet *containing* it, and an MLIR verifier rule reading a neighbouring
attribute group — and both were invisible to a gate that compared a rail against itself.

### 17.2 Transfer syntaxes

`#bcir.asn1_rules` names every transfer syntax the repository speaks. **Canonicality is the
selection criterion**: a rule with no canonical variant may be decoded but never chosen for
emission, because a selected encoding becomes a digested artifact.

<!-- claim: asn1-c-twins-exist -->
| Recommendation | Rules | Canonical member | C twin |
|---|---|---|---|
| X.690 | BER, CER, DER | DER | `bcir_asn1.c` |
| X.691 | PER aligned/unaligned × basic/canonical | CANONICAL-PER | `bcir_per.c`, `bcir_per_plan.c` |
| X.696 | OER, COER | COER | `bcir_oer.c` |
| X.693 | XER, CXER | CXER | `bcir_xer.c` |
| X.697 | JER | BCIR's canonical JER | `bcir_jer.c` |

`cer` is excluded by profile, not for want of canonicality: CER is X.690's other canonical
subset of BER (§9), but §9.1 mandates the indefinite-length constructed form, which a frozen,
digested artifact cannot carry — BCIR's canonical form is DER, and CER input is refused as
unsupported, never mislabelled non-canonical. One place writes and reads it: X.692 §18.2 has a set of its
objects, so a specification of encodings may ask for it (`bcir/asn1/cer.py`, §17.4).

**Two decode tables, never merged.** X.691 §7.2 and X.696 §6.2 deny PER and OER a
schema-*free* decode permanently — that is a property of the rules, not a missing feature —
so the schema-free and schema-directed tables are separate, and a certificate records which
one a measurement came from (`decode_kind`). Collapsing them would let a rule that cannot be
walked without a schema appear to compete with one that can.

**One value set on every rule.** The values of a type do not depend on the rule that encodes them,
so a value one rule cannot carry is no value on any. Each point below has one predicate in
`bcir/asn1/values.py`, and every encoder, every decoder and the constraint checker ask it:

- An OBJECT IDENTIFIER has at least two arcs: the first is 0, 1 or 2, and the second is below 40
  under 0 and 1 (X.690 §8.19.4). A RELATIVE-OID has at least one (X.680 §33.3).
- An arc of an OID-IRI or a RELATIVE-OID-IRI is an integer or a Unicode label (X.680 §34.3, §35.3). A label
  has the characters of X.660 §7.5.2. No hyphen begins it or ends it, and no two are its third and fourth
  characters (§7.5.4). One that Unicode has not assigned yet is let through (§7.5.3 NOTE). The first arc of an
  OID-IRI is 0, 1, 2 or a label, and beneath `0`, `1`, `ITU-T` and `ISO` an integer is at most 39 (§7.6).
- The unused bits of a BIT STRING are zero. One with named bits means the same with trailing zero
  bits or without (X.680 §22.7).
- A REAL of base 2 and one of base 10 are two values, even of one number (X.680 §21). A Python
  `float` is the first and a `decimal.Decimal` the second, and each keeps its base on every rule but XER,
  whose text does not say it: what is read there is the base-10 value, or the base-2 one where the type is
  constrained to that base (X.680 §21.8).
- A restricted character string has the characters of its type and no others (X.680 §41). JER, XER and GSER
  could write any character, and write and read only those that the rules of octets have; the checker states
  the repertoires a second time, and a test holds the two together.
- A time is the text X.680 §38, §46 and §47 give it. The years of a DATE and a DATE-TIME are 1582 to 9999
  (§38.4.1, §38.4.3, Table 6). A GeneralizedTime has a leap second's 60, and a UTCTime ends at 59 (§46.3, §47.3).
  PER and OER send a DATE, TIME-OF-DAY, DATE-TIME or DURATION as the numbers of X.691 §32 and X.696 §29. They
  refuse plain TIME by name, because its form follows the property settings of X.680 §38, which BCIR does not
  model.
- Several texts name one time: an instant by any clock and to any accuracy (X.680 §46.3, §47.3), and a
  DURATION with a component of zero or without it, unless it is the last (§38.2.3). They are one value, in
  a DEFAULT, a SET OF, a constraint, and the key of a table too. A leap second is the 60th of its minute by
  every clock, and no second of the next minute. A canonical rule writes the text that
  X.690 §11.7, §11.8 and §11.9 give it, whichever the value has, and reads no other
  (`values.canonical_time`). An encoder of BASIC-PER writes that text too (X.691 §10.6.5). The other basic
  rules and GSER keep the text of a GeneralizedTime and a UTCTime, and a decoder of a basic rule gives the
  text that it read of those two; of a DURATION it gives the canonical text. A GeneralizedTime that does
  not say how far it is from UTC, or that is in UTC of a year without four digits, has no canonical text
  (§11.7.1), and the encoders that write one refuse it by name. So do all three rules of text, XER, JER and
  GSER, where such a time is in an open type or in a string with a contents constraint: the value there has the
  DER of what it holds. A component that is absent is read as the DEFAULT's own text.
- An EMBEDDED PDV or CHARACTER STRING is the SEQUENCE X.680 §36.5 or §44.5 associates with it, and an
  EXTERNAL the one of X.690 §8.18.1, each under the type's own tag.
- An EXTERNAL has a direct-reference, an indirect-reference or both (X.690 §8.18.4). Under PER, OER, XER, JER
  and their canonical forms its data is in `octet-aligned` where that is a whole number of octets, and
  `arbitrary` has other data (X.691 §29.7, which X.693 §8.4.2, X.696 §26.2 and X.697 §37.2 take over).
  X.690 §8.18.6 and §8.18.7 leave the choice to the sender, and §11 does not take it back. BER and DER
  therefore write the alternative that the value names and read each, and DER is not canonical there: two of
  its encodings can be of one value of X.680's type. What identifies the data's own encoding is outside the
  module, so no rule here can say that data in `octet-aligned` belonged in `single-ASN1-type`.
- The string types of ISO/IEC 2022 (TeletexString, VideotexString, GraphicString, GeneralString and
  ObjectDescriptor) keep an escape sequence as the characters it is written with. BCIR interprets
  none (X.690 §8.23.5), so the canonical rules do not check that a string uses the one sequence
  X.690 §11.4 allows.

**What a rule sees of a constraint, it holds a value to**, when it writes and when it reads. It shapes the
encodings of the type, so a value outside of it has none: a decoder would refuse what an encoder wrote of it, or
would read another value.

| Rules | What they see |
|---|---|
| PER | the bounds of an INTEGER, sizes and alphabets (X.691 §10.3). BCIR also holds a REAL to its base and its special values there, which X.691 §10.3.14 does not see |
| OER | the bounds of an INTEGER, and one range of sizes of an OCTET STRING, a BIT STRING and a string of a known-multiplier type (X.696 §8.2); the base and the special values of a REAL |
| JER | one range of sizes of a BIT STRING (X.697 §7.2.8); the base and the special values of a REAL |
| XER | the base of a REAL, which its text does not say (X.680 §21.8) |
| BER, DER, GSER | nothing |

To the rest of a constraint only the checker holds a value (`admit.violations`). A rule that does not see an element
writes the value as it would without it: OER a list of any number of elements, and DER any value of the unconstrained
type. The generated C holds more under DER and COER, the bounds and sizes of its types. `test_asn1_seen_constraints.py`
has values outside of each kind of constraint, and asks every rule of them.

**What a constraint says of a REAL.** X.680 §51.4.2 puts the values of REAL in one order:
MINUS-INFINITY, the numbers below zero, minus zero, zero, the numbers above it, PLUS-INFINITY and
NOT-A-NUMBER. A range takes its values from that order. `WITH COMPONENTS` constrains the SEQUENCE of
`mantissa`, `base` and `exponent` that §21.5 associates with REAL, and holds each number that has a
spelling within it: 8 is `{mantissa 1, base 2, exponent 3}` and also `{4, 2, 1}`. Zero, minus zero,
the infinities and NOT-A-NUMBER have no spelling, so set arithmetic has to add them (§21.5 NOTE 2):

```asn1
Reading ::= REAL (0 | PLUS-INFINITY | WITH COMPONENTS
                    { mantissa (-16777215..16777215), base (2), exponent (-149..104) })
```

Two questions are asked of such a constraint, and they have two answers:

- **What an encoding sees** (`constraints.real_seen`). A single number, a range and an extensible
  constraint are not visible, an EXCEPT is ignored, and a union with a part that is not visible is not
  visible either (X.696 §8.2, X.697 §7.2). PER, OER and JER hold a value to that, both ways. OER takes
  from it whether a REAL is a binary32, a binary64 or a length and X.690's contents (X.696 §12), and
  JER whether a base-10 number is a bare JSON number or `{"base10Value": ...}` (X.697 §23.1). PER
  sees no constraint on a REAL (X.691 §10.3.14).
- **What the type holds** (`RealComponents.known`, asked by the checker). The whole constraint, its
  ranges, exceptions and single values included.

NOT-A-NUMBER is one value of REAL, and IEEE 754 has many. X.696 does not choose one, so BCIR does:
CANONICAL-OER writes and reads `7FC00000` or `7FF8000000000000` alone, and BASIC-OER reads any.

**What BASIC-OER leaves to the sender.** Only what X.696 §31 takes away for CANONICAL-OER: a length, a
quantity or a number in more octets than it needs, a small enumerator in the long form, TRUE as any
octet but 0, trailing zeros of named bits, the order of a SET OF, a component sent at its DEFAULT, and
the spelling of a time or an escape sequence. The rest has one spelling under both rules, and both
refuse any other:

- a tag number below 63 is in the first octet, and a larger one begins with no group of zeros (§8.7.2);
- the unused bits of a BIT STRING (§13.2.2, §13.3.3) and of a SEQUENCE's preamble (§16.2.4, §16.4.3)
  are zero;
- an alternative that is an untagged CHOICE has no tag of its own, so the tag its value begins with
  is there twice, once for each CHOICE, and the two are the same (§20.1 NOTE 3).

**What OER sees of a SIZE is one range**, from the shortest length that the constraint leaves to the longest
(X.696 §8.2.8), and nothing of a SIZE with an extension marker (§8.2.2 g). PER sees a set of sizes, and the
marker beside it (X.691 §10.3.10). Three things follow from the range:

- a string whose number of octets, bits or characters is outside of it is neither written nor read;
- a string has no length determinant where the range is one number (§13.2, §14.1, §27.2);
- CANONICAL-OER sends a value of named bits in the fewest bits that lie in it (§31.6). With named bits `a`, `b`
  and `c`, the value `{c}` of a type with `SIZE (2 | 5)` is `001` there, `02 05 20`, and PER sends five bits. A
  reader has the five, which are a size of the type (X.690 §11.2.2 NOTE 1).

**What JER leaves to the sender.** BCIR's JER is held to X.697 (02/2021) clause by clause by
`bcir/tests/asn1_x697_rows.py`: for each rule a type, a value, its canonical text, other texts that a sender may
write, and texts that are no encoding of the type.

- **BASIC-JER reads every text that a sender may write** (§6.3). The members of an object come in any order
  (§27.3.3), and so do the items of a set-of (§30.2, §30.3.3). A component that is absent is left out, or is there
  as `null` if it is OPTIONAL or has a DEFAULT and null is none of its values (§27.3.4), and at the end of an array
  any number of `null`s may be left out (§27.2.2). A string with a contents constraint and no ENCODED BY is the
  JSON of what it contains, or the octets of that JSON as digits (§24.1 b, §25.1 b). Hexadecimal digits have
  either case, and Base64 has lines of any length (§24.2.1, §25.2, §25.3). An arc of an object identifier is a
  number, a name of X.660 or `name(number)` (§32, §33). A REAL has any spelling of its number, a string any
  escape, and there may be white space between the tokens.
- **CANONICAL-JER has one text for a value**, and it is BCIR's own profile, since X.697 registers no canonical
  variant (§42.2). Members are in the order of the definition, and what is absent or at its DEFAULT is left out,
  with every `null` at the end of an array. The items of a set-of are in the order of their encodings. A string
  with a contents constraint and no ENCODED BY is what it contains. Digits are upper-case, Base64 is one line,
  arcs are numbers, a REAL is the shortest number that denotes it, and a time is as DER spells it. Named bits
  have the fewest 0 bits at the end that a SIZE without a marker asks for. There is no white space, and no
  escape that JSON does not ask for. The decoder compares the document with the text of its value, and refuses
  any other at the first octet that differs.
- **What a later version of a type added** to a SEQUENCE or a SET is passed over by both: a member whose name this
  version does not have, and the elements of an array after the last component (§27.2.1). The canonical decoder holds
  it to its spelling, for that is all that can be known of it. An alternative or an item of a later version is in the
  value, by its name, and is written again (§17.3). Nothing names the alternative of a CHOICE that is UNWRAPPED
  (§31.2). No two of those may be JSON values of one kind but the object (§19.2.2), in a later version too, so that a
  value of a kind that an alternative here has is that one's. An object is, where the names of its members do not say
  otherwise (§19.2.3), and any other value is of a later version. An extension addition at its DEFAULT is not there
  (§17.3), so BASIC-JER leaves it out, where it writes a component of the root at its DEFAULT.
- **JER sees three things in a constraint** (§7.2): the effective size of a BIT STRING, by the same function as
  OER; the base of a REAL and those of its values that have no spelling, as above; and CONTAINING without
  ENCODED BY.
- **EMBEDDED PDV and CHARACTER STRING** have the JSON of the SEQUENCE in X.680 §36.5 and §44.5, whose
  descriptor no value has: BASIC-JER reads `null` for it, and CANONICAL-JER refuses the member. EXTERNAL has the
  JSON of the SEQUENCE in X.691 §29.1, with a reference (§29.4), and with `arbitrary` only for bits that are no
  whole number of octets (§29.7). INSTANCE OF, which X.697 does not name, has that of its associated SEQUENCE.

**The encoding instructions of JER** (§14 to §19) are given to a type by its module (§17.3), and by a caller through
`JerInstructions`, whose instructions come after the module's. What X.697 restricts is a type's final instructions
(§6.6). So the first time that a type is encoded, decoded or compiled to a plan, they are asked of it and of every
type in it, in what a string contains (§13.3.3) and in a table's rows too, whichever value is at hand. Where the
standard needs a reading, BCIR has this one:

- An instruction on a type is on each use of its name (§9.9), and on what a tag, a constraint or a table makes of
  it: that type starts with the final instructions of the one that it is made of. It may be given its own, or have
  one taken off with `Not` (§13.2), and that is nothing to the other (§13.1.2). A NAME is not handed on, and a
  SEQUENCE under a constraint has the components of the one without it, with their names. One target is refused by
  name: a `C ::= [5] R` that stands in the definition of R, where R is read first, for the front end then keeps no
  type for it but R.
- A caller gives an instruction to what the front end has built, and not to a place in the text. What COMPONENTS OF
  or a selection takes from another type is built anew, and so is each instance of a parameterized type: each of them
  is given its own.
- A type can be `null` (§14.2, §27.3.4) if NULL is among the values that the checker leaves it. For the kinds of
  JSON value that tell the alternatives of an UNWRAPPED choice apart (§19.2.2), only the constraints that JER sees
  count.
- None of EXTERNAL, EMBEDDED PDV and CHARACTER STRING is a sequence type where an instruction asks for one
  (§14.2, §17.2, §19.2.3).
- A NAME on a type that is no component's has no effect (§16.1.3). Any other instruction is on a type, and is
  refused on a component.

**Where the letter leaves something open**, or a text rail has less than it, BCIR decides:

- The name in `name(number)` is not judged. A name alone is one that X.660 has for an arc in its place, by the
  rules that the notation has for it too (§17.3).
- A line break in Base64 is a CR or an LF. Any other character outside the alphabet is refused, a blank too, and
  so are bits after the last octet that are not zero: no sender writes either, though RFC 2045 has its own
  decoders pass over such characters.
- Half of a surrogate pair is no character, so no document has one, not even in what this version does not name
  (§7.6.2).
- Refused by name, though legal: a TIME, as on every rule; an open type whose type nothing tells, since JSON has
  no place for octets of an unknown type (§41), and with it a `single-ASN1-type` in an EXTERNAL; an open type whose
  type several objects have with other encoding instructions, each of which is that type's own (§13.3.3); and in an
  open type and a string with a contents constraint, by the encoder as by the decoder, a time that DER has no text
  of, because the value has DER's octets there. After ENCODED BY a string has the octets of the rule that is named,
  and may have such a time. An encoder cannot know that octets are the JER of one ASN.1 value, where X.691 §29.6 asks
  for `single-ASN1-type`, and writes them as they are given.

**What XER leaves to the sender.** BCIR's XER is held to clauses 8 and 9 of X.693 (02/2021) by
`bcir/tests/asn1_x693_rows.py`, with rows of the same kind. An XER document is a value in X.680's XML value notation,
so that many of its rules are clauses of that standard.

- **BASIC-XER reads every text that a sender may write** (X.693 §8). There is a prolog, in its one spelling, or none
  (§8.2). White-space may stand before the end of a tag, beside an element, and beside a value that is no string
  (§8.3.4). An element with nothing in it is one tag or two. A component at its DEFAULT is there or not. The
  components of a SET, and the items of a SET OF, come in any order. The digits of a BIT STRING and of an OCTET STRING
  may have white-space between them, and hexadecimal ones have either case. A REAL is any `realnumber` of X.680 §12.9,
  and a character of a string may stand by its number (X.680 §12.15.8). An arc of an object identifier is a number,
  `name(number)`, or alone a name that X.660 has for it (X.680 §32.3), and an IRI may have white-space beside its
  solidi (X.680 §12.1.4), as in JER. An open type is a value in the tags of its type, or the digits of that value's
  octets (§8.5). So is a string with a contents constraint and no ENCODED BY (X.680 §22.11, §23.4), whose octets are
  another BASIC-XER document.
- **CXER has one text for a value** (X.693 §9), with no prolog, no white-space but what a string has, and one tag for
  an element with nothing in it. A component at its DEFAULT is always there (§9.5, §9.6.3), where DER never has it. The
  root of a SET is in the canonical order of its tags, and the additions follow in the order of the definition (§9.6.1,
  §9.6.2). The items of a SET OF are in the order of their own texts (§9.7). Arcs are numbers, and the value of an open
  type or of what a string contains is never digits (§9.3.1, §9.4, §9.12). A REAL of base 2 is the shortest decimal
  that reads back to it: §9.2 sets the form of the number and not how many digits it has, and BCIR refuses the exact
  decimal where that is longer. The decoder compares the document with the text of its value, and refuses any other at
  the first character that differs.
- **An element that no identifier names has the name of a type** (X.680 §14.2): an item of a list, what a string
  contains, the value of an open type, and the document. A type that is a type reference, or one with tags before it
  (X.680 §26.10.1), has that name, without the module of an external reference (§8.3.2), and with a LOW LINE before one
  that begins with `XML`. Any other has the name of X.680 Table 4 for the built-in type that it is in the end
  (§17.7.4): a type that is written in full, and one with a constraint (X.680 §26.10.2), so that an item of
  `SEQUENCE OF Foo (1..5)` is an `<INTEGER>`; the alternative of a selection (X.680 §26.10.3); a field of a class or of
  an object (X.681 §14.10, §15.6); and an instance of a parameterized type. The type that an object gives an open type
  goes by the same rule (X.681 §14.12), and a dummy by what its actual is (X.683 §9.7). Both front ends find these
  names, and the inventory of a module has them. What the document is called is what its caller says, one of these names
  too, since an encoding does not tell its type.
- **What a later version of a type added** to a SEQUENCE or a SET is passed over by both (§8.6.2): an element with a
  name that this version does not have, where a component of that version can stand, if it could be the encoding of a
  value of some type. An alternative and an enumeration item of a later version (§8.6.3, §8.6.4) are in the value, by
  their names, and are written again as they came (§17.3). CXER holds what it does not know to its spelling. And since
  it writes each DEFAULT, a document without an extension addition that has one comes from a version without that
  addition, so that no later one of this version may be there.
- **EXTERNAL** has the elements of the SEQUENCE in X.691 §29.1 (X.693 §8.4), and EMBEDDED PDV and CHARACTER STRING
  those of X.680 §36.5 and §44.5, without the descriptor that no value has (X.680 §36.8, §44.7). As an item of a list,
  each is a `<SEQUENCE>` (X.680 Table 4).

Where the letter leaves something open, or this rail has less than it, BCIR decides:

- BASIC-XER reads a byte order mark before a document, and white-space round the document element, though no sender
  of it writes either without a prolog.
- Two objects that a value selects may agree on the type and write it with two names, and so may the parts of a type
  constraint. CXER has the name in the one that is first in the set, or in the constraint, and BASIC-XER reads either.
- A CARRIAGE RETURN in a string is read as itself. A general processor of XML has a LINE FEED for it (XML 1.0 §2.11).
- White-space alone in an element that this version does not name may be a string, and CXER leaves it as it is there.
- Refused by name, though legal: a TIME, as on every rule; a value as the `single-ASN1-type` of an EXTERNAL, whose
  type nothing tells; and a value in the tags of its type in an open type, where nothing tells that type. BASIC-XER
  writes and reads digits there. CXER has no text for it (§9.12), nor for a component that is absent if its DEFAULT is
  a time without a canonical text.
- Refused in an open type and in a string with a contents constraint, though a document of its own may have it: what
  DER has no octets of, since a value has what these hold as its DER. That is a GeneralizedTime without a canonical
  text, and, under BASIC-XER, digits in an open type in there that are not DER's. The encoder refuses it as the decoder
  does, and beside a part that a later version added too, where the value has no octets of the whole (§17.3). After
  ENCODED BY a string has the octets of the rule that is named, and they may have any of it.
- That CXER is canonical only where the data of each EXTERNAL, EMBEDDED PDV and CHARACTER STRING is (§5.5), and that
  XER's own encoding of one ASN.1 value belongs in `single-ASN1-type` (§8.4.3), are for the application: no rule here
  knows what those octets are.
- EXTENDED-XER is not built. The attributes, qualified names, comments and processing instructions that it brings into
  a document are refused by their names. Its instructions in a module are passed over, and told (§17.3): §8 and §9 have
  no word on them, so that BASIC-XER and CXER are the same with them and without.

`runtime/c/bcir_xer.c` decides what no type does: the bounds and the names of tags, the characters and escapes of a
string, UTF-8, and why something else begins at a place. Its header says what it leaves to the caller.

**The bounds that are BCIR's own.** The standards have none of these. What passes one is refused by name.

- A tag number is at most 2^32 − 1 on every rule that writes tags, encoding and decoding.
- A PER or OER message has at most 2^20 list elements that take no bits (`schema.MAX_EMPTY_ELEMENTS`): seven
  octets can ask for 2^32 NULLs, and NULLs leave nothing in the message to run out of. In UNALIGNED PER the
  characters of an alphabet of one take none either (X.691 §30.5.2), and count with them; in ALIGNED PER each
  takes one bit. What the open types and the strings of the message hold counts with the rest. An open type or a
  string with more than is left stays the octets that came, without the value beside them.
- An arc of an OBJECT IDENTIFIER or a RELATIVE-OID is at most 2^128 (`values.MAX_SUBIDENTIFIER`), in the notation, on
  every rule, written and read. X.690 §8.19.2 has no bound. The longest in common use are UUIDs, beneath 2.25 (Rec.
  ITU-T X.667), of 128 bits.
- A refusal shows at most 80 characters of a value, a name or a text, in the same words on both front ends.
- A number that a rule has as text, in XER, JER and GSER, is at most 4,300 decimal digits long
  (`values.MAX_DECIMAL_DIGITS`). The other rules have an INTEGER of any length.
- A value passes through the references of a recursive type at most 64 times (`schema.MAX_RECURSION`), on every
  rule. That is how many constructed encodings, each in the one before, the reader of BER and DER follows
  (`tlv.DEFAULT_MAX_DEPTH`), whether they come of a recursion or not. The writer of DER does not count those, so
  that it writes a value of 65 types in one another that DER's reader refuses. GSER counts them both ways.
- One turn of a recursion may have any number of types in it, and types nest without a recursion. A message that the
  stack of the interpreter has no room for is refused for that (`schema.TOO_DEEP`), whole, by the functions that
  write and read one: `schema.encode_x690` and `decode_x690`, `encode_per`, `encode_oer` and their like. The methods
  `encode` and `decode` of a type are parts of these, and called alone they raise Python's `RecursionError`. How
  much of the stack is left changes no octet, no value and no other refusal.
- XER, JER and GSER have the octets of a string as digits, and what a string contains may be such a text itself. Each
  string doubles the text in it, then. The texts that strings contain within the text of another string have at
  most 2^22 octets in one message (`schema.MAX_INNER_TEXT`).

### 17.3 The front end and the object layer

Module text compiles through `bcir/frontends/asn1/` (the `bcir-asn1c` CLI): X.680 types,
tags, constraints and extension markers, with unsupported notation failing **closed**.

- **X.681** information objects, object sets, and open types resolved through their
  associated tables.
- **X.682** table, component-relation, user-defined and contents constraints. None is
  PER-visible (X.691 §10.3.3 to §10.3.6), so none narrows a field's width: the checker reads
  what they say of a value. A codec reads one thing in them, the type of what is in an open type
  or in a string.
- **X.683** parameterization, including the `{<`/`>}` spelling ECN's Annex C rewrites it
  into.

Constraints are load-bearing rather than advisory: for PER and OER a PER-visible constraint
*is* the width. `INTEGER (0..255)` occupies eight bits with no length determinant; the same
type unconstrained costs a determinant plus a minimum-octets two's-complement field.

**Extensible constraints keep the relay posture.** `INTEGER (0..7, ..., 8..255)` is a root, an
extension marker and an AdditionalElementSetSpec (X.680 §49.4). The model carries all three
(`constraints.Extensible.root` and `.additions`), the printer writes them back, and reference
resolution, `require_satisfiable` and every structural key built from a constraint read both
sets: a name in the additions is resolved or refused, and two constraints that differ only in
their additions are two constraints. No codec reads the additions, and none refuses a value on
the strength of either set:

- PER encodes a value of the additions exactly as one beyond them, with the extension bit set
  and against no bounds (X.691 §13.1); only the root and the marker are PER-visible. The bit says
  what is so: a value of the root behind a 1 is no encoding, nor is one past the root behind a 0,
  though the root's form may have room for it, as that of `INTEGER (MIN..255, ...)` has for 256
  (§13.2.4). BASIC-PER leaves a sender no choice here either. Of a root without a value, which
  `INTEGER (3 ^ 4, ..., 3)` has, the bit is always 1.
- OER sees no extensible constraint at all (X.696 §8.2.2 g), and BER/DER, XER and JER encode a
  value without consulting its value constraint.

Enforcing the root and the additions at encode time was the alternative, and it is refused.
`(0..7, ...)` names a subset of `(0..7, ..., 8..255)`'s value set, so it would have to refuse
everything outside its root, and PER's extension path for it would become unreachable; and a
relay must re-encode the values it decoded from a later version's peer, which is what the
extension marker exists to carry. This version's value set, the root and the additions
together, is the question a verifier asks (`Extensible.known`), never an encoder
(`Extensible.permits` admits every value of the parent type). A subtype constraint applied after
another drops both halves of the one before it (X.680 §50.11, `without_extension`), also where no
encoding rule sees the later one. A general constraint does not: X.682's three kinds are no subtype
constraints, so `INTEGER (0..7, ...) (CONSTRAINED BY {})` is extensible still, and has its extension
bit under PER (§50.11's NOTE; X.696 §8.2.3).

**The generated C holds a value to the type that the constraint with the marker is applied to**, by its
numbers, its sizes and its characters. A later version adds to the root only what that type has (X.680
§50.7, §50.8), so no version of `INTEGER (0..255) (3, ...)`, a `uint8_t` in C, has 256, none of
`OCTET STRING (SIZE (2..9)) (SIZE (4, ...))` has ten octets, and none of `UTF8String (FROM ("ab"))
(FROM ("a", ...))` has a `c`. The C writes no such value under any rule, and refuses the octets that say
one, whether or not the rule sees the constraint: COER sees no size but the only one of some strings, and
PER none of a UTF8String. The same holds of a type without a marker. The oracle reads such a value, and
leaves it to `admit.violations`. A number past the root goes through 64 bits with a sign under PER: one
past 2^63 - 1, which an unsigned type of C can have, is a limit (`E_LIMIT`).

**Which extension additions a value may have.** A value of `SEQUENCE { a INTEGER, ..., b
INTEGER }` without `b` is a value of the version before `b` was added. X.691 §19.8 and X.696
§16.4 give each extension addition its own presence bit, so PER and OER carry that absence, and
every rule carries the same value set, encoding and decoding alike. One predicate says which
additions may be absent together, `schema.additions_violation`, and every encoder and decoder
asks it, the generated C included:

- an addition to a SEQUENCE is there only with every mandatory one before it (X.680 §25.15).
  `{a 1, c 3}` of `SEQUENCE { a INTEGER, ..., b INTEGER, c INTEGER }` is a value of no version,
  and the rule on distinct tags counts on that (§25.6.3): BER would read its octets back as
  `{a 1, b 3}`;
- an addition to a SET is judged on its own (§27.4);
- a version bracket is there with its mandatory members or not at all (§25.13);
- an addition at its DEFAULT counts as absent, and an absent one with a DEFAULT is read as that
  value on every rule, in a bracket left out whole too (§25.12);
- a mandatory root component stays mandatory.

`schema.may_be_absent` answers for one component and is read through `schema.flat_components`.
In the flattened view, an addition that is mandatory as written becomes an OPTIONAL stand-in
that leads back to the component itself (`Component.origin`), so JER's encoding instructions
still reach it. Refusing at encode time every value without a mandatory addition was the
alternative, and it is refused for the constraints' reason: a relay that decoded an earlier
version's value from a PER or OER peer must re-encode it under DER, JER or XER.

pycrate 0.8.1 reads and writes such a value on every rule. asn1tools 0.169.0 decodes it on every
rule and encodes it under BER, DER, PER and OER; its JER and XER encoders refuse it, and its
binary encoders silently drop an addition that follows an absent mandatory one, where BCIR
refuses the value.

**An addition of a later version is passed over only where one can stand.** In a SEQUENCE that is
the insertion point, after the last addition this version names and before a second root
(`schema.insertion_point`); in a SET it is anywhere. Any other element this version does not know
is refused as out of place. Two rules make the reading certain. The first addition a later version
adds after a run of OPTIONAL or DEFAULT components shares no tag with that run (X.680 §25.6,
§52.7), so an element with such a tag is a component of this version out of place. And under DER an
addition passed over must itself be DER. It has no place in a value: every decoder passes it over, but GSER's, which
refuses it although RFC 3641 §3.13 would have it skip one, and what is written again is without it.

**What a later version added to a CHOICE or an ENUMERATED is told, and sent on.** X.680 §6 lets no decoder signal an
error at it, and lets a system send it on in the transfer syntax that it came in, so that of three systems, of which
the one in the middle has an earlier version, the last has what the first one sent (§7.1). In a value it is a
`schema.Later`: the name of that syntax, and what tells the addition there, which is its tag in BER, DER and OER, its
index among the additions in PER, and its name in XER, JER and GSER. The value of a CHOICE is then the pair of that and
the octets that the alternative came in, and costs what they do: its TLV, what its open type holds, its element in XER,
and in JER and GSER the text of its value. An item of an ENUMERATED is the `Later` itself in PER and in the rules of
text. In BER, DER and OER it is its number, as every other item is.

- **Whose a tag is that no component has** (X.680 §52.7). An untagged CHOICE that is extensible may begin with any tag
  in a later version. What is added to it is distinct from whatever could be in its place, of a SEQUENCE (§25.6, §25.7,
  §25.15), of a SET (§27.3) and of a CHOICE (§29.3), so there such a tag is that CHOICE's, and one that a component has
  is the component's (`schema.hold_place`). A type with two places for it does not compile (§52.7.4).
- **What an encoder takes** (`schema.hold_later`). It writes what came in its own transfer syntax, and refuses what
  came in another by name, `transcode` with it. UNALIGNED and ALIGNED are two. What a canonical rule had, the basic
  rule of its variant may write too, since it is an encoding of that one as well. The other way it may not: of a type
  that is not known nobody can say that its octets are canonical, and two spellings of a value would become two
  canonical encodings of it. DER writes what BER read, for it can hold the octets to what they show of DER, as its
  decoder does. A type without a marker has none, and neither a key that this version has a name for, nor a tag that
  is another component's in that place, is one. The rules of text hold the octets to one element, one JSON value or
  one GSER value and nothing beside it. XER and GSER write it as it came, and JER as it writes any JSON value.
- **What an open type or a string has of one in a text.** A value that XER, JER or GSER has read holds DER's octets
  there (§17.2), and DER has none of what these had no type for. So it holds the value itself there, `Contained` and
  as an encoder takes it, for the rule that read it to write again, and is refused by any other. The other way about,
  BASIC-XER writes an open type as the digits of its octets (X.693 §8.5) where BER or DER had such a part in it, which
  `transcode` to BASIC-XER does. Beside that open type, in a string and in CXER, which has no digits there (X.693
  §9.12), it is refused.
- **What the rest of the model says of it.** The checker says that a later version added it, in words of its own, and
  that it is no value of this one. It is at no DEFAULT and selects no row of a table, two of them are one value where
  their octets are, and `generate` makes none.
- **The generated C** answers `E_LIMIT` to one; where an untagged CHOICE is one of other components, DER's C calls a
  tag of none of them malformed. An item that COER, BER or DER sends is its number there too. With
  `cgen.generate(..., later=True)` the rest has a value as well, by the rules above. An alternative is `later_` in the
  union of its CHOICE: a `key`, which is the tag, its class in the top two of 64 bits, or PER's index of up to 64 bits;
  the octets; and the number of the syntax. An item that PER sends is a number: of the last 65536 of its C type, each
  stands for an index under one of PER's four syntaxes, and for no more than 2^14 of them. A type that has an item among
  those numbers is refused where the C is generated. An encoder answers `E_VALUE` to what it may not send on. With
  `basic` an encoder of BASIC-PER, `encode_basic`, sends on what `decode_basic` read.

**A SET's components and a CHOICE's alternatives.** Canonical PER and OER send a SET's components,
and number a CHOICE's alternatives, by the tags of the extension root alone (X.680 §8.6); the
additions keep the order they were added in, a version bracket in its place (X.691 §21, §23.2;
X.696 §18.2). An untagged CHOICE ranks by the smallest tag of its own extension root. One function
gives every rail that order, `schema.split_root`. asn1c numbers alternatives the same way;
asn1tools, pycrate and Erlang/OTP number a CHOICE's root as it is written, which X.691 §23.2 does
not allow.

**What a module is held to.** The front end is held to X.680 (02/2021) clause by clause:
`bcir/tests/asn1_x680_rules.py` has a module for each rule it checks, with the words of the
refusal, and the Python front end and its C++ twin (`runtime/cpp/`) answer every one alike. The
same table lists what is declared instead of checked, in three parts.

- **Refused by name, though legal** (`UNREAD`): the XML value notation of a value assignment
  (§16.2), `CONTAINING` as a value (§22.9, §23.3), a value of EXTERNAL (§37.7), the encoding instructions
  of PER (§31.3, §54), white space or a comment within an IRI (§34.3), a constraint on EMBEDDED PDV other
  than a user-defined one (§36.5), a selection of an alternative within the type of that alternative where the
  type is written in place, so that it has no name to lead back to itself by (§30), GeneralizedTime contained
  in VisibleString and the other way round
  (§51.3.2), two definitions that are one but for a time written in two ways in an inner type constraint
  (§C.3.2.5 f), a string type that is left no character, whose one value is the empty string (§51.7), a
  subtype that names itself in its own inner type constraint, `MIN<` or `<MAX` on a type whose values come
  from objects of which a later version may have more (X.681 §12.3, §15.8), since which value is left out
  is not known (§51.4), and a DEFAULT that gives the very component it is of a value, though it has an end
  (§3.8.61).
- **Read, though the standard forbids it** (`TOLERATED`): a UNIVERSAL tag (§31.2.5, which 1988
  modules write); the names in a component list on EXTERNAL, DURATION or TIME, which are not looked up
  (§51.8.6); an exception specification without an extension marker (§49.6), and a name in one that is
  defined nowhere (§53.4); a value or DEFAULT outside its type's constraint (§51.2); an enumeration
  item's number in a constraint that should name the item; and, in a constraint after another, a value
  with parts, a time, a value of named bits or a character in a FROM that the first one does not leave
  (§50.10), since each of these has more than one spelling.
- **Taken for one definition, though the letter has two** (`ALIKE_HERE`): what the next paragraph lists.

**A name alone in an object identifier** is one that X.660 Annex A has for an arc in that place, or else a
defined value (X.680 §32.3, §32.7). Where it is both, it is the arc (§32.8). Some arcs always have their number:
`r-recommendation(5)` and `data(9)` beneath 0 (X.660 §A.3.2); every arc beneath 2, since Annex A does not say
of `country(16)`, `registration-procedures(17)` and those beneath the latter that the name may stand alone, as it
says of the others that it names (§A.5.4, §A.5.5); and every arc beneath one of the root that is called by a name
it got later, as in `{itu-r(0) question(1)}` (§A.6.2). Such a name is the arc's all the same, and no value of the
module is meant by it (X.680 §32.8).

**Encoding instructions.** A module gives a type instructions in a prefix, `[JER: BASE64] OCTET STRING`, where the
reference may be left out if the header says `JER INSTRUCTIONS`, or in an encoding control section at its end
(§31.3, §54). JER's are read by X.697 (02/2021) §8 to §13, and `bcir/tests/asn1_x697_notation.py` holds both front
ends to those clauses. They are nothing to any other encoding rule, nor to which values a type has (§31.1.4).

- **What is not JER's.** XER's say nothing to BASIC-XER and CXER, the two rules for XML that BCIR has (X.693 §8, §9),
  and those of a reference that no one here knows say nothing to any. Both are passed over, and `bcir-asn1c` says so,
  once for each reference (§31.3.2, §54.4). PER's are refused by name, as X.691 §9.3.1 has it of any that is not
  known, and none is known here: X.695 has the way by which they are approved and published, and none of them.
- **What a type has in the end** (X.697 §13). It begins with what the type that it names has, all but a NAME (§9.9),
  and with what `ALL IMPORTS FROM` gives that one here. Then come the other instructions of the control section, in
  their order, and last the prefixes, from the inside out. One takes the place of another of its kind that came
  before it, and a NOT takes that off.
- **What `ALL` and the built-in types mean** is what this module writes: `ALL` the types of its type assignments and
  not those of a value set or a parameterized assignment (§12.2.2), `SEQUENCE` each SEQUENCE in its text, and no
  SEQUENCE OF (§12.3). A TEXT for every ENUMERATED may name an item that some of them do not have, and one in a
  prefix may not (§18.1.1).
- **A string** in a NAME or a TEXT is in quotes, or a list of strings and of characters by their cells (X.680
  §41.8), or the name of such a value in this module or in its IMPORTS (§9.5), and no dummy. A value of a type whose
  characters Unicode does not say, a GeneralString for one, names none, for a name in JSON is a Unicode string
  (§16.1.4).

Where X.697 says nothing, or more than one thing, this is how BCIR reads it. The type of a selection (`a < C`), of
a class's field (`C.&v`) and of an object's (`o.&T`) has what the type that it denotes has, as a reference has. A
NAME before an actual parameter is that of the components whose type its dummy is. A NAME that `ALL IMPORTS FROM`
gives has no effect, as it is one on a type. And a name that BCIR finds in another module though IMPORTS does not
list it has nothing of what is given to all of those (§12.4.2).

**Two definitions of one type.** `DEFAULT v` may name a value of another type than the component's, and
`(T)` may contain another type than the one it constrains, where the two have the same values (§C.6.1,
§51.3). Two enumerations, two lists, and two types with parts have them only if their definitions are
identical (§C.3, §C.4.1). The front end compares what the two were read as, once everything is read: by
then names stand for what they name, and COMPONENTS OF, selection types, instances and automatic tags are
worked out, as §C.3.2 has it. A tag or a constraint on the two types themselves does not count (§C.4.2,
§C.4.3), and inside them it does. The refusal says where they are apart: "the two definitions are apart at
s.e.y". But for the times named above nothing is refused that the letter allows, and these are taken for
one though it has them as two:

- *tags*: of a part tagged more than once only the outermost tag counts, by its class and number; and a
  CHOICE whose root has the context tags 0 to n-1 is compared without them, as the automatic tags they
  may be (§C.3.2.2 h, §C.7);
- *times, EXTERNAL and the two types like it*: only whether there is a constraint on a part of such a type,
  or a DEFAULT of a time, since names and more than one spelling of a time stand in it as written;
- *what is not kept*: a user-defined constraint, an exception specification, a bracket's version number,
  the version brackets of a CHOICE, the parentheses within a union or an intersection, and how a constraint
  was written that comes to the same elements (`(Few)` for `(0..7)`);
- *one value written in two ways*: the DEFAULT of a SET OF in another order;
- *a class or an object set in the definition*: compared by its content, where §C.3.3 takes no two such types
  for identical. RFC 5911, RFC 5912 and RFC 8018 have DEFAULTs of such types that are named values;
- *a type that leads back to itself*: alike if nothing on the way is apart, however far each was written out.

**The order of a module's assignments says nothing**, and nor does the order in which modules that import
from one another are given: a module compiles, or is refused, and its types mean the same, in any order.
The standard gives the order no meaning, and lets definitions lead back to themselves (§3.8.61). So
whatever the front end reads, a type, a constraint, a DEFAULT, a value, an object or a set, may need
something that is still being read. It is then put off, and read again once that is there. Only a label
follows the order: a type written in place in an instance is called after the reference that came first.

- **What needs itself is refused by name**, wherever the reading begins. In `T ::= SEQUENCE { a T DEFAULT
  {} }` the value `{}` has `a` left out, so it has that DEFAULT in it, and so on without an end.
- **A refusal is of the module that is wrong.** One that imports from it is refused for that, with the
  module's name; of several that are wrong, each is told what is wrong in it. An instance of another
  module's parameterized assignment belongs to the module that writes the reference.

**Subtype constraints.** Each element of a constraint is read by its own grammar (§51) and held to the
type that the constraint is on.

- **What applies to what** is Table 11's: a SIZE to strings and lists; a range to INTEGER, REAL and the
  times that have an order; a range in a FROM to the seven string types whose characters have one; an
  inner type constraint to a type with parts. What stands in a SIZE is a constraint on
  `INTEGER (0..MAX)`, and what stands in a FROM one on the string type. So a size below zero is refused
  wherever it is written (§51.5.3), and a type contained in a SIZE gives the sizes that it has from zero on.
- **A value in a constraint** is one of the parent type, in that type's notation, and in the extension
  root that the constraints before it leave (§50.8, §50.10, §50.11, §51.4.2). `INTEGER (0..5) (9)` is
  refused, and `INTEGER (0..5) (3..9)` too, for the end of its range. A wider SIZE or contained subtype
  after a narrower one is legal (§51.3, §51.5.3).
- **An inner type constraint** (§51.8) names components that its type has, in their order, and has
  PRESENT, ABSENT or OPTIONAL where the standard has them. The constraint it gives a component is one
  on that component's own type, read the same way, `CONTAINING` included. One with a contents, table or
  user-defined constraint in it stands alone (§51.8.3).
- **A form of an earlier edition is read only where the caller names it.** An earlier edition let such an
  inner type constraint stand beside other elements, and X.880's module of 1994 writes a user-defined
  constraint so, in one side of a union. Named by the clause that refuses it (`parser.EARLIER`, `--earlier
  "X.680 51.8.3"`; `BCIR_AL_READ_USER_DEFINED_BESIDE` on the C++ front end), the form is read, and the module
  says what it says without that constraint, which no model reads. Under the name a contents or a table
  constraint beside other elements is refused all the same, and so is any of the three in what an `EXCEPT`
  leaves out: a constraint that no model reads leaves nothing out. Nothing names a form by default; the
  grammar corpus names this one for X.880's module, in its manifest entry.
- **What no encoding rule sees leaves the octets alone.** An inner type constraint on a type with
  components changes no encoding. The generated C has one struct and one codec for a type and all its
  subtypes of that kind, and an encoding instruction given to the type holds for them
  (`Asn1Type.unconstrained`). On REAL it is OER's to see (X.696 §12), and chooses the width.

`admit.violations` holds a value to all of it: SIZE, FROM, ranges, single values, contained subtypes,
the parts that an inner type constraint speaks of, and what it says a string contains. Three kinds of
element are not evaluated: PATTERN, the property settings of a TIME and a range of times. Where the
verdict turns on one of them, the checker says that it cannot tell. Where it does not, there is a
verdict: a value in the other part of a union is admitted, and one outside of the other part of an
intersection is refused. `generate.random_value` aims at the same constraints, one of the ways to meet
them at a time, and its search has an end: what has no value within `Budget.search` tries is refused,
with the type's name. No codec reads what an inner type constraint says that a string contains. The
string keeps its octets under every rule, and `tool.transcode` hands them on as they are.

**Information objects.** The object layer is held to X.681 (02/2021) the same way, by
`bcir/tests/asn1_x681_rules.py`: classes and the syntax they give their objects, objects, object
sets and their set arithmetic, the tables a constraint reads, and information taken from objects.

- **A class is its definition**, whatever name a module has for it (X.681 §8.2). Two definitions
  alike in every way are two classes, and an object of the one is none of the other.
- **An object is itself by its content**: its class and what its fields are set to. Two objects
  written alike are one element of a set, so they break no rule on a UNIQUE field (§9.7). A type counts
  there by its notation and its module, and so does a value set that names a type or has an inner type
  constraint in it: written alike in two modules, two such objects are two. A value counts there as it is
  written where it may have several forms, as a time has its texts.
- **A value of a UNIQUE field is one object's in whichever of its forms two objects have it** (§9.7): one
  instant in two texts, a SET OF in two orders, a component left out or written at its DEFAULT, named
  bits with zeros behind them. Their DER tells (X.690 §11). Two local times have none (§11.7.1), and two
  texts of them are two values.
- **A table has all its rows, whichever type is read first.** Its rows are the objects' own, and get
  their types once the module's are built, since the type of an object may hold the set the object is
  in, as RFC 5652's content types do. A field an object leaves out has its DEFAULT there (§9.6).
- **Columns of linked objects** (§13.2 b) are those a constraint names: `&link.&id`. An object
  without the link keeps its row, with those cells empty; a link to no object leaves it no row; a
  link that no constraint names has no effect.
- **A table constraint on a value field** leaves the type the values of its column (X.682 §10.6 b).
  The checker holds a value to them and the generator draws from them; no encoding rule sees them
  (X.691 §10.3.4). An extensible set may have objects that the module does not show, so a value
  outside its column is no error (§12.9).
- **What can be a table constraint is one** (§14.3). `({A})` names an object set wherever a table
  constraint may stand; `({1, 2})` can only be a value.
- **A name in capitals** may be a type's too (X.680 §12.2). Which it is, its assignment says, further
  on or in another module, and the lowering settles that once every module is linked.

Two things are read although X.681 forbids them:

- a set with no objects that is extensible, `{...}`, as an element of a set of another class (§12.10;
  RFC 5958 has one, and no erratum corrects it);
- an object, or a set of them, that is reached from itself through a type (§11.2, §12.2), as long as
  that type can be built before the object or the set is known. The type of an object may hold the set
  that the object is in, as in RFC 5652, or have a component whose constraint or DEFAULT takes a value
  from it. What cannot be built so is refused: a type with a table constraint on a field of its own
  type, over a set that has values of it, would need those values, and they need the type.

One thing is refused by name although X.681 allows it: a SIZE or a FROM that takes its values from the
objects of a set (§15.8).

**The bounds are BCIR's own**, each refused by name:

- a name has at most 1,024 characters, and a number 4,096;
- a table takes at most 65,536 rows to make, which linked columns multiply (§13.4);
- an instance of a parameterized assignment of any kind is at most 64 instances deep, which one that
  changes its own actual parameters would pass without end (X.683 §9.7); names and constraints between
  them do not count, and a chain of those alone may have any length;
- the definitions of a module stand for at most 524,288 types, values and elements of constraints.

The last is there because a line of a module may use the next one twice, so that thirty lines can stand
for more than any machine holds. The front end counts what it makes, before it makes it: each type, each
value with every part of it, each element of a constraint as often as it is written out, the rows of a
table. The largest protocol module that we know, 3GPP's NR RRC, comes to about 47,000.

- **The count is a matter of the definitions**, and not of the order in which they are written, or came
  to be read. What waits for something else is counted when it is read to its end. So a module is refused
  in every order of its assignments or in none.
- **What is one is counted once**: a type under its name, however many use it; an instance, for all the
  references with the same actual parameters; what objects of one class that say the same have in a field.
- **It counts for the module that it is read for**: an instance for the one that writes the reference, and
  what an object has by a DEFAULT of its class for the module of the class. Of modules that import from one
  another the sum is the same in every order. Something that two of them ask for counts for the one that
  asks first.
- **It bounds the work too.** What is not counted is looked up and not searched for, so a module is read in
  steps in proportion to its text and its count. A module takes the types of another as they are, and reads
  anew what it uses of the classes, objects, object sets, values and templates there, which counts for it. So
  what a set of modules stands for is at most the sum of what each of them may.

**Parameterized assignments.** Templates, and the references that instantiate them, are held to X.683
(02/2021) the same way, by `bcir/tests/asn1_x683_rules.py`.

- **A template is held to its rules where it is written**, whether anything instantiates it or not:
  what each dummy can stand for, by its spelling, by what governs it and by every use of it (X.683
  §8.3, §8.5); that each is used (§8.6); that no value, object or set is defined in terms of itself
  (§8.6); and that a type or class that leads back to itself hands on whole dummies, or notation
  without any (§8.7), and has an end (§8.8). What only an instance can show is judged in the instance.
- **An instance is its template with each dummy replaced by what its actual means** (§9.7). A name in
  an actual is the one of the module that writes it, and a tag there has that module's tag default
  (§9.8). Two references whose actuals mean the same are one type, and a template that leads back to
  itself with the same actuals is a recursive type.
- **An actual is what its dummy's governor says** (§8.12, §8.13). A value is one of the governor's
  type, or maps to one (X.680 Annex C). A set selects among the governor's values, and so does a type
  given for a value set (X.680 C.6.4). An object, or a set of them, is of the governing class.
- **A dummy hides the module's names and no identifier** (§8.4). Where a value of an enumerated type
  is written, `red` is the type's item `red`, whatever a dummy of that name stands for.
- **A parameter that is left in an abstract syntax** (§10) has a type once it has its actual.

Beyond the standard, the front end reads a value outside its governor's constraint, as it does
elsewhere (X.680 §51.2); an object set given by its name alone, without the braces of an ObjectSet
(X.681 §12.3); a list or an extension addition as the end of a recursion (§8.8), as X.680 §3.8.61 has
it; a dummy's governor that leads back to its template by a name in a constraint, or by what a class
gives a field (§8.11), since what an actual is does not depend on either; and what no instance shows to
be wrong. The table's `TOLERATED` rows name each case. An actual that is a value of the very type its
instance defines, `P {T, one}` for `T`, is refused by name although §8.11 allows it.

**Table, contents and user-defined constraints** are held to X.682 (02/2021) the same way, by
`bcir/tests/asn1_x682_rules.py`.

- **What an at-notation names.** `@a.b` begins at the outermost SEQUENCE, SET or CHOICE around it,
  and `@.a` at the innermost SEQUENCE or SET; each dot after that goes out by one, a SEQUENCE OF or
  SET OF counted (§10.10). The names lead down from there. The component they end at is of a value or
  value set field of the same class and constrained by the same object set (§10.15), which is one with
  the same objects, whatever its name. It is another component than the constrained one (§3.4.1), and
  not in another alternative of one CHOICE (§10.14).
- **Several at-notations** select the rows that agree with every one of them (§10.19). A row agrees by
  the value of a component, in whichever form the object and the sender have it: another text of a time,
  another order of a SET OF, a component at its DEFAULT or left out. A component that the relation names
  has to be there if the constrained one is (§10.18).
- **A parameter of a user-defined constraint** is a type, a class, an object set, or a value or an
  object after its governor (§9.3), and what it names has to exist. What the constraint is, its
  comments say, and no tool of BCIR's reads those.
- **A contents constraint** stands alone: the string has no other constraint, not by a reference
  either (§11.3).

One thing is read although X.682 forbids it: a relation with a component that is not written within
the type itself, but in a type that it names (§10.13; RFC 5958 and RFC 5912 have such). Refused by
name although legal are a second table constraint on one field (§10.21), a relation with a field
whose type another field holds (§10.19), and an at-notation that names a component outside of the
actual parameter, the constraint or the COMPONENTS OF that it is written in (§10.10), and a table
constraint in an inner type constraint (§10.1); the table's `UNREAD` rows name each case. A table
constraint on a type that is no field of a class is refused too, as X.682 has it (§8.1, §10.1).

**What an open type or a string contains.** An open type has in it the encoding of a value of the
type its row selects, or else of the one that a type constraint on it names, by the rules that the
message is encoded with. A string with a contents constraint has the same (§11.4), or an encoding by
the rules that ENCODED BY names (§11.6). The Python codecs work both out alike, whether the component
that tells the type is beside the open type, further in or further out, and through the lists and
strings that lie between.

- **A type constraint names a type** where every value under it is of that one (X.680 §51.6):
  `C.&Type (INTEGER)`, a union of which each part names it, two constraints in a row, and what stands
  before an EXCEPT. None is named by one that a later version may extend, nor where two types are. In
  an inner type constraint, `WITH COMPONENTS {v (INTEGER)}`, it binds the value, which the checker
  holds to it, and tells the codecs nothing.
- **Two types are one** if they are made of the same, under the same tags and constraints, and what
  leads back to the one leads back to the other. What a type is called says nothing. But `SEQUENCE OF
  Num` and `SEQUENCE OF INTEGER` are two, since XER shows the name (X.680 §26.10), and `SEQUENCE OF n
  Num` and `SEQUENCE OF n INTEGER` are one, since it shows `n`.

- **A decoder** gives the octets as they arrived, and what they say beside them, under
  `<name>.resolved`. **An encoder** takes the octets, or a value as `Contained(value)`.
  `schema.as_contained` makes the first form the second, which is how `tool.transcode` hands a
  message from one rule to another, and `as_octets` the reverse.
- **Octets are of the rule that the message is in**: PER's and OER's own, and BER's as they arrived,
  their outermost length alone written as DER writes it. XER, JER and GSER write the value itself, and
  a value read from their text has DER's octets there, or is `Contained` where DER has none of a part
  that a later version added (§17.3).
- **UNALIGNED PER has bits in a BIT STRING.** An encoding there is not padded to an octet, and one of no
  bits is a single 0 bit (X.691 §11.1.3.2): 5 in `BIT STRING (CONTAINING INTEGER (0..7))` is three bits,
  and `03A0` with their number. An OCTET STRING has whole octets, and so has either string by every other
  rule, ALIGNED PER included. The clause leaves a sender no choice, so a string with a bit more or less
  holds no encoding of the type under BASIC-PER either.
- **ENCODED BY** may name DER, BER, each variant of PER and OER, BASIC-XER, CXER, JER, or RFC 3641's
  GSER. Under any other object identifier the octets stay as they are, and an encoder refuses to make
  them from a value. A string that has ENCODED BY keeps the octets its sender gave it, whatever rule
  the message is written in next.
- **What nothing tells the type of stays octets**: an open type that no component is related to, or
  one whose rows have several types or none, since an extensible set may have objects that the module
  does not show, if no type constraint names a type either. The binary rules and BASIC-XER carry those
  octets, and the other text rules refuse them by name.
- **A string that is no encoding of what it should contain** is not refused by a decoder.
  It gives it without a value beside it, and the checker reports it. JER and XER have the value
  itself in their text, or the digits of a text of their own, and refuse any other.

`admit.violations` holds a value to these constraints too, and is told the rule whose octets the
value has in it (`rule`, DER's by default); a component that is left out is held to its relations at
its DEFAULT. `generate.random_value` draws related components together, from one row, and
gives open types as octets of the rule asked for (`octets`), or as `Contained` values.

**A DEFAULT with an open type in it** is a value, and no rule's octets: its octets under each rule are
that rule's. The generated C has a constant for each. Where nothing tells of which type the open type
is, there are only the schema's octets for it, which are DER's: `020105` is 5 there, and 261 in OER and
PER. The decoders of BER and DER give a component that was left out those octets. Those of the other
rules, and the transcoder, leave it out of the value too. What a peer sent there by OER or PER is its
own value, even if it is those very octets, and never the DEFAULT. The generated C refuses such a
DEFAULT by name for COER, UPER and APER.

The octets of a DEFAULT may hold a value of the very type that the component is in, with the component
left out of that too: `T ::= SEQUENCE { v OCTET STRING (CONTAINING T) DEFAULT '3000'H }`. Filling it in
would go on without an end, so on every rule a decoder leaves such a component out of the value, which
says the same. CXER writes every DEFAULT out, and refuses the type's value by name. The checker reports
an open type whose value has no end; a string has the octets it has, whatever they say.

**What a canonical decoder compares.** A canonical rule sends no component at its DEFAULT, and sorts
the elements of a SET OF by their encodings. A decoder asks both of the octets that arrived, not of
the value it read encoded once more. A component of a later version, which differs from its DEFAULT
only in an addition that this version does not know, is therefore read and not refused, in the
generated C and in CANONICAL-JER too. An element of a SET OF is placed by the encoding
that it has by itself, which begins at an octet boundary (X.691 11.1, 22.1). Aligned PER can pad an
element otherwise where it stands in a message, so on no rail are the bits compared as they stand
there.

**Named bits of another version.** A canonical rule has one encoding for a value, and its decoder takes no
other. There is one exception, and only between versions of a type. CANONICAL-PER sends named bits in the
fewest that the SIZE allows (X.691 §16.3), and the additions behind a marker in that SIZE differ from version
to version (X.680 §7). So a decoder takes each number of bits that some version sends. The value has the bits
that came, and is written again in the fewest that this version has. With `SIZE (4, ..., 1 | 2)` the value
`{a}` may come in four bits, in two and in one, and is written in four. Three bits are refused: the sender
of a size that is not ours has our additions too, and would have sent one. No other canonical rule needs
this. OER and JER see no SIZE with a marker, DER and CXER have no 0 bits at the end, and so each version of a
type writes a value as the others do.

**In the generated C** an open type is resolved by INTEGER components beside it, mandatory or
OPTIONAL ones of the extension root. One that any other component tells, or a type constraint, is
there as its octets. A
DEFAULT is refused by name if an open type in it is told by a component outside of it. A string with a
contents constraint is there as the string it is: the caller makes what is in it, and reads it, with the
codec of the type that it contains. For a root that a BIT STRING contains, in what a table has for an
open type too, UPER has `encode_bits` and `decode_bits`, which give and take a number of bits.

An encoder takes the elements of a SET OF in any order, and allocates nothing to sort them. COER's and
PER's write a message in one pass if every set in it is given in the canonical order, as a decoder
gives it. If one is not, they write the message a second time and sort. So no element is encoded more
than twice, however deep the sets stand in one another, and the sort of n elements takes no more than
n log n comparisons. The second pass needs room in the output buffer behind what it writes: sixteen
octets for each element of a set while that set is written, and the set's encoding once more. Without
it the answer is `E_SPACE`. A set to be sorted whose encoding has 2^32 - 1 bits or more is refused with
`E_LIMIT`. DER's encoder sorts within its output and needs no more room than the encoding.

Imports are resolved by the module's object identifier first and then by its name. No two lists of one
module have the same identifier, nor has one the module's own (§13.16 e). Of two modules at hand with one
identifier, as where two documents print the same module, the one is meant that the list names, then the
one in the source where a name is sought first. An identifier may be a value reference, or begin with one
(§13.9): what it stands for is followed before the modules are linked, over 64 definitions and lists of
IMPORTS and 128 arcs at the most. Any other, as `{ 1 3 n }`, and one that is longer, is read when the module
is, and refused where it is of another module than the one that the name has led to (§13.11). Such a
reference is of type OBJECT IDENTIFIER, and is taken from no module that one identifies (§13.9 b).

A module without an IMPORTS clause takes from the modules that its external references name, `Lib.Type`
(§13.17). Three spellings real modules use are read although X.680 asks for more: an identifier left out of the
`SymbolsFromModule` (§13.12; 3GPP's S1AP), a listed symbol its module does not have, refused only
where it is used (RFC 5911), and a symbol no list names that exactly one imported module assigns
(RFC 6960).

A module read without one that it takes from (`compile_module` alone, `corpus.census(…, absent=True)`,
`BCIR_AL_ABSENT`) is refused only where a type needs what is missing, and is told the name and the module
that is not there, be it named in IMPORTS or by a module at hand that passes the name on. A class, an
object, a value or an encoding instruction that no type uses is passed over, and so is a name in capitals
that leads there, by whatever other names, for nothing at hand says whether it is a class's or a type's.
Nor does anything say whether braces after such a name in an object are actual parameters (§9.2); an
object that cannot be read otherwise needs what is missing. A name that a module at hand does not have is
another matter: it is refused as one that this module does not offer, whether a type needs it or not.

### 17.4 X.692 ECN

ECN is where an encoding stops being a fixed rule and becomes a **specification with its own
digest**. Two rails have it.

**The codec** is made of the text of X.692 (02/2021) clause by clause, and writes and reads values.

- **What is read.** `ecn_notation.py` reads an encoding definition module or the encoding link module, with what
  Annexes A to C change in X.680, X.681 and X.683, writes the one canonical text of it, and digests that.
  `ecn_defined.py` has the defined syntax of clauses 20 to 25, `ecn_generated.py` the structures that ASN.1 types and
  renames clauses generate (§11, §15), and `ecn_spec.link` what every name stands for. Each assignment is checked,
  used or not.
- **What is decided once.** `ecn_plan.Planner` follows the application point (§13.2.10) from a type to the object that
  encodes each place, and makes a graph of operations. What the specification alone decides is decided there, and
  refused there: a class that no object encodes, handles that are not told apart, a condition that nothing meets.
- **What is encoded.** The spaces, pointers, paddings, justifications, determinants, handles, orders and reversals of
  clauses 21 to 23, `#OUTER` (§25), a structure in the place of another (§22.1), the options that an object leaves to
  the encoder (§17.7), the mappings of values (§17.4, §19; `ecn_mappings.py`), clause 24's nineteen transforms both ways
  (`ecn_transforms.py`), and the seven built-in sets (§18.2; `ecn_builtin.py`), CER among them. PER's constructors
  stand around parts that other objects encode. BER, CER and DER do not, for a length goes before all that is in them.
- **What a value is.** What the rules of text have (§17.2): the value of an open type, and of a string with a contents
  constraint, is its octets of BER, read by the type that a table or a type constraint tells. Each way in which it is
  told may have an encoding of its own (§13.2.10.2). A part that a later version added is a `schema.Later` (§17.3) in
  the sets of PER, DER and CER.
- **What it costs.** Time in proportion to the encoding, and no size, count or pointer is believed beyond the last bit.
  What takes no bits is counted for the whole message, and 64 structures stand within one another, as on every rail.
  An encoder looks at 4,096 places at the most for an element that a pointer leads to, and at as many numbers on either
  side where a field cannot say the one that it is told. A field that says how many units an encoder's option is to
  have gets 2^24 bits at the most.
- **In C.** `cgen_ecn_codec.py` writes the plan of a specification as constant tables, and `runtime/c/bcir_ecn_codec.c`
  encodes and decodes by them, with the oracle's octets, values and refusals (`bcir/tests/test_cgen_ecn_codec.py`).
  The runtime is freestanding, allocates nothing and does not call itself: what is at work stands in scratch memory
  that the caller gives, and too little of it is an answer of its own. How much is enough, two more functions tell
  ahead of a call: `bcir_ecn_decode_scratch` for a message of so many octets, and `bcir_ecn_encode_scratch` for a value
  of so many values into an output of so many octets. They add up numbers that the generator counts into the tables,
  and look at no message and no value. With the amount that is told a call does not answer that the memory is too
  small. It is enough for every message of the size, so it is a few times what one call takes; it is more where a
  structure stands within itself, and where the tables have elements without bits it is what 2^20 of them take, which
  is how many a message may have. How deep a structure may stand within itself is counted by the bits that stand
  before the next level, so that the amount is enough for a message that is cut as well. A caller that lets a message
  have fewer elements without bits says so (`bcir_ecn_bounds`): `bcir_ecn_decode_within` refuses a message beyond
  that as it refuses one beyond the runtime's own bound, and `bcir_ecn_decode_scratch_within` tells what is enough
  for the others. A bound is made tighter and never wider. What is counted is what the oracle counts with the same
  bound (`ecn_codec.Bounds`): each element that is read in no bits, and within a type that PER encodes as one the
  elements of its lists and the characters of its strings alone. A message within the bound is read as it is without
  one. One that is beyond it and refused besides is refused on both rails; where PER encodes a string as one with
  what it contains, the oracle reads what the string contains once it has read what stands around it, and the
  runtime where the string stands, so each says what it meets first. Two boundaries are the runtime's: a number has
  64 bits (`BCIR_ECN_RANGE` beyond them, never a wrong number), and a list of transforms works on 64 elements at the
  most. The four sets of PER have tables (§18.2). The ALIGNED variant fills up to an octet where X.691 §11.1.4 has
  one begin, and a decoder refuses another bit than a zero there. By CANONICAL-PER the elements of a SET OF stand in
  the order of their encodings (X.691 §22.1) and no component is there at its DEFAULT (§19.5), and a decoder refuses
  what is otherwise. A set in that order has tables where the oracle has the set and all within it in one operation.
  Where an object of the specification encodes something within it, the oracle refuses the plan, and the generator
  refuses it in the same words. The generator refuses by name what it does not write as tables: the options of an
  encoder (§17.7), a random order (§22.10.4), open types (§23.10), the sets of BER, DER and CER (§18.2), contents by
  the rules after `ENCODED BY` (§22.11.2.2), and of PER what has an extension marker or named bits, and the types
  whose contents are X.690's (REAL, OBJECT IDENTIFIER, the time types, GeneralString and its like).
- **What is refused by name, with its clause:** what no structure of an ASN.1 type, no built-in set and no form of
  Annex D asks for. The longest list is of BER, CER and DER around a part of another object (§18.2.4), of the options
  in another form than the defined syntax beside a handle (§17.7.3), of a random order beside a component that is there
  or not and has no handle (§22.10.4), of a structure in the place of a tag (§22.1.3), and of a checksum in reversed bits.

Where the text leaves something open or says two things, the module that has the choice says which reading it has, in
the words before its code.

**The rail before it is retired** (2027-01-02, by the owner's decision). It had the class, object and object-set
model, the encodings that a user defines, and a reader of clause 20's defined syntax; it wrote and did not read, and
its generated C was an encoder alone. R25 and the frame header stood on it until 2027-01-01 and stand on the codec
(`BCIR-FrameHeader.ecn`, `ecn_plan.frame_header_codec`). Its reader took a text of the frame header that is not
X.692's in four places, each of which the codec refuses (`test_asn1_ecn_frame`), and for every value of the header it
gave the octets that the codec gives. The packet codecs (`bcir/net/`) run on the codec: each of their nine modules is
X.692's own notation but for `#BCIR-CHECKSUM`, which a reader has to allow.

ECN answers a question the other rules cannot: a scaled-length frame header that none of
DER, canonical PER, COER or CJER reproduces. Canonical PER lands on the same octet *count*
and different octets, so the gap is expressiveness rather than size — and a test fails if any
candidate ever matches.

### 17.5 Plans, and why an ECN encoding is not a sixth column

`encode_plan.py` compiles a schema into a deterministic descriptor the C emitter executes,
and `jer_plan.py`/`graph.py` do the same for the JSON rail. An ECN encoding is **not** a
sixth column in that plan: the plan describes an ASN.1 *type*, while a frame header's wire
order and reserved bits are properties of an encoding *structure*. `EncodeNode` has a slot
for neither, and adding them would make a node's meaning depend on which candidate read it.
It is a third compilation with its own version counter and its own digest.

The descriptor of a JER plan says all that it takes to read a text of its type and to write the canonical one:
the names as they are in the text, the kinds of JSON value, sizes, DEFAULTs, what a string contains, the order of
an array, and where a later version's members may stand. A peer that has its octets and nothing else answers as
the oracle does (`bcir/tests/test_asn1_jer_peer.py`). What no table can say is refused when the plan is compiled: an
open type, whose type a value beside it tells, and with it EXTERNAL and INSTANCE OF. The C reader
(`bcir_jer.c`) knows the grammar of JSON and the limits, and no type; whether a document is one of a type, and the
canonical one, is the oracle's to say.

### 17.6 Encoding selection, and the two-truth boundary

`K_BCIR` may select encoding rules the way it selects a lane width, governed by three laws
that this section restates because they are where encoding selection most easily goes wrong:

- **legality first** — an encoding is a candidate only if the abstract value is
  representable in it. That is a verifier question and never a cost question.
- **two-truth (§14)** — a measured encode/decode cost is *graded* truth. It informs
  selection; it never becomes a legality verdict.
- **canonical or excluded** — see §17.2.

Selections are certified (`certified.py`): a certificate names the evidence, and a frozen
cost table names measurements rather than a string. On this host both of the selection gates
are answered, and the two axes disagree — COER wins encode while CANONICAL-PER-ALIGNED wins
schema-directed decode. A single-row table would have hidden that, which is the reason there
are two.

Where a rule belongs in a system is the same law one level up (`placement.py`). A boundary names the
properties that it requires of an encoding: one encoding for a value, whole octets for every field, a fixed
size, a bound, a reader that needs no schema, text. A rule that lacks one is no candidate at that boundary.
Among the rules that are left the fewest octets decide, and a verdict says how far it reaches: the
requirements alone decided, or the layout report proves it for every value, or it took the values of a tape.
Times decide nothing there. The record is [`research/BCIR_ENCODING_RULE_PLACEMENT_2027-01-01.md`](research/BCIR_ENCODING_RULE_PLACEMENT_2027-01-01.md),
which `tools/asn1/placement.py --check` holds to the code. It places ECN where the octets are given from
outside, COER on fixed records and control records, UPER on numbers in bulk that are stored or sent, DER on
what is signed or named by a digest, canonical JER on what a person writes, and no rule on words that a loop
reads in the order of its host.

Where every encoding of a type has the same places, a field is read where it lies (`views.py`): a record
under COER, an array of a fixed size under UPER or COER. `views.view` writes one header of `static inline`
functions over `<stddef.h>` and `<stdint.h>`. Its `check` accepts exactly the octets that the decoder accepts,
and after it a getter is a load. The extents are the layout report's, and what has no fixed place is refused
by name.

A certificate is for one schema. Its `schema_digest` is the type's identity
(`identity.schema_identity`): the same for two types exactly if they are one (§17.3) and their
modules give them the same encoding instructions. What a type is called, the order of a module's
assignments, and where a type that leads back to itself is entered say nothing in it.

### 17.7 The C twins' contract

Each twin is **freestanding** — `<stddef.h>` and `<stdint.h>` only, no allocation, no libc,
no recursion — and **total**: for any octets and any plan, every entry point returns a status
and never reads outside the buffer it was given. A width, count or fragment header that would
run past the end is a diagnosed refusal, not a read.

Nothing is copied. A decoded string is reported as an offset and a length into the caller's
own buffer, because the caller already owns it and a decoder that copied would be choosing an
allocation policy on the caller's behalf. Where PER leaves a string on a non-octet boundary —
X.691 §16.6 permits exactly that, in both variants — the exact bit offset is reported and the
octet index is withheld, since an index rounded down to the containing octet names plausible
bytes that are off by a few bits.

The twins are gated under `-Werror` at `-std=c11` and `-std=c2x`, compared at `-O0` against
`-O3`, and fuzzed under ASan/UBSan with the **plan** fuzzed alongside the octets — a
descriptor and a document that came from different places is the ordinary case, not the
exotic one.

## 18. Conformance profiles and external-contract boundary

This reference defines semantics; an implementation must name the profile it supports
and reject work outside it. The current profiles are:

- **MLIR law profile:** ODS/TableGen dialects plus `-bcir-verify` R1–R25 and the
  documented optimizer/GEM passes. A successful parse is not a lowering guarantee.
- **Python oracle profile:** executable semantic, planning, GEM, model, and codec
  reference. It is the differential oracle, not an alternative normative syntax.
- **C-front profile:** the driver-oriented C subset documented by
  [`CFRONT_GUIDE.md`](languages/CFRONT_GUIDE.md), with the explicitly scoped verifier
  surface and route-to-resident-compiler fallback. It must not claim complete ISO C23.
- **LLVM AOT/JIT profile:** exactly one selected, two-read/one-write elementwise
  add/sub/mul claim on the Python path. Additional executable claims are a hard error.
  The kernel takes its trip count at runtime under the **tail contract**: a vector
  kernel bounds its `<W x …>` loop by `n & -W` and finishes the remainder in a scalar
  epilogue, so it is bounds-safe for any `n` at the selected width; R12 holds the mask
  and the epilogue, and the self-check harness drives every kernel with a non-divisible
  count, a sub-width count and zero behind canaries. The kernel carries the claim's declared
  alias facts (§12), and every self-check binds one buffer per declared resource, so an
  in-place claim runs in place.
  MLIR `bcir-aot` is partial preparation and may leave mixed BCIR/GEM/LLVM operations.
- **x86 ordinary-entry profile:** long-mode C handoff, descriptor/segment operations,
  and the accepted ordinary interrupt/trap vectors described in §11. It excludes reset
  transition, NMI/IST/paranoid entry, and unmodeled feature policy.
- **BCIRQ8 decoder-artifact profile:** the complete v1 contract in §16, including
  canonical order, CRC/bounds checks, provenance hashes, and tied/untied heads.
- **ASN.1 interoperability profiles:** the MLIR law profile is the whole of X.690
  (02/2021) clause 8 over X.680 tag assignments, restricted by clauses 10 and 11 on
  emission — **DER out, BER in**. CER is accepted as BER input and never emitted.
  The shared Python schema/oracle additionally implements the documented subsets of
  X.681 information objects, X.682 constraints/table resolution, X.683
  parameterization, canonical aligned/unaligned PER, COER/OER, CXER/XER, Python-oracle
  JER with all six X.697 instruction families, and <!-- claim: ecn-codec-parts-built -->**X.692's ECN as a codec** — the
  notation read from module text, the built-in sets, clause 20's defined syntax, and a plan
  that encodes and decodes, in Python and as tables for C (§17.4). Each profile
  has its own explicit exclusions and C coverage in
  [`BCIR_ASN1_BUILDOUT_ROADMAP.md`](BCIR_ASN1_BUILDOUT_ROADMAP.md); the MLIR
  `asn1_rules` attribute names every one of them, and R24's emission check is stated
  over canonicality rather than over X.690.
  Module text is compiled by the X.680 front end (`bcir/frontends/asn1/`, the
  `bcir-asn1c` CLI), and unsupported notation fails closed. JER remains JSON text and has
  no *standardized* canonical variant — BCIR emits its own, which is why §17.2 names it
  that way rather than "CJER". <!-- claim: jer-has-all-three-rails -->It **does** now have all three rails: the scalar C twin
  (`bcir_jer.c`), the MLIR family/profile inside `asn1_rules`, and the direct-claims plan
  (`jer_plan.py`); [`BCIR_ASN1_JSON_ROADMAP.md`](BCIR_ASN1_JSON_ROADMAP.md) owns what
  remains of that promotion path.
- **BCAB artifact-bundle profile:** canonical multi-image directory, integrity checks,
  standard payload identity, deterministic compatibility selection, and Python/C/C++/MLIR
  parity. Its additive ASN.1 projection provides DER/BER, COER/OER, and canonical
  aligned/unaligned PER transfer syntaxes without changing native BCAB kind IDs or
  bytes. Payload assembler, linker, loader, and ISA semantics remain external standards.

The following versioned contracts are adjacent to BCIR semantics but have dedicated
normative documents because their byte/lifecycle evolution is independent:

- StreamPack v1–v4: [`BCIR_STREAMPACK_ABI.md`](kernel/BCIR_STREAMPACK_ABI.md), whose
  native octets stay frozen; its **additive** ASN.1 module and DER projection live in
  [`BCIR_ASN1_X690_ABI.md`](BCIR_ASN1_X690_ABI.md);
- Artifact Bundle v1: [`BCIR_ARTIFACT_BUNDLE_ABI.md`](kernel/BCIR_ARTIFACT_BUNDLE_ABI.md);
  its additive ASN.1 projection is specified by
  [`BCIR_ASN1_X690_ABI.md`](BCIR_ASN1_X690_ABI.md);
- schema-bound JER compilation:
  [`BCIR_ASN1_JSON_ROADMAP.md`](BCIR_ASN1_JSON_ROADMAP.md), which keeps JSON off the
  privileged execution path;
- BTLM telemetry frame and signal meaning:
  [`TELEMETRY_FRAME_ABI.md`](kernel/TELEMETRY_FRAME_ABI.md) and
  [`SIGNAL_REGISTRY.md`](kernel/SIGNAL_REGISTRY.md);
- direct RuntimeChannel and future driver UAPI/IPC:
  [`BCIR_DRIVER_KERNEL_ROADMAP.md`](kernel/BCIR_DRIVER_KERNEL_ROADMAP.md).

RuntimeChannel v1 is an in-process hook contract, not a stable Linux userspace ABI. No
pointer may cross a future process/kernel boundary; adapters use fixed-width structures,
byte offsets, generation-tagged handles, explicit ownership, cancellation, timeout,
restart, and backpressure semantics.

Conformance is evidenced only by the applicable executed gates. Generated
[`STATUS.md`](STATUS.md) is an inventory and a clean skip records missing capability; it
does not turn an unexecuted architecture, toolchain, transport, or device path into a
supported one.

## 19. Thesis

> BCIR is a registry-first, phase-ordered, lane-typed, cost-governed
> correspondence IR. K_BCIR is the IR-level optimization calculus that selects
> legal physical realization paths. GEM is the execution IR that hydrates
> selected correspondence paths into streamed lane schedules. MLIR is the
> bootstrap framework used to define, verify, rewrite, and lower BCIR until BCIR
> has enough mass to become its own compiler toolchain.

---

*A dated, source-level system report that used to be appended here (HEAD `997511de`, 2026-08-10)
now lives at [`research/BCIR_SYSTEM_REPORT_2026-08-10.md`](research/BCIR_SYSTEM_REPORT_2026-08-10.md).
The current capability snapshot is [`REPO_CURRENT_STATE_AUDIT.md`](REPO_CURRENT_STATE_AUDIT.md)
and the live inventory is generated [`STATUS.md`](STATUS.md).*

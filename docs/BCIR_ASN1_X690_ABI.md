# BCIR ↔ ASN.1 / X.690 binary format compatibility (normative)

BCIR speaks **ASN.1** as an interoperability rail. This document is the normative
contract: which encoding rules BCIR emits and accepts, how StreamPack and the Artifact
Bundle project into ASN.1 modules, and which laws hold across the boundary.

Standards implemented:

- **Rec. ITU-T X.690 (02/2021) | ISO/IEC 8825-1:2021** — BER, CER and DER.
  Erratum 1 (09/2021) redraws Figure 4 and changes no normative rule.
- **Rec. ITU-T X.680 (02/2021) | ISO/IEC 8824-1:2021** — the tag assignments,
  type notation, and the SET component ordering DER inherits (§8.6).

Rails: `bcir/asn1/` is the executable reference; `runtime/c/bcir_asn1.{h,c}` is the
freestanding C twin. Both must agree, and `bcir/tests/test_c_asn1.py` gates it.

This document is intentionally limited to the normative X.690 rail. The wider
repository also implements bounded profiles of X.681/X.682/X.683, PER, OER, XER,
Python-oracle JER, and ECN's built-in model. Their exact states and remaining native
gaps are recorded in [`BCIR_ASN1_BUILDOUT_ROADMAP.md`](BCIR_ASN1_BUILDOUT_ROADMAP.md)
and [`BCIR_ASN1_JSON_ROADMAP.md`](BCIR_ASN1_JSON_ROADMAP.md).

## 1. The stance: DER out, BER in

**BCIR emits DER and only DER. BCIR accepts the full BER surface on input.**

This is not a preference. BCIR digests, replays, and byte-compares its artifacts — a
StreamPack has a provenance digest, a plan is replayed from its manifest, and the
parity gates compare octets. BER's sender's options make a value's encoding
non-unique: the same abstract value can be spelled with an indefinite length, a
constructed string, a non-minimal length, or `TRUE` as any non-zero octet. An
artifact whose octets a *peer* gets to choose cannot carry a meaningful digest.

DER (X.690 clause 10 + clause 11) removes every one of those choices, so the
projection of a given StreamPack is a single, reproducible byte string.

**CER is deliberately not implemented.** §9.1 makes the indefinite length form
*mandatory* for constructed encodings, which is irreconcilable with a frozen,
digested artifact. A CER encoding is accepted on input like any other BER encoding;
it is never emitted.

Accepting BER on input is the interoperability half: a peer built against a BER
toolkit remains able to talk to BCIR. `bcir.asn1.reencode_as_der` is the conversion
point — it takes a peer's BER and returns the canonical octets, which is where a
foreign artifact becomes something BCIR can store and digest.

| Direction | Rules | Entry point |
|---|---|---|
| emit | DER only | `encode_der`, `Module.encode`, `streampack.encode_pack` |
| accept, trusted store | DER only (`Strictness.DER`) | `decode_der` |
| accept, foreign peer | full BER (`Strictness.BER`) | `decode_value` |
| normalize | BER → DER | `reencode_as_der` |

The Artifact Bundle adds DER/BER, COER/OER, and canonical aligned/unaligned PER
projections through `bcir.asn1.artifact_bundle`; each keeps the emit-canonical,
accept-basic posture defined by its own encoding rules.

## 2. Coverage

The whole of X.690 clause 8 is implemented: BOOLEAN, INTEGER, ENUMERATED, REAL
(binary bases 2/8/16, ISO 6093 decimal NR1/NR2/NR3, and the four SpecialRealValues),
BIT STRING, OCTET STRING, NULL, OBJECT IDENTIFIER, RELATIVE-OID, OID-IRI,
RELATIVE-OID-IRI, SEQUENCE, SEQUENCE OF, SET, SET OF, CHOICE, prefixed/tagged types
(§8.14 implicit and explicit), open types, the restricted character strings, the
unrestricted character string, the useful types, and the TIME family
(TIME/DATE/TIME-OF-DAY/DATE-TIME/DURATION).

Clause 10 and clause 11 are enforced. The two rules that need a *type definition* —
§8.9.3 OPTIONAL/DEFAULT presence and §11.5 DEFAULT-value omission — live in the
schema layer (`bcir/asn1/schema.py`), because a schema-free walk cannot see a
component's DEFAULT. Everything else is checked structurally by `der_violations`,
on both rails.

The schema layer also holds an extensible type to its versions. A SEQUENCE's addition is
there only with every mandatory one before it, and a version bracket with its mandatory
members or not at all (X.680 §25.13, §25.15). An element this version does not know is passed
over at the insertion point of a SEQUENCE and anywhere in a SET, and under DER it must itself
be DER; anywhere else it is refused as out of place. The generated DER/BER codecs
(`bcir/asn1/cgen_der.py`) hold the same rules
([`BCIR_LANGREF.md`](BCIR_LANGREF.md) §17.3).

Out of scope **for this X.690 contract**, not absent from the repository: X.681
information object classes, X.682 constraints, X.683 parameterization, X.691 PER,
X.692 ECN, X.693 XER, X.696 OER, and X.697 JER. Their implementations do not expand
what this document's DER/BER projection claims. A type the X.690 schema projection
cannot express is a type this rail does not silently approximate.

### 2.3 BCIR module identifiers

The final arc follows `1.3.6.1.4.1.62596`. The Unicode LangRef gate checks
every module declaration and reserved projection identifier in `bcir/asn1/`
against this inventory. Arc 5 was the first free positive arc.

| Arc | Declaration |
|---:|---|
| 1 | streampack.py |
| 2 | artifact_bundle.py |
| 3 | execution_plan.py |
| 4 | control_plane.py |
| 5 | unicode_record.py |
| 6 | knowledge_epoch.py |
| 32 | dialect.py |
| 33 | manifest.py |
| 34 | graph.py |

[BCIR-Knowledge](../bcir/asn1/BCIR-Knowledge.asn1) adds `KnowledgeEpochV1`
and `EpochCertificateV1`. The [installed reader](../bcir/asn1/knowledge_epoch.py)
bounds each input at 65,536 bytes. The epoch contains 1–64 unique
catalog generations in digest order and at most 256 sets ordered by
catalog and descriptor. Each set references the exact row order of
its catalog. Registry and selected-revision pins appear together.
Identity hashes canonical DER even after BER input. The detached
certificate hashes the exact artifact bytes. See [AIS-1](BCIR_AI_SYSTEM_ROADMAP.md#31-one-identity-the-knowledge-epoch-ais-1).

[BCIR-Unicode](../bcir/asn1/BCIR-Unicode.asn1) carries an ordered sequence of
character records. The [wire contract](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/UNICODE_LANGREF.md#12-der-character-records)
defines its limits and checks. The [R24 fixture](../mlir/test/passes/unicode_records.mlir)
declares an additive projection and distinguishes DER output from BER input.
The C oracle compares X.690 structure and verdicts. Semantic character checks
run in the typed Python reader and the catalog gate. UC-9 Arabic adds
`UnicodeRecordPages` on arc 5. The outer DER sequence has exactly two
tables under the original byte budget. A full first page and increasing
scalar order across both pages make the split unique. One digest binds
the entire file. The original record and lookup tags remain fixed.

SLM-4 adds `LookupInputs` and `LookupEnvelope` on that same arc (5).
Existing tags and `UnicodeRecords` bytes stay fixed. The
[lookup binding](../bcir/asn1/unicode_record.py) checks the schema limits
and SHA-256 of canonical DER inputs. A typed BER read normalizes before
replay. The [reviewable decisions](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/tools/unicode/LOOKUP.md#replay)
remain outside that address. The service recomputes them with trusted
inputs and fresh permissions. A valid address alone confers no authority.
The [envelope checks](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/tools/unicode/envelope_checks.py)
exercise A1–A5 with the compiled schema, C structure oracle and R24 projection.

## 3. The BCIR-StreamPack module

The native StreamPack wire format ([`BCIR_STREAMPACK_ABI.md`](kernel/BCIR_STREAMPACK_ABI.md))
is **frozen and unchanged**. The ASN.1 module is an *additional transfer syntax for
the same abstract value*, not a replacement.

The projection is of the abstract StreamPack, not of its octets. Wrapping the native
bytes in an OCTET STRING would have been trivial and useless — a peer could not read
a field without implementing BCIR's format. Every field is named, so an ASN.1 peer
can consume a BCIR plan with nothing but the module below.

The text below is not a transcription: it is
[`bcir/asn1/BCIR-StreamPack.asn1`](../bcir/asn1/BCIR-StreamPack.asn1) verbatim, the
file the X.680 front-end compiles (a test asserts the two are identical). The
compiled model produces byte-identical DER to the hand-built one in
`bcir/asn1/streampack.py` for every corpus program, so this module IS the schema
rather than a description of one.

```asn1
BCIR-StreamPack { iso(1) identified-organization(3) dod(6) internet(1)
                  private(4) enterprise(1) 62596 1 }
DEFINITIONS IMPLICIT TAGS ::= BEGIN

  StreamPack ::= SEQUENCE {
      version        [0] INTEGER DEFAULT 1,
      sourcePlan     [1] UTF8String,
      topoGen        [2] INTEGER DEFAULT 1,
      mapGen         [3] INTEGER DEFAULT 0,
      dataGen        [4] INTEGER DEFAULT 0,
      pipelineDepth  [5] INTEGER DEFAULT 1,
      segments       [6] SEQUENCE OF LaneSegment,
      prefetches     [7] SEQUENCE OF Prefetch  DEFAULT {},
      blocks         [8] SEQUENCE OF Block     DEFAULT {},
      traceNotes     [9] SEQUENCE OF TraceNote DEFAULT {},
      generations   [10] SEQUENCE OF Generation DEFAULT {} }

  LaneSegment ::= SEQUENCE {
      name           [0] UTF8String,
      claimId        [1] INTEGER,
      phaseId        [2] INTEGER,
      lane           [3] Lane,
      width          [4] INTEGER,
      opcode         [5] UTF8String,
      reads          [6] SEQUENCE OF INTEGER,
      writes         [7] SEQUENCE OF INTEGER,
      prefetch       [8] UTF8String OPTIONAL,
      fenceBefore    [9] SEQUENCE OF UTF8String DEFAULT {},
      fenceAfter    [10] SEQUENCE OF UTF8String DEFAULT {},
      dispatch      [11] Dispatch  DEFAULT core,
      channel       [12] UTF8String DEFAULT "host" }

  Lane     ::= ENUMERATED { u(0), ux(1), t(2), ggg(3), a(4), h(5) }
  Dispatch ::= ENUMERATED { core(0), pim(1) }

  Prefetch ::= SEQUENCE {
      name           [0] UTF8String,
      distance       [1] INTEGER,
      targets        [2] SEQUENCE OF INTEGER,
      hint           [3] UTF8String DEFAULT "T0",
      pattern        [4] UTF8String DEFAULT "linear",
      buffers        [5] INTEGER    DEFAULT 1 }

  Block ::= SEQUENCE {
      base           [0] INTEGER,
      count          [1] INTEGER,
      strides        [2] SEQUENCE OF INTEGER DEFAULT { 1 } }

  TraceNote ::= SEQUENCE {
      claimId        [0] INTEGER,
      srcHash        [1] INTEGER DEFAULT 0,
      traceHash      [2] INTEGER DEFAULT 0 }

  Generation ::= SEQUENCE {
      rid            [0] INTEGER,
      mapGen         [1] INTEGER DEFAULT 0,
      dataGen        [2] INTEGER DEFAULT 0 }

END
```

Design notes worth stating because they are the non-obvious choices:

- **Enumerations are ENUMERATED, not INTEGER.** `lane` and `dispatch` are closed sets
  in BCIR; X.680 §20 says exactly that, and it lets a peer's schema reject an unknown
  lane rather than silently accept `250`.
- **DEFAULTs mirror the native format's implicit ones.** The native encoder emits v1
  bytes when no v2/v3 feature is used; the same values are DEFAULTs here, so §11.5
  omits them. This is why the DER projection is *smaller* than the native encoding on
  the corpus — the native format writes every field unconditionally.
- **The module OID is in private-enterprise space.** It needs no registration and can
  never collide with an allocation made by a registration authority.
- **`stride_k` is not projected.** The native segment record reserves it as a constant
  zero and carries stride per-claim, so projecting it would add a field that never
  varies.
- **The projection version is independent of the native StreamPack version.** The
  module can gain a field without the native format moving, and vice versa. The
  projection is at version 2 (`PROJECTION_VERSION`): version 1 had no `generations`
  component; version 2 added it for StreamPack v4's per-resource generation vector.
  The schema keeps `version [0] INTEGER DEFAULT 1` — X.680 does not revise a DEFAULT —
  so a version-2 document spells its version explicitly and a document without the
  field still means version 1.
- **`generations` is the R11 witness, projected per resource.** One `Generation` per
  declared resource in RID order (`rid`, `mapGen`, `dataGen`), the native v4 record
  (`BCIR_STREAMPACK_ABI.md` §v4). A vector-less pack omits the component; a resource at
  the `(0, 0)` defaults encodes as its `rid` alone. The DER → native fast path re-derives
  v4 from the component's presence exactly as `bcir/abi::encode` does.

## 3a. The DER → native fast path

A driver that receives a projection can rebuild the native artifact without Python:
`bcir_asn1_to_streampack` (`runtime/c/bcir_asn1_streampack.{h,c}`) is a freestanding,
allocation-free reconstruction that reads the DER and writes native StreamPack octets.

The law it upholds is law A3 below, stated as **byte identity** and proven on the C rail:

```
bcir_asn1_to_streampack(encode_pack(P))  ==  encode(P)
```

Byte identity rather than equivalence is deliberate — it forces the C rail to re-derive
everything the projection does not carry: the native StreamPack **version** (v1/v2/v3/v4
is a function of content, and this module's own `version` field is the *projection*
version, independent by design), the reserved `stride_k` this module does not project,
and the CRC trailer. Anything less would let the reconstruction produce a decodable pack with a
different digest, which for a frozen, digested artifact is the same as producing the
wrong one.

The path is a trust boundary and is treated as one: BER-only spellings are refused rather
than normalized (normalizing would let a peer choose the digest by choosing a spelling),
and every reconstruction is re-validated through `bcir_sp_verify_semantic` before it is
returned, so a well-formed projection of a nonsense plan cannot mint an unexecutable pack.

## 3b. The BCIR-ExecutionPlan module

The plan a StreamPack was derived from has its own frozen native wire format,
[`BCIR_EXECUTION_PLAN_ABI.md`](kernel/BCIR_EXECUTION_PLAN_ABI.md) (GEM+ G11, S1-C), and the
same discipline gives it a second transfer syntax: the `BCIR-ExecutionPlan` module under
`{ 1 3 6 1 4 1 62596 3 }` projects the abstract `ExecutionPlan` — the realization and the
canonical placement per step, the static-memory lifetimes, the movement edges and the
per-resource generation vector — and the native octets survive the round trip byte for byte
(`bcir/tests/test_asn1_execution_plan.py` gates A1–A3 over every corpus plan in both placements,
plus the OER and JER realizations over the same type model). The text below is
[`bcir/asn1/BCIR-ExecutionPlan.asn1`](../bcir/asn1/BCIR-ExecutionPlan.asn1) verbatim; the
compiled module produces byte-identical DER to the hand-built one in
[`bcir/asn1/execution_plan.py`](../bcir/asn1/execution_plan.py).

Projection version 3 (G8, S5-C) adds the movement edge's `claim`, `version`, `flags`,
`producer`, `bits` and `cert` and the plan's `sourceHash` and `specHash` -- the native v3 move
tail and binding ([`BCIR_DATA_MOVEMENT.md`](kernel/BCIR_DATA_MOVEMENT.md)). Each defaults to 0,
the native v1/v2 meaning, so a plan that moves nothing projects as before apart from the version.
A reader decodes every version up to its own and refuses a newer one, or a version below 1. Both
directions hold the plan to the native wire laws (`execution_plan_abi.validate_plan`), so the DER,
OER and JER decoders admit exactly the plans `decode_plan` and the C twin admit. The parent's
decoders read the 18 malformed documents its projection could spell (a same-bank "move", a lossy
or remat writeback); every one of the 87 is refused now (`movement.asn1.accepted`).

Projection version 4 (G19) adds the plan's `flags`, the native header's: bit 0 says the plan
states its placement (the exact solver's optimum, `gem.execution_plan.exact_plan`) instead of
carrying the canonical dispatch's. It defaults to 0, so a plan with the canonical placement
projects as before apart from the version, and the native laws apply here as there: an undefined
bit, or bit 0 on a token-pipelined plan, is refused by every encoder and decoder.

```asn1
BCIR-ExecutionPlan { iso(1) identified-organization(3) dod(6) internet(1)
                     private(4) enterprise(1) 62596 3 }
DEFINITIONS IMPLICIT TAGS ::= BEGIN

  ExecutionPlan ::= SEQUENCE {
      version        [0] INTEGER DEFAULT 1,
      sourcePlan     [1] UTF8String,
      mode           [2] Mode DEFAULT eft,
      streams        [3] INTEGER DEFAULT 1,
      knee           [4] INTEGER DEFAULT 1,
      makespan       [5] INTEGER DEFAULT 0,
      moduleHash     [6] INTEGER DEFAULT 0,
      targetHash     [7] INTEGER DEFAULT 0,
      steps          [8] SEQUENCE OF PlanStep,
      lifetimes      [9] SEQUENCE OF Lifetime     DEFAULT {},
      moves         [10] SEQUENCE OF MovementEdge DEFAULT {},
      generations   [11] SEQUENCE OF Generation   DEFAULT {},
      liveness      [12] Liveness DEFAULT phase,
      sourceHash    [13] INTEGER DEFAULT 0,
      specHash      [14] INTEGER DEFAULT 0,
      flags         [15] INTEGER DEFAULT 0 }

  Mode     ::= ENUMERATED { eft(0), tokens(1) }
  Liveness ::= ENUMERATED { phase(0), schedule(1) }

  PlanStep ::= SEQUENCE {
      claimId        [0] INTEGER,
      phaseId        [1] INTEGER,
      candidate      [2] UTF8String,
      lane           [3] Lane,
      width          [4] INTEGER,
      cost           [5] INTEGER DEFAULT 0,
      stream         [6] INTEGER DEFAULT 0,
      start          [7] INTEGER DEFAULT 0,
      duration       [8] INTEGER DEFAULT 0 }

  Lane ::= ENUMERATED { u(0), ux(1), t(2), ggg(3), a(4), h(5) }

  Lifetime ::= SEQUENCE {
      rid            [0] INTEGER,
      bank           [1] UTF8String,
      offset         [2] INTEGER DEFAULT 0,
      sizeBytes      [3] INTEGER,
      alignment      [4] INTEGER DEFAULT 1,
      firstPhase     [5] INTEGER DEFAULT 0,
      lastPhase      [6] INTEGER DEFAULT 0,
      firstTick      [7] INTEGER DEFAULT 0,
      lastTick       [8] INTEGER DEFAULT 0 }

  MovementEdge ::= SEQUENCE {
      rid            [0] INTEGER,
      srcBank        [1] UTF8String,
      dstBank        [2] UTF8String,
      offset         [3] INTEGER DEFAULT 0,
      sizeBytes      [4] INTEGER,
      route          [5] UTF8String OPTIONAL,
      kind           [6] MoveKind  DEFAULT direct,
      coherence      [7] Coherence DEFAULT none,
      mapGen         [8] INTEGER DEFAULT 0,
      dataGen        [9] INTEGER DEFAULT 0,
      afterClaim    [10] INTEGER DEFAULT 0,
      beforeClaim   [11] INTEGER DEFAULT 0,
      claim         [12] INTEGER DEFAULT 0,
      version       [13] INTEGER DEFAULT 0,
      flags         [14] INTEGER DEFAULT 0,
      producer      [15] INTEGER DEFAULT 0,
      bits          [16] INTEGER DEFAULT 0,
      cert          [17] INTEGER DEFAULT 0 }

  MoveKind  ::= ENUMERATED { direct(0), peer(1), staged(2), rematerialized(3),
                             compressed(4), evicted(5) }
  Coherence ::= ENUMERATED { none(0), flush(1), invalidate(2), writeback(3) }

  Generation ::= SEQUENCE {
      rid            [0] INTEGER,
      mapGen         [1] INTEGER DEFAULT 0,
      dataGen        [2] INTEGER DEFAULT 0 }

END
```

The choices that are not obvious: a step's `cost` and the tail `stream` (the scheduler's `-1`)
are signed and stay INTEGER, where the native wire spells them as two's complement and
`0xFFFFFFFF`; `mode`, `lane`, a movement edge's `kind` and `coherence` are ENUMERATED (closed
sets a peer's schema can refuse); defaults mirror the native format's implicit ones so §11.5
omits them; `route` is OPTIONAL, absent for the empty string. The projection is at version 2
(`PROJECTION_VERSION`), independent of the native version: version 2 (G5, S1-D) added the
`liveness` component and the lifetimes' half-open `firstTick`/`lastTick` (native v2), so a
document without them still means a phase-liveness plan whose lifetimes carry the phase
default. There is no DER → native fast path in
C for the plan yet: the freestanding rail reads the native plan (`bcir_ep_verify`), and the
projection is reconstructed on the Python rail.

## 3c. The BCIR-ControlPlane module

The control plane as bytes has its own frozen native record,
[`BCIR_CONTROL_PLANE_ABI.md`](kernel/BCIR_CONTROL_PLANE_ABI.md) (GEM+ G14, S3-A): lease,
generation, quiesce, activate, rollback and cancel, each a fixed-width `ControlRecordV1`
carrying an HMAC-SHA256 and a CRC. The same discipline gives it a second transfer syntax: the
`BCIR-ControlPlane` module under `{ 1 3 6 1 4 1 62596 4 }` projects the abstract
`ControlRecord`, and the native octets — MAC and CRC included — survive the round trip byte
for byte (`bcir/tests/test_asn1_control_plane.py` gates A1–A3 over every record of the corpus,
every kind, scope and reason, plus the canonical-OER and JER realizations over the same type
model). The text below is [`bcir/asn1/BCIR-ControlPlane.asn1`](../bcir/asn1/BCIR-ControlPlane.asn1)
verbatim; the compiled module produces byte-identical DER **and** canonical OER to the
hand-built one in [`bcir/asn1/control_plane.py`](../bcir/asn1/control_plane.py).

```asn1
BCIR-ControlPlane { iso(1) identified-organization(3) dod(6) internet(1)
                    private(4) enterprise(1) 62596 4 }
DEFINITIONS IMPLICIT TAGS ::= BEGIN

  -- One ControlRecordV1 (docs/kernel/BCIR_CONTROL_PLANE_ABI.md): the control plane as a
  -- record. The native format's derived fields (magic, flags, body_len, the capability,
  -- which is the kind's bit, and the CRC) are not carried; the MAC is, so the native octets
  -- survive the projection byte for byte. The body's alternative IS the record's kind, and
  -- its tag number is the native kind code.
  ControlRecord ::= SEQUENCE {
      version      [0] INTEGER (1..65535) DEFAULT 1,
      scope        [1] Scope DEFAULT module,
      reason       [2] INTEGER (0..255) DEFAULT 0,
      subject      [3] Uint64 DEFAULT 0,
      generation   [4] Uint32 DEFAULT 0,
      expect       [5] Uint32 DEFAULT 0,
      boundary     [6] Uint64 DEFAULT 0,
      sequence     [7] Uint64,
      lease        [8] Uint64 DEFAULT 0,
      body         [9] Body,
      mac         [10] Digest }

  Scope ::= ENUMERATED { module(0), resource(1), mapping(2), session(3), channel(4) }

  Body ::= CHOICE {
      lease        [1] LeaseGrant,
      generation   [2] GenerationSwitch,
      quiesce      [3] Quiesce,
      activate     [4] Activate,
      rollback     [5] Rollback,
      cancel       [6] Cancel }

  LeaseGrant ::= SEQUENCE {
      leaseId      [0] Uint64,
      granted      [1] Uint64,
      issuedEpoch  [2] Uint64 DEFAULT 0,
      expiryEpoch  [3] Uint64,
      holder       [4] Uint64 }

  GenerationSwitch ::= SEQUENCE {
      mapGen          [0] Uint32 DEFAULT 0,
      dataGen         [1] Uint32 DEFAULT 0,
      topoGen         [2] Uint32 DEFAULT 0,
      registryDigest  [3] Digest }

  Quiesce ::= SEQUENCE {
      drainDeadline   [0] Uint64 DEFAULT 0 }

  Activate ::= SEQUENCE {
      artifactSha256  [0] Digest,
      previousSha256  [1] Digest DEFAULT
          '0000000000000000000000000000000000000000000000000000000000000000'H }

  Rollback ::= SEQUENCE {
      restoreSha256   [0] Digest,
      rollbackToken   [1] Digest }

  Cancel ::= SEQUENCE {
      firstSequence   [0] Uint64,
      lastSequence    [1] Uint64 }

  Uint32 ::= INTEGER (0..4294967295)
  Uint64 ::= INTEGER (0..18446744073709551615)
  Digest ::= OCTET STRING (SIZE (32))

END
```

The choices that are not obvious:

- **The body is a CHOICE, and its alternative is the kind.** The native header names the kind
  beside a body whose layout it selects; carrying both would be a second spelling of one fact
  that a decoder would then have to reconcile. The alternatives' tag numbers are the native
  kind codes, and the `[9]` tag on the CHOICE is EXPLICIT, as X.680 §31.2.7 requires under an
  IMPLICIT module default.
- **Derived fields are not carried**: magic, flags, `body_len` and the capability follow from
  the kind, the CRC from the octets. The MAC is carried — it is authority, not framing.
- **The widths are constraints** (`Uint32`, `Uint64`, `Digest ::= OCTET STRING (SIZE (32))`):
  invisible to DER, and canonical OER encodes them fixed-width, so the OER form is close to the
  native layout rather than length-prefixed.
- **Defaults mirror the native zeros**, including an all-zero `previousSha256` (nothing live):
  DER omits a default and refuses one spelled out, so every record has one DER spelling.
- **The laws are the codec's.** Decoding holds every value to `validate_control`, so a
  document that is valid ASN.1 and breaks a wire law (a sequence of 0, a switch whose
  generation is not `expect + 1`, an all-zero MAC, a reason outside the kind's set) is refused
  with the status the native decoder would name.

The projection is at version 1 (`PROJECTION_VERSION`), independent of the native version, and a
document naming another version is refused. As for the plan, there is no DER → native fast
path in C: the freestanding rail reads the native record (`bcir_ctl_decode`), and the
projection is reconstructed on the Python rail. The record never enters a BCAB bundle (the
ABI document says why: a bundle is immutable, a control record is a decision with a lifetime).

## 4. The BCIR-ArtifactBundle module

[`bcir/asn1/BCIR-ArtifactBundle.asn1`](../bcir/asn1/BCIR-ArtifactBundle.asn1)
projects the abstract BCAB v1 header, target directory, and payloads under module OID
`{ 1 3 6 1 4 1 62596 2 }`. It is additive: the native 128-byte header, fixed directory,
alignment, CRCs, and SHA-256 contract in
[`BCIR_ARTIFACT_BUNDLE_ABI.md`](kernel/BCIR_ARTIFACT_BUNDLE_ABI.md) remains frozen.

The ASN.1 form carries semantic fields and payload octets, not derived native offsets
or integrity fields. Reconstructing BCAB recomputes those fields canonically and then
runs the normal native validator. All three available canonical projection families
obey native byte identity:

```text
der_to_native(native_to_der(b)) == b
oer_to_native(native_to_oer(b), canonical=True) == b
per_to_native(native_to_per(b, aligned=A), aligned=A) == b  # A is false or true
```

The X.680 source is compiled and compared to the hand-bound schema under DER, COER,
and canonical PER. The MLIR law rail currently records the additive DER
`bcir.asn1.projection` of
`native = "artifact_bundle"`; the generic C X.690 rail validates the DER tree before
the reconstructed native bytes enter the C BCAB reader. A schema-specific C projection
decoder is not claimed.

## 5. The laws

Gated in `bcir/tests/test_asn1_streampack.py` and `bcir/tests/test_c_asn1.py`:

| Law | Statement |
|---|---|
| **A1 faithful** | `decode_pack(encode_pack(p)) == p` for every corpus program |
| **A2 canonical** | `encode_pack(p)` is DER, and `encode_pack(decode_pack(encode_pack(p))) == encode_pack(p)` |
| **A3 additive** | `abi.encode(decode_pack(encode_pack(abi.decode(b)))) == b` — native octets survive the ASN.1 round trip |
| **A4 normalizing** | `reencode_as_der` is idempotent, and its output satisfies A2 |
| **A5 dual-rail** | the C and Python decoders agree on the node tree, the BER verdict, and the DER verdict for every input |

A3 is the compatibility claim: a pack can leave BCIR as DER, be handled by an
ASN.1-speaking peer, and come back as the *same native octets*, so StreamPack digests
and provenance manifests stay valid across the boundary.

## 6. The law rail (R24)

The ASN.1 schema is also **IR**: `bcir.asn1.module` / `type` / `component` / `encode` /
`decode` / `projection` in `mlir/include/BCIR/BCIRAsn1Ops.td`, verified by law **R24**
in `-bcir-verify`.

The split between the two rails is deliberate and is about *when* a fault is
detectable. The oracle rejects a bad schema when a value is encoded through it; R24
rejects it when the **type is written**, before any value exists. Those are different
sets of faults, and the ones R24 owns are the ones that are properties of the type:

| Rule | Clause | Why it is static |
|---|---|---|
| module/encode rules must be `der` | X.690 10 + 11 | BER and CER leave the octets to the sender; BCIR digests what it emits |
| module OID well-formed | X.690 8.19.4 | root arc 0–2, second arc 0–39 under arcs 0 and 1 |
| universal tag assigned | X.680 Table 1 | 0, 15 and 37+ are reserved; a conforming sender never emits one |
| primitive ⇔ universal tag | — | a primitive without one is unencodable; a constructor with one names a tag it does not own |
| `sequence_of`/`set_of` ⇔ element | — | an "of" type with no element names nothing |
| **component tags distinct** | X.680 24.4/25.3/29.3 | a type with duplicate tags is undecodable **for every value it could ever hold** |
| OPTIONAL xor DEFAULT | X.680 25.5 | a DEFAULT already makes the component omissible |
| DEFAULT carries its value | X.690 11.5 | the encoder must compare against it to omit it |
| SET tags all present | X.690 8.11.2 | a set is order-free on the wire, so tag is the only discriminator |
| `strict_der` ⇏ accepts BER | — | a direct contradiction |
| projection is `additive` | — | a replacement would invalidate every digest over the native octets |

Vacuous for IR with no `bcir.asn1.*` operation — the non-disturbance invariant R14–R25
also hold to. Negative fixtures: `mlir/test/passes/verify_asn1.mlir` (1 positive, 13
negatives, one per diagnostic). Enum values, the module OID, and the
diagnostic-to-fixture pairing are pinned across the rails by
`bcir/tests/test_asn1_law_parity.py`.

## 7. Trust boundary

Every octet handed to a decoder is untrusted. The contract is **total**: for any
input, every entry point either returns a value or reports a fault — it never reads
outside the buffer and never recurses on attacker-chosen structure.

Decoder policy beyond X.690, applied identically on both rails:

- **Nesting is bounded** (64 levels by default). X.690 sets no limit; an unbounded
  decoder is a stack-exhaustion surface. The C rail uses an explicit stack and never
  recurses.
- **A declared length is bounded before it is believed** (8 length octets). A hostile
  encoding can claim a 2⁶⁴-octet body in eight bytes.
- **A tag number is bounded** to 32 bits.
- **A constructed encoding's declared length is authoritative over its children.** A
  child that overruns its parent is truncated, not accepted against the outer buffer.
- **Iteration-end and a malformed end-of-contents are distinct statuses.** Sharing one
  lets a stray `00 00` read as "no more children" and silently truncate a value.
- **A message is read whole or refused.** On the Python rail one that asks for more of the
  interpreter's stack than is left is refused for that by the functions that read a message, and
  what a few octets may stand for has limits of its own on every rule
  ([LangRef](BCIR_LANGREF.md) §17.2, "The bounds that are BCIR's own").

The two before it are parser-differential defences: a decoder that stops early where
another keeps reading is how content gets smuggled past one implementation.
`runtime/c/fuzz_asn1.c` fuzzes the C rail under ASan/UBSan as part of
`tools/c/fuzz_streampack.sh`.

## 8. Transfer syntax identity

X.690 §12 assigns object identifiers to the encoding rules themselves:

| Rules | OID | OID-IRI |
|---|---|---|
| BER | `{joint-iso-itu-t asn1(1) basic-encoding(1)}` = 2.1.1 | `/ASN.1/Basic-Encoding` |
| DER | `{joint-iso-itu-t asn1(1) ber-derived(2) distinguished-encoding(1)}` = 2.1.2.1 | `/ASN.1/BER-Derived/Distinguished-Encoding` |

Exported as `bcir.asn1.BER_OID` / `DER_OID` and their `_IRI` forms, so a protocol that
must name its transfer syntax can do so without hard-coding the arcs.

## 9. Validation

```bash
python -m bcir.tests.run_all --tier quick          # includes the ASN.1 conformance modules
FUZZ_RUNS=500000 bash tools/c/fuzz_streampack.sh   # includes the X.690 harness
bash tools/wsl/check_passes.sh                     # includes the R24 fixture
```

Evidence recorded at the time of writing: octets worked out by hand clause by clause are
byte-identical (§8.9 SEQUENCE, §8.14 tagged types, §8.19.4 an OBJECT IDENTIFIER, §8.20.5 a
RELATIVE-OID, §8.23.5 a character string in all three sender's-option forms, §8.6.4.2 a BIT STRING
primitive and constructed); the DER projection round-trips all 12 corpus programs; and
the Python↔C differential agreed on 12 000 mutants across 3 seeds.

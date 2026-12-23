# BCIR platform VM and telemetry sentinel: quarantining what talks to SMM, and learning the hardware's normal

> **Status: research plan (2026-12-23); nothing built.** The owner's direction, following the ACPI
> program ([`BCIR_ACPI_AML_ROADMAP.md`](BCIR_ACPI_AML_ROADMAP.md)): BCIR cannot change System
> Management Mode (SMM) and still has to satisfy its conditions. Two developments follow from that:
> 1. **The BCIR platform VM**, the first BCIR virtual-machine module. It satisfies SMM's conditions
>    through data-request and certificate channels, presents each guest the virtual memory and
>    machine architecture its hardware requirements need, and sandboxes code that may be
>    SMM-compromised. Across BCIR's heterogeneous stack (x86, ARM, FPGA, RAM and emerging memory),
>    the compiler enforces that an x86 compromise at SMM level stays in that component.
> 2. **The telemetry sentinel**, BCIR's security AI. It learns each machine's normal telemetry
>    (memory, thermal, SMI and performance signals), stays dormant, and wakes sparsely when a new
>    pattern appears. It snapshots that pattern, tests it for a false positive, then deploys
>    detection tests and suggests corrections. Vendor SDKs and open tools supply the tests.
>
> Each mechanism is a candidate, cited to its public source (§9). PVM-0 and SNT-0 decide between
> them before anything is built. This plan extends the virtual-environment program's MicroVM and
> capability profiles (VENV-7 in
> [`BCIR_LANGUAGE_AND_SYSTEMS_ROADMAP.md`](../BCIR_LANGUAGE_AND_SYSTEMS_ROADMAP.md) §4.6), the
> telemetry pipeline ([`TELEMETRY_PIPELINE_RESEARCH.md`](TELEMETRY_PIPELINE_RESEARCH.md)) and the AI
> system's service roles ([`BCIR_AI_SYSTEM_ROADMAP.md`](../BCIR_AI_SYSTEM_ROADMAP.md) §5.1). It does
> not duplicate them.

## 0. The answers in brief

1. **What the VM can do.** SMM runs above any hypervisor, so the VM cannot contain SMM. It can do
   three things around it:
   - **own the doorway**: trap every guest write to the SMI command port and forward only requests
     that carry a valid certificate;
   - **quarantine guests**: vendor AML, vendor drivers and anything else that triggers SMIs run in
     their own guest, with their own physical-memory view;
   - **fence devices**: the IOMMU confines each device's DMA to the memory its lease names.

   An infected guest or device stays inside its quarantine. An infected SMM handler can still read
   and write all memory, the hypervisor's included. Intel's SMI Transfer Monitor (STM) is the one
   firmware-provided exception: it runs SMM code under virtualization, if the firmware ships it
   (§2.5).
2. **What the heterogeneous stack adds.** Containment across components works only if the other
   components do not take the x86 part's word for anything. Each one keeps its own root of trust,
   attests itself, accepts only signed artifacts, and holds keys and memory the x86 part cannot read
   in the clear. The compiler emits every cross-device channel as a capability the receiving device
   verifies (§3).
3. **Where detection must sit.** Malicious code below the VM can forge whatever the x86 CPU
   reports. So the sentinel reads signals from outside the suspect CPU where it can: the BMC's power
   and thermal sensors, an ARM core, an FPGA tap. It runs there too (§4.4).
4. **How the sentinel learns.** It learns normal only on a TPM-measured clean boot. It re-learns
   only on a certified event, such as a firmware update or an artifact activation. An always-on
   statistical gate wakes the small model only on drift. The model ranks and proposes and never
   decides: it cannot edit the verifier, the policy or its own permissions (PTL17), and nothing it
   learns crosses into legality (the two-truth airlock) (§4).

## 1. Who does what

| Role | Who plays it | What it does |
|---|---|---|
| **SMM and its handlers** | platform firmware | services SMIs at a privilege above the hypervisor; outside BCIR's control |
| **SMM confinement, where present** | the platform: Intel's System Resources Defense and PPAM, AMD's SMM Supervisor, or Intel's STM | limits what SMI handlers may touch, and reports that policy (ACPI program §4) |
| **The BCIR platform VM** | the native kernel in VMX root (Intel) or as the SVM host (AMD) | owns the SMI doorway, the guests' memory views, the IOMMU fence and the certificate channels |
| **The firmware guest** | a quarantine guest the VM runs | holds the vendor's AML interpreter context, vendor drivers, and any code that must trigger SMIs |
| **Workload guests** | BCIR services and hosted workloads | run in their own quarantines; reach platform services only through data-request channels |
| **The other components** | ARM cores, FPGAs, memory devices, BMC | keep their own roots of trust; verify every artifact and channel capability themselves |
| **The telemetry sentinel** | an AI-system service role, placed off the x86 part where possible | learns normal, wakes on drift, tests, proposes |

## 2. The BCIR platform VM

### 2.1 The guest set

The VM is the MicroVM profile of VENV-7 with a platform-facing guest set:

| Guest | What runs in it | What it may reach |
|---|---|---|
| **Firmware guest** | the strict AML interpreter's vendor context (ACPI program §3), vendor drivers bound through their own runtimes | the doorway (through certificates), the regions its leases name |
| **BCIR service guests** | the AI system's roles (text, store, train, infer, plan, verify, ledger, agent) | RuntimeChannel only |
| **Hosted workload guests** | Linux and other hosted software | the virtual platform the VM presents: virtual ACPI tables, virtual devices |

**A virtual platform per guest.** Each guest sees the virtual memory map, virtual ACPI tables
(generated in BCIR's AML subset, ACPI program §5) and virtual devices its contract requires, and
nothing more. That is the "virtual memory and machine architecture for the hardware requirements"
the owner described. A guest's contract is the claim tuple of the VENV program (C_i = O, I, R, D,
E, V), so the VM is compiled from what the workload declares, not configured by hand.

### 2.2 The SMI doorway, owned
Both x86 virtualization families let a hypervisor intercept a guest's port I/O:
- Intel VMX uses I/O bitmaps;
- AMD SVM uses an I/O permission map.

The VM marks the FADT's `SMI_CMD` port, and any port a board record names as an SMI trap, as
intercepted for every guest. A trapped write becomes a **data request** to the VM:
- **The request** is a fixed record, `SmiRequestV1`: the guest, the method path that made it, the
  command value, the region accesses before it, and a sequence and generation. It is defined in
  ASN.1 and encoded in COER, like the other VENV schemas.
- **The certificate.** A request is forwarded to hardware only if it carries a certificate that
  names its (method, value) pair in the board's signed SMI policy. That policy is the ACPI program's
  §3.3 allow-list, compiled into a signed artifact. BCIR's own AML reaches the doorway only through
  its one generated SMI gateway (ACPI program §5.3 law 4), which emits certified requests by
  construction.
- **The outcome**: forwarded and attributed (SMI count delta, time cost), refused and logged, or
  held for the sentinel. Each one is a telemetry envelope.

The kernel's own `SMI_CMD` writes (`ACPI_ENABLE` and the others the FADT names) go through the same
record, from the VM itself.

### 2.3 Memory quarantine
Second-level address translation (Intel EPT, AMD NPT) gives each guest its own physical view. A
guest's view contains:
- its own memory;
- the MMIO and firmware-reserved ranges its regions declare;
- shared regions only under the buffer lease of the driver contract (driver roadmap §5.5), whose
  generation is revoked on quarantine.

**Quarantine is a generation bump.** When the sentinel or a policy check marks a guest suspect, the
VM:
1. quiesces it at the next event boundary;
2. revokes every lease it holds;
3. removes its shared mappings;
4. keeps its memory as a frozen snapshot (VENV-3's `StateSnapshotV1`) for analysis.

Other guests' leases name the old generation, so nothing they hold reaches the quarantined guest.

### 2.4 Device fence
The IOMMU (Intel VT-d, AMD-Vi) confines each device's DMA to the pages its lease names (the DMA
blueprint's ownership engine, [`BCIR_DMA_BLUEPRINT.md`](BCIR_DMA_BLUEPRINT.md)). A device assigned
to a quarantined guest loses its mappings with the guest's generation. The IOMMU must be locked
before any DMA-capable device runs, the condition the root-of-trust roadmap already states (§6.3).

### 2.5 What the VM cannot do, and the one exception
- **SMM's view is the whole machine.** An SMI handler runs outside VMX's control and can read and
  write the hypervisor's memory, the EPT tables and the IOMMU's tables. The quarantine above holds
  against compromised guests and devices, not against compromised SMM.
- **Intel's dual-monitor treatment** (Intel SDM Volume 3, the SMM chapter) lets an SMI Transfer
  Monitor run SMM code as a guest of its own monitor. Intel publishes an STM, with EDK II
  integration guides, and states that it is "ideally suited to work with an Intel TXT launch". Where
  the firmware ships an STM, the VM's protection extends over SMM's view, and the STM's measurement
  belongs in the trust program's manifest. PVM-0 records which current platforms ship one. It is
  firmware's to provide, so BCIR cannot add it.
- **Otherwise**, what remains is the platform's own confinement (ACPI program §4), the doorway's
  attribution, and detection from outside the CPU (§4).

## 3. Containment across a heterogeneous stack

### 3.1 The rule
**No component accepts another component's state on its word.** An x86 part compromised at SMM
level can send anything over any link it controls. It stays contained only if every other component:
- **attests itself.** Its own root of trust measures its firmware, and it answers attestation
  requests directly (the DMTF's SPDM is the standard protocol, already in the root-of-trust
  roadmap's sources);
- **accepts only signed artifacts**: FPGA bitstreams, ARM-side images and StreamPacks, verified on
  the receiving device against a key the x86 part does not hold;
- **keeps memory the x86 part cannot read in the clear**: link encryption and integrity (PCIe and
  CXL integrity and data encryption, IDE) and memory encryption whose keys sit outside the x86 part;
- **reaches the x86 part only through capability channels**: each cross-device channel is a
  capability the BCIR compiler emits, with its message schema, rate and size bounds, and the
  receiving device verifies it.

### 3.2 What "compiler enforcement" means here
The BCIR compiler already produces one artifact per device from one claim graph (driver roadmap
§3). For containment it adds three obligations to every cross-device artifact:
1. **Typed channels only.** Every message between devices is a declared ASN.1 type with bounds. A
   receiver decodes it with a generated, bounded decoder and refuses anything else (IF-4 to IF-6).
2. **No shared executable memory across trust domains.** Code that one device runs never sits in
   memory another device can write.
3. **Per-device signing.** Each device's artifact is signed for that device, and a device refuses
   an artifact signed for another one.

The verifier checks all three on the claim graph before signing. A compromised x86 part can still
send bad data over a channel; the receiving device refuses it, and the refusal is evidence for the
sentinel.

## 4. The telemetry sentinel

### 4.1 The signals
Each signal joins the signal registry as a provider ([`SIGNAL_REGISTRY.md`](SIGNAL_REGISTRY.md)),
with an honest `None` where the host lacks it:

| Signal | Source | Why it matters below the VM |
|---|---|---|
| SMI count | Intel `MSR_SMI_COUNT` (`0x34`) | SMIs the doorway did not explain (ACPI program §3.3) |
| Time and cycles lost to SMIs | `perf stat --smi-cost` (Intel, Linux 4.13 or later, where the MSRs exist); gaps in a tight loop, as Linux's hardware-latency tracer measures them | SMM work is invisible except as stolen time |
| Package and DRAM energy | RAPL | work nobody scheduled |
| Temperatures and fan speeds | on-die sensors; the BMC over Redfish | heat nobody scheduled, read from outside the CPU |
| Memory traffic | uncore counters (Intel PCM; AMD uProf) | traffic no guest accounts for |
| Platform configuration | CHIPSEC's checks (for example, SMRAM's `D_LCK` lock bit, BIOS write protection) | a lock found open is a finding before any anomaly |
| Doorway and fence refusals | the VM's own records (§2.2–§2.4) | attempts, not only effects |

### 4.2 Learn normal only from a measured clean state
- **The baseline** is learned only from runs whose TPM quote matches the measurement manifest
  (root-of-trust roadmap §3.2): firmware, tables, VM and guests as expected.
- **Per machine, per configuration.** A baseline is keyed to the firmware, manifest, workload class
  and thermal envelope, as the certified improvement loop keys its artifacts (driver roadmap §4.2).
- **Re-baselining is a certified event.** A firmware update, an artifact activation or a new
  workload class opens a new baseline through the same record → validate → replay → certify
  transaction. A drifting signal never quietly becomes the new normal.

### 4.3 Dormant, then sparse
- **The gate** is an always-on statistical check per signal: bounded residuals against the
  baseline (an exponentially weighted mean and variance, or a cumulative-sum test). It runs on the
  data plane at a fixed cost per sample, with no allocation (the ML roadmap's §8.3 telemetry policy).
- **The model** is small: a density or reconstruction model over windows of the signal vector,
  trained offline, frozen as a Q8 artifact, and run only when the gate fires. It stays dormant
  between activations.
- **On activation**, the sentinel:
  1. **Snapshots** the window as an `ExecutionTraceV1` (VENV-3) with the raw envelopes.
  2. **Tests for a false positive** by replaying the snapshot in the fault laboratory (VENV-2)
     against known benign causes: thermal throttling, firmware power management, a workload change,
     a scheduled SMI the doorway attributed.
  3. **Deploys tests** if no benign cause explains it: a CHIPSEC configuration check, a TPM quote,
     an SMI attribution sweep, a targeted counter read.
  4. **Proposes** a correction or a quarantine. The policy decides, not the model.

  Every snapshot, verdict and test result goes to the ledger, so a later model trains on the
  labeled history.

### 4.4 Boundaries the sentinel keeps
- **It never decides legality.** Its output is advice on the control plane. Quarantine,
  re-baselining and every correction follow a policy the verifier checks (driver roadmap §4.1; the
  threat model's "learned cost data may influence selection only after validation").
- **It cannot change its own boundaries.** No sentinel output may modify the verifier, the
  governing security policy or the sentinel's own permissions (PTL17).
- **No online training in production.** The deployed model is a frozen artifact. A new model comes
  only through the certified loop (driver roadmap §4.3).
- **Placement off the suspect CPU.** Code in SMM can forge x86-side counters and time its activity
  to look normal. The sentinel runs, and reads its signals, on another component wherever the stack
  allows: the BMC, an ARM core or an FPGA beside the x86 part. Signals the x86 part cannot forge,
  such as BMC power and an external clock, weigh most.
- **Mimicry is expected.** An attacker who knows the baseline will try to stay inside it. SNT-7's
  red team measures how far that goes, and the result is reported as a limit, not hidden.

### 4.5 Where it lives
The sentinel is a ninth AI-system service role, **sentinel**, beside ledger and verify:
- it owns its baseline generations and its frozen model;
- it reads the telemetry envelopes and the VM's doorway and fence records;
- its hot path is the C gate only.

It starts after the services exist at rung I2 (AIS-7). Its training data is the ledger's.

## 5. Emulation first

| Level | What runs | What it can show |
|---|---|---|
| **E0: hosted** | the VENV fault laboratory with simulated SMI storms, stolen-time gaps, thermal and power traces | the gate, the model, false-positive tests, replay; the `SmiRequestV1` and certificate records |
| **E1: QEMU** | the VM on QEMU with nested virtualization where the host allows it, Q35 + OVMF with SMM, swtpm | the doorway interception, EPT quarantine and IOMMU fence (QEMU's emulated IOMMU) against real SMM code |
| **E2: physical x86** | boards with PMU access, `MSR_SMI_COUNT`, RAPL and a BMC | real SMI cost, baselines, the sentinel's detection and false-positive rates |
| **E3: heterogeneous** | an x86 part beside ARM, FPGA (LiteX, LitePCIe) or CXL memory | cross-device attestation, signed artifacts, off-CPU sentinel placement |

The cloud host has no PMU and no SMI counter (driver roadmap §2.1; [`BCIR_TARGET_ACCESS.md`](../BCIR_TARGET_ACCESS.md)).
Every hardware-signal slice records that as a skip, never as a pass.

## 6. The slices

| Slice | Deliverable | Depends on | Exit evidence |
|---|---|---|---|
| **PVM-0** | the threat model: compromised guest, device, SMI handler and cross-device link; STM availability; the SMI trap-port survey | ACPI-0 | reviewed decisions on §2 and §3 |
| **PVM-1** | the guest contracts and `SmiRequestV1` with its certificate, in ASN.1 and BCIR JSON, in the VENV environment model | VENV-1, ACPI-5 | JSON and COER decode to one value; an uncertified request is refused in simulation |
| **PVM-2** | the doorway at ring 0: I/O-bitmap and I/O-permission-map interception, certificate check, attribution | ACPI-6, the driver order's row 8 | on E1, every guest `SMI_CMD` write is trapped; a certified one reaches OVMF's SMM; an uncertified one does not |
| **PVM-3** | EPT/NPT guest views and quarantine as a generation bump | PVM-2, DMA's lease laws | a quarantined guest's leases and mappings are gone at the next boundary; others are unaffected |
| **PVM-4** | the IOMMU device fence | PVM-3, the driver order's rows 2 and 5 | a device's out-of-lease DMA faults on E1 |
| **PVM-5** | the firmware guest: vendor AML and drivers in their own quarantine | PVM-3, ACPI-6 | the platform's AML runs only there; its region accesses pass the ACPI policy |
| **PVM-6** | heterogeneous containment: per-device signing, typed channels, SPDM attestation | PVM-4, the trust program's RoT6 | a device refuses an artifact signed for another; an x86-forged channel message is refused |
| **PVM-7** | physical evidence: STM where shipped, SMM confinement reports, the doorway on real boards | PVM-5, ACPI-9, RoT8 | E2 records, labeled declared, reported or measured |
| **SNT-0** | the sentinel's threat model, signal set and policy boundary | PVM-0 | reviewed decisions on §4 |
| **SNT-1** | the signals as registry providers, with honest `None` | T1 (the signal registry) | each provider reads or reports unavailable; no fabricated zeros |
| **SNT-2** | baselines from measured clean boots; the C gate | SNT-1, RoT3 | a baseline exists only with a matching quote; the gate's per-sample cost is bounded and measured |
| **SNT-3** | the small model, trained offline and frozen as Q8, oracle and C in parity | SNT-2 | parity on the replay corpus; the model runs only when the gate fires |
| **SNT-4** | wake, snapshot, replay and false-positive test | SNT-3, VENV-3 | every activation leaves a snapshot and a verdict in the ledger |
| **SNT-5** | detection tests from SDKs and open tools: CHIPSEC, Intel PCM, AMD uProf, `perf` | SNT-4 | each test runs on E2 or is recorded as unavailable |
| **SNT-6** | the sentinel as an AI-system role, placed off the x86 part | SNT-4, AIS-7, PVM-6 | the role runs on the BMC, ARM or FPGA side of E3 and reads off-CPU signals |
| **SNT-7** | the red team: injected SMI storms, stolen-time patterns, mimicry | SNT-5 | measured detection and false-positive rates, published with their limits |

**Order.** PVM-0, PVM-1, SNT-0 and SNT-1 are documents and hosted work, so they can follow the ACPI
program's hosted rungs. PVM-2 onward needs ring 0 and waits for the driver order's row 8 and the
ACPI program's ACPI-6. The hardware-signal slices wait for physical rigs (driver roadmap §5.6
row 11).

## 7. Risks

| Risk | Control / stop condition |
|---|---|
| The VM is mistaken for SMM containment | §0 and §2.5 state the limit wherever the VM is summarized; the STM is named as the only exception and as firmware's |
| A compromised SMM forges the sentinel's inputs | off-CPU placement and off-CPU signals (§4.4); x86-side signals are weighted as forgeable |
| False positives quarantine healthy guests | the replay test before any proposal; the policy, not the model, quarantines; every quarantine is reversible through the snapshot |
| A drift is learned as normal | re-baselining only through a certified event (§4.2) |
| The sentinel's model is poisoned | baselines only from measured clean boots; the two-truth airlock; frozen artifacts |
| Detection claims outrun evidence | SNT-7's measured rates are the only claim; hardware-gated slices are recorded as skips |

## 8. What this document does not claim

- That any VM contains an SMM compromise. Without an STM, it does not.
- That telemetry proves the absence of malicious code. The sentinel finds departures from a
  measured normal, nothing more.
- That any slice is built.
- That an x86-side counter is trustworthy once SMM may be compromised.

## 9. Sources

Cited by section when a slice uses them:
- Intel 64 and IA-32 Architectures Software Developer's Manual, Volume 3: VMX (I/O bitmaps, EPT)
  and the SMM chapter's dual-monitor treatment of SMIs; Intel's SMI Transfer Monitor page, the STM
  User Guide and the open STM source;
- the AMD64 Architecture Programmer's Manual, Volume 2: SVM (I/O permission map, nested paging);
- Intel VT-d and the AMD I/O Virtualization Technology specification;
- the DMTF's SPDM; PCI Express and CXL integrity and data encryption (IDE);
- Linux: the `perf stat --smi-cost` patch series and the Linux Foundation real-time wiki's page on
  it, the hardware-latency tracer, and the `turbostat` `MSR_SMI_COUNT` patch;
- CHIPSEC's documentation (`common.smm` and the related lock modules), Intel PCM and AMD uProf;
- the ACPI program's sources ([`BCIR_ACPI_AML_ROADMAP.md`](BCIR_ACPI_AML_ROADMAP.md) §12), for SMM
  confinement and WSMT.

Material distributed under confidentiality terms stays out, per the driver roadmap's
[§8.3](BCIR_DRIVER_KERNEL_ROADMAP.md#83-resource-control-and-publication-rules).

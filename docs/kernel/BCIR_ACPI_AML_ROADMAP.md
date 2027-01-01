# BCIR ACPI: the table loader, the BCIR ASL/AML subset and the ring-0 interpreter that mediates the SMM doorway

> **Status: research plan (2026-12-23); nothing built.** The owner's direction: BCIR will write the
> drivers that touch System Management Mode (SMM, informally "ring −2") partly in AML, the ACPI
> Machine Language, and will own a **BCIR ASL and AML subset** of the UEFI Forum's ACPI
> Specification, as it owns its C subset. The subset works with the verified C kernel subset, the
> macro-assembly surface (MAP/ROP) and the ASN.1/ECN formats, and acts as the compiler backend and
> enforcer of the kernel toolchain for the hardware components ACPI describes. BCIR uses UEFI to
> locate and confirm the hardware, leaves boot services at `ExitBootServices()`, and never changes
> an ISA or a hardware or firmware specification: it optimizes and verifies data execution on the
> hardware as specified.
>
> Everything below is a plan with candidate laws, each technical fact cited to its public source
> (§12). ACPI-0's research slice confirms or revises it before anything is built. This program
> extends the firmware program
> ([driver roadmap §5.7](BCIR_DRIVER_KERNEL_ROADMAP.md#57-firmware-program-uefi-acpi-smbios-and-tpm-planned)),
> follows its build order (§5.6) and is **not started**. Roadmaps own the future,
> [`DEVELOPMENT_HISTORY.md`](../DEVELOPMENT_HISTORY.md) the past.

## 0. The answers in brief

1. **What an AML interpreter can and cannot do about SMM.** AML runs in the operating system's
   interpreter, at ring 0 in BCIR's native kernel, never in SMM. It reaches SMM only through the
   accesses the interpreter performs for it, chiefly writes to the FADT's SMI command port
   (`SMI_CMD`, ACPI 6.6 §5.2.9). So the interpreter **can mediate the doorway**: every operation-
   region access goes through one policy, every `SMI_CMD` write is allow-listed, logged and
   attributed. It **cannot isolate SMM itself**: once a system management interrupt (SMI) is
   taken, the handler runs outside anything the OS controls. Only the platform can confine it
   (Intel's System Resources Defense, part of Intel Hardware Shield, with PPAM reporting; AMD's
   SMM Supervisor) or move the
   work out of SMM altogether (ACPI's Platform Runtime Mechanism, PRM). BCIR's part is to mediate
   the doorway, prefer PRM where firmware offers it, and record per machine what the platform
   says about its SMM, as evidence rather than trust (§3, §4).
2. **What owning the language buys.** Every byte of AML that BCIR ships is generated from the
   device model, verified, measured and reproducible. The SMM doorway in BCIR's own AML becomes one
   typed, enumerated gateway the verifier can see. AML joins the C subset and MAP as a third front
   end into the one claim graph, so one verifier checks all three (§5).
3. **What it costs.** Most AML on a machine is the vendor's, in the DSDT and SSDTs, and BCIR cannot
   change it. That AML was tested against Windows and branches on `_OSI`. BCIR's subset must stay a
   **strict subset of AML, never a dialect**: every BCIR table must load unchanged under ACPICA,
   Linux and Windows, as BCIR's ECN extensions stay in their own namespace (§5.4). The interpreter
   for vendor AML is a full, strict one regardless of the subset, and keeping pace with ACPI
   revisions is permanent work (§9).
4. **Where the ASN.1 work fits.** ACPI's tables are fixed little-endian binary layouts with an
   8-bit sum-to-zero checksum. Described as X.692 ECN modules, the table loader is generated and
   certified by the codec rails that already exist (`cgen_ecn_codec.py`, IF-5), not hand-written struct
   parsing, where table bugs usually live (§2).
5. **The first target** is QEMU's Q35 machine with OVMF built with `SMM_REQUIRE`, which emulates
   SMM, with uACPI (MIT) and ACPICA's `acpiexec` as differential references (§6, §7).

## 1. Who does what

| Role | Who plays it | What it does |
|---|---|---|
| **Platform firmware** | EDK II/OVMF, coreboot, the vendor's | builds the ACPI tables (RSDP, XSDT, FADT, DSDT, SSDTs, MADT, MCFG, …), installs the SMI handlers, optionally the PRM handlers and their PRMT table, and publishes the RSDP through the EFI configuration table |
| **The SMM/MM core** | firmware, optionally confined by a vendor supervisor | runs SMI handlers. Intel's System Resources Defense deprivileges them under a policy, and its PPAM module reports that policy. AMD's SMM Supervisor runs third-party handlers at CPL3 behind a syscall interface and a deny-list policy |
| **BCIR's loader (UEFI phase)** | the BCIR UEFI application (§5.7 stage A) | reads the RSDP from the configuration table before `ExitBootServices()` (ACPI 6.6 §5.2.5.2), measures every table, and hands the table set to the kernel |
| **BCIR's table loader** | the native kernel, generated code | validates every table against its ECN schema and checksum and publishes them into the typed registry (§2) |
| **BCIR's AML interpreter** | the native kernel, ring 0 | builds the namespace, evaluates methods under a time budget, and routes every operation-region access through the mediation policy (§3) |
| **BCIR's ASL/AML subset compiler** | the hosted toolchain | compiles BCIR-authored ASL, or ASL generated from a device model, into AML that is in the subset, verified and reproducible (§5) |

BCIR does not reimplement firmware, an SMM core or a vendor supervisor (driver roadmap §5.3, §5.7).
It is the verifier of what ACPI tables say, the mediator of what AML does from the OS side, and the
author of the AML it ships.

## 2. Tables as ECN schemas: the loader the codec rails generate

### 2.1 What the specification fixes

- **The RSDP** (ACPI 6.6 §5.2.5.3): signature `"RSD PTR "`, a checksum over the first 20 bytes, then
  for revision 2 and later a length, the 64-bit XSDT address and an extended checksum over the whole
  structure. Both checksums sum the bytes covered, checksum fields included, to zero.
- **Locating it on UEFI** (§5.2.5.2): through the EFI configuration table, the ACPI 2.0+ GUID first
  and the ACPI 1.0 GUID as the fallback, read **before** `ExitBootServices()`. This is the one ACPI
  step that must happen in BCIR's UEFI phase.
- **Every system description table** shares a 36-byte header (§5.2.6): signature, length, revision,
  checksum at offset 9, OEM ID, OEM table ID, OEM revision, creator ID and creator revision. "The
  entire table, including the checksum field, must add to zero to be considered valid."
- **The FADT** (§5.2.9) carries the DSDT's address and the SMI fields §3.3 mediates: `SMI_CMD` at
  offset 48 (4 bytes, "reserved and must be zero on system that does not support System Management
  mode"), `ACPI_ENABLE` at 52, `ACPI_DISABLE` at 53, `S4BIOS_REQ` at 54, `PSTATE_CNT` at 55 and
  `CST_CNT` at 95, each a value the OS itself writes to `SMI_CMD`.

### 2.2 The schemas

Each table the program reads gets an X.692 encoding-definition module in `bcir/asn1/`, beside
[`BCIR-FrameHeader.ecn`](../../bcir/asn1/BCIR-FrameHeader.ecn), whose structure is the same kind of
fixed-format, pre-ASN.1 layout. One module per table: the common header, RSDP, XSDT, FADT, MADT,
MCFG, HPET (the event-timer blueprint already pins its 56 bytes), SPCR, DMAR/IVRS, SRAT/SLIT/HMAT,
WSMT and PRMT. The rails then generate what a hand-written loader would otherwise repeat:
- the C decoder through `cgen_ecn_codec.py` over `runtime/c/bcir_ecn_codec.c` (IF-5's ECN slice), which runs
  freestanding in the kernel and compiles under the verified C subset (the interface roadmap's
  ratchet check);
- the oracle's decoder, held in octet parity with the C twin;
- the encoder BCIR's own generated tables use (§5.7's "generated ACPI/SMBIOS content"), so the
  tables BCIR emits and the tables it reads are one schema's two directions.

**The checksum** is not an ASN.1 construct. It is BCIR's own ECN extension `#BCIR-CHECKSUM`
(`bcir/asn1/ecn_bcir.py`), in a namespace outside X.692 and refused unless enabled, here in its form
`octets-sum-to-zero`. The encoder sets the octet once the encoding around it stands, and the decoder
refuses a table whose octets do not sum to zero; `checksum_holds` asks the same of octets that were
read in another way. The RSDP's two checksums are one complete encoding within another: that of the
first 20 octets, and that of the whole. `bcir/tests/test_asn1_ecn_checksum.py` has a table with this
header as its example.

**What ACPI-1 must prove first.** The header and the FADT are fixed records. The MADT, SRAT and
DMAR carry lists of type-length subtables, and whether X.692 alone describes them, or an
IF-7-style extension is needed, is ACPI-1's question. It is not assumed here.

### 2.3 Measured before anything runs

AML is code, so the trust program's first law applies: **measure before execute** (root-of-trust
roadmap §3.3). Every table, the DSDT and each SSDT included, is measured before the interpreter
loads it. Which PCR and event type carry it is RoT1's PCR map's decision, not this document's. A
table that fails its schema or checksum is refused, logged and measured as refused, never repaired.

## 3. The interpreter and the mediation policy

### 3.1 The interpreter core
A strict ACPI interpreter in freestanding C, with an oracle twin:
- **The AML parser** is generated from chapter 20's grammar (ACPI 6.6 §20.2, "AML Grammar
  Definition") by BCIR-GEN, the grammar compiler whose first milestone landed with #838, with hard bounds on
  nesting depth, package length (a `PkgLength` lead byte announces 0–3 following bytes, §20.2),
  namespace size and object count. A bound exceeded is a refusal, never a truncation.
- **The namespace**: devices, methods, named objects, scopes and aliases, with load-time and
  run-time phases kept apart.
- **Methods**: up to seven arguments, `Serialized` or not, and a `SyncLevel` of 0–15 in
  `MethodFlags` (§20.2). Mutex acquisition is checked against `SyncLevel` ordering at run time.
- **A time budget on every evaluation.** Each method call gets a deadline from the event-timer
  substrate; `While` (opcode `0xA2`) counts iterations against it; `Stall` and `Sleep` are charged
  to it. A method that exceeds it is aborted, logged and reported, so firmware that loops forever
  cannot hang the kernel.
- **Notifications and events**: SCI, the GPE blocks and the fixed events on full-ACPI hardware, the
  Generic Event Device on hardware-reduced platforms, delivered as event phases (driver roadmap §5.5).
- **Deterministic replay.** Given the values every region read returned, an evaluation is
  deterministic. The interpreter records those reads, so any evaluation replays offline on the
  oracle and on the references (§7). This is the D4 replay corpus for ACPI.

### 3.2 One policy for every region access
Every `OperationRegion` access an AML method makes is a resource access under the driver contract
(driver roadmap §5.5), checked by one policy before it reaches hardware. The address spaces are the
ones ACPI 6.6 §5.2.3.2 lists: SystemMemory, SystemIO, PCI_Config, EmbeddedControl, SMBus,
SystemCMOS, PciBarTarget, IPMI, GeneralPurposeIO, GenericSerialBus, PCC, PRM (`0x0B`) and
Functional Fixed Hardware (`0x7F`), plus the OEM range `0x80`–`0xFF`.

| Space | Policy (candidate) |
|---|---|
| SystemMemory | allowed only inside ranges the UEFI memory map marks as firmware-reserved, ACPI NVS or MMIO, and never overlapping kernel memory, page tables, IOMMU tables or a BCIR artifact. A range a BCIR driver holds a lease on needs that lease (§5.5's buffer lease) |
| SystemIO | allowed only on ports the region declares, and those ports must not belong to a device a BCIR driver owns. `SMI_CMD` is special (§3.3) |
| PCI_Config, PciBarTarget | allowed for the device the region's scope names; a BAR or config space a BCIR driver owns needs its lease |
| EmbeddedControl, SMBus, IPMI, GenericSerialBus, GeneralPurposeIO, PCC | routed to the BCIR driver that owns that controller, through RuntimeChannel; no driver bound means a refusal, logged |
| PRM | routed to the PRM handler adapter (§4.2) |
| Functional Fixed Hardware | owned by the CPU driver (§5.6 row 11); refused until it binds |
| OEM range | refused unless a per-board record names the handler |

**Refusal is the default.** An access the policy does not allow returns a defined failure to the
method, the access is logged with the method's path, and the evaluation continues or aborts by the
method's own semantics. Nothing reaches hardware unchecked.

### 3.3 The SMI doorway
Two parties write `SMI_CMD`:
- **the OS itself**, with the values the FADT gives (§2.1): `ACPI_ENABLE` once at boot to take the
  ACPI hardware registers from SMM, and `PSTATE_CNT` and `CST_CNT` when it takes over performance
  and C-state control;
- **AML**, through a SystemIO region that covers the port.

The candidate policy:
1. **OS writes** come only from the kernel's ACPI core, only with the FADT's values, each logged.
2. **AML writes** are allowed only from methods on a per-board allow-list, which ACPI-0's survey
   seeds and telemetry extends. Every write is logged with the method path, the value and the SMI
   count delta.
3. **SMI accounting.** Where the CPU counts SMIs, the kernel reads the count before and after each
   evaluation that touched a region and records the delta. On Intel this is `MSR_SMI_COUNT`
   (`0x34`), model-specific, present from Nehalem (Linux's `turbostat` reads it). An SMI the
   evaluation did not explain by a mediated write is recorded as **unattributed**. Some chipsets trap
   other I/O addresses into SMM, and an unattributed SMI is how BCIR finds them. AMD's equivalent is
   ACPI-0's question, not assumed.
4. **Strict mode.** A board record may forbid AML writes to `SMI_CMD` entirely, with the features
   that need them reported unavailable rather than silently broken.

What this does **not** do: it does not see what the SMI handler then does, and it cannot stop an
SMI that the platform raises for its own reasons (power, thermal, chipset events). §4 is how BCIR
learns what the platform says about that.

One level down, the platform VM moves this doorway into the hypervisor. It intercepts every guest's
`SMI_CMD` write and forwards only certified requests, and it runs the platform's AML in its own
quarantine guest ([`BCIR_PLATFORM_VM_AND_SENTINEL_ROADMAP.md`](BCIR_PLATFORM_VM_AND_SENTINEL_ROADMAP.md) §2).

### 3.4 Dynamic loading and OS identity
- **`Load` and `LoadTable`** (§20.2) let AML load more tables at run time. The interpreter allows it
  only for a table that was in the measured set of §2.3, or that is measured and schema-checked
  before it loads. Any other is refused.
- **`_OSI`.** Firmware branches on the OS it believes it runs under. Linux answers yes to every
  Windows string and no to "Linux", because firmware is mostly tested only against Windows
  (Linux's `_OSI` documentation). BCIR adopts that default for compatibility (a decision ACPI-0
  confirms), and logs which strings each machine's firmware asks, so a divergent path is visible.
- **`_OSC`** negotiates control rather than assuming it (§5.7's rule): native PCIe hot-plug, AER and
  PME go to BCIR's PCIe driver only where the platform grants them.

## 4. What the platform says about its SMM, recorded as evidence

### 4.1 Three sources, three strengths

| Source | What it states | How strong |
|---|---|---|
| **WSMT** (Windows SMM Security Mitigations Table; signature reserved in ACPI 6.6 Table 5.6) | three firmware-set flags: `FIXED_COMM_BUFFERS` (`0x1`), `COMM_BUFFER_NESTED_PTR_PROTECTION` (`0x2`), `SYSTEM_RESOURCE_PROTECTION` (`0x4`) | a declaration. Microsoft states the OS cannot test it; it can only read the flags |
| **Intel System Resources Defense with PPAM** | the SMM policy Intel's PPAM module reports: memory ranges, I/O ports, MSRs, state-save protection, configuration lock | stronger: a public analysis reports the isolation level extended into PCR 20 and PPAM's digest into PCR 17 during a dynamic launch, so a quote carries it |
| **AMD SMM Supervisor** | a supervisor that runs third-party SMI handlers at CPL3 and governs privileged MSR, I/O and memory access through a per-platform deny-list | stronger: per Microsoft's description, AMD's Platform Security Processor authenticates it at dynamic launch, and a platform below the policy minimum gets capped measurements; how its policy is reported to a non-Windows OS is ACPI-0's question |

The table, the reports and the PCR evidence go into the machine's hardware record, the same
certificate that carries its target-access facts ([`BCIR_TARGET_ACCESS.md`](../BCIR_TARGET_ACCESS.md)),
each labeled **declared**, **reported** or **measured**. A declared protection is never shown as
a measured one. The two vendor paths depend on a dynamic launch, which is the trust program's RoT8
(physical rigs only; QEMU has none).

### 4.2 PRM: the path out of SMM
The Platform Runtime Mechanism moves platform runtime code out of SMM into handlers that run in the
OS context. ACPI 6.6 gives it an address space (`0x0B`, §5.2.3.2; the ASL keyword `PRM`, §19.2.7)
and reserves the `PRMT` signature (Table 5.6). EDK II's `PrmPkg` documents the model: handlers
identified by GUID, loaded into `EfiRuntimeServicesCode`, called under UEFI runtime-service rules
(at least 4 KiB of stack, 16-byte aligned), with the OS advertising PRM support through a
platform-wide `_OSC` capability bit.

For BCIR, a PRM handler is far better than an SMI: its code is visible, so it can be measured
before it runs, executed under a constrained mapping as UEFI runtime services are (§5.7 keeps those
narrow), timed and replayed. The candidate policy: advertise PRM support; measure every PRMT
handler; run handlers only through the adapter; count, per machine, how much runtime work the
firmware still sends to SMM. That count is BCIR's contribution to SMM minimization (the firmware
program's security-hardening milestone).

## 5. The BCIR ASL/AML subset

### 5.1 Two populations of AML
- **BCIR-authored AML**: the SSDTs BCIR generates for its own devices and drivers (§5.7's stage A
  generated content), and the AML parts of drivers that touch SMM. This is **in the subset by
  construction**: generated from the device model, compiled by BCIR's compiler, verified.
- **Vendor AML**: the platform's DSDT and SSDTs. BCIR cannot change it. The verifier classifies each
  method:
  - **in-subset**: it satisfies §5.3's laws, so it can be lowered to the claim graph, verified, and
    later run compiled rather than interpreted (ACPI-8);
  - **out-of-subset**: it runs only in the strict, mediated interpreter.

This is the AML counterpart of the ASN.1 work's **canonical or excluded**
([`BCIR_ASN1_BUILDOUT_ROADMAP.md`](../BCIR_ASN1_BUILDOUT_ROADMAP.md)): **verified or mediated**.
Nothing vendor-supplied runs unmediated.

### 5.2 One claim graph for three front ends
The subset lowers into the same BCIR claim graph as the verified C subset
([`BCIR_C_SUBSET_AUDIT_2026-11-10.md`](../research/BCIR_C_SUBSET_AUDIT_2026-11-10.md)) and the
macro-assembly front end (MAP/ROP, MC3 in
[`BCIR_MACHINE_CODE_HAL_ISA_AUDIT.md`](../BCIR_MACHINE_CODE_HAL_ISA_AUDIT.md)):

| AML construct | Its claim-graph meaning | Shared with |
|---|---|---|
| `OperationRegion` | a resource record of §5.5: space, base, length, rights | MAP's resource declarations; the driver's register windows |
| `Field` and its units | a fixed bit layout over the region, volatile device storage | the C subset's device bit-fields (CSUB-7) and ECN layouts; generated from one device schema (D-R6) |
| a method | a function in the call DAG, no recursion | the C subset's R18 |
| `While` with a proved bound | a bounded loop | the C subset's bounded polling |
| `Stall`, `Sleep` | a timed wait on the event-timer substrate | the timer T-laws |
| a `SMI_CMD` write | a call of the one generated SMI gateway (§5.3) | — |
| `Notify` | an event phase | the UART's IRQ event phases |

One device model then generates the C driver, the MAP view, the ECN schema and the SSDT that
describes the device, and one verifier checks them together. A driver that touches SMM states its
SMM interface once, in the model, and every view agrees.

### 5.3 The subset's laws (candidates)
Advisory first, as `R3-uart` is, then gating once the rungs give evidence. They bind BCIR-authored
AML and classify vendor AML; they never reject a vendor table from loading.
1. **No recursion.** Method calls form a DAG (R18's discipline).
2. **Bounded loops.** Every `While` has a statically proved bound, or a constant iteration budget
   stated in the source.
3. **Declared regions.** Every `OperationRegion` has a constant space, base and length, so §3.2's
   policy can check it statically.
4. **One SMI gateway.** BCIR-authored AML writes `SMI_CMD` only through one generated method whose
   command values are an enumerated set from the device model. The verifier refuses any other
   write path to the port.
5. **PRM before SMI.** Where the platform offers a PRM handler for an operation, BCIR's AML calls it
   rather than the SMI gateway.
6. **No dynamic code.** No `Load`, `LoadTable` or `Unload` in BCIR-authored AML.
7. **Ordered locks.** Mutex acquisitions follow `SyncLevel` order, checked statically.
8. **Bounded stalls.** `Stall` arguments are constants within the budget the timer substrate grants.
9. **No OS sniffing.** BCIR-authored AML does not branch on `_OSI`.
10. **Measured and reproducible.** A BCIR table's AML is byte-for-byte reproducible from its source
    and toolchain digest, and its hash is what the measurement manifest predicts (RoT1).

### 5.4 A subset, never a dialect
The subset is a strict subset of AML 6.6 and of ASL's chapter 19. Every BCIR-authored table must:
- load and run unchanged under ACPICA (Linux, and `acpiexec` in CI), under uACPI, and under
  Windows where a rig provides it;
- round-trip through ACPICA's disassembler to ASL that `iasl` compiles back to identical AML,
  where `iasl` emits the same encoding, or to AML whose replay matches where it does not.

Anything BCIR needs beyond AML lives outside the table, in the device model and its other views,
exactly as BCIR's ECN checksum extension lives in its own namespace outside the X.692 conformance
claim. On BCIR-Linux, BCIR's SSDTs load through Linux's documented SSDT-overlay paths (the initrd,
an EFI variable, or configfs), so the Linux rail runs the same AML before the native kernel does.

## 6. Emulation first

| Level | What runs | What it can debug |
|---|---|---|
| **E0: hosted** | the oracle and the C interpreter in user space over captured tables, with `acpiexec` and uACPI's test runner beside them | the parser, namespace, methods, budget, policy and replay, with no ring 0 |
| **E1: QEMU Q35 + OVMF with SMM** | OVMF built with `-D SMM_REQUIRE`, QEMU `-machine q35,smm=on` with the flash marked secure (OVMF's README; Q35 only), plus swtpm | the UEFI-phase table handoff, measurement, the ring-0 interpreter and the SMI doorway against a real SMM implementation |
| **E2: BCIR-Linux** | BCIR's SSDTs as overlays under stock Linux's ACPICA (K0) | that BCIR's AML is valid AML on an independent interpreter |
| **E3: physical** | boards whose platform offers SMM isolation, PRM or both, with a recovery path | the §4 evidence, real SMI behavior, `MSR_SMI_COUNT`, vendor AML at scale |

## 7. Differential testing: the reference rail

The interpreter is held to two independent interpreters, the way the ASN.1 oracle holds the C twins:
- **uACPI** (MIT License; its README says it matches Windows' interpreter where that differs from
  ACPICA), which may be studied and, with its notice, imported;
- **ACPICA** (offered under GPLv2, BSD and Intel licenses), used as a tool, `iasl` and `acpiexec`,
  outside the tree (the driver roadmap's §5.8 copyleft rule applies to any GPL use).

For each table set, all three evaluate the same methods over the same recorded region reads; their
results, namespace dumps and region-access traces must agree, and every disagreement is triaged
into a BCIR bug, a reference bug or a specification ambiguity (§8).

**Corpus provenance.** Real machines' DSDT/SSDT dumps are vendor firmware. They do not enter the
tree, as AGENTS.md requires for any corpus whose redistribution is unclear: they are fetched by
pinned digest, or kept outside the repository, and named in the fuzz record by digest only. QEMU's
generated tables and BCIR's synthesized tables form the in-tree corpus.

## 8. Specification discrepancies found while planning

| ID | Where | What | Working reading |
|---|---|---|---|
| A1 | ACPI 6.6 §20.2 vs §5.2.3.2 and §19.2.7 | The AML grammar's `RegionSpace` list stops at `0x0A` PCC; the address-space table and the ASL keyword list add PRM (`0x0B`) and Functional Fixed Hardware (`0x7F`) | the parser accepts `0x0B` and `0x7F` as §5.2.3.2 lists them |

## 9. Costs and risks

| Risk | Control / stop condition |
|---|---|
| The interpreter is mistaken for SMM isolation | §0's first answer is stated wherever the program is summarized; SMM evidence is labeled declared, reported or measured (§4.1) |
| Vendor firmware takes a path BCIR's `_OSI` answer did not expect | Linux's default answers; every `_OSI` query logged; a divergence becomes a per-board record, not a code branch |
| Strict mediation breaks a platform feature | refusals are logged with the method path; a board record can widen a rule only with evidence, never by default |
| The subset drifts into a dialect | §5.4: every BCIR table loads unchanged under ACPICA and uACPI in CI |
| ACPI revisions outpace the parser | the grammar is generated from the specification by BCIR-GEN, and the version is pinned per release |
| A vendor DSDT enters the tree | §7's provenance rule; dumps by digest only |
| The SMI counter is absent (AMD, or a virtual machine) | unattributed-SMI accounting reported unavailable, never zero |

## 10. The rungs

| Rung | Deliverable | Exit evidence |
|---|---|---|
| **ACPI-0: research contract** | the threat model (malicious or buggy AML, table injection, SMI abuse from the OS side, TOCTOU between measurement and load); the SMI allow-list survey across QEMU and target boards; the `_OSI` decision; AMD's SMI-count and SMM-policy reporting; §8's discrepancies | reviewed decisions on §3.3, §3.4 and §4 |
| **ACPI-1: table schemas** | §2's ECN modules for the header, RSDP, XSDT, FADT, MADT, MCFG, HPET, SPCR, DMAR/IVRS, SRAT/SLIT/HMAT, WSMT, PRMT; the type-length subtable question | octet parity, oracle and C twin, over QEMU's tables and synthesized malformed ones; every malformed table refused |
| **ACPI-2: the loader** | RSDP from the configuration table before `ExitBootServices()`, the XSDT walk, checksums, measurement, the typed registry (the driver order's row 4) | the event log replays the table measurements (RoT1's prediction); a corrupted table is refused and measured as refused |
| **ACPI-3: AML parser** | BCIR-GEN over chapter 20's grammar, bounded | parses QEMU's DSDT/SSDTs identically to `acpiexec`'s disassembly; bounded fuzzing refuses without crashing |
| **ACPI-4: hosted interpreter** | §3.1's core in user space, oracle and C, with replay | method results, namespace dumps and region traces agree with uACPI and `acpiexec` over the corpus (§7) |
| **ACPI-5: mediation** | §3.2–§3.4's policy, the SMI gateway accounting, refusal semantics | every region access in a replayed corpus passes through one policy; refused accesses are logged with their method paths |
| **ACPI-6: ring 0 on QEMU** | the interpreter in the native kernel on E1, with the SMI doorway live against OVMF's SMM | the boot runs `ACPI_ENABLE` once, `_OSC` negotiation and power-button and sleep paths; every `SMI_CMD` write is attributed |
| **ACPI-7: the subset compiler** | BCIR-ASL to subset AML, §5.3's laws on the law rail, SSDTs generated from device models | §5.4's checks pass under ACPICA and uACPI; reproducible hashes match the manifest |
| **ACPI-8: compiled vendor methods** | in-subset vendor methods lowered to the claim graph and run compiled | replay parity with the interpreter on every recorded trace before any compiled method replaces an interpreted one |
| **ACPI-9: physical evidence** | boards with SMM isolation, PRM or both (E3), with the trust program's dynamic launch where §4's reports need it | the hardware record carries §4's evidence with its labels; unattributed SMIs are counted |

ACPI-0 and ACPI-1 can run with the driver order's row 4 (ACPI static tables), which they replace in
part: row 4's parsers become ACPI-1's generated ones. ACPI-3 to ACPI-5 are hosted and need no ring
0. ACPI-6 binds with row 8 (UEFI stage A with the trust program). ACPI-9 needs physical rigs and
the trust program's RoT8 (driver roadmap §5.6, root-of-trust roadmap §5).

## 11. What this document does not claim

- That an AML interpreter, or anything an OS does, isolates SMM. Only the platform can.
- That any piece of this is built. Every rung is a plan.
- That `MSR_SMI_COUNT` exists on every Intel part or under every hypervisor. Its presence is
  detected, never assumed.
- That WSMT's flags are true. They are recorded as the firmware's declaration.
- That BCIR's subset changes ACPI. It is a subset, checked against independent interpreters.

## 12. Sources

Cited by section when a rung uses them:
- the UEFI Forum's ACPI Specification 6.6: §5.2.3.2 (address-space IDs), §5.2.5.2–§5.2.5.3 (RSDP
  location and layout), §5.2.6 and Table 5.6 (the table header; WSMT and PRMT signatures), §5.2.9
  (FADT), chapter 19 (ASL reference, §19.2.7 region keywords), chapter 20 (AML, §20.2 grammar),
  chapter 21 (data tables);
- UEFI 2.11 (the EFI configuration table, `ExitBootServices()`) and PI 1.10 (Management Mode);
- EDK II: `OvmfPkg/README` (SMM on QEMU Q35), `PrmPkg/Readme.md` (PRM), and
  `MdePkg/Include/IndustryStandard/WindowsSmmSecurityMitigationTable.h` (WSMT flags);
- Microsoft: "Understanding the Windows SMM Security Mitigation Table (WSMT)", and "System
  Management Mode deep dive: How SMM isolation hardens the platform" (Microsoft Security blog,
  2020-11-12) for Intel's and AMD's SMM protections;
- Satoshi Tanda's public analysis of Intel's System Security Report and PPAM (2024-03-18);
- the Linux kernel documentation: "Linux ACPI _OSI" and "SSDT Overlays"; the `turbostat` patch that
  added `MSR_SMI_COUNT` (`0x34`);
- uACPI's README and license; Intel's ACPICA overview and licensing pages;
- QEMU's Q35 and SMM documentation, and swtpm.

Material distributed under confidentiality terms stays out, per the driver roadmap's
[§8.3](BCIR_DRIVER_KERNEL_ROADMAP.md#83-resource-control-and-publication-rules).

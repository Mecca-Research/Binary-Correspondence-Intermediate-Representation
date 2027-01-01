# Where each ASN.1 encoding rule fits (2027-01-01)

*Written by `python3 tools/asn1/placement.py --write` from `bcir/asn1/placement.py`. `--check` and `bcir/tests/test_asn1_placement.py` hold it to the code. Do not edit it by hand.*

The interface phase built the encoding rules of X.690 to X.697 on every rail. This record says where each of them belongs in BCIR's own system: in the kernel and its drivers, in IPC, and where language models are processed and trained. It answers by the law that encoding selection already has (LangRef 17.6). A boundary names what it requires of an encoding, and a rule that lacks one of those properties is no candidate there. Among the rules that are left, the fewest octets decide.

Three kinds of statement are kept apart:

- **Exact.** Every property, size and verdict of sections 1 to 4. They follow from the schema and the rules, and are the same on every host.
- **Indicative.** The times of section 5. They are of one host, and decide nothing here. A timing objective is `select_certified`'s to decide, from a frozen table of a measured target.
- **Not said.** Nothing here compares BCIR with another format, so nothing here is a claim under the interface roadmap's 4.3.

## 1. The answer

| Rule | Where it fits | What decides |
|---|---|---|
| **ECN** (X.692) | Octets that a device or a standard has fixed: registers, descriptor rings, packet headers, firmware tables. | No fixed rule writes them (3.1). The generated C is freestanding and allocates nothing (`cgen_ecn_codec.py`). |
| **COER** (X.696) | Records of a fixed width on a ring. Small control records between processes. Samples of telemetry. The projection of a native record. | Every field is whole octets, and a type without OPTIONAL and lists has one size. A field is then read where it lies (`views.py`). |
| **UPER** (X.691, canonical) | Numbers of a small range in bulk, stored or sent: shards of tokens, the tokens of an example. Messages between devices on a narrow link. | The fewest octets. Elements of one width are still read in place. |
| **APER** (X.691, canonical) | Where a standard names it, as 3GPP's S1AP does. No boundary of BCIR's own. | It has no fixed size, and where size decides it is not the smallest (4.4). |
| **DER** (X.690) | What is signed, or named by its digest, or walked by a reader that has no schema: manifests, certificates, knowledge epochs. | One encoding for a value, and lengths that a reader follows. Never on a ring. |
| **Canonical JER** (BCIR's profile of X.697) | What a person writes and reads. It is compiled before anything runs. | It is text. |
| **BER, BASIC-PER, BASIC-OER, JER** | Read, and never written. | A value has more than one encoding under them (LangRef 17.2). |
| **A native layout** | Words that a loop reads where they lie: a shard of tokens in a training run (BTKS), the frozen records of the runtime. | No rule has words in the order of the host. ASN.1's part there is a projection beside the layout, or a description of it in ECN. |

## 2. What a boundary can require

| Property | What it says, and where the answer comes from |
|---|---|
| `canonical` | one value has one encoding, so the octets can be digested and compared (LangRef 17.2) |
| `octet-fields` | every field is whole octets: X.690 and X.696 write octets, X.691 and JSON do not |
| `fixed-size` | every value of the type has the same length: the layout report's least and most bits are equal |
| `bounded` | no value of the type is longer than a bound that the layout report gives |
| `self-delimiting` | a reader without the schema finds where a value ends and can pass over it (X.690's lengths, JSON's grammar; X.691 7.2 and X.696 6.2 say that theirs cannot) |
| `text` | a person reads and writes it |
| `generated-c` | the generator compiles the type under the rule to C that encodes and decodes |
| `given-layout` | the octets are fixed from outside: a device's, a table's or a standard's, with computed checks and fields that size other fields |
| `host-words` | words in the order of the host, which a consumer reads where they lie |

How far a verdict reaches:

| Decided | Meaning |
|---|---|
| requirement | one rule has all that the boundary requires |
| every value | the layout report proves it: the rule's longest encoding is no longer than any other's shortest |
| tape | by the octets of the tape's values, which another distribution of values may change |
| no budget | the boundary is short of nothing, and DER stays (LangRef 17.6) |
| no rule | no fixed rule has what the boundary requires |

The candidates are the five rules that may be selected (`selection.SELECTABLE`): DER, UPER and APER in their canonical variants, COER, and BCIR's canonical profile of JER.

## 3. The boundaries

The types are `placement.MODULE`. The values of each tape come from a seed and the distribution that is named with it.

### 3.1 `device-layout`: a header, a register block or a table whose octets a device or a standard has fixed

- **Whose it is:** kernel and drivers; LangRef 17.4; docs/kernel/BCIR_ACPI_AML_ROADMAP.md 2.2; the packet codecs of IF-24.
- **Requires:** `given-layout`.
- **Tape:** 64 values of `Header`: IPv4 headers with random fields, 0 to 40 octets of options, and the checksum that RFC 1071 gives.

| Rule | Of what is required, it has | Octets on the tape | Octets of one value | Bits of any value |
|---|---|---|---|---|
| DER | none | 3,870 | 52 to 95 | no report |
| UPER | none | 1,736 | 21 to 61 | 166 to 486 |
| APER | none | 1,800 | 22 to 62 | 169 to 552 |
| COER | none | 1,928 | 24 to 64 | 192 to 512 |
| JER | none | 12,482 | 180 to 263 | no report |

**Left after the requirements:** none. **Placed:** ECN (X.692). **Decided:** no rule.

The layout is `bcir/net/ecn/BCIR-IPv4.ecn`'s. Of the 64 headers, the fixed rules write the octets that the layout has for 0 (DER), 0 (UPER), 0 (APER), 0 (COER), 0 (JER).

### 3.2 `ring-record`: a record of fixed width on a submission or completion ring

- **Whose it is:** kernel and drivers; docs/kernel/BCIR_DRIVER_KERNEL_ROADMAP.md 7.1 and 7.4.
- **Requires:** `canonical`, `octet-fields`, `fixed-size`, `generated-c`.
- **Tape:** 256 values of `RingRecord`: a sequence that counts up, eight queues, page-aligned addresses of 48 bits, lengths of 1 to 16 pages, a status that is 0 in 15 of 16.

| Rule | Of what is required, it has | Octets on the tape | Octets of one value | Bits of any value |
|---|---|---|---|---|
| DER | not `fixed-size` | 7,057 | 26 to 29 | no report |
| UPER | not `octet-fields` | 5,376 | 21 | 162 |
| APER | not `octet-fields`, `fixed-size` | 4,365 | 17 to 18 | 65 to 204 |
| COER | all | 5,376 | 21 | 168 |
| JER | not `octet-fields`, `fixed-size`, `generated-c` | 23,903 | 90 to 98 | no report |

**Left after the requirements:** COER. **Placed:** COER. **Decided:** requirement.

Every encoding has the same places, so a field is read where it lies: `views.view(types, "RingRecord")` writes `v_ringrecord_view.h`, over 21 octets.

### 3.3 `ipc-control`: a small control record between two processes, or between a service and its client

- **Whose it is:** IPC; docs/kernel/BCIR_DRIVER_KERNEL_ROADMAP.md 7.4; docs/BCIR_AI_SYSTEM_ROADMAP.md (control records on rings).
- **Requires:** `canonical`, `octet-fields`, `bounded`, `generated-c`.
- **Tape:** 256 values of `Control`: a sequence that counts up, 64 channels, lengths below 65,536, a deadline in half of them, a name of 8 to 24 octets in a quarter.

| Rule | Of what is required, it has | Octets on the tape | Octets of one value | Bits of any value |
|---|---|---|---|---|
| DER | not `bounded` | 7,494 | 21 to 55 | no report |
| UPER | not `octet-fields` | 5,650 | 18 to 43 | 141 to 403 |
| APER | not `octet-fields` | 4,369 | 10 to 41 | 52 to 445 |
| COER | all | 6,418 | 21 to 46 | 168 to 432 |
| JER | not `octet-fields`, `bounded`, `generated-c` | 26,603 | 83 to 160 | no report |

**Left after the requirements:** COER. **Placed:** COER. **Decided:** requirement.

### 3.4 `device-message`: a message between devices, over a link on which every bit is sent

- **Whose it is:** kernel and drivers; docs/kernel/BCIR_PLATFORM_VM_AND_SENTINEL_ROADMAP.md (bounded types with generated decoders).
- **Requires:** `canonical`, `bounded`, `generated-c`.
- **Tape:** 256 values of `Report`: numbers uniform over their ranges, a speed in three quarters, a heading in half, 0 to 8 lanes.

| Rule | Of what is required, it has | Octets on the tape | Octets of one value | Bits of any value |
|---|---|---|---|---|
| DER | not `bounded` | 10,150 | 22 to 55 | no report |
| UPER | all | 3,735 | 11 to 18 | 81 to 139 |
| APER | all | 4,666 | 13 to 22 | 44 to 191 |
| COER | all | 5,232 | 14 to 26 | 112 to 208 |
| JER | not `bounded`, `generated-c` | 29,084 | 87 to 139 | no report |

**Left after the requirements:** UPER, APER, COER. **Placed:** UPER. **Decided:** tape.

### 3.5 `signed-artifact`: an artifact that is signed or named by its digest: a manifest, a certificate, a knowledge epoch

- **Whose it is:** interchange; LangRef 17.2 (DER out, BER in); bcir/asn1/knowledge_epoch.py; bcir/pkix.
- **Requires:** `canonical`, `self-delimiting`.
- **Tape:** 32 values of `Manifest`: names and paths of ASCII letters, random digests, 1 to 16 parts, sizes below 2^32.

| Rule | Of what is required, it has | Octets on the tape | Octets of one value | Bits of any value |
|---|---|---|---|---|
| DER | all | 21,543 | 143 to 1,244 | no report |
| UPER | not `self-delimiting` | 20,337 | 130 to 1,182 | 620 to no bound |
| APER | not `self-delimiting` | 19,609 | 127 to 1,140 | 567 to no bound |
| COER | not `self-delimiting` | 20,369 | 131 to 1,183 | 632 to no bound |
| JER | all | 38,361 | 269 to 2,163 | no report |

**Left after the requirements:** DER, JER. **Placed:** DER. **Decided:** no budget.

### 3.6 `authoring`: what a person writes and reads: a manifest's source, a configuration, a dump for a defect

- **Whose it is:** interchange; docs/kernel/BCIR_DRIVER_KERNEL_ROADMAP.md 3.1 (never in an interrupt, DMA, submission or completion path).
- **Requires:** `text`.
- **Tape:** 32 values of `Manifest`: the values of signed-artifact.

| Rule | Of what is required, it has | Octets on the tape | Octets of one value | Bits of any value |
|---|---|---|---|---|
| DER | none | 21,543 | 143 to 1,244 | no report |
| UPER | none | 20,337 | 130 to 1,182 | 620 to no bound |
| APER | none | 19,609 | 127 to 1,140 | 567 to no bound |
| COER | none | 20,369 | 131 to 1,183 | 632 to no bound |
| JER | all | 38,361 | 269 to 2,163 | no report |

**Left after the requirements:** JER. **Placed:** JER. **Decided:** requirement.

### 3.7 `token-hot`: tokens that a training or inference loop reads where they lie

- **Whose it is:** language models; bcir/frontends/models/token_shards.py (BTKS); runtime/c/bcir_tokload.h.
- **Requires:** `host-words`.
- **Tape:** 4 values of `Shard12`: 4,096 tokens uniform below 4,096.

| Rule | Of what is required, it has | Octets on the tape | Octets of one value | Bits of any value |
|---|---|---|---|---|
| DER | none | 65,057 | 16,259 to 16,272 | no report |
| UPER | none | 24,576 | 6,144 | 49,152 |
| APER | none | 32,768 | 8,192 | 65,536 to 94,208 |
| COER | none | 32,780 | 8,195 | 65,560 |
| JER | none | 77,516 | 19,323 to 19,416 | no report |

**Left after the requirements:** none. **Placed:** the native layout (BTKS). **Decided:** no rule.

### 3.8 `token-store`: a shard of tokens that is stored or sent, of a vocabulary of 4,096

- **Whose it is:** language models; bcir/frontends/models/token_shards.py (what a shard is today).
- **Requires:** `canonical`, `bounded`, `generated-c`.
- **Tape:** 4 values of `Shard12`: 4,096 tokens uniform below 4,096.

| Rule | Of what is required, it has | Octets on the tape | Octets of one value | Bits of any value |
|---|---|---|---|---|
| DER | not `bounded` | 65,057 | 16,259 to 16,272 | no report |
| UPER | all | 24,576 | 6,144 | 49,152 |
| APER | all | 32,768 | 8,192 | 65,536 to 94,208 |
| COER | all | 32,780 | 8,195 | 65,560 |
| JER | not `bounded`, `generated-c` | 77,516 | 19,323 to 19,416 | no report |

**Left after the requirements:** UPER, APER, COER. **Placed:** UPER. **Decided:** every value.

Every encoding has the same places, so a field is read where it lies: `views.view(types, "Shard12")` writes `v_shard12_uper_view.h`, over 6,144 octets.

### 3.9 `token-store-wide`: the same of a vocabulary of 100,000

- **Whose it is:** language models; bcir/frontends/models/token_shards.py (what a shard is today).
- **Requires:** `canonical`, `bounded`, `generated-c`.
- **Tape:** 4 values of `Shard17`: 4,096 tokens uniform below 100,000.

| Rule | Of what is required, it has | Octets on the tape | Octets of one value | Bits of any value |
|---|---|---|---|---|
| DER | not `bounded` | 76,501 | 19,112 to 19,139 | no report |
| UPER | all | 34,816 | 8,704 | 69,632 |
| APER | all | 54,669 | 13,636 to 13,716 | 40,960 to 135,168 |
| COER | all | 65,548 | 16,387 | 131,096 |
| JER | not `bounded`, `generated-c` | 96,448 | 24,088 to 24,141 | no report |

**Left after the requirements:** UPER, APER, COER. **Placed:** UPER. **Decided:** tape.

Every encoding has the same places, so a field is read where it lies: `views.view(types, "Shard17")` writes `v_shard17_uper_view.h`, over 8,704 octets.

### 3.10 `example-record`: one example of a training set, with its tokens

- **Whose it is:** language models; docs/BCIR_AI_SYSTEM_ROADMAP.md (the train service's records).
- **Requires:** `canonical`, `bounded`, `generated-c`.
- **Tape:** 64 values of `Example`: an id that counts up, 1,024 sources, 32 to 512 tokens uniform below 50,000.

| Rule | Of what is required, it has | Octets on the tape | Octets of one value | Bits of any value |
|---|---|---|---|---|
| DER | not `bounded` | 84,292 | 169 to 2,221 | no report |
| UPER | all | 38,734 | 77 to 1,017 | 85 to 8,261 |
| APER | all | 38,734 | 77 to 1,017 | 76 to 11,888 |
| COER | all | 38,903 | 79 to 1,020 | 104 to 8,288 |
| JER | not `bounded`, `generated-c` | 114,198 | 261 to 2,973 | no report |

**Left after the requirements:** UPER, APER, COER. **Placed:** UPER. **Decided:** tape.

### 3.11 `telemetry-sample`: a sample of a counter, written at a high rate while a run is measured

- **Whose it is:** language models; docs/kernel/BCIR_DRIVER_KERNEL_ROADMAP.md 4.3 (telemetry discipline).
- **Requires:** `canonical`, `octet-fields`, `fixed-size`, `generated-c`.
- **Tape:** 256 values of `Sample`: a counter that counts up, 64 sources, values uniform over 32 bits, a stamp that rises.

| Rule | Of what is required, it has | Octets on the tape | Octets of one value | Bits of any value |
|---|---|---|---|---|
| DER | not `fixed-size` | 6,016 | 23 to 24 | no report |
| UPER | not `octet-fields` | 4,352 | 17 | 136 |
| APER | not `octet-fields`, `fixed-size` | 4,094 | 15 to 16 | 39 to 171 |
| COER | all | 4,352 | 17 | 136 |
| JER | not `octet-fields`, `fixed-size`, `generated-c` | 18,011 | 67 to 72 | no report |

**Left after the requirements:** COER. **Placed:** COER. **Decided:** requirement.

Every encoding has the same places, so a field is read where it lies: `views.view(types, "Sample")` writes `v_sample_view.h`, over 17 octets.

## 4. What the verdicts rest on

### 4.1 The kernel and its drivers

The driver roadmap keeps two things apart (3.1, 7.1). The UAPI and the rings use fixed-width typed records. ASN.1
with JER is a rail for authoring and interchange, and no interrupt, DMA, submission or completion path parses it.
This record does not move that line. It says which rule an ASN.1 type has on each side of it.

- **A layout that is given.** The IPv4 header of IF-24 is the example. No fixed rule writes its octets for any
  header of the tape. UPER comes nearest, since its numbers are the header's own bits. It still puts a length before
  the options, where the header's `ihl` says how long they are, and it leaves the checksum to its caller. Such
  layouts are ECN's. What a driver links is the compiled codec (`cgen_ecn_codec.py` over
  `runtime/c/bcir_ecn_codec.c`): freestanding, without allocation and without recursion.
- **A record on a ring.** `RingRecord` has 21 octets under COER for every value, and each
  field begins at an octet. UPER has the same size here with fields that begin within octets. APER is smaller on
  the tape (4,365 octets against 5,376) and has no fixed size.
- **A message between devices.** Where every bit is sent, UPER has 3,735 octets on the tape,
  APER 4,666 and COER 5,232.

### 4.2 IPC

A control record with an optional name has no fixed size under any rule. COER is the one rule whose fields are whole
octets and whose size has a bound, with 6,418 octets on the tape. APER would have
4,369, with a length before each number above two octets and fields that a reader shifts for.
The roadmap's native IPC (7.4) leaves the encoding of its control messages open. By this record it is COER where
such a message is an ASN.1 type, and the fixed native record where it is not.

### 4.3 Language models

- **Tokens in a loop.** A training or inference loop reads tokens where they lie. No rule has words in the order of
  the host, so the shard that a loop reads stays the native layout (BTKS). A rule would add a pass over every token.
- **Tokens that are stored or sent.** Under UPER a token has the bits of its vocabulary. A shard of 4,096 tokens of
  a vocabulary of 4,096 has 6,144 octets, against 8,195 under COER: a quarter
  fewer for every value. With a vocabulary of 100,000 it is 8,704 against
  16,387. Each token has one width, so token `i` begins at bit `i` times that width, and a
  view reads it without reading the shard.
- **An example with its tokens.** UPER has 38,734 octets on the tape, APER
  38,734 and COER 38,903. The tokens have 16 bits under all three, so
  size hardly tells them apart. Where two have the same octets, the order in which the candidates are declared
  decides, and that is no reason of its own. What would tell them apart is the time to read, which this record does
  not decide.
- **Telemetry.** A sample has 17 octets under COER for every value, as a ring record
  has.
- **Artifacts.** A manifest, a knowledge epoch and a lookup envelope are signed or named by a digest, and stay DER.

### 4.4 APER

APER is placed on no boundary. On the control record it has the fewest octets of all, because it writes a number
above two octets in as few octets as the number has, behind a length. It pays for that with sizes that follow the
values, so it has no fixed places. Where it is smallest, a boundary requires whole octets or a fixed size. Where
size alone decides, UPER is smaller. BCIR speaks APER where a peer's standard names it, as the telecom workload of
IF-9 does. It is no choice of BCIR's own.

### 4.5 What this does not decide

- **Times.** Section 5 is one host. A boundary that is short of time needs a frozen table of its target.
- **Other values.** A verdict that is decided by the tape is a statement about the tape's values.
- **Later versions.** No type here has an extension marker. A type with one has no fixed size under any rule.
- **The frozen layouts.** StreamPack, the control record, the telemetry frame and BTKS stay as they are. A rule
  beside one of them is a projection, and the native octets stay the authority.
- **Adoption.** Each roadmap decides for its own boundary. This record is what such a decision can cite.

## 5. Times on one host (indicative)

Host: Intel(R) Xeon(R) Processor @ 2.30GHz, Linux x86_64; Ubuntu clang version 18.1.3 (1ubuntu1), `-std=c11 -O2`; the shortest of 15 rounds. A shared, virtual host, and no calibration target.

Nanoseconds for one value of the tape. *Read* is the generated decoder into a value with an arena, *write* the generated encoder. *In place* is the view: `check` and every field of a record, or all elements of an array into the caller's own, checked as they are read; *sink* is the generated decoder's typed sink into the same array.

| Boundary | Type | DER read / write | UPER read / write | APER read / write | COER read / write | In place |
|---|---|---|---|---|---|---|
| `device-layout` | `Header` | 151.0 / 27.2 | 8.7 / 5.1 | 10.1 / 5.0 | 3.0 / 4.1 |  |
| `ring-record` | `RingRecord` | 67.5 / 13.6 | 5.2 / 3.7 | 23.4 / 10.7 | 1.9 / 1.6 | COER 1.5 |
| `ipc-control` | `Control` | 71.5 / 11.7 | 7.2 / 4.3 | 32.0 / 9.7 | 2.7 / 3.4 |  |
| `device-message` | `Report` | 125.7 / 27.0 | 20.4 / 11.3 | 24.7 / 14.1 | 7.3 / 6.0 |  |
| `signed-artifact`, `authoring` | `Manifest` | 448.4 / 248.2 | 228.3 / 228.7 | 234.0 / 211.1 | 167.1 / 167.6 |  |
| `token-hot`, `token-store` | `Shard12` | 44,778.5 / 6,652.5 | 2,143.3 / 3,162.4 | 5,727.5 / 14,754.4 | 1,277.6 / 2,040.7 | UPER 1,210.7 (sink 2,171.4) |
| `token-store-wide` | `Shard17` | 65,411.0 / 22,812.1 | 4,007.7 / 3,557.1 | 19,105.9 / 23,217.2 | 1,022.9 / 1,596.2 | UPER 2,294.0 (sink 4,040.8) |
| `example-record` | `Example` | 4,286.6 / 1,566.1 | 318.3 / 271.8 | 446.9 / 295.6 | 127.2 / 160.1 |  |
| `telemetry-sample` | `Sample` | 46.1 / 8.5 | 2.9 / 2.1 | 15.2 / 7.2 | 1.3 / 1.5 | COER 1.1 |

## 6. How to run it again

```bash
python3 tools/asn1/placement.py --check             # the record and the store are what the code computes
python3 tools/asn1/placement.py --text              # the verdicts
python3 tools/asn1/placement.py --write --measure   # measure on this host, then write both
```

The exact part is `docs/measurements/asn1_placement.json`'s `exact`; the measurement is its `indicative`. Schema version 1; module b50b3ff20a9e0be3.

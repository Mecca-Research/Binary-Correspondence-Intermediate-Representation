# BCIR telemetry / monitoring pipeline — research & scoping

> Research input for the BCIR telemetry/monitoring pipeline. Surveys industry telemetry
> sources and standards across seven layers, maps each to BCIR's existing surfaces, and
> scopes what to include. Related: [`HETEROGENEOUS_CHANNELS.md`](HETEROGENEOUS_CHANNELS.md)
> (the channel signal-provider seam), [`CPP_HANDOFF_BOUNDARY.md`](../languages/CPP_HANDOFF_BOUNDARY.md)
> (the airlock shape this mirrors), [`SYCL_INTEROP.md`](SYCL_INTEROP.md).
>
> **The governing invariant first:** telemetry is a *graded L2/L3 signal*. It MAY inform plan
> cost (the `theta` runtime state, calibration of cost-vector weights) but it may NEVER be or
> alter an R-law legality verdict. The decision/legality path stays deterministic/integer/Q8;
> telemetry feeds the *cost/optimization* side only — the two-truth quarantine, applied to
> measurement.

## 0. What BCIR already has (the substrate this builds on)
- **`bcir/telemetry.py`** — `TelemetryRing` (fixed-width RAM ring; fixed-stride `DataDNA`
  records `<7q>`), `TelemetryIntegrity` + `sanitize_events` (signed-i64/type/range validation,
  blindness and record-order evidence), and `parse_shared_ring` (header/stride/bounds checks).
  Long-running monotonic heads wrap slots correctly. The Python ring and C emitter are a
  **quiescent-snapshot v1 baseline**, not a concurrent resident-driver ring: the shared layout
  has no tail, producer generation, per-slot publication sequence, explicit loss/backpressure,
  or Python acquire load.
- **`bcir/telemetry_frame.py` + `runtime/c/bcir_telemetry_frame.{c,h}`** — frozen BTLM v1
  DataDNA framing with strict flags/version/length/CRC/exact-buffer checks and explicit u32
  missing/reorder/duplicate accounting. It has no source/session/clock schema and is therefore
  a single-producer UART codec, not the universal driver envelope.
- **`runtime/c/bcir_streampack.h`** — `"BSPK"` magic + version gate + length-prefixed records +
  trailing CRC-32, little-endian, frozen ABI. A framed, integrity-checked binary wire format.
- **Channel runtime metadata** (per modeled hardware channel; distinct from the C direct
  RuntimeChannel hook ABI) — `energy_source ∈ {rapl, hwmon, nvml, none}`,
  `perf_syscall_nr` (the per-ABI `perf_event_open` number: x86_64=298, aarch64=241, …),
  `thermal_zone_types` (`/sys/class/thermal/*/type`).
- **`calibration` + `provenance`** (per channel) — `provenance ∈ {real, modeled, simulated}` +
  a `CalibrationArtifact` (ref + content digest + cal_gen). The measured-vs-modeled fidelity model.
- **The 12-D cost vector** — `compute, memory, fabric, sync, compile, thermal, power, reliability,
  security, accuracy, contention, verification`. Telemetry calibrates the hardware-sensitive dims.
- **The bounded hardware-policy consumer** — `bcir/kbcir/hardware_rl.py` converts validated
  `DataDNA` plus optional register/bandwidth/throttle readings into temporal `TelemetryToken`
  records with an explicit availability mask. The opt-in hosted GNN/Transformer may learn to rank
  a finite feasible plan portfolio from these records. It cannot alter an R-law, and simulated
  records cannot certify live promotion. The CI gate uses generated records only; real register,
  HBM/DRAM bandwidth, energy, and throttle episodes remain driver/provider work.

The distinction between **missing** and **zero** is mandatory for learned consumers. A provider
that returns `None` clears the corresponding token mask bit and encodes zero; it must not produce
an apparently idle reading. Outcomes separately retain `measured` or `simulated` provenance and a
source digest. Promotion additionally requires a measured baseline, strict K_BCIR improvement,
reverified claims/StreamPack/static addresses, and a quiescent generation boundary.

## 1. Layered model of telemetry sources (where each tool sits)

| Layer | Representative tools | Carries | BCIR surface |
|---|---|---|---|
| **L7 In-silicon sensors** | Synopsys SLM (PVT + Path-Margin Monitors), proteanTecs Agents | timing-margin, drift, aging → **RUL** | `reliability` dim; `provenance=real` + calibration digest |
| **L6 Physical bus / monitor ICs** | INA219/INA226 (I²C power/current), LM75/TMP102 (temp); Saleae decodes the bus | volts/amps/°C/W | sources of `power`/`thermal` |
| **L5 OS kernel interfaces** | Linux **hwmon** sysfs, **perf_event_open**, **RAPL** (`/sys/class/powercap`), MSRs; Windows kernel-driver/WMI | temp/power/PMU counters | `energy_source=hwmon/rapl`, `perf_syscall_nr`, `thermal_zone_types` |
| **L4 Vendor accelerator libs** | NVIDIA **NVML/DCGM** (nvidia-smi), AMD **amd-smi/ROCm-SMI**, Intel **PCM/VTune** | GPU/CPU power, clocks, util, VRAM/DRAM BW, NVLink/PCIe BW, ECC, throttle reasons | `energy_source=nvml`; **gaps**: amd_smi, mem-BW, fabric, throttle, reliability providers |
| **L3 Embedded real-time trace** | SEGGER **RTT**/J-Scope, **STM32CubeMonitor**, ARM **CoreSight ITM/SWO/DWT** | live MCU variables, cycle counters, `printf` | the **UART driver** tap; `TelemetryRing`; DWT→`cycles`/`misses` |
| **L2 DC / BMC management** | DMTF **Redfish** (REST/JSON), **IPMI**, **MCTP/PLDM** (SMBus/PCIe), SNMP | node/chassis power/thermal/fan, component sensors | out-of-band export + internal component transport |
| **L1 Software pipeline / export** | **OpenTelemetry** (OTLP), **Prometheus/OpenMetrics** | metric model + transport + time-series | the external export boundary |

## 2. Metric taxonomy → BCIR cost dimensions
| Telemetry class | Source(s) | → cost dim |
|---|---|---|
| Power / energy (W, µJ) | RAPL, NVML/DCGM, hwmon `power*`, Redfish, INA226 | **power** |
| Thermal (°C, thermal-throttle) | hwmon `temp*`, NVML, coretemp/x86_pkg_temp, LM75 | **thermal** |
| Clock / freq (SM/mem/core MHz, APERF/MPERF) | NVML clocks, turbostat | **thermal/power** (DVFS evidence) |
| Utilization (SM%, busy%) | NVML/DCGM, /proc, perf | **compute**, **contention** |
| PMU counters (instr, IPC, cache, branch) | perf_event_open, PAPI, PCM, VTune, DWT | **compute**, **memory** |
| Memory bandwidth (IMC / VRAM BW) | PCM uncore IMC, DCGM DRAM-active | **memory** |
| Interconnect (NVLink / PCIe / UPI bytes) | DCGM, PCM | **fabric**, **sync** |
| Throttle / violation bits (HW slowdown, power-cap, thermal) | NVML ClocksEventReasons, amd-smi, RAPL | **thermal/power/contention** |
| Reliability (ECC, XID, RAS, margin/drift, RUL) | NVML/DCGM ECC, amd-smi RAS, SLM PMM, proteanTecs | **reliability** |

Thin direct coverage: **sync** (inferred from fabric + throttle) and **contention** (inferred from
util saturation + counter-multiplex scaling).

## 3. Abstractions worth copying (the design DNA)
1. **PAPI's vendor-neutral counter namespace + component model** — one symbolic name resolves to
   native events across Intel/AMD/ARM/NVIDIA/ROCm; *components* (perf, rapl, nvml, rocm_smi,
   lm-sensors) plug behind a stable API. **This is exactly BCIR's signal-provider pattern.**
2. **hwmon typed schema** (`<type><n>_<item>`, fixed units m°C/µW/mV/RPM) — one reader, every
   conforming driver; absent files → honest `None` (BCIR already does this).
3. **DCGM stable numeric field-IDs + exporter** — decouple "what is measured" from "how it's
   transported"; version-stable IDs.
4. **Redfish 4-resource split** — `MetricDefinition` (taxonomy + units + **provenance/calibration ref**)
   / `MetricReportDefinition` (cadence + cohort) / `MetricReport` (readings) / `Triggers`
   (thresholds). Provenance lives on the *definition*, not every sample.
5. **OpenTelemetry point types + explicit temporality** — `Gauge` / monotonic `Sum` / `Histogram` /
   `ExponentialHistogram`; declare **delta vs cumulative** and **monotonicity** per channel (these
   break silently if implicit). Compact binary export (OTLP/protobuf) + a text exposition for debug.
6. **MIPI SyS-T** — compact framed trace records + *optional* integrity checksum, explicitly over
   **UART/USB/TCP**. The closest standard to BCIR's StreamPack-over-UART goal; use as the wire-frame
   interop reference. **STP** adds multi-stream channel-tagging + timestamps if sources are multiplexed.
7. **SEGGER RTT pattern** — small RAM ring + out-of-band egress; target cost = one bounded `memcpy`;
   loss handled by overwrite (the host must *detect* loss). BCIR's `TelemetryRing` already is this;
   the UART driver is the "drain" half.
8. **SPICE/PSpice monitoring metaphor** (from the uploaded guide; OCR'd from scanned page images —
   late-1980s edition, predates `.MEASURE`/`.STEP`):
   - **`.PROBE [vars]`** → tap layer + cardinality: bare = capture-all firehose; named = selective
     taps. Typed addressable signal names `V(node)`, `V(a,b)` (differential), `I(device)`, mag/phase/dB.
   - **`.TRAN <print interval> <final> [<no-print> [<step ceiling>]]`** → **separate cadences**:
     record-rate (`print interval`) vs solver/collection-rate (`step ceiling`) vs warm-up gate
     (`no-print interval`). Three independent telemetry knobs.
   - **`.MEASURE`-concept** (realized in this edition via `.TF`/`.FOUR`/`.NOISE`/`.MC YMAX`) →
     derived/aggregate metrics (max/min/avg/RMS/trigger→target) computed at the edge from raw waveforms.
   - **`.DC`/`.AC`/`.MC`** → parametric / what-if sweeps (linear vs log spacing; Monte Carlo over
     DEV/LOT tolerances) for worst-case telemetry exploration.
   - **`.SENS`** → signal prioritization: rank which signals most affect the output/cost (the book
     literally names "drift") → drive sampling budget + alerting toward high-sensitivity signals.
   - **`.OPTIONS`** → governance knobs: `LIMPTS` (retention/cardinality cap), `RELTOL/VNTOL`
     (precision/quantization tolerance), `TNOM=27°C` (**calibration reference condition** — reinforces
     BCIR's calibration+provenance: the condition under which a measurement is valid).

## 4. Gaps to add to BCIR's existing surfaces
- **`energy_source`**: add `amd_smi`/`rocm_smi` (AMD parity with `nvml`) and `redfish` (out-of-band
  BMC; the only OS-independent tier, valuable when in-band RAPL is restricted post-CVE).
- **New runtime signal-providers** for under-covered dims: a **memory-bandwidth** provider (PCM IMC /
  DCGM DRAM-active → `memory`), a **fabric/interconnect** provider (NVLink/PCIe/UPI bytes →
  `fabric`/`sync`), a **throttle/clock-event-reason** field (→ `thermal`/`power`/`contention`), a
  **reliability** provider (ECC/XID/RAS/margin/drift/RUL → `reliability`).
- **Landed taxonomy fields:** stable nonzero built-in signal IDs, exact units,
  `sampling_model`, `metric_kind`, delta/cumulative temporality, monotonicity, and a
  `min_interval_ns` hint now live on `MetricDefinition`; exporters consume those fields
  rather than infer counter behavior from names.
- **Landed before resident drivers (version zero, S3-B):** the generated fixed-width C
  definition table and the BCIR/vendor/device-local ID-range policy; the
  source/session/generation/clock-aware envelope
  ([`TELEMETRY_ENVELOPE_ABI.md`](TELEMETRY_ENVELOPE_ABI.md)); and the concurrent SPSC ring with
  head/tail, per-slot publication, loss and backpressure semantics
  ([`BCIR_LIVE_RING_ABI.md`](BCIR_LIVE_RING_ABI.md)).
- **Correction**: drop **Intel ISS** from the design — it is a motion/ambient sensor-*hub* driver,
  not CPU power/thermal/PMU telemetry. Intel's real telemetry is RAPL + PMU (PCM/perf/VTune).

## 5. Recommended architecture (vendor-neutral, two-truth-safe)
```
  SOURCES (L7..L3) ──► PROVIDERS (PAPI-style components, one behind each energy_source/dim)
        │                     │  typed records, fixed units (hwmon schema), provenance on definition
        ▼                     ▼
  INGEST + VALIDATE  ──► RT3 (sanitize_events + TelemetryIntegrity + parse_shared_ring)
        │  reject-and-count out-of-band / suppression / replay; provenance witness
        ▼
  GRADED SIGNAL ──► theta / cost-weight calibration  ── (NEVER an R-law verdict; two-truth airlock)
        │
        ▼
  EXPORT BOUNDARY ──► BTLM v1 DataDNA frames over a byte sink; OTLP/Prometheus/Redfish shapes
                      for hosted export. StreamPack remains the executable-plan artifact.
```
Internal component transport ≈ MCTP/PLDM tier (below the OS); external export ≈ Redfish/OTLP tier —
mirroring BCIR's internal-channel vs external-boundary distinction (and the G8 airlock shape in
[`CPP_HANDOFF_BOUNDARY.md`](../languages/CPP_HANDOFF_BOUNDARY.md)).

## 6. Suggested build order (each a gated segment)
- **T1** — a vendor-neutral **signal-provider registry** (PAPI-component model): one provider per
  `energy_source`/dim behind a stable typed interface; honest `None` when absent; provenance on the
  definition (Redfish 4-split). Pure Python oracle + a metric-definition schema. Fully testable.
  **BUILT** — `bcir/signal_registry.py` (+ `bcir/tests/test_signal_registry.py`). See
  [`SIGNAL_REGISTRY.md`](SIGNAL_REGISTRY.md). `MetricDefinition` carries a stable `signal_id:u32`,
  exact unit/dim/provenance, sampling model, gauge/counter kind, temporality, monotonicity, and
  minimum-interval hint; `Reading` is one sample; `SignalProvider` is the ABC; and
  `SignalRegistry` supplies the `register()` plugin seam plus
  `snapshot()`/`availability()`. **Wired** (wrapping `bcir/silicon.py`, mapped to a cost dim):
  thermal pressure + die-temp (`thermal`), RAPL energy counter (`power`; watts is T3-derived), CPU
  nominal freq (`compute`), L1/L2/L3 cache capacity (`memory`), PMU capability (`compute`; the actual
  counters stay work-scoped in `silicon.py`). **Honest-unavailable** vocabulary-completing gap
  providers (a real definition, `available()→False`/`read()→None` until a backend lands): GPU power
  (NVML/amd-smi) + BMC power (Redfish) → `power`, memory bandwidth (PCM/DCGM) → `memory`, fabric bytes
  (NVLink/PCIe/UPI) → `fabric`, throttle state → `contention`, reliability (ECC/XID/RUL) →
  `reliability`. `registry_for_channel(ch)` picks the power provider matching `ch.runtime.energy_source`
  (`rapl`→RAPL, `nvml`→GPU, `hwmon`→hwmon-power, `none`→none). Built-ins have unique IDs 1–15;
  ID 0 is local/unassigned and duplicate nonzero IDs are refused. A coherent availability view is
  derived from one registry snapshot rather than racing `available()` against `read()`. Snapshot
  validation refuses mismatched definitions, invalid provenance, non-numeric/non-finite values,
  negative counters, and fractional/out-of-range percentages before export or optimization. Off
  the legality path: a provider returns only a `Reading`/`None`, never a verdict/Diagnostic;
  `theta_pressures()` surfaces the exact-integer 0..100
  signal to feed `theta` without touching `bcir/verify` or the cost-vector DIMS.
- **T2** — the **UART telemetry frame**: a SyS-T-inspired, CRC-sealed DataDNA record stream; a
  C producer drains `TelemetryRing`; the host decoder reuses RT3 (`sanitize_events`/`TelemetryIntegrity`).
  Resync-on-magic; per-frame CRC; sequence continuity plus an opaque producer tick. (Feeds the
  planned UART driver.)
  **BUILT** — frozen frame ABI in [`TELEMETRY_FRAME_ABI.md`](TELEMETRY_FRAME_ABI.md); dual-rail Python
  reference `bcir/telemetry_frame.py` ↔ freestanding C twin `runtime/c/bcir_telemetry_frame.{c,h}`
  (+ `test_telemetry_frame.c`), pinned **byte-identical** by `bcir/tests/test_telemetry_frame.py` and
  the `#telemetry-frame` probe in `tools/c/check_runtime.sh`. Frame `magic="BTLM"` | `version:u16=1` |
  `flags:u16` | `seq:u32` | `timestamp:u64` | `n_records:u16` | records[n] (the ring's shared
  56-byte `<7q>` DataDNA schema/layout, explicitly serialized little-endian) | `crc32:u32`.
  **Resync-on-magic** (join mid-stream / recover
  past corrupt bytes by scanning to the next `BTLM`); **per-frame CRC** (bad candidates are refused
  without poisoning later valid frames; false magic anchors are counted as candidates); **seq** for
  continuity and an opaque producer-local timestamp. The CRC
  is REUSED — C `bcir_crc32`
  (`bcir_runtime.c`) == Python `zlib.crc32` (zlib poly 0xEDB88320). The host decoder `parse_uart_frames`
  delegates to the **RT3 gate** (`sanitize_events`/`TelemetryIntegrity`). Accepted-frame evidence,
  wire-candidate rejection, and u32 gap/reorder/duplicate counts have dedicated frame fields;
  `dropped` remains a record-loss count,
  because a corrupt frame's record count is unknowable. Reserved flags and strict trailing bytes are
  refused on Python and C rails. **Egress-over-UART** is an eventual byte-sink adapter;
  `uart_regs.h` + `cfront_driver_uart.c` are compiler fixtures, not a resident driver.
  Two-truth: the frame carries data (graded L2/L3), never a verdict; off the legality path.
- **T3** — **derived/aggregate metrics + sensitivity** (the `.MEASURE`/`.SENS` analogy): edge-computed
  figures-of-merit + a sensitivity rank that steers the sampling budget toward high-impact signals.
  **BUILT** — `bcir/kbcir/telemetry_metrics.py` (+ `bcir/tests/test_telemetry_metrics.py`). Two
  pure-Python, deterministic, side-effect-free capabilities on the `DataDNA` stream, both strictly on
  the cost/optimization side. **Derived metrics (`.MEASURE`)**: `derive_field_metrics(records, field)`
  → `{count, min, max, avg, rms}` for one field over a batch (exact integer min/max/count; `avg` =
  round-HALF-UP integer mean `(Σx + n//2)//n`, float-free; `rms` = `round(sqrt(Σx²/n))`, the one float,
  reported for inspection only — never fed to the optimizer); `derive_all` rolls it up over the 0..100
  pressures + the `cycles`/`bytes` counters; an empty batch → a well-defined all-`None` result (no
  crash). `measure_trig_targ(series, *, trig, targ, rising=True)` is the SPICE `.MEASURE TRIG…TARG`
  span: the index distance from the first TRIG crossing to the first TARG crossing **at or after** it
  (`>=` rising / `<=` falling), `None` if either never crosses. Metrics run over **RT3-sanitized**
  records (the caller sanitizes via `sanitize_events`, as `calibrate.py` does; the metrics compute
  honestly and do not silently re-drop). **Sensitivity (`.SENS`)**: `signal_sensitivity(module, h,
  theta, *, signals=None, delta=10, policy=None)` is a **finite-difference over the existing
  optimizer** — for each T1-registry signal whose `cost_dim` maps to a perturbable `Theta` pressure
  (`thermal→thermal`, `power→power`, `memory→mem_pressure`, `contention→contention`), it builds a
  perturbed Theta (pressure +`delta`, clamped 0..100, via `dataclasses.replace`), re-runs
  `realize.optimize`, and records `Δscore = score(perturbed) − score(baseline)`; signals rank by
  `|Δscore|` desc (tie-break by name). On a tile-heavy `matmul_tiled` the **thermal** signal ranks top
  (a +10 bump past the `>=60` wide-SIMD thermal-coupling threshold moves the plan score), while a dim
  the workload does not exercise ranks lower. `sampling_budget(ranked, total, floor=1)` apportions a
  fixed budget proportional to `|Δscore|` (integer largest-remainder, sums to exactly `total`) with a
  documented floor so a zero-sensitivity signal still gets a minimum sample — the budget-steering
  payoff. **Two-truth**: it perturbs COST/Theta, emits no Diagnostic, never reads/alters the legality
  path — the module still `verify()`s clean before and after a sensitivity run; the cost model is
  reused, not reimplemented.
- **T4** — **export adapters**: OTLP/Prometheus text exposition (data-center) + the
  out-of-band Redfish read.
  **BUILT** — `bcir/telemetry_export.py` (+ `bcir/tests/test_telemetry_export.py`). The external
  export boundary: read-only egress of the T1 registry's readings + T3's derived metrics in the two
  industry-standard shapes plus an out-of-band read, pure-Python/stdlib-only (`json`, `re`).
  **Prometheus text exposition shape (PULL)**: `to_prometheus(reg_or_snapshot, *, channel, derived, sensitivity,
  witness)` / `scrape()` emit `# HELP`/`# TYPE`/`bcir_<name>{channel,cost_dim,provenance,unit} <value>`
  lines. Gauge/counter type, temporality, and monotonicity come from the T1 definition—never a
  metric-name/unit heuristic. An unavailable signal emits NO value line but DOES emit
  `bcir_signal_up{...} 0` (the
  honest real/unavailable split, downstream-observable); names are sanitized to the Prometheus charset
  `[a-zA-Z_:][a-zA-Z0-9_:]*`; output is deterministic. **OTLP data model (PUSH)**: a frozen `OtlpMetric`
  (name/unit/kind∈{gauge,sum}/temporality∈{unspecified,delta,cumulative}/monotonic/points/resource) + `to_otlp(...)` →
  the OTLP-JSON `resourceMetrics`/`scopeMetrics` structure + `otlp_to_json(...)`/`export_push(...)` → the
  JSON bytes a protobuf exporter would POST. Temporality + monotonicity are declared EXPLICITLY per metric
  (counters = sum+cumulative+monotonic; gauges = gauge+unspecified+non-monotonic — the research's "these
  break silently if implicit"); the channel identity is the OTLP `Resource`. **Redfish (out-of-band PULL)**:
  `to_redfish_metric_report(...)` → a `MetricReport` (each `MetricValues[]` with `MetricId`/`MetricValue`
  (string)/`Timestamp` + an `Oem.BCIR` provenance/cost_dim), `metric_definitions(reg)` → the
  `MetricDefinition` resources (units + provenance + cost_dim + sampling_model live HERE, the 4-split:
  MetricDefinition[T1] / MetricReportDefinition / MetricReport / Triggers; the OEM block also
  exports signal ID, kind, temporality, monotonicity, and minimum interval), and
  `parse_redfish_metric_report(json)` → the out-of-band READ that parses a BMC's `MetricReport` back into
  BCIR `Reading`s (tolerant of missing/extra/foreign fields). The witness (`TelemetryIntegrity`) exports
  record accepted/rejected/dropped/blind and frame rejected/missing/reordered/duplicated/order signals,
  so suppression and transport continuity remain separately observable downstream. **Honest
  depth**: no live OTLP collector / Prometheus server / BMC here — these produce/parse the exposition
  bytes+JSON, which IS the testable contract; the HTTP `/metrics` handler + OTLP gRPC/HTTP POST + protobuf
  + Redfish REST client are a thin documented adapter, NOT built (no protobuf/requests dependency).
  **Two-truth**: export is read-only egress of the graded L2/L3 signal — it emits no `Diagnostic`, touches
  neither `bcir/verify` nor the cost DIMS, and is never an R-law verdict.

**Pipeline status: the T1–T4 data contracts are built; operational transports are not.** T1 is
the signal-provider registry, T2 is a UART-suitable frame **codec** (not UART egress), T3 derives
metrics and sensitivity, and T4 serializes Prometheus text, OTLP-JSON, and Redfish-shaped
data. There is no channel-backed UART sender, HTTP/Prometheus host, OTLP gRPC/HTTP client,
Redfish/BMC client, or live provider transport. The implemented pieces are pure Python (T2 also
has a C twin) and remain strictly on the *cost/optimization* side of the two-truth quarantine.

Everything above is the *cost/optimization* side. The legality verdict (R1–R25) never reads telemetry.

The same envelopes also feed a security consumer, the **telemetry sentinel** (SNT-0–SNT-7,
proposed 2026-12-23). It adds SMI count, SMI time cost, RAPL, BMC thermal and uncore-traffic
providers to the registry, baselines them only on measured clean boots, and wakes a small frozen
model only when a fixed-cost gate sees drift. It stays on the same side of the airlock: its output
is advice to a policy, never a legality verdict ([`BCIR_PLATFORM_VM_AND_SENTINEL_ROADMAP.md`](BCIR_PLATFORM_VM_AND_SENTINEL_ROADMAP.md) §4).

## 7. Driver/kernel integration gate

The implemented contracts are deliberately separated by purpose:

| Plane | Landed contract | Driver-readiness boundary |
|---|---|---|
| Executable plan | StreamPack BSPK v1–v3 | Immutable plan artifact; not telemetry or IPC |
| Direct execution | RuntimeChannel v1 hook table | Loopback proven; real device lifecycle absent |
| Metric taxonomy | Python `MetricDefinition` IDs/units/semantics; the generated v0 C table and ID ranges | Revise the v0 row from UART/virtio evidence |
| UART record batch | BTLM v1 | Single producer/session only; preserve frozen bytes |
| Shared snapshot | ring v1 header + `<7q>` slots | Quiescent reads only; not a live concurrent queue |
| Driver telemetry | TelemetryEnvelopeV0 + the host intake; the live SPSC ring v0 | Version zero: revised from UART and virtio-blk traces before any freeze |
| Hosted export | Prometheus text, OTLP JSON shape, Redfish JSON shape | No HTTP/gRPC/protobuf/BMC transport |

Before the UART package may enter D2, land and differentially test (all four landed at
version zero in S3-B, with Python/C parity):

1. a version-zero driver telemetry envelope with fixed-width source, session, generation,
   clock-ID/unit, record-kind/schema/size, stable signal ID, sequence, and producer loss fields;
2. a version-zero SPSC shared ring with explicit head/tail, full/drop/overwrite policy,
   acquire/release publication, per-slot sequence or generation, and no cross-boundary pointers;
3. restart, stale-generation, sequence-wrap, saturation, producer/consumer death, and concurrent
   overwrite tests; and
4. generated Python/C registry parity plus unknown-required-signal refusal.

Do not retrofit these meanings into BTLM/ring v1 reserved bytes. Trace the direct UART and
virtio-blk lifecycles first, revise version-zero structures from evidence, and freeze the common
driver UAPI only after both MMIO/event and queue/DMA classes agree.

## Sources
NVML/DCGM <https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/feature-overview.html>;
ROCm/amd-smi <https://rocm.blogs.amd.com/software-tools-optimization/amd-smi-overview/README.html>;
RAPL <https://web.eece.maine.edu/~vweaver/projects/rapl/>;
perf_event_open <https://www.man7.org/linux/man-pages/man2/perf_event_open.2.html>;
PAPI <https://icl.utk.edu/papi/>; hwmon <https://docs.kernel.org/hwmon/sysfs-interface.html>;
lm-sensors <https://github.com/lm-sensors/lm-sensors>;
LibreHardwareMonitor <https://github.com/LibreHardwareMonitor/LibreHardwareMonitor>;
Synopsys SLM <https://www.synopsys.com/solutions/silicon-lifecycle-management.html>;
proteanTecs <https://www.proteantecs.com/technology>;
Redfish Telemetry <https://www.dmtf.org/sites/default/files/standards/documents/DSP2051_1.0.1.pdf>;
PLDM/MCTP <https://www.dmtf.org/standards/pmci>;
OpenTelemetry metrics <https://opentelemetry.io/docs/specs/otel/metrics/data-model/>;
SEGGER RTT <https://www.segger.com/products/debug-probes/j-link/technology/about-real-time-transfer/>;
STM32CubeMonitor <https://wiki.st.com/stm32mcu/wiki/STM32CubeMonitor:How_to_extract_address_from_ELF_files>;
CoreSight ITM/SWO <https://pyocd.io/docs/swo_swv.html>;
MIPI SyS-T <https://www.mipi.org/specifications/sys-t>; CBOR (RFC 8949) <https://www.rfc-editor.org/info/rfc8949/>.

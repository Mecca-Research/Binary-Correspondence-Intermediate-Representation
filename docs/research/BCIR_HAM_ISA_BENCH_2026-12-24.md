# BCIR HAM ISA bench: AVX-512 and fallback paths per memory tier (2026-12-24)

Measured on a shared cloud Xeon vCPU host on 2026-12-24 for BCIR's Hierarchical Access Memory (HAM) work
([`BCIR_HAM_MEMORY_FABRIC.md`](../kernel/BCIR_HAM_MEMORY_FABRIC.md), gate HMF-D0) and the key-value cache layout track (K5). Every number here is **measured (M)** on this host unless marked **E** (estimate).
Values are the median over three full passes of each pass's median of 5 samples; `[a-b]` is the range of the
pass medians. All tables, including rows not quoted here, are in [`SUMMARY_TABLES.md`](measurements/2026-12-24/ham-isa-bench/SUMMARY_TABLES.md); raw rows are in
`measurements/2026-12-24/ham-isa-bench/logs/`. The bench is [`tools/silicon/ham_isa_bench/`](../../tools/silicon/ham_isa_bench/README.md).

## Bottom line for HAM

1. **Tier capacity depends on the access pattern, so HAM needs two capacities per tier, not one.** Streaming
   reads see L1 to 48 KiB, L2 to about 1.5 MiB, a 25 GB/s "L3" plateau to about 64 MiB, then RAM. Dependent
   random loads see L3 only to about 4 MiB: at 8 MiB they already cost 118 ns, close to RAM's 140 ns. The
   260 MiB L3 that the CPU reports is shared with other tenants and is not a usable capacity.
2. **512-bit vectors pay off where the data sits in L1 or L2, and when streaming from RAM; in the L3 band every
   ISA from SSE4.2 up runs at the same ~25 GB/s.** One-core read: L1 192 vs 121 GB/s (zmm vs AVX2), L2 106 vs 84,
   L3 25 vs 25, RAM 13.9 vs 10.5-13.0. Writes are ISA-blind from L2 outward (~40 GB/s L2, ~6 GB/s RAM).
3. **No AVX-512 frequency penalty showed up on this Emerald Rapids vCPU.** The clock after 200 ms of 512-bit FMA
   is the same as idle (about 2.8 GHz), 4-core 512-bit FMA scales 3.7x, and core 0 keeps 58 of 64 FLOP/cycle
   while the other three cores also run 512-bit FMA. The only cost is a warm-up: the first ~70 µs of 512-bit
   work after an idle gap run ~27-30% slower. 256-bit and narrower code shows none.
4. **256-bit EVEX (AVX-512VL on ymm) buys nothing over AVX2 here** in bandwidth, FMA rate or GEMM tiles, except
   cheap masked tails. HAM's ladder can be four levels: zmm, AVX2+FMA, SSE4.2, scalar.
5. **Dispatch once, never per call through CPUID.** A function pointer set at start-up costs the same as a direct
   call (within 1-3 ns on 64-float calls); `__builtin_cpu_supports` per call is also free; a raw `cpuid` per call
   costs **6.5-7.8 µs** because it exits to the hypervisor.
6. **Movement rules:** use regular stores for data that will be read again or rows under ~2 KiB; use
   non-temporal stores only for streams larger than the L3 plateau (RAM write 15 GB/s with NT vs 5-6 without).
   Hardware prefetch already covers sequential streams; software prefetch only pays for random blocks of
   1-16 KiB (AVX2 8.1 → 11.0 GB/s at 4 KiB blocks from RAM) and for scalar code. `prefetchnta` hurts everywhere.
   2 MiB pages cut RAM latency from 241 to 149 ns and double random-access throughput.
7. **For the KV cache (K5):** from RAM, reading one head's 64 B slices out of a token-major cache runs at 5.8 GB/s
   against 14.1 GB/s for a head-major cache. 1 KiB per-head blocks (one AMX tile) recover 9.2 GB/s, and 16 KiB
   blocks 11.6 GB/s. AMX tile loads from 16 x 64 B packed blocks run 1.4-3x faster than from token-major rows at
   every tier. The first load-then-multiply AMX loop did not overlap loads with multiplies at all, so K5's kernel
   needs more tiles in flight than a two-tile double buffer.

## The host

| Item | Value |
|---|---|
| CPU | Intel Xeon, family 6 model 207 (Emerald Rapids), "@ 2.10GHz", 4 vCPUs, 1 thread per core, KVM, 1 NUMA node |
| ISA (CPUID + XCR0) | SSE4.2, AVX2, FMA, AVX-512 F/DQ/BW/VL/CD/IFMA/VBMI/VBMI2/VNNI/BITALG/VPOPCNTDQ/BF16/FP16, AMX BF16/INT8; XCR0 0x600e7 (ymm, zmm, opmask and AMX state enabled); AMX permission granted by `arch_prctl` |
| Caches (sysfs) | L1d 48 KiB 12-way, L1i 32 KiB, L2 2 MiB 16-way per core, L3 260 MiB 20-way shared |
| Clock | 2.77 GHz [2.58-2.81] from a dependent imul chain; TSC 2.1 GHz |
| RAM, disk | 15 GiB, no swap; virtio block device (`vda`) |
| Not available | hardware PMU (no `arch_perfmon`), cpufreq, RAPL; transparent huge pages are `madvise` only |

This is a different machine from the 2026-12-14 host of the AMX port study (model 173, Granite Rapids, L3 reported as
504 MiB), and the next day's session landed on yet another Xeon (2.3 GHz TSC, L3 reported as 504 MiB). The host changes
between sessions, so every result here belongs to this fingerprint only.

**Load and noise.** This VM ran nothing else: load average was 0.0 before the first run and the bench was the
only busy process (steal 0.0-0.3%). But the
physical cores are shared: a 512-bit FMA probe taken at every group boundary ranged 100-173 GFLOP/s (median
~160) with no change in clock, and AMX throughput flipped between about 1.1 and 2.2-2.8 TFLOP/s per core from run
to run. The likely reading is another tenant using the same physical core's execution units. Compute-bound rows (L1,
FMA, GEMM, AMX) carry that noise; memory-bound rows from L2 outward were stable within ~10%. Clean numbers for
compute-bound kernels would need a dedicated host.

## Tier envelope (one core unless noted)

| Tier | Streaming capacity | Random capacity | zmm read GB/s | AVX2 read | SSE4.2 read | scalar read | write (any vector ISA) | load latency |
|---|---|---|---:|---:|---:|---:|---:|---:|
| L1d | 48 KiB | 48 KiB | 192 [161-199] | 121 [104-133] | 60 | 17.6 | 89-106 | 1.8 ns (5 cycles) |
| L2 | ~1.5 MiB of 2 MiB | 1 MiB | 106 | 84 | 51 | 19.5 | 40-42 | 5.9 ns (16 cycles) |
| L3 band | 3-64 MiB | 2-4 MiB only | 25 | 25 | 25 | 17.6 | 21-22 | 37 ns |
| RAM | above 64 MiB | above ~6 MiB | 13.9 | 10.5-13.0 | 9.2 | 5.7 | 5.7-6.0 (15 with NT stores) | 140-149 ns (2 MiB pages), 241 ns (4 KiB pages) at 1 GiB |
| RAM, 4 cores | | | 50-53 aggregate | 37-40 | 28-31 | 21 | 19 (55-59 NT) | |
| virtio disk | 256 GiB | | 2.6 GB/s at 8 MiB blocks, 1.7 at 1 MiB, 0.7 at 64 KiB | | | | 1.5 GB/s | 66 µs per 4 KiB read at queue depth 1; 41k reads/s at depth 4 |

Other kernels follow the same shape (`SUMMARY_TABLES.md`): dot at L1/L2/RAM is 211/107/14.0 GB/s with zmm and
145/83/12.1 with AVX2; triad 328/82/11.0 vs 189/87/10.9; copy 253/62/9.2 vs 187/69/8.9, with glibc `memcpy`
reaching 13.6 GB/s from RAM because it switches to non-temporal stores for large copies. Gathers do not beat
scalar loads by much: 3.0 vs 2.4 G elements/s in L1, 0.16 vs 0.12 from RAM (all ISAs ~0.39 in the L3 band).

**Memory-level parallelism** (independent pointer chains at 1 GiB, 2 MiB pages): one chain 145 ns per load,
8 chains 19 ns, 16 chains 11.5 ns, 32 chains 7.3 ns, so about 20 misses can be in flight. With 4 KiB pages it stops
at ~15 ns from 16 chains on, because page walks become the limit. **E:** HAM prefetch budgets should assume
16-24 outstanding lines per core, and 2 MiB pages for anything beyond the L3 band.

## The ISA ladder

| ISA level | FMA peak, 1 core | 4 cores | GEMM micro-tile (L1, K=128) | B panel in L2 (K=1024) | small-call tail (n=1..64), scalar remainder → masked |
|---|---:|---:|---:|---:|---|
| AVX-512, zmm | 121 GFLOP/s [117-131] (155-166 in quiet moments) | 443 | 130 (8x48 tile) | 121 | 11.2 → 6.6 ns |
| AVX-512VL, ymm (EVEX) | 77 | 251 | 73 (8x24) | 76 | 8.1 → 7.7 ns |
| AVX2 + FMA | 86 | 260 | 79 (6x16) | 79 | 6.3 → 7.1 ns (maskload) |
| SSE4.2 (no FMA) | 21 | 72 | 16 (6x8) | 16 | 9.4 |
| x86-64 baseline scalar | 5.0 | 16 | 5.3 | 5.1 | 15 |

- **Clock and licences.** Clock after 200 ms of each ISA's FMA loop: 2.72-2.79 GHz for all five, against
  2.61-2.77 idle. Core 0's 512-bit FMA kept 58.3 FLOP/cycle with three neighbours running 512-bit FMA. An
  in-loop clock probe read 2.35-2.6 GHz under 512-bit load, but its imul chain shares ports with the FMAs, so this report does
  not rely on it.
- **Warm-up.** After 20 ms idle, the first 10 chunks (~10 µs) of 512-bit FMA took 1.31x the final chunk time and
  chunks to ~70 µs took 1.27x; from 100 chunks on it was at speed. EVEX ymm 1.06x, AVX2 1.00x.
- **Masked tails.** For zmm, a masked tail halves the cost of short calls (11.2 → 6.6 ns); for AVX2 the
  `vmaskmov` tail is no better than a scalar remainder.
- **Dispatch** (ns per call, reads of 64 / 1024 / 16384 floats): direct 14.6 / 29 / 562, function pointer set once
  12.4 / 25 / 524, `__builtin_cpu_supports` each call 13.1 / 20 / 566, raw `cpuid` each call 7,738 / 6,483 /
  7,501. GCC `target_clones` (ifunc) matched a direct call to the same body.

## Data movement

| Case | Result (1 core) |
|---|---|
| Non-temporal stores | flat 14-15 GB/s at every size: 7x slower than regular stores in L1, 2.7x faster from RAM |
| Non-temporal copy | 13.9 GB/s from RAM vs 9.2 regular; 28-30 GB/s in L2 vs 62 regular |
| `rep movsb` / `rep stosb` | match the best vector loop in L1-L3; 10.2 / 7.5 GB/s from RAM (glibc `memcpy`/`memset` 13.6 / 8.1) |
| Software prefetch, sequential stream from RAM | none 13.4 GB/s (zmm); distances 64 B-1 KiB lower it to 10.9-11.8; 2-8 KiB recover 13.1-13.5. Scalar gains: 5.7 → 10.6 at 8 KiB |
| `prefetchnta` | 4.7-9.3 GB/s at every distance: never use it for data you read |
| Random 4 KiB blocks from RAM, prefetching the next block | zmm 11.0 → 12.0, AVX2 8.1 → 11.0, SSE 6.9 → 9.7, scalar 4.7 → 8.4 GB/s |
| Random 1 KiB blocks from RAM | zmm 9.6 → 8.7 (prefetch hurts), AVX2 6.7 → 7.8 |
| Strided line touches from RAM | one vector per 64 B line 11.5-14 GB/s of lines; any stride of 128 B or more falls to 5.7-8 GB/s (the adjacent-line prefetcher stops helping) |

## KV-cache access patterns (for K5)

One head out of H = 8, cache sizes 1 MiB to 512 MiB, GB/s of that head's data (zmm / AVX2):

| Layout | 16 MiB cache | 128 MiB | 512 MiB |
|---|---:|---:|---:|
| head-major, one head contiguous | 58.7 / 67.2 * | 25.4 / 26.0 | 14.1 / 10.8 |
| token-major, 64 B per head per token (D=32 BF16) | 9.4 / 9.2 | 8.4 / 9.6 | 5.8 / 5.6 |
| 128 B per head per token (D=64 BF16) | 19.0 / 17.9 | 17.9 / 20.8 | 8.5 / 7.1 |
| 1 KiB blocks per head (one AMX tile: 16 tokens x 64 B) | 23.3 / 19.6 | 18.9 / 23.5 | 9.2 / 6.6 |
| 16 KiB blocks per head | 28.0 / 26.3 | 25.1 / 26.2 | 11.6 / 8.4 |
| all heads in one pass | 24.8 / 24.4 | 14.6 / 11.9 | 13.9 / 10.5 |

\* A single head of a 16 MiB cache is 2 MiB, so repeated reads of the same head partly stay in L2. In a real
decode step every head is read once, which is the "all heads" row.

**Appending one token row** at the end of a 512 MiB cache (ns per token, zmm): 256 B 41 ns with regular stores
vs 232 with NT; 1 KiB 178 vs 250; 2 KiB 392 vs 298; 4 KiB 970 vs 417. Reading the row straight back after an NT
append costs 470-1,260 ns, because the line has already left the cache. **Rule:** append rows under ~2 KiB with
regular stores; NT only for larger rows that nothing reads soon.

**AMX tile loads** (`tileloadd`, 16 rows x 64 B, one head of D=32 BF16), GB/s, typical pass:

| Cache, heads | packed 16 x 64 B blocks | token-major rows (stride H x 64 B) | packed with software prefetch 4 tiles ahead |
|---|---:|---:|---:|
| 1 MiB, H=8 | 64.9 | 44.8 | 55.7 |
| 16 MiB, H=8 | 21.1 | 9.9 | 19.7 |
| 128 MiB, H=8 | 19.9 | 6.6 | 20.6 |
| 512 MiB, H=1 (whole stream) | 9.6 | | 11.5 |
| 512 MiB, H=8 | 11.1 [6.4-15.1] | 4.7 | 12.6 |

A packed layout wins at every tier, by 1.4x in L2 and 2-3x beyond it. From RAM, tile loads alone (9.6 GB/s)
run slower than zmm loads (13.9), and a software prefetch of the next tiles helps there (9.6 → 11.5) but hurts in
L2. The BF16 multiply ceiling in the bench loop was about 33 GB/s of tiles (~1.1 TFLOP/s; 2x that in quieter runs). Load
plus multiply ran slower than either alone (512 MiB, H=8: 8.2 GB/s against 11.1 for loads alone), so the loop did
not overlap at all. K5's kernel should keep more than two A tiles in flight and measure the overlap share itself.

## Multi-core

Aggregate GB/s, each thread with its own region (per-thread size), 1 / 2 / 4 cores, zmm: read L1 236 / 298 / 422,
L2 105 / 214 / 385, 8 MiB 24 / 51 / 92, 256 MiB 13.3 / 27.9 / 50.2; write 256 MiB 4.9 / 11.4 / 19.5; NT write
256 MiB 15.7 / 31.4 / 54.8. From RAM, zmm reads with 4 cores (50 GB/s) beat AVX2 (37-40) and SSE4.2 (28-31), so the
512-bit advantage holds when the memory channels are shared. One core alone reaches about a quarter of the
machine's RAM read rate, so a HAM stream that must hit full bandwidth needs all four cores.

## HAM recommendations

**Dispatch**
1. Detect once at start-up from CPUID leaf 7 **and** XCR0 (bits 1-2 for ymm, 5-7 for zmm/opmask, 17-18 for AMX,
   plus `arch_prctl(ARCH_REQ_XCOMP_PERM)` for AMX), fill one table of function pointers, and never call `cpuid` in
   a hot path. BCIR's `bcir_tensor.c` already selects at run time with `__builtin_cpu_supports`, which also checks that
   the OS saves the vector state. It checks only `avx512f`, which fits its AVX-512F-only kernels; any kernel that
   uses VL, BW or DQ instructions (or is built for x86-64-v4) needs those bits checked as well.
2. Four levels are enough: zmm (x86-64-v4), AVX2+FMA (v3), SSE4.2 (v2), scalar (v1). A 256-bit EVEX level adds a
   build target without a measured gain here; keep it only if a kernel needs 32 ymm registers or opmasks.
3. Choose per tier, not per machine: zmm for L1/L2-resident compute and for RAM streams; any level from SSE4.2 up
   for L3-band streams; regular stores for writes up to the L3 band. A kernel that runs under ~100 µs after an
   idle gap gets AVX2, because zmm's warm-up eats its gain.
4. Use masked tails with zmm (half the short-call cost), a scalar remainder with AVX2/SSE.

**Tier rules (HardwareEnvelope inputs)**
1. Record two capacities per tier, streaming and random, plus bandwidth per ISA level and latency, from a
   probe run on the host at hand. This host's values are in [`host-envelope.json`](measurements/2026-12-24/ham-isa-bench/host-envelope.json); they are evidence from one
   timing-only run on a shared vCPU, not attested link capabilities.
2. Place random-access structures (hash tables, page tables, index nodes) against the random capacity (L2 1 MiB,
   L3 ~4 MiB here) and streamed blocks against the streaming capacity (L2 ~1.5 MiB, L3 band ~64 MiB).
3. Prefetch: rely on hardware for sequential streams; issue software prefetch one block ahead for random blocks
   of 1-16 KiB; budget about 16-24 outstanding lines per core; never `prefetchnta` for data that will be read.
4. Use 2 MiB pages for every buffer beyond L3 (on this guest that takes `madvise(MADV_HUGEPAGE)`).
5. NT stores only for write-once streams above the L3 band, or rows of 2 KiB and up that nothing reads soon.
6. Size every RAM-bound phase for all cores: one core gets about a quarter of the RAM bandwidth.

**Other platforms (E, to confirm with the same bench).** On the 2-core Haswell (AVX2 only, no AVX-512, no AMX)
the ladder starts at AVX2, so the L1/L2 zmm gains here (1.3-1.6x) simply don't exist, and the tier probe matters
more than the ISA choice. On Codex's AMD EPYC, Zen 4 runs AVX-512 as two 256-bit halves and Zen 5 at full width,
and it has no AMX, so the zmm-vs-AVX2 choice and the tile layout must be re-measured there rather than carried
over. The bench builds on any x86-64 Linux with GCC and skips ISA levels the host lacks.

## Systems engineering approach

The method behind this folder, so it can be repeated on every host:

1. **Fingerprint first.** Every run starts with CPUID, XCR0, sysfs caches, the clock from a dependent chain, and the
   load on the machine. Results belong to that fingerprint; the cloud host changes between sessions.
2. **Measure each tier with every ISA level, and with more than one access pattern.** Streaming, writes, copies,
   random chases, chains in parallel, strides, gathers and random blocks each find a different edge. The random
   L3 edge at ~4 MiB here would be invisible to a streaming test.
3. **Repeat and report spread.** Three full passes, five samples each, medians and ranges. On shared cloud cores,
   a probe at every group boundary tells you whether a run was contended.
4. **Prefer ratios to absolutes when the host is noisy.** Packed vs token-major, zmm vs AVX2, NT vs regular stores
   were stable across passes even when absolute compute rates moved by 30%.
5. **Check each kernel's code, and distrust surprising numbers.** Four bugs were found and fixed this way during the
   run (listed under Method); the superseded rows are kept in `logs/`.
6. **Keep learned or tuned choices advisory.** These measurements feed a cost model and HAM's planner; the
   planner's legality and replay checks stay exact, as BCIR's HAM design already requires.

**Xeon AVX-512 and memory specifics found here:** 2 x 512-bit FMA ports (about 58-60 FLOP/cycle reached, of 64);
two 64 B loads per cycle in L1 (~69 B/cycle reached with zmm); single-core L3 bandwidth stuck near 25 GB/s
whatever the ISA, a known trait of this mesh design; about 20 misses in flight per core; no AVX-512 licence
downclock visible on this part, only a ~70 µs warm-up; CPUID traps to the hypervisor; and AMX tile loads that
prefer packed 16 x 64 B blocks and need software prefetch from RAM.

## Method, files and rerunning

- [`tools/silicon/ham_isa_bench/`](../../tools/silicon/ham_isa_bench/README.md): `kern_tmpl.h` holds every kernel once;
  `kern_{scalar,sse42,avx2,avx512y,avx512z}.c` instantiate it, each built with its own `-march` (v1, v2, v3, v4 at 256-bit,
  v4 at 512-bit) and no auto-vectorization, so each ISA level is exactly what it says. `kern_amx.c` holds the AMX tile
  kernels. `main.c` dispatches at run time (baseline x86-64), pins to core 0 (or cores 0-3), and prints CSV. `build.sh`
  builds it; `summarize.py` makes the tables. The bench is a standalone measurement tool, not a runtime source, so it is
  not in `runtime/manifest.json`.
- [`measurements/2026-12-24/ham-isa-bench/`](measurements/2026-12-24/ham-isa-bench/SUMMARY_TABLES.md): `logs/run2_all.csv`, `run3_all.csv`, `run4_all.csv` are the three full passes;
  `logs/v2_lat_*`, `v2_kv_*`, `v2_mt_*` are three reruns of the latency, KV and multi-core groups after the fixes below;
  `logs/disk_run.csv` is the disk test. `SUMMARY_TABLES.md` merges them; `summary.json` holds every row's median and range;
  `host-envelope.json` is the tier envelope above as data.
- Superseded: `logs/run1_all.csv` is a first pass before four fixes, kept for the record. (1) Its gather test reused
  4,096 indices, so its RAM rows measured L2. (2) Its pointer chase restarted each call, so sizes over 12 MiB only
  touched 12 MiB. (3) Its KV chunk reader divided per line, which capped it at ~17 GB/s. (4) Its multi-core rows for
  small buffers timed the thread barrier. Its AMX loop also lacked double buffering. The latency, KV and
  multi-core tables above come from the reruns.
- Limits: no hardware counters, so every conclusion rests on timing; cache-miss rates are inferred from bandwidth
  and latency curves. The disk is a virtio device, not a local NVMe drive. This is evidence from one shared vCPU, not an
  attested `HardwareEnvelope`; HMF-D0's probe-may-veto rule still applies.

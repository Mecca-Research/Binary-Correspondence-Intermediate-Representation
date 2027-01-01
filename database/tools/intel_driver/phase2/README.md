# Intel CPU driver, Phase 2

This opt-in hosted profile separates a CPU's legal instructions from the
choice of a measured execution plan. It has no default effect on decoder
math, stored model formats, admission rules or portable builds. It ships
with no corpus or timing coefficients. Use the scripts and data in the
[Modular AI study](https://github.com/Mecca-Research/Modular-AI/tree/main/BCIR%20Model%20Training/Unicode%20Language%20Processing/bcir-intel-phase2)
to reproduce the measurements.

## What to consult before selecting a path

[The register](history.py) maps an operation to BCIR merge SHAs, public
PRs, companion Modular AI studies and constraints. For example

```python
from database.tools.intel_driver.phase2.history import references

for study in references("projection"):
    print(study.pr, study.contract, study.sources)
```

| Work | Evidence used | Consequence |
| --- | --- | --- |
| [#845](https://github.com/Mecca-Research/Binary-Correspondence-Intermediate-Representation/pull/845), [#849](https://github.com/Mecca-Research/Binary-Correspondence-Intermediate-Representation/pull/849) | Haswell-EP 6 × 16 FP32, fixed reduction order, isolated memory correction | Keep the existing packed layout and distinguish isolated RSS, throughput, and verbatim recall. |
| [#860](https://github.com/Mecca-Research/Binary-Correspondence-Intermediate-Representation/pull/860), [#863](https://github.com/Mecca-Research/Binary-Correspondence-Intermediate-Representation/pull/863) | Tier-dependent bandwidth and latency, KERN_8..12 KV layouts | Measure dependent, gathered and streaming access separately. Only compare layouts at equivalent logical work. |
| [#872](https://github.com/Mecca-Research/Binary-Correspondence-Intermediate-Representation/pull/872), [#883](https://github.com/Mecca-Research/Binary-Correspondence-Intermediate-Representation/pull/883), [#886](https://github.com/Mecca-Research/Binary-Correspondence-Intermediate-Representation/pull/886) | KERN_13..20, AVX2 attention, packed projections and decode | Require projection parity, then compare a complete loss, gradient and update trajectory. Keep historical kernel IDs. |
| [#877](https://github.com/Mecca-Research/Binary-Correspondence-Intermediate-Representation/pull/877) | Hybrid pilot, optimizer groups, six StreamPack record kinds | Run on the pinned pilot separately. Main's dense trainer still chooses its own supported records. |
| #848, #857, #861, #868, #880 | Memory ablations, retrieval controls and size ladder | Separate verified readout, update retention, wedge initialization and scale effects. Keep the three-seed evidence. |
| #902, #903 | Frozen readers, placement and Q15 evidence service | Use the same live lookups and release contract before changing physical work. |

## Execution

* [Evidence](evidence.py) has the same signature as Phase 1. Use it only
  with the default protected offline hybrid reader, its immutable capture
  and trusted parse and prediction callbacks. Resolve admission for one
  batch of identical terms. Validate changing codes and times, recheck
  the live head and visibility, and fetch the union of ranked rows.
  The [DER frame](frame.py) uses the generic encoder on the first
  request in **each** pass. It re-encodes receipts, query bytes, the
  standalone input digest, matches and outer length. It checks the
  first reconstruction byte for byte. A second pass after prediction
  must agree before release. There is no persisted authorization cache.
* [Tuning](tuning.py) builds the optional manifest units into a trusted
  private directory. Call `Scope.current` outside the hot loop. A choice
  keys on CPU signature and flags, process affinity, reported L2 groups,
  quota, cache sizes, compiler, binaries, shape, operation and workers.
  Re-probe at the next session or placement change. If scope is absent
  or changes, use the existing portable implementation. Test eligible
  tiers using independent development outputs. The race requires exact
  results before and during measurement, at least 75% paired wins and
  more than 3% median improvement. Timing noise keeps the fallback.
  Repeating a verification run outside the timer can warm input data.
* [C projection API](../../../../runtime/c/bcir_intel_projection.h)
  consumes KERN_20 packed B, for one reduction block up to 448 terms.
  Use `Projection.bind` for checked Python buffers. The scalar oracle
  uses ordered `fmaf`. AVX2 keeps 12 accumulators, AVX-512 keeps 16 or
  24. A final partial row tile or odd 16-column strip can revisit a
  previous tile inside the worker. Only independent output row ranges
  may run concurrently. Very small shapes and ragged columns use the
  scalar path. Include activation, packing and pool costs in application
  comparisons. Other widths and larger reductions retain the old driver.
  The existing Q15 engine also exposes opt-in loop factors through the
  builder. No global ISA flag or relaxed FP setting is required.
* [HAM and native programs](ham.py) turn measured access times into
  relative K_BCIR prices and a bounded memory description for a local
  workload. Run `prepare` on the trainer's own spec, verify the lowered
  words against the placed program and check the artifact budget. Use
  a fresh program when any placement or training decision changes.
  Memory accounting covers pack, plan and program. It excludes weights,
  activations and optimizer state. A cache estimate gives no reservation
  or claim of physical residency. Keep the original path on unknown
  topologies, incompatible ABIs, failed checks or inconclusive timings.

## Public technical references

* Intel [Optimization Reference Manual, vol. 1](https://cdrdv2.intel.com/v1/dl/getContent/671488),
  248966-051US, §§3.4.1.6, 3.6.5, 11.7.1 and the
  [Intrinsics Guide](https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html).
  Vary the unroll factor and inspect instruction growth and register use.
* [GCC x86 runtime feature queries](https://gcc.gnu.org/onlinedocs/gcc/x86-Built-in-Functions.html),
  [Linux CPU topology](https://docs.kernel.org/admin-guide/cputopology.html)
  and [cgroup v2 cpu.max](https://www.kernel.org/doc/html/latest/admin-guide/cgroup-v2.html).
  CPU masks and time quotas describe different constraints.
* [Goto and van de Geijn, Anatomy of High-Performance Matrix Multiplication](https://www.cs.utexas.edu/~flame/pubs/GotoTOMS_final.pdf),
  §§3–6, and [BLIS](https://doi.org/10.1145/2764454). Keep the microkernel
  small, reuse packed panels and account for TLB and L2 streaming limits.
* [FlashAttention](https://arxiv.org/abs/2205.14135) and
  [FlashAttention-2](https://arxiv.org/abs/2307.08691) motivate reducing
  movement and measuring work partition. These are GPU papers. This
  CPU experiment changes projection and activation execution only.
* [MonetDB/X100](https://www.cidrdb.org/cidr2005/papers/P19.pdf)
  motivates amortizing per-tuple control work.
  [X.690](https://www.itu.int/rec/T-REC-X.690-202102-I/en), §§8.1,
  8.14 and 10.1 govern the DER framing constraints.

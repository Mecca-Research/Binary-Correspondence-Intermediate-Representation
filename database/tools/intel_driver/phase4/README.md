# Intel CPU experiments, Phase 4

[Phase 3](../phase3/README.md) remains the default for these comparisons.
These experiments require explicit selection. The BCIR toolkit has no
vendor SDK or corpus dependency. Matched training, full graph execution,
host data and results live in Modular AI under
`BCIR Model Training/Unicode Language Processing/bcir-intel-phase4`.

## Matrix schedule

Compile the optional [tile unit](../../../../runtime/c/bcir_intel_tiles.c)
with its manifest flags and the options from [tiles.py](tiles.py).
Build one variant per object. Keep the reference available for fallback.
No changes to the ABI, deployed CPU features, packed right operand,
FP32 accumulation order or dW norm epilogue are required.

* Use `candidates(compiler, tier)` separately for GCC and ICX. With MR
  outputs per strip and two strips per tile, reserve 2 × MR accumulators,
  a broadcast and two right vectors per unrolled iteration. This
  conservative scheduling budget leaves one of 32 vector registers free
  at MR 12 and unroll three in theory. The search uses powers of two,
  so it stops at two there and at one for AVX2 MR 6. The existing unroll
  four remains a control. Inspect the compiler's actual instructions.
  Vector references through the stack pointer can include local arrays.
* With `BCIR_TILE_PANEL=1` the transposed left input is copied one
  contiguous slice at a time to 64-byte-aligned local rows. For block K,
  round up to an odd number of 16-float lines. At K 448, MR 12 the
  buffer grows from 21,504 to 22,272 bytes per active worker. Only
  21,504 bytes are written. Padding is never consumed. At 64 sets a
  hypothetical stream of starts visits 64 instead of 16 sets, under
  simple modulo indexing. This says nothing about actual miss counts.
  The largest panel alone occupies 45.3% of a 48 KiB L1D. The right
  strips and the rest of the stack still compete for cache capacity.
* Include staging, prepacking and optimizer time. `select` compares
  paired full updates at fixed shape, precision, tier budget, compiler,
  placement and quota. Check the binary against the selected identity
  again on use. Require exact numerical parity, nine or more positive
  pairs, at least 75% wins and over 3% median improvement. A new host or
  different batch needs its own calibration. A research replay can force
  any supported trial, including a rejected one, for comparison.

## Arena reuse

`stream.plan(tp, objective="line", budget=4096, per_line=64)` returns a
verified arena. Pass `transient=arena.transient` to the native trainer
and reuse the same arena for `stream.Window` with the digest of the loaded
binary. A line objective requires a line-aligned activations base. Use
`objective="byte"` for byte pricing. A zero line gap only closes the
rounded objective. Invalidate on an incompatible source pack, lifetime,
bank, overlap, capacity, model or generation. Price the complete window
at the intended reuse count using `stream.Cost`. Pay for setup and check
the wide configuration independently.

## Evidence and training

[language.py](language.py) fits an evidence veto on matched and unrelated
passages, with a separate development cutoff. A refusal cannot add an
answer or replace the existing proof checks. Its lexical features cannot
establish that a relation holds. The temporal reader binds an annotated
clause and a date envelope only when the binding is unique. Treat new
phrasing and native review as separate from replay of earlier items.

Continue WG11 from the original initialization through all updates.
Weight-only checkpoints omit optimizer state. Compare exact prior losses,
pre-clip norms and state at the original boundary before extending the
learning-rate tail. Keep B0 training, inference from common weights and
evaluation of independently trained states separate.

Run `python -m unittest discover -s database/tests` from the BCIR root.
The optional C paths check available CPU features at runtime. Record
virtualization and missing counters. An AVX2 route on a newer processor
does not measure physical Haswell-EP.

## Public sources

* [Intel architecture and optimization manuals](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html)
* [GCC loop pragmas](https://gcc.gnu.org/onlinedocs/gcc/Loop-Specific-Pragmas.html)
  and [Clang unrolling directives](https://clang.llvm.org/docs/LanguageExtensions.html)
* [oneDNN MatMul and reusable weights](https://uxlfoundation.github.io/oneDNN/dev_guide_matmul.html)
* [oneMKL matrix packing](https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-c/2025-0/cblas-gemm-pack-002.html)
  and [packed compute](https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-c/2025-0/cblas-gemm-compute-002.html)
* [OpenVINO profiling records](https://docs.openvino.ai/2025/api/ie_python_api/_autosummary/openvino.ProfilingInfo.html)
* [Belebele](https://github.com/facebookresearch/belebele)

## Numerical boundaries and the executed graph

The [G6 carrier](../../../../bcir/kbcir/regions.py) supplies a verifier,
a conservative expansion to claims and a floor. The existing
[e-graph](../../../../bcir/kbcir/egraph.py) can share exact expressions.
Floating-point addition, factorization and FMA contraction require their
own semantics. Do not lift integer equalities to floating-point operations
unconditionally. Treat controlled reconstruction error as an extraction
constraint, separate from equality saturation.

[precision.py](precision.py) connects three explicit operation boundaries
to the existing [NC-3 Pareto planner](../../../../bcir/kbcir/precision_contracts.py).
It does not change the region verifier or StreamPack wire format. The
caller supplies checked image sizes, a reconstruction evidence ID, peak
weight magnitude across the original and decoded arrays, and maximum
absolute reconstruction difference. Use positive epsilon, a common
input to RMSNorm, identical scale and unchanged real-valued consumers.

For width d, the pre-scale RMS-normalized row has 2-norm at most √d
and 1-norm at most d. With max scale g, the absolute error of a projection
component is at most d g max |ΔW|. Let A, B bound the absolute projection
components across both images and e, f bound their errors.

* Orthogonal RoPE and Cauchy–Schwarz give √h (B e + A f) for the
  perturbation to a scaled attention score with head width h. The
  causal mask and scaling are fixed. The implementation accepts even
  perfect-square head widths so its coefficient is rational.
* For SiLU(gate) × up the corresponding bound is 2 B e + A f because
  the absolute derivative of SiLU is at most two. The order matters.
* The cost here counts bytes in encoded weight payloads including
  scale data. A deployment decision also needs load time, conversion,
  kernel time, working memory and expected reuse. Do not convert this
  local real-arithmetic guarantee into an IEEE rounding guarantee or a
  bound on downstream predictions. Retest the full graph separately.

See the [BCIR numerical contract](../../../../docs/research/BCIR_NUMERICAL_CONTRACT_AND_PRECISION_PROPAGATION_2026-11-23.md),
[prior FP experiments](../../../../docs/research/BCIR_FP_400M_PRECISION_AND_APPROXIMATION_REPORT_2026-12-01.md),
[StreamPack ABI](../../../../docs/kernel/BCIR_STREAMPACK_ABI.md) and the
[OpenVINO CPU graph implementation](https://github.com/openvinotoolkit/openvino/blob/master/src/plugins/intel_cpu/src/graph.cpp).

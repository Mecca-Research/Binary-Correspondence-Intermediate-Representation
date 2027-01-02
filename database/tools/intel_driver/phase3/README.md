# Intel Phase 3

This profile extends the [Phase 2 register](../phase2/README.md). It is
opt-in. The model adapters, dated protocol, host records, input commitments,
measurements and weights live in Modular AI, under
`BCIR Model Training/Unicode Language Processing/bcir-intel-phase3`.
The toolkit requires neither Intel's libraries nor the warehouse at import.

## The training contract

[bcir_tied_wedge](../../../../runtime/c/bcir_intel_projection.h) applies
to the direct token embedding path in the first layer. The current input and
its first prefix are the same differentiable variable if their source ID
is shared and every pre-wedge transformation is identical. Their exterior
product vanishes identically. So does its contraction with the query.
Differentiating along that tied subspace gives zero. At independent inputs
the two partial derivatives can be large and opposite. Rounding those
individually in FP32 can create spurious weight and embedding updates.

The caller certifies a shared source before calling this function. Supply
the two scratch adjoints after the gate, projection and normalization
backward steps but before the reverse wedge scan and before clipping.
The helper validates the matrix extents and projected pair, then zeroes
only the local second-output adjoints. The reverse scan still propagates
every later output to both tokens. Keep all residual paths and targets.
Reject the invocation if the helper returns an error. Equal token IDs alone
are insufficient in contextual layers, after positional injection or with
independent randomness. Never substitute a similarity threshold. Keep the
original operator for such cases. This changes the training trajectory.

## Packed updates

[bcir_tile_update](../../../../runtime/c/bcir_intel_tiles.h) consumes the
KERN_20 padded 16-column strips. It accepts a pitched input in either
orientation and an optional initial residual. Select the operation and
stride before dispatch. For gradient matrices this lets a worker take a
row interval without materializing a full transpose. The local transpose
panel is bounded by 12 × 448 floats. Tier 1 uses 6 × 16 AVX2. Tiers 2 and
3 use 8 × 32 and 12 × 32 AVX-512. Use tier 0 as the explicit scalar
reference. Widths not divisible by 16 use the scalar path. A runtime feature
check guards every vector entry point. No worker crosses another's output
rows. Never repeat partial output stores when the residual aliases output.

Preserve each fused multiply-add in increasing K order, and add the rounded
panel only after its reduction. Follow the partition of
`v3_kblock_next`, including the 448 boundary and final half split. A weight
gradient caller must preserve the norm order separately. The study uses
the existing 96-row tasks, 16-column strips and six-row FP64 norm tiles,
and checks whole gradients and the serialized final state.

## K_BCIR decisions

[layout.py](layout.py) reads core, sibling, socket, cache geometry and
shared-CPU lists. A guest can expose a misleading physical identity.
Treat this as a placement hypothesis. Measure the candidate on the
selected mask alongside the installed reference, using the same weights,
shapes and precision. Include packing, residual loads, fallback work and
norm reduction in each relevant price. For a full transaction, add setup
once and measured marginal costs per use. Never sum overlapping counters.

A first estimate of the tile footprint in bytes is
`4 × ((MR + NR) × K + MR × NR)`. It omits code and unrelated data.
A whole-line stride of S lines visits at most
`sets / gcd(sets, S)` different starting sets in a simple modulo cache.
This is a warning about potential conflicts. It cannot prove residency,
miss counts, L3 pinning or physical address mapping. Test real strides on
the target machine. With 12 × 32 accumulators, a K of 256 already needs
46,592 bytes by this estimate.

The `choose` function admits a timing gain only after byte parity,
nine or more positive pairs, at least 75% wins and over 3% lower median.
Changing the binary, compiler, execution identity, shape, participant
cores, quota, precision or packing invalidates the decision. Return 0
means retain the caller's original route. The C API independently checks
that the hardware supports the chosen tier.

[stream.py](stream.py) prices program reuse and layout conversion against
the expected number of reads. Invalidate on schema, placement, generation,
optimizer or state changes. [evidence.py](evidence.py) limits packed feature
reuse to a batch and preserves live proof verification. Keep the
[Phase 2 runtime](../phase2/evidence.py) available as an oracle.

Run the focused gates from the repository root with
`python -m unittest database.tests.test_intel_training database.tests.test_intel_stream database.tests.test_intel_evidence3`.
ISA timing and vendor comparisons require the corresponding target CPU.
No vendor SDK is a build dependency for the portable distribution.

"""Phase 8: the formal BCIR -> LLVM atomic-ordering memory model.

BCIR hazard contracts (LangRef R5) and explicit memory orderings map onto LLVM's
atomic memory orderings. This module is the normative mapping (mirrored by the
`BCIR_MemOrdering` enum in BCIRAttrs.td and the barrier lowering in BCIRPasses.cpp):

  - a claim's *hazard mode* implies the ordering its accesses need, and
  - an explicit *ordering* mnemonic maps 1:1 to an LLVM ordering, clamped to the
    fence-legal set (>= acquire) when emitted as a `fence`, and
  - an explicit-order C11 atomic claim needs its own orders (`claim_orderings`, CSUB-8).
"""

from __future__ import annotations

# BCIR hazard contract -> the LLVM ordering its accesses require.
HAZARD_ORDERING = {
    "unique": "monotonic",  # no inter-lane sharing; atomicity only, no fences
    "atomic": "acq_rel",  # atomic read-modify-write: acquire + release
    "barriered": "seq_cst",  # an explicit full barrier
}

# BCIR MemOrdering mnemonic -> LLVM ordering (identity; matches BCIRAttrs.td).
LLVM_ORDERING = {
    "unordered": "unordered",
    "monotonic": "monotonic",
    "acquire": "acquire",
    "release": "release",
    "acq_rel": "acq_rel",
    "seq_cst": "seq_cst",
}

# Orderings legal on an LLVM `fence` (must be >= acquire).
_FENCE_LEGAL = {"acquire", "release", "acq_rel", "seq_cst"}


def hazard_to_ordering(hazard_mode: str) -> str:
    """The LLVM ordering implied by a BCIR hazard contract."""
    return HAZARD_ORDERING.get(hazard_mode, "seq_cst")


# A C11 memory order by its value (C11 7.17.3: relaxed, consume, acquire, release, acq_rel, seq_cst) -> the LLVM
# ordering it asks for. LLVM has no consume ordering: Clang and GCC strengthen it to acquire.
C11_ORDER_LLVM = ("monotonic", "acquire", "acquire", "release", "acq_rel", "seq_cst")
# The immediate of an order read at run time (the C front end's ORDER_RUNTIME, CSUB-8): its value is known only when
# the access runs, so the claim graph orders it as seq_cst, the strongest -- never under-synchronizing.
ORDER_RUNTIME = 6


def claim_orderings(claim) -> tuple:
    """The LLVM orderings a claim's accesses need, read off the claim (CSUB-8). An explicit-order C11 atomic --
    `c.c11atom.*` with its orders as immediates, the C front end's lowering of `atomic_load_explicit` and its peers
    (CSUB-4) -- needs its own orders, one per immediate (a compare-exchange's success and failure orders), an order
    read at run time seq_cst. Every other claim needs the one its hazard contract implies (`hazard_to_ordering`), as
    the implicit forms always did."""
    if (
        claim.op.startswith("c.c11atom.")
        and not claim.op.startswith("c.c11atom.rmw:")
        and claim.imm
    ):
        return tuple(
            C11_ORDER_LLVM[o] if 0 <= o < len(C11_ORDER_LLVM) else "seq_cst" for o in claim.imm
        )
    return (hazard_to_ordering(claim.hazard),)


def fence_ordering(ordering: str = "seq_cst") -> str:
    """Map a BCIR ordering to a fence-legal LLVM ordering (clamps to seq_cst)."""
    o = LLVM_ORDERING.get(ordering, "seq_cst")
    return o if o in _FENCE_LEGAL else "seq_cst"


def barrier_fence_ir(ordering: str = "seq_cst") -> str:
    """The legal LLVM `fence` instruction for a BCIR barrier of the given ordering."""
    return f"fence {fence_ordering(ordering)}"


# --- the C side of the zero-copy telemetry ring (atomic stores; no syscall) -------
#
# The Python `telemetry.TelemetryRing` was a single-process model. This emits the
# *C producer* for a real shared-memory ring: the kernel atomic-stores cycle counts
# and milestones to fixed offsets, and a Python reader mmaps the SAME region and
# samples it via pointer arithmetic -- no serialization, no syscall per sample, no
# stdio. Layout (little-endian, matches `telemetry.TelemetryRing._FMT` = 7 x i64):
#
#   [ 0] _Atomic uint64_t head        records written so far (monotonic publish ctr)
#   [ 8] uint64_t        capacity     record slots
#   [16] uint64_t        record_size  = 56 (7 x int64)
#   [24] uint64_t        magic        = (0x42434952 << 16) | 1  -- self-describing stamp
#   [32] record[capacity]             each: claim_id, cycles, bytes, misses,
#                                            thermal, voltage, utilization (i64 LE)
#
# `head` is published with RELEASE ordering (`hazard_to_ordering("atomic")` -> acq_rel,
# narrowed to release for a store). A conforming live reader must acquire-load it; the
# current Python parser is intentionally only a quiescent-snapshot reader because Python
# mmap reads do not provide that C atomic acquire contract.
#
# INTEGRITY: slot [24] was a `reserved` word == 0; it is repurposed APPEND-ONLY as a
# magic/version stamp so the wire format is self-describing on BOTH sides. The Python
# reader (`telemetry.parse_shared_ring`) validates magic + `record_size` + bounds
# before unpacking, rejecting a forged header instead of reading out of bounds; a
# legacy producer that still writes 0 there is accepted (back-compatible) as long as
# `record_size`/bounds match. `RING_MAGIC_STAMP` mirrors `telemetry.RING_STAMP`.

RING_HEADER_BYTES = 32
RING_RECORD_BYTES = 56  # 7 x int64, == struct.calcsize("<7q")
RING_FIELDS = ("claim_id", "cycles", "bytes", "misses", "thermal", "voltage", "utilization")
# Self-describing header stamp written to slot [24]; MUST equal telemetry.RING_STAMP.
RING_MAGIC_STAMP = (0x42434952 << 16) | 1  # ("BCIR" << 16) | version 1

# LLVM ordering -> C11 stdatomic memory_order_*.
_C_MEMORDER = {
    "unordered": "memory_order_relaxed",
    "monotonic": "memory_order_relaxed",
    "acquire": "memory_order_acquire",
    "release": "memory_order_release",
    "acq_rel": "memory_order_acq_rel",
    "seq_cst": "memory_order_seq_cst",
}


def c_memory_order(ordering: str) -> str:
    """Map an LLVM/BCIR ordering to a C11 `memory_order_*` (for emitted atomics)."""
    return _C_MEMORDER.get(ordering, "memory_order_seq_cst")


def emit_ring_header_c(fn_prefix: str = "bcir_ring") -> str:
    """Emit the freestanding C for the shared-memory telemetry ring producer: an
    `init`, a `write` that atomic-publishes one record, and the layout constants. A
    Python reader (`telemetry.parse_shared_ring`) mmaps the same region and reads it
    with no syscall/serialization. The publish store uses the release ordering implied
    by the `atomic` hazard contract (`hazard_to_ordering`)."""
    # The producer publishes `head` with a RELEASE store (the release half of the
    # `atomic` hazard's acq_rel contract; the consumer does the acquire load), so a
    # reader that sees the bumped head sees the fully written record. A pure store
    # cannot carry acquire, hence release rather than acq_rel.
    assert hazard_to_ordering("atomic") == "acq_rel"
    publish = c_memory_order("release")
    fields = ", ".join(f"int64_t {f}" for f in RING_FIELDS)
    stores = "\n".join(f"  rec[{i}] = {f};" for i, f in enumerate(RING_FIELDS))
    return (
        "/* BCIR zero-copy telemetry ring (C producer; mmap-shared with Python). */\n"
        "#include <stddef.h>\n#include <stdint.h>\n#include <stdatomic.h>\n\n"
        f"enum {{ {fn_prefix.upper()}_HEADER = {RING_HEADER_BYTES}, "
        f"{fn_prefix.upper()}_RECORD = {RING_RECORD_BYTES} }};\n\n"
        f"void {fn_prefix}_init(void *base, uint64_t capacity) {{\n"
        "  uint64_t *h = (uint64_t *)base;\n"
        "  atomic_store_explicit((_Atomic uint64_t *)&h[0], 0u, memory_order_relaxed);\n"
        f"  h[1] = capacity; h[2] = {RING_RECORD_BYTES}u; "
        f"h[3] = {RING_MAGIC_STAMP}ull;  /* self-describing magic|version stamp */\n"
        "}\n\n"
        f"void {fn_prefix}_write(void *base, {fields}) {{\n"
        "  _Atomic uint64_t *head = (_Atomic uint64_t *)base;\n"
        "  uint64_t cap = ((uint64_t *)base)[1];\n"
        "  if (cap == 0u) return;  /* uninitialized/disabled ring: no modulo by zero */\n"
        "  uint64_t h = atomic_load_explicit(head, memory_order_relaxed);\n"
        f"  int64_t *rec = (int64_t *)((char *)base + {RING_HEADER_BYTES}"
        f" + (h %% cap) * {RING_RECORD_BYTES});\n".replace("%%", "%")
        + stores
        + "\n"
        f"  atomic_store_explicit(head, h + 1u, {publish});  /* publish after record */\n"
        "}\n"
    )

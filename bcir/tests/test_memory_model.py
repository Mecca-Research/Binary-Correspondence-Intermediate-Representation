"""Phase 8: BCIR -> LLVM atomic-ordering memory model tests."""

from bcir.lower import barrier_fence_ir, fence_ordering, hazard_to_ordering
from bcir.lower.memory_model import HAZARD_ORDERING, LLVM_ORDERING


def test_hazard_contract_to_ordering():
    assert hazard_to_ordering("unique") == "monotonic"
    assert hazard_to_ordering("atomic") == "acq_rel"
    assert hazard_to_ordering("barriered") == "seq_cst"
    assert hazard_to_ordering("???") == "seq_cst"  # safe default
    assert set(HAZARD_ORDERING) == {"unique", "atomic", "barriered"}


def test_ordering_maps_one_to_one_to_llvm():
    for mnem in ("unordered", "monotonic", "acquire", "release", "acq_rel", "seq_cst"):
        assert LLVM_ORDERING[mnem] == mnem


def test_fence_ordering_clamps_to_legal():
    # Fences require >= acquire; unordered/monotonic clamp to seq_cst.
    assert fence_ordering("acquire") == "acquire"
    assert fence_ordering("release") == "release"
    assert fence_ordering("acq_rel") == "acq_rel"
    assert fence_ordering("seq_cst") == "seq_cst"
    assert fence_ordering("monotonic") == "seq_cst"
    assert fence_ordering("unordered") == "seq_cst"


def test_barrier_fence_ir_is_legal_llvm():
    assert barrier_fence_ir("acquire") == "fence acquire"
    assert barrier_fence_ir() == "fence seq_cst"
    assert barrier_fence_ir("monotonic") == "fence seq_cst"


def test_an_explicit_order_atomic_claim_is_ordered_by_its_own_orders():
    """CSUB-8. The claim graph's ordering of an explicit-order C11 atomic reads the claim's own orders -- the C front
    end's lowering of `atomic_load_explicit` and its peers carries them as immediates (CSUB-4) -- where it had read
    the hazard contract, `acq_rel` for every one: a relaxed load is monotonic, a release store release, a
    compare-exchange its success and failure orders, consume acquire, an order read at run time seq_cst. An implicit
    form and every other claim keep the hazard's ordering."""
    from bcir.frontends.cfront import compile_unit
    from bcir.lower import claim_orderings
    from bcir.lower.memory_model import C11_ORDER_LLVM, ORDER_RUNTIME

    src = (
        "#include <stdint.h>\n#include <stdbool.h>\n#include <stdatomic.h>\n"
        "uint32_t f(uint32_t k){ _Atomic uint32_t a = k; uint32_t e = k; int mo = (int)(k & 1u) * 2;\n"
        " uint32_t r = atomic_load_explicit(&a, memory_order_relaxed);\n"
        " atomic_store_explicit(&a, r + 1u, memory_order_release);\n"
        " r += atomic_load_explicit(&a, memory_order_consume);\n"
        " bool s = atomic_compare_exchange_strong_explicit(&a, &e, 3u, memory_order_acq_rel, memory_order_acquire);\n"
        " r += atomic_fetch_add_explicit(&a, 1u, mo);\n"
        " return r + (uint32_t)s + atomic_load(&a); }\n"
    )
    claims = [
        c
        for fn in compile_unit(src, check_clang=False).lowered.functions.values()
        for c in fn.claims
        if c.op.startswith("c.c11atom.")
    ]
    got = [(c.op.split(".")[-1], claim_orderings(c)) for c in claims]
    assert got == [
        ("load", ("monotonic",)),
        ("store", ("release",)),
        ("load", ("acquire",)),
        ("cas_strong", ("acq_rel", "acquire")),
        ("fetch_add", ("seq_cst",)),
        ("load", (hazard_to_ordering("atomic"),)),
    ], got
    assert ORDER_RUNTIME == len(C11_ORDER_LLVM)  # the run-time sentinel is past every named order


def test_a_claim_without_explicit_orders_is_ordered_by_its_hazard():
    from types import SimpleNamespace

    from bcir.lower import claim_orderings

    for hazard in ("unique", "atomic", "barriered"):
        c = SimpleNamespace(op="c.load", imm=(4, 8), hazard=hazard)
        assert claim_orderings(c) == (hazard_to_ordering(hazard),)
    rmw = SimpleNamespace(op="c.c11atom.rmw:add", imm=(0, 4), hazard="atomic")
    assert claim_orderings(rmw) == ("acq_rel",)

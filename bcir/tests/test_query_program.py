"""AIS-2 dispatch law, exact placement, selection and authorization regressions."""

import json
from array import array
from dataclasses import replace

from bcir.asn1.streampack import decode_pack, encode_pack
from bcir.gem import query as gem
from bcir.kbcir import query as ir
from bcir.kbcir.cost import Theta
from bcir.tests.test_knowledge_epoch import fixture, reject

PIN = "b" * 64
UNITS = dict(
    ns_per_kmac_reference=10,
    ns_per_kmac_native=2,
    ns_per_kmac_q8=1,
    ns_per_row_q8_quantize=3,
    ns_per_row_full_scan=4,
    ns_per_row_seek=5,
    ns_per_file_open=6,
    ns_per_row_derived=7,
    ns_per_row_derived_stored=1,
    ns_load_cached_kernel=1,
    ns_compile_kernel=28000,
    accuracy_penalty_per_result=15,
    verification_units_per_row=9,
    memory_units_per_byte=1,
)
HOST = ir.Host(frozenset(ir.BACKENDS), True)


def space(values, shard):
    provider = ("signed", "1", 1)
    return ir.Space(
        provider,
        provider,
        tuple(map(str, range(len(values)))),
        "catalog",
        PIN,
        array("h", values).tobytes(),
        (0,),
        shard,
    )


def query():
    a = space((0, -4, -3, 3, 4), 3)
    terms = (
        ir.Predicate("in", ("yes", "maybe"), (("yes", (0, 2, 3)), ("maybe", (1,)), (None, (4,)))),
        ir.Predicate("ge", ("0",), ordered=((-4, 0), (0, 1), (1, 2), (1, 3), (8, 4))),
    )
    return ir.Query(
        ir.Selection(5, (1, 2, 3, 4), terms), a.ids, a.corpus, (PIN,), (a,), 2, protected=True
    )


def run(q, host=HOST):
    args = q, host, "EXACTNESS", UNITS
    decision, program = gem.prepare(*args)
    assert not decision.winner.refusals
    return gem.execute(*args, program)


def test_query_ties_mask_and_fusion():
    q = query()
    assert run(q) == ((2, 9), (3, 9))
    assert run(replace(q, selection=ir.Selection(5, ()))) == ()
    pair = (*q.spaces, space((0, 1, 4, -4, 2), 2))
    assert run(replace(q, k=1, fusion="sum", spaces=pair)) == ((1, 17),)
    assert run(replace(q, k=1, fusion="cascade", breadth=2, spaces=pair)) == ((2, 16),)
    assert run(replace(q, k=1, fusion="cascade", breadth=3, spaces=pair)) == ((1, 1),)
    # Exact arithmetic past 32 bits, with a denied exact match.
    a = replace(space((32767, -32767), 1), vector=(32767,))
    assert run(ir.Query(ir.Selection(2, (1,)), a.ids, a.corpus, (PIN,), (a, a), 1, "sum")) == (
        (1, 2 * 65534**2),
    )


def test_query_refuses_before_price():
    q = query()
    a = q.spaces[0]
    for changed, rule in (
        (replace(q, selection=ir.Selection(5, (5,))), "coverage"),
        (replace(q, ids=q.ids[::-1]), "binding"),
        (replace(q, generations=(PIN, "c" * 64)), "generation"),
        (replace(q, spaces=(replace(a, expected=("other", "1", 1)),)), "space"),
        (replace(q, spaces=(replace(a, vector=(-32768,)),)), "bounds"),
        (replace(q, spaces=(a, a), fusion="cascade", breadth=513), "fanout"),
        (replace(q, missing=("column",)), "engine"),
    ):
        result = ir.plan(changed, HOST, "EXACTNESS", {})
        assert result.winner is None
        assert all(rule in c.refusals and not any(c.cost.v) for c in result.candidates)
    reject(replace, q, selection=ir.Selection(5))
    reject(ir.Selection(2, (1, 0)).rows)
    reject(ir.Selection(2, predicates=(ir.Predicate("lt", ("3",), ordered=((3, 1), (1, 0))),)).rows)
    reject(ir.Selection(2, predicates=(ir.Predicate("in", ("a",), (("a", (2,)),)),)).rows)


def test_query_model_and_census():
    q = query()
    result = ir.plan(q, HOST, "EXACTNESS", UNITS)
    assert result.rows == (1, 2, 3)
    reference, native, q8, both = result.candidates
    assert (
        result.winner is native
        and native.cost.v[:2] == (4, 11)
        and native.cost.as_dict()["compile"] == 1
    )
    assert q8.refusals == ("exactness", "engine")
    assert reference.cost.v[0] == 20 and both.cost.as_dict()["verification"] == 27
    assert ir.plan(q, replace(HOST, cached=False), "LATENCY", UNITS).winner.backend == "reference"
    assert ir.plan(q, replace(HOST, theta=Theta.hot()), "LATENCY", UNITS).winner.cost.v[0] > 4
    reject(gem.prepare, q, ir.Host(frozenset(), False), "STARTUP", {})
    public = replace(q, protected=False)
    reject(gem.prepare, public, ir.Host(frozenset({"q8"}), True), "LATENCY", UNITS)


def test_query_real_pack_and_proofs():
    args = query(), HOST, "EXACTNESS", UNITS
    epoch = fixture()
    for target in ("x86_avx2", "arm64_neon"):
        _, program = gem.prepare(*args, target=target, epoch=epoch)
        assert program.commands() == bytes(range(1, 7))
        path, placement = json.loads(program.certificates)
        assert path["class"] == placement["class"] == "TMSAO-1"
        assert placement["incumbent"] == placement["lower_bound"] == program.slots[-1][-1]
        assert path["score"] == path["optimum"]
        assert gem.execute(*args, program, target=target, epoch=epoch) == ((2, 9), (3, 9))
        reject(
            gem.execute, *args, program, target=target, epoch=replace(epoch, checkpoint=b"x" * 32)
        )
        pack = decode_pack(program.der)
        pack.segments[1] = replace(pack.segments[1], opcode="query.fetch.seek")
        broken = replace(program, der=encode_pack(pack))
        reject(broken.commands)
        reject(gem.execute, *args, broken, target=target, epoch=epoch)
        reject(
            gem.execute,
            *args,
            replace(program, slots=program.slots[::-1]),
            target=target,
            epoch=epoch,
        )

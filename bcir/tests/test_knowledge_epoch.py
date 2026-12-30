"""AIS-1. Installed codec, certificate identity and execution boundary witnesses."""

import json
from dataclasses import replace
from pathlib import Path

from bcir.asn1 import knowledge_epoch as wire
from bcir.asn1.codec import Strictness
from bcir.asn1.length import decode_length
from bcir.kbcir.knowledge import Binding, Publication, bind_scope
from bcir.kbcir.scope import ExecutionScope, scope_for


def reject(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except ValueError:
        return
    raise AssertionError("invalid knowledge record accepted")


def fixture():
    u, c, ids, model, weights, head, bpe, baseline, reg, rev = [
        wire.digest(bytes([n])) for n in range(10)
    ]
    cat = wire.CatalogRef(u, c, ids)
    space = wire.SetRef(u, ids, model, weights, head)
    return wire.KnowledgeEpoch(u, (cat,), (space,), bpe, baseline, head, weights, reg, rev)


def test_epoch_frontend_and_ber():
    from bcir.frontends.asn1 import compile_module

    p = Path(wire.__file__).with_name("BCIR-Knowledge.asn1")
    compiled = compile_module(p.read_text(encoding="utf-8"), p.name).module
    assert compiled.oid == wire.MODULE.oid
    epoch = fixture()
    minimal = replace(
        epoch, sets=(), projection=None, checkpoint=None, registry=None, revisions=None
    )
    binding = Binding(epoch, ExecutionScope())
    cert = wire.Certificate.decode(binding.seal(wire.Kind.LOOKUP, b"row", admission=epoch.registry))
    for name, value in ((wire.EPOCH, epoch), (wire.EPOCH, minimal), (wire.CERTIFICATE, cert)):
        raw = value.encode()
        assert compiled.encode(name, compiled.decode(name, raw)) == raw
        assert compiled.decode(name, raw) == wire.MODULE.decode(name, raw)
        assert type(value).decode(raw) == value
        _, pos = decode_length(raw, 1)
        ber = b"\x30\x80" + raw[pos:] + b"\x00\x00"
        reject(type(value).decode, ber)
        assert type(value).decode(ber, strictness=Strictness.BER).encode() == raw
        for bad in (raw[:-1], raw + b"\x00", b"", b"x" * (wire.MAX_BYTES + 1)):
            reject(type(value).decode, bad)


def test_epoch_inventory_and_scope():
    e = fixture()
    cat, space = e.catalogs[0], e.sets[0]
    reject(replace, e, catalogs=())
    reject(replace, e, catalogs=(cat, cat))
    reject(replace, e, sets=(space, space))
    reject(replace, e, sets=(replace(space, row_ids=e.tokenizer),))
    reject(replace, e, sets=(replace(space, catalog=e.tokenizer),))
    reject(replace, e, projection=None)
    reject(replace, e, revisions=None)
    reject(replace, e, tokenizer=b"x" * 31)
    reject(replace, e, checkpoint=bytearray(e.checkpoint))
    reject(replace, e, sets=list(e.sets))
    base = ExecutionScope(G={"firmware": "r7"}, H="cpu")
    current = bind_scope(base, e)
    assert base.G == {"firmware": "r7"} and current.G["firmware"] == "r7"
    assert current.version == "ExecutionScopeV1" and current.G["knowledgeEpoch"] == e.digest.hex()
    assert bind_scope(current, e) == current
    assert (
        current.digest()
        == bind_scope(replace(base, note="11 ms"), type(e).decode(e.encode())).digest()
    )
    other = wire.digest(b"other")
    for changed in (
        *(
            replace(e, **{key: other})
            for key in (
                "unicode",
                "tokenizer",
                "plan_baseline",
                "checkpoint",
                "registry",
                "revisions",
            )
        ),
        replace(e, catalogs=(replace(cat, fingerprint=other),)),
        replace(e, sets=(replace(space, descriptor=other),)),
        replace(e, sets=(replace(space, codes=other),)),
        replace(e, projection=other, sets=(replace(space, projection=other),)),
        replace(e, catalogs=(replace(cat, row_ids=other),), sets=(replace(space, row_ids=other),)),
    ):
        moved = bind_scope(base, changed)
        assert current.diff(moved) == ("G",) and current.digest() != moved.digest()
        reject(bind_scope, current, changed)


def test_epoch_all_certificate_kinds_and_migration():
    e = fixture()
    fresh = replace(e, registry=wire.digest(b"policy"))
    from bcir.abi.plan_sign_abi import sign_plan, verify_statement
    from bcir.asn1 import manifest
    from bcir.asn1.selection import Measurement
    from bcir.gem.exact import certify_schedule, certify_selection
    from bcir.kbcir import optimize
    from bcir.kbcir.cost import Theta
    from bcir.kbcir.weights import PERF
    from bcir.tests import plan_sign_fixtures as fx
    from bcir.tests.exact_fixtures import six_job_module, six_job_target

    module, target, theta = six_job_module(), six_job_target(2), Theta.cool()
    plan = optimize(module, target, theta, PERF)
    inputs = module, plan, target, theta, PERF
    schedule = certify_schedule(*inputs, knowledge_epoch=e, budget=500)
    scope = scope_for(
        module,
        target,
        theta,
        PERF,
        budget={"exact_search_expansions": 500},
        objective={"name": "makespan", "artifact": "schedule_plan(mode=eft)"},
    )
    bound = bind_scope(scope, e)
    assert schedule.scope == bound.digest()
    assert certify_schedule(*inputs, budget=500).scope == scope.digest()
    assert certify_selection(*inputs, knowledge_epoch=e).scope != certify_selection(*inputs).scope
    selected = manifest.selection_envelope(
        [Measurement("DER", True, len(e.encode()))],
        objective="memory",
        type_name=wire.EPOCH,
        selected="DER",
    )
    raw_plan = b"fixture plan"
    statement = sign_plan(raw_plan, fx.A, 1500, scope=bound, certificate=schedule)
    verify_statement(statement.encode(), fx.store(), raw_plan, 1501)
    artifacts = {
        wire.Kind.PLAN: statement.encode(),
        wire.Kind.SELECTION: manifest.MODULE.encode("SelectionEnvelope", selected),
        wire.Kind.TMSAO: json.dumps(
            schedule.to_dict(), sort_keys=True, separators=(",", ":")
        ).encode(),
    }
    assert statement.certificate == wire.digest(artifacts[wire.Kind.TMSAO])
    before = Binding(e, scope)
    after = Binding(fresh, scope)
    other = Binding(e, replace(scope, H="other"))
    reject(Binding, e, other.scope_digest)
    reject(before.seal, wire.Kind.PLAN, replace(statement, module=bytes(32)).encode())
    for kind in (wire.Kind.PLAN, wire.Kind.TMSAO):
        reject(after.seal, kind, artifacts[kind])
    for kind in wire.Kind:
        payload = artifacts.get(kind, b"artifact")
        raw = before.seal(kind, payload, admission=e.registry)
        assert before.verify(raw, kind, payload, admission=e.registry).epoch == e.digest
        reject(after.verify, raw, kind, payload, admission=e.registry)
        reject(other.verify, raw, kind, payload, admission=e.registry)
        reject(before.verify, raw, kind, b"altered", admission=e.registry)
        reject(
            before.verify,
            raw,
            wire.Kind((kind + 1) % len(wire.Kind)),
            payload,
            admission=e.registry,
        )
        reject(before.verify, raw, kind, payload, admission=e.revisions)
    old = before.seal(wire.Kind.STAGE, b"A")
    new = after.seal(wire.Kind.CHECKPOINT, b"B")
    after.check_reads([new])
    reject(after.check_reads, [])
    reject(after.check_reads, [old, new])
    reject(after.check_reads, [old])
    reject(after.check_reads, [new], migration_from=e)
    reject(after.check_reads, [old, new], migration_from=fresh)
    after.check_reads([old, new], migration_from=e)


def test_epoch_search_resume():
    from bcir.gem.exact import exact_schedule, exact_selection
    from bcir.kbcir.cost import Theta
    from bcir.tests.exact_fixtures import six_job_module, six_job_target

    module, target = six_job_module(), six_job_target(2)
    epoch = fixture()
    fresh = replace(epoch, plan_baseline=wire.digest(b"new baseline"))
    durations = dict(enumerate((3, 3, 2, 2, 2, 2), start=1))
    for fn, args, bounds in (
        (exact_schedule, (module, durations, target), {"budget": 0}),
        (exact_selection, (module, target, Theta.cool()), {"limit": 0}),
    ):
        state = fn(*args, knowledge_epoch=epoch, **bounds).state
        assert state is not None
        assert fn(*args, knowledge_epoch=epoch, resume=state, **bounds).state.inputs == state.inputs
        reject(fn, *args, knowledge_epoch=fresh, resume=state, **bounds)
        reject(fn, *args, resume=state, **bounds)


def test_epoch_measured_isolation():
    from bcir.gem.exact import certify_measured
    from bcir.kbcir import TARGETS
    from bcir.kbcir.cost import Theta
    from bcir.kbcir.measured import MeasuredCorpus, measure_plans, scope_key
    from bcir.kbcir.weights import PERF
    from bcir.kbcir.workload import workload_for
    from bcir.tests.sweep_fixtures import random_module

    module, target, theta = random_module(0), TARGETS["x86_avx2"], Theta.cool()
    workload = workload_for(module, batch=4)
    e = fixture()
    fresh = replace(e, tokenizer=wire.digest(b"new tokenizer"))
    assert scope_key(module, target, workload)[2] == workload.digest()
    corpus = MeasuredCorpus(
        measure_plans(
            module,
            target,
            theta,
            [PERF],
            lambda plan: len(plan.steps),
            workload=workload,
            source_commit="5b45fdca",
            repeats=1,
            knowledge_epoch=e,
        )
    )
    inputs = module, target, theta, workload, corpus, [PERF]
    current = certify_measured(*inputs, knowledge_epoch=e)
    assert current.samples == 1 and current.dispatch.stop_reason == "measured"
    for prior in (None, fresh):
        result = certify_measured(*inputs, knowledge_epoch=prior)
        assert result.scope != current.scope
        assert result.samples == result.coverage["measured"] == 0
        assert result.dispatch.decision.rail == "fast"


def test_epoch_quiescence():
    a = fixture()
    b = replace(a, tokenizer=wire.digest(b"next"))
    pub = Publication(a)
    run = Binding(a, ExecutionScope())
    with pub.read(run):
        with pub.read(run):
            reject(pub.publish, a, b)
        reject(pub.publish, a, b)
    try:
        with pub.read(run):
            raise RuntimeError("cancelled")
    except RuntimeError:
        pass
    pub.publish(a, b)
    reject(pub.publish, a, b)
    reject(pub.read(run).__enter__)
    with pub.read(Binding(b, ExecutionScope())):
        reject(pub.publish, b, a)

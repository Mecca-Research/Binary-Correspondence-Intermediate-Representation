"""AIS-3. Physical scans, exact solo receipts and live authority on reuse."""

from dataclasses import asdict, replace
from fractions import Fraction
from unittest.mock import patch

from bcir.asn1.knowledge_epoch import digest
from bcir.gem import batch, query as gem
from bcir.kbcir import query as ir
from bcir.kbcir.knowledge import Binding, Publication
from bcir.kbcir.query_cache import ResultCache, measure
from bcir.kbcir.scope import ExecutionScope
from db import sources
from slm import record_profile as rp
from unicode import (
    batch_lookup as service,
    epoch_checks,
    epoch_lookup as el,
    lookup as l,
    lookup_examples,
    offline_rag as rag,
    query_program,
    rag_checks,
)
from unicode.lookup_checks import refuse, require


def _kernels(native):
    host = l.Host()
    options = (ir.Host(host.available, host.kernel_cached), "EXACTNESS", asdict(host.model))
    for n, d in ((7, 1), (11, 65), (1025, 8)):
        index, req = lookup_examples.example(n, d, 4, "sum")
        q, _ = query_program.operands(index, req)

        def select(rows, q=q, n=n):
            return replace(q, selection=ir.Selection(n, rows))

        single = replace(select((0, 2, 4)), spaces=q.spaces[:1], fusion=None, k=3)
        members = (single, select((1, 2, 4)), select((2,)), select(()))
        oracle = batch.execute(members, *options)
        require(
            oracle == batch.execute(members, *options, native=native)
            and oracle.shares
            == tuple(2 * d * x for x in (Fraction(11, 6), Fraction(13, 3), Fraction(5, 6), 0))
            and [(s.rows, s.solo_rows) for s in oracle.scans] == [(4, 7), (3, 4)]
            and oracle.bytes_read == 14 * d,
            "unequal batch costs",
        )
        rerank = replace(q, fusion="cascade", breadth=2, k=2)
        plans = members + (
            rerank,
            replace(rerank, selection=ir.Selection(n, (1, 3, 5))),
            replace(single, selection=ir.Selection(n, (1, 3, 5))),
        )
        actual = batch.execute(plans, *options, native=native)
        require(actual == batch.execute(plans, *options), "batch union parity")
        require(actual.scans[-1].wave == 1, "missing dependent wave")
        for item, rank in zip(plans, actual.ranks, strict=True):
            _, program = gem.prepare(item, *options)
            for kernel in (None, native):
                require(
                    gem.execute(item, *options, program, native=kernel) == rank.matches,
                    "solo ranking",
                )
        with patch.object(native, "batch_q15", side_effect=AssertionError("partial dispatch")):
            refuse(batch.execute, (single, select((n,))), *options, native=native)
            refuse(
                batch.execute, (single, replace(single, corpus="other")), *options, native=native
            )
        with patch.object(native, "batch_q15", return_value=0):
            refuse(batch.execute, members, *options, native=native)


def _sparse(native):
    """Small and large k, empty masks and equal scores over shard boundaries."""
    for n, d, k, fusion in ((2050, 2, 1024, None), (1100, 3, 3, "sum"), (9, 7, 2, "cascade")):
        index, base = lookup_examples.example(n, d, 511, fusion)
        binding = epoch_checks._binding(index)
        run = el.Execution(Publication(binding.epoch), binding)
        query = replace(base, k=k)
        short = replace(query, k=1)
        requests = (short, query, short)
        oracle = [run.record(index, q) for q in requests]
        ref = service.lookup_many(run, index, requests)
        require([(x.result, x.receipt) for x in ref.members] == oracle, "sharded batch decision")
        answers = service.lookup_many(run, index, requests, native=native)
        require(answers == ref, "sharded C result drift")
        profile = measure([m.address for m in answers.members] * 2, 2)
        cache = ResultCache(2, profile)
        require(
            service.lookup_many(run, index, requests, native=native, cache=cache) == ref,
            "same-batch reuse",
        )
        repeat = service.lookup_many(run, index, requests, native=native, cache=cache)
        require([(x.result, x.receipt) for x in repeat.members] == oracle, "warm sharded drift")
        for before, after in zip(answers.members, repeat.members, strict=True):
            require(after.hit == before.price.admit(profile), "unexpected sharded admission")
    refuse(service.lookup_many, run, index, [short] * 65)
    refuse(service.lookup_many, run, index, [])
    refuse(service.lookup_many, run, index, [short, replace(query, theta=l.Theta.hot())])


def _service(directory, native):
    reg = sources.Registry(directory)
    caps = tuple(
        rag.Capture(kind, "v", data.encode())
        for kind, data in zip(
            rag_checks.KINDS,
            ("ไทย\tภาษา\tหนึ่ง\r\n", "กลุ่ม\tเขต\tสอง\n", "ลำปาง\tเมือง\tสาม\n"),
            strict=True,
        )
    )
    pub = rag_checks.ingest(reg, caps, 1, rp.THAI.generation)
    clock = [1]
    reader = rag_checks.reader(reg, pub, lambda: clock[0])
    index = reader.index
    binding = epoch_checks._binding(index)
    run = el.Execution(Publication(binding.epoch), binding)
    pair = ("ไทย", "ภาษา")
    requests = tuple(reader._request(pair, p, 2) for p in rag.MODES.values())
    expected = [run.record(index, q) for q in requests]
    cold = service.lookup_many(run, index, requests)
    require([(m.result, m.receipt) for m in cold.members] == expected, "solo receipt drift")
    addresses = [m.address for m in cold.members]
    require(len(set(addresses)) == 4, "vector address collision")
    profile = measure(addresses + addresses, 4)
    cache = ResultCache(4, profile)

    def execute(queries=requests, live=run, store=cache):
        return service.lookup_many(live, index, queries, native=native, cache=store)

    require(execute() == cold, "cold cache ranking")
    with patch.object(native, "batch_q15", side_effect=AssertionError("redundant scan")):
        warm = execute()
    require(
        all(m.hit and not m.share for m in warm.members)
        and not warm.scans
        and [(m.result, m.receipt) for m in warm.members] == expected,
        "cache hit changed proof",
    )
    require(execute(store=ResultCache(4, measure(addresses, 4))) == cold, "cache policy bypass")
    q = requests[0]
    alt = reader._request(("กลุ่ม", "เขต"), rag.MODES["lexical"], 2)
    mixed = execute((q, alt))
    require(
        [m.hit for m in mixed.members] == [True, False]
        and mixed.scans[0].members == (1,)
        and mixed.members[1].receipt == run.record(index, alt)[1],
        "mixed hit and miss",
    )
    for other in (replace(q, k=1), replace(q, want_text=False)):
        require(not execute((other,)).members[0].hit, "request digest drift")
    for fields in (
        dict(user="other"),
        dict(org="other"),
        dict(purpose="train"),
        dict(rows=()),
        dict(at=2),
    ):
        refuse(execute, (q, replace(q, admission=replace(q.admission, **fields))))
    outside = rag_checks.reader(reg, pub, lambda: clock[0], user="outside")
    denied = outside._request(pair, rag.MODES["lexical"], 2)
    empty = service.lookup_many(run, outside.index, (denied,), native=native, cache=cache).members[
        0
    ]
    require(not empty.hit and not empty.result.matches and empty.share == 0, "leaked denied row")
    execute()
    require(all(m.hit for m in execute().members), "cache refill")
    original_get = cache.get

    def expire(*args):
        rank = original_get(*args)
        require(rank is not None, "expiry probe missed cache")
        clock[0] = 62
        return rank

    with patch.object(cache, "get", side_effect=expire):
        refuse(execute, (q,))
    clock[0] = 1
    new = replace(binding.epoch, tokenizer=digest(b"new tokenizer"))
    run.publication.publish(binding.epoch, new)
    refuse(execute)
    fresh = el.Execution(run.publication, Binding(new, ExecutionScope()))
    refuse(
        service.lookup_many,
        fresh,
        index,
        requests,
        native=native,
        cache=cache,
        reads=(expected[0][1].certificate,),
    )
    changed = execute(live=fresh)
    require(
        all(
            not item.hit
            and item.receipt.lookup_der == old.lookup_der
            and item.receipt.certificate != old.certificate
            for item, (_, old) in zip(changed.members, expected, strict=True)
        ),
        "cache crossed epoch",
    )
    reg.apply([dict(op="revoke", org="team", source="file", at=2)], base=reg.current())
    refuse(execute, requests, fresh)


def check(directory):
    native = l.native.load_kernels()
    _kernels(native)
    _sparse(native)
    _service(directory, native)

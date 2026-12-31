"""AIS-3 ties, isolation, exact byte allocation and expectation pricing."""

from dataclasses import replace
from fractions import Fraction

from bcir.gem import batch
from bcir.kbcir import query as ir
from bcir.kbcir.expectation import BranchProfile
from bcir.kbcir.query_cache import Price, ResultCache, measure
from bcir.tests.test_query_program import HOST, UNITS, query, run, space
from bcir.tests.test_knowledge_epoch import fixture, reject


def test_batch_masks_ties_and_exact_split():
    q = query()
    members = [replace(q, selection=ir.Selection(5, r)) for r in ((0, 1, 2), (1, 2, 4), (2,), ())]
    r = batch.execute(members, HOST, "EXACTNESS", UNITS)
    assert [x.matches for x in r.ranks] == [run(x) for x in members]
    assert r.ranks[1].matches == ((2, 9), (1, 16))
    assert r.shares == (Fraction(11, 3), Fraction(11, 3), Fraction(2, 3), 0)
    assert r.scans[0].rows == 4 and r.scans[0].solo_rows == 7
    assert r.bytes_read == sum(r.shares) == 8
    assert batch.execute(members[::-1], HOST, "EXACTNESS", UNITS).ranks == r.ranks[::-1]
    reject(lambda: batch.execute([], HOST, "EXACTNESS", UNITS))
    reject(lambda: batch.execute([q], HOST, "LATENCY", UNITS))
    reject(lambda: batch.execute([q] * 65, HOST, "EXACTNESS", UNITS))
    reject(lambda: batch.execute([q, replace(q, k=0)], HOST, "EXACTNESS", UNITS))


def test_batch_shared_sums_and_shortlists():
    q = query()
    two = (*q.spaces, space((0, 1, 4, -4, 2), 2))
    add = replace(q, spaces=two, fusion="sum")
    rerank = replace(q, spaces=two, fusion="cascade", k=1, breadth=2)
    members = (q, add, rerank, replace(rerank, breadth=3))
    r = batch.execute(members, HOST, "EXACTNESS", UNITS)
    assert tuple(x.matches for x in r.ranks) == tuple(map(run, members))
    assert r.ranks[2].shortlist == (2, 3)
    assert r.ranks[3].shortlist == (1, 2, 3)
    assert len(r.scans) == 3 and r.bytes_read == 18 and sum(r.shares) == 18
    # Two matrices with the same provider and generation but different content.
    other = replace(q, spaces=(two[-1],))
    r = batch.execute([q, other], HOST, "EXACTNESS", UNITS)
    assert len(r.scans) == 2 and r.ranks[-1].matches == run(other)


def test_cache_expected_cost_and_identity():
    epoch = fixture()
    p = Price(100, 10, 5, 20)
    profile = measure([b"a", b"b", b"a", b"c"], 2)
    assert profile.counts == {"hit": (1, 4)}
    assert p.expected(profile) == Fraction(405, 4)
    assert not p.admit(profile)
    assert p.admit(BranchProfile({"hit": (1, 2)}))
    assert not Price(30, 10, 0, 10).admit(BranchProfile({"hit": (1, 2)}))
    reject(lambda: p.admit(BranchProfile({})))
    reject(lambda: Price(-1, 0, 0, 0))
    reject(lambda: measure([], 1))
    assert measure([b"a", b"b", b"a", b"c", b"b"], 2).counts == {"hit": (1, 5)}
    cache = ResultCache(1, BranchProfile({"hit": (1, 1)}))
    a, b = b"a" * 32, b"b" * 32
    rank = batch.Rank(((1, 4),))
    cache.put(epoch, a, p, rank)
    assert cache.get(epoch, a, p) == rank
    assert cache.get(epoch, b, p) is None
    assert cache.get(replace(epoch, tokenizer=b"T" * 32), a, p) is None
    cache.put(epoch, b, p, rank)
    assert cache.get(epoch, a, p) is None
    assert cache.get(epoch, b, Price(2, 2, 1, 5)) is None
    assert cache.get(epoch, b, p) == rank

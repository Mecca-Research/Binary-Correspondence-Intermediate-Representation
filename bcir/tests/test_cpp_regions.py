"""PORT-6: the hosted C++ solver library's typed regions (`kbcir.regions`, with `kbcir.polyhedral`), at parity.

N5 of the native port audit (`docs/research/BCIR_NATIVE_PORT_AUDIT_2026-11-09.md`, CXX3):
`runtime/cpp/bcir_regions.cpp` behind `bcir_regions.h` is G6's region graph, G23/G24's dataflow regions (modelled by
the library's own dataflow solver), G30's depth-two nest model, `verify_region` and the cost interface's floors.

What holds it here:

- **Parity on the graph.** The example programs, the sweep's general fixture, generated and random modules, the
  dataflow corpus and generated SDF and timed graphs, generated nests, phases whose runs meet every kind against every
  other, and every affine and nest refusal by name beside an affine claim (each bound met at its edge): partitioned by
  the driver and by `region_graph` into the same regions -- kinds, refusals, claims, access maps, dependences, nest
  models, firings and cycle times -- in the same order. Two checks share nothing with either: the regions' claims, read
  in order, are the module's in flatten order (the expansion is the identity), and every generated nest's dependences
  and legality are those an enumeration of every pair of its instances finds (`nest_fixtures.reference`).
- **Parity on the verifier.** Each recognized region, then forgeries of it -- another phase, a claim dropped, doubled,
  moved or from another phase, another kind, another refusal, a map, a dependence, a nest's legality or distance, a
  firing count, a cycle time, a timed model called sdf -- judged by the driver and by `verify_region`, every problem
  named as a bit of the same mask; every bit is met.
- **Parity on the floors.** Every claim's floor under its predecessor, every region's floor, every dataflow region's
  iteration floor and the module's, under two targets, every policy and a cool and a hot Theta, over the offer
  `fused_candidates` makes.
- **The facade's contracts** run in `test_regions` itself: the oracle's worked regions pinned, every refusal of its
  own (INVALID, CAPACITY, OFFER, RANGE), determinism and every allocation refused in turn.

Skips cleanly where no C++23 compiler is visible (the quick tier hides the host's) or outside a source checkout.
"""

from __future__ import annotations

import os
import random
import subprocess
import tempfile
from dataclasses import replace

from bcir.examples import PROGRAMS
from bcir.kbcir import TARGETS
from bcir.kbcir.cost import Theta
from bcir.kbcir.differential import gen_module
from bcir.kbcir.realize import _flatten, fused_candidates
from bcir.kbcir.regions import (
    REFUSALS,
    REGION_KINDS,
    claim_floor,
    iteration_floor,
    module_floor,
    region_floor,
    region_graph,
    verify_region,
)
from bcir.kbcir.weights import POLICIES, weights
from bcir.model import Claim, Lane, LoopNest, Module, Opcode, Phase, Resource, StrideClass
from bcir.model.graph import topological_phase_ids
from bcir.tests import dataflow_fixtures as fx
from bcir.tests import nest_fixtures as nx
from bcir.tests.handoff_fixtures import cxx_compiler
from bcir.tests.sweep_fixtures import general_fixture, random_module

_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", ".."))
_C = os.path.join(_ROOT, "runtime", "c")
_CPP = os.path.join(_ROOT, "runtime", "cpp")
# the harness and the library it links: seam_tests/test_regions's closure in runtime/manifest.json (bcir_solver: the
# regions and the dataflow solver they model their runs with)
_SOURCES = ("test_regions.cpp", "bcir_regions.cpp", "bcir_dataflow.cpp")
_FLAGS = ("-std=c++23", "-O2", "-Wall", "-Wextra", "-Wpedantic", "-Werror")
_CXX = cxx_compiler()  # None in the quick tier, which hides the host's compilers

_HAZARD = {"unique": 0, "atomic": 1, "barriered": 2}
_I64 = (-(2**63), 2**63 - 1)
_UNKNOWN_REFUSAL = 99  # no refusal the oracle names

# The verifier's problems, by the words `verify_region` opens each with, as the driver's mask names them.
_PHASE, _CLAIM, _ORDER, _NOT_AFFINE, _MAPS, _DEPS, _CARRIES, _MODEL, _KIND, _REFUSAL = (
    1 << k for k in range(10)
)
_PROBLEMS = (
    ("phase ", _PHASE),
    ("a region claim is not in its phase", _CLAIM),
    ("region claims are not consecutive", _ORDER),
    ("claim ", _NOT_AFFINE),
    ("access maps are not", _MAPS),
    ("dependences are not", _DEPS),
    ("an affine region carries", _CARRIES),
    ("a dataflow region holds a claim that declares no stream", _KIND),
    ("a dataflow region carries", _CARRIES),
    ("the claims are not a dataflow region", _KIND),
    ("a timed region is homogeneous", _KIND),
    ("the timed model is not", _MODEL),
    ("a homogeneous region with every latency declared is a timed region", _KIND),
    ("the sdf model is not", _MODEL),
    ("a nest region is one claim", _KIND),
    ("a nest region carries", _CARRIES),
    ("the nest model is not", _MODEL),
    ("the claim is not a nest region", _KIND),
    ("an opaque region carries", _CARRIES),
    ("unknown refusal", _REFUSAL),
    ("an opaque region of stream claims names no refusal", _REFUSAL),
    ("an opaque region of a declared nest names no", _REFUSAL),
)


def _build(tmp: str) -> str | None:
    """`test_regions` built as the gate builds it, or None without a C++ compiler or a source checkout."""
    from bcir.tests.run_all import _is_source_checkout

    if _CXX is None or not _is_source_checkout():
        return None
    exe = os.path.join(tmp, "test_regions" + (".exe" if os.name == "nt" else ""))
    argv = [_CXX, *_FLAGS, "-I", _C, "-I", _CPP]
    argv += [os.path.join(_CPP, s) for s in _SOURCES] + ["-o", exe]
    try:
        built = subprocess.run(argv, capture_output=True, text=True, timeout=600)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise AssertionError(f"test_regions did not build: {exc}") from exc
    assert built.returncode == 0, f"test_regions did not build:\n{built.stderr[-3000:]}"
    return exe


# --- the driver's words ---------------------------------------------------------------------------------------------


def _words(*xs) -> str:
    return " ".join(str(int(x)) for x in xs)


def _refusal(name: str) -> int:
    if not name:
        return 0
    return REFUSALS.index(name) + 1 if name in REFUSALS else _UNKNOWN_REFUSAL


def _latency(c: Claim) -> int:
    return c.timing.latency_cycles if c.timing is not None else 0


def _claim_words(c: Claim) -> str:
    out = [
        _words(
            c.id,
            c.lane,
            c.stride_class,
            _HAZARD[c.hazard],
            c.dynamic,
            c.volatile,
            c.count,
            c.stride_k,
        )
    ]
    out.append(_words(c.offset, _latency(c), len(c.rd), *c.rd, len(c.wr), *c.wr))
    if c.stream is None:
        out.append("0")
    else:
        s = c.stream
        out.append("1")
        for ports in (s.consume, s.produce):
            out.append(_words(len(ports)))
            out += [_words(rid, len(rates), *rates) for rid, rates in ports]
        out.append(_words(len(s.initial), *(x for pair in s.initial for x in pair)))
    if c.nest is None:
        out.append("0")
    else:
        out.append(
            _words(
                1, *c.nest.extents, len(c.nest.maps), *(x for entry in c.nest.maps for x in entry)
            )
        )
    return " ".join(out)


def module_words(m: Module) -> str:
    pmap = m.phase_map()
    out = [_words(len(m.resources), *(x for rid, r in m.resources.items() for x in (rid, r.count)))]
    order = topological_phase_ids(m)
    out.append(_words(len(order)))
    for pid in order:
        claims = pmap[pid].claims
        out.append(_words(pid, len(claims)))
        out += [_claim_words(c) for c in claims]
    return " ".join(out)


def _model_words(model) -> str:
    kind = type(model).__name__
    if model is None:
        return "0"
    if kind == "NestModel":
        deps = [
            (d.rid, ("flow", "anti", "output").index(d.kind), *d.distance)
            for d in model.dependences
        ]
        flags = (
            model.interchange_legal,
            model.tiling_legal,
            model.outer_parallel,
            model.inner_parallel,
        )
        return "n " + _words(*flags, len(deps), *(x for d in deps for x in d))
    if kind == "SdfModel":
        return "s " + _words(len(model.firings), *(x for pair in model.firings for x in pair))
    assert kind == "TimedModel", kind
    firings = model.sdf.firings
    cycle = model.cycle_time
    return "t " + _words(
        cycle.numerator, cycle.denominator, len(firings), *(x for pair in firings for x in pair)
    )


def region_text(r) -> str:
    """A region in the driver's words: its kind, refusal and phase, its claims, maps, dependences and model."""
    maps = [
        (m.claim_id, m.rid, ("read", "write").index(m.mode), m.offset, m.stride, m.count)
        for m in r.maps
    ]
    deps = [
        (d.producer, d.consumer, d.rid, ("raw", "war", "waw").index(d.kind), d.distance)
        for d in r.dependences
    ]
    return " ".join(
        [
            r.kind,
            _words(_refusal(r.refusal), r.phase_id, len(r.claim_ids), *r.claim_ids),
            _words(len(maps), *(x for m in maps for x in m)),
            _words(len(deps), *(x for d in deps for x in d)),
            _model_words(r.model),
        ]
    )


def _ints(value) -> list:
    """Every integer a module's carried fields hold, for the range check."""
    if isinstance(value, (tuple, list)):
        return [x for v in value for x in _ints(v)]
    return [value]


def _carried(m: Module) -> bool:
    """A module the driver's words can carry: every carried field an integer of 64 bits, the hazards the model's,
    every id once -- and one the oracle partitions (it never raises)."""
    claims = [c for ph in m.phases for c in ph.claims]
    ids = [c.id for c in claims]
    if len(set(ids)) != len(ids) or len({ph.phase_id for ph in m.phases}) != len(m.phases):
        return False
    values = [ph.phase_id for ph in m.phases] + [
        x for rid, r in m.resources.items() for x in (rid, r.count)
    ]
    for c in claims:
        if c.hazard not in _HAZARD:
            return False
        values += [c.id, c.count, c.stride_k, c.offset, _latency(c), *c.rd, *c.wr]
        if c.stream is not None:
            s = c.stream
            if any(not isinstance(item, tuple) or len(item) != 2 for item in s.initial):
                return False
            values += _ints(s.consume) + _ints(s.produce) + _ints(s.initial)
        if c.nest is not None:
            n = c.nest
            if len(n.extents) != 2 or any(len(e) != 4 for e in n.maps):
                return False
            values += _ints(n.extents) + _ints(n.maps)
    if any(type(v) is not int or not _I64[0] <= v <= _I64[1] for v in values):
        return False
    try:
        region_graph(m)
    except Exception:  # noqa: BLE001 - a module the oracle refuses to partition has no answer to compare
        return False
    return True


def _mask(problems: list[str]) -> int:
    mask = 0
    for text in problems:
        bits = [bit for prefix, bit in _PROBLEMS if text.startswith(prefix)]
        assert len(bits) == 1, text
        mask |= bits[0]
    return mask


# --- the corpus -----------------------------------------------------------------------------------------------------


def _modules() -> list[Module]:
    out = [build() for _name, build in sorted(PROGRAMS.items())]
    out.append(general_fixture(2, 3))
    out += [gen_module(random.Random(seed)) for seed in range(40)]
    out += [random_module(seed) for seed in range(40)]
    out += [m for _n, m, _w, _why in fx.corpus()]
    out += [fx.module_of(fx.random_sdf(random.Random(s))) for s in range(120)]
    out += [fx.module_of(fx.random_timed(random.Random(s))[0]) for s in range(120)]
    out += [nx.random_nest(seed) for seed in range(160)]
    out += _mixed(90)
    out += _refusals()
    return [m for m in out if _carried(m)]


def _mixed(count: int) -> list[Module]:
    """Phases whose runs meet every kind against every other: claims of the generated nests, dataflow graphs and
    affine modules interleaved in one phase, renumbered."""
    rng = random.Random(41)
    pools = [
        [c for m in (nx.random_nest(s) for s in range(40)) for ph in m.phases for c in ph.claims],
        [c for s in range(40) for c in fx.random_sdf(random.Random(s))],
        [c for m in (random_module(s) for s in range(10)) for ph in m.phases for c in ph.claims],
    ]
    out = []
    for k in range(count):
        claims = []
        for j in range(rng.randrange(3, 9)):
            pool = rng.choice(pools)
            claims.append(replace(rng.choice(pool), id=1000 + j))
        m = Module(name=f"mixed{k}")
        rids = {r for c in claims for r in (*c.rd, *c.wr)}
        rids |= {r for c in claims if c.nest for r, *_ in c.nest.maps}
        for rid in sorted(rids):
            m.add_resource(Resource(rid=rid, shape=(rng.choice((64, 256, 1024)),)))
        m.add_phase(Phase(phase_id=0, deps=(), claims=claims))
        out.append(m)
    return out


def _refusals() -> list[Module]:
    """Every affine refusal by name, each beside an affine claim, and each nest bound at its edge."""
    base = Claim(id=1, opcode=Opcode.ADD, rd=(1,), wr=(2,), count=8)
    forms = [
        {"dynamic": True},
        {"volatile": True},
        {"hazard": "barriered"},
        {"hazard": "atomic"},
        {"lane": Lane.A},
        {"lane": Lane.GGG},
        {"stride_class": StrideClass.RANDOM},
        {"stride_class": StrideClass.CACHELINE},
        {"lane": Lane.UX},
        {"stride_class": StrideClass.TILE},
        {"lane": Lane.T},
        {"lane": Lane.H},
        {"count": 0},
        {"stride_k": 0},
        {"offset": -1},
        {"count": 300},
        {"rd": (9,)},
        {"stride_class": StrideClass.STRIDED, "stride_k": 40},
        {
            "stride_class": StrideClass.UNIT,
            "stride_k": 3,
        },  # a unit claim steps by one whatever its stride_k
        {"stride_class": StrideClass.SCALAR, "stride_k": 5},
        {"count": 257},  # its last element the resource's end: past it
        {"count": 256},  # its last element the resource's last: inside
        {"nest": LoopNest((2, 2), ((1, 0, 2, 1),))},  # a map short
        {"nest": LoopNest((2, 2), ((2, 0, 2, 1), (2, 0, 2, 1)))},  # a map of another resource
        {
            "nest": LoopNest((2, 2), ((1, 0, 2, 1), (2, 253, 2, 1)))
        },  # its last element the resource's end: past it
        {
            "nest": LoopNest((2, 2), ((1, 0, 2, 1), (2, 252, 2, 1)))
        },  # its last element the resource's last
        {
            "nest": LoopNest((2, 2), ((1, 0, -1, 1), (2, 0, 2, 1)))
        },  # its first element one below the resource
        {
            "nest": LoopNest((2, 2), ((1, 1, -1, 1), (2, 0, 2, 1)))
        },  # its first element the resource's first
        {"nest": LoopNest((2, 2), ((1, 0, 2, 0), (2, 0, 0, 1)))},  # a column stride of 0
        {
            "nest": LoopNest((0, 2), ((1, 0, 0, 1), (2, 0, 0, 1)))
        },  # no row (every map inside its resource)
        {"nest": LoopNest((2, 0), ((1, 0, 1, 0), (2, 0, 1, 0)))},  # no column
        {
            "nest": LoopNest((2, 2), ((1, 0, 2, 1), (2, 0, 2, 1), (2, 0, 2, 1)))
        },  # a map more than the operands
        {
            "rd": (9,),
            "nest": LoopNest((2, 2), ((9, 0, 2, 1), (2, 0, 2, 1))),
        },  # a resource the module lacks
        # NEST_LIMIT's iterations, and one row past them (two reads: no pair of accesses to analyse)
        {"rd": (1, 2), "wr": (), "nest": LoopNest((64, 64), ((1, 0, 0, 0), (2, 0, 0, 0)))},
        {"rd": (1, 2), "wr": (), "nest": LoopNest((65, 64), ((1, 0, 0, 0), (2, 0, 0, 0)))},
    ]
    out = []
    for k, change in enumerate(forms):
        m = Module(name=f"refusal{k}")
        for rid in (1, 2, 3):
            m.add_resource(Resource(rid=rid, shape=(256,)))
        claims = [
            replace(base, id=10),
            replace(base, id=11, **change),
            replace(base, id=12, offset=4),
        ]
        m.add_phase(Phase(phase_id=0, deps=(), claims=claims))
        out.append(m)
    # a refused nest stands alone: the opaque claims after it start their own run, whatever they are refused for
    m = Module(name="refused-nest-then-opaque")
    for rid in (1, 2, 3):
        m.add_resource(Resource(rid=rid, shape=(256,)))
    short = LoopNest((2, 2), ((1, 0, 2, 1),))
    claims = [
        replace(base, id=10, nest=short),
        replace(base, id=11, dynamic=True),
        replace(base, id=12, dynamic=True),
    ]
    m.add_phase(Phase(phase_id=0, deps=(), claims=claims))
    out.append(m)
    # every actor timed but a rate of 2: a multirate graph is sdf, never timed
    producer = fx.actor(1, wr=(100,), produce=((100, (2,)),), latency=3)
    consumer = fx.actor(2, rd=(100,), consume=((100, (1,)),), latency=2)
    out.append(fx.module_of([producer, consumer], name="timed-multirate"))
    # a stream claim that also declares a nest is a dataflow actor: the stronger model is the stream's
    producer = replace(
        fx.actor(1, wr=(100,), produce=((100, (1,)),)), nest=LoopNest((1, 1), ((100, 0, 0, 0),))
    )
    consumer = fx.actor(2, rd=(100,), consume=((100, (1,)),))
    out.append(fx.module_of([producer, consumer], name="stream-with-nest"))
    return out


def _forgeries(region, module: Module, rng: random.Random) -> list:
    """A recognized region, then forgeries of it."""
    out = [region]
    other = [c.id for ph in module.phases if ph.phase_id != region.phase_id for c in ph.claims]
    ids = list(region.claim_ids)
    out.append(replace(region, phase_id=region.phase_id + 1000))
    if len(ids) > 1:
        out.append(replace(region, claim_ids=tuple(ids[1:])))
        out.append(replace(region, claim_ids=tuple(reversed(ids))))
    out.append(replace(region, claim_ids=(*ids, ids[0])))
    if other:
        out.append(replace(region, claim_ids=(*ids, rng.choice(other))))
    out.append(replace(region, claim_ids=(*ids, 987654)))
    for kind in REGION_KINDS:
        if kind != region.kind:
            out.append(replace(region, kind=kind))
    out.append(replace(region, refusal=rng.choice(REFUSALS)))
    out.append(replace(region, refusal=""))
    out.append(replace(region, refusal="no-such-refusal"))
    if region.maps:
        k = rng.randrange(len(region.maps))
        maps = list(region.maps)
        out.append(replace(region, maps=tuple(maps[:k] + maps[k + 1 :])))
        maps[k] = replace(maps[k], offset=maps[k].offset + 1)
        out.append(replace(region, maps=tuple(maps)))
    if region.dependences:
        deps = list(region.dependences)
        deps[0] = replace(deps[0], distance=deps[0].distance + 1)
        out.append(replace(region, dependences=tuple(deps)))
        out.append(replace(region, dependences=tuple(deps[1:])))
    if region.kind == "nest":
        m = region.model
        out.append(replace(region, model=replace(m, interchange_legal=not m.interchange_legal)))
        out.append(replace(region, model=replace(m, inner_parallel=not m.inner_parallel)))
        out.append(replace(region, model=None))
        if m.dependences:
            d0 = m.dependences[0]
            moved = replace(d0, distance=(d0.distance[0], d0.distance[1] + 1))
            out.append(replace(region, model=replace(m, dependences=(moved, *m.dependences[1:]))))
    if region.kind == "sdf":
        fir = list(region.model.firings)
        fir[0] = (fir[0][0], fir[0][1] + 1)
        out.append(replace(region, model=replace(region.model, firings=tuple(fir))))
        out.append(replace(region, model=None))
    if region.kind == "timed":
        tm = region.model
        out.append(replace(region, kind="sdf", model=tm.sdf))  # its untimed half, called sdf
        out.append(replace(region, model=tm.sdf))  # and called timed
        out.append(replace(region, model=replace(tm, cycle_time=tm.cycle_time + 1)))
        fir = list(tm.sdf.firings)
        fir[0] = (fir[0][0], fir[0][1] + 1)
        out.append(replace(region, model=replace(tm, sdf=replace(tm.sdf, firings=tuple(fir)))))
    return out


# --- the cases ------------------------------------------------------------------------------------------------------


def _graph_cases(modules) -> list:
    cases = []
    for m in modules:

        def oracle(m=m):
            return "ok " + ";".join(region_text(r) for r in region_graph(m).regions)

        cases.append((f"graph {module_words(m)}", oracle))
    return cases


def _verify_cases(modules, rng: random.Random) -> list:
    cases = []
    for m in modules:
        words = module_words(m)
        for region in region_graph(m).regions:
            for forged in _forgeries(region, m, rng):

                def oracle(forged=forged, m=m):
                    return f"ok {_mask(verify_region(forged, m))}"

                cases.append((f"verify {words} | {region_text(forged)}", oracle))
    return cases


def _offer_words(m: Module, cand_map) -> str:
    out = []
    for _pid, c in _flatten(m):
        cands = cand_map[c.id]
        out.append(_words(len(cands)))
        out += [_words(*cand.base.v, cand.width, len(cand.reads), *cand.reads) for cand in cands]
    return " ".join(out)


def _floor_cases(modules) -> list:
    cases = []
    settings = [
        (target, policy, thermal)
        for target in ("x86_avx512", "arm64_sve")
        for policy in sorted(POLICIES)
        for thermal in (0, 70)
    ]
    for k, (m, _j) in enumerate(
        (m, j) for m in modules for j in range(4)
    ):  # each module under four settings
        target, policy_name, thermal = settings[k % len(settings)]
        h, theta, policy = TARGETS[target], Theta(thermal=thermal), POLICIES[policy_name]
        cand_map = fused_candidates(m, h)
        w = [weights(h, theta, pid, policy) for pid in topological_phase_ids(m)]
        words = f"floor {module_words(m)} | {_offer_words(m, cand_map)} | {_words(*(x for v in w for x in v))} | "
        words += _words(thermal)

        def oracle(m=m, h=h, theta=theta, policy=policy, cand_map=cand_map):
            flat = _flatten(m)
            claims = [
                claim_floor(
                    c,
                    flat[i - 1][1] if i else None,
                    cand_map,
                    h,
                    theta,
                    weights(h, theta, pid, policy),
                )
                for i, (pid, c) in enumerate(flat)
            ]
            graph = region_graph(m).regions
            regions = [region_floor(r, m, h, theta, policy, cand_map) for r in graph]
            per = [
                iteration_floor(r, m, h, theta, policy, cand_map)
                if r.kind in ("sdf", "timed")
                else 0
                for r in graph
            ]
            total = module_floor(m, h, theta, policy)
            lists = (",".join(map(str, xs)) for xs in (claims, regions, per))
            return "ok claims={} regions={} iteration={} module={}".format(*lists, total)

        cases.append((words, oracle))
    return cases


def _parity(exe: str, tmp: str, cases: list) -> list[str]:
    path = os.path.join(tmp, "cases.txt")
    with open(path, "w", encoding="ascii") as fh:
        fh.writelines(words + "\n" for words, _ in cases)
    run = subprocess.run([exe, path], capture_output=True, text=True, timeout=1800)
    assert run.returncode == 0, run.stderr[-2000:]
    got = run.stdout.splitlines()
    want = [oracle() for _, oracle in cases]
    for k, (g, w) in enumerate(zip(got, want)):
        assert g == w, (k, cases[k][0][:300], g[:300], w[:300])
    assert len(got) == len(want), (len(got), len(want))
    return got


# --- the tests ------------------------------------------------------------------------------------------------------


def test_the_cpp_regions_are_the_oracles():
    with tempfile.TemporaryDirectory() as tmp:
        exe = _build(tmp)
        if exe is None:
            return
        modules = _modules()
        assert len(modules) > 600, len(modules)
        got = _parity(exe, tmp, _graph_cases(modules))
        regions = [[r.split() for r in line[3:].split(";") if r] for line in got]
        kinds = {r[0] for line in regions for r in line}
        assert kinds == set(REGION_KINDS), kinds
        refusals = {int(r[1]) for line in regions for r in line}
        # every refusal but `stride`, which the model's six stride classes never reach, and `iteration-budget`
        assert refusals >= set(range(1, 17)) - {REFUSALS.index("stride") + 1}, sorted(refusals)
        for m, line in zip(modules, regions):
            # the expansion is the identity: the regions' claims, in order, are the module's in flatten order
            claims = [int(x) for r in line for x in r[4 : 4 + int(r[3])]]
            assert claims == [c.id for _pid, c in _flatten(m)], m.name
        nests = 0
        for m in (nx.random_nest(seed) for seed in range(160)):
            (region,) = region_graph(m).regions
            if region.kind != "nest":
                continue
            deps, interchange, tiling, outer, inner = nx.reference(m)
            words = _parity(
                exe, tmp, [(f"graph {module_words(m)}", lambda r=region: "ok " + region_text(r))]
            )[0]
            model = words.split(" n ", 1)[1].split()
            flags, n = [bool(int(x)) for x in model[:4]], int(model[4])
            quads = [model[5 + 4 * k : 9 + 4 * k] for k in range(n)]
            found = {
                (int(rid), ("flow", "anti", "output")[int(kind)], (int(di), int(dj)))
                for rid, kind, di, dj in quads
            }
            assert found == deps and flags == [interchange, tiling, outer, inner], m.name
            nests += 1
        assert nests > 100, nests


def test_the_cpp_verifier_is_the_oracles():
    with tempfile.TemporaryDirectory() as tmp:
        exe = _build(tmp)
        if exe is None:
            return
        rng = random.Random(43)
        modules = [m for k, m in enumerate(_modules()) if k % 3 == 0]
        got = _parity(exe, tmp, _verify_cases(modules, rng))
        masks = {int(line.split()[1]) for line in got}
        assert 0 in masks
        for bit in range(10):
            assert any(mask & (1 << bit) for mask in masks), bit


def test_the_cpp_floors_are_the_oracles():
    with tempfile.TemporaryDirectory() as tmp:
        exe = _build(tmp)
        if exe is None:
            return
        modules = [m for k, m in enumerate(_modules()) if k % 4 == 0]
        got = _parity(exe, tmp, _floor_cases(modules))
        assert all(line.startswith("ok ") for line in got)
        assert any(line.split("iteration=")[1].split()[0].strip("0,") for line in got), (
            "no dataflow region with an iteration floor"
        )


def test_the_cpp_contracts_hold():
    with tempfile.TemporaryDirectory() as tmp:
        exe = _build(tmp)
        if exe is None:
            return
        run = subprocess.run([exe], capture_output=True, text=True, timeout=600)
        assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-2000:]
        assert run.stdout.strip() == "test_regions: OK", run.stdout

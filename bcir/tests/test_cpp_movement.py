"""PORT-6: the hosted C++ solver library's data movement (`kbcir.movement`), at parity.

N5 of the native port audit (`docs/research/BCIR_NATIVE_PORT_AUDIT_2026-11-09.md`, CXX3):
`runtime/cpp/bcir_movement.cpp` behind `bcir_movement.h` is G8's checked transformation -- the route, the spec's
digest, the single pass that builds M', the capacity loop, the laws MV1-MV11 and the planner's search.

What holds it here:

- **Parity on the transform.** `transform` over the movement corpus (`movement_fixtures`) and generated modules
  under generated specs: every choice of sites, remats, compressed transfers and forced evictions, M''s phases with
  their roles and dependences, every claim (an original, a move or a remat) with its operands, domain and count,
  every copy, every move with its route, kind, coherence, version, size, producer, codec and certificate, and every
  window; a refusal by the reason the oracle's ValueError gives and what it names. The words also pin what the header
  promises of M': an original claim is its source with operands and domain replaced, a remat its producer, a move
  the one claim a hop, a copy its logical resource renamed into its bank.
- **Parity on the capacity loop.** `price`'s first half -- the Belady evictions one at a time -- over the same
  choices, the forced evictions it ran under included, and its three refusals.
- **Parity on the laws.** `verify_movement` over the plans the oracle mints (`execution_plan_of`) and forgeries of
  each -- a hash, an edge's every field, a lifetime, a claim, a phase, a resource -- every finding by its law, the
  message it stands for and the integers that message carries, in the oracle's order.
- **Parity on the planner.** `plan_movement` over the corpus and generated modules, exact and greedy, every
  baseline: the search is the library's, the prices the oracle's own (`price`'s second half, `standalone_cost`,
  `_transfer_units`), recorded from the oracle's run and served to the library from a table it may only read.
- **The facade's contracts** run in `test_movement` itself.

Skips cleanly where no C++23 compiler is visible (the quick tier hides the host's) or outside a source checkout.
"""

from __future__ import annotations

import os
import random
import re
import subprocess
import tempfile
from dataclasses import fields, replace

from bcir.gem.execution_plan import MOVE_KINDS
from bcir.kbcir import movement as mv
from bcir.kbcir.movement import (
    DEFAULT_BUDGET,
    MOVE_PREFIX,
    MovementSpec,
    copy_intervals,
    execution_plan_of,
    plan_movement,
    site_choices,
    transform,
    verify_movement,
)
from bcir.kbcir.provenance import digest_of
from bcir.model import Claim, Domain, Lane, Module, Opcode, Phase, Resource, StrideClass
from bcir.tests import movement_fixtures as mf
from bcir.tests.handoff_fixtures import compiler, cxx_compiler

_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", ".."))
_C = os.path.join(_ROOT, "runtime", "c")
_CPP = os.path.join(_ROOT, "runtime", "cpp")
# the harness and the library it links: seam_tests/test_movement's closure in runtime/manifest.json (bcir_solver, and
# the runtime's one SHA-256 from bcir_base)
_SOURCES = ("test_movement.cpp", "bcir_movement.cpp")
_C_SOURCES = ("bcir_sha256.c",)
_FLAGS = ("-std=c++23", "-O2", "-Wall", "-Wextra", "-Wpedantic", "-Werror")
_CXX = cxx_compiler()  # None in the quick tier, which hides the host's compilers
_CC = compiler()

_HAZARD = {"unique": 0, "atomic": 1, "barriered": 2}
_CLASS = {"immutable": 0, "recomputable": 1, "mutable": 2}
_KIND = {k: i for i, k in enumerate(MOVE_KINDS)}
_COHERENCE = {"none": 0, "writeback": 1}
_ROLE = {"main": 0, "in": 1, "out": 2, "final": 3}
_UNKNOWN = 99  # a kind or coherence the plan may carry that is none of the oracle's
_NONE = -(2**63)  # the ABI's spelling of the oracle's None among a finding's integers


def _build(tmp: str) -> str | None:
    """`test_movement` built as the gate builds it, or None without the compilers or a source checkout."""
    from bcir.tests.run_all import _is_source_checkout

    if _CXX is None or _CC is None or not _is_source_checkout():
        return None
    objects = []
    for source in _C_SOURCES:
        obj = os.path.join(tmp, source + ".o")
        argv = [_CC, "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-I", _C, "-c"]
        argv += [os.path.join(_C, source), "-o", obj]
        built = subprocess.run(argv, capture_output=True, text=True, timeout=600)
        assert built.returncode == 0, f"{source} did not build:\n{built.stderr[-3000:]}"
        objects.append(obj)
    exe = os.path.join(tmp, "test_movement" + (".exe" if os.name == "nt" else ""))
    argv = [_CXX, *_FLAGS, "-I", _C, "-I", _CPP]
    argv += [os.path.join(_CPP, s) for s in _SOURCES] + objects + ["-o", exe]
    try:
        built = subprocess.run(argv, capture_output=True, text=True, timeout=600)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise AssertionError(f"test_movement did not build: {exc}") from exc
    assert built.returncode == 0, f"test_movement did not build:\n{built.stderr[-3000:]}"
    return exe


def _drive(exe: str, tmp: str, lines: list[str]) -> list[str]:
    path = os.path.join(tmp, "cases.txt")
    with open(path, "w", encoding="ascii") as f:
        f.write("\n".join(lines) + "\n")
    run = subprocess.run([exe, path], capture_output=True, text=True, timeout=1800)
    assert run.returncode == 0, run.stderr[-3000:]
    out = run.stdout.splitlines()
    assert len(out) == len(lines), (len(out), len(lines))
    return out


# --- the driver's words ---------------------------------------------------------------------------------------------


def _hex(text: str) -> str:
    octets = text.encode("utf-8")
    return octets.hex() if octets else "-"


def _rest(obj, modeled) -> str:
    """The caller's spelling of every compared field the records do not model: equal objects spell it alike."""
    return _hex(
        repr(
            tuple(
                (f.name, getattr(obj, f.name))
                for f in fields(obj)
                if f.compare and f.name not in modeled
            )
        )
    )


_RES = {"rid", "domain", "elem_bytes", "shape", "layout", "align", "map_gen", "data_gen"}
_CLAIM = {
    "id",
    "opcode",
    "hazard",
    "domain",
    "volatile",
    "dynamic",
    "count",
    "tolerance_ulp",
    "quantized_bits",
    "op",
}
_CLAIM |= {"rd", "wr"}
_PHASE = {"phase_id", "deps", "claims"}
_MODULE = {"resources", "phases"}


def _module_words(m: Module) -> list:
    out: list = [len(m.resources)]
    for r in m.resources.values():
        out += [r.rid, int(r.domain), r.count, r.elem_bytes, r.align, r.map_gen, r.data_gen]
        out += [_hex(repr((r.shape, r.layout))), _rest(r, _RES)]
    out.append(_rest(m, _MODULE))
    out.append(len(m.phases))
    for ph in m.phases:
        out += [ph.phase_id, len(ph.deps), *ph.deps, _rest(ph, _PHASE), len(ph.claims)]
        for c in ph.claims:
            out += [
                c.id,
                int(c.opcode),
                _HAZARD.get(c.hazard, 9),
                int(c.domain),
                int(c.volatile),
                int(c.dynamic),
            ]
            out += [c.count, c.tolerance_ulp, c.quantized_bits, _hex(c.op)]
            out += [len(c.rd), *c.rd, len(c.wr), *c.wr, _rest(c, _CLAIM)]
    return out


def _bank_index(spec: MovementSpec) -> dict:
    return {b.name: i for i, b in enumerate(spec.hardware.banks)}


def _spec_words(spec: MovementSpec) -> list:
    hw, bi = spec.hardware, _bank_index(spec)
    out: list = [_hex(str(hw.digest)), len(hw.banks)]
    for b in hw.banks:
        out += [_hex(b.name), int(Domain[b.domain]), b.allocatable_bytes, b.alignment]
    out.append(len(hw.links))
    for link in hw.links:
        out += [bi[link.source], bi[link.destination], link.latency_ns]
    out.append(len(spec.homes))
    for rid, bank in spec.homes:
        out += [rid, bi[bank]]
    out.append(len(spec.classes))
    for rid, cls in spec.classes:
        out += [rid, _CLASS[cls]]
    out.append(len(spec.codecs))
    for rid, bits in spec.codecs:
        out += [rid, bits]
    out.append(len(spec.sites))
    for cid, banks in spec.sites:
        out += [cid, len(banks), *(bi[b] for b in banks)]
    out += [spec.deadline, len(spec.remat), *spec.remat, spec.max_hops]
    return out


def _choice_words(spec, sites, remat=(), compress=()) -> list:
    bi = _bank_index(spec)
    out: list = []
    if sites is None:
        out += [0, 0]
    else:
        out += [1, len(sites)]
        for cid, bank in sites.items():
            out += [cid, bi[bank]]
    out += [len(remat), *sorted(remat), len(compress), *sorted(compress)]
    return out


def _line(kind: str, *parts) -> str:
    return " ".join([kind, *(str(p) if not isinstance(p, bool) else str(int(p)) for p in parts)])


# --- the oracle's answers, in the driver's words --------------------------------------------------------------------


def _check_mprime(tr) -> None:
    """What the header promises of M', held of the oracle's: an original claim is its source with its operands and
    domain replaced, a remat its producer with its id too, a move the one claim a hop, a copy its logical resource
    renamed into its bank."""
    src = {c.id: c for ph in tr.source.phases for c in ph.claims}
    move_of = tr.move_of
    for ph in tr.module.phases:
        for c in ph.claims:
            m = move_of.get(c.id)
            if m is None:
                assert c == replace(src[c.id], rd=c.rd, wr=c.wr, domain=c.domain), c
            elif m.kind == "rematerialized":
                assert c == replace(src[m.producer], id=c.id, rd=c.rd, wr=c.wr, domain=c.domain), c
            else:
                far = tr.spec.bank_domain(m.src_bank) != tr.spec.bank_domain(m.dst_bank)
                op = f"{MOVE_PREFIX}{'far' if far else 'near'}:{m.src_bank}->{m.dst_bank}"
                want = Claim(
                    id=c.id,
                    opcode=Opcode.ADD,
                    lane=Lane.U,
                    stride_class=StrideClass.UNIT,
                    count=c.count,
                    rd=c.rd,
                    wr=c.wr,
                    op=op,
                    domain=tr.spec.bank_domain(m.dst_bank),
                    bounds="assumed_safe",
                )
                assert c == want, (c, want)
    for rid, res in tr.module.resources.items():
        cp = tr.copies[rid]
        logical = tr.source.resources[cp.logical]
        if cp.episode == 0:
            assert res == logical
        else:
            name = f"{logical.name or f'r{cp.logical}'}@{cp.bank}#{cp.episode}"
            assert res == replace(
                logical, rid=rid, domain=tr.spec.bank_domain(cp.bank), name=name
            ), res


def _transform_words(tr) -> str:
    _check_mprime(tr)
    bi = _bank_index(tr.spec)
    move_of = tr.move_of
    order, writes, reads = mv._accesses(tr.module)
    index = {c.id: i for i, c in enumerate(order)}
    out: list = ["ok"]
    for ph in tr.module.phases:
        role, anchor = tr.roles[ph.phase_id]
        out += ["P", ph.phase_id, _ROLE[role], anchor, len(ph.deps), *ph.deps, len(ph.claims)]
        for c in ph.claims:
            m = move_of.get(c.id)
            if m is None:
                origin, source, far, a, b = 0, c.id, 0, 0, 0
            elif m.kind == "rematerialized":
                origin, source, far, a, b = 2, m.producer, 0, 0, 0
            else:
                origin, source = 1, -1
                far = int(c.op.startswith(MOVE_PREFIX + "far:"))
                a, b = bi[m.src_bank], bi[m.dst_bank]
            out += [
                "C",
                c.id,
                origin,
                source,
                int(c.domain),
                c.count,
                far,
                a,
                b,
                len(c.rd),
                *c.rd,
                len(c.wr),
                *c.wr,
            ]
    for rid, cp in tr.copies.items():
        out += ["Y", rid, cp.logical, bi[cp.bank], cp.episode]
    for m in tr.moves:
        remat = m.kind == "rematerialized"
        after, before = mv._window(
            order, writes, reads, index[m.claim_id], None if remat else m.src_copy, m.dst_copy
        )
        flags = (
            8
            | (1 if after is not None else 0)
            | (2 if before is not None else 0)
            | (4 if remat else 0)
        )
        out += [
            "M",
            m.claim_id,
            m.rid,
            bi[m.src_bank],
            bi[m.dst_bank],
            m.src_copy,
            m.dst_copy,
            len(m.route),
        ]
        out += [bi[b] for b in m.route]
        out += [
            _KIND[m.kind],
            _COHERENCE[m.coherence],
            m.version,
            m.size_bytes,
            m.producer,
            m.bits,
            m.cert,
        ]
        out += [after or 0, before or 0, flags]
    for e in tr.evictions:
        out += ["E", e.rid, bi[e.bank], e.phase]
    return " ".join(str(x) for x in out)


_WHY = (
    (
        r"resource (-?\d+) \(\w+\) needs a declared home: (\d+) banks of its domain",
        lambda g, bi: (1, g[0], g[1], 0),
    ),
    (r"resource (-?\d+) home bank '(.*)' is not of its domain", lambda g, bi: (2, g[0], 0, 0)),
    (r"claim (-?\d+) has no site", lambda g, bi: (3, g[0], 0, 0)),
    (r"claim (-?\d+) may not run in '(.*)' \(allowed .*\)", lambda g, bi: (4, g[0], bi[g[1]], 0)),
    (r"claim (-?\d+) writes immutable resource (-?\d+)", lambda g, bi: (5, g[0], g[1], 0)),
    (
        r"claim (-?\d+) reads resource (-?\d+) that its own phase (-?\d+) produced in another bank: .*",
        lambda g, bi: (6, g[0], g[1], 0),
    ),
    (
        r"no route lands resource (-?\d+) in bank '(.*)' for claim (-?\d+)",
        lambda g, bi: (7, g[2], g[0], bi[g[1]]),
    ),
    (r"no route writes resource (-?\d+) back to '(.*)'", lambda g, bi: (8, 0, g[0], bi[g[1]])),
    (
        r"phase (-?\d+) touches a copy phase (-?\d+) lands after it: no order serves both",
        lambda g, bi: (12, g[0], g[1], 0),
    ),
)


def _why(message: str, spec) -> tuple:
    bi = _bank_index(spec)
    for pattern, words in _WHY:
        m = re.fullmatch(pattern, message, re.S)
        if m:
            groups = [int(x) if re.fullmatch(r"-?\d+", x) else x for x in m.groups()]
            return words(groups, bi)
    raise AssertionError(f"an oracle refusal the driver has no words for: {message}")


def _refused(why: tuple) -> str:
    return "refused " + " ".join(str(x) for x in why)


def _oracle_transform(module, spec, sites, remat=(), compress=(), evictions=()) -> str:
    try:
        tr = transform(module, spec, sites, remat=remat, compress=compress, evictions=evictions)
    except ValueError as exc:
        return _refused(_why(str(exc), spec))
    return _transform_words(tr)


def _oracle_fit(module, spec, sites, remat=(), compress=(), max_evictions=64):
    """`price`'s first half, as `price` runs it: (words, the transform or None)."""
    bi = _bank_index(spec)
    evictions: list = []
    for _ in range(max_evictions + 1):
        try:
            tr = transform(module, spec, sites, remat=remat, compress=compress, evictions=evictions)
        except ValueError as exc:
            return _refused(_why(str(exc), spec)), None
        intervals = copy_intervals(tr)
        over = mv._overflow(tr, intervals)
        if over is None:
            return _transform_words(tr), tr
        ev = mv._victim(tr, intervals, *over)
        if ev is None:
            return _refused((9, 0, over[1], bi[over[0]])), None
        if ev in evictions:
            return _refused((10, ev.rid, ev.phase, bi[ev.bank])), None
        evictions.append(ev)
    return _refused((11, max_evictions, 0, 0)), None


# The laws' findings: each message the oracle writes, and the integers it carries in the order the library writes
# them (`g`: the regex groups, with the bank and kind names mapped by `_finding`).
_I = r"(-?\d+)"
_V = r"(None|-?\d+)"
_FINDINGS = (
    (1, r"the plan's source_hash is not the source module's digest", ()),
    (2, r"the plan's spec_hash is not the movement spec's digest", ()),
    (3, r"the plan does not realize the source module", ()),
    (
        4,
        rf"(claim|remat|move) {_I}: resource {_I} is a logical resource, not a copy of {_I}",
        (0, 1, 2, 3),
    ),
    (5, rf"(claim|remat|move) {_I}: resource {_I} holds both {_I} and {_I}", (0, 1, 2, 3, 4)),
    (6, rf"claim {_I} touches resource {_I}, which the transform does not declare", (0, 1)),
    (7, rf"an edge moves resource {_I}, which is not a resource of the source", (0,)),
    (8, rf"an edge moves isolated resource {_I}: a device resource never moves", (0,)),
    (9, rf"claim {_I} of the source is missing from the transform", (0,)),
    (10, rf"claim {_I} is not the source claim with its operands remapped", (0,)),
    (11, rf"claim {_I} moved isolated operand {_I}", (0, 1)),
    (12, rf"claim {_I} is neither a source claim nor exactly one edge's claim", (0,)),
    (13, rf"remat {_I} replays unknown producer {_I}", (0, 1)),
    (14, rf"remat {_I} is not a clone of producer {_I}", (0, 1)),
    (15, rf"claim {_I} is not an explicit move \(mem\.move\.\*, one read, one write\)", (0,)),
    (16, rf"logical resource {_I} was changed", (0,)),
    (17, rf"resource {_I} is neither a logical resource nor a copy of one", (0,)),
    (18, rf"copy {_I} of resource {_I} is declared in an isolated domain", (0, 1)),
    (19, rf"copy {_I} does not have the shape of resource {_I}", (0, 1)),
    (20, rf"resource {_I} \(\w+\) needs a declared home: {_I} banks of its domain", (0, 1)),
    (21, rf"resource {_I} lives in '.*', not its home '.*'", (0,)),
    (22, rf"resource {_I} has no lifetime: the plan does not say which bank holds it", (0,)),
    (23, rf"resource {_I} names undeclared bank '.*'", (0,)),
    (24, rf"resource {_I} is not of its bank '.*''s domain", (0,)),
    (25, rf"phase {_I} is missing or lost a dependence", (0,)),
    (
        26,
        rf"claims {_I} and {_I} access resource {_I} in unordered phases {_I}, {_I}",
        (0, 1, 2, 3, 4),
    ),
    (27, rf"claim {_I} reads or writes copies in \[.*\]: one site per claim", (0,)),
    (28, rf"claim {_I} runs in \[.*\], outside its allowed sites", (0,)),
    (29, rf"implicit cross-tier access: claim {_I} \(.*\): operands span memory tiers .*", (0,)),
    (
        30,
        rf"implicit cross-tier access: claim {_I} \(.*\): a mem\.move must have exactly one .*",
        (0,),
    ),
    (31, rf"remat {_I}'s edge does not name the bank it replays in", (0,)),
    (32, rf"remat {_I} reads outside the bank it replays in", (0,)),
    (33, rf"move {_I} reads or writes a resource the plan places in no bank", (0,)),
    (34, rf"move {_I}'s edge says .*->.*, the claim moves .*->.*", (0,)),
    (35, rf"move {_I} crosses .*->.*, which no declared link joins", (0,)),
    (36, rf"move {_I} is spelled '.*'", (0,)),
    (37, rf"move {_I}'s route '.*' is not a declared path through .*->.*", (0,)),
    (38, rf"move {_I}'s edge does not carry the whole of resource {_I}", (0, 1)),
    (39, rf"move {_I}'s edge carries generations other than resource {_I}'s", (0, 1)),
    (40, rf"move {_I} is a (\w+) edge described as '(.*)'", (0, 1, 2)),
    (41, rf"eviction {_I} drops its bytes without a writeback", (0,)),
    (42, rf"claim {_I} reads version {_V} of resource {_I}, not {_I}", (0, 1, 2, 3)),
    (
        43,
        rf"claim {_I} partially writes a copy holding version {_V} of {_I}, not {_I}",
        (0, 1, 2, 3),
    ),
    (44, rf"claim {_I} writes immutable resource {_I}", (0, 1)),
    (45, rf"remat {_I} replays producer {_I}, which is (.*)", (0, 1, 2)),
    (46, rf"remat {_I}: producer {_I} did not produce version {_I} of {_I}", (0, 1, 2, 3)),
    (47, rf"remat {_I} reads version {_V} of {_I}, not the {_I} its producer read", (0, 1, 2, 3)),
    (48, rf"remat {_I}'s certificate does not re-derive", (0,)),
    (49, rf"move {_I} reads copy {_I} before anything landed in it", (0, 1)),
    (50, rf"move {_I} moves an approximate copy onward", (0,)),
    (51, rf"move {_I}'s edge says version {_I}, it moves version {_V}", (0, 1, 2)),
    (52, rf"move {_I} compresses resource {_I} through an undeclared codec", (0, 1)),
    (53, rf"writeback {_I} does not land in resource {_I}'s home copy", (0, 1)),
    (54, rf"resource {_I}'s home ends at version {_V}, not its final {_I}", (0, 1, 2)),
    (55, rf"compressed copy {_I} feeds claims \[(.*)\] that are not source claims", (0, 1)),
    (56, rf"claim {_I} does not tolerate resource {_I} through a {_I}-bit codec", (0, 1, 2)),
    (57, rf"compressed move {_I}'s accuracy certificate does not re-derive", (0,)),
    (
        58,
        rf"move {_I}'s window \({_V}, {_V}\) is not the source's writer and the destination's first reader "
        rf"\({_V}, {_V}\)",
        (0, 1, 2, 3, 4),
    ),
    (59, rf"lifetime of {_I} names undeclared bank '.*'", (0,)),
    (60, rf"resource {_I} ends past bank '.*''s allocatable bytes", (0,)),
    (
        61,
        rf"resource {_I} is reloaded into '.*' at version {_I} though keeping its copy would have fit: .*",
        (0, 1),
    ),
    (62, rf"the plan's makespan {_I} is past the deadline {_I}", (0, 1)),
    (63, rf"phase {_I} is declared {_I} times in the transform", (0, 1)),
    (64, rf"claim {_I} is declared {_I} times in the transform", (0, 1)),
)
_WHERE = {"claim": 0, "remat": 1, "move": 2}
_UNSAFE = (
    "a control opcode",
    "an atomic or ordered claim",
    "a device access",
    "a device operand",
    "an in-place update",
    "a move",
    "a dynamic count",
)


def _value(word: str) -> int:
    if word == "None":
        return _NONE
    if word in _WHERE:
        return _WHERE[word]
    if word in _KIND:
        return _KIND[word]
    if word in _UNSAFE:
        return _UNSAFE.index(word) + 1
    return int(word)


def _finding(d) -> str:
    law = int(d.law[2:])
    for code, pattern, order in _FINDINGS:
        m = re.fullmatch(pattern, d.message, re.S)
        if not m:
            continue
        groups = m.groups()
        if code == 40:  # the edge's kind as the plan spells it
            words = [int(groups[0]), _KIND[groups[1]], _KIND.get(groups[2], _UNKNOWN)]
        elif code == 55:
            words = [int(groups[0]), *(int(x) for x in groups[1].split(", ") if x)]
        else:
            words = [_value(groups[k]) for k in order]
        return " ".join(str(x) for x in (law, code, *words))
    raise AssertionError(f"a finding the driver has no words for: {d.law} {d.message}")


def _oracle_verify(source, spec, module, plan) -> str:
    found = verify_movement(source, spec, module, plan)
    return " ; ".join([f"findings {len(found)}", *(_finding(d) for d in found)])


def _plan_words(plan) -> list:
    out: list = [len(plan.moves)]
    for e in plan.moves:
        out += [e.rid, _hex(e.src_bank), _hex(e.dst_bank), e.offset, e.size_bytes, _hex(e.route)]
        out += [
            _KIND.get(e.kind, _UNKNOWN),
            _COHERENCE.get(e.coherence, _UNKNOWN),
            e.map_gen,
            e.data_gen,
        ]
        out += [
            e.after_claim,
            e.before_claim,
            e.claim,
            e.version,
            e.flags,
            e.producer,
            e.bits,
            e.cert,
        ]
    out.append(len(plan.lifetimes))
    for lt in plan.lifetimes:
        out += [lt.rid, _hex(lt.bank), lt.offset, lt.size_bytes]
    out += [plan.source_hash, plan.spec_hash, plan.module_hash, plan.makespan]
    return out


def _verify_line(source, spec, module, plan) -> str:
    return _line(
        "V",
        *_module_words(source),
        *_spec_words(spec),
        *_module_words(module),
        *_plan_words(plan),
        digest_of(source),
    )


def _forgeries(rng: random.Random, source, spec, module, plan) -> list:
    """`[(module, plan)]`: the plan and M' with one thing broken in each."""
    out = []
    banks = [b.name for b in spec.hardware.banks]

    def edge(i, **kw):
        moves = list(plan.moves)
        moves[i] = replace(moves[i], **kw)
        return replace(plan, moves=moves)

    out += [
        (module, replace(plan, source_hash=plan.source_hash ^ 1)),
        (module, replace(plan, spec_hash=plan.spec_hash ^ 1)),
        (module, replace(plan, module_hash=plan.module_hash ^ 1)),
        (module, replace(plan, makespan=plan.makespan + 1)),
    ]
    if plan.lifetimes:
        lt = plan.lifetimes
        out += [
            (module, replace(plan, lifetimes=lt[1:])),
            (module, replace(plan, lifetimes=[replace(lt[0], bank="nowhere"), *lt[1:]])),
            (module, replace(plan, lifetimes=[replace(lt[0], offset=1 << 62), *lt[1:]])),
            (module, replace(plan, lifetimes=[replace(lt[0], bank=rng.choice(banks)), *lt[1:]])),
            (module, replace(plan, lifetimes=[*lt, replace(lt[-1], bank=rng.choice(banks))])),
            (module, replace(plan, lifetimes=[*lt, replace(lt[-1], rid=999, bank="nowhere")])),
            (module, replace(plan, lifetimes=[])),
        ]
    for i, e in enumerate(plan.moves[:4]):
        kinds = [k for k in MOVE_KINDS if k != e.kind]
        route = e.route.split(">") if e.route else []
        out += [
            (module, edge(i, version=e.version + 1)),
            (module, edge(i, kind=rng.choice(kinds))),
            (module, edge(i, kind="bogus")),
            (module, edge(i, coherence="writeback" if e.coherence == "none" else "none")),
            (module, edge(i, route="")),
            (module, edge(i, route=">".join(reversed(route)))),
            (module, edge(i, route=">".join([*route, "nowhere"]))),
            (module, edge(i, src_bank=e.dst_bank, dst_bank=e.src_bank)),
            (module, edge(i, dst_bank="nowhere")),
            (module, edge(i, size_bytes=e.size_bytes + 1)),
            (module, edge(i, offset=8)),
            (module, edge(i, map_gen=e.map_gen + 1)),
            (module, edge(i, data_gen=e.data_gen + 1)),
            (module, edge(i, after_claim=e.after_claim + 1, flags=e.flags | 1)),
            (module, edge(i, flags=e.flags ^ 1)),
            (module, edge(i, flags=e.flags ^ 2)),
            (module, edge(i, producer=e.producer + 1)),
            (module, edge(i, bits=8 if not e.bits else 0)),
            (module, edge(i, bits=e.bits + 1)),
            (module, edge(i, cert=e.cert ^ 1)),
            (module, edge(i, rid=999)),
            (module, edge(i, claim=rng.choice([c.id for ph in module.phases for c in ph.claims]))),
            (module, replace(plan, moves=[*plan.moves, e])),
            (module, replace(plan, moves=[m for j, m in enumerate(plan.moves) if j != i])),
        ]
        isolated = [r for r, res in source.resources.items() if res.domain == Domain.MMIO]
        if isolated:
            out.append((module, edge(i, rid=isolated[0])))

    def claims_of(m):
        return [(k, j, c) for k, ph in enumerate(m.phases) for j, c in enumerate(ph.claims)]

    def with_claim(m, k, j, c):
        phases = list(m.phases)
        cl = list(phases[k].claims)
        cl[j] = c
        phases[k] = replace(phases[k], claims=cl)
        return replace(m, phases=phases)

    source_claims = {c.id: c for ph in source.phases for c in ph.claims}
    everything = claims_of(module)
    for k, j, c in rng.sample(everything, min(4, len(everything))):
        rest = [r for r in module.resources if r not in (*c.rd, *c.wr)]
        out += [
            (with_claim(module, k, j, replace(c, op=c.op + "x")), plan),
            (
                with_claim(
                    module,
                    k,
                    j,
                    replace(c, opcode=Opcode.MUL if c.opcode != Opcode.MUL else Opcode.ADD),
                ),
                plan,
            ),
            (with_claim(module, k, j, replace(c, count=c.count + 1)), plan),
            (with_claim(module, k, j, replace(c, domain=Domain.MMIO)), plan),
            (with_claim(module, k, j, replace(c, rd=(*c.rd, 999))), plan),
            (with_claim(module, k, j, replace(c, rd=c.wr, wr=c.rd)), plan),
            (with_claim(module, k, j, replace(c, wr=())), plan),
        ]
        if rest:
            out.append(
                (
                    with_claim(module, k, j, replace(c, rd=(rng.choice(rest),) + tuple(c.rd[1:]))),
                    plan,
                )
            )
        # an operand read or written through its home copy instead of the copy the transform gave it
        logical_of = {}
        for ph in module.phases:
            for x in ph.claims:
                for a, b in zip(
                    (*source_claims.get(x.id, x).rd, *source_claims.get(x.id, x).wr), (*x.rd, *x.wr)
                ):
                    if a != b:
                        logical_of[b] = a
        for side in ("rd", "wr"):
            ops = getattr(c, side)
            moved = [i for i, r in enumerate(ops) if r in logical_of]
            if moved:
                i = rng.choice(moved)
                ops = list(ops)
                ops[i] = logical_of[ops[i]]
                out.append((with_claim(module, k, j, replace(c, **{side: tuple(ops)})), plan))
        phases = list(module.phases)
        phases[k] = replace(phases[k], claims=[x for x in phases[k].claims if x.id != c.id])
        out.append((replace(module, phases=phases), plan))
        if len(module.phases) > 1:  # moved to another phase: in M' once, in the wrong place
            moved = (k + 1) % len(module.phases)
            phases[moved] = replace(phases[moved], claims=[*phases[moved].claims, c])
            out.append((replace(module, phases=phases), plan))
        other = rng.randrange(len(module.phases))
        phases = list(module.phases)
        phases[other] = replace(phases[other], claims=[*phases[other].claims, c])
        out.append((replace(module, phases=phases), plan))
    if len(module.phases) > 1:
        k = rng.randrange(len(module.phases))
        phases = list(module.phases)
        out.append((replace(module, phases=[*phases, replace(phases[k], claims=[])]), plan))
        phases[k] = replace(phases[k], deps=())
        out.append((replace(module, phases=phases), plan))
        out.append((replace(module, phases=list(reversed(module.phases))), plan))
    copies = [r for r in module.resources if r not in source.resources]
    for rid in copies[:2]:
        res = module.resources[rid]
        for changed in (
            replace(res, elem_bytes=res.elem_bytes * 2),
            replace(res, domain=Domain.MMIO),
            replace(res, domain=Domain.NVM if res.domain != Domain.NVM else Domain.HBM),
            replace(res, align=res.align * 2),
            replace(res, name=res.name + "x"),
        ):
            out.append((replace(module, resources={**module.resources, rid: changed}), plan))
    logical = sorted(source.resources)
    if logical:
        rid = rng.choice(logical)
        res = module.resources[rid]
        out.append(
            (
                replace(
                    module, resources={**module.resources, rid: replace(res, name=res.name + "x")}
                ),
                plan,
            )
        )
    extra = max(module.resources) + 1
    out.append((replace(module, resources={**module.resources, extra: Resource(extra)}), plan))
    return out


def _price(module, spec, sites, remat=(), compress=()):
    h, theta = mf.target_and_theta()
    return mv.price(module, spec, sites, h, theta, remat=remat, compress=compress)


# --- the cases ------------------------------------------------------------------------------------------------------


def _transform_cases(seed: int, n: int) -> tuple[list, list]:
    rng = random.Random(seed)
    lines, want = [], []
    for _name, module, spec in mf.generated_corpus(seed, n):
        for sites, remat, compress in mf.generated_choices(rng, module, spec, 5):
            evictions = mf.generated_evictions(rng, module, spec) if rng.random() < 0.35 else []
            lines.append(
                _line(
                    "T",
                    *_module_words(module),
                    *_spec_words(spec),
                    *_choice_words(spec, sites, remat, compress),
                    len(evictions),
                    *(w for e in evictions for w in (e.rid, _bank_index(spec)[e.bank], e.phase)),
                )
            )
            want.append(_oracle_transform(module, spec, sites, remat, compress, evictions))
            max_ev = rng.choice([64, 64, 64, 1, 0])
            lines.append(
                _line(
                    "F",
                    *_module_words(module),
                    *_spec_words(spec),
                    *_choice_words(spec, sites, remat, compress),
                    max_ev,
                )
            )
            want.append(_oracle_fit(module, spec, sites, remat, compress, max_ev)[0])
        lines.append(_line("D", *_spec_words(spec)))
        want.append(f"digest {spec.digest()}")
        bi = _bank_index(spec)
        for _ in range(3):
            a, b = rng.choice(spec.hardware.banks), rng.choice(spec.hardware.banks)
            lines.append(_line("R", *_spec_words(spec), bi[a.name], bi[b.name]))
            route = spec.route(a.name, b.name)
            want.append(
                "route none" if route is None else "route " + " ".join(str(bi[x]) for x in route)
            )
    return lines, want


def _witness_transform_cases() -> tuple[list, list]:
    """The oracle's PORT-6 witnesses (`movement_fixtures.port_witnesses`), transformed and fitted."""
    lines, want = [], []
    for _name, (module, spec, sites, remat, compress) in mf.port_witnesses().items():
        lines.append(
            _line(
                "T",
                *_module_words(module),
                *_spec_words(spec),
                *_choice_words(spec, sites, remat, compress),
                0,
            )
        )
        want.append(_oracle_transform(module, spec, sites, remat, compress, []))
        lines.append(
            _line(
                "F",
                *_module_words(module),
                *_spec_words(spec),
                *_choice_words(spec, sites, remat, compress),
                64,
            )
        )
        want.append(_oracle_fit(module, spec, sites, remat, compress, 64)[0])
    return lines, want


def transform_corpus() -> tuple[list, list]:
    """The transform test's cases: four seeds of the generated corpus (the three past the first draw the staged
    routes, the compressed counts and the replays a single seed's 160 modules can miss) and the witnesses."""
    lines, want = _witness_transform_cases()
    for seed in (4100, 7100, 7101, 7102):
        more, answers = _transform_cases(seed, 160)
        lines += more
        want += answers
    return lines, want


def _verify_cases(seed: int, n: int) -> tuple[list, list]:
    rng = random.Random(seed)
    lines, want = [], []
    h, _theta = mf.target_and_theta()
    for _name, module, spec in mf.generated_corpus(seed, n):
        plans = 0
        for sites, remat, compress in mf.generated_choices(rng, module, spec, 4):
            if plans == 2:
                break
            try:
                pm = _price(module, spec, sites, remat, compress)
            except ValueError:
                continue
            if pm is None:
                continue
            plans += 1
            plan = execution_plan_of(pm, h)
            mprime = pm.transform.module
            for m2, p2 in [(mprime, plan), *_forgeries(rng, module, spec, mprime, plan)]:
                lines.append(_verify_line(module, spec, m2, p2))
                want.append(_oracle_verify(module, spec, m2, p2))
    # a source claim spelled as a move that reads two tiers, one operand read through its home copy: D-R2's arity
    hw = mf.hardware()
    src = Module(name="arity")
    src.add_resource(Resource(1, Domain.RAM, 4, (64,), name="a"))
    src.add_resource(Resource(2, Domain.HBM, 4, (64,), name="b"))
    src.add_resource(Resource(3, Domain.RAM, 4, (64,), name="out"))
    src.add_phase(
        Phase(
            0,
            (),
            [Claim(id=10, opcode=Opcode.ADD, count=64, rd=(1, 2), wr=(3,), op="mem.move.raw")],
        )
    )
    spec = MovementSpec(hw, classes=((1, "immutable"), (2, "immutable")))
    pm = _price(src, spec, {10: "ram"})
    plan = execution_plan_of(pm, h)
    mod = pm.transform.module
    claim = next(c for ph in mod.phases for c in ph.claims if c.id == 10)
    forged = replace(
        mod,
        phases=[
            replace(ph, claims=[replace(c, rd=(1, 2)) if c.id == 10 else c for c in ph.claims])
            for ph in mod.phases
        ],
    )
    for m2 in (mod, forged):
        lines.append(_verify_line(src, spec, m2, plan))
        want.append(_oracle_verify(src, spec, m2, plan))
    assert claim.rd != (1, 2)
    # the forged transforms the oracle once mis-answered
    for _name, src, spec, mod, plan in mf.forged_witnesses():
        lines.append(_verify_line(src, spec, mod, plan))
        want.append(_oracle_verify(src, spec, mod, plan))
    # every law variant the oracle's own corpus mints
    for _name, _law, src, spec, mod, plan in mf.law_variants():
        lines.append(_verify_line(src, spec, mod, plan))
        want.append(_oracle_verify(src, spec, mod, plan))
    # the oracle's PORT-6 witnesses, planned, and forgeries of each
    for _name, (src, spec, sites, remat, compress) in mf.port_witnesses().items():
        pm = _price(src, spec, sites, remat, compress)
        plan = execution_plan_of(pm, h)
        mprime = pm.transform.module
        for m2, p2 in [(mprime, plan), *_forgeries(rng, src, spec, mprime, plan)]:
            lines.append(_verify_line(src, spec, m2, p2))
            want.append(_oracle_verify(src, spec, m2, p2))
    return lines, want


def _plan_case(module, spec, method: str = "auto", budget: int = DEFAULT_BUDGET) -> tuple[str, str]:
    """One planner case: the oracle's run, its prices recorded into the table the library reads."""
    h, theta = mf.target_and_theta()
    bi = _bank_index(spec)
    prices, standalone, transfer = {}, {}, {}
    real_price, real_standalone, real_transfer = mv.price, mv.standalone_cost, mv._transfer_units
    ids: list = []

    def price(module_, spec_, sites, h_, theta_, policy=None, mode="eft", **kw):
        p = real_price(module_, spec_, sites, h_, theta_, policy, mode, **kw)
        key = (
            tuple(bi[sites[c]] for c in ids),
            tuple(sorted(kw.get("remat", ()))),
            tuple(sorted(kw.get("compress", ()))),
        )
        prices[key] = (1, p.makespan, p.serial) if p is not None else (0, 0, 0)
        return p

    def standalone_cost(claim, bank, spec_, h_, theta_, phase_id, policy=None):
        v = real_standalone(claim, bank, spec_, h_, theta_, phase_id, policy)
        standalone[(claim.id, bi[bank], phase_id)] = v
        return v

    def transfer_units(res, theta_, h_, phase_id, policy):
        v = real_transfer(res, theta_, h_, phase_id, policy)
        transfer[(res.rid, phase_id)] = v
        return v

    try:
        ids[:] = sorted(site_choices(module, spec))
    except ValueError:
        pass
    mv.price, mv.standalone_cost, mv._transfer_units = price, standalone_cost, transfer_units
    try:
        result = plan_movement(module, spec, h, theta, method=method, budget=budget)
    except ValueError:
        result = None
    finally:
        mv.price, mv.standalone_cost, mv._transfer_units = (
            real_price,
            real_standalone,
            real_transfer,
        )
    table: list = [len(prices)]
    for (sites, rm, cp), (feasible, makespan, serial) in prices.items():
        table += [len(sites), *sites, len(rm), *rm, len(cp), *cp, feasible, makespan, serial]
    table.append(len(standalone))
    for (cid, bank, phase), v in standalone.items():
        table += [cid, bank, phase, v]
    table.append(len(transfer))
    for (rid, phase), v in transfer.items():
        table += [rid, phase, v]
    method_code = {"auto": 0, "exact": 1, "greedy": 2}[method]
    line = _line("P", *_module_words(module), *_spec_words(spec), method_code, budget, *table)
    if result is None:
        return line, "refused"

    def priced(p) -> list:
        if p is None:
            return ["0"]
        tr = p.transform
        return [
            1,
            p.makespan,
            p.serial,
            *(bi[tr.sites[c]] for c in ids),
            "|",
            len(tr.remat),
            *sorted(tr.remat),
        ] + [
            len(tr.compress),
            *sorted(tr.compress),
        ]

    out: list = [
        "plan",
        {"exact": 1, "greedy": 2}[result.method],
        int(result.optimum),
        result.evaluated,
    ]
    out += [min(result.space, 2**64 - 1), len(ids), *ids]
    for p in (
        result.best,
        result.baselines["home"],
        result.baselines["sequential"],
        result.baselines["greedy"],
    ):
        out += [";", *priced(p)]
    return line, " ".join(str(x) for x in out)


def _plan_cases(seed: int, n: int) -> tuple[list, list]:
    rng = random.Random(seed)
    lines, want = [], []
    for name, module, spec in mf.generated_corpus(seed, n):
        runs = [("auto", DEFAULT_BUDGET)]
        if not name.startswith("gen"):
            runs.append(("greedy", rng.choice([3, 5, 9, 40])))
        else:
            runs.append((rng.choice(["auto", "greedy", "exact"]), rng.choice([1, 4, 8, 16])))
        for method, budget in runs:
            try:
                choices = site_choices(module, spec)
                space = 1
                for allowed in choices.values():
                    space *= len(allowed)
                if (
                    method != "greedy"
                    and space * 4 > 64
                    and name.startswith("gen")
                    and budget >= space
                ):
                    continue  # the oracle prices every candidate: keep the generated ones small
            except ValueError:
                pass
            line, words = _plan_case(module, spec, method, budget)
            lines.append(line)
            want.append(words)
    return lines, want


def plan_corpus() -> tuple[list, list]:
    """The planner test's cases: three seeds of the generated corpus, and the corpus's fixtures under a deadline
    their best plan meets and a baseline may not (a plan past it is infeasible, never priced)."""
    lines, want = [], []
    for seed in (4300, 7300, 7301):
        more, answers = _plan_cases(seed, 40)
        lines += more
        want += answers
    h, theta = mf.target_and_theta()
    for _name, module, spec in mf.fixtures()[:6]:
        try:
            best = plan_movement(module, spec, h, theta).best
        except ValueError:
            continue
        if best is None:
            continue
        line, words = _plan_case(module, replace(spec, deadline=best.makespan))
        lines.append(line)
        want.append(words)
    return lines, want


def _check(exe: str, tmp: str, lines: list, want: list, what: str) -> None:
    got = _drive(exe, tmp, lines)
    bad = [(i, w, g) for i, (w, g) in enumerate(zip(want, got)) if w.split() != g.split()]
    assert not bad, (
        f"{len(bad)} of {len(lines)} {what} differ; first: oracle {bad[0][1]!r}\n   library {bad[0][2]!r}"
    )


def test_the_cpp_transform_and_fit_are_the_oracles():
    with tempfile.TemporaryDirectory() as tmp:
        exe = _build(tmp)
        if exe is None:
            return
        lines, want = transform_corpus()
        refused = sum(w.startswith("refused") for w in want)
        assert 0 < refused < len(want) // 2, refused  # both answers, and mostly transforms
        _check(exe, tmp, lines, want, "transforms")


def test_the_cpp_laws_are_the_oracles():
    with tempfile.TemporaryDirectory() as tmp:
        exe = _build(tmp)
        if exe is None:
            return
        lines, want = _verify_cases(4200, 60)
        clean = sum(w == "findings 0" for w in want)
        assert clean and clean < len(want) // 4, clean
        laws = {int(f.split()[0]) for w in want for f in w.split(" ; ")[1:]}
        assert laws == set(range(1, 12)), sorted(laws)  # every law found at least once
        _check(exe, tmp, lines, want, "verdicts")


def test_the_cpp_planner_is_the_oracles():
    with tempfile.TemporaryDirectory() as tmp:
        exe = _build(tmp)
        if exe is None:
            return
        lines, want = plan_corpus()
        methods = {w.split()[1] for w in want if w.startswith("plan")}
        assert methods == {"1", "2"}, methods  # exact and greedy both
        _check(exe, tmp, lines, want, "plans")


def test_the_cpp_contracts_hold():
    with tempfile.TemporaryDirectory() as tmp:
        exe = _build(tmp)
        if exe is None:
            return
        run = subprocess.run([exe], capture_output=True, text=True, timeout=600)
        assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-2000:]
        assert run.stdout.strip() == "test_movement: OK", run.stdout

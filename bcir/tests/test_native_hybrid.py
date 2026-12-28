"""NATIVE-HYBRID and OPT-GROUPS (ABI 6): MPK slots and the wedge head trained the native way, and the
update's per-tensor rates and decay.

* A hybrid program (MPK, wedge and GQA layers) computes MIXER-EXT's loss and every gradient at
  MIXER-EXT's own init, both in binary32 -- the same function, to rounding.
* It trains the same state bit for bit at every thread count, and the fixed step refuses it.
* One group over the whole arena at rate scale 1 with decay is the ungrouped update, bit for bit;
  a no-decay group keeps its tensors where wd alone would move them; groups that do not tile the
  arena are refused before anything changes.
"""

from __future__ import annotations

import ctypes as ct
import math
import tempfile
from array import array
from pathlib import Path

from bcir.frontends.models.decode import DecoderSpec
from bcir.hosted.models.mixer_ext import MixerExtSpec, NativeMixerExt, PrecisionPolicy
from bcir.hosted.models.native import (
    Hybrid,
    NativeAdamW,
    NativeDecoder,
    NativeRunStopped,
    mixer_ext_names,
)
from bcir.hosted.models.native_pack import (
    HYBRID_OPS,
    OPS,
    pack_artifacts,
    place_by_lifetime,
    placed_words,
    plan_dispatch,
    training_pack,
)
from bcir.toolchain import host_c_compiler

_CC = host_c_compiler()
#: An installed package ships no C units: then, as without a compiler, every test is a documented skip.
_UNITS = Path(__file__).resolve().parents[2] / "runtime" / "c"
_DIR: tempfile.TemporaryDirectory[str] | None = None
_LIBS: dict[str, Path] = {}

V, D, H, KV, L, FF, B, T = 64, 32, 2, 1, 3, 48, 2, 16
MIXERS = ("mpk", "wedge", "gqa")
SPEC = DecoderSpec(vocab_size=V, d_model=D, n_heads=H, n_layers=L, d_ff=FF, rope_base=10000.0,
                   activation="silu_gate", n_kv_heads=KV, tied_embeddings=False,
                   rms_norm_eps=1e-5)  # fmt: skip
HYBRID = Hybrid(MIXERS, states=4, rank=5, chunk=4)


def _libs() -> dict[str, Path] | None:
    global _DIR
    if (
        _CC is None
        or not (_UNITS / "bcir_decoder_pack.c").is_file()
        or not (_UNITS / "bcir_mixer_ext.c").is_file()
    ):
        return None
    if not _LIBS:
        _DIR = tempfile.TemporaryDirectory(prefix="bcir-native-hybrid-test-")
        _LIBS["native"] = NativeDecoder.build(_DIR.name, cc=_CC, pack=False)
        _LIBS["ext"] = NativeMixerExt.build(_DIR.name, cc=_CC)
    return _LIBS


def _ext_spec(seed=7):
    return MixerExtSpec(vocab=V, width=D, heads=H, kvheads=KV, layers=L, ff=FF, batch=B, time=T,
                        layer_mixers=MIXERS, layer_use_rope=(True,) * L, mpk_states=4,
                        wedge_rank=5, delta_chunk=4, seed=seed, threads=1)  # fmt: skip


def _tokens(n, seed):
    r, out = seed, array("I")
    for _ in range(n):
        r = (r * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
        out.append((r >> 33) % V)
    return out


def _trainer(lib, hybrid, threads=1, contract="v1"):
    """A trainer for `hybrid`'s program and the program's words (placed by lifetime)."""
    probe = NativeDecoder(lib, SPEC, batch_size=B, context_length=T, threads=threads,
                          contract=contract, transient=(16, 16), hybrid=hybrid)  # fmt: skip
    decisions = probe.program_decisions(steps=1)
    probe.close()
    tp = training_pack(SPEC, B, T, **decisions, hybrid=hybrid)
    placed = place_by_lifetime(tp)
    tr = NativeDecoder(lib, SPEC, batch_size=B, context_length=T, threads=threads,
                       contract=contract, transient=(placed.floats, 0), hybrid=hybrid)  # fmt: skip
    return tr, array("Q", placed_words(tp, placed.placements))


def _ext_init(lib, seed=7):
    with NativeMixerExt(lib, _ext_spec(seed)) as m:
        raw, lay = m.weights_bytes(), {t["name"]: t for t in m.tensor_layout()}
    f = array("f")
    f.frombytes(raw)
    out = {}
    for native, names in mixer_ext_names(SPEC, HYBRID).items():
        row = array("f")
        for e in names:
            t = lay[e]
            row.extend(f[t["offset"] : t["offset"] + t["rows"] * t["cols"]])
        out[native] = row
    return out


def test_hybrid_program_computes_mixer_ext_loss_and_gradients():
    libs = _libs()
    if libs is None:
        return  # no C compiler, or no C units: a documented skip
    toks, tgts = _tokens(B * T, 11), _tokens(B * T, 12)
    tr, words = _trainer(libs["native"], HYBRID)
    tr.load_state_dict(_ext_init(libs["ext"]))
    ev = tr.run_program(
        words, toks, tgts, steps=1, optimizer=NativeAdamW(lr=0.0, weight_decay=0.0, grad_clip=0.0)
    )
    grads = tr.state_dict(gradients=True)
    tr.close()
    with NativeMixerExt(libs["ext"], _ext_spec(), PrecisionPolicy()) as m:
        lay = {t["name"]: t for t in m.tensor_layout()}
        lib = m.lib
        lib.bcir_ext_loss_backward.argtypes = [
            ct.c_void_p, ct.POINTER(ct.c_uint32), ct.POINTER(ct.c_uint32), ct.c_uint32, ct.c_int,
            ct.POINTER(ct.c_double), ct.POINTER(ct.c_uint64),
        ]  # fmt: skip
        lib.bcir_ext_grads_fp32_ptr.restype = ct.POINTER(ct.c_float)
        lib.bcir_ext_grads_fp32_ptr.argtypes = [ct.c_void_p]
        loss, sup = ct.c_double(), ct.c_uint64()
        tok_c, tgt_c = (ct.c_uint32 * len(toks))(*toks), (ct.c_uint32 * len(tgts))(*tgts)
        assert lib.bcir_ext_loss_backward(m._handle, tok_c, tgt_c, T, 0, ct.byref(loss),
                                          ct.byref(sup)) == 0  # fmt: skip
        eg = array("f")
        eg.frombytes(ct.string_at(lib.bcir_ext_grads_fp32_ptr(m._handle), m.n_params * 4))
    assert abs(ev[0]["loss"] - loss.value) <= 1e-6 * abs(loss.value), (ev[0]["loss"], loss.value)
    worst = 0.0
    for native, names in mixer_ext_names(SPEC, HYBRID).items():
        at, got = 0, grads[native]
        for e in names:
            t = lay[e]
            n = t["rows"] * t["cols"]
            ref = eg[t["offset"] : t["offset"] + n]
            num = math.sqrt(sum((x - y) ** 2 for x, y in zip(got[at : at + n], ref)))
            den = math.sqrt(sum(y * y for y in ref))
            worst = max(worst, num / den if den else num)
            at += n
    assert worst <= 1e-4, worst


def test_hybrid_state_is_the_same_at_every_thread_count_and_the_fixed_step_refuses_it():
    libs = _libs()
    if libs is None:
        return
    init = _ext_init(libs["ext"])
    toks, tgts = _tokens(3 * B * T, 21), _tokens(3 * B * T, 22)
    states = []
    for threads in (1, 3):
        tr, words = _trainer(libs["native"], HYBRID, threads=threads)
        tr.load_state_dict(init)
        tr.set_groups(tr.mixer_ext_groups(d_base=16))
        for s in range(3):
            n = B * T
            tr.run_program(words, toks[s * n : (s + 1) * n], tgts[s * n : (s + 1) * n], steps=1,
                           optimizer=NativeAdamW(lr=1e-2, weight_decay=0.1))  # fmt: skip
        states.append(tr.state_dict())
        if threads == 1:
            try:
                tr.forward(toks[: B * T])
            except ValueError:
                pass
            else:
                raise AssertionError("the fixed step ran a hybrid state")
        tr.close()
    assert states[0] == states[1]


def test_groups_tile_the_arena_and_change_only_what_they_name():
    libs = _libs()
    if libs is None:
        return
    dense = Hybrid(("gqa",) * L)
    toks, tgts = _tokens(B * T, 31), _tokens(B * T, 32)
    opt = NativeAdamW(lr=1e-2, weight_decay=0.5)

    def run(groups):
        tr, words = _trainer(libs["native"], dense)
        if groups is not None:
            tr.set_groups(groups(tr))
        before = tr.state_dict()
        tr.run_program(words, toks, tgts, steps=1, optimizer=opt)
        out = tr.state_dict()
        tr.close()
        return before, out

    _, plain = run(None)
    _, one = run(lambda tr: [(0, tr.state.plan.parameters, 1.0, 1)])
    assert plain == one  # one group, scale 1, decayed: the ungrouped update bit for bit
    before, nowd = run(lambda tr: [(o, c, 0.0, 0) for o, c in [(0, tr.state.plan.parameters)]])
    assert nowd == before  # rate 0 and no decay: nothing moves
    tr, words = _trainer(libs["native"], dense)
    tr.set_groups([(0, tr.state.plan.parameters, 1.0, 1)])
    tr._groups[0].count -= 1  # past the Python check: the C refuses a group that leaves a gap
    first = tr.state_dict()
    try:
        tr.run_program(words, toks, tgts, steps=1, optimizer=opt)
    except NativeRunStopped as stop:
        assert stop.status == 1
    else:
        raise AssertionError("a group table that does not tile the arena was admitted")
    assert tr.state_dict() == first
    tr.close()


def test_a_hybrid_pack_lowers_to_its_program():
    """The hybrid program through K_BCIR, GEM's StreamPack and its ExecutionPlanV1, lowered by the C
    (`bcir_decoder_lower_pack`): the records the pack's placement states, word for word, every hybrid
    claim among them, and a step from the lowered words trains the placed program's bits."""
    if _libs() is None:
        return  # no C compiler, or no C units (an installed package): a documented skip
    lib = NativeDecoder.build(Path(_DIR.name) / "pack", cc=_CC, pack=True)
    probe = NativeDecoder(lib, SPEC, batch_size=B, context_length=T, contract="v1",
                          transient=(16, 16), hybrid=HYBRID)  # fmt: skip
    decisions = probe.program_decisions(steps=1)
    probe.close()
    tp = training_pack(SPEC, B, T, **decisions, hybrid=HYBRID)
    placed = place_by_lifetime(tp)
    pack, plan, _pk, pl = pack_artifacts(tp, placements=placed.placements)
    names = {claim.op for phase in tp.module.phases for claim in phase.claims}
    used = {"train.mpk", "train.mpk.vjp", "train.wedge", "train.wedge.vjp", "train.gate",
            "train.gate.vjp", "train.rms.head", "train.rms.head.vjp.first"}  # fmt: skip
    assert used <= names <= set(OPS) | {n for n in names if n.startswith("train.gemm.")}, names
    assert used <= set(HYBRID_OPS)
    states = []
    init = _ext_init(_libs()["ext"])
    toks, tgts = _tokens(B * T, 41), _tokens(B * T, 42)
    for lowered in (True, False):
        tr = NativeDecoder(lib, SPEC, batch_size=B, context_length=T, contract="v1",
                           transient=(placed.floats, 0), hybrid=HYBRID)  # fmt: skip
        words = (tr.lower_pack(pack, plan) if lowered else
                 array("Q", placed_words(tp, placed.placements, plan_dispatch(pl))))  # fmt: skip
        if lowered:
            expected = placed_words(tp, placed.placements, plan_dispatch(pl))
            assert list(words) == list(expected)
        tr.load_state_dict(init)
        tr.run_program(words, toks, tgts, steps=1, optimizer=NativeAdamW(lr=1e-2))
        states.append(tr.state_dict())
        tr.close()
    assert states[0] == states[1]

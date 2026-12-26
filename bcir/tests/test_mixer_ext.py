"""End-to-end Python ABI 6 MIXER-EXT tests (mixers, upgrades, Muon/Q8-Muon, checkpointing)."""

from __future__ import annotations

import ctypes as ct
import math
import struct
import tempfile
from array import array
from pathlib import Path

from bcir.hosted.models.mixer_ext import (
    EXT_IGNORE,
    BakeoffStream,
    MixerExtSpec,
    NativeMixerExt,
    OptimizerConfig,
    PrecisionPolicy,
    read_recall_set,
)
from bcir.toolchain import host_c_compiler

_CC = host_c_compiler()
_LIB_DIR: tempfile.TemporaryDirectory[str] | None = None
_LIB_PATH: Path | None = None


def _get_lib() -> Path | None:
    global _LIB_DIR, _LIB_PATH
    if _CC is None:
        return None
    if _LIB_PATH is None:
        _LIB_DIR = tempfile.TemporaryDirectory(prefix="bcir-mixer-ext-test-")
        _LIB_PATH = NativeMixerExt.build(_LIB_DIR.name, cc=_CC)
    return _LIB_PATH


def _synth_data(n: int, vocab: int, seed: int = 1337) -> tuple[list[int], list[int]]:
    r = seed
    toks, tgts = [], []
    for _ in range(n):
        r = (r * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
        toks.append((r >> 32) % vocab)
        r = (r * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
        tgts.append((r >> 32) % vocab)
    return toks, tgts


def test_abi6_verifiers_and_identities():
    lib_path = _get_lib()
    if lib_path is None:
        return
    lib = NativeMixerExt.load_library(lib_path)
    assert lib.bcir_mixer_ext_abi_version() == 8

    d = ct.c_double(1.0)
    assert lib.bcir_deltanet_verify_wy_vs_recurrent(2, 16, 2, 8, 4, ct.byref(d)) == 0
    assert d.value < 1e-5
    assert lib.bcir_kda_verify_wy_vs_recurrent(2, 16, 2, 8, 4, ct.byref(d)) == 0
    assert d.value < 1e-5
    assert lib.bcir_gdn2_verify_wy_vs_recurrent(2, 16, 2, 8, 4, ct.byref(d)) == 0
    assert d.value < 1e-5
    assert lib.bcir_mla_verify_absorption(12, 2, 8, 8, 4, ct.byref(d)) == 0
    assert d.value < 1e-6
    assert lib.bcir_mla_verify_absorption(12, 2, 8, 8, 0, ct.byref(d)) == 0
    assert d.value < 1e-6
    m_err, g_err = ct.c_double(1.0), ct.c_double(1.0)
    assert lib.bcir_mhc_verify_birkhoff(2, ct.byref(m_err), ct.byref(g_err)) == 0
    assert m_err.value < 1e-5 and g_err.value < 1e-4
    ns_err = ct.c_double(1.0)
    assert lib.bcir_newton_schulz_verify(None, 16, 24, ct.byref(ns_err)) == 0
    assert ns_err.value < 0.35


def test_hybrid_gdn2_gated_mla_train_and_checkpoint_roundtrip():
    lib_path = _get_lib()
    if lib_path is None:
        return
    spec = MixerExtSpec(
        vocab=24,
        width=32,
        heads=4,
        kvheads=2,
        layers=4,
        ff=64,
        batch=2,
        time=12,
        layer_mixers=("gdn2", "kda", "deltanet", "mla"),
        layer_use_rope=(False, False, False, False),
        mla_dc=16,
        mla_dr=4,
        gate_mode="g1_headwise",
        qk_norm=True,
        canon_mode="canon_ac",
        mhc_streams=2,
        online_softmax=True,
        gate_rank=8,
        seed=7,
        threads=2,
    )
    pol = PrecisionPolicy(opt_kind="muon_q8_bf16_grad")
    opt = OptimizerConfig(lr=3e-3, grad_clip=3.0)
    stride = spec.batch * spec.time
    toks, tgts = _synth_data(6 * stride, spec.vocab)

    with NativeMixerExt(lib_path, spec, pol) as model:
        ms = model.mem_stats()
        assert ms["persistent_bytes"] < ms["n_params"] * 8.0
        ev_first = model.train_steps(toks[: 3 * stride], tgts[: 3 * stride], steps=3, opt=opt)
        assert all(math.isfinite(e["loss"]) and e["status"] == 0 for e in ev_first)
        tel = model.telemetry()
        assert tel["muon_ns_calls"] > 0
        assert tel["fp64_wy_solves"] > 0

        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "hybrid_step3"
            digest = model.save_checkpoint(ckpt, step=3, extra={"tag": "abi6"})
            assert len(digest) == 64

            # Continue uninterrupted for steps 4..6 on the original model
            ev_cont = model.train_steps(toks[3 * stride :], tgts[3 * stride :], steps=3, opt=opt)
            assert all(math.isfinite(e["loss"]) and e["status"] == 0 for e in ev_cont)
            weights_uninterrupted = model.weights_bytes()
            eval_before = model.evaluate(toks, tgts, n_batches=2)
            assert math.isfinite(eval_before["ce"]) and eval_before["nonfinite"] == 0

            # Simulate a mid-save interruption while overwriting ckpt at step 6:
            # generation 1 (step 3) must remain intact and pass SHA-256 verification.
            try:
                model.save_checkpoint(
                    ckpt, step=6, extra={"tag": "aborted"}, _abort_before_commit=True
                )
            except RuntimeError:
                pass
            else:
                raise AssertionError("simulated mid-save interruption did not raise")

            # Restore step-3 weights + optimizer state into a fresh model and continue steps 4..6
            spec_resume = MixerExtSpec(
                vocab=spec.vocab,
                width=spec.width,
                heads=spec.heads,
                kvheads=spec.kvheads,
                layers=spec.layers,
                ff=spec.ff,
                batch=spec.batch,
                time=spec.time,
                layer_mixers=spec.layer_mixers,
                layer_use_rope=spec.layer_use_rope,
                mla_dc=spec.mla_dc,
                mla_dr=spec.mla_dr,
                gate_mode=spec.gate_mode,
                qk_norm=spec.qk_norm,
                canon_mode=spec.canon_mode,
                mhc_streams=spec.mhc_streams,
                online_softmax=spec.online_softmax,
                gate_rank=spec.gate_rank,
                skip_init=True,
                threads=1,
            )
            with NativeMixerExt(lib_path, spec_resume, pol) as restored:
                meta = restored.load_checkpoint(ckpt)
                assert meta["generation"] == 1
                assert meta["step"] == 3 and meta["extra"]["tag"] == "abi6"
                assert "opt_state_sha256" in meta
                g1_weights_file = ckpt.parent / meta["weights_file"]
                g1_opt_file = ckpt.parent / meta["opt_state_file"]
                assert g1_weights_file.exists() and g1_opt_file.exists()
                ev_resumed = restored.train_steps(
                    toks[3 * stride :], tgts[3 * stride :], steps=3, opt=opt
                )
                assert [e["loss"] for e in ev_resumed] == [e["loss"] for e in ev_cont]
                assert [e["step"] for e in ev_resumed] == [e["step"] for e in ev_cont]
                assert restored.weights_bytes() == weights_uninterrupted
                eval_after = restored.evaluate(toks, tgts, n_batches=2)
                assert eval_after["ce"] == eval_before["ce"]
                assert eval_after["accuracy"] == eval_before["accuracy"]
                # Commit generation 2 and confirm prior generation payloads are cleaned up
                restored.save_checkpoint(ckpt, step=6, extra={"tag": "abi6_g2"})
                meta2 = restored.load_checkpoint(ckpt)
                assert meta2["generation"] == 2 and meta2["step"] == 6
                assert not g1_weights_file.exists() and not g1_opt_file.exists()


def test_optimizer_memory_frontier_and_fail_closed():
    lib_path = _get_lib()
    if lib_path is None:
        return
    spec = MixerExtSpec(
        vocab=32,
        width=64,
        heads=4,
        kvheads=2,
        layers=2,
        ff=128,
        batch=2,
        time=8,
        layer_mixers=("gdn2", "mla"),
        layer_use_rope=(False, True),
        online_softmax=True,
    )
    bytes_by_opt = {}
    for kind in (
        "adamw_fp32",
        "adamw_adafactor_m2",
        "adamw_q8_moments_bf16_grad",
        "muon_q8_bf16_grad",
    ):
        with NativeMixerExt(lib_path, spec, PrecisionPolicy(opt_kind=kind)) as model:
            ms = model.mem_stats()
            bytes_by_opt[kind] = ms["persistent_bytes"] / ms["n_params"]
    assert bytes_by_opt["muon_q8_bf16_grad"] < bytes_by_opt["adamw_q8_moments_bf16_grad"]
    assert bytes_by_opt["adamw_q8_moments_bf16_grad"] < bytes_by_opt["adamw_adafactor_m2"]
    assert bytes_by_opt["adamw_adafactor_m2"] < bytes_by_opt["adamw_fp32"]

    # All-masked target batch must fail closed
    toks, _ = _synth_data(spec.batch * spec.time, spec.vocab)
    masked = [EXT_IGNORE] * (spec.batch * spec.time)
    with NativeMixerExt(lib_path, spec, PrecisionPolicy()) as model:
        try:
            model.train_steps(toks, masked, steps=1, opt=OptimizerConfig())
        except ValueError:
            pass
        else:
            raise AssertionError("all-masked target batch was not refused")


def test_upgrade1_adagc_kahan_and_tensor_telemetry():
    lib_path = _get_lib()
    if lib_path is None:
        return
    from bcir.hosted.models.mixer_ext import AdaGCConfig

    spec = MixerExtSpec(
        vocab=24,
        width=32,
        heads=4,
        kvheads=2,
        layers=2,
        ff=64,
        batch=2,
        time=10,
        layer_mixers=("gdn2", "mla"),
        layer_use_rope=(False, False),
        gate_mode="g1_headwise",
        canon_mode="canon_ac",
        mhc_streams=2,
        seed=11,
        threads=2,
    )
    pol = PrecisionPolicy(opt_kind="muon_q8_bf16_grad")
    opt = OptimizerConfig(lr=3e-3, grad_clip=3.0)
    adagc = AdaGCConfig(enable=True, beta=0.95, lambda_mult=1.05, abs_floor=1e-4, warmup_steps=1)
    stride = spec.batch * spec.time
    toks, tgts = _synth_data(4 * stride, spec.vocab, seed=555)

    with NativeMixerExt(lib_path, spec, pol) as model:
        ms0 = model.mem_stats()
        model.configure_adagc(adagc)
        model.configure_kahan(embed=True, norm=True)
        model.enable_tensor_telemetry(True)
        model.set_tensor_lr_mult(0, 0.75)
        ms1 = model.mem_stats()
        assert ms1["persistent_bytes"] > ms0["persistent_bytes"]

        ev_a = model.train_steps(toks[: 2 * stride], tgts[: 2 * stride], steps=2, opt=opt)
        assert all(math.isfinite(e["loss"]) and e["status"] == 0 for e in ev_a)
        tt = model.tensor_telemetry()
        assert len(tt) == len(model.tensor_layout())
        assert tt[0]["kahan_enabled"] is True
        assert tt[0]["lr_mult"] == 0.75
        assert tt[0]["ema_grad_norm"] > 0.0
        assert all(-1.0 <= row["grad_mom_cos"] <= 1.0 for row in tt)

        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "adagc_step2"
            model.save_checkpoint(ckpt, step=2)
            ev_b = model.train_steps(toks[2 * stride :], tgts[2 * stride :], steps=2, opt=opt)
            w_ref = model.weights_bytes()

            spec_r = MixerExtSpec(
                vocab=spec.vocab,
                width=spec.width,
                heads=spec.heads,
                kvheads=spec.kvheads,
                layers=spec.layers,
                ff=spec.ff,
                batch=spec.batch,
                time=spec.time,
                layer_mixers=spec.layer_mixers,
                layer_use_rope=spec.layer_use_rope,
                gate_mode=spec.gate_mode,
                canon_mode=spec.canon_mode,
                mhc_streams=spec.mhc_streams,
                skip_init=True,
                threads=1,
            )
            with NativeMixerExt(lib_path, spec_r, pol) as restored:
                restored.configure_adagc(adagc)
                restored.configure_kahan(embed=True, norm=True)
                restored.enable_tensor_telemetry(True)
                restored.set_tensor_lr_mult(0, 0.75)
                restored.load_checkpoint(ckpt)
                ev_r = restored.train_steps(
                    toks[2 * stride :], tgts[2 * stride :], steps=2, opt=opt
                )
                assert [e["loss"] for e in ev_r] == [e["loss"] for e in ev_b]
                assert restored.weights_bytes() == w_ref


TESTS = (
    test_abi6_verifiers_and_identities,
    test_hybrid_gdn2_gated_mla_train_and_checkpoint_roundtrip,
    test_optimizer_memory_frontier_and_fail_closed,
    test_upgrade1_adagc_kahan_and_tensor_telemetry,
)


def test_amx_policy_trains_and_matches_across_threads():
    lib_path = _get_lib()
    if lib_path is None:
        return
    pol = PrecisionPolicy.amx()
    c = pol.to_c()
    assert (c.head_gemm, c.attn_core, c.delta_core, c.ffn_core) == (1, 1, 1, 1)
    assert PrecisionPolicy().to_c().delta_core == 0
    try:
        PrecisionPolicy(delta_core="bogus").to_c()
    except ValueError:
        pass
    else:
        raise AssertionError("unknown delta_core was accepted")

    def spec_for(threads: int) -> MixerExtSpec:
        return MixerExtSpec(
            vocab=48,
            width=64,
            heads=4,
            kvheads=2,
            layers=4,
            ff=128,
            batch=2,
            time=32,
            layer_mixers=("gdn2", "kda", "gqa", "mla"),
            layer_use_rope=(False, False, True, True),
            delta_chunk=16,
            seed=7,
            threads=threads,
        )

    spec1 = spec_for(1)
    stride = spec1.batch * spec1.time
    toks, tgts = _synth_data(3 * stride, spec1.vocab, seed=91)
    opt = OptimizerConfig(lr=3e-3)
    runs = []
    for threads in (1, 3):
        with NativeMixerExt(lib_path, spec_for(threads), pol) as model:
            ev = model.train_steps(toks, tgts, steps=3, opt=opt)
            assert all(math.isfinite(e["loss"]) and e["status"] == 0 for e in ev)
            runs.append((model.weights_bytes(), [e["loss"] for e in ev]))
    assert runs[0] == runs[1]


def test_fixed_input_rows_shift_the_embedding_without_training_them():
    lib_path = _get_lib()
    if lib_path is None:
        return
    spec = MixerExtSpec(
        vocab=40,
        width=32,
        heads=4,
        kvheads=2,
        layers=2,
        ff=64,
        batch=2,
        time=16,
        layer_mixers=("gqa", "gqa"),
        layer_use_rope=(True, True),
        gate_mode="g1_headwise",
        qk_norm=True,
        seed=5,
        threads=1,
    )
    n = spec.vocab * spec.width
    rows = [((i * 2654435761) % 1000 - 500) * 2e-5 for i in range(n)]
    raw_rows = struct.pack(f"<{n}f", *rows)
    stride = spec.batch * spec.time
    toks, tgts = _synth_data(3 * stride, spec.vocab, seed=12)
    opt = OptimizerConfig(lr=1e-3, weight_decay=0.0)

    def run(setup):
        with NativeMixerExt(lib_path, spec) as model:
            setup(model)
            ev = model.train_steps(toks, tgts, steps=3, opt=opt)
            return [e["loss"] for e in ev]

    plain = run(lambda m: None)
    assert run(lambda m: m.set_input_features(bytes(4 * n))) == plain

    def shifted(model):
        raw = bytearray(model.weights_bytes())
        off = next(t["offset"] for t in model.tensor_layout() if t["name"] == "embed")
        emb = struct.unpack_from(f"<{n}f", raw, off * 4)
        struct.pack_into(f"<{n}f", raw, off * 4, *[a + b for a, b in zip(emb, rows)])
        model.load_weights_bytes(bytes(raw))

    with_rows = run(lambda m: m.set_input_features(raw_rows))
    assert with_rows != plain
    assert max(abs(a - b) for a, b in zip(with_rows, run(shifted))) < 1e-6
    with NativeMixerExt(lib_path, spec) as model:
        for bad in (bytes(4 * n - 4), struct.pack("<f", math.nan) * n):
            try:
                model.set_input_features(bad)
            except ValueError:
                pass
            else:
                raise AssertionError("bad input rows were accepted")
        model.set_input_features(None)


def test_tensor_weight_decay_switch_touches_only_that_tensor():
    lib_path = _get_lib()
    if lib_path is None:
        return
    spec = MixerExtSpec(
        vocab=40,
        width=32,
        heads=4,
        kvheads=2,
        layers=2,
        ff=64,
        batch=2,
        time=16,
        layer_mixers=("gqa", "gqa"),
        layer_use_rope=(True, True),
        seed=9,
        threads=1,
    )
    stride = spec.batch * spec.time
    toks, tgts = _synth_data(stride, spec.vocab, seed=4)
    opt = OptimizerConfig(lr=1e-2, weight_decay=0.5)
    out = []
    for decay_embed in (True, False):
        with NativeMixerExt(lib_path, spec) as model:
            layout = model.tensor_layout()
            emb = next(i for i, t in enumerate(layout) if t["name"] == "embed")
            model.set_tensor_weight_decay(emb, decay_embed)
            model.train_steps(toks, tgts, steps=1, opt=opt)
            w = struct.unpack(f"<{model.n_params}f", model.weights_bytes())
            out.append((w, layout[emb]))
            try:
                model.set_tensor_weight_decay(len(layout), False)
            except ValueError:
                pass
            else:
                raise AssertionError("an out-of-range tensor index was accepted")
    (wa, e), (wb, _) = out
    lo, hi = e["offset"], e["offset"] + e["rows"] * e["cols"]
    assert wa[:lo] == wb[:lo] and wa[hi:] == wb[hi:]
    assert wa[lo:hi] != wb[lo:hi]


def test_bakeoff_stream_follows_the_seed_order():
    time = 4
    tokens = array("H", range(1000, 1000 + 5 * time + 1))
    order = array("I", [3, 0, 4, 2, 1])
    with tempfile.TemporaryDirectory(prefix="bcir-bakeoff-") as tmp:
        stream, order_path = Path(tmp) / "train_mix.bin", Path(tmp) / "order_s101.u32"
        stream.write_bytes(struct.pack(f"<{len(tokens)}H", *tokens))
        order_path.write_bytes(struct.pack(f"<{len(order)}I", *order))
        data = BakeoffStream(stream, order_path, time=time)
        assert data.windows == 5 and data.max_steps(2) == 2
        toks, tgts = data.buffers(1, 1, 2)
        assert list(toks) == list(range(1016, 1020)) + list(range(1008, 1012))
        assert list(tgts) == list(range(1017, 1021)) + list(range(1009, 1013))
        heldout = BakeoffStream(stream, None, time=time)
        assert list(heldout.order) == [0, 1, 2, 3, 4]
        assert list(heldout.buffers(4, 1, 1)[1]) == list(range(1017, 1021))
        try:
            data.buffers(2, 1, 2)
        except ValueError:
            pass
        else:
            raise AssertionError("a run past the end of the order was accepted")


def test_bakeoff_stream_rejects_a_mismatched_order():
    with tempfile.TemporaryDirectory(prefix="bcir-bakeoff-") as tmp:
        stream, order_path = Path(tmp) / "train_mix.bin", Path(tmp) / "order_s101.u32"
        stream.write_bytes(struct.pack("<9H", *range(9)))
        for bad in ([0, 1, 2], [0, 5]):
            order_path.write_bytes(struct.pack(f"<{len(bad)}I", *bad))
            try:
                BakeoffStream(stream, order_path, time=4)
            except ValueError:
                continue
            raise AssertionError(f"order {bad} was accepted")


def test_recall_set_reader_maps_unscored_targets():
    n, seq = 2, 3
    head = b"BCIRRCL1" + struct.pack("<8IQ", 1, 512, n, seq, 2, 16, 4, 0, 77) + bytes(16)
    inp = [1, 70, 300, 1, 71, 301]
    tgt = [0xFFFF, 0xFFFF, 300, 0xFFFF, 0xFFFF, 301]
    body = struct.pack("<6H", *inp) + struct.pack("<6H", *tgt) + bytes([0, 0, 1, 0, 0, 1])
    with tempfile.TemporaryDirectory(prefix="bcir-bakeoff-") as tmp:
        path = Path(tmp) / "set.rcl"
        path.write_bytes(head + body + struct.pack("<2I", 0, 1))
        rec = read_recall_set(path)
        assert rec["n"] == n and rec["seq_len"] == seq and rec["seed"] == 77
        assert list(rec["tokens"]) == inp and list(rec["group"]) == [0, 1]
        assert list(rec["targets"]) == [EXT_IGNORE, EXT_IGNORE, 300, EXT_IGNORE, EXT_IGNORE, 301]
        path.write_bytes(head + body)
        try:
            read_recall_set(path)
        except ValueError:
            pass
        else:
            raise AssertionError("a truncated recall set was accepted")


def test_mpk_mixer_trains_with_constant_decode_state():
    """MPK (Markov / path-integral / Kalman slots) beside GQA: learns, matches across threads, and
    reports a decode state that does not grow with the context."""
    lib_path = _get_lib()
    if lib_path is None:
        return
    base = dict(
        vocab=24,
        width=32,
        heads=4,
        kvheads=2,
        layers=2,
        ff=48,
        batch=2,
        time=16,
        layer_mixers=("mpk", "gqa"),
        mpk_states=6,
        delta_chunk=8,
    )
    one_t, one_g = _synth_data(2 * 16, 24, seed=909)
    toks, tgts = one_t * 6, one_g * 6  # the same batch six times, so the loss must fall
    opt = OptimizerConfig(lr=1e-2)
    losses = {}
    for threads in (1, 3):
        spec = MixerExtSpec(**base, threads=threads)
        with NativeMixerExt(lib_path, spec, PrecisionPolicy()) as model:
            names = [t["name"] for t in model.tensor_layout()]
            assert "L0.mpk_trans" in names and "L0.mpk_u" in names and "L1.wq" in names
            ms = model.mem_stats()
            assert ms["infer_rec_state_bytes"] == 4 * 6 * (8 + 2) * 8
            ev = model.train_steps(toks, tgts, steps=6, opt=opt)
            losses[threads] = [e["loss"] for e in ev]
    assert losses[1] == losses[3]
    assert all(math.isfinite(x) for x in losses[1])
    assert losses[1][-1] < losses[1][0]
    try:
        MixerExtSpec(**{**base, "mpk_states": 300}).to_c()
    except ValueError:
        pass
    else:
        raise AssertionError("mpk_states above 256 was accepted")


def test_wedge_mixer_trains_with_constant_decode_state():
    """WEDGE (global Grassmann/Pluecker head, ported from the October query-aware study) beside GQA:
    learns, matches across threads, and keeps an O(R) decode state."""
    lib_path = _get_lib()
    if lib_path is None:
        return
    base = dict(
        vocab=24,
        width=32,
        heads=4,
        kvheads=2,
        layers=2,
        ff=48,
        batch=2,
        time=16,
        layer_mixers=("wedge", "gqa"),
        wedge_rank=6,
    )
    one_t, one_g = _synth_data(2 * 16, 24, seed=919)
    toks, tgts = one_t * 6, one_g * 6
    opt = OptimizerConfig(lr=1e-2)
    losses = {}
    for threads in (1, 3):
        spec = MixerExtSpec(**base, threads=threads)
        with NativeMixerExt(lib_path, spec, PrecisionPolicy()) as model:
            names = [t["name"] for t in model.tensor_layout()]
            assert "L0.wedge_z" in names and "L0.wedge_p" in names and "L1.wq" in names
            ms = model.mem_stats()
            assert ms["infer_rec_state_bytes"] == (6 + 1) * 8
            ev = model.train_steps(toks, tgts, steps=6, opt=opt)
            losses[threads] = [e["loss"] for e in ev]
    assert losses[1] == losses[3]
    assert all(math.isfinite(x) for x in losses[1])
    assert losses[1][-1] < losses[1][0]
    for bad in (2, 65):
        try:
            MixerExtSpec(**{**base, "wedge_rank": bad}).to_c()
        except ValueError:
            pass
        else:
            raise AssertionError(f"wedge_rank {bad} was accepted")


def test_poisson_mixer_trains_and_matches_across_threads():
    """POISSON (zero-exp Poisson-kernel attention with a learned radius per head) beside MPK:
    learns, matches across thread counts, keeps a GQA-sized cache and one radius per head."""
    lib_path = _get_lib()
    if lib_path is None:
        return
    base = dict(
        vocab=24,
        width=32,
        heads=4,
        kvheads=1,
        layers=2,
        ff=48,
        batch=2,
        time=16,
        layer_mixers=("mpk", "poisson"),
        mpk_states=6,
        delta_chunk=8,
    )
    one_t, one_g = _synth_data(2 * 16, 24, seed=929)
    toks, tgts = one_t * 6, one_g * 6
    opt = OptimizerConfig(lr=1e-2)
    losses = {}
    for threads in (1, 3):
        spec = MixerExtSpec(**base, threads=threads)
        with NativeMixerExt(lib_path, spec, PrecisionPolicy()) as model:
            layout = {t["name"]: t for t in model.tensor_layout()}
            assert "L1.pk_rho" in layout and "L1.wq" in layout and "L1.wo" in layout
            assert layout["L1.pk_rho"]["rows"] * layout["L1.pk_rho"]["cols"] == 4
            assert model.mem_stats()["infer_kv_bytes_per_tok"] == 2 * 8 * 4
            ev = model.train_steps(toks, tgts, steps=6, opt=opt)
            losses[threads] = [e["loss"] for e in ev]
    assert losses[1] == losses[3]
    assert all(math.isfinite(x) for x in losses[1])
    assert losses[1][-1] < losses[1][0]

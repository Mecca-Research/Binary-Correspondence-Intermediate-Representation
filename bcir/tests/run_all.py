"""Dependency-free test runner (works without pytest).

Discovers ``test_*`` callables in the sibling ``test_*`` modules, runs them, and
reports PASS/FAIL. Usable two ways:

    python -m bcir.tests.run_all                       # quick chain (default)
    python -m bcir.tests.run_all --tier c-runtime      # + the C byte-identity tier
    python -m bcir.tests.run_all --tier silicon-degrade # + measured benchmarks (degrade-ok)
    python -m bcir.tests.run_all --tier thorough        # everything (full toolchain + campaigns)
    python -m bcir.tests.run_all -j1                    # force the serial path (safe default: <=2)
    python -m pytest bcir/tests                         # if pytest is installed (same tests)

The suite is dominated by independent compile-and-run tests, but compiler-heavy tests
can each create child processes and substantial scratch state. The safe default is at
most two workers (``fork`` where available, otherwise ``spawn``); ``-j N`` /
``$BCIR_JOBS`` overrides it and explicit ``-j0``/``auto`` opts into all cores. Every worker applies the selected
tier before importing a test module, so capability gating is identical on every host.

Named tiers are an *escalating capability ladder* — each adds what the previous
exposes (``quick`` ⊂ ``c-runtime`` ⊂ ``silicon-degrade`` ⊂ ``thorough``). They work
with the suite's existing self-gating: a tier decides which host tools are *visible*
(via a `shutil.which` gate) and whether the full ``BCIR_THOROUGH`` campaigns run; the
individual C/native/silicon tests already early-return through their own `which(...)`
guards or degrade honestly when a capability is absent, so no per-tier module list has
to be hand-maintained (it would drift). All tests always run; the tier only changes
which of them do real work vs. self-skip.
"""

from __future__ import annotations

import concurrent.futures
import importlib
import multiprocessing
import os
import re
import shutil
import subprocess
import sys
import traceback

from bcir.toolchain import resolve_llvm_tools

# --- named test tiers (the capability ladder) ------------------------------------
# Measured: the ~130 compile / native-execute tests (the C-ABI byte-identity + measured-
# silicon tier) dominate wall-time (~77%); the pure-Python oracle / law / parity coverage
# is ~6%. So by default run_all is the FAST quick chain (~5-6s): hide the C/LLVM toolchain
# so those tests early-return through their existing which(...) guards. Coverage preserved
# in the quick chain: every law R1-R18, all six targets, the StreamPack/ABI *logic*, and the
# budget/RCSP correctness property are pure-Python and still run; only the C *byte-identity*
# and native-*execute* checks defer to a heavier tier (CI runs `thorough`).
_C_COMPILER = {
    "clang",
    "clang++",
    "cc",
    "gcc",
    "g++",
    "ld.lld",
    "lld",
    "ar",
    "objdump",
    "llvm-objdump",
}  # build + inspect the C runtime
_LLVM_JIT_WASM = {"lli", "opt", "llc", "llvm-as", "llvm-link", "wasm-ld", "node"}
_ALL_TOOLCHAIN = _C_COMPILER | _LLVM_JIT_WASM

# tier -> (host tools made visible to which(...), run the full BCIR_THOROUGH campaigns?)
TIERS: dict[str, dict[str, object]] = {
    # pure-Python oracle/law/parity + honest-degrade silicon; instant, runs anywhere.
    "quick": {"visible": frozenset(), "thorough": False},
    # + a C compiler: the freestanding-runtime / StreamPack-ABI byte-identity / C-kernel tier.
    "c-runtime": {"visible": frozenset(_C_COMPILER), "thorough": False},
    # + the measured benchmarks compiled & run in *degrade* mode (assert correctness + valid
    #   measurement, never a faked speedup); the tier you run on real silicon to exercise the
    #   perf syscall / RAPL / cpufreq path, tolerant of a degraded rig (shared CI runner).
    "silicon-degrade": {"visible": frozenset(_C_COMPILER), "thorough": False},
    # everything: full toolchain (LLVM IR / JIT / WASM / native-execute) + the large campaigns.
    "thorough": {"visible": frozenset(_ALL_TOOLCHAIN), "thorough": True},
}
_DEFAULT_TIER = "quick"
_REAL_WHICH = shutil.which
_REAL_SUBPROCESS_RUN = subprocess.run
_BASE_PATH = os.environ.get("PATH", "")
_DEFAULT_CHILD_TIMEOUT_SECONDS = 300.0


def _child_timeout_seconds() -> float:
    raw = os.environ.get("BCIR_TEST_CHILD_TIMEOUT", str(_DEFAULT_CHILD_TIMEOUT_SECONDS))
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError("BCIR_TEST_CHILD_TIMEOUT must be a number") from exc
    if not 1.0 <= value <= 3600.0:
        raise ValueError("BCIR_TEST_CHILD_TIMEOUT must be in [1, 3600] seconds")
    return value


def _bounded_subprocess_run(*args, **kwargs):
    """Bound every compiler/generated-program child launched by the test inventory.

    Individual tests may select a tighter timeout.  The default catches stuck generated
    loops and wedged toolchains without requiring hundreds of call sites to remember a
    resource-control keyword.
    """
    kwargs.setdefault("timeout", _child_timeout_seconds())
    return _REAL_SUBPROCESS_RUN(*args, **kwargs)


def posix_bash() -> str | None:
    """The `bash` on PATH if it is a shell, else None: a Windows runner's `bash` can be the WSL
    launcher, which is named bash and runs nothing. For the tests that run a tool's shell script.

    The probe has the child bound (`_child_timeout_seconds`), and so should those tests' launches: a
    bound on a wedged process, never a timing of one. A Git Bash launch that refused its arguments at
    once has taken over 60 s on a loaded Windows runner. A probe that runs out raises, failing the
    test that asked; it never turns into a skip (docs/security/laws.md L21)."""
    bash = shutil.which("bash")
    if bash is None:
        return None
    probe = subprocess.run(
        [bash, "-c", "echo ok"], capture_output=True, timeout=_child_timeout_seconds()
    )
    return bash if probe.stdout == b"ok\n" else None


def resolve_tier(argv: list[str] | None = None) -> str:
    """Pick the tier: ``--tier X`` > ``$BCIR_TIER`` > (``$BCIR_THOROUGH`` -> thorough) > quick.

    The ``BCIR_THOROUGH`` fallback keeps existing CI (which exports it and calls run_all)
    mapping to the full tier with no workflow change.
    """
    argv = sys.argv[1:] if argv is None else argv
    for i, a in enumerate(argv):
        if a == "--tier" and i + 1 < len(argv):
            tier = argv[i + 1]
            break
        if a.startswith("--tier="):
            tier = a.split("=", 1)[1]
            break
    else:
        tier = os.environ.get("BCIR_TIER") or (
            "thorough" if os.environ.get("BCIR_THOROUGH") else _DEFAULT_TIER
        )
    if tier not in TIERS:
        sys.stderr.write(f"[run_all] unknown tier {tier!r}; choose from {', '.join(TIERS)}\n")
        raise SystemExit(2)
    return tier


def _apply_tier(tier: str) -> None:
    """Install the tier's capability gate *before* any test/bcir module is imported, so both
    `shutil.which(...)` and `from shutil import which` bindings resolve to the gated version and
    module-level `BCIR_THOROUGH` reads (campaign sizes) see the right value."""
    spec = TIERS[tier]
    os.environ["BCIR_TIER"] = tier
    os.environ["PATH"] = _BASE_PATH  # idempotent across repeated tier changes
    shutil.which = _REAL_WHICH  # idempotent across repeated tier changes
    subprocess.run = _bounded_subprocess_run  # every tier bounds child processes
    if spec["thorough"]:
        os.environ["BCIR_THOROUGH"] = "1"
    else:
        os.environ.pop("BCIR_THOROUGH", None)
    visible: frozenset[str] = spec["visible"]  # type: ignore[assignment]
    hidden = _ALL_TOOLCHAIN - visible
    if not hidden:
        # Many historical differential tests ask ``which("clang")`` directly. Promote
        # one supported coherent LLVM installation before those modules import, so an
        # old distro alternative cannot shadow an installed versioned toolchain.
        llvm = resolve_llvm_tools(
            "clang", "llvm-as", "llc", pipeline="thorough test tier", minimum_major=15
        )
        if llvm.ok:
            bins = {os.path.dirname(os.path.realpath(path)) for path in llvm.paths.values()}
            if len(bins) == 1:
                selected = next(iter(bins))
                entries = [
                    entry
                    for entry in os.environ["PATH"].split(os.pathsep)
                    if entry and os.path.abspath(entry) != os.path.abspath(selected)
                ]
                os.environ["PATH"] = os.pathsep.join([selected, *entries])
        return  # thorough: nothing gated

    def _gated_which(cmd, *args, **kwargs):
        base = os.path.basename(str(cmd)).lower()
        if base.endswith(".exe"):
            base = base[:-4]
        family = re.sub(r"-\d+$", "", base)
        return None if family in hidden else _REAL_WHICH(cmd, *args, **kwargs)

    shutil.which = _gated_which


_MODULES = [
    "bcir.tests.test_kbcir",
    "bcir.tests.test_kbcir_measured",
    "bcir.tests.test_linear_layout",
    "bcir.tests.test_planner_compact",
    "bcir.tests.test_native_hydrate",
    "bcir.tests.test_oracle_inventory",
    "bcir.tests.test_delta_chain",
    "bcir.tests.test_alias_facts",
    "bcir.tests.test_streampack_encoder",
    "bcir.tests.test_rcsp",
    "bcir.tests.test_overlap",
    "bcir.tests.test_fusion",
    "bcir.tests.test_calibrator",
    "bcir.tests.test_schedule",
    "bcir.tests.test_schedule_artifact",
    "bcir.tests.test_microbench",
    "bcir.tests.test_calibloop",
    "bcir.tests.test_tile_prior",
    "bcir.tests.test_channel_prior",
    "bcir.tests.test_device_manifest",
    "bcir.tests.test_event_phases",
    "bcir.tests.test_dma",
    "bcir.tests.test_bayescal",
    "bcir.tests.test_moegate",
    "bcir.tests.test_accel",
    "bcir.tests.test_provenance",
    "bcir.tests.test_egraph",
    "bcir.tests.test_memory",
    "bcir.tests.test_twotruth",
    "bcir.tests.test_mapping",
    "bcir.tests.test_operad",
    "bcir.tests.test_hot_cold",
    "bcir.tests.test_line_endings",
    "bcir.tests.test_throttle",
    "bcir.tests.test_portfolio",
    "bcir.tests.test_regret",
    "bcir.tests.test_softdp",
    "bcir.tests.test_targets",
    "bcir.tests.test_channels",
    "bcir.tests.test_channel_plugin",
    "bcir.tests.test_signal_registry",
    "bcir.tests.test_verify",
    "bcir.tests.test_etl",
    "bcir.tests.test_gem",
    "bcir.tests.test_concurrency",
    "bcir.tests.test_frontends",
    "bcir.tests.test_cfront",
    "bcir.tests.test_cfront_diagnostics",
    "bcir.tests.test_cfront_abi",
    "bcir.tests.test_cfront_effects",
    "bcir.tests.test_escape_analysis",
    "bcir.tests.test_movement",
    "bcir.tests.test_cfront_volatile",
    "bcir.tests.test_cfront_fallback",
    "bcir.tests.test_cfront_ipo",
    "bcir.tests.test_cfront_fuzz",
    "bcir.tests.test_cfront_perf",
    "bcir.tests.test_cfront_cli",
    "bcir.tests.test_telemetry",
    "bcir.tests.test_telemetry_security",
    "bcir.tests.test_telemetry_frame",
    "bcir.tests.test_telemetry_envelope",
    "bcir.tests.test_signal_table",
    "bcir.tests.test_telemetry_metrics",
    "bcir.tests.test_telemetry_export",
    "bcir.tests.test_abi",
    "bcir.tests.test_streampack_tool",
    "bcir.tests.test_execution_plan",
    "bcir.tests.test_exec_exact",
    "bcir.tests.test_collector",
    "bcir.tests.test_plan_sign",
    "bcir.tests.test_expectation",
    "bcir.tests.test_dataflow",
    "bcir.tests.test_io_bounds",
    "bcir.tests.test_value_dispatch",
    "bcir.tests.test_csp",
    "bcir.tests.test_poison",
    "bcir.tests.test_transform_export",
    "bcir.tests.test_polyhedral",
    "bcir.tests.test_c_plan_sign",
    "bcir.tests.test_control_plane",
    "bcir.tests.test_live_ring",
    "bcir.tests.test_telemetry_replay",
    "bcir.tests.test_handoff",
    "bcir.tests.test_static_memory",
    "bcir.tests.test_delta_pricing",
    "bcir.tests.test_hazard_frontier",
    "bcir.tests.test_exact_schedule",
    "bcir.tests.test_dispatch_law",
    "bcir.tests.test_regions",
    "bcir.tests.test_workload",
    "bcir.tests.test_artifact_bundle",
    "bcir.tests.test_registry_tool",
    "bcir.tests.test_stackify",
    "bcir.tests.test_stackify_exec",
    "bcir.tests.test_lowering",
    "bcir.tests.test_c_kernel",
    "bcir.tests.test_api",
    "bcir.tests.test_bench",
    "bcir.tests.test_build_manifest",
    "bcir.tests.test_build_install",
    "bcir.tests.test_make",
    "bcir.tests.test_make_rails",
    "bcir.tests.test_make_run",
    "bcir.tests.test_make_twin",
    "bcir.tests.test_latest_toolchain",
    "bcir.tests.test_train_rail",
    "bcir.tests.test_jit",
    "bcir.tests.test_wasm",
    "bcir.tests.test_c_runtime",
    "bcir.tests.test_c_cfront",
    "bcir.tests.test_c_cfront_asm",
    "bcir.tests.test_c_cfront_barrier",
    "bcir.tests.test_c_cfront_portio",
    "bcir.tests.test_cfront_asm_portio_redteam",
    "bcir.tests.test_abi_contract",
    "bcir.tests.test_bounds_provenance",
    "bcir.tests.test_indirect_effect",
    "bcir.tests.test_volatile_atomic_law",
    "bcir.tests.test_provenance_twin",
    "bcir.tests.test_hash_parity",
    "bcir.tests.test_ir_structural_parity",
    "bcir.tests.test_cfront_roundtrip",
    "bcir.tests.test_cfront_link",
    "bcir.tests.test_cfront_constexpr",
    "bcir.tests.test_driver_gpio",
    "bcir.tests.test_uart_model",
    "bcir.tests.test_uart_laws",
    "bcir.tests.test_uart_driver",
    "bcir.tests.test_c_channel",
    "bcir.tests.test_cpp_handoff",
    "bcir.tests.test_memory_model",
    "bcir.tests.test_codegen",
    "bcir.tests.test_async",
    "bcir.tests.test_perf",
    "bcir.tests.test_allocator",
    "bcir.tests.test_cim",
    "bcir.tests.test_resident_egraph",
    "bcir.tests.test_specialist",
    "bcir.tests.test_sensing",
    "bcir.tests.test_ring",
    "bcir.tests.test_fuzzy_routing",
    "bcir.tests.test_dvfs",
    "bcir.tests.test_silicon",
    "bcir.tests.test_persistent_oracles",
    "bcir.tests.test_precision",
    "bcir.tests.test_precision_contracts",
    "bcir.tests.test_geometric_growth",
    "bcir.tests.test_semigroup_analytic",
    "bcir.tests.test_quantize",
    "bcir.tests.test_lowbit",
    "bcir.tests.test_native_ai",
    "bcir.tests.test_matmul",
    "bcir.tests.test_matmul_law_parity",
    "bcir.tests.test_activation",
    "bcir.tests.test_activation_law_parity",
    "bcir.tests.test_conv",
    "bcir.tests.test_conv_law_parity",
    "bcir.tests.test_attention",
    "bcir.tests.test_attention_law_parity",
    "bcir.tests.test_transformer",
    "bcir.tests.test_transformer_grads",
    "bcir.tests.test_adaptive_transformer",
    "bcir.tests.test_arch_ops",
    "bcir.tests.test_mpa",
    "bcir.tests.test_byte_latent",
    "bcir.tests.test_sequence_interfaces",
    "bcir.tests.test_shape_dtype_laws",
    "bcir.tests.test_train_graph",
    "bcir.tests.test_train_pack_exec",
    "bcir.tests.test_train_c_kernels",
    "bcir.tests.test_native_decoder",
    "bcir.tests.test_native_launch",
    "bcir.tests.test_native_choose",
    "bcir.tests.test_native_dispatch",
    "bcir.tests.test_native_measured",
    "bcir.tests.test_native_place",
    "bcir.tests.test_native_run_pack",
    "bcir.tests.test_native_run_program",
    "bcir.tests.test_native_program",
    "bcir.tests.test_native_layouts",
    "bcir.tests.test_model_manifest",
    "bcir.tests.test_model_tokenizer",
    "bcir.tests.test_model_decode",
    "bcir.tests.test_model_quantized",
    "bcir.tests.test_model_ingest",
    "bcir.tests.test_model_weights_io",
    "bcir.tests.test_decoder_program",
    "bcir.tests.test_decoder_gem",
    "bcir.tests.test_qualification",
    "bcir.tests.test_model_assets",
    "bcir.tests.test_model_assessment",
    "bcir.tests.test_hardware_rl",
    "bcir.tests.test_ham_memory_fabric",
    "bcir.tests.test_tmsao",
    "bcir.tests.test_performance_audit",
    "bcir.tests.test_model_spm",
    "bcir.tests.test_model_serve",
    "bcir.tests.test_hosted_model_spec",
    "bcir.tests.test_hosted_training_pipeline",
    "bcir.tests.test_unicode_training",
    "bcir.tests.test_paged_kv",
    "bcir.tests.test_decode_c_kernels",
    "bcir.tests.test_recurrent",
    "bcir.tests.test_classical",
    "bcir.tests.test_unsupervised",
    "bcir.tests.test_autodiff",
    "bcir.tests.test_autodiff_closure",
    "bcir.tests.test_autodiff_advanced",
    "bcir.tests.test_autodiff_kernel",
    "bcir.tests.test_autodiff_law",
    "bcir.tests.test_losses",
    "bcir.tests.test_optimizers",
    "bcir.tests.test_training",
    "bcir.tests.test_blas_gemm",
    "bcir.tests.test_fftw",
    "bcir.tests.test_fftw2",
    "bcir.tests.test_cerf",
    "bcir.tests.test_lapack",
    "bcir.tests.test_numerical_providers",
    "bcir.tests.test_ols",
    "bcir.tests.test_pca",
    "bcir.tests.test_gsl",
    "bcir.tests.test_sleef",
    "bcir.tests.test_area_b_redteam",
    "bcir.tests.test_sycl_channel",
    "bcir.tests.test_sycl_dispatch",
    "bcir.tests.test_sycl_reduce_matmul",
    "bcir.tests.test_differential",
    "bcir.tests.test_target_matrix",
    "bcir.tests.test_c23_kernels",
    "bcir.tests.test_q8_embed",
    "bcir.tests.test_etl_binrec",
    "bcir.tests.test_asn1_x690",
    "bcir.tests.test_asn1_streampack",
    "bcir.tests.test_asn1_execution_plan",
    "bcir.tests.test_asn1_control_plane",
    "bcir.tests.test_asn1_unicode",
    "bcir.tests.test_knowledge_epoch",
    "bcir.tests.test_query_program",
    "bcir.tests.test_query_batch",
    "bcir.tests.test_equijoin",
    "bcir.tests.test_asn1_artifact_bundle",
    "bcir.tests.test_c_asn1",
    "bcir.tests.test_asn1_law_parity",
    "bcir.tests.test_asn1_frontend",
    "bcir.tests.test_asn1_corpus",
    "bcir.tests.test_asn1_3gpp",
    "bcir.tests.test_asn1_bodies",
    "bcir.tests.test_asn1_codecs",
    "bcir.tests.test_asn1_x680",
    "bcir.tests.test_asn1_x680_values",
    "bcir.tests.test_asn1_subtypes",
    "bcir.tests.test_asn1_order",
    "bcir.tests.test_asn1_expansion",
    "bcir.tests.test_asn1_look_ups",
    "bcir.tests.test_asn1_one_message",
    "bcir.tests.test_asn1_definitions",
    "bcir.tests.test_asn1_x681",
    "bcir.tests.test_asn1_x682",
    "bcir.tests.test_asn1_x682_codecs",
    "bcir.tests.test_asn1_x682_values",
    "bcir.tests.test_asn1_set_order",
    "bcir.tests.test_asn1_x683",
    "bcir.tests.test_asn1_extension_additions",
    "bcir.tests.test_asn1_later_versions",
    "bcir.tests.test_asn1_x692",
    "bcir.tests.test_asn1_x692_bits",
    "bcir.tests.test_asn1_x692_random",
    "bcir.tests.test_asn1_x692_sets",
    "bcir.tests.test_asn1_x693",
    "bcir.tests.test_asn1_x696",
    "bcir.tests.test_asn1_x697",
    "bcir.tests.test_asn1_x697_notation",
    "bcir.tests.test_asn1_if2",
    # BCIR-GEN, the lexer and parser generator (docs/languages/BCIR_GENERATOR_ROADMAP.md)
    "bcir.tests.test_gen_regex",
    "bcir.tests.test_gen_gir",
    "bcir.tests.test_gen_automata",
    "bcir.tests.test_gen_lexer",
    "bcir.tests.test_gen_parser",
    "bcir.tests.test_gen_asn1_lexical",
    "bcir.tests.test_gen_c",
    "bcir.tests.test_gen_cli",
    "bcir.tests.test_c_asn1_streampack",
    "bcir.tests.test_asn1_oer",
    "bcir.tests.test_asn1_oer_sizes",
    "bcir.tests.test_asn1_cgen",
    "bcir.tests.test_asn1_cgen_forms",
    "bcir.tests.test_asn1_cgen_names",
    "bcir.tests.test_asn1_cgen_later",
    "bcir.tests.test_cgen_ecn",
    "bcir.tests.test_cgen_ecn_codec",
    "bcir.tests.test_cgen_ecn_frame",
    "bcir.tests.test_its_security",
    "bcir.tests.test_asn1_constraints",
    "bcir.tests.test_asn1_per",
    "bcir.tests.test_asn1_per_strictness",
    "bcir.tests.test_asn1_per_visibility",
    "bcir.tests.test_asn1_per_presence",
    "bcir.tests.test_asn1_one_value",
    "bcir.tests.test_asn1_if4",
    "bcir.tests.test_asn1_if5",
    "bcir.tests.test_asn1_if6",
    "bcir.tests.test_asn1_if7",
    "bcir.tests.test_asn1_placement",
    "bcir.tests.test_asn1_placement_record",
    "bcir.tests.test_asn1_views",
    "bcir.tests.test_asn1_imports",
    "bcir.tests.test_asn1_pdv",
    "bcir.tests.test_asn1_time_types",
    "bcir.tests.test_asn1_cgen_iri",
    "bcir.tests.test_asn1_cgen_times",
    "bcir.tests.test_asn1_cgen_duration",
    "bcir.tests.test_asn1_real_bases",
    "bcir.tests.test_asn1_real_constraints",
    "bcir.tests.test_asn1_seen_constraints",
    "bcir.tests.test_asn1_worked_example",
    "bcir.tests.test_asn1_canonical_text",
    "bcir.tests.test_abnf",
    "bcir.tests.test_abnf_bind",
    "bcir.tests.test_abnf_native",
    "bcir.tests.test_abnf_qualify",
    "bcir.tests.test_csn1",
    "bcir.tests.test_cbor",
    "bcir.tests.test_cddl",
    "bcir.tests.test_xsd_regex",
    "bcir.tests.test_refusals",
    "bcir.tests.test_reading_in_proportion",
    "bcir.tests.test_msgpack_sdxf",
    "bcir.tests.test_xdr",
    "bcir.tests.test_protobuf",
    "bcir.tests.test_xml10",
    "bcir.tests.test_contract",
    "bcir.tests.test_crypto",
    "bcir.tests.test_crypto_evercrypt",
    "bcir.tests.test_pkix",
    "bcir.tests.test_cms",
    "bcir.tests.test_cms_recipients",
    "bcir.tests.test_smime",
    "bcir.tests.test_tls",
    "bcir.tests.test_tls_traced",
    "bcir.tests.test_net",
    "bcir.tests.test_http",
    "bcir.tests.test_transport",
    "bcir.tests.test_compare",
    "bcir.tests.test_jsonfmt",
    "bcir.tests.test_jsondocs",
    "bcir.tests.test_asn1_canonical_bytes",
    "bcir.tests.test_execution_scope",
    "bcir.tests.test_gemplus_baseline",
    "bcir.tests.test_gemplus_floors",
    "bcir.tests.test_ot_contract",
    "bcir.tests.test_ab_audit",
    "bcir.tests.test_call_counts",
    "bcir.tests.test_irdl_inventory",
    "bcir.tests.test_mlir_fixture_inventory",
    "bcir.tests.test_mlir_lit_suite",
    "bcir.tests.test_structural_corpus",
    "bcir.tests.test_asn1_text_rails",
    "bcir.tests.test_certificate_identity",
    "bcir.tests.test_verify_fail_closed",
    "bcir.tests.test_asn1_per_canonical",
    "bcir.tests.test_asn1_per_basic",
    "bcir.tests.test_asn1_per_roots",
    "bcir.tests.test_asn1_per_fragments",
    "bcir.tests.test_asn1_per_value_model",
    "bcir.tests.test_asn1_objects",
    "bcir.tests.test_asn1_parameterization",
    "bcir.tests.test_asn1_recursion",
    "bcir.tests.test_asn1_random_values",
    "bcir.tests.test_asn1_tagged_types",
    "bcir.tests.test_asn1_null",
    "bcir.tests.test_asn1_xer",
    "bcir.tests.test_asn1_xer_peer",
    "bcir.tests.test_c_xer",
    "bcir.tests.test_asn1_ecn",
    "bcir.tests.test_asn1_ecn_user",
    "bcir.tests.test_asn1_ecn_syntax",
    "bcir.tests.test_asn1_ecn_transform",
    "bcir.tests.test_asn1_ecn_repetition",
    "bcir.tests.test_asn1_ecn_constructors",
    "bcir.tests.test_asn1_ecn_containers",
    "bcir.tests.test_asn1_ecn_mapping",
    "bcir.tests.test_asn1_ecn_link",
    "bcir.tests.test_asn1_ecn_param",
    "bcir.tests.test_asn1_ecn_encode",
    "bcir.tests.test_asn1_ecn_checksum",
    "bcir.tests.test_asn1_ecn_law_parity",
    "bcir.tests.test_asn1_ecn_frame",
    "bcir.tests.test_asn1_jer",
    "bcir.tests.test_asn1_selection",
    "bcir.tests.test_asn1_jer_bounded",
    "bcir.tests.test_asn1_jer_plan",
    "bcir.tests.test_asn1_jer_bounds",
    "bcir.tests.test_asn1_jer_peer",
    "bcir.tests.test_asn1_dialect",
    "bcir.tests.test_asn1_emit",
    "bcir.tests.test_c_emit",
    "bcir.tests.test_cpp_jer_simd",
    "bcir.tests.test_cpp_jer_index",
    "bcir.tests.test_cpp_exact",
    "bcir.tests.test_cpp_csp",
    "bcir.tests.test_cpp_diff",
    "bcir.tests.test_cpp_io_bounds",
    "bcir.tests.test_cpp_dataflow",
    "bcir.tests.test_cpp_expectation",
    "bcir.tests.test_cpp_dispatch",
    "bcir.tests.test_cpp_static_memory",
    "bcir.tests.test_cpp_joint",
    "bcir.tests.test_cpp_objectives",
    "bcir.tests.test_cpp_scope",
    "bcir.tests.test_cpp_regions",
    "bcir.tests.test_cpp_movement",
    "bcir.tests.test_cpp_context_shard",
    "bcir.tests.test_cpp_asn1_front",
    "bcir.tests.test_cpp_asn1_lower",
    "bcir.tests.test_asn1_simd_hosts",
    "bcir.tests.test_asn1_graph",
    "bcir.tests.test_asn1_program",
    "bcir.tests.test_asn1_staged",
    "bcir.tests.test_asn1_surface",
    "bcir.tests.test_asn1_manifest",
    "bcir.tests.test_asn1_certified",
    "bcir.tests.test_asn1_calibration",
    "bcir.tests.test_asn1_native_bench",
    "bcir.tests.test_c_jer",
    "bcir.tests.test_c_oer",
    "bcir.tests.test_c_per",
    "bcir.tests.test_c_per_plan",
    "bcir.tests.test_native_object_gate",
    "bcir.tests.test_c_executor",
    "bcir.tests.test_c_encoder",
    "bcir.tests.test_c_streampack_listing",
    "bcir.tests.test_c_bundle_listing",
    "bcir.tests.test_c_bpe_tokenizer",
    "bcir.tests.test_c_spm_tokenizer",
    "bcir.tests.test_c_etl",
    "bcir.tests.test_c_rng",
    "bcir.tests.test_c_digest_hw",
    "bcir.tests.test_c_tokload",
    "bcir.tests.test_c_dma",
    "bcir.tests.test_c_serve",
    "bcir.tests.test_c_devman",
    "bcir.tests.test_c_prom",
    "bcir.tests.test_c_rcsp",
    "bcir.tests.test_csub_ratchet",
    "bcir.tests.test_verify_cost",
    "bcir.tests.test_precision_lowering",
    "bcir.tests.test_bundle",
    "bcir.tests.test_barrier_ordering",
    "bcir.tests.test_fusion_matmul_activation",
    "bcir.tests.test_fusion_matmul_activation_law_parity",
    "bcir.tests.test_inference_kernel",
    "bcir.tests.test_calling_side_tuning",
    "bcir.tests.test_layout_pivot",
    "bcir.tests.test_layout_pivot_law_parity",
    "bcir.tests.test_cache_predict",
    "bcir.tests.test_cache_contention_law_parity",
    "bcir.tests.test_compose",
    "bcir.tests.test_compose_differential",
    "bcir.tests.test_proof",
    "bcir.tests.test_verify_differential",
    "bcir.tests.test_smart_laws",
    "bcir.tests.test_timing_laws",
    "bcir.tests.test_lifetime_laws",
    "bcir.tests.test_fuzz",
    "bcir.tests.test_measured_silicon",
    "bcir.tests.test_silicon_runbook",
    "bcir.tests.test_clang_compare",
    "bcir.tests.test_tiers",
    "bcir.tests.test_toolchain",
    "bcir.tests.test_security_hardening",
    "bcir.tests.test_security_assurance",
    "bcir.tests.test_perf_budget",
    "bcir.tests.test_import_quarantine",
    "bcir.tests.test_docs_claims",
    "bcir.tests.test_red_sweep",
    "bcir.tests.test_ubsan_witnesses",
    "bcir.tests.test_registry_complete",
]


_TIER_BLURB = {
    "quick": "pure-Python oracle/law/parity + honest-degrade silicon (toolchain hidden)",
    "c-runtime": "+ C compiler: freestanding-runtime / StreamPack-ABI byte-identity / C kernels",
    "silicon-degrade": "+ measured benchmarks in degrade mode (correctness + valid measurement, "
    "no faked speedup)",
    "thorough": "everything: full toolchain (IR/JIT/WASM/native) + the large campaigns",
}


# Top-level trees that live in the REPOSITORY but are not shipped in the
# wheel (`[tool.setuptools.packages.find] include = ["bcir*"]`). Test
# modules that import them can only run from a source checkout.
_REPO_ONLY_TREES = ("tools",)


# Modules whose TESTS read repository assets the wheel does not ship —
# `tools/` scripts, the `mlir/` tree, `docs/`, `runtime/c` sources,
# committed corpora, build outputs. Import-time failure catches only the
# ones that import such a tree; these import cleanly and then fail on the
# first missing asset, so they are classified by declaration instead,
# BEFORE import. In a source checkout the registry is inert: every one of
# them runs.
#
# TIER MATTERS when regenerating. The quick tier hides host toolchains
# behind its `which` gate, so the C-compiling modules SELF-SKIP there and
# look clean; at `--tier c-runtime` the compiler is visible and they reach
# for `runtime/c` sources that are not in the wheel. Regenerate at the
# highest tier the host supports, not the default one.
#
# To regenerate: install the wheel into a clean venv, run this module at
# `--tier c-runtime` (or higher), and collect the modules of any FAIL
# lines. Do it PER TEST, not per module: five entries here excluded a whole
# module for one dependent test, hiding 91 runnable ones between them, and
# two of those five were not classification errors at all -- they were a
# missing package-data entry and a resource opened through a
# working-directory-relative path. Read a candidate entry as a question
# about the PACKAGE first (L21) and about the test second.
#
# Beware the import trap when regenerating: importing this module from the
# CHECKOUT binds `bcir` to the repository, so every module under test then
# comes from there and the whole survey reports clean. Read the registry as
# text, or run entirely inside the installed tree.
_REPO_ONLY_MODULES = frozenset(
    {
        "bcir.tests.test_arch_ops",
        "bcir.tests.test_mpa",
        "bcir.tests.test_artifact_bundle",
        "bcir.tests.test_execution_plan",
        "bcir.tests.test_c_plan_sign",
        "bcir.tests.test_asn1_calibration",
        "bcir.tests.test_asn1_dialect",
        "bcir.tests.test_asn1_ecn_law_parity",
        "bcir.tests.test_asn1_frontend",
        "bcir.tests.test_asn1_graph",
        "bcir.tests.test_asn1_law_parity",
        "bcir.tests.test_asn1_native_bench",
        "bcir.tests.test_asn1_placement_record",
        "bcir.tests.test_asn1_simd_hosts",
        "bcir.tests.test_asn1_surface",
        "bcir.tests.test_build_manifest",
        "bcir.tests.test_build_install",
        "bcir.tests.test_make_rails",
        "bcir.tests.test_make_twin",
        "bcir.tests.test_latest_toolchain",
        "bcir.tests.test_train_rail",
        "bcir.tests.test_c_asn1",
        "bcir.tests.test_c_asn1_streampack",
        "bcir.tests.test_c_bundle_listing",
        "bcir.tests.test_c_cfront",
        "bcir.tests.test_c_channel",
        "bcir.tests.test_c_emit",
        "bcir.tests.test_c_encoder",
        "bcir.tests.test_c_executor",
        "bcir.tests.test_c_jer",
        "bcir.tests.test_c_oer",
        "bcir.tests.test_c_per",
        "bcir.tests.test_c_per_plan",
        "bcir.tests.test_c_runtime",
        "bcir.tests.test_c_streampack_listing",
        "bcir.tests.test_c_xer",
        "bcir.tests.test_cfront",
        "bcir.tests.test_cfront_link",
        "bcir.tests.test_cfront_roundtrip",
        "bcir.tests.test_channel_plugin",
        "bcir.tests.test_cpp_handoff",
        "bcir.tests.test_cpp_jer_index",
        "bcir.tests.test_cpp_jer_simd",
        "bcir.tests.test_decode_c_kernels",
        "bcir.tests.test_device_manifest",
        "bcir.tests.test_differential",
        "bcir.tests.test_docs_claims",
        "bcir.tests.test_line_endings",
        "bcir.tests.test_red_sweep",
        "bcir.tests.test_ubsan_witnesses",
        "bcir.tests.test_driver_gpio",
        "bcir.tests.test_etl_binrec",
        "bcir.tests.test_event_phases",
        "bcir.tests.test_gemplus_baseline",
        "bcir.tests.test_gemplus_floors",
        "bcir.tests.test_ot_contract",
        "bcir.tests.test_ab_audit",
        "bcir.tests.test_irdl_inventory",
        "bcir.tests.test_mlir_fixture_inventory",
        "bcir.tests.test_mlir_lit_suite",
        "bcir.tests.test_structural_corpus",
        "bcir.tests.test_hosted_model_spec",
        "bcir.tests.test_import_quarantine",
        "bcir.tests.test_ir_structural_parity",
        "bcir.tests.test_lowbit",
        "bcir.tests.test_microbench",
        "bcir.tests.test_model_assets",
        "bcir.tests.test_model_weights_io",
        "bcir.tests.test_decoder_gem",
        "bcir.tests.test_qualification",
        "bcir.tests.test_native_ai",
        "bcir.tests.test_native_object_gate",
        "bcir.tests.test_provenance_twin",
        "bcir.tests.test_q8_embed",
        "bcir.tests.test_security_assurance",
        "bcir.tests.test_security_hardening",
        "bcir.tests.test_silicon_runbook",
        "bcir.tests.test_sycl_channel",
        "bcir.tests.test_sycl_dispatch",
        "bcir.tests.test_target_matrix",
        "bcir.tests.test_telemetry_frame",
        "bcir.tests.test_toolchain",
        "bcir.tests.test_train_c_kernels",
        "bcir.tests.test_native_decoder",
        "bcir.tests.test_train_pack_exec",
        "bcir.tests.test_verify_differential",
    }
)


def _is_source_checkout() -> bool:
    """True when this runner is executing out of the repository itself."""
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return os.path.isfile(os.path.join(root, "pyproject.toml")) and all(
        os.path.isdir(os.path.join(root, tree)) for tree in _REPO_ONLY_TREES
    )


def _collect_tests() -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Import every module and return the flat (module, test) work list, in declared module order
    then alphabetical test order (so a serial run is byte-identical to the historic behaviour).

    Also returns the modules skipped because they need repository-only
    assets. The wheel ships `bcir.tests.*` but not `tools/`, `mlir/`,
    `docs/` or the committed corpora, so in an INSTALLED environment such a
    module either raises `ModuleNotFoundError` during discovery — taking the
    whole suite down before a single test runs — or imports cleanly and then
    fails on the first missing asset. Both are classified here: the declared
    registry catches the second kind before import, the import guard is the
    backstop for the first. A skip is honest only where the absence is
    expected: in a source checkout every asset is present, so the registry
    is inert and any import error is still fatal.
    """
    pairs: list[tuple[str, str]] = []
    skipped: list[tuple[str, str]] = []
    source = _is_source_checkout()
    for modname in _MODULES:
        if not source and modname in _REPO_ONLY_MODULES:
            # Classified before import: these modules import cleanly and only
            # fail once a test reaches for an asset the package never shipped.
            skipped.append((modname, "repository assets"))
            continue
        try:
            mod = importlib.import_module(modname)
        except ModuleNotFoundError as exc:
            missing = (exc.name or "").split(".")[0]
            if source or missing not in _REPO_ONLY_TREES:
                raise
            skipped.append((modname, missing))
            continue
        for name in sorted(dir(mod)):
            if name.startswith("test_") and callable(getattr(mod, name)):
                pairs.append((modname, name))
    return pairs, skipped


def _run_one(pair: tuple[str, str]) -> tuple[str, str, str | None]:
    """Run one test function and return (module, test, traceback-or-None)."""
    modname, name = pair
    try:
        getattr(importlib.import_module(modname), name)()
    except Exception:  # noqa: BLE001 - capture every failure for the parent to report
        return modname, name, traceback.format_exc()
    return modname, name, None


def _worker_init(tier: str) -> None:
    """Apply capability gating before a forked or spawned worker imports tests."""
    _apply_tier(tier)


def _pool_context():
    """Use cheap fork inheritance where supported and portable spawn elsewhere."""
    method = "fork" if "fork" in multiprocessing.get_all_start_methods() else "spawn"
    return multiprocessing.get_context(method)


def _resolve_shard(argv: list[str] | None = None) -> tuple[int, int]:
    """Parse ``--shard I/N``: run the Ith of N disjoint slices. Default ``1/1`` (all).

    The slice is a STRIDE (`pairs[i-1::n]`, I being 1-based), not a contiguous block. That matters because the
    per-test cost is wildly uneven -- `test_c_cfront` alone is ~60% of the suite's CPU and
    its tests are adjacent in discovery order, so contiguous blocks would put nearly all of
    it in one shard and the split would buy almost nothing. Striding interleaves the
    expensive module across every shard.

    The union of all N shards is exactly the full inventory and the shards are disjoint, so
    sharding cannot silently drop a test -- which is the property that makes it safe to
    split a conformance suite across CI jobs at all.
    """
    argv = list(sys.argv[1:] if argv is None else argv)
    raw: str | None = None
    for i, a in enumerate(argv):
        if a == "--shard" and i + 1 < len(argv):
            raw = argv[i + 1]
            break
        if a.startswith("--shard="):
            raw = a.split("=", 1)[1]
            break
    if raw is None:
        return (1, 1)
    try:
        index, count = (int(part) for part in raw.split("/", 1))
    except ValueError:
        sys.stderr.write(f"[run_all] --shard needs I/N, got {raw!r}\n")
        raise SystemExit(2) from None
    if not (count >= 1 and 1 <= index <= count):
        sys.stderr.write(f"[run_all] --shard {raw} is out of range\n")
        raise SystemExit(2)
    return (index, count)


def _resolve_jobs(argv: list[str] | None = None) -> int:
    """Resolve a bounded worker count.

    ``-j N`` / ``--jobs N`` argv takes precedence over ``$BCIR_JOBS``. No
    setting, a malformed setting, or a missing option value uses the safe
    ``min(cpu, 2)`` default. ``-j0``/``auto`` is the explicit all-core opt-in;
    numeric values clamp to ``[1, cpu]``.
    """
    val: str | None = None
    argv = list(sys.argv[1:] if argv is None else argv)
    for i, a in enumerate(argv):
        if a in ("-j", "--jobs") and i + 1 < len(argv):
            val = argv[i + 1]
            break
        if a.startswith("-j") and a != "-j":
            val = a[2:]
            break
        if a.startswith("--jobs="):
            val = a.split("=", 1)[1]
            break
    if val is None:
        val = os.environ.get("BCIR_JOBS")
    cpu = os.cpu_count() or 1
    safe_default = min(cpu, 2)
    if val is None:
        return safe_default
    if val in ("auto", "0"):
        return cpu
    try:
        return max(1, min(cpu, int(val)))
    except ValueError:
        return safe_default


def main() -> int:
    if "-h" in sys.argv or "--help" in sys.argv:
        print("usage: python -m bcir.tests.run_all [--tier TIER] [-j N] [--shard I/N]")
        print("       python -m bcir.tests.run_all --list-tiers")
        print("safe default: at most 2 workers; -j0 or --jobs=auto opts into all cores")
        return 0
    if "--list-tiers" in sys.argv:
        print("tiers (escalating capability ladder):")
        for name in TIERS:
            print(f"  {name:<16} {_TIER_BLURB[name]}")
        return 0
    tier = resolve_tier()
    _apply_tier(tier)  # gate the toolchain BEFORE importing test modules
    jobs = _resolve_jobs()
    shard, shards = _resolve_shard()
    print(
        f"[run_all] tier={tier} — {_TIER_BLURB[tier]}  (jobs={jobs}"
        + (f", shard {shard}/{shards}" if shards > 1 else "")
        + ")\n"
    )
    pairs, skipped = _collect_tests()  # stable discovery; fork also benefits from the warm imports
    for modname, tree in skipped:
        # Never a silent thinning: a run that inspects less than the full
        # registry says so, by name, on every host that does it.
        detail = (
            f"needs the repo-only '{tree}/' tree"
            if tree != "repository assets"
            else "needs repository assets"
        )
        print(f"[run_all] SKIP {modname} ({detail}; not shipped in the wheel)")
    if skipped:
        print()
    total = len(pairs)
    if shards > 1:
        pairs = pairs[shard - 1 :: shards]
        print(f"[run_all] shard {shard}/{shards}: {len(pairs)} of {total} tests\n")
    passed = failed = 0

    def _report(modname: str, name: str, tb: str | None) -> None:
        nonlocal passed, failed
        if tb is None:
            passed += 1
            print(f"PASS {modname}.{name}")
        else:
            failed += 1
            print(f"FAIL {modname}.{name}\n{tb}", end="")

    if jobs <= 1:
        for pair in pairs:  # the historic serial path, unchanged
            _report(*_run_one(pair))
    else:
        # Fork where available; otherwise spawn. The initializer installs the tier gate before any
        # worker test import. ProcessPoolExecutor workers are NON-daemonic, so a test that spawns its
        # own pool still works. `.map` preserves submission order for a stable log; chunksize=1
        # dispatches one test at a time so a worker that frees up pulls the next -- natural load
        # balancing for the very uneven per-test compile cost (the C twin's build cache is a
        # worker-process global, so it is still built once per worker).
        ctx = _pool_context()
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=jobs, mp_context=ctx, initializer=_worker_init, initargs=(tier,)
        ) as pool:
            for res in pool.map(_run_one, pairs, chunksize=1):
                _report(*res)

    suffix = f" (shard {shard}/{shards} of {total} total)" if shards > 1 else ""
    skip_note = f", {len(skipped)} modules skipped" if skipped else ""
    print(f"\n{passed} passed, {failed} failed{skip_note}{suffix}")
    if not pairs:
        # Anti-vacuity: a suite that ran nothing has not passed.
        print("[run_all] INVALID/VACUOUS: no tests were collected")
        return 1
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

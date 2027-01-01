#!/usr/bin/env bash
# check_solver.sh -- the gate of the hosted C++ solver library (runtime/cpp): each solver behind its C ABI --
# PORT-5's exact scheduler (bcir_exact.cpp, bcir_exact.h), PORT-6's finite-domain solver (bcir_csp.cpp,
# bcir_csp.h), its plan and certificate diff (bcir_diff.cpp, bcir_diff.h), its data-movement bounds
# (bcir_io_bounds.cpp, bcir_io_bounds.h), its dataflow regions (bcir_dataflow.cpp, bcir_dataflow.h), its expected
# cost (bcir_expectation.cpp, bcir_expectation.h), its dispatch law (bcir_dispatch.cpp, bcir_dispatch.h), its
# static memory layouts (bcir_static_memory.cpp, bcir_static_memory.h), its joint schedule x memory optimum
# (bcir_joint.cpp, bcir_joint.h), its typed objective registry (bcir_objectives.cpp, bcir_objectives.h,
# bcir_objectives.hpp), the execution scope a certificate is about (bcir_scope.cpp, bcir_scope.h), the typed
# regions over the claim DAG with their depth-two nest model (bcir_regions.cpp, bcir_regions.h), data movement as a
# checked transformation (bcir_movement.cpp, bcir_movement.h), PORT-8's context-shard manifests and quiescent
# activation (bcir_context_shard.cpp, bcir_context_shard.h) and PORT-9's ASN.1 front end, its lexer, parser and
# printer (bcir_asn1_front.cpp, bcir_asn1_front.h) and its lowering with IF-1's census (bcir_asn1_lower.cpp,
# bcir_asn1_lower.h) -- over the
# library's shared memory and errors (bcir_solver.hpp), and the runtime's one SHA-256 (runtime/c/bcir_sha256.c,
# bcir_base's), which the library links and never copies.
#
# The library is C++23 behind a C ABI (the native port audit's rules, docs/research/BCIR_NATIVE_PORT_AUDIT_2026-11-09.md
# section 4.4). What is checked HERE:
#
#   1. THE BUILD. Warning-clean under C++23 with -Wpedantic and without RTTI, on every C++ compiler present: the
#      library uses no RTTI, and C++23 is the CI floor's (GCC 13, Clang 18 over libstdc++ 13 through the
#      bcir_expected.hpp shim).
#   2. THE FACADE. The library's objects define the facades' strong symbols and no other -- no C++ name crosses the
#      ABI -- and no static initializer: the library has no global state to construct.
#   3. THE CONTRACTS. Each solver's test_<solver>: every refusal, the budget's stops, determinism, and every
#      allocation of a run refused in turn (NOMEM, nothing left live).
#   4. ASan + UBSan over the contracts and over each fuzz_<solver>'s generated replay (its invariants: the statuses,
#      the certificate's order, every answer checked by the fuzzer's own reading of the problem, determinism,
#      allocation discipline).
#   5. libFuzzer over each facade, bounded (FUZZ_SOLVER_RUNS, default 20000), where a clang++ with compiler-rt is
#      present (CLANGXX names one).
#
# The PARITY with the oracle is not here: bcir/tests/test_cpp_exact.py, test_cpp_csp.py, test_cpp_diff.py,
# test_cpp_io_bounds.py, test_cpp_dataflow.py, test_cpp_expectation.py, test_cpp_dispatch.py,
# test_cpp_static_memory.py, test_cpp_joint.py, test_cpp_objectives.py, test_cpp_scope.py, test_cpp_regions.py,
# test_cpp_movement.py, test_cpp_context_shard.py, test_cpp_asn1_front.py and test_cpp_asn1_lower.py hold each
# solver's text driver to the oracle over its generated corpus, and check every answer with code that shares nothing
# with it.
#
# Self-skips (exit 0) when no C++23 compiler is present, like the other C++ gates; a sanitizer or libFuzzer runtime
# the host lacks is a SKIP line naming it, never a pass.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
C="${ROOT}/runtime/c"
CPP="${ROOT}/runtime/cpp"

CXX="${CXX:-}"
if [ -z "${CXX}" ]; then
  for candidate in clang++ g++ c++; do
    if command -v "${candidate}" >/dev/null 2>&1; then CXX="${candidate}"; break; fi
  done
fi
if [ -z "${CXX}" ]; then
  echo "SKIP: no C++ compiler; the hosted solver library is optional by design"
  exit 0
fi

tmp="$(mktemp -d)"
trap 'rm -rf "${tmp}"' EXIT

printf '#include <memory_resource>\nint main(){std::pmr::monotonic_buffer_resource r; return 0;}\n' > "${tmp}/probe.cpp"
if ! "${CXX}" -std=c++23 "${tmp}/probe.cpp" -o "${tmp}/probe" 2>/dev/null; then
  echo "SKIP: ${CXX} does not build C++23 with <memory_resource>; the hosted solver library needs both"
  exit 0
fi

strict=(-std=c++23 -O2 -Wall -Wextra -Wpedantic -Werror -I "${C}" -I "${CPP}")
# Each solver: its name (bcir_<name>.cpp, test_<name>.cpp, fuzz_<name>.cpp) and its facade's symbols.
solvers=("exact:bcir_exact_schedule" "csp:bcir_csp_solve" "diff:bcir_diff_bounds bcir_diff_empty bcir_diff_plans"
         "io_bounds:bcir_io_optimal bcir_io_pebble_bound bcir_io_roofline"
         "dataflow:bcir_df_sdf_model bcir_df_timed_model" "expectation:bcir_ex_expected bcir_ex_loop_trips"
         "dispatch:bcir_dp_dispatch bcir_dp_dispatch_by_value bcir_dp_priced_budget bcir_dp_priced_out bcir_dp_ranked"
         "static_memory:bcir_sm_best_fit bcir_sm_exact bcir_sm_first_fit bcir_sm_incumbent bcir_sm_lower_bound"
         "joint:bcir_jt_optimum bcir_jt_sequential"
         "objectives:bcir_ob_admit bcir_ob_better bcir_ob_combine bcir_ob_dag_best_path bcir_ob_dag_path_sum bcir_ob_dominates bcir_ob_expect_combine bcir_ob_expect_select bcir_ob_frontier bcir_ob_lookup bcir_ob_name bcir_ob_pareto_better bcir_ob_pareto_combine bcir_ob_pareto_select bcir_ob_select bcir_ob_verify"
         "scope:bcir_sc_canonical bcir_sc_class bcir_sc_component_digest bcir_sc_diff bcir_sc_digest bcir_sc_gap bcir_sc_undeclared"
         "regions:bcir_rg_floors bcir_rg_graph_of bcir_rg_verify"
         "movement:bcir_mv_fit bcir_mv_plan bcir_mv_route bcir_mv_spec_digest bcir_mv_transform_of bcir_mv_verify"
         "context_shard:bcir_cs_activation_digest bcir_cs_activation_json bcir_cs_activation_read bcir_cs_catalog_digest bcir_cs_catalog_free bcir_cs_catalog_json bcir_cs_catalog_read bcir_cs_certify bcir_cs_manifest_digest bcir_cs_manifest_json bcir_cs_manifest_read bcir_cs_resolve bcir_cs_verify_payload"
         "uc_compiler:bcir_uc_pages bcir_uc_fit"
         "asn1_front:bcir_asn1_print_module" "asn1_lower:bcir_asn1_ast_key bcir_asn1_census bcir_asn1_census_read")

# Builds and runs go through a pool of at most BCIR_SOLVER_JOBS (default 2, the repository's worker cap) at once, each
# one's output kept apart; every phase reports in the order below once its pool has drained, so the words and the
# verdicts are the serial run's. Each library unit is compiled ONCE per configuration -- warning-clean per compiler,
# then for ASan + UBSan, then for libFuzzer -- and every test and fuzz binary links those objects: compiled into each
# binary's own command line, the library's units were rebuilt for every one of them: some 800 compiles of the same
# objects, 84% of each C-runtime CI job (51.8 min of this gate locally, 5.6 min since, libFuzzer included).
jobs="${BCIR_SOLVER_JOBS:-2}"
case "${jobs}" in ''|*[!0-9]*|0) echo "FAIL: BCIR_SOLVER_JOBS must be a positive count, not '${jobs}'"; exit 1 ;; esac
mkdir -p "${tmp}/pool"
running=0
pool_run() {  # pool_run ID CMD...: CMD in the background, its stdout, stderr and status in ${tmp}/pool/ID.{out,err,rc}
  local id="$1"
  shift
  ( set +e; "$@" > "${tmp}/pool/${id}.out" 2> "${tmp}/pool/${id}.err"; echo "$?" > "${tmp}/pool/${id}.rc" ) &
  running=$((running + 1))
  if [ "${running}" -ge "${jobs}" ]; then
    if [ "${BASH_VERSINFO[0]}" -gt 4 ] || { [ "${BASH_VERSINFO[0]}" -eq 4 ] && [ "${BASH_VERSINFO[1]}" -ge 3 ]; }; then
      wait -n || true  # any one finished (its status is in its .rc file)
      running=$((running - 1))
    else
      wait
      running=0
    fi
  fi
}
pool_wait() { wait; running=0; }
pool_rc() { cat "${tmp}/pool/$1.rc" 2>/dev/null || echo missing; }

# 1. warning-clean under C++23 and without RTTI, on every C++ compiler present
compilers=("${CXX}")
for other in g++ clang++; do
  if command -v "${other}" >/dev/null 2>&1 && [ "$(command -v "${other}")" != "$(command -v "${CXX}")" ] \
     && "${other}" -std=c++23 "${tmp}/probe.cpp" -o "${tmp}/probe" 2>/dev/null; then
    compilers+=("${other}")
  fi
done
objects=()
facade=""
for entry in "${solvers[@]}"; do
  name="${entry%%:*}"; facade="${facade}${entry#*:} "
  k=0
  for cxx in "${compilers[@]}"; do  # the first is CXX, whose object is the library's (the facade check reads it)
    out="${tmp}/w${k}_bcir_${name}.o"
    [ "${k}" -eq 0 ] && out="${tmp}/bcir_${name}.o"
    pool_run "w${k}_${name}" "${cxx}" "${strict[@]}" -fno-rtti -c "${CPP}/bcir_${name}.cpp" -o "${out}"
    k=$((k + 1))
  done
  objects+=("${tmp}/bcir_${name}.o")
done
pool_wait
for entry in "${solvers[@]}"; do
  name="${entry%%:*}"
  k=0
  for cxx in "${compilers[@]}"; do
    [ "$(pool_rc "w${k}_${name}")" = 0 ] \
      || { echo "FAIL: bcir_${name}.cpp is not warning-clean under C++23 without RTTI (${cxx})"; cat "${tmp}/pool/w${k}_${name}.err"; exit 1; }
    echo "  ok: bcir_${name}.cpp is warning-clean under C++23 -Wpedantic -fno-rtti (${cxx})"
    k=$((k + 1))
  done
done
library=("${CPP}"/bcir_exact.cpp "${CPP}"/bcir_csp.cpp "${CPP}"/bcir_diff.cpp "${CPP}"/bcir_io_bounds.cpp
         "${CPP}"/bcir_dataflow.cpp "${CPP}"/bcir_expectation.cpp "${CPP}"/bcir_dispatch.cpp
         "${CPP}"/bcir_static_memory.cpp "${CPP}"/bcir_joint.cpp "${CPP}"/bcir_objectives.cpp "${CPP}"/bcir_scope.cpp
         "${CPP}"/bcir_regions.cpp "${CPP}"/bcir_movement.cpp "${CPP}"/bcir_context_shard.cpp
         "${CPP}"/bcir_asn1_front.cpp "${CPP}"/bcir_asn1_lower.cpp "${CPP}"/bcir_uc_compiler.cpp)

# The library's one C dependency, the runtime's SHA-256 (bcir_base), built by the C compiler of each C++ one here
# and linked beside the library's objects (the facade check below reads the library's alone).
support="${C}/bcir_sha256.c"
cc_of() {
  case "$1" in
    *clang++*) printf '%s\n' "${1/clang++/clang}" ;;
    *g++*) printf '%s\n' "${1/g++/gcc}" ;;
    *) printf '%s\n' "${1/c++/cc}" ;;
  esac
}
c_object() {  # c_object CXX OUT FLAGS...: the support unit, by the C compiler of CXX
  local cxx="$1" out="$2"
  shift 2
  "$(cc_of "${cxx}")" -std=c11 "$@" -I "${C}" -c "${support}" -o "${out}" 2>"${tmp}/build.err" \
    || { echo "FAIL: bcir_sha256.c did not build with $(cc_of "${cxx}")"; cat "${tmp}/build.err"; exit 1; }
}
c_object "${CXX}" "${tmp}/support.o" -O2 -Wall -Wextra -Werror

# 2. the facades: their strong symbols alone, no static initializer
if command -v nm >/dev/null 2>&1; then
  want="$(printf '%s\n' ${facade} | sort | tr '\n' ' ')"
  strong="$(nm -g --defined-only "${objects[@]}" | awk '$2 == "T" { print $3 }' | sort | tr '\n' ' ')"
  if [ "${strong}" != "${want}" ]; then
    echo "FAIL: the library's objects define strong symbols '${strong}', not the facades' '${want}' alone"
    exit 1
  fi
  inits="$(nm "${objects[@]}" | awk '/_GLOBAL__sub_I|_GLOBAL__I_/ { n++ } END { print n + 0 }')"
  if [ "${inits}" -ne 0 ]; then
    echo "FAIL: the library has a static initializer (global state to construct)"
    exit 1
  fi
  echo "  ok: the objects define ${want}alone and construct no global state"
else
  echo "  SKIP facade symbols: UNAVAILABLE (no nm on this host)"
fi

# 3. the contracts
contract() {  # contract NAME: test_NAME built against the library's objects (status 10 if not) and run (11 if it fails)
  "${CXX}" "${strict[@]}" "${CPP}/test_$1.cpp" "${objects[@]}" "${tmp}/support.o" -o "${tmp}/test_$1" || return 10
  "${tmp}/test_$1" > "${tmp}/pool/c_$1.run" 2>&1 || return 11
}
for entry in "${solvers[@]}"; do
  pool_run "c_${entry%%:*}" contract "${entry%%:*}"
done
pool_wait
for entry in "${solvers[@]}"; do
  name="${entry%%:*}"
  case "$(pool_rc "c_${name}")" in
    0) ;;
    10) echo "FAIL: test_${name} did not build"; cat "${tmp}/pool/c_${name}.err"; exit 1 ;;
    *) echo "FAIL: test_${name}'s contracts"; tail -n 30 "${tmp}/pool/c_${name}.run"; exit 1 ;;
  esac
  contracts="$(cat "${tmp}/pool/c_${name}.run")"
  [ "${contracts}" = "test_${name}: OK" ] || { echo "FAIL: test_${name} said '${contracts}'"; exit 1; }
  echo "  PASS test_${name}: refusals, budget stops, determinism, every allocation refused in turn"
done

# 4. ASan + UBSan over the contracts and the fuzzers' replays
san=(-std=c++23 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -I "${C}" -I "${CPP}")
# the first C++ compiler present whose sanitizer runtimes work (a clang++ without compiler-rt has none)
printf 'int main(void){return 0;}\n' > "${tmp}/sprobe.cpp"
SANCXX=""
for cxx in "${compilers[@]}"; do
  if "${cxx}" -fsanitize=address,undefined "${tmp}/sprobe.cpp" -o "${tmp}/sprobe" 2>/dev/null && "${tmp}/sprobe"; then
    SANCXX="${cxx}"; break
  fi
done
if [ -n "${SANCXX}" ]; then
  c_object "${SANCXX}" "${tmp}/support_san.o" -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all
  mkdir -p "${tmp}/san"
  san_objects=()
  for src in "${library[@]}"; do  # the library under the sanitizers, once
    unit="$(basename "${src}" .cpp)"
    pool_run "s_${unit}" "${SANCXX}" "${san[@]}" -c "${src}" -o "${tmp}/san/${unit}.o"
    san_objects+=("${tmp}/san/${unit}.o")
  done
  pool_wait
  for src in "${library[@]}"; do
    unit="$(basename "${src}" .cpp)"
    [ "$(pool_rc "s_${unit}")" = 0 ] \
      || { echo "FAIL: sanitized ${unit}.cpp did not build"; cat "${tmp}/pool/s_${unit}.err"; exit 1; }
  done
  sanitized() {  # sanitized NAME: test_NAME and fuzz_NAME built (10, 12) and run (11, 13) under the sanitizers
    "${SANCXX}" "${san[@]}" "${CPP}/test_$1.cpp" "${san_objects[@]}" "${tmp}/support_san.o" \
      -o "${tmp}/test_$1_san" || return 10
    "${SANCXX}" "${san[@]}" "${CPP}/fuzz_$1.cpp" "${san_objects[@]}" "${tmp}/support_san.o" \
      -o "${tmp}/fuzz_$1_san" 2> "${tmp}/pool/sf_$1.err" || return 12
    "${tmp}/test_$1_san" > "${tmp}/pool/st_$1.run" 2>&1 || return 11
    "${tmp}/fuzz_$1_san" > "${tmp}/pool/sr_$1.run" 2> "${tmp}/pool/sr_$1.err" || return 13
  }
  for entry in "${solvers[@]}"; do
    pool_run "s_${entry%%:*}" sanitized "${entry%%:*}"
  done
  pool_wait
  for entry in "${solvers[@]}"; do
    name="${entry%%:*}"
    replay="$(cat "${tmp}/pool/sr_${name}.run" 2>/dev/null || true)"
    case "$(pool_rc "s_${name}")" in
      0) ;;
      10) echo "FAIL: sanitized test_${name} build"; cat "${tmp}/pool/s_${name}.err"; exit 1 ;;
      12) echo "FAIL: sanitized fuzz_${name} build"; cat "${tmp}/pool/sf_${name}.err"; exit 1 ;;
      11) echo "FAIL: test_${name} under ASan/UBSan"; tail -n 30 "${tmp}/pool/st_${name}.run"; exit 1 ;;
      *) echo "FAIL: fuzz_${name}'s replay under ASan/UBSan: ${replay}"; tail -n 30 "${tmp}/pool/sr_${name}.err"; exit 1 ;;
    esac
    echo "  PASS test_${name} and fuzz_${name}'s replay under ASan + UBSan, ${SANCXX} (${replay#fuzz_"${name}": })"
  done
else
  echo "  SKIP ASan/UBSan: UNAVAILABLE (no C++ compiler here has a working sanitizer runtime)"
fi

# 5. libFuzzer over each facade, bounded
CLANGXX="${CLANGXX:-$(command -v clang++ || true)}"
runs="${FUZZ_SOLVER_RUNS:-20000}"
case "${runs}" in ''|*[!0-9]*|0) echo "FAIL: FUZZ_SOLVER_RUNS must be a positive count, not '${runs}'"; exit 1 ;; esac
if [ -n "${CLANGXX}" ] && printf 'extern "C" int LLVMFuzzerTestOneInput(const unsigned char*, unsigned long){return 0;}\n' \
     | "${CLANGXX}" -std=c++23 -fsanitize=fuzzer,address -x c++ - -o "${tmp}/fprobe" 2>/dev/null; then
  c_object "${CLANGXX}" "${tmp}/support_lf.o" -O1 -g -fsanitize=fuzzer-no-link,address,undefined
  mkdir -p "${tmp}/lf"
  lf_objects=()
  for src in "${library[@]}"; do  # the library instrumented for libFuzzer, once (each target links it: fuzzer-no-link)
    unit="$(basename "${src}" .cpp)"
    pool_run "l_${unit}" "${CLANGXX}" -std=c++23 -O1 -g -fsanitize=fuzzer-no-link,address,undefined \
      -fno-sanitize-recover=all -I "${C}" -I "${CPP}" -c "${src}" -o "${tmp}/lf/${unit}.o"
    lf_objects+=("${tmp}/lf/${unit}.o")
  done
  pool_wait
  for src in "${library[@]}"; do
    unit="$(basename "${src}" .cpp)"
    [ "$(pool_rc "l_${unit}")" = 0 ] \
      || { echo "FAIL: ${unit}.cpp did not build for libFuzzer"; cat "${tmp}/pool/l_${unit}.err"; exit 1; }
  done
  fuzzed() {  # fuzzed NAME: fuzz_NAME's libFuzzer target built (10) and run bounded in a directory of its own (11)
    "${CLANGXX}" -std=c++23 -O1 -g -DBCIR_LIBFUZZER -fsanitize=fuzzer,address,undefined -fno-sanitize-recover=all \
      -I "${C}" -I "${CPP}" "${CPP}/fuzz_$1.cpp" "${lf_objects[@]}" "${tmp}/support_lf.o" -o "${tmp}/fuzz_$1_lf" \
      || return 10
    rm -rf "${tmp:?}/lf_$1"; mkdir -p "${tmp}/lf_$1/corpus"
    (cd "${tmp}/lf_$1" && "${tmp}/fuzz_$1_lf" -runs="${runs}" -max_len=512 -seed=1 corpus > fuzz.out 2>&1) || return 11
  }
  for entry in "${solvers[@]}"; do
    pool_run "f_${entry%%:*}" fuzzed "${entry%%:*}"
  done
  pool_wait
  for entry in "${solvers[@]}"; do
    name="${entry%%:*}"
    case "$(pool_rc "f_${name}")" in
      0) ;;
      10) echo "FAIL: fuzz_${name}'s libFuzzer target did not build"; cat "${tmp}/pool/f_${name}.err"; exit 1 ;;
      *) echo "FAIL: libFuzzer found an input that breaks bcir_${name}'s facade"; tail -n 40 "${tmp}/lf_${name}/fuzz.out" 2>/dev/null; exit 1 ;;
    esac
    done_line="$(awk '/^Done / { line = $0 } END { print line }' "${tmp}/lf_${name}/fuzz.out")"
    [ -n "${done_line}" ] || { echo "FAIL: libFuzzer did not report its runs"; tail -n 20 "${tmp}/lf_${name}/fuzz.out"; exit 1; }
    echo "  PASS libFuzzer over bcir_${name}'s facade (${done_line})"
  done
else
  echo "  SKIP libFuzzer: UNAVAILABLE (no clang++ with compiler-rt; CLANGXX names one)"
fi
echo "PASS the hosted solver library: built, the facades alone exported, contracts, sanitizers, fuzzing"

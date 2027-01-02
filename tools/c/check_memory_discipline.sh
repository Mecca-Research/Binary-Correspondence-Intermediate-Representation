#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
C="${ROOT}/runtime/c"
tmp="$(mktemp -d)"
trap 'rm -rf "${tmp}"' EXIT

PYTHON="${PYTHON:-}"
if [ -z "${PYTHON}" ]; then
  if command -v python3 >/dev/null 2>&1; then PYTHON=python3; else PYTHON=python; fi
fi

CC_BIN="${CC:-}"
if [ -z "${CC_BIN}" ]; then
  for candidate in clang cc gcc; do
    if command -v "${candidate}" >/dev/null 2>&1; then CC_BIN="${candidate}"; break; fi
  done
fi
if [ -z "${CC_BIN}" ]; then
  echo "memory-discipline: no C compiler available" >&2
  exit 1
fi

model="${tmp}/memory-discipline-toy.bcirq8"
# HEAD-PACK: and a toy whose rows are a whole number of groups, so the loader packs its head -- one allocation
# more for the fault sweep to fail, and the head read from the pack in the generations it runs
wide_model="${tmp}/memory-discipline-toy-wide.bcirq8"
PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}" "${PYTHON}" - "${model}" "${wide_model}" <<'PY'
import sys
from pathlib import Path
from bcir.tests.test_model_weights_io import _WIDE, _write

_write(Path(sys.argv[1]))
_write(Path(sys.argv[2]), **_WIDE)
PY

link_args=()
host_defines=()
case "$(uname -s 2>/dev/null || true)" in
  # UCRT deprecates portable ISO C interfaces (fopen, getenv, gmtime, and the
  # bounded uses of strcpy/strncpy) in favor of Microsoft-only *_s variants.
  # Keep the implementation portable and opt in explicitly for hosted Windows
  # builds; all other diagnostics remain errors.
  MINGW*|MSYS*|CYGWIN*) host_defines=(-D_CRT_SECURE_NO_WARNINGS) ;;
  *) link_args=(-lm) ;;
esac

# The twin's parser recurses once per nesting level, to its depth cap (BCIR_MAXDEPTH, 1,200 levels), and at that depth
# it takes more stack than the 1 MB Windows reserves for a program by default: cfront_sec_deepnest.c, compiled by the
# --cfront-moving-in run below, needs about 1.1 MB at -O1 and overflows it, where Linux reserves 8 MB. So the harness
# is linked to reserve Linux's 8 MB on Windows, in whichever spelling its linker reads: link.exe and lld-link take
# `-stack:` (the dash form, which MSYS leaves alone where it would rewrite a leading `/` as a path), GNU ld `--stack`.
# A linker that takes neither leaves the run to overflow, so the gate refuses rather than crash later.
case "$(uname -s 2>/dev/null || true)" in
  MINGW*|MSYS*|CYGWIN*)
    printf 'int main(void) { return 0; }\n' > "${tmp}/stack-probe.c"
    stack_flag=""
    for flag in -Wl,-stack:8388608 -Wl,--stack,8388608; do
      if "${CC_BIN}" "${host_defines[@]}" "${tmp}/stack-probe.c" "${flag}" -o "${tmp}/stack-probe" >/dev/null 2>&1; then
        stack_flag="${flag}"
        break
      fi
    done
    if [ -z "${stack_flag}" ]; then
      echo "memory-discipline: the linker takes no spelling of an 8 MB stack reserve (-stack:, --stack)" >&2
      exit 1
    fi
    link_args+=("${stack_flag}")
    ;;
esac

"${PYTHON}" "${ROOT}/tools/c/check_memory_discipline.py"

strict=(-std=c11 -Wall -Wextra -Wpedantic -Werror "${host_defines[@]}" -I "${C}")
compat_warnings=(-Wno-misleading-indentation)
if ! "${CC_BIN}" --version 2>/dev/null | sed -n '1p' | grep -i clang >/dev/null; then
  compat_warnings+=(-Wno-format-truncation)
fi
# The strict per-unit compile takes the same compatibility warnings the harness builds below
# take: without them this gate passed under clang and failed under gcc on the twin's known
# families (misleading-indentation, format-truncation), so its verdict depended on which compiler
# PATH named first -- a gate disagreeing with itself across two paths (docs/security/laws.md L12),
# found when the CMake project handed it the configured compiler (BUILD-1).
for unit in bcir_tensor.c bcir_decoder_train.c bcir_asm_avx2.c bcir_intel_projection.c bcir_intel_q15.c bcir_intel_tiles.c bcir_decoder_pack.c bcir_runtime_channel.c bcir_cpp.c bcir_q8_model.c bcir_q4_kernel.c \
            bcir_ai_kernels.c bcir_arch_ops.c bcir_mpa.c bcir_ai_microbench.c bcir_llama.c bcir_verify.c \
            bcir_cc.c bcir_llama_cli.c bcir_microbench.c bcir_bpe.c bcir_spm.c bcir_tokenize_cli.c; do
  "${CC_BIN}" "${strict[@]}" "${compat_warnings[@]}" -c "${C}/${unit}" -o "${tmp}/${unit%.c}.o"
done

sources=(
  "${C}/test_memory_discipline.c"
  "${C}/bcir_runtime_channel.c"
  "${C}/bcir_cfront.c"
  "${C}/bcir_cpp.c"
  "${C}/bcir_verify.c"
  "${C}/bcir_runtime.c"
  "${C}/bcir_q8_model.c"
  "${C}/bcir_decode.c"
  "${C}/bcir_ai_kernels.c"
  "${C}/bcir_llama.c"
)

ai_sources=(
  "${C}/test_ai_kernels.c"
  "${C}/bcir_ai_kernels.c"
  "${C}/bcir_q4_kernel.c"
)

"${CC_BIN}" "${strict[@]}" -O1 "${compat_warnings[@]}" \
  "${sources[@]}" -o "${tmp}/memory-discipline" "${link_args[@]}"
"${tmp}/memory-discipline" "${model}"
"${tmp}/memory-discipline" "${wide_model}"
# CF-TAGREALLOC: every cfront_*.c unit compiled under the default allocator and under one that moves a block on every
# growth and poisons the bytes it leaves, which must agree -- a pointer the front end holds into one of its tables
# across that table's growth reads poison there, with no sanitizer. The units are named in a file, by name, beside
# their directory: the corpus as arguments outgrows a Windows command line.
(cd "${C}" && printf '%s\n' cfront_*.c) > "${tmp}/cfront-units.txt"
"${tmp}/memory-discipline" --cfront-moving-in "${C}" "${tmp}/cfront-units.txt"
"${CC_BIN}" "${strict[@]}" -O2 -ffp-contract=off \
  "${ai_sources[@]}" -o "${tmp}/ai-kernels" "${link_args[@]}"
"${tmp}/ai-kernels"

if [ "${MEMORY_DISCIPLINE_SANITIZE:-0}" = 1 ]; then
  case "$(uname -s 2>/dev/null || true)" in
    Linux*)
      "${CC_BIN}" -std=c11 -O1 -g -fno-omit-frame-pointer \
        -fsanitize=address,undefined "${compat_warnings[@]}" \
        -I "${C}" "${sources[@]}" \
        -o "${tmp}/memory-discipline-sanitize" "${link_args[@]}"
      ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 \
      UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
        "${tmp}/memory-discipline-sanitize" "${model}"
      ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 \
      UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
        "${tmp}/memory-discipline-sanitize" "${wide_model}"
      ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 \
      UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
        "${tmp}/memory-discipline-sanitize" --cfront-moving-in "${C}" "${tmp}/cfront-units.txt"
      "${CC_BIN}" -std=c11 -O1 -g -fno-omit-frame-pointer -ffp-contract=off \
        -fsanitize=address,undefined "${compat_warnings[@]}" -I "${C}" \
        "${ai_sources[@]}" -o "${tmp}/ai-kernels-sanitize" "${link_args[@]}"
      ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 \
      UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
        "${tmp}/ai-kernels-sanitize"
      ;;
    *)
      echo "memory-discipline: sanitizer stage is Linux-only; strict/fault gates passed"
      ;;
  esac
fi

echo "memory-discipline: all gates passed"

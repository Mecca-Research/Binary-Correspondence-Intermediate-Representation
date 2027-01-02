#!/usr/bin/env bash
# asm_avx2: Haswell-EP AVX2+FMA+F16C inline-assembly training kernels (bcir_asm_avx2.c):
# 0-ULP bit-exact KBLOCK v3 & FUSED v2 GEMMs across NN/NT/TN/TT + ragged edges + 1T==2T,
# 16-lane AVX2 v2 SiLU/SwiGLU fwd+bwd, fused SwiGLU dual-projection, 5-step end-to-end
# bcir_decoder_train parity, FP64-accum RMSNorm, F16C block-scaled AdamW, F16C B=1 GEMV,
# and Haswell-EP KV co-design + advanced mixer/SLM/v3/v4 kernels (GQA F16C/FP32/Q8_0 exp2,
# L1d-pinned MLA F16C/Q8, MPK Kalman & Tropical-bypass scan, Plucker Wedge, Tropical-pruned
# Flash GQA v4, in-place CE loss, POPCNT64, early-exit Q15 top-k, Q8_0 block-32 GEMV,
# prepacked/epilogue KBLOCK GEMM, NDT-MEM strip LMH+CE) + normative kernel registry IDs (0..22),
# tested on both native x86-64 and portable C11 builds.
#
#   usage: asm_avx2.sh <test_asm_avx2> <test_asm_avx2_portable>
set -uo pipefail

[ $# -eq 2 ] || { echo "usage: $(basename "$0") <test_asm_avx2> <test_asm_avx2_portable>" >&2; exit 2; }
abs() { printf '%s/%s\n' "$(cd "$(dirname "$1")" && pwd)" "$(basename "$1")"; }
NATIVE="$(abs "$1")"; [ -x "${NATIVE}" ] || { echo "  FAIL: NATIVE: ${NATIVE} is not an executable harness"; exit 2; }
PORT="$(abs "$2")"; [ -x "${PORT}" ] || { echo "  FAIL: PORT: ${PORT} is not an executable harness"; exit 2; }

out1="$("${NATIVE}" 2>&1)" || { echo "  FAIL: asm_avx2 native contracts"; echo "${out1}"; exit 1; }
[ "${out1}" = "test_asm_avx2: OK" ] || { echo "  FAIL: unexpected asm_avx2 native output"; echo "${out1}"; exit 1; }

out2="$("${PORT}" 2>&1)" || { echo "  FAIL: asm_avx2 portable contracts"; echo "${out2}"; exit 1; }
[ "${out2}" = "test_asm_avx2: OK" ] || { echo "  FAIL: unexpected asm_avx2 portable output"; echo "${out2}"; exit 1; }

echo "  PASS asm_avx2: native AVX2+FMA+F16C+POPCNT + portable fallback (0-ULP KBLOCK/FUSED/Prepack GEMM, SwiGLU, 5-step decoder_train, RMSNorm, F16C AdamW/GEMV, KV co-design KERN_8..12/18/21, CE/MPK/Wedge/Tropical-FlashGQA-v4/Q15/Q8/Prepack/StripLMH KERN_13..22 + registry 0..22)"

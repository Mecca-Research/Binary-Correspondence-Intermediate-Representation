#!/usr/bin/env bash
# arch_ops: optimized model architecture kernels (bcir_arch_ops.c, C twin of bcir/kbcir/arch_ops.py):
# SSMax, LAuReL fwd/bwd, LinOSS-IM/IMEX scan+bwd, MTA causal conv & head mix, AoE top-K, LM2 memory,
# FWHT + HIGGS-4 + fused SVDQuant, NAMM spectrogram eviction, SGG MDA clustering, MTP verify, and
# Soup-of-Experts blending.
#
#   usage: arch_ops.sh <test_arch_ops>
set -uo pipefail

[ $# -eq 1 ] || { echo "usage: $(basename "$0") <test_arch_ops>" >&2; exit 2; }
abs() { printf '%s/%s\n' "$(cd "$(dirname "$1")" && pwd)" "$(basename "$1")"; }
HARNESS="$(abs "$1")"; [ -x "${HARNESS}" ] || { echo "  FAIL: HARNESS: ${HARNESS} is not an executable harness"; exit 2; }

out="$("${HARNESS}" 2>&1)" || { echo "  FAIL: arch_ops contracts"; echo "${out}"; exit 1; }
[ "${out}" = "test_arch_ops: OK" ] || { echo "  FAIL: unexpected arch_ops harness output"; echo "${out}"; exit 1; }
echo "  PASS arch_ops: SSMax, LAuReL FD, LinOSS-IM/IMEX FD, MTA causal, AoE, LM2, FWHT+HIGGS4+SVDQuant, NAMM, SGG, MTP, Soup-of-Experts"

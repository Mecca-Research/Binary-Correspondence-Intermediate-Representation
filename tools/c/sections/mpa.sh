#!/usr/bin/env bash
# mpa: multiple-precision arithmetic kernels (bcir_mpa.c, C twin of bcir/kbcir/mpa.py):
# caller-owned arena, multi-limb bigint/divmod/gcd, schoolbook/Karatsuba/Toom-3/3-prime NTT+CRT
# multiplication parity, finite-field NTT (9^8==1 mod 17), CRT+Farey reconstruction, exact Bareiss/
# multimodular/Dixon linear solvers (unlucky-prime skip + arena reuse), F4 RREF, and Q(zeta_{2^k}).
#
#   usage: mpa.sh <test_mpa>
set -uo pipefail

[ $# -eq 1 ] || { echo "usage: $(basename "$0") <test_mpa>" >&2; exit 2; }
abs() { printf '%s/%s\n' "$(cd "$(dirname "$1")" && pwd)" "$(basename "$1")"; }
HARNESS="$(abs "$1")"; [ -x "${HARNESS}" ] || { echo "  FAIL: HARNESS: ${HARNESS} is not an executable harness"; exit 2; }

out="$("${HARNESS}" 2>&1)" || { echo "  FAIL: mpa contracts"; echo "${out}"; exit 1; }
[ "${out}" = "test_mpa: OK" ] || { echo "  FAIL: unexpected mpa harness output"; echo "${out}"; exit 1; }
echo "  PASS mpa: arena, bigint/divmod/gcd, mul parity (SB/Kar/Toom3/NTT+CRT), CRT+Farey, Bareiss/Multimodular/Dixon, F4 RREF, Q(zeta_8)"

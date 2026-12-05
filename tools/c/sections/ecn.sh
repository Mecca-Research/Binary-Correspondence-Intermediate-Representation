#!/usr/bin/env bash
# ecn: the runtime of the ECN encoders cgen generates (bcir_ecn.c, N3): test_ecn's contracts -- the section 6
# gate's frame header written from the runtime's own calls, auxiliary fields set once, reference scopes, containers
# and the claims on their ends, clause 24's transforms, value padding, bit reversal, identification handles, and the
# runtime's own refusals (an output or a scratch too small, nesting past BCIR_ECN_MAX_DEPTH, past 64 bits, a NULL)
#
# One section of tools/c/check_runtime.sh, run against a binary built elsewhere: BCIR Make builds it from
# runtime/manifest.json and runs this script as a task, whose verdict the gate shows; the CMake project builds it
# from the same manifest and runs this script as the `c-section-ecn` CTest entry, and tools/build/section_parity.py
# holds the two builds' outputs byte-identical. The generated encoders' parity with the oracle (`ecn_user`) is
# bcir/tests/test_cgen_ecn.py's, which compiles what bcir/asn1/cgen_ecn.py writes.
#
#   usage: ecn.sh <test_ecn>
set -uo pipefail

[ $# -eq 1 ] || { echo "usage: $(basename "$0") <test_ecn>" >&2; exit 2; }
abs() { printf '%s/%s\n' "$(cd "$(dirname "$1")" && pwd)" "$(basename "$1")"; }
HARNESS="$(abs "$1")"; [ -x "${HARNESS}" ] || { echo "  FAIL: HARNESS: ${HARNESS} is not an executable harness"; exit 2; }

out="$("${HARNESS}" 2>&1)" || { echo "  FAIL: the ECN runtime's contracts"; echo "${out}"; exit 1; }
[ "${out}" = "test_ecn: OK" ] || { echo "  FAIL: unexpected ECN runtime harness output"; echo "${out}"; exit 1; }
echo "  PASS ECN runtime: the frame header 0xAA 0x00, fields set once, scopes, containers and claims, transforms, padding, reversal, handles, every refusal of its own"

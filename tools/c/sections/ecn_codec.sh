#!/usr/bin/env bash
# ecn_codec: the codecs of X.692 from tables (bcir_ecn_codec.c over what bcir/asn1/cgen_ecn_codec.py writes):
# test_ecn_codec's contracts over the tables of ecn_fixture_codec.c, which together have all that a table can have --
# each value as the oracle writes and reads it, what a decoder marks, what is refused and where, an output or a scratch
# memory that is too small by anything -- and its answers to all that is near those encodings, each cut at every octet
# and with every bit turned, which must not depend on the optimiser.
#
# One section of tools/c/check_runtime.sh, run against binaries built elsewhere: BCIR Make builds them from
# runtime/manifest.json (the variants test_ecn_codec_O0 and test_ecn_codec_O3) and runs this script as a task, whose
# verdict the gate shows; the CMake project builds them from the same manifest and runs this script as the
# `c-section-ecn_codec` CTest entry, and tools/build/section_parity.py holds the two builds' outputs byte-identical.
# That the answers are the oracle's (`ecn_codec`), as are those of random specifications, is bcir/tests/
# test_cgen_ecn_codec.py's.
#
#   usage: ecn_codec.sh <test_ecn_codec_O0> <test_ecn_codec_O3>
set -uo pipefail

[ $# -eq 2 ] || { echo "usage: $(basename "$0") <test_ecn_codec_O0> <test_ecn_codec_O3>" >&2; exit 2; }
abs() { printf '%s/%s\n' "$(cd "$(dirname "$1")" && pwd)" "$(basename "$1")"; }
O0="$(abs "$1")"; [ -x "${O0}" ] || { echo "  FAIL: O0: ${O0} is not an executable variant"; exit 2; }
O3="$(abs "$2")"; [ -x "${O3}" ] || { echo "  FAIL: O3: ${O3} is not an executable variant"; exit 2; }
tmp="$(mktemp -d)"; trap 'rm -rf "${tmp}"' EXIT

for level in O0 O3; do
  out="$("${!level}" 2>&1)" || { echo "  FAIL: the contracts of the ECN codecs at -${level}"; echo "${out}"; exit 1; }
  [ "${out}" = "test_ecn_codec: OK" ] || { echo "  FAIL: unexpected ECN codec harness output at -${level}"; echo "${out}"; exit 1; }
  "${!level}" --answers > "${tmp}/${level}.txt" 2>&1 || { echo "  FAIL: the ECN codecs' answers at -${level}"; tail -3 "${tmp}/${level}.txt"; exit 1; }
done
if ! cmp -s "${tmp}/O0.txt" "${tmp}/O3.txt"; then
  echo "  FAIL: the ECN codecs answer otherwise at -O3 than at -O0"
  diff "${tmp}/O0.txt" "${tmp}/O3.txt" | sed -n '1,6p'; exit 1
fi
# The status is the third field, also where a message of no octets leaves the second one empty.
read -r values refusals < <(awk -F'[ ]' '$3 == 0 { v++ } $3 == 1 { r++ } END { print v + 0, r + 0 }' "${tmp}/O0.txt")
if [ "${values}" -lt 500 ] || [ "${refusals}" -lt 800 ]; then
  echo "  FAIL: only ${values} values and ${refusals} refusals among the ECN codecs' answers"; exit 1
fi
echo "  PASS ECN codecs from tables: every contract, and -O0 == -O3 over ${values} values and ${refusals} refusals near the oracle's encodings"

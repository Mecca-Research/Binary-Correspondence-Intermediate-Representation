#!/usr/bin/env bash
# Fuzz every BINARY TRUST BOUNDARY in runtime/c/ under libFuzzer + ASan/UBSan, and run an
# ASan/UBSan smoke on a real Python-encoded pack + byte mutations. Needs clang with
# compiler-rt (libclang-rt-NN-dev). FUZZ_RUNS controls the fuzz iteration count.
#
# Among the harnesses (the table below has every one), and whose bytes each distrusts:
#   StreamPack decoder / executor / encoder  -- an artifact handed to the runtime
#   ETL binary-record decoder                -- device/driver packet fields
#   telemetry-frame decoder                  -- frames a device emits over UART
#   BCIRQ8 model loader                      -- an external model artifact (LangRef 16)
#   BCAB artifact-bundle reader              -- a multi-backend artifact from a peer
#   X.690 BER/DER decoder                    -- an ASN.1 artifact from a foreign peer
#   DER -> native StreamPack fast path       -- a projection a peer hands a driver
#   ControlRecordV1 decoder + resident plane -- a control record from any issuer (G14)
#   live SPSC ring + TelemetryEnvelopeV0      -- a shared region a peer writes, and the records
#                                                 a device publishes into it (G15)
#   native training-program runner           -- a launch program a planner hands the trainer,
#                                               run on its state (PX-2)
#   native training-pack lowering            -- a StreamPack and its ExecutionPlanV1 a planner
#                                               hands the trainer, lowered to its program (PX-2b)
#
# Each seeds from real Python-rail output so the campaign starts inside the format rather
# than rediscovering its magic; the BCIRQ8 harness additionally REPAIRS the format's three
# checksum layers, without which a coverage-guided fuzzer only ever proves that the CRC
# check works and never reaches the parser behind it.
#
# WALL TIME. Every campaign is bounded by `-max_total_time` (wall clock), so running them
# one after another made this gate cost the SUM of those bounds -- ~7 minutes for work that
# uses one core. The harnesses are independent processes over independent corpora, so they
# run CONCURRENTLY here, bounded by FUZZ_JOBS (default: the core count). Nothing about the
# campaigns changes -- same FUZZ_RUNS, same per-harness time bound, same seeds -- so the
# coverage is identical and only the scheduling differs. They are started LONGEST-FIRST
# (measured: BCIRQ8 and telemetry-frame saturate the time bound; binrec finishes its runs in
# ~1s), so the long poles own the machine while the short ones drain.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
C="${ROOT}/runtime/c"
CLANG="${CLANG:-$(command -v clang || true)}"
RUNS="${FUZZ_RUNS:-200000}"
MAX_TIME="${FUZZ_MAX_TOTAL_TIME:-60}"
JOBS="${FUZZ_JOBS:-$( (command -v nproc >/dev/null && nproc) || echo 4 )}"
if [ -z "${CLANG}" ]; then
  echo "no clang; skipping StreamPack fuzz." >&2
  exit 0
fi
# compiler-rt (the sanitizer/fuzzer runtime) must be present to link. Probe with a
# real fuzzer target (libFuzzer provides its own main, so `int main` would clash).
if ! printf 'int LLVMFuzzerTestOneInput(const unsigned char*d,unsigned long n){(void)d;(void)n;return 0;}' \
     | "${CLANG}" -fsanitize=fuzzer,address -x c - -o /dev/null 2>/dev/null; then
  echo "clang has no compiler-rt (libFuzzer/ASan); skipping (install libclang-rt-NN-dev)." >&2
  exit 0
fi

tmp="$(mktemp -d)"; trap 'rm -rf "${tmp}"' EXIT
SAN="-fsanitize=address,undefined -fno-sanitize-recover=all"
FUZZ_SAN="-fsanitize=fuzzer,address,undefined -fno-sanitize-recover=all"

echo "[fuzz] ASan/UBSan smoke: decode a real pack + byte mutations"
"${CLANG}" -std=c23 -g ${SAN} "${C}/bcir_runtime.c" "${C}/test_runtime.c" -I "${C}" \
  -o "${tmp}/smoke" || { echo "  FAIL: sanitizer build"; exit 1; }
python3 -c "
from bcir.examples import vector_add
from bcir.kbcir import optimize
from bcir.kbcir.cost import TargetProfile, Theta
from bcir.gem import hydrate
from bcir.abi import encode
m=vector_add(1024); pack=hydrate(m, optimize(m, TargetProfile.x86_avx512(), Theta.cool()))
open('${tmp}/pack.bin','wb').write(encode(pack))
" || { echo "  FAIL: python encode"; exit 1; }
"${tmp}/smoke" "${tmp}/pack.bin" | grep "^OK$" >/dev/null || { echo "  FAIL: ASan decode"; exit 1; }
# Truncations + single-byte flips must be rejected cleanly (no ASan/UBSan abort).
python3 - "${tmp}/pack.bin" "${tmp}" <<'PY'
import sys, os
data = open(sys.argv[1],'rb').read(); d = sys.argv[2]
muts = []
for n in range(0, len(data), max(1, len(data)//32)):    # truncations
    muts.append(data[:n])
for i in range(0, len(data), max(1, len(data)//64)):     # single-byte flips
    b = bytearray(data); b[i] ^= 0xFF; muts.append(bytes(b))
for j, m in enumerate(muts):
    open(os.path.join(d, f'm{j}.bin'),'wb').write(m)
print(len(muts))
PY
for f in "${tmp}"/m*.bin; do
  "${tmp}/smoke" "${f}" >/dev/null 2>"${tmp}/err" || true
  if grep -qiE "runtime error|AddressSanitizer|UndefinedBehavior|heap-buffer-overflow" "${tmp}/err"; then
    echo "  FAIL: sanitizer caught UB on a mutated pack ($(basename "${f}")):"; cat "${tmp}/err"; exit 1
  fi
done
echo "  PASS ASan/UBSan smoke (valid decode + mutations rejected cleanly)"

# --- the harness table ------------------------------------------------------------------
# One row per trust boundary: <key> <label> <extra libFuzzer flags> <sources...>. Ordered
# LONGEST-MEASURED-FIRST so the scheduler starts the time-bound-saturating campaigns before
# the ones that exhaust FUZZ_RUNS in seconds.
KEYS=()
declare -A LABEL FLAGS SRCS
add_target() {  # <key> <label> <extra-flags> <sources...>
  local key="$1" label="$2" flags="$3"; shift 3
  KEYS+=("${key}"); LABEL["${key}"]="${label}"; FLAGS["${key}"]="${flags}"; SRCS["${key}"]="$*"
}

# Plan signatures (G21): Ed25519 and the PlanStatementV1 / TrustStoreV1 verifier over raw bytes,
# and unforgeability -- a genuine statement mutated by the input verifies only as the bytes that
# were signed. Each run may cost two Ed25519 scalar multiplications under ASan, so
# the campaign saturates its time bound: it is measured long and starts first.
add_target plan_sign "plan signatures (Ed25519 + PlanStatementV1)" "-max_len=1024" \
  "${C}/fuzz_plan_sign.c" "${C}/bcir_plan_sign.c" "${C}/bcir_ed25519.c" "${C}/bcir_sha256.c"

# bcir_q8_model.c parses an EXTERNAL model artifact (LangRef 16). The format is sealed by
# a header CRC, a body CRC, and per-tensor CRCs -- right for the format, fatal for a
# fuzzer, since a random mutation dies on a checksum long before it reaches the geometry,
# span-overlap, exponent-range or canonical-inventory checks. The harness therefore drives
# each input twice: RAW (keeps the reject-on-bad-CRC path covered) and CRC-REPAIRED, which
# is what actually explores the parser (measured: 49 -> 228 covered blocks). A model the
# loader accepts has its head packed (HEAD-PACK, bcir_ai_kernels.c's bcir_ai_q8_rows_pack).
add_target q8 "BCIRQ8 model loader" "-max_len=16384" \
  "${C}/fuzz_q8_model.c" "${C}/bcir_q8_model.c" "${C}/bcir_ai_kernels.c"
# bcir_decoder_gem.c executes a StreamPack as a decoder program (QUAL-2): op strings, RIDs,
# positions and counts all come from the pack. The input is a model and a program; the pack is
# driven raw and RESEALED (its CRC recomputed, the BCIRQ8 repair applied to the pack), and the
# harness asserts that a pack refused as malformed was refused before anything was allocated,
# that an accepted program runs to the same bits every time, and that nothing leaks. Each run
# executes real kernels, so the campaign saturates its time bound: it starts early.
add_target dgem "decoder program interpreter" "-max_len=24576" \
  "${C}/fuzz_decoder_gem.c" "${C}/bcir_decoder_gem.c" "${C}/bcir_llama.c" "${C}/bcir_q8_model.c" \
  "${C}/bcir_q4_kernel.c" "${C}/bcir_ai_kernels.c" "${C}/bcir_decode.c" "${C}/bcir_exec.c" \
  "${C}/bcir_runtime.c"

# bcir_decoder_run_program (PX-2) runs a training program on a state: every record's kind, flags,
# dimensions and operand places come from the program. The input is a configuration byte (one of
# eight contracts; every layer recomputed or none), a shape byte (steps and accumulation) and the
# program's words; the harness asserts that a refused program wrote nothing -- the arenas, the
# workspace, the events and the count lent -- and that an admitted one runs to the same bits every
# time. Each admitted run trains real steps, so the campaign saturates its time bound: it starts
# early.
add_target dtrain "native training-program runner" "-max_len=131072" \
  "${C}/fuzz_decoder_train.c" "${C}/bcir_decoder_train.c" "${C}/bcir_tensor.c"

# bcir_decoder_lower_pack (PX-2b) lowers a StreamPack and its ExecutionPlanV1 to a training program:
# every byte of both comes from the caller. The input is the configuration and shape bytes, the
# pack's length, the pack and the plan; the harness drives it raw and resealed (both CRCs
# recomputed), and asserts that a refused pack wrote nothing to the program, that a pack lowers to
# the same records every time, and that what it lowers to runs under the runner's contract.
add_target dpack "native training-pack lowering" "-max_len=196608" \
  "${C}/fuzz_decoder_pack.c" "${C}/bcir_decoder_pack.c" "${C}/bcir_decoder_train.c" \
  "${C}/bcir_tensor.c" "${C}/bcir_runtime.c" "${C}/bcir_exec.c"

# bcir_telemetry_frame.c decodes frames a DEVICE emits over a byte transport (UART --
# docs/kernel/TELEMETRY_FRAME_ABI.md), so the count/CRC/resync fields are all hostile.
# Seeded from real Python-encoded frames plus a garbage-prefixed multi-frame stream, so
# the fuzzer starts past the magic instead of rediscovering it.
add_target tf "telemetry frame" "" \
  "${C}/fuzz_telemetry_frame.c" "${C}/bcir_telemetry_frame.c" "${C}/bcir_runtime.c"

# bcir_asn1.c parses BER/DER from a peer. X.690's own structures -- multi-octet tags
# and lengths, indefinite-length constructed encodings closed by end-of-contents
# octets, arbitrary nesting -- are the shapes that historically break hand-written
# parsers, so the harness walks every node and reads every contents octet the decoder
# hands out. Seeded from real StreamPack DER projections plus the standard's own
# worked examples (the constructed/indefinite forms a fuzzer rarely invents).
add_target asn1 "X.690 decoder" "-max_len=8192" \
  "${C}/fuzz_asn1.c" "${C}/bcir_asn1.c"

# X.691 clause 11's decoding primitives. PER is NOT self-delimiting (X.691 7.2), so unlike
# the X.690 target there is no structure to walk without a schema -- what is reachable, and
# what is dangerous, is exactly the layer that takes an attacker-supplied bit width, octet
# count or fragment header and advances a cursor with it. The harness derives the bounds
# from the input so the 11.5 range-selection branches (bit-field / one-octet / two-octet /
# indefinite) are all reachable instead of one being hammered.
add_target per "X.691 PER primitives" "-max_len=4096" \
  "${C}/fuzz_per.c" "${C}/bcir_per.c"

# X.693's lexical layer: the tag scanner and the xmlcstring escaper. This is the half of an
# XER decode that runs BEFORE any type is consulted, on bytes an attacker chose, so it is
# the half where a cursor can be walked out of the buffer. The harness drives the escape and
# unescape pair with an ample buffer, a deliberately undersized one and a NULL measuring
# call, because the measure-then-write path is where an off-by-one hides.
add_target xer "X.693 XER lexical layer" "-max_len=4096" \
  "${C}/fuzz_xer.c" "${C}/bcir_xer.c"

# X.697's bounded reader: the stage of a JER decode that runs BEFORE any type is consulted.
# Three surfaces here have no Python counterpart and so exist nowhere else -- the
# caller-owned container stack, the caller-owned decode scratch, and the event sink -- and
# each is driven with a deliberately undersized buffer as well as an ample one, because the
# measure-then-write path is where an off-by-one hides. The 4.3 limits are derived FROM the
# input rather than fixed: a ceiling that is never reached is a refusal branch never fuzzed,
# and those ceilings are most of this reader's refusal surface.
add_target jer "X.697 bounded JER reader" "-max_len=4096" \
  "${C}/fuzz_jer.c" "${C}/bcir_jer.c" "${C}/bcir_runtime.c"

# X.696's decoder, and the only target here whose PLAN is fuzzed as well as its input.
# X.696 6.2 makes a schema-free walk impossible, so bcir_oer.c is driven by a caller-supplied
# field table as well as by octets -- which doubles the surface: a plan whose declared widths
# and lengths disagree with the document is exactly the shape that walks a cursor out of
# bounds, and it is reachable whenever a descriptor and a document come from different
# places. For a driver reading a manifest, that is always.
add_target oer "X.696 OER decoder" "-max_len=4096" \
  "${C}/fuzz_oer.c" "${C}/bcir_oer.c"

# X.691's PLAN-DRIVEN decoder, the OER target's opposite number one Recommendation over. The
# `per` target above covers clause 11's primitives; this one covers the walk that composes
# them, which is a separate surface because it is what turns a field table into cursor
# movement. It went in without a fuzzer and two defects lived there: an octet string that did
# not begin on an octet boundary was reported at the octet CONTAINING it -- a plausible index
# for the wrong bytes -- and 16.6's short string was refused outright in ALIGNED PER. Both are
# now pinned by bcir/tests/test_c_per_plan.py; this target covers the arbitrary-octet half.
# ALIGNED and UNALIGNED are driven separately because they differ at every field boundary.
add_target perplan "X.691 plan-driven PER decoder" "-max_len=4096" \
  "${C}/fuzz_per_plan.c" "${C}/bcir_per.c" "${C}/bcir_per_plan.c"

# The codecs of X.692 from tables: a message read by one of the fixtures' specifications, which together have all that
# a table can have, by scratch memory of a size that the input chooses. What was read is written again without what the
# decoder marks, and what the encoder writes has to be the same value, written the same way a second time.
add_target ecn_codec "X.692 codecs from tables" "-max_len=4096" \
  "${C}/fuzz_ecn_codec.c" "${C}/bcir_ecn_codec.c"

# The plan-driven ENCODER (E2). Its descriptor is fuzzed alongside its value stream, for the
# same reason the OER target fuzzes its plan: a descriptor and a value that came from
# different places is the ordinary case, not the exotic one. Two hangs were found this way
# and neither was reachable from the differential corpus -- an exponential re-walk in the
# OER preamble, and a SEQUENCE OF whose zero-cost element turned four bytes of count into
# unbounded output.
add_target emit "plan-driven ASN.1 encoder" "-max_len=4096" \
  "${C}/fuzz_emit.c" "${C}/bcir_emit.c"

# The control plane (G14): the keyless ControlRecordV1 decoder over raw bytes, and the resident
# plane driven by the input as a script. Its "sealed" operations re-frame and MAC each record
# under the plane's key -- the BCIRQ8 checksum repair, applied to authority -- so the fuzzer
# reaches the lease table and the pending slot instead of dying at the MAC wall, and the
# plane's invariants (a refusal changes nothing, a deferral never moves the generation, no
# switch mid-phase, a well-formed table and slot) are asserted after every operation.
add_target control "control plane" "-max_len=4096" \
  "${C}/fuzz_control_plane.c" "${C}/bcir_control_plane.c" "${C}/bcir_sha256.c" "${C}/bcir_runtime.c"

# The live ring (G15): the envelope decoder over raw bytes (and its canonicality -- a decoded
# record re-encodes to the input), a HOSTILE region (the geometry repaired, every shared word and
# slot from the input: no access may leave the region, no call may fail to return), and an
# honest region driven as a script -- writes, reads, two-phase interleavings, deaths and
# takeovers -- with the ring's laws asserted after every operation (exact accounting, no torn
# or phantom record, backpressure never loses or overfills, nothing honest reported stale).
add_target ring "live ring + telemetry envelope" "-max_len=4096" \
  "${C}/fuzz_ring.c" "${C}/bcir_ring.c" "${C}/bcir_telemetry_envelope.c" "${C}/bcir_runtime.c"

# The data-plane hand-off (G16): the shard-manifest decoder over raw bytes; a shard set cut from
# a real pack then tampered with and RESEALED (CRCs, digests and the manifest repaired, so the
# mutation reaches past every seal) -- only the declared whole may ever reassemble; the pack table
# driven as a script, its pin accounting, epochs and the immutability of borrowed bytes asserted
# after every operation; and the per-step freeze, whose every success verifies and may shard.
add_target handoff "data-plane hand-off" "-max_len=16384" \
  "${C}/fuzz_handoff.c" "${C}/bcir_handoff.c" "${C}/bcir_shard_manifest.c" "${C}/bcir_hydrate.c" "${C}/bcir_plan.c" "${C}/bcir_control_plane.c" "${C}/bcir_sha256.c" "${C}/bcir_runtime.c" "${C}/bcir_ring.c" "${C}/bcir_telemetry_envelope.c"

# The native K_BCIR planner (G17): the BKPI and BKPR decoders over raw bytes, and a BKPI body the
# harness reseals (the CRC appended, so a mutation reaches past the seal to every field law and
# into the planner). Every plan must decode with one step per claim and a score that is the sum of
# its costs, and a second plan over dirty, misaligned scratch must write the same bytes.
add_target kplan "native K_BCIR planner" "-max_len=16384" \
  "${C}/fuzz_kplan.c" "${C}/bcir_kplan.c" "${C}/bcir_runtime.c"

# The StreamPack decoder itself: an artifact handed to the runtime by anyone.
add_target decoder "decoder" "" \
  "${C}/fuzz_streampack.c" "${C}/bcir_runtime.c"

# BCAB is a multi-backend artifact handed to the runtime. Its checksum and digest
# layers are deliberately exercised from a canonical seed as well as arbitrary bytes, and
# every input is resealed too, so mutations reach the directory, the listing and the dump
# (PORT-1: a refused bundle reaches no sink).
add_target artifact "BCAB artifact bundle" "-max_len=16384" \
  "${C}/fuzz_artifact_bundle.c" "${C}/bcir_artifact_bundle.c" "${C}/bcir_ab_listing.c" \
  "${C}/bcir_sha256.c" "${C}/bcir_runtime.c"

# The MC1 record walk and the listing/dump over it (PORT-1): a listing tool reads packs anyone hands
# it. Driven raw and resealed; the harness holds the spans to a partition, the format calls to the
# walk's verdict and a refused pack to an untouched sink.
add_target listing "StreamPack listing (MC1)" "-max_len=16384" \
  "${C}/fuzz_sp_listing.c" "${C}/bcir_sp_listing.c" "${C}/bcir_runtime.c"

# The byte-level BPE tokenizer (PORT-2): a tokenizer.json is a file anyone hands a model runner.
# Every input is loaded as one (a refusal keeps nothing; a load is held to encode/decode's count,
# measure and round-trip contracts) and is also encoded and decoded by a fixed tokenizer.
add_target bpe "BPE tokenizer" "-max_len=32768" \
  "${C}/fuzz_bpe.c" "${C}/bcir_bpe.c" "${C}/bcir_jer.c" "${C}/bcir_sha256.c" "${C}/bcir_runtime.c"

# The SentencePiece tokenizer (PORT-2b): a tokenizer.model is protobuf from anyone. Every input is
# loaded as one (a refusal keeps nothing; a load is held to encode's bound and count and to decode's
# measure, whose output is always UTF-8) and is also encoded and decoded by a fixed model.
add_target spm "SentencePiece tokenizer" "-max_len=65536" \
  "${C}/fuzz_spm.c" "${C}/bcir_spm.c" "${C}/bcir_jer.c" "${C}/bcir_sha256.c" "${C}/bcir_runtime.c"

# The C preprocessor (CSUB-1): a translation unit is text from anyone, and since CSUB-1 the macro engine
# keeps grown buffers and interned hide sets between expansions. Each input runs twice on one shared
# context, and the two runs must give one verdict, the same text or the same refusal.
add_target cpp "C preprocessor" "-max_len=8192" \
  "${C}/fuzz_cpp.c" "${C}/bcir_cpp.c"

# bcir_exec.c runs an untrusted pack end to end with fixed caller buffers; a malformed
# pack must return a status and never read/write out of bounds (incl. the NOSPACE path).
add_target exec "executor" "" \
  "${C}/fuzz_exec.c" "${C}/bcir_exec.c" "${C}/bcir_runtime.c"

# bcir_encode.c re-serializes an untrusted pack; a malformed input must return a status
# and the writer must never exceed the output buffer (incl. the small-buffer NOSPACE path).
add_target encode "encoder" "" \
  "${C}/fuzz_encode.c" "${C}/bcir_encode.c" "${C}/bcir_runtime.c"

# bcir_binrec.c is the C twin of bcir/etl/binary.py -- a second binary trust boundary
# (driver/device packet field extraction). An arbitrary descriptor + buffer must never
# read out of bounds; ASan/UBSan would catch it.
add_target binrec "binrec" "-max_len=64" \
  "${C}/fuzz_binrec.c" "${C}/bcir_binrec.c"

# bcir_etl.c is the C twin of bcir/etl's transducer, event descriptors and mini-ROP grammar (PORT-4) -- driver
# packets and device text: every input parsed with the output capacities its first octet chooses, and run as the
# finite-state machine its octets spell, each verdict held to its contract.
add_target etl "event transducer" "-max_len=4096" \
  "${C}/fuzz_etl.c" "${C}/bcir_etl.c"

# bcir_tokload.c reads token shards from disk (the native data loader): a hostile shard, and the same shard with its
# digest made whole so the token checks and the loader are reached, every batch's tokens held below the vocabulary.
add_target tokload "token shards" "-max_len=4096" \
  "${C}/fuzz_tokload.c" "${C}/bcir_tokload.c" "${C}/bcir_digest_hw.c" "${C}/bcir_rng.c" "${C}/bcir_sha256.c"

# bcir_devman.c reads a device's manifest envelope from disk when an instance starts (N11): a hostile envelope, and
# the same envelope re-sealed with the digest its contents re-derive so the laws and the binding are reached, what
# loads held to what the laws admit and bound into a table that admits a view at each bank's start.
add_target devman "device manifests" "-max_len=4096" \
  "${C}/fuzz_devman.c" "${C}/bcir_devman.c" "${C}/bcir_jer.c" "${C}/bcir_sha256.c" "${C}/bcir_dma.c" \
  "${C}/bcir_runtime.c"

# bcir_asn1_streampack.c does not merely READ hostile octets, it WRITES a native artifact
# derived from them. The harness therefore feeds every blessed output straight back into
# the native decoder and the semantic verifier: a fast path that emitted a subtly
# malformed pack would be worse than one that crashed, because the corruption would
# surface far from here. Its output buffer is fixed and small, so NOSPACE stays reachable.
add_target sp_fast "DER->native fast path" "-max_len=8192" \
  "${C}/fuzz_asn1_streampack.c" "${C}/bcir_asn1_streampack.c" "${C}/bcir_asn1.c" \
  "${C}/bcir_runtime.c"

# --- build every harness (independent link jobs, bounded by the same worker cap) -----------
echo "[fuzz] building ${#KEYS[@]} harnesses under libFuzzer + ASan/UBSan (${JOBS} at a time)"
build_fail=0
for key in "${KEYS[@]}"; do
  while [ "$(jobs -rp | wc -l)" -ge "${JOBS}" ]; do wait -n 2>/dev/null || true; done
  # shellcheck disable=SC2086 -- SRCS is a deliberate word-split source list.
  # -ffp-contract=off: the decoder and trainer kernels compile without contraction in every build
  # (tools/build/manifest.py M17), as the manifest's own fuzzer builds compile them.
  ( "${CLANG}" -std=c23 -g -ffp-contract=off ${FUZZ_SAN} ${SRCS[${key}]} -I "${C}" \
      -o "${tmp}/fuzz_${key}" 2>"${tmp}/build_${key}.log" ) &
done
wait || true
for key in "${KEYS[@]}"; do
  if [ ! -x "${tmp}/fuzz_${key}" ]; then
    echo "  FAIL: ${LABEL[${key}]} fuzzer build"; sed 's/^/    /' "${tmp}/build_${key}.log"; build_fail=1
  fi
done
[ "${build_fail}" -eq 0 ] || exit 1

# --- seed each corpus from real Python-rail output ---------------------------------------
# A corpus directory is passed to libFuzzer only when it has seeds; binrec deliberately has
# none (its input is a raw descriptor+buffer, not a framed format).
for key in "${KEYS[@]}"; do mkdir -p "${tmp}/corpus_${key}"; done
cp "${tmp}/pack.bin" "${tmp}/corpus_decoder/"
cp "${tmp}/pack.bin" "${tmp}/corpus_exec/"
cp "${tmp}/pack.bin" "${tmp}/corpus_encode/"
cp "${tmp}/pack.bin" "${tmp}/corpus_listing/"
rmdir "${tmp}/corpus_binrec"
# The decoder target also walks the ExecutionPlan twin (and reseals each mutant's CRC), so its
# corpus starts inside every plan version: v1 (the audit fixture), v2 (schedule-liveness
# lifetimes) and the v3 plans the movement planner mints (G8: direct, staged, compressed, remat
# and writeback edges, the binding trailer).
python3 - "${tmp}/corpus_decoder" <<'PY' || { echo "  FAIL: ExecutionPlan seed corpus"; exit 1; }
import sys
from pathlib import Path
from bcir.abi import encode_plan
from bcir.gem.execution_plan import plan_from_realization
from bcir.kbcir.movement import execution_plan_of
from bcir.tests import movement_fixtures as mf
from bcir.tests.plan_fixtures import audit_fixture
out = Path(sys.argv[1])
module, target, _theta, result = audit_fixture()
out.joinpath("plan_v1.bplan").write_bytes(
    encode_plan(plan_from_realization(module, result, target, "tokens", plan="plan0"))
)
# v2: a small program's schedule-liveness plan (seeds stay small: each pass is a full walk)
from bcir.examples import PROGRAMS
from bcir.gem.schedule import schedule_plan
from bcir.kbcir.realize import optimize
from bcir.kbcir.static_memory import plan_static_memory
from bcir.performance_audit import _AuditHardware
sm = PROGRAMS["multi_histogram"]()
sm_result = optimize(sm, target, _theta)
placement = schedule_plan(sm, sm_result, target, "tokens")
static = plan_static_memory(
    sm, {rid: "ram" for rid in sm.resources}, _AuditHardware(), schedule=placement
)
v2 = encode_plan(plan_from_realization(sm, sm_result, target, "tokens", static_plan=static))
assert v2[4] == 2
out.joinpath("plan_v2.bplan").write_bytes(v2)
h, _theta = mf.target_and_theta()
for name, (_module, _spec, mp) in sorted(mf.planned().items()):
    blob = encode_plan(execution_plan_of(mp.best, h))
    out.joinpath(f"plan_v{blob[4]}_{name}.bplan").write_bytes(blob)
PY

# The tokenizer corpus is the one bcir/tests/test_c_bpe_tokenizer.py compares against the oracle:
# its tokenizers and the law documents small enough to mutate.
python3 - "${tmp}/corpus_bpe" <<'PY' || { echo "  FAIL: tokenizer seed corpus"; exit 1; }
import sys
from pathlib import Path
from bcir.tests.test_c_bpe_tokenizer import law_documents, tokenizers
out = Path(sys.argv[1])
for name, blob in tokenizers():
    out.joinpath(f"{name}.json").write_bytes(blob)
for name, blob in law_documents():
    if len(blob) <= 32768:
        out.joinpath(f"law-{name}.json").write_bytes(blob)
PY
python3 - "${tmp}/corpus_spm" <<'PY' || { echo "  FAIL: SentencePiece seed corpus"; exit 1; }
import sys
from pathlib import Path
from bcir.tests.test_c_spm_tokenizer import law_documents, models
out = Path(sys.argv[1])
for name, blob in models() + [("law-" + n, b) for n, b in law_documents()]:
    out.joinpath(f"{name}.model").write_bytes(blob)
PY

# The preprocessor corpus is the fixtures both rails' preprocessor differentials compare.
cp "${C}"/cfront_pp_*.c "${C}"/cfront_stdheaders.c "${C}"/cfront_sec_cppmacro.c "${tmp}/corpus_cpp/" ||
  { echo "  FAIL: preprocessor seed corpus"; exit 1; }

if ! python3 - "${tmp}/corpus_artifact" <<'PY'
import sys
from pathlib import Path
from bcir.abi.artifact_bundle import (
    ArtifactBundle, ArtifactFormat, ArtifactKind, ArtifactVariant, encode_bundle,
)
pack = Path(sys.argv[1]).parent.joinpath("pack.bin").read_bytes()
bundle = ArtifactBundle((
    ArtifactVariant(
        "00-root", ArtifactKind.STREAM_PACK, ArtifactFormat.STREAM_PACK,
        pack, channel="host", portable=True,
    ),
), "00-root", "00-root", 7, 3)
Path(sys.argv[1], "minimal.bcab").write_bytes(encode_bundle(bundle))
PY
then
  echo "  FAIL: BCAB seed corpus"
  exit 1
fi

# The ECN codecs: each encoding and each refused message of the fixtures, behind its codec's number.
python3 - "${tmp}/corpus_ecn_codec" <<'PY' || { echo "  FAIL: ECN codec seed corpus"; exit 1; }
import sys
from pathlib import Path
from bcir.tests.ecn_codec_fixtures import fuzz_seeds
out = Path(sys.argv[1])
for name, data in fuzz_seeds():
    out.joinpath(f"{name}.bin").write_bytes(data)
PY

python3 - "${tmp}/corpus_tf" <<'PY' || { echo "  FAIL: telemetry frame seed"; exit 1; }
import os, sys
import bcir.telemetry_frame as tf
d = sys.argv[1]
def mk(n, seq=7, ts=12345):
    recs = [tf.DataDNA(segment_id=f"s{i}", claim_id=1000 + i, cycles=100 * i, bytes=8 * i,
                       misses=i, thermal=40 + i, voltage=-i, utilization=i % 101)
            for i in range(n)]
    return tf.encode_frame(recs, seq=seq, timestamp=ts)
for n in (0, 1, 2, 5, 17, 64):
    open(os.path.join(d, f"frame_{n}.bin"), "wb").write(mk(n))
open(os.path.join(d, "stream2.bin"), "wb").write(mk(2) + mk(3))          # back-to-back frames
open(os.path.join(d, "noise.bin"), "wb").write(                          # the resync path
    b"\xde\xad\xbe\xefBTL" + mk(2) + b"\x00\x01BTLM" + mk(1))
PY

if ! python3 - "${tmp}/corpus_q8" <<'PY'
import sys
from pathlib import Path
from bcir.tests.test_model_weights_io import _write        # the canonical BCIRQ8 writer
for tied in (False, True):
    _write(Path(sys.argv[1]) / ("tied.bcirq8" if tied else "untied.bcirq8"), tied=tied)
PY
then
  echo "  SKIP BCIRQ8 seed corpus (could not build a seed artifact); fuzzing unseeded"
fi

# The decoder program interpreter: the fixture models (tied and untied) with programs of two
# lengths, and one near miss of each refusal kind (a claim the scheme refuses, a claim out of
# its data-flow order), so the campaign starts inside both the program and its refusals.
python3 - "${tmp}/corpus_dgem" <<'PY' || { echo "  FAIL: decoder program seed corpus"; exit 1; }
import sys
from pathlib import Path
from bcir.abi import encode
from bcir.frontends.models.decoder_program import (
    OP_ATTENTION, OP_KV_APPEND, OP_MATVEC, RID_X, decoder_program,
)
from bcir.tests import decoder_fixtures as fx
out = Path(sys.argv[1])
for tied in (False, True):
    spec, _, model_bytes = fx.model(tied=tied)
    for prompt_len, max_new in ((1, 1), (2, 2)):
        pack, _ = fx.planned_pack(decoder_program(spec, prompt_len, max_new))
        name = f"{'tied' if tied else 'untied'}_{prompt_len}_{max_new}"
        out.joinpath(name + ".bin").write_bytes(fx.fuzz_seed(model_bytes, encode(pack)))
        if (tied, prompt_len) == (False, 2):
            q, att = fx.claim_at(pack, OP_MATVEC), fx.claim_at(pack, OP_ATTENTION, 0)
            app = fx.claim_at(pack, OP_KV_APPEND, 0)
            for tag, edited in (
                ("program", fx.edit_claim(pack, q, writes=(RID_X,))),
                ("order", fx.swap_positions(pack, app, att)),
            ):
                out.joinpath(f"{name}_{tag}.bin").write_bytes(
                    fx.fuzz_seed(model_bytes, encode(edited))
                )
PY
# The training-program runner: the planner's program for every configuration the harness names
# (two at two steps of two micro-batches) and near misses of the check's rules (the weights read
# before they are known, an RMSNorm of another eps, alpha 2, two losses in a micro-batch), so the
# campaign starts inside the record grammar and next to its refusals (test_native_run_program
# holds each seed to its verdict).
python3 - "${tmp}/corpus_dtrain" <<'PY' || { echo "  FAIL: training-program seed corpus"; exit 1; }
import sys
from pathlib import Path
from bcir.tests.native_decoder_fixtures import fuzz_seeds
out = Path(sys.argv[1])
for name, data, _admitted in fuzz_seeds():
    out.joinpath(name + ".bin").write_bytes(data)
PY
# The training-pack lowering: the planner's pack and plan for every configuration the harness names
# (two at two steps of two micro-batches) and near misses of the lowering's refusals (two live
# values on one span, a name outside the vocabulary, a value no lifetime places, a claim past its
# value's lifetime, a block not the claim's); test_native_run_pack holds each seed to its verdict.
python3 - "${tmp}/corpus_dpack" <<'PY' || { echo "  FAIL: training-pack seed corpus"; exit 1; }
import sys
from pathlib import Path
from bcir.tests.native_decoder_fixtures import fuzz_pack_seeds
out = Path(sys.argv[1])
for name, data, _admitted in fuzz_pack_seeds():
    out.joinpath(name + ".bin").write_bytes(data)
PY
python3 - "${tmp}/corpus_control" <<'PY' || { echo "  FAIL: control-plane seed corpus"; exit 1; }
import os, sys
from bcir.tests.control_fixtures import malformed_variants, record_corpus
d = sys.argv[1]
for name, blob in record_corpus():                    # every kind, scope and reason
    open(os.path.join(d, name.replace("/", "_") + ".bin"), "wb").write(blob)
for name, blob, _status in malformed_variants():      # one per wire law
    open(os.path.join(d, "malformed_" + name + ".bin"), "wb").write(blob)
PY

python3 - "${tmp}/corpus_ring" <<'PY' || { echo "  FAIL: live-ring seed corpus"; exit 1; }
import os, sys
from bcir.tests.ring_fixtures import envelope_corpus, malformed_envelopes
d = sys.argv[1]
for name, blob in envelope_corpus():                  # mode 0: every kind, clock and unit
    open(os.path.join(d, "env_" + name + ".bin"), "wb").write(b"\x00" + blob)
for name, blob, _status in malformed_envelopes():     # mode 0: one per wire law
    open(os.path.join(d, "bad_" + name + ".bin"), "wb").write(b"\x00" + blob)
for mode in (1, 2):                                   # hostile regions and scripts
    for seed in range(8):
        body = bytes((seed * 37 + i * 11) & 0xFF for i in range(512))
        open(os.path.join(d, f"mode{mode}_{seed}.bin"), "wb").write(bytes([mode]) + body)
PY

python3 - "${tmp}/corpus_handoff" <<'PY' || { echo "  FAIL: hand-off seed corpus"; exit 1; }
import os, struct, sys
from bcir.abi.shard_manifest import split
from bcir.tests.handoff_fixtures import split_cases, whole_packs
d = sys.argv[1]
for i, (whole, ranges) in enumerate(split_cases()[:24]):   # mode 0: real manifests
    open(os.path.join(d, f"manifest_{i}.bin"), "wb").write(b"\x00" + split(whole, ranges).manifest)
for i, whole in enumerate(whole_packs()):                  # mode 1: real packs, tamper directives
    for world in (1, 3):
        directive = bytes([1, world - 1, i % 5, i % 4]) + struct.pack("<I", 97 * i + 13) + b"\x55"
        open(os.path.join(d, f"shards_{i}_{world}.bin"), "wb").write(directive + whole)
for mode in (2, 3):                                        # modes 2-3: table scripts, step graphs
    for seed in range(8):
        body = bytes((seed * 29 + k * (mode * 6 + 1)) & 0xFF for k in range(400))
        open(os.path.join(d, f"mode{mode}_{seed}.bin"), "wb").write(bytes([mode]) + body)
PY

python3 - "${tmp}/corpus_kplan" <<'PY' || { echo "  FAIL: planner seed corpus"; exit 1; }
import os, sys
from bcir.abi.planner_abi import encode_input, encode_realization
from bcir.kbcir.realize import optimize
from bcir.tests.planner_fixtures import corpus_cases, malformed_inputs, malformed_realizations
d = sys.argv[1]
for i, case in enumerate(corpus_cases()[::97][:32]):   # modes 0 and 2: real records; 1: plans
    args = (case.module, case.h, case.theta, case.policy)
    record = encode_input(*args)
    open(os.path.join(d, f"input_{i}.bin"), "wb").write(b"\x00" + record)
    open(os.path.join(d, f"unsealed_{i}.bin"), "wb").write(b"\x02" + record[:-4])
    try:
        plan = encode_realization(optimize(*args))
    except Exception:
        continue
    open(os.path.join(d, f"plan_{i}.bin"), "wb").write(b"\x01" + plan)
from bcir.tests.planner_fixtures import measured_cases    # PX-3b-2: version-1 records and plans
for i, case in enumerate(measured_cases()[::7][:16]):
    args = (case.module, case.h, case.theta, case.policy)
    record = encode_input(*args)
    open(os.path.join(d, f"measured_input_{i}.bin"), "wb").write(b"\x00" + record)
    open(os.path.join(d, f"measured_unsealed_{i}.bin"), "wb").write(b"\x02" + record[:-4])
    try:
        plan = encode_realization(optimize(*args))
    except Exception:
        continue
    open(os.path.join(d, f"measured_plan_{i}.bin"), "wb").write(b"\x01" + plan)
for name, blob, _status in malformed_inputs():           # one per law
    open(os.path.join(d, "bad_input_" + name + ".bin"), "wb").write(b"\x00" + blob)
for name, blob, _status in malformed_realizations():
    open(os.path.join(d, "bad_plan_" + name + ".bin"), "wb").write(b"\x01" + blob)
from bcir.abi.planner_abi import encode_binding               # mode 3: bindings (CXX4)
from bcir.tests.hydrate_fixtures import malformed
for i, case in enumerate(corpus_cases()[::97][:32]):
    open(os.path.join(d, f"binding_{i}.bin"), "wb").write(b"\x03" + encode_binding(case.module))
for i, (_label, _module, (_bkpi, _bkpr, bkpb), _status) in enumerate(malformed()):
    open(os.path.join(d, f"bad_binding_{i}.bin"), "wb").write(b"\x03" + bkpb)
PY

# The fast path takes the same projections as the X.690 harness -- seed both.
python3 - "${tmp}/corpus_asn1" <<'ASN1SEED' || { echo "  FAIL: X.690 seed"; exit 1; }
import os, sys
from bcir.asn1.streampack import encode_pack
from bcir.examples import PROGRAMS
from bcir.gem import hydrate
from bcir.kbcir import optimize
from bcir.kbcir.cost import TargetProfile, Theta
d = sys.argv[1]
h, theta = TargetProfile.x86_avx512(), Theta.cool()
for name, build in sorted(PROGRAMS.items()):
    module = build()
    open(os.path.join(d, name + ".der"), "wb").write(
        encode_pack(hydrate(module, optimize(module, h, theta))))
# The values of test_asn1_x690.py: the constructed and indefinite forms coverage needs.
for name, octets in {
    "string_primitive": "1a054d6f6f7273",
    "string_indefinite": "3a8004034d6f6f040272730000",
    "bitstring_constructed": "2380030300c1a9030304b2700000",
    "oid_2_999_1400": "060488378a78",
    "sequence": "300916044c696e640101ff",
}.items():
    open(os.path.join(d, name + ".bin"), "wb").write(bytes.fromhex(octets))
ASN1SEED
cp "${tmp}"/corpus_asn1/*.der "${tmp}/corpus_sp_fast/" 2>/dev/null || true
# IF-3: the DER of a schema-generated value of every IF-1 corpus type (certificates, CMS,
# PKCS), each admitted by the constraint checker -- seeded after the copy above, so the
# StreamPack fast path's corpus stays StreamPacks.
python3 "${ROOT}/tools/asn1/seeds.py" "${tmp}/corpus_asn1" --max-len 8192 \
  || { echo "  FAIL: IF-3 X.690 seeds"; exit 1; }

# --- run the campaigns, at most ${JOBS} at a time ----------------------------------------
echo "[fuzz] ${#KEYS[@]} campaigns x ${RUNS} runs (<=${MAX_TIME}s each), ${JOBS} at a time"
# Each campaign records its own exit status in a file rather than the caller waiting on a
# specific PID: the slot scheduler below uses `wait -n`, which reaps an ARBITRARY child, so a
# later `wait "${pid}"` would find the status already consumed and report a false pass.
run_campaign() {  # <key>
  local key="$1" corpus="${tmp}/corpus_$1"
  [ -d "${corpus}" ] || corpus=""
  # -artifact_prefix keeps the crashing unit out of the CHECKOUT: libFuzzer writes it to the
  # working directory by default, and seven concurrent campaigns would litter the repo root.
  # The log we tail on failure already carries the unit's Base64, which is what reproduces it.
  # shellcheck disable=SC2086 -- FLAGS/corpus are deliberate word-split libFuzzer arguments.
  "${tmp}/fuzz_${key}" -runs="${RUNS}" -max_total_time="${MAX_TIME}" \
    -artifact_prefix="${tmp}/artifact_${key}_" ${FLAGS[${key}]} \
    ${corpus} >"${tmp}/log_${key}" 2>&1
  echo "$?" >"${tmp}/rc_${key}"
}

for key in "${KEYS[@]}"; do
  # Block until a slot frees. `wait -n` returns as soon as ANY child exits, which is what
  # keeps the long poles running while short campaigns cycle through the remaining slots.
  while [ "$(jobs -rp | wc -l)" -ge "${JOBS}" ]; do wait -n 2>/dev/null || break; done
  run_campaign "${key}" &
done
wait

fail=0
for key in "${KEYS[@]}"; do
  rc="$(cat "${tmp}/rc_${key}" 2>/dev/null || echo missing)"
  if [ "${rc}" = "0" ]; then
    echo "  PASS libFuzzer ${LABEL[${key}]} (${RUNS} runs, no crash)"
  else
    echo "  FAIL: libFuzzer ${LABEL[${key}]} found a crash (exit ${rc})"
    tail -40 "${tmp}/log_${key}" 2>/dev/null; fail=1
  fi
done
[ "${fail}" -eq 0 ] || exit 1
echo "[fuzz] ok"

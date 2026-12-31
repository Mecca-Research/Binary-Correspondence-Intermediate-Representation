#ifndef BCIR_AI_KERNELS_H
#define BCIR_AI_KERNELS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32) && defined(BCIR_AI_BUILD_SHARED)
#define BCIR_AI_API __declspec(dllexport)
#elif defined(_WIN32) && defined(BCIR_AI_USE_SHARED)
#define BCIR_AI_API __declspec(dllimport)
#else
#define BCIR_AI_API
#endif

#define BCIR_AI_MAX_ELEMENTS UINT32_C(67108864)
#define BCIR_AI_MAX_PATTERNS UINT32_C(65536)
#define BCIR_AI_MAX_DIMENSION UINT32_C(4096)
#define BCIR_AI_MAX_TOP_K UINT32_C(1024)
#define BCIR_AI_MAX_FACTS UINT32_C(262144) /* optimization_memory._MAX_FACTS */
#define BCIR_AI_ABI_VERSION UINT32_C(1)

#define BCIR_AI_OK 0
#define BCIR_AI_INVALID_ARGUMENT (-1)
#define BCIR_AI_INVALID_NUMBER (-2)

typedef struct bcir_ai_match {
  uint32_t index;
  uint64_t squared_distance;
} bcir_ai_match;

/* Runtime handshake for explicitly loaded shared libraries. */
BCIR_AI_API uint32_t bcir_ai_abi_version(void);

/* Quantize finite f64 values with the same symmetric, power-of-two bridge used
 * by bcir.kbcir.quantize.  Q8 codes are signed [-127, 127].  Q4 codes are
 * signed [-7, 7], packed low nibble first with zero odd-element padding.
 *
 * Every pointer is borrowed and input/output spans must not overlap. Capacities
 * are measured in elements except for packed_capacity, which is bytes. The
 * functions validate the complete input before mutating either output, and
 * allocate no memory. */
BCIR_AI_API int bcir_ai_quantize_q8_f64(
    const double *values, size_t element_count, size_t group_size,
    int16_t *exponents, size_t exponent_capacity,
    int8_t *codes, size_t code_capacity);

BCIR_AI_API int bcir_ai_quantize_q4_f64(
    const double *values, size_t element_count, size_t group_size,
    int16_t *exponents, size_t exponent_capacity,
    uint8_t *packed_codes, size_t packed_capacity);

/* Cache-friendly row-major [input_count, output_count] BCIRQ8 matrix-vector
 * kernel.  Exponents are little-endian signed int16 values, one per group.
 * Input, weights, and output must not overlap. The output is zeroed if
 * arithmetic produces a non-finite value. */
BCIR_AI_API int bcir_ai_q8_matvec_f64(
    const double *input, size_t input_count,
    const uint8_t *codes, size_t code_count,
    const uint8_t *exponents_le, size_t exponent_count,
    size_t output_count, size_t group_size, double *output);

/* Validate one symmetric BCIRQ8 code/exponent inventory once, then reuse the
 * prevalidated entry points inside a decoder.  The prevalidated functions still
 * check dimensions, finite activations, capacities, and finite outputs; they
 * only omit rescanning immutable weight bytes on every token. */
BCIR_AI_API int bcir_ai_q8_values_validate(
    const uint8_t *codes, size_t code_count,
    const uint8_t *exponents_le, size_t exponent_count,
    size_t element_count, size_t group_size);

BCIR_AI_API int bcir_ai_q8_matvec_f64_prevalidated(
    const double *input, size_t input_count,
    const uint8_t *codes, size_t code_count,
    const uint8_t *exponents_le, size_t exponent_count,
    size_t output_count, size_t group_size, double *output);

/* Output-major [output_count, input_count] counterpart used by embedding/head
 * projections.  Each output dot preserves increasing-input accumulation order. */
BCIR_AI_API int bcir_ai_q8_rows_dot_f64(
    const double *input, size_t input_count,
    const uint8_t *codes, size_t code_count,
    const uint8_t *exponents_le, size_t exponent_count,
    size_t output_count, size_t group_size, double *output);

BCIR_AI_API int bcir_ai_q8_rows_dot_f64_prevalidated(
    const double *input, size_t input_count,
    const uint8_t *codes, size_t code_count,
    const uint8_t *exponents_le, size_t exponent_count,
    size_t output_count, size_t group_size, double *output);

/* Q8-LANES: the two matrix kernels above on a named instance -- 1 the portable loops, 2 AVX2, 4 AVX-512
 * (x86-64 Linux under GCC or Clang) -- each the portable loops' value for every output, bit for bit: an
 * output's chain is the loop's own, term for term in its order, and the vector instances only run several
 * outputs' chains side by side. bcir_ai_q8_instances() is the instances this host admits, as bits (1
 * always). An _instance entry is its prevalidated entry run on `instance` (0: the widest admitted), and
 * refuses an instance the host does not admit with BCIR_AI_INVALID_ARGUMENT, writing nothing; the
 * prevalidated entries run the widest. */
BCIR_AI_API int bcir_ai_q8_instances(void);

BCIR_AI_API int bcir_ai_q8_matvec_f64_instance(
    int instance, const double *input, size_t input_count,
    const uint8_t *codes, size_t code_count,
    const uint8_t *exponents_le, size_t exponent_count,
    size_t output_count, size_t group_size, double *output);

BCIR_AI_API int bcir_ai_q8_rows_dot_f64_instance(
    int instance, const double *input, size_t input_count,
    const uint8_t *codes, size_t code_count,
    const uint8_t *exponents_le, size_t exponent_count,
    size_t output_count, size_t group_size, double *output);

/* DECODE-THREADS: the matvec's outputs [column_begin, column_end) alone, so that callers may compute a matvec's
 * columns in parts, each part on its own thread. Each of those outputs is the whole call's, bit for bit -- its
 * chain the loop's own over every input row in order -- and the outputs outside the range are neither read nor
 * written. column_begin < column_end <= output_count, else BCIR_AI_INVALID_ARGUMENT and nothing written; the
 * other refusals are bcir_ai_q8_matvec_f64_instance's. A non-finite output in the range zeroes the range and
 * returns BCIR_AI_INVALID_NUMBER: a caller that splits a call zeroes the rest of its output on that status, as
 * the whole call would. The instance is named as the _instance entries name one (0: the widest admitted); like
 * the prevalidated entries these trust the codes and exponents. */
BCIR_AI_API int bcir_ai_q8_matvec_f64_columns(
    const double *input, size_t input_count,
    const uint8_t *codes, size_t code_count,
    const uint8_t *exponents_le, size_t exponent_count,
    size_t output_count, size_t group_size,
    size_t column_begin, size_t column_end, double *output);

BCIR_AI_API int bcir_ai_q8_matvec_f64_columns_instance(
    int instance, const double *input, size_t input_count,
    const uint8_t *codes, size_t code_count,
    const uint8_t *exponents_le, size_t exponent_count,
    size_t output_count, size_t group_size,
    size_t column_begin, size_t column_end, double *output);

/* HEAD-PACK: the row dots over their codes and exponents packed once for the vector instances. A pack holds the
 * rows in blocks of eight -- block b rows 8b to 8b + 7, a short last block's missing rows all zero bytes -- and a
 * block its rows' groups in order, input_count / group_size of them (input_count a multiple of group_size, so
 * that each group lies in one row), each a segment of 16 + 8 * group_size bytes: the eight rows' exponents of
 * that group, int16 little-endian (row 8b + i at bytes 2i and 2i + 1), then for each of the group's coordinates
 * in order the eight rows' codes (row 8b + i at byte i). bcir_ai_q8_rows_pack_size gives a pack's size,
 * ceil(output_count / 8) * (input_count / group_size) * (16 + 8 * group_size) bytes. bcir_ai_q8_rows_pack checks
 * the codes and exponents as bcir_ai_q8_values_validate does and writes the pack, or refuses and writes nothing;
 * codes, exponents and pack must not overlap. The packed entries are the row dots of the rows packed: every
 * output, and every status, bcir_ai_q8_rows_dot_f64_instance's over the same codes and exponents, on an instance
 * named as the _instance entries name one (0: the widest admitted). Like the prevalidated entries they trust
 * the pack, which must be bcir_ai_q8_rows_pack's bytes, unmodified; a pack of more rows serves a call with
 * fewer, its first rows'. */
BCIR_AI_API int bcir_ai_q8_rows_pack_size(size_t input_count, size_t output_count, size_t group_size,
                                          size_t *packed_size);

BCIR_AI_API int bcir_ai_q8_rows_pack(
    const uint8_t *codes, size_t code_count,
    const uint8_t *exponents_le, size_t exponent_count,
    size_t input_count, size_t output_count, size_t group_size,
    uint8_t *packed, size_t packed_capacity);

BCIR_AI_API int bcir_ai_q8_rows_dot_f64_packed(
    const double *input, size_t input_count,
    const uint8_t *packed, size_t packed_size,
    size_t output_count, size_t group_size, double *output);

BCIR_AI_API int bcir_ai_q8_rows_dot_f64_packed_instance(
    int instance, const double *input, size_t input_count,
    const uint8_t *packed, size_t packed_size,
    size_t output_count, size_t group_size, double *output);

/* Exact Q15 squared-L2 top-k.  Pattern rows and query coordinates are signed
 * int16.  `eligible` is optional; when present it contains only 0/1 bytes.
 * Pattern order is the deterministic tie-break (the Python contract stores
 * patterns in SHA-256 order). Matches must not overlap any input and are
 * returned sorted by distance/index. */
BCIR_AI_API int bcir_ai_q15_topk(
    const int16_t *query, const int16_t *patterns,
    const uint8_t *eligible, size_t pattern_count, size_t dimension,
    size_t top_k, bcir_ai_match *matches, size_t match_capacity,
    size_t *match_count);

/* AIS-3. Borrow one Q15 matrix, lane vectors (dimension each), binary
 * masks (rows each), and distinct caller-owned running sums (rows each).
 * Up to 64 lanes. Start sums at zero. On failure discard all scratch.
 * visited counts physical rows read, irrespective of the number of lanes. */
typedef struct bcir_ai_batch_lane {
  const int16_t *vector;
  const uint8_t *mask;
  uint64_t *sums;
} bcir_ai_batch_lane;

BCIR_AI_API int bcir_ai_q15_batch(
    const int16_t *codes, size_t elements, size_t rows, size_t dimension,
    const bcir_ai_batch_lane *lanes, size_t width, size_t *visited);

/* Rank a single lane across shards. Output capacity >= min(k, rows). */
BCIR_AI_API int bcir_ai_batch_prefix(
    const uint8_t *mask, const uint64_t *sums, size_t rows, size_t k,
    bcir_ai_match *out, size_t capacity, size_t *count);

/* AIS-2: query dispatch operands. The caller owns all spans for one call.
 * Commands 1..6 are resolve, intersect, seek, topk, fuse and fetch in
 * hydrated order. Posting terms (0 include, 1 exclude) carry row ids.
 * Range terms (2 <, 3 <=, 4 >, 5 >=) carry sorted (value, row) pairs.
 * Each space carries rows*dimension native int16 values and one vector.
 * mask, marks, sums, local and out are distinct scratch/output spans of
 * at least rows elements each. Fetch yields late handles, never text. */
typedef struct bcir_ai_query_term {
  uint32_t kind;
  const uint32_t *ids;
  const int64_t *values;
  size_t count;
  int64_t bound;
} bcir_ai_query_term;

typedef struct bcir_ai_query_space {
  const int16_t *vector;
  const int16_t *codes;
  size_t dimension, elements, shard;
} bcir_ai_query_space;

BCIR_AI_API int bcir_ai_query_execute(
    const uint8_t *commands, size_t command_count,
    const uint8_t *admission, size_t rows,
    const bcir_ai_query_term *terms, size_t term_count,
    const bcir_ai_query_space *spaces, size_t space_count,
    size_t k, size_t breadth, uint32_t fusion,
    uint8_t *mask, uint8_t *marks, uint64_t *sums, bcir_ai_match *local,
    bcir_ai_match *out, size_t capacity, size_t *count);


/* The optimization memory's hard rail (bcir/kbcir/optimization_memory.py): pattern i is admitted when
 * every fact it requires is active, so a fuzzy match can never stand in for a missing hardware or
 * program fact. Pattern i requires facts required_ids[required_offsets[i] .. required_offsets[i + 1]),
 * each an index into the memory's canonical fact list of fact_count; active[f] is 1 when fact f holds
 * for this query and 0 when not. Writes eligible[i] (1 or 0) for every pattern: the mask
 * bcir_ai_q15_topk takes. Refused before anything is written: a NULL, no pattern, more patterns or
 * facts than the memory's bounds, offsets that do not start at 0 and rise to required_count, an id at
 * or past fact_count, and an active byte that is neither 0 nor 1. */
BCIR_AI_API int bcir_ai_facts_admit(
    const uint32_t *required_offsets, const uint32_t *required_ids, size_t required_count,
    size_t pattern_count, const uint8_t *active, size_t fact_count, uint8_t *eligible);

#ifdef __cplusplus
}
#endif

#endif

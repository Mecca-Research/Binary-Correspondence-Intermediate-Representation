/* Freestanding byte_bpe.v2. The hosting layer must bind the tokenizer
 * normalization string to the selected generation before preparing ranks.
 * Caller buffers and immutable rules do not alias. No implicit specials. */
#ifndef BCIR_UC_BPE_H
#define BCIR_UC_BPE_H
#include "bcir_unicode.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct bcir_uc_ranks {
  const uint32_t *rules, *table;
  uint32_t count, mask;
} bcir_uc_ranks;
/* Rules are triples. table has slots words, a power of two >= 2*count.
 * Duplicate pairs retain the first rank. */
int bcir_uc_rank(bcir_uc_ranks *plan, const uint32_t *rules, size_t count, uint32_t *table,
                 size_t slots);
/* NFC+LF scalar output from bcir_uc_apply -> UTF-8. */
int bcir_uc_bytes(const uint32_t *scalars, size_t n, uint8_t *out, size_t capacity,
                  size_t *written);
/* Input is already normalized. Five work words per byte. out holds bytes
 * words. strategy=0 for the indexed heap, 1 for sequential merge passes. */
int bcir_uc_encode(const bcir_uc_ranks *plan, const uint8_t *utf8, size_t bytes, unsigned strategy,
                   uint32_t *work, uint32_t *out, size_t *written);
/* stack has count+1 words. UNK and ill-formed output are refused. */
int bcir_uc_decode(const bcir_uc_ranks *plan, const uint32_t *ids, size_t n, uint32_t *stack,
                   uint8_t *out, size_t cap, size_t *written);
/* AIS-5. A strict UTF-8 stream, NFC+LF and byte_bpe.v2. All storage is
 * caller-owned and disjoint. Keep the opened view, prepared ranks and
 * buffers alive through final. Each input chunk is borrowed for one call.
 * Tokens need capacity words, work needs 5*capacity words. Optional outputs
 * each need capacity elements. Source cuts count original bytes/scalars,
 * normalized cuts count NFC+LF bytes/scalars. No implicit BOS or EOS. */
typedef struct bcir_uc_text_buffers {
  uint32_t *tokens, *normalized;
  bcir_uc_boundary *source_graphemes, *source_words, *graphemes, *words;
} bcir_uc_text_buffers;
typedef struct bcir_uc_text_result {
  size_t tokens, scalars, source_graphemes, source_words, graphemes, words;
} bcir_uc_text_result;
typedef struct bcir_uc_text {
  const bcir_uc_view *v;
  const bcir_uc_ranks *ranks;
  bcir_uc_text_buffers out;
  bcir_uc_text_result counts;
  bcir_uc_stream source_g, source_w, g, w;
  uint32_t *work;
  size_t cap, bytes, start, pending, ids;
  uint32_t point, need, minimum, cr, closed, strategy;
} bcir_uc_text;
size_t bcir_uc_text_size(void);
/* strategy 0 = heap, 1 = passes. A failed feed poisons this operation.
 * Only a successful final feed publishes lengths. Discard all other output. */
int bcir_uc_text_begin(bcir_uc_text *s, const bcir_uc_view *v, const bcir_uc_ranks *ranks,
                       const bcir_uc_text_buffers *out, uint32_t *work, size_t capacity,
                       unsigned strategy);
int bcir_uc_text_feed(bcir_uc_text *s, const uint8_t *input, size_t bytes, unsigned final,
                      bcir_uc_text_result *result);
#ifdef __cplusplus
}
#endif
#endif

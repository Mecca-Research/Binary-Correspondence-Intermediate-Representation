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
#ifdef __cplusplus
}
#endif
#endif

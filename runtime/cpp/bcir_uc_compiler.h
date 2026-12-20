/* Hosted Unicode compiler, part of bcir_solver. No C++ types cross the facade. */
#ifndef BCIR_UC_COMPILER_H
#define BCIR_UC_COMPILER_H
#include "bcir_host_alloc.h"
#ifdef __cplusplus
extern "C" {
#endif
enum bcir_uc_build_status {
  BCIR_UCB_OK,
  BCIR_UCB_INVALID,
  BCIR_UCB_SPACE,
  BCIR_UCB_NOMEM,
  BCIR_UCB_LIMIT
};
/* Lower strictly increasing range starts to a page directory. A uniform page
 * is its row id. Otherwise the high bit tags a word offset to a dense leaf.
 * A null output and zero capacity requests the exact word count. */
int bcir_uc_pages(const uint32_t *starts, size_t count, uint32_t limit, unsigned shift,
                  const bcir_host_allocator *allocator, uint32_t *out, size_t cap, size_t *written);
/* Train byte_bpe.v2 on NFC+LF normalized UTF-8 documents. ends[] are
 * cumulative byte counts, so no pair spans documents. Return triples of
 * uint32_t, in rank order. stop before exceeding the caller's work budget. */
int bcir_uc_fit(const uint8_t *data, size_t bytes, const uint32_t *ends, size_t documents,
                unsigned vocab, unsigned minimum, uint64_t work,
                const bcir_host_allocator *allocator, uint32_t *out, size_t cap, size_t *written);
#ifdef __cplusplus
}
#endif
#endif

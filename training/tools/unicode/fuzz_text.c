/* AIS-5 hosted boundary test. stdin = trusted digest followed by the
 * generated table. Perturb bytes and chunk cuts, never the trust anchor. */
#include "bcir_uc_bpe.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { N = 128, CAP = 8 * N + 4 };
static uint32_t image[BCIR_UC_MAX_WORDS];
static bcir_uc_view view;
static bcir_uc_ranks ranks;
static uint32_t seed = 0x571be7u;

static uint32_t draw(uint32_t n) {
  seed = seed * 1664525u + 1013904223u;
  return (seed >> 8) % n;
}

static void cuts(const uint8_t *raw, size_t n, unsigned word,
                 const bcir_uc_boundary *actual, size_t count) {
  bcir_uc_stream stream;
  bcir_uc_boundary ref[CAP];
  size_t size;
  assert(!bcir_uc_begin(&stream, &view, word));
  assert(!bcir_uc_feed(&stream, raw, n, 1, ref, CAP, &size));
  assert(count == size && !memcmp(ref, actual, size * sizeof(*ref)));
}

static int trial(const uint8_t *raw, size_t n, size_t capacity) {
  uint32_t reference[CAP], scratch[5 * CAP], ids[CAP];
  uint8_t bytes[CAP];
  size_t length, nb, nt;
  unsigned diagnostic;
  int refused = bcir_uc_apply(&view, BCIR_UC_NFC_LF, BCIR_UC_FORCE_FULL, raw, n, scratch,
                              reference, CAP, &length, &diagnostic);
  /* Separate exact-size allocations put sanitizer red zones at every capacity. */
  uint32_t *work = malloc(5 * capacity * sizeof(*work));
  bcir_uc_text_buffers b = {
      malloc(capacity * sizeof(uint32_t)), malloc(capacity * sizeof(uint32_t)),
      malloc(capacity * sizeof(bcir_uc_boundary)), malloc(capacity * sizeof(bcir_uc_boundary)),
      malloc(capacity * sizeof(bcir_uc_boundary)), malloc(capacity * sizeof(bcir_uc_boundary))};
  assert(work && b.tokens && b.normalized && b.source_graphemes && b.source_words &&
         b.graphemes && b.words);
  bcir_uc_text s;
  bcir_uc_text_result result;
  assert(!bcir_uc_text_begin(&s, &view, &ranks, &b, work, capacity, draw(2)));
  int status = 0;
  size_t i = 0;
  while (i < n && !status) {
    size_t part = 1 + draw((uint32_t)(n - i));
    uint8_t *p = malloc(part);
    assert(p);
    memcpy(p, raw + i, part);
    status = bcir_uc_text_feed(&s, p, part, 0, &result);
    free(p);
    assert(!result.tokens && !result.scalars && !result.words && !result.source_words &&
           !result.graphemes && !result.source_graphemes);
    if (!status)
      status = bcir_uc_text_feed(&s, NULL, 0, 0, &result);
    i += part;
  }
  if (!status)
    status = bcir_uc_text_feed(&s, NULL, 0, 1, &result);
  if (status == BCIR_UC_SPACE) {
    assert(capacity < CAP);
  } else if (refused) {
    assert(status == BCIR_UC_INVALID);
  } else {
    assert(!status && result.scalars == length);
    assert(!memcmp(reference, b.normalized, length * sizeof(uint32_t)));
    assert(!bcir_uc_bytes(reference, length, bytes, CAP, &nb));
    assert(!bcir_uc_encode(&ranks, bytes, nb, 1, scratch, ids, &nt));
    assert(result.tokens == nt && !memcmp(ids, b.tokens, nt * sizeof(uint32_t)));
    cuts(raw, n, 0, b.source_graphemes, result.source_graphemes);
    cuts(raw, n, 1, b.source_words, result.source_words);
    cuts(bytes, nb, 0, b.graphemes, result.graphemes);
    cuts(bytes, nb, 1, b.words, result.words);
  }
  if (status)
    assert(!result.tokens && !result.scalars && !result.words && !result.source_words &&
           !result.graphemes && !result.source_graphemes);
  assert(bcir_uc_text_feed(&s, NULL, 0, 1, &result) == BCIR_UC_INVALID);
  assert(!result.tokens && !result.scalars);
  free(work);
  free(b.tokens);
  free(b.normalized);
  free(b.source_graphemes);
  free(b.source_words);
  free(b.graphemes);
  free(b.words);
  return status;
}

int main(void) {
  uint8_t digest[32], input[N];
  uint32_t rules[] = {101, 102, 260, 260, 260, 261, 101, 102, 262, 228, 193, 263};
  uint32_t table[16];
  assert(fread(digest, 1, sizeof(digest), stdin) == sizeof(digest));
  size_t words = fread(image, sizeof(uint32_t), BCIR_UC_MAX_WORDS, stdin);
  assert(feof(stdin) && !ferror(stdin) && !bcir_uc_open(&view, image, words, digest));
  assert(!bcir_uc_rank(&ranks, rules, 4, table, 16));
  const char *seeds[] = {"ababab", "\r\n", "e\xcc\x81", "\xe0\xbd\x92\xe0\xbd\x80\xe0\xbd\xb3",
                         "\xe1\x84\x80\xe1\x85\xa1\xe1\x86\xa8", "\xf0\x9f\x98\xba",
                         "3,456", "z\xcc\x95\xcc\x80", "\xc2\xa0", "'\n"};
  unsigned accepted = 0, invalid = 0, space = 0;
  for (unsigned t = 0; t < 20000; t++) {
    size_t len = 0;
    unsigned spans = draw(14);
    for (unsigned i = 0; i < spans; i++) {
      const char *p = seeds[draw(sizeof(seeds) / sizeof(*seeds))];
      size_t n = strlen(p);
      assert(len + n <= N);
      memcpy(input + len, p, n);
      len += n;
    }
    if (len && t % 2)
      input[draw((uint32_t)len)] = (uint8_t)draw(256);
    if (t % 5 == 0)
      len = draw((uint32_t)len + 1);
    if (t % 7 == 0)
      for (size_t i = 0; i < len; i++)
        input[i] = (uint8_t)draw(256);
    int status = trial(input, len, CAP);
    accepted += status == BCIR_UC_OK;
    invalid += status == BCIR_UC_INVALID;
    space += trial(input, len, 1 + draw((uint32_t)len + 2)) == BCIR_UC_SPACE;
  }
  assert(accepted > 5000 && invalid > 2000 && space > 2000);
  printf("AIS-5 fuzz: %u valid, %u malformed, %u space refusals in 20000 tight reruns\n",
         accepted, invalid, space);
  return 0;
}

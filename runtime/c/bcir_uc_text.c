/* AIS-5. One decode of the borrowed stream. Only the unsettled NFC
 * sequence survives a chunk boundary. The BPE heap reuses that workspace. */
#include "bcir_uc_bpe.h"
#include "bcir_unicode_internal.h"

size_t bcir_uc_text_size(void) {
  return sizeof(bcir_uc_text);
}

int bcir_uc_text_begin(bcir_uc_text *s, const bcir_uc_view *v, const bcir_uc_ranks *ranks,
                       const bcir_uc_text_buffers *out, uint32_t *work, size_t capacity,
                       unsigned strategy) {
  if (!s || !v || !v->rows || !ranks || !ranks->table || !out || !out->tokens || !work ||
      !capacity || capacity > BCIR_UC_MAX_WORDS || strategy > 1)
    return BCIR_UC_INVALID;
  bcir_uc_text fresh = {0};
  fresh.v = v;
  fresh.ranks = ranks;
  fresh.out = *out;
  fresh.work = work;
  fresh.cap = capacity;
  fresh.strategy = strategy;
  UC_TRY(bcir_uc_begin(&fresh.source_g, v, 0));
  UC_TRY(bcir_uc_begin(&fresh.source_w, v, 1));
  UC_TRY(bcir_uc_begin(&fresh.g, v, 0));
  UC_TRY(bcir_uc_begin(&fresh.w, v, 1));
  *s = fresh;
  return BCIR_UC_OK;
}

static int normalized_point(bcir_uc_text *s, uint32_t cp) {
  uint8_t bytes[4];
  size_t width = 1;
  if (cp < 128)
    bytes[0] = (uint8_t)cp;
  else
    UC_TRY(bcir_uc_bytes(&cp, 1, bytes, sizeof(bytes), &width));
  if (width > s->cap - s->ids)
    return BCIR_UC_SPACE;
  if (s->out.graphemes || s->out.words) {
    uint32_t f = uc_props(s->v, cp);
    if (s->out.graphemes)
      UC_TRY(bcir_uc_break_point(&s->g, f, s->ids, s->out.graphemes, s->cap,
                                 &s->counts.graphemes));
    if (s->out.words)
      UC_TRY(bcir_uc_break_point(&s->w, f, s->ids, s->out.words, s->cap, &s->counts.words));
  }
  if (s->out.normalized)
    s->out.normalized[s->counts.scalars] = cp;
  s->counts.scalars++;
  for (size_t i = 0; i < width; i++)
    s->out.tokens[s->ids++] = 4u + bytes[i];
  return BCIR_UC_OK;
}

static int flush(bcir_uc_text *s) {
  if (!s->pending)
    return BCIR_UC_OK;
  uc_buf in = {s->work, s->pending, s->cap};
  uc_buf out = {s->work + s->cap, 0, s->cap};
  uc_buf tmp = {s->work + 2 * s->cap, 0, s->cap};
  /* A lone ASCII starter is always NFC. For other runs share the UC-4
   * quick check, stable reordering, exclusions and Hangul composition. */
  if (s->pending == 1 && s->work[0] < 128) {
    UC_TRY(normalized_point(s, s->work[0]));
  } else {
    UC_TRY(bcir_uc_norm(s->v, BCIR_UC_NFC, in, &out, tmp, 0));
    for (size_t i = 0; i < out.n; i++)
      UC_TRY(normalized_point(s, out.p[i]));
  }
  s->pending = 0;
  return BCIR_UC_OK;
}

static int source_point(bcir_uc_text *s, uint32_t cp) {
  const uint32_t *row = uc_row(s->v, cp);
  if (s->out.source_graphemes)
    UC_TRY(bcir_uc_break_point(&s->source_g, row[1], s->start, s->out.source_graphemes, s->cap,
                               &s->counts.source_graphemes));
  if (s->out.source_words)
    UC_TRY(bcir_uc_break_point(&s->source_w, row[1], s->start, s->out.source_words, s->cap,
                               &s->counts.source_words));
  unsigned skip = s->cr && cp == 10;
  s->cr = cp == 13;
  if (skip)
    return BCIR_UC_OK;
  /* A class-zero scalar alone is insufficient. A Hangul V or T can
   * combine backwards and a Tibetan vowel can decompose into nonstarters.
   * Wait for a class-zero NFC_QC=Yes starter, even across empty feeds. */
  if (!(row[1] & 255u) && !((row[8] >> 12) & 3u))
    UC_TRY(flush(s));
  if (s->pending == s->cap)
    return BCIR_UC_SPACE;
  s->work[s->pending++] = s->cr ? 10 : cp;
  return BCIR_UC_OK;
}

int bcir_uc_text_feed(bcir_uc_text *s, const uint8_t *input, size_t bytes, unsigned final,
                      bcir_uc_text_result *result) {
  bcir_uc_text_result none = {0};
  if (result)
    *result = none;
  if (!s || !s->v || s->closed)
    return BCIR_UC_INVALID;
  s->closed = 1;
  if (!result || (bytes && !input) || final > 1 || bytes > BCIR_UC_MAX_WORDS - s->bytes)
    return BCIR_UC_INVALID;
  for (size_t i = 0; i < bytes; i++) {
    if (!s->need)
      s->start = s->bytes;
    int state = uc_decode(&s->point, &s->need, &s->minimum, input[i]);
    if (state < 0)
      return BCIR_UC_INVALID;
    s->bytes++;
    if (state)
      UC_TRY(source_point(s, s->point));
  }
  if (!final) {
    s->closed = 0;
    return BCIR_UC_OK;
  }
  if (s->need)
    return BCIR_UC_INVALID;
  UC_TRY(flush(s));
  if (s->out.source_graphemes)
    UC_TRY(bcir_uc_break_end(&s->source_g, s->bytes, s->out.source_graphemes, s->cap,
                             &s->counts.source_graphemes));
  if (s->out.source_words)
    UC_TRY(bcir_uc_break_end(&s->source_w, s->bytes, s->out.source_words, s->cap,
                             &s->counts.source_words));
  if (s->out.graphemes)
    UC_TRY(bcir_uc_break_end(&s->g, s->ids, s->out.graphemes, s->cap, &s->counts.graphemes));
  if (s->out.words)
    UC_TRY(bcir_uc_break_end(&s->w, s->ids, s->out.words, s->cap, &s->counts.words));
  UC_TRY(bcir_uc_merge_ids(s->ranks, s->ids, s->strategy, s->work, s->out.tokens,
                           &s->counts.tokens));
  *result = s->counts;
  return BCIR_UC_OK;
}

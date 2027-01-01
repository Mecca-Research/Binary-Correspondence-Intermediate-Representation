/*===- ecn_codec_text.h - values of bcir_ecn_codec.h as text, for the programs that test the codecs ------------===
 *
 * A value is the letter of its form, `a` for BCIR_ECN_NOTHING and so on in the order of the header; what it is of its
 * own; the mark that a decoder put on it, ' for BCIR_ECN_BY_DEFAULT and " for BCIR_ECN_SET_BY_ENCODER; a blank; and its
 * parts. `i2 c5 d1 ` is a structure of 5 and TRUE, `f2:00ff ` two octets, `g3:102,111,103, ` three characters and
 * `j1 b ` the second alternative with a null.
 *
 * Not for a target: what stands here allocates and calls itself. Each piece of memory is as large as what is in it, so
 * that a sanitizer sees a step beyond any of them.
 *===----------------------------------------------------------------------===*/
#ifndef ECN_CODEC_TEXT_H
#define ECN_CODEC_TEXT_H

#include <inttypes.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "bcir_ecn_codec.h"

static void **ecn_pieces;
static size_t ecn_held, ecn_most;

/* Memory of just this size, which `ecn_clean` gives back. What stands in it at first, at both ends, is nothing that the
 * runtime could take for its own. */
static inline void *ecn_room(size_t size) {
  size_t some = size < 65536u ? size : 65536u;
  void *made = malloc(size ? size : 1u);
  if (ecn_held == ecn_most) {
    ecn_most = 2u * ecn_most + 64u;
    ecn_pieces = (void **)realloc(ecn_pieces, ecn_most * sizeof *ecn_pieces);
  }
  if (made == NULL || ecn_pieces == NULL) abort();
  ecn_pieces[ecn_held++] = made;
  memset(made, 0xA5, some);
  memset((unsigned char *)made + (size - some), 0xA5, some);
  return made;
}

static inline void ecn_clean(void) {
  while (ecn_held) free(ecn_pieces[--ecn_held]);
  free(ecn_pieces);
  ecn_pieces = NULL;
  ecn_most = 0;
}

/* --- reading ------------------------------------------------------------------------------------------------------ */

static inline size_t ecn_read_size(const char **at) {
  char *end;
  size_t got = strtoull(*at, &end, 10);
  *at = end + (*end == ' ' || *end == ':' || *end == ',');
  return got;
}

static inline uint8_t *ecn_read_octets(const char **at, size_t size) {
  uint8_t *made = (uint8_t *)ecn_room(size);
  size_t i;
  for (i = 0; i < size; i++, *at += 2) {
    char two[3] = {(*at)[0], (*at)[1], 0};
    made[i] = (uint8_t)strtoul(two, NULL, 16);
  }
  return made;
}

static inline void ecn_read_value(const char **at, bcir_ecn_value *v) {
  size_t i, parts;
  memset(v, 0, sizeof *v);
  v->form = (uint8_t)(*(*at)++ - 'a');
  if (v->form == BCIR_ECN_INTEGER || v->form == BCIR_ECN_BOOLEAN) {
    char *end;
    v->of.number = strtoll(*at, &end, 10);
    *at = end;
  } else if (v->form >= BCIR_ECN_BITS) {
    v->count = ecn_read_size(at);
  }
  if (v->form == BCIR_ECN_BITS) v->of.octets = ecn_read_octets(at, (v->count + 7u) / 8u);
  if (v->form == BCIR_ECN_OCTETS) v->of.octets = ecn_read_octets(at, v->count);
  if (v->form == BCIR_ECN_TEXT) {
    uint32_t *text = (uint32_t *)ecn_room(v->count * sizeof *text);
    for (i = 0; i < v->count; i++) text[i] = (uint32_t)ecn_read_size(at);
    v->of.text = text;
  }
  if (**at == ' ') ++*at;
  if (v->form < BCIR_ECN_LIST) return;
  parts = v->form == BCIR_ECN_CHOSEN ? 1u : v->count;
  if (parts) {
    bcir_ecn_value *made = (bcir_ecn_value *)ecn_room(parts * sizeof *made);
    for (i = 0; i < parts; i++) {
      ecn_read_value(at, &made[i]);
      if (i) made[i - 1u].next = &made[i];
    }
    made[parts - 1u].next = (const bcir_ecn_value *)(uintptr_t)8u; /* where nobody may look */
    v->of.first = made;
  }
}

/* --- showing ------------------------------------------------------------------------------------------------------ */

typedef struct ecn_text {
  char *of; /* `held` characters and a 0 */
  size_t held, size;
} ecn_text;

static inline void ecn_put(ecn_text *t, const char *format, ...) {
  for (;;) {
    size_t left = t->size - t->held;
    int got;
    va_list given;
    va_start(given, format);
    got = vsnprintf(t->of == NULL ? NULL : t->of + t->held, left, format, given);
    va_end(given);
    if (got < 0) abort();
    if ((size_t)got < left) {
      t->held += (size_t)got;
      return;
    }
    t->size = 2u * t->size + (size_t)got + 64u;
    t->of = (char *)realloc(t->of, t->size);
    if (t->of == NULL) abort();
  }
}

static inline void ecn_put_octets(ecn_text *t, const uint8_t *octets, size_t size) {
  size_t i;
  for (i = 0; i < size; i++) ecn_put(t, "%02x", octets[i]);
}

/* A value with its marks, by itself, or with nothing in the place of what is marked, which nobody has to give. */
enum { ECN_MARKED = 0, ECN_ALONE, ECN_NEEDED };
static inline void ecn_show_value(ecn_text *t, const bcir_ecn_value *v, int how) {
  size_t i, parts;
  const bcir_ecn_value *one;
  if (how == ECN_NEEDED && v->mark) {
    ecn_put(t, "a ");
    return;
  }
  ecn_put(t, "%c", 'a' + v->form);
  if (v->form == BCIR_ECN_INTEGER || v->form == BCIR_ECN_BOOLEAN) ecn_put(t, "%" PRId64, v->of.number);
  if (v->form >= BCIR_ECN_BITS) ecn_put(t, "%zu", v->count);
  if (v->form >= BCIR_ECN_BITS && v->form <= BCIR_ECN_TEXT) ecn_put(t, ":");
  if (v->form == BCIR_ECN_BITS) ecn_put_octets(t, v->of.octets, (v->count + 7u) / 8u);
  if (v->form == BCIR_ECN_OCTETS) ecn_put_octets(t, v->of.octets, v->count);
  if (v->form == BCIR_ECN_TEXT)
    for (i = 0; i < v->count; i++) ecn_put(t, "%" PRIu32 ",", v->of.text[i]);
  if (how == ECN_MARKED && v->mark)
    ecn_put(t, "%c", v->mark == BCIR_ECN_BY_DEFAULT ? '\'' : v->mark == BCIR_ECN_SET_BY_ENCODER ? '"' : '?');
  ecn_put(t, " ");
  if (v->form < BCIR_ECN_LIST) return;
  parts = v->form == BCIR_ECN_CHOSEN ? 1u : v->count;
  for (i = 0, one = v->of.first; i < parts; i++, one = one->next) ecn_show_value(t, one, how);
}

#endif /* ECN_CODEC_TEXT_H */

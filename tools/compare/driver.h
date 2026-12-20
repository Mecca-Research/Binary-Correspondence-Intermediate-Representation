/* IF-8: the half of every comparator's driver that is the same for all of them.
 *
 * A driver is one comparator on one dataset. `tools/compare/compare.py` emits the other half --
 * reading a value tape (bcir/compare/schema.py) into the comparator's own types, encoding,
 * decoding, folding every decoded field into a hash, and writing a decoded value back as a tape --
 * and this header runs it:
 *
 *   driver encode  TAPE OUT ROUNDS REPS   the tape's value encoded REPS times a round; OUT gets it
 *   driver decode  IN ROUNDS REPS         IN decoded and every field folded REPS times a round
 *   driver verify  IN TAPE                IN decoded once and written back as a tape
 *   driver process IN REPS                a whole process: read IN, decode and fold REPS times
 *
 * Each prints one JSON line: the octets an encoding took, each round's nanoseconds, and the fold,
 * which is the same for every comparator that decoded the same values (`schema.fold`). Every exit
 * is a verdict: a failure prints {"error": ...} and exits 1. */
#ifndef BCIR_COMPARE_DRIVER_H
#define BCIR_COMPARE_DRIVER_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef __cplusplus
extern "C" {
#endif

/* --- the tape: read ------------------------------------------------------------------------- */
typedef struct { const uint8_t *p; size_t n, pos; int bad; } dr_in;

static inline const uint8_t *dr_take(dr_in *r, size_t k) {
  if (r->bad || k > r->n - r->pos) { r->bad = 1; return NULL; }
  r->pos += k;
  return r->p + r->pos - k;
}
static inline uint64_t dr_le(dr_in *r, unsigned k) {
  const uint8_t *p = dr_take(r, k);
  uint64_t v = 0;
  unsigned i;
  if (!p) return 0;
  for (i = 0; i < k; i++) v |= (uint64_t)p[i] << (8 * i);
  return v;
}
static inline uint8_t dr_u8(dr_in *r) { return (uint8_t)dr_le(r, 1); }
static inline uint16_t dr_u16(dr_in *r) { return (uint16_t)dr_le(r, 2); }
static inline uint32_t dr_u32(dr_in *r) { return (uint32_t)dr_le(r, 4); }
static inline uint64_t dr_u64(dr_in *r) { return dr_le(r, 8); }
static inline int8_t dr_i8(dr_in *r) { return (int8_t)dr_u8(r); }
static inline int16_t dr_i16(dr_in *r) { return (int16_t)dr_u16(r); }
static inline int32_t dr_i32(dr_in *r) { return (int32_t)dr_u32(r); }
static inline int64_t dr_i64(dr_in *r) { return (int64_t)dr_u64(r); }
static inline uint8_t dr_bool(dr_in *r) {
  uint8_t v = dr_u8(r);
  if (v > 1) r->bad = 1;
  return v;
}
static inline float dr_f32(dr_in *r) {
  uint32_t b = dr_u32(r);
  float f;
  memcpy(&f, &b, 4);
  return f;
}
static inline double dr_f64(dr_in *r) {
  uint64_t b = dr_u64(r);
  double d;
  memcpy(&d, &b, 8);
  return d;
}
/* a string or a list of u8: its count, then a view of its octets in the tape */
static inline const uint8_t *dr_bytes(dr_in *r, size_t *n) {
  *n = dr_u32(r);
  return dr_take(r, *n);
}
static inline void *dr_alloc(size_t count, size_t size) {
  void *p = calloc(count ? count : 1, size);
  if (!p) { fputs("{\"error\": \"out of memory\"}\n", stdout); exit(1); }
  return p;
}

/* --- the tape: write ------------------------------------------------------------------------ */
typedef struct { uint8_t *p; size_t n, cap; } dr_out;

static inline void dr_put(dr_out *o, const void *src, size_t k) {
  if (k > o->cap - o->n) {
    size_t cap = o->cap ? o->cap : 4096;
    while (k > cap - o->n) cap *= 2;
    o->p = (uint8_t *)realloc(o->p, cap);
    if (!o->p) { fputs("{\"error\": \"out of memory\"}\n", stdout); exit(1); }
    o->cap = cap;
  }
  if (k) memcpy(o->p + o->n, src, k);
  o->n += k;
}
static inline void dr_put_le(dr_out *o, uint64_t v, unsigned k) {
  uint8_t b[8];
  unsigned i;
  for (i = 0; i < k; i++) b[i] = (uint8_t)(v >> (8 * i));
  dr_put(o, b, k);
}
static inline void dr_put_f32(dr_out *o, float f) {
  uint32_t b;
  memcpy(&b, &f, 4);
  dr_put_le(o, b, 4);
}
static inline void dr_put_f64(dr_out *o, double d) {
  uint64_t b;
  memcpy(&b, &d, 8);
  dr_put_le(o, b, 8);
}
static inline void dr_put_bytes(dr_out *o, const void *p, size_t n) {
  dr_put_le(o, (uint64_t)n, 4);
  dr_put(o, p, n);
}

/* --- the fold: every decoded field, in the tape's order (schema.fold) -------------------------- */
#define DR_FOLD_INIT 0xcbf29ce484222325ULL
static inline uint64_t dr_fold(uint64_t h, uint64_t v) { return (h ^ v) * 0x100000001b3ULL; }
static inline uint64_t dr_fold_f32(uint64_t h, float f) {
  uint32_t b;
  memcpy(&b, &f, 4);
  return dr_fold(h, b);
}
static inline uint64_t dr_fold_f64(uint64_t h, double d) {
  uint64_t b;
  memcpy(&b, &d, 8);
  return dr_fold(h, b);
}
static inline uint64_t dr_fold_bytes(uint64_t h, const void *src, size_t n) {
  const uint8_t *p = (const uint8_t *)src;
  size_t i = 0;
  h = dr_fold(h, (uint64_t)n);
  for (; i + 8 <= n; i += 8) {
    uint64_t w = 0;
    unsigned k;
    for (k = 0; k < 8; k++) w |= (uint64_t)p[i + k] << (8 * k);
    h = dr_fold(h, w);
  }
  if (i < n) {
    uint64_t w = 0;
    unsigned k;
    for (k = 0; i + k < n; k++) w |= (uint64_t)p[i + k] << (8 * k);
    h = dr_fold(h, w);
  }
  return h;
}

/* --- files and the clock -------------------------------------------------------------------- */
static inline uint64_t dr_now_ns(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (uint64_t)t.tv_sec * 1000000000ULL + (uint64_t)t.tv_nsec;
}
static inline uint8_t *dr_read_file(const char *path, size_t *n) {
  FILE *f = fopen(path, "rb");
  uint8_t *p;
  long size;
  if (!f) return NULL;
  if (fseek(f, 0, SEEK_END) != 0 || (size = ftell(f)) < 0 || fseek(f, 0, SEEK_SET) != 0) {
    fclose(f);
    return NULL;
  }
  /* 8-aligned and padded: Cap'n Proto reads words in place, simdjson reads past the end */
  p = (uint8_t *)aligned_alloc(64, ((size_t)size + 64 + 63) / 64 * 64);
  if (!p) { fclose(f); return NULL; }
  memset(p + size, 0, 64);
  if (size && fread(p, 1, (size_t)size, f) != (size_t)size) {
    fclose(f);
    free(p);
    return NULL;
  }
  fclose(f);
  *n = (size_t)size;
  return p;
}
static inline int dr_write_file(const char *path, const uint8_t *p, size_t n) {
  FILE *f = fopen(path, "wb");
  int ok;
  if (!f) return 0;
  ok = fwrite(p, 1, n, f) == n;
  return fclose(f) == 0 && ok;
}

/* --- what the emitted half provides ---------------------------------------------------------- */
typedef struct {
  const char *name;
  int (*build)(const uint8_t *tape, size_t n);                /* the tape's value, held natively */
  int (*encode)(uint8_t *out, size_t cap, size_t *len);       /* that value's encoding: 0 or a status */
  int (*decode)(const uint8_t *in, size_t n);                 /* an encoding decoded: 0 or a status */
  uint64_t (*consume)(void);                                  /* every decoded field, folded */
  void (*to_tape)(dr_out *tape);                              /* the decoded value as a tape */
  uint64_t (*select)(void); /* one field of every element folded (`schema.SELECT`), or NULL */
} dr_codec;

static int dr_fail(const char *what, long detail) {
  printf("{\"error\": \"%s\", \"detail\": %ld}\n", what, detail);
  return 1;
}

static inline int dr_main(int argc, char **argv, const dr_codec *c) {
  const char *mode = argc > 1 ? argv[1] : "";
  size_t n = 0;
  uint8_t *in;
  long rounds = 0, reps = 0, i, k;
  int st;
  if (!strcmp(mode, "encode") && argc == 6) {
    size_t cap, len = 0;
    uint8_t *out;
    rounds = atol(argv[4]);
    reps = atol(argv[5]);
    if (rounds < 1 || reps < 1) return dr_fail("rounds and reps are at least 1", 0);
    if (!(in = dr_read_file(argv[2], &n))) return dr_fail("cannot read the tape", 0);
    if ((st = c->build(in, n)) != 0) return dr_fail("the tape is no value of the schema", st);
    cap = 32 * n + (1u << 20);
    out = (uint8_t *)dr_alloc(cap, 1);
    printf("{\"codec\": \"%s\", \"ns\": [", c->name);
    for (i = 0; i < rounds; i++) {
      uint64_t t0 = dr_now_ns();
      for (k = 0; k < reps; k++)
        if ((st = c->encode(out, cap, &len)) != 0) { printf("]}\n"); return dr_fail("encode", st); }
      printf("%s%llu", i ? ", " : "", (unsigned long long)(dr_now_ns() - t0));
    }
    printf("], \"size\": %zu}\n", len);
    return dr_write_file(argv[3], out, len) ? 0 : dr_fail("cannot write the encoding", 0);
  }
  if (!strcmp(mode, "decode") && argc == 5) {
    volatile uint64_t sink = 0; /* each fold is used, so no compiler drops the consumption */
    rounds = atol(argv[3]);
    reps = atol(argv[4]);
    if (rounds < 1 || reps < 1) return dr_fail("rounds and reps are at least 1", 0);
    if (!(in = dr_read_file(argv[2], &n))) return dr_fail("cannot read the encoding", 0);
    printf("{\"codec\": \"%s\", \"ns\": [", c->name);
    for (i = 0; i < rounds; i++) {
      uint64_t t0 = dr_now_ns();
      for (k = 0; k < reps; k++) {
        if ((st = c->decode(in, n)) != 0) { printf("]}\n"); return dr_fail("decode", st); }
        sink ^= c->consume();
      }
      printf("%s%llu", i ? ", " : "", (unsigned long long)(dr_now_ns() - t0));
    }
    (void)sink;
    printf("], \"fold\": \"%016llx\"}\n", (unsigned long long)c->consume());
    return 0;
  }
  if (!strcmp(mode, "verify") && argc == 4) {
    dr_out tape = {NULL, 0, 0};
    if (!(in = dr_read_file(argv[2], &n))) return dr_fail("cannot read the encoding", 0);
    if ((st = c->decode(in, n)) != 0) return dr_fail("decode", st);
    c->to_tape(&tape);
    printf("{\"codec\": \"%s\", \"fold\": \"%016llx\"}\n", c->name, (unsigned long long)c->consume());
    return dr_write_file(argv[3], tape.p, tape.n) ? 0 : dr_fail("cannot write the tape", 0);
  }
  if (!strcmp(mode, "process") && argc == 4) {
    uint64_t h = 0;
    reps = atol(argv[3]);
    if (reps < 1) return dr_fail("reps are at least 1", 0);
    if (!(in = dr_read_file(argv[2], &n))) return dr_fail("cannot read the encoding", 0);
    for (k = 0; k < reps; k++) {
      if ((st = c->decode(in, n)) != 0) return dr_fail("decode", st);
      h = c->consume();
    }
    printf("{\"codec\": \"%s\", \"fold\": \"%016llx\"}\n", c->name, (unsigned long long)h);
    return 0;
  }
  if (!strcmp(mode, "select") && argc == 4) { /* IF-9: decode, then read the one field selected */
    uint64_t h = 0;
    if (!c->select) return dr_fail("this codec selects no field", 0);
    reps = atol(argv[3]);
    if (reps < 1) return dr_fail("reps are at least 1", 0);
    if (!(in = dr_read_file(argv[2], &n))) return dr_fail("cannot read the encoding", 0);
    for (k = 0; k < reps; k++) {
      if ((st = c->decode(in, n)) != 0) return dr_fail("decode", st);
      h = c->select();
    }
    printf("{\"codec\": \"%s\", \"fold\": \"%016llx\"}\n", c->name, (unsigned long long)h);
    return 0;
  }
  return dr_fail("usage: encode TAPE OUT ROUNDS REPS | decode IN ROUNDS REPS | verify IN TAPE | process IN REPS | select IN REPS", 0);
}

#ifdef __cplusplus
}
#endif
#endif

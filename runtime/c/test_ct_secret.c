/*===- test_ct_secret.c - IF-19: constant time on every in-tree secret path -===
 *
 * BCIR's own secret-dependent C paths are SHA-256 and SHA-512 over secret data, HMAC-SHA256
 * under a secret key, the Ed25519 public key and signature from a secret seed, and the
 * constant-time comparison bcir_sha256_equal. This harness checks them two ways:
 *
 *   test_ct_secret taint
 *     Runs every path with its secrets marked undefined through memcheck's client requests
 *     (VALGRIND_MAKE_MEM_UNDEFINED, the ctgrind method). Under `valgrind --error-exitcode=N`
 *     any branch on a secret, or any memory address computed from one, is a memcheck error;
 *     outputs that are public by design (a digest, a public key, a signature, a comparison's
 *     verdict) are declassified before use. Natively the requests are no-ops and the mode
 *     checks the paths still compute their known answers.
 *
 *   test_ct_secret dudect PATH N
 *     A dudect-style test (Reparaz, Balasch, Verbauwhede, "Dude, is my code constant time?",
 *     DATE 2017): N timed calls, each on an input of a fixed class or a random class chosen at
 *     random, and Welch's t statistic between the classes' timings, over all measurements and
 *     over measurements cropped at several percentiles. Prints `max_t=<|t|> n=<N>`; the caller
 *     judges it against dudect's threshold (|t| < 10).
 *
 *   test_ct_secret list
 *     The paths, one per line.
 *
 * No path here allocates; timings use CLOCK_MONOTONIC.
 *===----------------------------------------------------------------------===*/

#define _POSIX_C_SOURCE 200809L

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "bcir_ed25519.h"
#include "bcir_sha256.h"

#if defined(__has_include)
#if __has_include(<valgrind/memcheck.h>)
#include <valgrind/memcheck.h>
#define CT_SECRET(p, n) VALGRIND_MAKE_MEM_UNDEFINED((p), (n))
#define CT_PUBLIC(p, n) VALGRIND_MAKE_MEM_DEFINED((p), (n))
#define CT_VALGRIND 1
#endif
#endif
#ifndef CT_VALGRIND
#define CT_SECRET(p, n) ((void)(p), (void)(n))
#define CT_PUBLIC(p, n) ((void)(p), (void)(n))
#define CT_VALGRIND 0
#endif

/* --- a deterministic generator (xorshift64*) for inputs and class choices --- */
static uint64_t rng_state = UINT64_C(0x9e3779b97f4a7c15);

static uint64_t rng(void) {
  rng_state ^= rng_state >> 12;
  rng_state ^= rng_state << 25;
  rng_state ^= rng_state >> 27;
  return rng_state * UINT64_C(0x2545f4914f6cdd1d);
}

static void fill(uint8_t *p, size_t n) {
  for (size_t i = 0; i < n; ++i) p[i] = (uint8_t)(rng() >> 56);
}

/* --- the paths: each takes a 64-octet secret and a 64-octet public input --- */
typedef void (*path_fn)(const uint8_t secret[64], const uint8_t public_input[64], uint8_t out[64]);

static void path_sha256(const uint8_t s[64], const uint8_t p[64], uint8_t out[64]) {
  (void)p;
  bcir_sha256_digest(s, 64u, out);
}

static void path_sha512(const uint8_t s[64], const uint8_t p[64], uint8_t out[64]) {
  (void)p;
  bcir_sha512_digest(s, 64u, out);
}

static void path_hmac(const uint8_t s[64], const uint8_t p[64], uint8_t out[64]) {
  bcir_hmac_sha256(s, 32u, p, 64u, out);
}

static void path_hmac_long_key(const uint8_t s[64], const uint8_t p[64], uint8_t out[64]) {
  uint8_t key[96];
  memcpy(key, s, 64u);
  memcpy(key + 64, s, 32u);
  bcir_hmac_sha256(key, sizeof(key), p, 64u, out);
}

static void path_ed25519_public(const uint8_t s[64], const uint8_t p[64], uint8_t out[64]) {
  (void)p;
  bcir_ed25519_public_key(s, out);
}

static void path_ed25519_sign(const uint8_t s[64], const uint8_t p[64], uint8_t out[64]) {
  bcir_ed25519_sign(s, p, 64u, out);
}

static void path_equal(const uint8_t s[64], const uint8_t p[64], uint8_t out[64]) {
  /* The secret is compared against the public input; the verdict is public. */
  int same = bcir_sha256_equal(s, p, 32u);
  CT_PUBLIC(&same, sizeof(same));
  memset(out, 0, 64u);
  out[0] = (uint8_t)same;
}

static const struct {
  const char *name;
  path_fn fn;
  unsigned repeat; /* calls per timed measurement, so a fast path's time passes the clock's grain */
} PATHS[] = {
    {"sha256", path_sha256, 32u},
    {"sha512", path_sha512, 32u},
    {"hmac-sha256", path_hmac, 16u},
    {"hmac-sha256-long-key", path_hmac_long_key, 16u},
    {"ed25519-public", path_ed25519_public, 1u},
    {"ed25519-sign", path_ed25519_sign, 1u},
    {"equal", path_equal, 256u},
};
#define NPATHS (sizeof(PATHS) / sizeof(PATHS[0]))

static int find(const char *name) {
  for (unsigned i = 0; i < NPATHS; ++i)
    if (strcmp(PATHS[i].name, name) == 0) return (int)i;
  return -1;
}

/* --- taint --- */

static uint64_t checksum(const uint8_t *p, size_t n) {
  uint64_t h = UINT64_C(1469598103934665603);
  for (size_t i = 0; i < n; ++i) h = (h ^ p[i]) * UINT64_C(1099511628211);
  return h;
}

static int run_taint(void) {
  /* Known answers first, untainted: FIPS 180-4 "abc", RFC 4231 test case 2, RFC 8032 TEST 1. */
  static const uint8_t abc256[32] = {0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41, 0x40,
                                     0xde, 0x5d, 0xae, 0x22, 0x23, 0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17,
                                     0x7a, 0x9c, 0xb4, 0x10, 0xff, 0x61, 0xf2, 0x00, 0x15, 0xad};
  static const uint8_t jefe[32] = {0x5b, 0xdc, 0xc1, 0x46, 0xbf, 0x60, 0x75, 0x4e, 0x6a, 0x04, 0x24,
                                   0x26, 0x08, 0x95, 0x75, 0xc7, 0x5a, 0x00, 0x3f, 0x08, 0x9d, 0x27,
                                   0x39, 0x83, 0x9d, 0xec, 0x58, 0xb9, 0x64, 0xec, 0x38, 0x43};
  static const uint8_t sk1[32] = {0x9d, 0x61, 0xb1, 0x9d, 0xef, 0xfd, 0x5a, 0x60, 0xba, 0x84, 0x4a,
                                  0xf4, 0x92, 0xec, 0x2c, 0xc4, 0x44, 0x49, 0xc5, 0x69, 0x7b, 0x32,
                                  0x69, 0x19, 0x70, 0x3b, 0xac, 0x03, 0x1c, 0xae, 0x7f, 0x60};
  static const uint8_t pk1[32] = {0xd7, 0x5a, 0x98, 0x01, 0x82, 0xb1, 0x0a, 0xb7, 0xd5, 0x4b, 0xfe,
                                  0xd3, 0xc9, 0x64, 0x07, 0x3a, 0x0e, 0xe1, 0x72, 0xf3, 0xda, 0xa6,
                                  0x23, 0x25, 0xaf, 0x02, 0x1a, 0x68, 0xf7, 0x07, 0x51, 0x1a};
  uint8_t out[64], key[4] = {'J', 'e', 'f', 'e'};
  static const char what[] = "what do ya want for nothing?";
  bcir_sha256_digest((const uint8_t *)"abc", 3u, out);
  if (memcmp(out, abc256, 32u) != 0) return printf("taint=known-answer sha256\n"), 1;
  bcir_hmac_sha256(key, 4u, (const uint8_t *)what, sizeof(what) - 1u, out);
  if (memcmp(out, jefe, 32u) != 0) return printf("taint=known-answer hmac-sha256\n"), 1;
  bcir_ed25519_public_key(sk1, out);
  if (memcmp(out, pk1, 32u) != 0) return printf("taint=known-answer ed25519\n"), 1;

  /* Then every path with its secret undefined to memcheck; outputs declassified after. */
  uint64_t sum = 0;
  for (unsigned i = 0; i < NPATHS; ++i) {
    for (unsigned trial = 0; trial < 3u; ++trial) {
      uint8_t secret[64], public_input[64];
      fill(secret, sizeof(secret));
      fill(public_input, sizeof(public_input));
      if (trial == 2u) memcpy(public_input, secret, 32u); /* equal: the matching case too */
      memset(out, 0, sizeof(out));
      CT_SECRET(secret, sizeof(secret));
      PATHS[i].fn(secret, public_input, out);
      CT_PUBLIC(out, sizeof(out));
      CT_PUBLIC(secret, sizeof(secret));
      sum ^= checksum(out, sizeof(out));
    }
  }
  printf("taint=ok paths=%u valgrind_requests=%d sum=%016llx\n", (unsigned)NPATHS, CT_VALGRIND,
         (unsigned long long)sum);
  return 0;
}

/* --- dudect --- */

typedef struct {
  double n[2], mean[2], m2[2];
} welch;

static void welch_push(welch *w, int cls, double x) {
  w->n[cls] += 1.0;
  double delta = x - w->mean[cls];
  w->mean[cls] += delta / w->n[cls];
  w->m2[cls] += delta * (x - w->mean[cls]);
}

static double welch_t(const welch *w) {
  if (w->n[0] < 2.0 || w->n[1] < 2.0) return 0.0;
  double v0 = w->m2[0] / (w->n[0] - 1.0), v1 = w->m2[1] / (w->n[1] - 1.0);
  double den = sqrt(v0 / w->n[0] + v1 / w->n[1]);
  return den > 0.0 ? fabs(w->mean[0] - w->mean[1]) / den : 0.0;
}

static double now_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

static int cmp_double(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}

#define CROPS 6

static int run_dudect(const char *name, long count) {
  int index = find(name);
  if (index < 0 || count < 200 || count > 10000000L) {
    printf("dudect=usage\n");
    return 2;
  }
  double *times = malloc((size_t)count * sizeof(double));
  double *sorted = malloc((size_t)count * sizeof(double));
  unsigned char *classes = malloc((size_t)count);
  uint8_t (*inputs)[64] = malloc((size_t)count * 64u);
  if (!times || !sorted || !classes || !inputs) {
    printf("dudect=oom\n");
    return 2;
  }
  uint8_t fixed[64], public_input[64], out[64];
  fill(fixed, sizeof(fixed));
  fill(public_input, sizeof(public_input));
  if (strcmp(name, "equal") == 0) memcpy(public_input, fixed, 32u); /* fixed: equal, so compared fully */
  for (long i = 0; i < count; ++i) {
    classes[i] = (unsigned char)(rng() >> 63);
    if (classes[i] == 0) memcpy(inputs[i], fixed, 64u);
    else fill(inputs[i], 64u);
  }
  path_fn fn = PATHS[index].fn;
  unsigned repeat = PATHS[index].repeat;
  volatile uint8_t sink = 0;
  for (long i = 0; i < count; ++i) {
    double t0 = now_ns();
    for (unsigned r = 0; r < repeat; ++r) fn(inputs[i], public_input, out);
    double t1 = now_ns();
    sink ^= out[0];
    times[i] = t1 - t0;
  }
  (void)sink;
  /* Discard the first tenth (warm-up), then thresholds from the remaining distribution. */
  long start = count / 10;
  long kept = count - start;
  memcpy(sorted, times + start, (size_t)kept * sizeof(double));
  qsort(sorted, (size_t)kept, sizeof(double), cmp_double);
  static const double PCT[CROPS] = {1.0, 0.99, 0.95, 0.90, 0.75, 0.50};
  double limit[CROPS];
  welch w[CROPS];
  memset(w, 0, sizeof(w));
  for (int c = 0; c < CROPS; ++c) {
    long at = (long)(PCT[c] * (double)(kept - 1));
    limit[c] = sorted[at];
  }
  for (long i = start; i < count; ++i)
    for (int c = 0; c < CROPS; ++c)
      if (times[i] <= limit[c]) welch_push(&w[c], classes[i], times[i]);
  double max_t = 0.0;
  for (int c = 0; c < CROPS; ++c) {
    double t = welch_t(&w[c]);
    if (t > max_t) max_t = t;
  }
  printf("max_t=%.3f n=%ld path=%s\n", max_t, kept, name);
  free(times);
  free(sorted);
  free(classes);
  free(inputs);
  return 0;
}

int main(int argc, char **argv) {
  if (argc == 2 && strcmp(argv[1], "taint") == 0) return run_taint();
  if (argc == 2 && strcmp(argv[1], "list") == 0) {
    for (unsigned i = 0; i < NPATHS; ++i) printf("%s\n", PATHS[i].name);
    return 0;
  }
  if (argc == 4 && strcmp(argv[1], "dudect") == 0) return run_dudect(argv[2], strtol(argv[3], NULL, 10));
  fprintf(stderr, "usage: %s taint | list | dudect PATH N\n", argv[0]);
  return 2;
}

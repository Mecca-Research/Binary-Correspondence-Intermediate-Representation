/* The softmax cross-entropy kernel of the native trainer (bcir_decoder_train.c loss_task: FP64 libm exp per
 * logit, a second exp for logits past the kept buffer) against an AVX-512 version of the same math: max in FP32,
 * exp(x - max) in FP32 by a degree-6 polynomial on 2^f with vscalefps, row sums in FP64 (8 FP32 partials
 * widened per 16 lanes), the adjoint p - onehot divided by n. Same row partition on 4 threads.
 * Reports time per call and the error of the loss and of the adjoints against the FP64 kernel.
 *   gcc -O3 -march=x86-64-v4 -fno-math-errno -pthread loss_bench.c -lm -o loss_bench && ./loss_bench 4096 8192 4
 */
#define _GNU_SOURCE
#include <immintrin.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define LOSS_ONCE 4096
static size_t N, V;
static int NT;
static float *logits, *dl_ref, *dl_vec;
static uint32_t *tg;
static double *term_ref, *term_vec;

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

static void ref_rows(size_t i0, size_t i1) {
  size_t kept = V < LOSS_ONCE ? V : LOSS_ONCE;
  double *e = malloc(kept * sizeof(double));
  for (size_t i = i0; i < i1; i++) {
    const float *row = logits + i * V; float *d = dl_ref + i * V; float mx = row[0]; double sum = 0;
    size_t t = tg[i], j;
    for (j = 1; j < V; j++) if (row[j] > mx) mx = row[j];
    for (j = 0; j < kept; j++) { e[j] = exp((double)row[j] - mx); sum += e[j]; }
    for (; j < V; j++) sum += exp((double)row[j] - mx);
    term_ref[i] = log(sum) + (double)mx - row[t];
    for (j = 0; j < kept; j++) d[j] = (float)((e[j] / sum - (j == t ? 1.0 : 0.0)) / (double)N);
    for (; j < V; j++) d[j] = (float)((exp((double)row[j] - mx) / sum - (j == t ? 1.0 : 0.0)) / (double)N);
  }
  free(e);
}

/* exp(x) for x <= 0 in FP32: x = n ln2 + r, |r| <= ln2/2, exp(r) by a degree-6 Taylor/minimax form, 2^n by vscalefps */
static inline __m512 exp512(__m512 x) {
  const __m512 l2e = _mm512_set1_ps(1.44269504088896341f), ln2hi = _mm512_set1_ps(0.693359375f),
               ln2lo = _mm512_set1_ps(-2.12194440e-4f);
  x = _mm512_max_ps(x, _mm512_set1_ps(-87.0f));
  __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, l2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m512 r = _mm512_fnmadd_ps(n, ln2hi, x);
  r = _mm512_fnmadd_ps(n, ln2lo, r);
  __m512 p = _mm512_set1_ps(1.0f / 720), one = _mm512_set1_ps(1.0f);
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 120));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 24));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 6));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5f));
  p = _mm512_fmadd_ps(p, r, one);
  p = _mm512_fmadd_ps(p, r, one);
  return _mm512_scalef_ps(p, n);
}

static void vec_rows(size_t i0, size_t i1) {
  for (size_t i = i0; i < i1; i++) {
    const float *row = logits + i * V; float *d = dl_vec + i * V; size_t t = tg[i], j;
    __m512 m = _mm512_set1_ps(-INFINITY);
    for (j = 0; j + 16 <= V; j += 16) m = _mm512_max_ps(m, _mm512_loadu_ps(row + j));
    float mx = _mm512_reduce_max_ps(m);
    for (; j < V; j++) if (row[j] > mx) mx = row[j];
    __m512 vm = _mm512_set1_ps(mx);
    __m512d s0 = _mm512_setzero_pd(), s1 = _mm512_setzero_pd();
    for (j = 0; j + 16 <= V; j += 16) {
      __m512 e = exp512(_mm512_sub_ps(_mm512_loadu_ps(row + j), vm));
      _mm512_storeu_ps(d + j, e); /* keep e: no second exp */
      s0 = _mm512_add_pd(s0, _mm512_cvtps_pd(_mm512_castps512_ps256(e)));
      s1 = _mm512_add_pd(s1, _mm512_cvtps_pd(_mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(e), 1))));
    }
    double sum = _mm512_reduce_add_pd(_mm512_add_pd(s0, s1));
    for (; j < V; j++) { d[j] = expf(row[j] - mx); sum += d[j]; }
    term_vec[i] = log(sum) + (double)mx - row[t];
    __m512 sc = _mm512_set1_ps((float)(1.0 / (sum * (double)N)));
    for (j = 0; j + 16 <= V; j += 16) _mm512_storeu_ps(d + j, _mm512_mul_ps(_mm512_loadu_ps(d + j), sc));
    for (; j < V; j++) d[j] *= (float)(1.0 / (sum * (double)N));
    d[t] -= (float)(1.0 / (double)N);
  }
}

typedef struct { int k, id; } job;
static void *run(void *p) {
  job *j = p; size_t per = (N + NT - 1) / NT, a = j->id * per, b = a + per < N ? a + per : N;
  if (a < b) (j->k ? vec_rows : ref_rows)(a, b);
  return NULL;
}
static double call(int k) {
  pthread_t th[64]; job jb[64]; double t = now();
  for (int i = 0; i < NT; i++) { jb[i].k = k; jb[i].id = i; pthread_create(&th[i], 0, run, &jb[i]); }
  for (int i = 0; i < NT; i++) pthread_join(th[i], 0);
  return now() - t;
}

int main(int argc, char **argv) {
  N = argc > 1 ? atol(argv[1]) : 4096; V = argc > 2 ? atol(argv[2]) : 8192; NT = argc > 3 ? atoi(argv[3]) : 4;
  logits = aligned_alloc(64, N * V * 4); dl_ref = aligned_alloc(64, N * V * 4); dl_vec = aligned_alloc(64, N * V * 4);
  tg = malloc(N * 4); term_ref = malloc(N * 8); term_vec = malloc(N * 8);
  uint64_t s = 12345;
  for (size_t i = 0; i < N * V; i++) { s = s * 6364136223846793005ULL + 1442695040888963407ULL; logits[i] = (float)(((s >> 40) / 16777216.0) * 16.0 - 8.0); }
  for (size_t i = 0; i < N; i++) tg[i] = (uint32_t)((i * 2654435761u) % V);
  double tr[5], tv[5];
  for (int r = 0; r < 5; r++) { tr[r] = call(0); tv[r] = call(1); }
  double br = 1e9, bv = 1e9; for (int r = 1; r < 5; r++) { if (tr[r] < br) br = tr[r]; if (tv[r] < bv) bv = tv[r]; }
  double lr = 0, lv = 0, maxrel = 0, num = 0, den = 0;
  for (size_t i = 0; i < N; i++) { lr += term_ref[i]; lv += term_vec[i]; }
  for (size_t i = 0; i < N * V; i++) { double e = (double)dl_vec[i] - dl_ref[i]; num += e * e; den += (double)dl_ref[i] * dl_ref[i];
    double a = fabs((double)dl_ref[i]); if (a > 1e-12) { double r = fabs(e) / a; if (r > maxrel) maxrel = r; } }
  printf("{\"N\": %zu, \"V\": %zu, \"threads\": %d, \"fp64_libm_ms\": %.2f, \"avx512_ms\": %.2f, \"speedup\": %.1f, "
         "\"mean_loss_fp64\": %.12f, \"mean_loss_avx512\": %.12f, \"loss_rel_diff\": %.3e, \"adjoint_rel_l2\": %.3e, \"adjoint_max_rel\": %.3e}\n",
         N, V, NT, br * 1e3, bv * 1e3, br / bv, lr / N, lv / N, fabs(lv - lr) / lr, sqrt(num / den), maxrel);
  return 0;
}

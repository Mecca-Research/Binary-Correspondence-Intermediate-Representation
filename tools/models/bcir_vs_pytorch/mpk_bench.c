/* MPK filter forward (bcir_mixer_ext.c mpk_fwd_worker, ABI 8) as BCIR runs it -- FP64, scalar loops, built at
 * baseline x86-64 -- against the same FP64 math restructured for AVX-512: the slot projections U^T laid out
 * [dh][S] so the emission and read logits are 64 FMAs on two zmm of 8 slots, the mean update and the readout
 * vectorized over dh, the transition product over slots. Same tasks (B*H), same thread split.
 * Prints time per forward pass of one layer at the L1 shape and the readout's error against the reference.
 *   gcc -O3 -march=x86-64-v4 -U_FORTIFY_SOURCE -ffp-contract=off -fno-math-errno -pthread mpk_bench.c -lm -o mpk_bench
 */
#define _GNU_SOURCE
#undef _FORTIFY_SOURCE
#define _FORTIFY_SOURCE 0
#include <immintrin.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define S 16
#define DH 64
static size_t B = 8, T = 512, H = 4, D;
static float *q, *k, *v, *rpre, *trans, *u, *qn, *p0, *br, *y_ref, *y_vec;
static int NT = 4;
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static inline double softplus(double x) { return x > 30.0 ? x : log1p(exp(x)); }

/* ---- reference: the engine's loops (mpk_transition / mpk_step / mpk_read) ---- */
__attribute__((target("arch=x86-64"))) static void ref_task(size_t task) {
  size_t b = task / H, h = task % H; double sc = 1.0 / sqrt((double)DH);
  double A[S * S], M[S * DH], P[S], al[S], alp[S], pi[S], w[S], yv[DH];
  const float *th = trans + h * S * S, *uh = u + h * S * DH;
  for (size_t i = 0; i < S; ++i) { double mx = -INFINITY, z = 0; for (size_t j = 0; j < S; ++j) if (th[i*S+j] > mx) mx = th[i*S+j];
    for (size_t j = 0; j < S; ++j) { A[i*S+j] = exp(th[i*S+j] - mx); z += A[i*S+j]; } for (size_t j = 0; j < S; ++j) A[i*S+j] /= z; }
  double Q = softplus(qn[h]), P0 = softplus(p0[h]);
  for (size_t j = 0; j < S; ++j) { alp[j] = 1.0 / S; P[j] = P0; }
  memset(M, 0, sizeof M);
  for (size_t t = 0; t < T; ++t) {
    size_t row = b * T + t;
    const float *kt = k + row * D + h * DH, *vt = v + row * D + h * DH, *qt = q + row * D + h * DH;
    double R = softplus((double)rpre[row * H + h] + br[h]) + 1e-4, mx = -INFINITY, z = 0;
    for (size_t j = 0; j < S; ++j) { double s = 0; for (size_t i = 0; i < S; ++i) s += alp[i] * A[i*S+j]; pi[j] = s;
      double ph = 0; for (size_t c = 0; c < DH; ++c) ph += (double)kt[c] * uh[j*DH+c]; al[j] = ph * sc; if (al[j] > mx) mx = al[j]; }
    for (size_t j = 0; j < S; ++j) { al[j] = pi[j] * exp(al[j] - mx); z += al[j]; }
    for (size_t j = 0; j < S; ++j) al[j] /= z;
    for (size_t j = 0; j < S; ++j) { double Pb = P[j] + Q, num = al[j] * Pb, K = num / (num + R);
      for (size_t c = 0; c < DH; ++c) M[j*DH+c] += K * ((double)vt[c] - M[j*DH+c]); P[j] = (1 - K) * Pb; }
    memcpy(alp, al, sizeof al);
    mx = -INFINITY; z = 0;
    for (size_t j = 0; j < S; ++j) { double l = 0; for (size_t c = 0; c < DH; ++c) l += (double)qt[c] * uh[j*DH+c]; w[j] = l * sc; if (w[j] > mx) mx = w[j]; }
    for (size_t j = 0; j < S; ++j) { w[j] = exp(w[j] - mx); z += w[j]; }
    for (size_t j = 0; j < S; ++j) w[j] /= z;
    for (size_t c = 0; c < DH; ++c) yv[c] = 0;
    for (size_t j = 0; j < S; ++j) for (size_t c = 0; c < DH; ++c) yv[c] += w[j] * M[j*DH+c];
    for (size_t c = 0; c < DH; ++c) y_ref[row * D + h * DH + c] = (float)yv[c];
  }
}

/* ---- the same math on AVX-512 (FP64, 8 lanes) ---- */
__attribute__((target("avx512f,avx512dq"))) static void vec_task(size_t task) {
  size_t b = task / H, h = task % H; double sc = 1.0 / sqrt((double)DH);
  double A[S * S] __attribute__((aligned(64))), M[S * DH] __attribute__((aligned(64))), UT[DH * S] __attribute__((aligned(64)));
  double P[S] __attribute__((aligned(64))), alp[S] __attribute__((aligned(64))), tmp[S] __attribute__((aligned(64)));
  const float *th = trans + h * S * S, *uh = u + h * S * DH;
  for (size_t i = 0; i < S; ++i) { double mx = -INFINITY, z = 0; for (size_t j = 0; j < S; ++j) if (th[i*S+j] > mx) mx = th[i*S+j];
    for (size_t j = 0; j < S; ++j) { A[i*S+j] = exp(th[i*S+j] - mx); z += A[i*S+j]; } for (size_t j = 0; j < S; ++j) A[i*S+j] /= z; }
  for (size_t j = 0; j < S; ++j) for (size_t c = 0; c < DH; ++c) UT[c * S + j] = uh[j * DH + c];
  double Q = softplus(qn[h]), P0 = softplus(p0[h]);
  for (size_t j = 0; j < S; ++j) { alp[j] = 1.0 / S; P[j] = P0; }
  memset(M, 0, sizeof M);
  __m512d vsc = _mm512_set1_pd(sc);
  for (size_t t = 0; t < T; ++t) {
    size_t row = b * T + t;
    const float *kt = k + row * D + h * DH, *vt = v + row * D + h * DH, *qt = q + row * D + h * DH;
    double R = softplus((double)rpre[row * H + h] + br[h]) + 1e-4;
    /* pi = alp A ; phi = (k U^T) sc ; qlog = (q U^T) sc : slots in 2 x 8 lanes */
    __m512d pi0 = _mm512_setzero_pd(), pi1 = _mm512_setzero_pd();
    for (size_t i = 0; i < S; ++i) { __m512d a = _mm512_set1_pd(alp[i]);
      pi0 = _mm512_fmadd_pd(a, _mm512_load_pd(A + i * S), pi0); pi1 = _mm512_fmadd_pd(a, _mm512_load_pd(A + i * S + 8), pi1); }
    __m512d f0 = _mm512_setzero_pd(), f1 = _mm512_setzero_pd(), g0 = _mm512_setzero_pd(), g1 = _mm512_setzero_pd();
    for (size_t c = 0; c < DH; ++c) {
      __m512d kc = _mm512_set1_pd(kt[c]), qc = _mm512_set1_pd(qt[c]), u0 = _mm512_load_pd(UT + c * S), u1 = _mm512_load_pd(UT + c * S + 8);
      f0 = _mm512_fmadd_pd(kc, u0, f0); f1 = _mm512_fmadd_pd(kc, u1, f1); g0 = _mm512_fmadd_pd(qc, u0, g0); g1 = _mm512_fmadd_pd(qc, u1, g1);
    }
    f0 = _mm512_mul_pd(f0, vsc); f1 = _mm512_mul_pd(f1, vsc); g0 = _mm512_mul_pd(g0, vsc); g1 = _mm512_mul_pd(g1, vsc);
    double fa[S] __attribute__((aligned(64))), ga[S] __attribute__((aligned(64))), pa[S] __attribute__((aligned(64)));
    _mm512_store_pd(fa, f0); _mm512_store_pd(fa + 8, f1); _mm512_store_pd(ga, g0); _mm512_store_pd(ga + 8, g1);
    _mm512_store_pd(pa, pi0); _mm512_store_pd(pa + 8, pi1);
    double mx = _mm512_reduce_max_pd(_mm512_max_pd(f0, f1)), z = 0;
    for (size_t j = 0; j < S; ++j) { tmp[j] = pa[j] * exp(fa[j] - mx); z += tmp[j]; }
    for (size_t j = 0; j < S; ++j) alp[j] = tmp[j] / z;
    for (size_t j = 0; j < S; ++j) { double Pb = P[j] + Q, num = alp[j] * Pb, K = num / (num + R); P[j] = (1 - K) * Pb;
      __m512d vK = _mm512_set1_pd(K);
      for (size_t c = 0; c < DH; c += 8) { __m512d m = _mm512_load_pd(M + j * DH + c), vv = _mm512_cvtps_pd(_mm256_loadu_ps(vt + c));
        _mm512_store_pd(M + j * DH + c, _mm512_add_pd(m, _mm512_mul_pd(vK, _mm512_sub_pd(vv, m)))); } }
    mx = _mm512_reduce_max_pd(_mm512_max_pd(g0, g1)); z = 0;
    for (size_t j = 0; j < S; ++j) { tmp[j] = exp(ga[j] - mx); z += tmp[j]; }
    __m512d y[8]; for (int r = 0; r < 8; ++r) y[r] = _mm512_setzero_pd();
    for (size_t j = 0; j < S; ++j) { __m512d wj = _mm512_set1_pd(tmp[j] / z);
      for (int r = 0; r < 8; ++r) y[r] = _mm512_add_pd(y[r], _mm512_mul_pd(wj, _mm512_load_pd(M + j * DH + 8 * r))); }
    for (int r = 0; r < 8; ++r) _mm256_storeu_ps(y_vec + row * D + h * DH + 8 * r, _mm512_cvtpd_ps(y[r]));
  }
}

typedef struct { int kind, id; } job;
static void *run(void *p) { job *j = p; for (size_t t = j->id; t < B * H; t += NT) (j->kind ? vec_task : ref_task)(t); return NULL; }
static double call(int kind) { pthread_t th[64]; job jb[64]; double t = now();
  for (int i = 0; i < NT; i++) { jb[i].kind = kind; jb[i].id = i; pthread_create(&th[i], 0, run, &jb[i]); }
  for (int i = 0; i < NT; i++) pthread_join(th[i], 0); return now() - t; }
static float rnd(uint64_t *s) { *s = *s * 6364136223846793005ULL + 1442695040888963407ULL; return (float)(((*s >> 40) / 16777216.0) * 2.0 - 1.0); }

int main(int argc, char **argv) {
  if (argc > 1) NT = atoi(argv[1]);
  D = H * DH; size_t N = B * T; uint64_t s = 7;
  q = malloc(N * D * 4); k = malloc(N * D * 4); v = malloc(N * D * 4); rpre = malloc(N * H * 4);
  trans = malloc(H * S * S * 4); u = malloc(H * S * DH * 4); qn = malloc(H * 4); p0 = malloc(H * 4); br = malloc(H * 4);
  y_ref = malloc(N * D * 4); y_vec = malloc(N * D * 4);
  for (size_t i = 0; i < N * D; i++) { q[i] = rnd(&s); k[i] = rnd(&s); v[i] = rnd(&s); }
  for (size_t i = 0; i < N * H; i++) rpre[i] = rnd(&s);
  for (size_t i = 0; i < H * S * S; i++) trans[i] = rnd(&s);
  for (size_t i = 0; i < H * S * DH; i++) u[i] = 0.3f * rnd(&s);
  for (size_t i = 0; i < H; i++) { qn[i] = -4.0f; p0[i] = 0.5413f; br[i] = 0.0f; }
  double tr = 1e9, tv = 1e9;
  for (int r = 0; r < 5; r++) { double a = call(0), b2 = call(1); if (r) { if (a < tr) tr = a; if (b2 < tv) tv = b2; } }
  double num = 0, den = 0, mxe = 0;
  for (size_t i = 0; i < N * D; i++) { double e = (double)y_vec[i] - y_ref[i]; num += e * e; den += (double)y_ref[i] * y_ref[i]; if (fabs(e) > mxe) mxe = fabs(e); }
  double flop = (double)N * H * (2.0 * S * DH * 2 + 2.0 * S * S + 3.0 * S * DH + 2.0 * S * DH + 8.0 * S);
  printf("{\"tasks\": %zu, \"T\": %zu, \"threads\": %d, \"ref_scalar_ms\": %.2f, \"avx512_ms\": %.2f, \"speedup\": %.1f, "
         "\"ref_gflops\": %.2f, \"avx512_gflops\": %.2f, \"y_rel_l2\": %.3e, \"y_max_abs\": %.3e}\n",
         B * H, T, NT, tr * 1e3, tv * 1e3, tr / tv, flop / tr / 1e9, flop / tv / 1e9, sqrt(num / den), mxe);
  return 0;
}

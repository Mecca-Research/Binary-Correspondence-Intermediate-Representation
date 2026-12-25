/* HAM ISA bench: one kernel table per ISA level. Each kern_<isa>.c includes kern_tmpl.h. */
#ifndef HAM_KERN_H
#define HAM_KERN_H
#include <stddef.h>
typedef struct {
  const char *name; int w;            /* vector width in floats (1 = scalar) */
  double (*read)(const float *a, size_t n);
  void   (*write)(float *a, size_t n, float v);
  void   (*copy)(float *d, const float *s, size_t n);
  void   (*triad)(float *a, const float *b, const float *c, size_t n, float s);
  double (*dot)(const float *a, const float *b, size_t n);
  void   (*ntwrite)(float *a, size_t n, float v);
  void   (*ntcopy)(float *d, const float *s, size_t n);
  double (*gather)(const float *a, const int *idx, size_t m);
  double (*stride)(const float *a, size_t nbytes, size_t stride_bytes);
  double (*pfread)(const float *a, size_t n, size_t dist_floats, int hint); /* hint 0=t0 1=nta */
  double (*blockpf)(const float *a, const int *blocks, size_t nblocks, size_t block_floats, int pf);
  double (*fmapeak)(size_t iters); int nacc;  /* flops = iters*nacc*w*2 */
  void   (*gemm)(const float *A, const float *B, float *C, int K); int mr, nr;
  double (*tailsum)(const float *a, size_t n);      /* vector loop + ISA's best tail */
  double (*tailsum_rem)(const float *a, size_t n);  /* vector loop + scalar remainder */
  double (*chunkread)(const float *a, size_t nchunks, size_t chunk, size_t stride); /* floats */
} kern_t;
double read_scalar(const float*,size_t), read_sse42(const float*,size_t), read_avx2(const float*,size_t),
  read_avx512y(const float*,size_t), read_avx512z(const float*,size_t);
extern const kern_t KERN_scalar, KERN_sse42, KERN_avx2, KERN_avx512y, KERN_avx512z;
#endif

/* x86-64 baseline (v1): SSE2 scalar ops, no FMA, no vectorization */
#define SUFFIX scalar
#define ISA_NAME "scalar"
#define VT float
#define W 1
#define VLD(p) (*(const float*)(p))
#define VST(p,v) (*(p)=(v))
#include <immintrin.h>
static inline void vstream_s(float *p, float v){ int b; __builtin_memcpy(&b,&v,4); _mm_stream_si32((int*)p,b); }
#define VSTREAM(p,v) vstream_s((p),(v))
#define VADD(a,b) ((a)+(b))
#define VMUL(a,b) ((a)*(b))
#define VFMA(a,b,c) ((a)*(b)+(c))
#define VSET1(x) (x)
#define VZERO() 0.0f
#define VHSUM(v) (v)
#define VGATHER(a,ip) ((a)[*(ip)])
#define NO_MASK_TAIL
#define GEMM_MR 4
#define GEMM_NV 3
#define NACC 8
#include <immintrin.h>
#include "kern_tmpl.h"

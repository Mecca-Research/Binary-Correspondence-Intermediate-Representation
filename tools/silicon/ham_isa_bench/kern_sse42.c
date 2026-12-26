/* x86-64-v2 (SSE4.2, 128-bit, no FMA) */
#define SUFFIX sse42
#define ISA_NAME "sse42"
#include <immintrin.h>
#define VT __m128
#define W 4
#define VLD(p) _mm_loadu_ps(p)
#define VST(p,v) _mm_storeu_ps((p),(v))
#define VSTREAM(p,v) _mm_stream_ps((p),(v))
#define VADD _mm_add_ps
#define VMUL _mm_mul_ps
#define VFMA(a,b,c) _mm_add_ps(_mm_mul_ps((a),(b)),(c))
#define VSET1 _mm_set1_ps
#define VZERO _mm_setzero_ps
static inline float hsum128(__m128 v){ __m128 s=_mm_hadd_ps(v,v); s=_mm_hadd_ps(s,s); return _mm_cvtss_f32(s); }
#define VHSUM hsum128
#define VGATHER(a,ip) _mm_set_ps((a)[(ip)[3]],(a)[(ip)[2]],(a)[(ip)[1]],(a)[(ip)[0]])
#define NO_MASK_TAIL
#define GEMM_MR 6
#define GEMM_NV 2
#define NACC 12
#include "kern_tmpl.h"

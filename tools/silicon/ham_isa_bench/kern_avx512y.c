/* AVX-512VL at 256-bit (EVEX ymm: 32 registers, masks, no 512-bit ops) */
#define SUFFIX avx512y
#define ISA_NAME "avx512y"
#include <immintrin.h>
#define VT __m256
#define W 8
#define VLD(p) _mm256_loadu_ps(p)
#define VST(p,v) _mm256_storeu_ps((p),(v))
#define VSTREAM(p,v) _mm256_stream_ps((p),(v))
#define VADD _mm256_add_ps
#define VMUL _mm256_mul_ps
#define VFMA(a,b,c) _mm256_fmadd_ps((a),(b),(c))
#define VSET1 _mm256_set1_ps
#define VZERO _mm256_setzero_ps
static inline float hsum256(__m256 v){ __m128 s=_mm_add_ps(_mm256_castps256_ps128(v),_mm256_extractf128_ps(v,1));
  s=_mm_hadd_ps(s,s); s=_mm_hadd_ps(s,s); return _mm_cvtss_f32(s); }
#define VHSUM hsum256
#define VGATHER(a,ip) _mm256_mmask_i32gather_ps(_mm256_setzero_ps(),(__mmask8)0xff,_mm256_loadu_si256((const __m256i*)(ip)),(a),4)
#define TAIL_LOAD(p,r) _mm256_maskz_loadu_ps((__mmask8)((1u<<(r))-1u),(p))
#define GEMM_MR 8
#define GEMM_NV 3
#define NACC 16
#include "kern_tmpl.h"

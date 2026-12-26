/* AVX-512 at 512-bit (zmm, 32 registers, masks) */
#define SUFFIX avx512z
#define ISA_NAME "avx512z"
#include <immintrin.h>
#define VT __m512
#define W 16
#define VLD(p) _mm512_loadu_ps(p)
#define VST(p,v) _mm512_storeu_ps((p),(v))
#define VSTREAM(p,v) _mm512_stream_ps((p),(v))
#define VADD _mm512_add_ps
#define VMUL _mm512_mul_ps
#define VFMA(a,b,c) _mm512_fmadd_ps((a),(b),(c))
#define VSET1 _mm512_set1_ps
#define VZERO _mm512_setzero_ps
#define VHSUM _mm512_reduce_add_ps
#define VGATHER(a,ip) _mm512_i32gather_ps(_mm512_loadu_si512((const void*)(ip)),(a),4)
#define TAIL_LOAD(p,r) _mm512_maskz_loadu_ps((__mmask16)((1u<<(r))-1u),(p))
#define GEMM_MR 8
#define GEMM_NV 3
#define NACC 16
#include "kern_tmpl.h"

/* Generic kernels. Requires: VT W VLD VST VSTREAM VADD VMUL VFMA VSET1 VZERO VHSUM VGATHER
   TAIL_LOAD(p,r) (vector with first r lanes, rest 0) or NO_MASK_TAIL, GEMM_MR GEMM_NV NACC, SUFFIX */
#include <string.h>
#include <immintrin.h>
#include "kern.h"
#define CAT_(a,b) a##_##b
#define CAT(a,b) CAT_(a,b)
#define K(x) CAT(x,SUFFIX)
#define STEP (8*W>64?8*W:64)
#define PF(p,h) do{ if(h) _mm_prefetch((const char*)(p),_MM_HINT_NTA); else _mm_prefetch((const char*)(p),_MM_HINT_T0);}while(0)

/* 64 floats (4 lines) per step, 8 accumulators */
double K(read)(const float *a, size_t n){
  VT acc[8]; for(int j=0;j<8;j++) acc[j]=VZERO();
  for(size_t i=0;i<n;i+=STEP){
    _Pragma("GCC unroll 128") for(int j=0;j<STEP;j+=W) acc[(j/W)&7]=VADD(acc[(j/W)&7],VLD(a+i+j));
  }
  VT s=VZERO(); for(int j=0;j<8;j++) s=VADD(s,acc[j]); return VHSUM(s);
}
static void K(write)(float *a, size_t n, float v){
  VT x=VSET1(v);
  for(size_t i=0;i<n;i+=STEP){ _Pragma("GCC unroll 128") for(int j=0;j<STEP;j+=W) VST(a+i+j,x); }
}
static void K(copy)(float *d, const float *s, size_t n){
  for(size_t i=0;i<n;i+=STEP){ _Pragma("GCC unroll 128") for(int j=0;j<STEP;j+=W) VST(d+i+j,VLD(s+i+j)); }
}
static void K(triad)(float *a, const float *b, const float *c, size_t n, float sc){
  VT x=VSET1(sc);
  for(size_t i=0;i<n;i+=STEP){ _Pragma("GCC unroll 128") for(int j=0;j<STEP;j+=W) VST(a+i+j,VFMA(x,VLD(c+i+j),VLD(b+i+j))); }
}
static double K(dot)(const float *a, const float *b, size_t n){
  VT acc[8]; for(int j=0;j<8;j++) acc[j]=VZERO();
  for(size_t i=0;i<n;i+=STEP){
    _Pragma("GCC unroll 128") for(int j=0;j<STEP;j+=W) acc[(j/W)&7]=VFMA(VLD(a+i+j),VLD(b+i+j),acc[(j/W)&7]);
  }
  VT s=VZERO(); for(int j=0;j<8;j++) s=VADD(s,acc[j]); return VHSUM(s);
}
static void K(ntwrite)(float *a, size_t n, float v){
  VT x=VSET1(v);
  for(size_t i=0;i<n;i+=STEP){ _Pragma("GCC unroll 128") for(int j=0;j<STEP;j+=W) VSTREAM(a+i+j,x); }
  _mm_sfence();
}
static void K(ntcopy)(float *d, const float *s, size_t n){
  for(size_t i=0;i<n;i+=STEP){ _Pragma("GCC unroll 128") for(int j=0;j<STEP;j+=W) VSTREAM(d+i+j,VLD(s+i+j)); }
  _mm_sfence();
}
static double K(gather)(const float *a, const int *idx, size_t m){
  VT acc[4]; for(int j=0;j<4;j++) acc[j]=VZERO();
  for(size_t i=0;i<m;i+=4*W){
    _Pragma("GCC unroll 4") for(int j=0;j<4;j++) acc[j]=VADD(acc[j],VGATHER(a,idx+i+j*W));
  }
  VT s=VADD(VADD(acc[0],acc[1]),VADD(acc[2],acc[3])); return VHSUM(s);
}
/* one vector load every stride_bytes (4 independent accumulators) */
static double K(stride)(const float *a, size_t nbytes, size_t st){
  VT acc[8]; for(int j=0;j<8;j++) acc[j]=VZERO();
  const char *p=(const char*)a; size_t off=0;
  for(; off+8*st<=nbytes; off+=8*st){
    _Pragma("GCC unroll 8") for(int j=0;j<8;j++) acc[j]=VADD(acc[j],VLD((const float*)(p+off+j*st)));
  }
  VT s=VZERO(); for(int j=0;j<8;j++) s=VADD(s,acc[j]); return VHSUM(s);
}
/* streaming read with one software prefetch per line, dist floats ahead (0 = none) */
static double K(pfread)(const float *a, size_t n, size_t dist, int hint){
  VT acc[8]; for(int j=0;j<8;j++) acc[j]=VZERO();
  if(dist==0) return K(read)(a,n);
  for(size_t i=0;i<n;i+=STEP){
    _Pragma("GCC unroll 8") for(int l=0;l<STEP;l+=16) PF(a+i+dist+l,hint);
    _Pragma("GCC unroll 128") for(int j=0;j<STEP;j+=W) acc[(j/W)&7]=VADD(acc[(j/W)&7],VLD(a+i+j));
  }
  VT s=VZERO(); for(int j=0;j<8;j++) s=VADD(s,acc[j]); return VHSUM(s);
}
/* blocks visited in a random order; pf=1 prefetches the next block line by line */
static double K(blockpf)(const float *a, const int *blk, size_t nb, size_t bf, int pf){
  VT acc[8]; for(int j=0;j<8;j++) acc[j]=VZERO();
  for(size_t b=0;b<nb;b++){
    const float *p=a+(size_t)blk[b]*bf;
    const float *q=a+(size_t)blk[b+1<nb?b+1:b]*bf;
    for(size_t i=0;i<bf;i+=STEP){
      if(pf){ _Pragma("GCC unroll 8") for(int l=0;l<STEP;l+=16) PF(q+i+l,0); }
      _Pragma("GCC unroll 128") for(int j=0;j<STEP;j+=W) acc[(j/W)&7]=VADD(acc[(j/W)&7],VLD(p+i+j));
    }
  }
  VT s=VZERO(); for(int j=0;j<8;j++) s=VADD(s,acc[j]); return VHSUM(s);
}
/* KV-style read: chunk floats contiguous, then jump to the next chunk start stride floats on */
static double K(chunkread)(const float *a, size_t nchunks, size_t chunk, size_t stride){
  VT acc[8]; for(int j=0;j<8;j++) acc[j]=VZERO();
  size_t nl=nchunks*(chunk/16);  /* total lines; multiple of 8 */
  const float *cb=a; size_t i=0;      /* chunk base and offset within it, advanced without division */
  for(size_t L=0;L<nl;L+=8){
    _Pragma("GCC unroll 8") for(int l=0;l<8;l++){ const float *p=cb+i;
      _Pragma("GCC unroll 16") for(int j=0;j<16;j+=W) acc[l]=VADD(acc[l],VLD(p+j));
      i+=16; int wrap=(i==chunk); cb+=wrap?stride:0; i=wrap?0:i; }
  }
  VT s=VZERO(); for(int j=0;j<8;j++) s=VADD(s,acc[j]); return VHSUM(s);
}
static double K(fmapeak)(size_t iters){
  VT acc[NACC]; VT m=VSET1(0.9999999f), c=VSET1(1e-7f);
  for(int j=0;j<NACC;j++) acc[j]=VSET1(0.001f*(float)(j+1));
  for(size_t i=0;i<iters;i++){
    _Pragma("GCC unroll 32") for(int j=0;j<NACC;j++) acc[j]=VFMA(acc[j],m,c);
  }
  VT s=VZERO(); for(int j=0;j<NACC;j++) s=VADD(s,acc[j]); return VHSUM(s);
}
/* C[MR x NV*W] += A(K x MR packed) * B(K x NV*W packed) */
static void K(gemm)(const float *A, const float *B, float *C, int Kd){
  VT acc[GEMM_MR][GEMM_NV];
  _Pragma("GCC unroll 16") for(int r=0;r<GEMM_MR;r++) _Pragma("GCC unroll 8") for(int v=0;v<GEMM_NV;v++) acc[r][v]=VZERO();
  for(int k=0;k<Kd;k++){
    VT b[GEMM_NV];
    _Pragma("GCC unroll 8") for(int v=0;v<GEMM_NV;v++) b[v]=VLD(B+(size_t)k*GEMM_NV*W+v*W);
    _Pragma("GCC unroll 16") for(int r=0;r<GEMM_MR;r++){ VT x=VSET1(A[(size_t)k*GEMM_MR+r]);
      _Pragma("GCC unroll 8") for(int v=0;v<GEMM_NV;v++) acc[r][v]=VFMA(x,b[v],acc[r][v]); }
  }
  _Pragma("GCC unroll 16") for(int r=0;r<GEMM_MR;r++) _Pragma("GCC unroll 8") for(int v=0;v<GEMM_NV;v++){
    float *cp=C+(size_t)r*GEMM_NV*W+v*W; VST(cp,VADD(VLD(cp),acc[r][v])); }
}
static double K(tailsum_rem)(const float *a, size_t n){
  VT s=VZERO(); size_t i=0; for(;i+W<=n;i+=W) s=VADD(s,VLD(a+i));
  float t=VHSUM(s); for(;i<n;i++) t+=a[i]; return t;
}
#ifdef NO_MASK_TAIL
#define TAILSUM_FN K(tailsum_rem)
#else
static double K(tailsum)(const float *a, size_t n){
  VT s=VZERO(); size_t i=0; for(;i+W<=n;i+=W) s=VADD(s,VLD(a+i));
  if(i<n) s=VADD(s,TAIL_LOAD(a+i,(int)(n-i)));
  return VHSUM(s);
}
#define TAILSUM_FN K(tailsum)
#endif
const kern_t CAT(KERN,SUFFIX) = { ISA_NAME, W, K(read), K(write), K(copy), K(triad), K(dot), K(ntwrite), K(ntcopy),
  K(gather), K(stride), K(pfread), K(blockpf), K(fmapeak), NACC, K(gemm), GEMM_MR, GEMM_NV*W, TAILSUM_FN, K(tailsum_rem), K(chunkread) };

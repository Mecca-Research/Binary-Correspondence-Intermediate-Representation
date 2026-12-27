/* Ceiling probe for the BCIR vs PyTorch comparison: AMX BF16 (TDPBF16PS on resident tiles),
 * AVX-512 FP32 FMA, AVX-512 FP64 FMA and scalar FP64 FMA peaks, at 1..N threads. */
#define _GNU_SOURCE
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>
#define ARCH_REQ_XCOMP_PERM 0x1023
#define XFEATURE_XTILEDATA 18
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
typedef struct { uint8_t palette, start; uint8_t r0[14]; uint16_t colsb[16]; uint8_t rows[16]; } cfg_t;
static long ITERS = 20000000L;
static int KIND;
static double res[64];
__attribute__((target("amx-tile,amx-bf16"))) static double amx_run(void){
  cfg_t c; memset(&c,0,sizeof c); c.palette=1;
  for(int i=0;i<8;i++){c.rows[i]=16;c.colsb[i]=64;}
  _tile_loadconfig(&c);
  static __thread uint16_t buf[16*32] __attribute__((aligned(64)));
  for(int i=0;i<512;i++) buf[i]=0x3f80;
  _tile_loadd(4,buf,64);_tile_loadd(5,buf,64);_tile_loadd(6,buf,64);_tile_loadd(7,buf,64);
  _tile_zero(0);_tile_zero(1);_tile_zero(2);_tile_zero(3);
  double t=now();
  for(long i=0;i<ITERS/16;i++){ _tile_dpbf16ps(0,4,6);_tile_dpbf16ps(1,4,7);_tile_dpbf16ps(2,5,6);_tile_dpbf16ps(3,5,7);}
  t=now()-t; _tile_release();
  return (double)(ITERS/16)*4*16*16*32*2/t; /* 16x16 out, K=32 bf16 pairs, 2 FLOP */
}
__attribute__((target("avx512f"))) static double f32_run(void){
  __m512 a[12]; __m512 b=_mm512_set1_ps(1.0000001f), c=_mm512_set1_ps(1e-7f);
  for(int i=0;i<12;i++) a[i]=_mm512_set1_ps((float)i);
  double t=now();
  for(long i=0;i<ITERS/4;i++){
#pragma GCC unroll 12
    for(int j=0;j<12;j++) a[j]=_mm512_fmadd_ps(a[j],b,c);
  }
  t=now()-t; float s=0; for(int j=0;j<12;j++) s+=_mm512_reduce_add_ps(a[j]); if(s==1.2345f) puts("");
  return (double)(ITERS/4)*12*16*2/t;
}
__attribute__((target("avx512f"))) static double f64_run(void){
  __m512d a[12]; __m512d b=_mm512_set1_pd(1.0000001), c=_mm512_set1_pd(1e-7);
  for(int i=0;i<12;i++) a[i]=_mm512_set1_pd((double)i);
  double t=now();
  for(long i=0;i<ITERS/4;i++){
#pragma GCC unroll 12
    for(int j=0;j<12;j++) a[j]=_mm512_fmadd_pd(a[j],b,c);
  }
  t=now()-t; double s=0; for(int j=0;j<12;j++) s+=_mm512_reduce_add_pd(a[j]); if(s==1.2345) puts("");
  return (double)(ITERS/4)*12*8*2/t;
}
__attribute__((target("fma"))) static double s64_run(void){
  __m128d a[12]; __m128d b=_mm_set_sd(1.0000001), c=_mm_set_sd(1e-7);
  for(int i=0;i<12;i++) a[i]=_mm_set_sd((double)i);
  double t=now();
  for(long i=0;i<ITERS/4;i++){
#pragma GCC unroll 12
    for(int j=0;j<12;j++) a[j]=_mm_fmadd_sd(a[j],b,c);
  }
  t=now()-t; double s=0; for(int j=0;j<12;j++) s+=_mm_cvtsd_f64(a[j]); if(s==1.2345) puts("");
  return (double)(ITERS/4)*12*2/t;
}
static void *worker(void *p){ long id=(long)p; cpu_set_t s; CPU_ZERO(&s); CPU_SET(id,&s); sched_setaffinity(0,sizeof s,&s);
  res[id]= KIND==0?amx_run():KIND==1?f32_run():KIND==2?f64_run():s64_run(); return NULL;}
int main(int argc,char**argv){
  if(syscall(SYS_arch_prctl,ARCH_REQ_XCOMP_PERM,XFEATURE_XTILEDATA)){perror("amx perm");}
  int maxt=(int)sysconf(_SC_NPROCESSORS_ONLN); const char*names[]={"amx_bf16","avx512_fp32","avx512_fp64","scalar_fp64"};
  printf("kind,threads,rep,gflops_total,gflops_per_thread\n");
  for(KIND=0;KIND<4;KIND++){ ITERS = KIND==0? 40000000L: 200000000L;
    for(int nt=1;nt<=maxt;nt*=2){ for(int rep=0;rep<3;rep++){ pthread_t th[64];
      for(long i=0;i<nt;i++) pthread_create(&th[i],0,worker,(void*)i);
      double s=0; for(int i=0;i<nt;i++){pthread_join(th[i],0); s+=res[i];}
      printf("%s,%d,%d,%.1f,%.1f\n",names[KIND],nt,rep,s/1e9,s/1e9/nt); fflush(stdout);} } }
  return 0; }

#define _GNU_SOURCE
#include <immintrin.h>
#include <stdio.h>
#include <time.h>
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
__attribute__((target("avx512f"))) int main(void){ __m512 a[12],b=_mm512_set1_ps(1.0000001f),c=_mm512_set1_ps(1e-7f);
 for(int i=0;i<12;i++)a[i]=_mm512_set1_ps(i); long it=60000000; double t=now();
 for(long i=0;i<it;i++){
#pragma GCC unroll 12
 for(int j=0;j<12;j++)a[j]=_mm512_fmadd_ps(a[j],b,c);} t=now()-t; float s=0; for(int j=0;j<12;j++)s+=_mm512_reduce_add_ps(a[j]);
 printf("%.1f\n",(double)it*12*32/t/1e9+0*s); return 0;}

/* Read only locally generated, bounded shapes on stdin. No runtime policy change. */
#define _POSIX_C_SOURCE 200809L
#include "bcir_asm_avx2.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double stamp(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1.e9 + ts.tv_nsec;
}

static float *buffer(size_t n) {
    float *p = malloc(n * sizeof(float));
    if (!p) exit(2);
    for (size_t i = 0; i < n; ++i)
        p[i] = (float)((int)((i*97 + i/17) % 157) - 78) / 83.0f;
    return p;
}

int main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "--caps")) {
        printf("%d %d\n", (int)bcir_asm_avx2_available(), bcir_tensor_mm_kblock_variants());
        return 0;
    }
    if (!(bcir_asm_avx2_available() & BCIR_ASM_CAP_AVX2_FMA)) return 2;
    bcir_asm_shape_desc s = {.threads=1};
    while (scanf("%d%d%zu%zu%zu",&s.ta,&s.tb,&s.m,&s.n,&s.k)==5) {
        size_t m=s.m, n=s.n, k=s.k;
        if (!m || !n || !k || m>4096 || n>4096 || k>4096) return 3;
        float *a=buffer(m*k), *b=buffer(k*n), *out[2]={buffer(m*n),buffer(m*n)};
        size_t repeat=1+500000/(m*n*k);
        if (repeat>512) repeat=512;
        printf("%d %d %zu %zu %zu %d",s.ta,s.tb,m,n,k,(int)bcir_asm_avx2_select_kblock(&s));
        for (int round=-1; round<9; ++round) {
            double ns[2];
            for (int i=0; i<2; ++i) {
                int arm=i ^ (round & 1);
                double start=stamp();
                for (size_t r=0; r<repeat; ++r) {
                    (arm ? bcir_asm_avx2_mm_kblock_pool : bcir_tensor_mm_kblock_pool)
                        (NULL,s.ta,s.tb,m,n,k,1.0f,a,b,0.0f,out[arm]);
                }
                ns[arm]=(stamp()-start)/repeat;
            }
            if (memcmp(out[0],out[1],m*n*sizeof(float))) return 4;
            if (round>=0) printf(" %.3f %.3f",ns[0],ns[1]);
        }
        puts("");
        free(a); free(b); free(out[0]); free(out[1]);
    }
    return ferror(stdin) ? 1 : 0;
}

#!/bin/sh
# Build hambench. Each ISA level is its own translation unit with its own -march,
# so the main program stays baseline x86-64 and dispatches at run time.
set -e
cd "$(dirname "$0")"
C="-O2 -fno-tree-loop-distribute-patterns -fno-strict-aliasing -Wall"
gcc $C -march=x86-64 -mtune=generic -fno-tree-vectorize -fno-tree-slp-vectorize -c kern_scalar.c -o kern_scalar.o
gcc $C -march=x86-64-v2 -fno-tree-vectorize -c kern_sse42.c -o kern_sse42.o
gcc $C -march=x86-64-v3 -fno-tree-vectorize -c kern_avx2.c -o kern_avx2.o
gcc $C -march=x86-64-v4 -mprefer-vector-width=256 -fno-tree-vectorize -c kern_avx512y.c -o kern_avx512y.o
gcc $C -march=x86-64-v4 -mprefer-vector-width=512 -fno-tree-vectorize -c kern_avx512z.c -o kern_avx512z.o
gcc $C -march=x86-64-v4 -mamx-tile -mamx-bf16 -c kern_amx.c -o kern_amx.o
gcc $C -march=x86-64 -mtune=generic -c main.c -o main.o
gcc main.o kern_*.o -lpthread -lm -o hambench

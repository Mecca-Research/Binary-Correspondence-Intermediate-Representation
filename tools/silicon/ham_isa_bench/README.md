# HAM ISA bench

Per-tier, per-ISA memory and compute probes for BCIR's Hierarchical Access Memory (HAM) work and the KV-cache
layout track. One kernel template (`kern_tmpl.h`) is built five times, each translation unit with its own `-march` and
no auto-vectorization: x86-64 v1 scalar, v2 SSE4.2, v3 AVX2+FMA, v4 at 256-bit (EVEX ymm) and v4 at 512-bit (zmm).
`kern_amx.c` adds AMX tile loads and BF16 tile multiplies from KV layouts. `main.c` is baseline x86-64, checks CPUID and
XCR0, runs only the levels the host can run, pins threads, and prints CSV.

Results and analysis for the 2026-12-24 host:
[`docs/research/BCIR_HAM_ISA_BENCH_2026-12-24.md`](../../../docs/research/BCIR_HAM_ISA_BENCH_2026-12-24.md).

```sh
./build.sh                                   # GCC 13+, x86-64 Linux
./hambench all > run.csv                     # about 4 minutes
./hambench tiers quick                       # one group, short samples
./hambench disk x /path/on/the/disk/file.bin # writes a 2 GiB file with O_DIRECT, then deletes it
python3 -I summarize.py summary.json run1.csv run2.csv run3.csv > tables.md
python3 -I plot_figures.py summary.json figures/  # needs matplotlib
```

Groups: `survey freq compute dispatch tiers lat pf kv amx mt` (`all` runs them in that order; `disk` only on request).
Each group starts and ends with a short 512-bit FMA probe whose rate is printed as `port_probe_gflops`, so a run taken
while another tenant shares the physical core can be recognized. Timing only: the bench needs no PMU, privilege or
cpufreq driver. Run it on every host, because the host fingerprint decides the result.

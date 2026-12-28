# BCIR vs PyTorch vs the CPU's ceiling (2026-12-26)

Tools for [docs/research/BCIR_VS_PYTORCH_CEILING_2026-12-26.md](../../../docs/research/BCIR_VS_PYTORCH_CEILING_2026-12-26.md)
and its follow-up [docs/research/BCIR_NATIVE_HYBRID_2026-12-27.md](../../../docs/research/BCIR_NATIVE_HYBRID_2026-12-27.md).
Everything outside the repo lives under `$BCIR_VS_PT_WORK` (default `/tmp/bcir_vs_pytorch`): `data/r1` (the no-Wiki R1
stream, built by Modular-AI `BCIR Model Training/bcir-bakeoff-data/src/build_r1_nowiki.py`), `lib/` (built engines),
`venv/` (PyTorch), `runs/`, `results/`.

| File | What it does |
|---|---|
| `torch_mixer.py` | PyTorch twin of MIXER-EXT's mixer models (GQA, MPK Kalman slots, wedge head) with BCIR's tensor names and layout |
| `parity.py` | BCIR vs PyTorch loss, logits and gradients at BCIR's init, FP32 and AMX policies |
| `bcir_native_b0.py` | Fully native BCIR training of B0: measured dispatch, training pack, StreamPack, `run_program` per step; `--profile` writes the job clock; `--opt mixer-ext` trains with MIXER-EXT's per-group rates and decay (2026-12-27) |
| `bcir_native_hybrid.py` | Fully native BCIR training of the hybrid arms (MWMG: MPK, wedge and GQA layers) on the same path, from MIXER-EXT's init; `parity` checks loss and gradients against MIXER-EXT, `follow` the first steps' losses (2026-12-27) |
| `pt_train.py`, `pt_r0.py` | PyTorch trainers (L1 language, R0 recall) with BCIR's init, data order, schedule and scoring |
| `speed_ext.py` | MIXER-EXT step timing |
| `timing.sh`, `analyze_timing.py` | Clean timing study (3 rounds, rotated order, FMA probe before each run) |
| `peak.c`, `probe.c` | Peak FLOP/s per unit (AMX BF16, AVX-512 FP32/FP64, scalar) and the one-thread neighbour probe |
| `flops.py` | Work model: FLOPs and bytes per operation per training step |
| `sampler.c`, `sym.py`, `analyze_kernels.py` | SIGPROF per-thread sampler (LD_PRELOAD), symbolisation, families per step |
| `insmix.py` | Static instruction mix of the hot functions in a built engine |
| `registry.py` | The 7-layer Registry ID Schema filled for this host from the native run's artifacts |
| `loss_bench.c`, `mpk_bench.c` | The two kernel rewrites measured against BCIR's own loops |
| `rescore.py` | One scorer for every stack's weights: MIXER-EXT's evaluator, FP32 policy (`--l1-amx` adds BF16 GEMMs; recall under both) |
| `acc_tables.py` | The report's accuracy tables from `rescore.json` and the R0 run records |
| `queue.sh` | The 3-seed accuracy runs, two lanes of 2 threads (runs that a second lane already started are skipped through `.started` markers) |
| `queue_hybrid.sh`, `timing_hybrid.sh` | The 2026-12-27 native hybrid runs: accuracy (two lanes of 2 threads) and clean timing (3 rotated rounds, 4 threads) |

Build the C pieces:

```
gcc -O2 -march=sapphirerapids -pthread peak.c -o peak
gcc -O2 probe.c -o probe
gcc -O2 -shared -fPIC sampler.c -o sampler.so -ldl -lpthread -lrt
gcc -O3 -march=x86-64-v4 -fno-math-errno -pthread loss_bench.c -lm -o loss_bench
gcc -O3 -march=x86-64-v4 -U_FORTIFY_SOURCE -ffp-contract=off -fno-math-errno -pthread mpk_bench.c -lm -o mpk_bench
```

# Bake-off R0 on the MIXER-EXT AMX engine

Results: `docs/research/BCIR_MIXER_EXT_AMX_PORT_2026-12-14.md`, section "Bake-off Stage 0 and R0 on
this engine". Raw per-run records: Modular-AI, `BCIR Model Training/bcir-bakeoff-data/results/r0-amx-2026-12-20/`.

R0 is the bake-off's synthetic recall rung: about 0.74M non-embedding parameters (d 128, 4 layers,
4 heads / 2 KV heads, vocabulary 512), one pass over the frozen 5M-token stream
`recall/r0_train/r0_train_T256_s<seed>.rcl` (context 256, loss on the scored answer positions only),
then every `recall/eval/` set up to T = 1,024 scored with the weights fixed.

| file | what it does |
|---|---|
| `r0_run.py` | one run (arm x seed) on the engine's AMX policy; writes `ARM_sSEED.json` with the loss curve, tok/s, non-finite count and per-set accuracy |
| `r0_aggregate.py` | mean ± sd per arm over seeds, and the R0 keep rule adopted on 2026-12-22 |
| `r0b_aggregate.py` | R0b (2026-12-23): mean ± sd per arm, learning rate and gate start, both rules against B0, tok/s and 4K state |
| `r0b_b1_diag.py` | reads a run's saved weights: QK-norm gains, logit cap and G1 gate biases per attention layer |
| `r0b-2026-12-23/` | R0b summary (`r0b_results.md`, `r0b_summary.json`), per-arm tok/s and the B1 diagnostic records |

`r0_run.py` also saves each run's weights and tensor layout (`ARM_sSEED.weights`, `.layout.json`) beside its JSON,
and `--gate-bias-init X` starts every G1 gate bias at X instead of 0 (diagnostic). `--mpk-chain uniform`
fixes every MPK transition kernel at 1/S and freezes it (learning rate x 1e-9; the MPK chain ablation). MPK design and
pilot results: `docs/research/BCIR_MPK_MIXER_PILOT_2026-12-24.md`.

Arms (layer layouts as in the Haswell study engine; the fourth layer of each hybrid is its attention layer):

| arm | layers | extras |
|---|---|---|
| B0 | GQA x 4 | |
| B1 | GQA x 4 | G1 head-wise gate, QK-norm |
| R1 | GDN-2 x 4 | |
| R2 | KDA x 4 | |
| H1 | GDN-2 x 3, NoPE MLA | Canon-A, 2 mHC streams |
| H2 | GDN-2 x 3, GQA | G1 head-wise gate |
| H3 | GDN-2 x 3, SWA (window 32) | |
| R1c | GDN-2 x 4 | Canon-A (diagnostic only, not a bake-off arm) |
| H2r21 | (GDN-2, GDN-2, GQA) x 2 | G1 head-wise gate; R0b 2:1, 6 layers, ff steps of 8 |
| H2r11 | (GDN-2, GQA) x 2 | G1 head-wise gate; R0b 1:1 |
| H1r11 | (GDN-2, NoPE MLA) x 2 | Canon-A, 2 mHC streams; R0b 1:1 |
| H2n, H2nr21, H2nr11 | 3:1, 2:1, 1:1 as above | no gate (R0b) |
| A2 | GQA x 2 | ff 832; control for the 1:1 hybrid's attention layers (R0b) |
| B1q, B1g | GQA x 4 | B1 with QK-norm only / gate only (R0b B1 check) |
| M4, M4s32 | MPK x 4 | Markov / path-integral / Kalman slot mixer, 16 or 32 states per head (MPK pilot, 2026-12-24) |
| MH11 | (MPK, GQA) x 2 | MPK pilot 1:1, the H2nr11 layout with MPK in GDN-2's place |
| MH11a | (GQA, MPK) x 2 | MPK pilot 1:1, attention first |

Each arm's `ff` is chosen so its non-embedding parameter count is within 2% of B0's at ff 352.
G1 Keyed-Wedge, R3 scalar-decay and W1 DeltaProduct are not built in this engine yet.

Recipe: AdamW, betas 0.9/0.95, weight decay 0.02, clip 1.0, batch 16 x 256, 2% warmup then cosine
to 10% of the peak, peak learning rate 5e-4 (the best of 1.25e-4 to 5e-3 for B0 on seed 101), FP64
guard off.

```
python -c "from bcir.hosted.models.mixer_ext import NativeMixerExt as N; N.build('build/r0')"
BCIR_ROOT=. python tools/models/bakeoff_r0/r0_run.py --arm B0 --seed 101 \
    --data BAKEOFF_DATA --lib build/r0/bcir_mixer_ext.so --out runs --lr 5e-4
python tools/models/bakeoff_r0/r0_aggregate.py runs
```

`BAKEOFF_DATA` is the folder that Modular-AI's `bcir-bakeoff-data/src/build_all.sh` builds; R0 needs
only its `recall` stage, which runs in minutes and needs no network.

# Bake-off R1-lite on the MIXER-EXT AMX engine

Results: `docs/research/BCIR_MIXER_EXT_AMX_PORT_2026-12-14.md`, section "R1-lite on the no-Wikipedia mix".
Summary and per-run records: `r1-lite-2026-12-24/` beside this file; the data build records are in Modular-AI,
`BCIR Model Training/bcir-bakeoff-data/results/r1-lite-2026-12-24/`.

R1-lite is the bake-off's first language-model rung, cut down from R1 while the Wikipedia stage of the
frozen mix cannot be built: about 4.4M non-embedding parameters (d 256, 6 layers, 4 heads / 2 KV heads,
ff 704, vocabulary 8,192 untied), batch 8 x 512, one pass of 20M tokens over the no-Wikipedia stream
(curated BCIR docs plus GPT Data, BPE-8192 fitted on that train split only), scored on raw-byte BPB.

| file | what it does |
|---|---|
| `r1_run.py` | one run (arm x seed x peak LR); writes `ARM_sSEED_lrLR.json` with the loss curve, a dev-slice BPB curve against training time, dev and locked-test BPB per source, tok/s, 4K decode state and B=1 forward speed |
| `r1_aggregate.py` | the LR choice (lowest pooled dev BPB on seed 101; the UC-8b pair reuses B1's), seeds at the chosen LR, equal time, and the UC-8b paired differences with 95% t intervals |

| arm | layers | extras |
|---|---|---|
| B0 | GQA x 6 | |
| A2 | GQA x 2 | ff widened to match B0's non-embedding count within 2% (R0b's A2 at this size) |
| B1 | GQA x 6 | G1 head-wise output gate and QK-norm, gate biases started at 3 (sigmoid 0.95; R0b) |
| B1uc | B1 | fixed UC-8b input rows added to the token embedding (BCIR #853's feature table) |
| B1sh | B1 | the same rows shuffled among tokens of similar training frequency (#853's control) |
| B1rnd | B1 | random-sign rows on the same tokens at the same scale (fixed-row check) |
| B1nwe | B1 | no weight decay on the input embedding, via `bcir_ext_set_tensor_weight_decay` (fixed-row check) |

The UC-8b rows reach the engine through `bcir_ext_set_input_features` (`NativeMixerExt.set_input_features`):
a fixed vocab x width table whose row for each input token is added to its embedding before the first
layer. The rows are constant, so the embedding gradient is unchanged and no optimizer state is added;
the classifier still reads `lm_head`.

Recipe: AdamW, betas 0.9/0.95, weight decay 0.1, clip 1.0, 2% warmup then cosine to 10% of the peak,
peaks 5e-4, 1e-3 and 2e-3, AMX policy, FP64 guard off, 4 threads.

```
python -c "from bcir.hosted.models.mixer_ext import NativeMixerExt as N; N.build('build/r1')"
BCIR_ROOT=. python tools/models/bakeoff_r1/r1_run.py --arm B0 --seed 101 --lr 1e-3 \
    --data R1_DATA --rows UC8B_ROWS --lib build/r1/bcir_mixer_ext.so --out runs
python tools/models/bakeoff_r1/r1_aggregate.py runs --out-md r1_results.md --out-json r1_summary.json
```

`R1_DATA` is what Modular-AI's `bcir-bakeoff-data/src/build_r1_nowiki.py` writes from the curated corpus and
its tokenizer; `UC8B_ROWS` is what `build_uc8b_rows.py` writes from #853's archive.

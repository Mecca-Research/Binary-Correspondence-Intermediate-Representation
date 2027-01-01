# BCIR Track 1B Evaluation Report: Answer-Span-Masked Retrieval SFT and SLM-5 Relational-Gram Distillation (Strictly Pre-`prealign`)

- **Date:** 2026-12-22
- **BCIR Baseline:** `origin/main` (`1b2f645b`, including UC-8b PR #846/#850 and offline `sources.Registry` PR #851; zero edits to stable `runtime/c/`, `DecoderSpec`, `bcir/kbcir/`, or open PRs #852/#853/#854)
- **Prior Track 1 Reference:** [BCIR PR #854](https://github.com/Mecca-Research/Binary-Correspondence-Intermediate-Representation/pull/854) and [`Mecca-Research/Modular-AI` PR #245](https://github.com/Mecca-Research/Modular-AI/pull/245)
- **Companion Archive:** [`Mecca-Research/Modular-AI` PR #256](https://github.com/Mecca-Research/Modular-AI/pull/256), commit `b73acbbbc4be7ac7cc4011fe039ecae8e339990e` (`BCIR Model Training/bcir-track1b-masked-rag-and-slm5-distill-study/`, `MANIFEST.json` SHA-256 `b88cebefa41c3e13b89314c58100e9fc7226aa6b78718664b5a4aa67c830fddc`, `22/22` files verified, `bad = 0`)
- **Single Frozen Engine Binary (`bcir_track1b_engine`):** `4bd71625668af9130ea1c7f3bf7e9c2baf56b3373281fc51de792edea2a74426` (`gcc -std=c11 -O3 -march=native -ffp-contract=off -Wall -Wextra -Werror`; shared identically across `track1b_engine_gradcheck.json`, `stage1b_masked_rag_sft.json`, and `stage2b_slm5_relational_distill.json`)
- **UC-8b Generation Pin:** `g-10d1b427d12456d1` (`unicode.bin` SHA-256 `043430c6f58cdadec68f45e4931f415530ceb4bf2cde7659c695f4ea99f7c1fc`, `records.der` SHA-256 `f3b8819b42e2265fe2dd4ae16fce8694538acdf483df394c00a7a818cf257d8a`)
- **Host Hardware:** 2-core Intel Xeon Haswell-EP @ 2.3 GHz (AVX2/FMA/F16C/PCLMULQDQ, no AVX-512/AMX), 7.8 GiB RAM, Ubuntu 24.04 (measurements labeled `[wall, indicative]` for host timings, `[measured]` for model metrics, and `[exact]` for integer/DER/SHA-256/Q8/Q15 witnesses)

---

## 1. Scope & Motivation

Track 1 ([BCIR PR #854](https://github.com/Mecca-Research/Binary-Correspondence-Intermediate-Representation/pull/854)) verified the SLM-2..5 data plane (`sources.Registry` zero-leakage authorization, sharded C11 `bcir_ai_q15_topk`, canonical DER `LookupEnvelope`, and reversible unsupported-span coverage) while documenting two explicit model-side gaps that held staged `prealign`:

1. Unmasked random-offset LM continuation spent `~96%` of loss tokens on prompt boilerplate and sliced `~40%` of `SRC:` headers, leaving fixed-weight fact flips at `0–1/16` (`ΔBPB(exact − shuffled) ≈ -0.024..+0.004`).
2. A 48-character ridge fit for SLM-5's `BCIRQ8` query projection (`T_q^s`) stayed far below lexical parity and did not verify BCIR's relational-Gram objective or collapse guard over the full `2,285`-record `UNICODE_TABLE`.

**Track 1B** executes both prerequisites **strictly before staged `prealign`** (`include_aux_loss = 0`, zero SLM-1 control tokens, zero UCD curriculum stages) against BCIR's live modules ([`training/SLM_ROADMAP.md`](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/SLM_ROADMAP.md) §§2.5, 5, 6; [`bcir/hosted/training/providers.py`](../../bcir/hosted/training/providers.py); [`training/tools/bcir_native.py`](../../database/tools/bcir_native.py)):

- **Stage 1B-A (Answer-Span-Masked Retrieval-Augmented SFT, `SLM_ROADMAP.md` §5 phase 3):** Complete, zero-truncation `(SRC, Q, A)` windows backed by real SLM-2..4 authorized lookups (`318` catalog rows, `318` verified canonical DER `LookupEnvelope`s, `0` leaked evaluation items, `0` truncated targets) across all 6 `R1` (`~5.4M`, `L=4`) arms, 2 matched `UnmaskedWin` controls on identical `(toks, tgts)` tensors, and all 3 `R2` (`~13.0M`, `L=8`) arms, compared apples-to-apples against all 9 frozen PR #243 base checkpoints.
- **Stage 1B-B (SLM-5 Relational-Gram Distillation over All `2,285` DER `UNICODE_TABLE` Records):** Distills `T_q^s` (`BCIRQ8`, `512 × 192`, `group_size = 64`) over a strictly disjoint Hamilton per-category stratified `1,828 / 228 / 229` split across every Unicode `General_Category` (`split_sha256 = 0bdfcdc0ddb7...`, embedding the exact `24` Track 1 held-out characters inside their respective categories), directly audited against BCIR's `relational_embedding_targets`, `relational_gram_loss`, and `relational_reference_loss`, quantized via `bcir_native.quantize_q8`, and replayed end-to-end through C11 `bcir_ai_q8_rows_dot_f64` + canonical DER `LookupEnvelope` verification with zero `torch` imports on the lookup path, across 3 frozen base arms (`R1-OPT-B1`, `R1-SLM-UC`, `R1-HYBRID-H1-UC`) and 2 Stage 1B-A SFT-adapted arms (`R1-SLM-UC-SFT`, `R1-HYBRID-H1-UC-SFT`).

---

## 2. Executive Gate Verdict & Pre-`prealign` Scorecard

| Track 1B Verification Gate | Status | Verified Evidence |
|---|---|---|
| **Frozen C11 Engine & Analytical Gradcheck** | **PASS (`[exact]`)** | Single `engine_sha256 = 4bd71625668a...`; `6/6` LM arms + `partial_bpe_live_resolve_pass = true`; SFT masked gradcheck cos `OPT-B1 = 0.99999983`, `HYBRID-H1-UC = 0.99999990`; SLM-5 distill gradcheck proj cos `1.0` / backbone cos `0.99999992` (`OPT-B1`), `0.99998749` (`HYBRID-H1-UC`); `1T == 2T` diff `0.0`. |
| **Strictly Pre-`prealign` & Zero Leakage** | **PASS (`[exact]`)** | `include_aux_loss = 0`, `strictly_pre_prealign = true`; `1,790` Phase 3B examples (`495` corpus RAG, `595` induction copy, `500` open-vocab KV counterfactual, `200` general retention); `318/318` training DER envelopes verified (`train_der_chain_sha256 = 616228a79e5a...`); `leaked_items = 0`; `truncated_targets = 0`; `nan_inf = 0` across all 11 arms. |
| **Stage 1B-A: Negative `ΔBPB` (ASCII & Non-ASCII)** | **PASS (`[measured]`)** | **`10/11` arms** achieve strictly negative `ΔBPB(exact − shuffled)` on **both** ASCII (`1,182 B`) and non-ASCII (`890 B`, verified identical `2,072 B` total across all tokenizers/arms). Best counterfactual copy separation: `R1-SLM-V2-NoFeat` `-0.230 BPB` (`A: -0.073`, `U: -0.440`). Best absolute exact-lookup BPB & Top-1: `R1-HYBRID-H1-UC` (`3.407` overall, `4.534` non-ASCII, `12.5%` Top-1). |
| **Stage 1B-A: Answer-Span Masking Causality** | **PASS (`[measured]`)** | On identical `(toks, tgts)` arrays (despite `UnmaskedWin` supervising `3.5×` more tokens), answer-span masking beats matched `UnmaskedWin` on both topologies: `R1-OPT-B1` `-0.168` vs `-0.123 BPB` (**`+36.2%`** stronger gain); `R1-HYBRID-H1-UC` `-0.095` vs `-0.043 BPB` (**`2.21×`** stronger gain). |
| **Stage 1B-A: `Fact16` Fixed-Weight Flips `>= 12/16`** | **HOLD (`[honest negative]`)** | Uncalibrated `Fact16` `H1 -> H2` flips remain `0/16` across all 11 arms (calibrated up to `3/16`, `H1->V1` Top-1 up to `19.7%`, `OOD12` up to `1/12` raw / `3/12` cal). `fact16_ge_12_of_16_met = false` -> **hold staged `prealign`** until deeper LM pre-training crosses the 2-layer content-based induction-head phase transition (Section 4.4). |
| **Stage 1B-B: Beats BCIR Orthogonal Floor** | **PASS (`[measured]`)** | BCIR orthogonal reference floor on per-category stratified `test_229` is `0.211484` (`val_228 = 0.209190`). Joint `RelGram + CrossGram + InfoNCE` reaches `0.01461–0.01745` (`0.07×–0.08×` ref) on base arms, **`0.00815` (`0.04×` ref, `26×` below floor)** on `R1-HYBRID-H1-UC-SFT`, and **`0.00938` (`0.04×` ref)** on `R1-SLM-UC-SFT`. |
| **Stage 1B-B: Collapse Guard & Pearson `r`** | **PASS (`[measured]`)** | Track 1 `ridge48_last` on `R1-SLM-UC` failed BCIR's collapse guard (`mean(|off_diag|) = 0.967 >= 0.95`, `r = 0.058`). Joint distillation cures collapse on all 5 arms (`mean(|off_diag|) = 0.467–0.493 < 0.95`, Pearson `r = 0.709–0.777`). |
| **Stage 1B-B: Held-Out Lookup & SFT Synergy** | **PASS (`[measured]`)** | Stage 1B-A SFT de-collapses hidden geometry (`R1-SLM-UC` `track1_ridge48` `off_diag: 0.967 -> 0.709`), driving **`R1-HYBRID-H1-UC-SFT`** joint distillation to **`R@5 = 22.3%`, `R@10 = 38.4%`, `MRR@10 = 0.126`, `GC = 90.4%`, `T1-24 R@5 = 29.2% / GC = 100.0%`** at `7.60×` smaller 4K state, and **`R1-SLM-UC-SFT`** to **`R@1 = 4.4%`, `R@10 = 31.0%` (`35.6×` Track 1), `GC = 92.1%`**, and unseen minimal-paraphrase **`GC = 66.4%`** (direct lexical oracle `51.5%` R@1). |
| **SLM-5 C11 Q8/Q15 Exactness & DER Replay** | **PASS (`[exact]`)** | Across all **`32/32`** projection evaluations: `q8_rows_dot_max_abs_fp64_err = 0.0`, **`117,248/117,248`** Q15 codes bit-identical, **`229/229`** canonical DER `LookupEnvelope`s verified, **`zero_torch_lookup_verified = true`**. |
| **Overall Track 1B Pre-`prealign` Verdict** | **PARTIAL (HOLD `prealign`)** | SLM-5 distillation is **READY**; answer-span masking causality is **PROVEN**; staged `prealign` remains **HELD** on `Fact16 < 12/16` pending deeper LM pre-training beyond `2.4M–3.2M` tokens. |

---

## 3. Single Frozen C11 Engine & Analytical Gradcheck (`track1b_engine_gradcheck.json`)

The compiled C11 engine (`src/bcir_uc_slm_engine.c`, `src/bcir_uc_slm_mixers.c`) adds two new modes to Track 1's binary while preserving exact backward compatibility with PR #243 checkpoints:

1. `--mode sft-masked`: binary token-level loss mask (`1.0` on grounded answer spans, `0.0` on prompt/padding; all-`1.0` on non-padding tokens for `UnmaskedWin` controls) over `TRK3` example-aligned packed windows (`truncated_targets = 0`).
2. `--mode slm5-distill`: forward/backward pass through the last-layer hidden state (`mean` or `last` pooling), linear projection `W ∈ R^{512 × d}`, and combined relational-Gram (`||E E^T - G_tgt||_F^2`), cross-Gram (`||E T^T - G_tgt||_F^2`), and cosine InfoNCE (`tau = 0.10`) gradients propagating into both `W` and the transformer/hybrid backbone.

| Gradcheck Target (`engine_sha256 = 4bd71625668a...`) | Finite-Diff Cosine | `1T == 2T` Max Abs Diff | Status |
|---|---:|---:|---|
| 6-arm LM forward/backward + `partial_bpe_live_resolve` | `>= 0.99999` (6/6 arms) | `0.0` | **PASS** |
| `--mode sft-masked` on `OPT-B1` (GQA) | `0.99999983` | `0.0` | **PASS** |
| `--mode sft-masked` on `HYBRID-H1-UC` (3:1 GDN-2 + NoPE-MLA + UC LUT) | `0.99999990` | `0.0` | **PASS** |
| `--mode slm5-distill` on `OPT-B1` (proj / backbone) | `1.00000000` / `0.99999992` | `0.0` | **PASS** |
| `--mode slm5-distill` on `HYBRID-H1-UC` (proj / backbone) | `1.00000000` / `0.99998749` | `0.0` | **PASS** |

---

## 4. Stage 1B-A — Answer-Span-Masked Retrieval SFT Across 11 Controlled Arms

### 4.1 Two-Phase Curriculum, Data Provenance, and Zero-Leakage Audit

Every arm begins from its SHA-256-verified frozen PR #243 checkpoint and runs a deterministic (`seed = 101`, `wd = 0.01`, `include_aux_loss = 0`) 2-phase schedule:

- **Phase 3A (Variable-Offset Repeated-Span Induction):** `2,000` packed windows (`seq_len = 96`, copy offset `Δt ∈ [18, 59]`, median `38–39`, mean `20.9` masked answer tokens per window, `21.7%–21.8%` masked vs `70.3%–70.7%` unmasked real tokens). Schedule: `R1 = 360 steps × B=8 (lr=2.5e-3)` (`60.2K–60.3K` masked tokens); `R2 = 240 steps × B=4 (lr=2.0e-3)` (`20.0K–20.2K` masked tokens).
- **Phase 3B (DER-Verified Retrieval-Augmented SFT):** `1,790` complete, zero-truncation windows (`seq_len = 112`, `truncated_targets = 0`, `111–118` long prefixes safely left-trimmed without touching targets; mean `16.5–16.6` masked answer tokens per window, `14.7%–14.8%` masked vs `63.0%` unmasked real tokens):
  - `495` `corpus_rag` windows backed by a disjoint `318`-row training catalog (`train_catalog_sha256 = 7aad03602ab4...`, `train_registry_head = eb724efecbad...`, `Recall@1 = 1.00`, `318/318` canonical DER `LookupEnvelope`s verified, `train_der_chain_sha256 = 616228a79e5a...`).
  - `595` `induction_copy` replay windows, `500` open-vocab `kv_counterfactual` windows (`2,400`-word bank, `722` total Unicode examples across families), and `200` `general_retention` windows.
  - Schedule: `R1 = 240 steps × B=6 (lr=1.0e-3)` (`23.7K–23.8K` masked tokens); `R2 = 160 steps × B=4 (lr=1.0e-3)` (`10.4K–10.5K` masked tokens).
- **Evaluation Retrieval & Revocation Audit (`[exact]`):** `48/48` RAG exact (`Recall@1 = 1.00`, `MRR@3 = 1.00`, `48/48` DER verified, `0` unauthorized hits out of `24` excluded rows, mean lookup `16.69 ms/q`), `16/16` `Fact16` H1 and H2 `Recall@1 = 1.00`, `12/12` post-revocation abstentions with `0` unauthorized bytes read, `0` leaked evaluation items, and unseen `OOD12` format marker strictly excluded from training.

### 4.2 Complete 11-Arm Evaluation Table (Apples-to-Apples on `2,072 B` Exact Target Denominator)

| SFT Arm (`saved_ckpt_sha256[:12]`) | Masking (`Tokens`) | Base Δshuf | `no_lookup` BPB | `shuffled` BPB | **`exact` BPB** | **SFT Δshuf** | ASCII Δshuf (`1,182 B`) | Non-ASCII Δshuf (`890 B`) | Non-ASCII `exact` BPB | RAG Top-1 | Fact16 `raw/cal` (`shift`, `H1→V1` Top-1) | OOD12 `raw/cal` | Δ`val_gen` / Δ`val_tech` / Δ`val_diac` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| `R1-SLM-V2-NoFeat` (`a441bc81118e`) | Masked (`84.0K`) | `-0.027` | `3.675` | `3.778` | `3.547` | **`-0.230`** | **`-0.073`** | **`-0.440`** | `4.749` | `9.9%` | `0/16` / `3/16` (`+0.0373`, `17.4%`) | `1/12` / `3/12` | `+0.142` / `-0.078` / `-0.452` |
| `R1-SLM-UC-Shuf` (`2f3f57538e4b`) | Masked (`84.0K`) | `-0.006` | `3.679` | `3.741` | `3.548` | `-0.193` | `-0.035` | `-0.403` | `4.817` | `10.5%` | `0/16` / `3/16` (`+0.0269`, `17.4%`) | `0/12` / `2/12` | `+0.116` / `-0.080` / `-0.545` |
| `R1-OPT-B1` (`df004dd9e1cc`) | Masked (`84.1K`) | `+0.000` | `3.604` | `3.694` | `3.526` | `-0.168` | `-0.045` | `-0.331` | `4.752` | `8.7%` | `0/16` / `2/16` (`+0.0297`, `16.7%`) | `0/12` / `0/12` | `+0.135` / `-0.104` / `-0.418` |
| `R1-SLM-UC` (`9fc7e1982d58`) | Masked (`84.0K`) | `+0.003` | `3.551` | `3.591` | `3.436` | `-0.154` | `-0.035` | `-0.312` | `4.560` | `11.8%` | `0/16` / `3/16` (`+0.0261`, **`19.7%`**) | `0/12` / `1/12` | `+0.140` / `-0.105` / `-0.523` |
| `R1-HYBRID-H1-UC` (`8b23ae9d5233`) | Masked (`84.0K`) | `-0.001` | `3.499` | `3.502` | **`3.407`** | `-0.095` | `-0.041` | `-0.167` | **`4.534`** | **`12.5%`** | `0/16` / `2/16` (`+0.0080`, **`19.7%`**) | `0/12` / `0/12` | `+0.134` / `-0.091` / `-0.386` |
| `R1-OPT-H1` (`66dce1bf1c79`) | Masked (`84.1K`) | `-0.003` | `3.572` | `3.601` | `3.517` | `-0.084` | `-0.034` | `-0.150` | `4.732` | `11.0%` | `0/16` / `0/16` (`+0.0086`, `18.2%`) | `0/12` / `1/12` | `+0.155` / `-0.136` / `-0.436` |
| `R1-OPT-B1-UnmaskedWin` (`c2d8caf12d95`) | Unmasked (`296.4K`) | `+0.000` | `3.472` | `3.562` | `3.439` | `-0.123` | `-0.036` | `-0.239` | `4.623` | `9.6%` | `0/16` / `1/16` (`+0.0178`, `15.9%`) | `0/12` / `1/12` | `+0.102` / `-0.161` / `-0.400` |
| `R1-HYBRID-H1-UC-UnmaskedWin` (`e631a41f5a01`) | Unmasked (`297.3K`) | `-0.001` | `3.399` | `3.406` | `3.363` | `-0.043` | `-0.011` | `-0.086` | `4.469` | `11.7%` | `0/16` / `1/16` (`+0.0055`, `14.4%`) | `0/12` / `0/12` | `+0.120` / `-0.142` / `-0.436` |
| `R2-SLM-UC` (`1c2c212f80f4`) | Masked (`30.7K`) | `+0.003` | `3.720` | `3.727` | `3.709` | `-0.019` | `-0.018` | `-0.019` | `5.097` | `8.8%` | `0/16` / `2/16` (`+0.0049`, `15.9%`) | `0/12` / `1/12` | `+0.231` / `-0.033` / `-0.482` |
| `R2-HYBRID-H1-UC` (`874f4aeed348`) | Masked (`30.7K`) | `-0.001` | `3.795` | `3.791` | `3.787` | `-0.004` | `-0.000` | `-0.009` | `5.255` | `6.7%` | `0/16` / `0/16` (`+0.0017`, `13.6%`) | `0/12` / `1/12` | `+0.178` / `-0.053` / `-0.609` |
| `R2-OPT-H1` (`58d96e1a9517`) | Masked (`30.5K`) | `-0.002` | `3.949` | `3.920` | `3.918` | `-0.001` | `-0.002` | `+0.001` | `5.538` | `6.2%` | `0/16` / `0/16` (`+0.0007`, `14.4%`) | `0/12` / `0/12` | `+0.236` / `-0.024` / `-0.449` |

Key Stage 1B-A findings:

1. **Answer-span masking is causally responsible for stronger counterfactual grounding:** Holding the exact `(toks, tgts)` windows, optimizer, and step count identical, answer-span masking produces **`+36.2%` stronger** counterfactual `ΔBPB(exact − shuffled)` on `R1-OPT-B1` (`-0.168` vs `-0.123`) and **`2.21×` stronger** gain on `R1-HYBRID-H1-UC` (`-0.095` vs `-0.043`), despite supervising **`3.5×` fewer tokens** (`84.0K` vs `297K`). Meanwhile, `UnmaskedWin` drifts slightly less on `val_general` (`+0.102/+0.120` vs `+0.135/+0.134`), isolating the exact grounding-vs-LM-retention tradeoff.
2. **Full GQA vs. 3:1 Hybrid & Causal UC-8b Feature Gain:** Full GQA arms deliver **`1.63×–2.43×`** larger counterfactual `ΔBPB` at `R1` (`R1-SLM-UC` vs `R1-HYBRID-H1-UC` `1.63×`; `R1-OPT-B1` vs `R1-OPT-H1` `2.00×`; `R1-SLM-V2-NoFeat` vs `R1-HYBRID-H1-UC` `2.43×`), and **`4.65×`** at `R2` (`R2-SLM-UC` `-0.0186` vs `R2-HYBRID-H1-UC` `-0.0040`). However, on **absolute exact-lookup BPB and Top-1** among masked `R1` arms, true UC-8b LUT arms dominate: `R1-HYBRID-H1-UC` (`3.407` overall, `4.534` non-ASCII, `12.5%` Top-1) and `R1-SLM-UC` (`3.436` overall, `4.560` non-ASCII, `11.8%` Top-1) beat matched permuted live-fallback `R1-SLM-UC-Shuf` (`3.548` overall, `4.817` non-ASCII) by **`-0.283` and `-0.257 BPB` on non-ASCII**. Across all 11 arms, Stage 1B-A improves `val_tech` (`-0.024` to `-0.161 BPB`), `val_diacritic` (`-0.386` to `-0.609 BPB`), and `val_homoglyph` (`-0.392` to `-0.576 BPB`).
3. **Why `R2` (`L=8, ~13.0M`) trailed `R1`:** `R2` received `2.7×` fewer masked tokens (`30.5K–30.7K` vs `84.0K–84.1K`) across `2.4×` more parameters, leaving it early on the Phase 3A trajectory (where `R1` only drops below `5.0 nats` at `~40K` masked tokens).

### 4.3 Balanced 6-Order Serving Latency Replay & 4K Context State (`[wall, indicative]`)

Evaluated across all 6 permutations of `(no_lookup, exact_lookup, shuffled_lookup)` on 2-core Haswell-EP with isolated post-exec `VmHWM` peak RSS:

| SFT Checkpoint | `no_lookup` Median | **`exact_lookup` Median** | `shuffled_lookup` Median | End-to-End `exact` (+`16.69 ms` lookup) | Peak RSS (`VmHWM`) | 4K Context State |
|---|---:|---:|---:|---:|---:|---:|
| `R1-OPT-B1` | `15.72 ms/q` | `37.72 ms/q` | `37.88 ms/q` | `54.41 ms/q` | `75.88 MiB` | `24.00 MiB` |
| `R1-OPT-H1` | `14.08 ms/q` | `30.59 ms/q` | `30.46 ms/q` | `47.28 ms/q` | `75.82 MiB` | **`3.16 MiB`** |
| `R1-SLM-UC` | `16.26 ms/q` | `40.23 ms/q` | `38.81 ms/q` | `56.92 ms/q` | `74.52 MiB` | `24.00 MiB` |
| `R1-HYBRID-H1-UC` | `14.00 ms/q` | **`30.04 ms/q`** | `30.17 ms/q` | **`46.73 ms/q`** | **`74.45 MiB`** | **`3.16 MiB`** |
| `R2-SLM-UC` | `31.39 ms/q` | `78.06 ms/q` | `77.21 ms/q` | `94.75 ms/q` | `128.52 MiB` | `40.00 MiB` |
| `R2-HYBRID-H1-UC` | `28.21 ms/q` | **`61.58 ms/q`** | `63.88 ms/q` | **`78.27 ms/q`** | **`128.18 MiB`** | **`5.26 MiB`** |

The 3:1 GDN-2 + NoPE-MLA hybrids maintain **`1.27×–1.34×` lower median exact-lookup latency** and **`7.60×` smaller 4K context state** than matched full GQA at both `R1` and `R2`.

### 4.4 Mechanistic Diagnosis of the `Fact16` (`0/16` Raw / `3/16` Cal) Gate Hold

To separate training-format issues from genuine model-capacity limits, 8 mechanistic calibration pilots were run on `R1` prior to freezing the 11-arm schedule:

- **Exact evaluation copy offsets:** `RAG-exact` `Δt ∈ [51, 132]` (median `71`), `Fact16` `Δt ∈ [48, 70]` (median `59`), `OOD12` `Δt ∈ [30, 38]` (median `33`).
- **Fixed-offset positional shortcut trap:** Training on a fixed-offset `Δt = 32` copy scaffold rapidly drove masked NLL from `6.18 -> 1.309`, but did so via a 1st-order RoPE positional offset shortcut (`val_general` degraded to `4.828` BPB) that suffered an `init_nll = 11.45` shock whenever `Δt` varied.
- **Variable-offset content-matching cliff:** Across every uncheatable variable-offset regime tested (variable-offset repeated spans, high-entropy random spans, bursty 4–5 pair KV, 1-hop MQAR over `V = 8,192` for `900` steps, full-rank `K = 256` MQAR for `600` steps, and 2-chunk selective copy for `900` steps), the `5.4M` PR #243 base checkpoints (pre-trained on only `2.4M` tokens) consistently learned topic/script conditioning (`RAG ΔBPB` down to `-0.230`, `Fact16 H1->V1` Top-1 up to `19.7%`, positive `mean_signed_copy_shift_bpb = +0.008..+0.037 BPB`), yet remained **below the 2-layer content-based induction-head phase transition** required to override token priors and flip `>= 12/16` OOD facts under fixed weights. Accordingly, Track 1B records `fact16_ge_12_of_16_met = false` and holds staged `prealign` rather than gaming the benchmark with fixed-offset shortcuts.

---

## 5. Stage 1B-B — SLM-5 Relational-Gram Distillation (`UNICODE_TABLE`, `2,285` DER Records)

### 5.1 Experimental Setup, Per-Category Stratified Split, and Exact BCIR Verification Contract

- **Dataset & True Per-Category Stratified Split (`[exact]`):** All `2,285` DER records in UC-8a/8b `UNICODE_TABLE` (`records.der` SHA-256 `f3b8819b42e2...`), partitioned via Hamilton largest-remainder per-category quota allocation across all 24 present `General_Category` buckets into **`1,828` train / `228` val / `229` held-out test** (`strictly_disjoint = true`, `per_category_stratified = true`, `split_sha256 = 0bdfcdc0ddb7cfebdd15839834ced7081e21e6cf4dd30d326852045a31beff2a`), accounting for the exact `24` pinned Track 1 held-out characters inside their respective categories (`GC 2`: `37` test incl. `11` pinned; `GC 6`: `38` test incl. `13` pinned; `GC 22`: `31`; `GC 23`: `74`; `GC 26`: `1`).
- **BCIR Reference Oracles:** `relational_reference_loss` orthogonal floors computed verbatim by `bcir/hosted/training/providers.py`: **`val_228 = 0.209190`**, **`test_229 = 0.211484`**. Direct `LexicalHashProvider` oracle on `test_229`: standard prompt `R@1 = 99.13%`, unseen minimal paraphrase (no official Unicode name) `R@1 = 51.53%`.
- **Hyperparameters (`stage2b_slm5_relational_distill.json`):** `steps_frozen = 240`, `steps_joint = 260`, `batch = 32`, `lr_proj = 1.2e-3`, `lr_backbone = 5.0e-4`, `wd = 0.03`, `seed = 101`, `q8_group_size = 64` (`512 × 192` projection matrix `T_q^s`), balanced multi-term weights `w_gram = 10.0, w_xgram = 10.0, w_nce = 0.05, tau = 0.10`.
- **Mandatory End-to-End C11 + DER Verification (`[exact]`):** Every single one of the **`32` evaluated projections** was quantized via `bcir_native.quantize_q8`, executed through C11 `bcir_ai_q8_rows_dot_f64` -> unit L2 -> `embed_chunks.quantize_q15` -> C11 `bcir_ai_q15_topk` over all `2,285` records, and checked for canonical DER `LookupEnvelope` verification with zero `torch` imports on the lookup path. Result across all `32/32` evaluations: **`max_abs_fp64_err = 0.0`**, **`117,248/117,248`** Q15 elements bit-identical, **`229/229`** DER envelopes verified, **`zero_torch_lookup_verified = true`**.

### 5.2 Complete 5-Arm / 32-Evaluation SLM-5 Distillation Ladder (`test_229`, `2,285` DER Records)

| Arm (`ckpt_sha[:12]`) | Method | `test_229` Gram Loss (`vs Ref`) | Pearson `r` | `mean(\|off\|)` (`<0.95`) | Pos Cos | R@1 | R@5 | **R@10** | MRR@10 | **GC Top-1** | `T1-24` R@5 / R@10 / GC | Min-Para GC |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|---:|
| `R1-OPT-B1` (`2d400f6a0ae3`) | `track1_ridge48_last` | `0.22322` (`1.06×`) | `-0.003` | `0.912` (PASS) | `0.582` | `0.4%` | `0.9%` | `2.2%` | `0.007` | `22.3%` | `0.0% / 0.0% / 62.5%` | — |
| `R1-OPT-B1` | `frozen_ridge1828_last` | `0.19566` (`0.93×`) | `0.317` | `0.886` (PASS) | `0.718` | `3.1%` | `10.5%` | `14.8%` | `0.060` | `63.8%` | `8.3% / 12.5% / 79.2%` | — |
| `R1-OPT-B1` | `frozen_ridge1828_mean` | `0.17480` (`0.83×`) | `0.400` | `0.861` (PASS) | `0.729` | `0.4%` | `3.9%` | `7.9%` | `0.020` | `70.7%` | `4.2% / 12.5% / 91.7%` | `20.1%` |
| `R1-OPT-B1` | `frozen_pure_relgram_unaligned` | `0.08402` (`0.40×`) | `0.150` | `0.595` (PASS) | `-0.012` | `0.0%` | `0.0%` | `0.0%` | `0.000` | `14.4%` | `0.0% / 0.0% / 33.3%` | — |
| `R1-OPT-B1` | `frozen_pure_relgram_procrustes` | `0.08407` (`0.40×`) | `0.150` | `0.596` (PASS) | `0.615` | `0.4%` | `2.2%` | `3.9%` | `0.014` | `35.4%` | `0.0% / 4.2% / 29.2%` | `12.2%` |
| `R1-OPT-B1` | `frozen_relgram_xgram_nce` | `0.04378` (`0.21×`) | `0.357` | `0.549` (PASS) | `0.615` | `0.9%` | `7.0%` | `10.9%` | `0.031` | `65.1%` | `12.5% / 29.2% / 62.5%` | `17.0%` |
| `R1-OPT-B1` | `joint_pure_relgram_procrustes` | `0.02315` (`0.11×`) | `0.615` | `0.496` (PASS) | `0.680` | `0.4%` | `3.9%` | `7.0%` | `0.018` | `70.7%` | `8.3% / 20.8% / 100.0%` | `18.3%` |
| `R1-OPT-B1` | `joint_relgram_xgram_nce` | `0.01461` (`0.07×`) | `0.709` | `0.493` (PASS) | `0.678` | `0.9%` | `4.4%` | `9.6%` | `0.027` | `82.5%` | `4.2% / 8.3% / 100.0%` | `44.1%` |
| `R1-SLM-UC` (`c138d83e86da`) | `track1_ridge48_last` | `0.27231` (`1.29×`) | `0.058` | `0.967` (**FAIL**) | `0.584` | `0.0%` | `0.0%` | `0.9%` | `0.001` | `16.6%` | `0.0% / 0.0% / 54.2%` | — |
| `R1-SLM-UC` | `frozen_ridge1828_last` | `0.23502` (`1.11×`) | `0.319` | `0.930` (PASS) | `0.702` | `0.4%` | `1.3%` | `2.6%` | `0.009` | `43.7%` | `0.0% / 0.0% / 45.8%` | — |
| `R1-SLM-UC` | `frozen_ridge1828_mean` | `0.17139` (`0.81×`) | `0.515` | `0.856` (PASS) | `0.731` | `0.9%` | `4.8%` | `6.1%` | `0.022` | `70.7%` | `4.2% / 4.2% / 87.5%` | `3.1%` |
| `R1-SLM-UC` | `frozen_pure_relgram_unaligned` | `0.08403` (`0.40×`) | `0.298` | `0.585` (PASS) | `-0.009` | `0.0%` | `0.0%` | `0.0%` | `0.000` | `29.3%` | `0.0% / 0.0% / 0.0%` | — |
| `R1-SLM-UC` | `frozen_pure_relgram_procrustes` | `0.08406` (`0.40×`) | `0.299` | `0.584` (PASS) | `0.632` | `0.4%` | `1.8%` | `3.9%` | `0.011` | `49.3%` | `0.0% / 4.2% / 66.7%` | `7.4%` |
| `R1-SLM-UC` | `frozen_relgram_xgram_nce` | `0.05390` (`0.25×`) | `0.444` | `0.554` (PASS) | `0.610` | `0.0%` | `4.4%` | `10.0%` | `0.021` | `59.8%` | `4.2% / 12.5% / 75.0%` | `10.9%` |
| `R1-SLM-UC` | `joint_pure_relgram_procrustes` | `0.02204` (`0.10×`) | `0.643` | `0.490` (PASS) | `0.684` | `0.0%` | `2.6%` | `7.0%` | `0.014` | `75.5%` | `0.0% / 8.3% / 100.0%` | `7.4%` |
| `R1-SLM-UC` | `joint_relgram_xgram_nce` | `0.01745` (`0.08×`) | `0.719` | `0.487` (PASS) | `0.674` | `1.3%` | `2.6%` | `7.4%` | `0.024` | `83.8%` | `4.2% / 8.3% / 100.0%` | `43.7%` |
| `R1-HYBRID-H1-UC` (`a65bf03bea2d`) | `track1_ridge48_last` | `0.21961` (`1.04×`) | `0.015` | `0.895` (PASS) | `0.572` | `0.0%` | `0.0%` | `0.4%` | `0.001` | `16.6%` | `0.0% / 0.0% / 58.3%` | — |
| `R1-HYBRID-H1-UC` | `frozen_ridge1828_last` | `0.17224` (`0.81×`) | `0.388` | `0.857` (PASS) | `0.723` | `1.8%` | `9.6%` | `15.3%` | `0.051` | `60.7%` | `4.2% / 12.5% / 66.7%` | — |
| `R1-HYBRID-H1-UC` | `frozen_ridge1828_mean` | `0.16096` (`0.76×`) | `0.515` | `0.844` (PASS) | `0.739` | `0.9%` | `6.1%` | `10.5%` | `0.031` | `72.9%` | `0.0% / 8.3% / 100.0%` | `27.5%` |
| `R1-HYBRID-H1-UC` | `frozen_pure_relgram_unaligned` | `0.07224` (`0.34×`) | `0.297` | `0.553` (PASS) | `0.023` | `0.0%` | `0.0%` | `0.4%` | `0.001` | `16.6%` | `0.0% / 0.0% / 0.0%` | — |
| `R1-HYBRID-H1-UC` | `frozen_pure_relgram_procrustes` | `0.07223` (`0.34×`) | `0.297` | `0.551` (PASS) | `0.631` | `0.9%` | `2.2%` | `3.9%` | `0.015` | `45.0%` | `0.0% / 0.0% / 54.2%` | `28.8%` |
| `R1-HYBRID-H1-UC` | `frozen_relgram_xgram_nce` | `0.04463` (`0.21×`) | `0.472` | `0.531` (PASS) | `0.618` | `1.8%` | `6.6%` | `9.6%` | `0.037` | `71.6%` | `8.3% / 8.3% / 91.7%` | `31.0%` |
| `R1-HYBRID-H1-UC` | `joint_pure_relgram_procrustes` | `0.02438` (`0.12×`) | `0.638` | `0.486` (PASS) | `0.686` | `0.4%` | `4.4%` | `8.3%` | `0.023` | `69.0%` | `0.0% / 12.5% / 100.0%` | `5.7%` |
| `R1-HYBRID-H1-UC` | `joint_relgram_xgram_nce` | `0.01476` (`0.07×`) | `0.726` | `0.476` (PASS) | `0.677` | `1.3%` | `5.7%` | `13.5%` | `0.040` | `86.0%` | `4.2% / 16.7% / 100.0%` | `35.8%` |
| `R1-SLM-UC-SFT` (`9fc7e1982d58`) | `track1_ridge48_last` | `0.10174` (`0.48×`) | `0.141` | `0.709` (PASS) | `0.492` | `0.4%` | `0.9%` | `2.2%` | `0.008` | `18.3%` | `0.0% / 0.0% / 50.0%` | — |
| `R1-SLM-UC-SFT` | `frozen_ridge1828_last` | `0.13095` (`0.62×`) | `0.564` | `0.803` (PASS) | `0.741` | `0.9%` | `7.0%` | `14.8%` | `0.041` | `73.8%` | `12.5% / 16.7% / 79.2%` | — |
| `R1-SLM-UC-SFT` | `frozen_ridge1828_mean` | `0.11090` (`0.52×`) | `0.636` | `0.775` (PASS) | `0.764` | `2.6%` | `14.4%` | `24.0%` | `0.078` | `86.5%` | `16.7% / 29.2% / 100.0%` | `36.2%` |
| `R1-SLM-UC-SFT` | `joint_relgram_xgram_nce` | **`0.00938`** (**`0.04×`**) | `0.748` | **`0.467`** (PASS) | `0.704` | **`4.4%`** | `17.5%` | **`31.0%`** | `0.102` | **`92.1%`** | `16.7% / 41.7% / 100.0%` | **`66.4%`** |
| `R1-HYBRID-H1-UC-SFT` (`8b23ae9d5233`) | `track1_ridge48_last` | `0.16180` (`0.77×`) | `0.095` | `0.837` (PASS) | `0.550` | `0.4%` | `1.3%` | `2.6%` | `0.010` | `21.0%` | `0.0% / 8.3% / 70.8%` | — |
| `R1-HYBRID-H1-UC-SFT` | `frozen_ridge1828_last` | `0.11250` (`0.53×`) | `0.564` | `0.777` (PASS) | `0.747` | `3.9%` | `18.3%` | `31.4%` | `0.109` | `75.5%` | **`29.2% / 54.2%`** `/ 75.0%` | — |
| `R1-HYBRID-H1-UC-SFT` | `frozen_ridge1828_mean` | `0.10504` (`0.50×`) | `0.646` | `0.765` (PASS) | `0.768` | **`4.4%`** | `16.2%` | `28.4%` | `0.099` | `86.5%` | `25.0% / 41.7% / 100.0%` | `34.9%` |
| `R1-HYBRID-H1-UC-SFT` | `joint_relgram_xgram_nce` | **`0.00815`** (**`0.04×`**) | **`0.777`** | `0.475` (PASS) | `0.710` | `3.5%` | **`22.3%`** | **`38.4%`** | **`0.126`** | **`90.4%`** | **`29.2% / 41.7% / 100.0%`** | `40.6%` |

### 5.3 Key Stage 1B-B Discoveries

1. **Track 1 `ridge48_last` failed BCIR's orthogonal reference floor on all 3 base arms** (`1.04×–1.29×` ref), and `R1-SLM-UC` violated BCIR's collapse guard (`mean(|off_diag|) = 0.967 >= 0.95`, `R@10 = 0.9%`, `GC = 16.6%`).
2. **Empirical proof of `O(D)` rotational invariance + train-only orthogonal Procrustes `Q*`:** Because `relational_gram_loss(E Q) = relational_gram_loss(E)` for any `Q ∈ O(D)`, pure RelGram achieves low Gram loss (`0.0722–0.0840`) while leaving `E` rotated arbitrarily relative to the frozen `UNICODE_TABLE` space (mean positive cosine `-0.012..+0.023`, `R@10 = 0.0%–0.4%`, `GC = 14.4%–29.3%`). Applying train-only orthogonal Procrustes `Q*` (`W <- Q*^T W`) preserves `relational_gram_loss` to within `<= 0.00004` Q8 rounding across all 3 base arms while raising mean positive cosine to `0.615–0.632`, rescuing `R@10` from `0.0%–0.4%` to `3.9%` and `GC Top-1` from `14.4%–29.3%` to `35.4%–49.3%`.
3. **Major Stage 1B-A × Stage 1B-B representation de-collapse synergy:** Answer-span-masked retrieval SFT de-collapsed the backbone hidden representations before a single SLM-5 step was taken (`R1-SLM-UC` `track1_ridge48_last` `off_diag: 0.967 -> 0.709`, `gram: 0.272 -> 0.102`). With that cleaner representation geometry, joint `RelGram + CrossGram + InfoNCE` cuts `relational_gram_loss` in half again (`0.0148–0.0175 -> 0.0082–0.0094`, **`0.04×` ref**):
   - **`R1-HYBRID-H1-UC-SFT`** achieves the lowest Gram loss (**`0.00815`**, `26.9×` below base Track 1), highest Pearson correlation (**`r = 0.777`**), and highest held-out exact retrieval (**`R@5 = 22.3%`, `R@10 = 38.4%`, `MRR@10 = 0.126`, `GC = 90.4%`, `T1-24 R@5 = 29.2% / GC = 100.0%`**) while retaining **`7.60×` smaller 4K context state**.
   - **`R1-SLM-UC-SFT`** achieves the highest General Category Top-1 (**`GC = 92.1%`**, `gram = 0.00938`, **`29.0×` below Track 1**, `R@1 = 4.4%`, `R@10 = 31.0%` = `35.6×` Track 1) and the strongest unseen minimal-paraphrase transfer (**`GC = 66.4%`** without official Unicode names, outperforming the `51.5%` direct lexical R@1 oracle on category recovery).

---

## 6. Recommended Next Prerequisite Before Staged `prealign`

Track 1B closes the SLM-5 distillation prerequisite and proves the causal efficacy of answer-span-masked retrieval SFT, leaving one cleanly isolated prerequisite before entering staged `prealign` (`SLM_ROADMAP.md` §5):

- **Induction-Head Pre-Training Depth Gate:** Pre-train matched `R1` (`~5.4M`, full GQA `R1-SLM-UC` and 3:1 hybrid `R1-HYBRID-H1-UC`, plus `R1-OPT-B1` control) beyond PR #243's `2.4M`-token pre-training budget (`>= 20M–50M` tokens, or an induction-enriched pre-training mix with variable-offset repeated spans from step 0) until a frozen-backbone copy-circuit probe confirms 2-layer content-matching induction heads have emerged. Then replay the exact Track 1B Stage 1B-A answer-span-masked SFT + Stage 1B-B SLM-5 pipeline to clear `Fact16 >= 12/16` (`>= 75%`) uncalibrated flips with `0` unauthorized reads before opening staged `prealign`.

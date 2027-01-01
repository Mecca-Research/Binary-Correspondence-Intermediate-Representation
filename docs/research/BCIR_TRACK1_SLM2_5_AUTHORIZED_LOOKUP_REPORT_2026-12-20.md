# BCIR Track 1 Evaluation Report: Source-Authorized Priced Lookup (SLM-2..SLM-5) With Verified Unicode Fallback, Transfer Topologies, and Counterfactual Controls (Pre-`prealign`)

- **Date:** 2026-12-20
- **BCIR Baseline:** `origin/main` (`1b2f645b`, including UC-8b PR #846/#850 and offline `sources.Registry` PR #851; zero edits to stable `runtime/c/`, `DecoderSpec`, `bcir/kbcir/`, or open PR #853)
- **Companion Archive:** [`Mecca-Research/Modular-AI` PR #245](https://github.com/Mecca-Research/Modular-AI/pull/245), commit `4651f6c836130ceb3eed70f6955fae4fc9ff1e66` (`BCIR Model Training/bcir-track1-slm2-5-authorized-lookup-study/`, `MANIFEST.json` SHA-256 `4f657a02d7f7564c371e4d7973833695f87fa5db7f639a62744f28be3ee407fe`, `23/23` files verified, `bad = 0`)
- **Single Frozen Engine Binary (`bcir_track1_engine`):** `29c80e962bf021539bcce7ce6b54ce159d4e2036519c1ba762d71af2ade67b37` (`gcc -std=c11 -O3 -march=native -ffp-contract=off -Wall -Wextra -Werror`; shared identically across `track1_engine_gradcheck.json`, `stage1_slm2_5_conformance.json`, `stage2_track1_frozen_lookup.json`, and `stage2b_track1_retrieval_transfer.json`)
- **UC-8b Generation Pin:** `g-10d1b427d12456d1` (`unicode.bin` SHA-256 `043430c6f58cdadec68f45e4931f415530ceb4bf2cde7659c695f4ea99f7c1fc`, `records.der` SHA-256 `f3b8819b42e2265fe2dd4ae16fce8694538acdf483df394c00a7a818cf257d8a`)
- **Host Hardware:** 2-core Intel Xeon Haswell-EP @ 2.3 GHz (AVX2/FMA/F16C/PCLMULQDQ, no AVX-512/AMX), 7.8 GiB RAM, Ubuntu 24.04 (measurements labeled `[wall, indicative]` for host timings and `[exact]` for integer/DER/SHA-256 witnesses)

---

## 1. Scope & Motivation

This report documents the empirical **Track 1 (SLM-2 through SLM-5)** gate run **strictly before staged `prealign`** (zero curriculum stages, zero SLM-1 control tokens, zero training on `records.der` labels), directly implementing the contracts in [`training/SLM_ROADMAP.md`](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/SLM_ROADMAP.md) §§2.3–2.10 against BCIR's live modules:

- **SLM-2 (Legality-First Priced Lookup & `Theta` Coupling):** Append-only extension of `training/tools/plan.py` (`LEGALITY_RULES` + 6 rules: `binding`, `space`, `generation`, `bounds`, `fanout`, `engine`), Q8 `theta_factor(Theta)` scaling via `CostVector.couple` (`bcir/kbcir/cost.py`), and live admission/clock revalidation over `training/tools/db/sources.py` (`Registry`) and `training/tools/catalog.py` before any search backend executes (including `want_text=False`).
- **SLM-3 (Sharded Exact Q15 Search & Two-Space Fusion):** Multi-shard invocation of C11 `bcir_ai_q15_topk` (`training/tools/bcir_native.py`) across `<= 65,536`-row shards with exact `uint64` tie-breaking merge, two-space `cascade(b=8)` / `sum` fusion, and C11 `bcir_ai_q8_rows_dot_f64` execution for unprotected `require_exact=False` Q8 plans.
- **SLM-4 (Canonical DER `LookupEnvelope`):** Append-only extension of `BCIR-Unicode` (`bcir/asn1/unicode_record.py`, OID `1.3.6.1.4.1.62596.5`), canonical DER out, BER in (Laws A1–A5), pinning `unicodeGeneration`, `unicodeImageSha`, `sourceRegistryHead`, `catalogManifestSha`, `embeddingSetSha` (single-space digest or ordered SHA-256 commitment over all participating fusion spaces), optional `projectionSha`, every candidate's legality/cost vector, and returned `(rowIndex, distance)` hits.
- **SLM-5 (Frozen `BCIRQ8` Hidden-State Query Projection):** Real final-layer hidden states from frozen checkpoints projected through C11 `bcir_ai_q8_rows_dot_f64` -> unit L2 -> `embed_chunks.quantize_q15` into BCIR's `2,285`-record DER `UNICODE_TABLE`.
- **Correct Unicode Fallback & Reversible Unsupported-Span Coverage:** `partial_utf8` raw-byte and 34-partial-BPE live causal scalar reassembly (`E2 88 + 89 -> U+2209 ∉`), matched permuted live fallback on `SLM-UC-Shuf`, BCIR `unicode_normalize.nfc_lf` (never host `unicodedata`), and explicit reversible unsupported-span coverage flags replacing destructive Latin-only paragraph dropping.
- **Transfer Topology & Mandatory Counterfactual Controls:** Full `L=4`/`L=8` mixer preservation across all 6 R1 (`~5.4M`) and 3 R2 (`~13.0M`) frozen checkpoints from Modular-AI PR #243 (`Stage 2A`) plus a matched `+102.4K`-token disjoint retrieval-conditioned continuation across all 6 R1 topologies (`Stage 2B`), evaluated under `no_lookup` vs `exact_lookup` vs length-matched `shuffled_lookup` with query-group UTF-8 byte-denominator parity (`TRK2`), counterfactual `H1-vs-H2` fixed-weight fact updates, pre- and post-revocation enterprise/link authorization checks, balanced 6-order latency replay, and isolated post-exec `VmHWM` peak RSS.

---

## 2. Executive Gate Verdict

| Track 1 Component | Status | Key Verified Evidence |
|---|---|---|
| **SLM-2 Legality, Pricing, `Theta` Coupling & `sources.Registry`** | **PASS (`[exact]`)** | 6/6 isolated rules refused (`0` bytes read); `cool == hot == mem_bound` legality bit-identical; 4 zero axes (`fabric`, `sync`, `reliability`, `security`) strictly `0`; 1,000× cheaper illegal `q8` refused under `protected=True` while unprotected `require_exact=False` executes real C11 `q8` on single-space and `cascade`; missing `live_registry_head`, spoofed old heads, time-bound stale/expired admissions (`t=75`/`125`), and forged row masks (`want_text=False`) all refused under `generation` before search (`0` bytes read). |
| **SLM-3 Sharded C11 `bcir_ai_q15_topk` & Fusion** | **PASS (`[exact]` + `[wall]`)** | 100% bit-identical to pure-Python `uint64` reference across `N ∈ {65,535, 65,536, 65,537, 131,073}` (`1..3` shards); **`64.92×`** speedup at `65,536` and **`69.53×`** at `131,073` on Haswell-EP; `cascade(8)` @ `65,537` exact; `sum(|E|=1024)` legal & exact; `sum(|E|=1025)` native refused (`fanout`), reference legal. |
| **SLM-4 Canonical DER `LookupEnvelope`** | **PASS (`[exact]`)** | `1,273 B` single-space and `1,277 B` two-space `cascade` DER extending `BCIR-Unicode` (`OID 1.3.6.1.4.1.62596.5`, decoding all `2,285` existing UC-8a records alongside envelopes); byte-identical replay; BER→DER canonicalized (Laws A1–A5); **10/10** tamper & pin-substitution attacks refused (including swapped second space, reversed space order, and single-space pin against fusion envelope). |
| **SLM-5 Frozen `BCIRQ8` Query Projection** | **PASS (`[exact]`)** | Real frozen `R1-OPT-B1` hidden states (`d=192`) via C11 `bcir_ai_q8_rows_dot_f64`: **`max_abs_fp64_err = 0.000e+00`**, **`4,096/4,096`** (Stage 1) and **`12,288/12,288`** (Stage 2A/2B) Q15 codes bit-identical; wrong-dim refused (`space`), wrong-digest refused (`generation`). |
| **Reversible Unsupported-Span Coverage Policy** | **PASS (`[exact]`)** | **`0.00%`** paragraph drop (100% byte-exact round-trip) vs **`18.37%`** byte loss (`171` paragraphs / `1,080,004 B` from only `453` non-Latin scalars) on 111 BCIR `docs/**/*.md` files and **`7.46%`** loss on 16 `GPT Data` `.md` files. |
| **Decoupled Offline RAG Retrieval & Zero-Leakage Guard** | **PASS (`[exact]`)** | 120-row Catalog (`96` authorized + `16` enterprise + `8` stale): **`Recall@1 = 100.0%`** (`48/48` RAG, `32/32` H1/H2 facts, `24/24` lexical `UNICODE_TABLE`), **`0` unauthorized hits**, **`0` unauthorized bytes read**; pre-revocation `admin_only` reads `4/4` enterprise rows (`Recall@1=100%`) and `agent_eval` reads `5/5` `src_link` rows at `H2`, dropping to `0` enterprise (`12/12` explicit abstentions) and `0` link rows (`0` leaks, `Registry.fetch` refused) at `H3` with **`4/4`** stale-head refusals; `17.84 ms/q` mean lookup latency (including pre-search clock revalidation). |
| **Causal Non-ASCII UC-8b Feature Gain (Stage 2B, Matched `890 B`)** | **PASS (`[measured]`)** | Aggregating complete target answers by query group (`1,182 B` ASCII + `890 B` non-ASCII = `2,072 B` verified bit-identical across `raw_bpe_v1` and `uc8b_scalar_bpe_v2`), `R1-HYBRID-H1-UC-RAG` (`5.874 BPB` non-ASCII; overall best `3.999 BPB` at `3.16 MiB` 4K state) and `R1-SLM-UC-RAG` (`5.928 BPB`) beat `R1-OPT-B1-RAG` (`5.945`), `R1-OPT-H1-RAG` (`6.000`), `R1-SLM-V2-NoFeat-RAG` (`6.043`), and matched permuted live-fallback **`R1-SLM-UC-Shuf-RAG` (`6.032`, `-0.158` / `-0.104 BPB` causal UC-8b gain)**. |
| **Model-Side `Initial offline RAG` Fixed-Weight Fact-Flip Gate** | **NOT YET MET (`[honest negative]`)** | All 9 frozen PR #243 checkpoints (Stage 2A) and all 6 post-continuation unmasked-LM checkpoints (Stage 2B, `+102.4K` tokens) scored **`0–1/16`** raw and **`0–2/16`** calibrated fixed-weight fact flips (`copy_shift ≈ -0.005..+0.010 BPB`), exposing a `-0.055 BPB` naive length artifact via counterfactual controls and identifying **answer-span-masked retrieval loss** + **relational-Gram distillation** as concrete prerequisites before staged `prealign`. |

---

## 3. Stage 1 — SLM-2..5 Conformance, Sharded Q15 Parity, and Reversible Unicode Span Audit

### 3.1 SLM-2 Isolated 6-Rule Fault Injection, Protected Freshness & `Theta` Coupling

Every appended legality rule was tripped individually (asserting `tripped_rules == [rule]`, zero collateral rules) and verified to refuse execution with `AccessSpy.total_bytes_read == 0`:

| Appended Rule | Isolated Fault Triggered | Execution Refused | Bytes Read Before Refusal |
|---|---|---:|---:|
| `binding` | Space `corpus_digest` disagrees with open catalog manifest | `true` | `0` |
| `space` | Query provider revision `wrong-rev-999` disagrees with space manifest `2` | `true` | `0` |
| `generation` | Space Unicode generation `g-0000000000000000` disagrees with request `g-10d1b427d12456d1` (plus protected `live_registry_head=None`, spoofed old head with `want_text=False`, and missing live `Registry` all refused before search) | `true` | `0` |
| `bounds` | `top_k = 1025` outside `[1, 1024]` (`BCIR_AI_MAX_TOP_K`) | `true` | `0` |
| `fanout` | Two-space `cascade(600) * top_k(2) = 1200 > 1024` | `true` | `0` |
| `engine` | Predicate requests unstored engine column `unbuilt_col` (plus `protected=True` refuses cheap `q8`) | `true` | `0` |

Under `Theta.cool()` (all 12 Q8 factors = `256`), `Theta.hot()` (`compute` factor = `416`, coupled compute `37,768 -> 61,373`), and `Theta.mem_bound()` (`memory` factor = `496`, coupled memory `6,150 -> 11,915`), the `(backend, materialize, legal, refusals)` tuple remained **100% identical**, and all four unmodeled axes (`fabric`, `sync`, `reliability`, `security`) remained strictly `0`.

### 3.2 SLM-3 Sharded C11 `bcir_ai_q15_topk` Boundary Parity & Fusion (`[exact]` + `[wall]`)

Tested across shard size `65,536` (`dim = 64`) with planted duplicate ties across shard boundaries (`row 0`, `65,535`, `65,536`, `131,072`):

| Rows (`N`) | Shards | Bit-Identical (`C11 == Py ref`) | Sparse Native (ms) | Sparse Py Ref (ms) | Dense 80% Native (ms) | Dense 80% Py Ref (ms) | Dense Speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `65,535` | `1` | `true` | `0.925` | `9.962` | — | — | — |
| `65,536` | `1` | `true` | `0.628` | `10.000` | `31.376` | `2036.797` | **`64.92×`** |
| `65,537` | `2` | `true` | `0.755` | `9.834` | — | — | — |
| `131,073` | `3` | `true` | `0.991` | `9.421` | `56.075` | `3898.984` | **`69.53×`** |

Two-space fusion parity: `cascade(b=8)` on `65,537` rows (`2` shards) matched bit-identically; `sum` at `|E| = 1024` was legal on both `native` and `reference` and matched bit-identically; `sum` at `|E| = 1025` was refused on `native` by rule `fanout` while remaining legal on `reference`. Two-space `cascade(2)` DER `LookupEnvelope` (`1,277 B`) binds an ordered SHA-256 commitment over all participating spaces (`embedding_set_commitment`) and refuses swapped second-space digests, reversed space order, and single-space pins (`10/10` total DER tamper/pin-substitution attacks refused).

### 3.3 Reversible Unsupported-Span Coverage Audit (`[exact]`)

Normalized strictly via BCIR's `unicode_normalize.nfc_lf` (never host `unicodedata`) against UC-8a's `2,285` DER Latin code points:

| Corpus | Files | NFC+LF Bytes | Paragraphs | Unsupported Scalars | Strict Latin Drop Loss | BCIR Reversible Span Drop | Missing-Script Breakdown |
|---|---:|---:|---:|---:|---:|---:|---|
| BCIR `docs/**/*.md` | `111` | `5,895,768` | `8,842` | `453` (`0.0077%`) | **`18.37%`** (`171` paras / `1,080,004 B`) | **`0.00%`** (`0` drops, byte-exact) | `314` Greek, `90` Math, `24` Arabic, `24` Other, `1` Emoji |
| Modular-AI `GPT Data` `.md` | `16` | `892,450` | `5,842` | `635` (`0.0718%`) | **`7.46%`** (`201` paras / `65,616 B`) | **`0.00%`** (`0` drops, byte-exact) | `277` Emoji, `180` Greek, `159` Other, `14` Math, `5` Han |
| Track 1 120-Row RAG Catalog | `1` | `27,562` | `120` | `66` (`0.241%`) | **`14.33%`** (`27` paras / `3,915 B`) | **`0.00%`** (`0` drops, byte-exact) | `40` Greek, `16` Cyrillic, `6` Math, `4` Other |

Across BCIR documentation, strict Latin-only paragraph filtering destroys **`2,384` valid bytes for every single unsupported Greek or math scalar**. Reversible coverage spans eliminate this distortion completely while keeping unsupported spans explicitly typed and replay-auditable.

---

## 4. Stage 2A — Zero-Shot Frozen PR #243 Checkpoints (All 9 R1 & R2 Topologies)

All 9 frozen checkpoints from Modular-AI PR #243 were verified on disk by 64-char SHA-256 prior to loading and evaluated on the identical 48-query multi-source RAG trace (`24` ASCII queries = `1,182 B` + `24` non-ASCII queries = `890 B`; exact scored UTF-8 target bytes = `2,072 B` verified bit-identical across every tokenizer, condition, and checkpoint via `TRK2` query-group aggregation; `prompt_tokens` matched to the single token between `exact_lookup` and `shuffled_lookup`, `5,634` vs `5,634` on `raw_bpe_v1`) and 16-fact `H1 -> H2` update suite:

| Checkpoint | SHA-256 (`[:12]`) | `no_lookup` BPB | `shuffled` BPB | `exact` BPB | Δ(`exact−shuf`) | ASCII `exact` BPB (`1,182 B`) | Non-ASCII `exact` BPB (`890 B`) | Top-1 (`no→exact`) | Fact Flip (`raw/cal`) | Copy Shift (BPB) | 4K State |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `R1-OPT-B1` | `2d400f6a0ae3` | `4.559` | `4.561` | `4.561` | `+0.000` | `2.734` | `6.988` | `3.1% → 3.1%` | `1/16 / 0/16` | `-0.0013` | `24.00 MiB` |
| `R1-OPT-H1` | `af01f778169b` | `4.663` | `4.659` | `4.657` | `-0.003` | `2.825` | `7.088` | `4.5% → 4.5%` | `0/16 / 2/16` | `+0.0055` | `3.16 MiB` |
| `R1-SLM-V2-NoFeat` | `e64cd9da9b2a` | `4.523` | `4.537` | `4.510` | `-0.027` | `2.733` | `6.869` | `4.6% → 5.3%` | `0/16 / 2/16` | `-0.0011` | `24.00 MiB` |
| `R1-SLM-UC-Shuf` | `25bfb4f32e0e` | `4.562` | `4.567` | `4.562` | `-0.006` | `2.762` | `6.952` | `5.8% → 6.0%` | `0/16 / 2/16` | `+0.0007` | `24.00 MiB` |
| `R1-SLM-UC` | `c138d83e86da` | `4.539` | `4.537` | `4.540` | `+0.003` | `2.746` | `6.921` | `3.4% → 3.7%` | `0/16 / 1/16` | `-0.0004` | `24.00 MiB` |
| `R1-HYBRID-H1-UC` | `a65bf03bea2d` | `4.438` | `4.437` | `4.436` | `-0.001` | `2.725` | `6.708` | `4.7% → 4.7%` | `0/16 / 1/16` | `+0.0005` | `3.16 MiB` |
| `R2-OPT-H1` | `a341644b3998` | `4.694` | `4.692` | `4.690` | `-0.002` | `2.830` | `7.161` | `5.7% → 5.7%` | `0/16 / 0/16` | `+0.0008` | `5.26 MiB` |
| `R2-SLM-UC` | `2dc2b10c0689` | `4.505` | `4.496` | `4.499` | `+0.003` | `2.793` | `6.766` | `4.4% → 4.5%` | `0/16 / 1/16` | `-0.0013` | `40.00 MiB` |
| `R2-HYBRID-H1-UC` | `03c92be984ac` | `4.629` | `4.632` | `4.630` | `-0.001` | `2.788` | `7.077` | `5.3% → 5.4%` | `0/16 / 1/16` | `+0.0002` | `5.26 MiB` |

### 4.1 Critical Experimental-Control Finding: Exposure of the Naive Length/Format Artifact

On frozen `R1-OPT-B1` in the 16-fact update test, comparing only `no_lookup` against `exact_lookup` showed an apparent improvement of **`-0.058 BPB`** on `V1` (`6.856 -> 6.799`) and **`-0.052 BPB`** on `V2` (`6.115 -> 6.064`). Our counterfactual `H1-vs-H2` control revealed that feeding the **wrong revision** produced the identical BPB (`H2 -> V1 = 6.798 BPB`, `H1 -> V2 = 6.061 BPB`; signed copy shift `= -0.0013 BPB`). Without length-matched `shuffled_lookup` and counterfactual revision swaps, a RAG benchmark would misclassify prompt-length/format conditioning as grounded retrieval copying.

---

## 5. Stage 2B — Matched Retrieval-Conditioned Continuation Across All 6 R1 Topologies (`+102.4K` Disjoint Tokens, Pre-`prealign`)

To test whether exposing the 6 R1 topologies to strictly disjoint retrieval-formatted spans (`160` steps, `B=4, T=160` = `102,400` tokens, `lr=2.5e-3`, `wd=0.05`, `seed=101`; `40%` disjoint BCIR doc `SRC/Q/A` + `40%` disjoint synthetic ASCII/Unicode KV records with 2-record distractors + `20%` general `train.txt` retention; zero test entity/target overlap verified; zero `prealign` stages or control tokens) crosses the retrieval-copy threshold, all 6 post-continuation checkpoints were SHA-256-verified and re-evaluated on the exact Stage 2A test suites with identical validation sampling (`12/8/8/8/8` batches shared by `--mode lm` and `--mode eval-ckpt`):

| Post-Cont Arm (`~5.4M`) | SHA-256 (`[:12]`) | `no_lookup` BPB | `shuffled` BPB | `exact` BPB | Δ(`exact−shuf`) | Non-ASCII `shuf→exact` (`890 B`) | Fact H1/H2 Top-1% | Fact Flip (`raw/cal`) | Copy Shift (BPB) | `val_tech` BPB | `val_gen` BPB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `R1-OPT-B1-RAG` | `e085d3d0e15e` | `4.054` | `4.037` | `4.029` | `-0.008` | `5.954 → 5.945` | `9.1% / 9.4%` | `0/16 / 0/16` | `+0.0021` | `3.338` | `3.258` |
| `R1-OPT-H1-RAG` | `53cf44d7bc25` | `4.083` | `4.082` | `4.080` | `-0.002` | `6.005 → 6.000` | `6.8% / 5.5%` | `0/16 / 1/16` | `+0.0002` | `3.314` | `3.280` |
| `R1-SLM-V2-NoFeat-RAG` | `c1d14e4dc015` | `4.111` | `4.112` | `4.087` | **`-0.024`** | `6.082 → 6.043` | `12.9% / 12.0%` | `0/16 / 1/16` | `+0.0100` | `3.237` | `3.208` |
| `R1-SLM-UC-Shuf-RAG` | `de3481515c9c` | `4.092` | `4.089` | `4.076` | `-0.013` | `6.057 → 6.032` | `11.4% / 9.6%` | `0/16 / 0/16` | `-0.0022` | `3.214` | `3.223` |
| `R1-SLM-UC-RAG` | `3f824b4dd130` | `4.034` | `4.036` | `4.041` | `+0.004` | `5.914 → 5.928` | **`13.6% / 12.0%`** | `0/16 / 0/16` | `-0.0050` | `3.189` | **`3.191`** |
| `R1-HYBRID-H1-UC-RAG` | `d80f638ccdb1` | `3.998` | `3.998` | **`3.999`** | `+0.001` | `5.873 →` **`5.874`** | `9.8% / 10.4%` | `0/16 / 1/16` | `-0.0003` | **`3.187`** | `3.197` |

### 5.1 What Stage 2B Proved

1. **Causal Non-ASCII UC-8b Feature Gain Under Identical Query-Group Byte Denominators:** Aggregating the complete target answers of all 24 unseen non-ASCII RAG queries (`890 B` verified identical across `raw_bpe_v1` and `uc8b_scalar_bpe_v2`), true UC-8b + `partial_utf8` live fallback (`R1-HYBRID-H1-UC-RAG` `5.874 BPB`, `R1-SLM-UC-RAG` `5.928 BPB`) outperformed `raw_bpe_v1` (`OPT-B1` `5.945`, `OPT-H1` `6.000`), tokenizer-only `SLM-V2-NoFeat` (`6.043`, `-0.169` / `-0.115 BPB`), and matched permuted live-fallback `SLM-UC-Shuf` (`6.032`, **`-0.158` / `-0.104 BPB` causal feature gain**).
2. **Transfer Topology Tradeoff (`R1-HYBRID-H1-UC-RAG` vs `R1-SLM-UC-RAG` / `R1-OPT-B1-RAG`):** `R1-HYBRID-H1-UC-RAG` achieved the **lowest overall RAG exact-byte BPB (`3.999`)**, lowest non-ASCII query-group BPB (`5.874`), and lowest `val_tech` (`3.187`), while maintaining **`7.6×` smaller 4K context state** (`3.16 MiB` vs `24.00 MiB`) and **`-21%` to `-22%` lower RAG forward latency** (Section 6). However, on earliest `exact_lookup vs shuffled_lookup` copy separation, pure GQA (`R1-SLM-V2-NoFeat-RAG` `-0.024 BPB`, `R1-OPT-B1-RAG` `-0.008 BPB`) led the 3:1 hybrids (`-0.002` / `+0.001 BPB`).
3. **Diagnostic Cause of `0–1/16` OOD Fixed-Weight Fact Flips:** On an in-format synthetic record (`TRN-Node-001`), `R1-OPT-B1-RAG` showed an emerging `-0.183 BPB` copy preference (`6.339` matched vs `6.522` counterfactual), confirming the gradient path works—but unmasked next-token LM spent `~96%` of loss tokens on prompt boilerplate and randomly sliced `~40%` of `SRC:` headers. Achieving reliable OOD fixed-weight fact flipping (`>= 12/16`) requires **example-aligned, answer-span-masked retrieval-augmented loss (`SLM_ROADMAP.md` §5 phase 3)** rather than unmasked random-offset LM continuation.

---

## 6. SLM-5 Frozen `BCIRQ8` `UNICODE_TABLE` Lookup & Balanced 6-Order Latency Replay

### 6.1 SLM-5 End-to-End `UNICODE_TABLE` (`2,285` DER Records, `n = 24` Disjoint Held-Out Characters)

| Query Path | `bcir_ai_q8_rows_dot_f64` Max FP64 Err | Q15 Bit-Exact | DER Envelopes | Exact Code-Point R@1 | Exact Code-Point R@5 | Exact Code-Point R@10 | UCD `General_Category` Top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frozen `R1-OPT-B1` Q8 Proj (`a48f5111...`) | `0.000e+00` | `12,288/12,288` | `24/24` | `0.0%` | `0.0%` | `0.0%` | `62.5%` |
| Post-Cont `R1-OPT-B1-RAG` Q8 Proj (`ca9bba0d...`) | `0.000e+00` | `12,288/12,288` | `24/24` | `0.0%` | **`12.5%`** | **`29.2%`** | **`83.3%`** |
| Direct Lexical Q15 Query (Reference) | — | `exact` | `24/24` | `100.0%` | `100.0%` | `100.0%` | `100.0%` |

Even a ridge-fit `T_q^s` on `48` calibration characters recovers `83.3%` UCD `General_Category` Top-1 (`29.2%` exact Recall@10) with zero numeric drift from C11 `bcir_ai_q8_rows_dot_f64`; bridging to `>80%` exact Recall@1 requires BCIR's `train_embedding_distillation` (relational-Gram distillation over `UNICODE_TABLE`).

### 6.2 Balanced 6-Order Uncontended Latency Replay & Isolated Post-Exec Peak RSS (`[wall, indicative]`)

Decoupled SLM-2..4 lookup pipeline mean latency across 48 queries: **`17.835 ms/query`** (`2.491 ms` `Registry.admit` + `11.090 ms` SLM-2/3 clock revalidation + Q15 + `Registry.fetch` + `4.254 ms` DER encode/verify). Median model `eval-windows` latency across all 6 permutations of `(no_lookup, exact_lookup, shuffled_lookup)` on 2-core Haswell-EP, with isolated child-process peak memory measured via Linux `/proc/self/status` `VmHWM` (reset at `execve()`):

| Checkpoint | `no_lookup` (ms/q) | `exact_lookup` (ms/q) | `shuffled_lookup` (ms/q) | End-to-End `exact` (ms/q) | Post-Exec `VmHWM` RSS (MiB) | 4K Context State (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| `R1-OPT-B1` | `17.118` | `38.732` | `38.597` | `56.57` | `76.07` | `24.00` |
| `R1-OPT-H1` | `13.911` | `30.197` | `30.254` | `48.03` | `76.01` | `3.16` |
| `R1-SLM-UC` | `15.823` | `39.017` | `38.343` | `56.85` | `74.70` | `24.00` |
| `R1-HYBRID-H1-UC` | `13.726` | **`31.126`** | `30.303` | **`48.96`** | **`74.63`** | `3.16` |
| `R2-SLM-UC` | `33.875` | `79.005` | `78.689` | `96.84` | `128.71` | `40.00` |
| `R2-HYBRID-H1-UC` | `26.918` | **`59.981`** | `60.301` | **`77.82`** | **`128.34`** | `5.26` |

---

## 7. Next Actionable Prerequisites Before Staged `prealign`

The Track 1 data plane (`SLM-2..5` legality, pricing, `Theta` coupling, sharded Q15, canonical DER `LookupEnvelope`, `sources.Registry` zero-leakage guard, frozen Q8 projection, and reversible unsupported-span coverage) is **verified and ready**. Before advancing to staged `prealign`, Track 1B should close the two measured model-side gaps under the exact same counterfactual controls:

1. **Answer-Span-Masked Retrieval-Augmented Loss (`SLM_ROADMAP.md` §5 phase 3):** Pack complete `(SRC, Q, A)` windows with zero mid-record truncation and apply the LM cross-entropy mask to the grounded answer span (`A:`) plus a small general-retention fraction, comparing full GQA (`OPT-B1`, `SLM-UC`) vs 3:1 hybrid (`OPT-H1`, `HYBRID-H1-UC`) until fixed-weight fact-flip accuracy crosses `>= 12/16` (`>= 75%`) with **negative `ΔBPB(exact − shuffled)`** (i.e., `exact_lookup` strictly lower BPB than length-matched `shuffled_lookup`) on both ASCII and non-ASCII targets.
2. **Relational-Gram Distillation for SLM-5 (`train_embedding_distillation`):** Distill `T_q^s` (`BCIRQ8`) over all `2,285` `UNICODE_TABLE` records (disjoint train/val split) to raise held-out exact code-point Recall@5 from `12.5%` toward lexical parity while keeping `max_abs_fp64_err == 0.0` and `0` unauthorized reads.

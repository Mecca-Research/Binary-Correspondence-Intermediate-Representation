# BCIR Track 1 Evaluation Report: Source-Authorized Priced Lookup (SLM-2..SLM-5) With Verified Unicode Fallback, Transfer Topologies, and Counterfactual Controls (Pre-`prealign`)

- **Date:** 2026-12-20
- **BCIR Baseline:** `origin/main` (`1b2f645b`, including UC-8b PR #846/#850 and offline `sources.Registry` PR #851; zero edits to stable `runtime/c/`, `DecoderSpec`, `bcir/kbcir/`, or open PR #853)
- **Companion Archive:** [`Mecca-Research/Modular-AI` PR #245](https://github.com/Mecca-Research/Modular-AI/pull/245), commit `99e69fde32053f3a57fcb0d560eefc233dd8bba8` (`BCIR Model Training/bcir-track1-slm2-5-authorized-lookup-study/`, `MANIFEST.json` SHA-256 `2b1337bc682850be5e8e08ca8656d0d255e5fa0544e4f4073df9123dfc6f026b`, `23/23` files verified, `bad = 0`)
- **Single Frozen Engine Binary (`bcir_track1_engine`):** `28afcea284159f2267928908d3e9477c8edad6aca72cbc2a7a3ad388208baac3` (`gcc -std=c11 -O3 -march=native -ffp-contract=off -Wall -Wextra -Werror`; shared identically across `track1_engine_gradcheck.json`, `stage1_slm2_5_conformance.json`, `stage2_track1_frozen_lookup.json`, and `stage2b_track1_retrieval_transfer.json`)
- **UC-8b Generation Pin:** `g-10d1b427d12456d1` (`unicode.bin` SHA-256 `043430c6f58cdadec68f45e4931f415530ceb4bf2cde7659c695f4ea99f7c1fc`, `records.der` SHA-256 `f3b8819b42e2265fe2dd4ae16fce8694538acdf483df394c00a7a818cf257d8a`)
- **Host Hardware:** 2-core Intel Xeon Haswell-EP @ 2.3 GHz (AVX2/FMA/F16C/PCLMULQDQ, no AVX-512/AMX), 7.8 GiB RAM, Ubuntu 24.04 (measurements labeled `[wall, indicative]` for host timings and `[exact]` for integer/DER/SHA-256 witnesses)

---

## 1. Scope & Motivation

This report documents the empirical **Track 1 (SLM-2 through SLM-5)** gate run **strictly before staged `prealign`** (zero curriculum stages, zero SLM-1 control tokens, zero training on `records.der` labels), directly implementing the contracts in [`training/SLM_ROADMAP.md`](../../training/SLM_ROADMAP.md) §§2.3–2.10 against BCIR's live modules:

- **SLM-2 (Legality-First Priced Lookup & `Theta` Coupling):** Append-only extension of `training/tools/plan.py` (`LEGALITY_RULES` + 6 rules: `binding`, `space`, `generation`, `bounds`, `fanout`, `engine`), Q8 `theta_factor(Theta)` scaling via `CostVector.couple` (`bcir/kbcir/cost.py`), and live admission/fetch enforcement over `training/tools/db/sources.py` (`Registry`) and `training/tools/catalog.py`.
- **SLM-3 (Sharded Exact Q15 Search & Two-Space Fusion):** Multi-shard invocation of C11 `bcir_ai_q15_topk` (`training/tools/bcir_native.py`) across `<= 65,536`-row shards with exact `uint64` tie-breaking merge and two-space `cascade(b=8)` / `sum` fusion.
- **SLM-4 (Canonical DER `LookupEnvelope`):** Append-only extension of `BCIR-Unicode` (`bcir/asn1/unicode_record.py`, OID `1.3.6.1.4.1.62596.5`), canonical DER out, BER in (Laws A1–A5), pinning `unicodeGeneration`, `unicodeImageSha`, `sourceRegistryHead`, `catalogManifestSha`, `embeddingSetSha`, optional `projectionSha`, every candidate's legality/cost vector, and returned `(rowIndex, distance)` hits.
- **SLM-5 (Frozen `BCIRQ8` Hidden-State Query Projection):** Real final-layer hidden states from frozen checkpoints projected through C11 `bcir_ai_q8_rows_dot_f64` -> unit L2 -> `embed_chunks.quantize_q15` into BCIR's `2,285`-record DER `UNICODE_TABLE`.
- **Correct Unicode Fallback & Reversible Unsupported-Span Coverage:** `partial_utf8` raw-byte and 34-partial-BPE live causal scalar reassembly (`E2 88 + 89 -> U+2209 ∉`), matched permuted live fallback on `SLM-UC-Shuf`, BCIR `unicode_normalize.nfc_lf` (never host `unicodedata`), and explicit reversible unsupported-span coverage flags replacing destructive Latin-only paragraph dropping.
- **Transfer Topology & Mandatory Counterfactual Controls:** Full `L=4`/`L=8` mixer preservation across all 6 R1 (`~5.4M`) and 3 R2 (`~13.0M`) frozen checkpoints from Modular-AI PR #243 (`Stage 2A`) plus a matched `+102.4K`-token disjoint retrieval-conditioned continuation across all 6 R1 topologies (`Stage 2B`), evaluated under `no_lookup` vs `exact_lookup` vs length-matched `shuffled_lookup`, counterfactual `H1-vs-H2` fixed-weight fact updates, revoked/stale zero-byte abstention, and balanced 6-order latency replay.

---

## 2. Executive Gate Verdict

| Track 1 Component | Status | Key Verified Evidence |
|---|---|---|
| **SLM-2 Legality, Pricing, `Theta` Coupling & `sources.Registry`** | **PASS (`[exact]`)** | 6/6 isolated rules refused (`0` bytes read); `cool == hot == mem_bound` legality bit-identical; 4 zero axes (`fabric`, `sync`, `reliability`, `security`) strictly `0`; 1,000× cheaper illegal `q8` refused under `protected=True`; 7/7 `Registry` lifecycle tests exact (`0` unauthorized reads). |
| **SLM-3 Sharded C11 `bcir_ai_q15_topk` & Fusion** | **PASS (`[exact]` + `[wall]`)** | 100% bit-identical to pure-Python `uint64` reference across `N ∈ {65,535, 65,536, 65,537, 131,073}` (`1..3` shards); **`75.17×`** speedup at `65,536` and **`74.68×`** at `131,073` on Haswell-EP; `cascade(8)` @ `65,537` exact; `sum(|E|=1024)` legal & exact; `sum(|E|=1025)` native refused (`fanout`), reference legal. |
| **SLM-4 Canonical DER `LookupEnvelope`** | **PASS (`[exact]`)** | `1,273 B` DER extending `BCIR-Unicode` (`OID 1.3.6.1.4.1.62596.5`, decoding all `2,285` existing UC-8a records alongside envelopes); byte-identical replay; BER→DER canonicalized (Laws A1–A5); **7/7** tamper & pin-substitution attacks refused. |
| **SLM-5 Frozen `BCIRQ8` Query Projection** | **PASS (`[exact]`)** | Real frozen `R1-OPT-B1` hidden states (`d=192`) via C11 `bcir_ai_q8_rows_dot_f64`: **`max_abs_fp64_err = 0.000e+00`**, **`4,096/4,096`** (Stage 1) and **`12,288/12,288`** (Stage 2A/2B) Q15 codes bit-identical; wrong-dim refused (`space`), wrong-digest refused (`generation`). |
| **Reversible Unsupported-Span Coverage Policy** | **PASS (`[exact]`)** | **`0.00%`** paragraph drop (100% byte-exact round-trip) vs **`18.38%`** byte loss (`168` paragraphs / `1,076,175 B` from only `450` non-Latin scalars) on 110 BCIR `docs/**/*.md` files and **`7.46%`** loss on 16 `GPT Data` `.md` files. |
| **Decoupled Offline RAG Retrieval & Zero-Leakage Guard** | **PASS (`[exact]`)** | 120-row Catalog (`96` authorized + `16` enterprise + `8` stale): **`Recall@1 = 100.0%`** (`48/48` RAG, `32/32` H1/H2 facts, `24/24` lexical `UNICODE_TABLE`), **`0` unauthorized hits**, **`0` unauthorized bytes read**, **`12/12` (`100%`)** explicit abstentions after revocation, **`4/4`** stale-head refusals, `14.59 ms/q` mean lookup latency. |
| **Causal Non-ASCII UC-8b Feature Gain (Stage 2B)** | **PASS (`[measured]`)** | On 24 unseen non-ASCII RAG targets, `R1-SLM-UC` (`7.711 BPB`) and `R1-HYBRID-H1-UC` (`7.719 BPB`, overall best `3.999 BPB` at `3.16 MiB` 4K state) beat `R1-OPT-B1` (`8.367`), `R1-OPT-H1` (`8.594`), `R1-SLM-V2-NoFeat` (`8.101`), and matched permuted live-fallback control **`R1-SLM-UC-Shuf` (`8.089`, `-0.378 BPB` causal UC-8b gain)**. |
| **Model-Side `Initial offline RAG` Fixed-Weight Fact-Flip Gate** | **NOT YET MET (`[honest negative]`)** | All 9 frozen PR #243 checkpoints (Stage 2A) and all 6 post-continuation unmasked-LM checkpoints (Stage 2B, `+102.4K` tokens) scored **`0–1/16`** raw and **`0–2/16`** calibrated fixed-weight fact flips (`copy_shift ≈ -0.005..+0.010 BPB`), exposing a `-0.055 BPB` naive length artifact via counterfactual controls and identifying **answer-span-masked retrieval loss** + **relational-Gram distillation** as concrete prerequisites before staged `prealign`. |

---

## 3. Stage 1 — SLM-2..5 Conformance, Sharded Q15 Parity, and Reversible Unicode Span Audit

### 3.1 SLM-2 Isolated 6-Rule Fault Injection & `Theta` Coupling

Every appended legality rule was tripped individually (asserting `tripped_rules == [rule]`, zero collateral rules) and verified to refuse execution with `AccessSpy.total_bytes_read == 0`:

| Appended Rule | Isolated Fault Triggered | Execution Refused | Bytes Read Before Refusal |
|---|---|---:|---:|
| `binding` | Space `corpus_digest` disagrees with open catalog manifest | `true` | `0` |
| `space` | Query provider revision `wrong-rev-999` disagrees with space manifest `2` | `true` | `0` |
| `generation` | Space Unicode generation `g-0000000000000000` disagrees with request `g-10d1b427d12456d1` | `true` | `0` |
| `bounds` | `top_k = 1025` outside `[1, 1024]` (`BCIR_AI_MAX_TOP_K`) | `true` | `0` |
| `fanout` | Two-space `cascade(600) * top_k(2) = 1200 > 1024` | `true` | `0` |
| `engine` | Predicate requests unstored engine column `unbuilt_col` (plus `protected=True` refuses cheap `q8`) | `true` | `0` |

Under `Theta.cool()` (all 12 Q8 factors = `256`), `Theta.hot()` (`compute` factor = `416`, coupled compute `37,768 -> 61,373`), and `Theta.mem_bound()` (`memory` factor = `496`, coupled memory `6,150 -> 11,915`), the `(backend, materialize, legal, refusals)` tuple remained **100% identical**, and all four unmodeled axes (`fabric`, `sync`, `reliability`, `security`) remained strictly `0`.

### 3.2 SLM-3 Sharded C11 `bcir_ai_q15_topk` Boundary Parity & Fusion (`[exact]` + `[wall]`)

Tested across shard size `65,536` (`dim = 64`) with planted duplicate ties across shard boundaries (`row 0`, `65,535`, `65,536`, `131,072`):

| Rows (`N`) | Shards | Bit-Identical (`C11 == Py ref`) | Sparse Native (ms) | Sparse Py Ref (ms) | Dense 80% Native (ms) | Dense 80% Py Ref (ms) | Dense Speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `65,535` | `1` | `true` | `0.729` | `9.941` | — | — | — |
| `65,536` | `1` | `true` | `0.684` | `8.698` | `25.350` | `1905.559` | **`75.17×`** |
| `65,537` | `2` | `true` | `0.880` | `8.842` | — | — | — |
| `131,073` | `3` | `true` | `0.800` | `8.859` | `50.459` | `3768.348` | **`74.68×`** |

Two-space fusion parity: `cascade(b=8)` on `65,537` rows (`2` shards) matched bit-identically; `sum` at `|E| = 1024` was legal on both `native` and `reference` and matched bit-identically; `sum` at `|E| = 1025` was refused on `native` by rule `fanout` while remaining legal on `reference`.

### 3.3 Reversible Unsupported-Span Coverage Audit (`[exact]`)

Normalized strictly via BCIR's `unicode_normalize.nfc_lf` (never host `unicodedata`) against UC-8a's `2,285` DER Latin code points:

| Corpus | Files | NFC+LF Bytes | Paragraphs | Unsupported Scalars | Strict Latin Drop Loss | BCIR Reversible Span Drop | Missing-Script Breakdown |
|---|---:|---:|---:|---:|---:|---:|---|
| BCIR `docs/**/*.md` | `110` | `5,874,284` | `8,795` | `450` (`0.0077%`) | **`18.38%`** (`168` paras / `1,076,175 B`) | **`0.00%`** (`0` drops, byte-exact) | `311` Greek, `90` Math, `24` Arabic, `24` Other, `1` Emoji |
| Modular-AI `GPT Data` `.md` | `16` | `892,450` | `5,842` | `635` (`0.0718%`) | **`7.46%`** (`201` paras / `65,616 B`) | **`0.00%`** (`0` drops, byte-exact) | `277` Emoji, `180` Greek, `159` Other, `14` Math, `5` Han |
| Track 1 120-Row RAG Catalog | `1` | `27,634` | `120` | `84` (`0.304%`) | **`14.33%`** (`17` paras / `3,960 B`) | **`0.00%`** (`0` drops, byte-exact) | `42` Greek, `34` Math, `8` Cyrillic |

Across BCIR documentation, strict Latin-only paragraph filtering destroys **`2,391` valid bytes for every single unsupported Greek or math scalar**. Reversible coverage spans eliminate this distortion completely while keeping unsupported spans explicitly typed and replay-auditable.

---

## 4. Stage 2A — Zero-Shot Frozen PR #243 Checkpoints (All 9 R1 & R2 Topologies)

All 9 frozen checkpoints from Modular-AI PR #243 were verified on disk by 64-char SHA-256 prior to loading and evaluated on the identical 48-query multi-source RAG trace (`24` ASCII + `24` non-ASCII targets; exact scored UTF-8 target bytes = `2,073 B` across all conditions; `prompt_tokens` matched to the single token between `exact_lookup` and `shuffled_lookup`, `5,634` vs `5,634` on `raw_bpe_v1`) and 16-fact `H1 -> H2` update suite:

| Checkpoint | SHA-256 (`[:12]`) | `no_lookup` BPB | `shuffled` BPB | `exact` BPB | Δ(`exact−shuf`) | ASCII `exact` BPB | Non-ASCII `exact` BPB | Top-1 (`no→exact`) | Fact Flip (`raw/cal`) | Copy Shift (BPB) | 4K State |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `R1-OPT-B1` | `2d400f6a0ae3` | `4.561` | `4.564` | `4.564` | `-0.000` | `3.331` | `12.143` | `3.1% → 3.1%` | `1/16 / 0/16` | `-0.0013` | `24.00 MiB` |
| `R1-OPT-H1` | `af01f778169b` | `4.667` | `4.663` | `4.662` | `-0.002` | `3.445` | `12.142` | `4.5% → 4.5%` | `0/16 / 2/16` | `+0.0055` | `3.16 MiB` |
| `R1-SLM-V2-NoFeat` | `e64cd9da9b2a` | `4.523` | `4.537` | `4.510` | `-0.027` | `3.453` | `11.816` | `4.6% → 5.3%` | `0/16 / 2/16` | `-0.0011` | `24.00 MiB` |
| `R1-SLM-UC-Shuf` | `25bfb4f32e0e` | `4.562` | `4.567` | `4.562` | `-0.006` | `3.490` | `11.968` | `5.8% → 6.0%` | `0/16 / 2/16` | `+0.0007` | `24.00 MiB` |
| `R1-SLM-UC` | `c138d83e86da` | `4.539` | `4.537` | `4.540` | `+0.003` | `3.452` | `12.052` | `3.4% → 3.7%` | `0/16 / 1/16` | `-0.0004` | `24.00 MiB` |
| `R1-HYBRID-H1-UC` | `a65bf03bea2d` | `4.438` | `4.437` | `4.436` | `-0.001` | `3.422` | `11.441` | `4.7% → 4.7%` | `0/16 / 1/16` | `+0.0005` | `3.16 MiB` |
| `R2-OPT-H1` | `a341644b3998` | `4.694` | `4.692` | `4.690` | `-0.002` | `3.468` | `12.206` | `5.7% → 5.7%` | `0/16 / 0/16` | `+0.0008` | `5.26 MiB` |
| `R2-SLM-UC` | `2dc2b10c0689` | `4.505` | `4.496` | `4.499` | `+0.003` | `3.485` | `11.502` | `4.4% → 4.5%` | `0/16 / 1/16` | `-0.0013` | `40.00 MiB` |
| `R2-HYBRID-H1-UC` | `03c92be984ac` | `4.629` | `4.632` | `4.630` | `-0.001` | `3.470` | `12.645` | `5.3% → 5.4%` | `0/16 / 1/16` | `+0.0002` | `5.26 MiB` |

### 4.1 Critical Experimental-Control Finding: Exposure of the Naive Length/Format Artifact

On frozen `R1-OPT-B1` in the 16-fact update test, comparing only `no_lookup` against `exact_lookup` showed an apparent improvement of **`-0.058 BPB`** on `V1` (`6.856 -> 6.799`) and **`-0.052 BPB`** on `V2` (`6.115 -> 6.064`). Our counterfactual `H1-vs-H2` control revealed that feeding the **wrong revision** produced the identical BPB (`H2 -> V1 = 6.798 BPB`, `H1 -> V2 = 6.061 BPB`; signed copy shift `= -0.0013 BPB`). Without length-matched `shuffled_lookup` and counterfactual revision swaps, a RAG benchmark would misclassify prompt-length/format conditioning as grounded retrieval copying.

---

## 5. Stage 2B — Matched Retrieval-Conditioned Continuation Across All 6 R1 Topologies (`+102.4K` Disjoint Tokens, Pre-`prealign`)

To test whether exposing the 6 R1 topologies to strictly disjoint retrieval-formatted spans (`160` steps, `B=4, T=160` = `102,400` tokens, `lr=2.5e-3`, `wd=0.05`, `seed=101`; `40%` disjoint BCIR doc `SRC/Q/A` + `40%` disjoint synthetic ASCII/Unicode KV records with 2-record distractors + `20%` general `train.txt` retention; zero test entity/target overlap verified; zero `prealign` stages or control tokens) crosses the retrieval-copy threshold, all 6 post-continuation checkpoints were SHA-256-verified and re-evaluated on the exact Stage 2A test suites:

| Post-Cont Arm (`~5.4M`) | SHA-256 (`[:12]`) | `no_lookup` BPB | `shuffled` BPB | `exact` BPB | Δ(`exact−shuf`) | Non-ASCII `shuf→exact` BPB | Fact H1/H2 Top-1% | Fact Flip (`raw/cal`) | Copy Shift (BPB) | `val_tech` BPB | `val_gen` BPB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `R1-OPT-B1-RAG` | `e085d3d0e15e` | `4.064` | `4.047` | `4.039` | `-0.007` | `8.393 → 8.367` | `9.1% / 9.4%` | `0/16 / 0/16` | `+0.0021` | `3.357` | `3.311` |
| `R1-OPT-H1-RAG` | `53cf44d7bc25` | `4.095` | `4.094` | `4.092` | `-0.002` | `8.602 → 8.594` | `6.8% / 5.5%` | `0/16 / 1/16` | `+0.0002` | `3.311` | `3.353` |
| `R1-SLM-V2-NoFeat-RAG` | `c1d14e4dc015` | `4.111` | `4.112` | `4.087` | **`-0.024`** | `8.194 → 8.101` | `12.9% / 12.0%` | `0/16 / 1/16` | `+0.0100` | `3.367` | `3.227` |
| `R1-SLM-UC-Shuf-RAG` | `de3481515c9c` | `4.092` | `4.089` | `4.076` | `-0.013` | `8.114 → 8.089` | `11.4% / 9.6%` | `0/16 / 0/16` | `-0.0022` | `3.352` | `3.233` |
| `R1-SLM-UC-RAG` | `3f824b4dd130` | `4.034` | `4.036` | `4.041` | `+0.004` | `7.668 →` **`7.711`** | **`13.6% / 12.0%`** | `0/16 / 0/16` | `-0.0050` | `3.326` | `3.192` |
| `R1-HYBRID-H1-UC-RAG` | `d80f638ccdb1` | `3.998` | `3.998` | **`3.999`** | `+0.001` | `7.716 → 7.719` | `9.8% / 10.4%` | `0/16 / 1/16` | `-0.0003` | `3.326` | `3.218` |

### 5.1 What Stage 2B Proved

1. **Causal Non-ASCII UC-8b Feature Gain Under Hardened Matched Controls:** On the 24 unseen non-ASCII RAG targets (Latin diacritics + Greek + math), true UC-8b + `partial_utf8` live fallback (`R1-SLM-UC-RAG` `7.711 BPB`, `R1-HYBRID-H1-UC-RAG` `7.719 BPB`) outperformed `raw_bpe_v1` (`OPT-B1` `8.367`, `OPT-H1` `8.594`, gains `-0.656` to `-0.875 BPB`), tokenizer-only `SLM-V2-NoFeat` (`8.101`, `-0.390 BPB`), and matched permuted live-fallback `SLM-UC-Shuf` (`8.089`, **`-0.378 BPB` causal feature gain**).
2. **Transfer Topology Tradeoff (`R1-HYBRID-H1-UC-RAG` vs `R1-SLM-UC-RAG` / `R1-OPT-B1-RAG`):** `R1-HYBRID-H1-UC-RAG` achieved the **lowest overall RAG exact-byte BPB (`3.999`)** while maintaining **`7.6×` smaller 4K context state** (`3.16 MiB` vs `24.00 MiB`) and **`-22%` to `-26%` lower RAG forward latency** (Section 6). However, on earliest `exact_lookup vs shuffled_lookup` copy separation, pure GQA (`R1-SLM-V2-NoFeat-RAG` `-0.024 BPB`, `R1-OPT-B1-RAG` `-0.007 BPB`) led the 3:1 hybrids (`-0.002` / `+0.001 BPB`).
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

### 6.2 Balanced 6-Order Uncontended Latency Replay & Isolated RSS (`[wall, indicative]`)

Decoupled SLM-2..4 lookup pipeline mean latency across 48 queries: **`14.587 ms/query`** (`2.405 ms` `Registry.admit` + `8.094 ms` SLM-2/3 Q15 + `Registry.fetch` + `4.088 ms` DER encode/verify). Median model `eval-windows` latency across all 6 permutations of `(no_lookup, exact_lookup, shuffled_lookup)` on 2-core Haswell-EP:

| Checkpoint | `no_lookup` (ms/q) | `exact_lookup` (ms/q) | `shuffled_lookup` (ms/q) | End-to-End `exact` (ms/q) | Isolated Peak RSS (MiB) | 4K Context State (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| `R1-OPT-B1` | `16.034` | `41.080` | `40.540` | `55.67` | `215.93` | `24.00` |
| `R1-OPT-H1` | `14.578` | `32.031` | `31.543` | `46.62` | `215.93` | `3.16` |
| `R1-SLM-UC` | `17.081` | `39.829` | `39.538` | `54.42` | `215.93` | `24.00` |
| `R1-HYBRID-H1-UC` | `14.223` | **`30.292`** | `30.113` | **`44.88`** | `215.93` | `3.16` |
| `R2-SLM-UC` | `32.652` | `77.198` | `78.299` | `91.79` | `215.93` | `40.00` |
| `R2-HYBRID-H1-UC` | `26.946` | **`60.040`** | `60.321` | **`74.63`** | `215.93` | `5.26` |

---

## 7. Next Actionable Prerequisites Before Staged `prealign`

The Track 1 data plane (`SLM-2..5` legality, pricing, `Theta` coupling, sharded Q15, canonical DER `LookupEnvelope`, `sources.Registry` zero-leakage guard, frozen Q8 projection, and reversible unsupported-span coverage) is **verified and ready**. Before advancing to staged `prealign`, Track 1B should close the two measured model-side gaps under the exact same counterfactual controls:

1. **Answer-Span-Masked Retrieval-Augmented Loss (`SLM_ROADMAP.md` §5 phase 3):** Pack complete `(SRC, Q, A)` windows with zero mid-record truncation and apply the LM cross-entropy mask to the grounded answer span (`A:`) plus a small general-retention fraction, comparing full GQA (`OPT-B1`, `SLM-UC`) vs 3:1 hybrid (`OPT-H1`, `HYBRID-H1-UC`) until fixed-weight fact-flip accuracy crosses `>= 12/16` (`>= 75%`) with positive `ΔBPB(exact vs shuffled)` on both ASCII and non-ASCII targets.
2. **Relational-Gram Distillation for SLM-5 (`train_embedding_distillation`):** Distill `T_q^s` (`BCIRQ8`) over all `2,285` `UNICODE_TABLE` records (disjoint train/val split) to raise held-out exact code-point Recall@5 from `12.5%` toward lexical parity while keeping `max_abs_fp64_err == 0.0` and `0` unauthorized reads.

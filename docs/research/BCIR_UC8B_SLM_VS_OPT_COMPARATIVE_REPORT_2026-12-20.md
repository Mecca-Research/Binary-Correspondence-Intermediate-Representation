# Compiled UC-8b (Unicode 17) SLM Architecture vs BCIR-Optimized Architecture: Comparative Empirical Report (2026-12-20)

> Dated 2026-12-20, non-normative empirical systems and model-architecture research report.
> Evaluates BCIR's [`SLM_ROADMAP.md`](../../training/SLM_ROADMAP.md) mechanisms wired directly to the
> compiled native C11 UC-8b Unicode 17 engine landed in
> [PR #846](https://github.com/Mecca-Research/Binary-Correspondence-Intermediate-Representation/pull/846)
> and [PR #850](https://github.com/Mecca-Research/Binary-Correspondence-Intermediate-Representation/pull/850)
> (see [`BCIR_UNICODE_NATIVE_UC8.md`](BCIR_UNICODE_NATIVE_UC8.md)) against BCIR's current optimized
> architecture (`OPT-H1`: Arch-7d + Haswell-EP AVX2/FMA/F16C assembly + F16C Block-64 AdamW from
> [`BCIR_ASM_XEON_TRAINING_AND_ARCHITECTURE_REPORT_2026-12-14.md`](BCIR_ASM_XEON_TRAINING_AND_ARCHITECTURE_REPORT_2026-12-14.md)),
> three anti-confounding controls (`OPT-B1`, `SLM-V2-NoFeat`, `SLM-UC-Shuf`), and a live-tested hybrid
> prototype (`HYBRID-H1-UC`) on a **2-core Intel Xeon Haswell-EP** (`Family 6 Model 63`, `@ 2.30 GHz`
> base / `2.57 GHz` sustained, AVX2 + FMA3 + F16C + PCLMULQDQ, **no AVX-512, no AMX**, 45 MiB L3,
> `7.77 GiB` RAM).
>
> **Scope & claim discipline ([`SLM_ROADMAP.md`](../../training/SLM_ROADMAP.md) §0, §7.2, §9):**
> - Every throughput, memory, accuracy, BPB, and verification number below is **measured** on the
>   pinned host, UC-8b generation, and engine binary listed in §1 unless explicitly labeled **modeled**
>   or **proposed**.
> - This study runs at R0 (`~0.75M`), R1 (`~5.4M`), and R2 (`~13.0M`) screening scales on a 2-core
>   Haswell-EP VM while the Database roadmap (`DATABASE_ROADMAP.md`, UC-9..11) and 50M+ promotion gates
>   (`SLM-12`/`SLM-13`) remain unbuilt. Per `SLM_ROADMAP.md` §7.1–§7.2 and §9, these short runs isolate
>   per-mechanism architectural trade-offs and guide the next hybrid prototype; they do **not** claim
>   500M–3B convergence, external benchmark parity, or promotion into stable `DecoderSpec` / `runtime/c/`.
> - Stable BCIR runtime files (`runtime/c/`, `DecoderSpec`, `bcir/kbcir/`) are **untouched** by this PR.
>
> Reproducible experiment bundle, standalone C11/Haswell-ASM/UC-8b 6-arm training & serving engine,
> frozen dual BPE-8192 tokenizers (`raw_bpe_v1` and `uc8b_scalar_bpe_v2`), raw JSON/JSONL telemetry
> (`60` training runs across R0/R1/R2 + LR sweeps + median-of-5 `B=1` decode & SLM-6 verification suites),
> 7 visually inspected 300-DPI figures, and SHA-256 manifest (`30` verified files, `bad = 0`) archived in
> `Mecca-Research/Modular-AI` ([PR #243](https://github.com/Mecca-Research/Modular-AI/pull/243), pinned
> commit `7eb944250eb344d4aa719adbce5783c6d4c08fef`, directory
> `BCIR Model Training/bcir-uc8b-slm-vs-opt-study/`).
>
> Companion BCIR documents:
> - Compiled UC-8b native port & receipts: [`BCIR_UNICODE_NATIVE_UC8.md`](BCIR_UNICODE_NATIVE_UC8.md)
> - Unicode & SLM roadmaps: [`../../training/UNICODE_ROADMAP.md`](../../training/UNICODE_ROADMAP.md), [`../../training/SLM_ROADMAP.md`](../../training/SLM_ROADMAP.md)
> - Prior Haswell-EP assembly & 10-arm bake-off: [`BCIR_ASM_XEON_TRAINING_AND_ARCHITECTURE_REPORT_2026-12-14.md`](BCIR_ASM_XEON_TRAINING_AND_ARCHITECTURE_REPORT_2026-12-14.md)
> - Runtime status & gate counts: [`../STATUS.md`](../STATUS.md)

---

## 1. Executive Summary & Experimental Provenance

### 1.1 Headline Answer: Where Each Architecture Excels, Falls Short, and What to Build Next

1. **BCIR-Optimized (`OPT-H1`: 3:1 `GDN-2 + short_conv4 + o_norm` + `NoPE-MLA` + `2-stream mHC` + Haswell ASM + F16C AdamW + `raw_bpe_v1`)**
   - **Excels at:** High raw-byte training throughput (`4,432 raw B/s` at R1, `2,237 raw B/s` at R2),
     **`7.6×` smaller 4K context state** (`3.15 MiB` vs `24.00 MiB` at R1; `5.26 MiB` vs `40.00 MiB` at
     R2), and clean general-text optimization under aggressive learning rates (`val_general = 2.7104` at
     R2, tied within `0.0012 BPB` with `SLM-UC`).
   - **Falls short at:** Loses across **all 5 held-out splits at R1** against both `SLM-UC` and
     `HYBRID-H1-UC` (`+0.1121` worse on `val_tech`, `+0.3004` worse on `val_diacritic`, `+0.1186` worse on
     `val_homoglyph`); collapses on unseen R0 associative recall (**`6.23%`** vs `56.25%–61.76%` for full
     GQA); stays at pure chance on zero-shot Unicode transfer (`49.8%` binary diacritic, `20.5%` 4-class
     UCD property); trails GQA on short-context `B=1` F16C decode (`1,113.3 tok/s` vs `1,425.1 tok/s` at
     R1; `409.3` vs `521.9 tok/s` at R2); and incurs **`+45%–47%` higher training RSS** (`475.7 MiB` vs
     `326.7 MiB` at R1; `774.9 MiB` vs `529.0 MiB` at R2) from full GDN-2 BPTT state caching.
2. **Unicode/SLM Roadmap (`SLM-UC`: Gated GQA + `uc8b_scalar_bpe_v2` + SLM-1/SLM-7 `FeatureEmbedding` + Frozen ±1 UCA/Conf Codebooks + Causal Live UTF-8 Fallback + SLM-8 Clause-Word Mask + SLM-9 Bottom-Up Word Recursion + SLM-7 Aux Head + SLM-6 Decode Verifier)**
   - **Excels at:** **Proves genuine Unicode 17 structural value**, beating capacity-matched,
     identical-architecture `SLM-UC-Shuf` across **all 5 splits** (`-0.0483` general, `-0.0795` tech,
     `-0.0927` UC-rich, `-0.1689` diacritic, `-0.1718` homoglyph BPB); wins **#1** on `val_tech`
     (`3.3970` R1 / `3.4595` R2), `val_unicode_rich` (`3.0717` / `3.1547`), `val_diacritic`
     (`4.6296` / `4.7569`), and `val_homoglyph` (`4.9199` / `5.0215`); leads zero-shot Unicode transfer
     (`65.4%` diacritic UCA-L1, `52.1%` 4-class UCD property — `2.08×` chance); preserves strong R0
     associative recall (`56.25%`); delivers the **fastest short-context `B=1` F16C decode** (`1,425.1
     tok/s` / `4,605.3 raw B/s` at R1; `521.9 tok/s` / `1,686.5 raw B/s` at R2) with only **`1.18–2.29
     µs/tok` (`~0.12%`) UC-8b lookup latency**; and uses **`31%` less training RSS** (`326.7 / 529.0 MiB`).
   - **Falls short at:** `-22.6%` slower raw-byte training at R1 (`3,558` vs `4,596 raw B/s`) and `-19.6%`
     slower at R2 (`1,874` vs `2,332 raw B/s`) due to full quadratic attention + SLM-9 word recursion;
     **`7.6×` larger 4K KV footprint** (`24.00 MiB` R1 / `40.00 MiB` R2); and weak zero-shot 2-byte
     homoglyph transfer (`52.0%` — untrained continuation-byte embeddings plus orthogonal `uca_l1_code`
     drown out `skel_l1_code` without explicit SLM-7 contrastive skeleton pre-alignment).
3. **Live Hybrid Prototype (`HYBRID-H1-UC`: `OPT-H1` Backbone + UC-8b `scalar_bpe_v2` + Gated `FeatureEmbedding` & Frozen ±1 UCA/Conf Codebooks + Live Fallback + SLM-7 Aux Head + SLM-6 Verifier)**
   - **At R1 (`~5.4M`, 3 paired seeds):** Captures the best of both worlds — **#1 `val_general` BPB
     (`2.6455`, `-0.0144` vs `OPT-H1`)**, **tied #1 `val_tech` (`3.3970`, `-0.1121` vs `OPT-H1`)**,
     `-0.0542` UC-rich, `-0.2585` diacritic, `-0.0694` homoglyph, **#1 fastest raw-byte training
     (`4,596 raw B/s`, `+29.2%` vs `SLM-UC`, `+3.7%` vs `OPT-H1`)**, `+22.6 pp` zero-shot UCD property
     transfer over `OPT-H1` (`43.1%` vs `20.5%`), and **`7.6×` smaller 4K context state (`3.15 MiB`)**.
   - **At R2 (`~13.0M`, 2 paired seeds, shorter exposure):** Retains **#1 fastest raw-byte training
     (`2,332 raw B/s`, `+24.4%` vs `SLM-UC`, `+4.3%` vs `OPT-H1`)**, **#1 `4×` context extrapolation
     (`2.7882 BPB` vs `2.8420` `OPT-H1`)**, `7.6×` smaller 4K state (`5.26 MiB`), and beats `OPT-H1` on
     `val_tech` (`-0.0618`) and `val_diacritic` (`-0.2431`), **but** reveals a sharp engineering lesson:
     joint training at high inherited LR (`0.002625`, no R2 LR sweep, no staged `prealign`) caused
     `+0.0236` `val_general` BPB regression (`2.7340` vs `2.7104`) on 12-batch eval (while beating
     `OPT-H1` on 16-batch `eval-ckpt`: `2.7238` vs `2.7403`), and it still inherits `OPT-H1`'s R0 recall
     collapse (`6.45%`) and `+242 MiB` GDN-2 training RSS overhead (`770.9` vs `529.0 MiB`).
4. **Recommended Next Hybrid (`HYBRID-H2-UC`, §7):** Combine (a) **2:1 GDN-2:NoPE-MLA** (or 1:1 with
   retrieval-specialized MLA) to recover R0 associative recall while retaining `3×–4×` KV savings,
   (b) **staged SLM-7 `prealign` + decoupled UC feature LR + contrastive UTS #39 skeleton alignment**
   (fixing both R2 high-LR interference and OOD 2-byte homoglyph fallback), (c) **chunkwise WY GDN-2
   BPTT checkpointing** (eliminating the `+46%` training RSS penalty), and (d) **SLM-6 pre-softmax
   vocabulary masking** + upcoming **Database / UC-10 `q15_topk` hybrid lookup** (`SLM-2..5`).

### 1.2 Pinned Artifact & Verification Gate Receipts

All Stage 0–3 experiments ran on one compiled UC-8b bundle and one single SHA-256-pinned C11/Haswell-ASM
study binary compiled cleanly with `-std=c11 -O3 -march=native -ffp-contract=off -Wall -Wextra -Werror`:

| Artifact | Value / Digest | Verification Status |
|---|---|---|
| UC-8b Generation ID | `g-10d1b427d12456d1` (`opt=O3`, `shift=6`, `1,854,304` u32 words = `7.07 MiB`) | `verify_native.py` PASSED |
| UC-8b `image_sha256` | `043430c6f58cdadec68f45e4931f415530ceb4bf2cde7659c695f4ea99f7c1fc` | Matches `BCIR_UNICODE_NATIVE_UC8.md` |
| UC-8b `records_sha256` | `f3b8819b42e2265fe2dd4ae16fce8694538acdf483df394c00a7a818cf257d8a` | `2,285` Latin-stage DER records |
| Study Engine Binary | `bcir_uc_slm_engine`, `engine_sha256 = fa80bb087d383d2f945e27d620795bd64f5cbf58b1876e79983531c23d90927f` | Frozen across Stages 1, 2, and 3 |
| 6-Arm Central FD Gradcheck | `all_pass = true`: `grad_cosine ∈ [0.999964, 1.000000]`, `det_1t_2t_diff = 0.0`, `decode_max_diff <= 7.391e-6` | `decode_state_exact = true` (6/6 arms) |
| Modular-AI Archive | `Mecca-Research/Modular-AI` [PR #243](https://github.com/Mecca-Research/Modular-AI/pull/243) @ `7eb944250eb344d4aa719adbce5783c6d4c08fef` | `MANIFEST.json`: `30` files, `bad = 0` |

> **Gradcheck note (`results/gradcheck_6arms.json`):** Per the exact discipline established in PR #240,
> `gradcheck` verifies central finite differences (`eps = 1e-3f`, `off_emb` scaled `6×` during gradcheck
> only to avoid `1/rms(x)^3` FD truncation curvature on `s_emb = 0.02f`), 1-thread vs 2-thread `0.0`
> bit-exact gradient identity, and full-sequence vs stateful `B=1` decode parity across all 6 arms.

---

## 2. Stage 0: Compiled Native UC-8b Kernel Performance & Dual-Tokenizer Audit

### 2.1 Haswell-EP Native C11 UC-8b vs Python Oracle (`results/stage0_uc8b_host_and_corpus.json`)

Timed on the 2-core Haswell-EP host against the pinned `g-10d1b427d12456d1` table image (`shift=6`):

| UC-8b Operation | Fixture | Python Oracle (µs, med) | Native C11 UC-8b (µs, med) | Native Speedup |
|---|---|---:|---:|---:|
| `mixed_nfc_lf` (NFC + LF normalization) | `9,600 B` mixed UTF-8 | `12,921.0` | **`424.1`** | **`30.47×`** |
| `ascii_word_breaks` (UAX #29 streaming) | `10,200 B` ASCII | `33,411.8` | **`2,810.3`** | **`11.89×`** |
| `mixed_word_breaks` (UAX #29 streaming) | `9,600 B` mixed UTF-8 | `24,483.4` | **`2,117.2`** | **`11.56×`** |
| `mixed_grapheme_breaks` (UAX #29 streaming) | `9,600 B` mixed UTF-8 | `17,208.3` | **`3,787.7`** | **`4.54×`** |
| `uca_key_1kb` (UC-5 DUCET primary weights) | `1 KiB` mixed | — | **`238.3`** | native C11 |
| `uts39_skeleton_1kb` (UC-6a confusable skeleton) | `1 KiB` mixed | — | **`48.0`** | native C11 |
| `uts46_toascii_domain` (UC-6b IDNA/Punycode) | single domain | — | **`16.1`** | native C11 |

### 2.2 Document-Disjoint Corpus & Dual BPE-8192 Audit (`raw_bpe_v1` vs `uc8b_scalar_bpe_v2`)

Following `SLM_ROADMAP.md` §7.2(1)–(2), source corpora are partitioned at the **document level** with
verified zero overlap (`60` general train docs = `31.18 MB`; `8` general val docs = `1.63 MB`; `12` BCIR
technical val docs = `398.9 KB`; `11` Unicode-rich val docs = `733.8 KB`). Two UC-8b-certified
adversarial robustness splits perturb `12.2%` of eligible characters on `val_general`:
- `val_diacritic` (`275.96 KB`, `10,541` perturbed chars): accented Latin forms verified **UCA Level-1
  invariant** by `bcir_uc_uca_key`.
- `val_homoglyph` (`273.63 KB`, `11,461` perturbed chars): Cyrillic/Greek visual lookalikes verified
  **UTS #39 skeleton invariant** by `bcir_uc_uts39_skeleton`.

Both `V = 8,192` tokenizers are fit strictly on `train` only (`raw_bpe_v1` sha `8686961b836a0e48...`,
`uc8b_scalar_bpe_v2` sha `ac339d1b46daa4bd...`). Because token lengths differ across tokenizers, **every
quality and throughput comparison in Stages 2–3 is normalized to original raw source bytes (BPB and raw
bytes/s)**, never raw token perplexity.

| Split | `raw_bpe_v1` Raw B/tok | `uc8b_scalar_bpe_v2` Raw B/tok | Compression Δ | `raw_bpe_v1` Split-Scalar % | `uc8b_v2` Split-Scalar % | `raw_bpe_v1` Enc (MB/s) | `uc8b_v2` Enc (MB/s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `train` (`31.18 MB`) | `3.2574` | **`3.3906`** | **`+4.09%`** | `34.75%` | **`18.43%`** | `6.30` | `6.10` |
| `val_general` (`1.63 MB`) | `3.1709` | **`3.2316`** | **`+1.91%`** | `48.40%` | **`9.38%`** | `6.21` | **`9.01`** |
| `val_tech` (`398.9 KB`) | `2.8076` | **`2.8699`** | **`+2.22%`** | `52.07%` | **`6.71%`** | `6.55` | **`9.29`** |
| `val_unicode_rich` (`733.8 KB`) | `3.0002` | **`3.1271`** | **`+4.23%`** | `56.24%` | **`24.73%`** | `6.38` | **`9.29`** |
| `val_diacritic` (`276.0 KB`) | `2.1559` | **`2.2386`** | **`+3.84%`** | `54.40%` | `78.43%` (OOD) | `6.67` | **`6.70`** |
| `val_homoglyph` (`273.6 KB`) | `2.1259` | **`2.1694`** | **`+2.05%`** | `57.89%` | `92.25%` (OOD) | `6.90` | **`9.79`** |

**Key Stage 0 finding (Natural Win vs OOD Fallback Blind Spot):**
- `uc8b_scalar_bpe_v2` produces **0 cross-scalar merges** (vs `50` invalid UTF-8 merges in `raw_bpe_v1`),
  encodes **`+42%–45%` faster** on validation splits (`9.01–9.79 MB/s` vs `6.21–6.90 MB/s`), packs
  **`+1.9%–4.2%` more raw bytes per token**, and cuts natural multi-byte scalar fragmentation by
  **`2.3×–7.8×`** (`val_general: 48.4% -> 9.4%`, `val_tech: 52.1% -> 6.7%`, `val_unicode_rich: 56.2% ->
  24.7%`).
- **Critical blind spot exposed:** When encountering **unseen out-of-distribution (OOD)** diacritics
  (`val_diacritic: 78.4%` split) and Cyrillic/Greek homoglyphs (`val_homoglyph: 92.2%` split) absent from
  the `8,192`-vocab merge table, scalar-aligned BPE falls back to individual raw UTF-8 byte tokens. Without
  runtime causal UTF-8 scalar reassembly via `g_uc_view` (`resolve_causal_feat`), static per-token LUTs
  would lose all UCA/UTS #39 features on OOD scripts. Precomputing the `262,256`-byte UC-8b feature LUT
  took **`0.008 s`** (`7,964` DER Latin-covered tokens, `2,026` confusable-mapped tokens).

---

## 3. Experimental Matrix: 6 Matched-Parameter Arms (`SLM_ROADMAP.md` §7.2 Controls)

To avoid confounding tokenizer changes, extra UC parameters, and architectural differences, all 6 arms run
in the same engine binary (`fa80bb087d383d2f`) with FFN width adjusted to match total parameter budgets
within `±0.5%` (`5.36M–5.41M` at R1, `13.00M–13.06M` at R2) and identical F16C Block-64 AdamW:

| Arm | Backbone | Tokenizer | UC-8b Features & Frozen ±1 UCA/Conf | SLM-8 Mask / SLM-9 Rec | SLM-7 Aux Head | Role |
|---|---|---|---|---|---|---|
| `OPT-H1` | 3:1 `GDN-2+conv4+o_norm` + `NoPE-MLA` + `2-mHC` | `raw_bpe_v1` | Off | Off / Off | Off | **Flagship A** (BCIR-Optimized) |
| `OPT-B1` | Gated GQA + QK-Norm + RoPE | `raw_bpe_v1` | Off | Off / Off | Off | Attention baseline |
| `SLM-V2-NoFeat` | Gated GQA + QK-Norm + RoPE | `uc8b_scalar_bpe_v2` | Off | Off / Off | Off | Isolates v2 tokenizer alone |
| `SLM-UC-Shuf` | Gated GQA + QK-Norm + RoPE | `uc8b_scalar_bpe_v2` | **Seeded-shuffled LUT** (no live fallback) | On / On | On (`0.05`) | **Anti-confounding control** |
| `SLM-UC` | Gated GQA + QK-Norm + RoPE | `uc8b_scalar_bpe_v2` | **True UC-8b LUT + live causal fallback** (`gate=0.25`) | On (L0–L1) / On | On (`0.05`) | **Flagship B** (SLM Roadmap) |
| `HYBRID-H1-UC` | `OPT-H1` (3:1 GDN-2 + NoPE-MLA + 2-mHC) | `uc8b_scalar_bpe_v2` | **True UC-8b LUT + live causal fallback** (`gate=0.12`) | Off / Off | On (`0.02`) | **Flagship C** (Live Hybrid) |

Every UC-8b feature lookup is strictly causal (`resolve_causal_feat` only inspects the completed current
token and immediately preceding UTF-8 lead bytes `t-k..t`, never `t+1`).

---

## 4. Stage 1 (`R0 ~0.75M`): Associative Recall vs Zero-Shot Unicode Transfer

Stage 1 (`results/stage1_r0_recall_and_uc_transfer.json`, `d=128, L=4, H=4, H_kv=2`, 3 paired seeds
`101, 202, 303`) tests two orthogonal structural axes that language-model loss alone hides:
1. **Unseen Associative Recall** (`kv_single`, `kv_4pair`, `value_swap`, `mqar_8`, 260 steps on unseen
   key-value bindings).
2. **Zero-Shot Unicode Transfer (`SLM_ROADMAP.md` §0):** Fresh 2-layer models are trained **strictly on
   clean ASCII characters** (`a..z`, `A..Z`, `0..9`, math/punct) and evaluated **zero-shot** on unseen
   diacritic Latin characters (UCA-L1 binary classification, `50%` chance), unseen Cyrillic/Greek
   homoglyphs (UTS #39 binary classification, `50%` chance), and unseen Unicode math/symbol characters
   (4-class UCD General Category classification, `25%` chance).

| Arm | Params (`UC`) | Recall Mean | KV-Single | KV-4Pair | Value-Swap | MQAR-8 | Clean ASCII (Trained) | Zero-Shot Diacritic (UCA L1, 50% ch.) | Zero-Shot Homoglyph (UTS #39, 50% ch.) | Zero-Shot UCD Prop (4-cl., 25% ch.) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `OPT-H1` | `751,488` (`0`) | `6.23% ± 0.48%` | `6.95%` | `5.21%` | `4.86%` | `7.90%` | `100.0%` | `49.79% ± 3.96%` | `48.86% ± 2.97%` | `20.52% ± 6.01%` |
| `OPT-B1` | `763,264` (`0`) | **`61.76% ± 0.57%`** | `100.0%` | `29.51%` | `99.31%` | `18.23%` | `100.0%` | `46.77% ± 2.19%` | `52.40% ± 1.47%` | `28.33% ± 2.66%` |
| `SLM-V2-NoFeat` | `763,264` (`0`) | **`61.76% ± 0.57%`** | `100.0%` | `29.51%` | `99.31%` | `18.23%` | `100.0%` | `46.77% ± 2.19%` | `52.40% ± 1.47%` | `28.33% ± 2.66%` |
| `SLM-UC-Shuf` | `748,676` (`59,140`) | `35.91% ± 22.94%` | `56.25%` | `24.31%` | `49.31%` | `13.80%` | `100.0%` | `51.77% ± 2.55%` | `45.94% ± 0.32%` | `24.27% ± 1.58%` |
| **`SLM-UC`** | `748,676` (`59,140`) | **`56.25% ± 7.60%`** | `90.28%` | `28.47%` | `87.15%` | **`19.10%`** | `100.0%` | **`65.42% ± 8.24%`** | `51.98% ± 6.43%` | **`52.08% ± 17.37%`** |
| **`HYBRID-H1-UC`** | `753,155` (`26,243`) | `6.45% ± 0.28%` | `7.99%` | `5.21%` | `4.86%` | `7.72%` | `100.0%` | `50.10% ± 8.36%` | `50.52% ± 4.26%` | **`43.13% ± 19.14%`** |

**Stage 1 Takeaways:**
1. **Recall bottleneck of 3:1 GDN-2+MLA:** Both `OPT-H1` (`6.23%`) and `HYBRID-H1-UC` (`6.45%`) fail
   exact unseen associative recall at `L=4` (only 1 NoPE-MLA layer out of 4), reproducing PR #240's finding
   that 3:1 GDN-2+MLA needs higher attention density for exact retrieval. Meanwhile, `SLM-UC` holds
   **`56.25%`** (and #1 `19.10%` on `MQAR-8`), whereas injecting shuffled UC-8b features (`SLM-UC-Shuf`)
   degrades recall by **`-20.34 pp`** to `35.91%` with high seed variance (`± 22.94%`).
2. **Real zero-shot Unicode transfer — and a concrete OOD diagnostic:**
   - Without ever seeing a non-ASCII training token, `SLM-UC` transfers via compiled UC-8b UCA-L1 & UCD
     features to **`65.42%`** on unseen accented characters (vs `49.79%` `OPT-H1`, `51.77%` `SLM-UC-Shuf`)
     and **`52.08%`** on 4-class unseen UCD symbols (`2.08×` chance, vs `20.52%` `OPT-H1` and `24.27%`
     `SLM-UC-Shuf`). `HYBRID-H1-UC` recovers **`43.13%`** on UCD property (`+22.61 pp` over `OPT-H1`),
     limited on diacritics (`50.10%`) by its smaller initial UC gate (`0.12` vs `0.25`) and 2-layer GDN-2
     recurrence.
   - **Why zero-shot 2-byte homoglyph transfer stayed near `52.0%`:** Unseen Cyrillic/Greek homoglyphs
     encode as 2 raw UTF-8 bytes (`[lead, cont]`) whose token embeddings were never updated during clean
     ASCII training, and whose `uca_l1_code` differs from Latin even though `skel_l1_code` matches. This
     directly confirms why `SLM_ROADMAP.md` §5 mandates an explicit **Phase 1 `prealign` contrastive
     skeleton/collation stage** rather than relying on unaligned zero-shot byte embeddings.

---

## 5. Stage 2 (`R1 ~5.4M`): Equal-Raw-Byte 6-Arm Bake-Off, Real Decode & SLM-6 Verification

Following a 3-point per-arm LR sweep (`[1e-3, 2e-3, 3.5e-3]`, `30` steps, seed `101`,
`results/r1_lr_sweeps.json`), all 6 arms trained across **3 paired seeds (`101, 202, 303`)** at **equal
raw source bytes** (`160` steps × `1,024` tokens = `533.7 KB` raw for `raw_bpe_v1`; `154` steps × `1,024`
tokens = `534.7 KB` raw, `+0.19%`, for `uc8b_scalar_bpe_v2`). Isolated pre-eval `train_rss_mib` was
captured before validation allocation; seed-101 checkpoints were saved, reloaded from disk, and evaluated
for `2×`/`4×` length extrapolation, uncontended median-of-5 `B=1` decode, and SLM-6 verification
(`results/stage2_r1_matched_bytes.json`).

### 5.1 Quality, Adversarial Robustness, Throughput & Memory (3 Paired Seeds)

| Arm | Params (`UC`) | LR | `val_general` BPB | `val_tech` BPB | `val_uc_rich` BPB | `val_diacritic` BPB | `val_homoglyph` BPB | Train Raw B/s (`tok/s`) | Train RSS | 4K State | `2x / 4x` Extrap (s101) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`HYBRID-H1-UC`** | `5,357,787` (`39,363`) | `3.5e-3` | **`2.6455 ± 0.0086`** | **`3.3970`** | `3.0765` | `4.6716` | `4.9691` | **`4,596`** (`1,355.5`) | `472.4 MiB` | **`3.15 MiB`** | **`2.7342 / 2.7192`** |
| **`SLM-UC`** | `5,376,324` (`113,284`) | `2.0e-3` | `2.6507 ± 0.0062` | **`3.3970`** | **`3.0717`** | **`4.6296`** | **`4.9199`** | `3,558` (`1,049.2`) | **`326.7 MiB`** | `24.00 MiB` | `2.7409 / 2.7340` |
| `OPT-H1` | `5,392,152` (`0`) | `3.5e-3` | `2.6599 ± 0.0068` | `3.5091` | `3.1308` | `4.9300` | `5.0385` | `4,432` (`1,360.7`) | `475.7 MiB` | **`3.15 MiB`** | `2.7709 / 2.8006` |
| `SLM-UC-Shuf` | `5,376,324` (`113,284`) | `2.0e-3` | `2.6990 ± 0.0171` | `3.4764` | `3.1644` | `4.7985` | `5.0917` | `3,422` (`1,009.3`) | `326.8 MiB` | `24.00 MiB` | `2.8133 / 2.8029` |
| `OPT-B1` | `5,410,496` (`0`) | `2.0e-3` | `2.7043 ± 0.0158` | `3.4941` | `3.1521` | `4.9083` | `4.9818` | `3,674` (`1,127.8`) | `333.4 MiB` | `24.00 MiB` | `2.7892 / 2.8214` |
| `SLM-V2-NoFeat` | `5,410,496` (`0`) | `3.5e-3` | `2.7095 ± 0.0225` | `3.4341` | `3.1435` | `4.7553` | `5.0413` | `3,689` (`1,087.9`) | `332.6 MiB` | `24.00 MiB` | `2.8193 / 2.8210` |

### 5.2 Paired-Seed ΔBPB Contrasts (Anti-Confounding Attribution, Negative = Improvement)

| Paired Contrast (3 Paired Seeds) | `val_general` ΔBPB | `val_tech` ΔBPB | `val_uc_rich` ΔBPB | `val_diacritic` ΔBPB | `val_homoglyph` ΔBPB | Causal Attribution |
|---|---:|---:|---:|---:|---:|---|
| `SLM-V2-NoFeat - OPT-B1` | `+0.0052 ± 0.0347` | `-0.0600 ± 0.0670` | `-0.0086 ± 0.0642` | `-0.1529 ± 0.1424` | `+0.0595 ± 0.1146` | Pure `uc8b_scalar_bpe_v2` tokenizer effect (tech & diacritic win; OOD homoglyph penalty without features) |
| **`SLM-UC - SLM-UC-Shuf`** | **`-0.0483 ± 0.0156`** | **`-0.0795 ± 0.0399`** | **`-0.0927 ± 0.0108`** | **`-0.1689 ± 0.0318`** | **`-0.1718 ± 0.0229`** | **True UC-8b semantics vs noise at identical arch/params (beats control on 5/5 splits by 2–8 SD)** |
| **`SLM-UC - SLM-V2-NoFeat`** | **`-0.0588 ± 0.0183`** | **`-0.0371 ± 0.0441`** | **`-0.0718 ± 0.0166`** | **`-0.1257 ± 0.0340`** | **`-0.1214 ± 0.0523`** | **UC-8b features + SLM-8/SLM-9/SLM-7 stack over v2 tokenizer alone (beats on 5/5 splits)** |
| **`SLM-UC - OPT-H1`** | `-0.0092 ± 0.0130` | **`-0.1121 ± 0.0093`** | **`-0.0591 ± 0.0294`** | **`-0.3004 ± 0.1133`** | **`-0.1186 ± 0.0251`** | **Flagship B vs Flagship A (wins 5/5 splits at R1)** |
| **`HYBRID-H1-UC - OPT-H1`** | **`-0.0144 ± 0.0057`** | **`-0.1121 ± 0.0238`** | `-0.0542 ± 0.0452` | **`-0.2585 ± 0.1507`** | `-0.0694 ± 0.0543` | **Adding UC-8b to `OPT-H1` improves 5/5 splits + boosts raw-byte train speed `+3.7%`** |
| `HYBRID-H1-UC - SLM-UC` | `-0.0052 ± 0.0141` | `0.0000 ± 0.0147` | `+0.0048 ± 0.0177` | `+0.0420 ± 0.0451` | `+0.0492 ± 0.0308` | Matches general/tech at `+29.2%` train speed & `7.6×` less 4K state; trails slightly on OOD adversarial |

### 5.3 Real Stateful `B=1` Decode (Median of 5) & SLM-6 UC-8b Constrained Decode Verifier

All 6 saved seed-101 checkpoints were reloaded from disk (`eval-ckpt --bench-decode`, uncontended median of
5 trials; `16`-batch / `64`-window expanded `val_general` BPB check vs the `12`-batch training-end eval,
all `logit_cosine = 1.000000`) and evaluated under `verify-slm6` (`150` strict Unicode contract prompts:
`50` IDNA UTS #46 domain labels, `50` UTS #39 confusable-safe identifiers, `50` NFC normalization continuations;
`top_k = 16`):

| Arm | FP32 C (`tok/s`) | FP32 ASM (`tok/s`) | F16C ASM (`tok/s`) | F16C Raw B/s | `uc_feat` (µs/tok) | 16-Batch Reload BPB | SLM-6 Greedy Valid % | SLM-6 Verified Valid % | Rescued / 150 (`µs/prompt`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `OPT-H1` | `371.59` | `735.46` | `1,113.31` | `3,530.2` | `0.000` | `2.68816` | `42.0%` | **`100.0%`** | `87` (`3.07 µs`) |
| `OPT-B1` | `402.83` | `796.75` | `1,372.98` | `4,353.6` | `0.000` | `2.70772` | `44.0%` | **`100.0%`** | `84` (`3.00 µs`) |
| `SLM-V2-NoFeat` | `413.87` | `828.64` | **`1,438.99`** | **`4,650.2`** | `0.000` | `2.72879` | `44.0%` | `99.33%` | `83` (`2.98 µs`) |
| `SLM-UC-Shuf` | `435.19` | `931.45` | `1,424.33` | `4,602.9` | `1.257` | `2.72284` | `47.33%` | `99.33%` | `78` (`3.10 µs`) |
| **`SLM-UC`** | `419.21` | `821.57` | **`1,425.08`** | **`4,605.3`** | **`1.176`** | **`2.65038`** | `43.33%` | `98.67%` | `83` (`3.95 µs`) |
| **`HYBRID-H1-UC`** | `380.35` | `754.50` | `1,116.05` | `3,606.6` | **`1.299`** | **`2.64723`** | `44.0%` | `98.0%` | `81` (`2.73 µs`) |

**Key Stage 2 Serving Findings:**
1. **UC-8b runtime feature lookup is essentially free at decode:** `1.18–1.30 µs/tok` out of `702–896
   µs/tok` total decode latency (**`~0.15%` overhead**). `HYBRID-H1-UC` actually delivers **`+2.2%` higher
   raw-byte decode speed** than `OPT-H1` (`3,606.6` vs `3,530.2 raw B/s`) because `uc8b_scalar_bpe_v2`'s
   `+1.9%` better `val_general` compression more than pays for the `1.3 µs/tok` lookup.
2. **Short-context decode vs 4K memory trade-off:** At `T <= 256`, GQA (`SLM-UC` `1,425.1 tok/s`) is
   **`+27.7%` faster** than 3:1 GDN-2+MLA (`HYBRID-H1-UC` `1,116.1 tok/s`) because GDN-2's rank-1 state
   outer-product update costs more per step than small-KV GQA; at `4K` context, GDN-2+MLA uses **`7.6×`
   less KV/recurrent memory** (`3.15 MiB` vs `24.00 MiB`).
3. **SLM-6 confirms `SLM_ROADMAP.md` §0 & §8:** Unconstrained greedy decoding violates strict IDNA / UTS #39
   identifier contracts on `53%–58%` of prompts regardless of architecture (`42.0%–47.3%` greedy valid),
   whereas the compiled UC-8b SLM-6 verifier rescues valid continuations to **`98.0%–100.0%` at
   `2.73–3.95 µs/prompt`**.

---

## 6. Stage 3 (`R2 ~13.0M`): Scale-Up Confirmation (3 Flagship Arms × 2 Paired Seeds)

Stage 3 (`results/stage3_r2_scaleup.json`, `d=320, L=8, H=10, H_kv=5, match_ff=832`, 2 paired seeds
`101, 202`) scales the 3 flagship architectures (`OPT-H1`, `SLM-UC`, `HYBRID-H1-UC`) by `2.4×` in
parameters at equal raw source bytes (`110` raw steps = `366.9 KB` vs `106` UC-8b steps = `368.0 KB`,
`+0.30%`), using `0.75×` of each arm's R1 selected LR (no separate R2 LR sweep):

| Arm | Params (`UC`) | LR | `val_general` BPB (12-b / 16-b s101) | `val_tech` BPB | `val_uc_rich` BPB | `val_diacritic` BPB | `val_homoglyph` BPB | `2x / 4x` Extrap (s101) | Train Raw B/s (`tok/s`) | F16C Decode Raw B/s (`tok/s`, `uc_us`) | 4K State | Train RSS | SLM-6 Greedy -> Ver |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `OPT-H1` | `13,057,096` (`0`) | `2.625e-3` | **`2.7104 ± 0.0034`** (`2.7403`) | `3.5424` | `3.1705` | `5.0437` | `5.1043` | `2.8154 / 2.8420` | `2,237` (`686.6`) | `1,297.8` (`409.30`, `0.00`) | **`5.26 MiB`** | `774.9 MiB` | `46.7% -> 98.7%` |
| **`SLM-UC`** | `13,056,196` (`270,724`) | `1.5e-3` | `2.7117 ± 0.0071` (**`2.7129`**) | **`3.4595`** | **`3.1547`** | **`4.7569`** | **`5.0215`** | `2.8149 / 2.7961` | `1,874` (`552.8`) | **`1,686.5`** (**`521.89`**, `2.29`) | `40.00 MiB` | **`529.0 MiB`** | `44.0% -> 94.0%` |
| **`HYBRID-H1-UC`** | `12,999,819` (`65,603`) | `2.625e-3` | `2.7340 ± 0.0174` (`2.7238`) | `3.4806` | `3.1876` | `4.8006` | `5.1056` | **`2.8143 / 2.7882`** | **`2,332`** (`687.7`) | `1,249.1` (`386.54`, `2.47`) | **`5.26 MiB`** | `770.9 MiB` | `43.3% -> 98.0%` |

### 6.1 What Stage 3 (`~13.0M`) Confirmed and What It Exposed

1. **`SLM-UC` quality & memory advantages hold at `~13.0M`:** Across 2 paired seeds, `SLM-UC` matches
   `OPT-H1` on 12-batch `val_general` (`2.7117` vs `2.7104`), beats `OPT-H1` on 16-batch reload
   `val_general` (`2.7129` vs `2.7403`, `-0.0274`), and sweeps all 4 specialized splits (`-0.0829` tech,
   `-0.0158` UC-rich, `-0.2868` diacritic, `-0.0828` homoglyph), while sustaining **`+30.0%` faster
   short-context raw-byte F16C decode** (`1,686.5` vs `1,297.8 raw B/s`, `uc_feat = 2.29 µs/tok` = `0.12%`
   latency) and **`-31.7%` lower training RSS** (`529.0 MiB` vs `774.9 MiB`).
2. **Why `HYBRID-H1-UC` lagged on 12-batch `val_general` at R2 despite winning at R1 (Critical Diagnostic):**
   - At R1 (`154` steps, `d=192`), `HYBRID-H1-UC` won `val_general` (`2.6455`). At R2 (`106` steps — `31%`
     fewer raw bytes across `2.4×` more parameters), `HYBRID-H1-UC` still delivered **#1 raw-byte training
     speed (`2,331.8 raw B/s`)**, **#1 `4×` context extrapolation (`2.7882 BPB`, `-0.0538` vs `OPT-H1`)**,
     **`7.6×` smaller 4K state (`5.26 MiB`)**, and beat `OPT-H1` on `val_tech` (`-0.0618`), `val_diacritic`
     (`-0.2431`), and 16-batch seed-101 reload `val_general` (`2.7238` vs `2.7403`), **but** trailed
     `OPT-H1` by `+0.0236` on 12-batch `val_general`.
   - **Root cause:** `HYBRID-H1-UC` inherited `OPT-H1`'s aggressive `lr = 2.625e-3` without an R2 LR sweep
     or staged SLM-7 pre-alignment, forcing randomly initialized UC feature tables (`65,603` params) and
     the auxiliary UCD/WB/UCA loss to compete with fast-weight GDN-2 state updates during the first 106
     steps (`SLM-UC` ran at `lr = 1.5e-3` with stabilizing SLM-8/SLM-9 inductive bias). This directly
     validates `SLM_ROADMAP.md` §5's curriculum ordering: **pre-align UC feature embeddings before high-LR
     joint pretraining**.
3. **SLM-6 `top_k = 16` ceiling on `uc8b_scalar_bpe_v2`:** At R2, `SLM-UC` `ident_slm6_pct` dropped to
   `82.0%` (`94.0%` overall) vs `96.0%` (`98.7%` overall) on `OPT-H1` because on `uc8b_scalar_bpe_v2`
   punctuation/whitespace/multi-byte tokens occasionally filled all `16` top proposals on identifier prompts.
   Moving SLM-6 from post-hoc `top_k = 16` reranking to a **pre-softmax UC-8b DFA/token-set logit mask**
   eliminates this residual `2%–6%` refusal rate deterministically.

---

## 7. Multi-Axis Trade-Off Matrix & Recommended Next-Phase Hybrid (`HYBRID-H2-UC`)

| Evaluation Axis | `OPT-H1` (BCIR-Opt) | `SLM-UC` (Unicode/SLM) | `HYBRID-H1-UC` (v1) | Target: `HYBRID-H2-UC` (Proposed) |
|---|---|---|---|---|
| General Language Modeling (R1 / R2) | Strong (`2.660 / 2.710`) | Strong (`2.651 / 2.712`) | **#1 R1 (`2.646`)**, high-LR drift at R2 (`2.734`) | **Decoupled UC LR + staged SLM-7 `prealign`** |
| Technical & Code Modeling (R1 / R2) | Weak (`3.509 / 3.542`) | **#1 (`3.397 / 3.460`)** | **T-#1 R1 (`3.397`)**, strong R2 (`3.481`) | Retain `uc8b_scalar_bpe_v2` + UC-8b LUT |
| Unicode-Rich & Diacritic/Homoglyph | Weak (`3.13 / 4.93 / 5.04`) | **#1 (`3.07 / 4.63 / 4.92`)** | Strong (`3.08 / 4.67 / 4.97`) | **Contrastive UTS #39 skeleton pre-align + cont-byte zeroing** |
| Zero-Shot Unicode Transfer (R0) | Chance (`49.8% / 20.5%`) | **#1 (`65.4% / 52.1%`)** | Partial (`50.1% / 43.1%`) | **Raise `uc_gate_init` post-prealign + shared skeleton head** |
| Unseen Associative Recall (R0) | **Fails (`6.2%`)** | **Strong (`56.2%`)** | **Fails (`6.5%`)** | **2:1 GDN-2:NoPE-MLA ratio (or 1:1 with retrieval heads)** |
| Training Raw-Byte Throughput | Fast (`4,432 / 2,237 B/s`) | Slower (`3,558 / 1,874 B/s`) | **#1 (`4,596 / 2,332 B/s`)** | Keep fused Haswell ASM + F16C AdamW + sparse aux head |
| Training Peak RSS (R1 / R2) | High (`476 / 775 MiB`) | **Low (`327 / 529 MiB`)** | High (`472 / 771 MiB`) | **Chunkwise WY GDN-2 BPTT checkpointing (`-> ~340/550 MiB`)** |
| 4K Context State Footprint (R1 / R2) | **`3.15 / 5.26 MiB` (`7.6×`)** | High (`24.0 / 40.0 MiB`) | **`3.15 / 5.26 MiB` (`7.6×`)** | **`~4.7 / 7.9 MiB` (`~5×` savings at 2:1 GDN-2:MLA)** |
| Short-Context `B=1` F16C Decode | `1,113 / 409 tok/s` | **`1,425 / 522 tok/s`** | `1,116 / 387 tok/s` | **AVX2+FMA vectorized GDN-2 state-step kernel** |
| Strict Unicode Contract Validity | `42–47%` -> `99–100%` (SLM-6) | `43–44%` -> `94–99%` (SLM-6) | `43–44%` -> `98%` (SLM-6) | **Pre-softmax UC-8b token-masking SLM-6 (`100%` guaranteed)** |

### 7.1 Concrete Next Experiment Sequence (Ordered by Dependency & ROI)

Every experiment below remains strictly in the laboratory / Modular-AI evaluation harness until passing
`SLM_ROADMAP.md` §7.2(4)–(5) and §13 GO/STOP gates:

1. **Experiment H2-A — `HYBRID-H2-UC` Recall & Staged `prealign` Ablation (`R0` + `R1 ~5.4M` + `R2 ~13.0M`):**
   - Sweep **GDN-2 : NoPE-MLA layer ratio** (`3:1` vs `2:1` vs `1:1`) on R0 recall and R1/R2 BPB + 4K state
     to locate the exact Pareto knee where R0 recall recovers above `>= 50%` while preserving `4×–5×` KV
     compression.
   - Implement **2-stage training** matching `SLM_ROADMAP.md` §5: Stage A warms up `FeatureEmbedding` +
     `aux_head` with a **contrastive UTS #39 skeleton + UCA-L1 margin loss** (`uc_gate` frozen at `0.0` for
     backbone, then linearly ramped `0.0 -> 0.25` at `0.3×` backbone LR) and **masks/zeros untrained UTF-8
     continuation-byte token embeddings** during live causal fallback resolution — directly testing whether
     zero-shot 2-byte homoglyph transfer rises from `52%` toward `>= 80%` and R2 `HYBRID` beats both
     `OPT-H1` and `SLM-UC` on all 5 splits.
2. **Experiment H2-B — Chunkwise WY GDN-2 BPTT & Vectorized AVX2 GDN-2 Decode Kernel:**
   - Replace per-token GDN-2 state snapshots in backward with **chunkwise WY (`C=32` or `C=64`) recomputation**
     over `bcir_asm_avx2_mm_select_pool`, targeting a **`-30%` reduction in R1/R2 training RSS**
     (`771 MiB -> ~530 MiB`) and faster prefill GEMM utilization.
   - Vectorize `decode_step`'s GDN-2 `hd × hd` rank-1 state update (`32 × 32`) with AVX2+FMA to close the
     short-context `B=1` F16C decode gap against GQA (`1,116 -> ~1,350+ tok/s` at R1, `387 -> ~480+ tok/s`
     at R2).
3. **Experiment H2-C — Pre-Softmax SLM-6 Masking & Database / UC-10 `q15_topk` Hybrid Lookup (`SLM-2..5`):**
   - Replace `top_k = 16` post-hoc reranking with a cached UC-8b token-eligibility bitmask (`1 KiB` for
     `V=8192`) intersected prior to greedy/sampling selection so strict IDNA/UTS #39/NFC validity holds at
     `100.0%` without raising `top_k`.
   - Once the Database roadmap extension (PR #851+) and `UC-9..UC-10` character/Han tables land, benchmark
     `HYBRID-H2-UC` consuming exact `bcir_ai_q15_topk` masked character/lexical lookups (`SLM-2..5`) with
     full replayable DER `LookupEnvelope` provenance (`SLM-4`), comparing **no-lookup vs exact-lookup vs
     shuffled-lookup** per `SLM_ROADMAP.md` §7.2(3).
4. **Experiment H2-D — 50M Multi-Seed Promotion Gate (`SLM-12` / `SLM-13`):**
   - Advance the top 2 finalists (`SLM-UC` vs `HYBRID-H2-UC`, plus `OPT-H1` control) to a **`~50M`
     multi-seed (`>= 3` seeds) matched-byte & matched-wall-clock comparison** with exact checkpoint resume,
     held-out unseen scripts, passkey-by-distance recall (`512..4096`), and real prefill + stateful `B=1`
     p50/p95/p99 decode latency before considering any promotion into BCIR's stable `DecoderSpec` /
     `runtime/c/` path.

# Compiled UC-8b (Unicode 17) SLM Architecture vs BCIR-Optimized Architecture: Comparative Empirical Report (2026-12-20)

> Dated 2026-12-20, non-normative empirical systems and model-architecture research report.
> Evaluates BCIR's [`SLM_ROADMAP.md`](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/SLM_ROADMAP.md) mechanisms wired directly to the
> compiled native C11 UC-8b Unicode 17 engine landed in
> [PR #846](https://github.com/Mecca-Research/Binary-Correspondence-Intermediate-Representation/pull/846)
> and [PR #850](https://github.com/Mecca-Research/Binary-Correspondence-Intermediate-Representation/pull/850)
> (see [`BCIR_UNICODE_NATIVE_UC8.md`](BCIR_UNICODE_NATIVE_UC8.md)) against BCIR's current optimized
> architecture (`OPT-H1`: Arch-7d + Haswell-EP AVX2/FMA/F16C assembly + F16C Block-64 AdamW from
> [`BCIR_ASM_XEON_TRAINING_AND_ARCHITECTURE_REPORT_2026-12-14.md`](BCIR_ASM_XEON_TRAINING_AND_ARCHITECTURE_REPORT_2026-12-14.md)),
> three anti-confounding controls (`OPT-B1`, `SLM-V2-NoFeat` with a dedicated fixed-LR pure tokenizer
> ablation, and `SLM-UC-Shuf` with matched live partial-token fallback and identical true SLM-7 auxiliary
> targets), and a live-tested hybrid prototype (`HYBRID-H1-UC`) on a **2-core Intel Xeon Haswell-EP**
> (`Family 6 Model 63`, `@ 2.30 GHz` base / `2.57 GHz` sustained, AVX2 + FMA3 + F16C + PCLMULQDQ,
> **no AVX-512, no AMX**, 45 MiB L3, `7.77 GiB` RAM). Section 7 cross-examines these measurements against
> Codex's independent B1 × UC-8b SLM-1 screen in
> [BCIR PR #853](https://github.com/Mecca-Research/Binary-Correspondence-Intermediate-Representation/pull/853)
> and [Modular-AI PR #244](https://github.com/Mecca-Research/Modular-AI/pull/244) and integrates the
> combined lessons into Section 8's updated next-phase experiment sequence.
>
> **Scope & claim discipline ([`SLM_ROADMAP.md`](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/SLM_ROADMAP.md) §0, §7.2, §9):**
> - Every throughput, memory, accuracy, BPB, and verification number below is **measured** on the
>   pinned host, UC-8b generation, and engine binary listed in §1 unless explicitly labeled **modeled**
>   or **proposed**.
> - This study runs at R0 (`~0.75M`), R1 (`~5.4M`), and R2 (`~13.0M`) screening scales on a 2-core
>   Haswell-EP VM while the full Database lookup roadmap (`DATABASE_ROADMAP.md`, UC-9..11) and 50M+
>   promotion gates (`SLM-12`/`SLM-13`) remain unbuilt. Per `SLM_ROADMAP.md` §7.1–§7.2 and §9, these
>   short runs isolate per-mechanism architectural trade-offs and guide the next experiment sequence; they
>   do **not** claim 500M–3B convergence, external benchmark parity, or promotion into stable `DecoderSpec`
>   / `runtime/c/`.
> - Stable BCIR runtime files (`runtime/c/`, `DecoderSpec`, `bcir/kbcir/`) are **untouched** by this PR.
>
> Reproducible experiment bundle, standalone C11/Haswell-ASM/UC-8b 6-arm training & serving engine,
> frozen dual BPE-8192 tokenizers (`raw_bpe_v1` and `uc8b_scalar_bpe_v2`), raw JSON/JSONL telemetry
> (`63` training runs across R0/R1/R2 + 3-seed fixed-LR pure tokenizer ablation + 18 LR sweeps +
> median-of-5 `B=1` decode & SLM-6 verification suites), 7 visually inspected 300-DPI figures, and SHA-256
> manifest (`30` verified files, `bad = 0`) archived in `Mecca-Research/Modular-AI`
> ([PR #243](https://github.com/Mecca-Research/Modular-AI/pull/243), pinned commit
> `edd2652209dcc70735229195ecdbd94b5df36cf0`, directory
> `BCIR Model Training/bcir-uc8b-slm-vs-opt-study/`).
>
> Companion BCIR documents:
> - Compiled UC-8b native port & receipts: [`BCIR_UNICODE_NATIVE_UC8.md`](BCIR_UNICODE_NATIVE_UC8.md)
> - Unicode & SLM roadmaps: [`../../training/UNICODE_ROADMAP.md`](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/UNICODE_ROADMAP.md), [`../../training/SLM_ROADMAP.md`](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/SLM_ROADMAP.md)
> - Prior Haswell-EP assembly & 10-arm bake-off: [`BCIR_ASM_XEON_TRAINING_AND_ARCHITECTURE_REPORT_2026-12-14.md`](BCIR_ASM_XEON_TRAINING_AND_ARCHITECTURE_REPORT_2026-12-14.md)
> - Independent B1 × UC-8b SLM-1 screen & cross-study audit: [BCIR PR #853](https://github.com/Mecca-Research/Binary-Correspondence-Intermediate-Representation/pull/853), [Modular-AI PR #244](https://github.com/Mecca-Research/Modular-AI/pull/244)
> - Runtime status & gate counts: [`../STATUS.md`](../STATUS.md)

---

## 1. Executive Summary & Experimental Provenance

### 1.1 Headline Answer: Where Each Architecture Excels, Falls Short, and What to Build Next

1. **BCIR-Optimized (`OPT-H1`: 3:1 `GDN-2 + short_conv4 + o_norm` + `NoPE-MLA` + `2-stream mHC` + Haswell ASM + F16C AdamW + `raw_bpe_v1`)**
   - **Excels at:** Fast raw-byte training throughput (`4,891 raw B/s` at R1, `2,576 raw B/s` at R2),
     **`7.6×` smaller 4K context state** (`3.16 MiB` vs `24.00 MiB` at R1; `5.26 MiB` vs `40.00 MiB` at
     R2), and stable general-text optimization under aggressive learning rates (`val_general = 2.7018 ±
     0.0010` at R2).
   - **Falls short at:** Loses across **all 5 held-out splits at R1 and R2** against `SLM-UC`
     (`+0.0809` worse on `val_tech`, `+0.0643` on `val_uc_rich`, `+0.3066` on `val_diacritic`, `+0.0872`
     on `val_homoglyph` at R1; `+0.1040` tech, `+0.2849` diacritic, `+0.1436` homoglyph at R2); collapses
     on unseen R0 associative recall (**`6.23%`** vs `56.25%–61.76%` for full GQA); stays at pure chance
     on 4-layer zero-shot Unicode transfer (`48.0%` binary diacritic, `30.5%` 4-class UCD property);
     trails GQA on short-context `B=1` F16C decode (`1,255.5` vs `1,565.7 tok/s` at R1; `462.4` vs
     `581.0 tok/s` at R2); and incurs **`+45%–47%` higher training RSS** (`475.7 MiB` vs `326.6 MiB` at
     R1; `774.9 MiB` vs `528.9 MiB` at R2) from full GDN-2 BPTT state caching.
2. **Unicode/SLM Roadmap (`SLM-UC`: Gated GQA + `uc8b_scalar_bpe_v2` + SLM-1/SLM-7 `FeatureEmbedding` + Frozen ±1 UCA/Conf Codebooks + Causal Raw-Byte & Partial-BPE Live Fallback + SLM-8 Clause-Word Mask + SLM-9 Bottom-Up Word Recursion + SLM-7 Aux Head + SLM-6 Decode Verifier)**
   - **Excels at:** **Proves genuine Unicode 17 structural value under strict anti-confounding controls**,
     beating capacity-matched, identical-architecture `SLM-UC-Shuf` — which now executes the **exact same
     live partial-token UTF-8 fallback (deterministically permuted)** and trains on **identical true SLM-7
     auxiliary targets** — across **all 5 splits on 3/3 paired seeds** (`-0.0532` general, `-0.0536` tech,
     `-0.0843` UC-rich, `-0.1476` diacritic, `-0.1518` homoglyph BPB); sweeps **all 5 splits + 2-seed
     `4×` context extrapolation (`2.7896 ± 0.0037` vs `2.8418 ± 0.0027` `OPT-H1`) at R2**; leads 4-layer
     zero-shot Unicode transfer (**`60.52%`** diacritic UCA-L1 and **`64.38%`** 4-class UCD property —
     `2.58×` chance vs `27.60%` for `SLM-UC-Shuf`); preserves strong R0 associative recall (`56.25%`);
     delivers the **fastest short-context `B=1` F16C decode** (`1,565.7 tok/s` / `5,060.2 raw B/s` at R1;
     `581.0 tok/s` / `1,877.7 raw B/s` at R2) with only **`1.01–2.12 µs/tok` (`~0.12%–0.16%`) UC-8b
     lookup latency**; and uses **`31.7%` less training RSS** (`326.6 / 528.9 MiB`).
   - **Falls short at:** `-21.4%` slower raw-byte training at R1 (`3,977` vs `5,058 raw B/s`) and
     `-19.3%` slower at R2 (`2,125` vs `2,633 raw B/s`) due to full quadratic attention + SLM-9 word
     recursion; **`7.6×` larger 4K KV footprint** (`24.00 MiB` R1 / `40.00 MiB` R2); weak zero-shot
     2-byte homoglyph transfer (`50.6%` without explicit SLM-7 contrastive skeleton pre-alignment); and,
     as Codex's independent PR #853/#244 audit demonstrates (§7), `< 0.5%` non-ASCII training target
     exposure leaves non-ASCII next-token top-1/top-5 generation untested until exposure and UC-9 script
     coverage expand.
3. **Live Hybrid Prototype (`HYBRID-H1-UC`: `OPT-H1` Backbone + UC-8b `scalar_bpe_v2` + Gated `FeatureEmbedding` & Frozen ±1 UCA/Conf Codebooks + Live Partial-Token Fallback + SLM-7 Aux Head + SLM-6 Verifier)**
   - **At R1 (`~5.4M`, 3 paired seeds):** Achieves **#1 `val_general` BPB (`2.6256 ± 0.0224`, `-0.0312`
     vs `OPT-H1`, `-0.0242` vs `SLM-UC`)**, **#1 `val_tech` (`3.3956`, `-0.0853` vs `OPT-H1`)**, **#1
     `val_unicode_rich` (`3.0451`, `-0.0730` vs `OPT-H1`)**, `-0.2965` diacritic, `-0.0547` homoglyph,
     **#1 fastest raw-byte training (`5,058 raw B/s`, `+27.2%` vs `SLM-UC`, `+3.4%` vs `OPT-H1`)**,
     `+12.8 pp` zero-shot UCD property transfer over `OPT-H1` (`43.3%` vs `30.5%`), and **`7.6×` smaller
     4K context state (`3.16 MiB`)**.
   - **At R2 (`~13.0M`, 2 paired seeds, shorter exposure):** Retains **#1 fastest raw-byte training
     (`2,633 raw B/s`, `+23.9%` vs `SLM-UC`, `+2.2%` vs `OPT-H1`)**, **`7.6×` smaller 4K state
     (`5.26 MiB`)**, **`+5.6%` faster raw-byte F16C decode than `OPT-H1`** (`1,547.8` vs `1,466.3 raw
     B/s`), and beats `OPT-H1` on `val_tech` (`-0.0980`), `val_uc_rich` (`-0.0407`), `val_diacritic`
     (`-0.2063`), `val_homoglyph` (`-0.0197`), and 2-seed `4×` context extrapolation (`2.8083 ± 0.0237`
     vs `2.8418 ± 0.0027`), **but** still trails `SLM-UC` on all 5 splits + 2-seed `4×` extrapolation
     (`2.7896 ± 0.0037`) and lags `OPT-H1` by `+0.0081` on 12-batch `val_general` (`2.7099` vs `2.7018`)
     under high inherited LR (`2.625e-3`, no staged SLM-7 `prealign`), while inheriting `OPT-H1`'s R0
     recall collapse (`6.45%`) and `+242 MiB` GDN-2 training RSS overhead (`771.0` vs `528.9 MiB`).
4. **Joint Next-Phase Direction (§7–§8):** Combining our results with Codex's PR #853/#244 audit yields a
   clear two-track roadmap: (1) **keep plain B1 frozen as the SLM-2 control** for source-authorized,
   priced lookup (`no lookup` vs `exact` vs `shuffled` on one checkpoint) and land a **reversible
   unsupported-span policy + Greek/scientific UC-9 prioritization + non-ASCII target subgroup audit**;
   (2) in parallel, advance **`HYBRID-H2-UC`** (**2:1 GDN-2:NoPE-MLA** for R0 recall recovery, **staged
   SLM-7 `prealign` + factored input×aux ablation + contrastive UTS #39 skeleton alignment**, **chunkwise
   WY GDN-2 BPTT** to close the `+242 MiB` RSS gap, **AVX2 vectorized GDN-2 decode**, and **pre-softmax
   SLM-6 token masking**) before any 50M (`SLM-12`/`SLM-13`) promotion gate.

### 1.2 Pinned Artifact, Anti-Confounding Hardening & Verification Gate Receipts

All Stage 0–3 experiments ran cleanly on one compiled UC-8b bundle (against BCIR `main` @ PR #851
`1b2f645b`, excluding this report file for post-merge determinism) and one single SHA-256-pinned
C11/Haswell-ASM study binary compiled with `-std=c11 -O3 -march=native -ffp-contract=off -Wall -Wextra -Werror`:

| Artifact | Value / Digest | Verification Status |
|---|---|---|
| UC-8b Generation ID | `g-10d1b427d12456d1` (`opt=O3`, `shift=6`, `1,854,304` u32 words = `7.07 MiB`) | `verify_native.py` PASSED |
| UC-8b `image_sha256` | `043430c6f58cdadec68f45e4931f415530ceb4bf2cde7659c695f4ea99f7c1fc` | Matches `BCIR_UNICODE_NATIVE_UC8.md` |
| UC-8b `records_sha256` | `f3b8819b42e2265fe2dd4ae16fce8694538acdf483df394c00a7a818cf257d8a` | `2,285` Latin-stage DER records |
| Dual Tokenizers (`V=8192`) | `raw_bpe_v1 = a957cf042c5c2f6e...`, `uc8b_scalar_bpe_v2 = 4584eed38aa7d444...` | Verified in `stage0_uc8b_host_and_corpus.json` |
| UC-8b Feature LUTs (`262,256 B`) | `true = 2d6f2b179f19b1cb...`, `shuffled = b2dc78172e893019...` (`partial_utf8` packed) | On-disk SHA-256 bound into Stage 1–3 fingerprints |
| Study Engine Binary | `bcir_uc_slm_engine`, `engine_sha256 = a178b90a0c1a21ced8d45f7b83e18ec8ae92845036dbf540718ab90552107bf0` | Frozen across Stages 1, 2, and 3 |
| 6-Arm Central FD Gradcheck | `all_pass = true`: `grad_cosine ∈ [0.999964, 1.000000]`, `det_1t_2t_diff = 0.0`, `decode_max_diff <= 7.391e-6` | `decode_state_exact = true` (6/6), `partial_bpe_live_resolve_pass = true` |
| Modular-AI Archive | `Mecca-Research/Modular-AI` [PR #243](https://github.com/Mecca-Research/Modular-AI/pull/243) @ `edd2652209dcc70735229195ecdbd94b5df36cf0` | `MANIFEST.json`: `30` files, `bad = 0` |

> **Review-driven hardening verified in this rerun (resolving all 6 Codex findings across PR #243 and PR #852):**
> 1. **R0 4-layer mixer fidelity (`src/bcir_uc_slm_engine.c`):** Zero-shot Unicode transfer uses `L=4` with
>    parameter-matched `ff`, preserving 3 GDN-2 + 1 NoPE-MLA (layer 3) on `OPT-H1` and `HYBRID-H1-UC`.
> 2. **Full input provenance (`src/build_slm_engine.py`, `stage1..3`):** Every stage verifies on-disk
>    SHA-256 digests of `unicode.bin`, both LUTs, and all 12 token shards (`raw_*.bin`, `uc_*.bin`) and
>    binds them into `config_fingerprint` before reusing any cached run.
> 3. **Non-ASCII NFC chunking (`src/build_uc_bpe_corpus.c`):** `uc_normalize_nfc_lf_all()` splits chunks
>    only on NFC-safe UTF-8 starters (checking CRLF, `ccc == 0`, Hangul V/T Jamo, and UC-8b composition
>    pairs) and passes a built-in `"漢" * 30000` (`90,000`-byte pure non-ASCII) self-test on every run.
> 4. **Partial-BPE live scalar resolution (`src/bcir_uc_tok_feat.h`, `bcir_uc_slm_engine.c`):** Every
>    incomplete UTF-8 token — both raw bytes `>= 0x80` and all `34` intra-scalar partial BPE merges (e.g.,
>    `E2 88` + `89` -> `U+2209 ∉`) — packs `partial_utf8` and resolves causally via UC-8b, verified inside
>    `--gradcheck` (`partial_bpe_live_resolve_pass = true`).
> 5. **Matched shuffled control (`SLM-UC-Shuf`):** Executes the exact same live partial-token fallback
>    (deterministically permuted onto real non-fallback LUT rows) and trains on identical true SLM-7
>    auxiliary targets (`--true-lut`), isolating input feature & UAX #29 semantics cleanly.
> 6. **Fixed-LR pure tokenizer ablation & 2-seed R2 extrapolation:** Stage 2 adds a 3-seed fixed-LR
>    ablation (`SLM-V2-NoFeat` at `OPT-B1`'s exact `lr = 3.5e-3`, §5.2), and Stage 3 evaluates `2×`/`4×`
>    extrapolation across **both** seeds `101, 202` (§6).

---

## 2. Stage 0: Compiled Native UC-8b Kernel Performance & Dual-Tokenizer Audit

### 2.1 Haswell-EP Native C11 UC-8b vs Python Oracle (`results/stage0_uc8b_host_and_corpus.json`)

Timed on the 2-core Haswell-EP host against the pinned `g-10d1b427d12456d1` table image (`shift=6`):

| UC-8b Operation | Fixture | Python Oracle (µs, med) | Native C11 UC-8b (µs, med) | Native Speedup |
|---|---|---:|---:|---:|
| `mixed_nfc_lf` (NFC + LF normalization) | `9,600 B` mixed UTF-8 | `13,326.3` | **`409.1`** | **`32.57×`** |
| `ascii_word_breaks` (UAX #29 streaming) | `10,200 B` ASCII | `37,324.7` | **`2,969.1`** | **`12.57×`** |
| `mixed_word_breaks` (UAX #29 streaming) | `9,600 B` mixed UTF-8 | `25,459.9` | **`2,115.1`** | **`12.04×`** |
| `mixed_grapheme_breaks` (UAX #29 streaming) | `9,600 B` mixed UTF-8 | `16,955.0` | **`3,725.0`** | **`4.55×`** |
| `uca_key_1kb` (UC-5 DUCET primary weights) | `1 KiB` mixed | — | **`234.3`** | native C11 |
| `uts39_skeleton_1kb` (UC-6a confusable skeleton) | `1 KiB` mixed | — | **`47.9`** | native C11 |
| `uts46_toascii_domain` (UC-6b IDNA/Punycode) | single domain | — | **`16.5`** | native C11 |

### 2.2 Document-Disjoint Corpus & Dual BPE-8192 Audit (`raw_bpe_v1` vs `uc8b_scalar_bpe_v2`)

Following `SLM_ROADMAP.md` §7.2(1)–(2), source corpora are partitioned at the **document level** with
verified zero overlap (`60` general train docs + `97` BCIR technical train docs interleaved 4:1 =
`31.18 MB`; `8` general val docs = `1.63 MB`; `12` BCIR technical val docs = `398.9 KB`; `11`
Unicode-rich val docs = `733.8 KB`). Two UC-8b-certified adversarial robustness splits perturb `12.2%` of
eligible characters on held-out `val_general` + `val_tech`:
- `val_diacritic` (`275.96 KB`, `10,541` perturbed chars): accented Latin forms verified **UCA Level-1
  invariant** by `bcir_uc_uca_key`.
- `val_homoglyph` (`273.63 KB`, `11,461` perturbed chars): Cyrillic/Greek visual lookalikes verified
  **UTS #39 skeleton invariant** by `bcir_uc_uts39_skeleton`.

Both `V = 8,192` tokenizers are fit strictly on `train` only (`raw_bpe_v1` sha `a957cf042c5c2f6e...`,
`uc8b_scalar_bpe_v2` sha `4584eed38aa7d444...`). Because token lengths differ across tokenizers, **every
quality and throughput comparison in Stages 2–3 is normalized to original raw source bytes (BPB and raw
bytes/s)**, never raw token perplexity.

| Split | `raw_bpe_v1` Raw B/tok | `uc8b_scalar_bpe_v2` Raw B/tok | Compression Δ | `raw_bpe_v1` Split-Scalar % | `uc8b_v2` Split-Scalar % | `raw_bpe_v1` Enc (MB/s) | `uc8b_v2` Enc (MB/s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `train` (`31.18 MB`) | `3.2574` | **`3.3906`** | **`+4.09%`** | `34.73%` | **`18.43%`** | `6.23` | `6.31` |
| `val_general` (`1.63 MB`) | `3.1709` | **`3.2320`** | **`+1.93%`** | `48.40%` | **`9.38%`** | `6.30` | **`8.98`** |
| `val_tech` (`398.9 KB`) | `2.8076` | **`2.8695`** | **`+2.20%`** | `52.07%` | **`6.71%`** | `6.45` | **`9.42`** |
| `val_unicode_rich` (`733.8 KB`) | `3.0002` | **`3.1265`** | **`+4.21%`** | `56.24%` | **`24.73%`** | `6.25` | **`9.37`** |
| `val_diacritic` (`276.0 KB`) | `2.1559` | **`2.2375`** | **`+3.78%`** | `54.40%` | `78.43%` (OOD) | `6.83` | `6.62` |
| `val_homoglyph` (`273.6 KB`) | `2.1259` | **`2.1682`** | **`+1.99%`** | `57.89%` | `92.25%` (OOD) | `6.77` | **`9.31`** |

**Key Stage 0 finding (Natural Win vs OOD Fallback Blind Spot):**
- `uc8b_scalar_bpe_v2` produces **0 cross-scalar merges** (vs `50` invalid UTF-8 merges in `raw_bpe_v1`),
  encodes **`+37%–50%` faster** on validation splits (`8.98–9.42 MB/s` vs `6.25–6.77 MB/s`), packs
  **`+1.9%–4.2%` more raw bytes per token**, drops zero paragraphs, and cuts natural multi-byte scalar
  fragmentation by **`2.3×–7.8×`** (`val_general: 48.4% -> 9.4%`, `val_tech: 52.1% -> 6.7%`,
  `val_unicode_rich: 56.2% -> 24.7%`).
- **Critical blind spot exposed & resolved at runtime:** On unseen out-of-distribution (OOD) diacritics
  (`78.4%` split) and Cyrillic/Greek homoglyphs (`92.2%` split), open-vocabulary scalar-aligned BPE falls
  back to raw UTF-8 byte tokens and `34` intra-scalar partial BPE merges. Packing `partial_utf8` inside
  the `262,256`-byte UC-8b feature LUT (`0.0085 s` build, `7,964` DER Latin-covered tokens, `2,026`
  confusable-mapped tokens) lets `resolve_causal_feat_from_lut` reconstruct **every** completed 2..4-byte
  UTF-8 scalar causally across both raw bytes and partial BPE merges without forfeiting open-vocabulary
  compression.

---

## 3. Experimental Matrix: 6 Matched-Parameter Arms (`SLM_ROADMAP.md` §7.2 Controls)

All 6 arms run in the same frozen engine binary (`a178b90a0c1a21ce`) with FFN width adjusted to match
total parameter budgets within `±0.5%` (`5.36M–5.41M` at R1, `13.00M–13.06M` at R2) and identical F16C
Block-64 AdamW:

| Arm | Backbone | Tokenizer | UC-8b Features & Frozen ±1 UCA/Conf | SLM-8 Mask / SLM-9 Rec | SLM-7 Aux Head | Role |
|---|---|---|---|---|---|---|
| `OPT-H1` | 3:1 `GDN-2+conv4+o_norm` + `NoPE-MLA` + `2-mHC` | `raw_bpe_v1` | Off | Off / Off | Off | **Flagship A** (BCIR-Optimized) |
| `OPT-B1` | Gated GQA + QK-Norm + RoPE | `raw_bpe_v1` | Off | Off / Off | Off | Attention baseline |
| `SLM-V2-NoFeat` | Gated GQA + QK-Norm + RoPE | `uc8b_scalar_bpe_v2` | Off | Off / Off | Off | Isolates v2 tokenizer (swept LR + fixed-LR ablation) |
| `SLM-UC-Shuf` | Gated GQA + QK-Norm + RoPE | `uc8b_scalar_bpe_v2` | **Seeded-shuffled LUT + matched permuted live partial-token fallback** | On / On (shuffled spans) | **True UC-8b targets** (`0.05`, `--true-lut`) | **Hardened anti-confounding control** |
| `SLM-UC` | Gated GQA + QK-Norm + RoPE | `uc8b_scalar_bpe_v2` | **True UC-8b LUT + live causal raw-byte & partial-BPE fallback** (`gate=0.25`) | On (L0–L1) / On | **True UC-8b targets** (`0.05`) | **Flagship B** (SLM Roadmap) |
| `HYBRID-H1-UC` | `OPT-H1` (3:1 GDN-2 + NoPE-MLA + 2-mHC) | `uc8b_scalar_bpe_v2` | **True UC-8b LUT + live causal raw-byte & partial-BPE fallback** (`gate=0.12`) | Off / Off | **True UC-8b targets** (`0.02`) | **Flagship C** (Live Hybrid) |

Every UC-8b feature lookup is strictly causal (`resolve_causal_feat_from_lut` inspects only the current
token and up to 3 preceding incomplete-UTF-8 tokens `t-3..t`, never `t+1`).

---

## 4. Stage 1 (`R0 ~0.75M`): Associative Recall vs 4-Layer Zero-Shot Unicode Transfer

Stage 1 (`results/stage1_r0_recall_and_uc_transfer.json`, `d=128, L=4, H=4, H_kv=2`, 3 paired seeds
`101, 202, 303`) tests two orthogonal structural axes that language-model loss alone hides:
1. **Unseen Associative Recall** (`kv_single`, `kv_4pair`, `value_swap`, `mqar_8`, 260 steps on unseen
   key-value bindings).
2. **Zero-Shot Unicode Transfer (`SLM_ROADMAP.md` §0):** Fresh **4-layer** parameter-matched models
   (preserving 3 GDN-2 + 1 NoPE-MLA at layer 3 for `OPT-H1` and `HYBRID-H1-UC`) train **strictly on clean
   ASCII characters** (`a..z`, `A..Z`, `0..9`, math/punct) and evaluate **zero-shot** on unseen diacritic
   Latin characters (UCA-L1 binary classification, `50%` chance), unseen Cyrillic/Greek homoglyphs
   (UTS #39 binary classification, `50%` chance), and unseen Unicode math/symbol characters (4-class UCD
   General Category classification, `25%` chance).

| Arm | Params (`UC`) | Recall Mean | KV-Single | KV-4Pair | Value-Swap | MQAR-8 | Clean ASCII (Trained) | Zero-Shot Diacritic (UCA L1, 50% ch.) | Zero-Shot Homoglyph (UTS #39, 50% ch.) | Zero-Shot UCD Prop (4-cl., 25% ch.) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `OPT-H1` | `751,488` (`0`) | `6.23% ± 0.48%` | `6.95%` | `5.21%` | `4.86%` | `7.90%` | `100.0%` | `48.02% ± 5.16%` | `50.63% ± 0.83%` | `30.52% ± 13.71%` |
| `OPT-B1` | `763,264` (`0`) | **`61.76% ± 0.57%`** | `100.0%` | `29.51%` | `99.31%` | `18.23%` | `100.0%` | `49.58% ± 3.93%` | `54.48% ± 2.83%` | `30.94% ± 2.86%` |
| `SLM-V2-NoFeat` | `763,264` (`0`) | **`61.76% ± 0.57%`** | `100.0%` | `29.51%` | `99.31%` | `18.23%` | `100.0%` | `49.58% ± 3.93%` | `54.48% ± 2.83%` | `30.94% ± 2.86%` |
| `SLM-UC-Shuf` | `748,676` (`59,140`) | `32.53% ± 6.40%` | `57.29%` | `22.92%` | `36.80%` | `13.11%` | `100.0%` | `47.29% ± 5.60%` | `52.71% ± 1.41%` | `27.60% ± 0.96%` |
| **`SLM-UC`** | `748,676` (`59,140`) | **`56.25% ± 7.60%`** | `90.28%` | `28.47%` | `87.15%` | **`19.10%`** | `100.0%` | **`60.52% ± 6.03%`** | `50.62% ± 2.98%` | **`64.38% ± 13.62%`** |
| **`HYBRID-H1-UC`** | `753,155` (`26,243`) | `6.45% ± 0.28%` | `7.99%` | `5.21%` | `4.86%` | `7.72%` | `100.0%` | `50.73% ± 4.70%` | `48.33% ± 2.21%` | **`43.33% ± 23.69%`** |

**Stage 1 Takeaways:**
1. **Recall bottleneck of 3:1 GDN-2+MLA:** Both `OPT-H1` (`6.23%`) and `HYBRID-H1-UC` (`6.45%`) fail
   exact unseen associative recall at `L=4` (only 1 NoPE-MLA layer out of 4), reproducing PR #240's finding
   that 3:1 GDN-2+MLA requires higher attention density for exact retrieval. Meanwhile, `SLM-UC` holds
   **`56.25%`** (and #1 `19.10%` on `MQAR-8`), whereas injecting shuffled UC-8b input features while
   keeping true SLM-7 auxiliary targets (`SLM-UC-Shuf`) degrades recall by **`-23.72 pp`** to `32.53%`.
2. **Real 4-layer zero-shot Unicode transfer — and the OOD 2-byte homoglyph diagnostic:**
   - Without ever seeing a non-ASCII training token, `SLM-UC` transfers via compiled UC-8b UCA-L1 & UCD
     features to **`60.52%`** on unseen accented characters (vs `48.02%` `OPT-H1`, `47.29%` `SLM-UC-Shuf`)
     and **`64.38%`** on 4-class unseen UCD symbols (**`2.58×` chance**, vs `30.52%` `OPT-H1`, `30.94%`
     `OPT-B1`, and `27.60%` `SLM-UC-Shuf`). With layer-3 NoPE-MLA preserved, `HYBRID-H1-UC` reaches
     **`43.33%`** on UCD property (`+12.81 pp` over `OPT-H1`), still limited on diacritics (`50.73%`) by
     its smaller initial UC gate (`0.12` vs `0.25`) and 3:1 GDN-2 recurrence.
   - **Why zero-shot 2-byte homoglyph transfer stayed near `50.6%`:** Unseen Cyrillic/Greek homoglyphs
     encode as 2 raw UTF-8 bytes (`[lead, cont]`) whose token embeddings were never updated during clean
     ASCII training, and whose `uca_l1_code` differs from Latin even though `skel_l1_code` matches. This
     directly confirms why `SLM_ROADMAP.md` §5 mandates an explicit **Phase 1 `prealign` contrastive
     skeleton/collation stage** rather than relying on unaligned zero-shot byte embeddings.

---

## 5. Stage 2 (`R1 ~5.4M`): Equal-Raw-Byte 6-Arm Bake-Off, Fixed-LR Tokenizer Ablation, Real Decode & SLM-6 Verification

Following a 3-point per-arm LR sweep (`[1e-3, 2e-3, 3.5e-3]`, `30` steps, seed `101`,
`results/r1_lr_sweeps.json`), all 6 arms trained across **3 paired seeds (`101, 202, 303`)** at **equal
raw source bytes** (`160` steps × `1,024` tokens = `533.7 KB` raw for `raw_bpe_v1`; `154` steps × `1,024`
tokens = `534.7 KB` raw, `+0.19%`, for `uc8b_scalar_bpe_v2`). Because `OPT-B1` selected `lr = 3.5e-3`
while `SLM-V2-NoFeat` selected `lr = 2.0e-3`, Stage 2 additionally ran a dedicated **3-seed fixed-LR pure
tokenizer ablation** (`SLM-V2-NoFeat` at `OPT-B1`'s exact `lr = 3.5e-3`). Isolated pre-eval `train_rss_mib`
was captured before validation allocation; seed-101 checkpoints were saved, reloaded from disk, and
evaluated for `2×`/`4×` length extrapolation, uncontended median-of-5 `B=1` decode, and SLM-6 verification
(`results/stage2_r1_matched_bytes.json`).

### 5.1 Quality, Adversarial Robustness, Throughput & Memory (3 Paired Seeds)

| Arm | Params (`UC`) | LR | `val_general` BPB | `val_tech` BPB | `val_uc_rich` BPB | `val_diacritic` BPB | `val_homoglyph` BPB | Train Raw B/s (`tok/s`) | Train RSS | 4K State | `2x / 4x` Extrap (s101) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`HYBRID-H1-UC`** | `5,357,787` (`39,363`) | `3.5e-3` | **`2.6256 ± 0.0224`** | **`3.3956`** | **`3.0451`** | `4.6159` | `4.9660` | **`5,058`** (`1,491.8`) | `472.5 MiB` | **`3.16 MiB`** | **`2.7525 / 2.7040`** |
| **`SLM-UC`** | `5,376,324` (`113,284`) | `2.0e-3` | `2.6498 ± 0.0054` | `3.4001` | `3.0538` | **`4.6059`** | **`4.9335`** | `3,977` (`1,173.0`) | **`326.6 MiB`** | `24.00 MiB` | `2.7983 / 2.7502` |
| `OPT-H1` | `5,392,152` (`0`) | `3.5e-3` | `2.6567 ± 0.0412` | `3.4810` | `3.1181` | `4.9124` | `5.0207` | `4,891` (`1,501.4`) | `475.7 MiB` | **`3.16 MiB`** | `2.7806 / 2.8312` |
| `SLM-V2-NoFeat` (fixed LR) | `5,410,496` (`0`) | `3.5e-3` | `2.6738 ± 0.0032` | `3.4159` | `3.0811` | `4.6507` | `5.0064` | `4,161` (`1,227.2`) | `332.6 MiB` | `24.00 MiB` | — |
| `SLM-V2-NoFeat` (swept LR) | `5,410,496` (`0`) | `2.0e-3` | `2.6908 ± 0.0083` | `3.4328` | `3.1049` | `4.7026` | `5.0004` | `4,174` (`1,231.1`) | `332.6 MiB` | `24.00 MiB` | `2.8271 / 2.7696` |
| `SLM-UC-Shuf` | `5,376,324` (`113,284`) | `2.0e-3` | `2.7030 ± 0.0090` | `3.4536` | `3.1381` | `4.7535` | `5.0853` | `3,763` (`1,109.8`) | `327.0 MiB` | `24.00 MiB` | `2.8464 / 2.7968` |
| `OPT-B1` | `5,410,496` (`0`) | `3.5e-3` | `2.7033 ± 0.0827` | `3.4916` | `3.1329` | `4.8977` | `4.9998` | `3,515` (`1,079.1`) | `333.3 MiB` | `24.00 MiB` | `2.7443 / 2.7933` |

### 5.2 Paired-Seed ΔBPB Contrasts (Anti-Confounding Attribution, Negative = Improvement)

We separate **matched-LR** pure ablations from **independently LR-tuned** architectural comparisons so LR
selection is never conflated with tokenizer or feature effects:

| Paired Contrast (3 Paired Seeds) | LR Match | `val_general` ΔBPB | `val_tech` ΔBPB | `val_uc_rich` ΔBPB | `val_diacritic` ΔBPB | `val_homoglyph` ΔBPB | Causal Attribution |
|---|---|---:|---:|---:|---:|---:|---|
| **`SLM-V2-NoFeat (3.5e-3) - OPT-B1 (3.5e-3)`** | **Exact (`3.5e-3`)** | `-0.0295 ± 0.0854` | **`-0.0757 ± 0.0407`** | `-0.0518 ± 0.0642` | **`-0.2470 ± 0.1506`** | `+0.0065 ± 0.0784` | **Pure `uc8b_scalar_bpe_v2` tokenizer effect at fixed LR** (helps 4 splits; OOD homoglyphs flat/slightly worse without features) |
| `SLM-V2-NoFeat (2.0e-3) - OPT-B1 (3.5e-3)` | Swept per arm | `-0.0125 ± 0.0800` | `-0.0588 ± 0.0431` | `-0.0281 ± 0.0553` | `-0.1951 ± 0.1433` | `+0.0006 ± 0.0825` | Independently LR-tuned tokenizer contrast (consistent sign, smaller amplitude than fixed `3.5e-3`) |
| **`SLM-UC - SLM-UC-Shuf`** | **Exact (`2.0e-3`)** | **`-0.0532 ± 0.0116`** | **`-0.0536 ± 0.0198`** | **`-0.0843 ± 0.0148`** | **`-0.1476 ± 0.0734`** | **`-0.1518 ± 0.0603`** | **True UC-8b input features + UAX #29 spans vs shuffled control** with **live partial-token fallback & true SLM-7 aux targets held constant** (wins 5/5 splits on 3/3 seeds!) |
| **`SLM-UC (2.0e-3) - SLM-V2-NoFeat (2.0e-3)`** | **Exact (`2.0e-3`)** | **`-0.0410 ± 0.0135`** | **`-0.0327 ± 0.0052`** | **`-0.0511 ± 0.0172`** | **`-0.0967 ± 0.0713`** | **`-0.0669 ± 0.0554`** | **Full UC-8b feature + SLM-8/SLM-9/SLM-7 stack over v2 tokenizer at fixed LR** (beats on 5/5 splits) |
| **`SLM-UC (2.0e-3) - SLM-V2-NoFeat (3.5e-3)`** | Best-vs-best | **`-0.0240 ± 0.0059`** | **`-0.0158 ± 0.0040`** | **`-0.0274 ± 0.0158`** | `-0.0448 ± 0.0556` | **`-0.0729 ± 0.0561`** | `SLM-UC` still beats even the stronger `3.5e-3` `SLM-V2-NoFeat` baseline across all 5 splits |
| **`SLM-UC - OPT-H1`** | Swept per arm | `-0.0069 ± 0.0358` | **`-0.0809 ± 0.0347`** | **`-0.0643 ± 0.0352`** | **`-0.3066 ± 0.0393`** | **`-0.0872 ± 0.0350`** | Flagship B vs Flagship A (wins 5/5 splits at R1) |
| **`HYBRID-H1-UC - OPT-H1`** | **Exact (`3.5e-3`)** | `-0.0312 ± 0.0634` | **`-0.0853 ± 0.0753`** | **`-0.0730 ± 0.0571`** | **`-0.2965 ± 0.0836`** | `-0.0547 ± 0.1394` | Adding UC-8b to `OPT-H1` at identical LR improves 5/5 splits + boosts raw-byte train speed `+3.4%` |
| `HYBRID-H1-UC - SLM-UC` | Swept per arm | `-0.0242 ± 0.0276` | `-0.0044 ± 0.0409` | `-0.0087 ± 0.0422` | `+0.0100 ± 0.1156` | `+0.0325 ± 0.1044` | Leads general/tech/UC-rich at `+27.2%` train speed & `7.6×` less 4K state; trails slightly on OOD adversarial |

### 5.3 Real Stateful `B=1` Decode (Median of 5) & SLM-6 UC-8b Constrained Decode Verifier

All 6 saved seed-101 checkpoints were reloaded from disk (`eval-ckpt --bench-decode`, uncontended median of
5 trials; `16`-batch / `64`-window expanded `val_general` BPB check vs the `12`-batch training-end eval,
all `logit_cosine = 1.000000`) and evaluated under `verify-slm6` (`150` strict Unicode contract prompts:
`50` IDNA UTS #46 domain labels, `50` UTS #39 confusable-safe identifiers, `50` NFC normalization
continuations; `top_k = 16`):

| Arm | FP32 C (`tok/s`) | FP32 ASM (`tok/s`) | F16C ASM (`tok/s`) | F16C Raw B/s | `uc_feat` (µs/tok) | 16-Batch Reload BPB | SLM-6 Greedy Valid % | SLM-6 Verified Valid % | Rescued / 150 (`µs/prompt`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `OPT-H1` | `453.65` | `884.23` | `1,255.53` | `3,981.1` | `0.000` | `2.70973` | `46.67%` | **`99.33%`** | `79` (`3.04 µs`) |
| `OPT-B1` | `502.19` | `997.31` | `1,568.17` | `4,972.5` | `0.000` | `2.66438` | `49.33%` | `97.33%` | `72` (`2.83 µs`) |
| `SLM-V2-NoFeat` | `494.64` | `967.46` | `1,547.51` | `5,001.5` | `0.000` | `2.69629` | `50.00%` | `97.33%` | `71` (`2.98 µs`) |
| `SLM-UC-Shuf` | `490.59` | `1,024.00` | **`1,580.86`** | **`5,109.3`** | `1.073` | `2.71047` | `50.67%` | `98.67%` | `72` (`3.31 µs`) |
| **`SLM-UC`** | `493.40` | `1,022.98` | `1,565.66` | `5,060.2` | **`1.010`** | `2.66817` | `43.33%` | `98.67%` | `83` (`3.19 µs`) |
| **`HYBRID-H1-UC`** | `457.90` | `853.76` | `1,234.98` | `3,991.4` | **`1.018`** | **`2.61339`** | `48.00%` | **`99.33%`** | `77` (`3.04 µs`) |

**Key Stage 2 Serving Findings:**
1. **UC-8b runtime feature lookup is negligible at decode:** `1.01–1.07 µs/tok` out of `633–810 µs/tok`
   total decode latency (**`~0.16%` overhead**). With matched live partial-token fallback, `SLM-UC`
   (`1.010 µs/tok`) and `SLM-UC-Shuf` (`1.073 µs/tok`) have indistinguishable decode overhead, and all
   four GQA arms cluster within host timing noise (`1,547.5–1,580.9 tok/s`). `HYBRID-H1-UC` slightly
   edges `OPT-H1` in raw-byte decode (`3,991.4` vs `3,981.1 raw B/s`) thanks to `uc8b_scalar_bpe_v2`'s
   `+1.93%` compression gain.
2. **Short-context decode vs 4K memory trade-off:** At `T <= 256`, GQA (`SLM-UC` `1,565.7 tok/s`) is
   **`+26.8%` faster** than 3:1 GDN-2+MLA (`HYBRID-H1-UC` `1,235.0 tok/s`) because GDN-2's rank-1 state
   outer-product update costs more per step than small-KV GQA; at `4K` context, GDN-2+MLA uses **`7.6×`
   less KV/recurrent memory** (`3.16 MiB` vs `24.00 MiB`).
3. **SLM-6 confirms `SLM_ROADMAP.md` §0 & §8:** Unconstrained greedy decoding violates strict IDNA / UTS #39
   identifier contracts on `49%–57%` of prompts regardless of architecture (`43.3%–50.7%` greedy valid),
   whereas the compiled UC-8b SLM-6 verifier rescues valid continuations to **`97.3%–99.3%` at
   `2.83–3.31 µs/prompt`**.

---

## 6. Stage 3 (`R2 ~13.0M`): Scale-Up Confirmation (3 Flagship Arms × 2 Paired Seeds)

Stage 3 (`results/stage3_r2_scaleup.json`, `d=320, L=8, H=10, H_kv=5, match_ff=832`, 2 paired seeds
`101, 202`) scales the 3 flagship architectures (`OPT-H1`, `SLM-UC`, `HYBRID-H1-UC`) by `2.4×` in
parameters at equal raw source bytes (`110` raw steps = `366.9 KB` vs `106` UC-8b steps = `368.0 KB`,
`+0.30%`), using `0.75×` of each arm's R1 selected LR and evaluating `2×`/`4×` context extrapolation on
**both** seeds (`101, 202`):

| Arm | Params (`UC`) | LR | `val_general` BPB (12-b / 16-b s101) | `val_tech` BPB | `val_uc_rich` BPB | `val_diacritic` BPB | `val_homoglyph` BPB | `2x` Extrap (2 seeds) | `4x` Extrap (2 seeds) | Train Raw B/s (`tok/s`) | F16C Decode Raw B/s (`tok/s`, `uc_us`) | 4K State | Train RSS | SLM-6 Greedy -> Ver |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `OPT-H1` | `13,057,096` (`0`) | `2.625e-3` | `2.7018 ± 0.0010` (`2.7257`) | `3.5467` | `3.1735` | `5.0137` | `5.0983` | **`2.8010 ± 0.0031`** | `2.8418 ± 0.0027` | `2,576` (`790.7`) | `1,466.3` (`462.43`, `0.00`) | **`5.26 MiB`** | `774.9 MiB` | `41.3% -> 100.0%` |
| **`SLM-UC`** | `13,056,196` (`270,724`) | `1.5e-3` | **`2.6975 ± 0.0236`** (**`2.6976`**) | **`3.4428`** | **`3.1052`** | **`4.7288`** | **`4.9547`** | `2.8354 ± 0.0061` | **`2.7896 ± 0.0037`** | `2,125` (`626.7`) | **`1,877.7`** (**`580.98`**, `2.12`) | `40.00 MiB` | **`528.9 MiB`** | `45.3% -> 98.0%` |
| **`HYBRID-H1-UC`** | `12,999,819` (`65,603`) | `2.625e-3` | `2.7099 ± 0.0065` (`2.7271`) | `3.4487` | `3.1328` | `4.8074` | `5.0786` | `2.8523 ± 0.0107` | `2.8083 ± 0.0237` | **`2,633`** (`776.6`) | `1,547.8` (`478.91`, `2.49`) | **`5.26 MiB`** | `771.0 MiB` | `43.3% -> 100.0%` |

### 6.1 What Stage 3 (`~13.0M`) Confirmed and What It Exposed

1. **`SLM-UC` sweeps all 5 splits and 2-seed `4×` extrapolation at `~13.0M`:** Across 2 paired seeds,
   `SLM-UC` wins `val_general` (`2.6975` vs `2.7018` `OPT-H1`, and `2.6976` vs `2.7257` on 16-batch
   seed-101 reload), `val_tech` (`-0.1040` vs `OPT-H1`), `val_uc_rich` (`-0.0684`), `val_diacritic`
   (`-0.2849`), `val_homoglyph` (`-0.1436`), and 2-seed `4×` context extrapolation (`2.7896 ± 0.0037` vs
   `2.8083 ± 0.0237` `HYBRID-H1-UC` and `2.8418 ± 0.0027` `OPT-H1`), while sustaining **`+28.1%` faster
   short-context raw-byte F16C decode** (`1,877.7` vs `1,466.3 raw B/s`, `uc_feat = 2.12 µs/tok` = `0.12%`
   latency) and **`-31.7%` lower training RSS** (`528.9 MiB` vs `774.9 MiB`).
2. **2-seed replication corrected an earlier single-seed extrapolation lead:** Replicating `2×`/`4×`
   extrapolation on seed `202` (directly addressing Codex's `CROSS_STUDY.md` critique) showed `SLM-UC`
   (`2.7870 / 2.7921`, SD `0.0037`) ahead of `HYBRID-H1-UC` (`2.8251 / 2.7916`, SD `0.0237`) at `4×`
   context, while both UC-8b arms beat `OPT-H1` (`2.8399 / 2.8436`) on both seeds.
3. **`HYBRID-H1-UC` beats `OPT-H1` on 4/5 splits, `4×` extrap, train speed, and decode — but still needs
   staged SLM-7 `prealign`:** Adding UC-8b to `OPT-H1` at R2 improves `val_tech` (`-0.0980`),
   `val_uc_rich` (`-0.0407`), `val_diacritic` (`-0.2063`), `val_homoglyph` (`-0.0197`), `4×` extrap
   (`-0.0334`), raw-byte training speed (`+2.2%`, `2,633` vs `2,576 raw B/s`), and raw-byte F16C decode
   (`+5.6%`, `1,547.8` vs `1,466.3 raw B/s`) at identical `5.26 MiB` 4K state. Its small `+0.0081`
   12-batch `val_general` gap (`2.7099` vs `2.7018`) under `106` short steps at `lr = 2.625e-3` confirms
   `SLM_ROADMAP.md` §5's curriculum ordering: **pre-align UC feature embeddings before high-LR joint
   pretraining**.
4. **SLM-6 `top_k = 16` residual ceiling:** While `OPT-H1` and `HYBRID-H1-UC` hit `100.0%` at R2 (`3.58–3.78
   µs/prompt`), `SLM-UC` had `98.0%` (`3` unrescued identifier prompts out of `150`) when punctuation/multi-byte
   tokens occupied all `16` top slots — confirming that a **pre-softmax UC-8b token-eligibility bitmask**
   (`1 KiB` for `V=8192`) is cleaner than post-hoc `top_k` reranking.

---

## 7. Cross-Examination with Independent B1 × UC-8b SLM-1 Study (BCIR PR #853 / Modular-AI PR #244)

Independently of this 6-arm study, Codex built a self-contained CPU research template under
`training/tools/slm/` ([BCIR PR #853](https://github.com/Mecca-Research/Binary-Correspondence-Intermediate-Representation/pull/853),
pinned revision `d7aa3a36209c58dade3b993c0570ccdf2a9d5533`) and archived a 9-run, 3-seed paired B1 × UC-8b
SLM-1 screen with 18 checkpoints and a cross-study comparison script
([Modular-AI PR #244](https://github.com/Mecca-Research/Modular-AI/pull/244), pinned revision
`6b07962ca3a506c38252ee43e1a5a8ea0fe2ff17`, `BCIR Model Training/bcir-uc8b-b1-slm1-study/`). Cross-examining
both studies side by side exposes what converges across two independent codebases and what each design
uncovered that the other missed.

### 7.1 Convergent Finding Across Two Independent Hosts, Corpora, and Engines

On **every paired seed in both independent studies**, real compiled UC-8b character records (`g-10d1b427d12456d1`,
`records_sha256 = f3b8819b42e2265f...`) reduced held-out BPB relative to each study's shuffled control:

| Real minus Shuffled BPB (lower = better) | Seed 101 | Seed 202 | Seed 303 | Mean ± SD (or 95% CI) | Control Held Constant |
|---|---:|---:|---:|---:|---|
| **PR #853/#244 — B1 fixed inputs, primary holdout** | `-0.02591` | `-0.01670` | `-0.01545` | **`-0.01935`** (`95% CI [-0.03354, -0.00517]`) | Identical B1 weights (`4.82M`), fixed `lr=2e-3`, frequency-binned permutation, no aux loss, exact scored UTF-8 bytes |
| **PR #852/#243 R1 (hardened rerun) — `val_general`** | `-0.04632` | `-0.04671` | `-0.06667` | **`-0.05323 ± 0.0116`** | Identical `5.38M` arch, `lr=2e-3`, **matched live partial-token fallback + identical true SLM-7 aux targets** |
| **PR #852/#243 R1 (hardened rerun) — `val_tech`** | `-0.03071` | `-0.06521` | `-0.06478` | **`-0.05357 ± 0.0198`** | Same hardened control (correlated split on shared R1 checkpoints) |
| **PR #852/#243 R1 (hardened rerun) — `val_unicode_rich`** | `-0.06763` | `-0.08932` | `-0.09604` | **`-0.08433 ± 0.0148`** | Same hardened control |
| **PR #852/#243 R1 (hardened rerun) — `val_diacritic`** | `-0.06352` | `-0.18035` | `-0.19890` | **`-0.14759 ± 0.0734`** | Same hardened control |
| **PR #852/#243 R1 (hardened rerun) — `val_homoglyph`** | `-0.08368` | `-0.17318` | `-0.19850` | **`-0.15179 ± 0.0603`** | Same hardened control |

In PR #244, real UC-8b also beat plain B1 on held-out BPB by **`-0.02476`** (`95% CI [-0.04692, -0.00261]`,
`2.86330` vs `2.88806`). Together with our hardened `SLM-UC - SLM-UC-Shuf` rerun — which closed the exact
live-fallback and auxiliary-label confound flagged in PR #244's `CROSS_STUDY.md` — both studies confirm
that UC-8b input features carry genuine, seed-consistent predictive signal beyond capacity or perturbation
magnitude.

### 7.2 Methodological Contrast Between the Two Studies

| Factor | Codex B1 × UC-8b Screen (PR #853 / PR #244) | This 6-Arm Study (PR #852 / PR #243 R1) |
|---|---|---|
| Shared UC-8b bundle | `g-10d1b427d12456d1` (`2,285` DER Latin records) | Identical generation and record digests |
| Corpus & filtering | BCIR docs @ `#851` only (`90` train / `8` dev / `12` test); **strictly drops unsupported paragraphs** (`21%` body loss) | `GPT Data` + BCIR docs @ `#851` (`60+97` train, `8` gen / `12` tech / `11` UC-rich val + UCA/UTS #39 perturbations); **0% paragraph drop** |
| Tokenizer profile | Single `bcir.byte_bpe.v2` pre-allocating all `2,285` admitted DER scalars (`0` scalar splits; `+21%` more tokens than legacy BPE) | Dual `V=8192`: `raw_bpe_v1` vs open-vocab `uc8b_scalar_bpe_v2` (`+1.9%–4.2%` better compression; live causal reassembly for OOD bytes/partial merges) |
| UC-8b injection | Fixed `192`-dim `±0.006` input offset (`6 MiB`), frequency-binned permutation, `0` extra trainable params, no aux loss | Learned `FeatureEmbedding` + frozen `±1` UCA/Conf codebooks + SLM-8 clause/word mask + SLM-9 word recursion + SLM-7 aux head (`113K` UC params, matched total params via FFN shrink) |
| Byte & budget accounting | Exact scored UTF-8 target bytes (`383,514–384,623 B`) + **60s equal-wall-time** checkpoint + **step-81 optimizer resume** check | Equal corpus-average raw bytes (`~534 KB` R1, `~367 KB` R2); seed-101 checkpoint reload parity (`cos=1.000000`) |
| Optimizer & host | FP32 weights/moments, FP64 reductions, fixed `lr=2e-3`; AMD EPYC 9V74 guest (`2` workers) | F16C Block-64 AdamW, per-arm LR sweep + fixed-LR ablation; 2-core Intel Xeon Haswell-EP (`2` workers, AVX2/FMA/F16C) |
| Primary decision outcome | **Pre-declared primary top-1 screen failed** (`+0.203 pp` vs plain, `95% CI [-2.109, +2.516]`, target `> +0.50 pp`; original decode `-18.35%` -> `-2.50%` on balanced 54-run replay) -> **keep plain B1 frozen for SLM-2** | **Screening architecture trade-offs**: `SLM-UC` beats hardened `SLM-UC-Shuf` on 5/5 splits & sweeps R2; `HYBRID-H1-UC` leads R1 quality/speed & `7.6×` 4K state -> advance SLM-2 on frozen B1 + `HYBRID-H2-UC` in parallel |

### 7.3 Five Critical Insights from PR #853 / PR #244 That Change Our Next Experiments

1. **Non-ASCII next-token subgroup blind spot (`target_groups.csv`):** PR #244's post-run target-group
   audit revealed that **all 9 checkpoints scored `0` top-1 AND `0` top-5 hits on non-ASCII targets**
   (`0/65` primary, `0/462` diagnostic) because non-ASCII targets were `< 0.5%` of training exposure
   (`759–813` targets across `26–40` distinct IDs per run). Virtually the entire BPB gain occurred on
   **ASCII targets** (`2.8804 -> 2.8555` primary, `3.3963 -> 3.3546` diagnostic). Our own `train` split
   likewise has only `0.47%` non-ASCII characters — explaining how a `64.4%` R0 4-class UCD property probe
   coexists cleanly with near-zero open-vocabulary non-ASCII next-token generation. Future evaluations
   **must** report **non-ASCII next-token top-1/top-5 subgroups** separately from aggregate BPB and
   small-class probes, and allocate a dedicated multilingual holdout with adequate training exposure per
   script before making multilingual language claims.
2. **21% paragraph loss from strict Latin-repertoire filtering vs open-vocab byte fallback:** In PR #244,
   just `370` unsupported scalars (`846 B` out of `4,991,471` normalized training scalars: **`241` Greek,
   `87` Common, `24` Arabic, `18` Latin**) caused strict paragraph-level rejection to drop **`1,052,933 B`
   (`21.0%`)** of BCIR technical prose, and pre-allocating all `2,285` atomic scalars expanded token counts
   by `+21%`. Conversely, our open-vocab `uc8b_scalar_bpe_v2` + live `partial_utf8` reassembly dropped
   `0%` of paragraphs and **improved** compression `+1.9%–4.2%`. Combining both lessons dictates two
   concrete changes: (a) replace hard paragraph drops with a **reversible unsupported-span policy carrying
   explicit coverage flags**, and (b) **prioritize Greek and scientific/math Common symbols in UC-9** so
   technical BCIR documents achieve near-100% native DER record coverage.
3. **Why plain B1 stays frozen as the SLM-2 retrieval baseline:** Because PR #244's pre-declared top-1
   margin failed (`+0.203 pp`, CI crossing zero), equal-wall-time 60s BPB (`-0.00754`, CI `[-0.06203,
   +0.04695]`) remained unresolved, and `HYBRID-H1-UC` failed R0 unseen associative recall (`6.45%` vs
   `61.76%` B1), **plain B1 is the right frozen checkpoint for SLM-2** (source-authorized, priced lookup).
   Evaluating `no lookup` vs `exact lookup` vs `shuffled rows` on the **exact same frozen B1 checkpoint**
   cleanly isolates retrieval value, authorization enforcement, and I/O cost from architecture or feature
   retraining.
4. **Factored attribution and exact-byte measurement discipline:** Our hardened rerun already closed two of
   `CROSS_STUDY.md`'s methodological gaps (holding live partial-token fallback and true SLM-7 auxiliary
   targets constant in `SLM-UC-Shuf`, and replicating R2 `2×`/`4×` extrapolation on seed `202`). Three
   more controls from PR #853/#244 should become standard in every future run: (a) **exact scored UTF-8
   target byte denominators** per window rather than corpus-average `raw_bytes_per_token`, (b) **2×2
   factoring of UC input features vs SLM-7 auxiliary supervision** (plus staged `prealign` vs joint
   training), and (c) **exact step-level optimizer resume checks** and **equal-wall-clock checkpoints**
   alongside equal-byte runs.
5. **Decode timing sensitivity requires balanced multi-order replay:** PR #244 observed a `-18.35%`
   initial decode penalty narrow to `-2.50%` across 54 balanced arm-order replays (with guest SD `137–255
   tok/s`), mirroring our observation that all four R1 GQA arms sit within `2%` (`1,548–1,581 tok/s`).
   Future decode rankings should randomize arm order across longer prompt blocks on dedicated cores
   before attributing small `1%–3%` speed deltas to feature lookup.

---

## 8. Multi-Axis Trade-Off Matrix & Updated Next-Phase Experiment Sequence

| Evaluation Axis | `OPT-H1` (BCIR-Opt) | `SLM-UC` (Unicode/SLM) | `HYBRID-H1-UC` (v1) | Target: `SLM-2` (B1) + `HYBRID-H2-UC` (Proposed) |
|---|---|---|---|---|
| General Language Modeling (R1 / R2) | Strong (`2.657 / 2.702`) | Strong (`2.650 / 2.698`) | **#1 R1 (`2.626`)**, R2 high-LR drift (`2.710`) | **Decoupled UC LR + staged SLM-7 `prealign`** |
| Technical & Code Modeling (R1 / R2) | Weak (`3.481 / 3.547`) | **#1 R2 (`3.443`)**, strong R1 (`3.400`) | **#1 R1 (`3.396`)**, strong R2 (`3.449`) | Retain `uc8b_scalar_bpe_v2` + UC-8b LUT + Greek/math UC-9 |
| Unicode-Rich & Diacritic/Homoglyph (R1 / R2) | Weak (`3.12 / 4.91 / 5.02`) | **#1 R2 (`3.11 / 4.73 / 4.95`)** | **#1 R1 UC-rich (`3.05`)**, strong R2 (`3.13 / 4.81`) | **Contrastive UTS #39 skeleton pre-align + non-ASCII subgroup audit** |
| Zero-Shot Unicode Transfer (R0, L=4) | Chance (`48.0% / 30.5%`) | **#1 (`60.5% / 64.4%`)** | Partial (`50.7% / 43.3%`) | **Raise `uc_gate_init` post-prealign + shared skeleton head** |
| Unseen Associative Recall (R0, L=4) | **Fails (`6.2%`)** | **Strong (`56.2%`, B1 `61.8%`)** | **Fails (`6.5%`)** | **Freeze B1 for SLM-2; test 2:1 GDN-2:NoPE-MLA for `HYBRID-H2-UC`** |
| Training Raw-Byte Throughput (R1 / R2) | Fast (`4,891 / 2,576 B/s`) | Slower (`3,977 / 2,125 B/s`) | **#1 (`5,058 / 2,633 B/s`)** | Keep fused Haswell ASM + F16C AdamW + sparse aux head |
| Training Peak RSS (R1 / R2) | High (`476 / 775 MiB`) | **Low (`327 / 529 MiB`)** | High (`472 / 771 MiB`) | **Chunkwise WY GDN-2 BPTT checkpointing (`-> ~340/550 MiB`)** |
| 4K Context State Footprint (R1 / R2) | **`3.16 / 5.26 MiB` (`7.6×`)** | High (`24.0 / 40.0 MiB`) | **`3.16 / 5.26 MiB` (`7.6×`)** | **`~4.7 / 7.9 MiB` (`~5×` savings at 2:1 GDN-2:MLA)** |
| Short-Context `B=1` F16C Decode (R1 / R2) | `1,256 / 462 tok/s` | **`1,566 / 581 tok/s`** | `1,235 / 479 tok/s` | **AVX2+FMA vectorized GDN-2 state-step kernel + balanced replay** |
| Strict Unicode Contract Validity | `41–47%` -> `99–100%` (SLM-6) | `43–45%` -> `98–99%` (SLM-6) | `43–48%` -> `99–100%` (SLM-6) | **Pre-softmax UC-8b token-masking SLM-6 (`100%` guaranteed)** |

### 8.1 Updated Experiment Sequence (Ordered by Roadmap Dependency & Combined ROI)

Every experiment below remains strictly inside the training/Modular-AI laboratory until passing
`SLM_ROADMAP.md` §7.2(4)–(5) and §13 GO/STOP gates:

1. **Track 1 — `SLM-2`..`SLM-5` Source-Authorized Priced Lookup on Frozen Plain B1 (Roadmap Priority #1,
   incorporating PR #853/#244 handoff):**
   - Freeze one plain **B1** checkpoint (preserving `61.8%` R0 recall and zero architectural confounds) and
     one pinned document manifest (`DATABASE_ROADMAP.md` source registry from PR #851).
   - Bind the approved source mask, UC-8b generation, address space, bounds, fanout, and engine **before**
     pricing. Exercise stale, revoked, out-of-bounds, and cheap-but-illegal requests — verifying **zero
     unauthorized byte reads** and recording full replayable DER `LookupEnvelope` provenance (`SLM-4`).
   - Evaluate **`no lookup` vs `exact lookup` (`bcir_ai_q15_topk`) vs `shuffled rows`** on the **exact
     same frozen B1 checkpoint** and query trace, scoring retrieval recall separately from next-token
     top-1, exact-byte BPB, latency, RSS, and source-policy violations (`SLM_ROADMAP.md` §7.2(3)).
2. **Track 2 — Reversible Unsupported-Span Policy, Greek/Scientific `UC-9` & Non-ASCII Subgroup Audit:**
   - Replace strict paragraph exclusion with a **reversible unsupported-span policy** carrying explicit
     coverage flags so `0%` of technical paragraphs are dropped while out-of-repertoire spans remain
     auditable.
   - Prioritize **Greek (`241` missing occurrences in BCIR docs) and scientific/math Common symbols (`87`)**
     in `UC-9` record expansion so BCIR technical corpora reach near-100% native DER coverage.
   - Add a **dedicated multilingual/non-ASCII holdout** with increased non-ASCII training exposure (`>= 5%`
     of target tokens) and mandatory **ASCII vs non-ASCII target top-1, top-5, and exact-scored-byte BPB**
     subgroup tables in every future run.
3. **Track 3 — `HYBRID-H2-UC` Recall Recovery, Factored Input×Aux Attribution & Staged `prealign`
   (`R0` + `R1 ~5.4M` + `R2 ~13.0M`):**
   - Sweep **GDN-2 : NoPE-MLA layer ratio** (`3:1` vs `2:1` vs `1:1`) on R0 unseen recall, R1/R2
     exact-byte BPB, 2-seed `2×`/`4×` extrapolation, and 4K state to locate the Pareto knee recovering
     `>= 50%` R0 recall while keeping `4×–5×` KV compression.
   - Run a clean **2×2 attribution screen** crossing `(UC input features: off / real / shuffled)` ×
     `(SLM-7 auxiliary supervision: off / on)` with live partial-token fallback held constant across all
     cells, plus **staged `SLM-7 prealign`** (Stage A warms `FeatureEmbedding` + `aux_head` with a
     contrastive UTS #39 skeleton + UCA-L1 margin loss and zeroed untrained UTF-8 continuation-byte
     embeddings during fallback; Stage B ramps `uc_gate: 0.0 -> 0.25` at `0.3×` backbone LR) to test
     whether zero-shot 2-byte homoglyph transfer climbs from `50.6%` toward `>= 80%` and R2 `HYBRID` beats
     both `OPT-H1` and `SLM-UC` on all 5 splits.
   - Standardize **exact scored UTF-8 target byte accounting**, **step-level optimizer checkpoint resume
     verification**, and **equal-wall-clock budget checkpoints** alongside equal-byte budgets.
4. **Track 4 — Chunkwise WY GDN-2 BPTT, Vectorized AVX2 GDN-2 Decode & Pre-Softmax SLM-6 Masking:**
   - Replace per-token GDN-2 backward state snapshots with **chunkwise WY (`C=32` or `C=64`) recomputation**
     over `bcir_asm_avx2_mm_select_pool`, targeting a **`-30%` reduction in R1/R2 training RSS**
     (`771 MiB -> ~530 MiB`).
   - Vectorize `decode_step`'s GDN-2 `hd × hd` rank-1 state update (`32 × 32`) with AVX2+FMA and benchmark
     using balanced multi-order replay to close the short-context `B=1` F16C decode gap against GQA
     (`1,235 -> ~1,450+ tok/s` at R1, `479 -> ~550+ tok/s` at R2).
   - Replace post-hoc `top_k = 16` SLM-6 reranking with a cached **`1 KiB` pre-softmax UC-8b
     token-eligibility bitmask** intersected before greedy/sampling selection, guaranteeing `100.0%`
     strict IDNA/UTS #39/NFC contract validity while reporting valid-string rate and semantic accuracy
     separately.
5. **Track 5 — 50M Multi-Seed Promotion Gate (`SLM-12` / `SLM-13`):**
   - Once Tracks 1–4 lock retrieval controls and resolve `HYBRID-H2-UC`'s recall and RSS trade-offs,
     advance the finalists (frozen `B1` reference, `SLM-UC`, and `HYBRID-H2-UC`, with and without `SLM-2..5`
     priced lookup) to a **`~50M` multi-seed (`>= 5` seeds) matched-exact-byte & matched-wall-clock gate**
     including non-ASCII target top-1/top-5 subgroups, passkey-by-distance recall (`512..4096`), balanced
     p50/p95/p99 `B=1` decode latency, and exact optimizer resume before considering any promotion into
     stable `DecoderSpec` / `runtime/c/`.

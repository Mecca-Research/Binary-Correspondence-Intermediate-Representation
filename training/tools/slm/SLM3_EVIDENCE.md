# What the December runs change for SLM-3 and training

**Review date 2026-12-25.** Keep four-layer grouped-query attention (GQA)
as the recall control. Test the alternating MPK/GQA model with eight query
heads and two KV groups first. Its extra recall at 4.4M comes with a much
smaller cache. Its language cost and ability to preserve order over long
contexts remain open. Freeze the retrieval contract before using answers
from that cache to train a model.

This is a reanalysis of [pinned PRs](#sources) and a local reproduction of
one kernel discrepancy. No models were retrained. The [offline audit](slm3_studies.py)
checks 119 manifest entries, re-aggregates 12 R1 records, compares 11
retrieval arms and separates the 11 R0, two K6 and 11 L1 runs in #257.
File integrity alone cannot establish that a cached score belongs to a
given checkpoint or validation set. All proposed tests below are future work.

## MPK helps with multiple keys

In BCIR #859 and Modular-AI #251–252, the R0b four-layer B0 scored 51.73%
on KV1 at T=256 and the two-layer attention control reached 63.8%. The
GDN-2 ratio sweep remained below 8%. MH11 alternates MPK slots and GQA
twice. Its 72.03% KV1, 100% ordering and 49.03% passkey at 256 justify
taking it forward. At 1,024 its KV1 fell to 32.17%, below B0's 35.30%.
A uniform frozen chain reached about 72.5% on short KV1. Keep that
ablation to test the value of learned transitions. Pure MPK M4 attained
77.7% short KV1 but only 9.58% ordering. The earlier
[61.76% H2 result](H2_RESULTS.md) uses a different recall aggregate.

BCIR #861 and Modular-AI #250 give a better comparison at R1, about
4.4M non-embedding parameters. These are means in percent for seeds
101/202/303 at LR 0.0005. The state column is the study's accounted
4K cache plus fixed state. The task suffix gives context length.

| Arm | KV2 256 | KV4 256 | MQAR16 256 | Passkey 256 | KV1 1024 | Order 1024 | Passkey 1024 | MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 GQA | 50.65 | 26.69 | 7.52 | 89.78 | 99.57 | 6.25 | 55.91 | 24.0 |
| MH11 | 74.43 | 52.98 | 19.53 | 99.97 | 100.00 | 6.33 | 79.03 | 12.1 |
| K1mh11h8 | 75.25 | 53.04 | 19.15 | 99.92 | 99.70 | 6.26 | 81.00 | 6.1 |
| A6 reconstruction | 75.35 | 52.43 | 19.51 | 99.94 | 100.00 | 6.28 | 86.09 | 6.19 |

The K1 challenger saves about 75% of B0 state, improves KV4 by 26.35
points and raises long passkey by 25.09 points. **All four** go from
approximately 100% ordering at 256 to about 6.3% at 1,024. Check the
order generator, chance accuracy, position encoding and target spans
before assigning this loss to any mixer. A6 here reconstructs a proposed
shape with 32 slots and one KV group. Keep it distinct from #257's engine.
The R1 ladder has no cached-decode timing path and hosts changed across
runs. Its throughput cannot settle an inference comparison.

At L1, B0 scored 1.793 test bits per byte (BPB, lower is better). MH11
paid +0.073 BPB. The wedge/GQA arm WG11 scored 1.788, within the reported
noise of roughly 0.015, but lost 39.4 points on short passkey at R1.
Keep WG11 and the MPK/GQA/wedge/GQA sequence MGWG exploratory. Two rates
on seed 101 in the stage-two MGWG records do not establish replication.

## A speed and quality tradeoff on Haswell-EP

Modular-AI #257 and BCIR #863 use a two-core Xeon Haswell-EP at 2.30 GHz
with about 7.8 GiB RAM. Each R0 record used 2,662,400 tokens. Each L1
record used 614,400. The two K6 runs have a separate 1,433,600-token
schedule. All 24 report zero nonfinite events. The R0 columns are means of
reported percentages, KiB and tokens/s for seeds 101 and 202. The final
column gives the two **L1** development BPB differences against A1,
paired by seed. State and timing here refer to R0.

| Arm | KV1 256 | Order 256 | KV1 1024 | Order 1024 | F16 4K KiB | Synthetic 4K tok/s | L1 ΔBPB 101 / 202 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A1 GQA | 71.875 | 99.235 | 43.750 | 99.285 | 4096 | 299.95 | 0 / 0 |
| A5 pyramid MLA | 82.030 | 13.830 | 75.000 | 15.035 | 2304 | 253.10 | +0.12959 / −0.08857 |
| A6 MPK32 + wide GQA | 82.815 | 99.965 | 3.125 | 100.000 | 2081 | 587.10 | +0.09532 / −0.04892 |
| A7 MPK + absorbed MLA + wedge + absorbed MLA | 82.030 | 18.290 | 68.750 | 17.765 | 1169.18 | 429.35 | +0.07241 / −0.11146 |

A6 is a short-context speed candidate. A7 has the smallest state of these
four, but fails ordering. The L1 F16 state goes from 12 MiB on A1 to
3.097 MiB on A6 and 3.44 MiB on A7. Mean development changes of +0.02320
and −0.019525 BPB respectively hide **sign reversals**. A2 and A3 each
record 84.38% KV1 at 256 on just one seed. The
[driver](https://github.com/Mecca-Research/Modular-AI/blob/0f12f9d6a302ffae5932adb40025ba15ca089180/BCIR%20Model%20Training/bcir-kv-hw-math-codesign-study/src/bcir_kv_train_cli.c)
uses only 16 long and 64 short recall examples per evaluation, samples
language windows and populates 4K by repeating 32 positions before timing
12 R0 or eight L1 steps. This measures cache occupancy. It skips a full
prefill and the recurrent history a real prompt would create. Retain
per-seed numerators and denominators on the next pass.

## Retrieval quality, authority and alignment

- **#857 / #247.** With relation-matched answer readout, one-hop accuracy
  reached 100% on three seeds even after row shuffling. Unseen two-hop
  paths scored 49%, 0%, 0%. In the wrong-entity control the model often
  copied that entity's value. Verify the subject and relation, each hop,
  its source and the active grant before exposing an answer. A successful
  join alone cannot establish composition.
- **#858 / #248 versus #243.** R1-lite true minus shuffled UC-8b rows
  gave +0.02203, +0.01683 and +0.00540 pooled test BPB, mean +0.01475
  (reported 95% interval −0.00638 to +0.03589). Its six-layer B0 scored
  1.793 versus 1.829 true and 1.815 shuffled. In #243 the matched R1
  comparison favored true rows by 0.0532 general BPB. Tokenization,
  data, model and schedule differ. Retain true, shuffled, no-feature and
  random-offset controls. Repeat [staged alignment](H2_STAGED.md) on a
  script-balanced holdout with causal byte boundaries.
- **#245 to #862 / #256.** The early −0.055 BPB lookup benefit nearly
  vanished against matched shuffled text. With answer-span masking the
  exact-minus-shuffled differences moved from −0.1231 to −0.1677 on
  R1-OPT-B1 and from −0.0429 to −0.0947 on R1-HYBRID-H1-UC. Ten of 11
  arms improved on both ASCII and non-ASCII. At R2 the SLM-UC and hybrid
  deltas were −0.0186 and −0.0040. All eleven still produced **0/16 raw
  fixed-weight fact flips** and at most 3/16 calibrated. A better token
  score has yet to demonstrate reliable updating of facts.
- **Projection.** On the 1,828/228/229 split the joint relational,
  cross-Gram and contrastive head on the SFT hybrid reached 90.39%
  category accuracy, 38.43% Recall@10 and only 3.49% Recall@1. A
  rotation preserves a Gram matrix but can change nearest rows against a
  fixed catalog. Fit the alignment on training pairs only, then test raw
  versus Procrustes alignment and the lexical oracle on held-out IDs and
  minimal paraphrases. Keep this separate from the frozen SLM-5 projection.

## Open review findings at the pinned heads

| Thread | Effect and required evidence |
|---|---|
| [#243 input identity](https://github.com/Mecca-Research/Modular-AI/pull/243#discussion_r4993317044) | Reuse can outlive a change of split or lookup table. Include all train, development, test and feature-table digests in both R1 and R2 keys. Change one input at a time and require invalidation. |
| [#243 finalization](https://github.com/Mecca-Research/Modular-AI/pull/243#discussion_r4995438863) | Hash the checkpoint again before decode or score reuse. Swapping the saved file after training must stop finalization. |
| [#245 memory](https://github.com/Mecca-Research/Modular-AI/pull/245#discussion_r4996494482) | A launcher can set a floor on inherited peak RSS. Isolate the measurement, reset the high-water mark where supported and compare a deliberately large parent with a small one. Keep absolute memory claims provisional. |
| [#245 Q8 selection](https://github.com/Mecca-Research/Modular-AI/pull/245#discussion_r4996666030) | A selectable path must actually run. Require a backend witness or refuse the path. The BCIR public Q8 view is a separate approximate operation. Protected and exact requests exclude it. |
| [#245 revocation](https://github.com/Mecca-Research/Modular-AI/pull/245#discussion_r4996666033) | The enterprise v2 catalog used IDs absent from the v1 index. Require a readable row first. [SLM-3](../unicode/fusion_checks.py) exercises a live grant, revokes after scoring A, forbids a second call or delivery and retests with a fresh empty grant. Repeat on the enterprise fixture in the study. |
| [#256 validation cache](https://github.com/Mecca-Research/Modular-AI/pull/256#discussion_r5052788155) and [duplicate](https://github.com/Mecca-Research/Modular-AI/pull/256#discussion_r5052794468) | Bind both SFT schedules to validation-window digests, or rescore each saved checkpoint after changes. Withhold claims about language retention pending that check. |
| [#863 empty Q8 attention](https://github.com/Mecca-Research/Binary-Correspondence-Intermediate-Representation/pull/863#discussion_r5057682741) | The accelerated path adds the zero point when no weight exists. Require empty-cache equality before admitting this specialization. |

For the last row, I compiled the #863 assembly unit with GCC 14.2.0 at
`-O2 -std=c11` on an AMD EPYC 9V74 x86-64 host, first with runtime
dispatch and then with `-DBCIR_ASM_AVX2_PORTABLE_ONLY`. The following
call returned (2, −3) and (0, 0), respectively. This is a functional
reproduction on a second CPU. No runtime code or peer branch changed.

```c
#include "bcir_asm_avx2.h"
#include <stdio.h>
int main(void) {
  float q[2] = {1,1}, scales[2] = {1,1}, zp[2] = {2,-3}, out[2] = {999,999};
  bcir_asm_avx2_mla_l1pin_q8_decode_pool(NULL, 1,2,0,0,1,q,NULL,NULL,scales,zp,NULL,out);
  printf("empty output %g %g\n", out[0],out[1]);
  return 0;
}
```

## Couple mathematical models to hardware contracts

The [study engine](https://github.com/Mecca-Research/Modular-AI/blob/0f12f9d6a302ffae5932adb40025ba15ca089180/BCIR%20Model%20Training/bcir-kv-hw-math-codesign-study/src/bcir_kv_codesign_engine.c) calls `bcir_asm_avx2_mm_select_pool` for
matrix products and uses assembly GEMV, SwiGLU and optimizer routines.
Its cached decoder has its own loops. The five new #863 entry points
are **separate candidates**. Archive-level timing cannot be attributed
to them without a dispatch trace. Capture the executed ID, selected
fallback, invocation count and time in the next controlled run.

| Candidate in #863 | Mathematical operation | Check before timing |
|---|---|---|
| 8 | Group-shared, head-major F16C GQA with online softmax | Compare attention output and cached logits with a full causal pass. Test partial groups and tail lengths. |
| 9 | Loop-inverted latent attention with a shared F16C stream | Hold scores and values fixed. Sweep head blocks across the L1 capacity limit. |
| 10 | Fold per-channel affine Q8 scales into the query | A constant logit shift cancels in a nonempty softmax. Restore the value offset only for positive mass. Check empty, single and extreme rows. |
| 11 | MPK belief and gain in FP64 with FP32 slot updates | Compare trajectories against FP64 and replay state at a checkpoint. Isolate transition learning from SIMD and precision changes. |
| 12 | POPCNT on compact signatures | Exact Hamming scores do not guarantee the dense top k survives eviction. Measure misses by age. Forbid approximate pruning on the exact lookup path. |

The offline audit reconstructs all **48** F16 and FP32 4K state fields
across the 24 records to their printed precision. For T tokens, width w
bytes, H query heads, G KV groups, head dimension D, S slots and wedge
rank r, sum these payloads over layers.

| Layer | Payload in bytes |
|---|---|
| GQA | 2wTGD |
| Absorbed MLA | wT(d_c + d_r), or replace T with ceil(T/2) for stride two |
| MPK | HS(4D + 8) for slot vectors and beliefs |
| Wedge | 8(r + 1) |

For R0 A6 this gives two 1,024 KiB GQA caches and two 16.5 KiB
MPK states. Add actual allocation stride, padding, masks, weights,
workspace and metadata separately for peak memory. Keep storage capacity
and bytes transferred per step separate.

BCIR #860 and Modular-AI #249 measured one head of eight in a 512 MiB
cache. Contiguous head-major, 64-byte token-major and 1 KiB blocks
reached 14.1, 5.8 and 9.2 GB/s with ZMM. On AVX2 they reached 10.8,
5.6 and 6.6. In #257's two-thread K5, the 65,536-token GQA layer uses
3,072 bytes per token in both FP32 layouts, yet the online head-major
loop took 18,516.50 μs against 102,499.45 μs (5.54×). Layout and
algorithm moved together. The F16 latent version uses only 576 bytes
per token and took **29,827.78 μs**. The sparse 2,080.85 μs tiered
path changes the set of attended tokens. The dense FP64 comparison was
at 2,048. These results rule out choosing by bytes or by isolated speed
alone. Treat Q4 transforms as lossy and the 600M/1B tables as projections.

For a future compiler pass, begin with the lower bound
`max(operations / sustained_rate, max_i(bytes_i / bandwidth_i))` for
each dependent stage. Measure the actual tier traffic, dispatch, packing,
synchronization and tail costs. Predict on held-out shapes, record error,
then fit BCIR's compute and memory coefficients only on separate calibration
data. Use #253 for host identification and probes, #254 as planning
context and #255 for matched checkpoint recovery after digest checks.
Pin model, ISA, geometry, precision, layout, thread count, alignment,
cache temperature, generation and policy in a run record. A faster
specialization must still meet its numerical and authorization contract.

SLM-3 supplies a concrete integer contract now. With symmetric Q15 codes,
a component difference reaches 65,534. Widen **before** squaring. A
single square can exceed signed 32-bit range, a 4,096-component distance
is below 2^44 and a two-space sum below 2^45. Use a 64-bit accumulator.
Compare the complete sorted (distance, global ID) order including ties,
masked rows, empty shards and tail lanes. A later SIMD implementation
must pass the [same parity gate](../unicode/LOOKUP.md#exact-shard-fusion).
Hardware tuning remains deferred.

## Next experiments and stop conditions

1. **Build SLM-4 next.** Treat #245's envelope as an experiment. Register
   the ASN.1 module through BCIR's ABI process. Replay canonical DER and
   accepted BER against pinned spaces, predicate, grant, ordered IDs,
   fusion, b, candidate refusals, costs and results. Reject substituted
   inputs. Revalidate live grants before delivering content. Then freeze
   SLM-5's projection. Keep real Han catalogs for UC-10.
2. **Train the controls independently.** Pair 101/202/303 on identical
   splits, token budgets, prompt order, training lengths, optimizer and
   comparable non-embedding counts. Reproduce B0 and MH11, then change
   only the head/group allocation and compare learned versus uniform
   transitions. Log equal-time results separately. Replicate A6 and A7
   in their own engine before transporting shapes. Publish per-seed
   differences and uncertainty on held-out BPB, multi-key recall, swaps,
   query changes, order and passkeys by distance at 256/512/1,024/4,096.
   Require at least 95% order at 256. Withhold long-context promotion
   until the 1,024 failure is explained and repaired.
3. **Measure true serving.** Feed every prompt token, verify cached versus
   full logits and exact resume, then time batch-one generation with
   nonrepeated prompts. Separate cold and warm prefill, first token,
   subsequent p50/p95, peak memory and tokens/s. Compare the same
   checkpoint with and without the candidate kernel. Include planning,
   both searches, authorization, verifier and text fetch in end-to-end time.
4. **Test fixed-weight updates after replay.** Pair no lookup, exact,
   length-matched shuffled, wrong subject, wrong relation and verified
   retrieval. Switch facts at fixed weights, test stale and revoked
   access and score abstentions. Require zero unauthorized results and
   at least 12/16 raw Fact16 flips before claiming factual updates.
   Separate the Unicode transfer and answer-span objectives through
   SLM-6/7. Keep the 50M and stable-runtime decisions behind SLM-12/13.

## Sources

These are snapshots of the open work at review time. PR numbers are
repository-specific. The commit links pin the records even if a PR moves.

| PR | Revision | Evidence |
|---|---|---|
| [BCIR #857](https://github.com/Mecca-Research/Binary-Correspondence-Intermediate-Representation/pull/857) | [`8422dc52faeb`](https://github.com/Mecca-Research/Binary-Correspondence-Intermediate-Representation/tree/8422dc52faebd6f990bf8ed45e98cc5f301b263a) | Relation-matched readout |
| [BCIR #858](https://github.com/Mecca-Research/Binary-Correspondence-Intermediate-Representation/pull/858) | [`3e4949b65514`](https://github.com/Mecca-Research/Binary-Correspondence-Intermediate-Representation/tree/3e4949b65514236355435985de5ea1e512edc7dc) | R1-lite, UC-8b controls |
| [BCIR #859](https://github.com/Mecca-Research/Binary-Correspondence-Intermediate-Representation/pull/859) | [`80368c3b84a2`](https://github.com/Mecca-Research/Binary-Correspondence-Intermediate-Representation/tree/80368c3b84a268775b60a99ed36f9ca459374b6d) | MPK and ratio sweep |
| [BCIR #860](https://github.com/Mecca-Research/Binary-Correspondence-Intermediate-Representation/pull/860) | [`6ba9e981313d`](https://github.com/Mecca-Research/Binary-Correspondence-Intermediate-Representation/tree/6ba9e981313d204fe1978059b855271d0142ba10) | HAM and layout |
| [BCIR #861](https://github.com/Mecca-Research/Binary-Correspondence-Intermediate-Representation/pull/861) | [`cc7796b6bcef`](https://github.com/Mecca-Research/Binary-Correspondence-Intermediate-Representation/tree/cc7796b6bcefa2cdf69458a4e65f2fde1d125bd7) | Wedge, K1 and size ladder |
| [BCIR #862](https://github.com/Mecca-Research/Binary-Correspondence-Intermediate-Representation/pull/862) | [`ed6335c7ce4c`](https://github.com/Mecca-Research/Binary-Correspondence-Intermediate-Representation/tree/ed6335c7ce4c4a1f6e78f5f5c9b095e73dcc10ea) | Answer masking and alignment |
| [BCIR #863](https://github.com/Mecca-Research/Binary-Correspondence-Intermediate-Representation/pull/863) | [`0c55f719c62c`](https://github.com/Mecca-Research/Binary-Correspondence-Intermediate-Representation/tree/0c55f719c62c227af9f964cdf3471e08126bfaeb) | KV kernels and registry |
| [Modular-AI #243](https://github.com/Mecca-Research/Modular-AI/pull/243) | [`edd2652209dc`](https://github.com/Mecca-Research/Modular-AI/tree/edd2652209dcc70735229195ecdbd94b5df36cf0) | UC-8b and matched bytes |
| [Modular-AI #245](https://github.com/Mecca-Research/Modular-AI/pull/245) | [`4651f6c83613`](https://github.com/Mecca-Research/Modular-AI/tree/4651f6c836130ceb3eed70f6955fae4fc9ff1e66) | Authorized retrieval |
| [Modular-AI #247](https://github.com/Mecca-Research/Modular-AI/pull/247) | [`1382b6146018`](https://github.com/Mecca-Research/Modular-AI/tree/1382b6146018d2f25319f078a02ec06a1dcf46e5) | Readout controls |
| [Modular-AI #248](https://github.com/Mecca-Research/Modular-AI/pull/248) | [`64bc76e4897f`](https://github.com/Mecca-Research/Modular-AI/tree/64bc76e4897f7e45966674e6c234a99b386b8ff7) | UC-8b fixed rows |
| [Modular-AI #249](https://github.com/Mecca-Research/Modular-AI/pull/249) | [`a7f864605e82`](https://github.com/Mecca-Research/Modular-AI/tree/a7f864605e82eb33280024a5a8ce90106740538f) | Memory hierarchy |
| [Modular-AI #250](https://github.com/Mecca-Research/Modular-AI/pull/250) | [`125c823429da`](https://github.com/Mecca-Research/Modular-AI/tree/125c823429da97e53c48369e10a97fdf39a8ca0d) | Size ladder and KV shapes |
| [Modular-AI #251](https://github.com/Mecca-Research/Modular-AI/pull/251) | [`c4ac8d98ce6a`](https://github.com/Mecca-Research/Modular-AI/tree/c4ac8d98ce6a6b4de990405ee8831b58dc6dbf78) | R0b ratio data |
| [Modular-AI #252](https://github.com/Mecca-Research/Modular-AI/pull/252) | [`50fec7c62309`](https://github.com/Mecca-Research/Modular-AI/tree/50fec7c62309842c3047d0fc51f250c8f9732e47) | MPK pilot |
| [Modular-AI #253](https://github.com/Mecca-Research/Modular-AI/pull/253) | [`2d77112010f3`](https://github.com/Mecca-Research/Modular-AI/tree/2d77112010f36740fbbfe11a9721e03d819458bb) | Host and assembly probes |
| [Modular-AI #254](https://github.com/Mecca-Research/Modular-AI/pull/254) | [`9804dfda318b`](https://github.com/Mecca-Research/Modular-AI/tree/9804dfda318b2b073a5cf0854b40e2cbf963adbd) | Plans, prior review and data index |
| [Modular-AI #255](https://github.com/Mecca-Research/Modular-AI/pull/255) | [`dfb7d924c915`](https://github.com/Mecca-Research/Modular-AI/tree/dfb7d924c915430bc29780674a5e9ad0de8d3acb) | Saved weights |
| [Modular-AI #256](https://github.com/Mecca-Research/Modular-AI/pull/256) | [`b73acbbbc4be`](https://github.com/Mecca-Research/Modular-AI/tree/b73acbbbc4be7ac7cc4011fe039ecae8e339990e) | Masked SFT and distillation |
| [Modular-AI #257](https://github.com/Mecca-Research/Modular-AI/pull/257) | [`0f12f9d6a302`](https://github.com/Mecca-Research/Modular-AI/tree/0f12f9d6a302ffae5932adb40025ba15ca089180) | KV and co-design study |

### Reproduce the offline audit

Run from BCIR with `MODULAR` set to a local Modular-AI clone containing
the pinned commits. Export only the studies below into a fresh directory.
The script reads the archived files and never executes their contents.

```bash
set -euo pipefail
root=$(mktemp -d)
while read -r pr rev study; do
  mkdir -p "$root/$pr"
  git -C "$MODULAR" archive "$rev" "BCIR Model Training/$study" | tar -xf - -C "$root/$pr"
done <<'PINS'
243 edd2652209dcc70735229195ecdbd94b5df36cf0 bcir-uc8b-slm-vs-opt-study
245 4651f6c836130ceb3eed70f6955fae4fc9ff1e66 bcir-track1-slm2-5-authorized-lookup-study
250 125c823429da97e53c48369e10a97fdf39a8ca0d size-ladder-2026-12-24
256 b73acbbbc4be7ac7cc4011fe039ecae8e339990e bcir-track1b-masked-rag-and-slm5-distill-study
257 0f12f9d6a302ffae5932adb40025ba15ca089180 bcir-kv-hw-math-codesign-study
PINS
python3 training/tools/slm/slm3_studies.py "$root"
```

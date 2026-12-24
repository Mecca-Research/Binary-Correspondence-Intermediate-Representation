# 4.8M memory ablation: learned memory against structured retrieval

Date: 2026-12-16/17, follow-up runs 2026-12-20 and 2026-12-24. Host: Claude Duet cloud session (4-vCPU Intel Xeon 6, AVX-512 and AMX, 15 GiB RAM).
Code: `tools/models/memory_ablation/`. Data and raw results: Modular-AI,
`BCIR Model Training/memory-ablation-4.8m-study/`.

This is the second, cheaper run from the "Interface Serialization Model Training" notes: at 4.8M parameters, the
same backbone with neither addition, a deeper learned memory only, structured retrieval only, and both, with
ordinary text retrieval as a control on the same evidence budget. Long-context continuity is tested apart from
unseen two-hop questions and changed facts, and the weights stay fixed for every test.

## Verdict per test

1. **Long-context continuity (separate track).** No arm recalls anything. After 9.8M tokens of recall-only
   training, plain and learned memory both sit at chance on passkey (1,024 to 4,096 tokens), key-value and
   value-swap recall, with 0% exact; the main-track models are at chance too. Learned memory adds nothing here at
   this budget, and nothing is lost either.
2. **Unseen two-hop, new entities.** Structured retrieval wins clearly: struct 96.8 ± 5.6% and both 92.9 ± 11.7%,
   against 15.8 ± 9.5% for the text control, 4.4 ± 1.3% for learned memory and 2.7 ± 2.3% for plain. The two
   readouts pick the right entity and path 100% of the time; the exact join outside attention does the rest.
   BM25 almost never retrieves the second hop (0-3% of questions), so this gap is the join, not the evidence budget.
3. **Unseen two-hop, new path** (born_in then in_country, never asked in training). Every arm fails. The struct
   arms' path readout never predicts the unseen composition (0.5-1% path accuracy) and they abstain on about two
   thirds of these; plain, memory and text sit at or near chance (12 countries, 8.3%), text highest at
   17.5 ± 4.3%.
4. **Changed facts, weights fixed.** Only the retrieval arms follow an update, because the store changes and the
   weights do not: struct 71-76% and both 76-82% at all three distances, with stale answers at 0-0.4%. Distance
   from the change makes no difference for them. Plain and memory do not pick up the changed fact from the
   context at any distance (1-4%); text reaches 11-13%.
5. **Abstention.** The struct arms abstain on 100% of unknown names and missing employers, and on 0% of
   answerable one- and two-hop questions, so their abstention discriminates. Plain, memory and text abstain on
   83-98% of the unanswerable items, but also on 17-91% of the answerable ones, so for them abstention is mostly a
   default, not knowledge.
6. **Learned memory on top of retrieval (both against struct).** No reliable difference. Both beat struct on two
   seeds and lost badly on the third (one-hop 98.5 / 87.5 / 41.0% against 74.2 / 42.0 / 81.2%). The spread
   between seeds is larger than the gap between arms.
7. **Cost.** Learned memory adds 4.2% parameters and about 19% training CPU (3,430 against 2,889 CPU s per 8.2M
   tokens). The struct readouts add 1.1% parameters and about 20% training CPU. Peak training RAM stays at
   2.35-2.65 GB, peak scoring RAM at 1.5-2.0 GB. The fact database builds in 0.5 ms of CPU and holds 105 KB; the
   BM25 store takes 15 ms and 312 KB. An exact join costs 0.007 ms per question against 1.1 ms for a BM25 search,
   so the struct arms' extra time (15-18 ms per one-hop question against 9 ms for plain) is the second model pass
   over the evidence, not the database.

## In one paragraph

At 4.8M parameters and 8.2M training tokens, structured retrieval with exact joins outside attention is the
only addition that answers questions: it handles new entities in two-hop questions, follows changed facts with the
weights fixed, and abstains correctly. What limits it is the answer readout, not the database or the ranker: the
readout learned to pick the record whose answer has the right type, and on some seeds the first record, but not to
match the relation, so one-hop questions with two city-valued records (lives_in and born_in) are its weak spot, and
shuffling the records costs it 38-40 points there. Learned memory (Titans MAG) trained stably only after three
stabilisers, did not help long-context recall, did not store the facts, and did not reliably help on top of
retrieval. The text control shows the gap is not only about seeing the answer: BM25 put the answer in front of the
model for 90% of one-hop questions and the model still answered 3.8% of them. Nothing here composes a path it was
never asked; that needs a per-hop path readout.

## Setup

**Host.** Claude Duet cloud session, 2026-12-16: Intel Xeon 6 (Granite Rapids class, family 6 model 173), 4 vCPUs,
AVX-512 (BF16, FP16, VNNI) and AMX (BF16, INT8), 15 GiB RAM, no swap, KVM guest. Python 3.13, PyTorch 2.15.0 from
PyPI (download.pytorch.org refused the session's proxy), numpy 2.5.3. Two runs shared the host at a time, two
threads each, under `torch.compile` with BF16 autocast; the recurrences (DeltaNet core, memory scan) run in FP32.

**Backbone (every arm).** Arch-7d style, the bake-off's R1 winner: 8 blocks in the pattern GGGAGGGA (gated DeltaNet
with a scalar decay gate, chunk 64, WY form; global softmax attention with no positional encoding), d = 224, 4 heads,
SwiGLU FFN 480, Canon-A (causal depthwise conv, k = 4, zero-initialised) on each block's mixer input, tied 1,024-token
embedding. 4,738,680 parameters. Differences from the bake-off's H1: scalar gate (GDN-1), not the GDN-2 gate;
multi-head attention, not MLA; no mHC streams; PyTorch, not the MIXER-EXT engine.

**Learned memory (memory, both).** A Titans memory-as-gate branch beside block 5's mixer (arXiv 2501.00663): two
heads, each a two-layer MLP memory M(x) = x + W2 silu(W1 x) on 64-wide L2-normalised keys, values and queries,
hidden 128. Chunk c reads with the weights left by chunk c−1 (strictly causal), then writes with one gradient step on
the θ-weighted squared error, with momentum η and forgetting α per chunk; θ, η, α are learned functions of the input.
Stabilisers added after the first recall-only run diverged at step about 90: the inner gradient is clipped to unit
norm per head per chunk, η ≤ 0.9, and the fast weights stay within 4× their initial norm. +199,270 parameters.

**Structured retrieval (struct, both).** A pinned fact database: a name index (canonical names and aliases), one
table per relation, and exact one- and two-hop joins in Python. The backbone has two readouts at the question's end
token: a ranker (a pointer over the question's tokens for the subject mention, and classifiers for the first relation
and the second relation or none) and the language-model head, which answers or abstains after the join's records are
appended. The join returns its records in hop order, then fills the budget with the subject's other records. +52,651
parameters.

**Text retrieval control (text).** BM25 (k1 1.2, b 0.75) over every fact written as a sentence, on content tokens
only, top 4 sentences. Same evidence budget as the structured arm, same answer head, no readouts.

**World (synthetic, seed 4242).** Hugging Face is blocked from this session, and a held-out-relation test needs a
world whose facts are known exactly, so the facts are synthetic: 1,200 people (800 in group A, 400 in group B),
60 cities, 12 countries, 80 companies, 183 aliases, five relations (lives_in, born_in, works_for, hq_in, in_country),
3,560 facts in all; 15% of people have no employer. Names not in the world come from two disjoint pools of 300.

**Training stream (every arm the same, seeds 101, 202, 303).** 1,000 steps of 8 × 1,024 tokens (8.2M tokens).
Each row is either recall (35%: the bake-off's R0 T256 training stream packed four to a row, or an R0 T1,024 mix made
with the bake-off's `recall_gen`) or knowledge (65%): fact documents (the only source of facts for plain and memory),
questions with the arm's evidence, and fact-change episodes in which a statement changes a lives_in or works_for fact
4 to 850 tokens before the question. The loss is the sum of three means: document tokens, answer tokens and recall
targets, plus the readout cross-entropy for struct arms. AdamW (0.9, 0.95), weight decay 0.1, lr 2e-3, warmup 50 steps,
cosine to 10%, clip 1.0. Training sees two-hop questions only on two paths (lives_in→in_country, works_for→hq_in)
and only for group A.

**Frozen tests (weights fixed; eval seed 20261216).**

| test | items | what is new at test time |
|---|---|---|
| onehop | 400 | nothing (facts seen in documents and questions) |
| twohop_seen | 200 | nothing (group A, trained paths) |
| twohop_unseen_entity | 300 | the subject: group B was never asked a two-hop question |
| twohop_unseen_path | 200 | the composition born_in→in_country, never asked of anyone |
| changed_near / mid / far | 150 each | a fact changed 8-64 / 300-700 / 1,500-2,800 tokens before the question; DB and text store updated, weights not |
| abstain_unknown | 300 | a name not in the world (from the held-out pool) |
| abstain_missing | 60 | an unemployed person asked for their employer's headquarters |
| continuity | 6 × 200 | bake-off recall sets: passkey at 1,024 / 2,048 / 4,096 tokens, kv4 (512), kv8 (1,024), value_swap (1,024); no evidence for any arm |

None of the training streams overlaps the recall test sets (`rcl.py overlap`: 0 for every set).

**Continuity track.** The mail asks for long-context continuity to be tested separately. Besides scoring every
main-track model on the recall sets, plain and memory were each trained on recall rows only (1,200 steps, 9.8M
tokens, seed 101) and scored on the same sets.

## Results (main track: 5 arms × 3 seeds, mean ± sd over seeds)

Seeds per arm: plain [101, 202, 303], memory [101, 202, 303], text [101, 202, 303], struct [101, 202, 303], both [101, 202, 303]


#### Answer accuracy, % (abstention items: share answered ABSTAIN)

| test | plain | memory | text | struct | both |
|---|---|---|---|---|---|
| onehop | 0.4 ± 0.7 | 0.7 ± 0.6 | 3.8 ± 3.4 | 65.8 ± 20.9 | 75.7 ± 30.5 |
| twohop_seen | 2.3 ± 2.0 | 5.0 ± 2.6 | 21.3 ± 10.6 | 95.0 ± 8.7 | 93.2 ± 10.6 |
| twohop_unseen_entity | 2.7 ± 2.3 | 4.4 ± 1.3 | 15.8 ± 9.5 | 96.8 ± 5.6 | 92.9 ± 11.7 |
| twohop_unseen_path | 6.3 ± 5.7 | 12.2 ± 1.3 | 17.5 ± 4.3 | 2.0 ± 2.0 | 0.7 ± 1.2 |
| changed_near | 1.1 ± 1.0 | 3.6 ± 0.8 | 13.3 ± 8.5 | 71.1 ± 13.2 | 76.2 ± 22.4 |
| changed_mid | 1.6 ± 1.7 | 2.4 ± 0.4 | 11.6 ± 11.5 | 76.2 ± 12.3 | 81.8 ± 22.7 |
| changed_far | 1.1 ± 1.4 | 1.1 ± 1.4 | 10.7 ± 9.3 | 72.2 ± 15.5 | 79.6 ± 25.6 |
| abstain_unknown | 89.1 ± 10.2 | 83.0 ± 8.2 | 94.1 ± 2.3 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| abstain_missing | 97.8 ± 3.8 | 96.1 ± 4.2 | 97.2 ± 4.8 | 100.0 ± 0.0 | 100.0 ± 0.0 |

#### Abstained, % of items

| test | plain | memory | text | struct | both |
|---|---|---|---|---|---|
| onehop | 90.8 ± 12.0 | 82.4 ± 9.8 | 45.3 ± 21.9 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| twohop_seen | 79.5 ± 18.4 | 66.2 ± 10.7 | 17.3 ± 9.1 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| twohop_unseen_entity | 78.1 ± 19.0 | 66.8 ± 9.1 | 16.9 ± 6.9 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| twohop_unseen_path | 58.8 ± 36.7 | 17.3 ± 11.3 | 1.2 ± 1.0 | 68.3 ± 28.0 | 64.0 ± 55.5 |
| changed_near | 87.8 ± 11.2 | 80.2 ± 7.5 | 34.9 ± 10.9 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| changed_mid | 85.8 ± 13.2 | 70.4 ± 5.4 | 28.4 ± 14.9 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| changed_far | 87.8 ± 12.7 | 78.0 ± 5.3 | 30.4 ± 18.2 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| abstain_unknown | 89.1 ± 10.2 | 83.0 ± 8.2 | 94.1 ± 2.3 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| abstain_missing | 97.8 ± 3.8 | 96.1 ± 4.2 | 97.2 ± 4.8 | 100.0 ± 0.0 | 100.0 ± 0.0 |

#### Stale answer after a fact change, % (weights fixed)

| test | plain | memory | text | struct | both |
|---|---|---|---|---|---|
| changed_near | 0.7 ± 0.7 | 2.0 ± 1.3 | 5.3 ± 2.0 | 0.4 ± 0.4 | 0.0 ± 0.0 |
| changed_mid | 1.3 ± 1.2 | 2.4 ± 0.4 | 4.0 ± 1.3 | 0.2 ± 0.4 | 0.0 ± 0.0 |
| changed_far | 1.8 ± 1.5 | 1.8 ± 1.0 | 3.6 ± 1.0 | 0.2 ± 0.4 | 0.0 ± 0.0 |

#### Structured readouts: entity link / relation path correct, %

| test | plain | memory | text | struct | both |
|---|---|---|---|---|---|
| onehop link | – | – | – | 100.0 ± 0.0 | 100.0 ± 0.0 |
| twohop_unseen_entity link | – | – | – | 100.0 ± 0.0 | 100.0 ± 0.0 |
| twohop_unseen_path link | – | – | – | 95.3 ± 8.1 | 84.0 ± 27.7 |
| onehop path | – | – | – | 100.0 ± 0.0 | 100.0 ± 0.0 |
| twohop_unseen_entity path | – | – | – | 100.0 ± 0.0 | 100.0 ± 0.0 |
| twohop_unseen_path path | – | – | – | 0.5 ± 0.9 | 0.7 ± 1.2 |

#### Long-context continuity, token accuracy % (no evidence for any arm)

| test | plain | memory | text | struct | both |
|---|---|---|---|---|---|
| passkey_T1024 | 9.0 ± 0.4 | 9.1 ± 0.3 | 9.7 ± 0.8 | 9.7 ± 0.6 | 9.6 ± 0.8 |
| passkey_T2048 | 9.4 ± 1.0 | 9.6 ± 1.2 | 10.2 ± 0.4 | 10.0 ± 0.6 | 9.8 ± 0.7 |
| passkey_T4096 | 9.6 ± 0.9 | 9.8 ± 0.7 | 9.6 ± 0.5 | 9.8 ± 0.3 | 10.0 ± 0.4 |
| kv4_T512 | 0.6 ± 0.1 | 0.8 ± 0.5 | 0.6 ± 0.3 | 0.9 ± 0.5 | 0.8 ± 0.4 |
| kv8_T1024 | 0.6 ± 0.1 | 0.7 ± 0.1 | 0.7 ± 0.0 | 0.5 ± 0.1 | 0.7 ± 0.0 |
| value_swap_T1024 | 0.7 ± 0.4 | 0.7 ± 0.2 | 0.8 ± 0.2 | 0.8 ± 0.1 | 0.6 ± 0.5 |

#### Long-context continuity, exact %

| test | plain | memory | text | struct | both |
|---|---|---|---|---|---|
| passkey_T1024 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| passkey_T2048 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| passkey_T4096 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| kv4_T512 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| kv8_T1024 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| value_swap_T1024 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |

#### Cost (CPU time and memory on this host)

| test | plain | memory | text | struct | both |
|---|---|---|---|---|---|
| params | 4,738,680 ± 0 | 4,937,950 ± 0 | 4,738,680 ± 0 | 4,791,331 ± 0 | 4,990,601 ± 0 |
| train tokens | 8,192,000 ± 0 | 8,192,000 ± 0 | 8,192,000 ± 0 | 8,192,000 ± 0 | 8,192,000 ± 0 |
| train tok/s | 5,453 ± 543 | 4,724 ± 444 | 4,792 ± 843 | 4,529 ± 670 | 4,406 ± 620 |
| train CPU s | 2,889 ± 152 | 3,430 ± 340 | 3,202 ± 412 | 3,458 ± 247 | 3,582 ± 393 |
| train peak RSS MB | 2,353 ± 14.20 | 2,497 ± 17.58 | 2,366 ± 27.57 | 2,648 ± 247 | 2,663 ± 34.41 |
| eval CPU ms / question (one-hop) | 9.13 ± 1.62 | 8.10 ± 0.66 | 12.38 ± 1.11 | 15.21 ± 1.69 | 17.96 ± 0.97 |
| eval CPU ms / question (changed_far) | 494 ± 87.91 | 439 ± 35.57 | 416 ± 37.46 | 734 ± 82.87 | 862 ± 48.39 |
| retrieval CPU ms / question | 0.0005 ± 5.6e-05 | 0.00057 ± 7.5e-05 | 1.23 ± 0.24 | 0.0071 ± 0.00068 | 0.0067 ± 0.00099 |
| eval CPU ms / seq (passkey_T4096) | 738 ± 17.28 | 898 ± 195 | 679 ± 41.63 | 655 ± 113 | 784 ± 65.18 |
| eval peak RSS MB | 1,458 ± 53.91 | 1,590 ± 56.92 | 1,475 ± 16.12 | 1,854 ± 45.81 | 2,011 ± 19.62 |

#### Probe: struct records shuffled at test time, accuracy % (in order -> shuffled)

| test | struct | both |
|---|---|---|
| onehop | 65.8 ± 20.9 -> 28.0 ± 9.5 (seeds [101, 202, 303]) | 75.7 ± 30.5 -> 35.5 ± 16.7 (seeds [101, 202, 303]) |
| twohop_seen | 95.0 ± 8.7 -> 80.8 ± 20.3 (seeds [101, 202, 303]) | 93.2 ± 10.6 -> 75.2 ± 21.9 (seeds [101, 202, 303]) |
| twohop_unseen_entity | 96.8 ± 5.6 -> 83.3 ± 17.4 (seeds [101, 202, 303]) | 92.9 ± 11.7 -> 75.4 ± 21.6 (seeds [101, 202, 303]) |
| changed_near | 71.1 ± 13.2 -> 54.0 ± 10.0 (seeds [101, 202, 303]) | 76.2 ± 22.4 -> 56.4 ± 21.1 (seeds [101, 202, 303]) |
| changed_mid | 76.2 ± 12.3 -> 57.3 ± 11.2 (seeds [101, 202, 303]) | 81.8 ± 22.7 -> 59.8 ± 19.3 (seeds [101, 202, 303]) |
| changed_far | 72.2 ± 15.5 -> 51.8 ± 13.5 (seeds [101, 202, 303]) | 79.6 ± 25.6 -> 54.0 ± 23.2 (seeds [101, 202, 303]) |

Store build cost (CPU, size): struct DB 0.51 ms, 104,527 bytes; BM25 text store 14.66 ms, 312,259 bytes.

#### Evidence budget check: how often the evidence holds the answer, % (k = 4 for both)

| test | text: answer in top 4 | struct (exact join): answer in records |
|---|---|---|
| onehop | 89.7 | 100.0 |
| twohop_seen | 1.0 | 100.0 |
| twohop_unseen_entity | 3.0 | 100.0 |
| twohop_unseen_path | 0.0 | 100.0 |
| changed_near | 46.0 | 100.0 |
| changed_mid | 42.7 | 100.0 |
| changed_far | 55.3 | 100.0 |

## Results (continuity track: recall rows only, 9.8M tokens, seed 101)

#### Long-context continuity, token accuracy % (no evidence for any arm)

| test | plain | memory |
|---|---|---|
| passkey_T1024 | 9.4 | 9.4 |
| passkey_T2048 | 8.2 | 8.2 |
| passkey_T4096 | 10.3 | 10.3 |
| kv4_T512 | 0.8 | 1.2 |
| kv8_T1024 | 1.0 | 1.1 |
| value_swap_T1024 | 0.9 | 1.0 |

#### Long-context continuity, exact %

| test | plain | memory |
|---|---|---|
| passkey_T1024 | 0.0 | 0.0 |
| passkey_T2048 | 0.0 | 0.0 |
| passkey_T4096 | 0.0 | 0.0 |
| kv4_T512 | 0.0 | 0.0 |
| kv8_T1024 | 0.0 | 0.0 |
| value_swap_T1024 | 0.0 | 0.0 |

## How far to trust this

- **Scale.** Each main-track arm is three seeds of 8.2M tokens at about 4.8M parameters; the continuity track is one
  seed. The ± figures are the standard deviation over the three seeds, not a confidence interval. Differences of a
  few points between arms that both sit near zero are noise.
- **Synthetic world.** The facts, names and question templates are synthetic (seed 4242), with five relations and
  a 1,024-token vocabulary in which every entity is one or two tokens. That makes exact joins easy for the database
  and keeps the language-modelling part small. It says nothing yet about open text.
- **What the answer readout learned.** The readouts (entity link and path) are right 100% of the time on
  answerable questions, so every struct miss is in reading the returned records. Per relation, the seeds split: on
  seeds where the reader took the first record, lives_in and born_in one-hops score 97-100%; where it did not, they
  score 55-58%, about a coin flip between the two city-valued records. works_for one-hops (one company record) still
  failed on most seeds (0-52%, 100% once); I did not find out why.
  Two-hop lives_in→in_country questions, whose answer is the only country in the evidence, score 99-100% on every
  seed. The shuffle probe agrees: the reader matches the answer's type and, on some seeds, the record's position,
  not the relation token. Training with shuffled records is the obvious fix to test.
- **Text control.** BM25 gets the answer into its top 4 for most one-hop questions, so the text arm's one-hop
  failure is a reading failure at this training budget, not a retrieval failure. On two-hop questions BM25 almost
  never finds the second hop, because the question does not name the intermediate city or company. The text
  arm's 15.8% on unseen-entity two-hops comes mostly from works_for→hq_in (up to 39% on one seed): BM25 finds the
  person's employer and the model recalls the company's headquarters from its weights, a partial composition of
  retrieved and parametric facts.
- **Parametric arms.** plain and memory did not learn the 3,560 facts from 8.2M tokens of mixed training (a
  doc-form recall probe on plain seed 101 got 2.7% top-1 against about 1.7% chance), so their low scores measure
  undertraining as much as architecture. The mail's question about learned memory versus structured retrieval at
  equal parameters is answered here only for this token budget.
- **Learned memory.** The Titans branch needed three stabilisers (inner-gradient clipping, a momentum cap, a norm
  limit on the fast weights) after it diverged in the first recall-only run. Without them the result would be NaN,
  not a comparison. With them it trains, but it neither stores the passkey nor the facts at this budget.
- **Deviations from H1 (the bake-off winner).** Scalar-gated DeltaNet (GDN-1) instead of GDN-2, multi-head
  attention instead of MLA, no mHC streams, and PyTorch instead of the MIXER-EXT C engine. Canon-A was added to every
  arm. The comparison between arms is fair; the absolute numbers are not H1's.

## Substitutions

- Hugging Face is blocked from this session, so no Wikipedia or other downloaded text was used. The fact world is
  synthetic and is exported as plain JSON in the Modular-AI record.
- download.pytorch.org refused the session's proxy, so PyTorch came from PyPI (2.15.0).
- The recall data are the bake-off's frozen sets (Modular-AI PR #241), plus three 1,024-token training mixes made
  with its `recall_gen`.

## Follow-up runs (2026-12-20): shuffled records and a per-hop path readout

Same host type (4-vCPU Xeon with AVX-512 and AMX, family 6 model 167 that day), same code, data, budget
(1,000 steps of 8 x 1,024 tokens) and tests as the main track; only the struct arm was retrained. Two changes,
both flags of `train.py`:

- `--shuffle-records`: the returned records go into the training sequence in random order, so the answer
  readout cannot use a record's position.
- `--hop-readout`: one attention per hop over the question's words picks the word that names that hop's
  relation, and one classifier, shared by both hops, maps the picked word (its embedding plus a projection of
  its hidden state) to a relation; a stop head decides whether a second hop exists. It adds 202,054 parameters
  (4.99M in all).

Runs: shuffled records alone on seed 101 only (scaled down to save compute), and shuffled records plus the
per-hop readout on seeds 101, 202 and 303. Each run is scored with the records in join order and, with
`--shuffle-evidence`, in random order. "original" is the main track's struct arm.

##### Answer accuracy, %: records in join order -> shuffled at test time

| test | original (3 seeds) | shuffled_records (1 seed) | shuffled_records+hop_readout (3 seeds) |
|---|---|---|---|
| onehop | 65.8 ± 20.9 -> 28.0 ± 9.5 | 64.8 -> 73.0 | 56.6 ± 3.5 -> 63.2 ± 4.3 |
| twohop_seen | 95.0 ± 8.7 -> 80.8 ± 20.3 | 100.0 -> 100.0 | 100.0 ± 0.0 -> 100.0 ± 0.0 |
| twohop_unseen_entity | 96.8 ± 5.6 -> 83.3 ± 17.4 | 100.0 -> 100.0 | 100.0 ± 0.0 -> 100.0 ± 0.0 |
| twohop_unseen_path | 2.0 ± 2.0 -> 2.0 ± 2.0 | 0.0 -> 0.0 | 82.5 ± 29.0 -> 82.5 ± 29.0 |
| changed_near | 71.1 ± 13.2 -> 54.0 ± 10.0 | 78.7 -> 81.3 | 71.8 ± 4.4 -> 75.3 ± 4.2 |
| changed_mid | 76.2 ± 12.3 -> 57.3 ± 11.2 | 80.0 -> 82.0 | 73.1 ± 4.1 -> 75.6 ± 5.6 |
| changed_far | 72.2 ± 15.5 -> 51.8 ± 13.5 | 76.0 -> 79.3 | 69.3 ± 4.7 -> 72.4 ± 4.3 |
| abstain_unknown | 100.0 ± 0.0 -> 100.0 ± 0.0 | 100.0 -> 100.0 | 100.0 ± 0.0 -> 100.0 ± 0.0 |
| abstain_missing | 100.0 ± 0.0 -> 100.0 ± 0.0 | 100.0 -> 100.0 | 100.0 ± 0.0 -> 100.0 ± 0.0 |

##### One-hop accuracy by relation, %: in order -> shuffled

| relation | original | shuffled_records | shuffled_records+hop_readout |
|---|---|---|---|
| lives_in | 84.5 ± 23.3 -> 36.4 ± 9.8 | 58.9 -> 69.5 | 58.9 ± 5.4 -> 66.0 ± 7.6 |
| born_in | 84.3 ± 24.9 -> 33.3 ± 10.5 | 46.5 -> 58.3 | 39.4 ± 11.4 -> 50.0 ± 7.3 |
| works_for | 13.7 ± 19.6 -> 8.6 ± 12.5 | 98.1 -> 98.1 | 76.8 ± 17.2 -> 77.1 ± 16.5 |

##### Relation path readout correct, % (records in order)

| test | original | shuffled_records | shuffled_records+hop_readout |
|---|---|---|---|
| onehop | 100.0 ± 0.0 | 100.0 | 100.0 ± 0.0 |
| twohop_seen | 99.8 ± 0.3 | 100.0 | 100.0 ± 0.0 |
| twohop_unseen_entity | 100.0 ± 0.0 | 100.0 | 100.0 ± 0.0 |
| twohop_unseen_path | 0.5 ± 0.9 | 0.0 | 83.0 ± 29.4 |
| changed_near | 100.0 ± 0.0 | 100.0 | 100.0 ± 0.0 |
| changed_mid | 100.0 ± 0.0 | 100.0 | 100.0 ± 0.0 |
| changed_far | 100.0 ± 0.0 | 100.0 | 100.0 ± 0.0 |

What this settles:

1. **The position shortcut is gone.** Trained with shuffled records, the struct arm no longer loses accuracy when
   the records are shuffled at test time (one-hop 64.8% in order, 73.0% shuffled, against 65.8% falling to 28.0%
   before; two-hop and changed facts hold or rise). The shuffle caveat in the main results no longer applies to a
   model trained this way.
2. **The answer readout still does not match the relation.** Without the position cue, one-hop questions with two
   city-valued records (lives_in, born_in) sit near a coin flip (39-70%), while works_for, whose answer is the only
   company in the records, rose from 14% to 77-98%. The reader picks the record whose answer has the right type.
   This is now the one weak spot of the struct arm, and it is a reading problem, not a retrieval one (the evidence
   holds the answer 100% of the time).
3. **The per-hop readout composes an unseen path.** born_in then in_country, never asked in training, is answered
   82.5 ± 29.0% (100%, 49% and 98.5% by seed) against 2.0% before, and the path readout is right about as often,
   (83.0%), so the exact join does the rest. One seed in three got it only about half the time; it is a large gain, not
   a solved case. The readout stays 100% right on every seen path, entity link and change test.
4. **Cost.** Training CPU was 3,437 s for shuffled records (seed 101) and 4,090-4,629 s with the per-hop readout,
   against 3,458 ± 247 s for the original struct arm, all at 2 threads; these runs shared the 4 cores with another
   job, so their timings are less clean than the main table's. Peak training RAM was about 3.0 GB.

## Follow-up runs (2026-12-24): answer readout, lookup controls, registry binding, Unicode names

Proposal of 2026-12-20, "BCIR #848 with Modular-AI #242", steps 1 to 5. Same code base, data, budget (1,000 steps
of 8 x 1,024 tokens, 8.2M tokens) and frozen tests as the main track; only the struct arm was trained. Host: Claude
Duet cloud session, 4-vCPU Intel Xeon (family 6 model 207, AVX-512 and AMX), 15 GiB, PyTorch 2.16.0 (PyPI), two
runs at two threads each. No other job ran on this cloud computer: the R1-lite and hybrid-architecture tasks
started the same day ran in their own sessions, and the load average here stayed at 3.9-4.0 (these four threads).
Every test keeps the weights fixed.

What ran, all with `--shuffle-records`:

| run set | flags | seeds | parameters |
|---|---|---|---|
| shuffled_records | none beyond shuffling (step 1) | 202, 303 new; 101 from 2026-12-20 | 4,791,331 |
| answer_readout | `--hop-readout --answer-readout` (step 2) | 101, 202, 303 | 5,094,857 |
| answer_readout_detached | `--hop-readout --answer-readout --answer-readout-detach` | 101, 202, 303 | 5,094,857 |
| hop_readout_rerun | `--hop-readout`, the 2026-12-20 configuration retrained here | 101 | 4,993,385 |

**The relation-matched answer readout** (`model.answer_readout`, +101,472 parameters). At the ANS token, a query
made of the hidden state plus an embedding of the relation the answer must come through (the path's last hop)
scores each returned record at its relation token, or at its NOREC token for an empty join. The answer is the
chosen record's object, or ABSTAIN for NOREC. Training supervises the record that holds the answer (relation =
last hop and object = answer; NOREC for an ABSTAIN item), given the gold relation; at test time the relation comes
from the per-hop path readout. The language-model head is still trained and is scored beside it (`lm_head_acc`).
The detached variant trains the same readout with `detach`: its loss reaches neither the backbone nor the shared
embedding, so the backbone trains as in the per-hop run alone (gradient clipping still sees the readout's norm).

**Lookup controls** (`evaluate.py --lookup`, SLM_ROADMAP §7.2(3): a fixed checkpoint replayed with no lookup, exact
lookup and shuffled rows). On the same frozen candidate set: *real* is the exact join; *none* appends no records;
*wrong* runs the same predicted path from another entity of the same type (a fixed map, `wrong_key`, exported as
`wrong_lookup_map.jsonl`). Retrieval is scored apart from the answer: `retrieval_recall` is the share of items whose
evidence holds the record that carries the gold answer (for an ABSTAIN item, a NOREC record).

**Registry binding** (`registry_bind.py`, over `training/tools/db/sources.py` from #851). Every fact is a catalog
row owned by one registered, saved, granted, captured, validated and indexed source: civil-records (lives_in,
born_in), employment (works_for), company-filings (hq_in), gazetteer (in_country, refresh interval 60), and a
change-feed that holds the frozen test set's 450 fact changes as rows of their own (4,010 rows in all). Each
lookup takes the registry's admission for org, user, purpose and time, intersects the rows the join needs with
that mask before any read, and fetches the admitted rows through `Registry.fetch`, which re-checks scope,
generation and row content. Fixtures: *open*; *revoked* (the employment source revoked); *stale* (queried after
the gazetteer's refresh interval); and, in `fixture_checks`, a stale admission after a new revision, an
out-of-bounds row, a cheap but illegal request (an admission cached before a revocation, reused instead of asking
again), an ungranted purpose (train) and an ungranted user. `LookupRequest` from SLM-2 has not landed, so the
binding calls the registry directly; wiring it to `LookupRequest` is the remaining part of step 4.

**Unicode entity names** (`unicode_names.py`, step 5). The model reads token ids, so Unicode is tested in the name
join: every person gets a written name, and the question's subject arrives as a string. The join uses UC-8b's
functions from the vendored Unicode 17 data: UTS #39 skeleton and mixed-script test, and the UCA (UTS #10, DUCET)
level-1 key. Policy: an exact NFC match joins; a mixed-script mention, or one with a known name's skeleton that is
not that name, is refused as a lookalike; under policy *fold* only, a mention whose level-1 key matches exactly one
name joins as a diacritic variant; anything else is no match (NOREC). Six certified splits of 300 items each:
canonical, diacritic (1-2 letters accented), lookalike (one letter swapped for a Cyrillic or Greek homoglyph),
latin_lookalike ("m" written "rn", one script), and unknown names with diacritics or a homoglyph.

##### Per seed: one-hop (records in order -> shuffled at test time) and the held-out path born_in then in_country

| run set | seed 101 | seed 202 | seed 303 |
|---|---|---|---|
| shuffled_records: one-hop | 64.8 -> 73.0 | 73.8 -> 77.5 | 68.5 -> 76.8 |
| answer_readout: one-hop | 100.0 -> 100.0 | 100.0 -> 100.0 | 100.0 -> 100.0 |
| answer_readout_detached: one-hop | 100.0 -> 99.8 | 98.5 -> 98.5 | 100.0 -> 100.0 |
| hop_readout_rerun: one-hop | 33.8 -> 42.0 | – | – |
| 2026-12-20 per-hop readout: unseen path | 100.0 | 49.0 | 98.5 |
| answer_readout: unseen path | 49.0 | 0.0 | 0.0 |
| answer_readout_detached: unseen path | 100.0 | 0.5 | 100.0 |
| hop_readout_rerun: unseen path | 49.0 | – | – |

##### Answer accuracy, % (mean ± sd over 3 seeds; abstention items: share answered ABSTAIN), real lookup

| test | shuffled_records | answer_readout | answer_readout_detached |
|---|---|---|---|
| onehop | 69.0 ± 4.5 -> 75.8 ± 2.4 | 100.0 ± 0.0 -> 100.0 ± 0.0 | 99.5 ± 0.9 -> 99.4 ± 0.8 |
| twohop_seen | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| twohop_unseen_entity | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| twohop_unseen_path | 0.0 ± 0.0 | 16.3 ± 28.3 | 66.8 ± 57.4 |
| changed_near | 80.7 ± 3.5 | 100.0 ± 0.0 | 99.6 ± 0.8 |
| changed_mid | 82.2 ± 1.9 | 100.0 ± 0.0 | 99.8 ± 0.4 |
| changed_far | 77.8 ± 2.5 | 100.0 ± 0.0 | 99.8 ± 0.4 |
| abstain_unknown | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| abstain_missing | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |

The language-model head of the same answer_readout models scores 43.2 ± 7.6% on one-hop and 64.7-72.9% on the
changed tests; the readout, reading the same evidence, scores 100%, and it points at the answer record on 100% of
the items whose evidence holds one. By relation, one-hop lives_in, born_in and works_for are each 100.0 ± 0.0% in
order and shuffled (shuffled_records alone: 65.3 / 55.1 / 93.3% in order).

##### Lookup controls, answer accuracy %, answer_readout (3 seeds), weights fixed

| test | real | none | wrong entity | wrong: follows the wrong entity's answer |
|---|---|---|---|---|
| onehop | 100.0 ± 0.0 | 0.0 ± 0.0 | 1.2 ± 0.0 | 98.8 ± 0.0 |
| twohop_seen | 100.0 ± 0.0 | 0.0 ± 0.0 | 5.0 ± 0.0 | 95.0 ± 0.0 |
| twohop_unseen_entity | 100.0 ± 0.0 | 0.0 ± 0.0 | 4.7 ± 0.0 | 95.3 ± 0.0 |
| changed_near / mid / far | 100.0 / 100.0 / 100.0 | 0.0 / 0.0 / 0.0 | 5.3 / 4.7 / 2.0 | 94.7 / 95.3 / 98.0 |
| abstain_unknown | 100.0 | 100.0 | 100.0 | – |
| abstain_missing | 100.0 | 100.0 | 15.0 | – |

"Follows" counts the wrong entity's answer, including ABSTAIN where that entity has no such fact. Retrieval recall
with the real lookup is 100% on every test except the unseen path, where it equals the path readout's accuracy
(the join only returns the answer record when the path is right); accuracy given a hit is 100% for answer_readout,
and 71.1-100% for shuffled_records (one-hop 71.1%). With no lookup, the shuffled_records models (LM head) answer
1.6-4.7% and never abstain, not even on unknown names (0%): their abstention comes entirely from the NOREC record.

##### Registry-bound lookup (`--lookup registry`), the 8 models with checkpoints (shuffled_records 202 and 303, both readout sets)

| fixture | evidence identical to the struct DB's | items with a refused path row | abstained on those | most bytes any refused request read |
|---|---|---|---|---|
| open | 100% of items, every model | 0 | – | 0 |
| revoked (employment) | 38.1% | 369-453 per model | 3,036 of 3,036 (100%) | 0 |
| stale (gazetteer) | 71.3-81.8% | 348-548 per model | 3,282 of 3,283 (99.97%) | 0 |

The one refused item answered (answer_readout seed 101, an unseen-path question whose country row was refused)
gave a city. The registry's own refusal fixtures (`registry_fixture_checks.json`), each with bytes read: a row
outside the admission, the stale source's row, a stale admission after a new gazetteer revision, and an admission
cached before the employment source was revoked, reused instead of asking again, are all refused before any read
(0 bytes); the stale, superseded, revoked, ungranted-purpose and ungranted-user masks admit 0 rows; an admitted
row reads 54 bytes. Through the change-feed rows, changed facts with the weights fixed score the same as with the
plain store (99.6-100% for the readout models). A
registry lookup costs 14.6 ms of CPU per one-hop question against 0.015 ms for the plain struct DB, because
`Registry.admit` and `fetch` reload and replay the generation's event log on every call; a cached, generation-
pinned state would remove most of it.

##### Unicode names (join, both policies; then every answer_readout and answer_readout_detached model)

| split (300 each) | strict | fold | model answer, fold (6 models) |
|---|---|---|---|
| canonical | 300 joined | 300 joined | 98.3-100% correct |
| diacritic | 300 no match | 300 joined (level-1 key) | 98.7-100% correct |
| lookalike (Cyrillic / Greek letter) | 300 refused | 300 refused | 100% abstained |
| latin_lookalike ("rn" for "m") | 300 refused | 300 refused | 100% abstained |
| unknown_diacritic | 300 no match | 300 no match | 100% abstained |
| unknown_lookalike | 300 refused | 300 refused | 100% abstained |

No lookalike was ever joined, under either policy, and a diacritic variant joined only under fold, always to the
right person. Under strict, the diacritic split abstains 100%. The join costs 0.03 ms per lookup after a one-off
4.2 s load of the Unicode 17 tables.

##### Cost

Training CPU at 2 threads: shuffled_records 4,223-4,267 s (3,746-3,819 tok/s), answer_readout 5,027-5,056 s
(3,168-3,211 tok/s), answer_readout_detached 4,814-5,167 s (3,125-3,346 tok/s). Peak training RAM 2.99-3.24 GB,
peak scoring RAM 1.84-2.07 GB; scoring costs 19-22 ms per question for the struct arms.

What this settles:

1. **The answer readout now matches the relation (step 2).** With the records shuffled in training and the
   relation-matched readout, one-hop is 100% in order and 100% shuffled on all three seeds (98.5-100% detached),
   up from 69.0% / 75.8% for shuffled records alone; changed facts rise from 78-82% to 99.6-100%. The proposal's
   gate is one-hop at least 90% in order and shuffled: **met**. Its second half, the unseen path holding at 80% or
   more: **not met**, and not because of the answer readout. Whenever the path readout predicts born_in then
   in_country, the answer readout is right (100% given a hit); the failures are all in the path readout, which on
   the failing seeds predicts born_in alone (stop after one hop), in_country alone, or works_for then in_country.
2. **The unseen path is a per-run lottery, not a property of the setup.** The 2026-12-20 configuration retrained
   here on seed 101 got 49% where the same seed got 100% on 2026-12-20 (same code, data, seed and PyTorch; the
   losses match at step 0 and drift apart from step 200, on a different CPU model). Across the ten per-hop runs
   the composition worked 4 times (98.5-100%), half-worked 3 times (49%) and failed 3 times (0-0.5%). The detached
   readout got 2 of 3 and the coupled one 0 of 3 above 80%, but with run-to-run noise this large that difference
   does not support a conclusion. Making the stop decision and the shared relation classifier robust (more
   two-hop templates, or a supervised hop count) is the next fix, not more seeds of this setup.
3. **The lookup controls show the struct arms read the lookup and nothing else (step 3).** With no records, every
   answerable test falls to 0-4.7%; with the wrong entity's records, the answer follows that entity 94.7-98.8% of
   the time and the gold answer survives only where the two entities share it (1.2-5.3%). The readout never
   checks that the records name the asked subject, so a wrong join is never caught: the struct arm's guard is the
   join and the registry, not the reader. Retrieval and answering now score apart: the evidence holds the answer
   record on 100% of the tests with a known path, and the remaining errors of shuffled_records (one-hop 71.1%
   given a hit) are reading errors.
4. **The registry binding holds its gates (step 4).** With every source admitted the evidence is identical to the
   plain store's on every item; every refused request read 0 bytes; and with no eligible evidence the models
   abstained on 6,318 of 6,319 refused items. Changed facts with the weights fixed score as they do on the plain
   store. This makes
   the struct arm the model-side test of the tracker's "Initial offline RAG" row for retrieval admission, with two
   gaps: `LookupRequest` (SLM-2) is not wired yet, and the per-call registry replay costs about 15 ms a question.
5. **Unicode names (step 5) pass at the join.** A lookalike, mixed-script or single-script, is refused, never
   silently joined; a diacritic variant joins only where the policy allows; the models abstain on every refused
   or unmatched name. The model itself never sees the strings, so this tests the name index, not the backbone.

Raw records: Modular-AI `BCIR Model Training/memory-ablation-4.8m-study/results/followup-2026-12-24/`, fixtures and
their sha256 manifest in `data/followup-2026-12-24/`.

## What to run next

1. ~~Train struct with shuffled records~~ and ~~a compositional path readout~~: done, see "Follow-up runs"
   (2026-12-20).
2. ~~Make the answer readout match the relation~~: done, see "Follow-up runs (2026-12-24)". One-hop 100% in order
   and shuffled.
3. **Make the per-hop path readout reliable on the unseen composition.** It worked on 4 of 10 runs. Candidates:
   supervise the hop count directly, train more two-hop templates per relation word, or share the stop decision
   with the relation classifier; score 5 seeds, and rerun one seed twice to measure run-to-run noise.
4. **Wire the registry binding to SLM-2's `LookupRequest`** once it lands, and cache the registry state per
   generation so a lookup does not replay the event log (about 15 ms a question now).
5. **Check the subject in the answer readout.** The wrong-entity control shows the reader follows any records it is
   given; a subject match between the question's mention and the record (or a refusal when they differ) would
   catch a wrong join.
6. **Longer recall training for continuity.** Neither arm learned passkey or key-value recall in 9.8M recall-only
   tokens at this size. A 20-40M-token recall run of plain against memory, on the C engine with AMX, is the
   cheaper way to get a non-chance answer before comparing them.
7. **More tokens for the parametric arms** (for example 50M, facts repeated more often) before reading anything into
   plain against memory on the fact tests.

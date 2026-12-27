# 4.8M memory ablation (learned memory vs structured retrieval)

Results and verdicts: `docs/research/BCIR_MEMORY_ABLATION_4P8M_REPORT_2026-12-16.md`. Data and raw per-run
records: Modular-AI, `BCIR Model Training/memory-ablation-4.8m-study/`.

The experiment asks, at about 4.8M parameters and on one CPU host, what each of two additions does to the same
backbone: a learned deep memory (Titans-style) and structured retrieval from a pinned fact database with exact
joins done outside attention. Five arms share one backbone and one training stream:

| arm | learned memory | retrieval at answer time | readouts |
|---|---|---|---|
| `plain` | no | none | no |
| `memory` | Titans MAG branch in block 5 | none | no |
| `text` | no | BM25 over the facts written as sentences (control) | no |
| `struct` | no | pinned fact DB, exact one- and two-hop joins | yes |
| `both` | Titans MAG branch in block 5 | pinned fact DB, exact joins | yes |

Both retrieval arms get the same evidence budget (k = 4 records or sentences per question), so the structured arm
gets no credit merely for seeing the answer: BM25 also returns the answer sentence for most one-hop questions.

## Files

| file | what it holds |
|---|---|
| `model.py` | backbone (3:1 gated DeltaNet / global NoPE attention, Canon-A, SwiGLU), Titans memory, the two readouts |
| `kb.py` | the synthetic world, question templates, the struct DB (name index, relation tables, joins), BM25 store |
| `data.py` | training stream (fact documents, QA with evidence, fact-change episodes, recall rows) and frozen eval sets |
| `train.py` | one run: `--arm --seed --steps --p-recall`; writes `ARM_sSEED.pt` and `.train.json` |
| `evaluate.py` | weights fixed; two passes for struct arms (readouts, then join, then answer); writes `.eval.json` |
| `aggregate.py` | mean ± sd over seeds into `results.json` and `results.md` |
| `ev_hit.py` | how often each arm's evidence holds the answer (`runs/evidence_hit.json`) |
| `export_data.py` | writes the world and the frozen KB eval set as plain JSON (`world.json`, `eval_kb.jsonl`) |
| `run_job.sh` | train then evaluate one run; `main` track or `cont` (continuity) track |
| `followup_table.py` | struct follow-up runs against the original struct arm, records in order and shuffled |
| `registry_bind.py` | the fact store bound to the offline source registry (`training/tools/db/sources.py`), its fixtures |
| `unicode_names.py` | written entity names and the Unicode name join (UTS #39 skeleton, UCA level 1), its gates |
| `lookup_table.py` | the 2026-12-24 follow-ups: answer readout, lookup controls, registry fixtures |
| `export_followup_data.py` | the 2026-12-24 fixtures as plain files with a sha256 manifest |
| `path_diag.py` | which relation path the readouts predict for the held-out composition, per seed |
| `run_followup.sh` | one 2026-12-24 run: train, then score with every lookup control and the Unicode split |

## The two readouts (struct and both arms)

The shared backbone reads the question once. At the question's end token:

1. **Ranker readout**: a pointer over the question's tokens picks the subject mention, and two classifiers pick the
   first relation and the second relation (or none). The mention goes through the DB's name index (canonical names
   and aliases); the join runs in Python, outside attention.
2. **Answer readout**: the evidence records the join returned (hop order first, then the subject's other records
   up to k = 4) are appended, and the language-model head answers with an entity token or `ABSTAIN`.

## Tests (weights fixed for all of them)

- `onehop`, `twohop_seen`: facts and paths seen in training.
- `twohop_unseen_entity`: two-hop questions about 400 people (group B) never asked a two-hop question in training.
- `twohop_unseen_path`: the composition born_in then in_country, never asked in training for anyone.
- `changed_near/mid/far`: a fact is changed by a statement placed 8-64, 300-700 or 1,500-2,800 tokens before the
  question. The DB and the text store are updated; the weights are not. `stale_rate` counts the old answer.
- `abstain_unknown`, `abstain_missing`: names not in the world; people with no employer asked for their
  employer's headquarters.
- Long-context continuity: six recall sets from the frozen bake-off data (passkey at 1,024, 2,048 and 4,096 tokens;
  kv4, kv8, value_swap), with no evidence for any arm. A separate continuity track trains `plain` and `memory` on
  recall rows only.

## Follow-up flags (2026-12-20)

`train.py --shuffle-records` puts the struct arms' returned records in random order during training.
`train.py --hop-readout` replaces the two path classifiers with a per-hop readout: one attention per hop over
the question's words and one relation classifier shared by both hops, plus a stop head for the second hop.
`evaluate.py` reads the flag from the run's `.train.json`. Results are in the report's "Follow-up runs" section.

```
python train.py --arm struct --seed 101 --steps 1000 --p-recall 0.35 --out runs_hop --shuffle-records --hop-readout
python evaluate.py --arm struct --seed 101 --runs runs_hop
python evaluate.py --arm struct --seed 101 --runs runs_hop --shuffle-evidence
python followup_table.py --run original=runs --run hop=runs_hop
```

## Follow-ups (2026-12-24)

- `train.py --answer-readout` (struct arms): a relation-matched answer readout. At the ANS token a query made
  of the hidden state plus an embedding of the path's last relation scores each returned record at its relation
  token (or its NOREC token); the answer is the chosen record's object, or ABSTAIN for NOREC. Training supervises
  the record that holds the answer, given the gold relation; scoring uses the relation the readouts predicted.
  `evaluate.py` reports the readout's answer as `acc` and the language-model head's as `lm_head_acc`.
  `--answer-readout-detach` trains the same readout without its loss reaching the backbone or the embedding.
- `evaluate.py --lookup none|wrong|registry` (weights fixed; SLM_ROADMAP §7.2(3)): no records; the same predicted
  path joined from another entity of the same type (`wrong_key`); or the registry-bound store with
  `--registry-fixture open|revoked|stale`. Every struct eval also scores retrieval apart from the answer:
  `retrieval_recall` (the evidence holds the record that carries the gold answer, or NOREC for an ABSTAIN item),
  `acc_given_hit`, `acc_given_miss`.
- `registry_bind.py` (run alone: the refusal fixtures) and `unicode_names.py` (the Unicode split and its gates;
  with `--runs --seed`, a trained model answers each item) read `BCIR_REPO` when the code runs outside the tree.

```
./run_followup.sh ans 101      # or shuf / ansdet / hop; the lines below are what it runs
python train.py --arm struct --seed 101 --steps 1000 --p-recall 0.35 --out runs_ans \
    --shuffle-records --hop-readout --answer-readout
python evaluate.py --arm struct --seed 101 --runs runs_ans                       # real lookup
python evaluate.py --arm struct --seed 101 --runs runs_ans --shuffle-evidence --no-cont
for lk in none wrong; do python evaluate.py --arm struct --seed 101 --runs runs_ans --lookup $lk --no-cont; done
for fx in open revoked stale; do
  python evaluate.py --arm struct --seed 101 --runs runs_ans --lookup registry --registry-fixture $fx --no-cont
done
python unicode_names.py --out runs_ans/unicode_names_s101.json --runs runs_ans --seed 101
python lookup_table.py --run shuffled_records=runs_shufrec --run answer_readout=runs_ans --json-out followup.json
python export_followup_data.py --out fixtures
```

## Reproduce

```
python -m venv venv && . venv/bin/activate && pip install torch numpy
# recall training mixes (recall_gen from the bake-off data's src/)
for s in 101 202 303; do recall_gen train 1024 2500000 900$s data/r0mix_T1024_s$s.rcl; done
./run_job.sh main struct 101        # train + evaluate one run
python aggregate.py --runs runs
```

`train.py` also reads the bake-off's `recall/r0_train/r0_train_T256_sSEED.rcl` and `evaluate.py` its
`recall/eval/*.rcl`; point `BAKEOFF_DATA` at the bake-off data directory (Modular-AI PR #241 builds it). None of the training streams overlaps the eval sets
(`rcl.py overlap`: 0 for every set).

# Fresh staged Unicode alignment

**Keep four-layer GQA at width 128 as the recall baseline.** The
[previous recall measurement](H2_RESULTS.md) was 61.76%. This follow-up
tested transfer in isolation. It did not remeasure recall or condition a
decoder on lookup results.

## What changed

The [driver](h2_staged.py) trained 12 new fits. Three paired seeds
(404, 505, 606) each crossed four-layer GQA and the four-layer 3:1 hybrid
with category supervision on and off. Each checkpoint was reloaded and
scored with the original continuation input and with that input zeroed
at successful scalar completion. This gives 24 evaluations on identical
pairs of weights. Only the feature table trained during the first 16
updates. The next 64 trained on matched ASCII batches at 0.003 with a
16-update feature ramp to 0.25 and feature learning rate 0.0009. The
margin was fixed at 0.5 from the previous development sweep.

We excluded the old question bank and selected 24 characters per label
for each of two tasks using deterministic hash order among left-to-right
two-byte candidates below U+0590. Labels use complete UTS #39 skeletons
or UCA primary sequences matching a member of the a–m or n–z anchor
group. The two tasks share no test scalars. The new split reserves all
96 before forming training or development pairs. Every model starts
fresh. These are new questions for this experiment, and earlier studies
could have used some scalars in their own training sets.

## Accuracy on the new questions

Each entry is a percentage over 48 characters × 3 seeds. Two-choice
accuracy compares just the label logits. Full accuracy requires the
label to win across all 8,192 outputs. The same characters recur across
seeds. Treat small differences as exploratory.

| Model | Category loss | Input | Skeleton two-choice | Skeleton full | UCA L1 two-choice | UCA L1 full |
|---|---|---|---:|---:|---:|---:|
| GQA | On | Keep | 65.28 | 64.58 | 78.47 | 78.47 |
| GQA | On | Zero | 64.58 | 61.81 | 70.14 | 68.75 |
| GQA | Off | Keep | 63.19 | 56.25 | 67.36 | 65.28 |
| GQA | Off | Zero | **67.36** | **66.67** | **78.47** | **78.47** |
| H1 | On | Keep | 61.11 | 58.33 | 66.67 | 66.67 |
| H1 | On | Zero | 61.81 | 60.42 | 70.14 | 70.14 |
| H1 | Off | Keep | 55.56 | 40.28 | 56.94 | 43.06 |
| H1 | Off | Zero | 59.72 | 46.53 | 70.14 | 62.50 |

Zeroing helped GQA when the category term was disabled. With that term
enabled it cost 8.33 points on the primary-weight test. Keep both factors
separate. The old H1 margin-only advantage did not repeat here. No
condition reached 80% on either new task. No model placed the next
continuation byte in its top five. The loss supervised class answers.
A language-model claim requires a separately supervised byte objective.
Maximum cached versus full logit drift was 0.00006676.

Next, retain staged GQA with the category term and original input as
the control. Compare the margin-only zeroed configuration with identical
character exposure on a wider script-balanced holdout. Check next-byte
prediction and final label accuracy separately. Keep clipping and warmup
calibration on the recall track, and require SLM-4 replay before attaching
retrieval. Defer hardware work and promotion.

## Reproduce

Use the [H2-A2 peer and UC-8b build](H2_RESULTS.md) at the recorded
revisions. Point `REVISED` at the peer study directory. Start with a
fresh output directory.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 training/tools/slm/h2_staged.py --peer "$REVISED" \
  --bundle build/uc-h2 --out build/slm2-staged
```

The [Modular-AI evidence](https://github.com/Mecca-Research/Modular-AI/tree/0eea5bfc8386e33885907e5cf4512424a2aad968/BCIR%20Model%20Training/bcir-staged-unicode-followup)
includes per-update and per-question logs, input pins, inference
checkpoints and an independent verification script. The machine exposed
nine logical CPUs on an AMD EPYC 9V74, 10,206,448 KiB RAM, no swap and
no GPU. Debian 13 ran GCC 14.2, Python 3.12.16, NumPy 2.3.5 and OpenBLAS
0.3.30. The BCIR pool used two threads. See `engine.json` for the
topology, flags, exact runtime versions and compilation inputs. No
optimizer-resume or throughput claim follows from these fits.

# Measuring language capability before knowledge ingestion

[System sequence](BCIR_UNICODE_DATABASE_SLM_ROADMAP.md) ·
[Wikipedia](BCIR_WIKIPEDIA_ROADMAP.md) · [Coding](BCIR_CODING_ROADMAP.md) ·
[SLM laboratory](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/SLM_ROADMAP.md)

**First experiment after portable optimization and before kernel fusion.** Freeze the scalar implementation, the portable optimized path,
all 24 current profiles, input hashes, model state and question set. Keep
the evaluation independent of the later host-specific kernel choice.

## Frozen baseline

The [Modular AI experiment](https://github.com/Mecca-Research/Modular-AI/tree/main/BCIR%20Model%20Training/Unicode%20Language%20Processing/bcir-language-only)
owns lesson text, split commitments, predictions, fitted checkpoints and the
replay instructions. The sealed evaluation package stays outside the training
repositories. BCIR contains the [scoring rules](../database/tools/slm/language_eval.py)
and the [optional Torch reader](../database/tools/slm/lesson_reader.py).
Running BCIR alone downloads neither data nor weights.

Use the script panel on each of the 24 cumulative generations. Score the
language panels separately in English, Hindi and Korean. These controlled
exercises cover parts of courses 1 through 4. They do not certify a full
course, independently reviewed proficiency or a human grade level. Require
independent language review and new source families before broader claims.
Do not pool seeds, aliases of a generation or ablations as new examples.

## What can we attribute to Unicode?

The Unicode build can answer questions about a spelling, encoding, boundary
or collation key exactly. A model can learn how to use those features.
Two languages can share an alphabet and assign different meanings and
syntax to the same sequences. The Unicode tables alone cannot determine
which interpretation is correct. A successful character lookup therefore
does not establish reading comprehension. Test that distinction directly.

| Arm | Available inputs | Question it answers |
| --- | --- | --- |
| A | Scalar Unicode and exact queries, no fit | Which tasks can the engine solve alone? |
| B | Unicode records and supervised character tasks only | How far does character training transfer without prose? |
| C | Language lessons with byte tokens and no record features | What does the prose teach by itself? |
| D | Same lessons as C with real Unicode features | Does Unicode improve transfer per byte or step? |
| E | Same as D with permuted features and with each head disabled in turn | Are gains tied to correct features? |
| F | Frozen D with oracle spans, then live retrieval, then irrelevant spans | Is the limiting step language, evidence selection or grounding? |

Use a fresh initialization for B–E. A model previously exposed to BCIR docs,
code or GPT conversations cannot serve as the pure-language baseline. Keep
Wikipedia, programming examples, answer keys and benchmark text out of B–E.
For F initially supply short invented documents and counterfactual entities.
Use real Wikipedia and code only after the Unicode optimization and kernel
report. Save that later comparison as a distinct experiment.

## Lesson sequence

Each lesson needs authored demonstrations, a verifier, disjoint independent
items, common errors, and a held-out transfer task. Use rights-cleared resources
and first-language review. Start with English and at least two structurally
different languages, including one whose writing system uses combining marks.
Repeat the script-level regressions across every profile. Script coverage
does not establish language coverage.

| Course | Practice | Independent test |
| --- | --- | --- |
| 1. Orthography | Graphemes, spelling, punctuation, letter and word boundaries | Invented words, new fonts represented as text variants, decomposed forms and mixed scripts |
| 2. Vocabulary and morphology | Word families, compounds, function words, agreement and inflection | Previously unseen roots, affixes and role reversals |
| 3. Grammar | Dependencies, tense, negation, quantifiers, clauses and reference | Minimal pairs, novel combinations and ambiguous pronouns |
| 4. Reading | Literal questions, paraphrase, temporal order and following multistep instructions | New short stories, contradictory statements and unanswerable questions |
| 5. Discourse | Causality, coreference, argument, summary and correction | Longer passages, conflicting narrators, changed premises and evidence spans |
| 6. Advanced language | Analogy, pragmatics, qualification, precise definitions and structured explanation | Unseen genres, unfamiliar concepts defined in-context and blinded rubric scoring |

Separate passage comprehension from recall. A fact-free task must supply every
premise or permit abstention. Introduce a new topic by giving the same question
without a passage, with the right passage, and with a plausible distractor.

## Measurement and promotion

1. Split by source, topic, author, template family and morphological root before
   creating variations. Deduplicate exact and near matches across all splits.
   Keep sealed questions outside the training repositories. Record permission,
   provenance, split digest, configuration, parameter count, bytes read, tokens,
   updates, peak memory, hardware and elapsed time in the experiment ledger.
2. Match bytes and update budgets across learned arms. Also report equal-time
   comparisons. Use seeds 101, 202 and 303 and report each seed separately.
   Measure bits per UTF-8 byte across tokenizers. Compare perplexity only with
   a shared tokenizer. Report exact match, macro F1, entailment, reference
   resolution, unsupported claims, calibration and abstention by task and language.
3. As initial engineering gates, require exact scalar parity, at least 200
   independent test items per scored skill and language, and a paired 95%
   interval by source family. Do not treat repeated seeds as extra people or
   unique questions. Advance a course provisionally at 85% on its held-out
   tasks with fewer than 5% unsupported answers and no prior-course loss over
   two percentage points. Revisit thresholds on the development split before
   opening sealed tests. Publish failures and uncertain comparisons.
4. Count requests answered exactly with zero learned calls, routed requests,
   attended spans, bytes decoded, model tokens consumed or generated, and
   retrieval, verifier and model time separately. Report avoided model calls
   and token savings against the same task distribution and quality target.
   Repository LOC and weight size cannot supply a bypass percentage.
5. Add knowledge retrieval when supplied evidence closes a measured gap and
   live retrieval can reproduce that gain. If even oracle spans fail, teach
   reading and evidence use first. Begin code transfer after novel instructions,
   compositional constraints and verifier feedback work reliably. Keep the
   language-only checkpoint frozen as a control.

## Education reporting

Report a skill profile first. Label material by a published curriculum and
grade band, then report the score on that material with its uncertainty.
For example, a score on primary-school passages describes performance on
those passages. It does not establish a child's age, IQ or general intelligence.

Use independently normed and licensed tasks in each language before making
human comparisons. Match permitted assistance, time, item exposure, response
format and scoring. Blind human raters to model identity, report agreement,
and assess floor, ceiling and item bias. Give percentile intervals against
a named reference population only where comparability is demonstrated.
Otherwise publish task results and mark human equivalence unestablished.
No current Unicode or alignment result assigns a defensible human age.

## Kernel and driver handoff

Replay identical workloads after fusion. Record scalar and optimized outputs,
first mismatch, cold and warm latency percentiles, throughput, cache misses
when available, peak working set and fallback reason by host. Keep exact
Unicode, mask and query contracts bit-identical. Report numerical tolerance
and ranking changes separately for floating-point heads. Dispatch only on
validated capabilities and shapes. Use this evidence to choose memory
layout, scheduling, batching and feature probes for later drivers. Reopen
the language comparison after any change that affects model outputs.

## Semantic grounding before fusion

Keep the six original arms frozen. Compare new decisions with the paired
D observations and report the exact Unicode path independently. A script
profile supports names in a controlled relation without certifying reading
in the languages written with that script.

* The optional [reader](../database/tools/slm/semantic_reader.py) learns
  separate role, evidence (including null) and contradiction attention.
  A domain adapter supplies literal slots and lexical features. Measure
  head ablations and disclose this extra structure in every comparison.
* Contrast reversed participants, negated questions, absent subjects and
  incompatible assertions. Compare balanced rehearsal with a blocked
  presentation of the same training examples. Measure the worst later
  loss from each course endpoint on the same held families.
* The [release policy](../database/tools/slm/grounding.py) applies only
  to an explicitly single-valued relation. Require a complete parsed
  assertion, the original captured byte span, matching subject and
  relation, and a fresh protected lookup. The verifier can only veto.
  Missing or conflicting support must never license a negative answer.
* Require the original course thresholds for every seed, plus at least
  85% recall separately on affirmative and negative answers and a tested
  null class for reading. Check raw proposals as well as verified output.
  Keep results on previously measured families separate from first-use
  challenges. Report evidence retention separately from weight retention.

The companion Modular AI study lives under
`BCIR Model Training/Unicode Language Processing/bcir-semantic-grounding`.
Only public lessons, commitments, checkpoints and aggregates belong there.
No trained reader, lesson files or held questions are required for BCIR.

## Semantic generalization and database execution

The [batch verifier](../database/tools/slm/evidence_batch.py) accepts
questions about a single-valued fact at a specified time. A domain parser
must derive the answer from the complete validated passage. An unresolved
argument, absent value or tied correction requires abstention. Keep date
and relation in the key. Test extraction with and without supplied slots,
on previously unseen families, including separately authored prose.
Report coverage, raw and verified decisions, unsupported answers and the
worst loss on the frozen panels separately for each seed. Reusing the
same prose under different script identifiers adds no new authors.

The trusted service shares a search by exact normalized pair. Compare
four physical plans on identical questions, catalogs and checkpoints.

* Scalar rechecks each supported question with a fresh search.
* Grouped rechecks the shared assertion once per key.
* Replay retains the original DER lookup envelope for a second live
  execution after inference. It still checks authorization and ranking.
* Indexed additionally reduces all admitted rows to a per-key conflict
  test. It never caches the authority or the result beyond the batch.

[Witness projection](../database/tools/db/witness.py) implements a
restricted application of [Gatterbauer, arXiv 2612.50641v1](https://arxiv.org/abs/2612.50641v1),
sections 2.2 and 3.4–3.6. Equation 7 multiplies counts for conjunction,
tests absence for negation and squashes logical OR. Equation 11 sums
over occurrences. Theorem 4 permits a semijoin for existence. Counts
require the sum of posting length products. A conflict guard needs
both a positive match and the absence of any different admitted value,
even beyond the ranked prefix. Preserve multiplicity, ordering, evidence
identity and revision wherever observable. Never use a presence bit to
price a materialized join, count rows, vote or select a citation.

The admissible plans use K_BCIR's typed equijoin and cost vector.
Operation estimates are uncalibrated. Record setup, warm latency,
throughput, plan disagreement and working set before attempting a native
lowering. The companion study is in Modular AI under
`BCIR Model Training/Unicode Language Processing/bcir-semantic-generalization`.

## Intel Phase 1

Keep the pre-fusion manifests and checkpoints frozen. The
[opt-in driver](../database/tools/intel_driver/README.md) compares allowed
two-worker placements and supports exact tiled Q15 execution. Use the
same 24 profiles, late source invalidations, scores and canonical lookup
proofs when comparing the execution plans. Measure full training separately
on the original L1 shards. Require repeated placements and check serialized
weight identity before considering any default change. Do not promote
a quantized shortlist or an approximate activation based on a microbenchmark.

## Intel Phase 2

The [Intel driver profile](../database/tools/intel_driver/phase2/README.md)
collects the earlier Haswell kernels, HAM measurements, native hybrid
pilot and size and memory controls. Compare scoped DER execution against
the same frozen service on every profile. Validate measured projection
choices on the full trainer. Report the matched 240-step WG11 pair
separately from the B0 projection and activation trial. Keep the 960
known temporal repairs separate from transfer to unseen constructions
and dated public letters. Any production promotion requires repeated
end-to-end wins on the intended CPU and the original numerical contract.

## Intel Phase 3

Use the [training and layout profile](../database/tools/intel_driver/phase3/README.md)
to separate two experiments. Stable accumulation for a shared embedding
changes the learned state and needs fresh matched runs. A new schedule
for the same projection must preserve the original FP32 order, gradients,
clipping and checkpoint. Compare each against its own Phase 2 control.
Measure setup and per-use costs for StreamPack, layouts and checked
evidence. Run all 24 profiles and record any missing script coverage of
external reading tests explicitly. Publish separate Intel compiler,
oneMKL, oneDNN and OpenVINO comparisons in the warehouse.

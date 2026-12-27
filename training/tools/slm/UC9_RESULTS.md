# UC-9 Greek, frozen transfer and offline passage retrieval

**Next slice — UC-9 Cyrillic.** Keep the two generations below and
their reader fixed. Run the same questions plus Cyrillic and mixed-script
controls. Four-layer GQA remains the separate recall baseline.

## Admission and cost

The [Greek profile](../../UNICODE_LANGREF.md#14-uc-9-greek) adds all
eligible characters in Greek and Coptic, Greek Extended, Ancient Greek
Numbers and Ancient Greek Musical Notation. Script and block are
independent. Of the new characters, 499 are Grek, 14 Copt and four Zyyy.
U+2126 accounts for the existing Grek entry in the control. Eighteen more
Grek characters in Phonetic Extensions (15), Phonetic Extensions
Supplement (1), Latin Extended-E (1) and Ancient Symbols (1) await
those blocks. The full-script denominator is 518.

| Measure | UC-8b Latin | UC-9 Greek |
|---|---:|---:|
| Generation | `g-10d1b427d12456d1` | `g-9a20845889b9087c` |
| Assigned rows | 2,285 | 2,802 |
| Primary Grek | 1 | 500 |
| Blocks / parts | 16 / 21 | 20 / 27 |
| All data bytes | 3,019,567 | 3,726,205 |
| Canonical JSONL bytes | 2,129,879 | 2,629,093 |
| Catalog manifest bytes | 65,080 | 75,052 |
| Joint statistics bytes | 42,584 | 47,046 |
| Observed / possible joint cells | 2,390 / 5,980 | 2,623 / 6,809 |
| Locator bytes | 31,990 | 39,228 |
| DER bytes | 287,673 | 361,031 |
| Mean selected Grek row bytes | 954 | 966.076 |
| Median warm reopen, ms | 16.66 | 18.63 |
| Scalar vocabulary including reserved and intermediate IDs | 2,444 | 2,971 |

Joint sizes use canonical JSON for the 171 pairs of 19 indexed columns.
Possible cells sum the products of observed marginal cardinalities.
The gate checks every joint count against a scan and verifies all
postings, numeric orders, block ordinals, case joins and DER rows.
Selected bytes describe the JSONL payload including LF, excluding
sidecars and filesystem read amplification. Three warm opens use
the exact-byte DER cache. These are indicative measurements on one
virtual host. The catalog has 20 of 65,536 possible file slots and
2,802 of 4,294,967,295 possible row positions. DER has room for 1,294 more rows
and 687,545 more bytes. Recheck both before expanding the next script.

The retained rows reconstruct the exact original Latin SHA-256 after
filtering by block. The [Greek gate](../unicode/greek_checks.py) also
checks the new repertoire against DerivedAge and the host's supported
Unicode version, the three collation levels, final sigma, decomposed
byte origins, segmentation at every byte split and an Alpha/A
confusable. It rejects cross-generation artifacts and checks SLM-6
verdicts independently of proposal scores. The C/C++ build reads all
2,802 records and exercises all field tags, canonical DER and BER,
normalization, collation, IDNA, security, break vectors and BPE parity.

## Frozen reader and transfer

The [experiment](greek_transfer.py) verifies the original
[archive](https://github.com/Mecca-Research/Modular-AI/tree/c5d76c625b35af807b3374243eca4f50e6a25215/BCIR%20Model%20Training/bcir-offline-rag-slm67)
and its 12 captures against their independent pins. It loads that
4→16→2 reader once, with no training. The model SHA-256 is
`2b8dc07f8862ebecd49e4c231fc14b7b9efe5b4f1c4a6431d4f20cb11a11c51f`.
For each generation, both scripts use 16 questions, two versions,
four ranked arms and eight controls. A switch needs both the old and
the new value. The raw model and the independent verified selector
have identical switch counts in these arms.

| Retrieval | Latin switches, both generations | Greek switches, both generations | Greek median ms, UC-8b | Greek median ms, UC-9 |
|---|---:|---:|---:|---:|
| Lexical | 16/16 | 14/16 | 37.67 | 36.03 |
| Character bigrams | 16/16 | 16/16 | 38.84 | 38.53 |
| Structured | 16/16 | 16/16 | 40.45 | 37.73 |
| Structured plus bigrams | 16/16 | 16/16 | 42.15 | 41.89 |

All 768 case results and 160 denials per generation agree with the
archive, including ranks, scores, reader choices, byte spans and source
revisions. Timings are remeasured. All 928 lookup-envelope hashes
reproduce on UC-8b and change on UC-9 as required by the new snapshot
identity. Neither run released an answer or citation under denial.

The nine missing Greek question scalars now all have rows. Scalar
encoding covers 16/16 Greek questions, up from 0/16. Latin stays
16/16. The word and grapheme boundary digests do not move. The
reader sees case-folded field similarities, so increased record
coverage alone cannot address the two lexical hash collisions.
Structured retrieval remains the simpler choice for explicit keys.

The separate SLM-5 probe rebuilds the category space in ID order,
rejects the stale head and rebinds the same Q8 tensor. Its Q15 query
stays `[-5525, -22283, 17325, 15700]`. Global and Grek-only top ten
agree with exhaustive squared-distance rankings. The filtered result
grows from one available row to ten of 500. The SLM-7 adapter rebuilds
its categorical indices, primary bits and content pin against each
scalar tokenizer. The archives retain these deterministic tensors.
There was no update to learned embeddings or decoder weights.

## Natural passages and clarification

The [passage study](passage_study.py) uses three existing, digest-pinned
BCIR Markdown files about target access, native object emission and
learned embeddings. Their paths and byte anchors are in the runner.
The file, download and saved-link slots are local simulations. All
223 passages use [the same registry and authorization checks](../unicode/LOOKUP.md#offline-passages).
The hybrid here sums lexical and character-bigram distances. The
structured experiment above instead uses separate fields.

| Provider | Intended passage first | Within three | MRR at three | Correct excerpt | Wrong excerpt |
|---|---:|---:|---:|---:|---:|
| Lexical | 8/12 | 11/12 | 0.778 | 9/12 | 0 |
| Character bigrams | 8/12 | 11/12 | 0.792 | 9/12 | 0 |
| Hybrid | 9/12 | 12/12 | 0.847 | 9/12 | 0 |

A correct release requires the named source and a cited byte range
containing the independently chosen anchor. The service never sees
the anchors. At k=16 the same three paraphrases still caused
abstention. The calibration question used different words from the
source. The other two asked about an available teacher and the effect
of tripling the training budget. The all-term check withheld those
excerpts even with the right evidence present. Evaluate improved
paraphrase support with independent question writers and hard negatives
before relaxing this rule. These 12 development questions are too
few to establish a general ranking advantage.

At k=1, all three methods flagged both ambiguous questions on the
technical documents. Each returned the right passage for all three
clarifying qualifiers and abstained on the unsupported qualifier.
For example, “decision gate” alone matched two documents. Adding
“native object emission” selected the intended heading.

On two revisions of bilingual notices each provider returned all 22
target excerpts, flagged all six ambiguous requests and withheld all
ten unsupported requests. Four changed answers followed their new
revisions. All 95 separate ungranted, stale or revoked probes returned
no passage or citation. Quoted names distinguish reversed words. An
explicit qualifier resolves a repeated entity across sources. The
gate also revokes just one alternative and refuses stale replay.
This measures extractive search. The reader makes no inference about
the truth of a sentence or the intent of a source.

## Reproduction

Use the BCIR repository root and a sibling Modular-AI checkout containing
the pinned archive. Use fresh output directories. The hosted CPU
dependencies are required for the feature and reader replay only.

```sh
export PYTHONPATH=.:training/tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
A="../Modular-AI/BCIR Model Training/bcir-offline-rag-slm67"
python3 training/tools/slm/greek_transfer.py "$A" /tmp/uc9-transfer
python3 training/tools/slm/passage_study.py /tmp/uc9-passages
python3 training/tools/unicode/verify_unicode.py --group greek
python3 training/tools/unicode/verify_unicode.py --group documents
python3 training/tools/verify_database.py --require-native
```

Run on Debian 13, Linux 6.18.64 x86-64, AMD EPYC 9V74 family 25,
model 17, stepping 1. The guest exposed CPUs 0–8 and 10,206,448 KiB
RAM. Python 3.12.16, PyTorch 2.8.0+cpu, safetensors 0.8.0 and NumPy
2.3.5 used one thread. Peak process RSS for paired transfer was
425,824 KiB. The Modular-AI evidence directory is
`BCIR Model Training/bcir-uc9-greek-transfer`.

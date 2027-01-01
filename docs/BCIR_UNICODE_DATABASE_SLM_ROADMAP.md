# BCIR Unicode, database and small language model build order

**Decision record · 2026-12-15.** Start with a real read-only Unicode
query. Keep [PR #838](https://github.com/Mecca-Research/Binary-Correspondence-Intermediate-Representation/pull/838) on the interface track. Its
work can proceed independently of the offline Unicode slices in
[PR #846](https://github.com/Mecca-Research/Binary-Correspondence-Intermediate-Representation/pull/846).
Finish the Latin character database before the model's inputs and lookup.
The first model decision is a controlled comparison, not a promotion.

[Master §3.1](BCIR_MASTER_ROADMAP.md) sets priority. This document connects
the acceptance gates; the implementation details stay with
[Unicode §10](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/UNICODE_ROADMAP.md),
[the database](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/DATABASE_ROADMAP.md),
[SLM sections 6–7](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/SLM_ROADMAP.md) and
[AI System §6](BCIR_AI_SYSTEM_ROADMAP.md). For implemented behavior use
[the training reference](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/TRAINING_LANGREF.md) and
[the Unicode reference](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/UNICODE_LANGREF.md).

## 1. What happened to the original documents

All three are tracked directly under `training/` on
[main at #845](https://github.com/Mecca-Research/Binary-Correspondence-Intermediate-Representation/tree/1d579eb52679bd564de58e2d1069f213ae4e3906/training).
The supplied files match the Git objects in [the older tree](https://github.com/Mecca-Research/Binary-Correspondence-Intermediate-Representation/tree/044fc9134a9763465eb35fbd5bb90c1d19a69577/training)
byte for byte. The prefixes below identify the uploaded **blobs**, not
the revisions after the edits in this PR.

| Original name | Blob | What survives and what changes here |
|---|---|---|
| [UNICODE_ROADMAP.md](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/UNICODE_ROADMAP.md) | `f8940fa1` | Keep Latin-first, Han-later and the conformance suites. Separate block membership from assignment, profile publication from Unicode release. |
| [DATABASE_ROADMAP.md](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/DATABASE_ROADMAP.md) | `d38da17f` | Keep the measured S1–S19/P1–P4 work. Bind the new table, then qualify selective reads and replay with the same answers. |
| [SLM_ROADMAP.md](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/SLM_ROADMAP.md) | `5e333144` | Keep the lookup mathematics and staged mechanisms. Refresh the trainer, controls, evaluation and scale decisions. |

[The November system design](https://github.com/Mecca-Research/Binary-Correspondence-Intermediate-Representation/commit/dd927e52f09c2857fb7f058b49b274c6c201e74f)
added an integration layer and references to it; it did not replace the
files. [The subsequent sequencing change](https://github.com/Mecca-Research/Binary-Correspondence-Intermediate-Representation/commit/c8338abaaa7f8b8e72687063d1de7f4c495991aa)
placed interface work first. Continue from the current files; restoring the
old copies would lose those changes.

## 2. Interface boundary

Read [Universal Interface](BCIR_UNIVERSAL_INTERFACE_ROADMAP.md) and
[the phase plan](BCIR_INTERFACE_PHASE_ROADMAP.md) with the frozen
[#838 blueprint](https://github.com/Mecca-Research/Binary-Correspondence-Intermediate-Representation/blob/7f04c6e28bc736d0a978c5233edeb750cbb32764/docs/BCIR_UNIVERSAL_INTERFACE_ROADMAP.md)
and [branch status](https://github.com/Mecca-Research/Binary-Correspondence-Intermediate-Representation/blob/7f04c6e28bc736d0a978c5233edeb750cbb32764/docs/BCIR_INTERFACE_PHASE_ROADMAP.md).
At `7f04c6e2` the open branch reports IF-1–7 including generated-value
differentials and the C backend, IF-12 ABNF, IF-14 bounded XDR, IF-15
CBOR/CDDL and IF-18 MessagePack/SDXF. This is **branch evidence**, not a
claim that all schemas, peer providers, benchmarks or the registry have
shipped on main. Recheck the merged support matrix before using a provider.
The comparison/JSON and registry work stays with IF-8–11. UC-1a imports
none of those branch-only modules.

The [later #838 checkpoint](https://github.com/Mecca-Research/Binary-Correspondence-Intermediate-Representation/blob/2cfe3f6f23f187298b8516385401cccd5b374bca/docs/BCIR_INTERFACE_PHASE_ROADMAP.md)
also records IF-10a. Recheck IF-11 before binding a BCIR-JSON provider
and IF-24/25 before enabling hosted web ingestion. Local canonical JSON
is an audit format for registry events. It makes no codec performance
claim.

Use the proposed [BENCH-1–4 program](BCIR_LANGUAGE_AND_SYSTEMS_ROADMAP.md)
from [#842](https://github.com/Mecca-Research/Binary-Correspondence-Intermediate-Representation/pull/842)
for cross-format comparisons once its harness is available. Until then keep
the query and workload fixtures reusable and report local measurements only.

| Interface requirement | Apply it here | Reject or measure |
|---|---|---|
| Separate service behavior, wire compatibility, native ABI and transport (§2) | One lookup meaning; canonical JSONL for inspection, DER for the future typed record; internal layouts and IPC selected independently. | A host struct or local pointer is not a portable record. Never claim IPC parity from an in-process call. |
| Three identities (§3.2) | Hash raw source or wire bytes with profile; bind typed values to schema, version and interpretation; bind the compiled plan to provider, target, mapping and generation. | Vary each independently. Same meaning need not imply same input bytes. A source digest is not a plan ID. |
| Mapping (§11.8 on #838) | Record direction and outcome: exact, semantic, opaque or refused. Preserve original bytes when required. | Never silently collapse absent, null, default or an unknown alternative. A BER input canonicalized to DER may change bytes. |
| Shared plans and selective access (§11.2–5) | L0–1 bounded readers and schemas; L2 JSONL and L3 binary projections; L4 service boundary; L5 validated execution views; L6 immutable storage; L7 predicate and projection. | Compare streaming, indexed and full reads at equal validation and consumption. Invalid skipped fields, lifetime and stale mappings need explicit tests. |
| Lifecycle (§11.6–7) | Apply legality first, then the existing 12-axis cost model. Include build/write, reads × reuse, storage and transfer. | Separate measured time from modeled price. Show cold/warm costs, copies, live bytes and the point at which reuse pays. A win for one workload is local. |

UC-4 supplies one IR-side normalization implementation and UC-6b the IDNA
and Punycode path. Protocol owners keep their refusals until corresponding
profile tests pass: IF-20 name preparation needs more than NFC; IF-20/24/25
domain handling needs the IDNA profile. IF-17 XML name ranges come from XML;
IF-12/22 UTF-8 validation does not imply normalization. No IR code imports
`training/`. When a wheel needs tables it carries verified generated data.

## 3. Delivery sequence

One reviewable change per row or named substep. Suffixes split a parent
milestone, never create a competing numbering system. Sequence top to bottom
unless a prerequisite is explicitly independent. A parent closes only when all
of its gates pass. Each step in #846 is a separate commit. Update this table
and the PR verification record together; stop at the next marked step.

**UC-1a through UC-8b landed in #846.** The [C and C++ port](research/BCIR_UNICODE_NATIVE_UC8.md)
landed in #850 with the same pins. SLM-1 can test the architecture
recipes independently of the next database and repertoire changes.
The [Latin generation](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/UNICODE_LANGREF.md#6-profile-bound-generations)
is `g-10d1b427d12456d1` (`latin-v5`). Eleven manifests bind the 41-column
catalog to the UCD, normalization, collation, security and IDNA inputs.
`latin-v1` (`g-ed4dcc5d97f5f791`), `latin-v2` (`g-19e012f4af1037be`)
`latin-v3` (`g-5ebc6830e8de871c`) and `latin-v4` (`g-79ef3ca326b15891`)
replay all 2,285 rows with their original columns and digests.
[UC-4](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/UNICODE_LANGREF.md#7-normalization-and-folding) adds a separate
normalization profile and one shared engine. All 20,034 rows, 4,379,912
other scalar identities and 1,524,756 comparisons on the common repertoire
pass.
[UC-5](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/UNICODE_LANGREF.md#8-default-collation) checks 437,928 adjacent
pairs in both SHORT suites and all 1,265 primary groups in the catalog.
[UC-6a](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/UNICODE_LANGREF.md#9-confusables-and-identifiers) checks
all 6,565 raw mappings, 77 intentional pairs, six restriction levels and
negative identifiers. Its 2,004 logical classes are lookup candidates.
[UC-6b](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/UNICODE_LANGREF.md#10-idna-and-punycode) checks 6,391
nontransitional IDNA vectors including two scalar refusals and 19 RFC 3492
examples. Status postings narrow candidates; only the string engine can
validate a complete domain.
[UC-7](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/UNICODE_LANGREF.md#11-packaged-training-tables) binds
corpus and BPE v2 to that same generation. The installed wheel must reproduce
the fixture corpus and tokenizer digests. Lexical revision 2 consumes the
same tables. Rebuild revision 1 sets before querying.
[UC-8a](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/UNICODE_LANGREF.md#12-der-character-records) adds the DER
receipt and preserves the catalog. Regenerate training artifacts for v5.
[UC-8b](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/UNICODE_LANGREF.md#13-grapheme-and-word-boundaries) supplies
default boundaries in scalar and UTF-8 byte coordinates. Its separate
table covers all scalar values. The character record set still covers
the Latin stage. For SLM-1, bind the generation, DER and segmentation
receipts before joining record features to normalized token spans.
The raw and normalized offsets need independent witnesses.

| Slice | Input → result | Test that decides the next step |
|---|---|---|
| UC-1a · implemented | Pinned Blocks.txt + notice → immutable range catalog | Rebuild identical rows and catalog. Check closed endpoints, gaps, plane filters, stale bytes and wrong schemas. Require unchanged chunk publication and plans. |
| UC-1b · implemented | [UnicodeData and DerivedAge pins](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/formats/unicode/ucd/characters/17.0.0/PINS.json) → verified character source bytes | Verify exact offline reconstruction, 15 fields per source row, disjoint age intervals and explicit key coverage. Refuse partial, stale and unpinned inputs. |
| UC-2a · implemented | UC-1b → 299,382 ordered source points from 40,535 singletons and 20 First/Last pairs | Reject mismatches, overlap and interior age gaps. Compare every key and age to DerivedAge minus 66 noncharacters; verify the field digest. |
| UC-2b.1 · implemented | [Alias pins](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/formats/unicode/ucd/aliases/17.0.0/PINS.json) → 145 properties, 1,194 scoped values, 481 typed names for 388 points | Round-trip all spellings and ordered name lists. Refuse malformed rows and collisions within a namespace. Check against character and block inputs. |
| UC-2b.2 · implemented | [Script pins](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/formats/unicode/ucd/scripts/17.0.0/PINS.json) → 159,866 explicit Script assignments and 669 Script_Extensions overrides | Verify coverage against UnicodeData and replay the entire code space. Reject overlaps, duplicate members and inconsistent overrides. |
| UC-2b.3 · implemented | [Core pins](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/formats/unicode/ucd/core/17.0.0/PINS.json) → 19 binary flags and 3,148 explicit InCB values | Verify whole-file reconstruction, independent property ranges, distinct defaults and full lookup replay, including 3,769 reserved positions flagged DI. |
| UC-2b.4 · implemented | [PropList pins](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/formats/unicode/ucd/proplist/17.0.0/PINS.json) → [38 binary flags](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/UNICODE_LANGREF.md#16-proplist) on 122,697 points | Replay every lookup, distinguish White_Space and Pattern_White_Space, verify overlapping memberships, false defaults and 3,914 flagged positions outside UnicodeData. |
| UC-2b.5 · implemented | [Case pins](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/formats/unicode/ucd/case/17.0.0/PINS.json) → 1,618 folding and 119 special casing rows | Replay every status, sequence and condition. Verify all 3,049 referenced characters and 158 one-point unconditional mappings against the base stream. Distinguish deletion from absence. |
| UC-2b · implemented | Seven pinned profiles → 2,285 immutable Latin-stage records from 2,304 positions | Exact keys, blocks and ages against DerivedAge. Replay all fields and defaults. Require the exact host overlap (2,284 before UCD 17; 2,285 at 17) and explained differences. |
| UC-3a · implemented | 2,285 joined records → [character table](../database/schema/unicode-character-v1.json) and numeric catalog | Reconcile both schemas. Reject malformed rows and misordered partitions. Compare all rows, postings, projections and groups against scans. Preserve chunk publication and all 29 plans. |
| UC-3b · implemented | Catalog → immutable profile-bound generation | Pin-only change, recoverable interrupted switch, reader spanning a publish, parent replay, stale and partial set refusal. Preserve chunk IDs. |
| UC-4 · implemented | Character and case tables + normalization data → one UAX #15 engine | All four forms, quick vs full, exclusions, combining order, Hangul, default full folding and NFKC_Casefold. No host fallback. |
| UC-5 · implemented | UC-4 + DUCET → collation keys | Both SHORT suites; contractions, levels, catalog order and an implicit-weight witness. Full Han ordering deferred to UC-10. |
| UC-6a · implemented | UC-4 → confusables and identifier checks | Verify raw classes, both normalized keys per pair, scalar minima, identifier policy and v1/v2 replay. |
| UC-6b · implemented | UC-4 + IDNA profile → UTS #46 and Punycode | IdnaTestV2, invalid labels and overflow cases. Protocol consumers qualify independently. |
| UC-7 · implemented | Engines → versioned corpus and tokenizer policy | Same output across Python versions and installed wheel. Mixed pins refuse; old v1 artifacts remain identifiable. |
| UC-8a · implemented | Character schema → DER records | Cross-read JSONL and DER, accepted BER → canonical DER, truncation/bounds and generator parity. |
| UC-8b · implemented | Break data → segmentation | GraphemeBreakTest and WordBreakTest; exercise split inputs and end-of-stream. |
| [UC-1 through UC-8b native execution](research/BCIR_UNICODE_NATIVE_UC8.md) | Verified profiles → C11 tables and kernels, C++23 compiler and byte-pair fit | Compare full results, registry invalidation, both encoders, manifests and batches. Keep the Python control. |
| **[SLM-1 · independent B1 study](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/tools/slm/README.md)** | UC-7/8 → scalar-aligned byte_bpe.v2 and feature spans | Replay IDs, special layout, strict UTF-8, raw and normalized offsets. Reject v1 masquerading as v2. Freeze control shards before training. |
| Data foundation extension | Distributed sources → one offline registry | Prove provenance, policy intersection, revocation, current catalog scope and historical replay. |
| SLM-2 | Admitted generation → legal, priced request | Trip binding, space, generation, bounds, fanout and engine rules individually; a cheap illegal plan never wins. |
| SLM-3 | SLM-2 → exact two-space search | Compare ranked IDs, distances and ties to exhaustive reference at 65,535/65,536/65,537 rows with synthetic sets. Keep cascade and sum objectives distinct. |
| SLM-4 | Lookup → DER envelope | Replay against fixed inputs and reject altered pins. |
| SLM-5 | Frozen hidden state → query projection | Check projection digest, alignment and exact reference. |
| SLM-6 | Engine callbacks → bounded search | A higher-scoring invalid candidate loses; exhausted budget and no valid candidate return explicit outcomes. |
| SLM-7 | SLM-1/5/6 → router and pre-alignment ledger stage | Features off/true/shuffled, routing off/on; require causal inputs and reproducible resume. Optional 7b compares grapheme patches. |

For every row: first demonstrate a failing fixture, then run its verifier and
fault sweep, reconcile the normative reference, record the input and output
digests, and name any unavailable host. Keep the last passing publication for
rollback. A missing corpus, zero cases or skipped required engine blocks the
corresponding claim. The [Unicode verification commands](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/UNICODE_LANGREF.md)
run offline; no crawler, model weights or new service is needed.

### Database delivery tracker

This table sets the order across roadmaps as of 2026-12-27. SLM-1 runs
independently on the frozen Latin generation. SLM-6 and SLM-7 keep their
own dependencies. After each build, record the closing evidence in its row,
move the single **next** marker forward and name that slice in the PR.
Split a multi-build row into named substeps before starting it, including
each script chosen for UC-9. Preserve the completed rows.
Run `python3 training/tools/verify_database.py --sources-only` to check
the handoff. The full gate also checks admission on the real chunk catalog.

| Slice | State | Evidence or exit test |
|---|---|---|
| Data foundation extension | complete | [Registry contract](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/TRAINING_LANGREF.md#source-registry) verified against a real catalog. The [fault sweep](https://github.com/Mecca-Research/Modular-AI/blob/main/ci/faults/database-sources.json) caught all 16 injected defects. The canonical fixture generation starts with `74f74a7005ddb690`. |
| SLM-2 | complete | [LookupRequest](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/tools/unicode/LOOKUP.md) rechecks source eligibility through delivery. Six isolated rules, 168 pinned choices and 14 injected defects cover legality and pricing. |
| SLM-3 | complete | [Exact Q15 merge, cascade and sum](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/tools/unicode/LOOKUP.md#exact-shard-fusion) agree with exhaustive rankings in 2,688 small cases and 68 boundary cases. Nine injected defects caught. |
| SLM-4 | complete | [LookupEnvelope](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/tools/unicode/LOOKUP.md#replay) binds inputs, every verdict, prices, scans and ranked answers. Replay normalizes BER and rejects substitution and revocation across two roots. |
| SLM-5 | complete | [Frozen projection](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/tools/unicode/LOOKUP.md#projection) checks the policy and head pins, scalar Q15 agreement, reference ranking, native builds and placement. [Paired measurements](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/tools/slm/SLM45_RESULTS.md) inform the next trial. |
| Initial offline RAG | complete | [Capture and replay](../database/tools/unicode/offline_rag.py) checks exact byte citations, current authority, conflicts and abstention across three source kinds. |
| Retrieval quality and transfer | complete | [Frozen UC-8b trial](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/tools/slm/SLM67_RESULTS.md) compares four retrieval methods and eight controls. Structured and hybrid switched 16/16 per script. No releases on 160 denied probes. |
| SLM-6 | complete | [Verified search](../database/tools/unicode/verified_search.py) tests collation, identifier and domain policies with reversed scores and bounded work. |
| SLM-7 | complete | [Paired pre-alignment](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/tools/slm/SLM67_RESULTS.md) uses disjoint scalar splits, pinned labels and 18 exact resumes. Keep the direct true-feature control. |
| UC-9 Greek | complete | [Four additional blocks](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/UNICODE_LANGREF.md#14-uc-9-greek), 2,802 rows in a separately pinned generation, unchanged Latin rows and native parity. |
| Repeat transfer | complete | [Paired replay](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/tools/slm/UC9_RESULTS.md) over 768 cases and 160 denials per generation. All 16 Greek queries now have scalar features. |
| Natural documents and ambiguity | complete | [Cited passages](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/tools/unicode/LOOKUP.md#offline-passages) on unmodified technical documents and bilingual notices. Check alternatives below top-k and fresh authority on clarification. |
| UC-9 Cyrillic | complete | [Six additional blocks and paired replay](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/tools/slm/UC9_CYRILLIC.md) with both prior row pins, 3,308 DER records, script joins, native parity and mixed-script controls. |
| UC-9 Armenian | complete | [Armenian](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/UNICODE_LANGREF.md#142-uc-9-armenian) adds 91 records and checks ligature policies, native punctuation, transfer and older row pins. |
| UC-9 Georgian | complete | [Georgian](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/UNICODE_LANGREF.md#143-uc-9-georgian) adds 174 records and checks both case systems, common punctuation and cross-script lookalikes. |
| UC-9 Hebrew | complete | [Hebrew](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/UNICODE_LANGREF.md#144-uc-9-hebrew) adds 88 records, both bidi suites, mirroring, logical source spans and display comparisons. |
| UC-9 Arabic | complete | [Arabic](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/UNICODE_LANGREF.md#145-uc-9-arabic) adds 1,404 records, two bounded DER tables, contextual joining, native replay and a [seven-profile comparison](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/tools/slm/UC9_HEBREW_ARABIC.md). |
| UC-9 Syriac | complete | [Two blocks](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/UNICODE_LANGREF.md#146-uc-9-syriac) add 88 rows. [Replay and SLM-7 measurements](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/tools/slm/UC9_SYRIAC.md) cover the eight profiles, logical citations, Alaph, Dalath Rish and separate table fits. |
| UC-9 Thaana | complete | [50 assigned characters](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/UNICODE_LANGREF.md#147-uc-9-thaana) bring the catalog to 5,203. [Nine profiles and SLM-7 fits](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/tools/slm/UC9_THAANA.md) cover vowel signs, sukun, logical source ranges and held-out pairs. |
| UC-9 NKo | complete | [62 assigned characters](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/UNICODE_LANGREF.md#148-uc-9-nko) bring the catalog to 5,265. [Ten profiles and nine fits](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/tools/slm/UC9_NKO.md) cover RTL digit order, joining, tone marks and literal citations. |
| UC-9 Devanagari | complete | [170 assigned characters](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/UNICODE_LANGREF.md#149-uc-9-devanagari) bring the catalog to 5,435. [Eleven profiles and nine fits](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/tools/slm/UC9_DEVANAGARI.md) cover canonical exclusions, virama conjuncts and byte citations. |
| UC-9 Bengali | complete | [96 assigned characters](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/UNICODE_LANGREF.md#1410-uc-9-bengali) bring the catalog to 5,531. [Twelve profiles and nine fits](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/tools/slm/UC9_BENGALI.md) cover two-part vowels, nukta, conjuncts and citations. |
| UC-9 Gurmukhi | complete | [80 assigned characters](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/UNICODE_LANGREF.md#1411-uc-9-gurmukhi) bring the catalog to 5,611. [Thirteen profiles and nine fits](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/tools/slm/UC9_GURMUKHI.md) cover nukta, addak, virama and citations. |
| UC-9 Gujarati | complete | [91 assigned characters](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/UNICODE_LANGREF.md#1412-uc-9-gujarati) bring the catalog to 5,702. [Fourteen profiles and nine fits](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/tools/slm/UC9_GUJARATI.md) cover mark order, 1,225 conjuncts and citations. |
| UC-9 Odia | complete | [91 assigned characters](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/UNICODE_LANGREF.md#1413-uc-9-odia) bring the catalog to 5,793. [Fifteen profiles and nine fits](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/tools/slm/UC9_ODIA.md) cover two-part vowels, nukta exclusions, fractions, 1,444 conjuncts and citations. |
| UC-9 Tamil | complete | [72 assigned characters](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/UNICODE_LANGREF.md#1414-uc-9-tamil) bring the catalog to 5,865. [Sixteen profiles and nine fits](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/tools/slm/UC9_TAMIL.md) cover four vowel compositions, pulli, numeric signs, combined mark sampling and cited answers. |
| UC-9 Telugu | complete | [101 assigned characters](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/UNICODE_LANGREF.md#1415-uc-9-telugu) bring the catalog to 5,966. [Seventeen profiles and nine fits](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/tools/slm/UC9_TELUGU.md) cover AI composition, length marks, 1,521 conjuncts, fraction digits and citations. |
| UC-9 Kannada | complete | [92 assigned characters](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/UNICODE_LANGREF.md#1416-uc-9-kannada) bring the catalog to 6,058. [Eighteen profiles and nine fits](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/tools/slm/UC9_KANNADA.md) cover recursive OO, virama, pooling of spacing and nonspacing marks and citations. |
| UC-9 Malayalam + AIS-1 | complete | [118 characters](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/UNICODE_LANGREF.md#1417-uc-9-malayalam) bring the catalog to 6,176. [Bind the epoch](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/tools/slm/UC9_MALAYALAM.md) in `ExecutionScopeV1.G`. Reject mixed snapshots, retain original DER and recheck access at release. |
| UC-9 Sinhala + AIS-2 | complete | [111 characters](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/UNICODE_LANGREF.md#1418-uc-9-sinhala) bring the catalog to 6,287. [StreamPack parity](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/tools/slm/UC9_SINHALA.md) covers 984 decisions, 6,720 candidates and 2,560 serving lookups over twenty profiles. |
| UC-9 Thai + AIS-3 | complete | [87 records](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/UNICODE_LANGREF.md#1419-uc-9-thai) bring the catalog to 6,374. [Masked Q15 batches and G22 admission](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/tools/slm/UC9_THAI.md) preserve 2,688 solo decisions across 42 serving epochs. |
| UC-9 Lao + AIS-4 | complete | [83 records](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/UNICODE_LANGREF.md#1420-uc-9-lao) bring the catalog to 6,457. [Equi-joins](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/tools/slm/UC9_LAO.md) check 522 typed joins and restrict candidate roles across 44 serving epochs. |
| UC-9 Tibetan + AIS-5 | complete | [211 records](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/UNICODE_LANGREF.md#1421-uc-9-tibetan), [native streaming text](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/tools/slm/UC9_TIBETAN.md), 23 scalar controls and B1 corpus replay. |
| UC-9 Hangul storage | complete | [18,291 records in five bounded tables](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/UNICODE_LANGREF.md#1422-uc-9-hangul-storage). Check all four row boundaries and preserve six single-table and seventeen two-page DER generations byte for byte. |
| UC-9 Hangul | complete | [11,172 modern syllables and 451 Jamo](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/UNICODE_LANGREF.md#1423-uc-9-hangul), [nine fits, retrieval and AIS-1 through AIS-5](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/tools/slm/UC9_HANGUL.md) across 24 profiles. |
| Portable Unicode pass | complete | [Direct scalar IDs and bounded journal reuse](../database/README.md#portable-unicode-execution). [Paired trials on 24 profiles](https://github.com/Mecca-Research/Modular-AI/tree/3db71baf93b8e96e8373fcbc2d54fa53f4de2e78/BCIR%20Model%20Training/Unicode%20Language%20Processing/bcir-portable-unicode) matched ranked-byte encoding and fresh replay, with 5,828 correct releases, 188 abstentions and no wrong releases per traversal. |
| Language-only evaluation | complete | [Six-arm baseline](BCIR_LANGUAGE_EVALUATION_ROADMAP.md) with a separate script panel for each of the 24 generations and controlled English, Hindi and Korean lessons. Completion records measurement only. Course advancement requires the held-out gates. |
| Semantic grounding | complete | [Typed attention and verified evidence](BCIR_LANGUAGE_EVALUATION_ROADMAP.md#semantic-grounding-before-fusion) with contrastive lessons, rehearsal and a separate qualification decision per panel. The exact route stays frozen. |
| Semantic generalization | complete | [Pre-fusion evidence plans](BCIR_LANGUAGE_EVALUATION_ROADMAP.md#semantic-generalization-and-database-execution) with a separate slot-free experiment, revision checks and multiplicity-aware execution. Qualification is measured in Modular AI. |
| System optimization trials | next | Compare kernel, dispatch, fallback and peephole changes against the portable baseline on each supported host before Han. |
| UC-10 | queued | Repeat exact fusion on real Han radical and stroke spaces. Benchmark approximation against exact search before any adoption. |
| UC-11 | queued | Reconcile the full Unicode 17 release and conformance counts. |
| Online synchronization | queued | Qualify the web provider, refresh budgets, offline fallback and reproducible citations across page changes. |
| Organizational federation | queued | Test authenticated identity, policy updates, revocation and deletion across replicas. |
| Opt-in learning | queued | Bind approved revisions to model lineage. Prove withdrawal blocks reuse and demonstrate rollback. |

The [database roadmap](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/DATABASE_ROADMAP.md#one-interface-for-distributed-memory)
defines memory roles and the online boundary. No offline step requires
unmerged #838 code. Qualify BCIR-JSON, provider mappings and live transport
against their own merged interface gates before using them. Hardware
trials follow Hangul and retain the driver roadmap's prerequisites.

## 4. Model selection and the next handoff

After the portable algorithm passes and before fusion, freeze the
[language-only evaluation](BCIR_LANGUAGE_EVALUATION_ROADMAP.md).
Use the kernel measurements to inform future driver design. Once the
Unicode optimization and kernel trials are complete, start the
[Wikipedia knowledge pilot](BCIR_WIKIPEDIA_ROADMAP.md) and the
[LLVM-based coding curriculum](BCIR_CODING_ROADMAP.md) as separate
experiments. These plans preserve the UC-10 and UC-11 gates above.

**System optimization trials.** First capture a reproducible
end-to-end baseline before tuning kernels or changing dispatch. Use the
[five-table Hangul study and its 23 controls](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/tools/slm/UC9_HANGUL.md),
the frozen reader and the original training splits. Rebind each generation,
projection and scalar profile. Compare
rankings including ties, raw proposals, releases, abstentions, exact
source spans, changed revisions and access denials. Check plan and row
parity before pricing any performance change. Use the Malayalam and Sinhala
four-way lexical ties and the district relation errors as regressions.
Require each batch member and cache hit to match its solo execution.
Recompute expected-cost admission from recorded inputs and reject hits
after any change in authority or epoch.
Check indexed equi-join sizes against the sum of matching count products
and the actual nested-loop rows. Refuse incompatible types and generations.
Preserve exact masks for supported roles, even when the reader scores a
distractor highly. Compare fused text against each scalar stage, including
malformed UTF-8, retained source bytes and boundaries across buffer splits.
Count join products before emission. Preserve the result budget, checking
complete matching groups and bounded windows for oversized products.

Separate whole-system measurements from kernel timings.
Record host features, dispatch, compiler, precision, thread count,
cold and warm latency distributions, throughput and peak memory.
Compare scalar, portable vector and feature-gated assembly paths using
identical requests, training seeds and checkpoints. Require exact
outcomes for discrete operations and predeclare numeric tolerances
and held-out accuracy gates for learned operations. Include unsupported
hosts and tails. Keep proposals separate from verified decisions.

Once the relevant #838 interfaces merge and pass their codec gates,
measure writing a validated token representation once and reading
selected fields repeatedly. Compare full decode, indexed field reads
and direct binary layouts under the same schema and validation rules.
Report construction cost, size, copies, allocations, cold and warm
read cost and the reuse count at break-even. Test malformed lengths,
schema changes, canonical round trips, epoch isolation and revocation.
A direct read still needs validated bounds, types and authority. Any
claim about faster serialization or eliminating parsing needs these
measurements.

The [staged follow-up](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/tools/slm/H2_STAGED.md) held out 96 new
characters. Keep four-layer GQA as the recall baseline. No fresh
skeleton or primary-weight mean cleared 80%.

The [H2-A1 and H2-A2 experiments](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/tools/slm/H2_RESULTS.md)
are complete. Four-layer GQA retained 61.76% macro recall. Neither
12-layer baseline reached 50%. The staged H1 transfer arm reached
71.67% on the two-choice homoglyph test. Keep training calibration
independent of the database build. Test synthetic lookup before
expanding to UC-9 scripts and UC-10 Han records.

The [SLM evidence table and experimental design](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/SLM_ROADMAP.md#7-evaluation)
pin the [earlier Xeon runs](https://github.com/Mecca-Research/Modular-AI/tree/6c5218f19ad7989eeffaa4f4cfc5dcaab7c6e842/BCIR%20Model%20Training)
to a revision. Reproduce an unmodified control first. At ~4.8M and ~11.5M
compare H1 for general loss and memory with B1 for technical loss and decode
and B0 for recall. Separate tokenizer, lookup, routing and precision changes.
A ~50M test needs paired seeds, sufficient exposure, a memory budget, exact
resume and predeclared quality/latency criteria. Neither a small BPB difference
nor a successful allocation qualifies a larger model.

Keep UC-8b fixed for independent SLM-1 controls. The tracker keeps
all nineteen UC-9 generations fixed for Thai comparisons. Driver work
and later model experiments keep the master roadmap's prerequisites.

- **UC-9, 10, 11:** one script at a time, then Han with real radical/stroke
  spaces and a measured exact-vs-approximate decision, then full release
  reconciliation. Record counts and test the actual index and memory limits.
- **SLM-8–13:** independently ablate tree masks and recursion, admit a licensed
  lexical graph or stop that branch, then curriculum, held-out evaluation and
  a written promote/stop decision. No automatic stable ABI change.
- **AIS-1–5:** bind the knowledge epoch in `ExecutionScopeV1.G`. Prove
  K_BCIR → GEM+ → StreamPack parity with the database oracle, then batch,
  cache and join parity, and a fused text path with identical output.
- **AIS-6–9:** price service calls against direct execution. Add process
  boundaries only with leases, cancellation, replay and peer-failure tests.
  Use training and inference as hardware-appropriate driver and IPC workloads;
  a simulated run is not silicon evidence. HAM/SYCL integration follows the
  qualified driver and IPC path, not the block or model prototype.

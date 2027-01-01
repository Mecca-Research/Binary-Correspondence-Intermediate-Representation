# BCIR Unicode integration roadmap — an independent Unicode 17.0 database

> **2026-12-19 · UC-1a through UC-8b implemented on #846.**
> The [C/C++ compiler, results and follow-ups](../docs/research/BCIR_UNICODE_NATIVE_UC8.md)
> cover the same profiles in #850. SLM-1 can run on frozen UC-8b.
> The [Unicode reference](UNICODE_LANGREF.md) governs the twelve profiles,
> block lookup, 2,285 joined Latin-stage records, their profile-bound catalog
> and the engines for normalization, folding, collation, security, IDNA,
> training text and segmentation. See the
> [joint build order](../docs/BCIR_UNICODE_DATABASE_SLM_ROADMAP.md) for
> prerequisites, interface handoffs and the evidence required per PR.
>
> The database is **independent of the small language model** described in
> [`SLM_ROADMAP.md`](SLM_ROADMAP.md): nothing here depends on it. The SLM depends on
> this database, and says so in its own dependency table. Authority order is the
> repository's: LangRef → generated evidence and implementation → current-state
> audit → master roadmap → companion roadmaps (this one) → research notes.
>
> **Foundation phase.** UC-8 supplies DER records and UAX #29 for SLM-1.
> The [delivery tracker](../docs/BCIR_UNICODE_DATABASE_SLM_ROADMAP.md#database-delivery-tracker)
> records [UC-9 Greek, paired transfer and natural passages](tools/slm/UC9_RESULTS.md).
> [UC-9 Cyrillic](tools/slm/UC9_CYRILLIC.md) adds six blocks.
> [UC-9 Armenian and Georgian](tools/slm/UC9_ARMENIAN_GEORGIAN.md)
> add two separate generations. [UC-9 Hebrew and Arabic](tools/slm/UC9_HEBREW_ARABIC.md)
> add bidi conformance, Arabic joining contexts and bounded record pages.
> [UC-9 Syriac](tools/slm/UC9_SYRIAC.md) adds both Syriac blocks and checks final Alaph.
> [UC-9 Thaana](tools/slm/UC9_THAANA.md) adds 50 scalars and tests all 429 letter and sign pairs.
> [UC-9 NKo](tools/slm/UC9_NKO.md) adds 62 scalars and tests 330 letter and sign pairs.
> [UC-9 Devanagari](tools/slm/UC9_DEVANAGARI.md) adds 170 scalars and tests 2,809 conjuncts.
> [UC-9 Bengali](tools/slm/UC9_BENGALI.md) adds 96 scalars and tests 1,369 conjuncts.
> [UC-9 Gurmukhi](tools/slm/UC9_GURMUKHI.md) adds 80 scalars and tests 5,202 letter and mark combinations.
> [UC-9 Gujarati](tools/slm/UC9_GUJARATI.md) adds 91 scalars and tests 1,225 conjuncts.
> [UC-9 Odia](tools/slm/UC9_ODIA.md) adds 91 scalars and tests 1,444 conjuncts.
> [UC-9 Tamil](tools/slm/UC9_TAMIL.md) adds 72 scalars and checks 1,369 pulli sequences.
> [UC-9 Telugu](tools/slm/UC9_TELUGU.md) adds 101 scalars and tests 1,521 conjuncts.
> [UC-9 Kannada](tools/slm/UC9_KANNADA.md) adds 92 scalars and tests 3,364 virama sequences.
> [UC-9 Malayalam with AIS-1](tools/slm/UC9_MALAYALAM.md) adds 118 records.
> Rebind the verifiers, feature tables and projections at each step.
> [UC-9 Sinhala with AIS-2](tools/slm/UC9_SINHALA.md) adds 111 records
> and checks planned Q15 lookups across twenty profiles.
> [UC-9 Thai with AIS-3](tools/slm/UC9_THAI.md) adds 87 records and
> compares batched and cached results across twenty-one profiles.
> [UC-9 Lao with AIS-4](tools/slm/UC9_LAO.md) adds 83 records and
> checks both join paths. [Tibetan with AIS-5](tools/slm/UC9_TIBETAN.md)
> checks fused text against 23 controls. [Hangul storage](UNICODE_LANGREF.md#1422-uc-9-hangul-storage)
> qualifies five tables. [Hangul](tools/slm/UC9_HANGUL.md) checks the twenty-fourth profile.
> Run system optimization trials before UC-10 and UC-11.
> UC-10's Han tables raise the row count about a hundredfold. That meets the
> catalog's declared ceilings and `DATABASE_ROADMAP.md`'s reopening condition for
> approximate nearest neighbours (about 50,000 rows), a decision UC-10 measures
> rather than assumes. **UC-1 runs independently alongside
> [#838](https://github.com/Mecca-Research/Binary-Correspondence-Intermediate-Representation/pull/838).**
> Its gate runs offline. Keep the interface handoffs explicit. UC-7
> removes host drift (14.0 on Python 3.11, 15.0 on
> 3.12, 17.0 on 3.15) for the paths it migrates.
>
> **The Unicode generation is the first member of the system's knowledge epoch**
> (`docs/BCIR_AI_SYSTEM_ROADMAP.md` §3.1, design). After UC-8 and SLM-1, AIS-5
> builds a fused native text pipeline from the generation's tables: UTF-8
> validation, NFC, UAX #29 and byte_bpe.v2 in one pass in C. It is held
> byte-identical to this roadmap's oracles on their conformance files.

## 1. The three questions, answered

The request that opened this work asked three things, and each has an answer that
a reviewer can check rather than an opinion.

**Do we copy the characters out of the official PDF, or use the existing Unicode
backend and copy each character we need?** Neither. The PDF code charts are
*renderings* of the Unicode Character Database, produced from the same
machine-readable files this roadmap ingests; they carry a glyph and a name and
omit almost every property a database needs (general category, combining class,
decomposition, case mappings, script, collation weights, confusability, IDNA
status). Copying from them would be a manual re-derivation of data that already
exists as text, with no way to check the copy against the standard's own
conformance tests. The "existing Unicode backend" is the interpreter's
`unicodedata` module, and on this repository's Python floor it is **Unicode
14.0**, not 17.0 (§2.1) — three major versions (four releases) of
characters behind, and a different version on every interpreter the suite runs
under. The source of truth is the **machine-readable UCD 17.0 text files**,
vendored into the repository, pinned by SHA-256, and parsed with their own line
grammars (§3). The PDF is reference material for a human; `unicodedata` is a
*differential oracle* over the part of the repertoire it covers (§3.2), never a
source.

**Do we use `.md`, HTML, or another format for the BCIR Unicode database?** None
of the three as the database. Markdown and HTML are *views*; a database is what a
query engine reads, and this repository already has one: the training catalog
(`training/tools/catalog.py`), with content-addressed sets, postings on indexed
columns, packed numeric columns with sorted indexes and zone maps, exact joint
statistics, a legality-first planner, and a C kernel that ranks Q15 vectors under a
predicate mask. The database is therefore a **generated, content-addressed
artifact** built from the pinned UCD files by a deterministic builder — canonical
JSONL rows through the catalog machinery, plus a UC-8a DER wire form of each
character record for the one consumer that serializes records (the SLM token
pipeline). §5 gives the format in full, with the reasons. `.md` is used for
exactly one thing: the normative document (`UNICODE_LANGREF.md`) that a gate
reconciles against the tools, the way `verify_langref.py` reconciles
`TRAINING_LANGREF.md` today. HTML is not used at all.

**All languages at once, or Latin first?** Latin first, because the Latin stage
already forces every mechanism the later stages need — the file grammars, the
normalization and collation engines, the security and IDNA tables, the gates —
over a repertoire small enough that a wrong answer is legible. Then the scripts
that add one mechanism each (Greek and Cyrillic: nothing new; Arabic and Hebrew:
bidirectional classes and shaping-relevant joining types; Devanagari: combining
classes and grapheme clusters in earnest; Hangul: algorithmic decomposition),
and finally the CJK Unified Ideographs, which add Unihan, radical-stroke data,
implicit collation weights, and a repertoire of over a hundred thousand
characters. §7 gives the staging with what each stage adds and what gates it.

## 2. What exists today

### 2.1 Interpreter drift removed from training

The Python 3.11 floor carries Unicode 14.0, 3.12 carries 15.0, and 3.15
carries 17.0. Before UC-7, the sequence U+105D2 U+0307 failed to compose
on 3.12, and U+A7CE did not fold. The pinned engine produces U+105C9
and U+A7CF respectively on all three. The interpreter is now used only
for the differential (§3.2).

| Consumer | Normalization | Identity |
|---|---|---|
| `bcir/hosted/training/data.py` | NFC+LF, Cc control policy and White_Space edges | v2 policy and corpus digests |
| `bcir/hosted/training/bpe.py` | NFC+LF in both training and encoding | v2 normalization field and tokenizer file digest |
| `training/tools/embed_chunks.py` | NFKC, full folding and explicit whitespace collapse | `lexical-hash-v1` revision 2 |

The byte-native rail remains raw: `bcir/kbcir/byte_latent.py`
(`encode_raw_sequence`) records each scalar's exact UTF-8 span. No rail
infers a normalization policy from an input string.

### 2.2 A block database is not a character database

UC-1a opens only the data side of `formats/`: 346 ranges over the full
code-point domain, with explicit handling of gaps. A range may contain
unassigned points; neither script nor general category follows from its name.
UC-2b joins the eligible expanded points to 16 named block ranges. Only
2,285 of 2,304 positions qualify. For example, U+2065 is flagged as default
ignorable but has no UnicodeData row; U+2126 in Letterlike Symbols has
Greek as its primary script. There are no
Unicode lessons, and no change to the Phase 5 subject gate in [ROADMAP.md](ROADMAP.md).

### 2.3 What can be reused, by name

- **Strict UTF-8 in C, twice.** `bcir_jer_utf8_next` / `bcir_jer_validate_utf8`
  (`runtime/c/bcir_jer.c:109-171`) refuse overlongs, surrogates, values above
  U+10FFFF and the C0/C1/F5..FF lead bytes; `valid_utf8_text`
  (`runtime/c/bcir_artifact_bundle.c:149`) is a second, static validator that
  also rejects NUL. Two predicates for one law is the shape
  `docs/security/laws.md` L14 exists to remove; the first Unicode slice that
  needs C UTF-8 unifies them rather than adding a third.
- **A per-scalar record already exists.** `UnicodeByteReference` in
  `bcir/kbcir/byte_latent.py:135` carries `byte_start`, `byte_end`, `codepoint`,
  `utf8_hex`, refuses surrogates, and self-checks against `chr(codepoint)`. The
  character record of §5 is a superset of it, not a rival.
- **The catalog rail.** `schema.Table`/`schema.Column`, `catalog.build(chunk_dir,
  table=...)`, content-addressed publication behind a `CURRENT` pointer, packed
  `<q` numeric columns with a sorted index and per-part zone maps, exact joint
  statistics over indexed pairs, and the predicate grammar with its declared
  refusals — all in `training/tools/`, all gated by `verify_database.py`, all
  reconciled against `TRAINING_LANGREF.md` by `verify_langref.py`. §5 distinguishes the two
  standalone catalogs from the generation that archives the character table.
- **Content-addressed generations.** `generations.publish/verify/open_catalog`
  give the chunk table an immutable, verifiable snapshot with a parent link.
  UC-3b shares its publication steps and binds the Unicode profile (§5.4).
- **DER records.** `bcir/asn1/schema.py` declares a type as a module-level
  `Sequence` of tagged `Component`s under `Module(name, (*BCIR_ARC, arc), {...})`;
  `Module.encode` emits DER and `Module.decode` requires DER by default; the X.680
  source ships as package data and is compiled byte-identical against the
  hand-bound model (`bcir/frontends/asn1/lower.compile_module`, the
  `BCIR-StreamPack.asn1` precedent). The arcs in use
  under `1.3.6.1.4.1.62596` are read from the `Module(...)` declarations under
  `bcir/asn1/`, never listed by hand (L15): UC-8a adds a module table to the ABI
  document and a witness that reconciles it against those declarations both
  ways, and allocates its own arc as the smallest one no module holds.
- **Provenance pattern for third-party inputs.** `docs/machine-learning/THIRD_PARTY_MODELS.md`
  pins an immutable revision, a SHA-256 and a declared license per source, and
  states that nothing downstream is "redistributed"; the UCD files *are*
  redistributed here (their license permits it), so the pin record carries the
  license text as well (§3.5).

## 3. The source of truth

### 3.1 The machine-readable UCD, pinned

This is the **target inventory**, not a list of files already admitted.
The [verified inventory](UNICODE_LANGREF.md#1-inputs) lists the nine shipped
profiles and links their manifests.
For each subsequent profile, verify the actual release URL and terms, digest,
byte count, file grammar and suite before admission. Directory hints and sizes
below are planning estimates, never trusted fetch rules or coverage evidence.

| File | Directory | What it carries | Consumed by | Conformance suite | ~Size |
|---|---|---|---|---|---|
| `UnicodeData.txt` | `ucd/` | the 15 fields of UAX #44 Table 9: code point; name; general category; canonical combining class; bidi class; decomposition (with `<tag>`); decimal; digit; numeric; bidi mirrored; Unicode 1 name; ISO comment (empty since 5.2, still a field — the grammar asserts 14 semicolons per line); simple upper/lower/title case | the character table (§5.2) | — | 2.0 MB |
| `DerivedCoreProperties.txt` | `ucd/` | Alphabetic, Lowercase, Uppercase, Math, ID_Start/ID_Continue, XID_*, Default_Ignorable_Code_Point, Grapheme_Base/Extend, …, and the three-field `Indic_Conjunct_Break` (InCB) lines — an enumerated property (Consonant / Extend / Linker), not a boolean, admitted by the grammar as its own line shape | boolean property columns; UAX #31 identifiers; InCB for UAX #29 rule GB9c | — | 1.3 MB |
| `PropList.txt` | `ucd/` | White_Space, Dash, Hyphen, Quotation_Mark, Terminal_Punctuation, Pattern_Syntax, Pattern_White_Space, Ideographic, Radical, Unified_Ideograph, … | the "grammar/syntax controls" and "ASCII punctuation/symbols" facets | — | 0.14 MB |
| `Scripts.txt`, `ScriptExtensions.txt` | `ucd/` | Script and Script_Extensions | `script` column; UTS #39 mixed-script | — | 0.2 MB |
| `Blocks.txt` | `ucd/` | block ranges and names | `block` column; the Latin→Han staging | — | 10 KB |
| `PropertyAliases.txt`, `PropertyValueAliases.txt` | `ucd/` | short/long names of every property and value | the vocabulary the LangRef spells values in | — | 0.2 MB |
| `NameAliases.txt`, `DerivedAge.txt` | `ucd/` | formal name aliases; the version each code point was assigned in | name resolution; the `unicodedata` differential (§3.2) | — | 0.2 MB |
| `CaseFolding.txt`, `SpecialCasing.txt` | `ucd/` | full case folding and context-sensitive case mappings | casefold for the lexical provider; UTS #46 | — | 0.2 MB |
| `CompositionExclusions.txt`, `DerivedNormalizationProps.txt` | `ucd/` | composition exclusions; NFC/NFD/NFKC/NFKD quick-check; Full_Composition_Exclusion; NFKC_Casefold | UAX #15 engine | `NormalizationTest.txt` (2.3 MB) | 0.8 MB |
| `auxiliary/GraphemeBreakProperty.txt`, `WordBreakProperty.txt`, `SentenceBreakProperty.txt`, `emoji/emoji-data.txt` | `ucd/` | UAX #29 break properties; Extended_Pictographic | grapheme/word segmentation (the SLM's boundary-aware patching) | `auxiliary/*BreakTest.txt` | 0.6 MB |
| `extracted/DerivedBidiClass.txt`, `BidiBrackets.txt`, `BidiMirroring.txt`, `ArabicShaping.txt` | `ucd/` | Direction, bracket pairs, mirrors and joining | UC-9 Hebrew and Arabic | `BidiCharacterTest.txt`, `BidiTest.txt` | 0.25 MB plus tests |
| `LineBreak.txt`, `EastAsianWidth.txt` | `ucd/` | UAX #14 and UAX #11 classes | Later line layout | Deferred | 0.6 MB |
| `allkeys.txt` | `17.0.0/uca/` | the Default Unicode Collation Element Table (DUCET) | UTS #10 engine | `CollationTest_NON_IGNORABLE_SHORT.txt` and `CollationTest_SHIFTED_SHORT.txt` (2,263,480 and 2,503,412 bytes), published inside `CollationTest.zip`: the zip is the fetched, digest-pinned artifact and the two extracted members are the committed, separately pinned files — the rule §3.4 states for `Unihan.zip`. The SHORT files sample the implicit ranges. For comprehensive coverage the Han stage (UC-10) pins the full `CollationTest_NON_IGNORABLE.txt` and `CollationTest_SHIFTED.txt` from the same zip and refuses a Han line count of zero | 2.1 MB |
| `confusables.txt`, `confusablesSummary.txt`, `IdentifierStatus.txt`, `IdentifierType.txt`, `intentional.txt` | `17.0.0/security/` | UTS #39 confusable mappings, identifier status and types, intentional confusables | skeleton engine; identifier restriction levels | compare summary classes on all raw mapping endpoints | 2.18 MB |
| `IdnaMappingTable.txt` | `17.0.0/idna/` | UTS #46 status: valid / ignored / mapped / deviation / disallowed; STD3 is a validity criterion | IDNA engine and catalog | `IdnaTestV2.txt` (775,973 bytes) | 787,378 bytes |
| `DerivedJoiningType.txt` | `ucd/extracted/` | Joining_Type, default U | ContextJ | joining and virama cases | 40,635 bytes |
| `CJKRadicals.txt`, `EquivalentUnifiedIdeograph.txt` | `ucd/` | the 214 Kangxi radicals (U+2F00..) and their primed variants in the CJK Radicals Supplement → unified ideograph; radical/stroke equivalents | Han stage | — | 25 KB |
| `Unihan_IRGSources.txt`, `Unihan_DictionaryLikeData.txt` (unzipped from `Unihan.zip`) | `ucd/` | `kRSUnicode` and `kTotalStrokes` — both IRG-Sources fields; `Unihan_RadicalStrokeCounts.txt` has carried only `kRSAdobe_Japan1_6` since 15.1 and is not pinned — and the IRG source references; other fields as later stages need them. `kRSUnicode` is a space-separated list of `radical['\|'']?.residual` values with a possibly negative residual: the grammar admits the list, the numeric columns take the first value, and the full string is kept as text | Han stage | — | 12 + 5 MB |
| `extracted/DerivedNumericValues.txt` | `ucd/` | `Numeric_Value` for every numeric code point, the Unihan-sourced ideograph values included | `numeric_num`/`numeric_den` at the Han stage; the §3.2 differential over `.numeric` | — | 0.1 MB |

Two files that are *not* in the UCD, stated so nobody looks for them: the
Ideographic Description Sequences and per-character **stroke sequences** that the
SLM text calls "sub-character stroke vects" are community data (CHISE IDS,
Make-Me-a-Hanzi), under copyleft licenses, and are out of this roadmap's scope
until a written GO/STOP decision admits them (§7.4). The UCD gives a radical, a
residual stroke count, and a total stroke count per ideograph, and that is what
the Han stage builds on.

### 3.2 `unicodedata` as a differential oracle, not a source

The [record gate](UNICODE_LANGREF.md#4-latin-character-records) reads
`unicodedata.unidata_version` and compares every row with a compatible
`DerivedAge`. In this repertoire Python 3.11 (14.0) and 3.12 (15.0)
both cover 2,284 records; Python 3.15 (17.0) adds U+20C1. Check the entire
set of differences, including both values. Missing expected differences
fail just as unexpected ones do. The older tables differ on U+226D
mirroring and U+019B upper and title mappings. All three hosts must check
2,532 normalization pairs from the direct decompositions. The host never
supplies a record field. UC-4 tests our own normalizer separately.

### 3.3 Fetching is a tool, not a pipe

The default is offline verification. [fetch.py](tools/unicode/fetch.py)
reproduces the exact pin set into a new directory only on explicit request.
The source profile fixes the URL, cap and header; no partial publish. Future
profiles need their own ceilings, not a larger universal default.
For headerless `UnicodeData.txt` use the versioned release path, digest
and 15-field grammar, never a fabricated header. For archives, bound expansion
and pin both the container and the specific extracted members. Resolve the
repository's large-file gate before admission; use an explicit verified cache
with a required CI input where tracking a file is inappropriate.

### 3.4 What the repository's own gates will say about vendored data

These are constraints read out of the tools, not preferences:

- **The secret scanner opens archives** (`tools/security/scan_secrets.py`:
  `ARCHIVE_SUFFIXES` includes `.zip`, `ARCHIVE_MEMBER_CAP = 1 << 20`) and treats a
  member it cannot inspect as a failing finding (`docs/security/laws.md` L3, and
  the scanner's own docstring). `Unihan.zip` has members well over 1 MiB, so it
  is **never committed as a zip**: the needed `Unihan_*.txt` files are committed
  unzipped, as text the scanner reads.
- **Every tracked text file must be LF** (`bcir/tests/test_line_endings.py`,
  `_TREES` includes `training`), and `.gitattributes` applies `text=auto eol=lf`.
  UCD files are LF already; the pin digest is taken over the bytes *as committed*,
  and the gate compares committed bytes, so a checkout on any host verifies.
  `training/llvm/dataset` is the precedent for a data tree under `training/`
  (`_SKIP_ROOTS` in the line-ending test, `extend-exclude` in `pyproject.toml`
  `[tool.ruff]`); the UCD tree is registered the same way only if a gate needs
  it, and the roadmap prefers that it need nothing.
- **The wheel packages only `bcir*`** (`pyproject.toml` `[tool.setuptools.packages.find]`).
  `training/` never ships; the database is a repository/tooling artifact. The
  moment something under `bcir/` needs a Unicode table at import time (the SLM's
  tokenizer will), that table ships as *generated package data* under the
  consuming package — "a package must contain what it registers" (L21) — and is
  gated from the installed wheel the way `bcir.tests.run_all` already runs from
  one.
- **Size budget.** Through UC-6b the Latin stage vendors 19,125,639 bytes of source text (UnicodeData,
  DerivedCoreProperties, PropList, Scripts, Blocks, aliases, case files,
  normalization props and test, the UCA table and the two SHORT collation tests,
  the security and IDNA files). The Han stage adds about 20 MB of Unihan text
  if only the three files above are taken. Both numbers are gated as pins, not
  quoted as facts, and the roadmap declines the full ~40 MB of Unihan until a
  slice names the field it needs.

### 3.5 License

Each profile pins the [Unicode notice](formats/unicode/ucd/17.0.0/LICENSE)
beside its data under Unicode-3.0. The block build copies the notice.
The file inventory belongs to the source profile, not the Python package
dependency list. Check each new data family, test suite and generated distribution
for its own terms; do not infer permission from a neighbouring file.

## 4. Constraints, as a checklist

Each row is a rule the tree already enforces and the slice that must satisfy it.

| Rule | Where it is enforced | Consequence for this roadmap |
|---|---|---|
| Never parse a wire format with a host-language parser; enforce the grammar first | `docs/security/laws.md` (the host-parser rule), `training/formats/README.md` verification plan | one line-grammar module per UCD file family (§6.6); `int()`/`split()` only after the grammar admitted the line |
| Attribute or refuse; never subset a grammar | laws L4 | a line the grammar does not admit is a refusal that names the file and line, never a skipped row |
| Every exit is a verdict | L1 | the builder and every engine report PASS / FAIL / UNAVAILABLE; a traceback is a defect |
| Anti-vacuity is a state | L2 | every gate carries a floor on rows examined, tests executed, and code points compared |
| Prove the gate can fail | L2, L11, L25 | every slice lands with fault entries in `tools/testing/faults/training-unicode.json` and a RED sweep in its PR body |
| One predicate per repeated defect | L14 | one UTF-8 validator in C; one normalization implementation (under `bcir/`, §8) consumed by three files; one grammar per file family |
| An artifact's bytes do not depend on the host | L24 | every writer pins `newline="\n"`; binaries are little-endian by contract; no timestamps in manifests |
| Counts live in generated output | `TRAINING_LANGREF.md` §0, `training/ROADMAP.md` governance | this document quotes no character counts; the builder prints them, the gate asserts them against the pins |
| Legality before cost | `training/tools/plan.py:16` | a Unicode query is refused by a structural rule or priced, never priced into legality |
| Schema version bumps only when a reader would misread | `TRAINING_LANGREF.md` §4.3 | new identifiers `bcir-training/unicode-…/v1`; additions a reader may ignore do not bump |
| `training/` is never a build dependency of BCIR | `CORPUS_STANDARD.md`, `bcir_native.py:12-16` | engines live in `training/tools/unicode/`; when `bcir/` needs a table it is generated *into* `bcir/` as package data, not imported *from* `training/` |
| Measured, modelled, estimated are three words | `training/ROADMAP.md` governance | this document labels every number; sizes in §3.1 are estimates until pinned |

## 5. The database on disk

### 5.1 The decision, with the reasons a reviewer can check

The [UC-3a catalog](UNICODE_LANGREF.md#5-character-table-and-ordered-catalog)
is generated deterministically from pinned files. UC-3b publishes the
generation; UC-8 adds a second canonical form for the same records:

1. **Rows through the catalog.** One canonical-JSON record per assigned code
   point (sorted keys, compact separators, `\n`, no timestamps), written to
   `build/training/unicode/chunks/*.chunks.jsonl` and built by
   `catalog.build(chunk_dir, table=UNICODE_TABLE)` into a catalog set
   (`catalog.json`, `postings.json`, `ids.txt`, `locator.bin`, `numeric.bin`,
   `order.bin`) behind a `CURRENT` pointer. The standalone catalog supports
   postings, exact joint statistics, packed numeric columns, sorted indexes
   and zone maps. UC-3b binds this set to a generation `g-<digest16>`.
2. **Records as DER.** The same records, encoded by a `BCIR-Unicode` ASN.1
   module (an arc beneath `BCIR_ARC`, allocated by UC-8 as the smallest one
   no `Module(...)` under `bcir/asn1/` holds at allocation time, and recorded in the
   module table UC-8 adds to the ABI document, §2.3) as a DER `SEQUENCE OF
   UnicodeCharacterRecord` in code-point order, `records.der`, with its SHA-256
   in the generation manifest. This is the *wire* form: the one consumer that
   serializes character records across the `training/` → `bcir/` boundary
   (the SLM token pipeline, [`SLM_ROADMAP.md`](SLM_ROADMAP.md) §3) reads bytes
   with a canonical form that `bcir`'s own DER decoder verifies (laws A1–A5),
   because `bcir/` may not import `training/`.

The record is the source and the row is a declared projection of it,
`row_of(record)`: every row column is either one record field converted
(`decomposition` text from the integer sequence, the rational split into
`numeric_num`/`numeric_den`, `identifier_type` from the bit string) or a
column derived from the record alone (`record_id`, `source_path`,
`utf8_length`, the boolean columns from `properties`), and the projection's
column list is reconciled against the declared schema both ways. UC-8a asserts `row == row_of(decode(records.der)[i])` for every row, giving the
dual-rail law (L12) a witness when the DER reader arrives.

Why not the alternatives, each with the fact that decides it:

- **Markdown or HTML as the database.** A database is what a query engine
  reads. The [grouped query](UNICODE_LANGREF.md#5-character-table-and-ordered-catalog)
  counts uppercase Latin characters by block from postings. It needs no
  row scan; a Markdown table would require a human or another parser.
  Markdown code-chart pages can be *generated from* the generation for the
  `formats/` lessons (they flow through `build_chunks` unchanged, kind
  `table`), and that is their place: a view, derived, never edited by hand.
  HTML is a rendering of a rendering.
- **DER alone, with no catalog.** Then every predicate is a scan and every
  count a loop; the rail's exact statistics, sorted index and planner are
  thrown away for a format that has no query surface. DER is the wire form
  because the wire needs canonical bytes; it is not the index.
- **A third-party database engine.** `DATABASE_ROADMAP.md` already decided this
  question for the training rail ("Why this points inward"); a Unicode table
  is the smaller, better-structured case of the same question, and adding an
  engine would add a dependency to a tree whose oracle has none.
- **The host's `unicodedata`.** Unicode 14.0, unversioned, no DUCET, no
  confusables, no IDNA, no Unihan (§2.1).

### 5.2 The row schema — `bcir-training/unicode-character/v1`

The table below is the target inventory. The [UC-3a declaration](tools/unicode/schema_unicode.py)
and [JSON Schema](schema/unicode-character-v1.json) cover the 41 currently
available columns only. Later sources require an explicit schema update.

One row per encoded character in the admitted repertoire: a point whose `General_Category` is
not `Cn`, `Cs` or `Co` — the set the release announcement counts, so the UC-11
row-count gate and the release total agree by construction. Surrogates are
never rows (`UnicodeByteReference` refuses them, §2.3, and `utf8_length` would
be undefined for one) and private-use code points are declared as ranges in
the generation manifest, not as rows. Roles follow `TRAINING_LANGREF.md` §3.1 —
the role decides what may be done to a column and is the only thing that
decides it — and the declaration lives in one place
(`training/tools/unicode/schema_unicode.py`, reconciled with
`training/schema/unicode-character-v1.json` by the schema gate, the way
`schema.py` and `chunk-v1.json` are reconciled today).

| Column | Role | Value | Notes |
|---|---|---|---|
| `record_id` | key | `U+XXXX` (4–6 uppercase hex digits) | exact reverse lookup by `Catalog.row_of`; the only identity |
| `source_path` | path | `blocks/<plane>/<block-slug>` | the hierarchy `^=` and the directory postings understand: `^=blocks/0/` is the BMP, `^=blocks/0/cjk-unified-ideographs` one block. The declared path column controls prefix queries |
| `code_point` | numeric | 0..1114111 | ranges and ORDER BY; equality spelled as a closed interval; the row order |
| `general_category` | indexed | 27 character categories after excluding Cn, Cs and Co | |
| `script` | indexed | `Script` short value | 174 admissible script codes; four observed and 29 (script, category) pairs at UC-3a |
| `block` | indexed | block name slug | |
| `bidi_class`, `decomposition_type`, `age`, `east_asian_width`, `line_break` | indexed | UCD short values | low cardinality by role |
| `ccc` | numeric | 0..255 | |
| `numeric_num`, `numeric_den` | numeric | the `Numeric_Value` as a reduced rational with a signed numerator (U+0F33 is −1/2) and a positive denominator, absent for non-numerics; for ideographs it comes from `extracted/DerivedNumericValues.txt` (§3.1), because `UnicodeData.txt` leaves their numeric field empty | absence is the null the rail already models |
| `uca_primary`, `uca_secondary`, `uca_tertiary` | numeric | `uca_primary`: for a character with explicit DUCET elements, the first non-zero level-1 weight, or 0 when every element is level-1 ignorable (combining marks); for a character with implicit weights, the packed pair `(AAAA << 16) \| BBBB` of §6.2, so one column orders every ideograph and every packed value sorts after every explicit primary. `uca_secondary`, `uca_tertiary`: the first element's level-2 and level-3 weights. The column is a coarsening of the level-1 key (expansions tie beyond the first weight), never an inversion of it | the one definition; SLM_ROADMAP §2.6 cites it |
| `uca_variable` | indexed | `1` if any DUCET element is starred, `0` otherwise | §6.6 |
| `confusable_class` | numeric | the least scalar with the same UTS #39 internal skeleton | |
| `identifier_status` | indexed | `Allowed` / `Restricted` | |
| `idna_status` | indexed | the five UTS #46 statuses (§3.1); a status the grammar does not know is refused, never mapped | |
| `alphabetic`, `math`, `pattern_syntax`, `white_space`, `dash`, `quotation_mark`, `terminal_punctuation`, `ideographic`, `unified_ideograph`, `default_ignorable` | indexed | `0`/`1` | the booleans a predicate needs; every other boolean property stays in `properties` below. UC-3a measures the cost in §5.3 |
| `han_radical`, `han_residual_strokes`, `han_total_strokes` | numeric | from the first `kRSUnicode` value and `kTotalStrokes`; the residual may be negative; absent outside Han | |
| `utf8_length` | numeric | 1..4 | |
| `name`, `name_aliases`, `decomposition`, `case_upper`, `case_lower`, `case_title`, `idna_mapping`, `properties`, `identifier_type` | text | materialized only, never filtered | `decomposition` as `"0041 0301"`; `properties` as the sorted list of every true boolean property; `identifier_type` as the UTS #39 set |

Row identity is `record_id`; row order is `unicode_row_sort_key(record) =
(code_point,)`, imported by the catalog builder and by every embedding-set
writer from one module (the row-order law of `TRAINING_LANGREF.md` §4.4,
applied to a second table). A row with an undeclared field is refused
(`Table.check_row`); a row missing a NOT NULL column is refused (S17).

### 5.3 Shared catalog, distinct contracts

UC-1a makes the scan use the declared key and filterable columns, separates
locator metadata from user fields, and resolves path predicates through the
table. A non-chunk catalog requires a matching declaration at open. The
block keys have fixed width. UC-3a uses `record_id` for identity and the
required integer `code_point` for sorting and file boundaries. U+FFFF is
not a character; fixtures put U+FFFD before U+10000 and reject interleaved
files. Changing the ordering or constraints changes the catalog identity.

The UC-6b Latin catalog has 21 parts, 19 indexes and 171 indexed column pairs
in a 65,080-byte manifest. The UC-3a baseline had 16 indexes and 120 pairs.
Its 47,049-byte manifest includes 20,930 bytes of marginal and joint
statistics for the ten flags. Incremental bytes in declaration order
(measured by removing each flag and its pairs in reverse order):

| Flag | Added bytes | Flag | Added bytes |
|---|---:|---|---:|
| alphabetic | 1,627 | quotation_mark | 2,169 |
| math | 1,959 | terminal_punctuation | 2,339 |
| pattern_syntax | 2,095 | ideographic | 2,127 |
| white_space | 2,047 | unified_ideograph | 2,307 |
| dash | 1,854 | default_ignorable | 2,406 |

Keep the declared flags filterable, including the two with no positive
rows yet. Reassess these costs as the repertoire grows.

Ceilings the character table will meet, all declared in the LangRef and measured
by UC-9/UC-10 rather than assumed: `locator.bin`'s `u16` file index (at most
65536 chunk files — a character table needs one file per block, well under),
`MAX_INDEXABLE_ROWS = 2^32−1`, parts of 128 rows listed individually in
`catalog.json` with per-part zone maps (the manifest is read on every load;
its size at the Han stage is a measurement the slice records), and the joint
statistics' full cross product of observed index-key pairs per column pair.

### 5.4 Generations, versions, and the sets bound to them

A release may yield many generations. The UC-1a and UC-3a receipts describe
standalone catalogs. [UC-3b](UNICODE_LANGREF.md#6-profile-bound-generations)
archives the character catalog, release, profile, raw pin manifests, ordered
repertoire, schema and row order under one immutable ID. Chunk generation
`extra` is metadata and cannot carry this identity. The two schemas use
separate roots but share the durable install and atomic pointer swap.
Readers retain their resolved directory through later publishes.

Embedding sets over the character table
(the stroke and radical spaces, UC-10) are ordinary `bcir-training/embedding-set/v1`
sets, one provider each (`unicode-stroke-v1`, `unicode-radical-v1`, both
`deterministic = True`, both derived from record fields and never from free
text), bound to the generation by ids-in-order and refused otherwise. A set
built over one generation cannot serve another; the check is structural.

### 5.5 Where everything lives

| Path | What | Committed? |
|---|---|---|
| `training/formats/unicode/ucd/17.0.0/*.txt`, `LICENSE`, `PINS.json` | the vendored source of truth | yes — pinned bytes |
| `training/formats/unicode/ucd/characters/17.0.0/` | UnicodeData parts, DerivedAge, notice and manifest | yes — pinned bytes |
| `training/formats/unicode/ucd/aliases/17.0.0/` | PropertyAliases, PropertyValueAliases, NameAliases, notice and manifest | yes — pinned bytes |
| `training/formats/unicode/ucd/scripts/17.0.0/` | Scripts, ScriptExtensions, notice and manifest | yes — pinned bytes |
| `training/formats/unicode/ucd/core/17.0.0/` | DerivedCoreProperties parts, notice and manifest | yes — pinned bytes |
| `training/formats/unicode/ucd/proplist/17.0.0/` | PropList, notice and manifest | yes — pinned bytes |
| `training/formats/unicode/ucd/case/17.0.0/` | CaseFolding, SpecialCasing, notice and manifest | yes — pinned bytes |
| `training/tools/unicode/{fetch,blocks,ucd,aliases,scripts,core,proplist,casing,records,schema_unicode,build_unicode,generation,verify_unicode,verify_unicode_langref}.py` | admitted sources, catalogs, joined records, snapshots and gates | yes |
| `training/formats/unicode/ucd/normalization/17.0.0/` | composition exclusions, derived properties, normalization suite, notice and manifest | yes — pinned bytes |
| `training/tools/unicode/normalize.py` | table builder, folding and normalization checks | yes |
| `training/formats/unicode/uca/17.0.0/` | DUCET, two SHORT suites, notice and manifest with the archive pin | yes — pinned bytes |
| `training/tools/unicode/collate.py` | UTS #10 element matching, sort keys and catalog weights | yes |
| `training/formats/unicode/security/17.0.0/` | five security sources, notice and manifest | yes — pinned bytes |
| `training/tools/unicode/security.py` | UTS #39 logical keys, script and decimal checks, restriction levels and class minima | yes |
| `training/formats/unicode/idna/17.0.0/` | mapping and test parts, derived joining types, notice and manifest | yes — pinned bytes |
| `training/tools/unicode/idna.py` | UTS #46 profile, TestV2 grammar and IR table construction | yes |
| `training/tools/unicode/segment.py`, `bcir/hosted/training/unicode_segment.py` | break data, interval build and streaming UAX #29 engine | yes |
| `training/tools/unicode/{lookup,providers_unicode}.py` | planned lookup and providers | yes |
| `training/schema/unicode-character-v1.json` | the JSON schema twin of the declaration | yes |
| `training/UNICODE_LANGREF.md` | the normative document (from UC-1 on) | yes |
| `build/training/unicode/…` | chunks, catalog set, generations, `records.der`, sets | no — generated |
| `bcir/asn1/BCIR-Unicode.asn1`, `bcir/asn1/unicode_record.py` | the DER module and its hand-bound twin (UC-8) | yes |
| `bcir/hosted/training/unicode_idna.py` | the one UTS #46 and RFC 3492 Punycode implementation, IR-side because the interface phase's protocols need it; `training/` imports it, never the reverse (UC-6) | yes |
| `bcir/hosted/training/unicode_normalize.py` | the one UAX #15 implementation, dependency-free, reading the generated tables; `training/` imports it, never the reverse (UC-4, §8) | yes |
| `bcir/hosted/training/unicode_tables.py`, its JSON payload and notice | the package-data tables `bcir/` may use without importing `training/` (UC-7) | yes — generated, digest-recorded |
| `tools/testing/faults/training-unicode.json` | the RED-sweep fault table | yes |

## 6. Algorithms — dependency-free, oracle first, gated by the standard's own tests

Every engine below is written once in Python — under `training/tools/unicode/` for the engines only
`training/` consumes, and, for the normalization algorithm that two
`bcir/hosted` sites need, under `bcir/hosted/training/` with `training/`
importing it (§8),
against the pinned tables, with the standard's conformance file as its gate. None
imports `unicodedata` except the differential gate of §3.2. A C twin is written
only when a consumer on the C rail exists (`docs/BCIR_MASTER_ROADMAP.md` §8:
"do not reimplement a standard without two concrete consumers or a documented
device-local need"); today the one C-side consumer is UTF-8 validation, which
already exists twice.

### 6.1 UAX #15 — normalization

Canonical decomposition (recursive, with the Hangul syllable algorithm), canonical
ordering (a stable sort of each run of non-starters by combining class),
canonical composition (with the composition exclusions and the Hangul algorithm),
and the compatibility variants. The quick-check properties are used as they are
meant to be — a fast path whose answer is verified against the full algorithm in
the gate, never a substitute for it.

*Gate:* every line of `NormalizationTest.txt` — five columns, all twenty implied
identities (the five NFC, five NFD, five NFKC and five NFKD equalities the
file's header states) (`NFC(c1) == NFC(c2) == NFC(c3) == c2`, …) — plus the file's declared
invariant that every code point not listed in Part 1 is its own normalization in
all four forms, which is the anti-vacuity half (it walks the whole repertoire).
*RED:* drop the composition-exclusion check; the test's Part 1 fails on the first
excluded composition.

### 6.2 UTS #10 — the Unicode Collation Algorithm over DUCET

Collation elements are read from `allkeys.txt` (contractions by longest match
over the normalized string, then the discontiguous-contraction steps
S2.1.1–S2.1.3 that absorb a following non-starter of a different combining
class — DUCET's Tibetan contractions need them; expansions as written); the sort key is the
concatenation of level-1 weights, a `0000` separator, level-2 weights, `0000`,
level-3 weights, and — under the *shifted* variable-weighting option — a fourth
level; the two options the conformance tests exercise, non-ignorable and shifted,
are both implemented. Characters with no entry get **implicit weights** computed
from the code point; for CJK Unified Ideographs the standard's formula is

```
AAAA = BASE + (cp >> 15)            BBBB = (cp & 0x7FFF) | 0x8000
```

with `BASE` per UTS #10 Table 16, every bucket reproduced and gated, not just
the first: `0xFB40` for core Han (`Unified_Ideograph` and block CJK Unified
Ideographs or CJK Compatibility Ideographs), `0xFB80` for every other
`Unified_Ideograph` (Extensions A–J), and `0xFBC0` for everything else that has
no explicit element outside the assigned script ranges below, including
unassigned holes. [Unicode 17, UTS #10 Table 16](https://www.unicode.org/reports/tr10/tr10-53.html#Implicit_Weights)
and the six `@implicitweights` directives set four script-specific bases.
Use `BBBB = (cp - origin) | 0x8000` for these assigned characters:

| Assigned block(s) | AAAA | Origin |
|---|---|---|
| Tangut and Tangut Supplement | `0xFB00` | `0x17000` |
| Tangut Components and Tangut Components Supplement | `0xFB01` | `0x18800` |
| Nushu | `0xFB02` | `0x1B170` |
| Khitan Small Script | `0xFB03` | `0x18B00` |

Each implicit mapping yields `[AAAA.0020.0002][BBBB.0000.0000]`.
For the SLM, compare complete primary sequences for primary equivalence.
The first-weight catalog projection intentionally ties some distinct sequences.

*Gate:* `CollationTest_NON_IGNORABLE_SHORT.txt` and `CollationTest_SHIFTED_SHORT.txt`
— consecutive lines must compare `≤` under the respective option, every line —
with an anti-vacuity floor on lines compared. *RED:* swap the level-2 and level-3
weights in the key; the shifted test fails on the first accented pair.

### 6.3 UTS #39 — security mechanisms

[UC-6a](UNICODE_LANGREF.md#9-confusables-and-identifiers) follows
[UTS #39 revision 32](https://www.unicode.org/reports/tr39/tr39-32.html).
Compute internal skeletons in logical order: NFD, drop default ignorables,
substitute prototypes once, then NFD. Earlier profiles keep the LTR fast path.
Hebrew and Arabic add single-line UAX #9 reordering and mirroring
before computing display skeletons. Keep original record IDs because
a matching key is a retrieval candidate, not a policy decision.

Rebuild the raw source classes and compare them with the summary on their
common domain. The released summary contains 1,011 extra sequences. Of
6,565 raw edges, 35 have distinct internal skeletons: for example, U+0227
decomposes to a plus dot, while its raw prototype U+00E5 decomposes to a
plus ring. Test all output pairs, not an unconditional equality assertion.
Check the six restriction levels against XID syntax, Identifier_Status,
canonical equivalence, Script_Extensions and the recommended scripts
in [UAX #31 Table 5](https://www.unicode.org/reports/tr31/tr31-43.html#Table_Recommended_Scripts).
Check decimal systems separately.

### 6.4 UTS #46 — IDNA compatibility processing, with RFC 3492

[UC-6b](UNICODE_LANGREF.md#10-idna-and-punycode) implements the nontransitional
profile of [UTS #46 revision 35](https://www.unicode.org/reports/tr46/tr46-35.html).
Map once, NFC, split on full stops, then decode and validate labels. Preserve
deviations. Require explicit STD3, hyphen, ContextJ and Bidi switches; ToASCII
also requires the DNS length switch. Reject invalid Punycode and check DNS
limits after encoding. ContextO belongs to registry policy. Neither the host
IDNA codec nor a third-party package supplies mappings or decisions.

The released file has seven columns. Transitional processing is deprecated,
not removed: parse both trailing columns but do not claim that mode. Compare
ToUnicode and nontransitional ToASCII text plus error presence for all
6,389 scalar rows. Require both calls to refuse the two unpaired-surrogate
rows. Test the 19 examples of [RFC 3492 §7.1](https://www.rfc-editor.org/rfc/rfc3492#section-7.1)
in both directions, including optional digit case, and exercise malformed
payloads, overflow, leading marks and joiner context.

### 6.5 UAX #29 — grapheme and word segmentation

Needed by the SLM's byte-native rail, which today patches on byte indices with no
boundary awareness (`bcir/hosted/training/byte_latent.py`, the maps' finding), and
by the lexical provider's word regex, which is ASCII-only. Grapheme cluster and
word boundaries from the auxiliary property files, the emoji rules, and — since
15.1 — rule GB9c over `Indic_Conjunct_Break`, which lives in
`DerivedCoreProperties.txt` (§3.1), not in the auxiliary files.

*Gate:* `GraphemeBreakTest.txt` and `WordBreakTest.txt`, every line, the GB9c
conjunct cases included. *RED:* drop
rule GB9 (do not break before extending characters); the first combining-mark
case fails.

### 6.6 Line grammars, one per file family

The UCD files are semicolon-separated fields with `#` comments and `..` ranges;
`allkeys.txt` has its own element grammar — `[`, then `.` or `*`, then
`XXXX.YYYY.ZZZZ]`, the `*` marking a variable element and being the sole source
of `uca_variable`; `confusables.txt`
and `IdnaMappingTable.txt` have their own; Unihan is tab-separated
`U+XXXX<TAB>kField<TAB>value`. Each family gets one grammar module that admits a
line or refuses it *by name* (file, line number, the first offending byte) before
any `int(x, 16)` is called — the rule the repository paid for on its text rails
(the JER scanner is the model, `docs/security/laws.md`). A refused line is never
a skipped row: it is a FAIL that names itself.

## 7. Staging — Latin first, Han last

| Stage | Repertoire admitted | What it adds beyond the previous stage | Gate that closes it |
|---|---|---|---|
| **Latin** | Basic Latin, Latin-1 Supplement, Latin Extended-A/B/Additional, Combining Diacritical Marks, General Punctuation, Currency, Letterlike, Number Forms, Arrows, Mathematical Operators, Box Drawing, Geometric Shapes, Misc. Symbols, Dingbats (blocks named from `Blocks.txt`, not spelled here) | the full table schema; all six engines; all conformance suites restricted to the admitted repertoire; ASCII punctuation, syntax controls (`Pattern_Syntax`, `Pattern_White_Space`), bracket pairs, math operators (`Math` property) | `verify_unicode.py` PASSED with every conformance suite's admitted subset passing and the anti-vacuity floors met |
| **Greek, Cyrillic, Armenian, Georgian** | those blocks | nothing mechanical: a repertoire test of the same engines; the first non-Latin confusables (`о`/`o`, `а`/`a`) exercise UTS #39 for real | the same gate, larger admitted subset |
| **Hebrew, Arabic, Syriac, Thaana, NKo** | those blocks | bidi classes and mirroring used in earnest; shaping (`ArabicShaping.txt`); UC-6b already uses derived joining types and IDNA Bidi | `BidiCharacterTest.txt` added; retain IDNA Bidi cases |
| **Devanagari and the Brahmic scripts, Thai, Lao, Tibetan** | those blocks | what Latin's combining marks did not exercise: long non-starter runs, viramas (ccc 9) and nuktas (ccc 7), the script-specific composition exclusions (U+0958–U+095F), the Part 2 canonical-order lines; DUCET's contractions (Tibetan) and the discontiguous steps of §6.2; GB9c conjunct clusters | the full `NormalizationTest.txt` and `GraphemeBreakTest.txt`; the collation tests' contraction lines |
| **Hangul** | Hangul Jamo, Syllables, Compatibility Jamo | algorithmic decomposition/composition; collation of syllables through decomposition to conjoining jamo (syllables have no DUCET entries of their own) | full collation tests |
| **CJK Unified Ideographs (Han)** | the URO, Extensions A–J, Compatibility Ideographs, Kangxi and CJK Radicals, IDCs | Unihan (`kRSUnicode`, `kTotalStrokes`, IRG sources), `CJKRadicals.txt`, `EquivalentUnifiedIdeograph.txt`; implicit collation weights; the radical-stroke columns of the table; Extension J, new in 17.0 | the full repertoire under every suite; the radical-stroke columns gated against Unihan; the implicit-weight formula gated against the collation tests' Han lines |
| **The rest of 17.0** | every remaining block, including the four scripts new in 17.0 and the emoji additions | a repertoire test | the whole repertoire admitted; the pinned total from the 17.0 release matches the row count |

Two remarks that keep the staging honest. First, a stage is a *repertoire
filter on one builder*, not a fork: the same tools, tables and gates run at every
stage, and the admitted set is a declared list of blocks that the gate reads back
(a block admitted but absent from the table is a finding; a block present but
not admitted is one too). Second, the "final boss" is not the algorithms — the
implicit-weight formula is four lines — it is the *data*: the Han stage triples
the vendored bytes and multiplies the row count by roughly two orders of
magnitude, which is exactly where the catalog's declared ceilings
(`MAX_INDEXABLE_ROWS`, the u16 file index in `locator.bin`, parts of 128 rows
each listed in `catalog.json`) are met and must be measured rather than assumed
(§5 and UC-9).

### 7.4 What the Han stage cannot get from the UCD

Sub-character *structure* — which components an ideograph is composed of, in
what arrangement, and the stroke *sequence* — is not Unicode data. The
Ideographic Description Characters exist (U+2FF0..U+2FFF) but the sequences that
use them are community-maintained (CHISE IDS, Wikimedia's IDS lists), as are
stroke-order datasets (Make-Me-a-Hanzi), and all of these are under copyleft or
mixed licenses. The SLM text's "sub-character stroke vectors" therefore has two
honest realizations: (a) vectors over what the UCD does give — radical, residual
strokes, total strokes, IRG source, and the equivalent-unified-ideograph relation
— which is enough to make characters sharing a semantic determinative adjacent,
and (b) a later GO/STOP decision on admitting an external IDS dataset, with a
license review by the existing audit and a pinned revision, written in the style
of `docs/BCIR_NATIVE_OBJECT_GATE.md` before any byte of it is read.

## 8. Replacing the host tables, and putting the version into every digest

[UC-7](UNICODE_LANGREF.md#11-packaged-training-tables) packages the sparse
UC-4 engine inputs from the same verified source read that publishes the
Latin generation. The generated `unicode_tables.py` pins the payload,
the generation and the ordered manifests. The wheel also includes the
JSON data and notice. On first use `unicode_normalize.py` verifies the
pins before constructing immutable tables. Only the offline builder needs
the source tree. All consumers use one implementation under `bcir/`.

- `bcir.byte_bpe.v2` records `NFC+LF@<ucd_version>:<generation digest>`.
  Legacy v1 loads as unversioned, preserves its JSON and can decode
  existing IDs. Encoding and training joins require matching v2 pins.
  The BCIRQ8 lab header hashes the exact canonical tokenizer file;
  the token source hashes canonical JSON plus LF (SLM_ROADMAP §3.1).
  The record interface and alignment contract remain SLM-1 work.
- `bcir.prepared_corpus.v2` includes the same normalization identity in
  the report and in `DataPreparationSpec.digest`. The corpus address
  binds that policy even when the cleaned document bytes do not change.
- The embedding-set schema stays v1. Rebuild older lexical sets for revision
  2. A revision mismatch forbids vector reuse and query projection.

## 9. What this roadmap refuses to claim

- That UC-4 changes existing content addresses. The shared engine uses
  Unicode 17.0; UC-7 versions the three consumers in §2.1.
- That vendored sizes, character totals, or block ranges quoted here are facts.
  They are expectations that the pin gate asserts; the gate's output is the fact.
- That any engine is fast. The engines are oracles, gated for correctness against
  the standard's own tests; a C twin is written when a C consumer exists and is
  gated by parity, and no timing is quoted until it is measured with provenance.
- That stroke sequences or ideographic structure are available from the UCD. They
  are not (§7.4).
- That `training/formats/` is open as a *subject*. Its data half opens under this
  roadmap; its lesson half stays on the subject ladder until the three-condition
  gate of `training/ROADMAP.md` is met for lessons, which this roadmap advances
  (the references are inventoried and pinned by UC-1) but does not complete.

## 10. The build slices

One gateable slice per commit in #846, id in the commit, RED before GREEN, a fault entry in
`tools/testing/faults/training-unicode.json` per new check, exact gate output
in the PR body. Every check group below must be registered when implemented in
`verify_unicode.py`, listed in the gates section of `UNICODE_LANGREF.md` (the
normative document UC-1 opens, §5.5; its §16 follows `TRAINING_LANGREF.md`
§16), and reconciled both ways by `verify_unicode_langref.py` — the
`check_check_groups` discipline `verify_langref.py` already enforces for the
chunk table.

### UC-1 — admit one source profile at a time

**UC-1a · blocks (implemented).** Verify the reviewed 17.0.0 bytes, parse
the ranges, publish a declared catalog and answer the first and last point
of every range plus intervening gaps. See [commands and contract](UNICODE_LANGREF.md).
*Gates:* `pins`, `ranges`, `block-catalog` and `langref`. Corrupt a byte,
admit an incomplete range, drop an endpoint, interleave files or misstate a
column role: each must fail its own check. The chunk gate must still pass.
No IF branch dependency, native codec, tokenizer change or UCD-wide claim.

**UC-1b · character inputs (implemented).** Verify the full upstream digest of
headerless UnicodeData after joining the five line-aligned parts; validate its
15 fields and explicit keys. Verify the DerivedAge header, default, release
set, non-overlap and coverage of those keys. *Gates:* `character-pins`,
`unicode-data`, `ages`, `langref`. A moved partition boundary, stale release
with a matching digest, invalid field, missing age or overlap must fail.
See the [source contract](UNICODE_LANGREF.md). *Depends on:* UC-1a.

### UC-2 — line grammars and the character record

**UC-2a · range expansion (implemented).** `ucd.expanded_rows` streams
299,382 base points, including surrogate and private-use ranges. The
`expansion` gate checks adjacent, strictly ordered First/Last pairs, their
labels and properties, every key and age against DerivedAge minus the 66
noncharacters, and the [field digest](UNICODE_LANGREF.md#12-base-code-points).
Eligibility under §5.2 remains a separate step. *Depends on:* UC-1b.

**UC-2b.1 · aliases (implemented).** The [alias index](UNICODE_LANGREF.md#13-alias-lookup)
preserves preferred spellings, alternative names, numeric combining classes
and ordered typed name lists. The `alias-pins` and `aliases` gates check
admission, collisions within each property, every lookup and the digest.
*Depends on:* UC-2a for the source checks.

**UC-2b.2 · scripts (implemented).** The [script index](UNICODE_LANGREF.md#14-script-lookup)
resolves Script and Script_Extensions separately through the Script aliases.
The `script-pins` and `scripts` gates verify both inputs, strict sets,
cross-range consistency, equality of explicit coverage with UnicodeData
excluding Cs and Co, and every lookup including gaps. *Depends on:* UC-2b.1.

**UC-2b.3 · derived core properties (implemented).** The [core index](UNICODE_LANGREF.md#15-derived-core-properties)
combines 19 binary flags and the independent InCB value at each point.
The `core-pins` and `core` gates check partitioning, property-scoped
overlap, flags on reserved positions and a full-domain digest. *Depends on:*
UC-2b.1 for aliases and UC-2a for the independent character coverage check.

**UC-2b.4 · PropList (implemented).** The [PropList index](UNICODE_LANGREF.md#16-proplist)
returns 38 independent flags over 122,697 points. The `proplist-pins` and
`proplist` gates check the source, property aliases, endpoints, overlaps,
false defaults, both whitespace flags and the full lookup digest. Preserve
reserved positions and noncharacters without inferring assignment.
*Depends on:* UC-2b.1 for aliases and UC-2a for the base point stream.

**UC-2b.5 · case data (implemented).** The [case index](UNICODE_LANGREF.md#17-case-data)
preserves 1,618 folding rows and 119 special casing rows, including repeated
keys, empty mappings and conditional alternatives. The `case-pins` and `case`
gates verify exact sources, grammar, all referenced characters, simple
mapping agreement and a complete replay. *Depends on:* UC-2a.

**UC-2b · Latin character record join (implemented).** The
[record contract](UNICODE_LANGREF.md#4-latin-character-records) makes
`fetch.latin_records()` the input for later slices. Expand UnicodeData
and apply §5.2 eligibility to the §7 block list. Join by code point, keeping
aliases, scripts, property defaults, rational values and all case alternatives.
The 2,285 records contain 29 distinct (script, general category) pairs.

*Gate:* `grammar` checks rehashed malformed input through the public join,
including an unmatched First past the last selected block. `records` checks
membership and age independently, replays every field and runs §3.2.
*RED:* drop controls, lose a conditional mapping or empty the host comparison.
*Depends on:* UC-1a, UC-2a and UC-2b.1 through UC-2b.5.

### UC-3 — the character table and its generation

**UC-3a · declared table and ordered catalog (implemented).**
[Build and query](UNICODE_LANGREF.md#5-character-table-and-ordered-catalog)
2,285 canonical rows in 16 files. The filtered count for primary Latin
script and Lu is 350 across seven blocks. Unfiltered groups use statistics;
filtered groups use postings.

*Gates:* `schema` reconciles the projection, JSON twin and release vocabulary
and rejects malformed rows. `character-order` verifies numeric order within
and across files, locator identity and incompatible declarations. `build`
rebuilds the catalog twice, then compares every row, all postings and numeric
summaries, filtered groups, empty selections, nulls and CLI pages to a full
scan. Verify the existing chunk publication ID, plan baseline and
`verify_database.py`. *RED:* sorting the display labels places U+10000
before U+FFFD. *Depends on:* UC-2.

**UC-3b · profile-bound generation (implemented).** The original generation
`g-ed4dcc5d97f5f791` remains readable after UC-6b. Use [the generation CLI](UNICODE_LANGREF.md#6-profile-bound-generations).
*Gate:* `generation` rebuilds from a second root, changes one pin date,
interrupts publication and resumes a query across a successful retry.
It checks old-ID replay, refuses stale or incomplete artifacts and preserves
chunk identities. *RED:* the old publisher reuses the ID when only
`extra` changes. *Depends on:* UC-3a.

### UC-4 — UAX #15 normalization

**Implemented on #846.** The [normalization contract](UNICODE_LANGREF.md#7-normalization-and-folding)
is independent of the UC-3b Latin generation. `normalization-pins` verifies
the three new inputs and notice. `normalize` checks all 400,680 identities
from the six test parts and 4,379,912 more outside Part 1. The stable
through-14.0 overlap yields 1,524,756 comparisons and no exceptions.

`bcir/hosted/training/unicode_normalize.py` — the one UAX #15 implementation,
under `bcir/` because two `bcir/hosted` sites need it and `bcir/` may not
import `training/` (§8) — with `training/tools/unicode/normalize.py` as the
table builder and gate owner importing it; the quick-check fast path verified
against the full algorithm, the `NormalizationTest.txt` gate, the `unicodedata`
differential for normalization, and case folding — full folding from
`CaseFolding.txt` and `NFKC_Casefold` from `DerivedNormalizationProps.txt`.
UC-6b uses NFC after IDNA mapping. UC-7 lexical processing uses NFKC then
full folding; it does not delete default ignorables via `NFKC_Casefold`.

*Gate:* check group `normalize` — every test line, all four forms, all implied
identities; the Part-1 invariant walk over the whole admitted repertoire;
agreement with the host on the ≤ 14.0 overlap with the pinned exception list
non-empty-or-explained. *RED:* drop the composition exclusions. *Depends on:*
UC-2.

### UC-5 — UTS #10 collation

**Implemented on #846.** [Default collation](UNICODE_LANGREF.md#8-default-collation)
adds three numeric columns and one indexed flag. The `latin-v2` generation
`g-19e012f4af1037be` binds all nine source receipts. `collation-pins`
checks the ZIP and extracted sources. `collate` checks 437,928 consecutive
pairs. `build` checks the extrema of all 1,265 numeric primary groups against
complete primary keys, including ties with different expansions.

`collate.py` (§6.2): the `allkeys.txt` grammar, collation elements with
contractions and expansions, sort keys under both variable-weighting options,
implicit weights, and the `uca_*` columns written into the table by
`build_unicode.py`.

*Gate:* check group `collate` — both SHORT conformance files, every line;
`ORDER BY uca_primary` never inverts the level-1 order of the full key on any
admitted pair (a coarsening, §5.2, never a contradiction); a pinned-value
witness for one ideograph's implicit elements (U+4E00 →
`[FB40.0020.0002][CE00.0000.0000]`), plus specific witnesses for every
other implicit family. Full Han ordering is UC-10's. *RED:* swap level-2 and
level-3 weights — the shifted suite detects an inversion; drop the
`*` marker from the grammar — the first variable entry is refused;
shift the core-Han base to `0xFB41` — the pinned witness fires (the ordering
test alone cannot see a uniform shift, which is why the witness exists).
*Depends on:* UC-3, UC-4.

### UC-6 — UTS #39 and UTS #46, with Punycode

**UC-6a implemented on #846:** `security.py` (§6.3) and `latin-v3`
(`g-5ebc6830e8de871c`) with 2,004 classes across 2,285 rows. The
`security-pins` and `security` gates reconcile the five inputs, check every
mapping, all 77 intentional pairs, class minima, negative identifiers and
all six levels. *RED:* omit the final NFD (U+320E), retain an ignorable,
or accept a digit first. Replay v1 and v2 with their original digests.

**UC-6b implemented on #846:** [IDNA and Punycode](UNICODE_LANGREF.md#10-idna-and-punycode)
with the status index and projected mapping in `latin-v4` (`g-79ef3ca326b15891`).
The three earlier snapshots remain readable against their original digests.

*Placement (2026-11-08).* The interface phase's protocol code needs UTS #46 and Punycode IR-side
(`docs/BCIR_INTERFACE_PHASE_ROADMAP.md` §2): domain names in X.509, DNS, HTTP and TLS. So the
algorithm lives beside UC-4's, in `bcir/hosted/training/unicode_idna.py`, for the same reason
(§8). `idna.py` stays the table builder and gate owner that imports it, as `normalize.py` is for
UC-4, and the catalog columns stay corpus-side.

*Gates:* `idna-pins`, `punycode` and `idna` (§6.4). *RED:* accept a leading
mark, use transitional mappings, ignore Bidi or allow a 64-byte label.
*Depends on:* UC-3, UC-4.

### UC-7 — replacing the host tables

**Implemented on #846.** See [the package contract](UNICODE_LANGREF.md#11-packaged-training-tables).
`training-imports` enforces the differential boundary, `training-tables`
checks the generation and generated bytes, and `training-text` checks
the migrated consumers. Quick and installed-wheel witnesses pin the
fixture corpus, policy and tokenizer digests. UC-8a adds the record stream.

*Payoff:* the same corpus normalizes to the same bytes on 3.11 and 3.12, and
every digest says which tables did it.
*Gate:* a fixture corpus's content address equals a digest pinned in the
repository, asserted in both the python-floor job (3.11, tables 14.0) and the
host-portability job (3.12, tables 15.0) — two interpreters with different
`unidata_version` reaching one pinned digest; the import witness; a v1
tokenizer JSON still loads as v1 and is reported as unversioned; the
generated package binds the full generation digest and matches a fresh rebuild. *RED:* put `import
unicodedata` back in `data.py` — the witness fires; regenerate the tables from
a different generation — the digest gate fires. *Depends on:* UC-4, which
owns casefold and `NFKC_Casefold` alongside normalization (the case files are
records from UC-2).

### UC-8 — the DER record, and UAX #29

**UC-8a implemented.** The [DER stream](UNICODE_LANGREF.md#12-der-character-records)
reconstructs every column in `latin-v5`. Its generation pin changes from
v4 even though the catalog bytes are identical.

**UC-8b implemented.** [Default boundaries](UNICODE_LANGREF.md#13-grapheme-and-word-boundaries)
pass all 766 grapheme and 1,944 word vectors, with 11,243 scalar splits
and 17,346 byte splits. The installed engine returns both offsets.
SLM-1 owns alignment across normalization and the join to token IDs.

`bcir/asn1/BCIR-Unicode.asn1` and `unicode_record.py` (the sketch in
SLM_ROADMAP §3.2, made exact), `records.der` in the generation, the A1–A5
gates and R24 static rules; `segment.py` with the grapheme and word break
gates.

*Gate:* check group `records-der` — DER re-encodes byte-identically; BER
decodes; `row == row_of(decode(records.der)[i])` for every row under the
declared projection (§5.1); the X.680 source
compiles byte-identical to the hand-bound module; check group `segment` —
every `GraphemeBreakTest`/`WordBreakTest` line. *RED:* reorder two
components; drop rule GB9. *Depends on:* UC-3 (rows), UC-5, UC-6 (fields).

### UC-9 — the script stages

**Greek complete.** The [named profile](UNICODE_LANGREF.md#14-uc-9-greek)
adds 517 assigned records from four Greek blocks. Its 75,052-byte manifest
has 2,623 populated cells across 171 column pairs out of a 6,809-cell
cross product. The [study](tools/slm/UC9_RESULTS.md) compares the frozen
catalog and documents the Grek records in other blocks left for UC-11.

**Cyrillic complete.** The [Cyrillic profile](UNICODE_LANGREF.md#141-uc-9-cyrillic)
adds 506 records, including two inherited marks. Its 87,648-byte
manifest holds 2,940 populated cells of 8,140 possible in 171 joint
tables. The [transfer study](tools/slm/UC9_CYRILLIC.md) preserves both
earlier catalogs and repeats the frozen reader, mixed-script and
source-span checks. With 3,308 rows in 428,074 DER bytes, the remaining
capacity is 788 records and 620,502 bytes.

**Armenian complete.** The [Armenian profile](UNICODE_LANGREF.md#142-uc-9-armenian)
adds 91 records. Its 89,879-byte manifest records 3,038 populated
cells of 8,499 possible in 171 joint tables. Its 3,399 DER records
occupy 439,033 bytes. Five Armenian ligatures await Alphabetic
Presentation Forms. Preserve the distinction between simple casing,
full expansions and original source bytes.

**Georgian complete.** The [Georgian profile](UNICODE_LANGREF.md#143-uc-9-georgian)
adds 174 assigned records. Its 94,754-byte manifest records 3,141
populated cells of 8,974 possible in 171 joint tables. Its 3,573 DER
records occupy 460,328 bytes. Keep all five generations for the
[frozen transfer comparison](tools/slm/UC9_ARMENIAN_GEORGIAN.md).

**Hebrew complete.** The [Hebrew profile](UNICODE_LANGREF.md#144-uc-9-hebrew)
adds 88 rows. Its 96,638-byte catalog manifest records 3,220 of 9,225
possible joint cells. The 3,661 records occupy 470,277 DER bytes. Test
display order with both Unicode 17 bidi suites. Preserve UTF-8 positions
when the visual permutation moves combining marks or mirrors glyphs.

**Arabic complete.** The [Arabic profile](UNICODE_LANGREF.md#145-uc-9-arabic)
adds 1,404 records in eight blocks. Its 120,892-byte manifest records
3,772 of 11,291 possible joint cells. The 5,065 records occupy 676,448
DER bytes in two tables under one digest. The [frozen replay](tools/slm/UC9_HEBREW_ARABIC.md)
checks both stages against all five previous controls.

**Syriac complete.** The [Syriac profile](UNICODE_LANGREF.md#146-uc-9-syriac)
adds 88 records across Syriac and Syriac Supplement. Its 124,100-byte
manifest records 3,849 of 11,691 possible joint cells. The 5,153 records
occupy 686,662 DER bytes. The [comparison](tools/slm/UC9_SYRIAC.md)
preserves all seven control catalogs, the reader and logical citations.

**Thaana complete.** The [Thaana profile](UNICODE_LANGREF.md#147-uc-9-thaana)
adds 39 letters, ten vowel signs and sukun. The manifest takes 125,635
bytes and records 3,891 of 11,970 possible joint cells. The two DER
tables occupy 692,229 bytes. [The study](tools/slm/UC9_THAANA.md)
compares all eight earlier generations and trains separate SLM-7 models.

**NKo complete.** The [NKo profile](UNICODE_LANGREF.md#148-uc-9-nko)
brings the catalog to 5,265 rows. Its 127,327-byte manifest records
3,961 of 12,251 possible joint cells. The two DER tables use 699,064
bytes. [The study](tools/slm/UC9_NKO.md) checks native digits,
tone order and literal citations across ten generations.

**Devanagari complete.** The [three blocks](UNICODE_LANGREF.md#149-uc-9-devanagari)
bring the catalog to 5,435 records. The 132,889-byte manifest contains
4,109 of 12,935 joint cells. The DER tables use 719,469 bytes.
[The study](tools/slm/UC9_DEVANAGARI.md) checks composition exclusions,
nukta order, conjuncts and citations across eleven generations.

**Bengali complete.** The [Bengali profile](UNICODE_LANGREF.md#1410-uc-9-bengali)
reaches 5,531 rows. The manifest takes 134,792 bytes and records 4,189
of 13,224 joint cells. The DER tables use 730,503 bytes. [The study](tools/slm/UC9_BENGALI.md)
checks two-part vowels, conjuncts, nukta and source bytes across twelve profiles.

**Gurmukhi complete.** The [Gurmukhi profile](UNICODE_LANGREF.md#1411-uc-9-gurmukhi)
has 5,611 records. The 136,563-byte manifest records 4,253 of 13,515
joint cells. DER takes 739,592 bytes. [The study](tools/slm/UC9_GURMUKHI.md)
checks nukta, addak, virama, vowel signs and source spans across thirteen profiles.

**Gujarati complete.** The [Gujarati profile](UNICODE_LANGREF.md#1412-uc-9-gujarati)
has 5,702 records. The 138,387-byte manifest records 4,321 of 13,808
joint cells. DER takes 749,920 bytes. [The study](tools/slm/UC9_GUJARATI.md)
checks mark order, conjuncts, vowel signs, digits and citations across fourteen profiles.

**Odia complete.** The [Odia profile](UNICODE_LANGREF.md#1413-uc-9-odia)
has 5,793 records. The 140,128-byte manifest records 4,390 of 14,103
joint cells. DER takes 760,108 bytes. [The study](tools/slm/UC9_ODIA.md)
checks split vowels, nukta, conjuncts, fractions and citations across fifteen profiles.

**Tamil complete.** The [Tamil profile](UNICODE_LANGREF.md#1414-uc-9-tamil)
has 5,865 records. The 141,878-byte manifest records 4,458 of 14,400
joint cells. DER takes 768,134 bytes. [The study](tools/slm/UC9_TAMIL.md)
checks pulli, split vowels, numbers and citations across sixteen profiles.

**Telugu complete.** The [Telugu profile](UNICODE_LANGREF.md#1415-uc-9-telugu)
has 5,966 records. The 144,036-byte manifest records 4,550 of 14,860
joint cells. DER takes 779,768 bytes. [The study](tools/slm/UC9_TELUGU.md)
checks split AI, length marks, conjuncts, fraction digits and cited bytes.

**Kannada complete.** The [Kannada profile](UNICODE_LANGREF.md#1416-uc-9-kannada)
has 6,058 records. The 145,872-byte manifest records 4,621 of 15,163
joint cells. DER takes 790,210 bytes. [The study](tools/slm/UC9_KANNADA.md)
checks recursive OO, virama, reordered marks, digits and source ranges.

**Malayalam complete.** The [Malayalam profile](UNICODE_LANGREF.md#1417-uc-9-malayalam)
has 6,176 records. The 147,810-byte manifest records 4,692 of 15,468
joint cells. DER takes 804,062 bytes. The [study](tools/slm/UC9_MALAYALAM.md)
binds two source revisions on each of nineteen profiles to knowledge epochs.

**Sinhala complete.** [Both blocks](UNICODE_LANGREF.md#1418-uc-9-sinhala) bring
the catalog to 6,287 records. The 151,167-byte manifest records 4,770 of
15,913 joint cells. The [study](tools/slm/UC9_SINHALA.md) checks 3,481 virama
sequences and covers 2,560 epoch-bound requests with Python and C.

**Thai complete.** [The Thai block](UNICODE_LANGREF.md#1419-uc-9-thai) brings
the catalog to 6,374 records. The 152,818-byte manifest records 4,831
of 16,223 joint cells. The [study](tools/slm/UC9_THAI.md) checks mark
order, preposed vowels, literal citations and 2,688 batch members.

**Lao complete.** [Lao](UNICODE_LANGREF.md#1420-uc-9-lao) brings
the catalog to 6,457 rows and 58 blocks. The 154,475-byte manifest
records 4,893 of 16,535 joint cells. The [join study](tools/slm/UC9_LAO.md)
checks 30 keys, paired revisions and rejection of unsupported roles.

**Tibetan complete.** [Tibetan](UNICODE_LANGREF.md#1421-uc-9-tibetan)
brings the catalog to 6,668 rows and 59 blocks. The 157,423-byte
manifest records 4,996 of 16,849 joint cells. [AIS-5](tools/slm/UC9_TIBETAN.md)
checks fused text against the pinned scalar oracles for 23 profiles.

**[Hangul storage](UNICODE_LANGREF.md#1422-uc-9-hangul-storage) complete.**
The new root holds 18,291 records in five bounded tables. Six single-table
and seventeen two-page generations retain their exact DER bytes and primary
keys. Global row ordinals apply only inside their generation.

**[Hangul](UNICODE_LANGREF.md#1423-uc-9-hangul) complete.** All 11,172
modern syllables and 451 Jamo use the same generation. The
[study](tools/slm/UC9_HANGUL.md) checks canonical retrieval, pinned
training splits and scalar parity across 24 profiles. Measure the
[system baseline](../docs/BCIR_UNICODE_DATABASE_SLM_ROADMAP.md#4-model-selection-and-the-next-handoff)
before UC-10.

*Gate:* the same battery over the larger admitted set; the manifest-size
measurement recorded in the slice's PR (class `wall`, indicative). *RED:* the
existing faults, re-run — a fault that stopped biting on the larger repertoire
is the finding (`tools/testing/faults/README.md`). *Depends on:* UC-8.

### UC-10 — Han

Unihan ingest (two files, unzipped, each under the scanner's caps),
`CJKRadicals.txt` and `EquivalentUnifiedIdeograph.txt`, the `han_*` columns,
implicit collation weights over the whole repertoire, the two deterministic
providers (`unicode-stroke-v1` over radical/residual/total strokes and their
one-hot structure; `unicode-radical-v1` over the radical and the equivalent
unified ideograph relation), the sharding of sets above 65536 rows, and the
measurement of every catalog ceiling §5.3 names.

*Payoff:* the "final boss" is data, and the data is in.
*Gate:* the full `CollationTest_NON_IGNORABLE.txt` and `CollationTest_SHIFTED.txt`
(§3.1), every line, with an anti-vacuity floor of at least one line per
implicit-weight bucket of §6.2 (core Han, other Han, Tangut, Nushu, Khitan,
unassigned); `han_radical` and strokes agree with Unihan for every ideograph;
`numeric_num`/`numeric_den` agree with `DerivedNumericValues.txt` for every
numeric ideograph; every shard ≤ 65536 rows and bound by ids-in-order; the
pinned Extension J block is present; the ceilings are measured and under.
*RED:* offset one shard's base; set the extension-block base to `0xFB40` —
Extension A then sorts before the URO and the ordering gate fires at the first
Extension A line; drop the implicit weight for the extension blocks. *Depends
on:* UC-9.

### UC-11 — the rest of 17.0, the LangRef, and the subject question

Every remaining block (the four scripts new in 17.0, the emoji additions),
the pinned total from the release matching the row count, `UNICODE_LANGREF.md`
extended from blocks to the whole repertoire with `verify_unicode_langref.py` reconciling roles ×
operators, binary formats, artifact names, schema ids, gate names and check
groups both ways, and a written note to `training/ROADMAP.md` on whether the
`formats/` *lesson* half opens now that its references are inventoried and
pinned.

*Gate:* the whole repertoire under every suite; the LangRef gate green;
`check_check_groups` both ways. *RED:* register a check group the LangRef
does not list. *Depends on:* UC-10.

## 11. CI wiring and the gate battery

| Gate | Job | Flag |
|---|---|---|
| `training/tools/unicode/verify_unicode.py` | `training-llvm` (beside `verify_database.py`) and `host-portability` (both OSes) | none needed — no native kernel until UC-10's sets, then `--require-native` where the job installs a compiler |
| `training/tools/unicode/verify_unicode_langref.py` | `langref` group within the offline gate on all the above jobs and native ARM | also runnable separately |
| the `unicodedata` differential | `records` and `normalize` in every Unicode gate, including the 3.12 and 3.15 portability matrix; also run locally on the 3.11 floor | — |
| `python -m bcir.tests.run_all` witnesses (import law, record-module A1–A5, layout literal witness) | the oracle shards | — |
| RED sweep | local before every PR, `tools/testing/red_sweep.py --faults tools/testing/faults/training-unicode.json`, output in the PR body | — |

For isolated fault runs, `verify_unicode.py --group NAME` selects exactly
one registered witness. Establish a clean full control and a clean control
for each selected group before using `red_sweep.Sweep` with that group.
The default command and all CI jobs run every group.

Local runs stay bounded: two workers, heavy gates serialized. The Han stage's
build is the one step that may be slow; it is measured, and the measurement is
labeled `wall`.

# Unicode database reference — UC-1a through UC-9 Lao

Normative for the **blocks** catalog and the **characters**, **aliases**,
**scripts**, **core**, **proplist** and **case** profiles, including their
[Latin character join](#4-latin-character-records),
[ordered character catalog](#5-character-table-and-ordered-catalog) and
[profile-bound generations](#6-profile-bound-generations), and for
[normalization](#7-normalization-and-folding), [collation](#8-default-collation),
[identifier security](#9-confusables-and-identifiers), [IDNA](#10-idna-and-punycode),
[packaged training tables](#11-packaged-training-tables),
[DER character records](#12-der-character-records) and
[segmentation](#13-grapheme-and-word-boundaries).
The [Unicode roadmap](UNICODE_ROADMAP.md)
specifies future profiles. [The database reference](TRAINING_LANGREF.md)
governs the shared planner, predicates and sidecar formats.

## 1. Inputs

The [blocks](formats/unicode/ucd/17.0.0/PINS.json),
[characters](formats/unicode/ucd/characters/17.0.0/PINS.json),
[aliases](formats/unicode/ucd/aliases/17.0.0/PINS.json),
[scripts](formats/unicode/ucd/scripts/17.0.0/PINS.json),
[core](formats/unicode/ucd/core/17.0.0/PINS.json),
[proplist](formats/unicode/ucd/proplist/17.0.0/PINS.json),
[case](formats/unicode/ucd/case/17.0.0/PINS.json),
[normalization](formats/unicode/ucd/normalization/17.0.0/PINS.json),
[collation](formats/unicode/uca/17.0.0/PINS.json),
[security](formats/unicode/security/17.0.0/PINS.json),
[idna](formats/unicode/idna/17.0.0/PINS.json),
[rtl](formats/unicode/ucd/rtl/17.0.0/PINS.json) and
[segment](formats/unicode/ucd/segment/17.0.0/PINS.json) manifests
fix separate inventories, release URLs, sizes, SHA-256 values and pin dates.
Each profile includes the same [Unicode-3.0 notice](formats/unicode/ucd/17.0.0/LICENSE).
Retain it with copies. Limits below are in bytes per logical input.

| Profile | File | Version or notice | Bytes | Limit |
|---|---|---|---:|---:|
| rtl | ArabicShaping.txt | 17.0.0 | 41441 | 49152 |
| rtl | BidiBrackets.txt | 17.0.0 | 8891 | 12288 |
| rtl | BidiCharacterTest.txt | 17.0.0 | 6880771 | 7340032 |
| rtl | BidiMirroring.txt | 17.0.0 | 26827 | 32768 |
| rtl | BidiTest.txt | 17.0.0 | 7959988 | 8388608 |
| rtl | DerivedBidiClass.txt | 17.0.0 | 173433 | 196608 |
| rtl | LICENSE | Unicode-3.0 | 1995 | 32768 |
| blocks | Blocks.txt | 17.0.0 | 11663 | 32768 |
| blocks | LICENSE | Unicode-3.0 | 1995 | 32768 |
| characters | DerivedAge.txt | 17.0.0 | 138286 | 163840 |
| characters | LICENSE | Unicode-3.0 | 1995 | 32768 |
| characters | UnicodeData.txt | 17.0.0 | 2198209 | 2359296 |
| aliases | LICENSE | Unicode-3.0 | 1995 | 32768 |
| aliases | NameAliases.txt | 17.0.0 | 16714 | 24576 |
| aliases | PropertyAliases.txt | 17.0.0 | 9619 | 16384 |
| aliases | PropertyValueAliases.txt | 17.0.0 | 81858 | 98304 |
| scripts | LICENSE | Unicode-3.0 | 1995 | 32768 |
| scripts | ScriptExtensions.txt | 17.0.0 | 20707 | 32768 |
| scripts | Scripts.txt | 17.0.0 | 192460 | 212992 |
| core | DerivedCoreProperties.txt | 17.0.0 | 1134783 | 1179648 |
| core | LICENSE | Unicode-3.0 | 1995 | 32768 |
| proplist | LICENSE | Unicode-3.0 | 1995 | 32768 |
| proplist | PropList.txt | 17.0.0 | 145465 | 163840 |
| case | CaseFolding.txt | 17.0.0 | 87539 | 98304 |
| case | LICENSE | Unicode-3.0 | 1995 | 32768 |
| case | SpecialCasing.txt | 17.0.0 | 17049 | 24576 |
| normalization | CompositionExclusions.txt | 17.0.0 | 9007 | 16384 |
| normalization | DerivedNormalizationProps.txt | 17.0.0 | 1377582 | 1441792 |
| normalization | LICENSE | Unicode-3.0 | 1995 | 32768 |
| normalization | NormalizationTest.txt | 17.0.0 | 2827429 | 3145728 |
| collation | CollationTest_NON_IGNORABLE_SHORT.txt | 17.0.0 | 2263480 | 2621440 |
| collation | CollationTest_SHIFTED_SHORT.txt | 17.0.0 | 2503412 | 2621440 |
| collation | LICENSE | Unicode-3.0 | 1995 | 32768 |
| collation | allkeys.txt | 17.0.0 | 2304434 | 2359296 |
| security | IdentifierStatus.txt | 17.0.0 | 147969 | 163840 |
| security | IdentifierType.txt | 17.0.0 | 527366 | 557056 |
| security | LICENSE | Unicode-3.0 | 1995 | 32768 |
| security | confusables.txt | 17.0.0 | 745683 | 786432 |
| security | confusablesSummary.txt | 17.0.0 | 754370 | 786432 |
| security | intentional.txt | 17.0.0 | 6569 | 8192 |
| idna | DerivedJoiningType.txt | 17.0.0 | 40635 | 49152 |
| idna | IdnaMappingTable.txt | 17.0.0 | 787378 | 819200 |
| idna | IdnaTestV2.txt | 17.0.0 | 775973 | 819200 |
| idna | LICENSE | Unicode-3.0 | 1995 | 32768 |
| segment | GraphemeBreakProperty.txt | 17.0.0 | 99377 | 114688 |
| segment | GraphemeBreakTest.txt | 17.0.0 | 126570 | 147456 |
| segment | LICENSE | Unicode-3.0 | 1995 | 32768 |
| segment | WordBreakProperty.txt | 17.0.0 | 114445 | 131072 |
| segment | WordBreakTest.txt | 17.0.0 | 322136 | 360448 |
| segment | emoji-data.txt | 17.0.0 | 107324 | 131072 |

Run from the repository root. All commands except the optional reproduction
read local files only. Each output must be a fresh directory.

```sh
python3 training/tools/unicode/fetch.py
python3 training/tools/unicode/fetch.py --profile characters
python3 training/tools/unicode/fetch.py --profile aliases
python3 training/tools/unicode/fetch.py --profile scripts
python3 training/tools/unicode/fetch.py --profile core
python3 training/tools/unicode/fetch.py --profile proplist
python3 training/tools/unicode/fetch.py --profile case
python3 training/tools/unicode/fetch.py --profile normalization
python3 training/tools/unicode/fetch.py --profile collation
python3 training/tools/unicode/fetch.py --profile security
python3 training/tools/unicode/fetch.py --profile idna
python3 training/tools/unicode/fetch.py --profile segment
python3 training/tools/unicode/fetch.py --profile rtl
python3 training/tools/unicode/blocks.py --out build/training/blocks --lookup U+0041 --lookup U+2FE0
python3 training/tools/unicode/verify_unicode.py
# Optional: reproduce the reviewed bytes without changing the tracked pins.
python3 training/tools/unicode/fetch.py --fetch build/training/ucd-reproduction
python3 training/tools/unicode/fetch.py --profile characters --fetch build/training/characters-reproduction
python3 training/tools/unicode/fetch.py --profile aliases --fetch build/training/aliases-reproduction
python3 training/tools/unicode/fetch.py --profile scripts --fetch build/training/scripts-reproduction
python3 training/tools/unicode/fetch.py --profile core --fetch build/training/core-reproduction
python3 training/tools/unicode/fetch.py --profile proplist --fetch build/training/proplist-reproduction
python3 training/tools/unicode/fetch.py --profile case --fetch build/training/case-reproduction
python3 training/tools/unicode/fetch.py --profile normalization --fetch build/training/normalization-reproduction
python3 training/tools/unicode/fetch.py --profile collation --fetch build/training/uca-reproduction
python3 training/tools/unicode/fetch.py --profile security --fetch build/training/security-reproduction
python3 training/tools/unicode/fetch.py --profile idna --fetch build/training/idna-reproduction
python3 training/tools/unicode/fetch.py --profile segment --fetch build/training/segment-reproduction
```

The reviewed pin file is the trust root. Manifests are bounded to 32 KiB.
Use LF throughout. Unicode 17 BidiTest ends immediately after `# EOF`.
Preserve that exact suffix. Store BidiTest in 21 whole-line parts of
24,576 lines and BidiCharacterTest in 19 parts of 5,120 lines, with
a shorter final part in each. Verify the reassembled upstream bytes. Reject unknown or missing inputs, wrong
headers, byte drift, redirects and partial downloads. A changed upstream notice
requires review. Never regenerate expected hashes from the bytes under test.

### 1.1 Character source admission

The default remains `blocks`. For `characters`, store the headerless
`UnicodeData.txt` as five whole-line parts `UnicodeData-000.txt` through
`UnicodeData-004.txt`. Each is at most 512 KiB; each except the last is
8,192 lines, and the last has 1–8,192 lines. Join in filename order without
inserting separators. Verify the **original file's** length and hash before
parsing. Reproduction applies the same partition. The wire input and partition
are independent of the operating system and local Python Unicode version.

The [source reader](tools/unicode/ucd.py) checks the 17.0.0 profile:

- `UnicodeData.txt`: 40,575 explicit rows with 15 fields in ascending code
  point order. Check field grammars, mapping targets, decimal/digit consistency,
  fractions, combining-class limits and the empty ISO comment. Keep range
  markers in source form.
- `DerivedAge.txt`: require the release header and exactly one
  `@missing: 0000..10FFFF; Unassigned` directive. Accept only the profile's
  28 age values. Sort intervals across groups, reject overlaps and reversed
  endpoints, and require 1,815 explicit intervals covering 299,448 positions.
- Every UnicodeData point, including the interior of a range, must have an
  explicit age. Age also covers 66 noncharacters with no UnicodeData row.
  Neither source count is the number of encoded characters.

Use `fetch.verified(profile="characters")` to consume the same checked bytes.
The character profile does not publish an expanded table or change the
block catalog. Sections 2 and 3 apply to blocks only.

### 1.2 Base code points

Pass the returned files to `ucd.expanded_rows(files)`. Admission checks the
entire input first. The iterator yields one `BasePoint(point, source, age)`
per covered code point in numeric order. Each source retains its starting line,
inclusive bounds and fields 2–14 as bytes. A singleton keeps field 1 as
`name` (including `<control>`) and has no `stem`. A pair has a `stem` and
no `name`. Do not manufacture names from range labels.

Require an immediately adjacent `<stem, First>` and `<stem, Last>` with
identical nonempty stem and properties. All keys, including endpoints, must
increase strictly. Split each span at age boundaries: U+4DB5 has age 3.0
and U+4DB6 has age 13.0 within CJK Extension A. Never fill an age gap.

The 40,535 singletons and 20 pairs yield 299,382 points, including 2,048
surrogates and 137,468 private-use points. The [character filter](UNICODE_ROADMAP.md)
in §5.2 applies later. For the verification digest only, join the uppercase
hex point (minimum four digits), name, stem, fields 2–14 and age with ASCII
semicolons, using empty bytes for absent values and LF after every row.
SHA-256: `029e7671b6f925d3b20f717cf51a9684776a99d379a30a09d1edfe49b96d3e98`.

### 1.3 Alias lookup

From `training/tools/unicode/`, the [alias reader](tools/unicode/aliases.py)
builds a read-only index from the same bytes that passed offline admission:

```python
import aliases, fetch

_, files = fetch.verified(profile="aliases")
index = aliases.parse(files)
assert index.property("space").short == "WSpace"
assert index.value("Bidi Class", "AL").long == "Arabic_Letter"
assert index.value("ccc", "AL").number == 228
assert index.value("lb", "AL").long == "Alphabetic"
assert index.name("line_feed").point == 10
assert len(index.names(10)) == 6
```

- **PropertyAliases:** 145 rows. Keep preferred short and long forms and
  every alternative. The two preferred forms can be identical.
- **PropertyValueAliases:** 1,194 rows under 99 declared short property
  names. Each spelling belongs to one row **within that property**. Keep
  `ccc`'s leading number (0–255) separate from the short and long names.
  Numeric lookup accepts unsigned decimal digits and an optional all-zero
  fraction. Age uses the release vocabulary plus `NA`. Comments including
  `@missing` do not create aliases or assign any property to a character.
- **NameAliases:** 481 rows for 388 scalar values, in source order. Keep
  every name and its type: abbreviation, alternate, control, correction or
  figment. A spelling identifies exactly one entry. This index covers
  formal aliases only. It does not replace primary names or generate names.

Queries use the ASCII subset of [UAX #44 §5.9](https://www.unicode.org/reports/tr44/tr44-36.html#Matching_Rules).
Symbolic keys ignore case, ASCII whitespace, underscores, hyphens and one
initial `is` when followed by more text. `lb=IS` is a value, not an empty
key. Character aliases ignore only hyphens between two alphanumerics
before dropping whitespace and underscores; case is insignificant. Reject
collisions across rows after matching. An unknown spelling returns `None`;
an in-range point with no aliases returns an empty tuple.
Malformed rows report the filename, one-based line and zero-based byte
position on the original line, including field padding.

The verification digest replays property, value and name rows in that
order from lookup results, retaining all source spellings and field order,
without padding or comments, with semicolons between fields and LF per row.
SHA-256: `77d87a639be5e810371ab100772e8878efaaec843f01bf77b5b5e66d33fca390`.

### 1.4 Script lookup

From `training/tools/unicode/`, load the [script index](tools/unicode/scripts.py)
with the pinned alias vocabulary. The result separates the single Script
value from the complete Script_Extensions set, represented as a sorted tuple
of unique short codes. For example:

```python
import fetch

index = fetch.script_index()
assert index.lookup(0x0041) == ("Latn", ("Latn",))
assert index.lookup(0x0342) == ("Zinh", ("Grek",))
assert index.lookup(0x30FC) == ("Zyyy", ("Hira", "Kana"))
assert index.lookup(0x0378) == ("Zzzz", ("Zzzz",))
```

Both source files require one release-specific `@missing` directive. Admit
uppercase hexadecimal keys or increasing inclusive ranges. Sort by numeric
start and reject overlaps across all groups within a file. Resolve both
files through the [Script value aliases](#13-alias-lookup) under `sc`:

- `Scripts.txt` uses one preferred long name. Its 2,287 ranges cover
  159,866 points with 174 values. The gate compares the keys with every
  expanded UnicodeData point except surrogates and private use. Gaps
  return Unknown (`Zzzz`), including those two categories.
- `ScriptExtensions.txt` uses preferred short names. The 206 intervals
  override 669 points with 118 distinct sets. An override replaces the
  default singleton, even when the override itself is a singleton (284
  points). The other 385 overrides have multiple members. Each point
  with a specific primary script must retain it in the set. Check every
  point: U+1133B and U+1133C share `Gran Taml` but have different primaries.
  Common, Inherited, Unknown and the unused `Hrkt` are not explicit members.

These are [Unicode 17 script properties](https://www.unicode.org/reports/tr24/tr24-39.html),
independent of block membership. No context-dependent script runs are inferred.
For verification, replay U+0000 through U+10FFFF in order as ASCII
`HEX;sc;scx` plus LF, uppercase hex padded to at least four digits and
single spaces between sorted members. SHA-256:
`a329409580187dd1b88eb0e9bb5df96b977b0c465173a802be35bfd4a5ac7e45`.

### 1.5 Derived core properties

Store `DerivedCoreProperties.txt` as four whole-line parts,
`DerivedCoreProperties-000.txt` through `DerivedCoreProperties-003.txt`, each
at most 512 KiB. The first three contain 4,096 lines each, the last 1,313.
Reassemble without separators and check the upstream byte count and SHA-256.
Reproduction must preserve the partition as well as the bytes.

From `training/tools/unicode/`, use the [core index](tools/unicode/core.py):

```python
import fetch

core = fetch.core_index()
assert "Alpha" in core.lookup(0x0041).flags
assert core.lookup(0x0915).incb == "Consonant"
assert core.lookup(0x094D).incb == "Linker"
assert core.lookup(0x200D).incb == "Extend"
assert core.lookup(0x0378) == ((), "None")
```

The 13,345 source rows use two grammars. A binary row gives a point or
inclusive range and a preferred long property name. Resolve the 19 flags
through the [alias vocabulary](#13-alias-lookup). Return all true short
names in ASCII order. Absent flags are false. An `InCB` row requires a
third field: `Linker` (20 points), `Consonant` (911) or `Extend` (2,217).
Require one `@missing: 0000..10FFFF; InCB; None` directive. The default is
the string `None`, never a binary flag. See [UAX #44 §5.3.1](https://www.unicode.org/reports/tr44/tr44-36.html#Derivation_InCB).

Reject overlapping ranges within a property, including across InCB values.
Different properties may overlap. The index combines their boundaries
into runs and returns all properties in one lookup. Of 163,568 points with
at least one flag, 3,769 are absent from UnicodeData and carry only `DI`
(Default_Ignorable_Code_Point). These positions do not create character rows.
For verification, replay all points in order as ASCII `HEX;flags;InCB` plus LF,
uppercase hex padded to at least four digits, one space between flags and
an empty field for no flags. SHA-256:
`e6107a472d67c12ed054b45e78fcaf6735e9ce57da9ea86fba2971653321c4a7`.

### 1.6 PropList

From `training/tools/unicode/`, use the [PropList index](tools/unicode/proplist.py)
for the 38 binary properties in [PropList.txt](formats/unicode/ucd/proplist/17.0.0/PropList.txt).
It returns a tuple of true short names in ASCII order. Omitted flags are
false. Keep these results separate from [derived core properties](#15-derived-core-properties).

```python
import fetch

props = fetch.proplist_index()
assert props.lookup(0x0020) == ("Pat_WS", "WSpace")
assert props.lookup(0x00A0) == ("WSpace",)
assert props.lookup(0x200E) == ("Bidi_C", "Pat_WS")
assert props.lookup(0x002D) == ("Dash", "Hyphen", "Pat_Syn")
assert props.lookup(0x0378) == ()
assert props.lookup(0x10FFFF) == ("NChar",)
```

Each of the 1,744 rows has an uppercase hexadecimal point or increasing
inclusive range, a semicolon and a preferred long property name from the
[alias index](#13-alias-lookup). Require both binary values in that property's
vocabulary. Reject a third field, an explicit `@missing` directive, an
out-of-profile name or overlap within one property. Different properties
can cover the same point. White_Space (`WSpace`, 25 points) and
Pattern_White_Space (`Pat_WS`, 11 points) are independent.

The 225,784 memberships cover 122,697 distinct points. Of these, 3,914
have no UnicodeData row: 3,769 with Other_Default_Ignorable_Code_Point
(`ODI`), 79 with Pattern_Syntax (`Pat_Syn`) and 66 noncharacters (`NChar`).
Keep these flags without creating character rows. For verification, replay
U+0000 through U+10FFFF as ASCII `HEX;flags` plus LF, uppercase hex padded
to at least four digits, a single space between flags and an empty field for
no flags. SHA-256:
`625356b4dcb390394ed7d8c23f18f1ccacd4fb12b17c5d33fe02ca6095a718a2`.

### 1.7 Case data

From `training/tools/unicode/`, use the [case index](tools/unicode/casing.py)
for explicit source rows. Lookups preserve each file's order for the given
key. An absent rule and a rule that deletes a character are distinct.

```python
import fetch

cases = fetch.case_index()
assert cases.lookup(0x1E9E).folds == (("F", (0x73, 0x73)), ("S", (0xDF,)))
assert cases.lookup(0x0049).folds == (("C", (0x69,)), ("T", (0x131,)))
assert cases.lookup(0x0307).special[1].conditions == ("tr", "After_I")
assert cases.lookup(0x0307).special[1].lower == ()
assert cases.lookup(0x0061) == ((), ())
```

The pinned 17.0.0 profile requires uppercase hexadecimal scalar values,
single spaces within sequences, `; ` between fields and a final semicolon.
Comments begin with `#`. Refuse duplicate rules, unknown statuses, malformed
conditions, surrogates and explicit defaults. Check every source and target
against the [base point stream](#12-base-code-points), excluding Cn, Cs and Co.
The two files reference 3,049 distinct characters, including 1,587 source keys.

- [CaseFolding.txt](formats/unicode/ucd/case/17.0.0/CaseFolding.txt):
  1,618 rows for 1,585 keys in numeric order. Preserve the status and mapping:
  1,481 common (C), 104 full (F), 31 simple (S), two Turkic (T). F has
  two or three targets; the others have one. The status sequences are C, F,
  F/S, C/T (U+0049) or F/T (U+0130). A Turkic alternative never replaces
  the ordinary mapping in the index.
- [SpecialCasing.txt](formats/unicode/ucd/case/17.0.0/SpecialCasing.txt):
  119 rows for 112 keys. Store lower, title, upper and the ordered condition
  tokens. The 103 unconditional rows have no condition field. The 16 others
  preserve the release's locale and context spellings, including negation.
  Only U+0307 has empty sequences: title and upper under `lt After_Soft_Dotted`,
  lower under `tr After_I` and `az After_I`. Compare all 158 one-point
  unconditional mappings to the respective UnicodeData simple mappings
  (an empty simple field means identity).

This is source lookup. String folding, default selection and evaluation of
context or locale are separate from admission. For the verification replay,
visit explicit keys numerically. Emit folding rows first, then special rows,
as ASCII `F;HEX;status;mapping` or `S;HEX;lower;title;upper;conditions`, each
followed by LF. Use at least four uppercase hex digits, single spaces between
sequence members or condition tokens, and empty fields for empty sequences
or no conditions. SHA-256:
`3c8a1d6de57d1d849cdb0717913fbafd8546cd59e1042f664cf8d792650400c2`.

## 2. Rows

One `bcir-training/unicode-block/v1` JSON object per explicit range, canonical
UTF-8 plus LF in `chunks/blocks.chunks.jsonl`. All fields are required and
non-null. The suffix is a database convention, not a lesson or tokenizer input.

| Column | Type | Role | Meaning |
|---|---|---|---|
| schema | string | structural | Row contract above |
| ucd_version | string | structural | 17.0.0 |
| record_id | string | key | U+ followed by the six-digit uppercase hexadecimal start |
| block_path | string | path | blocks/decimal-plane/six-digit-start |
| plane | string | indexed | Decimal string, no padding |
| first | integer | numeric | Inclusive start |
| last | integer | numeric | Inclusive end |
| name | string | text | Exact block name from the range line |

The 346 unique named ranges are increasing, disjoint, aligned to 16 positions
and each lies in one plane. They cover 303,808 **positions**. The exact
`@missing` directive declares `No_Block` for gaps; do not materialize gaps.
Look up integers in 0..0x10FFFF using `first <= point AND last >= point`;
zero matches returns None (CLI `No_Block`), one returns a row, more is an error.
U+0041 returns Basic Latin, U+2FE0 has no block. Surrogate code points are
legal lookup keys. Membership conveys neither assignment nor scalar validity.

## 3. Publication and replay

Build in a sibling staging directory and rename after writing the catalog,
notice and `manifest.json`. The `bcir-training/unicode-block-build/v1`
receipt names the pin, source, canonical row and catalog manifest digests,
license, release, row schema, count and publication ID. Preserve it separately:
`open_blocks` requires the caller's expected receipt and binds the bytes it
parses to that receipt. A receipt does not authenticate itself.

Use the declared table on both build and load. Within each file order keys
lexicographically; successive files in filename order must partition that
order. The catalog binds the row schema and declared columns; a chunk reader
must refuse it. Use the standard locator to materialize the matching row.
This is a single immutable build, not yet a multi-table generation or wire API.

## 4. Latin character records

From `training/tools/unicode/`, `fetch.latin_records()` verifies the seven profiles
once per call, sharing the admitted character bytes and alias vocabulary.
It returns a tuple of immutable [CharacterRecord](tools/unicode/records.py)
values in strictly increasing `unicode_row_sort_key(record) = (code_point,)`
order. Consumers use those records directly. No catalog or generation is
published by this operation.

| Block | Records |
|---|---:|
| Basic Latin | 128 |
| Latin-1 Supplement | 128 |
| Latin Extended-A | 128 |
| Latin Extended-B | 208 |
| Combining Diacritical Marks | 112 |
| Latin Extended Additional | 256 |
| General Punctuation | 111 |
| Currency Symbols | 34 |
| Letterlike Symbols | 80 |
| Number Forms | 60 |
| Arrows | 112 |
| Mathematical Operators | 256 |
| Box Drawing | 128 |
| Geometric Shapes | 96 |
| Miscellaneous Symbols | 256 |
| Dingbats | 192 |

These exact `Blocks.txt` names select 2,304 positions. Intersect them with
the expanded UnicodeData stream, excluding Cn, Cs and Co. The resulting
2,285 keys omit U+2065, U+20C2..20CF and U+218C..218F. Property flags at
reserved positions do not confer assignment. The 753 Latin, 1,417 Common,
114 Inherited and one Greek primary scripts give 29 distinct (script,
general category) pairs. Keep the primary script and the complete extension
set separate, including when the primary is absent from the set.

Each record retains the official block name, age, literal source name
(including `<control>`), optional Unicode 1 name, typed name aliases,
category, integer combining class, bidi class and mirror flag. Decimal and
digit values are optional integers; numeric is a reduced (numerator,
denominator) pair or absent. Decomposition uses a short `dt` value and
an ordered tuple of integer targets; no mapping is `("None", ())`.
The two sorted flag tuples retain their source; `properties` combines them
in short-name order. Missing flags are false and InCB defaults to `"None"`.
`record_id` is U+ followed by at least four uppercase hex digits;
`utf8_length` counts bytes.

Simple upper and lower default to the source point, title to simple upper.
Retain the separate folding and special casing sequences from §1.7, including
all conditions, empty mappings and targets outside this stage. The join
does not select a locale or apply a string transformation.

```python
import fetch

points = {r.code_point: r for r in fetch.latin_records()}
assert len(points) == 2285 and 0x2065 not in points
assert points[0x2126].script == "Grek" and points[0x2126].decomposition == (0x03A9,)
assert points[0x2153].numeric == (1, 3)
assert points[0x00DF].case_upper == 0x00DF
assert points[0x00DF].special[0].upper == (0x53, 0x53)
```

For verification, encode each record's `_asdict()` as canonical UTF-8 JSON
plus LF, nested tuples as arrays in declaration order. SHA-256 of the full
stream, independently reconstructed from the raw profiles:
`e7b0d22751018beec74aa6d3d2ce178adf0cbd594bb2293e7a346847c4d8fd9a`.
This is a replay check, not the UC-3 table format or a publication ID.

Only the verifier consults the interpreter. Compare every row no newer
than its reported UCD version: 2,284 through UCD 16, then 2,285 including
U+20C1 at 17. Check the base values and single-character default full case
answers. Require the **exact** differences: before 16, U+019B upper and
title are identity instead of [U+A7DC](https://www.unicode.org/Public/16.0.0/ucd/UnicodeData.txt);
before 17, U+226D is [not mirrored](https://www.unicode.org/reports/tr44/tr44-36.html)
instead of mirrored. No differences are expected at 17. Compare each
direct decomposition with its source under host NFKC/NFKD and canonical
ones also under NFC/NFD (2,532 pairs). This checks the data; the UC-4
normalizer has its own conformance suite.

## 5. Character table and ordered catalog

Build the standalone catalog in a new directory from the repository root.
Use the explicit table for relational queries; repeat `--where` for AND.

```sh
python3 training/tools/unicode/build_unicode.py --out build/training/unicode
python3 training/tools/search_chunks.py --table unicode-character \
  --catalog build/training/unicode/catalog --chunks build/training/unicode/chunks \
  --where script=Latn --where general_category=Lu --count --group-by block
python3 training/tools/search_chunks.py --table unicode-character \
  --catalog build/training/unicode/catalog --chunks build/training/unicode/chunks \
  --where 'code_point>=8531' --order-by code_point --top-k 3 \
  --select record_id,name,numeric_num,numeric_den
```

The first query groups 350 uppercase Latin characters into seven blocks by
intersecting postings. An unfiltered group count uses statistics. The second
reads U+2153 through U+2155 with values 1/3, 2/3 and 1/5. Text is projectable
only. No character embedding set is defined; ranked queries refuse.

[`row_of(record, weights, fields)`](tools/unicode/schema_unicode.py) projects §4, §8 and §9
onto `bcir-training/unicode-character/v1`. All fields are required.
The [JSON Schema](schema/unicode-character-v1.json) carries the column roles,
order key and flag aliases as annotations. The table checks the relationships
between fields, including identity, path, flag membership and reduced fractions.

| Column | Type | Role | Nullable | Meaning |
|---|---|---|---|---|
| schema | string | structural | no | Row identifier above |
| ucd_version | string | structural | no | 17.0.0 |
| record_id | string | key | no | U+ and canonical uppercase hexadecimal, minimum four digits |
| source_path | string | path | no | blocks/decimal-plane/block-slug |
| code_point | integer | numeric | no | Encoded character, numeric row order |
| general_category | string | indexed | no | Eligible gc short name |
| script | string | indexed | no | Primary sc short name |
| block | string | indexed | no | Lowercase ASCII block name, spaces replaced with hyphens |
| bidi_class | string | indexed | no | bc short name |
| decomposition_type | string | indexed | no | dt short name, including None |
| age | string | indexed | no | Major.minor |
| ccc | integer | numeric | no | Canonical combining class, 0..255 |
| numeric_num | integer | numeric | yes | Signed numerator; zero is a value |
| numeric_den | integer | numeric | yes | Positive denominator; both cells null for a nonnumeric |
| alphabetic | string | indexed | no | Alpha |
| math | string | indexed | no | Math |
| pattern_syntax | string | indexed | no | Pat_Syn |
| white_space | string | indexed | no | WSpace |
| dash | string | indexed | no | Dash |
| quotation_mark | string | indexed | no | QMark |
| terminal_punctuation | string | indexed | no | Term |
| ideographic | string | indexed | no | Ideo |
| unified_ideograph | string | indexed | no | UIdeo |
| default_ignorable | string | indexed | no | DI |
| utf8_length | integer | numeric | no | Encoded byte count, 1..4 |
| uca_primary | integer | numeric | no | First nonzero primary or zero; pack implicit pairs as in §8 |
| uca_secondary | integer | numeric | no | First element's secondary weight |
| uca_tertiary | integer | numeric | no | First element's tertiary weight |
| uca_variable | string | indexed | no | 1 if any element has a star marker, otherwise 0 |
| confusable_class | integer | numeric | no | Least scalar with this logical key |
| identifier_status | string | indexed | no | Allowed or Restricted |
| identifier_type | array | text | no | Sorted distinct set of one to three identifier types |
| idna_status | string | indexed | no | valid, ignored, mapped, deviation or disallowed |
| idna_mapping | string | text | no | Source hex targets, empty when none (§10) |
| name | string | text | yes | Literal name, null for a nameless range member |
| name_aliases | array | text | no | Ordered objects with name and kind |
| decomposition | string | text | no | Space-separated hex targets, empty for None |
| case_upper | string | text | no | Simple uppercase target in hex |
| case_lower | string | text | no | Simple lowercase target in hex |
| case_title | string | text | no | Simple titlecase target in hex |
| properties | array | text | no | Sorted unique short names of true binary properties |

Hex targets use the same digits as record IDs without U+. Each of the ten
flags is the string `"1"` for membership in `properties`, `"0"` otherwise.
Numeric cells reserve −2⁶³ for null on disk. Materialize the §4 record
when script extensions or conditional casing are needed.

Write one canonical UTF-8 JSONL file per block under `chunks/`, named by the
six-digit uppercase first admitted point followed by `.chunks.jsonl`.
Every row ends with LF; concatenation in filename order has SHA-256
`0691414678da3cb6705cafcc2d305530f535103037b7a3205519ee42813efb6d`.
Sort numerically within files and refuse interleaving, ties or duplicate
keys across files. In particular, U+FFFD precedes U+10000. The 16 files
yield 2,285 rows in 21 parts, 19 indexed columns and nine numeric columns.

The catalog binds the ordered declarations, constraints and `code_point`
order. The chunk and block declarations cannot open it. Keep the receipt
returned by `build_unicode.build(out)` for `open_characters(out, receipt)`.
Stage the catalog, notice and manifest together, then rename into place.
This command builds a standalone catalog. Use §6 for immutable history.

## 6. Profile-bound generations

| Contract | Value |
|---|---|
| Generation schema | bcir-training/unicode-generation/v1 |
| Profile | latin-v5 |
| Source order | blocks, characters, aliases, scripts, core, proplist, case, normalization, collation, security, idna |
| Generation ID hex digits | 16 |
| Row order | code_point |

From the repository root, publish the verified inputs, verify the current
snapshot and query it. To replay an older result, use the ID printed when
it was published, as in the final command:

```sh
python3 training/tools/unicode/generation.py --publish
python3 training/tools/unicode/generation.py --verify
python3 training/tools/search_chunks.py --table unicode-character \
  --generation-root build/training/unicode/generations \
  --where script=Latn --where general_category=Lu --count --group-by block
python3 training/tools/search_chunks.py --table unicode-character \
  --generation-root build/training/unicode/generations --generation g-10d1b427d12456d1 \
  --order-by code_point --select record_id,name --top-k 3
```

**Address.** A generation contains `manifest.json` and `data/`. The latter
contains the complete §5 output, the eleven raw `pins/<source>.json` files
captured at admission, `profile.json` and [`records.der`](#12-der-character-records). The profile binds the generation
schema, profile, release, license, ordered sources, SHA-256 of their raw
manifests concatenated in the order above, ordered block names, SHA-256 of
`ids.txt` (the actual repertoire in order), row schema, column/constraint
digest and order column. Changing only a pin changes the generation even
if the 2,285 rows and all six catalog files are identical.

Hash the generation schema followed by NUL, then for each file under
`data/` in case-sensitive path-component order, its relative UTF-8 path
with slash separators, NUL, lowercase SHA-256 hex of its bytes and NUL.
Use SHA-256 throughout. Metadata JSON is canonical UTF-8 plus LF; both
pointers end in LF. For the default Latin profile the digest is
`10d1b427d12456d115819fa517b9371471c59f75934946c6c9fbf527bf4840e4`.
The name is `g-` plus its first 16 digits. The outer manifest records the
schema, name, full digest and first publication's parent ID (null at the
root). Parentage is history, outside the content hash. Reuse requires a
full digest match and never rewrites the original parent.

**Compatibility.** Publish `latin-v5` with eleven source manifests and 41
columns. The previous `latin-v4` generation (`g-79ef3ca326b15891`) has the
same rows and no DER artifact. Rebuild prepared corpora and retrain v2
tokenizers for the new generation pin even when normalized text is unchanged.
Lexical vectors retain revision 2 because their transformations are unchanged.
The reader binds `latin-v1` to the first seven manifests and 32 columns,
`latin-v2` to the first nine and 36 columns, and `latin-v3` to the first ten
and 39 columns. Replaying any earlier snapshot requires its
original column and constraint digest. Reject queries for later fields,
never fill them from the live release. Parent snapshots are immutable.

**Publication.** Use a separate generation root and a single writer.
Verify the staged set, sync files and directories, install the immutable
directory, reopen it against the full digest, then atomically replace
`CURRENT`. Failure before that swap leaves the old pointer readable.
An installed but unselected generation can be reused on retry. Retain
prior generations for readers. No reader chooses a staging directory.

**Replay.** [`open_generation(root, generation_id=None)`](tools/unicode/generation.py)
reads the pointer once or uses the explicit ID. It checks the directory,
closed inventory, digest, archived pins and notice, declared profile,
receipt, rows and sidecars before returning a snapshot. All later queries
use `snapshot.catalog`. The current source checkout is not consulted.
Keep the returned digest separately and pass `expected_digest=` and/or
`expected_pins=` to enforce an external receipt. A digest computed from a
directory alone does not authenticate its origin. `--verify ID` verifies a
named snapshot. A generation query cannot also specify loose catalog or
chunk paths. The ordinary chunk reader and Unicode reader refuse one
another's publications.

## 7. Normalization and folding

From `training/tools/unicode/`:

```python
import normalize

u = normalize.build()  # verified 17.0.0 data, no network or host tables
assert u.normalize("NFC", "A\u030a") == "Å"
assert u.quick_check("NFC", "\u030a") == "M" and u.is_normalized("NFC", "\u030a")
assert u.normalize("NFKD", "ﬁ") == "fi"
assert u.casefold("Straße") == "strasse"
assert u.nfkc_casefold("Ａ\u00ad\u030a") == "å"
```

The [table builder](tools/unicode/normalize.py) admits the characters, case
and normalization profiles and supplies read-only tables to the
[shared engine](../bcir/hosted/training/unicode_normalize.py). Normalization
does not change the seven manifests of `latin-v1`. The [packaged tables](#11-packaged-training-tables)
use the full normalization data bound by the eleven manifests of `latin-v5`.

The logical digests cover the unmodified upstream bytes. Join
`DerivedNormalizationProps-000.txt` through `-003.txt` (4,096 lines per full
part) and `NormalizationTest-000.txt` through `-019.txt` (1,024 lines per
full part) in suffix order. Each part is at most 524,288 bytes. Require the
declared defaults, scalar ranges and sequences, nonoverlapping properties
within a key, and complete inventories. The 81 explicit exclusions plus
canonical singletons and non-starter exclusions must reproduce the 1,120
full exclusions. The resulting tables contain 961 composition pairs;
Hangul is algorithmic.

[UAX #15 revision 57](https://www.unicode.org/reports/tr15/tr15-57.html):
accept scalar strings only, and exactly NFC, NFD, NFKC or NFKD. Recursively
decompose (tagged mappings only for compatibility forms), stably order
non-starter runs by canonical combining class, then for C forms compose
unblocked pairs. No stream-safe insertions. Quick check returns Y, N or M
for Yes, No or Maybe, including order checks. Only Y bypasses normalization;
`quick=False` forces the full path. A Maybe alone cannot decide equality.

[Unicode 17 §3.13](https://www.unicode.org/versions/Unicode17.0.0/core-spec/chapter-3/):
default full folding uses the 1,585 C and F mappings, without locale or
implicit normalization. NFKC_Casefold maps each scalar via NFKC_CF, with
identity on absence and deletion for an empty value, then applies NFC to
the entire result. Independently reconstruct the 10,583 changes using
default folds, the core profile's 4,174 default ignorables and NFKC to
stability. Check idempotence, deletion and recomposition across boundaries.

| NormalizationTest part | Rows |
|---|---:|
| 0 | 45 |
| 1 | 17086 |
| 2 | 1936 |
| 3 | 194 |
| 4 | 735 |
| 5 | 38 |

Each of 20,034 rows supplies five inputs. For each input, compare both paths
and the normalized predicate against the four expected columns (400,680
identities). Outside Part 1, all 1,094,978 remaining scalars must map to
themselves in all four forms, including unassigned values. Use
`unicodedata.normalize` only for comparison: all 282,296 scalar values
with a DerivedAge through 14.0 and 98,893 test columns entirely in that
set, each in four forms. The exception set is empty by normalization
stability on this common repertoire. Fail on any difference or count drift.

## 8. Default collation

[UTS #10 revision 53](https://www.unicode.org/reports/tr10/tr10-53.html)
and the [Unicode 17.0.0 release](https://www.unicode.org/Public/17.0.0/uca/)
define the untailored table. The collation manifest additionally pins
`CollationTest.zip` (4,953,980 bytes, 5 MiB limit). Verify its digest before
opening it, then read only the two named SHORT members under `CollationTest/`
once each, checking their sizes and independent digests. The fragments on
their URLs name archive members. No archive or full suite is required offline.
Read whole-line parts with three-digit suffixes starting at 000, up to
524,288 bytes each: five for `allkeys.txt` (8,192 lines per full part) and
six per SHORT suite (40,960 lines per full part). Hash the joined bytes.

From `training/tools/unicode/`, call [`collate.build()`](tools/unicode/collate.py)
once. Examples:

```python
import collate

uca = collate.build()
assert uca.sort_key("a") < uca.sort_key("A") < uca.sort_key("Å")
assert uca.sort_key("Å") == uca.sort_key("A\u030a")
assert uca.sort_key("a ", shifted=True) == (9196, 0, 32, 0, 2, 0, 65535, 521)
```

Require the version, six implicit directives and complete DUCET: 39,749
distinct keys of one to three scalars, including 964 contractions. Each
maps to one to eighteen `[.PPPP.SSSS.TTTT]` elements, with `*` replacing
the initial dot for a variable. The table has 4,873 expansions, 45,860
elements and 8,756 starred elements. Normalize to NFD, consume the longest
contiguous match, then absorb matching unblocked non-starters. Skipped
marks remain in order. Table 16 supplies missing elements from assigned
script ranges, Unified_Ideograph and the other-code-point fallback.
See [the formulas](UNICODE_ROADMAP.md#62-uts-10--the-unicode-collation-algorithm-over-ducet).

Skip zero weights and separate primary, secondary and tertiary levels by
zero. In shifted mode, move variable primaries to a fourth level, suppress
following primary ignorables until a non-variable primary, and use FFFF
at level four for other non-ignorable elements. Compare tuples numerically.

| SHORT suite | Rows | Adjacent pairs |
|---|---:|---:|
| CollationTest_NON_IGNORABLE_SHORT.txt | 208070 | 208069 |
| CollationTest_SHIFTED_SHORT.txt | 229860 | 229859 |

Every pair must be nondecreasing, including ties. Each suite includes 30
test rows beginning with an isolated surrogate code unit. Test these by
assigning the unit its non-variable fallback pair, then processing the
scalar suffix normally. The public text API rejects surrogates.

**Query semantics.** For an explicit entry take the first nonzero primary
or zero, the first secondary and tertiary, and the presence of any star.
For an implicit pair pack the primary as `(AAAA << 16) | BBBB`. A decomposed
syllable uses its normalized elements. The index is a first-weight grouping,
not a full linguistic sort. For example, `a`, `A`, `Å` and `æ` all start at
9196, but `æ` also has a second primary. For all 2,285 rows, compare
the maximum full level-1 key in each group to the minimum in the next.
The 1,265 groups include 184 primary ignorables in group zero. To query:

```sh
python3 training/tools/search_chunks.py --table unicode-character \
  --generation-root build/training/unicode/generations \
  --where 'uca_primary>=9196' --where 'uca_primary<=9196' \
  --order-by uca_primary --select record_id,name,uca_primary,uca_tertiary --top-k 4
```

## 9. Confusables and identifiers

[UTS #39 revision 32](https://www.unicode.org/reports/tr39/tr39-32.html)
and [UAX #31 revision 43](https://www.unicode.org/reports/tr31/tr31-43.html)
govern the [Unicode 17 inputs](https://www.unicode.org/Public/17.0.0/security/).
Split `IdentifierType.txt`, `confusables.txt` and `confusablesSummary.txt` into
two whole-line parts each (4,096, 5,120 and 9,216 lines in the first,
respectively; §1.1 byte limits). Only LF terminates a line. The summary
contains literal U+2028, U+2029 and a TAB in the display of U+1F16D's
prototype. Compare its displayed sequence with its numeric field.

| Source | Data rows |
|---|---:|
| confusables.txt | 6565 |
| confusablesSummary.txt | 10992 |
| intentional.txt | 77 |
| IdentifierStatus.txt | 1649 |
| IdentifierType.txt | 5104 |

**Three different relations.**

1. Group single-scalar MA sources by their exact prototype (1–18 scalars).
   Compare these 3,416 classes on all 9,981 endpoints with the summary:
   no split or merge. Its 3,417 groups include another 1,011 sequences.
   Check the full summary membership digest and the 77 intentional pairs.
2. `internal_skeleton` computes the §4 logical key with UC-4 NFD, removal of
   default ignorables, one prototype substitution per scalar (identity
   when absent), then NFD again. No case folding. Of 6,565 raw pairs,
   6,530 yield equal keys. For example U+0227 → U+00E5 in the raw file,
   but the keys contain U+0307 and U+030A respectively. Verify **both**
   outputs of every pair against a release digest. Never force raw edges
   into the index or treat a match as proof of identity.
3. `skeleton` and `confusable` use the §4 LTR fast path for assigned
   characters without strong RTL or explicit directional formatting.
   Earlier profiles refuse other input. From [Hebrew](#144-uc-9-hebrew)
   onward, use the pinned bidi engine for display comparisons. The catalog
   and `internal_skeleton` work in logical order, including for RTL text.

The class ID is the least scalar with the same logical key, independent
of which blocks have rows. Only NFD-changing scalars, explicit sources
and default ignorables can change a singleton; also consider the key
itself when it is an unchanged singleton. Verify against a full assigned
scan. Among 2,285 rows there are 2,004 classes and 436 Allowed characters.
Query class 49 to see 12 candidates including digit one, capital I and
small L. The index cannot replace a string comparison such as m versus rn.

```sh
python3 training/tools/search_chunks.py --table unicode-character \
  --generation-root build/training/unicode/generations \
  --where 'confusable_class>=49' --where 'confusable_class<=49' \
  --order-by code_point --select record_id,name,identifier_status --top-k 12
```

**Identifier profile.** UTS #39 §3.1: default to Restricted / Not_Character.
Sort distinct types. Exactly 33,791 of the 159,807 explicitly typed points
are Allowed (Recommended or Inclusion); compare both source files. This
property alone does not admit a name. BCIR applies NFC, then requires
`XID_Start XID_Continue*` without extra punctuation. Accept an allowed
composite or allowed canonical components, never a compatibility fold.
Invalid syntax raises rather than returning a restriction level.

For §5.1 intersect augmented Script_Extensions, ignoring wildcard Common
and Inherited. Add Jpan, Kore and Hanb for Han; Jpan for kana, Kore for
Hangul and Hanb for Bopomofo. Empty intersection means mixed. For §5.2,
names outside the profile are Unrestricted. Otherwise test ASCII-Only and
Single Script, then drop Latin-containing sets. A residual intersection
with Jpan, Kore or Hanb gives Highly Restrictive, a Recommended script
other than Greek or Cyrillic gives Moderately Restrictive, otherwise
Minimally Restrictive. BCIR's `check_identifier` accepts the first three
levels and refuses multiple decimal systems (§5.3, 77 sets of ten).
It does not check a registry of previously used names.

From `training/tools/unicode/`:

```python
import security

checker = security.build()
assert checker.confusable("paypal", "p\u0430ypal")
assert checker.mixed_script("p\u0430ypal")
assert checker.restriction_level("p\u0430ypal") == "Minimally Restrictive"
assert checker.check_identifier("BCIR_17") == "ASCII-Only"
assert checker.fields(0x0410).confusable_class == 65
```

## 10. IDNA and Punycode

[UTS #46 revision 35](https://www.unicode.org/reports/tr46/tr46-35.html)
defines compatibility processing. Use Unicode 17's
[IDNA data](https://www.unicode.org/Public/17.0.0/idna/) and
[derived joining types](https://www.unicode.org/Public/17.0.0/ucd/extracted/DerivedJoiningType.txt).
The [table reader](tools/unicode/idna.py) supplies immutable data to
[one IR implementation](../bcir/hosted/training/unicode_idna.py).
It uses §7 NFC, UnicodeData categories and bidi classes, and no host codec.

| Source | Data rows |
|---|---:|
| IdnaMappingTable.txt | 9262 |
| IdnaTestV2.txt | 6391 |
| DerivedJoiningType.txt | 542 |

Partition the first two files after 5,120 and 3,264 lines respectively
(§1.1). Require contiguous closed ranges from 0000 through 10FFFF,
including disallowed surrogates. Store the original status and uppercase
hex mapping. A mapped entry has 1–18 scalar targets. A deviation is sharp s
(0073 0073), final sigma (03C3), or a joiner (empty mapping). All other
entries have empty mappings. NV8 and XV8 are annotations on valid rows.
Joining_Type defaults to U; reject overlaps even between different types.

**Conversion.** Use nontransitional processing only. Map once, remove ignored
characters, preserve deviations, normalize to NFC and split on U+002E.
Decode ASCII `xn--` labels before validation. Never map or normalize a decoded
label again. Record malformed Punycode, empty or ASCII-only decodings,
non-NFC, dots, leading marks and prohibited statuses as errors. The four
boolean options are required: STD3 checks ASCII after mapping, hyphen checks
cover the ends and positions 3–4 (if disabled, still reject a nested ACE
prefix), [ContextJ](https://www.rfc-editor.org/rfc/rfc5892#appendix-A)
checks joiners, and [Bidi](https://www.rfc-editor.org/rfc/rfc5893#section-2)
checks every label if any decoded label contains R, AL or AN. ContextO and
registry policy are separate.

`to_unicode` returns text and a failure bit. Flag an empty name or an empty
interior label (X4_2); allow a trailing root dot. `to_ascii` raises on failure.
The diagnostic `ascii_result` preserves failed candidates for conformance
testing only. Require a boolean `verify_dns_length`: when enabled, check
1–63 bytes per ASCII label and 1–253 bytes for the name, refusing an empty
root label. Thus `a.` passes ToUnicode but fails strict ToASCII.

[RFC 3492](https://www.rfc-editor.org/rfc/rfc3492#section-6) encode/decode
operate on bare payloads without the prefix. Preserve literal ASCII case,
emit lowercase delta digits, accept either digit case. Reject invalid digits,
truncation, non-scalars and overflow of unsigned 32-bit arithmetic. Bound
the quadratic codec to 4,096 decoded points per label, even with DNS checks
off. Test every §7.1 example including the mixed-case annotation in I.

**Test grammar.** Require seven semicolon fields in the declared order and
parse literal UTF-8, backslash-u, braced hex escapes and explicit empty strings.
Resolve blank expected values and status inheritance; an explicit `[]` clears
errors. Compare both text and error presence for ToUnicode and nontransitional
ToASCII, including failed candidates. For the two lone-surrogate rows require
both calls to refuse before normalization. Validate the grammar of the last
two columns; deprecated transitional results are outside this profile.

From `training/tools/unicode/`:

```python
import idna
from bcir.hosted.training.unicode_idna import Options

domains = idna.build()
options = Options(use_std3_ascii_rules=True, check_hyphens=True,
                  check_bidi=True, check_joiners=True)
assert domains.to_ascii("Faß。DE", options, verify_dns_length=True) == "xn--fa-hia.de"
assert domains.to_unicode("xn--fa-hia.de", options) == ("faß.de", False)
assert domains.to_unicode("\u0301a", options).failed
```

## 11. Packaged training tables

Run `python3 training/tools/unicode/package_tables.py` offline to verify the
three installed files. Use `--write` to regenerate them together after an
intentional pin change. A single verified input supplies both a fresh §6
publication and the sparse §7 tables. The wheel carries these files under
`bcir/hosted/training/`:

- `unicode_tables.py`: Unicode version, full generation and ordered source
  digests, and SHA-256 of the JSON payload.
- `unicode_tables.json`: the same identity and all four forms' mappings and
  quick checks, both folding tables, the 65 Cc controls and 25 White_Space
  values. Integer code points; inclusive runs for non-default quick checks.
  For `g-10d1b427d12456d1` the file is 320,796 bytes, SHA-256
  `e5d74eb3abc9cb88dc43450f6fe537d514631174d54c77ee57ce4ab4a017778b`.
- `LICENSE-UNICODE.txt`: the unmodified Unicode notice from the publication.

On first use, read at most 512 KiB plus one overflow byte. Verify the payload
digest and all three identity fields before exposing read-only tables, even
for ASCII. Fail on missing, corrupt or mixed data. Use the same engine as §7;
the catalog's Latin scope does not restrict the input text.

Corpus and tokenizer share `NFC+LF@17.0.0:10d1b427d12456d115819fa517b9371471c59f75934946c6c9fbf527bf4840e4`.
Map CRLF and lone CR to LF before NFC. Only corpus cleaning then treats
Cc except LF and TAB as controls: reject the document if configured, otherwise
substitute spaces. Trim trailing spaces and tabs per line, then White_Space
at the document edges.

- `bcir.prepared_corpus.v2` records this string as `report.normalization`.
  Hash the canonical preparation specification plus that field for
  `policy_sha256`. Hash the canonical object with `policy_sha256` and the
  ordered `documents` list for `corpus_sha256`. Per-document content hashes
  remain SHA-256 of cleaned UTF-8. Regenerate old corpora from their sources.
- `bcir.byte_bpe.v2` requires exactly `schema`, `normalization`, `special_tokens`
  and `merges`. Keep byte IDs and merge semantics. Require canonical JSON
  and the current pin. The token source hashes the JSON **plus LF** and
  rejects a different corpus pin. The v1 spelling `NFC+LF` is unversioned:
  preserve its bytes and support decoding; refuse encoding and training
  joins. Retrain to produce v2. Scalar alignment and records await SLM-1.
- `lexical-hash-v1` revision `2` applies NFKC then default full folding,
  preserving default ignorables such as soft hyphen. Collapse runs of
  White_Space or U+001C..U+001F to one space and trim edge spaces. This is
  distinct from NFKC_Casefold. Rebuild revision 1 sets and index memories;
  never reuse their vectors or project queries against them as revision 2.

## 12. DER character records

| Wire contract | Value |
|---|---|
| File | records.der |
| Module OID | 1.3.6.1.4.1.62596.5 |
| Root | UnicodeRecords |
| Record limit | 4096 |
| Byte limit | 1048576 |

The table above describes the original root and the limit on one page.
An admitted catalog of 4,097–8,192 rows uses `UnicodeRecordPages`, an outer
DER sequence containing exactly two `UnicodeRecords` tables. The first
has 4,096 rows, the second has 1–4,096 and the last scalar in the first
precedes the first scalar in the second. The same 1 MiB limit and one
SHA-256 cover the **entire** file. Select `paged=True` on `load_records`
only for pinned two-page profiles. Larger publications use the
[sharded root](#1422-uc-9-hangul-storage). The profile fixes the
root before decoding. This preserves the original wire bytes on all
smaller profiles. C and C++ use the image pin and absolute byte offsets
into the same payload. Replay uses the generation and complete DER digest.

The [X.680 module](../bcir/asn1/BCIR-Unicode.asn1) and its
[installed reader](../bcir/asn1/unicode_record.py) encode a nonempty
`SEQUENCE OF UnicodeCharacterRecord` in strictly increasing code-point order.
A Latin generation carries 2,285 records in 287,673 bytes. Its SHA-256 is
`f3b8819b42e2265fe2dd4ae16fce8694538acdf483df394c00a7a818cf257d8a`.
The generation manifest and its inner catalog receipt bind `records_sha256`.
Use `load_records(path, records_sha256=...)` with a trusted receipt. The
reader bounds the read, checks the digest and accepts DER. Only an explicit
`Strictness.BER` on `decode_records` admits BER for canonical re-encoding.
The wheel includes the first 256 records as a fixture. Regenerate it with
the §11 command. Distribute it with the same Unicode notice.

[The producer](tools/unicode/wire.py) takes the join and the three frozen
engines directly. Script numbers index the declared script domain. Block
numbers index all of Blocks.txt in file order. Both start at zero. The
identifier and property bits run most significant first in ASCII-sorted
domain order. Omit an absent name or numeric value. Include decomposition
and kind together. An absent IDNA mapping means an empty sequence.
Keep alias order and kind. Tag 13 is reserved for Han.

Reopening the generation requires the canonical JSONL digest reconstructed
from DER to match the catalog rows. This catches a mismatched pair even
when the publisher has recomputed all file digests. The gate compares every
column, exercises the independent compiler and verifies old snapshots
without consulting live UCD files.

## 13. Grapheme and word boundaries

| Source | Data rows |
|---|---:|
| GraphemeBreakProperty.txt | 1429 |
| GraphemeBreakTest.txt | 766 |
| WordBreakProperty.txt | 1432 |
| WordBreakTest.txt | 1944 |
| emoji-data.txt | 1226 |

[UAX #29 revision 47](https://www.unicode.org/reports/tr29/tr29-47.html)
defines the Unicode 17 default extended grapheme and word rules. The
[builder](tools/unicode/segment.py) checks the two Other defaults, disjoint
ranges within each property, version, row and per-value scalar counts.
It admits all six emoji properties and uses Extended_Pictographic for
GB11 and WB3c. GB9c gets Indic_Conjunct_Break from the verified core
profile. Test vectors alternate boundary markers and scalar values. A
surrogate, malformed marker or incomplete vector fails admission.

The [installed engine](../bcir/hosted/training/unicode_segment.py) reads
3,297 change points from `unicode_breaks.json` (129,002 bytes, limit
256 KiB). Its companion `unicode_breaks.py` pins the payload and the
ordered alias, core and segment manifests. The §11 command regenerates
both. This is a separate full-range property table. It leaves the
Latin-stage catalog, training normalization pin and tokenizer IDs unchanged.
A consumer using boundaries must retain the segmentation receipt alongside
the generation it reads.

```python
from bcir.hosted.training.unicode_segment import packaged

engine = packaged()
assert list(engine.utf8_boundaries([b"e\xcc", b"\x81"], kind="grapheme")) == [(0, 0), (2, 3)]
assert list(engine.boundaries(["can", "'t"], kind="word")) == [(0, 0), (5, 5)]
```

Offsets are pairs of scalar and UTF-8 byte positions in the original
input. Consecutive pairs delimit half-open spans, including punctuation
and whitespace for word boundaries. Nonempty streams include both ends.
Empty streams have no spans or boundaries. Do not normalize while counting.
The text interface refuses surrogates. The byte interface validates UTF-8
incrementally and refuses truncated final scalars. Consume the iterator to
completion before accepting the result. Word rules use one significant
unit of lookahead and retain the last raw class across ignored runs.
These are default boundaries without language-specific dictionary or
sentence segmentation.

## 14. UC-9 Greek

| Additional block | Records |
|---|---:|
| Greek and Coptic | 135 |
| Greek Extended | 233 |
| Ancient Greek Numbers | 79 |
| Ancient Greek Musical Notation | 70 |

Select `latin-greek-v1` explicitly. It retains the 16 Latin-stage
blocks, all 41 fields, the original wire ordinals and the same eleven
manifests. It adds four blocks in numerical order, so stable IDs survive
while positions can change. Its 2,802 records occupy 361,031 DER bytes.
Of the 517 new records, 499 have primary script Grek, 14 Copt and four
Zyyy. U+2126 already had script Grek. Eighteen Grek scalars in other
blocks remain outside the declared repertoire. Never infer admission
from a script name, a code point range or a confusable class alone.

The [pins](../bcir/hosted/training/unicode_profiles.py) bind the
generation, canonical row stream and DER file. An explicit ID keeps
the control readable when CURRENT moves. Use a new root to leave even
the old pointer untouched. The native builder also defaults to Latin.

```sh
U=training/tools/unicode
R=build/training/unicode/greek
python3 "$U/generation.py" --publish --root "$R" --profile latin-greek-v1
python3 "$U/generation.py" --verify g-9a20845889b9087c --root "$R"
python3 training/tools/search_chunks.py --table unicode-character --generation-root "$R" --where script=Grek --count --group-by block
python3 "$U/native_build.py" --out build/greek-native --profile latin-greek-v1
python3 "$U/verify_native.py" --built build/greek-native
```

## 14.1 UC-9 Cyrillic

| Additional block | Records |
|---|---:|
| Cyrillic | 256 |
| Cyrillic Supplement | 48 |
| Cyrillic Extended-C | 11 |
| Cyrillic Extended-A | 32 |
| Cyrillic Extended-B | 96 |
| Cyrillic Extended-D | 63 |

Choose `latin-greek-cyrillic-v1` for the 26-block generation
`g-e6f863f6a208ef3c`. It uses the same Unicode 17 inputs, row schema and
global block ordinals. The six blocks add 506 assigned records to the
Greek generation. U+0485 and U+0486 have inherited script (Zinh) and
script extensions Cyrl and Latn. A primary script filter returns 504
rows. U+1D2B, U+1D78, U+FE2E and U+FE2F belong to other blocks.
The row, DER and generation hashes are independently checked for all
three profiles. Token IDs and positions can move, so join on scalar IDs
and rebuild every derived artifact for the chosen generation.

```sh
U=training/tools/unicode
R=build/training/unicode/cyrillic
python3 "$U/generation.py" --publish --root "$R" --profile latin-greek-cyrillic-v1
python3 "$U/generation.py" --verify g-e6f863f6a208ef3c --root "$R"
python3 training/tools/search_chunks.py --table unicode-character --generation-root "$R" --where script=Cyrl --count --group-by block
python3 "$U/native_build.py" --out build/cyrillic-native --profile latin-greek-cyrillic-v1
python3 "$U/verify_native.py" --built build/cyrillic-native
```

Compare the [three generations and frozen reader](tools/slm/UC9_CYRILLIC.md).
The security verifier rejects unsafe identifiers. A literal search of
captured text preserves script distinctions in the key even where UTS
#39 skeletons agree.

## 14.2 UC-9 Armenian

| Additional block | Records |
|---|---:|
| Armenian | 91 |

Choose `latin-greek-cyrillic-armenian-v1` for the 27-block generation
`g-f3880c5e664f9ec5`. All 91 additions have primary script Armn.
The ligatures U+FB13–U+FB17 belong to Alphabetic Presentation Forms and
remain outside this block profile. The record tokenizer rejects them.
At U+0587 the simple uppercase field stays unchanged. Full uppercase
expands to U+0535 U+0552. Full titlecase uses U+0535 U+0582.
NFC preserves the ligature while NFKC and full case folding yield
U+0565 U+0582. Make the policy explicit when comparing a record ID,
a search term and its source bytes.

## 14.3 UC-9 Georgian

| Additional block | Records |
|---|---:|
| Georgian | 88 |
| Georgian Extended | 46 |
| Georgian Supplement | 40 |

Choose `latin-greek-cyrillic-armenian-georgian-v1` for the 30-block generation
`g-a8643511088e25a6`. Its three additional blocks contain 173 primary
Geor records and U+10FB. That paragraph separator has common script
and script extensions Geor, Glag and Latn. U+0589 still has primary
script Armn with extensions Armn, Geor and Glag. Use the primary script
column for equality filters. Mtavruli capitals map to Mkhedruli, while
Asomtavruli capitals map to Nuskhuri. Mkhedruli titlecase preserves the
lowercase spelling.

Reproduce the two separate snapshots in order from the repository root.
The previous generation remains addressable after the second publish.

```sh
U=training/tools/unicode
R=build/training/unicode/uc9
for stage in armenian georgian
do
    case "$stage" in
        armenian) p=latin-greek-cyrillic-armenian-v1 ;;
        georgian) p=latin-greek-cyrillic-armenian-georgian-v1 ;;
    esac
    python3 "$U/generation.py" --publish --root "$R" --profile "$p"
    python3 "$U/verify_unicode.py" --group "$stage"
    python3 "$U/native_build.py" --out "build/$stage-native" --profile "$p"
    python3 "$U/verify_native.py" --built "build/$stage-native"
done
python3 "$U/generation.py" --verify g-f3880c5e664f9ec5 --root "$R"
python3 "$U/generation.py" --verify g-a8643511088e25a6 --root "$R"
python3 "$U/verify_unicode.py" --group armenian-georgian-notices
```

The [five-profile comparison](tools/slm/UC9_ARMENIAN_GEORGIAN.md)
records capacities, tokenizer coverage and the frozen transfer experiment.


## 14.4 UC-9 Hebrew

| Additional block | Records |
|---|---:|
| Hebrew | 88 |

Choose `latin-greek-cyrillic-armenian-georgian-hebrew-v1` for
`g-6482ad0a3923ee75`. All 88 assigned additions have primary script
Hebr. Alphabetic Presentation Forms contains another 46 Hebr scalars
outside this block. Both RTL generations add the `rtl` manifest
after the eleven original inputs. The default remains `latin-v5`.

The [display engine](tools/unicode/rtl.py) accepts one assigned, unwrapped
paragraph of at most 4,096 scalars. Use `security.display.line(text, base)`
on the new character inputs. A base of 0, 1 or `None` selects LTR, RTL or
first strong. [UAX #9 rev. 51](https://www.unicode.org/reports/tr9/tr9-51.html)
through L2 gives paragraph level, logical levels and a permutation.
X9 controls retain a logical slot with no output level. L3 restores
nonspacing marks after their base. L4 uses the pinned mirror glyph
mapping at odd levels. The visual string and every visual slot's
logical scalar and half-open UTF-8 span are separate outputs. Keep the
original text for indexing, IDs, authorization, training and citations.

`security.bidi_skeleton(text, base)` compares a displayed line through
the logical internal skeleton, with default base 0 as in
[UTS #39 section 4](https://www.unicode.org/reports/tr39/tr39-32.html#Confusable_Detection).
Reordering precedes prototype substitution. Domain validation still
uses the independent IDNA rules in section 10.

## 14.5 UC-9 Arabic

| Additional block | Records |
|---|---:|
| Arabic | 256 |
| Arabic Supplement | 48 |
| Arabic Extended-B | 43 |
| Arabic Extended-A | 96 |
| Arabic Presentation Forms-A | 656 |
| Arabic Presentation Forms-B | 141 |
| Arabic Extended-C | 21 |
| Arabic Mathematical Alphabetic Symbols | 143 |

Choose `latin-greek-cyrillic-armenian-georgian-hebrew-arabic-v1` for
`g-4872df60e3e10965`. The 1,404 additions comprise 1,382 Arab, 10 Zyyy
and 12 Zinh. The 31 primary Arab scalars in Rumi Numeral Symbols remain
outside this generation. The 5,065 rows use pages of 4,096 and 969.

`security.display.forms(text)` returns isolated, initial, medial or
final joining contexts in logical order, with `None` for scalars
that do not take these forms. Cross-check ArabicShaping groups and
types against DerivedJoiningType, skip transparent marks and respect
ZWJ and ZWNJ. This layer does not render fonts, choose ligatures,
wrap lines or rewrite NFC source text into presentation forms.

See the [replay notes](tools/slm/UC9_HEBREW_ARABIC.md) for the two
native builds and seven-generation experiment.

## 14.6 UC-9 Syriac

| Additional block | Records |
|---|---:|
| Syriac | 77 |
| Syriac Supplement | 11 |

Choose `latin-greek-cyrillic-armenian-georgian-hebrew-arabic-syriac-v1` for
`g-196fe5442220e7fd`. All 88 additions have primary script Syrc. U+070E,
U+074B–U+074C and U+086B–U+086F remain unassigned. The two tables hold
4,096 and 1,057 rows in global scalar order. The complete DER file takes
686,662 bytes.

[Unicode 17 §9.3](https://www.unicode.org/versions/Unicode17.0.0/core-spec/chapter-9/)
defines three extra contexts for word-final Alaph. In logical order,
`security.display.forms` skips transparent scalars and tests for end of
text or a non-joining boundary after Alaph. A preceding left connection
gives `final-joining` (S1). A preceding right-joining letter gives
`final-nonjoining` (S2) unless its joining group is Dalath Rish, which
gives `final-dalath-rish` (S3). Initial and standalone Alaph stay isolated.
These are default contexts. Font substitution and language-specific
overrides such as Christian Palestinian Aramaic remain outside the API.

The [Syriac comparison](tools/slm/UC9_SYRIAC.md) keeps the seven prior
profiles and tests literal names, combining marks and logical byte spans.
The identifier policy continues to reject restricted Syriac identifiers.

## 14.7 UC-9 Thaana

| Additional block | Records |
|---|---:|
| Thaana | 50 |

Choose `latin-greek-cyrillic-armenian-georgian-hebrew-arabic-syriac-thaana-v1`
for `g-d8a3d1194d92af72`. U+0780–U+07B1 have script Thaa. The remaining
14 positions through U+07BF are unassigned. The catalog contains 5,203
records in global scalar order. Its two DER tables hold 4,096 and 1,107
rows in 692,229 bytes total.

The 39 letters are non-joining with bidi class AL. U+07A6–U+07AF are
dependent vowels and U+07B0 is sukun. These eleven nonspacing marks
have canonical combining class zero, bidi class NSM and grapheme break
class Extend. UAX #29 GB9 keeps the mark with the preceding letter.
In `ހައް` the graphemes span UTF-8 bytes [0, 4) and [4, 8). The RTL
display puts the second grapheme first and keeps each base before its
mark. The original text, normalization origins and citations stay in
logical order. Adjacent marks remain in input order under NFC.

A leading mark has its own grapheme before a letter and cannot begin an
identifier or DNS label. The strict IDNA conversion of `ދިވެހި.mv` is
`xn--hqbpi0jcw.mv`. The [Thaana study](tools/slm/UC9_THAANA.md) checks
literal vowel length and sukun in two revisions of captured notices.

## 14.8 UC-9 NKo

| Additional block | Records |
|---|---:|
| NKo | 62 |

Choose `latin-greek-cyrillic-armenian-georgian-hebrew-arabic-syriac-thaana-nko-v1`
for `g-9b746060ac783b17`. The NKo block is U+07C0–U+07FF. The script
code is Nkoo. U+07FB and U+07FC are unassigned. The catalog has 5,265
records in global scalar order. The two DER tables contain 4,096 and
1,169 records in 699,064 bytes total.

The ten decimal digits U+07C0–U+07C9 have bidi class R. A run of digits
forms one word with one grapheme per digit. Display reverses the run
and carries each two-byte span along with its digit. Lookup, numeric
values and citations use logical order. The [NKo notices](tools/unicode/nko_notices.py)
reject both reversed digits and substitutions with ASCII digits.

The 33 letters U+07CA–U+07EA are dual joining. The ten nonspacing signs
U+07EB–U+07F3 and U+07FD are transparent to joining and attach under
GB9. U+07FA LAJANYALAN joins across letters. U+200C breaks joining.
In the source sequence U+07DE U+07EB U+07F2 U+07CF, NFC places the
nasalization mark (class 220) before the high tone (class 230). The
normalized scalars point back to bytes [0, 2), [4, 6), [2, 4), [6, 8).
RTL display of the original moves the second grapheme to the front while
preserving the first grapheme's source order.

Strict IDNA converts `ߒߞߏ.example` to `xn--qsbf0b.example`. ContextJ permits
U+200C between U+07DE and U+07CA. It rejects U+200D there. Identifier
policy is separate and rejects this restricted script. The
[NKo study](tools/slm/UC9_NKO.md) checks both revisions of each capture.

## 14.9 UC-9 Devanagari

| Additional block | Records |
|---|---:|
| Devanagari | 128 |
| Devanagari Extended | 32 |
| Devanagari Extended-A | 10 |

Choose `latin-greek-cyrillic-armenian-georgian-hebrew-arabic-syriac-thaana-nko-devanagari-v1`
for `g-d7b86563b65f0362`. The catalog contains 5,435 rows in global
scalar order. Its two DER tables hold 4,096 and 1,339 rows in 719,469
bytes. Unicode 17 assigns U+0900–U+097F, U+A8E0–U+A8FF and U+11B00–U+11B09
in these blocks. U+0951–U+0954 have script Inherited. U+0964 and U+0965
have script Common. A filter for Deva selects the other 164 records.

Nukta U+093C has combining class 7. Virama U+094D has class 9. In the
source sequence U+0915 U+094D U+093C U+0937, NFC moves nukta before virama.
The normalized scalars retain source spans [0, 3), [6, 9), [3, 6), [9, 12).
The eight excluded letters U+0958–U+095F decompose even under NFC.
Both scalars in the NFC result for `क़` point to [0, 3). In the other
direction, `ऱ` composes to `ऱ` and retains both original byte ranges.

Under UAX #29 GB9c, `क्ष` forms one grapheme and one word across all
ten possible splits of its nine bytes. The checks pair every one of 53
consonants with every other consonant and itself across virama. Inserting
U+200D after virama preserves the cluster. Inserting U+200C there starts
a new grapheme at the second consonant. UAX #9 X9 omits both controls
from the display permutation. Their original UTF-8 remains available
to the tokenizer and citations.

Strict IDNA converts `भारत.example` to `xn--h2brj9c.example`. ContextJ
allows either joining control immediately after virama in the tested
conjunct. The identifier policy separately rejects those controls.
The [Devanagari study](tools/slm/UC9_DEVANAGARI.md) also checks danda
and double danda boundaries, literal digits and two revisions of notices.

## 14.10 UC-9 Bengali

| Additional block | Records |
|---|---:|
| Bengali | 96 |

Choose `latin-greek-cyrillic-armenian-georgian-hebrew-arabic-syriac-thaana-nko-devanagari-bengali-v1`
for `g-cf3a5733856174bb`. Unicode 17 assigns 96 characters in U+0980–U+09FF,
all with script Beng. The catalog has 5,531 records in global scalar order.
The two DER tables contain 4,096 and 1,435 records in 730,503 bytes.

U+09DC, U+09DD and U+09DF decompose into a base and U+09BC nukta in all
four normalization forms. Both scalars in the NFC result for `ড়` refer
to the same three bytes. The two-part vowel signs work in the other
direction. U+09C7 followed by U+09BE composes to U+09CB (O), and U+09C7
followed by U+09D7 composes to U+09CC (AU). Each resulting vowel keeps
both original byte spans. For example, in `ক্ষৌ` the AU sign gets
[9, 12) and [12, 15). Normalization moves nukta (class 7) before virama
(class 9) and the sandhi mark (class 230).

Under UAX #29 GB9c, `ক্ষ` forms one grapheme. All 37 consonants, including
U+09F0 and U+09F1, occur as both the first and last scalar around virama.
The checks cover every byte split, stacked conjuncts, joining controls
and the independent khanda ta. U+09E6–U+09EF have decimal values zero
through nine. U+09F4–U+09F9 retain their exact historical currency values
of 1/16, 1/8, 3/16, 1/4, 3/4 and 16.

Strict IDNA maps `বাংলা.example` to `xn--54b7fta0cc.example`. The
[Bengali study](tools/slm/UC9_BENGALI.md) checks two revisions of
notices and cites original bytes even when a query uses another
canonically equivalent spelling.

## 14.11 UC-9 Gurmukhi

| Additional block | Records |
|---|---:|
| Gurmukhi | 80 |

Choose `latin-greek-cyrillic-armenian-georgian-hebrew-arabic-syriac-thaana-nko-devanagari-bengali-gurmukhi-v1`
for `g-6a211f73bf90c6f2`. The 80 assigned characters in U+0A00–U+0A7F
all have script Guru. The catalog contains 5,611 records. The DER tables
hold 4,096 and 1,515 records in 739,592 bytes.

U+0A33, U+0A36, U+0A59, U+0A5A, U+0A5B and U+0A5E are composition
exclusions. All four normalization forms expand each into a base and
U+0A3C nukta. For `ਖ਼`, both output scalars point to [0, 3). For
`ਖ਼`, the base and nukta point to [0, 3) and [3, 6) respectively.
U+0A5C RRA is independent. Normalization puts nukta (class 7) before
virama (class 9) without moving either across addak (class 0).

Unicode 17 assigns U+0A4D virama the Indic_Conjunct_Break value
Extend. In `ਕ੍ਖ`, UAX #29 gives one word and two graphemes. The
interior grapheme break is at scalar 2, byte 6. U+0A71 addak in `ਪੱਕ`
also attaches to the preceding letter. The checks cover both marks
between every ordered pair of the block's 51 Lo letters, with all
ten UTF-8 splits per string. A left-rendering vowel sign such as
U+0A3F in `ਕਿ` follows the base in logical and byte order.

U+0A66–U+0A6F encode zero through nine. Strict IDNA maps `ਪੰਜਾਬੀ.example`
to `xn--k9b1ah5el8z.example`. The [Gurmukhi study](tools/slm/UC9_GURMUKHI.md)
tests the effect of nukta, addak and digit changes on Punjabi notices
and checks each citation against the source bytes.

## 14.12 UC-9 Gujarati

| Additional block | Records |
|---|---:|
| Gujarati | 91 |

Choose `latin-greek-cyrillic-armenian-georgian-hebrew-arabic-syriac-thaana-nko-devanagari-bengali-gurmukhi-gujarati-v1`
for `g-e9bf337888172a18`. All 91 assigned characters in U+0A80–U+0AFF
have script Gujr. The catalog reaches 5,702 records. The DER tables
hold 4,096 and 1,606 rows in 749,920 bytes.

Each scalar stays unchanged in all four normalization forms. In a
sequence, U+0ABC nukta (class 7) moves before U+0ACD virama (class 9).
For KA, VIRAMA, NUKTA, SSA the output points back to [0, 3), [6, 9),
[3, 6) and [9, 12) in the input bytes. A class-zero sign blocks
reordering. U+0AF9 ZHA stays distinct from JA with nukta. Candra O
and O stay distinct, as do O and the pair E plus AA.

Unicode 17 assigns Gujarati virama the Indic_Conjunct_Break value
Linker. Each of the 1,225 ordered pairs of Gujarati consonants forms
one grapheme and one word with virama between them. The checks take
all ten UTF-8 splits of each sequence. In `ક્ષિ` the vowel sign I
comes last in byte order. ZWJ after virama preserves the conjunct
boundary behavior of `ક્ષ`. ZWNJ creates a break before SSA.

U+0AE6–U+0AEF encode zero through nine. Strict IDNA encodes `ગુજરાતી`
as `xn--2dcky1czdnc`. The [Gujarati study](tools/slm/UC9_GUJARATI.md)
checks which queries tolerate reordered marks and how citations
preserve the original spelling, digits and rupee sign.

## 14.13 UC-9 Odia

| Additional block | Records |
|---|---:|
| Oriya | 91 |

Choose `latin-greek-cyrillic-armenian-georgian-hebrew-arabic-syriac-thaana-nko-devanagari-bengali-gurmukhi-gujarati-odia-v1`
for `g-14e09a7a713b5634`. Unicode calls the block Oriya. The stored
block name is `oriya` and the script filter is `Orya`. All 91 assigned
characters in U+0B00–U+0B7F have this script. The catalog contains
5,793 records. The two DER tables hold 4,096 and 1,697 records in
760,108 bytes.

All four normalization forms expand U+0B5C and U+0B5D into DDA or
DDHA plus U+0B3C nukta. In `ଡ଼` both outputs point back to [0, 3).
In `ଡ଼` the two ranges are [0, 3) and [3, 6). Nukta (class 7)
precedes virama (class 9) in canonical order.

AI, O and AU each decompose into vowel sign E followed by U+0B56,
U+0B3E or U+0B57 respectively. NFC and NFKC combine those pairs.
The vowel in `କୌ` retains both source ranges [3, 6) and [6, 9).
Strict IDNA gives `xn--8gcz5b7fpa` for both `ଓଡ଼ିଆ` and `ଓଡ଼ିଆ`.

Odia virama is an Indic_Conjunct_Break Linker. All 1,444 ordered
consonant pairs with intervening virama form one grapheme and one
word at all ten UTF-8 splits. After virama, ZWJ keeps `କ୍ଷ` together
and ZWNJ creates a break before SSA.

U+0B66–U+0B6F encode zero through nine. U+0B72–U+0B77 have exact
values 1/4, 1/2, 3/4, 1/16, 1/8 and 3/16 in code point order.
The [Odia study](tools/slm/UC9_ODIA.md) covers literal digits,
canonical search and original byte spans in cited notices.

## 14.14 UC-9 Tamil

| Additional block | Records |
|---|---:|
| Tamil | 72 |

Choose `latin-greek-cyrillic-armenian-georgian-hebrew-arabic-syriac-thaana-nko-devanagari-bengali-gurmukhi-gujarati-odia-tamil-v1`
for `g-c3538254d9484134`. The `tamil` block contains 72 assigned
characters at U+0B80–U+0BFF, all with script `Taml`. Tamil Supplement
has 51 more `Taml` characters outside this profile. The two DER tables
hold 4,096 and 1,769 records in 768,134 bytes.

NFC and NFKC compose independent AU (`ஔ` → `ஔ`) and the vowel signs O,
OO and AU (`கொ` → `கொ`, `கோ` → `கோ`, `கௌ` → `கௌ`). NFD and NFKD reverse
these four compositions. In `கோ` the composed OO retains both source
ranges [3, 6) and [6, 9). The single sign in `கோ` spans [3, 6).
Strict IDNA maps both spellings to `xn--clc2i`.

U+0BCD pulli has combining class 9 and Indic_Conjunct_Break Extend.
For each ordered pair of the 37 letters, the intervening pulli belongs
to the first grapheme and the second letter starts the next grapheme.
The whole sequence remains one word. The gate checks all 1,369 pairs
at all ten UTF-8 splits. ZWJ or ZWNJ after pulli stays in that first
grapheme. IDNA checks the joiner context separately.

U+0BE6–U+0BEF encode the decimal digits. U+0BF0–U+0BF2 encode ten,
one hundred and one thousand. U+0BF9 is the Tamil rupee sign.
The [Tamil study](tools/slm/UC9_TAMIL.md) covers retrieval with
literal numbers and byte-exact citations.

## 14.15 UC-9 Telugu

| Additional block | Records |
|---|---:|
| Telugu | 101 |

Choose `latin-greek-cyrillic-armenian-georgian-hebrew-arabic-syriac-thaana-nko-devanagari-bengali-gurmukhi-gujarati-odia-tamil-telugu-v1`
for `g-2a6dad3b16be859b`. The `telugu` block covers the 101 assigned
characters at U+0C00–U+0C7F. The `Telu` script filter selects these
same records. Unicode 17 added U+0C5C TELUGU ARCHAIC SHRII. A host
with an older Unicode database omits that comparison only. Both DER
tables together hold 4,096 + 1,870 records in 779,768 bytes.

The AI sign U+0C48 decomposes into U+0C46 E and U+0C56 AI LENGTH
MARK. NFC and NFKC compose this pair. In `కై` the AI sign retains
the byte ranges [3, 6) and [6, 9). In `కై` the sign spans [3, 6).
Strict IDNA maps either spelling to `xn--zoc6h`.

U+0C55 LENGTH MARK has class 84. When it intervenes between E and
the class-91 AI length mark, composition still proceeds. The output
AI sign in the sequence KA, E, LENGTH MARK, AI LENGTH MARK retains
[3, 6) and [9, 12). The intervening sign keeps [6, 9).

U+0C4D virama has Indic_Conjunct_Break Linker. All 1,521 ordered
consonant pairs with virama form one grapheme and one word at every
UTF-8 split. After virama, ZWJ preserves the conjunct and ZWNJ
creates a break before the next consonant.

U+0C66–U+0C6F are decimal digits. The seven historical fraction
digits encode coefficients. U+0C78–U+0C7B represent 0 through 3 for
odd powers of four. U+0C7C–U+0C7E represent 1 through 3 for even
powers. The [Telugu study](tools/slm/UC9_TELUGU.md) checks these
digits as literal terms alongside canonical search and citations.

## 14.16 UC-9 Kannada

| Additional block | Records |
|---|---:|
| Kannada | 92 |

Choose `latin-greek-cyrillic-armenian-georgian-hebrew-arabic-syriac-thaana-nko-devanagari-bengali-gurmukhi-gujarati-odia-tamil-telugu-kannada-v1`
for `g-41ba48395f3e7523`. The `kannada` block and the `Knda` script
filter select the same 92 records in U+0C80–U+0CFF. Unicode 15 added
U+0CF3 and Unicode 17 added U+0CDC KANNADA ARCHAIC SHRII. The pinned
catalog retains both on older hosts. The DER tables hold 4,096 and
1,962 records in a combined 790,210 bytes.

The vowel signs II, EE, AI, O and OO have canonical decompositions.
U+0CCB OO decomposes to U+0CCA O and U+0CD5 LENGTH MARK. O in turn
decomposes to U+0CC6 E and U+0CC2 UU. NFC and NFKC compose in reverse
order. Strict IDNA maps `ಕೋ`, `ಕೋ` and `ಕೋ` to `xn--nsc2i`.
The normalized sign in the last spelling retains the three original
byte ranges [3, 6), [6, 9) and [9, 12).

U+0CCD virama has Indic_Conjunct_Break Extend. Each of the 3,364
ordered letter pairs with intervening virama forms one word and
two extended grapheme clusters under Unicode 17. The first cluster
ends after virama. U+0CBC nukta has combining class 7 and precedes
class 9 virama in canonical order. The [Kannada study](tools/slm/UC9_KANNADA.md)
also tests digits U+0CE6–U+0CEF, source spans and retrieval.

## 14.17 UC-9 Malayalam

| Additional block | Records |
|---|---:|
| Malayalam | 118 |

Choose `latin-greek-cyrillic-armenian-georgian-hebrew-arabic-syriac-thaana-nko-devanagari-bengali-gurmukhi-gujarati-odia-tamil-telugu-kannada-malayalam-v1`
for `g-e3cfb13698cbb680`. The `malayalam` block and `Mlym` script
select the same 118 assigned characters in U+0D00–U+0D7F. The two
DER pages hold 4,096 and 2,080 records in 804,062 bytes.

Vowel signs O, OO and AU decompose to E + AA, EE + AA and E + AU
length mark respectively. NFC matches `കൊ` to `കൊ` while the sign
retains both original byte ranges [3, 6) and [6, 9). `കൌ` (U+0D4C)
and `കൗ` (U+0D57) remain distinct. A chillu letter and a sequence
of consonant, virama and ZWJ also remain distinct under NFC. The
identifier skeleton can still flag `ൻ` and `ന്‍` as confusable.

The 38 consonants U+0D15–U+0D3A give 1,444 ordered pairs. Each
pair joined by U+0D4D VIRAMA forms one extended grapheme cluster.
U+0D3B and U+0D3C also have combining class 9 but their Indic
conjunct property is Extend, so they cannot replace the linker.
The [Malayalam study](tools/slm/UC9_MALAYALAM.md) checks exact
rational values down to 1/160, digits and source spans.

## 14.18 UC-9 Sinhala

| Additional block | Records |
|---|---:|
| Sinhala | 91 |
| Sinhala Archaic Numbers | 20 |

Choose `latin-greek-cyrillic-armenian-georgian-hebrew-arabic-syriac-thaana-nko-devanagari-bengali-gurmukhi-gujarati-odia-tamil-telugu-kannada-malayalam-sinhala-v1`
for `g-a5bd0b5916e233e1`. The `Sinh` script filter admits both blocks.
The 6,287 records occupy 817,986 DER bytes across pages of 4,096
and 2,191. Lith digits U+0DE6–U+0DEF have decimal values 0–9.
The archaic numerals U+111E1–U+111F4 encode units, tens, 100 and
1,000. They have category No and occupy four UTF-8 bytes apiece.

The four canonical vowel mappings include recursive U+0DDD.
NFC equates `කෝ`, `කෝ` and `කෝ`. The last form retains all three
original ranges [3, 6), [6, 9) and [9, 12) for the composed sign.
U+0DCA AL-LAKUNA has combining class 9 and InCB Extend.
Each of 3,481 ordered letter pairs separated by that sign spans
one word and two extended graphemes. A joiner may change the
byte offsets even when display removes it. The [Sinhala study](tools/slm/UC9_SINHALA.md)
also tests CONTEXTJ, identifiers and literal evidence from two revisions.

## 14.19 UC-9 Thai

| Additional block | Records |
|---|---:|
| Thai | 87 |

Choose `latin-greek-cyrillic-armenian-georgian-hebrew-arabic-syriac-thaana-nko-devanagari-bengali-gurmukhi-gujarati-odia-tamil-telugu-kannada-malayalam-sinhala-thai-v1`
for `g-3c205ee96e659ad4`. U+0E01–U+0E3A and U+0E3F–U+0E5B
bring the catalog to 6,374 records in pages of 4,096 and 2,278
(828,085 DER bytes). The `Thai` script filter selects 86 records.
The baht sign has script `Zyyy`. U+0E50–U+0E59 encode decimal digits.

NFC maps `กุ่` to `กุ่`. The output retains original byte intervals
[0, 3), [6, 9) and [3, 6) in that order. Equal classes remain stable.
SARA AM (U+0E33) stays distinct from U+0E4D U+0E32 in NFC. Compatibility
normalization and UTS #46 map it to that pair. Default word boundaries
do not implement Thai dictionary segmentation. DUCET contracts a preposed
vowel with the following letter. See the [Thai study](tools/slm/UC9_THAI.md)
for notice retrieval and [batching](tools/unicode/LOOKUP.md#batched-lookup).

## 14.20 UC-9 Lao

| Additional block | Records |
|---|---:|
| Lao | 83 |

All 83 assigned scalars in U+0E80–U+0EFF have script `Laoo`.
The catalog holds 6,457 records, including 55 new letters of category
Lo, one Lm, 17 nonspacing marks and ten decimal digits. Two DER pages
hold 4,096 and 2,361 records. The 837,326 encoded bytes leave 211,250
bytes and 1,735 record slots under the current limits.

In `ທຸ່ງໄຫຫີນ`, NFC places the lower sign before the tone. The first
three output scalars point back to input byte ranges [0,3), [6,9) and
[3,6). The Pali virama has combining class 9, the lower vowels 118 and
the tones 122. Equal classes preserve input order. The gate checks all
540 letter, lower-sign and tone triples in both input orders, including
UTF-8 splits. The five preposed vowels also exercise 225 DUCET
contractions. Default word boundaries do not recover lexical words.

NFC preserves `ຳ`, `ໜ` and `ໝ`. Compatibility normalization expands
them to `ໍາ`, `ຫນ` and `ຫມ` respectively. Domain processing applies
the UTS #46 mappings. A matching skeleton or primary collation weight
alone never identifies a source row. [The study](tools/slm/UC9_LAO.md)
checks canonical matching, original spans and role-sensitive retrieval.

## 14.21 UC-9 Tibetan

| Additional block | Records |
|---|---:|
| Tibetan | 211 |

Of the 211 assigned characters in U+0F00–U+0FFF, 207 have script
`Tibt`. U+0FD5 through U+0FD8 are Common (`Zyyy`). The catalog has
6,668 records in 59 blocks. Its two DER pages contain 4,096 and 2,572
records. The 863,055 bytes leave 185,521 bytes and 1,524 slots.
Keep decimal digits distinct from the ten half digits. U+0F33 has
numeric value −1/2 and must retain the signed numerator.

NFC expands all 17 canonical exclusions. For example, `དྷ` expands to
`དྷ`. Both normalized scalars cite the same three source bytes. NFC
reorders `ཀཱི` to `ཀཱི`, so the original byte ranges appear in the order
[0,3), [6,9), [3,6). U+0F77 and U+0F79 expand only in compatibility
forms. The class of the encoded scalar alone cannot identify an NFC
boundary. U+0F73 has class zero and decomposes into two nonstarters.

Default UAX #29 boundaries keep a base and its subjoined letter together.
The notice index splits at the tsheg in `ལྷ་ས` and retains the shad
or double shad in the cited bytes. These are mechanical boundaries.
[The AIS-5 study](tools/slm/UC9_TIBETAN.md) checks byte splits,
source and normalized boundaries and the scalar token inventory.

## 14.22 UC-9 Hangul storage

| Additional block | Records |
|---|---:|
| Hangul Jamo | 256 |
| Hangul Compatibility Jamo | 94 |
| Hangul Jamo Extended-A | 29 |
| Hangul Syllables | 11172 |
| Hangul Jamo Extended-B | 72 |

The opt-in `hangul-storage-v1` generation has 18,291 assigned characters
in 64 blocks. The Hangul Syllables range ends at U+D7A3. The gap through
U+D7AF contains no records. The storage profile leaves the 23 language
profiles, normalization tables, training splits and default generation
unchanged. Algorithmic Hangul decomposition stays in the normalization
engine. A missing explicit UnicodeData mapping stays absent on the wire.

**Storage contract.** A trusted generation selects `UnicodeRecordShards`.
Use `load_records(path, records_sha256=pin, sharded=True)` for this root.
The first OCTET STRING holds a DER `UnicodeShardManifest` of at most 2,048
bytes. Version 1 commits to the total row count, the SHA-256 of the ordered
`ids.txt` bytes and a directory of 3–16 tables. The second OCTET STRING
concatenates canonical `UnicodeRecords` tables. Each table has at most
4,096 records and 1 MiB. Every table except the last is full. The complete
file, including DER headers, is bounded at 16,779,280 bytes.

Each entry gives the zero-based global row ordinal of its first record,
row count, first and last scalar, byte length and SHA-256. Row and byte
intervals start at zero and cover the publication once. Scalar intervals
must increase strictly and may omit unassigned or out-of-profile code
points. Check actual endpoints and every decoded row against the directory.
The outer digest authenticates the complete selection of tables. Replacing
a table and computing a fresh leaf digest cannot change the pinned image.

**Identity and access.** The primary key is `U+` followed by the uppercase
hexadecimal scalar padded to at least four digits. Hash the keys as ASCII,
each followed by LF. Ordinals belong to one generation and may move when
a new block is inserted. Resolve keys again after changing generation.
Catalog ranges are inclusive. Native field descriptors borrow absolute
byte offsets into the entire immutable file.

**Measured publication.** Generation `g-a1a79305c214b9dd` uses 1,991,206
DER bytes with a 339-byte shard manifest. Four tables have 4,096 rows
and the fifth has 1,907. The separate database catalog manifest is
236,444 bytes and stores 5,122 of 17,733 possible joint cells. The
[storage gate](tools/unicode/hangul_storage_checks.py) verifies all four
boundaries and reconstructs each earlier DER digest from the same rows.

```sh
python3 training/tools/unicode/verify_unicode.py --group hangul-storage
python3 training/tools/unicode/generation.py --publish --profile hangul-storage-v1 --root build/hangul
python3 training/tools/unicode/native_build.py --profile hangul-storage-v1 --out build/hangul-native
python3 training/tools/unicode/verify_native.py --built build/hangul-native
```


## 14.23 UC-9 Hangul

The twenty-fourth record profile uses the exact generation in
[§14.22](#1422-uc-9-hangul-storage). `HANGUL` and `HANGUL_STORAGE`
denote the same pin. A syllable record retains its range fields.
`CharacterRecord.resolved_name` computes its Unicode name from the
leading, vowel and trailing short names in Unicode 17 §3.12. The
leading IEUNG contributes the empty string. The final IEUNG contributes NG.
The host differential checks all four normalization forms independently.
An API exposing only explicit decompositions returns an empty mapping
for each syllable. An API exposing algorithmic mappings must return
the exact conjoining Jamo sequence for every syllable.

For a modern syllable at offset *s* from U+AC00, divide by 588 to obtain
the leading index and divide the remainder by 28 to obtain the vowel
and trailing indices. Zero trailing index means no final. The three
bases are U+1100, U+1161 and U+11A7. Compose adjacent modern L and V
first, then an optional T. An LV syllable can also accept a trailing
consonant directly. U+11A7 itself cannot serve as a final. Extended Jamo
and intervening combining marks must never cause a spurious composition.

The [Hangul gate](tools/unicode/hangul_checks.py) enumerates 19 × 21 × 28
spellings. Each has the same full collation key as its composed syllable.
It occupies one grapheme cluster and retains all six or nine input bytes
as two or three contributors to its NFC token. Adjacent syllables in
`한글` form two grapheme clusters in one word. All 94 compatibility Jamo
retain their spelling in NFC and NFD. Compatibility normalization expands
them using their recorded mappings. It cannot guess that the last
consonant of `ㄱㅏㄱ` means a final.

[Notice queries](tools/unicode/hangul_notices.py) match composed and
decomposed spellings of 서울 and 부산 in both directions. They retain
original byte spans through a revision. Compatibility lookalikes, missing
qualifiers and mismatched quoted phrases must not authorize a citation.
The [training study](tools/slm/UC9_HANGUL.md) keeps the original splits,
checkpoints and earlier record profiles as controls.

## 15. Experimental SLM-1 consumer

The [record profile](tools/slm/README.md) reads each pinned DER
generation. Its scalar alignment, records digest and empty control-token
list extend the base v2 tokenizer. Normalization binds the full selected
generation digest. The strict input path refuses invalid UTF-8, missing
records and changed feature rows. The [paired transfer study](tools/slm/UC9_RESULTS.md)
checks original byte contributors, visited character IDs, exact feature
table pins and category projection replay. Use trusted local inputs.

## 16. Gates

`training/tools/unicode/verify_unicode.py` runs every group offline.
`training/tools/unicode/verify_unicode_langref.py` can also run independently.

| Group | Witness |
|---|---|
| pins | Exact inventory, sizes, bytes, refusals and staged reproduction |
| ranges | Grammar, bounds, ordering, defaults, nonempty coverage |
| block-catalog | Rebuild identity, all endpoints and gaps, postings, paths, locators, stale and mismatched inputs |
| character-pins | Inventory closure, limits, exact partitions and atomic reproduction |
| unicode-data | Explicit rows, field grammar, numeric consistency, order and age coverage |
| ages | Age syntax, bounds, defaults, overlap across release groups and known points |
| expansion | Strict pairs, interior ages, exact key and age stream against Age minus noncharacters, field digest |
| alias-pins | Exact inventory, notice, header and digest checks; only publish a complete, parseable profile |
| aliases | All spellings round-trip, scoped collisions and malformed inputs refuse, typed name lists and source keys agree |
| script-pins | Exact inventory, notice, headers, digest, alias validation and atomic reproduction |
| scripts | Strict ranges, defaults, set consistency, UnicodeData coverage and full-domain lookup digest |
| core-pins | Whole-line reconstruction, exact source and notice, stale and malformed inputs, atomic reproduction |
| core | Binary and InCB grammar, independent property ranges, default and reserved points, whole-domain replay |
| proplist-pins | Closed source and notice inventory, stale or rehashed malformed input, atomic reproduction |
| proplist | Binary grammar, property overlaps, distinct whitespace flags, noncharacters, false defaults and full replay |
| case-pins | Both case files and notice, stale and rehashed invalid inputs, atomic reproduction |
| case | Status alternatives, conditional and empty mappings, base coverage, simple mapping agreement and replay |
| grammar | The join rejects rehashed bad hex, missing delimiter and unmatched First outside the stage, identifying the source and line |
| records | Independent exact membership, defaults, all-field replay, age-bounded host comparison and exact exceptions |
| idna-pins | IDNA profile, closed ranges, joining types, escapes, TestV2 grammar and reproduction |
| punycode | All RFC samples, invalid digits, scalar, size and overflow boundaries |
| schema | Character projection, release vocabulary, JSON twin, malformed and incomplete rows |
| character-order | Cross-plane numeric sort, locators, file order, schema and order identity |
| normalization-pins | All parts and notice, malformed defaults, ranges, folds and vectors, interrupted and complete reproduction |
| normalize | All twenty identities per row, every other scalar, quick vs full, stable host overlap, full folds and NFKC_CF |
| collation-pins | Archive and member digests, exact inventory, bounded extraction, malformed DUCET and vector refusal |
| security-pins | Closed inventory, status/type agreement, re-pinned invalid rows, summary classes, intentional pairs and reproduction |
| security | All mappings and assigned minima, logical keys, LTR boundary, six levels, script and decimal mixing, negative identifiers |
| idna | Nontransitional Unicode and ASCII results, error bits, flags, decoded Bidi domains, ContextJ and DNS limits |
| build | Reproducible catalog, full scan vs postings, statistics, groups, CLI pages, primary order vs full keys and stale inputs |
| collate | Both SHORT suites, contraction blocking, expansions, shifted runs and every implicit-weight family |
| generation | Exact identity, pin-only update, interrupted promotion, reader spanning a publish, parent and CLI replay, incompatible or partial sets |
| training-imports | Only the differential oracle imports host Unicode data |
| training-tables | Byte-exact regeneration from a fresh publication, complete mapping equality, whitespace, stale and mixed pin refusals |
| training-text | Pinned corpus, policy and tokenizer bytes, unversioned v1, control handling, lexical revision and query mismatch |
| records-der | X.680 and hand-bound DER, BER normalization, bounds, fixture, receipt and every projected column |
| segment-pins | Closed inventory, rehashed malformed ranges and vectors, version checks and atomic reproduction |
| segment | Default grapheme and word vectors at every scalar and byte split, final flush and installed data parity |
| slm-1 | Experimental scalar BPE and DER features, all admitted blocks, raw origins, strict refusals and receipt replay. The model study is separate from conformance. |
| legality | SLM-2 structural refusals, live source scope, immutable Unicode generation, temperature-independent eligibility and pre-delivery revocation |
| pricing | SLM-2 mask and scan costs, Q8 crossover, hot factors and the recorded plan decisions |
| fusion | SLM-3 unsharded reference, native Q15 shard merge, two-stage cascade, integer sum, local masks, cross-boundary ties and live revocation |
| envelope | SLM-4 canonical DER, typed BER normalization, C/Python structural parity, candidate replay across roots and fresh source checks |
| projection | SLM-5 frozen BCIRQ8, scalar Q15 parity, independent builds, runtime and framework boundaries |
| offline-rag | Snapshot-backed file, download and link citations with fresh DER replay, denial and abstention |
| reasoning | SLM-6 generation-bound IDNA, collation and security decisions ignore score permutations and enforce budgets |
| prealign | SLM-7 full UCA distances, fixed primary bits and table-derived targets on disjoint scalar splits |
| greek | UC-9 cumulative Greek and Latin pins, full DER and catalog parity, script joins, scalar features and verified search |
| cyrillic | Six blocks, both control row pins, DER, case and script joins, supplementary marks, mixed-script security and byte origins |
| cyrillic-notices | Two Cyrillic notice revisions, script substitutions, contextual ambiguity, denial and byte citations |
| armenian | Armenian joins and ligature expansion, older pins, case, full stop, lookalikes and verified search |
| georgian | Three Georgian blocks, case pairs, script extensions, digit boundaries and mixed-script controls |
| armenian-georgian-notices | Revisions, scoped punctuation, protected citations, clarification and denials |
| bidi | Unicode 17 BidiCharacterTest and BidiTest, exact levels and permutations, pinned brackets, mirrors and joining data |
| hebrew | All Hebrew rows, mixed-script skeletons, reordering, original spans and earlier pins |
| arabic | Eight blocks, joining controls, supplementary scalars, DER partition invariants, lookup and replay |
| hebrew-arabic-notices | RTL delimiters, canonical equivalents, quoted order, denials and literal citations |
| syriac | Two assigned ranges, earlier pins, Alaph and Dalath Rish, joining controls, display origins, policies and DER pages |
| syriac-notices | Timetable revisions, native stops, canonical marks, ambiguity, scoped denials and byte citations |
| thaana | All assigned letters and signs, grapheme and UTF-8 splits, display origins, IDNA, feature pins and DER pages |
| thaana-notices | Literal vowel length and sukun, changed facts, disambiguation, denied access and cited byte ranges |
| nko | All assigned scalars, digit values and order, tone origins, joining, UTF-8 splits, IDNA, feature pins and DER pages |
| nko-notices | Tone order, punctuation, literal digits, ambiguity, changed facts, access denials and cited bytes |
| devanagari | Three blocks, composition exclusions, nukta order, GB9c, joining controls, IDNA, feature pins and DER pages |
| devanagari-notices | Canonical spellings, danda boundaries, virama and digit distinctions, changed facts and cited bytes |
| bengali | Bengali script, numeric values, two-part vowels, nukta exclusions, GB9c, IDNA, feature pins and DER pages |
| bengali-notices | Literal nukta, vowel and digit distinctions, abbreviations, changed facts, access denials and original bytes |
| gurmukhi | Gurmukhi assignments, digits, nukta, addak, virama, vowel spans, IDNA, feature pins and DER pages |
| gurmukhi-notices | Punjabi notices, canonical variants, literal marks and digits, qualifiers, access denials and citations |
| gujarati | Gujarati assignments, numbers, nukta order, virama conjuncts, vowel signs, IDNA, feature pins and DER pages |
| gujarati-notices | Gujarati notices, reordered marks, distinct vowel signs and digits, qualifiers, access denials and citations |
| odia | Oriya block, fractions, nukta exclusions, vowel composition, conjuncts, IDNA, feature pins and DER pages |
| odia-notices | Odia notices, canonical spellings, literal terms, qualifiers, denials and original citations |
| tamil | Tamil block, split vowels, pulli, numbers, IDNA, collation, identifiers and training pins |
| tamil-notices | Original byte citations, pulli, O versus OO, native digits and quoted order |
| telugu | Telugu block, AI composition, virama, fraction digits, collation, IDNA and training pins |
| telugu-notices | Original byte citations, AI versus E, virama, digits and quoted order |
| kannada | Kannada block, five vowel compositions, virama, digits, collation, IDNA and training pins |
| kannada-notices | Original byte citations, OO versus O, virama, digits and quoted order |
| knowledge-epoch | Bind source and ordinary lookups, reject mixed reads before pricing and recheck authority before release |
| malayalam | Malayalam block, split vowels, chillu letters, conjuncts, fractions, IDNA and training pins |
| malayalam-notices | Original bytes, virama, chillu N, digits, qualifiers and quoted order |
| query-program | Compare decisions, weighted prices, executed Q15 rows and dispatch proofs against the frozen request inventory |
| query-batch | Masked union, fractional charges, Q15 parity, request cache and live authority |
| equijoin | Typed merge and postings joins, exact bag sizes, role masks and live authority |
| sinhala | Both Sinhala blocks, recursive vowel signs, virama, digits, archaic numerals, IDNA and training pins |
| sinhala-notices | Original bytes, vowel length, virama, digits, qualifiers and quoted order |
| thai | Assigned Thai, baht, digits, tones, SARA AM, contextual collation, IDNA and training pins |
| thai-notices | Original UTF-8, canonical mark order, quoted phrases, digits and directions |
| lao | Repertoire, compatibility digraphs, preposed vowels, combining marks, UCA, identifiers and IDNA |
| lao-notices | Lao timetable revisions, native digits, canonical equivalence and literal byte citations |
| tibetan | Tibetan stacks, composition exclusions, mark order, signed half digits, UCA, identifiers and IDNA |
| tibetan-notices | Tibetan shad boundaries, native digits, revision changes and exact source citations |
| hangul-storage | Five canonical tables, global row IDs and ranges, corrupt directories, mixed tables and 23 historical DER pins |
| hangul | Modern syllables, Jamo, algorithmic names, raw contributors, normalization, boundaries, collation and domains |
| hangul-notices | Korean notices, canonical queries, original spans, changed revisions, ambiguity and abstention |
| documents | Prose retrieval with byte spans, ambiguity beyond top-k, quoted order, access changes and fresh replay |
| langref | Source inventory, declared columns, types, roles, nullability, Latin blocks, counts and group names agree both ways |

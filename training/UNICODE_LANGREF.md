# Unicode database reference — UC-1a

Normative for the **blocks** profile only. The [Unicode roadmap](UNICODE_ROADMAP.md)
specifies future profiles. [The database reference](TRAINING_LANGREF.md)
governs the shared planner, predicates and sidecar formats.

## 1. Inputs

[The pin manifest](formats/unicode/ucd/17.0.0/PINS.json) fixes the exact inventory,
URLs, sizes, SHA-256 values and pin date. Both inputs are distributed under
[Unicode-3.0](formats/unicode/ucd/17.0.0/LICENSE); keep the notice with copies.

| File | Version or notice |
|---|---|
| Blocks.txt | 17.0.0 |
| LICENSE | Unicode-3.0 |

Run from the repository root. All commands except the optional reproduction
read local files only. Each output must be a fresh directory.

```sh
python3 training/tools/unicode/fetch.py
python3 training/tools/unicode/blocks.py --out build/training/blocks --lookup U+0041 --lookup U+2FE0
python3 training/tools/unicode/verify_unicode.py
# Optional: reproduce the reviewed bytes without changing the tracked pins.
python3 training/tools/unicode/fetch.py --fetch build/training/ucd-reproduction
```

The reviewed pin file is the trust root. Each file, including the manifest, is
bounded to 32 KiB with LF endings. Reject unknown or missing inputs, wrong
headers, byte drift, redirects and partial downloads. A changed upstream notice
requires review. Never regenerate expected hashes from the bytes under test.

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

## 16. Gates

`training/tools/unicode/verify_unicode.py` runs every group offline.
`training/tools/unicode/verify_unicode_langref.py` can also run independently.

| Group | Witness |
|---|---|
| pins | Exact inventory, sizes, bytes, refusals and staged reproduction |
| ranges | Grammar, bounds, ordering, defaults, nonempty coverage |
| block-catalog | Rebuild identity, all endpoints and gaps, postings, paths, locators, stale and mismatched inputs |
| langref | Source inventory, declared column order, types, roles and group names agree both ways |

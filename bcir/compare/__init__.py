"""IF-8: the comparator harness's oracle side.

`schema` is a neutral type language and the four datasets of the Rust serialization benchmark
written in it, with the value tape every comparator's driver reads and writes; `stats` is the
paired-ratio arithmetic and the claim rule (`docs/BCIR_INTERFACE_PHASE_ROADMAP.md` §4.3). The
comparators themselves are built, never imported: `tools/compare/compare.py` fetches them at
pinned revisions and runs them beside BCIR's generated codecs.
"""

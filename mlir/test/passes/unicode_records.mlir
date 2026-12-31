// RUN: bcir-opt -bcir-verify %s | FileCheck %s

bcir.asn1.module @BCIR_Unicode attributes {
  oid = array<i64: 1, 3, 6, 1, 4, 1, 62596, 5>,
  rules = #bcir.asn1_rules<der>,
  default_tagging = #bcir.asn1_tagging<implicit>
} {
  bcir.asn1.type @Scalar attributes { kind = "primitive", universal = 2 : i64, constraint_low = 0 : i64, constraint_high = 1114111 : i64 } {
  }
  bcir.asn1.type @U8 attributes { kind = "primitive", universal = 2 : i64, constraint_low = 0 : i64, constraint_high = 255 : i64 } {
  }
  bcir.asn1.type @U16 attributes { kind = "primitive", universal = 2 : i64, constraint_low = 0 : i64, constraint_high = 65535 : i64 } {
  }
  bcir.asn1.type @U32 attributes { kind = "primitive", universal = 2 : i64, constraint_low = 0 : i64, constraint_high = 4294967295 : i64 } {
  }
  bcir.asn1.type @Numerator attributes { kind = "primitive", universal = 2 : i64, constraint_low = -9223372036854775807 : i64, constraint_high = 9223372036854775807 : i64 } {
  }
  bcir.asn1.type @Denominator attributes { kind = "primitive", universal = 2 : i64, constraint_low = 1 : i64, constraint_high = 9223372036854775807 : i64 } {
  }
  bcir.asn1.type @ScriptIndex attributes { kind = "primitive", universal = 2 : i64, constraint_low = 0 : i64, constraint_high = 173 : i64 } {
  }
  bcir.asn1.type @BlockIndex attributes { kind = "primitive", universal = 2 : i64, constraint_low = 0 : i64, constraint_high = 345 : i64 } {
  }
  bcir.asn1.type @Label attributes { kind = "primitive", universal = 12 : i64, size_low = 1 : i64, size_high = 256 : i64 } {
  }
  bcir.asn1.type @Flag attributes { kind = "primitive", universal = 1 : i64 } {
  }
  bcir.asn1.type @IdentifierBits attributes { kind = "primitive", universal = 3 : i64, size_low = 12 : i64, size_high = 12 : i64 } {
  }
  bcir.asn1.type @PropertyBits attributes { kind = "primitive", universal = 3 : i64, size_low = 57 : i64, size_high = 57 : i64 } {
  }
  bcir.asn1.type @Category attributes { kind = "primitive", universal = 10 : i64 } {
  }
  bcir.asn1.type @BidiClass attributes { kind = "primitive", universal = 10 : i64 } {
  }
  bcir.asn1.type @DecompositionKind attributes { kind = "primitive", universal = 10 : i64 } {
  }
  bcir.asn1.type @IdentifierStatus attributes { kind = "primitive", universal = 10 : i64 } {
  }
  bcir.asn1.type @DomainStatus attributes { kind = "primitive", universal = 10 : i64 } {
  }
  bcir.asn1.type @AliasKind attributes { kind = "primitive", universal = 10 : i64 } {
  }
  bcir.asn1.type @Mapping attributes { kind = "sequence_of", element = @Scalar, size_low = 1 : i64, size_high = 18 : i64 } {
  }
  bcir.asn1.type @NameAlias attributes { kind = "sequence" } {
    bcir.asn1.component { name = "name", type = @Label, tag = 0 : i64, tagging = #bcir.asn1_tagging<implicit> }
    bcir.asn1.component { name = "kind", type = @AliasKind, tag = 1 : i64, tagging = #bcir.asn1_tagging<implicit> }
  }
  bcir.asn1.type @Aliases attributes { kind = "sequence_of", element = @NameAlias, size_low = 0 : i64, size_high = 32 : i64 } {
  }
  bcir.asn1.type @Rational attributes { kind = "sequence" } {
    bcir.asn1.component { name = "num", type = @Numerator, tag = 0 : i64, tagging = #bcir.asn1_tagging<implicit> }
    bcir.asn1.component { name = "den", type = @Denominator, tag = 1 : i64, tagging = #bcir.asn1_tagging<implicit> }
  }
  bcir.asn1.type @Collation attributes { kind = "sequence" } {
    bcir.asn1.component { name = "primary", type = @U32, tag = 0 : i64, tagging = #bcir.asn1_tagging<implicit> }
    bcir.asn1.component { name = "secondary", type = @U16, tag = 1 : i64, tagging = #bcir.asn1_tagging<implicit> }
    bcir.asn1.component { name = "tertiary", type = @U16, tag = 2 : i64, tagging = #bcir.asn1_tagging<implicit> }
    bcir.asn1.component { name = "variable", type = @Flag, tag = 3 : i64, tagging = #bcir.asn1_tagging<implicit> }
  }
  bcir.asn1.type @Identifier attributes { kind = "sequence" } {
    bcir.asn1.component { name = "status", type = @IdentifierStatus, tag = 0 : i64, tagging = #bcir.asn1_tagging<implicit> }
    bcir.asn1.component { name = "types", type = @IdentifierBits, tag = 1 : i64, tagging = #bcir.asn1_tagging<implicit> }
  }
  bcir.asn1.type @Domain attributes { kind = "sequence" } {
    bcir.asn1.component { name = "status", type = @DomainStatus, tag = 0 : i64, tagging = #bcir.asn1_tagging<implicit> }
    bcir.asn1.component { name = "mapping", type = @Mapping, tag = 1 : i64, tagging = #bcir.asn1_tagging<implicit>, optional }
  }
  bcir.asn1.type @Age attributes { kind = "sequence" } {
    bcir.asn1.component { name = "major", type = @U8, tag = 0 : i64, tagging = #bcir.asn1_tagging<implicit> }
    bcir.asn1.component { name = "minor", type = @U8, tag = 1 : i64, tagging = #bcir.asn1_tagging<implicit> }
  }
  bcir.asn1.type @SimpleCase attributes { kind = "sequence" } {
    bcir.asn1.component { name = "upper", type = @Scalar, tag = 0 : i64, tagging = #bcir.asn1_tagging<implicit> }
    bcir.asn1.component { name = "lower", type = @Scalar, tag = 1 : i64, tagging = #bcir.asn1_tagging<implicit> }
    bcir.asn1.component { name = "title", type = @Scalar, tag = 2 : i64, tagging = #bcir.asn1_tagging<implicit> }
  }
  bcir.asn1.type @UnicodeCharacterRecord attributes { kind = "sequence" } {
    bcir.asn1.component { name = "codePoint", type = @Scalar, tag = 0 : i64, tagging = #bcir.asn1_tagging<implicit> }
    bcir.asn1.component { name = "generalCategory", type = @Category, tag = 1 : i64, tagging = #bcir.asn1_tagging<implicit> }
    bcir.asn1.component { name = "script", type = @ScriptIndex, tag = 2 : i64, tagging = #bcir.asn1_tagging<implicit> }
    bcir.asn1.component { name = "block", type = @BlockIndex, tag = 3 : i64, tagging = #bcir.asn1_tagging<implicit> }
    bcir.asn1.component { name = "ccc", type = @U8, tag = 4 : i64, tagging = #bcir.asn1_tagging<implicit> }
    bcir.asn1.component { name = "bidiClass", type = @BidiClass, tag = 5 : i64, tagging = #bcir.asn1_tagging<implicit> }
    bcir.asn1.component { name = "decomposition", type = @Mapping, tag = 6 : i64, tagging = #bcir.asn1_tagging<implicit>, optional }
    bcir.asn1.component { name = "decompositionType", type = @DecompositionKind, tag = 7 : i64, tagging = #bcir.asn1_tagging<implicit>, optional }
    bcir.asn1.component { name = "numeric", type = @Rational, tag = 8 : i64, tagging = #bcir.asn1_tagging<implicit>, optional }
    bcir.asn1.component { name = "uca", type = @Collation, tag = 9 : i64, tagging = #bcir.asn1_tagging<implicit> }
    bcir.asn1.component { name = "confusableClass", type = @Scalar, tag = 10 : i64, tagging = #bcir.asn1_tagging<implicit> }
    bcir.asn1.component { name = "identifier", type = @Identifier, tag = 11 : i64, tagging = #bcir.asn1_tagging<implicit> }
    bcir.asn1.component { name = "idna", type = @Domain, tag = 12 : i64, tagging = #bcir.asn1_tagging<implicit> }
    bcir.asn1.component { name = "age", type = @Age, tag = 14 : i64, tagging = #bcir.asn1_tagging<implicit> }
    bcir.asn1.component { name = "name", type = @Label, tag = 15 : i64, tagging = #bcir.asn1_tagging<implicit>, optional }
    bcir.asn1.component { name = "aliases", type = @Aliases, tag = 16 : i64, tagging = #bcir.asn1_tagging<implicit> }
    bcir.asn1.component { name = "simpleCase", type = @SimpleCase, tag = 17 : i64, tagging = #bcir.asn1_tagging<implicit> }
    bcir.asn1.component { name = "properties", type = @PropertyBits, tag = 18 : i64, tagging = #bcir.asn1_tagging<implicit> }
  }
  bcir.asn1.type @UnicodeRecords attributes { kind = "sequence_of", element = @UnicodeCharacterRecord, size_low = 1 : i64, size_high = 4096 : i64 } {
  }
  bcir.asn1.type @UnicodeRecordPages attributes { kind = "sequence_of", element = @UnicodeRecords, size_low = 2 : i64, size_high = 2 : i64 } {
  }
  bcir.asn1.type @Digest attributes { kind = "primitive", universal = 4 : i64, size_low = 32 : i64, size_high = 32 : i64 } {
  }
  bcir.asn1.type @UnicodeShard attributes { kind = "sequence" } {
    bcir.asn1.component { name = "base", type = @U32, tag = 0 : i64, tagging = #bcir.asn1_tagging<implicit> }
    bcir.asn1.component { name = "count", type = @U16, tag = 1 : i64, tagging = #bcir.asn1_tagging<implicit> }
    bcir.asn1.component { name = "first", type = @Scalar, tag = 2 : i64, tagging = #bcir.asn1_tagging<implicit> }
    bcir.asn1.component { name = "last", type = @Scalar, tag = 3 : i64, tagging = #bcir.asn1_tagging<implicit> }
    bcir.asn1.component { name = "octets", type = @U32, tag = 4 : i64, tagging = #bcir.asn1_tagging<implicit> }
    bcir.asn1.component { name = "digest", type = @Digest, tag = 5 : i64, tagging = #bcir.asn1_tagging<implicit> }
  }
  bcir.asn1.type @ShardDirectory attributes { kind = "sequence_of", element = @UnicodeShard, size_low = 3 : i64, size_high = 16 : i64 } {
  }
  bcir.asn1.type @UnicodeShardManifest attributes { kind = "sequence" } {
    bcir.asn1.component { name = "version", type = @U8, tag = 0 : i64, tagging = #bcir.asn1_tagging<implicit> }
    bcir.asn1.component { name = "rows", type = @U32, tag = 1 : i64, tagging = #bcir.asn1_tagging<implicit> }
    bcir.asn1.component { name = "rowIds", type = @Digest, tag = 2 : i64, tagging = #bcir.asn1_tagging<implicit> }
    bcir.asn1.component { name = "shards", type = @ShardDirectory, tag = 3 : i64, tagging = #bcir.asn1_tagging<implicit> }
  }
  bcir.asn1.type @ManifestBytes attributes { kind = "primitive", universal = 4 : i64, size_low = 1 : i64, size_high = 2048 : i64 } {
  }
  bcir.asn1.type @ShardBytes attributes { kind = "primitive", universal = 4 : i64, size_low = 1 : i64, size_high = 16777216 : i64 } {
  }
  bcir.asn1.type @UnicodeRecordShards attributes { kind = "sequence" } {
    bcir.asn1.component { name = "manifest", type = @ManifestBytes, tag = 0 : i64, tagging = #bcir.asn1_tagging<implicit> }
    bcir.asn1.component { name = "payload", type = @ShardBytes, tag = 1 : i64, tagging = #bcir.asn1_tagging<implicit> }
  }
  bcir.asn1.type @QueryCodes attributes { kind = "primitive", universal = 4 : i64, size_low = 2 : i64, size_high = 8192 : i64 } {
  }
  bcir.asn1.type @ScoreBytes attributes { kind = "primitive", universal = 4 : i64, size_low = 8 : i64, size_high = 8 : i64 } {
  }
  bcir.asn1.type @Charge attributes { kind = "primitive", universal = 2 : i64, constraint_low = 0 : i64, constraint_high = 9223372036854775807 : i64 } {
  }
  bcir.asn1.type @Pressures attributes { kind = "sequence_of", element = @U8, size_low = 8 : i64, size_high = 8 : i64 } {
  }
  bcir.asn1.type @Axes attributes { kind = "sequence_of", element = @Charge, size_low = 12 : i64, size_high = 12 : i64 } {
  }
  bcir.asn1.type @Labels attributes { kind = "sequence_of", element = @Label, size_low = 0 : i64, size_high = 128 : i64 } {
  }
  bcir.asn1.type @QuerySpace attributes { kind = "sequence" } {
    bcir.asn1.component { name = "name", type = @Label, tag = 0 : i64, tagging = #bcir.asn1_tagging<implicit> }
    bcir.asn1.component { name = "model", type = @Label, tag = 1 : i64, tagging = #bcir.asn1_tagging<implicit> }
    bcir.asn1.component { name = "revision", type = @Label, tag = 2 : i64, tagging = #bcir.asn1_tagging<implicit> }
    bcir.asn1.component { name = "dimension", type = @U16, tag = 3 : i64, tagging = #bcir.asn1_tagging<implicit> }
    bcir.asn1.component { name = "shard", type = @U32, tag = 4 : i64, tagging = #bcir.asn1_tagging<implicit> }
    bcir.asn1.component { name = "codes", type = @Digest, tag = 5 : i64, tagging = #bcir.asn1_tagging<implicit> }
    bcir.asn1.component { name = "query", type = @QueryCodes, tag = 6 : i64, tagging = #bcir.asn1_tagging<implicit> }
    bcir.asn1.component { name = "projection", type = @Digest, tag = 7 : i64, tagging = #bcir.asn1_tagging<implicit>, optional }
  }
  bcir.asn1.type @QuerySpaces attributes { kind = "sequence_of", element = @QuerySpace, size_low = 1 : i64, size_high = 2 : i64 } {
  }
  bcir.asn1.type @LookupInputs attributes { kind = "sequence" } {
    bcir.asn1.component { name = "version", type = @U8, tag = 0 : i64, tagging = #bcir.asn1_tagging<implicit> }
    bcir.asn1.component { name = "generation", type = @Digest, tag = 1 : i64, tagging = #bcir.asn1_tagging<implicit> }
    bcir.asn1.component { name = "engine", type = @Digest, tag = 2 : i64, tagging = #bcir.asn1_tagging<implicit> }
    bcir.asn1.component { name = "catalog", type = @Digest, tag = 3 : i64, tagging = #bcir.asn1_tagging<implicit> }
    bcir.asn1.component { name = "rowIds", type = @Digest, tag = 4 : i64, tagging = #bcir.asn1_tagging<implicit> }
    bcir.asn1.component { name = "mask", type = @Digest, tag = 5 : i64, tagging = #bcir.asn1_tagging<implicit> }
    bcir.asn1.component { name = "admitted", type = @U32, tag = 6 : i64, tagging = #bcir.asn1_tagging<implicit> }
    bcir.asn1.component { name = "receipt", type = @Digest, tag = 7 : i64, tagging = #bcir.asn1_tagging<implicit>, optional }
    bcir.asn1.component { name = "spaces", type = @QuerySpaces, tag = 8 : i64, tagging = #bcir.asn1_tagging<implicit> }
    bcir.asn1.component { name = "terms", type = @Labels, tag = 9 : i64, tagging = #bcir.asn1_tagging<implicit> }
    bcir.asn1.component { name = "k", type = @U32, tag = 10 : i64, tagging = #bcir.asn1_tagging<implicit> }
    bcir.asn1.component { name = "fusion", type = @Label, tag = 11 : i64, tagging = #bcir.asn1_tagging<implicit> }
    bcir.asn1.component { name = "breadth", type = @U32, tag = 12 : i64, tagging = #bcir.asn1_tagging<implicit> }
    bcir.asn1.component { name = "text", type = @Flag, tag = 13 : i64, tagging = #bcir.asn1_tagging<implicit> }
    bcir.asn1.component { name = "objective", type = @Label, tag = 14 : i64, tagging = #bcir.asn1_tagging<implicit> }
    bcir.asn1.component { name = "pressures", type = @Pressures, tag = 15 : i64, tagging = #bcir.asn1_tagging<implicit> }
    bcir.asn1.component { name = "available", type = @Labels, tag = 16 : i64, tagging = #bcir.asn1_tagging<implicit> }
    bcir.asn1.component { name = "cached", type = @Flag, tag = 17 : i64, tagging = #bcir.asn1_tagging<implicit> }
    bcir.asn1.component { name = "pricing", type = @Digest, tag = 18 : i64, tagging = #bcir.asn1_tagging<implicit> }
  }
  bcir.asn1.type @Candidate attributes { kind = "sequence" } {
    bcir.asn1.component { name = "backend", type = @Label, tag = 0 : i64, tagging = #bcir.asn1_tagging<implicit> }
    bcir.asn1.component { name = "legal", type = @Flag, tag = 1 : i64, tagging = #bcir.asn1_tagging<implicit> }
    bcir.asn1.component { name = "refusals", type = @Labels, tag = 2 : i64, tagging = #bcir.asn1_tagging<implicit> }
    bcir.asn1.component { name = "cost", type = @Axes, tag = 3 : i64, tagging = #bcir.asn1_tagging<implicit> }
  }
  bcir.asn1.type @Candidates attributes { kind = "sequence_of", element = @Candidate, size_low = 4 : i64, size_high = 4 : i64 } {
  }
  bcir.asn1.type @LookupScan attributes { kind = "sequence" } {
    bcir.asn1.component { name = "rows", type = @U32, tag = 0 : i64, tagging = #bcir.asn1_tagging<implicit> }
    bcir.asn1.component { name = "eligible", type = @U32, tag = 1 : i64, tagging = #bcir.asn1_tagging<implicit> }
    bcir.asn1.component { name = "dimension", type = @U16, tag = 2 : i64, tagging = #bcir.asn1_tagging<implicit> }
    bcir.asn1.component { name = "k", type = @U16, tag = 3 : i64, tagging = #bcir.asn1_tagging<implicit> }
    bcir.asn1.component { name = "masked", type = @Flag, tag = 4 : i64, tagging = #bcir.asn1_tagging<implicit> }
  }
  bcir.asn1.type @LookupScans attributes { kind = "sequence_of", element = @LookupScan, size_low = 0 : i64, size_high = 8192 : i64 } {
  }
  bcir.asn1.type @RankedRow attributes { kind = "sequence" } {
    bcir.asn1.component { name = "row", type = @U32, tag = 0 : i64, tagging = #bcir.asn1_tagging<implicit> }
    bcir.asn1.component { name = "score", type = @ScoreBytes, tag = 1 : i64, tagging = #bcir.asn1_tagging<implicit> }
  }
  bcir.asn1.type @Ranking attributes { kind = "sequence_of", element = @RankedRow, size_low = 0 : i64, size_high = 1024 : i64 } {
  }
  bcir.asn1.type @LookupEnvelope attributes { kind = "sequence" } {
    bcir.asn1.component { name = "inputs", type = @LookupInputs, tag = 0 : i64, tagging = #bcir.asn1_tagging<implicit> }
    bcir.asn1.component { name = "address", type = @Digest, tag = 1 : i64, tagging = #bcir.asn1_tagging<implicit> }
    bcir.asn1.component { name = "candidates", type = @Candidates, tag = 2 : i64, tagging = #bcir.asn1_tagging<implicit> }
    bcir.asn1.component { name = "selected", type = @Label, tag = 3 : i64, tagging = #bcir.asn1_tagging<implicit> }
    bcir.asn1.component { name = "scans", type = @LookupScans, tag = 4 : i64, tagging = #bcir.asn1_tagging<implicit> }
    bcir.asn1.component { name = "realized", type = @Axes, tag = 5 : i64, tagging = #bcir.asn1_tagging<implicit> }
    bcir.asn1.component { name = "matches", type = @Ranking, tag = 6 : i64, tagging = #bcir.asn1_tagging<implicit> }
  }
  bcir.asn1.encode @emit_records { type = @UnicodeRecords, rules = #bcir.asn1_rules<der> }
  bcir.asn1.decode @accept_records { type = @UnicodeRecords, rules = #bcir.asn1_rules<ber> }
  bcir.asn1.projection @unicode_projection { type = @UnicodeRecords, native = "unicode_character", additive }
  bcir.asn1.encode @emit_pages { type = @UnicodeRecordPages, rules = #bcir.asn1_rules<der> }
  bcir.asn1.decode @accept_pages { type = @UnicodeRecordPages, rules = #bcir.asn1_rules<der>, strict_der }
  bcir.asn1.encode @emit_shards { type = @UnicodeRecordShards, rules = #bcir.asn1_rules<der> }
  bcir.asn1.decode @accept_shards { type = @UnicodeRecordShards, rules = #bcir.asn1_rules<der>, strict_der }
  bcir.asn1.encode @emit_lookup { type = @LookupEnvelope, rules = #bcir.asn1_rules<der> }
  bcir.asn1.decode @accept_lookup { type = @LookupEnvelope, rules = #bcir.asn1_rules<ber> }
  bcir.asn1.projection @lookup_projection { type = @LookupEnvelope, native = "lookup", additive }
}

// CHECK: bcir.asn1.module @BCIR_Unicode
// CHECK: bcir.asn1.type @UnicodeCharacterRecord
// CHECK: bcir.asn1.type @UnicodeRecords
// CHECK: bcir.asn1.type @UnicodeRecordPages
// CHECK: bcir.asn1.type @UnicodeShardManifest
// CHECK: bcir.asn1.type @UnicodeRecordShards
// CHECK: bcir.asn1.encode @emit_records
// CHECK: bcir.asn1.decode @accept_records
// CHECK: bcir.asn1.projection @unicode_projection
// CHECK-SAME: additive
// CHECK: bcir.asn1.encode @emit_pages
// CHECK: bcir.asn1.decode @accept_pages
// CHECK: bcir.asn1.encode @emit_lookup
// CHECK: bcir.asn1.decode @accept_lookup
// CHECK: bcir.asn1.projection @lookup_projection
// CHECK-SAME: additive

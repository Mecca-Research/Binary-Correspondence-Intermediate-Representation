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
  bcir.asn1.encode @emit_records { type = @UnicodeRecords, rules = #bcir.asn1_rules<der> }
  bcir.asn1.decode @accept_records { type = @UnicodeRecords, rules = #bcir.asn1_rules<ber> }
  bcir.asn1.projection @unicode_projection { type = @UnicodeRecords, native = "unicode_character", additive }
}

// CHECK: bcir.asn1.module @BCIR_Unicode
// CHECK: bcir.asn1.type @UnicodeCharacterRecord
// CHECK: bcir.asn1.type @UnicodeRecords
// CHECK: bcir.asn1.encode @emit_records
// CHECK: bcir.asn1.decode @accept_records
// CHECK: bcir.asn1.projection @unicode_projection
// CHECK-SAME: additive

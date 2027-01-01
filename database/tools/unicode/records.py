"""UC-2b: immutable character records from admitted Unicode 17 sources."""

from __future__ import annotations

from collections import Counter
from fractions import Fraction
from typing import NamedTuple

import aliases
import casing
import core
import proplist
import scripts
import ucd

# Exact Blocks.txt names in code-point order. Counts are eligible records,
# not interval widths. The source of assignment remains UnicodeData.
LATIN_BLOCKS = {
    "Basic Latin": 128,
    "Latin-1 Supplement": 128,
    "Latin Extended-A": 128,
    "Latin Extended-B": 208,
    "Combining Diacritical Marks": 112,
    "Latin Extended Additional": 256,
    "General Punctuation": 111,
    "Currency Symbols": 34,
    "Letterlike Symbols": 80,
    "Number Forms": 60,
    "Arrows": 112,
    "Mathematical Operators": 256,
    "Box Drawing": 128,
    "Geometric Shapes": 96,
    "Miscellaneous Symbols": 256,
    "Dingbats": 192,
}


# UC-9 is cumulative by Blocks.txt interval. Script is a separate, joined property.
LATIN_PROFILE = "latin-v5"
GREEK_PROFILE = "latin-greek-v1"
GREEK_ADDITIONS = {
    "Greek and Coptic": 135,
    "Greek Extended": 233,
    "Ancient Greek Numbers": 79,
    "Ancient Greek Musical Notation": 70,
}
CYRILLIC_PROFILE = "latin-greek-cyrillic-v1"
CYRILLIC_ADDITIONS = {
    "Cyrillic": 256,
    "Cyrillic Supplement": 48,
    "Cyrillic Extended-C": 11,
    "Cyrillic Extended-A": 32,
    "Cyrillic Extended-B": 96,
    "Cyrillic Extended-D": 63,
}
ARMENIAN_PROFILE = "latin-greek-cyrillic-armenian-v1"
ARMENIAN_ADDITIONS = {"Armenian": 91}
GEORGIAN_PROFILE = "latin-greek-cyrillic-armenian-georgian-v1"
GEORGIAN_ADDITIONS = {"Georgian": 88, "Georgian Extended": 46, "Georgian Supplement": 40}
HEBREW_PROFILE = "latin-greek-cyrillic-armenian-georgian-hebrew-v1"
HEBREW_ADDITIONS = {"Hebrew": 88}
ARABIC_PROFILE = "latin-greek-cyrillic-armenian-georgian-hebrew-arabic-v1"
ARABIC_ADDITIONS = {
    "Arabic": 256,
    "Arabic Supplement": 48,
    "Arabic Extended-B": 43,
    "Arabic Extended-A": 96,
    "Arabic Presentation Forms-A": 656,
    "Arabic Presentation Forms-B": 141,
    "Arabic Extended-C": 21,
    "Arabic Mathematical Alphabetic Symbols": 143,
}
SYRIAC_PROFILE = "latin-greek-cyrillic-armenian-georgian-hebrew-arabic-syriac-v1"
SYRIAC_ADDITIONS = {"Syriac": 77, "Syriac Supplement": 11}
THAANA_PROFILE = "latin-greek-cyrillic-armenian-georgian-hebrew-arabic-syriac-thaana-v1"
THAANA_ADDITIONS = {"Thaana": 50}
NKO_PROFILE = "latin-greek-cyrillic-armenian-georgian-hebrew-arabic-syriac-thaana-nko-v1"
NKO_ADDITIONS = {"NKo": 62}
DEVANAGARI_PROFILE = (
    "latin-greek-cyrillic-armenian-georgian-hebrew-arabic-syriac-thaana-nko-devanagari-v1"
)
DEVANAGARI_ADDITIONS = {"Devanagari": 128, "Devanagari Extended": 32, "Devanagari Extended-A": 10}
BENGALI_PROFILE = (
    "latin-greek-cyrillic-armenian-georgian-hebrew-arabic-syriac-thaana-nko-devanagari-bengali-v1"
)
BENGALI_ADDITIONS = {"Bengali": 96}
GURMUKHI_PROFILE = "latin-greek-cyrillic-armenian-georgian-hebrew-arabic-syriac-thaana-nko-devanagari-bengali-gurmukhi-v1"
GURMUKHI_ADDITIONS = {"Gurmukhi": 80}
GUJARATI_PROFILE = "latin-greek-cyrillic-armenian-georgian-hebrew-arabic-syriac-thaana-nko-devanagari-bengali-gurmukhi-gujarati-v1"
GUJARATI_ADDITIONS = {"Gujarati": 91}
ODIA_PROFILE = "latin-greek-cyrillic-armenian-georgian-hebrew-arabic-syriac-thaana-nko-devanagari-bengali-gurmukhi-gujarati-odia-v1"
ODIA_ADDITIONS = {"Oriya": 91}
TAMIL_PROFILE = "latin-greek-cyrillic-armenian-georgian-hebrew-arabic-syriac-thaana-nko-devanagari-bengali-gurmukhi-gujarati-odia-tamil-v1"
TAMIL_ADDITIONS = {"Tamil": 72}
TELUGU_PROFILE = "latin-greek-cyrillic-armenian-georgian-hebrew-arabic-syriac-thaana-nko-devanagari-bengali-gurmukhi-gujarati-odia-tamil-telugu-v1"
TELUGU_ADDITIONS = {"Telugu": 101}
KANNADA_PROFILE = "latin-greek-cyrillic-armenian-georgian-hebrew-arabic-syriac-thaana-nko-devanagari-bengali-gurmukhi-gujarati-odia-tamil-telugu-kannada-v1"
KANNADA_ADDITIONS = {"Kannada": 92}
MALAYALAM_PROFILE = "latin-greek-cyrillic-armenian-georgian-hebrew-arabic-syriac-thaana-nko-devanagari-bengali-gurmukhi-gujarati-odia-tamil-telugu-kannada-malayalam-v1"
MALAYALAM_ADDITIONS = {"Malayalam": 118}
SINHALA_PROFILE = "latin-greek-cyrillic-armenian-georgian-hebrew-arabic-syriac-thaana-nko-devanagari-bengali-gurmukhi-gujarati-odia-tamil-telugu-kannada-malayalam-sinhala-v1"
SINHALA_ADDITIONS = {"Sinhala": 91, "Sinhala Archaic Numbers": 20}
THAI_PROFILE = "latin-greek-cyrillic-armenian-georgian-hebrew-arabic-syriac-thaana-nko-devanagari-bengali-gurmukhi-gujarati-odia-tamil-telugu-kannada-malayalam-sinhala-thai-v1"
THAI_ADDITIONS = {"Thai": 87}
LAO_PROFILE = "latin-greek-cyrillic-armenian-georgian-hebrew-arabic-syriac-thaana-nko-devanagari-bengali-gurmukhi-gujarati-odia-tamil-telugu-kannada-malayalam-sinhala-thai-lao-v1"
LAO_ADDITIONS = {"Lao": 83}
TIBETAN_PROFILE = "latin-greek-cyrillic-armenian-georgian-hebrew-arabic-syriac-thaana-nko-devanagari-bengali-gurmukhi-gujarati-odia-tamil-telugu-kannada-malayalam-sinhala-thai-lao-tibetan-v1"
TIBETAN_ADDITIONS = {"Tibetan": 211}
# Keep the qualified five-table catalog and all earlier generation identities.
HANGUL_STORAGE_PROFILE = "hangul-storage-v1"
HANGUL_STORAGE_ADDITIONS = {
    "Hangul Jamo": 256,
    "Hangul Compatibility Jamo": 94,
    "Hangul Jamo Extended-A": 29,
    "Hangul Syllables": 11172,
    "Hangul Jamo Extended-B": 72,
}
# Zero-based Unicode 17 block ordinals are stable across subsets and on the wire.
BLOCKS = dict(
    zip((0, 1, 2, 3, 6, 70, 72, 74, 76, 77, 78, 79, 84, 86, 87, 88), LATIN_BLOCKS, strict=True)
)
BLOCKS.update(zip((7, 71, 167, 294), GREEK_ADDITIONS, strict=True))
BLOCKS.update(zip((8, 9, 63, 102, 125, 303), CYRILLIC_ADDITIONS, strict=True))
BLOCKS.update(zip((10,), ARMENIAN_ADDITIONS, strict=True))
BLOCKS.update(zip((36, 64, 99), GEORGIAN_ADDITIONS, strict=True))
BLOCKS.update(zip((11,), HEBREW_ADDITIONS, strict=True))
BLOCKS.update(zip((12, 14, 20, 21, 155, 161, 212, 315), ARABIC_ADDITIONS, strict=True))
BLOCKS.update(zip((13, 19), SYRIAC_ADDITIONS, strict=True))
BLOCKS.update(zip((15,), THAANA_ADDITIONS, strict=True))
BLOCKS.update(zip((16,), NKO_ADDITIONS, strict=True))
BLOCKS.update(zip((22, 133, 246), DEVANAGARI_ADDITIONS, strict=True))
BLOCKS.update(zip((23,), BENGALI_ADDITIONS, strict=True))
BLOCKS.update(zip((24,), GURMUKHI_ADDITIONS, strict=True))
BLOCKS.update(zip((25,), GUJARATI_ADDITIONS, strict=True))
BLOCKS.update(zip((26,), ODIA_ADDITIONS, strict=True))
BLOCKS.update(zip((27,), TAMIL_ADDITIONS, strict=True))
BLOCKS.update(zip((28,), TELUGU_ADDITIONS, strict=True))
BLOCKS.update(zip((29,), KANNADA_ADDITIONS, strict=True))
BLOCKS.update(zip((30,), MALAYALAM_ADDITIONS, strict=True))
BLOCKS.update(zip((31, 224), SINHALA_ADDITIONS, strict=True))
BLOCKS.update(zip((32,), THAI_ADDITIONS, strict=True))
BLOCKS.update(zip((33,), LAO_ADDITIONS, strict=True))
BLOCKS.update(zip((34,), TIBETAN_ADDITIONS, strict=True))
BLOCKS.update(zip((37, 111, 136, 147, 148), HANGUL_STORAGE_ADDITIONS, strict=True))


def _ordered(counts):
    # Insert new partitions in release order without changing older profiles.
    return {name: counts[name] for _, name in sorted(BLOCKS.items()) if name in counts}


GREEK_BLOCKS = _ordered(LATIN_BLOCKS | GREEK_ADDITIONS)
CYRILLIC_BLOCKS = _ordered(GREEK_BLOCKS | CYRILLIC_ADDITIONS)
ARMENIAN_BLOCKS = _ordered(CYRILLIC_BLOCKS | ARMENIAN_ADDITIONS)
GEORGIAN_BLOCKS = _ordered(ARMENIAN_BLOCKS | GEORGIAN_ADDITIONS)
HEBREW_BLOCKS = _ordered(GEORGIAN_BLOCKS | HEBREW_ADDITIONS)
ARABIC_BLOCKS = _ordered(HEBREW_BLOCKS | ARABIC_ADDITIONS)
SYRIAC_BLOCKS = _ordered(ARABIC_BLOCKS | SYRIAC_ADDITIONS)
THAANA_BLOCKS = _ordered(SYRIAC_BLOCKS | THAANA_ADDITIONS)
NKO_BLOCKS = _ordered(THAANA_BLOCKS | NKO_ADDITIONS)
DEVANAGARI_BLOCKS = _ordered(NKO_BLOCKS | DEVANAGARI_ADDITIONS)
BENGALI_BLOCKS = _ordered(DEVANAGARI_BLOCKS | BENGALI_ADDITIONS)
GURMUKHI_BLOCKS = _ordered(BENGALI_BLOCKS | GURMUKHI_ADDITIONS)
GUJARATI_BLOCKS = _ordered(GURMUKHI_BLOCKS | GUJARATI_ADDITIONS)
ODIA_BLOCKS = _ordered(GUJARATI_BLOCKS | ODIA_ADDITIONS)
TAMIL_BLOCKS = _ordered(ODIA_BLOCKS | TAMIL_ADDITIONS)
TELUGU_BLOCKS = _ordered(TAMIL_BLOCKS | TELUGU_ADDITIONS)
KANNADA_BLOCKS = _ordered(TELUGU_BLOCKS | KANNADA_ADDITIONS)
MALAYALAM_BLOCKS = _ordered(KANNADA_BLOCKS | MALAYALAM_ADDITIONS)
SINHALA_BLOCKS = _ordered(MALAYALAM_BLOCKS | SINHALA_ADDITIONS)
THAI_BLOCKS = _ordered(SINHALA_BLOCKS | THAI_ADDITIONS)
LAO_BLOCKS = _ordered(THAI_BLOCKS | LAO_ADDITIONS)
TIBETAN_BLOCKS = _ordered(LAO_BLOCKS | TIBETAN_ADDITIONS)
HANGUL_STORAGE_BLOCKS = _ordered(TIBETAN_BLOCKS | HANGUL_STORAGE_ADDITIONS)
REPERTOIRES = {
    LATIN_PROFILE: LATIN_BLOCKS,
    GREEK_PROFILE: GREEK_BLOCKS,
    CYRILLIC_PROFILE: CYRILLIC_BLOCKS,
    ARMENIAN_PROFILE: ARMENIAN_BLOCKS,
    GEORGIAN_PROFILE: GEORGIAN_BLOCKS,
    HEBREW_PROFILE: HEBREW_BLOCKS,
    ARABIC_PROFILE: ARABIC_BLOCKS,
    SYRIAC_PROFILE: SYRIAC_BLOCKS,
    THAANA_PROFILE: THAANA_BLOCKS,
    NKO_PROFILE: NKO_BLOCKS,
    DEVANAGARI_PROFILE: DEVANAGARI_BLOCKS,
    BENGALI_PROFILE: BENGALI_BLOCKS,
    GURMUKHI_PROFILE: GURMUKHI_BLOCKS,
    GUJARATI_PROFILE: GUJARATI_BLOCKS,
    ODIA_PROFILE: ODIA_BLOCKS,
    TAMIL_PROFILE: TAMIL_BLOCKS,
    TELUGU_PROFILE: TELUGU_BLOCKS,
    KANNADA_PROFILE: KANNADA_BLOCKS,
    MALAYALAM_PROFILE: MALAYALAM_BLOCKS,
    SINHALA_PROFILE: SINHALA_BLOCKS,
    THAI_PROFILE: THAI_BLOCKS,
    LAO_PROFILE: LAO_BLOCKS,
    TIBETAN_PROFILE: TIBETAN_BLOCKS,
    HANGUL_STORAGE_PROFILE: HANGUL_STORAGE_BLOCKS,
}


class CharacterRecord(NamedTuple):
    code_point: int
    block: str
    age: str
    name: str | None
    unicode_1_name: str | None
    name_aliases: tuple[aliases.NameAlias, ...]
    general_category: str
    ccc: int
    bidi_class: str
    bidi_mirrored: bool
    decomposition_type: str
    decomposition: tuple[int, ...]
    decimal: int | None
    digit: int | None
    numeric: tuple[int, int] | None
    script: str
    script_extensions: tuple[str, ...]
    core_flags: tuple[str, ...]
    proplist_flags: tuple[str, ...]
    incb: str
    case_upper: int
    case_lower: int
    case_title: int
    folds: tuple[casing.Fold, ...]
    special: tuple[casing.SpecialCase, ...]

    @property
    def resolved_name(self) -> str | None:
        """Resolve Hangul range names without changing the UnicodeData field."""
        if self.name is not None:
            return self.name
        from bcir.hosted.training.unicode_normalize import hangul_syllable_name

        return hangul_syllable_name(self.code_point)

    @property
    def record_id(self) -> str:
        return f"U+{self.code_point:04X}"

    @property
    def properties(self) -> tuple[str, ...]:
        return tuple(sorted(self.core_flags + self.proplist_flags))

    @property
    def utf8_length(self) -> int:
        return len(chr(self.code_point).encode("utf-8"))


def unicode_row_sort_key(record: CharacterRecord) -> tuple[int]:
    return (record.code_point,)


def eligible(category: bytes) -> bool:
    return category not in (b"Cn", b"Cs", b"Co")


def _decomposition(raw: bytes, vocabulary: aliases.AliasIndex) -> tuple[str, tuple[int, ...]]:
    parts = raw.split()
    kind = "Canonical" if parts else "None"
    if raw.startswith(b"<"):
        kind = parts.pop(0)[1:-1].decode("ascii")
    symbol = vocabulary.value("dt", kind)
    if symbol is None:
        raise ValueError(f"PropertyValueAliases.txt: missing decomposition type {kind}")
    return symbol.short, tuple(int(p, 16) for p in parts)


def join(
    characters: dict[str, bytes],
    blocks: list[tuple[int, int, str]],
    vocabulary: aliases.AliasIndex,
    script_index: scripts.ScriptIndex,
    core_index: core.CoreIndex,
    prop_index: proplist.PropListIndex,
    case_index: casing.CaseIndex,
    *,
    profile: str = LATIN_PROFILE,
) -> tuple[CharacterRecord, ...]:
    """Join verified inputs in source order. Never restrict mapping targets to the stage."""
    if profile not in REPERTOIRES:
        raise ValueError("unknown character repertoire")
    inventory = REPERTOIRES[profile]
    selected = [(lo, hi, name) for lo, hi, name in blocks if name in inventory]
    if [name for _, _, name in selected] != list(inventory):
        raise ValueError("Blocks.txt: missing or misordered admitted block")
    candidates = {p: name for lo, hi, name in selected for p in range(lo, hi + 1)}
    result = []
    for base in ucd.expanded_rows(characters):
        point = base.point
        if point > selected[-1][1]:  # Admission already validated the entire release.
            break
        block = candidates.get(point)
        if block is None or not eligible(base.source.properties[0]):
            continue
        gc, ccc, bidi, raw, dec, digit, num, mirrored, old, _, upper, lower, title = (
            base.source.properties
        )
        kind, mapping = _decomposition(raw, vocabulary)
        script, extensions = script_index.lookup(point)
        if script == "Zzzz":
            raise ValueError(f"Scripts.txt: no script for U+{point:04X}")
        flags, incb = core_index.lookup(point)
        folds, special = case_index.lookup(point)
        simple_upper = int(upper, 16) if upper else point
        result.append(
            CharacterRecord(
                code_point=point,
                block=block,
                age=base.age.decode("ascii"),
                name=base.source.name.decode("ascii") if base.source.name else None,
                unicode_1_name=old.decode("ascii") if old else None,
                name_aliases=vocabulary.names(point),
                general_category=gc.decode("ascii"),
                ccc=int(ccc),
                bidi_class=bidi.decode("ascii"),
                bidi_mirrored=mirrored == b"Y",
                decomposition_type=kind,
                decomposition=mapping,
                decimal=int(dec) if dec else None,
                digit=int(digit) if digit else None,
                numeric=Fraction(num.decode("ascii")).as_integer_ratio() if num else None,
                script=script,
                script_extensions=extensions,
                core_flags=flags,
                proplist_flags=prop_index.lookup(point),
                incb=incb,
                case_upper=simple_upper,
                case_lower=int(lower, 16) if lower else point,
                case_title=int(title, 16) if title else simple_upper,
                folds=folds,
                special=special,
            )
        )
    if Counter(row.block for row in result) != inventory:
        raise ValueError("UnicodeData.txt: incomplete character repertoire")
    return tuple(result)

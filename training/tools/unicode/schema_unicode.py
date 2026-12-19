"""UC-3a: the queryable projection of a Unicode 17 character record."""

from __future__ import annotations

import math
import re
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collate import Weights
    from records import CharacterRecord
    from security import Fields
    from bcir.hosted.training.unicode_idna import Entry

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from db import engine

schema = engine.load("schema")
Column = schema.Column
ROW = "bcir-training/unicode-character/v1"
VERSION = "17.0.0"
JSON_SCHEMA = Path(__file__).resolve().parents[2] / "schema" / "unicode-character-v1.json"
FLAGS = {
    "alphabetic": "Alpha",
    "math": "Math",
    "pattern_syntax": "Pat_Syn",
    "white_space": "WSpace",
    "dash": "Dash",
    "quotation_mark": "QMark",
    "terminal_punctuation": "Term",
    "ideographic": "Ideo",
    "unified_ideograph": "UIdeo",
    "default_ignorable": "DI",
}

# Only assigned character categories; no aggregate aliases or Cn, Cs, Co.
CATEGORIES = "Cc Cf Ll Lm Lo Lt Lu Mc Me Mn Nd Nl No Pc Pd Pe Pf Pi Po Ps Sc Sk Sm So Zl Zp Zs"
BIDI = "AL AN B BN CS EN ES ET FSI L LRE LRI LRO NSM ON PDF PDI R RLE RLI RLO S WS"
DECOMPOSITIONS = "Can Com Enc Fin Font Fra Init Iso Med Nar Nb None Sml Sqr Sub Sup Vert Wide"
AGES = (
    "1.1 2.0 2.1 3.0 3.1 3.2 4.0 4.1 5.0 5.1 5.2 6.0 6.1 6.2 6.3 7.0 8.0 9.0 "
    "10.0 11.0 12.0 12.1 13.0 14.0 15.0 15.1 16.0 17.0"
)
SCRIPTS = (
    "Adlm Aghb Ahom Arab Armi Armn Avst Bali Bamu Bass Batk Beng Berf Bhks Bopo Brah Brai Bugi "
    "Buhd Cakm Cans Cari Cham Cher Chrs Copt Cpmn Cprt Cyrl Deva Diak Dogr Dsrt Dupl Egyp Elba "
    "Elym Ethi Gara Geor Glag Gong Gonm Goth Gran Grek Gujr Gukh Guru Hang Hani Hano Hatr Hebr "
    "Hira Hluw Hmng Hmnp Hung Ital Java Kali Kana Kawi Khar Khmr Khoj Kits Knda Krai Kthi Lana "
    "Laoo Latn Lepc Limb Lina Linb Lisu Lyci Lydi Mahj Maka Mand Mani Marc Medf Mend Merc Mero "
    "Mlym Modi Mong Mroo Mtei Mult Mymr Nagm Nand Narb Nbat Newa Nkoo Nshu Ogam Olck Onao Orkh "
    "Orya Osge Osma Ougr Palm Pauc Perm Phag Phli Phlp Phnx Plrd Prti Rjng Rohg Runr Samr Sarb "
    "Saur Sgnw Shaw Shrd Sidd Sidt Sind Sinh Sogd Sogo Sora Soyo Sund Sunu Sylo Syrc Tagb Takr "
    "Tale Talu Taml Tang Tavt Tayo Telu Tfng Tglg Thaa Thai Tibt Tirh Tnsa Todr Tols Toto Tutg "
    "Ugar Vaii Vith Wara Wcho Xpeo Xsux Yezi Yiii Zanb Zinh Zyyy"
)
PROPERTIES = frozenset(
    (
        "AHex Alpha Bidi_C CI CWCF CWCM CWL CWT CWU Cased DI Dash Dep Dia Ext Gr_Base Gr_Ext "
        "Gr_Link Hex Hyphen IDC IDS IDSB IDST IDSU ID_Compat_Math_Continue ID_Compat_Math_Start "
        "Ideo Join_C LOE Lower MCM Math NChar OAlpha ODI OGr_Ext OIDC OIDS OLower OMath OUpper "
        "PCM Pat_Syn Pat_WS QMark RI Radical SD STerm Term UIdeo Upper VS WSpace XIDC XIDS"
    ).split()
)
ALIAS_KINDS = ("abbreviation", "alternate", "control", "correction", "figment")
ALIAS_NAME = r"[A-Z][A-Z0-9]*(?:(?: |-[ ]?)[A-Z0-9]+)*"
SCALAR = r"(?:[0-9A-CEF][0-9A-F]{3}|D[0-7][0-9A-F]{2}|[1-9A-F][0-9A-F]{4}|10[0-9A-F]{4})"
SLUG = r"[a-z0-9]+(?:-[a-z0-9]+)*"
PATTERNS = {
    "record_id": r"U\+" + SCALAR,
    "source_path": r"blocks/(?:[0-9]|1[0-6])/" + SLUG,
    "block": SLUG,
    "name": r"(?:<control>|[A-Z0-9][A-Z0-9 -]*)",
    "decomposition": rf"(?:{SCALAR}(?: {SCALAR}){{0,17}})?",
    "case_upper": SCALAR,
    "case_lower": SCALAR,
    "case_title": SCALAR,
}
# Packed signed cells reserve INT64_MIN for null.
MAXIMUM = {
    "code_point": 0x10FFFF,
    "ccc": 255,
    "utf8_length": 4,
    "numeric_num": 2**63 - 1,
    "numeric_den": 2**63 - 1,
}
UCA_MAXIMUM = {"uca_primary": 0xFFFFFFFF, "uca_secondary": 0xFFFF, "uca_tertiary": 0xFFFF}
COLLATION_MAXIMUM = MAXIMUM | UCA_MAXIMUM
ALL_MAXIMUM = COLLATION_MAXIMUM | {"confusable_class": 0x10FFFF}
IDNA_FIELDS = ("idna_status", "idna_mapping")
IDNA_PATTERNS = {**PATTERNS, "idna_mapping": PATTERNS["decomposition"]}
SECURITY_FIELDS = ("confusable_class", "identifier_status", "identifier_type")
TYPE_NAMES = frozenset(
    "Not_Character Deprecated Default_Ignorable Not_NFKC Not_XID Exclusion Obsolete "
    "Technical Uncommon_Use Limited_Use Inclusion Recommended".split()
)
_ALLOWED = {("Inclusion",), ("Recommended",)}
_SINGLE = {
    "Not_Character",
    "Deprecated",
    "Default_Ignorable",
    "Not_NFKC",
    "Inclusion",
    "Recommended",
}


def status_of(types: tuple[str, ...]) -> str:
    return "Allowed" if types in _ALLOWED else "Restricted"


def valid_types(types: tuple[str, ...]) -> bool:
    return (
        1 <= len(types) <= 3
        and all(isinstance(t, str) and t in TYPE_NAMES for t in types)
        and types == tuple(sorted(set(types)))
        and (len(types) == 1 or not _SINGLE.intersection(types))
    )


class CharacterTable(schema.Table):
    """Validate the row at the catalog boundary, including redundant index values."""

    @property
    def limits(self):
        if "confusable_class" in self.by_name:
            return ALL_MAXIMUM
        return COLLATION_MAXIMUM if "uca_primary" in self.by_name else MAXIMUM

    @property
    def patterns(self):
        return IDNA_PATTERNS if "idna_mapping" in self.by_name else PATTERNS

    def constraints(self) -> dict:
        rules = {
            "patterns": self.patterns,
            "maximum": self.limits,
            "properties": sorted(PROPERTIES),
            "flags": FLAGS,
            "alias_name": ALIAS_NAME,
            "alias_kinds": ALIAS_KINDS,
        }

        if "identifier_type" in self.by_name:
            rules["identifier_types"] = sorted(TYPE_NAMES)
        return rules

    def check_row(self, row: dict) -> None:
        super().check_row(row)

        def invalid(field):
            raise schema.SchemaError(f"{row['record_id']}: invalid character field {field}")

        for key, pattern in self.patterns.items():
            if row[key] is not None and not re.fullmatch(pattern, row[key]):
                invalid(key)
        for key, limit in self.limits.items():
            if row[key] is not None and row[key] > limit:
                invalid(key)
        cp = row["code_point"]
        if row["record_id"] != f"U+{cp:04X}" or (
            0xD800 <= cp <= 0xF8FF
            or 0xFDD0 <= cp <= 0xFDEF
            or cp >= 0xF0000
            or (cp & 0xFFFF) >= 0xFFFE
        ):
            invalid("code_point")
        if row["source_path"] != f"blocks/{cp >> 16}/{row['block']}":
            invalid("source_path")
        if row["utf8_length"] != len(chr(cp).encode("utf-8")):
            invalid("utf8_length")
        num, den = row["numeric_num"], row["numeric_den"]
        if (num is None) != (den is None) or (num is not None and math.gcd(num, den) != 1):
            invalid("numeric_num/numeric_den")
        if (row["decomposition_type"] == "None") != (row["decomposition"] == ""):
            invalid("decomposition")
        if "identifier_type" in self.by_name:
            types = tuple(row["identifier_type"])
            if not valid_types(types):
                invalid("identifier_type")
            if row["identifier_status"] != status_of(types):
                invalid("identifier_status")
            representative = row["confusable_class"]
            if representative > cp or 0xD800 <= representative <= 0xDFFF:
                invalid("confusable_class")
        if "idna_status" in self.by_name:
            status, mapping = row["idna_status"], row["idna_mapping"]
            if status == "deviation":
                if {0xDF: "0073 0073", 0x3C2: "03C3", 0x200C: "", 0x200D: ""}.get(cp) != mapping:
                    invalid("idna_mapping")
            elif (status == "mapped") != bool(mapping):
                invalid("idna_mapping")
        props = row["properties"]
        if any(not isinstance(p, str) or p not in PROPERTIES for p in props) or props != sorted(
            set(props)
        ):
            invalid("properties")
        for column, flag in FLAGS.items():
            if row[column] != ("1" if flag in props else "0"):
                invalid(column)
        seen = set()
        for alias in row["name_aliases"]:
            if (
                not isinstance(alias, dict)
                or set(alias) != {"name", "kind"}
                or alias["kind"] not in ALIAS_KINDS
                or not isinstance(alias["name"], str)
                or not re.fullmatch(ALIAS_NAME, alias["name"])
                or alias["name"] in seen
            ):
                invalid("name_aliases")
            seen.add(alias["name"])


UNICODE_TABLE = CharacterTable(
    (
        Column("schema", "string", "structural", domain=(ROW,)),
        Column("ucd_version", "string", "structural", domain=(VERSION,)),
        Column("record_id", "string", "key"),
        Column("source_path", "string", "path"),
        Column("code_point", "integer", "numeric", minimum=0),
        Column("general_category", "string", "indexed", domain=tuple(CATEGORIES.split())),
        Column("script", "string", "indexed", domain=tuple(SCRIPTS.split())),
        Column("block", "string", "indexed"),
        Column("bidi_class", "string", "indexed", domain=tuple(BIDI.split())),
        Column("decomposition_type", "string", "indexed", domain=tuple(DECOMPOSITIONS.split())),
        Column("age", "string", "indexed", domain=tuple(AGES.split())),
        Column("ccc", "integer", "numeric", minimum=0),
        Column("numeric_num", "integer", "numeric", nullable=True, minimum=-(2**63 - 1)),
        Column("numeric_den", "integer", "numeric", nullable=True, minimum=1),
        *(Column(key, "string", "indexed", domain=("0", "1")) for key in FLAGS),
        Column("utf8_length", "integer", "numeric", minimum=1),
        *(Column(key, "integer", "numeric", minimum=0) for key in UCA_MAXIMUM),
        Column("uca_variable", "string", "indexed", domain=("0", "1")),
        Column("confusable_class", "integer", "numeric", minimum=0),
        Column("identifier_status", "string", "indexed", domain=("Allowed", "Restricted")),
        Column("identifier_type", "array", "text"),
        Column(
            "idna_status",
            "string",
            "indexed",
            domain=("valid", "ignored", "mapped", "deviation", "disallowed"),
        ),
        Column("idna_mapping", "string", "text"),
        Column("name", "string", "text", nullable=True),
        Column("name_aliases", "array", "text"),
        Column("decomposition", "string", "text"),
        Column("case_upper", "string", "text"),
        Column("case_lower", "string", "text"),
        Column("case_title", "string", "text"),
        Column("properties", "array", "text"),
    ),
    license_id="Unicode-3.0",
    order_by="code_point",
)


# Replay each archived profile with the exact declaration its digest binds.
SECURITY_TABLE = CharacterTable(
    tuple(c for c in UNICODE_TABLE.columns if c.name not in IDNA_FIELDS),
    license_id=UNICODE_TABLE.license_id,
    order_by=UNICODE_TABLE.order_by,
)
COLLATION_TABLE = CharacterTable(
    tuple(c for c in SECURITY_TABLE.columns if c.name not in SECURITY_FIELDS),
    license_id=UNICODE_TABLE.license_id,
    order_by=UNICODE_TABLE.order_by,
)
LEGACY_TABLE = CharacterTable(
    tuple(c for c in COLLATION_TABLE.columns if not c.name.startswith("uca_")),
    license_id=UNICODE_TABLE.license_id,
    order_by=UNICODE_TABLE.order_by,
)


def row_of(record: CharacterRecord, weights: Weights, fields: Fields, domain: Entry) -> dict:
    """Project a joined record without reading any source files or host tables."""
    block = record.block.replace(" ", "-").lower()
    props = record.properties
    numerator, denominator = record.numeric or (None, None)
    return {
        "schema": ROW,
        "ucd_version": VERSION,
        "record_id": record.record_id,
        "source_path": f"blocks/{record.code_point >> 16}/{block}",
        "code_point": record.code_point,
        "general_category": record.general_category,
        "script": record.script,
        "block": block,
        "bidi_class": record.bidi_class,
        "decomposition_type": record.decomposition_type,
        "age": record.age,
        "ccc": record.ccc,
        "numeric_num": numerator,
        "numeric_den": denominator,
        **{key: "1" if flag in props else "0" for key, flag in FLAGS.items()},
        "utf8_length": record.utf8_length,
        "uca_primary": weights.primary,
        "uca_secondary": weights.secondary,
        "uca_tertiary": weights.tertiary,
        "uca_variable": "1" if weights.variable else "0",
        "confusable_class": fields.confusable_class,
        "identifier_status": fields.identifier_status,
        "identifier_type": list(fields.identifier_type),
        "idna_status": domain.status,
        "idna_mapping": " ".join(f"{ord(c):04X}" for c in domain.mapping),
        "name": record.name,
        "name_aliases": [{"name": a.name, "kind": a.kind} for a in record.name_aliases],
        "decomposition": " ".join(f"{cp:04X}" for cp in record.decomposition),
        "case_upper": f"{record.case_upper:04X}",
        "case_lower": f"{record.case_lower:04X}",
        "case_title": f"{record.case_title:04X}",
        "properties": list(props),
    }

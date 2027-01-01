"""IF-1: the real-world grammar corpus -- public protocol modules as front-end conformance input.

Every module either compiles to a stable type-inventory digest or is refused naming the construct
(`docs/BCIR_INTERFACE_PHASE_ROADMAP.md`, IF-1). The corpus is pinned, never trusted:

- `testdata/corpus/MANIFEST.json` names each source -- its URL, the SHA-256 of the octets fetched
  from it, its license and the modules extracted from it. A source whose code components may be
  redistributed (the IETF Trust's Simplified BSD License for code components, TLP section 4.e,
  which every RFC since November 2008 carries) has its modules vendored under
  `testdata/corpus/<source>/`, each pinned by its own SHA-256; an older source, whose
  redistribution is unclear, is fetched at use time by its pinned URL and digest
  (`tools/asn1/corpus.py --fetch`), never vendored. So is a 3GPP specification: 3GPP reserves its
  reproduction, and its modules are read out of the archive that 3GPP publishes (`spec`), as its entry says
  that they are marked; what the archive holds and the corpus does not read, the entry names with the reason.
  ITU-T's and ETSI's modules are fetched so too, never vendored: a source of theirs is its `parts`, the
  files of modules that the body publishes one by one, or an archive of files without a document, in the
  encoding that the entry names. A module that writes a form of an earlier edition of X.680 says which
  (`earlier`), and is read with that form and no other.
  Where the RFC Editor has verified an erratum
  that makes a module the ASN.1 it was meant to be, the module's entry quotes it, and the module is
  read as corrected; its pin stays that of the text as printed.
- `testdata/corpus/CENSUS.json` is the census: per module, the type-inventory digest it compiles
  to, or the front end's first refusal and the construct it names. A change to the front end that
  moves a row -- a refusal closed, a digest changed, a new refusal -- fails the census until the
  census is regenerated (`--update`), which is the point: IF-2 works down the refused rows.

An unpinned file, a file whose digest is not the manifest's, or a fetched source whose octets are
not the pinned ones is refused (`CorpusError`), never read.

Every refused row names its construct (`classify`, over `CONSTRUCTS`): the table is the open list
IF-2 works down, and a rule no row uses any longer is retired with the construct it named.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from decimal import Decimal

from bcir.asn1 import constraints as _constraints
from bcir.asn1.jer_instructions import CATEGORIES, Name, NameKeyword, Text
from bcir.asn1.values import real_key

from . import spec

__all__ = [
    "CONSTRUCTS",
    "CorpusError",
    "Module",
    "census",
    "census_document",
    "census_problems",
    "census_report",
    "classify",
    "corrected",
    "extract_rfc_modules",
    "extract_source",
    "inventory_digest",
    "load_census",
    "load_manifest",
    "load_vendored",
    "read_vendored",
    "require_digest",
    "read_source",
    "source_file",
    "source_license",
    "source_modules",
    "strip_rfc_pages",
    "type_inventory",
    "vendored_header",
]

CORPUS_DIR = os.path.join(os.path.dirname(__file__), "testdata", "corpus")
MANIFEST = "MANIFEST.json"
CENSUS = "CENSUS.json"
MANIFEST_SCHEMA = "bcir.asn1.corpus.manifest/1"
CENSUS_SCHEMA = "bcir.asn1.corpus.census/1"


class CorpusError(ValueError):
    """A corpus file that is not pinned, or whose octets are not the pinned ones."""


@dataclass(frozen=True)
class Module:
    source: str  # the manifest's source id, e.g. "rfc5912"
    name: str  # the module reference, e.g. "PKIX-CommonTypes-2009"
    text: str
    #: The forms of an earlier edition that its manifest entry says it has (`parser.EARLIER`).
    earlier: tuple[str, ...] = ()

    @property
    def key(self) -> str:
        return f"{self.source}/{self.name}"


def require_digest(data: bytes, sha256: str, what: str) -> None:
    """Refuse `data` unless its SHA-256 is the pinned one: a corpus file is read only once pinned."""
    if not isinstance(sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", sha256, re.ASCII):
        raise CorpusError(f"{what}: no pinned SHA-256")
    got = hashlib.sha256(data).hexdigest()
    if got != sha256:
        raise CorpusError(f"{what}: SHA-256 {got} is not the pinned {sha256}")


def corrected(text: str, entry: dict, what: str) -> str:
    """A module's text with the errata its manifest `entry` quotes. Each gives what is printed and what
    the RFC Editor's verified erratum has for it, and is refused unless that text is printed exactly
    once: an erratum that no longer finds its words would otherwise correct nothing, silently."""
    for erratum in entry.get("errata", ()):
        printed = text.count(erratum["printed"])
        if printed != 1:
            raise CorpusError(
                f"{what}: what erratum {erratum['id']} corrects is printed {printed} times, not once"
            )
        text = text.replace(erratum["printed"], erratum["corrected"])
    return text


#: What an RFC calls the license of its Code Components (the Trust Legal Provisions, section 4.c): the
#: Simplified BSD License, and in the RFCs since 2021 the Revised BSD License, which are the same
#: terms. A vendored source's entry names the one its RFC names, and its files carry that name.
LICENSES = ("Simplified BSD License", "Revised BSD License")


def source_license(source: dict) -> str:
    """The name in `LICENSES` that a vendored source's entry gives its license: exactly one."""
    named = [name for name in LICENSES if name in str(source.get("license", ""))]
    if len(named) != 1:
        raise CorpusError(
            f"{source['id']}: its license names {len(named)} of {' and '.join(LICENSES)}, not one"
        )
    return named[0]


def vendored_header(source: dict) -> str:
    """The notice every vendored module file starts with: where the module was extracted from,
    and the license text the IETF Trust Legal Provisions (section 4.e) require a Code Component to
    carry, with the RFC's own copyright year and its own name for the license. Each line is an
    ASN.1 comment that holds no doubled hyphen after its opening one, so the module text after it
    parses exactly as extracted."""
    license_name = source_license(source)
    return (
        f"-- A Code Component extracted from RFC {source['id'][3:]} ({source['url']}).\n"
        "-- Only the RFC's form feeds, page footers and page headers are removed\n"
        "-- (bcir.frontends.asn1.corpus.extract_rfc_modules); the module text is otherwise verbatim.\n"
        "--\n"
        f"-- Copyright (c) {int(source['year'])} IETF Trust and the persons identified as authors of the code.\n"
        "-- All rights reserved.\n"
        "--\n"
        "-- Redistribution and use in source and binary forms, with or without modification, is permitted\n"
        f"-- pursuant to, and subject to the license terms contained in, the {license_name} set forth\n"
        "-- in Section 4.c of the IETF Trust's Legal Provisions Relating to IETF Documents\n"
        "-- (http://trustee.ietf.org/license-info).\n"
        "\n"
    )


# --- extraction: the modules an RFC's text carries ---------------------------------------------------------------

_FOOTER = re.compile(r"^\S.*\[Page \d+\]\s*$")  # "Hoffman & Schaad    Informational    [Page 24]"
#: "RFC 5911    New ASN.1 for CMS and S/MIME    June 2010"
_HEADER = re.compile(r"^RFC [0-9]+\s{2,}\S")
_DEFINITIONS = re.compile(r"\bDEFINITIONS\b")
_HEAD_TAIL = re.compile(r"[\sA-Z]*::=\s*BEGIN\b")  # [tag default] [EXTENSIBILITY IMPLIED] ::= BEGIN
_END = re.compile(r"^\s*END\s*(--.*)?$")
_COMMENT = re.compile(r"--.*?(--|$)")
_REFERENCE = re.compile(r"([A-Za-z][A-Za-z0-9-]*)\s*(\{[^{}]*\})?\s*$")
#: How far a module reference may sit above its DEFINITIONS (past comments), and BEGIN below it.
_HEAD_REACH, _BEGIN_REACH = 12, 20


def strip_rfc_pages(text: str) -> list[str]:
    """An RFC's lines without its pagination: the form feed, each page's footer and the next page's
    header. A module's own lines are never either: a footer ends at `[Page N]`, a header starts
    `RFC N` and is spaced to the margins."""
    return [
        line
        for line in text.replace("\r\n", "\n").split("\n")
        if not ("\f" in line or _FOOTER.match(line) or _HEADER.match(line))
    ]


def extract_rfc_modules(text: str) -> list[tuple[str, str]]:
    """The ASN.1 modules an RFC's text carries, as (module reference, module text), in order. A
    module runs from the line its reference starts on to the first `END` line after its BEGIN; the
    reference may stand lines above DEFINITIONS, past comment lines (RFC 4511, RFC 7292), and BEGIN
    lines below it (across a page break, RFC 5911). A module printed twice keeps its later copy (RFC
    1157 prints its module in the text and again in full). An X.208 MACRO body's own `END` line
    ends its module early; such a module is refused for the MACRO all the same."""
    lines = strip_rfc_pages(text)
    modules: dict[str, str] = {}
    for k, line in enumerate(lines):
        code = _COMMENT.sub(" ", line)
        found = _DEFINITIONS.search(code)
        if not found:
            continue
        below = "\n".join(_COMMENT.sub(" ", x) for x in lines[k + 1 : k + _BEGIN_REACH])
        if not _HEAD_TAIL.match(code[found.end() :] + "\n" + below):
            continue  # prose naming DEFINITIONS, not a module header
        head, start, j = code[: found.start()], k, k
        while (
            not head.strip() or head.count("{") != head.count("}") or head.strip().startswith("{")
        ):
            j -= 1
            if j < 0 or k - j > _HEAD_REACH:
                break
            prev = lines[j]
            if not prev.strip() or prev.strip().startswith("--"):
                continue
            head = _COMMENT.sub(" ", prev) + "\n" + head
            start = j
        reference = _REFERENCE.search(head)
        if not reference:
            continue
        end = next((e for e in range(k + 1, len(lines)) if _END.match(lines[e])), None)
        if end is None:
            continue
        modules[reference.group(1)] = "\n".join(lines[start : end + 1]).strip("\n") + "\n"
    return list(modules.items())


# --- the type inventory: what a module compiles to --------------------------------------------------------------


def _tag(tags) -> str:
    return (
        ";".join(f"{getattr(c, 'name', c)}:{n}:{'E' if e else 'I'}" for c, n, e in tags)
        if tags
        else "-"
    )


def _value(v) -> str:
    """A DEFAULT value, by content: a scalar by its `ascii` (a `repr` escapes a character or not by
    the interpreter's Unicode tables, and the digest is every interpreter's), a sequence item by
    item, an object by its own rendering; never an object's default repr, which carries its address."""
    if isinstance(v, (float, Decimal)):
        return f"REAL:{real_key(v)}"
    if v is None or isinstance(v, (bool, int, str, bytes)):
        return ascii(v)
    if isinstance(v, (tuple, list)):
        return "(" + ",".join(_value(x) for x in v) + ")"
    if isinstance(v, dict):
        return "{" + ",".join(f"{name}:{_value(x)}" for name, x in v.items()) + "}"
    own = type(v).__str__ is not object.__str__ or type(v).__repr__ is not object.__repr__
    return f"{type(v).__name__}:{v}" if own else type(v).__name__


def _said(name: str | None) -> str:
    """What something is called, where the notation says that."""
    return f"{name} " if name else ""


def _shape(kind) -> str:
    return _Shapes().shape(kind)


#: The octets a part of a type has at most where it stands in the type's shape. A longer one -- a constraint, the items of an
#: enumeration, the components, a column or a table: what types share that one definition makes of another -- is a line of
#: its own in the inventory, and each type has the digest of it.
_LONG_PART = 1024


#: What the inventory calls the categories of JER encoding instructions: the word that a module writes.
_WORDS = {category: word for word, category in CATEGORIES.items()}


def _instruction_text(made) -> str:
    """What an instruction says besides its word: the string that a NAME gives, or the keyword, and those that a TEXT
    gives, each to its identifier or to ALL."""
    if isinstance(made, Name):
        return f" {_new(made.new)}"
    if isinstance(made, Text):
        return " " + ",".join(f"{of}={_new(new)}" for of, new in made.changes)
    return ""


def _new(new) -> str:
    return new.value if isinstance(new, NameKeyword) else ascii(new)


class _Shapes:
    """The shapes of types: what each compiles to, as text. A type's shape is its class, its own tags and
    constraint, and what it is made of. A component's or an element's type enters by its class, its name
    and a digest of its own shape, so an inline type is in the inventory in full, a type shared by many
    components is shaped once, and a recursive type -- whose back edge is a `Reference` by name, or an
    object already being shaped -- has a finite inventory. Built from explicit fields, never from a repr
    (whose set and dict order, and object addresses, are no content address)."""

    def __init__(self):
        self._digests: dict[int, str] = {}  # of the types, by object
        self._active: set[int] = set()  # those being shaped
        self._parts: dict[int, str] = {}  # what stands for a long part, by object
        self.long: dict[str, str] = {}  # the text of each of them, by its digest

    def part(self, whole, text) -> str:
        """`text()`, which is all that depends on the object `whole`, or what stands for it."""
        if id(whole) not in self._parts:
            written = text()
            octets = written.encode("utf-8")
            if len(octets) <= _LONG_PART:
                return written
            digest = self._parts[id(whole)] = f"#{hashlib.sha256(octets).hexdigest()[:16]}"
            self.long[digest] = written
        return self._parts[id(whole)]

    def _sub(self, t) -> str:
        key = id(t)
        label = f"{type(t).__name__}:{getattr(t, 'name', '?')}"
        if key in self._active:
            return f"{label}#cycle"
        if key not in self._digests:
            self._active.add(key)
            try:
                shape = self.shape(t)
            finally:
                self._active.discard(key)
            self._digests[key] = hashlib.sha256(shape.encode("utf-8")).hexdigest()[:16]
        return f"{label}#{self._digests[key]}"

    def _cell(self, v) -> str:
        """A cell of an object set's table: a type by its shape, a value or a value set by its content."""
        from bcir.asn1.schema import Asn1Type

        if isinstance(v, Asn1Type):
            return self._sub(v)
        return _value(v) + (self._beyond(v) if isinstance(v, _constraints.Constraint) else "")

    def _among(self, column, extensible: bool) -> str:
        cells = self.part(column, lambda: f"{{{','.join(sorted(map(self._cell, column)))}}}")
        return f"in{'+' if extensible else ''}{cells}"

    def _beyond(self, constraint) -> str:
        """What the text of a constraint only names: the shape of each type in it (X.680 51.6, X.682 11),
        and what each element that takes its values from objects takes (X.681 15.7, 15.8)."""
        out = ""
        for element in _constraints.elements(constraint):
            if isinstance(element, _constraints.OfType) and element.type is not None:
                out += f"<{_said(element.reference)}{self._sub(element.type)}>"
            elif isinstance(element, _constraints.FromObjects):
                out += self._among(element.column, element.extensible)
        return out

    def _rows(self, table) -> str:
        rows = []
        for row in table.rows:
            names = (
                row.names
            )  # what each type is written as in the object, which names a value of it in XER
            cells = (f"{f}={_said(names.get(f))}{self._cell(v)}" for f, v in sorted(row.items()))
            rows.append(";".join(cells))
        return f"{{{'|'.join(sorted(rows))}}}"

    def _related(self, of, field: str, table) -> str:
        """What an open type, or the `Relation` of a value field, is related to and by which table
        (X.682 10): the components, each with a `^` for every SEQUENCE or SET that its at-notation goes
        up, and their fields; the class with its identifier fields; and each row's cells (a type cell by
        its shape, a value cell by its value), the rows as a set. Without it, an object read wrong is
        invisible here."""
        rows = ""
        if table is not None:
            unique = f"[{','.join(table.identifiers)}]" if table.identifiers else ""
            rows = f"{table.object_class}{unique}{'+' if table.extensible else ''}"
            rows += self.part(table, lambda: self._rows(table))
        levels = of.governing_levels or (0,) * len(of.governing)
        paths = ",".join("^" * up + ".".join(p) for p, up in zip(of.governing, levels))
        return f"{field}<{paths}:{','.join(of.governing_fields)}>{rows}"

    def _instructed(self, instructions) -> str:
        """The JER encoding instructions of a type or a component (X.697 14 to 19), by the names of their categories: what
        no other rule sees, and what a module that gives them says besides."""
        said = sorted((_WORDS[type(made)], made) for made in instructions.values())
        return "".join(
            f"[{word}{self.part(made, lambda made=made: _instruction_text(made))}]"
            for word, made in said
        )

    def _items(self, kind) -> str:
        """The items of an enumeration: its root by value (X.691 14.1 numbers it so), then the additions."""
        items = lambda pairs: ",".join(f"{k}={v}" for k, v in pairs or ())  # noqa: E731
        root = sorted(kind.enumeration, key=lambda kv: (kv[1], kv[0]))
        enum = "{" + items(root) + ("|..." if kind.enum_extensible else "")
        return enum + ("|" + items(kind.enum_extension) if kind.enum_extension else "") + "}"

    def _members(self, members) -> str:
        rows = []
        for c in members:
            flags = ("O" if c.optional else "") + ("X" if c.extension else "")
            flags += f"D={_value(c.default)}" if c.has_default else ""
            flags += f"G={','.join(g.name for g in c.group)}" if getattr(c, "group", None) else ""
            tag = (
                "-"
                if c.tag is None
                else f"{getattr(c.tag_class, 'name', c.tag_class)}:{c.tag}:{'E' if c.explicit else 'I'}"
            )
            flags += self._instructed(c.instructions or {})
            rows.append(f"{c.name}:{self._sub(c.type)}:{tag}:{flags}")
        return f"({'|'.join(rows)})"

    def shape(self, kind) -> str:
        from bcir.asn1 import schema as s

        # What a constraint makes of a type that contains it is told by the reference to it alone.
        under = kind.resolved() if isinstance(kind, s.Reference) and kind.narrowed else kind
        constraint = getattr(under, "constraint", None)
        head = f"{type(kind).__name__}[{_tag(getattr(kind, 'tags', ()))}]"
        if constraint is not None:
            head += self.part(constraint, lambda: f"({constraint}){self._beyond(constraint)}")
        # A value field under a table constraint: the column its value is to be in (X.682 10.6), and what
        # selects its rows, which no encoding sees, so that a wrong one was invisible here.
        column = getattr(under, "table_values", None)
        if column is not None:
            head += self._among(column, under.table_extensible)
            of = under.table_relation
            head += f"by {self._related(of, of.field, of.table)} " if of is not None else ""
        # The place that a type leads back to itself from may give it others than it has elsewhere, or none.
        head += self._instructed(s.resolve(kind).final_instructions())
        if isinstance(kind, s.Reference):
            return f"{head}->{kind.target_name}"
        if isinstance(kind, s.Primitive):
            enum = ""
            if kind.enumeration is not None:
                enum = self.part(kind.enumeration, lambda: self._items(kind))
            if kind.named_bits:
                enum = "{bits}"  # a NamedBitList: its trailing 0 bits carry nothing (X.680 22.7)
            # X.682 11: a contents constraint is the type's, not a subtype's, so it is no part of
            # `constraint` -- without these two, `OCTET STRING (CONTAINING T)` and a bare `OCTET
            # STRING` had one inventory, and a CONTAINING type read wrong was invisible here.
            contains = ""
            if kind.contains is not None:
                contains = f"<{_said(kind.reference)}{self._sub(kind.contains)}>"
            arcs = kind.encoded_by
            encoded = (
                "" if arcs is None else self.part(arcs, lambda: "/" + ".".join(map(str, arcs)))
            )
            return f"{head}U{int(kind.universal)}{enum}{contains}{encoded}"
        if isinstance(kind, (s.SequenceOf, s.SetOf)):
            named = _said(kind.identifier) + _said(kind.reference)
            return f"{head}of({named}{self._sub(kind.element)})"
        if isinstance(kind, s.OpenType):
            field = (kind.field or "") + (f"={kind.value_field}" if kind.value_field else "")
            return head + self._related(kind, field, kind.table)
        members = getattr(kind, "components", None) or getattr(kind, "alternatives", None)
        if members is None:
            return head
        mark = "+" if getattr(kind, "extensible", False) else ""
        mark += str(getattr(kind, "trailing", 0) or "")  # root components after a second marker
        return f"{head}{mark}{self.part(members, lambda: self._members(members))}"


def type_inventory(lowered) -> tuple[str, ...]:
    """The module's type assignments, one line each (`name = shape`), in name order, and then the long
    parts of their shapes, one line each, by digest."""
    shapes = _Shapes()
    types = tuple(
        f"{name} = {shapes.shape(kind)}" for name, kind in sorted(lowered.module.types.items())
    )
    return types + tuple(f"{digest} = {text}" for digest, text in sorted(shapes.long.items()))


def inventory_digest(lowered) -> str:
    return hashlib.sha256("\n".join(type_inventory(lowered)).encode("utf-8")).hexdigest()


# --- the manifest, the sources and the vendored modules ---------------------------------------------------------


def load_manifest(root: str = CORPUS_DIR) -> dict:
    with open(os.path.join(root, MANIFEST), encoding="utf-8") as fh:
        manifest = json.load(fh)
    if manifest.get("schema") != MANIFEST_SCHEMA:
        raise CorpusError(f"{MANIFEST}: schema {manifest.get('schema')!a} is not {MANIFEST_SCHEMA}")
    return manifest


def load_census(root: str = CORPUS_DIR) -> dict:
    with open(os.path.join(root, CENSUS), encoding="utf-8") as fh:
        doc = json.load(fh)
    if doc.get("schema") != CENSUS_SCHEMA:
        raise CorpusError(f"{CENSUS}: schema {doc.get('schema')!a} is not {CENSUS_SCHEMA}")
    return doc


def source_parts(source: dict) -> list[dict]:
    """What a source is fetched as, each with its `url`, `bytes` and `sha256`: the source itself, one text
    or one archive, or its `parts`, the files of modules that a body publishes one by one (ITU-T's, and
    those on ETSI's forge)."""
    return list(source["parts"]) if "parts" in source else [source]


def part_file(source: dict, k: int) -> str:
    """The name that part `k` of a fetched source has in a directory of sources: a specification's archive
    is `<id>.zip`, an RFC's text `<id>.txt`, and the files of a source in parts are `<id>.<n>.asn`, from 1."""
    if "parts" in source:
        return f"{source['id']}.{k + 1}.asn"
    return source["id"] + (".zip" if source["url"].endswith(".zip") else ".txt")


def source_file(source: dict) -> str:
    """The name of a source that is fetched as one file (`part_file`)."""
    if "parts" in source:
        raise CorpusError(f"{source['id']}: a source in parts is more than one file")
    return part_file(source, 0)


def read_source(directory: str, source: dict):
    """What `directory` holds of a source, for `extract_source`: its octets, or those of each of its
    parts in order. Of a file no more is read than its pinned length and one octet, which is what
    refusing a longer one takes. A file that is not there is named."""
    held = []
    for k, part in enumerate(source_parts(source)):
        name = part_file(source, k)
        path = os.path.join(directory, name)
        if not os.path.isfile(path):
            raise CorpusError(f"{source['id']}: no {name} in {directory}")
        with open(path, "rb") as fh:
            held.append(fh.read(int(part["bytes"]) + 1))
    return held if "parts" in source else held[0]


def source_modules(source: dict, data) -> list[tuple[str, str]]:
    """The modules that a source's octets hold, as (name, text): those of an RFC's text, or of a
    specification's archive, where the source's entry says how the specification marks them (`marks`) or
    which `files` they are, beside its document or in an archive that has none (`document` false), and
    names what is `left_out`, each with its reason. Of a source in `parts`, `data` is each part's octets in
    order, and each is a file of modules and nothing else. The files of a source are UTF-8, or what it
    says they are (`encoding`)."""
    encoding = source.get("encoding", "utf-8")
    try:
        if "parts" in source:
            found: list[tuple[str, str]] = []
            for k, octets in enumerate(data):
                found += spec.file_modules(part_file(source, k), octets, encoding)
            names = [name for name, _text in found]
            if twice := sorted({name for name in names if names.count(name) > 1}):
                raise spec.SpecError(f"two modules of one name: {', '.join(twice)}")
            return found
        if not source_file(source).endswith(".zip"):
            return extract_rfc_modules(data.decode("utf-8"))
        left_out = [entry.get("file", entry.get("name")) for entry in source.get("left_out", ())]
        files, document = source.get("files", ()), source.get("document", True)
        return spec.modules(data, source.get("marks"), files, left_out, document, encoding)
    except spec.SpecError as exc:
        raise CorpusError(f"{source['id']}: {exc}") from exc


def extract_source(source: dict, data) -> list[Module]:
    """A source's modules out of its fetched octets, every step held to the manifest: the octets'
    length and SHA-256, the set of module names the extraction finds, and each module's own digest
    (for a vendored source, of the file it is vendored as: `vendored_header` plus the module). Of a
    source in `parts`, `data` is each part's octets in order, and each part is held to its own pins."""
    what = source["id"]
    parts = source_parts(source)
    fetched = list(data) if "parts" in source else [data]
    if len(fetched) != len(parts):
        raise CorpusError(f"{what}: {len(fetched)} files, not the pinned {len(parts)}")
    for k, (part, octets) in enumerate(zip(parts, fetched)):
        file = what if "parts" not in source else f"{what}: {part_file(source, k)}"
        if len(octets) != part["bytes"]:
            raise CorpusError(f"{file}: {len(octets)} octets, not the pinned {part['bytes']}")
        require_digest(octets, part["sha256"], file)
    found = dict(source_modules(source, data))
    pinned = {m["name"]: m for m in source["modules"]}
    if set(found) != set(pinned):
        raise CorpusError(
            f"{what}: extracted modules {sorted(found)} are not the pinned {sorted(pinned)}"
        )
    header = vendored_header(source) if source.get("vendored") else ""
    out = []
    for entry in source["modules"]:
        text, key = header + found[entry["name"]], f"{what}/{entry['name']}"
        require_digest(text.encode("utf-8"), entry["sha256"], key)
        earlier = tuple(entry.get("earlier", ()))
        out.append(Module(what, entry["name"], corrected(text, entry, key), earlier))
    return out


def read_vendored(source: dict, entry: dict, root: str = CORPUS_DIR) -> Module:
    """One vendored module of a manifest's `source`: its file held to the pinned SHA-256, and its
    text with the errata its `entry` quotes."""
    key = f"{source['id']}/{entry['file']}"
    path = os.path.join(root, source["id"], entry["file"])
    if not os.path.isfile(path):
        raise CorpusError(f"{key}: pinned but missing")
    with open(path, "rb") as fh:
        data = fh.read()
    require_digest(data, entry["sha256"], key)
    earlier = tuple(entry.get("earlier", ()))
    return Module(source["id"], entry["name"], corrected(data.decode("utf-8"), entry, key), earlier)


def load_vendored(root: str = CORPUS_DIR) -> list[Module]:
    """Every vendored module, each held to its pinned SHA-256; a file under a source's directory
    the manifest does not pin is refused, so nothing unpinned enters the census."""
    manifest = load_manifest(root)
    out: list[Module] = []
    for source in manifest["sources"]:
        if not source.get("vendored"):
            continue
        directory = os.path.join(root, source["id"])
        pinned = {m["file"]: m for m in source["modules"]}
        files = [m["file"] for m in source["modules"]]
        if len(pinned) != len(files) or any(
            os.path.basename(f) != f or not f.endswith(".asn1") for f in files
        ):
            raise CorpusError(
                f"{source['id']}: a module file pinned twice, or not a plain .asn1 name"
            )
        if not os.path.isdir(directory):
            raise CorpusError(f"{source['id']}: vendored, but its directory is missing")
        present = sorted(f for f in os.listdir(directory) if not f.startswith("."))
        for name in present:
            if name not in pinned:
                raise CorpusError(f"{source['id']}/{name}: not pinned in the manifest")
        out += [read_vendored(source, entry, root) for entry in pinned.values()]
    return out


# --- the census ---------------------------------------------------------------------------------------------------


def census(
    modules: list[Module],
    order: list[str] | None = None,
    lowered_out: dict | None = None,
    absent: bool = False,
) -> dict[str, dict]:
    """Each module compiled against the modules it imports: a module whose import resolves to
    no corpus module, or to a refused one, is refused for that. An import resolves to the
    module of that name in the same source first, then in the latest source of `order` (the
    manifest's order) that has one. A module without an IMPORTS clause takes from those that it
    names in its external references (X.680 13.17), and the same is said of them. Modules that
    import one another, directly or around a longer cycle, are lowered together
    (`sibling_lowerers`), as X.680 allows them to be.
    Returns, per `source/name`: `{"status": "compiled", "types": N, "digest": ...}` or
    `{"status": "refused", "stage": ..., "message": ...}`; every exit is a row (L1).

    `lowered_out`, when given, receives every compiled module's `LoweredModule` by the same
    key, so a consumer of the compiled corpus (IF-3's value generator) reads the modules the
    census compiled rather than compiling them a second, possibly different, way.

    With `absent`, an import that resolves to no corpus module does not refuse the module: it is
    read without that one, as `compile_module` reads a module by itself, and refused where a type or
    a value of it needs what that one has."""
    from .ast import SymbolsFromModule
    from .lexer import Asn1SyntaxError
    from .lower import (
        Asn1SemanticError,
        Links,
        SiblingRefused,
        all_run,
        identifier,
        lower,
        sibling_lowerers,
    )
    from .parser import parse_module

    by_key = {m.key: m for m in modules}
    sources = order or sorted({m.source for m in modules})
    nodes, rows, lowered = {}, {}, {}

    def crash(exc: BaseException) -> dict:
        return {"status": "refused", "stage": "crash", "message": f"{type(exc).__name__}: {exc}"}

    for m in modules:
        try:
            nodes[m.key] = parse_module(m.text, m.key, frozenset(m.earlier))
        except (Asn1SyntaxError, Asn1SemanticError) as exc:
            rows[m.key] = {"status": "refused", "stage": "parse", "message": str(exc)}
        except Exception as exc:  # noqa: BLE001 -- a crash is a finding of its own, never a lost row (L1)
            rows[m.key] = crash(exc)

    identifiers = {key: identifier(node.oid) for key, node in nodes.items()}
    renamed: dict[str, list[str]] = {}

    def named(key: str, name: str) -> str | None:
        """The module that `name` means in `key`: the one in its own source first, then in the latest source
        that carries one."""
        carrying = [key.split("/", 1)[0], *reversed(sources)]
        return next((f"{s}/{name}" for s in carrying if f"{s}/{name}" in by_key), None)

    def near(key: str, other: str) -> tuple:
        """How near to `key` a module is, by where a name is sought (`named`)."""
        source = other.split("/", 1)[0]
        return source == key.split("/", 1)[0], sources.index(source) if source in sources else -1

    links = Links(nodes, identifiers, named, near)

    def resolve(key: str, item) -> str | None:
        """The module an IMPORTS list of `key` takes from, and a note where that has another name."""
        found = links.taken(key, item)
        if found in nodes and nodes[found].name != item.module:
            renamed.setdefault(key, []).append(f"{item.module} -> {found}")
        return found

    def taken_from(node) -> list:
        return [*node.imports, *(SymbolsFromModule((), name) for name in node.externals)]

    deps = {
        key: [(item.module, resolve(key, item)) for item in taken_from(node)]
        for key, node in nodes.items()
    }

    def components() -> list[list[str]]:
        """Tarjan's strongly connected components of the import graph, each listed after the
        ones it imports from; iterative, so a long import chain cannot exhaust the stack."""
        index: dict[str, int] = {}
        low: dict[str, int] = {}
        on: set[str] = set()
        stack: list[str] = []
        out: list[list[str]] = []

        def visit(key: str) -> tuple:
            index[key] = low[key] = len(index)
            stack.append(key)
            on.add(key)
            return key, iter([dep for _, dep in deps[key] if dep in nodes])

        for root in nodes:
            if root in index:
                continue
            work = [visit(root)]
            while work:
                key, successors = work[-1]
                nxt = next(successors, None)
                if nxt is not None:
                    if nxt not in index:
                        work.append(visit(nxt))
                    elif nxt in on:
                        low[key] = min(low[key], index[nxt])
                    continue
                work.pop()
                if work:
                    parent = work[-1][0]
                    low[parent] = min(low[parent], low[key])
                if low[key] == index[key]:
                    group = []
                    while True:
                        member = stack.pop()
                        on.discard(member)
                        group.append(member)
                        if member == key:
                            break
                    out.append(group)
        return out

    #: What is wrong with a module as another came upon it, which imports from it.
    told: dict[str, dict] = {}

    def attempt(key: str, lowering) -> None:
        """Do `lowering()` for the module `key`, whose row says why where that is refused."""
        try:
            lowering()
        except SiblingRefused as exc:  # the refusal is the sibling's: this module imports it
            rows[key] = {
                "status": "refused",
                "stage": "import",
                "message": f"imports {exc.module} ({exc.key}), which is refused",
            }
            row = {"status": "refused", "stage": "lower", "message": str(exc.cause)}
            told.setdefault(exc.key, row)
        except (Asn1SyntaxError, Asn1SemanticError) as exc:
            rows[key] = {"status": "refused", "stage": "lower", "message": str(exc)}
        except Exception as exc:  # noqa: BLE001 -- a crash is a finding of its own, never a lost row (L1)
            rows[key] = crash(exc)

    def run(key: str, lowerer=None) -> None:
        def lowering() -> None:
            made = lowerer.run() if lowerer is not None else lower(nodes[key], imports_of(key))
            links.hold(key, made)
            digest = inventory_digest(made)
            lowered[key] = made
            rows[key] = {
                "status": "compiled",
                "types": len(made.module.types),
                "digest": digest,
            }

        attempt(key, lowering)

    def imports_of(key: str, within=()) -> dict:
        """What the names of the modules that `key` takes from denote: a module lowered already, or
        the key of one lowered beside it."""
        return {
            name: dep if dep in within else lowered[dep]
            for name, dep in deps[key]
            if dep is not None
        }

    def refuse_importers_of_refused(group: list[str], members: set[str]) -> None:
        """A module of the group importing a refused member is refused for it, before the group
        is lowered (so no module is lowered without a module it imports) and after."""
        changed = True
        while changed:
            changed = False
            for key in group:
                if key in rows and rows[key]["status"] != "compiled":
                    continue
                for name, dep in deps[key]:
                    if dep in members and dep in rows and rows[dep]["status"] != "compiled":
                        rows[key] = {
                            "status": "refused",
                            "stage": "import",
                            "message": f"imports {name} ({dep}), which is refused",
                        }
                        changed = True
                        break

    for group in components():
        members = set(group)
        for key in group:  # an import no corpus module carries, or a refused one outside the group
            for name, dep in deps[key]:
                if dep is None and absent:
                    continue
                if dep is None:
                    rows[key] = {
                        "status": "refused",
                        "stage": "import",
                        "message": f"imports {name}, which no corpus source carries",
                    }
                    break
                if dep not in members and rows.get(dep, {}).get("status") != "compiled":
                    rows[key] = {
                        "status": "refused",
                        "stage": "import",
                        "message": f"imports {name} ({dep}), which is refused",
                    }
                    break
        refuse_importers_of_refused(group, members)
        live = [key for key in group if key not in rows]
        if len(group) == 1 and live and all(dep != live[0] for _, dep in deps[live[0]]):
            run(live[0])
            continue
        if live:
            lowerers = sibling_lowerers(
                {k: nodes[k] for k in live}, {k: imports_of(k, live) for k in live}
            )
            for key in live:
                attempt(key, lowerers[key].read)
            for key in live:
                if key not in rows:
                    run(key, lowerers[key])
            all_run(lowerers, {key: lowered[key] for key in live if key in lowered})
            for key in live:  # of two that are each wrong, each may come upon the other's first
                if key in told and rows[key].get("stage", "import") == "import":
                    rows[key] = told[key]
        refuse_importers_of_refused(group, members)

    for key, notes in renamed.items():  # an import whose name is not its module's, recorded
        rows[key] = {**rows[key], "resolved_by_oid": sorted(set(notes))}
    if lowered_out is not None:
        lowered_out.update(
            (m.key, lowered[m.key]) for m in modules if rows[m.key]["status"] == "compiled"
        )
    return {m.key: rows[m.key] for m in modules}


def compiled_vendored(root: str = CORPUS_DIR) -> dict:
    """Every vendored module the census compiles, as `LoweredModule` by `source/name`: the
    corpus IF-3's generator draws values from and the fuzz seeds are made of. Compiled the way
    the census compiles them (`census(..., lowered_out=...)`), never a second way."""
    lowered: dict = {}
    census(load_vendored(root), [s["id"] for s in load_manifest(root)["sources"]], lowered)
    return lowered


# --- naming the construct a refusal stands on ----------------------------------------------------------------------

_SITE = re.compile(r":(\d+):(\d+): ")


def _site_lines(row: dict, text: str) -> tuple[str, str]:
    """The source line a refusal names (`source:line:col: ...`) and the code line before it."""
    found = _SITE.search(row.get("message", ""))
    if not found:
        return "", ""
    lines = text.split("\n")
    k = int(found.group(1)) - 1
    here = lines[k] if 0 <= k < len(lines) else ""
    before = next((lines[j] for j in range(k - 1, -1, -1) if lines[j].strip()), "") if k > 0 else ""
    return here, before


def _message(pattern: str):
    rx = re.compile(pattern)
    return lambda row, text, here, before: bool(rx.search(row.get("message", "")))


def _all(*rules):
    return lambda row, text, here, before: all(r(row, text, here, before) for r in rules)


def _before(pattern: str):
    rx = re.compile(pattern)
    return lambda row, text, here, before: bool(rx.search(_COMMENT.sub(" ", before)))


def _here(pattern: str):
    rx = re.compile(pattern)
    return lambda row, text, here, before: bool(rx.search(here))


def _macro_above(row, text, here, before) -> bool:
    found = _SITE.search(row.get("message", ""))
    head = "\n".join(text.split("\n")[: int(found.group(1))]) if found else ""
    return bool(re.search(r"\bMACRO\s*::=", _COMMENT.sub(" ", head)))


#: (stage, construct, rule), first match wins. The construct names what the front end refused, in
#: the standard's words where it has them; the rule recognises it from the refusal and the source
#: line it names. A refused row no rule names is "unclassified", which the census test refuses.
CONSTRUCTS = (
    (
        "import",
        "import: no corpus source carries the module",
        _message(r"which no corpus source carries"),
    ),
    ("import", "import: the imported module is refused", _message(r"which is refused$")),
    ("parse", "X.208 MACRO definition (withdrawn from X.680)", _macro_above),
    (
        "parse",
        "X.208 macro value notation (an SMI macro instance)",
        _message(r"expected '::=', found '[A-Z][A-Z0-9]*(-[A-Z0-9]+)+'"),
    ),
    (
        "parse",
        "X.208 unnamed component (X.680 requires an identifier)",
        _message(r"expected identifier, found '(CHOICE|SEQUENCE|SET)'"),
    ),
    (
        "parse",
        "TAGS without a tag default (a source defect)",
        _message(r"expected '::=', found 'TAGS'"),
    ),
    (
        "parse",
        "a comment wrapped onto a line without its -- (a source defect)",
        _all(_before(r"^\s*$"), _here(r"^\s*[a-z][a-z ,.;:()'-]*$")),
    ),
    (
        # The wrapped line stands where a parameter of a user-defined constraint would, and the `--` that
        # ends it opens a comment, which swallows the closing brace (RFC 8017's CONSTRAINED BY).
        "parse",
        "a comment wrapped onto a line without its -- (a source defect)",
        _all(
            _message(r"expected a type, found '[a-z]"),
            _here(r"^[ \t]*[a-z][A-Za-z ,.;:()']*--"),
        ),
    ),
    (
        "parse",
        "a comment whose hyphen is printed as a dash (a source defect)",
        _all(
            _message(r"unexpected character '\\u201[34]'$"),
            _here(r"-[\u2013\u2014]|[\u2013\u2014]-"),
        ),
    ),
)


def rule_index(row: dict, text: str) -> int | None:
    """The index of the first `CONSTRUCTS` rule that recognises a refused row, or None."""
    here, before = _site_lines(row, text)
    for index, (stage, _construct, rule) in enumerate(CONSTRUCTS):
        if stage == row.get("stage") and rule(row, text, here, before):
            return index
    return None


def classify(row: dict, text: str) -> str:
    """The construct a refused row stands on, by the first `CONSTRUCTS` rule that recognises it;
    "unclassified" when none does. A compiled row names none."""
    if row.get("status") != "refused":
        return ""
    if row.get("stage") == "crash":
        return "crash: the front end raised instead of refusing"
    index = rule_index(row, text)
    return "unclassified" if index is None else CONSTRUCTS[index][1]


def census_document(vendored: list[Module], fetched: list[Module] | None, order: list[str]) -> dict:
    """The census file: the vendored modules on their own (what every run re-checks offline) and,
    when the fetched sources are at hand, every module together. Each refused row carries its
    construct."""

    def rows(modules: list[Module]) -> dict:
        out = census(modules, order)
        text = {m.key: m.text for m in modules}
        for key, row in out.items():
            if row["status"] == "refused":
                row["construct"] = classify(row, text[key])
        return out

    doc = {"schema": CENSUS_SCHEMA, "vendored": rows(vendored)}
    if fetched is not None:
        doc["all"] = rows(vendored + fetched)
    return doc


def census_problems(doc: dict, committed: dict) -> list[str]:
    """Every difference between a census computed now and the committed one, and every refused
    row that names no construct. Empty is the census holding."""
    problems = []
    for section in ("vendored", "all"):
        if section not in doc:
            continue
        want, got = committed.get(section, {}), doc[section]
        for key in sorted(set(want) | set(got)):
            if want.get(key) != got.get(key):
                problems.append(f"{section} {key}: committed {want.get(key)} != now {got.get(key)}")
        for key, row in got.items():
            if row.get("construct") == "unclassified" or row.get("stage") == "crash":
                problems.append(
                    f"{section} {key}: the refusal names no construct: {row.get('message')}"
                )
    return problems


def census_report(doc: dict) -> str:
    """How many modules compile, then how many each refused construct stops, most first."""
    from collections import Counter

    rows = doc.get("all") or doc["vendored"]
    compiled = sum(1 for r in rows.values() if r["status"] == "compiled")
    tally = Counter(r["construct"] for r in rows.values() if r["status"] == "refused")
    lines = [f"{compiled} of {len(rows)} modules compile"]
    lines += [
        f"{n:4d}  {construct}"
        for construct, n in sorted(tally.items(), key=lambda kv: (-kv[1], kv[0]))
    ]
    return "\n".join(lines)

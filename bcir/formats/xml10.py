"""IF-17: XML 1.0 (Fifth Edition) with Namespaces in XML 1.0 (Third Edition), a general bounded
reader and writer beside XER (docs/BCIR_INTERFACE_PHASE_ROADMAP.md, IF-17).

**Reading** (`read(octets)`, or `read_text(text)` for text already decoded) is a non-validating
processor's (XML 1.0 §5.1) over the document entity alone:

* **Encodings** (§4.3.3, Appendix F): UTF-8 (with or without its byte order mark) and UTF-16 with
  its byte order mark, which every processor reads, and US-ASCII and ISO-8859-1. An encoding
  declaration that contradicts the octets is a fatal error; any other encoding is refused as
  outside this profile, by name.
* **Well-formedness**: every production of §2 to §4 the document entity can contain, and every
  well-formedness constraint, is checked; a violation is a fatal error (`XmlError.kind ==
  "not-wf"`), named with its production or constraint and its line. Characters are XML 1.0's
  (§2.2), names the Fifth Edition's (§2.3), line ends normalized (§2.11).
* **The internal DTD subset** is read: its declarations are checked, attribute defaults are
  applied and attribute values normalized by their declared types (§3.3.3), as §5.1 requires of
  a non-validating processor; notations are kept for the canonical form.
* **Entities** -- the profile's line: the five predefined entities and character references are
  expanded; **every other entity is refused** (`kind == "profile"`): an external DTD subset, an
  external entity and any reference to a declared general or parameter entity. So
  billion-laughs inputs and external-entity (XXE) inputs are refused before anything is expanded
  or fetched. A reference to an entity that is declared nowhere remains the fatal error
  §4.1's "Entity Declared" makes it.
* **Namespaces** (`namespaces=True`, the default): every name a QName, every prefix declared,
  `xml` and `xmlns` bound as Namespaces in XML 1.0 §3 requires, attributes unique by expanded
  name, no colon in an entity name, a PI target or a notation name (§7); `kind == "ns"`.
* **Bounds** (`Profile`): input octets, element depth, attributes per element and nodes per
  document, each refused by name where it is passed (`kind == "limit"`); the element stack is
  explicit, so depth costs no recursion (docs/security/laws.md L3).

XML 1.1 documents are refused as outside this profile.

**Writing** (`write(document)`) emits UTF-8 with an XML declaration, escaping what must be escaped,
and refuses a name that is not one, a character outside XML 1.0's characters, a comment holding
`--` or ending in `-`, a processing instruction named `xml` or holding `?>`; `read(write(d))`
gives back `d`'s elements, attributes and text. `canonical(document)` is James Clark's canonical
XML, the form the W3C suite's expected outputs take (its second form when notations are declared).
Both refuse a tree that holds a value of another kind, or an element within itself.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from bcir.refusals import Refusal, value_shown

XML_NS = "http://www.w3.org/XML/1998/namespace"
XMLNS_NS = "http://www.w3.org/2000/xmlns/"
_PREDEFINED = {"lt": "<", "gt": ">", "amp": "&", "apos": "'", "quot": '"'}


#: Why a document is outside this profile: `XmlError.code` for `kind == "profile"`.
PROFILE_CODES = (
    "entity",
    "external-entity",
    "parameter-entity",
    "undeclared",
    "encoding",
    "version",
)


class XmlError(Refusal, ValueError):
    """A document refused: `kind` is "not-wf" (a fatal error of XML 1.0), "ns" (a constraint of
    Namespaces in XML 1.0), "profile" (outside this profile, `code` one of `PROFILE_CODES`) or
    "limit" (a bound passed)."""

    def __init__(self, kind: str, message: str, line: int | None = None, code: str | None = None):
        self.kind = kind
        self.line = line
        self.code = code
        super().__init__(f"{kind}: line {line}: {message}" if line else f"{kind}: {message}")


@dataclass(frozen=True)
class Profile:
    namespaces: bool = True
    max_bytes: int = 1 << 24
    max_depth: int = 256
    max_attributes: int = 1024
    max_nodes: int = 1 << 20


DEFAULT = Profile()


@dataclass
class Text:
    data: str


@dataclass
class PI:
    target: str
    data: str


@dataclass
class Comment:
    data: str


@dataclass
class Element:
    name: str
    attributes: list = field(default_factory=list)  # (name, value): specified, then defaulted
    children: list = field(default_factory=list)
    namespace: str | None = None  # the expanded name, when read with namespaces
    local: str = ""

    def attribute(self, name: str) -> str | None:
        return next((v for n, v in self.attributes if n == name), None)


@dataclass
class Notation:
    name: str
    public: str | None
    system: str | None


@dataclass
class Document:
    root: Element
    prolog: list = field(default_factory=list)  # PIs and comments before the root
    epilog: list = field(default_factory=list)  # PIs and comments after it
    version: str = "1.0"
    encoding: str | None = None
    standalone: bool | None = None
    doctype: str | None = None
    notations: dict = field(default_factory=dict)


# --- characters and names (§2.2, §2.3) ---------------------------------------------------------

_CHAR = "\t\n\r\x20-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff"
_NOT_CHAR = re.compile(f"[^{_CHAR}]")
_NSC = (
    ":A-Z_a-z\xc0-\xd6\xd8-\xf6\xf8-\u02ff\u0370-\u037d\u037f-\u1fff\u200c-\u200d\u2070-\u218f"
    "\u2c00-\u2fef\u3001-\ud7ff\uf900-\ufdcf\ufdf0-\ufffd\U00010000-\U000effff"
)
_NC = _NSC + "\\-.0-9\xb7\u0300-\u036f\u203f-\u2040"
_NAME = re.compile(f"[{_NSC}][{_NC}]*")
_NMTOKEN = re.compile(f"[{_NC}]+")
_NCNAME = re.compile(f"[{_NSC.replace(':', '')}][{_NC.replace(':', '')}]*")
_S = re.compile("[\x20\t\n\r]+")
_CHARDATA = re.compile("[^<&]*")
_PUBID = re.compile("[\x20\r\na-zA-Z0-9\\-'()+,./:=?;!*#@$_%]*")
_ENCNAME = re.compile("[A-Za-z][A-Za-z0-9._\\-]*")
_ENCODINGS = {"UTF-8": "utf-8", "UTF-16": "utf-16", "US-ASCII": "ascii", "ISO-8859-1": "latin-1"}


def is_name(s: str) -> bool:
    return bool(_NAME.fullmatch(s))


def _is_char(c: str) -> bool:
    return not _NOT_CHAR.match(c)


# --- the document entity's octets (§4.3.3, Appendix F) -----------------------------------------


def _decode(data: bytes) -> tuple:
    """(text, the encoding read, whether a byte order mark began it)."""
    if data.startswith(b"\xef\xbb\xbf"):
        family, body, bom = "UTF-8", data[3:], True
    elif data.startswith(b"\xfe\xff") or data.startswith(b"\xff\xfe"):
        if data[:4] in (b"\xff\xfe\x00\x00",):
            raise XmlError(
                "profile", "UCS-4 is outside this profile (UTF-8 and UTF-16)", code="encoding"
            )
        family, body, bom = "UTF-16", data, True
    elif data[:4] in (
        b"\x00\x00\x00\x3c",
        b"\x3c\x00\x00\x00",
        b"\x00\x00\xfe\xff",
        b"\x00\x00\x3c\x00",
        b"\x00\x3c\x00\x00",
    ):
        raise XmlError(
            "profile", "UCS-4 is outside this profile (UTF-8 and UTF-16)", code="encoding"
        )
    elif data[:4] == b"\x4c\x6f\xa7\x94":
        raise XmlError("profile", "EBCDIC is outside this profile", code="encoding")
    else:
        family, body, bom = "UTF-8", data, False
    declared = None
    if family == "UTF-8":
        m = re.match(
            rb"<\?xml[\x20\t\r\n][^>]*?encoding[\x20\t\r\n]*=[\x20\t\r\n]*(['\"])([A-Za-z0-9._\-]*)\1",
            body,
        )
        if m and body.startswith(b"<?xml"):
            declared = m.group(2).decode("ascii")
    else:
        head = data[2:202].decode(
            "utf-16-be" if data[:2] == b"\xfe\xff" else "utf-16-le", "replace"
        )
        m = re.match(
            r"<\?xml[\x20\t\r\n][^>]*?encoding[\x20\t\r\n]*=[\x20\t\r\n]*(['\"])([A-Za-z0-9._\-]*)\1",
            head,
        )
        declared = m.group(2) if m else None
    codec = None
    if declared is not None:
        up = declared.upper()
        if up not in _ENCODINGS:
            raise XmlError(
                "profile",
                f"encoding {declared!r} is outside this profile (UTF-8, UTF-16, US-ASCII, ISO-8859-1)",
                code="encoding",
            )
        if family == "UTF-16" and up != "UTF-16":
            raise XmlError(
                "not-wf", f"a UTF-16 byte order mark and the declared encoding {declared} (§4.3.3)"
            )
        if family == "UTF-8" and up == "UTF-16":
            raise XmlError(
                "not-wf", "encoding UTF-16 declared, and no UTF-16 byte order mark (§4.3.3)"
            )
        if bom and family == "UTF-8" and up != "UTF-8":
            raise XmlError(
                "not-wf", f"a UTF-8 byte order mark and the declared encoding {declared} (§4.3.3)"
            )
        codec = _ENCODINGS[up]
    else:
        codec = "utf-16" if family == "UTF-16" else "utf-8"
    try:
        text = body.decode(codec)
    except UnicodeDecodeError as exc:
        raise XmlError("not-wf", f"octet {exc.start} is not {codec} (§4.3.3)") from None
    return text, declared, bom


def read(data: bytes, profile: Profile = DEFAULT) -> Document:
    if not isinstance(data, (bytes, bytearray)):
        raise TypeError("a document is read from octets (read_text reads text)")
    if len(data) > profile.max_bytes:
        raise XmlError("limit", f"{len(data)} octets: past this profile's {profile.max_bytes}")
    text, declared, _ = _decode(bytes(data))
    return _Reader(text, profile, declared).document()


def read_text(text: str, profile: Profile = DEFAULT) -> Document:
    if len(text) > profile.max_bytes:
        raise XmlError("limit", f"{len(text)} characters: past this profile's {profile.max_bytes}")
    return _Reader(text, profile, None).document()


# --- the reader ---------------------------------------------------------------------------------


@dataclass
class _AttDef:
    name: str
    type: str  # CDATA, ID, ..., NOTATION or ENUM
    default: str  # #REQUIRED, #IMPLIED, #FIXED or VALUE
    value: str | None


class _Reader:
    def __init__(self, text: str, profile: Profile, declared: str | None):
        bad = _NOT_CHAR.search(text)
        self.raw = text
        if bad:
            self.s = text
            self.fail(f"U+{ord(bad.group()):04X} is not an XML character (§2.2 [2])", bad.start())
        self.s = text.replace("\r\n", "\n").replace("\r", "\n")  # §2.11
        self.i = 0
        self.p = profile
        self.declared_encoding = declared
        self.attlists: dict = {}  # element name -> {attribute name: _AttDef}
        self.general: dict = {}  # declared general entities: name -> external?
        self.parameter: dict = {}
        self.notations: dict = {}
        self.has_dtd = False
        self.external_subset = False
        self.pe_refs = False
        self.standalone = None
        self.nodes = 0

    # positions and errors
    def line(self, at: int | None = None) -> int:
        return self.s.count("\n", 0, self.i if at is None else at) + 1

    def fail(self, msg: str, at: int | None = None, kind: str = "not-wf"):
        raise XmlError(kind, msg, self.line(at))

    def profile(self, msg: str, code: str, at: int | None = None):
        raise XmlError("profile", msg + " (outside this profile)", self.line(at), code)

    def startswith(self, t: str) -> bool:
        return self.s.startswith(t, self.i)

    def expect(self, t: str, what: str):
        if not self.s.startswith(t, self.i):
            self.fail(f"expected {t!r} ({what})")
        self.i += len(t)

    def S(self, required: bool, what: str = "white space") -> bool:
        m = _S.match(self.s, self.i)
        if m:
            self.i = m.end()
            return True
        if required:
            self.fail(f"expected {what} (§2.3 [3] S)")
        return False

    def name(self, what: str = "a Name") -> str:
        m = _NAME.match(self.s, self.i)
        if not m:
            self.fail(f"expected {what} (§2.3 [5] Name)")
        self.i = m.end()
        return m.group()

    def quoted(self, what: str) -> str:
        q = self.s[self.i : self.i + 1]
        if q not in ("'", '"'):
            self.fail(f"expected a quoted {what}")
        end = self.s.find(q, self.i + 1)
        if end < 0:
            self.fail(f"an unterminated {what}")
        v = self.s[self.i + 1 : end]
        self.i = end + 1
        return v

    def count(self):
        self.nodes += 1
        if self.nodes > self.p.max_nodes:
            self.fail(f"more than {self.p.max_nodes} nodes", kind="limit")

    # the document (§2.1 [1])
    def document(self) -> Document:
        doc = Document(Element(""))
        if self.startswith("<?xml") and (len(self.s) == 5 or self.s[5] in " \t\n?"):
            self.xmldecl(doc)
        elif self.declared_encoding is not None:
            self.fail("an encoding was read from no XML declaration")
        prolog = []
        while True:
            self.S(False)
            if self.startswith("<!--"):
                prolog.append(self.comment())
            elif self.startswith("<?"):
                prolog.append(self.pi())
            elif self.startswith("<!DOCTYPE"):
                if doc.doctype is not None:
                    self.fail("a second document type declaration (§2.8 [22])")
                self.doctypedecl(doc)
            else:
                break
        doc.prolog = prolog
        if not self.startswith("<") or self.startswith("</") or self.startswith("<!"):
            self.fail("expected the root element (§2.1 [1] document)")
        doc.root = self.element()
        _join_runs(doc.root)
        epilog = []
        while True:
            self.S(False)
            if self.i >= len(self.s):
                break
            if self.startswith("<!--"):
                epilog.append(self.comment())
            elif self.startswith("<?"):
                epilog.append(self.pi())
            else:
                self.fail("content after the root element (§2.1 [1] document, [27] Misc)")
        doc.epilog = epilog
        doc.notations = dict(self.notations)
        if self.p.namespaces:
            for item in prolog + epilog:
                if isinstance(item, PI) and ":" in item.target:
                    raise XmlError(
                        "ns", f"the PI target {item.target!r} holds a colon (Namespaces §7)"
                    )
            _Namespaces(self).element(doc.root)
        return doc

    def xmldecl(self, doc: Document):
        self.i = 5
        self.S(True, "white space before version")
        if not self.startswith("version"):
            self.fail("the XML declaration begins with its version (§2.8 [24] VersionInfo)")
        self.i += 7
        self.eq()
        v = self.quoted("version")
        if not re.fullmatch(r"1\.[0-9]+", v):
            self.fail(f"version {v!r} is no VersionNum (§2.8 [26])")
        if v != "1.0":
            self.profile(f"XML version {v}", "version")
        doc.version = v
        had_space = self.S(False)
        if self.startswith("encoding"):
            if not had_space:
                self.fail("white space before encoding (§4.3.3 [80])")
            self.i += 8
            self.eq()
            enc = self.quoted("encoding name")
            if not _ENCNAME.fullmatch(enc):
                self.fail(f"{enc!r} is no EncName (§4.3.3 [81])")
            doc.encoding = enc
            had_space = self.S(False)
        if self.startswith("standalone"):
            if not had_space:
                self.fail("white space before standalone (§2.9 [32])")
            self.i += 10
            self.eq()
            sd = self.quoted("standalone value")
            if sd not in ("yes", "no"):
                self.fail(f"standalone {sd!r} is neither 'yes' nor 'no' (§2.9 [32])")
            doc.standalone = self.standalone = sd == "yes"
            self.S(False)
        self.expect("?>", "the end of the XML declaration")

    def eq(self):
        self.S(False)
        self.expect("=", "Eq (§2.3 [25])")
        self.S(False)

    def comment(self) -> Comment:
        start = self.i
        self.i += 4
        end = self.s.find("--", self.i)
        if end < 0:
            self.fail("an unterminated comment (§2.5 [15])", start)
        if not self.s.startswith("-->", end):
            self.fail("'--' inside a comment (§2.5 [15])", end)
        data = self.s[self.i : end]
        self.i = end + 3
        self.count()
        return Comment(data)

    def pi(self) -> PI:
        start = self.i
        self.i += 2
        target = self.name("a processing instruction's target")
        if target.lower() == "xml":
            self.fail(
                "a processing instruction named xml (§2.6 [17] PITarget; the XML declaration is first)",
                start,
            )
        if self.startswith("?>"):
            self.i += 2
            self.count()
            return PI(target, "")
        self.S(True, "white space after the target")
        end = self.s.find("?>", self.i)
        if end < 0:
            self.fail("an unterminated processing instruction (§2.6 [16])", start)
        data = self.s[self.i : end]
        self.i = end + 2
        self.count()
        return PI(target, data)

    # the document type declaration (§2.8)
    def doctypedecl(self, doc: Document):
        self.i += 9
        self.S(True, "white space after <!DOCTYPE")
        doc.doctype = self.name("the document type's name")
        self.has_dtd = True
        had = self.S(False)
        if self.startswith("SYSTEM") or self.startswith("PUBLIC"):
            if not had:
                self.fail("white space before the external ID (§2.8 [28])")
            self.external_id(public_only=False)
            self.external_subset = True
            had = self.S(False)
        if self.startswith("["):
            self.i += 1
            self.internal_subset()
            self.expect("]", "the end of the internal subset")
            self.S(False)
        self.expect(
            ">", "the end of the document type declaration"
        )  # an external subset: not read (§5.1)

    def external_id(self, public_only: bool) -> tuple:
        if self.startswith("SYSTEM"):
            self.i += 6
            self.S(True, "white space after SYSTEM")
            return None, self.quoted("system literal")
        self.expect("PUBLIC", "an external ID")
        self.S(True, "white space after PUBLIC")
        pub = self.quoted("public ID literal")
        if not _PUBID.fullmatch(pub):
            self.fail("a public ID with a character outside PubidChar (§2.3 [13])")
        save = self.i
        had = self.S(False)
        if self.s[self.i : self.i + 1] in ("'", '"') and had:
            return pub, self.quoted("system literal")
        if not public_only:
            self.fail("PUBLIC needs a system literal here (§4.2.2 [75] ExternalID)")
        self.i = save
        return pub, None

    def internal_subset(self):
        while True:
            self.S(False)
            if self.startswith("]") or self.i >= len(self.s):
                return
            if self.startswith("%"):
                start = self.i
                self.i += 1
                name = self.name("a parameter entity's name")
                self.expect(";", "the end of a parameter entity reference")
                self.pe_refs = True
                if name not in self.parameter:
                    self.profile(
                        f"%{name}; refers to an undeclared parameter entity", "undeclared", start
                    )
                self.profile(f"%{name}; expands a parameter entity", "parameter-entity", start)
            elif self.startswith("<!--"):
                self.comment()
            elif self.startswith("<?"):
                self.pi()
            elif self.startswith("<!ELEMENT"):
                self.elementdecl()
            elif self.startswith("<!ATTLIST"):
                self.attlistdecl()
            elif self.startswith("<!ENTITY"):
                self.entitydecl()
            elif self.startswith("<!NOTATION"):
                self.notationdecl()
            else:
                self.fail("expected a markup declaration (§2.8 [29] markupdecl)")

    def pe_in_decl(self):
        if self.startswith("%"):
            self.fail(
                "a parameter entity reference inside a markup declaration of the internal subset (§2.8 WFC: PEs in Internal Subset)"
            )

    def elementdecl(self):
        self.i += 9
        self.S(True, "white space after <!ELEMENT")
        self.pe_in_decl()
        self.name("the element type's name")
        self.S(True, "white space before the content specification")
        self.pe_in_decl()
        if self.startswith("EMPTY"):
            self.i += 5
        elif self.startswith("ANY"):
            self.i += 3
        elif self.startswith("("):
            self.contentspec()
        else:
            self.fail("expected EMPTY, ANY or a content model (§3.2 [46] contentspec)")
        self.S(False)
        self.expect(">", "the end of the element declaration")

    def contentspec(self):
        save = self.i
        self.i += 1
        self.S(False)
        if self.startswith("#PCDATA"):
            self.i += 7
            self.S(False)
            if self.startswith(")"):
                self.i += 1
                if self.startswith("*"):
                    self.i += 1
                return
            names = 0
            while True:
                self.S(False)
                if self.startswith(")*"):
                    self.i += 2
                    if names == 0:
                        self.fail("a mixed model of #PCDATA alone ends in ')' (§3.2.2 [51])")
                    return
                self.expect("|", "'|' in a mixed content model (§3.2.2 [51] Mixed)")
                self.S(False)
                self.pe_in_decl()
                self.name("an element type in a mixed model")
                names += 1
        self.i = save
        self.cp_group()
        if self.s[self.i : self.i + 1] in ("?", "*", "+"):
            self.i += 1

    def cp_group(self):
        """children (§3.2.1 [47]-[50]): an explicit stack of groups, no recursion."""
        stack = []
        self.expect("(", "a content particle group")
        stack.append(None)  # the separator this group uses, once known
        expect_cp = True
        while True:
            self.S(False)
            self.pe_in_decl()
            if expect_cp:
                if self.startswith("("):
                    self.i += 1
                    if len(stack) > self.p.max_depth:
                        self.fail(f"a content model nested past {self.p.max_depth}", kind="limit")
                    stack.append(None)
                    continue
                if self.startswith("#PCDATA"):
                    self.fail("#PCDATA inside an element content model (§3.2.1)")
                self.name("an element type in a content model")
                if self.s[self.i : self.i + 1] in ("?", "*", "+"):
                    self.i += 1
                expect_cp = False
                continue
            c = self.s[self.i : self.i + 1]
            if c == ")":
                self.i += 1
                stack.pop()
                if not stack:
                    return
                if self.s[self.i : self.i + 1] in ("?", "*", "+"):
                    self.i += 1
                continue
            if c in ("|", ","):
                if stack[-1] is None:
                    stack[-1] = c
                elif stack[-1] != c:
                    self.fail("'|' and ',' mixed in one group (§3.2.1 [49], [50])")
                self.i += 1
                expect_cp = True
                continue
            self.fail("expected ')', '|' or ',' in a content model (§3.2.1)")

    def attlistdecl(self):
        self.i += 9
        self.S(True, "white space after <!ATTLIST")
        self.pe_in_decl()
        el = self.name("the element type of an attribute list")
        defs = self.attlists.setdefault(el, {})
        while True:
            had = self.S(False)
            self.pe_in_decl()
            if self.startswith(">"):
                self.i += 1
                return
            if not had:
                self.fail("white space before an attribute definition (§3.3 [53] AttDef)")
            an = self.name("an attribute's name")
            self.S(True, "white space before the attribute type")
            self.pe_in_decl()
            t = None
            for kw in (
                "CDATA",
                "IDREFS",
                "IDREF",
                "ID",
                "ENTITIES",
                "ENTITY",
                "NMTOKENS",
                "NMTOKEN",
                "NOTATION",
            ):
                after = self.s[self.i + len(kw) : self.i + len(kw) + 1]
                if self.startswith(kw) and not re.fullmatch(f"[{_NC}]", after):
                    t = kw
                    self.i += len(kw)
                    break
            if t == "NOTATION":
                self.S(True, "white space after NOTATION")
                self.enumeration(names=True)
            elif t is None:
                if not self.startswith("("):
                    self.fail("expected an attribute type (§3.3.1 [54] AttType)")
                self.enumeration(names=False)
                t = "ENUM"
            self.S(True, "white space before the default declaration")
            self.pe_in_decl()
            if self.startswith("#REQUIRED"):
                self.i += 9
                d, v = "#REQUIRED", None
            elif self.startswith("#IMPLIED"):
                self.i += 8
                d, v = "#IMPLIED", None
            else:
                d = "VALUE"
                if self.startswith("#FIXED"):
                    self.i += 6
                    self.S(True, "white space after #FIXED")
                    d = "#FIXED"
                v = self.attvalue(t)
            if an not in defs:
                defs[an] = _AttDef(an, t, d, v)

    def enumeration(self, names: bool):
        self.expect("(", "an enumeration")
        while True:
            self.S(False)
            self.pe_in_decl()
            m = (_NAME if names else _NMTOKEN).match(self.s, self.i)
            if not m:
                self.fail("expected a Name or Nmtoken in an enumeration (§3.3.1 [58], [59])")
            self.i = m.end()
            self.S(False)
            if self.startswith(")"):
                self.i += 1
                return
            self.expect("|", "'|' between enumerated values")

    def entitydecl(self):
        start = self.i
        self.i += 8
        self.S(True, "white space after <!ENTITY")
        pe = False
        if self.startswith("%"):
            self.i += 1
            self.S(True, "white space after '%' (§4.2 [72] PEDecl)")
            pe = True
        name = self.name("an entity's name")
        self.S(True, "white space before the entity's definition")
        self.pe_in_decl()
        external = False
        if self.startswith("SYSTEM") or self.startswith("PUBLIC"):
            self.external_id(public_only=False)
            external = True
            had = self.S(False)
            if self.startswith("NDATA"):
                if pe:
                    self.fail("NDATA on a parameter entity (§4.2 [74] PEDef)")
                if not had:
                    self.fail("white space before NDATA (§4.2.2 [76])")
                self.i += 5
                self.S(True, "white space after NDATA")
                self.name("a notation name")
        else:
            self.entity_value()
        self.S(False)
        self.expect(">", "the end of the entity declaration")
        table = self.parameter if pe else self.general
        if name in _PREDEFINED and not pe:
            return  # predefined: its redeclaration changes nothing this profile expands
        if name not in table:
            table[name] = external
        if self.p.namespaces and ":" in name:
            self.fail(f"the entity name {name!r} holds a colon (Namespaces §7)", start, "ns")

    def entity_value(self):
        q = self.s[self.i : self.i + 1]
        if q not in ("'", '"'):
            self.fail("expected an entity value or an external ID (§4.2 [73] EntityDef)")
        self.i += 1
        while True:
            if self.i >= len(self.s):
                self.fail("an unterminated entity value (§2.3 [9])")
            c = self.s[self.i]
            if c == q:
                self.i += 1
                return
            if c == "%":
                self.fail(
                    "a parameter entity reference in an entity value of the internal subset (§2.8 WFC: PEs in Internal Subset)"
                )
            if c == "&":
                self.reference(in_value=True)
                continue
            self.i += 1

    def notationdecl(self):
        start = self.i
        self.i += 10
        self.S(True, "white space after <!NOTATION")
        name = self.name("a notation's name")
        self.S(True, "white space before the notation's identifier")
        pub, sysid = self.external_id(public_only=True)
        self.S(False)
        self.expect(">", "the end of the notation declaration")
        if self.p.namespaces and ":" in name:
            self.fail(f"the notation name {name!r} holds a colon (Namespaces §7)", start, "ns")
        self.notations.setdefault(name, Notation(name, pub, sysid))

    # references (§4.1)
    def reference(self, in_value: bool = False) -> str | None:
        """The character a reference stands for, or the predefined entity's; None in an entity
        value, where references are only checked. Every other entity is refused here."""
        start = self.i
        if self.startswith("&#x"):
            m = re.compile("[0-9a-fA-F]+;").match(self.s, self.i + 3)
            if not m:
                self.fail("a malformed hexadecimal character reference (§4.1 [66])")
            self.i = m.end()
            return self.char_ref(m.group()[:-1], 16, start)
        if self.startswith("&#"):
            m = re.compile("[0-9]+;").match(self.s, self.i + 2)
            if not m:
                self.fail("a malformed character reference (§4.1 [66])")
            self.i = m.end()
            return self.char_ref(m.group()[:-1], 10, start)
        self.i += 1
        name = self.name("an entity reference's name")
        if not self.startswith(";"):
            self.fail("an entity reference ends in ';' (§4.1 [68])")
        self.i += 1
        if in_value:
            return None
        if name in _PREDEFINED:
            return _PREDEFINED[name]
        self.entity_declared(name, start)
        if self.general.get(name):
            self.profile(f"&{name}; refers to an external entity", "external-entity", start)
        self.profile(
            f"&{name}; expands a declared entity: only the five predefined entities are",
            "entity",
            start,
        )

    def entity_declared(self, name: str, at: int):
        """§4.1 WFC: Entity Declared, when it applies: no DTD, or only an internal subset with no
        parameter entity reference, or standalone='yes'."""
        if name in self.general:
            return
        applies = (
            not self.has_dtd
            or (not self.external_subset and not self.pe_refs)
            or self.standalone is True
        )
        if applies:
            self.fail(f"&{name}; refers to an undeclared entity (§4.1 WFC: Entity Declared)", at)
        self.profile(
            f"&{name}; is declared nowhere this processor reads (the external subset is not read)",
            "undeclared",
            at,
        )

    def char_ref(self, digits: str, base: int, at: int) -> str:
        """Any number of zeros may come first; eight digits after them are past every character."""
        digits = digits.lstrip("0")
        n = int(digits or "0", base) if len(digits) < 8 else 0x110000
        if n > 0x10FFFF or not _is_char(chr(n)):
            shown = self.s[at : self.i]
            self.fail(f"{shown:.80} is no XML character (§4.1 WFC: Legal Character)", at)
        return chr(n)

    def attvalue(self, decl_type: str | None) -> str:
        q = self.s[self.i : self.i + 1]
        if q not in ("'", '"'):
            self.fail("expected a quoted attribute value (§2.3 [10] AttValue)")
        self.i += 1
        out = []
        while True:
            if self.i >= len(self.s):
                self.fail("an unterminated attribute value (§2.3 [10])")
            c = self.s[self.i]
            if c == q:
                self.i += 1
                break
            if c == "<":
                self.fail("'<' in an attribute value (§3.1 WFC: No < in Attribute Values)")
            if c == "&":
                out.append(self.reference())
                continue
            out.append(" " if c in "\t\n" else c)
            self.i += 1
        v = "".join(out)
        if decl_type not in (None, "CDATA"):
            v = " ".join(v.split(" ")).strip(" ")
            v = re.sub(" +", " ", v)
        return v

    # elements (§3)
    def element(self) -> Element:
        stack: list = []
        root = None
        while True:
            # a start tag (or an empty-element tag)
            start = self.i
            self.i += 1
            name = self.name("an element's name")
            el = Element(name)
            self.count()
            seen = set()
            while True:
                had = self.S(False)
                if self.startswith("/>") or self.startswith(">"):
                    break
                if not had:
                    self.fail("white space between attributes (§3.1 [40] STag)")
                an = self.name("an attribute's name")
                if an in seen:
                    self.fail(f"attribute {an} given twice (§3.1 WFC: Unique Att Spec)")
                seen.add(an)
                if len(seen) > self.p.max_attributes:
                    self.fail(f"more than {self.p.max_attributes} attributes", kind="limit")
                self.eq()
                d = self.attlists.get(name, {}).get(an)
                el.attributes.append((an, self.attvalue(d.type if d else None)))
            for an, d in self.attlists.get(name, {}).items():
                if an not in seen and d.default in ("VALUE", "#FIXED"):
                    el.attributes.append((an, d.value))
            if stack:
                stack[-1].children.append(el)
            else:
                root = el
            if self.startswith("/>"):
                self.i += 2
                if not stack:
                    return root
            else:
                self.i += 1
                stack.append(el)
                if len(stack) > self.p.max_depth:
                    self.fail(f"elements nested past {self.p.max_depth}", start, "limit")
            # content (§3.1 [43]) up to the next start tag, or the end of the root
            while stack:
                m = _CHARDATA.match(self.s, self.i)
                if m.end() > self.i:
                    chunk = m.group()
                    k = chunk.find("]]>")
                    if k >= 0:
                        self.fail("']]>' in character data (§2.4 [14] CharData)", self.i + k)
                    self.text(stack[-1], chunk)
                    self.i = m.end()
                if self.i >= len(self.s):
                    self.fail(f"element {stack[-1].name} is not closed (§3 [39])")
                if self.startswith("</"):
                    self.i += 2
                    en = self.name("an end tag's name")
                    if en != stack[-1].name:
                        self.fail(
                            f"end tag {en} closes {stack[-1].name} (§3 WFC: Element Type Match)"
                        )
                    self.S(False)
                    self.expect(">", "the end of an end tag")
                    stack.pop()
                    if not stack:
                        return root
                elif self.startswith("<!--"):
                    stack[-1].children.append(self.comment())
                elif self.startswith("<![CDATA["):
                    end = self.s.find("]]>", self.i + 9)
                    if end < 0:
                        self.fail("an unterminated CDATA section (§2.7 [18])")
                    self.text(stack[-1], self.s[self.i + 9 : end])
                    self.i = end + 3
                elif self.startswith("<?"):
                    stack[-1].children.append(self.pi())
                elif self.startswith("<!"):
                    self.fail(
                        "'<!' in content: a comment or a CDATA section, not a declaration (§3.1 [43])"
                    )
                elif self.startswith("&"):
                    self.text(stack[-1], self.reference())
                else:
                    break  # a start tag

    def text(self, el: Element, data: str):
        """Adjacent character data, CDATA sections and references are one text node: collected as
        parts and joined once (`_join_runs`), never by repeated concatenation."""
        last = el.children[-1] if el.children else None
        if isinstance(last, _Run):
            last.parts.append(data)
        elif data:
            self.count()
            el.children.append(_Run([data]))


@dataclass
class _Run:
    parts: list


def _join_runs(root: Element) -> None:
    work = [root]
    while work:
        el = work.pop()
        for k, c in enumerate(el.children):
            if isinstance(c, _Run):
                el.children[k] = Text("".join(c.parts))
            elif isinstance(c, Element):
                work.append(c)


class _Namespaces:
    """Namespaces in XML 1.0 (Third Edition) over a read tree: an explicit stack, no recursion."""

    def __init__(self, r: _Reader):
        self.r = r

    def fail(self, msg: str):
        raise XmlError("ns", msg)

    def qname(self, n: str, what: str) -> tuple:
        if n.count(":") > 1 or n.startswith(":") or n.endswith(":"):
            self.fail(f"the {what} {n!r} is no QName (Namespaces §4 [7])")
        prefix, _, local = n.rpartition(":")
        if prefix and not _NCNAME.fullmatch(prefix) or not _NCNAME.fullmatch(local):
            self.fail(f"the {what} {n!r} is no QName (Namespaces §4 [7])")
        return prefix, local

    def element(self, root: Element):
        work = [(root, {"xml": XML_NS})]
        while work:
            el, scope = work.pop()
            scope = dict(scope)
            for an, v in el.attributes:
                if an == "xmlns" or an.startswith("xmlns:"):
                    prefix = an[6:] if an != "xmlns" else ""
                    if an != "xmlns":
                        self.qname(an, "attribute name")
                    if prefix == "xmlns":
                        self.fail("the prefix xmlns is never declared (Namespaces §3)")
                    if prefix == "xml" and v != XML_NS:
                        self.fail(
                            "the prefix xml is bound only to its own namespace (Namespaces §3)"
                        )
                    if prefix != "xml" and v == XML_NS:
                        self.fail(
                            "the XML namespace is bound only to the prefix xml (Namespaces §3)"
                        )
                    if v == XMLNS_NS:
                        self.fail("the xmlns namespace is bound to no prefix (Namespaces §3)")
                    if prefix and v == "":
                        self.fail(
                            f"the prefix {prefix} undeclared with an empty value (Namespaces 1.0 §3)"
                        )
                    scope[prefix] = v
            prefix, local = self.qname(el.name, "element name")
            if prefix and prefix not in scope:
                self.fail(f"the prefix {prefix} is not declared (Namespaces §5)")
            el.namespace = scope[prefix] if prefix else (scope.get("") or None)
            el.local = local
            seen = set()
            for an, _ in el.attributes:
                if an == "xmlns" or an.startswith("xmlns:"):
                    continue
                p, loc = self.qname(an, "attribute name")
                if p and p not in scope:
                    self.fail(f"the prefix {p} is not declared (Namespaces §5)")
                key = (scope[p] if p else None, loc)
                if key in seen:
                    self.fail(
                        f"two attributes with one expanded name {{{key[0]}}}{loc} (Namespaces §6.3)"
                    )
                seen.add(key)
            for c in el.children:
                if isinstance(c, Element):
                    work.append((c, scope))
                elif isinstance(c, PI) and ":" in c.target:
                    self.fail(f"the PI target {c.target!r} holds a colon (Namespaces §7)")


# --- writing and the canonical form -----------------------------------------------------------


def _check_name(n: str, what: str):
    if not isinstance(n, str) or not is_name(n):
        raise XmlError("not-wf", f"{value_shown(n)} is no XML Name for {what}")


def _check_chars(t: str, what: str):
    if not isinstance(t, str):
        raise XmlError("not-wf", f"{what} is characters, not {value_shown(t)}")
    bad = _NOT_CHAR.search(t)
    if bad:
        raise XmlError("not-wf", f"U+{ord(bad.group()):04X} in {what} is no XML character")


def _esc_text(t: str) -> str:
    return (
        t.replace("&", "&amp;").replace("<", "&lt;").replace("]]>", "]]&gt;").replace("\r", "&#13;")
    )


def _esc_attr(t: str) -> str:
    return (
        t.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace('"', "&quot;")
        .replace("\t", "&#9;")
        .replace("\n", "&#10;")
        .replace("\r", "&#13;")
    )


def _parts(doc: Document):
    """Each part of a document in its order, held to what XML has a form for, with True, and each
    element again where it ends, with False."""
    yield from ((item, True) for item in _outside(doc.prolog))
    if not isinstance(doc.root, Element):
        raise XmlError("not-wf", f"a document's root is an element, not {value_shown(doc.root)}")
    work, within = [(doc.root, True)], set()
    while work:
        node, begins = work.pop()
        if not begins:
            within.remove(id(node))
        else:
            _hold(node)
            if isinstance(node, Element):
                if id(node) in within:
                    raise XmlError("not-wf", f"the element {node.name:.80} is within itself")
                within.add(id(node))
                work.append((node, False))
                work.extend((child, True) for child in reversed(node.children))
        yield node, begins
    yield from ((item, True) for item in _outside(doc.epilog))


def _outside(items):
    if not isinstance(items, (list, tuple)):
        raise XmlError("not-wf", f"a list goes before and after the root, not {value_shown(items)}")
    for item in items:
        if not isinstance(item, (Comment, PI)):
            raise XmlError("not-wf", f"no XML form for {value_shown(item)} outside the root")
        _hold(item)
        yield item


def _hold(node):
    if isinstance(node, Text):
        _check_chars(node.data, "text")
    elif isinstance(node, Comment):
        _check_chars(node.data, "a comment")
        if "--" in node.data or node.data.endswith("-"):
            raise XmlError("not-wf", "a comment holding '--' or ending in '-' has no XML form")
    elif isinstance(node, PI):
        _check_name(node.target, "a processing instruction")
        _check_chars(node.data, "a processing instruction")
        if node.target.lower() == "xml" or "?>" in node.data:
            raise XmlError(
                "not-wf", "a processing instruction named xml or holding '?>' has no XML form"
            )
    elif isinstance(node, Element):
        _check_name(node.name, "an element")
        for held in (node.attributes, node.children):
            if not isinstance(held, (list, tuple)):
                raise XmlError("not-wf", f"an element holds two lists, not {value_shown(held)}")
        names = set()
        for given in node.attributes:
            if not isinstance(given, (list, tuple)) or len(given) != 2:
                raise XmlError(
                    "not-wf", f"an attribute is a name and a value, not {value_shown(given)}"
                )
            n, v = given
            _check_name(n, "an attribute")
            _check_chars(v, "an attribute value")
            if n in names:
                raise XmlError("not-wf", f"attribute {n} twice has no XML form")
            names.add(n)
    else:
        raise XmlError("not-wf", f"no XML form for {value_shown(node)}")


def write(doc: Document) -> bytes:
    out = ['<?xml version="1.0" encoding="UTF-8"?>\n']
    for node, begins in _parts(doc):
        if isinstance(node, Text):
            out.append(_esc_text(node.data))
        elif isinstance(node, Comment):
            out.append(f"<!--{node.data}-->")
        elif isinstance(node, PI):
            out.append(f"<?{node.target} {node.data}?>" if node.data else f"<?{node.target}?>")
        elif begins:
            tag = "".join(f' {n}="{_esc_attr(v)}"' for n, v in node.attributes)
            out.append(f"<{node.name}{tag}>" if node.children else f"<{node.name}{tag}/>")
        elif node.children:
            out.append(f"</{node.name}>")
    return "".join(out).encode("utf-8")


def canonical(doc: Document) -> str:
    """James Clark's canonical XML (the W3C suite's output form): elements and their sorted
    attributes, character data and processing instructions; no comments; the second form's
    notation declarations, sorted, when the document declares any."""
    out = []
    if doc.notations:
        out.append(f"<!DOCTYPE {doc.doctype} [\n")
        for name in sorted(doc.notations):
            n = doc.notations[name]
            if n.public is not None and n.system is not None:
                out.append(f"<!NOTATION {name} PUBLIC '{n.public}' '{n.system}'>\n")
            elif n.public is not None:
                out.append(f"<!NOTATION {name} PUBLIC '{n.public}'>\n")
            else:
                out.append(f"<!NOTATION {name} SYSTEM '{n.system}'>\n")
        out.append("]>\n")
    for node, begins in _parts(doc):
        if isinstance(node, Text):
            out.append(_canon(node.data))
        elif isinstance(node, PI):
            out.append(f"<?{node.target} {node.data}?>")
        elif isinstance(node, Element) and begins:
            attrs = "".join(f' {n}="{_canon(v)}"' for n, v in sorted(node.attributes))
            out.append(f"<{node.name}{attrs}>")
        elif isinstance(node, Element):
            out.append(f"</{node.name}>")
    return "".join(out)


def _canon(t: str) -> str:
    return (
        t.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("\t", "&#9;")
        .replace("\n", "&#10;")
        .replace("\r", "&#13;")
    )


__all__ = [
    "Comment",
    "DEFAULT",
    "Document",
    "Element",
    "Notation",
    "PI",
    "Profile",
    "Text",
    "XmlError",
    "canonical",
    "is_name",
    "read",
    "read_text",
    "write",
]

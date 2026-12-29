"""IF-24: DNS messages (RFC 1035 §4), read and written, with name compression, bounded.

Names are sequences of labels, each 1 to 63 octets, 255 octets in all on the wire (RFC 1035
§2.3.4); compared ASCII case-insensitively and nothing else (RFC 4343: names are ASCII-first,
§2 of the interface roadmap). A label's octets are kept as they are; the text form escapes what
is not printable as RFC 1035 §5.1's ``\\DDD``.

**Compression** (§4.1.4) is read with two rules that make every read terminate: a pointer must
point strictly before where the run of labels it ends began (so pointers only move backwards,
and a loop is refused as one), and a name's octets past 255 are refused, however they are
reached. The extended label types (RFC 6891 deprecated them) are refused. Names inside RDATA are
expanded for the types RFC 1035 defines that carry one (NS, CNAME, PTR, MX, SOA, and the
obsolete MB, MD, MF, MG, MINFO, MR) and SRV (RFC 2782 forbids compression there; senders use it
anyway, and readers expand it); written, only RFC 1035's are compressed (RFC 3597 §4).

The structural refusals are `DnsError` with one of `CODES`. A writer is held to the same: a message
that the reader would refuse, or that holds a value of another kind, is refused and not written.
"""

from __future__ import annotations

import dataclasses

from bcir.refusals import Refusal, held, value_shown

CODES = {
    "truncated": "the message ends inside a field",
    "malformed": "a field outside its form (a count, an RDATA length, an OPT record)",
    "label-type": "an extended label type (0x40 or 0x80)",
    "label-too-long": "a label longer than 63 octets",
    "name-too-long": "a name longer than 255 octets",
    "pointer": "a compression pointer that does not point strictly backwards (a loop)",
    "trailing": "octets after the last record",
}

MAX_NAME = 255
MAX_LABEL = 63
MAX_POINTERS = 127  # a 255-octet name has at most 127 labels; more jumps than that is a loop

# types
A, NS, MD, MF, CNAME, SOA, MB, MG, MR, NULL, WKS, PTR, HINFO, MINFO, MX, TXT = range(1, 17)
AAAA, SRV, OPT = 28, 33, 41
#: types whose RDATA holds names, and the layout: ('n' name, '2'/'4' integers, '*' the rest)
LAYOUT = {
    NS: "n",
    MD: "n",
    MF: "n",
    CNAME: "n",
    MB: "n",
    MG: "n",
    MR: "n",
    PTR: "n",
    MINFO: "nn",
    MX: "2n",
    SOA: "nn44444",
    SRV: "222n",
}
#: RFC 3597 §4: only these are compressed when written
COMPRESSIBLE = {NS, MD, MF, CNAME, SOA, MB, MG, MR, PTR, MINFO, MX}


class DnsError(Refusal):
    def __init__(self, code: str, detail: str = "") -> None:
        if code not in CODES:
            raise ValueError(f"unknown DNS refusal {code!r}")
        super().__init__(f"{code}: {detail}")
        self.code, self.detail = code, held(detail)


@dataclasses.dataclass(frozen=True)
class Name:
    labels: tuple[bytes, ...]

    def key(self) -> tuple[bytes, ...]:
        """RFC 4343: equal names differ at most in the case of their ASCII letters."""
        return tuple(label.lower() for label in self.labels)

    def __eq__(self, other) -> bool:
        return isinstance(other, Name) and self.key() == other.key()

    def __hash__(self) -> int:
        return hash(self.key())

    def wire(self) -> bytes:
        return b"".join(bytes([len(label)]) + label for label in self.labels) + b"\x00"

    def text(self) -> str:
        """RFC 1035 §5.1's presentation form, ending in the root's dot."""
        out = []
        for label in self.labels:
            part = ""
            for octet in label:
                ch = chr(octet)
                if ch in '.\\"();@$ ':
                    part += "\\" + ch
                elif 0x21 <= octet <= 0x7E:
                    part += ch
                else:
                    part += f"\\{octet:03d}"
            out.append(part)
        return ".".join(out) + "."


def name(text: str) -> Name:
    """A name from ASCII text (no escapes): 'www.example.com.' or 'www.example.com'."""
    if not text.isascii():
        raise DnsError("malformed", f"a name in ASCII is expected, not {text!a}")
    text = text.rstrip(".")
    labels = tuple(t.encode("ascii") for t in text.split(".")) if text else ()
    out = Name(labels)
    _check(out)
    return out


def _check(n: Name) -> None:
    if not isinstance(n, Name) or not isinstance(n.labels, (tuple, list)):
        raise DnsError("malformed", f"a name is a `Name` of labels, not {value_shown(n)}")
    for label in n.labels:
        if not isinstance(label, (bytes, bytearray)):
            raise DnsError("malformed", f"a label is octets, not {value_shown(label)}")
        if not label:
            raise DnsError("malformed", "an empty label inside a name")
        if len(label) > MAX_LABEL:
            raise DnsError("label-too-long", f"a label of {len(label)} octets")
    if len(n.wire()) > MAX_NAME:
        raise DnsError("name-too-long", f"a name of {len(n.wire())} octets")


@dataclasses.dataclass
class Question:
    name: Name
    rtype: int
    rclass: int


@dataclasses.dataclass
class Record:
    name: Name
    rtype: int
    rclass: int
    ttl: int
    #: the RDATA with every name expanded (the octets as written uncompressed)
    rdata: bytes
    #: the RDATA's fields for the types in LAYOUT, A, AAAA and TXT; None for any other
    fields: tuple | None = None


@dataclasses.dataclass
class Message:
    ident: int
    flags: int
    questions: list
    answers: list
    authority: list
    additional: list

    @property
    def response(self) -> bool:
        return bool(self.flags & 0x8000)

    @property
    def opcode(self) -> int:
        return (self.flags >> 11) & 15

    @property
    def rcode(self) -> int:
        return self.flags & 15


# --- reading ----------------------------------------------------------------------------------


def read_name(message: bytes, at: int) -> tuple[Name, int]:
    """The name at `at`, and where the octets after it start."""
    labels: list[bytes] = []
    size = 1  # the root's zero
    end = None
    run_start = at
    jumps = 0
    while True:
        if at >= len(message):
            raise DnsError("truncated", "a name runs past the message")
        length = message[at]
        kind = length & 0xC0
        if kind == 0xC0:
            if at + 1 >= len(message):
                raise DnsError("truncated", "a compression pointer runs past the message")
            target = ((length & 0x3F) << 8) | message[at + 1]
            if target >= run_start or jumps >= MAX_POINTERS:
                raise DnsError(
                    "pointer", f"a pointer to {target} from a run that began at {run_start}"
                )
            if end is None:
                end = at + 2
            jumps += 1
            at = run_start = target
            continue
        if kind:
            raise DnsError("label-type", f"label type {kind:#04x}")
        if length == 0:
            return Name(tuple(labels)), (end if end is not None else at + 1)
        size += 1 + length  # a label cut short by the message's end is refused on the next read
        if size > MAX_NAME:
            raise DnsError("name-too-long", f"a name past {MAX_NAME} octets")
        labels.append(message[at + 1 : at + 1 + length])
        at += 1 + length


def _u(message: bytes, at: int, size: int) -> int:
    if at + size > len(message):
        raise DnsError("truncated", "a field runs past the message")
    return int.from_bytes(message[at : at + size], "big")


def _rdata(message: bytes, at: int, rtype: int, length: int) -> tuple[bytes, tuple | None]:
    end = at + length
    if end > len(message):
        raise DnsError("truncated", "RDATA runs past the message")
    raw = message[at:end]
    if rtype == A:
        if length != 4:
            raise DnsError("malformed", f"an A record of {length} octets")
        return raw, (raw,)
    if rtype == AAAA:
        if length != 16:
            raise DnsError("malformed", f"an AAAA record of {length} octets")
        return raw, (raw,)
    if rtype == TXT:
        strings, i = [], 0
        while i < length:
            n = raw[i]
            if i + 1 + n > length:
                raise DnsError("malformed", "a TXT string runs past its RDATA")
            strings.append(raw[i + 1 : i + 1 + n])
            i += 1 + n
        if not strings:
            raise DnsError("malformed", "a TXT record with no string")
        return raw, tuple(strings)
    layout = LAYOUT.get(rtype)
    if layout is None:
        return raw, None
    fields, out, i = [], b"", at
    for part in layout:
        if part == "n":
            n, i = read_name(message, i)  # one past its RDATA is refused below, at i != end
            fields.append(n)
            out += n.wire()
        else:
            size = int(part)
            if i + size > end:
                raise DnsError("malformed", "an RDATA field runs past its RDATA")
            fields.append(_u(message, i, size))
            out += message[i : i + size]
            i += size
    if i != end:
        raise DnsError("malformed", f"{end - i} octets after a type {rtype} record's fields")
    return out, tuple(fields)


def read(message: bytes) -> Message:
    ident, flags = _u(message, 0, 2), _u(message, 2, 2)
    counts = [_u(message, 4 + 2 * i, 2) for i in range(4)]
    # each question takes at least 5 octets and each record 11: a count past what fits is false
    if 12 + 5 * counts[0] + 11 * sum(counts[1:]) > len(message):
        raise DnsError("truncated", "the counts claim more than the message holds")
    at, questions = 12, []
    for _ in range(counts[0]):
        n, at = read_name(message, at)
        questions.append(Question(n, _u(message, at, 2), _u(message, at + 2, 2)))
        at += 4
    sections = []
    for count in counts[1:]:
        records = []
        for _ in range(count):
            n, at = read_name(message, at)
            rtype, rclass = _u(message, at, 2), _u(message, at + 2, 2)
            ttl, length = _u(message, at + 4, 4), _u(message, at + 8, 2)
            at += 10
            rdata, fields = _rdata(message, at, rtype, length)
            records.append(Record(n, rtype, rclass, ttl, rdata, fields))
            at += length
        sections.append(records)
    if at != len(message):
        raise DnsError("trailing", f"{len(message) - at} octets after the last record")
    _hold_opt(*sections)
    return Message(ident, flags, questions, *sections)


def _hold_opt(answers: list, authority: list, additional: list) -> None:
    opts = [r for r in additional if r.rtype == OPT]
    if len(opts) > 1 or any(r.name.labels for r in opts):
        raise DnsError("malformed", "an OPT record twice, or not at the root (RFC 6891 §6.1.1)")
    if any(r.rtype == OPT for section in (answers, authority) for r in section):
        raise DnsError("malformed", "an OPT record outside the additional section")


# --- writing ----------------------------------------------------------------------------------


def _number(given, size: int, what: str) -> bytes:
    if not isinstance(given, int) or isinstance(given, bool) or not 0 <= given < 1 << 8 * size:
        raise DnsError(
            "malformed", f"{what} is a number of {size} octets, not {value_shown(given)}"
        )
    return given.to_bytes(size, "big")


def _section(given, holds: type, what: str) -> list:
    if not isinstance(given, (list, tuple)) or not all(isinstance(x, holds) for x in given):
        raise DnsError(
            "malformed", f"{what} is a list of `{holds.__name__}`, not {value_shown(given)}"
        )
    if len(given) > 0xFFFF:
        raise DnsError("malformed", "a section of more than 65535 entries")
    return given


class _Writer:
    def __init__(self, compress: bool) -> None:
        self.out = bytearray()
        self.compress = compress
        self.offsets: dict[tuple, int] = {}

    def name(self, n: Name, compress: bool) -> None:
        _check(n)
        labels = n.labels
        for i in range(len(labels)):
            suffix = tuple(label.lower() for label in labels[i:])
            if compress and self.compress and suffix in self.offsets:
                self.out += (0xC000 | self.offsets[suffix]).to_bytes(2, "big")
                return
            if len(self.out) < 0x4000:
                self.offsets.setdefault(suffix, len(self.out))
            self.out += bytes([len(labels[i])]) + labels[i]
        self.out += b"\x00"

    def record(self, r: Record) -> None:
        self.name(r.name, True)
        self.out += _number(r.rtype, 2, "a type") + _number(r.rclass, 2, "a class")
        self.out += _number(r.ttl, 4, "a time to live")
        at = len(self.out)
        self.out += b"\x00\x00"
        layout, fields = LAYOUT.get(r.rtype), r.fields
        if layout is None or fields is None:
            if not isinstance(r.rdata, (bytes, bytearray)):
                raise DnsError("malformed", f"RDATA is octets, not {value_shown(r.rdata)}")
            rdata, fields = _rdata(bytes(r.rdata), 0, r.rtype, len(r.rdata))
        if layout is None:
            self.out += rdata
        elif not isinstance(fields, (tuple, list)) or len(fields) != len(layout):
            raise DnsError(
                "malformed",
                f"a type {r.rtype} record has {len(layout)} fields, not {value_shown(fields)}",
            )
        else:
            for part, value in zip(layout, fields, strict=True):
                if part == "n":
                    self.name(value, r.rtype in COMPRESSIBLE)
                else:
                    self.out += _number(value, int(part), "an RDATA field")
        size = len(self.out) - at - 2
        if size > 0xFFFF:
            raise DnsError("malformed", "RDATA past 65535 octets")
        self.out[at : at + 2] = size.to_bytes(2, "big")


def write(message: Message, *, compress: bool = True) -> bytes:
    w = _Writer(compress)
    w.out += _number(message.ident, 2, "an ID") + _number(message.flags, 2, "the flags")
    questions = _section(message.questions, Question, "the questions")
    sections = [
        _section(getattr(message, what), Record, f"the {what} section")
        for what in ("answers", "authority", "additional")
    ]
    for section in (questions, *sections):
        w.out += len(section).to_bytes(2, "big")
    for q in questions:
        w.name(q.name, True)
        w.out += _number(q.rtype, 2, "a type") + _number(q.rclass, 2, "a class")
    for section in sections:
        for r in section:
            w.record(r)
    _hold_opt(*sections)
    return bytes(w.out)


def read_tcp(stream: bytes) -> tuple[list[Message], bytes]:
    """RFC 1035 §4.2.2's framing (a two-octet length before each message): the whole messages in
    `stream`, and the octets of an incomplete one after them."""
    out, at = [], 0
    while at + 2 <= len(stream):
        size = int.from_bytes(stream[at : at + 2], "big")
        if at + 2 + size > len(stream):
            break
        out.append(read(stream[at + 2 : at + 2 + size]))
        at += 2 + size
    return out, stream[at:]

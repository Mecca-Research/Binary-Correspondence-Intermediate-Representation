"""IF-24: packet codecs, sans I/O: Ethernet, IPv4, IPv6, UDP, TCP, ICMP and ICMPv6.

**Written** by the ECN modules in `bcir/net/ecn/` (X.692 encoding definitions, executed by
`bcir.asn1.ecn_user`), each checksum by BCIR's `#BCIR-CHECKSUM` extension (IF-7c): RFC 1071's
sum over the whole encoding with the checksum's bits zero. UDP, TCP and ICMPv6 checksums cover
a pseudo-header (RFC 768, RFC 9293 §3.1, RFC 8200 §8.1); their modules carry it in front of the
segment and the writer strips it.

**Read** by the bounded readers here: every length is checked against what is there before it is
believed (L3), and a packet that breaks a rule is a `PacketError` with one of `CODES`, never an
exception of another kind (L1). A checksum is reported (`checksum_ok`), not refused, since
captures carry checksums their senders' hardware fills in later; `strict=True` refuses a wrong
one. A reader's output, written again, is the packet's octets (`frame` and `encode`). A writer is
held to the same rules: a layer whose lengths, addresses or numbers contradict what it holds is
refused as malformed, and not written.

**Out of scope, refused as unsupported:** IPv6 jumbograms (RFC 2675), and the upper layer of an
IPv4 fragment other than the first or of an IPv6 packet whose extension headers end in ESP.
"""

from __future__ import annotations

import dataclasses
import functools
import ipaddress
import os

from bcir.asn1 import ecn_bcir
from bcir.refusals import Refusal, held, value_shown

CODES = {
    "truncated": "the packet ends before a length it states",
    "malformed": "a field outside the values its protocol allows",
    "checksum": "a checksum that does not hold (strict reading only)",
    "unsupported": "a form this implementation does not read",
    "bound": "past a bound this implementation sets (extension headers, VLAN tags)",
}

ETH_IPV4, ETH_IPV6, ETH_VLAN, ETH_QINQ = 0x0800, 0x86DD, 0x8100, 0x88A8
PROTO_ICMP, PROTO_TCP, PROTO_UDP, PROTO_ICMPV6 = 1, 6, 17, 58
#: IPv6 extension headers this reader walks (RFC 8200 §4, RFC 4302's AH, RFC 6275's mobility).
EXTENSION_HEADERS = {
    0: "hop-by-hop",
    43: "routing",
    44: "fragment",
    60: "destination",
    51: "ah",
    135: "mobility",
}
MAX_EXTENSION_HEADERS = 16
MAX_VLAN_TAGS = 2


class PacketError(Refusal):
    def __init__(self, code: str, layer: str, detail: str = "") -> None:
        if code not in CODES:
            raise ValueError(f"unknown packet refusal {code!r}")
        super().__init__(f"{layer}: {code}: {detail}")
        self.code, self.layer, self.detail = code, layer, held(detail)


# --- the writers: the ECN modules ----------------------------------------------------------------


@functools.cache
def _module(name: str):
    from bcir.asn1.ecn_syntax import parse_module

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ecn", f"{name}.ecn")
    with open(path, encoding="utf-8") as fh:
        return parse_module(fh.read(), extensions={"checksum"}).object_set()


def _encode(name: str, layer: str, numbers: dict, **octets: bytes) -> bytes:
    from bcir.asn1.codec import Asn1Error
    from bcir.asn1.ecn_user import encode_with_user

    for what, given in numbers.items():
        if not isinstance(given, int) or isinstance(given, bool) or not 0 <= given < 1 << 64:
            raise PacketError("malformed", layer, f"{what} is a number, not {value_shown(given)}")
    try:
        lists = {what: list(held) for what, held in octets.items()}
        return encode_with_user(_module(name), "#Pdu", {**numbers, **lists})
    except Asn1Error as exc:  # a number that its field has no room for
        raise PacketError("malformed", layer, str(exc)) from None


def _octets(layer: str, what: str, given, size: int | None = None) -> bytes:
    if not isinstance(given, (bytes, bytearray, memoryview)):
        raise PacketError("malformed", layer, f"{what} is octets, not {value_shown(given)}")
    if size is not None and len(given) != size:
        raise PacketError("malformed", layer, f"{what} has {size} octets, not {len(given)}")
    return bytes(given)


def _uint16(layer: str, what: str, given) -> bytes:
    if not isinstance(given, int) or isinstance(given, bool) or not 0 <= given <= 0xFFFF:
        raise PacketError("malformed", layer, f"{what} has 16 bits, not {value_shown(given)}")
    return given.to_bytes(2, "big")


def _agree(layer: str, what: str, given, there: float) -> None:
    """A reader goes by the length that a header states."""
    if given != there:
        raise PacketError(
            "malformed", layer, f"{what} says {value_shown(given)}, and there are {there}"
        )


def _halves(address: bytes) -> tuple[int, int]:
    n = int.from_bytes(address, "big")
    return n >> 64, n & ((1 << 64) - 1)


def _ends(ip) -> tuple[bytes, bytes]:
    """The two addresses of a packet."""
    if not isinstance(ip, (IPv4, IPv6)):
        raise PacketError(
            "malformed", "ip", f"a checksum covers its packet's addresses, not {value_shown(ip)}"
        )
    layer, size = ("ipv4", 4) if isinstance(ip, IPv4) else ("ipv6", 16)
    return _octets(layer, "src", ip.src, size), _octets(layer, "dst", ip.dst, size)


def _pseudo(ip, protocol: int, length: int) -> dict:
    src, dst = _ends(ip)
    if isinstance(ip, IPv4):
        return {
            "src": int.from_bytes(src, "big"),
            "dst": int.from_bytes(dst, "big"),
            "zero": 0,
            "protocol": protocol,
            "upperLength": length,
        }
    (sh, sl), (dh, dl) = _halves(src), _halves(dst)
    return {
        "srcHi": sh,
        "srcLo": sl,
        "dstHi": dh,
        "dstLo": dl,
        "upperLength": length,
        "zero": 0,
        "nextHeader": protocol,
    }


def _pseudo_size(ip) -> int:
    return 12 if isinstance(ip, IPv4) else 40


def checksum(data: bytes) -> int:
    """RFC 1071's Internet checksum (the extension's)."""
    return ecn_bcir.checksum(ecn_bcir.ChecksumAlgorithm.INTERNET, data)


# --- the layers -------------------------------------------------------------------------------


@dataclasses.dataclass
class Ethernet:
    dst: bytes
    src: bytes
    ether_type: int
    vlans: tuple = ()  # ((tpid, tci), ...)
    payload: bytes = b""

    def encode(self, payload: bytes | None = None) -> bytes:
        body = _octets("ethernet", "payload", self.payload if payload is None else payload)
        if self.ether_type in (ETH_VLAN, ETH_QINQ, *range(0x0600)):
            raise PacketError("malformed", "ethernet", f"an EtherType of {self.ether_type}")
        # the tags sit between the source address and the EtherType (IEEE 802.1Q)
        inner = b"".join(
            _uint16("ethernet", "a tag", part) for part in (*self._tags(), self.ether_type)
        )
        return _encode(
            "BCIR-Ethernet",
            "ethernet",
            {
                "dst": int.from_bytes(_octets("ethernet", "dst", self.dst, 6), "big"),
                "src": int.from_bytes(_octets("ethernet", "src", self.src, 6), "big"),
                "etherType": int.from_bytes(inner[:2], "big"),
            },
            payload=inner[2:] + body,
        )

    def _tags(self) -> list[int]:
        """The numbers of each VLAN tag, one after another."""
        out: list[int] = []
        for tag in self.vlans if isinstance(self.vlans, (tuple, list)) else (self.vlans,):
            if (
                not isinstance(tag, (tuple, list))
                or len(tag) != 2
                or tag[0] not in (ETH_VLAN, ETH_QINQ)
            ):
                raise PacketError(
                    "malformed", "ethernet", f"a VLAN tag is (TPID, TCI), not {value_shown(tag)}"
                )
            out += tag
        if len(out) > 2 * MAX_VLAN_TAGS:
            raise PacketError("bound", "ethernet", f"more than {MAX_VLAN_TAGS} VLAN tags")
        return out


def read_ethernet(data: bytes) -> Ethernet:
    if len(data) < 14:
        raise PacketError("truncated", "ethernet", f"{len(data)} octets, under the 14 of a header")
    kind = int.from_bytes(data[12:14], "big")
    at, vlans = 14, []
    while kind in (ETH_VLAN, ETH_QINQ):
        if len(vlans) == MAX_VLAN_TAGS:
            raise PacketError("bound", "ethernet", f"more than {MAX_VLAN_TAGS} VLAN tags")
        if len(data) < at + 4:
            raise PacketError("truncated", "ethernet", "a VLAN tag past the frame's end")
        vlans.append((kind, int.from_bytes(data[at : at + 2], "big")))
        kind = int.from_bytes(data[at + 2 : at + 4], "big")
        at += 4
    if kind < 0x0600:
        raise PacketError("unsupported", "ethernet", f"an IEEE 802.3 length field ({kind})")
    return Ethernet(data[0:6], data[6:12], kind, tuple(vlans), data[at:])


@dataclasses.dataclass
class IPv4:
    version: int
    ihl: int
    dscp: int
    ecn: int
    total_length: int
    ident: int
    flags: int
    frag_offset: int
    ttl: int
    protocol: int
    checksum: int
    src: bytes
    dst: bytes
    options: bytes
    payload: bytes
    trailer: bytes = b""  # octets after total_length (Ethernet padding)
    checksum_ok: bool = True

    @property
    def fragment(self) -> bool:
        more = _uint16("ipv4", "the flags", self.flags)[1] & 1
        return bool(more) or any(_uint16("ipv4", "a fragment offset", self.frag_offset))

    def header(self) -> bytes:
        options, (src, dst) = _octets("ipv4", "options", self.options), _ends(self)
        if self.version != 4:
            raise PacketError("malformed", "ipv4", f"version {value_shown(self.version)}")
        _agree("ipv4", "a header length in words", self.ihl, 5 + len(options) / 4)
        return _encode(
            "BCIR-IPv4",
            "ipv4",
            {
                "version": self.version,
                "ihl": self.ihl,
                "dscp": self.dscp,
                "ecn": self.ecn,
                "totalLength": self.total_length,
                "id": self.ident,
                "flags": self.flags,
                "fragOffset": self.frag_offset,
                "ttl": self.ttl,
                "protocol": self.protocol,
                "src": int.from_bytes(src, "big"),
                "dst": int.from_bytes(dst, "big"),
            },
            options=options,
        )

    def encode(self, payload: bytes | None = None, *, keep_checksum: bool = False) -> bytes:
        body = _octets("ipv4", "payload", self.payload if payload is None else payload)
        header = self.header()
        if keep_checksum:
            header = _keep(header, 10, self.checksum, "ipv4")
        _agree("ipv4", "a total length", self.total_length, len(header) + len(body))
        return header + body + _octets("ipv4", "trailer", self.trailer)


def read_ipv4(data: bytes, *, strict: bool = False) -> IPv4:
    if len(data) < 20:
        raise PacketError("truncated", "ipv4", f"{len(data)} octets, under a 20-octet header")
    version, ihl = data[0] >> 4, data[0] & 15
    if version != 4:
        raise PacketError("malformed", "ipv4", f"version {version}")
    if ihl < 5:
        raise PacketError("malformed", "ipv4", f"a header length of {ihl} words, under 5")
    total = int.from_bytes(data[2:4], "big")
    if total < ihl * 4:
        raise PacketError("malformed", "ipv4", f"a total length of {total}, under the header")
    if total > len(data):
        raise PacketError("truncated", "ipv4", f"a total length of {total} past {len(data)} octets")
    head = data[: ihl * 4]
    ok = checksum(head) == 0
    if strict and not ok:
        raise PacketError("checksum", "ipv4", "the header checksum does not hold")
    flags_frag = int.from_bytes(data[6:8], "big")
    return IPv4(
        version,
        ihl,
        data[1] >> 2,
        data[1] & 3,
        total,
        int.from_bytes(data[4:6], "big"),
        flags_frag >> 13,
        flags_frag & 0x1FFF,
        data[8],
        data[9],
        int.from_bytes(data[10:12], "big"),
        data[12:16],
        data[16:20],
        data[20 : ihl * 4],
        data[ihl * 4 : total],
        data[total:],
        ok,
    )


@dataclasses.dataclass
class IPv6:
    traffic_class: int
    flow_label: int
    payload_length: int
    next_header: int
    hop_limit: int
    src: bytes
    dst: bytes
    extensions: tuple  # ((type, octets), ...)
    upper: int  # the protocol after the extension headers
    payload: bytes  # after the extension headers
    trailer: bytes = b""

    @property
    def fragment(self) -> bool:
        self._headers()
        for kind, octets in self.extensions:
            if kind == 44 and (int.from_bytes(octets[2:4], "big") & 0xFFF9) != 0:
                return True
        return False

    def encode(self, payload: bytes | None = None) -> bytes:
        body = _octets("ipv6", "payload", self.payload if payload is None else payload)
        src, dst = _ends(self)
        (sh, sl), (dh, dl) = _halves(src), _halves(dst)
        rest = self._headers() + body
        _agree("ipv6", "a payload length", self.payload_length, len(rest))
        return _encode(
            "BCIR-IPv6",
            "ipv6",
            {
                "version": 6,
                "trafficClass": self.traffic_class,
                "flowLabel": self.flow_label,
                "payloadLength": self.payload_length,
                "nextHeader": self.next_header,
                "hopLimit": self.hop_limit,
                "srcHi": sh,
                "srcLo": sl,
                "dstHi": dh,
                "dstLo": dl,
            },
            payload=rest,
        ) + _octets("ipv6", "trailer", self.trailer)

    def _headers(self) -> bytes:
        """The extension headers, each named by the one before it, and the upper layer by the last."""
        out, named = b"", self.next_header
        for header in self.extensions if isinstance(self.extensions, (tuple, list)) else (None,):
            if not isinstance(header, (tuple, list)) or len(header) != 2:
                raise PacketError(
                    "malformed",
                    "ipv6",
                    f"an extension is (type, octets), not {value_shown(header)}",
                )
            kind, octets = header[0], _octets("ipv6", "an extension header", header[1])
            if kind != named or len(octets) < 8 or _extension_size(kind, octets) != len(octets):
                raise PacketError(
                    "malformed", "ipv6", f"an extension header of type {value_shown(kind)}"
                )
            out, named = out + octets, octets[0]
        if named != self.upper:
            raise PacketError(
                "malformed",
                "ipv6",
                f"{value_shown(self.upper)} is not the layer that is named above",
            )
        return out


def _extension_size(kind: int, header: bytes) -> int:
    """The octets of an extension header by its first two (RFC 8200 §4, RFC 4302 §2.2)."""
    if kind == 44:
        return 8
    return (header[1] + 2) * 4 if kind == 51 else (header[1] + 1) * 8


def read_ipv6(data: bytes) -> IPv6:
    if len(data) < 40:
        raise PacketError("truncated", "ipv6", f"{len(data)} octets, under a 40-octet header")
    if data[0] >> 4 != 6:
        raise PacketError("malformed", "ipv6", f"version {data[0] >> 4}")
    length = int.from_bytes(data[4:6], "big")
    if length == 0 and data[6] == 0:
        raise PacketError("unsupported", "ipv6", "a jumbogram (RFC 2675)")
    if 40 + length > len(data):
        raise PacketError("truncated", "ipv6", f"a payload length of {length} past the packet")
    body, kind, at, exts = data[40 : 40 + length], data[6], 0, []
    while kind in EXTENSION_HEADERS:
        if len(exts) == MAX_EXTENSION_HEADERS:
            raise PacketError(
                "bound", "ipv6", f"more than {MAX_EXTENSION_HEADERS} extension headers"
            )
        if len(body) < at + 2:
            raise PacketError(
                "truncated", "ipv6", f"a {EXTENSION_HEADERS[kind]} header past the payload"
            )
        size = _extension_size(kind, body[at : at + 2])
        if len(body) < at + size:
            raise PacketError(
                "truncated", "ipv6", f"a {EXTENSION_HEADERS[kind]} header past the payload"
            )
        exts.append((kind, body[at : at + size]))
        kind, at = body[at], at + size
    return IPv6(
        ((data[0] & 15) << 4) | (data[1] >> 4),
        ((data[1] & 15) << 16) | int.from_bytes(data[2:4], "big"),
        length,
        data[6],
        data[7],
        data[8:24],
        data[24:40],
        tuple(exts),
        kind,
        body[at:],
        data[40 + length :],
    )


@dataclasses.dataclass
class UDP:
    src_port: int
    dst_port: int
    length: int
    checksum: int
    payload: bytes
    checksum_ok: bool | None  # None: no checksum (IPv4's zero) or not checkable (a fragment)

    def encode(self, ip, payload: bytes | None = None) -> bytes:
        body = _octets("udp", "payload", self.payload if payload is None else payload)
        value = _pseudo(ip, PROTO_UDP, self.length)
        there = 8 + len(body)
        if not (_fragmentary(ip) and isinstance(self.length, int) and self.length > there):
            _agree("udp", "a length", self.length, there)  # a first fragment's is the datagram's
        value.update(srcPort=self.src_port, dstPort=self.dst_port, length=self.length)
        out = _encode(
            "BCIR-UDP4" if isinstance(ip, IPv4) else "BCIR-UDP6", "udp", value, payload=body
        )[_pseudo_size(ip) :]
        if self.checksum_ok is None:
            # none was computed (IPv4's zero), or it covers more than this fragment: kept
            return _keep(out, 6, self.checksum, "udp")
        if out[6:8] == b"\x00\x00":
            return out[:6] + b"\xff\xff" + out[8:]  # RFC 768: a computed zero is sent as ones
        return out


@dataclasses.dataclass
class TCP:
    src_port: int
    dst_port: int
    seq: int
    ack: int
    data_offset: int
    reserved: int
    flags: int
    window: int
    checksum: int
    urgent: int
    options: bytes
    payload: bytes
    checksum_ok: bool | None

    def encode(self, ip, payload: bytes | None = None) -> bytes:
        body = _octets("tcp", "payload", self.payload if payload is None else payload)
        options = _octets("tcp", "options", self.options)
        _agree("tcp", "a data offset in words", self.data_offset, 5 + len(options) / 4)
        value = _pseudo(ip, PROTO_TCP, 20 + len(options) + len(body))
        value.update(
            srcPort=self.src_port,
            dstPort=self.dst_port,
            seq=self.seq,
            ack=self.ack,
            dataOffset=self.data_offset,
            reserved=self.reserved,
            flags=self.flags,
            window=self.window,
            urgent=self.urgent,
        )
        out = _encode(
            "BCIR-TCP4" if isinstance(ip, IPv4) else "BCIR-TCP6", "tcp", value, rest=options + body
        )[_pseudo_size(ip) :]
        return _keep(out, 16, self.checksum, "tcp") if self.checksum_ok is None else out


@dataclasses.dataclass
class ICMP:
    type: int
    code: int
    checksum: int
    rest: bytes
    checksum_ok: bool | None
    v6: bool = False

    def encode(self, ip=None) -> bytes:
        layer = "icmpv6" if self.v6 else "icmp"
        rest = _octets(layer, "rest", self.rest)
        value = {"type": self.type, "code": self.code}
        if self.v6:
            value.update(_pseudo(ip, PROTO_ICMPV6, 4 + len(rest)))
            out = _encode("BCIR-ICMPv6", layer, value, rest=rest)[40:]
        else:
            out = _encode("BCIR-ICMP", layer, value, rest=rest)
        return _keep(out, 2, self.checksum, layer) if self.checksum_ok is None else out


def _keep(out: bytes, at: int, value: int, layer: str) -> bytes:
    """A checksum this side could not compute, written as it was read."""
    return out[:at] + _uint16(layer, "a checksum", value) + out[at + 2 :]


def _verify(ip, protocol: int, segment: bytes) -> bool:
    """The upper layer's checksum over its pseudo-header and the segment (RFC 768, 9293, 8200)."""
    if isinstance(ip, IPv4):
        pseudo = ip.src + ip.dst + bytes([0, protocol]) + len(segment).to_bytes(2, "big")
    else:
        pseudo = ip.src + ip.dst + len(segment).to_bytes(4, "big") + bytes([0, 0, 0, protocol])
    return checksum(pseudo + segment) == 0


def _fragmentary(ip) -> bool:
    return ip.fragment


def read_udp(data: bytes, ip, *, strict: bool = False) -> UDP:
    if len(data) < 8:
        raise PacketError("truncated", "udp", f"{len(data)} octets, under an 8-octet header")
    length = int.from_bytes(data[4:6], "big")
    if _fragmentary(ip):
        # a first fragment: the length is the reassembled datagram's, past what this one carries
        if length < len(data):
            raise PacketError(
                "malformed", "udp", f"a length of {length} under a fragment's {len(data)}"
            )
    elif length > len(data):
        raise PacketError("truncated", "udp", f"a length of {length} past {len(data)} octets")
    elif length != len(data):
        # the octets after the stated length belong to no datagram (RFC 768)
        raise PacketError(
            "malformed", "udp", f"a length of {length} in a {len(data)}-octet payload"
        )
    value = int.from_bytes(data[6:8], "big")
    if _fragmentary(ip):
        ok = None
    elif value == 0:
        # RFC 768: none was computed; RFC 8200 §8.1: over IPv6 the checksum is mandatory
        ok = None if isinstance(ip, IPv4) else False
    else:
        ok = _verify(ip, PROTO_UDP, data[:length])
    if strict and ok is False:
        raise PacketError("checksum", "udp", "the checksum does not hold")
    return UDP(
        int.from_bytes(data[0:2], "big"),
        int.from_bytes(data[2:4], "big"),
        length,
        value,
        data[8:length],
        ok,
    )


def read_tcp(data: bytes, ip, *, strict: bool = False) -> TCP:
    if len(data) < 20:
        raise PacketError("truncated", "tcp", f"{len(data)} octets, under a 20-octet header")
    offset = data[12] >> 4
    if offset < 5:
        raise PacketError("malformed", "tcp", f"a data offset of {offset} words, under 5")
    if offset * 4 > len(data):
        raise PacketError("truncated", "tcp", f"a data offset of {offset} words past the segment")
    options = data[20 : offset * 4]
    _tcp_options(options)
    ok = None if _fragmentary(ip) else _verify(ip, PROTO_TCP, data)
    if strict and ok is False:
        raise PacketError("checksum", "tcp", "the checksum does not hold")
    return TCP(
        int.from_bytes(data[0:2], "big"),
        int.from_bytes(data[2:4], "big"),
        int.from_bytes(data[4:8], "big"),
        int.from_bytes(data[8:12], "big"),
        offset,
        data[12] & 15,
        data[13],
        int.from_bytes(data[14:16], "big"),
        int.from_bytes(data[16:18], "big"),
        int.from_bytes(data[18:20], "big"),
        options,
        data[offset * 4 :],
        ok,
    )


def _tcp_options(options: bytes) -> list[tuple[int, bytes]]:
    """RFC 9293 §3.1's option list: end, no-operation, and kind-length-value, each inside."""
    out, at = [], 0
    while at < len(options):
        kind = options[at]
        if kind == 0:
            break
        if kind == 1:
            at += 1
            continue
        if at + 2 > len(options) or options[at + 1] < 2 or at + options[at + 1] > len(options):
            raise PacketError("malformed", "tcp", f"option {kind} runs past the options")
        out.append((kind, options[at + 2 : at + options[at + 1]]))
        at += options[at + 1]
    return out


def read_icmp(data: bytes, ip, *, strict: bool = False) -> ICMP:
    v6 = isinstance(ip, IPv6)
    layer = "icmpv6" if v6 else "icmp"
    if len(data) < 4:
        raise PacketError("truncated", layer, f"{len(data)} octets, under the 4 of a header")
    if _fragmentary(ip):
        ok = None
    elif v6:
        ok = _verify(ip, PROTO_ICMPV6, data)
    else:
        ok = checksum(data) == 0
    if strict and ok is False:
        raise PacketError("checksum", layer, "the checksum does not hold")
    return ICMP(data[0], data[1], int.from_bytes(data[2:4], "big"), data[4:], ok, v6)


# --- a whole frame ------------------------------------------------------------------------------


@dataclasses.dataclass
class Frame:
    """A frame's layers, each as read; `encode()` writes them again."""

    link: object | None
    link_header: bytes
    ip: IPv4 | IPv6 | None
    transport: UDP | TCP | ICMP | None
    #: the reason a layer was not read (an unsupported protocol, a later fragment), or None
    stopped: str | None = None

    @property
    def checksums_hold(self) -> bool:
        if isinstance(self.ip, IPv4) and not self.ip.checksum_ok:
            return False
        ok = getattr(self.transport, "checksum_ok", None)
        return ok is not False

    def encode(self) -> bytes:
        """The frame's octets, written by the ECN modules; equal to what was read when every
        checksum held (a checksum is computed, never copied)."""
        if self.ip is None:
            raise PacketError("unsupported", "frame", "no IP layer to write")
        inner = self.ip.payload
        if self.transport is not None:
            if isinstance(self.transport, ICMP):
                inner = self.transport.encode(self.ip)
            else:
                inner = self.transport.encode(self.ip)
        packet = self.ip.encode(inner)
        if isinstance(self.link, Ethernet):
            return self.link.encode(packet)
        return _octets("frame", "the link's header", self.link_header) + packet


def read_ip(data: bytes, *, strict: bool = False) -> tuple:
    """(ip, transport, stopped) of an IP packet, IPv4 or IPv6 by its version."""
    if not data:
        raise PacketError("truncated", "ip", "no octets")
    ip = (
        read_ipv4(data, strict=strict)
        if data[0] >> 4 == 4
        else read_ipv6(data)
        if data[0] >> 4 == 6
        else None
    )
    if ip is None:
        raise PacketError("malformed", "ip", f"version {data[0] >> 4}")
    proto = ip.protocol if isinstance(ip, IPv4) else ip.upper
    if isinstance(ip, IPv4) and ip.frag_offset != 0:
        return ip, None, "a later fragment"
    if isinstance(ip, IPv6) and any(k == 44 for k, _ in ip.extensions):
        frag = next(o for k, o in ip.extensions if k == 44)
        if int.from_bytes(frag[2:4], "big") >> 3:
            return ip, None, "a later fragment"
    readers = {
        PROTO_UDP: read_udp,
        PROTO_TCP: read_tcp,
        PROTO_ICMP: read_icmp,
        PROTO_ICMPV6: read_icmp,
    }
    reader = readers.get(proto)
    if reader is None or (proto == PROTO_ICMP) != isinstance(ip, IPv4) and proto in (1, 58):
        return ip, None, f"protocol {proto}"
    return ip, reader(ip.payload, ip, strict=strict), None


def address(octets: bytes) -> str:
    return str(ipaddress.ip_address(octets))

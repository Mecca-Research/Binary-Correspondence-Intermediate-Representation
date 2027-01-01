"""IF-24: capture files, read: libpcap's format and pcapng (the IETF's draft-ietf-opsawg-pcapng).

Bounded where the data enters (L3): a record or block states its length before it is read, and a
length past the file, past `MAX_RECORD` or not the block's own is a `CaptureError`, never a
partial read. The link types a frame can be decoded from are the ones tcpdump's captures use:
Ethernet, Linux's cooked captures (SLL and SLL2), BSD's loopback, and raw IP.
"""

from __future__ import annotations

import dataclasses

from bcir.net import packets
from bcir.refusals import Refusal

MAX_RECORD = 1 << 18
LINK_NULL, LINK_ETHERNET, LINK_RAW, LINK_LOOP = 0, 1, 101, 108
LINK_SLL, LINK_SLL2, LINK_IPV4, LINK_IPV6 = 113, 276, 228, 229
#: OpenBSD's and others' numbers for raw IP before DLT_RAW was fixed at 101
RAW_ALIASES = {12, 14}


class CaptureError(Refusal):
    pass


@dataclasses.dataclass(frozen=True)
class Record:
    link: int
    data: bytes
    original_length: int


def _uint(data: bytes, at: int, size: int, little: bool) -> int:
    return int.from_bytes(data[at : at + size], "little" if little else "big")


def read(data: bytes) -> list[Record]:
    magic = data[:4]
    if magic in (
        b"\xd4\xc3\xb2\xa1",
        b"\xa1\xb2\xc3\xd4",
        b"\x4d\x3c\xb2\xa1",
        b"\xa1\xb2\x3c\x4d",
    ):
        return _pcap(data)
    if magic == b"\x0a\x0d\x0d\x0a":
        return _pcapng(data)
    raise CaptureError(f"no capture format starts {magic.hex()}")


def _pcap(data: bytes) -> list[Record]:
    if len(data) < 24:
        raise CaptureError("a pcap header shorter than 24 octets")
    little = data[:4] in (b"\xd4\xc3\xb2\xa1", b"\x4d\x3c\xb2\xa1")
    link = _uint(data, 20, 4, little) & 0x0FFFFFFF
    out, at = [], 24
    while at < len(data):
        # a record header cut by the file's end leaves no room for its record: refused below
        caplen, length = _uint(data, at + 8, 4, little), _uint(data, at + 12, 4, little)
        if caplen > MAX_RECORD or at + 16 + caplen > len(data):
            raise CaptureError(f"a record of {caplen} octets past the file or the bound")
        out.append(Record(link, data[at + 16 : at + 16 + caplen], length))
        at += 16 + caplen
    return out


def _pcapng(data: bytes) -> list[Record]:
    out, at, little, links = [], 0, True, []
    while at < len(data):
        if at + 12 > len(data):
            raise CaptureError("a block header past the file's end")
        kind = int.from_bytes(data[at : at + 4], "little" if little else "big")
        if kind == 0x0A0D0D0A:
            order = data[at + 8 : at + 12]
            if order == b"\x4d\x3c\x2b\x1a":
                little = True
            elif order == b"\x1a\x2b\x3c\x4d":
                little = False
            else:
                raise CaptureError("a section header without its byte-order magic")
            links = []
        size = _uint(data, at + 4, 4, little)
        if size < 12 or size % 4 or size > MAX_RECORD + 64 or at + size > len(data):
            raise CaptureError(f"a block of {size} octets that does not fit")
        if _uint(data, at + size - 4, 4, little) != size:
            raise CaptureError("a block whose trailing length is not its leading one")
        body = data[at + 8 : at + size - 4]
        if kind == 1:  # interface description
            if len(body) < 8:
                raise CaptureError("an interface description shorter than 8 octets")
            links.append(_uint(body, 0, 2, little))
        elif kind == 6:  # enhanced packet
            if len(body) < 20:
                raise CaptureError("an enhanced packet block shorter than 20 octets")
            iface, caplen = _uint(body, 0, 4, little), _uint(body, 12, 4, little)
            if iface >= len(links) or 20 + caplen > len(body):
                raise CaptureError("an enhanced packet on no interface, or past its block")
            out.append(Record(links[iface], body[20 : 20 + caplen], _uint(body, 16, 4, little)))
        elif kind == 3:  # simple packet
            if not links or len(body) < 4:
                raise CaptureError("a simple packet block before any interface")
            length = _uint(body, 0, 4, little)
            out.append(Record(links[0], body[4 : 4 + min(length, len(body) - 4)], length))
        at += size
    return out


def decode(record: Record, *, strict: bool = False) -> packets.Frame:
    """The record's layers. A link type, or a protocol below IP, this reader does not decode is
    `unsupported`."""
    data, link = record.data, record.link
    if link == LINK_ETHERNET:
        eth = packets.read_ethernet(data)
        if eth.ether_type not in (packets.ETH_IPV4, packets.ETH_IPV6):
            return packets.Frame(eth, b"", None, None, f"EtherType {eth.ether_type:#06x}")
        header, payload = b"", eth.payload
        link_layer = eth
    elif link in (LINK_SLL, LINK_SLL2):
        size = 16 if link == LINK_SLL else 20
        if len(data) < size:
            raise packets.PacketError("truncated", "sll", f"{len(data)} octets, under {size}")
        proto = int.from_bytes(data[14:16] if link == LINK_SLL else data[0:2], "big")
        if proto not in (packets.ETH_IPV4, packets.ETH_IPV6):
            return packets.Frame(None, data[:size], None, None, f"protocol {proto:#06x}")
        header, payload, link_layer = data[:size], data[size:], None
    elif link in (LINK_NULL, LINK_LOOP):
        if len(data) < 4:
            raise packets.PacketError("truncated", "loopback", "under the 4-octet family")
        header, payload, link_layer = data[:4], data[4:], None
    elif link in (LINK_RAW, LINK_IPV4, LINK_IPV6) or link in RAW_ALIASES:
        header, payload, link_layer = b"", data, None
    else:
        raise packets.PacketError("unsupported", "link", f"link type {link}")
    ip, transport, stopped = packets.read_ip(payload, strict=strict)
    return packets.Frame(link_layer, header, ip, transport, stopped)

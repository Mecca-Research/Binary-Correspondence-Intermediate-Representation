"""IF-24: packet and name codecs. tcpdump's captures, dpkt and dnspython are the gate's
(`tools/net/captures.py`); these witnesses need nothing outside the standard library."""

from __future__ import annotations

import dataclasses
import importlib.util
import os
import random
import struct

from bcir.net import dns, packets, pcap
from bcir.net.packets import ICMP, TCP, UDP, IPv4, IPv6, PacketError

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_GATE = os.path.join(_ROOT, "tools", "net", "captures.py")


def _sum(data: bytes) -> int:
    """RFC 1071, written again here so the extension's is checked against another."""
    if len(data) % 2:
        data += b"\x00"
    total = sum(struct.unpack(f"!{len(data) // 2}H", data))
    while total >> 16:
        total = (total & 0xFFFF) + (total >> 16)
    return ~total & 0xFFFF


def _code(action) -> str:
    try:
        action()
    except (PacketError, dns.DnsError) as exc:
        return exc.code
    except pcap.CaptureError:
        return "capture"
    return "accepted"


_SRC4, _DST4 = bytes([192, 168, 0, 1]), bytes([192, 168, 0, 199])
_SRC6 = bytes.fromhex("20010db8000000000000000000000001")
_DST6 = bytes.fromhex("20010db80000000000000000000000c7")


def _ipv4(protocol: int, payload: bytes, **change) -> IPv4:
    fields = dict(
        version=4, ihl=5, dscp=0, ecn=0, total_length=20 + len(payload), ident=7, flags=2,
        frag_offset=0, ttl=64, protocol=protocol, checksum=0, src=_SRC4, dst=_DST4, options=b"",
        payload=payload,
    )  # fmt: skip
    fields.update(change)
    return IPv4(**fields)


def _ipv6(protocol: int, payload: bytes) -> IPv6:
    return IPv6(0, 0x12345, len(payload), protocol, 64, _SRC6, _DST6, (), protocol, payload)


# --- writing and reading ------------------------------------------------------------------------


def test_the_ecn_modules_write_rfc_1071s_worked_checksums():
    # RFC 1071 §3: 00 01 f2 03 f4 f5 f6 f7 sums to ddf2, so the checksum is 220d
    assert (
        packets.checksum(bytes.fromhex("0001f203f4f5f6f7"))
        == 0x220D
        == _sum(bytes.fromhex("0001f203f4f5f6f7"))
    )
    # RFC 791's header for 192.168.0.1 -> 192.168.0.199, written by BCIR-IPv4.ecn
    header = _ipv4(17, b"", total_length=0x73, ident=0, flags=2).header()
    assert header.hex() == "45000073000040004011b861c0a80001c0a800c7"
    assert packets.read_ipv4(header + bytes(0x73 - 20)).checksum_ok
    options = _ipv4(17, b"x", ihl=6, options=b"\x94\x04\x00\x00", total_length=25).header()
    assert len(options) == 24 and _sum(options) == 0


#: Each header as its RFC draws it: the fields with their bits, and the octets that are left. Before UDP, TCP and ICMPv6
#: stands the pseudo-header that their checksum covers (RFC 768, RFC 9293 section 3.1, RFC 8200 section 8.1).
_FOUR = "src 32 dst 32 zero 8 protocol 8 upperLength 16"
_SIX = "src 128 dst 128 upperLength 32 zero 24 nextHeader 8"
_UDP = "srcPort 16 dstPort 16 length 16 checksum 16 payload *"
_TCP = "srcPort 16 dstPort 16 seq 32 ack 32 dataOffset 4 reserved 4 flags 8 window 16 checksum 16 urgent 16 rest *"  # fmt: skip
_DRAWN = {
    "BCIR-Ethernet": "dst 48 src 48 etherType 16 payload *",
    "BCIR-ICMP": "type 8 code 8 checksum 16 rest *",
    "BCIR-ICMPv6": f"{_SIX} type 8 code 8 checksum 16 rest *",
    "BCIR-IPv4": "version 4 ihl 4 dscp 6 ecn 2 totalLength 16 id 16 flags 3 fragOffset 13 ttl 8 protocol 8 checksum 16 "
                 "src 32 dst 32 options *",
    "BCIR-IPv6": "version 4 trafficClass 8 flowLabel 20 payloadLength 16 nextHeader 8 hopLimit 8 src 128 dst 128 payload *",
    "BCIR-TCP4": f"{_FOUR} {_TCP}",
    "BCIR-TCP6": f"{_SIX} {_TCP}",
    "BCIR-UDP4": f"{_FOUR} {_UDP}",
    "BCIR-UDP6": f"{_SIX} {_UDP}",
}  # fmt: skip


def test_each_ecn_module_is_the_header_that_its_rfc_draws():
    """Both ways: the octets that the drawing alone gives are what a module writes, and it reads the fields in them."""
    folder = os.path.join(_ROOT, "bcir", "net", "ecn")
    assert sorted(_DRAWN) == sorted(name.removesuffix(".ecn") for name in os.listdir(folder))
    rng = random.Random(24)
    for name, drawn in _DRAWN.items():
        words, codec = drawn.split(), packets._codec(name)
        *fields, (left, _) = zip(words[::2], words[1::2])
        for more in (b"", b"\x01", bytes(range(60)), rng.randbytes(1400)):
            for draw in (lambda _: 0, lambda bits: (1 << bits) - 1, rng.getrandbits):
                value, header, at = {left: more}, "", None
                for field, bits in ((field, int(bits)) for field, bits in fields):
                    number = 0 if field == "checksum" else draw(bits)
                    if field == "checksum":
                        at = len(header) // 8
                    elif field in ("src", "dst"):
                        value[field] = number.to_bytes(bits // 8, "big")
                    else:
                        value[field] = number
                    header += f"{number:0{bits}b}"
                octets = int(header, 2).to_bytes(len(header) // 8, "big") + more
                if at is not None:
                    octets = octets[:at] + struct.pack("!H", _sum(octets)) + octets[at + 2 :]
                assert codec.encode(value) == octets, (name, value)
                assert codec.decode(octets) == value, (name, value)


def test_the_checksum_in_an_ecn_module_is_an_extension_that_has_to_be_allowed():
    from bcir.asn1.ecn_spec import link
    from bcir.asn1.tags import Asn1Error

    for name, drawn in _DRAWN.items():
        with open(os.path.join(_ROOT, "bcir", "net", "ecn", f"{name}.ecn"), encoding="utf-8") as fh:
            text = fh.read()
        try:
            link(text, (), set())
        except Asn1Error as exc:
            assert "checksum" in drawn and "not X.692" in str(exc), (name, exc)
        else:
            assert "checksum" not in drawn, name


def test_a_refusal_of_a_header_names_the_field():
    for change, said in (
        (dict(flags=8), "#Pdu.flags: PER: 8 outside the constrained range 0..7"),
        (dict(ident=-1), "#Pdu.id: PER: -1 outside the constrained range 0..65535"),
        (dict(ttl="64"), "#Pdu.ttl: INTEGER: expected int"),
        (dict(dscp=True), "#Pdu.dscp: INTEGER: expected int"),
        (dict(protocol=10**5000), "#Pdu.protocol: PER: "),
    ):
        try:
            dataclasses.replace(_ipv4(17, b""), **change).header()
        except PacketError as refusal:
            assert str(refusal).startswith(f"ipv4: malformed: {said}"), refusal
        else:
            raise AssertionError(change)


def test_every_header_is_written_and_read_back_with_its_checksum():
    payload = b"hello, world"
    cases = []
    udp = UDP(5353, 53, 8 + len(payload), 0, payload, True)
    tcp = TCP(40000, 443, 0x01020304, 0x0A0B0C0D, 9, 0, 0x18, 501, 0, 0, b"\x02\x04\x05\xb4\x01\x01\x08\x0a" + bytes(8), payload, True)  # fmt: skip
    for ip in (_ipv4, _ipv6):
        for transport in (udp, tcp):
            proto = 17 if transport is udp else 6
            segment = transport.encode(ip(proto, b""), payload)
            cases.append((ip(proto, segment), transport))
    echo = ICMP(8, 0, 0, b"\x00\x01\x00\x02" + payload, True)
    cases.append((_ipv4(1, echo.encode()), echo))
    echo6 = ICMP(128, 0, 0, b"\x00\x01\x00\x02" + payload, True, v6=True)
    ip6 = _ipv6(58, b"")
    cases.append((_ipv6(58, echo6.encode(ip6)), echo6))
    for ip, transport in cases:
        frame = packets.Frame(None, b"", ip, transport)
        octets = frame.encode()
        got, read, stopped = packets.read_ip(octets, strict=True)
        assert stopped is None and type(read) is type(transport)
        assert read.checksum_ok is True and (not isinstance(got, IPv4) or got.checksum_ok)
        # the checksum, checked again by another implementation of RFC 1071
        segment = got.payload
        if isinstance(got, IPv4):
            pseudo = got.src + got.dst + bytes([0, got.protocol]) + len(segment).to_bytes(2, "big")
        else:
            pseudo = (
                got.src + got.dst + len(segment).to_bytes(4, "big") + bytes([0, 0, 0, got.upper])
            )
        assert _sum(segment if isinstance(read, ICMP) and not read.v6 else pseudo + segment) == 0
        assert packets.Frame(None, b"", got, read).encode() == octets
    # RFC 768: a computed checksum of zero is sent as all ones
    base = _ipv4(17, b"")
    probe = UDP(1, 2, 10, 0, b"\x00\x00", True).encode(base)
    fix = (0xFFFF - (~int.from_bytes(probe[6:8], "big") & 0xFFFF)) & 0xFFFF
    zero = UDP(1, 2, 10, 0, fix.to_bytes(2, "big"), True).encode(base)
    assert zero[6:8] == b"\xff\xff" and _sum(base.src + base.dst + b"\x00\x11\x00\x0a" + zero) == 0
    # IPv4's "no checksum" and a checksum that cannot be checked are written as read
    assert UDP(1, 2, 10, 0, b"ab", None).encode(base)[6:8] == b"\x00\x00"
    # Ethernet, with two VLAN tags
    eth = packets.Ethernet(b"\x02" * 6, b"\x04" * 6, 0x0800, ((0x88A8, 5), (0x8100, 7)))
    frame = eth.encode(b"payload")
    assert (
        frame == b"\x02" * 6 + b"\x04" * 6 + bytes.fromhex("88a8000581000007") + b"\x08\x00payload"
    )
    again = packets.read_ethernet(frame)
    assert again.vlans == eth.vlans and again.ether_type == 0x0800 and again.payload == b"payload"


_OF_ANOTHER_KIND = (
    None, True, -1, 1 << 32, 10**5000, 1.5, "x", b"x", b"x" * 7, [1], ["x"], [None], (1, 2), {1: 1}, object(),
)  # fmt: skip


def test_a_layer_that_contradicts_itself_is_not_written():
    mac = dict(dst=b"\x02" * 6, src=b"\x04" * 6, ether_type=0x0800)
    ethernet = packets.Ethernet(**mac, vlans=((0x88A8, 5), (0x8100, 7)), payload=b"data")
    four = _ipv4(17, b"data", options=b"\x01" * 4, ihl=6, total_length=28)
    routed = b"\x33\x01" + bytes(14), b"\x11\x01" + bytes(10)  # a header names the one after it
    six = IPv6(0, 1, 32, 43, 64, _SRC6, _DST6, ((43, routed[0]), (51, routed[1])), 17, b"data")
    udp = UDP(5353, 53, 12, 7, b"data", None)
    tcp = TCP(40000, 443, 1, 2, 6, 0, 0x18, 501, 7, 0, b"\x02\x04\x05\xb4", b"data", None)
    layers = {
        "ethernet": (ethernet, lambda p: p.encode()),
        "ipv4": (four, lambda p: p.encode(keep_checksum=True)),
        "ipv6": (six, lambda p: p.encode()),
        "udp": (udp, lambda p: p.encode(four)),
        "tcp": (tcp, lambda p: p.encode(six)),
        "icmp": (ICMP(8, 0, 7, b"data", None), lambda p: p.encode()),
        "icmpv6": (ICMP(128, 0, 7, b"data", None, v6=True), lambda p: p.encode(six)),
        "the packet under udp": (four, lambda p: udp.encode(p) and p.encode(keep_checksum=True)),
        "the packet under tcp": (six, lambda p: tcp.encode(p) and udp.encode(p) and p.encode()),
    }
    assert packets.read_ethernet(ethernet.encode()) == ethernet
    assert packets.read_ipv6(six.encode()) == six
    assert packets.read_ipv4(four.encode()).payload == b"data"
    free = {("ethernet", "payload"), ("ipv4", "trailer"), ("ipv6", "trailer"), ("icmp", "rest")}
    free |= {
        ("icmpv6", "rest"),
        ("the packet under udp", "trailer"),
        ("tcp", "payload"),
        ("the packet under tcp", "trailer"),
    }
    # which hold as many octets as there are
    for name, (layer, write) in layers.items():
        write(layer)
        for field in dataclasses.fields(layer):
            for value in _OF_ANOTHER_KIND if field.name not in ("checksum_ok", "v6") else ():
                if (name, field.name) in free and isinstance(value, bytes):
                    continue
                changed = dataclasses.replace(layer, **{field.name: value})
                assert _code(lambda w=write, c=changed: w(c)) == "malformed", (name, field.name)
    # an address is as long as its layer has it, and is told so in the layer's own words
    for name, change, told in (
        ("ethernet", dict(dst=b"\x02" * 5), "dst has 6 octets, not 5"),
        ("ipv4", dict(src=bytes(16)), "src has 4 octets, not 16"),
        ("ipv6", dict(dst=bytes(4)), "dst has 16 octets, not 4"),
    ):
        layer, write = layers[name]
        try:
            write(dataclasses.replace(layer, **change))
        except PacketError as refusal:
            assert told in str(refusal), refusal
        else:
            raise AssertionError((name, change))
    for layer, changes in (
        (ethernet, (dict(ether_type=5), dict(ether_type=0x8100), dict(vlans=((0x0800, 1),)))),
        (four, (dict(version=6), dict(ihl=5), dict(ihl=7), dict(total_length=27), dict(total_length=29), dict(options=b"\x01" * 5), dict(options=b""))),
        (six, (dict(payload_length=31), dict(payload_length=33), dict(next_header=17), dict(next_header=51), dict(upper=6), dict(extensions=()), dict(extensions=((43, routed[0]),)), dict(extensions=((43, routed[0][:8]), (51, routed[1]))), dict(extensions=((43, b""), (51, routed[1]))))),
    ):  # fmt: skip
        for change in changes:
            assert _code(dataclasses.replace(layer, **change).encode) == "malformed", change
    tags = ((0x8100, 1),) * 3
    assert _code(dataclasses.replace(ethernet, vlans=tags).encode) == "bound"
    for segment, changes in (
        (udp, (dict(length=11), dict(length=13))),
        (tcp, (dict(data_offset=5), dict(data_offset=7), dict(options=b"\x01"))),
    ):
        for change in changes:
            wrong = dataclasses.replace(segment, **change)
            for ip in (four, six):
                assert _code(lambda w=wrong, ip=ip: w.encode(ip)) == "malformed", change
    # a first fragment states the length of the whole datagram, never less than it carries
    first = dataclasses.replace(four, flags=1)
    assert dataclasses.replace(udp, length=1480).encode(first)[4:6] == b"\x05\xc8"
    assert _code(lambda: dataclasses.replace(udp, length=11).encode(first)) == "malformed"
    assert _code(lambda: ICMP(128, 0, 0, b"", True, v6=True).encode()) == "malformed"
    frame = packets.Frame("sll", b"xy", _ipv4(17, b"data"), None)
    assert frame.encode()[:2] == b"xy"
    assert _code(dataclasses.replace(frame, link_header="xy").encode) == "malformed"


def test_the_readers_refuse_what_contradicts_the_packet():
    v4 = _ipv4(17, UDP(1, 2, 10, 0, b"ab", True).encode(_ipv4(17, b""))).encode()
    assert packets.read_ipv4(v4).checksum_ok
    cases = {
        "an IPv4 header under 20 octets": (lambda: packets.read_ipv4(v4[:19]), "truncated"),
        "an IPv4 header length of 4": (lambda: packets.read_ipv4(b"\x44" + v4[1:]), "malformed"),
        "IPv4 version 5": (lambda: packets.read_ipv4(b"\x55" + v4[1:]), "malformed"),
        "a total length under the header": (lambda: packets.read_ipv4(v4[:2] + b"\x00\x13" + v4[4:]), "malformed"),
        "a total length past the packet": (lambda: packets.read_ipv4(v4[:-1]), "truncated"),
        "a wrong IPv4 checksum, strictly": (lambda: packets.read_ipv4(v4[:10] + b"\x00\x00" + v4[12:], strict=True), "checksum"),
        "a UDP header under 8 octets": (lambda: packets.read_udp(b"\x00" * 7, packets.read_ipv4(v4)), "truncated"),
        "a UDP length of 7": (lambda: packets.read_udp(b"\x00\x01\x00\x02\x00\x07\x00\x00", packets.read_ipv4(v4)), "malformed"),
        "a UDP length past the payload": (lambda: packets.read_udp(b"\x00\x01\x00\x02\x00\x0b\x00\x00ab", packets.read_ipv4(v4)), "truncated"),
        "a UDP length under the payload": (lambda: packets.read_udp(b"\x00\x01\x00\x02\x00\x09\x00\x00ab", packets.read_ipv4(v4)), "malformed"),
        "a wrong UDP checksum, strictly": (lambda: packets.read_udp(b"\x00\x01\x00\x02\x00\x0a\x12\x34ab", packets.read_ipv4(v4), strict=True), "checksum"),
        "a TCP header under 20 octets": (lambda: packets.read_tcp(bytes(19), packets.read_ipv4(v4)), "truncated"),
        "a TCP data offset of 4": (lambda: packets.read_tcp(bytes(12) + b"\x40" + bytes(7), packets.read_ipv4(v4)), "malformed"),
        "a TCP data offset past the segment": (lambda: packets.read_tcp(bytes(12) + b"\x60" + bytes(7), packets.read_ipv4(v4)), "truncated"),
        "a TCP option past the options": (lambda: packets.read_tcp(bytes(12) + b"\x60" + bytes(7) + b"\x02\x08\x00\x00", packets.read_ipv4(v4)), "malformed"),
        "a TCP option of length 1": (lambda: packets.read_tcp(bytes(12) + b"\x60" + bytes(7) + b"\x08\x01\x00\x00", packets.read_ipv4(v4)), "malformed"),
        "an ICMP message under 4 octets": (lambda: packets.read_icmp(b"\x08\x00\x00", packets.read_ipv4(v4)), "truncated"),
        "an Ethernet frame under 14 octets": (lambda: packets.read_ethernet(bytes(13)), "truncated"),
        "an IEEE 802.3 length field": (lambda: packets.read_ethernet(bytes(12) + b"\x05\xdc"), "unsupported"),
        "three VLAN tags": (lambda: packets.read_ethernet(bytes(12) + b"\x81\x00\x00\x01" * 3 + b"\x08\x00"), "bound"),
        "a VLAN tag past the frame": (lambda: packets.read_ethernet(bytes(12) + b"\x81\x00\x00"), "truncated"),
        "an IP version of 0": (lambda: packets.read_ip(b"\x00" + v4[1:]), "malformed"),
    }  # fmt: skip
    for what, (action, code) in cases.items():
        assert _code(action) == code, what
    # a first fragment: the UDP length is the datagram's, and no checksum can be checked
    frag = packets.read_ipv4(
        _ipv4(17, b"\x00\x01\x00\x02\x05\xdc\x12\x34" + bytes(100), flags=1).encode()
    )
    first = packets.read_udp(frag.payload, frag)
    assert first.length == 1500 and first.checksum_ok is None
    assert (
        _code(lambda: packets.read_udp(b"\x00\x01\x00\x02\x00\x09\x00\x00ab", frag)) == "malformed"
    )
    later = _ipv4(17, b"\x00" * 16, frag_offset=185).encode()
    assert packets.read_ip(later)[2] == "a later fragment"
    # IPv6: the extension headers are walked, bounded; a jumbogram is unsupported
    hop = b"\x11\x00" + bytes(6)
    six = _ipv6(0, hop + UDP(1, 2, 10, 0, b"ab", True).encode(_ipv6(17, b"")))
    six.next_header = 0
    six.payload_length = 8 + 10
    octets = six.encode()
    read = packets.read_ipv6(octets)
    assert read.extensions == ((0, hop),) and read.upper == 17 and len(read.payload) == 10
    assert packets.read_ip(octets)[1].checksum_ok is True
    many = b"".join(b"\x00\x00" + bytes(6) for _ in range(packets.MAX_EXTENSION_HEADERS + 1))
    bounded = bytearray(octets[:40])
    bounded[4:6] = len(many).to_bytes(2, "big")
    assert _code(lambda: packets.read_ipv6(bytes(bounded) + many)) == "bound"
    past = bytearray(octets[:40])
    past[4:6] = (4).to_bytes(2, "big")
    assert _code(lambda: packets.read_ipv6(bytes(past) + b"\x11\x05\x00\x00")) == "truncated"
    jumbo = bytearray(octets[:40])
    jumbo[4:6], jumbo[6] = b"\x00\x00", 0
    assert _code(lambda: packets.read_ipv6(bytes(jumbo) + hop)) == "unsupported"
    assert _code(lambda: packets.read_ipv6(octets[:39])) == "truncated"
    assert _code(lambda: packets.read_ipv6(octets[:-1])) == "truncated"
    assert _code(lambda: packets.read_ipv6(b"\x50" + octets[1:])) == "malformed"
    # over IPv6 a UDP checksum of zero is no checksum at all, and wrong (RFC 8200 §8.1)
    udp6 = bytearray(UDP(1, 2, 10, 0, b"ab", True).encode(_ipv6(17, b"")))
    udp6[6:8] = b"\x00\x00"
    assert packets.read_udp(bytes(udp6), _ipv6(17, b"")).checksum_ok is False


# --- DNS ----------------------------------------------------------------------------------------


def _message() -> dns.Message:
    owner = dns.name("www.example.com")
    return dns.Message(
        0x1234,
        0x8180,
        [dns.Question(owner, dns.A, 1)],
        [
            dns.Record(owner, dns.CNAME, 1, 300, dns.name("web.Example.com").wire(), (dns.name("web.Example.com"),)),
            dns.Record(dns.name("web.example.com"), dns.A, 1, 60, bytes([192, 0, 2, 1]), (bytes([192, 0, 2, 1]),)),
        ],
        [
            dns.Record(dns.name("example.com"), dns.SOA, 1, 3600, b"", (dns.name("ns1.example.com"), dns.name("hostmaster.example.com"), 1, 2, 3, 4, 5)),
        ],
        [
            dns.Record(dns.name("example.com"), dns.MX, 1, 60, b"", (10, dns.name("mail.example.com"))),
            dns.Record(dns.name("_sip._udp.example.com"), dns.SRV, 1, 60, b"", (1, 2, 5060, dns.name("sip.example.com"))),
            dns.Record(dns.name("example.com"), dns.TXT, 1, 60, b"\x05hello\x00", (b"hello", b"")),
            dns.Record(dns.Name(()), dns.OPT, 1232, 0, b"", None),
        ],
    )  # fmt: skip


def test_dns_names_compress_and_every_pointer_moves_backwards():
    message = _message()
    compressed, plain = dns.write(message), dns.write(message, compress=False)
    assert len(compressed) < len(plain) and b"\xc0\x0c" in compressed
    for octets in (compressed, plain):
        again = dns.read(octets)
        assert again.questions == message.questions
        assert [
            (r.name, r.rtype, r.ttl, r.fields)
            for r in again.answers + again.authority + again.additional
        ] == [
            (r.name, r.rtype, r.ttl, r.fields)
            for r in message.answers + message.authority + message.additional
        ]
    # the CNAME's target is compressed, the SRV's is not (RFC 3597 §4); both read back expanded
    srv_at = compressed.index(b"\x00\x21\x00\x01")
    assert b"\x03sip\x07example\x03com\x00" in compressed[srv_at:]
    header = bytes.fromhex("123401000001000000000000")
    q = b"\x00\x01\x00\x01"
    refusals = {
        "a pointer to itself": (header + b"\xc0\x0c" + q, "pointer"),
        "a forward pointer": (header + b"\xc0\x10" + q + b"\x01a\x00", "pointer"),
        "a pointer back into its own run": (header + b"\x01a\xc0\x0c" + q, "pointer"),
        "label type 0x40": (header + b"\x41a\x00" + q, "label-type"),
        "label type 0x80": (header + b"\x81a\x00" + q, "label-type"),
        "a 256-octet name": (header + (b"\x3f" + b"a" * 63) * 4 + b"\x00" + q, "name-too-long"),
        "a name past the message": (header + b"\x05ab", "truncated"),
        "a pointer cut in two": (header + b"\xc0", "truncated"),
    }
    for what, (data, code) in refusals.items():
        assert _code(lambda data=data: dns.read(data)) == code, what
    assert _code(lambda: dns.read_name(header + b"\xc0", 12)) == "truncated"
    # the longest legal name: 255 octets, and a chain of backward pointers to it
    longest = (b"\x3f" + b"a" * 63) * 3 + b"\x3d" + b"a" * 61 + b"\x00"
    assert len(longest) == 255
    two = bytes.fromhex("123401000002000000000000") + longest + q + b"\xc0\x0c" + q
    assert dns.read(two).questions[1].name == dns.read(two).questions[0].name
    # a chain of backward pointers is bounded too: no name needs more jumps than it has labels
    chain = (
        bytes(12)
        + b"\x00"
        + b"".join(
            (0xC000 | (12 if i == 0 else 13 + 2 * (i - 1))).to_bytes(2, "big") for i in range(200)
        )
    )
    assert dns.read_name(chain, 13)[0] == dns.Name(())
    assert _code(lambda: dns.read_name(chain, len(chain) - 2)) == "pointer"
    assert _code(lambda: dns.name("a" * 64)) == "label-too-long"
    assert _code(lambda: dns.name(".".join(["a" * 63] * 4))) == "name-too-long"
    assert (
        _code(
            lambda: (
                dns.Name((b"a" * 64,)).wire()
                and dns.write(
                    dns.Message(1, 0, [dns.Question(dns.Name((b"a" * 64,)), 1, 1)], [], [], [])
                )
            )
        )
        == "label-too-long"
    )
    # names compare ASCII case-insensitively, and only that (RFC 4343)
    assert dns.name("WWW.Example.COM") == dns.name("www.example.com")
    assert dns.Name(("é".encode(),)) != dns.Name(("É".encode(),))
    assert dns.Name((b"a.b", b"c d", b"\x01")).text() == "a\\.b.c\\ d.\\001."
    assert dns.Name(()).text() == "."


def test_dns_records_read_their_rdata_and_refuse_what_does_not_fit():
    def one(rtype: int, rdata: bytes, *, section: int = 1, name: bytes = b"\x00") -> bytes:
        counts = [0, 0, 0, 0]
        counts[section] = 1
        head = bytes.fromhex("12348180") + b"".join(c.to_bytes(2, "big") for c in counts)
        return (
            head
            + name
            + rtype.to_bytes(2, "big")
            + b"\x00\x01"
            + bytes(4)
            + len(rdata).to_bytes(2, "big")
            + rdata
        )

    assert dns.read(one(dns.AAAA, bytes(16))).answers[0].fields == (bytes(16),)
    assert dns.read(one(99, b"opaque")).answers[0].fields is None
    cases = {
        "an A record of 5 octets": (one(dns.A, bytes(5)), "malformed"),
        "an AAAA record of 15 octets": (one(dns.AAAA, bytes(15)), "malformed"),
        "an MX record with an octet after its name": (
            one(dns.MX, b"\x00\x0a\x00\x01"),
            "malformed",
        ),
        "an MX record cut inside its preference": (one(dns.MX, b"\x00"), "malformed"),
        "an MX name past its RDATA": (one(dns.MX, b"\x00\x0a\x01") + b"a\x00", "malformed"),
        "a TXT string past its RDATA": (one(dns.TXT, b"\x05abc"), "malformed"),
        "a TXT record with no string": (one(dns.TXT, b""), "malformed"),
        "RDATA past the message": (one(dns.A, bytes(4))[:-1], "truncated"),
        "an OPT record in the answers": (one(dns.OPT, b""), "malformed"),
        "an OPT record not at the root": (
            one(dns.OPT, b"", section=3, name=b"\x01a\x00"),
            "malformed",
        ),
        "an octet after the last record": (one(dns.A, bytes(4)) + b"\x00", "trailing"),
        "counts past the message": (bytes.fromhex("123401000005000000000000"), "truncated"),
        "a header under 12 octets": (bytes(11), "truncated"),
    }
    for what, (data, code) in cases.items():
        assert _code(lambda data=data: dns.read(data)) == code, what
    two_opts = one(dns.OPT, b"", section=3)
    two_opts = two_opts[:10] + b"\x00\x02" + two_opts[12:] + two_opts[12:]
    assert _code(lambda: dns.read(two_opts)) == "malformed"
    # RFC 1035 §4.2.2's framing over TCP: whole messages, and the octets of the next one
    message = dns.write(_message())
    stream = len(message).to_bytes(2, "big") + message + b"\x00\x40\x12"
    read, rest = dns.read_tcp(stream)
    assert len(read) == 1 and read[0].ident == 0x1234 and rest == b"\x00\x40\x12"


# --- capture files --------------------------------------------------------------------------------


def _pcap(link: int, records, *, little=True, nano=False) -> bytes:
    end = "<" if little else ">"
    magic = 0xA1B23C4D if nano else 0xA1B2C3D4
    out = struct.pack(end + "IHHiIII", magic, 2, 4, 0, 0, 65535, link)
    for data in records:
        out += struct.pack(end + "IIII", 1, 2, len(data), len(data)) + data
    return out


def _block(kind: int, body: bytes) -> bytes:
    size = 12 + len(body)
    return struct.pack("<II", kind, size) + body + struct.pack("<I", size)


def test_a_dns_message_that_its_reader_would_refuse_is_not_written():
    n, root = dns.name("a.example"), dns.Name(())
    question, record = dns.Question(n, dns.A, 1), dns.Record(n, dns.MX, 1, 60, b"", (5, n))
    message = dns.Message(7, 0x8180, [question], [record], [], [])
    assert dns.read(dns.write(message)).answers[0].fields == (5, n)
    replaced = dataclasses.replace
    for value in _OF_ANOTHER_KIND:
        records = [replaced(record, **{k: value}) for k in ("name", "rtype", "rclass", "ttl")]
        records += [
            replaced(record, fields=v) for v in (value, (5, value), (value, n), (5,), (5, n, n))
        ]
        asked = [
            replaced(question, **{field.name: value}) for field in dataclasses.fields(question)
        ]
        asked += [replaced(question, name=dns.Name(value))]
        if not isinstance(value, bytes):
            asked += [replaced(question, name=dns.Name((value,)))]
            records += [dns.Record(n, 999, 1, 0, value)]
        wrong = [replaced(message, **{field.name: value}) for field in dataclasses.fields(message)]
        wrong += [replaced(message, questions=[q]) for q in asked]
        wrong += [replaced(message, answers=[r]) for r in records]
        for m in wrong:
            assert _code(lambda m=m: dns.write(m)) == "malformed", ascii(m)[:300]
    text, opt = dns.Record(n, dns.TXT, 1, 0, b"\x03abc"), dns.Record(root, dns.OPT, 4096, 0, b"")
    for right in (
        dict(answers=[text]),
        dict(additional=[opt]),
        dict(
            answers=[dns.Record(n, dns.MX, 1, 0, b"\0\5" + n.wire())]
        ),  # its fields read from its RDATA
    ):
        assert dns.read(dns.write(replaced(message, **right)))
    for wrong in (
        dict(answers=[dns.Record(n, dns.A, 1, 0, b"abc")]),
        dict(answers=[dns.Record(n, dns.AAAA, 1, 0, bytes(15))]),
        dict(answers=[replaced(text, rdata=b"\x04abc")]),
        dict(answers=[replaced(text, rdata=b"")]),
        dict(answers=[dns.Record(n, dns.MX, 1, 0, b"\0\5" + n.wire() + b"x")]),
        dict(additional=[opt, opt]),
        dict(additional=[replaced(opt, name=n)]),
        dict(answers=[opt]),
        dict(authority=[opt]),
    ):
        assert _code(lambda w=wrong: dns.write(replaced(message, **w))) == "malformed", wrong


def test_capture_files_are_read_within_their_bounds():
    ip = _ipv4(17, UDP(1, 53, 10, 0, b"ab", True).encode(_ipv4(17, b""))).encode()
    eth = packets.Ethernet(b"\x02" * 6, b"\x04" * 6, 0x0800).encode(ip)
    for little in (True, False):
        for nano in (True, False):
            records = pcap.read(_pcap(pcap.LINK_ETHERNET, [eth, eth], little=little, nano=nano))
            assert [r.data for r in records] == [eth, eth]
    links = {
        pcap.LINK_ETHERNET: eth,
        pcap.LINK_SLL: bytes(14) + b"\x08\x00" + ip,
        pcap.LINK_SLL2: b"\x08\x00" + bytes(18) + ip,
        pcap.LINK_NULL: b"\x02\x00\x00\x00" + ip,
        pcap.LINK_RAW: ip,
        pcap.LINK_IPV4: ip,
    }
    for link, data in links.items():
        frame = pcap.decode(pcap.Record(link, data, len(data)))
        assert isinstance(frame.transport, UDP) and frame.transport.checksum_ok, link
        assert frame.encode() == data, link
    assert _code(lambda: pcap.decode(pcap.Record(9999, ip, len(ip)))) == "unsupported"
    arp = packets.Ethernet(b"\x02" * 6, b"\x04" * 6, 0x0806).encode(bytes(28))
    assert pcap.decode(pcap.Record(1, arp, len(arp))).stopped == "EtherType 0x0806"
    # pcapng: a section, an interface, an enhanced and a simple packet
    shb = _block(0x0A0D0D0A, b"\x4d\x3c\x2b\x1a\x01\x00\x00\x00" + b"\xff" * 8)
    idb = _block(1, struct.pack("<HHI", 1, 0, 65535))
    pad = eth + bytes(-len(eth) % 4)
    epb = _block(6, struct.pack("<IIIII", 0, 0, 0, len(eth), len(eth)) + pad)
    spb = _block(3, struct.pack("<I", len(eth)) + pad)
    assert [r.data for r in pcap.read(shb + idb + epb + spb)] == [eth, eth]
    refusals = {
        "a file of three octets": b"\xd4\xc3\xb2",
        "no format's magic": b"\x00\x00\x00\x00" + bytes(20),
        "a pcap header under 24 octets": b"\xd4\xc3\xb2\xa1" + bytes(10),
        "a record header past the file": _pcap(1, [eth])[: -len(eth) - 4],
        "a record past the file": _pcap(1, [eth])[:-1],
        "a record past the bound": _pcap(1, [bytes(pcap.MAX_RECORD + 1)]),
        "a block whose lengths differ": shb[:-4] + struct.pack("<I", 99),
        "a block of 13 octets": shb + b"\x02\x00\x00\x00\x0d\x00\x00\x00\x00\x0d\x00\x00\x00",
        "a simple packet before any interface": shb + spb,
        "an interface description of 4 octets": shb + _block(1, bytes(4)),
        "a byte-order magic of neither order": _block(0x0A0D0D0A, b"\x00" * 16),
        "a packet on no interface": shb + epb,
        "a packet past its block": shb
        + idb
        + _block(6, struct.pack("<IIIII", 0, 0, 0, 999, 999) + pad),
    }
    for what, data in refusals.items():
        assert _code(lambda data=data: pcap.read(data)) == "capture", what


# --- the gate and CI ------------------------------------------------------------------------------


def test_the_gate_holds_its_vectors_and_refusals():
    if not os.path.isfile(_GATE):
        return  # the gate is the repository's, not the package's
    spec = importlib.util.spec_from_file_location("bcir_net_gate", _GATE)
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    g = gate.Gate()
    gate._vectors(g)
    gate._negatives(g)
    assert g.findings == [], g.findings
    assert (
        g.counts["checksum-vectors"] == 3
        and g.counts["refused-negatives"] == gate.FLOORS["refused-negatives"]
    )
    # the gate's own predicate: an acceptance, a crash and a wrong code are each a finding
    g.refuse("x", "truncated", lambda: None)
    g.refuse("y", "truncated", lambda: 1 / 0)
    g.refuse("z", "truncated", lambda: dns.read(b"\x00" * 12 + b"\xc0\x0c"))
    assert len(g.findings) == 3


def test_ci_runs_the_capture_gate():
    ci = os.path.join(_ROOT, ".github", "workflows", "ci.yml")
    if not os.path.isfile(ci):
        return
    with open(ci, encoding="utf-8") as fh:
        text = fh.read()
    job = text[text.index("  net-captures:") :]
    end = job.find("\n  mlir-rail-validate:")
    job = job if end < 0 else job[:end]
    assert "tools/net/captures.py --fetch build/net-sources" in job
    assert "tools/net/captures.py --run build/net-sources" in job
    assert "--require-comparators" in job and "dpkt==1.9.8" in job and "dnspython==2.7.0" in job

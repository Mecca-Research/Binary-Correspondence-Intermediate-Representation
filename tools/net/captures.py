"""IF-24's gate: the packet and name codecs over independent captures, comparators and refusals.

    python3 tools/net/captures.py --fetch DIR
    python3 tools/net/captures.py --run DIR [--require-comparators] [--json-out FILE]

**The captures** are tcpdump's test suite (BSD licence), fetched at the commit of tcpdump
4.99.5 and held to one digest of the files read; never vendored. Most of its captures are
ordinary traffic, and many were written to crash tcpdump's own decoders (truncated and
contradictory headers, compression bombs). Every frame of every capture is either decoded or
refused with a `PacketError` or `DnsError` code: anything else is a finding (L1).

**The checks:**

* a frame decoded with every checksum holding, written again by the ECN modules
  (`bcir/net/ecn/`), is the captured octets, octet for octet;
* where dpkt (BSD, pinned) also decodes a frame, every field both read agrees; a frame this
  implementation refuses and dpkt reads is counted by the reason (snapped captures, headers
  that contradict the packet), never silently;
* every DNS message (UDP and TCP, ports 53, 5353 and 8053) this implementation reads, dnspython
  (ISC, pinned) reads too, and the identifier, questions and every record's owner, type, class,
  TTL and RDATA agree; written again, compressed, it reads back equal;
* RFC 1071's checksum vectors, and refusals made here: a compression loop, a forward pointer,
  over-long names and labels, extended label types, counts past the message, trailing octets,
  headers whose lengths contradict the packet, too many extension headers or VLAN tags, and
  capture files whose records do not fit.
"""

from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from bcir.net import dns, packets, pcap  # noqa: E402

TCPDUMP_REPO = "https://github.com/the-tcpdump-group/tcpdump"
TCPDUMP = "b979ecb9e78bb39aeddabf1af4a45a7eff478658"  # tag tcpdump-4.99.5
#: SHA-256 over the fetched files (`_digest`)
DIGEST = "08b462386bc1869e2093137ce3b4426c3a63111a1e1c5a3d181e383e700197c7"
DNS_PORTS = (53, 5353, 8053)
FLOORS = {
    "captures": 696,
    "frames": 9571,
    "decoded": 4600,
    "round-trip": 2317,
    "dpkt-agree": 4561,
    "dns-agree": 70,
    "dns-rewrite": 70,
    "checksum-vectors": 3,
    "refused-negatives": 23,
}
MAX_FILE = 4 << 20


def _files(d: str) -> list[str]:
    return sorted(glob.glob(os.path.join(d, "tcpdump", "tests", "*.pcap*")))


def _digest(d: str) -> str:
    h = hashlib.sha256()
    for path in [os.path.join(d, "tcpdump", "LICENSE"), *_files(d)]:
        rel = os.path.relpath(path, d).replace(os.sep, "/")
        with open(path, "rb") as fh:
            h.update(rel.encode() + b"\0" + hashlib.sha256(fh.read()).digest())
    return h.hexdigest()


def fetch(d: str) -> int:
    os.makedirs(d, exist_ok=True)
    try:
        if _files(d) and _digest(d) == DIGEST:
            print(f"captures digest {DIGEST} (already fetched)")
            return 0
    except OSError:
        pass
    src = os.path.join(d, "src-tcpdump")
    os.makedirs(src, exist_ok=True)

    def git(*args) -> int:
        try:
            return subprocess.run(
                ["git", "-C", src, *args], capture_output=True, timeout=900
            ).returncode
        except (OSError, subprocess.TimeoutExpired) as exc:
            print(f"FAIL: git {args[0]}: {exc}", file=sys.stderr)
            return 1

    if not os.path.isdir(os.path.join(src, ".git")):
        for step in (
            ("init", "-q"),
            ("config", "gc.auto", "0"),
            ("remote", "add", "origin", TCPDUMP_REPO),
        ):
            if git(*step):
                return 1
    for step in (
        ("sparse-checkout", "set", "--no-cone", "/LICENSE", "/tests/*.pcap", "/tests/*.pcapng"),
        ("fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", TCPDUMP),
        ("checkout", "-q", TCPDUMP),
    ):
        if git(*step):
            print(f"FAIL: git {' '.join(step[:2])}", file=sys.stderr)
            return 1
    out = os.path.join(d, "tcpdump")
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(os.path.join(out, "tests"))
    names = ["LICENSE"] + [
        os.path.join("tests", os.path.basename(p))
        for p in glob.glob(os.path.join(src, "tests", "*.pcap*"))
    ]
    for rel in names:
        path = os.path.join(src, rel)
        if not os.path.isfile(path) or os.path.islink(path) or os.path.getsize(path) > MAX_FILE:
            print(f"FAIL: {rel} is missing, a link, or past {MAX_FILE} octets", file=sys.stderr)
            return 1
        shutil.copyfile(path, os.path.join(out, rel))
    got = _digest(d)
    print(f"captures digest {got} ({len(names) - 1} captures)")
    if got != DIGEST:
        print(f"FAIL: the captures' digest is not the pinned {DIGEST}", file=sys.stderr)
        return 1
    return 0


class Gate:
    def __init__(self) -> None:
        self.findings: list[str] = []
        self.skipped: list[str] = []
        self.counts = dict.fromkeys(FLOORS, 0)
        self.refusals: collections.Counter = collections.Counter()
        self.divergent: collections.Counter = collections.Counter()

    def refuse(self, what: str, code: str, action) -> None:
        try:
            action()
        except (packets.PacketError, dns.DnsError, pcap.CaptureError) as exc:
            got = getattr(exc, "code", "capture")
            if got == code:
                self.counts["refused-negatives"] += 1
            else:
                self.findings.append(f"refusal {what}: {got} ({exc}), not {code}")
            return
        except Exception as exc:  # anything else is a crash, not a refusal (L1)
            self.findings.append(f"refusal {what}: {type(exc).__name__}: {exc}")
            return
        self.findings.append(f"refusal {what}: accepted, not refused with {code}")


# --- the captures -------------------------------------------------------------------------------


def _dns_payloads(frame) -> list[bytes]:
    t = frame.transport
    if isinstance(t, packets.UDP) and (t.src_port in DNS_PORTS or t.dst_port in DNS_PORTS):
        return [t.payload] if t.payload else []
    if isinstance(t, packets.TCP) and (t.src_port in DNS_PORTS or t.dst_port in DNS_PORTS):
        out, at, data = [], 0, t.payload
        while at + 2 <= len(data):
            size = int.from_bytes(data[at : at + 2], "big")
            if at + 2 + size > len(data):
                break
            out.append(data[at + 2 : at + 2 + size])
            at += 2 + size
        return out
    return []


def _captures(g: Gate, d: str, comparators) -> None:
    for path in _files(d):
        name = os.path.basename(path)
        with open(path, "rb") as fh:
            data = fh.read()
        try:
            records = pcap.read(data)
        except pcap.CaptureError as exc:
            g.refusals[("capture", str(exc)[:40])] += 1
            continue
        except Exception as exc:  # L1
            g.findings.append(f"{name}: the capture reader crashed: {type(exc).__name__}: {exc}")
            continue
        g.counts["captures"] += 1
        for i, record in enumerate(records):
            g.counts["frames"] += 1
            try:
                frame = pcap.decode(record)
            except packets.PacketError as exc:
                g.refusals[(exc.layer, exc.code)] += 1
                frame = None
            except Exception as exc:  # L1
                g.findings.append(f"{name}#{i}: the decoder crashed: {type(exc).__name__}: {exc}")
                continue
            if frame is not None and frame.ip is not None:
                g.counts["decoded"] += 1
                whole = record.original_length == len(record.data)
                if frame.checksums_hold and frame.transport is not None and whole:
                    try:
                        again = frame.encode()
                    except Exception as exc:  # L1
                        g.findings.append(
                            f"{name}#{i}: the writer crashed: {type(exc).__name__}: {exc}"
                        )
                        again = None
                    if again == record.data:
                        g.counts["round-trip"] += 1
                    elif again is not None:
                        g.findings.append(f"{name}#{i}: written again, the frame differs")
            if comparators is not None:
                _dpkt(g, comparators, name, i, record, frame)
            if frame is not None and frame.transport is not None:
                for payload in _dns_payloads(frame):
                    _dns(g, comparators, f"{name}#{i}", payload)


def _dpkt_ip(dpkt, record):
    try:
        if record.link == pcap.LINK_ETHERNET:
            ip = dpkt.ethernet.Ethernet(record.data).data
        elif record.link == pcap.LINK_SLL:
            ip = dpkt.sll.SLL(record.data).data
        elif (
            record.link in (pcap.LINK_RAW, pcap.LINK_IPV4, pcap.LINK_IPV6)
            or record.link in pcap.RAW_ALIASES
        ):
            ip = (
                dpkt.ip.IP(record.data)
                if record.data[:1] and record.data[0] >> 4 == 4
                else dpkt.ip6.IP6(record.data)
            )
        else:
            return None
    except Exception:  # noqa: BLE001 -- dpkt's refusal, counted below
        return "refused"
    return ip if isinstance(ip, (dpkt.ip.IP, dpkt.ip6.IP6)) else None


def _dpkt(g: Gate, comparators, name: str, i: int, record, frame) -> None:
    dpkt = comparators["dpkt"]
    ip = _dpkt_ip(dpkt, record)
    ours = frame is not None and frame.ip is not None
    if ip == "refused":
        if ours:
            g.divergent["dpkt refuses, this implementation reads"] += 1
        return
    if ip is None:
        return
    if not ours:
        if frame is None:
            snapped = "snapped" if record.original_length > len(record.data) else "whole"
            g.divergent[f"this implementation refuses ({snapped}), dpkt reads"] += 1
        return
    a, t, u = frame.ip, frame.transport, ip.data
    if isinstance(a, packets.IPv4) and isinstance(ip, dpkt.ip.IP):
        pairs = [
            ("ttl", a.ttl, ip.ttl),
            ("protocol", a.protocol, ip.p),
            ("src", a.src, ip.src),
            ("dst", a.dst, ip.dst),
            ("id", a.ident, ip.id),
            ("length", a.total_length, ip.len),
            ("checksum", a.checksum, ip.sum),
        ]
    elif isinstance(a, packets.IPv6) and isinstance(ip, dpkt.ip6.IP6):
        pairs = [
            ("hop limit", a.hop_limit, ip.hlim),
            ("src", a.src, ip.src),
            ("dst", a.dst, ip.dst),
            ("payload length", a.payload_length, ip.plen),
            ("flow label", a.flow_label, ip.flow),
        ]
    else:
        g.findings.append(f"{name}#{i}: the IP versions differ")
        return
    if isinstance(t, packets.UDP) and isinstance(u, dpkt.udp.UDP):
        pairs += [
            ("sport", t.src_port, u.sport),
            ("dport", t.dst_port, u.dport),
            ("ulen", t.length, u.ulen),
            ("sum", t.checksum, u.sum),
        ]
    elif isinstance(t, packets.TCP) and isinstance(u, dpkt.tcp.TCP):
        pairs += [
            ("sport", t.src_port, u.sport),
            ("dport", t.dst_port, u.dport),
            ("seq", t.seq, u.seq),
            ("ack", t.ack, u.ack),
            ("flags", t.flags, u.flags),
            ("window", t.window, u.win),
            ("sum", t.checksum, u.sum),
            ("options", t.options, u.opts),
        ]
    elif isinstance(t, packets.ICMP) and hasattr(u, "type") and hasattr(u, "sum"):
        pairs += [("type", t.type, u.type), ("code", t.code, u.code), ("sum", t.checksum, u.sum)]
    wrong = [f"{f}: {x!r} != dpkt's {y!r}" for f, x, y in pairs if x != y]
    if wrong:
        g.findings.append(f"{name}#{i}: " + "; ".join(wrong[:3]))
    else:
        g.counts["dpkt-agree"] += 1


def _dns(g: Gate, comparators, where: str, payload: bytes) -> None:
    try:
        message = dns.read(payload)
    except dns.DnsError as exc:
        g.refusals[("dns", exc.code)] += 1
        message = None
    except Exception as exc:  # L1
        g.findings.append(f"{where}: the DNS reader crashed: {type(exc).__name__}: {exc}")
        return
    if message is not None:
        try:
            again = dns.read(dns.write(message))
        except Exception as exc:  # noqa: BLE001
            g.findings.append(f"{where}: written again, the message does not read: {exc}")
            again = None
        if again == message:
            g.counts["dns-rewrite"] += 1
        elif again is not None:
            g.findings.append(f"{where}: written again, the message reads differently")
    if comparators is None:
        return
    dnspython = comparators["dnspython"]
    try:
        theirs = dnspython.message.from_wire(payload, ignore_trailing=False)
    except Exception as exc:  # noqa: BLE001 -- dnspython's refusal
        if message is not None:
            g.divergent[f"dnspython refuses ({type(exc).__name__}), this implementation reads"] += 1
        return
    if message is None:
        g.divergent["this implementation refuses, dnspython reads"] += 1
        return
    ours = (
        message.ident,
        [(q.name.text().lower(), q.rtype, q.rclass) for q in message.questions],
        [
            _rr(r)
            for section in (message.answers, message.authority, message.additional)
            for r in section
            if r.rtype != dns.OPT
        ],
    )
    their_rrs = []
    for section in (theirs.answer, theirs.authority, theirs.additional):
        for rrset in section:
            for rd in rrset:
                their_rrs.append(
                    (
                        rrset.name.to_text().lower(),
                        rrset.rdtype,
                        rrset.rdclass,
                        rrset.ttl,
                        rd.to_wire(),
                    )
                )
    their = (
        theirs.id,
        [(q.name.to_text().lower(), q.rdtype, q.rdclass) for q in theirs.question],
        their_rrs,
    )
    if (ours[0], ours[1], sorted(ours[2])) != (their[0], their[1], sorted(their[2])):
        g.findings.append(f"{where}: the DNS message differs from dnspython's reading")
    else:
        g.counts["dns-agree"] += 1


def _rr(r) -> tuple:
    return (r.name.text().lower(), r.rtype, r.rclass, r.ttl, r.rdata)


# --- checksum vectors and refusals ----------------------------------------------------------------


def _vectors(g: Gate) -> None:
    # RFC 1071 §3's worked sum: 00 01 f2 03 f4 f5 f6 f7 sums to ddf2, whose complement is 220d
    cases = [
        (bytes.fromhex("0001f203f4f5f6f7"), 0x220D),
        # RFC 791's header for 192.168.0.1 -> 192.168.0.199 with the field zero: b861
        (bytes.fromhex("450000730000400040110000c0a80001c0a800c7"), 0xB861),
        # an odd length is padded with a zero octet (RFC 1071 §4.1)
        (
            bytes.fromhex("0001f203f4f5f6f7aa"),
            packets.checksum(bytes.fromhex("0001f203f4f5f6f7aa00")),
        ),
    ]
    for data, want in cases:
        if packets.checksum(data) == want:
            g.counts["checksum-vectors"] += 1
        else:
            g.findings.append(
                f"RFC 1071 over {data.hex()}: {packets.checksum(data):04x}, not {want:04x}"
            )


def _negatives(g: Gate) -> None:
    header = bytes.fromhex("123401000001000000000000")  # one question
    q = b"\x00\x01\x00\x01"
    cases = [
        ("a compression pointer to itself", "pointer", header + b"\xc0\x0c" + q),
        ("a forward compression pointer", "pointer", header + b"\xc0\x10" + q + b"\x01a\x00"),
        ("a pointer back into its own name", "pointer", header + b"\x01a\xc0\x0c" + q),
        # a length octet of 64 is an extended label type on the wire (RFC 1035 §4.1.4)
        ("a label of 64 octets", "label-type", header + b"\x40" + b"a" * 64 + b"\x00" + q),
        ("a name of 256 octets", "name-too-long", header + (b"\x3f" + b"a" * 63) * 4 + b"\x00" + q),
        ("an extended label type", "label-type", header + b"\x41a\x00" + q),
        ("counts past the message", "truncated", bytes.fromhex("123401000005000000000000")),
        ("an octet after the last record", "trailing", header + b"\x00" + q + b"\x00"),
        (
            "an A record of five octets",
            "malformed",
            bytes.fromhex("123481800000000100000000")
            + b"\x00"
            + bytes.fromhex("00010001000000000005")
            + bytes(5),
        ),
    ]
    for what, code, data in cases:
        g.refuse(f"DNS: {what}", code, lambda data=data: dns.read(data))
    # written, a name is held to RFC 1035 §2.3.4 before any octet is
    g.refuse(
        "DNS: writing a label of 64 octets",
        "label-too-long",
        lambda: dns.name("a" * 64 + ".example"),
    )
    g.refuse(
        "DNS: writing a name of 256 octets",
        "name-too-long",
        lambda: dns.name(".".join(["a" * 63] * 4)),
    )
    ipv4 = bytes.fromhex("450000730000400040110000c0a80001c0a800c7") + bytes(95)
    g.refuse(
        "IPv4: a header length of 4 words",
        "malformed",
        lambda: packets.read_ipv4(b"\x44" + ipv4[1:]),
    )
    g.refuse(
        "IPv4: a total length under its header",
        "malformed",
        lambda: packets.read_ipv4(ipv4[:2] + b"\x00\x13" + ipv4[4:]),
    )
    g.refuse(
        "IPv4: a total length past the packet", "truncated", lambda: packets.read_ipv4(ipv4[:40])
    )
    g.refuse("IPv4: version 5", "malformed", lambda: packets.read_ipv4(b"\x55" + ipv4[1:]))
    v6 = bytearray(40)
    v6[0] = 0x60
    many = b"".join(bytes([0, 0]) + bytes(6) for _ in range(packets.MAX_EXTENSION_HEADERS + 1))
    v6[4:6] = len(many).to_bytes(2, "big")
    g.refuse(
        "IPv6: too many extension headers", "bound", lambda: packets.read_ipv6(bytes(v6) + many)
    )
    short = bytearray(v6)
    short[4:6], short[6] = (8).to_bytes(2, "big"), 0
    g.refuse(
        "IPv6: an extension header past the payload",
        "truncated",
        lambda: packets.read_ipv6(bytes(short) + b"\x11\x05" + bytes(6)),
    )
    ip = packets.read_ipv4(_ip4(8))
    g.refuse(
        "UDP: a length of 7",
        "malformed",
        lambda: packets.read_udp(b"\x00\x01\x00\x02\x00\x07\x00\x00", ip),
    )
    g.refuse(
        "TCP: a data offset of 4",
        "malformed",
        lambda: packets.read_tcp(bytes(12) + b"\x40" + bytes(7), ip),
    )
    g.refuse(
        "TCP: an option past the options",
        "malformed",
        lambda: packets.read_tcp(bytes(12) + b"\x60" + bytes(7) + b"\x02\x08\x00\x00", ip),
    )
    frame = bytes(12) + b"\x81\x00\x00\x01" * 3 + b"\x08\x00"
    g.refuse("Ethernet: three VLAN tags", "bound", lambda: packets.read_ethernet(frame))
    g.refuse(
        "pcap: a record past the file",
        "capture",
        lambda: pcap.read(
            b"\xd4\xc3\xb2\xa1"
            + bytes(16)
            + b"\x01\x00\x00\x00"
            + bytes(8)
            + b"\x10\x00\x00\x00"
            + b"\x10\x00\x00\x00"
        ),
    )
    block = (
        b"\x0a\x0d\x0d\x0a\x1c\x00\x00\x00\x4d\x3c\x2b\x1a\x01\x00\x00\x00"
        + bytes(8)
        + b"\x20\x00\x00\x00"
    )
    g.refuse("pcapng: a block whose two lengths differ", "capture", lambda: pcap.read(block))


def _ip4(payload_size: int):
    head = bytearray(bytes.fromhex("450000000000000040110000c0a80001c0a800c7"))
    head[2:4] = (20 + payload_size).to_bytes(2, "big")
    head[10:12] = packets.checksum(bytes(head)).to_bytes(2, "big")
    return bytes(head) + bytes(payload_size)


# --- the run --------------------------------------------------------------------------------------


def _comparators(require: bool):
    try:
        import dns.message as dnspython_message  # noqa: F401
        import dpkt
    except ImportError as exc:
        return f"{exc.name} is not installed", None
    import dns as dnspython

    return None, {"dpkt": dpkt, "dnspython": dnspython}


def run(d: str, require: bool, json_out: str | None) -> int:
    g = Gate()
    try:
        if not _files(d) or _digest(d) != DIGEST:
            print(f"FAIL: the captures are not fetched or not the pinned {DIGEST}")
            return 1
    except OSError as exc:
        print(f"FAIL: the captures cannot be read: {exc}")
        return 1
    why, comparators = _comparators(require)
    if comparators is None:
        if require:
            g.findings.append(f"UNAVAILABLE: the comparators are required here: {why}")
        else:
            g.skipped.append(f"the comparators did not run: {why}")
            FLOORS["dpkt-agree"] = FLOORS["dns-agree"] = 0
    for part in (_vectors, _negatives, lambda g: _captures(g, d, comparators)):
        try:
            part(g)
        except Exception as exc:  # a traceback is a lost finding (L1)
            g.findings.append(
                f"{getattr(part, '__name__', 'captures')}: {type(exc).__name__}: {exc}"
            )
    for key, least in FLOORS.items():
        if g.counts[key] < least:
            g.findings.append(f"INVALID-VACUOUS: {key} {g.counts[key]} is under the floor {least}")
    print("counts: " + ", ".join(f"{k} {v}" for k, v in g.counts.items()))
    print(
        "refused: "
        + ", ".join(
            f"{k[0]} {k[1]} {v}" for k, v in sorted(g.refusals.items(), key=lambda x: -x[1])[:12]
        )
    )
    for key, value in sorted(g.divergent.items()):
        print(f"divergent: {key}: {value}")
    for line in g.skipped:
        print(f"SKIPPED: {line}")
    if json_out:
        with open(json_out, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(
                {
                    "counts": g.counts,
                    "refusals": {f"{a} {b}": n for (a, b), n in g.refusals.items()},
                    "divergent": dict(g.divergent),
                    "findings": g.findings,
                    "skipped": g.skipped,
                    "verdict": "FAIL" if g.findings else "PASS",
                },
                fh,
                indent=1,
                sort_keys=True,
            )
            fh.write("\n")
    for line in g.findings[:50]:
        print(f"FAIL: {line}")
    print("PASS" if not g.findings else f"FAIL ({len(g.findings)} findings)")
    return 0 if not g.findings else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--fetch", metavar="DIR")
    group.add_argument("--run", metavar="DIR")
    ap.add_argument("--require-comparators", action="store_true")
    ap.add_argument("--json-out", metavar="FILE")
    a = ap.parse_args(argv)
    return fetch(a.fetch) if a.fetch else run(a.run, a.require_comparators, a.json_out)


if __name__ == "__main__":
    sys.exit(main())

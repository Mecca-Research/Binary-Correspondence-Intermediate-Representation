"""IF-13: BCIR's codec against an independent CSN.1 implementation's published results (SI-11).

osmo-pcu, the Osmocom project's GPRS packet control unit, carries its own CSN.1 codec for TS 44.060
-- hand-written description tables, after Wireshark's -- and a test that decodes real RLC/MAC
control blocks and MS Radio Access Capability values (`tests/rlcmac/RLCMACTest.cpp`), with what its
decoder returned and every field it decoded recorded beside it (`RLCMACTest.ok`, `RLCMACTest.err`).
Those three files, from a pinned commit, are the oracle here: nothing of osmo-pcu is built or run.
They are GPL-2.0-or-later and fetched, never vendored; BCIR reads them as data.

For each vector, BCIR decodes the block from TS 44.060 and TS 24.008 as `corpus` reads them, and
the two decoders are compared on

* the verdict: osmo-pcu's return code (an error is a negative code), against BCIR's decode -- a
  refusal, or a parse through one of TS 44.060 11.1.3.1's generic error labels, is BCIR's error; a
  part set aside by 'Ignore' or 'Message escape' (11.1.3.2, 11.1.3.3) leaves the message accepted;
* the fields: every field both decoders name alike (names compared without case or punctuation,
  osmo-pcu's structure prefixes and array indices dropped), value for value, in order. osmo-pcu's
  presence flags ("Exist_..."), its choice indices ("Choice ...", a union's "u.X = n" before "u.X")
  and BCIR's parts wider than 32 bits are not fields of the comparison.

The census (`INDEPENDENT.json`) holds the verdict and the field counts of every vector, so either
decoder's change of mind is a finding.
"""

from __future__ import annotations

import re
from collections import defaultdict

from . import notation as N

#: The oracle: osmo-pcu's test files at a pinned commit (its tag 1.5.3).
_RAW = (
    "https://raw.githubusercontent.com/osmocom/osmo-pcu/eb58155efded36bb6900c8d00da01f18a13618da/"
)
OSMO_PCU = {
    "repo": "https://github.com/osmocom/osmo-pcu",
    "commit": "eb58155efded36bb6900c8d00da01f18a13618da",
    "tag": "1.5.3",
    "license": "GPL-2.0-or-later: fetched by pin and read as data, never vendored, built or run",
    "files": {
        "RLCMACTest.cpp": {
            "url": _RAW + "tests/rlcmac/RLCMACTest.cpp",
            "bytes": 45224,
            "sha256": "8aa91a10f1d118d8a51b462f1a60c4fc947c6058ce723e7ba2d7a2725dac7183",
        },
        "RLCMACTest.ok": {
            "url": _RAW + "tests/rlcmac/RLCMACTest.ok",
            "bytes": 9796,
            "sha256": "f1743ffd67e9c70e35fe4dd6e675114b9b5f21883badc49685c78cd5055f83c2",
        },
        "RLCMACTest.err": {
            "url": _RAW + "tests/rlcmac/RLCMACTest.err",
            "bytes": 89479,
            "sha256": "8b8b29c019c3075917c5b53cb44c8bc81b7cef39fed9428fb3ebd4fa1457aed8",
        },
    },
}

#: TS 44.060 11.1.3.1's generic error labels: a message that takes one is erroneous. The other error
#: labels -- 'Ignore' (11.1.3.2), 'Message escape' (11.1.3.3) -- ignore a part of a message the
#: receiver still processes.
GENERIC_ERRORS = frozenset(
    {
        "unknown message type",
        "distribution part error",
        "address information part error",
        "non-distribution part error",
    }
)

#: What each test's blocks are, in BCIR's terms: (source, definition, MAC header bits before it).
_RLCMAC = {
    "testRlcMacDownlink": ("44060", "Downlink RLC/MAC control message"),
    "testRlcMacUplink": ("44060", "Uplink RLC/MAC control message"),
}
_RACAP = ("testRAcap", "testMalformedRAcap", "testRAcap2", "testRAcap3", "testRAcap4")
RACAP_DEFINITION = ("24008", "MS RA capability value part")


def _function(cpp: str, name: str) -> str:
    i = cpp.find(f"static void {name}(")
    if i < 0:
        raise ValueError(f"no test {name} in the oracle's source")
    j = cpp.find("\nstatic void ", i + 1)
    return cpp[i : j if j > 0 else len(cpp)]


def vectors(cpp: str) -> list[tuple[str, str]]:
    """Every (test, hex) the oracle decodes and records, in the order it records them."""
    out = []
    for test in _RLCMAC:
        body = _function(cpp, test)
        listing = body[body.find("testData[]") : body.find("};", body.find("testData[]"))]
        out.extend((test, h) for h in re.findall(r'"([0-9a-fA-F]{2,})"', listing))
    for test in _RACAP:
        m = re.search(r'bitvec_unhex\(\s*bv_dec\s*,\s*"([0-9a-fA-F]+)"', _function(cpp, test))
        if m:
            out.append((test, m.group(1)))
    return out


def verdicts(ok: str) -> dict[str, list[int]]:
    """The oracle's return codes: per RLC/MAC test, "Finish DECODE (rc)" in order."""
    out: dict[str, list[int]] = {t: [] for t in _RLCMAC}
    current = None
    for line in ok.splitlines():
        m = re.match(r"\*\*\* (\w+) \*\*\*", line)
        if m:
            current = m.group(1)
        m = re.match(r"\+*Finish DECODE \((-?\d+)\)", line)
        if m and current in out:
            out[current].append(int(m.group(1)))
    return out


def traces(err: str) -> tuple[list[str], list[str]]:
    """The oracle's decoder traces: the RLC/MAC ones and the MS RA capability ones, in order."""
    rlcmac = [line for line in err.splitlines() if "csnStreamDecoder (type:" in line]
    racap = [line for line in err.splitlines() if "csnStreamDecoder (RAcap)" in line]
    return rlcmac, racap


def key(name: str) -> str:
    """A field's name as both decoders are compared on it."""
    name = name.split(".")[-1]
    name = re.sub(r"\[\d+\]", "", name)
    return re.sub(r"[^a-z0-9]", "", name.lower())


def their_fields(trace: str) -> list[tuple[str, int]]:
    tokens = [t.strip() for t in trace.split(" | ")]
    out = []
    for i, t in enumerate(tokens):
        t = re.sub(r"^.*csnStream\w+ \([^)]*\)+:? ?", "", t)
        m = re.fullmatch(r"(.*?) = (0x[0-9a-fA-F]+|\d+)", t)
        if not m:
            continue
        name, value = m.group(1).strip(), m.group(2)
        last = name.split(".")[-1]
        nxt = tokens[i + 1] if i + 1 < len(tokens) else ""
        if name.startswith("u.") and (
            nxt.startswith(name + " =") or nxt.lstrip(": ").startswith(name)
        ):
            continue  # a union's choice index, before the member it chose
        if last.startswith("Exist") or last.startswith("Choice") or last.startswith("0x"):
            continue
        out.append((key(name), int(value, 0)))
    return out


def our_fields(entries, acc=None) -> list[tuple[str, int]]:
    acc = [] if acc is None else acc
    for e in entries:
        if isinstance(e.value, str):
            if len(e.value) <= 32:
                acc.append((key(e.name), int(e.value, 2) if e.value else 0))
        else:
            our_fields(e.value, acc)
    return acc


def compare(ours, theirs) -> tuple[int, list[str]]:
    """How many field names agree value for value, and the names that do not."""
    a: dict = defaultdict(list)
    b: dict = defaultdict(list)
    for k, v in ours:
        a[k].append(v)
    for k, v in theirs:
        b[k].append(v)
    agree, differ = 0, []
    for k in sorted(set(a) & set(b)):
        if a[k] == b[k]:
            agree += 1
        else:
            differ.append(k)
    return agree, differ


#: BCIR's verdicts that accept a message: a member of the sent set, one an earlier release sends,
#: and one with a part 'Ignore' or 'Message escape' set aside.
ACCEPTED = ("ok", "earlier release", "part ignored")


def _labels(entries) -> set:
    out = set()
    for e in entries:
        out.add(N.norm(e.name))
        if not isinstance(e.value, str):
            out |= _labels(e.value)
    return out


def _bits(h: str) -> str:
    return "".join(format(int(h[i : i + 2], 16), "08b") for i in range(0, len(h), 2))


def _downlink_header(bits: str) -> int:
    """TS 44.060 10.3.1: the downlink control block's MAC header, with its optional octets."""
    if bits[:2] != "10":  # payload type 01: the MAC header alone
        return 8
    rbsn, fs, ac = bits[8], bits[14], bits[15]
    return 16 + (8 if ac == "1" else 0) + (8 if rbsn == "1" and fs == "0" else 0)


def run(grammar, cpp: str, ok: str, err: str, codec_cls) -> list[dict]:
    """Every vector of the oracle, decoded by BCIR and compared: the census rows."""
    rcs = verdicts(ok)
    rl_traces, ra_traces = traces(err)
    rows = []
    seen: dict = defaultdict(int)
    rl_index = 0
    for test, h in vectors(cpp):
        bits = _bits(h)
        if test in _RLCMAC:
            source, name = _RLCMAC[test]
            k = seen[test]
            seen[test] += 1
            rc = rcs[test][k] if k < len(rcs[test]) else None
            trace = rl_traces[rl_index] if rl_index < len(rl_traces) else ""
            rl_index += 1
            head = _downlink_header(bits) if test == "testRlcMacDownlink" else 8
            body, offset = bits[head:], head
        else:
            source, name = RACAP_DEFINITION
            # the oracle records two decodes for testRAcap: the vector, and a copy it alters
            n = _RACAP.index(test)
            trace = ra_traces[n + (1 if n >= 1 else 0)] if len(ra_traces) > n else ""
            rc = -1 if "ERROR" in trace else 0
            body, offset = bits, 0
        c = codec_cls(grammar)
        scope = grammar.scope_of(name, source)
        try:
            entries = c.decode(name, body, scope=scope, offset=offset)
            if c.erroneous:
                ours = "erroneous" if _labels(entries) & GENERIC_ERRORS else "part ignored"
            else:
                ours = "earlier release" if c.compatible else "ok"
        except N.Csn1Error as exc:
            entries, ours = None, "refused: " + re.sub(r"\s*\(at \d+\)", "", str(exc))
        theirs = "ok" if rc is not None and rc >= 0 and "ERROR" not in trace else "error"
        agree, differ = (
            (0, []) if entries is None else compare(our_fields(entries), their_fields(trace))
        )
        rows.append(
            {
                "test": test,
                "vector": h.lower(),
                "theirs": theirs,
                "ours": ours,
                "verdicts_agree": (theirs == "ok") == (ours in ACCEPTED),
                "fields_agree": agree,
                "fields_differ": differ,
            }
        )
    return rows


# --- a live run: osmo-pcu's decoder on BCIR's random sent-set blocks ---------------------------------


def as_octets(values: list[int], ours: int, width: int | None) -> bool:
    """Whether osmo-pcu's byte array is BCIR's field: an integer's octets (right-aligned), or a
    bitmap's (left-aligned, `width` bits in whole octets)."""
    if len(values) < 2 or any(not 0 <= v < 256 for v in values):
        return False
    n = int.from_bytes(bytes(values), "big")
    return n == ours or (width is not None and n >> (8 * len(values) - width) == ours)


def classify(
    key_: str, ours: list[int], theirs: list[int], width: int | None, plus_one=frozenset()
) -> str:
    """How one field name's values compare between the decoders:

    * "agree" -- the same values, in order;
    * "octets" -- osmo-pcu prints a field wider than an octet as its octets;
    * "plus one" -- osmo-pcu stores a length or count as the field's value plus one
      (`M_UINT_OFFSET`, the names in `plus_one`);
    * "count only" -- one decoder reads the name more often (a part the other does not decode),
      and the values both read agree;
    * "misaligned" -- a value both read differs: the decoders stand at different bits."""
    if ours == theirs:
        return "agree"
    if len(ours) == 1 and as_octets(theirs, ours[0], width):
        return "octets"
    if (
        key_ in plus_one
        and len(ours) == len(theirs)
        and all(t == o + 1 for o, t in zip(ours, theirs))
    ):
        return "plus one"
    n = min(len(ours), len(theirs))
    if ours[:n] == theirs[:n]:
        return "count only"
    return "misaligned"

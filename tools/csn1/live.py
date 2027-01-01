#!/usr/bin/env python3
"""IF-13's live differential: osmo-pcu's CSN.1 decoder on random members of BCIR's sent sets.

The census's oracle (`bcir.frontends.csn1.independent`) reads osmo-pcu's published results and runs
nothing. This goes further, by hand: BCIR sends random blocks of every message the census resolves,
osmo-pcu decodes them, and every field the two decoders both name is compared. Building and running
osmo-pcu is GPL code from outside the tree, so no gate and no CI job runs it; this tool never
executes it either. Its steps are:

    python3 tools/csn1/live.py prepare --work DIR          # fetch both by pinned commit, write shims,
                                                            # print the build command (run it by hand)
    python3 tools/csn1/live.py blocks --sources SRC --out DIR/blocks   # BCIR's random blocks
    DIR/driver < DIR/blocks.in > DIR/blocks.out             # by hand: osmo-pcu decodes them
    python3 tools/csn1/live.py compare --sources SRC --blocks DIR/blocks --output DIR/blocks.out

`SRC` is `tools/csn1/corpus.py`'s source directory. `blocks` is deterministic (`--seed`, `--per`):
the run the IF-13 record reports is seed 20261220, 20 blocks per message.

`compare` classifies every field both decoders name (`independent.classify`), and attributes every
rejection and every misaligned field to a cause read in osmo-pcu's source at the pinned commit
(`REJECTIONS`, `DEVIATIONS`), or to a difference in how the two report a field (`REPORTING`, each
held to a test of the values); what it cannot attribute it prints, and exits 1.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import random
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from bcir.frontends.csn1 import codec as C  # noqa: E402
from bcir.frontends.csn1 import corpus as K  # noqa: E402
from bcir.frontends.csn1 import independent as I  # noqa: E402
from bcir.frontends.csn1 import notation as N  # noqa: E402

PINS = {
    "osmo-pcu": ("https://github.com/osmocom/osmo-pcu", "eb58155efded36bb6900c8d00da01f18a13618da"),
    "libosmocore": (
        "https://github.com/osmocom/libosmocore",
        "73fed749b1e0ccb8f55226adab0f023561e51ed3",
    ),
}
HEADER = "01000000"  # TS 44.060 10.3.1/10.3.2: payload type 01 and the rest zero
PRR = "Packet Resource Request message content"

#: osmo-pcu's lengths and counts stored as the field's value plus one (its M_UINT_OFFSET fields).
PLUS_ONE = frozenset(
    I.key(n)
    for n in "BITMAP_LENGTH FREQ_DIFF_LENGTH Length Length_of_MA_Frequency_List MA_BitLength N1_Count "
    "N2_Count NR_OF_REMOVED_FREQ N_3G N_EUTRAN extension_length".split()
)

#: Why osmo-pcu rejects a block BCIR sent: (message, a pattern of its trace, the cause).
REJECTIONS = [
    (None, r"type: unknown|\(type: Pkt SI 3ter \(60\):\s*$", "osmo-pcu has no decoder for the message type"),
    ("Packet Downlink Assignment message content", r"FIXED value does not match.*at 0x00",
     "the '1' message escape (dual carrier, RTTI, EGPRS2), which osmo-pcu takes as a fixed 0"),
    ("Packet PSI Status message content", r"FIXED value does not match",
     "osmo-pcu's PSI message list has PSIX_COUNT and the instance bitmap as fixed-zero placeholders"),
    ("Additional MS Radio Access Capabilities message content", r"STREAM_NOT_SUPPORTED.*MS_RA_capability_value_Choice",
     "osmo-pcu refuses an Access Technology Type it does not list (TS 24.008: its fields are ignored)"),
    ("Packet Enhanced Measurement Report message content", r"Exist_ReportBitmap = 1.*NEED_MORE BITS",
     "the NC report's bitmap: 44.060 prints it unterminated, osmo-pcu reads a BITMAP_LENGTH it does not print"),
    ("Packet Resource Request message content", r"NEED_MORE BITS",
     "osmo-pcu reads HFN_LSB as 7 bits; 44.060 prints 1"),
]  # fmt: skip

#: Where osmo-pcu's tables part from 44.060 V19: message -> (cause, labels of BCIR's decode that
#: show the block reaches it).
DEVIATIONS = {
    "Packet Pause message content": ("osmo-pcu's table reads a 2-bit MESSAGE_TYPE and no MAC header", ()),
    "Packet Uplink Ack/Nack message content": (
        "osmo-pcu reads two bits for the one fixed 0 after the Extension Bits IE", ("tbf_est",)),
    "PSI13 message content": (
        "osmo-pcu codes the PBCCH channel as TS 44.018's SI13 does (00 | 01 ARFCN | 1 MAIO)", ("pbcch description",)),
    "PSI1 message content": ("osmo-pcu's Rel-6 additions read LB_MS_TXPWR_MAX_CCH with no presence bit", ()),
    "Packet PSI Status message content": ("osmo-pcu reads a second terminating 0 after the PSI message list", ()),
}  # fmt: skip
PRR_CAUSES = (
    ("hfn_lsb", "osmo-pcu reads HFN_LSB as 7 bits; 44.060 prints 1"),
    ("egprs timeslot link quality measurements type 2",
     "osmo-pcu reads MEAN_BEP_TN of the Type 2 BEP report with no presence bit"),
)  # fmt: skip

#: Differences in how the decoders report a field, each with the test the values must pass:
#: (message, field key) -> (why, test(BCIR's values, osmo-pcu's values, BCIR's width)).


def _named_apart(ours: list, theirs: list, widths=None) -> bool:
    """osmo-pcu's values are the last of BCIR's: its earlier occurrences are named otherwise."""
    return 0 < len(theirs) < len(ours) and ours[-len(theirs) :] == theirs


def _octets_each(ours: list, theirs: list, widths=None) -> bool:
    """osmo-pcu prints each of BCIR's values as its octets, one after another."""
    if not widths or len(widths) != len(ours) or any(w % 8 for w in widths):
        return False
    return theirs == [b for v, w in zip(ours, widths) for b in v.to_bytes(w // 8, "big")]


def _last_octet(ours: list, theirs: list, widths=None) -> bool:
    """osmo-pcu prints only the last octet of each of BCIR's values."""
    return theirs == [v & 0xFF for v in ours]


def _markers(ours: list, theirs: list, widths=None) -> bool:
    """osmo-pcu prints an array's presence markers and terminator as zeros beside its values, and
    names its first occurrences otherwise: its non-zero values are BCIR's last non-zero ones."""
    t = [v for v in theirs if v]
    o = [v for v in ours if v]
    return len(t) <= len(o) and o[len(o) - len(t) :] == t and theirs != ours


def _escape(ours: list, theirs: list, widths=None) -> bool:
    """osmo-pcu reports the 1111 that escapes to additional access technologies as a choice, and
    every other Access Technology Type as one: its values are BCIR's with some 1111s left out."""
    i = 0
    for v in ours:
        if i < len(theirs) and theirs[i] == v:
            i += 1
        elif v != 0b1111:
            return False
    return i == len(theirs) and len(theirs) < len(ours)


_ESCAPE = ("osmo-pcu reports the 1111 escape as a choice, not an Access Technology Type", _escape)
REPORTING = {
    ("PSI2 message content", "manumber"): ("osmo-pcu names the first allocation's MA_NUMBER 'NUMBER'", _named_apart),
    ("PSI2 message content", "rflnumber"): ("osmo-pcu names the reference list's RFL_NUMBER 'NUMBER' and prints an array's markers", _markers),
    ("PSI2 message content", "arfcnindex"): ("osmo-pcu prints an array's markers and terminator as values", _markers),
    ("Packet Paging Request message content", "ptmsi"): ("osmo-pcu prints one octet of a 32-bit bitmap", _last_octet),
    ("Packet Paging Request message content", "tmsi"): ("osmo-pcu prints one octet of a 32-bit bitmap", _last_octet),
    ("Packet Paging Request message content", "mobileidentity"): ("osmo-pcu prints an octet string as its octets", _octets_each),
    ("Additional MS Radio Access Capabilities message content", "accesstechnologytype"): _ESCAPE,
    ("Packet Access Reject message content", "framenumber"): ("osmo-pcu prints each frame number as its octets", _octets_each),
    (PRR, "accesstechnologytype"): _ESCAPE,
    (PRR, "gmskmeanbep"): ("osmo-pcu names the R99 report's field MEAN_BEP_GMSK: only the Type 2 report's compare", _named_apart),
    (PRR, "gmskcvbep"): ("osmo-pcu names the R99 report's field CV_BEP_GMSK: only the Type 2 report's compare", _named_apart),
}  # fmt: skip

_SHIMS = {
    "osmocom/core/logging.h": """/* IF-13 shim: osmo-pcu's log calls, the DCSN1 ones written to the driver's trace. */
#pragma once
#include <stdio.h>
extern FILE *csn1_trace;
enum { LOGL_DEBUG = 1, LOGL_INFO = 3, LOGL_NOTICE = 5, LOGL_ERROR = 7, LOGL_FATAL = 8 };
#define DLGLOBAL (-1)
#define LOGP(ss, level, fmt, args...) \\
\tdo { if (csn1_trace && (ss) == DCSN1) fprintf(csn1_trace, fmt, ##args); } while (0)
#define LOGPC(ss, level, fmt, args...) LOGP(ss, level, fmt, ##args)
#define LOGPSRC(ss, level, file, line, fmt, args...) LOGP(ss, level, fmt, ##args)
""",
    "osmocom/core/talloc.h": """/* IF-13 shim: the talloc calls libosmocore's bitvec.c makes, as the C library's. */
#pragma once
#include <stdlib.h>
typedef void TALLOC_CTX;
#define talloc(ctx, type) ((type *)malloc(sizeof(type)))
#define talloc_zero_array(ctx, type, n) ((type *)calloc((n), sizeof(type)))
#define talloc_free(p) (free(p), 0)
""",
    "gprs_debug.h": """/* IF-13 shim: osmo-pcu's log areas. */
#pragma once
#include <osmocom/core/logging.h>
enum { DCSN1, DL1IF, DRLCMAC, DRLCMACDATA, DRLCMACDL, DRLCMACUL, DRLCMACSCHED, DRLCMACMEAS, DMS, DTBF, DTBFDL,
       DTBFUL, DNS, DPCU, DNACC, DRIM, DE1 };
""",
    "config.h": "",
}


def prepare(work: str) -> str:
    """Fetch both trees by pinned commit, write the shims, and return the build command."""
    for name, (repo, commit) in PINS.items():
        src = os.path.join(work, name)
        if not os.path.isdir(os.path.join(src, ".git")):
            os.makedirs(src, exist_ok=True)
            subprocess.run(["git", "init", "-q", src], check=True)
            subprocess.run(
                ["git", "-C", src, "fetch", "-q", "--depth", "1", repo, commit],
                check=True,
                timeout=1800,
            )
            subprocess.run(["git", "-C", src, "checkout", "-q", "FETCH_HEAD"], check=True)
        head = subprocess.run(
            ["git", "-C", src, "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
        if head != commit:
            raise SystemExit(f"{name} is at {head}, not the pinned {commit}")
    shim = os.path.join(work, "shim")
    gen = os.path.join(work, "libosmocore", "include", "osmocom", "core", "bitXXgen.h.tpl")
    template = open(gen, encoding="utf-8").read()
    for n in (16, 32, 64):
        _write(
            os.path.join(shim, "osmocom", "core", f"bit{n}gen.h"), template.replace("XX", str(n))
        )
    for path, text in _SHIMS.items():
        _write(os.path.join(shim, path), text)
    driver = os.path.join(ROOT, "tools", "csn1", "osmocom_driver.c")
    pcu, core = os.path.join(work, "osmo-pcu", "src"), os.path.join(work, "libosmocore")
    units = [
        driver,
        *(os.path.join(pcu, u) for u in ("csn1.c", "csn1_dec.c", "csn1_enc.c", "gsm_rlcmac.c")),
    ]
    units.append(os.path.join(core, "src", "core", "bitvec.c"))
    flags = [
        "-std=gnu11",
        "-O1",
        "-w",
        f"-I{shim}",
        f"-I{core}/include",
        f"-I{pcu}",
        f"-I{work}/osmo-pcu/include",
    ]
    return " ".join(["cc", *flags, "-o", os.path.join(work, "driver"), *units])


def _write(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


def _alternatives(g, src: str, which: str):
    """The dispatcher's alternatives whose message the census resolves, with the message's name."""
    scope = g.scope_of(which, src)
    table = K.messages(g, src, which)
    body, home = g.definition(which, scope)
    alts = body.body.alts if type(body) is N.Errors else body.alts
    for alt in alts:
        items = alt.items if type(alt) is N.Concat else (alt,)
        refs = [i for i in items if type(i) is N.Ref]
        if len(refs) == 1 and table.get(refs[0].name) == "resolved":
            yield refs[0].name, alt, home


def blocks(sources: str, seed: int, per: int) -> list[dict]:
    """BCIR's random blocks: `per` members of each resolved message's sent set, under the header."""
    g = K.grammar(K.read_sources(sources))
    c = C.Codec(g)
    rng = random.Random(seed)
    out = []
    for (src, which), tag in zip(K.MESSAGES, ("U", "D")):
        for name, alt, home in _alternatives(g, src, which):
            for _ in range(per):
                bits = c.sample_node(alt, home, rng, length=176, offset=8)
                if bits is None:
                    continue
                block = HEADER + bits
                h = bytes(int(block[i : i + 8], 2) for i in range(0, 184, 8)).hex()
                out.append({"tag": tag, "message": name, "hex": h})
    return out


def compare(sources: str, meta: list[dict], lines: list[str]) -> dict:
    if len(lines) != len(meta):
        raise SystemExit(f"{len(lines)} driver lines for {len(meta)} blocks")
    g = K.grammar(K.read_sources(sources))
    tally: collections.Counter = collections.Counter()
    rejected: collections.Counter = collections.Counter()
    unexplained: list = []
    for m, line in zip(meta, lines):
        rc, _reenc, trace = (line.split("\t") + ["", ""])[:3]
        which = (
            "Uplink RLC/MAC control message"
            if m["tag"] == "U"
            else "Downlink RLC/MAC control message"
        )
        bits = "".join(format(int(m["hex"][i : i + 2], 16), "08b") for i in range(0, 46, 2))
        c = C.Codec(g)
        entries = c.decode(which, bits[8:], scope=g.scope_of(which, "44060"), offset=8)
        labels, ours, widths = _fields(entries)
        tally["blocks"] += 1
        if int(rc) < 0:
            tally["rejected"] += 1
            cause = _rejection(m["message"], trace, labels)
            if cause is None:
                unexplained.append((m["message"], "rejected", trace[-120:]))
            rejected[cause] += 1
            continue
        theirs: dict = collections.defaultdict(list)
        for k, v in I.their_fields(trace):
            theirs[k].append(v)
        for k in sorted(set(ours) & set(theirs)):
            kind = I.classify(k, ours[k], theirs[k], widths[k][-1], PLUS_ONE)
            if kind != "misaligned":
                tally[kind] += 1
                continue
            cause = _deviation(m["message"], k, labels, ours[k], theirs[k], widths[k])
            if cause is None:
                unexplained.append((m["message"], k, m["hex"]))
                tally["misaligned, unexplained"] += 1
            else:
                tally[cause] += 1
    return {"tally": dict(tally), "rejected": dict(rejected), "unexplained": unexplained}


def _fields(entries):
    """BCIR's decode as the comparison reads it: every label, and each field key's values and
    widths in order."""
    labels: set = set()
    ours: dict = collections.defaultdict(list)
    widths: dict = collections.defaultdict(list)
    work = list(reversed(entries))
    while work:
        e = work.pop()
        labels.add(N.norm(e.name))
        if isinstance(e.value, str):
            k = I.key(e.name)
            ours[k].append(int(e.value, 2) if e.value else 0)
            widths[k].append(len(e.value))
        else:
            work.extend(reversed(e.value))
    return labels, ours, widths


def _rejection(message: str, trace: str, labels: set):
    for msg, pattern, cause in REJECTIONS:
        if (msg is None or msg == message) and re.search(pattern, trace):
            if msg == PRR and "hfn_lsb" not in labels:
                continue
            return cause
    return None


def _deviation(message: str, k: str, labels: set, ours: list, theirs: list, widths):
    if message in DEVIATIONS:
        cause, need = DEVIATIONS[message]
        if all(n in labels for n in need):
            return "deviation: " + cause
    if message == PRR:
        for need, cause in PRR_CAUSES:
            if need in labels:
                return "deviation: " + cause
    if (message, k) in REPORTING:
        why, test = REPORTING[(message, k)]
        if test(ours, theirs, widths):
            return "reporting: " + why
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--work", required=True)
    b = sub.add_parser("blocks")
    b.add_argument("--sources", required=True)
    b.add_argument("--out", required=True, help="writes OUT.in (the driver's input) and OUT.json")
    b.add_argument("--seed", type=int, default=20261220)
    b.add_argument("--per", type=int, default=20)
    c = sub.add_parser("compare")
    c.add_argument("--sources", required=True)
    c.add_argument("--blocks", required=True, help="the --out of `blocks`")
    c.add_argument("--output", required=True, help="the driver's output")
    args = ap.parse_args(argv)
    if args.cmd == "prepare":
        print("build by hand, then run the driver on `blocks`' input:")
        print(prepare(args.work))
        return 0
    if args.cmd == "blocks":
        meta = blocks(args.sources, args.seed, args.per)
        _write(args.out + ".in", "".join(f"{m['tag']} {m['hex']}\n" for m in meta))
        _write(args.out + ".json", json.dumps(meta, indent=1) + "\n")
        print(f"live: {len(meta)} blocks over {len({m['message'] for m in meta})} messages")
        return 0
    meta = json.load(open(args.blocks + ".json", encoding="utf-8"))
    lines = open(args.output, encoding="utf-8").read().splitlines()
    r = compare(args.sources, meta, lines)
    for k, v in sorted(r["tally"].items(), key=lambda kv: -kv[1]):
        print(f"{v:6}  {k}")
    print("rejections:")
    for k, v in sorted(r["rejected"].items(), key=lambda kv: -kv[1]):
        print(f"{v:6}  {k}")
    for u in r["unexplained"]:
        print("unexplained:", u)
    return 1 if r["unexplained"] else 0


if __name__ == "__main__":
    sys.exit(main())

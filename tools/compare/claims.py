#!/usr/bin/env python3
"""IF-9: the comparator harness's rows from both host classes, and what §4.3 lets them claim.

`compare-harness` runs on x86-64 and aarch64 and prints every row to its log (`compare.table`).
This reads those lines -- from a CI job's log, fetched through the GitHub API, or from files -- and
writes the measurement record: for each (dataset, comparator, metric) the verdict on each host class,
and the sentence `bcir.compare.stats.claim` allows, or the reason it allows none.

Each comparator is held to the BCIR rule the harness paired it with (`ref=`): the dataset's smallest
encoding, or for asn1c the same rule, whose octets are BCIR's own, or for asn1scc unaligned PER over
the bounded module both compile. BCIR's other rules are rows of the record, never comparators a claim
names. A claim, a size one too, needs a row on each host class, so a comparator released for one
(asn1scc) has rows and carries none.

Metrics: `size` (exact octets; BCIR's reference rule against the comparator), `decode` (decode and
full consumption, timed as a whole process), `select` (selected-field access: one field of every
element after whatever decode the format needs, timed as a whole process; decode and select are the
metrics §4.3's third condition admits for a time claim), and `encode` (inside the driver: recorded,
never claimed).

  claims.py --jobs X64_JOB_ID ARM64_JOB_ID --out docs/research/RECORD.md
  claims.py --logs x64.log arm64.log --out RECORD.md
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from bcir.compare import stats  # noqa: E402

_ROW = re.compile(
    r"\brow (\S+) (\S+) size=(\d+|None) same=(True|False)(?: octets_equal=(True|False))? ref=(\S+)(.*)$"
)
_METRIC = re.compile(
    r"(decode_process|encode|select_process)=([\d.]+)\[([\d.]+),([\d.]+)\] aa=\[([\d.]+),([\d.]+)\] (\S+)"
)
_CROSS = re.compile(r" reads_ours=(True|False) refused_with=(\S+)")
_REFUSED = re.compile(r"\brefused (\S+) (\S+) (.*)$")
_EXCLUDED = re.compile(r"\bexcluded (\S+) (\S+) host-only (\S+)$")
_VERDICT = re.compile(r"\bcompare: (\S+)(.*)$")


def parse(text: str) -> dict:
    """The rows, refusals, exclusions and verdict a harness log holds."""
    rows, refused, excluded, verdict = [], [], [], None
    for line in text.splitlines():
        m = _ROW.search(line)
        if m:
            ds, codec, size, same, octets, ref, rest = m.groups()
            row = {"dataset": ds, "codec": codec, "size": None if size == "None" else int(size),
                   "same_work": same == "True", "reference": ref,
                   "octets_equal": None if octets is None else octets == "True"}  # fmt: skip
            cross = _CROSS.search(rest)
            if (
                cross
            ):  # the same values spelled otherwise on one rule, each way (`compare._cross_read`)
                row["reads_ours"] = cross.group(1) == "True"
                row["refused_with"] = None if cross.group(2) == "None" else cross.group(2)
            for metric, mean, low, high, alow, ahigh, v in _METRIC.findall(rest):
                row[metric] = {"ratio": (float(mean), float(low), float(high)),
                               "aa": (float(alow), float(ahigh)), "verdict": v}  # fmt: skip
            rows.append(row)
            continue
        m = _REFUSED.search(line)
        if m:
            refused.append({"dataset": m.group(1), "codec": m.group(2), "reason": m.group(3)})
            continue
        m = _EXCLUDED.search(line)
        if m:
            excluded.append({"dataset": m.group(1), "codec": m.group(2)})
            continue
        m = _VERDICT.search(line)
        if m and m.group(2).strip():
            verdict = (m.group(1), m.group(2).strip())
    return {"rows": rows, "refused": refused, "excluded": excluded, "verdict": verdict}


def only(parsed: dict, datasets: set) -> dict:
    """`parsed` cut to the rows and refusals of `datasets`: one workload's record."""
    return {
        "rows": [r for r in parsed["rows"] if r["dataset"] in datasets],
        "refused": [r for r in parsed["refused"] if r["dataset"] in datasets],
        "excluded": [r for r in parsed["excluded"] if r["dataset"] in datasets],
        "verdict": parsed["verdict"],
    }


def stats_rows(parsed: dict, host: str) -> list:
    """One host class's rows as `stats.Row`s: size against the dataset's reference, decode as a
    whole process, encode inside the driver (never whole-process, so never claimable)."""
    out = []
    sizes = {(r["dataset"], r["codec"]): r["size"] for r in parsed["rows"]}
    for r in parsed["rows"]:
        if r["codec"] == r["reference"] or r["codec"].startswith("bcir-"):
            continue  # BCIR's own rules are rows of the record, never a comparator a claim names
        ref_size = sizes.get((r["dataset"], r["reference"]))
        if ref_size and r["size"]:
            out.append(stats.Row(r["dataset"], r["codec"], "size", host,
                                 stats.size_verdict(ref_size, r["size"]), r["same_work"], False))  # fmt: skip
        if "decode_process" in r:
            out.append(stats.Row(r["dataset"], r["codec"], "decode", host,
                                 r["decode_process"]["verdict"], r["same_work"], True))  # fmt: skip
        if "encode" in r:
            out.append(stats.Row(r["dataset"], r["codec"], "encode", host,
                                 r["encode"]["verdict"], r["same_work"], False))  # fmt: skip
        if "select_process" in r:  # IF-9's selected-field access: decode, then one field, a process
            out.append(stats.Row(r["dataset"], r["codec"], "select", host,
                                 r["select_process"]["verdict"], r["same_work"], True))  # fmt: skip
    return out


def _fetch(job: str) -> str:
    done = subprocess.run(
        ["gh", "api", f"repos/mecca-research/binary-correspondence-intermediate-representation/actions/jobs/{job}/logs"],
        capture_output=True, text=True, timeout=300,
    )  # fmt: skip
    if done.returncode:
        raise SystemExit(f"claims: FAIL cannot fetch job {job}: {done.stderr[-300:]}")
    return done.stdout


#: How a claim names BCIR's side: the generated codec of the rule the harness paired it with.
RULES = {
    "bcir-coer": "canonical OER",
    "bcir-uper": "canonical unaligned PER",
    "bcir-uper-bounded": "canonical unaligned PER (over the bounded module)",
    "bcir-aper": "canonical aligned PER",
    "bcir-der": "DER",
}
#: How a claim names its metric (§4.3's fourth condition: scoped).
METRICS = {
    "size": "encoded size",
    "decode": "decode and full consumption, timed as a whole process",
    "select": "selected-field access (one field of every element, after whatever decode the format needs), timed as a whole process",
}


#: What a workload's timed decode holds beyond the codec, said in every time claim on it (§4.3's
#: losses: on ITS the signature dominates, so a claim that hid it would mislead).
INCLUDES = {
    "its": "signature verification included",
    "certs": "signature verification and validity included",
    "s1ap": "dispatch to a typed handler included",
}


def magnitude(hosts: dict, dataset: str, comparator: str, metric: str, reference: str) -> str:
    """How large a claimed difference is, from the rows themselves: the comparator's time as a
    multiple of BCIR's with its interval on each host class, or the two encodings' octets."""
    rows = {
        host: {(r["dataset"], r["codec"]): r for r in parsed["rows"]}
        for host, parsed in hosts.items()
    }
    if metric == "size":
        sizes = {
            (rows[h][dataset, reference]["size"], rows[h][dataset, comparator]["size"])
            for h in rows
        }
        if len(sizes) != 1:
            raise SystemExit(f"claims: FAIL {dataset}'s sizes differ between host classes: {sizes}")
        ours, theirs = sizes.pop()
        return f"{ours:,} octets against {theirs:,}, {100.0 * (theirs - ours) / theirs:.2f}% fewer"
    parts = []
    for host, of in (("x86-64", " BCIR's time"), ("aarch64", "")):
        key = "select_process" if metric == "select" else "decode_process"
        ratio, low, high = rows[host][dataset, comparator][key]["ratio"]
        parts.append(f"{ratio:.3f}x{of} on {host} (95% [{low:.3f}, {high:.3f}])")
    return f"{comparator} takes {parts[0]} and {parts[1]}"


def scoped(
    sentence: str, dataset: str, comparator: str, metric: str, rule: str, size: str = ""
) -> str:
    """`stats.claim`'s sentence with BCIR's side named as the codec it measured -- the generated
    codec of `rule` -- and the metric as it was measured (with what the workload's decode holds),
    on both host classes, then how large the difference is (`magnitude`)."""
    if rule not in RULES or metric not in METRICS:
        raise SystemExit(
            f"claims: FAIL a claim names no rule or metric it can scope: {rule} {metric}"
        )
    word = "smaller" if " smaller " in sentence else "faster"
    how = METRICS[metric]
    if metric == "decode" and dataset in INCLUDES:
        how = how.replace(", timed", f", {INCLUDES[dataset]}, timed")
    return (
        f"On the {dataset} workload, BCIR's generated {RULES[rule]} codec is {word} than "
        f"{comparator} by {how}, on x86-64 and on aarch64" + (f": {size}." if size else ".")
    )


_HEADER = """# IF-9 measurement record: {title}

Generated by `tools/compare/claims.py` from {sources}; regenerate it with

    python3 tools/compare/claims.py {how} --out <this file>

{what}

**Where.** GitHub's hosted `ubuntu-24.04` (x86-64) and `ubuntu-24.04-arm` (aarch64) runners:
shared, virtualized, without performance counters. Every time here is a `ratio` row of this harness
on those runners (TMSAO-4), and a row whose A/A control left its band says so instead of a verdict.

**Losses written down in advance** (§4.3): {losses} The verdicts below state every loss beside the
wins. "Superior" is claimed only when one encoding wins three of §4.2's five workloads on size and on
time; this record holds one workload.

"""

#: What each record measured, by the workload it holds (`--datasets`; none, the four datasets).
_WHAT = {
    "": """**What was measured.** `tools/compare/compare.py` (IF-8) over the four datasets of the Rust
serialization benchmark it pins, each comparator emitted from one neutral schema
(`bcir/compare/schema.py`) and held to it: a row exists only where the comparator's output folds to
the dataset's fold and writes its value tape back (same work, §4.3's first condition). `size` is the
encoding's octets against BCIR's reference rule for the dataset (its smallest encoding; for asn1c,
the same rule, whose octets equal BCIR's; for asn1scc, unaligned PER over the bounded module both
compile, `bcir-uper-bounded`); `decode` is decode and full consumption timed as a whole
process, in paired rounds with an A/A control (`bcir/compare/stats.py`); `encode` is timed inside
the driver, so it is recorded and never claimed (§4.3's third condition). `select` is §4.2's
selected-field access, a task of its own: one field of every element (`bcir.compare.schema.SELECT`),
read after whatever decode the format needs, timed as a whole process the same way.

asn1scc allocates every value statically, so it compiles each dataset's **bounded twin**: the neutral
module with every list and text held to the most the dataset holds, text as IA5String (asn1scc has no
UTF8String). Its release has one binary, for x86-64 Linux, so it has no aarch64 row and carries no
claim. Where its octets differ from BCIR's the values are the same and only a REAL's mantissa is
spelled otherwise: asn1scc keeps the trailing zero bits that X.690 11.3.1, which X.691 15.2 applies,
drops. It reads BCIR's octets back to the dataset, and BCIR's decoder refuses its second spelling.""",
    "s1ap": """**What was measured.** §4.2's telecom control plane: S1AP (3GPP TS 36.413 v14.4.0, from
asn1c's pinned checkout, never vendored), `bcir/compare/telecom.py` in `tools/compare/compare.py`.
The tape, pinned by digest, is nine nextepc APER captures and 2,000 messages from IF-3's generator
with every open type resolved. `decode` is decode plus dispatch to a typed handler, timed as a whole
process: every elementary procedure and protocol IE resolved to its typed value, and the handler's
fold over each procedure and IE. BCIR's handler switches over cgen's `value_sel`, asn1c's over its
`value.present`, and a row exists only where the fold is the oracle's and the tape is written back
octet for octet. asn1c's canonical APER is BCIR's, octet for octet, so `size` is equal; `encode` is
timed inside the driver and never claimed.""",
    "its": """**What was measured.** §4.2's ITS secured messages with signatures, `bcir/compare/its.py` in
`tools/compare/compare.py`: the ITS study's four envelopes, 250 messages of each, every one signed
with ECDSA over NIST P-256 (RFC 6979) over its own encoding. BCIR's generated canonical OER on the
TMSAO schema (`bcir-coer`) against the study's binary control, the V1.1.1 byte rule generated by the
same compiler (`its-v111`). `decode` is decode, the signer's key rebuilt from the decoded
certificate, and the signature verified by one OpenSSL function both drivers call, timed as a whole
process. `size` is the two tapes' octets; `encode` is timed inside the driver and never claimed.""",
    "twitter,citm_catalog,canada": """**What was measured.** §4.2's JSON documents: simdjson-data's
twitter, citm_catalog and canada (fetched by commit, never vendored), each under its BCIR JSON
contract (`bcir/compare/jsondocs.py`, IF-10's H2), its tape built from the corpus and held to carry
the whole document back. Every comparator's schema and driver is emitted from the contract's neutral
schema, so a row exists only where its decode folds to the corpus's values and writes the tape back.
`decode` is bytes in to typed values out with full consumption, timed as a whole process; for
simdjson and yyjson it is the contract-shaped JSON text parsed. `size` is each encoding's octets;
`encode` is timed inside the driver and never claimed.""",
    "certs": """**What was measured.** §4.2's certificates: Mozilla's CA roots as certifi bundles them
(MPL-2.0, its sdist pinned by SHA-256, never vendored), `bcir/compare/certs.py` in
`tools/compare/compare.py`. `decode` is each certificate parsed whole -- version, serial number,
both signature algorithms, issuer and subject by name attribute, validity, the subject's key, every
extension -- and validated as far as a root is: its two signature algorithms held equal, its
signature verified under its issuer's key (its own), and its validity judged at one instant; timed as
a whole process. BCIR's side is the generated DER decoder of RFC 5912's `Certificate` with its wide
INTEGERs, verifying through `tools/compare/cert_check.h` over libcrypto; OpenSSL's is `d2i_X509`
and `X509_verify`. Both folds equal one computed by the oracle's decode and pyca/cryptography, so the
verdicts are identical. Path validation past a root is IF-20's oracle's, not measured here. Both
sides read and write the same DER, so `size` is equal; `encode` is timed inside the driver and never
claimed.""",
}
_LOSSES = {
    "": """FlatBuffers and Cap'n Proto do not decode, so they win access and may win decode-and-consume;
unaligned PER loses time to octet-aligned rules where keys sit at bit offsets.""",
    "s1ap": """none for time was expected of either compiler's APER; the two encodings are one, so size
is equal by construction.""",
    "its": """signature verification dominates the time, so the decode ratio is expected to sit near
one, and any time claim must say the crypto is in it.""",
    "twitter,citm_catalog,canada": """a contract states types at their documented widths, so an
int64 costs canonical OER eight octets where a varint takes fewer (IF-10's H3 measures the ranges a
corpus would allow); JSON text parsers read text, so their size loss is expected and their time is
the question.""",
    "certs": """signature verification -- RSA and ECDSA -- dominates the time, so the decode ratio is
expected to sit near one, and any time claim must say the crypto is in it; the two sides' octets are
one DER, so size is equal by construction.""",
}


def record(
    hosts: dict,
    sources: dict,
    title: str = "general serialization",
    how: str = "",
    workload: str = "",
) -> str:
    """The measurement record, as Markdown."""
    rows = [row for host, parsed in hosts.items() for row in stats_rows(parsed, host)]
    keys = sorted({(r.workload, r.comparator, r.metric) for r in rows})
    refs = {
        (r["dataset"], r["codec"]): r["reference"]
        for parsed in hosts.values()
        for r in parsed["rows"]
    }
    lines = [
        "| Dataset | Comparator | Metric | x86-64 | aarch64 | §4.3 |",
        "|---|---|---|---|---|---|",
    ]
    claims = []
    for ds, comp, metric in keys:
        per = {
            r.host: r.verdict
            for r in rows
            if (r.workload, r.comparator, r.metric) == (ds, comp, metric)
        }
        sentence, why = stats.claim(rows, ds, comp, metric)
        if sentence:
            how_much = magnitude(hosts, ds, comp, metric, refs[ds, comp])
            claims.append(scoped(sentence, ds, comp, metric, refs[ds, comp], how_much))
        lines.append(f"| {ds} | {comp} | {metric} | {per.get('x86-64', '-')} | {per.get('aarch64', '-')} | "
                     f"{'claims' if sentence else why} |")  # fmt: skip
    detail = []
    for host, parsed in hosts.items():
        detail.append(f"### {host} ({sources[host]})\n")
        verdict = parsed["verdict"]
        detail.append(
            f"Harness verdict: `{verdict[0]} {verdict[1]}`\n" if verdict else "No verdict line.\n"
        )
        detail.append(
            "| Dataset | Codec | Octets | Same work | Reference | decode ratio [95%] | A/A [95%] | encode ratio [95%] | select ratio [95%], A/A |"
        )
        detail.append("|---|---|---|---|---|---|---|---|---|")
        for r in parsed["rows"]:
            d, e, sel = r.get("decode_process"), r.get("encode"), r.get("select_process")
            dtxt = f"{d['ratio'][0]:.3f} [{d['ratio'][1]:.3f}, {d['ratio'][2]:.3f}]" if d else "-"
            atxt = f"[{d['aa'][0]:.3f}, {d['aa'][1]:.3f}]" if d else "-"
            etxt = f"{e['ratio'][0]:.3f} [{e['ratio'][1]:.3f}, {e['ratio'][2]:.3f}]" if e else "-"
            stxt = (
                f"{sel['ratio'][0]:.3f} [{sel['ratio'][1]:.3f}, {sel['ratio'][2]:.3f}], "
                f"[{sel['aa'][0]:.3f}, {sel['aa'][1]:.3f}]"
                if sel
                else "-"
            )
            same = "yes" if r["same_work"] else "NO"
            if r["octets_equal"] is not None:
                same += ", octets = BCIR's" if r["octets_equal"] else ", octets DIFFER"
            if r.get("reads_ours"):
                same += f": it reads BCIR's, and BCIR refuses its own (status {r['refused_with']})"
            detail.append(
                f"| {r['dataset']} | {r['codec']} | {r['size']} | {same} | {r['reference']} | {dtxt} | {atxt} | {etxt} | {stxt} |"
            )
        for r in parsed["refused"]:
            detail.append(f"\nRefused: {r['dataset']} / {r['codec']} — {r['reason']}")
        for r in parsed["excluded"]:
            detail.append(f"\nNot run on this host class: {r['dataset']} / {r['codec']}")
        detail.append("")
    names = ", ".join(f"{h}: {sources[h]}" for h in hosts)
    return (
        _HEADER.format(
            title=title,
            sources=names,
            how=how or "--logs X64.log ARM64.log",
            what=_WHAT.get(workload, _WHAT[""]),
            losses=_LOSSES.get(workload, _LOSSES[""]),
        )
        + "## Claims\n\n"
        + (
            "\n".join(f"- {c}" for c in claims)
            if claims
            else "None: no row met every condition of §4.3."
        )
        + "\n\n## Verdicts by host class\n\n"
        + "\n".join(lines)
        + "\n\n## Rows\n\n"
        + "\n".join(detail).rstrip("\n")
        + "\n"
    )  # one newline at the end, no blank line (`git diff --check`)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--jobs", nargs=2, metavar=("X64", "ARM64"))
    src.add_argument("--logs", nargs=2, metavar=("X64", "ARM64"))
    ap.add_argument("--out")
    ap.add_argument("--title", default="general serialization")
    ap.add_argument("--datasets", help="only these datasets or workloads, comma-separated")
    args = ap.parse_args(argv)
    names = ("x86-64", "aarch64")
    if args.jobs:
        texts = {h: _fetch(j) for h, j in zip(names, args.jobs)}
        sources = {h: f"CI job {j}" for h, j in zip(names, args.jobs)}
    else:
        texts = {
            h: open(p, encoding="utf-8", errors="replace").read() for h, p in zip(names, args.logs)
        }
        sources = {h: os.path.basename(p) for h, p in zip(names, args.logs)}
    hosts = {h: parse(t) for h, t in texts.items()}
    if args.datasets:
        keep = set(args.datasets.split(","))
        hosts = {h: only(p, keep) for h, p in hosts.items()}
    empty = [h for h, p in hosts.items() if not p["rows"]]
    if empty:
        print(f"claims: INVALID-VACUOUS no rows from {', '.join(empty)}")
        return 1
    how = f"--jobs {' '.join(args.jobs)}" if args.jobs else ""
    if args.datasets:
        how += f" --datasets {args.datasets} --title '{args.title}'"
    text = record(hosts, sources, args.title, how, args.datasets or "")
    if args.out:
        with open(args.out, "w", newline="\n") as fh:
            fh.write(text)
    claimed = text.split("## Claims")[1].split("## Verdicts")[0].count("\n- ")
    print(f"claims: PASS rows={sum(len(p['rows']) for p in hosts.values())} claims={claimed}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

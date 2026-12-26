"""IF-20: x509-limbo and NIST PKITS, run through `bcir.pkix.path`.

Each suite case becomes a `Verdict`: what the suite expects, what this implementation decided,
and whether the case is in the declared subset. The subset is stated here, case by case, with a
reason, never as a silent skip:

* limbo's features that rest on the CA/Browser Forum's rules for the web PKI, not on RFC 5280
  (`EXCLUDED_FEATURES`), and limbo's `pedantic-serial-number` cases, which NIST's PKITS
  contradicts (4.4.14 and 4.4.16 hold certificates with such serial numbers valid);
* three webpki cases limbo itself marks as conflicting with an RFC 5280 case kept here;
* `DIVERGENCES`: cases this implementation decides against limbo's expectation, each with the
  reason. A divergence that stops diverging is a finding too: the list is held exact;
* PKITS sections whose mechanism this implementation refuses rather than implements
  (`PKITS_UNSUPPORTED`): DSA, CRLs that cover only some reasons, indirect CRLs and delta CRLs.
  Their valid paths are refused, fail closed, with an `unsupported` or `revocation-unknown` code;
  their invalid paths are refused like every other.
"""

from __future__ import annotations

import base64
import dataclasses
import datetime
import json
import os
import re

from bcir.pkix import path, x509

EXCLUDED_FEATURES = {
    "pedantic-webpki-eku": "the CA/Browser Forum's extended key usage rules (BR 7.1.2.7.10)",
    "pedantic-webpki-subscriber-key": "the CA/Browser Forum's subscriber key rules (BR 6.1.5)",
    "pedantic-public-suffix-wildcard": "the public suffix list, outside RFC 5280 and RFC 6125",
    "pedantic-serial-number": "contradicted by NIST's PKITS (4.4.14, 4.4.16: such serial numbers are valid)",
}

#: Cases limbo marks as conflicting with a case kept here; the kept one's reading is RFC 5280's.
EXCLUDED_CASES = {
    "webpki::eku::ee-without-eku": "conflicts with rfc5280::eku::ee-without-eku (kept)",
    "webpki::nc::permitted-dns-match-noncritical": "conflicts with rfc5280::nc::permitted-dns-match-noncritical (kept)",
    "webpki::ca-as-leaf": "conflicts with rfc5280::ca-as-leaf (kept)",
}

_CABF = "the CA/Browser Forum's Baseline Requirements, not RFC 5280 or RFC 6125"

#: Cases this implementation decides against limbo's expectation, and why.
DIVERGENCES = {
    "rfc5280::pc::ica-noncritical-pc": "accepted: §6.1.4 processes policyConstraints whatever its criticality, "
    "and NIST's PKITS holds paths through non-critical ones valid (4.8, 4.10, 4.12); 'MUST be critical' binds the CA",
    "rfc5280::aki::cross-signed-root-missing-aki": "accepted: a trust anchor is trusted out of band, and limbo's "
    "cve::cve-2024-0567 needs a cross-signed anchor without an authorityKeyIdentifier to validate",
    "webpki::aki::root-with-aki-all-fields": f"accepted: {_CABF}",
    "webpki::cn::ipv4-hex-mismatch": f"accepted: {_CABF}; names are read from the subjectAltName alone",
    "webpki::cn::ipv4-leading-zeros-mismatch": f"accepted: {_CABF}; names are read from the subjectAltName alone",
    "webpki::cn::ipv6-uppercase-mismatch": f"accepted: {_CABF}; names are read from the subjectAltName alone",
    "webpki::cn::ipv6-uncompressed-mismatch": f"accepted: {_CABF}; names are read from the subjectAltName alone",
    "webpki::cn::ipv6-non-rfc5952-mismatch": f"accepted: {_CABF}; names are read from the subjectAltName alone",
    "webpki::cn::punycode-not-in-san": f"accepted: {_CABF}; names are read from the subjectAltName alone",
    "webpki::cn::utf8-vs-punycode-mismatch": f"accepted: {_CABF}; names are read from the subjectAltName alone",
    "webpki::cn::not-in-san": f"accepted: {_CABF}; names are read from the subjectAltName alone",
    "webpki::cn::case-mismatch": f"accepted: {_CABF}; names are read from the subjectAltName alone",
    "webpki::san::san-critical-with-nonempty-subject": f"accepted: RFC 5280 §4.2.1.6 says SHOULD NOT; {_CABF}",
    "webpki::ee-basicconstraints-ca": f"accepted: {_CABF} (RFC 5280 lets a CA certificate be an end entity)",
}

#: PKITS tests (by id) whose mechanism this implementation refuses, and why.
PKITS_UNSUPPORTED = {
    "40104": "DSA",
    "40105": "DSA",
    "41418": "a CRL covering only some reasons",
    "41419": "a CRL covering only some reasons",
    "41422": "an indirect CRL",
    "41424": "an indirect CRL",
    "41425": "an indirect CRL",
    "41428": "a distribution point with a cRLIssuer",
    "41429": "a distribution point with a cRLIssuer",
    "41430": "a distribution point with a cRLIssuer",
    "41433": "a distribution point with a cRLIssuer",
    "41502": "a delta CRL",
    "41505": "a delta CRL",
    "41507": "a delta CRL",
    "41508": "a delta CRL",
}
_PKITS_REFUSAL_CODES = frozenset({"unsupported", "revocation-unknown"})

#: PKITS is validated at a fixed time inside every test certificate's intended validity.
PKITS_TIME = datetime.datetime(2025, 1, 1, tzinfo=datetime.UTC)


@dataclasses.dataclass(frozen=True)
class Verdict:
    suite: str
    case: str
    expected: bool
    got: bool
    code: str
    detail: str
    scope: str | None = None  # why the case is outside the declared subset, or None

    @property
    def agrees(self) -> bool:
        return self.expected == self.got


_PEM = re.compile(r"-----BEGIN [A-Z0-9 ]+-----(.*?)-----END [A-Z0-9 ]+-----", re.S)


def pem_blocks(text: str) -> list[bytes]:
    return [base64.b64decode("".join(b.split()), validate=True) for b in _PEM.findall(text)]


def _read_all(texts, refused: list) -> list:
    out = []
    for text in texts:
        for der in pem_blocks(text):
            try:
                out.append(x509.read_certificate(der))
            except x509.PkixError as exc:
                refused.append(f"{exc.code}: {exc.detail}")
    return out


_EKU = {"serverAuth": path.SERVER_AUTH, "clientAuth": path.CLIENT_AUTH}


def limbo_case(case: dict, providers) -> tuple[bool, str, str]:
    """(valid, code, detail) of one limbo testcase."""
    refused: list[str] = []
    try:
        peer = x509.read_certificate(pem_blocks(case["peer_certificate"])[0])
    except x509.PkixError as exc:
        return False, "read-" + exc.code, exc.detail
    anchors = _read_all(case.get("trusted_certs") or (), refused)
    intermediates = _read_all(case.get("untrusted_intermediates") or (), refused)
    crls = []
    for text in case.get("crls") or ():
        for der in pem_blocks(text):
            try:
                crls.append(path.read_crl(der))
            except x509.PkixError as exc:
                return False, "crl-" + exc.code, exc.detail
    when = (
        datetime.datetime.fromisoformat(case["validation_time"])
        if case.get("validation_time")
        else datetime.datetime.now(datetime.UTC)
    )
    inputs = path.Inputs(when, revocation="available" if crls else "none", crls=tuple(crls))
    ekus = case.get("extended_key_usage") or ()
    if ekus:
        purpose = _EKU.get(ekus[0])
    else:
        purpose = path.SERVER_AUTH if case.get("validation_kind") == "SERVER" else path.CLIENT_AUTH
    want = case.get("expected_peer_name")
    role = path.Role(
        purpose=purpose,
        peer_name=path.peer_name(want["kind"], want["value"]) if want else None,
        key_usage=frozenset(case.get("key_usage") or ()),
        max_intermediates=case["max_chain_depth"] if case.get("max_chain_depth") is not None else 8,
    )
    result = path.verify(peer, intermediates, anchors, inputs, providers, role)
    detail = result.detail
    if not result.valid and refused:
        detail = f"{detail} (refused while reading: {'; '.join(refused[:3])})"
    return result.valid, result.code, detail


def limbo(doc: dict, providers) -> list[Verdict]:
    out = []
    for case in doc["testcases"]:
        cid = case["id"]
        expected = case["expected_result"] == "SUCCESS"
        features = set(case.get("features") or ())
        scope = next(
            (EXCLUDED_FEATURES[f] for f in sorted(features) if f in EXCLUDED_FEATURES), None
        )
        scope = scope or EXCLUDED_CASES.get(cid)
        try:
            got, code, detail = limbo_case(case, providers)
        except (x509.PkixError, ValueError) as exc:
            got, code, detail = False, "error", f"{type(exc).__name__}: {exc}"
        out.append(Verdict("limbo", cid, expected, got, code, detail, scope))
    return out


def pkits(table: list, root: str, providers) -> list[Verdict]:
    def cert(name):
        with open(os.path.join(root, "certs", name), "rb") as fh:
            return x509.read_certificate(fh.read())

    def crl(name):
        with open(os.path.join(root, "crls", name), "rb") as fh:
            return path.read_crl(fh.read())

    anchor = cert("TrustAnchorRootCertificate.crt")
    out = []
    for test in table:
        tid, name = test["id"], test["name"]
        expected = "error" not in test
        scope = PKITS_UNSUPPORTED.get(tid)
        try:
            target = cert(test["cert"])
            others = [cert(n) for n in test.get("other_certs", ())]
            # certvalidator's table leaves the trust anchor's own CRL implicit
            crls = tuple(crl(n) for n in ["TrustAnchorRootCRL.crl", *test.get("crls", ())])
            params = test.get("params") or {}
            inputs = path.Inputs(
                PKITS_TIME,
                user_initial_policy_set=frozenset(
                    params.get("user_initial_policy_set", [x509.ANY_POLICY])
                ),
                initial_policy_mapping_inhibit=bool(params.get("initial_policy_mapping_inhibit")),
                initial_explicit_policy=bool(params.get("initial_explicit_policy")),
                initial_any_policy_inhibit=bool(params.get("initial_any_policy_inhibit")),
                revocation="none" if test.get("revocation") is False else "required",
                crls=crls,
            )
            result = path.verify(
                target, others, [anchor], inputs, providers, path.Role(purpose=None)
            )
            got, code, detail = result.valid, result.code, result.detail
        except x509.PkixError as exc:
            got, code, detail = False, "read-" + exc.code, exc.detail
        out.append(Verdict("pkits", f"{tid} {name}", expected, got, code, detail, scope))
    return out


def judge(verdicts: list[Verdict]) -> list[str]:
    """Every finding of a run: a case of the subset that disagrees, a declared divergence that
    no longer diverges, a PKITS refusal outside the codes its exclusion allows, and any case
    outside the subset that accepts what the suite calls invalid."""
    findings = []
    for v in verdicts:
        declared = DIVERGENCES.get(v.case) if v.suite == "limbo" else None
        if declared is not None:
            if v.agrees:
                findings.append(f"{v.suite} {v.case}: declared as a divergence, but it now agrees")
            continue
        if v.scope is not None:
            if v.got and not v.expected and v.suite == "pkits":
                findings.append(
                    f"pkits {v.case}: accepted though invalid (outside the subset: {v.scope})"
                )
            if (
                v.suite == "pkits"
                and not v.got
                and v.expected
                and v.code not in _PKITS_REFUSAL_CODES
            ):
                findings.append(
                    f"pkits {v.case}: refused as {v.code}, not as the unsupported {v.scope}"
                )
            continue
        if not v.agrees:
            kind = "accepted though invalid" if v.got else "refused though valid"
            findings.append(f"{v.suite} {v.case}: {kind} ({v.code}: {v.detail[:160]})")
    return findings


def load_json(path_: str):
    with open(path_, encoding="utf-8") as fh:
        return json.load(fh)

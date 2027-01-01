"""IF-20: certification path validation (RFC 5280 §6), revocation from CRLs (§6.3), path
building, and the end-entity checks of a TLS server or client.

`validate()` is §6.1's algorithm over one prospective path: basic certificate processing
(§6.1.3), preparation for the next certificate (§6.1.4) and wrap-up (§6.1.5), with name
constraints over every name form, the inhibit counters as the RFC states them, and the
valid-policy graph by which RFC 9618 replaces its tree. Signatures are verified by an IF-19 provider (`bcir.crypto`), and every
verification's `Verified` record is part of the result: a path that validated says which
implementation checked each signature and under which key policy.

`verify()` builds the candidate paths from a target to a trust anchor and validates them in
turn, inside a work budget (a pathological pool of intermediates ends in a refusal, not a
search without end), then checks what the role asks of the end entity: its name, its extended
key usage, its key usage.

What this implementation does not do, it refuses by name rather than skips: a certificate with a
critical extension it does not process, a name constraint on a form it cannot compare, delta
and indirect CRLs, CRLs signed by a key other than the certificate issuer's.
"""

from __future__ import annotations

import dataclasses
import datetime
import ipaddress

from bcir.crypto.policy import CryptoError
from bcir.pkix import x509
from bcir.pkix.x509 import (
    ANY_POLICY,
    EMAIL_ADDRESS,
    Certificate,
    GeneralName,
    Name,
    PkixError,
)
from bcir.refusals import Refusal, held

#: Every way a path fails, and what it means.
CODES = {
    "ok": "the path validated",
    "no-path": "no path from the target to a trust anchor",
    "budget": "the search for a path exceeded its work budget",
    "signature": "a signature does not verify",
    "unsupported": "an algorithm, key or form this implementation does not support",
    "time": "a certificate is not valid at the validation time",
    "name-chaining": "a certificate's issuer is not the previous certificate's subject",
    "name-constraints": "a name is outside the permitted or inside the excluded subtrees",
    "policy": "no policy is valid where an explicit policy is required",
    "basic-constraints": "a certificate that issues is not a CA",
    "path-length": "the path is longer than a pathLenConstraint allows",
    "key-usage": "a key is used for something its key usage does not assert",
    "critical-extension": "a critical extension this implementation does not process",
    "profile": "a certificate breaks a rule of RFC 5280's profile",
    "revoked": "a certificate is revoked",
    "revocation-unknown": "a certificate's revocation status cannot be determined",
    "peer-name": "the end entity's names do not include the expected name",
    "extended-key-usage": "the end entity's extended key usage excludes the purpose",
    "depth": "the path has more intermediates than allowed",
}

SERVER_AUTH, CLIENT_AUTH, ANY_EKU = "1.3.6.1.5.5.7.3.1", "1.3.6.1.5.5.7.3.2", "2.5.29.37.0"
#: RFC 5280 §4.2.1.12: the key usages that are consistent with each purpose it defines.
CONSISTENT = {
    SERVER_AUTH: frozenset({"digitalSignature", "keyEncipherment", "keyAgreement"}),
    CLIENT_AUTH: frozenset({"digitalSignature", "keyAgreement"}),
    "1.3.6.1.5.5.7.3.3": frozenset({"digitalSignature"}),  # code signing
    "1.3.6.1.5.5.7.3.4": frozenset(  # mail
        {"digitalSignature", "nonRepudiation", "keyEncipherment", "keyAgreement"}
    ),
    "1.3.6.1.5.5.7.3.8": frozenset({"digitalSignature", "nonRepudiation"}),  # time stamping
    "1.3.6.1.5.5.7.3.9": frozenset({"digitalSignature", "nonRepudiation"}),  # OCSP signing
}


class PathError(Refusal):
    def __init__(self, code: str, detail: str = "", index: int | None = None) -> None:
        if code not in CODES:
            raise ValueError(f"unknown path code {code!r}")
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = held(detail)
        self.index = index


@dataclasses.dataclass(frozen=True)
class Inputs:
    """§6.1.1's inputs, beyond the path itself and the trust anchor."""

    time: datetime.datetime
    user_initial_policy_set: frozenset = frozenset({ANY_POLICY})
    initial_policy_mapping_inhibit: bool = False
    initial_explicit_policy: bool = False
    initial_any_policy_inhibit: bool = False
    #: 'none', 'available' (check each certificate its issuer's CRL covers) or 'required'
    revocation: str = "none"
    crls: tuple = ()
    #: certificates that may sign a CRL with a key other than the path's (§6.3.3 (f)): each is
    #: used only through a path of its own to the same trust anchor
    crl_signers: tuple = ()
    #: how deep in CRL-signer paths this validation is (bounded by `MAX_SIGNER_DEPTH`)
    depth: int = 0
    #: the purpose the end entity is validated for: an intermediate whose extKeyUsage excludes
    #: it cannot issue for it (EKU nesting, as Go, NSS and webpki apply; RFC 5280 is silent)
    purpose: str | None = None


@dataclasses.dataclass
class Result:
    valid: bool
    code: str
    detail: str = ""
    path: tuple = ()
    anchor: Certificate | None = None
    verified: tuple = ()
    #: the user-constrained policies (RFC 9618 §5.6), as the first certificate of the path names them
    policies: frozenset = frozenset()

    def __bool__(self) -> bool:
        return self.valid


def floor_time(when: datetime.datetime) -> datetime.datetime:
    """Validity is at the resolution of a second (§4.1.2.5): a fraction of one is dropped."""
    if when.tzinfo is None:
        when = when.replace(tzinfo=datetime.UTC)
    return when.astimezone(datetime.UTC).replace(microsecond=0)


# --- signatures -----------------------------------------------------------------------------


class Verifier:
    """Verifies signatures with the first provider that implements the algorithm, and keeps
    every `Verified` record; caches verdicts, since a path search revisits edges."""

    def __init__(self, providers) -> None:
        self.providers = list(providers)
        self.cache: dict = {}
        self.records: dict = {}
        self.calls = 0

    def check(
        self, key: x509.PublicKey, alg_id: x509.AlgorithmId, message: bytes, signature: bytes
    ):
        cache_key = (key.key, key.kind, key.name, key.pss, alg_id, message, signature)
        if cache_key in self.cache:
            return self.cache[cache_key]
        self.calls += 1
        try:
            sig = x509.signature_algorithm(alg_id)
            name = x509.provider_algorithm(sig, key)
        except PkixError as exc:
            verdict = ("unsupported" if exc.code == "unsupported" else "profile", exc.detail)
            self.cache[cache_key] = verdict
            return verdict
        provider = next((p for p in self.providers if p.supports(name)), None)
        if provider is None:
            verdict = ("unsupported", f"no provider implements {name}")
        else:
            try:
                record = provider.verify(
                    name, key.key, message, signature, salt_length=sig.salt_length
                )
                verdict = ("ok", record)
            except CryptoError as exc:
                if exc.code in ("unsupported", "unknown-algorithm"):
                    verdict = ("unsupported", f"{name}: {exc.detail}")
                elif exc.code == "policy":
                    verdict = ("unsupported", f"{name}: the key policy refuses it: {exc.detail}")
                else:
                    verdict = ("signature", f"{name}: {exc.code}")
        self.cache[cache_key] = verdict
        return verdict


# --- name constraints -----------------------------------------------------------------------


def _dns_within(name: str, base: str) -> bool:
    name, base = name.lower().rstrip("."), base.lower()
    return base == "" or name == base or name.endswith("." + base)


def _dns_permitted(name: str, base: str) -> bool:
    # A wildcard stands for every name one label below the rest: all are within the base exactly
    # when the rest is.
    return _dns_within(name[2:] if name.startswith("*.") else name, base)


def _dns_excluded(name: str, base: str) -> bool:
    if name.startswith("*."):
        rest = name[2:].lower()
        # The wildcard stands for every name one label below `rest`: it is excluded if any of
        # them is (the base lies one label below rest) or all are (rest lies within the base).
        return _dns_within(rest, base) or base.lower().partition(".")[2] == rest
    return _dns_within(name, base)


def _host_within(host: str, base: str) -> bool:
    host, base = host.lower(), base.lower()
    if base.startswith("."):
        return host.endswith(base)
    return host == base


def _email_within(mailbox: str, base: str) -> bool:
    """RFC 5280 §4.2.1.10 as RFC 9549 §2.2 and RFC 9598 §6 have it: a constraint is a host or, with a leading period, a
    domain, and an address is held to it by its domain alone, whichever form it has. A constraint that names one mailbox,
    which RFC 9549 has removed, keeps its meaning: an rfc822Name may be that mailbox, and an SmtpUTF8Mailbox never is,
    whose local part is beyond ASCII (RFC 9598 §5: the two forms never match)."""
    local, _, host = mailbox.rpartition("@")
    if "@" in base:
        b_local, _, b_host = base.rpartition("@")
        return local == b_local and host.lower() == b_host.lower()
    return _host_within(host, base)


def _ip_within(address: bytes, base: bytes) -> bool:
    if len(base) != 2 * len(address):
        return False
    half = len(address)
    net, mask = base[:half], base[half:]
    return all((a & m) == (n & m) for a, n, m in zip(address, net, mask))


#: The most name-constraint comparisons one certificate may cost (names x constraints).
MAX_CONSTRAINT_WORK = 1 << 20
#: The most partial paths one search may expand before it ends in a refusal.
MAX_EXPANSIONS = 2048

_COMPARABLE = frozenset(
    {"dNSName", "rfc822Name", "uniformResourceIdentifier", "iPAddress", "directoryName"}
)


def _mailbox(name: GeneralName) -> str | None:
    """The address of an SmtpUTF8Mailbox among the names of a certificate, None for any other name."""
    if name.kind == "otherName" and name.value[0] == x509.SMTP_UTF8_MAILBOX:
        return x509.smtp_utf8_mailbox(name.value[1])
    return None


def _constrained_as(name: GeneralName) -> str:
    """The form whose constraints hold a name: an SmtpUTF8Mailbox is held to those on rfc822Name (RFC 9598 §6)."""
    return "rfc822Name" if _mailbox(name) is not None else name.kind


def _within(name: GeneralName, base: GeneralName, *, excluded: bool) -> bool:
    if name.kind == "dNSName":
        return (_dns_excluded if excluded else _dns_permitted)(name.value, base.value)
    if name.kind == "rfc822Name":
        return _email_within(name.value, base.value)
    if name.kind == "otherName":
        return _email_within(_mailbox(name), base.value)
    if name.kind == "uniformResourceIdentifier":
        host = x509.uri_host(name.value)
        return host is not None and _host_within(host, base.value)
    if name.kind == "iPAddress":
        return _ip_within(name.value, base.value)
    if name.kind == "directoryName":
        return name.value.within(base.value)
    return False


class Constraints:
    """permitted_subtrees and excluded_subtrees (§6.1.2 (b), (c)): the permitted sets of every
    certificate so far, each of which a name of a form it constrains must satisfy, and the union
    of the excluded subtrees."""

    def __init__(self) -> None:
        self.permitted: list[tuple] = []
        self.excluded: list = []

    @property
    def size(self) -> int:
        return sum(len(p) for p in self.permitted) + len(self.excluded)

    def add(self, cert: Certificate) -> None:
        if cert.permitted is not None:
            self.permitted.append(tuple(t.base for t in cert.permitted))
        if cert.excluded:
            self.excluded.extend(t.base for t in cert.excluded)

    def check(self, name: GeneralName) -> str | None:
        kind = _constrained_as(name)
        bases = [b for subtrees in self.permitted for b in subtrees if b.kind == kind]
        bases += [b for b in self.excluded if b.kind == kind]
        if bases and kind not in _COMPARABLE:
            return f"a {kind} name under a constraint on that form, which this implementation cannot compare"
        if bases and kind == "uniformResourceIdentifier" and x509.uri_host(name.value) is None:
            # §4.2.1.10: whether the constraint permits or excludes
            return (
                f"{name.text()} is under a constraint on URIs and has no host that is a domain name"
            )
        for subtrees in self.permitted:
            same = [b for b in subtrees if b.kind == kind]
            if same and not any(_within(name, b, excluded=False) for b in same):
                return f"{name.text()} is outside the permitted subtrees"
        for base in self.excluded:
            if base.kind == kind and _within(name, base, excluded=True):
                return f"{name.text()} is inside the excluded subtree {base.text()}"
        return None


def _names(cert: Certificate) -> list[GeneralName]:
    names = list(cert.subject_alt_names or ())
    if not cert.subject.empty:
        names.append(GeneralName("directoryName", cert.subject))
        names.extend(GeneralName("rfc822Name", e) for e in cert.subject.attributes(EMAIL_ADDRESS))
    return names


# --- the valid-policy graph -----------------------------------------------------------------


@dataclasses.dataclass(eq=False)
class _Node:
    """A policy that is valid at one depth: what satisfies it in the next certificate, and the nodes that it stands under."""

    policy: str
    expected: tuple
    parents: list


class _Graph:
    """RFC 9618's graph in the place of RFC 5280's tree. The tree has a node for each way from its root to a policy, so where
    each of two policies is mapped to both it doubles with every certificate (RFC 9618 §3.2). Here a depth has one node of a
    policy, whatever it stands under, and the whole is no larger than the policies and the mappings of the path. A node that
    leads to none of the last depth is passed over at the end, in `valid`, and not deleted at each step: what comes next is
    decided by the nodes of the last depth alone."""

    def __init__(self) -> None:
        self.depths = [{ANY_POLICY: _Node(ANY_POLICY, (ANY_POLICY,), [])}]

    def certificate(self, policies: tuple, any_policy: bool) -> bool:
        """§6.1.3 (d): one more depth, of a certificate with `policies`, where anyPolicy counts if `any_policy`. Whether a
        policy is valid still."""
        above, here = self.depths[-1], {}
        under: dict[str, list] = {}
        for node in above.values():
            for policy in node.expected:
                under.setdefault(policy, []).append(node)
        of_any = [above[ANY_POLICY]] if ANY_POLICY in above else None
        for policy, _ in policies:
            parents = under.get(policy) or of_any
            if policy != ANY_POLICY and parents:
                here[policy] = _Node(policy, (policy,), parents)
        if any_policy and any(policy == ANY_POLICY for policy, _ in policies):
            for policy, parents in under.items():
                if policy not in here:
                    here[policy] = _Node(policy, (policy,), parents)
        self.depths.append(here)
        return bool(here)

    def mapped(self, mappings: tuple, allowed: bool) -> bool:
        """§6.1.4 (b): the last depth under a certificate's policy mappings. Whether a policy is valid still."""
        here = self.depths[-1]
        said: dict[str, dict] = {}
        for issuer_policy, subject_policy in mappings:
            said.setdefault(issuer_policy, {})[subject_policy] = None
        for policy, expected in said.items():
            if not allowed:
                here.pop(policy, None)
            elif policy in here:
                here[policy].expected = tuple(expected)
            elif ANY_POLICY in here:
                here[policy] = _Node(policy, tuple(expected), here[ANY_POLICY].parents)
        return bool(here)

    def valid(self, user: frozenset) -> frozenset:
        """§6.1.5 (g): the user-constrained policies. A policy is named as it is where it stands under anyPolicy: what a later
        certificate calls it, by a mapping, is that policy still."""
        nodes = list(self.depths[-1].values())
        found = {ANY_POLICY} & self.depths[-1].keys()
        while nodes:
            found.update(
                n.policy
                for n in nodes
                if n.policy != ANY_POLICY and n.parents[0].policy == ANY_POLICY
            )
            nodes = list({id(p): p for n in nodes for p in n.parents}.values())
        if ANY_POLICY in user:
            return frozenset(found)
        return frozenset(user if ANY_POLICY in found else user & found)


# --- one path -------------------------------------------------------------------------------


def _anchor_checks(anchor: Certificate, when: datetime.datetime) -> None:
    """A trust anchor given as a certificate is held to what a CA certificate is: valid now, a
    critical basicConstraints with cA, keyCertSign where it has a key usage, a subject key
    identifier, and no critical extension this implementation does not process."""
    if not anchor.not_before <= when <= anchor.not_after:
        raise PathError("time", "the trust anchor is not valid at the validation time", 0)
    if x509.BASIC_CONSTRAINTS not in anchor.extensions or anchor.ca is not True:
        raise PathError("basic-constraints", "the trust anchor is not a CA (§4.2.1.9)", 0)
    if not anchor.extensions[x509.BASIC_CONSTRAINTS].critical:
        raise PathError(
            "profile", "the trust anchor's basicConstraints is not critical (§4.2.1.9)", 0
        )
    if anchor.key_usage is not None and "keyCertSign" not in anchor.key_usage:
        raise PathError("key-usage", "the trust anchor's key usage lacks keyCertSign", 0)
    if anchor.subject_key_id is None:
        raise PathError("profile", "the trust anchor has no subjectKeyIdentifier (§4.2.1.2)", 0)
    if (
        anchor.self_issued
        and anchor.authority_key_id is not None
        and anchor.authority_key_id != anchor.subject_key_id
    ):
        raise PathError(
            "profile", "a self-issued trust anchor whose authority key identifier is not its own", 0
        )
    if anchor.unprocessed_critical:
        raise PathError(
            "critical-extension", f"the trust anchor's {anchor.unprocessed_critical}", 0
        )
    if anchor.key is None:
        raise PathError("unsupported", f"the trust anchor's key: {anchor.key_error}", 0)


def _self_signed(cert: Certificate, issuer_key) -> bool:
    """Self-issued and signed by its own key (§3.2): the one case §4.2.1.1 lets omit the AKI."""
    return (
        cert.self_issued
        and cert.key is not None
        and issuer_key is not None
        and (cert.key.kind, cert.key.key) == (issuer_key.kind, issuer_key.key)
    )


def validate(path, anchor: Certificate, inputs: Inputs, verifier: Verifier) -> Result:
    """§6.1 over `path` (the certificate the anchor issued first, the target last)."""
    path = tuple(path)
    try:
        policies = _validate(path, anchor, inputs, verifier)
    except PathError as exc:
        return Result(False, exc.code, exc.detail, path, anchor)
    except PkixError as exc:
        # of a name or a value that is read only here: a verdict, as every other refusal
        code = exc.code if exc.code in CODES else "profile"
        return Result(False, code, exc.detail, path, anchor)
    verified = tuple(
        verifier.records.get(c.der) for c in path if verifier.records.get(c.der) is not None
    )
    return Result(True, "ok", "", path, anchor, verified, policies)


def _validate(path: tuple, anchor: Certificate, inputs: Inputs, verifier: Verifier) -> frozenset:
    n = len(path)
    if n == 0:
        raise PathError("no-path", "an empty path")
    if len({cert.der for cert in path}) != n:
        raise PathError("no-path", "a certificate appears twice in the path (§6.1)")
    when = floor_time(inputs.time)
    _anchor_checks(anchor, when)
    # §6.1.2: initialization
    graph: _Graph | None = _Graph()
    constraints = Constraints()
    constraints.add(anchor)  # the anchor's own constraints (RFC 5937 §2): limbo and PKITS agree
    explicit_policy = 0 if inputs.initial_explicit_policy else n + 1
    inhibit_any = 0 if inputs.initial_any_policy_inhibit else n + 1
    policy_mapping = 0 if inputs.initial_policy_mapping_inhibit else n + 1
    working_key, working_issuer = anchor.key, anchor.subject
    max_path_length = n if anchor.path_length is None else min(n, anchor.path_length)
    previous = anchor
    for i, cert in enumerate(path, start=1):
        last = i == n
        if cert.authority_key_id is None and not _self_signed(cert, working_key):
            raise PathError(
                "profile",
                "no authorityKeyIdentifier in a certificate that is not self-signed (§4.2.1.1)",
                i,
            )
        # §6.1.3 (a)(1): the signature
        verdict, detail = verifier.check(
            working_key, cert.signature_algorithm, cert.tbs, cert.signature
        )
        if verdict != "ok":
            raise PathError(
                verdict, f"certificate {i}: {detail}" if isinstance(detail, str) else str(detail), i
            )
        verifier.records[cert.der] = detail
        # (a)(2): validity
        if not cert.not_before <= when <= cert.not_after:
            raise PathError("time", f"certificate {i} is not valid at {when.isoformat()}", i)
        # (a)(3): revocation
        _revocation(cert, previous, anchor, inputs, verifier, when, i)
        # (a)(4): name chaining
        if not cert.issuer.matches(working_issuer):
            raise PathError(
                "name-chaining", f"certificate {i}'s issuer is not {working_issuer.text()}", i
            )
        # (b), (c): name constraints, except for a self-issued intermediate
        if last or not cert.self_issued:
            names = _names(cert)
            work = len(names) * constraints.size
            if work > MAX_CONSTRAINT_WORK:
                # OpenSSL's bound (NAME_CHECK_MAX): past it the check is a denial of service
                raise PathError(
                    "budget",
                    f"certificate {i}: {work} name-constraint comparisons, past {MAX_CONSTRAINT_WORK}",
                    i,
                )
            for name in names:
                problem = constraints.check(name)
                if problem:
                    raise PathError("name-constraints", f"certificate {i}: {problem}", i)
        # (d), (e), (f): the valid-policy graph
        if (
            cert.policies is None
            or graph is not None
            and not graph.certificate(
                cert.policies, inhibit_any > 0 or (not last and cert.self_issued)
            )
        ):
            graph = None
        if explicit_policy <= 0 and graph is None:
            raise PathError(
                "policy",
                f"certificate {i}: no valid policy where an explicit policy is required",
                i,
            )
        if not last:
            # §6.1.4: preparation for certificate i+1
            if cert.version != 2:
                raise PathError(
                    "basic-constraints",
                    f"certificate {i} is a v{cert.version + 1} CA certificate",
                    i,
                )
            if x509.BASIC_CONSTRAINTS not in cert.extensions or cert.ca is not True:
                raise PathError(
                    "basic-constraints", f"certificate {i} issues certificates but is not a CA", i
                )
            if cert.subject_key_id is None:
                raise PathError(
                    "profile",
                    f"certificate {i} is a CA without a subjectKeyIdentifier (§4.2.1.2)",
                    i,
                )
            if cert.policy_mappings is not None:
                for issuer_policy, subject_policy in cert.policy_mappings:
                    if ANY_POLICY in (issuer_policy, subject_policy):
                        raise PathError("policy", f"certificate {i} maps anyPolicy (§6.1.4 (a))", i)
                if graph is not None and not graph.mapped(cert.policy_mappings, policy_mapping > 0):
                    graph = None
            working_issuer, working_key = cert.subject, cert.key
            if working_key is None:
                raise PathError("unsupported", f"certificate {i}'s key: {cert.key_error}", i)
            constraints.add(cert)
            if not cert.self_issued:
                explicit_policy = max(explicit_policy - 1, 0) if explicit_policy else 0
                policy_mapping = max(policy_mapping - 1, 0) if policy_mapping else 0
                inhibit_any = max(inhibit_any - 1, 0) if inhibit_any else 0
            if (
                cert.require_explicit_policy is not None
                and cert.require_explicit_policy < explicit_policy
            ):
                explicit_policy = cert.require_explicit_policy
            if (
                cert.inhibit_policy_mapping is not None
                and cert.inhibit_policy_mapping < policy_mapping
            ):
                policy_mapping = cert.inhibit_policy_mapping
            if cert.inhibit_any_policy is not None and cert.inhibit_any_policy < inhibit_any:
                inhibit_any = cert.inhibit_any_policy
            if not cert.self_issued:
                if max_path_length <= 0:
                    raise PathError(
                        "path-length", f"certificate {i} is past a pathLenConstraint", i
                    )
                max_path_length -= 1
            if cert.path_length is not None and cert.path_length < max_path_length:
                max_path_length = cert.path_length
            if cert.key_usage is not None and "keyCertSign" not in cert.key_usage:
                raise PathError(
                    "key-usage", f"certificate {i} issues certificates without keyCertSign", i
                )
            if (
                inputs.purpose is not None
                and cert.ext_key_usage is not None
                and inputs.purpose not in cert.ext_key_usage
                and ANY_EKU not in cert.ext_key_usage
            ):
                raise PathError(
                    "extended-key-usage",
                    f"certificate {i}'s extKeyUsage excludes {inputs.purpose}",
                    i,
                )
            if cert.unprocessed_critical:
                raise PathError(
                    "critical-extension", f"certificate {i}: {cert.unprocessed_critical}", i
                )
            previous = cert
        else:
            if cert.permitted is not None or cert.excluded:
                if cert.ca is not True:
                    raise PathError(
                        "profile",
                        "nameConstraints in an end entity (§4.2.1.10: CA certificates only)",
                        i,
                    )
            # §6.1.5: wrap-up
            if explicit_policy:
                explicit_policy -= 1
            if cert.require_explicit_policy == 0:
                explicit_policy = 0
            if cert.unprocessed_critical:
                raise PathError(
                    "critical-extension", f"the end entity: {cert.unprocessed_critical}", i
                )
            valid = (
                graph.valid(inputs.user_initial_policy_set) if graph is not None else frozenset()
            )
            if explicit_policy <= 0 and not valid:
                raise PathError("policy", "no valid policy in the user's initial policy set", i)
    return valid


# --- revocation (§6.3, the subset this implementation processes) -----------------------------

CRL_NUMBER, DELTA_CRL_INDICATOR, ISSUING_DISTRIBUTION_POINT = "2.5.29.20", "2.5.29.27", "2.5.29.28"
REASON_CODE, INVALIDITY_DATE, CERTIFICATE_ISSUER, HOLD_INSTRUCTION = (
    "2.5.29.21",
    "2.5.29.24",
    "2.5.29.29",
    "2.5.29.23",
)
_CRL_PROCESSED = frozenset(
    {
        CRL_NUMBER,
        x509.AUTHORITY_KEY_ID,
        ISSUING_DISTRIBUTION_POINT,
        x509.ISSUER_ALT_NAME,
        x509.FRESHEST_CRL,
    }
)
#: Of the entry extensions the reason is processed, and the date of invalidity, which says nothing about the status. The
#: hold instruction of RFC 3280 is none of RFC 5280's, and a certificate's issuer (an indirect CRL) is refused by name.
#: The reasons of a ReasonFlags (§4.2.1.13) by their bits; bit 0 is unused.
ALL_REASONS = frozenset(range(1, 9))


def _reasons(flags) -> frozenset:
    octets = bytes(flags.octets)
    bits = 8 * len(octets) - getattr(flags, "unused", 0)
    return frozenset(i for i in range(1, min(bits, 9)) if octets[i // 8] >> (7 - i % 8) & 1)


@dataclasses.dataclass(frozen=True)
class Crl:
    der: bytes
    tbs: bytes
    signature_algorithm: x509.AlgorithmId
    issuer: Name
    this_update: datetime.datetime
    next_update: datetime.datetime | None
    revoked: dict  # serial -> (date, reason or None)
    extensions: dict
    entry_critical: tuple  # unprocessed critical entry extensions, by serial
    signature: bytes
    number: int | None
    only_user: bool = False
    only_ca: bool = False
    only_attribute: bool = False
    indirect: bool = False
    #: the issuingDistributionPoint's onlySomeReasons, or None where the CRL is of every reason
    reasons: frozenset | None = None
    delta: bool = False
    #: the issuingDistributionPoint's names, or None when it names none
    idp_names: tuple | None = None


def read_crl(der: bytes) -> Crl:
    node, value = x509._der(
        (x509.EXPLICIT, "CertificateList"), der, "CertificateList", x509.MAX_CRL
    )
    tbs = value["toBeSigned"]
    outer = x509.AlgorithmId.read(value["algorithmIdentifier"])
    inner = x509.AlgorithmId.read(tbs["signature"])
    if outer != inner:
        raise PkixError(
            "profile", "the CRL's two signature algorithm identifiers differ (§5.1.1.2)"
        )
    issuer = x509._name(tbs["issuer"])
    if issuer.empty:
        raise PkixError("profile", "a CRL's issuer is an empty name (§5.1.2.3)")
    this_update = x509.time(tbs["thisUpdate"], "thisUpdate")
    next_update = x509.time(tbs["nextUpdate"], "nextUpdate") if "nextUpdate" in tbs else None
    extensions: dict = {}
    for item in tbs.get("crlExtensions") or ():
        ext = x509.Extension(
            x509.oid(item["extnID"]), bool(item.get("critical", False)), bytes(item["extnValue"])
        )
        if ext.oid in extensions:
            raise PkixError("profile", f"the CRL extension {ext.oid} appears twice")
        extensions[ext.oid] = ext
    v2 = int(tbs.get("version", 0)) == 1
    if "version" in tbs and not v2:
        raise PkixError("profile", "a CRL's version, where it has one, is v2 (§5.1.2.1)")
    if extensions and not v2:
        raise PkixError("profile", "CRL extensions need v2 (§5.1.2.1)")
    idp = {}
    if ISSUING_DISTRIBUTION_POINT in extensions:
        if extensions[ISSUING_DISTRIBUTION_POINT].value == b"\x30\x00":
            raise PkixError("profile", "an issuingDistributionPoint that says nothing (§5.2.5)")
        idp = x509._ext_value(
            "IssuingDistributionPoint",
            extensions[ISSUING_DISTRIBUTION_POINT].value,
            "issuingDistributionPoint",
        )
        only = ("onlyContainsUserCerts", "onlyContainsCACerts", "onlyContainsAttributeCerts")
        if sum(bool(idp.get(field)) for field in only) > 1:
            raise PkixError("profile", "an issuingDistributionPoint of more than one kind (§5.2.5)")
    if "revokedCertificates" in tbs and not tbs["revokedCertificates"]:
        raise PkixError("profile", "an empty list of revoked certificates (§5.1.2.6: absent)")
    revoked: dict = {}
    entry_critical = []
    for entry in tbs.get("revokedCertificates") or ():
        serial = int(entry["userCertificate"])
        if serial in revoked and not idp.get("indirectCRL"):
            # in an indirect CRL two issuers may have given one number (§5.3.3)
            raise PkixError("profile", f"the serial number {serial} is listed twice")
        reason = None
        seen = set()
        if "crlEntryExtensions" in entry and not v2:
            raise PkixError("profile", "CRL entry extensions need v2 (§5.1.2.1)")
        for item in entry.get("crlEntryExtensions") or ():
            ext_oid = x509.oid(item["extnID"])
            if ext_oid in seen:
                raise PkixError("profile", f"a CRL entry extension {ext_oid} appears twice")
            seen.add(ext_oid)
            if ext_oid == REASON_CODE:
                reason = int(x509._ext_value("CRLReason", bytes(item["extnValue"]), "reasonCode"))
            elif ext_oid == INVALIDITY_DATE:
                _invalidity_date(bytes(item["extnValue"]))
            elif ext_oid == CERTIFICATE_ISSUER:
                entry_critical.append((serial, "certificateIssuer (an indirect CRL)"))
            elif item.get("critical"):
                entry_critical.append((serial, ext_oid))
        revoked.setdefault(serial, (x509.time(entry["revocationDate"], "revocationDate"), reason))
    number = None
    if CRL_NUMBER in extensions:
        if extensions[CRL_NUMBER].critical:
            raise PkixError("profile", "cRLNumber is marked critical (§5.2.3)")
        number = int(x509._ext_value("CRLNumber", extensions[CRL_NUMBER].value, "cRLNumber"))
    sig_bits = value["signature"]
    idp_names = (
        _dp_names(idp.get("distributionPoint"), issuer) if "distributionPoint" in idp else None
    )
    return Crl(
        bytes(der),
        x509.encode_tlv(node.children[0]),
        inner,
        issuer,
        this_update,
        next_update,
        revoked,
        extensions,
        tuple(entry_critical),
        bytes(sig_bits.octets),
        number,
        only_user=bool(idp.get("onlyContainsUserCerts")),
        only_ca=bool(idp.get("onlyContainsCACerts")),
        only_attribute=bool(idp.get("onlyContainsAttributeCerts")),
        indirect=bool(idp.get("indirectCRL")),
        reasons=_reasons(idp["onlySomeReasons"]) if "onlySomeReasons" in idp else None,
        delta=DELTA_CRL_INDICATOR in extensions,
        idp_names=idp_names,
    )


def _invalidity_date(der: bytes) -> None:
    """§5.3.2: a GeneralizedTime in the form of §5.1.2.4."""
    try:
        text = x509.decode_one(der).content.decode("ascii") if der[:1] == b"\x18" else ""
    except Exception:  # no TLV, or no text: structured below (L1)
        text = ""
    if not x509._GENERALIZED.match(text):
        raise PkixError("der", "an invalidityDate is a GeneralizedTime with seconds and Z")


def _dp_names(value, crl_issuer: Name) -> tuple:
    """A DistributionPointName as general names: its fullName, or nameRelativeToCRLIssuer as the
    CRL issuer's name with one more RDN (§4.2.1.13)."""
    kind, inner = value
    if kind == "fullName":
        return x509._general_names(inner, "a distribution point's fullName")
    if kind == "nameRelativeToCRLIssuer":
        rdn = x509._name(("rdnSequence", [inner])).rdns[0]
        return (GeneralName("directoryName", Name(crl_issuer.rdns + (rdn,))),)
    raise PkixError("unsupported", f"a distribution point name of the form {kind}")


def _spelled(name: GeneralName) -> tuple:
    """What two names of a distribution point have alike if they are one."""
    return name.kind, name.value.key if name.kind == "directoryName" else name.value


def _cert_points(cert: Certificate) -> list:
    """The points that a CRL of the certificate's issuer may be of, as (names, reasons or None for all): each of its
    distribution points, and the one that the last paragraph of §6.3.3 assumes for a CRL which none of them names: the
    issuer's name with those of the certificate's issuerAltName, every reason. A point with a cRLIssuer is for an
    indirect CRL, and is none of them."""
    points = [((GeneralName("directoryName", cert.issuer), *(cert.issuer_alt_names or ())), None)]
    for dp in cert.crl_distribution_points or ():
        if "distributionPoint" in dp and "cRLIssuer" not in dp:
            reasons = _reasons(dp["reasons"]) if "reasons" in dp else None
            points.append((_dp_names(dp["distributionPoint"], cert.issuer), reasons))
    return points


def _covered(crl: Crl, points: list) -> frozenset:
    """The reasons that a CRL decides for a certificate with these points: §6.3.3 (d)'s interim mask, over every point
    that the CRL is of. A CRL that names its distribution point is of the points that have one of its names ((b)(2)(i)),
    one that names none is of each."""
    of_the_crl = None if crl.idp_names is None else set(map(_spelled, crl.idp_names))
    mask: set = set()
    for names, reasons in points:
        if of_the_crl is not None and of_the_crl.isdisjoint(map(_spelled, names)):
            continue
        if crl.reasons is None and reasons is None:
            mask |= ALL_REASONS
        elif crl.reasons is None or reasons is None:
            mask |= reasons if crl.reasons is None else crl.reasons
        else:
            mask |= crl.reasons & reasons
    return frozenset(mask)


def _may_sign_crls(cert: Certificate) -> bool:
    """§6.3.3 (f) as RFC 10007 §4 has it: a version 3 certificate has a key usage, and cRLSign in it."""
    return cert.version != 2 or (cert.key_usage is not None and "cRLSign" in cert.key_usage)


MAX_SIGNER_DEPTH = 2


def _revocation(
    cert: Certificate,
    issuer: Certificate,
    anchor: Certificate,
    inputs: Inputs,
    verifier: Verifier,
    when: datetime.datetime,
    i: int,
) -> None:
    if inputs.revocation == "none" or cert.no_revocation:
        return  # RFC 9608 §4: the step is skipped for a certificate that says so
    candidates = [c for c in inputs.crls if c.issuer.matches(cert.issuer)]
    if any(c.delta for c in candidates):
        # A delta CRL could revoke what the complete one does not; this implementation does not
        # combine them, so it cannot decide (fail closed, §6.3.3 (c)). A freshestCRL in the certificate
        # says where one might be found, and refuses nothing while none is at hand.
        raise PathError(
            "revocation-unknown",
            f"certificate {i}: a delta CRL, which this implementation does not process",
            i,
        )
    named = [
        name.value
        for dp in cert.crl_distribution_points or ()
        if "cRLIssuer" in dp
        for name in x509._general_names(dp["cRLIssuer"], "cRLIssuer")
        if name.kind == "directoryName"
    ]
    if any(crl.issuer.matches(issuer_name) for crl in inputs.crls for issuer_name in named):
        raise PathError(
            "revocation-unknown",
            f"certificate {i}: a CRL of the cRLIssuer of a distribution point (an indirect CRL)",
            i,
        )
    points = _cert_points(cert)
    decided: frozenset = frozenset()
    problems = []
    for crl in candidates:
        why = _crl_unusable(crl, cert, issuer, anchor, inputs, verifier, when)
        mask = _covered(crl, points) if why is None else frozenset()
        if why is None and not mask:
            why = "a CRL whose distribution point is none of the certificate's"
        if why is not None:
            problems.append(why)
            continue
        if cert.serial in crl.revoked:
            raise PathError("revoked", f"certificate {i} (serial {cert.serial}) is revoked", i)
        decided |= mask
    if decided >= ALL_REASONS:
        return
    if decided:
        # §6.3.3: the status is determined when the CRLs are of every reason between them
        raise PathError(
            "revocation-unknown", f"certificate {i}: its CRLs are of some reasons alone", i
        )
    if problems:
        raise PathError("revocation-unknown", f"certificate {i}: {problems[0]}", i)
    if inputs.revocation == "required":
        raise PathError("revocation-unknown", f"certificate {i}: no CRL from its issuer", i)


def _crl_unusable(
    crl: Crl,
    cert: Certificate,
    issuer: Certificate,
    anchor: Certificate,
    inputs: Inputs,
    verifier: Verifier,
    when: datetime.datetime,
) -> str | None:
    if crl.indirect:
        return "an indirect CRL (this implementation reads CRLs its certificates' issuers sign)"
    if crl.only_user and cert.is_ca or crl.only_ca and not cert.is_ca or crl.only_attribute:
        return "a CRL whose scope excludes the certificate"
    unknown = sorted(o for o, e in crl.extensions.items() if e.critical and o not in _CRL_PROCESSED)
    if unknown:
        return f"a CRL with the critical extension {unknown}"
    if crl.entry_critical:
        # §5.3: such a CRL decides the status of no certificate
        return f"a CRL with the critical entry extension {crl.entry_critical[0][1]}, which is not processed"
    if crl.number is None:
        return "a CRL without a cRLNumber (§5.2.3)"
    if crl.this_update > when:
        return "a CRL issued after the validation time"
    if crl.next_update is not None and crl.next_update < when:
        return "a CRL whose nextUpdate is past"
    if issuer.key is not None:
        verdict, detail = verifier.check(
            issuer.key, crl.signature_algorithm, crl.tbs, crl.signature
        )
        if verdict == "ok":
            if not _may_sign_crls(issuer):
                return "a CRL signed by a key whose certificate does not assert cRLSign (RFC 10007)"
            return None
    else:
        detail = f"the issuer's key: {issuer.key_error}"
    # §6.3.3 (f): another key of the same CA may sign its CRLs; its certificate needs a path of its
    # own to the same trust anchor, revocation included.
    if inputs.depth < MAX_SIGNER_DEPTH:
        for signer in inputs.crl_signers:
            if (
                signer.der == issuer.der
                or not signer.subject.matches(crl.issuer)
                or signer.key is None
            ):
                continue
            verdict, _ = verifier.check(signer.key, crl.signature_algorithm, crl.tbs, crl.signature)
            if verdict != "ok":
                continue
            if not _may_sign_crls(signer):
                return "a CRL signed by a key whose certificate does not assert cRLSign (RFC 10007)"
            nested = dataclasses.replace(inputs, depth=inputs.depth + 1)
            others = [c for c in inputs.crl_signers if c.der != signer.der]
            result = verify(
                signer, others, [anchor], nested, verifier.providers, Role(purpose=None)
            )
            if result.valid:
                return None
            return f"a CRL signer whose own path does not validate ({result.code}: {result.detail})"
    return f"a CRL whose signature does not verify ({detail})"


# --- path building, and the end entity -----------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Role:
    """What a validation asks of the end entity (limbo's SERVER and CLIENT kinds)."""

    purpose: str | None = SERVER_AUTH
    peer_name: GeneralName | None = None
    key_usage: frozenset = frozenset()
    max_intermediates: int = 8


def peer_name(kind: str, value: str) -> GeneralName:
    """A reference identifier (RFC 9525 §6.1). A DNS name is in ASCII, an internationalized one by its A-labels (§6.3 has
    U-labels converted before any check), and has no wildcard, which is a presented name's; a mailbox is RFC 5280's."""
    if kind == "DNS":
        if not x509.dns_name_ok(value[:-1] if value.endswith(".") else value, wildcard=False):
            raise PathError(
                "peer-name",
                f"{x509.value_shown(value)} is no DNS name in ASCII (RFC 9525 §6.3: A-labels)",
            )
        return GeneralName("dNSName", value)
    if kind == "IP":
        try:
            return GeneralName("iPAddress", ipaddress.ip_address(value).packed)
        except ValueError:
            raise PathError("peer-name", f"{x509.value_shown(value)} is no IP address") from None
    if kind == "RFC822":
        if not x509.mailbox_ok(value):
            raise PathError("peer-name", f"{x509.value_shown(value)} is no mailbox (§4.2.1.6)")
        return GeneralName("rfc822Name", value)
    raise ValueError(f"unknown peer name kind {kind!r}")


def _dns_matches(pattern: str, name: str) -> bool:
    """RFC 9525 §6.3: a presented DNS name against a reference one, label for label without case; a wildcard only as
    the whole leftmost label, standing for exactly one label."""
    pattern, name = pattern.lower().rstrip("."), name.lower().rstrip(".")
    if pattern.startswith("*."):
        head, _, rest = name.partition(".")
        return bool(head) and rest == pattern[2:]
    return pattern == name


def names(cert: Certificate, peer: GeneralName) -> bool:
    """Whether a certificate names a peer, among its subjectAltNames of the same kind."""
    sans = [n for n in (cert.subject_alt_names or ()) if n.kind == peer.kind]
    if peer.kind == "dNSName":
        return any(_dns_matches(n.value, peer.value) for n in sans)
    if peer.kind == "rfc822Name":
        return any(_email_within(peer.value, n.value) and "@" in n.value for n in sans)
    return any(n.value == peer.value for n in sans)


def _end_entity(cert: Certificate, role: Role) -> None:
    if role.purpose is not None and cert.ext_key_usage is not None:
        if role.purpose not in cert.ext_key_usage and ANY_EKU not in cert.ext_key_usage:
            raise PathError(
                "extended-key-usage", f"the end entity's extKeyUsage lacks {role.purpose}"
            )
    for bit in role.key_usage:
        if cert.key_usage is not None and bit not in cert.key_usage:
            raise PathError("key-usage", f"the end entity's key usage lacks {bit}")
    wanted = CONSISTENT.get(role.purpose)
    if (
        wanted is not None
        and cert.key_usage is not None
        and cert.ext_key_usage is not None
        and not cert.key_usage & wanted
    ):
        # §4.2.1.12: a certificate with both extensions is used for what is consistent with both
        raise PathError(
            "key-usage", f"the end entity's key usage is consistent with no use for {role.purpose}"
        )
    if role.peer_name is not None and not names(cert, role.peer_name):
        raise PathError("peer-name", f"the end entity does not name {role.peer_name.text()}")


def _aki_matches(cert: Certificate, issuer: Certificate) -> bool:
    return (
        cert.authority_key_id is None
        or issuer.subject_key_id is None
        or cert.authority_key_id == issuer.subject_key_id
    )


class Pool:
    """Certificates by their subjects, for a search looks at those alone that may have issued what it has. Made once where many
    certificates are looked up in it."""

    def __init__(self, certificates) -> None:
        self.certificates = tuple(certificates)
        self.by_subject: dict[tuple, list] = {}
        for cert in self.certificates:
            self.by_subject.setdefault(cert.subject.key, []).append(cert)


def verify(
    target: Certificate,
    intermediates,
    anchors,
    inputs: Inputs,
    providers,
    role: Role = Role(),
    budget: int = 256,
) -> Result:
    """Build the paths from `target` to one of `anchors` through `intermediates` (certificates, or a `Pool` of them), validate
    each in turn, and check the end entity; the first path that holds, or the most telling refusal."""
    verifier = Verifier(providers)
    pool = intermediates if isinstance(intermediates, Pool) else Pool(intermediates)
    if inputs.revocation != "none" and not inputs.crl_signers:
        signers = tuple(c for c in pool.certificates if c.der != target.der)
        inputs = dataclasses.replace(inputs, crl_signers=signers)
    if role.purpose is not None and inputs.purpose is None:
        inputs = dataclasses.replace(inputs, purpose=role.purpose)
    best: Result | None = None
    tried = 0
    found_any = False

    def better(result: Result) -> None:
        nonlocal best
        if best is None or len(result.path) >= len(best.path):
            best = result

    stack: list[tuple[Certificate, ...]] = [(target,)]
    expansions = 0
    while stack:
        chain = stack.pop()
        expansions += 1
        if expansions > MAX_EXPANSIONS:
            return Result(False, "budget", f"more than {MAX_EXPANSIONS} partial paths expanded")
        top = chain[-1]
        if sum(1 for c in chain[1:] if not c.self_issued) > role.max_intermediates:
            better(
                Result(
                    False,
                    "depth",
                    f"more than {role.max_intermediates} intermediates",
                    tuple(reversed(chain)),
                )
            )
            continue
        for anchor in anchors:
            if (
                anchor.subject.matches(top.issuer)
                and _aki_matches(top, anchor)
                and anchor.der not in {c.der for c in chain}
            ):
                found_any = True
                tried += 1
                if tried > budget:
                    return Result(False, "budget", f"more than {budget} candidate paths")
                result = validate(tuple(reversed(chain)), anchor, inputs, verifier)
                if result.valid:
                    try:
                        _end_entity(target, role)
                    except PathError as exc:
                        return Result(
                            False, exc.code, exc.detail, result.path, anchor, result.verified
                        )
                    return result
                better(result)
        seen = {c.der for c in chain}
        nexts = [
            c
            for c in pool.by_subject.get(top.issuer.key, ())
            if c.der not in seen and _aki_matches(top, c)
        ]
        if len(stack) + len(nexts) > 4 * budget:
            return Result(False, "budget", "the pool of intermediates is past the search budget")
        for c in reversed(nexts):
            stack.append(chain + (c,))
    if best is not None:
        return best
    return Result(
        False, "no-path", "no trust anchor issues any path from the target" if not found_any else ""
    )

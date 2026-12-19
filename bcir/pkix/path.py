"""IF-20: certification path validation (RFC 5280 §6), revocation from CRLs (§6.3), path
building, and the end-entity checks of a TLS server or client.

`validate()` is §6.1's algorithm over one prospective path: basic certificate processing
(§6.1.3), preparation for the next certificate (§6.1.4) and wrap-up (§6.1.5), with the
valid-policy tree, name constraints over every name form, and the inhibit counters as the RFC
states them. Signatures are verified by an IF-19 provider (`bcir.crypto`), and every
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
    "policy": "the valid-policy tree is empty where an explicit policy is required",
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


class PathError(Exception):
    def __init__(self, code: str, detail: str = "", index: int | None = None) -> None:
        if code not in CODES:
            raise ValueError(f"unknown path code {code!r}")
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail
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
        cache_key = (repr(key.key), key.kind, alg_id, message, signature)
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


def _within(name: GeneralName, base: GeneralName, *, excluded: bool) -> bool:
    if name.kind == "dNSName":
        return (_dns_excluded if excluded else _dns_permitted)(name.value, base.value)
    if name.kind == "rfc822Name":
        return _email_within(name.value, base.value)
    if name.kind == "uniformResourceIdentifier":
        host = x509.uri_host(name.value)
        return host is not None and not host.startswith("[") and _host_within(host, base.value)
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
        for subtrees in self.permitted:
            same = [b for b in subtrees if b.kind == name.kind]
            if not same:
                continue
            if name.kind not in _COMPARABLE:
                return f"a {name.kind} name under a constraint on that form, which this implementation cannot compare"
            if not any(_within(name, b, excluded=False) for b in same):
                return f"{name.text()} is outside the permitted subtrees"
        for base in self.excluded:
            if base.kind != name.kind:
                continue
            if name.kind not in _COMPARABLE:
                return f"a {name.kind} name under a constraint on that form, which this implementation cannot compare"
            if _within(name, base, excluded=True):
                return f"{name.text()} is inside the excluded subtree {base.text()}"
        return None


def _names(cert: Certificate) -> list[GeneralName]:
    names = list(cert.subject_alt_names or ())
    if not cert.subject.empty:
        names.append(GeneralName("directoryName", cert.subject))
        names.extend(GeneralName("rfc822Name", e) for e in cert.subject.attributes(EMAIL_ADDRESS))
    return names


# --- the valid-policy tree ------------------------------------------------------------------


@dataclasses.dataclass
class _Node:
    policy: str
    qualifiers: tuple
    expected: set
    depth: int
    parent: _Node | None = None
    children: list = dataclasses.field(default_factory=list)

    def add(self, policy: str, qualifiers: tuple, expected: set) -> _Node:
        child = _Node(policy, qualifiers, expected, self.depth + 1, self)
        self.children.append(child)
        return child


def _at(root: _Node | None, depth: int) -> list[_Node]:
    if root is None:
        return []
    level = [root]
    for _ in range(depth):
        level = [c for n in level for c in n.children]
    return level


def _prune(root: _Node | None, depth: int) -> _Node | None:
    """Delete every node above `depth` without children, repeatedly (§6.1.3 (d)(3))."""
    if root is None:
        return None
    for d in range(depth - 1, -1, -1):
        for node in _at(root, d):
            if not node.children and node.parent is not None:
                node.parent.children.remove(node)
    if depth > 0 and not root.children:
        return None
    return root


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
        and (cert.key.kind, repr(cert.key.key)) == (issuer_key.kind, repr(issuer_key.key))
    )


def validate(path, anchor: Certificate, inputs: Inputs, verifier: Verifier) -> Result:
    """§6.1 over `path` (the certificate the anchor issued first, the target last)."""
    path = tuple(path)
    try:
        policies = _validate(path, anchor, inputs, verifier)
    except PathError as exc:
        return Result(False, exc.code, exc.detail, path, anchor)
    verified = tuple(
        verifier.records.get(c.der) for c in path if verifier.records.get(c.der) is not None
    )
    return Result(True, "ok", "", path, anchor, verified, policies)


def _validate(path: tuple, anchor: Certificate, inputs: Inputs, verifier: Verifier) -> frozenset:
    n = len(path)
    if n == 0:
        raise PathError("no-path", "an empty path")
    when = floor_time(inputs.time)
    _anchor_checks(anchor, when)
    # §6.1.2: initialization
    tree: _Node | None = _Node(ANY_POLICY, (), {ANY_POLICY}, 0)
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
        # (d), (e), (f): the valid-policy tree
        if cert.policies is not None and tree is not None:
            parents = _at(tree, i - 1)
            any_qualifiers = None
            for policy, qualifiers in cert.policies:
                if policy == ANY_POLICY:
                    any_qualifiers = qualifiers
                    continue
                matched = [p for p in parents if policy in p.expected]
                if matched:
                    for p in matched:
                        p.add(policy, qualifiers, {policy})
                else:
                    for p in parents:
                        if p.policy == ANY_POLICY:
                            p.add(policy, qualifiers, {policy})
            if any_qualifiers is not None and (inhibit_any > 0 or (not last and cert.self_issued)):
                for p in parents:
                    present = {c.policy for c in p.children}
                    for expected in sorted(p.expected):
                        if expected not in present:
                            p.add(expected, any_qualifiers, {expected})
            tree = _prune(tree, i)
        elif cert.policies is None:
            tree = None
        if explicit_policy <= 0 and tree is None:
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
                tree = _map_policies(tree, cert.policy_mappings, policy_mapping, i)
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
            tree = _intersect(tree, inputs.user_initial_policy_set, n)
            if explicit_policy <= 0 and tree is None:
                raise PathError("policy", "no valid policy in the user's initial policy set", i)
    return frozenset(node.policy for node in _at(tree, n)) if tree is not None else frozenset()


def _map_policies(tree: _Node | None, mappings: tuple, policy_mapping: int, i: int) -> _Node | None:
    if tree is None:
        return None
    mapped: dict[str, set] = {}
    for issuer_policy, subject_policy in mappings:
        mapped.setdefault(issuer_policy, set()).add(subject_policy)
    level = _at(tree, i)
    for issuer_policy, targets in mapped.items():
        nodes = [nd for nd in level if nd.policy == issuer_policy]
        if policy_mapping > 0:
            if nodes:
                for nd in nodes:
                    nd.expected = set(targets)
            else:
                any_nodes = [nd for nd in level if nd.policy == ANY_POLICY]
                for nd in any_nodes:
                    nd.parent.add(issuer_policy, nd.qualifiers, set(targets))
        else:
            for nd in nodes:
                nd.parent.children.remove(nd)
            tree = _prune(tree, i)
            if tree is None:
                return None
            level = _at(tree, i)
    return tree


def _intersect(tree: _Node | None, user: frozenset, n: int) -> _Node | None:
    """§6.1.5 (g): the valid-policy tree intersected with the user-initial-policy-set."""
    if tree is None or ANY_POLICY in user:
        return tree
    # the valid_policy_node_set: nodes whose parent's valid_policy is anyPolicy
    node_set = []
    frontier = [tree]
    while frontier:
        nd = frontier.pop()
        for c in nd.children:
            if nd.policy == ANY_POLICY:
                node_set.append(c)
            if c.policy == ANY_POLICY:
                frontier.append(c)
    for nd in node_set:
        if (
            nd.policy != ANY_POLICY
            and nd.policy not in user
            and nd.parent is not None
            and nd in nd.parent.children
        ):
            nd.parent.children.remove(nd)
    leaves_any = [nd for nd in _at(tree, n) if nd.policy == ANY_POLICY]
    if leaves_any:
        present = {nd.policy for nd in node_set}
        for leaf in leaves_any:
            for policy in sorted(user):
                if policy not in present:
                    leaf.parent.add(policy, leaf.qualifiers, {policy})
            leaf.parent.children.remove(leaf)
    return _prune(tree, n)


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
_ENTRY_PROCESSED = frozenset({REASON_CODE, INVALIDITY_DATE, HOLD_INSTRUCTION})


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
    partial_reasons: bool = False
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
    if extensions and int(tbs.get("version", 0)) != 1:
        raise PkixError("profile", "CRL extensions need v2 (§5.1.2.1)")
    revoked: dict = {}
    entry_critical = []
    for entry in tbs.get("revokedCertificates") or ():
        serial = int(entry["userCertificate"])
        if serial in revoked:
            raise PkixError("profile", f"the serial number {serial} is listed twice")
        reason = None
        seen = set()
        for item in entry.get("crlEntryExtensions") or ():
            ext_oid = x509.oid(item["extnID"])
            if ext_oid in seen:
                raise PkixError("profile", f"a CRL entry extension {ext_oid} appears twice")
            seen.add(ext_oid)
            if ext_oid == REASON_CODE:
                reason = int(x509._ext_value("CRLReason", bytes(item["extnValue"]), "reasonCode"))
            elif ext_oid == CERTIFICATE_ISSUER:
                entry_critical.append((serial, "certificateIssuer (an indirect CRL)"))
            elif item.get("critical") and ext_oid not in _ENTRY_PROCESSED:
                entry_critical.append((serial, ext_oid))
        revoked[serial] = (x509.time(entry["revocationDate"], "revocationDate"), reason)
    number = None
    if CRL_NUMBER in extensions:
        if extensions[CRL_NUMBER].critical:
            raise PkixError("profile", "cRLNumber is marked critical (§5.2.3)")
        number = int(x509._ext_value("CRLNumber", extensions[CRL_NUMBER].value, "cRLNumber"))
    idp = {}
    if ISSUING_DISTRIBUTION_POINT in extensions:
        idp = x509._ext_value(
            "IssuingDistributionPoint",
            extensions[ISSUING_DISTRIBUTION_POINT].value,
            "issuingDistributionPoint",
        )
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
        partial_reasons="onlySomeReasons" in idp,
        delta=DELTA_CRL_INDICATOR in extensions,
        idp_names=idp_names,
    )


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


def _same_name(a: GeneralName, b: GeneralName) -> bool:
    if a.kind != b.kind:
        return False
    if a.kind == "directoryName":
        return a.value.matches(b.value)
    return a.value == b.value


def _cert_dps(cert: Certificate) -> list:
    """The certificate's distribution points as (names or None, cRLIssuer names or None); without
    the extension, the default point §6.3.3 (a) names: the issuer, every reason."""
    if not cert.crl_distribution_points:
        return [(None, None)]
    out = []
    for dp in cert.crl_distribution_points:
        names = (
            _dp_names(dp["distributionPoint"], cert.issuer) if "distributionPoint" in dp else None
        )
        issuers = x509._general_names(dp["cRLIssuer"], "cRLIssuer") if "cRLIssuer" in dp else None
        out.append((names, issuers))
    return out


def _idp_covers(crl: Crl, cert: Certificate) -> bool:
    """§6.3.3 (b)(2)(i): one of the issuingDistributionPoint's names is one of the certificate's
    distribution point names, or, where the point names none, of its CRL issuers."""
    if crl.idp_names is None:
        return True
    for names, issuers in _cert_dps(cert):
        candidates = (
            names
            if names is not None
            else (issuers or (GeneralName("directoryName", cert.issuer),))
        )
        if any(_same_name(a, b) for a in crl.idp_names for b in candidates):
            return True
    return False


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
    if inputs.revocation == "none":
        return
    candidates = [c for c in inputs.crls if c.issuer.matches(cert.issuer)]
    if any(c.delta for c in candidates) or (x509.FRESHEST_CRL in cert.extensions):
        # A delta CRL could revoke what the complete one does not; this implementation does not
        # combine them, so it cannot decide (fail closed, §6.3.3 (c)).
        raise PathError(
            "revocation-unknown",
            f"certificate {i}: a delta CRL, which this implementation does not process",
            i,
        )
    for names, issuers in _cert_dps(cert):
        if issuers is not None:
            raise PathError(
                "revocation-unknown",
                f"certificate {i}: a distribution point with a cRLIssuer (an indirect CRL)",
                i,
            )
    usable = []
    problems = []
    for crl in candidates:
        why = _crl_unusable(crl, cert, issuer, anchor, inputs, verifier, when)
        if why is None:
            usable.append(crl)
        else:
            problems.append(why)
    if not usable:
        if problems:
            raise PathError("revocation-unknown", f"certificate {i}: {problems[0]}", i)
        if inputs.revocation == "required":
            raise PathError("revocation-unknown", f"certificate {i}: no CRL from its issuer", i)
        return
    for crl in usable:
        for serial, what in crl.entry_critical:
            if serial == cert.serial:
                raise PathError(
                    "revocation-unknown", f"certificate {i}'s CRL entry has the critical {what}", i
                )
        if cert.serial in crl.revoked:
            raise PathError("revoked", f"certificate {i} (serial {cert.serial}) is revoked", i)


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
    if crl.partial_reasons:
        return "a CRL that covers only some reasons"
    if crl.only_user and cert.is_ca or crl.only_ca and not cert.is_ca or crl.only_attribute:
        return "a CRL whose scope excludes the certificate"
    if not _idp_covers(crl, cert):
        return "a CRL whose distribution point is none of the certificate's"
    unknown = sorted(o for o, e in crl.extensions.items() if e.critical and o not in _CRL_PROCESSED)
    if unknown:
        return f"a CRL with the critical extension {unknown}"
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
            if issuer.key_usage is not None and "cRLSign" not in issuer.key_usage:
                return "a CRL signed by a key whose key usage lacks cRLSign"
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
            if signer.key_usage is not None and "cRLSign" not in signer.key_usage:
                return "a CRL signed by a key whose key usage lacks cRLSign"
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
    if kind == "DNS":
        return GeneralName("dNSName", value)
    if kind == "IP":
        return GeneralName("iPAddress", ipaddress.ip_address(value).packed)
    if kind == "RFC822":
        return GeneralName("rfc822Name", value)
    raise ValueError(f"unknown peer name kind {kind!r}")


def _dns_matches(pattern: str, name: str) -> bool:
    """RFC 6125 §6.4: a reference DNS name against a presented one; a wildcard only as the whole
    leftmost label, standing for exactly one label."""
    pattern, name = pattern.lower().rstrip("."), name.lower().rstrip(".")
    if pattern.startswith("*."):
        head, _, rest = name.partition(".")
        return bool(head) and rest == pattern[2:]
    return pattern == name


def _end_entity(cert: Certificate, role: Role) -> None:
    if role.purpose is not None and cert.ext_key_usage is not None:
        if role.purpose not in cert.ext_key_usage and ANY_EKU not in cert.ext_key_usage:
            raise PathError(
                "extended-key-usage", f"the end entity's extKeyUsage lacks {role.purpose}"
            )
    for bit in role.key_usage:
        if cert.key_usage is not None and bit not in cert.key_usage:
            raise PathError("key-usage", f"the end entity's key usage lacks {bit}")
    if role.peer_name is not None:
        want = role.peer_name
        sans = [n for n in (cert.subject_alt_names or ()) if n.kind == want.kind]
        if want.kind == "dNSName":
            ok = any(_dns_matches(n.value, want.value) for n in sans)
        elif want.kind == "rfc822Name":
            ok = any(_email_within(want.value, n.value) and "@" in n.value for n in sans)
        else:
            ok = any(n.value == want.value for n in sans)
        if not ok:
            raise PathError("peer-name", f"the end entity does not name {want.text()}")


def _aki_matches(cert: Certificate, issuer: Certificate) -> bool:
    return (
        cert.authority_key_id is None
        or issuer.subject_key_id is None
        or cert.authority_key_id == issuer.subject_key_id
    )


def verify(
    target: Certificate,
    intermediates,
    anchors,
    inputs: Inputs,
    providers,
    role: Role = Role(),
    budget: int = 256,
) -> Result:
    """Build the paths from `target` to one of `anchors` through `intermediates`, validate each in
    turn, and check the end entity; the first path that holds, or the most telling refusal."""
    verifier = Verifier(providers)
    intermediates = [c for c in intermediates if c.der != target.der]
    if inputs.revocation != "none" and not inputs.crl_signers:
        inputs = dataclasses.replace(inputs, crl_signers=tuple(intermediates))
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
            for c in intermediates
            if c.subject.matches(top.issuer) and c.der not in seen and _aki_matches(top, c)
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

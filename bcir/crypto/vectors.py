"""IF-19: Wycheproof and ACVP vector files, run on any provider.

A file is read into `Case` records. A case names the registered algorithm it exercises, what
the vector expects ('valid', 'invalid' or 'acceptable') and a check: a function of a provider
that returns True when the vector's claim holds (the output equals the expected one, the
signature verifies) and False when it does not, or raises `CryptoError` when the provider
refuses. `outcome()` turns the three answers into one verdict:

========== ================== =================== ======================
expected    claim holds        claim fails          refused
========== ================== =================== ======================
valid       pass               FAIL wrong-output    policy (code 'policy'), else FAIL refused-valid
invalid     FAIL accepted      pass                 pass
acceptable  pass               FAIL wrong-output    pass
========== ================== =================== ======================

So a provider that accepts a Wycheproof invalid case fails the run (the slice's RED), and the
only refusal of a valid case that passes is one the key policy declares. An RSAES-PKCS1-v1_5
ciphertext that holds no key is the one invalid input that is not to be refused: the contract
answers with the random key it drew (`Provider.rsa_unwrap`), and that is what is held there. A case
outside the contract (a bit-oriented message, an AEAD tag under 96 bits, a deterministic encapsulation
the contract cannot express, an unregistered hash) is `out-of-contract` with its reason, and a case
whose algorithm the provider does not implement is `unsupported`: both are counted, never run.

Sources (fetched at pinned commits by `tools/crypto/vectors.py`, never vendored): Wycheproof
(C2SP, Apache-2.0) and NIST's ACVP-Server sample vectors (public domain; CAVP's program).
"""

from __future__ import annotations

import dataclasses
import json
import os
from collections.abc import Callable, Iterator

from bcir.crypto.policy import ALGORITHMS, CryptoError
from bcir.crypto.provider import Provider, RsaPrivateKey, RsaPublicKey, ecdsa_der_encode

VERDICTS = ("pass", "policy", "unsupported", "out-of-contract", "fail")


@dataclasses.dataclass(frozen=True)
class Case:
    source: str
    file: str
    tc: int
    family: str
    algorithm: str | None
    expect: str
    check: Callable[[Provider], bool] | None
    scope: str | None = None
    flags: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True)
class Outcome:
    case: Case
    verdict: str
    detail: str = ""


def outcome(case: Case, provider: Provider) -> Outcome:
    if case.scope is not None or case.algorithm is None or case.check is None:
        return Outcome(case, "out-of-contract", case.scope or "unregistered algorithm")
    if not provider.supports(case.algorithm):
        return Outcome(case, "unsupported", case.algorithm)
    try:
        holds = case.check(provider)
    except CryptoError as exc:
        if case.expect == "valid":
            if exc.code == "policy":
                return Outcome(case, "policy", exc.detail)
            return Outcome(case, "fail", f"refused-valid: {exc.code}: {exc.detail}")
        return Outcome(case, "pass", f"refused: {exc.code}")
    if holds is True:
        if case.expect == "invalid":
            return Outcome(case, "fail", "accepted-invalid")
        return Outcome(case, "pass", "accepted")
    if case.expect == "invalid":
        return Outcome(case, "pass", "claim fails")
    return Outcome(case, "fail", "wrong-output")


def _hex(value: str | None) -> bytes:
    return bytes.fromhex(value or "")


# --- Wycheproof ------------------------------------------------------------------------------

_SHA = {
    "SHA-256": "sha256",
    "SHA-384": "sha384",
    "SHA-512": "sha512",
    "SHA3-256": "sha3-256",
    "SHA3-384": "sha3-384",
    "SHA3-512": "sha3-512",
}
_CURVE = {"secp256r1": "p256", "secp384r1": "p384"}
_MAC = {
    "HMACSHA256": "hmac-sha256",
    "HMACSHA384": "hmac-sha384",
    "HMACSHA512": "hmac-sha512",
    "HMACSHA3-256": "hmac-sha3-256",
    "HMACSHA3-384": "hmac-sha3-384",
    "HMACSHA3-512": "hmac-sha3-512",
}
_HKDF = {
    "HKDF-SHA-256": "hkdf-sha256",
    "HKDF-SHA-384": "hkdf-sha384",
    "HKDF-SHA-512": "hkdf-sha512",
}


def _aead_check(alg, key, iv, aad, msg, sealed, valid, tag_size):
    def check(p: Provider) -> bool:
        if valid:  # what is sealed has the whole tag, of which a short one is the first octets
            if p.seal(alg, key, iv, aad, msg)[: len(msg) + tag_size] != sealed:
                return False
            if tag_size == 16 and alg.endswith("-gcm"):  # no file has a tag of 96 to 120 bits
                if p.open(alg, key, iv, aad, sealed[:-4], tag_size=12) != msg:
                    return False
        return p.open(alg, key, iv, aad, sealed, tag_size=tag_size) == msg

    return check


def _tag_scope(bits: int) -> str | None:
    return (
        None if bits in range(96, 129, 8) else f"a {bits}-bit tag (the contract's have 96 or more)"
    )


def _rsa_private(k: dict) -> RsaPrivateKey:
    names = ("modulus", "publicExponent", "privateExponent", "prime1", "prime2")
    return RsaPrivateKey(*(int(k[name], 16) for name in names))


def _wycheproof_group(path: str, doc: dict, group: dict) -> Iterator[Case]:
    kind = group.get("type")
    name = os.path.basename(path)
    for t in group["tests"]:
        tc, expect, flags = int(t["tcId"]), t["result"], tuple(t.get("flags", ()))
        alg, scope, check = None, None, None
        if kind == "AeadTest":
            algo = doc["algorithm"]
            alg = {
                "AES-GCM": f"aes-{group['keySize']}-gcm",
                "CHACHA20-POLY1305": "chacha20-poly1305",
            }.get(algo)
            scope = _tag_scope(group["tagSize"])
            key, iv, aad, msg = (
                _hex(t.get("key")),
                _hex(t.get("iv")),
                _hex(t.get("aad")),
                _hex(t.get("msg")),
            )
            sealed = _hex(t.get("ct")) + _hex(t.get("tag"))
            check = _aead_check(
                alg, key, iv, aad, msg, sealed, expect == "valid", group["tagSize"] // 8
            )
        elif kind == "MacTest":
            alg = _MAC.get(doc["algorithm"])
            key, msg, tag = _hex(t.get("key")), _hex(t.get("msg")), _hex(t.get("tag"))

            def check(p, alg=alg, key=key, msg=msg, tag=tag):
                return p.mac(alg, key, msg)[: len(tag)] == tag

        elif kind == "HkdfTest":
            alg = _HKDF.get(doc["algorithm"])
            ikm, salt, info, size, okm = (
                _hex(t.get("ikm")),
                _hex(t.get("salt")),
                _hex(t.get("info")),
                int(t["size"]),
                _hex(t.get("okm")),
            )

            def check(p, alg=alg, ikm=ikm, salt=salt, info=info, size=size, okm=okm):
                return p.hkdf(alg, ikm, salt, info, size) == okm

            def split(p, alg=alg, ikm=ikm, salt=salt, info=info, size=size, okm=okm):
                # the same vector through RFC 5869's two steps, as TLS 1.3's key schedule runs them
                return p.hkdf_expand(alg, p.hkdf_extract(alg, salt, ikm), info, size) == okm

            if alg in ALGORITHMS:
                yield Case(
                    "wycheproof", name, tc, "HkdfExtractExpand", alg, expect, split, None, flags
                )

        elif kind == "XdhComp" and group.get("curve") == "curve25519":
            alg = "x25519"
            private, public, shared = (
                _hex(t.get("private")),
                _hex(t.get("public")),
                _hex(t.get("shared")),
            )

            def check(p, private=private, public=public, shared=shared):
                return p.x25519(private, public) == shared

        elif kind == "EcdhEcpointTest":
            curve = _CURVE.get(group.get("curve"))
            alg = f"ecdh-{curve}" if curve else None
            private, public, shared = (
                _hex(t.get("private")),
                _hex(t.get("public")),
                _hex(t.get("shared")),
            )
            if curve:
                # Wycheproof writes the scalar as a signed big-endian integer; the contract's is
                # the field's length, so the octets are the same integer, re-spelled
                field = {"p256": 32, "p384": 48}[curve]
                value = int.from_bytes(private, "big")
                private = value.to_bytes(field, "big") if value < 1 << (8 * field) else private

            def check(p, alg=alg, private=private, public=public, shared=shared):
                return p.ecdh(alg, private, public) == shared

        elif kind == "EddsaVerify" and group["publicKey"].get("curve") == "edwards25519":
            alg = "ed25519"
            pk, msg, sig = _hex(group["publicKey"]["pk"]), _hex(t.get("msg")), _hex(t.get("sig"))

            def check(p, pk=pk, msg=msg, sig=sig):
                return p.verify("ed25519", pk, msg, sig) is not None

        elif kind in ("EcdsaVerify", "EcdsaP1363Verify"):
            curve = _CURVE.get(group["publicKey"]["curve"])
            digest = _SHA.get(group["sha"])
            alg = f"ecdsa-{curve}-{digest}" if curve and digest else None
            alg = alg if alg in ALGORITHMS else None
            point, msg, sig = (
                _hex(group["publicKey"]["uncompressed"]),
                _hex(t.get("msg")),
                _hex(t.get("sig")),
            )
            encoding = "der" if kind == "EcdsaVerify" else "p1363"

            def check(p, alg=alg, point=point, msg=msg, sig=sig, encoding=encoding):
                return p.verify(alg, point, msg, sig, encoding=encoding) is not None

        elif kind in ("RsassaPkcs1Verify", "RsassaPssVerify"):
            digest = _SHA.get(group["sha"])
            pad = "pkcs1" if kind == "RsassaPkcs1Verify" else "pss"
            alg = f"rsa-{pad}-{digest}" if digest else None
            alg = alg if alg in ALGORITHMS else None
            key = RsaPublicKey(
                int(group["publicKey"]["modulus"], 16),
                int(group["publicKey"]["publicExponent"], 16),
            )
            msg, sig = _hex(t.get("msg")), _hex(t.get("sig"))
            salt, mgf = group.get("sLen"), None
            if pad == "pss":
                if group.get("mgf") != "MGF1":
                    scope = f"mask generation {group.get('mgf')} (the contract's is MGF1)"
                mgf = _SHA.get(group.get("mgfSha"), group.get("mgfSha"))

            def check(p, alg=alg, key=key, msg=msg, sig=sig, salt=salt, mgf=mgf):
                return p.verify(alg, key, msg, sig, salt_length=salt, mgf_digest=mgf) is not None

        elif kind == "IndCpaTest" and doc["algorithm"] == "AES-CBC-PKCS5":
            alg = f"aes-{group['keySize']}-cbc"
            if group.get("ivSize") != 128:
                scope = f"a {group.get('ivSize')}-bit IV"
            key, iv, msg, ct = (
                _hex(t.get("key")),
                _hex(t.get("iv")),
                _hex(t.get("msg")),
                _hex(t.get("ct")),
            )

            def check(p, alg=alg, key=key, iv=iv, msg=msg, ct=ct, valid=expect == "valid"):
                if valid and p.encrypt(alg, key, iv, msg) != ct:
                    return False
                return p.decrypt(alg, key, iv, ct) == msg

        elif kind == "KeywrapTest" and doc["algorithm"] == "AES-WRAP":
            alg = f"aes-{group['keySize']}-kw"
            key, msg, ct = _hex(t.get("key")), _hex(t.get("msg")), _hex(t.get("ct"))

            def check(p, alg=alg, key=key, msg=msg, ct=ct, valid=expect == "valid"):
                if valid and p.wrap(alg, key, msg) != ct:
                    return False
                return p.unwrap(alg, key, ct) == msg

        elif kind == "RsaesOaepDecrypt":
            digest = _SHA.get(group["sha"])
            alg = f"rsa-oaep-{digest}" if digest else None
            if group.get("mgf") != "MGF1" or group.get("mgfSha") != group["sha"]:
                scope = "MGF1 over a digest other than the message digest"
            key = _rsa_private(group["privateKey"])
            ct, msg, label = _hex(t.get("ct")), _hex(t.get("msg")), _hex(t.get("label"))

            def check(p, alg=alg, key=key, ct=ct, msg=msg, label=label):
                return p.rsa_decrypt(alg, key, ct, label=label) == msg

        elif kind == "RsaesPkcs1Decrypt":
            alg, key = "rsaes-pkcs1", _rsa_private(group["privateKey"])
            ct, msg = _hex(t.get("ct")), _hex(t.get("msg"))
            if expect == "valid":
                scope = None if msg else "an empty message (what is opened there is a key)"

                def check(p, key=key, ct=ct, msg=msg):
                    return p.rsa_unwrap("rsaes-pkcs1", key, ct, len(msg)) == msg

            else:
                drawn = bytes(range(32))

                def check(p, key=key, ct=ct, drawn=drawn):
                    """That it tells of the failure, in its words or by what it gives."""
                    try:
                        found = p.rsa_unwrap("rsaes-pkcs1", key, ct, 32, random=lambda size: drawn)
                    except CryptoError:
                        return True
                    return found != drawn

        elif kind == "MLKEMTest":
            alg = group["parameterSet"].lower()
            seed, ek, c, k = (
                _hex(t.get("seed")),
                _hex(t.get("ek")),
                _hex(t.get("c")),
                _hex(t.get("K")),
            )

            def check(p, alg=alg, seed=seed, ek=ek, c=c, k=k):
                got, _ = p.kem_keygen(alg, seed)
                return got == ek and p.kem_decaps(alg, seed, c) == k

        elif kind == "MLKEMEncapsTest":
            alg = group["parameterSet"].lower()
            ek = _hex(t.get("ek"))

            def check(p, alg=alg, ek=ek):
                # Encapsulation is randomized behind the contract; the vector's m cannot be
                # supplied, so the check is the key check: a valid ek encapsulates, an invalid
                # one (a coefficient past q, a wrong length) is refused.
                ct, ss = p.kem_encaps(alg, ek)
                return len(ct) > 0 and len(ss) == 32

        elif kind == "MLKEMKeyGen":
            alg = group["parameterSet"].lower()
            seed, ek = _hex(t.get("seed")), _hex(t.get("ek"))

            def check(p, alg=alg, seed=seed, ek=ek):
                return p.kem_keygen(alg, seed)[0] == ek

        elif kind == "MlDsaVerify":
            alg = doc["algorithm"].lower()
            pk, msg, sig, ctx = (
                _hex(group["publicKey"]),
                _hex(t.get("msg")),
                _hex(t.get("sig")),
                _hex(t.get("ctx")),
            )

            def check(p, alg=alg, pk=pk, msg=msg, sig=sig, ctx=ctx):
                return p.verify(alg, pk, msg, sig, context=ctx) is not None

        elif kind == "MlDsaSign" and "privateSeed" in group:
            alg = doc["algorithm"].lower()
            if "Internal" in flags or "mu" in t and "msg" not in t:
                scope = "the internal interface (ML-DSA.Sign_internal on mu)"
            seed, pk = _hex(group["privateSeed"]), _hex(group["publicKey"])
            msg, sig, ctx = _hex(t.get("msg")), _hex(t.get("sig")), _hex(t.get("ctx"))

            def check(p, alg=alg, seed=seed, pk=pk, msg=msg, sig=sig, ctx=ctx):
                # Hedged signing cannot reproduce the vector's bytes; the claim checked is the
                # key's derivation, a fresh signature verifying, and the vector's verifying.
                if p.public_key(alg, seed) != pk:
                    return False
                fresh = p.sign(alg, seed, msg, context=ctx)
                return (
                    p.verify(alg, pk, msg, fresh, context=ctx) is not None
                    and p.verify(alg, pk, msg, sig, context=ctx) is not None
                )

        else:
            scope = f"Wycheproof test type {kind}"
        if alg is not None and alg not in ALGORITHMS:
            alg = None
        yield Case("wycheproof", name, tc, kind or "?", alg, expect, check, scope, flags)


def read_wycheproof(path: str) -> list[Case]:
    with open(path, encoding="utf-8") as fh:
        doc = json.load(fh)
    cases: list[Case] = []
    for group in doc["testGroups"]:
        cases.extend(_wycheproof_group(path, doc, group))
    return cases


# --- ACVP ------------------------------------------------------------------------------------

_ACVP_HASH = {
    "SHA2-256": "sha256",
    "SHA2-384": "sha384",
    "SHA2-512": "sha512",
    "SHA3-256": "sha3-256",
    "SHA3-384": "sha3-384",
    "SHA3-512": "sha3-512",
}


def _sha2_mct(p: Provider, alg: str, seed: bytes, results: list, alternate: bool) -> bool:
    initial = len(seed)
    for expected in results:
        a = b = c = seed
        for _ in range(1000):
            msg = a + b + c
            if alternate:
                msg = msg[:initial] if len(msg) >= initial else msg + bytes(initial - len(msg))
            md = p.digest(alg, msg)
            a, b, c = b, c, md
        if md != _hex(expected["md"]):
            return False
        seed = md
    return True


def _sha3_mct(p: Provider, alg: str, seed: bytes, results: list) -> bool:
    md = seed
    for expected in results:
        for _ in range(1000):
            md = p.digest(alg, md)
        if md != _hex(expected["md"]):
            return False
    return True


def _acvp_cases(path: str, doc: dict) -> Iterator[Case]:
    name = os.path.basename(os.path.dirname(path)) or os.path.basename(path)
    algorithm, mode = doc.get("algorithm", ""), doc.get("mode", "")
    for group in doc["testGroups"]:
        ttype = group.get("testType", "")
        for t in group["tests"]:
            tc = int(t["tcId"])
            expect = "valid" if t.get("testPassed", True) else "invalid"
            alg, scope, check = None, None, None
            if algorithm in _ACVP_HASH:
                alg = _ACVP_HASH[algorithm]
                if ttype == "LDT":
                    scope = "a large-data test (gigabytes of expansion)"
                elif ttype == "AFT":
                    if int(t["len"]) % 8:
                        scope = "a bit-oriented message"
                    msg, md = _hex(t.get("msg"))[: int(t["len"]) // 8], _hex(t.get("md"))

                    def check(p, alg=alg, msg=msg, md=md):
                        return p.digest(alg, msg) == md

                elif ttype == "MCT":
                    seed, results = _hex(t.get("msg"))[: int(t["len"]) // 8], t["resultsArray"]
                    if int(t["len"]) % 8:
                        scope = "a bit-oriented seed"
                    if alg.startswith("sha3-"):
                        if group.get("mctVersion", "standard") != "standard":
                            scope = "SHA-3's alternate Monte Carlo test"

                        def check(p, alg=alg, seed=seed, results=results):
                            return _sha3_mct(p, alg, seed, results)

                    else:
                        alternate = group.get("mctVersion") == "alternate"

                        def check(p, alg=alg, seed=seed, results=results, alternate=alternate):
                            return _sha2_mct(p, alg, seed, results, alternate)

            elif algorithm.startswith("HMAC-") and algorithm[5:] in _ACVP_HASH:
                alg = "hmac-" + _ACVP_HASH[algorithm[5:]]
                bits = (int(t["keyLen"]), int(t["msgLen"]), int(t["macLen"]))
                if any(b % 8 for b in bits):
                    scope = "a bit-oriented key, message or tag"
                key, msg, mac = _hex(t.get("key")), _hex(t.get("msg")), _hex(t.get("mac"))

                def check(p, alg=alg, key=key, msg=msg, mac=mac):
                    return p.mac(alg, key, msg)[: len(mac)] == mac

            elif algorithm == "ACVP-AES-CBC":
                alg = f"aes-{group['keyLen']}-cbc"
                if ttype != "AFT":
                    scope = "the CBC Monte Carlo test"
                key, iv, pt, ct = (
                    _hex(t.get("key")),
                    _hex(t.get("iv")),
                    _hex(t.get("pt")),
                    _hex(t.get("ct")),
                )
                encrypting = group.get("direction") == "encrypt"

                def check(p, alg=alg, key=key, iv=iv, pt=pt, ct=ct, encrypting=encrypting):
                    if encrypting:
                        return p.encrypt(alg, key, iv, pt, padded=False) == ct
                    return p.decrypt(alg, key, iv, ct, padded=False) == pt

            elif algorithm == "ACVP-AES-KW":
                alg = f"aes-{group['keyLen']}-kw"
                if group.get("kwCipher") != "cipher":
                    scope = "key wrap with the inverse cipher"
                elif int(group.get("payloadLen", 0)) % 64:
                    scope = "a payload that is not a whole number of 64-bit blocks"
                key, pt, ct = _hex(t.get("key")), _hex(t.get("pt")), _hex(t.get("ct"))
                encrypting = group.get("direction") == "encrypt"

                def check(p, alg=alg, key=key, pt=pt, ct=ct, encrypting=encrypting):
                    if encrypting:
                        return p.wrap(alg, key, pt) == ct
                    return p.unwrap(alg, key, ct) == pt

            elif algorithm == "ACVP-AES-GCM":
                alg = f"aes-{group['keyLen']}-gcm"
                scope = _tag_scope(int(group["tagLen"]))
                if scope is not None:
                    pass
                elif group.get("ivGen") != "external":
                    scope = "an internally generated IV (checked by the server, not here)"
                elif int(group.get("payloadLen", 0)) % 8 or int(group.get("aadLen", 0)) % 8:
                    scope = "a bit-oriented payload"
                key, iv, aad = _hex(t.get("key")), _hex(t.get("iv")), _hex(t.get("aad"))
                pt, sealed = _hex(t.get("pt")), _hex(t.get("ct")) + _hex(t.get("tag"))
                check = _aead_check(
                    alg,
                    key,
                    iv,
                    aad,
                    pt,
                    sealed,
                    group["direction"] == "encrypt" and expect == "valid",
                    int(group["tagLen"]) // 8,
                )
            elif algorithm == "kdf-components" and mode == "ansix9.63":
                digest = _ACVP_HASH.get(group["hashAlg"])
                alg = f"x963-kdf-{digest}" if digest else None
                z, info, okm = _hex(t["z"]), _hex(t.get("sharedInfo")), _hex(t["keyData"])

                def check(p, alg=alg, z=z, info=info, okm=okm):
                    return p.x963_kdf(alg, z, info, len(okm)) == okm

            elif algorithm == "ECDSA" and mode == "sigVer":
                curve = {"P-256": "p256", "P-384": "p384"}.get(group["curve"])
                digest = _ACVP_HASH.get(group["hashAlg"])
                alg = f"ecdsa-{curve}-{digest}" if curve and digest else None
                field = {"p256": 32, "p384": 48}.get(curve or "", 0)
                if alg is not None and alg in ALGORITHMS:
                    qx, qy = int(t["qx"], 16), int(t["qy"], 16)
                    point = b"\x04" + qx.to_bytes(field, "big") + qy.to_bytes(field, "big")
                    sig = ecdsa_der_encode(int(t["r"], 16), int(t["s"], 16))
                    msg = _hex(t.get("message"))

                    def check(p, alg=alg, point=point, msg=msg, sig=sig):
                        return p.verify(alg, point, msg, sig) is not None

            elif algorithm == "EDDSA" and mode == "sigVer":
                if group.get("curve") == "ED-25519" and not group.get("preHash"):
                    alg = "ed25519"
                    q, msg, sig = _hex(t.get("q")), _hex(t.get("message")), _hex(t.get("signature"))

                    def check(p, q=q, msg=msg, sig=sig):
                        return p.verify("ed25519", q, msg, sig) is not None

                else:
                    scope = "Ed448 or a pre-hashed EdDSA"
            elif algorithm == "RSA" and mode == "sigVer":
                pad = {"pkcs1v1.5": "pkcs1", "pss": "pss"}.get(group["sigType"])
                digest = _ACVP_HASH.get(group["hashAlg"])
                alg = f"rsa-{pad}-{digest}" if pad and digest else None
                if pad == "pss" and group.get("maskFunction", "mgf1") != "mgf1":
                    scope = f"mask generation {group.get('maskFunction')}"
                key = RsaPublicKey(int(group["n"], 16), int(group["e"], 16))
                msg, sig = _hex(t.get("message")), _hex(t.get("signature"))
                salt = int(group.get("saltLen", 0)) if pad == "pss" else None

                def check(p, alg=alg, key=key, msg=msg, sig=sig, salt=salt):
                    return p.verify(alg, key, msg, sig, salt_length=salt) is not None

            elif algorithm == "ML-KEM" and mode == "keyGen":
                alg = group["parameterSet"].lower()
                seed, ek = _hex(t.get("d")) + _hex(t.get("z")), _hex(t.get("ek"))

                def check(p, alg=alg, seed=seed, ek=ek):
                    return p.kem_keygen(alg, seed)[0] == ek

            elif algorithm == "ML-KEM" and mode == "encapDecap":
                alg = group["parameterSet"].lower()
                function = group.get("function")
                if function == "encapsulationKeyCheck":
                    ek = _hex(t.get("ek"))

                    def check(p, alg=alg, ek=ek):
                        ct, ss = p.kem_encaps(alg, ek)
                        return len(ss) == 32

                else:
                    scope = f"ML-KEM {function} (a fixed m or an expanded dk the contract does not take)"
            elif algorithm == "ML-DSA" and mode == "keyGen":
                alg = group["parameterSet"].lower()
                seed, pk = _hex(t.get("seed")), _hex(t.get("pk"))

                def check(p, alg=alg, seed=seed, pk=pk):
                    return p.public_key(alg, seed) == pk

            elif algorithm == "ML-DSA" and mode == "sigVer":
                alg = group["parameterSet"].lower()
                if (
                    group.get("signatureInterface") != "external"
                    or group.get("preHash") != "pure"
                    or group.get("externalMu")
                ):
                    scope = "the internal, pre-hash or external-mu interface"
                pk, msg, sig, ctx = (
                    _hex(t.get("pk")),
                    _hex(t.get("message")),
                    _hex(t.get("signature")),
                    _hex(t.get("context")),
                )

                def check(p, alg=alg, pk=pk, msg=msg, sig=sig, ctx=ctx):
                    return p.verify(alg, pk, msg, sig, context=ctx) is not None

            else:
                scope = f"ACVP {algorithm} {mode}".strip()
            if alg is not None and alg not in ALGORITHMS:
                alg = None
            yield Case(
                "acvp", name, tc, f"{algorithm} {mode} {ttype}".strip(), alg, expect, check, scope
            )


def read_acvp(path: str) -> list[Case]:
    with open(path, encoding="utf-8") as fh:
        doc = json.load(fh)
    return list(_acvp_cases(path, doc))


def run(cases: list[Case], provider: Provider) -> list[Outcome]:
    return [outcome(case, provider) for case in cases]


def tally(outcomes: list[Outcome]) -> dict[str, int]:
    counts = dict.fromkeys(VERDICTS, 0)
    for o in outcomes:
        counts[o.verdict] += 1
    return counts

"""IF-21: the ASN.1 CMS and the key formats are read with.

CMS (RFC 5911's 2009 modules), the asymmetric key package (RFC 5958) and PKCS #10 (RFC 5912)
come from IF-1's grammar corpus, compiled as its census compiles them, under its pins, and with
them compressed data (RFC 6268) and the enhanced security services (RFC 5911). The few private
key formats and types of key management the corpus does not carry are `BCIR-KeyFormats.asn1`
beside this module, each an attributed excerpt of its RFC, compiled by the same frontend.
"""

from __future__ import annotations

import functools
import os

from bcir.frontends.asn1 import corpus
from bcir.frontends.asn1.lower import compile_module

CMS = "rfc5911/CryptographicMessageSyntax-2009"
AUTH_ENVELOPED = "rfc5911/CMS-AuthEnvelopedData-2009"
CMS_ALGORITHMS = "rfc5911/CryptographicMessageSyntaxAlgorithms-2009"
COMPRESSED = "rfc6268/CompressedDataContent-2010"
ESS = "rfc5911/ExtendedSecurityServices-2009"
KEY_PACKAGE = "rfc5958/AsymmetricKeyPackageModuleV1"
PKCS10 = "rfc5912/PKCS-10"
PKIX = "rfc5912/PKIX1Explicit-2009"
PSS_OAEP = "rfc5912/PKIX1-PSS-OAEP-Algorithms-2009"
KEY_FORMATS = "BCIR-KeyFormats"


@functools.lru_cache(maxsize=1)
def _corpus() -> dict:
    return corpus.compiled_vendored()


@functools.lru_cache(maxsize=1)
def _key_formats():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "BCIR-KeyFormats.asn1")
    with open(path, encoding="utf-8") as fh:
        return compile_module(fh.read(), "BCIR-KeyFormats.asn1").module


def type_(module: str, name: str):
    if module == KEY_FORMATS:
        return _key_formats().types[name]
    return _corpus()[module].module.types[name]

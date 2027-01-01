"""IF-21: CMS CompressedData (RFC 3274), whose one algorithm is zlib (RFC 1950).

What is read grows, so the bound is on what comes out, `MAX_MESSAGE` octets as for every message, and the stream is whole with
nothing behind it. Compression protects nothing: the content is as trustworthy as the message around it.
"""

from __future__ import annotations

import dataclasses
import zlib

from bcir.cms import modules
from bcir.cms.signed import ID_DATA, MAX_MESSAGE, CmsError, decode, encode, oid, oid_of
from bcir.pkix import x509

ID_COMPRESSED_DATA = "1.2.840.113549.1.9.16.1.9"
ZLIB = "1.2.840.113549.1.9.16.3.8"


@dataclasses.dataclass
class Decompressed:
    content_type: str
    content: bytes


def compress(content: bytes, content_type: str = ID_DATA) -> bytes:
    """A DER ContentInfo holding a CompressedData of `content`."""
    data = {
        "version": 0,
        "compressionAlgorithm": {"algorithm": oid_of(ZLIB)},
        "encapContentInfo": {
            "eContentType": oid_of(content_type),
            "eContent": zlib.compress(content),
        },
    }
    body = encode(modules.COMPRESSED, "CompressedData", data)
    info = {"contentType": oid_of(ID_COMPRESSED_DATA), "content": body}
    return encode(modules.CMS, "ContentInfo", info)


def decompress(der: bytes) -> Decompressed:
    """The content of a CompressedData."""
    _, info = decode(modules.CMS, "ContentInfo", der, "ContentInfo", strict=False)
    if oid(info["contentType"]) != ID_COMPRESSED_DATA:
        raise CmsError(
            "syntax", f"the content type {oid(info['contentType'])} is not CompressedData"
        )
    name = "CompressedData"
    _, data = decode(modules.COMPRESSED, name, info["content"], name, strict=False)
    if int(data["version"]) != 0:
        raise CmsError("unsupported", f"a CompressedData of version {int(data['version'])}")
    alg = x509.AlgorithmId.read(data["compressionAlgorithm"])
    if alg.oid != ZLIB:
        raise CmsError("unsupported", f"the compression {alg.oid} (zlib only)")
    if alg.parameters not in (None, x509.NULL):
        raise CmsError("syntax", "zlib has no parameters, or NULL for them (RFC 3274 §2)")
    encap = data["encapContentInfo"]
    if "eContent" not in encap:
        raise CmsError("unsupported", "detached compressed content")
    inflater = zlib.decompressobj()
    try:
        content = inflater.decompress(bytes(encap["eContent"]), MAX_MESSAGE + 1)
    except zlib.error as exc:
        raise CmsError("syntax", f"the compressed content: {exc}") from None
    if len(content) > MAX_MESSAGE:
        raise CmsError("syntax", f"content that inflates past the bound {MAX_MESSAGE}")
    if not inflater.eof or inflater.unused_data:
        raise CmsError("syntax", "the compressed content is not one whole zlib stream")
    return Decompressed(oid(encap["eContentType"]), content)


__all__ = ["CmsError", "Decompressed", "compress", "decompress"]

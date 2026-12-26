"""The interface phase's peer formats, Stage D (docs/BCIR_INTERFACE_PHASE_ROADMAP.md §3):

* `cbor` -- IF-15: CBOR (RFC 8949), preferred and deterministic encoding, declared policies;
* `cddl` -- IF-15: CDDL (RFC 8610), a parser held to the RFC's own grammar, and a validator;
* `msgpack` -- IF-18: MessagePack (its specification), the smallest format, an extension-type
  registry per profile;
* `sdxf` -- IF-18: SDXF (RFC 3072), chunks, arrays, short chunks and Run Length 1 under one budget;
* `xdr` -- IF-14: XDR (RFC 4506), the language read into a schema and a bounded codec, held to
  libtirpc both ways;
* `protobuf` -- IF-16: Protocol Buffers, the `.proto` language (proto2, proto3, editions 2023 and
  2024) and the binary wire format, held to the official conformance suite and to upb;
* `xml10` -- IF-17: XML 1.0 (Fifth Edition) with Namespaces in XML 1.0, a bounded reader and
  writer beside XER, held to the W3C XML Conformance Test Suite.
"""

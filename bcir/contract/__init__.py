"""IF-11: the contract registry and the native BCIR JSON contract/value frontend
(docs/BCIR_INTERFACE_PHASE_ROADMAP.md, IF-11; docs/BCIR_UNIVERSAL_INTERFACE_ROADMAP.md, UDSI-0
and UDSI-1).

* `model` -- the format-neutral typed model every provider maps through: integers with exact
  bounds, booleans, bytes and text with size bounds, enumerations, lists, records with field IDs
  and presence, choices; checking a value against a type, and the three identities (§3.2): a
  contract's, a typed value's, a provider's wire octets.
* `jsontext` -- a strict RFC 8259 reader and writer: duplicate names refused, numbers kept as
  their text, every bound named.
* `document` -- the native BCIR JSON contract and value documents, read without the ASN.1
  frontend (`test_contract` holds that no `bcir.asn1` or `bcir.frontends.asn1` module is loaded).
* `registry` -- contracts by name, revision and digest; directional compatibility as value-set
  inclusion, with a witness value for every incompatibility; the mapping ledger.
* `providers` -- the projections: the native BCIR JSON text, the ASN.1 rules (through the
  bridge), XDR and Protocol Buffers, each with its mapping ledger.
* `asn1_bridge` -- the contract as an ASN.1 module and back: the ASN.1-authored equivalent.
* `service` -- methods over a contract, called directly and through a serialized loopback.
"""

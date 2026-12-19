"""The generated local C binding of a contract (IF-11, UDSI-1; SI-04): the contract's root type as
C -- its struct and its codecs -- emitted by the ASN.1 compiler backend (`bcir.asn1.cgen`) over the
bridged types, never hand-written. The C encodes what the Python providers encode, octet for octet
(`bcir/tests/test_contract.py` builds it and holds it to `providers.Asn1`).
"""

from __future__ import annotations

from . import asn1_bridge
from .model import Contract


def c_binding(c: Contract, rules=("der",), prefix: str = "bc_"):
    """`bcir.asn1.cgen.CSource` for the contract's root type, under each of `rules`."""
    from bcir.asn1.cgen import generate

    return generate(asn1_bridge.compile_contract(c), [c.root], prefix=prefix, rules=list(rules))


def c_values(c: Contract, values, prefix: str = "bc_") -> tuple:
    """C definitions of `values` (values of the root type), named `<prefix>value<i>`, written by one
    `ValueWriter` (its helper objects are numbered across the values), and the root's C type name."""
    from bcir.asn1.cgen import CModel, ValueWriter

    types = asn1_bridge.compile_contract(c)
    model = CModel(types, [c.root], prefix)
    writer = ValueWriter(model)
    decls = ""
    for i, v in enumerate(values):
        decls = writer.define(
            f"{prefix}value{i}", c.root, asn1_bridge.to_asn1_value(c, c.root_type(), v)
        )
    return decls, model.root_type(c.root).cname

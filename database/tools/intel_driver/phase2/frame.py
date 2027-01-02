"""Per-pass LookupEnvelope template for two exact, fixed-width Q15 spaces.

Only the service's own successful v1 encoding supplies a template. Keep
the schema's identifiers, lengths and static fields. Rebuild the address
over a standalone LookupInputs, and encode variable-width row IDs using
the original Ranking type. See ITU-T X.690 (02/2021) §§8.1, 8.14, 10.1
(https://www.itu.int/rec/T-REC-X.690-202102-I/en) and the local schema
in bcir/asn1/unicode_record.py. No external record is accepted.
"""

from hashlib import sha256
from struct import Struct

from bcir.asn1 import unicode_record as wire
from bcir.asn1.length import decode_length, encode_length
from bcir.asn1.tags import decode_tag, encode_tag
from bcir.asn1.tlv import encode_tlv

from ..scan import WIDTH

_VECTOR = Struct(f">{WIDTH}h")
_SCORE = Struct(">Q")


def _contents(raw, pos):
    tag, pos = decode_tag(raw, pos)
    size, start = decode_length(raw, pos)
    if size.indefinite or size.non_minimal or start + size.value > len(raw):
        raise ValueError("invalid template length")
    return tag, slice(start, start + size.value)


def _fields(raw, region, kind):
    """Skip contents by length. Never find a field by searching for its value."""
    names = {c.outer_tag(): c.name for c in kind.components if not c.explicit}
    fields = {}
    pos = region.start
    while pos < region.stop:
        tag, body = _contents(raw, pos)
        if tag not in names or names[tag] in fields or body.stop > region.stop:
            raise ValueError("unexpected template field")
        fields[names[tag]] = body
        pos = body.stop
    return fields


class Frame:
    """Private to one validated planner invocation and one admission scope."""

    def __init__(self, example):
        raw = wire.encode_lookup(example)
        outer, body = _contents(raw, 0)
        fields = _fields(raw, body, wire._LookupEnvelope)
        inputs = fields["inputs"]
        parts = _fields(raw, inputs, wire._LookupInputs)
        receipt = parts["receipt"]
        spaces = parts["spaces"]
        _, a = _contents(raw, spaces.start)
        _, b = _contents(raw, a.stop)
        left, right = (_fields(raw, s, wire._QuerySpace)["query"] for s in (a, b))
        matches_tag, matches = _contents(raw, fields["realized"].stop)
        if (
            b.stop != spaces.stop
            or matches != fields["matches"]
            or matches.stop != len(raw)
            or any(q.stop - q.start != _VECTOR.size for q in (left, right))
        ):
            raise ValueError("incompatible hybrid layout")
        self._outer = encode_tag(outer)
        self._standalone = encode_tag(wire._LookupInputs.base_tag()) + encode_length(
            inputs.stop - inputs.start
        )
        self._prefix = raw[body.start : inputs.start]
        self._parts = (
            raw[inputs.start : receipt.start],
            raw[receipt.stop : left.start],
            raw[left.stop : right.start],
            raw[right.stop : inputs.stop],
        )
        self._address = raw[inputs.stop : fields["address"].start]
        self._static = raw[fields["address"].stop : fields["realized"].stop]
        self._matches = matches_tag
        self.example = raw

    def encode(self, receipt, vectors, hits):
        """Only receipt digest, query vectors, ranking and derived bytes can vary."""
        wire._check(wire._Digest, receipt)
        (_, a), (_, b) = vectors
        p, q, r, s = self._parts
        data = b"".join((p, receipt, q, _VECTOR.pack(*a.codes), r, _VECTOR.pack(*b.codes), s))
        address = sha256(self._standalone + data).digest()
        ranking = [dict(row=i, score=_SCORE.pack(d)) for i, d in hits]
        wire._check(wire._Ranking, ranking)
        matches = wire._Ranking.encode(ranking)
        matches.tag = self._matches
        body = b"".join(
            (self._prefix, data, self._address, address, self._static, encode_tlv(matches))
        )
        raw = self._outer + encode_length(len(body)) + body
        if len(raw) > wire.MAX_BYTES:
            raise ValueError("oversized lookup")
        return raw

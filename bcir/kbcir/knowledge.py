"""AIS-1. Pin an execution to one immutable data snapshot.

The host supplies the epoch and scope. Wire values are compared against
both. Only the publication boundary changes the current epoch.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import dataclass, replace
from threading import Lock

from bcir.asn1.codec import Strictness
from bcir.asn1.knowledge_epoch import Certificate, Kind, KnowledgeEpoch, digest

from .scope import SCOPE_VERSION, UNDECLARED, ExecutionScope


def input_key(key: str, epoch: KnowledgeEpoch, *, role: str) -> str:
    """Partition stored work by role and immutable snapshot, leaving legacy keys intact."""
    if type(epoch) is not KnowledgeEpoch:
        raise ValueError("expected KnowledgeEpoch")
    obj = {"role": role, "input": key, "knowledgeEpoch": epoch.digest.hex()}
    return digest(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hex()


def bind_scope(base: ExecutionScope, epoch: KnowledgeEpoch) -> ExecutionScope:
    """Add the epoch to G without changing the scope version or replacing existing pins."""
    if type(epoch) is not KnowledgeEpoch:
        raise ValueError("expected KnowledgeEpoch")
    if base.version != SCOPE_VERSION:
        raise ValueError("unsupported execution scope")
    tag = epoch.digest.hex()
    if type(base.G) is dict:
        if "knowledgeEpoch" in base.G and base.G["knowledgeEpoch"] != tag:
            raise ValueError("scope already bound to another knowledge epoch")
        generations = dict(base.G)
    elif base.G == UNDECLARED:
        generations = {}
    else:
        generations = {"prior": base.G}
    return replace(base, G={**generations, "knowledgeEpoch": tag})


@dataclass(frozen=True, init=False)
class Binding:
    """Snapshot of both identities. Never retain a reference to mutable scope components."""

    epoch: KnowledgeEpoch
    scope_digest: bytes
    program_digest: bytes

    def __init__(self, epoch: KnowledgeEpoch, scope: ExecutionScope):
        if type(epoch) is not KnowledgeEpoch or type(scope) is not ExecutionScope:
            raise ValueError("expected KnowledgeEpoch and ExecutionScope")
        object.__setattr__(self, "epoch", epoch)
        bound = bind_scope(scope, epoch)
        object.__setattr__(self, "scope_digest", bytes.fromhex(bound.digest()))
        object.__setattr__(self, "program_digest", bytes.fromhex(bound.component_digest("P")))

    def _expected(self, kind, payload, admission):
        pin = digest(payload)
        if (
            self.epoch.registry is not None
            and kind in (Kind.LOOKUP, Kind.INFERENCE, Kind.ACTION)
            and admission is None
        ):
            raise ValueError("a protected artifact needs its admission pin")
        if kind is Kind.PLAN:
            from ..abi.plan_sign_abi import decode_statement

            # Checking identity does not replace G21 trust-store verification.
            plan = decode_statement(payload)
            if plan.scope != self.scope_digest or plan.module != self.program_digest:
                raise ValueError("plan statement names a different scope or program")
        elif kind is Kind.TMSAO:
            # Same canonical representation as the G21 certificate digest.
            body = json.loads(payload)
            if (
                not isinstance(body, dict)
                or body.get("scope") != self.scope_digest.hex()
                or json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
                != payload
            ):
                raise ValueError("wrong TMSAO scope or noncanonical evidence")
        elif kind is Kind.SELECTION:
            from ..asn1 import manifest

            value = manifest.MODULE.decode("SelectionEnvelope", payload, strictness=Strictness.BER)
            if value["version"] != manifest.SELECTION_ENVELOPE_VERSION:
                raise ValueError("unknown selection format")
        return Certificate(kind, self.epoch.digest, self.scope_digest, pin, admission)

    def seal(self, kind: Kind, payload: bytes, *, admission: bytes | None = None) -> bytes:
        return self._expected(kind, payload, admission).encode()

    def verify(self, raw: bytes, kind: Kind, payload: bytes, *, admission: bytes | None = None):
        """Verify historical evidence. A caller still needs current authority to deliver."""
        prior = Certificate.decode(raw, strictness=Strictness.BER)
        if prior != self._expected(kind, payload, admission):
            raise ValueError("epoch, scope, kind, artifact or admission mismatch")
        return prior

    def check_reads(self, reads, *, migration_from: KnowledgeEpoch | None = None):
        """Reject mixed plans before pricing. A declared migration names the one old input."""
        current = self.epoch.digest
        allowed = {current}
        if migration_from is not None:
            allowed.add(migration_from.digest)
            if len(allowed) != 2:
                raise ValueError("migration must change epoch")
        seen = {Certificate.decode(raw, strictness=Strictness.BER).epoch for raw in reads}
        if seen != allowed:
            raise ValueError("missing or mixed knowledge epochs")


class Publication:
    """Single-process compare-and-swap at a quiescent execution boundary."""

    def __init__(self, epoch: KnowledgeEpoch):
        if type(epoch) is not KnowledgeEpoch:
            raise TypeError("expected KnowledgeEpoch")
        self._epoch = epoch
        self._lock = Lock()
        self._readers = 0

    @contextmanager
    def read(self, binding: Binding):
        with self._lock:
            if binding.epoch != self._epoch:
                raise ValueError("stale knowledge epoch")
            self._readers += 1
        try:
            yield binding
        finally:
            with self._lock:
                self._readers -= 1

    def publish(self, previous: KnowledgeEpoch, replacement: KnowledgeEpoch):
        if type(replacement) is not KnowledgeEpoch:
            raise TypeError("expected KnowledgeEpoch")
        with self._lock:
            if previous != self._epoch or self._readers:
                raise ValueError("stale publication or readers still active")
            self._epoch = replacement

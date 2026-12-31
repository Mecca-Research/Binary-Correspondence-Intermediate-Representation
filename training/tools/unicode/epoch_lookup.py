"""AIS-1. Bind real SLM-4 lookups without changing their historical DER.

A bound receipt is the existing lookup envelope plus an epoch certificate.
The trusted reader rebuilds the epoch and revalidates authority. The saved
admission can explain a past decision but cannot grant access.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

from bcir.asn1.knowledge_epoch import CatalogRef, Kind, KnowledgeEpoch, SetRef, digest
from bcir.kbcir.knowledge import Binding, Publication
from unicode import envelope, lookup

BASELINE = Path(__file__).resolve().parents[2] / "plans" / "baseline-v1.json"


def catalog_ref(snapshot):
    catalog = snapshot.catalog
    return CatalogRef(
        bytes.fromhex(snapshot.digest),
        bytes.fromhex(catalog.manifest["fingerprint"]),
        envelope._pin(catalog.ids),
    )


def from_index(index, *, tokenizer, plan_baseline, checkpoint=None):
    """Derive pins from trusted ingest objects, including every set in the index."""
    snapshot = index.snapshot
    cat = snapshot.catalog
    ref = catalog_ref(snapshot)
    if index.engine_generation != snapshot.digest:
        raise ValueError("mixed index and engine generations")
    registry = revisions = None
    if index.authority is None:
        if isinstance(snapshot, lookup.SourceSnapshot):
            raise ValueError("missing source authority")
        unicode = ref.generation
    else:
        if not isinstance(snapshot, lookup.SourceSnapshot):
            raise ValueError("expected a source snapshot")
        unicode = bytes.fromhex(cat.manifest["unicode"])
        registry = bytes.fromhex(index.authority.registry.current())
        # Bind the selected capture revisions as well as the policy-bearing registry head.
        revisions = envelope._pin(
            sorted(
                {
                    (p.citation.source, p.citation.object, p.citation.revision, p.citation.sha256)
                    for p in cat.facts
                }
            )
        )
    sets = []
    projections = set()
    for space in index.spaces:
        if (
            space.generation != snapshot.digest
            or space.corpus != cat.manifest["fingerprint"]
            or space.ids != tuple(cat.ids)
        ):
            raise ValueError("mixed embedding generation or ordered IDs")
        desc = envelope._pin((space.name, space.provider, space.shard_size))
        head = None
        if space.projection_digest is not None:
            head = bytes.fromhex(space.projection_digest)
            projections.add(head)
        sets.append(SetRef(ref.generation, ref.row_ids, desc, space.codes_digest, head))
    if len(projections) > 1:
        raise ValueError("more than one projection in a V1 epoch")
    return KnowledgeEpoch(
        unicode,
        (ref,),
        tuple(sorted(sets, key=lambda s: s.descriptor)),
        tokenizer,
        plan_baseline,
        next(iter(projections), None),
        checkpoint,
        registry,
        revisions,
    )


def _admission(request):
    if request.admission is None:
        return None
    # All Admission fields, including principal, purpose, time, terms and eligible rows.
    return envelope._pin(asdict(request.admission))


@dataclass(frozen=True)
class Receipt:
    lookup_der: bytes
    certificate: bytes


@dataclass(frozen=True)
class Execution:
    publication: Publication
    binding: Binding

    def _match(self, index):
        epoch = self.binding.epoch
        live = from_index(
            index,
            tokenizer=epoch.tokenizer,
            plan_baseline=epoch.plan_baseline,
            checkpoint=epoch.checkpoint,
        )
        if live != epoch:
            raise ValueError("lookup does not belong to this knowledge epoch")

    def record(self, index, request, *, reads=(), **options):
        """Check dependencies and the actual index before the planner sees the request."""
        with self.publication.read(self.binding):
            self._match(index)
            if reads:
                self.binding.check_reads(reads)
            result, raw = envelope.record(index, request, **options)
            proof = self.binding.seal(Kind.LOOKUP, raw, admission=_admission(request))
            self._match(index)
            return result, Receipt(raw, proof)

    def _verify(self, index, request, receipt):
        self._match(index)
        self.binding.verify(
            receipt.certificate, Kind.LOOKUP, receipt.lookup_der, admission=_admission(request)
        )

    def replay(self, index, request, receipt, **options):
        with self.publication.read(self.binding):
            self._verify(index, request, receipt)
            result = envelope.replay(receipt.lookup_der, index, request, **options)
            self._match(index)
            return result

    def ask(self, reader, pair, *, mode, k, choose, reads=()):
        """Hold the lease from planning through the reader and final authority check."""
        with self.publication.read(self.binding):
            self._match(reader.index)
            if reads:
                self.binding.check_reads(reads)
            request, result, raw = reader._retrieve(pair, mode, k)
            proof = self.binding.seal(Kind.LOOKUP, raw, admission=_admission(request))
            receipt = Receipt(raw, proof)
            selected = choose(tuple(i for i, _ in result.matches))
            self._verify(reader.index, request, receipt)
            # _deliver independently replays the plan, checks the proposed fields,
            # citation revision and the current grant immediately before delivery.
            answer = reader._deliver(pair, request, raw, selected)
            self._match(reader.index)
            return answer, receipt

"""AIS-1 integration gates for real catalog masks, mixed reads and revocation."""

from dataclasses import asdict, replace
from unittest.mock import patch

from bcir.asn1.knowledge_epoch import Certificate, Kind, KnowledgeEpoch, digest
from bcir.kbcir.knowledge import Binding, Publication, bind_scope
from bcir.kbcir.scope import ExecutionScope
from db import sources
from slm import record_profile as rp
from unicode import (
    envelope,
    epoch_lookup as el,
    lookup,
    lookup_examples,
    offline_rag as rag,
    rag_checks,
)
from unicode.lookup_checks import refuse, require


def _binding(index):
    epoch = el.from_index(
        index,
        tokenizer=digest(b"tokenizer"),
        checkpoint=digest(b"model"),
        plan_baseline=digest(el.BASELINE.read_bytes()),
    )
    return Binding(epoch, ExecutionScope(G={"model": "reader-v1"}))


def _ordinary():
    index, q = lookup_examples.example(dim=8)
    binding = _binding(index)
    epoch = binding.epoch
    run = el.Execution(Publication(epoch), binding)
    expected, original = envelope.record(index, q)
    result, proof = run.record(index, q)
    require(
        proof.lookup_der == original and result == expected == run.replay(index, q, proof),
        "epoch changed the original decision",
    )
    require(
        KnowledgeEpoch.decode(epoch.encode()) == epoch
        and Certificate.decode(proof.certificate).epoch == epoch.digest,
        "lost epoch",
    )
    require(
        bind_scope(ExecutionScope(), epoch).G["knowledgeEpoch"] == epoch.digest.hex(),
        "scope lost epoch",
    )
    read = binding.seal(Kind.STAGE, b"vectors")
    foreign = replace(epoch, checkpoint=digest(b"other model"))
    stale = Binding(foreign, ExecutionScope()).seal(Kind.STAGE, b"old")
    require(run.record(index, q, reads=(read,))[1] == proof, "mixed evidence handling")
    with patch.object(lookup.plan, "price", side_effect=AssertionError("priced mixed plan")):
        refuse(run.record, index, q, reads=(read, stale))
        s = index.spaces[0]
        for changed in (
            replace(s, generation="b" * 64),
            replace(s, ids=s.ids[::-1]),
            replace(s, packed=bytes(len(s.packed))),
            replace(s, shard_size=1),
        ):
            refuse(run.record, replace(index, spaces=(changed,)), q)
        refuse(run.record, replace(index, engine_generation="b" * 64), q)
        refuse(run.replay, index, q, replace(proof, lookup_der=original + b"x"))
        refuse(run.replay, index, q, replace(proof, certificate=stale))
    run.publication.publish(epoch, foreign)
    refuse(run.replay, index, q, proof)
    # The old binding still verifies history, without releasing a row.
    binding.verify(proof.certificate, Kind.LOOKUP, original)


def check(directory):
    _ordinary()
    reg = sources.Registry(directory)
    caps = tuple(
        rag.Capture(kind, "v", data.encode())
        for kind, data in zip(
            rag_checks.KINDS,
            ("കൊച്ചി\tനഗരം\tഒന്ന്\r\n", "കൊച്ചി\tജില്ല\tരണ്ട്\n", "മലയാളം\tഭാഷ\tമൂന്ന്\n"),
            strict=True,
        )
    )
    pub = rag_checks.ingest(reg, caps, 1, rp.MALAYALAM.generation)
    reader = rag_checks.reader(reg, pub, lambda: 1)
    index = reader.index
    binding = _binding(index)
    run = el.Execution(Publication(binding.epoch), binding)
    pair = ("കൊച്ചി", "നഗരം")
    req, result, original = reader._retrieve(pair, "structured", 3)
    actual, proof = run.record(index, req)
    require(
        actual == result == run.replay(index, req, proof) and proof.lookup_der == original,
        "bound source replay",
    )
    pin = envelope._pin(asdict(req.admission))
    for kind in (Kind.LOOKUP, Kind.INFERENCE, Kind.ACTION):
        refuse(binding.seal, kind, original)
    require(Certificate.decode(proof.certificate).admission == pin, "missing authority receipt")
    for changes in (
        {"user": "outsider"},
        {"org": "other"},
        {"purpose": "train"},
        {"rows": ()},
        {"at": 2},
        {"terms": ("kind=code",)},
        {"generation": "0" * 64},
    ):
        changed = replace(req, admission=replace(req.admission, **changes))
        refuse(run.replay, index, changed, proof)
    require(
        run.ask(reader, pair, mode="structured", k=3, choose=lambda choices: choices[0])[0].value
        == "ഒന്ന്",
        "authorized source answer",
    )
    foreign = replace(binding.epoch, registry=digest(b"unknown policy"))
    old = Binding(foreign, ExecutionScope()).seal(Kind.STAGE, b"features")
    with patch.object(reader, "_retrieve", side_effect=AssertionError("ranked mixed input")):
        refuse(
            run.ask,
            reader,
            pair,
            mode="structured",
            k=3,
            choose=None,
            reads=(proof.certificate, old),
        )
    before = reg.current()

    def revoke(choices):
        refuse(
            run.publication.publish, binding.epoch, replace(binding.epoch, tokenizer=digest(b"x"))
        )
        reg.apply([dict(op="revoke", org="team", source="file", at=2)], base=before)
        return choices[0]

    refuse(run.ask, reader, pair, mode="structured", k=3, choose=revoke)
    require(
        reg.current() != before and _binding(index).epoch.digest != binding.epoch.digest,
        "revocation did not move the epoch",
    )
    refuse(run.replay, index, req, proof)
    binding.verify(proof.certificate, Kind.LOOKUP, original, admission=pin)

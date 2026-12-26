"""L2 only. Fit a tiny frozen-policy head, export it, and exercise the SLM-4/5 boundary."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from array import array
from dataclasses import asdict
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(TOOLS.parents[1]), str(TOOLS), str(TOOLS / "unicode")]

import fetch
import generation
import torch
from bcir.frontends.models.decode import DecoderSpec
from bcir.hosted.models.model import HostedLlama
from bcir.hosted.models.checkpoint import tensor_mapping_digest
from bcir.hosted.training import (
    HostedEmbeddingStudent,
    StageTrainSpec,
    relational_embedding_targets,
    train_embedding_distillation,
)
from bcir.hosted.training.providers import relational_reference_loss
from unicode import envelope, lookup, query_projection as qp
from unicode.projection_checks import scalar


def policy_digest(model):
    return tensor_mapping_digest(dict(model.state_dict()))


def hidden(policy, seq):
    return policy.hidden_states(torch.tensor([seq], dtype=torch.long)).mean(dim=1)[0]


def run(directory, output):
    torch.set_num_threads(1)
    torch.manual_seed(101)
    torch.use_deterministic_algorithms(True)
    source = fetch.latin_input()
    snap = generation._publish(directory, source)
    categories = ("Lu", "Ll", "Nd", "Po")
    # ASCII byte-fallback IDs. Split within each class before fitting either head.
    subsets = [
        [r for r in source.characters if r.code_point < 128 and r.general_category == c][:8]
        for c in categories
    ]
    if not all(len(s) == 8 for s in subsets):
        raise ValueError("missing class")
    train = [r for s in subsets for r in s[:6]]
    held = [r for s in subsets for r in s[6:]]

    def teacher(row):
        if row.general_category not in categories:
            return [-0.5] * 4
        return [float(row.general_category == c) for c in categories]

    def sequence(row):
        return (row.code_point + 4,)

    spec = DecoderSpec(
        vocab_size=260,
        d_model=32,
        n_heads=4,
        n_layers=1,
        d_ff=64,
        activation="silu_gate",
        n_kv_heads=2,
        tied_embeddings=True,
        rms_norm_eps=1e-6,
    )
    policy = HostedLlama(spec, context_length=8).eval()
    pin = policy_digest(policy)
    student = HostedEmbeddingStudent(policy, 4)
    student.policy.requires_grad_(False)
    targets = relational_embedding_targets([teacher(r) for r in train])
    log = []
    report = train_embedding_distillation(
        student,
        [sequence(r) for r in train],
        targets,
        StageTrainSpec("embedding", 80, 0.01, seed=101),
        lambda event: log.append(asdict(event)),
    )
    if policy_digest(student.policy) != pin:
        raise ValueError("frozen policy moved")
    with torch.no_grad():
        # A Gram fit can rotate the basis. Fit the orthogonal map only on train.
        x = torch.stack([hidden(policy, sequence(r)) for r in train])
        z = torch.nn.functional.normalize(student.projection(x), dim=1)
        u, _, vt = torch.linalg.svd(z.T @ torch.tensor([teacher(r) for r in train]))
        rotated = (u @ vt).T @ student.projection.weight
        provider = ("uc8-category", "1", 4)
        head = qp.freeze(snap.digest, pin, provider, rotated.tolist(), group_size=32)
        data = head.encode()
        (output / "projection.json").write_bytes(data)
        codes = lookup.embed.quantize_q15([teacher(r) for r in source.characters])
        space = lookup.Space(
            "categories",
            provider,
            tuple(snap.catalog.ids),
            snap.catalog.manifest["fingerprint"],
            snap.digest,
            array("h", codes).tobytes(),
            1024,
            head.digest,
        )
        index = lookup.Index(snap, (space,), snap.digest)
        head = qp.load(data, space, pin)
        host = lookup.Host(frozenset({"both"}), True)
        rows = []
        for row in train + held:
            h = hidden(policy, sequence(row))
            request = qp.from_hidden(index, h.tolist(), pin, ((space.name, head),), 1)
            query = request.q[0][1]
            if query.codes != scalar(h.tolist(), head):
                raise ValueError("independent Q15 mismatch")
            result, der = envelope.record(index, request, host=host)
            reference = lookup.run(index, request, host=lookup.Host(frozenset({"reference"}), True))
            if result.matches != reference.matches:
                raise ValueError("reference ranking mismatch")
            if envelope.replay(der, index, request, host=host) != result:
                raise ValueError("DER replay failed")
            index_id = result.matches[0][0]
            rows.append(
                dict(
                    codepoint=row.code_point,
                    split="train" if row in train else "held",
                    target=row.general_category,
                    unaligned=categories[student.projection(h).argmax().item()],
                    aligned=categories[(rotated @ h).argmax().item()],
                    retrieved=source.characters[index_id].general_category,
                    global_row=index_id,
                    query=query.codes,
                    certificate=hashlib.sha256(der).hexdigest(),
                )
            )
        witness = dict(
            policy=pin,
            projection=head.digest,
            generation=snap.digest,
            hidden=h.tolist(),
            q15=query.codes,
            der=rows[-1]["certificate"],
        )
    score = {
        split: {
            name: sum(r[name] == r["target"] for r in rows if r["split"] == split)
            for name in ("unaligned", "aligned", "retrieved")
        }
        for split in ("train", "held")
    }
    for name, doc in (
        ("witness", witness),
        (
            "distillation",
            dict(
                torch=torch.__version__,
                report=asdict(report),
                reference=relational_reference_loss(targets),
                steps=log,
                results=rows,
                correct=score,
            ),
        ),
    ):
        (output / (name + ".json")).write_text(
            json.dumps(doc, sort_keys=True, allow_nan=False) + "\n", encoding="ascii", newline="\n"
        )
    print(report.initial_loss, report.final_loss, score)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temp:
        run(Path(temp), args.output)

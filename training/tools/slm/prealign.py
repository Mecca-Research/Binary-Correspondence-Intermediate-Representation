"""SLM-7 paired table experiment. No next-token or decoder promotion claims."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import tempfile
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from bcir.hosted.models.checkpoint import tensor_mapping_digest
from bcir.hosted.training.architectures import HostedSmallModel, train_small_supervised
from bcir.hosted.training.architecture_spec import SmallModelSpec
from bcir.hosted.training.contracts import StageTrainSpec, canonical_json, sha256_text
from bcir.hosted.training.pipeline import PipelineStageRecord, TrainingPipelineLedger
from bcir.hosted.training.prealign import FeatureEmbedding
from slm import prealign_data as data
from slm import record_profile as rp

WIDTH = 32


def require(condition, message):
    if not condition:
        raise ValueError(message)


def adapter(rows, tokenizer, generation=rp.GENERATION):
    return FeatureEmbedding(WIDTH, rows, generation, tokenizer, tokenizer_generation=rp.GENERATION)


def batch(pairs):
    return (
        torch.tensor([p.ids for p in pairs]),
        torch.tensor([p.route for p in pairs]),
        torch.tensor([p.distances for p in pairs], dtype=torch.float32),
        torch.tensor([p.skeleton for p in pairs]),
    )


def tabular(emb, ids):
    columns = [
        F.one_hot(col, table.num_embeddings)
        for col, table in zip(emb.categories[ids].unbind(-1), emb.tables, strict=True)
    ]
    numeric = emb.primary[ids]
    rows = torch.cat([*columns, numeric], -1).float()
    a, b = rows.unbind(1)
    return torch.cat([a, b, (a - b).abs()], -1).unsqueeze(1)


def fit_router(emb, train, held, seed, steps):
    x = tabular(emb, train[0])
    spec = SmallModelSpec("mlp", x.shape[-1], 32, 4)
    model = HostedSmallModel(spec)
    config = StageTrainSpec("supervised", steps, 0.01, batch_size=len(x), seed=seed)
    trace = []
    labels = train[1]
    report = train_small_supervised(model, x, labels, config, telemetry_sink=trace.append)
    model.eval().requires_grad_(False)
    prediction = model(tabular(emb, held[0])).argmax(-1)
    return (
        model,
        model(x).softmax(-1),
        dict(
            spec=asdict(spec),
            config=asdict(config),
            report=asdict(report),
            trace=[asdict(event) for event in trace],
            prediction=prediction.tolist(),
            correct=int((prediction == held[1]).sum()),
        ),
    )


class Alignment(nn.Module):
    def __init__(self, rows, tokenizer, generation=rp.GENERATION):
        super().__init__()
        self.token = nn.Embedding(len(rows), WIDTH)
        self.features = FeatureEmbedding(
            WIDTH, rows, generation, tokenizer, tokenizer_generation=generation
        )
        self.route = nn.Linear(WIDTH, 4)
        self.distances = nn.Linear(WIDTH, 3)
        self.records = nn.ModuleList(
            nn.Linear(WIDTH, t.num_embeddings) for t in self.features.tables
        )

    def forward(self, ids, mode, permutation):
        values = self.token(ids)
        if mode != "off":
            values = self.features(
                permutation[ids] if mode == "shuffled" else ids,
                values,
                generation=self.features.generation,
                tokenizer=self.features.tokenizer,
            )
        diff = (values[:, 0] - values[:, 1]).abs()
        return self.route(diff), F.softplus(self.distances(diff)), values


def stats(model, held, mode, perm):
    ids, target, d, _ = held
    with torch.no_grad():
        scores, distances, values = model(ids, mode, perm)
        labels = model.features.categories[ids]
        columns = torch.stack([m(values).argmax(-1) for m in model.records], -1)
        return dict(
            route_correct=int((scores.argmax(-1) == target).sum()),
            route_predictions=scores.argmax(-1).tolist(),
            record_correct=int((columns == labels).sum()),
            record_total=labels.numel(),
            mean_absolute_error=(distances - d).abs().mean(0).tolist(),
            distances=distances.tolist(),
        )


def update(model, optimizer, train, mode, perm, teacher):
    ids, target, d, same = train
    optimizer.zero_grad(set_to_none=True)
    scores, distances, values = model(ids, mode, perm)
    categories = model.features.categories[ids]
    record_loss = torch.stack(
        [
            F.cross_entropy(head(values).flatten(0, 1), col.flatten())
            for head, col in zip(model.records, categories.unbind(-1), strict=True)
        ]
    ).mean()
    gap = 1 - F.cosine_similarity(values[:, 0], values[:, 1])
    margin = torch.where(same, gap.square(), F.relu(0.5 - gap).square()).mean()
    loss = record_loss + F.cross_entropy(scores, target) + F.smooth_l1_loss(distances, d) + margin
    if teacher is not None:
        loss = loss + F.kl_div(scores.log_softmax(-1), teacher, reduction="batchmean")
    loss.backward()
    norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    return dict(loss=float(loss.detach()), grad_norm=float(norm))


def state_pin(model, optimizer):
    moments = {
        f"{i}.{k}": v
        for i, state in optimizer.state_dict()["state"].items()
        for k, v in state.items()
    }
    return tensor_mapping_digest(model.state_dict()), tensor_mapping_digest(moments)


def fit(
    rows,
    train,
    held,
    seed,
    steps,
    mode,
    teacher,
    router_pin,
    *,
    spec=rp.LATIN,
    pins=data.LATIN_PINS,
):
    def new():
        torch.manual_seed(seed)
        model = Alignment(rows, pins.tokenizer, spec.generation)
        return model, torch.optim.AdamW(model.parameters(), lr=0.02, weight_decay=0.01)

    model, opt = new()
    real = torch.tensor([i for i, row in enumerate(rows) if row])
    perm = torch.arange(len(rows))
    perm[real] = real[torch.randperm(len(real), generator=torch.Generator().manual_seed(seed + 1))]
    recipe = dict(
        mode=mode,
        seed=seed,
        steps=steps,
        teacher=router_pin if teacher is not None else None,
        tokenizer=pins.tokenizer,
        generation=spec.generation,
        targets=pins.targets,
        primary=pins.primary,
        width=WIDTH,
        lr=0.02,
        weight_decay=0.01,
        margin=0.5,
    )
    binding = sha256_text(canonical_json(recipe))
    trace = []
    midpoint = steps // 2
    saved = io.BytesIO()
    for i in range(steps):
        trace.append(update(model, opt, train, mode, perm, teacher))
        if i + 1 == midpoint:
            torch.save(
                dict(
                    binding=binding,
                    step=i + 1,
                    weights=model.state_dict(),
                    optimizer=opt.state_dict(),
                    rng=torch.get_rng_state(),
                ),
                saved,
            )
    pin, moments = state_pin(model, opt)
    resumed, other = new()
    saved.seek(0)
    state = torch.load(saved, map_location="cpu", weights_only=True)
    require(state["binding"] == binding and state["step"] == midpoint, "checkpoint mismatch")
    resumed.load_state_dict(state["weights"])
    other.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["rng"])
    for i in range(midpoint, steps):
        require(update(resumed, other, train, mode, perm, teacher) == trace[i], "resume drift")
    require(state_pin(resumed, other) == (pin, moments), "resume state drift")
    result = dict(
        recipe=recipe,
        trace=trace,
        midpoint=midpoint,
        model=pin,
        moments=moments,
        held=stats(model, held, mode, perm),
    )
    ledger = TrainingPipelineLedger(
        [
            PipelineStageRecord("data", (), spec.generation, spec.records, "unicode"),
            PipelineStageRecord(
                "tokenizer", (spec.generation,), pins.tokenizer, pins.targets, "bpe"
            ),
            PipelineStageRecord(
                "prealign",
                (pins.tokenizer,),
                pin,
                sha256_text(canonical_json(result)),
                "feature-embedding",
            ),
        ]
    )
    require(TrainingPipelineLedger.from_json(ledger.to_json()).digest == ledger.digest, "DAG drift")
    result.update(ledger=json.loads(ledger.to_json()), ledger_sha256=ledger.digest)
    return result, model


def prepare(root):
    profile, rows, pairs, unseen, _ = data.build(root)
    targets = [asdict(p) for p in pairs + unseen]
    require(profile.digest == data.TOKENIZER, "stale tokenizer")
    require(sha256_text(canonical_json(targets)) == data.TARGETS, "stale labels")
    return rows, batch(pairs), batch(unseen), targets


def check(root):
    from unicode.lookup_checks import refuse

    rows, train, held, _ = prepare(root)
    torch.manual_seed(101)
    emb = adapter(rows, data.TOKENIZER)
    primary = hashlib.sha256(emb.primary.contiguous().numpy().tobytes()).hexdigest()
    require(primary == data.PRIMARY, "host primary code differs")
    refuse(adapter, rows, data.TOKENIZER, "1" * 64)
    refuse(adapter(rows, "2" * 64).load_state_dict, emb.state_dict())
    ids = torch.tensor([[4 + 0xC3, 4 + 0xA9, 4 + ord("a"), 4 + ord("x")]])
    original = torch.randn(1, 4, WIDTH)
    pins = dict(tokenizer=data.TOKENIZER, generation=rp.GENERATION)
    out = emb(ids, original, **pins)
    require(torch.equal(out[:, :2], original[:, :2]), "partial scalar acquired features")
    require(torch.equal(out[:, :3], emb(ids[:, :3], original[:, :3], **pins)), "suffix leakage")
    refuse(emb, ids, original, generation="0" * 64, tokenizer=data.TOKENIZER)
    router, teacher, log = fit_router(emb, train, held, 101, 16)
    expected_input = sha256_text(
        canonical_json({"features": tabular(emb, train[0]).tolist(), "targets": train[1].tolist()})
    )
    require(log["report"]["input_sha256"] == expected_input, "router labels differ from tables")
    require(log["report"]["final_loss"] < log["report"]["initial_loss"], "router failed to fit")
    result, _ = fit(rows, train, held, 101, 6, "true", teacher, log["report"]["model_sha256"])
    require(result["trace"][-1]["loss"] < result["trace"][0]["loss"], "alignment failed to fit")
    require(
        tensor_mapping_digest(router.state_dict()) == log["report"]["model_sha256"],
        "router changed",
    )


def hosted_check():
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            root = Path(tmp)
            rp.generation.publish(root)
            check(root)
    finally:
        torch.set_num_threads(previous)


def main():
    from safetensors.torch import save_file
    from slm.transfer import save

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        rp.generation.publish(root)
        rows, train, held, targets = prepare(root)
        save(out / "targets.json", dict(train_count=len(train[0]), pairs=targets))
        summary = []
        for seed in (101, 202, 303):
            torch.manual_seed(seed)
            emb = adapter(rows, data.TOKENIZER)
            router, teacher, report = fit_router(emb, train, held, seed, 64)
            save(out / f"router-{seed}.json", report)
            save_file(router.state_dict(), str(out / f"router-{seed}.safetensors"))
            for mode in ("off", "true", "shuffled"):
                for routing in (False, True):
                    run, model = fit(
                        rows,
                        train,
                        held,
                        seed,
                        64,
                        mode,
                        teacher if routing else None,
                        report["report"]["model_sha256"],
                    )
                    tag = f"{seed}-{mode}-{'routed' if routing else 'direct'}"
                    save(out / f"{tag}.json", run)
                    save_file(model.state_dict(), str(out / f"{tag}.safetensors"))
                    s = run["held"]
                    summary.append(
                        dict(
                            run=tag,
                            correct=s["route_correct"],
                            n=len(held[0]),
                            record_correct=s["record_correct"],
                            record_total=s["record_total"],
                            mae=s["mean_absolute_error"],
                            resume=True,
                            model=run["model"],
                        )
                    )
        save(out / "summary.json", summary)


if __name__ == "__main__":
    main()

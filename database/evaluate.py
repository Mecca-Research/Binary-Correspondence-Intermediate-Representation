"""Run a saved or locally fitted Hangul checkpoint entirely offline."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path


def evaluate(root, seed=101, pair=None):
    here = Path(__file__).resolve().parent
    sys.path[:0] = [str(here / "tools/unicode"), str(here / "tools"), str(here.parent)]
    import torch
    from safetensors.torch import load_file

    from bcir.hosted.models.checkpoint import tensor_mapping_digest
    from database import warehouse
    from slm import prealign as study, prealign_data as data, record_profile as rp

    torch.set_num_threads(1)
    receipt = warehouse.verify(root)
    spec = rp.HANGUL
    if receipt["selection"]["profile"] != spec.profile:
        raise ValueError("expected the cumulative Hangul profile")
    saved = root / ("prealign" if receipt["fit"] else "model") / "Hang"
    targets = json.loads((saved / "targets.json").read_bytes())
    pins = data.RTL_PINS["Hang"]
    if (
        targets["profile"] != spec._asdict()
        or targets["pins"] != asdict(pins)
        or targets["train_count"] != 80
        or len(targets["pairs"]) != 104
        or data.sha256_text(data.canonical_json(targets["pairs"])) != pins.targets
    ):
        raise ValueError("target identity mismatch")
    rows = rp.records(root / "catalog", spec.generation)
    prefix, _, atomic = rp.alphabet(rows)
    profile = rp.UnicodeRecordInterface(rp.learn([], rows, 260 + len(prefix)), rows)
    features = [profile.features.get(i) for i in range(profile.bpe.vocab_size)]
    if profile.digest != pins.tokenizer or data.primary_digest(features) != pins.primary:
        raise ValueError("tokenizer or primary features changed")
    tag = saved / f"{seed}-true-direct"
    record = json.loads(tag.with_suffix(".json").read_bytes())
    state = load_file(tag.with_suffix(".safetensors"))
    if tensor_mapping_digest(state) != record["model"]:
        raise ValueError("checkpoint drift")
    model = study.Alignment(features, pins.tokenizer, spec.generation)
    model.load_state_dict(state)
    model.eval()
    held = [data.Pair(**p) for p in targets["pairs"][targets["train_count"] :]]
    stats = study.stats(model, study.batch(held), "true", None)
    fields = ("route_correct", "record_correct", "record_total", "route_predictions")
    if any(stats[k] != record["held"][k] for k in fields):
        raise ValueError("held-out predictions differ from the recorded result")
    summary = {"seed": seed, "routes": len(held), **{k: stats[k] for k in fields[:-1]}}
    if pair:
        if any(c not in atomic for c in pair):
            raise ValueError("choose two single characters from the installed repertoire")
        with torch.inference_mode():
            scores, distances, _ = model(torch.tensor([[atomic[c] for c in pair]]), "true", None)
            summary.update(
                pair=pair, route=int(scores.argmax(-1).item()), distances=distances[0].tolist()
            )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", choices=(101, 202, 303), type=int, default=101)
    parser.add_argument("--pair", nargs=2, metavar=("LEFT", "RIGHT"))
    args = parser.parse_args()
    print(json.dumps(evaluate(**vars(args)), ensure_ascii=False))

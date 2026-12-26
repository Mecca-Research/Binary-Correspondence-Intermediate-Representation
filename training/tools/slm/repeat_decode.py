"""Post-screen timing diagnostic. Keep the original screen and decision unchanged."""

import itertools
import json
import os
import statistics
from pathlib import Path

from checkpoints import load_weights
from evaluate import decode_bench
from native import Model, write_json
from record_profile import UnicodeRecordInterface, records
from train import ARMS, SEEDS, checked_data, features


def repeat(out):
    profile = UnicodeRecordInterface.from_json(
        (out / "tokenizer.json").read_text(encoding="utf-8"), records(out.parent / "slm-uc")
    )
    data = checked_data(out)
    measurements = []
    for order in itertools.permutations(ARMS):
        for seed in SEEDS:
            for pos, arm in enumerate(order):
                net = Model(out, seed, features(data, arm))
                run = out / f"{seed}-{arm}"
                net.params[:] = load_weights(run, "final")
                result = decode_bench(net, data, profile)
                net.close()
                reference = json.loads((run / "evaluation.json").read_bytes())["final"]["decode"]
                if result.pop("samples") != reference["samples"]:
                    raise ValueError("timing replay changed a prediction")
                measurements.append(dict(seed=seed, arm=arm, order=order, position=pos, **result))
        print(order, flush=True)
    speeds = {}
    for arm in ARMS:
        group = [m for m in measurements if m["arm"] == arm]
        speeds[arm] = {}
        for metric in ("decode_tokens_s", "prefill_tokens_s", "p95_ms"):
            values = [m[metric] for m in group]
            speeds[arm][metric] = dict(
                mean=statistics.mean(values),
                median=statistics.median(values),
                sd=statistics.stdev(values),
                count=len(values),
            )
    write_json(out / "decode_repeat.json", dict(aggregate=speeds, measurements=measurements))
    print(speeds)


if __name__ == "__main__":
    repeat(Path(os.environ["OUT"]).resolve())

"""Refuse noncausal logits, decode divergence or bad gradients before any study updates."""

import os
from pathlib import Path

import numpy as np
from native import HERE, Model, N, V, sha, write_json
from train import ARMS, checked_data, digest, features, state


def preflight(out):
    data = checked_data(out)
    example = data["train"][:1, :33]
    test = {}
    for arm in ARMS:
        net = Model(out, 101, features(data, arm))
        base = state(net)
        loss, _ = net.batch(example, True)
        original = net.logits[:32].copy()
        if not np.isfinite(net.grads).all():
            raise ValueError("nonfinite gradient")
        # Pick one high-magnitude coordinate in each of input, early and late blocks.
        checks = []
        for low, high in ((0, V * 192), (V * 192, V * 192 + 380000), (N - 380000, N - 192)):
            i = int(abs(net.grads[low:high]).argmax()) + low
            analytic = float(net.grads[i])
            x = float(net.params[i])
            h = 2e-4
            net.params[i] = x + h
            plus = net.batch(example)[0]
            net.params[i] = x - h
            minus = net.batch(example)[0]
            net.params[i] = x
            numeric = (plus - minus) / (2 * h)
            checks.append(dict(index=i, analytic=analytic, numeric=numeric))
            if not np.isclose(analytic, numeric, atol=0.0005, rtol=0.025):
                raise ValueError(f"gradient discrepancy {checks[-1]}")
        changed = example.copy()
        changed[:, 16:] = data["train"][4, 16:33]
        net.batch(changed)
        if not np.array_equal(original[:16], net.logits[:16]):
            raise ValueError("future token changed prefix logits")
        kv = np.stack([net.decode(int(tok), i) for i, tok in enumerate(example[0, :-1])])
        error = float(abs(kv - original).max())
        if not error < 0.0001:
            raise ValueError(f"decode drift {error}")
        head = original.copy()
        net.batch(example, True)
        net.update(0.0002)
        one = state(net)
        net.close()
        zero = Model(out, 101, np.zeros_like(data["features"]))
        zero.batch(example, True)
        equal = np.array_equal(head, zero.logits[:32])
        zero.update(0.0002)
        same_update = state(zero) == one
        zero.close()
        if (arm == "plain") != (equal and same_update):
            raise ValueError(f"zero-feature control mismatch {arm}")
        test[arm] = dict(
            init=base,
            one_step=one,
            loss=loss,
            max_decode_abs_error=error,
            gradient=checks,
            causal=True,
            logits_sha256=digest(original),
            matches_zero=equal and same_update,
        )
    if len({row["logits_sha256"] for row in test.values()}) != 3:
        raise ValueError("control collapsed")
    write_json(out / "preflight.json", dict(checks=test, protocol=sha(HERE / "protocol.json")))


if __name__ == "__main__":
    preflight(Path(os.environ["OUT"]).resolve())

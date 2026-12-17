"""Evidence hit rate per test tag: does the arm's evidence (k=4) contain the answer token, and every hop record?
For struct this uses the gold mention and path (oracle readouts), so it measures the store, not the readouts."""

import json, random, sys
from collections import defaultdict
from data import Env, build_eval
from kb import ABSTAIN, resolve_path

env = Env()
items = build_eval(env)
out = {}
for arm in ("text", "struct"):
    hit = defaultdict(lambda: [0, 0, 0])
    for i, it in enumerate(items):
        qa = it["qa"]
        if qa.answer == ABSTAIN:
            continue
        rng = random.Random(1000003 * i + 7)
        kw = {}
        if arm == "struct":
            kw = dict(mention=qa.mention, path=qa.path)
        ev = env.evidence(arm, qa, it["overlay"], rng, **kw)
        h = hit[it["tag"]]
        h[0] += 1
        h[1] += qa.answer in ev
        if qa.stale is not None:
            h[2] += qa.stale in ev
    out[arm] = {
        t: dict(
            n=v[0],
            answer_in_evidence=round(v[1] / v[0], 3),
            stale_in_evidence=round(v[2] / v[0], 3),
        )
        for t, v in hit.items()
    }
json.dump(out, open("runs/evidence_hit.json", "w", encoding="utf-8", newline="\n"), indent=1)
for arm, d in out.items():
    print(arm)
    [print("  ", t, v) for t, v in d.items()]

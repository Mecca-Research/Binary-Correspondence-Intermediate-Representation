"""Which relation path the readouts predict for the held-out composition (born_in then in_country), per seed.
Usage: python path_diag.py RUNS_DIR 101,202,303   (writes RUNS_DIR/unseen_path_predictions.json)"""

from __future__ import annotations

import collections
import json
import sys

import torch

from data import Env, build_eval
from evaluate import run
from kb import QEND, REL_NAMES, VOCAB, Q
from model import Cfg, Model


def main() -> None:
    runs, seeds = sys.argv[1], [int(s) for s in sys.argv[2].split(",")]
    torch.set_num_threads(1)
    env = Env()
    items = [it for it in build_eval(env) if it["tag"] == "twohop_unseen_path"]
    seqs = [it["prefix"] + [Q] + it["qa"].q_tokens + [QEND] for it in items]
    out = {}
    for s in seeds:
        cfg = json.load(open(f"{runs}/struct_s{s}.train.json", encoding="utf-8"))["cfg"]
        m = Model(
            Cfg(
                vocab=VOCAB,
                ff=480,
                readouts=True,
                hop_readout=cfg["hop_readout"],
                ans_readout=cfg.get("ans_readout", False),
            )
        )
        m.load_state_dict(torch.load(f"{runs}/struct_s{s}.pt"))
        m.eval()

        def ro(i, h, _lg, m=m):
            L = len(seqs[i])
            qs = L - 1 - len(items[i]["qa"].q_tokens)
            qm = torch.zeros(1, L, dtype=torch.bool)
            qm[0, qs : L - 1] = True
            with torch.no_grad():
                _, l1, l2 = m.readout(
                    h.float()[None],
                    torch.tensor([0]),
                    torch.tensor([L - 1]),
                    qm,
                    torch.tensor(seqs[i])[None],
                )
            r2 = int(l2.argmax(-1))
            return REL_NAMES[int(l1.argmax(-1))] + ("" if r2 == 0 else "+" + REL_NAMES[r2 - 1])

        out[s] = dict(collections.Counter(run(m, seqs, ro)).most_common())
        print(s, out[s], flush=True)
    with open(f"{runs}/unseen_path_predictions.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()

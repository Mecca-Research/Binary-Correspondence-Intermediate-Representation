#!/usr/bin/env python3
"""Write the synthetic world and the frozen evaluation set as plain JSON Lines, so the data can be read
without this code. Usage: python export_data.py OUTDIR

  world.json        the vocabulary layout, the people (names, aliases, group A or B), and every fact
  eval_kb.jsonl     the 1,910 frozen knowledge items: tag, question tokens, gold path, answer, update, prefix
  checksums.txt     sha256 of every file written here
"""

import hashlib
import json
import os
import sys

from data import Env, build_eval
from kb import ABSTAIN, R_TOK, REL_NAMES, WORLD_SEED, W, HELDOUT_PATH, SEEN_PATHS_TWOHOP


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    env = Env()
    w = env.w
    world = dict(
        seed=WORLD_SEED,
        vocab=dict(
            words=W,
            relation_tokens=dict(zip(REL_NAMES, R_TOK)),
            abstain=ABSTAIN,
            ranges=dict(
                recall=[0, 511],
                specials=[512, 529],
                words=[540, 599],
                first_names=[600, 699],
                last_names=[700, 799],
                cities=[800, 859],
                countries=[860, 871],
                companies=[880, 959],
            ),
        ),
        seen_twohop_paths=[[REL_NAMES[a], REL_NAMES[b]] for a, b in SEEN_PATHS_TWOHOP],
        heldout_path=[REL_NAMES[HELDOUT_PATH[0]], REL_NAMES[HELDOUT_PATH[1]]],
        people=[
            dict(
                id=p,
                name=list(nm),
                alias=list(w.alias[p]) if p in w.alias else None,
                group="A" if p in w.group_a else "B",
            )
            for p, nm in enumerate(w.people)
        ],
        unknown_train=[list(x) for x in w.unknown_train],
        unknown_test=[list(x) for x in w.unknown_test],
        facts=[
            dict(rel=REL_NAMES[rel], subject=list(key), object=obj)
            for (rel, key), obj in sorted(w.facts.items())
        ],
    )
    with open(f"{out}/world.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(world, f, indent=0)
    with open(f"{out}/eval_kb.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for it in build_eval(env):
            qa = it["qa"]
            f.write(
                json.dumps(
                    dict(
                        tag=it["tag"],
                        subject=list(qa.subj) if qa.subj[0] != "U" else ["U", list(qa.subj[1])],
                        mention=list(qa.mention),
                        question=qa.q_tokens,
                        mention_index=qa.ptr,
                        path=[
                            REL_NAMES[qa.path[0]],
                            None if qa.path[1] is None else REL_NAMES[qa.path[1]],
                        ],
                        answer=qa.answer,
                        stale_answer=qa.stale,
                        update_distance=it["dist"],
                        update=None
                        if it["overlay"] is None
                        else [[REL_NAMES[k[0]], list(k[1]), v] for k, v in it["overlay"].items()],
                        prefix=it["prefix"],
                    )
                )
                + "\n"
            )
    with open(f"{out}/checksums.txt", "w", encoding="utf-8", newline="\n") as f:
        for name in ("world.json", "eval_kb.jsonl"):
            f.write(f"{hashlib.sha256(open(f'{out}/{name}', 'rb').read()).hexdigest()}  {name}\n")


if __name__ == "__main__":
    main()

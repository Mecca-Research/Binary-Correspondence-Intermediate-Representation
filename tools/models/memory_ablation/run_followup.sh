#!/usr/bin/env bash
# One 2026-12-24 follow-up run: train (if missing), then score with every lookup control.
#   Usage: run_followup.sh KIND SEED [THREADS]
#   KIND shuf:   struct, shuffled records                                         -> runs_shufrec
#   KIND ans:    + per-hop path readout + relation-matched answer readout          -> runs_ans
#   KIND ansdet: as ans, the answer readout's loss kept off the backbone           -> runs_ans_detach
#   KIND hop:    shuffled records + per-hop path readout (the 2026-12-20 setup)    -> runs_hop_rep
set -euo pipefail
cd "$(dirname "$0")"
kind=$1; seed=$2; th=${3:-2}
case $kind in
  shuf)   out=runs_shufrec;    flags="--shuffle-records" ;;
  ans)    out=runs_ans;        flags="--shuffle-records --hop-readout --answer-readout" ;;
  ansdet) out=runs_ans_detach; flags="--shuffle-records --hop-readout --answer-readout --answer-readout-detach" ;;
  hop)    out=runs_hop_rep;    flags="--shuffle-records --hop-readout" ;;
  *) echo "unknown kind $kind" >&2; exit 2 ;;
esac
mkdir -p "$out"
if [ ! -f "$out/struct_s${seed}.pt" ]; then
  python train.py --arm struct --seed "$seed" --steps 1000 --p-recall 0.35 --threads "$th" --out "$out" $flags \
    > "$out/struct_s${seed}.log" 2>&1
fi
ev() { python evaluate.py --arm struct --seed "$seed" --runs "$out" --threads "$th" "$@" >> "$out/struct_s${seed}.eval.log" 2>&1; }
ev
ev --shuffle-evidence --no-cont
for lk in none wrong; do ev --lookup "$lk" --no-cont; done
for fx in open revoked stale; do ev --lookup registry --registry-fixture "$fx" --no-cont; done
if [ "$kind" != shuf ]; then
  python unicode_names.py --out "$out/unicode_names_s${seed}.json" --runs "$out" --seed "$seed" --threads "$th"
fi

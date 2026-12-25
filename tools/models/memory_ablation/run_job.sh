#!/usr/bin/env bash
# One run: train then evaluate.  Usage: run_job.sh TRACK ARM SEED [THREADS]
#   TRACK main: knowledge track, 1000 steps x 8 x 1024 = 8.2M tokens, 35% recall rows
#   TRACK cont: continuity track, 1200 steps x 8 x 1024 = 9.8M tokens, recall rows only
set -euo pipefail
cd "$(dirname "$0")"
track=$1; arm=$2; seed=$3; th=${4:-2}
if [ "$track" = main ]; then out=runs; steps=1000; pr=0.35; ev=""; else out=runs_cont; steps=1200; pr=1.0; ev="--cont-only"; fi
mkdir -p "$out"
if [ ! -f "$out/${arm}_s${seed}.pt" ]; then
  python train.py --arm "$arm" --seed "$seed" --steps "$steps" --p-recall "$pr" --threads "$th" --out "$out" \
    > "$out/${arm}_s${seed}.log" 2>&1
fi
python evaluate.py --arm "$arm" --seed "$seed" --runs "$out" --threads "$th" $ev > "$out/${arm}_s${seed}.eval.log" 2>&1

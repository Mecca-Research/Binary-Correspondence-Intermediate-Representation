#!/bin/bash
# The 2026-12-27 native hybrid accuracy runs: two lanes of 2 threads (BCIR is bit-identical at every thread count).
# Lane A: fully native MWMG (5 seeds) and native B0 under MIXER-EXT's optimizer (3 seeds).
# Lane B: PyTorch BF16 and MIXER-EXT MWMG on the two new seeds, and MIXER-EXT MWMG s101 again as a host check.
set -u
cd "$(dirname "$0")"
WORK=${BCIR_VS_PT_WORK:-/tmp/bcir_vs_pytorch}   # holds data/r1, lib/, venv/, runs/
BCIR_ROOT=${BCIR_ROOT:-$(cd ../../.. && pwd)}
export BCIR_ROOT BCIR_VS_PT_WORK=$WORK
OUT=$WORK/runs/acc; PY=$WORK/venv/bin/python; TOK=5000000
mkdir -p $OUT
log() { echo "$(date -u +%m-%d_%H:%M:%S) $*" >> $OUT/queue.log; }
laneA() {
  for s in 101 202 303; do
    log "A start NATIVE MWMG s$s"; python3 bcir_native_hybrid.py train --arm MWMG --seed $s --lr 2e-3 --tokens $TOK --threads 2 --evals 10 --out $OUT > $OUT/NATIVE_MWMG_s$s.log 2>&1; log "A end NATIVE MWMG s$s rc=$?"
  done
  for s in 101 202 303; do
    log "A start NATIVE B0 mixeropt s$s"; python3 bcir_native_b0.py --seed $s --lr 2e-3 --tokens $TOK --threads 2 --evals 10 --opt mixer-ext --out $OUT > $OUT/NATIVE_B0_mixeropt_s$s.log 2>&1; log "A end NATIVE B0 mixeropt s$s rc=$?"
  done
  for s in 404 505; do
    log "A start NATIVE MWMG s$s"; python3 bcir_native_hybrid.py train --arm MWMG --seed $s --lr 2e-3 --tokens $TOK --threads 2 --evals 10 --out $OUT > $OUT/NATIVE_MWMG_s$s.log 2>&1; log "A end NATIVE MWMG s$s rc=$?"
  done
  log "A DONE"
}
laneB() {
  for s in 404 505; do
    log "B start PT MWMG bf16 s$s"; $PY pt_train.py --arm MWMG --seed $s --lr 2e-3 --prec bf16 --tokens $TOK --threads 2 --evals 10 --out $OUT > $OUT/PTbf16_MWMG_s$s.log 2>&1; log "B end PT MWMG bf16 s$s rc=$?"
  done
  for s in 404 505 101; do
    log "B start EXT MWMG s$s"; python3 $BCIR_ROOT/tools/models/bakeoff_r1/r1_run.py --arm MWMG --seed $s --lr 2e-3 --data $WORK/data/r1 --lib $WORK/lib/base/bcir_mixer_ext.so --out $OUT/ext --tokens $TOK --threads 2 --evals 10 > $OUT/EXT_MWMG_s$s.log 2>&1; log "B end EXT MWMG s$s rc=$?"
  done
  log "B DONE"
}
laneA &
laneB &
wait
log ALLDONE

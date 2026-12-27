#!/bin/bash
# Accuracy runs: 5M tokens (1,220 steps of 8 x 512), 3 seeds, peak LR 2e-3, two lanes of 2 threads each.
# BCIR is bit-identical at every thread count, so its accuracy is unaffected by the lanes; times from
# these runs are contended and are not used (the timing study is separate).
set -u
cd "$(dirname "$0")"
WORK=${BCIR_VS_PT_WORK:-/tmp/bcir_vs_pytorch}   # holds data/r1, lib/, venv/, runs/
BCIR_ROOT=${BCIR_ROOT:-$(cd ../../.. && pwd)}
export BCIR_ROOT BCIR_VS_PT_WORK=$WORK
OUT=$WORK/runs/acc; mkdir -p $OUT
PY=$WORK/venv/bin/python
TOK=5000000
log() { echo "$(date -u +%m-%d_%H:%M:%S) $*" >> $OUT/queue.log; }
lane1() {
  for s in 101 202 303; do
    log "L1 start PT MWMG bf16 s$s"; $PY pt_train.py --arm MWMG --seed $s --lr 2e-3 --prec bf16 --tokens $TOK --threads 2 --evals 10 --out $OUT > $OUT/PTbf16_MWMG_s$s.log 2>&1; log "L1 end PT MWMG bf16 s$s rc=$?"
  done
  log "L1 start PT MWMG fp32 s101"; $PY pt_train.py --arm MWMG --seed 101 --lr 2e-3 --prec fp32 --tokens $TOK --threads 2 --evals 10 --out $OUT > $OUT/PTfp32_MWMG_s101.log 2>&1; log "L1 end PT MWMG fp32 s101 rc=$?"
  log "L1 start EXT B0 s101"; python3 $BCIR_ROOT/tools/models/bakeoff_r1/r1_run.py --arm B0 --seed 101 --lr 2e-3 --data $WORK/data/r1 --lib $WORK/lib/base/bcir_mixer_ext.so --out $OUT/ext --tokens $TOK --threads 2 --evals 10 > $OUT/EXT_B0_s101.log 2>&1; log "L1 end EXT B0 s101 rc=$?"
  for s in 101 202 303; do
    log "L1 start EXT R0 MWMG s$s"; python3 $BCIR_ROOT/tools/models/bakeoff_r0/r0_run.py --arm MWMG --seed $s --data /mnt/project-files/modular-ai/bakeoff-data --lib $WORK/lib/base/bcir_mixer_ext.so --out $OUT/r0ext --threads 2 > $OUT/EXT_R0_MWMG_s$s.log 2>&1; log "L1 end EXT R0 MWMG s$s rc=$?"
  done
  log "L1 DONE"
}
lane2() {
  for s in 101 202 303; do
    log "L2 start NATIVE B0 s$s"; python3 bcir_native_b0.py --seed $s --lr 2e-3 --tokens $TOK --threads 2 --evals 10 --out $OUT > $OUT/NATIVE_B0_s$s.log 2>&1; log "L2 end NATIVE B0 s$s rc=$?"
    log "L2 start EXT MWMG s$s"; python3 $BCIR_ROOT/tools/models/bakeoff_r1/r1_run.py --arm MWMG --seed $s --lr 2e-3 --data $WORK/data/r1 --lib $WORK/lib/base/bcir_mixer_ext.so --out $OUT/ext --tokens $TOK --threads 2 --evals 10 > $OUT/EXT_MWMG_s$s.log 2>&1; log "L2 end EXT MWMG s$s rc=$?"
    log "L2 start PT B0 bf16 s$s"; $PY pt_train.py --arm B0 --seed $s --lr 2e-3 --prec bf16 --wd-all --tokens $TOK --threads 2 --evals 10 --out $OUT > $OUT/PTbf16_B0_s$s.log 2>&1; log "L2 end PT B0 bf16 s$s rc=$?"
    log "L2 start PT B0 fp32 s$s"; $PY pt_train.py --arm B0 --seed $s --lr 2e-3 --prec fp32 --wd-all --tokens $TOK --threads 2 --evals 10 --out $OUT > $OUT/PTfp32_B0_s$s.log 2>&1; log "L2 end PT B0 fp32 s$s rc=$?"
  done
  for s in 101 202 303; do
    log "L2 start PT R0 MWMG s$s"; $PY pt_r0.py --arm MWMG --seed $s --prec bf16 --threads 2 --out $OUT/r0pt > $OUT/PT_R0_MWMG_s$s.log 2>&1; log "L2 end PT R0 MWMG s$s rc=$?"
  done
  log "L2 DONE"
}
lane1 &
lane2 &
wait
log ALLDONE

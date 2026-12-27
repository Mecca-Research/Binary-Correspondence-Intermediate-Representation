#!/bin/bash
# Clean timing study: each config 3 rounds, order rotated, single-thread FMA probe before each run.
set -u
cd "$(dirname "$0")"
WORK=${BCIR_VS_PT_WORK:-/tmp/bcir_vs_pytorch}   # holds data/r1, lib/, venv/, runs/
BCIR_ROOT=${BCIR_ROOT:-$(cd ../../.. && pwd)}
export BCIR_ROOT BCIR_VS_PT_WORK=$WORK
OUT=$WORK/runs/timing; mkdir -p $OUT
PY=$WORK/venv/bin/python
cfgs=(native_b0 ext_b0 ext_mwmg pt_b0_fp32 pt_b0_bf16 pt_mwmg_bf16 pt_mwmg_fp32 pt_mwmg_bf16_r32 ext_mwmg_march)
run() {
  local c=$1 r=$2
  echo "$(date -u +%H:%M:%S) $c r$r probe_gflops=$(./probe)" >> $OUT/probe.log
  case $c in
    native_b0) python3 bcir_native_b0.py --seed 101 --lr 2e-3 --out $OUT/r$r --max-steps 25 --evals 1 --slice-windows 8 >/dev/null 2>&1 ;;
    ext_b0) python3 speed_ext.py --arm B0 --steps 20 --out $OUT/r$r/ext_b0.json >/dev/null 2>&1 ;;
    ext_mwmg) python3 speed_ext.py --arm MWMG --steps 20 --out $OUT/r$r/ext_mwmg.json >/dev/null 2>&1 ;;
    ext_mwmg_march) python3 speed_ext.py --arm MWMG --steps 20 --lib $WORK/lib/march/bcir_mixer_ext.so --out $OUT/r$r/ext_mwmg_march.json >/dev/null 2>&1 ;;
    pt_b0_fp32) $PY pt_train.py --arm B0 --seed 101 --lr 2e-3 --prec fp32 --out $OUT/r$r --max-steps 25 --evals 1 --slice-windows 8 >/dev/null 2>&1 ;;
    pt_b0_bf16) $PY pt_train.py --arm B0 --seed 101 --lr 2e-3 --prec bf16 --out $OUT/r$r --max-steps 25 --evals 1 --slice-windows 8 >/dev/null 2>&1 ;;
    pt_mwmg_bf16) $PY pt_train.py --arm MWMG --seed 101 --lr 2e-3 --prec bf16 --out $OUT/r$r --max-steps 12 --evals 1 --slice-windows 8 >/dev/null 2>&1 ;;
    pt_mwmg_fp32) $PY pt_train.py --arm MWMG --seed 101 --lr 2e-3 --prec fp32 --out $OUT/r$r --max-steps 12 --evals 1 --slice-windows 8 >/dev/null 2>&1 ;;
    pt_mwmg_bf16_r32) $PY pt_train.py --arm MWMG --seed 101 --lr 2e-3 --prec bf16 --rec float32 --out $OUT/r$r --max-steps 12 --evals 1 --slice-windows 8 >/dev/null 2>&1 ;;
  esac
  echo "$(date -u +%H:%M:%S) $c r$r done" >> $OUT/probe.log
}
for r in 1 2 3; do
  mkdir -p $OUT/r$r
  n=${#cfgs[@]}
  for i in $(seq 0 $((n-1))); do run ${cfgs[$(( (i + r) % n ))]} $r; done
done
echo ALLDONE >> $OUT/probe.log

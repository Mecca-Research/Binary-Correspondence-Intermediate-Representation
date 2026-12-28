#!/bin/bash
# Clean timing of the fully native hybrid (2026-12-27): native MWMG and B0 against MIXER-EXT and PyTorch,
# each config alone on the machine, 3 rounds in rotated order, the one-thread FMA probe before each run.
set -u
cd "$(dirname "$0")"
WORK=${BCIR_VS_PT_WORK:-/tmp/bcir_vs_pytorch}   # holds data/r1, lib/, venv/, runs/
BCIR_ROOT=${BCIR_ROOT:-$(cd ../../.. && pwd)}
export BCIR_ROOT BCIR_VS_PT_WORK=$WORK
OUT=$WORK/runs/timing_hybrid; mkdir -p $OUT
PY=$WORK/venv/bin/python
[ -x ./probe ] || gcc -O2 probe.c -o probe
cfgs=(native_mwmg ext_mwmg native_b0 ext_b0 pt_mwmg_bf16)
run() {
  local c=$1 r=$2
  echo "$(date -u +%H:%M:%S) $c r$r probe_gflops=$(./probe)" >> $OUT/probe.log
  case $c in
    native_mwmg) python3 bcir_native_hybrid.py train --arm MWMG --seed 101 --out $OUT/r$r --max-steps 25 --evals 1 --slice-windows 8 --threads 4 >/dev/null 2>&1 ;;
    native_b0) python3 bcir_native_b0.py --seed 101 --lr 2e-3 --opt mixer-ext --out $OUT/r$r --max-steps 25 --evals 1 --slice-windows 8 >/dev/null 2>&1 ;;
    ext_b0) python3 speed_ext.py --arm B0 --steps 20 --out $OUT/r$r/ext_b0.json >/dev/null 2>&1 ;;
    ext_mwmg) python3 speed_ext.py --arm MWMG --steps 20 --out $OUT/r$r/ext_mwmg.json >/dev/null 2>&1 ;;
    pt_mwmg_bf16) $PY pt_train.py --arm MWMG --seed 101 --lr 2e-3 --prec bf16 --out $OUT/r$r --max-steps 12 --evals 1 --slice-windows 8 >/dev/null 2>&1 ;;
  esac
  echo "$(date -u +%H:%M:%S) $c r$r done" >> $OUT/probe.log
}
for r in 1 2 3; do
  mkdir -p $OUT/r$r
  n=${#cfgs[@]}
  for i in $(seq 0 $((n-1))); do run ${cfgs[$(( (i + r) % n ))]} $r; done
done
echo ALLDONE >> $OUT/probe.log

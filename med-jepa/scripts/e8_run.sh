#!/usr/bin/env bash
# E8 (docs/e1-e3-plan.md): one arm and pretraining seed. Trains the student on the E4b setup, then
# runs the E3 gate on it. Resumable: a finished gate (summary.json) is skipped, and an unfinished
# gate is rerun from an empty folder, because the gate reuses any token cache it finds there.
# Data folders come from CCEDD, CRIC, SIPAKMED and HERLEV in the environment.
set -euo pipefail
arm=$1
seed=$2
: "${CCEDD:?}" "${CRIC:?}" "${SIPAKMED:?}" "${HERLEV:?}"
case $arm in
mse) flag=latent ;;
self_sigreg | mse_pixels | mim) flag=$arm ;;
*) echo "unknown arm $arm" >&2 && exit 2 ;;
esac
run=runs/e8_${arm}_s${seed}
gate=${run}_gate
if [ -f "$gate/summary.json" ]; then
  echo "done: $gate"
  exit 0
fi
if [ ! -f "$run/results.json" ]; then
  uv run -q medjepa train-slide-jepa --arm "$flag" --seed "$seed" \
    --ccedd-dir "$CCEDD" --cric-dir "$CRIC" --sipakmed-dir "$SIPAKMED" --output-dir "$run" \
    --unfreeze 8 --lr-tower 1e-4 --guard-weight 0 --target residual --target-scale 0.2 0.3
fi
rm -rf "$gate"
uv run -q medjepa e3-gate --no-predictor --tower "$run/student_seed${seed}.pt" \
  --cric-dir "$CRIC" --sipakmed-dir "$SIPAKMED" --herlev-dir "$HERLEV" --output-dir "$gate"

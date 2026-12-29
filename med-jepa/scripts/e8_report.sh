#!/usr/bin/env bash
# E8 (docs/e1-e3-plan.md): the E7 audit over every finished E8 gate (meanpool Herlev transfer,
# cross R^2, pixels, rank), then each arm against the pass rule. Data folders as in e8_run.sh.
set -euo pipefail
: "${CRIC:?}" "${SIPAKMED:?}" "${HERLEV:?}"
gates=()
for arm in mse self_sigreg mse_pixels mim; do
  for seed in 0 1 2; do
    name=e8_${arm}_s${seed}
    if [ -f "runs/${name}_gate/summary.json" ]; then gates+=(--gate "${name}=${name}_gate"); fi
  done
done
uv run -q medjepa e7-audit "${gates[@]}" --cric-dir "$CRIC" --sipakmed-dir "$SIPAKMED" \
  --herlev-dir "$HERLEV" --output-dir runs/e8_audit
uv run -q medjepa e8-report

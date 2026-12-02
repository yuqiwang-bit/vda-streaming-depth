#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 3 ]]; then
    printf 'Usage: bash %s runtimes/RUNTIME_ID ASSET_ROOT NEW_OUTPUT_DIR\n' "$0" >&2
    exit 2
fi

workspace=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
runtime=$1
assets=$(realpath -- "$2")
output=$(realpath -m -- "$3")
mkdir -- "$output"
export PYTHONDONTWRITEBYTECODE=1
export GIT_OPTIONAL_LOCKS=0

archive="$assets/prior/B-b_002-predictions.zip"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -u "$workspace/scale/diagnose_scale.py" \
    --archive "$archive" --b-results "$workspace/scale/b-results" \
    --protocol "$workspace/common/protocol.json" --data-dir "$assets/data" \
    --config "$workspace/scale/scale_config.json" --runtime-name "$runtime" \
    --output "$output/scale" 2>&1 | tee "$output/scale.log"

python -u "$workspace/fixed/run_fixed_dev.py" \
    --runtime-name "$runtime" --asset-root "$assets" --archive-b-zip "$archive" \
    --output "$output/fixed" 2>&1 | tee "$output/fixed.log"

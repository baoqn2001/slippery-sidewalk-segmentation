#!/usr/bin/env bash
# Open labelme on one split prepared by prepare_labeling.py.
# Usage, from code/:  bash data_prep/open_labeling.sh test|val|train
set -euo pipefail

split="${1:-test}"
case "$split" in test|val|train) ;; *) echo "the split must be test, val or train" >&2; exit 2 ;; esac

root="$(cd "$(dirname "$0")/../../.." && pwd)"   # folder with the repository and data/
data="$root/data"
[ -d "$data/labeling/$split" ] || { echo "$data/labeling/$split does not exist; run prepare_labeling.py first" >&2; exit 1; }

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate labeling
exec labelme "$data/labeling/$split" \
  --output "$data/labels/json/$split" \
  --config "$data/labeling/labelme_config.yaml" \
  --logger-level warning

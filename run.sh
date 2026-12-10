#!/usr/bin/env bash
# Runs the pipeline in the current Python environment (see README.md).
#   bash run.sh prepare    -> download both datasets and build the deduplicated splits
#   bash run.sh bench      -> full benchmark (2 datasets x 5 families x 5 seeds)
#   bash run.sh nodedup    -> forests and boosting on the splits that keep the duplicates
#   bash run.sh audit      -> environment, duplicates, ambiguous rows, oracle bound, confusion matrices
#   bash run.sh figures    -> tables and figures of the paper
# Interrupted runs can be restarted: finished configurations are skipped.
set -euo pipefail

MODE="${1:?Usage: bash run.sh prepare|bench|nodedup|audit|figures}"
cd "$(dirname "$0")"

export DATA_DIR="${DATA_DIR:-$PWD/data}"
NJOBS="${NJOBS:--1}"
PROC="$DATA_DIR/processed"
OUT="${OUT:-results}"
mkdir -p "$OUT"

if [ "$MODE" != "prepare" ]; then
  # shellcheck disable=SC1091
  source "$DATA_DIR/paths.env"
fi

case "$MODE" in
  prepare)
    bash 01_download_data.sh
    source "$DATA_DIR/paths.env"
    python 02_prepare.py --dataset edgeiiot --csv "$EDGE_CSV"  --out "$PROC"
    python 02_prepare.py --dataset wustl    --csv "$WUSTL_CSV" --out "$PROC"
    ;;
  bench)
    for DS in edgeiiot wustl; do
      for FAM in linear tree forest boosting nn; do
        python 04_benchmark.py --data "$PROC/$DS" --family "$FAM" --out "$OUT/bench" --n-jobs "$NJOBS"
      done
    done
    ;;
  nodedup)
    python 02_prepare.py --dataset edgeiiot --csv "$EDGE_CSV"  --out "$PROC" --no-dedup
    python 02_prepare.py --dataset wustl    --csv "$WUSTL_CSV" --out "$PROC" --no-dedup
    for DS in edgeiiot_nodedup wustl_nodedup; do
      for FAM in forest boosting; do
        python 04_benchmark.py --data "$PROC/$DS" --family "$FAM" --k 0 --out "$OUT/bench" --n-jobs "$NJOBS"
      done
    done
    ;;
  audit)
    python 00_environment.py --out "$OUT/environment.json"
    python 06_audit_duplicates.py --dataset edgeiiot --csv "$EDGE_CSV"  --out "$OUT/audit_edgeiiot.json"
    python 06_audit_duplicates.py --dataset wustl    --csv "$WUSTL_CSV" --out "$OUT/audit_wustl.json"
    python 08_confusion.py --data "$PROC/edgeiiot" --out "$OUT/confusion_edgeiiot.json" --n-jobs "$NJOBS"
    python 08_confusion.py --data "$PROC/wustl"    --out "$OUT/confusion_wustl.json"    --n-jobs "$NJOBS"
    ;;
  figures)
    for DS in edgeiiot edgeiiot_nodedup wustl wustl_nodedup; do
      [ -f "$PROC/$DS/meta.json" ] && cp "$PROC/$DS/meta.json" "$OUT/meta_$DS.json"
    done
    python 05_analyze.py --results "$OUT/bench" --out analysis
    python 07_figures.py --results "$OUT/bench" --meta "$OUT" --out analysis/figures \
      --confusion "$OUT/confusion_edgeiiot.json"
    ;;
  *)
    echo "Unknown mode: $MODE (use prepare, bench, nodedup, audit or figures)"; exit 1 ;;
esac

#!/usr/bin/env bash
# Runs the pipeline in the current Python environment (see README.md).
#   bash run.sh prepare    -> download both datasets and build the deduplicated splits
#   bash run.sh bench      -> full benchmark (2 datasets x 5 families x 5 seeds)
#   bash run.sh nodedup    -> forests and boosting on the splits that keep the duplicates
#   bash run.sh audit      -> environment, duplicates, ambiguous rows, majority classifier, confusion matrices
#   bash run.sh robust     -> four more random splits and a temporal split
#   bash run.sh idletime   -> WUSTL-IIoT-2021 with IdleTime kept, same rows, random and temporal split
#   bash run.sh checks     -> shifted columns, features that drift over time, feature ablation and failing default settings
#   bash run.sh recommended -> the small models recommended in the paper on every split, bootstrap intervals (after robust)
#   bash run.sh connections -> cross-validation in which no connection is shared between training and test
#   bash run.sh figures    -> tables and figures of the paper
# Interrupted runs can be restarted: finished configurations are skipped.
set -euo pipefail

MODE="${1:?Usage: bash run.sh prepare|bench|nodedup|audit|robust|idletime|checks|recommended|connections|figures}"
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

bench_small() {   # $1 = prepared folder, $2 = numbers of features (0 = all), $3 = model seeds; no CNN
  for FAM in linear tree forest boosting; do
    python 04_benchmark.py --data "$PROC/$1" --family "$FAM" --k $2 --seeds $3 --out "$OUT/bench" --n-jobs "$NJOBS"
  done
  python 04_benchmark.py --data "$PROC/$1" --family nn --models mlp --k $2 --seeds $3 --out "$OUT/bench" --n-jobs "$NJOBS"
}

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
  robust)
    for DS in edgeiiot wustl; do
      CSV="$EDGE_CSV"
      if [ "$DS" = wustl ]; then CSV="$WUSTL_CSV"; fi
      python 02_prepare.py --dataset "$DS" --csv "$CSV" --out "$PROC" --split temporal
      bench_small "${DS}_temporal" "0 10" "0 1 2 3 4"
      for SEED in 1 2 3 4; do
        python 02_prepare.py --dataset "$DS" --csv "$CSV" --out "$PROC" --seed "$SEED"
        bench_small "${DS}_seed$SEED" "0 10" "0"
      done
    done
    ;;
  idletime)
    python 02_prepare.py --dataset wustl --csv "$WUSTL_CSV" --out "$PROC" --keep-columns IdleTime
    python 02_prepare.py --dataset wustl --csv "$WUSTL_CSV" --out "$PROC" --keep-columns IdleTime --split temporal
    bench_small wustl_keepIdleTime "0" "0 1 2 3 4"
    bench_small wustl_keepIdleTime_temporal "0" "0 1 2 3 4"
    ;;
  checks)
    python 11_check_alignment.py --csv "$EDGE_CSV" --out "$OUT/alignment_edgeiiot.json"
    for DS in edgeiiot wustl; do
      python 12_check_drift.py --data "$PROC/${DS}_temporal" --out "$OUT/drift_$DS.json"   # needs "robust"
      python 14_feature_ablation.py --data "$PROC/$DS" "$PROC/${DS}_temporal" --out "$OUT/ablation_$DS.json" --n-jobs "$NJOBS"
      for M in lgbm xgb mlp; do
        python 13_default_settings.py --model "$M" --data "$PROC/$DS" --out "$OUT/defaults_${DS}_$M.json" --n-jobs "$NJOBS"
      done
    done
    ;;
  recommended)
    for DS in edgeiiot wustl; do
      python 15_recommended_models.py --data "$PROC/$DS" "$PROC/${DS}_temporal" --rankings "$OUT/bench" --out "$OUT/recommended" --n-jobs "$NJOBS"
      python 15_recommended_models.py --data "$PROC/${DS}_seed1" "$PROC/${DS}_seed2" "$PROC/${DS}_seed3" "$PROC/${DS}_seed4" \
        --seeds 0 --rankings "$OUT/bench" --out "$OUT/recommended" --n-jobs "$NJOBS"
    done
    ;;
  connections)
    python 16_connection_split.py --dataset edgeiiot --csv "$EDGE_CSV"  --out "$OUT/connections" --n-jobs "$NJOBS"
    python 16_connection_split.py --dataset wustl    --csv "$WUSTL_CSV" --out "$OUT/connections" --n-jobs "$NJOBS"
    python 17_normal_support.py --csv "$EDGE_CSV" --out "$OUT/connections"
    python 16_connection_split.py --out "$OUT/connections" --latex analysis
    ;;
  figures)
    for DS in edgeiiot edgeiiot_nodedup wustl wustl_nodedup; do
      if [ -f "$PROC/$DS/meta.json" ]; then cp "$PROC/$DS/meta.json" "$OUT/meta_$DS.json"; fi
    done
    python 05_analyze.py --results "$OUT/bench" --out analysis
    REC=()
    if [ -d "$OUT/recommended" ]; then REC=(--recommended "$OUT/recommended"); fi
    python 09_robustness.py --results "$OUT/bench" ${REC[@]+"${REC[@]}"} --out analysis
    python 07_figures.py --results "$OUT/bench" --meta "$OUT" --out analysis/figures \
      --confusion "$OUT/confusion_edgeiiot.json"
    ;;
  *)
    echo "Unknown mode: $MODE (use prepare, bench, nodedup, audit, robust, idletime, checks, recommended, connections or figures)"; exit 1 ;;
esac

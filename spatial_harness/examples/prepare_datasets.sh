#!/usr/bin/env bash
# Step 1: prepare the evaluation datasets into $OUT. Set the source paths below
# (or export them); a dataset whose source is empty is skipped. Then run:
#   bash spatial_harness/examples/prepare_datasets.sh
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
PY="${PYTHON:-python3}"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
# The entries need no training framework: skip AlphaApollo's Ray/verl initialization.
export SPATIAL_HARNESS_INFERENCE_ONLY=1
OUT=${OUT:-$ROOT/data/prepared}

# MindCube: clone of github.com/mll-lab-nu/MindCube, the raw tinybench JSONL and the unzipped
# data/ directory that holds other_all_image/.
MINDCUBE_OFFICIAL_DIR=${MINDCUBE_OFFICIAL_DIR:-}
MINDCUBE_RAW=${MINDCUBE_RAW:-}
MINDCUBE_IMAGE_ROOT=${MINDCUBE_IMAGE_ROOT:-}
# MMSI-Bench: the official MMSI_Bench.parquet.
MMSI_PARQUET=${MMSI_PARQUET:-}
# SpatialRGPT-Bench: the released benchmark directory.
SPATIALRGPT_ROOT=${SPATIALRGPT_ROOT:-}
# SAT: SAT_val.parquet for SAT-Synth.
SAT_VAL_PARQUET=${SAT_VAL_PARQUET:-}

PREP="$ROOT/alphaapollo/data_preprocess"

if [ -n "$MINDCUBE_RAW" ]; then
  "$PY" -m alphaapollo.data_preprocess.prepare_mindcube --official_dir "$MINDCUBE_OFFICIAL_DIR" \
    --raw "$MINDCUBE_RAW" --image_root "$MINDCUBE_IMAGE_ROOT" --out_dir "$OUT/mindcube"
fi
if [ -n "$MMSI_PARQUET" ]; then
  "$PY" -m alphaapollo.data_preprocess.prepare_mmsi --input "$MMSI_PARQUET" \
    --image_dir "$OUT/mmsi/images" --out_jsonl "$OUT/mmsi/mmsi_bench.jsonl" --manifest "$OUT/mmsi/manifest.json"
fi
if [ -n "$SPATIALRGPT_ROOT" ]; then
  "$PY" -m alphaapollo.data_preprocess.prepare_spatialrgpt --dataset_root "$SPATIALRGPT_ROOT" \
    --output_dir "$OUT/spatialrgpt"
fi
if [ -n "$SAT_VAL_PARQUET" ]; then
  "$PY" -m alphaapollo.data_preprocess.prepare_sat --input "$SAT_VAL_PARQUET" \
    --indices-in "$PREP/sat_synth500_rand42_indices.json" --output-dir "$OUT/sat_synth"
fi

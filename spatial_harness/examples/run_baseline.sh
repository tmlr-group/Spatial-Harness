#!/usr/bin/env bash
# Baseline: the VLM alone answers from the prepared images and question; the LLM judge
# then scores every answer. Results: <output>/results.jsonl, <output>/summary.json.
#
# Usage: bash spatial_harness/examples/run_baseline.sh --config FILE --output DIR [options]
#   --config FILE          YAML of these flags, one per prepared dataset in
#                          spatial_harness/examples/configs/; a flag given here overrides its key
#   --data FILE            prepared JSONL (alphaapollo/data_preprocess/prepare_*.py)
#   --output DIR           new output directory (an existing one is refused)
#   --condition C          raw_qa (default): images + question;
#                          aug_cgmap_in: the MindCube prompt that also carries the GT map
#   --model / --base-url   policy model and OpenAI-compatible endpoint
#                          (default Qwen/Qwen3.5-27B-FP8 at http://127.0.0.1:8000/v1)
#   --judge-model / --judge-base-url   LLM judge (default: the policy model and endpoint)
#   --api-key-env NAME     environment variable holding the API key (default: none)
#   --workers N            cases in parallel (default 1)
#   --check                validate the inputs only
#   --resume / --retry-failed   continue a run: pass only --output
#
# Examples (likewise sat_synth.yaml, mmsi.yaml and spatialrgpt.yaml):
#   bash spatial_harness/examples/run_baseline.sh \
#     --config spatial_harness/examples/configs/mindcube.yaml --output results/base-mindcube
#   bash spatial_harness/examples/run_baseline.sh \
#     --config spatial_harness/examples/configs/mindcube_gt_map.yaml --condition aug_cgmap_in \
#     --output results/base-mindcube-gtmap
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
# The entries need no training framework: skip AlphaApollo's Ray/verl initialization.
export SPATIAL_HARNESS_INFERENCE_ONLY=1
exec "${PYTHON:-python3}" -m spatial_harness.common.entrypoint baseline "$@"

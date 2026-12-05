#!/usr/bin/env bash
# Spatial Harness (Full): perception builds the map from the raw images and question,
# routing sends it to the Reasoner (or the question to the independent VLM), then the
# LLM judge scores every answer. Needs the five tool services in spatial_harness/vision_servers/.
# Results: <output>/results.jsonl, <output>/summary.json; <output>/query_contracts.jsonl holds
# the parsed questions and cases/<n>/perceiver.jsonl the saved perception.
#
# Usage: bash spatial_harness/examples/run_spatial_reasoning.sh --config FILE --output DIR [options]
#   --config FILE          YAML of these flags, one per prepared dataset in
#                          spatial_harness/examples/configs/; a flag given here overrides its key
#   --data FILE            prepared raw JSONL (no map)
#   --output DIR           new output directory (an existing one is refused)
#   --model / --base-url   policy model and endpoint (default Qwen/Qwen3.5-27B-FP8 at http://127.0.0.1:8000/v1)
#   --judge-model / --judge-base-url   LLM judge (default: the policy model and endpoint)
#   --api-key-env NAME     environment variable holding the API key (default: none)
#   --locate-anything-url / --orient-any-url / --moge2-url / --reloc3r-url / --object-reranker-url
#                          tool services (default http://127.0.0.1:19200/mcp ... 19204/mcp)
#   --workers N            cases in parallel (default 1)
#   --check                validate the inputs only
#   --resume / --retry-failed   continue a run: pass only --output
#
# Example (likewise sat_synth.yaml, mmsi.yaml and spatialrgpt.yaml):
#   bash spatial_harness/examples/run_spatial_reasoning.sh \
#     --config spatial_harness/examples/configs/mindcube.yaml --output results/full-mindcube
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
# The entries need no training framework: skip AlphaApollo's Ray/verl initialization.
export SPATIAL_HARNESS_INFERENCE_ONLY=1
exec "${PYTHON:-python3}" -m spatial_harness.common.entrypoint spatial_reasoning "$@"

# Spatial Harness entries

Three experiment entries, each followed by LLM-judge evaluation. Run them through their
scripts with a dataset configuration (`--config examples/configs/<dataset>.yaml`;
command-line flags override its keys); every script's header lists its flags and an
example command.

| Script | Entry | `kind` | Runs |
| --- | --- | --- | --- |
| `examples/run_baseline.sh` | `common/entrypoint.py` | `baseline` | The VLM alone, from the images and question (`--condition aug_cgmap_in`: the prompt also carries the GT map) |
| `examples/run_reasoner.sh` | `common/entrypoint.py` | `reasoner` | The Reasoner over a given map: any map in `env_kwargs.cognitive_map` (here the GT map) |
| `examples/run_spatial_reasoning.sh` | `common/entrypoint.py` | `spatial_reasoning` | Perception builds the map, routing sends it to the Reasoner or the question to the independent VLM |

`examples/prepare_datasets.sh` prepares the datasets with
`alphaapollo/data_preprocess/prepare_*.py`.

## Internal organization

| Directory | Responsibility |
| --- | --- |
| `common/` | Flags and config validation, the `Experiment` entry and the item `Worker` (baseline, Reasoner over a given map, Full), request/response evidence, evaluation |
| `pipeline/` | Baseline, perception, routing and Reasoner stages; frozen query contracts |
| `vision_servers/` | Locate, depth, orientation, relative pose and reranker services |
| `examples/` | Data preparation, the three entry scripts and one YAML configuration per prepared dataset (`configs/`) |

The Spatial Harness environment itself is part of AlphaApollo:

| AlphaApollo path | Responsibility |
| --- | --- |
| `alphaapollo/core/environments/spatial_reasoning/perception/` | `Perceiver`: text parsing, vision tools, fusion, routing and map compilation |
| `alphaapollo/core/environments/spatial_reasoning/reasoner/` | Reasoner environment and manager, image boundary, reference distances |
| `alphaapollo/core/environments/spatial_reasoning/utils/` | Dataset loading, scoring, LLM judge, path resolution |
| `alphaapollo/core/environments/spatial_reasoning/worldstate.py` | World-state model shared by perception and the Reasoner |
| `alphaapollo/core/environments/prompts/spatial_reasoning.py` | Reasoner policy and final-answer prompts |
| `alphaapollo/core/tools/` | `SpatialReasoningToolGroup` (`spatial_tool_group.py`), the MuJoCo engine interface (`mujoco_spatial.py`) and the image/text tool adapters |
| `alphaapollo/core/generation/multimodal_agent.py` | OpenAI-compatible multimodal client |
| `alphaapollo/data_preprocess/prepare_*.py` | MindCube, MMSI, SAT and SpatialRGPT preparation |

`pipeline/` modules are implementation stages with no command line of their own, not
additional public experiment protocols; `pipeline/run_reasoner.py` is the policy-only
counterpart of AlphaApollo's `evolving_main`.

## Where the text a model sees is written

| Text | File |
| --- | --- |
| Reasoner prompt, API reference, tool-use guide, worked examples | `alphaapollo/core/environments/prompts/spatial_reasoning.py` |
| Map format block, world-state and evidence text added to the question | `pipeline/run_perceiver.py` |
| Reference distances for distance-order questions | `alphaapollo/core/environments/spatial_reasoning/reasoner/reference_distances.py` |
| Evidence-gate messages | `alphaapollo/core/environments/spatial_reasoning/reasoner/env.py` |
| Final-answer rule and answer-check prompts | `pipeline/final_answer.py` |
| Base prompt and its single-letter recovery request | `pipeline/run_baselines.py` |
| Perceiver question-parsing prompts | `alphaapollo/core/environments/spatial_reasoning/perception/prompts.py` |
| Perceiver entity, relation, camera and per-view prompts | `alphaapollo/core/tools/{entity,relation,camera,observation}_tools.py` |
| Tool output format and engine error messages | `alphaapollo/core/tools/spatial_tool_group.py`, `mujoco_spatial.py` |
| Judge prompts | `alphaapollo/core/environments/prompts/judges/*.yaml` |

## What a run writes

| Path under `<output>/` | Content |
| --- | --- |
| `config.json`, `manifest.json` | The frozen configuration; hashes of the input, the images and the source |
| `results.jsonl`, `summary.json` | One record per case; overall and per-category accuracy. A run with a failed case writes `INCOMPLETE.json` and no summary |
| `cases/<n>/input.jsonl` | The prepared row of the case |
| `cases/<n>/perceiver.jsonl` | Perceiver output: the serialized state, the compiled map, the evidence text and the tool trace |
| `cases/<n>/routed.jsonl`, `route-receipt.json` | What goes to the Reasoner or the image route, and the routing decision |
| `cases/<n>/result.jsonl` | The trajectory (every request, reply and tool output), the final answer and the judge verdict |
| `cases/<n>/PREDICTION.json`, `COMPLETE.json` | The frozen answer, so `--resume` can only re-judge it; the completion receipt |
| `cases/<n>/api/`, `captures/`, `worker.log` | Every model request and response; the engine renders; the worker log |

A prepared row carries the ground truth (`ground_truth`, `judge_target`) next to the public
input. No prompt builder reads these fields; they reach only the judge, after the answer is
final. The `max_pixels` field of the prepared image records is not read either: every entry
caps images at 409,600 pixels.

See the [setup notes](docs/setup.md).

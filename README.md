<h1 align="center">
  <img src="assets/logo.svg" alt="Spatial Harness logo" height="36" align="absmiddle">
  Spatial Harness
</h1>

<p align="center"><strong>Grounding spatial reasoning in executable world states with physics engines.</strong></p>

<p align="center">
  <a href="https://aboriginer.github.io/">Chentao Cao</a><sup>1</sup>&emsp;
  <a href="https://andrewzhou924.github.io/">Zhanke Zhou</a><sup>1</sup>&emsp;
  Sangni Duan<sup>1</sup>&emsp;
  <a href="https://bhanml.github.io/">Bo Han</a><sup>1</sup>&emsp;
  <a href="https://hangli-hl.github.io/">Hang Li</a><sup>2</sup>
</p>

<p align="center">
  <sup>1</sup>TMLR Group, Department of Computer Science, Hong Kong Baptist University&emsp;<sup>2</sup>ByteDance Seed
</p>

<p align="center">
  <a href="https://spatial-harness.github.io/">Website</a> ·
  <a href="https://arxiv.org/abs/2611.11344">Paper</a> ·
  <a href="#interactive-demo--mcp-server">Interactive Demo &amp; MCP</a> ·
  <a href="#execution-walkthrough">Walkthrough</a> ·
  <a href="#results">Results</a> ·
  <a href="#mujoco-engine-api">MuJoCo API</a> ·
  <a href="#install">Installation</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#citation">Citation</a>
</p>

<p align="center">
  <a href="https://colab.research.google.com/github/tmlr-group/Spatial-Harness/blob/main/spatial_harness/examples/colab_demo.ipynb">
    <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab">
  </a>
  <a href="https://huggingface.co/spaces/Aboriginer/Spatial-Harness">
    <img src="https://img.shields.io/badge/🤗%20Hugging%20Face-Interactive%20Demo-blue" alt="Hugging Face Space">
  </a>
  <a href="spatial_harness/examples/mcp_server/README.md">
    <img src="https://img.shields.io/badge/MCP%20Server-14%20MuJoCo%20Tools-emerald" alt="MCP Server">
  </a>
  <a href="#-alpha-systems"><img src="https://img.shields.io/badge/Alpha-Systems-405B78?style=flat-square" alt="Alpha Systems"></a>
</p>

**Spatial Harness** lets a vision-language model (VLM) execute spatial reasoning
instead of imagining it. The scene is written as an explicit world state and
instantiated in a physics engine, so a turn or a move is computed from the geometry,
and the model answers from measurements and rendered views that it can check its
judgment against. The assumed layout and the result of every operation stay available
for inspection, and the same harness works with open- and closed-weight VLMs. On
MindCube it improves Qwen3.5-27B from 52.70% to 71.14%, 7.52 points above pySpatial;
given the annotated scene, it reaches 98.25%, against 71.81% when the model reasons
over the same scene internally.

<p align="center">
  <img src="assets/motivation.png" width="95%" alt="Top: a VLM represents the scene implicitly and imagines the requested turn. Bottom: Spatial Harness writes an explicit world state and executes the turn in a physics engine.">
</p>

## Execution Walkthrough

<p align="center">
  <img src="assets/walkthrough.png" width="95%" alt="Multi-view MindCube question solved via compiled MuJoCo world state and two-turn stateful Python execution with rendered visual feedback.">
</p>

Given three partial input views and a multi-step spatial question, the **Perceiver**
compiles object locations, metric bearings, and question constraints into an explicit
MuJoCo scene. The **Reasoner** then interacts with the persistent `mujoco_sim` state
via Python calls—executing a 180° turn, inspecting the rendered view, and turning again
to verify what lies behind—before producing a grounded answer.

## Results

<p align="center">
  <img src="assets/mindcube_results.png" width="95%" alt="MindCube accuracy of seven VLMs for Base and Spatial Harness, without and with the GT map.">
</p>

MindCube accuracy across seven VLMs. Gray bars are direct reasoning (Base) and blue
bars are Spatial Harness. Solid bars use the images and question only; hatched bars
give both methods the same ground-truth (GT) layout, where Spatial Harness outperforms
Base on every model. With Qwen3.5-27B, Spatial Harness also improves SAT from 81.80%
to 83.20%, MMSI-Bench from 33.40% to 39.50% and SpatialRGPT-Bench from 48.20% to
83.31%.

#### End-to-End Multi-Benchmark Results (Without GT Map, `Qwen3.5-27B`)

| Benchmark | Base VLM | Spatial Harness | Gain |
| :--- | :---: | :---: | :---: |
| **MindCube** (1,050 questions) | 52.70% | **71.14%** | +18.44% |
| **SpatialRGPT-Bench** | 48.20% | **83.31%** | +35.11% |
| **MMSI-Bench** (1,000 questions) | 33.40% | **39.50%** | +6.10% |
| **SAT** | 81.80% | **83.20%** | +1.40% |

#### MindCube Accuracy Across 7 VLMs

| Backbone VLM | Base (w/o GT map) | Spatial Harness (w/o GT map) | Base (w/ GT map) | Spatial Harness (w/ GT map) |
| :--- | :---: | :---: | :---: | :---: |
| **Qwen2.5-VL-7B** | 35.59% | **35.71%** | 30.35% | **56.51%** |
| **Qwen2.5-VL-32B** | 40.16% | **56.00%** | 46.35% | **83.78%** |
| **Qwen2.5-VL-72B** | 41.46% | **55.33%** | 41.46% | **84.22%** |
| **Qwen3.5-27B** | 52.70% | **71.14%** | 71.81% | **98.25%** |
| **Kimi K2.5** | 50.67% | **72.67%** | 81.27% | **94.10%** |
| **GPT-5.4-mini** | 44.25% | **59.62%** | 44.79% | **82.86%** |
| **GLM-5V-Turbo** | 64.06% | **64.67%** | 67.46% | **89.68%** |

> **Key comparisons & ablations (MindCube, `Qwen3.5-27B`):** Outperforms `pySpatial` (+7.52 pts on `Qwen3.5-27B`, +5.4% avg) and video-world-model test-time scaling (`MindJourney`); grounded physics-engine feedback outperforms multi-turn model-internal self-review (**98.25%** vs. **77.8%**). Ablation ladder: VLM Map (41.3%) -> w/o Visual (53.0%) -> w/o Text (68.4%) -> Full End-to-End (**71.14%**) -> GT Map (**98.25%**).


## MuJoCo Engine API

The stateful physics execution backend (`alphaapollo/core/tools/mujoco_spatial.py`) can
be used directly as a standalone Python module to compile cognitive maps or continuous
3D metric scenes, move cameras deterministically, render headless EGL views, and query
exact geometry:

```python
from alphaapollo.core.tools.mujoco_spatial import MuJoCoSpatialExecutor

sim = MuJoCoSpatialExecutor({"output_dir": "mujoco_captures"})
sim.set_cognitive_map({
    "objects": [
        {"name": "window", "position": [4, 5]},
        {"name": "dressing table", "position": [6, 4]},
        {"name": "grey-green decorative wall", "position": [4, 2]},
    ],
    "views": [
        {"name": "View 1", "position": [4, 4], "facing": "up"},
    ],
})

sim.set_camera([4, 4], "up")
sim.turn_around()                      # deterministic 180° rotation; pose persists across calls
img_path = sim.capture_image()         # headless MuJoCo render with labeled 3D proxies
distances = sim.get_distances()        # exact metric distances from the current camera pose
```

During closed-loop VLM reasoning, the sandboxed `mujoco_sim` proxy exposes 14 engine
methods:

| Category | Methods | Purpose |
| --- | --- | --- |
| **Viewpoint control** | `set_camera`, `turn_left`, `turn_right`, `turn_around`, `rotate_left`, `rotate_right`, `move_forward`, `move_backward`, `move_left`, `move_right` | Update persistent camera position and heading in 3D space |
| **Geometric measurement** | `get_distances`, `get_current_view`, `describe_camera_motion` | Query exact distances, camera pose, and relative motion between views |
| **Rendering** | `capture_image`, `capture_image_and_metadata` | Render updated perspectives with projected object labels and metadata |

## Interactive Demo & MCP Server

Try Spatial Harness's stateful MuJoCo physics engine with **zero GPU or vision-server setup**:

### 1. 1-Click Colab & Local Gradio Demo (5 Authentic MindCube Scenes)
- **Google Colab (Live MuJoCo, Free):** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tmlr-group/Spatial-Harness/blob/main/spatial_harness/examples/colab_demo.ipynb) — runs all 5 real MindCube multi-view cases + an editable sandbox directly in Colab (`spatial_harness/examples/colab_demo.ipynb`).
- **Interactive Web Walkthrough:** Try the zero-latency walkthrough on the [Project Page](https://spatial-harness.github.io/#interactive-demo) or [Hugging Face Space](https://huggingface.co/spaces/Aboriginer/Spatial-Harness).
- **Run Full Live Gradio Demo + Python REPL Locally:**
  ```bash
  pip install -r spatial_harness/examples/hf_space/requirements.txt
  python spatial_harness/examples/hf_space/app.py
  ```

### 2. Lightweight MuJoCo MCP Server (Claude Code / Claude Desktop / Cursor / Codex)
Expose `MuJoCoSpatialExecutor` (scene compilation + all 14 stateful MuJoCo spatial tools) to any MCP-compatible AI agent in **under 200 lines** ([`spatial_harness/examples/mcp_server/server.py`](spatial_harness/examples/mcp_server/server.py)):

```bash
pip install -r spatial_harness/examples/mcp_server/requirements.txt
# Quick smoke test
python spatial_harness/examples/mcp_server/smoke_test.py
# Add to Claude Code
claude mcp add spatial-harness-mujoco -- python /abs/path/to/Spatial-Harness/spatial_harness/examples/mcp_server/server.py
```

See [`spatial_harness/examples/mcp_server/README.md`](spatial_harness/examples/mcp_server/README.md) for Claude Desktop, Cursor, and Codex config snippets, or browse the server tools and quality checks on [Glama](https://glama.ai/mcp/servers/tmlr-group/Spatial-Harness).

## Install

### Core Environment (Recommended Starting Point)

If you want to use the standalone `MuJoCoSpatialExecutor` API or run the Reasoner
against any existing OpenAI-compatible VLM endpoint (e.g., an API or remote vLLM
server), you only need a single environment:

```bash
conda create -n spatial-harness python==3.12 -y
conda activate spatial-harness

git clone https://github.com/tmlr-group/Spatial-Harness.git
cd Spatial-Harness
pip install -r spatial_harness/requirements.txt
```

<details>
<summary><b>Optional: Local Model Server (vLLM) &amp; 5 Vision Services (for full end-to-end benchmark reproduction)</b></summary>

The full end-to-end pipeline runs the local VLM server and five vision perception
services in separate environments:

```bash
# Model server
conda create -n vllm python==3.12 -y
conda activate vllm
pip install vllm==0.31.0
```

```bash
# Vision services
conda create -n spatial-harness-vision python==3.11 -y
conda activate spatial-harness-vision
pip install torch==2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cu128
pip install "git+https://github.com/microsoft/MoGe.git@74fbce054ebed49800de42d0ad0e83495065719a"
pip install -r spatial_harness/vision_servers/requirements.txt

git clone --recursive https://github.com/ffrivera0/reloc3r ../reloc3r
git -C ../reloc3r checkout 761fac648e9c21fd7dcda01ab2ccd4fc20058102 && git -C ../reloc3r submodule update
git clone https://github.com/SpatialVision/Orient-Anything-V2 ../Orient-Anything-V2
git -C ../Orient-Anything-V2 checkout 73b11c9dc83e84daeb563d0c766831f2c66b0a18
```

</details>

The [setup notes](spatial_harness/docs/setup.md) cover CUDA 12 drivers, GPU memory and
the model revisions the paper used.

## Quick Start

### Fast Try: Reasoner Only (No Vision Services Needed)

To try the MuJoCo Reasoner immediately with any OpenAI-compatible VLM endpoint (no
vision servers required), prepare MindCube and pass `--model` and `--base-url`:

```bash
bash spatial_harness/examples/run_reasoner.sh \
    --config spatial_harness/examples/configs/mindcube_gt_map.yaml \
    --model <your-vlm-model> \
    --base-url <your-openai-compatible-endpoint> \
    --output results/reasoner-mindcube-gtmap
```

### Full Benchmark Reproduction

**1. Start the services.** The policy, the Perceiver's VLM and the LLM judge are all
`Qwen/Qwen3.5-27B-FP8`, served at `http://127.0.0.1:8000/v1`. The five vision services
listen on ports 19200–19204; only the full end-to-end pipeline needs them.

```bash
# in the vllm environment
vllm serve Qwen/Qwen3.5-27B-FP8 --port 8000 --max-model-len 32768 \
    --limit-mm-per-prompt '{"image": 12, "video": 0}'

# in the spatial-harness-vision environment; add `stop` to stop them
PYTHON=$(which python) GPU_BIG=1 GPU_SMALL=0 \
RELOC3R_REPO=$PWD/../reloc3r SPATIAL_HARNESS_ORIENT_SOURCE=$PWD/../Orient-Anything-V2 \
bash spatial_harness/vision_servers/serve_lean.sh
```

<details>
<summary><b>2. Prepare the datasets (MindCube, MMSI-Bench, SAT, SpatialRGPT-Bench)</b></summary>

Download the benchmark sources and convert them; the prepared files land in
`data/prepared/`:

```bash
hf download MLL-Lab/MindCube data.zip --repo-type dataset --revision 9c941b46a6bd65b6914669ef7a579948fc9c8467 --local-dir data/raw/mindcube
(cd data/raw/mindcube && unzip -q data.zip)
git clone https://github.com/mll-lab-nu/MindCube data/raw/MindCube-official
git -C data/raw/MindCube-official checkout b8b7062adf6d3e49d588a7d014a0a787553d09ec
hf download RunsenXu/MMSI-Bench MMSI_Bench.parquet --repo-type dataset --revision ec7c92bfaf7728fcca1d61e3e224e190af309436 --local-dir data/raw/mmsi
hf download array/SAT SAT_val.parquet --repo-type dataset --revision bda5dde942d7f7b41bff7935f086ed9a9e348ae3 --local-dir data/raw/sat
hf download a8cheng/SpatialRGPT-Bench --repo-type dataset --revision 01b38d2c7aa805223518c061f2a7602ad8f491ef \
    --include "SpatialRGPT-Bench_v1.json" --include "images/*" --local-dir data/raw/spatialrgpt

MINDCUBE_OFFICIAL_DIR=$PWD/data/raw/MindCube-official \
MINDCUBE_RAW=$PWD/data/raw/mindcube/data/raw/MindCube_tinybench.jsonl \
MINDCUBE_IMAGE_ROOT=$PWD/data/raw/mindcube/data \
MMSI_PARQUET=$PWD/data/raw/mmsi/MMSI_Bench.parquet \
SAT_VAL_PARQUET=$PWD/data/raw/sat/SAT_val.parquet \
SPATIALRGPT_ROOT=$PWD/data/raw/spatialrgpt \
bash spatial_harness/examples/prepare_datasets.sh
```

</details>

**3. Run.** Each script runs one method on one dataset configuration and scores every
answer with the LLM judge.

```bash
# Base: the VLM alone, from the images and question
bash spatial_harness/examples/run_baseline.sh --config spatial_harness/examples/configs/mindcube.yaml --output results/base-mindcube

# Spatial Harness: the Perceiver builds the world state, then the Reasoner answers
bash spatial_harness/examples/run_spatial_reasoning.sh --config spatial_harness/examples/configs/mindcube.yaml --output results/full-mindcube

# With the GT map: Base reads it in the prompt, Spatial Harness runs the Reasoner on it
bash spatial_harness/examples/run_baseline.sh --config spatial_harness/examples/configs/mindcube_gt_map.yaml --condition aug_cgmap_in --output results/base-mindcube-gtmap
bash spatial_harness/examples/run_reasoner.sh --config spatial_harness/examples/configs/mindcube_gt_map.yaml --output results/reasoner-mindcube-gtmap
```

For the other benchmarks, replace the configuration with `sat_synth.yaml`, `mmsi.yaml`
or `spatialrgpt.yaml`. A run writes `<output>/summary.json` (overall and per-category
accuracy) and `<output>/results.jsonl`. `--workers N` runs N cases in parallel,
`--model` and `--base-url` point a run at another OpenAI-compatible endpoint, and
`--help` lists all flags. The judge defaults to the policy model and endpoint; the paper
judged every model with Qwen3.5-27B, so pass `--judge-model` and `--judge-base-url` when
you evaluate another model.

## Repository layout

```text
.
├── alphaapollo/             AlphaApollo framework, with the Spatial Harness environment added:
│   ├── core/environments/prompts/             Reasoner prompts and LLM judges
│   ├── core/environments/spatial_reasoning/   Perceiver, Reasoner environment, scoring, world state
│   ├── core/generation/multimodal_agent.py    OpenAI-compatible multimodal client
│   ├── core/tools/                            MuJoCo engine interface and spatial tools
│   └── data_preprocess/prepare_*.py           MindCube, MMSI, SAT and SpatialRGPT preparation
├── assets/                  Figures
├── docs/                    AlphaApollo's own documentation
├── examples/                AlphaApollo's own examples
└── spatial_harness/         Spatial Harness experiments
    ├── common/              Shared entry, configuration, per-case worker, evaluation
    ├── docs/                Setup notes
    ├── examples/            Data preparation, the three entry scripts, dataset configurations
    ├── pipeline/            Stages: baseline, perception, routing, Reasoner
    └── vision_servers/      The five vision tool services
```

## Documentation

- [Setup notes](spatial_harness/docs/setup.md): CUDA 12 drivers, GPU memory, model revisions, run settings
- [Entry layout](spatial_harness/README.md): the three entries and where their code lives

## 🔗 Alpha Systems

Spatial Harness extends AlphaApollo with a persistent MuJoCo scene that a model can query and explore. [AlphaApollo’s robotics examples](https://github.com/tmlr-group/AlphaApollo/tree/main/examples/robotics) show how agents use visual observations to plan and act.

| System | Role in the self-improvement loop |
| :---: | :--- |
| [<img src="https://raw.githubusercontent.com/AndrewZhou924/AndrewZhou924/35390eceba33069cba072776d42c10350629ca45/assets/alphaapollo-logo.svg" width="40" height="40" alt=""><br>**AlphaApollo**](https://github.com/tmlr-group/AlphaApollo) | **Reason**<br>Solve tasks with foundation models, tools, and skills. |
| [<img src="https://raw.githubusercontent.com/AndrewZhou924/AndrewZhou924/35390eceba33069cba072776d42c10350629ca45/assets/alphadiana-logo.svg" width="40" height="40" alt=""><br>**AlphaDiana**](https://github.com/tmlr-group/AlphaDiana) | **Measure**<br>Evaluate results, diagnose failures, and track costs. |
| [<img src="https://raw.githubusercontent.com/AndrewZhou924/AndrewZhou924/35390eceba33069cba072776d42c10350629ca45/assets/alphahebe-logo.svg" width="40" height="40" alt=""><br>**AlphaHebe**](https://github.com/tmlr-group/AlphaHebe) | **Improve**<br>Use feedback to refine the model or harness for the next run. |

## Citation

If you use Spatial Harness in your research, please cite:

```bibtex
@inproceedings{cao2026spatialharness,
    title={Spatial Harness: Grounding Spatial Reasoning in Executable World States with Physics Engines},
    author={Chentao Cao and Zhanke Zhou and Sangni Duan and Bo Han and Hang Li},
    booktitle={NeurIPS},
    year={2026},
}
```

## Acknowledgement

Spatial Harness is built on top of [AlphaApollo](https://github.com/tmlr-group/AlphaApollo)
and uses [MuJoCo](https://github.com/google-deepmind/mujoco),
[LocateAnything](https://huggingface.co/nvidia/LocateAnything-3B),
[MoGe](https://github.com/microsoft/MoGe),
[Orient Anything V2](https://github.com/SpatialVision/Orient-Anything-V2) and
[Reloc3r](https://github.com/ffrivera0/reloc3r). We thank the contributors of these
projects.

## License

Spatial Harness is released under the [Apache 2.0 license](LICENSE).

# Setup notes

Details behind the install and start commands in the [README](../../README.md).

## Experiments

The experiments need no training framework, so AlphaApollo's `installation.sh` is not
required. Rendering uses MuJoCo with EGL; `MUJOCO_EGL_DEVICE_ID` selects the EGL device
(default 0).

## Model server

The model runs with thinking disabled on vLLM 0.31.0.

- **Two 24 GB GPUs.** Add `--tensor-parallel-size 2 --gpu-memory-utilization 0.95` to
  `vllm serve`.
- **CUDA 12 drivers.** The PyPI wheel is built for CUDA 13; with a CUDA 12 driver,
  install the CUDA 12.9 build instead:

  ```bash
  pip install "vllm @ https://github.com/vllm-project/vllm/releases/download/v0.31.0/vllm-0.31.0%2Bcu129-cp38-abi3-manylinux_2_28_x86_64.whl" \
      --extra-index-url https://download.pytorch.org/whl/cu129
  pip install "torchcodec==0.16.0+cu129" --index-url https://download.pytorch.org/whl/cu129   # 0.17 needs CUDA 13
  ```

- **FlashInfer.** If FlashInfer's sampler fails to compile, set
  `VLLM_USE_FLASHINFER_SAMPLER=0`.

## Vision services

`serve_lean.sh` runs LocateAnything-3B on `GPU_BIG` and the other four services on
`GPU_SMALL`.

- **Image paths.** The services read images by the absolute paths in the prepared files,
  so run them on the host that runs the experiments, or on one where the same paths hold
  the same images.
- **GPU memory.** LocateAnything-3B answers the parallel cases concurrently and peaked at
  about 33 GiB, so give `GPU_BIG` 40 GB or more. On a 24 GB GPU it ran out of memory at
  `--workers 16` but not at `--workers 2`. Its out-of-memory errors fail their cases,
  which `--retry-failed` reruns.
- **Weights.** The services download their weights from Hugging Face on first start. The
  paper used `nvidia/LocateAnything-3B@c32291ca`, `Ruicheng/moge-2-vitl-normal@cb0e8bbd`,
  `siyan824/reloc3r-512@55014aae`, `Qwen/Qwen3-Reranker-0.6B@e61197ed` and
  `Viglong/OriAnyV2_ckpt@34fe2ecb`.

## Datasets

| Benchmark | Items | Note |
| --- | --- | --- |
| MindCube tinybench | 1,050 | Two prepared files: without and with the GT cognitive map |
| SAT-Synth | 500 | The subset fixed by `alphaapollo/data_preprocess/sat_synth500_rand42_indices.json` |
| MMSI-Bench | 1,000 | |
| SpatialRGPT-Bench | 749 | |

## Runs

- **Settings.** The runs use temperature 0, thinking disabled, at most 409,600 pixels per
  image, 8,192 answer tokens and five Reasoner steps; the Perceiver uses 1,024 output
  tokens.
- **Variation.** The MindCube numbers with the GT map and the MindCube Base number are
  means over three runs; single runs differ by about one point (MindCube Base: 53.62,
  52.38, 52.10).
- **Outputs.** A run keeps each case's requests, responses and scores under
  `<output>/cases/`.
- **Failures.** A technical failure (API, tool service) fails its case and the run ends
  incomplete; `--retry-failed --output DIR` runs those cases again. `--check` validates
  the inputs without calling the model or the tools.

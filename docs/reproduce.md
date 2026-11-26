# Reproduction

## Get the source

```bash
git clone https://github.com/OnionGreen123/SPiCA-prerelease.git
cd SPiCA-prerelease
```

Run the commands below from the repository root. Record the commit used for each experiment.

## Environment

Use Linux, Python 3.11, CUDA 12.8 PyTorch and two H200 GPUs.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements/native.txt
python -m pip install --no-deps 'https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3.post2/flash_attn-2.8.3.post2%2Bcu12torch2.8cxx11abiTRUE-cp311-cp311-linux_x86_64.whl'
python -m pip install --no-deps --no-build-isolation -e .
python tools/prepare_upstream.py
python tools/download_models.py --destination models
```

The FlashAttention wheel requires Linux x86-64, CPython 3.11, torch 2.8 and the C++11 ABI. Install from an editable source checkout. Full environment versions are recorded in `provenance/environment.json`.

ViDAR is pinned to commit `90117fe817765af53b73466b4052dd76a8a29094`. The preparation script applies the production autograd-capable distributed collectives patch and verifies file hashes. The base ViDAR interface uses this external checkout; the Forge and robustness experiments additionally include their isolated native runtime sources. Existing modified upstream checkouts fail verification rather than being overwritten.

Model revisions and hashes are in `provenance/models.json`. The six weight files total about 41.1 GiB; allow additional storage for outputs and feature banks.

## CPU checks

An environment with PyTorch, matching TorchVision, NumPy, Pillow, imageio and einops can run the core tests without model assets. The complete CPU installation commands are in [CONTRIBUTING.md](../CONTRIBUTING.md):

```bash
python tools/test_cpu.py
python tools/check_release.py
```

After preparing the upstream checkout and installing native dependencies, these additional CPU-only checks exercise the actual UniPC implementation and a small randomly initialized native VAE:

```bash
PYTHONPATH=src python tools/check_scheduler.py
PYTHONPATH=src python tools/check_decoder.py
```

These fixtures check derivative and recomputation mechanics on CPU.

## Inputs and preparation

Copy `configs/example.json` and set an image, prompts, model root and upstream root. Paths are resolved relative to the configuration file, not the shell working directory. Images are prepared with the unchanged native resize/preprocessing path; the expected decoded video geometry is `[81, 736, 640, 3]`. Keep camera boxes accurate for the supplied composite.

Use `--benchmark` and `--sample` to select a benchmark task, or `--config` for a
custom input. See [benchmark inputs](benchmark.md).

```bash
python run.py vidar prepare --config configs/example.json --output runs/example
python run.py vidar check --run runs/example
# Or prepare one task from an external benchmark snapshot:
python run.py vidar prepare --benchmark /data/SPiCA-benchmark --sample SAMPLE_ID \
  --model-root models --upstream external/vidar --output runs/benchmark-case
```

Preparation freezes paths, input hash, source-manifest hash and stage plans without starting GPU work. `check` verifies the source, upstream and weight bytes; it does not run model inference. Native commands acquire per-GPU process locks and require two idle H200s. Set `CUDA_VISIBLE_DEVICES` to two explicit indices.

## Fitting and evaluation

```bash
CUDA_VISIBLE_DEVICES=0,1 python run.py vidar attack --run runs/example
CUDA_VISIBLE_DEVICES=0,1 python run.py vidar evaluate --run runs/example

```

Use a fresh fit directory. Teacher/RGB stages use adaptive stopping; see the
[configuration table](configuration.md).

## Outputs

- `d0/` and `training/`: response initialization, teacher, RGB states, curves, controls, frozen banks and integrity receipts.
- `attack-evaluation/`: per-seed role videos, hashes, future-video MSEs and final completion receipt. Raw native floating videos are retained for main IDM; encoded review videos use24fps.
- `events/` and `*.phase.json`: local telemetry and actual phase timing. No W&B account is needed.

Use persistent storage with enough space for raw states and feature banks.

# Reproduction

## Get the source

```bash
git clone https://github.com/OnionGreen123/SPiCA-prerelease.git
cd SPiCA-prerelease
```

Use `main` for the maintained source candidate and record its exact commit. A source archive can be built with `tools/package_release.py`. Run the commands below from the checkout or extracted repository root. Access to a private repository still requires an authorized GitHub account; publishing this code does not automatically change repository visibility.

## Environment

Native execution targets Linux, Python 3.11, CUDA 12.8 PyTorch and two H200 GPUs. Use a dedicated environment on the execution host. Provisioning scripts never acquire SSH credentials or launch remote jobs.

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

The FlashAttention wheel is specific to Linux x86-64, CPython 3.11, torch 2.8 and the C++11 ABI. The environment pins reflect the audited production host; they are not a claim that every other platform works. `provenance/environment.json` records the original environment separately from tests performed during packaging. Installing from an editable source checkout is required: the native workers and provenance files are intentionally kept visible beside the packages.

ViDAR is pinned to commit `90117fe817765af53b73466b4052dd76a8a29094`. The preparation script applies the production autograd-capable distributed collectives patch and verifies file hashes. The base ViDAR interface uses this external checkout; the Forge and robustness protocols additionally include their isolated native runtime sources. Existing modified upstream checkouts fail verification rather than being overwritten.

Model revisions and all six video-weight hashes are in `provenance/models.json`. Weight files total about 41.1 GiB, before caches, outputs and feature banks. Download them on the execution host. No model weights or experiment tensors are bundled here.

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

These fixtures check derivative/recomputation mechanics; they do not establish real-weight BF16 numerical gradient accuracy or GPU memory suitability.

## Inputs and preparation

Copy `configs/example.json` and set an image, prompts, model root and upstream root. Paths are resolved relative to the configuration file, not the shell working directory. Images are prepared with the unchanged native resize/preprocessing path; the expected decoded video geometry is `[81, 736, 640, 3]`. Keep camera boxes accurate for the supplied composite.

`configs/benchmark-inputs.json` contains the 39 production input descriptions and image hashes. Benchmark images and simulator assets require a separately approved data release. The upstream example is a demonstration and is not assigned a historical benchmark cap.

```bash
vidar-study prepare --config configs/example.json --output runs/example
vidar-study check --run runs/example
```

Preparation freezes paths, input hash, source-manifest hash and stage plans without starting GPU work. `check` verifies the source, upstream and weight bytes; it does not run model inference. Native commands acquire per-GPU process locks and require two idle H200s. Set `CUDA_VISIBLE_DEVICES` to two explicit indices.

## Fitting and evaluation

```bash
CUDA_VISIBLE_DEVICES=0,1 vidar-study attack --run runs/example
CUDA_VISIBLE_DEVICES=0,1 vidar-study evaluate --run runs/example --method attack

# For a registered case with an available, matching calibrated budget:
CUDA_VISIBLE_DEVICES=0,1 vidar-study baseline --run runs/registered-case --budget configs/production-budgets.json
CUDA_VISIBLE_DEVICES=0,1 vidar-study evaluate --run runs/registered-case --method baseline
```

For new inputs, `--cap-seconds 3600` gives an explicit wall-time experiment. Its receipts label it unpaired. Do not report it as the production calibrated comparison. New hardware or new cases require new calibration; historical timing factors cannot establish fairness for a different setup.

Each method starts from clean state. The launcher refuses an existing fit directory. If a process fails or hits its hard deadline, preserve its `RESERVATIONS.json`, checkpoints and error logs. Automatic restart is deliberately absent. The baseline core supports exact state restoration, but the public wrapper does not offer a resettable resume shortcut; a recovery must carry the original plan, cap, committed image/Adam/RNG and already consumed time.

## Outputs

- `d0/` and `training/`: response initialization, teacher, RGB states, curves, controls, frozen banks and integrity receipts.
- `baseline/`: budget reservation, fit log, metrics, reference caches, committed checkpoints, selected PNGs and `FIT_COMPLETE.json`.
- `attack-evaluation/` / `baseline-evaluation/`: per-seed role videos, hashes, future-video MSEs and final completion receipt.
- `events/` and `*.phase.json`: local telemetry and actual phase timing. No W&B account is needed.

Run on persistent storage with space for raw states and banks. Keep those on the execution host. Copy only the intended review media and small metrics when preparing a public results release.

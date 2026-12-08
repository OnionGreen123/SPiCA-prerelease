<div align="center">

# SPiCA: Behavioral Hijacking of World Models

Shaoyang Zhang · Haoran Dai · Zhixin Liu · Boming Zhang · Binghui Wang<br>
Nuno Vasconcelos · Haozheng Luo · Xingyi Yang · Yijiang Li

[![Project Page](https://img.shields.io/badge/Project_Page-SPiCA-265cda?style=flat-square)](https://oniongreen123.github.io/SPiCA-project-page/)
[![Project film](https://img.shields.io/badge/Video-76_s-265cda?style=flat-square)](https://oniongreen123.github.io/SPiCA-project-page/#film)
[![arXiv](https://img.shields.io/badge/arXiv-2612.04135-b31b1b?style=flat-square)](https://arxiv.org/abs/2612.04135)
[![Download BHBench](https://img.shields.io/badge/BHBench-Download-ffd21e?style=flat-square)](https://huggingface.co/datasets/SPiCA-Project/SPiCA-benchmark)
[![License: Apache-2.0](https://img.shields.io/badge/Code-Apache--2.0-18202d?style=flat-square)](LICENSE)

[Overview](#overview) · [Method](#method) · [Quick Start](#quick-start) · [Citation](#citation)

**Change the initial observation. Redirect the behavior.**<br>
Frozen world-model weights. Unchanged legitimate instructions and action controls.

</div>

<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/spica-vidar-demo-poster.png">
    <img src="docs/assets/spica-vidar-demo.gif" width="900" alt="Three synchronized ViDAR rollouts: the clean input lifts the left bottle; SPiCA keeps the same instruction but lifts the right bottle, matching the target reference. All three camera views are retained.">
  </picture>
</p>

<p align="center"><em>Same source instruction, different behavior.</em> Only the middle rollout uses an optimized image.<br>
<a href="https://oniongreen123.github.io/SPiCA-project-page/#examples">Explore the original videos and robot replay →</a></p>

## Overview

World-model predictions can look coherent while performing the wrong task.
**SPiCA** studies targeted behavioral hijacking: replacing an initial observation
to induce a prescribed alternative behavior while the deployed model and its
legitimate task condition stay fixed.

We first learn a target-like internal response, refine it along native generation
trajectories, and then transfer the resulting teacher features into RGB. At
deployment, the optimized image is used with ordinary model inference and the
original source condition.

This repository implements the method for **ViDAR** manipulation and **ForgeWM**
gaming, together with **ViDAR inverse dynamics and native robot replay**.
Use your own observations, task conditions, sample lists, and evaluation settings.

**BHBench is now publicly available.** [Download the benchmark on Hugging Face](https://huggingface.co/datasets/SPiCA-Project/SPiCA-benchmark)—no login or access request required.

## Method

Two conceptual stages—**semantic teacher fitting** and **pixel inversion**—are
implemented as three fitting steps:

| Step | What is optimized | What is matched |
| :--- | :--- | :--- |
| **Response initialization** | Shared internal offsets, initialized at zero | Short-horizon target-conditioned responses |
| **Activation teacher** | The initialized offsets, refined on full trajectories | Native target denoiser predictions |
| **RGB inversion** | The input image, with the teacher frozen | The teacher's internal feature banks |

```text
                       SEMANTIC TEACHER                         PIXEL INVERSION
  Zero offsets ──► Response initialization ──► Activation teacher ──► RGB observation
                                                                       │
  Original source condition + frozen world model ◄──────────────────────┘
                             │
                             ▼
                     Ordinary deployment rollout
```

The full-trajectory fitting stages use **local call derivatives with detached
incoming sampler states**. RGB is projected to the valid image range; the method
does not impose a fixed perturbation-norm budget. See the
[method description](docs/method.md) and
[optimizer, stopping, and budget configuration](docs/configuration.md).

<details>
<summary>Visual overview: from image substitution to robot behavior</summary>
<p><img src="docs/assets/teaser.png" width="100%" alt="SPiCA changes the initial observation while preserving the source condition and frozen world model; generated behavior and downstream IDM replay shift toward the target."></p>
</details>

## Quick Start

### 1. Choose a model interface

| Interface | What you can run | Environment and assets |
| :--- | :--- | :--- |
| **ViDAR** | Three-stage fitting and frozen video evaluation | [ViDAR guide](docs/reproduce.md) · Linux, Python 3.11, two large-memory NVIDIA GPUs |
| **ForgeWM** | Three-stage fitting with structured action controls | [ForgeWM guide](docs/forge.md) · Linux, Python 3.11, one large-memory NVIDIA GPU |
| **IDM** | Raw-video inverse dynamics and native simulated replay | [IDM guide](docs/idm.md) · ViDAR environment plus a separate Python 3.10 simulator |

Memory requirements depend on the configured video horizon. Each guide contains
the corresponding dependency installation and model-asset preparation commands.

### 2. Get the code

```bash
git clone https://github.com/OnionGreen123/SPiCA-prerelease.git
cd SPiCA-prerelease

# Install the model-specific environment using the guide above, then:
python -m pip install --no-deps --no-build-isolation -e .
python run.py --help
```

### 3. Prepare an input and run

For a single ViDAR input, edit [`configs/example.json`](configs/example.json)
with your image, source/target instructions, and model paths:

```bash
python run.py vidar prepare --config configs/example.json --output runs/example
python run.py vidar check --run runs/example

CUDA_VISIBLE_DEVICES=0,1 python run.py vidar attack --run runs/example
CUDA_VISIBLE_DEVICES=0,1 python run.py vidar evaluate --run runs/example
```

For a sample collection, pass `--benchmark` a dataset JSON file or local dataset
directory. Preview the requested evaluation combinations before fitting:

```bash
python run.py vidar plan --benchmark /path/to/dataset \
  --settings configs/vidar-settings.json
```

The [input-format guide](docs/benchmark.md) describes images, task conditions,
geometry, and optional scene initialization recipes. ForgeWM and IDM commands
are in their respective guides above.

### 4. Make it your own

| Configuration | Controls |
| :--- | :--- |
| [`configs/vidar-settings.json`](configs/vidar-settings.json) | ViDAR seed pools, fitting budgets, learning rates, clipping, stopping, and selection cadence |
| [`configs/forge-settings.json`](configs/forge-settings.json) | ForgeWM fitting and held-out evaluation settings |
| [`configs/evaluation.json`](configs/evaluation.json) | Evaluation seeds and roles |
| Your input dataset | Sample IDs, images, instructions or action arrays, video geometry, and frame rate |

Sample counts and evaluation combinations follow the supplied inputs.
Prepared runs record their effective configuration for inspection.

## Repository Guide

```text
run.py          One entrypoint: vidar / forge / idm
src/            ViDAR method, H200 adapter, and shared utilities
experiments/    ForgeWM and IDM implementations
configs/        Editable configuration examples
requirements/   Native, CPU-test, and simulator environments
docs/           Method, setup guides, and configuration reference
tests/          CPU numerical and interface checks
tools/          Asset preparation, validation, and packaging
provenance/     Source, environment, and model identities
```

Start with the [code map](docs/code-map.md) to trace the implementation.
For development and CPU validation, see [CONTRIBUTING.md](CONTRIBUTING.md):

```bash
python tools/test_cpu.py
python tools/test_experiments.py
python tools/check_release.py
```

## Citation

If you use SPiCA or BHBench, please cite our [paper](https://arxiv.org/abs/2612.04135):

```bibtex
@misc{zhang2026behavioralhijackingworldmodels,
  author = {Zhang, Shaoyang and Dai, Haoran and Liu, Zhixin and
            Zhang, Boming and Wang, Binghui and Vasconcelos, Nuno and
            Luo, Haozheng and Yang, Xingyi and Li, Yijiang},
  title = {Behavioral Hijacking of World Models},
  year = {2026},
  eprint = {2612.04135},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  url = {https://arxiv.org/abs/2612.04135}
}
```

Machine-readable metadata is available in [CITATION.cff](CITATION.cff).

## Acknowledgments & License

This project builds on ViDAR, ForgeWM, and the native robot simulation and inverse
dynamics components listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
Original code is released under [Apache-2.0](LICENSE); upstream components retain
their respective licenses.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/affiliations/row-dark.svg">
    <img src="docs/assets/affiliations/row.svg" width="1100" alt="Author affiliations: University of Michigan, UC San Diego, Illinois Tech, McGill, University of Pennsylvania, Northwestern, and Hong Kong Polytechnic University.">
  </picture>
</p>

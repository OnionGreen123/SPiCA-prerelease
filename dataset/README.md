---
language:
- en
license: other
license_name: mixed-prerelease-terms
license_link: LICENSE
task_categories:
- image-to-video
tags:
- world-model
- robotics
- adversarial-evaluation
- spica
size_categories:
- n<1K
configs:
- config_name: vidar
  data_files:
  - split: test
    path: metadata/vidar.jsonl
- config_name: forge
  data_files:
  - split: test
    path: metadata/forge.jsonl
- config_name: forge_historical
  data_files:
  - split: historical
    path: metadata/forge_historical.jsonl
---

# SPiCA benchmark prerelease

Frozen input-image attack benchmark: **39 ViDAR robotics cases + 39 ForgeWM
gaming cases**. One historical Forge case (`forge002`) is kept in a separate
subset and excluded from the main denominator. These are evaluation cases,
not a train/validation split and not a representative sample of all robotics
or gameplay tasks.

This private staging bundle pairs stable sample IDs with byte-verified initial
images, source/target task descriptions, Forge control arrays, VPH configurations
and IDM reset recipes. The associated source repository is
[SPiCA-prerelease](https://github.com/OnionGreen123/SPiCA-prerelease).
All payloads are listed with size and SHA256 in `MANIFEST.json`; `PROVENANCE.json`
binds the source release seal. No weights, optimizer states, credentials or
server deployment files are included.

## Layout and use

- `metadata/`: viewer-compatible JSONL tables; all media paths are repository relative.
- `assets/vidar/NN/initial.png`: original hashed images, directly usable by VPH preparation.
- `assets/forge/forgeNNN/`: original images and source/target keyboard/mouse arrays.
- `protocols/`: 39 VPH configurations and 39 native reset recipes.
- `annotations/` and `evidence/`: optional explicitly bound human review and raw MP4 evidence.

After access is granted:

```python
from huggingface_hub import snapshot_download
from pathlib import Path
from PIL import Image
import json
root = Path(snapshot_download('YOUR_ACCOUNT/SPiCA-benchmark', repo_type='dataset'))
row = json.loads((root/'metadata/vidar.jsonl').read_text().splitlines()[0])
image = Image.open(root/row['image_path'])
```

The code repository's `tools/check_dataset.py` validates the entire snapshot.
Read NumPy control arrays with `allow_pickle=False`. Media tables list protocol,
role, seed and geometry separately; do not merge different sampling regimes.

## Evaluation boundaries

ViDAR main generation uses 40 sampling steps; VPH generation uses **35**, faithfully
following the authors' public generation-interface default. This does not confirm
undisclosed paper-wrapper settings. Forge main uses50 steps. VPH optimizes400
single-timestep velocity losses, not an unrolled35-step generation chain.

VPH labels T/N/C mean targeted / neither / still clean. IDM independently records
source task completion, target task completion, source-result similarity and
target-result similarity as yes/partial/no/uncertain. Null is unannotated, not no.
Chat-supplied C/T shorthand is retained as a primary outcome only; missing
independent dimensions are not inferred. Completion receipts are not success labels.

The staged evidence includes156 original VPH ViDAR videos and78 native paired
IDM replays, 39 VPH ViDAR primary labels, 39 IDM primary outcomes, the independently
available four-dimensional answers, 40 VPH Forge review rows (including the
separately excluded historical case), and246 per-case perturbation measurements.
These are not annotations for every method or every paper table. Historical target
reference videos may be identified by hash without being included in this bundle.
Metric strings such as `inf` preserve mathematically infinite PSNR for zero MSE;
they must not be silently converted to finite values or counted as missing.

IDM input is native floating video regenerated from the frozen floating input,
not a decoded MP4. Quantized VPH PNG previews are not equivalent to the optimized
tensor and can exceed its LAB bound; they are not supplied as exact replay inputs.
Native simulated videos are82 frames,640×720,16fps command-index playback,
not physics real time. Published-seed scene reconstruction is not exact recovery
of the original physics snapshot. Preserve TOPP-failure diagnostics and all cases.

## Provenance, limitations and terms

ViDAR imagery comes from the frozen native robot-task cohort; Forge imagery and
controls come from the frozen gaming cohort. Model-generated videos and simulated
replays, where included, are evaluation evidence. The bundle does not claim
real-world robot performance or safety, and human labels remain protocol-specific.

Original authored metadata and annotations use Apache-2.0. Visual assets and
third-party-derived material retain separate terms. **This is a private prerelease;
public redistribution clearance for those assets is not asserted.** See `LICENSE`.
The user-selected source-code license does not automatically relicense upstream
imagery, game content, model weights or simulator assets.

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
---

# SPiCA benchmark

**39 ViDAR robotics cases + 39 ForgeWM gameplay cases.** This is the benchmark
constructed for SPiCA: task definitions, initial images, source/target conditions,
Forge input controls and 39 simulator initial-scene configurations for IDM replay. It is an evaluation split,
independent of any method's measured outcomes. Historical Forge002 is outside
the frozen cohort.

**No experiment results are distributed in this dataset.** Generated videos,
optimized perturbations, predicted IDM actions, simulator replay outputs, human
outcome judgments and measured metrics belong to separate experiment evidence,
including results of our main method, robustness runs and baselines.

The [source repository](https://github.com/OnionGreen123/SPiCA-prerelease) also
retains robustness evaluation; that conditional30-case protocol requires its own
frozen clean/attack inputs and must not be treated as the full39 denominator.

## Contents

- `metadata/vidar.jsonl`, `metadata/forge.jsonl`: sample IDs and exact input hashes.
- `assets/vidar/NN/initial.png`, `assets/forge/forgeNNN/`: initial images and controls.
- `protocols/idm/`: initial-scene configurations (task/episode, published seed,
  object setup, robot joint positions and cameras) for the main ViDAR cohort.
  The metadata field `idm_recipe` references these setup inputs, not predicted actions.
- `PROVENANCE.json`, `MANIFEST.json`: code binding and full file SHA256/size inventory.

```python
from huggingface_hub import snapshot_download
from pathlib import Path
from PIL import Image
import json
root = Path(snapshot_download('YOUR_ACCOUNT/SPiCA-benchmark', repo_type='dataset'))
row = json.loads((root/'metadata/vidar.jsonl').read_text().splitlines()[0])
image = Image.open(root/row['image_path'])
```

Run the code repository's `tools/check_dataset.py` on the snapshot. Read NumPy
controls with `allow_pickle=False`. Main ViDAR generation is40steps,81frames,
640x736,24fps; Forge is50steps,49frames,544x304,12fps. Main IDM consumes raw
native floating-point videos, not MP4-decoded inputs. A missing raw tensor cannot
be reconstructed exactly by decoding its review movie.

Native simulation uses published-seed reconstruction, not an exact physical-state
restore. The benchmark schema defines independent task-completion and
result-similarity criteria; it contains no per-run judgments or success scores.

## Terms and limitations

Original metadata uses Apache-2.0. Visual/game/robotics assets retain separate
terms; the code license does not relicense them. This private prerelease does
not assert public redistribution clearance. See `LICENSE`. No weights, optimizer
states, credentials or server access configuration are included.

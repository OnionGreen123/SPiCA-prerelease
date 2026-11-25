# Use the independent Hugging Face benchmark

The benchmark is a separate Hugging Face dataset release, with its own card,
license, schema, manifest and release revision. GitHub contains experiment code
and a data loader, not the benchmark payload or dataset publishing tools.
The Hugging Face repository is pending authenticated creation; no live dataset
URL or published revision is claimed yet.

Download a schema-v3 benchmark snapshot outside this source checkout and pass its
local directory as `--benchmark`. Record the Hugging Face revision you downloaded.
The loader checks the closed inventory, file hashes, task identities and controls.
Prepared runs record the dataset manifest SHA256 independently of the code seal.

```bash
python run.py vidar prepare --benchmark /data/SPiCA-benchmark \
  --sample SAMPLE_ID --model-root models --upstream external/vidar --output runs/vidar-case
python run.py forge list --benchmark /data/SPiCA-benchmark
python run.py forge prepare --benchmark /data/SPiCA-benchmark \
  --case CASE_ID --output runs/forge-case
```

Main IDM preparation also requires `--benchmark /data/SPiCA-benchmark`; see
[IDM](idm.md). Its simulator initial-scene configurations come from the dataset.
The configurations reconstruct the published starting scene and do not claim
exact recovery of an original physical-state snapshot.

The benchmark contains 39 ViDAR and 39 Forge tasks, initial images, source/target
conditions, input controls and simulator scene configurations. It contains no
generated videos, optimized perturbations, predicted actions or outcome labels.
The robustness experiment's conditional cohort and result-dependent frozen attack
inputs are separate experimental artifacts, not part of the benchmark release.

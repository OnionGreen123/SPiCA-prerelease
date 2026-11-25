# SPiCA benchmark dataset

The dataset is the benchmark we constructed: 39 ViDAR tasks and 39 Forge tasks,
with initial images, source/target conditions, Forge input control arrays and
simulator initial-scene configurations for IDM replay. It defines what to evaluate, independently of our
method's outcomes. See [the card](../dataset/README.md).

Experiment results are not part of this dataset: generated clean/target/attack
videos, optimized perturbations, predicted IDM actions, simulator replay outputs,
human outcome judgments, metrics and optimizer state are all excluded. This
applies to main experiments, robustness and baselines alike. Results remain in
the separate experiment evidence store. Historical Forge002 is outside the
frozen benchmark cohort.

```bash
python tools/prepare_dataset.py --output /data/spica-main \
  --vidar-images /inputs/vidar --forge-images /inputs/forge
python tools/check_dataset.py /data/spica-main
hf auth login
python tools/publish_dataset.py /data/spica-main --receipt /data/upload-receipt.json
```

Images use `sample_id/initial.png` or `NN/initial.png` for ViDAR and
`forgeNNN/original.png` for Forge. There are no result-media or outcome-annotation
import options. The checker accepts only the benchmark documents, two task
tables, initial images, source/target input control arrays and simulator scene configurations.
It rejects extra result files even if they have been added to the manifest.
Task descriptions and evaluation criteria are benchmark definitions; per-run
success labels and measured scores are experiment results.

The JSON files in `protocols/idm/` specify the task/episode, published scene seed,
object setup, initial robot joints and camera parameters used to reconstruct the
starting scene before executing IDM-predicted actions. The legacy metadata key
`idm_recipe` points to these files. They are benchmark setup inputs, not IDM
weights, predicted actions or replay results. Seed reconstruction does not claim
exact restoration of the original physical-state snapshot.

The publisher creates a private `ACCOUNT/SPiCA-benchmark`, uploads only sealed
files and checks remote identities. Local HF authentication is required; never
put tokens in code or chat. Public visual-asset redistribution clearance remains
separate from the original code's Apache-2.0 license.

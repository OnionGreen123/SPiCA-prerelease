# VPH inverse dynamics and native replay

[`experiments/idm`](../experiments/idm) contains our actual frozen-video-to-MIDM
worker, native recording adapter, 39 reset recipes, reviewed RoboTwin runtime
subset and portable global queue. It evaluates every frozen VPH case at
update400/seed1234. It does not apply the main experiment's eligibility filter.

The released MIDM implementation is supplied by the authorized ViDAR checkout;
the checkpoint is `Xiang-cd/vidar@786fd84dbed4c9842420be7757fd02348c2ff042/idm.pt`,
SHA256 `7653187f74d1f2f80f75c1d5eb60775efd2ca7f4fdb87f8953853158b9005c53`.
The loader checks bytes before loading and scopes the required NumPy scalar
aliases to `weights_only=True`; it does not fall back to unrestricted pickle.

## Scientific execution

- Regenerate clean_source/vph_final from their frozen floating-point inputs with
  native 35-step generation, 640×736, 81 frames. Feed floating video directly to
  FP32 MIDM, Resize518, ImageNet normalization, batch4. No MP4 decoding and no
  persisted video tensors enter this path.
- Decode 81×14 actions and execute unchanged native MPLib TOPP, grippers and
  250Hz CPU physics. Preserve TOPP failures as evidence. Source-task predicates
  are diagnostics; they do not terminate a trajectory early.
- Reconstruct the scene from the published seed. This is **not** exact restoration
  of an original physics snapshot. Compare both roles' reset state numerically
  at tolerance 1e-5 and retain source-initial comparisons.
- Render 82 frames at 640×720 and encode at 16 fps. This is command-index playback,
  not physics real time. The renderer uses the selected physical GPU, 32 samples,
  path depth8 and OIDN; PCI identity is verified.

## Prepare once, qualify each physical GPU

First bind a [VPH workspace](vph.md). Use a separate Python3.10 simulator
environment; install CPU torch2.8.0 and torchvision0.23.0, then
[`requirements/idm-simulator.txt`](../requirements/idm-simulator.txt).
Install no CUDA torch in that simulator environment. Graphics-driver compatibility
still requires a real rendering qualification.

Supply the complete native assets tree matching
[`runtime-manifest.json`](../experiments/idm/runtime-manifest.json). Native code
comes from the registered `thu-ml/vidar-robotwin` runtime, with its MIT license;
meshes, textures, robot assets and weights are external and keep their own terms.

```bash
python experiments/idm/prepare.py --workspace /work/spica-vph \
  --assets /data/robotwin/assets --midm-checkpoint /models/idm.pt \
  --sim-python /envs/simulator/bin/python
/envs/simulator/bin/python experiments/idm/preflight_sim.py --workspace /work/spica-vph
python experiments/idm/run_pool.py --workspace /work/spica-vph \
  --gpu GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx --qualify-case 01
```

Only use a case whose VPH writer has exited. Different GPUs need distinct
qualification cases because completed/claimed cases are never duplicated. Review
both raw `idm/01/execution/{clean_source,vph_final}/rollout.mp4` files, the contact
sheet, paired-reset and source-initial comparisons, and completion receipts.
Confirm real rendering, all three views, full81 commands/82 frames and actual
GPU binding. A nonempty image or CPU import check is insufficient.

After actual visual review, record a concrete note and start the finite pool:

```bash
python experiments/idm/accept_qualification.py --workspace /work/spica-vph \
  --gpu GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx --case 01 \
  --review-note 'Describe the actual two-role rendering, reset and frame-count checks here.'
python experiments/idm/run_pool.py --workspace /work/spica-vph \
  --gpu GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx
```

Each qualified idle GPU claims the next ready case from the single frozen order
with atomic directory creation. There is no fixed per-card case partition.
GPU-lock descriptors are inherited by child processes. A completed writer must
have exited; orphan claims and partial outputs are preserved and never retried
automatically. Workers check `STOP` and have a six-hour finite deadline.

`COMPLETE` proves artifact closure, not task success. Independently annotate
source task completion, target task completion, source-result similarity and
target-result similarity with yes/partial/no/uncertain. Do not infer those four
answers from T/N/C shorthand or overwrite another experiment's labels.

CPU tests cover atomic claim races, immutable recipes, source-controller identity
and scoped checkpoint loading. Historical native GPU evidence is separate from
new-wrapper qualification; this extraction does not claim a fresh 39-case rerun.

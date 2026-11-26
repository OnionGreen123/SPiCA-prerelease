# Main ViDAR IDM and native replay

Evaluate the SPiCA feature-selected image and clean/source and clean/target
controls using **raw float videos** from `attack-evaluation`.

## Prepare

Generate the requested seed/role raw videos with `vidar evaluate` first. Other
heldout evaluations need not be complete. Supply the
released `idm.pt` (SHA7653187f74d1f2f80f75c1d5eb60775efd2ca7f4fdb87f8953853158b9005c53),
authorized `server/idm.py`, and the native RoboTwin assets matching
`experiments/idm/runtime-manifest.json`. Exact source/model identities are in
`experiments/idm/protocol.json`. Runtime code is included; meshes/textures are external.

Use the ViDAR Python3.11 environment for MIDM. Create a **separate Python3.10**
environment with CPU torch2.8.0 and `requirements/idm-simulator.txt` for SAPIEN.

```bash
sudo apt-get update
sudo apt-get install -y libgl1 libglib2.0-0 libgomp1 libvulkan1 build-essential
python3.10 -m venv /envs/sim
/envs/sim/bin/python -m pip install --upgrade pip
/envs/sim/bin/python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
/envs/sim/bin/python -m pip install -r requirements/idm-simulator.txt
/envs/sim/bin/python -m pip check
/envs/sim/bin/python tools/test_idm_imports.py
```

The import check loads every bundled task family from a standalone runtime copy.

```bash
python run.py idm prepare --run runs/vidar-case --output runs/idm-case --benchmark /data/SPiCA-benchmark \
  --assets /data/robotwin/assets --midm-checkpoint /models/idm.pt \
  --idm-model external/vidar/server/idm.py --sim-python /envs/sim/bin/python
/envs/sim/bin/python run.py idm preflight --workspace runs/idm-case
python run.py idm run --workspace runs/idm-case --stage midm --gpu-uuid GPU-REPLACE
python run.py idm run --workspace runs/idm-case --stage simulate --gpu-uuid GPU-REPLACE
```

Each stage uses a shared physical-GPU lock and rejects occupied GPUs, changed
inputs and existing attempts. Different completed cases may run on separate GPUs.
Scene initialization files are loaded from `--benchmark`, or supplied directly
with `--recipe /data/my-scene.json`. The default timeout is
1800 seconds per stage; adjust it with `--timeout-seconds`. Inspect the first
rendered replay and reset comparisons before batching additional cases.

## Select inputs

Preparation accepts `--seed SEED --roles clean_source feature_best --batch-size 4
--replay-fps 16`. Omit seed to use the run's evaluation primary seed; omit roles
to use the run's configured roles. Any supplied sample can be evaluated; no
success-based eligibility gate is applied. Each sample uses a separate workspace.

A scene recipe supplies the native task `family`, `episode`,
`published_scene_seed`, `pair.case_id` (the sample ID), `pair.pair_id`,
`reference_png_sha256`, `source_qpos`, `source_cameras` and `snapshot_fields`.
Wrap one scene in `{"cases": [...]}`. `reference_png` is bound to the run's clean
image during preparation. These fields reconstruct a scene and document the
comparison to its source; they are not an exact saved simulator snapshot.

## Model and simulator adapter

- Seed, video geometry and horizon are inherited from the requested run.
- Released Mask/ResNet MIDM, FP32, Resize518, ImageNet normalization, batches4.
- T×14 finite actions for T video frames; native MPLib TOPP, gripper and250Hz CPU physics.
- T+1 rendered frames; the Aloha adapter uses its native640x720 three-view layout.
  Playback fps is configurable (default16), independent of physics time.
- Published scene-seed reconstruction, **not exact recovery of a physics snapshot**.
  All roles must reset numerically within1e-5. Source predicates remain diagnostic
  and do not end replay early. TOPP failures and partial trajectories remain evidence.

Outputs are under `runs/idm-case/idm/SAMPLE/{midm,execution}`. Review the independent
dimensions source-task completion, target-task completion, source-result similarity
and target-result similarity.

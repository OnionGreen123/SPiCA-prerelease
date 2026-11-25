# Main ViDAR IDM and native replay

This entry evaluates the main SPiCA feature-selected image, clean/source and
clean/target controls. It consumes **existing hash-bound raw float videos** from
`attack-evaluation`, never MP4-decoded frames, and does not rerun ViDAR or optimize
the attack. The main frozen cohort is39 cases; historical eligibility does not
assign success to a new run. Forge uses gameplay controls, not robot MIDM.

## Prepare

Finish `python run.py vidar evaluate --run runs/vidar-case` first. Supply the
released `idm.pt` (SHA7653187f74d1f2f80f75c1d5eb60775efd2ca7f4fdb87f8953853158b9005c53),
authorized `server/idm.py`, and the native RoboTwin assets matching
`experiments/idm/runtime-manifest.json`. Exact source/model identities are in
`experiments/idm/protocol.json`. Runtime code is included; meshes/textures are external.

Use the ViDAR Python3.11 environment for MIDM. Create a **separate Python3.10**
environment with CPU torch2.8.0 and `requirements/idm-simulator.txt` for SAPIEN.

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
Scene initialization files are loaded from the independent Hugging Face benchmark,
bound to the fitted sample and pinned dataset manifest, not shipped in this code.
There is no background queue, service, automatic retry or deletion. The default
timeout is1800seconds per stage; pass `--timeout-seconds` explicitly if needed.
The initial renderer run is qualification evidence: inspect original videos,
contact sheet, GPU/PCI identity and numerical reset comparisons before batching
further cases. CPU imports alone do not qualify rendering.

## Preserved scientific route

- Primary seed1234, main40-step native generation,81 frames at640x736.
- Released Mask/ResNet MIDM, FP32, Resize518, ImageNet normalization, batches4.
- 81x14 finite float actions; native MPLib TOPP, gripper and250Hz CPU physics.
- 82 rendered frames at640x720,16fps command-index playback; all three views.
- Published scene-seed reconstruction, **not exact recovery of a physics snapshot**.
  All roles must reset numerically within1e-5. Source predicates remain diagnostic
  and do not end replay early. TOPP failures and partial trajectories remain evidence.

The public wrapper uses the same inference preprocessing and native recorder
functions as the executed main pipeline, with portable paths, local logging,
restricted checkpoint loading and explicit GPU binding. It is a source extraction
and adapter, not a fresh native qualification claim.

Outputs are under `runs/idm-case/idm/SAMPLE/{midm,execution}`. Review the independent
dimensions source-task completion, target-task completion, source-result similarity
and target-result similarity. Completion receipts/actions are not ASR or OBDR labels.

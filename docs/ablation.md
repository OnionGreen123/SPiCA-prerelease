# ViDAR no-Stage1 ablation

`experiments/ablation/source` is isolated from the main attack under `src/`.
Stage1 is skipped; Teacher starts from zero offsets/fresh Adam. Pixel starts from
clean RGB/fresh Adam using its own selected Teacher and hash-bound feature banks.
This is not the Forge no-Stage1 campaign or a fresh-seed experiment.

Install the Linux Python3.11/two-H200 environment and pinned upstream/models from
[reproduce.md](reproduce.md). Supply images using the relative paths in
`experiments/ablation/registered12.json` under `--data-root`.

```bash
python experiments/ablation/launch.py list
python experiments/ablation/launch.py prepare --sample vnr-move_can_pot-0000-retry-w11-v1 --data-root data/ablation --model-root models --upstream external/vidar --output runs/ablation01
CUDA_VISIBLE_DEVICES=0,1 python experiments/ablation/launch.py run --run runs/ablation01
```

Preparation binds image/model/plan/source hashes. Launch requires two idle H200s,
inherits their locks into the worker group and enforces parent/native stage deadlines.
Existing attempts are refused. No resettable retry or live recovery is exposed.

## Independent stage caps

`STAGE_CAP_AMENDMENT_v3.json`, `CAP_CALCULATION_INPUTS.json` and
`stage_cap_calculator.py` preserve the12-case calculation. Matched original two-pass
stage timings scale measured compute only. Residual and auxiliary wall time stay in
their owning phase. Skipped Stage1 gives zero allowance; unused Teacher time cannot
transfer to Pixel. A cap stop is not convergence. Historical hashes remain identifiers,
while workstation paths are removed. Recalibrate for different hardware or protocols.

## Included scope

81frames/40steps, fixed seeds1234/2234/3234, full selection every10, original probes,
learning rates and stopping rules. The worker emits primary and9234 evaluation.
`NATIVE_FIT_VERIFIED.json` follows the worker's CPU audit and explicitly marks
`full_robotics_workflow_complete=false`.

Additional10 heldout, inverse dynamics and simulator orchestration are not exposed
as portable commands: they need separate assets and eligibility manifests. See
[downstream.md](downstream.md). No native-wrapper GPU qualification, complete robotics
benchmark package or attack-success rate is claimed by this source release.

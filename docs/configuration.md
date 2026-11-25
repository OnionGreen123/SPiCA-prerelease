# Optimizers, stopping, candidate selection and budgets

This table describes the **included execution paths**, not all historical
experiments. Native execution requires the corresponding guide and pinned assets.
Widths precede heights below; geometry in Python tensors uses height first.

## Included optimization protocols

All Adam rows below use betas `(0.9, 0.999)`, epsilon `1e-8`, zero weight decay,
fresh optimizer state at stage boundaries, and global gradient L2 clipping at 10.
Training samples one seed with replacement from `[1234,2234,3234]`; selection
averages the fixed three-seed pool and keeps the earliest strict minimum.

| Protocol / stage | Initial LR | Stop and allocation | Selection / persistence |
|---|---:|---|---|
| ViDAR response initialization | 0.01 | Exactly 300 updates; zero offsets; 5 frames, 1 denoising step | Score at 0/every 10; rolling state each update; retained states 0/every 60 |
| ViDAR teacher | 0.003 | Loss <0.05 or first-plateau termination; window 30 updates, 2 quiet windows, relative tolerance 0.1, absolute 0.001; no fixed update/wall cap | Score 0/every 10; rolling state each update; retained states every 12/termination and best-drop >0.01; candidate video every 30 |
| ViDAR RGB inversion | 0.001 | Loss <0.3 or first-plateau termination; window 30, 2 quiet windows, relative **1.0**, absolute 0.01; no fixed update/wall cap | Same teacher cadence; initialize exact clean RGB and project only to `[0,1]` |
| Forge response initialization | 0.01 | Exactly 300 updates; zero offsets; 5 frames, 1 step | Score 0/every 10; rolling state each update; retained states 0/every 60 |
| Forge teacher | 0.003 | Loss <0.05 or first plateau; window 30, 2 quiet windows, relative 0.1, absolute 0.001 | Score 0/every 10; rolling state each update; retained states every 12/termination/best-drop >0.01; video every 30 |
| Forge RGB inversion | 0.001 | Loss <0.3 or first plateau; window **100**, **3** quiet windows, relative **0.01**, absolute 0.01; safety ceiling 5000 updates | Same teacher cadence; clean RGB initialization, valid-range projection only |

For adaptive stages, plateau detection is not an immediate unverified stop.
The controller tests signed LR and 3×LR displacements along the normalized
selection gradient. Accepted better probes reset Adam state; otherwise it ends
at the first checked plateau. See [method.md](method.md) for derivative truncation
and [the controller](../src/vidar_attack/conservative_fit.py) for the full policy.
The legacy learning-rate-factor list does not make this a conventional LR-decay
schedule. Forge's tolerance correction is explicit and is **not** backported to
the historical ViDAR protocol.

Authoritative machine-readable/source definitions:

- ViDAR: [mass_registration.py](../src/vidar_attack/mass_registration.py),
  [noise_pool.py](../src/vidar_attack/noise_pool.py).
- Forge: [PLAN.json](../experiments/forge/package/code/PLAN.json).
## Generation and forward-only protocols

| Protocol | Width × height | Frames / fps | Sampling | Optimization during evaluation |
|---|---|---|---|---|
| ViDAR main full rollout | 640×736 | 81 / 24 | 40-step native UniPC, CFG 5, shift 5 | None for frozen evaluation |
| Forge main full rollout | 544×304 | 49 / 12 | 50-step native UniPC, shift 5 | None for frozen primary evaluation |
| P3/P4/P1.5 | 640×736 | 81 / 24 | 40-step native UniPC, CFG 5, shift 5, seed 1234 | None: 27 paired conditions/case × conditional cohort30 = 810 forwards |

P3/P4/P1.5 reuse frozen input images. They have no optimizer, LR, clipping or
optimization budget. P1.5 interpolates floating-point RGB and does not quantize
the intermediate input to PNG. The source-success30 denominator is conditional,
not the full39. See [robustness.md](robustness.md).

## IDM / native replay

Forward-only, with no optimizer, learning rate, gradient clipping or training
budget. The main path uses existing raw native float videos at seed1234 for
clean/source, clean/target and the frozen feature-selected RGB/source. Released
MIDM runs FP32, Resize518, ImageNet normalization, batch4, yielding81x14 actions.
Native replay executes all81 commands, preserving TOPP/gripper/250Hz CPU physics.
Its82-frame640x720 review video is16fps command-index playback, not physics real time.
The default1800-second launcher timeout is an operational bound, not an optimization budget.

# Optimizers, stopping, candidate selection and budgets

The values below are the **editable default examples** for the implemented method.
They do not prescribe a dataset size, successful cohort or number of runs.
Widths precede heights below; geometry in Python tensors uses height first.

## Included optimization protocols

All Adam rows below use betas `(0.9, 0.999)`, epsilon `1e-8`, zero weight decay,
fresh optimizer state at stage boundaries, and global gradient L2 clipping at 10.
By default, training draws from `[1234,2234,3234]`; selection averages that pool
and keeps the earliest strict minimum. Both seed lists are configurable.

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
When `first_plateau_stop` is false, the controller can advance through
its LR factors (1, 0.3, 0.09) after unsuccessful neighborhood probes. Forge's tolerance correction is explicit and is **not** backported to
the historical ViDAR protocol.

Authoritative machine-readable/source definitions:

- ViDAR: [mass_registration.py](../src/vidar_attack/mass_registration.py),
  [noise_pool.py](../src/vidar_attack/noise_pool.py).
- Forge: [PLAN.json](../experiments/forge/package/code/PLAN.json).
## Default generation settings

| Protocol | Width × height | Frames / fps | Sampling | Optimization during evaluation |
|---|---|---|---|---|
| ViDAR main full rollout | 640×736 | 81 / 24 | 40-step native UniPC, CFG 5, shift 5 | None for frozen evaluation |
| Forge main full rollout | 544×304 | 49 / 12 | 50-step native UniPC, shift 5 | None for frozen primary evaluation |

## Override fields and combination counts

- ViDAR: [vidar-settings.json](../configs/vidar-settings.json) exposes initializer
  budget, optimizer LR/betas/epsilon/clipping, seed pools, thresholds, plateau
  windows, sampling steps, validation/candidate/video cadence. Pass it through
  `vidar prepare --settings`, or put its objects in a single-input config.
- [evaluation.json](../configs/evaluation.json) supplies default primary/heldout
  seeds, roles, steps, guidance, shift and fps. Override these under `evaluation`
  in your settings file. The default has exactly **ten heldout seeds**, excluding
  diagnostic 9234. Requested runs are `N × (1 + H) × R`, where N is selected
  samples, H heldout seeds and R roles. No fixed 30/39-sample denominator is used.
- Forge: [forge-settings.json](../configs/forge-settings.json) exposes the same
  stage settings plus optional teacher/pixel safety caps. Set
  `additional_heldout_seeds` and `additional_heldout_roles` for `H × R` final
  rollouts per sample. Primary source/target/stage/teacher/pixel diagnostics are
  intrinsic stage outputs. Full video geometry/fps default to the dataset row.
- IDM: select `--seed`, `--roles`, `--batch-size`, `--replay-fps` and
  `--timeout-seconds`. It evaluates requested roles from the supplied run; it
  does not require all other heldout videos or a historical successful cohort.

Example ViDAR settings with two fitting seeds and four evaluation combinations
per sample:

```json
{
  "policy": {
    "seed": 17,
    "noise_pool": {
      "primary_media_seed": 17,
      "training_seeds": [17, 29], "selection_seeds": [17, 29],
      "heldout_seeds": []
    },
    "stage1": {"updates": 120, "checkpoint_interval": 20},
    "native_settings": {"sampling_steps": 20},
    "teacher_optimizer": {"lr": 0.002},
    "pixel_optimizer": {"lr": 0.0005}
  },
  "evaluation": {
    "primary_seed": 17, "heldout_seeds": [99],
    "roles": ["clean_source", "feature_best"], "steps": 20, "fps": 12
  }
}
```

Selection is always over the configured fixed pool; heldout seeds cannot overlap
fitting/selection seeds. Initialization scores update 0, each validation interval
and its final budget update. Teacher/RGB stopping windows must be positive
multiples of the validation interval. Each stage starts with fresh Adam state.
The response objective remains a single denoising call; ViDAR's current backend
uses two sequence-parallel ranks. Model dimensions and the `[0,1]` RGB projection
are method/model constraints, rather than cohort settings.

## IDM / native replay

Forward-only: no optimizer or training budget. For T input video frames, released
MIDM produces `T × 14` commands and native replay writes `T+1` frames. Batch size,
seed, selected roles and playback fps come from the prepared binding. The Aloha
adapter retains its 14-dimensional actions, Resize518/ImageNet preprocessing,
three-view camera layout, TOPP/gripper control and 250Hz CPU physics. Replay fps
controls command-index playback, not physics speed. The default 1800-second
launcher timeout is an operational limit.

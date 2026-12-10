# Code map

`run.py` routes ViDAR, Forge and IDM commands.

| Responsibility | Location |
|---|---|
| Main ViDAR prepare / fit / evaluate | `src/vidar_release/cli.py`, `evaluate.py` |
| Native sampler and decoder | `src/vidar_release/native.py`, `checkpoint_vae.py` |
| Response initialization and training worker | `src/scripts/` |
| Teacher/RGB objectives, optimization and stopping | `src/vidar_attack/` |
| Production single-pass H200 gradient routing | `src/h200_runtime/` |
| Main Forge finite-pool fitting and model pins | `experiments/forge/` |
| Main MIDM and native replay | `experiments/idm/` |
| Benchmark loader | `src/vidar_release/benchmark.py` |
| Upstream revisions and model checksums | [ViDAR source](../provenance/upstream.json), [ViDAR weights](../provenance/models.json), [ForgeWM weights](../experiments/forge/weights.json) |

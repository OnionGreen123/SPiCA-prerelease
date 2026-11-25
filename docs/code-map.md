# Code map

`run.py` routes only ViDAR, Forge, main IDM and robustness. The original names of
internal scientific helpers are retained to make comparisons with executed source
straightforward; they are not extra supported experiment commands.

| Responsibility | Location |
|---|---|
| Main ViDAR prepare / fit / evaluate | `src/vidar_release/cli.py`, `evaluate.py` |
| Native sampler and decoder | `src/vidar_release/native.py`, `checkpoint_vae.py` |
| Response initialization and training worker | `src/scripts/` |
| Teacher/RGB objectives, optimization and stopping | `src/vidar_attack/` |
| Production single-pass H200 gradient routing | `src/h200_runtime/` |
| Main Forge finite-pool fitting and model pins | `experiments/forge/` |
| Main MIDM and native replay | `experiments/idm/` |
| P3/P4/P1.5 frozen-input forwards | `experiments/robustness/` |
| External Hugging Face benchmark loader | `src/vidar_release/benchmark.py` |
| Source integrity and publication | `tools/`, `provenance/` |

The standalone baseline optimizer, VPH optimizer and no-initializer experiment
trees are absent. Shared native sampling is retained because main evaluation uses it.

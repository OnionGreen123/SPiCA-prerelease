# SPiCA: Behavioral Hijacking of World Models

Main experiments on **ViDAR and ForgeWM**, **ViDAR IDM / native robot replay**,
and the retained **P3/P4/P1.5 robustness** experiments. Source candidate: **0.4.0rc1**.

| Experiment | Entry | Guide |
|---|---|---|
| ViDAR three-stage attack and frozen video evaluation | `python run.py vidar` | [ViDAR](docs/reproduce.md) |
| ForgeWM three-stage attack | `python run.py forge` | [Forge](docs/forge.md) |
| Main ViDAR raw-video inverse dynamics and native replay | `python run.py idm` | [IDM](docs/idm.md) |
| Frozen-input robustness | `python run.py robustness` | [Robustness](docs/robustness.md) |

```text
run.py                 one public entrypoint
src/                   ViDAR method, H200 adapter and shared release utilities
experiments/           forge/  idm/  robustness/
configs/               example run configuration
requirements/          native, CPU-test and simulator environments
docs/                  experiment guides and configuration table
tests/                 CPU numerical and integrity checks
tools/                 source preparation, validation and packaging
provenance/             source, environment and model identities
```

```bash
git clone https://github.com/OnionGreen123/SPiCA-prerelease.git
cd SPiCA-prerelease
# Install the environment from the corresponding experiment guide.
python -m pip install --no-deps --no-build-isolation -e .
python run.py --help
python tools/test_cpu.py
python tools/test_experiments.py
python tools/check_release.py
```

Use a checkout or source archive, not a wheel. Installation and CPU checks never
start experiments. Native GPU execution and rendering need qualification on the
execution host; this publication update does not rerun the experiments.

The benchmark is an **independent Hugging Face dataset release**, containing 39
ViDAR and 39 Forge task definitions and inputs, without experiment results.
It is not bundled in this GitHub repository. Pass a downloaded snapshot through
[`--benchmark`](docs/benchmark.md). Weights, state tensors, videos, machine
credentials and private annotations are absent from the source repository.
Baselines and the no-initializer ablation are outside this release scope.

See the [method](docs/method.md), [optimizer and budget table](docs/configuration.md),
[code map](docs/code-map.md) and [release boundaries](docs/release-status.md).
SPiCA RGB inversion projects to valid RGB `[0,1]`, without a perturbation-norm
constraint. Losses and completion receipts are not behavioral success labels.

Original code uses [Apache-2.0](LICENSE); upstream code and assets retain their
[own terms](THIRD_PARTY_NOTICES.md). [CITATION.cff](CITATION.cff) records authorship.
Development instructions are in [CONTRIBUTING.md](CONTRIBUTING.md).

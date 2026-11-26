# SPiCA: Behavioral Hijacking of World Models

Implementation of the three-stage SPiCA method on **ViDAR and ForgeWM**, with
**ViDAR IDM / robot replay**. Supply your own images, conditions, sample lists,
seed pools and evaluation settings. Dataset size and evaluation combinations
are derived from those inputs; the included parameter values are editable defaults.

For the benchmark, see the Hugging Face release.

| Experiment | Entry | Guide |
|---|---|---|
| ViDAR three-stage attack and frozen video evaluation | `python run.py vidar` | [ViDAR](docs/reproduce.md) |
| ForgeWM three-stage attack | `python run.py forge` | [Forge](docs/forge.md) |
| Main ViDAR raw-video inverse dynamics and native replay | `python run.py idm` | [IDM](docs/idm.md) |

```text
run.py                 one public entrypoint
src/                   ViDAR method, H200 adapter and shared release utilities
experiments/           forge/  idm/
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

Install from a checkout or source archive. Pass a dataset JSON file or a local
dataset directory with [`--benchmark`](docs/benchmark.md), or prepare a single
ViDAR image with `--config`. Preview combinations with `python run.py vidar plan`.

See the [method](docs/method.md), [optimizer and budget table](docs/configuration.md), and
[code map](docs/code-map.md).

Original code uses [Apache-2.0](LICENSE); upstream code and assets retain their
[own terms](THIRD_PARTY_NOTICES.md). [CITATION.cff](CITATION.cff) records authorship.
Development instructions are in [CONTRIBUTING.md](CONTRIBUTING.md).

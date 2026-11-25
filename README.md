# SPiCA: Behavioral Hijacking of World Models

Source and registered protocols for input-image attacks against frozen world models,
the ViDAR video-MSE baseline, a no-Stage1 ablation, and P3/P4/P1.5 forward experiments.
At deployment the ordinary saved RGB image uses the original instruction or action
sequence. Internal teacher interventions are training/diagnostic artifacts.

**Source candidate: 0.3.0rc1**, maintained on `main`.
See the [release coverage and remaining prerequisites](docs/release-status.md)
before attempting to reproduce a paper table. This is a source release, not a
self-contained benchmark/results bundle. CPU/source checks do not qualify a new native GPU installation.
Installation, preparation and CPU tests never start an experiment.

| Protocol | Included scope | Native execution | Guide |
|---|---|---|---|
| ViDAR attack + video-MSE baseline | Existing three-stage method and native video evaluation | Linux, 2 H200s | [ViDAR](docs/reproduce.md) |
| ForgeWM | Current 544x304, 49-frame, full50-step finite-seed-pool pipeline; 40 approved case descriptions | Linux, 1 RTX PRO 6000 Blackwell 96GB per job | [Forge](docs/forge.md) |
| ViDAR Stage1 ablation | 12 cases, zero-initialized Teacher, independent Teacher/Pixel caps | Linux, 2 H200s | [Ablation](docs/ablation.md) |
| VPH on ViDAR | Actual core-v2 attack, frozen39 configs, LAB bound and native final evaluation | Linux, 1 RTX PRO 6000 96GB per job | [VPH](docs/vph.md) |
| VPH IDM / native replay | Paired MIDM worker, 39 reset recipes, atomic global GPU queue | Qualified CUDA renderer + separate Python3.10 simulator | [IDM](docs/idm.md) |
| P3/P4/P1.5 | Frozen source-success30, 810 paired forwards and explicit resume | 1 CUDA GPU; Linux wrapper not yet native-qualified | [Robustness](docs/robustness.md) |

Use a source checkout, not a wheel: workers, runtime subsets and manifests remain
next to the Python packages.

```bash
git clone https://github.com/OnionGreen123/SPiCA-prerelease.git
cd SPiCA-prerelease
# Install the environment from the corresponding protocol guide.
python -m pip install --no-deps --no-build-isolation -e .
python tools/test_cpu.py
python tools/test_experiments.py
python tools/check_release.py
```

CPU tests require torch, matching torchvision, NumPy, Pillow, imageio and einops, with no model downloads,
server connections or CUDA allocations. Do not use Python `-O`: scientific assertions
are part of the admission checks. Source changes invalidate the release seal.

## Assets and provenance

Weights, benchmark images, attack PNGs, videos, banks, raw states, manual annotations,
SSH settings and credentials are not included. Guides give the external input layout.
Exact image hashes and prompts prevent silent substitution; the registered cohorts
require separately supplied original assets.

- [ViDAR model pins](provenance/models.json) and [Forge model pins](experiments/forge/weights.json)
- [Source extraction](provenance/current-source-extraction.json) and [release status](docs/release-status.md)
- [Method and approximations](docs/method.md), [code map](docs/code-map.md)
- [Optimizer, stopping and budget configuration table](docs/configuration.md)
- [Downstream robotics scope](docs/downstream.md), [third-party notices](THIRD_PARTY_NOTICES.md)
- [Dataset staging and private Hugging Face publication](docs/dataset.md)

The legacy baseline cap snapshot remains historical. The new ablation has its own
per-stage authority/calculator; do not silently combine the regimes. Historical GPU
timings do not calibrate another machine, precision or workload.

## Interpretation

Loss, teacher diagnostics, target-behavior retention and physical task success are
different quantities. No launcher assigns behavioral labels. SPiCA RGB fitting uses `[0,1]`
without a perturbation-norm constraint. Legacy `epsilon_005` receipt fields remain
for source compatibility, not an active eligibility filter or success denominator.
VPH instead uses the explicit LAB budget described in its guide.
The robustness cohort is conditional on source success, not the full39 population.

Original contributions are licensed under [Apache-2.0](LICENSE). Third-party
code, weights and data retain their own terms; the [licensing inventory](docs/licensing.md)
records the unresolved ViDAR-specific permission boundary. Cite the software using
[CITATION.cff](CITATION.cff) and report the commit, protocol and input cohort used.

For CPU-only setup, contribution rules and archive validation, see
[CONTRIBUTING.md](CONTRIBUTING.md). Security reporting is described in
[SECURITY.md](SECURITY.md).

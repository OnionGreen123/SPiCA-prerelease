# Release status and paper coverage

`0.3.0rc1` is the publication-maintenance candidate on `main` in
[OnionGreen123/SPiCA-prerelease](https://github.com/OnionGreen123/SPiCA-prerelease),
reviewed on 2026-11-25. It is a clean source import from the reviewed tree based on
`OnionGreen123/WM_attack@6cefff08a40fa7e01b4ae911b941abf033ab1d63`.
The old repository's Git history, experiment branches and release tags are not
imported. The original repository is unchanged; this new candidate remains private
until its maintainers choose to publish it. No experiment data or state is copied.

| Paper component | Provided here | Separate requirements |
|---|---|---|
| SPiCA on ViDAR | Three stages, H200 routing, 39 input descriptions, primary/heldout native video evaluation | Images, weights, completed results and human labels |
| Direct video-MSE | Full differentiable rollout, paired caps, PNG selection and native evaluation | Images, calibration environment and results |
| SPiCA on ForgeWM | Full50 finite-pool pipeline, 40 descriptions; historical forge002 excluded by default (39 main cases) | Images, weights and labels |
| No-Stage1 ablation | 12 cases, independent stage caps, native fitting/worker evaluation | Additional heldout/physical evidence |
| P3/P4/P1.5 | Conditional source-success30 and 810 paired forwards | Bound clean/attack images and labels |
| VPH–ViDAR | Actual core-v2 loss/adapter/LAB worker, 39 configs, bounded launcher and CPU contracts | Authorized ViDAR source, images/weights, fresh GPU qualification; [guide](vph.md) |
| VPH MIDM/physical execution | Actual MIDM and replay workers, 39 reset recipes, native code subset and global competing queue | External MIDM/source/assets, distinct simulator environment and actual visual qualification; [guide](idm.md) |
| Later VPH–Forge, adaptive preimage and loss-controlled studies | Not provided as public launchers | Additional implementation extraction, qualification and asset review needed |

This is not an out-of-the-box reproduction of every paper table. The VPH/IDM extraction now supplies those actual implementations with portable
workspace bindings. Original private transport and Supervisor scripts are excluded.

The maintenance adds Apache-2.0 for original contributions, citation metadata,
configuration documentation, CPU CI, payload/link checks, deterministic archives,
explicit rejection of incomplete wheel installs, safer source-tree traversal and
launcher interruption handling. Objective functions, optimizers, stopping rules,
seed pools and scientific runtime snapshots are retained.

`provenance/validation-publication.json` records this audit. Earlier
`provenance/validation-current.json` and `provenance/validation.json` remain dated
evidence, not fresh GPU validation. `provenance/current-source-extraction.json`
remains the historical extraction record; Git and the current source seal record
maintenance changes.

Remaining prerequisites before claiming a complete, unrestricted benchmark release:

- Resolve permissions for ViDAR-specific vendored additions: no root license or
  README license grant was found at the pinned revision. Our project license
  cannot grant another author's rights; see [licensing.md](licensing.md).
- Establish benchmark image and robotics-asset distribution rights. Exact hashes
  describe missing assets but do not distribute them.
- Qualify portable wrappers on the specified native GPU profiles. CPU tests do
  not establish real-weight numerical parity, memory suitability or ASR.
- Supply the externally licensed assets for the included VPH/IDM implementation;
  run the documented GPU and visual qualification before claiming native reproduction.
- Keep future branches and tags within the same reviewed distribution scope.
  The clean import avoids publishing the original repository's historical payloads;
  it does not establish permissions for third-party code in the imported tree.

Completion receipts, losses and generated videos are not human behavior labels.
The source archive excludes weights, optimizer/RNG states, feature banks, videos,
private annotations, server transports and credentials.

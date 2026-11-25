# Source and experiment provenance

The execution owner independently checked all 314 MAIN snapshot files against the live server manifest, and all 14 BASELINE sealed files against the live baseline. No live source was changed during packaging.

- MAIN source manifest: `15fce3366cd64e7b9997b0e44369795137fa6b88135bb8d9831e35a04c23a84c`.
- BASELINE core hashes and every extracted source path/hash are in `provenance/extraction.json`.
- Explicit portability edits are in `provenance/portability-changes.json`; additional reviewed release changes are recorded in `provenance/release-diff.json`.
- Every shipped file is covered by `provenance/release-files.json`. `tools/check_release.py` checks both missing and unexpected files.

The historical `SOURCE_REVISION` label alone is insufficient: production included the H200 adapter and other sealed files. The file manifests are the authority. The public wrappers are new code; inherited production qualification does not automatically qualify them.

## What is retained

The supported attack is the first-plateau/every-ten-updates ViDAR noise-pool method with the deployed single-pass H200 gradient adapter. Its baseline is the independently optimized final-video MSE method, with exact temporal VAE checkpointing and selected LR 0.0003. The public interface preserves scientific settings and makes paths, run directories and local logging portable.

The original local/remote source paths are not runtime dependencies. Credentials, SSH configuration, host addresses, W&B account settings, unrelated models, raw outputs and old queue recovery scripts are excluded from the archive. The upstream source stays a pinned external dependency, with its required distributed-autograd patch visible.

## Known limitations retained

The fresh baseline diagnostic confirmed a finite nonzero end-to-end input gradient and an actual projected Adam update. Its strict numerical finite-difference verdict was PARTIAL. The diagnostic loss increased from 0.02899494395 to 0.03015808761 for that tested step. The gradient's ability to predict local loss changes was not established; graph connectivity does not prove optimization reliability.

CPU/GPU uint8-to-float normalization can differ by about `5.96e-8`. A candidate normalization patch was not applied to production and is not silently applied in this extraction. The two paths are documented and retained. A fix must be evaluated as a new version.

The ForgeWM migration is separate: different backbone, 49 frames/50 steps, both CLIP/VAE conditioning gradients and different fresh-seed policy. Its current experiment and old MinWM attempts are not ViDAR reproduction results.

`provenance/exclusions.json` permanently excludes two original trial identities. Later current-protocol reruns of the same sample remain eligible. Exclusion uses **sample plus protocol**, not sample ID alone. The candidate includes no aggregate success table or final result claim while the campaigns are running.

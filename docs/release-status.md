# Release scope

**0.4.0rc1** keeps the main ViDAR/Forge experiments, main ViDAR IDM replay and
P3/P4/P1.5 robustness. Baselines, no-initializer ablation, legacy queues and VPH
artifacts are not part of the current source archive. The dataset is the
constructed benchmark (task definitions and inputs), released independently on
Hugging Face, with no main, robustness or baseline experiment results. This source
tree contains no dataset card, frozen main task payload, controls or scene files;
it only loads a separately downloaded benchmark snapshot.
Earlier private Git commits retain their original scope; this update does not
rewrite history or delete experiment evidence.

| Included | External requirements |
|---|---|
| Main ViDAR three stages + primary/heldout native evaluation | Authorized upstream checkout, images, pinned weights,2H200 qualification |
| Main Forge full50 finite-pool pipeline,39cases | Images, pinned weights, RTX PRO6000 Blackwell96GB qualification |
| Main ViDAR MIDM + reconstructed native replay | Bound raw videos, released IDM source/weights, native simulator assets and renderer qualification |
| Robustness conditional cohort30,810 paired forwards | Frozen clean/attack images, native runtime/model qualification |

CPU tests cover numerical contracts, source/data identity and launch boundaries.
No GPU experiment was rerun during this scope change. Scientific attack objectives,
learning rates, stopping rules and seed pools are unchanged. The public ViDAR
review-video encoder now uses24fps, matching the main configuration; raw tensors
and generated frame contents are unchanged by that correction.

Original code is Apache-2.0. ViDAR-specific third-party distribution permissions
and visual/simulator asset terms remain separate prerequisites; see
[licensing.md](licensing.md). The repository remains a private prerelease.

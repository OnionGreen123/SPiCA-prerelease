# Code map

Read the public interface first, then follow the small set of scientific modules below. Original internal filenames remain where renaming or splitting them would make comparison with the executed sources harder. They are implementation details, not additional supported commands.

| Responsibility | File |
|---|---|
| Validate inputs; freeze one run; route stages | `src/vidar_release/config.py`, `cli.py` |
| Idle-GPU checks and exclusive run ownership | `src/vidar_release/devices.py` |
| Select a matching calibrated per-case budget | `src/vidar_release/budgets.py` |
| Fresh 300-update response initializer | `src/scripts/run_vidar_fresh_d0.py` |
| Assemble native replay and local objectives | `src/scripts/run_vidar_onpolicy_fulltrajectory_sp.py` |
| Preserve actual H200 runtime routing | `src/h200_runtime/bootstrap.py`, `production_pool.py` |
| Teacher and image gradients, detached sampler states | `src/h200_runtime/vidar_single_pass.py` |
| Replicated pixel VJP consistency | `src/h200_runtime/rank_consistency.py` |
| Trace attention states and shared offsets | `src/vidar_attack/instrumentation.py`, `offsets.py` |
| Feature targets and gap normalizers | `src/vidar_attack/objectives.py`, `stochastic.py` |
| Three-stage ownership and teacher-to-pixel handoff | `src/vidar_attack/mass_pipeline.py` |
| Noise selection and bank residency | `src/vidar_attack/noise_pool.py`, `noise_pool_runtime.py`, `noise_residency.py` |
| Adaptive first-plateau fitting and state restoration | `src/vidar_attack/conservative_fit.py`, `conservative_resume.py` |
| Independent state/clock audit used by the H200 port | `src/h200_runtime/optimized_conservative_audit.py` |
| Direct pixel-MSE optimizer and in-budget selection | `src/vidar_baseline/baseline.py` |
| Full native differentiable sampler | `src/vidar_baseline/native_rollout.py` |
| VAE recomputation with differentiable temporal cache | `src/vidar_baseline/checkpoint_vae.py` |
| Two-rank fit persistence and hard deadline | `src/vidar_baseline/worker.py`, `launch.py`, `store.py` |
| Frozen primary and heldout native evaluation | `src/vidar_release/evaluate.py` |

The extraction retains some imported historical helpers to preserve the production dependency closure. Public commands always register the supported production path and reject alternate study plans. Names such as `linearized`, `zero_d0_teacher`, `efficiency_*` and `*_lr_study` do not mean those experimental entrypoints are the released method. Old server queues, recovery dispatchers, remote access and optimizer-search shell scripts are excluded.


## Additional experiment entrypoints

| Protocol | Entry and implementation |
|---|---|
| Forge finite-pool fitting | `experiments/forge/launch.py`, `package/code/full_run.py` |
| Forge assets | `experiments/forge/download_models.py`, `weights.json` |
| P3/P4/P1.5 preparation and paired forwards | `experiments/robustness/prepare.py`, `run.py`, `common.py` |
| No-Stage1 ViDAR ablation | `experiments/ablation/launch.py`, isolated `source/vidar_attack/mass_pipeline.py` |
| Independent Teacher/Pixel allowances | `experiments/ablation/stage_cap_calculator.py`, `source/vidar_attack/ablation_runtime_budget.py` |
| Offline protocol checks | `tools/test_experiments.py`, `tests/experiments/` |
| VPH core loss, LAB PGD, native VJP and generation | `experiments/vph/core.py`, `vph_bridge.py`, `adapter.py`, `evaluate.py` |
| VPH cohort binding, preflight and bounded launch | `experiments/vph/prepare.py`, `preflight.py`, `run.py`, `run_case.py` |
| Frozen MIDM and native paired replay | `experiments/idm/run_midm_case.py`, `run_sim_case.py`, `native_record.py` |
| Atomic global IDM queue and GPU qualification | `experiments/idm/run_pool.py`, `pool_state.py`, `accept_qualification.py` |
| Dataset build, integrity and private HF upload | `tools/prepare_dataset.py`, `check_dataset.py`, `publish_dataset.py` |

The current 30-case robustness runner is separate from the archived single-case
`src/scripts/run_vidar_forward_validation_suite.py`; see [robustness.md](robustness.md).

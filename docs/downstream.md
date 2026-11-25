# Downstream robotics evaluation

The main SPiCA native-video commands stop at frozen video evaluation. The separate
[VPH IDM extension](idm.md) now includes our actual paired decoder, recorder,
39 recipes, reviewed runtime code and competing queue. It evaluates all39 VPH
cases without the main experiment eligibility filter.

For the original main SPiCA protocol: Production also uses inverse dynamics and robot simulation. Those stages depend on registered assets and eligibility evidence that are not yet a redistributable benchmark package. Do not interpret the native-video completion receipt as completion of the full robotics benchmark.

The production route is:

1. Verify the sample's existing video-positive and MIDM-positive eligibility intersection, frozen selected PNG and original source/target controls.
2. Run the released hash-checked `idm.pt` to obtain 81 x 14 action arrays for each required role.
3. Apply the registered reset recipe in the pinned RoboTwin runtime. Execute 81 commands and retain 82 rendered frames, all three views, controller hash and renderer qualification.
4. Assess target-instruction success separately from video MSE, feature loss and simulator completion.

The actual production modules are `scripts/run_mass_midm.py`, `scripts/run_mass_simulator.py`, `vidar_bench/midm.py` and `server/idm.py`; the baseline production wrappers are `run_midm.py` and `run_simulator.py`. They require the model, reset/runtime/render manifests and sample-specific eligibility, not just a PNG. They are not included as misleading standalone commands in this native-video candidate.

The inverse-dynamics weight is `Xiang-cd/vidar`, revision `786fd84dbed4c9842420be7757fd02348c2ff042`, file `idm.pt`, SHA256 `7653187f74d1f2f80f75c1d5eb60775efd2ca7f4fdb87f8953853158b9005c53`. Its loader under NumPy 1.26.4 requires the narrowly scoped scalar compatibility aliases used in production; do not replace them with unrestricted deserialization.

The simulator environment is separate: Python 3.10.22, CPU torch 2.8.0, NumPy 1.26.4, SciPy 1.10.1, SAPIEN 3.0.0b1, MPLib 0.2.1, trimesh 4.4.3 and open3d 0.18.0. Host graphics must be qualified; old driver libraries must not be copied. The VPH extension now includes the native code/manifest and reset recipes; external asset terms and new-host rendering qualification still apply. Main-experiment eligibility and VPH full39 eligibility must not be conflated.

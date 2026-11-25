# VPH on ViDAR

The actual 39-case `vph-core-v2` implementation is under
[`experiments/vph`](../experiments/vph). It includes the authors' unmodified
`compute_attack_loss` source at commit
`8a924ea64c669ab73972a6e17ddeb7e17b99aa73`, our ViDAR facade, LAB optimizer,
checkpointed VAE vector-Jacobian product and final-video evaluator.
The import is recorded in [provenance](../provenance/vph-idm-extraction.json).

## Registered method

| Setting | Value |
|---|---|
| Cohort | All 39 frozen cases, never filtered by outcome |
| Objective | Author v2 velocity loss; clean target has no gradient |
| Draws | Fresh uniform timestep and Gaussian noise per update, shared by both branches |
| Reference / variable | Repeated initial image / first RGB frame only |
| Optimization horizon | 37 pixel frames = 10 ViDAR latent frames |
| Optimizer | LAB sign PGD, mean-absolute-gradient normalization, momentum 0.9 |
| Step / bound | 0.025 times per-channel budget; L=5, a=20, b=20 |
| Gradient clipping | No L2 clip; reject zero or nonfinite gradients |
| Stop / allocation | Exactly 400 updates per case, 15,600 total; no adaptive early stop |
| State persistence | Every update: parameters, momentum, Torch CPU/CUDA RNG, history |
| Fixed diagnostic | t=0.4, noise seed 927113 at 0, 1, every 25, 400; never selection |
| Selection | Freeze update400 before evaluation; no heldout selection |
| Final generation | 640×736, 81 frames, 24 fps, 35-step UniPC, CFG=5, shift=5 |
| Outputs | clean_source and vph_final, seeds 1234 and 9234; 156 MP4s |
| Precision | DiT BF16; VAE/time/head IEEE FP32; TF32 disabled |

**35 denoising steps faithfully follows the default configuration of the
authors' publicly supplied generation interface.** It does not verify missing
paper-wrapper settings. Optimization samples one timestep per update; it does
not differentiate a 35- or 40-step generation chain.

The external LAB optimizer and full experimental wrapper were not published.
Our LAB momentum/RGB-validity projection, ViDAR conditioning and native UniPC
sampling are explicit adaptations. This is a core-method migration, not a
line-for-line or bitwise reproduction of the unpublished wrapper.

The LAB bound is enforced after conversion to valid RGB with tolerance 0.002 in
LAB units. There is **no additional RGB L-infinity bound** and no guarantee of
imperceptibility. `final_input.pt` holds the floating-point input used by native
evaluation and IDM. The PNG is a quantized preview: rounding can exceed the LAB
bound and it must not replace the frozen tensor in a faithful evaluation.

## Environment and external assets

Use Linux and one unoccupied RTX PRO 6000 Blackwell 96GB per worker. The historical
CUDA environment recorded torch 2.14.1+cu130, torchvision 0.29.1+cu130, NumPy
2.5.4 and Pillow 13.0.0; supplementary pins are in
[`requirements/vph.txt`](../requirements/vph.txt). This is the recorded execution
profile, not a claim that the relocated wrapper has been GPU-qualified again.
CPU CI uses its own small pinned environment and does not download weights.

Supply all seven files in [models.json](../experiments/vph/models.json), the
39 hash-matched images as `NN/initial.png`, and an authorized checkout of
`thu-ml/vidar@90117fe817765af53b73466b4052dd76a8a29094`. The six runtime files and
`server/idm.py` are checked against the pin, normalized only from CRLF to LF,
and isolated in the workspace. No eager ViDAR package initializer is imported.
ViDAR additions retain their [permission boundary](licensing.md).

```bash
python -m pip install -r requirements/vph.txt
python -m pip install --no-deps --no-build-isolation -e .
python experiments/vph/prepare.py --workspace /work/spica-vph \
  --images /data/spica/assets/vidar --models /models/vidar \
  --vidar-source /sources/vidar
python experiments/vph/preflight.py --workspace /work/spica-vph
# Substitute a physical UUID shown by nvidia-smi -L.
python experiments/vph/run.py --workspace /work/spica-vph --case 01 \
  --gpu GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx --qualification
python experiments/vph/run.py --workspace /work/spica-vph --case 01 \
  --gpu GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx
```

Qualification writes two updates/two videos to `qualification-vph/`, outside the
formal result directory. Inspect that evidence before starting production on a
new machine. The launcher collects dependency failures and checks source, inputs
and weight bytes before the long worker. GPU locks are shared with IDM; an occupied
GPU is not preempted. A bounded owned process group is terminated on timeout or
interruption. Failed evidence is retained; only explicit `--resume` continues an
incomplete case. Completed cases are not overwritten. A workspace `STOP` file
requests a checkpointed stop between updates.

Launch the fixed cases on available GPUs with no duplicate case assignments.
Use [IDM](idm.md) for global competing downstream evaluation. The public wrappers
contain no SSH addresses, Supervisor deployment, credentials or automatic retries.

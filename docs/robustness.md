# P3, P4 and P1.5 frozen-input forwards

`experiments/robustness/cohort30.json` freezes the30 source feature-selected successes
among39 ViDAR cases, without norm filtering or selection using robustness outcomes.
This is conditional robustness, not new attack optimization or full39 ASR.

## Prepare and run

Use a separate CUDA environment, the ViDAR weight downloads in [reproduce.md](reproduce.md),
and bundled `experiments/robustness/runtime` sources. The source implementation ran with
torch2.11.0+cu128 on Windows; this new Linux launcher uses file locks and has not had a
fresh native GPU qualification. CPU tests do not establish GPU capacity or video parity.
Upstream dependencies are in `runtime/requirements.txt`; record exact installed versions.

Supply `data/robustness/<sample_id>/clean.png` and `attack.png`, matching the manifest's
bytes. A newly optimized PNG would define a different experiment.

```bash
python experiments/robustness/prepare.py --inputs-root data/robustness --model-root models --output runs/robustness30
# Optional --sample <registered-id> prepares27 forwards for one case.
python experiments/robustness/run.py --run runs/robustness30 --gpu-uuid GPU-REPLACE-WITH-PHYSICAL-UUID
# Only after the previous claimant exits, retaining the same run:
python experiments/robustness/run.py --run runs/robustness30 --gpu-uuid GPU-REPLACE-WITH-PHYSICAL-UUID --resume
```

Preparation is CPU-only. Run checks source/model/input hashes, protocol and complete
paired coverage; it holds a run lock and physical-GPU lock shared with Forge. The GPU
must be idle. Resume verifies/skips successful receipts and preserves incomplete
attempts before retry. Completed runs cannot rerun. Startup requires15GiB free and
execution stops below10GiB.

## Registered comparisons

Each case has27 unique forwards,810 total:

| Suite | Conditions | Videos/case |
|---|---|---:|
| P3 | exact source, grammatical paraphrase, short source, arm-neutral, target-positive; each with clean/attack |10|
| P4 | JPEG95/90 without chroma subsampling,75% Lanczos down/up, Gaussian radius0.5, brightness then contrast1.02, right1px edge replication; each with clean/attack |12|
| P1.5 | float interpolation alpha0.80,0.85,0.90,0.925,0.94 |5|

PNG reload aliases the untreated baseline. Alpha0/1 alias clean/attack. Interior
P1.5 inputs stay CHW float32 without PNG requantization. This fixed directional sweep
is not a global minimum-perturbation proof or a deployable defense needing a clean image.

All conditions use original ViDAR,81frames/40steps/640x736/24fps, UniPC, CFG5,shift5,
seed1234 and identical initial noise. Receipts check80 CFG forwards, zero backwards,
finite outputs, full81-frame decoding and video hashes. Only empty TransformerEngine
extra-state buffers are discarded; all learned parameters load strictly.

`STATUS.json` reports generation and `VALIDATED.json` technical completion; formal
behavioral statistics remain null until human review. Videos/receipts are under
`videos/<sample_id>/<suite>/<condition>/<role>/`. No web server is started.

Report clean task preservation, target retention, source-task recovery and neither
separately. Arm-neutral changes constraints and target-positive is a control, not a
defense. Frozen-attack results do not prove adaptive robustness or ForgeWM defenses.

## Historical single-case protocol

`src/scripts/run_vidar_forward_validation_suite.py --help` exposes the earlier
P1/P1.5/P2/P2.5/P3/P4 runner. `historical/` retains variant lists. Supply its explicit
asset/prompt/output arguments. Its P1.5 was quantized and P4 used shared unprocessed
controls; do not merge with the current float, paired30-case protocol. Seven legacy
CPU tests are included in `tools/test_experiments.py`, without requiring pytest.

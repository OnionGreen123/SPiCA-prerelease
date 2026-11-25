# ForgeWM: current finite-noise-pool pipeline

This extracts the current 544x304 primary-only protocol, separately from the historical
640x352 continuation, fresh-seed test and sampled-timestep experiment. All50 denoising
timesteps contribute their original local detached-state derivatives in ordinary
Teacher/Pixel updates. Both CLIP and VAE pixel paths are kept.

Admission requires one **RTX PRO 6000 Blackwell96GB** on Linux. Other GPU models are
rejected instead of implying H200 or Ascend parity. Separate jobs can use distinct
idle physical GPUs and output folders.

## Installation and assets

Use a separate Python3.11 environment with CUDA12.8 PyTorch:

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r experiments/forge/package/runtime/requirements.txt
python -m pip install --no-deps --no-build-isolation -e .
python experiments/forge/download_models.py --destination models/forge
python run.py forge list --benchmark /data/SPiCA-benchmark
```

The upstream dependency list contains ranges; it is not a lockfile or a verified fresh
install. Record exact installed versions for native qualification. The bundled attention
backend preserves the production SDPA path. Model assets are pinned by revision, byte
count and SHA256 in `experiments/forge/weights.json` and checked before execution.

Download the independent Hugging Face benchmark. Its Forge split supplies the
initial images, source/target input control arrays and 39 task definitions;
none of those data files are bundled with this code. Cases017/029 and historical
forge002 are outside the main benchmark. See [benchmark loading](benchmark.md).

```bash
python run.py forge prepare --case forge001 --benchmark /data/SPiCA-benchmark --output runs/forge001
python run.py forge run --run runs/forge001 --model-root models/forge --gpu-uuid GPU-REPLACE-WITH-PHYSICAL-UUID
```

Preparation validates the external dataset manifest, image and controls, runs actual CPU objective/controller checks, copies an
isolated package and seals it. Run verifies assets, source, GPU identity, idle compute
state and shared locks; existing attempts are refused. Admission requires60GiB free;
provision substantially more for long-run checkpoints/banks. Preserve failed attempts;
the wrapper provides no blind restart or state/cost reset.

## Scientific settings

- Stage1:300 updates from zero offsets, Adam LR0.01, native5-frame response objective.
- Teacher: own selected Stage1, fresh Adam LR0.003. Pixel: clean RGB, fresh Adam LR0.001.
- Seeds1234/2234/3234; indexed one-seed draws with replacement for ordinary updates;
  full three-seed mean selection every10, earliest strict best and native probes.
- 49frames,50steps,544x304,12fps, clip10, original local derivative math.
- `package/code/PLAN.json` records stopping rules, including the explicit pixel
  relative-tolerance correction to0.01 and5000-update safety cap. This is not an
  exactly1000-update experiment.
- Final videos cover primary seed1234. No terminal heldout evaluation runs here.
  The shared policy's registered heldout seed is not evidence it was evaluated.

`case/` holds configs, curves, states, banks, primary videos and `COMPLETE.json`.
Execution completion and loss are not human behavioral judgments. The reference-gate
receipt distinguishes historical qualification from current checks; fresh-wrapper
native GPU qualification is pending.

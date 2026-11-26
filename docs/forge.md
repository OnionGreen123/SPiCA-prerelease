# ForgeWM

The 544x304 protocol uses all 50 denoising timesteps with local detached-state
derivatives for Teacher/Pixel updates. Both CLIP and VAE pixel paths are kept.

Use one **RTX PRO 6000 Blackwell 96GB** on Linux. Parallel jobs use distinct idle
GPUs and output folders.

## Installation and assets

Use a separate Python3.11 environment with CUDA12.8 PyTorch:

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r experiments/forge/package/runtime/requirements.txt
python -m pip install --no-deps --no-build-isolation -e .
python experiments/forge/download_models.py --destination models/forge
python run.py forge list --benchmark /data/SPiCA-benchmark
```

The attention backend uses SDPA. Model revisions and SHA256 hashes are in
`experiments/forge/weights.json`.

Pass the benchmark directory with `--benchmark` and select a case with `--case`.

```bash
python run.py forge prepare --case forge001 --benchmark /data/SPiCA-benchmark --output runs/forge001
python run.py forge run --run runs/forge001 --model-root models/forge --gpu-uuid GPU-REPLACE-WITH-PHYSICAL-UUID
```

Preparation checks the input image and controls, runs CPU checks and creates a run
directory. Use a fresh output directory with at least 60 GiB free; longer runs need
additional space for checkpoints and feature banks.

## Scientific settings

- Stage1:300 updates from zero offsets, Adam LR0.01, native5-frame response objective.
- Teacher: own selected Stage1, fresh Adam LR0.003. Pixel: clean RGB, fresh Adam LR0.001.
- Seeds1234/2234/3234; indexed one-seed draws with replacement for ordinary updates;
  full three-seed mean selection every10, earliest strict best and native probes.
- 49frames,50steps,544x304,12fps, clip10, original local derivative math.
- `package/code/PLAN.json` records stopping rules, including the explicit pixel
  relative tolerance of 0.01 and 5000-update safety cap.
- Final videos use primary seed 1234.

`case/` holds configs, curves, states, banks, primary videos and `COMPLETE.json`.

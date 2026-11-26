# Benchmark inputs

Pass the local benchmark directory to `--benchmark` (schema v3).

```bash
python run.py vidar prepare --benchmark /data/SPiCA-benchmark \
  --sample SAMPLE_ID --model-root models --upstream external/vidar --output runs/vidar-case
python run.py forge list --benchmark /data/SPiCA-benchmark
python run.py forge prepare --benchmark /data/SPiCA-benchmark \
  --case CASE_ID --output runs/forge-case
```

For IDM preparation, use the same benchmark directory; see [IDM](idm.md).

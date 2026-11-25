# Main dataset staging

The dataset is separate from code:39 ViDAR inputs,39 Forge inputs and source/target
control arrays, plus main IDM reset recipes. The current bundle excludes baseline
videos/labels and historical Forge002. Original experiment evidence is preserved
outside the publication tree. See [the card](../dataset/README.md).

```bash
python tools/prepare_dataset.py --output /data/spica-main \
  --vidar-images /inputs/vidar --forge-images /inputs/forge
python tools/check_dataset.py /data/spica-main
hf auth login
python tools/publish_dataset.py /data/spica-main --receipt /data/upload-receipt.json
```

Images use `sample_id/initial.png` or `NN/initial.png` for ViDAR and
`forgeNNN/original.png` for Forge. Optional `--annotations` JSONL tables and
`--media-index` MP4 entries require stable sample IDs and explicit protocol:
`spica-vidar`, `spica-forge`, `spica-idm` or `spica-robustness`. Media entries also
bind source path, destination path, SHA256, role, seed and geometry; source paths
are removed during export. Baseline evidence cannot pass the current checker.

The publisher creates a private `ACCOUNT/SPiCA-benchmark`, uploads only sealed
files and checks remote identities. Local HF authentication is required; never
put tokens in code or chat. Public visual-asset redistribution clearance remains
separate from the original code's Apache-2.0 license.

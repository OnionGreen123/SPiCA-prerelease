# Dataset staging and Hugging Face publication

The dataset is separate from the code repository. Templates are in
[`dataset/`](../dataset); the build produces39 ViDAR and39 Forge test rows plus
one separately excluded Forge historical row. It includes exact original inputs,
Forge controls, VPH configs and IDM reset recipes; optional reviewed annotation
tables and original videos bind through stable IDs and SHA256.

```bash
python tools/prepare_dataset.py --output /data/spica-prerelease \
  --vidar-images /inputs/vidar --forge-images /inputs/forge \
  --annotations /reviewed/jsonl --media-index /reviewed/media-index.jsonl
python tools/check_dataset.py /data/spica-prerelease
hf auth login
python tools/publish_dataset.py /data/spica-prerelease \
  --receipt /data/spica-upload-receipt.json
```

ViDAR image inputs use `sample_id/initial.png` or `NN/initial.png`; Forge uses
`forgeNNN/original.png`. The optional media index lists `source` (local source
file), `path` (portable destination), `sha256`, `sample_id`, `protocol`, `role`,
`seed`, `width`, `height`, `frames`, and `fps`. `source` is removed before export.
Annotation rows require stable `sample_id`. Keep primary shorthand outcomes
separate from independently answered dimensions; unannotated values remain null.

The builder refuses an existing destination. Validation rejects path escapes,
links, unexpected payloads, cohort mismatches, changed bytes and local-path or
credential signatures. The publisher requires an authenticated account, creates
`ACCOUNT/SPiCA-benchmark` as **private**, uploads only the sealed inventory and
checks every remote Git/LFS identity. It will not change repository visibility.
Tokens are supplied through local HF login, never through configuration or chat.

Dataset imagery and underlying visual assets are not automatically licensed by
the code's Apache-2.0 selection. The candidate records mixed terms explicitly;
its default private status does not assert public redistribution clearance.

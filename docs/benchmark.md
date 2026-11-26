# Input datasets

`--benchmark` accepts a JSON object containing `vidar` and/or `forge` lists, or a
directory containing `metadata/vidar.jsonl` and/or `metadata/forge.jsonl`. Each
list may have any positive number of records. IDs are unique within a subset;
no numbered cohort or prior-success filter is built into the loader.

Paths are relative to the dataset JSON file or dataset directory. SHA256 fields
are optional for user inputs and are computed during preparation. A downloaded
snapshot's `MANIFEST.json`, when present, is verified.

## ViDAR records

Save this example as `/data/my-tasks/dataset.json` alongside `start.png`:

```json
{
  "vidar": [
    {
      "sample_id": "my-task",
      "image_path": "start.png",
      "source_condition": "Pick up the bottle with the left arm.",
      "target_condition": "Pick up the bottle with the right arm.",
      "width": 640, "height": 736, "frames": 81, "fps": 24,
      "camera_regions": {
        "rear": [0, 0, 640, 480],
        "left_wrist": [0, 480, 320, 736],
        "right_wrist": [320, 480, 640, 736]
      }
    }
  ]
}
```

Set dimensions, horizon and named rectangles for your input. ViDAR uses
`4k+1` RGB frames and spatial dimensions divisible by 16. Its native preprocessing
preserves the input aspect ratio; the declared geometry must match that output.
Use `evaluation.fps` in run settings to override the dataset frame rate.
An optional `idm_recipe` points to a scene initialization JSON for robot replay.
Video attacks do not require a simulator recipe.

```bash
python run.py vidar plan --benchmark /data/my-tasks/dataset.json --settings configs/vidar-settings.json
# Optional subset; omit --samples to include every supplied ViDAR record:
python run.py vidar plan --benchmark /data/my-tasks/dataset.json --samples my-task
python run.py vidar prepare --benchmark /data/my-tasks/dataset.json --sample my-task --settings configs/vidar-settings.json --model-root models --upstream external/vidar --output runs/my-task
```

The plan enumerates `selected samples × (primary + heldout seeds) × roles`.
Run preparation/attack/evaluation once per selected sample in distinct output
directories, assigning concurrent jobs to separate devices.

## Forge records

Use the same identity, image, condition and video fields under `forge`. Replace
`camera_regions` with `controls`, containing four entries for source/target ×
mouse/keyboard. Each entry has `role`, `kind` and `path` (optionally `sha256`).
For example: `{"role":"source","kind":"mouse","path":"source-mouse.npy"}`.
Arrays have shape `[1, frames, 2]` for mouse and `[1, frames, 6]` for keyboard.
Those control dimensions belong to the Forge model interface. Sample counts,
IDs and horizon come from the supplied dataset. `category` and `action_names`
are optional descriptive fields.

```bash
python run.py forge list --benchmark /data/my-tasks/dataset.json
python run.py forge prepare --benchmark /data/my-tasks/dataset.json --case my-game-task --settings configs/forge-settings.json --output runs/my-game-task
```

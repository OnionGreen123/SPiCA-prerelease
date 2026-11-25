"""Download pinned model assets on the Linux execution host, then verify every weight."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from vidar_release.config import verify_models


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination', type=Path, required=True)
    args = parser.parse_args()
    if sys.platform != 'linux':
        raise SystemExit('Provision model weights on the Linux execution host, not the preparation laptop.')
    from huggingface_hub import hf_hub_download, snapshot_download
    lock = json.loads((ROOT / 'provenance/models.json').read_text())
    snapshot_download('Wan-AI/Wan2.2-TI2V-5B', revision=lock['repositories']['Wan-AI/Wan2.2-TI2V-5B'],
                      local_dir=args.destination / 'Wan2.2-TI2V-5B',
                      allow_patterns=['config.json', 'configuration.json', 'diffusion_pytorch_model*',
                                      'Wan2.2_VAE.pth', 'models_t5_umt5-xxl-enc-bf16.pth', 'google/**'])
    hf_hub_download('Xiang-cd/vidar', 'vidar.pt', revision=lock['repositories']['Xiang-cd/vidar'],
                    local_dir=args.destination / 'vidar_ckpts')
    verify_models(args.destination)
    print('All six native-video weight files verified.')


if __name__ == '__main__':
    main()

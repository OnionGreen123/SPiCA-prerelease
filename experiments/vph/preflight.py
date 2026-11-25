"""Collect dependency failures before a long native run; no weights or GPU allocation."""
import argparse
import importlib
import json
import os
from pathlib import Path
import sys


def check(root, check_models=True):
    from campaign import HERE, checked_file, read, bind_runtime, validate_case, verify_source
    errors = []; versions = {}
    for name in ('torch', 'torchvision', 'numpy', 'PIL', 'imageio', 'imageio_ffmpeg',
                 'einops', 'transformers', 'diffusers', 'huggingface_hub', 'ftfy',
                 'sentencepiece', 'safetensors'):
        try:
            module = importlib.import_module(name)
            versions[name] = getattr(module, '__version__', 'available')
        except Exception as exc:
            errors.append(f'{name}: {type(exc).__name__}: {exc}')
    try:
        bindings = read(root/'BINDINGS.json')
        if bindings['source_seal'] != verify_source(): raise ValueError('Source seal differs')
        checked_file(root/'QUEUE.json', bindings['queue_sha256'])
        for row in read(root/'QUEUE.json'):
            checked_file(row['config'], row['config_sha256'])
            validate_case(read(row['config']))
        if check_models:
            for row in read(HERE/'models.json'):
                checked_file(Path(bindings['models'])/row['folder']/row['filename'], row['sha256'])
        bind_runtime()
    except Exception as exc:
        errors.append(f'bindings/assets: {type(exc).__name__}: {exc}')
    for name in ('wan.modules.model', 'wan.modules.t5', 'wan.modules.tokenizers',
                 'wan.modules.vae2_2', 'wan.utils.fm_solvers_unipc'):
        try: importlib.import_module(name)
        except Exception as exc: errors.append(f'{name}: {type(exc).__name__}: {exc}')
    return dict(passed=not errors, python=sys.version.split()[0], versions=versions,
                errors=errors, scope='CPU imports and registered bytes; GPU qualification separate')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, required=True)
    args = parser.parse_args()
    os.environ.update(SPICA_WORKSPACE=str(args.workspace.resolve()),
                      HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', WANDB_MODE='disabled')
    result = check(args.workspace.resolve())
    print(json.dumps(result, indent=2))
    if not result['passed']: raise SystemExit(1)


if __name__ == '__main__': main()

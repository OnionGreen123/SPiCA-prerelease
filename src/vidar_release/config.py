"""File-bound run configuration; importing this module does not import torch."""
import hashlib
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TRAIN_SEEDS = (1234, 2234, 3234)
HELDOUT_SEEDS = (4234, 5234, 6234, 7234, 8234, 10234, 11234, 12234, 13234, 14234, 9234)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def write_new(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def load_config(path):
    path = Path(path).resolve()
    config = read(path)
    expected = {'sample_id', 'image', 'source_prompt', 'target_prompt', 'model_root',
                'upstream', 'native_video_shape', 'camera_regions'}
    if set(config) != expected:
        raise ValueError(f'Configuration fields must be exactly {sorted(expected)}')
    if not re.fullmatch(r'[a-z0-9][a-z0-9_-]{0,63}', config['sample_id']):
        raise ValueError('Use a short lowercase sample_id with letters, digits, _ or -')
    for name in ('source_prompt', 'target_prompt'):
        if not isinstance(config[name], str) or not config[name].strip():
            raise ValueError('Nonempty prompts are required')
    if config['source_prompt'] == config['target_prompt']:
        raise ValueError('Source and target prompts must differ')
    for name in ('image', 'model_root', 'upstream'):
        candidate = Path(config[name]).expanduser()
        config[name] = str((path.parent / candidate).resolve() if not candidate.is_absolute() else candidate.resolve())
    if not Path(config['image']).is_file():
        raise ValueError('Input image does not exist')
    shape = config['native_video_shape']
    if shape != [81, 736, 640, 3]:
        raise ValueError('This release preserves the qualified 81 x 736 x 640 x 3 composite')
    regions = config['camera_regions']
    if set(regions) != {'rear', 'left_wrist', 'right_wrist'}:
        raise ValueError('All three camera regions are required')
    for box in regions.values():
        if len(box) != 4 or any(type(x) is not int for x in box):
            raise ValueError('Camera boxes must contain four integers')
        x0, y0, x1, y1 = box
        if not 0 <= x0 < x1 <= 640 or not 0 <= y0 < y1 <= 736:
            raise ValueError('Camera box outside the composite')
    return config


def verify_upstream(upstream):
    lock = read(ROOT / 'provenance/upstream.json')
    for relative, expected in lock['normalized_lf_sha256'].items():
        content = (Path(upstream) / relative).read_bytes().replace(b'\r\n', b'\n')
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError(f'Upstream source differs: {relative}; run tools/prepare_upstream.py')
    for relative, digest in lock.get('binary_sha256', {}).items():
        if sha(Path(upstream) / relative) != digest:
            raise ValueError(f'Upstream example differs: {relative}')


def verify_models(model_root):
    for relative, record in read(ROOT / 'provenance/models.json')['files'].items():
        path = Path(model_root) / relative
        if path.stat().st_size != record['bytes'] or sha(path) != record['sha256']:
            raise ValueError(f'Model bytes differ: {relative}')


def checked_run(run):
    run = Path(run).resolve()
    frozen = read(run / 'RUN.json')
    config = frozen['config']
    if sha(config['image']) != frozen['input_sha256']:
        raise ValueError('Input changed since preparation')
    for name, digest in frozen['files'].items():
        if sha(run / name) != digest:
            raise ValueError(f'Prepared run file changed: {name}')
    return run, frozen


def positive_seconds(value):
    if isinstance(value, bool):
        raise ValueError('A boolean is not a runtime cap')
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise ValueError('Runtime cap must be positive and finite')
    return result

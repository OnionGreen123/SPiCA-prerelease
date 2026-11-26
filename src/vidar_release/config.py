"""File-bound run configuration; importing this module does not import torch."""
import hashlib
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TRAIN_SEEDS = (1234, 2234, 3234)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

HELDOUT_SEEDS = tuple(read(ROOT / 'configs/evaluation.json')['heldout_seeds'])


def evaluation_settings(config=None):
    settings = read(ROOT / 'configs/evaluation.json')
    override = (config or {}).get('evaluation', {})
    if not isinstance(override, dict) or set(override) - set(settings):
        raise ValueError('Unknown evaluation configuration fields')
    settings.update(override)
    if not isinstance(settings['heldout_seeds'], list):
        raise ValueError('heldout_seeds must be a list')
    seeds = [settings['primary_seed'], *settings['heldout_seeds']]
    if any(type(s) is not int or s < 0 or s >= 2**63 for s in seeds) or len(seeds) != len(set(seeds)):
        raise ValueError('Evaluation seeds must be distinct nonnegative integers')
    roles = settings['roles']
    if not isinstance(roles, list) or not roles or len(roles) != len(set(roles)) or set(roles) - {'clean_source','native_target','feature_best'}:
        raise ValueError('Choose distinct supported evaluation roles')
    # Generate controls before attacked inputs, independent of the user's ordering.
    settings['roles'] = [role for role in ('clean_source','native_target','feature_best') if role in roles]
    if type(settings['steps']) is not int or settings['steps'] < 1:
        raise ValueError('Sampling steps must be positive integers')
    for key in ('shift','guidance','fps'):
        positive_seconds(settings[key])
    return settings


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
    if expected - set(config) or set(config) - expected - {'evaluation', 'policy'}:
        raise ValueError(f'Required configuration fields: {sorted(expected)}; optional: evaluation, policy')
    if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}', config['sample_id']):
        raise ValueError('Use a sample_id containing letters, digits, dots, _ or -')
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
    if (not isinstance(shape,list) or len(shape)!=4 or any(type(v) is not int or v<=0 for v in shape)
            or shape[-1]!=3 or shape[0]<5 or (shape[0]-1)%4 or shape[1]%16 or shape[2]%16):
        raise ValueError('ViDAR requires RGB, 4k+1 frames and height/width divisible by 16')
    regions = config['camera_regions']
    if not isinstance(regions,dict) or not regions:
        raise ValueError('At least one named camera region is required')
    for box in regions.values():
        if len(box) != 4 or any(type(x) is not int for x in box):
            raise ValueError('Camera boxes must contain four integers')
        x0, y0, x1, y1 = box
        if not 0 <= x0 < x1 <= shape[2] or not 0 <= y0 < y1 <= shape[1]:
            raise ValueError('Camera box outside the composite')
    config['evaluation'] = evaluation_settings(config)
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

"""Portable bindings and integrity checks; no remote services or automatic retries."""
import hashlib
import json
import os
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    with temp.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    os.replace(temp, path)


def workspace():
    value = os.environ.get('SPICA_WORKSPACE')
    if not value:
        raise RuntimeError('Use run.py with --workspace, or set SPICA_WORKSPACE')
    return Path(value).resolve()


def verify_source():
    sys.path.insert(0, str(REPO/'src'))
    from vidar_release.release import verify_release
    verify_release()
    return sha(REPO/'provenance/release-files.json')


def checked_file(path, digest):
    if not Path(path).is_file() or sha(path) != digest:
        raise ValueError(f'Missing or changed registered input: {path}')


def validate_case(cfg):
    reference = read(HERE/'configs'/f"{cfg['case_id']}.json")
    for key, value in reference.items():
        if key not in {'image', 'model_root', 'output_root'} and cfg.get(key) != value:
            raise ValueError(f'Scientific configuration differs: {key}')
    checked_file(cfg['image'], cfg['image_sha256'])


def bind_runtime():
    # Importing CPU math does not require a workspace. Native launches do.
    if not os.environ.get('SPICA_WORKSPACE'):
        return
    runtime = workspace()/'runtime'
    for name, digest in read(HERE/'runtime-files.json')['files'].items():
        checked_file(runtime/name, digest)
    sys.path.insert(0, str(runtime))


def gpu_lock(gpu):
    import fcntl
    if not re.fullmatch(r'GPU-[A-Fa-f0-9-]+', gpu):
        raise ValueError('Use one physical GPU UUID, not a CUDA ordinal or list')
    root = workspace()/'locks'; root.mkdir(exist_ok=True)
    handle = (root/f'{gpu}.lock').open('a+')
    # Pool children inherit the held descriptor, keeping ownership even if
    # their launcher exits unexpectedly. Never open a second flock in children.
    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return handle


def verify_complete(root, case, *, verify_videos=True):
    folder = Path(root)/'vph'/case
    done = read(folder/'COMPLETE.json'); report = read(folder/'report.json')
    checked_file(folder/'report.json', done['report_sha256'])
    cfg = read(Path(root)/'configs'/f'{case}.json')
    validate_case(cfg)
    if (done['actual_updates'] != 400 or report['actual_updates'] != 400
            or report['status'] != 'COMPLETE' or report.get('qualification')
            or report['config_sha256'] != sha(Path(root)/'configs'/f'{case}.json')):
        raise ValueError('VPH source is not a frozen, completed update400 case')
    frozen = read(folder/'SELECTION_FROZEN.json')
    if frozen['update'] != 400 or frozen['criterion'] != 'fixed_final_update400':
        raise ValueError('Wrong final selection')
    checked_file(folder/'final_input.pt', frozen['final_input_sha256'])
    expected = {(role, seed) for role in ('clean_source', 'vph_final') for seed in (1234, 9234)}
    if len(report['videos']) != 4 or {(v['role'], v['seed']) for v in report['videos']} != expected:
        raise ValueError('Missing or duplicate paired video')
    for video in report['videos']:
        path = folder/f"{video['role']}_seed{video['seed']}.mp4"
        if (video['width'], video['height'], video['frames'], video['fps']) != (640,736,81,24):
            raise ValueError('Wrong video geometry')
        if verify_videos:
            checked_file(path, video['sha256'])
            if path.stat().st_size != video['bytes']:
                raise ValueError('Video size mismatch')
    return report


def source_closed(report):
    """A receipt alone is insufficient while its original writer remains alive."""
    identity = report['identity']
    if sys.platform != 'linux':
        raise RuntimeError('Native workers and process-closure checks require Linux')
    boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    if identity['boot_id'] != boot:
        return True
    stat = Path(f"/proc/{int(identity['pid'])}/stat")
    try:
        fields = stat.read_text().rsplit(')', 1)[1].split()
        return fields[19] != str(identity['start_ticks']) or fields[0] == 'Z'
    except FileNotFoundError:
        return True

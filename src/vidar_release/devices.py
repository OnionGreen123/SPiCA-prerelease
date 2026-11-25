"""Exclusive local GPU ownership for native runs; no work at import time."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import tempfile


def inspect_devices():
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '0,1').split(',')
    if len(visible) != 2 or len(set(visible)) != 2 or any(not x.isdigit() for x in visible):
        raise ValueError('Set CUDA_VISIBLE_DEVICES to exactly two distinct GPU indices')
    output = subprocess.check_output(['nvidia-smi', '-i', ','.join(visible),
        '--query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu,driver_version',
        '--format=csv,noheader,nounits'], text=True)
    rows = []
    for line in output.strip().splitlines():
        index, uuid, name, total, used, utilization, driver = [x.strip() for x in line.split(',')]
        rows.append(dict(index=index, uuid=uuid, name=name, memory_mib=int(total),
                         used_mib=int(used), utilization=int(utilization), driver=driver))
    if len(rows) != 2 or {x['index'] for x in rows} != set(visible):
        raise ValueError('GPU inventory does not match selected devices')
    if any('H200' not in x['name'] or x['memory_mib'] < 135000 for x in rows):
        raise ValueError('This native profile is qualified only for two H200 GPUs with at least 135000 MiB each')
    if any(x['used_mib'] >= 256 or x['utilization'] >= 5 for x in rows):
        raise RuntimeError('Selected GPUs are occupied; no jobs were started')
    os.environ['CUDA_VISIBLE_DEVICES'] = ','.join(visible)
    return rows


@contextmanager
def exclusive_devices(run):
    import fcntl
    rows = inspect_devices()
    handles = []
    try:
        for row in sorted(rows, key=lambda r: r['uuid']):
            path = Path('/tmp/forge-reproduction-locks') / (row['uuid'] + '.lock')
            path.parent.mkdir(parents=True, exist_ok=True)
            handle = path.open('a+')
            handles.append(handle)
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        inspect_devices()
        yield rows, tuple(handle.fileno() for handle in handles)
    finally:
        for handle in reversed(handles):
            handle.close()

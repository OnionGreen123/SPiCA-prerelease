"""Released frozen MIDM loading and raw-video decoding, with no architecture change."""
import hashlib
import json
from pathlib import Path
import time

RELEASED_IDM_SHA256 = '7653187f74d1f2f80f75c1d5eb60775efd2ca7f4fdb87f8953853158b9005c53'


def file_sha256(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def load_midm_checkpoint(path, *, expected_sha256=RELEASED_IDM_SHA256):
    """Allow only the released checkpoint's NumPy scalar metadata, scoped to this load.

    The public checkpoint contains optimizer metadata, although inference uses
    only model_state_dict. Keep restricted unpickling and restore the global
    allowlist afterward. Verify bytes before decoding anything from the file.
    """
    import numpy as np
    import torch
    try:
        from numpy._core.multiarray import scalar
    except ImportError:
        from numpy.core.multiarray import scalar
    if file_sha256(path) != expected_sha256:
        raise ValueError('MIDM checkpoint SHA256 differs from registered bytes')
    accepted = {'numpy.dtype', 'numpy._core.multiarray.scalar', 'numpy.core.multiarray.scalar'}
    unknown = set(torch.serialization.get_unsafe_globals_in_checkpoint(path)) - accepted
    if unknown:
        raise ValueError('Unexpected MIDM checkpoint globals: ' + ', '.join(sorted(unknown)))
    with torch.serialization.safe_globals([(scalar, 'numpy.core.multiarray.scalar'), (scalar, 'numpy._core.multiarray.scalar'), np.dtype, type(np.dtype(np.float64))]):
        state = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(state, dict) or not isinstance(state.get('model_state_dict'), dict):
        raise ValueError('Missing MIDM model_state_dict')
    if not all(isinstance(k, str) and isinstance(v, torch.Tensor)
               for k, v in state['model_state_dict'].items()):
        raise ValueError('MIDM state contains non-tensor model values')
    return state

"""Publish rank-zero media metadata before any worker continues training."""
from typing import Callable, TypeVar
import torch.distributed as dist

T = TypeVar('T')


def publish_rank_zero_result(publish: Callable[[], T], *, rank: int) -> T:
    """Run file/log work once, then broadcast its result or failure to every rank.

    This coordinates media I/O only. It neither runs a model nor edits optimizer
    state. Non-writers never read an output file while rank zero is creating it.
    """
    packet = [None]
    if rank == 0:
        try:
            packet[0] = {'ok': True, 'result': publish()}
        except Exception as error:
            packet[0] = {'ok': False, 'error': f'{type(error).__name__}: {error}'}
    dist.broadcast_object_list(packet, src=0)
    if not packet[0]['ok']:
        raise RuntimeError('Rank-zero media publication failed: ' + packet[0]['error'])
    return packet[0]['result']

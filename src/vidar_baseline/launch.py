"""Single baseline reservation and hard deadline; no automatic restart."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from .store import read, write, sha, select_cap


def main():
    def terminated(signum, frame):
        raise KeyboardInterrupt('Baseline launcher interrupted')
    signal.signal(signal.SIGTERM, terminated)
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cap = select_cap(read(args.plan))
    args.output.mkdir(parents=True, exist_ok=False)
    attempt = dict(attempt=1, started_epoch=time.time(), prior_reserved_seconds=0.,
                   cap_seconds=cap, plan_sha256=sha(args.plan))
    path = args.output / 'attempt-001.json'
    ledger = {'attempts': [attempt], 'plan_sha256': sha(args.plan)}
    write(path, attempt)
    write(args.output / 'RESERVATIONS.json', ledger)
    command = [sys.executable, '-u', '-m', 'torch.distributed.run', '--standalone',
               '--nproc_per_node=2', '-m', 'vidar_baseline.worker', '--plan', str(args.plan),
               '--output', str(args.output), '--attempt', str(path)]
    with (args.output / 'fit.log').open('x') as log:
        descriptors = tuple(int(x) for x in os.environ.get('VIDAR_GPU_LOCK_FDS', '').split(',') if x)
        child = None
        try:
            child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True, pass_fds=descriptors)
            attempt['pid'] = child.pid
            write(path, attempt)
            write(args.output / 'RESERVATIONS.json', ledger)
            code = child.wait(timeout=max(.01, cap - (time.time() - attempt['started_epoch'])))
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            code = child.wait(timeout=10)
            attempt['hard_deadline_killed'] = True
        except BaseException:
            # Complete cleanup even if the parent forwards another termination.
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            if child is not None:
                try: os.killpg(child.pid, signal.SIGTERM)
                except ProcessLookupError: pass
                try:
                    child.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait(timeout=10)
            raise
        finally:
            attempt.update(finished_epoch=time.time(), reserved_seconds=time.time() - attempt['started_epoch'],
                           exit_code=child.returncode if child is not None else None)
            write(path, attempt)
            write(args.output / 'RESERVATIONS.json', ledger)
    if code:
        raise RuntimeError('Fit stopped; retain checkpoints and reservation. Never reset the budget to retry.')
    result = read(args.output / 'FIT_COMPLETE.json')
    if result['status'] != 'fit_complete' or result['updates'] < 1:
        raise RuntimeError('The cap did not permit an optimized, completed selection; inspect FIT_COMPLETE.json')
    print(json.dumps(result))


if __name__ == '__main__':
    main()

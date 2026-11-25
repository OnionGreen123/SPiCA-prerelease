"""Bounded cleanup for explicitly owned native process groups (Linux only)."""
from contextlib import contextmanager
import os
import signal
import subprocess


@contextmanager
def interrupt_on_termination():
    """Let SIGTERM use the same cleanup/receipt path as an interactive interrupt."""
    previous = signal.getsignal(signal.SIGTERM)
    def interrupted(signum, frame):
        raise KeyboardInterrupt('Native launch interrupted; preserving the failed attempt')
    signal.signal(signal.SIGTERM, interrupted)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


def stop_owned_group(child, grace_seconds=45):
    """Only use with Popen(start_new_session=True); never selects foreign PIDs."""
    if child is None:
        return None
    previous = signal.signal(signal.SIGTERM, signal.SIG_IGN)
    try:
        # The leader can exit before its workers; still signal the owned group.
        try: os.killpg(child.pid, signal.SIGTERM)
        except ProcessLookupError: pass
        try:
            return child.wait(timeout=grace_seconds)
        except subprocess.TimeoutExpired:
            try: os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError: pass
            return child.wait(timeout=10)
    finally:
        signal.signal(signal.SIGTERM, previous)

"""Durable, atomic case ownership; an abandoned claim is never silently retried."""
import json
import os
from pathlib import Path


def claim_case(root, case, owner):
    assert len(case) == 2 and case.isdigit() and 1 <= int(case) <= 39
    folder = Path(root) / case
    try:
        folder.mkdir()
    except FileExistsError:
        return False
    # The directory is the atomic claim. Even a crash before this receipt is
    # committed leaves the case reserved for explicit recovery.
    with (folder / 'CLAIM.json').open('x') as f:
        json.dump(dict(owner, case_id=case), f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    return True


def candidates(order, completed, claimed, partial, reserved, ready):
    excluded = set(completed) | set(claimed) | set(partial) | set(reserved)
    return [case for case in order if case not in excluded and case in ready]

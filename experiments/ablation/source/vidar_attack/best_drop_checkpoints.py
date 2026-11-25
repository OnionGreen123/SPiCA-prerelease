"""Additional selection candidates for future fits; never changes their loss."""
from decimal import Decimal
import math
from pathlib import Path


def qualifies_best_drop(previous_best, new_best, minimum_drop=.01):
    """Compare to the best preserved checkpoint; the threshold is strict."""
    if not math.isfinite(minimum_drop) or minimum_drop <= 0:
        raise ValueError('Positive finite best-drop threshold required')
    if not math.isfinite(previous_best) or not math.isfinite(new_best):
        return False
    # Decimal representations avoid accepting an exact .01 change through
    # binary subtraction rounding: the user requires STRICTLY more than .01.
    return (new_best < previous_best and
            Decimal(str(previous_best)) - Decimal(str(new_best)) > Decimal(str(minimum_drop)))


def recorded_best_drop(previous_best, new_best):
    return float(Decimal(str(previous_best)) - Decimal(str(new_best)))


def candidate_directories(fit, selected):
    """Both historical cadence videos and additional best-drop videos."""
    fit = Path(fit)
    return sorted([*fit.glob('replay-update*'), *fit.glob('replay-best-drop-*')]) + [Path(selected)]


def candidate_checkpoint(fit, directory):
    """Resolve the exact state for either kind without guessing a cadence."""
    import json
    fit, directory = Path(fit), Path(directory)
    if directory.name == 'selected':
        return fit / 'best.pt', 'selected_final'
    if directory.name.startswith('replay-update'):
        cadence = int(directory.name.removeprefix('replay-update'))
        return fit / f'update{cadence:06d}.pt', cadence
    if directory.name.startswith('replay-best-drop-'):
        metadata = json.loads((directory / 'checkpoint-candidate.json').read_text())
        path = Path(metadata['checkpoint'])
        if path.parent.resolve() != fit.resolve() or not path.name.startswith('best-drop-'):
            raise ValueError('Best-drop candidate checkpoint escapes its fit')
        import hashlib
        if hashlib.sha256(path.read_bytes()).hexdigest() != metadata['checkpoint_sha256']:
            raise ValueError('Best-drop checkpoint bytes changed since replay')
        return path, metadata['selection_observed_at_update']
    raise ValueError('Unknown replay candidate directory')

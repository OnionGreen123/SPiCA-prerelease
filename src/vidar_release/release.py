"""Verify source identity independently of the working directory or Git status."""
import ast
import os
from pathlib import Path, PurePosixPath

from .config import ROOT, read, sha

IGNORED = {'external', 'models', 'runs', 'data', '.git', '.venv', '__pycache__', '.pytest_cache', 'build', 'dist', 'wandb'}


def safe_relative(name):
    """Manifest names are portable POSIX paths, never links or local drive paths."""
    if not isinstance(name, str) or not name or name == '.' or '\\' in name or ':' in name:
        raise ValueError(f'Invalid release path: {name!r}')
    path = PurePosixPath(name)
    if path.is_absolute() or path.as_posix() != name or any(p in ('.', '..') for p in path.parts):
        raise ValueError(f'Invalid release path: {name!r}')
    return path


def release_files():
    # Prune before traversal: external model/run trees may contain millions of files.
    for parent, directories, files in os.walk(ROOT, followlinks=False):
        directories[:] = sorted(d for d in directories
                                if d not in IGNORED and not d.endswith('.egg-info'))
        for name in directories + sorted(files):
            path = Path(parent) / name
            if path.is_symlink() or (hasattr(path, 'is_junction') and path.is_junction()):
                raise ValueError(f'Release links are not allowed: {path.relative_to(ROOT)}')
        for name in sorted(files):
            path = Path(parent) / name
            if path.suffix not in ('.pyc', '.pyo'):
                safe_relative(path.relative_to(ROOT).as_posix())
                yield path


def verify_release():
    if not __debug__:
        raise RuntimeError('Do not disable scientific assertions with Python -O')
    manifest = ROOT / 'provenance/release-files.json'
    expected = read(manifest)['files']
    for relative in expected:
        safe_relative(relative)
    actual = {p.relative_to(ROOT).as_posix(): sha(p) for p in release_files() if p != manifest}
    if actual != expected:
        missing = sorted(set(expected) - set(actual))
        extra = sorted(set(actual) - set(expected))
        changed = sorted(k for k in set(expected) & set(actual) if expected[k] != actual[k])
        raise ValueError(f'Release source differs: missing={missing}, extra={extra}, changed={changed}')
    for relative in expected:
        if relative.endswith('.py'):
            ast.parse((ROOT / relative).read_text(encoding='utf-8-sig'), filename=relative)
    return len(actual)

"""Import the shipped task families in the documented Python 3.10 simulator env."""
import importlib
import json
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    if sys.version_info[:2] != (3, 10):
        raise SystemExit('Use the Python 3.10 environment from docs/idm.md')
    errors = []
    families = []
    # Match prepare's portable runtime copy, with no repository root on sys.path.
    with tempfile.TemporaryDirectory() as temp:
        runtime = Path(temp) / 'runtime'
        shutil.copytree(ROOT / 'experiments/idm/runtime', runtime,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        sys.path.insert(0, str(runtime))
        for path in sorted((runtime / 'envs').glob('*.py')):
            if path.name.startswith('_'):
                continue
            name = 'envs.' + path.stem
            try:
                module = importlib.import_module(name)
                task = getattr(module, path.stem)
                from envs._base_task import Base_Task
                if not issubclass(task, Base_Task):
                    raise TypeError('Task must inherit Base_Task')
                if not Path(module.__file__).is_relative_to(runtime):
                    raise RuntimeError('Imported a different runtime')
                families.append(name)
            except Exception as exc:
                errors.append(f'{name}: {type(exc).__name__}: {exc}')
        if not families:
            errors.append('No task family imported')
        print(json.dumps(dict(passed=not errors, python=sys.version,
                              task_families=families, errors=errors), indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == '__main__':
    main()

# Contributing

Use `main` and make a focused change. Keep scientific behavior changes separate
from packaging, portability and documentation changes. Describe changed objectives,
seed sets, budgets, stopping rules or selection behavior explicitly; do not update
golden results solely to make a test pass.

## CPU development

Use Python 3.11 or 3.12 in a dedicated environment. GPU profiles have their own
protocol-specific dependency pins; these commands are for CPU contract tests.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements/cpu-test.txt
python -m pip install --no-deps --no-build-isolation -e .
python tools/test_cpu.py
python tools/test_experiments.py
```

An editable checkout or extracted source archive is required. A Python-only
wheel/sdist omits adjacent workers, protocol trees and provenance, so the build
backend rejects those distributions. Installation and tests never launch native
experiments or download model assets.

## Release maintenance

After reviewing changes, explicitly regenerate the source seal and inspect its
diff. A seal is a local inventory, not a signature or proof of trust. Store
experiment data under ignored `runs/`, `models/`, `data/` or outside the checkout.
Never reseal unreviewed downloaded source simply to bypass a failure.

```bash
python tools/seal_release.py
python tools/check_release.py
python tools/test_cpu.py
python tools/test_experiments.py
python tools/package_release.py --output dist/source.zip
git diff --check
git diff -- provenance/release-files.json
```

The archive is deterministic for the same source bytes and compression runtime.
Its `.sha256` sidecar supports transfer checks. Extract to a fresh directory and
run `tools/check_release.py` there before distribution. CI repeats source, CPU
and extracted-archive checks on Python 3.11/3.12; it does not test real weights.

Preserve upstream notices. Never commit weights, state tensors, private labels,
credentials or server access details. Contributions to original project code are
supplied under Apache-2.0; this does not change separate third-party terms.

"""Editable-only build: native workers and manifests require the full source tree."""
from setuptools import build_meta as _backend

build_editable = _backend.build_editable
get_requires_for_build_editable = _backend.get_requires_for_build_editable
prepare_metadata_for_build_editable = _backend.prepare_metadata_for_build_editable


def build_wheel(*args, **kwargs):
    raise RuntimeError('This project requires its source tree. Use pip install --no-deps -e . '
                       'from a checkout or the verified tools/package_release.py archive.')


def build_sdist(*args, **kwargs):
    raise RuntimeError('Use python tools/package_release.py --output dist/source.zip; '
                       'a Python-only sdist omits required native workers and protocol data.')


get_requires_for_build_wheel = _backend.get_requires_for_build_wheel
prepare_metadata_for_build_wheel = _backend.prepare_metadata_for_build_wheel

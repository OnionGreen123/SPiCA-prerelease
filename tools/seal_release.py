"""Explicit maintainer action: seal reviewed source, never downloads or runs models."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from vidar_release.config import sha
from vidar_release.release import release_files
from vidar_release.publication import check_payload, check_markdown_links


def main():
    manifest = ROOT / 'provenance/release-files.json'
    paths = sorted(p for p in release_files() if p != manifest)
    for path in paths:
        check_payload(path.relative_to(ROOT).as_posix(), path.read_bytes())
    check_markdown_links(ROOT, paths)
    record = {'schema': 'wm_release_files_v1',
              'files': {p.relative_to(ROOT).as_posix(): sha(p) for p in paths}}
    # Only an explicit invocation changes the seal. Launchers and tests never reseal.
    with manifest.open('w', encoding='utf-8', newline='\n') as stream:
        json.dump(record, stream, indent=2)
        stream.write('\n')
    print(f'Sealed {len(paths)} files. Review the manifest diff before committing.')


if __name__ == '__main__':
    main()

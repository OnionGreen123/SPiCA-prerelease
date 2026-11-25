"""Offline source and syntax gate; never loads models or initializes CUDA."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from vidar_release.release import verify_release
from vidar_release.release import release_files
from vidar_release.config import ROOT
from vidar_release.publication import check_payload, check_markdown_links

count = verify_release()
files = list(release_files())
for path in files:
    check_payload(path.relative_to(ROOT).as_posix(), path.read_bytes())
check_markdown_links(ROOT, files)
print(f'Verified {count} release files, Python syntax, payload signatures and relative documentation links.')

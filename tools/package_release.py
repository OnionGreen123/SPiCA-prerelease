"""Build a manifest-verified source archive, excluding all runtime and local state."""
import argparse
import hashlib
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from vidar_release.config import read
from vidar_release.release import verify_release
from vidar_release.publication import check_payload


def package(output):
    output = Path(output)
    verify_release()
    files = sorted([*read(ROOT/'provenance/release-files.json')['files'], 'provenance/release-files.json'])
    for relative in files:
        check_payload(relative, (ROOT / relative).read_bytes())
    sidecar = output.with_suffix(output.suffix + '.sha256')
    if output.exists() or sidecar.exists():
        raise FileExistsError('Preserve the existing archive/checksum; choose a new output path')
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, 'x', compression=zipfile.ZIP_DEFLATED) as archive:
        for relative in files:
            info = zipfile.ZipInfo('vidar-attack/' + relative, date_time=(1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, (ROOT / relative).read_bytes())
    with output.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    with sidecar.open('x', encoding='utf-8', newline='\n') as stream:
        stream.write(digest + '  ' + output.name + '\n')
    print(f'Packaged {len(files)} files; SHA256 {digest}')
    return digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    package(parser.parse_args().output)


if __name__ == '__main__': main()

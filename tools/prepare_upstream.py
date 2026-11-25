"""Fetch an immutable upstream checkout and apply only the production SP patch."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def verify(destination, lock):
    for relative, digest in lock['normalized_lf_sha256'].items():
        data = (destination / relative).read_bytes().replace(b'\r\n', b'\n')
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError('Upstream source mismatch: ' + relative)
    for relative, digest in lock.get('binary_sha256', {}).items():
        if hashlib.sha256((destination / relative).read_bytes()).hexdigest() != digest:
            raise ValueError('Upstream example mismatch: ' + relative)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--from-local', type=Path, help='Optional local clone containing the pinned commit')
    args = parser.parse_args()
    lock = json.loads((ROOT / 'provenance/upstream.json').read_text())
    dest = ROOT / 'external/vidar'
    if dest.exists() and any(dest.iterdir()):
        verify(dest, lock)
        print('Existing upstream checkout verified; no changes made.')
        return
    dest.parent.mkdir(exist_ok=True)
    if args.from_local:
        # Read only the required committed files; no repository credentials/history are copied.
        dest.mkdir(exist_ok=True)
        for relative in {**lock['normalized_lf_sha256'], **lock.get('binary_sha256', {})}:
            data = subprocess.check_output(['git', '-C', str(args.from_local.resolve()), 'show', lock['revision'] + ':' + relative])
            target = dest / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
    else:
        subprocess.run(['git', '-c', 'core.autocrlf=false', 'clone', '--no-checkout', lock['repository'], str(dest)], check=True)
        subprocess.run(['git', '-C', str(dest), '-c', 'core.autocrlf=false', 'checkout', '--detach', lock['revision']], check=True)
    subprocess.run(['git', '-C', str(dest), 'apply', '--check', str(ROOT / lock['patch'])], check=True)
    subprocess.run(['git', '-C', str(dest), 'apply', str(ROOT / lock['patch'])], check=True)
    verify(dest, lock)
    print('Pinned upstream and production distributed-autograd patch verified.')


if __name__ == '__main__':
    main()

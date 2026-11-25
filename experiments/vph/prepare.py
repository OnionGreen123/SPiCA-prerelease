"""Bind the frozen cohort to local assets. Never downloads or starts inference."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import sys
from campaign import HERE, REPO, checked_file, read, sha, verify_source, write


def source_bytes(path, digest):
    # Git checkouts may use CRLF. Only normalize line endings, never source text.
    data = Path(path).read_bytes().replace(b'\r\n', b'\n')
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f'Missing or changed native source: {path}')
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, required=True)
    parser.add_argument('--images', type=Path, required=True, help='NN/initial.png for all 39 cases')
    parser.add_argument('--models', type=Path, required=True)
    parser.add_argument('--vidar-source', type=Path, required=True, help='Authorized pinned ViDAR source checkout')
    args = parser.parse_args()
    seal = verify_source()
    root = args.workspace.resolve()
    if root.exists():
        raise FileExistsError('Use a new workspace; never overwrite experiment state')
    # Validate every input before creating a partial workspace.
    for row in read(HERE/'cases.json'):
        checked_file(args.images/row['case_id']/'initial.png', row['image_sha256'])
    for row in read(HERE/'models.json'):
        checked_file(args.models/row['folder']/row['filename'], row['sha256'])
    source = args.vidar_source.resolve()
    native = {name: source_bytes(source/name, digest)
              for name, digest in read(HERE/'runtime-files.json')['files'].items()}
    idm_digest = read(HERE.parent/'idm/protocol.json')['idm_model_sha256']
    idm_source = source_bytes(source/'server/idm.py', idm_digest)
    root.mkdir(parents=True)
    for name in read(HERE/'runtime-files.json')['files']:
        dest = root/'runtime'/name; dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(native[name])
    (root/'runtime/idm_model.py').write_bytes(idm_source)
    for folder in ('wan', 'wan/modules', 'wan/utils'):
        (root/'runtime'/folder/'__init__.py').write_text('# Isolated native imports.\n')
    rows = []
    for row in read(HERE/'cases.json'):
        cid = row['case_id']; cfg = read(HERE/row['config'])
        cfg.update(image=str((args.images/cid/'initial.png').resolve()),
                   model_root=str(args.models.resolve()), output_root=str(root/'vph'))
        write(root/'configs'/f'{cid}.json', cfg)
        recipe = read(HERE.parent/'idm'/row['recipe'])
        recipe['cases'][0]['reference_png'] = cfg['image']
        write(root/'recipes'/f'{cid}.json', recipe)
        rows.append(dict(row, config=str(root/'configs'/f'{cid}.json'),
                         config_sha256=sha(root/'configs'/f'{cid}.json'),
                         recipe=str(root/'recipes'/f'{cid}.json'),
                         recipe_sha256=sha(root/'recipes'/f'{cid}.json')))
    write(root/'QUEUE.json', rows)
    write(root/'BINDINGS.json', dict(source_seal=seal, models=str(args.models.resolve()),
          images=str(args.images.resolve()), vidar_source=str(source), idm_model=str(root/'runtime/idm_model.py'),
          queue_sha256=sha(root/'QUEUE.json')))
    print(f'Prepared {len(rows)} fixed cases at {root}; no experiment started.')


if __name__ == '__main__':
    main()

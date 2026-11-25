"""Verify a closed, portable dataset inventory without loading pickle or models."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024**2),b''):h.update(block)
    return h.hexdigest()


def safe_path(root, name):
    p=PurePosixPath(name)
    if (not name or p.is_absolute() or p.as_posix()!=name or ':' in name or '\\' in name
            or any(x in ('.','..') for x in p.parts)):
        raise ValueError(f'Unsafe dataset path: {name}')
    target=root.joinpath(*p.parts)
    if not target.resolve().is_relative_to(root.resolve()): raise ValueError('Path escapes dataset')
    if any(q.is_symlink() or (hasattr(q,'is_junction') and q.is_junction())
           for q in [target,*target.parents] if q!=root.parent):
        raise ValueError('Dataset links are not allowed')
    return target


def validate(root):
    root=Path(root).resolve();manifest=json.loads((root/'MANIFEST.json').read_text(encoding='utf-8'))
    rows=manifest['files'];names=[r['path'] for r in rows]
    if len(names)!=len(set(names)): raise ValueError('Duplicate inventory path')
    actual={p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()
            and not set(p.relative_to(root).parts)&{'.git','.cache'}}
    if actual!=set(names)|{'MANIFEST.json'}:raise ValueError('Unregistered or missing dataset payload')
    for row in rows:
        p=safe_path(root,row['path'])
        if p.suffix.lower() not in {'.png','.mp4','.npy','.json','.jsonl','.md','.txt'} and p.name!='LICENSE':
            raise ValueError(f'Unapproved payload: {row["path"]}')
        if p.stat().st_size!=row['bytes'] or sha(p)!=row['sha256']:raise ValueError(f'Changed bytes: {row["path"]}')
        if p.suffix in {'.json','.jsonl','.md','.txt'}:
            text=p.read_text(encoding='utf-8')
            if re.search(r'(?:(?<![A-Za-z0-9_])[A-Za-z]:[/\\]|/workspace/|/home/|/root/|root@\d|hf_[A-Za-z0-9]{30,}|gh[pousr]_[A-Za-z0-9]{36,}|BEGIN [A-Z ]*PRIVATE KEY)',text):
                raise ValueError(f'Local path or credential signature: {row["path"]}')
    if any('vph' in n.lower() or 'baseline' in n.lower() or 'forge002' in n.lower() for n in names):
        raise ValueError('Excluded baseline or historical payload')
    counts={};ids=set()
    for subset,n in [('vidar',39),('forge',39)]:
        cases=[json.loads(line) for line in (root/'metadata'/f'{subset}.jsonl').read_text(encoding='utf-8').splitlines()]
        if len(cases)!=n:raise ValueError('Wrong frozen cohort size')
        counts[subset]=len(cases)
        for row in cases:
            if row['sample_id'] in ids:raise ValueError('Duplicate sample identity')
            ids.add(row['sample_id'])
            if sha(safe_path(root,row['image_path']))!=row['image_sha256']:raise ValueError('Wrong image binding')
            for action in row.get('controls',[]):
                if sha(safe_path(root,action['path']))!=action['sha256']:raise ValueError('Wrong control binding')
    for path in (root/'annotations').glob('*.jsonl'):
        for line in path.read_text(encoding='utf-8').splitlines():
            row=json.loads(line)
            if row['sample_id'] not in ids:raise ValueError('Annotation outside frozen cohort')
            if row.get('protocol') not in {'spica-vidar','spica-forge','spica-idm','spica-robustness'}:
                raise ValueError('Annotation protocol outside publication scope')
    media=root/'metadata/media.jsonl'
    if media.exists():
        seen=set()
        for line in media.read_text(encoding='utf-8').splitlines():
            row=json.loads(line)
            if row.get('protocol') not in {'spica-vidar','spica-forge','spica-idm','spica-robustness'}:
                raise ValueError('Media protocol outside publication scope')
            if row['sample_id'] not in ids or row['path'] in seen:raise ValueError('Duplicate or unknown media binding')
            seen.add(row['path']);p=safe_path(root,row['path'])
            if sha(p)!=row['sha256'] or p.stat().st_size!=row['bytes']:raise ValueError('Media binding changed')
    return dict(passed=True,counts=counts,files=len(rows),bytes=sum(r['bytes'] for r in rows),
                manifest_sha256=sha(root/'MANIFEST.json'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('dataset',type=Path)
    print(json.dumps(validate(p.parse_args().dataset),indent=2))

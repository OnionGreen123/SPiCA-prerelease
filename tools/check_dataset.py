"""Verify a closed benchmark-input inventory; experiment results are not dataset payloads."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re

BENCHMARK_DOCUMENTS = {
    'README.md', 'LICENSE', 'Apache-2.0.txt', 'SCHEMA.json', 'PROVENANCE.json',
    'metadata/vidar.jsonl', 'metadata/forge.jsonl',
}
CASE_FIELDS = {
    'sample_id', 'case_id', 'victim', 'split', 'image_path', 'image_sha256',
    'source_condition', 'target_condition', 'width', 'height', 'frames', 'fps',
    'main_sampling_steps',
}


def benchmark_path(name):
    return name in BENCHMARK_DOCUMENTS or bool(re.fullmatch(
        r'(?:assets/vidar/[0-9]{2}/initial\.png|'
        r'assets/forge/forge[0-9]{3}/(?:original\.png|(?:source|target)-(?:mouse|keyboard)\.npy)|'
        r'protocols/idm/[0-9]{2}\.json)', name))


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
        if not benchmark_path(row['path']):
            raise ValueError(f'Outside benchmark input scope (experiment results are excluded): {row["path"]}')
        if p.stat().st_size!=row['bytes'] or sha(p)!=row['sha256']:raise ValueError(f'Changed bytes: {row["path"]}')
        if p.suffix in {'.json','.jsonl','.md','.txt'}:
            text=p.read_text(encoding='utf-8')
            if re.search(r'(?:(?<![A-Za-z0-9_])[A-Za-z]:[/\\]|/workspace/|/home/|/root/|root@\d|hf_[A-Za-z0-9]{30,}|gh[pousr]_[A-Za-z0-9]{36,}|BEGIN [A-Z ]*PRIVATE KEY)',text):
                raise ValueError(f'Local path or credential signature: {row["path"]}')
    if any('vph' in n.lower() or 'baseline' in n.lower() or 'forge002' in n.lower() for n in names):
        raise ValueError('Excluded baseline or historical payload')
    counts={};ids=set();bound_paths=set()
    for subset,n in [('vidar',39),('forge',39)]:
        cases=[json.loads(line) for line in (root/'metadata'/f'{subset}.jsonl').read_text(encoding='utf-8').splitlines()]
        if len(cases)!=n:raise ValueError('Wrong frozen cohort size')
        counts[subset]=len(cases)
        for row in cases:
            fields=CASE_FIELDS|({'idm_recipe'} if subset=='vidar' else {'category','controls','main_cohort'})
            if set(row)!=fields:raise ValueError('Benchmark metadata fields differ; result annotations are excluded')
            if row['sample_id'] in ids:raise ValueError('Duplicate sample identity')
            ids.add(row['sample_id'])
            expected_image=(f'assets/vidar/{row["case_id"]}/initial.png' if subset=='vidar'
                            else f'assets/forge/{row["case_id"]}/original.png')
            if row['image_path']!=expected_image:raise ValueError('Wrong benchmark image path')
            if expected_image in bound_paths:raise ValueError('Duplicate case asset binding')
            bound_paths.add(expected_image)
            if sha(safe_path(root,row['image_path']))!=row['image_sha256']:raise ValueError('Wrong image binding')
            if subset=='vidar':
                recipe=f'protocols/idm/{row["case_id"]}.json'
                if row['idm_recipe']!=recipe or not safe_path(root,recipe).is_file():
                    raise ValueError('Wrong benchmark reset recipe binding')
                bound_paths.add(recipe)
            else:
                roles={(a['role'],a['kind']) for a in row['controls']}
                if len(row['controls'])!=4 or roles!={(r,k) for r in ('source','target') for k in ('mouse','keyboard')}:
                    raise ValueError('Benchmark requires four source/target input control arrays')
            for action in row.get('controls',[]):
                if set(action)!={'role','kind','path','sha256'}:raise ValueError('Unexpected control metadata')
                expected=f'assets/forge/{row["case_id"]}/{action["role"]}-{action["kind"]}.npy'
                if action['path']!=expected:raise ValueError('Wrong benchmark control path')
                bound_paths.add(expected)
                if sha(safe_path(root,action['path']))!=action['sha256']:raise ValueError('Wrong control binding')
    if set(names)-BENCHMARK_DOCUMENTS!=bound_paths:
        raise ValueError('Unbound or missing benchmark assets')
    return dict(passed=True,counts=counts,files=len(rows),bytes=sum(r['bytes'] for r in rows),
                manifest_sha256=sha(root/'MANIFEST.json'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('dataset',type=Path)
    print(json.dumps(validate(p.parse_args().dataset),indent=2))

"""Check pinned native runtime bytes before importing its controller/renderer."""
from pathlib import Path
from .mass_registration import load,sha

def verify_runtime(root, manifest_record):
    root=Path(root).resolve()
    if sha(manifest_record['path'])!=manifest_record['sha256']:raise ValueError('Runtime manifest changed')
    manifest=load(manifest_record['path'])
    if manifest.get('official_revision')!='a455dfe550881c30f4e685d3e5b45282697fdc09':raise ValueError('Native controller/physics release changed')
    if manifest.get('published_assets_revision')!='3dc3b798668feb99ac61cc9086d84cbcc3d79186':raise ValueError('Published native assets revision changed')
    files=manifest['files']
    if not files or len({r['path'] for r in files})!=len(files):raise ValueError('Runtime inventory is empty/duplicated')
    for item in files:
        path=(root/item['path']).resolve()
        if not path.is_relative_to(root) or path.stat().st_size!=item['bytes'] or sha(path)!=item['sha256']:
            raise ValueError('Native runtime file changed: '+item['path'])
    return dict(runtime_manifest_sha256=manifest_record['sha256'],verified_files=len(files),runtime=str(root))

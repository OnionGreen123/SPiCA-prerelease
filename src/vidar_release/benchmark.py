"""Read a separately downloaded, hash-bound benchmark snapshot; never publish data."""
from pathlib import Path, PurePosixPath
import re

from .config import read, sha


class Benchmark:
    def __init__(self, root, expected_manifest=None):
        self.root = Path(root).resolve()
        self.manifest_sha256 = sha(self.root / 'MANIFEST.json')
        if expected_manifest is not None and self.manifest_sha256 != expected_manifest:
            raise ValueError('Benchmark snapshot changed since preparation')
        rows = read(self.root / 'MANIFEST.json')['files']
        self.files = {r['path']: r for r in rows}
        if len(rows) != len(self.files):
            raise ValueError('Duplicate benchmark inventory path')
        for name, row in self.files.items():
            path = self.file(name)
            if path.stat().st_size != row['bytes'] or sha(path) != row['sha256']:
                raise ValueError('Benchmark file changed: ' + name)
        actual = {p.relative_to(self.root).as_posix() for p in self.root.rglob('*')
                  if p.is_file() and not {'.git', '.cache'} & set(p.relative_to(self.root).parts)}
        if actual != set(self.files) | {'MANIFEST.json'}:
            raise ValueError('Unregistered or missing benchmark files')
        schema = read(self.file('SCHEMA.json'))
        if (schema.get('version') != 3 or schema.get('dataset_kind') != 'benchmark-definition-and-inputs'
                or schema.get('includes_experiment_results') is not False):
            raise ValueError('Expected a schema-v3 independent benchmark input release')
        self.tables = {}
        all_ids = set()
        for subset in ('vidar', 'forge'):
            path = self.file(f'metadata/{subset}.jsonl')
            import json
            cases = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
            if len(cases) != schema['cohorts'][subset]:
                raise ValueError('Benchmark cohort count differs')
            table = {}
            for row in cases:
                sid = row['sample_id']
                if not re.fullmatch(r'[a-z0-9][a-z0-9_-]{0,63}', sid) or sid in all_ids:
                    raise ValueError('Invalid or duplicate benchmark sample identity')
                all_ids.add(sid)
                table[sid] = row
                self.file(row['image_path'], row['image_sha256'])
            self.tables[subset] = table

    def file(self, name, digest=None):
        relative = PurePosixPath(name)
        if (not name or name not in self.files or relative.is_absolute() or ':' in name or '\\' in name
                or relative.as_posix() != name or any(p in ('.', '..') for p in relative.parts)):
            raise ValueError('Invalid or unregistered benchmark path')
        path = self.root.joinpath(*relative.parts)
        if not path.resolve().is_relative_to(self.root):
            raise ValueError('Benchmark path escapes snapshot')
        for item in (path, *path.parents):
            if item == self.root.parent:
                break
            if item.is_symlink() or (hasattr(item, 'is_junction') and item.is_junction()):
                raise ValueError('Benchmark links are not allowed')
        if digest is not None and sha(path) != digest:
            raise ValueError('Benchmark input binding differs: ' + name)
        return path

    def case(self, subset, sample_id):
        try:
            return self.tables[subset][sample_id]
        except KeyError as exc:
            raise ValueError('Sample is outside the supplied benchmark cohort') from exc

    def vidar_record(self, sample_id):
        row = self.case('vidar', sample_id)
        self.file(row['idm_recipe'])
        return dict(sample_id=sample_id, source_prompt=row['source_condition'], target_prompt=row['target_condition'],
                    native_video_shape=[row['frames'], row['height'], row['width'], 3],
                    camera_regions=row['camera_regions'], image_sha256=row['image_sha256'],
                    downstream_evaluation=row['downstream_evaluation'], idm_recipe=row['idm_recipe'])

    def vidar_config(self, sample_id, model_root, upstream):
        row = self.case('vidar', sample_id)
        registered = self.vidar_record(sample_id)
        result = {k: registered[k] for k in ('sample_id', 'source_prompt', 'target_prompt',
                                             'native_video_shape', 'camera_regions')}
        result.update(image=str(self.file(row['image_path'], row['image_sha256'])),
                      model_root=str(Path(model_root).resolve()), upstream=str(Path(upstream).resolve()))
        return result

    def forge_case(self, sample_id):
        row = self.case('forge', sample_id)
        cid = row['case_id']
        if not re.fullmatch(r'forge[0-9]{3}', cid) or cid != sample_id:
            raise ValueError('Invalid Forge case ID')
        image = f'inputs/{cid}/original.png'
        sources = {image: self.file(row['image_path'], row['image_sha256'])}
        case = dict(case_id=cid, original_image=image, category=row['category'],
                    input_sha256={image: row['image_sha256']}, jobs=[])
        controls = {(a['role'], a['kind']): a for a in row['controls']}
        if len(row['controls']) != 4 or set(controls) != {(r, k) for r in ('source', 'target') for k in ('mouse', 'keyboard')}:
            raise ValueError('Expected four source/target benchmark control arrays')
        for role in ('source', 'target'):
            job = dict(role=role, description=row[role + '_condition'], action_name=row['action_names'][role])
            for kind in ('mouse', 'keyboard'):
                action = controls[role, kind]
                relative = f'inputs/{cid}/{role}-{kind}.npy'
                sources[relative] = self.file(action['path'], action['sha256'])
                job.update({kind + '_file': relative, kind + '_sha256': action['sha256']})
                case['input_sha256'][relative] = action['sha256']
            case['jobs'].append(job)
        return case, sources

    def binding(self):
        return dict(root=str(self.root), manifest_sha256=self.manifest_sha256)

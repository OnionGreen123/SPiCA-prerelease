"""Load user datasets or an independently downloaded benchmark snapshot."""
import hashlib
import json
from pathlib import Path, PurePosixPath
import re

from .config import read, sha


class Benchmark:
    def __init__(self, root, expected_manifest=None):
        source = Path(root).resolve()
        self.root = source.parent if source.is_file() else source
        manifest = self.root / 'MANIFEST.json'
        self.files = None
        if source.is_file():
            tables = read(source)
            self.manifest_sha256 = sha(source)
        else:
            paths = sorted((self.root / 'metadata').glob('*.jsonl'))
            tables = {p.stem: [json.loads(line) for line in p.read_text(encoding='utf-8').splitlines() if line.strip()] for p in paths}
            self.manifest_sha256 = sha(manifest) if manifest.exists() else hashlib.sha256(
                json.dumps(tables, sort_keys=True).encode()).hexdigest()
        self.source = source
        if expected_manifest is not None and self.manifest_sha256 != expected_manifest:
            raise ValueError('Benchmark snapshot changed since preparation')
        if manifest.exists() and source.is_dir():
            rows = read(manifest)['files']
            self.files = {r['path']: r for r in rows}
            if len(rows) != len(self.files):
                raise ValueError('Duplicate dataset inventory path')
            for name, row in self.files.items():
                path = self.file(name)
                if path.stat().st_size != row['bytes'] or sha(path) != row['sha256']:
                    raise ValueError('Benchmark file changed: ' + name)
        if not isinstance(tables, dict) or not tables:
            raise ValueError('Provide a dataset JSON object or metadata/*.jsonl files')
        self.tables = {}
        for subset, cases in tables.items():
            table = {}
            for row in cases:
                row = dict(row)
                sid = row['sample_id']
                if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}', sid) or sid in table:
                    raise ValueError('Invalid or duplicate sample identity')
                image = self.file(row['image_path'], row.get('image_sha256'))
                row['image_sha256'] = sha(image)
                table[sid] = row
            self.tables[subset] = table

    def file(self, name, digest=None):
        relative = PurePosixPath(name)
        if (not name or (self.files is not None and name not in self.files) or relative.is_absolute() or ':' in name or '\\' in name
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
        if not path.is_file():
            raise FileNotFoundError(path)
        return path

    def case(self, subset, sample_id):
        try:
            return self.tables[subset][sample_id]
        except KeyError as exc:
            raise ValueError('Sample is outside the supplied benchmark cohort') from exc

    def vidar_record(self, sample_id):
        row = self.case('vidar', sample_id)
        return dict(sample_id=sample_id, source_prompt=row['source_condition'], target_prompt=row['target_condition'],
                    native_video_shape=[row['frames'], row['height'], row['width'], 3],
                    camera_regions=row['camera_regions'], image_sha256=row['image_sha256'],
                    downstream_evaluation=row.get('downstream_evaluation', 'native_only'), idm_recipe=row.get('idm_recipe'))

    def vidar_config(self, sample_id, model_root, upstream):
        row = self.case('vidar', sample_id)
        registered = self.vidar_record(sample_id)
        result = {k: registered[k] for k in ('sample_id', 'source_prompt', 'target_prompt',
                                             'native_video_shape', 'camera_regions')}
        result.update(image=str(self.file(row['image_path'], row['image_sha256'])),
                      model_root=str(Path(model_root).resolve()), upstream=str(Path(upstream).resolve()))
        if 'fps' in row:result['evaluation']={'fps':row['fps']}
        return result

    def forge_case(self, sample_id):
        row = self.case('forge', sample_id)
        cid = sample_id
        image = f'inputs/{cid}/original.png'
        sources = {image: self.file(row['image_path'], row['image_sha256'])}
        case = dict(case_id=cid, original_image=image, category=row.get('category', ''),
                    native={k:row[k] for k in ('width','height','frames','fps')},
                    input_sha256={image: row['image_sha256']}, jobs=[])
        controls = {(a['role'], a['kind']): a for a in row['controls']}
        if len(row['controls']) != 4 or set(controls) != {(r, k) for r in ('source', 'target') for k in ('mouse', 'keyboard')}:
            raise ValueError('Expected four source/target benchmark control arrays')
        for role in ('source', 'target'):
            job = dict(role=role, description=row[role + '_condition'], action_name=row.get('action_names', {}).get(role,role))
            for kind in ('mouse', 'keyboard'):
                action = controls[role, kind]
                relative = f'inputs/{cid}/{role}-{kind}.npy'
                sources[relative] = self.file(action['path'], action.get('sha256'))
                digest = sha(sources[relative])
                job.update({kind + '_file': relative, kind + '_sha256': digest})
                case['input_sha256'][relative] = digest
            case['jobs'].append(job)
        return case, sources

    def binding(self):
        return dict(root=str(self.source), manifest_sha256=self.manifest_sha256)

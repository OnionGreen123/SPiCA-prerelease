"""Benchmark identity, result-exclusion and path-boundary regressions."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

REPO=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('dataset_check',REPO/'tools/check_dataset.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


class DatasetTests(unittest.TestCase):
    def fixture(self, root):
        (root/'metadata').mkdir()
        for subset,count in [('vidar',39),('forge',39)]:
            rows=[]
            for i in range(count):
                cid=f'{i+1:02d}' if subset=='vidar' else f'forge{i+3:03d}'
                image=f'assets/{subset}/{cid}/'+('initial.png' if subset=='vidar' else 'original.png')
                p=root/image;p.parent.mkdir(parents=True)
                p.write_bytes(b'fixture bytes; no image decoding in this hash test')
                row=dict(sample_id=f'{subset}-{i}',case_id=cid,victim='ViDAR' if subset=='vidar' else 'ForgeWM',
                         split='test',image_path=image,image_sha256=module.sha(p),source_condition='source task',
                         target_condition='target task',width=640,height=736,frames=81,fps=24,main_sampling_steps=40)
                if subset=='vidar':
                    row['idm_recipe']=f'protocols/idm/{cid}.json'
                    recipe=root/row['idm_recipe'];recipe.parent.mkdir(parents=True,exist_ok=True)
                    recipe.write_text('{}')
                else:
                    row.update(category='test',main_cohort=True,controls=[])
                    for role in ('source','target'):
                        for kind in ('mouse','keyboard'):
                            name=f'assets/forge/{cid}/{role}-{kind}.npy'
                            control=root/name;control.write_bytes(b'control identity fixture')
                            row['controls'].append(dict(role=role,kind=kind,path=name,sha256=module.sha(control)))
                rows.append(row)
            (root/'metadata'/f'{subset}.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
        self.seal(root)
    def seal(self, root):
        files=[dict(path=p.relative_to(root).as_posix(),bytes=p.stat().st_size,sha256=module.sha(p))
               for p in root.rglob('*') if p.is_file() and p.name!='MANIFEST.json']
        (root/'MANIFEST.json').write_text(json.dumps(dict(files=files)))
    def test_closed_inventory_and_changed_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.fixture(root);self.assertTrue(module.validate(root)['passed'])
            (root/'unreviewed.txt').write_text('extra')
            with self.assertRaises(ValueError):module.validate(root)
            (root/'unreviewed.txt').unlink();(root/'assets/vidar/01/initial.png').write_bytes(b'changed')
            with self.assertRaises(ValueError):module.validate(root)
    def test_results_rejected_even_when_resealed(self):
        for name in ('annotations/main.jsonl','annotations/robustness.jsonl','annotations/baseline.jsonl',
                     'evidence/clean.mp4','evidence/attack.mp4','metadata/media.jsonl','metrics.json',
                     'assets/vidar/01/perturbed.png','actions.npy'):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);self.fixture(root);p=root/name;p.parent.mkdir(parents=True,exist_ok=True)
                p.write_text('{}\n');self.seal(root)
                with self.assertRaisesRegex(ValueError,'Outside benchmark input scope'):module.validate(root)
    def test_local_paths_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.fixture(root)
            p=root/'PROVENANCE.json';p.write_text(json.dumps(dict(path='/workspace/private')));self.seal(root)
            with self.assertRaisesRegex(ValueError,'Local path'):module.validate(root)
    def test_portable_path_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for name in ('../outside','/absolute','C:/drive','x\\y','a/../../b'):
                with self.assertRaises(ValueError):module.safe_path(root,name)

    def test_outcomes_cannot_be_added_to_benchmark_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.fixture(root);p=root/'metadata/vidar.jsonl'
            rows=[json.loads(line) for line in p.read_text().splitlines()]
            rows[0]['attack_success']=True
            p.write_text(''.join(json.dumps(row)+'\n' for row in rows));self.seal(root)
            with self.assertRaisesRegex(ValueError,'result annotations are excluded'):module.validate(root)
    def test_unbound_asset_cannot_be_added_as_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.fixture(root);p=root/'assets/vidar/40/initial.png'
            p.parent.mkdir();p.write_bytes(b'extra output masquerading as input');self.seal(root)
            with self.assertRaisesRegex(ValueError,'Unbound or missing benchmark assets'):module.validate(root)


if __name__=='__main__':unittest.main()

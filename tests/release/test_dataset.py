"""Closed inventory, media identity and path-boundary regressions."""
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
        (root/'metadata').mkdir();(root/'image.png').write_bytes(b'fixture bytes; no image decoding in this hash test')
        for subset,count in [('vidar',39),('forge',39)]:
            rows=[dict(sample_id=f'{subset}-{i}',image_path='image.png',image_sha256=module.sha(root/'image.png')) for i in range(count)]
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
            (root/'unreviewed.txt').unlink();(root/'image.png').write_bytes(b'changed')
            with self.assertRaises(ValueError):module.validate(root)
    def test_cross_sample_annotation_and_local_paths_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.fixture(root);(root/'annotations').mkdir()
            p=root/'annotations/a.jsonl';p.write_text(json.dumps(dict(sample_id='outside'))+'\n');self.seal(root)
            with self.assertRaises(ValueError):module.validate(root)
            p.write_text(json.dumps(dict(sample_id='vidar-0',path='/workspace/private'))+'\n');self.seal(root)
            with self.assertRaises(ValueError):module.validate(root)
    def test_portable_path_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for name in ('../outside','/absolute','C:/drive','x\\y','a/../../b'):
                with self.assertRaises(ValueError):module.safe_path(root,name)

    def test_excluded_baseline_cannot_be_resealed_into_main_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.fixture(root);(root/'annotations').mkdir()
            p=root/'annotations/review.jsonl'
            p.write_text(json.dumps(dict(sample_id='vidar-0',protocol='vph-vidar'))+'\n');self.seal(root)
            with self.assertRaisesRegex(ValueError,'publication scope'):module.validate(root)


if __name__=='__main__':unittest.main()

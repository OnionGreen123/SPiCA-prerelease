import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from vidar_release import release
from vidar_release.config import ROOT, sha
from vidar_release.publication import check_payload, check_markdown_links


class PublicationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_manifest_paths_cannot_escape_or_use_windows_aliases(self):
        for path in ('../outside.py', '/outside.py', 'C:/outside.py', 'src\\x.py',
                     'src//x.py', './x.py', 'src/../x.py', ''):
            with self.subTest(path=path), self.assertRaises(ValueError):
                release.safe_relative(path)
        self.assertEqual(str(release.safe_relative('src/a.py')), 'src/a.py')

    def test_modified_extra_missing_files_and_unsealed_changes_fail(self):
        (self.root / 'provenance').mkdir()
        source = self.root / 'example.py'; source.write_text('x = 1\n')
        manifest = self.root / 'provenance/release-files.json'
        manifest.write_text(json.dumps({'files': {'example.py': sha(source)}}))
        with patch.object(release, 'ROOT', self.root):
            self.assertEqual(release.verify_release(), 1)
            source.write_text('x = 2\n')
            with self.assertRaisesRegex(ValueError, 'changed'): release.verify_release()
            source.write_text('x = 1\n')
            extra = self.root / 'extra.py'; extra.write_text('x = 3\n')
            with self.assertRaisesRegex(ValueError, 'extra'): release.verify_release()
            extra.unlink(); source.unlink()
            with self.assertRaisesRegex(ValueError, 'missing'): release.verify_release()

    def test_ignored_model_trees_are_pruned_before_descent(self):
        (self.root / 'models').mkdir(); (self.root / 'models/large.pt').write_bytes(b'fixture')
        (self.root / 'visible.py').write_text('x = 1\n')
        visited = []
        walk = os.walk
        def observed(*args, **kwargs):
            for item in walk(*args, **kwargs):
                visited.append(Path(item[0])); yield item
        with patch.object(release, 'ROOT', self.root), patch.object(release.os, 'walk', observed):
            self.assertEqual([p.name for p in release.release_files()], ['visible.py'])
        self.assertEqual(visited, [self.root])

    def test_release_rejects_symlinks(self):
        target = self.root / 'source.py'; target.write_text('x = 1\n')
        try: (self.root / 'linked.py').symlink_to(target)
        except OSError: self.skipTest('Symlink creation requires OS privilege')
        with patch.object(release, 'ROOT', self.root), self.assertRaisesRegex(ValueError, 'links'):
            list(release.release_files())

    def test_credentials_and_unregistered_payloads_fail_without_echo(self):
        token = b'gh' + b'p_' + b'A' * 36
        with self.assertRaisesRegex(ValueError, 'content suppressed') as caught:
            check_payload('config.json', token)
        self.assertNotIn(token.decode(), str(caught.exception))
        for path in ('.env', '.env.production', 'checkpoint.pt', 'state.npz', 'data.npy', 'id_rsa'):
            with self.subTest(path=path), self.assertRaises(ValueError): check_payload(path, b'x')
        for path in ('experiments/forge/package/inputs/forge001/source-mouse.npy','configs/benchmark-inputs.json',
                     'experiments/idm/recipes/01.json','dataset/README.md'):
            with self.subTest(path=path), self.assertRaises(ValueError):check_payload(path,b'fixture')
        check_payload('source.py', b'import os\nkey = os.environ.get("TOKEN")\n')

    def test_relative_documentation_links(self):
        readme = self.root / 'README.md'
        readme.write_text('[guide](missing.md)\n')
        with self.assertRaisesRegex(ValueError, 'Broken relative link'):
            check_markdown_links(self.root, [readme])
        (self.root / 'missing.md').write_text('# Guide\n')
        check_markdown_links(self.root, [readme])

    def test_archives_are_reproducible_and_preserve_existing_outputs(self):
        spec = importlib.util.spec_from_file_location('release_packager', ROOT / 'tools/package_release.py')
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        tree = self.root / 'tree'; (tree / 'provenance').mkdir(parents=True)
        source = tree / 'README.md'; source.write_bytes(b'# Fixture\n')
        (tree / 'provenance/release-files.json').write_text(json.dumps({'files': {'README.md': sha(source)}}))
        first = self.root / 'one/source.zip'; second = self.root / 'two/source.zip'
        with patch.object(module, 'ROOT', tree), patch.object(release, 'ROOT', tree):
            a = module.package(first)
            os.utime(source, (1_700_000_000, 1_700_000_000))
            b = module.package(second)
            self.assertEqual(a, b)
            self.assertEqual(first.with_suffix('.zip.sha256').read_bytes(), (a + '  source.zip\n').encode())
            with self.assertRaises(FileExistsError): module.package(first)
        with zipfile.ZipFile(first) as archive:
            self.assertEqual(archive.read('vidar-attack/README.md'), b'# Fixture\n')
            self.assertEqual(len(archive.namelist()), 2)


if __name__ == '__main__': unittest.main()

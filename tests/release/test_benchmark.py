import json
from pathlib import Path
import sys
import tempfile
import unittest

from vidar_release.benchmark import Benchmark
from vidar_release import cli
from vidar_release.config import read,sha
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'fixtures'))
from benchmark_fixture import fixture,seal


class BenchmarkTests(unittest.TestCase):
    def test_external_snapshot_config_and_prepared_binding(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);data=Benchmark(fixture(root/'benchmark'))
            config=data.vidar_config('synthetic-arm-swap',root/'models',root/'upstream')
            path=root/'config.json';path.write_text(json.dumps(config))
            cli.prepare(path,root/'run',benchmark=data.binding())
            run=read(root/'run/RUN.json')
            self.assertEqual(run['benchmark'],data.binding())
            self.assertTrue(Path(run['config']['image']).is_relative_to(data.root))
            self.assertEqual(run['input_sha256'],sha(run['config']['image']))

    def test_tampering_extra_payload_and_changed_revision_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root=fixture(Path(temp)/'data');data=Benchmark(root)
            p=root/'assets/forge/forge999/source-mouse.npy';original=p.read_bytes();p.write_bytes(b'tampered')
            with self.assertRaisesRegex(ValueError,'file changed'):Benchmark(root)
            p.write_bytes(original);extra=root/'result.json';extra.write_text('{}')
            with self.assertRaisesRegex(ValueError,'Unregistered'):Benchmark(root)
            extra.unlink();schema=root/'SCHEMA.json';schema.write_text(schema.read_text()+'\n');seal(root)
            with self.assertRaisesRegex(ValueError,'snapshot changed'):Benchmark(root,data.manifest_sha256)

    def test_unknown_cases_bad_control_binding_and_traversal(self):
        with tempfile.TemporaryDirectory() as temp:
            root=fixture(Path(temp)/'data');data=Benchmark(root)
            with self.assertRaisesRegex(ValueError,'outside'):data.case('forge','forge998')
            for name in ('../outside','C:/file','/absolute','a\\b'):
                with self.assertRaises(ValueError):data.file(name)
            case,sources=data.forge_case('forge999')
            self.assertEqual(len(sources),5)
            self.assertEqual({j['role'] for j in case['jobs']},{'source','target'})
            data.tables['forge']['forge999']['controls'][0]['sha256']='0'*64
            with self.assertRaisesRegex(ValueError,'input binding differs'):data.forge_case('forge999')


if __name__=='__main__':unittest.main()

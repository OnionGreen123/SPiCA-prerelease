import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
import signal
from unittest.mock import patch
import numpy as np
ROOT=Path(__file__).resolve().parents[2];F=ROOT/'experiments/forge'
sys.path.insert(0,str(F/'package/code'))
import campaign_runtime as runtime
sys.path.insert(0,str(ROOT/'src'))
spec=importlib.util.spec_from_file_location('forge_public_launcher',F/'launch.py')
launcher=importlib.util.module_from_spec(spec);spec.loader.exec_module(launcher)
sys.path.insert(0,str(ROOT/'tests/fixtures'))
from benchmark_fixture import fixture

class ForgeTests(unittest.TestCase):
    def test_interruption_reaps_worker_and_records_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);package=root/'package';package.mkdir()
            (package/'SOURCE_MANIFEST.json').write_text('{}')
            (root/'RUN.json').write_text(json.dumps({'case_id':'forge001',
                'package_sha256':runtime.sha(package/'SOURCE_MANIFEST.json'),
                'release_sha256':runtime.sha(ROOT/'provenance/release-files.json')}))
            class Child:
                pid=12345
                calls=0
                def wait(self,timeout=None):
                    self.calls+=1
                    if self.calls==1:raise KeyboardInterrupt()
                    return -15
            from vidar_release import processes
            with patch.object(launcher.sys,'argv',['launch','run','--run',str(root),'--model-root',str(root/'models'),'--gpu-uuid','GPU-fixture']), patch.object(launcher.sys,'platform','linux'), patch.object(launcher,'check_weights'), patch('vidar_release.release.verify_release'), patch.object(launcher.shutil,'disk_usage',return_value=type('Space',(),{'free':70*2**30})()), patch.object(launcher.subprocess,'Popen',return_value=Child()) as popen, patch.object(processes.os,'killpg',create=True) as kill:
                with self.assertRaisesRegex(RuntimeError,'Incomplete attempt'):launcher.main()
            self.assertTrue(popen.call_args.kwargs['start_new_session'])
            kill.assert_called_once_with(12345,signal.SIGTERM)
            record=json.loads((root/'EXIT.json').read_text())
            self.assertEqual(record['exit_code'],-15)
            self.assertFalse(record['scientific_complete'])
            self.assertFalse(record['automatic_retry'])
            self.assertIn('KeyboardInterrupt',record['error'])

    def test_external_benchmark_actions_are_bound_in_prepared_package(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);data=fixture(root/'benchmark')
            def cpu_check(command,**kwargs):Path(command[-1]).write_text('{"passed":true}')
            with patch.object(launcher.subprocess,'run',side_effect=cpu_check):
                launcher.prepare('forge999',data,root/'run')
            package=root/'run/package';case=json.loads((package/'cases/forge999.json').read_text())
            self.assertEqual(json.loads((root/'run/RUN.json').read_text())['benchmark']['manifest_sha256'],runtime.sha(data/'MANIFEST.json'))
            self.assertEqual({j['role'] for j in case['jobs']},{'source','target'})
            for job in case['jobs']:
                for kind in ('mouse','keyboard'):
                    rel=job[kind+'_file'];p=package/rel
                    self.assertEqual(runtime.sha(p),job[kind+'_sha256'])
                    self.assertEqual(runtime.sha(p),case['input_sha256'][rel])
                    a=np.load(p,allow_pickle=False);self.assertTrue(np.isfinite(a).all())

    def test_package_rejects_tamper_and_extra_imports(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);p=root/'module.py';p.write_text('value=1\n')
            (root/'SOURCE_MANIFEST.json').write_text(json.dumps({'module.py':runtime.sha(p)}))
            with patch.object(runtime,'PACKAGE',root):
                runtime.verify_package();(root/'extra.py').write_text('value=2\n')
                with self.assertRaises(AssertionError):runtime.verify_package()
                (root/'extra.py').unlink();p.write_text('value=3\n')
                with self.assertRaises(AssertionError):runtime.verify_package()

if __name__=='__main__':unittest.main(verbosity=2)

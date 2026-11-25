import copy
import json
import os
from pathlib import Path
import runpy
import signal
import sys
import tempfile
import unittest
from unittest.mock import patch

from vidar_release import cli
from vidar_release.config import ROOT, checked_run, load_config, sha, positive_seconds
from vidar_release.evaluate import frozen_inputs, tasks


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.image = self.root / 'image.png'
        self.image.write_bytes(b'fixture image identity')
        self.config = dict(sample_id='fixture', image='image.png', source_prompt='source', target_prompt='target',
                           model_root='models', upstream='upstream', native_video_shape=[81,736,640,3],
                           camera_regions={'rear':[0,0,640,480], 'left_wrist':[0,480,320,736], 'right_wrist':[320,480,640,736]})
        self.path = self.root / 'config.json'
        self.save(self.path, self.config)

    def save(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))

    def prepared(self):
        run = self.root / 'run'
        cli.prepare(self.path, run)
        return run

    def test_relative_paths_and_exact_horizon(self):
        self.assertEqual(load_config(self.path)['image'], str(self.image.resolve()))
        self.config['native_video_shape'][0] = 9
        self.save(self.path, self.config)
        with self.assertRaises(ValueError): load_config(self.path)

    def test_public_interface_only_exposes_main_protocol(self):
        with self.assertRaises(SystemExit):cli.main(['baseline','--run','unused'])
        self.assertEqual(len(tasks()),36)
        self.assertEqual({role for seed,role in tasks()},{'clean_source','native_target','feature_best'})

    def test_tampered_input_and_plan_rejected(self):
        run = self.prepared()
        checked_run(run)
        original = self.image.read_bytes()
        self.image.write_bytes(b'changed')
        with self.assertRaises(ValueError): checked_run(run)
        self.image.write_bytes(original)
        (run / 'stage1-reference.json').write_text('{}')
        with self.assertRaises(ValueError): checked_run(run)

    def test_attack_plan_parses_in_actual_worker_and_keeps_adapter(self):
        run = self.prepared()
        import vidar_attack.mass_registration as registration
        from h200_runtime.bootstrap import route_training_command
        plan = json.loads((run / 'registered-sample-plan.json').read_text())
        self.assertEqual(len(plan['model_file_hashes']), 6)
        command = registration.training_command(sys.executable, ROOT / 'src', run / 'registered-sample-plan.json', run)
        routed = route_training_command(command)
        self.assertIn(str(ROOT / 'src/scripts/h200_rank_bootstrap.py'), routed)
        namespace = runpy.run_path(str(ROOT / 'src/scripts/run_vidar_onpolicy_fulltrajectory_sp.py'), run_name='import_only')
        with patch.object(registration, 'MODEL', plan['model']), patch.dict(os.environ, {'VIDAR_SAMPLE_EVENT_SPOOL': str(run / 'events')}), patch.object(sys, 'argv', command[5:]):
            args = namespace['parse_args']()
        self.assertEqual((args.frame_num, args.sampling_steps, args.pixel_lr), (81,40,.001))
        self.assertEqual(args.wandb_mode, 'disabled')
        self.assertEqual(Path(registration.stage1_command(sys.executable, ROOT / 'src', run / 'registered-sample-plan.json', run)[1]).name, 'run_vidar_fresh_d0.py')










    def test_outer_shutdown_outlasts_nested_cleanup_and_records_failure(self):
        class Child:
            pid=45678
            returncode=None
            waits=[]
            def wait(self,timeout=None):
                self.waits.append(timeout)
                if len(self.waits)==1: raise KeyboardInterrupt()
                self.returncode=-15; return -15
        child=Child()
        with patch.object(signal,'signal'), patch.object(cli.subprocess,'Popen',return_value=child), patch.object(cli.os,'killpg',create=True):
            with self.assertRaises(KeyboardInterrupt): cli.phase(['fixture'],self.root,'attack',{},2)
        self.assertEqual(child.waits,[None,45])
        self.assertGreater(child.waits[-1],15+10)
        receipt=json.loads((self.root/'attack.phase.json').read_text())
        self.assertTrue(receipt['interrupted'])
        self.assertEqual(receipt['exit_code'],-15)

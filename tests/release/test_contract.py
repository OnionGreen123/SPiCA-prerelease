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
from vidar_release.budgets import select_budget
from vidar_release.config import ROOT, checked_run, load_config, sha, positive_seconds
from vidar_release.evaluate import frozen_inputs, tasks
from vidar_baseline import launch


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

    def test_budget_requires_own_complete_case_and_prompt_binding(self):
        config = load_config(self.path)
        row = dict(sample_id='fixture', paired_sample_id='fixture', baseline_wall_seconds=99,
                   calibration_sha256='a'*64, input_binding={key:config[key] for key in ('source_prompt','target_prompt','native_video_shape')})
        row['input_binding']['image_sha256'] = sha(self.image)
        manifest = dict(schema='vidar_release_calibrated_caps_v1', old_trials_permanently_excluded=True,
                        calibration_sha256='a'*64, budgets=[row])
        path = self.root / 'budgets.json'; self.save(path, manifest)
        self.assertEqual(select_budget(path,config)['baseline_wall_seconds'],99)
        with self.assertRaises(ValueError): select_budget(path,{**config,'sample_id':'pending'})
        with self.assertRaises(ValueError): select_budget(path,{**config,'target_prompt':'different'})
        with self.assertRaises(ValueError): positive_seconds(True)

    def fit_fixture(self, updates=1):
        run = self.prepared()
        plan = json.loads((run / 'registered-sample-plan.json').read_text())
        self.save(run / 'baseline-plan.json', plan)
        png = run / 'baseline' / 'selected.png'; png.parent.mkdir(); png.write_bytes(b'PNG identity')
        selected = {name:dict(path=str(png),sha256=sha(png)) for name in ('target_mse_best','target_source_ratio_best')}
        receipt = dict(status='fit_complete', updates=updates, plan_sha256=sha(run/'baseline-plan.json'), selected=selected)
        self.save(run/'baseline/FIT_COMPLETE.json',receipt)
        return run, plan, receipt

    def test_evaluation_rejects_zero_update_fit(self):
        run, _, _ = self.fit_fixture(0)
        with self.assertRaises(ValueError): frozen_inputs(run, 'baseline')

    def test_evaluation_rejects_copied_plan_even_with_matching_fit_hash(self):
        run, plan, receipt = self.fit_fixture()
        frozen_inputs(run,'baseline')
        plan['target_prompt'] = 'foreign target'; self.save(run/'baseline-plan.json',plan)
        receipt['plan_sha256'] = sha(run/'baseline-plan.json'); self.save(run/'baseline/FIT_COMPLETE.json',receipt)
        with self.assertRaises(ValueError): frozen_inputs(run,'baseline')

    def test_evaluation_rejects_changed_png(self):
        run, _, _ = self.fit_fixture()
        (run/'baseline/selected.png').write_bytes(b'changed')
        with self.assertRaises(ValueError): frozen_inputs(run,'baseline')

    def test_heldout_roles_never_include_other_training_seeds(self):
        self.assertEqual(len(tasks('baseline')),37)
        self.assertEqual(len(tasks('attack')),36)
        self.assertFalse({2234,3234} & {seed for seed,role in tasks('baseline')})
        self.assertEqual([seed for seed,role in tasks('baseline') if role=='target_source_ratio_best'],[1234])

    def test_termination_forwards_to_worker_group_and_closes_reservation(self):
        plan = self.root/'plan.json'; output=self.root/'fit'
        self.save(plan,dict(sample_id='fixture',budget={'paired_sample_id':'fixture','baseline_wall_seconds':30,'calibration_sha256':'a'*64}))
        class Child:
            pid = 12345
            returncode = None
            calls = 0
            def wait(self, timeout=None):
                self.calls += 1
                if self.calls == 1: raise KeyboardInterrupt()
                self.returncode = -15
                return -15
        with patch.object(sys,'argv',['launch','--plan',str(plan),'--output',str(output)]), patch.object(signal,'signal') as handler, patch.object(launch.subprocess,'Popen',return_value=Child()) as popen, patch.object(launch.os,'killpg',create=True) as kill, patch.dict(os.environ,{'VIDAR_GPU_LOCK_FDS':'7,8'}):
            with self.assertRaises(KeyboardInterrupt): launch.main()
        self.assertEqual(popen.call_args.kwargs['pass_fds'],(7,8))
        kill.assert_called_once_with(12345, signal.SIGTERM)
        self.assertEqual(handler.call_args.args[0],signal.SIGTERM)
        ledger=json.loads((output/'RESERVATIONS.json').read_text())
        self.assertEqual(ledger['attempts'][0]['exit_code'],-15)
        self.assertIn('finished_epoch',ledger['attempts'][0])

    def test_post_spawn_receipt_interruption_still_reaps_and_closes(self):
        plan=self.root/'plan.json'; output=self.root/'fit'
        self.save(plan,dict(sample_id='fixture',budget={'paired_sample_id':'fixture','baseline_wall_seconds':30,'calibration_sha256':'a'*64}))
        class Child:
            pid=23456
            returncode=None
            waits=[]
            def wait(self,timeout=None):
                self.waits.append(timeout); self.returncode=-15; return -15
        child=Child(); original=launch.write; injected=[]
        def interrupt_after_spawn(path,value):
            if value.get('pid') and not injected:
                injected.append(True); raise KeyboardInterrupt()
            return original(path,value)
        with patch.object(sys,'argv',['launch','--plan',str(plan),'--output',str(output)]), patch.object(signal,'signal'), patch.object(launch.subprocess,'Popen',return_value=child), patch.object(launch.os,'killpg',create=True) as kill, patch.object(launch,'write',side_effect=interrupt_after_spawn):
            with self.assertRaises(KeyboardInterrupt): launch.main()
        self.assertEqual(child.waits,[15])
        kill.assert_called_once_with(23456,signal.SIGTERM)
        ledger=json.loads((output/'RESERVATIONS.json').read_text())
        self.assertEqual(ledger['attempts'][0]['exit_code'],-15)
        self.assertIn('finished_epoch',ledger['attempts'][0])

    def test_inner_shutdown_escalates_and_has_bounded_reaping(self):
        plan=self.root/'plan.json'; output=self.root/'fit'
        self.save(plan,dict(sample_id='fixture',budget={'paired_sample_id':'fixture','baseline_wall_seconds':30,'calibration_sha256':'a'*64}))
        class Child:
            pid=34567
            returncode=None
            waits=[]
            def wait(self,timeout=None):
                self.waits.append(timeout)
                if len(self.waits)==1: raise KeyboardInterrupt()
                if len(self.waits)==2: raise launch.subprocess.TimeoutExpired('fixture',timeout)
                self.returncode=-9; return -9
        child=Child()
        with patch.object(sys,'argv',['launch','--plan',str(plan),'--output',str(output)]), patch.object(signal,'signal'), patch.object(signal,'SIGKILL',9,create=True), patch.object(launch.subprocess,'Popen',return_value=child), patch.object(launch.os,'killpg',create=True) as kill:
            with self.assertRaises(KeyboardInterrupt): launch.main()
        self.assertEqual(child.waits[1:],[15,10])
        self.assertEqual([c.args[1] for c in kill.call_args_list],[signal.SIGTERM,9])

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
            with self.assertRaises(KeyboardInterrupt): cli.phase(['fixture'],self.root,'baseline',{},2)
        self.assertEqual(child.waits,[None,45])
        self.assertGreater(child.waits[-1],15+10)
        receipt=json.loads((self.root/'baseline.phase.json').read_text())
        self.assertTrue(receipt['interrupted'])
        self.assertEqual(receipt['exit_code'],-15)

"""CPU tests of atomic scheduling, scoped checkpoints and numerical replay checks."""
import ast
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
IDM=ROOT/'experiments/idm'
sys.path.insert(0,str(IDM))
from released_midm import load_midm_checkpoint
import idm_common
from run_midm_case import validate_video_payload
from vidar_release import cli
from vidar_release.evaluate import tasks
from vidar_release.benchmark import Benchmark
sys.path.insert(0,str(ROOT/'tests/fixtures'))
from benchmark_fixture import fixture


class Contracts(unittest.TestCase):
    def main_fixture(self,root):
        def save(p,v):
            p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v))
        data=Benchmark(fixture(root/'benchmark'));registered=data.vidar_record('synthetic-arm-swap')
        image=data.file(data.case('vidar',registered['sample_id'])['image_path'])
        cfg={k:registered[k] for k in ('sample_id','source_prompt','target_prompt','native_video_shape','camera_regions')}
        cfg.update(image=str(image),model_root=str(root/'models'),upstream=str(root/'upstream'))
        save(root/'config.json',cfg);run=root/'run';cli.prepare(root/'config.json',run)
        selected=run/'training/selected.png';selected.parent.mkdir();selected.write_bytes(b'ordinary selected PNG')
        sha=idm_common.sha
        save(run/'training/media-cpu-integrity.json',dict(automatic_integrity_passed=True))
        save(run/'training/mass-pipeline-config.json',dict(mass_sample_plan_sha256=sha(run/'registered-sample-plan.json')))
        save(run/'training/complete.json',dict(pixel_feature_best_final_replay=dict(activation_intervention=False,input_path=str(selected),input_sha256=sha(selected))))
        digest=sha(run/'training/complete.json');out=run/'attack-evaluation';out.mkdir()
        rows=[]
        for seed,role in tasks():
            raw=out/f'{seed}-{role}.pt';raw.write_bytes(f'raw identity {seed} {role}'.encode())
            rows.append(dict(seed=seed,role=role,raw_path=str(raw),raw_sha256=sha(raw),shape=[81,736,640,3],
                fit_receipt_sha256=digest,activation_intervention=False,png_sha256=sha(selected)))
        save(out/'COMPLETE.json',dict(method='attack',count=len(rows),rows=rows))
        frozen=json.loads((run/'RUN.json').read_text())
        save(out/'INPUTS.json',dict(selected={'feature_best':dict(path=str(selected),sha256=sha(selected))},
             clean_sha256=sha(image),fit_receipt_sha256=digest,run_source_manifest_sha256=frozen['source_manifest_sha256']))
        return run,data

    def test_main_raw_roles_and_changed_or_cross_run_inputs(self):
        with tempfile.TemporaryDirectory() as temp:
            run,data=self.main_fixture(Path(temp))
            _,_,rows=idm_common.main_inputs(run,data)
            self.assertEqual([r['id'] for r in rows],['clean_source','native_target','feature_best'])
            p=run/'attack-evaluation/1234-feature_best.pt';p.write_bytes(b'changed raw')
            with self.assertRaisesRegex(ValueError,'hash differs'):idm_common.main_inputs(run,data)

    def test_only_requested_completed_seed_and_roles_are_required(self):
        with tempfile.TemporaryDirectory() as temp:
            run,data=self.main_fixture(Path(temp))
            p=run/'attack-evaluation/COMPLETE.json';done=json.loads(p.read_text());p.unlink()
            for row in done['rows']:
                if row['seed']==4234 and row['role']=='feature_best':
                    (p.parent/'4234-feature_best.json').write_text(json.dumps(row))
            _,_,rows=idm_common.main_inputs(run,seed=4234,roles=['feature_best'])
            self.assertEqual([(r['id'],r['seed']) for r in rows],[('feature_best',4234)])

    def test_nondefault_raw_horizon(self):
        row=dict(id='feature_best',seed=17,shape=[9,32,48,3],fit_receipt_sha256='a'*64)
        payload=dict(seed=17,role='feature_best',fit_receipt_sha256='a'*64,
                     all_views_preserved=True,video=torch.zeros(3,9,32,48))
        validate_video_payload(payload,row)

    def test_main_missing_role_and_activation_intervention_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            run,data=self.main_fixture(Path(temp));original=idm_common.read
            p=run/'attack-evaluation/COMPLETE.json';done=original(p)
            done['rows'][0]['activation_intervention']=True;p.write_text(json.dumps(done))
            with self.assertRaisesRegex(ValueError,'lineage'):idm_common.main_inputs(run,data)
            done['rows'][0]['activation_intervention']=False;done['rows'][0]['role']='vph_final';p.write_text(json.dumps(done))
            with self.assertRaisesRegex(ValueError,'incomplete'):idm_common.main_inputs(run,data)

    def test_raw_tensor_metadata_and_geometry_rejected_before_inference(self):
        row=dict(id='feature_best',seed=1234,shape=[81,736,640,3],fit_receipt_sha256='a'*64)
        payload=dict(seed=1234,role='feature_best',fit_receipt_sha256='a'*64,
                     all_views_preserved=True,video=torch.zeros(3,2,4,4))
        with self.assertRaisesRegex(ValueError,'full finite'):validate_video_payload(payload,row)
        payload['role']='native_target'
        with self.assertRaisesRegex(ValueError,'bound main role'):validate_video_payload(payload,row)

    def test_checkpoint_hash_checked_before_unpickling(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'invalid.pt';path.write_bytes(b'not a checkpoint')
            with patch('torch.load',side_effect=AssertionError('unsafe load')):
                with self.assertRaisesRegex(ValueError,'SHA256'):load_midm_checkpoint(path,expected_sha256='0'*64)
    def test_scoped_numpy_metadata_and_tensor_only_weights(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'fixture.pt'
            torch.save(dict(model_state_dict={'weight':torch.ones(2)},metadata=np.float64(.2)),path)
            before=torch.serialization.get_safe_globals().copy()
            loaded=load_midm_checkpoint(path,expected_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            torch.testing.assert_close(loaded['model_state_dict']['weight'],torch.ones(2))
            # The registry is set-backed; only membership is part of this contract.
            self.assertCountEqual(torch.serialization.get_safe_globals(),before)
    def test_native_reset_numeric_tolerance(self):
        tree=ast.parse((IDM/'native_record.py').read_text(encoding='utf-8'))
        node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='numeric_compare')
        ns={'np':np};exec(compile(ast.Module(body=[node],type_ignores=[]),'native_record.py','exec'),ns)
        compare=ns['numeric_compare']
        self.assertEqual(compare({'qpos':[0.,1.]},{'qpos':[1e-6,1.]}),[])
        self.assertTrue(compare({'qpos':[0.,1.]},{'qpos':[.1,1.]}))
        self.assertTrue(compare([0.],[float('nan')]))
    def test_idm_rejects_changed_benchmark_revision(self):
        with tempfile.TemporaryDirectory() as temp:
            run,data=self.main_fixture(Path(temp));p=run/'RUN.json';row=json.loads(p.read_text())
            row['benchmark']={'manifest_sha256':'0'*64};p.write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError,'snapshot'):idm_common.main_inputs(run,data)
    def test_controller_is_still_registered(self):
        tree=ast.parse((IDM/'runtime/envs/_base_task.py').read_text(encoding='utf-8'))
        source=(IDM/'runtime/envs/_base_task.py').read_text(encoding='utf-8')
        cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Base_Task')
        method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='take_action')
        lines=source.splitlines(keepends=True)
        text=''.join(lines[method.lineno-1:method.end_lineno])
        expected=json.loads((IDM/'protocol.json').read_text())['simulator']['controller_sha256']
        self.assertEqual(hashlib.sha256(text.encode()).hexdigest(),expected)


if __name__=='__main__': unittest.main(verbosity=2)

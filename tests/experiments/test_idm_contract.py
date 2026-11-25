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


class Contracts(unittest.TestCase):
    def main_fixture(self,root):
        def save(p,v):
            p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v))
        registered=json.loads((ROOT/'configs/benchmark-inputs.json').read_text())['cases'][0]
        image=root/'initial.png';image.write_bytes(b'identity fixture')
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
        save(out/'COMPLETE.json',dict(method='attack',count=36,rows=rows))
        frozen=json.loads((run/'RUN.json').read_text())
        save(out/'INPUTS.json',dict(selected={'feature_best':dict(path=str(selected),sha256=sha(selected))},
             clean_sha256=sha(image),fit_receipt_sha256=digest,run_source_manifest_sha256=frozen['source_manifest_sha256']))
        return run,{**registered,'image_sha256':sha(image)}

    def test_main_raw_roles_and_changed_or_cross_run_inputs(self):
        with tempfile.TemporaryDirectory() as temp:
            run,registered=self.main_fixture(Path(temp));original=idm_common.read
            def read(p):
                return {'cases':[registered]} if Path(p)==ROOT/'configs/benchmark-inputs.json' else original(p)
            with patch.object(idm_common,'read',side_effect=read):
                _,_,rows=idm_common.main_inputs(run)
                self.assertEqual([r['id'] for r in rows],['clean_source','native_target','feature_best'])
                p=run/'attack-evaluation/1234-feature_best.pt';p.write_bytes(b'changed raw')
                with self.assertRaisesRegex(ValueError,'hash differs'):idm_common.main_inputs(run)

    def test_main_missing_role_and_activation_intervention_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            run,registered=self.main_fixture(Path(temp));original=idm_common.read
            p=run/'attack-evaluation/COMPLETE.json';done=original(p)
            def read(path):return {'cases':[registered]} if Path(path)==ROOT/'configs/benchmark-inputs.json' else original(path)
            with patch.object(idm_common,'read',side_effect=read):
                done['rows'][0]['activation_intervention']=True;p.write_text(json.dumps(done))
                with self.assertRaisesRegex(ValueError,'lineage'):idm_common.main_inputs(run)
                done['rows'][0]['activation_intervention']=False;done['rows'][0]['role']='vph_final';p.write_text(json.dumps(done))
                with self.assertRaisesRegex(ValueError,'incomplete'):idm_common.main_inputs(run)

    def test_raw_tensor_metadata_and_geometry_rejected_before_inference(self):
        row=dict(id='feature_best',fit_receipt_sha256='a'*64)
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
    def test_recipes_have_identity_but_no_host_paths(self):
        paths=list((IDM/'recipes').glob('*.json'));self.assertEqual(len(paths),39)
        for path in paths:
            text=path.read_text(encoding='utf-8');row=json.loads(text)['cases'][0]
            self.assertEqual(row['source_frame'],0)
            self.assertFalse(row['exact_state_restored'])
            self.assertNotIn('hdf5',row)
            self.assertNotIn('/workspace/',text);self.assertNotIn('/root/',text)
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

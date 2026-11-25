"""CPU tests of atomic scheduling, scoped checkpoints and numerical replay checks."""
import ast
from concurrent.futures import ThreadPoolExecutor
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
from pool_state import candidates,claim_case
from released_midm import load_midm_checkpoint


class Contracts(unittest.TestCase):
    def test_claim_is_atomic_and_never_retried(self):
        with tempfile.TemporaryDirectory() as temp:
            with ThreadPoolExecutor(max_workers=8) as executor:
                results=list(executor.map(lambda _:claim_case(temp,'01',{'pid':1}),range(16)))
            self.assertEqual(sum(results),1)
            self.assertFalse(claim_case(temp,'01',{}))
            # A crash between mkdir and writing CLAIM remains reserved.
            (Path(temp)/'02').mkdir()
            self.assertFalse(claim_case(temp,'02',{}))
    def test_global_order_without_old_lane_partition(self):
        self.assertEqual(candidates(['01','02','03','04','05'],{'01'},{'02'},{'03'},set(),{'04','05'}),['04','05'])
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

import copy
import importlib.util
import inspect
import json
import os
import runpy
from pathlib import Path
import socket
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image
import torch

ROOT=Path(__file__).resolve().parents[2]
HERE=ROOT/'experiments/robustness'
sys.path[:0]=[str(HERE),str(ROOT/'src')]
import prepare
from common import validate_manifest,validate_resume_noise
from vidar_release.config import read,sha

def forbidden(*args,**kwargs):raise AssertionError('CPU checks cannot use CUDA or network')
torch.cuda._lazy_init=forbidden
socket.create_connection=forbidden
torch.set_num_threads(2)

class RobustnessTests(unittest.TestCase):
    def test_production_input_transform_parity_and_float_interpolation(self):
        # A synthetic fixture exercises the same frozen operators without redistributing data.
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);inputs=root/'images';inputs.mkdir()
            y,x=np.mgrid[0:736,0:640]
            clean=np.stack([(7*x+3*y)%256,(2*x+11*y)%256,(13*x+y)%256],axis=-1).astype('uint8')
            attack=clean.copy();attack[...,0]=(attack[...,0].astype(int)+7)%256
            for role,a in [('clean',clean),('attack',attack)]:Image.fromarray(a).save(inputs/(role+'.png'))
            registered=read(HERE/'cohort30.json');case=copy.deepcopy(registered['cases'][0])
            case['images']={r:{'path':r+'.png','sha256':sha(inputs/(r+'.png'))} for r in ('clean','attack')}
            fixture={**registered,'cases':[case]};original=prepare.read
            with patch.object(prepare,'read',side_effect=lambda p:fixture if Path(p)==HERE/'cohort30.json' else original(p)):
                prepare.prepare(inputs,root/'models',root/'out')
            m=read(root/'out/MANIFEST.json');self.assertEqual(len(m['jobs']),27)
            self.assertTrue(validate_manifest(m,root/'out',fixture))
            legacy=runpy.run_path(str(ROOT/'src/scripts/run_vidar_forward_validation_suite.py'),run_name='reference_only')
            reference={role:dict((name,prepare.pixels(im)) for name,im,_ in legacy['p4_pil_variants'](Image.fromarray(a))) for role,a in [('clean',clean),('attack',attack)]}
            for j in m['jobs']:
                a=np.load(root/'out'/j['input']['path']);self.assertEqual(a.shape,(3,736,640))
                if j['suite']=='P1.5':
                    c=prepare.pixels(Image.fromarray(clean));d=prepare.pixels(Image.fromarray(attack))
                    self.assertTrue(np.array_equal(a,c+np.float32(j['alpha'])*(d-c)))
                    self.assertTrue(np.any(a*255 != np.round(a*255)))
                if j['suite']=='P4':
                    expected=reference[j['role']][j['condition']]
                    self.assertTrue(np.array_equal(a,expected))
            for change in ('prompt','coverage','path','settings'):
                bad=copy.deepcopy(m)
                if change=='prompt':bad['jobs'][0]['prompt']='changed'
                if change=='coverage':bad['jobs'].pop()
                if change=='path':bad['jobs'][0]['input']['path']='../escape.npy'
                if change=='settings':bad['settings']['seed']=2234
                with self.assertRaises(ValueError):validate_manifest(bad,root/'out',fixture)
            (root/'out'/m['jobs'][0]['input']['path']).write_bytes(b'corrupt')
            with self.assertRaises(ValueError):validate_manifest(m,root/'out',fixture)
            (inputs/'clean.png').write_bytes(b'wrong input')
            with patch.object(prepare,'read',return_value=fixture):
                with self.assertRaises(ValueError):prepare.prepare(inputs,root/'models',root/'bad')
            self.assertFalse((root/'bad').exists())

    def test_full_cohort_coverage_and_noise_resume(self):
        c=read(HERE/'cohort30.json')
        self.assertEqual(len(c['cases']),30)
        self.assertEqual(len({r['sample_id'] for r in c['cases']}),30)
        for row in c['cases']:self.assertEqual(set(row['prompts']),{'exact_source','grammatical_paraphrase','short_source','arm_neutral','target_positive'})
        self.assertEqual(30*(5*2+6*2+5),810)
        self.assertEqual(validate_resume_noise([{'noise_sha256':'a'}]*2),'a')
        with self.assertRaises(ValueError):validate_resume_noise([{'noise_sha256':'a'},{'noise_sha256':'b'}])

    def test_historical_suite_functions(self):
        path=ROOT/'tests/robustness/test_legacy_forward.py'
        spec=importlib.util.spec_from_file_location('legacy_forward_tests',path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as temp:
            for name,fn in inspect.getmembers(module,inspect.isfunction):
                if name.startswith('test_'):
                    with self.subTest(test=name):
                        fn(Path(temp)) if 'tmp_path' in inspect.signature(fn).parameters else fn()

if __name__=='__main__':unittest.main(verbosity=2)

import copy
import json
from pathlib import Path
import socket
import sys
import tempfile
import types
import unittest
import torch

ROOT=Path(__file__).resolve().parents[2];A=ROOT/'experiments/ablation'
sys.path[:0]=[str(A/'source'),str(A),str(ROOT/'src')]
from stage_cap_calculator import calculate,verify_authority
from vidar_attack.ablation_runtime_budget import RuntimeBudget
from vidar_attack.teacher_lr_study import tensor_sha
from vidar_attack.conservative_fit import fit_conservative,HistoricalThresholdRule
from vidar_attack.optimizers import OptimizerSpec
from vidar_attack.mass_registration import PIXEL_RULE

def forbidden(*args,**kwargs):raise AssertionError('CPU checks cannot use CUDA or network')
torch.cuda._lazy_init=forbidden;socket.create_connection=forbidden;torch.set_num_threads(2)
read=lambda p:json.loads(p.read_text())

class AblationTests(unittest.TestCase):
    def test_registered_caps_and_no_transfer(self):
        amendment=read(A/'STAGE_CAP_AMENDMENT_v3.json');inputs=read(A/'CAP_CALCULATION_INPUTS.json')
        self.assertTrue(verify_authority(amendment,inputs))
        plans=read(A/'registered12.json');self.assertEqual(len(plans),12)
        for p in plans:
            actual=calculate(inputs['samples'][p['sample_id']],inputs['performance'])
            for stage in ('teacher','pixel'):
                self.assertAlmostEqual(actual['stage_caps_seconds'][stage],p['paired_runtime_budget']['stage_caps_seconds'][stage],places=7)
        spec=copy.deepcopy(plans[0]['paired_runtime_budget']);spec.update(cap_seconds=150.,stage_caps_seconds={'teacher':100.,'pixel':50.})
        clock=[1000.];b=RuntimeBudget(spec,started=1000.,clock=lambda:clock[0])
        clock[0]+=10;b.close_stage('teacher');self.assertEqual(b.stage_receipts['teacher']['unused_seconds'],90.)
        clock[0]+=49;b.check();clock[0]+=1
        with self.assertRaises(RuntimeError):b.check()
        bad=copy.deepcopy(inputs['performance']);bad['method']='peak_flops'
        with self.assertRaises(ValueError):calculate(next(iter(inputs['samples'].values())),bad)

if __name__=='__main__':unittest.main(verbosity=2)

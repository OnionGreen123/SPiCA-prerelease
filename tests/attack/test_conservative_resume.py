import copy
import tempfile
import unittest
from pathlib import Path
import torch
from vidar_attack.conservative_fit import HistoricalThresholdRule,fit_conservative
from vidar_attack.conservative_resume import load_conservative_resume
from vidar_attack.conservative_audit import audit_conservative_stage
from vidar_attack.optimizer_validation import sha
from vidar_attack.optimizers import OptimizerSpec

class Tracker:
    def log(self,*args,**kwargs):pass

class ConservativeResumeTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.initial=torch.tensor([.5,.4,.3])
        self.spec=OptimizerSpec(name='momentum_pgd',lr=.01)
        self.rule=HistoricalThresholdRule(.15,30,2,.1,.001)
    def objective(self,v,gradient):
        return (v.detach().square()+torch.tensor([.1,.2,.3])) if gradient else None,dict(
            loss=.7,actual_cfg_branch_forward_calls=160 if gradient else 80,
            denoiser_backward_calls=40 if gradient else 0)
    def fit(self,folder,**kw):
        return fit_conservative(initial=self.initial,objective=self.objective,spec=self.spec,
            rule=self.rule,root=self.root/folder,rank=0,tracker=Tracker(),synchronize=lambda:None,
            stage='pixel',clamp_pixels=True,**kw)
    def interrupted(self,at=30):
        def interrupt(*unused):raise RuntimeError('intentional interruption')
        with self.assertRaisesRegex(RuntimeError,'intentional'):
            self.fit('interrupted',video_interval=at,video_callback=interrupt)
        return self.root/'interrupted/latest.pt'
    def equal_nested(self,a,b):
        if isinstance(a,torch.Tensor):self.assertTrue(torch.equal(a,b))
        elif isinstance(a,dict):
            self.assertEqual(set(a),set(b))
            for k in a:self.equal_nested(a[k],b[k])
        elif isinstance(a,(tuple,list)):
            self.assertEqual(len(a),len(b))
            for x,y in zip(a,b):self.equal_nested(x,y)
        else:self.assertEqual(a,b)
    def test_exact_continuous_parameters_moments_policy_and_clock_survive_resume(self):
        self.fit('continuous')
        path=self.interrupted()
        self.fit('resumed',resume_checkpoint=path,resume_sha256=sha(path),allow_checkpoint_reuse=True)
        original=torch.load(path,weights_only=False)
        restored=torch.load(self.root/'resumed/resume-initial.pt',weights_only=False)
        for k in ['value','optimizer','policy','history','events','best_value','best_optimizer','best_policy']:
            self.equal_nested(original[k],restored[k])
        self.assertEqual(restored['objective_evaluations'],original['objective_evaluations']+1)
        a=torch.load(self.root/'continuous/update000036.pt',weights_only=False)
        b=torch.load(self.root/'resumed/update000036.pt',weights_only=False)
        for k in ['value','optimizer','policy','events','best_value','best_optimizer','optimizer_step']:
            self.equal_nested(a[k],b[k])
        latest=torch.load(self.root/'resumed/latest.pt',weights_only=False)
        selected=torch.load(self.root/'resumed/best.pt',weights_only=False)
        report=audit_conservative_stage(latest,selected,{'pixel_rule':latest['rule']},'pixel','momentum_pgd',allow_continuation=True)
        self.assertEqual(report['continuation_rescore_objectives'],1)
        self.assertEqual(report['objective_evaluations'],latest['objective_evaluations'])
        self.assertEqual(report['actual_denoiser_backwards'],181*40)
    def test_lower_phase_restore_is_preserved(self):
        path=self.interrupted(90)
        state=torch.load(path,weights_only=False)
        self.assertEqual(state['policy']['phase'],1)
        self.assertEqual(state['optimizer_step'],30)
        self.fit('resumed',resume_checkpoint=path,resume_sha256=sha(path),allow_checkpoint_reuse=True)
        restored=torch.load(self.root/'resumed/resume-initial.pt',weights_only=False)
        self.equal_nested(state['optimizer'],restored['optimizer'])
        self.equal_nested(state['policy'],restored['policy'])
    def test_wrong_hash_baseline_rule_and_rescore_are_rejected(self):
        path=self.interrupted()
        with self.assertRaisesRegex(ValueError,'hash'):
            load_conservative_resume(path,'0'*64,self.initial,self.spec,self.rule,'pixel')
        with self.assertRaisesRegex(ValueError,'baseline'):
            load_conservative_resume(path,sha(path),self.initial+.01,self.spec,self.rule,'pixel')
        with self.assertRaisesRegex(ValueError,'rule'):
            load_conservative_resume(path,sha(path),self.initial,self.spec,HistoricalThresholdRule(.2,30,2,.1,.001),'pixel')
        self.objective=lambda v,gradient:(None,{'loss':.8})
        with self.assertRaisesRegex(RuntimeError,'fidelity'):
            self.fit('bad_score',resume_checkpoint=path,resume_sha256=sha(path),allow_checkpoint_reuse=True)

if __name__=='__main__':unittest.main()

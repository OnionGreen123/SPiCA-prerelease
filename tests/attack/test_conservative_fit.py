from pathlib import Path
import tempfile
import unittest
import torch
from vidar_attack.conservative_fit import HistoricalThresholdRule,fit_conservative
from vidar_attack.optimizers import OptimizerSpec
from vidar_attack.conservative_audit import audit_conservative_stage


class Tracker:
    def log(self,*args,**kwargs):pass


class ConservativeFitTests(unittest.TestCase):
    def fit(self,objective,accept=.05,**kwargs):
        temporary=tempfile.TemporaryDirectory();self.addCleanup(temporary.cleanup)
        root=Path(temporary.name)/'fit'
        result=fit_conservative(initial=torch.tensor([.5,.5]),objective=objective,
            spec=OptimizerSpec(name='adam',lr=.1),
            rule=HistoricalThresholdRule(accept,30,2,.01,.0001),
            root=root,rank=0,tracker=Tracker(),synchronize=lambda:None,
            stage='teacher',**kwargs)
        return result,root

    def test_flat_high_loss_uses_three_lr_phases_and_native_probes(self):
        def objective(v,gradient):
            return torch.ones_like(v) if gradient else None,{'loss':.7}
        (_,result),root=self.fit(objective)
        self.assertEqual(result['stop_reason'],'local_plateau_verified')
        self.assertEqual(result['updates'],180)
        self.assertTrue(result['proceed']);self.assertTrue(result['converged'])
        state=torch.load(root/'latest.pt',weights_only=False)
        self.assertEqual(state['history'][30]['controller']['action'],'continue')
        self.assertEqual([e['update'] for e in result['events']],[60,120,180])
        for actual, expected in zip([state['history'][i]['lr'] for i in [1,61,121]],[.1,.03,.009]):
            self.assertAlmostEqual(actual,expected,places=14)
        self.assertEqual(result['gradient_evaluations'],181)
        self.assertEqual(result['objective_evaluations'],366)
        self.assertEqual(len(result['events'][-1]['probes']),4)
        self.assertIsNone(state['policy']['wall_cap_seconds'])

    def test_threshold_only_early_accepts_strictly_below(self):
        calls=[0]
        def objective(v,gradient):
            if not gradient:calls[0]+=1
            return torch.ones_like(v) if gradient else None,{'loss':.05 if calls[0]==1 else .049}
        (_,result),root=self.fit(objective)
        self.assertEqual(result['updates'],1)
        self.assertEqual(result['stop_reason'],'loss_threshold_accepted')
        self.assertFalse(result['converged'])
        zero=torch.load(root/'update000000.pt',weights_only=False)
        self.assertEqual(zero['optimizer']['state'],{})
        self.assertEqual(zero['history'][0]['loss'],.05)
        self.assertIsNone(zero['continuation'])

    def test_first_adam_steps_match_fresh_reference_with_no_state_borrowing(self):
        calls=[0]
        def objective(v,gradient):
            if not gradient:calls[0]+=1
            return torch.ones_like(v) if gradient else None,{'loss':.7 if calls[0]<=3 else .04}
        (_,result),root=self.fit(objective)
        self.assertEqual(result['updates'],3)
        state=torch.load(root/'latest.pt',weights_only=False)
        parameter=torch.nn.Parameter(torch.tensor([.5,.5]))
        optimizer=torch.optim.Adam([parameter],lr=.1,betas=(.9,.999),eps=1e-8,weight_decay=0)
        for _ in range(3):parameter.grad=torch.ones_like(parameter);optimizer.step()
        self.assertTrue(torch.equal(state['value'],parameter.detach()))
        actual=next(iter(state['optimizer']['state'].values()))
        expected=next(iter(optimizer.state_dict()['state'].values()))
        for key in expected:self.assertTrue(torch.equal(actual[key],expected[key]))

    def test_resume_is_explicitly_forbidden(self):
        def objective(v,gradient):return None,{'loss':.7}
        with self.assertRaisesRegex(ValueError,'independent'):
            self.fit(objective,resume_checkpoint='never-load-this.pt',resume_sha256='a'*64)

    def test_nonfinite_gradient_fails_without_optimizer_step(self):
        def objective(v,gradient):
            return torch.full_like(v,float('nan')) if gradient else None,{'loss':.7}
        with self.assertRaisesRegex(RuntimeError,'nonfinite'):
            self.fit(objective)

    def test_clean_baseline_fidelity_remains_required(self):
        def objective(v,gradient):return None,{'loss':.7}
        with self.assertRaisesRegex(RuntimeError,'clean'):
            self.fit(objective,expected_initial_loss=1.)

    def audited_fit(self, scores):
        count=[0]
        def objective(v,gradient):
            if not gradient:count[0]+=1
            loss=scores(count[0])
            return torch.ones_like(v) if gradient else None,dict(loss=loss,
                actual_cfg_branch_forward_calls=160 if gradient else 80,
                denoiser_backward_calls=40 if gradient else 0)
        (_,result),root=self.fit(objective)
        latest=torch.load(root/'latest.pt',weights_only=False)
        best=torch.load(root/'best.pt',weights_only=False)
        cfg={'teacher_rule':dict(accept_below=.05,window=30,quiet_windows=2,
            relative_tolerance=.01,absolute_tolerance=.0001)}
        report=audit_conservative_stage(latest,best,cfg,'teacher','adam')
        self.assertEqual(report['objective_evaluations'],result['objective_evaluations'])
        self.assertEqual(report['gradient_evaluations'],result['gradient_evaluations'])
        return latest,best,result,report

    def test_independent_audit_reproduces_restored_moments_and_flat_plateau(self):
        latest,best,result,report=self.audited_fit(lambda score:.7)
        self.assertEqual(best['optimizer']['state'],{})
        self.assertEqual(report['actual_denoiser_backwards'],181*40)
        corrupt=__import__('copy').deepcopy(latest)
        corrupt['history'][61]['lr']*=2
        with self.assertRaisesRegex(ValueError,'LR'):
            audit_conservative_stage(corrupt,best,{'teacher_rule':latest['rule']},'teacher','adam')

    def test_independent_audit_handles_improved_neighborhood_with_reset_clock(self):
        latest,best,result,report=self.audited_fit(lambda score:.699 if 182<=score<=185 else .7)
        self.assertEqual(result['stop_reason'],'local_plateau_verified')
        self.assertEqual(best['update'],180)
        self.assertEqual(best['optimizer_step'],0)
        self.assertEqual(best['best_loss'],.699)

    def test_large_probe_gain_continues_then_threshold_accepts(self):
        def scores(score):
            if 182<=score<=185:return .65
            return .04 if score>=186 else .7
        latest,best,result,report=self.audited_fit(scores)
        self.assertEqual(result['updates'],181)
        self.assertEqual(result['stop_reason'],'loss_threshold_accepted')
        self.assertEqual(latest['optimizer_step'],1)

    def test_initial_threshold_stop_remains_independently_auditable(self):
        latest,best,result,report=self.audited_fit(lambda score:.04)
        self.assertEqual(result['updates'],0)
        self.assertEqual(report['objective_evaluations'],1)


if __name__=='__main__':unittest.main()

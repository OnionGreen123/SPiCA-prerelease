import copy,importlib.util,tempfile,unittest
from pathlib import Path
import torch
from h200_runtime.noise_pool_compat import NoisePoolObjective,NOISE_POLICY
from vidar_attack.conservative_fit import fit_conservative,HistoricalThresholdRule
from vidar_attack.optimizers import OptimizerSpec

spec=importlib.util.spec_from_file_location('vidar_attack.optimized_conservative_audit',Path(__file__).resolve().parents[2]/'src/h200_runtime/optimized_conservative_audit.py')
auditmodule=importlib.util.module_from_spec(spec);spec.loader.exec_module(auditmodule)
audit=auditmodule.audit_conservative_stage
class Tracker:
 def log(self,*a,**k):pass
 def log_video(self,*a,**k):pass

class Audit(unittest.TestCase):
 def fitted(self,root,threshold=False):
  calls=[]
  def ev(s,x,g):
   calls.append((s,g));loss=(.049 if x[0]<.5 else .05) if threshold else .7
   return torch.ones_like(x) if g else None,dict(loss=loss,denoising_call_count=40,actual_cfg_branch_forward_calls=80,denoiser_backward_calls=40 if g else 0,single_call_replay_max_error=None if g else 0.)
  pool=NoisePoolObjective('teacher',ev)
  _,result=fit_conservative(initial=torch.tensor([.5,.5]),objective=pool,selection_objective=pool.selection_gradient,objective_state=pool.state_dict,
   spec=OptimizerSpec(lr=.003),rule=HistoricalThresholdRule(.05,30,2,.1,.001),root=root,rank=0,tracker=Tracker(),synchronize=lambda:None,
   stage='full_trajectory_teacher',best_drop_checkpoint_delta=None,validation_interval=10,first_plateau_stop=True)
  latest=torch.load(root/'latest.pt',weights_only=False);best=torch.load(root/'best.pt',weights_only=False)
  return latest,best,dict(teacher_rule=latest['rule'],noise_pool=NOISE_POLICY),calls,result
 def test_full_original_plateau_probes_with80_accounting(self):
  with tempfile.TemporaryDirectory() as d:
   latest,best,cfg,calls,result=self.fitted(Path(d)/'fit');a=audit(latest,best,cfg,'teacher','adam')
   self.assertEqual(result['updates'],60);self.assertEqual(result['stop_reason'],'practical_plateau')
   self.assertEqual(a['actual_cfg_branch_forwards'],len(calls)*80);self.assertEqual(a['actual_denoiser_backwards'],sum(g for s,g in calls)*40)
 def test_threshold_and_selection_cadence_unchanged(self):
  with tempfile.TemporaryDirectory() as d:
   latest,best,cfg,calls,result=self.fitted(Path(d)/'fit',True);a=audit(latest,best,cfg,'teacher','adam')
   self.assertEqual(result['updates'],10);self.assertEqual(result['stop_reason'],'loss_threshold_accepted');self.assertEqual(a['actual_cfg_branch_forwards'],len(calls)*80)
 def test_rejects_old160_report_for_new_runtime(self):
  with tempfile.TemporaryDirectory() as d:
   latest,best,cfg,calls,result=self.fitted(Path(d)/'fit',True);latest['history'][1]['gradient_actual_cfg_branch_forward_calls']=160
   with self.assertRaisesRegex(ValueError,'accounting'):audit(latest,best,cfg,'teacher','adam')
 def test_rejects_changed_draw_clock(self):
  with tempfile.TemporaryDirectory() as d:
   latest,best,cfg,calls,result=self.fitted(Path(d)/'fit',True);latest['noise_objective_state']['next_draw_index']=11
   with self.assertRaisesRegex(ValueError,'draw'):audit(latest,best,cfg,'teacher','adam')
if __name__=='__main__':unittest.main()

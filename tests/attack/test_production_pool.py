"""Exercise actual production routing against original full40 CPU objective AST."""
import types,unittest
from unittest import mock
import torch
from test_vidar_single_pass_v2 import fixture,Recorder,pool,encode
from h200_runtime.production_pool import make_pool_runtime

class MinimalBase:
 def __init__(self,**kw):
  from vidar_attack.noise_pool import NOISE_POLICY
  self.__dict__.update(kw);self.ledger=[];self.policy=NOISE_POLICY;self.steps=40
 def record(self,kind,before,expected,**data):
  if self.counter[0]-before!=expected:raise ValueError('Accounting mismatch')
  self.ledger.append(dict(kind=kind,cfg_branch_forward_calls=expected,**data))

def make(seed=1234):
 r,p,z,clean,layout,source,target,e=fixture(seed)
 e.update(CrossAttentionRecorder=Recorder,distributed_pooled_trace_mapping=pool)
 class Counter:
  def __getitem__(self,i):return r.calls
 runtime=dict(activate=lambda s:(r,p,e['all_cells']),native_target_steps={seed:target},native_source_steps={seed:source})
 cls=make_pool_runtime(MinimalBase,'accepted-human-standard-receipt')
 obj=cls(r=runtime,teacher_fn=e['teacher_objective'],pixel_fn=e['pixel_objective'],layout=layout,bank_fn=e['teacher_bank'],offsets=torch.zeros(2,3),counter=Counter())
 return obj,r,clean,e

class Integration(unittest.TestCase):
 def test_production_teacher_binding_matches_original(self):
  for seed in (1234,2234,3234):
   o,r,c,e=make(seed);v=torch.full((2,3),.047,requires_grad=True);ref,_=e['teacher_objective'](v,gradient=True);r.calls=0
   g,row=o.evaluate('teacher',seed,v,True)
   self.assertTrue(torch.equal(ref,g));self.assertEqual(r.calls,80);self.assertIsNone(row['single_call_replay_max_error']);self.assertEqual(o.ledger[-1]['backwards'],40)
 def test_production_pixel_binding_and_single_encode(self):
  for seed in (1234,2234,3234):
   o,r,c,e=make(seed);v=(c+.013).requires_grad_(True);ref,_=e['pixel_objective'](v,torch.zeros(2,3),gradient=True);r.calls=0
   # Native RGB and encoded latent shapes are distinct. Match that distinction
   # so the VJP counter can distinguish encoded gradients from the final RGB VJP.
   e['encode_pixels']=lambda replay,value:encode(replay,value.view_as(c))
   with mock.patch('h200_runtime.rank_consistency.synchronize_pixel_gradient',side_effect=lambda g:(g,{'test_single_process_fixture':True})) as sync:
    g,row=o.evaluate('pixel',seed,(c+.013).flatten().requires_grad_(True),True)
    sync.assert_called_once()
   self.assertTrue(torch.equal(ref.flatten(),g));self.assertEqual(r.calls,80);self.assertEqual(row['conditioning_encode_calls'],1);self.assertEqual(row['vae_backward_calls'],1)
 def test_original_teacher_score_kept(self):
  o,r,c,e=make();v=torch.full((2,3),.047);_,expected=e['teacher_objective'](v,gradient=False);r.calls=0
  g,row=o.evaluate('teacher',1234,v,False)
  self.assertIsNone(g);self.assertEqual(row['call_losses'],expected['call_losses']);self.assertEqual(r.calls,80);self.assertEqual(row['denoiser_backward_calls'],0)
 def test_pixel_requires_frozen_own_teacher(self):
  o,r,c,e=make();o.offsets=None
  with self.assertRaisesRegex(ValueError,'precede'):o.evaluate('pixel',1234,c,True)
 def test_unknown_stage_fails_closed(self):
  o,r,c,e=make()
  with self.assertRaisesRegex(ValueError,'Unknown'):o.evaluate('bad',1234,c,True)
 def test_actual_seed_pool_probes_preserve_none_and_draw_clock(self):
  o,r,c,e=make()
  # The real objective wrapper uses all registered seeds. Supply distinct contexts.
  others={seed:make(seed)[0] for seed in (1234,2234,3234)}
  o.teacher.evaluate=lambda seed,v,g:others[seed].evaluate('teacher',seed,v,g)
  g,row=o.teacher.selection_gradient(torch.full((2,3),.047,requires_grad=True))
  self.assertIsNone(row['single_call_replay_max_error']);self.assertEqual(row['actual_cfg_branch_forward_calls'],240);self.assertEqual(o.teacher.draw_index,0)
 def test_original_nonobjective_methods_inherited(self):
  class Base(MinimalBase):
   def freeze_teacher(self):pass
   def heldout(self):pass
   def publish_media(self):pass
  cls=make_pool_runtime(Base,'receipt')
  for n in ('freeze_teacher','heldout','publish_media'):self.assertIs(getattr(cls,n),getattr(Base,n))
if __name__=='__main__':unittest.main()

import copy,unittest
import torch
from vidar_baseline.baseline import Budget,Config,fit
from test_baseline import Clock,ToyVideo
class ResumeTests(unittest.TestCase):
 def test_resumed_adam_and_seed_schedule_equal_uninterrupted(self):
  clean=torch.full((3,2,2),.3);config=Config('source','target',expected_frames=5,selection_interval=2)
  clock=Clock();checkpoints=[];cache={}
  def ref(seed,kind,fn):
   if (seed,kind) not in cache:cache[seed,kind]=fn()
   return cache[seed,kind]
  first=fit(clean,ToyVideo(clock),config,Budget(500,clock=clock),max_updates=4,checkpoint=lambda p:checkpoints.append(copy.deepcopy(p)),reference_cache=ref)
  resume=checkpoints[-1];clock2=Clock()
  second=fit(clean,ToyVideo(clock2),config,Budget(500,clock=clock2,consumed_seconds=first.elapsed_seconds),max_updates=8,resume=resume,reference_cache=ref)
  whole=fit(clean,ToyVideo(),config,Budget(500),max_updates=8)
  self.assertTrue(torch.equal(second.current_image,whole.current_image));self.assertEqual(second.rng_state,whole.rng_state)
  self.assertEqual([e['seed'] for e in second.history if e['kind']=='training'],[e['seed'] for e in whole.history if e['kind']=='training'])
  self.assertGreaterEqual(second.elapsed_seconds,first.elapsed_seconds)
 def test_resume_cannot_reset_budget(self):
  c=Clock();saved=[];config=Config('source','target',expected_frames=5)
  fit(torch.full((3,2,2),.3),ToyVideo(c),config,Budget(100,clock=c),max_updates=1,checkpoint=saved.append)
  with self.assertRaisesRegex(ValueError,'prior runtime'):fit(torch.full((3,2,2),.3),ToyVideo(),config,Budget(100),resume=saved[-1])
 def test_late_update_checkpoint_rolls_back(self):
  c=Clock();saved=[]
  def persist(p):
   saved.append(p)
   if p['updates']==1:c.advance(100)
  clean=torch.full((3,2,2),.3)
  r=fit(clean,ToyVideo(c),Config('source','target',expected_frames=5),Budget(30,clock=c),max_updates=1,checkpoint=persist)
  self.assertEqual(r.updates,0);self.assertTrue(torch.equal(r.current_image,clean));self.assertFalse(r.optimizer_state['state'])
 def test_late_checkpoint_never_calls_commit(self):
  c=Clock();committed=[]
  def persist(payload):
   c.advance(100);return 'late'
  fit(torch.full((3,2,2),.3),ToyVideo(c),Config('source','target',expected_frames=5),Budget(30,clock=c),max_updates=1,checkpoint=persist,checkpoint_commit=committed.append)
  self.assertEqual(committed,[])
 def test_negative_consumed_time_rejected(self):
  with self.assertRaises(ValueError):Budget(10,consumed_seconds=-1)
if __name__=='__main__':unittest.main()

"""Execute the original objective functions against deterministic CPU fixtures."""
import ast,copy,types,unittest
from pathlib import Path
import torch
from h200_runtime.vidar_single_pass import teacher_gradient,pixel_gradient,walk
Q=Path(__file__).resolve().parents[2]/'src'

class Scheduler:
 def __init__(self,steps=40):self.timesteps=torch.arange(steps,0,-1);self.last=None
 def step(self,p,t,x,return_dict=False,generator=None):
  y=x-.01*p if self.last is None else x-.012*p+.002*self.last
  self.last=p
  return (y,)
class Recorder:
 def __init__(self,*a,**kw):self.records=[]
 def __enter__(self):return self
 def __exit__(self,*a):pass
class Replay:
 def __init__(self,seed,steps=40):
  self.spec=types.SimpleNamespace(seed=seed,sampling_steps=steps);self.pipeline=types.SimpleNamespace(device=torch.device('cpu'),patch_size=(1,1,1),model=None);self.calls=0
 def _scheduler(self):return Scheduler(self.spec.sampling_steps)
 def single_call_encoded(self,encoded,prepared,*,latent_state,timestep_index,recorder=None,offset_provider=None):
  self.calls+=2;state=(1-prepared.mask2)*encoded+prepared.mask2*latent_state
  h=torch.sin(state*.3+(.0 if offset_provider is None else offset_provider.mean())+.001*timestep_index)
  pred=torch.tanh(h)
  return types.SimpleNamespace(prediction=pred,records={'site':h})
 def run_encoded(self,encoded,prepared,*,offset_provider=None,decode=False,capture_steps=False,capture_device='cpu',**kw):
  states=[];predictions=[]
  scheduler=self._scheduler();latent=(1.-prepared.mask2)*encoded+prepared.mask2*prepared.noise
  generator=torch.Generator(device=self.pipeline.device).manual_seed(self.spec.seed)
  for i,t in enumerate(scheduler.timesteps):
   states.append(latent.clone());pred=self.single_call_encoded(encoded,prepared,latent_state=latent,timestep_index=i,offset_provider=offset_provider).prediction;predictions.append(pred.clone())
   latent=scheduler.step(pred.unsqueeze(0),t,latent.unsqueeze(0),return_dict=False,generator=generator)[0].squeeze(0)
   latent=(1.-prepared.mask2)*encoded+prepared.mask2*latent
  return types.SimpleNamespace(latent_inputs=states,predictions=predictions,latent=latent)
def encode(replay,p):return p.sin()
def sync(loss,p):return torch.autograd.grad(loss,p)[0]
def norm(p,t,s):return (p-t).square().mean()/(s-t).square().mean().clamp_min(1e-8)
def pool(records,*a,**kw):return records
def bankloss(summary,bank):return (summary['site']-bank).square().mean()
def fixture(seed,steps=40):
 gen=torch.Generator().manual_seed(seed);clean=torch.rand(1,2,2,2,generator=gen);r=Replay(seed,steps)
 mask=torch.ones_like(clean);mask[:,0]=0
 p=types.SimpleNamespace(mask2=mask,noise=torch.randn(clean.shape,generator=gen));z=encode(r,clean).detach()
 cells=[types.SimpleNamespace(timestep_index=i) for i in range(steps)];layout=types.SimpleNamespace(provider=lambda x:x)
 with torch.no_grad():source=r.run_encoded(z,p);target=r.run_encoded(z,p,offset_provider=torch.full((2,3),.13))
 r.calls=0
 def summary(replay,encoded,prepared,state,index,**kwargs):return replay.single_call_encoded(encoded,prepared,latent_state=state,timestep_index=index).records
 env=dict(torch=torch,device=torch.device('cpu'),seed=seed,source_replays={seed:r},source_prepared={seed:p},clean_encoded=z,layout=layout,native_target_steps={seed:target},native_source_steps={seed:source},all_cells=cells,normalized_prediction_loss=norm,synchronized_gradient=sync,clear_cache=lambda *a:None,args=types.SimpleNamespace(pixel_score_mode='streamed'),encode_pixels=encode,feature_summary_encoded=summary,teacher_bank=lambda cell,offsets:torch.full_like(clean,.2+cell.timestep_index*.001),cpu_bank_loss=bankloss)
 tree=ast.parse((Q/'scripts/run_vidar_onpolicy_fulltrajectory_sp.py').read_text())
 main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
 funcs=[n for n in main.body if isinstance(n,ast.FunctionDef) and n.name in ('teacher_objective','pixel_objective')]
 module=ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0),*funcs],type_ignores=[])
 exec(compile(ast.fix_missing_locations(module),'original_objective_functions','exec'),env)
 return r,p,z,clean,layout,source,target,env
class Parity(unittest.TestCase):
 def check(self,seed,stage,steps=40):
  r,p,z,clean,layout,source,target,e=fixture(seed,steps)
  value=torch.full((2,3),.047) if stage=='teacher' else clean+.013
  v=value.clone().requires_grad_(True)
  if stage=='teacher':g0,a=e['teacher_objective'](v,gradient=True)
  else:g0,a=e['pixel_objective'](v,torch.zeros(2,3),gradient=True)
  self.assertEqual(r.calls,4*steps);r.calls=0
  v=value.clone().requires_grad_(True)
  if stage=='teacher':g1,b=teacher_gradient(replay=r,prepared=p,encoded=z,offsets=v,layout=layout,targets=target.predictions,references=source.predictions,normalized_prediction_loss=norm,synchronized_gradient=sync)
  else:g1,b=pixel_gradient(replay=r,prepared=p,pixels=v,encode_pixels=encode,bank_for_index=lambda i:e['teacher_bank'](types.SimpleNamespace(timestep_index=i),None),synchronized_gradient=sync,CrossAttentionRecorder=Recorder,distributed_pooled_trace_mapping=pool,cpu_bank_loss=bankloss)
  self.assertEqual(r.calls,2*steps);self.assertEqual(a['call_losses'],b['call_losses']);self.assertTrue(torch.equal(g0,g1))
  states=[]
  for g in (g0,g1):
   v=torch.nn.Parameter(value.clone());o=torch.optim.Adam([v],lr=.003 if stage=='teacher' else .001);v.grad=g.clone();torch.nn.utils.clip_grad_norm_([v],10.);o.step()
   states.append((v.detach(),o.state_dict()['state'][0]))
  self.assertTrue(torch.equal(states[0][0],states[1][0]))
  for k in states[0][1]:self.assertTrue(torch.equal(states[0][1][k],states[1][1][k]))
 def test_teacher1234(self):self.check(1234,'teacher')
 def test_teacher2234(self):self.check(2234,'teacher')
 def test_teacher3234(self):self.check(3234,'teacher')
 def test_pixel1234(self):self.check(1234,'pixel')
 def test_pixel2234(self):self.check(2234,'pixel')
 def test_pixel3234(self):self.check(3234,'pixel')
 def test_nondefault_horizons(self):
  for steps in (3,7):
   for stage in ('teacher','pixel'):
    with self.subTest(steps=steps,stage=stage):self.check(17,stage,steps)
if __name__=='__main__':unittest.main()

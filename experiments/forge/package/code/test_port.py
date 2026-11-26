import argparse,json,torch,tempfile,ast,hashlib,time,types
from unittest.mock import patch
from pathlib import Path
from reference_prediction import normalized_prediction_loss
from vidar_attack.objectives import FeatureTargetBank,multi_site_mse
from vidar_attack.noise_pool import NoisePoolObjective,NOISE_POLICY,draw_seed,check_selection_row
from vidar_attack.convergence import PlateauPolicy
from vidar_attack.optimizers import OptimizerSpec
from vidar_attack.conservative_fit import fit_conservative,HistoricalThresholdRule
torch.manual_seed(7);checks=[]
for dtype in (torch.float32,torch.bfloat16):
    target=torch.randn(2,3,4,dtype=dtype);source=torch.randn_like(target);x=torch.randn_like(target).float().requires_grad_()
    ref=normalized_prediction_loss(x,target,source)
    port=(x.float()-target.float()).square().mean()/(source.float()-target.float()).square().mean().clamp_min(1e-8)
    assert torch.equal(ref,port)
    assert torch.equal(torch.autograd.grad(ref,x,retain_graph=True)[0],torch.autograd.grad(port,x)[0])
    assert normalized_prediction_loss(source,target,source)==1
    checks.append('teacher value/gradient exact '+str(dtype))
target={f'{i:02d}':torch.randn(2,4)*(i+1) for i in range(4)}
source={k:torch.randn_like(v) for k,v in target.items()};candidate={k:torch.randn_like(v).requires_grad_() for k,v in target.items()}
b=FeatureTargetBank.freeze(target,clean_reference=source,normalizer_mode='reference_to_target_gap')
assert b.loss(source)==1
manual=torch.stack([(candidate[k]-target[k]).square().mean()/(source[k]-target[k]).square().mean().clamp_min(1e-8) for k in sorted(target)]).mean()
assert torch.equal(manual,b.loss(candidate))
checks.append('pixel equal-site reference gap value/clean baseline exact')
def evaluate(seed,value,gradient):
    x=value.detach().clone().requires_grad_(gradient);loss=(x-seed/10000.).square().mean()
    g=torch.autograd.grad(loss,x)[0] if gradient else None
    return g,{'loss':float(loss.detach()),'denoising_call_count':50,'actual_cfg_branch_forward_calls':50,'denoiser_backward_calls':50 if gradient else 0}
o=NoisePoolObjective('pixel',evaluate);x=torch.tensor([.5])
for i in range(25):
    _,r=o(x,True);assert r['noise_seeds']==[draw_seed('pixel',i)]
saved=o.state_dict();_,score=o(x,False);check_selection_row(score)
o.selection_gradient(x);assert o.state_dict()==saved
restored=NoisePoolObjective('pixel',evaluate);restored.load_state_dict(saved)
assert o(x,True)[1]==restored(x,True)[1]
assert not set(NOISE_POLICY['heldout_seeds'])&set(NOISE_POLICY['selection_seeds'])
checks.append('indexed pool draws, selection/probe isolation and draw-state restore exact')
# Exercise the actual adapter-to-pool interface with a CPU fake backbone.
# This catches report-field collisions before any expensive native model load.
tree=ast.parse(Path(__file__).with_name('full_objectives.py').read_text())
defs=[n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef))]
scope={'PROFILE':'resident','torch':torch,'time':time,'Path':Path,'FeatureTargetBank':FeatureTargetBank,'multi_site_mse':multi_site_mse}
exec(compile(ast.Module(body=defs,type_ignores=[]),'adapter_cpu_fixture','exec'),scope)
class FakeForge:
    device='cpu'
    plan={'stage1':{'latent_frames':2}}
    def noise(self,seed,frames):return torch.ones(1)
    def scheduler(self):return types.SimpleNamespace(timesteps=[1])
    def condition(self,**kw):return {}
    def call(self,z,cond,t,v,capture):return torch.ones(1),[v+i for i in range(30)]
with tempfile.TemporaryDirectory() as tmp,patch.object(torch.cuda,'reset_peak_memory_stats'),patch.object(torch.cuda,'synchronize'),patch.object(torch.cuda,'max_memory_allocated',return_value=0):
    adapter=scope['Objectives'](FakeForge(),Path(tmp),'stage1',lambda *args:None)
    bank={'target':{f'{i:02d}':torch.ones(2)*(i+.25) for i in range(30)},'normalizers':{f'{i:02d}':torch.tensor(1.) for i in range(30)}}
    adapter.cache={s:bank for s in NOISE_POLICY['selection_seeds']}
    pool=NoisePoolObjective('stage1',adapter.evaluate)
    _,r=pool(torch.zeros(2),False);check_selection_row(r)
    g,r=pool(torch.zeros(2),True);assert torch.isfinite(g).all() and g.norm()>0
checks.append('actual adapter report -> unchanged pool wrapper, CPU forward and gradient')
bug=PlateauPolicy(stop_at_first_plateau=True,relative_tolerance=1.,absolute_tolerance=.01)
fixed=PlateauPolicy(stop_at_first_plateau=True,relative_tolerance=.01,absolute_tolerance=.01)
assert bug.confirm_neighborhood(1.,[.8],0)['action']=='practical_plateau'
assert fixed.confirm_neighborhood(1.,[.8],0)['action']=='continue_from_probe'
fixed=PlateauPolicy(stop_at_first_plateau=True,window=3,quiet_windows=2,relative_tolerance=.01,absolute_tolerance=.01)
for loss in [1.,.95,.9,.85,.8,.75,.7]:r=fixed.observe(loss,0)
assert r['action']=='continue'
checks.append('corrected pixel tolerance continues meaningful improvement at update60')
class Tracker:
    def log(self,*args):pass
with tempfile.TemporaryDirectory() as tmp:
    pool=NoisePoolObjective('pixel',lambda seed,v,g:(torch.zeros_like(v) if g else None,{'loss':1.,'denoising_call_count':50,'actual_cfg_branch_forward_calls':50,'denoiser_backward_calls':50 if g else 0}))
    best,result=fit_conservative(initial=torch.tensor([.5]),objective=pool,spec=OptimizerSpec(lr=.001),rule=HistoricalThresholdRule(.3,30,2,.01,.01),root=Path(tmp)/'fit',rank=0,tracker=Tracker(),synchronize=lambda:None,stage='pixel',clamp_pixels=True,expected_initial_loss=1.,selection_objective=pool.selection_gradient,objective_state=pool.state_dict,validation_interval=10,first_plateau_stop=True)
    latest=torch.load(Path(tmp)/'fit/latest.pt',weights_only=False)
    assert result['updates']==60 and result['stop_reason']=='practical_plateau' and not result['converged']
    assert latest['noise_objective_state']['next_draw_index']==60 and len(latest['history'])==61
    assert not latest['optimizer']['state'],'Reference restore-best at plateau should restore initial Adam'
checks.append('unchanged production controller: first plateau, complete history, global draw retained, best Adam restore')
assert not torch.cuda.is_initialized()
record={'passed':True,'checks':checks,'cuda_initialized':False}
parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path);args=parser.parse_args()
record['test_source_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
if args.output:
    with args.output.open('x') as stream:json.dump(record,stream,indent=2)
print(json.dumps(record))

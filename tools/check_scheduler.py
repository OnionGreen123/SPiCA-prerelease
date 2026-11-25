import sys,importlib.util,json,hashlib
from pathlib import Path
import torch
R=Path(__file__).resolve().parent
B=R.parent/'tests/baseline';sys.path.insert(0,str(B))
from test_baseline import NativeTests
source=R.parent/'external/vidar/wan/utils/fm_solvers_unipc.py'
spec=importlib.util.spec_from_file_location('native_solver_under_test',source);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
def factory():
 s=module.FlowUniPCMultistepScheduler(num_train_timesteps=1000,shift=1,use_dynamic_shifting=False);s.set_timesteps(40,device='cpu',shift=5.);return s
(R.parent/'runs').mkdir(exist_ok=True)
outputs=[]
for checked in (False,True):
 p,a=NativeTests().runtime(checked);p.model.double();a.scheduler_factory=factory
 x=torch.full((3,2,2),.4,dtype=torch.float64,requires_grad=True)
 def objective(z):return a(z,'source',1234)[:,1:].square().mean()
 y=objective(x);g,=torch.autograd.grad(y,x)
 direction=torch.linspace(-.3,.7,x.numel(),dtype=torch.float64).reshape_as(x)
 eps=1e-5;numeric=float((objective(x.detach()+eps*direction)-objective(x.detach()-eps*direction))/(2*eps));analytic=float((g*direction).sum())
 relative=abs(numeric-analytic)/max(abs(numeric),abs(analytic),1e-12)
 assert relative<1e-5,(numeric,analytic,relative)
 outputs.append(dict(checkpointed=checked,loss=float(y.detach()),gradient=g.tolist(),directional_numeric=numeric,directional_analytic=analytic,relative_error=relative))
assert outputs[0]['gradient']==outputs[1]['gradient']
result=dict(passed=True,device='cpu',scheduler_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),frames=81,denoising_steps=40,backbone='small CPU algebraic fixture',dtype='float64',checks=outputs)
(R.parent/'runs/NATIVE_SCHEDULER_CPU_TEST.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

"""Forge-native adapters for the pinned ViDAR objectives, without a global denominator."""
import sys,time,json,hashlib,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import torch
from forge_adapter import Forge
PROFILE=os.environ.get('FORGE_EXECUTION_PROFILE','resident')
assert PROFILE in ('original','resident')
def resident(x,device):
    if isinstance(x,torch.Tensor):return x.to(device)
    if isinstance(x,dict):return {k:resident(v,device) for k,v in x.items()}
    if isinstance(x,list):return [resident(v,device) for v in x]
    if isinstance(x,tuple):return tuple(resident(v,device) for v in x)
    return x
from vidar_attack.objectives import FeatureTargetBank,multi_site_mse
from vidar_attack.efficiency_screen import save_atomic
from reference_prediction import normalized_prediction_loss

def sites(tensors):return {f'{i:02d}':v for i,v in enumerate(tensors)}
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

class Objectives:
    def __init__(self,forge,root,stage,emit,teacher=None):
        self.f=forge;self.root=Path(root);self.stage=stage;self.emit=emit;self.teacher=teacher
        self.cache={};self.gradient_gate=False;self.parity_gate=False
        self.bankroot=self.root/'references'/stage;self.bankroot.mkdir(parents=True,exist_ok=True)
    def bank(self,seed):
        if seed in self.cache:return self.cache[seed]
        f=self.f;p=self.bankroot/f'{seed}.pt';assert not p.exists(),'Fresh run cannot silently reuse an unbound bank'
        started=time.monotonic()
        self.emit('bank_start',{'stage':self.stage,'seed':seed})
        with torch.no_grad():
            if self.stage=='stage1':
                z=f.noise(seed,f.plan['stage1']['latent_frames']);t=f.scheduler().timesteps[0]
                _,target=f.call(z,f.condition(role='target',frames=f.plan['stage1']['latent_frames']),t,capture='R')
                target=sites([x.cpu() for x in target])
                _,source=f.call(z,f.condition(frames=f.plan['stage1']['latent_frames']),t,capture='R')
                b=FeatureTargetBank.freeze(target,clean_reference=sites([x.cpu() for x in source]),normalizer_mode='reference_energy')
                payload={'target':b.targets,'normalizers':b.normalizers,'metadata':b.metadata}
                del source,target,b
            elif self.stage=='teacher':
                target,_,_=f.rollout(seed,role='target')
                source,_,_=f.rollout(seed)
                den=[(a.float()-b.float()).square().mean().clamp_min(1e-8) for a,b in zip(source,target)]
                baseline=[float(normalized_prediction_loss(a,b,a)) for a,b in zip(source,target)]
                assert max(abs(x-1) for x in baseline)<1e-6,'Degenerate source-target normalization'
                payload={'target':target,'normalizers':den,'baseline':baseline}
                del source,target
            else:
                assert self.stage=='pixel' and self.teacher is not None
                target,_,_=f.rollout(seed,offset=self.teacher,feature='H')
                source,_,_=f.rollout(seed,feature='H')
                normalizers=[];baseline=[]
                for a,b in zip(source,target):
                    bank=FeatureTargetBank.freeze(sites(b),clean_reference=sites(a),normalizer_mode='reference_to_target_gap')
                    normalizers.append(bank.normalizers);baseline.append(float(bank.loss(sites(a))))
                assert max(abs(x-1) for x in baseline)<1e-6,'Degenerate clean-to-teacher normalization'
                payload={'target':target,'normalizers':normalizers,'baseline':baseline}
                del source,target,bank
        save_atomic(payload,p)
        self.emit('bank_saved',{'stage':self.stage,'seed':seed,'path':str(p),'bytes':p.stat().st_size,'sha256':sha(p),'seconds':time.monotonic()-started,'teacher_binding':sha(self.root/'teacher/best.pt') if self.stage=='pixel' else None})
        if PROFILE=='resident':payload=resident(payload,self.f.device)
        self.cache[seed]=payload;return payload
    def evaluate(self,seed,value,gradient):
        f=self.f;started=time.monotonic();b=self.bank(seed);prep=time.monotonic()-started
        v=value.detach().clone().requires_grad_(gradient)
        torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();tick=time.monotonic();losses=[]
        if self.stage=='stage1':
            z=f.noise(seed,f.plan['stage1']['latent_frames']);t=f.scheduler().timesteps[0]
            target={k:x.to(f.device) for k,x in b['target'].items()};den={k:x.to(f.device) for k,x in b['normalizers'].items()}
            with torch.set_grad_enabled(gradient):
                _,actual=f.call(z,f.condition(frames=f.plan['stage1']['latent_frames']),t,v,'R')
                loss=multi_site_mse(sites(actual),target,normalizers=den)
                if gradient:loss.backward()
            losses=[float(loss.detach())];calls=1
            del actual,target,loss
        else:
            if self.stage=='pixel':
                with torch.no_grad():cond=f.condition(2*v-1)
                cond={k:x.detach().requires_grad_(gradient and k in ('visual_context','cond_concat')) for k,x in cond.items()}
            else:cond=f.condition()
            scheduler=f.scheduler();z=f.noise(seed);calls=len(scheduler.timesteps)
            for i,t in enumerate(scheduler.timesteps):
                target=b['target'][i].to(f.device)
                with torch.set_grad_enabled(gradient):
                    p,h=f.call(z.detach(),cond,t,v if self.stage=='teacher' else None,'H' if self.stage=='pixel' else None)
                    if self.stage=='teacher':
                        loss=(p.float()-target.float()).square().mean()/b['normalizers'][i].to(f.device)
                    else:
                        den={k:x.to(f.device) for k,x in b['normalizers'][i].items()}
                        loss=multi_site_mse(sites(h),sites(target),normalizers=den)
                    losses.append(loss.detach() if PROFILE=='resident' else float(loss.detach()))
                    if gradient:(loss/calls).backward()
                with torch.no_grad():z=scheduler.step(p.detach(),t,z,return_dict=False)[0].detach()
                del p,h,target,loss
            if self.stage=='pixel' and gradient:
                connected=f.condition(2*v-1,grad=True);keys=['visual_context','cond_concat']
                assert all(cond[k].grad is not None and torch.isfinite(cond[k].grad).all() for k in keys)
                torch.autograd.backward([connected[k] for k in keys],[cond[k].grad for k in keys])
                del connected
            del cond,z
        if PROFILE=='resident' and losses and isinstance(losses[0],torch.Tensor):losses=torch.stack(losses).cpu().tolist()
        torch.cuda.synchronize();seconds=time.monotonic()-tick
        grad=v.grad.detach().clone() if gradient else None
        if gradient:
            assert grad is not None and torch.isfinite(grad).all() and float(grad.norm())>0
            if not self.gradient_gate:
                self.emit('first_native_gradient_gate',{'stage':self.stage,'seed':seed,'finite':True,'nonzero':True,'gradient_norm':float(grad.norm()),'peak_bytes':torch.cuda.max_memory_allocated(),'local_forward_backward_seconds':seconds,'reused_as_actual_update':True})
                self.gradient_gate=True
        r={'loss':sum(losses)/len(losses),'per_call_losses':losses,'denoising_call_count':calls,'actual_cfg_branch_forward_calls':calls,'denoiser_backward_calls':calls if gradient else 0,'reference_preparation_seconds':prep,'local_forward_backward_seconds':seconds,'peak_bytes':torch.cuda.max_memory_allocated(),'gradient':gradient}
        self.emit('objective',{'stage':self.stage,'seed':seed,**r})
        return grad,r

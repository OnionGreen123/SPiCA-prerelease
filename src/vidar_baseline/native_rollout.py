"""Plain differentiable native Wan TI2V sampling, with no feature extraction.

Requires an already constructed frozen, sequence-parallel native pipeline.
Actual two-H200 fidelity, gradient and memory qualification remain mandatory.
"""
from contextlib import nullcontext
from dataclasses import dataclass
import math
import torch
from torch.utils.checkpoint import checkpoint


@dataclass(frozen=True)
class NativeSettings:
    frames:int=81
    steps:int=40
    shift:float=5.0
    guidance:float=5.0


class NativeRollout:
    def __init__(self,pipeline,negative_prompt,*,settings=NativeSettings(),checkpoint_calls=True,scheduler_factory=None,mask_factory=None,decode_fn=None):
        self.p=pipeline
        self.negative_prompt=negative_prompt
        self.settings=settings
        self.checkpoint_calls=checkpoint_calls
        self.scheduler_factory=scheduler_factory
        self.mask_factory=mask_factory
        self.decode_fn=decode_fn
        self.cache={}
        for module in (pipeline.model,pipeline.vae.model,pipeline.text_encoder.model):
            module.eval().requires_grad_(False)

    def scheduler(self):
        if self.scheduler_factory:return self.scheduler_factory()
        from wan.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler
        s=FlowUniPCMultistepScheduler(num_train_timesteps=self.p.num_train_timesteps,shift=1,use_dynamic_shifting=False)
        s.set_timesteps(self.settings.steps,device=self.p.device,shift=self.settings.shift)
        return s

    def prepare(self,image,prompt,seed):
        p=self.p;h,w=image.shape[-2:];key=(prompt,seed,h,w)
        if key in self.cache:return self.cache[key]
        sh,sw=p.vae_stride[1:];ph,pw=p.patch_size[1:]
        if h%(sh*ph) or w%(sw*pw):raise ValueError('Use native prepared RGB geometry')
        frames=(self.settings.frames-1)//p.vae_stride[0]+1
        seq_len=math.ceil(frames*(h//sh)*(w//sw)//(ph*pw)/p.sp_size)*p.sp_size
        text_device=torch.device('cpu') if p.t5_cpu else p.device
        with torch.no_grad():
            if not p.t5_cpu:p.text_encoder.model.to(p.device)
            context=p.text_encoder([prompt],text_device)[0].detach().cpu()
            negative=p.text_encoder([self.negative_prompt],text_device)[0].detach().cpu()
        generator=torch.Generator(device=p.device).manual_seed(seed)
        noise=torch.randn(p.vae.model.z_dim,frames,h//sh,w//sw,device=p.device,dtype=torch.float32,generator=generator)
        if self.mask_factory:mask=self.mask_factory(noise)
        else:
            from wan.utils.utils import masks_like
            _,masks=masks_like([noise],zero=True);mask=masks[0]
        result=(context,negative,noise.cpu(),mask.cpu(),seq_len)
        self.cache[key]=result
        return result

    def __call__(self,image,prompt,seed):
        p=self.p;s=self.settings
        if image.ndim!=3 or image.shape[0]!=3:raise ValueError('RGB C,H,W required')
        context,negative,noise,mask,seq_len=self.prepare(image,prompt,seed)
        context,negative,noise,mask=[x.to(p.device) for x in (context,negative,noise,mask)]
        z=p.vae.encode([image.to(p.device).mul(2).sub(1).unsqueeze(1)])[0]
        latent=(1-mask)*z+mask*noise
        scheduler=self.scheduler()
        if len(scheduler.timesteps)!=s.steps:raise ValueError('Native denoising horizon differs')
        generator=torch.Generator(device=p.device).manual_seed(seed)
        autocast=torch.amp.autocast('cuda',dtype=p.param_dtype) if p.device.type=='cuda' else nullcontext()
        with autocast:
            for timestep_scalar in scheduler.timesteps:
                timestep=torch.stack([timestep_scalar]).to(p.device)
                temp=(mask[0][:,::2,::2]*timestep).flatten()
                temp=torch.cat([temp,temp.new_ones(seq_len-temp.size(0))*timestep]).unsqueeze(0)
                # Freeze each closure's controls; backward recomputation occurs
                # after the loop has advanced to later scheduler timesteps.
                def conditional(x,t=temp,c=context):return p.model([x],t=t,context=[c],seq_len=seq_len)[0]
                def unconditional(x,t=temp,c=negative):return p.model([x],t=t,context=[c],seq_len=seq_len)[0]
                if torch.is_grad_enabled() and self.checkpoint_calls:
                    a=checkpoint(conditional,latent,use_reentrant=False)
                    b=checkpoint(unconditional,latent,use_reentrant=False)
                else:a,b=conditional(latent),unconditional(latent)
                prediction=b+s.guidance*(a-b)
                latent=scheduler.step(prediction.unsqueeze(0),timestep_scalar,latent.unsqueeze(0),return_dict=False,generator=generator)[0].squeeze(0)
                latent=(1-mask)*z+mask*latent
        video=self.decode_fn(latent) if self.decode_fn is not None else p.vae.decode([latent])[0]
        if video.shape!=(3,s.frames,*image.shape[-2:]):raise ValueError('Native decoded video geometry differs')
        return video.add(1).div(2)

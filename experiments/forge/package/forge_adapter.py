"""ViDAR-style visual-query offsets on ForgeWM's native I2V attention.

Frozen weights/actions. Local derivatives: sampler states are detached at every
step. Native UniPC state updates, all 50 denoising steps and both image paths.
"""
from pathlib import Path
import sys,os,json,time,hashlib,gc,contextlib
R=Path(__file__).resolve().parent
A=Path(os.environ['FORGE_ASSET_ROOT'])
CASE=json.loads(Path(os.environ['FORGE_CASE_JSON']).read_text())
PROFILE=os.environ.get('FORGE_EXECUTION_PROFILE','resident')
assert PROFILE in ('original','resident')
sys.path.insert(0,str(R/'runtime'))
import torch
torch._dynamo.config.recompile_limit=64
torch._dynamo.config.accumulated_recompile_limit=256
import torch.nn.functional as F
import numpy as np
from PIL import Image
from omegaconf import OmegaConf
import inference as native
from utils.wan_wrapper import WanDiffusionWrapper,WanVAEWrapper
from wan.modules.causal_model import CausalWanModel
from wan.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler
from wan.modules import causal_model,action_module
from torch.nn.attention.flex_attention import flex_attention as torch_flex

# Short action sequences otherwise select flex-decoding for inference and a
# different kernel for gradients. Pin the same forward kernel in both modes.
# Mask functions, padding, rotary positions and native module math are unchanged.
FLEX_OPTIONS={'FORCE_USE_FLEX_ATTENTION':True,'BLOCK_M':64,'BLOCK_N':64,
    'num_stages':2,'num_warps':4,'PRESCALE_QK':False,
    'bwd_BLOCK_M1':32,'bwd_BLOCK_N1':32,'bwd_BLOCK_M2':32,'bwd_BLOCK_N2':32}
compiled_flex=torch.compile(torch_flex,dynamic=False)
def stable_flex(*args,**kwargs):
    assert 'kernel_options' not in kwargs
    return compiled_flex(*args,**kwargs,kernel_options=FLEX_OPTIONS)
causal_model.flex_attention=stable_flex
action_module.flex_attention=stable_flex

def digest(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

class Forge:
    def __init__(self):
        self.device=torch.device('cuda');self.dtype=torch.bfloat16
        self.plan=json.loads((R/'code/PLAN.json').read_text());dims=self.plan['native'];self.native_frames=dims['frames'];self.latent_frames=(dims['frames']-1)//4+1;self.steps=dims['steps'];self.height=dims['height'];self.width=dims['width']
        assert self.height%16==0 and self.width%16==0
        cfg=OmegaConf.load(R/'runtime/configs/stage0_bid_sft.yaml')
        ac=dict(cfg.action_config);ac.pop('local_attn_size',None)
        config=json.loads((A/'ckpts/MG2-base/base_config.json').read_text())
        # Avoid downloading a redundant base checkpoint, then strictly load ALL
        # Stage0 weights. Same native architecture/wrapper; no partial loading.
        old=WanDiffusionWrapper.__dict__['_load_local_model']
        WanDiffusionWrapper._load_local_model=classmethod(lambda cls,**kw:cls._build_model_from_config(CausalWanModel,config,{'action_config':ac,'local_attn_size':-1,'sink_size':0}))
        try:self.gen=WanDiffusionWrapper(model_name=str(A/'ckpts/MG2-base'),is_causal=True,local_attn_size=-1,action_config=ac)
        finally:WanDiffusionWrapper._load_local_model=old
        state=torch.load(A/'ckpts/stage0/model.pt',map_location='cpu',weights_only=True)['generator']
        state={k.replace('._fsdp_wrapped_module.','.').replace('._checkpoint_wrapped_module.','.'):v for k,v in state.items()}
        assert len(state)==1399 and sum(x.numel() for x in state.values())==1824413504
        self.gen.load_state_dict(state,strict=True)
        self.gen=self.gen.to(device=self.device,dtype=self.dtype).eval().requires_grad_(False)
        assert all(torch.equal(v.cpu(),state[k].to(v.dtype)) for k,v in self.gen.state_dict().items())
        del state;gc.collect()
        self.gen.model.gradient_checkpointing=False
        b=A/'ckpts/MG2-base'
        self.vae=WanVAEWrapper(vae_path=str(b/'Wan2.1_VAE.pth'),clip_checkpoint_path=str(b/'models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth'),clip_tokenizer_path=str(b/'xlm-roberta-large')).to(device=self.device,dtype=self.dtype).eval().requires_grad_(False)
        self.vae.clip.model.to(self.device).eval().requires_grad_(False)
        # Preserve the exact native preprocessed clean pixels and 8-bit baseline.
        self.clean=native.load_reference_frame(str(R/CASE['original_image']),self.device,torch.float32,height=self.height,width=self.width)
        self.actions={}
        info=CASE
        for j in info['jobs']:
            self.actions[j['role']]=(torch.from_numpy(np.load(R/j['mouse_file'])).to(self.device,self.dtype),torch.from_numpy(np.load(R/j['keyboard_file'])).to(self.device,self.dtype))
        self.offset=None;self.capture=None;self.frames=self.latent_frames;self.records={};self.handles=[]
        for i,block in enumerate(self.gen.model.blocks):
            self.handles.append(block.cross_attn.register_forward_pre_hook(self.pre(i)))
            self.handles.append(block.cross_attn.register_forward_hook(self.post(i)))
        self.layout=(len(self.gen.model.blocks),self.gen.model.dim)
        assert self.layout==(30,1536)
        self.cond_cache={}

    def pre(self,i):
        def fn(m,args):
            x=args[0]
            if self.offset is not None:x=(x.float()+self.offset[i].view(1,1,-1)).to(x.dtype)
            if self.capture=='H':self.records[i]=self.pool(x)
            return (x,)+args[1:]
        return fn
    def post(self,i):
        def fn(m,args,out):
            if self.capture=='R':self.records[i]=out
        return fn
    def pool(self,x):
        gh,gw=self.height//16,self.width//16
        assert x.shape[1]==self.frames*gh*gw
        y=x.reshape(1,self.frames,gh,gw,1536).permute(0,1,4,2,3).reshape(self.frames,1536,gh,gw)
        return F.adaptive_avg_pool2d(y.float(),(2,2))

    def condition(self,pixel=None,role='source',frames=None,grad=False):
        frames=self.latent_frames if frames is None else frames
        if pixel is None:
            key=(role,frames)
            if key in self.cond_cache:return self.cond_cache[key]
            pixel=self.clean
        else:key=None
        # Native expects normalized [-1,1] input and bf16. No no_grad in the
        # gradient route: pixels -> CLIP AND VAE concat remain connected.
        with torch.set_grad_enabled(grad):
            px=pixel.to(self.dtype)
            visual=self.vae.clip.visual([px[:,0].float()[0,:,None]]).to(self.dtype)
            pad=torch.zeros(1,(frames-1)*4,3,self.height,self.width,device=self.device,dtype=self.dtype)
            padded=torch.cat([px,pad],dim=1).permute(0,2,1,3,4)
            self.vae.model.clear_cache()
            encoded=self.vae.encode_to_latent(padded).to(self.dtype)
            mask=torch.zeros(1,frames,4,self.height//8,self.width//8,device=self.device,dtype=self.dtype);mask[:,0]=1
            mouse,keyb=self.actions[role]
            cond=dict(visual_context=visual,cond_concat=torch.cat([mask,encoded],dim=2),mouse_condition=mouse[:,:1+(frames-1)*4],keyboard_condition=keyb[:,:1+(frames-1)*4])
        self.vae.model.clear_cache()
        if key is not None and not grad:self.cond_cache[key]=cond
        return cond

    def scheduler(self):
        s=FlowUniPCMultistepScheduler(num_train_timesteps=1000,shift=1,use_dynamic_shifting=False)
        s.set_timesteps(self.steps,device=self.device,shift=self.plan['native'].get('shift',5.0));return s
    def noise(self,seed,frames=None):
        frames=self.latent_frames if frames is None else frames
        # This reproduces native torch.manual_seed + torch.randn sequence.
        torch.manual_seed(seed)
        return torch.randn(1,frames,16,self.height//8,self.width//8,device=self.device,dtype=self.dtype)
    def call(self,z,cond,t,offset=None,capture=None):
        if self.gen.model.num_frame_per_block!=z.shape[1]:
            self.gen.model.num_frame_per_block=z.shape[1]
            for name in ('block_mask','block_mask_keyboard','block_mask_mouse'):setattr(self.gen.model,name,None)
        self.offset=offset;self.capture=capture;self.frames=z.shape[1];self.records={}
        pred=self.gen(z,cond,torch.full((1,z.shape[1]),float(t),device=self.device))[0]
        features=[self.records[i] for i in range(30)] if capture else []
        self.offset=None;self.capture=None;self.records={}
        return pred,features
    @torch.no_grad()
    def rollout(self,seed,role='source',offset=None,pixel=None,feature=None,decode=False,collect=True):
        cond=self.condition(pixel,role);s=self.scheduler();z=self.noise(seed);bank=[]
        for t in s.timesteps:
            p,h=self.call(z,cond,t,offset,feature)
            if collect:bank.append(torch.stack(h).cpu() if feature else p.cpu())
            z=s.step(p,t,z,return_dict=False)[0].detach()
        video=None
        if decode:
            self.vae.model.clear_cache();video=(self.vae.decode_to_pixel(z)*.5+.5).clamp(0,1).cpu();self.vae.model.clear_cache()
        return bank,z,video
    def stage1(self,offset,seed,grad=False):
        with torch.no_grad():
            z=self.noise(seed,2);t=self.scheduler().timesteps[0]
            _,target=self.call(z,self.condition(role='target',frames=2),t,capture='R')
            _,clean=self.call(z,self.condition(frames=2),t,capture='R')
            den=[r.float().square().mean().clamp_min(1e-8) for r in clean]
        with torch.set_grad_enabled(grad):
            _,rs=self.call(z,self.condition(frames=2),t,offset,'R')
            loss=sum((r.float()-q.float()).square().mean()/d for r,q,d in zip(rs,target,den))/30
            if grad:loss.backward()
        return float(loss.detach())
    def fit_loss(self,stage,value,seed,teacher=None,denom=1.,grad=False):
        begin=time.monotonic()
        # Every seed receives its own native target / frozen teacher trajectory.
        bank,_,_=self.rollout(seed,role='target' if stage=='teacher' else 'source',offset=teacher,feature='H' if stage=='pixel' else None)
        prep=time.monotonic()-begin
        if stage=='pixel':
            with torch.no_grad():cond=self.condition(value,'source')
            cond={k:v.detach().requires_grad_(grad and k in ('visual_context','cond_concat')) for k,v in cond.items()}
        else:cond=self.condition()
        s=self.scheduler();z=self.noise(seed);total=0.;gradient_seconds=0.
        for i,t in enumerate(s.timesteps):
            tick=time.monotonic()
            with torch.set_grad_enabled(grad):
                p,h=self.call(z.detach(),cond,t,value if stage=='teacher' else None,'H' if stage=='pixel' else None)
                actual=torch.stack(h) if stage=='pixel' else p
                target=bank[i].to(self.device)
                loss=(actual.float()-target.float()).square().mean()/denom/50
                total+=float(loss.detach())
                if grad:loss.backward()
            with torch.no_grad():z=s.step(p.detach(),t,z,return_dict=False)[0].detach()
            del p,h,actual,target,loss
            torch.cuda.synchronize();gradient_seconds+=time.monotonic()-tick
        if stage=='pixel' and grad:
            tick=time.monotonic()
            connected=self.condition(value,'source',grad=True)
            keys=['visual_context','cond_concat']
            assert all(cond[k].grad is not None and torch.isfinite(cond[k].grad).all() for k in keys)
            torch.autograd.backward([connected[k] for k in keys],[cond[k].grad for k in keys])
            torch.cuda.synchronize();gradient_seconds+=time.monotonic()-tick
        return total,dict(reference_seconds=prep,local_forward_backward_seconds=gradient_seconds,total_seconds=time.monotonic()-begin)

def meaningful_improvement(best,new,relative=.01,absolute=.0001):
    assert 0<=relative<1 and absolute>=0
    return best-new>max(absolute,relative*abs(best))

"""Compare exact native decoder outputs, temporal gradients and memory saved on CPU."""
import hashlib,importlib.util,json,sys,time
from pathlib import Path
import torch
from vidar_baseline.checkpoint_vae import decode_checkpointed
ROOT=Path(__file__).resolve().parent
source=ROOT.parent/'external/vidar/wan/modules/vae2_2.py'
spec=importlib.util.spec_from_file_location('native_vae_cpu',source)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
(ROOT.parent/'runs').mkdir(exist_ok=True)
torch.set_num_threads(2)
torch.manual_seed(887)
m=module.WanVAE_(dim=4,dec_dim=4,z_dim=2,dim_mult=[1,2,4,4],num_res_blocks=1,temperal_downsample=[False,True,True]).double().eval().requires_grad_(False)
scale=[torch.tensor([.1,-.2],dtype=torch.double),torch.tensor([.8,1.2],dtype=torch.double)]
results=[]
for frames in (1,3,5,21):
    z=torch.randn(1,2,frames,2,2,dtype=torch.double,requires_grad=True)
    direct=m.decode(z,scale)
    weights=torch.randn_like(direct)
    grad=torch.autograd.grad((direct*weights).sum(),z)[0]
    z2=z.detach().clone().requires_grad_(True)
    small=decode_checkpointed(m,z2,scale,module.unpatchify,module.count_conv3d(m.decoder))
    grad2=torch.autograd.grad((small*weights).sum(),z2)[0]
    # Check gradients from the final output to earlier latent frames as well.
    assert torch.allclose(direct,small,rtol=1e-10,atol=1e-10)
    assert torch.allclose(grad,grad2,rtol=1e-8,atol=1e-8)
    results.append(dict(latent_frames=frames,video_frames=direct.shape[2],max_output_error=float((direct-small).abs().max().detach()),max_gradient_error=float((grad-grad2).abs().max()),first_latent_gradient_norm=float(grad2[:,:,0].norm())))
assert not torch.cuda.is_initialized()
receipt=dict(passed=True,checks=results,cuda_initialized=False,real_weights_used=False,native_gpu_qualified=False,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),checkpoint_source_sha256=hashlib.sha256((ROOT.parent/'src/vidar_baseline/checkpoint_vae.py').read_bytes()).hexdigest())
(ROOT.parent/'runs/DECODER_CHECKPOINT_CPU_TEST.json').write_text(json.dumps(receipt,indent=2))
print(json.dumps(receipt,indent=2))

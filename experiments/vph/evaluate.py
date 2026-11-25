"""Native ViDAR TI2V UniPC/CFG rollout; always uses the full configured video."""
import torch


@torch.no_grad()
def rollout(model, vae, initial_rgb, context, negative_context, config, seed=1234):
    from wan.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler
    from adapter import encode_checkpointed
    frames, h, w = config['frames'], config['height'], config['width']
    rng = torch.Generator(device='cuda').manual_seed(seed)
    latent = torch.randn(48, (frames-1)//4+1, h//16, w//16, generator=rng,device='cuda')
    first = encode_checkpointed(vae,initial_rgb[:,None]*2-1,False)
    latent[:,:1] = first
    seq_len = latent.shape[1]*latent.shape[2]*latent.shape[3]//4
    scheduler = FlowUniPCMultistepScheduler(num_train_timesteps=1000,shift=1,use_dynamic_shifting=False)
    scheduler.set_timesteps(config['evaluation_sampling_steps'],device='cuda',shift=config['evaluation_shift'])
    first_tokens = h*w//(16*16*4)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        for index,t in enumerate(scheduler.timesteps):
            times = torch.ones(1,seq_len,device='cuda',dtype=torch.float32)*t
            times[:,:first_tokens]=0
            cond = model([latent],t=times,context=[context],seq_len=seq_len)[0]
            uncond = model([latent],t=times,context=[negative_context],seq_len=seq_len)[0]
            pred = uncond+config['evaluation_guide_scale']*(cond-uncond)
            latent = scheduler.step(pred[None],t,latent[None],return_dict=False,generator=rng)[0][0]
            latent[:,:1]=first
            del cond,uncond,pred
            if index%5==0 or index==len(scheduler.timesteps)-1:
                torch.cuda.synchronize();print(f'NATIVE_EVAL_STEP {index+1}/{len(scheduler.timesteps)}',flush=True)
    return latent


def save_video(video,path,fps):
    import imageio.v2 as imageio
    # Native output C,T,H,W; encode original output directly, no reencoding.
    writer=imageio.get_writer(str(path),fps=fps,codec='libx264',quality=8,macro_block_size=1)
    try:
        for frame in video.detach().float().clamp(-1,1).cpu().permute(1,2,3,0):
            writer.append_data(((frame+1)*127.5).round().byte().numpy())
    finally: writer.close()

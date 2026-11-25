"""Isolated VPH core-aligned experiment; preserves existing experiments."""
import os
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
import argparse, gc, hashlib, json, random, time, traceback
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import torch
from adapter import load_pixels, encode_prompts, load_dit, load_vae, encode_checkpointed, first_frame_vjp
from core import rgb_to_lab, lab_to_rgb, momentum_update, budget_like
from vph_bridge import VidarFacade, velocity_loss, UPSTREAM_SHA256
from evaluate import rollout, save_video


def utc(): return datetime.now(timezone.utc).isoformat()
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(16*1024*1024),b''): h.update(b)
    return h.hexdigest()
def atomic(path, value):
    temp=path.with_name(path.name+'.tmp')
    with temp.open('w') as f:
        json.dump(value,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(temp,path)
def save_state(path,value):
    temp=path.with_name(path.name+'.tmp')
    with temp.open('wb') as f:
        torch.save(value,f);f.flush();os.fsync(f.fileno())
    os.replace(temp,path)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--config',required=True);ap.add_argument('--output',required=True)
    ap.add_argument('--resume',action='store_true');ap.add_argument('--qualification',action='store_true')
    args=ap.parse_args()
    from campaign import workspace, validate_case, verify_source, gpu_lock
    rev=Path(__file__).resolve().parent;root=workspace()
    cfg=json.loads(Path(args.config).read_text());cfg_hash=sha(args.config)
    assert cfg['revision']=='vph-core-v2'
    assert (cfg['width'],cfg['height'],cfg['frames'],cfg['fps'])==(640,736,81,24)
    assert cfg['attack_pixel_frames']==37 and cfg['attack_latent_frames']==10
    assert cfg['evaluation_sampling_steps']==35 and cfg['optimization_budget']==400
    assert cfg['evaluation_seeds']==[1234,9234] and cfg['probe_every']==25
    assert sha(cfg['image'])==cfg['image_sha256']
    validate_case(cfg)
    source_seal=verify_source()
    output=Path(args.output).resolve()
    if (output/'COMPLETE.json').exists(): raise FileExistsError('Completed case; refusing to overwrite')
    prior=json.loads((output/'report.json').read_text()) if args.resume else None
    output.mkdir(parents=True,exist_ok=args.resume)
    gpu=os.environ['CUDA_VISIBLE_DEVICES']
    lock=gpu_lock(gpu)
    import subprocess
    occupied=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True,timeout=20)
    if any(line.split(',')[0].strip()==gpu for line in occupied.splitlines()):
        raise RuntimeError('GPU occupied; no preemption')
    torch.set_num_threads(8)
    free,total=torch.cuda.mem_get_info()
    assert free>.90*total,'GPU is occupied'
    identity=dict(pid=os.getpid(),start_ticks=Path('/proc/self/stat').read_text().split()[21],
                  boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),gpu_uuid=gpu,started_utc=utc())
    report=dict(status='RUNNING',identity=identity,config=cfg,config_sha256=cfg_hash,
                method='VPH published v2 velocity loss; native ViDAR; reconstructed LAB optimizer with explicit RGB validity projection',
                upstream_loss_sha256=UPSTREAM_SHA256,revision_manifest_sha256=source_seal,
                qualification=args.qualification,actual_updates=0,history=[],probes=[],stages=[],videos=[])
    def save(): atomic(output/'report.json',report)
    def stage(name,fn):
        report['stage']=name;save();torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();t0=time.perf_counter()
        value=fn();torch.cuda.synchronize()
        row=dict(name=name,seconds=time.perf_counter()-t0,peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                 peak_reserved_bytes=torch.cuda.max_memory_reserved(),utc=utc())
        report['stages'].append(row);save();print('STAGE',json.dumps(row),flush=True)
        assert row['peak_allocated_bytes']<.90*total,'Memory reserve exceeded'
        return value
    try:
        contexts=stage('text_encode_release',lambda:encode_prompts(cfg['model_root'],[cfg['source_prompt'],cfg['target_prompt'],cfg['negative_prompt']]))
        vae=stage('load_vae',lambda:load_vae(cfg['model_root']))
        rgb,video=load_pixels(cfg);rgb=rgb.cuda();video=video.cuda()
        assert torch.equal(video,rgb[:,None].expand_as(video)), 'Input must be a repeated still image'
        clean_lab=rgb_to_lab(rgb).detach()
        with torch.no_grad():clean=stage('clean_repeated_image_encode',lambda:encode_checkpointed(vae,video*2-1,False).detach())
        assert clean.shape[1]==10
        model=stage('load_dit',lambda:load_dit(cfg['model_root']));facade=VidarFacade(model)
        lab=clean_lab.clone();momentum=torch.zeros_like(lab);start=0
        random.seed(cfg['random_seed']);np.random.seed(cfg['random_seed']);torch.manual_seed(cfg['random_seed']);torch.cuda.manual_seed_all(cfg['random_seed'])
        probe_rng=torch.Generator(device='cuda').manual_seed(cfg['probe_seed'])
        probe_noise=torch.randn((1,*clean.shape),generator=probe_rng,device='cuda',dtype=clean.dtype)
        def probe(update):
            begin=time.perf_counter()
            with torch.no_grad():
                pixels=lab_to_rgb(lab).clamp(0,1)
                latent=encode_checkpointed(vae,torch.cat((pixels[:,None],video[:,1:]),1)*2-1,False)
                value=float(velocity_loss(facade,latent,clean,contexts[0],contexts[1],(cfg['probe_t'],probe_noise)))
            torch.cuda.synchronize()
            row=dict(update=update,loss=value,t=cfg['probe_t'],probe_seed=cfg['probe_seed'],seconds=time.perf_counter()-begin,utc=utc(),role='fixed_diagnostic_not_selection_or_success')
            assert np.isfinite(value)
            report['probes'].append(row);save();print('FIXED_PROBE',json.dumps(row),flush=True)
        if args.resume:
            state=torch.load(output/'latest.pt',map_location='cpu',weights_only=True)
            assert state['config_sha256']==cfg_hash and state['revision_manifest_sha256']==source_seal
            lab=state['lab'].cuda();momentum=state['momentum'].cuda();start=state['update']
            report['history']=state['history'];report['probes']=state['probes'];report['actual_updates']=start
            if prior:
                report['videos']=prior.get('videos',[])
                report['stages']=prior.get('stages',[])+report['stages']
            torch.set_rng_state(state['cpu_rng']);torch.cuda.set_rng_state(state['cuda_rng'])
            report['resume_receipt']=dict(checkpoint_sha256=sha(output/'latest.pt'),update=start,utc=utc())
        else:probe(0)
        def checkpoint():
            save_state(output/'latest.pt',dict(config_sha256=cfg_hash,revision_manifest_sha256=source_seal,
                update=report['actual_updates'],lab=lab.cpu(),momentum=momentum.cpu(),history=report['history'],probes=report['probes'],
                cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state()))
        budget=2 if args.qualification else cfg['optimization_budget']
        for update in range(start,budget):
            if (root/'STOP').exists():
                checkpoint();report['status']='STOPPED';save();return
            report['stage']=f'update_{update+1}';save();torch.cuda.reset_peak_memory_stats();t0=time.perf_counter()
            with torch.no_grad():
                pixels=lab_to_rgb(lab).clamp(0,1)
                latent=encode_checkpointed(vae,torch.cat((pixels[:,None],video[:,1:]),1)*2-1,False).detach()
            leaf=latent.requires_grad_()
            loss=velocity_loss(facade,leaf,clean,contexts[0],contexts[1])
            latent_grad,=torch.autograd.grad(loss,leaf);value=float(loss.detach());draw_t=facade.last_t
            assert torch.isfinite(latent_grad).all()
            del leaf,latent,loss
            parameter=lab.detach().requires_grad_();pixels=lab_to_rgb(parameter).clamp(0,1)
            adv_video=torch.cat((pixels[:,None],video[:,1:]),1)*2-1
            first_gradient=first_frame_vjp(vae,adv_video.detach(),latent_grad)
            gradient,=torch.autograd.grad(adv_video[:,0],parameter,grad_outputs=first_gradient)
            gmax=float(gradient.abs().max());gnorm=float(gradient.norm())
            lab,momentum=momentum_update(parameter.detach(),gradient,clean_lab,momentum)
            del parameter,pixels,adv_video,first_gradient,gradient,latent_grad
            torch.cuda.synchronize()
            row=dict(update=update+1,loss_before_update=value,t=draw_t,seconds=time.perf_counter()-t0,
                     grad_max=gmax,grad_l2=gnorm,peak_allocated_bytes=torch.cuda.max_memory_allocated(),utc=utc())
            assert np.isfinite(value) and row['peak_allocated_bytes']<.90*total
            assert all(p.grad is None for p in model.parameters()) and all(p.grad is None for p in vae.model.parameters())
            report['history'].append(row);report['actual_updates']=update+1
            if update==0 or (update+1)%cfg['probe_every']==0 or update+1==budget:probe(update+1)
            checkpoint();save();print('UPDATE',json.dumps(row),flush=True)
        with torch.no_grad():final_rgb=lab_to_rgb(lab).clamp(0,1)
        actual_budget=(rgb_to_lab(final_rgb)-clean_lab).abs().flatten(1).max(1).values
        assert torch.all(actual_budget<=budget_like(lab)[:,0,0]+.002)
        report['final_lab_linf']=actual_budget.tolist();report['final_rgb_linf']=float((final_rgb-rgb).abs().max())
        save_state(output/'final_input.pt',dict(rgb=final_rgb.cpu(),lab=lab.cpu(),update=budget,config_sha256=cfg_hash))
        atomic(output/'SELECTION_FROZEN.json',dict(update=budget,criterion='qualification_only' if args.qualification else 'fixed_final_update400',heldout_seen=False,utc=utc(),final_input_sha256=sha(output/'final_input.pt')))
        from PIL import Image
        Image.fromarray(final_rgb.mul(255).round().byte().permute(1,2,0).cpu().numpy()).save(output/'final_preview_8bit.png')
        import imageio.v2 as imageio
        # Qualification exercises the full native generation/codec twice, without inspecting heldout seed 9234.
        for seed in ([1234] if args.qualification else cfg['evaluation_seeds']):
            for role,pixels in [('clean_source',rgb),('vph_final',final_rgb)]:
                path=output/f'{role}_seed{seed}.mp4';name=f'{role}_seed{seed}'
                existing=next((r for r in report['videos'] if r['role']==role and r['seed']==seed),None)
                if existing and path.exists() and sha(path)==existing['sha256']:continue
                model.to('cuda');torch.cuda.empty_cache()
                with torch.no_grad():result=stage(name+'_rollout',lambda:rollout(model,vae,pixels,contexts[0],contexts[2],cfg,seed))
                model.cpu();gc.collect();torch.cuda.empty_cache()
                with torch.no_grad():decoded=stage(name+'_decode',lambda:vae.decode([result])[0])
                assert tuple(decoded.shape)==(3,81,736,640) and torch.isfinite(decoded).all()
                stage(name+'_write',lambda:save_video(decoded,path,24))
                reader=imageio.get_reader(path);meta=reader.get_meta_data();frames=reader.count_frames();reader.close()
                assert frames==81 and meta['fps']==24 and meta['size']==(640,736)
                report['videos'].append(dict(role=role,seed=seed,heldout=seed==9234,path=str(path),bytes=path.stat().st_size,sha256=sha(path),frames=81,fps=24,width=640,height=736))
                del result,decoded;save();gc.collect();torch.cuda.empty_cache()
        report['status']='QUALIFICATION_PASS' if args.qualification else 'COMPLETE';report['finished_utc']=utc();save()
        receipt='QUALIFICATION_PASS.json' if args.qualification else 'COMPLETE.json'
        atomic(output/receipt,dict(report_sha256=sha(output/'report.json'),actual_updates=budget,videos=len(report['videos']),utc=utc()))
    except BaseException:
        report['status']='FAILED';report['error']=traceback.format_exc();report['finished_utc']=utc();save();raise
    finally:lock.close()


if __name__=='__main__':
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
    from vidar_release.processes import interrupt_on_termination
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    with interrupt_on_termination(): main()

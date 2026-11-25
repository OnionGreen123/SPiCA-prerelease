"""One actual zero-d0/fresh-Adam fit per registered full-pipeline experiment."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vidar_attack.efficiency_screen import save_atomic
from vidar_attack.optimizers import OptimizerSpec, build_optimizer
from vidar_attack.replay import GradientWanI2VReplay, WanI2VReplaySpec, prepare_pil_pixels
from vidar_attack.study import VidarK1Study
from vidar_attack.tracking import RunTracker
from run_vidar_stage1_optimizer_screen import save_video


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--reference-config', required=True)
    p.add_argument('--mass-sample-plan')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--image', required=True)
    p.add_argument('--family', choices=['momentum_pgd','lion','adam'], required=True)
    p.add_argument('--wandb-run-prefix', default='vidar-fresh-three-stage')
    p.add_argument('--run-date', default='20261007')
    a = p.parse_args()
    ref = json.loads(Path(a.reference_config).read_text())
    mass_plan = None
    if a.mass_sample_plan:
        from vidar_attack.mass_registration import load, validate_policy, validate_sample, sha,MODEL,NATIVE
        mass_plan=load(a.mass_sample_plan);validate_policy(mass_plan['policy']);validate_sample(mass_plan,check_files=True)
        if a.image!=mass_plan['image']['path'] or ref['source_prompt']!=mass_plan['source_prompt'] or ref['target_prompt']!=mass_plan['target_prompt']:
            raise ValueError('Stage1 sample inputs differ')
        if not os.environ.get('VIDAR_SAMPLE_EVENT_SPOOL'):raise ValueError('One parent W&B tracker is required')
        expected={**MODEL,**NATIVE,'frame_num':5,'sampling_steps':1,'seed':1234,
                  'source_prompt':mass_plan['source_prompt'],'target_prompt':mass_plan['target_prompt']}
        if ref!=expected or a.family!='adam':raise ValueError('Stage1 method/model/native controls changed')
    if (ref['frame_num'],ref['sampling_steps'],ref['seed']) != (5,1,1234):
        raise ValueError('Registered d0 settings differ')
    a.output.mkdir(parents=True, exist_ok=False)
    if mass_plan:
        from vidar_attack.mass_process_provenance import save_identity
        save_identity(a.output/'worker-process-identity.json',phase='d0',sample_id=mass_plan['sample_id'])
    started = time.monotonic()
    torch.cuda.set_device(0); device = torch.device('cuda:0')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    os.environ['WANDB_MODE'] = 'disabled'
    from wan.configs import WAN_CONFIGS
    from wan.textimage2video import WanTI2V
    cfg = WAN_CONFIGS['ti2v-5B']
    pipeline = WanTI2V(config=cfg,checkpoint_dir=ref['ckpt_dir'],pt_dir=ref['vidar_pt'],
        device_id=0,rank=0,t5_cpu=False,init_on_cpu=True,convert_model_dtype=True)
    pipeline.model.to(device).eval().requires_grad_(False)
    pipeline.vae.model.eval().requires_grad_(False)
    pipeline.text_encoder.model.eval().requires_grad_(False)
    clean = prepare_pil_pixels(pipeline,Image.open(a.image).convert('RGB'),max_area=ref['max_area'])
    common = {k:ref[k] for k in ('frame_num','sampling_steps','seed','max_area','shift','guide_scale')}
    common['negative_prompt'] = ref['negative_prompt'] or pipeline.sample_neg_prompt
    source = GradientWanI2VReplay(pipeline,WanI2VReplaySpec(prompt=ref['source_prompt'],**common))
    target = GradientWanI2VReplay(pipeline,WanI2VReplaySpec(prompt=ref['target_prompt'],**common))
    sp,tp=source.prepare(clean),target.prepare(clean)
    if not torch.equal(sp.noise,tp.noise): raise RuntimeError('d0 paired noise differs')
    study=VidarK1Study(source_replay=source,source_prepared=sp,target_replay=target,
                     target_prepared=tp,clean_pixels=clean)
    from vidar_attack.noise_pool import NOISE_POLICY,draw_seed
    from vidar_attack.noise_residency import SingleNoiseResidency
    residency=SingleNoiseResidency(clean.device,a.output/'noise-residency.jsonl')
    residency.add(1234,dict(source=sp,target=tp))
    studies={1234:study};prepared_pool={1234:sp}
    for noise_seed in NOISE_POLICY['training_seeds']:
        if noise_seed==1234:continue
        seed_common={**common,'seed':noise_seed}
        sr=GradientWanI2VReplay(pipeline,WanI2VReplaySpec(prompt=ref['source_prompt'],**seed_common))
        tr=GradientWanI2VReplay(pipeline,WanI2VReplaySpec(prompt=ref['target_prompt'],**seed_common))
        spn,tpn=sr.prepare(clean),tr.prepare(clean)
        if not torch.equal(spn.noise,tpn.noise):raise RuntimeError('Noise pool source/target pairing differs')
        studies[noise_seed]=VidarK1Study(source_replay=sr,source_prepared=spn,target_replay=tr,target_prepared=tpn,clean_pixels=clean)
        prepared_pool[noise_seed]=spn
        residency.add(noise_seed,dict(source=spn,target=tpn))
    config={**ref,'image':a.image,'output_dir':str(a.output),
        'source_revision':(ROOT/'SOURCE_REVISION').read_text().strip(),
        'stage_cap_hours':0,'initialization':'exact_zero_fresh_adam',
        'pipeline_family':a.family,'d0_updates':300,'optimizer':OptimizerSpec(name='adam',lr=.01).config(),
        'noise_sha256':hashlib.sha256(sp.noise.cpu().contiguous().numpy().tobytes()).hexdigest(),
        'noise_pool':NOISE_POLICY,'validation_interval_updates':10,'control_media_scope':'INCOMPLETE d0 diagnostic: 5 frames / ONE denoising call; not a full native rollout'}
    if mass_plan:
        config.update(sample_id=mass_plan['sample_id'],mass_sample_plan_sha256=sha(a.mass_sample_plan),measured_initial_loss_not_forced=True)
    tracker=RunTracker(a.output,project='vidar-attack',entity=None,
        run_name=a.wandb_run_prefix+'-'+a.family+'-d0-'+a.run_date,config=config,enable_wandb=False)
    native_calls=[0]
    def count_forward(*unused):native_calls[0]+=1
    forward_hook=pipeline.model.register_forward_hook(count_forward)
    try:
        residency.activate(1234)
        controls=study.capture_native_controls(decode=True)
        residency.payloads[1234]['controls']=controls
        from vidar_attack.teacher_lr_study import tensor_sha
        pool_manifest={}
        for noise_seed,seed_study in studies.items():
            residency.activate(noise_seed)
            c=controls if noise_seed==1234 else seed_study.capture_native_controls(decode=False)
            residency.payloads[noise_seed]['controls']=c
            if c.offset_layout.site_names!=controls.offset_layout.site_names:raise ValueError('Noise-specific layout differs')
            path=a.output/f'noise-{noise_seed}-controls.pt'
            save_atomic({'noise':prepared_pool[noise_seed].noise.cpu(),'source_latent':c.source.latent.cpu(),
                'target_latent':c.target.latent.cpu(),'target_bank':c.target_bank.state_dict(),
                'offset_sites':c.offset_layout.site_names,'seed':noise_seed},path)
            pool_manifest[str(noise_seed)]=dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                noise_tensor_sha256=tensor_sha(prepared_pool[noise_seed].noise))
        residency.offload()
        (a.output/'noise-pool.json').write_text(json.dumps(dict(policy=NOISE_POLICY,seeds=pool_manifest),indent=2))
        if native_calls[0]!=12:raise RuntimeError('Stage1 paired pool control count differs')
        for name,value in [('source',controls.source),('target',controls.target)]:
            path=a.output/('native_'+name+'.mp4');save_video(value.video,path,cfg.sample_fps)
            if mass_plan:save_atomic({'video':value.video.detach().cpu(),'scope':'INCOMPLETE5frames_ONEcall'},a.output/('native_'+name+'_raw.pt'))
            tracker.log_video('d0_INCOMPLETE_5frames_ONE_denoising_call',name,path,fps=cfg.sample_fps)
        save_atomic({'clean_pixels':clean.cpu(),'source_latent':controls.source.latent.cpu(),
            'target_latent':controls.target.latent.cpu(),'offset_sites':controls.offset_layout.site_names,
            'target_bank':controls.target_bank.state_dict(),'config':config},a.output/'controls.pt')
        save_atomic({'noise':sp.noise.cpu(),'noise_sha256':config['noise_sha256']},a.output/'fixed-noise.pt')
        parameter=torch.nn.Parameter(controls.offset_layout.zeros(device=device,dtype=torch.float32))
        initial=parameter.detach().cpu().clone()
        optimizer=build_optimizer([parameter],OptimizerSpec(name='adam',lr=.01))
        best_loss=float('inf');best_update=0;history=[]
        setup_seconds=time.monotonic()-started
        previous_training=None
        for update in range(301):
            optimizer.zero_grad(set_to_none=True)
            per_seed={};value=None
            if update%10==0:
                with torch.no_grad():
                    for s in NOISE_POLICY['selection_seeds']:
                        residency.activate(s)
                        per_seed[str(s)]=float(studies[s].response_loss(parameter))
                value=sum(per_seed.values())/len(per_seed)
                if not all(__import__('math').isfinite(v) for v in per_seed.values()):raise RuntimeError('Nonfinite d0 objective')
            if native_calls[0]!=12+2*(3*(update//10+1)+update):raise RuntimeError('Stage1 native response call ledger differs')
            if update==0 and (parameter.count_nonzero() or optimizer.state):
                raise RuntimeError('d0 was not exact zero/fresh optimizer')
            if not mass_plan and update==0 and abs(value-.2054862082004547)>1e-6:
                raise RuntimeError('Original d0 native baseline differs')
            history.append({'update':update,'loss':value,'response_mse':value,'lr':.01,
                'elapsed_seconds':time.monotonic()-started,'gradient_evaluations':update,
                'objective_evaluations':update+update//10+1,'selection_evaluations':update//10+1,'native_evaluated':update%10==0,
                'native_response_evaluations':3*(update//10+1)+update,
                'actual_cfg_branch_forwards_including_controls':native_calls[0],
                'selection_seeds':NOISE_POLICY['selection_seeds'],'per_seed_losses':per_seed,
                'previous_training':previous_training,'next_noise_draw_index':update})
            state={'value':parameter.detach().cpu(),'optimizer':optimizer.state_dict(),
                   'history':list(history),'update':update,'original_baseline':initial,'config':config}
            if value is not None and value<best_loss:
                best_loss,best_update=value,update;save_atomic(state,a.output/'stage1-best.pt')
            save_atomic(state,a.output/'stage1-latest.pt')
            tracker.log('stage1',update,history[-1])
            if update==0 or update%60==0:save_atomic(state,a.output/f'update{update:06d}.pt')
            if update==300:break
            noise_seed=draw_seed('stage1',update)
            residency.activate(noise_seed)
            loss=studies[noise_seed].response_loss(parameter)
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite sampled d0 gradient loss')
            previous_training=dict(seed=noise_seed,draw_index=update,loss=float(loss.detach()))
            loss.backward();norm=torch.nn.utils.clip_grad_norm_([parameter],10.)
            if not torch.isfinite(norm):raise RuntimeError('Nonfinite d0 gradient')
            optimizer.step()
            del loss  # Release this draw's autograd references before switching noise.
        residency.offload()
        residency.check()
        result={'initialization':'exact_zero_fresh_adam','pipeline_family':a.family,
            'updates':300,'best_loss':best_loss,'best_update':best_update,'final_loss':value,
            'stop_reason':'registered_d0_initialization_budget','converged':False,
            'setup_controls_seconds':setup_seconds,'elapsed_seconds':time.monotonic()-started,
            'objective_evaluations':331,'selection_evaluations':31,'native_response_evaluations':393,'gradient_evaluations':300,
            'actual_cfg_branch_forwards_including_controls':native_calls[0],
            'noise_pool':NOISE_POLICY,'source_revision':config['source_revision']}
        (a.output/'complete.json').write_text(json.dumps(result,indent=2));tracker.finish(result)
    except BaseException as error:
        (a.output/'failure.txt').write_text(repr(error));tracker.finish({'failure':repr(error)});raise
    finally:forward_hook.remove()


if __name__=='__main__':main()

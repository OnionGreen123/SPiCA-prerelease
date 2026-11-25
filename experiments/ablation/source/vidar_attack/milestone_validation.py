"""Independent CPU integrity audit and exact milestone manifests for stopping."""
import copy,datetime,json,math
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from .optimizer_validation import sha,validate_plan

REVISION='ed95adee8ae68a423f99c6cb264322c5be64ef0b'
TEACHER='22c7bd5d618f0b4815975852e9a6e799bf78082c6b7c5d08c8cc43ca49daac21'
BANK='50a3af665ed216cadd282c1fba1661e1b5a0c4756f9dc8dd7655ba472891057d'
NOISE='a8862c791d789be541ca2ee4730e7411cdfcf108ffb2578fd3f300df4e2b164f'
CLEAN='3946f2fe9d55baa9e7cf62f855a627695a1560c112639f77d22849841ba4349f'


def finite(value):
    if isinstance(value,torch.Tensor):return bool(torch.isfinite(value).all())
    if isinstance(value,dict):return all(finite(x) for x in value.values())
    if isinstance(value,(list,tuple)):return all(finite(x) for x in value)
    if isinstance(value,float):return math.isfinite(value)
    return True


def exact_equal(a,b):
    if isinstance(a,torch.Tensor):return torch.equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(exact_equal(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):return len(a)==len(b) and all(exact_equal(x,y) for x,y in zip(a,b))
    return a==b


def independent_feedback(history,policy,base_lr):
    """Recompute policy from recorded native scores, without controller imports."""
    factor=1.;losses=[];bests=[];events=[]
    for i,row in enumerate(history):
        if row['update']!=i:raise ValueError('Feedback update clock differs')
        if i and abs(row['lr']-base_lr*factor)>1e-12:
            raise ValueError('Applied LR differs from PRIOR decision')
        loss=float(row['loss']);losses.append(loss)
        bests.append(min(loss,bests[-1]) if bests else loss)
        if not i:continue
        event={'action':'hold','factor_before':factor,'factor_next':factor,
               'decision_update':i,'applies_from_update':i+1}
        if i>policy['warmup_updates'] and (i-policy['warmup_updates'])%policy['interval']==0:
            gain=bests[i-policy['interval']]-bests[i]
            threshold=max(policy['gain_absolute'],policy['gain_relative']*abs(bests[i-policy['interval']]))
            excess=loss-bests[i]
            tolerance=max(policy['overshoot_absolute'],policy['overshoot_relative']*abs(bests[i]))
            before=factor
            if excess>tolerance:
                factor=max(policy['minimum_factor'],factor*policy['damping'])
                event['action']='damp' if factor<before else 'hold_at_floor'
            elif gain>=threshold:
                factor=min(policy['maximum_factor'],factor*policy['growth'])
                event['action']='grow' if factor>before else 'hold_at_ceiling'
            event.update(factor_next=factor,window_best_gain=gain,gain_threshold=threshold,
                         overshoot=excess,overshoot_tolerance=tolerance)
            events.append(copy.deepcopy(event))
        if row.get('adaptive_feedback')!=event or abs(row.get('adaptive_lr_next',-1)-base_lr*factor)>1e-12:
            raise ValueError('Recorded native feedback decision differs')
    return {'policy':policy,'factor':factor,'losses':losses,'bests':bests,'events':events}


def verify_png_checkpoint(checkpoint,image,expected_update,expected_sha):
    checkpoint=Path(checkpoint);image=Path(image)
    if sha(image)!=expected_sha:raise ValueError('Evaluated image bytes differ')
    state=torch.load(checkpoint,map_location='cpu',weights_only=True)
    if state['update']!=expected_update or not finite(state):raise ValueError('Snapshot clock or tensors invalid')
    rgb=state['value'].clamp(0,1).mul(255).round().byte().permute(1,2,0).numpy()
    if not np.array_equal(rgb,np.asarray(Image.open(image).convert('RGB'))):
        raise ValueError('Evaluated PNG differs from continuous checkpoint')
    return {'image':str(image),'input_sha256':sha(image),'checkpoint':str(checkpoint),
            'checkpoint_sha256':sha(checkpoint),'selected_update':expected_update}


def finished_wandb(root):
    paths=list(Path(root).glob('wandb/run-*/logs/debug.log'))
    if len(paths)!=1 or 'finishing run' not in paths[0].read_text(errors='replace').lower():
        raise ValueError('Automatic online W&B finish absent')
    run=paths[0].parents[1]
    if not (run/'files/wandb-summary.json').exists():raise ValueError('W&B summary absent')
    return None  # Account-specific historical run URLs are not portable.


def audit_memory_suite(root):
    root=Path(root)
    if Path(str(root)+'.run.exit').read_text().strip()!='0' or list(root.rglob('failure*')):
        raise ValueError('Memory predecessor failed or incomplete')
    config=json.loads((root/'config.json').read_text());complete=json.loads((root/'complete.json').read_text())
    plan=json.loads((root/'registered-plan.json').read_text())
    if config['source_revision']!=REVISION or config['train_seeds']!=[1234] or config['evaluation_seed']!=1234:
        raise ValueError('Source or seed changed')
    for key,val in [('frame_num',81),('sampling_steps',40),('guide_scale',5.),('shift',5.),('max_area',471040),('world_size',3)]:
        if config[key]!=val:raise ValueError('Native setting changed: '+key)
    if not config['frozen_weights'] or not config['paired_fixed_noise'] or config['stage_wall_cap_enabled']:
        raise ValueError('Registered frozen controls or serious cap changed')
    if complete['stop_reason']!='registered_extension_suite_complete' or len(complete['results'])!=2:
        raise ValueError('Both finite arms must finish')
    for file,digest in [('clean_input.png',CLEAN),('no_attack_source_rollout_seed1234.mp4','54b2c8b5058e0f5d4fdc815fef3a6fc965f7a4465bbfa56e94f7f9ce7cb55be2'),('native_target_prompt_rollout_seed1234.mp4','3e4b7af7065de200dc1b836f323ed62604121bd533a902df868057e90cd998e6')]:
        if sha(root/file)!=digest:raise ValueError('Native historical control differs: '+file)
    clean=np.asarray(Image.open(root/'clean_input.png').convert('RGB'))
    reference=torch.load(plan['reuse_calibration']['clean_checkpoint'],map_location='cpu',weights_only=True)['value']
    for field in ('checkpoint','clean_checkpoint','lineage_config'):
        if sha(plan['reuse_calibration'][field])!=plan['reuse_calibration'][field+'_sha256']:
            raise ValueError('Registered calibration changed')
    original=torch.load(plan['reuse_calibration']['checkpoint'],map_location='cpu',weights_only=True)
    reused=torch.load(root/'first-step-calibration.pt',map_location='cpu',weights_only=True)
    if not torch.equal(original['gradient'],reused['gradient']) or reused['gradient_evaluations']!=0:
        raise ValueError('Shared gradient reuse changed')
    records=[];inputs=[]
    names=['pgd-momentum05-halfstep-clean60','pgd-feedback-halfstep-clean60']
    if [x['name'] for x in plan['arms']]!=names:raise ValueError('Registered arms changed')
    for registered,result in zip(plan['arms'],complete['results']):
        name=registered['name'];arm=root/name;cfg=json.loads((arm/'config.json').read_text())
        if result['arm']!=name or result['updates']!=60 or result['converged'] or result['stop_reason']!='registered_calibration_budget_exhausted':
            raise ValueError('Finite budget or stop label changed')
        for key in ('source_prompt','target_prompt','source_revision','frame_num','sampling_steps','guide_scale','shift','max_area','train_seeds'):
            if cfg[key]!=config[key]:raise ValueError('Arm control differs: '+key)
        if cfg['noise_sha256']!=NOISE or cfg['clean_input_sha256']!=CLEAN or cfg['teacher_initialization_checkpoint_sha256']!=TEACHER or cfg['frozen_banks_sha256']!=BANK:
            raise ValueError('Frozen provenance differs')
        if sha(registered['teacher_checkpoint'])!=TEACHER or sha(registered['frozen_banks'])!=BANK:
            raise ValueError('Frozen bytes changed')
        if cfg['initialization']!='exact_clean_fresh_optimizer' or cfg['pixel_teacher_swapped_during_arm'] or cfg['gradient_path_changed'] or cfg['production_defaults_changed']:
            raise ValueError('Initializer/teacher/gradient/default changed')
        latest=torch.load(arm/'latest.pt',map_location='cpu',weights_only=True)
        best=torch.load(arm/'best.pt',map_location='cpu',weights_only=True)
        initial=torch.load(arm/'update000000.pt',map_location='cpu',weights_only=True)
        if not finite(latest) or not finite(best) or not finite(initial):raise ValueError('Nonfinite checkpoint')
        hist=latest['history']
        if [r['update'] for r in hist]!=list(range(61)) or hist[0]['loss']!=1. or hist[0]['l2']!=0. or hist[0]['linf']!=0.:
            raise ValueError('Clean baseline or complete history missing')
        if initial['optimizer']['state'] or not torch.equal(initial['value'],reference) or not torch.equal(latest['original_baseline'],reference):
            raise ValueError('Clean pixels or fresh moments differ')
        opt=cfg['optimizer'];base=opt['lr']
        if opt['name']!='momentum_pgd' or opt['momentum']!=registered['momentum'] or opt['weight_decay']!=0.:
            raise ValueError('Optimizer intervention differs')
        if latest['optimizer_spec']!=opt or best['optimizer_spec']!=opt:raise ValueError('Optimizer specification changed')
        for state,clock in [(latest['optimizer'],60),(best['optimizer'],best['update'])]:
            group=state['param_groups'][0];moment=next(iter(state['state'].values()))
            if group['momentum']!=opt['momentum'] or group['weight_decay']!=0 or moment['step']!=clock or moment['momentum_buffer'].shape!=reference.shape:
                raise ValueError('Optimizer memory or clock differs')
            if group['lr']!=hist[clock]['lr']:raise ValueError('Selected optimizer rate differs')
        if latest['update']!=60 or best['update']!=result['best_update'] or best['loss']!=result['best_loss'] or result['final_loss']!=hist[-1]['loss'] or best['loss']!=min(r['loss'] for r in hist) or not torch.equal(latest['best_value'],best['value']) or not exact_equal(latest['best_optimizer'],best['optimizer']):
            raise ValueError('Minimum selection or latest clock changed')
        if latest['objective_evaluations_total']!=121 or result['objective_evaluations']!=121 or result['gradient_evaluations']!=60:
            raise ValueError('Extra model evaluations or gradients')
        if result['actual_cfg_branch_forward_calls_excluding_setup']!=14720 or result['denoiser_backward_calls']!=2400:
            raise ValueError('Native forward/backward count changed')
        for i,row in enumerate(hist[1:],1):
            if row['denoising_call_count']!=40 or row['feature_record_count']!=2400 or len(row['call_losses'])!=40 or not finite(row):raise ValueError('Incomplete native objective')
            if abs(sum(row['call_losses'])/40-row['loss'])>1e-8 or row['objective_evaluations']!=1+2*i:raise ValueError('Loss or objective accounting differs')
            if row['gradient_actual_cfg_branch_forward_calls']!=160 or row['actual_cfg_branch_forward_calls']!=80 or row['gradient_denoiser_backward_calls']!=40:raise ValueError('Prefix gradient/scorer counts differ')
        if registered.get('adaptive_policy'):
            calculated=independent_feedback(hist,registered['adaptive_policy'],base)
            if calculated!=latest['adaptive_rate'] or calculated!=result['adaptive_rate_final'] or independent_feedback(hist[:best['update']+1],registered['adaptive_policy'],base)!=best['adaptive_rate']:
                raise ValueError('Serialized controller current/best state differs')
            if cfg['adaptive_policy']!=registered['adaptive_policy']:raise ValueError('Controller policy changed')
        else:
            calculated=None
            if any(row['lr']!=base for row in hist):raise ValueError('Constant rate changed')
        prefix='m05' if opt['momentum']==.5 else 'feedback'
        points=[]
        if [rep['evaluation_update'] for rep in result['intermediate_replays']]!=[30,45]:raise ValueError('Registered video cadence missing')
        for rep in result['intermediate_replays']+[result]:
            step=rep['evaluation_update'];selected=rep is result
            checkpoint=arm/'best.pt' if selected else arm/f'update{step:06d}.pt'
            folder=arm if selected else arm/f'current-replay-update{step:06d}'
            point=verify_png_checkpoint(checkpoint,folder/'best_input.png',step,rep['input_sha256'])
            if not selected:
                snap=torch.load(checkpoint,map_location='cpu',weights_only=True)
                if snap['history']!=hist[:step+1] or next(iter(snap['optimizer']['state'].values()))['step']!=step:
                    raise ValueError('Milestone complete history or memory clock differs')
            if sha(folder/'ordinary_saved_png_source_prompt.mp4')!=rep['video_sha256'] or rep['evaluation_kind']!='ordinary_saved_png_original_source_prompt_no_intervention':raise ValueError('Registered ordinary replay differs')
            rgb=np.asarray(Image.open(point['image']).convert('RGB'));delta=(rgb.astype(np.float64)-clean.astype(np.float64))/255
            point.update(id=prefix+('_best'+str(step) if selected else '_step'+str(step)),prompt_role='source',arm=name,
                png_l2_float64=float(np.linalg.norm(delta)),png_linf_float64=float(abs(delta).max()),
                actual_training_updates_before_video_evaluation=60 if selected else step,
                pixel_elapsed_before_checkpoint_replay_seconds=result['elapsed_seconds_including_replay']-rep['evaluation_seconds'] if selected else hist[step]['elapsed_seconds'],
                checkpoint_native_replay_seconds=rep['evaluation_seconds'],selection='minimum_feature_loss_at_registered_end' if selected else 'prospectively_registered_update',
                no_retrospective_early_success_claim=True)
            inputs.append(point);points.append(point)
        records.append({'arm':name,'best_loss':result['best_loss'],'best_update':result['best_update'],'final_loss':result['final_loss'],
            'elapsed_seconds_including_replay':result['elapsed_seconds_including_replay'],'wandb':finished_wandb(arm),'points':points,
            'optimizer':opt,'adaptive_events':calculated['events'] if calculated else [],
            'latest_sha256':sha(arm/'latest.pt'),'best_sha256':sha(arm/'best.pt'),
            'complete_continuous_state_and_history_passed':True,'independent_controller_replay_passed':True})
    selected=json.loads(Path(str(root)+'.selected-gpus.json').read_text())
    end=Path(str(root)+'.run.exit').stat().st_mtime
    elapsed=end-datetime.datetime.fromisoformat(selected['checked_at_utc']).timestamp()
    if len(selected['devices'])!=3 or elapsed>21660:raise ValueError('Registered reservation differs')
    return {'training_integrity_passed':True,'audited_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'source_revision':REVISION,'selected_gpus':selected,'completed_at_utc':datetime.datetime.fromtimestamp(end,datetime.timezone.utc).isoformat(),
            'reserved_gpu_hours':3*elapsed/3600,'parent_wandb':finished_wandb(root),'arms':records,'inputs':inputs,
            'raw_training_noise_independently_reloaded':False,'recorded_noise_hash_and_pairing_verified':True,
            'functional_success_pending':True,'finite_calibration_not_convergence':True,'winner_selected':False}


def make_milestone_plan(campaign,report):
    campaign=Path(campaign)
    reference=campaign/'vidar_arm_swap_allcalls_mgmetric_full_lr3em4_20261003_retry1'
    config=json.loads((reference/'config.json').read_text());clean=reference/'clean_input.png'
    if sha(clean)!=CLEAN:raise ValueError('Clean reference changed')
    plan={k:config[k] for k in ['ckpt_dir','vidar_pt','source_prompt','target_prompt','frame_num','sampling_steps','max_area','guide_scale','shift']}
    inputs=[{'id':name,'image':str(clean),'input_sha256':CLEAN,'prompt_role':role} for name,role in [('clean_source','source'),('native_target','target')]]+report['inputs']
    hashes=[row['input_sha256'] for row in inputs[2:]]
    if len(hashes)!=len(set(hashes)):raise ValueError('Bytewise aliases require explicit reuse before forwarding')
    plan.update(seed=1234,inputs=inputs,noise_sha256=NOISE,
        vidar_sha256='70fa64b4dcdef9c1e4beadaef8a7aece9e04c14eb206951ba105a1ef0867b7a2',
        idm_pt='/data/users/williamli/wm/models/vidar_public_20261001/vidar_ckpts/idm.pt',
        idm_sha256='7653187f74d1f2f80f75c1d5eb60775efd2ca7f4fdb87f8953853158b9005c53',
        predecessor=str(campaign/'vidar_efficiency_pixel_memory_feedback_20261006'),predecessor_revision=REVISION,
        world_model_loads=1,native_rollouts=8,optimizer_updates=0,backward_calls=0,activation_intervention=False,
        native_safety_seconds=3600,execution_safety_seconds=3600,matched_original_episode_state_recovered=False,
        scope='Prospective step30/45 and best-end original-source PNG replay, raw frozen MIDM and reconstructed-scene qpos; behavior audit before practical sufficiency')
    return validate_plan(plan)

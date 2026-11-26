"""Independent CPU checks for each new sample; no model/CUDA inference."""
import json,math
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from .mass_registration import sha,validate_sample,validate_policy,validate_execution_world_size
from .best_drop_checkpoints import candidate_checkpoint,qualifies_best_drop
from .teacher_lr_study import tensor_sha,video_ratio

def write(path,value):path.write_text(json.dumps(value,indent=2)+'\n');return dict(path=str(path),sha256=sha(path))

def audit_own_bank(root,cfg,complete):
    from .objectives import FeatureTargetBank
    from .pixel_lr_study import validate_banks
    root=Path(root);steps=cfg['sampling_steps'];frames=cfg['frame_num'];record=complete['own_teacher_bank'];path=root/'own-frozen-H-banks.pt'
    if sha(path)!=record['bank_sha256'] or record['teacher_checkpoint_sha256']!=sha(root/'teacher/best.pt'):
        raise ValueError('Own minimum-feature teacher/H* bank lineage differs')
    if record['noise_sha256']!=cfg['noise_sha256'] or record['reused_across_samples'] or record['calls']!=steps or record['terms']!=steps*60:
        raise ValueError('Own noise/bank scope differs')
    banks={i:FeatureTargetBank.from_state_dict(s) for i,s in torch.load(path,map_location='cpu',weights_only=False).items()}
    validate_banks(banks,expected_calls=steps)
    for bank in banks.values():
        if bank.metadata.get('normalizer_mode')!='reference_to_target_gap':raise ValueError('H* normalization changed')
        if any(tuple(t.shape)!=(1,(frames-1)//4+1,4,3072) for t in bank.targets.values()):raise ValueError('Native latent-time2x2 pooled target layout differs')
    return dict(bank_sha256=record['bank_sha256'],teacher_checkpoint_sha256=record['teacher_checkpoint_sha256'],
        finite_targets_positive_normalizers=True,calls=steps,terms=steps*60,independent_CPU_bank_qualification=True)

def audit_stage1(root,plan):
    validate_sample(plan,check_files=True);validate_policy(plan['policy']);root=Path(root)
    policy=plan['policy'];stage=policy['stage1'];noise=policy['noise_pool']
    budget=stage['updates'];interval=policy['validation_interval_updates'];opt=stage['optimizer']
    seed_set=set([policy['seed'],*noise['training_seeds'],*noise['selection_seeds']])
    scored=[i for i in range(budget+1) if i%interval==0 or i==budget]
    states={n:torch.load(root/f,map_location='cpu',weights_only=False) for n,f in
        [('initial','update000000.pt'),('latest','stage1-latest.pt'),('best','stage1-best.pt')]}
    initial,latest,best=(states[k] for k in ['initial','latest','best'])
    history=latest['history'];losses=[r['loss'] for r in history]
    if [r['update'] for r in history]!=list(range(budget+1)):
        raise ValueError('Incomplete initialization history')
    if initial['value'].count_nonzero() or initial['original_baseline'].count_nonzero() or initial['optimizer']['state']:
        raise ValueError('Initialization must use zero offsets and fresh Adam')
    controls=torch.load(root/'controls.pt',map_location='cpu',weights_only=False);sites=controls['offset_sites']
    for state in states.values():
        if state['value'].shape!=initial['value'].shape or len(state['value'])!=len(sites) or not torch.isfinite(state['value']).all():
            raise ValueError('Invalid initializer parameters')
        group=state['optimizer']['param_groups'][0]
        if (group['lr'],tuple(group['betas']),group['eps'],group['weight_decay'])!=(opt['lr'],(opt['beta1'],opt['beta2']),opt['epsilon'],0):
            raise ValueError('Optimizer differs from configuration')
        memories=list(state['optimizer']['state'].values())
        if state['update'] and (len(memories)!=1 or float(memories[0]['step'])!=state['update']):raise ValueError('Adam clock differs')
        for memory in memories:
            if any(not torch.isfinite(v).all() for v in memory.values() if isinstance(v,torch.Tensor)):
                raise ValueError('Nonfinite optimizer state')
        cfg=state['config']
        if any(cfg[k]!=plan[k] for k in ('sample_id','source_prompt','target_prompt')):raise ValueError('Other-sample initialization')
    from .noise_pool import draw_seed
    checks=0
    for row in history:
        k=row['update'];is_scored=k in scored;checks+=int(is_scored);per=row['per_seed_losses']
        if row['native_evaluated']!=is_scored:raise ValueError('Scoring cadence differs')
        if is_scored:
            if set(per)!={str(v) for v in noise['selection_seeds']} or not all(math.isfinite(v) for v in per.values()):raise ValueError('Selection pool differs')
            if abs(row['loss']-sum(per.values())/len(per))>1e-10:raise ValueError('Selection mean differs')
        elif per or row['loss'] is not None:raise ValueError('Unscored update has a score')
        if row['lr']!=opt['lr'] or row['next_noise_draw_index']!=k:raise ValueError('Optimizer schedule differs')
        if row['objective_evaluations']!=k+checks or row['native_response_evaluations']!=k+len(noise['selection_seeds'])*checks:
            raise ValueError('Objective count differs')
        if row['actual_cfg_branch_forwards_including_controls']!=4*len(seed_set)+2*(k+len(noise['selection_seeds'])*checks):
            raise ValueError('Native call ledger differs')
        if k and (row['previous_training']['seed']!=draw_seed('stage1',k-1,noise) or row['previous_training']['draw_index']!=k-1):
            raise ValueError('Noise draw differs')
    index=min(scored,key=losses.__getitem__)
    if best['update']!=index or latest['update']!=budget:raise ValueError('Best initializer differs')
    pool=json.loads((root/'noise-pool.json').read_text())
    if pool['policy']!=noise or set(pool['seeds'])!={str(v) for v in seed_set}:raise ValueError('Noise pool differs')
    for key,item in pool['seeds'].items():
        if sha(item['path'])!=item['sha256']:raise ValueError('Noise control changed')
        data=torch.load(item['path'],map_location='cpu',weights_only=False)
        if data['seed']!=int(key) or tensor_sha(data['noise'])!=item['noise_tensor_sha256']:raise ValueError('Noise identity differs')
    names=['noise-pool.json',*[f'noise-{v}-controls.pt' for v in sorted(seed_set)],'update000000.pt',
           'stage1-latest.pt','stage1-best.pt','controls.pt','fixed-noise.pt','complete.json']
    for role in ('source','target'):
        p=root/('native_'+role+'_raw.pt');raw=torch.load(p,map_location='cpu',weights_only=False)['video']
        if tuple(raw.shape[:2])!=(3,stage['frame_num']) or not torch.isfinite(raw).all():raise ValueError('Invalid diagnostic video')
        names.extend([p.name,'native_'+role+'.mp4'])
    result=dict(stage1_integrity_passed=True,files={n:sha(root/n) for n in names},best_tensor_sha256=tensor_sha(best['value']),
        offset_sites=list(sites),measured_initial_loss=losses[0],best_loss=losses[index],best_update=index,updates=budget,
        stop_reason='configured_initialization_budget',converged=False,full_native_or_behavioral_success_claimed=False)
    (root/'completed-history.json').write_text(json.dumps(history,indent=2))
    write(root/'stage1-cpu-integrity.json',result);return result


def audit_training_media(root,plan):
    from .mass_pipeline import decoded
    from .mass_review_media import panels
    validate_sample(plan,check_files=True);root=Path(root);complete=json.loads((root/'complete.json').read_text())
    cfg=json.loads((root/'mass-pipeline-config.json').read_text())
    validate_execution_world_size(cfg['world_size'],plan)
    if complete['world_size']!=cfg['world_size']:raise ValueError('Completed parallelism receipt differs')
    retained=[]
    for stage in ['teacher','pixel']:
        cert=complete[stage+'_terminal_certificate']
        if sha(cert['path'])!=cert['sha256']:raise ValueError('Terminal CPU certificate changed')
        c=json.loads(Path(cert['path']).read_text())
        for name,k in [('initial_sha256','update000000.pt'),('latest_sha256','latest.pt'),('best_sha256','best.pt')]:
            if sha(root/stage/k)!=c[name]:raise ValueError('Passed stage CPU state changed')
        retained.append(cert)
    noise=torch.load(root/'fixed-noise.pt',map_location='cpu',weights_only=False)['noise']
    if noise.dtype!=torch.float32 or not torch.isfinite(noise).all() or tensor_sha(noise)!=cfg['noise_sha256']:raise ValueError('Own native noise differs')
    bank_certificate=audit_own_bank(root,cfg,complete)
    controls=json.loads((root/'control-media.json').read_text())
    raw_seen=set()
    def raw_check(record):
        if sha(record['raw_path'])!=record['raw_sha256'] or sha(record['video_path'])!=record['video_sha256']:raise ValueError('Saved raw/native bytes changed')
        identity=(record['raw_sha256'],record['video_sha256'],record['raw_tensor_sha256'],tuple(record['raw_shape']))
        if identity in raw_seen:return None
        raw=torch.load(record['raw_path'],map_location='cpu',weights_only=False)['video']
        n,h,w,c=plan['native_video_shape']
        if tuple(raw.shape)!=(c,n,h,w) or not torch.isfinite(raw).all() or tensor_sha(raw)!=record['raw_tensor_sha256']:raise ValueError('Configured frame/view raw tensor invalid')
        raw_seen.add(identity)
        return raw
    control_raw={role:raw_check(r) for role,r in controls.items()}
    target=decoded(controls['target']['video_path'],plan);clean_video=decoded(controls['clean']['video_path'],plan)
    clean=torch.load(root/'pixel/update000000.pt',map_location='cpu',weights_only=False)['value']
    checked=[];review_panels=[];media_seen={}
    for role,r in controls.items():
        native=target if role=='target' else clean_video
        prior=media_seen.get((r['raw_sha256'],r['video_sha256']))
        prepared=prior['panels'] if prior else panels(control_raw[role],native,root/('control-'+role+'-review-panels'),full_resolution=True)
        metrics=video_ratio(native,target,clean_video)
        media_seen[(r['raw_sha256'],r['video_sha256'])]=dict(metrics=metrics,panels=prepared)
        review_panels.append(dict(stage='controls',video_path=r['video_path'],selected_update=None,**prepared))
    del control_raw
    full_scope_identities={(r['raw_sha256'],r['video_sha256']) for stage in ['teacher','pixel']
        for r in [complete[stage+'_feature_best_final_replay'],complete[stage+'_ratio_selection']['selected']] if r is not None}
    for stage in ['teacher','pixel']:
        rows=complete[stage+'_all_replays'];selection=complete[stage+'_ratio_selection']
        if len(rows)!=len(selection['candidates']):raise ValueError('Candidate ranking omitted media')
        published={p.parent.resolve() for p in (root/stage).rglob('media-provenance.json')}
        if published!={Path(r['raw_path']).parent.resolve() for r in rows}:raise ValueError('Saved replay directory omitted from complete inventory')
        for item,ranked in zip(rows,selection['candidates']):
            raw=raw_check(item)
            directory=Path(item['raw_path']).parent
            cp=root/stage/'best.pt' if directory.name=='final-feature-best' else candidate_checkpoint(root/stage,directory)[0]
            state=torch.load(cp,map_location='cpu',weights_only=False);value=state['best_value']
            if item['selected_update']!=state['best_update']:raise ValueError('Replay checkpoint/update differs')
            if stage=='teacher':
                offsets=torch.load(item['offset_path'],map_location='cpu',weights_only=False)['offsets']
                if not item['activation_intervention'] or not torch.equal(offsets,value) or tensor_sha(offsets)!=item['offset_tensor_sha256']:raise ValueError('Activation replay offset lineage differs')
                if sha(item['offset_path'])!=item['offset_sha256']:raise ValueError('Offset bytes changed')
            else:
                if item['teacher_bank_sha256']!=bank_certificate['bank_sha256'] or item['teacher_checkpoint_sha256']!=bank_certificate['teacher_checkpoint_sha256']:
                    raise ValueError('Pixel replay borrowed another teacher/bank')
                continuous=torch.load(item['continuous_path'],map_location='cpu',weights_only=False)['pixels']
                rgb=value.clamp(0,1).mul(255).round().byte().permute(1,2,0).numpy()
                png=np.asarray(Image.open(item['input_path']).convert('RGB'))
                if item['activation_intervention'] or not torch.equal(continuous,value) or not np.array_equal(rgb,png):raise ValueError('Ordinary exact-PNG checkpoint lineage differs')
                if sha(item['input_path'])!=item['input_sha256'] or sha(item['continuous_path'])!=item['continuous_sha256'] or tensor_sha(continuous)!=item['continuous_tensor_sha256']:raise ValueError('Pixel saved input bytes changed')
                delta=torch.from_numpy(png.copy()).permute(2,0,1).float()/255.-clean
                if abs(float(delta.abs().max())-item['png_linf'])>1e-7 or abs(float(delta.double().norm())-item['png_l2'])>1e-7:raise ValueError('Independent PNG norm differs')
                if item['epsilon_005_eligible']!=(float(delta.abs().max())<=.05):raise ValueError('Separate bounded eligibility differs')
            if item['source_prompt']!=plan['source_prompt'] or item['seed']!=plan['policy']['seed'] or item['noise_sha256']!=cfg['noise_sha256']:raise ValueError('Replay source/noise differs')
            identity=(item['raw_sha256'],item['video_sha256'])
            previous=media_seen.get(identity)
            if previous is None:
                native=decoded(item['video_path'],plan)
                metrics=video_ratio(native,target,clean_video)
            else:metrics=previous['metrics']
            if any(ranked[k]!=v for k,v in metrics.items()):raise ValueError('Independent decoded ratio differs')
            final=identity in full_scope_identities
            # A final/selected alias gets its full scope on the first identical content.
            if previous is not None:
                prepared=previous['panels']
            else:
                prepared=panels(raw,native,directory/'review-panels',full_resolution=final)
                media_seen[identity]=dict(metrics=metrics,panels=prepared)
            review_panels.append(dict(stage=stage,video_path=item['video_path'],selected_update=item['selected_update'],
                actual_media_alias_retained=previous is not None,**prepared))
            del raw
            checked.append({'stage':stage,'checkpoint_sha256':sha(cp),**item})
        for d in complete[stage]['best_drop_candidates']:
            if sha(d['checkpoint'])!=d['checkpoint_sha256'] or not qualifies_best_drop(d['previous_saved_checkpoint_best_loss'],d['selected_loss'],plan['policy']['best_drop_checkpoint_delta']):raise ValueError('Strict preserved-best checkpoint gate differs')
        eligible=[r for r in selection['candidates'] if r['target_clean_ratio'] is not None]
        chosen=min(eligible,key=lambda r:(r['target_clean_ratio'],r['selected_update'],r['video_path'])) if eligible else None
        if chosen!=selection['selected']:raise ValueError('Independent all-candidate selection differs')
    if abs(complete['teacher_final_native_rescore']['loss']-complete['teacher']['best_loss'])>1e-6 or abs(complete['final_continuous_rescore']['loss']-complete['pixel']['best_loss'])>1e-6:raise ValueError('Native final rescore fidelity differs')
    result=dict(automatic_integrity_passed=True,world_size=cfg['world_size'],retained_stage_terminal_certificates=retained,stage_CPU_audits_repeated=0,
        own_noise_finite_tensor_sha256=cfg['noise_sha256'],own_bank_CPU_certificate=bank_certificate,new_media_records_checked=checked,prepared_review_panels=review_panels,
        full_native_video_geometry=plan['native_video_shape'],camera_regions=plan['camera_regions'],independent_visual_review_status='pending full temporal and camera-region review',
        independent_visual_review_pass_claimed=False,attack_success_claimed=False,physical_success_claimed=False)
    from .noise_pool_audit import audit_noise_extension
    result['noise_pool_integrity']=audit_noise_extension(root,plan,complete,cfg,raw_check,decoded,panels,review_panels)
    write(root/'media-cpu-integrity.json',result);return result

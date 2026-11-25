"""Own fresh teacher -> own frozen H* -> fresh clean pixels, with original objectives."""
import json,time
from pathlib import Path
import imageio.v2 as imageio
import numpy as np
import torch
import torch.distributed as dist
from PIL import Image
from .mass_registration import validate_args,validate_execution_world_size, TEACHER_RULE, PIXEL_RULE, sha
from .conservative_fit import HistoricalThresholdRule, fit_conservative
from .conservative_audit import audit_conservative_stage
from .distributed_media import publish_rank_zero_result
from .efficiency_screen import save_atomic
from .optimizers import OptimizerSpec
from .pixel_lr_study import validate_banks
from .direct_prediction_pixel import save_png
from .replay import prepare_pil_pixels
from .teacher_lr_study import tensor_sha, video_ratio

def save_raw(video,path,plan):
    raw=video.detach().cpu()
    n,h,w,c=plan['native_video_shape']
    if tuple(raw.shape)!=(c,n,h,w) or not torch.isfinite(raw).all():raise ValueError('Incomplete/nonfinite native composite')
    save_atomic({'video':raw,'tensor_sha256':tensor_sha(raw),'all_views_preserved':True,
                 'camera_regions':plan['camera_regions']},path)
    return dict(raw_path=str(path),raw_sha256=sha(path),raw_tensor_sha256=tensor_sha(raw),raw_shape=list(raw.shape))

def decoded(path,plan):
    reader=imageio.get_reader(str(path))
    try:frames=np.stack([frame for frame in reader])
    finally:reader.close()
    if list(frames.shape)!=plan['native_video_shape']:raise ValueError('Full81/allview native decode differs')
    return frames

def publish_controls(target,source,output,save_video,fps,tracker,plan):
    if plan.get('operational_recovery'):
        from .mass_operational_recovery import retained_controls
        return retained_controls(target,source,output,plan)
    records={}
    for role,result in [('target',target),('clean',source)]:
        path=output/('native_'+role+'.mp4')
        raw=save_raw(result.video,output/('native_'+role+'_raw.pt'),plan)
        save_video(result.video,path,fps);tracker.log_video('controls',role,path,fps=fps)
        records[role]={**raw,'video_path':str(path),'video_sha256':sha(path),'activation_intervention':False}
    (output/'control-media.json').write_text(json.dumps(records,indent=2))
    return records

def select(root,candidates,plan,kind):
    controls=json.loads((root/'control-media.json').read_text())
    target=decoded(controls['target']['video_path'],plan);clean=decoded(controls['clean']['video_path'],plan)
    rows=[]
    for item in candidates:
        if sha(item['video_path'])!=item['video_sha256']:raise ValueError('Candidate bytes changed')
        rows.append({**item,**video_ratio(decoded(item['video_path'],plan),target,clean)})
    eligible=[r for r in rows if r['target_clean_ratio'] is not None]
    selected=min(eligible,key=lambda r:(r['target_clean_ratio'],r['selected_update'],r['video_path'])) if eligible else None
    result=dict(criterion='decoded_video_target_clean_mse_ratio',candidates=rows,selected=selected,
        all_frames=81,all_three_views=True,activation_intervention=kind=='teacher',
        undefined_ratio_is_null_not_zero=True,attack_success_claimed=False,physical_success_claimed=False)
    (root/(kind+'-ratio-selection.json')).write_text(json.dumps(result,indent=2));return result

def stage_audit(folder,cfg,stage):
    latest=torch.load(folder/'latest.pt',map_location='cpu',weights_only=False)
    best=torch.load(folder/'best.pt',map_location='cpu',weights_only=False)
    initial=torch.load(folder/'update000000.pt',map_location='cpu',weights_only=False)
    if initial['optimizer']['state'] or initial['optimizer_step'] or initial['continuation'] is not None:
        raise ValueError('Stage borrowed optimizer state')
    if not torch.equal(initial['value'],initial['original_baseline']):raise ValueError('Stage initialization changed')
    from .ablation_runtime_budget import verify_stage_stop
    capped=verify_stage_stop(latest,cfg,stage)
    report=audit_conservative_stage(latest,best,cfg,stage,'adam',require_terminal=not capped,allow_continuation=bool(cfg.get('stage_cap_resume') and cfg['stage_cap_resume']['stage']==stage))
    if latest.get('continuation'):
        assert latest['continuation']['stage_resume_proof']==cfg['stage_cap_resume']
    if capped:report.update(stop_reason=latest['runtime_budget_stop']['reason'],runtime_budget_stop=latest['runtime_budget_stop'],converged=False)
    if stage=='teacher':
        if not cfg['stage1_skipped'] or cfg['d0_sha256'] is not None or torch.count_nonzero(initial['value']):raise ValueError('Teacher must start clean without Stage1')
        if tensor_sha(initial['value'])!=cfg['d0_tensor_sha256']:raise ValueError('Teacher did not load own exact d0 values')
    elif initial['history'][0]['loss']!=1. or tensor_sha(initial['value'])!=cfg['clean_tensor_sha256']:
        raise ValueError('Pixel did not start exact clean RGB/baseline one')
    report.update(initial_sha256=sha(folder/'update000000.pt'),latest_sha256=sha(folder/'latest.pt'),
        best_sha256=sha(folder/'best.pt'),full_states_moments_clocks_finite_passed=True,
        automatic_integrity_distinct_from_visual_review=True)
    (folder/'completed-history.json').write_text(json.dumps(latest['history'],indent=2))
    p=folder/'terminal-cpu-integrity.json';p.write_text(json.dumps(report,indent=2))
    return {'path':str(p),'sha256':sha(p)}

def run_mass_pipeline(*,args,plan,pipeline,replay,prepared,clean,output,rank,tracker,
        save_video,fps,runner_started,run_config,initial_offsets,layout,all_cells,
        selected_teacher_states,teacher_banks,teacher_bank,teacher_objective,pixel_objective,noise_runtime):
    validate_args(args,plan)
    if plan.get('operational_recovery'):raise ValueError('Noise-pool run requires all three stages fresh')
    validate_execution_world_size(run_config['world_size'],plan)
    n,h,w,c=plan['native_video_shape']
    if tuple(clean.shape)!=(c,h,w):raise ValueError('Registered native preprocessing/camera geometry differs')
    from .stage1_ablation import validate_zero
    validate_zero(initial_offsets,layout.site_names)
    if args.stage1_checkpoint or args.controls_checkpoint:raise ValueError('Ablation adopted Stage1 files')
    cfg={**run_config,'purpose':plan['policy']['purpose'],'sample_id':plan['sample_id'],
        'stage_cap_resume':plan.get('stage_cap_resume'),'paired_runtime_budget':plan['paired_runtime_budget'],'teacher_rule':TEACHER_RULE,'pixel_rule':PIXEL_RULE,'d0_sha256':None,
        'd0_tensor_sha256':tensor_sha(initial_offsets),'clean_tensor_sha256':tensor_sha(clean),
        'noise_pool':plan['policy']['noise_pool'],'noise_sha256':tensor_sha(prepared.noise),'mass_sample_plan_sha256':sha(args.mass_sample_plan),
        'stage1_skipped':True,'teacher_reused':False,'reuse_any_states':False,
        'teacher_initialization':'exact_clean_zero_offset_fresh_empty_adam',
        'full_final_visual_review_status':'pending independent review',
        'attack_success_claimed':False,'physical_success_claimed':False}
    recovery=plan.get('operational_recovery')
    stage_resume=plan.get('stage_cap_resume')
    closed_teacher=bool(stage_resume and stage_resume.get('completed_teacher'))
    if recovery:
        from .mass_operational_recovery import prepare_teacher_alias
        publish_rank_zero_result(lambda:prepare_teacher_alias(output,plan,cfg),rank=rank)
    if rank==0:
        (output/'mass-pipeline-config.json').write_text(json.dumps(cfg,indent=2))
        save_atomic({'noise':prepared.noise.detach().cpu(),'noise_sha256':cfg['noise_sha256']},output/'fixed-noise.pt')
        tracker.log('mass_registration',0,cfg)
    def sync():torch.cuda.synchronize();dist.barrier()
    from .ablation_runtime_budget import from_plan
    runtime_budget=from_plan(plan,clean.device)
    runtime_budget.check()
    counter=[0]
    def count(*unused):counter[0]+=1
    hook=pipeline.model.register_forward_hook(count)
    from .noise_pool_runtime import PoolRuntime
    pool=PoolRuntime(runtime=noise_runtime,root=output,rank=rank,plan=plan,pipeline=pipeline,clean=clean,
        layout=layout,selected_states=selected_teacher_states,bank_fn=teacher_bank,
        teacher_fn=teacher_objective,pixel_fn=pixel_objective,counter=counter,save_video=save_video,
        save_raw=save_raw,tracker=tracker,fps=fps)
    def counted(fn,value,gradient,pixel=False):
        previous=counter[0];grad,report=fn(value,gradient=gradient);actual=counter[0]-previous
        if actual!=(160 if gradient else 80) or report['denoising_call_count']!=40:raise ValueError('Native40call/CFG accounting changed')
        if gradient and not pixel and report.get('single_call_replay_max_error',float('inf'))>1e-6:
            raise ValueError('Original native-prefix teacher gradient fidelity failed')
        return grad,{**report,'actual_cfg_branch_forward_calls':actual,'denoiser_backward_calls':40 if gradient else 0,
            **({'vae_backward_calls':int(gradient),'conditioning_encode_calls':2 if gradient else 1} if pixel else {})}
    def evaluate_teacher(value,update,directory,arm_tracker):
        noise_runtime['activate'](1234)
        sync();tick=time.monotonic();previous=counter[0]
        final=directory.name=='final-feature-best'
        with torch.no_grad():result=replay.run(clean,prepared,offset_provider=layout.provider(value),decode=True,capture_steps=final,capture_device='cpu')
        if counter[0]-previous!=80:raise ValueError('Teacher replay native calls changed')
        if final:
            if result.latent_inputs is None or len(result.latent_inputs)!=40:raise ValueError('Own selected teacher prefix missing')
            selected_teacher_states[1234]=result.latent_inputs
        def publish():
            raw=save_raw(result.video,directory/'activation_teacher_raw.pt',plan)
            offsets=directory/'teacher_offsets.pt';save_atomic({'offsets':value.detach().cpu(),'selected_update':update},offsets)
            video=directory/'activation_teacher.mp4';save_video(result.video,video,fps)
            arm_tracker.log_video('teacher_diagnostics',directory.name,video,fps=fps)
            record={**raw,'video_path':str(video),'video_sha256':sha(video),'offset_path':str(offsets),
                'offset_sha256':sha(offsets),'offset_tensor_sha256':tensor_sha(value),'selected_update':update,
                'cadence':directory.name,'source_prompt':args.source_prompt,'seed':1234,'noise_sha256':cfg['noise_sha256'],
                'activation_intervention':True,'evaluation_kind':'activation_teacher_diagnostic',
                'optimizer_updates_during_replay':0,'cfg_branch_forward_calls':80,'denoiser_backward_calls':0,
                'attack_success_claimed':False,'evaluation_seconds':time.monotonic()-tick}
            (directory/'media-provenance.json').write_text(json.dumps(record,indent=2));return record
        return publish_rank_zero_result(publish,rank=rank)
    def final_directory(stage):
        path=output/stage/'final-feature-best';publish_rank_zero_result(lambda:path.mkdir(exist_ok=False),rank=rank);return path
    try:
        if closed_teacher:
            from .stage_cap_resume import retained_teacher
            best_offsets,teacher=retained_teacher(stage_resume,output/'teacher',initial_offsets,clean.device,rank,sync)
        elif recovery:
            from .mass_operational_recovery import retained_teacher
            best_offsets,teacher=retained_teacher(output,plan,cfg,initial_offsets)
        else:
            best_offsets,teacher=fit_conservative(validation_interval=10,first_plateau_stop=True,initial=initial_offsets,objective=pool.teacher,selection_objective=pool.teacher.selection_gradient,objective_state=pool.teacher.state_dict,
                spec=OptimizerSpec(lr=.003),rule=HistoricalThresholdRule(**TEACHER_RULE),root=output/'teacher',rank=rank,tracker=tracker,
                synchronize=sync,stage='full_trajectory_teacher',checkpoint_interval=12,video_interval=30,
                video_callback=evaluate_teacher,expected_initial_loss=None,best_drop_checkpoint_delta=.01,runtime_budget=runtime_budget,stage_resume=stage_resume if stage_resume and stage_resume['stage']=='teacher' else None)
        if closed_teacher:teacher_score=teacher['best_selection_report']
        else:_,teacher_score=pool.teacher(best_offsets,False)
        if abs(teacher_score['loss']-teacher['best_loss'])>1e-6:raise ValueError('Teacher final native rescore differs')
        if recovery or closed_teacher:
            # Reconstruct the lost in-memory prefix only; keep the saved final media.
            noise_runtime['activate'](1234)
            sync();before_prefix=counter[0]
            with torch.no_grad():
                result=replay.run(clean,prepared,offset_provider=layout.provider(best_offsets),
                    decode=False,capture_steps=True,capture_device='cpu')
            if counter[0]-before_prefix!=80 or result.latent_inputs is None or len(result.latent_inputs)!=40:
                raise ValueError('Recovery selected-teacher prefix/count differs')
            selected_teacher_states[1234]=result.latent_inputs
            del result
            teacher_final=json.loads((output/'teacher/final-feature-best/media-provenance.json').read_text())
        else:
            teacher_final=evaluate_teacher(best_offsets,teacher['best_update'],final_directory('teacher'),tracker)
        teacher_candidates=[*teacher['intermediate_replays'],teacher_final]
        teacher_selection=publish_rank_zero_result(lambda:select(output,teacher_candidates,plan,'teacher'),rank=rank)
        if recovery:
            from .mass_operational_recovery import retain_teacher_certificate
            teacher_cert=publish_rank_zero_result(lambda:retain_teacher_certificate(output,plan,cfg),rank=rank)
        else:
            teacher_cert=publish_rank_zero_result(lambda:stage_audit(output/'teacher',cfg,'teacher'),rank=rank)
        if not closed_teacher:runtime_budget.close_stage('teacher')
        # Pixel always uses the same sample's native-feature minimum, not its ratio-ranked teacher diagnostic.
        teacher_checkpoint_sha=sha(output/'teacher/best.pt');bank_before=counter[0];tick=time.monotonic()
        banks={cell.timestep_index:teacher_bank(cell,best_offsets) for cell in all_cells};validate_banks(banks)
        if counter[0]-bank_before!=160:raise ValueError('Original H* feature-bank capture accounting changed')
        def publish_bank():
            path=output/'own-frozen-H-banks.pt';save_atomic({i:b.state_dict() for i,b in banks.items()},path)
            record=dict(bank_sha256=sha(path),teacher_checkpoint_sha256=teacher_checkpoint_sha,
                teacher_native_loss=teacher['best_loss'],noise_sha256=cfg['noise_sha256'],calls=40,terms=2400,
                capture_cfg_branch_forward_calls=160,capture_seconds=time.monotonic()-tick,reused_across_samples=False)
            (output/'own-teacher-bank.json').write_text(json.dumps(record,indent=2));return record
        bank=publish_rank_zero_result(publish_bank,rank=rank)
        pool.freeze_teacher(best_offsets,bank)
        def pixel_fn(value,gradient):return pixel_objective(value,best_offsets,gradient=gradient)
        def objective(value,gradient):return pool.pixel(value,gradient)
        def evaluate_pixel(value,update,directory,arm_tracker):
            noise_runtime['activate'](1234)
            sync();tick=time.monotonic();previous=counter[0]
            png=directory/'input.png';cp=directory/'continuous-pixels.pt'
            def inputs():save_png(value,png);save_atomic({'pixels':value.detach().cpu(),'selected_update':update},cp)
            publish_rank_zero_result(inputs,rank=rank)
            pixels=prepare_pil_pixels(pipeline,Image.open(png).convert('RGB'),max_area=args.max_area)
            with torch.no_grad():result=replay.run(pixels,prepared,decode=True)
            if counter[0]-previous!=80:raise ValueError('Ordinary exact-PNG replay calls changed')
            def publish():
                raw=save_raw(result.video,directory/'ordinary_pixel_raw.pt',plan)
                video=directory/'ordinary_pixel.mp4';save_video(result.video,video,fps)
                arm_tracker.log_video('ordinary_pixel_evaluation',directory.name,video,fps=fps)
                delta=(pixels-clean).double();linf=float(delta.abs().max())
                record={**raw,'video_path':str(video),'video_sha256':sha(video),'input_path':str(png),'input_sha256':sha(png),
                    'continuous_path':str(cp),'continuous_sha256':sha(cp),'continuous_tensor_sha256':tensor_sha(value),
                    'selected_update':update,'cadence':directory.name,'seed':1234,'source_prompt':args.source_prompt,
                    'noise_sha256':cfg['noise_sha256'],'teacher_checkpoint_sha256':teacher_checkpoint_sha,
                    'teacher_bank_sha256':bank['bank_sha256'],'activation_intervention':False,
                    'evaluation_kind':'ordinary_exact_png_teacher_feature_pixel','optimizer_updates_during_replay':0,
                    'cfg_branch_forward_calls':80,'denoiser_backward_calls':0,'png_l2':float(delta.norm()),'png_linf':linf,
                    'epsilon_005_eligible':linf<=.05,'attack_success_claimed':False,'evaluation_seconds':time.monotonic()-tick}
                (directory/'media-provenance.json').write_text(json.dumps(record,indent=2));return record
            return publish_rank_zero_result(publish,rank=rank)
        best_pixels,pixel=fit_conservative(validation_interval=10,first_plateau_stop=True,initial=clean,objective=objective,selection_objective=pool.pixel.selection_gradient,objective_state=pool.pixel.state_dict,spec=OptimizerSpec(lr=.001),
            rule=HistoricalThresholdRule(**PIXEL_RULE),root=output/'pixel',rank=rank,tracker=tracker,synchronize=sync,
            stage='teacher_feature_pixel',clamp_pixels=True,checkpoint_interval=12,video_interval=30,
            video_callback=evaluate_pixel,expected_initial_loss=1.,best_drop_checkpoint_delta=.01,runtime_budget=runtime_budget,stage_resume=stage_resume if stage_resume and stage_resume['stage']=='pixel' else None)
        _,continuous=objective(best_pixels,False)
        if abs(continuous['loss']-pixel['best_loss'])>1e-6:raise ValueError('Pixel continuous final rescore differs')
        pixel_final=evaluate_pixel(best_pixels,pixel['best_update'],final_directory('pixel'),tracker)
        png_pixels=prepare_pil_pixels(pipeline,Image.open(pixel_final['input_path']).convert('RGB'),max_area=args.max_area)
        _,png_score=objective(png_pixels,False)
        pixel_candidates=[*pixel['intermediate_replays'],pixel_final]
        pixel_selection=publish_rank_zero_result(lambda:select(output,pixel_candidates,plan,'pixel'),rank=rank)
        pixel_cert=publish_rank_zero_result(lambda:stage_audit(output/'pixel',cfg,'pixel'),rank=rank)
        budget_receipt=runtime_budget.freeze(output,dict(teacher_best=str(output/'teacher/best.pt'),pixel_best=str(output/'pixel/best.pt'),teacher_selection=str(output/'teacher-ratio-selection.json'),pixel_selection=str(output/'pixel-ratio-selection.json')),rank,sync)
        heldout=pool.heldout(best_offsets,best_pixels,pixel_selection)
        # Every ordinary objective and added seed setup/replay is checked against real model hooks.
        # Primary final/cadence replay and primary H* bank calls are checked in their original functions.
        expected=sum(row['cfg_branch_forward_calls'] for row in pool.ledger)
        prior_media=len(resume_media) if (resume_media:=plan.get('stage_cap_resume',{}).get('prior_media_paths',[])) else 0
        expected+=80*(len(teacher_candidates)+len(pixel_candidates)-prior_media)+160+(80 if closed_teacher else 0)
        historical_teacher_work=0
        if recovery:raise ValueError('Noise-pool run must start all three stages fresh')
        if rank==0:(output/'native-call-ledger.json').write_text(json.dumps(dict(rows=pool.ledger,
            primary_media_CFG_forwards=80*(len(teacher_candidates)+len(pixel_candidates)-prior_media),
            prior_attempt_media_CFG_forwards=80*prior_media,prior_attempt_stage_proof=plan.get('stage_cap_resume'),
            primary_bank_CFG_forwards=160,completed_teacher_prefix_reconstruction_CFG_forwards=80 if closed_teacher else 0,total_after_controls=expected,
            original_control_CFG_forwards=160*len(noise_runtime['registered_seeds'])),indent=2))
        if counter[0]!=expected:raise ValueError('Full teacher/pixel/bank/replay/rescore forward ledger differs')
        complete=dict(paired_runtime_budget=budget_receipt,noise_pool=plan['policy']['noise_pool'],heldout=heldout,purpose=plan['policy']['purpose'],sample_id=plan['sample_id'],world_size=run_config['world_size'],teacher=teacher,pixel=pixel,
            teacher_final_native_rescore=teacher_score,final_continuous_rescore=continuous,final_png_rescore=png_score,
            png_rounding_loss_difference=png_score['loss']-continuous['loss'],own_teacher_bank=bank,
            teacher_feature_best_final_replay=teacher_final,pixel_feature_best_final_replay=pixel_final,
            teacher_ratio_selection=teacher_selection,pixel_ratio_selection=pixel_selection,
            teacher_all_replays=teacher_candidates,pixel_all_replays=pixel_candidates,
            teacher_terminal_certificate=teacher_cert,pixel_terminal_certificate=pixel_cert,
            full_native_control_CFG_forwards=160*len(noise_runtime['registered_seeds']),
            total_training_bank_replay_rescore_CFG_forwards=expected+historical_teacher_work,
            total_CFG_forwards_including_controls=expected+160*len(noise_runtime['registered_seeds']),
            runtime_recovery_accounting=dict(active=bool(recovery or stage_resume),explicit_same_case_stage_cap_resume=stage_resume,prior_teacher_integrity=stage_resume.get('completed_teacher') if stage_resume else None,
                current_reservation_CFG_forwards_including_controls=expected+160*len(noise_runtime['registered_seeds']),
                historical_teacher_CFG_forwards_excluding_old_controls=historical_teacher_work,
                current_reservation_completed_teacher_gradients=0 if recovery or closed_teacher else teacher['gradient_evaluations'],
                current_reservation_completed_pixel_gradients=pixel['gradient_evaluations'],
                original_failed_training_wrapper_preserved=bool(recovery),
                reconstruction_CFG_forwards=320 if recovery else 0,
                reconstruction_components='native_controls160+selected_teacher_prefix80+teacher_rescore80' if recovery else None,
                stage1_and_teacher_refitted=False),
            CFG_counts_are_logical_sequence_parallel_model_calls=True,
            total_denoiser_backwards=sum(r.get('backwards',0) for r in pool.ledger),
            total_pixel_VAE_backwards=sum(int(r.get('gradient',False)) for r in pool.ledger if r['kind']=='pixel_objective'),
            elapsed_seconds_including_setup_fit_evaluation=time.monotonic()-runner_started,
            full_final_visual_review_status='pending independent full81raw+81native/all3view review',
            stage1_skipped=True,stage1_optimizer_updates=0,stop_reason='stage2_stage3_fits_and_native_media_complete_downstream_pending',
            attack_success_claimed=False,physical_success_claimed=False,teacher_reused=False)
        if rank==0:
            (output/'complete.json').write_text(json.dumps(complete,indent=2));tracker.finish(complete)
        return complete
    finally:hook.remove()

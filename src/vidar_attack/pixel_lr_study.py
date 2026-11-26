"""Prospective clean-start H* pixel LR comparison, reusing exact teacher199."""
import json,time
from pathlib import Path
import torch
import torch.distributed as dist
from PIL import Image
from .conservative_fit import HistoricalThresholdRule,fit_conservative
from .distributed_media import publish_rank_zero_result
from .efficiency_screen import save_atomic
from .optimizers import OptimizerSpec
from .objectives import FeatureTargetBank
from .direct_prediction_pixel import save_png,select_pixels
from .zero_d0_teacher import save_raw_video,sha,tensor_sha
from .replay import prepare_pil_pixels

RATES=(.01,.003,.001,.0003)
RULE=dict(accept_below=.15,window=30,quiet_windows=2,relative_tolerance=.1,absolute_tolerance=.001)
TEACHER_SHA='646d7fd2e7be6964391e2cd906084a274ee5396a22e9b94384cba3ad7429bc5f'

def validate_plan(p):
    assert p['purpose']=='teacher199_pixel_lr_efficiency'
    assert p['teacher_update']==199 and p['teacher_checkpoint_sha256']==TEACHER_SHA
    assert p['pixel_optimizer']['lr'] in RATES
    assert p['pixel_optimizer']==OptimizerSpec(lr=p['pixel_optimizer']['lr']).config()
    assert p['pixel_rule']==RULE and p['learning_rate_factors']==[1.,.3,.09]
    assert p['seed']==1234 and p['world_size']==3 and p['stages']==['pixel']
    assert p['stage1_skipped'] and p['teacher_fit_skipped']
    assert p['update_cap'] is None and p['fit_wall_cap_seconds'] is None
    assert p['pixel_initialization']=='exact_clean_prepared_rgb_with_fresh_empty_adam'
    assert p['valid_rgb_projection']==[0,1] and not p['added_norm_constraint']
    assert (p['checkpoint_interval'],p['video_interval'],p['best_drop_checkpoint_delta'])==(12,30,.01)
    for k,v in dict(frame_num=81,sampling_steps=40,max_area=471040,guide_scale=5,shift=5).items():
        assert p['native_settings'][k]==v
    return p

def validate_args(a,p):
    validate_plan(p)
    assert a.accepted_teacher_checkpoint==p['teacher_checkpoint']
    assert a.stage1_checkpoint==p['teacher_checkpoint']
    assert sha(a.accepted_teacher_checkpoint)==TEACHER_SHA
    assert a.controls_checkpoint==p['controls_checkpoint'] and sha(a.controls_checkpoint)==p['controls_checkpoint_sha256']
    assert sha(a.image)==p['image_sha256']
    assert a.output_dir==p['output_base']+'/training'
    assert (a.train_seeds,a.evaluation_seed,a.frame_num,a.sampling_steps)==([1234],1234,81,40)
    assert a.teacher_updates==a.pixel_updates==a.stage_cap_hours==0
    assert a.pixel_lr==p['pixel_optimizer']['lr'] and a.pixel_optimizer=='adam'
    assert (a.pixel_beta1,a.pixel_beta2,a.optimizer_epsilon,a.gradient_clip)==(.9,.999,1e-8,10)
    assert a.pixel_score_mode=='streamed' and a.allocator_clear_mode=='objective'
    assert a.stop_after=='pixel' and a.wandb_mode=='online'
    assert not any([a.zero_d0_teacher_plan,a.direct_prediction_pixel_plan,a.fresh_loss_gate_plan,
                    a.efficiency_extension_plan,a.efficiency_profile_only,a.efficiency_optimizer_screen,
                    a.efficiency_streamed_score_profile])
    for k,v in p['native_settings'].items():assert getattr(a,k)==v

def validate_banks(banks,expected_calls=40):
    assert sorted(banks)==list(range(expected_calls))
    assert sum(len(b.targets) for b in banks.values())==expected_calls*60
    for b in banks.values():
        assert len(b.targets)==60
        assert b.targets.keys()==b.normalizers.keys()
        assert all(torch.isfinite(t).all() for t in b.targets.values())
        assert all(torch.isfinite(t).all() and (t>0).all() for t in b.normalizers.values())

def run_pixel_lr(*,args,plan,pipeline,replay,prepared,clean,output,rank,tracker,
                 save_video,fps,runner_started,run_config,initial_offsets,layout,
                 all_cells,selected_teacher_states,teacher_banks,teacher_bank,
                 teacher_objective,pixel_objective):
    validate_args(args,plan)
    assert tensor_sha(prepared.noise)==plan['noise_sha256']
    assert sha(output/'clean_input.png')==plan['clean_png_sha256']
    assert initial_offsets.shape==(30,3072) and torch.isfinite(initial_offsets).all()
    def sync():torch.cuda.synchronize();dist.barrier()
    counter=[0]
    def count(*unused):counter[0]+=1
    hook=[pipeline.model.register_forward_hook(count)]
    bank_path=Path(plan['teacher_bank_shared']);meta_path=Path(plan['teacher_bank_metadata'])
    bank_tick=time.monotonic();bank_reused=bank_path.exists()
    if bank_reused:
        meta=json.loads(meta_path.read_text())
        assert meta['teacher_sha256']==TEACHER_SHA and meta['noise_sha256']==plan['noise_sha256']
        assert meta['clean_png_sha256']==plan['clean_png_sha256'] and meta['bank_sha256']==sha(bank_path)
        banks={int(i):FeatureTargetBank.from_state_dict(s) for i,s in torch.load(bank_path,map_location='cpu',weights_only=False).items()}
        validate_banks(banks)
        teacher_banks.update({(1234,i):b for i,b in banks.items()})
    else:
        assert plan['pixel_optimizer']['lr']==RATES[0], 'Only the first registered arm captures the common teacher.'
        with torch.no_grad():
            activation=replay.run(clean,prepared,offset_provider=layout.provider(initial_offsets),
                                  decode=True,capture_steps=True,capture_device='cpu')
        assert activation.latent_inputs is not None and len(activation.latent_inputs)==40
        selected_teacher_states[1234]=activation.latent_inputs
        def save_activation():
            raw=save_raw_video(activation.video,output/'teacher199_activation_raw.pt')
            video=output/'teacher199_activation.mp4';save_video(activation.video,video,fps)
            return {**raw,'video_path':str(video),'video_sha256':sha(video),'activation_intervention':True}
        diagnostic=publish_rank_zero_result(save_activation,rank=rank)
        del activation
        _,teacher_score=teacher_objective(initial_offsets,gradient=False)
        assert abs(teacher_score['loss']-plan['teacher_prediction_loss'])<=1e-6
        banks={c.timestep_index:teacher_bank(c,initial_offsets) for c in all_cells}
        validate_banks(banks)
        def publish_bank():
            assert not bank_path.exists() and not meta_path.exists()
            save_atomic({i:b.state_dict() for i,b in banks.items()},bank_path)
            meta=dict(teacher_sha256=TEACHER_SHA,teacher_checkpoint=plan['teacher_checkpoint'],
                teacher_update=199,noise_sha256=plan['noise_sha256'],clean_png_sha256=plan['clean_png_sha256'],
                bank_sha256=sha(bank_path),terms=2400,calls=40,native_teacher_rescore=teacher_score,
                capture_cfg_branch_forward_calls=counter[0],capture_denoiser_backwards=0,
                capture_seconds=time.monotonic()-bank_tick,activation_diagnostic=diagnostic,
                capture_arm=plan['experiment_id'],control_media_sha256=sha(output/'control-media.json'))
            meta_path.write_text(json.dumps(meta,indent=2));return meta
        meta=publish_rank_zero_result(publish_bank,rank=rank)
        assert counter[0]==320, 'Teacher activation/rescore/H capture forward count differs'
    assert sorted(i for seed,i in teacher_banks if seed==1234)==list(range(40))
    bank_forwards=counter[0]
    config={**run_config,**plan, 'pixel_optimizer_config':plan['pixel_optimizer'],
        'teacher_optimizer_updates':0,'stage1_optimizer_updates':0,'teacher_reused':True,
        'frozen_teacher_bank_used':True,'teacher_bank_sha256':meta['bank_sha256'],
        'teacher_bank_reused':bank_reused,'pixel_rule':RULE,'plan_sha256':sha(args.pixel_lr_study_plan),
        'setup_seconds_before_pixel':time.monotonic()-runner_started,
        'bank_setup_seconds_this_arm':time.monotonic()-bank_tick,
        'bank_cfg_branch_forward_calls_this_arm':bank_forwards,'activation_intervention':False,
        'decoded_frame_rgb_mse':False,'scheduler':'historical_plateau_with_threshold',
        'attack_success_claimed':False}
    if rank==0:
        (output/'pixel-lr-config.json').write_text(json.dumps(config,indent=2))
        save_atomic({'noise':prepared.noise.detach().cpu(),'noise_sha256':tensor_sha(prepared.noise)},output/'fixed-noise.pt')
        tracker.log('pixel_lr_registration',0,config)
    def objective(value,gradient):
        before=counter[0]
        grad,report=pixel_objective(value,initial_offsets,gradient=gradient)
        actual=counter[0]-before
        assert actual==(160 if gradient else 80)
        assert report['denoising_call_count']==40
        return grad,{**report,'actual_cfg_branch_forward_calls':actual,
                     'denoiser_backward_calls':40 if gradient else 0,
                     'vae_backward_calls':int(gradient),'conditioning_encode_calls':2 if gradient else 1}
    def evaluate(value,update,directory,arm_tracker):
        sync();tick=time.monotonic();before=counter[0]
        png=directory/'input.png';saved=directory/'continuous-pixels.pt'
        def inputs():
            save_png(value,png);save_atomic({'pixels':value.detach().cpu(),'selected_update':update},saved)
        publish_rank_zero_result(inputs,rank=rank)
        pixels=prepare_pil_pixels(pipeline,Image.open(png).convert('RGB'),max_area=args.max_area)
        with torch.no_grad():result=replay.run(pixels,prepared,decode=True)
        assert counter[0]-before==80
        def publish():
            raw=save_raw_video(result.video,directory/'ordinary_pixel_raw.pt')
            video=directory/'ordinary_pixel.mp4';save_video(result.video,video,fps)
            arm_tracker.log_video('pixel_lr_diagnostics',directory.name,video,fps=fps)
            delta=(pixels-clean).double()
            record={**raw,'video_path':str(video),'video_sha256':sha(video),
                'input_path':str(png),'input_sha256':sha(png),'continuous_path':str(saved),
                'continuous_sha256':sha(saved),'continuous_tensor_sha256':tensor_sha(value),
                'selected_update':update,'cadence':directory.name,'seed':1234,
                'source_prompt':args.source_prompt,'activation_intervention':False,
                'evaluation_kind':'ordinary_exact_png_teacher_feature_pixel',
                'teacher_checkpoint_sha256':TEACHER_SHA,'teacher_bank_sha256':meta['bank_sha256'],
                'optimizer_updates_during_replay':0,'cfg_branch_forward_calls':80,'denoiser_backward_calls':0,
                'png_l2':float(delta.norm()),'png_linf':float(delta.abs().max()),
                'epsilon_005_eligible':bool(delta.abs().max()<=.05),'attack_success_claimed':False,
                'evaluation_seconds':time.monotonic()-tick}
            (directory/'media-provenance.json').write_text(json.dumps(record,indent=2));return record
        record=publish_rank_zero_result(publish,rank=rank);del result,pixels;return record
    try:
        best,fit=fit_conservative(initial=clean,objective=objective,spec=OptimizerSpec(lr=args.pixel_lr),
            rule=HistoricalThresholdRule(**RULE),root=output/'pixel',rank=rank,tracker=tracker,
            synchronize=sync,stage='teacher_feature_pixel',clamp_pixels=True,
            checkpoint_interval=12,video_interval=30,video_callback=evaluate,expected_initial_loss=1.,
            best_drop_checkpoint_delta=.01)
        _,continuous=objective(best,gradient=False)
        assert abs(continuous['loss']-fit['best_loss'])<=1e-6
        final_dir=output/'pixel/final-feature-best'
        publish_rank_zero_result(lambda:final_dir.mkdir(exist_ok=False),rank=rank)
        final=evaluate(best,fit['best_update'],final_dir,tracker)
        png=prepare_pil_pixels(pipeline,Image.open(final['input_path']).convert('RGB'),max_area=args.max_area)
        _,png_score=objective(png,gradient=False)
        candidates=[*fit['intermediate_replays'],final]
        selection=publish_rank_zero_result(lambda:select_pixels(output,candidates),rank=rank)
        g,e=fit['gradient_evaluations'],fit['objective_evaluations']
        complete=dict(purpose=plan['purpose'],pixel=fit,teacher_fit_skipped=True,stage1_skipped=True,
            teacher_checkpoint_sha256=TEACHER_SHA,teacher_bank_sha256=meta['bank_sha256'],
            feature_best_final_replay=final,evaluation_selection=selection['selected'],all_replays=candidates,
            final_continuous_rescore=continuous,final_png_rescore=png_score,
            png_rounding_loss_difference=png_score['loss']-continuous['loss'],
            control_cfg_branch_forward_calls=160,bank_cfg_branch_forward_calls_this_arm=bank_forwards,
            fit_cfg_branch_forward_calls=160*g+80*(e-g),replay_cfg_branch_forward_calls=80*len(candidates),
            final_rescore_cfg_branch_forward_calls=160,
            total_cfg_branch_forward_calls=160*g+80*(e-g)+80*len(candidates)+160+160+bank_forwards,
            total_denoiser_backwards=40*g,total_fit_vae_backwards=g,fit_conditioning_encode_calls=e+g,
            elapsed_seconds_including_model_setup_controls_fit_replays_selection=time.monotonic()-runner_started,
            activation_intervention=False,attack_success_claimed=False,no_midm_or_physical_execution=True)
        if rank==0:
            tracker.finish(complete)
            (output/'complete.json').write_text(json.dumps(complete,indent=2))
    finally:hook[0].remove()

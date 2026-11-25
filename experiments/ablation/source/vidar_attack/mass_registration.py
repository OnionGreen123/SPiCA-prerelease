"""Prospective registration/command construction; importing this module does no model work."""
from __future__ import annotations
import copy, hashlib, json, re, os
from pathlib import Path

from .noise_pool import NOISE_POLICY
PURPOSE = 'vidar_stage1_ablation_clean_teacher12_20261109'
TEACHER_RULE = dict(accept_below=.05, window=30, quiet_windows=2,
                    relative_tolerance=.1, absolute_tolerance=.001)
PIXEL_RULE = dict(accept_below=.3, window=30, quiet_windows=2,
                  relative_tolerance=1., absolute_tolerance=.01)
NATIVE = dict(frame_num=81, sampling_steps=40, max_area=471040,
              guide_scale=5., shift=5., negative_prompt=None)
MODEL_ROOT = Path(os.environ.get('VIDAR_MODEL_ROOT', str(Path(__file__).resolve().parents[2] / 'models'))).resolve()
MODEL = dict(ckpt_dir=str(MODEL_ROOT / 'Wan2.2-TI2V-5B'),
             vidar_pt=str(MODEL_ROOT / 'vidar_ckpts' / 'vidar.pt'))
ADAM = dict(name='adam', beta1=.9, beta2=.999, epsilon=1e-8,
            weight_decay=0., gradient_clip=10.)
POLICY = dict(purpose=PURPOSE, seed=1234, world_size=2, noise_pool=NOISE_POLICY,
    stage1=dict(optimizer={**ADAM, 'lr':.01}, updates=0, skipped=True, frame_num=5,
                sampling_steps=1, initialization='skipped_no_optimizer_or_checkpoint', checkpoint_interval=60),
    teacher_optimizer={**ADAM, 'lr':.003}, pixel_optimizer={**ADAM, 'lr':.001},
    teacher_rule=TEACHER_RULE, pixel_rule=PIXEL_RULE, native_settings=NATIVE,
    learning_rate_factors=[1.,.3,.09], checkpoint_interval=12,
    video_interval=30, best_drop_checkpoint_delta=.01,
    teacher_pixel_update_cap=None, fit_wall_cap_seconds=None,
    pixel_initialization='exact_clean_prepared_rgb_fresh_empty_adam',
    valid_rgb_projection=[0.,1.], bounded_eligibility_linf=.05,
    reuse_previous_sample_state=False, reuse_fitted_teacher=False,
    wandb=dict(entity=None, project='vidar-reproduction',
               mode='disabled', runs_per_sample=1),
    full_final_visual_review='separate independent ALL81raw+ALL81native/all3views',
    GPU_guard=dict(used_MiB_strictly_below=256, free_MiB_strictly_above=80000,
                   utilization_percent_strictly_below=5, no_compute_PIDs=True,
                   per_device_exclusive_advisory_WRITE_flock=True, fresh_recheck=True,
                   foreign_boot_start_identity_gate=True))

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024), b''):h.update(chunk)
    return h.hexdigest()

def load(path):return json.loads(Path(path).read_text(encoding='utf-8'))

POLICY.update(validation_interval_updates=10,first_plateau_stop=True,plateau_window_units='optimizer_updates',selection_score='all_three_pool_seed_mean')

def validate_policy(policy):
    if policy != POLICY:raise ValueError('Batch science/logging/guard policy differs from authorized preparation')

def validate_execution_world_size(actual_world_size,plan):
    validate_policy(plan['policy'])
    if actual_world_size!=POLICY['world_size']:raise ValueError('Actual worker count differs from registered two-H200 method')

def validate_sample(sample, *, check_files=False):
    if not re.fullmatch(r'[a-z0-9][a-z0-9_-]{0,63}',sample.get('sample_id','')):
        raise ValueError('Sample ID must be a safe unique identifier')
    for key in ['source_prompt','target_prompt']:
        if not isinstance(sample.get(key),str) or not sample[key].strip():raise ValueError('Missing exact '+key)
    if sample['source_prompt']==sample['target_prompt']:raise ValueError('Source/target prompts are identical')
    image=sample.get('image',{})
    if not isinstance(image.get('path'),str) or not re.fullmatch(r'[a-f0-9]{64}',image.get('sha256','')):
        raise ValueError('Exact input path/SHA256 required')
    if check_files and sha(image['path'])!=image['sha256']:raise ValueError('Input bytes changed')
    shape=sample.get('native_video_shape')
    if not isinstance(shape,list) or len(shape)!=4 or shape[0]!=81 or shape[-1]!=3 or any(type(v)!=int or v<=0 for v in shape):
        raise ValueError('Exact native81 RGB composite geometry required')
    regions=sample.get('camera_regions',{})
    if set(regions)!= {'rear','left_wrist','right_wrist'}:raise ValueError('All3 native camera regions must be identified')
    for box in regions.values():
        if len(box)!=4 or any(type(v)!=int for v in box):raise ValueError('Camera region coordinates must be integers')
        x0,y0,x1,y1=box
        if not (0<=x0<x1<=shape[2] and 0<=y0<y1<=shape[1]):raise ValueError('Camera region is cropped/invalid')
    if 'downstream_evaluation' not in sample:raise ValueError('Explicit existing dataset eligibility/evaluation route required')
    evaluation=sample['downstream_evaluation']
    if evaluation.get('mode') not in ['native_only','eligible_midm_simulator']:raise ValueError('Unknown evaluation route')
    if evaluation['mode']=='eligible_midm_simulator':
        for key in ['eligibility_receipt','idm_checkpoint','reset_recipe','render_gate','execution_runtime','runtime_manifest','record_helper_sha256','controller_method_sha256','case_id']:
            if key not in evaluation:raise ValueError('Eligible downstream route missing '+key)
        evidence=evaluation['eligibility_receipt']
        if not evidence.get('video_positive') or not evidence.get('midm_target_positive'):
            raise ValueError('MIDM/simulator requires existing video/MIDM-positive intersection')
        if evidence.get('sample_id')!=sample['sample_id']:raise ValueError('Eligibility belongs to another sample')
        for key in ['path','sha256','pair_id','parent']:
            if not evidence.get(key):raise ValueError('Eligibility provenance incomplete')
        if check_files and sha(evidence['path'])!=evidence['sha256']:raise ValueError('Eligibility receipt changed')
        if check_files:
            actual=load(evidence['path'])
            if actual.get('schema')!='vidar-stage-eligibility-v1' or actual.get('midm_human_audit_criterion')!='target_instruction_success_only':
                raise ValueError('Existing target-only dataset eligibility schema differs')
            rows=[r for r in actual['entries'] if r['pair_id']==evidence['pair_id'] and r['parent']==evidence['parent'] and r['case_id']==evaluation['case_id']]
            if len(rows)!=1 or not rows[0]['video_evaluation_eligible_by_human_feedback'] or not rows[0]['midm_evaluation_eligible_by_human_feedback']:
                raise ValueError('Actual dataset row is outside video/MIDM-positive intersection')
        for key in ['idm_checkpoint','reset_recipe','render_gate','runtime_manifest']:
            item=evaluation[key]
            if not isinstance(item,dict) or not item.get('path') or not re.fullmatch(r'[a-f0-9]{64}',item.get('sha256','')):raise ValueError('Missing pinned downstream '+key)
            if check_files and sha(item['path'])!=item['sha256']:raise ValueError('Downstream evidence changed: '+key)
        for key in ['record_helper_sha256','controller_method_sha256']:
            if not re.fullmatch(r'[a-f0-9]{64}',evaluation[key]):raise ValueError('Missing downstream scientific method digest')
    return sample

def validate_manifest(manifest, *, check_files=False):
    if manifest.get('status')!='registered_user_samples':raise ValueError('Samples are not registered; preparation cannot execute')
    if not re.fullmatch(r'[a-z0-9][a-z0-9_-]{0,63}',manifest.get('batch_id','')):raise ValueError('Unsafe batch identity')
    validate_policy(manifest['policy'])
    if manifest.get('model')!=MODEL:raise ValueError('Released5B model paths changed')
    samples=manifest.get('samples',[])
    if len(samples)!=1:raise ValueError('Exactly one explicitly authorized sample is required')
    if len({s['sample_id'] for s in samples})!=len(samples):raise ValueError('Duplicate sample ID')
    if len({s.get('wandb_run_id') for s in samples})!=len(samples):raise ValueError('Each sample needs one distinct stable W&B ID')
    for s in samples:
        validate_sample(s,check_files=check_files)
        if not re.fullmatch(r'[a-z0-9]{8,32}',s.get('wandb_run_id','')):raise ValueError('Missing stable sample W&B ID')
    return manifest

def stage1_command(python, source, plan_path, root):
    return [python,str(Path(source)/'scripts/run_vidar_fresh_d0.py'),
        '--reference-config',str(Path(root)/'stage1-reference.json'),
        '--image',load(plan_path)['image']['path'],'--family','adam',
        '--output',str(Path(root)/'d0'),'--mass-sample-plan',str(plan_path)]

def training_command(python, source, plan_path, root):
    p=load(plan_path);validate_policy(p['policy']);validate_sample(p)
    cmd=[python,'-m','torch.distributed.run','--standalone',f"--nproc_per_node={POLICY['world_size']}",
         str(Path(source)/'scripts/run_vidar_onpolicy_fulltrajectory_sp.py')]
    for key,value in {**{k:p['model'][k] for k in ['ckpt_dir','vidar_pt']},**NATIVE,'image':p['image']['path'],
            'source_prompt':p['source_prompt'],'target_prompt':p['target_prompt'],
            'stage1_checkpoint':None,
            'controls_checkpoint':None,
            'output_dir':str(Path(root)/'training')}.items():
        if value is not None:cmd+=['--'+key.replace('_','-'),str(value)]
    cmd+=['--train-seeds','1234','--heldout-seed','1234','--evaluation-seed','1234',
        '--teacher-updates','0','--pixel-updates','0','--stage-cap-hours','0',
        '--teacher-optimizer','adam','--teacher-lr','.003','--pixel-optimizer','adam','--pixel-lr','.001',
        '--teacher-beta1','.9','--teacher-beta2','.999','--pixel-beta1','.9','--pixel-beta2','.999',
        '--optimizer-epsilon','1e-8','--gradient-clip','10','--checkpoint-interval','12','--video-interval','30',
        '--allocator-clear-mode','objective','--pixel-score-mode','streamed','--stop-after','pixel',
        '--wandb-mode','disabled','--wandb-entity','','--wandb-project','vidar-reproduction',
        '--wandb-run',p['sample_id'],'--mass-sample-plan',str(plan_path)]
    return cmd

def validate_args(a, plan):
    validate_policy(plan['policy']);validate_sample(plan,check_files=True)
    if plan.get('model')!=MODEL or a.ckpt_dir!=MODEL['ckpt_dir'] or a.vidar_pt!=MODEL['vidar_pt']:
        raise ValueError('Frozen released model arguments changed')
    for key,value in NATIVE.items():
        if getattr(a,key)!=value:raise ValueError('Native argument changed: '+key)
    for key,value in dict(teacher_lr=.003,pixel_lr=.001,teacher_optimizer='adam',pixel_optimizer='adam',
            teacher_beta1=.9,teacher_beta2=.999,pixel_beta1=.9,pixel_beta2=.999,
            optimizer_epsilon=1e-8,gradient_clip=10.,checkpoint_interval=12,video_interval=30,
            teacher_updates=0,pixel_updates=0,stage_cap_hours=0.,train_seeds=[1234],heldout_seed=1234,
            evaluation_seed=1234,allocator_clear_mode='objective',pixel_score_mode='streamed',stop_after='pixel',wandb_mode='disabled',
            wandb_entity=None,wandb_project='vidar-reproduction').items():
        if getattr(a,key)!=value:raise ValueError('Unregistered sample argument: '+key)
    if a.source_prompt!=plan['source_prompt'] or a.target_prompt!=plan['target_prompt'] or a.image!=plan['image']['path']:
        raise ValueError('Native sample inputs differ')
    if any(getattr(a,k,None) for k in ['accepted_teacher_checkpoint','teacher_lr_study_plan','pixel_lr_study_plan','zero_d0_teacher_plan','fresh_loss_gate_plan','efficiency_extension_plan','direct_prediction_pixel_plan','efficiency_profile_only','efficiency_optimizer_screen','efficiency_streamed_score_profile']):
        raise ValueError('Sample cannot reuse a teacher or execute other study routes')
    if a.stage1_checkpoint or a.controls_checkpoint:raise ValueError('Stage1 ablation forbids adopted checkpoints/controls')
    if plan.get('stage1_ablation') != {'skipped':True,'teacher_initialization':'exact_clean_zero_offset','fresh_adam':True}:raise ValueError('Missing explicit Stage1-ablation registration')

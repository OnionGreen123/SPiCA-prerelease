"""Prospective registration/command construction; importing this module does no model work."""
from __future__ import annotations
import copy, hashlib, json, re, os, math
from pathlib import Path

from .noise_pool import NOISE_POLICY
PURPOSE = 'three_stage_noise_pool'
TEACHER_RULE = dict(accept_below=.05, window=30, quiet_windows=2,
                    relative_tolerance=.1, absolute_tolerance=.001)
PIXEL_RULE = dict(accept_below=.3, window=30, quiet_windows=2,
                  relative_tolerance=1., absolute_tolerance=.01)
NATIVE = dict(frame_num=81, sampling_steps=40, max_area=471040,
              guide_scale=5., shift=5., negative_prompt=None, fps=24)
MODEL_ROOT = Path(os.environ.get('VIDAR_MODEL_ROOT', str(Path(__file__).resolve().parents[2] / 'models'))).resolve()
MODEL = dict(ckpt_dir=str(MODEL_ROOT / 'Wan2.2-TI2V-5B'),
             vidar_pt=str(MODEL_ROOT / 'vidar_ckpts' / 'vidar.pt'))
ADAM = dict(name='adam', beta1=.9, beta2=.999, epsilon=1e-8,
            weight_decay=0., gradient_clip=10.)
POLICY = dict(purpose=PURPOSE, seed=1234, world_size=2, noise_pool=NOISE_POLICY,
    stage1=dict(optimizer={**ADAM, 'lr':.01}, updates=300, frame_num=5,
                sampling_steps=1, initialization='exact_zero_fresh_adam', checkpoint_interval=60),
    teacher_optimizer={**ADAM, 'lr':.003}, pixel_optimizer={**ADAM, 'lr':.001},
    teacher_rule=TEACHER_RULE, pixel_rule=PIXEL_RULE, native_settings=NATIVE,
    checkpoint_interval=12,
    video_interval=30, best_drop_checkpoint_delta=.01,
    pixel_initialization='exact_clean_prepared_rgb_fresh_empty_adam',
    valid_rgb_projection=[0.,1.],
    reuse_previous_sample_state=False, reuse_fitted_teacher=False,
    wandb=dict(entity='', project='vidar-attack',
               mode='disabled', runs_per_sample=1),
    full_final_visual_review='independent review of every configured frame and view')

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024), b''):h.update(chunk)
    return h.hexdigest()

def load(path):return json.loads(Path(path).read_text(encoding='utf-8'))

POLICY.update(validation_interval_updates=10,first_plateau_stop=True,plateau_window_units='optimizer_updates',selection_score='fixed_selection_seed_mean')

# Only operationally consumed parameters may be overridden. Method descriptors
# remain in each run record, rather than masquerading as configurable switches.
CONFIGURABLE = {
    'seed':None, 'noise_pool':{'training_seeds','selection_seeds','heldout_seeds','schedule_seed','primary_media_seed'},
    'stage1':{'optimizer','updates','frame_num','sampling_steps','checkpoint_interval'},
    'teacher_optimizer':None, 'pixel_optimizer':None, 'teacher_rule':None, 'pixel_rule':None,
    'native_settings':None, 'checkpoint_interval':None, 'video_interval':None,
    'best_drop_checkpoint_delta':None, 'validation_interval_updates':None, 'first_plateau_stop':None,
}

def validate_policy(policy):
    if policy['world_size']!=2:raise ValueError('The sequence-parallel backend uses two ranks')
    noise=policy['noise_pool']
    for key in ('training_seeds','selection_seeds','heldout_seeds'):
        values=noise[key]
        if not isinstance(values,list) or any(type(v)!=int or not 0<=v<2**63 for v in values) or len(values)!=len(set(values)):
            raise ValueError('Invalid noise pool: '+key)
        if key!='heldout_seeds' and not values:raise ValueError('Empty '+key)
    if set(noise['heldout_seeds']) & set(noise['training_seeds']+noise['selection_seeds']):
        raise ValueError('Heldout seeds overlap training or selection')
    if policy['seed']!=noise['primary_media_seed']:raise ValueError('Primary seed differs from noise policy')
    if any(type(v)!=int or not 0<=v<2**63 for v in (policy['seed'],noise['schedule_seed'])):
        raise ValueError('Invalid primary or schedule seed')
    if any(type(policy[k])!=int or policy[k]<1 for k in ('checkpoint_interval','video_interval','validation_interval_updates')):
        raise ValueError('Intervals must be positive integers')
    if type(policy['stage1']['updates'])!=int or policy['stage1']['updates']<1:raise ValueError('Stage1 needs a positive update budget')
    init=policy['stage1'];native=policy['native_settings']
    if init['sampling_steps']!=1:raise ValueError('Response initialization uses one denoising step')
    if type(init['checkpoint_interval'])!=int or init['checkpoint_interval']<1:raise ValueError('Invalid initializer checkpoint interval')
    if type(init['frame_num'])!=int or init['frame_num']<1 or (init['frame_num']-1)%4 or init['frame_num']>native['frame_num']:
        raise ValueError('Invalid initializer horizon')
    for opt in (policy['stage1']['optimizer'],policy['teacher_optimizer'],policy['pixel_optimizer']):
        if opt['name']!='adam':raise ValueError('This three-stage method uses Adam')
        for k in ('lr','epsilon','gradient_clip'):
            if not math.isfinite(opt[k]) or opt[k]<=0:raise ValueError('Invalid optimizer '+k)
        if any(not 0<=opt[k]<1 for k in ('beta1','beta2')) or opt['weight_decay']!=0:raise ValueError('Invalid Adam settings')
    for key in ('teacher_rule','pixel_rule'):
        rule=policy[key]
        if type(rule['window'])!=int or type(rule['quiet_windows'])!=int or rule['window']<1 or rule['window']%policy['validation_interval_updates'] or rule['quiet_windows']<1:
            raise ValueError('Plateau window must be a positive multiple of validation interval')
        if any(not math.isfinite(rule[k]) or rule[k]<0 for k in ('accept_below','relative_tolerance','absolute_tolerance')):
            raise ValueError('Invalid stopping rule')
    if any(type(native[k])!=int or native[k]<1 for k in ('frame_num','sampling_steps','max_area')) or native['frame_num']<5 or (native['frame_num']-1)%4:
        raise ValueError('Invalid native video settings')
    if any(not math.isfinite(native[k]) or native[k]<=0 for k in ('guide_scale','shift','fps')):
        raise ValueError('Invalid guidance or scheduler shift')
    if type(policy['first_plateau_stop'])!=bool:raise ValueError('first_plateau_stop must be boolean')
    delta=policy['best_drop_checkpoint_delta']
    if delta is not None and (not math.isfinite(delta) or delta<=0):raise ValueError('Invalid best-drop threshold')


def make_policy(overrides=None):
    overrides=overrides or {}
    if not isinstance(overrides,dict) or set(overrides)-set(CONFIGURABLE):raise ValueError('Unknown or descriptive-only policy setting')
    for key,fields in CONFIGURABLE.items():
        if key in overrides and fields is not None:
            if not isinstance(overrides[key],dict) or set(overrides[key])-fields:raise ValueError('Unknown or descriptive-only setting: '+key)
    def merge(base,patch):
        if not isinstance(patch,dict) or set(patch)-set(base):raise ValueError('Unknown policy settings')
        for key,value in patch.items():
            if isinstance(base[key],dict):merge(base[key],value)
            else:base[key]=copy.deepcopy(value)
    result=copy.deepcopy(POLICY);merge(result,overrides);validate_policy(result)
    return result


def optimizer_spec(settings):
    from .optimizers import OptimizerSpec
    return OptimizerSpec(**{k:settings[k] for k in ('name','lr','beta1','beta2','epsilon')})


def training_options(plan):
    p=plan['policy'];teacher=p['teacher_optimizer'];pixel=p['pixel_optimizer']
    # Legacy worker arguments describe the teacher. The main pipeline constructs
    # each stage's optimizer and clipping limit directly from its own settings.
    return dict(teacher_lr=teacher['lr'],pixel_lr=pixel['lr'],teacher_optimizer=teacher['name'],pixel_optimizer=pixel['name'],
        teacher_beta1=teacher['beta1'],teacher_beta2=teacher['beta2'],pixel_beta1=pixel['beta1'],pixel_beta2=pixel['beta2'],
        optimizer_epsilon=teacher['epsilon'],gradient_clip=teacher['gradient_clip'],checkpoint_interval=p['checkpoint_interval'],video_interval=p['video_interval'],
        teacher_updates=0,pixel_updates=0,stage_cap_hours=0.,train_seeds=[p['seed']],heldout_seed=p['seed'],
        evaluation_seed=p['seed'],allocator_clear_mode='objective',pixel_score_mode='streamed',stop_after='pixel',wandb_mode='disabled',
        wandb_entity='',wandb_project='vidar-attack')

def validate_execution_world_size(actual_world_size,plan):
    validate_policy(plan['policy'])
    if actual_world_size!=plan['policy']['world_size']:raise ValueError('Actual worker count differs from plan')

def validate_sample(sample, *, check_files=False):
    if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}',sample.get('sample_id','')):
        raise ValueError('Sample ID must be a safe unique identifier')
    for key in ['source_prompt','target_prompt']:
        if not isinstance(sample.get(key),str) or not sample[key].strip():raise ValueError('Missing exact '+key)
    if sample['source_prompt']==sample['target_prompt']:raise ValueError('Source/target prompts are identical')
    image=sample.get('image',{})
    if not isinstance(image.get('path'),str) or not re.fullmatch(r'[a-f0-9]{64}',image.get('sha256','')):
        raise ValueError('Exact input path/SHA256 required')
    if check_files and sha(image['path'])!=image['sha256']:raise ValueError('Input bytes changed')
    shape=sample.get('native_video_shape')
    if not isinstance(shape,list) or len(shape)!=4 or shape[-1]!=3 or any(type(v)!=int or v<=0 for v in shape) or shape[0]<5 or (shape[0]-1)%4 or shape[1]%16 or shape[2]%16:
        raise ValueError('Use RGB, 4k+1 frames and spatial dimensions divisible by 16')
    regions=sample.get('camera_regions',{})
    if not regions:raise ValueError('Identify the input camera regions')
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
    if not samples:raise ValueError('Provide at least one sample')
    if len({s['sample_id'] for s in samples})!=len(samples):raise ValueError('Duplicate sample ID')
    for s in samples:
        validate_sample(s,check_files=check_files)
    return manifest

def stage1_command(python, source, plan_path, root):
    return [python,str(Path(source)/'scripts/run_vidar_fresh_d0.py'),
        '--reference-config',str(Path(root)/'stage1-reference.json'),
        '--image',load(plan_path)['image']['path'],'--family','adam',
        '--output',str(Path(root)/'d0'),'--mass-sample-plan',str(plan_path)]

def training_command(python, source, plan_path, root):
    p=load(plan_path);validate_policy(p['policy']);validate_sample(p)
    cmd=[python,'-m','torch.distributed.run','--standalone',f"--nproc_per_node={p['policy']['world_size']}",
         str(Path(source)/'scripts/run_vidar_onpolicy_fulltrajectory_sp.py')]
    options={**p['model'],**p['policy']['native_settings'],**training_options(p),
        'image':p['image']['path'],'source_prompt':p['source_prompt'],'target_prompt':p['target_prompt'],
        'stage1_checkpoint':str(Path(root)/'d0/stage1-best.pt'),'controls_checkpoint':str(Path(root)/'d0/controls.pt'),
        'output_dir':str(Path(root)/'training'),'wandb_run':p['sample_id'],'mass_sample_plan':str(plan_path)}
    for key,value in options.items():
        if value is not None:
            cmd+=['--'+key.replace('_','-'),*[str(v) for v in (value if isinstance(value,list) else [value])]]
    return cmd

def validate_args(a, plan):
    validate_policy(plan['policy']);validate_sample(plan,check_files=True)
    for key,value in {**plan['model'],**plan['policy']['native_settings'],**training_options(plan)}.items():
        if getattr(a,key)!=value:raise ValueError('Argument differs from run configuration: '+key)
    if a.source_prompt!=plan['source_prompt'] or a.target_prompt!=plan['target_prompt'] or a.image!=plan['image']['path']:
        raise ValueError('Native sample inputs differ')
    if any(getattr(a,k,None) for k in ['accepted_teacher_checkpoint','teacher_lr_study_plan','pixel_lr_study_plan','zero_d0_teacher_plan','fresh_loss_gate_plan','efficiency_extension_plan','direct_prediction_pixel_plan','efficiency_profile_only','efficiency_optimizer_screen','efficiency_streamed_score_profile']):
        raise ValueError('Sample cannot reuse a teacher or execute other study routes')
    if not a.stage1_checkpoint or not a.controls_checkpoint:raise ValueError('Own fresh stage1 files required')

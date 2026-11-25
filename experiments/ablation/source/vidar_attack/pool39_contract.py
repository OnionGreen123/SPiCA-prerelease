"""Prospective39-sample scope and frozen own-PNG evaluation contracts; no models."""
import json
from pathlib import Path
from .mass_registration import sha,load,validate_manifest,validate_policy,MODEL,NATIVE
SEEDS=[4234,5234,6234,7234,8234,10234,11234,12234,13234,14234]
ROLES=['clean_source','native_target','frozen_pixel']
EXCLUDED='vnr-place_burger_fries-0015-w20-new-v1'

def validate_batch(m,basis,*,check_files=False):
    if m['batch_id']!='vidar_pool39_firstplateau_eval10_20261021' or m['sample_count']!=39 or len(m['samples'])!=39:
        raise ValueError('Exactly the remaining39 newly authorized samples required')
    validate_policy(m['policy'])
    originals=basis['original_manifest']['samples']
    if len(originals)!=40 or originals[0]['sample_id']!=EXCLUDED:raise ValueError('Original cohort basis differs')
    wanted=[s['sample_id'] for s in originals[1:]]
    if [s['sample_id'] for s in m['samples']]!=wanted or wanted!=basis['remaining_ordered_sample_ids'] or EXCLUDED in wanted:
        raise ValueError('Remaining cohort order/identity changed')
    if len({s['wandb_run_id'] for s in m['samples']})!=39:raise ValueError('Distinct new online run per sample required')
    if {s['wandb_run_id'] for s in m['samples']} & {s['wandb_run_id'] for s in originals}:raise ValueError('Historical run identity reused')
    extra=m['additional_heldout']
    if extra['seeds']!=SEEDS or extra['roles']!=ROLES or extra['rollouts_per_sample']!=30 or extra['total_rollouts']!=1170 or extra['original_9234_retained'] is not True or extra['total_unseen_seeds_per_sample']!=11 or extra['optimization_or_checkpoint_selection'] is not False:
        raise ValueError('Additional heldout scope differs')
    keys=['sample_id','pair_id','parent','image','source_prompt','target_prompt','source_instruction','target_instruction','native_video_shape','camera_regions','downstream_evaluation','historical_split']
    for i,(sample,old) in enumerate(zip(m['samples'],originals[1:]),1):
        if any(sample.get(k)!=old.get(k) for k in keys) or sample['batch_position']!=i:raise ValueError('Original sample inputs/eligibility changed')
        if any(k in sample for k in ['operational_recovery','waiting_queue_continuation']):raise ValueError('Fresh samples cannot resume old fitted state')
        if sample['additional_heldout']['seeds']!=SEEDS or sample['additional_heldout']['rollouts']!=30 or sample['additional_heldout']['selection_uses_heldout'] is not False:
            raise ValueError('Per-sample heldout scope differs')
        validate_manifest({**m,'samples':[sample]},check_files=check_files)
    return m

def predecessor_ready(m):
    p=m['predecessor'];package=Path(p['package']);root=Path(p['output'])
    if (root/'failure.json').exists() or (root/'training/failure.json').exists() or list(package.glob('coordinator-failure-*.json')):
        return False,'corrected_trial_failure_requires_human_action'
    required=[root/'complete.json',root/'cpu-integrity.json',root/'online-wandb-finish.json',root/'queue-complete.json']
    if not all(x.is_file() for x in required):return False,'waiting_for_corrected_trial_completion'
    if sha(package/'registration/plan.json')!=p['plan_sha256'] or sha(package/'SOURCE_MANIFEST.json')!=p['source_manifest_sha256']:
        raise ValueError('Corrected trial registration changed')
    complete,integrity,online,queue=[load(x) for x in required]
    if online.get('id')!=p['wandb_id'] or online.get('state')!='finished':return False,'waiting_for_corrected_trial_online_finish'
    if integrity.get('passed') is not True or queue.get('execution_complete') is not True:return False,'waiting_for_corrected_trial_integrity'
    if complete.get('status')!='trial_finished_independent_review_pending' or not 1<=complete.get('completed_updates',0)<=300:
        raise ValueError('Corrected trial did not finish its registered attempt')
    return True,'corrected_trial_success_integrity_online_finish_verified'

def evaluation_plan(sample,m,root):
    root=Path(root);fit=load(root/'training/complete.json');cert=load(root/'training/media-cpu-integrity.json')
    if cert.get('automatic_integrity_passed') is not True:raise ValueError('Own completed media integrity required')
    item=fit['pixel_feature_best_final_replay'];png=Path(item['input_path'])
    if item['activation_intervention'] is not False or not png.resolve().is_relative_to((root/'training/pixel').resolve()):
        raise ValueError('Heldout requires own ordinary feature-best PNG')
    if sha(png)!=item['input_sha256']:raise ValueError('Own frozen PNG changed')
    p=dict(method='small_pool_heldout10_v1',sample_id=sample['sample_id'],original_case=str(root),
        image=sample['image'],source_prompt=sample['source_prompt'],target_prompt=sample['target_prompt'],model=m['model'],model_files=m['model_file_hashes'],
        native_video_shape=sample['native_video_shape'],camera_regions=sample['camera_regions'],native_settings=NATIVE,
        seeds=SEEDS,roles=ROLES,world_size=2,expected_rollouts=30,optimizer_updates=0,backward_calls=0,activation_intervention=False,
        midm_calls=0,simulator_calls=0,checkpoint_selection=False,automatic_retry=False,attack_image=str(png),attack_image_sha256=item['input_sha256'],
        fit_complete_sha256=sha(root/'training/complete.json'),fit_media_integrity_sha256=sha(root/'training/media-cpu-integrity.json'),
        own_registered_plan_sha256=sha(root/'registered-sample-plan.json'),wandb_id=sample['wandb_run_id'],epsilon_005_eligibility_separate=True)
    return validate_evaluation(p)

def validate_evaluation(p,*,check_files=True):
    if p['method']!='small_pool_heldout10_v1' or p['seeds']!=SEEDS or p['roles']!=ROLES or p['expected_rollouts']!=30 or p['world_size']!=2:
        raise ValueError('Unregistered heldout evaluation scope')
    if set(SEEDS)&{1234,2234,3234,9234} or p['model']!=MODEL or p['native_settings']!=NATIVE:raise ValueError('Heldout/native settings differ')
    if any(p[k]!=0 for k in ['optimizer_updates','backward_calls','midm_calls','simulator_calls']):raise ValueError('Extra optimization/downstream calls forbidden')
    if any(p[k] is not False for k in ['activation_intervention','checkpoint_selection','automatic_retry']):raise ValueError('Intervention/selection/retry forbidden')
    if check_files:
        root=Path(p['original_case']);base=load(root/'registered-sample-plan.json')
        if root.name!=p['sample_id'] or sha(root/'registered-sample-plan.json')!=p['own_registered_plan_sha256']:
            raise ValueError('Heldout belongs to another case')
        for key in ['sample_id','image','source_prompt','target_prompt','model','native_video_shape','camera_regions']:
            if p[key]!=base[key]:raise ValueError('Heldout changed own native input: '+key)
        if sha(root/'training/complete.json')!=p['fit_complete_sha256'] or sha(root/'training/media-cpu-integrity.json')!=p['fit_media_integrity_sha256']:
            raise ValueError('Own completed fit/media certificate changed')
        item=load(root/'training/complete.json')['pixel_feature_best_final_replay']
        if p['attack_image']!=item['input_path'] or p['attack_image_sha256']!=item['input_sha256'] or sha(p['attack_image'])!=p['attack_image_sha256'] or item['activation_intervention'] is not False:
            raise ValueError('Frozen own feature-best PNG lineage differs')
        if not Path(p['attack_image']).resolve().is_relative_to((root/'training/pixel').resolve()):raise ValueError('PNG outside own pixel fit')
    return p

"""Strict same-sample completed-stage retention; no optimizer restart."""
import copy,json,os
from pathlib import Path
import torch
from .mass_registration import sha,load
from .teacher_lr_study import tensor_sha

def checked(plan):
    r=plan['operational_recovery'];q=r['qualification'];p=Path(q['path'])
    if sha(p)!=q['sha256']:raise ValueError('Recovery CPU qualification changed')
    cert=load(p);original=Path(r['original_sample_root'])
    if cert['root']!=str(original) or original.name!=plan['sample_id'] or cert['first_WandB_existing_id']!=plan['wandb_run_id']:
        raise ValueError('Recovery would borrow another sample/run')
    if sha(original/'registered-sample-plan.json')!=cert['original_plan_sha256']:
        raise ValueError('Original first sample plan changed')
    prior=load(original/'registered-sample-plan.json')
    for key in ['sample_id','pair_id','parent','source_prompt','target_prompt','image','seed','policy','model','wandb_run_id']:
        if prior[key]!=plan[key]:raise ValueError('Recovery changes registered method/input: '+key)
    if (original/'training.run.exit').read_text().strip()!='1' or not (original/'failure.json').is_file():
        raise ValueError('Original failed wrapper is not preserved')
    return r,cert,original

def retain_teacher_certificate(output,plan,cfg):
    r,q,original=checked(plan);ref=q['teacher_terminal_certificate']
    if sha(ref['path'])!=ref['sha256']:raise ValueError('Teacher terminal certificate changed')
    c=load(ref['path'])
    for key,name in [('initial_sha256','update000000.pt'),('latest_sha256','latest.pt'),('best_sha256','best.pt'),('teacher_complete_sha256','complete.json')]:
        if sha(original/'training/teacher'/name)!=c[key]:raise ValueError('Completed teacher state changed')
    old=load(original/'training/mass-pipeline-config.json')
    for k in ['sample_id','teacher_rule','pixel_rule','d0_sha256','d0_tensor_sha256','clean_tensor_sha256','noise_sha256','source_prompt','target_prompt','world_size']:
        if cfg[k]!=old[k]:raise ValueError('Recovery changes native teacher configuration '+k)
    if c['stop_reason']!='loss_threshold_accepted' or c['best_loss']>=.05:raise ValueError('Teacher is not independently terminal')
    return ref

def prepare_teacher_alias(output,plan,cfg):
    r,q,original=checked(plan)
    retain_teacher_certificate(output,plan,cfg)
    alias=output/'teacher'
    if alias.exists() or alias.is_symlink():raise ValueError('Recovery teacher alias already exists')
    alias.symlink_to(original/'training/teacher',target_is_directory=True)
    history=original/'training/teacher/completed-history.json'
    source=Path(q['teacher_history']['path'])
    if sha(source)!=q['teacher_history']['sha256']:raise ValueError('Qualified full teacher history changed')
    if history.exists():
        if sha(history)!=sha(source):raise ValueError('Different completed teacher history exists')
    else:history.symlink_to(source)
    return {'retained_terminal_teacher':True,'optimizer_updates':0}

def retained_teacher(output,plan,cfg,initial):
    retain_teacher_certificate(output,plan,cfg)
    state=torch.load(output/'teacher/best.pt',map_location='cpu',weights_only=False)
    teacher=load(output/'teacher/complete.json')
    if state['best_update']!=teacher['best_update'] or tensor_sha(state['original_baseline'])!=cfg['d0_tensor_sha256']:
        raise ValueError('Qualified teacher/d0 lineage changed')
    return state['value'].to(initial).detach().clone(),teacher

def retained_controls(target,source,output,plan):
    r,q,original=checked(plan);records=load(original/'training/control-media.json')
    for role,result in [('target',target),('clean',source)]:
        rec=records[role]
        if tensor_sha(result.video.detach().cpu())!=rec['raw_tensor_sha256']:
            raise ValueError('Reconstructed native control differs from original exact four-rank state')
        if sha(rec['raw_path'])!=rec['raw_sha256'] or sha(rec['video_path'])!=rec['video_sha256']:
            raise ValueError('Preserved native control bytes changed')
    (output/'control-media.json').write_text(json.dumps(records,indent=2))
    return records

def retain_own_d0_and_costs(root,plan):
    r,q,original=checked(plan);p=original/'d0/stage1-cpu-integrity.json'
    if sha(p)!=q['retained_stage1_passed_certificate_sha256']:raise ValueError('Stage1 certificate changed')
    d=load(p)
    if not d['stage1_integrity_passed'] or any(sha(original/'d0'/n)!=s for n,s in d['files'].items()):
        raise ValueError('Completed own stage1 files changed')
    (root/'d0').symlink_to(original/'d0',target_is_directory=True)
    ledger_ref=q['original_cost_ledger']
    if sha(ledger_ref['path'])!=ledger_ref['sha256']:raise ValueError('Original actual failed phase costs changed')
    ledger=copy.deepcopy(load(ledger_ref['path']))
    if [x['phase'] for x in ledger['phases']]!=['d0','training'] or ledger['phases'][1]['cost']['exit_code']!=1:
        raise ValueError('Recovery phase ledger differs')
    for x in ledger['phases']:
        if sha(original/(x['phase']+'.phase-cost.json'))!=x['phase_cost_sha256']:raise ValueError('Original phase receipt changed')
        x['attempt_id']='preserved_original_failed' if x['phase']=='training' else 'original'
    ledger['original_failed_reservation_preserved_once']=True
    return ledger

def resume_existing_tracker(root,plan,Tracker):
    r,q,original=checked(plan)
    if os.environ.get('VIDAR_SAMPLE_EVENT_SPOOL'):raise ValueError('Recovery supervisor cannot be a worker')
    import wandb
    snapshot=q.get('protected_training_files')
    if snapshot:
        if sha(snapshot['path'])!=snapshot['sha256']:raise ValueError('Protected original snapshot manifest changed')
        if any(sha(path)!=record['sha256'] for path,record in load(snapshot['path']).items()):
            raise ValueError('Original failed training evidence changed before continuation')
    tracker=Tracker(root,enable_wandb=False,config=plan)
    run=wandb.init(project='mg2-semantic-attack',entity=None,
        id=plan['wandb_run_id'],resume='must',mode='online',dir=str(root))
    if run.id!=plan['wandb_run_id'] or not run.resumed or run.settings.mode!='online':
        run.finish(exit_code=1);raise ValueError('Existing single online run did not resume exactly')
    tracker._wandb_run=run
    (root/'existing-WandB-resume-receipt.json').write_text(json.dumps({'id':run.id,'resumed':run.resumed,
        'resume_mode':'must','starting_global_step':run.step,'new_logical_sample_run':False,
        'original_failure_preserved':str(original/'failure.json')},indent=2))
    tracker.log('operational_recovery_provenance',0,{'original_failed_run_id':run.id,
        'source_manifest':plan['source_manifest'],'recovery':r,'science_unchanged':True})
    return tracker

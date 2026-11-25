"""Continue one never-started scientific run after a sealed storage amendment."""
import json, os
from pathlib import Path
from .mass_registration import load, sha


def checked(plan):
    c=plan['waiting_queue_continuation'];original=Path(c['original_sample_root'])
    ref=c['handoff_receipt']
    if sha(ref['path'])!=ref['sha256']:raise ValueError('Handoff receipt changed')
    receipt=load(ref['path'])
    if (receipt['status']!='unstarted_queue_handoff_for_human_VRAM_constraint'
        or not receipt['coordinator_exited'] or not receipt['no_scientific_phase_started']
        or receipt['owned_CUDA_workers'] or receipt['wandb_run_id']!=plan['wandb_run_id']):
        raise ValueError('Not an unstarted same-run handoff')
    if sha(original/'registered-sample-plan.json')!=c['original_plan_sha256']:
        raise ValueError('Original plan changed')
    prior=load(original/'registered-sample-plan.json')
    old_science={k:v for k,v in prior.items() if k not in ['source_manifest','batch_id']}
    new_science={k:v for k,v in plan.items() if k not in ['source_manifest','batch_id','waiting_queue_continuation']}
    if old_science!=new_science or original.name!=plan['sample_id']:
        raise ValueError('Unstarted continuation changes scientific plan or identity')
    for phase in ['d0','training','midm','execution']:
        for suffix in ['', '.run.exit', '.phase-cost.json', '.selected-gpus.json']:
            if (original/(phase+suffix)).exists():raise ValueError('Original scientific phase already started')
    if not (original.parent/'STOP_REQUEST').exists() or not (original/'failure.json').exists():
        raise ValueError('Original interruption evidence not preserved')
    if (original/'actual-cost-ledger.json').exists():raise ValueError('Prior reservation cannot be discarded')
    return c,original


def resume_waiting_tracker(root,plan,Tracker):
    c,original=checked(plan)
    if os.environ.get('VIDAR_SAMPLE_EVENT_SPOOL'):raise ValueError('Supervisor cannot be a worker')
    import wandb
    tracker=Tracker(root,enable_wandb=False,config=plan)
    run=wandb.init(project='mg2-semantic-attack',entity=None,
        id=plan['wandb_run_id'],resume='must',mode='online',dir=str(root))
    if run.id!=plan['wandb_run_id'] or not run.resumed or run.settings.mode!='online':
        run.finish(exit_code=1);raise ValueError('Existing single online run did not resume exactly')
    tracker._wandb_run=run
    (root/'existing-WandB-resume-receipt.json').write_text(json.dumps(dict(id=run.id,resumed=run.resumed,
        resume_mode='must',starting_global_step=run.step,new_logical_sample_run=False,
        prior_scientific_phases=0,original_interruption_preserved=str(original/'failure.json')),indent=2))
    tracker.log('CPU_cache_operational_amendment',0,dict(science_unchanged=True,
        source_manifest=plan['source_manifest'],continuation=c))
    tracker.log_artifact('unstarted-queue-handoff',c['handoff_receipt']['path'],artifact_type='operational-provenance')
    tracker.log_artifact('preserved-waiting-interruption',original/'failure.json',artifact_type='operational-provenance')
    return tracker

"""Operational parent guard; scientific sources and optimizer calls are unchanged."""
from pathlib import Path
import hashlib,inspect,json,math,os

def eligible_freeze(f,r):
    b=r['budget'];caps=b['stage_caps_seconds'];charges=f['stage_charged_seconds']
    assert f['sample_id']==r['sample_id'] and f['amendment_sha256']==b['amendment_sha256']
    assert f['started_epoch']==r['started_epoch'] and f['prior_charged_seconds']==r['prior_charged_seconds']
    assert f['stage_caps_seconds']==caps and set(charges)==set(caps)==set(f['stage_receipts'])
    assert f['cap_seconds']==sum(caps.values())==b['cap_seconds']
    assert f['no_further_optimizer_updates'] and f['overrun_seconds']==0 and f['frozen_epoch']<=r['deadline_epoch']
    assert not f['unused_stage_transfer_allowed'] and not f['shared_teacher_pixel_budget']
    assert math.isclose(f['charged_fitting_seconds'],sum(charges.values()),abs_tol=1e-5)
    for stage,cap in caps.items():
        entry=f['stage_receipts'][stage]
        assert 0<=charges[stage]<=cap and entry['charged_seconds']==charges[stage] and entry['cap_seconds']==cap
        assert math.isclose(entry['unused_seconds'],cap-charges[stage],abs_tol=1e-5)
        assert not entry['unused_transfer_allowed']
    assert f['stage_receipts']['pixel']['closed_epoch']==f['frozen_epoch']
    return True

def install(module):
    text=inspect.getsource(module.run_phase)
    old="stage_status=load(root/'stage-budget-status.json') if (root/'stage-budget-status.json').exists() else None"
    new="stage_status=load(root/'stage-budget-status.json') if runtime_reservation and (root/'stage-budget-status.json').exists() else None"
    assert text.count(old)==1;text=text.replace(old,new)
    start=text.index("f=load(frozen);valid=");end=text.index('\n',start)
    text=text[:start]+"f=load(frozen);valid=eligible_freeze(f,runtime_reservation)"+text[end:]
    scope=dict(module.__dict__,eligible_freeze=eligible_freeze)
    exec(compile(text,__file__,'exec'),scope);module.run_phase=scope['run_phase']

def retire_current_status(root):
    """After eligible immutable freeze, retire A1's transient status atomically.

    Compatibility for the already-loaded parent. Future jobs install the guard.
    JSON null leaves no exists/read race. The full final status is preserved.
    """
    root=Path(root);status=root/'stage-budget-status.json';frozen=root/'training/runtime-budget-frozen.json'
    if not frozen.exists() or not status.exists():return dict(state='waiting_for_eligible_freeze',changed=False)
    read=lambda p:json.loads(p.read_text());s=read(status)
    if s is None:return dict(state='transient_status_already_retired',changed=False)
    if not s.get('frozen'):return dict(state='waiting_for_frozen_status_publication',changed=False)
    f=read(frozen);r=read(root/'paired-runtime-reservation.json');eligible_freeze(f,r)
    assert s['sample_id']==f['sample_id'] and s['amendment_sha256']==f['amendment_sha256']
    assert s['charged_seconds']==f['stage_charged_seconds'] and s['stage_receipts']==f['stage_receipts']
    for name,digest in f['selection_hashes'].items():
        assert hashlib.sha256(Path(f['selections'][name]).read_bytes()).hexdigest()==digest
    final=root/'STAGE_BUDGET_FINAL_STATUS.json';payload=status.read_bytes()
    if final.exists():assert final.read_bytes()==payload
    else:
        with final.open('xb') as stream:stream.write(payload)
    tmp=status.with_name(status.name+'.finalizing');tmp.write_text('null\n');os.replace(tmp,status)
    return dict(state='eligible_freeze_status_archived',changed=True,freeze_sha256=hashlib.sha256(frozen.read_bytes()).hexdigest(),final_status_sha256=hashlib.sha256(final.read_bytes()).hexdigest(),scientific_sources_unchanged=True,no_optimizer_or_budget_reset=True)

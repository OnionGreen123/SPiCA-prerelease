"""Explicit same-case cap-amendment continuation; no other sample state reuse."""
from pathlib import Path
from dataclasses import asdict
import copy,hashlib,json,shutil
import torch
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def remap(x,old,new):
    if isinstance(x,str):return x.replace(str(old),str(new))
    if isinstance(x,list):return [remap(v,old,new) for v in x]
    if isinstance(x,dict):return {k:remap(v,old,new) for k,v in x.items()}
    return x
def prepare(meta,root,initial,spec,rule,stage,noise_owner,rank,synchronize):
    assert meta['schema']=='same_case_stage_cap_resume_v2' and meta['stage']==stage
    parent=Path(meta['original_sample_root']);original=parent/'training'/stage
    checkpoint=original/'latest.pt';assert sha(checkpoint)==meta['checkpoint_sha256']
    proof=json.loads(Path(meta['proof_path']).read_text());assert sha(meta['proof_path'])==meta['proof_sha256']
    assert proof['sample_id']==meta['sample_id'] and proof['stage']==stage and proof['checkpoint_sha256']==meta['checkpoint_sha256']
    assert proof['exit_code']==1 and proof['intentional_checkpoint_pause'] and proof['all_science_processes_exited']
    for rel,digest in proof['stage_files'].items():assert sha(original/rel)==digest
    assert sorted(str(p.relative_to(original)) for p in original.rglob('*') if p.is_file())==sorted(proof['stage_files'])
    if rank==0:
        shutil.copytree(original,root)
        for p in root.rglob('*.json'):
            value=json.loads(p.read_text());p.write_text(json.dumps(remap(value,original,root),indent=2)+'\n')
    synchronize()
    state=torch.load(checkpoint,map_location='cpu',weights_only=False)
    assert state['optimizer_spec']==spec.config() and state['rule']==asdict(rule)
    assert torch.equal(state['original_baseline'],initial.detach().cpu()) and not state.get('runtime_budget_stop')
    assert state['history'][-1]['controller']['action'] in ('continue','await_native_validation','verify_neighborhood')
    assert state['history'][-1]['controller'].get('stop',False) is False
    assert state['noise_objective_state']['stage']==stage and state['noise_objective_state']['next_draw_index']==state['update']
    assert noise_owner is not None and callable(noise_owner.load_state_dict)
    from .conservative_audit import audit_conservative_stage
    cfg={stage+'_rule':asdict(rule),'noise_pool':state['noise_objective_state']['policy']}
    selected={**state,'value':state['best_value'],'optimizer':state['best_optimizer'],'update':state['best_update']}
    audit_conservative_stage(state,selected,cfg,stage,'adam',allow_continuation=True,require_terminal=False)
    noise_owner.load_state_dict(state['noise_objective_state'])
    media=[json.loads(p.read_text()) for p in sorted(root.rglob('media-provenance.json'))]
    candidates=[json.loads(p.read_text()) for p in sorted(root.rglob('checkpoint-candidate.json'))]
    state['intermediate_replays']=media;state['best_drop_candidates']=candidates
    state['stage_resume_proof']=meta
    return copy.deepcopy(state)

def retained_teacher(meta,root,initial,device,rank,synchronize):
    """Restore this case's already-closed stage; never optimize it again."""
    assert meta['stage']=='pixel' and meta.get('completed_teacher')
    proof=json.loads(Path(meta['proof_path']).read_text());assert sha(meta['proof_path'])==meta['proof_sha256']
    assert proof['completed_teacher']==meta['completed_teacher'] and proof['intentional_checkpoint_pause']
    original=Path(meta['original_sample_root'])/'training/teacher'
    files=proof['completed_teacher']['files']
    assert sorted(str(p.relative_to(original)) for p in original.rglob('*') if p.is_file())==sorted(files)
    for rel,digest in files.items():assert sha(original/rel)==digest
    if rank==0:
        shutil.copytree(original,root)
        for p in root.rglob('*.json'):
            p.write_text(json.dumps(remap(json.loads(p.read_text()),original,root),indent=2)+'\n')
    synchronize()
    latest=torch.load(root/'latest.pt',map_location='cpu',weights_only=False)
    best=torch.load(root/'best.pt',map_location='cpu',weights_only=False)
    assert torch.equal(latest['original_baseline'],initial.detach().cpu()) and latest['history'][-1]['controller']['stop']
    from .conservative_audit import audit_conservative_stage
    cfg={'teacher_rule':latest['rule'],'noise_pool':latest['noise_objective_state']['policy']}
    audit_conservative_stage(latest,best,cfg,'teacher','adam',require_terminal=True)
    result=json.loads((root/'complete.json').read_text());assert result['proceed'] and result['best_loss']==best['best_loss']
    return best['value'].to(device),result

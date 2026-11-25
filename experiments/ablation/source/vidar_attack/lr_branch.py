"""Explicit rate-only checkpoint branches; all pixels, moments and clocks survive."""
from __future__ import annotations
import copy,json,math,hashlib
from pathlib import Path
import torch

def scaled_rate_state(state,multiplier):
    if not math.isfinite(multiplier) or multiplier<=0:
        raise ValueError('Positive finite multiplier required')
    if state['optimizer_spec']['name'] not in ('lion','adam','momentum_pgd','sgd'):
        raise ValueError('Only registered constant-rate optimizers supported')
    old=state['optimizer_spec']['lr']
    for key in ('optimizer','best_optimizer'):
        if len(state[key]['param_groups'])!=1 or state[key]['param_groups'][0]['lr']!=old:
            raise ValueError('Checkpoint was not at its registered constant rate')
    result=copy.deepcopy(state)
    result['optimizer_spec']['lr']=old*multiplier
    for key in ('optimizer','best_optimizer'):
        result[key]['param_groups'][0]['lr']=old*multiplier
    result['rate_only_branch']={'multiplier':multiplier,'parent_update':state['update'],
        'effective_from_update':state['update']+1,'original_lr':old,'new_lr':old*multiplier,
        'pixels_moments_clocks_history_preserved':True}
    return result

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def prepare_rate_branch(checkpoint,config,output,multiplier,expected_checkpoint_sha,expected_config_sha):
    if sha(checkpoint)!=expected_checkpoint_sha or sha(config)!=expected_config_sha:
        raise ValueError('Parent checkpoint/config bytes differ')
    out=Path(output);out.mkdir(exist_ok=False)
    state=torch.load(checkpoint,map_location='cpu',weights_only=False)
    lineage=json.loads(Path(config).read_text())
    if lineage['optimizer']!=state['optimizer_spec']:
        raise ValueError('Parent optimizer configuration differs')
    result=scaled_rate_state(state,multiplier)
    provenance={**result['rate_only_branch'],'parent_checkpoint':str(checkpoint),
        'parent_checkpoint_sha256':expected_checkpoint_sha,'parent_config':str(config),
        'parent_config_sha256':expected_config_sha,
        'changed_fields':['optimizer_spec.lr','optimizer.param_groups[0].lr','best_optimizer.param_groups[0].lr'],
        'history_not_rewritten':True,'original_files_not_modified':True}
    lineage.update({'optimizer':result['optimizer_spec'],'pixel_optimizer_config':result['optimizer_spec'],
        'pixel_lr':result['optimizer_spec']['lr'],'pixel_learning_rates':[result['optimizer_spec']['lr']],
        'rate_only_branch':provenance,'record_kind':'ancestral_clean_start_lineage_for_explicit_rate_branch'})
    torch.save(result,out/'initial-state.pt')
    (out/'lineage-config.json').write_text(json.dumps(lineage,indent=2))
    manifest={**provenance,'derived_checkpoint':str(out/'initial-state.pt'),
        'derived_checkpoint_sha256':sha(out/'initial-state.pt'),
        'derived_config':str(out/'lineage-config.json'),
        'derived_config_sha256':sha(out/'lineage-config.json')}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    assert sha(checkpoint)==expected_checkpoint_sha and sha(config)==expected_config_sha
    return manifest

"""Strict restoration of registered historical-controller checkpoints."""
from dataclasses import asdict
from pathlib import Path
import copy
import torch
from .optimizer_validation import sha
from .conservative_audit import audit_conservative_stage


def load_conservative_resume(path, expected_sha, initial, spec, rule, stage):
    if not expected_sha or sha(path)!=expected_sha:
        raise ValueError('Registered continuation checkpoint hash differs')
    state=torch.load(path,map_location='cpu',weights_only=False)
    if state['optimizer_spec']!=spec.config() or state['rule']!=asdict(rule):
        raise ValueError('Continuation optimizer/rule differs')
    if state.get('schedule_half_after') is not None and spec.name!='lion':
        raise ValueError('Continuation LR schedule differs')
    if not torch.equal(state['original_baseline'],initial.detach().cpu()):
        raise ValueError('Continuation original clean baseline differs')
    if state['history'][-1]['controller']['action']!='continue':
        raise ValueError('Cannot continue a terminal checkpoint')
    selected={**state,'value':state['best_value'],'optimizer':state['best_optimizer'],
              'update':state['best_update']}
    audit_conservative_stage(state,selected,{stage+'_rule':asdict(rule)},stage,spec.name,
                             allow_continuation=True,require_terminal=False)
    return copy.deepcopy(state)

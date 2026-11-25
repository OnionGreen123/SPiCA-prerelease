"""Finite paired-noise objectives; one reproducible draw per optimizer update."""
import hashlib,json,math
from pathlib import Path

NOISE_POLICY=dict(training_seeds=[1234,2234,3234],selection_seeds=[1234,2234,3234],
    heldout_seeds=[9234],schedule_seed=20261016,primary_media_seed=1234,
    selection_reduction='mean_of_per_noise_normalized_losses',
    gradient_sampling='uniform_one_seed_with_replacement_per_update',
    probe_gradient='mean_over_fixed_selection_set',
    heldout_used_for_selection=False)

def draw_seed(stage,index,policy=NOISE_POLICY):
    if index<0:raise ValueError('Negative draw index')
    # Indexed local PRNG: independent of model, replay, diagnostics and Adam restores.
    import random
    return random.Random(f"{policy['schedule_seed']}:{stage}:{index}").choice(policy['training_seeds'])

class NoisePoolObjective:
    def __init__(self,stage,evaluate,*,policy=NOISE_POLICY):
        self.stage=stage;self.evaluate=evaluate;self.policy=policy;self.draw_index=0
    def state_dict(self):
        return dict(stage=self.stage,next_draw_index=self.draw_index,policy=self.policy)
    def load_state_dict(self,state):
        if state['stage']!=self.stage or state['policy']!=self.policy:raise ValueError('Noise schedule changed on resume')
        self.draw_index=int(state['next_draw_index'])
        if self.draw_index<0:raise ValueError('Invalid saved draw count')
    def __call__(self,value,gradient=False,selection_gradient=False):
        index=None
        if gradient and not selection_gradient:
            index=self.draw_index;seeds=[draw_seed(self.stage,index,self.policy)];self.draw_index+=1
        else:seeds=self.policy['selection_seeds']
        grad=None;rows=[]
        for seed in seeds:
            g,r=self.evaluate(seed,value,gradient)
            if not math.isfinite(float(r['loss'])):raise ValueError('Nonfinite per-noise loss')
            if gradient:grad=g/len(seeds) if grad is None else grad+g/len(seeds)
            rows.append(dict(seed=seed,**r))
        report=dict(loss=sum(float(r['loss']) for r in rows)/len(rows),
            noise_seeds=seeds,noise_draw_index=index,noise_role='training' if index is not None else 'selection',
            per_seed_losses={str(r['seed']):float(r['loss']) for r in rows},
            denoising_call_count=sum(r['denoising_call_count'] for r in rows),
            actual_cfg_branch_forward_calls=sum(r['actual_cfg_branch_forward_calls'] for r in rows),
            denoiser_backward_calls=sum(r['denoiser_backward_calls'] for r in rows),
            single_call_replay_max_error=(None if any(r.get('single_call_replay_max_error',0.) is None for r in rows) else max(r.get('single_call_replay_max_error',0.) for r in rows)),
            replay_check=('separate_same_input_qualification' if any(r.get('single_call_replay_max_error',0.) is None for r in rows) else 'native_replay'),
            per_seed_replay_check={str(r['seed']):r.get('replay_check','native_replay') for r in rows})
        return grad,report
    def selection_gradient(self,value,gradient=True):
        if not gradient:raise ValueError('Selection gradient requires gradient=True')
        return self(value,True,selection_gradient=True)

def check_selection_row(row,policy=NOISE_POLICY):
    seeds=policy['selection_seeds']
    if row['noise_role']!='selection' or row['noise_seeds']!=seeds or row['noise_draw_index'] is not None:
        raise ValueError('Controller observed stochastic training noise')
    values=row['per_seed_losses']
    if set(values)!={str(s) for s in seeds} or not all(math.isfinite(v) for v in values.values()):
        raise ValueError('Incomplete/nonfinite fixed selection losses')
    if abs(row['loss']-sum(values.values())/len(seeds))>1e-10:raise ValueError('Selection mean differs')

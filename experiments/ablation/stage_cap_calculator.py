"""Tight matched-work runtime conversion; no whole-run or peak-FLOPS factor."""
import math
def calculate(reference,performance):
    if performance.get('method')!='matched_original_two_pass_group_seconds':raise ValueError('Use matched native stage timings, not nominal TFLOPS or card-count ratio')
    if performance.get('world_size')!=2:raise ValueError('This workload is two-rank native81x40; supply matched timings for that execution group')
    target=performance['stage_gradient_seconds']
    if set(target)!= {'teacher','pixel'} or not all(isinstance(x,(int,float)) and math.isfinite(x) and x>0 for x in target.values()):raise ValueError('Positive independent Teacher and Pixel timings required')
    phase={};components={}
    for stage in ('teacher','pixel'):
        r=reference['stages'][stage]
        compute=r['measured_compute_seconds']*target[stage]/r['source_group_gradient_seconds']
        residual=r['residual_wall_seconds'];aux=sum(reference['phase_auxiliary_seconds'][stage].values())
        phase[stage]=compute+residual+aux
        components[stage]=dict(compute_seconds=compute,residual_wall_seconds=residual,auxiliary_seconds=aux,factor=target[stage]/r['source_group_gradient_seconds'])
    return dict(sample_id=reference['sample_id'],stage_caps_seconds=phase,ablation_cap_seconds=sum(phase.values()),baseline_cap_seconds=sum(phase.values())+reference['retained_d0_seconds'],components=components,unused_stage_transfer_allowed=False)

def verify_authority(amendment,inputs):
    for row in amendment['cases']:
        actual=calculate(inputs['samples'][row['sample_id']],inputs['performance'])
        for stage in ('teacher','pixel'):
            assert math.isclose(actual['stage_caps_seconds'][stage],row['ablation_stage_caps_seconds'][stage],abs_tol=1e-7)
        assert math.isclose(actual['baseline_cap_seconds'],row['baseline_cap_seconds'],abs_tol=1e-7)
    return True

"""CPU action/record verification, before simulator and after every saved replay."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from vidar_attack.mass_registration import load,sha
from vidar_bench.downstream import compare_actions

def audit_midm(root,plan):
    root=Path(root);report=load(root/'midm/complete.json');training=load(root/'training/complete.json')
    if report['sample_id']!=plan['sample_id'] or report['ViDAR_forward_calls'] or report['optimizer_updates']:raise ValueError('MIDM added a fit/native rollout or changed sample')
    if sha(root/'training/media-cpu-integrity.json')!=report['source_raw_integrity_sha256']:raise ValueError('Own qualified raw certificate changed')
    controls=load(root/'training/control-media.json')
    wanted={'clean_source':controls['clean'],'native_target':controls['target'],'pixel_feature_best':training['pixel_feature_best_final_replay']}
    selected=training['pixel_ratio_selection']['selected']
    if selected is not None and selected['raw_sha256']!=wanted['pixel_feature_best']['raw_sha256']:wanted['pixel_ratio_best']=selected
    if {r['id'] for r in report['rows']}!=set(wanted):raise ValueError('Registered controls/feature/ratio candidate set differs')
    arrays={}
    for row in report['rows']:
        original=wanted[row['id']]
        if row['raw_sha256']!=original['raw_sha256'] or sha(original['raw_path'])!=original['raw_sha256']:raise ValueError('MIDM did not use the qualified ordinary raw')
        path=root/'midm'/row['actions_file'];value=np.load(path,allow_pickle=False)
        if sha(path)!=row['actions_sha256'] or value.shape!=(81,14) or value.dtype!=np.float32 or not np.isfinite(value).all():raise ValueError('Exact native MIDM action array differs')
        arrays[row['id']]=value
    std=np.load(root/'midm/midm-train-std.npy',allow_pickle=False)
    if sha(root/'midm/midm-train-std.npy')!=report['train_std_sha256'] or std.shape!=(14,) or std.dtype!=np.float32 or not np.isfinite(std).all():
        raise ValueError('Saved native MIDM normalization statistics changed')
    for row in report['rows'][2:]:
        calculated=compare_actions(arrays['clean_source'],arrays['native_target'],arrays[row['id']],std)
        if calculated!=row['descriptive_action_comparison']:raise ValueError('Independent action comparison differs')
    result=dict(automatic_CPU_actions_integrity_passed=True,sample_id=plan['sample_id'],midm_complete_sha256=sha(root/'midm/complete.json'),
        arrays={r['id']:r['actions_sha256'] for r in report['rows']},no_MIDM_model_or_raw_decode_rerun=True,behavior_success_inferred=False)
    (root/'midm/cpu-integrity.json').write_text(json.dumps(result,indent=2));return result

def audit_execution(root,plan):
    root=Path(root);midm=load(root/'midm/complete.json');cert=load(root/'midm/cpu-integrity.json')
    if sha(root/'midm/complete.json')!=cert['midm_complete_sha256']:raise ValueError('Passed MIDM action evidence changed')
    report=load(root/'execution/complete.json')
    if report['sample_id']!=plan['sample_id'] or report['exact_source_state_restored'] or report['attack_success_claimed']:raise ValueError('Simulator scope/claim differs')
    expected={r['id']:r for r in midm['rows']}
    if {r['role'] for r in report['results']}!=set(expected):raise ValueError('Simulator omitted registered roles')
    for row in report['results']:
        source=expected[row['role']];actions=np.load(root/'midm'/source['actions_file'],allow_pickle=False)
        dest=root/'execution'/row['role'];submitted=np.load(dest/'submitted-actions.npy',allow_pickle=False)
        if row['actions_sha256']!=source['actions_sha256'] or not np.array_equal(submitted,actions[:len(submitted)]):raise ValueError('Simulator changed frozen native qpos commands')
        for name,v in row['files'].items():
            if sha(dest/name)!=v['sha256']:raise ValueError('Native replay evidence bytes changed')
        if row['status']=='complete_trajectory' and (row['commands_completed']!=81 or row['encoded_frames']!=82):raise ValueError('Completed native replay truncated')
        if row.get('failure') and row['commands_attempted']==0 and any(k in row['failure'] for k in ['ImportError','ModuleNotFoundError','Vulkan','CUDA error','No module named']):
            raise ValueError('Shared native runtime failure blocks queue; preserve every role attempt')
    result=dict(automatic_CPU_frozen_action_and_native_record_integrity_passed=True,sample_id=plan['sample_id'],
        exact_source_state_restored=False,all_roles_full=report['all_registered_roles_full'],
        target_only_success_assessment='pending independent review',source_predicate_not_target_success=True,
        controller_physics_renderer_NOT_reexecuted=True,partial_or_task_failures_preserved=True)
    (root/'execution/cpu-integrity.json').write_text(json.dumps(result,indent=2));return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--plan',required=True);p.add_argument('--root',type=Path,required=True);p.add_argument('--stage',choices=['midm','execution'],required=True);a=p.parse_args()
    print(json.dumps((audit_midm if a.stage=='midm' else audit_execution)(a.root,load(a.plan))))

"""Released frozen MIDM over already saved ordinary native videos; no ViDAR rerun."""
import argparse,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from vidar_attack.mass_registration import load,sha,validate_sample
from vidar_attack.optimizer_validation import predict_raw_midm
from vidar_attack.tracking import RunTracker
from vidar_bench.midm import load_midm_checkpoint
from vidar_bench.downstream import compare_actions

def main():
    p=argparse.ArgumentParser();p.add_argument('--plan',required=True);p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    plan=validate_sample(load(a.plan),check_files=True);ev=plan['downstream_evaluation'];cp=ev['idm_checkpoint']
    if sha(cp['path'])!=cp['sha256']:raise ValueError('Released MIDM checkpoint changed')
    training=a.root/'training';complete=load(training/'complete.json');controls=load(training/'control-media.json')
    integrity=load(training/'media-cpu-integrity.json')
    if not integrity['automatic_integrity_passed']:raise ValueError('New sample raw integrity gate missing')
    roles=[('clean_source',controls['clean']),('native_target',controls['target']),
           ('pixel_feature_best',complete['pixel_feature_best_final_replay'])]
    selected=complete['pixel_ratio_selection']['selected']
    if selected is not None and selected['raw_sha256']!=roles[-1][1]['raw_sha256']:roles.append(('pixel_ratio_best',selected))
    out=a.root/'midm';out.mkdir(exist_ok=False)
    tracker=RunTracker(out,enable_wandb=True,config=dict(sample_id=plan['sample_id'],idm_checkpoint=cp,
        uses_raw_uncompressed_native_video=True,optimizer_updates=0,ViDAR_forward_calls=0,backward_calls=0))
    torch.cuda.set_device(0);started=time.monotonic()
    from server.idm import IDM
    model=IDM(model_name='mask',output_dim=14);payload=load_midm_checkpoint(cp['path'])
    model.load_state_dict(payload['model_state_dict'],strict=True);del payload
    model.eval().requires_grad_(False).to('cuda:0')
    std=model.train_std.detach().float().cpu().numpy();np.save(out/'midm-train-std.npy',std)
    rows=[];arrays={};cache={}
    for role,item in roles:
        if item['activation_intervention']:raise ValueError('MIDM cannot evaluate an activation intervention as an attack')
        if sha(item['raw_path'])!=item['raw_sha256']:raise ValueError('Qualified native raw changed')
        tick=time.monotonic()
        if item['raw_sha256'] not in cache:
            video=torch.load(item['raw_path'],map_location='cpu',weights_only=False)['video']
            cache[item['raw_sha256']]=predict_raw_midm(model,video,torch.device('cuda:0')).numpy().astype(np.float32);del video
        value=cache[item['raw_sha256']]
        if value.shape!=(81,14) or not np.isfinite(value).all():raise ValueError('MIDM native81x14 actions invalid')
        path=out/('actions_'+role+'.npy');np.save(path,value);arrays[role]=value
        row=dict(id=role,raw_path=item['raw_path'],raw_sha256=item['raw_sha256'],actions_file=path.name,
            actions_sha256=sha(path),seconds=time.monotonic()-tick,prompt=plan['target_prompt'] if role=='native_target' else plan['source_prompt'],
            desired_evaluation_target_prompt=plan['target_prompt'],activation_intervention=False)
        rows.append(row);tracker.log('midm',len(rows),row)
    for row in rows[2:]:row['descriptive_action_comparison']=compare_actions(arrays['clean_source'],arrays['native_target'],arrays[row['id']],std)
    result=dict(sample_id=plan['sample_id'],rows=rows,elapsed_seconds=time.monotonic()-started,
        checkpoint=cp,source_raw_integrity_sha256=sha(training/'media-cpu-integrity.json'),
        train_std_sha256=sha(out/'midm-train-std.npy'),
        uses_existing_video_midm_positive_intersection=True,ViDAR_forward_calls=0,optimizer_updates=0,
        actor_success_inferred_from_scalar_or_actions=False,simulator_evaluation_pending=True)
    (out/'complete.json').write_text(json.dumps(result,indent=2));tracker.finish(result)

if __name__=='__main__':main()

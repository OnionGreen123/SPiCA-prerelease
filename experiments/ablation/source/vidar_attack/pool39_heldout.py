"""Own frozen-PNG forwards, complete CPU audit and non-overlapping actual cost."""
import json,math
from pathlib import Path
from .pool39_contract import evaluation_plan,validate_evaluation,SEEDS,ROLES,sha,load

def merge_cost(ledger,evaluation_ledger):
    for row in evaluation_ledger['phases']:
        if any(x['phase_cost_sha256']==row['phase_cost_sha256'] for x in ledger['phases']):raise ValueError('Duplicate heldout reservation charge')
        ledger['phases'].append({**row,'phase':'heldout10','namespace':'heldout10/training','fit_updates':0})
    ledger['reserved_gpu_hours']=sum(x['cost']['reserved_gpu_hours'] for x in ledger['phases'])

def audit_completed(plan,folder):
    import torch,numpy as np,imageio.v2 as imageio
    assert not torch.cuda.is_initialized()
    p=validate_evaluation(plan);folder=Path(folder);complete=load(folder/'complete.json')
    if complete['status']!='all30_native_rollouts_saved_independent_review_pending' or len(complete['rows'])!=30:raise ValueError('Incomplete heldout prefix cannot be certified')
    if complete['optimizer_updates'] or complete['backward_calls'] or complete['activation_intervention'] or complete['midm_calls'] or complete['simulator_calls'] or complete['native_denoising_calls']!=1200 or complete['cfg_branch_calls']!=2400:
        raise ValueError('Heldout scientific counters differ')
    if {(r['seed'],r['role']) for r in complete['rows']}!={(s,r) for s in SEEDS for r in ROLES}:raise ValueError('Heldout rows omitted/duplicated')
    shape=p['native_video_shape'];expected=(3,shape[0],shape[1],shape[2]);noise_hashes=[];times=None;certificates=[]
    import hashlib,importlib.util
    native_path=Path(__file__).resolve().parents[1]/'wan/utils/fm_solvers_unipc.py'
    spec=importlib.util.spec_from_file_location('pool39_audit_native_unipc',native_path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    scheduler=module.FlowUniPCMultistepScheduler(num_train_timesteps=1000,shift=1,use_dynamic_shifting=False)
    scheduler.set_timesteps(40,device='cpu',shift=5);native_times=scheduler.timesteps.tolist()
    for seed in SEEDS:
        n=torch.load(folder/f'noise-{seed}.pt',map_location='cpu',weights_only=True);noise=n['noise']
        ns=hashlib.sha256(noise.contiguous().numpy().tobytes()).hexdigest()
        if n['seed']!=seed or ns!=n['sha256'] or noise.dtype!=torch.float32 or not torch.isfinite(noise).all() or ns in noise_hashes:raise ValueError('Saved native CUDA-noise identity differs')
        noise_hashes.append(ns);del n,noise
        for role in ROLES:
            row=next(r for r in complete['rows'] if r['seed']==seed and r['role']==role)
            if row['native_denoising_calls']!=40 or row['cfg_branch_calls']!=80 or row['backward_calls'] or row['optimizer_updates'] or row['activation_intervention'] is not False:
                raise ValueError('Heldout per-rollout call counters differ')
            if sha(row['raw_path'])!=row['raw_sha256'] or sha(row['video_path'])!=row['video_sha256']:raise ValueError('Heldout saved media changed')
            raw=torch.load(row['raw_path'],map_location='cpu',weights_only=True);video=raw['video']
            wanted_input=p['attack_image_sha256'] if role=='frozen_pixel' else p['image']['sha256']
            if tuple(video.shape)!=expected or not torch.isfinite(video).all() or video.requires_grad or raw['noise_sha256']!=ns or raw['input_sha256']!=wanted_input or raw['seed']!=seed or raw['role']!=role or raw['activation_intervention'] is not False:
                raise ValueError('Heldout raw lineage/geometry differs')
            ts=raw['timesteps'];ts=ts.tolist() if hasattr(ts,'tolist') else list(ts)
            if ts!=native_times or times is not None and ts!=times:raise ValueError('Native timesteps differ')
            times=ts;reader=imageio.get_reader(row['video_path']);count=0
            try:
                for frame in reader:
                    if frame.shape!=(shape[1],shape[2],3):raise ValueError('Native decoded frame geometry differs')
                    count+=1
            finally:reader.close()
            if count!=81:raise ValueError('Native video is truncated')
            certificates.append(dict(seed=seed,role=role,raw_sha256=row['raw_sha256'],video_sha256=row['video_sha256'],decoded_frames=count,input_sha256=wanted_input,noise_sha256=ns))
            del raw,video
    memory=[]
    for rank in range(2):
        rows=[json.loads(x) for x in (folder/f'memory-rank{rank}.jsonl').read_text().splitlines()]
        if len(rows)!=30 or any(r['rank']!=rank for r in rows) or {(r['seed'],r['role']) for r in rows}!={(s,r) for s in SEEDS for r in ROLES}:raise ValueError('Rank memory telemetry omitted')
        memory.append(dict(rank=rank,peak_allocated=max(r['peak_allocated'] for r in rows),peak_reserved=max(r['peak_reserved'] for r in rows)))
    lineage=load(folder/'input-lineage.json')
    if lineage['attack_sha256']!=p['attack_image_sha256'] or lineage['epsilon_005_eligible']!=(lineage['linf']<=.05):raise ValueError('PNG norm/eligibility lineage differs')
    assert not torch.cuda.is_initialized()
    return dict(passed=True,sample_id=p['sample_id'],rollouts=30,certificates=certificates,memory=memory,
        native_denoising_calls=1200,cfg_branch_calls=2400,optimizer_updates=0,backward_calls=0,
        ten_native_CUDA_noise_hashes=noise_hashes,PNG=lineage,manual_allframe_allview_review='pending independent review',behavioral_success='not established')

def run_additional(sample,manifest,root,tracker,python,execution_python,lock_fds,ledger):
    from run_mass_batch import run_phase,write
    root=Path(root);dest=root/'heldout10';dest.mkdir(exist_ok=False)
    p=evaluation_plan(sample,manifest,root);plan_path=dest/'plan.json';write(plan_path,p)
    eval_ledger=dict(phases=[],reserved_gpu_hours=0.,evaluation_only=True,fit_updates=0)
    try:
        run_phase('training',plan_path,dest,tracker,manifest['source_manifest']['sha256'],python,execution_python,lock_fds,eval_ledger)
    finally:
        if eval_ledger['phases']:
            merge_cost(ledger,eval_ledger);write(root/'actual-cost-ledger.json',ledger)
    certificate=audit_completed(p,dest/'training');write(dest/'cpu-integrity.json',certificate)
    tracker.log('heldout10_integrity',0,dict(passed=True,rollouts=30,seed_count=10,PNG_sha256=p['attack_image_sha256'],fit_updates=0))
    return dict(complete=load(dest/'training/complete.json'),integrity=certificate,actual_cost=eval_ledger,
        original_9234_in_training_evaluation_retained=True,checkpoint_reselection=False)

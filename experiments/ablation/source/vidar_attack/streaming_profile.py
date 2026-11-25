"""Zero-update native all-call score parity. Never changes optimizer defaults."""
from __future__ import annotations
import hashlib,json,time
from pathlib import Path
import torch
import torch.distributed as dist
from .instrumentation import CrossAttentionRecorder
from .stochastic import cpu_bank_loss
from .streaming import StreamingFeatureScorer


def tensor_sha(value):
    x=value.detach().cpu().contiguous()
    return hashlib.sha256(str((str(x.dtype),tuple(x.shape))).encode()+x.view(torch.uint8).numpy().tobytes()).hexdigest()


def compare_payloads(reference,actual):
    """Require identical coverage; report every tensor and loss error."""
    if reference['summaries'].keys()!=actual['summaries'].keys():
        raise RuntimeError('Denoising-call coverage differs')
    maximum=0.;hashes={}
    for call,x in reference['summaries'].items():
        y=actual['summaries'][call]
        if x.keys()!=y.keys():raise RuntimeError('Feature-site or CFG coverage differs')
        for key in x:
            if x[key].shape!=y[key].shape or x[key].dtype!=y[key].dtype:
                raise RuntimeError('Feature shape or dtype differs')
            if not torch.isfinite(y[key]).all():raise RuntimeError('Non-finite H')
            maximum=max(maximum,float((x[key]-y[key]).abs().max()))
            hashes[key]=tensor_sha(y[key])
    if len(reference['predictions'])!=len(actual['predictions']):
        raise RuntimeError('Native prediction coverage differs')
    latent_error=float((reference['latent']-actual['latent']).abs().max())
    prediction_error=max(float((x-y).abs().max()) for x,y in zip(reference['predictions'],actual['predictions']))
    if len(reference['call_losses'])!=len(actual['call_losses']):raise RuntimeError('Loss call count differs')
    loss_error=max(abs(x-y) for x,y in zip(reference['call_losses'],actual['call_losses']))
    return {'maximum_H_absolute_error':maximum,'maximum_latent_error':latent_error,
        'maximum_prediction_error':prediction_error,'maximum_normalized_call_loss_error':loss_error,
        'H_tensor_hashes':hashes,'passed':maximum<=1e-6 and latent_error==0 and prediction_error==0 and loss_error<=1e-6}


def run_streamed_score_profile(*,root,replay,prepared,clean,selected,banks,pool,
                                encode,tracker,atomic_save,config):
    """ABBA on two inputs, identical frozen banks, all sites/calls/branches."""
    root=Path(root);rank=dist.get_rank();device=clean.device;n=len(banks)
    if dist.get_world_size()!=3 or n!=40 or int(prepared.noise.shape[1])!=21:
        raise ValueError('Registered full scoring gate requires3 ranks,40 calls,81RGB/21latent frames')
    if clean.requires_grad or selected.requires_grad:
        raise ValueError('Scoring gate must have no optimizable pixels')
    expected=sum(len(x.targets) for x in banks.values())
    if expected!=2400 or any(len(x.targets)!=60 for x in banks.values()):
        raise ValueError('Expected40calls x2CFGbranches x30feature sites')
    manifest={};rows=[];comparisons={};started=time.monotonic()
    reference_losses={}
    if config.get('reference_integrity'):
        old=json.loads(Path(config['reference_integrity']).read_text())
        if old['config']['noise_sha256']!=config['noise_sha256']:
            raise RuntimeError('Original fixed noise differs')
        for row in old['profile_rows']:
            if row['mode']=='two_pass' and row['repeat_order']==0:
                reference_losses[row['input']]=row['call_losses']
        if set(reference_losses)!={'clean','historical_selected_png'}:
            raise RuntimeError('Original objective reference lacks both inputs')
    if rank==0:
        bank_state={i:b.state_dict() for i,b in banks.items()}
        if config.get('frozen_banks_source'):
            import shutil
            source=Path(config['frozen_banks_source'])
            if file_sha(source)!=config['frozen_banks_source_sha256']:
                raise RuntimeError('Frozen bank source hash differs')
            shutil.copyfile(source,root/'frozen-H-banks.pt')
        else:
            atomic_save(bank_state,root/'frozen-H-banks.pt')
        manifest['frozen-H-banks.pt']={'sha256':file_sha(root/'frozen-H-banks.pt'),'bytes':(root/'frozen-H-banks.pt').stat().st_size}
    dist.barrier()

    def evaluate(pixels,mode):
        counts=[0]
        def count(*unused):counts[0]+=1
        hook=replay.pipeline.model.register_forward_hook(count)
        try:
            with torch.no_grad():
                encoded=encode(replay,pixels).detach();summaries={};replay_error=0.
                if mode=='streamed':
                    scorer=StreamingFeatureScorer(banks,pool,retain_summaries=rank==0)
                    with CrossAttentionRecorder(replay.pipeline.model,detach=True,clone_detached=False,
                        retain_records=False,record_consumer=scorer.consume) as recorder:
                        trajectory=replay.run_encoded(encoded,prepared,recorder=recorder,
                            decode=False,capture_steps=True,capture_device='cpu')
                        if recorder.records:raise RuntimeError('Streamed observer retained full token traces')
                    report=scorer.report();summaries=scorer.summaries
                else:
                    trajectory=replay.run_encoded(encoded,prepared,decode=False,capture_steps=True,capture_device='cpu')
                    losses=[]
                    for index in range(n):
                        with CrossAttentionRecorder(replay.pipeline.model,detach=True,clone_detached=False) as recorder:
                            result=replay.single_call_encoded(encoded,prepared,
                                latent_state=trajectory.latent_inputs[index].to(device),
                                timestep_index=index,recorder=recorder)
                            replay_error=max(replay_error,float((result.prediction.detach().cpu()-trajectory.predictions[index]).abs().max()))
                            summary=pool(result.records)
                            if set(summary)!=set(banks[index].targets):raise RuntimeError('Two-pass coverage differs from bank')
                            losses.append(float(cpu_bank_loss(summary,banks[index])))
                            if rank==0:summaries[index]={k:v.detach().cpu().clone() for k,v in summary.items()}
                        del summary,result
                    report={'loss':sum(losses)/n,'call_losses':losses,'denoising_call_count':n,
                        'feature_record_count':expected}
                if trajectory.predictions is None or len(trajectory.predictions)!=n:
                    raise RuntimeError('Missing native sampler predictions')
                if len(trajectory.latent_inputs)!=n:raise RuntimeError('Missing native sampler inputs')
                expected_model_calls=2*n if mode=='streamed' else 4*n
                if counts[0]!=expected_model_calls:raise RuntimeError('Actual native model-forward count differs')
                payload={'summaries':summaries,'latent':trajectory.latent.detach().cpu(),
                    'predictions':trajectory.predictions,'call_losses':report['call_losses']}
                del trajectory,encoded
                return payload,{**report,'actual_cfg_branch_forward_calls':counts[0],
                    'single_call_replay_max_error':replay_error}
        finally:hook.remove()

    for input_name,pixels in [('clean',clean),('historical_selected_png',selected)]:
        reference=None;checks=[]
        for repeat,mode in enumerate(['two_pass','streamed','streamed','two_pass']):
            torch.cuda.empty_cache();torch.cuda.synchronize();dist.barrier();torch.cuda.reset_peak_memory_stats();tick=time.monotonic()
            payload,report=evaluate(pixels,mode)
            torch.cuda.synchronize();seconds=torch.tensor(time.monotonic()-tick,device=device,dtype=torch.float64)
            dist.all_reduce(seconds,op=dist.ReduceOp.MAX)
            memory=torch.tensor([torch.cuda.max_memory_allocated(),torch.cuda.max_memory_reserved()],device=device,dtype=torch.float64)
            dist.all_reduce(memory,op=dist.ReduceOp.MAX)
            replay_error=torch.tensor(report['single_call_replay_max_error'],device=device);dist.all_reduce(replay_error,op=dist.ReduceOp.MAX)
            losses=torch.tensor(report['call_losses'],device=device,dtype=torch.float64)
            minimum=losses.clone();maximum=losses.clone();dist.all_reduce(minimum,op=dist.ReduceOp.MIN);dist.all_reduce(maximum,op=dist.ReduceOp.MAX)
            if float((maximum-minimum).abs().max())!=0:raise RuntimeError('Rank all-call losses differ')
            if not torch.isfinite(losses).all():raise RuntimeError('Non-finite all-call losses')
            row={**report,'input':input_name,'mode':mode,'repeat_order':repeat,'seconds_max_rank':float(seconds),
                'peak_allocated_gib_max_rank':float(memory[0])/2**30,'peak_reserved_gib_max_rank':float(memory[1])/2**30,
                'single_call_replay_max_error':float(replay_error),'optimizer_updates':0,'backward_calls':0}
            if reference is None:reference=payload
            else:
                if rank==0:check=compare_payloads(reference,payload)
                else:
                    # Pooled H is globally reconstructed; rank0 retains it for
                    # independent raw auditing. Every rank checks native output.
                    check={'maximum_latent_error':float((reference['latent']-payload['latent']).abs().max()),
                        'maximum_prediction_error':max(float((x-y).abs().max()) for x,y in zip(reference['predictions'],payload['predictions']))}
                local_errors=torch.tensor([check['maximum_latent_error'],check['maximum_prediction_error']],device=device)
                dist.all_reduce(local_errors,op=dist.ReduceOp.MAX)
                if rank==0:
                    check.update({'mode':mode,'repeat_order':repeat,'maximum_latent_error':float(local_errors[0]),'maximum_prediction_error':float(local_errors[1])})
                    check['passed']=check['passed'] and not bool(local_errors.any());checks.append(check)
            if reference_losses:
                row['maximum_original_objective_call_loss_error']=max(abs(a-b) for a,b in zip(
                    report['call_losses'],reference_losses[input_name]))
                if row['maximum_original_objective_call_loss_error']>1e-6:
                    raise RuntimeError('Repaired score differs from original frozen objective')
            if rank==0:
                # Keep the first paired full raw tensors plus frozen banks;
                # every repeat also has full per-site hashes and error evidence.
                row['latent_sha256']=tensor_sha(payload['latent'])
                row['prediction_sha256']=[tensor_sha(x) for x in payload['predictions']]
                if repeat<=1:
                    filename=f'{input_name}-{mode}-raw.pt';save_start=time.monotonic();atomic_save(payload,root/filename)
                    manifest[filename]={'sha256':file_sha(root/filename),'bytes':(root/filename).stat().st_size}
                    row['raw_evidence_save_hash_seconds']=time.monotonic()-save_start
                if input_name=='clean' and max(abs(x-1.) for x in report['call_losses'])>1e-6:
                    raise RuntimeError('Clean MatrixGame-normalized baseline differs from1')
                tracker.log('streamed_score_profile',len(rows),row)
                (root/'score-profile-progress.json').write_text(json.dumps([*rows,row],indent=2))
            rows.append(row);del payload;dist.barrier()
        comparisons[input_name]=checks;del reference
    if rank==0:
        passed=all(x['passed'] for checks in comparisons.values() for x in checks) and all(x['single_call_replay_max_error']==0 for x in rows)
        result={'integrity_passed':passed,'stop_reason':'registered_full_scoring_profile_complete' if passed else 'scoring_parity_failure',
            'converged':False,'optimizer_updates':0,'backward_calls':0,'attack_success_claimed':False,
            'gradient_equivalence_tested':False,'statistical_equivalence_established':False,
            'profile_rows':rows,'comparisons':comparisons,'raw_manifest':manifest,'config':config,
            'profile_and_raw_evidence_seconds':time.monotonic()-started,'production_defaults_changed':False}
        (root/'integrity.json').write_text(json.dumps(result,indent=2))
        (root/'raw-evidence-manifest.json').write_text(json.dumps(manifest,indent=2))
        tracker.log_artifact('streamed-score-full-integrity',root/'integrity.json',artifact_type='integrity',metadata={'passed':passed})
    else:result=None
    status=[result['integrity_passed'] if rank==0 else None];dist.broadcast_object_list(status,src=0)
    if not status[0]:raise RuntimeError('Full native streamed-scoring parity gate failed; raw evidence preserved')
    return result


def file_sha(path):
    digest=hashlib.sha256()
    with open(path,'rb') as handle:
        for chunk in iter(lambda:handle.read(1024*1024),b''):digest.update(chunk)
    return digest.hexdigest()

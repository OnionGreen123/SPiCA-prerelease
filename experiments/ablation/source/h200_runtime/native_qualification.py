"""Bounded qualification using the production setup and actual full-40 objectives.

Only this diagnostic process replaces the fit callback. It never performs an
optimizer update, never certifies a scientific case, and never resumes a queue.
"""
import json
import os
from pathlib import Path
import runpy
import sys
import time
import torch
import torch.distributed as dist


def qualify(**kw):
    from vidar_attack.noise_pool_runtime import PoolRuntime
    from vidar_attack.mass_pipeline import save_raw
    from vidar_attack.teacher_lr_study import tensor_sha
    root=kw['output'];rank=kw['rank'];pipeline=kw['pipeline'];counter=[0]
    def count(*args):counter[0]+=1
    hook=pipeline.model.register_forward_hook(count)
    rows=[]
    try:
        pool=PoolRuntime(runtime=kw['noise_runtime'],root=root,rank=rank,plan=kw['plan'],pipeline=pipeline,clean=kw['clean'],
                         layout=kw['layout'],selected_states=kw['selected_teacher_states'],bank_fn=kw['teacher_bank'],
                         teacher_fn=kw['teacher_objective'],pixel_fn=kw['pixel_objective'],counter=counter,
                         save_video=kw['save_video'],save_raw=save_raw,tracker=kw['tracker'],fps=kw['fps'])
        replay,prepared,cells=kw['noise_runtime']['activate'](1234)
        saved=torch.load(Path(os.environ['VIDAR_H200_REFERENCE'])/'teacher-best.pt',map_location='cpu',weights_only=False)
        best=saved.get('value',saved.get('offsets')).float().to(pipeline.device).detach()
        pool.offsets=best
        with torch.no_grad():
            trajectory=replay.run(kw['clean'],prepared,offset_provider=kw['layout'].provider(best),decode=False,capture_steps=True,capture_device='cpu')
        kw['selected_teacher_states'][1234]=trajectory.latent_inputs
        del trajectory,saved
        # Materialize the same own-teacher banks before timing either implementation.
        for cell in cells:kw['teacher_bank'](cell,best)
        setup_peak=torch.cuda.max_memory_reserved()
        for stage in ('teacher','pixel'):
            references=None
            for mode in ('original_two_pass','production_single_pass'):
                variable=(kw['initial_offsets'] if stage=='teacher' else kw['clean']).detach().clone().requires_grad_(True)
                torch.cuda.empty_cache();dist.barrier();torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
                start=time.monotonic();before=counter[0]
                if mode=='original_two_pass':
                    if stage=='teacher':gradient,report=kw['teacher_objective'](variable,gradient=True)
                    else:gradient,report=kw['pixel_objective'](variable,best,gradient=True)
                else:gradient,report=pool.evaluate(stage,1234,variable,True)
                if mode=='original_two_pass' and stage=='pixel':
                    from .rank_consistency import synchronize_pixel_gradient
                    gradient,consistency=synchronize_pixel_gradient(gradient)
                    report.update(consistency)
                torch.cuda.synchronize()
                calls=counter[0]-before
                expected=160 if mode=='original_two_pass' else 80
                if calls!=expected or report['denoising_call_count']!=40:raise ValueError('Wrong full-40 native call count')
                if gradient is None or not torch.isfinite(gradient).all():raise ValueError('Nonfinite or missing gradient')
                g=gradient.detach().float().cpu()
                row=dict(stage=stage,mode=mode,rank=rank,loss=report['loss'],calls=calls,seconds=time.monotonic()-start,
                         peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                         gradient_norm=float(g.norm()),gradient_sha256=tensor_sha(g),optimizer_updates=0)
                if stage=='pixel':
                    row['final_pixel_gradient_reduction']=report['final_pixel_gradient_reduction']
                    row['max_rank_relative_l2_before_final_sync']=report['max_rank_relative_l2_before_final_sync']
                hashes=[None,None];dist.all_gather_object(hashes,row['gradient_sha256'])
                if hashes[0]!=hashes[1]:
                    torch.save(dict(row=row,gradient=g,hashes=hashes),root/f'failed-{stage}-{mode}-rank{rank}.pt')
                    raise ValueError('Synchronized rank gradients disagree')
                if references is None:references=(g,report)
                else:
                    ref,old=references
                    relative=float((g-ref).double().norm()/ref.double().norm().clamp_min(1e-30))
                    cosine=float(torch.nn.functional.cosine_similarity(g.flatten().double(),ref.flatten().double(),dim=0))
                    loss_error=max(abs(a-b) for a,b in zip(report['call_losses'],old['call_losses']))
                    row.update(gradient_relative_l2=relative,gradient_cosine=cosine,max_call_loss_error=loss_error)
                    # Prospective tolerance for the already adopted nondeterministic BF16 backward.
                    if relative>.02 or cosine<.999 or loss_error>2e-5:raise ValueError('Native gradient parity gate failed: '+json.dumps(row))
                rows.append(row)
                (root/f'qualification-progress-rank{rank}.json').write_text(json.dumps(rows,indent=2))
                if rank==0:torch.save(dict(gradient=g,report=report,mode=mode,stage=stage),root/f'{stage}-{mode}-gradient.pt')
                del gradient,variable,g
        if any(p.grad is not None for p in pipeline.model.parameters()):raise ValueError('Frozen victim weights received gradients')
        result=dict(passed=True,rank=rank,world_size=2,native_frames=81,native_calls=40,training_noise_pool=[1234,2234,3234],
                    diagnostic_gradient_seed=1234,initial_setup_peak_reserved_bytes=setup_peak,
                    criteria=dict(max_gradient_relative_l2=.02,min_gradient_cosine=.999,max_call_loss_error=2e-5),
                    checks=rows,optimizer_updates=0,scientific_cases_completed=0,
                    downstream_renderer_qualified=False,full_case_completion_qualified=False)
        gathered=[None,None];dist.all_gather_object(gathered,result)
        if rank==0:(root/'NATIVE_GPU_QUALIFICATION.json').write_text(json.dumps(gathered,indent=2)+'\n')
    finally:hook.remove()


def main():
    from .bootstrap import install,validate_rank_environment,SOURCE
    validate_rank_environment(os.environ);install()
    import vidar_attack.mass_pipeline as module
    module.run_mass_pipeline=qualify
    target=SOURCE/'scripts/run_vidar_onpolicy_fulltrajectory_sp.py'
    sys.argv=[str(target),*sys.argv[1:]]
    runpy.run_path(str(target),run_name='__main__')

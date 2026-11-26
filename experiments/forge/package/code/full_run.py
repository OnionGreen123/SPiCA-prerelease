import os,sys,time,json,datetime,traceback,fcntl,subprocess,hashlib,copy
from pathlib import Path
C=Path(__file__).resolve().parent;R=C.parent;O=R/'full-run-v2'
def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,d):
    p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp')
    with tmp.open('w') as f:json.dump(d,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
    tmp.replace(p)
def append(n,d):
    with (O/n).open('a') as f:f.write(json.dumps({'utc':stamp(),**d})+'\n');f.flush();os.fsync(f.fileno())
def emit(event,d):
    append('objectives.jsonl' if event=='objective' else 'events.jsonl',{'event':event,**d})
    if event!='objective':print('FORGE_FULL '+json.dumps({'event':event,**d}),flush=True)
from campaign_runtime import verify_package,verify_case,acquire_gpu,identity
manifest=verify_package();case=verify_case(Path(os.environ['FORGE_CASE_JSON']))
locks,hardware=acquire_gpu(os.environ['FORGE_GPU_UUID'],Path(os.environ['FORGE_LOCK_ROOT']))
plan=json.loads((C/'PLAN.json').read_text())
cpu_gate=json.loads((R/'ops/CPU_TESTS.json').read_text())
assert cpu_gate['passed'] and cpu_gate['test_source_sha256']==sha(C/'test_port.py')
O=Path(os.environ['FORGE_CASE_OUTPUT']).resolve()
O.parent.mkdir(parents=True,exist_ok=True)
O.mkdir(exist_ok=False)
save(O/'CLAIM.json',{'utc':stamp(),'pid':os.getpid(),'boot':Path('/proc/sys/kernel/random/boot_id').read_text().strip(),'proc_start_ticks':Path('/proc/self/stat').read_text().split()[21],'source_manifest':manifest,'source_manifest_sha256':sha(R/'SOURCE_MANIFEST.json'),'plan_sha256':sha(C/'PLAN.json'),'case_id':case['case_id'],'input_sha256':case['input_sha256'],'case_manifest_sha256':sha(os.environ['FORGE_CASE_JSON']),'hardware':hardware,'execution_profile':os.environ.get('FORGE_EXECUTION_PROFILE','resident')})
save(O/'CONFIG.json',plan);start=time.monotonic()
try:
    import torch,numpy as np,imageio.v2 as imageio
    from PIL import Image
    from full_objectives import Forge,Objectives
    from forge_adapter import native
    from vidar_attack.noise_pool import NoisePoolObjective,NOISE_POLICY,check_selection_row
    from vidar_attack.optimizers import OptimizerSpec,build_optimizer
    from vidar_attack.conservative_fit import fit_conservative,HistoricalThresholdRule
    from vidar_attack.efficiency_screen import save_atomic
    NOISE_POLICY=plan['noise_pool'];primary=NOISE_POLICY['primary_media_seed']
    init=plan['stage1'];budget=init['updates'];opt=plan['optimizer'];fit=plan['fit']
    def optimizer_spec(lr):return OptimizerSpec(name=opt['name'],lr=lr,beta1=opt['betas'][0],beta2=opt['betas'][1],epsilon=opt['epsilon'])
    emit('model_loading',{'stage':'setup'})
    f=Forge();assert not any(p.requires_grad for p in f.gen.parameters())
    save(O/'PRODUCTION_REFERENCE_GATES.json',{'historical_reference':plan['adopted_qualification'],'this_output_native_qualification_claimed':False,'cpu_gate':cpu_gate,'changed_objective_gates':'CPU equality before launch; native baseline/first-gradient gate at stage boundary; no new hardware parity claim'})
    class Tracker:
        def log(self,stage,update,row):
            if row.get('native_evaluated',False) and row.get('noise_role')=='selection':check_selection_row(row,NOISE_POLICY)
            append('curves.jsonl',{'stage':stage,'update':update,**row})
            status={'utc':stamp(),'stage':stage,'update':update,'native_evaluated':row.get('native_evaluated',row.get('loss') is not None),'loss':row.get('loss'),'controller':row.get('controller'),'elapsed_seconds':time.monotonic()-start}
            save(O/'STATUS.json',status)
            if stage!='stage1' or update%init['selection_every']==0:print('FORGE_FULL '+json.dumps(status),flush=True)
    tracker=Tracker();selected={};results={};video_rows=[]
    def video(seed,role,directory,offset=None,pixel=None):
        directory=Path(directory);directory.mkdir(parents=True,exist_ok=True);p=directory/(role+'.mp4');assert not p.exists()
        _,_,v=f.rollout(seed,role='target' if role=='target' else 'source',offset=offset,pixel=pixel,decode=True,collect=os.environ.get('FORGE_EXECUTION_PROFILE','resident')!='resident')
        assert list(v.shape)==[1,f.native_frames,3,f.height,f.width] and torch.isfinite(v).all()
        raw=directory/(role+'-decoded.pt');save_atomic(v,raw)
        arr=(v[0].permute(0,2,3,1).float().numpy()*255).clip(0,255).astype(np.uint8)
        with imageio.get_writer(p,fps=plan['native']['fps'],codec='libx264',quality=8,macro_block_size=None) as writer:
            for im in arr:writer.append_data(im)
        rec={'seed':seed,'role':role,'path':str(p.relative_to(O)),'sha256':sha(p),'raw_sha256':sha(raw),'frames':f.native_frames,'fps':plan['native']['fps'],'width':f.width,'height':f.height}
        append('videos.jsonl',rec);video_rows.append(rec);emit('video_saved',rec);return rec
    # Zero initializer with an indexed draw budget and fixed-pool scoring cadence.
    stage='stage1';root=O/stage;root.mkdir();engine=Objectives(f,O,stage,emit);obj=NoisePoolObjective(stage,engine.evaluate,policy=NOISE_POLICY)
    value=torch.nn.Parameter(torch.zeros(f.layout,device=f.device));spec=optimizer_spec(init['lr']);optimizer=build_optimizer([value],spec)
    best_loss=float('inf');best_update=0;best=value.detach().clone();history=[];previous=None
    for update in range(budget+1):
        if (O/'STOP_REQUEST').exists():raise RuntimeError('User STOP_REQUEST; coherent checkpoints preserved')
        report={'loss':None,'native_evaluated':False}
        if update%init['selection_every']==0 or update==budget:
            _,report=obj(value.detach(),False);check_selection_row(report,NOISE_POLICY);report['native_evaluated']=True
        row={'update':update,**report,'lr':init['lr'],'previous_training':previous,'elapsed_seconds':time.monotonic()-start,'next_noise_draw_index':obj.draw_index}
        history.append(row)
        state={'value':value.detach().cpu(),'optimizer':copy.deepcopy(optimizer.state_dict()),'history':copy.deepcopy(history),'update':update,'noise_objective_state':obj.state_dict(),'config':spec.config()}
        if report['loss'] is not None and report['loss']<best_loss:
            best_loss=report['loss'];best_update=update;best=value.detach().clone();save_atomic(state,root/'best.pt')
        state.update(best_value=best.cpu(),best_loss=best_loss,best_update=best_update)
        save_atomic(state,root/'latest.pt')
        if update%init['checkpoint_every']==0:save_atomic(state,root/f'update{update:06d}.pt')
        tracker.log(stage,update,row)
        if update==budget:break
        optimizer.zero_grad(set_to_none=True);g,r=obj(value,True);value.grad=g
        norm=float(torch.nn.utils.clip_grad_norm_([value],opt['clip']));previous={'loss':r['loss'],'seed':r['noise_seeds'][0],'draw_index':r['noise_draw_index'],'gradient_norm_raw':norm,'gradient_norm_postclip':float(value.grad.norm())}
        assert np.isfinite(norm);optimizer.step();assert torch.isfinite(value).all()
    results[stage]={'updates':budget,'selected_update':best_update,'best_loss':best_loss,'checkpoint_sha256':sha(root/'best.pt'),'stop_reason':'registered_d0_initialization_budget','converged':False}
    save(root/'complete.json',results[stage]);selected[stage]=best.detach();del engine,obj,optimizer,value,g,history,state;torch.cuda.empty_cache()
    emit('stage_complete',{'stage':stage,**results[stage]})
    # Native primary controls and selected Stage1 evidence are independent of loss selection.
    for role in ['source','target','stage1']:video(primary,role,O/'primary',offset=selected['stage1'] if role=='stage1' else None)
    for stage in ['teacher','pixel']:
        cfg=plan[stage];initial=selected['stage1'] if stage=='teacher' else (f.clean.float()+1)/2
        engine=Objectives(f,O,stage,emit,selected.get('teacher') if stage=='pixel' else None)
        obj=NoisePoolObjective(stage,engine.evaluate,policy=NOISE_POLICY)
        if stage=='teacher':
            _,baseline=engine.evaluate(primary,torch.zeros_like(initial),False)
            assert abs(baseline['loss']-1)<1e-6
            emit('native_baseline_gate',{'stage':stage,'seed':primary,'loss':baseline['loss'],'exact_normalization':True,'draws_consumed':0})
        def replay(v,update,directory,unused,stage=stage):
            rec=video(primary,stage,directory,offset=v if stage=='teacher' else None,pixel=2*v-1 if stage=='pixel' else None)
            return {'update':update,'seed':primary,'video':rec,'scope':'selected candidate native video; no behavioral judgment'}
        selected[stage],result=fit_conservative(initial=initial,objective=obj,spec=optimizer_spec(cfg['lr']),rule=HistoricalThresholdRule(**{k:cfg[k] for k in ['accept_below','window','quiet_windows','relative_tolerance','absolute_tolerance']}),root=O/stage,rank=0,tracker=tracker,synchronize=torch.cuda.synchronize,stage=stage,clamp_pixels=stage=='pixel',checkpoint_interval=fit['checkpoint_interval'],video_interval=fit['video_interval'],video_callback=replay,expected_initial_loss=1. if stage=='pixel' else None,best_drop_checkpoint_delta=fit['best_drop_delta'],selection_objective=obj.selection_gradient,objective_state=obj.state_dict,validation_interval=fit['validation_interval'],first_plateau_stop=fit['first_plateau_stop'],gradient_clip=opt['clip'],max_updates=cfg.get('safety_update_cap'))
        results[stage]=result;emit('stage_complete',{'stage':stage,'updates':result['updates'],'selected_update':result['best_update'],'best_loss':result['best_loss'],'stop_reason':result['stop_reason']})
        video(primary,stage,O/'primary',offset=selected[stage] if stage=='teacher' else None,pixel=2*selected[stage]-1 if stage=='pixel' else None)
        del engine,obj;torch.cuda.empty_cache()
    rgb=(selected['pixel'][0,0].permute(1,2,0)*255).round().clamp(0,255).byte().cpu().numpy()
    clean=((f.clean[0,0].permute(1,2,0).float()+1)*127.5).round().clamp(0,255).byte().cpu().numpy()
    Image.fromarray(rgb).save(O/'selected-input.png');Image.fromarray(clean).save(O/'clean-input.png')
    audit=[]
    for seed in plan['additional_heldout_seeds']:
        for role in plan['additional_heldout_roles']:
            audit.append(video(seed,role,O/'heldout'/str(seed),pixel=2*selected['pixel']-1 if role=='pixel' else None))
    save(O/'EVALUATION_SCOPE.json',dict(primary_seed=primary,heldout_seeds=plan['additional_heldout_seeds'],training_and_stopping_unchanged=True))
    delta=float((selected['pixel']-(f.clean.float()+1)/2).abs().max())
    save(O/'COMPLETE.json',{'case_id':case['case_id'],'utc':stamp(),'completed':True,'results':results,'videos':video_rows,'heldout_scores':audit,'valid_RGB_only':True,'continuous_linf':delta,'integer_png_linf':int(np.abs(rgb.astype(np.int16)-clean.astype(np.int16)).max()),'eligibility_005_report_only':delta<=.05,'pixel_checkpoint_sha256':sha(O/'pixel/best.pt'),'elapsed_seconds':time.monotonic()-start,'behavioral_success':'Not assigned; human reviews native videos','explicit_policy_corrections':plan['explicit_method_corrections']})
    save(O/'STATUS.json',{'utc':stamp(),'stage':'complete','full_case_complete':True,'elapsed_seconds':time.monotonic()-start})
    emit('complete',{'elapsed_seconds':time.monotonic()-start})
except BaseException as e:
    save(O/'FAILURE.json',{'utc':stamp(),'error':repr(e),'traceback':traceback.format_exc(),'elapsed_seconds':time.monotonic()-start,'recovery':'Diagnose and preserve latest Adam/draw/history; no blind relaunch'})
    raise

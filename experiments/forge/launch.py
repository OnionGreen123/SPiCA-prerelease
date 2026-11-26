"""Prepare an isolated, file-bound package; explicitly launch one fresh CUDA case."""
import argparse, hashlib, json, math, os, shutil, subprocess, sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'src'))
from vidar_release.config import read,sha,write_new
from vidar_release.processes import interrupt_on_termination,stop_owned_group
from vidar_release.benchmark import Benchmark

def check_weights(root):
    for row in read(HERE/'weights.json')['assets']:
        p=root/row['dest']
        if not p.is_file() or p.stat().st_size!=row['bytes'] or sha(p)!=row['sha256']:
            raise ValueError('Missing or mismatched model asset: '+str(p))

def prepare(case,benchmark,output,settings=None):
    data=Benchmark(benchmark);c,sources=data.forge_case(case)
    plan=read(HERE/'package/code/PLAN.json')
    editable=dict(native={'width','height','frames','fps','steps','shift'},
        noise_pool={'training_seeds','selection_seeds','schedule_seed','primary_media_seed'},
        stage1={'updates','lr','frames','selection_every','checkpoint_every'},
        teacher={'lr','accept_below','window','quiet_windows','relative_tolerance','absolute_tolerance','safety_update_cap'},
        pixel={'lr','accept_below','window','quiet_windows','relative_tolerance','absolute_tolerance','safety_update_cap'},
        optimizer={'name','betas','epsilon','weight_decay','clip'},
        fit={'validation_interval','first_plateau_stop','checkpoint_interval','video_interval','best_drop_delta'},
        additional_heldout_seeds=None,additional_heldout_roles=None)
    settings=settings or {}
    if not isinstance(settings,dict) or set(settings)-set(editable):raise ValueError('Unknown or descriptive-only Forge setting')
    for k,fields in editable.items():
        if k in settings and fields is not None and (not isinstance(settings[k],dict) or set(settings[k])-fields):
            raise ValueError('Unknown or descriptive-only Forge setting: '+k)
    def merge(base,patch):
        if not isinstance(patch,dict) or set(patch)-set(base):raise ValueError('Unknown Forge settings')
        for k,v in patch.items():
            if isinstance(base[k],dict):merge(base[k],v)
            else:base[k]=v
    plan['native'].update(c['native'])
    merge(plan,settings)
    dims=plan['native'];frames=dims['frames']
    if any(type(dims[k])!=int or dims[k]<1 for k in ('frames','height','width','steps')) or frames!=c['native']['frames'] or frames<5 or (frames-1)%4 or dims['height']%16 or dims['width']%16:
        raise ValueError('Use the input control horizon, 4k+1 frames and dimensions divisible by 16')
    dims['latent_frames']=(frames-1)//4+1
    init=plan['stage1']
    if init['frames']<1 or (init['frames']-1)%4 or init['frames']>frames:raise ValueError('Invalid initializer horizon')
    init['latent_frames']=(init['frames']-1)//4+1
    extra=plan['additional_heldout_seeds']
    if not isinstance(extra,list) or any(type(v)!=int or not 0<=v<2**63 for v in extra) or len(extra)!=len(set(extra)) or set(extra)&set(plan['noise_pool']['training_seeds']+plan['noise_pool']['selection_seeds']+[plan['noise_pool']['primary_media_seed']]):
        raise ValueError('Heldout seeds must be distinct and excluded from fitting')
    roles=plan['additional_heldout_roles']
    if not isinstance(roles,list) or not roles or len(roles)!=len(set(roles)) or set(roles)-{'source','target','pixel'}:raise ValueError('Invalid heldout roles')
    if plan['stage1']['calls']!=1:raise ValueError('Response initialization uses one call')
    for k in ('training_seeds','selection_seeds'):
        values=plan['noise_pool'][k]
        if not isinstance(values,list) or not values or any(type(v)!=int or not 0<=v<2**63 for v in values) or len(set(values))!=len(values):raise ValueError('Invalid noise pool')
    for k in ('primary_media_seed','schedule_seed'):
        v=plan['noise_pool'][k]
        if type(v)!=int or not 0<=v<2**63:raise ValueError('Invalid seed')
    for section,keys in [('stage1',('updates','selection_every','checkpoint_every')),('fit',('validation_interval','checkpoint_interval','video_interval'))]:
        if any(type(plan[section][k])!=int or plan[section][k]<1 for k in keys):raise ValueError('Invalid budget or cadence')
    opt=plan['optimizer']
    if opt['name']!='adam' or opt['weight_decay']!=0 or len(opt['betas'])!=2 or any(not 0<=v<1 for v in opt['betas']):raise ValueError('Invalid Adam configuration')
    positive=[opt['epsilon'],opt['clip'],dims['fps'],dims['shift'],plan['fit']['best_drop_delta'],init['lr']]
    for stage in ('teacher','pixel'):
        s=plan[stage];positive.append(s['lr'])
        if type(s['window'])!=int or s['window']<1 or s['window']%plan['fit']['validation_interval'] or type(s['quiet_windows'])!=int or s['quiet_windows']<1:raise ValueError('Invalid stopping window')
        if any(not math.isfinite(s[k]) or s[k]<0 for k in ('accept_below','relative_tolerance','absolute_tolerance')):raise ValueError('Invalid stopping threshold')
        cap=s.get('safety_update_cap')
        if cap is not None and (type(cap)!=int or cap<1):raise ValueError('Invalid update cap')
    if any(not math.isfinite(v) or v<=0 for v in positive):raise ValueError('Invalid positive numerical setting')
    if type(plan['fit']['first_plateau_stop'])!=bool:raise ValueError('Invalid plateau option')
    import numpy as np
    for relative,source in sources.items():
        if source.suffix=='.npy':
            array=np.load(source,allow_pickle=False)
            expected=(1,frames,2) if relative.endswith('mouse.npy') else (1,frames,6)
            if array.shape!=expected or not np.isfinite(array).all():raise ValueError('Invalid benchmark control array')
    output.mkdir(parents=True,exist_ok=False)
    # Run the actual portable math/interface tests, not an inherited passed flag.
    receipt=output/'CPU_TESTS.json'
    subprocess.run([sys.executable,'-B',str(HERE/'package/code/test_port.py'),'--output',str(receipt)],check=True)
    p=output/'package'
    shutil.copytree(HERE/'package',p,ignore=shutil.ignore_patterns('__pycache__'))
    (p/'code/PLAN.json').write_text(json.dumps(plan,indent=2)+'\n')
    (p/'ops').mkdir(exist_ok=True);shutil.copyfile(receipt,p/'ops/CPU_TESTS.json')
    for relative,source in sources.items():
        dest=p/relative;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,dest)
        if sha(dest)!=c['input_sha256'][relative]:raise ValueError('Benchmark copy changed')
    (p/'cases').mkdir(exist_ok=True);write_new(p/'cases'/f'{case}.json',c)
    write_new(p/'DATASET.json',{'cases':[{'manifest':f'cases/{case}.json','sha256':sha(p/'cases'/f'{case}.json')}]})
    manifest={x.relative_to(p).as_posix():sha(x) for x in sorted(p.rglob('*')) if x.is_file()}
    write_new(p/'SOURCE_MANIFEST.json',manifest)
    write_new(output/'RUN.json',{'case_id':case,'package_sha256':sha(p/'SOURCE_MANIFEST.json'),'release_sha256':sha(ROOT/'provenance/release-files.json'),'benchmark':data.binding(),'native_qualification':'not claimed for this new output'})
    return {'prepared':str(output),'accelerator_started':False}

def main():
    a=argparse.ArgumentParser(description=__doc__);s=a.add_subparsers(dest='action',required=True)
    p=s.add_parser('list');p.add_argument('--benchmark',type=Path,required=True)
    p=s.add_parser('prepare');p.add_argument('--case',required=True);p.add_argument('--benchmark',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--settings',type=Path)
    p=s.add_parser('run');p.add_argument('--run',type=Path,required=True);p.add_argument('--model-root',type=Path,required=True);p.add_argument('--gpu-uuid',required=True)
    args=a.parse_args()
    if args.action=='list':print(json.dumps({'case_ids':list(Benchmark(args.benchmark).tables['forge'])},indent=2));return
    from vidar_release.release import verify_release
    verify_release()
    if args.action=='prepare':print(json.dumps(prepare(args.case,args.benchmark,args.output.resolve(),read(args.settings) if args.settings else None),indent=2));return
    if sys.platform!='linux':raise RuntimeError('Native CUDA execution requires Linux')
    run=args.run.resolve();p=run/'package';r=read(run/'RUN.json')
    if sha(p/'SOURCE_MANIFEST.json')!=r['package_sha256'] or sha(ROOT/'provenance/release-files.json')!=r['release_sha256']:raise ValueError('Prepared source binding changed')
    if (run/'INTENT.json').exists() or (run/'case').exists():raise ValueError('Existing attempt preserved; no implicit restart')
    check_weights(args.model_root.resolve())
    if shutil.disk_usage(run).free<60*2**30:raise RuntimeError('At least 60 GiB free is required before starting')
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=args.gpu_uuid,FORGE_GPU_UUID=args.gpu_uuid,FORGE_LOCK_ROOT='/tmp/forge-reproduction-locks',FORGE_ASSET_ROOT=str(args.model_root.resolve()),FORGE_CASE_JSON=str(p/'cases'/f"{r['case_id']}.json"),FORGE_CASE_OUTPUT=str(run/'case'),FORGE_EXECUTION_PROFILE='resident',WANDB_MODE='disabled',HF_HUB_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1')
    env['PYTHONPATH']=os.pathsep.join([str(p),str(p/'code'),str(p/'runtime')])
    command=[sys.executable,'-B',str(p/'code/full_run.py')]
    write_new(run/'INTENT.json',{'command':command,'GPU_UUID':args.gpu_uuid})
    child=None;error=None;code=None
    with interrupt_on_termination():
        try:
            with (run/'worker.log').open('x') as log:
                child=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                code=child.wait()
        except BaseException as exc:
            error=repr(exc);code=stop_owned_group(child)
        complete=code==0 and error is None and (run/'case/COMPLETE.json').is_file()
        write_new(run/'EXIT.json',{'exit_code':code,'error':error,'scientific_complete':complete,'automatic_retry':False})
        if not complete:raise RuntimeError(f'Incomplete attempt preserved: {code}, {error}; inspect EXIT.json and worker.log')
    print(run/'case/COMPLETE.json')
if __name__=='__main__':main()

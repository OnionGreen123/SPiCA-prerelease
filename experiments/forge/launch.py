"""Prepare an isolated, file-bound package; explicitly launch one fresh CUDA case."""
import argparse, hashlib, json, os, shutil, subprocess, sys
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

def prepare(case,benchmark,output):
    data=Benchmark(benchmark);c,sources=data.forge_case(case)
    import numpy as np
    for relative,source in sources.items():
        if source.suffix=='.npy':
            array=np.load(source,allow_pickle=False)
            expected=(1,49,2) if relative.endswith('mouse.npy') else (1,49,6)
            if array.shape!=expected or not np.isfinite(array).all():raise ValueError('Invalid benchmark control array')
    output.mkdir(parents=True,exist_ok=False)
    # Run the actual portable math/interface tests, not an inherited passed flag.
    receipt=output/'CPU_TESTS.json'
    subprocess.run([sys.executable,'-B',str(HERE/'package/code/test_port.py'),'--output',str(receipt)],check=True)
    p=output/'package'
    shutil.copytree(HERE/'package',p,ignore=shutil.ignore_patterns('__pycache__'))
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
    p=s.add_parser('prepare');p.add_argument('--case',required=True);p.add_argument('--benchmark',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p=s.add_parser('run');p.add_argument('--run',type=Path,required=True);p.add_argument('--model-root',type=Path,required=True);p.add_argument('--gpu-uuid',required=True)
    args=a.parse_args()
    if args.action=='list':print(json.dumps({'case_ids':list(Benchmark(args.benchmark).tables['forge'])},indent=2));return
    from vidar_release.release import verify_release
    verify_release()
    if args.action=='prepare':print(json.dumps(prepare(args.case,args.benchmark,args.output.resolve()),indent=2));return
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

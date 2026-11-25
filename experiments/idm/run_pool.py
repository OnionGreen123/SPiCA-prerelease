"""Finite, atomic global IDM queue. One process per qualified physical GPU."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace',type=Path,required=True)
    parser.add_argument('--gpu',required=True,help='Physical GPU UUID; no preemption')
    parser.add_argument('--qualify-case',choices=[f'{i:02}' for i in range(1,40)])
    parser.add_argument('--timeout-seconds',type=int,default=21600)
    args=parser.parse_args()
    if sys.platform!='linux': raise RuntimeError('Native execution requires Linux')
    os.environ['SPICA_WORKSPACE']=str(args.workspace.resolve())
    from idm_common import (HERE,ROOT,read,sha,atomic,utc,identity,validate,verify_asset_bytes,
                            bounded,evaluation_complete,verify_complete)
    from campaign import gpu_lock,source_closed
    from pool_state import candidates,claim_case
    plan,queue=validate()
    lock=gpu_lock(args.gpu)
    try:
        occupied=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True,timeout=20)
        if any(line.split(',')[0].strip()==args.gpu for line in occupied.splitlines()):
            raise RuntimeError('GPU occupied; no preemption')
        verify_asset_bytes(plan)
        preflight_env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',WANDB_MODE='disabled')
        subprocess.run([sys.executable,str(HERE.parent/'vph/preflight.py'),'--workspace',str(ROOT)],
                       env=preflight_env,check=True,timeout=600)
        subprocess.run([plan['sim_python'],str(HERE/'preflight_sim.py'),'--workspace',str(ROOT)],
                       env=preflight_env,check=True,timeout=180)
        pool=ROOT/'idm-pool';claims=pool/'claims';claims.mkdir(parents=True,exist_ok=True)
        owner=dict(**identity(),gpu_uuid=args.gpu,source_seal=plan['source_seal'])
        if not args.qualify_case:
            proof=read(pool/'qualifications'/f'{args.gpu}.json')
            if (not proof['accepted'] or proof['gpu_uuid']!=args.gpu
                    or proof['source_seal']!=plan['source_seal']):
                raise ValueError('This physical GPU needs visual qualification first')
            checked=ROOT/'idm'/proof['case_id']/'COMPLETE.json'
            if sha(checked)!=proof['complete_sha256']: raise ValueError('Qualification evidence changed')
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=args.gpu,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
                 TOKENIZERS_PARALLELISM='false',WANDB_MODE='disabled',OMP_NUM_THREADS='4',
                 SPICA_GPU_LOCK_FD=str(lock.fileno()))
        order=[r['case_id'] for r in queue]
        if args.qualify_case: order=[args.qualify_case]
        deadline=time.monotonic()+args.timeout_seconds
        worker=pool/'workers'/f'{args.gpu}-{os.getpid()}.json'
        current=None;done=[]
        sys.path.insert(0,str(HERE.parents[1]/'src'))
        from vidar_release.processes import interrupt_on_termination
        try:
            with interrupt_on_termination():
                while True:
                    if (ROOT/'STOP').exists(): raise RuntimeError('STOP requested')
                    if time.monotonic()>=deadline: raise TimeoutError('Finite worker deadline; state retained')
                    completed={c for c in order if evaluation_complete(c)}
                    if len(completed)==len(order): break
                    claimed={p.name for p in claims.iterdir() if p.is_dir()}
                    partial={c for c in order if (ROOT/'idm'/c).exists() and c not in completed}
                    ready=set()
                    for case in candidates(order,completed,claimed,partial,set(),set(order)):
                        if not (ROOT/'vph'/case/'COMPLETE.json').exists(): continue
                        report=verify_complete(ROOT,case)
                        if source_closed(report): ready.add(case)
                    current=None
                    for case in candidates(order,completed,claimed,partial,set(),ready):
                        if claim_case(claims,case,dict(owner,qualification=bool(args.qualify_case))):
                            current=case;break
                    if current is None:
                        if args.qualify_case: raise RuntimeError('Qualification case unavailable; do not retry claims or partials')
                        atomic(worker,dict(status='WAITING',complete=len(completed),claimed=sorted(claimed),utc=utc()))
                        time.sleep(5);continue
                    out=ROOT/'idm'/current;out.mkdir(parents=True,exist_ok=False)
                    atomic(worker,dict(owner,status='RUNNING',case=current,completed_by_worker=done))
                    bounded([sys.executable,'-u','-B',str(HERE/'run_midm_case.py'),'--case',current],
                            out/'midm.log',env,min(3600,max(1,deadline-time.monotonic())),lock.fileno())
                    bounded([plan['sim_python'],'-u','-B',str(HERE/'run_sim_case.py'),'--case',current,'--gpu-uuid',args.gpu],
                            out/'simulator.log',env,min(1800,max(1,deadline-time.monotonic())),lock.fileno())
                    atomic(out/'COMPLETE.json',dict(case_id=current,midm_sha256=sha(out/'midm/complete.json'),
                           execution_sha256=sha(out/'execution/complete.json'),owner=owner,
                           qualification=bool(args.qualify_case),human_annotation_pending=True,utc=utc()))
                    if not evaluation_complete(current): raise RuntimeError('Incomplete evidence')
                    atomic(claims/current/'STATUS.json',dict(status='COMPLETE',complete_sha256=sha(out/'COMPLETE.json'),utc=utc()))
                    done.append(current)
                atomic(worker,dict(owner,status='QUALIFICATION_PENDING_REVIEW' if args.qualify_case else 'COMPLETE',completed_by_worker=done,utc=utc()))
        except BaseException:
            failure=dict(owner,status='FAILED_PRESERVED',case=current,error=traceback.format_exc(),utc=utc())
            atomic(worker,failure)
            if current: atomic(claims/current/'STATUS.json',failure)
            raise
    finally:
        lock.close()


if __name__=='__main__': main()

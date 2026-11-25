"""Bounded one-case main IDM execution; shared physical GPU ownership."""
import argparse,os,re,subprocess,sys
from pathlib import Path
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workspace',type=Path,required=True)
    p.add_argument('--stage',choices=['midm','simulate'],required=True);p.add_argument('--gpu-uuid',required=True)
    p.add_argument('--timeout-seconds',type=int,default=1800);a=p.parse_args()
    if sys.platform!='linux':raise RuntimeError('Native CUDA/render execution requires Linux')
    if not re.fullmatch(r'GPU-[a-fA-F0-9-]+',a.gpu_uuid) or a.timeout_seconds<1:raise ValueError('Invalid GPU or timeout')
    os.environ['SPICA_WORKSPACE']=str(a.workspace.resolve())
    from idm_common import HERE,ROOT,validate,verify_asset_bytes,atomic,sha,utc,read
    from vidar_release.processes import interrupt_on_termination,stop_owned_group
    plan,queue=validate();verify_asset_bytes(plan)
    if a.stage=='simulate':
        midm=read(ROOT/'idm'/plan['sample_id']/'midm/complete.json')
        if midm['bindings_sha256']!=sha(ROOT/'IDM_BINDINGS.json'):raise ValueError('MIDM input binding differs')
    import fcntl
    lockpath=Path('/tmp/forge-reproduction-locks')/(a.gpu_uuid+'.lock');lockpath.parent.mkdir(exist_ok=True)
    with lockpath.open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        rows=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
        if any(r.split(',')[0].strip()==a.gpu_uuid for r in rows.splitlines()):raise RuntimeError('Selected GPU is occupied')
        info=subprocess.check_output(['nvidia-smi','-i',a.gpu_uuid,'--query-gpu=uuid,name,memory.total','--format=csv,noheader'],text=True).strip()
        if not info.startswith(a.gpu_uuid+','):raise ValueError('GPU identity differs')
        env={**os.environ,'CUDA_VISIBLE_DEVICES':a.gpu_uuid,'PYTHONDONTWRITEBYTECODE':'1','WANDB_MODE':'disabled'}
        script='run_midm_case.py' if a.stage=='midm' else 'run_sim_case.py'
        command=[sys.executable if a.stage=='midm' else plan['sim_python'],'-B',str(HERE/script),'--case',plan['sample_id']]
        if a.stage=='simulate':command+=['--gpu-uuid',a.gpu_uuid]
        atomic(ROOT/(a.stage+'-attempt.json'),dict(command=command,gpu_uuid=a.gpu_uuid,hardware=info,utc=utc(),bindings_sha256=sha(ROOT/'IDM_BINDINGS.json'),automatic_retry=False))
        child=None;code=None;error=None
        with interrupt_on_termination():
            try:
                with (ROOT/(a.stage+'.log')).open('xb') as log:
                    child=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,pass_fds=(lock.fileno(),))
                    code=child.wait(timeout=a.timeout_seconds)
            except BaseException as exc:error=repr(exc)
            finally:stop_owned_group(child)
        atomic(ROOT/(a.stage+'-exit.json'),dict(exit_code=code,error=error,utc=utc(),automatic_retry=False))
        if code!=0 or error:raise RuntimeError('Attempt failed; preserve workspace and inspect log. No automatic retry.')
        print('Stage complete. Simulation evidence needs visual review; no success label assigned.')
if __name__=='__main__':main()

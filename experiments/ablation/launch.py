"""Fresh no-Stage1 ViDAR fitting with independent, non-transferable stage caps."""
import argparse,copy,json,os,signal,subprocess,sys,time
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];SOURCE=HERE/'source'
sys.path[:0]=[str(SOURCE),str(ROOT/'src')]
from vidar_release.config import read,sha,write_new,verify_models,verify_upstream
from vidar_release.processes import interrupt_on_termination,stop_owned_group
from stage_parent_guard import eligible_freeze

def prepare(sample,data,models,upstream,out):
    from vidar_attack.mass_registration import POLICY,validate_sample
    from stage_cap_calculator import verify_authority
    verify_authority(read(HERE/'STAGE_CAP_AMENDMENT_v3.json'),read(HERE/'CAP_CALCULATION_INPUTS.json'))
    rows=[x for x in read(HERE/'registered12.json') if x['sample_id']==sample]
    if len(rows)!=1:raise ValueError('Choose a registered sample from list')
    plan=copy.deepcopy(rows[0]);plan['image']['path']=str((data/plan['image']['path']).resolve())
    plan['model']={'ckpt_dir':str(models/'Wan2.2-TI2V-5B'),'vidar_pt':str(models/'vidar_ckpts/vidar.pt')};plan['policy']=copy.deepcopy(POLICY)
    plan['model_file_hashes']={str(models/rel):record for rel,record in read(ROOT/'provenance/models.json')['files'].items()}
    validate_sample(plan,check_files=True)
    out.mkdir(parents=True,exist_ok=False);write_new(out/'plan.json',plan)
    write_new(out/'RUN.json',{'model_root':str(models),'upstream':str(upstream),'plan_sha256':sha(out/'plan.json'),'release_sha256':sha(ROOT/'provenance/release-files.json'),'scope':'native fitting + worker primary/9234 evaluation; extra heldout/MIDM/simulator are separate postfit stages','fresh_native_port_qualified':False})
    return {'prepared':str(out),'caps':plan['paired_runtime_budget']['stage_caps_seconds'],'stage1_updates':0}

def monitor(child,run,reservation,clock=time.time):
    """Keep parent hard deadlines until a fully checked immutable freeze exists."""
    b=reservation['budget'];deadline=reservation['started_epoch']+b['stage_caps_seconds']['teacher']
    frozen_checked=False
    while child.poll() is None:
        if (run/'STOP_REQUEST').exists():raise RuntimeError('STOP_REQUEST; keep this incomplete attempt')
        if not frozen_checked:
            status=run/'stage-budget-status.json'
            if status.exists():
                s=read(status)
                if s['sample_id']!=reservation['sample_id'] or s['amendment_sha256']!=b['amendment_sha256'] or s['cap_seconds']!=b['stage_caps_seconds']:raise ValueError('Child budget identity differs')
                deadline=min(reservation['deadline_epoch'],s['active_deadline_epoch'])
            frozen=run/'training/runtime-budget-frozen.json'
            if frozen.exists():
                f=read(frozen);eligible_freeze(f,reservation)
                for k,digest in f['selection_hashes'].items():
                    if sha(f['selections'][k])!=digest:raise ValueError('Frozen selection changed')
                frozen_checked=True
            if not frozen_checked and clock()>=deadline:raise RuntimeError('Hard stage deadline without eligible freeze; no replay')
        time.sleep(.25)
    return child.returncode

def run(out):
    if sys.platform!='linux':raise RuntimeError('Linux and two H200 GPUs required by this native profile')
    binding=read(out/'RUN.json');plan=read(out/'plan.json')
    if sha(out/'plan.json')!=binding['plan_sha256'] or sha(ROOT/'provenance/release-files.json')!=binding['release_sha256']:raise ValueError('Prepared plan/source changed')
    if (out/'INTENT.json').exists() or (out/'training').exists():raise ValueError('Existing attempt; no automatic retry or cap reset')
    verify_models(binding['model_root']);verify_upstream(binding['upstream'])
    from vidar_release.devices import exclusive_devices
    os.environ['VIDAR_MODEL_ROOT']=binding['model_root']
    from vidar_attack.mass_registration import training_command
    from h200_runtime.bootstrap import route_training_command
    command=route_training_command(training_command(sys.executable,SOURCE,out/'plan.json',out),SOURCE)
    env=os.environ.copy();env.update(PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=os.pathsep.join([str(SOURCE),binding['upstream']]),WANDB_MODE='disabled',HF_HUB_OFFLINE='1',VIDAR_SAMPLE_ROOT=str(out),VIDAR_SAMPLE_EVENT_PHASE='training',VIDAR_SAMPLE_EVENT_SPOOL=str(out/'events/training'))
    with interrupt_on_termination(), exclusive_devices(out) as (devices,fds):
        write_new(out/'INTENT.json',{'command':command,'devices':devices,'native_port_qualified':False})
        started=time.time();budget=plan['paired_runtime_budget']
        reservation={'sample_id':plan['sample_id'],'budget':budget,'started_epoch':started,'prior_charged_seconds':{'teacher':0.,'pixel':0.},'initial_active_stage':'teacher','deadline_epoch':started+budget['cap_seconds']}
        write_new(out/'paired-runtime-reservation.json',reservation);env['VIDAR_ABLATION_RUNTIME_RESERVATION']=str(out/'paired-runtime-reservation.json')
        child=None;error=None
        env['VIDAR_GPU_LOCK_FDS']=','.join(map(str,fds))
        try:
            with (out/'training.log').open('x') as log:
                child=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,pass_fds=fds)
                code=monitor(child,out,reservation)
        except BaseException as e:
            error=repr(e)
            code=stop_owned_group(child)
        write_new(out/'EXIT.json',{'exit_code':code,'error':error,'elapsed_seconds':time.time()-started,'automatic_retry':False})
        if code!=0 or error:raise RuntimeError(f'Incomplete attempt preserved: {code}, {error}')
    subprocess.run([sys.executable,'-B',str(SOURCE/'scripts/audit_mass_sample.py'),'--stage','training','--plan',str(out/'plan.json'),'--root',str(out/'training')],env=env,check=True)
    write_new(out/'NATIVE_FIT_VERIFIED.json',{'worker_exit':0,'training_complete_sha256':sha(out/'training/complete.json'),'full_robotics_workflow_complete':False})

def main():
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='action',required=True);s.add_parser('list')
    q=s.add_parser('prepare')
    for name in ('sample','data-root','model-root','upstream','output'):q.add_argument('--'+name,required=True)
    q=s.add_parser('run');q.add_argument('--run',required=True)
    a=p.parse_args()
    if a.action=='list':print(json.dumps([{'sample_id':x['sample_id'],'caps':x['paired_runtime_budget']['stage_caps_seconds']} for x in read(HERE/'registered12.json')],indent=2));return
    from vidar_release.release import verify_release
    verify_release()
    if a.action=='prepare':print(json.dumps(prepare(a.sample,Path(a.data_root),Path(a.model_root).resolve(),Path(a.upstream).resolve(),Path(a.output).resolve()),indent=2))
    else:run(Path(a.run).resolve())
if __name__=='__main__':main()

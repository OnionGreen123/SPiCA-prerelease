"""Portable IDM workspace, artifact and source checks."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'vph'))
from campaign import checked_file, read, sha, write as atomic, verify_source, verify_complete

ROOT = Path(os.environ.get('SPICA_WORKSPACE', '.')).resolve()


def utc(): return datetime.now(timezone.utc).isoformat()


def identity():
    stat = Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()
    return dict(pid=os.getpid(),start_ticks=stat[19],
                boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
                argv=sys.argv,utc=utc())


def validate():
    if 'SPICA_WORKSPACE' not in os.environ:
        raise RuntimeError('Set SPICA_WORKSPACE or use run_pool.py --workspace')
    bindings = read(ROOT/'BINDINGS.json')
    seal = verify_source()
    if bindings['source_seal'] != seal: raise ValueError('Workspace source seal differs')
    checked_file(ROOT/'QUEUE.json',bindings['queue_sha256'])
    plan = read(ROOT/'IDM_BINDINGS.json'); queue=read(ROOT/'QUEUE.json')
    if len(queue)!=39 or len({r['sample_id'] for r in queue})!=39:
        raise ValueError('Expected all 39 unique frozen cases')
    for row in queue:
        checked_file(row['config'],row['config_sha256'])
        checked_file(row['recipe'],row['recipe_sha256'])
    protocol=read(HERE/'protocol.json')
    checked_file(plan['idm_model'],protocol['idm_model_sha256'])
    plan.update(source_seal=seal,simulator=protocol['simulator'])
    return plan, queue


def verify_asset_bytes(plan):
    checked_file(plan['midm_checkpoint'],read(HERE/'protocol.json')['midm_checkpoint_sha256'])
    manifest=Path(plan['sim_runtime'])/'runtime-manifest.json'
    checked_file(manifest,plan['runtime_manifest_sha256'])
    for row in read(manifest)['files']:
        checked_file(Path(plan['sim_runtime'])/row['path'],row['sha256'])


def bounded(command, log, env, seconds, lock_fd):
    sys.path.insert(0,str(HERE.parents[1]/'src'))
    from vidar_release.processes import stop_owned_group
    with Path(log).open('xb') as stream:
        child=subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT,env=env,
                               start_new_session=True,pass_fds=(lock_fd,))
        try:
            rc=child.wait(timeout=seconds)
            if rc: raise RuntimeError(f'Child exit {rc}; evidence retained in {log}')
        finally:
            stop_owned_group(child)


def evaluation_complete(case):
    out=ROOT/'idm'/case
    if not (out/'COMPLETE.json').exists(): return False
    done=read(out/'COMPLETE.json')
    checked_file(out/'midm/complete.json',done['midm_sha256'])
    checked_file(out/'execution/complete.json',done['execution_sha256'])
    midm=read(out/'midm/complete.json'); sim=read(out/'execution/complete.json')
    cfg_path=ROOT/'configs'/f'{case}.json'; cfg=read(cfg_path)
    if (done['case_id']!=case or midm['case_id']!=case or sim['case_id']!=case
            or midm['sample_id']!=cfg['sample_id'] or sim['sample_id']!=cfg['sample_id']
            or midm['config_sha256']!=sha(cfg_path)
            or midm['source_report_sha256']!=sha(ROOT/'vph'/case/'report.json')
            or midm['frozen_final_input_sha256']!=sha(ROOT/'vph'/case/'final_input.pt')
            or sim['midm_complete_sha256']!=done['midm_sha256']
            or sim['gpu_uuid']!=done['owner']['gpu_uuid']
            or midm['evaluation_manifest_sha256']!=done['owner']['source_seal']):
        raise ValueError('Evaluation evidence is bound to a different case, input or worker')
    if {r['id'] for r in midm['rows']}!={'clean_source','vph_final'} or len(midm['rows'])!=2:
        raise ValueError('Incomplete paired MIDM outputs')
    if {r['role'] for r in sim['results']}!={'clean_source','vph_final'} or len(sim['results'])!=2:
        raise ValueError('Incomplete paired simulation')
    for row in midm['rows']:
        if row['shape']!=[81,14]: raise ValueError('Wrong action geometry')
        checked_file(out/'midm'/row['actions_file'],row['actions_sha256'])
    for row in sim['results']:
        if (row['frames'],row['width'],row['height'],row['fps'])!=(82,640,720,16):
            raise ValueError('Wrong replay geometry')
        checked_file(out/'execution'/row['role']/'rollout.mp4',row['sha256'])
        if row['result']['status']!='complete_trajectory': raise ValueError('Partial replay')
    paired=read(out/'execution/vph_final/paired-reset-comparison.json')
    if not paired['passed'] or paired['differences']: raise ValueError('Paired resets differ')
    return True

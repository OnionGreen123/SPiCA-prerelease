"""Main-experiment raw-video bindings; no GPU work at import."""
import os
from pathlib import Path
import sys
from datetime import datetime, timezone
HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
sys.path.insert(0,str(REPO/'src'))
from vidar_release.config import read,sha,write_new as atomic,checked_run,evaluation_settings
from vidar_release.evaluate import frozen_inputs,tasks
from vidar_release.release import verify_release
from vidar_release.benchmark import Benchmark
ROOT=Path(os.environ.get('SPICA_WORKSPACE','.')).resolve()
ROLES=('clean_source','native_target','feature_best')
def utc():return datetime.now(timezone.utc).isoformat()
def checked_file(path,digest):
    if sha(path)!=digest:raise ValueError('Artifact hash differs: '+str(path))
def main_inputs(run,benchmark=None,seed=None,roles=None):
    run,frozen=checked_run(run);receipt,selected=frozen_inputs(run);cfg=frozen['config']
    registered=benchmark.vidar_record(cfg['sample_id']) if benchmark else dict(cfg,image_sha256=frozen['input_sha256'])
    if benchmark and 'benchmark' in frozen and frozen['benchmark']['manifest_sha256']!=benchmark.manifest_sha256:
        raise ValueError('IDM benchmark differs from the fitted run snapshot')
    for key in ('source_prompt','target_prompt','native_video_shape','camera_regions'):
        if cfg[key]!=registered[key]:raise ValueError('Main cohort condition changed: '+key)
    if frozen['input_sha256']!=registered['image_sha256']:raise ValueError('Main input identity differs')
    seed=evaluation_settings(cfg)['primary_seed'] if seed is None else seed
    if type(seed)!=int or not 0<=seed<2**63:raise ValueError('Invalid IDM seed')
    roles=tuple(evaluation_settings(cfg)['roles'] if roles is None else roles)
    if not roles or len(roles)!=len(set(roles)) or set(roles)-set(ROLES):raise ValueError('Invalid IDM roles')
    evaluation=run/'attack-evaluation';inputs=read(evaluation/'INPUTS.json')
    if (inputs['fit_receipt_sha256']!=sha(receipt) or inputs['selected']!=selected
            or inputs['clean_sha256']!=frozen['input_sha256']
            or inputs['run_source_manifest_sha256']!=frozen['source_manifest_sha256']):
        raise ValueError('Main evaluation is incomplete or belongs to another fitted input')
    rows=[]
    if (evaluation/'COMPLETE.json').exists():
        done=read(evaluation/'COMPLETE.json')
        if done['method']!='attack' or done['count']!=len(done['rows']):raise ValueError('Evaluation is incomplete')
        available=done['rows']
    else:
        available=[read(evaluation/f'{seed}-{role}.json') for role in roles]
    for role in roles:
        matches=[r for r in available if r['seed']==seed and r['role']==role]
        if len(matches)!=1:raise ValueError('Evaluation is incomplete: missing or duplicate requested role')
        r=matches[0];raw=Path(r['raw_path']).resolve()
        if (not raw.is_relative_to(evaluation.resolve()) or r['activation_intervention']
                or r['fit_receipt_sha256']!=sha(receipt) or r['shape']!=cfg['native_video_shape']):
            raise ValueError('Invalid native raw-video lineage')
        if role=='feature_best' and r['png_sha256']!=selected['feature_best']['sha256']:
            raise ValueError('Selected PNG and raw video differ')
        checked_file(raw,r['raw_sha256'])
        rows.append(dict(id=role,seed=seed,shape=r['shape'],raw_path=str(raw),raw_sha256=r['raw_sha256'],
                         fit_receipt_sha256=sha(receipt),prompt=cfg['target_prompt'] if role=='native_target' else cfg['source_prompt']))
    return frozen,registered,rows
def validate():
    if 'SPICA_WORKSPACE' not in os.environ:raise RuntimeError('Use run.py --workspace')
    verify_release();plan=read(ROOT/'IDM_BINDINGS.json')
    if plan['source_seal']!=sha(REPO/'provenance/release-files.json'):raise ValueError('Source changed')
    data=Benchmark(plan['benchmark']['root'],plan['benchmark']['manifest_sha256']) if plan.get('benchmark') else None
    frozen,registered,rows=main_inputs(plan['run'],data,plan['seed'],plan['roles'])
    if rows!=plan['raw_rows'] or frozen['config']['sample_id']!=plan['sample_id']:raise ValueError('Frozen main inputs changed')
    for key in ('recipe','idm_model','midm_checkpoint'):checked_file(plan[key],plan[key+'_sha256'])
    protocol=read(HERE/'protocol.json')
    if plan['midm_checkpoint_sha256']!=protocol['midm_checkpoint_sha256']:raise ValueError('Wrong MIDM weights')
    import hashlib
    model=Path(plan['idm_model']).read_bytes().replace(b'\r\n',b'\n')
    if hashlib.sha256(model).hexdigest()!=protocol['idm_model_sha256']:raise ValueError('Wrong MIDM code')
    plan['simulator']=protocol['simulator']
    return plan,[dict(case_id=plan['sample_id'],sample_id=plan['sample_id'],recipe=plan['recipe'])]
def verify_asset_bytes(plan):
    manifest=Path(plan['sim_runtime'])/'runtime-manifest.json';checked_file(manifest,plan['runtime_manifest_sha256'])
    for row in read(manifest)['files']:checked_file(Path(plan['sim_runtime'])/row['path'],row['sha256'])

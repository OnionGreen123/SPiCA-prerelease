"""Bind one completed main ViDAR case and externally supplied native assets."""
import argparse,hashlib,shutil
from pathlib import Path
from idm_common import HERE,REPO,read,sha,atomic,main_inputs,checked_file,verify_release,Benchmark
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('run','output','assets','midm-checkpoint','idm-model','sim-python'):p.add_argument('--'+name,type=Path,required=True)
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument('--benchmark',type=Path);source.add_argument('--recipe',type=Path)
    p.add_argument('--seed',type=int);p.add_argument('--roles',nargs='+',choices=['clean_source','native_target','feature_best'])
    p.add_argument('--batch-size',type=int,default=4);p.add_argument('--replay-fps',type=float,default=16)
    a=p.parse_args();verify_release();data=Benchmark(a.benchmark) if a.benchmark else None
    if a.batch_size<1 or not 0<a.replay_fps<1000:p.error('Use positive batch size and replay fps')
    frozen,registered,rows=main_inputs(a.run,data,a.seed,a.roles)
    protocol=read(HERE/'protocol.json');checked_file(a.midm_checkpoint,protocol['midm_checkpoint_sha256'])
    code=a.idm_model.read_bytes().replace(b'\r\n',b'\n')
    if hashlib.sha256(code).hexdigest()!=protocol['idm_model_sha256']:raise ValueError('Wrong released IDM model source')
    if not a.sim_python.is_file():raise FileNotFoundError(a.sim_python)
    assets=a.assets.resolve();manifest=read(HERE/'runtime-manifest.json')
    for row in manifest['files']:
        if row['path'].startswith('assets/'):checked_file(assets/row['path'][7:],row['sha256'])
    if data and not registered.get('idm_recipe'):raise ValueError('This dataset record has no IDM scene recipe; use --recipe')
    recipe=read(data.file(registered['idm_recipe']) if data else a.recipe)
    if len(recipe['cases'])!=1:raise ValueError('Supply one scene recipe for the selected sample')
    r=recipe['cases'][0]
    if r['pair']['case_id']!=registered['sample_id'] or r['reference_png_sha256']!=frozen['input_sha256']:
        raise ValueError('Recipe belongs to another main sample')
    root=a.output.resolve();root.mkdir(parents=True,exist_ok=False)
    runtime=root/'sim-runtime';shutil.copytree(HERE/'runtime',runtime,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    (runtime/'assets').symlink_to(assets,target_is_directory=True)
    files=[dict(path=p.relative_to(HERE/'runtime').as_posix(),bytes=p.stat().st_size,sha256=sha(p))
           for p in sorted((HERE/'runtime').rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc']
    files += [r for r in manifest['files'] if r['path'].startswith('assets/')]
    atomic(runtime/'runtime-manifest.json',dict(files=files,original_manifest_sha256=sha(HERE/'runtime-manifest.json')))
    r=recipe['cases'][0];r['reference_png']=frozen['config']['image'];r['replay_fps']=a.replay_fps;atomic(root/'recipe.json',recipe)
    atomic(root/'IDM_BINDINGS.json',dict(sample_id=registered['sample_id'],run=str(a.run.resolve()),raw_rows=rows,benchmark=data.binding() if data else None,
        seed=rows[0]['seed'],roles=[r['id'] for r in rows],batch_size=a.batch_size,replay_fps=a.replay_fps,
        source_seal=sha(REPO/'provenance/release-files.json'),recipe=str(root/'recipe.json'),recipe_sha256=sha(root/'recipe.json'),
        idm_model=str(a.idm_model.resolve()),idm_model_sha256=sha(a.idm_model),
        midm_checkpoint=str(a.midm_checkpoint.resolve()),midm_checkpoint_sha256=sha(a.midm_checkpoint),
        sim_runtime=str(runtime),runtime_manifest_sha256=sha(runtime/'runtime-manifest.json'),sim_python=str(a.sim_python.resolve())))
    print('Prepared main IDM case; no GPU work started.')
if __name__=='__main__':main()

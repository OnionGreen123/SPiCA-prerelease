"""Check the complete native replay dependency and task-import set on CPU."""
import argparse
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace',type=Path,required=True)
    args=parser.parse_args();os.environ['SPICA_WORKSPACE']=str(args.workspace.resolve())
    from idm_common import validate,read,Benchmark
    plan,queue=validate();errors=[];versions={}
    for name in ('torch','numpy','scipy','sapien','mplib','toppra','gymnasium','open3d',
                 'transforms3d','trimesh','cv2','imageio','imageio_ffmpeg','yaml',
                 'pyquaternion','PIL','h5py','zarr','numcodecs','einops','matplotlib'):
        try:
            module=importlib.import_module(name);versions[name]=getattr(module,'__version__','available')
        except Exception as exc: errors.append(f'{name}: {type(exc).__name__}: {exc}')
    if sys.version_info[:2]!=(3,10): errors.append('Registered simulator requires Python 3.10')
    for name,pin in [('numpy','1.26.4'),('sapien','3.0.0b1'),('mplib','0.2.1'),('toppra','0.6.10')]:
        try:
            actual=importlib.metadata.version(name)
            if actual!=pin: errors.append(f'{name}: expected {pin}, got {actual}')
        except importlib.metadata.PackageNotFoundError: pass  # already collected above
    os.chdir(plan['sim_runtime']);sys.path.insert(0,plan['sim_runtime'])
    data=Benchmark(plan['benchmark']['root'],plan['benchmark']['manifest_sha256'])
    families=sorted({read(data.file(row['idm_recipe']))['cases'][0]['family'] for row in data.tables['vidar'].values()})
    for name in families:
        try: importlib.import_module('envs.'+name)
        except Exception as exc: errors.append(f'envs.{name}: {type(exc).__name__}: {exc}')
    print(json.dumps(dict(passed=not errors,versions=versions,task_families=families,errors=errors,
                         scope='CPU imports only; actual renderer qualification remains required'),indent=2))
    if errors: raise SystemExit(1)


if __name__=='__main__': main()

"""Assemble the native replay runtime from reviewed code and supplied assets."""
import argparse
import os
from pathlib import Path
import shutil
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'vph'))
from campaign import checked_file,read,sha,verify_source,write


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace',type=Path,required=True)
    parser.add_argument('--assets',type=Path,required=True,help='Complete published native runtime assets/ directory')
    parser.add_argument('--midm-checkpoint',type=Path,required=True)
    parser.add_argument('--sim-python',type=Path,required=True,help='Python 3.10 with the simulator requirements')
    args=parser.parse_args();root=args.workspace.resolve()
    if read(root/'BINDINGS.json')['source_seal']!=verify_source(): raise ValueError('Source changed')
    if (root/'IDM_BINDINGS.json').exists(): raise FileExistsError('IDM already bound')
    protocol=read(HERE/'protocol.json')
    checked_file(args.midm_checkpoint,protocol['midm_checkpoint_sha256'])
    assets=args.assets.resolve()
    original=read(HERE/'runtime-manifest.json')
    for row in original['files']:
        if row['path'].startswith('assets/'):
            checked_file(assets/row['path'][7:],row['sha256'])
    runtime=root/'sim-runtime'
    shutil.copytree(HERE/'runtime',runtime)  # refuses partial/stale destinations
    # Linux runtime consumes an explicitly supplied asset tree; no GB duplication.
    (runtime/'assets').symlink_to(assets,target_is_directory=True)
    files=[]
    for path in (HERE/'runtime').rglob('*'):
        if path.is_file():
            rel=path.relative_to(HERE/'runtime').as_posix()
            files.append(dict(path=rel,bytes=path.stat().st_size,sha256=sha(path)))
    files += [row for row in original['files'] if row['path'].startswith('assets/')]
    write(runtime/'runtime-manifest.json',dict(files=files,
          original_manifest_sha256=protocol['source_runtime_manifest_sha256']))
    write(root/'IDM_BINDINGS.json',dict(sim_runtime=str(runtime),
          runtime_manifest_sha256=sha(runtime/'runtime-manifest.json'),
          midm_checkpoint=str(args.midm_checkpoint.resolve()),
          idm_model=read(root/'BINDINGS.json')['idm_model'],
          sim_python=str(args.sim_python.resolve())))
    print('IDM assets bound; no GPU qualification or experiment started.')


if __name__=='__main__': main()

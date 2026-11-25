"""Upload only a verified dataset inventory to a private Hugging Face repository."""
import argparse
import hashlib
import json
from pathlib import Path
from check_dataset import validate, sha


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset',type=Path)
    parser.add_argument('--repo',help='Default: authenticated account/SPiCA-benchmark')
    parser.add_argument('--receipt',type=Path,required=True,help='Outside dataset folder')
    args=parser.parse_args();root=args.dataset.resolve()
    if args.receipt.resolve().is_relative_to(root):raise ValueError('Receipt must be outside the sealed dataset')
    report=validate(root)
    from huggingface_hub import HfApi
    api=HfApi();account=api.whoami()['name'];repo=args.repo or f'{account}/SPiCA-benchmark'
    api.create_repo(repo_id=repo,repo_type='dataset',private=True,exist_ok=True)
    if not api.repo_info(repo_id=repo,repo_type='dataset').private:
        raise RuntimeError('This tool only uploads to private prerelease repositories')
    inventory=json.loads((root/'MANIFEST.json').read_text(encoding='utf-8'))['files']
    names=[r['path'] for r in inventory]+['MANIFEST.json']
    existing=set(api.list_repo_files(repo_id=repo,repo_type='dataset'))
    if existing-set(names)-{'.gitattributes'}:
        raise ValueError('Remote contains files outside this release scope; preserve it and use a clean private dataset repository')
    commit=api.upload_folder(repo_id=repo,repo_type='dataset',folder_path=root,
                             allow_patterns=names,commit_message='Add verified SPiCA benchmark prerelease')
    remote=api.repo_info(repo_id=repo,repo_type='dataset',revision=commit.oid,files_metadata=True)
    files={r.rfilename:r for r in remote.siblings}
    if set(files)-set(names)-{'.gitattributes'}:
        raise ValueError('Unexpected remote payload after upload')
    for name in names:
        p=root/name;r=files[name]
        if r.size!=p.stat().st_size:raise ValueError(f'Remote size differs: {name}')
        if r.lfs:
            if r.lfs.sha256!=sha(p):raise ValueError(f'Remote SHA256 differs: {name}')
        else:
            data=p.read_bytes();blob=hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()
            if r.blob_id!=blob:raise ValueError(f'Remote Git blob differs: {name}')
    result=dict(report,repository=f'https://huggingface.co/datasets/{repo}',private=remote.private,
                commit=commit.oid,remote_files_verified=len(names))
    args.receipt.parent.mkdir(parents=True,exist_ok=True)
    args.receipt.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()

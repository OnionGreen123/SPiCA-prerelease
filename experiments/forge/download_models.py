"""Download only pinned model assets; never starts an experiment."""
import argparse
from pathlib import Path
import shutil
from launch import check_weights,read,HERE,sha

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--destination',type=Path,required=True);a=p.parse_args()
    from huggingface_hub import hf_hub_download
    root=a.destination.resolve()
    for row in read(HERE/'weights.json')['assets']:
        target=root/row['dest']
        if target.exists():
            if target.stat().st_size!=row['bytes'] or sha(target)!=row['sha256']:
                raise ValueError('Existing asset mismatch; preserve and inspect: '+str(target))
            continue
        source=Path(hf_hub_download(row['repo'],filename=row['file'],revision=row['revision']))
        if source.stat().st_size!=row['bytes'] or sha(source)!=row['sha256']:
            raise ValueError('Downloaded asset differs from pinned bytes')
        target.parent.mkdir(parents=True,exist_ok=True)
        temporary=target.with_name(target.name+'.download')
        with source.open('rb') as src,temporary.open('xb') as dest:shutil.copyfileobj(src,dest)
        temporary.replace(target)
    check_weights(root);print('All pinned Forge assets verified.')
if __name__=='__main__':main()

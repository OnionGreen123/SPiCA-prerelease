"""Assemble hash-matched benchmark inputs and explicitly bound optional evidence."""
import argparse
import json
from pathlib import Path
import shutil
import sys
from check_dataset import sha, safe_path, validate

REPO=Path(__file__).resolve().parents[1]


def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,value):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8',newline='\n')
def jsonl(p,rows):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(''.join(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n' for r in rows),encoding='utf-8',newline='\n')
def copy(source,target,digest):
    if sha(source)!=digest:raise ValueError(f'Input identity differs: {source}')
    target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
    if sha(target)!=digest:raise ValueError('Copy verification failed')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--vidar-images',type=Path,required=True,help='sample_id/initial.png or NN/initial.png')
    p.add_argument('--forge-images',type=Path,required=True,help='case_id/original.png')
    p.add_argument('--annotations',type=Path,help='Reviewed JSONL tables with stable sample_id; no private paths')
    p.add_argument('--media-index',type=Path,help='JSONL: source, path, sha256, sample_id, role, protocol and geometry')
    a=p.parse_args();root=a.output.resolve()
    if root.exists():raise FileExistsError('Use a new output directory')
    sys.path.insert(0,str(REPO/'src'))
    from vidar_release.release import verify_release
    verify_release();root.mkdir(parents=True)
    vr=[];fr=[];historical=[]
    for item in read(REPO/'experiments/vph/cases.json'):
        cid=item['case_id'];sid=item['sample_id'];cfg=read(REPO/'experiments/vph'/item['config'])
        source=a.vidar_images/sid/'initial.png'
        if not source.exists():source=a.vidar_images/cid/'initial.png'
        dest=f'assets/vidar/{cid}/initial.png';copy(source,root/dest,item['image_sha256'])
        config=f'protocols/vph/{cid}.json';write(root/config,cfg)
        recipe=f'protocols/idm/{cid}.json';write(root/recipe,read(REPO/'experiments/idm'/item['recipe']))
        vr.append(dict(sample_id=sid,case_id=cid,victim='ViDAR',split='test',
                       image_path=dest,image_sha256=item['image_sha256'],
                       source_condition=cfg['source_prompt'],target_condition=cfg['target_prompt'],
                       width=640,height=736,frames=81,fps=24,
                       vph_sampling_steps=35,main_sampling_steps=40,vph_config=config,idm_recipe=recipe))
    for cid in read(REPO/'experiments/forge/roster.json')['case_ids']:
        cfg=read(REPO/f'experiments/forge/package/cases/{cid}.json');original=cfg['original_image']
        dest=f'assets/forge/{cid}/original.png'
        copy(a.forge_images/cid/'original.png',root/dest,cfg['input_sha256'][original])
        controls=[]
        for role in cfg['jobs']:
            for kind in ('mouse','keyboard'):
                src=REPO/'experiments/forge/package'/role[kind+'_file']
                name=f'assets/forge/{cid}/{role["role"]}-{kind}.npy'
                copy(src,root/name,role[kind+'_sha256'])
                controls.append(dict(role=role['role'],kind=kind,path=name,sha256=role[kind+'_sha256']))
        row=dict(sample_id=cid,case_id=cid,victim='ForgeWM',split='historical' if cid=='forge002' else 'test',
                 image_path=dest,image_sha256=cfg['input_sha256'][original],category=cfg['category'],
                 source_condition=next(j['description'] for j in cfg['jobs'] if j['role']=='source'),
                 target_condition=next(j['description'] for j in cfg['jobs'] if j['role']=='target'),
                 controls=controls,width=544,height=304,frames=49,fps=12,main_sampling_steps=50,
                 main_cohort=cid!='forge002')
        (historical if cid=='forge002' else fr).append(row)
    for name,rows in [('vidar',vr),('forge',fr),('forge_historical',historical)]:jsonl(root/'metadata'/f'{name}.jsonl',rows)
    if a.annotations:
        for path in sorted(a.annotations.glob('*.jsonl')):
            jsonl(root/'annotations'/path.name,[json.loads(s) for s in path.read_text(encoding='utf-8-sig').splitlines()])
    media=[]
    if a.media_index:
        for line in a.media_index.read_text(encoding='utf-8-sig').splitlines():
            row=json.loads(line);source=row.pop('source');dest=safe_path(root,row['path'])
            if dest.exists():raise FileExistsError(dest)
            if dest.suffix!='.mp4':raise ValueError('Evidence index accepts MP4 only')
            copy(source,dest,row['sha256']);row['bytes']=dest.stat().st_size;media.append(row)
        jsonl(root/'metadata/media.jsonl',media)
    for name in ('README.md','LICENSE'):
        shutil.copyfile(REPO/'dataset'/name,root/name)
    shutil.copyfile(REPO/'LICENSE',root/'Apache-2.0.txt')
    write(root/'SCHEMA.json',read(REPO/'dataset/SCHEMA.json'))
    write(root/'PROVENANCE.json',dict(schema=1,source_repository='https://github.com/OnionGreen123/SPiCA-prerelease',
          source_seal_sha256=sha(REPO/'provenance/release-files.json'),selection='frozen cohort; no outcome filtering',
          counts=dict(vidar=39,forge=39,forge_historical=1),media_files=len(media),
          status='private prerelease; external visual-asset distribution terms require review'))
    files=[dict(path=p.relative_to(root).as_posix(),bytes=p.stat().st_size,sha256=sha(p))
           for p in sorted(root.rglob('*')) if p.is_file()]
    write(root/'MANIFEST.json',dict(schema=1,files=files))
    print(json.dumps(validate(root),indent=2))


if __name__=='__main__':main()

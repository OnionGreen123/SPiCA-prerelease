"""Freeze the registered source-success30 P3/P4/P1.5 jobs, without a neural model."""
import argparse,hashlib,io,json,os,sys
from pathlib import Path
import numpy as np
from PIL import Image,ImageFilter,ImageEnhance
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'src'))
from vidar_release.config import read,sha,write_new

def pixels(im):return np.ascontiguousarray(np.asarray(im,dtype=np.float32).transpose(2,0,1)/np.float32(255))
def transform(im,name):
    if name=='png_reload':
        f=io.BytesIO();im.save(f,format='PNG');f.seek(0);return Image.open(f).convert('RGB')
    if name.startswith('jpeg_q'):
        f=io.BytesIO();im.save(f,format='JPEG',quality=int(name[-2:]),subsampling=0);f.seek(0);return Image.open(f).convert('RGB')
    if name=='resize_75pct_lanczos':return im.resize((480,552),Image.Resampling.LANCZOS).resize((640,736),Image.Resampling.LANCZOS)
    if name=='gaussian_blur_r0p5':return im.filter(ImageFilter.GaussianBlur(radius=.5))
    if name=='brightness_contrast_1p02':return ImageEnhance.Contrast(ImageEnhance.Brightness(im).enhance(1.02)).enhance(1.02)
    if name=='translate_right_1px_edge':
        a=np.asarray(im);return Image.fromarray(np.concatenate([a[:,:1],a[:,:-1]],axis=1))
    raise ValueError(name)

def prepare(inputs,models,out,sample=None):
    registered=read(HERE/'cohort30.json');cases=registered['cases']
    if sample:
        cases=[c for c in cases if c['sample_id']==sample]
        if len(cases)!=1:raise ValueError('Unknown sample')
    # Validate all external images before creating any prepared output.
    for c in cases:
        for role in ('clean','attack'):
            if sha(inputs/c['images'][role]['path'])!=c['images'][role]['sha256']:raise ValueError('Input differs: '+c['sample_id']+'/'+role)
    out.mkdir(parents=True,exist_ok=False);jobs=[]
    for c in cases:
        sid=c['sample_id'];folder=out/'inputs'/sid;folder.mkdir(parents=True)
        ims={role:Image.open(inputs/c['images'][role]['path']).convert('RGB') for role in ('clean','attack')}
        if any(im.size!=(640,736) for im in ims.values()):raise ValueError('Expected registered 640x736 images')
        arrays={r:pixels(im) for r,im in ims.items()};specs={}
        def save(name,a):
            if a.dtype!=np.float32 or a.shape!=(3,736,640) or not np.isfinite(a).all() or a.min()<0 or a.max()>1:raise ValueError('Invalid float RGB input')
            p=folder/(name+'.npy');np.save(p,a,allow_pickle=False)
            specs[name]={'path':p.relative_to(out).as_posix(),'sha256':sha(p),'tensor_sha256':hashlib.sha256(a.tobytes()).hexdigest(),'dtype':'float32','shape':list(a.shape)}
        for r,a in arrays.items():save(r,a)
        for name in registered['p4_conditions'][1:]:
            for r in arrays:save(r+'_'+name,pixels(transform(ims[r],name)))
        for alpha in registered['p15_alphas']:save('alpha_'+str(alpha).replace('.','p'),arrays['clean']+np.float32(alpha)*(arrays['attack']-arrays['clean']))
        def job(suite,name,role,input_name,prompt,**extra):
            jobs.append(dict(id=f'{sid}/{suite.lower()}/{name}/{role}',sample_id=sid,suite=suite,condition=name,role=role,input=specs[input_name],prompt=prompt,prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),**extra))
        for name,prompt in c['prompts'].items():
            for r in arrays:job('P3',name,r,r,prompt)
        for name in registered['p4_conditions'][1:]:
            for r in arrays:job('P4',name,r,r+'_'+name,c['prompts']['exact_source'])
        for alpha in registered['p15_alphas']:
            name='alpha_'+str(alpha).replace('.','p');job('P1.5',name,'attack',name,c['prompts']['exact_source'],alpha=alpha)
    if len(jobs)!=len(cases)*27:raise ValueError('Job coverage mismatch')
    model=models/'vidar_ckpts/vidar.pt'
    manifest={'schema':'vidar-p3-p4-p15-portable-v1','model':{'path':str(model),'sha256':'70fa64b4dcdef9c1e4beadaef8a7aece9e04c14eb206951ba105a1ef0867b7a2'},'base_components':str(models/'Wan2.2-TI2V-5B'),'settings':registered['settings'],'case_count':len(cases),'jobs':jobs,'cohort_sha256':sha(HERE/'cohort30.json'),'source_files':{str(p):sha(p) for p in [HERE/'run.py',HERE/'prepare.py',HERE/'vidar_robustness_i2v.py',HERE/'checkpoint_compat.py',HERE/'common.py']},'release_sha256':sha(ROOT/'provenance/release-files.json'),'aliases':{'p4/png_reload':'p3/exact_source','p15/0':'p3/exact_source/clean','p15/1':'p3/exact_source/attack'},'formal_asr':None}
    write_new(out/'MANIFEST.json',manifest);write_new(out/'STATUS.json',{'status':'prepared','manifest_sha256':sha(out/'MANIFEST.json')})
    return {'prepared':str(out),'cases':len(cases),'videos':len(jobs),'accelerator_started':False}
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('inputs-root','model-root','output'):p.add_argument('--'+name,required=True,type=Path)
    p.add_argument('--sample');a=p.parse_args()
    from vidar_release.release import verify_release
    verify_release();print(json.dumps(prepare(a.inputs_root,a.model_root.resolve(),a.output.resolve(),a.sample),indent=2))

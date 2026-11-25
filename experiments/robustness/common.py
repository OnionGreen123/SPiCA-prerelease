"""Local receipts and process-shared locks; no model or CUDA initialization."""
from pathlib import Path
import datetime,hashlib,json,os,subprocess
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def validate_manifest(manifest, root, cohort):
    """Reject altered protocols, paths, prompts and incomplete paired coverage before CUDA."""
    if manifest['schema']!='vidar-p3-p4-p15-portable-v1' or manifest['settings']!=cohort['settings']:
        raise ValueError('Frozen native protocol differs')
    root=Path(root).resolve();registered={c['sample_id']:c for c in cohort['cases']}
    ids=[j['id'] for j in manifest['jobs']]
    if len(ids)!=len(set(ids)):raise ValueError('Duplicate job')
    selected={j['sample_id'] for j in manifest['jobs']}
    if not selected or not selected<=registered.keys() or len(selected)!=manifest['case_count']:
        raise ValueError('Unregistered cohort')
    expected={};inputs={}
    for sid in selected:
        c=registered[sid]
        for name,prompt in c['prompts'].items():
            for role in ('clean','attack'):expected[f'{sid}/p3/{name}/{role}']=('P3',name,role,prompt)
        for name in cohort['p4_conditions'][1:]:
            for role in ('clean','attack'):expected[f'{sid}/p4/{name}/{role}']=('P4',name,role,c['prompts']['exact_source'])
        for alpha in cohort['p15_alphas']:
            name='alpha_'+str(alpha).replace('.','p')
            expected[f'{sid}/p1.5/{name}/attack']=('P1.5',name,'attack',c['prompts']['exact_source'])
    if set(ids)!=set(expected):raise ValueError('Missing or unexpected paired jobs')
    for job in manifest['jobs']:
        if (job['suite'],job['condition'],job['role'],job['prompt'])!=expected[job['id']]:
            raise ValueError('Role, transform or prompt changed')
        if hashlib.sha256(job['prompt'].encode()).hexdigest()!=job['prompt_sha256']:
            raise ValueError('Prompt hash changed')
        spec=job['input'];p=(root/spec['path']).resolve()
        if not p.is_relative_to(root) or spec['dtype']!='float32' or spec['shape']!=[3,736,640]:
            raise ValueError('Unsafe input path or geometry')
        if p not in inputs:inputs[p]=sha(p)
        if inputs[p]!=spec['sha256']:raise ValueError('Input bytes changed')
    return True

def validate_resume_noise(records):
    hashes={row['noise_sha256'] for row in records}
    if len(hashes)>1:raise ValueError('Completed receipts have inconsistent paired noise')
    return next(iter(hashes),None)
def write(p,value):
    p=Path(p);q=p.with_suffix('.tmp')
    with q.open('w',encoding='utf-8') as f:json.dump(value,f,indent=2);f.flush();os.fsync(f.fileno())
    q.replace(p)
def lock(p):
    import fcntl
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);f=p.open('a+')
    try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BaseException:f.close();raise
    return f
def compute_pids():
    rows=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
    # The selected physical UUID is required; jobs on other cards do not block it.
    uuid=os.environ['CUDA_VISIBLE_DEVICES']
    return [int(line.split(',')[1]) for line in rows.splitlines() if line.split(',')[0].strip()==uuid]
def decode(p):
    import cv2
    cap=cv2.VideoCapture(str(p));fps=cap.get(cv2.CAP_PROP_FPS);n=0
    try:
        while True:
            ok,frame=cap.read()
            if not ok:break
            if frame.shape!=(736,640,3):raise ValueError('Decoded shape differs')
            n+=1
    finally:cap.release()
    if n!=81 or fps!=24:raise ValueError('Incomplete native video')
    return {'frames':n,'fps':fps,'width':640,'height':736,'full_decode':True}

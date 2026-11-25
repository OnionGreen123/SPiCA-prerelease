"""Fail-closed single-GPU ownership and package gates. No CUDA import here."""
from pathlib import Path
import datetime, hashlib, json, os, subprocess

PACKAGE=Path(__file__).resolve().parent.parent
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,data):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);temp=p.with_suffix(p.suffix+'.tmp')
    with temp.open('w') as f:json.dump(data,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
    temp.replace(p)
def identity():
    return {'pid':os.getpid(),'proc_start_ticks':Path('/proc/self/stat').read_text().split()[21],
            'boot':Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
            'argv':Path('/proc/self/cmdline').read_bytes().replace(b'\0',b' ').decode(),
            'utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
def exclusive_lock(path):
    import fcntl
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);f=path.open('a+')
    fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    f.seek(0);f.truncate();json.dump(identity(),f);f.flush();os.fsync(f.fileno())
    return f
def gpu_rows():
    raw=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,name,memory.total,driver_version','--format=csv,noheader,nounits'],text=True)
    return [dict(zip(['uuid','name','memory_mib','driver'],[x.strip() for x in line.split(',')])) for line in raw.strip().splitlines()]
def compute_rows():
    raw=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
    return [tuple(x.strip() for x in line.split(',')) for line in raw.strip().splitlines() if line.strip()]
def acquire_gpu(uuid,lock_root):
    assert uuid.startswith('GPU-') and os.environ.get('CUDA_VISIBLE_DEVICES')==uuid,'Expose exactly the requested physical GPU UUID'
    rows=[r for r in gpu_rows() if r['uuid']==uuid];assert len(rows)==1
    hardware=rows[0];assert 'RTX PRO 6000 Blackwell' in hardware['name'] and int(hardware['memory_mib'])>=95000
    locks=[exclusive_lock(Path(lock_root)/(uuid+'.lock'))]
    # Other GPU may be busy with the second authorized Forge job.
    assert not [r for r in compute_rows() if r[0]==uuid], 'Selected GPU is occupied'
    hardware['boot']=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    return locks,hardware
def verify_package():
    manifest=json.loads((PACKAGE/'SOURCE_MANIFEST.json').read_text())
    actual={p.relative_to(PACKAGE).as_posix() for p in PACKAGE.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name!='SOURCE_MANIFEST.json'}
    assert actual==set(manifest),'Prepared package has missing or extra files'
    for rel,expected in manifest.items():
        p=(PACKAGE/rel).resolve();assert p.is_relative_to(PACKAGE.resolve()) and sha(p)==expected,rel
    return manifest
def verify_case(path):
    path=Path(path).resolve();dataset=json.loads((PACKAGE/'DATASET.json').read_text())
    match=[c for c in dataset['cases'] if (PACKAGE/c['manifest']).resolve()==path]
    assert len(match)==1 and sha(path)==match[0]['sha256'],'Unregistered case manifest'
    case=json.loads(path.read_text());assert {j['role'] for j in case['jobs']}=={'source','target'}
    for rel,h in case['input_sha256'].items():assert sha(PACKAGE/rel)==h
    return case

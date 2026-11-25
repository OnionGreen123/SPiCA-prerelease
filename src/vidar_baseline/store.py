"""Atomic, hash-checked experiment persistence; no model or GPU imports."""
import json,hashlib,os,math
from pathlib import Path

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def read(path):return json.loads(Path(path).read_text())
def write(path,value):
 p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp')
 with t.open('w') as f:json.dump(value,f,indent=2);f.flush();os.fsync(f.fileno())
 t.replace(p)
def validated_resume(root,cap):
 root=Path(root);valid=[]
 for p in sorted((root/'checkpoints').glob('*.json')):
  row=read(p)
  if not row.get('eligible') or not math.isfinite(row['completed_elapsed_seconds']) or row['completed_elapsed_seconds']>cap:continue
  payload=root/'checkpoints'/row['file']
  if payload.parent.resolve()!=(root/'checkpoints').resolve():raise ValueError('Unsafe checkpoint path')
  if sha(payload)!=row['sha256']:raise ValueError('Checkpoint digest differs')
  valid.append((row['completed_elapsed_seconds'],row['updates'],payload))
 return max(valid)[2] if valid else None

def select_cap(plan):
 if plan.get('purpose')=='lr_development':
  if plan['budget']['baseline_wall_seconds']!=3600 or plan['optimizer']['learning_rate'] not in (0.0003,0.001,0.003):raise ValueError('Unregistered development budget or LR')
  if plan['sample_id']!='vnr-adjust_bottle-0010-w19-new-v1' or not plan.get('lr_registration_sha256'):raise ValueError('Unregistered development sample')
  return 3600.
 cap=plan['budget']['baseline_wall_seconds']
 if not isinstance(cap,(int,float)) or not math.isfinite(cap) or cap<=0:raise ValueError('Missing finite paired runtime cap')
 if not plan['budget'].get('calibration_sha256'):raise ValueError('Uncalibrated cap')
 if plan['budget']['paired_sample_id']!=plan['sample_id']:raise ValueError('Budget belongs to another sample')
 return float(cap)

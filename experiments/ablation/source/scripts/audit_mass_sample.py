"""CPU-only stage1 or new-media audit; never imports a neural model."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from vidar_attack.mass_registration import load
from h200_runtime.bootstrap import install_audit
install_audit()
from vidar_attack.mass_audit import audit_stage1,audit_training_media
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--plan',required=True);p.add_argument('--root',required=True);p.add_argument('--stage',choices=['stage1','training'],required=True);a=p.parse_args()
    fn=audit_stage1 if a.stage=='stage1' else audit_training_media
    result=fn(a.root,load(a.plan));print(json.dumps({k:v for k,v in result.items() if k!='new_media_records_checked'}))

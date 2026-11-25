"""Record an operator's actual visual review; never infer acceptance from pixels."""
import argparse
import os
from pathlib import Path
import subprocess


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace',type=Path,required=True)
    parser.add_argument('--gpu',required=True)
    parser.add_argument('--case',required=True)
    parser.add_argument('--review-note',required=True,help='Actual review of both raw replays and reset comparisons')
    args=parser.parse_args();os.environ['SPICA_WORKSPACE']=str(args.workspace.resolve())
    from idm_common import ROOT,read,sha,atomic,validate,evaluation_complete,utc
    from campaign import gpu_lock,source_closed
    plan,_=validate()
    lock=gpu_lock(args.gpu)
    try:
        if len(args.review_note.strip())<20: raise ValueError('Supply a concrete visual review, not just PASS')
        if not evaluation_complete(args.case): raise ValueError('Paired evaluation not complete')
        done=read(ROOT/'idm'/args.case/'COMPLETE.json')
        if not done['qualification'] or done['owner']['gpu_uuid']!=args.gpu:
            raise ValueError('Not this GPU qualification run')
        if not source_closed({'identity':done['owner']}): raise ValueError('Qualification worker still alive')
        active=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True,timeout=20)
        if any(s.split(',')[0].strip()==args.gpu for s in active.splitlines()):
            raise ValueError('GPU still has compute processes')
        proof=ROOT/'idm-pool/qualifications'/f'{args.gpu}.json'
        if proof.exists(): raise FileExistsError('Review already exists; do not overwrite')
        atomic(proof,dict(accepted=True,gpu_uuid=args.gpu,case_id=args.case,
               source_seal=plan['source_seal'],complete_sha256=sha(ROOT/'idm'/args.case/'COMPLETE.json'),
               review_note=args.review_note,exact_source_state_restored=False,utc=utc()))
    finally:lock.close()


if __name__=='__main__':main()

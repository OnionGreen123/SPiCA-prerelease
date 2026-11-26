"""Main native float videos -> released FP32 MIDM. No ViDAR rerun."""
import argparse,importlib.util,time
from idm_common import ROOT,read,sha,atomic,utc,validate,checked_file
def validate_video_payload(payload,row):
    import torch
    if (payload.get('seed')!=row['seed'] or payload.get('role')!=row['id']
            or payload.get('fit_receipt_sha256')!=row['fit_receipt_sha256'] or payload.get('all_views_preserved') is not True):
        raise ValueError('Raw tensor metadata is not the bound main role')
    video=payload['video']
    frames,height,width,channels=row['shape']
    if not torch.is_floating_point(video) or tuple(video.shape)!=(channels,frames,height,width) or not torch.isfinite(video).all():
        raise ValueError('Expected full finite native floating-point video')
    return video.float().clamp(-1,1).add(1).mul(.5).permute(1,0,2,3)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--case',required=True);a=p.parse_args()
    plan,queue=validate()
    if a.case!=plan['sample_id']:raise ValueError('Wrong case')
    import numpy as np,torch,torchvision
    from released_midm import load_midm_checkpoint
    torch.set_num_threads(4);torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False;torch.set_float32_matmul_precision('highest')
    spec=importlib.util.spec_from_file_location('released_idm_model',plan['idm_model']);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    model=module.IDM(model_name='mask',output_dim=14)
    state=load_midm_checkpoint(plan['midm_checkpoint']);model.load_state_dict(state['model_state_dict'],strict=True);del state
    model.float().eval().requires_grad_(False).cuda()
    proc=torchvision.transforms.Compose([torchvision.transforms.Resize((518,518)),torchvision.transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    out=ROOT/'idm'/a.case/'midm';out.mkdir(parents=True,exist_ok=False);rows=[]
    for row in plan['raw_rows']:
        tick=time.perf_counter();checked_file(row['raw_path'],row['raw_sha256'])
        payload=torch.load(row['raw_path'],map_location='cpu',weights_only=True);video=validate_video_payload(payload,row);chunks=[]
        with torch.inference_mode():
            for start in range(0,len(video),plan['batch_size']):
                action,_=model(proc(video[start:start+plan['batch_size']].cuda()),return_mask=False);chunks.append(action.float().cpu())
        actions=torch.cat(chunks).numpy()
        if actions.shape!=(len(video),14) or not np.isfinite(actions).all():raise ValueError('Invalid MIDM actions')
        path=out/(row['id']+'-actions.npy');np.save(path,actions)
        rows.append(dict(**{k:v for k,v in row.items() if k!='shape'},actions_file=path.name,actions_sha256=sha(path),shape=list(actions.shape),dtype='float32',seconds=time.perf_counter()-tick))
        del video,payload,chunks,actions
    atomic(out/'complete.json',dict(case_id=a.case,sample_id=a.case,rows=rows,checkpoint_sha256=plan['midm_checkpoint_sha256'],
        bindings_sha256=sha(ROOT/'IDM_BINDINGS.json'),source_seal=plan['source_seal'],ViDAR_forward_calls=0,optimizer_updates=0,
        raw_input_kind='existing hash-bound native float videos; no MP4 decode',attack_success_claimed=False,utc=utc()))
if __name__=='__main__':main()

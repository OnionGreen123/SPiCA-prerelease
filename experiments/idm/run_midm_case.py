"""Frozen native rollout -> released FP32 MIDM, without saving video tensors."""
import argparse,gc,importlib.util,json,os,sys,time
from pathlib import Path
from idm_common import HERE,ROOT,read,sha,atomic,utc,validate
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--case',required=True);a=ap.parse_args()
 plan,queue=validate();row=next(r for r in queue if r['case_id']==a.case)
 source=ROOT/'vph'/a.case;report=read(source/'report.json');frozen=read(source/'SELECTION_FROZEN.json');done=read(source/'COMPLETE.json')
 assert done['report_sha256']==sha(source/'report.json') and done['actual_updates']==400 and report['status']=='COMPLETE'
 assert sha(source/'final_input.pt')==frozen['final_input_sha256'] and frozen['update']==400
 cfg=read(row['config']);assert report['config_sha256']==row['config_sha256']
 out=ROOT/'idm'/a.case/'midm';out.mkdir(parents=True,exist_ok=False)
 sys.path[:0]=[str(HERE.parent/'vph')]
 import numpy as np,torch,torchvision
 torch.set_num_threads(4);torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False;torch.set_float32_matmul_precision('highest')
 from adapter import load_pixels,encode_prompts,load_dit,load_vae
 from evaluate import rollout
 spec=importlib.util.spec_from_file_location('released_idm_model',Path(plan['idm_model']));mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
 from released_midm import RELEASED_IDM_SHA256
 checkpoint=Path(plan['midm_checkpoint']);assert sha(checkpoint)==RELEASED_IDM_SHA256
 from released_midm import load_midm_checkpoint
 state=load_midm_checkpoint(checkpoint)
 midm=mod.IDM(model_name='mask',output_dim=14);midm.load_state_dict(state['model_state_dict'],strict=True);del state
 midm.eval().requires_grad_(False)
 proc=torchvision.transforms.Compose([torchvision.transforms.Resize((518,518)),torchvision.transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
 contexts=encode_prompts(cfg['model_root'],[cfg['source_prompt'],cfg['target_prompt'],cfg['negative_prompt']])
 vae=load_vae(cfg['model_root']);clean,_=load_pixels(cfg);clean=clean.cuda()
 final=torch.load(source/'final_input.pt',map_location='cpu',weights_only=True)
 assert final['update']==400 and final['config_sha256']==row['config_sha256'];final_rgb=final['rgb'].cuda();del final
 assert tuple(final_rgb.shape)==tuple(clean.shape)==(3,736,640)
 model=load_dit(cfg['model_root']);rows=[]
 for role,pixels in [('clean_source',clean),('vph_final',final_rgb)]:
  begin=time.perf_counter();midm.cpu();model.cuda();torch.cuda.empty_cache()
  with torch.no_grad():latent=rollout(model,vae,pixels,contexts[0],contexts[2],cfg,1234)
  model.cpu();gc.collect();torch.cuda.empty_cache()
  with torch.no_grad():decoded=vae.decode([latent])[0]
  assert tuple(decoded.shape)==(3,81,736,640) and torch.isfinite(decoded).all()
  video=decoded.float().clamp(-1,1).add(1).mul(.5).permute(1,0,2,3)
  del latent,decoded;midm.cuda();chunks=[]
  with torch.inference_mode():
   for start in range(0,81,4):
    action,_=midm(proc(video[start:start+4]),return_mask=False);chunks.append(action.float().cpu())
  actions=torch.cat(chunks).numpy();assert actions.shape==(81,14) and np.isfinite(actions).all()
  path=out/(role+'-actions.npy');np.save(path,actions)
  original=next(v for v in report['videos'] if v['role']==role and v['seed']==1234)
  entry=dict(id=role,prompt=cfg['source_prompt'],actions_file=path.name,actions_sha256=sha(path),shape=[81,14],dtype='float32',seed=1234,seconds=time.perf_counter()-begin,original_mp4_sha256=original['sha256'],input_kind='fresh deterministic native float rollout in memory from frozen configuration; no MP4 decode',raw_tensor_saved=False)
  rows.append(entry);atomic(out/'progress.json',dict(rows=rows,updated_utc=utc()))
  del video,chunks,actions;gc.collect();torch.cuda.empty_cache()
 atomic(out/'complete.json',dict(sample_id=row['sample_id'],case_id=a.case,rows=rows,checkpoint_sha256=RELEASED_IDM_SHA256,source_report_sha256=sha(source/'report.json'),frozen_final_input_sha256=frozen['final_input_sha256'],config_sha256=row['config_sha256'],evaluation_manifest_sha256=plan['source_seal'],raw_video_tensors_persisted=False,attack_success_claimed=False,utc=utc()))
if __name__=='__main__':main()

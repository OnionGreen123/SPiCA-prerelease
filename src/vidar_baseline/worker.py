"""One paired baseline fit. Never resets its consumed reservation on resume."""
import os,sys,time,json,hashlib,traceback,argparse,copy
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
# Imports resolve through the installed source package.
from vidar_baseline.store import read,write,sha,validated_resume,select_cap

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--plan',required=True);ap.add_argument('--output',required=True);ap.add_argument('--attempt',required=True);args=ap.parse_args()
 plan=read(args.plan);out=Path(args.output);attempt=read(args.attempt);rank=int(os.environ['RANK'])
 import torch,torch.distributed as dist
 from PIL import Image
 from wan.configs import WAN_CONFIGS
 from wan.textimage2video import WanTI2V
 from vidar_attack.replay import prepare_pil_pixels
 from vidar_baseline.native_rollout import NativeRollout
 from vidar_baseline.checkpoint_vae import native_video_decoder
 from vidar_baseline.baseline import Config,Budget,fit
 torch.set_num_threads(4);torch.cuda.set_device(rank);dist.init_process_group('nccl',device_id=torch.device('cuda',rank))
 assert dist.get_world_size()==2
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 cap=select_cap(plan)
 assert sha(plan['image']['path'])==plan['image']['sha256']
 def sync():torch.cuda.synchronize();dist.barrier()
 def consensus(v):
  t=torch.tensor(int(v),device='cuda');dist.all_reduce(t,dist.ReduceOp.MIN);return bool(t.item())
 already=attempt['prior_reserved_seconds']+max(0,time.time()-attempt['started_epoch'])
 budget=Budget(cap,synchronize=sync,consensus=consensus,consumed_seconds=already)
 status=dict(sample_id=plan['sample_id'],rank=rank,phase='fitting',cap_seconds=cap,attempt=attempt['attempt'],updated_epoch=time.time())
 def progress(**kw):
  status.update(kw,updated_epoch=time.time(),charged_elapsed_seconds=budget.elapsed,remaining_seconds=max(0,cap-budget.elapsed));write(out/f'progress-rank{rank}.json',status)
 progress(stage='model_loading')
 p=budget.perform('model_load',lambda:WanTI2V(config=WAN_CONFIGS['ti2v-5B'],checkpoint_dir=plan['model']['ckpt_dir'],pt_dir=plan['model']['vidar_pt'],device_id=rank,rank=rank,use_sp=True,t5_cpu=False,init_on_cpu=False,convert_model_dtype=True))
 clean=prepare_pil_pixels(p,Image.open(plan['image']['path']).convert('RGB'),max_area=471040)
 assert tuple(clean.shape)==(3,plan['native_video_shape'][1],plan['native_video_shape'][2])
 rollout=NativeRollout(p,p.sample_neg_prompt,decode_fn=native_video_decoder(p.vae))
 config=Config(plan['source_prompt'],plan['target_prompt'],learning_rate=plan['optimizer']['learning_rate'])
 resume_path=validated_resume(out,cap);resume=torch.load(resume_path,map_location='cpu',weights_only=False) if resume_path else None
 if resume and resume['elapsed_seconds']>already+2:raise ValueError('Reservation ledger predates committed state')
 progress(stage='references',resumed_from=str(resume_path) if resume_path else None)
 counter=[0]
 def hook(*unused):
  counter[0]+=1
  if counter[0]%80==0:progress(backbone_calls_this_attempt=counter[0],peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30)
 handle=p.model.register_forward_hook(hook)
 def cache(seed,kind,fn):
  path=out/'references'/f'{seed}-{kind}.pt';receipt=path.with_suffix('.json')
  exists=torch.tensor(int(path.exists() and receipt.exists()),device='cuda');dist.broadcast(exists,0)
  if exists.item():
   meta=read(receipt)
   if meta['sha256']!=sha(path) or meta['plan_sha256']!=sha(args.plan):raise ValueError('Reference cache provenance differs')
   value=torch.load(path,map_location='cpu',weights_only=True)
  else:
   value=fn()
   if rank==0:
    path.parent.mkdir(exist_ok=True);tmp=path.with_suffix('.tmp');torch.save(value,tmp);tmp.replace(path)
    write(receipt,dict(seed=seed,kind=kind,sha256=sha(path),plan_sha256=sha(args.plan)))
   dist.barrier()
  return value
 def gradient(g):
  dist.all_reduce(g);g/=dist.get_world_size();return g
 def emit(event):
  progress(stage=event['kind'],latest_event=event)
  if rank==0:
   with (out/'metrics.jsonl').open('a') as f:f.write(json.dumps(dict(event,observed_epoch=time.time()))+'\n');f.flush();os.fsync(f.fileno())
 sequence=[0]
 def checkpoint(payload):
  sequence[0]+=1
  digest=hashlib.sha256(payload['current_image'].numpy().tobytes()).hexdigest();all_hashes=[None,None];dist.all_gather_object(all_hashes,digest)
  if len(set(all_hashes))!=1:raise ValueError('Rank images disagree')
  if rank==0:
   directory=out/'checkpoints';directory.mkdir(exist_ok=True);name=f"attempt{attempt['attempt']:03d}-{sequence[0]:06d}-update{payload['updates']:06d}"
   path=directory/(name+'.pt');temp=path.with_suffix('.tmp');torch.save(payload,temp);temp.replace(path)
   digest_file=sha(path);completed=budget.elapsed
   write(path.with_suffix('.json'),dict(file=path.name,sha256=digest_file,updates=payload['updates'],completed_elapsed_seconds=completed,eligible=False,image_sha256=digest,attempt=attempt['attempt']))
  token=[str(path.with_suffix('.json')) if rank==0 else None];dist.broadcast_object_list(token,0);return token[0]
 def checkpoint_commit(token):
  if rank==0:
   receipt=read(token);receipt.update(eligible=budget.elapsed<=cap,all_rank_budget_decision=True,committed_elapsed_seconds=budget.elapsed);write(token,receipt)
  dist.barrier()
 result=fit(clean,rollout,config,budget,reduce_gradient=gradient,emit=emit,checkpoint=checkpoint,resume=resume,reference_cache=cache,checkpoint_commit=checkpoint_commit)
 progress(stage='fit_finished',updates=result.updates,stop_reason=result.stop_reason)
 if rank==0:
  path=out/'fit-result.pt';tmp=path.with_suffix('.tmp');torch.save(result,tmp);tmp.replace(path)
  selections={}
  for name,candidate in [('target_mse_best',result.best_target),('target_source_ratio_best',result.best_ratio)]:
   if candidate is None:continue
   image_path=out/(name+'.png');pixels=candidate.image.mul(255).round().byte().permute(1,2,0).numpy();Image.fromarray(pixels).save(image_path)
   selections[name]=dict(path=str(image_path),sha256=sha(image_path),update=candidate.update,target_mse=candidate.target_mse,source_mse=candidate.source_mse,target_source_ratio=candidate.target_source_ratio)
  write(out/'FIT_COMPLETE.json',dict(sample_id=plan['sample_id'],status='fit_complete' if selections else 'insufficient_budget',updates=result.updates,stop_reason=result.stop_reason,charged_elapsed_seconds=result.elapsed_seconds,cap_seconds=cap,overrun_seconds=result.overrun_seconds,selected=selections,fit_result_sha256=sha(path),plan_sha256=sha(args.plan),training_seeds=list(config.training_seeds),heldout_used_for_selection=False,operations_this_attempt=result.operations,peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,finished_epoch=time.time()))
 handle.remove();dist.barrier();dist.destroy_process_group()
if __name__=='__main__':
 try:main()
 except BaseException:
  text=traceback.format_exc();print(text,flush=True)
  if '--output' in sys.argv:
   path=Path(sys.argv[sys.argv.index('--output')+1]);write(path/f'failure-rank{os.environ.get("RANK","unknown")}-{time.time_ns()}.json',dict(error=text,epoch=time.time()))
  raise

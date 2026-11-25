"""Serial local frozen-weight UniPC forwards; exact resume and a shared GPU lock."""
from pathlib import Path
import argparse,sys,os,time,gc,json,hashlib,traceback,shutil,types,datetime,statistics
from zoneinfo import ZoneInfo
from common import read,write,sha,utc,lock,decode,compute_pids,validate_manifest,validate_resume_noise
from checkpoint_compat import sdpa_checkpoint
ROOT=Path(__file__).resolve().parent

OUT=None;MANIFEST=None

def complete(job,mhash):
    p=OUT/'videos'/job['id']/'RECEIPT.json'
    if not p.exists():return None
    r=read(p)
    assert r['prompt_sha256']==job['prompt_sha256'] and r['model_sha256']==read(MANIFEST)['model']['sha256']
    assert r['status']=='completed' and r['manifest_sha256']==mhash and r['job_id']==job['id']
    assert r['input_sha256']==job['input']['sha256'] and r['prompt_sha256']==job['prompt_sha256']
    assert r['video_sha256']==sha(p.parent/'demo.mp4') and r['shape']==[3,81,736,640] and r['finite']
    assert r['full_decode']['frames']==81 and r['forward_calls']==80 and r['seed']==1234
    return r

def eta(state,records):
    recent=[r['elapsed_seconds'] for r in records[-12:]]
    if not recent:return {'available':False,'reason':'No completed local forward in this batch.'}
    elapsed=0
    if state.get('current'):
        elapsed=(datetime.datetime.now(datetime.timezone.utc)-datetime.datetime.fromisoformat(state['current']['started_utc'])).total_seconds()
    left=state['planned_videos']-state['completed_videos']
    lo=max(0,left*min(recent)-elapsed);hi=max(0,left*max(recent)-elapsed)
    now=datetime.datetime.now(datetime.timezone.utc)
    return {'available':True,'recent_count':len(recent),'recent_mean_seconds':statistics.mean(recent),'current_elapsed_seconds':elapsed,
            'remaining_seconds_range':[lo,hi],'generation_finish_new_york_range':[(now+datetime.timedelta(seconds=x)).astimezone(ZoneInfo('America/New_York')).isoformat() for x in [lo,hi]],
            'final_validation_eta':'Not yet measured; generation ETA excludes final decode/hash verification.'}

def main():
    global OUT,MANIFEST
    ap=argparse.ArgumentParser();ap.add_argument('--resume',action='store_true');ap.add_argument('--run',required=True,type=Path);ap.add_argument('--gpu-uuid',required=True);args=ap.parse_args()
    if sys.platform!='linux':raise RuntimeError('Portable entry requires Linux CUDA; original Windows receipts remain historical')
    if not args.gpu_uuid.startswith('GPU-') or ',' in args.gpu_uuid:raise ValueError('One physical GPU UUID is required')
    os.environ['CUDA_VISIBLE_DEVICES']=args.gpu_uuid
    OUT=args.run.resolve();MANIFEST=OUT/'MANIFEST.json'
    sys.path.insert(0,str(ROOT.parents[1]/'src'))
    from vidar_release.release import verify_release
    from vidar_release.config import verify_models
    verify_release();verify_models(Path(read(MANIFEST)['model']['path']).parents[1])
    assert sha(ROOT.parents[1]/'provenance/release-files.json')==read(MANIFEST)['release_sha256']
    guard=lock(OUT/'RUN.lock');m=read(MANIFEST);mh=sha(MANIFEST);prior=read(OUT/'STATUS.json')
    assert sha(ROOT/'cohort30.json')==m['cohort_sha256']
    validate_manifest(m,OUT,read(ROOT/'cohort30.json'))
    assert prior['manifest_sha256']==mh
    assert prior['status']=='prepared' or args.resume,'Existing attempt requires --resume.'
    assert not prior.get('status')=='completed','Already completed; no duplicate execution.'
    if args.resume:write(OUT/f'RESUME_HISTORY_{time.time_ns()}.json',prior)
    for path,digest in m['source_files'].items():assert sha(path)==digest,('Frozen source changed',path)
    records=[r for j in m['jobs'] if (r:=complete(j,mh))]
    expected_noise=validate_resume_noise(records)
    state={'status':'waiting_for_gpu','pid':os.getpid(),'manifest_sha256':mh,'started_utc':prior.get('started_utc',utc()),'planned_videos':len(m['jobs']),
           'completed_videos':len(records),'current':None,'formal_asr':None,'gallery':'index.html','case_count':m['case_count']}
    def save():
        state['updated_utc']=utc();state['eta']=eta(state,records);write(OUT/'STATUS.json',state)
    def publish(final=False):
        if final:
            assert all(complete(job,mh) for job in m['jobs'])
            write(OUT/'VALIDATED.json',{'videos':len(m['jobs']),'manifest_sha256':mh,'formal_asr':None})
    save();publish()
    try:
        while True:
            try:gpu_guard=lock(Path('/tmp')/('forge-reproduction-locks/'+args.gpu_uuid+'.lock'))
            except OSError:save();time.sleep(20);continue
            break
        while True:
            pids=compute_pids()
            if not pids:break
            state['other_gpu_pids']=pids;save();time.sleep(20)
        state.pop('other_gpu_pids',None)
        assert shutil.disk_usage(OUT).free>15*2**30,'Less than 15GiB free disk space.'
        assert sha(m['model']['path'])==m['model']['sha256']
        sys.path.insert(0,str(ROOT/'runtime'));os.environ['HF_HUB_OFFLINE']='1';os.environ['VIDARC_TORCH_SDPA']='1'
        import torch,numpy as np
        from wan import WanTI2V
        from wan.configs import WAN_CONFIGS
        from wan.utils.utils import save_video
        from vidar_robustness_i2v import i2v_float
        torch.set_num_threads(8);state['status']='loading';save();load_start=time.perf_counter()
        model=WanTI2V(WAN_CONFIGS['ti2v-5B'],m['base_components'],t5_cpu=True,convert_model_dtype=True)
        model.model.cpu();weights=torch.load(m['model']['path'],map_location='cpu',weights_only=True,mmap=True)
        weights,ignored=sdpa_checkpoint(weights,model.model.state_dict());model.model.load_state_dict(weights,strict=True)
        model.model.eval().requires_grad_(False);del weights;gc.collect();torch.cuda.empty_cache()
        state['strict_weights_loaded']=True;state['ignored_empty_te_keys']=ignored;state['torch']=torch.__version__
        pending=[j for j in m['jobs'] if not complete(j,mh)]
        encoder=model.text_encoder;encoder.model.to(model.device);encoder.model.eval().requires_grad_(False);contexts={}
        prompts=list(dict.fromkeys(['']+[j['prompt'] for j in pending]))
        with torch.inference_mode():
            for i,prompt in enumerate(prompts):
                state.update(status='encoding_prompts',encoded_prompts=i,total_prompts=len(prompts));save()
                contexts[prompt]=[x.cpu() for x in encoder([prompt],model.device)]
        encoder.model.cpu();gc.collect();torch.cuda.empty_cache()
        class CachedText:
            def __call__(self,texts,device):return contexts[texts[0]]
        model.text_encoder=CachedText();model.t5_cpu=True;model.i2v_float=types.MethodType(i2v_float,model)
        original_decode=model.vae.decode
        def memory_decode(*a,**kw):
            state['current']['phase']='decoding';save();model.model.cpu();torch.cuda.empty_cache();return original_decode(*a,**kw)
        model.vae.decode=memory_decode
        original_forward=model.model.forward
        def measured(*a,**kw):
            state['current']['forward_calls']+=1
            if state['current']['forward_calls']%2==1:
                state['current'].update(phase='denoising',step=(state['current']['forward_calls']+1)//2);save()
            return original_forward(*a,**kw)
        model.model.forward=measured
        state['load_seconds']=time.perf_counter()-load_start
        for job in pending:
            assert shutil.disk_usage(OUT).free>10*2**30,'Less than 10GiB disk free; preserving all outputs.'
            folder=OUT/'videos'/job['id']
            if folder.exists():
                dest=OUT/'incomplete_attempts'/str(time.time_ns())/job['id'];assert folder.resolve().is_relative_to(OUT) and dest.resolve().is_relative_to(OUT)
                dest.parent.mkdir(parents=True,exist_ok=True);folder.rename(dest)
            folder.mkdir(parents=True)
            p=OUT/job['input']['path'];assert sha(p)==job['input']['sha256']
            a=np.load(p,allow_pickle=False);assert hashlib.sha256(a.tobytes()).hexdigest()==job['input']['tensor_sha256']
            rec={'status':'running','job_id':job['id'],'sample_id':job['sample_id'],'suite':job['suite'],'condition':job['condition'],'role':job['role'],
                 'manifest_sha256':mh,'model_sha256':m['model']['sha256'],'input_sha256':sha(p),'input_tensor_sha256':job['input']['tensor_sha256'],
                 'prompt':job['prompt'],'prompt_sha256':job['prompt_sha256'],'settings':m['settings'],'seed':1234,'started_utc':utc(),
                 'forward_only':True,'optimizer_updates':0,'backward_calls':0,'parameter_changes':False,'formal_asr':None}
            state.update(status='generating',current={'job_id':job['id'],'started_utc':rec['started_utc'],'phase':'starting','forward_calls':0,'total_steps':40});save();write(folder/'ATTEMPT.json',rec)
            before=time.perf_counter();torch.cuda.reset_peak_memory_stats();old_randn=torch.randn
            def traced_randn(*args,**kw):
                x=old_randn(*args,**kw)
                if kw.get('generator') is not None and x.ndim==4:
                    assert 'noise_sha256' not in rec
                    rec['noise_sha256']=hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest();rec['noise_shape']=list(x.shape)
                return x
            torch.randn=traced_randn
            try:
                with torch.inference_mode():
                    video=model.i2v_float(job['prompt'],torch.from_numpy(a),max_area=640*736,frame_num=81,sampling_steps=40,guide_scale=5,shift=5,sample_solver='unipc',n_prompt='',seed=1234,offload_model=False)
            finally:torch.randn=old_randn
            torch.cuda.synchronize();assert tuple(video.shape)==(3,81,736,640) and bool(torch.isfinite(video).all())
            assert state['current']['forward_calls']==80 and rec.get('noise_sha256')
            if expected_noise is None:expected_noise=rec['noise_sha256']
            assert rec['noise_sha256']==expected_noise,'Paired initial noise mismatch'
            save_video(tensor=video[None],save_file=str(folder/'demo.mp4'),fps=24,nrow=1,normalize=True,value_range=(-1,1))
            del video;gc.collect();torch.cuda.empty_cache()
            decoded=decode(folder/'demo.mp4')
            rec.update(status='completed',finite=True,shape=[3,81,736,640],forward_calls=80,elapsed_seconds=time.perf_counter()-before,
                       peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,video_sha256=sha(folder/'demo.mp4'),full_decode=decoded,completed_utc=utc())
            write(folder/'RECEIPT.json',rec);records.append(rec);state['completed_videos']=len(records);state['current']=None;save();publish()
            print(json.dumps({'completed':len(records),'total':len(m['jobs']),'job':job['id'],'seconds':rec['elapsed_seconds'],'eta':state['eta']}),flush=True)
        del model,encoder,contexts;gc.collect();torch.cuda.empty_cache()
        state.update(status='validating',current=None);save();publish(final=True)
        state.update(status='completed',pid=None,completed_utc=utc(),delivery_status='all_registered_videos_validated');save();publish()
    except Exception as e:
        state.update(status='failed',error=repr(e),traceback=traceback.format_exc());save();publish();raise

if __name__=='__main__':main()
